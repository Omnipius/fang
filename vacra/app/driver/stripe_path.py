# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Nav2 global planning, keepout checks, scan blockage detection, and recovery planning."""

import math
import os
import threading
import time

from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import ComputePathToPose
import numpy as np
from PIL import Image

from driver.geom_utils import yaw_to_quat
from driver.stripe_path_helpers import (
    added_mask_present, append_if_spaced, build_keepout_occ_mask, clear_or_hit_msg,
    edge_hit_corridor, in_static_wall_cell, keepout_cell_blocked, maybe_add_corridor_smp,
    nudge_step_try, on_global_goal_cb, parse_yaml_grid_line, proj_dist2_to_seg,
    recovery_step_run, row_has_mask_rad, scan_hit_world, scan_range_valid,
    seg_min_dist2, start_tight_flags, tallies_step, world_to_keepout_rc,
)


class StripePathMixin:
    def _compute_global_path(self, x: float, y: float, yaw: float = 0.0) -> list:
        if not self.plan_client.wait_for_server(timeout_sec=3.0):
            return []
        goal = ComputePathToPose.Goal()
        goal.goal = PoseStamped()
        goal.goal.header.frame_id = "map"
        goal.goal.header.stamp = self.get_clock().now().to_msg()
        goal.goal.pose.position.x, goal.goal.pose.position.y = float(x), float(y)
        goal.goal.pose.orientation = yaw_to_quat(float(yaw))
        goal.start = PoseStamped()
        goal.start.header.frame_id = "map"
        goal.start.header.stamp = goal.goal.header.stamp
        goal.start.pose.position.x, goal.start.pose.position.y = float(self.amcl_pose[0]), float(self.amcl_pose[1])
        goal.start.pose.orientation = yaw_to_quat(float(self.amcl_pose[2]))
        goal.planner_id, goal.use_start = "GridBased", True
        poses = self._await_global_path(goal)
        return self._downsample_global_poses(poses) if poses else []

    def _await_global_path(self, goal) -> list:
        ev, holder = threading.Event(), {"res": None}
        fut = self.plan_client.send_goal_async(goal)
        fut.add_done_callback(lambda f: on_global_goal_cb(f, holder, ev))
        if not ev.wait(timeout=6.0):
            self.get_logger().warning("ComputePathToPose timed out waiting 6s")
            return []
        if holder["res"] is None:
            self.get_logger().warning("ComputePathToPose goal rejected or empty result")
            return []
        poses = holder["res"].path.poses
        if not poses:
            self.get_logger().warning("ComputePathToPose returned 0 poses")
        return poses

    def _trim_raw_ends(self, raw: list) -> list:
        if len(raw) == 1 and math.hypot(raw[0][0] - self.amcl_pose[0], raw[0][1] - self.amcl_pose[1]) > 0.25:
            return []
        return raw[1:] if (len(raw) >= 2 and math.hypot(raw[0][0] - self.amcl_pose[0], raw[0][1] - self.amcl_pose[1]) < 0.12) else raw

    @staticmethod
    def _needs_final_pt(sampled: list, last_pt: tuple) -> bool:
        return math.hypot(last_pt[0] - sampled[-1][0], last_pt[1] - sampled[-1][1]) > 0.03 or len(sampled) == 1

    def _downsample_global_poses(self, poses: list) -> list:
        raw = self._trim_raw_ends([(p.pose.position.x, p.pose.position.y) for p in poses])
        if not raw:
            return []
        sampled = [raw[0]]
        for px, py in raw[1:-1]:
            append_if_spaced(sampled, px, py, min_d=0.15)
        if self._needs_final_pt(sampled, raw[-1]):
            sampled.append(raw[-1])
        return self._densify_path(sampled, max_step=0.15, max_pts=90)

    @staticmethod
    def _cap_path_pts(out: list, max_pts: int) -> list:
        if len(out) <= max_pts:
            return out
        stride = int(math.ceil((len(out) - 1) / float(max(1, max_pts - 2))))
        trimmed = out[:-1:stride]
        if trimmed[-1] != out[-1]:
            trimmed.append(out[-1])
        return trimmed[:max_pts]

    @staticmethod
    def _append_dense_seg(out: list, bx: float, by: float, step: float):
        ax, ay = out[-1]
        seg = math.hypot(bx - ax, by - ay)
        if seg > step:
            n = int(math.ceil(seg / step))
            out.extend((ax + (k / float(n)) * (bx - ax), ay + (k / float(n)) * (by - ay)) for k in range(1, n))
        if math.hypot(bx - out[-1][0], by - out[-1][1]) > 1e-4:
            out.append((bx, by))

    @classmethod
    def _densify_path(cls, pts: list, max_step: float = 0.15, max_pts: int = 90) -> list:
        """Subdivide path segments so adjacent waypoints never exceed max_step (within max_pts cap)."""
        if len(pts) < 2:
            return list(pts)
        out, step = [(float(pts[0][0]), float(pts[0][1]))], max(0.05, float(max_step))
        for bx, by in pts[1:]:
            cls._append_dense_seg(out, float(bx), float(by), step)
        return cls._cap_path_pts(out, max_pts)

    @staticmethod
    def _point_to_polyline_dist(rx: float, ry: float, pts: list) -> float:
        """Compute minimum Euclidean distance from (rx, ry) to any segment of polyline pts."""
        if not pts:
            return 0.0
        if len(pts) == 1:
            return math.hypot(float(pts[0][0]) - rx, float(pts[0][1]) - ry)
        return math.sqrt(min(seg_min_dist2(rx, ry, a, b) for a, b in zip(pts[:-1], pts[1:])))

    def _load_keepout_mask_cache(self, yaml_p: str, pgm_p: str, key):
        from map_yaml import parse_map_yaml
        meta = parse_map_yaml(yaml_p)
        orig = meta.get("origin") or [0.0, 0.0, 0.0]
        oyaw = float(meta.get("origin_yaw", 0.0))
        with Image.open(pgm_p) as im:
            arr = np.array(im.convert("L"))
        occ_mask = build_keepout_occ_mask(arr, meta)
        self._keepout_mask_cache = (occ_mask, float(meta.get("resolution", 0.05)), float(orig[0]), float(orig[1]), oyaw, arr.shape[0], arr.shape[1])
        self._keepout_mask_mtime = key

    def _ensure_keepout_cache(self, yaml_p: str, pgm_p: str):
        st_p, st_y = os.stat(pgm_p), os.stat(yaml_p)
        key = (pgm_p, yaml_p, st_p.st_mtime_ns, st_p.st_size, st_y.st_mtime_ns, st_y.st_size)
        if self._keepout_mask_cache is None or key != self._keepout_mask_mtime:
            self._load_keepout_mask_cache(yaml_p, pgm_p, key)
        return self._keepout_mask_cache

    def _is_world_keepout(self, x: float, y: float) -> bool:
        """Return True if world point (x, y) falls inside an enabled keepout zone."""
        from web.paths import active_paths
        ap = active_paths()
        yaml_p, pgm_p = ap["keepout_yaml"], ap["keepout_pgm"]
        if not (os.path.exists(yaml_p) and os.path.exists(pgm_p)):
            return False
        try:
            occ_mask, res, ox, oy, oyaw, h, w = self._ensure_keepout_cache(yaml_p, pgm_p)
            row, col = world_to_keepout_rc(x, y, ox, oy, oyaw, res, h)
            return keepout_cell_blocked(occ_mask, row, col, h, w)
        except Exception:
            return False

    @staticmethod
    def _mask_has_within_radius(mask, row: int, col: int, h: int, w: int, rad: int) -> bool:
        r0, r1 = max(0, row - rad), min(h - 1, row + rad)
        c0, c1 = max(0, col - rad), min(w - 1, col + rad)
        return any(row_has_mask_rad(mask, row, col, rr, c0, c1, rad * rad) for rr in range(r0, r1 + 1))

    def _in_live_added_obs(self, row: int, col: int, h: int, w: int, res: float) -> bool:
        added = getattr(self, "_env_added_mask", None)
        if not added_mask_present(added, h, w):
            return False
        filt = self._filter_live_added_clusters(added, min_cells=6) if hasattr(self, "_filter_live_added_clusters") else added
        return bool(np.any(filt)) and self._mask_has_within_radius(filt, row, col, h, w, max(1, int(round(0.15 / max(1e-6, res)))))

    def _point_live_clearance(self, wx: float, wy: float) -> tuple:
        """Return (clearance_m, in_live_obs) for world point (wx, wy) on the live plan map."""
        smap = self._get_live_plan_map(self._load_static_map())
        if smap is None:
            return (9.9, False)
        res, ox, oy, h, w = float(smap["res"]), float(smap["ox"]), float(smap["oy"]), int(smap["h"]), int(smap["w"])
        col, row = int(round((float(wx) - ox) / res)), int(round((h - 1) - (float(wy) - oy) / res))
        if not (0 <= row < h and 0 <= col < w):
            return (0.0, False)
        d_m = float(smap["dist_map"][row, col]) if smap["free"][row, col] else 0.0
        return (d_m, self._in_live_added_obs(row, col, h, w, res))

    def _hit_is_static_wall(self, smap, hx: float, hy: float, wall_ignore_m: float) -> bool:
        if smap is None:
            return False
        dmap = getattr(self, "_env_struct_dist_map", None)
        if dmap is None or dmap.shape != (smap["h"], smap["w"]):
            dmap = smap["dist_map"]
        col = int(round((hx - smap["ox"]) / float(smap["res"])))
        row = (smap["h"] - 1) - int(round((hy - smap["oy"]) / float(smap["res"])))
        return in_static_wall_cell(dmap, row, col, smap["h"], smap["w"], wall_ignore_m)

    def _append_non_wall_hit(self, hits: list, smap, tx_s: float, ty_s: float, rth: float, deg: int, r: float, wall_ignore_m: float) -> None:
        hx, hy = scan_hit_world(tx_s, ty_s, rth, deg, r)
        if not self._hit_is_static_wall(smap, hx, hy, wall_ignore_m):
            hits.append((hx, hy))

    def _non_wall_scan_hits(self, rx: float, ry: float, rth: float) -> list:
        hw = self._robot_half_w()
        wall_ignore_m = min(0.18, max(0.08, hw + 0.012)) if self.motion_profile == "edge" else min(0.16, max(0.08, hw - 0.008))
        smap = self._load_static_map()
        lx_off, ly_off = self._laser_offset()
        ca_s, sa_s = math.cos(rth), math.sin(rth)
        tx_s, ty_s = rx + ca_s * lx_off - sa_s * ly_off, ry + sa_s * lx_off + ca_s * ly_off
        hits = []
        r_min = float(getattr(self, "lds_min_range_m", 0.16))
        for deg, r in filter(lambda dr: scan_range_valid(dr[1], r_min), enumerate(list(self.last_ranges))):
            self._append_non_wall_hit(hits, smap, tx_s, ty_s, rth, deg, r, wall_ignore_m)
        return hits

    @staticmethod
    def _closest_poly_projection(pts: list, rx: float, ry: float) -> list:
        cands = ((proj_dist2_to_seg(rx, ry, pts[i], pts[i + 1]), i) for i in range(len(pts) - 1))
        (_d2, best_proj), best_i = min(cands, key=lambda item: item[0][0])
        return [best_proj] + [(float(p[0]), float(p[1])) for p in pts[best_i + 1 :]]

    @staticmethod
    def _sample_corridor_seg(a: tuple, b: tuple, sa: float, sb: float, s_end: float) -> list:
        seg_l = sb - sa
        if seg_l < 1e-6 or sb < 0.20 or sa > s_end:
            return []
        ux, uy, n_sub, out = (b[0] - a[0]) / seg_l, (b[1] - a[1]) / seg_l, max(1, int(math.ceil(seg_l / 0.10))), []
        for k in range(n_sub + 1):
            maybe_add_corridor_smp(out, a[0], a[1], b[0], b[1], sa, seg_l, k / float(n_sub), s_end, ux, uy)
        return out

    @classmethod
    def _sample_ahead_corridor(cls, pts: list, rx: float, ry: float, lookahead_m: float) -> list:
        rem_poly = cls._closest_poly_projection(pts, rx, ry)
        cum_s = [0.0]
        for (ax, ay), (bx, by) in zip(rem_poly[:-1], rem_poly[1:]):
            cum_s.append(cum_s[-1] + math.hypot(bx - ax, by - ay))
        s_end = min(float(lookahead_m), cum_s[-1] - 0.10)
        if s_end < 0.20:
            return []
        samples = []
        for idx_seg, (a, b) in enumerate(zip(rem_poly[:-1], rem_poly[1:])):
            samples.extend(cls._sample_corridor_seg(a, b, cum_s[idx_seg], cum_s[idx_seg + 1], s_end))
        return samples

    @staticmethod
    def _nearest_corridor_sample(hx: float, hy: float, samples: list, corridor_r2: float):
        if not samples:
            return None
        d2_min, best_sample = min(((hx - s[0]) ** 2 + (hy - s[1]) ** 2, s) for s in samples)
        return (best_sample, d2_min) if d2_min <= corridor_r2 else None

    def _robot_half_w(self) -> float:
        from chassis_geom import chassis_half_w_m
        return chassis_half_w_m(getattr(self, "kinematics", None))

    def _wall_side_sign(self) -> int:
        from chassis_geom import normalize_wall_sensor, wall_side_sign
        return wall_side_sign(normalize_wall_sensor(getattr(self, "kinematics", None)))

    def _hit_blocks_corridor(self, hx: float, hy: float, samples: list, is_edge: bool, corridor_r2: float):
        found = self._nearest_corridor_sample(hx, hy, samples, corridor_r2)
        if found is None:
            return None
        (sx, sy, s_val, ux, uy), d2_min = found
        if not is_edge:
            dc_r = max(0.10, self._robot_half_w() + 0.007)
            return (s_val, d2_min <= dc_r * dc_r and s_val <= 1.25)
        return edge_hit_corridor((hx - sx) * ux + (hy - sy) * uy, (hx - sx) * (-uy) + (hy - sy) * ux, s_val, wall_side_sign=self._wall_side_sign(), d_half_w=self._robot_half_w())

    def _scan_blocked_ready(self, pts: list) -> bool:
        return bool(pts and len(pts) >= 2 and self._last_scan_ts > 0 and (time.monotonic() - self._last_scan_ts) <= 4.0)

    def _corridor_radius(self) -> float:
        hw = self._robot_half_w()
        if self.motion_profile == "edge":
            return max(0.08, hw - 0.013)
        return max(0.09, hw - 0.003) if self.motion_profile == "clean" else max(0.10, hw + 0.012)

    def _tally_corridor_hits(self, hits: list, samples: list, is_edge: bool, r2: float) -> tuple:
        hit_count, min_s, dead_center = 0, 1e9, False
        for hx, hy in hits:
            hit_count, min_s, dead_center = tallies_step(hit_count, min_s, dead_center, self._hit_blocks_corridor(hx, hy, samples, is_edge, r2))
        return hit_count, min_s, dead_center

    def _path_blocked_by_scan(self, pts: list, lookahead_m: float = 1.25) -> tuple:
        """Check whether live non-wall LIDAR hits block upcoming points along pts."""
        if not self._scan_blocked_ready(pts):
            return (False, 0.0, 0)
        rx, ry, rth = float(self.amcl_pose[0]), float(self.amcl_pose[1]), float(self.amcl_pose[2])
        hits = self._non_wall_scan_hits(rx, ry, rth)
        samples = self._sample_ahead_corridor(pts, rx, ry, lookahead_m) if hits else []
        if not samples:
            return (False, 0.0, 0)
        return clear_or_hit_msg(*self._tally_corridor_hits(hits, samples, self.motion_profile == "edge", self._corridor_radius() ** 2))

    @staticmethod
    def _round_path_pts(pts: list) -> list:
        return [[round(float(px), 3), round(float(py), 3)] for px, py in pts]

    @staticmethod
    def _format_path_cmd(pts: list, final_yaw: float, has_yaw: bool, mid_goal: bool) -> str:
        pts_str = " ".join(f"{px:.3f},{py:.3f}" for px, py in pts)
        flags = (1 if has_yaw else 0) | (2 if mid_goal else 0)
        return f"#PATH {flags} {final_yaw:.4f} {pts_str}"

    def _send_path_to_esp(self, pts: list, final_yaw: float, has_yaw: bool, mid_goal: bool = False) -> bool:
        if getattr(self, "_goal_dock_power_blocked", lambda: False)():
            self.get_logger().warning("Blocked #PATH send while docked on external power")
            return False
        cmd = self._format_path_cmd(pts, final_yaw, has_yaw, mid_goal)
        ok = self._send_line(cmd)
        if ok:
            self.active_nav_path = self._round_path_pts(pts)
        self.get_logger().info(f"Sent #PATH ({len(pts)} pts, ok={ok}, yaw={has_yaw}:{final_yaw:.2f}, mid={mid_goal}): {cmd[:140]}")
        return bool(ok)

    def _plan_aborted(self) -> bool:
        from driver.dock_controller_helpers import dock_hazard_active
        return bool(self.goal_cancel_ev.is_set() or not self.engaged or dock_hazard_active(self))

    def _try_nudge_goal(self, rx: float, ry: float, x: float, y: float, yaw: float) -> list:
        cands = sorted([(x + 0.20, y), (x - 0.20, y), (x, y + 0.20), (x, y - 0.20)], key=lambda c: math.hypot(c[0] - rx, c[1] - ry))
        done, pts, i = False, [], 0
        while i < len(cands) and not done:
            done, pts = nudge_step_try(self, cands[i][0], cands[i][1], yaw)
            i += 1
        return pts

    def _recovery_escape_plan(self, x: float, y: float, yaw: float, bumped_front: bool, fwd_min: float) -> list:
        from chassis_geom import turret_extent_front_m
        self.get_logger().info("Plan recovery tier 2: escaping to open LIDAR space")
        t_front = turret_extent_front_m(getattr(self, "kinematics", None))
        if self._escape_open_space(prefer_back=(bumped_front or fwd_min < max(0.26, t_front + 0.02))):
            self._clear_costmaps()
            return self._compute_global_path(x, y, yaw)
        return []

    def _recovery_spin_plan(self, x: float, y: float, yaw: float) -> list:
        if self.motion_profile == "clean" or float(getattr(self, "_last_chamfer_err", 9.9)) < 0.080:
            return []
        self.get_logger().info("Plan recovery tier 3: spin relocalize")
        self._spin_relocalize()
        return self._compute_global_path(x, y, yaw)

    def _recovery_front_min(self) -> float:
        if len(self.last_ranges) < 360:
            return 9.9
        r_min = float(getattr(self, "lds_min_range_m", 0.16))
        raw_vals = (self.last_ranges[d % 360] for d in range(-18, 19))
        vals = list(filter(lambda v: math.isfinite(v) and v >= r_min, raw_vals))
        return min(vals) if vals else 9.9

    def _is_start_tight(self, rob_clr: float, goal_clr: float, goal_live_obs: bool, fwd_min: float, bumped_front: bool) -> bool:
        return start_tight_flags(rob_clr, goal_clr, goal_live_obs, fwd_min, bumped_front)

    def _recovery_context(self, x: float, y: float, allow_goal_nudge: bool) -> dict:
        rx, ry = float(self.amcl_pose[0]), float(self.amcl_pose[1])
        rob_clr, _ = self._point_live_clearance(rx, ry)
        goal_clr, goal_live_obs = self._point_live_clearance(x, y)
        fwd_min, bumped_front = self._recovery_front_min(), bool(int(getattr(self, "last_bump_event_mask", 0)) & 15)
        tight = self._is_start_tight(rob_clr, goal_clr, goal_live_obs, fwd_min, bumped_front)
        return {"rx": rx, "ry": ry, "fwd_min": fwd_min, "bumped_front": bumped_front, "tight": tight, "nudged_early": allow_goal_nudge and (goal_clr < 0.14 or goal_live_obs)}

    def _plan_recovery_tiers(self, x: float, y: float, yaw: float, allow_goal_nudge: bool) -> list:
        rc = self._recovery_context(x, y, allow_goal_nudge)
        steps = (
            (rc["nudged_early"], lambda: self._try_nudge_goal(rc["rx"], rc["ry"], x, y, yaw)),
            (rc["tight"], lambda: self._recovery_escape_plan(x, y, yaw, rc["bumped_front"], rc["fwd_min"])),
            (True, lambda: self._recovery_spin_plan(x, y, yaw)),
            (allow_goal_nudge and not rc["nudged_early"], lambda: self._try_nudge_goal(rc["rx"], rc["ry"], x, y, yaw)),
        )
        done, pts, i = False, [], 0
        while i < len(steps) and not done:
            done, pts = recovery_step_run(self, steps[i][0], steps[i][1])
            i += 1
        return pts

    def _try_direct_plan(self, x: float, y: float, yaw: float):
        pts = self._compute_global_path(x, y, yaw)
        return (True, pts) if (pts or self._plan_aborted()) else (False, [])

    def _relocalize_and_plan(self, x: float, y: float, yaw: float) -> tuple:
        if not self._auto_relocalize_if_drifted(force_global=False).get("reseeded"):
            return (False, [])
        return self._try_direct_plan(x, y, yaw)

    def _plan_with_recovery(self, x: float, y: float, yaw: float, allow_goal_nudge: bool = True) -> list:
        """Tiered global planner: direct -> clear costmaps -> local relocalize -> escape -> spin -> nudge."""
        done, pts = self._try_direct_plan(x, y, yaw)
        if done:
            return pts
        self.get_logger().info("Plan recovery tier 1: clearing costmaps & refreshing scan")
        self._clear_costmaps(keep_bumpers=True, drop_nearby_confirmed_m=0.0)
        self._wait_fresh_scan(timeout=2.5)
        done, pts = self._try_direct_plan(x, y, yaw)
        if done:
            return pts
        done, pts = self._relocalize_and_plan(x, y, yaw)
        return pts if done else self._plan_recovery_tiers(x, y, yaw, allow_goal_nudge)

    def _detour_still_widening(self, pts: list, rx: float, ry: float, ls_xy: tuple, goal_xy: tuple, margin_m: float = 0.12) -> bool:
        """True if the active Nav2 detour ahead still curves further away from the wall line."""
        if not pts or ls_xy is None:
            return False
        wall_line = [ls_xy, goal_xy]
        ci = min(range(len(pts)), key=lambda i: math.hypot(float(pts[i][0]) - rx, float(pts[i][1]) - ry))
        cur_perp = self._point_to_polyline_dist(rx, ry, wall_line)
        ahead_max_perp = max((self._point_to_polyline_dist(float(px), float(py), wall_line) for px, py in pts[ci : ci + 18]), default=cur_perp)
        return ahead_max_perp > (cur_perp + float(margin_m))

    @staticmethod
    def _path_initial_heading(pts: list, rx: float, ry: float, min_step_m: float = 0.25):
        """Unit heading vector along initial segment of pts starting from (rx, ry)."""
        if not pts:
            return None
        chosen = next(filter(lambda p: math.hypot(float(p[0]) - rx, float(p[1]) - ry) >= min_step_m, pts), pts[-1])
        dx, dy = float(chosen[0]) - rx, float(chosen[1]) - ry
        d = math.hypot(dx, dy)
        return None if d < 0.05 else (dx / d, dy / d)
