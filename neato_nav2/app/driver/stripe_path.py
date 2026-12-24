# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Nav2 global planning, keepout checks, scan blockage detection, and recovery planning."""

import json
import math
import os
import threading
import time

from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import ComputePathToPose
import numpy as np
from PIL import Image

from driver.geom_utils import yaw_to_quat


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

        def on_goal(f):
            gh = f.result()
            if not gh or not gh.accepted:
                ev.set()
                return
            gh.get_result_async().add_done_callback(lambda rf: (holder.update({"res": rf.result().result}), ev.set()))

        fut.add_done_callback(on_goal)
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

    def _downsample_global_poses(self, poses: list) -> list:
        raw = self._trim_raw_ends([(p.pose.position.x, p.pose.position.y) for p in poses])
        if not raw:
            return []
        sampled = [raw[0]]
        for px, py in raw[1:-1]:
            if math.hypot(px - sampled[-1][0], py - sampled[-1][1]) >= 0.15:
                sampled.append((px, py))
        if math.hypot(raw[-1][0] - sampled[-1][0], raw[-1][1] - sampled[-1][1]) > 0.03 or len(sampled) == 1:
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
        best2 = 1e12
        for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
            sx, sy = float(bx) - float(ax), float(by) - float(ay)
            seg2 = sx * sx + sy * sy
            t = 0.0 if seg2 <= 1e-9 else max(0.0, min(1.0, ((rx - float(ax)) * sx + (ry - float(ay)) * sy) / seg2))
            qx, qy = float(ax) + t * sx, float(ay) + t * sy
            best2 = min(best2, (rx - qx) ** 2 + (ry - qy) ** 2)
        return math.sqrt(best2)

    def _load_keepout_mask_cache(self, yaml_p: str, pgm_p: str, mt: float):
        res, ox, oy = 0.05, 0.0, 0.0
        with open(yaml_p, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("resolution:"):
                    res = float(ln.split(":", 1)[1])
                elif ln.startswith("origin:"):
                    orig = json.loads(ln.split(":", 1)[1])
                    ox, oy = float(orig[0]), float(orig[1])
        with Image.open(pgm_p) as im:
            arr = np.array(im.convert("L"))
        h, w = arr.shape
        self._keepout_mask_cache = (arr, res, ox, oy, h, w)
        self._keepout_mask_mtime = mt

    def _ensure_keepout_cache(self, yaml_p: str, pgm_p: str):
        mt = os.path.getmtime(pgm_p)
        if self._keepout_mask_cache is None or mt != self._keepout_mask_mtime:
            self._load_keepout_mask_cache(yaml_p, pgm_p, mt)
        return self._keepout_mask_cache

    def _is_world_keepout(self, x: float, y: float) -> bool:
        """Return True if world point (x, y) falls inside an enabled keepout zone."""
        yaml_p, pgm_p = "/data/maps/keepout_mask.yaml", "/data/maps/keepout_mask.pgm"
        if not (os.path.exists(yaml_p) and os.path.exists(pgm_p)):
            return False
        try:
            arr, res, ox, oy, h, w = self._ensure_keepout_cache(yaml_p, pgm_p)
            col, row = int(round((x - ox) / res)), int(round((h - 1) - (y - oy) / res))
            return True if not (0 <= row < h and 0 <= col < w) else (int(arr[row, col]) < 200)
        except Exception:
            return False

    @staticmethod
    def _mask_has_within_radius(mask, row: int, col: int, h: int, w: int, rad: int) -> bool:
        rad2 = rad * rad
        r0, r1 = max(0, row - rad), min(h - 1, row + rad)
        c0, c1 = max(0, col - rad), min(w - 1, col + rad)
        for rr in range(r0, r1 + 1):
            dr2 = (rr - row) * (rr - row)
            for cc in range(c0, c1 + 1):
                if dr2 + (cc - col) * (cc - col) <= rad2 and mask[rr, cc]:
                    return True
        return False

    def _in_live_added_obs(self, row: int, col: int, h: int, w: int, res: float) -> bool:
        added = getattr(self, "_env_added_mask", None)
        if added is None or added.shape != (h, w) or not np.any(added):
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
        # Prefer structural wall distance map so shifted movable furniture still triggers avoidance.
        dmap = getattr(self, "_env_struct_dist_map", None)
        if dmap is None or dmap.shape != (smap["h"], smap["w"]):
            dmap = smap["dist_map"]
        col = int(round((hx - smap["ox"]) / float(smap["res"])))
        row = (smap["h"] - 1) - int(round((hy - smap["oy"]) / float(smap["res"])))
        return 0 <= row < smap["h"] and 0 <= col < smap["w"] and float(dmap[row, col]) < wall_ignore_m

    def _non_wall_scan_hits(self, rx: float, ry: float, rth: float) -> list:
        smap = self._load_static_map()
        wall_ignore_m = 0.18 if self.motion_profile == "edge" else 0.16
        lx_off, ly_off = self._laser_offset()
        ca_s, sa_s = math.cos(rth), math.sin(rth)
        tx_s, ty_s = rx + ca_s * lx_off - sa_s * ly_off, ry + sa_s * lx_off + ca_s * ly_off
        hits = []
        for deg, r in enumerate(list(self.last_ranges)):
            if not (0.16 <= r <= 2.20 and math.isfinite(r)):
                continue
            ang = rth + math.radians(deg)
            hx, hy = tx_s + r * math.cos(ang), ty_s + r * math.sin(ang)
            if not self._hit_is_static_wall(smap, hx, hy, wall_ignore_m):
                hits.append((hx, hy))
        return hits

    @staticmethod
    def _closest_poly_projection(pts: list, rx: float, ry: float) -> list:
        best_i, best_proj, best_d2 = 0, (float(pts[0][0]), float(pts[0][1])), 1e9
        for i in range(len(pts) - 1):
            ax, ay, bx, by = float(pts[i][0]), float(pts[i][1]), float(pts[i + 1][0]), float(pts[i + 1][1])
            vx, vy = bx - ax, by - ay
            l2 = vx * vx + vy * vy
            t = 0.0 if l2 < 1e-9 else max(0.0, min(1.0, ((rx - ax) * vx + (ry - ay) * vy) / l2))
            px, py = ax + t * vx, ay + t * vy
            d2 = (rx - px) ** 2 + (ry - py) ** 2
            if d2 < best_d2:
                best_d2, best_i, best_proj = d2, i, (px, py)
        return [best_proj] + [(float(p[0]), float(p[1])) for p in pts[best_i + 1 :]]

    @staticmethod
    def _sample_corridor_seg(a: tuple, b: tuple, sa: float, sb: float, s_end: float) -> list:
        seg_l = sb - sa
        if seg_l < 1e-6 or sb < 0.20 or sa > s_end:
            return []
        ax, ay, bx, by = a[0], a[1], b[0], b[1]
        ux, uy = (bx - ax) / seg_l, (by - ay) / seg_l
        n_sub = max(1, int(math.ceil(seg_l / 0.10)))
        out = []
        for k in range(n_sub + 1):
            frac = k / float(n_sub)
            s_val = sa + frac * seg_l
            if 0.20 <= s_val <= s_end:
                out.append((ax + frac * (bx - ax), ay + frac * (by - ay), s_val, ux, uy))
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
        best_sample, d2_min = None, 1e9
        for smp in samples:
            d2 = (hx - smp[0]) ** 2 + (hy - smp[1]) ** 2
            if d2 < d2_min:
                d2_min, best_sample = d2, smp
        return None if (best_sample is None or d2_min > corridor_r2) else (best_sample, d2_min)

    def _hit_blocks_corridor(self, hx: float, hy: float, samples: list, is_edge: bool, corridor_r2: float):
        found = self._nearest_corridor_sample(hx, hy, samples, corridor_r2)
        if found is None:
            return None
        (sx, sy, s_val, ux, uy), d2_min = found
        if not is_edge:
            return (s_val, d2_min <= 0.175 * 0.175 and s_val <= 1.25)
        along, lat = (hx - sx) * ux + (hy - sy) * uy, (hx - sx) * (-uy) + (hy - sy) * ux
        return (s_val, abs(lat) <= 0.105 and s_val <= 0.85) if (abs(along) <= 0.11 and -0.110 <= lat <= 0.150) else None

    def _scan_blocked_ready(self, pts: list) -> bool:
        return bool(pts and len(pts) >= 2 and self._last_scan_ts > 0 and (time.monotonic() - self._last_scan_ts) <= 4.0)

    def _corridor_radius(self) -> float:
        if self.motion_profile == "edge":
            return 0.155
        return 0.165 if self.motion_profile == "clean" else 0.180

    def _tally_corridor_hits(self, hits: list, samples: list, is_edge: bool, r2: float) -> tuple:
        hit_count, min_s, dead_center = 0, 1e9, False
        for hx, hy in hits:
            res = self._hit_blocks_corridor(hx, hy, samples, is_edge, r2)
            if res is not None:
                hit_count, min_s, dead_center = hit_count + 1, min(min_s, res[0]), dead_center or res[1]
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
        hit_count, min_s, dead_center = self._tally_corridor_hits(hits, samples, self.motion_profile == "edge", self._corridor_radius() ** 2)
        return (True, min_s, hit_count) if (hit_count >= 4 or (dead_center and hit_count >= 2)) else (False, 0.0, 0)

    def _send_path_to_esp(self, pts: list, final_yaw: float, has_yaw: bool, mid_goal: bool = False):
        self.active_nav_path = [[round(float(px), 3), round(float(py), 3)] for px, py in pts]
        pts_str = " ".join(f"{px:.3f},{py:.3f}" for px, py in pts)
        flags = (1 if has_yaw else 0) | (2 if mid_goal else 0)
        cmd = f"#PATH {flags} {final_yaw:.4f} {pts_str}"
        ok = self._send_line(cmd)
        self.get_logger().info(f"Sent #PATH ({len(pts)} pts, ok={ok}, yaw={has_yaw}:{final_yaw:.2f}, mid={mid_goal}): {cmd[:140]}")

    def _plan_aborted(self) -> bool:
        return bool(self.goal_cancel_ev.is_set() or not self.engaged or self.wheel_drops)

    def _try_nudge_goal(self, rx: float, ry: float, x: float, y: float, yaw: float) -> list:
        cands = sorted(
            [(x + 0.20, y), (x - 0.20, y), (x, y + 0.20), (x, y - 0.20)],
            key=lambda c: math.hypot(c[0] - rx, c[1] - ry),
        )
        for nx, ny in cands:
            if self._plan_aborted():
                return []
            if hasattr(self, "_is_world_keepout") and self._is_world_keepout(nx, ny):
                continue
            p = self._compute_global_path(nx, ny, yaw)
            if p:
                self.get_logger().info(f"Plan recovery tier 4: nudged goal to ({nx:.2f}, {ny:.2f})")
                return p
        return []

    def _recovery_escape_plan(self, x: float, y: float, yaw: float, bumped_front: bool, fwd_min: float) -> list:
        self.get_logger().info("Plan recovery tier 2: escaping to open LIDAR space")
        if self._escape_open_space(prefer_back=(bumped_front or fwd_min < 0.26)):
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
        vals = [self.last_ranges[d % 360] for d in range(-18, 19) if math.isfinite(self.last_ranges[d % 360]) and self.last_ranges[d % 360] > 0.14]
        return min(vals) if vals else 9.9

    def _is_start_tight(self, rob_clr: float, goal_clr: float, goal_live_obs: bool, fwd_min: float, bumped_front: bool) -> bool:
        start_trapped = (not goal_live_obs) and goal_clr >= 0.22 and rob_clr < 0.35
        return rob_clr < 0.26 or fwd_min < 0.28 or bumped_front or start_trapped

    def _recovery_context(self, x: float, y: float, allow_goal_nudge: bool) -> dict:
        rx, ry = float(self.amcl_pose[0]), float(self.amcl_pose[1])
        rob_clr, _ = self._point_live_clearance(rx, ry)
        goal_clr, goal_live_obs = self._point_live_clearance(x, y)
        fwd_min = self._recovery_front_min()
        bumped_front = bool(int(getattr(self, "last_bump_event_mask", 0)) & 15)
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
        for enabled, fn in steps:
            if not enabled or self._plan_aborted():
                continue
            pts = fn()
            if pts or self._plan_aborted():
                return pts
        return []

    def _try_direct_plan(self, x: float, y: float, yaw: float):
        pts = self._compute_global_path(x, y, yaw)
        return (True, pts) if (pts or self._plan_aborted()) else (False, [])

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
        if self._auto_relocalize_if_drifted(force_global=False).get("reseeded"):
            done, pts = self._try_direct_plan(x, y, yaw)
            if done:
                return pts
        return self._plan_recovery_tiers(x, y, yaw, allow_goal_nudge)

    def _detour_still_widening(self, pts: list, rx: float, ry: float, ls_xy: tuple, goal_xy: tuple, margin_m: float = 0.12) -> bool:
        """True if the active Nav2 detour ahead still curves further away from the wall line."""
        if not pts or ls_xy is None:
            return False
        wall_line = [ls_xy, goal_xy]
        ci = min(range(len(pts)), key=lambda i: math.hypot(float(pts[i][0]) - rx, float(pts[i][1]) - ry))
        cur_perp = self._point_to_polyline_dist(rx, ry, wall_line)
        ahead_max_perp = max(
            (self._point_to_polyline_dist(float(px), float(py), wall_line) for px, py in pts[ci : ci + 18]),
            default=cur_perp,
        )
        return ahead_max_perp > (cur_perp + float(margin_m))

    @staticmethod
    def _path_initial_heading(pts: list, rx: float, ry: float, min_step_m: float = 0.25):
        """Unit heading vector along initial segment of pts starting from (rx, ry)."""
        if not pts:
            return None
        chosen = next(((float(px), float(py)) for px, py in pts if math.hypot(float(px) - rx, float(py) - ry) >= min_step_m), (float(pts[-1][0]), float(pts[-1][1])))
        dx, dy = chosen[0] - rx, chosen[1] - ry
        d = math.hypot(dx, dy)
        return None if d < 0.05 else (dx / d, dy / d)
