# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Bumper obstacle recording, differential classification, costmap clear, and LIDAR escape."""

import math
import struct
import sys
import threading
import time

from nav2_msgs.srv import ClearEntireCostmap
from sensor_msgs.msg import PointCloud2, PointField

from chassis_geom import (
    _opt_float, chassis_front_x_m, chassis_half_w_m, chassis_point_clearance,
    chassis_radius_m, chassis_rear_radius_m, normalize_chassis_shape,
    normalize_wall_sensor, turret_extent_front_m, turret_extent_rear_m,
)
from driver.bumper_sensors_helpers import (
    apply_conf_penalty, apply_mask_penalty, both_front_dict, build_bumper_pc2_data, bump_pose_close,
    clamped_diff_ratio, confirmed_near_angle, corner_or_single_dict, escape_back_cmd, escape_front_penalty,
    escape_move_mm, filter_confirmed_far, filter_recent_ts, front_side_from_flags, is_outer_corner_flags,
    maybe_append_confirmed, recent_bump_fresh, scan_sector_vals, should_reverse_escape_rear, side_bumper_pts, side_mask_dict,
)
from driver.geom_utils import wrap_angle


class BumperSensorsMixin:
    @staticmethod
    def _build_pc2_msg(pts: list, stamp, pc_cls, pf_cls):
        pc = pc_cls()
        pc.header.stamp, pc.header.frame_id = stamp, "map"
        pc.height, pc.width = 1, len(pts)
        pc.fields = [pf_cls(name=n, offset=o, datatype=pf_cls.FLOAT32, count=1) for n, o in (("x", 0), ("y", 4), ("z", 8))]
        pc.is_bigendian, pc.point_step, pc.row_step, pc.is_dense = False, 12, 12 * len(pts), True
        pc.data = build_bumper_pc2_data(pts, struct.pack)
        return pc

    def _collect_bumper_cloud_pts(self, now: float) -> list:
        with self._bumper_lock:
            self._bumper_hits = filter_recent_ts(self._bumper_hits, now, 180.0, 120)
            self._confirmed_obstacles = filter_recent_ts(getattr(self, "_confirmed_obstacles", []), now, 900.0, 240)
            return list(self._bumper_hits) + [(0.0, mx, my) for _, mx, my in self._confirmed_obstacles]

    def _publish_bumper_cloud(self):
        """Publish active transient + confirmed low-obstacle bumper hits to /bumper_obstacles."""
        pts = self._collect_bumper_cloud_pts(time.monotonic())
        if not pts:
            return
        nd_mod = sys.modules.get("vacra_driver")
        msg = self._build_pc2_msg(pts, self.get_clock().now().to_msg(), getattr(nd_mod, "PointCloud2", PointCloud2), getattr(nd_mod, "PointField", PointField))
        self.pub_bumper_cloud.publish(msg)

    @staticmethod
    def _both_front_side_sign(ls: bool, rs: bool, lead_bit: int) -> float:
        return front_side_from_flags(ls, rs, lead_bit)

    @classmethod
    def _classify_both_front(cls, ls: bool, rs: bool, lead_bit: int, diff_ms) -> dict:
        side_sign = cls._both_front_side_sign(ls, rs, lead_bit)
        ratio = clamped_diff_ratio(ls, rs, diff_ms, abs(side_sign) > 1e-9)
        return both_front_dict(side_sign, ratio)

    @staticmethod
    def _is_outer_corner(lf: bool, rf: bool, ls: bool, rs: bool) -> bool:
        return is_outer_corner_flags(lf, rf, ls, rs)

    @staticmethod
    def _side_or_other_bumper(mask: int) -> dict:
        return side_mask_dict(mask)

    @classmethod
    def _front_corner_or_single(cls, lf: bool, rf: bool, ls: bool, rs: bool):
        return corner_or_single_dict(lf, rf, ls, rs)

    def _eff_bump_timing(self, lead_bit, diff_ms) -> tuple:
        lb = int(getattr(self, "last_bump_lead_bit", 0) or 0) if lead_bit is None else lead_bit
        dm = getattr(self, "last_bump_diff_ms", None) if diff_ms is None else diff_ms
        return lb, dm

    def _classify_front_bumper_differential(self, mask: int, lead_bit: int = None, diff_ms: float = None) -> dict:
        """Classify bumper switch asymmetry into side_sign, diff_ratio [0..1], and contact kind."""
        lead_bit, eff_diff = self._eff_bump_timing(lead_bit, diff_ms)
        ls, rs = bool(mask & 1), bool(mask & 8)
        hit = self._front_corner_or_single(bool(mask & 2), bool(mask & 4), ls, rs)
        if hit is not None:
            return hit
        return self._classify_both_front(ls, rs, lead_bit, eff_diff) if (mask & 2) else self._side_or_other_bumper(mask)

    def _side_bumper_local_points(self, mask: int, d_front_x: float = 0.162, d_half_w: float = 0.168) -> list:
        ws = normalize_wall_sensor(getattr(self, "kinematics", None))
        return side_bumper_pts(mask, self.motion_profile, d_front_x=d_front_x, d_half_w=d_half_w, wall_sensor=ws)

    def _bumper_local_points(self, mask: int, lead_bit: int = None, diff_ms: float = None) -> list:
        """Return robot-frame bumper contact points (lx, ly) for active bitmask."""
        from driver.bumper_sensors_helpers import dshape_bumper_pts
        fb = self._classify_front_bumper_differential(mask, lead_bit=lead_bit, diff_ms=diff_ms)
        kin = getattr(self, "kinematics", None) or {}
        if normalize_chassis_shape(kin) == "round":
            r = chassis_radius_m(kin)
            return self._round_bumper_local_points(fb, r, mask)
        fx = chassis_front_x_m(kin) if kin.get("d_front_x") is not None else 0.162
        hw = chassis_half_w_m(kin)
        return dshape_bumper_pts(fb, fx, hw) or self._side_bumper_local_points(mask, fx, hw)

    def _round_bumper_local_points(self, fb: dict, r: float, mask: int) -> list:
        diag = round(r * 0.7071, 3)
        fixed = {
            "outer_corner": [(diag, fb["side_sign"] * diag)],
            "single_front": [(round(r * 0.866, 3), fb["side_sign"] * round(r * 0.5, 3))],
            "lead_lag_front": [(round(r * 0.96, 3), fb["side_sign"] * round(r * (0.15 + 0.45 * fb["diff_ratio"]), 3))],
            "center_frontal": [(round(r, 3), round(-0.35 * r, 3)), (round(r, 3), 0.0), (round(r, 3), round(0.35 * r, 3))],
        }
        return fixed.get(fb["kind"]) or self._side_bumper_local_points(mask, r, r)

    def _bumper_contact_points(self, mask: int, lead_bit: int = None, diff_ms: float = None) -> list:
        """Compute map-frame bumper contact points for bitmask at current pose."""
        rx, ry, ryaw = float(self.amcl_pose[0]), float(self.amcl_pose[1]), float(self.amcl_pose[2])
        local_pts = self._bumper_local_points(mask, lead_bit=lead_bit, diff_ms=diff_ms)
        ca, sa = math.cos(ryaw), math.sin(ryaw)
        return [(rx + lx * ca - ly * sa, ry + lx * sa + ly * ca) for lx, ly in local_pts]

    def _append_confirmed_obstacles(self, confirmed_pts: list, now: float):
        if not hasattr(self, "_confirmed_obstacles"):
            self._confirmed_obstacles = []
        for mx, my in confirmed_pts:
            maybe_append_confirmed(self._confirmed_obstacles, now, mx, my)

    def _maybe_stamp_confirmed_bumper(self, confirmed: bool, confirmed_pts: list):
        if confirmed and confirmed_pts and float(getattr(self, "_last_chamfer_inlier", 1.0)) >= 0.40:
            self._stamp_confirmed_obstacle_to_live_env(confirmed_pts)

    def _is_active_bumper_mode(self) -> bool:
        return self.mode == "nav" and bool(self.engaged) and self.busy_maneuver != "dock_backup"

    def _store_bumper_pts(self, pts: list, confirmed: bool, confirmed_pts: list) -> None:
        now = time.monotonic()
        with self._bumper_lock:
            self._bumper_hits.extend((now, mx, my) for mx, my in pts)
            if confirmed and confirmed_pts:
                self._append_confirmed_obstacles(confirmed_pts, now)

    def _record_bumper_obstacle(self, mask: int, confirmed: bool = False):
        """Record low-obstacle contact point(s) in map frame and publish to bumper_layer."""
        if not self._is_active_bumper_mode():
            return
        pts = self._bumper_contact_points(mask)
        rx, ry = float(self.amcl_pose[0]), float(self.amcl_pose[1])
        kin = getattr(self, "kinematics", None) or {}
        min_r = max(0.06, min(0.16, chassis_half_w_m(kin) * 0.85))
        confirmed_pts = list(filter(lambda p: math.hypot(p[0] - rx, p[1] - ry) >= min_r, pts))
        self._store_bumper_pts(pts, confirmed, confirmed_pts)
        self._publish_bumper_cloud()
        self._maybe_stamp_confirmed_bumper(confirmed, confirmed_pts)

    def _record_rear_obstacle(self):
        """Record a rear un-bumpered contact point in map frame and publish to bumper_layer."""
        if not self._is_active_bumper_mode():
            return
        kin = getattr(self, "kinematics", None) or {}
        rr = -abs(chassis_rear_radius_m(kin if isinstance(kin, dict) else None))
        rx, ry, ryaw = float(self.amcl_pose[0]), float(self.amcl_pose[1]), float(self.amcl_pose[2])
        ca, sa, now = math.cos(ryaw), math.sin(ryaw), time.monotonic()
        with self._bumper_lock:
            self._bumper_hits.extend((now, rx + lx * ca - ly * sa, ry + lx * sa + ly * ca) for lx, ly in ((rr, -0.08), (rr, 0.0), (rr, 0.08)))
        self._publish_bumper_cloud()

    def _prune_confirmed_locked(self, rx: float, ry: float, drop_m: float) -> None:
        if drop_m > 0.0 and hasattr(self, "_confirmed_obstacles"):
            self._confirmed_obstacles = filter_confirmed_far(self._confirmed_obstacles, rx, ry, float(drop_m))

    def _prune_bumper_lists(self, keep_bumpers: bool, drop_nearby_confirmed_m: float):
        rx, ry = float(self.amcl_pose[0]), float(self.amcl_pose[1])
        with self._bumper_lock:
            if not keep_bumpers:
                self._bumper_hits.clear()
            self._prune_confirmed_locked(rx, ry, drop_nearby_confirmed_m)

    def _clear_costmaps(self, keep_bumpers: bool = False, drop_nearby_confirmed_m: float = 0.0):
        """Clear global costmap to recover from stale transient obstacles."""
        if not keep_bumpers or drop_nearby_confirmed_m > 0.0:
            self._prune_bumper_lists(keep_bumpers, drop_nearby_confirmed_m)
        self._invoke_clear_global_srv()
        if keep_bumpers or bool(getattr(self, "_confirmed_obstacles", [])):
            self._publish_bumper_cloud()
            time.sleep(0.60)

    def _call_clear_global_now(self) -> None:
        if not self.cli_clear_global.wait_for_service(timeout_sec=1.0):
            return
        ev = threading.Event()
        self.cli_clear_global.call_async(ClearEntireCostmap.Request()).add_done_callback(lambda _: ev.set())
        ev.wait(timeout=2.0)
        self._wait_fresh_scan(timeout=2.0)
        time.sleep(0.35)

    def _invoke_clear_global_srv(self):
        try:
            self._call_clear_global_now()
        except Exception:
            pass

    @staticmethod
    def _d_chassis_clr(px: float, py: float, d_front_x: float, d_half_w: float, rear_cx: float, corner_r: float = 0.018, shape: str = "d_shape", d_rear_r: float = None) -> float:
        return chassis_point_clearance(px, py, d_front_x, d_half_w, rear_cx, shape=shape, corner_r=corner_r, d_rear_r=d_rear_r)

    @staticmethod
    def _ray_tight_front_corner(r, deg: int, lx_off: float, ly_off: float, d_half_w: float, thresh_m: float, lo_m: float = 0.16, hi_m: float = 1.2) -> bool:
        from chassis_geom import safe_scan_range
        rf = safe_scan_range(r)
        if rf is None or not (lo_m <= rf <= hi_m):
            return False
        px, py = lx_off + rf * math.cos(math.radians(deg)), ly_off + rf * math.sin(math.radians(deg))
        return px >= 0.06 and abs(py) <= (d_half_w + 0.025) and math.hypot(px, py) < thresh_m

    def _front_sector_tight_hits(self, ranges: list, lx_off: float, ly_off: float, d_half_w: float, thresh_m: float) -> bool:
        if len(ranges) < 360:
            return False
        lo_m = float(getattr(self, "lds_min_range_m", 0.16))
        hi_m = max(1.2, thresh_m + math.hypot(lx_off, ly_off) + 0.15)
        tight, deg = 0, 0
        while deg < 360 and tight < 2:
            tight += int(self._ray_tight_front_corner(ranges[deg], deg, lx_off, ly_off, d_half_w, thresh_m, lo_m, hi_m=hi_m))
            deg += 1
        return tight >= 2

    @staticmethod
    def _ray_tight_rear_corner(r, deg: int, lx_off: float, ly_off: float, d_half_w: float, thresh_m: float, lo_m: float = 0.16, hi_m: float = 1.2) -> bool:
        from chassis_geom import safe_scan_range
        rf = safe_scan_range(r)
        if rf is None or not (lo_m <= rf <= hi_m):
            return False
        px, py = lx_off + rf * math.cos(math.radians(deg)), ly_off + rf * math.sin(math.radians(deg))
        return px <= -0.06 and abs(py) <= (d_half_w + 0.025) and math.hypot(px, py) < thresh_m

    def _rear_sector_tight_hits(self, ranges: list, lx_off: float, ly_off: float, d_half_w: float, thresh_m: float) -> bool:
        if len(ranges) < 360:
            return False
        lo_m = float(getattr(self, "lds_min_range_m", 0.16))
        hi_m = max(1.2, thresh_m + math.hypot(lx_off, ly_off) + 0.15)
        tight, deg = 0, 0
        while deg < 360 and tight < 2:
            tight += int(self._ray_tight_rear_corner(ranges[deg], deg, lx_off, ly_off, d_half_w, thresh_m, lo_m, hi_m=hi_m))
            deg += 1
        return tight >= 2

    @staticmethod
    def _front_eff_thresh(shape: str, d_front_x: float, d_half_w: float, d_rear_r: float, thresh_m) -> float:
        del shape, d_rear_r
        if thresh_m is not None:
            return thresh_m
        return max(0.10, math.hypot(d_front_x, d_half_w) + 0.020)

    def _corner_sector_tight(self, ranges: list, lx_off: float, ly_off: float, d_front_x: float, d_half_w: float, d_rear_r: float, shape: str, thresh_m) -> bool:
        front_hit = self._front_sector_tight_hits(ranges, lx_off, ly_off, d_half_w, self._front_eff_thresh(shape, d_front_x, d_half_w, d_rear_r, thresh_m))
        if front_hit or shape != "rect" or thresh_m is not None:
            return front_hit
        return self._rear_sector_tight_hits(ranges, lx_off, ly_off, d_half_w, max(0.10, math.hypot(d_rear_r, d_half_w) + 0.020))

    def _front_corner_tight(self, thresh_m: float = None, turn_rad: float = 0.0) -> bool:
        """True if D-corner swing arc will collide (>=2 rays) during rotation or tight corner sector."""
        kin = getattr(self, "kinematics", None) or {}
        shape = normalize_chassis_shape(kin)
        if shape == "round":
            return False
        ranges, (lx_off, ly_off) = self.last_ranges, self._laser_offset()
        d_front_x, d_half_w = chassis_front_x_m(kin), chassis_half_w_m(kin)
        d_rear_r = chassis_rear_radius_m(kin)
        if abs(float(turn_rad)) > 0.05:
            corner_r = _opt_float(kin, "corner_r", 0.025 if shape == "rect" else 0.018)
            rear_cx = min(0.0, -(d_rear_r - d_half_w))
            return self._rotation_arc_hits(ranges, lx_off, ly_off, d_front_x, d_half_w, rear_cx, float(turn_rad), corner_r=corner_r, shape=shape, d_rear_r=d_rear_r)
        return self._corner_sector_tight(ranges, lx_off, ly_off, d_front_x, d_half_w, d_rear_r, shape, thresh_m)

    def _clr_for_shape(self, px: float, py: float, d_front_x: float, d_half_w: float, rear_cx: float, corner_r: float, shape: str, d_rear_r) -> float:
        if shape == "d_shape":
            return self._d_chassis_clr(px, py, d_front_x, d_half_w, rear_cx, corner_r=corner_r)
        return self._d_chassis_clr(px, py, d_front_x, d_half_w, rear_cx, corner_r=corner_r, shape=shape, d_rear_r=d_rear_r)

    def _ray_hits_rotation_arc(self, px: float, py: float, d_front_x: float, d_half_w: float, rear_cx: float, rot_cs: list, corner_r: float = 0.018, shape: str = "d_shape", d_rear_r: float = None) -> bool:
        clr0 = self._clr_for_shape(px, py, d_front_x, d_half_w, rear_cx, corner_r, shape, d_rear_r)
        min_clr = min(self._clr_for_shape(c * px + s * py, -s * px + c * py, d_front_x, d_half_w, rear_cx, corner_r, shape, d_rear_r) for c, s in rot_cs)
        if clr0 < 0.025 and min_clr >= (clr0 - 0.002) and min_clr > 0.0:
            return False
        return min_clr < 0.006

    def _ray_rot_arc_hit(self, r, deg: int, lx_off: float, ly_off: float, d_front_x: float, d_half_w: float, rear_cx: float, rot_cs: list, lo_m: float = 0.16, corner_r: float = 0.018, hi_m: float = 0.70, shape: str = "d_shape", d_rear_r: float = None) -> int:
        from chassis_geom import safe_scan_range
        rf = safe_scan_range(r)
        if rf is None or not (lo_m <= rf <= hi_m):
            return 0
        px, py = lx_off + rf * math.cos(math.radians(deg)), ly_off + rf * math.sin(math.radians(deg))
        return int(self._ray_hits_rotation_arc(px, py, d_front_x, d_half_w, rear_cx, rot_cs, corner_r=corner_r, shape=shape, d_rear_r=d_rear_r))

    def _rot_arc_hi_m(self, lx_off: float, ly_off: float, d_front_x: float, d_half_w: float, rear_cx: float, d_rear_r) -> float:
        eff_rr = (abs(rear_cx) + d_half_w) if d_rear_r is None else float(d_rear_r)
        return max(
            0.70,
            math.hypot(d_front_x - lx_off, d_half_w + abs(ly_off)) + 0.15,
            math.hypot(eff_rr + lx_off, d_half_w + abs(ly_off)) + 0.15,
        )

    def _rotation_arc_hits(self, ranges: list, lx_off: float, ly_off: float, d_front_x: float, d_half_w: float, rear_cx: float, turn_rad: float, corner_r: float = 0.018, shape: str = "d_shape", d_rear_r: float = None) -> bool:
        if len(ranges) < 360:
            return False
        lo_m = float(getattr(self, "lds_min_range_m", 0.16))
        hi_m = self._rot_arc_hi_m(lx_off, ly_off, d_front_x, d_half_w, rear_cx, d_rear_r)
        n_steps = max(2, int(math.ceil(abs(turn_rad) / math.radians(12.0))))
        rot_cs = [(math.cos(turn_rad * k / float(n_steps)), math.sin(turn_rad * k / float(n_steps))) for k in range(1, n_steps + 1)]
        hits, deg = 0, 0
        while deg < 360 and hits < 2:
            hits += self._ray_rot_arc_hit(ranges[deg], deg, lx_off, ly_off, d_front_x, d_half_w, rear_cx, rot_cs, lo_m, corner_r=corner_r, hi_m=hi_m, shape=shape, d_rear_r=d_rear_r)
            deg += 1
        return hits >= 2

    @staticmethod
    def _scan_sector_stats(ranges: list, lds_min_m: float = 0.16, lds_max_m: float = 5.05) -> tuple:
        sector_min, sector_clear = {}, {}
        for center in (0, 45, 90, 135, 180, 225, 270, 315):
            sector_min[center], sector_clear[center] = scan_sector_vals(ranges, center, lds_min_m, lds_max_m)
        return sector_min, sector_clear

    def _near_confirmed_angles(self, rx_o: float, ry_o: float) -> list:
        now_o = time.monotonic()
        with self._bumper_lock:
            raw = [confirmed_near_angle(ts, mx, my, now_o, rx_o, ry_o) for ts, mx, my in getattr(self, "_confirmed_obstacles", [])]
        return list(filter(lambda a: a is not None, raw))

    def _effective_bump_mask(self) -> int:
        cur = int(self.last_bump_event_mask) & 15
        if cur:
            return cur
        rec = int(getattr(self, "_recent_bump_mask", 0)) & 15
        if not recent_bump_fresh(rec, getattr(self, "_recent_bump_ts", 0.0)):
            return 0
        return rec if bump_pose_close(self.amcl_pose, getattr(self, "_recent_bump_pose", None), wrap_angle) else 0

    def _apply_bumper_sector_penalties(self, scores: dict, eff_bump: int):
        for bit, sec, pen in ((3, 45, 2.5), (1, 90, 1.5), (12, 315, 2.5), (8, 270, 1.5)):
            apply_mask_penalty(scores, eff_bump, bit, sec, pen)

    def _apply_confirmed_sector_penalties(self, scores: dict):
        rth_o = float(self.amcl_pose[2])
        near_conf = self._near_confirmed_angles(float(self.amcl_pose[0]), float(self.amcl_pose[1]))
        for c in list(scores):
            apply_conf_penalty(scores, c, rth_o, near_conf, wrap_angle)

    def _turret_rear_m(self) -> float:
        return turret_extent_rear_m(getattr(self, "kinematics", None))

    def _rear_escape_min_m(self, extra_m: float) -> float:
        return self._turret_rear_m() + extra_m

    def _score_escape_sectors(self, sector_min: dict, sector_clear: dict, bumped_front: bool, prefer_back: bool, recent_rear: bool) -> dict:
        scores = {c: 0.6 * sector_min[c] + 0.4 * sector_clear[c] for c in sector_min}
        eff_bump = self._effective_bump_mask()
        scores[0] -= escape_front_penalty(bumped_front, prefer_back, eff_bump)
        self._apply_bumper_sector_penalties(scores, eff_bump)
        self._apply_confirmed_sector_penalties(scores)
        if sector_min.get(180, 0.0) <= self._rear_escape_min_m(0.21) or recent_rear:
            scores[180] = -1.0
        return scores

    def _turret_front_m(self) -> float:
        return turret_extent_front_m(getattr(self, "kinematics", None))

    def _rear_turn_room_clear(self, sector_min: dict) -> bool:
        if sector_min.get(180, 0.0) <= self._rear_escape_min_m(0.27):
            return False
        kin = getattr(self, "kinematics", None) or {}
        if normalize_chassis_shape(kin) != "rect":
            return True
        corner_min = math.hypot(self._turret_rear_m(), chassis_half_w_m(kin)) + 0.07
        return min(sector_min.get(135, 0.0), sector_min.get(225, 0.0)) > corner_min

    def _pick_turn_room_cmd(self, sector_min: dict, bumped_front: bool, recent_rear: bool):
        if not recent_rear and self._rear_turn_room_clear(sector_min):
            return "D-corner tight before escape rotation -> backing 55mm first", "#MOVE -55 60"
        if not bumped_front and sector_min.get(0, 0.0) >= self._turret_front_m() + 0.110:
            return "D-corner tight before escape rotation -> pulling forward 90mm first", "#MOVE 90 70"
        return None, None

    def _wait_escape_ev(self, ev, timeout_s: float, stop_on_bumper: bool = False) -> bool:
        if hasattr(self, "_wait_motion_ev"):
            return self._wait_motion_ev(ev, timeout_s, stop_on_bumper=stop_on_bumper) == "done" and self._escape_ready()
        ok = bool(ev.wait(timeout=timeout_s))
        if not ok:
            self._send_line("#STOP_WHEELS")
        return ok and self._escape_ready()

    def _send_turn_room_cmd(self, cmd: str) -> None:
        self.move_done_ev.clear()
        self.stalled_ev.clear()
        self.snag_ev.clear()
        if self._send_line(cmd) is not False and self._wait_escape_ev(self.move_done_ev, 4.0):
            self._wait_fresh_scan(timeout=2.0)

    def _make_turn_room(self, sector_min: dict, bumped_front: bool, recent_rear: bool):
        if not self._escape_ready() or not self._front_corner_tight(None):
            return
        msg, cmd = self._pick_turn_room_cmd(sector_min, bumped_front, recent_rear)
        if cmd is None:
            return
        self.get_logger().info(msg)
        self._send_turn_room_cmd(cmd)

    @staticmethod
    def _escape_back_blocked(prefer_back: bool, recent_rear: bool, rear_min: float, min_rear: float = 0.30) -> bool:
        return (not prefer_back) or recent_rear or rear_min <= min_rear

    def _can_escape_back(self, prefer_back: bool, recent_rear: bool, sector_min: dict, tight_profile: bool, bumped_front: bool) -> bool:
        if self._escape_back_blocked(prefer_back, recent_rear, sector_min.get(180, 0.0), self._rear_escape_min_m(0.21)):
            return False
        return (not tight_profile) or bumped_front or sector_min.get(0, 0.0) < self._turret_front_m() + 0.035

    def _drive_escape_move(self, cmd: str, timeout_s: float, scan_timeout_s: float):
        if not self._escape_ready():
            return
        self.move_done_ev.clear()
        self.stalled_ev.clear()
        self.snag_ev.clear()
        if self._send_line(cmd) is False:
            return
        ok = self._wait_escape_ev(self.move_done_ev, timeout_s)
        self.last_bump_event_mask = 0
        if ok:
            self._wait_fresh_scan(timeout=scan_timeout_s)

    def _escape_drive_params(self, best_sec: int, sector_min: dict) -> tuple:
        wide = sector_min[best_sec] >= self._turret_front_m() + 0.095
        return escape_move_mm(wide, self.motion_profile), (80 if wide else 70)

    def _escape_dir_blocked(self, best_sec: int, sector_min: dict, recent_rear: bool) -> bool:
        return (best_sec == 180 and recent_rear) or sector_min.get(best_sec, 0.0) <= self._turret_front_m() + 0.04

    def _escape_turn_ready(self) -> bool:
        return self._escape_ready() and not self.goal_cancel_ev.is_set()

    def _rotate_for_escape(self, rel: float, sector_min: dict, bumped_front: bool, recent_rear: bool) -> bool:
        self._make_turn_room(sector_min, bumped_front, recent_rear)
        if not self._escape_turn_ready():
            return False
        self.rotate_done_ev.clear()
        self.stalled_ev.clear()
        self.snag_ev.clear()
        self.bumper_ev.clear()
        if self._send_line(f"#ROTATE_REL {rel:.4f}") is False:
            return False
        return self._wait_escape_ev(self.rotate_done_ev, 5.0, stop_on_bumper=True)

    def _escape_turn_allowed(self, rel: float, sector_min: dict, bumped_front: bool, recent_rear: bool) -> bool:
        if abs(rel) > 0.15 and not self._rotate_for_escape(rel, sector_min, bumped_front, recent_rear):
            return False
        return self._escape_turn_ready()

    def _execute_escape_direction(self, sector_min: dict, sector_clear: dict, bumped_front: bool, prefer_back: bool, recent_rear: bool) -> bool:
        scores = self._score_escape_sectors(sector_min, sector_clear, bumped_front, prefer_back, recent_rear)
        best_sec = max(scores, key=lambda k: scores[k])
        if self._escape_dir_blocked(best_sec, sector_min, recent_rear):
            return False
        if should_reverse_escape_rear(best_sec, recent_rear, sector_min.get(180, 0.0), self._rear_escape_min_m(0.21)):
            return self._reverse_escape_move(sector_min)
        rel = math.radians(best_sec if best_sec <= 180 else best_sec - 360)
        move_mm, move_spd = self._escape_drive_params(best_sec, sector_min)
        self.get_logger().info(f"Recovery escape: turning {math.degrees(rel):+.0f}deg (min={sector_min[best_sec]:.2f}m, clr={sector_clear[best_sec]:.2f}m) -> +{move_mm}mm")
        if not self._escape_turn_allowed(rel, sector_min, bumped_front, recent_rear):
            return False
        self._drive_escape_move(f"#MOVE {move_mm} {move_spd}", 5.5, 2.5)
        return True

    def _goal_cancelled(self) -> bool:
        ce = getattr(self, "goal_cancel_ev", None)
        return bool(ce is not None and ce.is_set())

    def _escape_ready(self) -> bool:
        return bool(self.engaged and self.auto_mode and self.sock and not _escape_blocked(self))

    def _reverse_escape_move(self, sector_min: dict) -> bool:
        bk_mm, bk_spd = escape_back_cmd(self.motion_profile in ("edge", "clean"))
        self.get_logger().info(f"Recovery escape: backing {bk_mm}mm (rear_min={sector_min.get(180, 0.0):.2f}m, fwd_min={sector_min.get(0, 0.0):.2f}m, bump_mask={self.last_bump_event_mask})")
        self._drive_escape_move(f"#MOVE -{bk_mm} {bk_spd}", 4.5, 2.0)
        return True

    def _escape_open_space(self, prefer_back: bool = True) -> bool:
        """Scan 8 LIDAR sectors and drive toward the clearest direction."""
        if not self._escape_ready():
            return False
        sector_min, sector_clear = self._scan_sector_stats(list(self.last_ranges), float(getattr(self, "lds_min_range_m", 0.16)), float(getattr(self, "lds_max_range_m", 5.05)))
        bumped_front, recent_rear = bool(self.last_bump_event_mask & 15), (time.monotonic() - self._last_rear_collision_ts) < 30.0
        tight_profile = self.motion_profile in ("edge", "clean")
        if not self._can_escape_back(prefer_back, recent_rear, sector_min, tight_profile, bumped_front):
            return self._execute_escape_direction(sector_min, sector_clear, bumped_front, prefer_back, recent_rear)
        return self._reverse_escape_move(sector_min)


def _escape_blocked(drv) -> bool:
    from driver.dock_controller_helpers import dock_hazard_active
    from driver.follow_path_helpers import ext_dock_power_active
    return bool(dock_hazard_active(drv) or ext_dock_power_active(drv) or drv._goal_cancelled())
