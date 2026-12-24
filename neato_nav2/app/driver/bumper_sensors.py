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

from driver.geom_utils import wrap_angle


class BumperSensorsMixin:
    @staticmethod
    def _build_pc2_msg(pts: list, stamp, pc_cls, pf_cls):
        pc = pc_cls()
        pc.header.stamp, pc.header.frame_id = stamp, "map"
        pc.height, pc.width = 1, len(pts)
        pc.fields = [pf_cls(name=n, offset=o, datatype=pf_cls.FLOAT32, count=1) for n, o in (("x", 0), ("y", 4), ("z", 8))]
        pc.is_bigendian, pc.point_step, pc.row_step, pc.is_dense = False, 12, 12 * len(pts), True
        buf = bytearray()
        for _, mx, my in pts:
            buf.extend(struct.pack("<fff", float(mx), float(my), 0.05))
        pc.data = bytes(buf)
        return pc

    def _publish_bumper_cloud(self):
        """Publish active transient + confirmed low-obstacle bumper hits to /bumper_obstacles."""
        now = time.monotonic()
        with self._bumper_lock:
            self._bumper_hits = [(ts, mx, my) for ts, mx, my in self._bumper_hits if (now - ts) <= 180.0][-120:]
            self._confirmed_obstacles = [(ts, mx, my) for ts, mx, my in getattr(self, "_confirmed_obstacles", []) if (now - ts) <= 900.0][-240:]
            pts = list(self._bumper_hits) + [(0.0, mx, my) for _, mx, my in getattr(self, "_confirmed_obstacles", [])]
        if not pts:
            return
        nd_mod = sys.modules.get("neato_driver")
        msg = self._build_pc2_msg(pts, self.get_clock().now().to_msg(), getattr(nd_mod, "PointCloud2", PointCloud2), getattr(nd_mod, "PointField", PointField))
        self.pub_bumper_cloud.publish(msg)

    @staticmethod
    def _both_front_side_sign(ls: bool, rs: bool, lead_bit: int) -> float:
        if lead_bit == 2 or (ls and not rs):
            return 1.0
        if lead_bit == 4 or (rs and not ls):
            return -1.0
        return 0.0

    @classmethod
    def _classify_both_front(cls, ls: bool, rs: bool, lead_bit: int, diff_ms) -> dict:
        side_sign = cls._both_front_side_sign(ls, rs, lead_bit)
        side_nonzero = abs(side_sign) > 1e-9
        has_diff = diff_ms is not None and side_nonzero
        ratio = min(0.70, max(0.0, float(diff_ms) / 120.0)) if has_diff else 0.0
        ratio = 0.55 if (ls != rs and ratio < 0.55) else ratio
        if side_nonzero and ratio >= 0.15:
            return {"kind": "lead_lag_front", "side_sign": side_sign, "diff_ratio": ratio, "is_center_frontal": False}
        return {"kind": "center_frontal", "side_sign": 0.0, "diff_ratio": 0.0, "is_center_frontal": True}

    @staticmethod
    def _is_outer_corner(lf: bool, rf: bool, ls: bool, rs: bool) -> bool:
        return (lf and ls and not rf) or (rf and rs and not lf)

    @staticmethod
    def _side_or_other_bumper(mask: int) -> dict:
        if mask in (1, 8):
            return {"kind": "side", "side_sign": 1.0 if mask == 1 else -1.0, "diff_ratio": 1.0, "is_center_frontal": False}
        return {"kind": "other", "side_sign": 0.0, "diff_ratio": 0.0, "is_center_frontal": False}

    @classmethod
    def _front_corner_or_single(cls, lf: bool, rf: bool, ls: bool, rs: bool):
        if cls._is_outer_corner(lf, rf, ls, rs):
            return {"kind": "outer_corner", "side_sign": 1.0 if lf else -1.0, "diff_ratio": 1.0, "is_center_frontal": False}
        if lf != rf:
            return {"kind": "single_front", "side_sign": 1.0 if lf else -1.0, "diff_ratio": 0.75, "is_center_frontal": False}
        return None

    def _classify_front_bumper_differential(self, mask: int, lead_bit: int = None, diff_ms: float = None) -> dict:
        """Classify bumper switch asymmetry into side_sign, diff_ratio [0..1], and contact kind."""
        lead_bit = int(getattr(self, "last_bump_lead_bit", 0) or 0) if lead_bit is None else lead_bit
        diff_ms = getattr(self, "last_bump_diff_ms", None) if diff_ms is None else diff_ms
        lf, rf, ls, rs = bool(mask & 2), bool(mask & 4), bool(mask & 1), bool(mask & 8)
        hit = self._front_corner_or_single(lf, rf, ls, rs)
        if hit is not None:
            return hit
        return self._classify_both_front(ls, rs, lead_bit, diff_ms) if lf else self._side_or_other_bumper(mask)

    def _side_bumper_local_points(self, mask: int) -> list:
        pts = [(0.08, 0.18)] if (mask & 1) else []
        if mask & 8:
            pts.append((0.08, -0.22 if (self.motion_profile == "edge" and mask == 8) else -0.18))
        return pts or [(0.18, 0.0)]

    def _bumper_local_points(self, mask: int, lead_bit: int = None, diff_ms: float = None) -> list:
        """Return robot-frame bumper contact points (lx, ly) for active bitmask."""
        fb = self._classify_front_bumper_differential(mask, lead_bit=lead_bit, diff_ms=diff_ms)
        fixed = {
            "outer_corner": [(0.155, fb["side_sign"] * 0.155)],
            "single_front": [(0.175, fb["side_sign"] * 0.125)],
            "lead_lag_front": [(0.180, fb["side_sign"] * round(0.03 + 0.11 * fb["diff_ratio"], 3))],
            "center_frontal": [(0.18, -0.07), (0.18, 0.0), (0.18, 0.07)],
        }
        return fixed.get(fb["kind"]) or self._side_bumper_local_points(mask)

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
            if not any(math.hypot(mx - ex, my - ey) < 0.06 for _, ex, ey in self._confirmed_obstacles):
                self._confirmed_obstacles.append((now, mx, my))

    def _maybe_stamp_confirmed_bumper(self, confirmed: bool, confirmed_pts: list):
        if confirmed and confirmed_pts and float(getattr(self, "_last_chamfer_inlier", 1.0)) >= 0.40:
            self._stamp_confirmed_obstacle_to_live_env(confirmed_pts)

    def _is_active_bumper_mode(self) -> bool:
        return self.mode == "nav" and bool(self.engaged) and self.busy_maneuver != "dock_backup"

    def _record_bumper_obstacle(self, mask: int, confirmed: bool = False):
        """Record low-obstacle contact point(s) in map frame and publish to bumper_layer."""
        if not self._is_active_bumper_mode():
            return
        pts = self._bumper_contact_points(mask)
        rx, ry = float(self.amcl_pose[0]), float(self.amcl_pose[1])
        confirmed_pts = [(mx, my) for mx, my in pts if math.hypot(mx - rx, my - ry) >= 0.16]
        now = time.monotonic()
        with self._bumper_lock:
            self._bumper_hits.extend((now, mx, my) for mx, my in pts)
            if confirmed and confirmed_pts:
                self._append_confirmed_obstacles(confirmed_pts, now)
        self._publish_bumper_cloud()
        self._maybe_stamp_confirmed_bumper(confirmed, confirmed_pts)

    def _record_rear_obstacle(self):
        """Record a rear un-bumpered contact point in map frame and publish to bumper_layer."""
        if self.mode != "nav" or not self.engaged or self.busy_maneuver == "dock_backup":
            return
        rx, ry, ryaw = float(self.amcl_pose[0]), float(self.amcl_pose[1]), float(self.amcl_pose[2])
        ca, sa = math.cos(ryaw), math.sin(ryaw)
        now = time.monotonic()
        with self._bumper_lock:
            for lx, ly in ((-0.18, -0.08), (-0.18, 0.0), (-0.18, 0.08)):
                self._bumper_hits.append((now, rx + lx * ca - ly * sa, ry + lx * sa + ly * ca))
        self._publish_bumper_cloud()

    def _prune_bumper_lists(self, keep_bumpers: bool, drop_nearby_confirmed_m: float):
        rx, ry = float(self.amcl_pose[0]), float(self.amcl_pose[1])
        with self._bumper_lock:
            if not keep_bumpers:
                self._bumper_hits.clear()
            if drop_nearby_confirmed_m > 0.0 and hasattr(self, "_confirmed_obstacles"):
                d_lim = float(drop_nearby_confirmed_m)
                self._confirmed_obstacles = [(ts, mx, my) for ts, mx, my in self._confirmed_obstacles if math.hypot(mx - rx, my - ry) >= d_lim]

    def _clear_costmaps(self, keep_bumpers: bool = False, drop_nearby_confirmed_m: float = 0.0):
        """Clear global costmap to recover from stale transient obstacles."""
        if not keep_bumpers or drop_nearby_confirmed_m > 0.0:
            self._prune_bumper_lists(keep_bumpers, drop_nearby_confirmed_m)
        self._invoke_clear_global_srv()
        if keep_bumpers or bool(getattr(self, "_confirmed_obstacles", [])):
            self._publish_bumper_cloud()
            time.sleep(0.60)

    def _invoke_clear_global_srv(self):
        try:
            if self.cli_clear_global.wait_for_service(timeout_sec=1.0):
                ev = threading.Event()
                fut = self.cli_clear_global.call_async(ClearEntireCostmap.Request())
                fut.add_done_callback(lambda _: ev.set())
                ev.wait(timeout=2.0)
                self._wait_fresh_scan(timeout=2.0)
                time.sleep(0.35)
        except Exception:
            pass

    @staticmethod
    def _d_chassis_clr(px: float, py: float, d_front_x: float, d_half_w: float, rear_cx: float) -> float:
        if px >= rear_cx:
            # Match the 18mm front corner fillet used by firmware & corner creep.
            r_fil = 0.018
            dx = px - (d_front_x - r_fil)
            dy = abs(py) - (d_half_w - r_fil)
            base = max(dx, dy) if (dx <= 0.0 and dy <= 0.0) else math.hypot(max(0.0, dx), max(0.0, dy))
            return base - r_fil
        return math.hypot(px - rear_cx, py) - d_half_w

    @staticmethod
    def _ray_tight_front_corner(r: float, deg: int, lx_off: float, ly_off: float, d_half_w: float, thresh_m: float) -> bool:
        if not (0.16 <= r <= 1.2):
            return False
        px, py = lx_off + r * math.cos(math.radians(deg)), ly_off + r * math.sin(math.radians(deg))
        return px >= 0.06 and abs(py) <= (d_half_w + 0.025) and math.hypot(px, py) < thresh_m

    def _front_corner_tight(self, thresh_m: float = 0.260, turn_rad: float = 0.0) -> bool:
        """True if D-corner swing arc will collide (>=2 rays) during rotation or tight front-corner sector."""
        ranges = self.last_ranges
        lx_off, ly_off = self._laser_offset()
        d_front_x = float(self.kinematics.get("d_front_x", 0.1525))
        d_half_w = float(self.kinematics.get("d_half_w", 0.1680))
        d_rear_r = float(self.kinematics.get("d_rear_r", 0.1836))
        rear_cx = min(0.0, -(d_rear_r - d_half_w))
        if abs(float(turn_rad)) > 0.05:
            return self._rotation_arc_hits(ranges, lx_off, ly_off, d_front_x, d_half_w, rear_cx, float(turn_rad))
        tight = 0
        for deg in range(360):
            if self._ray_tight_front_corner(ranges[deg], deg, lx_off, ly_off, d_half_w, thresh_m):
                tight += 1
                if tight >= 2:
                    return True
        return False

    def _ray_hits_rotation_arc(self, px: float, py: float, d_front_x: float, d_half_w: float, rear_cx: float, rot_cs: list) -> bool:
        clr0 = self._d_chassis_clr(px, py, d_front_x, d_half_w, rear_cx)
        min_clr = min(self._d_chassis_clr(c * px + s * py, -s * px + c * py, d_front_x, d_half_w, rear_cx) for c, s in rot_cs)
        if clr0 < 0.025 and min_clr >= (clr0 - 0.002) and min_clr > 0.0:
            return False
        return min_clr < 0.006

    def _rotation_arc_hits(self, ranges: list, lx_off: float, ly_off: float, d_front_x: float, d_half_w: float, rear_cx: float, turn_rad: float) -> bool:
        n_steps = max(2, int(math.ceil(abs(turn_rad) / math.radians(12.0))))
        rot_cs = [(math.cos(turn_rad * k / float(n_steps)), math.sin(turn_rad * k / float(n_steps))) for k in range(1, n_steps + 1)]
        hits = 0
        for deg in range(360):
            r = ranges[deg]
            if 0.16 <= r <= 0.70 and self._ray_hits_rotation_arc(lx_off + r * math.cos(math.radians(deg)), ly_off + r * math.sin(math.radians(deg)), d_front_x, d_half_w, rear_cx, rot_cs):
                hits += 1
                if hits >= 2:
                    return True
        return False

    @staticmethod
    def _scan_sector_stats(ranges: list) -> tuple:
        sector_min, sector_clear = {}, {}
        for center in (0, 45, 90, 135, 180, 225, 270, 315):
            vals = sorted(ranges[(center + d) % 360] for d in range(-20, 21) if 0.16 <= ranges[(center + d) % 360] <= 5.05)
            sector_min[center] = vals[0] if len(vals) >= 4 else 0.0
            sector_clear[center] = vals[max(0, int(0.20 * (len(vals) - 1)))] if len(vals) >= 4 else 0.0
        return sector_min, sector_clear

    def _near_confirmed_angles(self, rx_o: float, ry_o: float) -> list:
        now_o = time.monotonic()
        with self._bumper_lock:
            out = []
            for ts, mx, my in getattr(self, "_confirmed_obstacles", []):
                if (now_o - ts) <= 900.0 and 0.05 <= math.hypot(mx - rx_o, my - ry_o) <= 0.60:
                    out.append(math.atan2(my - ry_o, mx - rx_o))
            return out

    def _effective_bump_mask(self) -> int:
        cur = int(self.last_bump_event_mask) & 15
        if cur:
            return cur
        rec = int(getattr(self, "_recent_bump_mask", 0)) & 15
        if not rec or (time.monotonic() - float(getattr(self, "_recent_bump_ts", 0.0))) >= 20.0:
            return 0
        bp = getattr(self, "_recent_bump_pose", None)
        if bp is not None:
            if math.hypot(float(self.amcl_pose[0]) - bp[0], float(self.amcl_pose[1]) - bp[1]) > 0.25:
                return 0
            if abs(wrap_angle(float(self.amcl_pose[2]) - bp[2])) > 0.45:
                return 0
        return rec

    def _apply_bumper_sector_penalties(self, scores: dict, eff_bump: int):
        for bit, sec, pen in ((3, 45, 2.5), (1, 90, 1.5), (12, 315, 2.5), (8, 270, 1.5)):
            if eff_bump & bit:
                scores[sec] -= pen

    def _apply_confirmed_sector_penalties(self, scores: dict):
        rth_o = float(self.amcl_pose[2])
        near_conf = self._near_confirmed_angles(float(self.amcl_pose[0]), float(self.amcl_pose[1]))
        for c in list(scores):
            if any(abs(wrap_angle(wrap_angle(rth_o + math.radians(c)) - ca)) <= math.radians(45.0) for ca in near_conf):
                scores[c] -= 1.5

    def _score_escape_sectors(self, sector_min: dict, sector_clear: dict, bumped_front: bool, prefer_back: bool, recent_rear: bool) -> dict:
        scores = {c: 0.6 * sector_min[c] + 0.4 * sector_clear[c] for c in sector_min}
        eff_bump = self._effective_bump_mask()
        scores[0] -= 2.0 if (bumped_front or prefer_back or bool(eff_bump & 6)) else 0.0
        self._apply_bumper_sector_penalties(scores, eff_bump)
        self._apply_confirmed_sector_penalties(scores)
        if sector_min.get(180, 0.0) <= 0.30 or recent_rear:
            scores[180] = -1.0
        return scores

    def _make_turn_room(self, sector_min: dict, bumped_front: bool, recent_rear: bool):
        if not self._front_corner_tight(0.245):
            return
        if not recent_rear and sector_min.get(180, 0.0) > 0.36:
            self.get_logger().info("D-corner tight before escape rotation -> backing 55mm first")
            cmd, tout = "#MOVE -55 60", 4.0
        elif not bumped_front and sector_min.get(0, 0.0) >= 0.32:
            self.get_logger().info("D-corner tight before escape rotation -> pulling forward 90mm first")
            cmd, tout = "#MOVE 90 70", 4.0
        else:
            return
        self.move_done_ev.clear()
        self._send_line(cmd)
        self.move_done_ev.wait(timeout=tout)
        self._wait_fresh_scan(timeout=2.0)

    def _can_escape_back(self, prefer_back: bool, recent_rear: bool, sector_min: dict, tight_profile: bool, bumped_front: bool) -> bool:
        if not prefer_back or recent_rear or sector_min.get(180, 0.0) <= 0.30:
            return False
        return (not tight_profile) or bumped_front or sector_min.get(0, 0.0) < 0.28

    def _drive_escape_move(self, cmd: str, timeout_s: float, scan_timeout_s: float):
        self.move_done_ev.clear()
        self._send_line(cmd)
        self.move_done_ev.wait(timeout=timeout_s)
        self.last_bump_event_mask = 0
        self._wait_fresh_scan(timeout=scan_timeout_s)

    def _escape_drive_params(self, best_sec: int, sector_min: dict) -> tuple:
        wide = sector_min[best_sec] >= 0.34
        move_mm = (110 if wide else 80) if self.motion_profile == "edge" else (220 if wide else 120)
        return move_mm, (80 if wide else 70)

    def _execute_escape_direction(self, sector_min: dict, sector_clear: dict, bumped_front: bool, prefer_back: bool, recent_rear: bool) -> bool:
        scores = self._score_escape_sectors(sector_min, sector_clear, bumped_front, prefer_back, recent_rear)
        best_sec = max(scores, key=lambda k: scores[k])
        if sector_min.get(best_sec, 0.0) <= 0.22:
            return False
        rel = math.radians(best_sec if best_sec <= 180 else best_sec - 360)
        move_mm, move_spd = self._escape_drive_params(best_sec, sector_min)
        self.get_logger().info(f"Recovery escape: turning {math.degrees(rel):+.0f}deg (min={sector_min[best_sec]:.2f}m, clr={sector_clear[best_sec]:.2f}m) -> +{move_mm}mm")
        if abs(rel) > 0.15:
            self._make_turn_room(sector_min, bumped_front, recent_rear)
            self.rotate_done_ev.clear()
            self._send_line(f"#ROTATE_REL {rel:.4f}")
            self.rotate_done_ev.wait(timeout=5.0)
        self._drive_escape_move(f"#MOVE {move_mm} {move_spd}", 5.5, 2.5)
        return True

    def _escape_open_space(self, prefer_back: bool = True) -> bool:
        """Scan 8 LIDAR sectors and drive toward the clearest direction."""
        if not (self.engaged and self.auto_mode and self.sock) or self.wheel_drops:
            return False
        sector_min, sector_clear = self._scan_sector_stats(list(self.last_ranges))
        bumped_front, recent_rear = bool(self.last_bump_event_mask & 15), (time.monotonic() - self._last_rear_collision_ts) < 30.0
        tight_profile = self.motion_profile in ("edge", "clean")
        if self._can_escape_back(prefer_back, recent_rear, sector_min, tight_profile, bumped_front):
            bk_mm, bk_spd = (55, 60) if tight_profile else (120, 70)
            self.get_logger().info(f"Recovery escape: backing {bk_mm}mm (rear_min={sector_min[180]:.2f}m, fwd_min={sector_min.get(0, 0.0):.2f}m, bump_mask={self.last_bump_event_mask})")
            self._drive_escape_move(f"#MOVE -{bk_mm} {bk_spd}", 4.5, 2.0)
            return True
        return self._execute_escape_direction(sector_min, sector_clear, bumped_front, prefer_back, recent_rear)
