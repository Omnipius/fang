# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Edge-follow loop, linear move primitive, corner creep, and event wait helpers."""

import math
import threading
import time


class MotionPrimitivesMixin:
    def _edge_maybe_roam_hint(self, now_m: float, last_roam_hint_ts: float) -> float:
        last_t = getattr(self, "_last_telem_ts", 0.0)
        if not self.uart_fault_ev.is_set() and last_t > 0 and (now_m - last_t) > 7.5 and (now_m - last_roam_hint_ts) >= 45.0:
            self._send_line("#ROAM_CHECK")
            self.get_logger().info(f"[WIFI_HINT] Telemetry silent for {now_m - last_t:.1f}s -> sent #ROAM_CHECK")
            return now_m
        return last_roam_hint_ts

    def _edge_uart_fault_due(self, now_m: float) -> bool:
        return bool(self.uart_fault_ev.is_set() or (getattr(self, "_last_telem_ts", 0.0) > 0 and (now_m - self._last_telem_ts) > 15.0))

    def _edge_outside_poly(self, polygon: list) -> bool:
        if not polygon or len(polygon) < 3:
            return False
        cx, cy = self.amcl_pose[0], self.amcl_pose[1]
        return not self._point_in_poly(cx, cy, polygon) and self._dist_to_poly_edges(cx, cy, polygon) > 0.25

    def _edge_recover_uart(self, uart_rec_count: int, deadline: float, max_m: float) -> tuple:
        if uart_rec_count >= 2:
            self._send_line("#STOP_WHEELS")
            self.last_error = "Repeated UART faults during edge follow"
            return False, uart_rec_count, deadline
        uart_rec_count += 1
        t0 = time.monotonic()
        if not self._recover_uart_link(request_esp=not self.uart_fault_ev.is_set()):
            return False, uart_rec_count, deadline
        deadline += time.monotonic() - t0
        rem_s = max(5.0, deadline - time.monotonic() - 3.0)
        self.edge_done_ev.clear()
        self._handshake_cmd(f"#EDGE {float(max_m):.2f} {rem_s:.1f}", wait_s=2.0, expect="#ACK EDGE")
        return True, uart_rec_count, deadline

    def _edge_follow_loop(self, max_m: float, max_s: float, polygon: list) -> str:
        deadline = time.monotonic() + float(max_s) + 3.0
        last_ka_ts = time.monotonic()
        last_roam_hint_ts = 0.0
        uart_rec_count = 0
        while time.monotonic() < deadline:
            now_m = time.monotonic()
            if now_m - last_ka_ts >= 1.5:
                self._send_line("#KEEPALIVE")
                last_ka_ts = now_m
            if self.edge_done_ev.wait(timeout=0.35):
                return "edge_done"
            if self.goal_cancel_ev.is_set():
                self._send_line("#STOP_WHEELS")
                return "cancelled"
            if not self.engaged or self.wheel_drops:
                return "interrupted"
            last_roam_hint_ts = self._edge_maybe_roam_hint(now_m, last_roam_hint_ts)
            if self._edge_uart_fault_due(now_m):
                ok, uart_rec_count, deadline = self._edge_recover_uart(uart_rec_count, deadline, max_m)
                if not ok:
                    return "uart_fault"
                last_ka_ts = time.monotonic()
                continue
            if self._edge_outside_poly(polygon):
                self._send_line("#STOP_WHEELS")
                return "boundary_exit"
        self._send_line("#STOP_WHEELS")
        return "timeout"

    def run_edge_follow(self, max_m: float = 12.0, max_s: float = 60.0, polygon: list = None, label: str = "") -> dict:
        if not self.engaged or not self.auto_mode or not self.sock:
            return {"success": False, "message": "Engage robot first"}
        self.edge_done_ev.clear()
        self.goal_cancel_ev.clear()
        self.motion_tracker.start_segment("edge", label or "edge")
        ack = self._handshake_cmd(f"#EDGE {float(max_m):.2f} {float(max_s):.1f}", wait_s=2.0, expect="#ACK EDGE")
        if "EDGE" not in ack:
            self.motion_tracker.finish_segment()
            return {"success": False, "message": f"Failed to start edge follow: {ack!r}"}
        try:
            reason = self._edge_follow_loop(max_m, max_s, polygon)
        finally:
            metrics = self.motion_tracker.finish_segment()
            if metrics:
                self.get_logger().info(self.motion_tracker.format_segment_log(metrics))
        return {"success": True, "message": f"Edge follow ended ({reason})", "reason": reason, "motion": metrics}

    def _wait_uart_during_motion(self) -> str:
        rec_deadline = time.monotonic() + 5.5
        while time.monotonic() < rec_deadline:
            if self.goal_cancel_ev.is_set():
                self._send_line("#STOP_WHEELS")
                return "cancelled"
            if not self.engaged or self.wheel_drops:
                return "fault"
            if self.uart_recovered_ev.wait(timeout=0.10):
                break
        if self.goal_cancel_ev.is_set():
            self._send_line("#STOP_WHEELS")
            return "cancelled"
        if not self.engaged or self.wheel_drops:
            return "fault"
        if self.uart_recovered_ev.is_set():
            self.uart_fault_ev.clear()
            return "uart_recovered"
        return "fault"

    def _check_motion_interrupt(self, stop_on_obstacle: bool, stop_on_bumper: bool):
        if self.stalled_ev.is_set():
            self.stalled_ev.clear()
            return "stalled"
        if self.snag_ev.is_set():
            self.snag_ev.clear()
            return "snag"
        if stop_on_bumper and self.bumper_ev.is_set():
            self.bumper_ev.clear()
            return "bumper"
        if stop_on_obstacle and (self.obstacle_ev.is_set() or self.bumper_ev.is_set()):
            self.obstacle_ev.clear()
            self.bumper_ev.clear()
            self._send_line("#STOP_WHEELS")
            return "touch"
        return None

    def _wait_motion_ev(self, ev: threading.Event, timeout_s: float, stop_on_obstacle: bool = False, stop_on_bumper: bool = False) -> str:
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            if self.goal_cancel_ev.is_set():
                self._send_line("#STOP_WHEELS")
                return "cancelled"
            if not self.engaged or self.wheel_drops:
                return "fault"
            if ev.wait(timeout=0.08):
                return "done"
            if self.uart_fault_ev.is_set():
                return self._wait_uart_during_motion()
            hit = self._check_motion_interrupt(stop_on_obstacle, stop_on_bumper)
            if hit is not None:
                return hit
        self._send_line("#STOP_WHEELS")
        return "timeout"

    def _send_move_m(self, dist_m: float, speed_mps: float = 0.06):
        """Send #MOVE with firmware units (millimeters and mm/s)."""
        dist_mm = int(round(float(dist_m) * 1000.0))
        spd_mms = int(round(max(0.05, float(speed_mps)) * 1000.0))
        self._send_line(f"#MOVE {dist_mm} {spd_mms}")

    def _move_reverse_with_ir_falloff(self, d_m: float, spd: float, zero: float) -> dict:
        time.sleep(0.15)
        ws0 = self.wall_sensor_mm
        if not (max(0.0, zero - 12.0) <= ws0 <= (zero + 115.0)):
            self.get_logger().info(f"[CORNER_OUTSIDE] No right wall in IR range ({ws0:.0f}mm) after turn -> skipping backup")
            return {"success": True, "status": "no_wall_skip_backup"}
        self.move_done_ev.clear()
        self.stalled_ev.clear()
        self._send_move_m(d_m, spd)
        res_st = self._wait_ir_falloff_loop(max(3.5, abs(d_m) / spd + 2.5), zero + 125.0)
        return {"success": res_st not in ("cancelled", "fault"), "status": res_st}

    def _wait_ir_falloff_loop(self, timeout_s: float, max_ws_mm: float) -> str:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.goal_cancel_ev.is_set():
                self._send_line("#STOP_WHEELS")
                return "cancelled"
            if not self.engaged or self.wheel_drops:
                return "fault"
            if self.move_done_ev.wait(timeout=0.04):
                return "move_done"
            if self.stalled_ev.is_set():
                self.stalled_ev.clear()
                return "stalled"
            ws = self.wall_sensor_mm
            if ws < 0.0 or ws > max_ws_mm:
                self._send_line("#STOP_WHEELS")
                return "corner_falloff"
        return "done"

    def execute_move_primitive(
        self, dist_m: float, speed_mps: float = 0.06,
        stop_on_ir_falloff: bool = False, stop_on_obstacle: bool = False,
    ) -> dict:
        """Execute an explicit linear move (m) with optional right-IR corner-falloff stop."""
        if not self.engaged or not self.auto_mode or not self.sock:
            return {"success": False, "message": "Engage robot first"}
        self._in_corner_maneuver = True
        try:
            d_m, spd = float(dist_m), max(0.05, float(speed_mps))
            zero = float(self.kinematics.get("wall_sensor_zero_mm", 0.0))
            if stop_on_ir_falloff and d_m < 0.0:
                return self._move_reverse_with_ir_falloff(d_m, spd, zero)
            self.move_done_ev.clear()
            self.stalled_ev.clear()
            self.obstacle_ev.clear()
            self.bumper_ev.clear()
            self._send_move_m(d_m, spd)
            tout = max(3.5, abs(d_m) / spd + 2.5)
            st_m = self._wait_motion_ev(self.move_done_ev, tout, stop_on_obstacle=bool(stop_on_obstacle))
            return {"success": st_m not in ("cancelled", "fault"), "status": st_m}
        finally:
            self._last_corner_maneuver_end_ts = time.monotonic()
            self._in_corner_maneuver = False

    def _front_min_lidar(self, lo_deg: int = -10, hi_deg: int = 10) -> float:
        vals = [
            self.last_ranges[d % 360]
            for d in range(lo_deg, hi_deg + 1)
            if math.isfinite(self.last_ranges[d % 360]) and self.last_ranges[d % 360] > 0.14
        ]
        return min(vals) if vals else 9.9

    def execute_corner_creep(self, target_gap_m: float = 0.012, max_creep_m: float = 0.095) -> dict:
        """Creep smoothly into an inside corner until front bumper sits ~12mm from the physical end wall."""
        if not self.engaged or not self.auto_mode or not self.sock:
            return {"success": False, "crept_m": 0.0, "recommended_back_m": 0.065, "message": "Engage robot first"}
        self._in_corner_maneuver = True
        try:
            self._wait_fresh_scan(timeout=1.2)
            t_front = float(self.kinematics.get("turret_to_front_m", 0.2454))
            d_front_x = float(self.kinematics.get("d_front_x", 0.1525))
            d_half_w = float(self.kinematics.get("d_half_w", 0.1680))
            corner_r = math.hypot(d_front_x - 0.018, d_half_w - 0.018) + 0.018
            front_min = self._front_min_lidar()
            pre_front_gap = max(0.0, front_min - t_front) if front_min < 5.0 else 0.020
            creep = front_min - (t_front + max(0.008, float(target_gap_m)))
            if not (0.012 <= creep <= 0.100):
                rec_back_m = max(0.035, min(0.088, (corner_r + 0.008) - (d_front_x + pre_front_gap)))
                return {
                    "success": True, "crept_m": 0.0, "front_min": round(front_min, 3),
                    "front_gap_m": round(pre_front_gap, 4), "recommended_back_m": round(rec_back_m, 3),
                    "status": "already_close",
                }
            return self._do_corner_creep_drive(min(float(max_creep_m), creep), pre_front_gap, t_front, d_front_x, corner_r)
        finally:
            self._last_corner_maneuver_end_ts = time.monotonic()
            self._in_corner_maneuver = False

    def _do_corner_creep_drive(self, dist_cmd: float, pre_front_gap: float, t_front: float, d_front_x: float, corner_r: float) -> dict:
        ox0, oy0 = float(self.odom_x), float(self.odom_y)
        self.move_done_ev.clear()
        self.stalled_ev.clear()
        self.obstacle_ev.clear()
        self.bumper_ev.clear()
        self._send_move_m(dist_cmd, 0.05)
        st_c = self._wait_motion_ev(self.move_done_ev, 3.5, stop_on_obstacle=True)
        crept_m = min(dist_cmd, math.hypot(float(self.odom_x) - ox0, float(self.odom_y) - oy0))
        if st_c == "done" and crept_m < 0.005:
            crept_m = dist_cmd
        post_front_gap = max(0.0, pre_front_gap - crept_m)
        if crept_m > 0.0:
            self._wait_fresh_scan(timeout=0.9)
            post_min = self._front_min_lidar()
            if post_min < 9.0:
                post_front_gap = max(0.0, post_min - t_front)
        rec_back_m = max(0.035, min(0.088, (corner_r + 0.008) - (d_front_x + post_front_gap)))
        return {
            "success": st_c not in ("cancelled", "fault"), "crept_m": round(crept_m, 3),
            "front_gap_m": round(post_front_gap, 4), "recommended_back_m": round(rec_back_m, 3),
            "status": st_c,
        }
