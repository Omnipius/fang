# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Rotation and inside/outside corner maneuver primitives for NeatoDriver."""

import math
import time

from driver.geom_utils import wrap_angle


class CornerRotateMixin:
    def _abort_status(self):
        if self.goal_cancel_ev.is_set():
            return {"success": False, "status": "cancelled"}
        if not self.engaged or self.wheel_drops:
            return {"success": False, "status": "fault"}
        return None

    def _current_bumper_mask(self) -> int:
        bmask = int(getattr(self, "last_bump_event_mask", 0) or 0)
        if bmask:
            return bmask
        bm = getattr(self, "bumpers", None) or {}
        bits = (("LSIDE", 1), ("LFRONT", 2), ("RFRONT", 4), ("RSIDE", 8), ("LLDS", 16), ("RLDS", 32))
        return sum(bit for key, bit in bits if bm.get(key))

    def _rear_backup_for_bump(self, default_m: float, max_m: float) -> float:
        vals = [
            r for deg in range(155, 206)
            for r in (self.last_ranges[deg % 360],)
            if 0.16 <= r <= 5.05 and math.isfinite(r)
        ]
        return max(0.060, min(max_m, min(vals) - 0.22)) if vals else default_m

    def _send_rotate_and_wait(self, tyaw: float, timeout_s: float) -> str:
        self.rotate_done_ev.clear()
        self.stalled_ev.clear()
        self.bumper_ev.clear()
        self._send_line(f"#ROTATE {tyaw:.4f} 0")
        return self._wait_motion_ev(self.rotate_done_ev, timeout_s, stop_on_bumper=True)

    def _maybe_back_before_rotate(self, pre_err: float):
        if not self._front_corner_tight(0.255, turn_rad=pre_err):
            return
        ranges_rot = self.last_ranges
        rear_vals = [ranges_rot[d % 360] for d in range(155, 206) if 0.16 <= ranges_rot[d % 360] <= 5.0]
        if rear_vals and min(rear_vals) > 0.34 and (time.monotonic() - float(getattr(self, "_last_rear_collision_ts", 0.0))) >= 30.0:
            self.get_logger().info("[TURN_CLEAR] Front corner tight -> backing 65mm before rotation")
            self.move_done_ev.clear()
            self.stalled_ev.clear()
            self._send_move_m(-0.065, 0.06)
            self._wait_motion_ev(self.move_done_ev, 3.5)
            self._stationary_pose_fix("pre_turn_clear")

    def _retry_rotate_after_bump(self, tyaw: float, st_r: str, attempt: int, confirmed: bool, max_back: float, wait_s: float, label: str):
        back_m = self._rear_backup_for_bump(max_back, max_back) if st_r == "bumper" else 0.090
        if st_r == "bumper":
            bmask = self._current_bumper_mask()
            if bmask:
                self._record_bumper_obstacle(bmask, confirmed=confirmed)
        tag = "[TURN_BUMP]" if attempt == 1 else "[TURN_BUMP_2]"
        msg = f"Rotate interrupted ({st_r})" if attempt == 1 else "Second rotate bump"
        self.get_logger().info(f"{tag} {msg} -> backing {int(round(back_m * 1000))}mm and retrying")
        self.move_done_ev.clear()
        self.stalled_ev.clear()
        self._send_move_m(-back_m, 0.06)
        self._wait_motion_ev(self.move_done_ev, wait_s)
        ab = self._abort_status()
        if ab is not None:
            return None, ab
        self._stationary_pose_fix(label)
        ab = self._abort_status()
        if ab is not None:
            return None, ab
        return self._send_rotate_and_wait(tyaw, 12.0), None

    def _post_turn_trim(self, tyaw: float):
        time.sleep(0.15)
        self._stationary_pose_fix("post_turn")
        ab = self._abort_status()
        if ab is not None:
            return ab
        post_err = wrap_angle(tyaw - float(self.amcl_pose[2]))
        if abs(post_err) <= math.radians(3.5):
            return None
        self.get_logger().info(f"[TURN_TRIM] post_err={math.degrees(post_err):+.1f}deg -> fine rotate to {math.degrees(tyaw):+.1f}deg")
        st_t = self._send_rotate_and_wait(tyaw, 5.0)
        if st_t == "uart_recovered":
            self.get_logger().info("[TURN_UART_RETRY] Re-issuing fine trim after UART recovery")
            st_t = self._send_rotate_and_wait(tyaw, 5.0)
        if st_t in ("cancelled", "fault"):
            return {"success": False, "status": st_t}
        time.sleep(0.12)
        self._stationary_pose_fix("post_trim")
        return None

    def _stop_and_pre_fix(self, wait_scan: bool):
        moving = abs(float(getattr(self, "vx", 0.0))) > 0.015 or abs(float(getattr(self, "vth", 0.0))) > 0.02 or int(getattr(self, "esp_mode", 0)) != 0
        if moving:
            self._send_line("#STOP_WHEELS")
            time.sleep(0.15)
        if wait_scan:
            self._stationary_pose_fix("pre_turn")

    def _run_rotate_with_retries(self, tyaw: float):
        st_r = self._send_rotate_and_wait(tyaw, 12.0)
        if st_r == "uart_recovered":
            self.get_logger().info("[TURN_UART_RETRY] Re-issuing rotate after UART recovery")
            st_r = self._send_rotate_and_wait(tyaw, 12.0)
        far = lambda: abs(wrap_angle(tyaw - float(self.amcl_pose[2]))) > math.radians(15.0)
        if st_r in ("bumper", "stalled", "timeout") and far():
            st_r, ab = self._retry_rotate_after_bump(tyaw, st_r, 1, False, 0.090, 3.5, "turn_retry")
            if ab is not None:
                return None, ab
            if st_r == "bumper" and far():
                st_r, ab = self._retry_rotate_after_bump(tyaw, st_r, 2, True, 0.150, 4.0, "turn_retry2")
                if ab is not None:
                    return None, ab
        return st_r, None

    def execute_rotate_primitive(self, target_yaw: float, wait_scan: bool = True) -> dict:
        """Stop, scan & fix pose -> rotate to target_yaw -> stop, scan & fix pose -> fine heading trim."""
        if not self.engaged or not self.auto_mode or not self.sock:
            return {"success": False, "message": "Engage robot first"}
        self._in_corner_maneuver = True
        try:
            tyaw = wrap_angle(float(target_yaw))
            self._stop_and_pre_fix(wait_scan)
            ab = self._abort_status()
            if ab is not None:
                return ab
            pre_err = wrap_angle(tyaw - float(self.amcl_pose[2]))
            if abs(pre_err) <= math.radians(2.5):
                return {"success": True, "status": "already_aligned", "err_deg": round(math.degrees(pre_err), 1)}
            self._maybe_back_before_rotate(pre_err)
            st_r, ab = self._run_rotate_with_retries(tyaw)
            if ab is not None:
                return ab
            if st_r in ("cancelled", "fault", "snag", "stalled"):
                return {"success": False, "status": st_r}
            if wait_scan:
                ab = self._post_turn_trim(tyaw)
                if ab is not None:
                    return ab
            final_err_deg = round(math.degrees(wrap_angle(tyaw - float(self.amcl_pose[2]))), 1)
            return {"success": True, "status": st_r, "final_err_deg": final_err_deg}
        finally:
            self._last_corner_maneuver_end_ts = time.monotonic()
            self._in_corner_maneuver = False

    def _inside_corner_maneuver(self, next_yaw: float, backup_m: float) -> dict:
        t_front = float(self.kinematics.get("turret_to_front_m", 0.2454))
        front_min = self._front_min_lidar()
        creep = front_min - (t_front + 0.022)
        if 0.015 <= creep <= 0.085:
            self.move_done_ev.clear()
            self.stalled_ev.clear()
            self.obstacle_ev.clear()
            self.bumper_ev.clear()
            self._send_move_m(min(0.055, creep), 0.06)
            self._wait_motion_ev(self.move_done_ev, 2.5, stop_on_obstacle=True)
        self.move_done_ev.clear()
        self.stalled_ev.clear()
        self._send_move_m(-max(0.065, min(0.10, float(backup_m))), 0.07)
        st_b = self._wait_motion_ev(self.move_done_ev, 5.0)
        if st_b in ("cancelled", "fault"):
            return {"success": False, "status": st_b}
        self.rotate_done_ev.clear()
        self.stalled_ev.clear()
        self._send_line(f"#ROTATE {float(next_yaw):.4f} 0")
        st_r = self._wait_motion_ev(self.rotate_done_ev, 6.0)
        if st_r not in ("cancelled", "fault"):
            self._wait_fresh_scan(timeout=1.5)
        return {"success": st_r not in ("cancelled", "fault"), "kind": "inside", "status": st_r}

    def _poll_outside_creep_stop(self, zero: float) -> bool:
        if self.goal_cancel_ev.is_set() or not self.engaged or self.wheel_drops:
            self._send_line("#STOP_WHEELS")
            return True
        if self.move_done_ev.wait(timeout=0.04):
            return True
        if self.stalled_ev.is_set() or self.obstacle_ev.is_set() or self.bumper_ev.is_set():
            self.stalled_ev.clear()
            self.obstacle_ev.clear()
            self.bumper_ev.clear()
            self._send_line("#STOP_WHEELS")
            return True
        if self.wall_sensor_mm < 0.0 or self.wall_sensor_mm > (zero + 115.0):
            self._send_line("#STOP_WHEELS")
            return True
        return False

    def _outside_creep_past_corner(self, zero: float):
        if not (max(0.0, zero - 12.0) <= self.wall_sensor_mm <= (zero + 95.0)):
            return None
        self.move_done_ev.clear()
        self.stalled_ev.clear()
        self.obstacle_ev.clear()
        self.bumper_ev.clear()
        self._send_move_m(0.120, 0.06)
        deadline_clr = time.monotonic() + 3.5
        while time.monotonic() < deadline_clr:
            if self._poll_outside_creep_stop(zero):
                break
        return self._abort_status()

    def _outside_corner_maneuver(self, next_yaw: float, backup_max_m: float, zero: float) -> dict:
        ab = self._outside_creep_past_corner(zero)
        if ab is not None:
            return ab
        self.rotate_done_ev.clear()
        self.stalled_ev.clear()
        self._send_line(f"#ROTATE {float(next_yaw):.4f} 0")
        st_r = self._wait_motion_ev(self.rotate_done_ev, 6.0)
        if st_r in ("cancelled", "fault"):
            return {"success": False, "status": st_r}
        time.sleep(0.20)
        ws0 = self.wall_sensor_mm
        if not (max(0.0, zero - 12.0) <= ws0 <= (zero + 115.0)):
            self.get_logger().info(f"[CORNER_OUTSIDE] No right wall in IR range ({ws0:.0f}mm) after turn -> skipping backup")
            return {"success": True, "kind": "outside", "status": "no_wall_skip_backup"}
        self.move_done_ev.clear()
        self.stalled_ev.clear()
        self._send_move_m(-max(0.06, min(0.14, float(backup_max_m))), 0.06)
        res_st = self._wait_ir_falloff_loop(4.5, zero + 125.0)
        return {"success": res_st not in ("cancelled", "fault"), "kind": "outside", "status": res_st}

    def execute_corner_maneuver(
        self, kind: str, next_yaw: float, backup_m: float = 0.075, backup_max_m: float = 0.198,
    ) -> dict:
        """Execute exact kinematic inside/outside corner entry, rotation, and wall reacquisition."""
        if not self.engaged or not self.auto_mode or not self.sock:
            return {"success": False, "message": "Engage robot first"}
        self._in_corner_maneuver = True
        try:
            kind_s = str(kind or "").strip().lower()
            zero = float(self.kinematics.get("wall_sensor_zero_mm", 0.0))
            if kind_s == "inside":
                return self._inside_corner_maneuver(next_yaw, backup_m)
            if kind_s == "outside":
                return self._outside_corner_maneuver(next_yaw, backup_max_m, zero)
            return {"success": False, "message": f"Unknown corner kind: {kind}"}
        finally:
            self._last_corner_maneuver_end_ts = time.monotonic()
            self._in_corner_maneuver = False
