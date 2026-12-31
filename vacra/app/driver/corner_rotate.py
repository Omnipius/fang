# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Rotation primitive with pose-fix and fine heading trim for VacRaDriver."""

import math
import time

from chassis_geom import chassis_front_x_m, chassis_half_w_m, turret_extent_rear_m
from driver.dock_controller_helpers import _dock_hazard_err, dock_hazard_active
from driver.follow_path_helpers import _dock_cancel_or_seq, clear_primitive_cancel_if_valid
from driver.geom_utils import wrap_angle


class CornerRotateMixin:
    def _abort_status(self):
        # Check disconnect/hazard BEFORE goal_cancel_ev because TCP timeout sets both.
        if not self.engaged or dock_hazard_active(self):
            return {"success": False, "status": "fault"}
        if _dock_cancel_or_seq(self, getattr(self, "_active_maneuver_seq", None)):
            return {"success": False, "status": "cancelled"}
        return None

    def _live_bumper_mask(self) -> int:
        bm = getattr(self, "bumpers", None) or {}
        bits = (("LSIDE", 1), ("LFRONT", 2), ("RFRONT", 4), ("RSIDE", 8), ("LLDS", 16), ("RLDS", 32))
        return sum(bit for key, bit in bits if bm.get(key))

    def _current_bumper_mask(self) -> int:
        bmask = int(getattr(self, "last_bump_event_mask", 0) or 0)
        return bmask or self._live_bumper_mask()

    @staticmethod
    def _rear_arc_valid(r, lo: float, hi: float) -> bool:
        from chassis_geom import safe_scan_range
        fv = safe_scan_range(r)
        return fv is not None and lo <= fv <= hi

    def _lds_bounds(self) -> tuple:
        return (
            float(getattr(self, "lds_min_range_m", 0.16) or 0.16),
            float(getattr(self, "lds_max_range_m", 5.05) or 5.05),
        )

    def _rear_arc_ranges(self) -> list:
        if len(self.last_ranges) < 360:
            return []
        lo, hi = self._lds_bounds()
        raw = (self.last_ranges[deg % 360] for deg in range(155, 206))
        return [r for r in raw if self._rear_arc_valid(r, lo, hi)]

    def _rear_backup_for_bump(self, default_m: float, max_m: float) -> float:
        vals = self._rear_arc_ranges()
        if not vals:
            return 0.0
        t_rear = turret_extent_rear_m(getattr(self, "kinematics", None))
        return max(0.0, min(max_m, min(vals) - (t_rear + 0.04)))

    def _send_rotate_and_wait(self, tyaw: float, timeout_s: float) -> str:
        self.rotate_done_ev.clear()
        self.stalled_ev.clear()
        self.snag_ev.clear()
        self.bumper_ev.clear()
        self._send_line(f"#ROTATE {tyaw:.4f} 0")
        return self._wait_motion_ev(self.rotate_done_ev, timeout_s, stop_on_bumper=True)

    @staticmethod
    def _rear_vals_min(ranges_rot, lo: float, hi: float) -> float:
        if not ranges_rot or len(ranges_rot) < 360:
            return 0.0
        vals = list(filter(lambda r: CornerRotateMixin._rear_arc_valid(r, lo, hi), (ranges_rot[d % 360] for d in range(155, 206))))
        return min(vals) if vals else 0.0

    def _rear_clear_for_turn_back(self) -> bool:
        lo, hi = float(getattr(self, "lds_min_range_m", 0.16)), float(getattr(self, "lds_max_range_m", 5.0))
        t_rear = turret_extent_rear_m(getattr(self, "kinematics", None))
        return self._rear_vals_min(self.last_ranges, lo, hi) > (t_rear + 0.16) and (time.monotonic() - float(getattr(self, "_last_rear_collision_ts", 0.0))) >= 30.0

    def _run_pre_turn_backup(self) -> bool:
        self.get_logger().info("[TURN_CLEAR] Front corner tight -> backing 65mm before rotation")
        self.move_done_ev.clear(); self.stalled_ev.clear(); self.snag_ev.clear()
        self._send_move_m(-0.065, 0.06)
        st_b = self._wait_motion_ev(self.move_done_ev, 3.5)
        if st_b in ("cancelled", "fault", "snag") or self._abort_status() is not None:
            return False
        self._stationary_pose_fix("pre_turn_clear")
        return True

    def _maybe_back_before_rotate(self, pre_err: float) -> bool:
        kin = getattr(self, "kinematics", None) or {}
        d_fx, d_hw = chassis_front_x_m(kin), chassis_half_w_m(kin)
        thresh = max(0.20, math.hypot(d_fx, d_hw) + 0.028)
        if not self._front_corner_tight(thresh, turn_rad=pre_err) or not self._rear_clear_for_turn_back():
            return True
        return self._run_pre_turn_backup()

    def _back_after_rotate_bump(self, back_m: float, wait_s: float):
        if back_m < 0.010:
            return None
        self.move_done_ev.clear()
        self.stalled_ev.clear()
        self.snag_ev.clear()
        self._send_move_m(-back_m, 0.06)
        st_b = self._wait_motion_ev(self.move_done_ev, wait_s)
        ab = self._abort_status()
        if ab is not None:
            return ab
        return {"success": False, "status": st_b} if st_b in ("cancelled", "fault", "snag") else None

    def _record_rotate_bump_if_hit(self, st_r: str, confirmed: bool):
        if st_r == "bumper" and (bmask := self._current_bumper_mask()):
            self._record_bumper_obstacle(bmask, confirmed=confirmed)

    def _retry_rotate_after_bump(self, tyaw: float, st_r: str, attempt: int, confirmed: bool, max_back: float, wait_s: float, label: str):
        back_m = self._rear_backup_for_bump(max_back, max_back)
        self._record_rotate_bump_if_hit(st_r, confirmed)
        tag = "[TURN_BUMP]" if attempt == 1 else "[TURN_BUMP_2]"
        msg = f"Rotate interrupted ({st_r})" if attempt == 1 else "Second rotate bump"
        self.get_logger().info(f"{tag} {msg} -> backing {int(round(back_m * 1000))}mm and retrying")
        if (err := self._back_after_rotate_bump(back_m, wait_s)) is not None:
            return None, err
        self._stationary_pose_fix(label)
        ab = self._abort_status()
        return (None, ab) if ab is not None else (self._send_rotate_and_wait(tyaw, 12.0), None)

    def _send_rotate_uart_retry(self, tyaw: float, timeout_s: float, tag: str) -> str:
        st = self._send_rotate_and_wait(tyaw, timeout_s)
        if st == "uart_recovered":
            self.get_logger().info(f"[TURN_UART_RETRY] {tag}")
            st = self._send_rotate_and_wait(tyaw, timeout_s)
        return st

    def _run_trim_rotate(self, tyaw: float, post_err: float, is_clean: bool):
        self.get_logger().info(f"[TURN_TRIM] post_err={math.degrees(post_err):+.1f}deg -> fine rotate to {math.degrees(tyaw):+.1f}deg")
        st_t = self._send_rotate_uart_retry(tyaw, 5.0, "Re-issuing fine trim after UART recovery")
        if st_t in ("cancelled", "fault", "snag", "bumper", "stalled", "timeout", "cliff_avoid"):
            return {"success": False, "status": st_t}
        if abs(post_err) > math.radians(6.0 if is_clean else 4.0):
            time.sleep(0.12)
            self._stationary_pose_fix("post_trim")
        return None

    def _post_turn_trim(self, tyaw: float):
        time.sleep(0.15)
        self._stationary_pose_fix("post_turn")
        ab = self._abort_status()
        if ab is not None:
            return ab
        post_err = wrap_angle(tyaw - float(self.amcl_pose[2]))
        is_clean = getattr(self, "motion_profile", "") == "clean"
        if abs(post_err) <= math.radians(4.5 if is_clean else 2.5):
            return None
        return self._run_trim_rotate(tyaw, post_err, is_clean)

    def _can_skip_pre_turn_fix(self) -> bool:
        if getattr(self, "motion_profile", "") != "clean":
            return False
        now_m = time.monotonic()
        age = now_m - float(getattr(self, "_last_chamfer_run_ts", 0.0))
        since_bump = now_m - float(getattr(self, "_last_bump_ts", 0.0))
        return (
            age <= 1.5
            and since_bump >= 3.0
            and float(getattr(self, "_last_chamfer_err", 9.9)) < 0.055
            and int(getattr(self, "_high_err_streak", 0)) == 0
        )

    def _robot_moving_now(self) -> bool:
        return abs(float(getattr(self, "vx", 0.0))) > 0.015 or abs(float(getattr(self, "vth", 0.0))) > 0.02 or int(getattr(self, "esp_mode", 0)) != 0

    def _stop_and_pre_fix(self, wait_scan: bool):
        if self._robot_moving_now():
            self._send_line("#STOP_WHEELS")
            time.sleep(0.10)
        if wait_scan and not self._can_skip_pre_turn_fix():
            self._stationary_pose_fix("pre_turn")

    def _yaw_far(self, tyaw: float) -> bool:
        return abs(wrap_angle(tyaw - float(self.amcl_pose[2]))) > math.radians(15.0)

    def _maybe_second_rotate_retry(self, tyaw: float, st_r: str):
        if st_r == "bumper" and self._yaw_far(tyaw):
            return self._retry_rotate_after_bump(tyaw, st_r, 2, True, 0.150, 4.0, "turn_retry2")
        return st_r, None

    def _run_rotate_with_retries(self, tyaw: float):
        st_r = self._send_rotate_uart_retry(tyaw, 12.0, "Re-issuing rotate after UART recovery")
        if st_r == "cliff_avoid":
            from driver.cliff_avoid import retry_rotate_after_cliff_avoid
            return retry_rotate_after_cliff_avoid(self, tyaw)
        if st_r not in ("bumper", "stalled", "timeout") or not self._yaw_far(tyaw):
            return st_r, None
        st_r, ab = self._retry_rotate_after_bump(tyaw, st_r, 1, False, 0.090, 3.5, "turn_retry")
        return (None, ab) if ab is not None else self._maybe_second_rotate_retry(tyaw, st_r)

    def _finish_rotate_result(self, tyaw: float, st_r: str, wait_scan: bool) -> dict:
        if st_r in ("cancelled", "fault", "snag", "stalled", "bumper", "timeout", "cliff_avoid"):
            return {"success": False, "status": st_r}
        ab = self._post_turn_trim(tyaw) if wait_scan else None
        if ab is not None:
            return ab
        return {"success": True, "status": st_r, "final_err_deg": round(math.degrees(wrap_angle(tyaw - float(self.amcl_pose[2]))), 1)}

    def _pre_turn_backup_err(self, pre_err: float):
        if self._maybe_back_before_rotate(pre_err):
            return None
        return self._abort_status() or {"success": False, "status": "snag"}

    def _execute_rotate_body(self, target_yaw: float, wait_scan: bool) -> dict:
        tyaw = wrap_angle(float(target_yaw))
        self._stop_and_pre_fix(wait_scan)
        if (ab := self._abort_status()) is not None:
            return ab
        pre_err = wrap_angle(tyaw - float(self.amcl_pose[2]))
        if abs(pre_err) <= math.radians(2.5):
            return {"success": True, "status": "already_aligned", "err_deg": round(math.degrees(pre_err), 1)}
        if (err := self._pre_turn_backup_err(pre_err)) is not None:
            return err
        st_r, ab = self._run_rotate_with_retries(tyaw)
        return ab if ab is not None else self._finish_rotate_result(tyaw, st_r, wait_scan)

    def _is_engaged_transport(self) -> bool:
        return bool(self.engaged and self.auto_mode and self.sock)

    def _rotate_ready_err(self) -> str:
        if getattr(getattr(self, "backend", None), "uses_nav2_controller", False):
            return "Rotate primitive not supported on ros2_cmd_vel backend"
        return _dock_hazard_err(self) or ("" if self._is_engaged_transport() else "Engage robot first")

    def execute_rotate_primitive(self, target_yaw: float, wait_scan: bool = True) -> dict:
        """Stop, scan & fix pose -> rotate to target_yaw -> stop, scan & fix pose -> fine heading trim."""
        if (err := self._rotate_ready_err()):
            return {"success": False, "status": "fault", "message": err}
        if not clear_primitive_cancel_if_valid(self):
            return {"success": False, "status": "cancelled"}
        self._in_corner_maneuver = True
        try:
            return self._execute_rotate_body(target_yaw, wait_scan)
        finally:
            self._last_corner_maneuver_end_ts = time.monotonic()
            self._in_corner_maneuver = False
