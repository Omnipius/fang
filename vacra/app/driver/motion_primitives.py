# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Linear move primitive, corner creep, and Condition-backed event wait helpers."""

import math
import threading
import time

from driver.dock_controller_helpers import _dock_hazard_err, dock_hazard_active
from driver.follow_path_helpers import _dock_cancel_or_seq, clear_primitive_cancel_if_valid

MAX_DOCKED_UNDOCK_M = 0.60
_MOTION_FAIL_STATUSES = ("cancelled", "fault", "snag", "timeout", "uart_recovered")


class MotionPrimitivesMixin:
    def _wait_motion_cond(self, timeout_s: float):
        cond = getattr(self, "_motion_cond", None)
        if cond is not None:
            with cond:
                cond.wait(timeout=timeout_s)
        else:
            time.sleep(min(0.04, max(0.005, float(timeout_s))))

    def _stop_wheels_on_dock_fault(self, allow_dock_power: bool) -> None:
        from driver.dock_controller_helpers import _tier2_power_active
        if (not allow_dock_power) and _tier2_power_active(self) and getattr(self, "sock", None) is not None:
            self._send_line("#STOP_WHEELS")

    def _post_uart_wait_status(self, allow_dock_power: bool = False) -> str:
        if self._motion_fault_active(allow_dock_power):
            self._stop_wheels_on_dock_fault(allow_dock_power)
            return "fault"
        if _dock_cancel_or_seq(self, getattr(self, "_active_maneuver_seq", None)):
            self._send_line("#STOP_WHEELS")
            return "cancelled"
        if self.uart_recovered_ev.is_set():
            self.uart_fault_ev.clear()
            return "uart_recovered"
        return "fault"

    def _uart_abort_check(self, allow_dock_power: bool = False):
        if self._motion_fault_active(allow_dock_power):
            self._stop_wheels_on_dock_fault(allow_dock_power)
            return "fault"
        if _dock_cancel_or_seq(self, getattr(self, "_active_maneuver_seq", None)):
            self._send_line("#STOP_WHEELS")
            return "cancelled"
        return None

    def _uart_poll_step(self, allow_dock_power: bool = False):
        st = self._uart_abort_check(allow_dock_power)
        if st is not None:
            return st
        return "recovered" if self.uart_recovered_ev.wait(timeout=0.10) else None

    def _wait_uart_during_motion(self, allow_dock_power: bool = False) -> str:
        rec_deadline, st = time.monotonic() + 5.5, None
        while st is None and time.monotonic() < rec_deadline:
            st = self._uart_poll_step(allow_dock_power)
        return self._post_uart_wait_status(allow_dock_power)

    def _obstacle_or_bumper_set(self) -> bool:
        return self.obstacle_ev.is_set() or self.bumper_ev.is_set()

    def _check_obstacle_interrupt(self, stop_on_obstacle: bool, stop_on_bumper: bool):
        if stop_on_bumper and self.bumper_ev.is_set():
            self.bumper_ev.clear()
            return "bumper"
        if stop_on_obstacle and self._obstacle_or_bumper_set():
            self.obstacle_ev.clear()
            self.bumper_ev.clear()
            self._send_line("#STOP_WHEELS")
            return "touch"
        return None

    def _check_motion_interrupt(self, stop_on_obstacle: bool, stop_on_bumper: bool):
        cliff_ev = getattr(self, "cliff_avoid_ev", None)
        if cliff_ev is not None and cliff_ev.is_set():
            cliff_ev.clear()
            return "cliff_avoid"
        if self.stalled_ev.is_set():
            self.stalled_ev.clear()
            return "stalled"
        if self.snag_ev.is_set():
            self.snag_ev.clear()
            return "snag"
        return self._check_obstacle_interrupt(stop_on_obstacle, stop_on_bumper)

    def _motion_fault_active(self, allow_dock_power: bool = False) -> bool:
        from driver.dock_controller_helpers import _tier2_power_active
        dock_blk = (not allow_dock_power) and _tier2_power_active(self)
        return (not self.engaged) or dock_hazard_active(self) or dock_blk or getattr(self, "sock", object()) is None

    def _check_abort_flags(self, allow_dock_power: bool = False):
        if self._motion_fault_active(allow_dock_power):
            self._stop_wheels_on_dock_fault(allow_dock_power)
            return "fault"
        if _dock_cancel_or_seq(self, getattr(self, "_active_maneuver_seq", None)):
            self._send_line("#STOP_WHEELS")
            return "cancelled"
        return None

    def _poll_motion_abort(self, stop_on_obstacle: bool, stop_on_bumper: bool, allow_dock_power: bool = False):
        if (ab := self._check_abort_flags(allow_dock_power)) is not None:
            return ab
        if self.uart_fault_ev.is_set():
            return self._wait_uart_during_motion(allow_dock_power)
        return self._check_motion_interrupt(stop_on_obstacle, stop_on_bumper)

    def _finish_motion_wait(self, ev: threading.Event, stop_on_obstacle: bool, stop_on_bumper: bool, allow_dock_power: bool = False) -> str:
        if (ab := self._check_abort_flags(allow_dock_power)) is not None:
            return ab
        hit = self._check_motion_interrupt(stop_on_obstacle, stop_on_bumper)
        if hit is not None:
            return hit
        if ev.is_set():
            return "done"
        self._send_line("#STOP_WHEELS")
        return "timeout"

    def _motion_wait_step(self, ev: threading.Event, deadline: float, stop_on_obstacle: bool, stop_on_bumper: bool, allow_dock_power: bool = False):
        res = self._poll_motion_abort(stop_on_obstacle, stop_on_bumper, allow_dock_power)
        if res is not None:
            return res
        if ev.is_set():
            return "done"
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            return "expired"
        self._wait_motion_cond(min(0.08, rem))
        return None

    def _wait_motion_ev(self, ev: threading.Event, timeout_s: float, stop_on_obstacle: bool = False, stop_on_bumper: bool = False, allow_dock_power: bool = False) -> str:
        deadline, res = time.monotonic() + float(timeout_s), None
        while res is None and time.monotonic() < deadline:
            res = self._motion_wait_step(ev, deadline, stop_on_obstacle, stop_on_bumper, allow_dock_power)
        return self._finish_motion_wait(ev, stop_on_obstacle, stop_on_bumper, allow_dock_power) if res in (None, "expired") else res

    def _send_move_m(self, dist_m: float, speed_mps: float = 0.06, allow_rear_touch: bool = False):
        """Send #MOVE with firmware units (millimeters and mm/s)."""
        dist_mm = int(round(float(dist_m) * 1000.0))
        spd_mms = int(round(max(0.05, float(speed_mps)) * 1000.0))
        proto = int((getattr(self, "bridge_caps", None) or {}).get("proto", 1))
        suffix = " 1" if (allow_rear_touch and proto >= 3) else ""
        return bool(self._send_line(f"#MOVE {dist_mm} {spd_mms}{suffix}"))

    def _pre_move_uart_or_abort(self) -> str:
        if (ab := self._check_abort_flags(allow_dock_power=False)) is not None:
            return ab
        uf = getattr(self, "uart_fault_ev", None)
        return "fault" if (uf is not None and uf.is_set()) else ""

    def _no_wall_ir_skip(self) -> bool:
        from chassis_geom import normalize_wall_sensor
        caps = getattr(self, "bridge_caps", None) or {}
        return normalize_wall_sensor(getattr(self, "kinematics", None)) == "none" or not caps.get("wall", True)

    def _move_reverse_with_ir_falloff(self, d_m: float, spd: float, zero: float) -> dict:
        if self._no_wall_ir_skip():
            return {"success": True, "status": "no_wall_sensor_skip"}
        time.sleep(0.15)
        if (ab := self._pre_move_uart_or_abort()):
            return {"success": False, "status": ab}
        ws0 = self.wall_sensor_mm
        if not (max(0.0, zero - 12.0) <= ws0 <= (zero + 115.0)):
            self.get_logger().info(f"[CORNER_OUTSIDE] No right wall in IR range ({ws0:.0f}mm) after turn -> skipping backup")
            return {"success": True, "status": "no_wall_skip_backup"}
        self.move_done_ev.clear()
        self.stalled_ev.clear()
        self.snag_ev.clear()
        self.obstacle_ev.clear()
        self.bumper_ev.clear()
        self._send_move_m(d_m, spd)
        res_st = self._wait_ir_falloff_loop(max(3.5, abs(d_m) / spd + 2.5), zero + 125.0)
        return {"success": res_st not in _MOTION_FAIL_STATUSES, "status": res_st}

    def _ir_snag_or_stall(self):
        if self.stalled_ev.is_set():
            self.stalled_ev.clear()
            return "stalled"
        if self.snag_ev.is_set():
            self.snag_ev.clear()
            return "snag"
        return None

    def _ir_wall_abort(self, max_ws_mm: float):
        if (hit := self._ir_snag_or_stall()) is not None:
            return hit
        if self.move_done_ev.is_set():
            return "move_done"
        ws = self.wall_sensor_mm
        if ws < 0.0 or ws > max_ws_mm:
            self._send_line("#STOP_WHEELS")
            return "corner_falloff"
        return None

    def _ir_falloff_poll(self, max_ws_mm: float):
        if (ab := self._check_abort_flags(allow_dock_power=False)) is not None:
            return ab
        uf = getattr(self, "uart_fault_ev", None)
        if uf is not None and uf.is_set():
            return self._wait_uart_during_motion(allow_dock_power=False)
        return self._ir_wall_abort(max_ws_mm)

    def _ir_falloff_step(self, deadline: float, max_ws_mm: float):
        res = self._ir_falloff_poll(max_ws_mm)
        if res is not None:
            return res
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            return "expired"
        self._wait_motion_cond(min(0.04, rem))
        return None

    def _wait_ir_falloff_loop(self, timeout_s: float, max_ws_mm: float) -> str:
        deadline, res = time.monotonic() + timeout_s, None
        while res is None and time.monotonic() < deadline:
            res = self._ir_falloff_step(deadline, max_ws_mm)
        if res not in (None, "expired"):
            return res
        res = self._ir_falloff_poll(max_ws_mm)
        if res is not None:
            return res
        self._send_line("#STOP_WHEELS")
        return "timeout"

    def _run_move_primitive_body(self, dist_m: float, speed_mps: float, stop_on_ir_falloff: bool, stop_on_obstacle: bool, allow_rear_touch: bool = False) -> dict:
        from chassis_geom import _opt_float
        d_m, spd = float(dist_m), max(0.05, float(speed_mps))
        zero = _opt_float(getattr(self, "kinematics", None), "wall_sensor_zero_mm", 0.0, lo=-40.0, hi=120.0)
        if stop_on_ir_falloff and d_m < 0.0:
            return self._move_reverse_with_ir_falloff(d_m, spd, zero)
        self.move_done_ev.clear()
        self.stalled_ev.clear()
        self.snag_ev.clear()
        self.obstacle_ev.clear()
        self.bumper_ev.clear()
        self._send_move_m(d_m, spd, allow_rear_touch=allow_rear_touch)
        tout = max(3.5, abs(d_m) / spd + 2.5)
        st_m = self._wait_motion_ev(self.move_done_ev, tout, stop_on_obstacle=bool(stop_on_obstacle), allow_dock_power=(0.0 < d_m <= MAX_DOCKED_UNDOCK_M))
        return {"success": st_m not in _MOTION_FAIL_STATUSES, "status": st_m}

    def execute_move_primitive(
        self, dist_m: float, speed_mps: float = 0.06,
        stop_on_ir_falloff: bool = False, stop_on_obstacle: bool = False,
        allow_rear_touch: bool = False,
    ) -> dict:
        """Execute an explicit linear move (m) with optional right-IR corner-falloff stop."""
        allow_dock = 0.0 < float(dist_m) <= MAX_DOCKED_UNDOCK_M
        if (reason := self._motion_abort_reason(allow_dock_power=allow_dock)):
            return {"success": False, "status": "fault", "message": reason}
        if not clear_primitive_cancel_if_valid(self):
            return {"success": False, "status": "cancelled"}
        self._in_corner_maneuver = True
        try:
            return self._run_move_primitive_body(dist_m, speed_mps, stop_on_ir_falloff, stop_on_obstacle, allow_rear_touch=allow_rear_touch)
        finally:
            self._last_corner_maneuver_end_ts = time.monotonic()
            self._in_corner_maneuver = False

    def _front_min_lidar(self, lo_deg: int = -10, hi_deg: int = 10) -> float:
        if len(self.last_ranges) < 360:
            return 9.9
        r_min = float(getattr(self, "lds_min_range_m", 0.14))
        vals = list(filter(lambda r: math.isfinite(r) and r > r_min, (self.last_ranges[d % 360] for d in range(lo_deg, hi_deg + 1))))
        return min(vals) if vals else 9.9

    @staticmethod
    def _recommended_corner_back(corner_r: float, d_front_x: float, front_gap: float) -> float:
        raw_back = (corner_r + 0.008) - (d_front_x + front_gap)
        return 0.0 if raw_back <= 0.0 else max(0.035, min(0.088, raw_back))

    def _dock_power_motion_err(self, allow_dock_power: bool) -> str:
        from driver.dock_controller_helpers import _tier2_power_active
        return "Robot is docked on external power \u2014 undock first" if ((not allow_dock_power) and _tier2_power_active(self)) else ""

    def _motion_abort_reason(self, allow_dock_power: bool = False) -> str:
        if getattr(getattr(self, "backend", None), "uses_nav2_controller", False):
            return "Motion primitives not supported on ros2_cmd_vel backend"
        return self._dock_power_motion_err(allow_dock_power) or _dock_hazard_err(self) or ("" if self._ready_for_motion() else "Engage robot first")

    def _ready_for_motion(self) -> bool:
        return bool(self.engaged and self.auto_mode and self.sock and not dock_hazard_active(self))

    def _corner_creep_dims(self) -> tuple:
        from chassis_geom import chassis_corner_radius_m, chassis_front_x_m, turret_extent_front_m
        kin = getattr(self, "kinematics", None)
        return turret_extent_front_m(kin), chassis_front_x_m(kin), chassis_corner_radius_m(kin)

    def _corner_creep_after_scan(self, target_gap_m: float, max_creep_m: float) -> dict:
        t_front, d_front_x, corner_r = self._corner_creep_dims()
        front_min = self._front_min_lidar()
        if front_min >= 5.0:
            return {"success": False, "crept_m": 0.0, "front_min": round(front_min, 3), "front_gap_m": 0.020, "recommended_back_m": 0.065, "status": "no_front_lidar"}
        pre_front_gap = max(0.0, front_min - t_front)
        creep = front_min - (t_front + max(0.008, float(target_gap_m)))
        if creep < 0.012:
            rec_back_m = self._recommended_corner_back(corner_r, d_front_x, pre_front_gap)
            return {
                "success": True, "crept_m": 0.0, "front_min": round(front_min, 3),
                "front_gap_m": round(pre_front_gap, 4), "recommended_back_m": round(rec_back_m, 3),
                "status": "already_close",
            }
        # When >10cm short (e.g. early wall-stop), creep safely up to 16cm instead of returning already_close.
        eff_cap = min(0.160 if creep > 0.100 else float(max_creep_m), creep)
        return self._do_corner_creep_drive(eff_cap, pre_front_gap, t_front, d_front_x, corner_r)

    def execute_corner_creep(self, target_gap_m: float = 0.012, max_creep_m: float = 0.095) -> dict:
        """Creep smoothly into an inside corner until front bumper sits ~12mm from the physical end wall."""
        if (reason := self._motion_abort_reason()):
            return {"success": False, "crept_m": 0.0, "recommended_back_m": 0.065, "message": reason}
        if not clear_primitive_cancel_if_valid(self):
            return {"success": False, "crept_m": 0.0, "recommended_back_m": 0.065, "status": "cancelled"}
        self._in_corner_maneuver = True
        try:
            self._wait_fresh_scan(timeout=1.2)
            if (ab := self._pre_move_uart_or_abort()):
                return {"success": False, "crept_m": 0.0, "recommended_back_m": 0.065, "status": ab}
            return self._corner_creep_after_scan(target_gap_m, max_creep_m)
        finally:
            self._last_corner_maneuver_end_ts = time.monotonic()
            self._in_corner_maneuver = False

    def _measure_post_creep_gap(self, crept_m: float, pre_front_gap: float, t_front: float) -> float:
        gap = max(0.0, pre_front_gap - crept_m)
        if crept_m <= 0.0:
            return gap
        self._wait_fresh_scan(timeout=0.9)
        post_min = self._front_min_lidar()
        return max(0.0, post_min - t_front) if post_min < 9.0 else gap

    def _do_corner_creep_drive(self, dist_cmd: float, pre_front_gap: float, t_front: float, d_front_x: float, corner_r: float) -> dict:
        ox0, oy0 = float(self.odom_x), float(self.odom_y)
        self.move_done_ev.clear()
        self.stalled_ev.clear()
        self.snag_ev.clear()
        self.obstacle_ev.clear()
        self.bumper_ev.clear()
        self._send_move_m(dist_cmd, 0.05)
        tout_c = max(3.5, abs(dist_cmd) / 0.05 + 2.5)
        st_c = self._wait_motion_ev(self.move_done_ev, tout_c, stop_on_obstacle=True)
        crept_m = min(dist_cmd, math.hypot(float(self.odom_x) - ox0, float(self.odom_y) - oy0))
        if st_c == "done" and crept_m < 0.005 and not (self.stalled_ev.is_set() or self.bumper_ev.is_set()):
            crept_m = dist_cmd
        post_front_gap = self._measure_post_creep_gap(crept_m, pre_front_gap, t_front)
        rec_back_m = self._recommended_corner_back(corner_r, d_front_x, post_front_gap)
        return {
            "success": st_c not in _MOTION_FAIL_STATUSES, "crept_m": round(crept_m, 3),
            "front_gap_m": round(post_front_gap, 4), "recommended_back_m": round(rec_back_m, 3),
            "status": st_c,
        }
