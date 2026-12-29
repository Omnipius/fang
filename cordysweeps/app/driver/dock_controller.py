# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""LIDAR dock wall measurement, staging navigation, and straight-line dock backup servo."""

import math
import os
import time

from action_msgs.msg import GoalStatus

from driver.dock_controller_helpers import (
    bump_or_notch_missing, clear_named_ev, dock_abort_if_unengaged,
    dock_abort_reason, dock_bump_err_val, dock_close_back_ok, dock_hazard_active,
    dock_staging_xy, dock_yaw_err_from_m, fmt_opt_m, fmt_wall_err,
    in_staging_box_ok, in_staging_pose_err, staging_step_eval,
    steer_loop_step, steer_speed_mms, update_dock_odom_target,
    valid_fwd_range, wait_scan_step,
)
from driver.dock_geometry import measure_dock_from_scan
from driver.geom_utils import wrap_angle


class DockControllerMixin:
    def _wait_fresh_scan(self, timeout: float = 3.0) -> list:
        self.scan_ev.clear()
        deadline, cancel_ev, fresh, done = time.monotonic() + max(0.0, float(timeout)), getattr(self, "goal_cancel_ev", None), False, False
        while not done and time.monotonic() < deadline:
            fresh, done = wait_scan_step(self.scan_ev, deadline, cancel_ev)
        self._last_wait_scan_fresh = fresh
        return list(self.last_ranges)

    def _measure_dock_walls(self, ranges: list):
        """Measure dock bump-out relative to the flat rear wall (optional side-wall fallback)."""
        default_yaw = self.dock_wall_yaw_ref + wrap_angle(self.amcl_pose[2] - self.dock_staging_yaw)
        from chassis_geom import turret_extent_rear_m
        kin = getattr(self, "kinematics", None)
        t_rear = turret_extent_rear_m(kin) if isinstance(kin, dict) and kin else None
        m = measure_dock_from_scan(
            ranges, dock_wall_target=self.dock_wall_target, dock_wall_yaw_ref=self.dock_wall_yaw_ref,
            dock_rear_angle_deg=self.dock_rear_angle_deg, default_yaw=default_yaw, turret_to_rear_m=t_rear,
            preferred_side=str(getattr(self, "dock_wall_side", "")),
            lds_min_m=float(getattr(self, "lds_min_range_m", 0.16)),
        )
        if m is None:
            self.get_logger().warning("Dock measure_walls fail: rear wall / bump-out unavailable")
        return m

    def _dock_alive(self) -> bool:
        from driver.follow_path_helpers import dock_servo_alive
        return dock_servo_alive(self)

    def _dock_recover_lost(self, label: str):
        """Re-localize via Chamfer and square up to dock_staging_yaw when dock walls are lost."""
        from driver.dock_controller_helpers import dock_recover_rotate
        if not self._dock_alive(): return
        self._stationary_pose_fix(label=label, wait_timeout=5.5)
        if not self._dock_alive(): return
        dock_recover_rotate(self, wrap_angle(self.dock_staging_yaw - float(self.amcl_pose[2])))

    def _clear_dock_step_events(self, ev):
        ev.clear()
        clear_named_ev(self, "stalled_ev")
        clear_named_ev(self, "bumper_ev")
        clear_named_ev(self, "snag_ev")

    def _wait_dock_step_ev(self, ev, timeout_s: float) -> bool:
        if hasattr(self, "_wait_motion_ev"):
            return self._wait_motion_ev(ev, timeout_s, stop_on_bumper=True) == "done" and self._dock_alive()
        ok = bool(ev.wait(timeout=timeout_s))
        if not ok:
            self._send_line("#STOP_WHEELS")
        return ok and self._dock_alive()

    def _send_wait_dock_step(self, cmd: str, ev, timeout_s: float) -> bool:
        self._clear_dock_step_events(ev)
        return self._wait_dock_step_ev(ev, timeout_s) if self._send_line(cmd) else False

    def _compute_dock_steer_cmd(self, m: dict, lat_off: float, use_side_wall: bool, eff_target: float) -> tuple:
        """Compute continuous reverse steering (delta_yaw_rad, speed_mms, rem_mm) from live LIDAR."""
        d_c, yaw_err = float(m["dist_to_contacts"]), dock_yaw_err_from_m(self, m, wrap_angle)
        y_err = float(self._select_dock_lateral_err(m, lat_off, use_side_wall, eff_target) or 0.0)
        taper, lookahead = min(1.0, max(0.0, (d_c - 0.03) / 0.08)), max(0.18, min(0.36, d_c))
        yaw_target_rel = max(-0.42, min(0.42, 2.4 * math.atan2(y_err, lookahead) * taper))
        delta_yaw = max(-0.42, min(0.42, wrap_angle(yaw_target_rel - yaw_err)))
        return delta_yaw, steer_speed_mms(d_c), int(max(65, min(700, (d_c + 0.070) * 1000)))

    def _dock_backup_finished(self) -> bool:
        return bool(self.dock_ev.is_set() or self._dock_aborted())

    def _close_range_square_steer(self, m: dict):
        target_th = getattr(self, "_dock_target_odom_th", None)
        if target_th is None:
            return None
        dyaw = max(-0.42, min(0.42, wrap_angle(float(target_th) - float(getattr(self, "odom_th", 0.0)))))
        return dyaw, 18, int(max(65, min(260, (float(m.get("dist_to_contacts", 0.10)) + 0.070) * 1000)))

    def _resolve_dock_steer_cmd(self, m: dict, lat_off: float, use_side_wall: bool, eff_target: float):
        from chassis_geom import turret_extent_rear_m
        t_rear = turret_extent_rear_m(getattr(self, "kinematics", None))
        if m.get("back_fit_ok") and float(m.get("d_back", 1.0)) < max(0.26, t_rear + 0.17):
            return self._close_range_square_steer(m)
        update_dock_odom_target(self, m, wrap_angle)
        return self._compute_dock_steer_cmd(m, lat_off, use_side_wall, eff_target)

    def _try_send_dock_steer(self, lat_off: float, use_side_wall: bool, eff_target: float, last_steer_ts: float) -> float:
        now = time.monotonic()
        if (now - last_steer_ts) < 0.18:
            return last_steer_ts
        m = self._measure_dock_walls(list(self.last_ranges))
        cmd = self._resolve_dock_steer_cmd(m, lat_off, use_side_wall, eff_target) if m is not None else None
        if cmd is None:
            return last_steer_ts
        self._send_line(f"#DOCK_STEER {cmd[0]:.4f} {cmd[1]} {cmd[2]}")
        return now

    def _stop_wheels_if_undocked(self):
        if not self.dock_ev.is_set() and getattr(self, "sock", None) is not None:
            self._send_line("#STOP_WHEELS")

    def _steer_loop_active(self, done: bool, deadline: float) -> bool:
        return (not done) and time.monotonic() < deadline and (not self._dock_backup_finished())

    def _wait_dock_ev_no_scan(self, timeout_s: float) -> None:
        if not self.dock_ev.wait(timeout=timeout_s):
            self._stop_wheels_if_undocked()

    def _steer_dock_backup_loop(self, lat_off: float, use_side_wall: bool, eff_target: float, timeout_s: float = 35.0):
        """Continuously steer reverse docking heading & speed using live LIDAR until dock_ev sets."""
        scan_ev = getattr(self, "scan_ev", None)
        if scan_ev is None:
            self._wait_dock_ev_no_scan(timeout_s); return
        deadline, last_steer_ts, done = time.monotonic() + timeout_s, 0.0, False
        while self._steer_loop_active(done, deadline):
            last_steer_ts, done = steer_loop_step(self, scan_ev, lat_off, use_side_wall, eff_target, last_steer_ts)
        if not done or self._dock_aborted():
            self._stop_wheels_if_undocked()

    def _dock_aborted(self) -> bool:
        if not dock_abort_reason(self):
            return False
        self.get_logger().warning(f"Dock servo aborted (cancel={self.goal_cancel_ev.is_set()}, engaged={self.engaged}, sock={bool(self.sock)}, wheel_drops={self.wheel_drops})")
        return True

    @staticmethod
    def _valid_sector_ranges(ranges: list, start_deg: int, end_deg: int, min_r: float, max_r: float) -> list:
        from chassis_geom import safe_scan_range
        return [r for d in range(start_deg, end_deg) if (r := safe_scan_range(ranges[d % 360])) is not None and min_r <= r <= max_r]

    def _sector_ranges(self, start_deg: int, end_deg: int) -> list:
        if not self.last_ranges or len(self.last_ranges) < 360:
            return []
        return self._valid_sector_ranges(
            self.last_ranges, start_deg, end_deg,
            float(getattr(self, "lds_min_range_m", 0.14)), float(getattr(self, "lds_max_range_m", 5.0)),
        )

    def _rear_tight_fwd_open(self) -> bool:
        from chassis_geom import turret_extent_front_m, turret_extent_rear_m
        kin = getattr(self, "kinematics", None)
        rear_thr = max(0.24, turret_extent_rear_m(kin) + 0.15)
        fwd_thr = max(0.42, turret_extent_front_m(kin) + 0.24)
        rear_c = int(round(float(getattr(self, "dock_rear_angle_deg", 180.0))))
        rear_vals, fwd_vals = self._sector_ranges(rear_c - 25, rear_c + 26), self._sector_ranges(-25, 26)
        return bool(rear_vals and min(rear_vals) < rear_thr and fwd_vals and min(fwd_vals) > fwd_thr)

    def _fresh_pull_mm(self, req_mm: int) -> int:
        if not self._fresh_scan_ready():
            return 0
        return self._cap_pull_forward_mm(req_mm)

    def _fresh_scan_ready(self) -> bool:
        self._wait_fresh_scan(timeout=3.5)
        return bool(not self._dock_aborted() and getattr(self, "_last_wait_scan_fresh", True))

    def _exec_pull_fwd(self, label: str, pull_mm: int) -> bool:
        self.get_logger().info(f"{label}: rear tight -> pulling forward {pull_mm}mm into open space")
        if not self._send_wait_dock_step(f"#MOVE {pull_mm} 75", self.move_done_ev, 6.0) or self._dock_aborted():
            return False
        time.sleep(0.2)
        return True

    def _fresh_rear_tight_pull(self, label: str) -> bool:
        if not self._fresh_scan_ready():
            return False
        if not self._rear_tight_fwd_open():
            return True
        pull_mm = self._cap_pull_forward_mm(220)
        return True if pull_mm <= 25 else self._exec_pull_fwd(label, pull_mm)

    def _pull_fwd_pre_rotate_ok(self) -> bool:
        return self._fresh_rear_tight_pull("Dock pre-rotate")

    def _dock_align_staging_yaw(self) -> bool:
        if abs(wrap_angle(self.amcl_pose[2] - self.dock_staging_yaw)) <= 0.15:
            return True
        if not self._pull_fwd_pre_rotate_ok():
            return False
        if not self._send_wait_dock_step(f"#ROTATE {self.dock_staging_yaw:.4f}", self.rotate_done_ev, 6.0) or self._dock_aborted():
            return False
        time.sleep(0.2)
        return True

    def _dock_step_and_remeasure(self, cmd: str, ev, timeout_s: float):
        if not self._send_wait_dock_step(cmd, ev, timeout_s) or self._dock_aborted():
            return None, True
        time.sleep(0.2)
        return self._measure_dock_walls(self._wait_fresh_scan(timeout=5.0)), False

    def _fwd_pull_vals(self) -> list:
        min_r, max_r = float(getattr(self, "lds_min_range_m", 0.14)), float(getattr(self, "lds_max_range_m", 5.0))
        arc = self.last_ranges[335:] + self.last_ranges[:26]
        return [float(r) for r in arc if valid_fwd_range(r, lds_min_m=min_r, lds_max_m=max_r)]

    def _cap_pull_forward_mm(self, pull_mm: int) -> int:
        if not self.last_ranges or len(self.last_ranges) < 360:
            return 0
        from chassis_geom import turret_extent_front_m
        fwd_vals = self._fwd_pull_vals()
        if not fwd_vals:
            return 0
        clr_m = turret_extent_front_m(getattr(self, "kinematics", None)) + 0.10
        return max(0, min(pull_mm, int((min(fwd_vals) - clr_m) * 1000)))

    @staticmethod
    def _dock_need_dist(m: dict, y_err, t_rear: float = 0.09) -> float:
        if bump_or_notch_missing(m) and float(m.get("d_back", 1.0)) < max(0.42, t_rear + 0.33):
            return max(0.48, t_rear + 0.39)
        return max(0.28, t_rear + 0.19, t_rear + 0.07 + 2.8 * abs(y_err)) if (y_err is not None and abs(y_err) > 0.04) else 0.0

    def _dock_pull_forward_if_tight(self, m: dict, y_err):
        from chassis_geom import turret_extent_rear_m
        t_rear = turret_extent_rear_m(getattr(self, "kinematics", None))
        need_d = self._dock_need_dist(m, y_err, t_rear=t_rear)
        if need_d <= 0.0 or float(m["d_back"]) >= need_d:
            return m, False
        pull_mm = self._cap_pull_forward_mm(int((min(max(0.60, t_rear + 0.51), need_d + 0.16) - float(m["d_back"])) * 1000))
        return (m, False) if pull_mm <= 25 else self._dock_step_and_remeasure(f"#MOVE {pull_mm} 90", self.move_done_ev, 7.0)

    def _dock_align_to_walls(self, m: dict, attempt_num: int, lat_off: float, use_side_wall: bool, eff_target: float):
        m, fatal = self._dock_pull_forward_if_tight(m, self._select_dock_lateral_err(m, lat_off, use_side_wall, eff_target))
        if fatal or m is None:
            return None, fatal
        yaw_ref = float(m.get("wall_yaw_ref", self.dock_wall_yaw_ref))
        yaw_err = wrap_angle(float(m["wall_yaw"]) - yaw_ref)
        if m["fit_ok"] and 0.35 < abs(yaw_err) < 0.90:
            self.get_logger().info(f"Dock coarse square-up: wall_yaw={m['wall_yaw']:+.3f} ref={yaw_ref:+.3f} err={yaw_err:+.3f}rad")
            return self._dock_step_and_remeasure(f"#ROTATE_REL {-yaw_err:.4f}", self.rotate_done_ev, 6.0)
        return m, False

    def _dock_side_mismatch(self, m: dict) -> bool:
        dock_side = str(getattr(self, "dock_wall_side", "") or "").strip().lower()
        return dock_side in ("left", "right") and m.get("wall_side") != dock_side

    @staticmethod
    def _valid_wall_band(d_wall):
        return float(d_wall) if (d_wall is not None and 0.16 <= float(d_wall) <= 1.00) else None

    def _side_wall_err(self, m: dict, use_side_wall: bool, eff_target: float):
        if (not use_side_wall) or self._dock_side_mismatch(m):
            return None
        dw = self._valid_wall_band(m.get("d_wall"))
        if dw is None:
            return None
        return -(dw - eff_target) if m.get("wall_side") == "left" else (dw - eff_target)

    @staticmethod
    def _dock_bump_or_close_err(m: dict, lat_off: float):
        found, val = dock_bump_err_val(m, lat_off)
        if found:
            return True, val
        return (True, 0.0) if dock_close_back_ok(m) else (False, None)

    def _select_dock_lateral_err(self, m: dict, lat_off: float, use_side_wall: bool, eff_target: float):
        found, val = self._dock_bump_or_close_err(m, lat_off)
        if found:
            return val
        w_err = self._side_wall_err(m, use_side_wall, eff_target)
        if w_err is not None:
            return w_err
        return (float(m["notch_y_err"]) - lat_off) if (m.get("dock_notch") and m.get("notch_y_err") is not None) else None

    def _log_dock_walls(self, tag: str, m: dict, eff_target: float, use_side_wall: bool):
        yref = float(m.get("wall_yaw_ref", self.dock_wall_yaw_ref))
        self.get_logger().info(
            f"{tag}: bump={m.get('dock_bumpout', False)} y_err={fmt_opt_m(m.get('bump_y_err'), True)} w={fmt_opt_m(m.get('bump_width_m'))} p={fmt_opt_m(m.get('bump_protrusion_m'))} "
            f"d_wall={fmt_opt_m(m.get('d_wall'))} (target={eff_target:.3f}m, err={fmt_wall_err(m, eff_target, use_side_wall)}, wall_yaw={m['wall_yaw']:+.3f}, ref={yref:+.3f}, fit={m['fit_ok']}) "
            f"d_back={m['d_back']:.3f}m d_dock={m['d_dock']:.3f}m contacts~={m['dist_to_contacts']:.3f}m amcl={self.amcl_pose}"
        )

    def _dock_no_motion_detected(self, odom_before: tuple) -> bool:
        if self.dock_result is not None or self.ext_pwr != 0 or self.vext_v >= 10.0:
            return False
        return (math.hypot(float(self.odom_x) - odom_before[0], float(self.odom_y) - odom_before[1]) + 0.2 * abs(wrap_angle(float(self.odom_th) - odom_before[2]))) < 0.01

    def _dock_contacts_made(self) -> bool:
        return self.dock_result == "DOCKED" or self.ext_pwr == 1 or self.vext_v >= 10.0

    def _capped_recovery_pull(self, req_mm: int, label: str) -> bool:
        pull_mm = self._fresh_pull_mm(req_mm)
        if pull_mm <= 25:
            self.get_logger().warning(f"{label}: fresh forward clearance unavailable/tight (capped={pull_mm}mm); aborting recovery")
            return False
        return self._send_wait_dock_step(f"#MOVE {pull_mm} 75", self.move_done_ev, 7.0)

    def _retry_after_dock_miss(self, attempt_num: int) -> str:
        self.get_logger().warning(f"Dock attempt {attempt_num} missed contacts; pulling forward up to 320mm")
        if not self._capped_recovery_pull(320, f"dock_miss_fix_{attempt_num}"):
            return "fail"
        self._dock_recover_lost(f"dock_miss_fix_{attempt_num}")
        return "retry"

    def _backup_miss_outcome(self, attempt_num: int, has_more: bool) -> str:
        return self._retry_after_dock_miss(attempt_num) if has_more else "retry"

    def _dock_abort_reason(self) -> str:
        from driver.dock_controller_helpers import dock_backup_abort_reason
        return dock_backup_abort_reason(self)

    def _eval_dock_backup_post_wait(self, attempt_num: int, has_more: bool) -> str:
        if (reason := self._dock_abort_reason()):
            self.get_logger().error(f"Dock attempt {attempt_num} hit {reason}; aborting dock")
            return "fail"
        if self.dock_result == "DOCK_REAR_BUMP":
            return self._recover_dock_rear_bump(attempt_num, has_more)
        if not self._dock_contacts_made():
            return self._backup_miss_outcome(attempt_num, has_more)
        self.get_logger().info(f"Docked cleanly via LIDAR + wiggle servo on attempt {attempt_num} (ext_pwr={self.ext_pwr}, vext={self.vext_v:.2f}V)")
        return "docked"

    def _eval_dock_backup_result(self, attempt_num: int, has_more: bool, odom_before: tuple) -> str:
        if self._dock_abort_reason():
            return self._eval_dock_backup_post_wait(attempt_num, has_more)
        if self._dock_no_motion_detected(odom_before):
            self.get_logger().warning("[DOCK_NO_MOTION] ESP32 unresponsive during dock backup -> aborting for reconnect")
            return "fail"
        time.sleep(0.75)
        return self._eval_dock_backup_post_wait(attempt_num, has_more)

    def _recover_dock_rear_bump(self, attempt_num: int, has_more: bool) -> str:
        self.get_logger().warning(f"Dock attempt {attempt_num} hit rear wheel-drop; waiting for +70mm forward clear")
        time.sleep(1.3)
        if dock_hazard_active(self):
            self.get_logger().error(f"Dock attempt {attempt_num}: wheel drop persisted after forward clear; aborting dock")
            return "fail"
        if not has_more or not self._capped_recovery_pull(240, f"dock_bump_{attempt_num}"):
            return "fail"
        self._dock_recover_lost(f"dock_bump_{attempt_num}")
        return "retry"

    def _dock_fit_invalid(self, m) -> bool:
        if m is None:
            return True
        return (not m["fit_ok"]) and abs(wrap_angle(m["wall_yaw"] - float(m.get("wall_yaw_ref", self.dock_wall_yaw_ref)))) > 0.30

    def _recover_dock_wall_miss(self, label: str, eff_target: float):
        self._dock_recover_lost(label)
        return None, eff_target, ("fail" if self._dock_aborted() else "retry")

    def _finish_prepare_walls(self, m: dict, attempt_num: int, eff_target: float, fatal: bool):
        if fatal or self._dock_aborted():
            return None, eff_target, "fail"
        return self._recover_dock_wall_miss(f"dock_lost_{attempt_num}", eff_target) if self._dock_fit_invalid(m) else (m, eff_target, "ok")

    def _prepare_dock_walls(self, attempt_num: int, lat_off: float, use_side_wall: bool):
        if not self._dock_align_staging_yaw():
            return None, 0.0, "fail"
        m = self._measure_dock_walls(self._wait_fresh_scan(timeout=5.0))
        if m is None:
            self.get_logger().warning(f"Dock attempt {attempt_num}: dock walls LIDAR unavailable (amcl={self.amcl_pose})")
            return self._recover_dock_wall_miss(f"dock_miss_{attempt_num}", 0.0)
        eff_target = self.dock_wall_target + lat_off
        self._log_dock_walls(f"Dock attempt {attempt_num} walls", m, eff_target, use_side_wall)
        m, fatal = self._dock_align_to_walls(m, attempt_num, lat_off, use_side_wall, eff_target)
        return self._finish_prepare_walls(m, attempt_num, eff_target, fatal)

    def _run_dock_servo_attempt(self, attempt_num: int, lat_off: float, use_side_wall: bool, has_more: bool) -> str:
        m, eff_target, prep_st = self._prepare_dock_walls(attempt_num, lat_off, use_side_wall)
        if prep_st != "ok":
            return prep_st
        d_c = m["dist_to_contacts"]
        wiggle_mm, max_mm = max(0, int((d_c - 0.020) * 1000)), min(650, max(180, int((d_c + 0.080) * 1000)))
        self._log_dock_walls(f"Dock attempt {attempt_num} backup (wiggle={wiggle_mm} max={max_mm})", m, eff_target, use_side_wall)
        odom_before = (float(self.odom_x), float(self.odom_y), float(self.odom_th))
        self._dock_target_odom_th, self.dock_result = None, None
        self.dock_ev.clear()
        if not self._send_line(f"#DOCK_BACK {max_mm} 25 {wiggle_mm}"):
            return "fail"
        self._steer_dock_backup_loop(lat_off, use_side_wall, eff_target, timeout_s=35.0)
        return self._eval_dock_backup_result(attempt_num, has_more, odom_before)

    def _dock_offset_done(self, i: int, total: int, out: str) -> bool:
        return i >= total or out != "retry" or self._dock_aborted()

    def _finish_dock_offsets(self, out: str, attempts_used: int) -> tuple:
        if out in ("docked", "fail"):
            return (out == "docked"), attempts_used
        docked = self._dock_contacts_made()
        if not docked:
            self._stop_wheels_if_undocked()
        return docked, attempts_used

    def _run_dock_servo_offsets(self, use_side_wall: bool):
        lateral_offsets, attempts_used, i, out = (0.0, -0.04, 0.04), 0, 0, "retry"
        while not self._dock_offset_done(i, len(lateral_offsets), out):
            attempts_used = i + 1
            out = self._run_dock_servo_attempt(attempts_used, lateral_offsets[i], use_side_wall, i < len(lateral_offsets) - 1)
            i += 1
        return self._finish_dock_offsets(out, attempts_used)

    def _lidar_dock_servo(self) -> tuple:
        if self._dock_aborted():
            return False, 0
        self._stationary_pose_fix(label="dock_pre", wait_timeout=5.5)
        return (False, 0) if self._dock_aborted() else self._run_dock_servo_offsets(self.dock_wall_target > 0.0)

    def _in_dock_staging(self, pre_m) -> bool:
        return in_staging_box_ok(self, pre_m, wrap_angle)

    def _staging_stop_now(self, st, pre_stop_seq=None) -> bool:
        from driver.follow_path_helpers import dock_seq_aborted
        return st in (GoalStatus.STATUS_SUCCEEDED, GoalStatus.STATUS_CANCELED) or dock_seq_aborted(self, pre_stop_seq)

    def _navigate_to_dock_staging(self, pre_stop_seq=None):
        offsets, st, no_progress, i, done = ((0.0, 0.0), (0.10, 0.05), (0.17, 0.0), (0.07, -0.05)), GoalStatus.STATUS_ABORTED, 0, 0, False
        while i < 6 and not done:
            sx, sy = dock_staging_xy(self, offsets, i)
            d_before = math.hypot(self.amcl_pose[0] - sx, self.amcl_pose[1] - sy)
            st = self.execute_path_goal(sx, sy, yaw=self.dock_staging_yaw, has_yaw=True, timeout_s=max(150.0, min(420.0, d_before * 20.0 + 90.0)), allow_goal_nudge=True, pre_stop_seq=pre_stop_seq)
            st, no_progress, done = staging_step_eval(self, sx, sy, i, d_before, st, no_progress, lambda s: self._staging_stop_now(s, pre_stop_seq)); i += 1
        return st

    def _recover_dock_staging_failure(self, no_progress: int):
        if no_progress >= 2 and (int(getattr(self, "_live_env_added_cells", 0)) > 0 or os.path.exists(self._env_paths()[1])):
            self.get_logger().warning("[DOCK_LIVE_ENV_RESET] Dock staging failed repeatedly -> resetting to static map")
            self._reset_live_env()
            time.sleep(0.5)
            self._clear_costmaps()
            self._stationary_pose_fix("dock_stage_fix", wait_timeout=3.5)
            return
        self._escape_open_space(prefer_back=True)
        self._clear_costmaps()

    def _pre_restage_pull_fwd(self) -> bool:
        return self._fresh_rear_tight_pull("Pre-restage")

    def _dock_step_aborted(self, pre_stop_seq=None) -> bool:
        from driver.follow_path_helpers import seq_cancelled
        return bool(self._dock_aborted() or seq_cancelled(self, pre_stop_seq))

    def _exec_restage_goal(self, pre_stop_seq=None) -> bool:
        st = self.execute_path_goal(self.dock_staging_x, self.dock_staging_y, yaw=self.dock_staging_yaw, has_yaw=True, timeout_s=60.0, allow_goal_nudge=True, pre_stop_seq=pre_stop_seq)
        if st != GoalStatus.STATUS_SUCCEEDED: self.get_logger().warning(f"Dock re-staging returned status={st}: {self.last_error}"); return False
        return not self._dock_step_aborted(pre_stop_seq)

    def _maybe_restage_after_drift(self, pre_stop_seq=None) -> bool:
        self._stationary_pose_fix("post_stage", wait_timeout=4.5)
        if self._dock_step_aborted(pre_stop_seq): return False
        if not in_staging_pose_err(self, wrap_angle): return True
        self.get_logger().warning(f"Post-staging Chamfer drift detected (amcl={[round(v, 2) for v in self.amcl_pose]}); re-staging")
        if not self._pre_restage_pull_fwd(): self.get_logger().warning("Dock re-staging aborted: pre-restage forward clearance/scan unavailable"); return False
        return self._exec_restage_goal(pre_stop_seq)

    def _ensure_in_staging(self, pre_stop_seq=None):
        from driver.follow_path_helpers import dock_seq_aborted
        in_box = self._in_dock_staging(self._measure_dock_walls(self._wait_fresh_scan(timeout=3.0)))
        if dock_seq_aborted(self, pre_stop_seq): return "Dock staging aborted"
        if in_box: return None
        st = self._navigate_to_dock_staging(pre_stop_seq=pre_stop_seq)
        return f"Failed to reach dock staging pose (status={st}): {self.last_error}" if (st != GoalStatus.STATUS_SUCCEEDED or dock_seq_aborted(self, pre_stop_seq)) else None

    def _dock_stage_and_restage_err(self, pre_stop_seq=None) -> str:
        from driver.follow_path_helpers import seq_cancelled
        if (err := self._ensure_in_staging(pre_stop_seq=pre_stop_seq)) is not None: return err
        if not self._maybe_restage_after_drift(pre_stop_seq=pre_stop_seq): return f"Dock re-staging failed after drift: {self.last_error}"
        return "Cancelled by stop" if seq_cancelled(self, pre_stop_seq) else ""

    def _run_dock_sequence(self, pre_stop_seq=None) -> tuple:
        self._send_line("#VAC 0"); self._send_line("#BRUSH 0"); self._send_line("#SIDE_BRUSH 0")
        self.vacuum_on = self.brush_on = self.side_brush_on = False
        if self.ext_pwr == 1 or self.vext_v >= 10.0: self.dock_result = "DOCKED"; return True, f"Already docked (ext_pwr={self.ext_pwr}, vext={self.vext_v:.2f}V)"
        if (err := self._dock_stage_and_restage_err(pre_stop_seq)): return False, err
        self.busy_maneuver = "dock_backup"; docked, attempts_used = self._lidar_dock_servo()
        return docked, f"Dock contact ext_pwr={self.ext_pwr} vext={self.vext_v:.2f}V ({self.dock_result}), attempts={attempts_used}, amcl={self.amcl_pose}, odom=({self.odom_x:.2f},{self.odom_y:.2f})"

    def _run_dock_locked(self, res, pre_seq: int):
        from driver.dock_controller_helpers import maybe_ros2_dock
        from driver.follow_path_helpers import activate_locked_maneuver, release_locked_maneuver
        if dock_abort_if_unengaged(self, res): return res
        if (err := activate_locked_maneuver(self, "dock_nav", pre_seq)): res.success, res.message = False, err; return res
        try:
            if not maybe_ros2_dock(self, res): res.success, res.message = self._run_dock_sequence(pre_stop_seq=pre_seq)
        except Exception as exc: self.last_error, res.success, res.message = str(exc), False, f"Dock error: {exc}"
        finally: release_locked_maneuver(self)
        return res

    def srv_dock(self, req, res):
        from driver.follow_path_helpers import run_guarded_maneuver
        if dock_abort_if_unengaged(self, res): return res
        return run_guarded_maneuver(self, lambda pre_seq: self._run_dock_locked(res, pre_seq))
