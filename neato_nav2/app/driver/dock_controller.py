# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""LIDAR dock wall measurement, staging navigation, and straight-line dock backup servo."""

import math
import os
import time

from action_msgs.msg import GoalStatus

from driver.dock_geometry import measure_dock_from_scan
from driver.geom_utils import wrap_angle


class DockControllerMixin:
    def _wait_fresh_scan(self, timeout: float = 3.0) -> list:
        self.scan_ev.clear()
        deadline = time.monotonic() + max(0.0, float(timeout))
        cancel_ev = getattr(self, "goal_cancel_ev", None)
        fresh = False
        while time.monotonic() < deadline:
            if cancel_ev is not None and cancel_ev.is_set():
                break
            rem = min(0.2, max(0.01, deadline - time.monotonic()))
            if self.scan_ev.wait(timeout=rem):
                fresh = True
                break
        self._last_wait_scan_fresh = fresh
        return list(self.last_ranges)

    def _measure_dock_walls(self, ranges: list):
        """Measure dock bump-out relative to the flat rear wall (optional side-wall fallback)."""
        default_yaw = self.dock_wall_yaw_ref + wrap_angle(self.amcl_pose[2] - self.dock_staging_yaw)
        m = measure_dock_from_scan(
            ranges,
            dock_wall_target=self.dock_wall_target,
            dock_wall_yaw_ref=self.dock_wall_yaw_ref,
            dock_rear_angle_deg=self.dock_rear_angle_deg,
            default_yaw=default_yaw,
        )
        if m is None:
            self.get_logger().warning("Dock measure_walls fail: rear wall / bump-out unavailable")
        return m

    def _dock_alive(self) -> bool:
        return bool(self.engaged and self.sock and not self.wheel_drops)

    def _dock_recover_lost(self, label: str):
        """Re-localize via Chamfer and square up to dock_staging_yaw when dock walls are lost."""
        if not self._dock_alive():
            return
        self._stationary_pose_fix(label=label, wait_timeout=5.5)
        if not self._dock_alive():
            return
        dyaw = wrap_angle(self.dock_staging_yaw - float(self.amcl_pose[2]))
        if abs(dyaw) > 0.15:
            self.rotate_done_ev.clear()
            self._send_line(f"#ROTATE_REL {dyaw:.4f}")
            self.rotate_done_ev.wait(timeout=6.0)
            time.sleep(0.2)

    def _clear_dock_step_events(self, ev):
        ev.clear()
        for name in ("stalled_ev", "bumper_ev"):
            if hasattr(self, name):
                getattr(self, name).clear()

    def _send_wait_dock_step(self, cmd: str, ev, timeout_s: float) -> bool:
        self._clear_dock_step_events(ev)
        if not self._send_line(cmd):
            return False
        if hasattr(self, "_wait_motion_ev"):
            return self._wait_motion_ev(ev, timeout_s, stop_on_bumper=True) == "done" and self._dock_alive()
        ok = bool(ev.wait(timeout=timeout_s))
        if not ok:
            self._send_line("#STOP_WHEELS")
        return ok and self._dock_alive()

    def _compute_dock_steer_cmd(self, m: dict, lat_off: float, use_side_wall: bool, eff_target: float) -> tuple:
        """Compute continuous reverse steering (delta_yaw_rad, speed_mms, rem_mm) from live LIDAR."""
        d_c = float(m["dist_to_contacts"])
        if m.get("fit_ok"):
            yaw_ref = float(m.get("wall_yaw_ref", self.dock_wall_yaw_ref))
            yaw_err = wrap_angle(float(m["wall_yaw"]) - yaw_ref)
        else:
            yaw_err = wrap_angle(float(self.amcl_pose[2]) - float(self.dock_staging_yaw))
        y_err = float(self._select_dock_lateral_err(m, lat_off, use_side_wall, eff_target) or 0.0)
        taper = min(1.0, max(0.0, (d_c - 0.03) / 0.08))
        lookahead = max(0.18, min(0.36, d_c))
        yaw_target_rel = max(-0.42, min(0.42, 2.4 * math.atan2(y_err, lookahead) * taper))
        delta_yaw = max(-0.42, min(0.42, wrap_angle(yaw_target_rel - yaw_err)))
        spd_mms = 32 if d_c > 0.22 else (24 if d_c > 0.10 else 18)
        rem_mm = int(max(65, min(700, (d_c + 0.070) * 1000)))
        return delta_yaw, spd_mms, rem_mm

    def _dock_backup_finished(self) -> bool:
        return bool(self.dock_ev.is_set() or self._dock_aborted())

    def _close_range_square_steer(self, m: dict):
        target_th = getattr(self, "_dock_target_odom_th", None)
        if target_th is None:
            return None
        dyaw = max(-0.42, min(0.42, wrap_angle(float(target_th) - float(getattr(self, "odom_th", 0.0)))))
        d_c = float(m.get("dist_to_contacts", 0.10))
        rem_mm = int(max(65, min(260, (d_c + 0.070) * 1000)))
        return dyaw, 18, rem_mm

    def _try_send_dock_steer(self, lat_off: float, use_side_wall: bool, eff_target: float, last_steer_ts: float) -> float:
        now = time.monotonic()
        if (now - last_steer_ts) < 0.18:
            return last_steer_ts
        m = self._measure_dock_walls(list(self.last_ranges))
        if m is None:
            return last_steer_ts
        if m.get("back_fit_ok") and float(m.get("d_back", 1.0)) < 0.26:
            cmd = self._close_range_square_steer(m)
            if cmd is None:
                return last_steer_ts
            delta_yaw, spd_mms, rem_mm = cmd
        else:
            if m.get("fit_ok"):
                yaw_ref = float(m.get("wall_yaw_ref", self.dock_wall_yaw_ref))
                yaw_err = wrap_angle(float(m["wall_yaw"]) - yaw_ref)
                self._dock_target_odom_th = wrap_angle(float(getattr(self, "odom_th", 0.0)) - yaw_err)
            delta_yaw, spd_mms, rem_mm = self._compute_dock_steer_cmd(m, lat_off, use_side_wall, eff_target)
        self._send_line(f"#DOCK_STEER {delta_yaw:.4f} {spd_mms} {rem_mm}")
        return now

    def _stop_wheels_if_undocked(self):
        if not self.dock_ev.is_set() and getattr(self, "sock", None) is not None:
            self._send_line("#STOP_WHEELS")

    def _steer_dock_backup_loop(self, lat_off: float, use_side_wall: bool, eff_target: float, timeout_s: float = 35.0):
        """Continuously steer reverse docking heading & speed using live LIDAR until dock_ev sets."""
        scan_ev = getattr(self, "scan_ev", None)
        if scan_ev is None:
            self.dock_ev.wait(timeout=timeout_s)
            return
        deadline, last_steer_ts = time.monotonic() + timeout_s, 0.0
        while time.monotonic() < deadline and not self._dock_backup_finished():
            scan_ev.clear()
            got_scan = bool(scan_ev.wait(timeout=0.20))
            if self._dock_backup_finished():
                return
            if got_scan:
                last_steer_ts = self._try_send_dock_steer(lat_off, use_side_wall, eff_target, last_steer_ts)
        self._stop_wheels_if_undocked()

    def _dock_aborted(self) -> bool:
        if self.goal_cancel_ev.is_set() or not self._dock_alive():
            self.get_logger().warning(f"Dock servo aborted (cancel={self.goal_cancel_ev.is_set()}, engaged={self.engaged}, sock={bool(self.sock)}, wheel_drops={self.wheel_drops})")
            return True
        return False

    def _sector_ranges(self, start_deg: int, end_deg: int) -> list:
        return [self.last_ranges[d % 360] for d in range(start_deg, end_deg) if 0.14 <= self.last_ranges[d % 360] <= 5.0]

    def _rear_tight_fwd_open(self) -> bool:
        rear_vals, fwd_vals = self._sector_ranges(155, 206), self._sector_ranges(-25, 26)
        return bool(rear_vals and min(rear_vals) < 0.24 and fwd_vals and min(fwd_vals) > 0.42)

    def _dock_align_staging_yaw(self) -> bool:
        if abs(wrap_angle(self.amcl_pose[2] - self.dock_staging_yaw)) <= 0.15:
            return True
        if self._rear_tight_fwd_open():
            self.get_logger().info("Dock pre-rotate: rear tight (<0.24m) -> pulling forward 220mm into open space")
            if not self._send_wait_dock_step("#MOVE 220 75", self.move_done_ev, 6.0) or self._dock_aborted():
                return False
            time.sleep(0.2)
        if not self._send_wait_dock_step(f"#ROTATE {self.dock_staging_yaw:.4f}", self.rotate_done_ev, 6.0) or self._dock_aborted():
            return False
        time.sleep(0.2)
        return True

    def _dock_step_and_remeasure(self, cmd: str, ev, timeout_s: float):
        if not self._send_wait_dock_step(cmd, ev, timeout_s) or self._dock_aborted():
            return None, True
        time.sleep(0.2)
        return self._measure_dock_walls(self._wait_fresh_scan(timeout=5.0)), False

    def _cap_pull_forward_mm(self, pull_mm: int) -> int:
        fwd_vals = [float(r) for r in (self.last_ranges[335:] + self.last_ranges[:26]) if math.isfinite(float(r)) and 0.14 <= float(r) <= 5.0]
        if not fwd_vals:
            return pull_mm
        return min(pull_mm, int((min(fwd_vals) - 0.325) * 1000))

    @staticmethod
    def _dock_need_dist(m: dict, y_err) -> float:
        if not (m.get("dock_bumpout") or m.get("dock_notch")) and float(m.get("d_back", 1.0)) < 0.42:
            return 0.48
        return max(0.28, 0.16 + 2.8 * abs(y_err)) if (y_err is not None and abs(y_err) > 0.04) else 0.0

    def _dock_pull_forward_if_tight(self, m: dict, y_err):
        need_d = self._dock_need_dist(m, y_err)
        if need_d <= 0.0 or float(m["d_back"]) >= need_d:
            return m, False
        pull_mm = self._cap_pull_forward_mm(int((min(0.60, need_d + 0.16) - float(m["d_back"])) * 1000))
        return (m, False) if pull_mm <= 25 else self._dock_step_and_remeasure(f"#MOVE {pull_mm} 90", self.move_done_ev, 7.0)

    def _dock_align_to_walls(self, m: dict, attempt_num: int, lat_off: float, use_side_wall: bool, eff_target: float):
        y_err = self._select_dock_lateral_err(m, lat_off, use_side_wall, eff_target)
        m, fatal = self._dock_pull_forward_if_tight(m, y_err)
        if fatal or m is None:
            return None, fatal
        yaw_ref = float(m.get("wall_yaw_ref", self.dock_wall_yaw_ref))
        yaw_err = wrap_angle(float(m["wall_yaw"]) - yaw_ref)
        if m["fit_ok"] and 0.35 < abs(yaw_err) < 0.90:
            self.get_logger().info(f"Dock coarse square-up: wall_yaw={m['wall_yaw']:+.3f} ref={yaw_ref:+.3f} err={yaw_err:+.3f}rad")
            return self._dock_step_and_remeasure(f"#ROTATE_REL {-yaw_err:.4f}", self.rotate_done_ev, 6.0)
        return m, False

    @staticmethod
    def _side_wall_err(m: dict, use_side_wall: bool, eff_target: float):
        if use_side_wall and m.get("d_wall") is not None and 0.16 <= float(m["d_wall"]) <= 1.00:
            return float(m["d_wall"]) - eff_target
        return None

    @staticmethod
    def _dock_bump_or_close_err(m: dict, lat_off: float):
        if m.get("dock_bumpout") and m.get("bump_y_err") is not None:
            return True, float(m["bump_y_err"]) - lat_off
        if (not m.get("dock_bumpout")) and m.get("back_fit_ok") and float(m.get("dist_to_contacts", 1.0)) <= 0.14:
            return True, 0.0
        return False, None

    def _select_dock_lateral_err(self, m: dict, lat_off: float, use_side_wall: bool, eff_target: float):
        found, val = self._dock_bump_or_close_err(m, lat_off)
        if found:
            return val
        w_err = self._side_wall_err(m, use_side_wall, eff_target)
        if w_err is not None:
            return w_err
        return (float(m["notch_y_err"]) - lat_off) if (m.get("dock_notch") and m.get("notch_y_err") is not None) else None

    def _log_dock_walls(self, tag: str, m: dict, eff_target: float, use_side_wall: bool):
        dw = f"{m['d_wall']:.3f}m" if m.get("d_wall") is not None else "None"
        err = f"{m['d_wall'] - eff_target:+.3f}m" if (use_side_wall and m.get("d_wall") is not None) else "disabled"
        by = f"{m['bump_y_err']:+.3f}m" if m.get("bump_y_err") is not None else "None"
        bw = f"{m['bump_width_m']:.3f}m" if m.get("bump_width_m") is not None else "None"
        bp = f"{m['bump_protrusion_m']:.3f}m" if m.get("bump_protrusion_m") is not None else "None"
        yref = float(m.get("wall_yaw_ref", self.dock_wall_yaw_ref))
        self.get_logger().info(
            f"{tag}: bump={m.get('dock_bumpout', False)} y_err={by} w={bw} p={bp} "
            f"d_wall={dw} (target={eff_target:.3f}m, err={err}, wall_yaw={m['wall_yaw']:+.3f}, ref={yref:+.3f}, fit={m['fit_ok']}) "
            f"d_back={m['d_back']:.3f}m d_dock={m['d_dock']:.3f}m contacts~={m['dist_to_contacts']:.3f}m amcl={self.amcl_pose}"
        )

    def _dock_no_motion_detected(self, odom_before: tuple) -> bool:
        if self.dock_result is not None or self.ext_pwr != 0 or self.vext_v >= 10.0:
            return False
        moved = math.hypot(float(self.odom_x) - odom_before[0], float(self.odom_y) - odom_before[1]) + 0.2 * abs(wrap_angle(float(self.odom_th) - odom_before[2]))
        return moved < 0.01

    def _dock_contacts_made(self) -> bool:
        return self.dock_result == "DOCKED" or self.ext_pwr == 1 or self.vext_v >= 10.0

    def _retry_after_dock_miss(self, attempt_num: int) -> str:
        self.get_logger().warning(f"Dock attempt {attempt_num} missed contacts; pulling forward 320mm")
        if not self._send_wait_dock_step("#MOVE 320 75", self.move_done_ev, 7.0):
            return "fail"
        self._dock_recover_lost(f"dock_miss_fix_{attempt_num}")
        return "retry"

    def _eval_dock_backup_result(self, attempt_num: int, has_more: bool, odom_before: tuple) -> str:
        if self._dock_no_motion_detected(odom_before):
            self.get_logger().warning("[DOCK_NO_MOTION] ESP32 unresponsive during dock backup -> aborting for reconnect")
            return "fail"
        time.sleep(0.75)
        if self.dock_result == "DOCK_REAR_BUMP":
            return self._recover_dock_rear_bump(attempt_num, has_more)
        if self.dock_result == "WHEEL_DROP" or self.wheel_drops:
            self.get_logger().error(f"Dock attempt {attempt_num} hit WHEEL_DROP; aborting dock")
            return "fail"
        if self._dock_contacts_made():
            self.get_logger().info(f"Docked cleanly via LIDAR + wiggle servo on attempt {attempt_num} (ext_pwr={self.ext_pwr}, vext={self.vext_v:.2f}V)")
            return "docked"
        return self._retry_after_dock_miss(attempt_num) if has_more else "retry"

    def _recover_dock_rear_bump(self, attempt_num: int, has_more: bool) -> str:
        self.get_logger().warning(f"Dock attempt {attempt_num} hit rear wheel-drop; waiting for +80mm forward clear")
        time.sleep(1.3)
        if self.wheel_drops:
            self.get_logger().error(f"Dock attempt {attempt_num}: wheel drop persisted after forward clear; aborting dock")
            return "fail"
        if has_more:
            if not self._send_wait_dock_step("#MOVE 240 75", self.move_done_ev, 7.0):
                return "fail"
            self._dock_recover_lost(f"dock_bump_{attempt_num}")
            return "retry"
        return "fail"

    def _dock_fit_invalid(self, m) -> bool:
        if m is None:
            return True
        yaw_ref = float(m.get("wall_yaw_ref", self.dock_wall_yaw_ref))
        return (not m["fit_ok"]) and abs(wrap_angle(m["wall_yaw"] - yaw_ref)) > 0.30

    def _recover_dock_wall_miss(self, label: str, eff_target: float):
        self._dock_recover_lost(label)
        return None, eff_target, ("fail" if self._dock_aborted() else "retry")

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
        if fatal or self._dock_aborted():
            return None, eff_target, "fail"
        if self._dock_fit_invalid(m):
            return self._recover_dock_wall_miss(f"dock_lost_{attempt_num}", eff_target)
        return m, eff_target, "ok"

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

    def _run_dock_servo_offsets(self, use_side_wall: bool):
        lateral_offsets, attempts_used = (0.0, -0.04, 0.04), 0
        for attempt, lat_off in enumerate(lateral_offsets):
            if self._dock_aborted():
                return False, attempts_used
            attempts_used = attempt + 1
            out = self._run_dock_servo_attempt(attempts_used, lat_off, use_side_wall, attempt < len(lateral_offsets) - 1)
            if out in ("docked", "fail"):
                return (out == "docked"), attempts_used
        docked = bool(self.ext_pwr == 1 or self.dock_result == "DOCKED")
        if not docked and getattr(self, "sock", None) is not None:
            self._send_line("#STOP_WHEELS")
        return docked, attempts_used

    def _lidar_dock_servo(self) -> tuple:
        if self._dock_aborted():
            return False, 0
        self._stationary_pose_fix(label="dock_pre", wait_timeout=5.5)
        if self._dock_aborted():
            return False, 0
        return self._run_dock_servo_offsets(self.dock_wall_target > 0.0)

    def _in_dock_staging(self, pre_m) -> bool:
        return (
            pre_m is not None and pre_m["d_back"] < 1.15
            and abs(self.amcl_pose[0] - self.dock_staging_x) < 0.45
            and abs(self.amcl_pose[1] - self.dock_staging_y) < 0.25
            and abs(wrap_angle(self.amcl_pose[2] - self.dock_staging_yaw)) < 0.55
        )

    def _staging_stop_now(self, st) -> bool:
        return st == GoalStatus.STATUS_SUCCEEDED or not self.engaged or bool(self.wheel_drops) or self.goal_cancel_ev.is_set()

    def _navigate_to_dock_staging(self):
        offsets, st, no_progress = ((0.0, 0.0), (0.10, 0.05), (0.17, 0.0), (0.07, -0.05)), GoalStatus.STATUS_ABORTED, 0
        for i in range(6):
            sx, sy = self.dock_staging_x + offsets[i % len(offsets)][0], self.dock_staging_y + offsets[i % len(offsets)][1]
            d_before = math.hypot(self.amcl_pose[0] - sx, self.amcl_pose[1] - sy)
            st = self.execute_path_goal(sx, sy, yaw=self.dock_staging_yaw, has_yaw=True, timeout_s=max(150.0, min(420.0, d_before * 20.0 + 90.0)), allow_goal_nudge=True)
            if self._staging_stop_now(st):
                break
            d_after = math.hypot(self.amcl_pose[0] - sx, self.amcl_pose[1] - sy)
            if d_after < d_before - 1.5:
                no_progress = 0
                self.get_logger().warning(f"Staging ({sx:.2f}, {sy:.2f}) attempt {i+1}/6 made {d_before-d_after:.1f}m progress ({self.last_error}); continuing")
                continue
            no_progress += 1
            self.get_logger().warning(f"Staging ({sx:.2f}, {sy:.2f}) attempt {i+1}/6 failed (st={st}, no_progress={no_progress}/3): {self.last_error}")
            if no_progress >= 3:
                break
            self._recover_dock_staging_failure(no_progress)
        return st

    def _recover_dock_staging_failure(self, no_progress: int):
        if no_progress >= 2 and (int(getattr(self, "_live_env_added_cells", 0)) > 0 or os.path.exists(self._env_paths()[1])):
            self.get_logger().warning("[DOCK_LIVE_ENV_RESET] Dock staging failed repeatedly -> resetting to static map")
            self._reset_live_env()
            time.sleep(0.5)
            self._clear_costmaps()
            self._stationary_pose_fix("dock_stage_fix", wait_timeout=3.5)
        else:
            self._escape_open_space(prefer_back=True)
            self._clear_costmaps()

    def _maybe_restage_after_drift(self):
        self._stationary_pose_fix("post_stage", wait_timeout=4.5)
        drifted = (
            abs(self.amcl_pose[0] - self.dock_staging_x) > 0.25
            or abs(self.amcl_pose[1] - self.dock_staging_y) > 0.12
            or abs(wrap_angle(self.amcl_pose[2] - self.dock_staging_yaw)) > 0.35
        )
        if not drifted:
            return
        self.get_logger().warning(f"Post-staging Chamfer drift detected (amcl={[round(v, 2) for v in self.amcl_pose]}); re-staging")
        if self._rear_tight_fwd_open():
            self.get_logger().info("Pre-restage: rear tight (<0.24m) -> pulling forward 220mm into open space")
            self._send_wait_dock_step("#MOVE 220 75", self.move_done_ev, 6.0)
            time.sleep(0.2)
        st = self.execute_path_goal(self.dock_staging_x, self.dock_staging_y, yaw=self.dock_staging_yaw, has_yaw=True, timeout_s=60.0, allow_goal_nudge=True)
        if st != GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().warning(f"Dock re-staging returned status={st}: {self.last_error}")

    def _run_dock_sequence(self) -> tuple:
        self._send_line("#VAC 0")
        self._send_line("#BRUSH 0")
        self.vacuum_on = self.brush_on = False
        if self.ext_pwr == 1 or self.vext_v >= 10.0:
            self.dock_result = "DOCKED"
            return True, f"Already docked (ext_pwr={self.ext_pwr}, vext={self.vext_v:.2f}V)"
        pre_m = self._measure_dock_walls(self._wait_fresh_scan(timeout=3.0))
        if not self._in_dock_staging(pre_m):
            st = self._navigate_to_dock_staging()
            if st != GoalStatus.STATUS_SUCCEEDED or not self.engaged or self.goal_cancel_ev.is_set():
                return False, f"Failed to reach dock staging pose (status={st}): {self.last_error}"
        self._maybe_restage_after_drift()
        self.busy_maneuver = "dock_backup"
        docked, attempts_used = self._lidar_dock_servo()
        return docked, f"Dock contact ext_pwr={self.ext_pwr} vext={self.vext_v:.2f}V ({self.dock_result}), attempts={attempts_used}, amcl={self.amcl_pose}, odom=({self.odom_x:.2f},{self.odom_y:.2f})"

    def srv_dock(self, req, res):
        if not (self.engaged and self.auto_mode and self.sock):
            res.success, res.message = False, "Engage robot first"
            return res
        self.cancel_active_goal()
        self.goal_cancel_ev.clear()
        with self.ctrl_lock:
            self.busy_maneuver = "dock_nav"
            try:
                res.success, res.message = self._run_dock_sequence()
            except Exception as exc:
                self.last_error, res.success, res.message = str(exc), False, f"Dock error: {exc}"
            finally:
                self.busy_maneuver = None
        return res
