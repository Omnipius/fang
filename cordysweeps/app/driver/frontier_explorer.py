# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Autonomous frontier exploration for single-pass zero-prior-map 2 cm room discovery."""

from contextlib import nullcontext
import math
import os
import threading
import time
from types import SimpleNamespace

import numpy as np

from chassis_geom import turret_extent_rear_m
from driver.dock_controller_helpers import dock_hazard_active
from driver.frontier_explorer_helpers import (
    driver_on_ext_power,
    driver_slam_raw,
    ha_switch_off_quiet,
    handle_unreachable_frontier,
    join_thread_if_other,
    return_link_lost,
    return_nav_ready,
    return_status_terminal,
    rotate_near_wall_goal,
    run_return_step,
    run_srv_undock,
    safe_explore_log,
    set_attr_event,
    stop_wheels_quiet,
    timed_out_or_fault,
    valid_arc_min,
    wait_scan_or_sleep,
)
from driver.frontier_grid import (  # noqa: F401
    detect_frontiers,
    driver_has_fault,
    driver_sensor_flags,
    explore_attempt_aborted,
    move_step_succeeded,
    plan_frontier_path,
    reset_if_has,
    update_goal_attempt,
)


def _log(driver, msg: str):
    if hasattr(driver, "get_logger"):
        safe_explore_log(driver, msg)


def _arc_min_range(ranges: list, lo_deg: int, hi_deg: int, lds_min_m: float = 0.16, lds_max_m: float = 5.05) -> float:
    if not ranges or len(ranges) < 360:
        return 0.0
    return valid_arc_min(ranges, lo_deg, hi_deg, lds_min_m=lds_min_m, lds_max_m=lds_max_m)


def _send_explore_teardown_cmds(drv):
    try:
        if hasattr(drv, "_send_line"):
            drv._send_line("#STOP")
        if hasattr(drv, "_handshake_cmd"):
            drv._handshake_cmd("#AUTO OFF", wait_s=1.5, expect="#ACK AUTO_OFF")
            drv._handshake_cmd("SetLDSRotation Off", wait_s=1.5)
            drv._handshake_cmd("TestMode Off", wait_s=1.5)
    except Exception as exc:
        _log(drv, f"Post-save disengage command warning: {exc}")


class FrontierExplorer:
    """Autonomous single-pass frontier explorer driving CordySweepsDriver motion primitives."""

    def __init__(self, driver, max_duration_s: float = None, min_battery_pct: float = 22.0):
        self.driver = driver
        env_max = float(os.environ.get("NEATO_EXPLORE_MAX_S", "2400.0") or "2400.0")
        self.max_duration_s = env_max if max_duration_s is None else float(max_duration_s)
        self.min_battery_pct = float(min_battery_pct)
        self._stop_ev = threading.Event()
        self._thread = None
        self._lock = threading.Lock()
        self.state = "idle"
        self.message = "Idle"
        self.frontiers_visited = 0
        self.failed_goals = []
        self._goal_attempts = []
        self._reconnect_count = 0
        self.start_pose = (0.0, 0.0, 0.0)

    def _set_status(self, state: str, msg: str):
        with self._lock:
            self.state = state
            self.message = msg

    def get_status(self) -> dict:
        with self._lock:
            return {
                "state": self.state, "message": self.message,
                "frontiers_visited": self.frontiers_visited,
                "failed_goals": len(self.failed_goals),
                "running": bool(self._thread is not None and self._thread.is_alive()),
            }

    def start(self, auto_save: bool = True, auto_calibrate: bool = False):
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            self._stop_ev.clear()
            cancel_ev = getattr(self.driver, "goal_cancel_ev", None)
            if cancel_ev is not None:
                cancel_ev.clear()
            self.failed_goals = []
            self._goal_attempts = []
            self._reconnect_count = 0
            self.frontiers_visited = 0
            self.state = "starting"
            self.message = "Starting zero-prior exploration"
            self._thread = threading.Thread(target=self._run, args=(bool(auto_save), bool(auto_calibrate)), daemon=True)
            self._thread.start()
            return True

    def _signal_stop_driver(self, stop_rx: bool = True):
        attrs = ("rx_stop_ev", "goal_cancel_ev") if stop_rx else ("goal_cancel_ev",)
        for attr in attrs:
            set_attr_event(self.driver, attr)
        cal = getattr(self.driver, "_auto_calibrator", None)
        if cal is not None and hasattr(cal, "stop"):
            cal.stop()

    def stop(self, timeout_s: float = 5.0, stop_rx: bool = True):
        self._stop_ev.set()
        self._signal_stop_driver(stop_rx=stop_rx)
        stop_wheels_quiet(self.driver)
        with self._lock:
            th = self._thread
        join_thread_if_other(th, timeout_s)

    def _current_pose(self) -> tuple:
        p = getattr(self.driver, "amcl_pose", None) or [0.0, 0.0, 0.0]
        return float(p[0]), float(p[1]), float(p[2])

    def _live_builder_grid(self):
        builder = getattr(self.driver, "_remap_2cm", None)
        return builder.export_live_grid() if (builder is not None and hasattr(builder, "export_live_grid")) else None

    def _export_grid(self):
        live = self._live_builder_grid()
        if live is not None:
            return live
        exported = driver_slam_raw(self.driver)
        if exported is None:
            return None
        raw, _w, _h, res, ox, oy = exported
        return raw, np.zeros_like(raw, dtype=bool), res, ox, oy

    def _stop_requested(self) -> bool:
        stop_ev = getattr(self, "_stop_ev", None)
        ev = getattr(self.driver, "goal_cancel_ev", None)
        return bool(stop_ev is not None and stop_ev.is_set()) or bool(ev is not None and ev.is_set())

    def _safe_backoff(self):
        if self._stop_requested():
            return
        t_rear = turret_extent_rear_m(getattr(self.driver, "kinematics", None))
        lds_min_m = float(getattr(self.driver, "lds_min_range_m", 0.16))
        lds_max_m = float(getattr(self.driver, "lds_max_range_m", 5.05))
        rear_min = _arc_min_range(getattr(self.driver, "last_ranges", []), 155, 205, lds_min_m=lds_min_m, lds_max_m=lds_max_m)
        if rear_min >= max(0.20, t_rear + 0.11):
            self.driver.execute_move_primitive(-0.08, 0.08, stop_on_obstacle=False)

    def _reconnect_allowed(self) -> bool:
        if self._stop_ev.is_set() or dock_hazard_active(self.driver):
            return False
        return self._reconnect_count < 6 and hasattr(self.driver, "_reconnect_manual_mapping_once")

    def _mark_tracker_wide(self):
        tr = getattr(self.driver, "_realtime_tracker", None)
        if tr is not None:
            tr.mark_wide_search()

    def _driver_ready_after_reconnect(self) -> bool:
        return not self._stop_ev.is_set() and not dock_hazard_active(self.driver) and bool(getattr(self.driver, "engaged", False) and getattr(self.driver, "sock", None) is not None)

    def _hot_reconnect_once(self, attempt: int):
        _log(self.driver, f"Hot reconnect attempt {attempt}/3 (total={self._reconnect_count + 1}/6)")
        if not self.driver._reconnect_manual_mapping_once():
            return None
        self._reconnect_count += 1
        self._mark_tracker_wide()
        self._wait_initial_sensors(timeout_s=4.0)
        return bool(self._driver_ready_after_reconnect())

    def _try_hot_reconnect(self) -> bool:
        if not self._reconnect_allowed():
            return False
        attempt, res = 1, None
        while res is None and attempt <= 3 and not explore_attempt_aborted(self._stop_ev, self.driver, attempt):
            res = self._hot_reconnect_once(attempt)
            attempt += 1
        return bool(res)

    def _step_leg_toward(self, wx: float, wy: float) -> str:
        rx, ry, _ = self._current_pose()
        dist = math.hypot(wx - rx, wy - ry)
        if dist < 0.10:
            return "done"
        if not (self.driver.execute_rotate_primitive(math.atan2(wy - ry, wx - rx), wait_scan=True) or {}).get("success", False):
            return "fail"
        if not move_step_succeeded(self.driver.execute_move_primitive(min(dist, 1.0), 0.14, stop_on_obstacle=True)):
            self._safe_backoff()
            return "fail"
        return "step"

    def _leg_can_continue(self, res: str, step: int) -> bool:
        cancel_ev = getattr(self.driver, "goal_cancel_ev", None)
        cancelled = cancel_ev is not None and cancel_ev.is_set()
        return res == "step" and step < 12 and not self._stop_ev.is_set() and not cancelled

    def _drive_leg_to(self, wx: float, wy: float) -> bool:
        step, res = 0, "step"
        while self._leg_can_continue(res, step) and getattr(self.driver, "engaged", True):
            res = self._step_leg_toward(wx, wy)
            step += 1
        return res == "done"

    def _drive_waypoints(self, wps: list) -> bool:
        return all(self._drive_leg_to(wx, wy) for wx, wy in wps)

    def _link_lost(self) -> bool:
        return not getattr(self.driver, "engaged", False) or getattr(self.driver, "sock", None) is None

    def _low_battery_abort(self) -> bool:
        return bool(getattr(self.driver, "fuel_valid", False) and float(getattr(self.driver, "fuel_pct", 100.0)) <= self.min_battery_pct)

    def _should_abort_safety(self, t0: float) -> str:
        if self._stop_ev.is_set():
            return "cancelled"
        if self._link_lost() and not self._try_hot_reconnect():
            return "disconnected"
        return timed_out_or_fault(t0, self.max_duration_s, self.driver, driver_has_fault, self._low_battery_abort)

    def _anchor_mapping_dock_refs(self):
        drv = self.driver
        drv.dock_staging_yaw = self.start_pose[2]
        cal = None
        if getattr(drv, "dock_calib_ranges", None) and hasattr(drv, "_compute_dock_calibration"):
            cal = drv._compute_dock_calibration(drv.dock_calib_ranges)
        if cal:
            drv.dock_wall_target = float(cal.get("dock_wall_target_m", 0.0))
            drv.dock_wall_yaw_ref = float(cal.get("dock_wall_yaw_ref_rad", 0.0))
            drv.dock_rear_angle_deg = float(cal.get("dock_rear_angle_deg", 180.0))
            drv.dock_wall_side = str(cal.get("dock_wall_side") or "").strip().lower()
        else:
            drv.dock_wall_target, drv.dock_wall_yaw_ref, drv.dock_rear_angle_deg, drv.dock_wall_side = 0.0, 0.0, 180.0, ""

    def _dock_after_return(self):
        _log(self.driver, "Docking after return")
        if getattr(self.driver, "mode", "") == "mapping" and hasattr(self.driver, "_lidar_dock_servo"):
            self._anchor_mapping_dock_refs()
            lock = getattr(self.driver, "ctrl_lock", None) or nullcontext()
            with lock:
                self.driver.busy_maneuver = "dock_backup"
                try:
                    self.driver._lidar_dock_servo()
                finally:
                    self.driver.busy_maneuver = None
            return
        if hasattr(self.driver, "srv_dock"):
            self.driver.srv_dock(None, SimpleNamespace(success=False, message=""))

    def _can_return_drive(self, reason: str) -> bool:
        return (
            reason in ("complete", "low_battery", "timeout")
            and not self._stop_ev.is_set()
            and bool(getattr(self.driver, "engaged", False))
            and getattr(self.driver, "sock", None) is not None
            and not dock_hazard_active(self.driver)
        )

    def _teardown_explore_sock(self, drv):
        with (getattr(drv, "ctrl_lock", None) or nullcontext()):
            if getattr(drv, "sock", None) is not None:
                _send_explore_teardown_cmds(drv)
                reset_if_has(getattr(drv, "rx_stop_ev", None), "set")
                reset_if_has(drv, "_handle_disconnect")

    def _disengage_after_explore(self):
        drv = self.driver
        drv.engaged = drv.auto_mode = drv.vacuum_on = drv.brush_on = drv.side_brush_on = False
        if getattr(drv, "sock", None) is not None:
            self._teardown_explore_sock(drv)
        if hasattr(drv, "ha_switch"):
            ha_switch_off_quiet(drv)

    def _at_start_dock_area(self) -> bool:
        rx, ry, _rth = self._current_pose()
        return math.hypot(rx - self.start_pose[0], ry - self.start_pose[1]) <= 0.45

    def _ensure_return_link(self) -> bool:
        if self._stop_ev.is_set() or dock_hazard_active(self.driver):
            return False
        if getattr(self.driver, "engaged", False) and getattr(self.driver, "sock", None) is not None:
            return True
        return self._try_hot_reconnect()

    def _return_dist_to_dock(self, xy: tuple) -> float:
        return math.hypot(xy[0] - self.start_pose[0], xy[1] - self.start_pose[1])

    def _return_interrupted_progressed(self, attempt: int, max_attempts: int, d_before: float) -> bool:
        d_after = self._return_dist_to_dock(self._current_pose()[:2])
        _log(self.driver, f"Return attempt {attempt}/{max_attempts} interrupted (dist {d_before:.2f}m -> {d_after:.2f}m); replanning")
        return (d_before - d_after) >= 0.20

    def _return_drive_reached(self, path: list) -> bool:
        return self._drive_waypoints(path) or self._at_start_dock_area()

    def _run_return_attempt(self, attempt: int, max_attempts: int) -> tuple:
        """Return (status, progressed) for one replanned return-to-dock leg."""
        grid = self._export_grid()
        if grid is None: return "abort", False
        raw, _vis, res, ox, oy = grid
        cur_xy = self._current_pose()[:2]
        d_before = self._return_dist_to_dock(cur_xy)
        path = plan_frontier_path(raw, res, ox, oy, cur_xy, self.start_pose[:2])
        if not path:
            self._safe_backoff()
            return "retry_wait", False
        if self._return_drive_reached(path): return "reached", True
        if return_link_lost(self.driver): return "disconnect", False
        return "retry", self._return_interrupted_progressed(attempt, max_attempts, d_before)

    def _next_return_stalls(self, status: str, progressed: bool, stalls: int) -> int:
        if status == "disconnect":
            return stalls
        return 0 if progressed else stalls + 1

    def _return_step_stop(self, status: str, stalls: int) -> bool:
        return stalls >= 2 or (status == "retry_wait" and self._stop_ev.wait(0.5))

    def _return_leg_ready(self, reason: str) -> bool:
        return self._ensure_return_link() and self._can_return_drive(reason)

    def _navigate_to_start_dock(self, reason: str, max_attempts: int = 6) -> bool:
        if reason not in ("complete", "low_battery", "timeout"):
            return False
        stalls, attempt, done = 0, 1, None
        while done is None and attempt <= max_attempts:
            done, stalls = run_return_step(self, reason, attempt, max_attempts, stalls)
            attempt += 1
        return self._at_start_dock_area() if done is None else done

    def _align_return_heading(self) -> bool:
        if not hasattr(self.driver, "execute_rotate_primitive"):
            return True
        rot = self.driver.execute_rotate_primitive(self.start_pose[2], wait_scan=True)
        return bool((rot or {}).get("success", False))

    def _drive_return_and_dock(self, reason: str):
        self._set_status("returning", f"Returning to dock ({reason})")
        _log(self.driver, f"Returning to start pose {self.start_pose} ({reason})")
        if not return_nav_ready(self, reason):
            _log(self.driver, "Return incomplete or not near dock; skipping blind dock servo")
            return
        if not self._align_return_heading():
            _log(self.driver, "Return heading align failed; skipping dock servo")
            return
        if self._can_return_drive(reason):
            self._dock_after_return()

    def _should_save_explore_map(self, auto_save: bool, reason: str) -> bool:
        return auto_save and (reason in ("complete", "low_battery", "timeout") or (reason == "disconnected" and self.frontiers_visited >= 1))

    def _finalize_explore_save(self, auto_save: bool, reason: str) -> bool:
        saved_ok = False
        if self._should_save_explore_map(auto_save, reason):
            self._set_status("saving", "Saving auto-aligned 2 cm map")
            _log(self.driver, f"Saving 2 cm map ({reason})")
            res = self.driver.save_mapping()
            saved_ok = bool((res or {}).get("success", False))
            _log(self.driver, f"Save result: {res}")
        if reason in ("complete", "low_battery", "timeout", "disconnected"):
            self._disengage_after_explore()
        return saved_ok

    def _return_and_save(self, auto_save: bool, reason: str):
        saved_ok = False
        try:
            if self._can_return_drive(reason):
                self._drive_return_and_dock(reason)
        finally:
            saved_ok = self._finalize_explore_save(auto_save, reason)
        self._set_status("completed" if reason == "complete" else reason, f"Exploration finished ({reason})")
        _log(self.driver, f"Finished ({reason}, frontiers_visited={self.frontiers_visited}, saved={saved_ok})")

    def _sensor_wait_step(self, track_telem: bool, deadline: float) -> bool:
        has_telem, has_scan = driver_sensor_flags(self.driver, track_telem)
        if has_telem and has_scan:
            return True
        wait_scan_or_sleep(self.driver, has_scan, deadline)
        return False

    def _sensors_wait_continue(self, ready: bool, deadline: float) -> bool:
        return (not ready) and time.monotonic() < deadline and not self._stop_ev.is_set()

    def _wait_initial_sensors(self, timeout_s: float = 4.0):
        deadline, track_telem, ready = time.monotonic() + float(timeout_s), hasattr(self.driver, "_last_telem_ts"), False
        while self._sensors_wait_continue(ready, deadline):
            ready = self._sensor_wait_step(track_telem, deadline)

    def _reset_map_after_cal(self):
        if self._stop_ev.is_set():
            return
        ch_lock = getattr(self.driver, "_chamfer_lock", None)
        with (ch_lock if ch_lock is not None else nullcontext()):
            self.driver._chamfer_scan = None
        reset_if_has(getattr(self.driver, "_remap_2cm", None), "reset")
        reset_if_has(getattr(self.driver, "_realtime_tracker", None), "reset")
        if hasattr(self.driver, "_wait_fresh_scan"):
            self.driver._wait_fresh_scan(timeout=2.0)
        _log(self.driver, f"Reset 2 cm map post-calibration; keeping dock start_pose={self.start_pose}")

    def _undock_if_on_dock(self):
        if not driver_on_ext_power(self.driver):
            return
        if getattr(self.driver, "valid_rays", 0) >= 50:
            self.driver.dock_calib_ranges = list(self.driver.last_ranges)
        run_srv_undock(self.driver, _log)

    def _maybe_prepare_start(self, auto_calibrate: bool):
        _log(self.driver, f"Preparing start (auto_calibrate={auto_calibrate})")
        self._wait_initial_sensors(timeout_s=4.0)
        self._undock_if_on_dock()
        self.start_pose = self._current_pose()
        _log(self.driver, f"Start pose anchored at {self.start_pose}")
        if auto_calibrate and not self._stop_ev.is_set():
            from driver.auto_calibrator import AutoCalibrator
            cal = AutoCalibrator()
            self.driver._auto_calibrator = cal
            self._set_status("calibrating", "Running autonomous calibration")
            _log(self.driver, "Starting autonomous calibration")
            cal_res = cal.run_sync(self.driver, clear_stop=False)
            _log(self.driver, f"Autonomous calibration result: success={cal_res.get('success')} msg={cal_res.get('message', '')}")
            self._reset_map_after_cal()

    def _record_interrupted_goal(self, gx: float, gy: float, moved_m: float):
        if self._link_lost():
            _log(self.driver, f"Frontier ({gx}, {gy}) interrupted by disconnect; deferring to reconnect")
            return
        with self._lock:
            tries = update_goal_attempt(self._goal_attempts, self.failed_goals, gx, gy, moved_m)
        _log(self.driver, f"Frontier ({gx}, {gy}) interrupted (moved={moved_m:.2f}m, tries={tries})")

    def _explore_step(self, empty_streak: int) -> int:
        grid = self._export_grid()
        if grid is None:
            time.sleep(0.5)
            return empty_streak
        raw, vis, res, ox, oy = grid
        with self._lock: failed = list(self.failed_goals)
        fronts = detect_frontiers(raw, vis, res, ox, oy, self._current_pose()[:2], failed_goals=failed)
        if not fronts:
            time.sleep(1.0)
            return empty_streak + 1
        goal = fronts[0]
        gx, gy = float(goal["x"]), float(goal["y"])
        _log(self.driver, f"Navigating to frontier ({gx}, {gy}) dist={goal['dist_m']}m cells={goal['cells']}")
        start_xy = self._current_pose()[:2]
        path = plan_frontier_path(raw, res, ox, oy, start_xy, (gx, gy))
        if not path: return handle_unreachable_frontier(self, gx, gy, _log)
        if not self._drive_waypoints(path):
            cx, cy = self._current_pose()[:2]
            self._record_interrupted_goal(gx, gy, math.hypot(cx - start_xy[0], cy - start_xy[1]))
            return 0
        self.frontiers_visited += 1
        rotate_near_wall_goal(self.driver, goal, self._current_pose)
        return 0

    def _explore_tick(self, t0: float, empty_streak: int) -> tuple:
        reason = self._should_abort_safety(t0)
        return (reason, empty_streak) if reason else ("", self._explore_step(empty_streak))

    def _explore_loop(self, t0: float, auto_save: bool):
        empty_streak, reason = 0, ""
        while (not reason) and empty_streak < 5:
            reason, empty_streak = self._explore_tick(t0, empty_streak)
        self._return_and_save(auto_save, reason or "complete")

    def _run(self, auto_save: bool, auto_calibrate: bool):
        t0 = time.monotonic()
        try:
            self._maybe_prepare_start(auto_calibrate)
            self._set_status("exploring", "Exploring unknown frontiers")
            _log(self.driver, "Exploring unknown frontiers")
            self._explore_loop(t0, auto_save)
        except Exception as exc:
            _log(self.driver, f"Exploration error: {exc}")
            self._set_status("error", f"Exploration failed: {exc}")
