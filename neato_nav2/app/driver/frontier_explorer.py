# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Autonomous frontier exploration for single-pass zero-prior-map 2 cm room discovery."""

from contextlib import nullcontext
import math
import threading
import time
from types import SimpleNamespace

import numpy as np

from driver.frontier_grid import detect_frontiers, plan_frontier_path  # noqa: F401


def _log(driver, msg: str):
    if hasattr(driver, "get_logger"):
        try:
            driver.get_logger().info(f"[FRONTIER_EXPLORE] {msg}")
        except Exception:
            pass


def _arc_min_range(ranges: list, lo_deg: int, hi_deg: int) -> float:
    if not ranges or len(ranges) < 360:
        return 0.0
    vals = [float(ranges[d % 360]) for d in range(lo_deg, hi_deg + 1) if math.isfinite(float(ranges[d % 360])) and float(ranges[d % 360]) > 0.14]
    return min(vals) if vals else 0.0


def _send_explore_teardown_cmds(drv):
    try:
        if hasattr(drv, "_send_line"):
            drv._send_line("#STOP")
        if hasattr(drv, "_handshake_cmd"):
            drv._handshake_cmd("SetLDSRotation Off", wait_s=1.5)
            drv._handshake_cmd("#AUTO OFF", wait_s=1.5, expect="#ACK AUTO_OFF")
            drv._handshake_cmd("TestMode Off", wait_s=1.5)
    except Exception as exc:
        _log(drv, f"Post-save disengage command warning: {exc}")


class FrontierExplorer:
    """Autonomous single-pass frontier explorer driving NeatoDriver motion primitives."""

    def __init__(self, driver, max_duration_s: float = 2400.0, min_battery_pct: float = 22.0):
        self.driver = driver
        self.max_duration_s = float(max_duration_s)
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

    def _signal_stop_driver(self):
        for attr in ("rx_stop_ev", "goal_cancel_ev"):
            ev = getattr(self.driver, attr, None)
            if ev is not None:
                ev.set()
        cal = getattr(self.driver, "_auto_calibrator", None)
        if cal is not None and hasattr(cal, "stop"):
            cal.stop()

    def stop(self, timeout_s: float = 5.0):
        self._stop_ev.set()
        self._signal_stop_driver()
        if getattr(self.driver, "sock", None) is not None and hasattr(self.driver, "_send_line"):
            try:
                self.driver._send_line("#STOP_WHEELS")
            except Exception:
                pass
        with self._lock:
            th = self._thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=timeout_s)

    def _current_pose(self) -> tuple:
        p = getattr(self.driver, "amcl_pose", None) or [0.0, 0.0, 0.0]
        return float(p[0]), float(p[1]), float(p[2])

    def _export_grid(self):
        builder = getattr(self.driver, "_remap_2cm", None)
        if builder is not None and hasattr(builder, "export_live_grid"):
            live = builder.export_live_grid()
            if live is not None:
                return live
        exported = self.driver._extract_active_slam_raw()[0] if hasattr(self.driver, "_extract_active_slam_raw") else None
        if exported is None:
            return None
        raw, _w, _h, res, ox, oy = exported
        return raw, np.zeros_like(raw, dtype=bool), res, ox, oy

    def _safe_backoff(self):
        rear_min = _arc_min_range(getattr(self.driver, "last_ranges", []), 155, 205)
        if rear_min >= 0.28:
            self.driver.execute_move_primitive(-0.08, 0.08, stop_on_obstacle=False)

    def _reconnect_allowed(self) -> bool:
        if self._stop_ev.is_set() or getattr(self.driver, "wheel_drops", False):
            return False
        return self._reconnect_count < 6 and hasattr(self.driver, "_reconnect_manual_mapping_once")

    def _mark_tracker_wide(self):
        tr = getattr(self.driver, "_realtime_tracker", None)
        if tr is not None:
            tr.mark_wide_search()

    def _driver_ready_after_reconnect(self) -> bool:
        return not self._stop_ev.is_set() and not getattr(self.driver, "wheel_drops", False) and bool(getattr(self.driver, "engaged", False) and getattr(self.driver, "sock", None) is not None)

    def _try_hot_reconnect(self) -> bool:
        if not self._reconnect_allowed():
            return False
        for attempt in range(1, 4):
            if self._stop_ev.is_set() or getattr(self.driver, "wheel_drops", False) or (attempt > 1 and self._stop_ev.wait(2.0)):
                return False
            _log(self.driver, f"Hot reconnect attempt {attempt}/3 (total={self._reconnect_count + 1}/6)")
            if self.driver._reconnect_manual_mapping_once():
                self._reconnect_count += 1
                self._mark_tracker_wide()
                self._wait_initial_sensors(timeout_s=4.0)
                return self._driver_ready_after_reconnect()
        return False

    def _step_leg_toward(self, wx: float, wy: float) -> str:
        rx, ry, _ = self._current_pose()
        dist = math.hypot(wx - rx, wy - ry)
        if dist < 0.10:
            return "done"
        if not (self.driver.execute_rotate_primitive(math.atan2(wy - ry, wx - rx), wait_scan=True) or {}).get("success", False):
            return "fail"
        mv = self.driver.execute_move_primitive(min(dist, 1.0), 0.14, stop_on_obstacle=True)
        if not (mv or {}).get("success", False) or (mv or {}).get("status", "done") != "done":
            self._safe_backoff()
            return "fail"
        return "step"

    def _drive_leg_to(self, wx: float, wy: float) -> bool:
        for _ in range(12):
            if self._stop_ev.is_set() or not getattr(self.driver, "engaged", True):
                return False
            res = self._step_leg_toward(wx, wy)
            if res != "step":
                return res == "done"
        return False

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
        if (time.monotonic() - t0) >= self.max_duration_s:
            return "timeout"
        if getattr(self.driver, "wheel_drops", False) or getattr(self.driver, "last_error", ""):
            return "fault"
        return "low_battery" if self._low_battery_abort() else ""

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
        else:
            drv.dock_wall_target, drv.dock_wall_yaw_ref, drv.dock_rear_angle_deg = 0.0, 0.0, 180.0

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
            and not bool(getattr(self.driver, "wheel_drops", False))
        )

    def _disengage_after_explore(self):
        drv = self.driver
        drv.engaged = drv.auto_mode = drv.vacuum_on = drv.brush_on = False
        if getattr(drv, "sock", None) is not None:
            with (getattr(drv, "ctrl_lock", None) or nullcontext()):
                if getattr(drv, "sock", None) is not None:
                    _send_explore_teardown_cmds(drv)
                    if hasattr(drv, "rx_stop_ev"):
                        drv.rx_stop_ev.set()
                    if hasattr(drv, "_handle_disconnect"):
                        drv._handle_disconnect()
        if hasattr(drv, "ha_switch"):
            try:
                drv.ha_switch(False)
            except Exception:
                pass

    def _at_start_dock_area(self) -> bool:
        rx, ry, _rth = self._current_pose()
        return math.hypot(rx - self.start_pose[0], ry - self.start_pose[1]) <= 0.45

    def _ensure_return_link(self) -> bool:
        if self._stop_ev.is_set() or getattr(self.driver, "wheel_drops", False):
            return False
        if getattr(self.driver, "engaged", False) and getattr(self.driver, "sock", None) is not None:
            return True
        return self._try_hot_reconnect()

    def _run_return_attempt(self, attempt: int, max_attempts: int) -> tuple:
        """Return (status, progressed) for one replanned return-to-dock leg."""
        grid = self._export_grid()
        if grid is None:
            return "abort", False
        raw, _vis, res, ox, oy = grid
        cur_xy = self._current_pose()[:2]
        d_before = math.hypot(cur_xy[0] - self.start_pose[0], cur_xy[1] - self.start_pose[1])
        path = plan_frontier_path(raw, res, ox, oy, cur_xy, self.start_pose[:2])
        if not path:
            self._safe_backoff()
            return "retry_wait", False
        if self._drive_waypoints(path) or self._at_start_dock_area():
            return "reached", True
        if not getattr(self.driver, "engaged", False) or getattr(self.driver, "sock", None) is None:
            return "disconnect", False
        nx_xy = self._current_pose()[:2]
        d_after = math.hypot(nx_xy[0] - self.start_pose[0], nx_xy[1] - self.start_pose[1])
        _log(self.driver, f"Return attempt {attempt}/{max_attempts} interrupted (dist {d_before:.2f}m -> {d_after:.2f}m); replanning")
        return "retry", (d_before - d_after) >= 0.20

    def _next_return_stalls(self, status: str, progressed: bool, stalls: int) -> int:
        if status == "disconnect":
            return stalls
        return 0 if progressed else stalls + 1

    def _return_step_stop(self, status: str, stalls: int) -> bool:
        return stalls >= 2 or (status == "retry_wait" and self._stop_ev.wait(0.5))

    def _navigate_to_start_dock(self, reason: str, max_attempts: int = 6) -> bool:
        if reason not in ("complete", "low_battery", "timeout"):
            return False
        stalls = 0
        for attempt in range(1, max_attempts + 1):
            if self._at_start_dock_area():
                return True
            if not (self._ensure_return_link() and self._can_return_drive(reason)):
                return False
            status, progressed = self._run_return_attempt(attempt, max_attempts)
            if status in ("reached", "abort"):
                return status == "reached"
            stalls = self._next_return_stalls(status, progressed, stalls)
            if self._return_step_stop(status, stalls):
                return False
        return self._at_start_dock_area()

    def _drive_return_and_dock(self, reason: str):
        self._set_status("returning", f"Returning to dock ({reason})")
        _log(self.driver, f"Returning to start pose {self.start_pose} ({reason})")
        if not self._navigate_to_start_dock(reason):
            _log(self.driver, "Return path failed; skipping blind dock servo")
            return
        if not self._at_start_dock_area() or not self._can_return_drive(reason):
            _log(self.driver, "Not near start dock pose; skipping blind dock servo")
            return
        if hasattr(self.driver, "execute_rotate_primitive"):
            rot = self.driver.execute_rotate_primitive(self.start_pose[2], wait_scan=True)
            if not (rot or {}).get("success", False):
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

    def _wait_initial_sensors(self, timeout_s: float = 4.0):
        deadline = time.monotonic() + float(timeout_s)
        track_telem = hasattr(self.driver, "_last_telem_ts")
        while time.monotonic() < deadline and not self._stop_ev.is_set():
            has_telem = (not track_telem) or (float(getattr(self.driver, "_last_telem_ts", 0.0)) > 0.0)
            has_scan = int(getattr(self.driver, "valid_rays", 0)) >= 50
            if has_telem and has_scan:
                return
            if not has_scan and hasattr(self.driver, "_wait_fresh_scan"):
                self.driver._wait_fresh_scan(timeout=min(2.5, max(0.2, deadline - time.monotonic())))
            else:
                time.sleep(0.1)

    def _reset_map_after_cal(self):
        if self._stop_ev.is_set():
            return
        ch_lock = getattr(self.driver, "_chamfer_lock", None)
        if ch_lock is not None:
            with ch_lock:
                self.driver._chamfer_scan = None
        builder = getattr(self.driver, "_remap_2cm", None)
        if builder is not None and hasattr(builder, "reset"):
            builder.reset()
        tr = getattr(self.driver, "_realtime_tracker", None)
        if tr is not None and hasattr(tr, "reset"):
            tr.reset()
        if hasattr(self.driver, "_wait_fresh_scan"):
            self.driver._wait_fresh_scan(timeout=2.0)
        _log(self.driver, f"Reset 2 cm map post-calibration; keeping dock start_pose={self.start_pose}")

    def _undock_if_on_dock(self):
        if not (getattr(self.driver, "ext_pwr", 0) == 1 or float(getattr(self.driver, "vext_v", 0.0)) >= 10.0):
            return
        if getattr(self.driver, "valid_rays", 0) >= 50:
            self.driver.dock_calib_ranges = list(self.driver.last_ranges)
        if hasattr(self.driver, "srv_undock"):
            _log(self.driver, "Undocking from charging dock")
            res = self.driver.srv_undock(None, SimpleNamespace(success=False, message=""))
            if res is not None and not getattr(res, "success", True):
                raise RuntimeError(getattr(res, "message", "Undock failed"))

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
        if not getattr(self.driver, "engaged", False) or getattr(self.driver, "sock", None) is None:
            _log(self.driver, f"Frontier ({gx}, {gy}) interrupted by disconnect; deferring to reconnect")
            return
        with self._lock:
            hit = next((e for e in self._goal_attempts if math.hypot(gx - e[0], gy - e[1]) < 0.35), None)
            if hit is None:
                hit = [gx, gy, 0]
                self._goal_attempts.append(hit)
            hit[2] += 1
            tries = hit[2]
            if moved_m < 0.25 or tries >= 2:
                self.failed_goals.append((gx, gy))
        _log(self.driver, f"Frontier ({gx}, {gy}) interrupted (moved={moved_m:.2f}m, tries={tries})")

    def _explore_step(self, empty_streak: int) -> int:
        grid = self._export_grid()
        if grid is None:
            time.sleep(0.5)
            return empty_streak
        raw, vis, res, ox, oy = grid
        with self._lock:
            failed = list(self.failed_goals)
        fronts = detect_frontiers(raw, vis, res, ox, oy, self._current_pose()[:2], failed_goals=failed)
        if not fronts:
            time.sleep(1.0)
            return empty_streak + 1
        goal = fronts[0]
        gx, gy = float(goal["x"]), float(goal["y"])
        _log(self.driver, f"Navigating to frontier ({gx}, {gy}) dist={goal['dist_m']}m cells={goal['cells']}")
        start_xy = self._current_pose()[:2]
        path = plan_frontier_path(raw, res, ox, oy, start_xy, (gx, gy))
        if not path:
            with self._lock:
                self.failed_goals.append((gx, gy))
            _log(self.driver, f"Frontier ({gx}, {gy}) unreachable")
            return 0
        if not self._drive_waypoints(path):
            cx, cy = self._current_pose()[:2]
            self._record_interrupted_goal(gx, gy, math.hypot(cx - start_xy[0], cy - start_xy[1]))
            return 0
        self.frontiers_visited += 1
        if goal.get("near_wall") and hasattr(self.driver, "execute_rotate_primitive"):
            self.driver.execute_rotate_primitive(self._current_pose()[2] + math.pi * 0.5, wait_scan=True)
        return 0

    def _run(self, auto_save: bool, auto_calibrate: bool):
        t0 = time.monotonic()
        try:
            self._maybe_prepare_start(auto_calibrate)
            self._set_status("exploring", "Exploring unknown frontiers")
            _log(self.driver, "Exploring unknown frontiers")
            empty_streak = 0
            while empty_streak < 5:
                reason = self._should_abort_safety(t0)
                if reason:
                    self._return_and_save(auto_save, reason)
                    return
                empty_streak = self._explore_step(empty_streak)
            self._return_and_save(auto_save, "complete")
        except Exception as exc:
            _log(self.driver, f"Exploration error: {exc}")
            self._set_status("error", f"Exploration failed: {exc}")
