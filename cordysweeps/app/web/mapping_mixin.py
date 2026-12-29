# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""SLAM mapping and quiet brushless parallel-remap lifecycle mixin for Nav2Manager."""

import os
import subprocess
import time
import urllib.request

from web.config import DRIVER_URL, load_map_meta
from web.nav2_manager_helpers import _reap_stale_proc_locked, apply_idle_if_stopped, count_enabled_keepouts
from web.paths import active_paths, app_script_path


_NO_PROC_MATCH = object()


def _proc_is_stopped(mgr) -> bool:
    plock = getattr(mgr, "_proc_lock", None)
    if plock is None:
        return getattr(mgr, "proc", None) is None
    with plock:
        return getattr(mgr, "proc", None) is None


def clear_bridge_dirty_if_stopped(mgr) -> None:
    plock = getattr(mgr, "_proc_lock", None)
    if plock is None:
        if getattr(mgr, "proc", None) is None:
            mgr._bridge_switch_dirty = False
        return
    with plock:
        if getattr(mgr, "proc", None) is None:
            mgr._bridge_switch_dirty = False


def _stop_target_or_stack(mgr, target_proc) -> None:
    if target_proc is not None:
        if callable(getattr(mgr, "stop_proc_if_same", None)):
            mgr.stop_proc_if_same(target_proc)
        else:
            mgr.stop_stack()
        return
    if getattr(mgr, "_proc_lock", None) is None:
        mgr.stop_stack()


def _disengage_dirty_flag(mgr) -> bool:
    return bool(getattr(mgr, "_bridge_switch_dirty", False)) or getattr(mgr, "stack_mode", "standby") not in ("standby", "error")


def _capture_disengage_locked(mgr) -> tuple:
    slock = getattr(mgr, "_state_lock", None)
    if slock is None:
        return getattr(mgr, "proc", None), int(getattr(mgr, "_spawn_gen", 0) or 0), _disengage_dirty_flag(mgr)
    with slock:
        return getattr(mgr, "proc", None), int(getattr(mgr, "_spawn_gen", 0) or 0), _disengage_dirty_flag(mgr)


def _capture_disengage_target(mgr) -> tuple:
    plock = getattr(mgr, "_proc_lock", None)
    if plock is None:
        return _capture_disengage_locked(mgr)
    with plock:
        return _capture_disengage_locked(mgr)


def stop_proc_with_switch_lock(mgr, fn):
    bslock = getattr(mgr, "_bridge_switch_lock", None)
    if bslock is None:
        return fn()
    with bslock:
        return fn()


def _disengage_gen_ok(mgr, expected_gen) -> bool:
    return expected_gen is None or int(getattr(mgr, "_spawn_gen", 0) or 0) == expected_gen


def _finish_disengage_under_lock(mgr, need_switch_off: bool, turn_off_fn, expected_gen=None) -> bool:
    if not _proc_is_stopped(mgr) or not _disengage_gen_ok(mgr, expected_gen):
        return False
    if need_switch_off and not bool(turn_off_fn(mgr.logger, mgr)):
        return False
    clear_bridge_dirty_if_stopped(mgr)
    return True


def finish_disengage_switch(mgr, need_switch_off: bool, turn_off_fn, expected_gen=None, lock_held: bool = False) -> bool:
    bslock = getattr(mgr, "_bridge_switch_lock", None)
    if bslock is None:
        return _finish_disengage_under_lock(mgr, need_switch_off, turn_off_fn, expected_gen=expected_gen)
    with bslock:
        return _finish_disengage_under_lock(mgr, need_switch_off, turn_off_fn, expected_gen=expected_gen)


def _bump_spawn_gen(mgr) -> None:
    mgr._spawn_gen = int(getattr(mgr, "_spawn_gen", 0) or 0) + 1


def _resolve_expected_proc(mgr, launched: list):
    if launched:
        return launched[-1]
    return _NO_PROC_MATCH if getattr(mgr, "_proc_lock", None) is not None else None


def _bump_nav_starting(mgr, delta: int) -> None:
    cur = getattr(mgr, "_nav_starting_cnt", 0)
    base = cur if (isinstance(cur, int) and not isinstance(cur, bool)) else 0
    mgr._nav_starting_cnt = max(0, base + delta)


class MappingManagerMixin:
    """Supervises slam_toolbox standalone mapping and parallel quiet remap stacks."""

    def _current_proc(self):
        plock = getattr(self, "_proc_lock", None)
        if plock is None:
            return getattr(self, "proc", None)
        with plock:
            return getattr(self, "proc", None)

    def _adjust_nav_starting(self, delta: int) -> None:
        from web.routes_control import _BRIDGE_OP_LOCK
        with _BRIDGE_OP_LOCK:
            _bump_nav_starting(self, delta)

    def _stop_proc_if_same_locked(self, expected_proc) -> bool:
        with self._proc_lock:
            if expected_proc is None or self.proc is not expected_proc:
                return False
            proc, self.proc = self.proc, None
        self._reset_http_conn()
        self.logger.info("Stopping ROS 2 + Nav2 stack (entering standby)...")
        self._terminate_proc_group(proc)
        apply_idle_if_stopped(self, count_enabled_keepouts(self.zones_mgr))
        return True

    def stop_proc_if_same(self, expected_proc) -> bool:
        return stop_proc_with_switch_lock(self, lambda: self._stop_proc_if_same_locked(expected_proc))

    def _stop_proc_if_current(self, expected_proc) -> None:
        if expected_proc is None:
            self.stop_stack()
            return
        self.stop_proc_if_same(expected_proc)

    def _fail_ensure_started_proc(self, timeout_s: float, reason: str, keep_stack_on_fail: bool, expected_proc) -> dict:
        from web.nav2_manager_helpers import nav2_startup_error_msg
        if reason == "exited" or (not keep_stack_on_fail and reason == "timeout"):
            self._stop_proc_if_current(expected_proc)
        return {"success": False, "message": nav2_startup_error_msg(timeout_s, reason)}

    def _run_ensure_started(self, timeout_s: float = 45.0, allow_remap: bool = False, keep_stack_on_fail: bool = False, _lock_held: bool = False) -> dict:
        from web.nav2_manager_helpers import prepare_or_hot_nav
        from web.routes_map_helpers import finish_nav_ensure_started
        self._adjust_nav_starting(1)
        try:
            launched = []
            ok_res, err = prepare_or_hot_nav(self, timeout_s, allow_remap=allow_remap, _lock_held=_lock_held, launched_out=launched)
            if ok_res is not None:
                return ok_res
            if err is not None:
                return err
            expected_proc = _resolve_expected_proc(self, launched)
            ready, reason = self._wait_driver_ready(timeout_s)
            if not ready:
                return self._fail_ensure_started_proc(timeout_s, reason, keep_stack_on_fail, expected_proc)
            return finish_nav_ensure_started(self, keep_stack_on_fail, expected_proc=expected_proc)
        finally:
            self._adjust_nav_starting(-1)

    def _spawn_stack_if_idle(self, launch_script: str, stack_mode: str):
        bslock = getattr(self, "_bridge_switch_lock", None)
        if bslock is None:
            return self._spawn_stack_locked(launch_script, stack_mode)
        with bslock:
            return self._spawn_stack_locked(launch_script, stack_mode)

    def _spawn_stack_locked(self, launch_script: str, stack_mode: str):
        from web.nav2_manager_helpers import build_launch_env
        with self._proc_lock:
            _reap_stale_proc_locked(self)
            if self.proc is not None:
                return None
            proc = subprocess.Popen(["ros2", "launch", app_script_path(launch_script)], start_new_session=True, env=build_launch_env())
            self.proc = proc
            _bump_spawn_gen(self)
            with self._state_lock:
                self.last_activity_ts = time.monotonic()
                self.stack_mode = stack_mode
                self._bridge_switch_dirty = True
                if stack_mode != "mapping":
                    self.keepout_sync_ok, self.keepout_sync_msg, self._keepout_sync_local_err = False, "Pending startup sync", False
                self._state_cache_val = None
                self._state_cache_ts = 0.0
        return proc

    def _idle_if_stopped(self) -> None:
        zm = getattr(self, "zones_mgr", None)
        apply_idle_if_stopped(self, count_enabled_keepouts(zm) if zm is not None else 0)

    def _handle_mapping_not_ready(self, reason: str, timeout_s: float) -> dict:
        if reason == "timeout":
            self.stop_stack()
            return {"success": False, "message": f"slam_toolbox timed out becoming active ({timeout_s:.0f}s)"}
        self._idle_if_stopped()
        return {"success": False, "message": "Mapping stack exited during startup"}

    def _mapping_start_blocked(self):
        from web.standby_helpers import _is_ros2_cmd_vel_backend
        if _is_ros2_cmd_vel_backend():
            return {"success": False, "message": "Mapping is not supported on ros2_cmd_vel backend", "_status": 409}
        if self.is_running():
            self.stop_stack()
        return None

    def start_mapping(self, mode: str = "stock_clean", dry_run: bool = False, timeout_s: float = 35.0, auto_save: bool = True, auto_calibrate: bool = False) -> dict:
        if (blocked := self._mapping_start_blocked()) is not None:
            return blocked
        self.logger.info(f"Launching slam_toolbox mapping stack (mode={mode}, dry_run={dry_run}, auto_cal={auto_calibrate})...")
        if not self._spawn_stack_if_idle("mapping_launch.py", "mapping"):
            return {"success": False, "message": "Another stack is already running"}
        ready, reason = self._wait_driver_ready(timeout_s)
        if not ready:
            return self._handle_mapping_not_ready(reason, timeout_s)
        payload = {"mode": str(mode), "dry_run": bool(dry_run), "auto_save": bool(auto_save), "auto_calibrate": bool(auto_calibrate)}
        res = self.call_driver("POST", "/internal/mapping/start", payload, timeout=25.0)
        if not res.get("success"):
            self.stop_stack()
            return res
        self.nav_state = "mapping"
        self._set_mapping_keepout_status()
        self.last_activity_ts = time.monotonic()
        return self._with_keepout_sync_fields({**res, "stack_mode": self.stack_mode})

    def _set_mapping_keepout_status(self) -> None:
        from web.routes_map_helpers import set_keepout_sync_state
        if getattr(getattr(self, "zones_mgr", None), "_corrupt_on_disk", False) is True:
            set_keepout_sync_state(self, False, "Keepout sync skipped (corrupt zones.json)", True)
        elif not getattr(self, "_keepout_sync_local_err", False):
            set_keepout_sync_state(self, True, "Mapping Active", False)

    def _handle_remap_not_ready(self, reason: str, timeout_s: float, expected_proc=None) -> dict:
        if reason == "timeout":
            self._stop_proc_if_current(expected_proc)
            return {"success": False, "message": f"Quiet remap stack timed out becoming active ({timeout_s:.0f}s)"}
        self._idle_if_stopped()
        return {"success": False, "message": "Quiet remap stack exited during startup"}

    def _finish_remap_start(self, expected_proc=None) -> dict:
        from web.routes_map_helpers import eval_live_keepout_sync
        err = eval_live_keepout_sync(self, self.sync_keepout_mask(), "Quiet remap stack", keep_stack_on_fail=False, expected_proc=expected_proc)
        if err is not None:
            self.logger.warning(f"Quiet remap keepout sync failed: {err.get('message')}")
            return err
        with self._state_lock:
            self.last_activity_ts = time.monotonic()
            self.nav_state = "idle"
        return {"success": True, "mode": "quiet_remap", "stack_mode": self.stack_mode, "message": "Quiet remap stack active (Nav2 + slam_toolbox)"}

    def _compile_remap_keepout(self):
        from web.routes_map_helpers import compile_keepout_before_launch
        return compile_keepout_before_launch(self)

    def _remap_start_blocked(self):
        from web.standby_helpers import _is_ros2_cmd_vel_backend
        if _is_ros2_cmd_vel_backend():
            return {"success": False, "message": "Mapping is not supported on ros2_cmd_vel backend", "_status": 409}
        ko_err = self._compile_remap_keepout()
        if ko_err is not None:
            return ko_err
        if self.is_running():
            self.stop_stack()
        return None

    def start_quiet_remap(self, timeout_s: float = 50.0) -> dict:
        """Launch Nav2 + isolated parallel slam_toolbox for quiet brushless 2 cm auto-remapping."""
        if (blocked := MappingManagerMixin._remap_start_blocked(self)) is not None:
            return blocked
        self.logger.info("Launching quiet remap stack (Nav2 + parallel slam_toolbox)...")
        expected_proc = self._spawn_stack_if_idle("remap_launch.py", "remap")
        if not expected_proc:
            return {"success": False, "message": "Another stack is already running"}
        ready, reason = self._wait_driver_ready(timeout_s)
        if not ready:
            return self._handle_remap_not_ready(reason, timeout_s, expected_proc=expected_proc)
        return self._finish_remap_start(expected_proc=expected_proc)

    def _refresh_after_map_save_unlocked(self):
        from web.routes_map_helpers import safe_recompute_rooms
        ap = active_paths()
        self.meta = load_map_meta()
        self.last_preview = {"waypoints": [], "segments": [], "stats": {}}
        safe_recompute_rooms(self, ap["map_pgm"])
        compiled = self.zones_mgr.compile_keepout_mask(self.meta, pgm_path=ap["keepout_pgm"], yaml_path=ap["keepout_yaml"])
        self._apply_standby_keepout_status(compiled)
        from web.routes_zones import bump_zones_version
        bump_zones_version(self)
        if getattr(self, "mqtt_bridge", None):
            self.mqtt_bridge.publish_discovery()

    def _refresh_after_map_save(self):
        lock = getattr(self, "sync_lock", None)
        if lock is None:
            self._refresh_after_map_save_unlocked()
            return
        with lock:
            self._refresh_after_map_save_unlocked()

    def checkpoint_mapping(self, tag: str = "") -> dict:
        if not self.is_running() or self.stack_mode not in ("mapping", "remap"):
            return {"success": False, "message": "Mapping is not running"}
        return self.call_driver("POST", "/internal/mapping/checkpoint", {"tag": str(tag or "")}, timeout=30.0)

    def _stop_mapping_rpc_quiet(self):
        try:
            self._http_json("POST", "/internal/mapping/stop", timeout=15.0)
        except Exception:
            pass

    def _record_post_save_refresh_error(self, label: str, exc: Exception) -> None:
        from web.routes_map_helpers import set_keepout_sync_state
        set_keepout_sync_state(self, False, f"Post-save keepout refresh failed: {exc}", True)
        self.logger.warning(f"{label}: {exc}")

    def _finalize_saved_mapping(self):
        try:
            self._refresh_after_map_save()
        except Exception as exc:
            self._record_post_save_refresh_error("Post-save room/keepout refresh warning", exc)
        finally:
            self._stop_mapping_rpc_quiet()
            self.stop_stack()

    def _in_mapping_or_remap(self) -> bool:
        return self.is_running() and self.stack_mode in ("mapping", "remap")

    def _with_keepout_sync_fields(self, res: dict) -> dict:
        if not isinstance(res, dict) or getattr(self, "keepout_sync_ok", True):
            return res
        return {**res, "keepout_sync_ok": False, "keepout_sync_msg": getattr(self, "keepout_sync_msg", ""), "nav2_reload_ok": False}

    def save_mapping(self) -> dict:
        if not self._in_mapping_or_remap():
            return {"success": False, "message": "Mapping is not running"}
        res = self.call_driver("POST", "/internal/mapping/save", {}, timeout=120.0)
        if res.get("success"):
            self._finalize_saved_mapping()
            return self._with_keepout_sync_fields(res)
        return res

    @staticmethod
    def _explore_terminal_saved(ex: dict) -> bool:
        st_ex = ex.get("state")
        if st_ex in ("completed", "low_battery", "timeout"):
            return True
        return st_ex == "disconnected" and int(ex.get("frontiers_visited", 0)) >= 1

    def _explore_saved_flag(self) -> bool:
        if self.stack_mode != "mapping":
            return False
        try:
            ex = self.call_driver("GET", "/internal/mapping/explore_status", None, 3.0) or {}
            return self._explore_terminal_saved(ex)
        except Exception:
            return False

    def _stop_active_mapping_rpc(self) -> bool:
        saved_explore = self._explore_saved_flag()
        try:
            self._http_json("POST", "/internal/mapping/stop", timeout=25.0)
        except Exception as exc:
            self.logger.warning(f"Mapping stop RPC returned: {exc}")
        return saved_explore

    def _safe_refresh_after_save(self):
        try:
            self._refresh_after_map_save()
        except Exception as exc:
            self._record_post_save_refresh_error("Post-stop map refresh warning", exc)

    def stop_mapping(self) -> dict:
        saved_explore = self._stop_active_mapping_rpc() if self._in_mapping_or_remap() else False
        res = self.stop_stack()
        if saved_explore and os.path.exists(active_paths()["map_pgm"]):
            self._safe_refresh_after_save()
        return self._with_keepout_sync_fields(res)

    def get_live_map_png(self):
        if not self.is_running() or self.stack_mode not in ("mapping", "remap"):
            return None
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{DRIVER_URL}/internal/live_map.png", method="GET"), timeout=2.5) as r:
                return r.read()
        except Exception:
            return None
