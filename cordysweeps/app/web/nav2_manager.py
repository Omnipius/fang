# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""On-demand ROS 2 Jazzy + Nav2 stack supervisor with dock reconnect recovery."""

from datetime import datetime, timezone
import http.client, json, logging, math, os, signal, subprocess, threading, time, urllib.parse, urllib.request

from diagnostics import DiagnosticsStore
from map_cleaner import clean_map_file
from map_layers import ensure_map_layers, rebuild_layers_from_clean
import numpy as np; from PIL import Image
from web.paths import active_paths, app_script_path
from web.config import (
    ADDON_VERSION, DRIVER_URL, _default_status, _ha_button_for,
    _ha_press_button, _turn_bridge_switch_off, default_suction_preset, load_map_meta,
)
from web.mapping_mixin import MappingManagerMixin, _bump_spawn_gen, _capture_disengage_target, _stop_target_or_stack, finish_disengage_switch, stop_proc_with_switch_lock
from web.nav2_manager_helpers import (
    _reap_stale_proc_locked, apply_idle_if_stopped, apply_idle_mode, build_nav_goal_payload, cached_state_fresh, capture_fault_pose, checkpoint_before_fault,
    clean_outputs_exist, close_quiet, count_enabled_keepouts, current_state_snapshot,
    do_http_once, dock_msg_indicates_disconnect, empty_diag_snapshot, encode_json_req, is_dock_retry_stop,
    load_persisted_pose, mark_nav_idle, maybe_persist_pose, nav2_startup_error_msg, prepare_or_hot_nav,
    preserve_or_update_amcl, reap_dead_proc, reap_stale_proc_for_launch, standby_state_snapshot, store_keepout_sync, terminate_proc_group,
)
from zones_manager import ZonesManager


def _wait_or_sleep(cancel_ev, seconds: float) -> bool:
    if cancel_ev is not None:
        return bool(cancel_ev.wait(timeout=seconds))
    time.sleep(seconds)
    return False


class Nav2Manager(MappingManagerMixin):
    """Supervises on-demand ROS 2 Jazzy + Nav2 stack so idle CPU/RAM stays near zero."""

    def __init__(self, meta: dict):
        self.meta = meta
        self.logger = logging.getLogger("neato_web_bridge")
        self._maybe_initial_map_clean()
        ap = active_paths()
        self.zones_mgr = ZonesManager(ap["zones_json"])
        self._maybe_initial_room_partition()
        self.diag = DiagnosticsStore(ap["diagnostics_dir"])
        self.error_state = self.diag.load_active_error()
        self.last_motion_summary = None
        self.proc = None
        self.stack_mode = "error" if self.error_state else "standby"
        self._proc_lock = threading.RLock()
        self.lock = self._proc_lock
        self._state_lock = threading.RLock()
        self.sync_lock = threading.Lock()
        self._bridge_switch_lock, self._spawn_gen = threading.Lock(), 0
        self._http_local = threading.local()
        _u = urllib.parse.urlparse(DRIVER_URL)
        self._drv_host = _u.hostname or "127.0.0.1"
        self._drv_port = int(_u.port or 8098)
        self.mqtt_bridge = None
        self.docking_active = False
        self.suction_preset = default_suction_preset()
        self.zones_version = 0
        self.latest_status = _default_status()
        self.latest_scan = []
        self.nav_state = "error" if self.error_state else "standby"
        self.last_amcl, self.has_known_pose = load_persisted_pose(ap["last_pose_json"], self.error_state)
        self.latest_status["amcl"] = list(self.last_amcl); self.last_preview = {"waypoints": [], "segments": [], "stats": {}}
        self.last_activity_ts, self._state_cache_ts, self._state_cache_val = time.monotonic(), 0.0, None
        compiled = self.zones_mgr.compile_keepout_mask(self.meta, pgm_path=ap["keepout_pgm"], yaml_path=ap["keepout_yaml"])
        self._apply_standby_keepout_status(compiled)

    def _apply_standby_keepout_status(self, compiled: dict) -> None:
        from web.routes_map_helpers import set_keepout_sync_state
        if not isinstance(compiled, dict):
            return
        if compiled.get("skipped_corrupt"):
            set_keepout_sync_state(self, False, "Keepout sync skipped (corrupt zones.json)", True)
            return
        set_keepout_sync_state(self, True, f"Standby ({compiled.get('enabled_keepouts', 0)} active)", False)

    def _rebuild_clean_layers(self, res_m: float):
        ap = active_paths()
        ox, oy = (self.meta.get("origin") or [0.0, 0.0])[:2]
        rebuild_layers_from_clean(np.array(Image.open(ap["map_pgm"]).convert("L"), np.uint8), np.array(Image.open(ap["map_display_pgm"]).convert("L"), np.uint8), ap["maps_dir"], res_m, float(ox), float(oy), bake_features_to_nav=False)

    def _needs_initial_map_clean(self) -> bool:
        ap = active_paths()
        return (os.path.exists(ap["map_pgm"]) or os.path.exists(ap["map_raw_pgm"])) and not (os.path.exists(ap["map_pgm"]) and os.path.exists(ap["map_display_pgm"]))

    def _default_status_fn(self):
        return _default_status()

    def _maybe_initial_map_clean(self):
        ap = active_paths()
        if not self._needs_initial_map_clean():
            ensure_map_layers(ap["maps_dir"])
            return
        try:
            res_m = float(self.meta.get("resolution", 0.05))
            cres = clean_map_file(ap["map_pgm"], ap["map_raw_pgm"], resolution=res_m, display_pgm=ap["map_display_pgm"])
            if cres.get("success") and clean_outputs_exist(ap["map_pgm"], ap["map_display_pgm"]):
                self._rebuild_clean_layers(res_m)
            ensure_map_layers(ap["maps_dir"]); self.meta = load_map_meta(); self.logger.info(f"[MAP_CLEAN] {cres}")
        except Exception as exc:
            self.logger.warning(f"[MAP_CLEAN] Startup clean skipped: {exc}")

    def _maybe_initial_room_partition(self):
        ap = active_paths()
        if not os.path.exists(ap["map_pgm"]) or not self.meta.get("has_real_map", True):
            return
        try:
            rooms = self.zones_mgr.recompute_rooms(self.meta, ap["map_pgm"])
            self.logger.info(f"[ROOMS_PARTITION] {len(rooms)} room(s): {[r['name'] for r in rooms]}")
        except Exception as exc:
            self.logger.warning(f"[ROOMS_PARTITION] Startup partition skipped: {exc}")

    def get_logger(self):
        return self.logger

    def is_running(self) -> bool:
        with self._proc_lock:
            dead = self.proc if (self.proc is not None and self.proc.poll() is not None) else None
            if dead is not None: self.proc = None
            running = self.proc is not None
        if dead is not None: reap_dead_proc(self, dead)
        return running

    def _reset_http_conn(self):
        conn = getattr(self._http_local, "conn", None)
        if conn is not None:
            close_quiet(conn)
        self._http_local.conn = None

    def _get_http_conn(self, timeout: float):
        conn = getattr(self._http_local, "conn", None)
        if conn is None:
            conn = http.client.HTTPConnection(self._drv_host, self._drv_port, timeout=timeout)
            self._http_local.conn = conn
        else:
            conn.timeout = timeout
        return conn

    def _http_json_attempt(self, method: str, path: str, data, headers: dict, timeout: float):
        try:
            return do_http_once(self._get_http_conn(timeout), method, path, data, headers), None
        except (http.client.HTTPException, OSError) as exc:
            self._reset_http_conn()
            return None, exc

    def _http_json(self, method: str, path: str, body: dict = None, timeout: float = 10.0) -> dict:
        data, headers = encode_json_req(body)
        max_tries = 2 if method == "GET" else 1
        attempt, res, last_exc = 0, None, RuntimeError("HTTP request failed")
        while last_exc is not None and attempt < max_tries:
            res, last_exc = self._http_json_attempt(method, path, data, headers, timeout)
            attempt += 1
        if last_exc is not None:
            raise last_exc
        return res

    def _probe_driver_ready_once(self) -> bool:
        try:
            return bool(self._http_json("GET", "/internal/ready", timeout=2.0).get("nav2_active"))
        except Exception:
            return False

    def _ready_poll_step(self):
        if not self.is_running():
            return False, "exited"
        if self._probe_driver_ready_once():
            return True, ""
        time.sleep(0.5)
        return None, ""

    def _wait_driver_ready(self, timeout_s: float) -> tuple:
        deadline = time.monotonic() + timeout_s
        ready, reason = None, ""
        while ready is None and time.monotonic() < deadline:
            ready, reason = self._ready_poll_step()
        return (bool(ready), reason) if ready is not None else (False, "timeout")

    def _nav_stack_warm_and_synced(self, allow_remap: bool = False) -> bool:
        with self._state_lock:
            return (self.stack_mode == "nav" or (allow_remap and self.stack_mode == "remap")) and bool(self.keepout_sync_ok)

    def _hot_nav_ready(self, timeout_s: float, allow_remap: bool = False) -> bool:
        if not self.is_running() or not self._nav_stack_warm_and_synced(allow_remap=allow_remap):
            return False
        ready, _ = self._wait_driver_ready(min(3.0, timeout_s))
        if not ready:
            return False
        mark_nav_idle(self, time.monotonic())
        return True

    def _spawn_nav_proc(self):
        from web.nav2_manager_helpers import build_launch_env
        self.logger.info("Waking on-demand ROS 2 + Nav2 stack...")
        self.proc = subprocess.Popen(["ros2", "launch", app_script_path("nav2_launch.py")], start_new_session=True, env=build_launch_env())
        _bump_spawn_gen(self)
        with self._state_lock:
            self.last_activity_ts, self.stack_mode, self._bridge_switch_dirty = time.monotonic(), "nav", True
            self.keepout_sync_ok, self.keepout_sync_msg, self._keepout_sync_local_err = False, "Pending startup sync", False
            self._state_cache_val, self._state_cache_ts = None, 0.0
        return self.proc

    def _launch_nav_stack_locked(self):
        bslock = getattr(self, "_bridge_switch_lock", None)
        if bslock is None:
            with self._proc_lock: _reap_stale_proc_locked(self); return self._spawn_nav_proc() if self.proc is None else self.proc
        with bslock, self._proc_lock:
            _reap_stale_proc_locked(self); return self._spawn_nav_proc() if self.proc is None else self.proc

    def ensure_started(self, timeout_s: float = 45.0, allow_remap: bool = False, keep_stack_on_fail: bool = False, _lock_held: bool = False) -> dict:
        return self._run_ensure_started(timeout_s=timeout_s, allow_remap=allow_remap, keep_stack_on_fail=keep_stack_on_fail, _lock_held=_lock_held)

    def _stop_on_timeout(self, reason: str):
        if reason in ("timeout", "exited"):
            self.stop_stack()

    @staticmethod
    def _terminate_proc_group(proc):
        terminate_proc_group(proc)

    def _stop_stack_locked(self) -> dict:
        with self._proc_lock:
            proc, self.proc = self.proc, None
        self._reset_http_conn()
        if proc is not None:
            self.logger.info("Stopping ROS 2 + Nav2 stack (entering standby)...")
            self._terminate_proc_group(proc)
        apply_idle_if_stopped(self, count_enabled_keepouts(self.zones_mgr))
        return {"success": True, "message": "Nav2 stack stopped (standby)"}

    def stop_stack(self) -> dict:
        return stop_proc_with_switch_lock(self, self._stop_stack_locked)

    def call_driver(self, method: str, path: str, body: dict = None, timeout: float = 15.0) -> dict:
        if not self.is_running():
            return {"success": False, "message": "Nav2 stack is in standby; connect bridge first"}
        self.last_activity_ts = time.monotonic()
        try:
            res = self._http_json(method, path, body=body, timeout=timeout)
            self._state_cache_ts = 0.0
            return res
        except Exception as exc:
            return {"success": False, "message": f"Driver error: {exc}"}

    def _handle_engage_fail(self, res: dict, keep_stack_on_fail: bool, expected_proc=None):
        if keep_stack_on_fail:
            self.logger.warning(f"[RECOVER_DISCONNECT] Engage attempt failed (keeping ROS2/Nav2 stack warm): {res.get('message')}")
        else:
            _stop_target_or_stack(self, expected_proc)

    def _finish_engage_rpc(self, keep_stack_on_fail: bool, expected_proc) -> dict:
        eng_body = {"last_known_amcl": list(self.last_amcl)} if getattr(self, "has_known_pose", False) else None
        res = self.call_driver("POST", "/internal/engage", body=eng_body, timeout=30.0)
        if not res.get("success"):
            self._handle_engage_fail(res, keep_stack_on_fail, expected_proc)
            return res
        self.last_activity_ts = time.monotonic()
        self.get_live_state(force=True)
        return res

    def engage(self, keep_stack_on_fail: bool = False, allow_remap: bool = False, _lock_held: bool = False) -> dict:
        self._adjust_nav_starting(1)
        try:
            wake = self.ensure_started(timeout_s=45.0, allow_remap=allow_remap, keep_stack_on_fail=keep_stack_on_fail, _lock_held=_lock_held)
            if not wake.get("success"):
                return wake
            return self._finish_engage_rpc(keep_stack_on_fail, self._current_proc())
        finally:
            self._adjust_nav_starting(-1)

    def _send_disengage_rpc(self) -> bool:
        try:
            res = self._http_json("POST", "/internal/disengage", timeout=15.0)
            return not (isinstance(res, dict) and res.get("success") is True)
        except Exception as exc:
            self.logger.warning(f"Disengage RPC before stop returned: {exc}")
            return True

    def disengage(self, _lock_held: bool = False) -> dict:
        target_proc, spawn_gen, was_dirty = _capture_disengage_target(self)
        need_switch_off = self._send_disengage_rpc() if self.is_running() else was_dirty
        _stop_target_or_stack(self, target_proc)
        sw_ok = finish_disengage_switch(self, need_switch_off, _turn_bridge_switch_off, expected_gen=spawn_gen, lock_held=_lock_held)
        from web.bridge_op_guards import disengage_result; return disengage_result(sw_ok)

    def _is_dock_disconnect(self, dr: dict) -> bool:
        from web.config import status_hazard_active; live = self.get_live_state(force=True).get("status") or {}
        if status_hazard_active(live):
            return False
        return (not live.get("engaged")) or dock_msg_indicates_disconnect(str(dr.get("message") or "").lower())

    def _try_reengage_step(self, r_try: int, cancel_ev):
        if self._dock_cancelled(cancel_ev):
            return False
        if self.engage(keep_stack_on_fail=True, allow_remap=(self.stack_mode == "remap")).get("success"):
            return True
        if r_try < 4 and _wait_or_sleep(cancel_ev, 2.0):
            return False
        return None

    def _reengage_for_dock(self, cancel_ev) -> bool:
        if _wait_or_sleep(cancel_ev, 1.5):
            return False
        r_try = 0
        res = None
        while r_try < 5 and res is None:
            res = self._try_reengage_step(r_try, cancel_ev)
            r_try += 1
        return bool(res)

    def _try_dock_once(self) -> dict:
        try:
            self.call_driver("POST", "/internal/profile", {"profile": "transit"}, timeout=5.0)
        except Exception:
            pass
        return self.call_driver("POST", "/internal/dock", timeout=720.0)

    @staticmethod
    def _dock_cancelled(cancel_ev) -> bool:
        return cancel_ev is not None and cancel_ev.is_set()

    def _dock_attempt_step(self, context: str, cancel_ev, attempt: int, max_retries: int) -> tuple:
        if self._dock_cancelled(cancel_ev):
            return True, {"success": False, "message": "Cancelled during dock"}
        dr = self._try_dock_once()
        if is_dock_retry_stop(dr, self._dock_cancelled(cancel_ev), attempt, max_retries, self._is_dock_disconnect):
            return True, dr
        self.logger.warning(f"[RECOVER_DISCONNECT] Transient bridge disconnect during {context} (attempt {attempt + 1}/{max_retries}, msg={dr.get('message')}) — re-engaging...")
        return (not self._reengage_for_dock(cancel_ev)), dr

    def _dock_attempt_loop(self, context: str, cancel_ev, max_disconnect_retries: int) -> dict:
        dr = {"success": False, "message": "Dock not attempted"}
        attempt, done = 0, False
        while (not done) and attempt <= max_disconnect_retries:
            done, dr = self._dock_attempt_step(context, cancel_ev, attempt, max_disconnect_retries)
            attempt += 1
        return dr

    def dock_with_reconnect(self, context: str = "docking", cancel_ev=None, max_disconnect_retries: int = 2) -> dict:
        """Dock via /internal/dock, recovering and retrying if a transient bridge disconnect occurs."""
        from web.bridge_op_guards import begin_dock_flag, end_dock_flag; from web.standby_helpers import dock_backend_blocked_err
        if (bk_err := dock_backend_blocked_err(self)) is not None: return bk_err
        begin_dock_flag(self)
        if self.mqtt_bridge: self.mqtt_bridge.publish_state()
        try: return self._dock_attempt_loop(context, cancel_ev, max_disconnect_retries)
        finally:
            end_dock_flag(self)
            if self.mqtt_bridge and not self.docking_active: self.mqtt_bridge.publish_state()

    def _fetch_snapshot_rpc(self):
        try:
            return self._http_json("GET", "/internal/diagnostics/snapshot", timeout=4.0)
        except Exception:
            return None

    def capture_snapshot(self) -> dict:
        snap = self._fetch_snapshot_rpc() if self.is_running() else None
        return snap if snap is not None else empty_diag_snapshot(self.latest_status)

    def _should_checkpoint_fault(self, already_checkpointed: bool) -> bool:
        return (not already_checkpointed) and self.stack_mode in ("mapping", "remap") and self.is_running()

    def latch_error(self, fault_code: str, message: str, mission_info: dict = None, room_metrics: list = None, snapshot: dict = None, already_checkpointed: bool = False) -> dict:
        if self._should_checkpoint_fault(already_checkpointed):
            checkpoint_before_fault(self, fault_code)
        snap = snapshot if snapshot is not None else self.capture_snapshot()
        rec = self.diag.latch_fault(fault_code, message, ADDON_VERSION, mission_info, snap, room_metrics)
        self.error_state = self.diag.compact_error_summary(rec)
        self.logger.error(f"[FAULT_CAPTURED] code={fault_code} msg={message} pose={self.error_state.get('pose')} quads={self.error_state.get('clearances')}")
        capture_fault_pose(self, snap, self.error_state)
        self.disengage()
        self.stack_mode = "error"
        self.nav_state = "error"
        if self.mqtt_bridge:
            self.mqtt_bridge.publish_state()
        return rec

    def _clear_via_tcp_bridge(self) -> bool:
        if not (self.is_running() and (self.latest_status or {}).get("engaged")):
            return False
        return bool(self.call_driver("POST", "/internal/clear_error", {}, timeout=5.0).get("robot_cleared"))

    def _clear_via_tcp_standby(self, sw) -> bool:
        from web.config import BRIDGE_SWITCH
        from web.standby_helpers import _tcp_standby_blocked
        eff_sw = BRIDGE_SWITCH if sw is None else sw
        if eff_sw or _tcp_standby_blocked(self):
            return False
        from web.mission_helpers_ops import _robot_host_port, send_clear_err_via_tcp
        host, port = _robot_host_port(self)
        return bool(host and send_clear_err_via_tcp(host, port))

    def _clear_via_ha_button(self, sw) -> bool:
        from web.standby_helpers import _store_corrupt_or_ros2
        if _store_corrupt_or_ros2(self): return False
        btn = _ha_button_for("clear_errors") if sw is None else _ha_button_for("clear_errors", bridge_switch=sw)
        if not _ha_press_button(btn): return False
        _ha_press_button(_ha_button_for("update_status") if sw is None else _ha_button_for("update_status", bridge_switch=sw))
        return True
    def _clear_robot_side_error(self) -> tuple:
        if self._clear_via_tcp_bridge(): return True, "tcp_bridge"
        from robot_profiles_helpers import active_target_override; sw = active_target_override(self)[2]
        if self._clear_via_tcp_standby(sw): return True, "tcp_standby"
        return (True, "ha_button") if self._clear_via_ha_button(sw) else (False, "none")
    def clear_error(self) -> dict:
        self.diag.clear_error(); self.error_state = None
        if isinstance(self.latest_status, dict): self.latest_status["last_error"] = ""
        if not self.is_running(): self.stack_mode = self.nav_state = "standby"
        robot_cleared, via = self._clear_robot_side_error()
        if self.mqtt_bridge: self.mqtt_bridge.publish_state()
        return {"success": True, "robot_cleared": robot_cleared, "robot_clear_via": via, "message": "Error state and robot error cleared" if robot_cleared else "Error state cleared"}

    def _apply_initial_pose_sync(self, fx: float, fy: float, fyaw: float) -> None:
        lock = getattr(self, "sync_lock", None)
        if lock is not None:
            with lock:
                self._commit_initial_pose(fx, fy, fyaw)
            return
        self._commit_initial_pose(fx, fy, fyaw)

    def publish_initial_pose(self, x: float, y: float, yaw: float) -> dict:
        from web.bridge_op_guards import finite_pose_triple
        pose = finite_pose_triple(x, y, yaw)
        if pose is None: return {"success": False, "message": "Invalid non-finite pose"}
        fx, fy, fyaw = pose
        if not self.is_running(): self._apply_initial_pose_sync(fx, fy, fyaw); return {"success": True, "message": f"Pose noted for next wake ({fx:.2f}, {fy:.2f}, {fyaw:.2f})"}
        res = self.call_driver("POST", "/internal/initialpose", {"x": fx, "y": fy, "yaw": fyaw}, timeout=5.0)
        if isinstance(res, dict) and res.get("success"): self._apply_initial_pose_sync(fx, fy, fyaw)
        return res

    def _commit_initial_pose(self, fx: float, fy: float, fyaw: float) -> None:
        self.last_amcl, self.has_known_pose = [fx, fy, fyaw], True
        self.latest_status["amcl"] = list(self.last_amcl)
        from web.paths import active_paths
        fid = active_paths().get("floor_id")
        maybe_persist_pose(self, force=True, expected_floor_id=fid)

    def send_nav_goal(self, x: float, y: float, yaw: float = 0.0, has_yaw: bool = False, goal_id: str = None, line_start: tuple = None, via_points: list = None, mid_goal: bool = False, _nav_token=None) -> dict:
        from web.bridge_op_guards import begin_nav_goal_direct, revert_nav_goal_token
        if not self.is_running():
            revert_nav_goal_token(self, _nav_token); return {"success": False, "message": "Connect bridge first"}
        prev, gen = begin_nav_goal_direct(self) if _nav_token is None else _nav_token
        res = self.call_driver("POST", "/internal/navigate", build_nav_goal_payload(x, y, yaw, has_yaw, mid_goal, goal_id, line_start, via_points), timeout=10.0)
        if not (isinstance(res, dict) and res.get("success")): revert_nav_goal_token(self, (prev, gen))
        return res

    def cancel_nav(self):
        if self.is_running():
            self.call_driver("POST", "/internal/cancel_nav", {}, timeout=5.0)
            self.nav_state = "cancelled"

    def _resolve_nav_state(self, d: dict, st: dict) -> str:
        return "mapping" if self.stack_mode == "mapping" else (d.get("nav_state") or st.get("nav_state") or "idle")

    def _apply_status_fields(self, st: dict, now: float):
        preserve_or_update_amcl(self, st, now)

    def _store_state_snapshot(self, d: dict, now: float) -> dict:
        with self._state_lock:
            st = d.get("status") or dict(self.latest_status)
            self.latest_status, self.latest_scan = st, d.get("scan") or []
            self.nav_state = self._resolve_nav_state(d, st)
            self._apply_status_fields(st, now)
            store_keepout_sync(self, d.get("keepout_sync"))
            val = {"status": self.latest_status, "scan": self.latest_scan, "nav_state": self.nav_state, "keepout_sync": {"ok": self.keepout_sync_ok, "message": self.keepout_sync_msg}}
            self._state_cache_val, self._state_cache_ts = val, now
            return val

    def _refresh_state_from_driver(self, now: float) -> dict:
        return self._store_state_snapshot(self._http_json("GET", "/internal/state", timeout=2.5), now)

    def wait_nav_state(self, timeout_s: float = 0.25) -> dict:
        if not self.is_running():
            return self.get_live_state()
        t_clamped = max(0.05, min(2.0, float(timeout_s)))
        try:
            d = self._http_json("GET", f"/internal/nav_wait?timeout={t_clamped:.2f}", timeout=t_clamped + 1.5)
            return self._store_state_snapshot(d, time.monotonic())
        except Exception:
            time.sleep(min(0.25, t_clamped))
            return self.get_live_state(force=True)

    def get_live_state(self, force: bool = False) -> dict:
        if not self.is_running():
            return standby_state_snapshot(self)
        now = time.monotonic()
        with self._state_lock:
            if cached_state_fresh(self, force, now):
                return self._state_cache_val
        try:
            return self._refresh_state_from_driver(now)
        except Exception:
            return current_state_snapshot(self)

    def sync_keepout_mask(self) -> dict:
        from web.nav2_manager_helpers import sync_keepout_mask_locked
        return sync_keepout_mask_locked(self, active_paths)
