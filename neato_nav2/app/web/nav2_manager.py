# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""On-demand ROS 2 Jazzy + Nav2 stack supervisor with dock reconnect recovery."""

from datetime import datetime, timezone
import http.client
import json
import logging
import os
import signal
import subprocess
import threading
import time
import urllib.parse
import urllib.request

from diagnostics import DiagnosticsStore
from map_cleaner import clean_map_file
from map_layers import ensure_map_layers, rebuild_layers_from_clean
import numpy as np; from PIL import Image
from web.config import (
    ADDON_VERSION,
    DRIVER_URL,
    KEEPOUT_PGM,
    KEEPOUT_YAML,
    MAP_DISPLAY_PGM,
    MAP_PGM,
    MAP_RAW_PGM,
    _default_status,
    _turn_bridge_switch_off,
    load_map_meta,
)
from zones_manager import ZonesManager


def _wait_or_sleep(cancel_ev, seconds: float) -> bool:
    if cancel_ev is not None:
        return bool(cancel_ev.wait(timeout=seconds))
    time.sleep(seconds)
    return False


class Nav2Manager:
    """Supervises on-demand ROS 2 Jazzy + Nav2 stack so idle CPU/RAM stays near zero."""

    def __init__(self, meta: dict):
        self.meta = meta
        self.logger = logging.getLogger("neato_web_bridge")
        self._maybe_initial_map_clean()
        self.zones_mgr = ZonesManager("/data/zones.json")
        self._maybe_initial_room_partition()
        self.diag = DiagnosticsStore("/data/diagnostics")
        self.error_state = self.diag.load_active_error()
        self.last_motion_summary = None
        self.proc = None
        self.stack_mode = "error" if self.error_state else "standby"
        self._proc_lock = threading.RLock()
        self.lock = self._proc_lock
        self._state_lock = threading.RLock()
        self.sync_lock = threading.Lock()
        self._http_local = threading.local()
        _u = urllib.parse.urlparse(DRIVER_URL)
        self._drv_host = _u.hostname or "127.0.0.1"
        self._drv_port = int(_u.port or 8098)
        self.mqtt_bridge = None
        self.docking_active = False
        self.latest_status = _default_status()
        self.latest_scan = []
        self.nav_state = "error" if self.error_state else "standby"
        self.last_amcl = [0.0, 0.0, 0.0]
        self.last_preview = {"waypoints": [], "segments": [], "stats": {}}
        self.last_activity_ts = time.monotonic()
        self._state_cache_ts = 0.0
        self._state_cache_val = None
        compiled = self.zones_mgr.compile_keepout_mask(self.meta, pgm_path=KEEPOUT_PGM, yaml_path=KEEPOUT_YAML)
        self.keepout_sync_ok = True
        self.keepout_sync_msg = f"Standby ({compiled['enabled_keepouts']} active)"

    def _maybe_initial_map_clean(self):
        has_any = os.path.exists(MAP_PGM) or os.path.exists(MAP_RAW_PGM)
        has_both = os.path.exists(MAP_PGM) and os.path.exists(MAP_DISPLAY_PGM)
        if not has_any or has_both:
            ensure_map_layers("/data/maps")
            return
        try:
            res_m = float(self.meta.get("resolution", 0.05))
            cres = clean_map_file(MAP_PGM, MAP_RAW_PGM, resolution=res_m, display_pgm=MAP_DISPLAY_PGM)
            if cres.get("success") and os.path.exists(MAP_PGM) and os.path.exists(MAP_DISPLAY_PGM):
                ox, oy = (self.meta.get("origin") or [0.0, 0.0])[:2]
                rebuild_layers_from_clean(np.array(Image.open(MAP_PGM).convert("L"), np.uint8), np.array(Image.open(MAP_DISPLAY_PGM).convert("L"), np.uint8), "/data/maps", res_m, float(ox), float(oy))
            ensure_map_layers("/data/maps"); self.meta = load_map_meta(); self.logger.info(f"[MAP_CLEAN] {cres}")
        except Exception as exc:
            self.logger.warning(f"[MAP_CLEAN] Startup clean skipped: {exc}")

    def _maybe_initial_room_partition(self):
        if not os.path.exists(MAP_PGM):
            return
        try:
            rooms = self.zones_mgr.recompute_rooms(self.meta, MAP_PGM)
            self.logger.info(f"[ROOMS_PARTITION] {len(rooms)} room(s): {[r['name'] for r in rooms]}")
        except Exception as exc:
            self.logger.warning(f"[ROOMS_PARTITION] Startup partition skipped: {exc}")

    def get_logger(self):
        return self.logger

    def is_running(self) -> bool:
        with self._proc_lock:
            if self.proc is not None and self.proc.poll() is not None:
                self.proc = None
            return self.proc is not None

    def _reset_http_conn(self):
        conn = getattr(self._http_local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        self._http_local.conn = None

    def _http_json(self, method: str, path: str, body: dict = None, timeout: float = 10.0) -> dict:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json", "Connection": "keep-alive"} if data is not None else {"Connection": "keep-alive"}
        max_tries = 2 if method == "GET" else 1
        for attempt in range(max_tries):
            conn = getattr(self._http_local, "conn", None)
            if conn is None:
                conn = http.client.HTTPConnection(self._drv_host, self._drv_port, timeout=timeout)
                self._http_local.conn = conn
            else:
                conn.timeout = timeout
            try:
                conn.request(method, path, body=data, headers=headers)
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8")
                if resp.status >= 400:
                    raise RuntimeError(f"HTTP {resp.status}: {raw[:160]}")
                return json.loads(raw)
            except (http.client.HTTPException, OSError):
                self._reset_http_conn()
                if attempt + 1 >= max_tries:
                    raise
        raise RuntimeError("HTTP request failed")

    def _wait_driver_ready(self, timeout_s: float) -> tuple:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if not self.is_running():
                return False, "exited"
            try:
                if self._http_json("GET", "/internal/ready", timeout=2.0).get("nav2_active"):
                    return True, ""
            except Exception:
                pass
            time.sleep(0.5)
        return False, "timeout"

    def ensure_started(self, timeout_s: float = 45.0) -> dict:
        with self._state_lock:
            was_mapping = self.is_running() and self.stack_mode == "mapping"
        if was_mapping:
            self.stop_stack()
        self.zones_mgr.compile_keepout_mask(self.meta, pgm_path=KEEPOUT_PGM, yaml_path=KEEPOUT_YAML)
        with self._proc_lock:
            if self.proc is not None and self.proc.poll() is not None:
                self.proc = None
            if self.proc is None:
                self.logger.info("Waking on-demand ROS 2 + Nav2 stack...")
                self.proc = subprocess.Popen(["ros2", "launch", "/app/nav2_launch.py"], start_new_session=True)
                with self._state_lock:
                    self.last_activity_ts = time.monotonic()
                    self.stack_mode = "nav"
                    self._state_cache_val = None
                    self._state_cache_ts = 0.0
        ready, reason = self._wait_driver_ready(timeout_s)
        if not ready:
            if reason == "timeout":
                self.stop_stack()
                return {"success": False, "message": f"Nav2 stack timed out becoming active ({timeout_s:.0f}s)"}
            return {"success": False, "message": "Nav2 stack exited during startup"}
        self.sync_keepout_mask()
        with self._state_lock:
            self.last_activity_ts = time.monotonic()
            if self.nav_state == "standby":
                self.nav_state = "idle"
        return {"success": True, "message": "Nav2 stack active"}

    @staticmethod
    def _terminate_proc_group(proc):
        try:
            pgid = os.getpgid(proc.pid)
            for sig, wait_s in ((signal.SIGINT, 8.0), (signal.SIGTERM, 3.0), (signal.SIGKILL, 2.0)):
                os.killpg(pgid, sig)
                try:
                    proc.wait(timeout=wait_s)
                    return
                except subprocess.TimeoutExpired:
                    continue
        except (ProcessLookupError, OSError):
            pass

    def stop_stack(self) -> dict:
        with self._proc_lock:
            proc, self.proc = self.proc, None
        self._reset_http_conn()
        if proc is not None and proc.poll() is None:
            self.logger.info("Stopping ROS 2 + Nav2 stack (entering standby)...")
            self._terminate_proc_group(proc)
        enabled_cnt = sum(1 for z in self.zones_mgr.get_all()["keepout_zones"] if z.get("enabled", True))
        with self._state_lock:
            self._state_cache_val = None
            self._state_cache_ts = 0.0
            amcl_saved = list(self.last_amcl)
            self.latest_status = _default_status()
            self.latest_status["amcl"] = amcl_saved
            self.latest_scan = []
            self.stack_mode = "error" if self.error_state else "standby"
            self.nav_state = "error" if self.error_state else "standby"
            self.keepout_sync_ok = True
            self.keepout_sync_msg = f"Standby ({enabled_cnt} active)"
        return {"success": True, "message": "Nav2 stack stopped (standby)"}

    def start_mapping(self, mode: str = "stock_clean", dry_run: bool = False, timeout_s: float = 35.0) -> dict:
        if self.is_running():
            self.stop_stack()
        self.logger.info(f"Launching slam_toolbox mapping stack (mode={mode}, dry_run={dry_run})...")
        with self._proc_lock:
            self.proc = subprocess.Popen(["ros2", "launch", "/app/mapping_launch.py"], start_new_session=True)
        with self._state_lock:
            self.last_activity_ts = time.monotonic()
            self.stack_mode = "mapping"
            self._state_cache_val = None
            self._state_cache_ts = 0.0
        ready, reason = self._wait_driver_ready(timeout_s)
        if not ready:
            if reason == "timeout":
                self.stop_stack()
                return {"success": False, "message": f"slam_toolbox timed out becoming active ({timeout_s:.0f}s)"}
            self.stack_mode = "standby"
            return {"success": False, "message": "Mapping stack exited during startup"}
        res = self.call_driver("POST", "/internal/mapping/start", {"mode": str(mode), "dry_run": bool(dry_run)}, timeout=25.0)
        if not res.get("success"):
            self.stop_stack()
            return res
        self.nav_state = "mapping"
        self.keepout_sync_ok = True
        self.keepout_sync_msg = "Mapping Active"
        self.last_activity_ts = time.monotonic()
        return {**res, "stack_mode": self.stack_mode}

    def save_mapping(self) -> dict:
        if not self.is_running() or self.stack_mode != "mapping":
            return {"success": False, "message": "Mapping is not running"}
        res = self.call_driver("POST", "/internal/mapping/save", {}, timeout=15.0)
        if res.get("success"):
            self.meta = load_map_meta()
            self.zones_mgr.recompute_rooms(self.meta, MAP_PGM)
            self.zones_mgr.compile_keepout_mask(self.meta, pgm_path=KEEPOUT_PGM, yaml_path=KEEPOUT_YAML)
            try:
                self._http_json("POST", "/internal/mapping/stop", timeout=15.0)
            except Exception:
                pass
            self.stop_stack()
        return res

    def stop_mapping(self) -> dict:
        if self.is_running() and self.stack_mode == "mapping":
            try:
                self._http_json("POST", "/internal/mapping/stop", timeout=15.0)
            except Exception as exc:
                self.logger.warning(f"Mapping stop RPC returned: {exc}")
        return self.stop_stack()

    def get_live_map_png(self):
        if not self.is_running() or self.stack_mode != "mapping":
            return None
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{DRIVER_URL}/internal/live_map.png", method="GET"), timeout=2.5) as r:
                return r.read()
        except Exception:
            return None

    def call_driver(self, method: str, path: str, body: dict = None, timeout: float = 15.0) -> dict:
        if not self.is_running():
            return {"success": False, "message": "Nav2 stack is in standby; engage robot first"}
        self.last_activity_ts = time.monotonic()
        try:
            res = self._http_json(method, path, body=body, timeout=timeout)
            self._state_cache_ts = 0.0
            return res
        except Exception as exc:
            return {"success": False, "message": f"Driver error: {exc}"}

    def engage(self, keep_stack_on_fail: bool = False) -> dict:
        wake = self.ensure_started(timeout_s=45.0)
        if not wake.get("success"):
            return wake
        res = self.call_driver("POST", "/internal/engage", timeout=30.0)
        if not res.get("success"):
            if keep_stack_on_fail:
                self.logger.warning(f"[RECOVER_DISCONNECT] Engage attempt failed (keeping ROS2/Nav2 stack warm): {res.get('message')}")
            else:
                self.stop_stack()
            return res
        self.last_activity_ts = time.monotonic()
        self.get_live_state(force=True)
        return res

    def disengage(self) -> dict:
        need_switch_off = False
        if self.is_running():
            try:
                self._http_json("POST", "/internal/disengage", timeout=15.0)
            except Exception as exc:
                self.logger.warning(f"Disengage RPC before stop returned: {exc}")
                need_switch_off = True
        self.stop_stack()
        if need_switch_off:
            _turn_bridge_switch_off(self.logger)
        return {"success": True, "message": "Disengaged & Nav2 in standby"}

    def _is_dock_disconnect(self, dr: dict) -> bool:
        live = self.get_live_state(force=True).get("status") or {}
        if live.get("wheel_drops"):
            return False
        msg_low = str(dr.get("message") or "").lower()
        return (not live.get("engaged")) or any(k in msg_low for k in ("tcp", "connection", "disconnected", "engage robot first"))

    def _reengage_for_dock(self, cancel_ev) -> bool:
        if _wait_or_sleep(cancel_ev, 1.5):
            return False
        for r_try in range(5):
            if cancel_ev is not None and cancel_ev.is_set():
                return False
            if self.engage(keep_stack_on_fail=True).get("success"):
                return True
            if r_try < 4 and _wait_or_sleep(cancel_ev, 2.0):
                return False
        return False

    def _try_dock_once(self) -> dict:
        try:
            self.call_driver("POST", "/internal/profile", {"profile": "transit"}, timeout=5.0)
        except Exception:
            pass
        return self.call_driver("POST", "/internal/dock", timeout=720.0)

    def _dock_attempt_loop(self, context: str, cancel_ev, max_disconnect_retries: int) -> dict:
        dr = {"success": False, "message": "Dock not attempted"}
        for attempt in range(max_disconnect_retries + 1):
            if cancel_ev is not None and cancel_ev.is_set():
                return {"success": False, "message": "Cancelled during dock"}
            dr = self._try_dock_once()
            if dr.get("success") or (cancel_ev is not None and cancel_ev.is_set()):
                return dr
            if attempt >= max_disconnect_retries or not self._is_dock_disconnect(dr):
                return dr
            self.logger.warning(f"[RECOVER_DISCONNECT] Transient bridge disconnect during {context} (attempt {attempt + 1}/{max_disconnect_retries}, msg={dr.get('message')}) — re-engaging...")
            if not self._reengage_for_dock(cancel_ev):
                return dr
        return dr

    def dock_with_reconnect(self, context: str = "docking", cancel_ev=None, max_disconnect_retries: int = 2) -> dict:
        """Dock via /internal/dock, recovering and retrying if a transient bridge disconnect occurs."""
        self.docking_active = True
        if self.mqtt_bridge:
            self.mqtt_bridge.publish_state()
        try:
            return self._dock_attempt_loop(context, cancel_ev, max_disconnect_retries)
        finally:
            self.docking_active = False
            if self.mqtt_bridge:
                self.mqtt_bridge.publish_state()

    def capture_snapshot(self) -> dict:
        if self.is_running():
            try:
                return self._http_json("GET", "/internal/diagnostics/snapshot", timeout=4.0)
            except Exception:
                pass
        return {
            "captured_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "status": dict(self.latest_status),
            "clearances": {"quads": {"fwd": None, "left": None, "rear": None, "right": None}, "sectors_30deg": {}},
            "active_segment_live": None, "recent_events": [], "recent_telemetry": [],
        }

    def latch_error(self, fault_code: str, message: str, mission_info: dict = None, room_metrics: list = None, snapshot: dict = None) -> dict:
        snap = snapshot if snapshot is not None else self.capture_snapshot()
        rec = self.diag.latch_fault(fault_code, message, ADDON_VERSION, mission_info, snap, room_metrics)
        self.error_state = self.diag.compact_error_summary(rec)
        self.logger.error(f"[FAULT_CAPTURED] code={fault_code} msg={message} pose={self.error_state.get('pose')} quads={self.error_state.get('clearances')}")
        self.disengage()
        self.stack_mode = "error"
        self.nav_state = "error"
        if self.mqtt_bridge:
            self.mqtt_bridge.publish_state()
        return rec

    def clear_error(self) -> dict:
        self.diag.clear_error()
        self.error_state = None
        if not self.is_running():
            self.stack_mode = "standby"
            self.nav_state = "standby"
        if self.mqtt_bridge:
            self.mqtt_bridge.publish_state()
        return {"success": True, "message": "Error state cleared"}

    def publish_initial_pose(self, x: float, y: float, yaw: float) -> dict:
        self.last_amcl = [float(x), float(y), float(yaw)]
        self.latest_status["amcl"] = list(self.last_amcl)
        if not self.is_running():
            return {"success": True, "message": f"Pose noted for next wake ({x:.2f}, {y:.2f}, {yaw:.2f})"}
        return self.call_driver("POST", "/internal/initialpose", {"x": float(x), "y": float(y), "yaw": float(yaw)}, timeout=5.0)

    def send_nav_goal(self, x: float, y: float, yaw: float = 0.0, has_yaw: bool = False, goal_id: str = None, line_start: tuple = None, via_points: list = None, mid_goal: bool = False) -> dict:
        if not self.is_running():
            return {"success": False, "message": "Engage robot first"}
        self.nav_state = "navigating"
        payload = {"x": float(x), "y": float(y), "yaw": float(yaw), "has_yaw": bool(has_yaw), "mid_goal": bool(mid_goal)}
        if goal_id:
            payload["id"] = goal_id
        if line_start is not None:
            payload["line_start"] = [float(line_start[0]), float(line_start[1])]
        if via_points:
            payload["via_points"] = [[float(p[0]), float(p[1])] for p in via_points]
        return self.call_driver("POST", "/internal/navigate", payload, timeout=10.0)

    def cancel_nav(self):
        if self.is_running():
            self.call_driver("POST", "/internal/cancel_nav", {}, timeout=5.0)
            self.nav_state = "cancelled"

    def _store_state_snapshot(self, d: dict, now: float) -> dict:
        with self._state_lock:
            st = d.get("status") or dict(self.latest_status)
            self.latest_status = st
            self.latest_scan = d.get("scan") or []
            self.nav_state = "mapping" if self.stack_mode == "mapping" else (d.get("nav_state") or st.get("nav_state") or "idle")
            if st.get("amcl"):
                self.last_amcl = list(st["amcl"])
            if st.get("engaged"):
                self.last_activity_ts = now
            ks = d.get("keepout_sync") or {}
            if ks:
                self.keepout_sync_ok = bool(ks.get("ok"))
                self.keepout_sync_msg = ks.get("message") or self.keepout_sync_msg
            val = {"status": self.latest_status, "scan": self.latest_scan, "nav_state": self.nav_state, "keepout_sync": {"ok": self.keepout_sync_ok, "message": self.keepout_sync_msg}}
            self._state_cache_val = val
            self._state_cache_ts = now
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
            with self._state_lock:
                st = dict(self.latest_status)
                st["amcl"] = list(self.last_amcl)
                return {"status": st, "scan": [], "nav_state": "standby", "keepout_sync": {"ok": self.keepout_sync_ok, "message": self.keepout_sync_msg}}
        now = time.monotonic()
        with self._state_lock:
            if not force and self._state_cache_val is not None and (now - self._state_cache_ts) < 0.4:
                return self._state_cache_val
        try:
            return self._refresh_state_from_driver(now)
        except Exception:
            with self._state_lock:
                return {"status": self.latest_status, "scan": self.latest_scan, "nav_state": self.nav_state, "keepout_sync": {"ok": self.keepout_sync_ok, "message": self.keepout_sync_msg}}

    def sync_keepout_mask(self) -> dict:
        with self.sync_lock:
            compiled = self.zones_mgr.compile_keepout_mask(self.meta, pgm_path=KEEPOUT_PGM, yaml_path=KEEPOUT_YAML)
            if not self.is_running():
                msg_txt = f"Standby ({compiled['enabled_keepouts']} active)"
                self.keepout_sync_ok, self.keepout_sync_msg = True, msg_txt
                return {"nav2_reload_ok": True, "result": 0, "enabled_keepouts": compiled["enabled_keepouts"], "message": msg_txt}
            res = self.call_driver("POST", "/internal/reload_keepout", {"yaml_path": KEEPOUT_YAML}, timeout=8.0)
            ok = bool(res.get("nav2_reload_ok"))
            result_code = int(res.get("result", -1))
            msg_txt = f"KeepoutFilter synced ({compiled['enabled_keepouts']} active)" if ok else str(res.get("message") or f"load_map returned result={result_code}")
            self.keepout_sync_ok, self.keepout_sync_msg = ok, msg_txt
            self.logger.info(f"Keepout mask sync: ok={ok} result={result_code} ({msg_txt})")
            return {"nav2_reload_ok": ok, "result": result_code, "enabled_keepouts": compiled["enabled_keepouts"], "message": msg_txt}
