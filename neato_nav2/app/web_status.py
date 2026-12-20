#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""On-Demand Nav2 Ingress Web UI, Keep-Out live compiler, Boustrophedon Clean Runner & MQTT Bridge (port 8099)."""

import asyncio
import atexit
from datetime import datetime, timezone
import html
import io
import json
import logging
import math
import os
import shutil
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request

from aiohttp import web
import numpy as np
from PIL import Image

from coverage_planner import plan_coverage
from diagnostics import DiagnosticsStore, summarize_run_motion
from kinematic_sim import simulate_plan
from kinematics_calibrator import KinematicsCalibrator, load_kinematics
from live_replan import (
    filter_uncleaned_furniture_loops,
    filter_uncleaned_stripes,
    zone_has_newly_opened_floor,
)
from map_cleaner import clean_map_file
from mqtt_bridge import MqttBridge
from zones_manager import ZonesManager

logging.basicConfig(level=logging.INFO, format="[%(name)s] %(levelname)s: %(message)s")

ROBOT_NAME = os.environ.get("NEATO_ROBOT_NAME", "Neato Nav2").strip() or "Neato Nav2"
ROBOT_HOST = os.environ.get("NEATO_HOST", "192.168.1.100").strip() or "192.168.1.100"
ROBOT_PORT = int(os.environ.get("NEATO_PORT", "9100") or "9100")
MAP_PGM = "/data/maps/map.pgm"
MAP_RAW_PGM = "/data/maps/map.raw.pgm"
MAP_DISPLAY_PGM = "/data/maps/map_display.pgm"
LIVE_ENV_PGM = "/data/maps/map_live_plan.pgm"
LIVE_ENV_YAML = "/data/maps/map_live_plan.yaml"
LIVE_ENV_DELTA = "/data/maps/live_env_delta.npy"
MAP_YAML = "/data/maps/map.yaml"
KEEPOUT_PGM = "/data/maps/keepout_mask.pgm"
KEEPOUT_YAML = "/data/maps/keepout_mask.yaml"
DRIVER_URL = "http://127.0.0.1:8098"
BRIDGE_SWITCH = os.environ.get("NEATO_BRIDGE_SWITCH", "").strip()
SUPERVISOR_TOKEN = os.environ.get("SUPERVISOR_TOKEN", "").strip()
BATT_EMPTY_RAW_PCT = float(os.environ.get("NEATO_BATT_EMPTY_RAW_PCT", "28.0"))
BATT_FULL_RAW_PCT = float(os.environ.get("NEATO_BATT_FULL_RAW_PCT", "100.0"))


def calibrate_battery_pct(
    raw_pct: float,
    empty_raw: float = BATT_EMPTY_RAW_PCT,
    full_raw: float = BATT_FULL_RAW_PCT,
) -> float:
    """Rescale raw Neato FuelPercent to 0-100% using observed shutdown cutoff."""
    span = max(1.0, float(full_raw) - float(empty_raw))
    return round(max(0.0, min(100.0, ((float(raw_pct) - float(empty_raw)) / span) * 100.0)), 1)


def _turn_bridge_switch_off(logger):
    """Fail-safe turn off the ESPHome bridge switch if disengage RPC timed out."""
    if not BRIDGE_SWITCH or not SUPERVISOR_TOKEN:
        return
    try:
        req = urllib.request.Request(
            "http://supervisor/core/api/services/switch/turn_off",
            data=json.dumps({"entity_id": BRIDGE_SWITCH}).encode(),
            headers={"Authorization": f"Bearer {SUPERVISOR_TOKEN}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as r:
            r.read()
    except Exception as exc:
        logger.warning(f"Fail-safe bridge switch off error: {exc}")


def _ha_get_state(entity_id: str) -> str:
    """Query a Home Assistant entity state via Supervisor REST API."""
    if not SUPERVISOR_TOKEN:
        return ""
    try:
        req = urllib.request.Request(
            f"http://supervisor/core/api/states/{entity_id}",
            headers={"Authorization": f"Bearer {SUPERVISOR_TOKEN}"},
        )
        with urllib.request.urlopen(req, timeout=5.0) as r:
            return str(json.loads(r.read().decode("utf-8")).get("state") or "")
    except Exception:
        return ""


def _ha_press_button(entity_id: str):
    """Press a Home Assistant button entity via Supervisor REST API."""
    if not SUPERVISOR_TOKEN:
        return
    try:
        req = urllib.request.Request(
            "http://supervisor/core/api/services/button/press",
            data=json.dumps({"entity_id": entity_id}).encode(),
            headers={"Authorization": f"Bearer {SUPERVISOR_TOKEN}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as r:
            r.read()
    except Exception:
        pass


def _detect_addon_version() -> str:
    if SUPERVISOR_TOKEN:
        try:
            req = urllib.request.Request(
                "http://supervisor/addons/self/info",
                headers={"Authorization": f"Bearer {SUPERVISOR_TOKEN}"},
            )
            with urllib.request.urlopen(req, timeout=3.0) as r:
                data = json.loads(r.read().decode("utf-8")).get("data", {})
            ver = str(data.get("version") or "").strip()
            if ver:
                return ver
        except Exception:
            pass
    return "0.0.1-alpha.1"


ADDON_VERSION = _detect_addon_version()


def load_map_meta() -> dict:
    meta = {"resolution": 0.05, "origin": [-4.0, -4.0, 0.0], "width": 160, "height": 160}
    if os.path.exists(MAP_YAML):
        with open(MAP_YAML, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("resolution:"):
                    meta["resolution"] = float(ln.split(":", 1)[1])
                elif ln.startswith("origin:"):
                    meta["origin"] = json.loads(ln.split(":", 1)[1])
    if os.path.exists(MAP_PGM):
        with Image.open(MAP_PGM) as im:
            meta["width"], meta["height"] = im.size
    return meta


def _default_status() -> dict:
    return {
        "engaged": False,
        "auto_mode": False,
        "busy": None,
        "nav_state": "standby",
        "odom": [0.0, 0.0, 0.0],
        "amcl": [0.0, 0.0, 0.0],
        "fuel_pct": 0.0,
        "raw_fuel_pct": 0.0,
        "fuel_valid": False,
        "ext_pwr": 0,
        "vext_v": 0.0,
        "valid_rays": 0,
        "lds_hz": 0.0,
        "lds_source": "unknown",
        "vacuum_on": False,
        "brush_on": False,
        "wheel_drops": False,
        "bumpers": {},
        "last_event": "",
        "last_error": "",
    }


class Nav2Manager:
    """Supervises on-demand ROS 2 Jazzy + Nav2 stack so idle CPU/RAM stays near zero."""

    def __init__(self, meta: dict):
        self.meta = meta
        self.logger = logging.getLogger("neato_web_bridge")
        if (os.path.exists(MAP_PGM) or os.path.exists(MAP_RAW_PGM)) and not (
            os.path.exists(MAP_PGM) and os.path.exists(MAP_DISPLAY_PGM)
        ):
            try:
                cres = clean_map_file(
                    MAP_PGM,
                    MAP_RAW_PGM,
                    resolution=float(self.meta.get("resolution", 0.05)),
                    display_pgm=MAP_DISPLAY_PGM,
                )
                self.meta = load_map_meta()
                self.logger.info(f"[MAP_CLEAN] {cres}")
            except Exception as exc:
                self.logger.warning(f"[MAP_CLEAN] Startup clean skipped: {exc}")
        self.zones_mgr = ZonesManager("/data/zones.json")
        if os.path.exists(MAP_PGM):
            try:
                rooms = self.zones_mgr.recompute_rooms(self.meta, MAP_PGM)
                self.logger.info(f"[ROOMS_PARTITION] {len(rooms)} room(s): {[r['name'] for r in rooms]}")
            except Exception as exc:
                self.logger.warning(f"[ROOMS_PARTITION] Startup partition skipped: {exc}")
        self.diag = DiagnosticsStore("/data/diagnostics")
        self.error_state = self.diag.load_active_error()
        self.last_motion_summary = None
        self.proc = None
        self.stack_mode = "error" if self.error_state else "standby"
        self.lock = threading.RLock()
        self.sync_lock = threading.Lock()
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

    def get_logger(self):
        return self.logger

    def is_running(self) -> bool:
        with self.lock:
            if self.proc is not None and self.proc.poll() is not None:
                self.proc = None
            return self.proc is not None

    def _http_json(self, method: str, path: str, body: dict = None, timeout: float = 10.0) -> dict:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(f"{DRIVER_URL}{path}", data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def ensure_started(self, timeout_s: float = 45.0) -> dict:
        with self.lock:
            if self.is_running() and self.stack_mode == "mapping":
                self.stop_stack()
            self.zones_mgr.compile_keepout_mask(self.meta, pgm_path=KEEPOUT_PGM, yaml_path=KEEPOUT_YAML)
            if not self.is_running():
                self.logger.info("Waking on-demand ROS 2 + Nav2 stack...")
                self.last_activity_ts = time.monotonic()
                self.proc = subprocess.Popen(
                    ["ros2", "launch", "/app/nav2_launch.py"],
                    start_new_session=True,
                )
                self.stack_mode = "nav"
                self._state_cache_val = None
                self._state_cache_ts = 0.0

        deadline = time.monotonic() + timeout_s
        ready = False
        while time.monotonic() < deadline:
            if not self.is_running():
                return {"success": False, "message": "Nav2 stack exited during startup"}
            try:
                res = self._http_json("GET", "/internal/ready", timeout=2.0)
                if res.get("nav2_active"):
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.5)

        if not ready:
            self.stop_stack()
            return {"success": False, "message": f"Nav2 stack timed out becoming active ({timeout_s:.0f}s)"}

        self.sync_keepout_mask()
        self.last_activity_ts = time.monotonic()
        if self.nav_state == "standby":
            self.nav_state = "idle"
        return {"success": True, "message": "Nav2 stack active"}

    def stop_stack(self) -> dict:
        with self.lock:
            proc = self.proc
            self.proc = None
            self._state_cache_val = None
            self._state_cache_ts = 0.0

        if proc is not None and proc.poll() is None:
            self.logger.info("Stopping ROS 2 + Nav2 stack (entering standby)...")
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGINT)
                try:
                    proc.wait(timeout=8.0)
                except subprocess.TimeoutExpired:
                    os.killpg(pgid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        os.killpg(pgid, signal.SIGKILL)
                        proc.wait(timeout=2.0)
            except (ProcessLookupError, OSError):
                pass

        amcl_saved = list(self.last_amcl)
        self.latest_status = _default_status()
        self.latest_status["amcl"] = amcl_saved
        self.latest_scan = []
        self.stack_mode = "error" if self.error_state else "standby"
        self.nav_state = "error" if self.error_state else "standby"
        enabled_cnt = sum(1 for z in self.zones_mgr.get_all()["keepout_zones"] if z.get("enabled", True))
        self.keepout_sync_ok = True
        self.keepout_sync_msg = f"Standby ({enabled_cnt} active)"
        return {"success": True, "message": "Nav2 stack stopped (standby)"}

    def start_mapping(self, mode: str = "stock_clean", dry_run: bool = False, timeout_s: float = 35.0) -> dict:
        with self.lock:
            if self.is_running():
                self.stop_stack()
            self.logger.info(f"Launching slam_toolbox mapping stack (mode={mode}, dry_run={dry_run})...")
            self.last_activity_ts = time.monotonic()
            self.proc = subprocess.Popen(
                ["ros2", "launch", "/app/mapping_launch.py"],
                start_new_session=True,
            )
            self.stack_mode = "mapping"
            self._state_cache_val = None
            self._state_cache_ts = 0.0

        deadline = time.monotonic() + timeout_s
        ready = False
        while time.monotonic() < deadline:
            if not self.is_running():
                self.stack_mode = "standby"
                return {"success": False, "message": "Mapping stack exited during startup"}
            try:
                res = self._http_json("GET", "/internal/ready", timeout=2.0)
                if res.get("nav2_active"):
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.5)

        if not ready:
            self.stop_stack()
            return {"success": False, "message": f"slam_toolbox timed out becoming active ({timeout_s:.0f}s)"}

        res = self.call_driver(
            "POST",
            "/internal/mapping/start",
            {"mode": str(mode), "dry_run": bool(dry_run)},
            timeout=25.0,
        )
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
            req = urllib.request.Request(f"{DRIVER_URL}/internal/live_map.png", method="GET")
            with urllib.request.urlopen(req, timeout=2.5) as r:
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
                self.logger.warning(
                    f"[RECOVER_DISCONNECT] Engage attempt failed (keeping ROS2/Nav2 stack warm): {res.get('message')}"
                )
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

    def dock_with_reconnect(
        self,
        context: str = "docking",
        cancel_ev=None,
        max_disconnect_retries: int = 2,
    ) -> dict:
        """Dock via /internal/dock, recovering and retrying if a transient bridge disconnect occurs."""
        dr = {"success": False, "message": "Dock not attempted"}
        self.docking_active = True
        if self.mqtt_bridge:
            self.mqtt_bridge.publish_state()
        try:
            for attempt in range(max_disconnect_retries + 1):
                if cancel_ev is not None and cancel_ev.is_set():
                    return {"success": False, "message": "Cancelled during dock"}
                try:
                    self.call_driver("POST", "/internal/profile", {"profile": "transit"}, timeout=5.0)
                except Exception:
                    pass
                dr = self.call_driver("POST", "/internal/dock", timeout=720.0)
                if dr.get("success"):
                    return dr
                if cancel_ev is not None and cancel_ev.is_set():
                    return dr
                live = self.get_live_state(force=True).get("status") or {}
                if live.get("wheel_drops"):
                    return dr
                msg_low = str(dr.get("message") or "").lower()
                disconnected = (not live.get("engaged")) or any(
                    k in msg_low for k in ("tcp", "connection", "disconnected", "engage robot first")
                )
                if (not disconnected) or attempt >= max_disconnect_retries:
                    return dr
                self.logger.warning(
                    f"[RECOVER_DISCONNECT] Transient bridge disconnect during {context} "
                    f"(attempt {attempt + 1}/{max_disconnect_retries}, msg={dr.get('message')}) — re-engaging..."
                )
                if cancel_ev is not None:
                    if cancel_ev.wait(timeout=1.5):
                        return dr
                else:
                    time.sleep(1.5)
                re_ok = False
                for r_try in range(5):
                    if cancel_ev is not None and cancel_ev.is_set():
                        return dr
                    eng = self.engage(keep_stack_on_fail=True)
                    if eng.get("success"):
                        re_ok = True
                        break
                    if r_try < 4:
                        if cancel_ev is not None:
                            if cancel_ev.wait(timeout=2.0):
                                return dr
                        else:
                            time.sleep(2.0)
                if not re_ok:
                    return dr
            return dr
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
            "active_segment_live": None,
            "recent_events": [],
            "recent_telemetry": [],
        }

    def latch_error(
        self,
        fault_code: str,
        message: str,
        mission_info: dict = None,
        room_metrics: list = None,
        snapshot: dict = None,
    ) -> dict:
        snap = snapshot if snapshot is not None else self.capture_snapshot()
        rec = self.diag.latch_fault(fault_code, message, ADDON_VERSION, mission_info, snap, room_metrics)
        self.error_state = self.diag.compact_error_summary(rec)
        self.logger.error(
            f"[FAULT_CAPTURED] code={fault_code} msg={message} "
            f"pose={self.error_state.get('pose')} quads={self.error_state.get('clearances')}"
        )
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

    def send_nav_goal(
        self,
        x: float,
        y: float,
        yaw: float = 0.0,
        has_yaw: bool = False,
        goal_id: str = None,
        line_start: tuple = None,
        via_points: list = None,
    ) -> dict:
        if not self.is_running():
            return {"success": False, "message": "Engage robot first"}
        self.nav_state = "navigating"
        payload = {"x": float(x), "y": float(y), "yaw": float(yaw), "has_yaw": bool(has_yaw)}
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

    def get_live_state(self, force: bool = False) -> dict:
        if not self.is_running():
            st = dict(self.latest_status)
            st["amcl"] = list(self.last_amcl)
            return {
                "status": st,
                "scan": [],
                "nav_state": "standby",
                "keepout_sync": {"ok": self.keepout_sync_ok, "message": self.keepout_sync_msg},
            }

        now = time.monotonic()
        if not force and self._state_cache_val is not None and (now - self._state_cache_ts) < 0.4:
            return self._state_cache_val

        try:
            d = self._http_json("GET", "/internal/state", timeout=2.5)
            st = d.get("status") or dict(self.latest_status)
            self.latest_status = st
            self.latest_scan = d.get("scan") or []
            if self.stack_mode == "mapping":
                self.nav_state = "mapping"
            else:
                self.nav_state = d.get("nav_state") or st.get("nav_state") or "idle"
            if st.get("amcl"):
                self.last_amcl = list(st["amcl"])
            if st.get("engaged"):
                self.last_activity_ts = now
            ks = d.get("keepout_sync") or {}
            if ks:
                self.keepout_sync_ok = bool(ks.get("ok"))
                self.keepout_sync_msg = ks.get("message") or self.keepout_sync_msg
            val = {
                "status": self.latest_status,
                "scan": self.latest_scan,
                "nav_state": self.nav_state,
                "keepout_sync": {"ok": self.keepout_sync_ok, "message": self.keepout_sync_msg},
            }
            self._state_cache_val = val
            self._state_cache_ts = now
            return val
        except Exception:
            return {
                "status": self.latest_status,
                "scan": self.latest_scan,
                "nav_state": self.nav_state,
                "keepout_sync": {"ok": self.keepout_sync_ok, "message": self.keepout_sync_msg},
            }

    def sync_keepout_mask(self) -> dict:
        with self.sync_lock:
            compiled = self.zones_mgr.compile_keepout_mask(self.meta, pgm_path=KEEPOUT_PGM, yaml_path=KEEPOUT_YAML)
            if not self.is_running():
                msg_txt = f"Standby ({compiled['enabled_keepouts']} active)"
                self.keepout_sync_ok = True
                self.keepout_sync_msg = msg_txt
                return {
                    "nav2_reload_ok": True,
                    "result": 0,
                    "enabled_keepouts": compiled["enabled_keepouts"],
                    "message": msg_txt,
                }
            res = self.call_driver("POST", "/internal/reload_keepout", {"yaml_path": KEEPOUT_YAML}, timeout=8.0)
            ok = bool(res.get("nav2_reload_ok"))
            result_code = int(res.get("result", -1))
            msg_txt = (
                f"KeepoutFilter synced ({compiled['enabled_keepouts']} active)"
                if ok
                else str(res.get("message") or f"load_map returned result={result_code}")
            )
            self.keepout_sync_ok = ok
            self.keepout_sync_msg = msg_txt
            self.logger.info(f"Keepout mask sync: ok={ok} result={result_code} ({msg_txt})")
            return {
                "nav2_reload_ok": ok,
                "result": result_code,
                "enabled_keepouts": compiled["enabled_keepouts"],
                "message": msg_txt,
            }


class CleanedAreaTracker:
    """Tracks cleaned world floor cells, actual path trajectory, and brush swatch overlay."""

    def __init__(self, meta: dict):
        self.lock = threading.Lock()
        self.w = int(meta.get("width", 160))
        self.h = int(meta.get("height", 160))
        self.res = float(meta.get("resolution", 0.05))
        origin = meta.get("origin") or [0.0, 0.0, 0.0]
        self.ox = float(origin[0])
        self.oy = float(origin[1])
        self.grid = np.zeros((self.h, self.w), dtype=bool)
        self._committed_grid = np.zeros((self.h, self.w), dtype=bool)
        self.version = 0
        self.actual_path = []
        self._path_meta = []
        self._last_fix_seq = None
        self._last_fix_idx = 0
        self._last_fix_tf = None
        self._last_stamp_pose = None
        self._stamp_offsets = [
            (lx, ly)
            for lx in (0.055, 0.095, 0.135, 0.160)
            for ly in (-0.140, -0.100, -0.060, -0.020, 0.020, 0.060, 0.100, 0.140)
        ]

    @staticmethod
    def _wrap_angle(a: float) -> float:
        return (a + math.pi) % (2.0 * math.pi) - math.pi

    def _w2rc(self, wx: float, wy: float) -> tuple:
        c = int(round((wx - self.ox) / self.res))
        r = self.h - 1 - int(round((wy - self.oy) / self.res))
        return (r, c)

    def _paint_brush_at(self, grid: np.ndarray, x: float, y: float, th: float) -> bool:
        ct, st = math.cos(th), math.sin(th)
        h, w = self.h, self.w
        changed = False
        for lx, ly in self._stamp_offsets:
            wx = x + lx * ct - ly * st
            wy = y + lx * st + ly * ct
            r, c = self._w2rc(wx, wy)
            if 0 <= r < h and 0 <= c < w and not grid[r, c]:
                grid[r, c] = True
                changed = True
        return changed

    def _paint_brush_segment(
        self,
        grid: np.ndarray,
        x0: float,
        y0: float,
        th0: float,
        x1: float,
        y1: float,
        th1: float,
    ) -> bool:
        dist = math.hypot(x1 - x0, y1 - y0)
        dth = self._wrap_angle(th1 - th0)
        steps = max(1, int(math.ceil(dist / 0.04)), int(math.ceil(abs(dth) / 0.20)))
        changed = False
        for k in range(steps + 1):
            t = k / float(steps)
            if self._paint_brush_at(grid, x0 + t * (x1 - x0), y0 + t * (y1 - y0), self._wrap_angle(th0 + t * dth)):
                changed = True
        return changed

    def _paint_tail_onto(self, grid: np.ndarray, start_idx: int) -> bool:
        changed = False
        for j in range(max(0, start_idx), len(self.actual_path)):
            if self.actual_path[j][2] != 1:
                continue
            th_j = float(self._path_meta[j][3]) if len(self._path_meta[j]) >= 4 else 0.0
            px_j, py_j = self.actual_path[j][0], self.actual_path[j][1]
            if j > 0 and self.actual_path[j - 1][2] == 1:
                px_p, py_p = self.actual_path[j - 1][0], self.actual_path[j - 1][1]
                th_p = float(self._path_meta[j - 1][3]) if len(self._path_meta[j - 1]) >= 4 else th_j
                if self._paint_brush_segment(grid, px_p, py_p, th_p, px_j, py_j, th_j):
                    changed = True
            else:
                if self._paint_brush_at(grid, px_j, py_j, th_j):
                    changed = True
        return changed

    def stamp_pose(self, x: float, y: float, th: float):
        x_f, y_f, th_f = float(x), float(y), float(th)
        with self.lock:
            prev = self._last_stamp_pose
            if prev is not None and math.hypot(x_f - prev[0], y_f - prev[1]) <= 0.80:
                changed = self._paint_brush_segment(self.grid, prev[0], prev[1], prev[2], x_f, y_f, th_f)
            else:
                changed = self._paint_brush_at(self.grid, x_f, y_f, th_f)
            self._last_stamp_pose = (x_f, y_f, th_f)
            if changed:
                self.version += 1

    def record_pose(
        self,
        x: float,
        y: float,
        cleaning: bool,
        odom: list = None,
        tf_map_odom: list = None,
        pose_fix_seq: int = None,
        th: float = None,
    ):
        px_f, py_f = float(x), float(y)
        px, py = round(px_f, 3), round(py_f, 3)
        c_flag = 1 if cleaning else 0
        ox = float(odom[0]) if (odom and len(odom) >= 2) else None
        oy = float(odom[1]) if (odom and len(odom) >= 2) else None
        tf_t = tuple(float(v) for v in tf_map_odom[:3]) if (tf_map_odom and len(tf_map_odom) >= 3) else None
        with self.lock:
            if th is not None:
                cur_th = self._wrap_angle(float(th))
            elif self.actual_path and math.hypot(px - self.actual_path[-1][0], py - self.actual_path[-1][1]) >= 0.01:
                cur_th = math.atan2(py - self.actual_path[-1][1], px - self.actual_path[-1][0])
            elif self._path_meta:
                cur_th = float(self._path_meta[-1][3])
            else:
                cur_th = 0.0

            if pose_fix_seq is not None:
                seq = int(pose_fix_seq)
                if self._last_fix_seq is None:
                    if not self.actual_path:
                        self.actual_path.append([px, py, c_flag])
                        self._path_meta.append([ox, oy, 0.0, cur_th])
                        if cleaning:
                            p_chg = self._paint_brush_at(self.grid, px_f, py_f, cur_th)
                            self._committed_grid = self.grid.copy()
                            self._last_stamp_pose = (px_f, py_f, cur_th)
                            if p_chg:
                                self.version += 1
                    self._last_fix_seq = seq
                    self._last_fix_idx = max(0, len(self.actual_path) - 1)
                    self._last_fix_tf = tf_t
                    return
                if seq > self._last_fix_seq:
                    i0 = min(self._last_fix_idx, len(self.actual_path) - 1) if self.actual_path else 0
                    if self._last_fix_tf is not None and ox is not None and oy is not None and self.actual_path:
                        tx0, ty0, tyaw0 = self._last_fix_tf
                        c0, s0 = math.cos(tyaw0), math.sin(tyaw0)
                        raw_x = tx0 + c0 * ox - s0 * oy
                        raw_y = ty0 + s0 * ox + c0 * oy
                        dx = px_f - raw_x
                        dy = py_f - raw_y
                        dyaw = self._wrap_angle(tf_t[2] - tyaw0) if tf_t is not None else 0.0
                        n = len(self.actual_path)
                        if (math.hypot(dx, dy) >= 0.004 or abs(dyaw) >= 0.01) and n > i0 + 1:
                            s0_arc = self._path_meta[i0][2]
                            tail_step = math.hypot(raw_x - self.actual_path[-1][0], raw_y - self.actual_path[-1][1])
                            total_s = (self._path_meta[-1][2] - s0_arc) + tail_step
                            for j in range(i0 + 1, n):
                                u = (
                                    (self._path_meta[j][2] - s0_arc) / total_s
                                    if total_s > 1e-4
                                    else ((j - i0) / float(n - i0))
                                )
                                u = max(0.0, min(1.0, u))
                                self.actual_path[j][0] = round(self.actual_path[j][0] + u * dx, 3)
                                self.actual_path[j][1] = round(self.actual_path[j][1] + u * dy, 3)
                                self._path_meta[j][3] = self._wrap_angle(self._path_meta[j][3] + u * dyaw)
                    if not self.actual_path:
                        self.actual_path.append([px, py, c_flag])
                        self._path_meta.append([ox, oy, 0.0, cur_th])
                    else:
                        lx, ly, lc = self.actual_path[-1]
                        step_d = math.hypot(px - lx, py - ly)
                        if step_d >= 0.02 or lc != c_flag:
                            self.actual_path.append([px, py, c_flag])
                            self._path_meta.append([ox, oy, self._path_meta[-1][2] + step_d, cur_th])
                        else:
                            self.actual_path[-1][0] = px
                            self.actual_path[-1][1] = py
                            self._path_meta[-1][0] = ox
                            self._path_meta[-1][1] = oy
                            self._path_meta[-1][3] = cur_th
                    new_grid = self._committed_grid.copy()
                    self._paint_tail_onto(new_grid, i0)
                    mask_changed = not np.array_equal(new_grid, self.grid)
                    self._committed_grid = new_grid.copy()
                    self.grid = new_grid
                    if mask_changed:
                        self.version += 1
                    self._last_fix_seq = seq
                    self._last_fix_idx = len(self.actual_path) - 1
                    if tf_t is not None:
                        self._last_fix_tf = tf_t
                    self._last_stamp_pose = (px_f, py_f, cur_th) if cleaning else None
                    return

            prev_clean_pose = None
            if cleaning:
                if self._last_stamp_pose is not None and math.hypot(px_f - self._last_stamp_pose[0], py_f - self._last_stamp_pose[1]) <= 0.80:
                    prev_clean_pose = self._last_stamp_pose
                elif self.actual_path and self.actual_path[-1][2] == 1:
                    p_th = float(self._path_meta[-1][3]) if self._path_meta else cur_th
                    if math.hypot(px_f - self.actual_path[-1][0], py_f - self.actual_path[-1][1]) <= 0.80:
                        prev_clean_pose = (self.actual_path[-1][0], self.actual_path[-1][1], p_th)

            if not self.actual_path:
                self.actual_path.append([px, py, c_flag])
                self._path_meta.append([ox, oy, 0.0, cur_th])
            else:
                lx, ly, lc = self.actual_path[-1]
                prev_th = float(self._path_meta[-1][3]) if self._path_meta else cur_th
                step_d = math.hypot(px - lx, py - ly)
                if step_d >= 0.05 or lc != c_flag or (cleaning and abs(self._wrap_angle(cur_th - prev_th)) >= 0.25):
                    self.actual_path.append([px, py, c_flag])
                    self._path_meta.append([ox, oy, self._path_meta[-1][2] + step_d, cur_th])

            if cleaning:
                if prev_clean_pose is not None:
                    p_chg = self._paint_brush_segment(
                        self.grid,
                        prev_clean_pose[0],
                        prev_clean_pose[1],
                        prev_clean_pose[2],
                        px_f,
                        py_f,
                        cur_th,
                    )
                else:
                    p_chg = self._paint_brush_at(self.grid, px_f, py_f, cur_th)
                self._last_stamp_pose = (px_f, py_f, cur_th)
                if p_chg:
                    self.version += 1
            else:
                self._last_stamp_pose = None

    def render_png(self) -> bytes:
        with self.lock:
            rgba = np.zeros((self.h, self.w, 4), dtype=np.uint8)
            rgba[self.grid] = [34, 197, 94, 96]
        buf = io.BytesIO()
        Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
        return buf.getvalue()

    def get_actual_path(self) -> list:
        with self.lock:
            return [[p[0], p[1], p[2]] for p in self.actual_path]

    def is_brush_ahead_cleaned(
        self, x: float, y: float, th: float, lookahead_m: float = 0.55, goal_xy: tuple = None, min_ratio: float = 0.95
    ) -> bool:
        if goal_xy is not None:
            dx = goal_xy[0] - x
            dy = goal_xy[1] - y
            if math.hypot(dx, dy) >= 0.20:
                th = math.atan2(dy, dx)
        ct, st = math.cos(th), math.sin(th)
        steps = max(2, int(round(lookahead_m / 0.05)))
        total = 0
        cleaned = 0
        for i in range(steps + 1):
            lx = 0.08 + i * 0.05
            for ly in (-0.12, 0.0, 0.12):
                wx = x + lx * ct - ly * st
                wy = y + lx * st + ly * ct
                r, c = self._w2rc(wx, wy)
                if 0 <= r < self.h and 0 <= c < self.w:
                    total += 1
                    if self.grid[r, c]:
                        cleaned += 1
        return total >= 6 and (cleaned / float(total)) >= float(min_ratio)

    def cleaned_run_ahead_m(
        self, x: float, y: float, th: float, max_m: float = 2.2, goal_xy: tuple = None
    ) -> float:
        """Return continuous already-cleaned distance ahead along goal vector or heading."""
        if goal_xy is not None:
            dx, dy = float(goal_xy[0]) - x, float(goal_xy[1]) - y
            d_goal = math.hypot(dx, dy)
            if d_goal < 0.20:
                return 0.0
            tx, ty = dx / d_goal, dy / d_goal
            limit = min(float(max_m), d_goal)
        else:
            tx, ty = math.cos(th), math.sin(th)
            limit = float(max_m)
        if limit < 0.20:
            return 0.0
        nx, ny = -ty, tx
        steps = int(math.floor((limit - 0.10) / 0.05)) + 1
        if steps < 2:
            return 0.0
        uncleaned_streak = 0
        last_clean_s = 0.0
        for i in range(steps):
            s = 0.10 + i * 0.05
            bx, by = x + s * tx, y + s * ty
            tot = 0
            cln = 0
            for lat in (-0.12, 0.0, 0.12):
                r, c = self._w2rc(bx + lat * nx, by + lat * ny)
                if 0 <= r < self.h and 0 <= c < self.w:
                    tot += 1
                    if self.grid[r, c]:
                        cln += 1
            if tot >= 2 and cln == tot:
                uncleaned_streak = 0
                last_clean_s = s
            else:
                uncleaned_streak += 1
                if uncleaned_streak >= 1:
                    break
        return last_clean_s

    def is_segment_cleaned(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        dist = math.hypot(x1 - x0, y1 - y0)
        if dist < 1.60:
            return False
        tx, ty = (x1 - x0) / dist, (y1 - y0) / dist
        nx, ny = -ty, tx
        steps = max(3, int(round(dist / 0.05)))
        total = 0
        cleaned = 0
        for i in range(steps + 1):
            s = (i / float(steps)) * dist
            bx, by = x0 + s * tx, y0 + s * ty
            for lat in (-0.12, 0.0, 0.12):
                r, c = self._w2rc(bx + lat * nx, by + lat * ny)
                if 0 <= r < self.h and 0 <= c < self.w:
                    total += 1
                    if self.grid[r, c]:
                        cleaned += 1
        return total >= 12 and (cleaned / float(total)) >= 0.95

    def cleaned_area_m2(self) -> float:
        return round(int(np.count_nonzero(self.grid)) * self.res * self.res, 2)


class CleanMissionRunner:
    """Executes multi-room boustrophedon cleaning missions using onboard smooth path following."""

    def __init__(self, mgr: Nav2Manager):
        self.mgr = mgr
        self.lock = threading.Lock()
        self.cancel_ev = threading.Event()
        self.thread = None
        self.state = "idle"
        self.active_zones = []
        self.wp_index = 0
        self.wp_total = 0
        self.message = "Idle"
        self._motors_desired_on = False
        self._motors_last_change_ts = 0.0
        self._cleaned_streak_ts = 0.0
        self._cleaned_streak_xy = None
        self._eco_off_s = 0.0
        self._eco_off_since = None
        self._motor_zero_since = 0.0
        self.active_tracker = None
        self.completed_zones = set()
        self.active_zone_id = None
        self.active_phase = ""
        self.phase_wp_seq = 0

    def get_status(self) -> dict:
        with self.lock:
            tr = self.active_tracker
            return {
                "state": self.state,
                "active_zones": list(self.active_zones),
                "wp_index": self.wp_index,
                "wp_total": self.wp_total,
                "message": self.message,
                "completed_zones": sorted(self.completed_zones),
                "active_zone_id": self.active_zone_id,
                "active_phase": self.active_phase,
                "phase_wp_seq": self.phase_wp_seq,
                "cleaned_version": tr.version if tr else 0,
                "cleaned_area_m2": tr.cleaned_area_m2() if tr else 0.0,
                "actual_path": tr.get_actual_path() if tr else [],
            }

    def cancel(self):
        self.cancel_ev.set()
        self.mgr.cancel_nav()
        with self.lock:
            if self.state == "running":
                self.state = "stopping"
                self.message = "Stopping clean mission..."
        if self.mgr.mqtt_bridge:
            self.mgr.mqtt_bridge.publish_state()

    def start(self, zone_ids=None, vacuum: bool = True, brush: bool = True, dock_after: bool = True) -> dict:
        with self.lock:
            if self.thread and self.thread.is_alive():
                return {"success": False, "message": "Cleaning mission already running"}

        sync_info = self.mgr.sync_keepout_mask()
        all_zones = self.mgr.zones_mgr.get_all()["cleaning_zones"]
        if zone_ids:
            wanted = set(zone_ids)
            selected = [z for z in all_zones if z["id"] in wanted]
        else:
            selected = list(all_zones)

        if not selected:
            return {"success": False, "message": "No matching cleaning zones selected"}

        self._clear_ephemeral_live_env()

        amcl = self.mgr.last_amcl or [0.0, 0.0, 0.0]
        plan = plan_coverage(
            selected,
            self.mgr.meta,
            map_pgm=MAP_PGM,
            keepout_pgm=KEEPOUT_PGM,
            start_xy=(float(amcl[0]), float(amcl[1])),
            display_pgm=MAP_DISPLAY_PGM,
            all_zones=all_zones,
        )
        self.mgr.last_preview = plan
        zone_plans = plan.get("zone_plans") or []
        total_wps = sum(
            len(zp.get("stripe_waypoints", []))
            + sum(len(fl) for fl in (zp.get("furniture_edge_waypoints") or []))
            + len(zp.get("edge_waypoints") or [])
            for zp in zone_plans
        )
        if total_wps == 0:
            return {"success": False, "message": "No reachable cleanable cells in selected zones"}

        if self.mgr.error_state:
            self.mgr.clear_error()

        with self.lock:
            self.cancel_ev.clear()
            self.state = "running"
            self.active_zones = [zp["zone_name"] for zp in zone_plans]
            self.wp_index = 0
            self.wp_total = total_wps
            self.message = f"Starting clean ({len(zone_plans)} zone(s), {total_wps} steps)"
            self.thread = threading.Thread(
                target=self._run,
                args=(zone_plans, bool(vacuum), bool(brush), bool(dock_after)),
                daemon=True,
            )
            self.thread.start()
        if self.mgr.mqtt_bridge:
            self.mgr.mqtt_bridge.publish_state()
        return {"success": True, "message": self.message, "stats": plan["stats"], "keepout_sync": sync_info}

    def _record_tracker_from_status(self, tracker: CleanedAreaTracker, s: dict, cleaning_now: bool):
        pose = (s or {}).get("amcl") or (s or {}).get("odom")
        if tracker is not None and pose and len(pose) >= 3:
            tracker.record_pose(
                float(pose[0]),
                float(pose[1]),
                cleaning_now,
                odom=s.get("odom"),
                tf_map_odom=s.get("tf_map_odom"),
                pose_fix_seq=s.get("pose_fix_seq"),
                th=float(pose[2]),
            )

    def _wait_nav_done(
        self,
        timeout_s: float = 65.0,
        tracker: CleanedAreaTracker = None,
        allow_eco: bool = False,
        vacuum: bool = True,
        brush: bool = True,
        goal_xy: tuple = None,
        max_progress_ext_s: float = 180.0,
    ) -> str:
        time.sleep(0.25)
        start_ts = time.monotonic()
        deadline = start_ts + timeout_s
        hard_deadline = start_ts + timeout_s + max(0.0, float(max_progress_ext_s))
        last_prog_xy = None
        last_prog_ts = start_ts
        while True:
            now_loop = time.monotonic()
            if now_loop >= deadline:
                if (goal_xy is not None) and (deadline < hard_deadline) and ((now_loop - last_prog_ts) < 15.0):
                    deadline = min(hard_deadline, now_loop + 15.0)
                else:
                    if hasattr(self.mgr, "cancel_nav"):
                        self.mgr.cancel_nav()
                    return "timeout"
            if self.cancel_ev.is_set():
                return "cancelled"
            live = self.mgr.get_live_state(force=True)
            s = live["status"]
            if not s.get("engaged") or s.get("wheel_drops"):
                return "fault"
            pose = s.get("amcl") or s.get("odom")
            if pose and len(pose) >= 2:
                _px, _py = float(pose[0]), float(pose[1])
                if last_prog_xy is None:
                    last_prog_xy = (_px, _py)
                    last_prog_ts = time.monotonic()
                elif math.hypot(_px - last_prog_xy[0], _py - last_prog_xy[1]) >= 0.20:
                    last_prog_xy = (_px, _py)
                    last_prog_ts = time.monotonic()
            if self._motors_desired_on and (vacuum or brush):
                self._check_rearm_clean_motors(s, vacuum, brush, at_wp_start=False)
            if tracker is not None and pose and len(pose) >= 3:
                px, py, pth = float(pose[0]), float(pose[1]), float(pose[2])
                if vacuum or brush:
                    cleaning_now = int(s.get("vac_rpm") or 0) >= 300 or int(s.get("brush_rpm") or 0) >= 100
                else:
                    cleaning_now = bool(allow_eco)
                tracker.record_pose(
                    px,
                    py,
                    cleaning_now,
                    odom=s.get("odom"),
                    tf_map_odom=s.get("tf_map_odom"),
                    pose_fix_seq=s.get("pose_fix_seq"),
                    th=pth,
                )
                if allow_eco and (vacuum or brush):
                    ahead_clean = tracker.is_brush_ahead_cleaned(
                        px, py, pth, lookahead_m=0.55, goal_xy=goal_xy
                    )
                    now_m = time.monotonic()
                    if not ahead_clean:
                        self._cleaned_streak_ts = 0.0
                        self._cleaned_streak_xy = None
                        if not self._motors_desired_on:
                            self._set_clean_motors(True, vacuum, brush, reason="approaching uncleaned floor")
                    elif self._motors_desired_on:
                        dist_goal = math.hypot(goal_xy[0] - px, goal_xy[1] - py) if goal_xy else 9.9
                        cleaned_span = (
                            tracker.cleaned_run_ahead_m(px, py, pth, max_m=2.0, goal_xy=goal_xy)
                            if dist_goal >= 1.60
                            else 0.0
                        )
                        if cleaned_span < 1.60 or dist_goal < 1.60:
                            self._cleaned_streak_ts = 0.0
                            self._cleaned_streak_xy = None
                        else:
                            if self._cleaned_streak_ts == 0.0 or self._cleaned_streak_xy is None:
                                self._cleaned_streak_ts = now_m
                                self._cleaned_streak_xy = (px, py)
                            moved_m = math.hypot(px - self._cleaned_streak_xy[0], py - self._cleaned_streak_xy[1])
                            if (now_m - self._cleaned_streak_ts) >= 4.0 and moved_m >= 0.50:
                                self._set_clean_motors(False, vacuum, brush, reason="traversing already-cleaned floor")
            st = str(live["nav_state"])
            if st.startswith("done:") or st == "cancelled":
                return st
            time.sleep(0.25)
        return "timeout"

    def _ensure_engaged(self, max_tries: int = 3, keep_stack_on_fail: bool = False) -> bool:
        live = self.mgr.get_live_state(force=True)
        if live["status"].get("engaged"):
            return True
        for attempt in range(1, max_tries + 1):
            if self.cancel_ev.is_set() or self.mgr.latest_status.get("wheel_drops"):
                return False
            self._set_msg(f"Starting Nav2 & engaging robot (attempt {attempt}/{max_tries})...")
            r = self.mgr.engage(keep_stack_on_fail=keep_stack_on_fail)
            if r.get("success") and self.mgr.get_live_state(force=True)["status"].get("engaged"):
                return True
            if self.cancel_ev.wait(timeout=2.0):
                return False
        return bool(self.mgr.get_live_state(force=True)["status"].get("engaged"))

    def _recover_disconnect(
        self,
        context: str,
        rearm_clean: bool = False,
        vacuum: bool = True,
        brush: bool = True,
        profile: str = None,
    ) -> bool:
        """Re-engage and restore motion profile / cleaning motors after a transient TCP disconnect."""
        if self.cancel_ev.is_set() or self.mgr.latest_status.get("wheel_drops"):
            return False
        pre_amcl = self.mgr.latest_status.get("amcl") or self.mgr.last_amcl
        pre_xy = (float(pre_amcl[0]), float(pre_amcl[1])) if (isinstance(pre_amcl, (list, tuple)) and len(pre_amcl) >= 2) else None
        self.mgr.get_logger().warning(
            f"[RECOVER_DISCONNECT] Transient bridge disconnect during {context} — re-engaging..."
        )
        if self.cancel_ev.wait(timeout=1.0):
            return False
        if not self._ensure_engaged(max_tries=5, keep_stack_on_fail=True):
            return False
        live_st = self.mgr.get_live_state(force=True)["status"]
        if int(live_st.get("ext_pwr") or 0) == 1 or bool(live_st.get("wheel_drops")):
            self.mgr.get_logger().warning(
                "[RECOVER_DISCONNECT] Robot is back on dock (ext_pwr=1) / wheel drop after disconnect — aborting mission cleanly instead of resuming"
            )
            self._set_clean_motors(False, vacuum, brush, reason=f"abort {context} on dock", force=True)
            self.mgr.disengage()
            return False
        new_amcl = live_st.get("amcl")
        if pre_xy is not None and isinstance(new_amcl, (list, tuple)) and len(new_amcl) >= 2:
            jump_m = math.hypot(float(new_amcl[0]) - pre_xy[0], float(new_amcl[1]) - pre_xy[1])
            if jump_m > 1.0:
                self.mgr.get_logger().warning(
                    f"[RECOVER_DISCONNECT] Robot pose jumped {jump_m:.2f}m after disconnect (pre=({pre_xy[0]:.2f},{pre_xy[1]:.2f}) -> new=({float(new_amcl[0]):.2f},{float(new_amcl[1]):.2f})) — aborting mission cleanly instead of resuming"
                )
                self._set_clean_motors(False, vacuum, brush, reason=f"abort {context} moved", force=True)
                self.mgr.disengage()
                return False
        if profile:
            try:
                self.mgr.call_driver("POST", "/internal/profile", {"profile": profile}, timeout=5.0)
            except Exception:
                pass
        try:
            self.mgr.call_driver("POST", "/internal/relocalize", {"force_global": False}, timeout=10.0)
        except Exception:
            pass
        if rearm_clean:
            self._set_clean_motors(True, vacuum, brush, reason=f"resume {context}", force=True)
        return True

    def _ensure_clean_motors(self, vacuum: bool, brush: bool, force: bool = False):
        cur = self.mgr.get_live_state()["status"]
        if vacuum and (force or int(cur.get("vac_rpm", 0) or 0) < 300):
            self.mgr.call_driver("POST", "/internal/vacuum_on", timeout=8.0)
        if brush and (force or int(cur.get("brush_rpm", 0) or 0) < 100):
            self.mgr.call_driver("POST", "/internal/brush_on", timeout=8.0)

    def _check_rearm_clean_motors(self, cur: dict, vacuum: bool, brush: bool, at_wp_start: bool = False):
        """Ensure vacuum/brush stay running whenever desired ON (recover after WATCHDOG or transient stops)."""
        if not self._motors_desired_on or not (vacuum or brush):
            self._motor_zero_since = 0.0
            return
        vac_low = vacuum and int(cur.get("vac_rpm") or 0) < 300
        brush_low = brush and int(cur.get("brush_rpm") or 0) < 100
        if not (vac_low or brush_low):
            self._motor_zero_since = 0.0
            return
        now_r = time.monotonic()
        if (now_r - self._motors_last_change_ts) < 4.0:
            return
        if at_wp_start:
            self._ensure_clean_motors(vacuum, brush, force=True)
            self._motor_zero_since = now_r
            self.mgr.get_logger().warning(
                f"[CLEAN_ECO] Re-arming motors at waypoint start (vac={cur.get('vac_rpm')} brush={cur.get('brush_rpm')})"
            )
            return
        if self._motor_zero_since == 0.0:
            self._motor_zero_since = now_r
        elif (now_r - self._motor_zero_since) >= 4.0:
            self._ensure_clean_motors(vacuum, brush, force=True)
            self._motor_zero_since = now_r
            self.mgr.get_logger().warning(
                f"[CLEAN_ECO] Re-arming motors (telemetry dropped to vac={cur.get('vac_rpm')} brush={cur.get('brush_rpm')} while desired ON)"
            )

    def _set_clean_motors(self, want_on: bool, vacuum: bool, brush: bool, reason: str = "", force: bool = False):
        if not vacuum and not brush:
            return
        self._motor_zero_since = 0.0
        now = time.monotonic()
        if want_on:
            was_on = self._motors_desired_on
            self._ensure_clean_motors(vacuum, brush, force=(force or not was_on))
            if not was_on:
                if self._eco_off_since is not None:
                    self._eco_off_s += max(0.0, now - self._eco_off_since)
                    self._eco_off_since = None
                self._motors_desired_on = True
                self._motors_last_change_ts = now
                self._cleaned_streak_ts = 0.0
                self._cleaned_streak_xy = None
                self.mgr.get_logger().info(f"[CLEAN_ECO] Motors ON ({reason})")
        else:
            if not force and not self._motors_desired_on:
                return
            if not force and self._motors_last_change_ts > 0.0 and (now - self._motors_last_change_ts) < 15.0:
                return
            was_on = self._motors_desired_on
            try:
                if self.mgr.is_running():
                    self.mgr.call_driver("POST", "/internal/vacuum_off", timeout=6.0)
                    self.mgr.call_driver("POST", "/internal/brush_off", timeout=6.0)
            except Exception:
                pass
            if was_on or force:
                if self._eco_off_since is None:
                    self._eco_off_since = now
                self._motors_desired_on = False
                self._motors_last_change_ts = now
                self._cleaned_streak_ts = 0.0
                self._cleaned_streak_xy = None
                if was_on:
                    self.mgr.get_logger().info(f"[CLEAN_ECO] Motors OFF ({reason})")

    def _needs_recharge(self, cur: dict, leg_start_ts: float) -> tuple:
        """Check whether calibrated battery drops to 20% plus estimated return-to-dock budget (no duration cap)."""
        raw_fuel = float(cur.get("raw_fuel_pct") or 0.0)
        if "fuel_valid" in cur:
            fuel_valid = bool(cur.get("fuel_valid"))
        elif raw_fuel > 0.0:
            fuel_valid = True
        else:
            fuel_valid = cur.get("fuel_pct") is not None and float(cur.get("fuel_pct") or 0.0) > 0.0
        if not fuel_valid:
            return (False, "")
        fuel = float(cur.get("fuel_pct")) if cur.get("fuel_pct") is not None else calibrate_battery_pct(raw_fuel)
        amcl = cur.get("amcl") or [0.0, 0.0, 0.0]
        est_return_m = 1.35 * math.hypot(float(amcl[0]), float(amcl[1]))
        return_est_pct = min(12.0, max(3.0, 3.0 + 0.25 * est_return_m))
        threshold = 20.0 + return_est_pct
        if fuel <= threshold:
            raw_tag = f" (raw {raw_fuel:.0f}%)" if raw_fuel > 0.0 else ""
            return (True, f"fuel={fuel:.0f}%{raw_tag} <= {threshold:.0f}% (20%+{return_est_pct:.0f}% return est for ~{est_return_m:.0f}m)")
        return (False, "")

    def _recharge_and_resume(self, reason: str, target_pct: float = 80.0, max_wait_s: float = 9000.0) -> bool:
        """Dock, fast-charge in standby until target_pct (or complete), then undock to resume mission."""
        self.mgr.get_logger().warning(f"Starting automatic Recharge & Resume ({reason})")
        try:
            if self.mgr.is_running():
                self.mgr.call_driver("POST", "/internal/vacuum_off", timeout=6.0)
                self.mgr.call_driver("POST", "/internal/brush_off", timeout=6.0)
                self.mgr.call_driver("POST", "/internal/profile", {"profile": "transit"}, timeout=5.0)
        except Exception:
            pass
        self._set_msg(f"Recharging ({reason}) — returning to dock...")
        dr = self.mgr.dock_with_reconnect(context="recharge dock", cancel_ev=self.cancel_ev)
        if not dr.get("success"):
            self.mgr.get_logger().error(f"Recharge dock failed: {dr.get('message')}")
            return False
        self.mgr.disengage()

        with self.lock:
            self.state = "recharging"
            self.message = f"Recharging on dock (resuming at {target_pct:.0f}%)..."
        if self.mgr.mqtt_bridge:
            self.mgr.mqtt_bridge.publish_state()

        start_wait = time.monotonic()
        last_poll_ts = 0.0
        while not self.cancel_ev.is_set() and (time.monotonic() - start_wait) < max_wait_s:
            now_m = time.monotonic()
            if (now_m - last_poll_ts) >= 60.0 or last_poll_ts == 0.0:
                last_poll_ts = now_m
                _ha_press_button("button.neato_vacuum_update_status")
                for _ in range(3):
                    if self.cancel_ev.wait(timeout=1.0):
                        return False
                fuel_s = _ha_get_state("sensor.neato_vacuum_fuel_percent")
                chg_s = _ha_get_state("binary_sensor.neato_vacuum_charging_active")
                try:
                    raw_fuel = float(fuel_s)
                except (TypeError, ValueError):
                    raw_fuel = -1.0
                if raw_fuel > 0.0:
                    fuel = calibrate_battery_pct(raw_fuel)
                    self._set_msg(f"Recharging on dock ({fuel:.0f}% / {target_pct:.0f}%, raw {raw_fuel:.0f}%)...")
                    if fuel >= target_pct or (fuel >= max(70.0, target_pct - 5.0) and chg_s == "off" and (time.monotonic() - start_wait) >= 600.0):
                        break
            if self.cancel_ev.wait(timeout=1.0):
                return False

        if self.cancel_ev.is_set():
            return False

        with self.lock:
            self.state = "running"
            self.message = "Recharged — undocking to resume clean..."
        if not self._ensure_engaged(max_tries=3):
            return False
        if self.mgr.get_live_state(force=True)["status"].get("ext_pwr", 0) == 1:
            ur = self.mgr.call_driver("POST", "/internal/undock", timeout=35.0)
            if not ur.get("success"):
                self.mgr.get_logger().error(f"Resume undock failed: {ur.get('message')}")
                return False
        return True

    def _maybe_recharge(
        self,
        cur: dict,
        leg_start_ts: float,
        dock_after: bool,
        room_metrics: list,
        vacuum: bool,
        brush: bool,
        seg_kind: str = None,
        seg_label: str = None,
    ) -> tuple:
        """If recharge is needed and dock_after is enabled, cleanly close segment, recharge, and resume."""
        if not dock_after:
            return ("ok", leg_start_ts, False)
        need, reason = self._needs_recharge(cur, leg_start_ts)
        if not need:
            return ("ok", leg_start_ts, False)
        if seg_kind is not None and self.mgr.is_running():
            sr = self.mgr.call_driver("POST", "/internal/diagnostics/segment_end", {}, timeout=5.0)
            if sr.get("motion"):
                room_metrics.append(sr["motion"])
        ok = self._recharge_and_resume(reason)
        if self.cancel_ev.is_set():
            return ("cancelled", leg_start_ts, False)
        if not ok:
            return ("error", reason, False)
        self.mgr.call_driver("POST", "/internal/profile", {"profile": "transit"}, timeout=5.0)
        self._motors_desired_on = False
        self._eco_off_since = None
        if seg_kind is not None:
            self.mgr.call_driver(
                "POST",
                "/internal/diagnostics/segment_start",
                {"kind": seg_kind, "label": seg_label or ""},
                timeout=4.0,
            )
        return ("ok", time.monotonic(), True)

    def _transit_timeout_for(self, tx: float, ty: float, floor_s: float = 120.0) -> float:
        """Compute transit timeout scaled by distance from current pose to target."""
        try:
            cur = self.mgr.get_live_state().get("status") or {}
            c_pose = cur.get("amcl") or cur.get("odom") or [0.0, 0.0, 0.0]
            dist = math.hypot(float(tx) - float(c_pose[0]), float(ty) - float(c_pose[1]))
        except Exception:
            dist = 0.0
        return max(float(floor_s), min(420.0, dist * 20.0 + 90.0))

    def _resume_to_waypoint(
        self,
        tx: float,
        ty: float,
        tyaw: float,
        zname: str,
        tracker: CleanedAreaTracker,
        vacuum: bool,
        brush: bool,
        restore_profile: str = "clean",
    ) -> str:
        """Transit in motors-off transit profile back to the paused zone waypoint after recharging."""
        self.mgr.call_driver("POST", "/internal/profile", {"profile": "transit"}, timeout=5.0)
        self._set_clean_motors(False, vacuum, brush, reason=f"resume transit to {zname}", force=True)
        self._set_msg(f"Resuming — transiting back to {zname}...")
        for attempt in range(2):
            if self.cancel_ev.is_set():
                return "cancelled"
            t_out = self._transit_timeout_for(tx, ty, floor_s=120.0)
            self.mgr.send_nav_goal(tx, ty, tyaw, has_yaw=False, line_start=None)
            st = self._wait_nav_done(timeout_s=t_out, tracker=tracker, allow_eco=False)
            if st == "cancelled" or self.cancel_ev.is_set():
                return "cancelled"
            if st == "fault":
                if attempt == 0 and self._recover_disconnect(f"resuming {zname}", profile="transit"):
                    continue
                return "fault"
            break
        if self.mgr.is_running():
            self.mgr.call_driver("POST", "/internal/profile", {"profile": restore_profile}, timeout=5.0)
        return "ok"

    def _clear_ephemeral_live_env(self):
        """Clear any ephemeral live map state so runs never inherit prior-run overlays."""
        try:
            if self.mgr.is_running():
                self.mgr.call_driver("POST", "/internal/live_env/reset", {}, timeout=5.0)
        except Exception:
            pass
        for p in (LIVE_ENV_DELTA, LIVE_ENV_PGM, LIVE_ENV_YAML):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass

    def _recompute_total_steps(
        self, step_done: int, zone_plans: list, z_idx: int,
        rem_edge: int = 0, floops: list = None, stripes: list = None,
    ) -> int:
        fl_cnt = sum(len(fl_i) for fl_i in (floops or []))
        st_cnt = len(stripes or [])
        later_cnt = sum(
            len(z2.get("stripe_waypoints", []))
            + sum(len(fl2) for fl2 in (z2.get("furniture_edge_waypoints") or []))
            + len(z2.get("edge_waypoints") or [])
            for z2 in zone_plans[z_idx + 1 :]
        )
        return max(1, step_done + rem_edge + fl_cnt + st_cnt + later_cnt)

    def _maybe_replan_furniture_live(
        self, zid: str, zname: str, cur_env_ver: int, planned_env_ver: int,
        c_xy: tuple, tracker, zone_plans: list, z_idx: int, step_done: int,
    ):
        """Replan furniture edging loops and stripes greedily when the live map updates."""
        new_zp = self._replan_single_zone(zid, c_xy)
        if not new_zp:
            return None, None, cur_env_ver
        raw_floops = new_zp.get("furniture_edge_waypoints") or []
        new_floops = filter_uncleaned_furniture_loops(raw_floops, tracker, c_xy)
        new_stripes = new_zp.get("stripe_waypoints") or []
        self._update_zone_preview_and_total(zone_plans, z_idx, new_zp)
        with self.lock:
            self.wp_total = self._recompute_total_steps(
                step_done, zone_plans, z_idx, floops=new_floops, stripes=new_stripes
            )
        self.mgr.get_logger().info(
            f"[LIVE_REMAP_REPLAN] Mid-furniture greedy replan for {zname} "
            f"(env_v={cur_env_ver}, prev_v={planned_env_ver}, floops={len(new_floops)}, stripes={len(new_stripes)})"
        )
        return new_floops, new_stripes, cur_env_ver

    def _maybe_replan_stripes_live(
        self, zid: str, zname: str, cur_env_ver: int, planned_env_ver: int,
        c_xy: tuple, tracker, zone_plans: list, z_idx: int, step_done: int,
    ):
        """Replan remaining stripes and any newly exposed uncleaned furniture edges."""
        new_zp = self._replan_single_zone(zid, c_xy)
        if not new_zp:
            return None, [], cur_env_ver
        raw_stripes = new_zp.get("stripe_waypoints") or []
        rem_stripes = filter_uncleaned_stripes(raw_stripes, tracker, c_xy)
        raw_floops = new_zp.get("furniture_edge_waypoints") or []
        new_floops = filter_uncleaned_furniture_loops(raw_floops, tracker, c_xy, cleaned_thresh=0.55)
        self._update_zone_preview_and_total(zone_plans, z_idx, new_zp)
        with self.lock:
            self.wp_total = self._recompute_total_steps(
                step_done, zone_plans, z_idx, floops=new_floops, stripes=rem_stripes
            )
        self.mgr.get_logger().info(
            f"[LIVE_REMAP_REPLAN] Mid-sweep greedy replan for {zname} "
            f"(env_v={cur_env_ver}, prev_v={planned_env_ver}, rem_stripes={len(rem_stripes)}, new_floops={len(new_floops)})"
        )
        return rem_stripes, new_floops, cur_env_ver

    def _run_quick_edge_loops(
        self, floops: list, zname: str, tracker: CleanedAreaTracker, vacuum: bool, brush: bool
    ):
        """Run a concise edging pass over newly exposed uncleaned furniture loops during sweeps."""
        self.mgr.call_driver("POST", "/internal/profile", {"profile": "edge"}, timeout=5.0)
        try:
            for fl in floops:
                for wpt in fl:
                    if self.cancel_ev.is_set():
                        return
                    act = wpt.get("action")
                    if act == "rotate":
                        self.mgr.call_driver("POST", "/internal/rotate", {"yaw": wpt["yaw"], "wait_scan": True}, timeout=28.0)
                        continue
                    if act == "reverse":
                        self.mgr.call_driver(
                            "POST", "/internal/move",
                            {"dist_m": -abs(float(wpt.get("dist_m", 0.10))), "speed_mps": 0.06, "stop_on_ir_falloff": bool(wpt.get("stop_on_ir_falloff", False))},
                            timeout=15.0,
                        )
                        continue
                    if self._waypoint_blocked_by_live_env(wpt, clearance_m=0.15):
                        continue
                    self.mgr.send_nav_goal(wpt["x"], wpt["y"], wpt["yaw"], has_yaw=False)
                    self._wait_nav_done(
                        timeout_s=90.0, tracker=tracker, allow_eco=True,
                        vacuum=vacuum, brush=brush, goal_xy=(wpt["x"], wpt["y"]),
                    )
        finally:
            if self.mgr.is_running():
                self.mgr.call_driver("POST", "/internal/profile", {"profile": "clean"}, timeout=5.0)

    def _replan_single_zone(self, zid: str, cur_xy: tuple):
        """Re-run coverage_planner on a single zone using the latest live furniture overlay."""
        try:
            all_z = self.mgr.zones_mgr.get_all().get("cleaning_zones") or []
            target = [z for z in all_z if z.get("id") == zid]
            if not target:
                return None
            plan = plan_coverage(
                target,
                self.mgr.meta,
                map_pgm=MAP_PGM,
                keepout_pgm=KEEPOUT_PGM,
                start_xy=(float(cur_xy[0]), float(cur_xy[1])),
                display_pgm=MAP_DISPLAY_PGM,
                live_env_pgm=LIVE_ENV_PGM,
                all_zones=all_z,
            )
            zps = plan.get("zone_plans") or []
            if zps:
                zp = zps[0]
                zp["_segments"] = [
                    seg for seg in (plan.get("segments") or [])
                    if len(seg) >= 4 and seg[3] == zid
                ]
                return zp
            return None
        except Exception as exc:
            self.mgr.get_logger().warning(f"Live zone replan failed ({zid}): {exc}")
            return None

    def _update_zone_preview_and_total(self, zone_plans: list, z_idx: int, new_zp: dict, ring_override: list = None):
        if ring_override is not None:
            new_zp["edge_waypoints"] = list(ring_override)
        zone_plans[z_idx] = new_zp
        lp = self.mgr.last_preview
        if isinstance(lp, dict) and isinstance(lp.get("zone_plans"), list) and len(lp["zone_plans"]) == len(zone_plans):
            lp["zone_plans"][z_idx] = new_zp
        if isinstance(lp, dict) and isinstance(lp.get("segments"), list):
            zid = new_zp.get("zone_id")
            if zid:
                edge_phs = ("edge", "edge_rev", "edge_reengage", "transit")
                old_segs = lp["segments"]
                new_segs = list(new_zp.get("_segments") or [])
                if ring_override is not None:
                    e_segs = []
                    if ring_override:
                        px, py = float(ring_override[0]["x"]), float(ring_override[0]["y"])
                        for wi in range(1, len(ring_override)):
                            wpt = ring_override[wi]
                            nx, ny = float(wpt["x"]), float(wpt["y"])
                            if math.hypot(nx - px, ny - py) > 0.01:
                                e_segs.append([[round(px, 3), round(py, 3)], [round(nx, 3), round(ny, 3)], str(wpt.get("phase") or "edge"), zid, wi])
                                px, py = nx, ny
                    rest_segs = [seg for seg in new_segs if len(seg) >= 3 and seg[2] not in edge_phs]
                    z_segs = e_segs + rest_segs
                elif self.active_phase in ("furniture", "stripe", "done"):
                    keep_e = [seg for seg in old_segs if len(seg) >= 4 and seg[3] == zid and seg[2] in edge_phs]
                    rest_segs = [seg for seg in new_segs if len(seg) >= 3 and seg[2] not in edge_phs]
                    z_segs = keep_e + rest_segs
                else:
                    z_segs = new_segs
                if z_segs or new_segs:
                    insert_at = next((i for i, seg in enumerate(old_segs) if len(seg) >= 4 and seg[3] == zid), len(old_segs))
                    updated = [seg for seg in old_segs[:insert_at] if not (len(seg) >= 4 and seg[3] == zid)]
                    updated.extend(z_segs)
                    updated.extend(seg for seg in old_segs[insert_at:] if not (len(seg) >= 4 and seg[3] == zid))
                    lp["segments"] = updated

    @staticmethod
    def _advance_after_skipped_corner(ring: list, target_idx: int) -> int:
        """Advance past coupled reverse/rotate/reengage steps of a skipped corner to the next wall drive waypoint."""
        nxt = target_idx + 1
        if target_idx < len(ring) and ring[target_idx].get("corner") in ("inside", "outside"):
            while nxt < len(ring) and (
                ring[nxt].get("action") in ("reverse", "rotate")
                or ring[nxt].get("phase") == "edge_reengage"
            ):
                nxt += 1
        return nxt

    @staticmethod
    def _merge_reengage_goal(ring: list, idx: int) -> tuple:
        """Merge contiguous edge_reengage drive waypoints into one continuous goal via_points list."""
        wp = ring[idx]
        if wp.get("phase") != "edge_reengage" or wp.get("action", "drive") != "drive":
            return idx, None
        j = idx
        while j < len(ring) and ring[j].get("phase") == "edge_reengage" and ring[j].get("action", "drive") == "drive":
            j += 1
        if j < len(ring) and ring[j].get("phase") == "edge" and ring[j].get("action", "drive") == "drive":
            return j, [(float(w["x"]), float(w["y"])) for w in ring[idx:j]]
        target_idx = j - 1
        via = [(float(w["x"]), float(w["y"])) for w in ring[idx:target_idx]] or None
        return target_idx, via

    def _waypoint_blocked_by_live_env(self, wp: dict, clearance_m: float = 0.18) -> bool:
        """True if wp lies within clearance_m of newly added obstacles in LIVE_ENV_PGM."""
        if not wp or not os.path.exists(LIVE_ENV_PGM) or not os.path.exists(MAP_PGM):
            return False
        try:
            with open(MAP_PGM, "rb") as _bfp:
                with Image.open(_bfp) as bim:
                    base_arr = np.array(bim.convert("L"))
            with open(LIVE_ENV_PGM, "rb") as _lfp:
                with Image.open(_lfp) as lim:
                    live_arr = np.array(lim.convert("L"))
            if base_arr.shape != live_arr.shape:
                return False
            added = (base_arr >= 230) & (live_arr < 100)
            if not np.any(added):
                return False
            h, w = added.shape
            res = float(self.mgr.meta["resolution"])
            ox, oy = float(self.mgr.meta["origin"][0]), float(self.mgr.meta["origin"][1])
            rad_cells = max(2, int(round(float(clearance_m) / max(1e-6, res))))
            rad2 = rad_cells * rad_cells
            col = int(round((float(wp["x"]) - ox) / res))
            row = (h - 1) - int(round((float(wp["y"]) - oy) / res))
            for dr in range(-rad_cells, rad_cells + 1):
                rr = row + dr
                if rr < 0 or rr >= h:
                    continue
                for dc in range(-rad_cells, rad_cells + 1):
                    if dr * dr + dc * dc > rad2:
                        continue
                    cc = col + dc
                    if 0 <= cc < w and added[rr, cc]:
                        return True
        except Exception:
            pass
        return False

    def _should_retry_edge_waypoint_via_live_map(
        self, target_wp: dict, nav_status: str, driver_last_error: str
    ) -> bool:
        """True if a failed edge waypoint is still open on the live map and no route failure was proven."""
        if not target_wp or nav_status in ("done:4", "cancelled", "fault"):
            return False
        if self._edge_waypoints_blocked_by_live_env([target_wp]) or self._waypoint_blocked_by_live_env(
            target_wp, clearance_m=0.15
        ):
            return False
        err_l = str(driver_last_error or "").lower()
        unreachable_markers = (
            "found no path",
            "no recovery path",
            "no bypass path",
            "no path",
            "unable to recover",
            "occupied on live map",
        )
        if any(m in err_l for m in unreachable_markers):
            return False
        return True

    def _edge_waypoints_blocked_by_live_env(self, wps: list) -> bool:
        """True if any waypoint in wps lies within 0.10m of newly added obstacles in LIVE_ENV_PGM."""
        if not wps or not os.path.exists(LIVE_ENV_PGM) or not os.path.exists(MAP_PGM):
            return False
        try:
            with Image.open(MAP_PGM) as bim:
                base_arr = np.array(bim.convert("L"))
            with Image.open(LIVE_ENV_PGM) as lim:
                live_arr = np.array(lim.convert("L"))
            if base_arr.shape != live_arr.shape:
                return False
            added = (base_arr >= 230) & (live_arr < 100)
            if not np.any(added):
                return False
            h, w = added.shape
            res = float(self.mgr.meta["resolution"])
            ox, oy = float(self.mgr.meta["origin"][0]), float(self.mgr.meta["origin"][1])
            for wp in wps:
                col = int(round((float(wp["x"]) - ox) / res))
                row = (h - 1) - int(round((float(wp["y"]) - oy) / res))
                for dr in range(-2, 3):
                    rr = row + dr
                    if rr < 0 or rr >= h:
                        continue
                    for dc in range(-2, 3):
                        if dr * dr + dc * dc > 4:
                            continue
                        cc = col + dc
                        if 0 <= cc < w and added[rr, cc]:
                            return True
        except Exception:
            pass
        return False

    def _edge_waypoints_opened_by_live_env(self, wps: list) -> bool:
        """True if >= 6 newly cleared wall/alcove cells lie within 0.35m of upcoming edge waypoints."""
        if not wps or not os.path.exists(LIVE_ENV_PGM) or not os.path.exists(MAP_PGM):
            return False
        try:
            with open(MAP_PGM, "rb") as _bfp:
                with Image.open(_bfp) as bim:
                    base_arr = np.array(bim.convert("L"))
            with open(LIVE_ENV_PGM, "rb") as _lfp:
                with Image.open(_lfp) as lim:
                    live_arr = np.array(lim.convert("L"))
            if base_arr.shape != live_arr.shape:
                return False
            cleared = (base_arr < 230) & (live_arr >= 230)
            if not np.any(cleared):
                return False
            h, w = cleared.shape
            res = float(self.mgr.meta["resolution"])
            ox, oy = float(self.mgr.meta["origin"][0]), float(self.mgr.meta["origin"][1])
            for wp in wps:
                col = int(round((float(wp["x"]) - ox) / res))
                row = (h - 1) - int(round((float(wp["y"]) - oy) / res))
                cnt = 0
                for dr in range(-7, 8):
                    rr = row + dr
                    if rr < 0 or rr >= h:
                        continue
                    for dc in range(-7, 8):
                        if dr * dr + dc * dc > 49:
                            continue
                        cc = col + dc
                        if 0 <= cc < w and cleared[rr, cc]:
                            cnt += 1
                            if cnt >= 6:
                                return True
        except Exception:
            pass
        return False

    @staticmethod
    def _splice_mid_edge_replan(
        ring: list,
        ei: int,
        new_edge: list,
        anchor: tuple,
        ring_end_xy: tuple,
        max_extra_wps: int = 35,
    ) -> list:
        """Slice a mid-edge replanned loop from anchor to the original loop end without restarting or truncating."""
        if not new_edge or ei >= len(ring):
            return []
        closed = (
            len(new_edge) >= 2
            and math.hypot(new_edge[0]["x"] - new_edge[-1]["x"], new_edge[0]["y"] - new_edge[-1]["y"]) < 0.20
        )
        open_new = list(new_edge[:-1]) if closed and len(new_edge) > 2 else list(new_edge)
        drive_idxs = [k for k, w in enumerate(open_new) if w.get("action", "drive") == "drive"]
        edge_drive_idxs = [k for k in drive_idxs if open_new[k].get("phase") == "edge"]
        if edge_drive_idxs:
            best_edge_k = min(
                edge_drive_idxs,
                key=lambda k: math.hypot(open_new[k]["x"] - anchor[0], open_new[k]["y"] - anchor[1]),
            )
            if math.hypot(open_new[best_edge_k]["x"] - anchor[0], open_new[best_edge_k]["y"] - anchor[1]) <= 0.35:
                start_k = best_edge_k
            else:
                cand_idxs = drive_idxs or list(range(len(open_new)))
                start_k = min(
                    cand_idxs,
                    key=lambda k: math.hypot(open_new[k]["x"] - anchor[0], open_new[k]["y"] - anchor[1]),
                )
        else:
            cand_idxs = drive_idxs or list(range(len(open_new)))
            start_k = min(
                cand_idxs,
                key=lambda k: math.hypot(open_new[k]["x"] - anchor[0], open_new[k]["y"] - anchor[1]),
            )
        cyc = (open_new[start_k:] + open_new[:start_k] + [open_new[start_k]]) if closed else list(open_new[start_k:])
        rem_old = max(1, len(ring) - ei)
        rem_frac = rem_old / max(1, len(ring))
        if closed and math.hypot(cyc[0]["x"] - anchor[0], cyc[0]["y"] - anchor[1]) > 0.80:
            return []
        if rem_frac > 0.85 or len(cyc) <= 2:
            tail = list(cyc)
        elif closed:
            end_k = min(
                range(0, max(1, len(open_new))),
                key=lambda k: math.hypot(cyc[k]["x"] - ring_end_xy[0], cyc[k]["y"] - ring_end_xy[1]),
            )
            if end_k == 0:
                return []
            if math.hypot(cyc[end_k]["x"] - ring_end_xy[0], cyc[end_k]["y"] - ring_end_xy[1]) > 0.60:
                return []
            tail = list(cyc[: end_k + 1])
        else:
            min_end_k = min(
                len(cyc) - 1,
                max(1, int(len(cyc) * min(0.25, rem_frac * 0.50))),
            )
            end_k = min(
                range(min_end_k, len(cyc)),
                key=lambda k: math.hypot(cyc[k]["x"] - ring_end_xy[0], cyc[k]["y"] - ring_end_xy[1]),
            )
            tail = list(cyc[: end_k + 1])
        if rem_old >= 8 and len(tail) < max(6, int(rem_old * 0.35)):
            return []
        max_tail = rem_old + max(0, int(max_extra_wps))
        if closed:
            max_closed_tail = min(max_tail, max(rem_old + 8, int(rem_old * 1.6) + 4))
            if len(tail) > max_closed_tail:
                return []
            tail_frac = len(tail) / max(1, len(open_new))
            if rem_frac <= 0.65 and tail_frac > min(0.92, rem_frac + 0.35):
                return []
            if rem_frac <= 0.85:
                rem_old_wps = ring[ei:]
                rem_dist_old = sum(
                    math.hypot(rem_old_wps[k]["x"] - rem_old_wps[k - 1]["x"], rem_old_wps[k]["y"] - rem_old_wps[k - 1]["y"])
                    for k in range(1, len(rem_old_wps))
                )
                rem_dist_new = sum(
                    math.hypot(tail[k]["x"] - tail[k - 1]["x"], tail[k]["y"] - tail[k - 1]["y"])
                    for k in range(1, len(tail))
                )
                if rem_dist_old < 0.35 and rem_dist_new > 1.20:
                    return []
                if rem_dist_old >= 0.35 and rem_dist_new > max(rem_dist_old * 1.8 + 1.0, rem_dist_old + 2.5):
                    return []
        elif len(tail) > max_tail:
            tail = tail[:max_tail]
        return tail

    def _run(self, zone_plans: list, vacuum: bool, brush: bool, dock_after: bool):
        final_state = "done"
        final_msg = "Clean completed"
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        battery_start_pct = float(self.mgr.latest_status.get("fuel_pct") or 0.0)
        room_metrics = []
        fault_snapshot = None
        step_done = 0
        total_steps = max(1, self.wp_total)
        leg_start_ts = time.monotonic()
        recharge_cycles = 0
        tracker = CleanedAreaTracker(self.mgr.meta)
        with self.lock:
            self.active_tracker = tracker
            self.completed_zones = set()
            self.active_zone_id = None
            self.active_phase = ""
            self.phase_wp_seq = 0
        self._motors_desired_on = False
        self._motors_last_change_ts = 0.0
        self._cleaned_streak_ts = 0.0
        self._cleaned_streak_xy = None
        self._eco_off_s = 0.0
        self._eco_off_since = None
        self._motor_zero_since = 0.0
        entered_any_zone = False
        try:
            if self.mgr.error_state:
                self.mgr.clear_error()
            if not self._ensure_engaged(max_tries=3):
                raise RuntimeError("Unable to engage robot")

            if self.mgr.latest_status.get("ext_pwr", 0) == 1:
                self._set_msg("Undocking...")
                r = self.mgr.call_driver("POST", "/internal/undock", timeout=35.0)
                if not r.get("success"):
                    raise RuntimeError(r.get("message") or "Undock failed")

            if self.cancel_ev.is_set():
                final_state = "cancelled"
                final_msg = "Cancelled before clean"
                return

            cur_init = self.mgr.get_live_state(force=True)["status"]
            if cur_init.get("fuel_valid") or float(cur_init.get("fuel_pct") or 0.0) > 0.0:
                battery_start_pct = float(cur_init.get("fuel_pct") or 0.0)
            planned_env_ver = int(cur_init.get("live_env_version") or 0)

            for z_idx, zp in enumerate(zone_plans):
                zid = zp["zone_id"]
                zname = zp["zone_name"]
                zone_poly = zp.get("polygon") or []
                with self.lock:
                    self.active_zone_id = zid
                    self.active_phase = "edge"
                    self.phase_wp_seq = 0
                edge_wps = zp.get("edge_waypoints") or []
                floops = zp.get("furniture_edge_waypoints") or []
                stripes = zp.get("stripe_waypoints") or []
                if self.cancel_ev.is_set():
                    final_state = "cancelled"
                    final_msg = f"Cancelled before {zname}"
                    return

                cur = self.mgr.get_live_state(force=True)["status"]
                if not cur.get("engaged"):
                    pre_snap = self.mgr.capture_snapshot()
                    if cur.get("wheel_drops") or not self._ensure_engaged(max_tries=2):
                        fault_snapshot = pre_snap
                        final_state = "fault"
                        final_msg = f"Stopped before {zname} (fault)"
                        return
                rc_st, rc_val, did_rc = self._maybe_recharge(
                    cur, leg_start_ts, dock_after, room_metrics, vacuum, brush
                )
                if rc_st == "cancelled":
                    final_state = "cancelled"
                    final_msg = f"Cancelled during recharge before {zname}"
                    return
                if rc_st == "error":
                    fault_snapshot = self.mgr.capture_snapshot()
                    final_state = "error"
                    final_msg = f"Recharge-and-resume failed ({rc_val})"
                    return
                if did_rc:
                    recharge_cycles += 1
                    leg_start_ts = rc_val

                self.mgr.call_driver("POST", "/internal/profile", {"profile": "transit"}, timeout=5.0)
                self._set_clean_motors(False, vacuum, brush, reason=f"transit to {zname}", force=True)
                cur_env_ver = int(cur.get("live_env_version") or 0)
                if cur_env_ver > planned_env_ver:
                    c_pose_a = cur.get("amcl") or cur.get("odom") or [0.0, 0.0, 0.0]
                    new_zp = self._replan_single_zone(zid, (float(c_pose_a[0]), float(c_pose_a[1])))
                    if new_zp:
                        edge_wps = new_zp.get("edge_waypoints") or []
                        floops = new_zp.get("furniture_edge_waypoints") or []
                        stripes = new_zp.get("stripe_waypoints") or []
                        self._update_zone_preview_and_total(zone_plans, z_idx, new_zp)
                        with self.lock:
                            total_steps = max(1, step_done + sum(
                                len(z2.get("stripe_waypoints", [])) + sum(len(fl2) for fl2 in (z2.get("furniture_edge_waypoints") or [])) + len(z2.get("edge_waypoints") or [])
                                for z2 in zone_plans[z_idx:]
                            ))
                            self.wp_total = total_steps
                        planned_env_ver = cur_env_ver
                        self.mgr.get_logger().info(f"[LIVE_REMAP_REPLAN] Pre-zone replan for {zname} (env_v={cur_env_ver})")
                entered = False
                if edge_wps:
                    drive_idxs = [
                        i
                        for i, w in enumerate(edge_wps[:-1])
                        if w.get("action", "drive") == "drive"
                    ] or [0]
                    raw_cands = [
                        drive_idxs[0],
                        drive_idxs[len(drive_idxs) // 4],
                        drive_idxs[(3 * len(drive_idxs)) // 4],
                        drive_idxs[len(drive_idxs) // 2],
                    ]
                    edge_cands = list(dict.fromkeys(raw_cands))
                    entry_idx = None
                    for cand in edge_cands:
                        ewp0 = edge_wps[cand]
                        cand_done = False
                        for entry_try in range(3):
                            if self.cancel_ev.is_set():
                                final_state = "cancelled"
                                final_msg = f"Cancelled entering {zname}"
                                return
                            self._set_msg(f"Transiting to {zname} wall edge...")
                            t_out = self._transit_timeout_for(ewp0["x"], ewp0["y"])
                            self.mgr.send_nav_goal(ewp0["x"], ewp0["y"], ewp0["yaw"], has_yaw=False)
                            st = self._wait_nav_done(timeout_s=t_out, tracker=tracker, allow_eco=False)
                            if st == "cancelled" or self.cancel_ev.is_set():
                                final_state = "cancelled"
                                final_msg = f"Cancelled entering {zname}"
                                return
                            if st == "fault":
                                pre_snap = self.mgr.capture_snapshot()
                                if entry_try < 2 and self._recover_disconnect(f"entering {zname} edge", profile="transit"):
                                    continue
                                fault_snapshot = pre_snap
                                final_state = "fault"
                                final_msg = f"Robot offline / disconnected entering {zname}"
                                return
                            if st == "done:4":
                                entry_idx = cand
                                entered = True
                                cand_done = True
                            break
                        if cand_done:
                            break
                    if entered and entry_idx is not None:
                        entered_any_zone = True
                        step_done += 1
                        with self.lock:
                            self.wp_index = step_done
                        self.mgr.call_driver("POST", "/internal/profile", {"profile": "edge"}, timeout=5.0)
                        self._set_clean_motors(True, vacuum, brush, reason=f"edge {zname}", force=True)
                        closed_ring = (
                            len(edge_wps) >= 2
                            and math.hypot(edge_wps[0]["x"] - edge_wps[-1]["x"], edge_wps[0]["y"] - edge_wps[-1]["y"]) < 0.20
                        )
                        if closed_ring:
                            if entry_idx == 0:
                                ring = list(edge_wps)
                            else:
                                open_ring = edge_wps[:-1]
                                k0 = entry_idx % len(open_ring)
                                ring = open_ring[k0:] + open_ring[:k0] + [open_ring[k0]]
                        else:
                            ring = edge_wps[entry_idx:] + edge_wps[:entry_idx]
                        self.mgr.call_driver(
                            "POST",
                            "/internal/diagnostics/segment_start",
                            {"kind": "edge", "label": zname},
                            timeout=4.0,
                        )
                        try:
                            ei = 1
                            ring_end_xy = (float(ring[-1]["x"]), float(ring[-1]["y"]))
                            mid_edge_replans = 0
                            consec_edge_skips = 0
                            last_mid_edge_replan_ei = -99
                            while ei < len(ring):
                                if self.cancel_ev.is_set():
                                    final_state = "cancelled"
                                    final_msg = f"Cancelled edging {zname}"
                                    return
                                ewp = ring[ei]
                                cur = self.mgr.get_live_state()["status"]
                                rc_st, rc_val, did_rc = self._maybe_recharge(
                                    cur,
                                    leg_start_ts,
                                    dock_after,
                                    room_metrics,
                                    vacuum,
                                    brush,
                                    seg_kind="edge",
                                    seg_label=zname,
                                )
                                if rc_st == "cancelled":
                                    final_state = "cancelled"
                                    final_msg = f"Cancelled during recharge in {zname}"
                                    return
                                if rc_st == "error":
                                    fault_snapshot = self.mgr.capture_snapshot()
                                    final_state = "error"
                                    final_msg = f"Recharge-and-resume failed ({rc_val})"
                                    return
                                if did_rc:
                                    recharge_cycles += 1
                                    leg_start_ts = rc_val
                                    res_st = self._resume_to_waypoint(
                                        ewp["x"], ewp["y"], ewp["yaw"], zname, tracker, vacuum, brush, restore_profile="edge"
                                    )
                                    if res_st == "cancelled":
                                        final_state = "cancelled"
                                        final_msg = f"Cancelled resuming {zname}"
                                        return
                                    if res_st == "fault":
                                        fault_snapshot = self.mgr.capture_snapshot()
                                        final_state = "fault"
                                        final_msg = f"Robot offline / disconnected resuming {zname}"
                                        return
                                    cur = self.mgr.get_live_state()["status"]
                                if not cur.get("engaged"):
                                    pre_snap = self.mgr.capture_snapshot()
                                    if not self._recover_disconnect(
                                        f"edging {zname}",
                                        rearm_clean=True,
                                        vacuum=vacuum,
                                        brush=brush,
                                        profile="edge",
                                    ):
                                        fault_snapshot = pre_snap
                                        final_state = "fault"
                                        final_msg = f"Robot offline / disconnected edging {zname}"
                                        return
                                c_pose = cur.get("amcl") or cur.get("odom") or [ewp["x"], ewp["y"], 0.0]
                                cur_env_ver = int(cur.get("live_env_version") or 0)
                                if (
                                    ewp.get("action", "drive") == "drive"
                                    and ewp.get("phase") in ("edge", "edge_reengage")
                                    and cur_env_ver > planned_env_ver
                                    and mid_edge_replans < 12
                                    and ei >= last_mid_edge_replan_ei + 2
                                    and (len(ring) - ei) >= 5
                                    and (
                                        self._edge_waypoints_blocked_by_live_env(ring[ei : min(len(ring), ei + 8)])
                                        or self._edge_waypoints_opened_by_live_env(ring[ei : min(len(ring), ei + 16)])
                                        or zone_has_newly_opened_floor(MAP_PGM, LIVE_ENV_PGM, zone_poly, self.mgr.meta)
                                    )
                                ):
                                    c_xy = (float(c_pose[0]), float(c_pose[1]))
                                    new_zp = self._replan_single_zone(zid, c_xy)
                                    planned_env_ver = cur_env_ver
                                    if new_zp:
                                        new_edge = new_zp.get("edge_waypoints") or []
                                        if new_edge:
                                            unblocked_cands = [
                                                w for w in ring[ei : min(len(ring) - 1, ei + 10)]
                                                if w.get("action", "drive") == "drive"
                                                and not self._edge_waypoints_blocked_by_live_env([w])
                                            ]
                                            anchor = (unblocked_cands[0]["x"], unblocked_cands[0]["y"]) if unblocked_cands else c_xy
                                            tail = self._splice_mid_edge_replan(
                                                ring, ei, new_edge, anchor, ring_end_xy, max_extra_wps=65
                                            )
                                            if tail:
                                                if (
                                                    not self._edge_waypoints_blocked_by_live_env([ring[ei]])
                                                    and math.hypot(tail[0]["x"] - ring[ei]["x"], tail[0]["y"] - ring[ei]["y"]) > 0.35
                                                ):
                                                    tail = [ring[ei]] + tail
                                                ring = ring[:ei] + tail
                                                ewp = ring[ei]
                                                floops = new_zp.get("furniture_edge_waypoints") or []
                                                stripes = new_zp.get("stripe_waypoints") or []
                                                self._update_zone_preview_and_total(zone_plans, z_idx, new_zp, ring_override=ring)
                                                with self.lock:
                                                    total_steps = max(
                                                        1,
                                                        step_done
                                                        + (len(ring) - ei)
                                                        + sum(len(fl_i) for fl_i in floops)
                                                        + len(stripes)
                                                        + sum(
                                                            len(z2.get("stripe_waypoints", []))
                                                            + sum(len(fl2) for fl2 in (z2.get("furniture_edge_waypoints") or []))
                                                            + len(z2.get("edge_waypoints") or [])
                                                            for z2 in zone_plans[z_idx + 1 :]
                                                        ),
                                                    )
                                                    self.wp_total = total_steps
                                                mid_edge_replans += 1
                                                last_mid_edge_replan_ei = ei
                                                self.mgr.get_logger().info(
                                                    f"[LIVE_REMAP_REPLAN] Mid-edge replan around new obstacle in {zname} "
                                                    f"(env_v={cur_env_ver}, rem_edge={len(tail)}, replan={mid_edge_replans}/12)"
                                                )
                                            else:
                                                self.mgr.get_logger().info(
                                                    f"[LIVE_REMAP_REPLAN] Ignored unsafe/wrap-around mid-edge splice in {zname} "
                                                    f"(env_v={cur_env_ver}, rem_old={len(ring) - ei})"
                                                )
                                if not self._motors_desired_on and not tracker.is_segment_cleaned(float(c_pose[0]), float(c_pose[1]), ewp["x"], ewp["y"]):
                                    self._set_clean_motors(True, vacuum, brush, reason=f"edge {zname}")
                                self._check_rearm_clean_motors(cur, vacuum, brush, at_wp_start=True)
                                step_done += 1
                                with self.lock:
                                    self.wp_index = step_done
                                    self.active_phase = "edge"
                                    self.phase_wp_seq = ei
                                    self.message = f"Edging {zname} ({step_done}/{total_steps})"
                                act = ewp.get("action")
                                if act == "rotate":
                                    rt = self.mgr.call_driver(
                                        "POST",
                                        "/internal/rotate",
                                        {"yaw": ewp["yaw"], "wait_scan": True},
                                        timeout=28.0,
                                    )
                                    self._record_tracker_from_status(tracker, self.mgr.get_live_state(force=True)["status"], self._motors_desired_on or not (vacuum or brush))
                                    if not rt.get("success"):
                                        self.mgr.get_logger().warning(f"Edge rotate {ei}/{len(ring) - 1} note: {rt}")
                                elif act == "reverse":
                                    mv = self.mgr.call_driver(
                                        "POST",
                                        "/internal/move",
                                        {
                                            "dist_m": -abs(float(ewp.get("dist_m", 0.10))),
                                            "speed_mps": 0.06,
                                            "stop_on_ir_falloff": bool(ewp.get("stop_on_ir_falloff", False)),
                                        },
                                        timeout=15.0,
                                    )
                                    self._record_tracker_from_status(tracker, self.mgr.get_live_state(force=True)["status"], self._motors_desired_on or not (vacuum or brush))
                                    if not mv.get("success"):
                                        self.mgr.get_logger().warning(f"Edge reverse {ei}/{len(ring) - 1} note: {mv}")
                                else:
                                    target_idx, via_pts = self._merge_reengage_goal(ring, ei)
                                    target_wp = ring[target_idx]
                                    if target_idx > ei:
                                        step_done += target_idx - ei
                                        with self.lock:
                                            self.wp_index = step_done
                                            self.message = f"Edging {zname} ({step_done}/{total_steps})"
                                    if did_rc or ei <= 0:
                                        line_s = None
                                    else:
                                        prev_wp = ring[ei - 1]
                                        if prev_wp.get("action") in ("rotate", "reverse"):
                                            seg_d = max(0.35, math.hypot(target_wp["x"] - prev_wp["x"], target_wp["y"] - prev_wp["y"]))
                                            line_s = (
                                                target_wp["x"] - seg_d * math.cos(target_wp["yaw"]),
                                                target_wp["y"] - seg_d * math.sin(target_wp["yaw"]),
                                            )
                                        else:
                                            line_s = (prev_wp["x"], prev_wp["y"])
                                    st = ""
                                    edge_d = max(
                                        math.hypot(target_wp["x"] - line_s[0], target_wp["y"] - line_s[1]) if line_s else 1.5,
                                        math.hypot(target_wp["x"] - float(c_pose[0]), target_wp["y"] - float(c_pose[1])),
                                    )
                                    for e_try in range(2):
                                        self.mgr.send_nav_goal(
                                            target_wp["x"],
                                            target_wp["y"],
                                            target_wp["yaw"],
                                            has_yaw=False,
                                            line_start=line_s,
                                            via_points=via_pts,
                                        )
                                        st = self._wait_nav_done(
                                            timeout_s=max(90.0, min(180.0, edge_d * 25.0 + 50.0)),
                                            tracker=tracker,
                                            allow_eco=True,
                                            vacuum=vacuum,
                                            brush=brush,
                                            goal_xy=(target_wp["x"], target_wp["y"]),
                                        )
                                        if st == "cancelled":
                                            final_state = "cancelled"
                                            final_msg = f"Cancelled edging {zname}"
                                            return
                                        if st == "fault":
                                            pre_snap = self.mgr.capture_snapshot()
                                            if e_try == 0 and self._recover_disconnect(
                                                f"edging {zname}",
                                                rearm_clean=True,
                                                vacuum=vacuum,
                                                brush=brush,
                                                profile="edge",
                                            ):
                                                continue
                                            fault_snapshot = pre_snap
                                            final_state = "fault"
                                            final_msg = (
                                                f"Stopped during {zname} edge (wheel_drop)"
                                                if self.mgr.latest_status.get("wheel_drops")
                                                else f"Robot offline / disconnected edging {zname}"
                                            )
                                            return
                                        break
                                    if st != "done:4" and line_s is not None:
                                        cur_fail = self.mgr.get_live_state()["status"]
                                        fail_err = str(cur_fail.get("last_error") or "")
                                        if self._should_retry_edge_waypoint_via_live_map(target_wp, st, fail_err):
                                            self.mgr.get_logger().info(
                                                f"[EDGE_REPLAN_ORIGINAL] Replanning route back to original {zname} edge "
                                                f"waypoint {target_idx}/{len(ring) - 1} ({target_wp['x']:.2f},{target_wp['y']:.2f}) via live map"
                                            )
                                            self.mgr.send_nav_goal(
                                                target_wp["x"],
                                                target_wp["y"],
                                                target_wp["yaw"],
                                                has_yaw=False,
                                                line_start=None,
                                                via_points=None,
                                            )
                                            st = self._wait_nav_done(
                                                timeout_s=max(90.0, min(180.0, edge_d * 25.0 + 50.0)),
                                                tracker=tracker,
                                                allow_eco=True,
                                                vacuum=vacuum,
                                                brush=brush,
                                                goal_xy=(target_wp["x"], target_wp["y"]),
                                            )
                                            if st == "cancelled":
                                                final_state = "cancelled"
                                                final_msg = f"Cancelled edging {zname}"
                                                return
                                            if st == "fault":
                                                pre_snap = self.mgr.capture_snapshot()
                                                fault_snapshot = pre_snap
                                                final_state = "fault"
                                                final_msg = (
                                                    f"Stopped during {zname} edge (wheel_drop)"
                                                    if self.mgr.latest_status.get("wheel_drops")
                                                    else f"Robot offline / disconnected edging {zname}"
                                                )
                                                return
                                    if st != "done:4":
                                        consec_edge_skips += 1
                                        self.mgr.get_logger().warning(
                                            f"Skipping {zname} edge corner {target_idx}/{len(ring) - 1} ({st}, consec_skips={consec_edge_skips})"
                                        )
                                        next_ei = self._advance_after_skipped_corner(ring, target_idx)
                                        cur_sk = self.mgr.get_live_state()["status"] if (consec_edge_skips >= 2 and mid_edge_replans < 6) else None
                                        c_pose_sk = (cur_sk.get("amcl") or cur_sk.get("odom") or [target_wp["x"], target_wp["y"], 0.0]) if cur_sk else [target_wp["x"], target_wp["y"], 0.0]
                                        c_xy_sk = (float(c_pose_sk[0]), float(c_pose_sk[1]))
                                        keep_unblocked_target = (
                                            not self._edge_waypoints_blocked_by_live_env([target_wp])
                                            and (
                                                st == "timeout"
                                                or (
                                                    target_wp.get("corner") in ("inside", "outside")
                                                    and cur_sk is not None
                                                    and math.hypot(target_wp["x"] - c_xy_sk[0], target_wp["y"] - c_xy_sk[1]) >= 0.65
                                                )
                                            )
                                        )
                                        splice_ei = target_idx if keep_unblocked_target else next_ei
                                        if consec_edge_skips >= 2 and mid_edge_replans < 6 and (len(ring) - splice_ei) >= 4:
                                            new_zp_sk = self._replan_single_zone(zid, c_xy_sk)
                                            planned_env_ver = int(cur_sk.get("live_env_version") or planned_env_ver)
                                            if new_zp_sk:
                                                new_edge_sk = new_zp_sk.get("edge_waypoints") or []
                                                if new_edge_sk:
                                                    unblocked_sk = [
                                                        w for w in ring[splice_ei : min(len(ring) - 1, next_ei + 10)]
                                                        if w.get("action", "drive") == "drive"
                                                        and (keep_unblocked_target or math.hypot(w["x"] - target_wp["x"], w["y"] - target_wp["y"]) >= 0.45)
                                                        and not self._edge_waypoints_blocked_by_live_env([w])
                                                    ]
                                                    anchor_sk = (unblocked_sk[0]["x"], unblocked_sk[0]["y"]) if unblocked_sk else c_xy_sk
                                                    tail_sk = self._splice_mid_edge_replan(
                                                        ring, splice_ei, new_edge_sk, anchor_sk, ring_end_xy, max_extra_wps=65
                                                    )
                                                    if tail_sk and (keep_unblocked_target or math.hypot(tail_sk[0]["x"] - target_wp["x"], tail_sk[0]["y"] - target_wp["y"]) >= 0.35):
                                                        ring = ring[:splice_ei] + tail_sk
                                                        floops = new_zp_sk.get("furniture_edge_waypoints") or []
                                                        stripes = new_zp_sk.get("stripe_waypoints") or []
                                                        self._update_zone_preview_and_total(zone_plans, z_idx, new_zp_sk, ring_override=ring)
                                                        with self.lock:
                                                            total_steps = max(
                                                                1,
                                                                step_done
                                                                + (len(ring) - splice_ei)
                                                                + sum(len(fl_i) for fl_i in floops)
                                                                + len(stripes)
                                                                + sum(
                                                                    len(z2.get("stripe_waypoints", []))
                                                                    + sum(len(fl2) for fl2 in (z2.get("furniture_edge_waypoints") or []))
                                                                    + len(z2.get("edge_waypoints") or [])
                                                                    for z2 in zone_plans[z_idx + 1 :]
                                                                ),
                                                            )
                                                            self.wp_total = total_steps
                                                        mid_edge_replans += 1
                                                        consec_edge_skips = 0
                                                        last_mid_edge_replan_ei = splice_ei
                                                        ei = splice_ei
                                                        self.mgr.get_logger().info(
                                                            f"[LIVE_REMAP_REPLAN] Mid-edge replan after consecutive skips in {zname} "
                                                            f"(rem_edge={len(tail_sk)}, replan={mid_edge_replans}/6)"
                                                        )
                                                        continue
                                        ei = next_ei
                                        continue
                                    consec_edge_skips = 0
                                    if target_wp.get("corner") == "inside" and target_idx + 1 < len(ring) and ring[target_idx + 1].get("action") == "reverse":
                                        cr = self.mgr.call_driver(
                                            "POST",
                                            "/internal/corner_creep",
                                            {"target_gap_m": 0.012, "max_creep_m": 0.095},
                                            timeout=8.0,
                                        )
                                        if cr.get("success") and cr.get("recommended_back_m") is not None:
                                            ring[target_idx + 1] = {
                                                **ring[target_idx + 1],
                                                "dist_m": round(max(0.035, min(0.090, float(cr["recommended_back_m"]))), 3),
                                            }
                                        else:
                                            crept_m = float(cr.get("crept_m") or 0.0) if cr.get("success") else 0.0
                                            if crept_m > 0.0:
                                                orig_b = abs(float(ring[target_idx + 1].get("dist_m", 0.065)))
                                                ring[target_idx + 1] = {**ring[target_idx + 1], "dist_m": round(min(0.095, max(0.060, orig_b + crept_m * 0.5)), 3)}
                                    elif ("action" not in target_wp) and target_wp.get("corner") in ("inside", "outside"):
                                        cm = self.mgr.call_driver(
                                            "POST",
                                            "/internal/corner_maneuver",
                                            {
                                                "kind": target_wp["corner"],
                                                "next_yaw": target_wp["next_yaw"],
                                                "backup_m": target_wp.get("backup_m", 0.075),
                                                "backup_max_m": target_wp.get("backup_max_m", 0.198),
                                            },
                                            timeout=15.0,
                                        )
                                        if not cm.get("success"):
                                            self.mgr.get_logger().warning(f"Corner maneuver {target_wp['corner']} note: {cm}")
                                    ei = target_idx + 1
                                    continue
                                ei += 1
                        finally:
                            if self.mgr.is_running():
                                er = self.mgr.call_driver("POST", "/internal/diagnostics/segment_end", {}, timeout=5.0)
                                if er.get("motion"):
                                    room_metrics.append(er["motion"])
                if not entered and stripes:
                    cur_amcl = self.mgr.get_live_state().get("status", {}).get("amcl") or [0.0, 0.0, 0.0]
                    cx, cy = float(cur_amcl[0]), float(cur_amcl[1])
                    cand_idxs = sorted(set([0, len(stripes) // 3, (2 * len(stripes)) // 3, len(stripes) - 1]))
                    cand_idxs.sort(key=lambda idx: math.hypot(stripes[idx]["x"] - cx, stripes[idx]["y"] - cy))
                    for cand in cand_idxs:
                        wp0 = stripes[cand]
                        cand_done = False
                        for cand_try in range(2):
                            if self.cancel_ev.is_set():
                                final_state = "cancelled"
                                final_msg = f"Cancelled entering {zname}"
                                return
                            self._set_msg(f"Transiting to {zname} stripes...")
                            t_out = self._transit_timeout_for(wp0["x"], wp0["y"])
                            self.mgr.send_nav_goal(wp0["x"], wp0["y"], wp0["yaw"], has_yaw=False)
                            st = self._wait_nav_done(timeout_s=t_out, tracker=tracker, allow_eco=False)
                            if st == "cancelled":
                                final_state = "cancelled"
                                final_msg = f"Cancelled entering {zname}"
                                return
                            if st == "fault":
                                pre_snap = self.mgr.capture_snapshot()
                                if cand_try == 0 and self._recover_disconnect(f"entering {zname} stripes", profile="transit"):
                                    continue
                                fault_snapshot = pre_snap
                                final_state = "fault"
                                final_msg = f"Robot offline / disconnected entering {zname}"
                                return
                            if st == "done:4":
                                entered = True
                                cand_done = True
                            break
                        if cand_done:
                            break
                    if entered and edge_wps:
                        step_done += len(edge_wps)
                        with self.lock:
                            self.wp_index = step_done
                if not entered:
                    self.mgr.get_logger().warning(f"Skipping unreachable room {zname} (failed room entry)")
                    step_done += len(edge_wps) + sum(len(fl) for fl in floops) + len(stripes)
                    with self.lock:
                        self.wp_index = step_done
                    continue
                entered_any_zone = True

                cur_c = self.mgr.get_live_state().get("status") or {}
                cur_env_ver = int(cur_c.get("live_env_version") or 0)
                if cur_env_ver > planned_env_ver:
                    c_pose_c = cur_c.get("amcl") or cur_c.get("odom") or [0.0, 0.0, 0.0]
                    new_zp = self._replan_single_zone(zid, (float(c_pose_c[0]), float(c_pose_c[1])))
                    if new_zp:
                        floops = new_zp.get("furniture_edge_waypoints") or []
                        stripes = new_zp.get("stripe_waypoints") or []
                        self._update_zone_preview_and_total(zone_plans, z_idx, new_zp)
                        with self.lock:
                            total_steps = max(
                                1,
                                step_done
                                + sum(len(fl_i) for fl_i in floops)
                                + len(stripes)
                                + sum(
                                    len(z2.get("stripe_waypoints", []))
                                    + sum(len(fl2) for fl2 in (z2.get("furniture_edge_waypoints") or []))
                                    + len(z2.get("edge_waypoints") or [])
                                    for z2 in zone_plans[z_idx + 1 :]
                                ),
                            )
                            self.wp_total = total_steps
                        planned_env_ver = cur_env_ver
                        self.mgr.get_logger().info(
                            f"[LIVE_REMAP_REPLAN] Post-edge replan for {zname} stripes "
                            f"(env_v={cur_env_ver}, floops={len(floops)}, stripes={len(stripes)})"
                        )

                if floops:
                    self.mgr.call_driver("POST", "/internal/profile", {"profile": "edge"}, timeout=5.0)
                    self.mgr.call_driver(
                        "POST",
                        "/internal/diagnostics/segment_start",
                        {"kind": "edge", "label": f"{zname}_furniture"},
                        timeout=4.0,
                    )
                    try:
                        f_base = 0
                        furniture_replans = 0
                        steps_since_fl_replan = 2
                        last_fl_added = int(cur_c.get("live_env_added_cells") or 0)
                        last_fl_cleared = int(cur_c.get("live_env_cleared_cells") or 0)
                        fl_idx = 0
                        while fl_idx < len(floops):
                            fl = floops[fl_idx]
                            w_idx = 0
                            replanned_fl = False
                            while w_idx < len(fl):
                                wpt = fl[w_idx]
                                if self.cancel_ev.is_set():
                                    final_state = "cancelled"
                                    final_msg = f"Cancelled edging furniture in {zname}"
                                    return
                                cur = self.mgr.get_live_state()["status"]
                                cur_env_fl = int(cur.get("live_env_version") or 0)
                                if (
                                    wpt.get("action", "drive") == "drive"
                                    and cur_env_fl > planned_env_ver
                                    and furniture_replans < 8
                                    and steps_since_fl_replan >= 2
                                ):
                                    cur_fl_add = int(cur.get("live_env_added_cells") or 0)
                                    cur_fl_clr = int(cur.get("live_env_cleared_cells") or 0)
                                    fl_cell_delta = abs(cur_fl_add - last_fl_added) + abs(cur_fl_clr - last_fl_cleared)
                                    fl_blocked = self._edge_waypoints_blocked_by_live_env(fl[w_idx : min(len(fl), w_idx + 8)])
                                    fl_opened = (cur_fl_clr - last_fl_cleared >= 15) and zone_has_newly_opened_floor(
                                        MAP_PGM, LIVE_ENV_PGM, zone_poly, self.mgr.meta
                                    )
                                    if fl_blocked or fl_opened or fl_cell_delta >= 25:
                                        c_pose_fl = cur.get("amcl") or cur.get("odom") or [wpt["x"], wpt["y"], 0.0]
                                        new_fl, new_st, planned_env_ver = self._maybe_replan_furniture_live(
                                            zid, zname, cur_env_fl, planned_env_ver,
                                            (float(c_pose_fl[0]), float(c_pose_fl[1])),
                                            tracker, zone_plans, z_idx, step_done,
                                        )
                                        if new_fl is not None:
                                            floops = new_fl
                                            stripes = new_st
                                            last_fl_added = cur_fl_add
                                            last_fl_cleared = cur_fl_clr
                                            with self.lock:
                                                total_steps = self.wp_total
                                            furniture_replans += 1
                                            steps_since_fl_replan = 0
                                            fl_idx = 0
                                            f_base = 0
                                            replanned_fl = True
                                            break
                                    else:
                                        planned_env_ver = cur_env_fl
                                steps_since_fl_replan += 1
                                rc_st, rc_val, did_rc = self._maybe_recharge(
                                    cur,
                                    leg_start_ts,
                                    dock_after,
                                    room_metrics,
                                    vacuum,
                                    brush,
                                    seg_kind="edge",
                                    seg_label=f"{zname}_furniture",
                                )
                                if rc_st == "cancelled":
                                    final_state = "cancelled"
                                    final_msg = f"Cancelled during recharge in {zname}"
                                    return
                                if rc_st == "error":
                                    fault_snapshot = self.mgr.capture_snapshot()
                                    final_state = "error"
                                    final_msg = f"Recharge-and-resume failed ({rc_val})"
                                    return
                                if did_rc:
                                    recharge_cycles += 1
                                    leg_start_ts = rc_val
                                    res_st = self._resume_to_waypoint(
                                        wpt["x"], wpt["y"], wpt["yaw"], zname, tracker, vacuum, brush, restore_profile="edge"
                                    )
                                    if res_st == "cancelled":
                                        final_state = "cancelled"
                                        final_msg = f"Cancelled resuming {zname}"
                                        return
                                    if res_st == "fault":
                                        fault_snapshot = self.mgr.capture_snapshot()
                                        final_state = "fault"
                                        final_msg = f"Robot offline / disconnected resuming {zname}"
                                        return
                                    cur = self.mgr.get_live_state()["status"]
                                c_pose = cur.get("amcl") or cur.get("odom") or [wpt["x"], wpt["y"], 0.0]
                                if not self._motors_desired_on and not tracker.is_segment_cleaned(float(c_pose[0]), float(c_pose[1]), wpt["x"], wpt["y"]):
                                    self._set_clean_motors(True, vacuum, brush, reason=f"furniture {zname}")
                                self._check_rearm_clean_motors(cur, vacuum, brush, at_wp_start=True)
                                step_done += 1
                                with self.lock:
                                    self.wp_index = step_done
                                    self.active_phase = "furniture"
                                    self.phase_wp_seq = f_base + w_idx
                                    self.message = f"Edging {zname} furniture ({step_done}/{total_steps})"
                                act = wpt.get("action")
                                if act == "rotate":
                                    self.mgr.call_driver("POST", "/internal/rotate", {"yaw": wpt["yaw"], "wait_scan": True}, timeout=28.0)
                                    self._record_tracker_from_status(tracker, self.mgr.get_live_state(force=True)["status"], self._motors_desired_on or not (vacuum or brush))
                                    w_idx += 1
                                elif act == "reverse":
                                    self.mgr.call_driver(
                                        "POST",
                                        "/internal/move",
                                        {
                                            "dist_m": -abs(float(wpt.get("dist_m", 0.10))),
                                            "speed_mps": 0.06,
                                            "stop_on_ir_falloff": bool(wpt.get("stop_on_ir_falloff", False)),
                                        },
                                        timeout=15.0,
                                    )
                                    self._record_tracker_from_status(tracker, self.mgr.get_live_state(force=True)["status"], self._motors_desired_on or not (vacuum or brush))
                                    w_idx += 1
                                else:
                                    target_w_idx, fl_via = self._merge_reengage_goal(fl, w_idx)
                                    target_wpt = fl[target_w_idx]
                                    if target_w_idx > w_idx:
                                        step_done += target_w_idx - w_idx
                                        with self.lock:
                                            self.wp_index = step_done
                                            self.message = f"Edging {zname} furniture ({step_done}/{total_steps})"
                                    if self._waypoint_blocked_by_live_env(target_wpt, clearance_m=0.15):
                                        self.mgr.get_logger().info(
                                            f"[LIVE_OBS_SKIP] Skipping occluded {zname} furniture wp "
                                            f"({target_wpt['x']:.2f},{target_wpt['y']:.2f}) inside newly mapped obstacle"
                                        )
                                        w_idx = target_w_idx + 1
                                        continue
                                    st = ""
                                    fl_line = None
                                    fl_d = 1.5
                                    for wpt_try in range(2):
                                        if did_rc or w_idx <= 0:
                                            fl_line = None
                                        else:
                                            prev_fl = fl[w_idx - 1]
                                            if prev_fl.get("action") in ("rotate", "reverse"):
                                                seg_d = max(0.35, math.hypot(target_wpt["x"] - prev_fl["x"], target_wpt["y"] - prev_fl["y"]))
                                                fl_line = (
                                                    target_wpt["x"] - seg_d * math.cos(target_wpt["yaw"]),
                                                    target_wpt["y"] - seg_d * math.sin(target_wpt["yaw"]),
                                                )
                                            else:
                                                fl_line = (prev_fl["x"], prev_fl["y"])
                                        fl_d = max(
                                            math.hypot(target_wpt["x"] - fl_line[0], target_wpt["y"] - fl_line[1]) if fl_line else 1.5,
                                            math.hypot(target_wpt["x"] - float(c_pose[0]), target_wpt["y"] - float(c_pose[1])),
                                        )
                                        self.mgr.send_nav_goal(
                                            target_wpt["x"],
                                            target_wpt["y"],
                                            target_wpt["yaw"],
                                            has_yaw=False,
                                            line_start=fl_line,
                                            via_points=fl_via,
                                        )
                                        st = self._wait_nav_done(
                                            timeout_s=max(90.0, min(180.0, fl_d * 25.0 + 60.0)),
                                            tracker=tracker,
                                            allow_eco=True,
                                            vacuum=vacuum,
                                            brush=brush,
                                            goal_xy=(target_wpt["x"], target_wpt["y"]),
                                        )
                                        if st == "cancelled":
                                            final_state = "cancelled"
                                            final_msg = f"Stopped during {zname} furniture (cancelled)"
                                            return
                                        if st == "fault":
                                            pre_snap = self.mgr.capture_snapshot()
                                            if wpt_try == 0 and self._recover_disconnect(
                                                f"edging {zname} furniture",
                                                rearm_clean=True,
                                                vacuum=vacuum,
                                                brush=brush,
                                                profile="edge",
                                            ):
                                                continue
                                            fault_snapshot = pre_snap
                                            final_state = "fault"
                                            final_msg = (
                                                f"Stopped during {zname} furniture (wheel_drop)"
                                                if self.mgr.latest_status.get("wheel_drops")
                                                else f"Robot offline / disconnected during {zname} furniture"
                                            )
                                            return
                                        break
                                    if st != "done:4" and fl_line is not None:
                                        cur_fail_fl = self.mgr.get_live_state()["status"]
                                        fail_err_fl = str(cur_fail_fl.get("last_error") or "")
                                        if self._should_retry_edge_waypoint_via_live_map(target_wpt, st, fail_err_fl):
                                            self.mgr.get_logger().info(
                                                f"[EDGE_REPLAN_ORIGINAL] Replanning route back to original {zname} furniture "
                                                f"waypoint ({target_wpt['x']:.2f},{target_wpt['y']:.2f}) via live map"
                                            )
                                            self.mgr.send_nav_goal(
                                                target_wpt["x"],
                                                target_wpt["y"],
                                                target_wpt["yaw"],
                                                has_yaw=False,
                                                line_start=None,
                                                via_points=None,
                                            )
                                            st = self._wait_nav_done(
                                                timeout_s=max(90.0, min(180.0, fl_d * 25.0 + 60.0)),
                                                tracker=tracker,
                                                allow_eco=True,
                                                vacuum=vacuum,
                                                brush=brush,
                                                goal_xy=(target_wpt["x"], target_wpt["y"]),
                                            )
                                            if st == "cancelled":
                                                final_state = "cancelled"
                                                final_msg = f"Stopped during {zname} furniture (cancelled)"
                                                return
                                            if st == "fault":
                                                pre_snap = self.mgr.capture_snapshot()
                                                fault_snapshot = pre_snap
                                                final_state = "fault"
                                                final_msg = (
                                                    f"Stopped during {zname} furniture (wheel_drop)"
                                                    if self.mgr.latest_status.get("wheel_drops")
                                                    else f"Robot offline / disconnected during {zname} furniture"
                                                )
                                                return
                                    if st != "done:4":
                                        self.mgr.get_logger().warning(f"Skipping {zname} furniture corner ({st})")
                                        w_idx = self._advance_after_skipped_corner(fl, target_w_idx)
                                        continue
                                    if ("action" not in target_wpt) and target_wpt.get("corner") in ("inside", "outside"):
                                        cm = self.mgr.call_driver(
                                            "POST",
                                            "/internal/corner_maneuver",
                                            {
                                                "kind": target_wpt["corner"],
                                                "next_yaw": target_wpt["next_yaw"],
                                                "backup_m": target_wpt.get("backup_m", 0.075),
                                                "backup_max_m": target_wpt.get("backup_max_m", 0.198),
                                            },
                                            timeout=15.0,
                                        )
                                        if not cm.get("success"):
                                            self.mgr.get_logger().warning(f"Furniture corner maneuver {target_wpt['corner']} note: {cm}")
                                    w_idx = target_w_idx + 1
                            if replanned_fl:
                                continue
                            f_base += len(fl)
                            fl_idx += 1
                    finally:
                        if self.mgr.is_running():
                            fr = self.mgr.call_driver("POST", "/internal/diagnostics/segment_end", {}, timeout=5.0)
                            if fr.get("motion"):
                                room_metrics.append(fr["motion"])

                cur_ps = self.mgr.get_live_state().get("status") or {}
                cur_env_ps = int(cur_ps.get("live_env_version") or 0)
                if cur_env_ps > planned_env_ver:
                    c_pose_ps = cur_ps.get("amcl") or cur_ps.get("odom") or [0.0, 0.0, 0.0]
                    c_xy_ps = (float(c_pose_ps[0]), float(c_pose_ps[1]))
                    new_zp_ps = self._replan_single_zone(zid, c_xy_ps)
                    if new_zp_ps:
                        stripes = filter_uncleaned_stripes(new_zp_ps.get("stripe_waypoints") or [], tracker, c_xy_ps)
                        self._update_zone_preview_and_total(zone_plans, z_idx, new_zp_ps)
                        with self.lock:
                            total_steps = self._recompute_total_steps(step_done, zone_plans, z_idx, stripes=stripes)
                            self.wp_total = total_steps
                        planned_env_ver = cur_env_ps
                        self.mgr.get_logger().info(
                            f"[LIVE_REMAP_REPLAN] Post-furniture replan for {zname} stripes "
                            f"(env_v={cur_env_ps}, stripes={len(stripes)})"
                        )

                if not stripes:
                    continue

                self.mgr.call_driver("POST", "/internal/profile", {"profile": "clean"}, timeout=5.0)
                self.mgr.call_driver(
                    "POST",
                    "/internal/diagnostics/segment_start",
                    {"kind": "stripes", "label": zname},
                    timeout=4.0,
                )

                try:
                    consec_fail = 0
                    stripe_rec_tries = 0
                    sweep_replans = 0
                    steps_since_sw_replan = 2
                    extra_edge_passes = 0
                    last_sw_cleared = int(cur_ps.get("live_env_cleared_cells") or 0)
                    idx = 0
                    while idx < len(stripes):
                        wp = stripes[idx]
                        if self.cancel_ev.is_set():
                            final_state = "cancelled"
                            final_msg = f"Cancelled in {zname} ({step_done}/{total_steps})"
                            return
                        cur = self.mgr.get_live_state()["status"]
                        cur_env_sw = int(cur.get("live_env_version") or 0)
                        if (
                            wp.get("action", "drive") == "drive"
                            and cur_env_sw > planned_env_ver
                            and sweep_replans < 8
                            and steps_since_sw_replan >= 2
                        ):
                            cur_sw_clr = int(cur.get("live_env_cleared_cells") or 0)
                            sw_blocked = self._waypoint_blocked_by_live_env(wp, clearance_m=0.18)
                            sw_opened = (cur_sw_clr - last_sw_cleared >= 15) and zone_has_newly_opened_floor(
                                MAP_PGM, LIVE_ENV_PGM, zone_poly, self.mgr.meta
                            )
                            if sw_blocked or sw_opened:
                                c_pose_sw = cur.get("amcl") or cur.get("odom") or [wp["x"], wp["y"], 0.0]
                                c_xy_sw = (float(c_pose_sw[0]), float(c_pose_sw[1]))
                                rem_st, new_fl_sw, planned_env_ver = self._maybe_replan_stripes_live(
                                    zid, zname, cur_env_sw, planned_env_ver, c_xy_sw,
                                    tracker, zone_plans, z_idx, step_done,
                                )
                                if rem_st is not None:
                                    stripes = rem_st
                                    last_sw_cleared = cur_sw_clr
                                    idx = 0
                                    steps_since_sw_replan = 0
                                    sweep_replans += 1
                                    with self.lock:
                                        total_steps = self.wp_total
                                    if new_fl_sw and extra_edge_passes < 2:
                                        extra_edge_passes += 1
                                        self._run_quick_edge_loops(new_fl_sw, zname, tracker, vacuum, brush)
                                    continue
                            else:
                                planned_env_ver = cur_env_sw
                        steps_since_sw_replan += 1
                        rc_st, rc_val, did_rc = self._maybe_recharge(
                            cur,
                            leg_start_ts,
                            dock_after,
                            room_metrics,
                            vacuum,
                            brush,
                            seg_kind="stripes",
                            seg_label=zname,
                        )
                        if rc_st == "cancelled":
                            final_state = "cancelled"
                            final_msg = f"Cancelled during recharge in {zname}"
                            return
                        if rc_st == "error":
                            fault_snapshot = self.mgr.capture_snapshot()
                            final_state = "error"
                            final_msg = f"Recharge-and-resume failed ({rc_val})"
                            return
                        if did_rc:
                            recharge_cycles += 1
                            leg_start_ts = rc_val
                            res_st = self._resume_to_waypoint(
                                wp["x"], wp["y"], wp["yaw"], zname, tracker, vacuum, brush
                            )
                            if res_st == "cancelled":
                                final_state = "cancelled"
                                final_msg = f"Cancelled resuming {zname}"
                                return
                            if res_st == "fault":
                                fault_snapshot = self.mgr.capture_snapshot()
                                final_state = "fault"
                                final_msg = f"Robot offline / disconnected resuming {zname}"
                                return
                            cur = self.mgr.get_live_state()["status"]
                        if not cur.get("engaged"):
                            pre_snap = self.mgr.capture_snapshot()
                            if not self._recover_disconnect(
                                f"cleaning {zname} stripe {idx + 1}",
                                rearm_clean=True,
                                vacuum=vacuum,
                                brush=brush,
                                profile="clean",
                            ):
                                fault_snapshot = pre_snap
                                final_state = "fault"
                                final_msg = f"Stopped during {zname} (fault)"
                                return
                        c_pose = cur.get("amcl") or cur.get("odom") or [wp["x"], wp["y"], 0.0]
                        if not self._motors_desired_on and not tracker.is_segment_cleaned(float(c_pose[0]), float(c_pose[1]), wp["x"], wp["y"]):
                            self._set_clean_motors(True, vacuum, brush, reason=f"clean {zname}", force=(z_idx == 0 and idx == 0))
                        self._check_rearm_clean_motors(cur, vacuum, brush, at_wp_start=True)

                        if stripe_rec_tries == 0:
                            step_done += 1
                        with self.lock:
                            self.wp_index = step_done
                            self.active_phase = "stripe"
                            self.phase_wp_seq = idx
                            self.message = f"Cleaning {zname} ({step_done}/{total_steps})"

                        if wp.get("action") == "rotate":
                            rr = self.mgr.call_driver(
                                "POST",
                                "/internal/rotate",
                                {"yaw": wp["yaw"], "wait_scan": True},
                                timeout=28.0,
                            )
                            self._record_tracker_from_status(tracker, self.mgr.get_live_state(force=True)["status"], self._motors_desired_on or not (vacuum or brush))
                            if self.cancel_ev.is_set():
                                final_state = "cancelled"
                                final_msg = f"Stopped during {zname} (cancelled)"
                                return
                            if not rr.get("success") and rr.get("status") == "fault":
                                pre_snap = self.mgr.capture_snapshot()
                                if stripe_rec_tries < 2 and self._recover_disconnect(
                                    f"aligning {zname} stripe {idx + 1}",
                                    rearm_clean=True,
                                    vacuum=vacuum,
                                    brush=brush,
                                    profile="clean",
                                ):
                                    stripe_rec_tries += 1
                                    continue
                                fault_snapshot = pre_snap
                                final_state = "fault"
                                final_msg = f"Robot offline / disconnected during {zname}"
                                return
                            stripe_rec_tries = 0
                            idx += 1
                            continue

                        if self._waypoint_blocked_by_live_env(wp, clearance_m=0.18):
                            self.mgr.get_logger().info(
                                f"[LIVE_OBS_SKIP] Skipping occluded {zname} stripe wp {idx + 1} "
                                f"({wp['x']:.2f},{wp['y']:.2f}) inside newly mapped obstacle"
                            )
                            stripe_rec_tries = 0
                            idx += 1
                            continue

                        line_s = None if did_rc else ((stripes[idx - 1]["x"], stripes[idx - 1]["y"]) if idx > 0 else None)
                        stripe_d = math.hypot(wp["x"] - line_s[0], wp["y"] - line_s[1]) if line_s else 2.0
                        self.mgr.send_nav_goal(wp["x"], wp["y"], wp["yaw"], has_yaw=False, line_start=line_s)
                        st = self._wait_nav_done(
                            timeout_s=max(75.0, min(180.0, stripe_d * 18.0 + 35.0)),
                            tracker=tracker,
                            allow_eco=True,
                            vacuum=vacuum,
                            brush=brush,
                            goal_xy=(wp["x"], wp["y"]),
                        )
                        if st == "done:4":
                            consec_fail = 0
                            stripe_rec_tries = 0
                            idx += 1
                        elif st == "cancelled":
                            final_state = "cancelled"
                            final_msg = f"Stopped during {zname} (cancelled)"
                            return
                        elif st == "fault" and self.mgr.latest_status.get("wheel_drops"):
                            fault_snapshot = self.mgr.capture_snapshot()
                            final_state = "fault"
                            final_msg = f"Stopped during {zname} (wheel_drop)"
                            return
                        elif st == "fault":
                            pre_snap = self.mgr.capture_snapshot()
                            if stripe_rec_tries < 2 and self._recover_disconnect(
                                f"cleaning {zname} stripe {idx + 1}",
                                rearm_clean=True,
                                vacuum=vacuum,
                                brush=brush,
                                profile="clean",
                            ):
                                stripe_rec_tries += 1
                                continue
                            fault_snapshot = pre_snap
                            final_state = "fault"
                            final_msg = f"Robot offline / disconnected during {zname}"
                            return
                        else:
                            stripe_rec_tries = 0
                            consec_fail += 1
                            self.mgr.get_logger().warning(f"Skipping {zname} stripe {idx + 1} ({st}, consec={consec_fail})")
                            if consec_fail >= 3:
                                jump = min(idx + 3, len(stripes))
                                self.mgr.get_logger().warning(f"Bypassing blocked area in {zname}: stripe {idx + 1} -> {jump + 1}")
                                consec_fail = 0
                                idx = jump
                            else:
                                idx += 1
                finally:
                    if self.mgr.is_running():
                        sr = self.mgr.call_driver("POST", "/internal/diagnostics/segment_end", {}, timeout=5.0)
                        if sr.get("motion"):
                            room_metrics.append(sr["motion"])
                with self.lock:
                    self.completed_zones.add(zid)
                    self.active_phase = "done"
        except Exception as exc:
            fault_snapshot = self.mgr.capture_snapshot()
            final_state = "error"
            final_msg = f"Clean mission error: {exc}"
            self.mgr.get_logger().error(final_msg)
        finally:
            try:
                if self.mgr.is_running():
                    self.mgr.call_driver("POST", "/internal/vacuum_off", timeout=6.0)
                    self.mgr.call_driver("POST", "/internal/brush_off", timeout=6.0)
            except Exception:
                pass
            time.sleep(0.3)
            if final_state == "done" and dock_after and not self.cancel_ev.is_set() and not self.mgr.latest_status.get("wheel_drops"):
                if not self.mgr.get_live_state(force=True)["status"].get("engaged"):
                    self._ensure_engaged(max_tries=2)
                if self.mgr.latest_status.get("engaged"):
                    self.mgr.call_driver("POST", "/internal/profile", {"profile": "transit"}, timeout=5.0)
                    self._set_msg("Returning to dock...")
                    dr = self.mgr.dock_with_reconnect(context="final dock", cancel_ev=self.cancel_ev)
                    if dr.get("success"):
                        self.mgr.disengage()
                        final_msg = f"{final_msg} & docked"
                    else:
                        fault_snapshot = self.mgr.capture_snapshot()
                        final_state = "error"
                        final_msg = f"Clean finished but dock failed: {dr.get('message')}"
                        self.mgr.disengage()

            if entered_any_zone and final_state in ("done", "cancelled") and self.mgr.is_running():
                try:
                    self.mgr.call_driver("POST", "/internal/live_env/commit_furniture", {}, timeout=8.0)
                except Exception as exc:
                    self.mgr.get_logger().warning(f"Static furniture commit call failed: {exc}")
                    self._clear_ephemeral_live_env()
            else:
                self._clear_ephemeral_live_env()

            overall = summarize_run_motion(room_metrics)
            self.mgr.last_motion_summary = overall
            fault_code = None
            if final_state in ("fault", "error"):
                low_msg = final_msg.lower()
                if "wheel_drop" in low_msg or self.mgr.latest_status.get("wheel_drops"):
                    fault_code = "WHEEL_DROP"
                elif "uart" in low_msg:
                    fault_code = "UART_OFFLINE"
                elif "offline" in low_msg or "disconnected" in low_msg:
                    fault_code = "ROBOT_OFFLINE"
                elif "dock" in low_msg:
                    fault_code = "DOCK_FAILED"
                elif final_state == "error":
                    fault_code = "MISSION_ERROR"
                else:
                    fault_code = "ROBOT_FAULT"

            if self._eco_off_since is not None:
                self._eco_off_s += max(0.0, time.monotonic() - self._eco_off_since)
                self._eco_off_since = None
            ended_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            self.mgr.diag.save_run({
                "run_id": run_id,
                "started_at": started_at,
                "ended_at": ended_at,
                "version": ADDON_VERSION,
                "outcome": final_state,
                "fault_code": fault_code,
                "message": final_msg,
                "zones": list(self.active_zones),
                "wp_done": step_done,
                "wp_total": total_steps,
                "battery_start_pct": battery_start_pct,
                "battery_end_pct": float(self.mgr.latest_status.get("fuel_pct") or 0.0),
                "recharge_cycles": recharge_cycles,
                "cleaned_area_m2": tracker.cleaned_area_m2(),
                "eco_motor_off_s": round(self._eco_off_s, 1),
                "room_metrics": room_metrics,
                "overall_motion": overall,
            })
            self.mgr.get_logger().info(
                f"[MOTION_MISSION] run_id={run_id} outcome={final_state} dist={overall['distance_m']}m "
                f"stops={overall['stop_count']} ({overall['stops_per_min']}/min) "
                f"stopped={overall['stopped_pct']}% grade={overall['smoothness_grade']}"
            )
            with self.lock:
                self.state = final_state
                self.message = final_msg
            if final_state in ("fault", "error"):
                self.mgr.latch_error(
                    fault_code,
                    final_msg,
                    mission_info=self.get_status(),
                    room_metrics=room_metrics,
                    snapshot=fault_snapshot,
                )
            elif self.mgr.mqtt_bridge:
                self.mgr.mqtt_bridge.publish_state()

    def _set_msg(self, txt: str):
        with self.lock:
            self.message = txt


HTML_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__ROBOT_NAME__</title>
<style>
  :root{--bg:#0b1220;--panel:#111a2e;--border:#26334d;--text:#e2e8f0;--muted:#94a3b8;--accent:#38bdf8;--ok:#22c55e;--warn:#f59e0b;--danger:#ef4444}
  *{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--text);font-family:Inter,Segoe UI,sans-serif;padding:14px}
  .top{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;margin-bottom:10px}
  h2{margin:0;font-size:19px} .badges{display:flex;gap:8px;flex-wrap:wrap;font-size:12px}
  .badge{background:var(--panel);border:1px solid var(--border);border-radius:999px;padding:4px 10px}
  .badge.ok{border-color:#16a34a;color:#86efac} .badge.warn{border-color:#d97706;color:#fde68a}
  .layout{display:grid;grid-template-columns:1fr 330px;gap:14px;align-items:start}
  @media(max-width:980px){.layout{grid-template-columns:1fr}}
  .card{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:12px}
  .toolbar{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px;align-items:center}
  button{background:#1e293b;color:#f8fafc;border:1px solid #334155;border-radius:8px;padding:7px 11px;cursor:pointer;font-weight:600;font-size:12px}
  button:hover{background:#334155} button.active{background:#0284c7;border-color:#7dd3fc}
  button.primary{background:#0369a1;border-color:#38bdf8} button.ok{background:#166534;border-color:#22c55e}
  button.danger{background:#7f1d1d;border-color:#ef4444} button.sm{padding:4px 8px;font-size:11px}
  .map-wrap{display:flex;justify-content:center;align-items:flex-start;background:#070d18;border:1px solid var(--border);border-radius:10px;padding:8px;overflow:auto;max-height:75vh}
  canvas{background:#070d18;border-radius:6px;width:auto;height:auto;max-width:100%;max-height:70vh;cursor:crosshair;display:block;flex-shrink:0;image-rendering:pixelated}
  details.sec{margin-top:8px;border:1px solid #1e293b;border-radius:8px;padding:6px 8px;background:#0b1220}
  details.sec>summary{cursor:pointer;font-size:13px;font-weight:700;color:#cbd5e1;display:flex;justify-content:space-between;align-items:center;list-style:none}
  details.sec>summary::-webkit-details-marker{display:none}
  .legend{display:flex;gap:10px;flex-wrap:wrap;font-size:11px;color:var(--muted);margin-top:6px;align-items:center}
  .lchip{display:inline-flex;align-items:center;gap:4px}
  .lswatch{width:12px;height:4px;border-radius:2px;display:inline-block}
  h3{margin:10px 0 6px;font-size:14px;color:#cbd5e1;display:flex;justify-content:space-between;align-items:center}
  .list{display:flex;flex-direction:column;gap:5px;max-height:240px;overflow-y:auto}
  .item{display:flex;align-items:center;justify-content:space-between;gap:6px;background:#0f172a;border:1px solid #1e293b;border-radius:8px;padding:6px 8px;font-size:12px}
  .item label{display:flex;align-items:center;gap:6px;cursor:pointer;flex:1}
  .dot{width:10px;height:10px;border-radius:50%;display:inline-block}
  .drawbar{display:none;background:#172554;border:1px solid #3b82f6;border-radius:8px;padding:8px;margin-bottom:8px;gap:6px;flex-wrap:wrap;align-items:center;font-size:12px}
  .drawbar.show{display:flex}
  input[type=text]{background:#0b1220;border:1px solid #334155;color:#f8fafc;border-radius:6px;padding:5px 8px;font-size:12px}
  .sub{font-size:11px;color:var(--muted);margin-top:4px}
</style></head><body>
<div class="top">
  <h2>__ROBOT_NAME__ Control</h2>
  <div class="badges" id="badges">Loading...</div>
</div>

<div id="err_banner" style="display:none;background:#450a0a;border:1px solid #ef4444;border-radius:10px;padding:10px 12px;margin-bottom:10px;font-size:12px;justify-content:space-between;align-items:center;gap:10px">
  <div><strong style="color:#fca5a5">ERROR LATCHED:</strong> <span id="err_txt"></span></div>
  <button class="danger sm" onclick="callApi('api/error/clear')">Clear Error</button>
</div>

<div class="layout">
  <div class="card">
    <div class="toolbar">
      <button id="m_select" class="active" onclick="setMode('select')">Select Rooms</button>
      <button id="m_nav" onclick="setMode('nav')">Navigate Here</button>
      <button id="m_ko" onclick="setMode('draw_ko')">+ Draw Keep-Out</button>
      <button id="m_div" onclick="setMode('draw_divider')">+ Add Room Divider</button>
      <span style="flex:1"></span>
      <button class="primary" onclick="callApi('api/mapping/start',{mode:'stock_clean'})">Map Home</button>
      <button class="ok" onclick="saveMap()">Save Map</button>
      <button onclick="callApi('api/mapping/stop',{})">Stop Map</button>
      <button onclick="callApi('api/engage')">Engage</button>
      <button onclick="callApi('api/undock')">Undock</button>
      <button onclick="callApi('api/dock')">Dock</button>
      <button class="danger" onclick="callApi('api/stop')">STOP</button>
      <button onclick="callApi('api/disengage')">Disengage</button>
      <button onclick="openCalib()">Calibrate</button>
      <span style="display:inline-flex;gap:3px;align-items:center;margin-left:4px">
        <button class="sm" onclick="setZoom(zoomFactor-0.25)" title="Zoom Out">-</button>
        <span id="zoom_lbl" class="sub" style="margin:0 2px;min-width:34px;text-align:center">100%</span>
        <button class="sm" onclick="setZoom(zoomFactor+0.25)" title="Zoom In">+</button>
        <button class="sm" onclick="setZoom(1)" title="Reset Zoom">1:1</button>
      </span>
    </div>
    <div id="calib_modal" style="display:none;background:#0f172a;border:1px solid #38bdf8;border-radius:10px;padding:12px;margin-bottom:10px;font-size:12px">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
        <strong>Robot Kinematics Calibration (4-Step Wizard)</strong>
        <button class="sm" onclick="closeCalib()">Close</button>
      </div>
      <div class="sub" id="calib_status" style="margin-bottom:8px;color:#cbd5e1">Ready</div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:8px;margin-bottom:10px">
        <div class="item" style="flex-direction:column;align-items:stretch">
          <strong>1. Right Side Flush</strong>
          <span class="sub">Place right side flat against wall (0 mm gap).</span>
          <div style="display:flex;justify-content:space-between;align-items:center;margin-top:4px">
            <span id="cal_rw" class="sub">--</span>
            <button class="sm primary" onclick="runCalibStep('right_wall')">Measure Right</button>
          </div>
        </div>
        <div class="item" style="flex-direction:column;align-items:stretch">
          <strong>2. Front Bumper Flush</strong>
          <span class="sub">Place flat front bumper flush against wall.</span>
          <div style="display:flex;justify-content:space-between;align-items:center;margin-top:4px">
            <span id="cal_fw" class="sub">--</span>
            <button class="sm primary" onclick="runCalibStep('front_wall')">Measure Front</button>
          </div>
        </div>
        <div class="item" style="flex-direction:column;align-items:stretch">
          <strong>3. Back Edge Flush</strong>
          <span class="sub">Place flat back edge flush against wall.</span>
          <div style="display:flex;justify-content:space-between;align-items:center;margin-top:4px">
            <span id="cal_bw" class="sub">--</span>
            <button class="sm primary" onclick="runCalibStep('rear_wall')">Measure Rear</button>
          </div>
        </div>
        <div class="item" style="flex-direction:column;align-items:stretch">
          <strong>4. 360° Clear-Floor Spin</strong>
          <span class="sub">Place in clear space near walls; spins in place ~36s.</span>
          <div style="display:flex;justify-content:space-between;align-items:center;margin-top:4px">
            <span id="cal_sp" class="sub">--</span>
            <button class="sm primary" onclick="runCalibStep('spin')">Run 360° Spin</button>
          </div>
        </div>
      </div>
      <div id="calib_summary" style="background:#070d18;border:1px solid #1e293b;border-radius:8px;padding:8px;margin-bottom:8px;font-family:monospace;font-size:11px;white-space:pre-wrap"></div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
        <button class="ok sm" onclick="applyCalib()">Save &amp; Apply (#GEOM)</button>
        <button class="danger sm" onclick="resetCalib()">Reset Defaults</button>
        <button class="sm" onclick="toggleCpp()">Show C++ Snippet</button>
      </div>
      <pre id="calib_cpp" style="display:none;background:#070d18;border:1px solid #1e293b;border-radius:6px;padding:8px;margin-top:8px;font-size:11px;overflow-x:auto"></pre>
    </div>
    <div id="drawbar" class="drawbar">
      <span id="draw_hint">Click corners on map (3+ points)</span>
      <input id="draw_name" type="text" placeholder="Zone name..." />
      <button id="draw_save_btn" class="ok sm" onclick="finishPoly()">Save Zone</button>
      <button class="sm" onclick="polyPts.pop();draw()">Undo Point</button>
      <button class="danger sm" onclick="setMode('select')">Cancel</button>
    </div>
    <div class="map-wrap" id="map_wrap"><canvas id="cv"></canvas></div>
    <div class="legend">
      <span class="lchip"><span class="lswatch" style="background:#f59e0b"></span>To-Go Edge</span>
      <span class="lchip"><span class="lswatch" style="background:#22d3ee"></span>To-Go Sweep</span>
      <span class="lchip"><span class="lswatch" style="background:#64748b"></span>Transit</span>
      <span class="lchip"><span class="lswatch" style="background:#fb923c"></span>Simulated Path</span>
      <span class="lchip"><span class="lswatch" style="background:#4ade80"></span>Actual Path</span>
      <span class="lchip"><span class="lswatch" style="background:rgba(34,197,94,0.65);height:10px"></span>Cleaned Brush Area</span>
    </div>
    <div class="sub" id="foot">Click the map to select zones, draw keep-out areas, or set a navigation goal.</div>
  </div>

  <div class="card">
    <div id="mission_box" style="font-size:12px;background:#0f172a;border:1px solid #1e293b;border-radius:8px;padding:8px">
      <strong>Mission:</strong> <span id="mission_txt">Idle</span>
      <div class="sub" id="motion_txt" style="margin-top:4px"></div>
    </div>

    <details open class="sec" id="sec_rooms">
      <summary><span>Rooms (<span id="rooms_cnt">0</span>)</span><button class="sm" onclick="event.preventDefault();event.stopPropagation();resetRooms()">Merge All</button></summary>
      <div class="item" style="margin-top:6px"><label><input type="checkbox" id="rooms_select_all" onchange="toggleAllRooms(this.checked)"><strong>Select / Deselect All</strong></label></div>
      <div class="list" id="rooms_list" style="margin-top:5px"></div>
      <div class="sub" style="margin-top:6px"><label style="display:inline-flex;align-items:center;gap:5px;cursor:pointer"><input type="checkbox" id="quiet_test_cb" checked> Quiet Test (No Vac/Brush)</label></div>
      <div class="toolbar" style="margin-top:6px;margin-bottom:4px">
        <button onclick="previewClean()">Preview Path</button>
        <button onclick="simClean()">Simulate</button>
        <button class="ok" onclick="startClean(false)">Clean Selected</button>
        <button class="primary" onclick="startClean(true)">Clean All</button>
      </div>
      <div class="sub" id="preview_stats"></div>
    </details>

    <details open class="sec" id="sec_divs">
      <summary><span>Room Dividers (<span id="div_cnt">0</span>)</span></summary>
      <div class="list" id="div_list" style="margin-top:6px"></div>
    </details>

    <details open class="sec" id="sec_ko">
      <summary><span>Keep-Out Zones (<span id="ko_cnt">0</span>)</span><span id="ko_sync" class="badge" style="font-size:10px">--</span></summary>
      <div class="list" id="ko_list" style="margin-top:6px"></div>
    </details>
  </div>
</div>

<script>
const cv = document.getElementById('cv'), ctx = cv.getContext('2d'), mapWrap = document.getElementById('map_wrap');
let meta = null, mapImg = new Image(), cleanedImg = new Image(), st = {}, zones = {cleaning_zones:[], keepout_zones:[], room_dividers:[]}, S = 3;
let mode = 'select', selectedRooms = new Set(), polyPts = [], hoverWorld = null, preview = null, lastMapRefresh = 0, lastStackMode = 'standby';
let zoomFactor = 1.0, baseDispW = 0, baseDispH = 0, lastCleanedVer = -1;
mapImg.src = 'api/map.png';
mapImg.onload = () => draw();
cleanedImg.onload = () => draw();

function applyZoomLayout() {
  if (!cv.width || !cv.height) return;
  if (zoomFactor <= 1.001 && zoomFactor >= 0.999) {
    cv.style.width = 'auto'; cv.style.height = 'auto';
    cv.style.maxWidth = '100%'; cv.style.maxHeight = '70vh';
    const r = cv.getBoundingClientRect();
    if (r.width > 20 && r.height > 20) { baseDispW = r.width; baseDispH = r.height; }
  } else {
    if (!baseDispW || !baseDispH) {
      const r = cv.getBoundingClientRect();
      baseDispW = (r.width > 20 ? r.width : cv.width);
      baseDispH = (r.height > 20 ? r.height : cv.height);
    }
    cv.style.maxWidth = 'none'; cv.style.maxHeight = 'none';
    cv.style.width = Math.round(baseDispW * zoomFactor) + 'px';
    cv.style.height = Math.round(baseDispH * zoomFactor) + 'px';
  }
  const zl = document.getElementById('zoom_lbl');
  if (zl) zl.innerText = Math.round(zoomFactor * 100) + '%';
}
function setZoom(z) {
  zoomFactor = Math.max(0.5, Math.min(4.0, Math.round(z * 4) / 4));
  applyZoomLayout();
}
mapWrap.addEventListener('wheel', (ev) => {
  ev.preventDefault();
  setZoom(zoomFactor + (ev.deltaY < 0 ? 0.25 : -0.25));
}, {passive: false});
window.addEventListener('resize', () => { if (Math.abs(zoomFactor - 1.0) < 0.01) applyZoomLayout(); });

async function loadMeta() {
  meta = await (await fetch('api/meta')).json();
  S = Math.max(2, Math.min(4, Math.floor(1400 / Math.max(meta.width, meta.height))));
  cv.width = meta.width * S; cv.height = meta.height * S;
  cv.style.aspectRatio = `${cv.width} / ${cv.height}`;
  baseDispW = 0; baseDispH = 0;
  setTimeout(applyZoomLayout, 50);
}

async function init() {
  await loadMeta();
  await refreshZones();
  await poll();
  setInterval(poll, 750);
}

async function refreshZones() {
  zones = await (await fetch('api/zones')).json();
  const validIds = new Set((zones.cleaning_zones || []).map(z => z.id));
  for (const id of Array.from(selectedRooms)) {
    if (!validIds.has(id)) selectedRooms.delete(id);
  }
  renderLists();
  draw();
}

async function poll() {
  try {
    st = await (await fetch('api/state')).json();
    if (st.preview && st.preview.segments && st.preview.segments.length && (!preview || (st.mission && st.mission.state === 'running'))) preview = st.preview;
    const m = st.mission || {};
    const cver = Number(m.cleaned_version || 0);
    if (cver !== lastCleanedVer) {
      lastCleanedVer = cver;
      cleanedImg.src = 'api/cleaned.png?v=' + cver + '_' + Date.now();
    }
    const now = Date.now();
    if (st.stack_mode === 'mapping' && (now - lastMapRefresh) > 2000) {
      lastMapRefresh = now;
      mapImg.src = 'api/map.png?t=' + now;
    } else if (lastStackMode === 'mapping' && st.stack_mode !== 'mapping') {
      await loadMeta();
      mapImg.src = 'api/map.png?t=' + now;
    }
    lastStackMode = st.stack_mode || 'standby';
    renderStatus();
    draw();
  } catch(e) {}
}

async function saveMap() {
  const r = await callApi('api/mapping/save', {});
  await loadMeta();
  mapImg.src = 'api/map.png?t=' + Date.now();
  if (r.dock_calibration) {
    document.getElementById('foot').innerText = `${r.message} | Dock cal: wall=${r.dock_calibration.dock_wall_target_m}m rear=${r.dock_calibration.dock_rear_angle_deg}deg`;
  }
}

async function callApi(url, body=null, method='POST') {
  const opt = body ? {method, headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)} : {method};
  const r = await (await fetch(url, opt)).json();
  if (r && r.message) document.getElementById('foot').innerText = r.message;
  poll();
  return r;
}

function setMode(m) {
  mode = m; polyPts = []; hoverWorld = null;
  ['m_select','m_nav','m_ko','m_div'].forEach(id => document.getElementById(id).classList.remove('active'));
  const mapBtn = {select:'m_select', nav:'m_nav', draw_ko:'m_ko', draw_divider:'m_div'};
  document.getElementById(mapBtn[m]).classList.add('active');
  const db = document.getElementById('drawbar');
  const isDraw = (m === 'draw_ko' || m === 'draw_divider');
  db.classList.toggle('show', isDraw);
  const isDiv = (m === 'draw_divider');
  document.getElementById('draw_hint').innerText = isDiv
    ? 'Click start & end points between walls to split a room (2 clicks)'
    : 'Click corners on map (3+ points)';
  document.getElementById('draw_name').style.display = isDiv ? 'none' : '';
  document.getElementById('draw_save_btn').style.display = isDiv ? 'none' : '';
  if (!isDiv) document.getElementById('draw_name').value = 'Keep-Out';
  draw();
}

function worldToCanvas(wx, wy) {
  const col = (wx - meta.origin[0]) / meta.resolution;
  const rowFromTop = meta.height - 1 - ((wy - meta.origin[1]) / meta.resolution);
  return [col * S, rowFromTop * S];
}
function canvasToWorld(px, py) {
  const col = px / S;
  const rowFromTop = py / S;
  return [meta.origin[0] + col * meta.resolution, meta.origin[1] + (meta.height - 1 - rowFromTop) * meta.resolution];
}

function pointInPoly(x, y, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0], yi = poly[i][1], xj = poly[j][0], yj = poly[j][1];
    if (((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / ((yj - yi) || 1e-9) + xi)) inside = !inside;
  }
  return inside;
}

cv.addEventListener('mousemove', (ev) => {
  if (!meta || mode !== 'draw_divider' || polyPts.length !== 1) return;
  const r = cv.getBoundingClientRect();
  const px = (ev.clientX - r.left) * (cv.width / r.width);
  const py = (ev.clientY - r.top) * (cv.height / r.height);
  hoverWorld = canvasToWorld(px, py);
  draw();
});
cv.addEventListener('mouseleave', () => {
  if (hoverWorld) { hoverWorld = null; draw(); }
});

cv.addEventListener('click', async (ev) => {
  if (!meta) return;
  const r = cv.getBoundingClientRect();
  const px = (ev.clientX - r.left) * (cv.width / r.width);
  const py = (ev.clientY - r.top) * (cv.height / r.height);
  const [wx, wy] = canvasToWorld(px, py);
  if (mode === 'nav') {
    callApi('api/navigate', {x: wx, y: wy, yaw: 0.0, has_yaw: false});
  } else if (mode === 'draw_ko') {
    polyPts.push([Number(wx.toFixed(3)), Number(wy.toFixed(3))]);
    draw();
  } else if (mode === 'draw_divider') {
    polyPts.push([Number(wx.toFixed(3)), Number(wy.toFixed(3))]);
    if (polyPts.length >= 2) {
      const pts = [polyPts[0], polyPts[1]];
      setMode('select');
      await callApi('api/zones/dividers', {points: pts});
      await refreshZones();
    } else {
      draw();
    }
  } else if (mode === 'select') {
    for (const z of zones.cleaning_zones) {
      if (pointInPoly(wx, wy, z.polygon)) {
        if (selectedRooms.has(z.id)) selectedRooms.delete(z.id); else selectedRooms.add(z.id);
        renderLists(); draw(); break;
      }
    }
  }
});

async function finishPoly() {
  if (polyPts.length < 3) { alert('Need at least 3 points'); return; }
  const name = document.getElementById('draw_name').value.trim() || 'Keep-Out';
  await callApi('api/zones/keepout', {name, enabled: true, polygon: polyPts});
  setMode('select');
  await refreshZones();
}

async function toggleKeepout(id) {
  await callApi(`api/zones/keepout/${id}/toggle`, {});
  await refreshZones();
}
async function delKeepout(id) {
  await callApi(`api/zones/keepout/${id}`, null, 'DELETE');
  await refreshZones();
}
async function renameRoom(id, curName) {
  const nm = prompt('Room name:', curName || '');
  if (!nm || !nm.trim()) return;
  await callApi(`api/zones/rooms/${id}/rename`, {name: nm.trim()});
  await refreshZones();
}
async function delDivider(id) {
  await callApi(`api/zones/dividers/${id}`, null, 'DELETE');
  await refreshZones();
}
async function resetRooms() {
  if (!confirm('Remove all room dividers and merge into Whole Floor?')) return;
  selectedRooms.clear();
  await callApi('api/zones/reset_rooms', {});
  await refreshZones();
}
async function previewClean() {
  const ids = Array.from(selectedRooms);
  const res = await callApi('api/preview_coverage', {zone_ids: ids});
  preview = res;
  simPath = null;
  document.getElementById('preview_stats').innerText = '';
  document.getElementById('foot').innerText = 'Route preview updated on map.';
  draw();
}
let simPath = null;
async function simClean() {
  const ids = Array.from(selectedRooms);
  const res = await callApi('api/simulate_plan', {zone_ids: ids});
  if (res.preview) preview = res.preview;
  simPath = res.sim_path || null;
  const sm = res.summary || {};
  document.getElementById('preview_stats').innerText =
    `Sim: ${sm.dur_s||0}s, ${sm.dist_m||0}m, col=${sm.collisions||0}, mean=${sm.sim_mean_cm||0}cm, p90=${sm.sim_p90_cm||0}cm`;
  document.getElementById('foot').innerText = 'Kinematic simulation overlay rendered on map.';
  draw();
}
async function startClean(all) {
  const ids = all ? [] : Array.from(selectedRooms);
  const quiet = !!document.getElementById('quiet_test_cb')?.checked;
  const res = await callApi('api/clean_zones', {zone_ids: ids, vacuum: !quiet, brush: !quiet, dock_after: true});
  if (res.stats) document.getElementById('preview_stats').innerText = `Cleaning ${res.stats.waypoint_count} pts`;
}

function syncSelectAllBox() {
  const sa = document.getElementById('rooms_select_all');
  if (!sa) return;
  const total = (zones.cleaning_zones || []).length;
  const sel = selectedRooms.size;
  sa.checked = (total > 0 && sel === total);
  sa.indeterminate = (sel > 0 && sel < total);
}
function toggleAllRooms(checked) {
  selectedRooms.clear();
  if (checked) {
    for (const z of (zones.cleaning_zones || [])) selectedRooms.add(z.id);
  }
  renderLists();
  draw();
}

function renderLists() {
  document.getElementById('rooms_cnt').innerText = (zones.cleaning_zones || []).length;
  document.getElementById('div_cnt').innerText = (zones.room_dividers || []).length;
  document.getElementById('ko_cnt').innerText = (zones.keepout_zones || []).length;
  const rl = document.getElementById('rooms_list'); rl.innerHTML = '';
  for (const z of zones.cleaning_zones) {
    const chk = selectedRooms.has(z.id) ? 'checked' : '';
    const d = document.createElement('div'); d.className = 'item';
    const lbl = document.createElement('label');
    const cb = document.createElement('input'); cb.type = 'checkbox'; cb.checked = !!chk;
    cb.onchange = () => { if (cb.checked) selectedRooms.add(z.id); else selectedRooms.delete(z.id); syncSelectAllBox(); draw(); };
    const dot = document.createElement('span'); dot.className = 'dot'; dot.style.background = z.color || '#38bdf8';
    lbl.appendChild(cb); lbl.appendChild(dot);
    lbl.appendChild(document.createTextNode(z.area_m2 ? `${z.name} (${z.area_m2}m\u00b2)` : z.name));
    const btn = document.createElement('button'); btn.className = 'sm'; btn.textContent = 'Rename';
    btn.onclick = () => renameRoom(z.id, z.name);
    d.appendChild(lbl); d.appendChild(btn);
    rl.appendChild(d);
  }
  syncSelectAllBox();
  const dl = document.getElementById('div_list'); dl.innerHTML = '';
  (zones.room_dividers || []).forEach((dv, idx) => {
    const d = document.createElement('div'); d.className = 'item';
    const sp = document.createElement('span'); sp.style.flex = '1';
    const p0 = (dv.points || [[0,0]])[0], p1 = (dv.points || [[0,0]])[1] || p0;
    sp.textContent = `Divider ${idx+1} (${p0[0].toFixed(1)},${p0[1].toFixed(1)}\u2192${p1[0].toFixed(1)},${p1[1].toFixed(1)})`;
    const btn = document.createElement('button'); btn.className = 'danger sm'; btn.textContent = 'X';
    btn.onclick = () => delDivider(dv.id);
    d.appendChild(sp); d.appendChild(btn);
    dl.appendChild(d);
  });
  const kl = document.getElementById('ko_list'); kl.innerHTML = '';
  for (const k of zones.keepout_zones) {
    const d = document.createElement('div'); d.className = 'item';
    const on = k.enabled !== false;
    d.innerHTML = `<span style="flex:1">${k.name}</span><button class="${on?'ok':'sm'} sm" onclick="toggleKeepout('${k.id}')">${on?'ON':'OFF'}</button><button class="danger sm" onclick="delKeepout('${k.id}')">X</button>`;
    kl.appendChild(d);
  }
}

function renderStatus() {
  const s = st.status || {};
  const m = st.mission || {};
  const ks = st.keepout_sync || {};
  const err = st.error_state || null;
  const navLbl = err ? 'ERROR' : ((st.nav_state === 'standby' || !st.nav_state) ? 'Standby' : st.nav_state);
  document.getElementById('badges').innerHTML =
    `<span class="badge">v${st.version||'?'}</span>` +
    `<span class="badge ${s.engaged?'ok':''}">Engaged: ${!!s.engaged}</span>` +
    `<span class="badge">Battery: ${Math.round(s.fuel_pct||0)}%${s.raw_fuel_pct ? ' (raw ' + Math.round(s.raw_fuel_pct) + '%)' : ''} ${s.ext_pwr?'(Docked)':''}</span>` +
    `<span class="badge ${err?'warn':''}">Nav: ${navLbl}</span>` +
    `<span class="badge">Vac/Brush: ${s.vac_rpm||0}/${s.brush_rpm||0} RPM</span>` +
    `<span class="badge">LDS: ${s.valid_rays||0} (${s.lds_hz||0}Hz${s.lds_source && s.lds_source !== 'unknown' ? ' ' + s.lds_source : ''})</span>`;
  document.getElementById('mission_txt').innerText = `${m.state||'idle'} - ${m.message||''}`;
  const lm = st.last_motion || null;
  document.getElementById('motion_txt').innerText = lm
    ? `Motion: ${lm.smoothness_grade} | dist=${lm.distance_m}m | stops=${lm.stop_count} (${lm.stops_per_min}/min) | stopped=${lm.stopped_pct}%`
    : '';
  const eb = document.getElementById('err_banner');
  if (err) {
    const q = err.clearances || {};
    const p = err.pose || [];
    eb.style.display = 'flex';
    document.getElementById('err_txt').innerText =
      `[${err.code}] ${err.message} | pose=[${(p[0]||0).toFixed(2)}, ${(p[1]||0).toFixed(2)}] ` +
      `| clr(f/l/r/b)=${q.fwd??'-'}/${q.left??'-'}/${q.right??'-'}/${q.rear??'-'}m`;
  } else {
    eb.style.display = 'none';
  }
  const kb = document.getElementById('ko_sync');
  kb.innerText = ks.ok ? (st.nav_state === 'standby' ? 'Standby' : 'Nav2 Synced') : (ks.message || 'Pending');
  kb.className = 'badge ' + (ks.ok ? 'ok' : 'warn');
}

function drawPoly(poly, fill, stroke, dash=[]) {
  if (!poly || poly.length < 2) return;
  ctx.save(); ctx.beginPath();
  poly.forEach((p, idx) => { const [x,y] = worldToCanvas(p[0], p[1]); if(idx===0) ctx.moveTo(x,y); else ctx.lineTo(x,y); });
  if (poly.length >= 3) ctx.closePath();
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  ctx.setLineDash(dash); ctx.strokeStyle = stroke; ctx.lineWidth = 2; ctx.stroke();
  ctx.restore();
}

function segPhaseRank(ph) {
  if (ph === 'edge' || ph === 'edge_rev' || ph === 'edge_reengage' || ph === 'transit') return 0;
  if (ph === 'furniture' || ph === 'furniture_rev' || ph === 'furniture_reengage' || ph === 'transit_furniture') return 1;
  if (ph === 'stripe' || ph === 'transit_stripe') return 2;
  return -1;
}

function isSegCompleted(seg, m) {
  if (!m || !m.actual_path || !m.actual_path.length) return false;
  if (m.state === 'done') return true;
  const ph = seg[2] || '';
  const zid = seg[3] || '';
  const wseq = Number(seg[4] ?? -1);
  if (zid && Array.isArray(m.completed_zones) && m.completed_zones.includes(zid)) return true;
  if (zid && zid === m.active_zone_id) {
    const actMap = { edge: 0, furniture: 1, stripe: 2, done: 3 };
    const actRank = (m.active_phase in actMap) ? actMap[m.active_phase] : -1;
    if (actRank < 0) return false;
    if (actRank === 3) return true;
    const segRank = segPhaseRank(ph);
    if (segRank < 0) return false;
    if (segRank < actRank) return true;
    if (segRank > actRank) return false;
    return (wseq >= 0) ? (wseq < Number(m.phase_wp_seq || 0)) : (Number(m.phase_wp_seq || 0) > 0);
  }
  return false;
}

function draw() {
  if (!meta) return;
  const s = st.status || {};
  const m = st.mission || {};
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (mapImg.complete) {
    ctx.save();
    ctx.imageSmoothingEnabled = false; ctx.drawImage(mapImg, 0, 0, cv.width, cv.height); ctx.restore();
  }
  if (cleanedImg.complete && cleanedImg.naturalWidth > 0 && Number(m.cleaned_version || 0) > 0) {
    ctx.save();
    ctx.imageSmoothingEnabled = false; ctx.drawImage(cleanedImg, 0, 0, cv.width, cv.height); ctx.restore();
  }
  for (const z of zones.cleaning_zones) {
    const sel = selectedRooms.has(z.id);
    const col = z.color || '#38bdf8';
    drawPoly(z.polygon, sel ? col+'55' : col+'22', sel ? '#ffffff' : col, sel ? [] : [4,4]);
    const lx = (z.label_xy && z.label_xy.length >= 2) ? z.label_xy[0] : z.polygon.reduce((a,p)=>a+p[0],0)/z.polygon.length;
    const ly = (z.label_xy && z.label_xy.length >= 2) ? z.label_xy[1] : z.polygon.reduce((a,p)=>a+p[1],0)/z.polygon.length;
    const [tx, ty] = worldToCanvas(lx, ly);
    ctx.save(); ctx.font = 'bold 12px Inter,sans-serif'; ctx.textAlign = 'center';
    ctx.strokeStyle = 'rgba(7,13,24,0.85)'; ctx.lineWidth = 3; ctx.strokeText(z.name, tx, ty);
    ctx.fillStyle = '#e2e8f0'; ctx.fillText(z.name, tx, ty);
    ctx.restore();
  }
  for (const dv of (zones.room_dividers || [])) {
    const pts = dv.points || [];
    if (pts.length < 2) continue;
    ctx.save(); ctx.beginPath();
    pts.forEach((pt, idx) => { const [x,y] = worldToCanvas(pt[0], pt[1]); if(idx===0) ctx.moveTo(x,y); else ctx.lineTo(x,y); });
    ctx.setLineDash([6,4]); ctx.strokeStyle = '#facc15'; ctx.lineWidth = 2.5; ctx.stroke();
    ctx.setLineDash([]); ctx.fillStyle = '#facc15';
    pts.forEach(pt => { const [x,y] = worldToCanvas(pt[0], pt[1]); ctx.beginPath(); ctx.arc(x,y,3.5,0,Math.PI*2); ctx.fill(); });
    ctx.restore();
  }
  for (const k of zones.keepout_zones) {
    const on = k.enabled !== false;
    drawPoly(k.polygon, on ? 'rgba(239,68,68,0.38)' : 'rgba(148,163,184,0.12)', on ? '#ef4444' : '#64748b', on ? [] : [5,5]);
  }
  if (preview && preview.segments) {
    ctx.save(); ctx.lineWidth = 1.6;
    for (const seg of preview.segments) {
      if (isSegCompleted(seg, m)) continue;
      const [x1,y1] = worldToCanvas(seg[0][0], seg[0][1]);
      const [x2,y2] = worldToCanvas(seg[1][0], seg[1][1]);
      const ph = seg[2] || '';
      ctx.setLineDash((ph.startsWith('transit') || ph.endsWith('_rev')) ? [3,3] : []);
      ctx.strokeStyle = (ph === 'edge' || ph === 'furniture') ? '#f59e0b' : ((ph === 'edge_rev' || ph === 'furniture_rev') ? '#fb923c' : ((ph === 'edge_reengage' || ph === 'furniture_reengage') ? '#2dd4bf' : (ph.startsWith('transit') ? '#64748b' : '#22d3ee')));
      ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2); ctx.stroke();
    }
    ctx.restore();
  }
  if (st.nav_state === 'navigating' && Array.isArray(s.active_nav_path) && s.active_nav_path.length >= 2) {
    ctx.save();
    ctx.setLineDash([5,3]); ctx.lineWidth = 2.0; ctx.strokeStyle = '#f472b6';
    ctx.beginPath();
    s.active_nav_path.forEach((pt, i) => { const [x,y] = worldToCanvas(pt[0], pt[1]); if (i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y); });
    ctx.stroke();
    ctx.restore();
  }
  if (simPath && simPath.length >= 2) {
    ctx.save();
    ctx.setLineDash([4,2]); ctx.lineWidth = 1.8; ctx.strokeStyle = 'rgba(251,146,60,0.85)';
    ctx.beginPath();
    simPath.forEach((pt, i) => { const [x,y] = worldToCanvas(pt[0], pt[1]); if (i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y); });
    ctx.stroke();
    ctx.restore();
  }
  if (m.actual_path && m.actual_path.length >= 2) {
    ctx.save();
    for (let i = 1; i < m.actual_path.length; i++) {
      const a = m.actual_path[i - 1], b = m.actual_path[i];
      const [x1,y1] = worldToCanvas(a[0], a[1]);
      const [x2,y2] = worldToCanvas(b[0], b[1]);
      const isClean = (b[2] === 1 || a[2] === 1);
      ctx.setLineDash(isClean ? [] : [3,3]);
      ctx.lineWidth = isClean ? 2.2 : 1.3;
      ctx.strokeStyle = isClean ? '#4ade80' : '#94a3b8';
      ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2); ctx.stroke();
    }
    ctx.restore();
  }
  if (mode === 'draw_divider' && polyPts.length === 1) {
    const [x1,y1] = worldToCanvas(polyPts[0][0], polyPts[0][1]);
    ctx.save(); ctx.fillStyle = '#facc15'; ctx.beginPath(); ctx.arc(x1,y1,4,0,Math.PI*2); ctx.fill();
    if (hoverWorld) {
      const [x2,y2] = worldToCanvas(hoverWorld[0], hoverWorld[1]);
      ctx.setLineDash([5,4]); ctx.strokeStyle = '#facc15'; ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2); ctx.stroke();
    }
    ctx.restore();
  } else if (polyPts.length) {
    drawPoly(polyPts, 'rgba(56,189,248,0.2)', '#38bdf8', [3,3]);
  }

  const p = s.amcl || s.odom || [0,0,0];
  const th = p[2] || 0;
  ctx.fillStyle = '#38bdf8';
  for (const pt of (st.scan || [])) {
    const [sx, sy] = worldToCanvas(pt[0], pt[1]);
    ctx.fillRect(sx-1.5, sy-1.5, 3, 3);
  }
  const cth = Math.cos(th), sth = Math.sin(th);
  const botPt = (lx, ly) => worldToCanvas(p[0] + lx*cth - ly*sth, p[1] + lx*sth + ly*cth);
  const hull = [
    [0.162, 0.145], [0.162, -0.145], [0.145, -0.168], [0.0, -0.168],
    [-0.062, -0.150], [-0.115, -0.115], [-0.150, -0.062], [-0.162, 0.0],
    [-0.150, 0.062], [-0.115, 0.115], [-0.062, 0.150], [0.0, 0.168], [0.145, 0.168]
  ];
  ctx.save(); ctx.beginPath();
  hull.forEach((pt, i) => { const [hx, hy] = botPt(pt[0], pt[1]); if(i===0) ctx.moveTo(hx,hy); else ctx.lineTo(hx,hy); });
  ctx.closePath();
  ctx.fillStyle = '#f43f5e'; ctx.fill();
  ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.5; ctx.stroke();
  const brush = [[0.085, 0.135], [0.135, 0.135], [0.135, -0.135], [0.085, -0.135]];
  ctx.beginPath();
  brush.forEach((pt, i) => { const [bx, by] = botPt(pt[0], pt[1]); if(i===0) ctx.moveTo(bx,by); else ctx.lineTo(bx,by); });
  ctx.closePath();
  ctx.fillStyle = '#38bdf8'; ctx.fill();
  const [rx, ry] = worldToCanvas(p[0], p[1]);
  ctx.fillStyle = '#ffffff'; ctx.beginPath(); ctx.arc(rx, ry, 2.2, 0, Math.PI*2); ctx.fill();
  const [ax, ay] = botPt(0.24, 0.0);
  ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(rx, ry); ctx.lineTo(ax, ay); ctx.stroke();
  ctx.restore();
}

let calibTimer = null;
function openCalib() {
  document.getElementById('calib_modal').style.display = 'block';
  refreshCalib();
}
function closeCalib() {
  document.getElementById('calib_modal').style.display = 'none';
  if (calibTimer) { clearTimeout(calibTimer); calibTimer = null; }
}
function toggleCpp() {
  const el = document.getElementById('calib_cpp');
  el.style.display = (el.style.display === 'none') ? 'block' : 'none';
}
async function refreshCalib() {
  try {
    const c = await (await fetch('api/calibration')).json();
    const d = c.draft || {};
    document.getElementById('cal_rw').innerText = d.right_wall ? `${d.right_wall.wall_sensor_zero_mm} mm` : '--';
    document.getElementById('cal_fw').innerText = d.front_wall ? `${d.front_wall.turret_to_front_mm} mm` : '--';
    document.getElementById('cal_bw').innerText = d.rear_wall ? `${d.rear_wall.turret_to_rear_mm} mm` : '--';
    document.getElementById('cal_sp').innerText = d.spin ? `RMS ${d.spin.rms_residual_mm} mm` : '--';
    const stEl = document.getElementById('calib_status');
    stEl.innerText = c.error ? `ERROR: ${c.error}` : (c.active ? `${c.message} (${c.progress}/${c.total_steps})` : c.message);
    stEl.style.color = c.error ? '#fca5a5' : (c.active ? '#fde68a' : '#86efac');
    const k = c.preview || c.saved || {};
    document.getElementById('calib_summary').innerText =
      `ACTIVE/PREVIEW: wb=${k.wheel_base_m}m  front_x=${k.d_front_x}m  half_w=${k.d_half_w}m  rear_r=${k.d_rear_r}m\n` +
      `LASER: x_off=${k.laser_x_offset}m  y_off=${k.laser_y_offset}m  turret_front=${k.turret_to_front_m}m  turret_rear=${k.turret_to_rear_m}m  wall0=${k.wall_sensor_zero_mm}mm  cw=${k.lds_is_cw}\n` +
      `CMD: ${c.geom_cmd || ''}`;
    document.getElementById('calib_cpp').innerText = c.cpp_snippet || '';
    if (c.active && document.getElementById('calib_modal').style.display !== 'none') {
      calibTimer = setTimeout(refreshCalib, 800);
    }
  } catch (e) {}
}
async function runCalibStep(step) {
  const r = await (await fetch('api/calibration/step', {
    method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({step})
  })).json();
  if (r.error) document.getElementById('calib_status').innerText = 'ERROR: ' + r.error;
  refreshCalib();
}
async function applyCalib() {
  const r = await (await fetch('api/calibration/apply', {method:'POST'})).json();
  document.getElementById('calib_status').innerText = r.error ? ('ERROR: ' + r.error) : 'Saved kinematics & queued #GEOM apply on next Engage.';
  refreshCalib();
}
async function resetCalib() {
  await fetch('api/calibration/reset', {method:'POST'});
  refreshCalib();
}

init();
</script></body></html>
"""


def main():
    meta = load_map_meta()
    mgr = Nav2Manager(meta)
    mission = CleanMissionRunner(mgr)
    calibrator = KinematicsCalibrator(ROBOT_HOST, ROBOT_PORT, BRIDGE_SWITCH, SUPERVISOR_TOKEN, logger=mgr.get_logger())
    atexit.register(mgr.stop_stack)

    def get_mqtt_state():
        live = mgr.get_live_state()
        s = live["status"]
        ms = mission.get_status()
        if mgr.error_state or ms["state"] in ("fault", "error") or s.get("wheel_drops"):
            top_state = "error"
        elif mgr.docking_active or (ms["state"] == "running" and "returning to dock" in (ms.get("message") or "").lower()):
            top_state = "returning"
        elif ms["state"] == "running":
            top_state = "cleaning"
        elif ms["state"] == "recharging":
            top_state = "docked"
        elif live["nav_state"] == "navigating":
            top_state = "navigating"
        elif s.get("ext_pwr") == 1:
            top_state = "docked"
        else:
            top_state = "idle"
        err = mgr.error_state or {}
        return {
            "state": top_state,
            "version": ADDON_VERSION,
            "engaged": s.get("engaged", False),
            "fuel_pct": s.get("fuel_pct", 0),
            "raw_fuel_pct": s.get("raw_fuel_pct", 0),
            "ext_pwr": s.get("ext_pwr", 0),
            "amcl": s.get("amcl", [0, 0, 0]),
            "mission_state": ms["state"],
            "active_zones": ms["active_zones"],
            "wp_index": ms["wp_index"],
            "wp_total": ms["wp_total"],
            "mission_message": ms["message"],
            "keepout_synced": mgr.keepout_sync_ok,
            "error_code": err.get("code"),
            "error_message": err.get("message"),
            "error_time": err.get("time"),
            "error_pose": err.get("pose"),
            "error_clearances": err.get("clearances"),
            "last_motion": mgr.last_motion_summary,
        }

    def handle_mqtt_toggle_keepout(kid, val):
        mgr.zones_mgr.toggle_keepout(kid, val)
        mgr.sync_keepout_mask()
        if mgr.mqtt_bridge:
            mgr.mqtt_bridge.publish_discovery()
            mgr.mqtt_bridge.publish_state()

    def handle_mqtt_stop():
        mission.cancel()
        if mgr.is_running():
            mgr.call_driver("POST", "/internal/stop", timeout=5.0)
        if mgr.mqtt_bridge:
            mgr.mqtt_bridge.publish_state()

    mqtt_dock_lock = threading.Lock()
    mqtt_dock_thread = [None]

    def handle_mqtt_dock():
        mission.cancel()
        with mqtt_dock_lock:
            t = mqtt_dock_thread[0]
            if t is not None and t.is_alive():
                return

            def _do_dock():
                try:
                    if not mgr.is_running() or not mgr.get_live_state(force=True)["status"].get("engaged"):
                        r = mgr.engage()
                        if not r.get("success"):
                            return
                    mgr.dock_with_reconnect(context="mqtt dock")
                    mgr.disengage()
                finally:
                    if mgr.mqtt_bridge:
                        mgr.mqtt_bridge.publish_state()

            nt = threading.Thread(target=_do_dock, daemon=True)
            mqtt_dock_thread[0] = nt
            nt.start()

    mgr.mqtt_bridge = MqttBridge(
        mgr.zones_mgr,
        on_clean_all=lambda: mission.start(None, True, True, True),
        on_clean_zone=lambda zid: mission.start([zid], True, True, True),
        on_clean_zones=lambda zids, vac=True, br=True, dock=True: mission.start(zids, vac, br, dock),
        on_stop=handle_mqtt_stop,
        on_dock=handle_mqtt_dock,
        on_toggle_keepout=handle_mqtt_toggle_keepout,
        get_state_fn=get_mqtt_state,
        logger=mgr.get_logger(),
        sw_version=ADDON_VERSION,
        on_clear_error=mgr.clear_error,
    )

    def idle_watchdog():
        while True:
            time.sleep(15.0)
            try:
                if mgr.is_running():
                    live = mgr.get_live_state(force=True)
                    ms = mission.get_status()
                    if (
                        mgr.stack_mode == "nav"
                        and not live["status"].get("engaged")
                        and ms["state"] != "running"
                        and (time.monotonic() - mgr.last_activity_ts) > 120.0
                    ):
                        mgr.get_logger().info("Nav2 idle timeout (120s disengaged); returning to standby")
                        mgr.stop_stack()
            except Exception as exc:
                mgr.get_logger().warning(f"Idle watchdog error: {exc}")

    threading.Thread(target=idle_watchdog, daemon=True).start()

    app = web.Application()

    async def on_shutdown(_app):
        mgr.stop_stack()
        if mgr.mqtt_bridge:
            mgr.mqtt_bridge.stop()

    app.on_shutdown.append(on_shutdown)

    async def run_bg(fn, *args):
        return await asyncio.get_running_loop().run_in_executor(None, fn, *args)

    async def h_index(_):
        return web.Response(text=HTML_PAGE.replace("__ROBOT_NAME__", html.escape(ROBOT_NAME)), content_type="text/html")

    async def h_meta(_):
        return web.json_response(mgr.meta)

    async def h_state(_):
        live = await run_bg(mgr.get_live_state)
        ms = mission.get_status()
        has_trail = bool(ms.get("actual_path"))
        return web.json_response({
            "version": ADDON_VERSION,
            "status": live["status"],
            "scan": live["scan"],
            "nav_state": live["nav_state"],
            "stack_mode": mgr.stack_mode,
            "mission": ms,
            "keepout_sync": live["keepout_sync"],
            "error_state": mgr.error_state,
            "last_motion": mgr.last_motion_summary,
            "preview": mgr.last_preview if (ms["state"] in ("running", "recharging", "stopping") or has_trail) else None,
        })

    async def h_cleaned(_):
        tr = mission.active_tracker
        if tr is not None:
            return web.Response(body=tr.render_png(), content_type="image/png")
        buf = io.BytesIO()
        Image.new("RGBA", (int(mgr.meta.get("width", 160)), int(mgr.meta.get("height", 160))), (0, 0, 0, 0)).save(buf, format="PNG")
        return web.Response(body=buf.getvalue(), content_type="image/png")

    async def h_map(_):
        live_png = await run_bg(mgr.get_live_map_png)
        if live_png is not None:
            return web.Response(body=live_png, content_type="image/png")
        buf = io.BytesIO()
        src_pgm = MAP_DISPLAY_PGM if os.path.exists(MAP_DISPLAY_PGM) else MAP_PGM
        with Image.open(src_pgm) as im:
            rgb = np.array(im.convert("RGB"))
        if os.path.exists(LIVE_ENV_PGM) and os.path.exists(MAP_PGM):
            try:
                with Image.open(MAP_PGM) as bim:
                    base_arr = np.array(bim.convert("L"))
                with Image.open(LIVE_ENV_PGM) as lim:
                    live_arr = np.array(lim.convert("L"))
                if base_arr.shape == rgb.shape[:2] and live_arr.shape == rgb.shape[:2]:
                    rgb[(base_arr >= 100) & (live_arr < 100)] = (32, 92, 168)
                    rgb[(base_arr < 230) & (live_arr >= 230)] = (246, 250, 252)
            except Exception:
                pass
        Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
        return web.Response(body=buf.getvalue(), content_type="image/png")

    async def h_map_start(request):
        try:
            data = await request.json()
        except Exception:
            data = {}
        mode_arg = str(data.get("mode", "stock_clean"))
        dry_run = bool(data.get("dry_run", False))
        return web.json_response(await run_bg(mgr.start_mapping, mode_arg, dry_run, 35.0))

    async def h_map_save(_):
        return web.json_response(await run_bg(mgr.save_mapping))

    async def h_map_stop(_):
        return web.json_response(await run_bg(mgr.stop_mapping))

    async def h_wake(_):
        return web.json_response(await run_bg(mgr.ensure_started, 45.0))

    async def h_sleep(_):
        def do_sleep():
            if not mgr.is_running():
                return {"success": True, "message": "Already in standby"}
            live = mgr.get_live_state(force=True)
            if live["status"].get("engaged"):
                return {"success": False, "message": "Disengage robot first"}
            return mgr.stop_stack()
        return web.json_response(await run_bg(do_sleep))

    async def h_engage(_):
        return web.json_response(await run_bg(mgr.engage))

    async def h_disengage(_):
        mission.cancel()
        return web.json_response(await run_bg(mgr.disengage))

    async def h_undock(_):
        return web.json_response(await run_bg(mgr.call_driver, "POST", "/internal/undock", None, 35.0))

    async def h_dock(_):
        mission.cancel()
        return web.json_response(await run_bg(mgr.dock_with_reconnect, "api dock"))

    async def h_stop(request):
        dock_after_stop = False
        try:
            body = await request.json()
            if isinstance(body, dict):
                dock_after_stop = bool(body.get("dock", False))
        except Exception:
            pass
        mission.cancel()
        res = await run_bg(mgr.call_driver, "POST", "/internal/stop", None, 5.0)
        if dock_after_stop:
            def _bg_dock():
                deadline = time.monotonic() + 15.0
                while time.monotonic() < deadline:
                    try:
                        ms_st = (mission.get_status() or {}).get("state")
                        live = mgr.get_live_state(force=True) or {}
                        nav_st = live.get("nav_state")
                        busy = (live.get("status") or {}).get("busy_maneuver")
                        if ms_st not in ("running", "recharging") and nav_st != "navigating" and busy is None:
                            break
                    except Exception:
                        break
                    time.sleep(0.3)
                try:
                    mgr.logger.info("[STOP_DOCK] Returning robot to dock after stop")
                    dr = mgr.dock_with_reconnect("stop dock")
                    if isinstance(dr, dict) and dr.get("success"):
                        mgr.logger.info(f"[STOP_DOCK] Dock completed: {dr.get('message', '')}")
                    else:
                        mgr.logger.warning(f"[STOP_DOCK] Dock failed: {dr}")
                except Exception as exc:
                    mgr.logger.warning(f"[STOP_DOCK] Dock exception: {exc}")
            threading.Thread(target=_bg_dock, daemon=True).start()
            res = dict(res) if isinstance(res, dict) else {"success": True}
            res["docking"] = True
        return web.json_response(res)

    async def h_nav(request):
        data = await request.json()
        return web.json_response(
            await run_bg(
                mgr.send_nav_goal,
                data["x"],
                data["y"],
                data.get("yaw", 0.0),
                data.get("has_yaw", "yaw" in data),
            )
        )

    async def h_initialpose(request):
        data = await request.json()
        return web.json_response(
            await run_bg(mgr.publish_initial_pose, data.get("x", 0.0), data.get("y", 0.0), data.get("yaw", 0.0))
        )

    async def h_relocalize(request):
        try:
            data = await request.json()
        except Exception:
            data = {}
        force_global = bool((data or {}).get("force_global", False))
        return web.json_response(
            await run_bg(mgr.call_driver, "POST", "/internal/relocalize", {"force_global": force_global}, 20.0)
        )

    async def h_uart_recover(_):
        return web.json_response(
            await run_bg(mgr.call_driver, "POST", "/internal/uart_recover", {}, 35.0)
        )

    async def h_map_clean(_):
        def do_clean():
            res = clean_map_file(
                MAP_PGM,
                MAP_RAW_PGM,
                resolution=float(mgr.meta.get("resolution", 0.05)),
                display_pgm=MAP_DISPLAY_PGM,
            )
            if os.path.isdir("/homeassistant/neato_nav2"):
                for src, name in ((MAP_PGM, "map.pgm"), (MAP_DISPLAY_PGM, "map_display.pgm")):
                    if os.path.exists(src):
                        dst = os.path.join("/homeassistant/neato_nav2", name)
                        tmp_dst = f"{dst}.tmp.{os.getpid()}.pgm"
                        shutil.copy2(src, tmp_dst)
                        os.replace(tmp_dst, dst)
            mgr.meta = load_map_meta()
            mgr.zones_mgr.recompute_rooms(mgr.meta, MAP_PGM)
            if mgr.mqtt_bridge:
                mgr.mqtt_bridge.publish_discovery()
            if mgr.is_running() and not mgr.get_live_state(force=True)["status"].get("engaged"):
                mgr.stop_stack()
            return res
        return web.json_response(await run_bg(do_clean))

    async def h_map_restore_raw(_):
        def do_restore():
            if not os.path.exists(MAP_RAW_PGM):
                return {"success": False, "message": "No raw backup map found"}
            tmp_p = f"{MAP_PGM}.tmp.{os.getpid()}.pgm"
            shutil.copy2(MAP_RAW_PGM, tmp_p)
            os.replace(tmp_p, MAP_PGM)
            tmp_d = f"{MAP_DISPLAY_PGM}.tmp.{os.getpid()}.pgm"
            shutil.copy2(MAP_RAW_PGM, tmp_d)
            os.replace(tmp_d, MAP_DISPLAY_PGM)
            mgr.meta = load_map_meta()
            mgr.zones_mgr.recompute_rooms(mgr.meta, MAP_PGM)
            if mgr.mqtt_bridge:
                mgr.mqtt_bridge.publish_discovery()
            if mgr.is_running() and not mgr.get_live_state(force=True)["status"].get("engaged"):
                mgr.stop_stack()
            return {"success": True, "message": "Restored raw map backup"}
        return web.json_response(await run_bg(do_restore))

    async def h_vac_on(_):
        return web.json_response(await run_bg(mgr.call_driver, "POST", "/internal/vacuum_on", None, 10.0))

    async def h_vac_off(_):
        return web.json_response(await run_bg(mgr.call_driver, "POST", "/internal/vacuum_off", None, 10.0))

    async def h_brush_on(_):
        return web.json_response(await run_bg(mgr.call_driver, "POST", "/internal/brush_on", None, 10.0))

    async def h_brush_off(_):
        return web.json_response(await run_bg(mgr.call_driver, "POST", "/internal/brush_off", None, 10.0))

    async def h_zones_get(_):
        return web.json_response(mgr.zones_mgr.get_all())

    async def h_keepout_upsert(request):
        data = await request.json()
        z = mgr.zones_mgr.upsert_keepout(data)
        sync_res = await run_bg(mgr.sync_keepout_mask)
        if mgr.mqtt_bridge:
            mgr.mqtt_bridge.publish_discovery()
        return web.json_response({"success": True, "zone": z, **sync_res})

    async def h_keepout_toggle(request):
        zid = request.match_info["id"]
        try:
            body = await request.json()
        except Exception:
            body = {}
        z = mgr.zones_mgr.toggle_keepout(zid, body.get("enabled") if isinstance(body, dict) else None)
        sync_res = await run_bg(mgr.sync_keepout_mask)
        if mgr.mqtt_bridge:
            mgr.mqtt_bridge.publish_discovery()
        return web.json_response({"success": True, "zone": z, **sync_res})

    async def h_keepout_del(request):
        zid = request.match_info["id"]
        deleted = mgr.zones_mgr.delete_keepout(zid)
        sync_res = await run_bg(mgr.sync_keepout_mask)
        if mgr.mqtt_bridge:
            mgr.mqtt_bridge.publish_discovery()
        return web.json_response({"success": deleted, **sync_res})

    async def h_cleaning_upsert(request):
        data = await request.json()
        z = mgr.zones_mgr.upsert_cleaning_zone(data)
        if mgr.mqtt_bridge:
            mgr.mqtt_bridge.publish_discovery()
        return web.json_response({"success": True, "zone": z})

    async def h_cleaning_del(request):
        zid = request.match_info["id"]
        deleted = mgr.zones_mgr.delete_cleaning_zone(zid)
        if mgr.mqtt_bridge:
            mgr.mqtt_bridge.publish_discovery()
        return web.json_response({"success": deleted})

    async def h_dividers_add(request):
        data = await request.json()
        res = await run_bg(mgr.zones_mgr.add_divider, data.get("points"), mgr.meta, MAP_PGM)
        if mgr.mqtt_bridge:
            mgr.mqtt_bridge.publish_discovery()
        return web.json_response({"success": True, **res})

    async def h_dividers_del(request):
        did = request.match_info["id"]
        deleted, zones = await run_bg(mgr.zones_mgr.delete_divider, did, mgr.meta, MAP_PGM)
        if mgr.mqtt_bridge:
            mgr.mqtt_bridge.publish_discovery()
        return web.json_response({"success": deleted, "cleaning_zones": zones})

    async def h_room_rename(request):
        rid = request.match_info["id"]
        data = await request.json()
        z = mgr.zones_mgr.rename_room(rid, data.get("name", ""), data.get("color"))
        if mgr.mqtt_bridge:
            mgr.mqtt_bridge.publish_discovery()
        return web.json_response({"success": True, "room": z})

    async def h_reset_rooms(_):
        zones = await run_bg(mgr.zones_mgr.clear_dividers, mgr.meta, MAP_PGM)
        if mgr.mqtt_bridge:
            mgr.mqtt_bridge.publish_discovery()
        return web.json_response({"success": True, "message": "Merged into Whole Floor", "cleaning_zones": zones})

    async def h_preview(request):
        data = await request.json()
        zone_ids = data.get("zone_ids") or []
        def compute():
            mgr.zones_mgr.compile_keepout_mask(mgr.meta, pgm_path=KEEPOUT_PGM, yaml_path=KEEPOUT_YAML)
            all_z = mgr.zones_mgr.get_all()["cleaning_zones"]
            sel = [z for z in all_z if z["id"] in set(zone_ids)] if zone_ids else list(all_z)
            amcl = mgr.last_amcl or [0.0, 0.0, 0.0]
            return plan_coverage(
                sel,
                mgr.meta,
                MAP_PGM,
                KEEPOUT_PGM,
                start_xy=(float(amcl[0]), float(amcl[1])),
                display_pgm=MAP_DISPLAY_PGM,
                all_zones=all_z,
            )
        res = await run_bg(compute)
        mgr.last_preview = res
        return web.json_response(res)

    async def h_simulate(request):
        data = await request.json()
        zone_ids = data.get("zone_ids") or []
        def compute_sim():
            mgr.zones_mgr.compile_keepout_mask(mgr.meta, pgm_path=KEEPOUT_PGM, yaml_path=KEEPOUT_YAML)
            all_z = mgr.zones_mgr.get_all()["cleaning_zones"]
            sel = [z for z in all_z if z["id"] in set(zone_ids)] if zone_ids else list(all_z)
            amcl = mgr.last_amcl or [0.0, 0.0, 0.0]
            sxy = (float(amcl[0]), float(amcl[1]))
            syaw = float(amcl[2]) if len(amcl) >= 3 else 0.0
            plan = plan_coverage(
                sel,
                mgr.meta,
                MAP_PGM,
                KEEPOUT_PGM,
                start_xy=sxy,
                display_pgm=MAP_DISPLAY_PGM,
                all_zones=all_z,
            )
            sim = simulate_plan(
                plan,
                MAP_PGM,
                mgr.meta,
                keepout_pgm=KEEPOUT_PGM,
                start_xy=sxy,
                start_yaw=syaw,
                kinematics=load_kinematics(),
            )
            return {"preview": plan, **sim}
        res = await run_bg(compute_sim)
        mgr.last_preview = res["preview"]
        return web.json_response(res)

    async def h_clean(request):
        data = await request.json()
        res = await run_bg(
            mission.start,
            data.get("zone_ids"),
            bool(data.get("vacuum", True)),
            bool(data.get("brush", True)),
            bool(data.get("dock_after", True)),
        )
        return web.json_response(res)

    async def h_diagnostics(_):
        live_snap = await run_bg(mgr.capture_snapshot) if mgr.is_running() else None
        return web.json_response({
            "version": ADDON_VERSION,
            "error_state": mgr.error_state,
            "last_fault": mgr.diag.load_last_fault_full(),
            "live_snapshot": live_snap,
            "runs": mgr.diag.list_runs(limit=15),
        })

    async def h_diagnostics_run(request):
        rid = request.match_info["id"]
        rec = mgr.diag.load_run(rid)
        if rec is None:
            return web.json_response({"error": "Run not found"}, status=404)
        return web.json_response(rec)

    async def h_error_clear(_):
        return web.json_response(await run_bg(mgr.clear_error))

    async def h_calib_get(_):
        return web.json_response(calibrator.get_status())

    async def h_calib_step(request):
        ms = mission.get_status()
        if mgr.is_running() or ms["state"] in ("running", "recharging"):
            return web.json_response(
                {"error": "Disengage / stop Nav2 & cleaning mission before running hardware calibration."},
                status=409,
            )
        try:
            data = await request.json()
        except Exception:
            data = {}
        step_name = str(data.get("step", "")).strip()
        try:
            calibrator.start_step(step_name)
        except (ValueError, RuntimeError) as exc:
            return web.json_response({"error": str(exc)}, status=409)
        return web.json_response({"started": True, "step": step_name, "status": calibrator.get_status()})

    async def h_calib_apply(_):
        try:
            saved = calibrator.apply_draft()
            return web.json_response({"success": True, "saved": saved, "status": calibrator.get_status()})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    async def h_calib_reset(_):
        saved = calibrator.reset_defaults()
        return web.json_response({"success": True, "saved": saved, "status": calibrator.get_status()})

    app.router.add_get("/", h_index)
    app.router.add_get("/api/calibration", h_calib_get)
    app.router.add_post("/api/calibration/step", h_calib_step)
    app.router.add_post("/api/calibration/apply", h_calib_apply)
    app.router.add_post("/api/calibration/reset", h_calib_reset)
    app.router.add_get("/api/meta", h_meta)
    app.router.add_get("/api/state", h_state)
    app.router.add_get("/api/diagnostics", h_diagnostics)
    app.router.add_get("/api/diagnostics/runs/{id}", h_diagnostics_run)
    app.router.add_post("/api/error/clear", h_error_clear)
    app.router.add_get("/api/map.png", h_map)
    app.router.add_get("/api/cleaned.png", h_cleaned)
    app.router.add_post("/api/map/clean", h_map_clean)
    async def h_map_reset_live_env(_):
        def do_reset():
            if mgr.is_running():
                res = mgr.call_driver("POST", "/internal/live_env/reset", {}, timeout=5.0)
                if res.get("success"):
                    return res
            for p in (LIVE_ENV_DELTA, LIVE_ENV_PGM, LIVE_ENV_YAML):
                try:
                    if os.path.exists(p):
                        os.remove(p)
                except Exception:
                    pass
            return {"success": True, "message": "Live environment overlay cleared"}
        return web.json_response(await run_bg(do_reset))

    async def h_map_patch_cells(request):
        try:
            data = await request.json()
        except Exception:
            data = {}
        patches = data.get("patches") or []
        include_raw = bool(data.get("include_raw", False))
        if not isinstance(patches, list) or not patches:
            return web.json_response({"error": "patches list required"}, status=400)

        def do_patch():
            targets = [MAP_PGM]
            if os.path.exists(MAP_DISPLAY_PGM):
                targets.append(MAP_DISPLAY_PGM)
            if include_raw and os.path.exists(MAP_RAW_PGM):
                targets.append(MAP_RAW_PGM)
            changed = {}
            for path in targets:
                if not os.path.exists(path):
                    continue
                with Image.open(path) as im:
                    arr = np.array(im.convert("L"), dtype=np.uint8)
                h, w = arr.shape
                for p in patches:
                    r0 = max(0, int(p["r0"]))
                    r1 = min(h, int(p["r1"]))
                    c0 = max(0, int(p["c0"]))
                    c1 = min(w, int(p["c1"]))
                    val = max(0, min(255, int(p["val"])))
                    if r0 < r1 and c0 < c1:
                        arr[r0:r1, c0:c1] = val
                tmp_p = f"{path}.tmp.{os.getpid()}.pgm"
                Image.fromarray(arr, mode="L").save(tmp_p, format="PPM")
                os.replace(tmp_p, path)
                changed[os.path.basename(path)] = f"{w}x{h}"
            for lp in (LIVE_ENV_DELTA, LIVE_ENV_PGM, LIVE_ENV_YAML):
                try:
                    if os.path.exists(lp):
                        os.remove(lp)
                except Exception:
                    pass
            rooms = mgr.zones_mgr.recompute_rooms(mgr.meta, MAP_PGM)
            return {"success": True, "patched": changed, "room_count": len(rooms)}

        return web.json_response(await run_bg(do_patch))

    app.router.add_post("/api/map/reset_live_env", h_map_reset_live_env)
    app.router.add_post("/api/map/patch_cells", h_map_patch_cells)
    app.router.add_post("/api/map/restore_raw", h_map_restore_raw)
    app.router.add_post("/api/mapping/start", h_map_start)
    app.router.add_post("/api/mapping/save", h_map_save)
    app.router.add_post("/api/mapping/stop", h_map_stop)
    app.router.add_post("/api/nav2/wake", h_wake)
    app.router.add_post("/api/nav2/sleep", h_sleep)
    app.router.add_post("/api/engage", h_engage)
    app.router.add_post("/api/disengage", h_disengage)
    app.router.add_post("/api/undock", h_undock)
    app.router.add_post("/api/dock", h_dock)
    app.router.add_post("/api/stop", h_stop)
    app.router.add_post("/api/navigate", h_nav)
    app.router.add_post("/api/initialpose", h_initialpose)
    app.router.add_post("/api/relocalize", h_relocalize)
    app.router.add_post("/api/uart_recover", h_uart_recover)
    app.router.add_post("/api/vacuum_on", h_vac_on)
    app.router.add_post("/api/vacuum_off", h_vac_off)
    app.router.add_post("/api/brush_on", h_brush_on)
    app.router.add_post("/api/brush_off", h_brush_off)
    app.router.add_get("/api/zones", h_zones_get)
    app.router.add_post("/api/zones/keepout", h_keepout_upsert)
    app.router.add_post("/api/zones/keepout/{id}/toggle", h_keepout_toggle)
    app.router.add_delete("/api/zones/keepout/{id}", h_keepout_del)
    app.router.add_post("/api/zones/cleaning", h_cleaning_upsert)
    app.router.add_delete("/api/zones/cleaning/{id}", h_cleaning_del)
    app.router.add_post("/api/zones/dividers", h_dividers_add)
    app.router.add_delete("/api/zones/dividers/{id}", h_dividers_del)
    app.router.add_post("/api/zones/rooms/{id}/rename", h_room_rename)
    app.router.add_post("/api/zones/reset_rooms", h_reset_rooms)
    app.router.add_post("/api/preview_coverage", h_preview)
    app.router.add_post("/api/simulate_plan", h_simulate)
    app.router.add_post("/api/clean_zones", h_clean)

    web.run_app(app, host="0.0.0.0", port=8099, handle_signals=True)


if __name__ == "__main__":
    main()
