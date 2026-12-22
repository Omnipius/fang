# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""SLAM mapping and quiet brushless parallel-remap lifecycle mixin for Nav2Manager."""

import os
import subprocess
import time
import urllib.request

from web.config import DRIVER_URL, KEEPOUT_PGM, KEEPOUT_YAML, MAP_PGM, load_map_meta


class MappingManagerMixin:
    """Supervises slam_toolbox standalone mapping and parallel quiet remap stacks."""

    def start_mapping(self, mode: str = "stock_clean", dry_run: bool = False, timeout_s: float = 35.0, auto_save: bool = True, auto_calibrate: bool = False) -> dict:
        if self.is_running():
            self.stop_stack()
        self.logger.info(f"Launching slam_toolbox mapping stack (mode={mode}, dry_run={dry_run}, auto_cal={auto_calibrate})...")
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
        payload = {"mode": str(mode), "dry_run": bool(dry_run), "auto_save": bool(auto_save), "auto_calibrate": bool(auto_calibrate)}
        res = self.call_driver("POST", "/internal/mapping/start", payload, timeout=25.0)
        if not res.get("success"):
            self.stop_stack()
            return res
        self.nav_state = "mapping"
        self.keepout_sync_ok = True
        self.keepout_sync_msg = "Mapping Active"
        self.last_activity_ts = time.monotonic()
        return {**res, "stack_mode": self.stack_mode}

    def start_quiet_remap(self, timeout_s: float = 50.0) -> dict:
        """Launch Nav2 + isolated parallel slam_toolbox for quiet brushless 2 cm auto-remapping."""
        if self.is_running():
            self.stop_stack()
        self.zones_mgr.compile_keepout_mask(self.meta, pgm_path=KEEPOUT_PGM, yaml_path=KEEPOUT_YAML)
        self.logger.info("Launching quiet remap stack (Nav2 + parallel slam_toolbox)...")
        with self._proc_lock:
            self.proc = subprocess.Popen(["ros2", "launch", "/app/remap_launch.py"], start_new_session=True)
        with self._state_lock:
            self.last_activity_ts = time.monotonic()
            self.stack_mode = "remap"
            self._state_cache_val = None
            self._state_cache_ts = 0.0
        ready, reason = self._wait_driver_ready(timeout_s)
        if not ready:
            if reason == "timeout":
                self.stop_stack()
                return {"success": False, "message": f"Quiet remap stack timed out becoming active ({timeout_s:.0f}s)"}
            with self._state_lock:
                self.stack_mode = "error" if self.error_state else "standby"
            return {"success": False, "message": "Quiet remap stack exited during startup"}
        sync_res = self.sync_keepout_mask()
        if not sync_res.get("nav2_reload_ok"):
            self.logger.warning(f"Quiet remap keepout sync warning: {sync_res}")
        with self._state_lock:
            self.last_activity_ts = time.monotonic()
            self.nav_state = "idle"
        return {"success": True, "mode": "quiet_remap", "stack_mode": self.stack_mode, "message": "Quiet remap stack active (Nav2 + slam_toolbox)"}

    def _refresh_after_map_save(self):
        self.meta = load_map_meta()
        self.last_preview = {"waypoints": [], "segments": [], "stats": {}}
        self.zones_mgr.recompute_rooms(self.meta, MAP_PGM)
        self.zones_mgr.compile_keepout_mask(self.meta, pgm_path=KEEPOUT_PGM, yaml_path=KEEPOUT_YAML)
        if getattr(self, "mqtt_bridge", None):
            self.mqtt_bridge.publish_discovery()

    def checkpoint_mapping(self, tag: str = "") -> dict:
        if not self.is_running() or self.stack_mode not in ("mapping", "remap"):
            return {"success": False, "message": "Mapping is not running"}
        return self.call_driver("POST", "/internal/mapping/checkpoint", {"tag": str(tag or "")}, timeout=30.0)

    def save_mapping(self) -> dict:
        if not self.is_running() or self.stack_mode not in ("mapping", "remap"):
            return {"success": False, "message": "Mapping is not running"}
        res = self.call_driver("POST", "/internal/mapping/save", {}, timeout=120.0)
        if res.get("success"):
            try:
                self._refresh_after_map_save()
            except Exception as exc:
                self.logger.warning(f"Post-save room/keepout refresh warning: {exc}")
            finally:
                try:
                    self._http_json("POST", "/internal/mapping/stop", timeout=15.0)
                except Exception:
                    pass
                self.stop_stack()
        return res

    def _explore_saved_flag(self) -> bool:
        if self.stack_mode != "mapping":
            return False
        try:
            ex = self.call_driver("GET", "/internal/mapping/explore_status", None, 3.0) or {}
            st_ex = ex.get("state")
            return st_ex in ("completed", "low_battery", "timeout") or (st_ex == "disconnected" and int(ex.get("frontiers_visited", 0)) >= 1)
        except Exception:
            return False

    def stop_mapping(self) -> dict:
        saved_explore = False
        if self.is_running() and self.stack_mode in ("mapping", "remap"):
            saved_explore = self._explore_saved_flag()
            try:
                self._http_json("POST", "/internal/mapping/stop", timeout=25.0)
            except Exception as exc:
                self.logger.warning(f"Mapping stop RPC returned: {exc}")
        res = self.stop_stack()
        if saved_explore and os.path.exists(MAP_PGM):
            try:
                self._refresh_after_map_save()
            except Exception as exc:
                self.logger.warning(f"Post-stop map refresh warning: {exc}")
        return res

    def get_live_map_png(self):
        if not self.is_running() or self.stack_mode not in ("mapping", "remap"):
            return None
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{DRIVER_URL}/internal/live_map.png", method="GET"), timeout=2.5) as r:
                return r.read()
        except Exception:
            return None
