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


class MappingManagerMixin:
    """Supervises slam_toolbox standalone mapping and parallel quiet remap stacks."""

    def _spawn_stack_if_idle(self, launch_script: str, stack_mode: str) -> bool:
        from web.nav2_manager_helpers import build_launch_env
        with self._proc_lock:
            _reap_stale_proc_locked(self)
            if self.proc is not None:
                return False
            self.proc = subprocess.Popen(["ros2", "launch", app_script_path(launch_script)], start_new_session=True, env=build_launch_env())
            with self._state_lock:
                self.last_activity_ts = time.monotonic()
                self.stack_mode = stack_mode
                self._state_cache_val = None
                self._state_cache_ts = 0.0
        return True

    def _idle_if_stopped(self) -> None:
        zm = getattr(self, "zones_mgr", None)
        apply_idle_if_stopped(self, count_enabled_keepouts(zm) if zm is not None else 0)

    def _handle_mapping_not_ready(self, reason: str, timeout_s: float) -> dict:
        if reason == "timeout":
            self.stop_stack()
            return {"success": False, "message": f"slam_toolbox timed out becoming active ({timeout_s:.0f}s)"}
        self._idle_if_stopped()
        return {"success": False, "message": "Mapping stack exited during startup"}

    def start_mapping(self, mode: str = "stock_clean", dry_run: bool = False, timeout_s: float = 35.0, auto_save: bool = True, auto_calibrate: bool = False) -> dict:
        if self.is_running():
            self.stop_stack()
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
        return {**res, "stack_mode": self.stack_mode}

    def _set_mapping_keepout_status(self) -> None:
        from web.routes_map_helpers import set_keepout_sync_state
        if getattr(getattr(self, "zones_mgr", None), "_corrupt_on_disk", False) is True:
            set_keepout_sync_state(self, False, "Keepout sync skipped (corrupt zones.json)", True)
        elif not getattr(self, "_keepout_sync_local_err", False):
            set_keepout_sync_state(self, True, "Mapping Active", False)

    def _handle_remap_not_ready(self, reason: str, timeout_s: float) -> dict:
        if reason == "timeout":
            self.stop_stack()
            return {"success": False, "message": f"Quiet remap stack timed out becoming active ({timeout_s:.0f}s)"}
        self._idle_if_stopped()
        return {"success": False, "message": "Quiet remap stack exited during startup"}

    def _finish_remap_start(self) -> dict:
        from web.routes_map_helpers import _keepout_reload_failed, _nav_stack_exited, _nav_start_fail_msg
        sync_res = self.sync_keepout_mask()
        exited = _nav_stack_exited(self)
        if _keepout_reload_failed(sync_res) or exited:
            msg = _nav_start_fail_msg(sync_res, exited)
            self.logger.warning(f"Quiet remap keepout sync failed: {msg}")
            self.stop_stack()
            return {"success": False, "keepout_sync_ok": False, "nav2_reload_ok": False, "keepout_sync_msg": msg, "message": msg}
        with self._state_lock:
            self.last_activity_ts = time.monotonic()
            self.nav_state = "idle"
        return {"success": True, "mode": "quiet_remap", "stack_mode": self.stack_mode, "message": "Quiet remap stack active (Nav2 + slam_toolbox)"}

    def _compile_remap_keepout(self):
        ap = active_paths()
        compiled = self.zones_mgr.compile_keepout_mask(self.meta, pgm_path=ap["keepout_pgm"], yaml_path=ap["keepout_yaml"])
        self._apply_standby_keepout_status(compiled)
        if isinstance(compiled, dict) and compiled.get("skipped_corrupt"):
            return {"success": False, "keepout_sync_ok": False, "nav2_reload_ok": False, "keepout_sync_msg": self.keepout_sync_msg, "message": self.keepout_sync_msg}
        return None

    def start_quiet_remap(self, timeout_s: float = 50.0) -> dict:
        """Launch Nav2 + isolated parallel slam_toolbox for quiet brushless 2 cm auto-remapping."""
        if self.is_running():
            self.stop_stack()
        ko_err = self._compile_remap_keepout()
        if ko_err is not None:
            return ko_err
        self.logger.info("Launching quiet remap stack (Nav2 + parallel slam_toolbox)...")
        if not self._spawn_stack_if_idle("remap_launch.py", "remap"):
            return {"success": False, "message": "Another stack is already running"}
        ready, reason = self._wait_driver_ready(timeout_s)
        if not ready:
            return self._handle_remap_not_ready(reason, timeout_s)
        return self._finish_remap_start()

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
        return res

    def get_live_map_png(self):
        if not self.is_running() or self.stack_mode not in ("mapping", "remap"):
            return None
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{DRIVER_URL}/internal/live_map.png", method="GET"), timeout=2.5) as r:
                return r.read()
        except Exception:
            return None
