# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""CleanMissionRunner orchestrator combining helpers, replanning, and per-phase mixins."""

from datetime import datetime, timezone
import os
import threading
import time

from coverage_planner import plan_coverage
from kinematics_calibrator import load_kinematics
from web.brush_guard import BrushGuard
from web.cleaned_tracker import CleanedAreaTracker
from live_replan import zone_live_env_sig
from web.paths import active_paths
from web.transit_replan import TransitPreReplanner
from web.mission_helpers import MissionHelpersMixin
from web.mission_phases import MissionPhasesMixin
from web.mission_replan import MissionReplanMixin
from web.mission_stripes import MissionStripesMixin
from web.nav2_manager import Nav2Manager


def _starting_from_status(mission, st: dict) -> bool:
    if "starting" in st:
        return st["starting"] is True
    return getattr(mission, "_starting", False) is True


def mission_is_busy(mission) -> bool:
    """Return True if a mission is starting or in an active state (MagicMock-safe)."""
    if mission is None:
        return False
    starting_pre = getattr(mission, "_starting", False) is True
    st = mission.get_status() or {}
    if starting_pre or _starting_from_status(mission, st):
        return True
    return st.get("state") in ("running", "recharging", "paused", "stopping")


class CleanMissionRunner(MissionHelpersMixin, MissionReplanMixin, MissionPhasesMixin, MissionStripesMixin):
    """Executes multi-room boustrophedon cleaning missions using onboard smooth path following."""

    def __init__(self, mgr: Nav2Manager):
        self.mgr = mgr
        self.lock = threading.Lock()
        self.cancel_ev = threading.Event()
        self.pause_ev = threading.Event()
        self.thread = None
        self._starting = False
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
        self._eco_paused_stationary = False
        self._stationary_pause_since = 0.0
        self._stationary_pause_xy = None
        self._stationary_pause_yaw = None
        self.active_tracker = None
        self.completed_zones = set()
        self.active_zone_id = None
        self.active_phase = ""
        self.phase_wp_seq = 0
        self.run_id = 0
        self._brush_guard = None

    def is_busy(self) -> bool:
        """Return True if a mission is starting or in an active lifecycle state."""
        with self.lock:
            return self._starting or self.state in ("running", "recharging", "paused", "stopping")

    def get_status(self) -> dict:
        with self.lock:
            tr = self.active_tracker
            return {
                "state": self.state, "starting": bool(self._starting), "active_zones": list(self.active_zones),
                "wp_index": self.wp_index, "wp_total": self.wp_total, "message": self.message,
                "completed_zones": sorted(self.completed_zones),
                "active_zone_id": self.active_zone_id, "active_phase": self.active_phase,
                "phase_wp_seq": self.phase_wp_seq,
                "run_id": self.run_id, "path_rev": int(getattr(tr, "path_rev", 0)) if tr else 0,
                "cleaned_version": tr.version if tr else 0,
                "cleaned_area_m2": tr.cleaned_area_m2() if tr else 0.0,
                "actual_path": tr.get_actual_path() if tr else [],
            }

    def cancel(self):
        self.pause_ev.clear()
        self.cancel_ev.set()
        self.mgr.cancel_nav()
        with self.lock:
            if self.state in ("running", "recharging", "paused"):
                self.state, self.message = "stopping", "Stopping clean mission..."
        if self.mgr.mqtt_bridge:
            self.mgr.mqtt_bridge.publish_state()

    def _halt_motors_for_pause(self):
        if not self.mgr.is_running():
            return
        try:
            self.mgr.call_driver("POST", "/internal/stop", None, timeout=5.0)
        except Exception:
            pass

    def pause(self) -> dict:
        with self.lock:
            if self.state != "running":
                return {"success": False, "message": f"Cannot pause in state '{self.state}'"}
            self.pause_ev.set()
            self.state, self.message = "paused", "Cleaning paused"
        self.mgr.cancel_nav()
        self._halt_motors_for_pause()
        if self.mgr.mqtt_bridge:
            self.mgr.mqtt_bridge.publish_state()
        return {"success": True, "state": "paused", "message": "Cleaning paused"}

    def resume(self) -> dict:
        with self.lock:
            if self.state != "paused":
                return {"success": False, "message": f"Cannot resume in state '{self.state}'"}
            self.pause_ev.clear()
            self.state, self.message = "running", "Resuming clean..."
        if self.mgr.mqtt_bridge:
            self.mgr.mqtt_bridge.publish_state()
        return {"success": True, "state": "running", "message": "Cleaning resumed"}

    def wait_if_paused(self) -> bool:
        while self.pause_ev.is_set() and not self.cancel_ev.is_set():
            self.cancel_ev.wait(timeout=0.25)
        return not self.cancel_ev.is_set()

    def _restore_after_pause(self, rs: dict, profile: str = None) -> None:
        from web.mission_phases_helpers import can_restore_after_pause
        if not can_restore_after_pause(self): return
        if profile: self.mgr.call_driver("POST", "/internal/profile", {"profile": profile}, timeout=5.0)
        if self._motors_desired_on and rs: self._set_clean_motors(True, rs.get("vacuum", True), rs.get("brush", True), reason="resume", force=True)

    def resume_from_pause(self, rs: dict, profile: str = None) -> bool:
        if not self.wait_if_paused():
            return False
        self._restore_after_pause(rs, profile=profile)
        return True

    def clear_error(self) -> bool:
        with self.lock:
            if self.state in ("fault", "error") and not (self.thread and self.thread.is_alive()):
                self.state, self.message = "idle", "Idle"
                return True
        return False

    @staticmethod
    def _count_plan_wps(zone_plans: list) -> int:
        return sum(
            len(zp.get("stripe_waypoints", []))
            + sum(len(fl) for fl in (zp.get("furniture_edge_waypoints") or []))
            + len(zp.get("edge_waypoints") or [])
            for zp in zone_plans
        )

    def _launch_mission_thread(self, zone_plans: list, total_wps: int, vacuum: bool, brush: bool, dock_after: bool, remap_mode: bool = False, remap_auto_save: bool = False, skip_furniture_loops: bool = False):
        with self.lock:
            self.pause_ev.clear()
            self.cancel_ev.clear()
            self.state = "running"
            self.run_id += 1
            self.active_zones = [zp["zone_name"] for zp in zone_plans]
            self.wp_index, self.wp_total = 0, total_wps
            self.message = f"Starting clean ({len(zone_plans)} zone(s), {total_wps} steps)"
            self.thread = threading.Thread(target=self._run, args=(zone_plans, bool(vacuum), bool(brush), bool(dock_after), bool(remap_mode), bool(remap_auto_save), bool(skip_furniture_loops)), daemon=True)
            self.thread.start()

    def _valid_cleaning_zones(self) -> list:
        raw = (self.mgr.zones_mgr.get_all() or {}).get("cleaning_zones")
        return [z for z in raw if isinstance(z, dict)] if isinstance(raw, list) else []

    def _select_zones(self, zone_ids):
        from zones_meta_helpers import select_cleaning_zones
        all_zones = self._valid_cleaning_zones()
        return all_zones, select_cleaning_zones(all_zones, zone_ids)

    @staticmethod
    def _is_furniture_seg(seg) -> bool:
        return len(seg) >= 3 and "furniture" in str(seg[2])

    @classmethod
    def _keep_non_furniture_segs(cls, segs) -> list:
        return list(filter(lambda s: not cls._is_furniture_seg(s), segs or []))

    def _strip_plan_segments(self, plan: dict):
        if "segments" in plan:
            plan["segments"] = self._keep_non_furniture_segs(plan.get("segments"))

    def _strip_plan_stats(self, plan: dict):
        if isinstance(plan.get("stats"), dict):
            plan["stats"]["furniture_loop_count"] = 0

    def _strip_furniture_from_plan(self, plan: dict, zone_plans: list):
        for zp in zone_plans:
            zp["furniture_edge_waypoints"] = []
        self._strip_plan_segments(plan)
        self._strip_plan_stats(plan)

    def _build_start_plan(self, selected: list, all_zones: list, lane_spacing_m, skip_furniture_loops: bool) -> tuple:
        from robot_profiles import active_plan_kwargs
        self._clear_ephemeral_live_env()
        pk = active_plan_kwargs(lane_override=lane_spacing_m)
        self._active_plan_kwargs = pk
        self._active_lane_spacing_m = pk["lane_spacing_m"]
        self._active_skip_furniture_loops = bool(skip_furniture_loops)
        amcl = self.mgr.last_amcl or [0.0, 0.0, 0.0]
        ap = active_paths()
        from web.plan_worker import run_plan_coverage
        plan = run_plan_coverage(plan_coverage, selected, self.mgr.meta, map_pgm=ap["map_pgm"], keepout_pgm=ap["keepout_pgm"], start_xy=(float(amcl[0]), float(amcl[1])), display_pgm=ap["map_display_pgm"], all_zones=all_zones, **pk)
        zone_plans = plan.get("zone_plans") or []
        if skip_furniture_loops:
            self._strip_furniture_from_plan(plan, zone_plans)
        return plan, zone_plans

    @staticmethod
    def _standby_missed_running(mgr, sync_info: dict) -> bool:
        return sync_info.get("standby") is True and callable(getattr(mgr, "is_running", None)) and mgr.is_running()

    @staticmethod
    def _keepout_err_dict(msg: str, sync_info: dict) -> dict:
        return {"success": False, "keepout_sync_ok": False, "nav2_reload_ok": False, "keepout_sync_msg": msg, "message": msg, "keepout_sync": sync_info}

    @classmethod
    def _keepout_start_err(cls, mgr, sync_info):
        if not isinstance(sync_info, dict):
            return None
        if sync_info.get("nav2_reload_ok") is False:
            return cls._keepout_err_dict(sync_info.get("message") or "Keepout mask sync failed", sync_info)
        if cls._standby_missed_running(mgr, sync_info):
            from web.routes_map_helpers import set_keepout_sync_state
            msg = "Keepout mask sync missed restarted stack"
            set_keepout_sync_state(mgr, False, msg, True)
            return cls._keepout_err_dict(msg, {**sync_info, "nav2_reload_ok": False, "result": -1, "message": msg, "standby": False})
        return None

    def _clear_mgr_error_if_set(self) -> None:
        if self.mgr.error_state:
            self.mgr.clear_error()

    def _publish_mqtt_state(self) -> None:
        if self.mgr.mqtt_bridge:
            self.mgr.mqtt_bridge.publish_state()

    def _start_locked(self, zone_ids, vacuum: bool, brush: bool, dock_after: bool, lane_spacing_m=None, remap_mode: bool = False, remap_auto_save: bool = False, skip_furniture_loops: bool = False) -> dict:
        sync_info = self.mgr.sync_keepout_mask()
        ko_err = self._keepout_start_err(self.mgr, sync_info)
        if ko_err is not None:
            return ko_err
        all_zones, selected = self._select_zones(zone_ids)
        if not selected:
            return {"success": False, "message": "No matching cleaning zones selected"}
        plan, zone_plans = self._build_start_plan(selected, all_zones, lane_spacing_m, skip_furniture_loops)
        self.mgr.last_preview = plan
        total_wps = self._count_plan_wps(zone_plans)
        if total_wps == 0:
            return {"success": False, "message": "No reachable cleanable cells in selected zones"}
        self._clear_mgr_error_if_set()
        self._launch_mission_thread(zone_plans, total_wps, vacuum, brush, dock_after, remap_mode=remap_mode, remap_auto_save=remap_auto_save, skip_furniture_loops=skip_furniture_loops)
        self._publish_mqtt_state()
        return {"success": True, "message": self.message, "stats": plan["stats"], "keepout_sync": sync_info}

    @staticmethod
    def _is_dock_busy(mgr) -> bool:
        from web.routes_control import is_dock_job_running
        return (getattr(mgr, "docking_active", False) is True) or is_dock_job_running()

    def _start_job_conflict_err(self, remap_mode: bool):
        if getattr(self.mgr, "nav_state", "") == "navigating":
            return {"success": False, "message": "Stop active navigation before starting a cleaning mission", "_status": 409}
        if self._is_dock_busy(self.mgr):
            return {"success": False, "message": "Stop active docking before starting a cleaning mission", "_status": 409}
        if not remap_mode and getattr(self.mgr, "stack_mode", "") in ("mapping", "remap"):
            return {"success": False, "message": "Stop active mapping before starting a cleaning mission", "_status": 409}
        return None

    def _start_conflict_err(self, remap_mode: bool):
        from web.bridge_op_guards import calib_nav_busy_nonblocking
        from web.routes_control import _bridge_startup_busy_msg_locked
        if (busy := _bridge_startup_busy_msg_locked(self.mgr)) is not None:
            return {"success": False, "message": busy, "_status": 409}
        if calib_nav_busy_nonblocking({"calibrator": getattr(self.mgr, "calibrator", None)}, self.mgr):
            return {"success": False, "message": "Stop hardware calibration before cleaning", "_status": 409}
        return self._start_job_conflict_err(remap_mode)

    def _reserve_mission_start(self, remap_mode: bool):
        from web.routes_control import _BRIDGE_OP_LOCK
        with _BRIDGE_OP_LOCK:
            conflict = self._start_conflict_err(remap_mode)
            if conflict is not None:
                return conflict
            with self.lock:
                if self._starting or (self.thread and self.thread.is_alive()):
                    return {"success": False, "message": "Cleaning mission already running", "_status": 409}
                self._starting = True
        return None

    def _run_start_with_lock(self, zone_ids, vacuum, brush, dock_after, lane_spacing_m, remap_mode, remap_auto_save, skip_furniture_loops) -> dict:
        conflict = self._reserve_mission_start(bool(remap_mode))
        if conflict is not None:
            return conflict
        try:
            return self._start_locked(zone_ids, vacuum, brush, dock_after, lane_spacing_m=lane_spacing_m, remap_mode=remap_mode, remap_auto_save=remap_auto_save, skip_furniture_loops=skip_furniture_loops)
        finally:
            with self.lock:
                self._starting = False

    def start(self, zone_ids=None, vacuum: bool = True, brush: bool = True, dock_after: bool = True, lane_spacing_m=None, remap_mode: bool = False, remap_auto_save: bool = False, skip_furniture_loops: bool = False, _lock_held: bool = False) -> dict:
        if _lock_held:
            return self._run_start_with_lock(zone_ids, vacuum, brush, dock_after, lane_spacing_m, remap_mode, remap_auto_save, skip_furniture_loops)
        from web.routes_map import _MAPPING_OP_LOCK
        if not _MAPPING_OP_LOCK.acquire(blocking=False):
            return {"success": False, "message": "Another mapping or floor operation is in progress", "_status": 409}
        try:
            return self._run_start_with_lock(zone_ids, vacuum, brush, dock_after, lane_spacing_m, remap_mode, remap_auto_save, skip_furniture_loops)
        finally:
            _MAPPING_OP_LOCK.release()

    def _init_run_state(self, zone_plans: list, vacuum: bool, brush: bool, dock_after: bool, remap_mode: bool = False, remap_auto_save: bool = False, skip_furniture_loops: bool = False) -> dict:
        tracker = CleanedAreaTracker(self.mgr.meta)
        with self.lock:
            self.active_tracker, self.completed_zones = tracker, set()
            self.active_zone_id, self.active_phase, self.phase_wp_seq = None, "", 0
        self._motors_desired_on, self._motors_last_change_ts = False, 0.0
        self._reset_cleaned_streak()
        self._last_good_fuel_pct, self._low_batt_streak = 0.0, 0
        self._eco_off_s, self._eco_off_since, self._motor_zero_since = 0.0, None, 0.0
        self._eco_paused_stationary, self._stationary_pause_since = False, 0.0
        self._stationary_pause_xy = self._stationary_pause_yaw = None
        self._brush_guard = None
        return {
            "zone_plans": zone_plans, "vacuum": vacuum, "brush": brush, "dock_after": dock_after,
            "remap_mode": bool(remap_mode), "remap_auto_save": bool(remap_auto_save),
            "skip_furniture_loops": bool(skip_furniture_loops),
            "final_state": "done", "final_msg": "Remap completed" if remap_mode else "Clean completed",
            "run_id": datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"),
            "started_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "battery_start_pct": float(self.mgr.latest_status.get("fuel_pct") or 0.0),
            "room_metrics": [], "fault_snapshot": None, "step_done": 0,
            "total_steps": max(1, self.wp_total), "leg_start_ts": time.monotonic(),
            "recharge_cycles": 0, "planned_env_ver": 0, "tracker": tracker, "entered_any_zone": False,
        }

    def _try_enter_edge_zone(self, rs: dict, edge_wps: list, zname: str, zp: dict, z_idx: int):
        pre = TransitPreReplanner(self, zp, (float(edge_wps[0]["x"]), float(edge_wps[0]["y"])))
        entry_idx, ok = self._enter_zone_edge(rs, edge_wps, zname, on_poll=pre.maybe_start)
        if not ok:
            return False, None, None, False
        if entry_idx is None:
            return None, None, None, True
        from web.mission_replan_helpers import edge_zone_unusable
        zp, edge_wps, entry_idx = pre.adopt_if_ready(self, rs, zp, z_idx, entry_idx, edge_wps)
        if edge_zone_unusable(zp, edge_wps, entry_idx): return False, [], [], True
        floops, stripes, ok = self._run_edge_ring(rs, zp, z_idx, edge_wps, entry_idx)
        return True, floops, stripes, ok

    def _enter_stripes_or_skip(self, rs: dict, edge_wps: list, stripes: list, zname: str):
        if not stripes:
            return False, None, stripes, True
        entered, ok = self._enter_zone_stripes_fallback(rs, stripes, zname)
        if entered and edge_wps:
            rs["step_done"] += len(edge_wps)
            with self.lock:
                self.wp_index = rs["step_done"]
        return entered, None, stripes, ok

    def _try_enter_zone(self, rs: dict, edge_wps: list, stripes: list, zname: str, zp: dict, z_idx: int):
        res = self._try_enter_edge_zone(rs, edge_wps, zname, zp, z_idx) if edge_wps else (None, None, None, True)
        return res if res[0] is not None else self._enter_stripes_or_skip(rs, edge_wps, stripes, zname)

    def _checkpoint_after_zone(self, rs: dict, zid: str):
        if not (rs.get("remap_mode") and hasattr(self.mgr, "checkpoint_mapping")):
            return
        try:
            self.mgr.checkpoint_mapping(tag=zid)
        except Exception as exc:
            self.mgr.get_logger().warning(f"[SLAM_CHECKPOINT] Room checkpoint failed ({zid}): {exc}")

    @staticmethod
    def _effective_floops(rs: dict, raw_floops) -> list:
        return [] if rs.get("skip_furniture_loops") else list(raw_floops or [])

    def _finish_single_zone(self, rs: dict, zid: str) -> bool:
        with self.lock:
            self.completed_zones.add(zid)
            self.active_phase = "done"
        self._checkpoint_after_zone(rs, zid)
        return True

    def _skip_unreachable_zone(self, rs: dict, zname: str, edge_wps: list, floops: list, stripes: list) -> bool:
        self.mgr.get_logger().warning(f"Skipping unreachable room {zname} (failed room entry)")
        rs["step_done"] += len(edge_wps) + sum(len(fl) for fl in floops) + len(stripes)
        with self.lock:
            self.wp_index = rs["step_done"]
        return True

    def _run_zone_body(self, rs: dict, zp: dict, z_idx: int, floops: list, stripes: list) -> bool:
        rs["entered_any_zone"] = True
        stripes, ok = self._run_furniture_loops(rs, zp, z_idx, floops, stripes)
        return self._finish_single_zone(rs, zp["zone_id"]) if (ok and self._run_zone_stripes(rs, zp, z_idx, stripes)) else False

    def _zone_inputs(self, rs: dict, zp: dict) -> tuple:
        return list(zp.get("edge_waypoints") or []), self._effective_floops(rs, zp.get("furniture_edge_waypoints")), list(zp.get("stripe_waypoints") or [])

    def _prepare_single_zone(self, rs: dict, zp: dict, z_idx: int):
        if not self.wait_if_paused():
            return zp, False
        return self._pre_zone_prepare(rs, zp, z_idx)

    def _enter_or_skip_zone(self, rs: dict, zp: dict, z_idx: int, zname: str, edge_wps: list, floops: list, stripes: list) -> bool:
        if zp.get("_unreachable"): return self._skip_unreachable_zone(rs, zname, edge_wps, floops, stripes)
        entered, fl_upd, st_upd, ok = self._try_enter_zone(rs, edge_wps, stripes, zname, zp, z_idx)
        if not ok: return False
        if fl_upd is not None: floops, stripes = self._effective_floops(rs, fl_upd), st_upd
        return self._run_zone_body(rs, zp, z_idx, floops, stripes) if entered else self._skip_unreachable_zone(rs, zname, edge_wps, floops, stripes)

    def _run_single_zone(self, rs: dict, zp: dict, z_idx: int) -> bool:
        zp, ok = self._prepare_single_zone(rs, zp, z_idx)
        if not ok: return False
        edge_wps, floops, stripes = self._zone_inputs(rs, zp)
        return self._enter_or_skip_zone(rs, zp, z_idx, zp["zone_name"], edge_wps, floops, stripes)

    def _undock_if_needed(self):
        from web.standby_helpers import undock_skip_or_err
        skip, err = undock_skip_or_err(self.mgr)
        if skip: return
        if err: raise RuntimeError(err)
        self._set_msg("Undocking...")
        from web.mission_helpers_ops import undock_http_timeout_s
        r = self.mgr.call_driver("POST", "/internal/undock", timeout=undock_http_timeout_s(self.mgr))
        if not r.get("success"): raise RuntimeError(r.get("message") or "Undock failed")

    def _seed_one_zone_env_sig(self, zp: dict, init_ver: int, has_live: bool):
        ap = active_paths()
        zp["_planned_env_ver"] = init_ver
        zp["_planned_env_sig"] = (
            zone_live_env_sig(ap["map_pgm"], ap["live_env_pgm"], zp.get("polygon") or [], self.mgr.meta)
            if has_live else None
        )

    def _seed_planned_env_sigs(self, rs: dict, init_ver: int):
        rs["planned_env_ver"] = init_ver
        has_live = init_ver > 0 and os.path.exists(active_paths()["live_env_pgm"])
        for zp in rs["zone_plans"]:
            self._seed_one_zone_env_sig(zp, init_ver, has_live)

    def _record_initial_battery(self, rs: dict):
        cur_init = self.mgr.get_live_state(force=True)["status"]
        fuel_pct = float(cur_init.get("fuel_pct") or 0.0)
        if cur_init.get("fuel_valid") or fuel_pct > 0.0:
            rs["battery_start_pct"] = fuel_pct

    def _prepare_mission_start(self, rs: dict) -> bool:
        self._brush_guard = BrushGuard(kin=load_kinematics())
        if self.mgr.error_state:
            self.mgr.clear_error()
        if not self._ensure_engaged(max_tries=3):
            raise RuntimeError("Unable to engage robot")
        from web.mission_phase_helpers import fetch_fresh_pre_status
        cur_pre = fetch_fresh_pre_status(self.mgr)
        self._seed_planned_env_sigs(rs, int(cur_pre.get("live_env_version") or 0))
        self._undock_if_needed()
        if self.cancel_ev.is_set():
            rs["final_state"], rs["final_msg"] = "cancelled", "Cancelled before clean"
            return False
        self._record_initial_battery(rs)
        return True

    def _exec_zone_sequence(self, rs: dict, zone_plans: list):
        if not self._prepare_mission_start(rs):
            return
        idx, ok = 0, True
        while ok and idx < len(zone_plans):
            ok = self._run_single_zone(rs, zone_plans[idx], idx)
            idx += 1

    def _run(self, zone_plans: list, vacuum: bool, brush: bool, dock_after: bool, remap_mode: bool = False, remap_auto_save: bool = False, skip_furniture_loops: bool = False):
        rs = self._init_run_state(zone_plans, vacuum, brush, dock_after, remap_mode=remap_mode, remap_auto_save=remap_auto_save, skip_furniture_loops=skip_furniture_loops)
        try:
            self._exec_zone_sequence(rs, zone_plans)
        except Exception as exc:
            rs["fault_snapshot"] = self.mgr.capture_snapshot()
            rs["final_state"], rs["final_msg"] = "error", f"Clean mission error: {exc}"
            self.mgr.get_logger().error(rs["final_msg"])
        finally:
            self._finalize_mission_run(rs)

    def _set_msg(self, txt: str):
        with self.lock: self.message = txt
