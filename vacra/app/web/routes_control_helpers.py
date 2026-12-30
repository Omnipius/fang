# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat, zero-nesting helpers and module-level aiohttp handlers for routes_control."""

import asyncio
import math
import time
from aiohttp import web

from map_furniture_recognition import load_furniture_outlines
from map_polish import compute_dock_meta
from web.config import ADDON_VERSION, status_hazard_active
from web.mission_phase_helpers import live_engaged_fresh, sleep_stack_block_msg
from web.mission_runner import mission_is_busy


async def run_bg(fn, *args):
    return await asyncio.get_running_loop().run_in_executor(None, fn, *args)


def is_returning_state(mgr, ms: dict) -> bool:
    from web.bridge_op_guards import dock_is_active
    return dock_is_active(mgr) or (ms["state"] == "running" and "returning to dock" in (ms.get("message") or "").lower())
def is_error_top_state(mgr, s: dict, ms_st: str) -> bool: return bool(mgr.error_state or ms_st in ("fault", "error") or status_hazard_active(s))
def derive_top_state(mgr, live: dict, ms: dict, eff_ext_pwr=None, eff_chg=None) -> str:
    s, ms_st = live["status"], ms["state"]
    if is_error_top_state(mgr, s, ms_st): return "error"
    if is_returning_state(mgr, ms): return "returning"
    return _derive_non_error_state(live, ms_st, s, eff_ext_pwr=eff_ext_pwr, eff_chg=eff_chg)
def _docked_power(ep, chg) -> bool: return ep == 1 or (chg == 1 and ep != 0)
def _idle_or_docked_state(live: dict, ms_st: str, ep, chg=None) -> str:
    if ms_st == "recharging" or _docked_power(ep, chg): return "docked"
    return "navigating" if live["nav_state"] == "navigating" else "idle"
def _mqtt_publish_zones(mgr) -> None:
    from web.routes_zones import bump_zones_version
    bump_zones_version(mgr)
    if mgr.mqtt_bridge: mgr.mqtt_bridge.publish_discovery(); mgr.mqtt_bridge.publish_state()
def _mqtt_sync_keepout_safe(mgr) -> None:
    try:
        mgr.sync_keepout_mask()
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        from web.routes_map_helpers import set_keepout_sync_state; set_keepout_sync_state(mgr, False, str(exc), True)
        mgr.get_logger().warning(f"MQTT keepout mask sync failed: {exc}")
def mqtt_toggle_keepout(mgr, kid, val) -> None:
    from web.routes_map import _MAPPING_OP_LOCK
    if not _MAPPING_OP_LOCK.acquire(timeout=2.0):
        mgr.get_logger().warning(f"Skipping MQTT keepout toggle for {kid}: mapping or floor operation in progress"); return
    try:
        mgr.zones_mgr.toggle_keepout(kid, val)
        try: _mqtt_sync_keepout_safe(mgr)
        finally: _mqtt_publish_zones(mgr)
    finally: _MAPPING_OP_LOCK.release()
def estop_halt_motors(mgr) -> None:
    if mgr.is_running():
        for path in ("/internal/stop", "/internal/vacuum_off", "/internal/brush_off"): estop_call_path(mgr, path)


def _derive_non_error_state(live: dict, ms_st: str, s: dict, eff_ext_pwr=None, eff_chg=None) -> str:
    direct = {"running": "cleaning", "paused": "paused"}.get(ms_st)
    if direct is not None:
        return direct
    ep = s.get("ext_pwr") if eff_ext_pwr is None else eff_ext_pwr
    chg = s.get("charging_active") if eff_chg is None else eff_chg
    return _idle_or_docked_state(live, ms_st, ep, chg)


def _idle_nav(live: dict) -> bool:
    return (not live.get("stale")) and live.get("nav_state") != "navigating" and (live.get("status") or {}).get("busy") is None


def is_idle_for_dock(mgr, mission) -> bool:
    ms_st = (mission.get_status() or {}).get("state")
    return ms_st not in ("running", "recharging", "stopping") and _idle_nav(mgr.get_live_state(force=True) or {})


def check_idle_once(mgr, mission) -> bool:
    try:
        return is_idle_for_dock(mgr, mission)
    except Exception:
        return False


def estop_call_path(mgr, path: str) -> None:
    try:
        mgr.call_driver("POST", path, None, timeout=4.0)
    except Exception:
        pass


def engaged_dock_err(mgr):
    from web.standby_helpers import dock_backend_blocked_err
    if (bk_err := dock_backend_blocked_err(mgr)) is not None: return bk_err
    if mgr.is_running() and live_engaged_fresh(mgr): return None
    eng = mgr.engage(); return None if eng.get("success") else eng


def mqtt_stop(mgr, mission) -> None:
    from web.routes_control import cancel_dock_job
    cancel_dock_job(); mission.cancel()
    if mgr.is_running(): mgr.call_driver("POST", "/internal/stop", timeout=5.0)
    if mgr.mqtt_bridge: mgr.mqtt_bridge.publish_state()


def idle_watchdog_loop(tick_fn, mgr, mission) -> None:
    while True:
        time.sleep(15.0)
        _safe_watchdog_tick(tick_fn, mgr, mission)


def _safe_watchdog_tick(tick_fn, mgr, mission) -> None:
    try:
        tick_fn(mgr, mission)
    except Exception as exc:
        mgr.get_logger().warning(f"Idle watchdog error: {exc}")


def hash_asset_file(h, path: str) -> None:
    import os
    if not os.path.exists(path):
        return
    with open(path, "rb") as f:
        h.update(f.read())


def _live_meta_valid(live_meta) -> bool:
    if not isinstance(live_meta, dict): return False
    from zones_manager import ZonesManager
    try: ZonesManager._keepout_meta_params(live_meta); return True
    except (ValueError, TypeError): return False


def pick_active_meta(mgr):
    if mgr.stack_mode != "mapping":
        return mgr.meta
    live_meta = (mgr.get_live_state().get("status") or {}).get("live_map_meta")
    return live_meta if _live_meta_valid(live_meta) else mgr.meta


def live_or_static_meta(mgr):
    m = pick_active_meta(mgr)
    if not isinstance(m, dict):
        return m
    from kinematics_calibrator import load_kinematics
    kin = load_kinematics() or {}
    out = {
        **m,
        "furniture_outlines": [] if mgr.stack_mode == "mapping" else load_furniture_outlines(),
        "chassis_shape": kin.get("chassis_shape", "d_shape"),
        "chassis_radius_m": kin.get("chassis_radius_m", 0.168),
        "d_front_x": kin.get("d_front_x", 0.1525), "d_half_w": kin.get("d_half_w", 0.168),
        "d_rear_r": kin.get("d_rear_r", 0.1836), "corner_r": kin.get("corner_r", 0.018),
        "wall_sensor": kin.get("wall_sensor", "right"),
    }
    dock = compute_dock_meta(m)
    if dock is not None:
        out["dock"] = dock
    return out


def sleep_stack(mgr, mission=None) -> dict:
    from web.bridge_op_guards import end_sleep_op, try_begin_sleep_op
    if (busy := try_begin_sleep_op(mgr, mission)) is not None: return {"success": False, "message": busy, "_status": 409}
    try:
        if not mgr.is_running(): return {"success": True, "message": "Already in standby"}
        return {"success": False, "message": blk} if (blk := sleep_stack_block_msg(mgr)) else mgr.stop_stack()
    finally: end_sleep_op(mgr)


def _slim_preview(preview):
    if not isinstance(preview, dict):
        return None
    return {k: v for k, v in preview.items() if k not in ("waypoints", "zone_plans")}


def _refresh_ha_standby_cache(mgr) -> None:
    from web.standby_helpers import refresh_standby_cache
    refresh_standby_cache(mgr)


def _record_live_power_state(mgr, st: dict) -> None:
    ep = st.get("ext_pwr")
    if ep in (0, 1):
        mgr.last_known_ext_pwr = int(ep)
    if ep == 0:
        mgr._dock_snap_ext_pwr, mgr.last_known_charging = 0, 0
    elif "charging_active" in st:
        mgr.last_known_charging = int(bool(st.get("charging_active")))


def resolve_standby_telemetry(mgr, status: dict, mission=None, publish_mqtt: bool = True) -> tuple:
    from web.error_auto_clear import reconcile_resolved_error
    from web.standby_helpers import sync_docked_pose_on_ext_pwr, update_last_known_fuel
    st = status or {}
    if st.get("engaged") or st.get("passive_mapping"):
        mgr.standby_fuel_live = False; _record_live_power_state(mgr, st)
        reconcile_resolved_error(mgr, st, ext_pwr=st.get("ext_pwr"), charging=st.get("charging_active"), mission=mission, publish_mqtt=publish_mqtt)
        return bool(st.get("fuel_valid")), update_last_known_fuel(mgr, st), st.get("ext_pwr")
    update_last_known_fuel(mgr, st); _refresh_ha_standby_cache(mgr)
    ep, chg = getattr(mgr, "last_known_ext_pwr", None), getattr(mgr, "last_known_charging", None)
    sync_docked_pose_on_ext_pwr(mgr, st, ep, charging=chg)
    reconcile_resolved_error(mgr, st, ext_pwr=ep, charging=chg, mission=mission, publish_mqtt=publish_mqtt)
    return bool(st.get("fuel_valid")), getattr(mgr, "last_known_fuel_pct", None), ep


def _active_floor_safe() -> str:
    try:
        from web.paths import load_floors_index
        return str((load_floors_index() or {}).get("active_floor") or "main_floor")
    except Exception:
        return "main_floor"


def _slice_mission_path(ms: dict, since_path_idx):
    path = ms.get("actual_path") if isinstance(ms, dict) else None
    if since_path_idx is None or not isinstance(path, list):
        return ms
    idx = max(0, min(len(path), int(since_path_idx)))
    return {**ms, "actual_path": path[idx:], "actual_path_offset": idx, "actual_path_total": len(path)}


def _parse_since_path_idx(query):
    raw = (query or {}).get("since_path_idx")
    if raw is None or str(raw).strip() == "":
        return None
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return None


def build_state_payload(mgr, mission, since_path_idx: int = None) -> dict:
    from web.routes_control import undock_is_active; from web.routes_floors import _nav_starting_active
    live = mgr.get_live_state()
    _fuel_valid, last_fuel, _ep = resolve_standby_telemetry(mgr, live["status"], mission=mission, publish_mqtt=True)
    ms = mission.get_status(); show_prev = ms["state"] in ("running", "recharging", "stopping", "paused") or bool(ms.get("actual_path"))
    return {
        "version": ADDON_VERSION, "status": live["status"], "scan": live["scan"],
        "nav_state": live["nav_state"], "stack_mode": mgr.stack_mode, "nav_starting": _nav_starting_active(mgr),
        "docking_active": bool(getattr(mgr, "docking_active", False)) or _dock_thread_running(), "undock_active": undock_is_active(mgr),
        "calib_active": bool(getattr(getattr(mgr, "calibrator", None), "active", False)),
        "zones_version": int(getattr(mgr, "zones_version", 0)),
        "preview_gen": int(getattr(mgr, "preview_gen", 0)),
        "active_floor": _active_floor_safe(),
        "suction_preset": getattr(mgr, "suction_preset", "normal"),
        "mission": _slice_mission_path(ms, since_path_idx),
        "keepout_sync": live["keepout_sync"], "error_state": mgr.error_state,
        "last_motion": mgr.last_motion_summary,
        "preview": _slim_preview(mgr.last_preview) if show_prev else None,
        "last_known_fuel_pct": last_fuel, "last_known_ext_pwr": _ep, "last_known_charging": getattr(mgr, "last_known_charging", None), "last_known_raw_fuel_pct": getattr(mgr, "last_known_raw_fuel_pct", None), "standby_fuel_live": bool(getattr(mgr, "standby_fuel_live", False)), "bridge_switch_dirty": bool(getattr(mgr, "_bridge_switch_dirty", False)),
        **__import__("web.standby_helpers", fromlist=["backend_state_caps"]).backend_state_caps(mgr),
    }


def build_diag_payload(mgr) -> dict:
    return {
        "version": ADDON_VERSION, "error_state": mgr.error_state,
        "last_fault": mgr.diag.load_last_fault_full(),
        "live_snapshot": mgr.capture_snapshot() if mgr.is_running() else None,
        "runs": mgr.diag.list_runs(limit=15),
    }


def _ensure_started_for_cal(mgr):
    if mgr.is_running():
        return None
    wake = mgr.ensure_started(45.0, _lock_held=True)
    return None if wake.get("success") else wake


def _ensure_engaged_for_cal(mgr):
    if live_engaged_fresh(mgr): return None
    eng = mgr.engage(_lock_held=True)
    return None if eng.get("success") else eng


def _auto_cal_job_busy_msg(mgr, mission) -> str:
    if mission_is_busy(mission): return "Stop active cleaning mission before starting auto-calibration"
    if getattr(mgr, "nav_state", "") == "navigating": return "Stop active navigation before starting auto-calibration"
    if _dock_or_lock_busy(mgr, check_lock=False): return "Stop active dock or mapping job before starting auto-calibration"
    return "Stop active mapping run before starting auto-calibration" if getattr(mgr, "stack_mode", "") in ("mapping", "remap") else ""
def _auto_cal_busy_msg(mgr, mission, calibrator) -> str:
    from web.routes_control import _bridge_startup_busy_msg
    if (b := _bridge_startup_busy_msg(mgr)) is not None: return b
    if getattr(calibrator, "active", False) is True: return "Stop active calibration step before starting auto-calibration"
    return _auto_cal_job_busy_msg(mgr, mission)
def _do_auto_cal_start_locked(mgr, mission, calibrator) -> dict:
    from web.standby_helpers import backend_op_blocked_err
    if (bk := backend_op_blocked_err("Auto-calibration", "; use manual calibration values.", mgr=mgr)) is not None: return bk
    busy = _auto_cal_busy_msg(mgr, mission, calibrator)
    if busy: return {"success": False, "message": busy, "_status": 409}
    err = _ensure_started_for_cal(mgr) or _ensure_engaged_for_cal(mgr)
    return err if err is not None else mgr.call_driver("POST", "/internal/calibration/auto_start", {}, timeout=10.0)
def do_auto_cal_start(mgr, mission=None, calibrator=None) -> dict:
    from web.routes_map import _MAPPING_OP_LOCK
    if not _MAPPING_OP_LOCK.acquire(blocking=False): return {"success": False, "message": "Another mapping or calibration operation is in progress", "_status": 409}
    try: return _do_auto_cal_start_locked(mgr, mission, calibrator)
    finally: _MAPPING_OP_LOCK.release()


def do_auto_cal_status(mgr) -> dict:
    if not mgr.is_running():
        return {"active": False, "phase": "idle", "message": "Standby"}
    return mgr.call_driver("GET", "/internal/calibration/auto_status", None, 5.0)


async def json_bg(fn, *args):
    try:
        res = await run_bg(fn, *args)
    except RuntimeError as exc:
        return web.json_response({"success": False, "error": str(exc)}, status=409)
    except OSError as exc:
        return web.json_response({"success": False, "error": str(exc)}, status=500)
    status = int(res.pop("_status", 200)) if isinstance(res, dict) else 200
    return web.json_response(res, status=status)


async def read_json_dict(request) -> dict:
    try:
        data = await request.json()
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _mapping_lock_busy() -> bool:
    from web.routes_map import _MAPPING_OP_LOCK
    return bool(_MAPPING_OP_LOCK.locked())
def _dock_thread_running() -> bool:
    from web.routes_control import is_dock_job_running
    return bool(is_dock_job_running())
def _dock_or_lock_busy(mgr, check_lock: bool) -> bool:
    return bool(getattr(mgr, "docking_active", False) or _dock_thread_running() or (check_lock and _mapping_lock_busy()))
def _nav_or_bridge_busy(mgr) -> bool:
    from web.routes_control import _bridge_startup_busy_msg
    return getattr(mgr, "nav_state", "") == "navigating" or _bridge_startup_busy_msg(mgr) is not None
def calib_busy(mgr, mission, check_lock: bool = True) -> bool:
    return bool(mgr.is_running() or mission_is_busy(mission) or _nav_or_bridge_busy(mgr) or _dock_or_lock_busy(mgr, check_lock))
def set_app_ctx(app, ctx: dict) -> None:
    if hasattr(app, "__setitem__"): app["_rc_ctx"] = ctx
    else: setattr(app, "_rc_ctx", ctx)


def _ctx(request) -> dict:
    app = request.app
    return app["_rc_ctx"] if hasattr(app, "__getitem__") else getattr(app, "_rc_ctx")


def _try_start_calib_unlocked(mgr, mission, calibrator, step_name: str) -> tuple:
    if calib_busy(mgr, mission, check_lock=False): return None, "Sleep bridge / stop Nav2 & cleaning mission before running hardware calibration.", 409
    try: calibrator.start_step(step_name)
    except ValueError as exc: return None, str(exc), 400
    except RuntimeError as exc: return None, str(exc), 409
    return calibrator.get_status(), None, 200
def _start_calib_step_locked(mgr, mission, calibrator, step_name: str) -> tuple:
    from web.routes_map import _MAPPING_OP_LOCK
    if not _MAPPING_OP_LOCK.acquire(blocking=False): return None, "Another mapping or floor operation is in progress", 409
    try: return _try_start_calib_unlocked(mgr, mission, calibrator, step_name)
    finally: _MAPPING_OP_LOCK.release()
async def h_calib_step(request):
    from web.routes_zones import _read_json_obj_strict
    body, body_err = await _read_json_obj_strict(request)
    if body_err is not None: return web.json_response({"error": body_err}, status=400)
    raw_step = body.get("step", "")
    if not isinstance(raw_step, str) or not raw_step.strip(): return web.json_response({"error": "step must be a non-empty string"}, status=400)
    c, step_name = _ctx(request), raw_step.strip()
    status, err, code = await run_bg(_start_calib_step_locked, c["mgr"], c["mission"], c["calibrator"], step_name)
    return web.json_response({"error": err}, status=code) if err else web.json_response({"started": True, "step": step_name, "status": status})
async def h_calib_apply(request):
    from web.routes_robots import calib_apply_locked
    c = _ctx(request)
    try: saved = await run_bg(calib_apply_locked, c["mgr"], c["mission"], c["calibrator"]); return web.json_response({"success": True, "saved": saved, "status": await run_bg(c["calibrator"].get_status)})
    except RuntimeError as exc: return web.json_response({"error": str(exc)}, status=409)
    except OSError as exc: return web.json_response({"error": str(exc)}, status=500)
    except Exception as exc: return web.json_response({"error": str(exc)}, status=400)
async def h_calib_reset(request):
    from web.routes_robots import calib_reset_locked
    c = _ctx(request)
    try: saved = await run_bg(calib_reset_locked, c["mgr"], c["mission"], c["calibrator"])
    except RuntimeError as exc: return web.json_response({"error": str(exc)}, status=409)
    except OSError as exc: return web.json_response({"error": str(exc)}, status=500)
    return web.json_response({"success": True, "saved": saved, "status": await run_bg(c["calibrator"].get_status)})


async def h_disengage(request): from web.bridge_op_guards import disengage_stack; c = _ctx(request); return await json_bg(disengage_stack, c["mgr"], c["mission"])
async def h_estop(request): c = _ctx(request); return await json_bg(c["estop"], c["mgr"], c["mission"])
async def h_dock(request): c = _ctx(request); return await json_bg(c["start_dock"], c["mgr"], c["mission"], "api dock", False)
async def h_pause(request): return await json_bg(_ctx(request)["mission"].pause)
async def h_resume(request): return await json_bg(_ctx(request)["mission"].resume)
async def h_calib_cancel(request): return await json_bg(_ctx(request)["calibrator"].cancel)
async def h_diag(request): return await json_bg(build_diag_payload, _ctx(request)["mgr"])
async def h_diag_run(request):
    rec = await run_bg(_ctx(request)["mgr"].diag.load_run, request.match_info["id"])
    return web.json_response({"error": "Run not found"}, status=404) if rec is None else web.json_response(rec)
async def h_auto_cal_start(request): c = _ctx(request); return await json_bg(do_auto_cal_start, c["mgr"], c["mission"], c["calibrator"])
async def h_auto_cal_stop(request): return await json_bg(_ctx(request)["mgr"].call_driver, "POST", "/internal/calibration/auto_stop", {}, 5.0)
async def h_auto_cal_status(request): return await json_bg(do_auto_cal_status, _ctx(request)["mgr"])


async def h_index(request):
    return web.Response(text=await run_bg(_ctx(request)["index"]), content_type="text/html", headers={"Cache-Control": "no-store"})


async def h_meta(request):
    return await json_bg(live_or_static_meta, _ctx(request)["mgr"])


async def h_state(request):
    c = _ctx(request)
    since = _parse_since_path_idx(getattr(request, "query", None))
    return await json_bg(build_state_payload, c["mgr"], c["mission"], since)


async def h_wake(request):
    from web.routes_control import run_reserved_bridge_op; c = _ctx(request); return await run_reserved_bridge_op(c, "engage", lambda: c["mgr"].ensure_started(45.0))
async def h_sleep(request):
    c = _ctx(request); return await json_bg(sleep_stack, c["mgr"], c["mission"])


def _call_stop_driver_safe(mgr) -> dict:
    from web.bridge_op_guards import stop_disengage_result
    res = mgr.call_driver("POST", "/internal/stop", None, 5.0)
    return stop_disengage_result(mgr.disengage()) if (mgr.is_running() and not (isinstance(res, dict) and res.get("success", False))) else res
def _stop_with_failsafe(mgr, mission, start_dock_fn, dock_after: bool) -> dict:
    from web.bridge_op_guards import stop_with_failsafe_core
    return stop_with_failsafe_core(mgr, mission, start_dock_fn, dock_after, _call_stop_driver_safe)
async def h_stop(request):
    from web.routes_map_helpers import read_strict_json_bool
    dock_after, err = await read_strict_json_bool(request, "dock", False)
    if err is not None: return web.json_response({"error": err}, status=400)
    c = _ctx(request); return await json_bg(_stop_with_failsafe, c["mgr"], c["mission"], c["start_dock"], dock_after)
def _dock_refused_result(base: dict, err: str, running: bool, status: int = 200) -> dict:
    out = {**base, "docking": False, "dock_error": err} if running else {**base, "success": False, "message": err, "docking": False, "dock_error": err}
    return out if (running or status == 200) else {**out, "_status": status}
def _stop_dock_result(base: dict, dock_res, running: bool = True) -> dict:
    return _dock_refused_result(base, dock_res.get("message") or "Dock refused", running, int(dock_res.get("_status", 200))) if (isinstance(dock_res, dict) and dock_res.get("success") is False) else {**base, "docking": True}
def _maybe_start_stop_dock(start_dock_fn, mgr, mission, res, dock_after: bool, was_running=None) -> dict:
    if not dock_after: return res
    eff_run = mgr.is_running() if was_running is None else bool(was_running)
    return _stop_dock_result(res if isinstance(res, dict) else {"success": True}, start_dock_fn(mgr, mission, "stop dock", blocking=False), eff_run)


def _finite_coord(val, default=None):
    if val is None: return default
    if isinstance(val, bool): raise ValueError("boolean coordinate")
    f = float(val)
    if not math.isfinite(f): raise ValueError("non-finite coordinate")
    return f
def _parse_pose_req(d, req_xy: bool):
    if not isinstance(d, dict): raise ValueError("JSON object required")
    fallback = None if req_xy else 0.0
    x, y = _finite_coord(d.get("x"), fallback), _finite_coord(d.get("y"), fallback)
    if x is None or y is None: raise ValueError("x and y required")
    from web.routes_map_helpers import parse_bool_opt
    return x, y, _finite_coord(d.get("yaw"), 0.0), parse_bool_opt(d, "has_yaw", d.get("yaw") is not None)
def _nav_goal_locked(ctx: dict, x: float, y: float, yaw: float, has_yaw: bool) -> dict:
    from web.bridge_op_guards import try_begin_nav_goal
    prev, gen, busy = try_begin_nav_goal(ctx)
    if busy is not None: return {"success": False, "message": busy, "_status": 409}
    return {"success": False, "message": "Connect bridge first"} if gen < 0 else ctx["mgr"].send_nav_goal(x, y, yaw, has_yaw, _nav_token=(prev, gen))
async def h_nav(request):
    from web.routes_control import nav_busy_msg; ctx = _ctx(request)
    if (busy := nav_busy_msg(ctx)) is not None: return web.json_response({"success": False, "message": busy}, status=409)
    try: x, y, yaw, has_yaw = _parse_pose_req(await request.json(), True)
    except Exception as exc: return web.json_response({"error": f"Invalid navigate payload: {exc}"}, status=400)
    return await json_bg(_nav_goal_locked, ctx, x, y, yaw, has_yaw)
def _initialpose_locked(ctx: dict, x: float, y: float, yaw: float) -> dict:
    from web.bridge_op_guards import initialpose_locked_busy_msg; from web.routes_map import _MAPPING_OP_LOCK
    if not _MAPPING_OP_LOCK.acquire(blocking=False): raise RuntimeError("Another mapping or floor operation is in progress")
    try:
        if (busy := initialpose_locked_busy_msg(ctx)) is not None: return {"success": False, "message": busy, "_status": 409}
        return ctx["mgr"].publish_initial_pose(x, y, yaw)
    finally: _MAPPING_OP_LOCK.release()
async def h_initialpose(request):
    from web.routes_control import nav_busy_msg; ctx = _ctx(request)
    if (busy := nav_busy_msg(ctx, action="setting pose")) is not None: return web.json_response({"success": False, "message": busy}, status=409)
    if getattr(ctx["mgr"], "nav_state", "") == "navigating": return web.json_response({"success": False, "message": "Stop active navigation before setting pose"}, status=409)
    try: x, y, yaw, _ = _parse_pose_req(await request.json(), False)
    except Exception as exc: return web.json_response({"error": f"Invalid initialpose payload: {exc}"}, status=400)
    return await json_bg(_initialpose_locked, ctx, x, y, yaw)


async def h_relocalize(request):
    from web.routes_map_helpers import read_strict_json_bool
    force_global, err = await read_strict_json_bool(request, "force_global", False)
    if err is not None: return web.json_response({"error": err}, status=400)
    return await json_bg(_ctx(request)["mgr"].call_driver, "POST", "/internal/relocalize", {"force_global": force_global}, 20.0)


async def h_engage(request):
    from web.routes_control import run_reserved_bridge_op; c = _ctx(request); return await run_reserved_bridge_op(c, "engage", lambda: c["mgr"].engage())
async def h_undock(request): from web.standby_helpers import handle_undock_req; return await handle_undock_req(_ctx(request))


async def h_uart_recover(request): from web.standby_helpers import do_uart_recover; return await json_bg(do_uart_recover, _ctx(request)["mgr"])
async def h_error_clear(request): c = _ctx(request); return await json_bg(c["clear_errors"], c["mgr"], c["mission"])
async def h_calibration(request):
    from web.routes_robots import calibration_status_with_auto; c = _ctx(request); return await json_bg(calibration_status_with_auto, c["mgr"], c["calibrator"])
def make_driver_post_handler(path: str):
    async def _handler(request): return await json_bg(_ctx(request)["mgr"].call_driver, "POST", f"/internal/{path}", None, 10.0)
    return _handler
