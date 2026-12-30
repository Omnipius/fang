# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""REST routes for multi-robot profiles, per-robot tuning, and manual/preset calibration."""

from functools import partial
from aiohttp import web

from robot_profiles import (
    activate_robot, apply_manual_kinematics, apply_preset_kinematics,
    create_robot, delete_robot, get_active_robot, is_active_robot_id,
    list_robots, model_tuning_defaults, reset_active_robot_kinematics_to_model,
    reset_robot_tuning, robot_exists, sync_active_robot_kinematics,
    update_robot, update_robot_tuning,
)
from robot_profiles_helpers import robot_target_changes, safe_robot_port
from web.routes_control import run_bg
from web.routes_floors import _floor_switch_busy
from web.routes_zones import _read_json_obj_strict


def _err_resp(exc: Exception):
    if isinstance(exc, KeyError): return web.json_response({"success": False, "message": str(exc)}, status=404)
    if isinstance(exc, RuntimeError): return web.json_response({"success": False, "message": str(exc)}, status=409)
    if isinstance(exc, OSError): return web.json_response({"success": False, "message": str(exc)}, status=500)
    return web.json_response({"success": False, "message": str(exc)}, status=400)


def _cal_bridge_switch_for(robot: dict) -> str:
    from robot_tuning_env import normalize_robot_backend; return "" if normalize_robot_backend(robot.get("robot_backend"), robot.get("model", "")) == "ros2_cmd_vel" else str(robot.get("bridge_switch_entity") or "").strip()


def _apply_cal_target_fields(calibrator, robot: dict, clear_draft: bool = False) -> None:
    calibrator.robot_host = robot.get("host", calibrator.robot_host)
    calibrator.robot_port = safe_robot_port(robot.get("port"), safe_robot_port(calibrator.robot_port))
    calibrator.bridge_switch_entity = _cal_bridge_switch_for(robot)
    calibrator.bridge_gen = calibrator.default_bridge_gen = 2 if str(robot.get("model") or "").strip().lower() == "neato_xv" else 3
    __import__("robot_tuning_env").sync_cal_stop_dist(calibrator, robot.get("tuning"))
    if clear_draft:
        _clear_calib_draft(calibrator)


def _sync_calibrator_target(calibrator, robot: dict, clear_draft: bool = False) -> None:
    if calibrator is None or not isinstance(robot, dict):
        return
    lock = getattr(calibrator, "lock", None)
    if lock is not None:
        with lock:
            _apply_cal_target_fields(calibrator, robot, clear_draft)
        return
    _apply_cal_target_fields(calibrator, robot, clear_draft)


def _mgr_is_running(mgr) -> bool:
    fn = getattr(mgr, "is_running", None)
    return bool(callable(fn) and fn())


def _push_driver_suction(mgr, preset: str) -> None:
    if not (_mgr_is_running(mgr) and hasattr(mgr, "call_driver")):
        return
    try:
        mgr.call_driver("POST", "/internal/suction_preset", {"preset": preset}, 5.0)
    except Exception:
        pass


def _publish_mqtt_state(mgr) -> None:
    bridge = getattr(mgr, "mqtt_bridge", None)
    if bridge is None or not hasattr(bridge, "publish_state"):
        return
    try:
        bridge.publish_state()
    except Exception as exc:
        import logging
        logging.getLogger("web.routes_robots").warning("MQTT state publish failed: %s", exc)


def _forward_suction_preset(mgr, preset: str) -> None:
    if preset not in ("eco", "normal", "turbo"):
        return
    mgr.suction_preset = preset
    _push_driver_suction(mgr, preset)
    _publish_mqtt_state(mgr)


def _reset_standby_cache(mgr) -> None:
    mgr._standby_gen = int(getattr(mgr, "_standby_gen", 0) or 0) + 1
    for attr in ("last_known_fuel_pct", "last_known_raw_fuel_pct", "last_known_ext_pwr", "last_known_charging", "_ha_standby_ts", "_tcp_standby_ts", "_dock_snap_ext_pwr", "last_standby_health"):
        setattr(mgr, attr, None)
    mgr.standby_fuel_live = False


def _prev_mgr_target(mgr) -> tuple:
    if getattr(mgr, "_robot_target_synced", False): return (getattr(mgr, "robot_host", None), getattr(mgr, "robot_port", None), getattr(mgr, "bridge_switch_entity", None), getattr(mgr, "robot_backend", None), getattr(mgr, "battery_profile", ""))
    from battery_cal import effective_battery_profile; from robot_tuning_env import normalize_robot_backend; from web.config import BRIDGE_SWITCH, ROBOT_HOST, ROBOT_PORT
    bk = normalize_robot_backend(None); return (ROBOT_HOST, ROBOT_PORT, BRIDGE_SWITCH, bk, effective_battery_profile({"robot_backend": bk}))
def _target_changed(mgr, target: tuple) -> bool: return _prev_mgr_target(mgr) != target
def _resolved_robot_target(mgr, robot: dict) -> tuple:
    from battery_cal import effective_battery_profile; from robot_tuning_env import normalize_robot_backend
    bk = normalize_robot_backend(robot.get("robot_backend"), robot.get("model", ""))
    sw = "" if bk == "ros2_cmd_vel" else str(robot.get("bridge_switch_entity") or "").strip()
    return (robot.get("host", getattr(mgr, "robot_host", "")), safe_robot_port(robot.get("port"), safe_robot_port(getattr(mgr, "robot_port", 9100))), sw, bk, effective_battery_profile(robot))
def _robot_id_or_default(robot: dict) -> str:
    return str(robot.get("id") or "default")
def _sync_active_mgr_fields(mgr, calibrator, robot: dict, clear_draft: bool = False) -> None:
    _sync_calibrator_target(calibrator, robot, clear_draft=clear_draft)
    if mgr is None or not isinstance(robot, dict): return
    from robot_profiles_helpers import sync_mqtt_robot_name
    target = _resolved_robot_target(mgr, robot); host, port, sw, backend, bprof = target
    if _target_changed(mgr, target): _reset_standby_cache(mgr)
    mgr.robot_host, mgr.robot_port, mgr.bridge_switch_entity, mgr.robot_backend, mgr.battery_profile, mgr.active_robot_id, mgr._robot_target_synced = host, port, sw, backend, bprof, _robot_id_or_default(robot), True
    sync_mqtt_robot_name(mgr, robot.get("name")); _forward_suction_preset(mgr, (robot.get("tuning") or {}).get("suction_preset"))


def _calib_mgr_busy_msg(mgr, mission) -> str:
    if _floor_switch_busy(mgr, mission): return "Stop active job before changing calibration"
    if getattr(mgr, "_bridge_switch_dirty", False) is True: return "Previous bridge switch did not turn off; retry disengage before changing calibration"
    return "Stop running stack before changing calibration" if _mgr_is_running(mgr) else ""
def _calib_write_busy_msg(mgr, mission, calibrator) -> str:
    return "Stop active calibration step before changing calibration" if getattr(calibrator, "active", False) is True else ("" if mgr is None else _calib_mgr_busy_msg(mgr, mission))


def _set_calib_attr(calibrator, attr: str, val) -> None:
    if hasattr(calibrator, attr):
        setattr(calibrator, attr, val)


def _clear_calib_draft(calibrator, message: str = "") -> None:
    if hasattr(calibrator, "draft") and isinstance(calibrator.draft, dict):
        calibrator.draft.clear()
    _set_calib_attr(calibrator, "error", "")
    if message:
        _set_calib_attr(calibrator, "message", message)


def _run_with_calib_lock(calibrator, fn, *args, clear_draft: bool = False, clear_msg: str = ""):
    lock = getattr(calibrator, "lock", None)
    if lock is not None:
        with lock:
            res = fn(*args)
            if clear_draft: _clear_calib_draft(calibrator, clear_msg)
            return res
    res = fn(*args)
    if clear_draft: _clear_calib_draft(calibrator, clear_msg)
    return res


def _invalidate_preview(mgr) -> None:
    if mgr is None:
        return
    mgr.preview_gen = int(getattr(mgr, "preview_gen", 0)) + 1
    mgr.last_preview = None


def _run_calib_write_locked(mgr, mission, calibrator, fn, *args, clear_draft: bool = False, clear_msg: str = ""):
    from web.routes_map import _MAPPING_OP_LOCK
    if not _MAPPING_OP_LOCK.acquire(blocking=False):
        raise RuntimeError("Another mapping or calibration operation is in progress")
    try:
        busy = _calib_write_busy_msg(mgr, mission, calibrator)
        if busy:
            raise RuntimeError(busy)
        res = _run_with_calib_lock(calibrator, fn, *args, clear_draft=clear_draft, clear_msg=clear_msg)
        _invalidate_preview(mgr)
        return res
    finally:
        _MAPPING_OP_LOCK.release()


def _restore_calib_apply_fail(calibrator, snaps: list, prev_msg: str, exc: Exception) -> None:
    from robot_profiles_helpers import restore_kin_files
    restore_kin_files(snaps)
    _set_calib_attr(calibrator, "error", str(exc))
    _set_calib_attr(calibrator, "message", prev_msg)


def calib_apply_locked(mgr, mission, calibrator) -> dict:
    """Apply calibration draft and sync active robot profile atomically under lock."""
    def _do():
        from robot_profiles_helpers import snapshot_kin_files
        get_active_robot()
        snaps, prev_msg = snapshot_kin_files(), getattr(calibrator, "message", "")
        saved = calibrator.apply_draft()
        try: sync_active_robot_kinematics(saved)
        except Exception as exc: _restore_calib_apply_fail(calibrator, snaps, prev_msg, exc); raise
        return saved
    return _run_calib_write_locked(mgr, mission, calibrator, _do)


def calib_reset_locked(mgr, mission, calibrator) -> dict:
    """Reset calibration to the active robot's model preset atomically under lock."""
    def _do():
        _mid, saved = reset_active_robot_kinematics_to_model()
        return saved
    return _run_calib_write_locked(mgr, mission, calibrator, _do, clear_draft=True, clear_msg="Reset calibration to model defaults")


async def _h_robots_list(_mgr, _request):
    try: return web.json_response(await run_bg(list_robots))
    except (OSError, RuntimeError) as exc: return _err_resp(exc)


async def _h_robots_create(_mgr, request):
    body, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    try:
        robot = await run_bg(create_robot, body)
        return web.json_response({"success": True, "robot": robot, **(await run_bg(list_robots))})
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
        return _err_resp(exc)


def _existing_active_robot(rid: str):
    return _find_robot_entry(list_robots().get("robots") or [], rid) if is_active_robot_id(rid) else None
def _sync_updated_robot(mgr, mission, calibrator, rid: str, robot: dict, chg: bool, listing: dict) -> None:
    if listing.get("active_robot") != rid: return
    from web.routes_floors import reset_shared_floor_robot_state
    _sync_active_mgr_fields(mgr, calibrator, robot, clear_draft=chg)
    if chg: _invalidate_preview(mgr); reset_shared_floor_robot_state(mgr, mission, {"id": "__prev__"}, robot, False)
def _robot_edit_busy_msg(mgr, mission, calibrator) -> str:
    if getattr(calibrator, "active", False) is True: return "Stop active calibration step before editing the active robot"
    return "Stop active job before editing the active robot" if (mgr is not None and _floor_switch_busy(mgr, mission)) else ""
def _prep_target_edit(mgr, mission, calibrator, chg: bool) -> None:
    if not chg: return
    if (busy := _robot_edit_busy_msg(mgr, mission, calibrator)): raise RuntimeError(busy)
    _stop_stack_if_running(mgr)
def _update_robot_locked(mgr, mission, calibrator, rid: str, body: dict) -> tuple:
    from robot_profiles import validate_robot_update; from web.routes_map import _MAPPING_OP_LOCK
    if not _MAPPING_OP_LOCK.acquire(blocking=False): raise RuntimeError("Another mapping or robot operation is in progress")
    try:
        validate_robot_update(rid, body); chg, model_chg = robot_target_changes(_existing_active_robot(rid), body)
        _prep_target_edit(mgr, mission, calibrator, chg); robot = update_robot(rid, body); listing = list_robots()
        _sync_updated_robot(mgr, mission, calibrator, rid, robot, chg or model_chg, listing); return robot, listing
    finally: _MAPPING_OP_LOCK.release()


async def _h_robots_update(mgr, mission, calibrator, request):
    body, err = await _read_json_obj_strict(request)
    if err is not None: return web.json_response({"success": False, "message": err}, status=400)
    try:
        robot, listing = await run_bg(_update_robot_locked, mgr, mission, calibrator, request.match_info["id"], body)
        return web.json_response({"success": True, "robot": robot, **listing})
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc: return _err_resp(exc)


def _delete_robot_locked(mgr, mission, rid: str) -> dict:
    from web.routes_map import _MAPPING_OP_LOCK
    if not _MAPPING_OP_LOCK.acquire(blocking=False):
        raise RuntimeError("Another mapping or robot operation is in progress")
    try:
        if _floor_switch_busy(mgr, mission):
            raise RuntimeError("Stop active job before deleting robots")
        return delete_robot(rid)
    finally:
        _MAPPING_OP_LOCK.release()


async def _h_robots_delete(mgr, mission, request):
    try:
        res = await run_bg(_delete_robot_locked, mgr, mission, request.match_info["id"])
        return web.json_response({"success": True, **res, **(await run_bg(list_robots))})
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
        return _err_resp(exc)


def _floor_exists(floor_id: str) -> bool:
    from web.paths import list_floors
    return any(isinstance(fl, dict) and fl.get("id") == floor_id for fl in (list_floors().get("floors") or []))


def _rollback_robot(mgr, calibrator, prev_robot: dict) -> None:
    if not prev_robot:
        return
    activate_robot(prev_robot["id"])
    _sync_active_mgr_fields(mgr, calibrator, prev_robot)


def _needs_floor_switch(want: str) -> bool:
    from web.paths import get_active_floor_id
    return bool(want and want != get_active_floor_id() and _floor_exists(want))


def _dict_err_msg(body) -> str:
    return str(body.get("error") or body.get("message") or "") if isinstance(body, dict) else ""


def _floor_switch_result(res) -> tuple:
    if isinstance(res, tuple) and len(res) >= 2: return _tuple_floor_result(res)
    return (res.get("success") is False, _dict_err_msg(res)) if isinstance(res, dict) else (False, "")
def _tuple_floor_result(res: tuple) -> tuple:
    body, code = res[0], int(res[1]); return (code >= 400 or (isinstance(body, dict) and body.get("success") is False)), _dict_err_msg(body)
def _run_floor_switch(mgr, mission, want: str) -> tuple:
    from web.routes_floors import _activate_floor_locked
    if not _needs_floor_switch(want): return False, ""
    return _floor_switch_result(_activate_floor_locked(mgr, mission, want))
def _switch_floor_or_rollback(mgr, mission, calibrator, prev_robot: dict, robot: dict) -> bool:
    want = str(robot.get("default_floor") or "").strip(); switched = _needs_floor_switch(want)
    try: failed, msg = _run_floor_switch(mgr, mission, want)
    except Exception: _rollback_robot(mgr, calibrator, prev_robot); raise
    if failed: _rollback_robot(mgr, calibrator, prev_robot); raise RuntimeError(msg or f"Failed to switch to default floor '{want}'")
    return switched


def _mgr_active_or_dirty(mgr) -> bool: return _mgr_is_running(mgr) or getattr(mgr, "_bridge_switch_dirty", False) is True
def _stop_stack_if_running(mgr) -> None:
    if not _mgr_active_or_dirty(mgr): return
    if callable(getattr(mgr, "disengage", None)): mgr.disengage(_lock_held=True)
    elif hasattr(mgr, "stop_stack"): mgr.stop_stack()
    if _mgr_active_or_dirty(mgr): raise RuntimeError("Failed to turn off previous robot bridge switch; retry before switching robots")


def _activate_busy_msg(mgr, mission, calibrator) -> str:
    if getattr(calibrator, "active", False) is True or _floor_switch_busy(mgr, mission):
        return "Stop active mission, mapping, docking, or calibration before switching robots"
    return ""


def _find_robot_entry(robots: list, rid: str) -> dict:
    for x in robots:
        if isinstance(x, dict) and x.get("id") == rid: return x
    return {}
def _target_robot_floor(rid: str) -> str:
    return str(_find_robot_entry(list_robots().get("robots") or [], rid).get("default_floor") or "").strip()
def _precheck_target_floor(rid: str, switch_floor: bool) -> None:
    if switch_floor: _needs_floor_switch(_target_robot_floor(rid))
def _sync_activated_robot(mgr, calibrator, prev: dict, robot: dict) -> None:
    try: _sync_active_mgr_fields(mgr, calibrator, robot, clear_draft=False); _invalidate_preview(mgr)
    except Exception: _rollback_robot(mgr, calibrator, prev); raise
def _activate_robot_locked(mgr, mission, calibrator, rid: str, switch_floor: bool) -> dict:
    from web.routes_map import _MAPPING_OP_LOCK
    if not _MAPPING_OP_LOCK.acquire(blocking=False): raise RuntimeError("Another mapping or robot operation is in progress")
    try:
        if (busy := _activate_busy_msg(mgr, mission, calibrator)): raise RuntimeError(busy)
        if not robot_exists(rid): raise KeyError(f"Robot '{rid}' not found")
        _precheck_target_floor(rid, switch_floor); prev = get_active_robot(); _stop_stack_if_running(mgr); robot = activate_robot(rid)
        _sync_activated_robot(mgr, calibrator, prev, robot)
        from web.routes_floors import reset_shared_floor_robot_state
        reset_shared_floor_robot_state(mgr, mission, prev, robot, _switch_floor_or_rollback(mgr, mission, calibrator, prev, robot) if switch_floor else False)
        _sync_calibrator_target(calibrator, robot, clear_draft=True); return robot
    finally: _MAPPING_OP_LOCK.release()


def _parse_switch_floor(body: dict) -> bool:
    if "switch_floor" not in body or body["switch_floor"] is None:
        return True
    val = body["switch_floor"]
    if isinstance(val, bool):
        return val
    raise ValueError("switch_floor must be a boolean")


async def _h_robots_activate(mgr, mission, calibrator, request):
    body, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    try:
        switch_floor = _parse_switch_floor(body)
        robot = await run_bg(_activate_robot_locked, mgr, mission, calibrator, request.match_info["id"], switch_floor)
        return web.json_response({"success": True, "robot": robot, **(await run_bg(list_robots))})
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
        return _err_resp(exc)


async def _h_tuning_get(_mgr, request):
    rid = request.match_info["id"]
    try: listing = await run_bg(list_robots)
    except (OSError, RuntimeError) as exc: return _err_resp(exc)
    robot = next((r for r in listing["robots"] if r.get("id") == rid), None)
    if robot is None:
        return web.json_response({"success": False, "message": f"Robot '{rid}' not found"}, status=404)
    return web.json_response({
        "success": True, "robot_id": rid, "model": robot.get("model"),
        "tuning": robot.get("tuning"), "tuning_schema": listing["tuning_schema"],
        "model_defaults": model_tuning_defaults(robot.get("model", "neato_d3_d7")),
    })


def _run_tuning_op_locked(mgr, rid: str, fn, arg) -> dict:
    from web.routes_map import _MAPPING_OP_LOCK
    if not _MAPPING_OP_LOCK.acquire(blocking=False):
        raise RuntimeError("Another mapping or robot operation is in progress")
    try:
        tuning = fn(rid, arg)
        if is_active_robot_id(rid):
            _forward_suction_preset(mgr, (tuning or {}).get("suction_preset")); __import__("robot_tuning_env").sync_cal_stop_dist(getattr(mgr, "calibrator", None), tuning)
            _invalidate_preview(mgr)
        return tuning
    finally:
        _MAPPING_OP_LOCK.release()


def _update_tuning_and_sync(mgr, rid: str, body: dict) -> dict:
    return _run_tuning_op_locked(mgr, rid, update_robot_tuning, body)


def _reset_tuning_and_sync(mgr, rid: str, key) -> dict:
    return _run_tuning_op_locked(mgr, rid, reset_robot_tuning, key)


async def _h_tuning_update(mgr, request):
    body, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    rid = request.match_info["id"]
    try:
        tuning = await run_bg(_update_tuning_and_sync, mgr, rid, body)
        return web.json_response({"success": True, "robot_id": rid, "tuning": tuning})
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
        return _err_resp(exc)


def _parse_reset_key(body: dict):
    if "key" not in body:
        return None, None
    raw = body.get("key")
    if not isinstance(raw, str) or not raw.strip():
        return None, "key must be a non-empty string"
    return raw.strip(), None


async def _h_tuning_reset(mgr, request):
    body, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    key, kerr = _parse_reset_key(body)
    if kerr is not None:
        return web.json_response({"success": False, "message": kerr}, status=400)
    rid = request.match_info["id"]
    try:
        tuning = await run_bg(_reset_tuning_and_sync, mgr, rid, key)
        return web.json_response({"success": True, "robot_id": rid, "tuning": tuning})
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
        return _err_resp(exc)


def _calib_manual_locked(mgr, mission, calibrator, body: dict) -> dict:
    return _run_calib_write_locked(mgr, mission, calibrator, apply_manual_kinematics, body, clear_draft=True, clear_msg="Manual calibration saved")
def _calib_preset_locked(mgr, mission, calibrator, model: str) -> tuple:
    def _do():
        prev = get_active_robot(); mid, saved = apply_preset_kinematics(model); robot = get_active_robot(); _sync_active_mgr_fields(mgr, calibrator, robot, clear_draft=False)
        if (prev.get("model"), prev.get("robot_backend")) != (robot.get("model"), robot.get("robot_backend")):
            from web.routes_floors import reset_shared_floor_robot_state; reset_shared_floor_robot_state(mgr, mission, {"id": "__prev__"}, robot, False)
        return mid, saved
    return _run_calib_write_locked(mgr, mission, calibrator, _do, clear_draft=True, clear_msg="Loaded model preset defaults")


async def _h_calib_manual(mgr, mission, calibrator, request):
    body, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    try:
        saved = await run_bg(_calib_manual_locked, mgr, mission, calibrator, body)
        return web.json_response({"success": True, "saved": saved, "status": await run_bg(calibrator.get_status)})
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
        return _err_resp(exc)


async def _h_calib_preset(mgr, mission, calibrator, request):
    body, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    try:
        model, saved = await run_bg(_calib_preset_locked, mgr, mission, calibrator, body.get("model", ""))
        return web.json_response({"success": True, "model": model, "saved": saved, "status": await run_bg(calibrator.get_status)})
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
        return _err_resp(exc)


def _safe_auto_cal_status(mgr):
    from web.routes_control_helpers import do_auto_cal_status
    if mgr is None or not _mgr_is_running(mgr):
        return None
    try:
        return do_auto_cal_status(mgr)
    except Exception:
        return None


def calibration_status_with_auto(mgr, calibrator) -> dict:
    """Return manual calibrator status plus active driver auto-calibration state if running."""
    st = calibrator.get_status()
    auto_st = _safe_auto_cal_status(mgr)
    if isinstance(auto_st, dict) and auto_st.get("active") is True:
        return {**st, "auto_cal_active": True, "auto_cal": auto_st}
    return st


def register_robot_routes(app, mgr, mission, calibrator):
    """Register multi-robot profiles, tuning, and manual/preset calibration endpoints."""
    app.router.add_get("/api/robots", partial(_h_robots_list, mgr))
    app.router.add_post("/api/robots", partial(_h_robots_create, mgr))
    app.router.add_patch("/api/robots/{id}", partial(_h_robots_update, mgr, mission, calibrator))
    app.router.add_delete("/api/robots/{id}", partial(_h_robots_delete, mgr, mission))
    app.router.add_post("/api/robots/{id}/activate", partial(_h_robots_activate, mgr, mission, calibrator))
    app.router.add_get("/api/robots/{id}/tuning", partial(_h_tuning_get, mgr))
    app.router.add_patch("/api/robots/{id}/tuning", partial(_h_tuning_update, mgr))
    app.router.add_post("/api/robots/{id}/tuning/reset", partial(_h_tuning_reset, mgr))
    app.router.add_post("/api/calibration/manual", partial(_h_calib_manual, mgr, mission, calibrator))
    app.router.add_post("/api/calibration/preset", partial(_h_calib_preset, mgr, mission, calibrator))
