# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""REST endpoints for multi-floor listing, creation, activation, and deletion."""

from functools import partial

from aiohttp import web

from map_yaml import is_placeholder_map, normalize_ros_map, parse_map_yaml
from web.mission_runner import mission_is_busy
from web.nav2_manager_helpers import load_persisted_pose
from web.paths import (
    activate_floor, create_floor, delete_floor, floor_paths, get_active_floor_id,
    ha_floor_mirror_dir, list_floors, rename_floor, sync_floor_mirror_if_changed,
)
from web.routes_control import run_bg
from zones_manager import ZonesManager


def _reset_mission_overlays(mission) -> None:
    if mission is None:
        return
    mission.active_tracker = None
    mission.completed_zones = set()
    mission.active_zones = []
    mission.active_zone_id = None
    mission.active_phase = ""
    mission.wp_index = 0
    mission.wp_total = 0
    if getattr(mission, "state", None) in ("fault", "error"):
        mission.state = "idle"
        mission.message = "Idle"


def _mgr_is_running(mgr) -> bool:
    return bool(callable(getattr(mgr, "is_running", None)) and mgr.is_running())


def _reset_mgr_error_state(mgr) -> None:
    mgr.error_state = None
    mgr.last_motion_summary = None
    if _mgr_is_running(mgr):
        return
    if getattr(mgr, "stack_mode", None) == "error":
        mgr.stack_mode = "standby"
    if getattr(mgr, "nav_state", None) == "error":
        mgr.nav_state = "standby"


def _reset_floor_overlays(mgr, mission=None, pose_path: str = None, bump_zones: bool = True) -> None:
    mgr.preview_gen = int(getattr(mgr, "preview_gen", 0)) + 1
    mgr.last_preview = {"waypoints": [], "segments": [], "stats": {}}
    _reset_mgr_error_state(mgr)
    pose, known = load_persisted_pose(pose_path) if pose_path else ([0.0, 0.0, 0.0], False)
    mgr.last_amcl, mgr.has_known_pose = pose, known
    mgr._last_pose_save_ts, mgr._last_saved_pose = 0.0, None
    mgr._dock_snap_ext_pwr, mgr._state_cache_val, mgr._state_cache_ts = None, None, 0.0
    if isinstance(getattr(mgr, "latest_status", None), dict):
        mgr.latest_status["amcl"] = list(pose)
    if bump_zones:
        from web.routes_zones import bump_zones_version
        bump_zones_version(mgr)
    _reset_mission_overlays(mission)


def _same_robot_id(prev, robot) -> bool:
    return isinstance(prev, dict) and isinstance(robot, dict) and prev.get("id") == robot.get("id")


def reset_shared_floor_robot_state(mgr, mission, prev: dict, robot: dict, switched: bool) -> None:
    if mgr is None or switched or _same_robot_id(prev, robot):
        return
    _reset_floor_overlays(mgr, mission=mission, pose_path=None, bump_zones=False)
    _clear_persisted_diag_error(mgr)


def _load_floor_meta(fp: dict, floor_id: str = "") -> tuple:
    from PIL import Image
    import os
    from map_layers import ensure_map_layers
    synced = bool(floor_id) and sync_floor_mirror_if_changed(fp["maps_dir"], fp["floor_dir"], ha_floor_mirror_dir(floor_id))
    normalize_ros_map(fp["map_pgm"], fp["map_yaml"])
    ensure_map_layers(fp["maps_dir"])
    meta = {"resolution": 0.05, "origin": [-4.0, -4.0, 0.0], "width": 160, "height": 160}
    if os.path.isfile(fp["map_yaml"]):
        meta.update(parse_map_yaml(fp["map_yaml"]))
    if os.path.isfile(fp["map_pgm"]):
        with Image.open(fp["map_pgm"]) as im:
            meta["width"], meta["height"] = im.size
    meta["has_real_map"] = not is_placeholder_map(fp["map_pgm"], fp["map_yaml"])
    return meta, synced


def _try_recompute_rooms(zm, meta: dict, map_pgm: str) -> None:
    try:
        zm.recompute_rooms(meta, map_pgm)
    except RuntimeError:
        pass


def _needs_room_recompute(zm, synced: bool) -> bool:
    return bool(synced or not (zm.get_all() or {}).get("cleaning_zones"))


def _maybe_recompute_floor_rooms(zm, fp: dict, meta: dict, synced: bool) -> None:
    if not meta.get("has_real_map") or getattr(zm, "_corrupt_on_disk", False) is True:
        return
    if _needs_room_recompute(zm, synced):
        _try_recompute_rooms(zm, meta, fp["map_pgm"])


def _apply_compiled_keepout_status(mgr, compiled: dict) -> None:
    from web.routes_map_helpers import set_keepout_sync_state
    if isinstance(compiled, dict) and compiled.get("skipped_corrupt"):
        set_keepout_sync_state(mgr, False, "Keepout sync skipped (corrupt zones.json)", True)
        return
    cnt = compiled.get("enabled_keepouts", 0) if isinstance(compiled, dict) else 0
    set_keepout_sync_state(mgr, True, f"Standby ({cnt} active)", False)


def _commit_reloaded_floor(mgr, new_zm, fp: dict, meta: dict, mission=None) -> None:
    from web.routes_zones import set_zones_mgr_and_bump
    compiled = new_zm.compile_keepout_mask(meta, pgm_path=fp["keepout_pgm"], yaml_path=fp["keepout_yaml"])
    mgr.meta = meta
    set_zones_mgr_and_bump(mgr, new_zm)
    _apply_compiled_keepout_status(mgr, compiled)
    _reset_floor_overlays(mgr, mission=mission, pose_path=fp["last_pose_json"], bump_zones=False)


def _reload_mgr_for_floor(mgr, fp: dict, mission=None, floor_id: str = "") -> dict:
    meta, synced = _load_floor_meta(fp, floor_id=floor_id)
    new_zm = ZonesManager(fp["zones_json"])
    _maybe_recompute_floor_rooms(new_zm, fp, meta, synced)
    sync_lock = getattr(mgr, "sync_lock", None)
    if sync_lock is not None:
        with sync_lock:
            _commit_reloaded_floor(mgr, new_zm, fp, meta, mission=mission)
    else:
        _commit_reloaded_floor(mgr, new_zm, fp, meta, mission=mission)
    _refresh_mqtt_quiet(mgr)
    return meta


def _status_is_auto_cal(st) -> bool:
    return isinstance(st, dict) and st.get("busy") == "auto_cal"


def _mgr_live_status_dict(mgr):
    if not (hasattr(mgr, "is_running") and mgr.is_running() and hasattr(mgr, "get_live_state")):
        return None
    live = mgr.get_live_state()
    return live.get("status") if isinstance(live, dict) else None


def _auto_cal_busy(mgr) -> bool:
    if hasattr(mgr, "is_running") and not mgr.is_running():
        return False
    live = _mgr_live_status_dict(mgr)
    if live is not None:
        return _status_is_auto_cal(live)
    return _status_is_auto_cal(getattr(mgr, "latest_status", None))


def _dock_or_undock_flag(mgr) -> bool:
    from web.routes_control import undock_is_active
    return bool(getattr(mgr, "docking_active", False)) or undock_is_active(mgr)


def _dock_or_calib_busy(mgr) -> bool:
    from web.routes_control import is_dock_job_running
    cal_active = getattr(getattr(mgr, "calibrator", None), "active", False) is True
    return bool(_dock_or_undock_flag(mgr) or getattr(mgr, "calib_active", False) or cal_active or _auto_cal_busy(mgr) or is_dock_job_running())


def _nav_starting_active(mgr) -> bool:
    cnt = getattr(mgr, "_nav_starting_cnt", 0)
    return isinstance(cnt, int) and not isinstance(cnt, bool) and cnt > 0


def _floor_switch_busy(mgr, mission) -> bool:
    from web.routes_control import _bridge_startup_busy_msg
    return (
        mission_is_busy(mission)
        or _dock_or_calib_busy(mgr)
        or (_bridge_startup_busy_msg(mgr) is not None)
        or getattr(mgr, "nav_state", "") == "navigating"
        or getattr(mgr, "stack_mode", "") in ("mapping", "remap")
    )


def _mgr_active_or_dirty(mgr) -> bool:
    running = hasattr(mgr, "is_running") and mgr.is_running()
    return bool(running or getattr(mgr, "_bridge_switch_dirty", False) is True)


def _stop_stack_if_running(mgr) -> bool:
    if not _mgr_active_or_dirty(mgr):
        return True
    if callable(getattr(mgr, "disengage", None)):
        mgr.disengage(_lock_held=True)
    else:
        mgr.stop_stack()
    return not _mgr_active_or_dirty(mgr)


async def _h_list_floors(_request):
    try:
        return web.json_response(list_floors())
    except (RuntimeError, OSError) as exc:
        return web.json_response({"error": str(exc)}, status=_floor_err_status(exc))


def _with_floor_lock(fn, *args) -> tuple:
    from web.routes_map import _MAPPING_OP_LOCK
    if not _MAPPING_OP_LOCK.acquire(blocking=False):
        return {"error": "Another mapping or floor operation is in progress"}, 409
    try:
        return fn(*args)
    finally:
        _MAPPING_OP_LOCK.release()


def _floor_err_status(exc: Exception) -> int:
    if isinstance(exc, KeyError): return 404
    if isinstance(exc, RuntimeError): return 409
    if isinstance(exc, OSError): return 500
    return 400


def _create_floor_locked(mgr, name: str, floor_id: str) -> tuple:
    try:
        entry = create_floor(name, floor_id)
    except ValueError as exc:
        msg = str(exc)
        return {"error": msg}, (409 if "exists" in msg.lower() else 400)
    except (RuntimeError, OSError) as exc:
        return {"error": str(exc)}, _floor_err_status(exc)
    _refresh_mqtt_quiet(mgr)
    return {"success": True, "floor": entry}, 201


def _rename_floor_locked(mgr, floor_id: str, name: str) -> tuple:
    try:
        entry = rename_floor(floor_id, name)
    except ValueError as exc:
        msg = str(exc)
        return {"error": msg}, (409 if "exists" in msg.lower() else 400)
    except (KeyError, RuntimeError, OSError) as exc:
        return {"error": str(exc)}, _floor_err_status(exc)
    _refresh_mqtt_quiet(mgr)
    return {"success": True, "floor": entry}, 200


def _delete_floor_locked(mgr, floor_id: str) -> tuple:
    try:
        res = delete_floor(floor_id)
    except (KeyError, ValueError, RuntimeError, OSError) as exc:
        status = 409 if isinstance(exc, ValueError) else _floor_err_status(exc)
        return {"error": str(exc)}, status
    _refresh_mqtt_quiet(mgr)
    return {"success": True, **res}, 200


async def _h_create_floor(mgr, request):
    from web.routes_zones import _read_json_obj_strict
    body, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"error": err}, status=400)
    res, status = await run_bg(_with_floor_lock, _create_floor_locked, mgr, body.get("name", ""), body.get("id", ""))
    return web.json_response(res, status=status)


async def _h_rename_floor(mgr, request):
    from web.routes_zones import _read_json_obj_strict
    body, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"error": err}, status=400)
    res, status = await run_bg(_with_floor_lock, _rename_floor_locked, mgr, request.match_info["id"], body.get("name", ""))
    return web.json_response(res, status=status)


def _floor_exists(floor_id: str) -> bool:
    return any(str(f.get("id")) == str(floor_id) for f in (list_floors().get("floors") or []))


def _rollback_active_floor(prev_floor: str) -> None:
    try:
        activate_floor(prev_floor)
    except Exception:
        pass


def _snapshot_mission(mission):
    if mission is None:
        return None
    return (
        getattr(mission, "active_tracker", None),
        set(getattr(mission, "completed_zones", set()) or set()),
        list(getattr(mission, "active_zones", []) or []),
        getattr(mission, "active_zone_id", None),
        getattr(mission, "active_phase", ""),
        getattr(mission, "wp_index", 0),
        getattr(mission, "wp_total", 0),
        getattr(mission, "state", "idle"),
        getattr(mission, "message", "Idle"),
    )


def _restore_mission(mission, msnap) -> None:
    if mission is None or msnap is None:
        return
    (mission.active_tracker, mission.completed_zones, mission.active_zones,
     mission.active_zone_id, mission.active_phase, mission.wp_index, mission.wp_total) = msnap[:7]
    if len(msnap) > 8:
        mission.state, mission.message = msnap[7], msnap[8]


def _refresh_mqtt_quiet(mgr) -> None:
    bridge = getattr(mgr, "mqtt_bridge", None)
    if not bridge:
        return
    try:
        bridge.zones_mgr = mgr.zones_mgr
        bridge.publish_discovery()
        bridge.publish_state()
    except Exception as exc:
        if hasattr(mgr, "get_logger"):
            mgr.get_logger().warning(f"Floor MQTT refresh failed: {exc}")


def _snapshot_mgr_floor(mgr, mission=None) -> tuple:
    ls = getattr(mgr, "latest_status", None)
    amcl = list(ls["amcl"]) if (isinstance(ls, dict) and isinstance(ls.get("amcl"), list)) else None
    return (
        getattr(mgr, "meta", None), getattr(mgr, "zones_mgr", None),
        getattr(mgr, "last_amcl", None), getattr(mgr, "has_known_pose", False),
        getattr(mgr, "last_preview", None), getattr(mgr, "_last_pose_save_ts", 0.0),
        getattr(mgr, "_last_saved_pose", None), getattr(mgr, "zones_version", 0),
        getattr(mgr, "error_state", None), getattr(mgr, "keepout_sync_ok", True),
        getattr(mgr, "keepout_sync_msg", ""), getattr(mgr, "_keepout_sync_local_err", False), amcl, _snapshot_mission(mission),
        getattr(mgr, "_dock_snap_ext_pwr", None),
        getattr(mgr, "stack_mode", None), getattr(mgr, "nav_state", None), getattr(mgr, "last_motion_summary", None),
    )


def _restored_stopped_state(val, running: bool):
    return val if (running or val in (None, "error", "standby")) else "standby"


def _clear_persisted_diag_error(mgr) -> None:
    diag = getattr(mgr, "diag", None)
    if diag is not None and callable(getattr(diag, "clear_error", None)):
        diag.clear_error()


def _restore_mgr_error_fields(mgr, snap: tuple) -> None:
    if len(snap) <= 17:
        return
    running = _mgr_is_running(mgr)
    if snap[15] is not None:
        mgr.stack_mode = _restored_stopped_state(snap[15], running)
    if snap[16] is not None:
        mgr.nav_state = _restored_stopped_state(snap[16], running)
    mgr.last_motion_summary = snap[17]


def _restore_mgr_floor(mgr, snap: tuple, mission=None) -> None:
    from web.routes_map_helpers import set_keepout_sync_state
    from web.routes_zones import set_zones_mgr_and_bump
    (mgr.meta, prev_zm, mgr.last_amcl, mgr.has_known_pose,
     mgr.last_preview, mgr._last_pose_save_ts, mgr._last_saved_pose,
     prev_zv, mgr.error_state, ks_ok, ks_msg, ks_local_err, amcl, msnap) = snap[:14]
    mgr._dock_snap_ext_pwr = snap[14] if len(snap) > 14 else None
    _restore_mgr_error_fields(mgr, snap)
    mgr._state_cache_val, mgr._state_cache_ts = None, 0.0
    set_keepout_sync_state(mgr, ks_ok, ks_msg, bool(ks_local_err))
    set_zones_mgr_and_bump(mgr, prev_zm, floor_val=prev_zv)
    if amcl is not None and isinstance(getattr(mgr, "latest_status", None), dict):
        mgr.latest_status["amcl"] = amcl
    _restore_mission(mission, msnap)
    _refresh_mqtt_quiet(mgr)


def _resolve_floor_switch_prev(floor_id: str) -> tuple:
    try:
        if not _floor_exists(floor_id):
            return None, ({"error": f"Floor '{floor_id}' not found"}, 404)
        return get_active_floor_id(), None
    except (RuntimeError, OSError) as exc:
        return None, ({"error": str(exc)}, _floor_err_status(exc))


def _floor_switch_busy_msg(mgr, mission):
    from web.routes_control import _bridge_startup_busy_msg
    if (b := _bridge_startup_busy_msg(mgr)) is not None:
        return f"{b} before switching floors"
    if getattr(mgr, "nav_state", "") == "navigating":
        return "Stop active navigation before switching floors"
    if _dock_or_calib_busy(mgr):
        return "Stop active docking or calibration before switching floors"
    if _floor_switch_busy(mgr, mission):
        return "Stop active cleaning, pause, or mapping before switching floors"
    return None


def _precheck_floor_switch(mgr, mission, floor_id: str) -> tuple:
    if (busy_msg := _floor_switch_busy_msg(mgr, mission)) is not None:
        return None, ({"error": busy_msg}, 409)
    prev_floor, err_resp = _resolve_floor_switch_prev(floor_id)
    return (None, err_resp) if err_resp is not None else (prev_floor, None)


def _activate_floor_locked(mgr, mission, floor_id: str) -> tuple:
    prev_floor, err_resp = _precheck_floor_switch(mgr, mission, floor_id)
    if err_resp is not None:
        return err_resp
    snap = _snapshot_mgr_floor(mgr, mission)
    if not _stop_stack_if_running(mgr):
        return {"error": "Failed to stop running stack or bridge switch before switching floors"}, 409
    try:
        res = activate_floor(floor_id)
        meta = _reload_mgr_for_floor(mgr, floor_paths(res["active_floor"]), mission=mission, floor_id=res["active_floor"])
        _clear_persisted_diag_error(mgr)
    except KeyError:
        _rollback_active_floor(prev_floor)
        _restore_mgr_floor(mgr, snap, mission)
        return {"error": f"Floor '{floor_id}' not found"}, 404
    except Exception as exc:
        _rollback_active_floor(prev_floor)
        _restore_mgr_floor(mgr, snap, mission)
        return {"error": f"Failed to load floor '{floor_id}': {exc}"}, 500
    return {"success": True, "active_floor": res["active_floor"], "meta": meta}, 200


def activate_floor_sync(mgr, mission, floor_id: str) -> tuple:
    """Shared floor activation helper used by REST route and MQTT select."""
    return _with_floor_lock(_activate_floor_locked, mgr, mission, floor_id)


async def _h_activate_floor(mgr, mission, request):
    body, status = await run_bg(activate_floor_sync, mgr, mission, request.match_info["id"])
    return web.json_response(body, status=status)


async def _h_delete_floor(mgr, request):
    res, status = await run_bg(_with_floor_lock, _delete_floor_locked, mgr, request.match_info["id"])
    return web.json_response(res, status=status)


def register_floor_routes(app, mgr, mission) -> None:
    """Register /api/floors CRUD and activation endpoints."""
    app.router.add_get("/api/floors", _h_list_floors)
    app.router.add_post("/api/floors", partial(_h_create_floor, mgr))
    app.router.add_patch("/api/floors/{id}", partial(_h_rename_floor, mgr))
    app.router.add_post("/api/floors/{id}/activate", partial(_h_activate_floor, mgr, mission))
    app.router.add_delete("/api/floors/{id}", partial(_h_delete_floor, mgr))
