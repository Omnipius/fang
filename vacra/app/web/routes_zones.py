# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Zone/keep-out CRUD, coverage preview, kinematic simulation, and clean-start routes."""

from functools import partial
import threading

from aiohttp import web

from coverage_planner import plan_coverage
from kinematic_sim import simulate_plan
from kinematics_calibrator import load_kinematics
from web.mission_runner import mission_is_busy
from web.paths import active_paths
from web.routes_control import run_bg
from web.routes_map_helpers import parse_bool_fields as _parse_bool_fields, parse_bool_opt as _parse_bool_opt

_ZONES_SNAP_LOCK = threading.Lock()


def bump_zones_version(mgr, floor_val=None) -> int:
    with _ZONES_SNAP_LOCK:
        cur = int(getattr(mgr, "zones_version", 0) or 0)
        nxt = (max(cur, int(floor_val or 0)) if floor_val is not None else cur) + 1
        mgr.zones_version = nxt
        return nxt


def set_zones_mgr_and_bump(mgr, new_zm, floor_val=None) -> int:
    with _ZONES_SNAP_LOCK:
        mgr.zones_mgr = new_zm
        cur = int(getattr(mgr, "zones_version", 0) or 0)
        nxt = (max(cur, int(floor_val or 0)) if floor_val is not None else cur) + 1
        mgr.zones_version = nxt
        return nxt


def snapshot_zones_response(mgr) -> dict:
    with _ZONES_SNAP_LOCK:
        zm = mgr.zones_mgr
        zv = int(getattr(mgr, "zones_version", 0) or 0)
        out = dict(zm.get_all())
        out["zones_version"] = zv
        return out


def _publish_discovery(mgr):
    bump_zones_version(mgr)
    bridge = getattr(mgr, "mqtt_bridge", None)
    if not bridge:
        return
    try:
        bridge.publish_discovery()
        bridge.publish_state()
    except Exception as exc:
        import logging
        logging.getLogger("web.routes_zones").warning("MQTT zone refresh failed: %s", exc)


def _select_zones(all_z: list, zone_ids: list) -> list:
    wanted = set(zone_ids)
    return [z for z in all_z if isinstance(z, dict) and isinstance(z.get("id"), str) and z.get("id") in wanted]


def _valid_cleaning_zones(zones_mgr) -> list:
    raw = zones_mgr.get_all().get("cleaning_zones")
    return [z for z in (raw if isinstance(raw, list) else []) if isinstance(z, dict)]


def _active_plan_kwargs() -> dict:
    from robot_profiles import active_plan_kwargs
    return active_plan_kwargs()


def _snapshot_and_compile_keepout(mgr) -> tuple:
    from web.routes_map import _MAPPING_OP_LOCK
    if not _MAPPING_OP_LOCK.acquire(blocking=False):
        raise RuntimeError("Another mapping or floor operation is in progress")
    try:
        ap, meta, zm = active_paths(), mgr.meta, mgr.zones_mgr
        zm.compile_keepout_mask(meta, pgm_path=ap["keepout_pgm"], yaml_path=ap["keepout_yaml"])
        return ap, meta, _valid_cleaning_zones(zm)
    finally:
        _MAPPING_OP_LOCK.release()


def _build_preview_from_snapshot(mgr, zone_ids: list, ap: dict, meta: dict, all_z: list) -> dict:
    sel = _select_zones(all_z, zone_ids) if zone_ids else list(all_z)
    amcl = mgr.last_amcl or [0.0, 0.0, 0.0]
    pk = _active_plan_kwargs()
    from web.plan_worker import run_plan_coverage
    return run_plan_coverage(
        plan_coverage, sel, meta, map_pgm=ap["map_pgm"], keepout_pgm=ap["keepout_pgm"],
        **pk,
        start_xy=(float(amcl[0]), float(amcl[1])),
        display_pgm=ap["map_display_pgm"], all_zones=all_z,
    )


def _compute_preview(mgr, zone_ids: list) -> dict:
    ap, meta, all_z = _snapshot_and_compile_keepout(mgr)
    return _build_preview_from_snapshot(mgr, zone_ids, ap, meta, all_z)


def _compute_simulation(mgr, zone_ids: list) -> dict:
    ap, meta, all_z = _snapshot_and_compile_keepout(mgr)
    plan = _build_preview_from_snapshot(mgr, zone_ids, ap, meta, all_z)
    amcl = mgr.last_amcl or [0.0, 0.0, 0.0]
    sxy = (float(amcl[0]), float(amcl[1]))
    syaw = float(amcl[2]) if len(amcl) >= 3 else 0.0
    from web.plan_worker import run_simulate_plan
    sim = run_simulate_plan(simulate_plan, plan, ap["map_pgm"], meta, keepout_pgm=ap["keepout_pgm"], start_xy=sxy, start_yaw=syaw, kinematics=load_kinematics())
    return {"preview": plan, **sim}


def _parse_remap_clean_opts(data: dict):
    from web.routes_map_helpers import parse_lane_spacing_opt
    return parse_lane_spacing_opt(data)


def _start_clean_in_remap(mgr, mission, zone_ids, data: dict, lane_sp: float) -> dict:
    from web.routes_map import _MAPPING_OP_LOCK
    if not _MAPPING_OP_LOCK.acquire(blocking=False):
        return {"success": False, "message": "Another mapping operation is already in progress", "_status": 409}
    try:
        if getattr(mgr, "stack_mode", "") != "remap":
            return {"success": False, "message": "Quiet remap is no longer active", "_status": 409}
        flags, err = _parse_bool_fields(data, (("vacuum", False), ("brush", False), ("dock_after", False), ("auto_save", False), ("skip_furniture_loops", True)))
        if err is not None:
            return {"success": False, "message": err, "_status": 400}
        return mission.start(zone_ids, flags["vacuum"], flags["brush"], flags["dock_after"], lane_sp, True, flags["auto_save"], flags["skip_furniture_loops"], _lock_held=True)
    finally:
        _MAPPING_OP_LOCK.release()


async def _read_body_bytes(request):
    import inspect
    read_fn = getattr(request, "read", None)
    return await read_fn() if inspect.iscoroutinefunction(read_fn) else None


async def _read_json_obj_strict(request) -> tuple:
    raw = await _read_body_bytes(request)
    if raw is not None and not raw.strip():
        return {}, None
    try:
        body = await request.json()
    except Exception:
        return None, "Invalid JSON payload"
    return (body, None) if isinstance(body, dict) else (None, "JSON object required")


def _zone_exc_status(exc: Exception) -> int:
    if isinstance(exc, KeyError): return 404
    if isinstance(exc, RuntimeError): return 409
    if isinstance(exc, OSError): return 500
    return 400


def _run_with_zones_lock(fn, *args):
    from web.routes_map import _MAPPING_OP_LOCK
    if not _MAPPING_OP_LOCK.acquire(blocking=False):
        return {"success": False, "message": "Another mapping or floor operation is in progress"}, 409
    try:
        return _json_with_status_tuple(fn(*args))
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
        return {"success": False, "message": str(exc)}, _zone_exc_status(exc)
    finally:
        _MAPPING_OP_LOCK.release()


async def _run_zone_mut(fn, *args):
    res, status = await run_bg(_run_with_zones_lock, fn, *args)
    return web.json_response(res, status=status)


def _brush_off_upsert_locked(mgr, body: dict):
    z = mgr.zones_mgr.upsert_brush_off(body, update_only=_parse_bool_opt(body, "update_only", False))
    _publish_discovery(mgr)
    return {"success": True, "zone": z}


def _brush_off_toggle_locked(mgr, zid: str, enabled):
    z = mgr.zones_mgr.toggle_brush_off(zid, enabled)
    _publish_discovery(mgr)
    return {"success": True, "zone": z}


def _json_with_status_tuple(res) -> tuple:
    if isinstance(res, dict):
        return res, int(res.pop("_status", 200))
    return res, 200


def _brush_off_del_locked(mgr, zid: str):
    if not mgr.zones_mgr.delete_brush_off(zid):
        return {"success": False, "message": f"Brush-off zone '{zid}' not found", "_status": 404}
    _publish_discovery(mgr)
    return {"success": True}


async def _h_brush_off_upsert(mgr, request):
    body, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    return await _run_zone_mut(_brush_off_upsert_locked, mgr, body)


async def _h_brush_off_toggle(mgr, request):
    body, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    return await _run_zone_mut(_brush_off_toggle_locked, mgr, request.match_info["id"], body.get("enabled"))


async def _h_brush_off_del(mgr, request):
    return await _run_zone_mut(_brush_off_del_locked, mgr, request.match_info["id"])


def _register_brush_off_routes(app, mgr):
    app.router.add_post("/api/zones/brush_off", partial(_h_brush_off_upsert, mgr))
    app.router.add_post("/api/zones/brush_off/{id}/toggle", partial(_h_brush_off_toggle, mgr))
    app.router.add_delete("/api/zones/brush_off/{id}", partial(_h_brush_off_del, mgr))


def _err_resp(exc: Exception):
    status = 404 if isinstance(exc, KeyError) else 400
    return web.json_response({"success": False, "message": str(exc)}, status=status)


def _sync_keepout_and_publish(mgr) -> dict:
    try:
        return mgr.sync_keepout_mask()
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        from web.routes_map_helpers import set_keepout_sync_state; set_keepout_sync_state(mgr, False, str(exc), True)
        return {"keepout_sync_ok": False, "keepout_sync_msg": str(exc), "nav2_reload_ok": False, "message": str(exc)}
    finally:
        _publish_discovery(mgr)


def _keepout_upsert_locked(mgr, body: dict):
    z = mgr.zones_mgr.upsert_keepout(body, update_only=_parse_bool_opt(body, "update_only", False))
    return {"success": True, "zone": z, **_sync_keepout_and_publish(mgr)}


def _keepout_toggle_locked(mgr, zid: str, enabled):
    z = mgr.zones_mgr.toggle_keepout(zid, enabled)
    return {"success": True, "zone": z, **_sync_keepout_and_publish(mgr)}


def _keepout_del_locked(mgr, zid: str):
    if not mgr.zones_mgr.delete_keepout(zid):
        return {"success": False, "message": f"Keep-out zone '{zid}' not found", "_status": 404}
    return {"success": True, **_sync_keepout_and_publish(mgr)}


def _cleaning_upsert_locked(mgr, body: dict):
    z = mgr.zones_mgr.upsert_cleaning_zone(body)
    _publish_discovery(mgr)
    return {"success": True, "zone": z}


def _cleaning_del_locked(mgr, zid: str):
    if not mgr.zones_mgr.delete_cleaning_zone(zid):
        return {"success": False, "message": f"Cleaning zone '{zid}' not found", "_status": 404}
    _publish_discovery(mgr)
    return {"success": True}


async def _h_keepout_upsert(mgr, request):
    body, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    return await _run_zone_mut(_keepout_upsert_locked, mgr, body)


async def _h_keepout_toggle(mgr, request):
    body, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    return await _run_zone_mut(_keepout_toggle_locked, mgr, request.match_info["id"], body.get("enabled"))


async def _h_keepout_del(mgr, request):
    return await _run_zone_mut(_keepout_del_locked, mgr, request.match_info["id"])


async def _h_cleaning_upsert(mgr, request):
    body, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    return await _run_zone_mut(_cleaning_upsert_locked, mgr, body)


async def _h_cleaning_del(mgr, request):
    return await _run_zone_mut(_cleaning_del_locked, mgr, request.match_info["id"])


async def _h_zones_get(mgr, _request):
    return web.json_response(snapshot_zones_response(mgr))


def _make_keepout_handlers(mgr) -> dict:
    return {
        "zones_get": partial(_h_zones_get, mgr),
        "keepout_upsert": partial(_h_keepout_upsert, mgr),
        "keepout_toggle": partial(_h_keepout_toggle, mgr),
        "keepout_del": partial(_h_keepout_del, mgr),
        "cleaning_upsert": partial(_h_cleaning_upsert, mgr),
        "cleaning_del": partial(_h_cleaning_del, mgr),
    }


def _dividers_add_locked(mgr, points):
    res = mgr.zones_mgr.add_divider(points, mgr.meta, active_paths()["map_pgm"])
    _publish_discovery(mgr)
    return {"success": True, **res}


def _dividers_del_locked(mgr, did: str):
    deleted, zones = mgr.zones_mgr.delete_divider(did, mgr.meta, active_paths()["map_pgm"])
    if not deleted:
        return {"success": False, "message": f"Divider '{did}' not found", "cleaning_zones": zones, "_status": 404}
    _publish_discovery(mgr)
    return {"success": True, "cleaning_zones": zones}


def _room_rename_locked(mgr, rid: str, name: str, color):
    z = mgr.zones_mgr.rename_room(rid, name, color)
    _publish_discovery(mgr)
    return {"success": True, "room": z}


def _reset_rooms_locked(mgr):
    zones = mgr.zones_mgr.clear_dividers(mgr.meta, active_paths()["map_pgm"])
    _publish_discovery(mgr)
    return {"success": True, "message": "Merged into Whole Floor", "cleaning_zones": zones}


async def _h_dividers_add(mgr, request):
    data, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    return await _run_zone_mut(_dividers_add_locked, mgr, data.get("points"))


async def _h_dividers_del(mgr, request):
    return await _run_zone_mut(_dividers_del_locked, mgr, request.match_info["id"])


async def _h_room_rename(mgr, request):
    data, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    return await _run_zone_mut(_room_rename_locked, mgr, request.match_info["id"], data.get("name", ""), data.get("color"))


async def _h_reset_rooms(mgr, _request):
    return await _run_zone_mut(_reset_rooms_locked, mgr)


def _mission_is_active(mission) -> bool:
    return mission_is_busy(mission)


def _is_str_list(raw) -> bool:
    return isinstance(raw, list) and all(isinstance(z, str) and bool(z.strip()) for z in raw)


def _parse_zone_ids(data: dict, default_val=None, reject_empty: bool = False):
    raw = data.get("zone_ids")
    if raw is None:
        return default_val, None
    if not _is_str_list(raw):
        return None, "zone_ids must be a list of room ID strings"
    return (None, "Select at least one room to clean") if (reject_empty and not raw) else (raw, None)


def _preview_token(mgr) -> tuple:
    return int(getattr(mgr, "preview_gen", 0)), int(getattr(mgr, "zones_version", 0))


def _store_preview_if_fresh(mgr, mission, tok: tuple, preview_obj) -> bool:
    fresh = _preview_token(mgr) == tok
    if not _mission_is_active(mission) and fresh:
        mgr.last_preview = preview_obj
    return fresh


def _stamp_preview_meta(res: dict, tok: tuple, fresh: bool) -> dict:
    out = dict(res) if isinstance(res, dict) else {"success": False}
    out["preview_gen"], out["zones_version"], out["stale"] = tok[0], tok[1], (not fresh)
    return out


async def _h_preview(mgr, mission, request):
    data, body_err = await _read_json_obj_strict(request)
    if body_err is not None:
        return web.json_response({"success": False, "message": body_err}, status=400)
    zone_ids, err = _parse_zone_ids(data, default_val=[])
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    tok = _preview_token(mgr)
    try:
        res = await run_bg(_compute_preview, mgr, zone_ids)
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
        return web.json_response({"success": False, "message": str(exc)}, status=_zone_exc_status(exc))
    fresh = _store_preview_if_fresh(mgr, mission, tok, res)
    return web.json_response(_stamp_preview_meta(res, tok, fresh))


async def _h_simulate(mgr, mission, request):
    data, body_err = await _read_json_obj_strict(request)
    if body_err is not None:
        return web.json_response({"success": False, "message": body_err}, status=400)
    zone_ids, err = _parse_zone_ids(data, default_val=[])
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    tok = _preview_token(mgr)
    try:
        res = await run_bg(_compute_simulation, mgr, zone_ids)
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
        return web.json_response({"success": False, "message": str(exc)}, status=_zone_exc_status(exc))
    fresh = _store_preview_if_fresh(mgr, mission, tok, res["preview"])
    return web.json_response(_stamp_preview_meta(res, tok, fresh))


def _json_with_status(res):
    status = int(res.pop("_status", 200)) if isinstance(res, dict) else 200
    return web.json_response(res, status=status)


async def _run_clean_bg(fn, *args):
    try:
        return _json_with_status(await run_bg(fn, *args))
    except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
        return web.json_response({"success": False, "message": str(exc)}, status=_zone_exc_status(exc))


async def _h_clean_remap(mgr, mission, zone_ids, data: dict):
    lane_sp, err = _parse_remap_clean_opts(data)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    return await _run_clean_bg(_start_clean_in_remap, mgr, mission, zone_ids, data, lane_sp)


async def _h_clean_normal(mission, zone_ids, data: dict):
    flags, ferr = _parse_bool_fields(data, (("vacuum", True), ("brush", True), ("dock_after", True)))
    if ferr is not None:
        return web.json_response({"success": False, "message": ferr}, status=400)
    return await _run_clean_bg(mission.start, zone_ids, flags["vacuum"], flags["brush"], flags["dock_after"])


async def _h_clean(mgr, mission, request):
    if getattr(getattr(mgr, "calibrator", None), "active", False) is True:
        return web.json_response({"success": False, "message": "Stop hardware calibration before cleaning"}, status=409)
    data, body_err = await _read_json_obj_strict(request)
    if body_err is not None:
        return web.json_response({"success": False, "message": body_err}, status=400)
    zone_ids, err = _parse_zone_ids(data, default_val=None, reject_empty=True)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    if getattr(mgr, "stack_mode", "") == "remap":
        return await _h_clean_remap(mgr, mission, zone_ids, data)
    return await _h_clean_normal(mission, zone_ids, data)


def _make_zone_handlers(mgr, mission) -> dict:
    return {
        **_make_keepout_handlers(mgr),
        "dividers_add": partial(_h_dividers_add, mgr),
        "dividers_del": partial(_h_dividers_del, mgr),
        "room_rename": partial(_h_room_rename, mgr),
        "reset_rooms": partial(_h_reset_rooms, mgr),
        "preview": partial(_h_preview, mgr, mission),
        "simulate": partial(_h_simulate, mgr, mission),
        "clean": partial(_h_clean, mgr, mission),
    }


def register_zone_routes(app, mgr, mission):
    """Register room/keep-out/divider management, preview, simulation, and clean mission endpoints."""
    hs = _make_zone_handlers(mgr, mission)
    app.router.add_get("/api/zones", hs["zones_get"])
    app.router.add_post("/api/zones/keepout", hs["keepout_upsert"])
    app.router.add_post("/api/zones/keepout/{id}/toggle", hs["keepout_toggle"])
    app.router.add_delete("/api/zones/keepout/{id}", hs["keepout_del"])
    _register_brush_off_routes(app, mgr)
    app.router.add_post("/api/zones/cleaning", hs["cleaning_upsert"])
    app.router.add_delete("/api/zones/cleaning/{id}", hs["cleaning_del"])
    app.router.add_post("/api/zones/dividers", hs["dividers_add"])
    app.router.add_delete("/api/zones/dividers/{id}", hs["dividers_del"])
    app.router.add_post("/api/zones/rooms/{id}/rename", hs["room_rename"])
    app.router.add_post("/api/zones/reset_rooms", hs["reset_rooms"])
    app.router.add_post("/api/preview_coverage", hs["preview"])
    app.router.add_post("/api/simulate_plan", hs["simulate"])
    app.router.add_post("/api/clean_zones", hs["clean"])
