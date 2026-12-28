# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Zone/keep-out CRUD, coverage preview, kinematic simulation, and clean-start routes."""

from functools import partial

from aiohttp import web

from coverage_planner import plan_coverage
from kinematic_sim import simulate_plan
from kinematics_calibrator import load_kinematics
from web.mission_runner import mission_is_busy
from web.paths import active_paths
from web.routes_control import run_bg
from web.routes_map_helpers import parse_bool_fields as _parse_bool_fields, parse_bool_opt as _parse_bool_opt


def _publish_discovery(mgr):
    mgr.zones_version = int(getattr(mgr, "zones_version", 0)) + 1
    if mgr.mqtt_bridge:
        mgr.mqtt_bridge.publish_discovery()
        mgr.mqtt_bridge.publish_state()


def _select_zones(all_z: list, zone_ids: list) -> list:
    wanted = set(zone_ids)
    return [z for z in all_z if isinstance(z, dict) and isinstance(z.get("id"), str) and z.get("id") in wanted]


def _valid_cleaning_zones(zones_mgr) -> list:
    raw = zones_mgr.get_all().get("cleaning_zones")
    return [z for z in (raw if isinstance(raw, list) else []) if isinstance(z, dict)]


def _active_plan_kwargs() -> dict:
    from robot_profiles import active_plan_kwargs
    return active_plan_kwargs()


def _compute_preview(mgr, zone_ids: list) -> dict:
    ap = active_paths()
    mgr.zones_mgr.compile_keepout_mask(mgr.meta, pgm_path=ap["keepout_pgm"], yaml_path=ap["keepout_yaml"])
    all_z = _valid_cleaning_zones(mgr.zones_mgr)
    sel = _select_zones(all_z, zone_ids) if zone_ids else list(all_z)
    amcl = mgr.last_amcl or [0.0, 0.0, 0.0]
    pk = _active_plan_kwargs()
    from web.plan_worker import run_plan_coverage
    return run_plan_coverage(
        plan_coverage, sel, mgr.meta, map_pgm=ap["map_pgm"], keepout_pgm=ap["keepout_pgm"],
        **pk,
        start_xy=(float(amcl[0]), float(amcl[1])),
        display_pgm=ap["map_display_pgm"], all_zones=all_z,
    )


def _compute_simulation(mgr, zone_ids: list) -> dict:
    ap = active_paths()
    plan = _compute_preview(mgr, zone_ids)
    amcl = mgr.last_amcl or [0.0, 0.0, 0.0]
    sxy = (float(amcl[0]), float(amcl[1]))
    syaw = float(amcl[2]) if len(amcl) >= 3 else 0.0
    from web.plan_worker import run_simulate_plan
    sim = run_simulate_plan(simulate_plan, plan, ap["map_pgm"], mgr.meta, keepout_pgm=ap["keepout_pgm"], start_xy=sxy, start_yaw=syaw, kinematics=load_kinematics())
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


async def _h_brush_off_upsert(mgr, request):
    body, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    try:
        z = mgr.zones_mgr.upsert_brush_off(body, update_only=_parse_bool_opt(body, "update_only", False))
        _publish_discovery(mgr)
        return web.json_response({"success": True, "zone": z})
    except (ValueError, TypeError, KeyError) as exc:
        return _err_resp(exc)


async def _h_brush_off_toggle(mgr, request):
    body, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    try:
        z = mgr.zones_mgr.toggle_brush_off(request.match_info["id"], body.get("enabled"))
        _publish_discovery(mgr)
        return web.json_response({"success": True, "zone": z})
    except (ValueError, TypeError, KeyError) as exc:
        return _err_resp(exc)


async def _h_brush_off_del(mgr, request):
    deleted = mgr.zones_mgr.delete_brush_off(request.match_info["id"])
    _publish_discovery(mgr)
    return web.json_response({"success": deleted})


def _register_brush_off_routes(app, mgr):
    app.router.add_post("/api/zones/brush_off", partial(_h_brush_off_upsert, mgr))
    app.router.add_post("/api/zones/brush_off/{id}/toggle", partial(_h_brush_off_toggle, mgr))
    app.router.add_delete("/api/zones/brush_off/{id}", partial(_h_brush_off_del, mgr))


def _err_resp(exc: Exception):
    status = 404 if isinstance(exc, KeyError) else 400
    return web.json_response({"success": False, "message": str(exc)}, status=status)


async def _h_keepout_upsert(mgr, request):
    body, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    try:
        z = mgr.zones_mgr.upsert_keepout(body, update_only=_parse_bool_opt(body, "update_only", False))
    except (ValueError, TypeError, KeyError) as exc:
        return _err_resp(exc)
    sync_res = await run_bg(mgr.sync_keepout_mask)
    _publish_discovery(mgr)
    return web.json_response({"success": True, "zone": z, **sync_res})


async def _h_keepout_toggle(mgr, request):
    body, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    try:
        z = mgr.zones_mgr.toggle_keepout(request.match_info["id"], body.get("enabled"))
    except (ValueError, TypeError, KeyError) as exc:
        return _err_resp(exc)
    sync_res = await run_bg(mgr.sync_keepout_mask)
    _publish_discovery(mgr)
    return web.json_response({"success": True, "zone": z, **sync_res})


async def _h_keepout_del(mgr, request):
    deleted = mgr.zones_mgr.delete_keepout(request.match_info["id"])
    sync_res = await run_bg(mgr.sync_keepout_mask)
    _publish_discovery(mgr)
    return web.json_response({"success": deleted, **sync_res})


async def _h_cleaning_upsert(mgr, request):
    body, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    try:
        z = mgr.zones_mgr.upsert_cleaning_zone(body)
    except (ValueError, TypeError, KeyError) as exc:
        return _err_resp(exc)
    _publish_discovery(mgr)
    return web.json_response({"success": True, "zone": z})


async def _h_cleaning_del(mgr, request):
    deleted = mgr.zones_mgr.delete_cleaning_zone(request.match_info["id"])
    _publish_discovery(mgr)
    return web.json_response({"success": deleted})


async def _h_zones_get(mgr, _request):
    out = dict(mgr.zones_mgr.get_all())
    out["zones_version"] = int(getattr(mgr, "zones_version", 0))
    return web.json_response(out)


def _make_keepout_handlers(mgr) -> dict:
    return {
        "zones_get": partial(_h_zones_get, mgr),
        "keepout_upsert": partial(_h_keepout_upsert, mgr),
        "keepout_toggle": partial(_h_keepout_toggle, mgr),
        "keepout_del": partial(_h_keepout_del, mgr),
        "cleaning_upsert": partial(_h_cleaning_upsert, mgr),
        "cleaning_del": partial(_h_cleaning_del, mgr),
    }


async def _h_dividers_add(mgr, request):
    data, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    try:
        res = await run_bg(mgr.zones_mgr.add_divider, data.get("points"), mgr.meta, active_paths()["map_pgm"])
    except (ValueError, TypeError, KeyError) as exc:
        return _err_resp(exc)
    _publish_discovery(mgr)
    return web.json_response({"success": True, **res})


async def _h_dividers_del(mgr, request):
    deleted, zones = await run_bg(mgr.zones_mgr.delete_divider, request.match_info["id"], mgr.meta, active_paths()["map_pgm"])
    _publish_discovery(mgr)
    return web.json_response({"success": deleted, "cleaning_zones": zones})


async def _h_room_rename(mgr, request):
    data, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    try:
        z = mgr.zones_mgr.rename_room(request.match_info["id"], data.get("name", ""), data.get("color"))
    except (ValueError, TypeError, KeyError) as exc:
        return _err_resp(exc)
    _publish_discovery(mgr)
    return web.json_response({"success": True, "room": z})


async def _h_reset_rooms(mgr, _request):
    zones = await run_bg(mgr.zones_mgr.clear_dividers, mgr.meta, active_paths()["map_pgm"])
    _publish_discovery(mgr)
    return web.json_response({"success": True, "message": "Merged into Whole Floor", "cleaning_zones": zones})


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
    except (ValueError, TypeError, KeyError) as exc:
        return _err_resp(exc)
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
    except (ValueError, TypeError, KeyError) as exc:
        return _err_resp(exc)
    fresh = _store_preview_if_fresh(mgr, mission, tok, res["preview"])
    return web.json_response(_stamp_preview_meta(res, tok, fresh))


def _json_with_status(res):
    status = int(res.pop("_status", 200)) if isinstance(res, dict) else 200
    return web.json_response(res, status=status)


async def _h_clean_remap(mgr, mission, zone_ids, data: dict):
    lane_sp, err = _parse_remap_clean_opts(data)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    return _json_with_status(await run_bg(_start_clean_in_remap, mgr, mission, zone_ids, data, lane_sp))


async def _h_clean_normal(mission, zone_ids, data: dict):
    flags, ferr = _parse_bool_fields(data, (("vacuum", True), ("brush", True), ("dock_after", True)))
    if ferr is not None:
        return web.json_response({"success": False, "message": ferr}, status=400)
    return _json_with_status(await run_bg(mission.start, zone_ids, flags["vacuum"], flags["brush"], flags["dock_after"]))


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
