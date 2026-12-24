# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Zone/keep-out CRUD, coverage preview, kinematic simulation, and clean-start routes."""

from aiohttp import web

from coverage_planner import plan_coverage
from kinematic_sim import simulate_plan
from kinematics_calibrator import load_kinematics
from web.config import KEEPOUT_PGM, KEEPOUT_YAML, MAP_DISPLAY_PGM, MAP_PGM
from web.routes_control import run_bg


def _publish_discovery(mgr):
    if mgr.mqtt_bridge:
        mgr.mqtt_bridge.publish_discovery()


def _compute_preview(mgr, zone_ids: list) -> dict:
    mgr.zones_mgr.compile_keepout_mask(mgr.meta, pgm_path=KEEPOUT_PGM, yaml_path=KEEPOUT_YAML)
    all_z = mgr.zones_mgr.get_all()["cleaning_zones"]
    sel = [z for z in all_z if z["id"] in set(zone_ids)] if zone_ids else list(all_z)
    amcl = mgr.last_amcl or [0.0, 0.0, 0.0]
    return plan_coverage(sel, mgr.meta, MAP_PGM, KEEPOUT_PGM, start_xy=(float(amcl[0]), float(amcl[1])), display_pgm=MAP_DISPLAY_PGM, all_zones=all_z)


def _compute_simulation(mgr, zone_ids: list) -> dict:
    plan = _compute_preview(mgr, zone_ids)
    amcl = mgr.last_amcl or [0.0, 0.0, 0.0]
    sxy = (float(amcl[0]), float(amcl[1]))
    syaw = float(amcl[2]) if len(amcl) >= 3 else 0.0
    sim = simulate_plan(plan, MAP_PGM, mgr.meta, keepout_pgm=KEEPOUT_PGM, start_xy=sxy, start_yaw=syaw, kinematics=load_kinematics())
    return {"preview": plan, **sim}


def _parse_remap_clean_opts(data: dict):
    import math
    try:
        lane_sp = float(data.get("lane_spacing_m", 0.50))
    except (TypeError, ValueError):
        return None, "lane_spacing_m must be a finite number"
    if not math.isfinite(lane_sp) or not (0.15 <= lane_sp <= 1.50):
        return None, "lane_spacing_m must be between 0.15 and 1.50"
    return lane_sp, None


def _start_clean_in_remap(mission, zone_ids, data: dict, lane_sp: float) -> dict:
    from web.routes_map import _MAPPING_OP_LOCK
    if not _MAPPING_OP_LOCK.acquire(blocking=False):
        return {"success": False, "message": "Another mapping operation is already in progress"}
    try:
        return mission.start(
            zone_ids,
            bool(data.get("vacuum", False)), bool(data.get("brush", False)),
            bool(data.get("dock_after", False)), lane_sp,
            True, bool(data.get("auto_save", False)), bool(data.get("skip_furniture_loops", True)),
        )
    finally:
        _MAPPING_OP_LOCK.release()


def _register_brush_off_routes(app, mgr):
    async def h_brush_off_upsert(request):
        try:
            body = await request.json()
            z = mgr.zones_mgr.upsert_brush_off(body if isinstance(body, dict) else {})
            return web.json_response({"success": True, "zone": z})
        except (ValueError, TypeError) as exc:
            return web.json_response({"success": False, "message": str(exc)}, status=400)

    async def h_brush_off_toggle(request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        try:
            z = mgr.zones_mgr.toggle_brush_off(request.match_info["id"], body.get("enabled") if isinstance(body, dict) else None)
            return web.json_response({"success": True, "zone": z})
        except KeyError as exc:
            return web.json_response({"success": False, "message": str(exc)}, status=404)

    async def h_brush_off_del(request):
        return web.json_response({"success": mgr.zones_mgr.delete_brush_off(request.match_info["id"])})

    app.router.add_post("/api/zones/brush_off", h_brush_off_upsert)
    app.router.add_post("/api/zones/brush_off/{id}/toggle", h_brush_off_toggle)
    app.router.add_delete("/api/zones/brush_off/{id}", h_brush_off_del)


def _make_keepout_handlers(mgr) -> dict:
    async def h_keepout_upsert(request):
        z = mgr.zones_mgr.upsert_keepout(await request.json())
        sync_res = await run_bg(mgr.sync_keepout_mask)
        _publish_discovery(mgr)
        return web.json_response({"success": True, "zone": z, **sync_res})

    async def h_keepout_toggle(request):
        try: body = await request.json()
        except Exception: body = {}
        z = mgr.zones_mgr.toggle_keepout(request.match_info["id"], body.get("enabled") if isinstance(body, dict) else None)
        sync_res = await run_bg(mgr.sync_keepout_mask)
        _publish_discovery(mgr)
        return web.json_response({"success": True, "zone": z, **sync_res})

    async def h_keepout_del(request):
        deleted = mgr.zones_mgr.delete_keepout(request.match_info["id"])
        sync_res = await run_bg(mgr.sync_keepout_mask)
        _publish_discovery(mgr)
        return web.json_response({"success": deleted, **sync_res})

    async def h_cleaning_upsert(request):
        z = mgr.zones_mgr.upsert_cleaning_zone(await request.json())
        _publish_discovery(mgr)
        return web.json_response({"success": True, "zone": z})

    async def h_cleaning_del(request):
        deleted = mgr.zones_mgr.delete_cleaning_zone(request.match_info["id"])
        _publish_discovery(mgr)
        return web.json_response({"success": deleted})

    async def h_zones_get(_):
        return web.json_response(mgr.zones_mgr.get_all())

    return {
        "zones_get": h_zones_get, "keepout_upsert": h_keepout_upsert, "keepout_toggle": h_keepout_toggle,
        "keepout_del": h_keepout_del, "cleaning_upsert": h_cleaning_upsert, "cleaning_del": h_cleaning_del,
    }


def _make_zone_handlers(mgr, mission) -> dict:
    async def h_dividers_add(request):
        data = await request.json()
        res = await run_bg(mgr.zones_mgr.add_divider, data.get("points"), mgr.meta, MAP_PGM)
        _publish_discovery(mgr)
        return web.json_response({"success": True, **res})

    async def h_dividers_del(request):
        deleted, zones = await run_bg(mgr.zones_mgr.delete_divider, request.match_info["id"], mgr.meta, MAP_PGM)
        _publish_discovery(mgr)
        return web.json_response({"success": deleted, "cleaning_zones": zones})

    async def h_room_rename(request):
        data = await request.json()
        z = mgr.zones_mgr.rename_room(request.match_info["id"], data.get("name", ""), data.get("color"))
        _publish_discovery(mgr)
        return web.json_response({"success": True, "room": z})

    async def h_reset_rooms(_):
        zones = await run_bg(mgr.zones_mgr.clear_dividers, mgr.meta, MAP_PGM)
        _publish_discovery(mgr)
        return web.json_response({"success": True, "message": "Merged into Whole Floor", "cleaning_zones": zones})

    async def h_preview(request):
        data = await request.json()
        res = await run_bg(_compute_preview, mgr, data.get("zone_ids") or [])
        mgr.last_preview = res
        return web.json_response(res)

    async def h_simulate(request):
        data = await request.json()
        res = await run_bg(_compute_simulation, mgr, data.get("zone_ids") or [])
        mgr.last_preview = res["preview"]
        return web.json_response(res)

    async def h_clean(request):
        data = await request.json()
        zone_ids = data.get("zone_ids")
        if isinstance(zone_ids, list) and len(zone_ids) == 0:
            return web.json_response({"success": False, "message": "Select at least one room to clean"})
        if getattr(mgr, "stack_mode", "") == "remap":
            lane_sp, err = _parse_remap_clean_opts(data)
            if err is not None:
                return web.json_response({"success": False, "message": err}, status=400)
            return web.json_response(await run_bg(_start_clean_in_remap, mission, zone_ids, data, lane_sp))
        return web.json_response(await run_bg(mission.start, zone_ids, bool(data.get("vacuum", True)), bool(data.get("brush", True)), bool(data.get("dock_after", True))))

    return {
        **_make_keepout_handlers(mgr),
        "dividers_add": h_dividers_add, "dividers_del": h_dividers_del, "room_rename": h_room_rename,
        "reset_rooms": h_reset_rooms, "preview": h_preview, "simulate": h_simulate, "clean": h_clean,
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
