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


def register_zone_routes(app, mgr, mission):
    """Register room/keep-out/divider management, preview, simulation, and clean mission endpoints."""

    async def h_keepout_upsert(request):
        z = mgr.zones_mgr.upsert_keepout(await request.json())
        sync_res = await run_bg(mgr.sync_keepout_mask)
        _publish_discovery(mgr)
        return web.json_response({"success": True, "zone": z, **sync_res})

    async def h_keepout_toggle(request):
        try:
            body = await request.json()
        except Exception:
            body = {}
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
        return web.json_response(await run_bg(mission.start, zone_ids, bool(data.get("vacuum", True)), bool(data.get("brush", True)), bool(data.get("dock_after", True))))

    async def h_zones_get(_):
        return web.json_response(mgr.zones_mgr.get_all())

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
