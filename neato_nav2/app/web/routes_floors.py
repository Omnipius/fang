# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""REST endpoints for multi-floor listing, creation, activation, and deletion."""

from functools import partial

from aiohttp import web

from map_yaml import parse_map_yaml
from web.paths import activate_floor, create_floor, delete_floor, floor_paths, list_floors
from zones_manager import ZonesManager


async def _read_json(request) -> dict:
    try:
        data = await request.json()
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _reload_mgr_for_floor(mgr, fp: dict) -> dict:
    from PIL import Image
    import os
    meta = {"resolution": 0.05, "origin": [-4.0, -4.0, 0.0], "width": 160, "height": 160}
    if os.path.isfile(fp["map_yaml"]):
        meta.update(parse_map_yaml(fp["map_yaml"]))
    if os.path.isfile(fp["map_pgm"]):
        with Image.open(fp["map_pgm"]) as im:
            meta["width"], meta["height"] = im.size
    mgr.meta = meta
    mgr.zones_mgr = ZonesManager(fp["zones_json"])
    mgr.zones_mgr.compile_keepout_mask(mgr.meta, pgm_path=fp["keepout_pgm"], yaml_path=fp["keepout_yaml"])
    _refresh_mqtt(mgr)
    return meta


def _refresh_mqtt(mgr) -> None:
    if getattr(mgr, "mqtt_bridge", None):
        mgr.mqtt_bridge.zones_mgr = mgr.zones_mgr
        mgr.mqtt_bridge.publish_discovery()
        mgr.mqtt_bridge.publish_state()


def _mission_busy(mission) -> bool:
    return (mission.get_status() or {}).get("state") in ("running", "recharging", "stopping")


def _stop_stack_if_running(mgr) -> None:
    if hasattr(mgr, "is_running") and mgr.is_running():
        mgr.stop_stack()


async def _h_list_floors(_request):
    return web.json_response(list_floors())


async def _h_create_floor(request):
    body = await _read_json(request)
    try:
        entry = create_floor(body.get("name", ""), body.get("id", ""))
    except ValueError as exc:
        msg = str(exc)
        status = 409 if "exists" in msg.lower() else 400
        return web.json_response({"error": msg}, status=status)
    return web.json_response({"success": True, "floor": entry}, status=201)


async def _h_activate_floor(mgr, mission, request):
    if _mission_busy(mission):
        return web.json_response({"error": "Stop active cleaning mission before switching floors"}, status=409)
    fid = request.match_info["id"]
    try:
        res = activate_floor(fid)
    except KeyError as exc:
        return web.json_response({"error": str(exc)}, status=404)
    _stop_stack_if_running(mgr)
    meta = _reload_mgr_for_floor(mgr, floor_paths(res["active_floor"]))
    return web.json_response({"success": True, "active_floor": res["active_floor"], "meta": meta})


async def _h_delete_floor(request):
    fid = request.match_info["id"]
    try:
        res = delete_floor(fid)
    except KeyError as exc:
        return web.json_response({"error": str(exc)}, status=404)
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=409)
    return web.json_response({"success": True, **res})


def register_floor_routes(app, mgr, mission) -> None:
    """Register /api/floors CRUD and activation endpoints."""
    app.router.add_get("/api/floors", _h_list_floors)
    app.router.add_post("/api/floors", _h_create_floor)
    app.router.add_post("/api/floors/{id}/activate", partial(_h_activate_floor, mgr, mission))
    app.router.add_delete("/api/floors/{id}", _h_delete_floor)
