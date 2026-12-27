# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""REST endpoints for multi-floor listing, creation, activation, and deletion."""

from functools import partial

from aiohttp import web

from map_yaml import is_placeholder_map, normalize_ros_map, parse_map_yaml
from web.nav2_manager_helpers import load_persisted_pose
from web.paths import active_paths, activate_floor, create_floor, delete_floor, floor_paths, list_floors, rename_floor
from zones_manager import ZonesManager


async def _read_json(request) -> dict:
    try:
        data = await request.json()
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _reset_floor_overlays(mgr, mission=None, pose_path: str = None) -> None:
    mgr.last_preview = {"waypoints": [], "segments": [], "stats": {}}
    pose, known = load_persisted_pose(pose_path) if pose_path else ([0.0, 0.0, 0.0], False)
    mgr.last_amcl, mgr.has_known_pose = pose, known
    if isinstance(getattr(mgr, "latest_status", None), dict):
        mgr.latest_status["amcl"] = list(pose)
    mgr.zones_version = int(getattr(mgr, "zones_version", 0)) + 1
    if mission is not None:
        mission.active_tracker = None
        mission.completed_zones = set()


def _load_floor_meta(fp: dict) -> dict:
    from PIL import Image
    import os
    from map_layers import ensure_map_layers
    normalize_ros_map(fp["map_pgm"], fp["map_yaml"])
    ensure_map_layers(fp["maps_dir"])
    meta = {"resolution": 0.05, "origin": [-4.0, -4.0, 0.0], "width": 160, "height": 160}
    if os.path.isfile(fp["map_yaml"]):
        meta.update(parse_map_yaml(fp["map_yaml"]))
    if os.path.isfile(fp["map_pgm"]):
        with Image.open(fp["map_pgm"]) as im:
            meta["width"], meta["height"] = im.size
    meta["has_real_map"] = not is_placeholder_map(fp["map_pgm"], fp["map_yaml"])
    return meta


def _reload_mgr_for_floor(mgr, fp: dict, mission=None) -> dict:
    meta = _load_floor_meta(fp)
    mgr.meta = meta
    mgr.zones_mgr = ZonesManager(fp["zones_json"])
    mgr.zones_mgr.compile_keepout_mask(mgr.meta, pgm_path=fp["keepout_pgm"], yaml_path=fp["keepout_yaml"])
    _reset_floor_overlays(mgr, mission=mission, pose_path=fp["last_pose_json"])
    _refresh_mqtt(mgr)
    return meta


def _refresh_mqtt(mgr) -> None:
    if getattr(mgr, "mqtt_bridge", None):
        mgr.mqtt_bridge.zones_mgr = mgr.zones_mgr
        mgr.mqtt_bridge.publish_discovery()
        mgr.mqtt_bridge.publish_state()


def _floor_switch_busy(mgr, mission) -> bool:
    ms_st = (mission.get_status() or {}).get("state")
    return (
        ms_st in ("running", "recharging", "stopping", "paused")
        or bool(getattr(mgr, "docking_active", False))
        or getattr(mgr, "stack_mode", "") in ("mapping", "remap")
    )


def _stop_stack_if_running(mgr) -> None:
    if hasattr(mgr, "is_running") and mgr.is_running():
        mgr.stop_stack()


async def _h_list_floors(_request):
    return web.json_response(list_floors())


async def _h_create_floor(mgr, request):
    body = await _read_json(request)
    try:
        entry = create_floor(body.get("name", ""), body.get("id", ""))
    except ValueError as exc:
        msg = str(exc)
        status = 409 if "exists" in msg.lower() else 400
        return web.json_response({"error": msg}, status=status)
    _refresh_mqtt(mgr)
    return web.json_response({"success": True, "floor": entry}, status=201)


async def _h_rename_floor(mgr, request):
    body = await _read_json(request)
    try:
        entry = rename_floor(request.match_info["id"], body.get("name", ""))
    except KeyError as exc:
        return web.json_response({"error": str(exc)}, status=404)
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=400)
    _refresh_mqtt(mgr)
    return web.json_response({"success": True, "floor": entry})


def activate_floor_sync(mgr, mission, floor_id: str) -> tuple:
    """Shared floor activation helper used by REST route and MQTT select."""
    if _floor_switch_busy(mgr, mission):
        return {"error": "Stop active cleaning, pause, or mapping before switching floors"}, 409
    try:
        res = activate_floor(floor_id)
    except KeyError as exc:
        return {"error": str(exc)}, 404
    _stop_stack_if_running(mgr)
    meta = _reload_mgr_for_floor(mgr, floor_paths(res["active_floor"]), mission=mission)
    return {"success": True, "active_floor": res["active_floor"], "meta": meta}, 200


async def _h_activate_floor(mgr, mission, request):
    body, status = activate_floor_sync(mgr, mission, request.match_info["id"])
    return web.json_response(body, status=status)


async def _h_delete_floor(mgr, request):
    fid = request.match_info["id"]
    try:
        res = delete_floor(fid)
    except KeyError as exc:
        return web.json_response({"error": str(exc)}, status=404)
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=409)
    _refresh_mqtt(mgr)
    return web.json_response({"success": True, **res})


def register_floor_routes(app, mgr, mission) -> None:
    """Register /api/floors CRUD and activation endpoints."""
    app.router.add_get("/api/floors", _h_list_floors)
    app.router.add_post("/api/floors", partial(_h_create_floor, mgr))
    app.router.add_patch("/api/floors/{id}", partial(_h_rename_floor, mgr))
    app.router.add_post("/api/floors/{id}/activate", partial(_h_activate_floor, mgr, mission))
    app.router.add_delete("/api/floors/{id}", partial(_h_delete_floor, mgr))
