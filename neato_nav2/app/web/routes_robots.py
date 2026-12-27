# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""REST routes for multi-robot profiles, per-robot tuning, and manual/preset calibration."""

from functools import partial
from aiohttp import web

from robot_profiles import (
    activate_robot, apply_manual_kinematics, apply_preset_kinematics,
    create_robot, delete_robot, list_robots, reset_robot_tuning,
    update_robot, update_robot_tuning,
)
from web.routes_control import run_bg
from web.routes_floors import _floor_switch_busy
from web.routes_zones import _read_json_obj_strict


def _err_resp(exc: Exception):
    if isinstance(exc, KeyError):
        return web.json_response({"success": False, "message": str(exc)}, status=404)
    if isinstance(exc, RuntimeError):
        return web.json_response({"success": False, "message": str(exc)}, status=409)
    return web.json_response({"success": False, "message": str(exc)}, status=400)


def _sync_calibrator_target(calibrator, robot: dict) -> None:
    if calibrator is None or not isinstance(robot, dict):
        return
    calibrator.robot_host = robot.get("host", calibrator.robot_host)
    calibrator.robot_port = int(robot.get("port", calibrator.robot_port))
    calibrator.bridge_switch_entity = str(robot.get("bridge_switch_entity") or "").strip()


def _sync_active_mgr_fields(mgr, calibrator, robot: dict) -> None:
    _sync_calibrator_target(calibrator, robot)
    preset = (robot.get("tuning") or {}).get("suction_preset")
    if preset in ("eco", "normal", "turbo"):
        mgr.suction_preset = preset


async def _h_robots_list(_mgr, _request):
    return web.json_response(await run_bg(list_robots))


async def _h_robots_create(_mgr, request):
    body, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    try:
        robot = await run_bg(create_robot, body)
        return web.json_response({"success": True, "robot": robot, **(await run_bg(list_robots))})
    except (ValueError, TypeError, KeyError, RuntimeError) as exc:
        return _err_resp(exc)


async def _h_robots_update(mgr, calibrator, request):
    body, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    rid = request.match_info["id"]
    try:
        robot = await run_bg(update_robot, rid, body)
        listing = await run_bg(list_robots)
        if listing.get("active_robot") == rid:
            _sync_active_mgr_fields(mgr, calibrator, robot)
        return web.json_response({"success": True, "robot": robot, **listing})
    except (ValueError, TypeError, KeyError, RuntimeError) as exc:
        return _err_resp(exc)


async def _h_robots_delete(mgr, mission, request):
    if _floor_switch_busy(mgr, mission):
        return web.json_response({"success": False, "message": "Stop active job before deleting robots"}, status=409)
    try:
        res = await run_bg(delete_robot, request.match_info["id"])
        return web.json_response({"success": True, **res, **(await run_bg(list_robots))})
    except (ValueError, TypeError, KeyError, RuntimeError) as exc:
        return _err_resp(exc)


def _floor_exists(floor_id: str) -> bool:
    from web.paths import list_floors
    return any(isinstance(fl, dict) and fl.get("id") == floor_id for fl in (list_floors().get("floors") or []))


def _maybe_switch_robot_floor(mgr, mission, robot: dict) -> None:
    from web.paths import get_active_floor_id
    from web.routes_floors import _activate_floor_locked
    want = str(robot.get("default_floor") or "").strip()
    if want and want != get_active_floor_id() and _floor_exists(want):
        _activate_floor_locked(mgr, mission, want)


async def _h_robots_activate(mgr, mission, calibrator, request):
    if _floor_switch_busy(mgr, mission):
        return web.json_response({"success": False, "message": "Stop active mission, mapping, docking, or calibration before switching robots"}, status=409)
    body, _ = await _read_json_obj_strict(request)
    switch_floor = (body or {}).get("switch_floor", True) is not False
    try:
        robot = await run_bg(activate_robot, request.match_info["id"])
        _sync_active_mgr_fields(mgr, calibrator, robot)
        if switch_floor:
            await run_bg(_maybe_switch_robot_floor, mgr, mission, robot)
        return web.json_response({"success": True, "robot": robot, **(await run_bg(list_robots))})
    except (ValueError, TypeError, KeyError, RuntimeError) as exc:
        return _err_resp(exc)


async def _h_tuning_get(_mgr, request):
    rid = request.match_info["id"]
    listing = await run_bg(list_robots)
    robot = next((r for r in listing["robots"] if r.get("id") == rid), None)
    if robot is None:
        return web.json_response({"success": False, "message": f"Robot '{rid}' not found"}, status=404)
    return web.json_response({"success": True, "robot_id": rid, "model": robot.get("model"), "tuning": robot.get("tuning"), "tuning_schema": listing["tuning_schema"]})


async def _h_tuning_update(mgr, request):
    body, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    rid = request.match_info["id"]
    try:
        tuning = await run_bg(update_robot_tuning, rid, body)
        listing = await run_bg(list_robots)
        if listing.get("active_robot") == rid and tuning.get("suction_preset") in ("eco", "normal", "turbo"):
            mgr.suction_preset = tuning["suction_preset"]
        return web.json_response({"success": True, "robot_id": rid, "tuning": tuning})
    except (ValueError, TypeError, KeyError, RuntimeError) as exc:
        return _err_resp(exc)


def _sync_active_suction(mgr, rid: str, listing: dict, tuning: dict) -> None:
    if listing.get("active_robot") == rid and tuning.get("suction_preset") in ("eco", "normal", "turbo"):
        mgr.suction_preset = tuning["suction_preset"]


async def _h_tuning_reset(mgr, request):
    body, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    rid, key = request.match_info["id"], (body.get("key") or None)
    try:
        tuning = await run_bg(reset_robot_tuning, rid, key)
        _sync_active_suction(mgr, rid, await run_bg(list_robots), tuning)
        return web.json_response({"success": True, "robot_id": rid, "tuning": tuning})
    except (ValueError, TypeError, KeyError, RuntimeError) as exc:
        return _err_resp(exc)


async def _h_calib_manual(calibrator, request):
    if getattr(calibrator, "active", False) is True:
        return web.json_response({"success": False, "message": "Stop active calibration step before saving manual values"}, status=409)
    body, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    try:
        saved = await run_bg(apply_manual_kinematics, body)
        return web.json_response({"success": True, "saved": saved, "status": await run_bg(calibrator.get_status)})
    except (ValueError, TypeError, KeyError, RuntimeError) as exc:
        return _err_resp(exc)


async def _h_calib_preset(calibrator, request):
    if getattr(calibrator, "active", False) is True:
        return web.json_response({"success": False, "message": "Stop active calibration step before loading a model preset"}, status=409)
    body, err = await _read_json_obj_strict(request)
    if err is not None:
        return web.json_response({"success": False, "message": err}, status=400)
    try:
        model, saved = await run_bg(apply_preset_kinematics, body.get("model", ""))
        return web.json_response({"success": True, "model": model, "saved": saved, "status": await run_bg(calibrator.get_status)})
    except (ValueError, TypeError, KeyError, RuntimeError) as exc:
        return _err_resp(exc)


def register_robot_routes(app, mgr, mission, calibrator):
    """Register multi-robot profiles, tuning, and manual/preset calibration endpoints."""
    app.router.add_get("/api/robots", partial(_h_robots_list, mgr))
    app.router.add_post("/api/robots", partial(_h_robots_create, mgr))
    app.router.add_patch("/api/robots/{id}", partial(_h_robots_update, mgr, calibrator))
    app.router.add_delete("/api/robots/{id}", partial(_h_robots_delete, mgr, mission))
    app.router.add_post("/api/robots/{id}/activate", partial(_h_robots_activate, mgr, mission, calibrator))
    app.router.add_get("/api/robots/{id}/tuning", partial(_h_tuning_get, mgr))
    app.router.add_patch("/api/robots/{id}/tuning", partial(_h_tuning_update, mgr))
    app.router.add_post("/api/robots/{id}/tuning/reset", partial(_h_tuning_reset, mgr))
    app.router.add_post("/api/calibration/manual", partial(_h_calib_manual, calibrator))
    app.router.add_post("/api/calibration/preset", partial(_h_calib_preset, calibrator))
