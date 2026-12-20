# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Control, telemetry, diagnostics, calibration, and MQTT callback wiring for the Web UI."""

import asyncio
import html
import os
import threading
import time

from aiohttp import web

from web.config import ADDON_VERSION, ROBOT_NAME

STATIC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "static"))


async def run_bg(fn, *args):
    return await asyncio.get_running_loop().run_in_executor(None, fn, *args)


def _is_returning_state(mgr, ms: dict) -> bool:
    return bool(mgr.docking_active) or (ms["state"] == "running" and "returning to dock" in (ms.get("message") or "").lower())


def _derive_top_state(mgr, live: dict, ms: dict) -> str:
    s, ms_st = live["status"], ms["state"]
    if mgr.error_state or ms_st in ("fault", "error") or s.get("wheel_drops"):
        return "error"
    if _is_returning_state(mgr, ms):
        return "returning"
    if ms_st == "running":
        return "cleaning"
    if ms_st == "recharging" or s.get("ext_pwr") == 1:
        return "docked"
    return "navigating" if live["nav_state"] == "navigating" else "idle"


def build_mqtt_state(mgr, mission) -> dict:
    live = mgr.get_live_state()
    s, ms, err = live["status"], mission.get_status(), (mgr.error_state or {})
    return {
        "state": _derive_top_state(mgr, live, ms), "version": ADDON_VERSION,
        "engaged": s.get("engaged", False), "fuel_pct": s.get("fuel_pct", 0),
        "raw_fuel_pct": s.get("raw_fuel_pct", 0), "ext_pwr": s.get("ext_pwr", 0),
        "amcl": s.get("amcl", [0, 0, 0]), "mission_state": ms["state"],
        "active_zones": ms["active_zones"], "wp_index": ms["wp_index"],
        "wp_total": ms["wp_total"], "mission_message": ms["message"],
        "keepout_synced": mgr.keepout_sync_ok, "error_code": err.get("code"),
        "error_message": err.get("message"), "error_time": err.get("time"),
        "error_pose": err.get("pose"), "error_clearances": err.get("clearances"),
        "last_motion": mgr.last_motion_summary,
    }


def make_mqtt_handlers(mgr, mission):
    dock_lock, dock_thread = threading.Lock(), [None]

    def on_toggle_keepout(kid, val):
        mgr.zones_mgr.toggle_keepout(kid, val)
        mgr.sync_keepout_mask()
        if mgr.mqtt_bridge:
            mgr.mqtt_bridge.publish_discovery()
            mgr.mqtt_bridge.publish_state()

    def on_stop():
        mission.cancel()
        if mgr.is_running():
            mgr.call_driver("POST", "/internal/stop", timeout=5.0)
        if mgr.mqtt_bridge:
            mgr.mqtt_bridge.publish_state()

    def _do_dock():
        try:
            if not mgr.is_running() or not mgr.get_live_state(force=True)["status"].get("engaged"):
                if not mgr.engage().get("success"):
                    return
            mgr.dock_with_reconnect(context="mqtt dock")
            mgr.disengage()
        finally:
            if mgr.mqtt_bridge:
                mgr.mqtt_bridge.publish_state()

    def on_dock():
        mission.cancel()
        with dock_lock:
            if dock_thread[0] is not None and dock_thread[0].is_alive():
                return
            t = threading.Thread(target=_do_dock, daemon=True)
            dock_thread[0] = t
            t.start()

    return on_toggle_keepout, on_stop, on_dock


def start_idle_watchdog(mgr, mission):
    def _loop():
        while True:
            time.sleep(15.0)
            try:
                if mgr.is_running():
                    live = mgr.get_live_state(force=True)
                    ms = mission.get_status()
                    idle_s = time.monotonic() - mgr.last_activity_ts
                    if mgr.stack_mode == "nav" and not live["status"].get("engaged") and ms["state"] != "running" and idle_s > 120.0:
                        mgr.get_logger().info("Nav2 idle timeout (120s disengaged); returning to standby")
                        mgr.stop_stack()
            except Exception as exc:
                mgr.get_logger().warning(f"Idle watchdog error: {exc}")

    threading.Thread(target=_loop, daemon=True).start()


def _wait_idle_for_stop_dock(mgr, mission, timeout_s: float = 15.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            ms_st = (mission.get_status() or {}).get("state")
            live = mgr.get_live_state(force=True) or {}
            busy = (live.get("status") or {}).get("busy_maneuver")
            if ms_st not in ("running", "recharging") and live.get("nav_state") != "navigating" and busy is None:
                return
        except Exception:
            return
        time.sleep(0.3)


def _bg_stop_dock(mgr, mission):
    _wait_idle_for_stop_dock(mgr, mission)
    try:
        dr = mgr.dock_with_reconnect("stop dock")
        if isinstance(dr, dict) and dr.get("success"):
            mgr.logger.info(f"[STOP_DOCK] Dock completed: {dr.get('message', '')}")
        else:
            mgr.logger.warning(f"[STOP_DOCK] Dock failed: {dr}")
    except Exception as exc:
        mgr.logger.warning(f"[STOP_DOCK] Dock exception: {exc}")


def _spawn_stop_dock(mgr, mission):
    threading.Thread(target=_bg_stop_dock, args=(mgr, mission), daemon=True).start()


async def _json_bg(fn, *args):
    return web.json_response(await run_bg(fn, *args))


def _register_motor_and_diag_routes(app, mgr, mission, calibrator):
    async def h_disengage(_):
        mission.cancel()
        return web.json_response(await run_bg(mgr.disengage))

    async def h_dock(_):
        mission.cancel()
        return web.json_response(await run_bg(mgr.dock_with_reconnect, "api dock"))

    async def h_diag(_):
        live_snap = await run_bg(mgr.capture_snapshot) if mgr.is_running() else None
        return web.json_response({
            "version": ADDON_VERSION, "error_state": mgr.error_state,
            "last_fault": mgr.diag.load_last_fault_full(),
            "live_snapshot": live_snap, "runs": mgr.diag.list_runs(limit=15),
        })

    async def h_diag_run(request):
        rec = mgr.diag.load_run(request.match_info["id"])
        return web.json_response({"error": "Run not found"}, status=404) if rec is None else web.json_response(rec)

    async def h_calib_step(request):
        if mgr.is_running() or mission.get_status()["state"] in ("running", "recharging"):
            return web.json_response({"error": "Disengage / stop Nav2 & cleaning mission before running hardware calibration."}, status=409)
        try:
            data = await request.json()
        except Exception:
            data = {}
        step_name = str((data or {}).get("step", "")).strip()
        try:
            calibrator.start_step(step_name)
        except (ValueError, RuntimeError) as exc:
            return web.json_response({"error": str(exc)}, status=409)
        return web.json_response({"started": True, "step": step_name, "status": calibrator.get_status()})

    async def h_calib_apply(_):
        try:
            return web.json_response({"success": True, "saved": calibrator.apply_draft(), "status": calibrator.get_status()})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    app.router.add_post("/api/engage", lambda _: _json_bg(mgr.engage))
    app.router.add_post("/api/disengage", h_disengage)
    app.router.add_post("/api/undock", lambda _: _json_bg(mgr.call_driver, "POST", "/internal/undock", None, 35.0))
    app.router.add_post("/api/dock", h_dock)
    app.router.add_post("/api/uart_recover", lambda _: _json_bg(mgr.call_driver, "POST", "/internal/uart_recover", {}, 35.0))
    for path in ("vacuum_on", "vacuum_off", "brush_on", "brush_off"):
        app.router.add_post(f"/api/{path}", lambda _, p=path: _json_bg(mgr.call_driver, "POST", f"/internal/{p}", None, 10.0))
    app.router.add_get("/api/diagnostics", h_diag)
    app.router.add_get("/api/diagnostics/runs/{id}", h_diag_run)
    app.router.add_post("/api/error/clear", lambda _: _json_bg(mgr.clear_error))
    app.router.add_get("/api/calibration", lambda _: web.json_response(calibrator.get_status()))
    app.router.add_post("/api/calibration/step", h_calib_step)
    app.router.add_post("/api/calibration/apply", h_calib_apply)
    app.router.add_post("/api/calibration/reset", lambda _: web.json_response({"success": True, "saved": calibrator.reset_defaults(), "status": calibrator.get_status()}))


def register_control_routes(app, mgr, mission, calibrator):
    """Register UI, control, diagnostics, and kinematics calibration endpoints."""
    async def h_wake(_):
        return web.json_response(await run_bg(mgr.ensure_started, 45.0))

    async def h_index(_):
        with open(os.path.join(STATIC_DIR, "index.html"), "r", encoding="utf-8") as f:
            page = f.read()
        return web.Response(text=page.replace("__ROBOT_NAME__", html.escape(ROBOT_NAME)), content_type="text/html")

    async def h_state(_):
        live = await run_bg(mgr.get_live_state)
        ms = mission.get_status()
        show_prev = ms["state"] in ("running", "recharging", "stopping") or bool(ms.get("actual_path"))
        return web.json_response({
            "version": ADDON_VERSION, "status": live["status"], "scan": live["scan"],
            "nav_state": live["nav_state"], "stack_mode": mgr.stack_mode, "mission": ms,
            "keepout_sync": live["keepout_sync"], "error_state": mgr.error_state,
            "last_motion": mgr.last_motion_summary, "preview": mgr.last_preview if show_prev else None,
        })

    async def h_sleep(_):
        def _do():
            if not mgr.is_running():
                return {"success": True, "message": "Already in standby"}
            if mgr.get_live_state(force=True)["status"].get("engaged"):
                return {"success": False, "message": "Disengage robot first"}
            return mgr.stop_stack()
        return web.json_response(await run_bg(_do))

    async def h_stop(request):
        try:
            body = await request.json()
            dock_after = bool(body.get("dock", False)) if isinstance(body, dict) else False
        except Exception:
            dock_after = False
        mission.cancel()
        res = await run_bg(mgr.call_driver, "POST", "/internal/stop", None, 5.0)
        if dock_after:
            _spawn_stop_dock(mgr, mission)
            res = {**(res if isinstance(res, dict) else {"success": True}), "docking": True}
        return web.json_response(res)

    async def h_nav(request):
        d = await request.json()
        return web.json_response(await run_bg(mgr.send_nav_goal, d["x"], d["y"], d.get("yaw", 0.0), d.get("has_yaw", "yaw" in d)))

    async def h_initialpose(request):
        d = await request.json()
        return web.json_response(await run_bg(mgr.publish_initial_pose, d.get("x", 0.0), d.get("y", 0.0), d.get("yaw", 0.0)))

    async def h_relocalize(request):
        try:
            data = await request.json()
        except Exception:
            data = {}
        return web.json_response(await run_bg(mgr.call_driver, "POST", "/internal/relocalize", {"force_global": bool((data or {}).get("force_global", False))}, 20.0))

    app.router.add_static("/static", STATIC_DIR)
    app.router.add_get("/", h_index)
    app.router.add_get("/api/meta", lambda _: web.json_response(mgr.meta))
    app.router.add_get("/api/state", h_state)
    app.router.add_post("/api/nav2/wake", h_wake)
    app.router.add_post("/api/nav2/sleep", h_sleep)
    app.router.add_post("/api/stop", h_stop)
    app.router.add_post("/api/navigate", h_nav)
    app.router.add_post("/api/initialpose", h_initialpose)
    app.router.add_post("/api/relocalize", h_relocalize)
    _register_motor_and_diag_routes(app, mgr, mission, calibrator)
