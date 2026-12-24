# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Control, telemetry, diagnostics, calibration, and MQTT callback wiring for the Web UI."""

import asyncio
import hashlib
import html
import os
import threading
import time

from aiohttp import web

from map_furniture_recognition import load_furniture_outlines
from map_polish import compute_dock_meta
from web.config import ADDON_VERSION, ROBOT_NAME

STATIC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "static"))


async def run_bg(fn, *args):
    return await asyncio.get_running_loop().run_in_executor(None, fn, *args)


def _is_returning_state(mgr, ms: dict) -> bool:
    return bool(mgr.docking_active) or (ms["state"] == "running" and "returning to dock" in (ms.get("message") or "").lower())


def _is_error_top_state(mgr, s: dict, ms_st: str) -> bool:
    return bool(mgr.error_state or ms_st in ("fault", "error") or s.get("wheel_drops"))


def _derive_top_state(mgr, live: dict, ms: dict) -> str:
    s, ms_st = live["status"], ms["state"]
    if _is_error_top_state(mgr, s, ms_st):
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


_DOCK_LOCK = threading.Lock()
_DOCK_THREAD = [None]
_INDEX_HTML_CACHE = [None]


def _is_idle_for_dock(mgr, mission) -> bool:
    ms_st = (mission.get_status() or {}).get("state")
    live = mgr.get_live_state(force=True) or {}
    busy = (live.get("status") or {}).get("busy")
    return ms_st not in ("running", "recharging", "stopping") and live.get("nav_state") != "navigating" and busy is None


def _wait_idle_for_stop_dock(mgr, mission, timeout_s: float = 15.0):
    deadline = time.monotonic() + timeout_s
    t = getattr(mission, "thread", None)
    if t is not None and t.is_alive() and t is not threading.current_thread():
        t.join(timeout=max(0.1, deadline - time.monotonic()))
    while time.monotonic() < deadline:
        try:
            if _is_idle_for_dock(mgr, mission):
                return
        except Exception:
            return
        time.sleep(0.3)


def _finalize_dock_job(mgr, res: dict, result_holder):
    try:
        mgr.disengage()
    except Exception:
        pass
    if mgr.mqtt_bridge:
        mgr.mqtt_bridge.publish_state()
    if result_holder is not None:
        result_holder.append(res)


def _ensure_engaged_for_dock(mgr):
    if not mgr.is_running() or not mgr.get_live_state(force=True)["status"].get("engaged"):
        eng = mgr.engage()
        if not eng.get("success"):
            return eng
    return None


def _log_dock_result(mgr, context: str, res: dict):
    if res.get("success"):
        mgr.logger.info(f"[{context.upper()}] Dock completed: {res.get('message', '')}")
    else:
        mgr.logger.warning(f"[{context.upper()}] Dock failed: {res}")


def _run_dock_job(mgr, mission, context: str, result_holder: list = None):
    res = {"success": False, "message": "Dock failed"}
    try:
        _wait_idle_for_stop_dock(mgr, mission)
        eng_err = _ensure_engaged_for_dock(mgr)
        if eng_err is not None:
            res = eng_err
            return
        dr = mgr.dock_with_reconnect(context=context)
        res = dr if isinstance(dr, dict) else {"success": bool(dr), "message": str(dr)}
        _log_dock_result(mgr, context, res)
    except Exception as exc:
        res = {"success": False, "message": f"Dock exception: {exc}"}
        mgr.logger.warning(f"[{context.upper()}] Dock exception: {exc}")
    finally:
        _finalize_dock_job(mgr, res, result_holder)


def _start_dock_job(mgr, mission, context: str, blocking: bool = False):
    mission.cancel()
    with _DOCK_LOCK:
        cur_t = _DOCK_THREAD[0]
        if cur_t is not None and cur_t.is_alive():
            if not blocking:
                return {"success": True, "message": "Dock already in progress", "docking": True}
            wait_t = cur_t
        else:
            holder = []
            wait_t = threading.Thread(target=_run_dock_job, args=(mgr, mission, context, holder), daemon=True)
            _DOCK_THREAD[0] = wait_t
            wait_t.start()
            if not blocking:
                return {"success": True, "message": "Returning to dock...", "docking": True}
    wait_t.join()
    return holder[0] if "holder" in locals() and holder else {"success": True, "message": "Dock completed"}


def _do_estop(mgr, mission) -> dict:
    mission.cancel()
    if mgr.is_running():
        for path in ("/internal/stop", "/internal/vacuum_off", "/internal/brush_off"):
            try:
                mgr.call_driver("POST", path, None, timeout=4.0)
            except Exception:
                pass
    res = mgr.disengage()
    if mgr.mqtt_bridge:
        mgr.mqtt_bridge.publish_state()
    return {"success": True, "message": "E-Stop engaged — motors halted & disengaged", "disengage": res}


def make_mqtt_handlers(mgr, mission):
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

    def on_dock():
        _start_dock_job(mgr, mission, "mqtt dock", blocking=False)

    return on_toggle_keepout, on_stop, on_dock


def _mapping_explore_done(mgr) -> tuple:
    ex = mgr.call_driver("GET", "/internal/mapping/explore_status", None, 3.0) or {}
    done = ex.get("state") in ("completed", "low_battery", "timeout", "disconnected") and not ex.get("running")
    return done, ex.get("state")


def _check_nav_idle_timeout(mgr, mission):
    if mission.get_status()["state"] != "running" and (time.monotonic() - mgr.last_activity_ts) > 120.0:
        mgr.get_logger().info("Nav2 idle timeout (120s disengaged); returning to standby")
        mgr.stop_stack()


def _check_mapping_idle_done(mgr):
    done, state = _mapping_explore_done(mgr)
    if done:
        mgr.get_logger().info(f"Frontier exploration ended ({state}); refreshing map & returning to standby")
        mgr.stop_mapping()


def _idle_watchdog_tick(mgr, mission):
    if not mgr.is_running() or mgr.get_live_state(force=True)["status"].get("engaged"):
        return
    if mgr.stack_mode == "nav":
        _check_nav_idle_timeout(mgr, mission)
    elif mgr.stack_mode == "mapping":
        _check_mapping_idle_done(mgr)


def start_idle_watchdog(mgr, mission):
    def _loop():
        while True:
            time.sleep(15.0)
            try:
                _idle_watchdog_tick(mgr, mission)
            except Exception as exc:
                mgr.get_logger().warning(f"Idle watchdog error: {exc}")

    threading.Thread(target=_loop, daemon=True).start()


async def _json_bg(fn, *args):
    return web.json_response(await run_bg(fn, *args))


def _register_calib_routes(app, mgr, mission, calibrator):
    async def h_calib_step(request):
        if mgr.is_running() or mission.get_status()["state"] in ("running", "recharging"):
            return web.json_response({"error": "Disengage / stop Nav2 & cleaning mission before running hardware calibration."}, status=409)
        try:
            data = await request.json()
        except Exception:
            data = {}
        step_name = str((data or {}).get("step", "")).strip()
        try:
            await run_bg(calibrator.start_step, step_name)
        except (ValueError, RuntimeError) as exc:
            return web.json_response({"error": str(exc)}, status=409)
        return web.json_response({"started": True, "step": step_name, "status": await run_bg(calibrator.get_status)})

    async def h_calib_apply(_):
        try:
            saved = await run_bg(calibrator.apply_draft)
            return web.json_response({"success": True, "saved": saved, "status": await run_bg(calibrator.get_status)})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    async def h_calib_reset(_):
        saved = await run_bg(calibrator.reset_defaults)
        return web.json_response({"success": True, "saved": saved, "status": await run_bg(calibrator.get_status)})

    app.router.add_post("/api/calibration/step", h_calib_step)
    app.router.add_post("/api/calibration/apply", h_calib_apply)
    app.router.add_post("/api/calibration/reset", h_calib_reset)


def clear_all_errors(mgr, mission) -> dict:
    """Clear latched mission fault, add-on error state, and the robot's onboard error."""
    mission.clear_error()
    return mgr.clear_error()


def _register_motor_and_diag_routes(app, mgr, mission, calibrator):
    async def h_disengage(_):
        mission.cancel()
        return web.json_response(await run_bg(mgr.disengage))

    async def h_estop(_):
        return web.json_response(await run_bg(_do_estop, mgr, mission))

    async def h_dock(_):
        return web.json_response(await run_bg(_start_dock_job, mgr, mission, "api dock", True))

    async def h_diag(_):
        def _build():
            return {
                "version": ADDON_VERSION, "error_state": mgr.error_state,
                "last_fault": mgr.diag.load_last_fault_full(),
                "live_snapshot": mgr.capture_snapshot() if mgr.is_running() else None,
                "runs": mgr.diag.list_runs(limit=15),
            }
        return web.json_response(await run_bg(_build))

    async def h_diag_run(request):
        rec = await run_bg(mgr.diag.load_run, request.match_info["id"])
        return web.json_response({"error": "Run not found"}, status=404) if rec is None else web.json_response(rec)

    _register_calib_routes(app, mgr, mission, calibrator)
    app.router.add_post("/api/engage", lambda _: _json_bg(mgr.engage))
    app.router.add_post("/api/disengage", h_disengage)
    app.router.add_post("/api/estop", h_estop)
    app.router.add_post("/api/undock", lambda _: _json_bg(mgr.call_driver, "POST", "/internal/undock", None, 35.0))
    app.router.add_post("/api/dock", h_dock)
    app.router.add_post("/api/uart_recover", lambda _: _json_bg(mgr.call_driver, "POST", "/internal/uart_recover", {}, 35.0))
    for path in ("vacuum_on", "vacuum_off", "brush_on", "brush_off"):
        app.router.add_post(f"/api/{path}", lambda _, p=path: _json_bg(mgr.call_driver, "POST", f"/internal/{p}", None, 10.0))
    app.router.add_get("/api/diagnostics", h_diag)
    app.router.add_get("/api/diagnostics/runs/{id}", h_diag_run)
    app.router.add_post("/api/error/clear", lambda _: _json_bg(clear_all_errors, mgr, mission))
    app.router.add_get("/api/calibration", lambda _: _json_bg(calibrator.get_status))
    _register_auto_cal_routes(app, mgr)


def _register_auto_cal_routes(app, mgr):
    async def h_auto_cal_start(_):
        def _do():
            if not mgr.is_running():
                wake = mgr.ensure_started(45.0)
                if not wake.get("success"):
                    return wake
            if not (mgr.get_live_state(force=True).get("status") or {}).get("engaged"):
                eng = mgr.engage()
                if not eng.get("success"):
                    return eng
            return mgr.call_driver("POST", "/internal/calibration/auto_start", {}, timeout=10.0)
        return web.json_response(await run_bg(_do))

    async def h_auto_cal_stop(_):
        return web.json_response(await run_bg(mgr.call_driver, "POST", "/internal/calibration/auto_stop", {}, 5.0))

    async def h_auto_cal_status(_):
        def _do():
            if not mgr.is_running():
                return {"active": False, "phase": "idle", "message": "Standby"}
            return mgr.call_driver("GET", "/internal/calibration/auto_status", None, 5.0)
        return web.json_response(await run_bg(_do))

    app.router.add_post("/api/calibration/auto_start", h_auto_cal_start)
    app.router.add_post("/api/calibration/auto_stop", h_auto_cal_stop)
    app.router.add_get("/api/calibration/auto_status", h_auto_cal_status)


def _compute_asset_ver() -> str:
    h = hashlib.sha256()
    for fn in ("app.js", "styles.css"):
        p = os.path.join(STATIC_DIR, fn)
        if os.path.exists(p):
            with open(p, "rb") as f:
                h.update(f.read())
    return f"{ADDON_VERSION}-{h.hexdigest()[:8]}"


def _read_index_html() -> str:
    if _INDEX_HTML_CACHE[0] is None:
        with open(os.path.join(STATIC_DIR, "index.html"), "r", encoding="utf-8") as f:
            raw = f.read().replace("__ROBOT_NAME__", html.escape(ROBOT_NAME))
            _INDEX_HTML_CACHE[0] = raw.replace("__ASSET_VER__", html.escape(_compute_asset_ver()))
    return _INDEX_HTML_CACHE[0]


async def _on_static_response_prepare(request, response):
    if request.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"


def _pick_active_meta(mgr):
    if mgr.stack_mode != "mapping":
        return mgr.meta
    live_meta = (mgr.get_live_state().get("status") or {}).get("live_map_meta")
    return live_meta if (isinstance(live_meta, dict) and live_meta.get("width") and live_meta.get("height")) else mgr.meta


def _live_or_static_meta(mgr):
    m = _pick_active_meta(mgr)
    if not isinstance(m, dict):
        return m
    out = {**m, "furniture_outlines": [] if mgr.stack_mode == "mapping" else load_furniture_outlines()}
    dock = compute_dock_meta(m)
    if dock is not None:
        out["dock"] = dock
    return out


def _sleep_stack(mgr) -> dict:
    if not mgr.is_running():
        return {"success": True, "message": "Already in standby"}
    if mgr.get_live_state(force=True)["status"].get("engaged"):
        return {"success": False, "message": "Disengage robot first"}
    return mgr.stop_stack()


def _build_state_payload(mgr, mission) -> dict:
    live, ms = mgr.get_live_state(), mission.get_status()
    show_prev = ms["state"] in ("running", "recharging", "stopping") or bool(ms.get("actual_path"))
    return {
        "version": ADDON_VERSION, "status": live["status"], "scan": live["scan"],
        "nav_state": live["nav_state"], "stack_mode": mgr.stack_mode, "mission": ms,
        "keepout_sync": live["keepout_sync"], "error_state": mgr.error_state,
        "last_motion": mgr.last_motion_summary, "preview": mgr.last_preview if show_prev else None,
    }


def _make_control_handlers(mgr, mission) -> dict:
    async def h_wake(_):
        return web.json_response(await run_bg(mgr.ensure_started, 45.0))

    async def h_index(_):
        return web.Response(text=await run_bg(_read_index_html), content_type="text/html", headers={"Cache-Control": "no-store"})

    async def h_state(_):
        return web.json_response(await run_bg(_build_state_payload, mgr, mission))

    async def h_sleep(_):
        return web.json_response(await run_bg(_sleep_stack, mgr))

    async def h_stop(request):
        try:
            body = await request.json()
            dock_after = bool(body.get("dock", False)) if isinstance(body, dict) else False
        except Exception:
            dock_after = False
        mission.cancel()
        res = await run_bg(mgr.call_driver, "POST", "/internal/stop", None, 5.0)
        if dock_after:
            _start_dock_job(mgr, mission, "stop dock", blocking=False)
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

    async def h_meta(_):
        return web.json_response(await run_bg(_live_or_static_meta, mgr))

    return {"index": h_index, "meta": h_meta, "state": h_state, "wake": h_wake, "sleep": h_sleep, "stop": h_stop, "nav": h_nav, "initialpose": h_initialpose, "relocalize": h_relocalize}


def register_control_routes(app, mgr, mission, calibrator):
    """Register UI, control, diagnostics, and kinematics calibration endpoints."""
    hs = _make_control_handlers(mgr, mission)
    app.on_response_prepare.append(_on_static_response_prepare)
    app.router.add_static("/static", STATIC_DIR)
    for path, key in (("/", "index"), ("/api/meta", "meta"), ("/api/state", "state")):
        app.router.add_get(path, hs[key])
    for path, key in (("/api/nav2/wake", "wake"), ("/api/nav2/sleep", "sleep"), ("/api/stop", "stop"), ("/api/navigate", "nav"), ("/api/initialpose", "initialpose"), ("/api/relocalize", "relocalize")):
        app.router.add_post(path, hs[key])
    _register_motor_and_diag_routes(app, mgr, mission, calibrator)
