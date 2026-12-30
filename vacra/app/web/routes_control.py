# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Control, telemetry, diagnostics, calibration, and MQTT callback wiring for the Web UI."""

import hashlib
import html
import os
import threading
import time

from aiohttp import web

from web.config import ADDON_VERSION, ROBOT_NAME
from web.mission_phase_helpers import live_disengaged_fresh
from web.routes_control_helpers import (
    check_idle_once, derive_top_state, engaged_dock_err, estop_halt_motors,
    h_auto_cal_start, h_auto_cal_status, h_auto_cal_stop, h_calib_apply,
    h_calib_reset, h_calib_step, h_calibration, h_calib_cancel, h_diag, h_diag_run, h_disengage,
    h_dock, h_engage, h_error_clear, h_estop, h_index, h_initialpose, h_meta,
    h_nav, h_pause, h_relocalize, h_resume, h_sleep, h_state, h_stop, h_uart_recover, h_undock,
    h_wake, hash_asset_file, idle_watchdog_loop, is_idle_for_dock as _is_idle_for_dock,
    json_bg as _json_bg, make_driver_post_handler, mqtt_stop, mqtt_toggle_keepout,
    resolve_standby_telemetry, run_bg, set_app_ctx,
)

STATIC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "static"))


def _lookup_floor_name(floors: list, af: str) -> str:
    from mqtt_discovery import floor_option_label
    return next((floor_option_label(f) for f in floors if isinstance(f, dict) and str(f.get("id")) == af), af)


def _active_floor_info() -> tuple:
    try:
        from web.paths import list_floors
        info = list_floors()
        af = str(info.get("active_floor") or "main_floor")
        return af, _lookup_floor_name(info.get("floors", []), af)
    except Exception:
        return "main_floor", "Main Floor"


def build_mqtt_state(mgr, mission) -> dict:
    live = mgr.get_live_state(); s = live["status"]
    fuel_valid, last_fuel, ext_pwr = resolve_standby_telemetry(mgr, s, mission=mission, publish_mqtt=False)
    ms, err = mission.get_status(), (mgr.error_state or {})
    eff_chg = s.get("charging_active") if (s.get("engaged") or s.get("passive_mapping")) else getattr(mgr, "last_known_charging", None)
    af_id, af_name = _active_floor_info()
    return {
        "state": derive_top_state(mgr, live, ms, eff_ext_pwr=ext_pwr, eff_chg=eff_chg), "version": ADDON_VERSION,
        "engaged": s.get("engaged", False), "fuel_pct": s.get("fuel_pct") if fuel_valid else None,
        "fuel_valid": fuel_valid, "last_known_fuel_pct": last_fuel,
        "raw_fuel_pct": s.get("raw_fuel_pct", 0), "ext_pwr": ext_pwr, "charging_active": eff_chg,
        "suction_preset": getattr(mgr, "suction_preset", "normal"),
        "active_floor": af_id, "active_floor_name": af_name,
        "amcl": s.get("amcl", [0, 0, 0]), "mission_state": ms["state"],
        "active_zones": ms["active_zones"], "wp_index": ms["wp_index"],
        "wp_total": ms["wp_total"], "mission_message": ms["message"],
        "keepout_synced": mgr.keepout_sync_ok, "error_code": err.get("code"),
        "error_message": err.get("message"), "error_time": err.get("time"),
        "error_pose": err.get("pose"), "error_clearances": err.get("clearances"),
        "last_motion": mgr.last_motion_summary,
    }


_DOCK_LOCK = threading.Lock()
_DOCK_STATE = [None, None, None, 0, False, False]
_INDEX_HTML_CACHE = [None]


def current_dock_job() -> tuple:
    with _DOCK_LOCK:
        cur_t, cur_h, cur_ev, _g, _p, _c = _DOCK_STATE
        return (cur_t, cur_h, cur_ev) if (cur_t is not None and cur_t.is_alive()) else (None, None, None)


def current_dock_cancel_gen() -> int:
    with _DOCK_LOCK: return _DOCK_STATE[3]
def dock_reservation_pending() -> bool:
    with _DOCK_LOCK: return bool(_DOCK_STATE[4])
def dock_pending_cancelling() -> bool:
    with _DOCK_LOCK: return bool(_DOCK_STATE[5])
def begin_dock_pending() -> int:
    with _DOCK_LOCK: _DOCK_STATE[4], _DOCK_STATE[5] = True, False; return _DOCK_STATE[3]
def clear_dock_pending() -> None:
    with _DOCK_LOCK: _DOCK_STATE[4], _DOCK_STATE[5] = False, False
def is_dock_job_running() -> bool: return current_dock_job()[0] is not None
def _signal_dock_cancel(cur_t, cur_ev) -> bool:
    alive = cur_t is not None and cur_t.is_alive()
    if alive and cur_ev is not None: cur_ev.set()
    return alive
def cancel_dock_job() -> bool:
    with _DOCK_LOCK:
        cur_t, _h, cur_ev, gen, pend, canc = _DOCK_STATE
        _DOCK_STATE[3:] = [gen + 1, False, bool(canc or pend)]
        return _signal_dock_cancel(cur_t, cur_ev) or bool(pend)


def _calib_nav_busy(ctx: dict, mgr) -> bool:
    from web.routes_floors import _auto_cal_busy
    return getattr(ctx.get("calibrator"), "active", False) is True or getattr(mgr, "calib_active", False) is True or _auto_cal_busy(mgr)


from web.bridge_op_guards import (
    BRIDGE_OP_LOCK as _BRIDGE_OP_LOCK,
    bridge_op_busy_msg_locked as _bridge_op_busy_msg_locked,
    bridge_op_state_busy_msg as _bridge_op_state_busy_msg,
    bridge_startup_busy_msg as _bridge_startup_busy_msg,
    bridge_startup_busy_msg_locked as _bridge_startup_busy_msg_locked,
    bump_bridge_cnt as _bump_bridge_cnt,
    calib_nav_busy_nonblocking as _calib_nav_busy_nonblocking,
    dock_is_active as _dock_is_active,
    end_dock_flag as _end_dock_flag,
    reserve_dock_slot as _reserve_dock_slot,
    undock_is_active,
)


def try_begin_bridge_op(ctx: dict, kind: str):
    """Atomically check bridge-op conflicts and reserve _nav_starting_cnt or _undock_cnt."""
    attr = "_nav_starting_cnt" if kind == "engage" else "_undock_cnt"
    action = "connecting bridge" if kind == "engage" else "undocking"
    with _BRIDGE_OP_LOCK:
        if (busy := _bridge_op_busy_msg_locked(ctx, action=action)) is not None:
            return busy
        _bump_bridge_cnt(ctx["mgr"], attr, 1)
    return None


def end_bridge_op(mgr, kind: str) -> None:
    """Release an atomic bridge-op reservation acquired via try_begin_bridge_op."""
    attr = "_nav_starting_cnt" if kind == "engage" else "_undock_cnt"
    with _BRIDGE_OP_LOCK:
        _bump_bridge_cnt(mgr, attr, -1)


def _exec_reserved_bridge_op(mgr, kind: str, fn, args: tuple):
    try:
        return fn(*args)
    finally:
        end_bridge_op(mgr, kind)


async def run_reserved_bridge_op(ctx: dict, kind: str, fn, *args):
    """Reserve a bridge op under _BRIDGE_OP_LOCK and release inside the worker thread."""
    if (busy := try_begin_bridge_op(ctx, kind)) is not None:
        return web.json_response({"success": False, "message": busy}, status=409)
    return await _json_bg(_exec_reserved_bridge_op, ctx["mgr"], kind, fn, args)


def nav_busy_msg(ctx: dict, action: str = "navigating"):
    """Return a user-facing reason if manual navigation or pose edit is blocked, else None."""
    mgr = ctx["mgr"]
    if (b := _bridge_startup_busy_msg(mgr)) is not None:
        return b
    if _calib_nav_busy(ctx, mgr):
        return f"Stop hardware calibration before {action}"
    if getattr(mgr, "stack_mode", "") in ("mapping", "remap"):
        return f"Stop mapping before {action}"
    if _dock_or_mission_busy(ctx, mgr):
        return f"Stop active mission or docking before {action}"
    return None


def _thread_joinable(t) -> bool:
    return t is not None and t.is_alive() and t is not threading.current_thread()


def _dock_ev_set(cancel_ev) -> bool:
    return cancel_ev is not None and cancel_ev.is_set()


def _sleep_dock_wait(cancel_ev) -> None:
    if cancel_ev is not None:
        cancel_ev.wait(0.3)
    else:
        time.sleep(0.3)


def _wait_idle_for_stop_dock(mgr, mission, timeout_s: float = 15.0, cancel_ev=None):
    deadline, t = time.monotonic() + timeout_s, getattr(mission, "thread", None)
    if _thread_joinable(t):
        t.join(timeout=max(0.1, deadline - time.monotonic()))
    while time.monotonic() < deadline and not _dock_ev_set(cancel_ev) and not check_idle_once(mgr, mission):
        _sleep_dock_wait(cancel_ev)


def _finalize_dock_job(mgr, res: dict, result_holder):
    if res.get("success"):
        mgr.last_known_ext_pwr = 1
    try:
        mgr.disengage()
    except Exception:
        pass
    finally:
        _end_dock_flag(mgr)
    if mgr.mqtt_bridge:
        mgr.mqtt_bridge.publish_state()
    if result_holder is not None:
        result_holder.append(res)


def _log_dock_result(mgr, context: str, res: dict):
    if res.get("success"):
        mgr.logger.info(f"[{context.upper()}] Dock completed: {res.get('message', '')}")
    else:
        mgr.logger.warning(f"[{context.upper()}] Dock failed: {res}")


def _exec_dock_core(mgr, mission, context: str, cancel_ev=None) -> dict:
    _wait_idle_for_stop_dock(mgr, mission, cancel_ev=cancel_ev)
    if _dock_ev_set(cancel_ev):
        return {"success": False, "message": "Dock cancelled"}
    eng_err = engaged_dock_err(mgr)
    if eng_err is not None:
        return eng_err
    if _dock_ev_set(cancel_ev):
        return {"success": False, "message": "Dock cancelled"}
    dr = mgr.dock_with_reconnect(context=context, cancel_ev=cancel_ev)
    res = dr if isinstance(dr, dict) else {"success": bool(dr), "message": str(dr)}
    _log_dock_result(mgr, context, res)
    return res


def _run_dock_job(mgr, mission, context: str, result_holder: list = None, cancel_ev=None):
    res = {"success": False, "message": "Dock failed"}
    try:
        res = _exec_dock_core(mgr, mission, context, cancel_ev=cancel_ev)
    except Exception as exc:
        res = {"success": False, "message": f"Dock exception: {exc}"}
        mgr.logger.warning(f"[{context.upper()}] Dock exception: {exc}")
    finally:
        _finalize_dock_job(mgr, res, result_holder)


def _acquire_dock_thread(mgr, mission, context: str, expected_gen=None):
    with _DOCK_LOCK:
        cur_t, cur_h, _ev, cur_gen, _p, _c = _DOCK_STATE
        if expected_gen is not None and cur_gen != expected_gen: _DOCK_STATE[4] = False; return None, None, False
        if cur_t is not None and cur_t.is_alive(): _DOCK_STATE[4] = False; return cur_t, cur_h, True
        holder, job_ev = [], threading.Event()
        wait_t = threading.Thread(target=_run_dock_job, args=(mgr, mission, context, holder, job_ev), daemon=True)
        _DOCK_STATE[:3], _DOCK_STATE[4], _DOCK_STATE[5] = [wait_t, holder, job_ev], False, False
        wait_t.start()
        return wait_t, holder, False


def _async_dock_msg(existed: bool) -> dict:
    return {"success": True, "message": "Dock already in progress" if existed else "Returning to dock...", "docking": True}


def _dock_or_mission_busy(ctx: dict, mgr) -> bool:
    from web.mission_runner import mission_is_busy
    return mission_is_busy(ctx.get("mission")) or is_dock_job_running() or (getattr(mgr, "docking_active", False) is True)


def _release_dock_slot_if(mgr, cond: bool) -> None:
    if cond: _end_dock_flag(mgr)


def _cancel_and_acquire_dock(mgr, mission, context: str, reserved: bool, expected_gen=None):
    try:
        if reserved: mission.cancel()
        wait_t, holder, existed = _acquire_dock_thread(mgr, mission, context, expected_gen=expected_gen)
    except Exception:
        _release_dock_slot_if(mgr, reserved)
        raise
    _release_dock_slot_if(mgr, reserved and (existed or wait_t is None))
    return wait_t, holder, existed


def _await_dock_result(wait_t, holder, existed: bool, blocking: bool) -> dict:
    if not blocking:
        return _async_dock_msg(existed)
    wait_t.join()
    return holder[0] if holder else {"success": True, "message": "Dock completed"}


def _start_dock_job(mgr, mission, context: str, blocking: bool = False):
    reserved, existing, err = _reserve_dock_slot(mgr, mission)
    if err is not None: return err
    if not reserved: return _async_dock_msg(True) if existing == "pending" else _await_dock_result(existing[0], existing[1], True, blocking)
    wait_t, holder, existed = _cancel_and_acquire_dock(mgr, mission, context, reserved, expected_gen=existing)
    return {"success": False, "message": "Dock cancelled", "docking": False} if wait_t is None else _await_dock_result(wait_t, holder, existed, blocking)


def _do_estop(mgr, mission) -> dict:
    from web.bridge_op_guards import estop_result
    cancel_dock_job()
    mission.cancel()
    estop_halt_motors(mgr)
    res = mgr.disengage()
    if mgr.mqtt_bridge:
        mgr.mqtt_bridge.publish_state()
    return estop_result(res)


def make_mqtt_handlers(mgr, mission):
    return (
        lambda kid, val: mqtt_toggle_keepout(mgr, kid, val),
        lambda: mqtt_stop(mgr, mission),
        lambda: _start_dock_job(mgr, mission, "mqtt dock", blocking=False),
    )


def _mapping_explore_done(mgr) -> tuple:
    ex = mgr.call_driver("GET", "/internal/mapping/explore_status", None, 3.0) or {}
    done = ex.get("state") in ("completed", "low_battery", "timeout", "disconnected") and not ex.get("running")
    return done, ex.get("state")


def _nav_idle_busy_locked(mgr, mission) -> bool:
    from web.mission_runner import mission_is_busy
    return mission_is_busy(mission) or _dock_is_active(mgr) or _bridge_startup_busy_msg_locked(mgr) is not None


def _nav_idle_can_stop_locked(mgr, mission) -> bool:
    eng = bool((getattr(mgr, "latest_status", None) or {}).get("engaged"))
    if _nav_idle_busy_locked(mgr, mission) or eng: return False
    return getattr(mgr, "nav_state", "") != "navigating" and (time.monotonic() - mgr.last_activity_ts) > 120.0


def _check_nav_idle_timeout(mgr, mission):
    from web.routes_map import _MAPPING_OP_LOCK
    if not _MAPPING_OP_LOCK.acquire(blocking=False): return
    try:
        if not live_disengaged_fresh(mgr): return
        with _BRIDGE_OP_LOCK:
            if not _nav_idle_can_stop_locked(mgr, mission):
                return
        mgr.get_logger().info("Nav2 idle timeout (120s disengaged); returning to standby")
        mgr.stop_stack()
    finally:
        _MAPPING_OP_LOCK.release()


def _mapping_idle_ready_locked(mgr) -> tuple:
    if not mgr.is_running() or getattr(mgr, "stack_mode", "") != "mapping" or not live_disengaged_fresh(mgr): return False, None
    return _mapping_explore_done(mgr)


def _check_mapping_idle_done(mgr):
    from web.routes_map import _MAPPING_OP_LOCK
    if not _MAPPING_OP_LOCK.acquire(blocking=False):
        return
    try:
        done, state = _mapping_idle_ready_locked(mgr)
        if done:
            mgr.get_logger().info(f"Frontier exploration ended ({state}); refreshing map & returning to standby")
            mgr.stop_mapping()
    finally:
        _MAPPING_OP_LOCK.release()


def _idle_watchdog_tick(mgr, mission):
    if not mgr.is_running():
        from web.error_auto_clear import tick_standby_watchdog; tick_standby_watchdog(mgr, mission); return
    if not live_disengaged_fresh(mgr): return
    if mgr.stack_mode == "nav": _check_nav_idle_timeout(mgr, mission)
    elif mgr.stack_mode == "mapping": _check_mapping_idle_done(mgr)


def start_idle_watchdog(mgr, mission):
    threading.Thread(target=idle_watchdog_loop, args=(_idle_watchdog_tick, mgr, mission), daemon=True).start()


def _compute_asset_ver() -> str:
    h = hashlib.sha256()
    for fn in ("app.js", "styles.css"):
        hash_asset_file(h, os.path.join(STATIC_DIR, fn))
    return f"{ADDON_VERSION}-{h.hexdigest()[:8]}"


def _lookup_active_robot_name() -> str:
    from robot_profiles import get_active_robot, has_robots_file
    if not has_robots_file():
        return ""
    return str((get_active_robot() or {}).get("name") or "").strip()


def _active_robot_display_name() -> str:
    try:
        return _lookup_active_robot_name() or ROBOT_NAME
    except Exception:
        return ROBOT_NAME


def _read_index_html() -> str:
    if _INDEX_HTML_CACHE[0] is None:
        with open(os.path.join(STATIC_DIR, "index.html"), "r", encoding="utf-8") as f:
            _INDEX_HTML_CACHE[0] = f.read().replace("__ASSET_VER__", html.escape(_compute_asset_ver()))
    return _INDEX_HTML_CACHE[0].replace("__ROBOT_NAME__", html.escape(_active_robot_display_name()))


_HTML_CSP = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; frame-ancestors 'self' *"


async def _on_static_response_prepare(request, response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    if request.path == "/" or getattr(response, "content_type", "") == "text/html":
        response.headers["Content-Security-Policy"] = _HTML_CSP
    if request.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"


def clear_all_errors(mgr, mission) -> dict:
    """Clear latched mission fault, add-on error state, and the robot's onboard error."""
    mission.clear_error()
    return mgr.clear_error()


def _parse_preset_opt(body: dict) -> tuple:
    raw = body.get("preset", "normal")
    if not isinstance(raw, str):
        return None, "preset must be a string"
    preset = raw.strip().lower()
    return (preset, None) if preset in ("eco", "normal", "turbo") else (None, f"Invalid suction preset: {preset}")


def _strip_internal_status(raw: dict) -> dict:
    return {k: v for k, v in raw.items() if k != "_status"}


async def _apply_suction_preset_driver(mgr, preset: str):
    if not mgr.is_running():
        return web.json_response({"success": True, "preset": preset}), None
    raw = await run_bg(mgr.call_driver, "POST", "/internal/suction_preset", {"preset": preset}, 10.0)
    if isinstance(raw, dict) and raw.get("success", False):
        return web.json_response(_strip_internal_status(raw)), None
    err = _strip_internal_status(raw) if isinstance(raw, dict) else {"success": False, "message": "Driver rejected suction preset"}
    return None, web.json_response(err, status=502)


async def _h_suction_preset(request):
    from web.routes_control_helpers import _ctx
    from web.routes_zones import _read_json_obj_strict
    body, body_err = await _read_json_obj_strict(request)
    if body_err is not None:
        return web.json_response({"success": False, "message": body_err}, status=400)
    preset, perr = _parse_preset_opt(body)
    if perr is not None:
        return web.json_response({"success": False, "message": perr}, status=400)
    mgr = _ctx(request)["mgr"]
    res, err_resp = await _apply_suction_preset_driver(mgr, preset)
    if err_resp is not None:
        return err_resp
    mgr.suction_preset = preset
    if mgr.mqtt_bridge:
        mgr.mqtt_bridge.publish_state()
    return res


def _register_calib_routes(app):
    app.router.add_post("/api/calibration/step", h_calib_step)
    app.router.add_post("/api/calibration/apply", h_calib_apply)
    app.router.add_post("/api/calibration/reset", h_calib_reset)
    app.router.add_post("/api/calibration/cancel", h_calib_cancel)
    app.router.add_post("/api/calibration/auto_start", h_auto_cal_start)
    app.router.add_post("/api/calibration/auto_stop", h_auto_cal_stop)
    app.router.add_get("/api/calibration/auto_status", h_auto_cal_status)
    app.router.add_get("/api/calibration", h_calibration)


def _register_motor_and_diag_routes(app):
    _register_calib_routes(app)
    app.router.add_post("/api/engage", h_engage)
    app.router.add_post("/api/disengage", h_disengage)
    app.router.add_post("/api/estop", h_estop)
    app.router.add_post("/api/undock", h_undock)
    app.router.add_post("/api/dock", h_dock)
    app.router.add_post("/api/uart_recover", h_uart_recover)
    for path in ("vacuum_on", "vacuum_off", "brush_on", "brush_off", "side_brush_on", "side_brush_off"):
        app.router.add_post(f"/api/{path}", make_driver_post_handler(path))
    app.router.add_post("/api/suction_preset", _h_suction_preset)
    app.router.add_get("/api/diagnostics", h_diag)
    app.router.add_get("/api/diagnostics/runs/{id}", h_diag_run)
    app.router.add_post("/api/error/clear", h_error_clear)


def register_control_routes(app, mgr, mission, calibrator):
    """Register UI, control, diagnostics, and kinematics calibration endpoints."""
    ctx = {
        "mgr": mgr, "mission": mission, "calibrator": calibrator,
        "estop": _do_estop, "start_dock": _start_dock_job, "index": _read_index_html,
        "clear_errors": clear_all_errors,
    }
    set_app_ctx(app, ctx)
    app.on_response_prepare.append(_on_static_response_prepare)
    app.router.add_static("/static", STATIC_DIR)
    for path, handler in (("/", h_index), ("/api/meta", h_meta), ("/api/state", h_state)):
        app.router.add_get(path, handler)
    for path, handler in (
        ("/api/nav2/wake", h_wake), ("/api/nav2/sleep", h_sleep), ("/api/stop", h_stop),
        ("/api/pause", h_pause), ("/api/resume", h_resume),
        ("/api/navigate", h_nav), ("/api/initialpose", h_initialpose), ("/api/relocalize", h_relocalize),
    ):
        app.router.add_post(path, handler)
    _register_motor_and_diag_routes(app)
