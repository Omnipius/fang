# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Shared atomic lock and busy-state guards for bridge, dock, nav, and sleep operations."""

import threading


BRIDGE_OP_LOCK = threading.Lock()


def undock_is_active(mgr) -> bool:
    """Return True while an undock RPC is executing (refcount or legacy flag)."""
    cnt = getattr(mgr, "_undock_cnt", 0)
    return (isinstance(cnt, int) and not isinstance(cnt, bool) and cnt > 0) or (getattr(mgr, "_undock_active", False) is True)


def bump_bridge_cnt(mgr, attr: str, delta: int) -> None:
    cur = getattr(mgr, attr, 0)
    base = cur if (isinstance(cur, int) and not isinstance(cur, bool)) else 0
    setattr(mgr, attr, max(0, base + delta))


def calib_nav_busy_nonblocking(ctx: dict, mgr) -> bool:
    """Check calibration busy state without issuing HTTP calls inside BRIDGE_OP_LOCK."""
    from web.routes_floors import _status_is_auto_cal
    return (
        getattr(ctx.get("calibrator"), "active", False) is True
        or getattr(mgr, "calib_active", False) is True
        or _status_is_auto_cal(getattr(mgr, "latest_status", None))
    )


def sleep_is_active(mgr) -> bool:
    """Return True while POST /api/nav2/sleep is checking state or stopping the stack."""
    cnt = getattr(mgr, "_sleep_cnt", 0)
    return isinstance(cnt, int) and not isinstance(cnt, bool) and cnt > 0


def dock_is_active(mgr) -> bool:
    """Return True while a dock thread, refcount, or legacy flag is active."""
    from web.routes_control import is_dock_job_running
    cnt = getattr(mgr, "_dock_cnt", 0)
    return (isinstance(cnt, int) and not isinstance(cnt, bool) and cnt > 0) or (getattr(mgr, "docking_active", False) is True) or is_dock_job_running()


def begin_dock_flag(mgr) -> None:
    """Increment the dock refcount and mark mgr.docking_active True under BRIDGE_OP_LOCK."""
    with BRIDGE_OP_LOCK:
        bump_bridge_cnt(mgr, "_dock_cnt", 1)
        mgr.docking_active = True


def end_dock_flag(mgr) -> None:
    """Decrement the dock refcount and clear mgr.docking_active only when it reaches zero."""
    from web.routes_control import clear_dock_pending
    with BRIDGE_OP_LOCK:
        bump_bridge_cnt(mgr, "_dock_cnt", -1)
        mgr.docking_active = int(getattr(mgr, "_dock_cnt", 0) or 0) > 0
        if not mgr.docking_active:
            clear_dock_pending()


def bridge_startup_busy_msg_locked(mgr):
    """Return startup/undock/sleep busy reason while caller holds BRIDGE_OP_LOCK."""
    from web.routes_floors import _nav_starting_active
    if _nav_starting_active(mgr):
        return "Wait for bridge startup to finish"
    if undock_is_active(mgr):
        return "Wait for undock to finish"
    if sleep_is_active(mgr):
        return "Wait for stack standby transition to finish"
    return None


def bridge_startup_busy_msg(mgr):
    """Return startup/undock busy reason, acquiring BRIDGE_OP_LOCK."""
    with BRIDGE_OP_LOCK:
        return bridge_startup_busy_msg_locked(mgr)


def _calib_or_map_busy_msg(ctx: dict, mgr, action: str):
    if calib_nav_busy_nonblocking(ctx, mgr):
        return f"Stop hardware calibration before {action}"
    if getattr(mgr, "stack_mode", "") in ("mapping", "remap"):
        return f"Stop mapping before {action}"
    return None


def _nav_or_job_busy_msg(ctx: dict, mgr, action: str, block_nav: bool):
    from web.routes_control import _dock_or_mission_busy
    if block_nav and getattr(mgr, "nav_state", "") == "navigating":
        return f"Stop active navigation before {action}"
    if _dock_or_mission_busy(ctx, mgr):
        return f"Stop active mission or docking before {action}"
    return None


def bridge_op_state_busy_msg(ctx: dict, mgr, action: str = "changing bridge state", block_nav: bool = True):
    """Return action-accurate busy reason for bridge, sleep, pose, or nav operations."""
    return _nav_or_job_busy_msg(ctx, mgr, action, block_nav) or _calib_or_map_busy_msg(ctx, mgr, action)


def bridge_op_busy_msg_locked(ctx: dict, action: str = "changing bridge state", check_map_lock: bool = True, block_nav: bool = True):
    """Return any busy conflict while caller holds BRIDGE_OP_LOCK."""
    from web.routes_map import _MAPPING_OP_LOCK
    if check_map_lock and _MAPPING_OP_LOCK.locked():
        return "Another mapping or floor operation is in progress"
    mgr = ctx["mgr"]
    return bridge_startup_busy_msg_locked(mgr) or bridge_op_state_busy_msg(ctx, mgr, action=action, block_nav=block_nav)


def try_begin_sleep_op(mgr, mission=None, action: str = "putting stack to standby"):
    """Atomically check conflicts and reserve _sleep_cnt under BRIDGE_OP_LOCK."""
    ctx = {"mgr": mgr, "mission": mission, "calibrator": getattr(mgr, "calibrator", None)}
    with BRIDGE_OP_LOCK:
        if (busy := bridge_op_busy_msg_locked(ctx, action=action)) is not None:
            return busy
        bump_bridge_cnt(mgr, "_sleep_cnt", 1)
    return None


def end_sleep_op(mgr) -> None:
    """Release a sleep reservation acquired via try_begin_sleep_op."""
    with BRIDGE_OP_LOCK:
        bump_bridge_cnt(mgr, "_sleep_cnt", -1)


def disengage_stack(mgr, mission=None) -> dict:
    """Atomically guard and execute a user-initiated disengage request."""
    if (busy := try_begin_sleep_op(mgr, mission, action="sleeping bridge")) is not None:
        return {"success": False, "message": busy, "_status": 409}
    try:
        return mgr.disengage()
    finally:
        end_sleep_op(mgr)


def disengage_result(sw_ok: bool) -> dict:
    msg = "Bridge asleep & Nav2 in standby" if sw_ok else "Nav2 in standby, but failed to turn off bridge switch"
    return {"success": bool(sw_ok), "bridge_switch_off_ok": sw_ok, "message": msg}


def revert_nav_goal_token(mgr, token) -> None:
    """Restore prior nav_state from a (prev, gen) token when it is still current."""
    if token is not None:
        revert_nav_goal_if_current(mgr, *token)


def finite_pose_triple(x: float, y: float, yaw: float):
    import math
    fx, fy, fyaw = float(x), float(y), float(yaw)
    return (fx, fy, fyaw) if (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(fyaw)) else None


def standby_stop_result(dock_was_active: bool) -> dict:
    return {"success": True, "message": "Dock cancelled (standby)" if dock_was_active else "Already stopped (standby)"}


def estop_result(res) -> dict:
    sw_ok = bool(isinstance(res, dict) and res.get("bridge_switch_off_ok", res.get("success", True)))
    msg = "E-Stop active — motors halted & bridge asleep" if sw_ok else "E-Stop active — motors halted, but failed to turn off bridge switch"
    return {"success": sw_ok, "bridge_switch_off_ok": sw_ok, "message": msg, "disengage": res}


def stop_result_blocks_dock(res) -> bool:
    return isinstance(res, dict) and (res.get("success") is False or bool(res.get("disengaged")))


def _active_dock_stop_result():
    from web.routes_control import current_dock_job, dock_reservation_pending
    cur_t, _cur_h, cur_ev = current_dock_job()
    if cur_t is not None:
        if cur_ev is not None and cur_ev.is_set():
            return None
        return {"success": True, "message": "Dock already in progress", "docking": True}
    return {"success": True, "message": "Dock already in progress", "docking": True} if dock_reservation_pending() else None


def _stop_running_res(start_dock_fn, mgr, mission, res, dock_after: bool) -> dict:
    if dock_after and stop_result_blocks_dock(res):
        return {**res, "docking": False, "dock_error": "Dock skipped after stop failsafe"}
    from web.routes_control_helpers import _maybe_start_stop_dock
    return _maybe_start_stop_dock(start_dock_fn, mgr, mission, res, dock_after, was_running=True)


def _stop_standby_res(start_dock_fn, mgr, mission, dock_after: bool, dock_was_active: bool) -> dict:
    from web.routes_control_helpers import _maybe_start_stop_dock
    if not dock_after:
        return standby_stop_result(dock_was_active)
    return _maybe_start_stop_dock(start_dock_fn, mgr, mission, {"success": True, "message": "Returning to dock..."}, True, was_running=False)


def stop_with_failsafe_core(mgr, mission, start_dock_fn, dock_after: bool, stop_driver_fn) -> dict:
    from web.routes_control import cancel_dock_job
    if dock_after and (active_res := _active_dock_stop_result()) is not None:
        return active_res
    dock_was_active = False if dock_after else cancel_dock_job()
    mission.cancel()
    if not mgr.is_running():
        return _stop_standby_res(start_dock_fn, mgr, mission, dock_after, dock_was_active)
    return _stop_running_res(start_dock_fn, mgr, mission, stop_driver_fn(mgr), dock_after)


def stop_disengage_result(dres) -> dict:
    sw_ok = bool(isinstance(dres, dict) and dres.get("bridge_switch_off_ok", dres.get("success", True)))
    msg = "Stop RPC failed; bridge safely put to sleep" if sw_ok else "Stop RPC failed and bridge switch off failed"
    return {"success": sw_ok, "message": msg, "disengaged": True, "bridge_switch_off_ok": sw_ok}


def sleep_stack_busy_msg(mgr, mission=None):
    """Return busy reason blocking POST /api/nav2/sleep under BRIDGE_OP_LOCK."""
    ctx = {"mgr": mgr, "mission": mission, "calibrator": getattr(mgr, "calibrator", None)}
    with BRIDGE_OP_LOCK:
        return bridge_op_busy_msg_locked(ctx, action="putting stack to standby")


def _mark_nav_goal_locked(mgr) -> tuple:
    prev = getattr(mgr, "nav_state", "idle")
    gen = int(getattr(mgr, "_nav_goal_gen", 0) or 0) + 1
    mgr._nav_goal_gen = gen
    mgr.nav_state = "navigating"
    return prev, gen


def try_begin_nav_goal(ctx: dict) -> tuple:
    """Atomically check nav conflicts and mark nav_state='navigating' with a generation token."""
    with BRIDGE_OP_LOCK:
        if (busy := bridge_op_busy_msg_locked(ctx, action="navigating", check_map_lock=True, block_nav=False)) is not None:
            return None, 0, busy
        mgr = ctx["mgr"]
        fn = getattr(mgr, "is_running", None)
        if callable(fn) and not fn():
            return None, -1, None
        prev, gen = _mark_nav_goal_locked(mgr)
        return prev, gen, None


def begin_nav_goal_direct(mgr) -> tuple:
    """Mark nav_state='navigating' and return (prev, gen) for direct send_nav_goal callers."""
    with BRIDGE_OP_LOCK:
        return _mark_nav_goal_locked(mgr)


def revert_nav_goal_if_current(mgr, prev: str, gen: int) -> None:
    """Restore prior nav_state only if no newer goal or terminal state superseded gen."""
    with BRIDGE_OP_LOCK:
        if int(getattr(mgr, "_nav_goal_gen", 0) or 0) == gen and getattr(mgr, "nav_state", "") == "navigating":
            mgr.nav_state = prev


def nav_goal_locked_busy_msg(ctx: dict):
    """Recheck manual navigation busy state under BRIDGE_OP_LOCK after body parsing."""
    with BRIDGE_OP_LOCK:
        return bridge_op_busy_msg_locked(ctx, action="navigating", check_map_lock=True, block_nav=False)


def initialpose_locked_busy_msg(ctx: dict):
    """Recheck set-pose busy state under BRIDGE_OP_LOCK (caller holds _MAPPING_OP_LOCK)."""
    with BRIDGE_OP_LOCK:
        return bridge_op_busy_msg_locked(ctx, action="setting pose", check_map_lock=False, block_nav=True)


def _dock_map_or_cal_busy(mgr, mission):
    from web.routes_map import _MAPPING_OP_LOCK
    if _MAPPING_OP_LOCK.locked():
        return "Another mapping or floor operation is in progress"
    if (b := bridge_startup_busy_msg_locked(mgr)) is not None:
        return b
    ctx = {"mgr": mgr, "mission": mission, "calibrator": getattr(mgr, "calibrator", None)}
    return _calib_or_map_busy_msg(ctx, mgr, "docking")


def _existing_dock_outcome(cur_t, cur_h, cur_ev) -> tuple:
    if cur_ev is not None and cur_ev.is_set():
        return False, None, {"success": False, "message": "Previous dock is cancelling; retry in a moment", "_status": 409}
    return False, (cur_t, cur_h), None


def _dock_slot_taken_outcome(mgr):
    from web.routes_control import current_dock_job, dock_pending_cancelling, dock_reservation_pending
    cur_t, cur_h, cur_ev = current_dock_job()
    if cur_t is not None:
        return _existing_dock_outcome(cur_t, cur_h, cur_ev)
    if dock_reservation_pending():
        return False, "pending", None
    if getattr(mgr, "docking_active", False) is not True:
        return None
    msg = "Previous dock is cancelling; retry in a moment" if dock_pending_cancelling() else "Dock already in progress"
    return False, None, {"success": False, "message": msg, "_status": 409}


def reserve_dock_slot(mgr, mission) -> tuple:
    """Atomically validate dock conflicts and reserve mgr.docking_active under BRIDGE_OP_LOCK."""
    from web.routes_control import begin_dock_pending
    from web.standby_helpers import dock_backend_blocked_err
    if (bk_err := dock_backend_blocked_err(mgr)) is not None:
        return False, None, bk_err
    with BRIDGE_OP_LOCK:
        if (busy := _dock_map_or_cal_busy(mgr, mission)) is not None:
            return False, None, {"success": False, "message": busy, "_status": 409}
        if getattr(mission, "_starting", False) is True:
            return False, None, {"success": False, "message": "Wait for cleaning mission startup to finish before docking", "_status": 409}
        if (taken := _dock_slot_taken_outcome(mgr)) is not None:
            return taken
        cancel_gen = begin_dock_pending()
        bump_bridge_cnt(mgr, "_dock_cnt", 1)
        mgr.docking_active = True
        return True, cancel_gen, None


def _res_clear_ok(res) -> bool:
    return isinstance(res, dict) and bool(res.get("success", True))


def clear_via_tcp_bridge_impl(mgr) -> bool:
    if not mgr.is_running():
        return False
    res = mgr.call_driver("POST", "/internal/clear_error", {}, timeout=5.0)
    if isinstance(mgr.latest_status, dict) and _res_clear_ok(res):
        mgr.latest_status["cliff_active"] = False
    return bool(isinstance(res, dict) and res.get("robot_cleared"))
