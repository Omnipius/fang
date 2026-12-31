# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Cliff-avoidance backoff, map exclusion stamping, replanning, and escalation helpers."""

import time

from action_msgs.msg import GoalStatus

_CLIFF_AVOID_WINDOW_S = 45.0
_CLIFF_AVOID_MAX_IN_WINDOW = 2
_CLIFF_HOLD_SETTLE_S = 0.90
_CLIFF_EXTRA_BACK_M = 0.060
_CLIFF_SKIP_ERR = "Cliff hazard avoided; waypoint skipped"


def _prune_avoid_history(driver, now_m: float) -> list:
    hist = list(getattr(driver, "_cliff_avoid_history", None) or ())
    return [t for t in hist if (now_m - float(t)) <= _CLIFF_AVOID_WINDOW_S]


def record_cliff_avoid_or_escalate(driver, ev: str, now_m: float = None) -> bool:
    """Record a cliff-avoid event; return True when frequency requires latching a full fault."""
    ts = time.monotonic() if now_m is None else float(now_m)
    hist = _prune_avoid_history(driver, ts)
    hist.append(ts)
    driver._cliff_avoid_history = hist
    return len(hist) > _CLIFF_AVOID_MAX_IN_WINDOW


def _signal_cliff_avoid(driver, ev: str) -> None:
    driver._last_cliff_avoid_ev = ev
    driver._cliff_avoid_ts = time.monotonic()
    avoid_ev = getattr(driver, "cliff_avoid_ev", None)
    if avoid_ev is not None:
        avoid_ev.set()
    notify = getattr(driver, "_notify_motion", None)
    if callable(notify):
        notify()


def handle_cliff_avoid_frame(driver, ev: str) -> None:
    """Handle #E CLIFF_AVOID: stamp hazard and trigger avoidance, or escalate if repeating."""
    if record_cliff_avoid_or_escalate(driver, ev):
        driver._latch_cliff_fault(ev)
        return
    driver._stamp_cliff_hazard(ev, set_error=False)
    _signal_cliff_avoid(driver, ev)
    log_fn = getattr(driver, "get_logger", None)
    if callable(log_fn):
        log_fn().warning(f"[CLIFF_AVOID] {ev} -> stamped cliff exclusion barrier and triggering backoff/avoidance")


def _settle_aborted(driver, abort_check) -> bool:
    return bool(getattr(driver, "cliff_active", False) or (callable(abort_check) and abort_check()))


def wait_cliff_hold_settle(driver, abort_check=None, settle_s: float = _CLIFF_HOLD_SETTLE_S) -> bool:
    """Wait for firmware cliff-retract hold to finish, aborting early on latch or cancel."""
    deadline = time.monotonic() + max(0.0, float(settle_s))
    while time.monotonic() < deadline:
        if _settle_aborted(driver, abort_check):
            return False
        time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
    return not _settle_aborted(driver, abort_check)


def _skip_cliff_wp(driver):
    driver._stop_motion_for_cancel()
    driver.last_error = _CLIFF_SKIP_ERR
    return GoalStatus.STATUS_ABORTED


def _cliff_extra_backoff_ok(driver) -> bool:
    back_m = min(_CLIFF_EXTRA_BACK_M, float(driver._obstacle_rear_ok()))
    if back_m < 0.015:
        return True
    driver._send_back_wait(back_m, 3.0)
    return not bool(driver._recovery_aborted())


def _cliff_replan_pts(driver, ps: dict) -> list:
    driver._clear_costmaps()
    driver._wait_fresh_scan(timeout=2.0)
    return driver._plan_with_recovery(ps["x"], ps["y"], ps["yaw"], allow_goal_nudge=ps["allow_goal_nudge"])


def _clear_cliff_avoid_ev(driver) -> None:
    avoid_ev = getattr(driver, "cliff_avoid_ev", None)
    if avoid_ev is not None:
        avoid_ev.clear()


def cliff_avoid_event_pending(driver) -> bool:
    """Return True when a non-latched cliff-avoidance event is waiting to be handled."""
    avoid_ev = getattr(driver, "cliff_avoid_ev", None)
    return bool(avoid_ev is not None and avoid_ev.is_set())


def bump_or_snag_event_pending(driver) -> bool:
    """Return True when a bumper or wheel-snag event is pending."""
    return bool(driver.bumper_ev.is_set() or driver.snag_ev.is_set())


def _cliff_backoff_or_skip(driver, ps: dict):
    ps["recoveries"] += 1
    if ps["recoveries"] <= ps["max_recoveries"] and _cliff_extra_backoff_ok(driver):
        return None
    return driver._ev_abort_status() if getattr(driver, "cliff_active", False) else _skip_cliff_wp(driver)


def handle_goal_cliff_avoid(driver, ps: dict, abort_check):
    """Settle firmware retract, back off, clear costmaps, and replan around the cliff barrier."""
    _clear_cliff_avoid_ev(driver)
    driver._suppress_rejoin_if_needed(ps)
    if not wait_cliff_hold_settle(driver, abort_check):
        return driver._ev_abort_status()
    if (err := _cliff_backoff_or_skip(driver, ps)) is not None:
        return err
    pts2 = _cliff_replan_pts(driver, ps)
    return _skip_cliff_wp(driver) if not pts2 else driver._flush_edge_hold_and_send(ps, pts2, abort_check, is_ideal=False)


def _map_rotate_cliff_result(driver, st_r: str):
    ab = driver._abort_status()
    if ab is not None:
        return None, ab
    return ("stalled" if st_r == "cliff_avoid" else st_r), None


def retry_rotate_after_cliff_avoid(driver, tyaw: float):
    """Settle retract, back off, re-localize, and retry rotation once after cliff avoidance."""
    wait_cliff_hold_settle(driver)
    if (ab := driver._abort_status()) is not None:
        return None, ab
    back_m = driver._rear_backup_for_bump(_CLIFF_EXTRA_BACK_M, _CLIFF_EXTRA_BACK_M)
    if (err := driver._back_after_rotate_bump(back_m, 3.5)) is not None:
        return None, err
    driver._stationary_pose_fix("cliff_avoid")
    if (ab := driver._abort_status()) is not None:
        return None, ab
    return _map_rotate_cliff_result(driver, driver._send_rotate_and_wait(tyaw, 12.0))
