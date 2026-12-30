# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Fail-closed recovery helpers for unconfirmed transient wheel-drop blocks."""

import time

from driver.follow_path_helpers import _cancel_seq_lock, _clear_cancel_ev_if_any, read_stop_cancel_seq


def transient_wd_pending(drv) -> bool:
    """Return True when an unconfirmed transient wheel-drop timestamp is queued."""
    return float(getattr(drv, "_transient_wheel_drop_ts", 0.0) or 0.0) > 0.0


def _wd_state_clear(drv) -> bool:
    return bool(
        getattr(drv, "engaged", False)
        and not getattr(drv, "cliff_active", False)
        and not drv._goal_dock_power_blocked()
    )


def _wd_seq_ok(drv) -> bool:
    return read_stop_cancel_seq(drv) == int(getattr(drv, "_blocked_wd_cancel_seq", -1))


def _wd_hard_blocked(drv) -> bool:
    return str(getattr(drv, "last_event", "") or "") == "BLOCKED wheel_drop" and not transient_wd_pending(drv)


def _wd_trigger_kind(drv) -> tuple:
    hard = _wd_hard_blocked(drv)
    t_ts = float(getattr(drv, "_transient_wheel_drop_ts", 0.0) or 0.0)
    ev = str(getattr(drv, "last_event", "") or "")
    return (hard or t_ts > 0.0 or ev == "BLOCKED wheel_drop_transient"), hard, t_ts


def _wd_retry_allowed(drv, ps: dict, hard: bool) -> bool:
    if int(ps.get("wd_transient_retries", 0)) >= 2 or not _wd_state_clear(drv):
        return False
    return (not hard) or _wd_seq_ok(drv)


def _wd_trig_ts(drv, hard: bool, t_ts: float) -> float:
    return float(getattr(drv, "_blocked_wheel_drop_ts", 0.0) or 0.0) if hard else t_ts


def transient_wd_eligible(drv, ps: dict) -> tuple:
    """Return (eligible, trigger_ts, is_hard_blocked) for an unconfirmed wheel_drop interlock."""
    active, hard, t_ts = _wd_trigger_kind(drv)
    if not active or getattr(drv, "_confirmed_wheel_drop_ev", False):
        return False, 0.0, False
    if not _wd_retry_allowed(drv, ps, hard):
        return False, 0.0, False
    return True, _wd_trig_ts(drv, hard, t_ts), hard


def _wd_wait_abort(drv, is_hard_blocked: bool) -> bool:
    return bool(getattr(drv, "_confirmed_wheel_drop_ev", False)) or (is_hard_blocked and not _wd_seq_ok(drv))


def _wd_wait_step(drv, rem: float) -> None:
    cond = getattr(drv, "_motion_cond", None)
    if cond is None:
        time.sleep(min(0.05, rem))
        return
    with cond:
        cond.wait(timeout=min(0.05, rem))


def _fresh_telem_seen(drv, trigger_ts: float) -> bool:
    return float(getattr(drv, "_last_telem_ts", 0.0) or 0.0) > trigger_ts


def _wait_drop_poll(drv, trigger_ts: float, is_hard_blocked: bool, deadline: float):
    if _wd_wait_abort(drv, is_hard_blocked):
        return False
    if _fresh_telem_seen(drv, trigger_ts):
        return not bool(getattr(drv, "wheel_drops", False))
    rem = deadline - time.monotonic()
    if rem <= 0.0:
        return False
    _wd_wait_step(drv, rem)
    return None


def wait_fresh_drop_clear(drv, trigger_ts: float, is_hard_blocked: bool, timeout_s: float = 0.55) -> bool:
    """Wait for fresh telemetry past trigger_ts confirming wheel_drops is False."""
    deadline, res = time.monotonic() + timeout_s, None
    while res is None:
        res = _wait_drop_poll(drv, trigger_ts, is_hard_blocked, deadline)
    return bool(res)


def _clear_wd_interlock_locked(drv, is_hard_blocked: bool) -> bool:
    with _cancel_seq_lock(drv):
        if is_hard_blocked and int(getattr(drv, "_stop_cancel_seq", 0)) != int(getattr(drv, "_blocked_wd_cancel_seq", -1)):
            return False
        _clear_cancel_ev_if_any(drv)
    return True


def _reset_transient_wd_fields(drv, ps: dict) -> int:
    if getattr(drv, "dock_result", None) == "WHEEL_DROP":
        drv.dock_result = None
    if str(getattr(drv, "last_error", "") or "").startswith("Motion blocked (wheel_drop"):
        drv.last_error = ""
    drv._blocked_wheel_drop_ts = drv._transient_wheel_drop_ts = 0.0
    ps["wd_transient_retries"] = int(ps.get("wd_transient_retries", 0)) + 1
    return ps["wd_transient_retries"]


def try_recover_transient_wheel_drop(drv, ps: dict) -> bool:
    """Clear an unconfirmed wheel_drop block after fresh drop=False telemetry and resend #PATH."""
    ok, trig_ts, hard = transient_wd_eligible(drv, ps)
    if not ok or not wait_fresh_drop_clear(drv, trig_ts, hard) or not _clear_wd_interlock_locked(drv, hard):
        return False
    retries = _reset_transient_wd_fields(drv, ps)
    drv.get_logger().warning(
        f"[WHEEL_DROP_TRANSIENT] Cleared transient wheel_drop interlock (fresh telemetry drop=False, retry={retries}) -> retrying path"
    )
    return bool(drv._send_path_ps(ps["pts"], ps))


def _done_or_retry_wd(drv, ps: dict, done, ok_status):
    return None if (done != ok_status and try_recover_transient_wheel_drop(drv, ps)) else done


def resolve_path_wait_tick(drv, ps: dict, done, ok_status, abort_check):
    """Continue waiting when a transient wheel drop clears; otherwise return done or step loop."""
    if done is not None:
        return _done_or_retry_wd(drv, ps, done, ok_status)
    if transient_wd_pending(drv) and try_recover_transient_wheel_drop(drv, ps):
        return None
    return drv._step_path_loop(ps, abort_check)[0]
