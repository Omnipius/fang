# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat CC<=5 helpers for FollowPath dispatch, completion callbacks, and cancellation."""

import math
import threading


_CANCEL_SEQ_INIT_LOCK = threading.Lock()


def _cancel_seq_lock(drv) -> threading.Lock:
    with _CANCEL_SEQ_INIT_LOCK:
        lk = getattr(drv, "_cancel_seq_lock", None)
        if lk is None:
            lk = threading.Lock()
            drv._cancel_seq_lock = lk
        return lk


def _maneuver_busy_name(drv) -> str:
    if (bm := getattr(drv, "busy_maneuver", None)):
        return str(bm)
    return "maneuver" if int(getattr(drv, "_maneuver_pending", 0)) > 0 else ""


def maneuver_busy_name(drv) -> str:
    """Return active or pending maneuver name under the driver's cancel-sequence lock."""
    with _cancel_seq_lock(drv):
        return _maneuver_busy_name(drv)


def bump_stop_cancel_seq(drv) -> int:
    """Atomically increment cancel sequence and set goal_cancel_ev if present."""
    with _cancel_seq_lock(drv):
        seq = int(getattr(drv, "_stop_cancel_seq", 0)) + 1
        drv._stop_cancel_seq = seq
        if (ev := getattr(drv, "goal_cancel_ev", None)) is not None:
            ev.set()
        return seq


def _cancel_active_goal_if_any(drv) -> None:
    if hasattr(drv, "cancel_active_goal"):
        drv.cancel_active_goal()


def snapshot_and_cancel_goal(drv) -> int:
    """Bump cancel sequence under lock, then cancel any active goal outside lock."""
    seq = bump_stop_cancel_seq(drv)
    _cancel_active_goal_if_any(drv)
    return seq


def end_maneuver_pending(drv) -> None:
    """Release one pending maneuver reservation under the cancel-sequence lock."""
    with _cancel_seq_lock(drv):
        drv._maneuver_pending = max(0, int(getattr(drv, "_maneuver_pending", 0)) - 1)


def begin_maneuver_cancel(drv) -> int:
    """Reserve pending maneuver slot, bump cancel sequence, and cancel any active goal."""
    with _cancel_seq_lock(drv):
        drv._maneuver_pending = int(getattr(drv, "_maneuver_pending", 0)) + 1
        seq = int(getattr(drv, "_stop_cancel_seq", 0)) + 1
        drv._stop_cancel_seq = seq
        if (ev := getattr(drv, "goal_cancel_ev", None)) is not None:
            ev.set()
    try:
        _cancel_active_goal_if_any(drv)
    except Exception:
        end_maneuver_pending(drv)
        raise
    return seq


def run_guarded_maneuver(drv, locked_fn):
    """Cancel active goals while holding pending reservation, then execute locked_fn under ctrl_lock."""
    pre_seq = begin_maneuver_cancel(drv)
    try:
        with drv.ctrl_lock:
            return locked_fn(pre_seq)
    finally:
        end_maneuver_pending(drv)


def activate_locked_maneuver(drv, maneuver: str, pre_stop_seq: int) -> str:
    """Atomically verify cancel sequence unchanged, set busy_maneuver, and clear cancel event."""
    with _cancel_seq_lock(drv):
        if int(getattr(drv, "_stop_cancel_seq", 0)) != pre_stop_seq:
            return "Cancelled by stop"
        drv.busy_maneuver = maneuver
        drv._active_maneuver_seq = pre_stop_seq
        if (ev := getattr(drv, "goal_cancel_ev", None)) is not None:
            ev.clear()
        return ""


def release_locked_maneuver(drv) -> None:
    """Atomically clear busy_maneuver and active maneuver sequence under lock."""
    with _cancel_seq_lock(drv):
        drv.busy_maneuver = None
        drv._active_maneuver_seq = None


def claim_auto_cal_maneuver(drv) -> bool:
    """Atomically claim auto_cal maneuver if no active or pending maneuver exists."""
    with _cancel_seq_lock(drv):
        if _maneuver_busy_name(drv):
            return False
        drv.busy_maneuver = "auto_cal"
        drv._active_maneuver_seq = int(getattr(drv, "_stop_cancel_seq", 0))
        if (ev := getattr(drv, "goal_cancel_ev", None)) is not None:
            ev.clear()
        return True


def read_stop_cancel_seq(drv) -> int:
    """Read current cancel sequence under the driver's cancel-sequence lock."""
    with _cancel_seq_lock(drv):
        return int(getattr(drv, "_stop_cancel_seq", 0))


def seq_cancelled(drv, pre_stop_seq) -> bool:
    """Return True when a sequenced cancel check observes a changed stop/cancel sequence."""
    return pre_stop_seq is not None and read_stop_cancel_seq(drv) != pre_stop_seq


def claim_goal_start(drv, pre_stop_seq: int) -> tuple:
    """Atomically verify no maneuver is active/pending and cancel seq matches; clear cancel event."""
    with _cancel_seq_lock(drv):
        if (bm := _maneuver_busy_name(drv)):
            return "busy", f"Robot busy ({bm})"
        if int(getattr(drv, "_stop_cancel_seq", 0)) != pre_stop_seq:
            return "cancelled", "Cancelled by stop"
        if (ev := getattr(drv, "goal_cancel_ev", None)) is not None:
            ev.clear()
        return "", ""


def check_and_clear_goal_cancel(drv, pre_stop_seq: int) -> bool:
    """Clear goal_cancel_ev atomically if idle and cancel sequence matches pre_stop_seq."""
    return claim_goal_start(drv, pre_stop_seq)[0] == ""


def goal_reject_status(kind: str, aborted: int, canceled: int) -> int:
    """Map goal rejection kind ('busy' vs 'cancelled') to GoalStatus code."""
    return aborted if kind == "busy" else canceled


def _prev_goal_alive(drv) -> bool:
    t_prev = getattr(drv, "goal_thread", None)
    return bool(t_prev and t_prev.is_alive())


def _set_cancel_ev_if_any(drv) -> None:
    if (ev := getattr(drv, "goal_cancel_ev", None)) is not None:
        ev.set()


def _begin_prev_goal_cancel_locked(drv, pre_seq: int) -> tuple:
    with _cancel_seq_lock(drv):
        if (bm := _maneuver_busy_name(drv)):
            return "busy", f"Robot busy ({bm})", False
        if int(getattr(drv, "_stop_cancel_seq", 0)) != pre_seq:
            return "cancelled", "Cancelled by stop", False
        if not _prev_goal_alive(drv):
            return "", "", False
        _set_cancel_ev_if_any(drv)
        return "", "", True


def _call_stop_motion_if_idle(drv) -> bool:
    if maneuver_busy_name(drv):
        return False
    if hasattr(drv, "_stop_motion_for_cancel"):
        drv._stop_motion_for_cancel()
    return True


def _stop_prev_goal_motion_if_no_ctrl(drv) -> bool:
    if (clk := getattr(drv, "ctrl_lock", None)) is None:
        return _call_stop_motion_if_idle(drv)
    if not clk.acquire(blocking=False):
        return False
    try:
        return _call_stop_motion_if_idle(drv)
    finally:
        clk.release()


def cancel_prev_goal_for_nav(drv, pre_seq: int) -> tuple:
    """Cancel a prior goal thread without disturbing an active or pending maneuver."""
    kind, msg, live = _begin_prev_goal_cancel_locked(drv, pre_seq)
    if not live:
        return kind, msg
    _notify(drv)
    drv.active_nav_path = []
    if not _stop_prev_goal_motion_if_no_ctrl(drv):
        return "busy", f"Robot busy ({maneuver_busy_name(drv) or 'maneuver'})"
    if hasattr(drv, "_join_other_goal_thread"):
        drv._join_other_goal_thread()
    return "", ""


def exec_undock_locked(drv, res, pre_seq: int):
    """Run ROS 2 or ESP32 undock move while holding ctrl_lock and release maneuver state."""
    from driver.dock_controller_helpers import maybe_ros2_undock, undock_abort_reason
    if (reason := undock_abort_reason(drv) or activate_locked_maneuver(drv, "undock", pre_seq)):
        res.success, res.message = False, reason
        return res
    try:
        if not maybe_ros2_undock(drv, res):
            res.success, res.message = drv._run_undock_move()
    except Exception as exc:
        drv.last_error = str(exc)
        res.success, res.message = False, f"Undock error: {exc}"
    finally:
        release_locked_maneuver(drv)
    return res


def ext_dock_power_active(drv) -> bool:
    """Return True when external dock power or charger voltage is present."""
    return int(getattr(drv, "ext_pwr", 0) or 0) != 0 or float(getattr(drv, "vext_v", 0.0) or 0.0) >= 10.0


def _dock_cancel_or_seq(drv, pre_stop_seq) -> bool:
    ev = getattr(drv, "goal_cancel_ev", None)
    return bool((ev is not None and ev.is_set()) or seq_cancelled(drv, pre_stop_seq))


def clear_goal_cancel_for_seq(drv, pre_stop_seq) -> bool:
    """Verify cancel sequence matches and cancel event is unset when sequenced; else clear unconditionally."""
    ev = getattr(drv, "goal_cancel_ev", None)
    if pre_stop_seq is None:
        if ev is not None: ev.clear()
        return True
    with _cancel_seq_lock(drv):
        return int(getattr(drv, "_stop_cancel_seq", 0)) == pre_stop_seq and not (ev is not None and ev.is_set())


def dock_seq_aborted(drv, pre_stop_seq) -> bool:
    """Return True if dock sequence lost engagement, hit hazard, docked on power, cancelled, or saw seq bump."""
    from driver.dock_controller_helpers import dock_hazard_active
    return bool(not getattr(drv, "engaged", False) or dock_hazard_active(drv) or ext_dock_power_active(drv) or _dock_cancel_or_seq(drv, pre_stop_seq))


def dock_servo_alive(drv) -> bool:
    """Return True while dock servo remains engaged, connected, hazard-free, and uncancelled by seq/event."""
    from driver.dock_controller_helpers import dock_hazard_active
    if not (getattr(drv, "engaged", False) and getattr(drv, "sock", None)) or dock_hazard_active(drv):
        return False
    return not _dock_cancel_or_seq(drv, getattr(drv, "_active_maneuver_seq", None))


def ros2_dock_already_powered(owner, res) -> bool:
    """Short-circuit ROS 2 dock Trigger calls when already seated on external dock power."""
    ep = int(getattr(owner, "ext_pwr", 0) or 0)
    vv = float(getattr(owner, "vext_v", 0.0) or 0.0)
    if ep != 1 and vv < 10.0:
        return False
    owner.dock_result = "DOCKED"
    res.success, res.message = True, f"Already docked (ext_pwr={ep}, vext={vv:.2f}V)"
    return True


def build_follow_path_msg(pose_cls, pts: list, yaw: float, has_yaw: bool):
    from nav_msgs.msg import Path
    path_msg = Path()
    path_msg.header.frame_id = "map"
    last_i = len(pts) - 1
    for i, pt in enumerate(pts):
        ps = pose_cls()
        ps.header.frame_id = "map"
        ps.pose.position.x, ps.pose.position.y = float(pt[0]), float(pt[1])
        if has_yaw and i == last_i:
            ps.pose.orientation.z, ps.pose.orientation.w = math.sin(yaw * 0.5), math.cos(yaw * 0.5)
        path_msg.poses.append(ps)
    return path_msg


def _safe_future_status(fut):
    try:
        return getattr(fut.result(), "status", None)
    except Exception:
        return None


def _notify(owner) -> None:
    if hasattr(owner, "_notify_motion"):
        owner._notify_motion()


def _cancel_stale_future(fut) -> None:
    try:
        gh = fut.result()
    except Exception:
        return
    if getattr(gh, "accepted", False) and hasattr(gh, "cancel_goal_async"):
        try:
            gh.cancel_goal_async()
        except Exception:
            pass


def apply_follow_path_result(owner, gen: int, fut, status_succeeded: int):
    if gen != int(getattr(owner, "_fp_gen", 0)):
        return
    status = _safe_future_status(fut)
    if status == status_succeeded:
        owner.reached_ev.set()
    else:
        owner.stalled_ev.set()
    owner._follow_path_handle = None
    _notify(owner)


def apply_follow_path_goal(owner, gen: int, fut, result_cb):
    if gen != int(getattr(owner, "_fp_gen", 0)):
        _cancel_stale_future(fut)
        return
    try:
        gh = fut.result()
    except Exception:
        owner.stalled_ev.set()
        _notify(owner)
        return
    if not getattr(gh, "accepted", False):
        owner.stalled_ev.set()
        _notify(owner)
        return
    owner._follow_path_handle = gh
    rfut = gh.get_result_async()
    if hasattr(rfut, "add_done_callback"):
        rfut.add_done_callback(lambda rf, g=gen: result_cb(g, rf))


def cancel_follow_path_handle(owner):
    owner._fp_gen = int(getattr(owner, "_fp_gen", 0)) + 1
    gh = getattr(owner, "_follow_path_handle", None)
    owner._follow_path_handle = None
    if gh is not None and hasattr(gh, "cancel_goal_async"):
        try:
            gh.cancel_goal_async()
        except Exception:
            pass
