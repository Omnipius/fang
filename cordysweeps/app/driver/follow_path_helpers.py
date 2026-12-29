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


def bump_stop_cancel_seq(drv) -> int:
    """Atomically increment cancel sequence and set goal_cancel_ev if present."""
    with _cancel_seq_lock(drv):
        seq = int(getattr(drv, "_stop_cancel_seq", 0)) + 1
        drv._stop_cancel_seq = seq
        if (ev := getattr(drv, "goal_cancel_ev", None)) is not None:
            ev.set()
        return seq


def snapshot_and_cancel_goal(drv) -> int:
    """Snapshot cancel sequence under lock, then cancel any active goal outside lock."""
    with _cancel_seq_lock(drv):
        seq = int(getattr(drv, "_stop_cancel_seq", 0))
    if hasattr(drv, "cancel_active_goal"):
        drv.cancel_active_goal()
    return seq


def activate_locked_maneuver(drv, maneuver: str, pre_stop_seq: int) -> str:
    """Atomically verify cancel sequence unchanged, set busy_maneuver, and clear cancel event."""
    with _cancel_seq_lock(drv):
        if int(getattr(drv, "_stop_cancel_seq", 0)) != pre_stop_seq:
            return "Cancelled by stop"
        drv.busy_maneuver = maneuver
        if (ev := getattr(drv, "goal_cancel_ev", None)) is not None:
            ev.clear()
        return ""


def read_stop_cancel_seq(drv) -> int:
    """Read current cancel sequence under the driver's cancel-sequence lock."""
    with _cancel_seq_lock(drv):
        return int(getattr(drv, "_stop_cancel_seq", 0))


def seq_cancelled(drv, pre_stop_seq) -> bool:
    """Return True when a sequenced cancel check observes a changed stop/cancel sequence."""
    return pre_stop_seq is not None and read_stop_cancel_seq(drv) != pre_stop_seq


def check_and_clear_goal_cancel(drv, pre_stop_seq: int) -> bool:
    """Clear goal_cancel_ev atomically if idle and cancel sequence matches pre_stop_seq."""
    with _cancel_seq_lock(drv):
        if getattr(drv, "busy_maneuver", None) or int(getattr(drv, "_stop_cancel_seq", 0)) != pre_stop_seq:
            return False
        if (ev := getattr(drv, "goal_cancel_ev", None)) is not None:
            ev.clear()
        return True


def clear_goal_cancel_for_seq(drv, pre_stop_seq) -> bool:
    """Verify cancel sequence matches and cancel event is unset when sequenced; else clear unconditionally."""
    ev = getattr(drv, "goal_cancel_ev", None)
    if pre_stop_seq is None:
        if ev is not None: ev.clear()
        return True
    with _cancel_seq_lock(drv):
        return int(getattr(drv, "_stop_cancel_seq", 0)) == pre_stop_seq and not (ev is not None and ev.is_set())


def dock_seq_aborted(drv, pre_stop_seq) -> bool:
    """Return True if dock sequence lost engagement, hit hazard, cancelled, or saw seq bump."""
    from driver.dock_controller_helpers import dock_hazard_active
    ev = getattr(drv, "goal_cancel_ev", None)
    return bool(not getattr(drv, "engaged", False) or dock_hazard_active(drv) or (ev is not None and ev.is_set()) or seq_cancelled(drv, pre_stop_seq))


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
