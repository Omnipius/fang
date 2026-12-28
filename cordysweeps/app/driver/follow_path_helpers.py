# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat CC<=5 helpers for FollowPath dispatch, completion callbacks, and cancellation."""

import math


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
