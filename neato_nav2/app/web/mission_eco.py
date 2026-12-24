# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Eco stationary-pause motor management and already-cleaned stripe arrival checks."""

import math
import time


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _crossed_stripe_end_plane(px: float, py: float, pth, gx: float, gy: float, goal_yaw) -> bool:
    if goal_yaw is None or pth is None:
        return False
    if abs(_wrap_angle(float(pth) - float(goal_yaw))) > math.radians(35.0):
        return False
    fx, fy = math.cos(float(goal_yaw)), math.sin(float(goal_yaw))
    along_rem = (gx - px) * fx + (gy - py) * fy
    lat_err = abs(-(gx - px) * fy + (gy - py) * fx)
    return along_rem <= 0.02 and lat_err <= 0.09


def _goal_seg_covered(tracker, px: float, py: float, gx: float, gy: float, dist_goal: float) -> bool:
    return bool(dist_goal <= 0.14 and hasattr(tracker, "is_short_segment_cleaned") and tracker.is_short_segment_cleaned(px, py, gx, gy, min_ratio=0.90))


def _valid_goal_pose(tracker, pose, goal_xy) -> bool:
    return tracker is not None and bool(pose) and len(pose) >= 2 and goal_xy is not None


def stripe_goal_already_covered(tracker, pose, goal_xy, goal_yaw=None) -> bool:
    """True when robot is close to a clean-stripe goal that is already covered or crossed."""
    if not _valid_goal_pose(tracker, pose, goal_xy):
        return False
    px, py, gx, gy = float(pose[0]), float(pose[1]), float(goal_xy[0]), float(goal_xy[1])
    pth = float(pose[2]) if len(pose) >= 3 else None
    dist_goal = math.hypot(gx - px, gy - py)
    return _goal_seg_covered(tracker, px, py, gx, gy, dist_goal) or (dist_goal <= 0.15 and _crossed_stripe_end_plane(px, py, pth, gx, gy, goal_yaw))


def pause_motors_for_replan(runner, rs: dict):
    """Safely spin down cleaning motors before a mid-zone replan without inflating eco stats."""
    if not (getattr(runner, "_motors_desired_on", False) and hasattr(runner, "_set_clean_motors")):
        return
    if "vacuum" in rs and "brush" in rs:
        runner._set_clean_motors(False, rs["vacuum"], rs["brush"], reason="mid-zone replan", force=True, count_eco=False)


def reset_stationary_pause_state(runner):
    """Clear stationary-pause tracking anchors and flag."""
    runner._eco_paused_stationary = False
    runner._stationary_pause_since = 0.0
    runner._stationary_pause_xy = None
    runner._stationary_pause_yaw = None


def _vel_pair(s: dict) -> tuple:
    st = s or {}
    return abs(float(st.get("vx") or 0.0)), abs(float(st.get("vth") or 0.0))


def _pose_deltas(pose, anchor_xy, anchor_yaw) -> tuple:
    px, py = float(pose[0]), float(pose[1])
    pth = float(pose[2]) if len(pose) >= 3 else 0.0
    moved = math.hypot(px - anchor_xy[0], py - anchor_xy[1]) if anchor_xy is not None else 0.0
    turned = abs(_wrap_angle(pth - anchor_yaw)) if anchor_yaw is not None else 0.0
    return moved, turned


def _record_anchor(runner, pose, since: float):
    has_xy = bool(pose and len(pose) >= 2)
    runner._stationary_pause_since = since
    runner._stationary_pause_xy = (float(pose[0]), float(pose[1])) if has_xy else None
    runner._stationary_pause_yaw = float(pose[2]) if (pose and len(pose) >= 3) else None


def _rearm_after_pause(runner, pose, tracker, vacuum: bool, brush: bool, goal_xy):
    runner._eco_paused_stationary = False
    if runner._motors_desired_on:
        return
    ahead_clean = (
        tracker is not None and bool(pose and len(pose) >= 3)
        and tracker.is_brush_ahead_cleaned(float(pose[0]), float(pose[1]), float(pose[2]), lookahead_m=0.55, goal_xy=goal_xy)
    )
    if not ahead_clean:
        runner._set_clean_motors(True, vacuum, brush, reason="resumed motion")


def _is_moving(s: dict, pose, runner, v_lim: float, w_lim: float, d_lim: float, a_lim: float) -> bool:
    vx, vth = _vel_pair(s)
    moved, turned = _pose_deltas(pose, getattr(runner, "_stationary_pause_xy", None), getattr(runner, "_stationary_pause_yaw", None)) if (pose and len(pose) >= 2) else (0.0, 0.0)
    return vx > v_lim or vth > w_lim or moved >= d_lim or turned >= a_lim


def _handle_paused_state(runner, s: dict, pose, tracker, vacuum: bool, brush: bool, goal_xy):
    if _is_moving(s, pose, runner, 0.025, 0.05, 0.05, 0.12):
        _record_anchor(runner, pose, 0.0)
        _rearm_after_pause(runner, pose, tracker, vacuum, brush, goal_xy)


def _update_idle_pause_timer(runner, pose, vacuum: bool, brush: bool):
    since, now = float(getattr(runner, "_stationary_pause_since", 0.0) or 0.0), time.monotonic()
    if since <= 0.0:
        _record_anchor(runner, pose, now)
    elif runner._motors_desired_on and (now - since) >= 5.0:
        runner._eco_paused_stationary = True
        runner._set_clean_motors(False, vacuum, brush, reason="stationary pause", force=True)


def update_stationary_pause_eco(runner, s: dict, pose, tracker, allow_eco: bool, vacuum: bool, brush: bool, goal_xy):
    """Spin down motors after >=5s truly stationary wait; keep anchor fixed until motion resumes."""
    if not allow_eco or not (vacuum or brush):
        return
    if getattr(runner, "_eco_paused_stationary", False):
        _handle_paused_state(runner, s, pose, tracker, vacuum, brush, goal_xy)
    elif _is_moving(s, pose, runner, 0.015, 0.03, 0.03, 0.08):
        _record_anchor(runner, pose, 0.0)
    else:
        _update_idle_pause_timer(runner, pose, vacuum, brush)


def _eco_streak_ready(runner, px: float, py: float, now_m: float) -> bool:
    return (now_m - runner._cleaned_streak_ts) >= 4.0 and math.hypot(px - runner._cleaned_streak_xy[0], py - runner._cleaned_streak_xy[1]) >= 0.50


def _long_cleaned_span(tracker, px: float, py: float, pth: float, goal_xy) -> bool:
    dist_goal = math.hypot(goal_xy[0] - px, goal_xy[1] - py) if goal_xy else 9.9
    if dist_goal < 1.60:
        return False
    return tracker.cleaned_run_ahead_m(px, py, pth, max_m=2.0, goal_xy=goal_xy) >= 1.60


def _check_eco_turn_off(runner, tracker, px: float, py: float, pth: float, goal_xy, vacuum: bool, brush: bool):
    if not _long_cleaned_span(tracker, px, py, pth, goal_xy):
        runner._reset_cleaned_streak()
        return
    now_m = time.monotonic()
    if runner._cleaned_streak_ts <= 0.0 or runner._cleaned_streak_xy is None:
        runner._cleaned_streak_ts, runner._cleaned_streak_xy = now_m, (px, py)
    elif _eco_streak_ready(runner, px, py, now_m):
        runner._set_clean_motors(False, vacuum, brush, reason="traversing already-cleaned floor")


def _ahead_cleaned_for_chain(tracker, px: float, py: float, pth: float, goal_xy, chain_wps: list) -> bool:
    ahead = tracker.is_brush_ahead_cleaned(px, py, pth, lookahead_m=0.55, goal_xy=goal_xy)
    if not (ahead and chain_wps and len(chain_wps) > 1):
        return ahead
    return all(tracker.is_segment_cleaned(float(a["x"]), float(a["y"]), float(b["x"]), float(b["y"])) for a, b in zip(chain_wps[:-1], chain_wps[1:]))


def update_eco_motors(runner, tracker, px: float, py: float, pth: float, goal_xy, vacuum: bool, brush: bool, chain_wps: list = None):
    """Toggle eco motors off over long cleaned stretches and back on before uncleaned floor."""
    if getattr(runner, "_eco_paused_stationary", False):
        return
    if not _ahead_cleaned_for_chain(tracker, px, py, pth, goal_xy, chain_wps):
        runner._reset_cleaned_streak()
        if not runner._motors_desired_on:
            runner._set_clean_motors(True, vacuum, brush, reason="approaching uncleaned floor")
        return
    if runner._motors_desired_on:
        _check_eco_turn_off(runner, tracker, px, py, pth, goal_xy, vacuum, brush)
