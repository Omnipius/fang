# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Eco stationary-pause motor management and already-cleaned stripe arrival checks."""

import math
import time


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _plane_bounds(is_corner: bool) -> tuple:
    return (0.09, 0.025, 0.09, 40.0) if is_corner else (0.24, 0.04, 0.16, 50.0)


def _yaw_within_plane(pth: float, goal_yaw: float, max_ang: float) -> bool:
    return abs(_wrap_angle(float(pth) - float(goal_yaw))) <= math.radians(max_ang)


def _plane_proj_within(px: float, py: float, gx: float, gy: float, goal_yaw: float, max_along: float, max_lat: float) -> bool:
    fx, fy = math.cos(float(goal_yaw)), math.sin(float(goal_yaw))
    return ((gx - px) * fx + (gy - py) * fy) <= max_along and abs(-(gx - px) * fy + (gy - py) * fx) <= max_lat


def _crossed_end_plane(px: float, py: float, pth, gx: float, gy: float, goal_yaw, dist_goal: float, is_corner: bool) -> bool:
    if goal_yaw is None or pth is None: return False
    max_d, max_along, max_lat, max_ang = _plane_bounds(is_corner)
    if dist_goal > max_d or not _yaw_within_plane(pth, goal_yaw, max_ang): return False
    return _plane_proj_within(px, py, gx, gy, goal_yaw, max_along, max_lat)


def _segment_brush_cleaned(tracker, px: float, py: float, gx: float, gy: float, min_ratio: float, goal_yaw=None) -> bool:
    if tracker is None:
        return False
    if hasattr(tracker, "brush_sweep_already_cleaned"):
        return bool(tracker.brush_sweep_already_cleaned(px, py, gx, gy, yaw=goal_yaw, min_ratio=min_ratio))
    if hasattr(tracker, "is_short_segment_cleaned"):
        return bool(tracker.is_short_segment_cleaned(px, py, gx, gy, min_ratio=min_ratio))
    return False


def _goal_seg_covered(tracker, px: float, py: float, gx: float, gy: float, dist_goal: float, max_d: float = 0.22, min_ratio: float = 0.95, goal_yaw=None) -> bool:
    return bool(dist_goal <= max_d and _segment_brush_cleaned(tracker, px, py, gx, gy, min_ratio, goal_yaw=goal_yaw))


def _valid_goal_pose(pose, goal_xy) -> bool:
    return bool(pose) and len(pose) >= 2 and goal_xy is not None


def _wp_xy(wp):
    return (float(wp["x"]), float(wp["y"])) if (isinstance(wp, dict) and "x" in wp and "y" in wp) else None


def _passed_toward_next(px: float, py: float, wx: float, wy: float, next_drive_wp, d: float) -> bool:
    nxy = _wp_xy(next_drive_wp)
    if nxy is None or d > 0.45:
        return False
    nx, ny = nxy
    return math.hypot(px - nx, py - ny) < (math.hypot(wx - nx, wy - ny) - 0.03) and ((px - wx) * (nx - wx) + (py - wy) * (ny - wy)) > 0.0


def wp_already_passed_or_covered(pose_xy, wp, next_drive_wp, tracker, is_corner: bool = False) -> bool:
    """True when robot is already on/covered/past wp so issuing a drive goal would double back."""
    wxy = _wp_xy(wp)
    if not _valid_goal_pose(pose_xy, wxy):
        return False
    px, py = float(pose_xy[0]), float(pose_xy[1])
    wx, wy = wxy
    d = math.hypot(wx - px, wy - py)
    if is_corner:
        return d <= 0.08
    return d <= 0.06 or _goal_seg_covered(tracker, px, py, wx, wy, d, 0.24, 0.95) or _passed_toward_next(px, py, wx, wy, next_drive_wp, d)


def _non_corner_covered(tracker, px: float, py: float, gx: float, gy: float, dist_goal: float, goal_yaw=None) -> bool:
    return _goal_seg_covered(tracker, px, py, gx, gy, dist_goal, 0.22, 0.95, goal_yaw=goal_yaw)


def stripe_goal_already_covered(tracker, pose, goal_xy, goal_yaw=None, is_corner: bool = False) -> bool:
    """True when robot is close to a clean/edge goal that is already covered or crossed."""
    if not _valid_goal_pose(pose, goal_xy): return False
    px, py, gx, gy = float(pose[0]), float(pose[1]), float(goal_xy[0]), float(goal_xy[1])
    pth, dist_goal = (float(pose[2]) if len(pose) >= 3 else None), math.hypot(gx - px, gy - py)
    if (not is_corner) and _non_corner_covered(tracker, px, py, gx, gy, dist_goal, goal_yaw=goal_yaw): return True
    return _crossed_end_plane(px, py, pth, gx, gy, goal_yaw, dist_goal, is_corner)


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


def _ahead_clean_on_resume(tracker, pose, goal_xy) -> bool:
    if tracker is None or not (pose and len(pose) >= 3):
        return False
    return bool(tracker.is_brush_ahead_cleaned(float(pose[0]), float(pose[1]), float(pose[2]), lookahead_m=0.55, goal_xy=goal_xy))


def _rearm_after_pause(runner, pose, tracker, vacuum: bool, brush: bool, goal_xy):
    runner._eco_paused_stationary = False
    if runner._motors_desired_on:
        return
    if not _ahead_clean_on_resume(tracker, pose, goal_xy):
        runner._set_clean_motors(True, vacuum, brush, reason="resumed motion")


def _moved_since_anchor(pose, runner) -> tuple:
    if not (pose and len(pose) >= 2):
        return 0.0, 0.0
    return _pose_deltas(pose, getattr(runner, "_stationary_pause_xy", None), getattr(runner, "_stationary_pause_yaw", None))


def _is_moving(s: dict, pose, runner, v_lim: float, w_lim: float, d_lim: float, a_lim: float) -> bool:
    vx, vth = _vel_pair(s)
    moved, turned = _moved_since_anchor(pose, runner)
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


def _update_active_pause_eco(runner, s: dict, pose, tracker, vacuum: bool, brush: bool, goal_xy):
    if getattr(runner, "_eco_paused_stationary", False):
        _handle_paused_state(runner, s, pose, tracker, vacuum, brush, goal_xy)
    elif _is_moving(s, pose, runner, 0.015, 0.03, 0.03, 0.08):
        _record_anchor(runner, pose, 0.0)
    else:
        _update_idle_pause_timer(runner, pose, vacuum, brush)


def update_stationary_pause_eco(runner, s: dict, pose, tracker, allow_eco: bool, vacuum: bool, brush: bool, goal_xy):
    """Spin down motors after >=5s truly stationary wait; keep anchor fixed until motion resumes."""
    if not allow_eco or not (vacuum or brush):
        return
    _update_active_pause_eco(runner, s, pose, tracker, vacuum, brush, goal_xy)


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


def _rearm_for_uncleaned(runner, vacuum: bool, brush: bool):
    runner._reset_cleaned_streak()
    if not runner._motors_desired_on:
        runner._set_clean_motors(True, vacuum, brush, reason="approaching uncleaned floor")


def update_eco_motors(runner, tracker, px: float, py: float, pth: float, goal_xy, vacuum: bool, brush: bool, chain_wps: list = None):
    """Toggle eco motors off over long cleaned stretches and back on before uncleaned floor."""
    if getattr(runner, "_eco_paused_stationary", False):
        return
    if not _ahead_cleaned_for_chain(tracker, px, py, pth, goal_xy, chain_wps):
        _rearm_for_uncleaned(runner, vacuum, brush)
        return
    if runner._motors_desired_on:
        _check_eco_turn_off(runner, tracker, px, py, pth, goal_xy, vacuum, brush)


def rpc_call_ok(res) -> bool:
    return not (isinstance(res, dict) and res.get("success") is False)


def _live_status_fresh(mgr) -> dict:
    fn = getattr(mgr, "get_live_state", None)
    if not callable(fn):
        return {}
    try:
        res = fn(force=True)
    except TypeError:
        res = fn()
    return res.get("status", {}) if isinstance(res, dict) else {}


def _vac_motor_start(runner, cur: dict, vacuum: bool, force: bool) -> tuple:
    if not (vacuum and (force or int(cur.get("vac_rpm", 0) or 0) < 300)):
        return True, False
    ok = rpc_call_ok(runner.mgr.call_driver("POST", "/internal/vacuum_on", timeout=8.0))
    return ok, ok


def ensure_clean_motors_ok(runner, vacuum: bool, brush: bool, force: bool = False, is_rearm: bool = False) -> bool:
    from web.config import status_hazard_active
    cur = _live_status_fresh(runner.mgr)
    if status_hazard_active(cur):
        return False
    vac_ok, vac_started = _vac_motor_start(runner, cur, vacuum, force)
    if not vac_ok:
        return False
    if runner._ensure_brush_motor(cur, brush, force, is_rearm=is_rearm):
        return True
    if vac_started:
        runner.mgr.call_driver("POST", "/internal/vacuum_off", timeout=5.0)
    return False
