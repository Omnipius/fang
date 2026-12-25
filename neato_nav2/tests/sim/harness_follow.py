# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Goal-following loop, bumper recovery, and proactive replanning helpers for SITL harness."""

import math

from .config import ensure_ros_stubs

ensure_ros_stubs()
from coverage_planner import _wrap_angle  # noqa: E402


def _reset_esp_goal_state(harness, profile: str):
    harness.drv.motion_profile = profile
    harness.esp.motion_profile = profile
    harness.esp.prev_edge_gap_m = -1.0
    harness.esp.edge_psi_trim = 0.0
    harness.esp.edge_graze_cushion_m = 0.0
    harness.esp.side_graze_until_s = 0.0
    harness.esp.side_graze_count = 0
    harness.esp.edge_hold_rem_m = 0.0
    harness.esp.rotating_in_place = False


def _front_min_range(ranges: list) -> float:
    front_vals = [ranges[d % 360] for d in range(-18, 19) if 0.14 < ranges[d % 360] < 4.5]
    return min(front_vals) if front_vals else 9.9


def _turn_from_wall(into_wall: float, base_min: float, max_rad: float, sign: float) -> float:
    return sign * max(base_min, min(max_rad, into_wall + base_min))


def _front_corner_yaw(bmask: int, eff_rel_yaw: float) -> tuple:
    left_hit = bool(bmask & 12) and not (bmask & 3)
    into_wall = max(0.0, -eff_rel_yaw if left_hit else eff_rel_yaw)
    return into_wall, _turn_from_wall(into_wall, math.radians(6.0), math.radians(16.0), 1.0 if left_hit else -1.0)


def _side_bumper_yaw(bmask: int, eff_rel_yaw: float, bl: dict) -> tuple:
    side_min = math.radians(5.0 if bl["protrusion"] else 3.0)
    right_hit = bmask == 8
    into_wall = max(0.0, -eff_rel_yaw if right_hit else eff_rel_yaw)
    return into_wall, _turn_from_wall(into_wall, side_min, math.radians(12.0), 1.0 if right_hit else -1.0)


def _compute_corner_or_side_yaw(bmask: int, is_front_corner: bool, eff_rel_yaw: float, bl: dict) -> tuple:
    if is_front_corner:
        return _front_corner_yaw(bmask, eff_rel_yaw)
    return _side_bumper_yaw(bmask, eff_rel_yaw, bl)


def _front_corner_back_m(into_wall: float, bl: dict) -> float:
    if bl["has_wall"] and not bl["protrusion"]:
        raw_back = 0.040 if into_wall > 0.12 else 0.025
    else:
        raw_back = 0.050 if into_wall > 0.12 else 0.035
    return -min(raw_back, bl["max_safe_back_m"])


def _corner_or_side_back_m(is_front_corner: bool, into_wall: float, bl: dict, consec_coll: int) -> float:
    if is_front_corner:
        return _front_corner_back_m(into_wall, bl)
    if consec_coll >= 2:
        return -min(0.025, bl["max_safe_back_m"])
    return 0.0


def _eff_rel_wall_yaw(harness, bl: dict, line_start, goal_xy) -> float:
    if bl["has_wall"]:
        return bl["wall_angle_rad"]
    if line_start and math.hypot(goal_xy[0] - line_start[0], goal_xy[1] - line_start[1]) > 0.05:
        seg_yaw = math.atan2(goal_xy[1] - line_start[1], goal_xy[0] - line_start[0])
        return _wrap_angle(harness.drv.amcl_pose[2] - seg_yaw)
    return 0.0


def _corner_replan_path(harness, dyaw: float, is_front_corner: bool, bl: dict, st: dict) -> list:
    if not st["line_start"]:
        return []
    hold_m, lat_mag = _corner_hold_params(is_front_corner, bl, st["consec_coll"])
    lat_m = (lat_mag if dyaw > 0.0 else -lat_mag) if lat_mag > 0.0 else 0.0
    return harness.drv._build_stripe_line_path(st["line_start"], st["goal_xy"], hold_offset_m=hold_m, lateral_shift_m=lat_m)


def _react_corner_or_side(harness, bmask: int, is_front_corner: bool, bl: dict, st: dict) -> list:
    eff_rel_yaw = _eff_rel_wall_yaw(harness, bl, st["line_start"], st["goal_xy"])
    into_wall, dyaw = _compute_corner_or_side_yaw(bmask, is_front_corner, eff_rel_yaw, bl)
    back_m = _corner_or_side_back_m(is_front_corner, into_wall, bl, st["consec_coll"])
    if abs(back_m) >= 0.010:
        harness.move_linear(back_m, 0.06, st["phase"], st["zid"], st["planned_seg"], active_clean=st["active_clean"])
    harness.rotate_rel(dyaw, st["phase"], st["zid"], st["planned_seg"], active_clean=st["active_clean"])
    harness._deliver_scan_and_localize(force=True, save_env=True)
    return _corner_replan_path(harness, dyaw, is_front_corner, bl, st)


def _hold_pair(consec_coll: int, first: tuple, later: tuple) -> tuple:
    return first if consec_coll == 1 else later


def _corner_hold_params(is_front_corner: bool, bl: dict, consec_coll: int) -> tuple:
    if not is_front_corner:
        return 0.0, 0.0
    if bl["has_wall"] and not bl["protrusion"]:
        return _hold_pair(consec_coll, (0.25, 0.025), (0.35, 0.045))
    return _hold_pair(consec_coll, (0.35, 0.045), (0.50, 0.075))


def _can_corner_react(harness, is_front_corner: bool, is_pure_side: bool, bl: dict, consec_coll: int) -> bool:
    if not (is_front_corner or is_pure_side) or consec_coll > 2:
        return False
    return bl["front_min"] > (harness.cfg.turret_to_front_m + 0.06)


def _bumper_replan(harness, bmask: int, bl: dict, st: dict) -> list:
    is_front_corner = bool(bmask & 6) and ((bmask & 6) != 6)
    if _can_corner_react(harness, is_front_corner, bmask in (1, 8), bl, st["consec_coll"]):
        return _react_corner_or_side(harness, bmask, is_front_corner, bl, st)
    back_m = -min(0.060, bl["max_safe_back_m"])
    if abs(back_m) >= 0.010:
        harness.move_linear(back_m, 0.06, st["phase"], st["zid"], st["planned_seg"], active_clean=st["active_clean"])
    harness._deliver_scan_and_localize(force=True, save_env=True)
    ax, ay = harness.drv.amcl_pose[0], harness.drv.amcl_pose[1]
    return harness.planner.compute_path(ax, ay, st["goal_xy"][0], st["goal_xy"][1])


def _is_near_goal_bump(harness, st: dict) -> bool:
    if st["profile"] not in ("clean", "edge") or st["has_yaw"]:
        return False
    d_goal = math.hypot(st["goal_xy"][0] - harness.drv.amcl_pose[0], st["goal_xy"][1] - harness.drv.amcl_pose[1])
    if d_goal < 0.14:
        return True
    return d_goal < 0.35 and _front_min_range(harness.drv.last_ranges) <= (harness.cfg.turret_to_front_m + 0.08)


def _bump_consec_count(harness, st: dict):
    ax, ay = harness.drv.amcl_pose[0], harness.drv.amcl_pose[1]
    near_last = math.hypot(ax - st["last_evt_xy"][0], ay - st["last_evt_xy"][1]) < 0.35
    st["consec_coll"] = (st["consec_coll"] + 1) if near_last else 1
    st["last_evt_xy"] = (ax, ay)


def _handle_bumper_event(harness, bmask: int, st: dict) -> tuple:
    """Returns (action, new_pts) where action is 'continue', 'break', or 'keep'."""
    harness._last_bump_t = harness.plant.t_s
    st["bumper_recoveries"] += 1
    harness.bumper_events.append({
        "t": round(harness.plant.t_s, 1), "x": round(harness.plant.true_x, 3), "y": round(harness.plant.true_y, 3),
        "mask": bmask, "phase": st["phase"], "zone": st["zid"],
    })
    if _is_near_goal_bump(harness, st):
        harness.move_linear(-0.025, 0.05, st["phase"], st["zid"], st["planned_seg"], active_clean=st["active_clean"])
        return "break", st["pts"]
    if st["bumper_recoveries"] > 5:
        return "break", st["pts"]
    _bump_consec_count(harness, st)
    bl = harness.drv._analyze_bumper_lidar(harness.drv.last_ranges, bmask)
    harness.drv._record_bumper_obstacle(bmask, confirmed=(st["consec_coll"] >= 2))
    pts2 = _bumper_replan(harness, bmask, bl, st)
    if pts2:
        st["last_replan_t"] = harness.plant.t_s
        st["proactive_blk_streak"] = 0
        return "continue", pts2
    return "continue", st["pts"]


def _proactive_scan_due(harness, st: dict, d_goal_now: float) -> bool:
    return (
        harness.drv._last_scan_seq > st["last_scan_seq"]
        and (harness.plant.t_s - harness._last_proactive_t) >= 0.45
        and (harness.plant.t_s - st["last_replan_t"]) > 2.5
        and d_goal_now > 0.28
    )


def _proactive_triggered(harness, blocked: bool, blk_d: float, n_hits: int, streak: int) -> bool:
    if not blocked:
        return False
    return bool(harness.cfg.driver_legacy_proactive or streak >= 2 or (blk_d <= 0.65 and n_hits >= 5))


def _polyline_len(pts: list) -> float:
    return sum(math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]) for i in range(1, len(pts)))


def _proactive_accept(harness, pts_old: list, pts_new: list, profile: str) -> bool:
    if len(pts_new) < 2:
        return False
    if profile == "edge":
        ax, ay = harness.drv.amcl_pose[0], harness.drv.amcl_pose[1]
        return bool(harness.drv._edge_detour_acceptable(pts_new, (ax, ay), pts_old[-1], pts_old[0]))
    old_len = _polyline_len(pts_old)
    return old_len <= 0.05 or _polyline_len(pts_new) <= max(old_len * 3.0 + 1.0, 2.5)


def _record_proactive_replan(harness, st: dict, blk_d: float, n_hits: int, pts2: list) -> tuple:
    harness.proactive_replans.append({
        "t": round(harness.plant.t_s, 1), "x": round(harness.plant.true_x, 3), "y": round(harness.plant.true_y, 3),
        "blk_d": round(blk_d, 2), "n_hits": n_hits, "phase": st["phase"], "zone": st["zid"],
    })
    st["last_replan_t"], st["proactive_blk_streak"] = harness.plant.t_s, 0
    return "continue", pts2


def _proactive_lookahead(harness, profile: str) -> float:
    return 1.65 if (harness.cfg.driver_legacy_proactive or profile != "edge") else 1.35


def _proactive_reject_action(d_goal_now: float, profile: str) -> str:
    return "break" if (d_goal_now < 1.15 and profile in ("clean", "edge")) else "keep"


def _eval_proactive_replan(harness, st: dict, d_goal_now: float) -> tuple:
    pts2 = harness.planner.compute_path(harness.drv.amcl_pose[0], harness.drv.amcl_pose[1], st["goal_xy"][0], st["goal_xy"][1])
    if pts2 and _proactive_accept(harness, st["pts"], pts2, st["profile"]):
        return _record_proactive_replan(harness, st, st["blk_d"], st["n_hits"], pts2)
    return _proactive_reject_action(d_goal_now, st["profile"]), st["pts"]


def _maybe_proactive_replan(harness, st: dict) -> tuple:
    d_goal_now = math.hypot(st["goal_xy"][0] - harness.drv.amcl_pose[0], st["goal_xy"][1] - harness.drv.amcl_pose[1])
    if not _proactive_scan_due(harness, st, d_goal_now):
        return "keep", st["pts"]
    st["last_scan_seq"], harness._last_proactive_t = harness.drv._last_scan_seq, harness.plant.t_s
    blocked, st["blk_d"], st["n_hits"] = harness._check_blocked(st["pts"], lookahead_m=_proactive_lookahead(harness, st["profile"]))
    st["proactive_blk_streak"] = (st["proactive_blk_streak"] + 1) if blocked else 0
    if not _proactive_triggered(harness, blocked, st["blk_d"], st["n_hits"], st["proactive_blk_streak"]):
        return "keep", st["pts"]
    return _eval_proactive_replan(harness, st, d_goal_now)


def _is_active_side_graze(harness, bmask: int) -> bool:
    return bmask in (1, 8) and harness.esp.side_graze_until_s > harness.plant.t_s


def _follow_react(harness, bmask: int, st: dict) -> tuple:
    if bmask != 0 and (harness.plant.t_s - harness._last_bump_t) > 1.0:
        return _handle_bumper_event(harness, bmask, st)
    return _maybe_proactive_replan(harness, st)


def _follow_tick(harness, st: dict, final_yaw: float, has_yaw: bool) -> bool:
    reached, vt, wt = harness.esp.compute_path_cmd(st["pts"], final_yaw, has_yaw)
    if reached:
        if has_yaw:
            harness.rotate_to(final_yaw, st["phase"], st["zid"], st["planned_seg"], active_clean=st["active_clean"])
        return True
    bmask = harness._step_and_record(vt, wt, st["phase"], st["zid"], st["planned_seg"], st["active_clean"])
    if _is_active_side_graze(harness, bmask):
        return False
    action, st["pts"] = _follow_react(harness, bmask, st)
    return action == "break"


def follow_goal(
    harness,
    goal_xy: tuple,
    final_yaw: float,
    has_yaw: bool,
    profile: str,
    phase: str,
    zid: str,
    planned_seg: tuple,
    line_start: tuple = None,
    active_clean: bool = True,
    via_points: list = None,
):
    """Execute one goal path with simulated bumper recoveries and proactive LIDAR replans."""
    _reset_esp_goal_state(harness, profile)
    st = {
        "pts": harness._build_initial_path(line_start, goal_xy, via_points=via_points),
        "goal_xy": goal_xy, "has_yaw": has_yaw, "profile": profile, "phase": phase, "zid": zid,
        "planned_seg": planned_seg, "line_start": line_start, "active_clean": active_clean,
        "last_scan_seq": harness.drv._last_scan_seq, "last_replan_t": harness.plant.t_s,
        "proactive_blk_streak": 0, "consec_coll": 0, "blk_d": 0.0, "n_hits": 0,
        "last_evt_xy": (harness.drv.amcl_pose[0], harness.drv.amcl_pose[1]), "bumper_recoveries": 0,
    }
    for _ in range(1200):
        if _follow_tick(harness, st, final_yaw, has_yaw):
            break
    harness.plant.vx = 0.0
    harness.plant.vth = 0.0
