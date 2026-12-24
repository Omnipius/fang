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


def _compute_corner_or_side_yaw(bmask: int, is_front_corner: bool, eff_rel_yaw: float, bl: dict) -> tuple:
    if is_front_corner:
        if (bmask & 12) and not (bmask & 3):
            into_wall = max(0.0, -eff_rel_yaw)
            return into_wall, max(math.radians(6.0), min(math.radians(16.0), into_wall + math.radians(6.0)))
        into_wall = max(0.0, eff_rel_yaw)
        return into_wall, -max(math.radians(6.0), min(math.radians(16.0), into_wall + math.radians(6.0)))
    side_min = math.radians(5.0 if bl["protrusion"] else 3.0)
    if bmask == 8:
        into_wall = max(0.0, -eff_rel_yaw)
        return into_wall, max(side_min, min(math.radians(12.0), into_wall + side_min))
    into_wall = max(0.0, eff_rel_yaw)
    return into_wall, -max(side_min, min(math.radians(12.0), into_wall + side_min))


def _corner_or_side_back_m(is_front_corner: bool, into_wall: float, bl: dict, consec_coll: int) -> float:
    if is_front_corner:
        if bl["has_wall"] and not bl["protrusion"]:
            raw_back = 0.040 if into_wall > 0.12 else 0.025
        else:
            raw_back = 0.050 if into_wall > 0.12 else 0.035
        return -min(raw_back, bl["max_safe_back_m"])
    if consec_coll >= 2:
        return -min(0.025, bl["max_safe_back_m"])
    return 0.0


def _react_corner_or_side(harness, bmask: int, is_front_corner: bool, bl: dict, st: dict) -> list:
    goal_xy, line_start = st["goal_xy"], st["line_start"]
    seg_yaw = None
    if line_start and math.hypot(goal_xy[0] - line_start[0], goal_xy[1] - line_start[1]) > 0.05:
        seg_yaw = math.atan2(goal_xy[1] - line_start[1], goal_xy[0] - line_start[0])
    rel_yaw = _wrap_angle(harness.drv.amcl_pose[2] - seg_yaw) if seg_yaw is not None else 0.0
    eff_rel_yaw = bl["wall_angle_rad"] if bl["has_wall"] else rel_yaw
    into_wall, dyaw = _compute_corner_or_side_yaw(bmask, is_front_corner, eff_rel_yaw, bl)
    back_m = _corner_or_side_back_m(is_front_corner, into_wall, bl, st["consec_coll"])
    if abs(back_m) >= 0.010:
        harness.move_linear(back_m, 0.06, st["phase"], st["zid"], st["planned_seg"], active_clean=st["active_clean"])
    harness.rotate_rel(dyaw, st["phase"], st["zid"], st["planned_seg"], active_clean=st["active_clean"])
    harness._deliver_scan_and_localize(force=True, save_env=True)
    hold_m, lat_mag = _corner_hold_params(is_front_corner, bl, st["consec_coll"])
    lat_m = (lat_mag if dyaw > 0.0 else -lat_mag) if lat_mag > 0.0 else 0.0
    return harness.drv._build_stripe_line_path(line_start, goal_xy, hold_offset_m=hold_m, lateral_shift_m=lat_m) if line_start else []


def _corner_hold_params(is_front_corner: bool, bl: dict, consec_coll: int) -> tuple:
    if not is_front_corner:
        return 0.0, 0.0
    if bl["has_wall"] and not bl["protrusion"]:
        return (0.25, 0.025) if consec_coll == 1 else (0.35, 0.045)
    return (0.35, 0.045) if consec_coll == 1 else (0.50, 0.075)


def _bumper_replan(harness, bmask: int, bl: dict, st: dict) -> list:
    is_front_corner = bool(bmask & 6) and ((bmask & 6) != 6)
    is_pure_side = bmask in (1, 8)
    if (is_front_corner or is_pure_side) and st["consec_coll"] <= 2 and bl["front_min"] > (harness.cfg.turret_to_front_m + 0.06):
        return _react_corner_or_side(harness, bmask, is_front_corner, bl, st)
    back_m = -min(0.060, bl["max_safe_back_m"])
    if abs(back_m) >= 0.010:
        harness.move_linear(back_m, 0.06, st["phase"], st["zid"], st["planned_seg"], active_clean=st["active_clean"])
    harness._deliver_scan_and_localize(force=True, save_env=True)
    ax, ay = harness.drv.amcl_pose[0], harness.drv.amcl_pose[1]
    return harness.planner.compute_path(ax, ay, st["goal_xy"][0], st["goal_xy"][1])


def _handle_bumper_event(harness, bmask: int, st: dict) -> tuple:
    """Returns (action, new_pts) where action is 'continue', 'break', or 'keep'."""
    harness._last_bump_t = harness.plant.t_s
    st["bumper_recoveries"] += 1
    harness.bumper_events.append({
        "t": round(harness.plant.t_s, 1), "x": round(harness.plant.true_x, 3), "y": round(harness.plant.true_y, 3),
        "mask": bmask, "phase": st["phase"], "zone": st["zid"],
    })
    d_goal = math.hypot(st["goal_xy"][0] - harness.drv.amcl_pose[0], st["goal_xy"][1] - harness.drv.amcl_pose[1])
    if st["profile"] in ("clean", "edge") and not st["has_yaw"] and (
        d_goal < 0.14 or (d_goal < 0.35 and _front_min_range(harness.drv.last_ranges) <= (harness.cfg.turret_to_front_m + 0.08))
    ):
        harness.move_linear(-0.025, 0.05, st["phase"], st["zid"], st["planned_seg"], active_clean=st["active_clean"])
        return "break", st["pts"]
    if st["bumper_recoveries"] > 5:
        return "break", st["pts"]
    near_last = math.hypot(harness.drv.amcl_pose[0] - st["last_evt_xy"][0], harness.drv.amcl_pose[1] - st["last_evt_xy"][1]) < 0.35
    st["consec_coll"] = (st["consec_coll"] + 1) if near_last else 1
    st["last_evt_xy"] = (harness.drv.amcl_pose[0], harness.drv.amcl_pose[1])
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


def _proactive_accept(harness, pts_old: list, pts_new: list, profile: str) -> bool:
    if len(pts_new) < 2:
        return False
    if profile == "edge":
        ax, ay = harness.drv.amcl_pose[0], harness.drv.amcl_pose[1]
        goal_xy = pts_old[-1] if pts_old else pts_new[-1]
        line_s = pts_old[0] if pts_old else (ax, ay)
        return bool(harness.drv._edge_detour_acceptable(pts_new, (ax, ay), goal_xy, line_s))
    old_len = sum(math.hypot(pts_old[i][0] - pts_old[i - 1][0], pts_old[i][1] - pts_old[i - 1][1]) for i in range(1, len(pts_old)))
    new_len = sum(math.hypot(pts_new[i][0] - pts_new[i - 1][0], pts_new[i][1] - pts_new[i - 1][1]) for i in range(1, len(pts_new)))
    return old_len <= 0.05 or new_len <= max(old_len * 3.0 + 1.0, 2.5)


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


def _maybe_proactive_replan(harness, st: dict) -> tuple:
    d_goal_now = math.hypot(st["goal_xy"][0] - harness.drv.amcl_pose[0], st["goal_xy"][1] - harness.drv.amcl_pose[1])
    if not _proactive_scan_due(harness, st, d_goal_now):
        return "keep", st["pts"]
    st["last_scan_seq"], harness._last_proactive_t = harness.drv._last_scan_seq, harness.plant.t_s
    blocked, blk_d, n_hits = harness._check_blocked(st["pts"], lookahead_m=_proactive_lookahead(harness, st["profile"]))
    st["proactive_blk_streak"] = (st["proactive_blk_streak"] + 1) if blocked else 0
    if not _proactive_triggered(harness, blocked, blk_d, n_hits, st["proactive_blk_streak"]):
        return "keep", st["pts"]
    pts2 = harness.planner.compute_path(harness.drv.amcl_pose[0], harness.drv.amcl_pose[1], st["goal_xy"][0], st["goal_xy"][1])
    if pts2 and _proactive_accept(harness, st["pts"], pts2, st["profile"]):
        return _record_proactive_replan(harness, st, blk_d, n_hits, pts2)
    return _proactive_reject_action(d_goal_now, st["profile"]), st["pts"]


def _is_active_side_graze(harness, bmask: int) -> bool:
    return bmask in (1, 8) and harness.esp.side_graze_until_s > harness.plant.t_s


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
        "proactive_blk_streak": 0, "consec_coll": 0,
        "last_evt_xy": (harness.drv.amcl_pose[0], harness.drv.amcl_pose[1]), "bumper_recoveries": 0,
    }
    for _ in range(1200):
        reached, vt, wt = harness.esp.compute_path_cmd(st["pts"], final_yaw, has_yaw)
        if reached:
            if has_yaw:
                harness.rotate_to(final_yaw, phase, zid, planned_seg, active_clean=active_clean)
            break
        bmask = harness._step_and_record(vt, wt, phase, zid, planned_seg, active_clean)
        if _is_active_side_graze(harness, bmask):
            continue
        action, st["pts"] = (
            _handle_bumper_event(harness, bmask, st)
            if (bmask != 0 and (harness.plant.t_s - harness._last_bump_t) > 1.0)
            else _maybe_proactive_replan(harness, st)
        )
        if action == "break":
            break
    harness.plant.vx = 0.0
    harness.plant.vth = 0.0
