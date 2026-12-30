# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat zero-nesting helpers for driver.bumper_tap_actions (CC<=5, NEST_PEN=0)."""

import math


def single_front_wall_trim(on_mapped_wall: bool) -> tuple:
    return math.radians(6.0), math.radians(14.0 if on_mapped_wall else 12.0)


def single_front_free_trim(consec: int) -> tuple:
    lo = 8.0 if consec == 1 else 11.0
    hi = 12.0 if consec == 1 else 16.0
    return math.radians(lo), math.radians(hi)


def single_front_wall_back(into_wall: float) -> float:
    return 0.035 if into_wall > 0.12 else 0.030


def single_front_free_back(consec: int) -> float:
    return 0.030 if consec == 1 else 0.045


def is_wall_or_prot(ctx: dict) -> bool:
    return bool(ctx["is_flat_wall"] or ctx["is_wall_prot"] or ctx["wall_low_protrusion"])


def outer_corner_prot_hold(consec: int, bl: dict) -> tuple:
    hold_m = 0.24 if consec == 1 else 0.34
    base_gap = (bl["wall_gap_m"] + 0.012) if bl["has_wall"] else 0.040
    return hold_m, min(0.055, max(0.030, base_gap))


def outer_corner_std_hold(consec: int) -> tuple:
    return (0.18, 0.025) if consec == 1 else (0.26, 0.040)


def flat_wall_hold(consec: int) -> tuple:
    return (0.18, 0.018) if consec == 1 else (0.26, 0.030)


def wall_prot_hold(consec: int) -> tuple:
    return (0.22, 0.022) if consec == 1 else (0.32, 0.040)


def default_sf_hold(consec: int) -> tuple:
    return (0.22, 0.035) if consec == 1 else (0.34, 0.060)


def side_bump_smin(bl: dict, lidar_overshot: bool) -> float:
    return math.radians(5.0 if (bl["protrusion"] or lidar_overshot) else 3.0)


def grazing_backup_txt(do_backup: bool, back_m: float) -> str:
    return f"back {int(round(abs(back_m) * 1000))}mm & " if do_backup else ""


def grazing_abort_status(wheel_drops) -> int:
    from action_msgs.msg import GoalStatus
    return GoalStatus.STATUS_ABORTED if wheel_drops else GoalStatus.STATUS_CANCELED


def grazing_stop_cmd(wheel_drops) -> str:
    return "#STOP" if wheel_drops else "#STOP_WHEELS"


def no_recovery_msg(tag: str) -> str:
    if "grazing" in tag.lower():
        return "No recovery path after grazing bumper nudge"
    return "No recovery path after collision"


def clean_wall_front_hit(bmask: int) -> bool:
    return bool(bmask & 6) and not bool(bmask & 48)


def edge_wall_stop_ok(ctx: dict) -> bool:
    return bool(ctx["dist_goal"] < min(0.15, ctx["edge_corner_stop_d"]) and 0.0 < ctx["front_min"] <= (ctx["t_front"] + 0.08))


def minor_corner_hold_lat(consec: int, dyaw_c: float) -> tuple:
    hold_m = 0.25 if consec == 1 else 0.35
    mag = 0.035 if consec == 1 else 0.055
    sgn = 1.0 if dyaw_c > 0.0 else -1.0
    return hold_m, mag * sgn


def minor_corner_blocked(ctx: dict, profile: str) -> bool:
    return bool(ctx["is_snag"] or profile != "edge" or not ctx["is_diff"])


def minor_edge_seg_yaw(ls_xy, ctx: dict, pose_yaw: float, wrap_fn) -> float:
    if not (ls_xy and math.hypot(ctx["x"] - ls_xy[0], ctx["y"] - ls_xy[1]) > 0.05):
        return 0.0
    return wrap_fn(float(pose_yaw) - math.atan2(ctx["y"] - ls_xy[1], ctx["x"] - ls_xy[0]))


def minor_edge_yaw_hit(bmask: int, rel_yaw: float) -> bool:
    left_hit = bool(bmask & 12) and rel_yaw <= -0.22
    right_hit = bool(bmask & 3) and rel_yaw >= 0.22
    return left_hit or right_hit


def pts_hit_conf_eligible(ctx: dict, profile: str, pts2: list) -> bool:
    return bool(ctx["is_confirmed_obs"] and profile == "edge" and ctx["consec"] >= 2 and pts2)


def conf_obs_in_pts(pts2: list, cx: float, cy: float) -> bool:
    return any(math.hypot(float(px) - cx, float(py) - cy) < 0.185 for px, py in pts2[:6])


def should_build_edge_rejoin(ls_xy, profile: str, force_nav2: bool) -> bool:
    return bool(ls_xy and profile == "edge" and not force_nav2)


def hazard_turn_sign(owner, ranges) -> float:
    r_min = float(getattr(owner, "lds_min_range_m", 0.16))
    r_max = float(getattr(owner, "lds_max_range_m", 5.05))
    left_d = owner._min_lidar_sector(ranges, 20, 75, r_min, r_max)
    right_d = owner._min_lidar_sector(ranges, 285, 340, r_min, r_max)
    return 1.0 if left_d >= right_d else -1.0


def _stop_ros2_clean_motors(owner, backend) -> None:
    for fn_name in ("set_vacuum", "set_brush", "set_side_brush"):
        fn = getattr(backend, fn_name, None)
        if callable(fn):
            fn(False)
    owner.vacuum_on = owner.brush_on = owner.side_brush_on = False


def halt_bumper_wheels(owner, wheel_drops: bool = False) -> None:
    backend = getattr(owner, "backend", None)
    if getattr(backend, "uses_nav2_controller", False):
        backend.stop_wheels()
        if wheel_drops:
            _stop_ros2_clean_motors(owner, backend)
        return
    owner._send_line("#STOP" if wheel_drops else "#STOP_WHEELS")


def stop_wheels_if_sock(owner) -> None:
    backend = getattr(owner, "backend", None)
    if getattr(backend, "uses_nav2_controller", False):
        backend.stop_wheels()
    elif getattr(owner, "sock", None) is not None:
        owner._send_line("#STOP_WHEELS")


def rotate_away_delta(bmask: int) -> float:
    return math.radians(14.0 if (bmask & 4) else -14.0)


def conf_detour_needed(ctx: dict, profile: str) -> bool:
    return ctx["consec"] >= 3 or (ctx["local_tap_count"] >= 3 and profile != "edge")


def append_hazard_entries(conf: list, hits: list, now_h: float, pts: list) -> None:
    for px, py in pts:
        conf.append((now_h, px, py))
        hits.append((now_h, px, py))


def goal_occupied_by_confirmed_obs(ctx: dict, profile: str, radius_m: float = 0.22) -> bool:
    """Return True when an edge goal sits inside a confirmed obstacle's footprint."""
    if profile != "edge" or not ctx.get("is_confirmed_obs"):
        return False
    cx, cy = ctx.get("conf_cx"), ctx.get("conf_cy")
    if cx is None or cy is None:
        return False
    return math.hypot(float(ctx["x"]) - float(cx), float(ctx["y"]) - float(cy)) <= radius_m
