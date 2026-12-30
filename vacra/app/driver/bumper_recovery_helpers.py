# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure helpers for BumperRecoveryMixin to keep cyclomatic complexity <= 5."""

from contextlib import nullcontext
import math


def polyline_len(pts2: list) -> float:
    return sum(math.hypot(float(b[0]) - float(a[0]), float(b[1]) - float(a[1])) for a, b in zip(pts2[:-1], pts2[1:]))


def detour_len_ok(detour_len: float, straight_d: float, max_len_floor: float) -> bool:
    return detour_len <= max(float(max_len_floor), 1.65 * straight_d + 0.45)


def prune_tap_log(entries, now_tap: float, horizon_s: float = 180.0) -> list:
    return [(ts, tx, ty, ifr) for ts, tx, ty, ifr in entries if (now_tap - ts) <= horizon_s]


def tap_force_count(ctx: dict) -> bool:
    return ctx["front_min"] > (ctx["t_front"] + 0.07) or ctx["consec"] >= 2 or bool((ctx.get("bl") or {}).get("protrusion"))


def is_flat_mapped_wall(ctx: dict) -> bool:
    return bool(ctx["on_mapped_wall"] and not (ctx.get("bl") or {}).get("protrusion"))


def lock_ctx(obj, name: str):
    return getattr(obj, name, None) or nullcontext()


def validate_scan_odom(drv, raw_odom):
    if raw_odom is not None and hasattr(drv, "_validated_scan_odom"):
        return drv._validated_scan_odom(raw_odom)
    return raw_odom


def nudge_pts_from_ranges(drv, ranges: list):
    return drv._extract_nudge_pts(ranges) if ranges else None


def clear_moved_legs_if_supported(drv, clear_pts: list) -> bool:
    if clear_pts and hasattr(drv, "_clear_ephemeral_moved_legs"):
        drv._clear_ephemeral_moved_legs(clear_pts)
        return True
    return False


def stamp_moved_legs_if_supported(drv, stamp_pts: list) -> bool:
    if not stamp_pts:
        return False
    if hasattr(drv, "_stamp_confirmed_obstacle_to_live_env"):
        drv._stamp_confirmed_obstacle_to_live_env(stamp_pts)
        return True
    if hasattr(drv, "_stamp_live_env_obstacle"):
        drv._stamp_live_env_obstacle(stamp_pts)
        return True
    return False


def scan_stale_flag(drv) -> bool:
    return bool(hasattr(drv, "_scan_too_stale_for_reloc") and drv._scan_too_stale_for_reloc(False))


def overhang_obs_eligible(ctx: dict) -> bool:
    return not (ctx.get("loc_fixed_on_tap") or ctx.get("near_wall") or ctx.get("furniture_shifted"))


def overshot_geom_ok(bl: dict, is_center: bool) -> bool:
    return is_center or (not bl["has_wall"]) or bl["wall_gap_m"] > 0.032


def wall_prot_flag(on_wall: bool, bl: dict, lidar_over: bool) -> bool:
    return bool((not lidar_over) and (not on_wall) and bl["has_wall"] and bl["protrusion"])


def ols_inliers_near_median(pts_side: list, tol: float = 0.05) -> list:
    med_y = sorted(p[1] for p in pts_side)[len(pts_side) // 2]
    return [p for p in pts_side if abs(p[1] - med_y) <= tol]


def is_single_front_corner(bmask: int) -> bool:
    return (bmask & 6) in (2, 4)


def bump_sector_bounds(bmask: int, side_sign: int):
    if side_sign == 0:
        return None
    lo, hi = (15, 55) if is_single_front_corner(bmask) else (55, 115)
    return (-hi, -lo) if side_sign < 0 else (lo, hi)


def leg_scan_blocked(loc_fixed: bool, near_wall: bool, is_snag: bool) -> bool:
    return bool(loc_fixed or near_wall or is_snag)


def edge_dev_ok(drv, pts2: list, cur_xy: tuple, goal_xy: tuple, max_dev_m: float) -> bool:
    return max((drv._point_to_polyline_dist(float(px), float(py), [cur_xy, goal_xy]) for px, py in pts2), default=0.0) <= float(max_dev_m)
