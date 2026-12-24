# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Geometry, quaternion, polygon, and battery calibration helpers for NeatoDriver."""

import math

from geometry_msgs.msg import Quaternion

from battery_cal import (  # noqa: F401
    BATT_EMPTY_RAW_PCT,
    BATT_FULL_RAW_PCT,
    _BATT_RAW_CURVE,
    _interp_curve,
    calibrate_battery_pct,
)


def yaw_to_quat(yaw: float) -> Quaternion:
    q = Quaternion()
    q.x = 0.0
    q.y = 0.0
    q.z = math.sin(0.5 * yaw)
    q.w = math.cos(0.5 * yaw)
    return q


def quat_to_yaw(q: Quaternion) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def point_in_poly(x: float, y: float, poly: list) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i][0]), float(poly[i][1])
        xj, yj = float(poly[j][0]), float(poly[j][1])
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-9) + xi):
            inside = not inside
        j = i
    return inside


def dist_to_poly_edges(x: float, y: float, poly: list) -> float:
    best2 = 1e9
    n = len(poly)
    for i in range(n):
        ax, ay = float(poly[i][0]), float(poly[i][1])
        bx, by = float(poly[(i + 1) % n][0]), float(poly[(i + 1) % n][1])
        vx, vy = bx - ax, by - ay
        v2 = vx * vx + vy * vy
        t = 0.0 if v2 < 1e-9 else max(0.0, min(1.0, ((x - ax) * vx + (y - ay) * vy) / v2))
        qx, qy = ax + t * vx, ay + t * vy
        d2 = (x - qx) ** 2 + (y - qy) ** 2
        if d2 < best2:
            best2 = d2
    return math.sqrt(best2)


def _tilt_band_range(s: float, z_turret: float, z_min: float, z_max: float) -> float:
    if s > 1e-4:
        return max(0.0, (z_max - z_turret) / s)
    if s < -1e-4:
        return max(0.0, (z_turret - z_min) / (-s))
    return float("inf")


def _ray_valid_finite(r: float) -> bool:
    return math.isfinite(r) and 0.16 <= r <= 5.05


def _tilt_hit_outcome(r: float, s: float, cos_a: float, z_turret: float, r_band_h: float, z_min: float, z_max: float):
    z_hit, r_horiz = z_turret + r * s, r * cos_a
    if z_min <= z_hit <= z_max:
        return (r_horiz, False, r_horiz)
    return (None, True, min(r_horiz, r_band_h))


def _tilt_eval_ray(r: float, deg: int, u_x: float, u_y: float, z_turret: float, z_min: float, z_max: float):
    is_inf = math.isinf(r) and r > 0.0
    if not is_inf and not _ray_valid_finite(r):
        return None
    ang = math.radians(deg)
    s = u_x * math.cos(ang) + u_y * math.sin(ang)
    cos_a = math.sqrt(max(0.0, 1.0 - s * s))
    r_band_h = _tilt_band_range(s, z_turret, z_min, z_max) * cos_a
    if is_inf:
        return (None, True, r_band_h) if r_band_h < 4.5 else None
    return _tilt_hit_outcome(r, s, cos_a, z_turret, r_band_h, z_min, z_max)


def filter_scan_by_tilt(
    ranges: list, pitch_deg: float, roll_deg: float, lx_off: float = -0.0929, ly_off: float = -0.0007,
    z_lds: float = 0.080, z_min: float = 0.020, z_max: float = 0.110, deadband_deg: float = 0.6,
) -> tuple:
    """Filter individual LIDAR rays outside robot height band [z_min, z_max] under pitch/roll tilt."""
    n = len(ranges)
    if math.hypot(float(pitch_deg), float(roll_deg)) < float(deadband_deg):
        return list(ranges), [False] * n, None, 0
    u_x, u_y = math.sin(math.radians(float(pitch_deg))), math.sin(math.radians(float(roll_deg)))
    z_turret = float(z_lds) + float(lx_off) * u_x + float(ly_off) * u_y
    filtered, dropped, clear_reach, dropped_cnt = [float("inf")] * n, [False] * n, [float("nan")] * n, 0
    for deg in range(n):
        ev = _tilt_eval_ray(float(ranges[deg]), deg, u_x, u_y, z_turret, z_min, z_max)
        if ev is None:
            continue
        fval, is_drop, cr = ev
        clear_reach[deg] = cr
        if is_drop:
            dropped[deg], dropped_cnt = True, dropped_cnt + 1
        elif fval is not None:
            filtered[deg] = fval
    return filtered, dropped, clear_reach, dropped_cnt
