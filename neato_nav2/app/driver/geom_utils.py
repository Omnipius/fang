# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Geometry, quaternion, polygon, and battery calibration helpers for NeatoDriver."""

import math
import os

from geometry_msgs.msg import Quaternion

BATT_EMPTY_RAW_PCT = float(os.environ.get("NEATO_BATT_EMPTY_RAW_PCT", "28.0"))
BATT_FULL_RAW_PCT = float(os.environ.get("NEATO_BATT_FULL_RAW_PCT", "100.0"))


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


def calibrate_battery_pct(
    raw_pct: float,
    empty_raw: float = BATT_EMPTY_RAW_PCT,
    full_raw: float = BATT_FULL_RAW_PCT,
) -> float:
    """Rescale raw Neato FuelPercent to 0-100% using observed shutdown cutoff."""
    span = max(1.0, float(full_raw) - float(empty_raw))
    return round(max(0.0, min(100.0, ((float(raw_pct) - float(empty_raw)) / span) * 100.0)), 1)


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


def filter_scan_by_tilt(
    ranges: list,
    pitch_deg: float,
    roll_deg: float,
    lx_off: float = -0.0929,
    ly_off: float = -0.0007,
    z_lds: float = 0.080,
    z_min: float = 0.020,
    z_max: float = 0.110,
    deadband_deg: float = 0.6,
) -> tuple:
    """Filter individual LIDAR rays outside robot height band [z_min, z_max] under pitch/roll tilt.

    Returns (filtered_ranges, tilt_dropped, clear_reach, dropped_count).
    - pitch_deg > 0: nose UP (+X forward points up).
    - roll_deg  > 0: left side UP (+Y left points up).
    - Valid hits are projected horizontally; floor/above-clearance hits (and raw inf rays exiting
      the band before 4.5 m) become inf in filtered_ranges, flagged in tilt_dropped, with
      clear_reach giving the horizontal distance where the ray exited the band.
    """
    n = len(ranges)
    if math.hypot(float(pitch_deg), float(roll_deg)) < float(deadband_deg):
        return list(ranges), [False] * n, None, 0
    u_x = math.sin(math.radians(float(pitch_deg)))
    u_y = math.sin(math.radians(float(roll_deg)))
    z_turret = float(z_lds) + float(lx_off) * u_x + float(ly_off) * u_y
    filtered = [float("inf")] * n
    dropped = [False] * n
    clear_reach = [float("nan")] * n
    dropped_cnt = 0
    for deg in range(n):
        r = float(ranges[deg])
        is_inf = math.isinf(r) and r > 0.0
        if not is_inf and not (math.isfinite(r) and 0.16 <= r <= 5.05):
            continue
        ang = math.radians(deg)
        s = u_x * math.cos(ang) + u_y * math.sin(ang)
        cos_a = math.sqrt(max(0.0, 1.0 - s * s))
        r_band_h = _tilt_band_range(s, z_turret, z_min, z_max) * cos_a
        if is_inf:
            if r_band_h < 4.5:
                dropped[deg] = True
                dropped_cnt += 1
                clear_reach[deg] = r_band_h
            continue
        z_hit = z_turret + r * s
        r_horiz = r * cos_a
        if z_hit < z_min or z_hit > z_max:
            dropped[deg] = True
            dropped_cnt += 1
            clear_reach[deg] = min(r_horiz, r_band_h)
        else:
            filtered[deg] = r_horiz
            clear_reach[deg] = r_horiz
    return filtered, dropped, clear_reach, dropped_cnt
