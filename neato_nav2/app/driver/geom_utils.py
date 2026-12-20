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
