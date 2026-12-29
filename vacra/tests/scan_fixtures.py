# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Shared synthetic LiDAR room-scan helpers for offline unit tests."""

import math


def _axis_hit_t(pos: float, delta: float, lo: float, hi: float):
    if delta > 1e-5:
        return (hi - pos) / delta
    if delta < -1e-5:
        return (lo - pos) / delta
    return None


def rect_ray_dist(ox: float, oy: float, dx: float, dy: float, x_lo: float, x_hi: float, y_lo: float, y_hi: float) -> float:
    tx = _axis_hit_t(ox, dx, x_lo, x_hi)
    ty = _axis_hit_t(oy, dy, y_lo, y_hi)
    cands = [t for t in (tx, ty) if t is not None]
    return min(cands) if cands else float("inf")


def room_scan(
    rx: float,
    ry: float,
    rth: float,
    half_w: float = 2.0,
    half_h: float = 1.6,
    lx: float = -0.0929,
    ly: float = -0.0007,
    max_r: float = 5.0,
) -> list:
    ca, sa = math.cos(rth), math.sin(rth)
    tx, ty = rx + ca * lx - sa * ly, ry + sa * lx + ca * ly
    ranges = [float("inf")] * 360
    for deg in range(360):
        a = rth + math.radians(deg)
        r = rect_ray_dist(tx, ty, math.cos(a), math.sin(a), -half_w, half_w, -half_h, half_h)
        if 0.16 <= r <= max_r:
            ranges[deg] = r
    return ranges


def _skewed_ray_r(rx: float, ry: float, a_pose: float, deg: int) -> float:
    ca, sa = math.cos(a_pose), math.sin(a_pose)
    tx, ty = rx + ca * (-0.0929) - sa * (-0.0007), ry + sa * (-0.0929) + ca * (-0.0007)
    a_ray = a_pose + math.radians(deg)
    return rect_ray_dist(tx, ty, math.cos(a_ray), math.sin(a_ray), -2.0, 2.0, -1.6, 1.6)


def skewed_room_scan(rx: float, ry: float, rth: float, vth: float, lds_hz: float = 5.0, lds_is_cw: bool = False) -> list:
    """Synthesize a scan where each ray was fired at the rotating turret pose."""
    dir_sign = -1.0 if lds_is_cw else 1.0
    ranges = [float("inf")] * 360
    for deg in range(360):
        dt = dir_sign * ((deg - 180.0) / 360.0) / lds_hz
        r = _skewed_ray_r(rx, ry, rth + vth * dt, deg)
        if 0.16 <= r <= 5.0:
            ranges[deg] = r
    return ranges


def box_scan(
    dist_front: float = 0.90,
    dist_back: float = 1.10,
    dist_left: float = 1.00,
    dist_right: float = 0.80,
    yaw_off: float = 0.0,
) -> list:
    ranges = [float("inf")] * 360
    for d in range(360):
        a = math.radians(d) + yaw_off
        r = rect_ray_dist(0.0, 0.0, math.cos(a), math.sin(a), -dist_back, dist_front, -dist_right, dist_left)
        if 0.16 <= r <= 5.0:
            ranges[d] = r
    return ranges
