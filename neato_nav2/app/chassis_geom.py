# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Shared chassis shape (D-shape vs round), brush swath, and wall-sensor geometry helpers."""

import math

DEFAULT_D_FRONT_X = 0.1525
DEFAULT_D_HALF_W = 0.1680
DEFAULT_D_REAR_R = 0.1836
DEFAULT_BRUSH_OFFSET_X = 0.105
DEFAULT_BRUSH_WIDTH = 0.280
DEFAULT_BRUSH_DEPTH = 0.105


def normalize_chassis_shape(kin: dict | None) -> str:
    """Return 'round' or 'd_shape' from kinematics mapping."""
    raw = str((kin or {}).get("chassis_shape", "d_shape")).strip().lower()
    return "round" if raw == "round" else "d_shape"


def normalize_wall_sensor(kin: dict | None) -> str:
    """Return 'right', 'left', or 'none' from kinematics mapping."""
    raw = str((kin or {}).get("wall_sensor", "right")).strip().lower()
    return raw if raw in ("left", "none") else "right"


def wall_side_sign(wall_sensor: str) -> int:
    """Return lateral sign for wall sensor (-1 right, +1 left, 0 none)."""
    norm = str(wall_sensor or "right").strip().lower()
    if norm == "left":
        return 1
    return 0 if norm == "none" else -1


def _opt_float(src: dict | None, key: str, default: float) -> float:
    val = (src or {}).get(key)
    return default if val is None else float(val)


def laser_x_offset_m(kin: dict | None) -> float:
    """Return LDS x offset (m), defaulting to 0.0 for round robots and D3 offset otherwise."""
    default = 0.0 if normalize_chassis_shape(kin) == "round" else -0.0929
    return _opt_float(kin, "laser_x_offset", default)


def laser_y_offset_m(kin: dict | None) -> float:
    """Return LDS y offset (m), defaulting to 0.0 for round robots and D3 offset otherwise."""
    default = 0.0 if normalize_chassis_shape(kin) == "round" else -0.0007
    return _opt_float(kin, "laser_y_offset", default)


def chassis_radius_m(kin: dict | None) -> float:
    """Return clamped outer chassis radius (m) for round robots."""
    src = kin or {}
    val = src.get("chassis_radius_m")
    raw = float(val) if val is not None else _opt_float(src, "d_half_w", DEFAULT_D_HALF_W)
    return max(0.08, raw)


def chassis_front_x_m(kin: dict | None) -> float:
    """Return clamped axle-to-front extent (m), honoring round chassis_radius_m on partial dicts."""
    if normalize_chassis_shape(kin) == "round":
        return chassis_radius_m(kin)
    return max(0.08, _opt_float(kin, "d_front_x", DEFAULT_D_FRONT_X))


def chassis_half_w_m(kin: dict | None) -> float:
    """Return clamped half-width (m), honoring round chassis_radius_m on partial dicts."""
    if normalize_chassis_shape(kin) == "round":
        return chassis_radius_m(kin)
    return max(0.08, _opt_float(kin, "d_half_w", DEFAULT_D_HALF_W))


def chassis_rear_radius_m(kin: dict | None) -> float:
    """Return clamped axle-to-rear extent (m), honoring round chassis_radius_m on partial dicts."""
    if normalize_chassis_shape(kin) == "round":
        return chassis_radius_m(kin)
    return max(0.08, _opt_float(kin, "d_rear_r", DEFAULT_D_REAR_R))


def chassis_swing_radius_m(kin: dict | None) -> float:
    """Return max axle-to-perimeter swing radius (m) for an in-place 360-deg spin."""
    if normalize_chassis_shape(kin) == "round":
        return chassis_radius_m(kin)
    fx, hw, rr = chassis_front_x_m(kin), chassis_half_w_m(kin), chassis_rear_radius_m(kin)
    r_fil = _clamped_corner_r(_opt_float(kin, "corner_r", 0.018), fx, hw)
    r_corner = math.hypot(fx - r_fil, hw - r_fil) + r_fil
    return max(r_corner, rr, hw)


def turret_extent_front_m(kin: dict | None) -> float:
    """Return LDS-turret-to-front-bumper distance (m), honoring round/partial dicts."""
    src = kin or {}
    val = src.get("turret_to_front_m")
    if val is not None:
        return max(0.05, float(val))
    return max(0.05, chassis_front_x_m(src) - laser_x_offset_m(src))


def turret_extent_rear_m(kin: dict | None) -> float:
    """Return LDS-turret-to-rear-bumper distance (m), honoring round/partial dicts."""
    src = kin or {}
    val = src.get("turret_to_rear_m")
    if val is not None:
        return max(0.02, float(val))
    return max(0.02, chassis_rear_radius_m(src) + laser_x_offset_m(src))


def brush_geometry(kin: dict | None) -> tuple[float, float, float]:
    """Return clamped (brush_offset_x_m, brush_width_m, brush_depth_m)."""
    src = kin or {}
    off_x = float(src.get("brush_offset_x_m", DEFAULT_BRUSH_OFFSET_X))
    width = max(0.08, float(src.get("brush_width_m", DEFAULT_BRUSH_WIDTH)))
    depth = max(0.04, float(src.get("brush_depth_m", DEFAULT_BRUSH_DEPTH)))
    return off_x, width, depth


def _clamped_corner_r(corner_r: float, d_front_x: float, d_half_w: float) -> float:
    return max(0.0, min(float(corner_r), min(float(d_front_x), float(d_half_w)) * 0.95))


def _d_box_clearance(px: float, py: float, d_front_x: float, d_half_w: float, corner_r: float = 0.018) -> float:
    r_fil = _clamped_corner_r(corner_r, d_front_x, d_half_w)
    dx, dy = px - (d_front_x - r_fil), abs(py) - (d_half_w - r_fil)
    base = max(dx, dy) if (dx <= 0.0 and dy <= 0.0) else math.hypot(max(0.0, dx), max(0.0, dy))
    return base - r_fil


def chassis_point_clearance(
    px: float,
    py: float,
    d_front_x: float,
    d_half_w: float,
    rear_cx: float,
    shape: str = "d_shape",
    radius_m: float = DEFAULT_D_HALF_W,
    corner_r: float = 0.018,
) -> float:
    """Signed clearance (m) from robot-frame point (px, py) to chassis boundary."""
    if str(shape).strip().lower() == "round":
        return math.hypot(px, py) - float(radius_m)
    if px >= rear_cx:
        return _d_box_clearance(px, py, d_front_x, d_half_w, corner_r=corner_r)
    return math.hypot(px - rear_cx, py) - d_half_w


def _round_perimeter_points(radius_m: float, count: int = 16) -> list[tuple[float, float]]:
    r = max(0.08, float(radius_m))
    return [(r * math.cos(2.0 * math.pi * i / count), r * math.sin(2.0 * math.pi * i / count)) for i in range(count)]


def _d_shape_perimeter_points(d_front_x: float, d_half_w: float, d_rear_r: float, corner_r: float = 0.018) -> list[tuple[float, float]]:
    rear_cx = min(0.0, -(float(d_rear_r) - float(d_half_w)))
    r_fil = _clamped_corner_r(corner_r, d_front_x, d_half_w)
    inset = round(r_fil * (1.0 - math.sqrt(0.5)), 4)
    y_flat = max(0.0, float(d_half_w) - r_fil)
    pts = [
        (d_front_x - inset, d_half_w - inset), (d_front_x, 0.5 * y_flat),
        (d_front_x, 0.0), (d_front_x, -0.5 * y_flat), (d_front_x - inset, -(d_half_w - inset)),
    ]
    x_top = max(0.0, float(d_front_x) - max(0.02, r_fil))
    for i in range(6):
        lx = rear_cx + (x_top - rear_cx) * (1.0 - i / 5.0)
        pts.extend(((lx, d_half_w), (lx, -d_half_w)))
    for deg in (102, 114, 126, 138, 152, 166, 180, 194, 208, 222, 234, 246, 258):
        a = math.radians(deg)
        pts.append((rear_cx + d_half_w * math.cos(a), d_half_w * math.sin(a)))
    return pts


def chassis_perimeter_points(
    d_front_x: float,
    d_half_w: float,
    d_rear_r: float,
    shape: str = "d_shape",
    radius_m: float = None,
    corner_r: float = 0.018,
) -> list[tuple[float, float]]:
    """Sample robot-frame perimeter points for D-shape or round chassis clearance checks."""
    if str(shape).strip().lower() == "round":
        return _round_perimeter_points(float(d_half_w if radius_m is None else radius_m))
    return _d_shape_perimeter_points(d_front_x, d_half_w, d_rear_r, corner_r=corner_r)
