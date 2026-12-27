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


_RECT_SHAPE_ALIASES = frozenset(("rect", "square", "rectangle"))


def normalize_chassis_shape(kin: dict | None) -> str:
    """Return 'round', 'rect', or 'd_shape' from kinematics mapping."""
    raw = str((kin or {}).get("chassis_shape", "d_shape")).strip().lower()
    if raw == "round":
        return "round"
    return "rect" if raw in _RECT_SHAPE_ALIASES else "d_shape"


def normalize_wall_sensor(kin: dict | None) -> str:
    """Return 'right', 'left', or 'none' from kinematics mapping."""
    val = (kin or {}).get("wall_sensor")
    raw = "right" if val is None else str(val).strip().lower()
    return raw if raw in ("left", "none") else "right"


def wall_side_sign(wall_sensor: str) -> int:
    """Return lateral sign for wall sensor (-1 right, +1 left, 0 none)."""
    norm = str(wall_sensor or "right").strip().lower()
    if norm == "left":
        return 1
    return 0 if norm == "none" else -1


def _clamp_opt(val: float, lo: float = None, hi: float = None) -> float:
    if lo is not None and val < lo:
        return lo
    return hi if (hi is not None and val > hi) else val


def _parse_finite_or_default(val, default: float) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError):
        return default
    return out if math.isfinite(out) else default


def safe_scan_range(val):
    """Return finite float range or None for None/bool/non-numeric/NaN/Inf/overflow."""
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if math.isfinite(out) else None


def _safe_finite_float(val, default: float, lo: float = None, hi: float = None) -> float:
    return _clamp_opt(_parse_finite_or_default(val, default), lo, hi)


def _opt_float(src: dict | None, key: str, default: float, lo: float = None, hi: float = None) -> float:
    return _safe_finite_float((src or {}).get(key), default, lo=lo, hi=hi)


def laser_x_offset_m(kin: dict | None) -> float:
    """Return LDS x offset (m), defaulting to 0.0 for round robots and D3 offset otherwise."""
    default = 0.0 if normalize_chassis_shape(kin) == "round" else -0.0929
    return _opt_float(kin, "laser_x_offset", default, lo=-0.5, hi=0.5)


def laser_y_offset_m(kin: dict | None) -> float:
    """Return LDS y offset (m), defaulting to 0.0 for round robots and D3 offset otherwise."""
    default = 0.0 if normalize_chassis_shape(kin) == "round" else -0.0007
    return _opt_float(kin, "laser_y_offset", default, lo=-0.3, hi=0.3)


def chassis_radius_m(kin: dict | None) -> float:
    """Return clamped outer chassis radius (m) for round robots."""
    src = kin or {}
    fallback = _opt_float(src, "d_half_w", DEFAULT_D_HALF_W, lo=0.08, hi=0.6)
    return _opt_float(src, "chassis_radius_m", fallback, lo=0.08, hi=0.6)


def chassis_front_x_m(kin: dict | None) -> float:
    """Return clamped axle-to-front extent (m), honoring round chassis_radius_m on partial dicts."""
    if normalize_chassis_shape(kin) == "round":
        return chassis_radius_m(kin)
    return _opt_float(kin, "d_front_x", DEFAULT_D_FRONT_X, lo=0.08, hi=0.6)


def chassis_half_w_m(kin: dict | None) -> float:
    """Return clamped half-width (m), honoring round chassis_radius_m on partial dicts."""
    if normalize_chassis_shape(kin) == "round":
        return chassis_radius_m(kin)
    return _opt_float(kin, "d_half_w", DEFAULT_D_HALF_W, lo=0.08, hi=0.6)


def chassis_rear_radius_m(kin: dict | None) -> float:
    """Return clamped axle-to-rear extent (m), honoring round chassis_radius_m on partial dicts."""
    if normalize_chassis_shape(kin) == "round":
        return chassis_radius_m(kin)
    return _opt_float(kin, "d_rear_r", DEFAULT_D_REAR_R, lo=0.08, hi=0.6)


def _rect_corner_radius(fx: float, rr: float, hw: float, corner_r: float) -> float:
    return max(0.0, min(_safe_finite_float(corner_r, 0.025, lo=0.0, hi=0.5), min(fx + rr, hw * 2.0) * 0.45))


def _rect_box_clearance(px: float, py: float, d_front_x: float, d_rear_r: float, d_half_w: float, corner_r: float = 0.025) -> float:
    fx = _safe_finite_float(d_front_x, DEFAULT_D_FRONT_X, lo=0.08, hi=0.6)
    rr = _safe_finite_float(d_rear_r, DEFAULT_D_REAR_R, lo=0.08, hi=0.6)
    hw = _safe_finite_float(d_half_w, DEFAULT_D_HALF_W, lo=0.08, hi=0.6)
    r_fil = _rect_corner_radius(fx, rr, hw, corner_r)
    cx, hx = 0.5 * (fx - rr), 0.5 * (fx + rr) - r_fil
    dx, dy = abs(px - cx) - hx, abs(py) - (hw - r_fil)
    base = max(dx, dy) if (dx <= 0.0 and dy <= 0.0) else math.hypot(max(0.0, dx), max(0.0, dy))
    return base - r_fil


def chassis_corner_radius_m(kin: dict | None) -> float:
    """Return front-corner swing radius (m) for corner creep/backup maneuvers."""
    shape = normalize_chassis_shape(kin)
    if shape == "round":
        return chassis_radius_m(kin)
    fx, hw = chassis_front_x_m(kin), chassis_half_w_m(kin)
    rr = chassis_rear_radius_m(kin)
    r_fil = _rect_corner_radius(fx, rr, hw, _opt_float(kin, "corner_r", 0.025, lo=0.0, hi=0.5)) if shape == "rect" else _clamped_corner_r(_opt_float(kin, "corner_r", 0.018, lo=0.0, hi=0.5), fx, hw)
    return math.hypot(fx - r_fil, hw - r_fil) + r_fil


def _rect_swing_radius_m(kin: dict | None) -> float:
    fx, rr, hw = chassis_front_x_m(kin), chassis_rear_radius_m(kin), chassis_half_w_m(kin)
    r_fil = _rect_corner_radius(fx, rr, hw, _opt_float(kin, "corner_r", 0.025, lo=0.0, hi=0.5))
    ext_x = max(fx, rr)
    return math.hypot(ext_x - r_fil, hw - r_fil) + r_fil


def chassis_swing_radius_m(kin: dict | None) -> float:
    """Return max axle-to-perimeter swing radius (m) for an in-place 360-deg spin."""
    shape = normalize_chassis_shape(kin)
    if shape == "round":
        return chassis_radius_m(kin)
    if shape == "rect":
        return _rect_swing_radius_m(kin)
    return max(chassis_corner_radius_m(kin), chassis_rear_radius_m(kin), chassis_half_w_m(kin))


def turret_extent_front_m(kin: dict | None) -> float:
    """Return LDS-turret-to-front-bumper distance (m), honoring round/partial dicts."""
    src = kin or {}
    derived = chassis_front_x_m(src) - laser_x_offset_m(src)
    return _opt_float(src, "turret_to_front_m", max(0.05, min(1.0, derived)), lo=0.05, hi=1.0)


def turret_extent_rear_m(kin: dict | None) -> float:
    """Return LDS-turret-to-rear-bumper distance (m), honoring round/partial dicts."""
    src = kin or {}
    derived = chassis_rear_radius_m(src) + laser_x_offset_m(src)
    return _opt_float(src, "turret_to_rear_m", max(0.05, min(1.0, derived)), lo=0.05, hi=1.0)


def brush_geometry(kin: dict | None) -> tuple[float, float, float]:
    """Return clamped (brush_offset_x_m, brush_width_m, brush_depth_m)."""
    src = kin or {}
    off_x = _opt_float(src, "brush_offset_x_m", DEFAULT_BRUSH_OFFSET_X, lo=-0.5, hi=0.5)
    width = _opt_float(src, "brush_width_m", DEFAULT_BRUSH_WIDTH, lo=0.08, hi=1.0)
    depth = _opt_float(src, "brush_depth_m", DEFAULT_BRUSH_DEPTH, lo=0.04, hi=0.5)
    return off_x, width, depth


def _clamped_corner_r(corner_r: float, d_front_x: float, d_half_w: float) -> float:
    r = _safe_finite_float(corner_r, 0.018, lo=0.0, hi=0.5)
    return max(0.0, min(r, min(float(d_front_x), float(d_half_w)) * 0.95))


def _d_box_clearance(px: float, py: float, d_front_x: float, d_half_w: float, corner_r: float = 0.018) -> float:
    if not (math.isfinite(px) and math.isfinite(py)):
        return float("inf")
    fx = _safe_finite_float(d_front_x, DEFAULT_D_FRONT_X, lo=0.08, hi=0.6)
    hw = _safe_finite_float(d_half_w, DEFAULT_D_HALF_W, lo=0.08, hi=0.6)
    r_fil = _clamped_corner_r(corner_r, fx, hw)
    dx, dy = px - (fx - r_fil), abs(py) - (hw - r_fil)
    base = max(dx, dy) if (dx <= 0.0 and dy <= 0.0) else math.hypot(max(0.0, dx), max(0.0, dy))
    return base - r_fil


def _non_round_clearance(px: float, py: float, d_front_x: float, d_half_w: float, rear_cx: float, norm: str, corner_r: float, d_rear_r) -> float:
    if norm == "rect":
        rr = float(d_rear_r) if d_rear_r is not None else max(float(d_half_w), abs(float(rear_cx)) + float(d_half_w))
        return _rect_box_clearance(px, py, d_front_x, rr, d_half_w, corner_r=corner_r)
    if px >= rear_cx:
        return _d_box_clearance(px, py, d_front_x, d_half_w, corner_r=corner_r)
    rcx = _safe_finite_float(rear_cx, 0.0, lo=-0.6, hi=0.6)
    hw = _safe_finite_float(d_half_w, DEFAULT_D_HALF_W, lo=0.08, hi=0.6)
    return math.hypot(px - rcx, py) - hw


def chassis_point_clearance(
    px: float,
    py: float,
    d_front_x: float,
    d_half_w: float,
    rear_cx: float,
    shape: str = "d_shape",
    radius_m: float = DEFAULT_D_HALF_W,
    corner_r: float = 0.018,
    d_rear_r: float = None,
) -> float:
    """Signed clearance (m) from robot-frame point (px, py) to chassis boundary."""
    if not (math.isfinite(px) and math.isfinite(py)):
        return float("inf")
    norm = normalize_chassis_shape({"chassis_shape": shape})
    if norm == "round":
        return math.hypot(px, py) - _safe_finite_float(radius_m, DEFAULT_D_HALF_W, lo=0.08, hi=0.6)
    return _non_round_clearance(px, py, d_front_x, d_half_w, rear_cx, norm, corner_r, d_rear_r)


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


def _rect_perimeter_points(d_front_x: float, d_half_w: float, d_rear_r: float, corner_r: float = 0.025) -> list[tuple[float, float]]:
    fx, rr, hw = float(d_front_x), float(d_rear_r), float(d_half_w)
    r_fil = _rect_corner_radius(fx, rr, hw, corner_r)
    inset = round(r_fil * (1.0 - math.sqrt(0.5)), 4)
    pts = [
        (fx - inset, hw - inset), (fx, 0.0), (fx - inset, -(hw - inset)),
        (-rr + inset, -(hw - inset)), (-rr, 0.0), (-rr + inset, hw - inset),
    ]
    for i in range(1, 5):
        lx = -rr + r_fil + (fx + rr - 2.0 * r_fil) * (i / 5.0)
        pts.extend(((lx, hw), (lx, -hw)))
    for ly in (-0.5 * max(0.0, hw - r_fil), 0.5 * max(0.0, hw - r_fil)):
        pts.extend(((fx, ly), (-rr, ly)))
    return pts


def chassis_perimeter_points(
    d_front_x: float,
    d_half_w: float,
    d_rear_r: float,
    shape: str = "d_shape",
    radius_m: float = None,
    corner_r: float = 0.018,
) -> list[tuple[float, float]]:
    """Sample robot-frame perimeter points for D-shape, rect, or round chassis clearance checks."""
    norm = normalize_chassis_shape({"chassis_shape": shape})
    if norm == "round":
        return _round_perimeter_points(float(d_half_w if radius_m is None else radius_m))
    if norm == "rect":
        return _rect_perimeter_points(d_front_x, d_half_w, d_rear_r, corner_r=corner_r)
    return _d_shape_perimeter_points(d_front_x, d_half_w, d_rear_r, corner_r=corner_r)
