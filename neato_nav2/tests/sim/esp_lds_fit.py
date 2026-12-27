# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""LDS right-wall line fitting and front-box/protrusion scan helpers for VirtualEspController."""

import math

from .config import clamp, ensure_ros_stubs

ensure_ros_stubs()
from coverage_planner import _wrap_angle  # noqa: E402


def _empty_fit(psi_wall: float) -> dict:
    return {
        "front_box_x": 9.9,
        "fr_intrude": False,
        "fr_step_ahead": False,
        "theta_wall": psi_wall,
        "lds_right_gap_m": 9.9,
        "lds_center_gap_m": 9.9,
        "lds_front_gap_m": 9.9,
        "fit_ry_zero": 0.0,
        "fit_slope": 0.0,
        "has_lds_wall": False,
    }


def _iter_full_samples(esp):
    for deg in range(0, 360, 2):
        r = float(esp.lds_ranges[deg])
        if 0.160 <= r <= 5.050:
            yield deg, r, math.radians(deg)


def _iter_ring_samples(esp):
    for idx_d in range(72):
        r = float(esp.lds_ring[idx_d])
        if r < 9.0 and 0.160 <= r <= 5.050:
            yield idx_d * 5 + 2, r, (idx_d * 5.0 + 2.5) * (math.pi / 180.0)


def _iter_samples(esp, use_full: bool):
    return _iter_full_samples(esp) if use_full else _iter_ring_samples(esp)


def _is_masked_post(deg: int) -> bool:
    return (248 <= deg <= 258) or (294 <= deg <= 302)


def _mean_pair(inl: list) -> tuple:
    n = len(inl)
    return sum(p[0] for p in inl) / n, sum(p[1] for p in inl) / n


def _ols_slope(inl: list, mean_x: float, mean_y: float):
    sxx = sum((p[0] - mean_x) ** 2 for p in inl)
    if sxx <= 0.004:
        return None
    return sum((p[0] - mean_x) * (p[1] - mean_y) for p in inl) / sxx


def _line_fit_stats(inl: list):
    mean_x, mean_y = _mean_pair(inl)
    slope = _ols_slope(inl, mean_x, mean_y)
    if slope is None:
        return None
    ry_zero = mean_y - slope * mean_x
    rms_err = math.sqrt(sum((ry_i - (ry_zero + slope * px_i)) ** 2 for px_i, ry_i in inl) / len(inl))
    return slope, ry_zero, rms_err


def _build_fit_result(esp, slope: float, ry_zero: float, prop_th: float, wall_odom_yaw: float) -> dict:
    fit_th = math.atan(slope)
    dx_o = esp.plant.odom_x - esp.lds_scan_odom_x
    dy_o = esp.plant.odom_y - esp.lds_scan_odom_y
    lat_away = -dx_o * math.sin(wall_odom_yaw) + dy_o * math.cos(wall_odom_yaw)
    d_half_w = esp.cfg.d_half_w
    ry_center = ry_zero - slope * esp.cfg.laser_x_offset
    ry_front = ry_zero + slope * (esp.cfg.d_front_x - esp.cfg.laser_x_offset)
    gap_center = max(0.0, ry_center * math.cos(fit_th) - d_half_w + lat_away)
    gap_front = max(0.0, ry_front * math.cos(fit_th) - d_half_w + lat_away)
    return {
        "has_lds_wall": True, "fit_ry_zero": ry_zero, "fit_slope": slope,
        "theta_wall": clamp(prop_th, -0.50, 0.50),
        "lds_center_gap_m": gap_center, "lds_front_gap_m": gap_front,
        "lds_right_gap_m": min(gap_center, gap_front),
    }


def _x_span(inl: list) -> float:
    xs = [p[0] for p in inl]
    return max(xs) - min(xs)


def _median_ry(rw_pts: list) -> float:
    return sorted(p[1] for p in rw_pts)[len(rw_pts) // 2]


def _filter_ry_band(rw_pts: list, ry_med: float, inlier_tol: float) -> list:
    return [(px_i, ry_i) for px_i, ry_i in rw_pts if abs(ry_i - ry_med) <= inlier_tol]


def _select_wall_inliers(rw_pts: list, inlier_tol: float) -> list:
    if len(rw_pts) < 4:
        return []
    inl = _filter_ry_band(rw_pts, _median_ry(rw_pts), inlier_tol)
    if len(inl) < 4:
        return []
    return inl if _x_span(inl) >= 0.14 else []


def _ols_fit_right_wall(esp, rw_pts: list, psi_wall: float, inlier_tol: float = 0.05) -> dict:
    inl = _select_wall_inliers(rw_pts, inlier_tol)
    stats = _line_fit_stats(inl) if inl else None
    if stats is None:
        return {}
    slope, ry_zero, rms_err = stats
    wall_odom_yaw = _wrap_angle(esp.lds_scan_odom_th - math.atan(slope))
    prop_th = _wrap_angle(esp.plant.odom_th - wall_odom_yaw)
    if rms_err > 0.028 or abs(_wrap_angle(prop_th - psi_wall)) > 0.35:
        return {}
    return _build_fit_result(esp, slope, ry_zero, prop_th, wall_odom_yaw)


def _right_wall_pt(d_half_w: float, r: float, ang: float):
    ang_w = ang - math.atan2(0.0135, r)
    px_w, ry_w = r * math.cos(ang_w), -(r * math.sin(ang_w))
    if -0.26 <= px_w <= 0.34 and (d_half_w - 0.02) <= ry_w <= (d_half_w + 0.28):
        return (px_w, ry_w)
    return None


def _maybe_append_rw_pt(rw_pts: list, d_half_w: float, deg: int, r: float, ang: float):
    if _is_masked_post(deg) or len(rw_pts) >= 64:
        return
    pt = _right_wall_pt(d_half_w, r, ang)
    if pt is not None:
        rw_pts.append(pt)


def _collect_pts(esp, use_full: bool) -> list:
    rw_pts = []
    for deg, r, ang in _iter_samples(esp, use_full):
        _maybe_append_rw_pt(rw_pts, esp.cfg.d_half_w, deg, r, ang)
    return rw_pts


def _is_on_right_wall(fit: dict, px_raw: float, py_raw: float) -> bool:
    if not fit["has_lds_wall"] or py_raw >= -0.05:
        return False
    return (-py_raw) >= (fit["fit_ry_zero"] + fit["fit_slope"] * px_raw) - 0.025


def _in_front_box_y(d_half_w: float, px_raw: float, py_raw: float) -> bool:
    fb_ry = -(d_half_w - 0.022) if px_raw > 0.14 else -(d_half_w - 0.004)
    return fb_ry <= py_raw <= (d_half_w + 0.010)


def _check_front_box(esp, px_raw: float, py_raw: float, fit: dict):
    if px_raw <= 0.05 or not _in_front_box_y(esp.cfg.d_half_w, px_raw, py_raw):
        return
    if not _is_on_right_wall(fit, px_raw, py_raw) and px_raw < fit["front_box_x"]:
        fit["front_box_x"] = px_raw


def _intrude_hit(px: float, ry_pt: float, t_front: float, d_half_w: float, fit: dict) -> bool:
    if not (0.08 <= px <= (t_front + 0.08) and (d_half_w - 0.045) <= ry_pt <= (d_half_w - 0.002)):
        return False
    if fit["has_lds_wall"]:
        return ry_pt < (fit["fit_ry_zero"] + fit["fit_slope"] * px) - 0.022
    return ry_pt <= (d_half_w - 0.004)


def _in_step_window(px: float, py: float, step_x_max: float, d_half_w: float) -> bool:
    return 0.10 <= px <= step_x_max and -(d_half_w + 0.012) <= py <= -(d_half_w - 0.065)


def _step_hit(px: float, py: float, step_x_max: float, close_x_max: float, d_half_w: float, fit: dict) -> bool:
    if fit["fr_step_ahead"] or not _in_step_window(px, py, step_x_max, d_half_w):
        return False
    if fit["has_lds_wall"]:
        return (-py) < (fit["fit_ry_zero"] + fit["fit_slope"] * px) - 0.022
    return px <= close_x_max and py >= -(d_half_w - 0.004)


def _finalize_protrusions(fit: dict, along_rem: float, d_goal: float, t_front: float, fr_intrude_hits: int):
    near_end = along_rem <= 0.52 or d_goal <= 0.52 or fit["front_box_x"] <= (t_front + 0.32)
    fit["fr_intrude"] = (not near_end) and (fr_intrude_hits >= 2)
    if near_end:
        fit["fr_step_ahead"] = False


def _check_protrusion_sample(esp, deg: int, r: float, ang: float, step_x_max: float, close_x_max: float, fit: dict):
    _check_front_box(esp, r * math.cos(ang), r * math.sin(ang), fit)
    if _is_masked_post(deg):
        return 0, 0
    ang_w = ang - math.atan2(0.0135, r)
    px, py = r * math.cos(ang_w), r * math.sin(ang_w)
    intrude = int(_intrude_hit(px, -py, esp.cfg.turret_to_front_m, esp.cfg.d_half_w, fit))
    step = int(_step_hit(px, py, step_x_max, close_x_max, esp.cfg.d_half_w, fit))
    return intrude, step


def _scan_protrusions(esp, use_full: bool, along_rem: float, d_goal: float, fit: dict):
    t_front = esp.cfg.turret_to_front_m
    step_x_max, close_x_max = t_front + 0.28, t_front + 0.14
    fr_step_hits = fr_intrude_hits = 0
    for deg, r, ang in _iter_samples(esp, use_full):
        di, ds = _check_protrusion_sample(esp, deg, r, ang, step_x_max, close_x_max, fit)
        fr_intrude_hits += di
        fr_step_hits += ds
    fit["fr_step_ahead"] = fit["fr_step_ahead"] or (fr_step_hits >= 2)
    _finalize_protrusions(fit, along_rem, d_goal, t_front, fr_intrude_hits)


def analyze_lds_wall(esp, psi_wall: float, along_rem: float, d_goal: float) -> dict:
    """Compute LDS wall fit, gaps, front_box_x, fr_intrude, and fr_step_ahead."""
    fit = _empty_fit(psi_wall)
    if not esp.has_lds:
        return fit
    use_full = esp.lds_ranges is not None and len(esp.lds_ranges) == 360
    fit.update(_ols_fit_right_wall(esp, _collect_pts(esp, use_full), psi_wall, inlier_tol=0.05))
    _scan_protrusions(esp, use_full, along_rem, d_goal, fit)
    return fit
