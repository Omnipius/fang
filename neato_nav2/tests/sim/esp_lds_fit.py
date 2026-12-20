# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""LDS right-wall line fitting and front-box/protrusion scan helpers for VirtualEspController."""

import math

from .config import clamp, ensure_ros_stubs

ensure_ros_stubs()
from coverage_planner import _wrap_angle  # noqa: E402

MODERN_FWS = ("alpha80", "alpha83", "alpha86", "alpha87", "alpha88", "alpha90", "alpha91")
FWS_83_PLUS = ("alpha83", "alpha86", "alpha87", "alpha88", "alpha90", "alpha91")
FWS_86_PLUS = ("alpha86", "alpha87", "alpha88", "alpha90", "alpha91")
FWS_87_PLUS = ("alpha87", "alpha88", "alpha90", "alpha91")
FWS_88_PLUS = ("alpha88", "alpha90", "alpha91")
FWS_90_PLUS = ("alpha90", "alpha91")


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
        "angle_err_68": 0.0,
    }


def _iter_modern_samples(esp, use_full: bool):
    if use_full:
        for deg in range(0, 360, 2):
            r = float(esp.lds_ranges[deg])
            if 0.160 <= r <= 5.050:
                yield deg, r, math.radians(deg)
    else:
        for idx_d in range(72):
            r = float(esp.lds_ring[idx_d])
            if r < 9.0 and 0.160 <= r <= 5.050:
                yield idx_d * 5 + 2, r, (idx_d * 5.0 + 2.5) * (math.pi / 180.0)


def _is_masked_post(deg: int) -> bool:
    return (248 <= deg <= 258) or (294 <= deg <= 302)


def _build_fit_result(esp, slope: float, ry_zero: float, prop_th: float, wall_odom_yaw: float, use_center_front: bool) -> dict:
    fit_th = math.atan(slope)
    dx_o = esp.plant.odom_x - esp.lds_scan_odom_x
    dy_o = esp.plant.odom_y - esp.lds_scan_odom_y
    lat_away = -dx_o * math.sin(wall_odom_yaw) + dy_o * math.cos(wall_odom_yaw)
    d_half_w = esp.cfg.d_half_w
    res = {"has_lds_wall": True, "fit_ry_zero": ry_zero, "fit_slope": slope, "theta_wall": clamp(prop_th, -0.50, 0.50)}
    if use_center_front:
        ry_center = ry_zero - slope * esp.cfg.laser_x_offset
        ry_front = ry_zero + slope * (esp.cfg.d_front_x - esp.cfg.laser_x_offset)
        gap_center = max(0.0, ry_center * math.cos(fit_th) - d_half_w + lat_away)
        gap_front = max(0.0, ry_front * math.cos(fit_th) - d_half_w + lat_away)
        res.update({"lds_center_gap_m": gap_center, "lds_front_gap_m": gap_front, "lds_right_gap_m": min(gap_center, gap_front)})
    else:
        res["lds_right_gap_m"] = max(0.0, ry_zero * math.cos(fit_th) - d_half_w + lat_away)
    return res


def _line_fit_stats(inl: list) -> tuple:
    mean_x = sum(p[0] for p in inl) / len(inl)
    mean_y = sum(p[1] for p in inl) / len(inl)
    sxx = sum((p[0] - mean_x) ** 2 for p in inl)
    if sxx <= 0.004:
        return None
    slope = sum((p[0] - mean_x) * (p[1] - mean_y) for p in inl) / sxx
    ry_zero = mean_y - slope * mean_x
    rms_err = math.sqrt(sum((ry_i - (ry_zero + slope * px_i)) ** 2 for px_i, ry_i in inl) / len(inl))
    return slope, ry_zero, rms_err


def _select_wall_inliers(rw_pts: list, inlier_tol: float) -> list:
    if len(rw_pts) < 4:
        return []
    ry_med = sorted(p[1] for p in rw_pts)[len(rw_pts) // 2]
    inl = [(px_i, ry_i) for px_i, ry_i in rw_pts if abs(ry_i - ry_med) <= inlier_tol]
    if len(inl) < 4 or (max(p[0] for p in inl) - min(p[0] for p in inl)) < 0.14:
        return []
    return inl


def _ols_fit_right_wall(esp, rw_pts: list, psi_wall: float, inlier_tol: float, use_center_front: bool) -> dict:
    inl = _select_wall_inliers(rw_pts, inlier_tol)
    stats = _line_fit_stats(inl) if inl else None
    if stats is None:
        return {}
    slope, ry_zero, rms_err = stats
    wall_odom_yaw = _wrap_angle(esp.lds_scan_odom_th - math.atan(slope))
    prop_th = _wrap_angle(esp.plant.odom_th - wall_odom_yaw)
    if rms_err > 0.028 or abs(_wrap_angle(prop_th - psi_wall)) > 0.35:
        return {}
    return _build_fit_result(esp, slope, ry_zero, prop_th, wall_odom_yaw, use_center_front)


def _modern_collect_pts(esp, use_full: bool, is_86: bool, fit: dict) -> list:
    d_half_w, t_front = esp.cfg.d_half_w, esp.cfg.turret_to_front_m
    rw_pts = []
    for deg, r, ang in _iter_modern_samples(esp, use_full):
        if not is_86:
            _legacy_modern_boxes(r * math.cos(ang), r * math.sin(ang), d_half_w, t_front, fit)
        if _is_masked_post(deg):
            continue
        ang_w = ang - math.atan2(0.0135, r)
        px_w, ry_w = r * math.cos(ang_w), -(r * math.sin(ang_w))
        if -0.26 <= px_w <= 0.34 and (d_half_w - 0.02) <= ry_w <= (d_half_w + 0.28) and len(rw_pts) < 64:
            rw_pts.append((px_w, ry_w))
    return rw_pts


def _legacy_modern_boxes(px: float, py: float, d_half_w: float, t_front: float, fit: dict):
    if px > 0.05 and -(d_half_w - 0.004) <= py <= (d_half_w + 0.010) and px < fit["front_box_x"]:
        fit["front_box_x"] = px
    if 0.08 <= px <= (t_front + 0.08) and -(d_half_w - 0.002) <= py <= -(d_half_w - 0.045):
        fit["fr_intrude"] = True


def _modern_protrusion_hit(px: float, py: float, ry_pt: float, is_86: bool, close_x_max: float, d_half_w: float, fit: dict) -> bool:
    if is_86:
        if fit["has_lds_wall"]:
            return ry_pt < (fit["fit_ry_zero"] + fit["fit_slope"] * px) - 0.022
        return px <= close_x_max and py >= -(d_half_w - 0.004)
    if fit["has_lds_wall"] and ry_pt < (fit["fit_ry_zero"] + fit["fit_slope"] * px) - 0.018:
        return True
    return px <= close_x_max and py >= -(d_half_w + 0.004)


def _modern_check_front_box(esp, px_raw: float, py_raw: float, is_87: bool, fit: dict):
    d_half_w = esp.cfg.d_half_w
    fb_ry = -(d_half_w - 0.022) if (is_87 and px_raw > 0.14) else -(d_half_w - 0.004)
    if px_raw > 0.05 and fb_ry <= py_raw <= (d_half_w + 0.010):
        on_rw = fit["has_lds_wall"] and py_raw < -0.05 and (
            (-py_raw) >= (fit["fit_ry_zero"] + fit["fit_slope"] * px_raw) - 0.025
        )
        if not on_rw and px_raw < fit["front_box_x"]:
            fit["front_box_x"] = px_raw


def _intrude_hit_86(px: float, ry_pt: float, t_front: float, d_half_w: float, fit: dict) -> bool:
    if not (0.08 <= px <= (t_front + 0.08) and (d_half_w - 0.045) <= ry_pt <= (d_half_w - 0.002)):
        return False
    if fit["has_lds_wall"]:
        return ry_pt < (fit["fit_ry_zero"] + fit["fit_slope"] * px) - 0.022
    return ry_pt <= (d_half_w - 0.004)


def _step_hit_modern(px: float, py: float, is_86: bool, step_x_max: float, close_x_max: float, d_half_w: float, fit: dict) -> bool:
    if fit["fr_step_ahead"] or not (0.10 <= px <= step_x_max and -(d_half_w + 0.012) <= py <= -(d_half_w - 0.065)):
        return False
    return _modern_protrusion_hit(px, py, -py, is_86, close_x_max, d_half_w, fit)


def _finalize_86_protrusions(fit: dict, along_rem: float, d_goal: float, t_front: float, fr_intrude_hits: int):
    near_end = along_rem <= 0.52 or d_goal <= 0.52 or fit["front_box_x"] <= (t_front + 0.32)
    fit["fr_intrude"] = (not near_end) and (fr_intrude_hits >= 2)
    if near_end:
        fit["fr_step_ahead"] = False


def _modern_scan_protrusions(esp, use_full: bool, along_rem: float, d_goal: float, fit: dict):
    fw = esp.cfg.firmware_version
    is_83_plus, is_86, is_87 = fw in FWS_83_PLUS, fw in FWS_86_PLUS, fw in FWS_87_PLUS
    d_half_w, t_front = esp.cfg.d_half_w, esp.cfg.turret_to_front_m
    step_x_max, close_x_max = t_front + 0.28, t_front + 0.14
    fr_step_hits, fr_intrude_hits = 0, 0
    for deg, r, ang in _iter_modern_samples(esp, use_full):
        if is_83_plus:
            _modern_check_front_box(esp, r * math.cos(ang), r * math.sin(ang), is_87, fit)
        if _is_masked_post(deg):
            continue
        ang_w = ang - math.atan2(0.0135, r)
        px, py = r * math.cos(ang_w), r * math.sin(ang_w)
        if is_86 and _intrude_hit_86(px, -py, t_front, d_half_w, fit):
            fr_intrude_hits += 1
        if _step_hit_modern(px, py, is_86, step_x_max, close_x_max, d_half_w, fit):
            fr_step_hits += 1
            if fr_step_hits >= 2:
                fit["fr_step_ahead"] = True
                if not is_83_plus:
                    break
    if is_86:
        _finalize_86_protrusions(fit, along_rem, d_goal, t_front, fr_intrude_hits)


def _update_box_and_intrude(px: float, py: float, d_half_w: float, t_front: float, intr_lo: float, intr_hi: float, fit: dict):
    if px > 0.05 and -(d_half_w - 0.004) <= py <= (d_half_w + 0.010) and px < fit["front_box_x"]:
        fit["front_box_x"] = px
    if 0.08 <= px <= intr_hi and -(d_half_w + intr_lo) <= py <= -(d_half_w - 0.045):
        fit["fr_intrude"] = True


def _fit_alpha68(esp, fit: dict):
    d_half_w, t_front = esp.cfg.d_half_w, esp.cfg.turret_to_front_m
    y_fr, y_rr = 9.9, 9.9
    for b in range(72):
        r = esp.lds_ring[b]
        if r >= 9.0:
            continue
        ang = (b * 5.0 + 2.5) * (math.pi / 180.0)
        px, py = r * math.cos(ang), r * math.sin(ang)
        _update_box_and_intrude(px, py, d_half_w, t_front, 0.014, t_front + 0.10, fit)
        ry_abs = -py
        if (d_half_w - 0.02) <= ry_abs <= (d_half_w + 0.26):
            if 0.02 <= px <= 0.22:
                y_fr = min(y_fr, ry_abs)
            if -0.18 <= px <= -0.02:
                y_rr = min(y_rr, ry_abs)
    if y_fr < 1.0 and y_rr < 1.0 and abs(y_fr - y_rr) <= 0.12:
        fit["has_lds_wall"] = True
        fit["angle_err_68"] = clamp(y_rr - y_fr, -0.08, 0.08)
        fit["lds_right_gap_m"] = max(0.0, 0.5 * (y_fr + y_rr) - d_half_w)


def _fit_alpha69_71(esp, psi_wall: float, fit: dict):
    d_half_w, t_front = esp.cfg.d_half_w, esp.cfg.turret_to_front_m
    rw_pts = []
    for b in range(72):
        r = esp.lds_ring[b]
        if r >= 9.0:
            continue
        ang = (b * 5.0 + 2.5) * (math.pi / 180.0)
        px, py = r * math.cos(ang), r * math.sin(ang)
        _update_box_and_intrude(px, py, d_half_w, t_front, -0.002, t_front + 0.08, fit)
        ry_abs = -py
        if -0.20 <= px <= 0.24 and (d_half_w - 0.02) <= ry_abs <= (d_half_w + 0.28) and len(rw_pts) < 32:
            rw_pts.append((px, ry_abs))
    fit.update(_ols_fit_right_wall(esp, rw_pts, psi_wall, 0.05, esp.cfg.firmware_version != "alpha69"))
    _scan_ring_protrusions(esp, d_half_w, t_front, fit)


def _scan_ring_protrusions(esp, d_half_w: float, t_front: float, fit: dict):
    step_x_max, close_x_max = t_front + 0.28, t_front + 0.14
    for b in range(72):
        r = esp.lds_ring[b]
        if r >= 9.0:
            continue
        ang = (b * 5.0 + 2.5) * (math.pi / 180.0)
        if _step_hit_modern(r * math.cos(ang), r * math.sin(ang), False, step_x_max, close_x_max, d_half_w, fit):
            fit["fr_step_ahead"] = True
            break


def analyze_lds_wall(esp, psi_wall: float, along_rem: float, d_goal: float) -> dict:
    """Compute LDS wall fit, gaps, front_box_x, fr_intrude, and fr_step_ahead."""
    fit = _empty_fit(psi_wall)
    if not esp.has_lds:
        return fit
    fw = esp.cfg.firmware_version
    if fw in MODERN_FWS:
        use_full = esp.lds_ranges is not None and len(esp.lds_ranges) == 360
        rw_pts = _modern_collect_pts(esp, use_full, fw in FWS_86_PLUS, fit)
        inlier_tol = 0.08 if fw in ("alpha83", "alpha86") else 0.05
        fit.update(_ols_fit_right_wall(esp, rw_pts, psi_wall, inlier_tol, True))
        _modern_scan_protrusions(esp, use_full, along_rem, d_goal, fit)
    elif fw == "alpha68":
        _fit_alpha68(esp, fit)
    else:
        _fit_alpha69_71(esp, psi_wall, fit)
    return fit
