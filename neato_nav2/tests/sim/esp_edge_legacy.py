# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Legacy firmware (alpha68, alpha69, alpha71) edge wall-following controllers for SITL."""

import math

from .config import clamp, ensure_ros_stubs

ensure_ros_stubs()
from coverage_planner import _wrap_angle  # noqa: E402


def _psi_from_gap_err(gap_err: float, k_pos: float, pos_cap: float, k_neg: float, neg_cap: float) -> float:
    if gap_err >= 0.0:
        return -clamp(math.atan2(k_pos * gap_err, 1.0), 0.0, pos_cap)
    return clamp(math.atan2(-k_neg * gap_err, 1.0), 0.0, neg_cap)


def edge_wall_control_alpha68(esp, fit: dict, ctx: dict, vt: float, wt: float) -> tuple:
    zero_mm = esp.cfg.ir_zero_mm
    ir_valid = (zero_mm - 12.0) <= esp.wall_sensor_mm <= (zero_mm + 90.0)
    psi_wall, ang_e = ctx["psi_wall"], fit["angle_err_68"]
    if ctx["approaching_corner"] and ctx["wall_aligned"]:
        vt = min(vt, clamp(0.30 * max(0.0, ctx["along_rem"]) + 0.025, 0.040, 0.09))
        if ir_valid:
            gap_m = max(0.0, (esp.wall_sensor_mm - zero_mm) * 0.001)
            psi_des = clamp(6.0 * (0.026 - gap_m), 0.0, 0.20) if gap_m < 0.026 else 0.0
            wt = clamp(2.4 * _wrap_angle(psi_des - psi_wall) + 1.2 * ang_e, -0.14, 0.24)
            esp.prev_edge_gap_m = gap_m
        else:
            hi = 0.18 if fit["has_lds_wall"] else 0.14
            extra = 1.2 * ang_e if fit["has_lds_wall"] else 0.0
            wt = clamp(2.4 * _wrap_angle(0.0 - psi_wall) + extra, -0.14, hi)
            esp.prev_edge_gap_m = -1.0
        return vt, wt
    if not ctx["in_straight"]:
        esp.prev_edge_gap_m = -1.0
        return vt, wt
    return _a68_straight(esp, fit, ctx, ir_valid, zero_mm, vt, wt)


def _a68_straight(esp, fit: dict, ctx: dict, ir_valid: bool, zero_mm: float, vt: float, wt: float) -> tuple:
    target_gap = 0.032
    psi_wall, ang_e, cte = ctx["psi_wall"], fit["angle_err_68"], ctx["cte"]
    if ir_valid:
        gap_m = max(0.0, (esp.wall_sensor_mm - zero_mm) * 0.001)
        psi_des = _psi_from_gap_err(gap_m - target_gap, 2.6, 0.21, 7.0, 0.26)
        w_wall = clamp(2.4 * _wrap_angle(psi_des - psi_wall) + 1.2 * ang_e, -0.22, 0.28)
        if fit["fr_intrude"]:
            w_wall, vt = max(w_wall, 0.28), min(vt, 0.08)
        elif gap_m < 0.018:
            w_wall, vt = max(w_wall, 0.14), min(vt, 0.08)
        elif gap_m < 0.024:
            vt = min(vt, 0.10)
        wt = w_wall if cte <= 0.12 else clamp(0.55 * wt + 0.45 * w_wall, -0.35, 0.35)
        esp.prev_edge_gap_m = gap_m
        return clamp(vt, 0.08, 0.12), wt
    esp.prev_edge_gap_m = -1.0
    if fit["has_lds_wall"] and fit["lds_right_gap_m"] <= 0.24 and cte <= 0.16:
        psi_des = _psi_from_gap_err(fit["lds_right_gap_m"] - target_gap, 2.0, 0.21, 6.0, 0.24)
        wt = clamp(2.4 * _wrap_angle(psi_des - psi_wall) + 1.2 * ang_e, -0.20, 0.24)
        if fit["fr_intrude"]:
            return min(vt, 0.08), max(wt, 0.28)
        return clamp(vt, 0.08, 0.12), wt
    if fit["fr_intrude"]:
        return min(vt, 0.08), max(wt, 0.28)
    return vt, wt


def _a69_straight(esp, fit: dict, ctx: dict, eff_psi: float, ir_valid: bool, fw_zero_mm: float, vt: float, wt: float) -> tuple:
    lds_valid = fit["has_lds_wall"] and fit["lds_right_gap_m"] <= 0.22
    if not (ir_valid or lds_valid):
        esp.prev_edge_gap_m = -1.0
        return (min(vt, 0.08), max(wt, 0.16)) if fit["fr_intrude"] else (vt, wt)
    raw_gap = max(0.0, (esp.wall_sensor_mm - fw_zero_mm) * 0.001) if ir_valid else fit["lds_right_gap_m"]
    gap_m = (0.55 * raw_gap + 0.45 * esp.prev_edge_gap_m) if esp.prev_edge_gap_m >= 0.0 else raw_gap
    esp.prev_edge_gap_m = gap_m
    psi_des = _psi_from_gap_err(gap_m - 0.032, 1.8, 0.18, 4.5, 0.22)
    w_wall = clamp(1.8 * _wrap_angle(psi_des - eff_psi), -0.18, 0.22)
    vt, w_wall = _a69_clamp(fit, gap_m, w_wall, vt)
    wt = w_wall if ctx["cte"] <= 0.25 else clamp(0.55 * wt + 0.45 * w_wall, -0.30, 0.30)
    return clamp(vt, 0.08, 0.12), wt


def _a69_clamp(fit: dict, gap_m: float, w_wall: float, vt: float) -> tuple:
    if fit["fr_intrude"]:
        return min(vt, 0.08), max(w_wall, 0.16)
    if gap_m < 0.010:
        return min(vt, 0.08), max(w_wall, 0.10)
    if gap_m < 0.020:
        return min(vt, 0.095), w_wall
    return vt, w_wall


def edge_wall_control_alpha69(esp, fit: dict, ctx: dict, vt: float, wt: float) -> tuple:
    eff_psi = fit["theta_wall"] if fit["has_lds_wall"] else ctx["psi_wall"]
    zero_mm = esp.cfg.ir_zero_mm
    fw_zero_mm = 50.0 if zero_mm < 1.0 else zero_mm
    ir_valid = (fw_zero_mm - 12.0) <= esp.wall_sensor_mm <= (fw_zero_mm + 70.0)
    if ctx["approaching_corner"] and ctx["wall_aligned"]:
        vt = min(vt, clamp(0.30 * max(0.0, ctx["along_rem"]) + 0.025, 0.040, 0.09))
        if ir_valid:
            gap_m = max(0.0, (esp.wall_sensor_mm - fw_zero_mm) * 0.001)
            psi_des = clamp(4.5 * (0.024 - gap_m), 0.0, 0.16) if gap_m < 0.024 else 0.0
            esp.prev_edge_gap_m = gap_m
            return vt, clamp(1.8 * _wrap_angle(psi_des - eff_psi), -0.14, 0.20)
        esp.prev_edge_gap_m = -1.0
        return vt, clamp(1.8 * _wrap_angle(0.0 - eff_psi), -0.14, 0.16)
    if not ctx["in_straight"]:
        esp.prev_edge_gap_m = -1.0
        return vt, wt
    return _a69_straight(esp, fit, ctx, eff_psi, ir_valid, fw_zero_mm, vt, wt)


def edge_wall_control_alpha71(esp, fit: dict, ctx: dict, vt: float, wt: float) -> tuple:
    eff_psi = fit["theta_wall"] if fit["has_lds_wall"] else ctx["psi_wall"]
    zero_mm = esp.cfg.ir_zero_mm
    ir_valid = max(0.0, zero_mm - 12.0) <= esp.wall_sensor_mm <= (zero_mm + 120.0)
    if ctx["approaching_corner"] and ctx["wall_aligned"]:
        vt = min(vt, clamp(0.30 * max(0.0, ctx["along_rem"]) + 0.025, 0.040, 0.09))
        if ir_valid:
            gap_m = max(0.0, (esp.wall_sensor_mm - zero_mm) * 0.001)
            psi_des = clamp(4.5 * (0.016 - gap_m), 0.0, 0.16) if gap_m < 0.016 else 0.0
            wt = clamp(2.0 * _wrap_angle(psi_des - eff_psi), -0.06, 0.20)
            esp.prev_edge_gap_m = gap_m
        else:
            wt = clamp(2.0 * _wrap_angle(0.0 - eff_psi), -0.06, 0.16)
            esp.prev_edge_gap_m = -1.0
        return (min(vt, 0.075), max(wt, 0.26)) if fit["fr_intrude"] else (vt, wt)
    if not ctx["in_straight"]:
        esp.prev_edge_gap_m = -1.0
        return vt, wt
    return _a71_straight(esp, fit, ctx, eff_psi, ir_valid, zero_mm, vt, wt)


def _a71_no_sensor(fit: dict, vt: float, wt: float) -> tuple:
    if fit["fr_intrude"]:
        return min(vt, 0.075), max(wt, 0.26)
    if fit["fr_step_ahead"]:
        return min(vt, 0.080), max(wt, 0.24)
    return vt, wt


def _a71_straight(esp, fit: dict, ctx: dict, eff_psi: float, ir_valid: bool, zero_mm: float, vt: float, wt: float) -> tuple:
    lds_valid = fit["has_lds_wall"] and fit["lds_right_gap_m"] <= 0.22
    if not (ir_valid or lds_valid):
        esp.prev_edge_gap_m = -1.0
        return _a71_no_sensor(fit, vt, wt)
    ir_gap = max(0.0, (esp.wall_sensor_mm - zero_mm) * 0.001)
    lds_gap = fit["lds_right_gap_m"]
    raw_gap = (min(ir_gap, lds_gap) if (fit["has_lds_wall"] and lds_gap < 0.012) else ir_gap) if ir_valid else lds_gap
    gap_m = (0.55 * raw_gap + 0.45 * esp.prev_edge_gap_m) if esp.prev_edge_gap_m >= 0.0 else raw_gap
    esp.prev_edge_gap_m = gap_m
    gap_err = gap_m - 0.020
    w_wall = clamp(2.0 * _wrap_angle(_psi_from_gap_err(gap_err, 3.2, 0.22, 4.5, 0.22) - eff_psi), -0.20, 0.24)
    if esp.has_lds and not fit["has_lds_wall"]:
        vt, wt = _apply_guard_only(fit, gap_m, gap_err, w_wall, vt, wt)
    else:
        vt, w_wall = _apply_guard_wall(fit, gap_m, w_wall, vt)
        wt = w_wall if ctx["cte"] <= 0.25 else clamp(0.55 * wt + 0.45 * w_wall, -0.30, 0.30)
    return clamp(vt, 0.08, 0.12), wt


def _apply_guard_only(fit: dict, gap_m: float, gap_err: float, w_wall: float, vt: float, wt: float) -> tuple:
    if fit["fr_intrude"]:
        return min(vt, 0.075), max(wt, 0.26)
    if fit["fr_step_ahead"]:
        return min(vt, 0.080), max(wt, 0.24)
    if gap_m < 0.008:
        return min(vt, 0.08), max(wt, 0.12)
    if gap_err < 0.0:
        return (min(vt, 0.095) if gap_m < 0.014 else vt), max(wt, w_wall)
    return vt, wt


def _apply_guard_wall(fit: dict, gap_m: float, w_wall: float, vt: float) -> tuple:
    if fit["fr_intrude"]:
        return min(vt, 0.075), max(w_wall, 0.26)
    if fit["fr_step_ahead"]:
        return min(vt, 0.080), max(w_wall, 0.24)
    if gap_m < 0.008:
        return min(vt, 0.08), max(w_wall, 0.12)
    if gap_m < 0.014:
        return min(vt, 0.095), w_wall
    return vt, w_wall
