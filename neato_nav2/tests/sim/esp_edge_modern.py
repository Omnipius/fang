# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Modern firmware edge wall-following controller for SITL."""

import math

from .config import clamp, ensure_ros_stubs

ensure_ros_stubs()
from coverage_planner import _wrap_angle  # noqa: E402


def _fuse_gap(ir_valid: bool, ir_gap: float, lds_valid: bool, lds_gap: float, min_fusion: bool) -> float:
    if lds_valid and ir_valid:
        return min(lds_gap, ir_gap) if min_fusion else ir_gap
    return lds_gap if lds_valid else ir_gap


def _peel_guard_default(gap_m: float, w_wall: float, vt: float, wt: float, params: dict) -> tuple:
    vt_out = min(vt, 0.095) if gap_m < params["close_slow"] else vt
    wt_out = w_wall if params["cte"] <= 0.25 else clamp(0.55 * wt + 0.45 * w_wall, -0.34, 0.34)
    return vt_out, wt_out


def _peel_suppress_guard(gap_m: float, gap_err: float, w_wall: float, vt: float, wt: float, params: dict) -> tuple:
    if gap_err < 0.0 and gap_m < 0.010:
        return (min(vt, 0.095) if gap_m < params["close_slow"] else vt), max(wt, w_wall)
    return vt, wt


def _peel_or_default(gap_m: float, gap_err: float, w_wall: float, vt: float, wt: float, params: dict) -> tuple:
    if params["suppress"]:
        return _peel_suppress_guard(gap_m, gap_err, w_wall, vt, wt, params)
    return _peel_guard_default(gap_m, w_wall, vt, wt, params)


def _apply_peel_guard(fit: dict, gap_m: float, gap_err: float, w_wall: float, vt: float, wt: float, params: dict) -> tuple:
    base_w = wt if params["suppress"] else w_wall
    if fit["fr_intrude"]:
        return min(vt, 0.075), max(base_w, params["w_intr"])
    if fit["fr_step_ahead"]:
        return min(vt, 0.080), max(base_w, params["w_step"])
    if gap_m < params["close_peel"]:
        return min(vt, 0.08), max(base_w, params["peel_w"])
    return _peel_or_default(gap_m, gap_err, w_wall, vt, wt, params)


def _base_corner_psi(gap_m: float, peel_lim: float, allow_hold: bool, along_rem: float) -> float:
    if gap_m < peel_lim:
        return clamp(5.0 * (peel_lim - gap_m), 0.0, 0.16)
    if allow_hold and along_rem > 0.06 and gap_m > 0.016:
        return -clamp(1.2 * (gap_m - 0.012), 0.0, 0.040)
    return 0.0


def _corner_psi_des(esp, fit: dict, gap_m: float, along_rem: float, use_cushion: bool) -> float:
    peel_lim = 0.010 + (esp.edge_graze_cushion_m if use_cushion else 0.0)
    allow_hold = (not use_cushion) or (esp.edge_graze_cushion_m <= 0.001)
    psi_des = _base_corner_psi(gap_m, peel_lim, allow_hold, along_rem)
    if fit["has_lds_wall"] and fit["lds_front_gap_m"] < 0.008:
        psi_des = max(psi_des, clamp(4.5 * (0.008 - fit["lds_front_gap_m"]), 0.0, 0.16))
    return psi_des


def _corner_approach(esp, fit: dict, ctx: dict, eff_psi: float, ir_valid: bool, w_intr: float, vt: float, min_fusion: bool, use_cushion: bool) -> tuple:
    esp.edge_psi_trim = 0.0
    along_rem = max(0.0, ctx["along_rem"])
    vt = min(vt, clamp(0.30 * along_rem + 0.025, 0.040, 0.09))
    lds_valid_ac = fit["has_lds_wall"] and fit["lds_center_gap_m"] <= 0.22
    if ir_valid or lds_valid_ac:
        ir_gap = max(0.0, (esp.wall_sensor_mm - esp.cfg.ir_zero_mm) * 0.001)
        gap_m = _fuse_gap(ir_valid, ir_gap, lds_valid_ac, fit["lds_center_gap_m"], min_fusion)
        psi_des = _corner_psi_des(esp, fit, gap_m, ctx["along_rem"], use_cushion)
        wt = clamp(2.0 * _wrap_angle(psi_des - eff_psi), -0.06, 0.20)
        esp.prev_edge_gap_m = gap_m
    else:
        wt = clamp(2.0 * _wrap_angle(0.0 - eff_psi), -0.06, 0.16)
        esp.prev_edge_gap_m = -1.0
    if fit["fr_intrude"]:
        return min(vt, 0.075), max(wt, w_intr)
    return vt, wt


def _deadband(raw_err: float, db: float) -> float:
    if abs(raw_err) < db:
        return 0.0
    return (raw_err - db) if raw_err > 0.0 else (raw_err + db)


def _should_decay_trim(fit: dict, gap_m: float, target_gap: float) -> bool:
    return gap_m < target_gap or (fit["has_lds_wall"] and fit["lds_front_gap_m"] < 0.008)


def _accumulate_trim(esp, gap_err: float, dt_e: float):
    if gap_err != 0.0:
        gain = 0.55 if gap_err > 0.0 else 0.75
        esp.edge_psi_trim = clamp(esp.edge_psi_trim - gain * gap_err * dt_e, -0.09, 0.05)


def _update_trim(esp, fit: dict, gap_m: float, gap_err: float, target_gap: float, dt_e: float, blocked: bool):
    if blocked:
        esp.edge_psi_trim = 0.0
        return
    if gap_m >= 0.055:
        esp.edge_psi_trim *= 0.85
        return
    _accumulate_trim(esp, gap_err, dt_e)
    if esp.edge_psi_trim < 0.0 and _should_decay_trim(fit, gap_m, target_gap):
        esp.edge_psi_trim *= 0.60


def _psi_arc_ok(fit: dict, gap_m: float, eff_cg: float, use_cushion: bool) -> bool:
    thr_g, thr_c = (0.024, 0.022) if use_cushion else (0.028, 0.026)
    return (not fit["fr_step_ahead"]) and (not fit["fr_intrude"]) and gap_m > thr_g and eff_cg > thr_c


def _psi_arc_term(fit: dict, gap_m: float, eff_cg: float, psi_cap: float, use_cushion: bool) -> float:
    if not _psi_arc_ok(fit, gap_m, eff_cg, use_cushion):
        return 0.0
    return (0.80 if use_cushion else 0.75) * psi_cap


def _psi_des_pos(esp, fit: dict, gap_m: float, gap_err: float, use_cushion: bool) -> tuple:
    eff_cg = min(fit["lds_center_gap_m"], gap_m) if fit["has_lds_wall"] else gap_m
    base_p = clamp(math.atan2((7.5 if use_cushion else 5.5) * gap_err, 1.0), 0.0, 0.28)
    psi_cap = math.asin(clamp((eff_cg - 0.008) / ((1.15 if use_cushion else 1.35) * float(esp.cfg.d_front_x)), 0.0, 0.22))
    psi_arc = _psi_arc_term(fit, gap_m, eff_cg, psi_cap, use_cushion)
    return -min(max(base_p, psi_arc), psi_cap), psi_cap


def _psi_des_straight(esp, fit: dict, gap_m: float, gap_err: float, use_cushion: bool) -> tuple:
    if gap_err >= 0.0:
        psi_des, psi_cap = _psi_des_pos(esp, fit, gap_m, gap_err, use_cushion)
    else:
        psi_des, psi_cap = clamp(math.atan2(-5.0 * gap_err, 1.0), 0.0, 0.18), 0.22
    if fit["has_lds_wall"] and fit["lds_front_gap_m"] < 0.008:
        psi_des = max(psi_des, clamp(4.5 * (0.008 - fit["lds_front_gap_m"]), 0.0, 0.16))
    return psi_des, psi_cap


def _no_sensor_fallback(esp, fit: dict, vt: float, wt: float, w_intr: float, w_step: float) -> tuple:
    esp.prev_edge_gap_m = -1.0
    esp.edge_psi_trim = 0.0
    if fit["fr_intrude"]:
        return min(vt, 0.075), max(wt, w_intr)
    if fit["fr_step_ahead"]:
        return min(vt, 0.080), max(wt, w_step)
    return vt, wt


def _is_graze_active(esp) -> bool:
    return esp.side_graze_until_s > 0.0 and esp.plant.t_s < esp.side_graze_until_s and esp.side_graze_dir > 0.0


def _update_graze_cushion(esp, use_cushion: bool, dt_e: float) -> bool:
    if not use_cushion:
        return False
    graze = _is_graze_active(esp)
    if esp.edge_graze_cushion_m > 0.0 and not graze:
        esp.edge_graze_cushion_m = max(0.0, esp.edge_graze_cushion_m - 0.0005 * dt_e)
    return graze


def _fused_smoothed_gap(esp, fit: dict, ir_valid: bool, lds_valid: bool, min_fusion: bool) -> float:
    ir_gap = max(0.0, (esp.wall_sensor_mm - esp.cfg.ir_zero_mm) * 0.001)
    raw_gap = _fuse_gap(ir_valid, ir_gap, lds_valid, fit["lds_center_gap_m"], min_fusion)
    gap_m = (0.55 * raw_gap + 0.45 * esp.prev_edge_gap_m) if esp.prev_edge_gap_m >= 0.0 else raw_gap
    esp.prev_edge_gap_m = gap_m
    return gap_m


def _straight_trim_blocked(fit: dict, opts: dict, no_lds: bool) -> bool:
    return opts["graze"] or no_lds or fit["fr_intrude"] or fit["fr_step_ahead"]


def _straight_params(no_lds: bool, cte: float) -> dict:
    return {"suppress": no_lds, "w_intr": 0.26, "w_step": 0.24, "peel_w": 0.14, "close_peel": 0.007, "close_slow": 0.010, "cte": cte}


def _straight_target_gap(esp, use_cushion: bool) -> float:
    return 0.011 + (esp.edge_graze_cushion_m if use_cushion else 0.0)


def _straight_control(esp, fit: dict, ctx: dict, eff_psi: float, ir_valid: bool, vt: float, wt: float, opts: dict) -> tuple:
    use_cushion = opts["use_cushion"]
    lds_valid = fit["has_lds_wall"] and fit["lds_center_gap_m"] <= 0.22
    if not (ir_valid or lds_valid):
        return _no_sensor_fallback(esp, fit, vt, wt, 0.26, 0.24)
    gap_m = _fused_smoothed_gap(esp, fit, ir_valid, lds_valid, opts["min_fusion"])
    target_gap = _straight_target_gap(esp, use_cushion)
    gap_err = _deadband(gap_m - target_gap, 0.0010)
    psi_des, psi_cap = _psi_des_straight(esp, fit, gap_m, gap_err, use_cushion)
    no_lds = esp.has_lds and not fit["has_lds_wall"]
    _update_trim(esp, fit, gap_m, gap_err, target_gap, opts["dt_e"], _straight_trim_blocked(fit, opts, no_lds))
    w_wall = _straight_wall_omega(fit, gap_m, psi_des, psi_cap, esp.edge_psi_trim, eff_psi, use_cushion)
    vt, wt = _apply_peel_guard(fit, gap_m, gap_err, w_wall, vt, wt, _straight_params(no_lds, ctx["cte"]))
    return clamp(vt, 0.06, 0.09), wt


def _arc_clear_ahead(fit: dict, gap_m: float, arc_thr: float) -> bool:
    return (not fit["fr_step_ahead"]) and (not fit["fr_intrude"]) and gap_m > arc_thr


def _straight_wall_omega(fit: dict, gap_m: float, psi_des: float, psi_cap: float, trim: float, eff_psi: float, use_cushion: bool) -> float:
    arc_thr = 0.024 if use_cushion else 0.028
    psi_in_max = max(0.04, psi_cap) if gap_m > arc_thr else 0.28
    psi_cmd = clamp(psi_des + trim, -psi_in_max, 0.22)
    w_in_lim = -0.20 if _arc_clear_ahead(fit, gap_m, arc_thr) else -0.18
    return clamp(2.0 * _wrap_angle(psi_cmd - eff_psi), w_in_lim, 0.28)


def edge_wall_control_modern(esp, fit: dict, ctx: dict, vt: float, wt: float) -> tuple:
    """Unified modern wall-following controller with LIDAR/IR fusion and adaptive graze cushion."""
    dt_e = clamp(float(esp.cfg.dt), 0.02, 0.25)
    min_fusion = True
    use_cushion = esp.cfg.firmware_version != "alpha90"
    graze = _update_graze_cushion(esp, use_cushion, dt_e)
    eff_psi = fit["theta_wall"] if fit["has_lds_wall"] else ctx["psi_wall"]
    zero_mm = esp.cfg.ir_zero_mm
    ir_valid = max(0.0, zero_mm - 12.0) <= esp.wall_sensor_mm <= (zero_mm + 165.0)
    if ctx["approaching_corner"] and ctx["wall_aligned"]:
        return _corner_approach(esp, fit, ctx, eff_psi, ir_valid, 0.26, vt, min_fusion, use_cushion)
    if not ctx["in_straight"]:
        esp.prev_edge_gap_m = -1.0
        esp.edge_psi_trim = 0.0
        return vt, wt
    opts = {"min_fusion": min_fusion, "use_cushion": use_cushion, "dt_e": dt_e, "graze": graze}
    return _straight_control(esp, fit, ctx, eff_psi, ir_valid, vt, wt, opts)
