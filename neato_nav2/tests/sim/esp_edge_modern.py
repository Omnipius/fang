# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Modern firmware (alpha80..alpha91) edge wall-following controllers for SITL."""

import math

from .config import clamp, ensure_ros_stubs
from .esp_lds_fit import FWS_86_PLUS, FWS_87_PLUS, FWS_88_PLUS, FWS_90_PLUS

ensure_ros_stubs()
from coverage_planner import _wrap_angle  # noqa: E402


def _flags(esp) -> dict:
    fw = esp.cfg.firmware_version
    return {
        "fw": fw,
        "is_86": fw in FWS_86_PLUS,
        "is_87": fw in FWS_87_PLUS,
        "is_88": fw in FWS_88_PLUS,
        "is_90": fw in FWS_90_PLUS,
        "is_91": fw == "alpha91",
    }


def _fuse_gap_88(ir_valid: bool, ir_gap: float, lds_valid: bool, lds_gap: float, has_lds: bool, is_90: bool) -> float:
    if is_90:
        if lds_valid and ir_valid:
            return min(lds_gap, ir_gap)
        return lds_gap if lds_valid else ir_gap
    if ir_valid:
        return min(ir_gap, lds_gap) if (has_lds and lds_gap < 0.010) else ir_gap
    return lds_gap


def _peel_guard_suppressed(gap_m: float, gap_err: float, w_wall: float, vt: float, wt: float, params: dict) -> tuple:
    if gap_err < 0.0 and ((not params["suppress_wp"]) or gap_m < 0.010):
        return (min(vt, 0.095) if gap_m < params["close_slow"] else vt), max(wt, w_wall)
    return vt, wt


def _apply_peel_guard(fit: dict, gap_m: float, gap_err: float, w_wall: float, vt: float, wt: float, params: dict) -> tuple:
    suppress = params["suppress"]
    base_w = wt if suppress else w_wall
    if fit["fr_intrude"]:
        return min(vt, 0.075), max(base_w, params["w_intr"])
    if fit["fr_step_ahead"]:
        return min(vt, 0.080), max(base_w, params["w_step"])
    if gap_m < params["close_peel"]:
        return min(vt, 0.08), max(base_w, params["peel_w"])
    if suppress:
        return _peel_guard_suppressed(gap_m, gap_err, w_wall, vt, wt, params)
    vt_out = min(vt, 0.095) if gap_m < params["close_slow"] else vt
    wt_out = w_wall if params["cte"] <= 0.25 else clamp(0.55 * wt + 0.45 * w_wall, -0.34, 0.34)
    return vt_out, wt_out


def _corner_approach(esp, fit: dict, ctx: dict, fl: dict, eff_psi: float, ir_valid: bool, w_intr: float, vt: float) -> tuple:
    esp.edge_psi_trim = 0.0
    along_rem = max(0.0, ctx["along_rem"])
    vt = min(vt, clamp(0.28 * along_rem + 0.020, 0.030, 0.085) if fl["is_86"] else clamp(0.30 * along_rem + 0.025, 0.040, 0.09))
    lds_valid_ac = fl["is_90"] and fit["has_lds_wall"] and fit["lds_center_gap_m"] <= 0.22
    if ir_valid or lds_valid_ac:
        ir_gap = max(0.0, (esp.wall_sensor_mm - esp.cfg.ir_zero_mm) * 0.001)
        gap_m = _fuse_gap_88(ir_valid, ir_gap, lds_valid_ac, fit["lds_center_gap_m"], fit["has_lds_wall"], fl["is_90"]) if fl["is_90"] else ir_gap
        psi_des = _corner_psi_des(esp, fit, fl, gap_m, ctx["along_rem"])
        wt = clamp(2.0 * _wrap_angle(psi_des - eff_psi), -0.06, 0.20)
        esp.prev_edge_gap_m = gap_m
    else:
        wt = clamp(2.0 * _wrap_angle(0.0 - eff_psi), -0.06, 0.16)
        esp.prev_edge_gap_m = -1.0
    if fit["fr_intrude"]:
        return min(vt, 0.075), max(wt, w_intr)
    return vt, wt


def _corner_psi_88(esp, fit: dict, fl: dict, gap_m: float, along_rem: float) -> float:
    peel_lim = 0.010 + (esp.edge_graze_cushion_m if fl["is_91"] else 0.0)
    allow_hold = (not fl["is_91"]) or (esp.edge_graze_cushion_m <= 0.001)
    if gap_m < peel_lim:
        psi_des = clamp(5.0 * (peel_lim - gap_m), 0.0, 0.16)
    elif allow_hold and along_rem > 0.06 and 0.016 < gap_m < 0.035:
        psi_des = -clamp(1.8 * (gap_m - 0.012), 0.0, 0.035)
    else:
        psi_des = 0.0
    if fl["is_90"] and fit["has_lds_wall"] and fit["lds_front_gap_m"] < 0.008:
        psi_des = max(psi_des, clamp(4.5 * (0.008 - fit["lds_front_gap_m"]), 0.0, 0.16))
    return psi_des


def _corner_psi_des(esp, fit: dict, fl: dict, gap_m: float, along_rem: float) -> float:
    if fl["is_88"]:
        return _corner_psi_88(esp, fit, fl, gap_m, along_rem)
    c_lim = 0.011 if fl["is_87"] else 0.016
    c_g = 5.0 if fl["is_87"] else 4.5
    return clamp(c_g * (c_lim - gap_m), 0.0, 0.16) if gap_m < c_lim else 0.0


def _deadband(raw_err: float, db: float) -> float:
    if abs(raw_err) < db:
        return 0.0
    return (raw_err - db) if raw_err > 0.0 else (raw_err + db)


def _update_trim_88(esp, fit: dict, fl: dict, gap_m: float, gap_err: float, target_gap: float, dt_e: float, blocked: bool):
    if blocked:
        esp.edge_psi_trim = 0.0
        return
    if gap_m >= 0.055:
        esp.edge_psi_trim *= 0.85
        return
    gain = 0.55 if gap_err > 0.0 else 0.75
    if gap_err != 0.0:
        esp.edge_psi_trim = clamp(esp.edge_psi_trim - gain * gap_err * dt_e, -0.09, 0.05)
    t_chk = target_gap if fl["is_91"] else 0.011
    if (gap_m < t_chk or (fit["has_lds_wall"] and fit["lds_front_gap_m"] < 0.008)) and esp.edge_psi_trim < 0.0:
        esp.edge_psi_trim *= 0.60


def _no_sensor_modern(esp, fit: dict, vt: float, wt: float, extras: dict) -> tuple:
    esp.prev_edge_gap_m = -1.0
    esp.edge_psi_trim = 0.0
    if fit["fr_intrude"]:
        return min(vt, 0.075), max(wt, extras["w_intr"])
    if fit["fr_step_ahead"]:
        return min(vt, 0.080), max(wt, extras["w_step"])
    return vt, wt


def _wall_omega_88(fit: dict, fl: dict, gap_m: float, psi_des: float, psi_cap: float, trim: float, eff_psi: float) -> float:
    arc_thr = 0.024 if fl["is_91"] else 0.028
    psi_in_max = max(0.04, psi_cap) if gap_m > arc_thr else 0.28
    psi_cmd = clamp(psi_des + trim, -psi_in_max, 0.22)
    w_in_lim = -0.20 if (not fit["fr_step_ahead"] and not fit["fr_intrude"] and gap_m > arc_thr) else -0.18
    return clamp(2.0 * _wrap_angle(psi_cmd - eff_psi), w_in_lim, 0.28)


def _straight_88(esp, fit: dict, ctx: dict, fl: dict, eff_psi: float, ir_valid: bool, vt: float, wt: float, extras: dict) -> tuple:
    lds_valid = fit["has_lds_wall"] and fit["lds_center_gap_m"] <= 0.22
    if not (ir_valid or lds_valid):
        return _no_sensor_modern(esp, fit, vt, wt, extras)
    ir_gap = max(0.0, (esp.wall_sensor_mm - esp.cfg.ir_zero_mm) * 0.001)
    raw_gap = _fuse_gap_88(ir_valid, ir_gap, lds_valid, fit["lds_center_gap_m"], fit["has_lds_wall"], fl["is_90"])
    gap_m = (0.55 * raw_gap + 0.45 * esp.prev_edge_gap_m) if esp.prev_edge_gap_m >= 0.0 else raw_gap
    esp.prev_edge_gap_m = gap_m
    gap_err = _deadband(gap_m - extras["target_gap"], 0.0010)
    psi_des, psi_cap = _psi_des_88(esp, fit, fl, gap_m, gap_err)
    no_lds = esp.has_lds and not fit["has_lds_wall"]
    blocked = extras["suppress_wp"] or extras["graze"] or no_lds or fit["fr_intrude"] or fit["fr_step_ahead"]
    _update_trim_88(esp, fit, fl, gap_m, gap_err, extras["target_gap"], extras["dt_e"], blocked)
    w_wall = _wall_omega_88(fit, fl, gap_m, psi_des, psi_cap, esp.edge_psi_trim, eff_psi)
    params = {"suppress": extras["suppress_wp"] or no_lds, "suppress_wp": extras["suppress_wp"], "w_intr": extras["w_intr"], "w_step": extras["w_step"], "peel_w": 0.14, "close_peel": 0.007, "close_slow": 0.010, "cte": ctx["cte"]}
    vt, wt = _apply_peel_guard(fit, gap_m, gap_err, w_wall, vt, wt, params)
    return clamp(vt, 0.06, 0.09), wt


def _psi_des_88_pos(esp, fit: dict, fl: dict, gap_m: float, gap_err: float) -> tuple:
    eff_cg = (min(fit["lds_center_gap_m"], gap_m) if fl["is_90"] else fit["lds_center_gap_m"]) if fit["has_lds_wall"] else gap_m
    base_p = clamp(math.atan2((7.5 if fl["is_91"] else 5.5) * gap_err, 1.0), 0.0, 0.28)
    psi_cap = math.asin(clamp((eff_cg - 0.008) / ((1.15 if fl["is_91"] else 1.35) * float(esp.cfg.d_front_x)), 0.0, 0.22))
    thr_g, thr_c = (0.024, 0.022) if fl["is_91"] else (0.028, 0.026)
    arc_ok = (not fit["fr_step_ahead"]) and (not fit["fr_intrude"]) and gap_m > thr_g and eff_cg > thr_c
    psi_arc = ((0.80 if fl["is_91"] else 0.75) * psi_cap) if arc_ok else 0.0
    return -min(max(base_p, psi_arc), psi_cap), psi_cap


def _psi_des_88(esp, fit: dict, fl: dict, gap_m: float, gap_err: float) -> tuple:
    if gap_err >= 0.0:
        psi_des, psi_cap = _psi_des_88_pos(esp, fit, fl, gap_m, gap_err)
    else:
        psi_des, psi_cap = clamp(math.atan2(-5.0 * gap_err, 1.0), 0.0, 0.18), 0.22
    if fit["has_lds_wall"] and fit["lds_front_gap_m"] < 0.008:
        psi_des = max(psi_des, clamp(4.5 * (0.008 - fit["lds_front_gap_m"]), 0.0, 0.16))
    return psi_des, psi_cap


def _psi_des_pre88_neg(fl: dict, gap_err: float) -> tuple:
    is_only_86 = fl["is_86"] and not fl["is_87"]
    gain = 3.2 if is_only_86 else 4.5
    cap = 0.16 if is_only_86 else (0.18 if fl["is_87"] else 0.22)
    return clamp(math.atan2(-gain * gap_err, 1.0), 0.0, cap), 0.26


def _psi_pos_87(esp, fit: dict, clear: bool, gap_m: float, gap_err: float) -> tuple:
    eff_cg = fit["lds_center_gap_m"] if fit["has_lds_wall"] else gap_m
    base_p = clamp(math.atan2(3.2 * gap_err, 1.0), 0.0, 0.24)
    psi_cap = math.asin(clamp((eff_cg - 0.012) / (1.35 * float(esp.cfg.d_front_x)), 0.0, 0.26))
    arc = (0.85 * psi_cap) if (clear and gap_m > 0.025 and eff_cg > 0.024) else 0.0
    return -min(max(base_p, arc), max(base_p, psi_cap)), psi_cap


def _psi_pos_86(esp, fit: dict, clear: bool, gap_err: float) -> tuple:
    base_p = clamp(math.atan2(2.4 * gap_err, 1.0), 0.0, 0.22)
    ok = clear and fit["has_lds_wall"] and fit["lds_center_gap_m"] > 0.035 and fit["lds_right_gap_m"] >= 0.020
    pc = math.asin(clamp((fit["lds_center_gap_m"] - 0.028) / (1.8 * float(esp.cfg.d_front_x)), 0.0, 0.26)) if ok else 0.0
    return -max(base_p, pc), 0.26


def _psi_des_pre88_pos(esp, fit: dict, fl: dict, gap_m: float, gap_err: float) -> tuple:
    clear = not (fit["fr_step_ahead"] or fit["fr_intrude"])
    if fl["is_87"]:
        return _psi_pos_87(esp, fit, clear, gap_m, gap_err)
    if fl["is_86"]:
        return _psi_pos_86(esp, fit, clear, gap_err)
    if fl["fw"] == "alpha83":
        base_p = clamp(math.atan2(3.2 * gap_err, 1.0), 0.0, 0.20)
        ok = clear and fit["has_lds_wall"] and fit["lds_right_gap_m"] >= 0.018
        pc = math.asin(clamp((min(gap_m, fit["lds_center_gap_m"]) - 0.026) / float(esp.cfg.d_front_x), 0.0, 0.36)) if ok else 0.0
        return -max(base_p, pc), 0.26
    return -clamp(math.atan2(3.2 * gap_err, 1.0), 0.0, 0.20), 0.26


def _psi_des_pre88(esp, fit: dict, fl: dict, gap_m: float, gap_err: float) -> tuple:
    return _psi_des_pre88_neg(fl, gap_err) if gap_err < 0.0 else _psi_des_pre88_pos(esp, fit, fl, gap_m, gap_err)


def _wall_open_pre88(fit: dict, min_cg: float, min_rg: float) -> bool:
    return (not fit["fr_step_ahead"]) and (not fit["fr_intrude"]) and fit["has_lds_wall"] and fit["lds_center_gap_m"] > min_cg and fit["lds_right_gap_m"] >= min_rg


def _wall_omega_pre88(fit: dict, fl: dict, gap_m: float, psi_des: float, psi_cap: float, trim: float, eff_psi: float) -> float:
    if fl["is_87"]:
        psi_cmd = clamp(psi_des + trim, -(max(0.04, psi_cap) if gap_m > 0.025 else 0.26), 0.22)
        clear = (not fit["fr_step_ahead"]) and (not fit["fr_intrude"]) and gap_m > 0.025
        return clamp(1.8 * _wrap_angle(psi_cmd - eff_psi), -0.28 if clear else -0.20, 0.26)
    if fl["is_86"]:
        w_in = -0.24 if _wall_open_pre88(fit, 0.050, 0.020) else -0.18
        return clamp(1.5 * _wrap_angle(clamp(psi_des + trim, -0.28, 0.20) - eff_psi), w_in, 0.24)
    if fl["fw"] == "alpha83":
        w_in = -0.32 if _wall_open_pre88(fit, 0.045, 0.018) else -0.22
        return clamp(2.0 * _wrap_angle(clamp(psi_des + trim, -0.38, 0.24) - eff_psi), w_in, 0.34)
    return clamp(2.0 * _wrap_angle(clamp(psi_des + trim, -0.22, 0.22) - eff_psi), -0.22, 0.24)


def _trim_ok_pre88(fl: dict, gap_m: float) -> bool:
    if fl["is_87"]:
        return gap_m < 0.030
    return (gap_m < 0.055) if fl["fw"] in ("alpha83", "alpha86") else True


def _raw_gap_pre88(esp, fit: dict, ir_valid: bool) -> float:
    lds_gap = fit["lds_right_gap_m"]
    if not ir_valid:
        return lds_gap
    ir_gap = max(0.0, (esp.wall_sensor_mm - esp.cfg.ir_zero_mm) * 0.001)
    return min(ir_gap, lds_gap) if (fit["has_lds_wall"] and lds_gap < 0.012) else ir_gap


def _straight_pre88(esp, fit: dict, ctx: dict, fl: dict, eff_psi: float, ir_valid: bool, vt: float, wt: float, extras: dict) -> tuple:
    lds_valid = fit["has_lds_wall"] and fit["lds_right_gap_m"] <= 0.22
    if not (ir_valid or lds_valid):
        return _no_sensor_modern(esp, fit, vt, wt, extras)
    raw_gap = _raw_gap_pre88(esp, fit, ir_valid)
    gap_m = (0.55 * raw_gap + 0.45 * esp.prev_edge_gap_m) if esp.prev_edge_gap_m >= 0.0 else raw_gap
    esp.prev_edge_gap_m = gap_m
    gap_err = _deadband(gap_m - extras["target_gap"], 0.002 if fl["is_87"] else 0.003)
    psi_des, psi_cap = _psi_des_pre88(esp, fit, fl, gap_m, gap_err)
    no_lds = esp.has_lds and not fit["has_lds_wall"]
    blocked = extras["suppress_wp"] or no_lds or fit["fr_intrude"] or fit["fr_step_ahead"]
    _update_trim_pre88(esp, fl, gap_m, gap_err, extras["dt_e"], (not blocked) and _trim_ok_pre88(fl, gap_m))
    w_wall = _wall_omega_pre88(fit, fl, gap_m, psi_des, psi_cap, esp.edge_psi_trim, eff_psi)
    vt, wt = _apply_peel_guard(fit, gap_m, gap_err, w_wall, vt, wt, _pre88_peel_params(fl, ctx["cte"], extras, no_lds))
    return clamp(vt, 0.06, 0.09), wt


def _pre88_peel_params(fl: dict, cte: float, extras: dict, no_lds: bool) -> dict:
    return {
        "suppress": extras["suppress_wp"] or no_lds,
        "suppress_wp": extras["suppress_wp"],
        "w_intr": extras["w_intr"],
        "w_step": extras["w_step"],
        "peel_w": 0.10 if (fl["is_86"] and not fl["is_87"]) else 0.12,
        "close_peel": 0.007 if fl["is_87"] else 0.008,
        "close_slow": 0.011 if fl["is_87"] else 0.014,
        "cte": cte,
    }


def _modern_extras(esp, ctx: dict, fl: dict, graze: bool, dt_e: float, w_intr: float, w_step: float) -> dict:
    base_gap = 0.011 if fl["is_88"] else (0.012 if fl["is_87"] else 0.018)
    return {
        "target_gap": base_gap + (esp.edge_graze_cushion_m if fl["is_91"] else 0.0),
        "suppress_wp": fl["is_87"] and ((esp.edge_hold_rem_m > 0.0) or (ctx["cte"] > 0.08 and ctx["wt"] > 0.02)),
        "graze": graze,
        "dt_e": dt_e,
        "w_intr": w_intr,
        "w_step": w_step,
    }


def _update_graze_cushion(esp, fl: dict, dt_e: float) -> bool:
    graze = fl["is_91"] and esp.side_graze_until_s > 0.0 and esp.plant.t_s < esp.side_graze_until_s and esp.side_graze_dir > 0.0
    if fl["is_91"] and esp.edge_graze_cushion_m > 0.0 and not graze:
        esp.edge_graze_cushion_m = max(0.0, esp.edge_graze_cushion_m - 0.0005 * dt_e)
    return graze


def edge_wall_control_modern(esp, fit: dict, ctx: dict, vt: float, wt: float) -> tuple:
    fl = _flags(esp)
    dt_e = clamp(float(esp.cfg.dt), 0.02, 0.25)
    graze = _update_graze_cushion(esp, fl, dt_e)
    eff_psi = fit["theta_wall"] if fit["has_lds_wall"] else ctx["psi_wall"]
    w_intr = clamp(2.0 * _wrap_angle(0.22 - eff_psi), 0.0, 0.24) if fl["is_86"] else 0.26
    w_step = clamp(1.8 * _wrap_angle(0.16 - eff_psi), 0.0, 0.18) if fl["is_86"] else 0.24
    zero_mm = esp.cfg.ir_zero_mm
    ir_valid = max(0.0, zero_mm - 12.0) <= esp.wall_sensor_mm <= (zero_mm + 165.0)
    if ctx["approaching_corner"] and ctx["wall_aligned"]:
        return _corner_approach(esp, fit, ctx, fl, eff_psi, ir_valid, w_intr, vt)
    if not ctx["in_straight"]:
        esp.prev_edge_gap_m = -1.0
        esp.edge_psi_trim = 0.0
        return vt, wt
    ctx = {**ctx, "wt": wt}
    extras = _modern_extras(esp, ctx, fl, graze, dt_e, w_intr, w_step)
    fn = _straight_88 if fl["is_88"] else _straight_pre88
    return fn(esp, fit, ctx, fl, eff_psi, ir_valid, vt, wt, extras)
