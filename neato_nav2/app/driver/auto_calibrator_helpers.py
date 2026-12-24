# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure helpers for AutoCalibrator to keep complexity low and file size compact."""

import math

import numpy as np


def finite_col(samples: list, idx: int) -> list:
    out = []
    for row in samples:
        v = float(row[idx])
        if math.isfinite(v):
            out.append(v)
    return out


def median_clamped(vals: list, lo: float, hi: float) -> float:
    return round(float(np.clip(np.median(vals), lo, hi)), 3) if vals else 0.0


def front_bumper_hit(b: dict) -> bool:
    return bool(b.get("LFRONT") or b.get("RFRONT"))


def right_ir_in_range(d_right_m, ir_mm: float) -> bool:
    return d_right_m is not None and 0.15 <= d_right_m <= 0.42 and 0.0 < ir_mm < 230.0


def odom_check_ready(r0, aborted: bool) -> bool:
    return r0 is not None and r0 >= 0.70 and not aborted


def rotate_ok(res) -> bool:
    return bool((res or {}).get("success", False))


def wait_fresh_scan(driver, timeout: float = 1.5) -> None:
    if hasattr(driver, "_wait_fresh_scan"):
        driver._wait_fresh_scan(timeout=timeout)


def back_off_front_wall(driver, aborted: bool, arc_min_fn) -> None:
    if not aborted and arc_min_fn(getattr(driver, "last_ranges", []), 155, 205) >= 0.28:
        driver.execute_move_primitive(-0.10, 0.08, stop_on_obstacle=True)


def apply_right_wall_ir(driver, d_right_m: float, ir_mm: float, b: dict, cand: dict, analyze_fn, fit_fn, lds_pts_fn, log_fn) -> None:
    if b.get("RSIDE"):
        rw = analyze_fn([ir_mm], scan_pts=lds_pts_fn(driver.last_ranges))
        cand["d_half_w"] = float(rw.get("d_half_w_est_m", cand["d_half_w"]))
    fit = fit_fn([(d_right_m * 1000.0, ir_mm)], float(cand["d_half_w"]) * 1000.0)
    cand["wall_sensor_zero_mm"] = float(fit["wall_sensor_zero_mm"])
    log_fn(driver, f"Phase 2 right wall IR: d_right={d_right_m:.3f}m ir={ir_mm:.1f}mm zero={cand['wall_sensor_zero_mm']:.2f}mm")


def compute_odom_scale(driver, r0: float, ox0: float, oy0: float, arc_median_fn, scale_fn, log_fn):
    r1 = arc_median_fn(getattr(driver, "last_ranges", []), -5, 5)
    d_odom = math.hypot(float(getattr(driver, "odom_x", 0.0)) - ox0, float(getattr(driver, "odom_y", 0.0)) - oy0)
    scale = scale_fn(d_odom, abs(r0 - r1)) if r1 is not None else None
    log_fn(driver, f"Phase 3 odom check: d_odom={d_odom:.3f}m r0={r0:.3f}m r1={r1} scale={scale}")
    return scale


def valid_range_in(r: float, lo: float, hi: float) -> bool:
    return math.isfinite(r) and lo <= r <= hi


def run_step_continues(cur: list, r: float, ok: bool) -> bool:
    return ok and (not cur or abs(r - cur[-1][1]) <= 0.12)


def corner_split_ready(pts: list, i: int, start: int, step: int, max_turn_deg: float, turn_fn) -> bool:
    return turn_fn(pts, i, step) > max_turn_deg and (i - start) >= 12


def run_fit_pts(pts: list):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    swap = (max(ys) - min(ys)) > (max(xs) - min(xs))
    return xs, ys, swap, ([(y, x) for x, y in pts] if swap else pts)


def wall_rms_and_span(fit_pts: list, m: float, b: float, denom: float, pts: list) -> tuple:
    rms = math.sqrt(sum((y - (m * x + b)) ** 2 for x, y in fit_pts) / len(fit_pts)) / denom
    return rms, math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])


def wall_cands_from_run(run: list, split_fn, fit_fn, min_width_m: float, max_rms_m: float) -> list:
    out = []
    for seg in split_fn(run):
        info = fit_fn(seg, min_width_m, max_rms_m)
        if info is not None:
            out.append(info)
    return out


def assign_validated_kin(out: dict, k: str, v, bounds: dict, bound_fn) -> None:
    if k in bounds:
        if (fv := bound_fn(k, v)) is not None:
            out[k] = fv
    elif k in ("lds_is_cw", "rms_residual_mm", "calibrated_at") and v is not None:
        out[k] = v


def arc_vals(ranges: list, lo_deg: int, hi_deg: int, lo_m: float, hi_m: float) -> list:
    vals = []
    for d in range(lo_deg, hi_deg + 1):
        r = float(ranges[d % 360])
        if valid_range_in(r, lo_m, hi_m):
            vals.append(r)
    return vals


def ranges_short(ranges: list) -> bool:
    return not ranges or len(ranges) < 360


def copy_spin_fields(cand: dict, sp: dict) -> None:
    for k in ("wheel_base_m", "laser_x_offset", "laser_y_offset", "lds_is_cw", "rms_residual_mm"):
        if k in sp:
            cand[k] = sp[k]


def back_off_for_spin(driver, ranges: list, arc_min_fn) -> bool:
    if arc_min_fn(ranges, 155, 205) < 0.35:
        return False
    mv = driver.execute_move_primitive(-0.18, 0.08, stop_on_obstacle=True)
    if not (mv or {}).get("success", False):
        return False
    wait_fresh_scan(driver, timeout=1.5)
    return True


def back_off_rear_wall(driver, arc_min_fn) -> None:
    if arc_min_fn(getattr(driver, "last_ranges", []), -10, 10) >= 0.30:
        driver.execute_move_primitive(0.18, 0.08, stop_on_obstacle=True)


def run_side_and_rear_cal(cal, driver, world_yaw: float, cand: dict) -> None:
    if not cal._aborted(driver):
        cal._cal_right_wall(driver, world_yaw, cand)
    if not cal._aborted(driver):
        cal._cal_rear_wall(driver, world_yaw, cand)

