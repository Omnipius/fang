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
