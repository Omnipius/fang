# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure helpers for AutoCalibrator to keep complexity low and file size compact."""

import math

import numpy as np


def finite_col(samples: list, idx: int) -> list:
    return list(filter(math.isfinite, map(lambda row: float(row[idx]), samples)))


def median_clamped(vals: list, lo: float, hi: float) -> float:
    return round(float(np.clip(np.median(vals), lo, hi)), 3) if vals else 0.0


def front_bumper_hit(b: dict) -> bool:
    return bool(b.get("LFRONT") or b.get("RFRONT"))


_SIDE_IR_MARGIN_M = 0.25


def right_ir_in_range(d_right_m, ir_mm: float, d_half_w: float = 0.168) -> bool:
    lo = max(0.08, float(d_half_w) - 0.02)
    hi = max(lo + 0.15, float(d_half_w) + _SIDE_IR_MARGIN_M)
    return d_right_m is not None and lo <= d_right_m <= hi and 0.0 < ir_mm < 230.0


def odom_check_ready(r0, aborted: bool) -> bool:
    return r0 is not None and r0 >= 0.70 and not aborted


def rotate_ok(res) -> bool:
    return bool((res or {}).get("success", False))


def wait_fresh_scan(driver, timeout: float = 1.5) -> None:
    if hasattr(driver, "_wait_fresh_scan"):
        driver._wait_fresh_scan(timeout=timeout)


def sync_saved_kinematics_to_profiles(saved: dict) -> None:
    from robot_profiles import has_robots_file, sync_active_robot_kinematics
    if has_robots_file():
        sync_active_robot_kinematics(saved)


def _turret_extent_front(kin: dict) -> float:
    from chassis_geom import turret_extent_front_m
    return turret_extent_front_m(kin)


def _turret_extent_rear(kin: dict) -> float:
    from chassis_geom import turret_extent_rear_m
    return turret_extent_rear_m(kin)


def cal_turret_extents(driver, cand=None) -> tuple:
    kin = cand if isinstance(cand, dict) else (getattr(driver, "kinematics", None) or {})
    return _turret_extent_front(kin), _turret_extent_rear(kin)


def spin_room_min_m(driver, base=None) -> float:
    from chassis_geom import chassis_swing_radius_m, laser_x_offset_m, laser_y_offset_m
    kin = base if isinstance(base, dict) else (getattr(driver, "kinematics", None) or {})
    lx, ly = laser_x_offset_m(kin), laser_y_offset_m(kin)
    r_swing = chassis_swing_radius_m(kin)
    tf, tr = cal_turret_extents(driver, kin)
    return max(0.30, max(tf, tr, r_swing + math.hypot(lx, ly)) + 0.055)


def _is_aborted(aborted_fn) -> bool:
    return aborted_fn is not None and bool(aborted_fn())


def _has_spin_room(driver, arc_min_fn, need: float) -> bool:
    return arc_min_fn(list(getattr(driver, "last_ranges", []) or []), 0, 359) >= need


def ensure_spin_room(driver, base: dict, arc_min_fn, aborted_fn=None) -> bool:
    if _is_aborted(aborted_fn):
        return False
    ranges, need = list(getattr(driver, "last_ranges", []) or []), spin_room_min_m(driver, base)
    if arc_min_fn(ranges, 0, 359) >= need:
        return True
    return back_off_for_spin(driver, ranges, arc_min_fn, base, aborted_fn=aborted_fn) and _has_spin_room(driver, arc_min_fn, need)


def solve_spin_safe(driver, steps: list, base: dict, solve_fn, log_fn) -> dict:
    from chassis_geom import chassis_half_w_m, turret_extent_front_m, turret_extent_rear_m
    try:
        res = solve_fn(steps, turret_to_front_mm=turret_extent_front_m(base) * 1000.0, turret_to_rear_mm=turret_extent_rear_m(base) * 1000.0, d_half_w_mm=chassis_half_w_m(base) * 1000.0, lds_is_cw=bool((base or {}).get("lds_is_cw", False)))
    except ValueError as exc:
        log_fn(driver, f"Phase 1 spin skipped: {exc}")
        return {}
    rms = float(res.get("rms_residual_mm", 999.0))
    log_fn(driver, f"Phase 1 spin solve: wb={res.get('wheel_base_m')}m lx={res.get('laser_x_offset')}m ly={res.get('laser_y_offset')}m cw={res.get('lds_is_cw')} rms={rms:.2f}mm")
    return res if rms <= 10.0 else {}


def back_off_front_wall(driver, aborted: bool, arc_min_fn, cand=None) -> None:
    _tf, tr = cal_turret_extents(driver, cand)
    if not aborted and arc_min_fn(getattr(driver, "last_ranges", []), 155, 205) >= max(0.28, tr + 0.14):
        driver.execute_move_primitive(-0.10, 0.08, stop_on_obstacle=True)


def _try_side_half_w(cand: dict, ws: str, ir_mm: float, driver, analyze_fn, lds_pts_fn, log_fn) -> None:
    from chassis_geom import laser_y_offset_m
    try:
        rw = analyze_fn([ir_mm], scan_pts=lds_pts_fn(driver.last_ranges), wall_sensor=ws, laser_y_offset_mm=laser_y_offset_m(cand) * 1000.0)
        cand["d_half_w"] = float(rw.get("d_half_w_est_m", cand["d_half_w"]))
    except ValueError as exc:
        log_fn(driver, f"Phase 2 {ws} wall IR skipped: {exc}")


def _ir_reading_valid(driver, ws: str, ir_mm: float, log_fn) -> bool:
    if ws == "none":
        return False
    if not (20.0 <= float(ir_mm) <= 180.0):
        log_fn(driver, f"Phase 2 {ws} wall IR skipped: IR out of range ({float(ir_mm):.1f}mm)")
        return False
    return True


def apply_right_wall_ir(driver, d_right_m: float, ir_mm: float, b: dict, cand: dict, analyze_fn, fit_fn, lds_pts_fn, log_fn) -> None:
    from chassis_geom import laser_y_offset_m, normalize_wall_sensor
    ws = normalize_wall_sensor(cand)
    if not _ir_reading_valid(driver, ws, ir_mm, log_fn):
        return
    if b.get("LSIDE" if ws == "left" else "RSIDE"):
        _try_side_half_w(cand, ws, ir_mm, driver, analyze_fn, lds_pts_fn, log_fn)
    d_center_m = max(0.05, d_right_m + (1.0 if ws == "left" else -1.0) * laser_y_offset_m(cand))
    fit = fit_fn([(d_center_m * 1000.0, ir_mm)], float(cand["d_half_w"]) * 1000.0)
    cand["wall_sensor_zero_mm"] = float(fit["wall_sensor_zero_mm"])
    log_fn(driver, f"Phase 2 {ws} wall IR: d_side={d_center_m:.3f}m ir={ir_mm:.1f}mm zero={cand['wall_sensor_zero_mm']:.2f}mm")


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
    fitted = map(lambda seg: fit_fn(seg, min_width_m, max_rms_m), split_fn(run))
    return list(filter(lambda info: info is not None, fitted))


def _assign_if_bound(out: dict, k: str, v, bound_fn) -> None:
    fv = bound_fn(k, v)
    if fv is not None:
        out[k] = fv


def _valid_rms(v) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) >= 0.0


def _assign_cw_or_meta(out: dict, k: str, v) -> None:
    if k == "lds_is_cw":
        from kinematics_calibrator_helpers import coerce_value
        out[k] = coerce_value(v, False)
    elif k == "calibrated_at":
        out[k] = v


def _assign_misc_kin(out: dict, k: str, v) -> None:
    if k == "rms_residual_mm" and _valid_rms(v):
        out[k] = float(v)
    elif v is not None:
        _assign_cw_or_meta(out, k, v)


def assign_validated_kin(out: dict, k: str, v, bounds: dict, bound_fn) -> None:
    if k in bounds:
        _assign_if_bound(out, k, v, bound_fn)
    else:
        _assign_misc_kin(out, k, v)


def _arc_val_if_valid(ranges: list, d: int, lo_m: float, hi_m: float):
    from chassis_geom import safe_scan_range
    r = safe_scan_range(ranges[d % 360])
    return r if (r is not None and valid_range_in(r, lo_m, hi_m)) else None


def arc_vals(ranges: list, lo_deg: int, hi_deg: int, lo_m: float, hi_m: float) -> list:
    vals = map(lambda d: _arc_val_if_valid(ranges, d, lo_m, hi_m), range(lo_deg, hi_deg + 1))
    return list(filter(lambda v: v is not None, vals))


def ranges_short(ranges: list) -> bool:
    return not ranges or len(ranges) < 360


def _copy_if_present(dst: dict, src: dict, k: str) -> None:
    if k in src:
        dst[k] = src[k]


def copy_spin_fields(cand: dict, sp: dict) -> None:
    for k in ("wheel_base_m", "laser_x_offset", "laser_y_offset", "lds_is_cw", "rms_residual_mm"):
        _copy_if_present(cand, sp, k)


def back_off_for_spin(driver, ranges: list, arc_min_fn, cand=None, aborted_fn=None) -> bool:
    _tf, tr = cal_turret_extents(driver, cand)
    if _is_aborted(aborted_fn) or arc_min_fn(ranges, 155, 205) < max(0.35, tr + 0.22):
        return False
    mv = driver.execute_move_primitive(-0.18, 0.08, stop_on_obstacle=True)
    if not (mv or {}).get("success", False):
        return False
    wait_fresh_scan(driver, timeout=1.5)
    return True


def back_off_rear_wall(driver, arc_min_fn, cand=None, aborted: bool = False) -> None:
    if aborted:
        return
    tf, _tr = cal_turret_extents(driver, cand)
    if arc_min_fn(getattr(driver, "last_ranges", []), -10, 10) >= max(0.30, tf + 0.22):
        driver.execute_move_primitive(0.18, 0.08, stop_on_obstacle=True)


def side_wall_params(ws: str):
    if ws == "none":
        return None
    return (-math.pi * 0.5, 84, 95) if ws == "left" else (math.pi * 0.5, 265, 276)


def _changed_round_dim(cand: dict, base: dict, k: str):
    if k not in cand:
        return None
    val = float(cand[k])
    if k in base and abs(val - float(base[k])) <= 1e-5:
        return None
    return val


def _changed_round_vals(cand: dict, base: dict) -> list:
    vals = map(lambda k: _changed_round_dim(cand, base, k), ("d_half_w", "d_front_x", "d_rear_r"))
    return list(filter(lambda v: v is not None, vals))


def sync_round_radius(cand: dict, base: dict) -> None:
    from chassis_geom import _safe_finite_float
    if str(cand.get("chassis_shape", base.get("chassis_shape", ""))).strip().lower() != "round":
        return
    r_vals = _changed_round_vals(cand, base)
    if r_vals:
        cand["chassis_radius_m"] = round(max(r_vals), 4)
    elif cand.get("chassis_radius_m") is not None:
        fallback = _safe_finite_float(base.get("chassis_radius_m"), 0.168, lo=0.08, hi=0.6)
        cand["chassis_radius_m"] = _safe_finite_float(cand.get("chassis_radius_m"), fallback, lo=0.08, hi=0.6)
    elif "chassis_radius_m" in base:
        cand["chassis_radius_m"] = _safe_finite_float(base["chassis_radius_m"], 0.168, lo=0.08, hi=0.6)


def wall_mm_bounds(r_lo: float, r_hi: float, base_max: float = 550.0, ext_m: float = 0.0) -> tuple:
    lo_mm = float(r_lo) * 1000.0
    target_hi = max(float(base_max), lo_mm + float(base_max) - 140.0, (float(ext_m) + _SIDE_IR_MARGIN_M) * 1000.0)
    hi_mm = min(float(r_hi) * 1000.0, target_hi)
    return lo_mm, max(lo_mm, hi_mm)


def find_wall_for_lds(ranges: list, lds_bounds: tuple, find_fn):
    r_lo, r_hi = float(lds_bounds[0]), float(lds_bounds[1])
    min_d = max(0.32, r_lo + 0.05)
    max_d = min(1.80, max(min_d + 0.10, r_hi - 0.10))
    return find_fn(ranges, min_dist_m=min_d, max_dist_m=max_d)


def _side_ir_ext_m(cand: dict, hw: float, ws: str, ly: float) -> float:
    return max(0.08, hw + (-1.0 if ws == "left" else 1.0) * ly)


def apply_side_ir_if_ready(driver, d_side_m, ir_mm: float, b: dict, cand: dict, r_lo: float, r_hi: float, analyze_fn, fit_fn, pts_fn, log_fn) -> None:
    from chassis_geom import chassis_half_w_m, laser_y_offset_m, normalize_wall_sensor
    hw, ws, ly = chassis_half_w_m(cand), normalize_wall_sensor(cand), laser_y_offset_m(cand)
    d_chk = None if d_side_m is None else (float(d_side_m) + (1.0 if ws == "left" else -1.0) * ly)
    if right_ir_in_range(d_chk, ir_mm, d_half_w=hw):
        lo_mm, hi_mm = wall_mm_bounds(r_lo, r_hi, 600.0, _side_ir_ext_m(cand, hw, ws, ly))
        apply_right_wall_ir(driver, d_side_m, ir_mm, b, cand, lambda s, scan_pts=None, wall_sensor="right", laser_y_offset_mm=0.0: analyze_fn(s, scan_pts=scan_pts, wall_sensor=wall_sensor, min_mm=lo_mm, max_mm=hi_mm, laser_y_offset_mm=laser_y_offset_mm), fit_fn, lambda r: pts_fn(r, r_lo, r_hi), log_fn)


def run_side_and_rear_cal(cal, driver, world_yaw: float, cand: dict) -> None:
    if not cal._aborted(driver):
        cal._cal_right_wall(driver, world_yaw, cand)
    if not cal._aborted(driver):
        cal._cal_rear_wall(driver, world_yaw, cand)


def run_to_xy_pts(run: list) -> list:
    return [(r * math.cos(math.radians(d)), r * math.sin(math.radians(d))) for d, r in run]


def valid_ir_pair(lds: float, ir: float) -> bool:
    return math.isfinite(lds) and math.isfinite(ir) and 0.0 < ir < 240.0


def ir_pair_arrays(valid: list):
    return np.asarray([p[0] for p in valid], dtype=np.float64), np.asarray([p[1] for p in valid], dtype=np.float64)


def ir_fit_from_arrays(xs, ys) -> dict:
    if xs.size < 2 or float(np.ptp(xs)) < 15.0:
        return {"ir_scale": 1.0, "wall_sensor_zero_mm": round(float(np.clip(np.median(ys - xs), -40.0, 120.0)), 2)}
    slope, intercept = np.polyfit(xs, ys, 1)
    return {"ir_scale": round(float(np.clip(slope, 0.5, 1.5)), 4), "wall_sensor_zero_mm": round(float(np.clip(intercept, -40.0, 120.0)), 2)}


def safe_driver_log(driver, msg: str) -> None:
    try:
        driver.get_logger().info(f"[AUTO_CAL] {msg}")
    except Exception:
        pass


def _send_stop_wheels_safe(drv) -> None:
    try:
        drv._send_line("#STOP_WHEELS")
    except Exception:
        pass


def _stop_nav2_wheels_safe(drv) -> None:
    try:
        drv.backend.stop_wheels()
    except Exception:
        pass


def stop_driver_motion(drv) -> None:
    cancel_ev = getattr(drv, "goal_cancel_ev", None)
    if cancel_ev is not None:
        cancel_ev.set()
    if getattr(getattr(drv, "backend", None), "uses_nav2_controller", False):
        _stop_nav2_wheels_safe(drv)
    elif getattr(drv, "sock", None) is not None and hasattr(drv, "_send_line"):
        _send_stop_wheels_safe(drv)


def imu_moving(driver) -> bool:
    return abs(float(getattr(driver, "vx", 0.0))) >= 0.015 or abs(float(getattr(driver, "vth", 0.0))) >= 0.025


def flush_run_if_long(runs: list, cur: list) -> None:
    if len(cur) >= 12:
        runs.append(cur)


def append_spin_step(steps: list, i: int, cum_th: float, wb_mm: float, scan_pts: list) -> None:
    d_mm = int(round(cum_th * 0.5 * wb_mm))
    steps.append({"step": i, "left_mm": -d_mm, "right_mm": d_mm, "scan": scan_pts})


def _store_ready_for_cal() -> tuple:
    from robot_tuning_env import active_robot_backend_state
    _bk, err = active_robot_backend_state()
    return (False, err) if err else (True, "")


def driver_ready_for_cal(driver) -> tuple:
    from driver.dock_controller_helpers import _dock_hazard_err
    if not (getattr(driver, "engaged", False) and getattr(driver, "auto_mode", False) and getattr(driver, "sock", None)):
        return False, "Engage robot first"
    return (False, err) if (err := _dock_hazard_err(driver)) else _store_ready_for_cal()


def bumper_dict_to_bits(bumpers: dict) -> dict:
    b = bumpers or {}
    return {
        "LFRONTBIT": int(bool(b.get("LFRONT"))),
        "RFRONTBIT": int(bool(b.get("RFRONT"))),
        "LSIDEBIT": int(bool(b.get("LSIDE"))),
        "RSIDEBIT": int(bool(b.get("RSIDE"))),
    }


def _finite_col_count(samples: list, col: int) -> int:
    return sum(1 for s in samples if len(s) > col and math.isfinite(float(s[col])))


def imu_samples_valid(samples: list, ok: bool) -> bool:
    if not ok or len(samples) < 5:
        return False
    need = max(5, (len(samples) + 1) // 2)
    return _finite_col_count(samples, 0) >= need and _finite_col_count(samples, 1) >= need


def cal_entry_busy(driver, owns_busy: bool) -> bool:
    from driver.follow_path_helpers import maneuver_busy_name
    return (not owns_busy) and bool(maneuver_busy_name(driver))


def _owned_cal_conflict(cal, driver) -> str:
    from driver.follow_path_helpers import seq_cancelled
    if getattr(driver, "busy_maneuver", None) != "auto_cal":
        return "Driver busy with another maneuver"
    return "Cancelled" if seq_cancelled(driver, getattr(cal, "_maneuver_seq", None)) else ""


def _cal_owner_conflict(cal, driver, owns_busy: bool) -> str:
    from driver.follow_path_helpers import _prev_goal_alive, maneuver_busy_name
    if owns_busy:
        return _owned_cal_conflict(cal, driver)
    return "Driver busy with another maneuver" if (maneuver_busy_name(driver) or _prev_goal_alive(driver)) else ""


def cal_under_lock_ready(cal, driver, owns_busy: bool, clear_stop: bool = False) -> tuple:
    if (err := _cal_owner_conflict(cal, driver, owns_busy)):
        return False, err
    ok, msg = cal._prepare_run_sync(driver, clear_stop, reset_stop_ev=False)
    return (True, "") if ok else (False, msg)

