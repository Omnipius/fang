# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Autonomous in-session robot sensor, chassis dimension, and wheel kinematics calibrator."""

from contextlib import nullcontext
import math
import threading
import time

import numpy as np

from driver.auto_calibrator_helpers import (
    append_spin_step, apply_right_wall_ir, apply_side_ir_if_ready, arc_vals, assign_validated_kin,
    back_off_front_wall, back_off_rear_wall, bumper_dict_to_bits, cal_entry_busy, cal_under_lock_ready,
    compute_odom_scale, copy_spin_fields, corner_split_ready, driver_ready_for_cal, ensure_spin_room,
    find_wall_for_lds, finite_col, flush_run_if_long, front_bumper_hit, imu_moving, imu_samples_valid,
    ir_fit_from_arrays, ir_pair_arrays, median_clamped, odom_check_ready, ranges_short, right_ir_in_range,
    rotate_ok, run_fit_pts, side_wall_params, solve_spin_safe, sync_saved_kinematics_to_profiles,
    sync_round_radius, run_side_and_rear_cal, run_step_continues, run_to_xy_pts, safe_driver_log,
    stop_driver_motion, valid_ir_pair, valid_range_in, wait_fresh_scan, wall_cands_from_run, wall_mm_bounds, wall_rms_and_span,
)
from driver.dock_geometry import ols_y_of_x
from driver.geom_utils import wrap_angle
from kinematics_calibrator import analyze_front_wall, analyze_rear_wall, analyze_right_wall, load_kinematics, save_kinematics, solve_spin_kinematics


def _merge_wrap_run(runs: list) -> list:
    if len(runs) >= 2 and runs[0][0][0] == 0 and runs[-1][-1][0] == 359 and abs(runs[0][0][1] - runs[-1][-1][1]) <= 0.12:
        runs[0] = runs[-1] + runs[0]
        runs.pop()
    return runs


def _step_segment_run(runs: list, cur: list, d: int, r: float, min_dist_m: float, max_dist_m: float) -> list:
    ok = valid_range_in(r, min_dist_m, max_dist_m)
    if run_step_continues(cur, r, ok):
        cur.append((d, r))
        return cur
    flush_run_if_long(runs, cur)
    return [(d, r)] if ok else []


def _segment_runs(ranges: list, min_dist_m: float, max_dist_m: float) -> list:
    from chassis_geom import safe_scan_range
    runs, cur = [], []
    for d in range(min(360, len(ranges))):
        rv = safe_scan_range(ranges[d]); cur = _step_segment_run(runs, cur, d, float("nan") if rv is None else rv, min_dist_m, max_dist_m)
    flush_run_if_long(runs, cur); return _merge_wrap_run(runs)


def _corner_turn_deg(pts: list, i: int, step: int) -> float:
    v1x, v1y = pts[i][0] - pts[i - step][0], pts[i][1] - pts[i - step][1]
    v2x, v2y = pts[i + step][0] - pts[i][0], pts[i + step][1] - pts[i][1]
    l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
    return math.degrees(math.acos(max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2))))) if (l1 > 1e-4 and l2 > 1e-4) else 0.0


def _split_corner_step(run: list, pts: list, segs: list, i: int, start: int, step: int, max_turn_deg: float) -> int:
    if not corner_split_ready(pts, i, start, step, max_turn_deg, _corner_turn_deg):
        return start
    segs.append(run[start:i])
    return i


def _split_corners(run: list, step: int = 4, max_turn_deg: float = 22.0) -> list:
    if len(run) < 16: return [run]
    pts, segs, start = run_to_xy_pts(run), [], 0
    for i in range(step, len(pts) - step):
        start = _split_corner_step(run, pts, segs, i, start, step, max_turn_deg)
    flush_run_if_long(segs, run[start:])
    return segs


def _wall_normal_yaw(m: float, swap: bool, mx: float, my: float) -> float:
    nx, ny = (1.0, -m) if swap else (-m, 1.0)
    if nx * mx + ny * my < 0.0:
        nx, ny = -nx, -ny
    return round(math.atan2(ny, nx), 4)


def _wall_line_metrics(pts: list):
    xs, ys, swap, fit_pts = run_fit_pts(pts)
    fit = ols_y_of_x(fit_pts)
    if fit is None:
        return None
    m, b = fit
    denom = math.hypot(1.0, m)
    rms, span = wall_rms_and_span(fit_pts, m, b, denom, pts)
    return m, b, denom, swap, rms, float(np.mean(xs)), float(np.mean(ys)), span


def _fit_wall_run(run: list, min_width_m: float, max_rms_m: float):
    res = _wall_line_metrics([(r * math.cos(math.radians(d)), r * math.sin(math.radians(d))) for d, r in run])
    if res is None or res[4] > max_rms_m or res[7] < min_width_m:
        return None
    m, b, denom, swap, rms, mx, my, width = res
    return {"dist_m": round(abs(b) / denom, 4), "normal_yaw_rad": _wall_normal_yaw(m, swap, mx, my), "width_m": round(width, 3), "rms_m": round(rms, 4), "mid_xy": (round(mx, 3), round(my, 3))}


def find_best_flat_wall(ranges: list, min_width_m: float = 0.65, max_rms_m: float = 0.015, min_dist_m: float = 0.32, max_dist_m: float = 1.80):
    """Find the nearest flat, wide wall segment in a 360-deg LIDAR scan for touch calibration."""
    if not ranges or len(ranges) < 180:
        return None
    cands = []
    for run in _segment_runs(ranges, min_dist_m, max_dist_m):
        cands.extend(wall_cands_from_run(run, _split_corners, _fit_wall_run, min_width_m, max_rms_m))
    cands.sort(key=lambda item: item["dist_m"])
    return cands[0] if cands else None


def compute_imu_zero_bias(samples: list) -> tuple:
    """Return median (imu_pitch_zero_deg, imu_roll_zero_deg) clamped to [-15, 15] deg."""
    if not samples:
        return 0.0, 0.0
    return median_clamped(finite_col(samples, 0), -15.0, 15.0), median_clamped(finite_col(samples, 1), -15.0, 15.0)


def _valid_ir_pairs(samples: list, d_half_w_mm: float) -> list:
    return [(float(lds) - float(d_half_w_mm), float(ir)) for lds, ir in (samples or []) if valid_ir_pair(lds, ir)]


def solve_ir_linear_fit(samples: list, d_half_w_mm: float) -> dict:
    """Fit ir_mm = ir_scale * (d_lds_mm - d_half_w_mm) + wall_sensor_zero_mm across standoffs."""
    valid = _valid_ir_pairs(samples, d_half_w_mm)
    if not valid:
        return {"ir_scale": 1.0, "wall_sensor_zero_mm": 0.0}
    return ir_fit_from_arrays(*ir_pair_arrays(valid))


def compute_linear_odom_scale(d_odom_m: float, d_lidar_m: float) -> float:
    """Compute diagnostic linear wheel odometry scale clamped to [0.90, 1.10]."""
    if not (math.isfinite(d_odom_m) and math.isfinite(d_lidar_m)) or abs(d_odom_m) < 0.15:
        return 1.0
    return round(float(np.clip(float(d_lidar_m) / float(d_odom_m), 0.90, 1.10)), 4)


_PARAM_BOUNDS = {
    "wheel_base_m": (0.15, 0.45), "d_front_x": (0.08, 0.60), "d_half_w": (0.08, 0.60),
    "d_rear_r": (0.08, 0.60), "chassis_radius_m": (0.08, 0.60), "turret_to_front_m": (0.05, 1.00), "turret_to_rear_m": (0.05, 1.00),
    "laser_x_offset": (-0.50, 0.50), "laser_y_offset": (-0.30, 0.30),
    "wall_sensor_zero_mm": (-40.0, 120.0), "imu_pitch_zero_deg": (-15.0, 15.0), "imu_roll_zero_deg": (-15.0, 15.0),
}


def _validated_bound_value(k: str, v):
    if isinstance(v, bool): return None
    lo, hi = _PARAM_BOUNDS[k]
    try: fv = float(v)
    except (TypeError, ValueError, OverflowError): return None
    return fv if (math.isfinite(fv) and lo <= fv <= hi) else None

def validate_calibrated_kinematics(cand: dict, base: dict) -> dict:
    """Keep validated calibrated parameters within physical bounds, falling back to base otherwise."""
    out = dict(base)
    for k, v in (cand or {}).items():
        assign_validated_kin(out, k, v, _PARAM_BOUNDS, _validated_bound_value)
    return out


def _ranges_to_lds_pts(ranges: list, lo: float = 0.14, hi: float = 5.0) -> list:
    from chassis_geom import safe_scan_range
    return [[d, int(round(rv * 1000.0)), 100] for d in range(min(360, len(ranges))) if (rv := safe_scan_range(ranges[d])) is not None and lo <= rv <= hi]


def _arc_median(ranges: list, lo_deg: int, hi_deg: int, lo_r: float = 0.14, hi_r: float = 5.0):
    if ranges_short(ranges): return None
    vals = arc_vals(ranges, lo_deg, hi_deg, lo_r, hi_r)
    return float(np.median(vals)) if vals else None
def _arc_min(ranges: list, lo_deg: int, hi_deg: int, lo_r: float = 0.140001, hi_r: float = 5.0) -> float:
    if ranges_short(ranges): return 0.0
    vals = arc_vals(ranges, lo_deg, hi_deg, lo_r, hi_r)
    return min(vals) if vals else 0.0


def _log(driver, msg: str):
    if hasattr(driver, "get_logger"):
        safe_driver_log(driver, msg)


class AutoCalibrator:
    """Autonomous 4-phase sensor, chassis dimension, and wheel kinematics calibrator."""

    def __init__(self):
        self._lock, self._stop_ev, self._thread, self._driver = threading.Lock(), threading.Event(), None, None
        self.active, self.phase, self.message, self.error = False, "idle", "Ready", ""
        self.result = self.odom_scale_check = self._maneuver_seq = None

    def _set_state(self, phase: str, msg: str, active: bool = None):
        with self._lock:
            self.phase = phase
            self.message = msg
            if active is not None:
                self.active = active

    def get_status(self) -> dict:
        with self._lock:
            return {"active": self.active, "phase": self.phase, "message": self.message, "error": self.error, "result": self.result, "odom_scale_check": self.odom_scale_check}

    def stop(self):
        with self._lock:
            self._stop_ev.set()
            drv, th = self._driver, self._thread
        if drv is not None: stop_driver_motion(drv)
        if th is not None and th.is_alive() and th is not threading.current_thread(): th.join(timeout=2.0)

    def _auto_cal_start_blocked(self, driver) -> bool:
        from driver.follow_path_helpers import _prev_goal_alive, maneuver_busy_name
        return bool(self.active or maneuver_busy_name(driver) or _prev_goal_alive(driver))

    def _begin_auto_cal_locked(self, driver) -> bool:
        from driver.follow_path_helpers import claim_auto_cal_maneuver
        if self._auto_cal_start_blocked(driver): return False
        ok, msg = driver_ready_for_cal(driver)
        if not ok: self.error, self.phase, self.message, self.active = msg, "error", msg, False; return False
        if (seq := claim_auto_cal_maneuver(driver, clear_cancel=True)) is None: return False
        self._maneuver_seq, self.active, self.error, self._driver = seq, True, "", driver
        self.phase, self.message = "starting", "Starting autonomous calibration"; self._stop_ev.clear()
        self._thread = threading.Thread(target=self.run_sync, args=(driver, False, True), daemon=True); self._thread.start()
        return True
    def start(self, driver):
        clk = getattr(driver, "ctrl_lock", None)
        if clk is not None and not clk.acquire(blocking=False): return False
        try:
            with self._lock: return self._begin_auto_cal_locked(driver)
        finally:
            if clk is not None: clk.release()

    def _aborted(self, driver) -> bool:
        from driver.dock_controller_helpers import dock_hazard_active
        from driver.follow_path_helpers import _dock_cancel_or_seq
        seq = getattr(self, "_maneuver_seq", None)
        cancelled = _dock_cancel_or_seq(driver, getattr(driver, "_active_maneuver_seq", None) if seq is None else seq)
        return self._stop_ev.is_set() or cancelled or not getattr(driver, "engaged", False) or dock_hazard_active(driver)

    def _collect_imu_sample(self, driver, samples: list) -> bool:
        if self._aborted(driver):
            return False
        samples.append((float(getattr(driver, "tilt_pitch_deg", 0.0)), float(getattr(driver, "tilt_roll_deg", 0.0))))
        time.sleep(0.05)
        return True

    def _phase0_imu_zero(self, driver):
        self._set_state("imu_zero", "Zeroing stationary IMU level bias")
        if imu_moving(driver):
            _log(driver, "Phase 0 IMU skipped: robot moving")
            return None
        samples, ok, idx = [], True, 0
        while ok and idx < 15:
            ok = self._collect_imu_sample(driver, samples)
            idx += 1
        if not imu_samples_valid(samples, ok):
            return None
        bias = compute_imu_zero_bias(samples)
        _log(driver, f"Phase 0 IMU zero bias: pitch={bias[0]:+.3f}deg roll={bias[1]:+.3f}deg")
        return bias

    @staticmethod
    def _lds_bounds(driver) -> tuple:
        return float(getattr(driver, "lds_min_range_m", 0.14)), float(getattr(driver, "lds_max_range_m", 5.0))

    def _phase1_spin(self, driver, base: dict) -> dict:
        self._set_state("spin", "Running 13-step 360-deg spin kinematics solve")
        r_lo, r_hi = self._lds_bounds(driver)
        if not ensure_spin_room(driver, base, lambda rng, lo_d, hi_d: _arc_min(rng, lo_d, hi_d, r_lo, r_hi), aborted_fn=lambda: self._aborted(driver)):
            return {}
        return self._collect_and_solve_spin(driver, base)

    def _advance_spin_step(self, driver, prev_th: float):
        cur_yaw = float((getattr(driver, "amcl_pose", None) or [0.0, 0.0, 0.0])[2])
        if not (driver.execute_rotate_primitive(cur_yaw + math.pi / 6.0, wait_scan=True) or {}).get("success", False): return None, prev_th
        now_th = float(getattr(driver, "odom_th", prev_th))
        dth = wrap_angle(now_th - prev_th)
        return (None, prev_th) if abs(dth) < 0.20 else (dth, now_th)

    def _step_spin_collect(self, driver, i: int, prev_th: float, cum_th: float, wb_mm: float, steps: list):
        if self._aborted(driver):
            return None, prev_th
        dth, new_th = self._advance_spin_step(driver, prev_th) if i > 0 else (0.0, prev_th)
        if dth is None:
            return None, prev_th
        new_cum = cum_th + dth
        r_lo, r_hi = self._lds_bounds(driver)
        append_spin_step(steps, i, new_cum, wb_mm, _ranges_to_lds_pts(getattr(driver, "last_ranges", []), r_lo, r_hi))
        return new_cum, new_th

    def _collect_and_solve_spin(self, driver, base: dict) -> dict:
        steps, cum_th, prev_th = [], 0.0, float(getattr(driver, "odom_th", 0.0))
        wb_mm, i = float(base.get("wheel_base_m", 0.2555)) * 1000.0, 0
        while cum_th is not None and i < 13:
            cum_th, prev_th = self._step_spin_collect(driver, i, prev_th, cum_th, wb_mm, steps)
            i += 1
        if cum_th is None: return {}
        return solve_spin_safe(driver, steps, base, solve_spin_kinematics, _log)

    def _record_front_touch(self, driver, b: dict, cand: dict):
        if hasattr(driver, "_wait_fresh_scan"):
            driver._wait_fresh_scan(timeout=1.5)
        try:
            from chassis_geom import turret_extent_front_m
            r_lo, r_hi = self._lds_bounds(driver)
            lo_mm, hi_mm = wall_mm_bounds(r_lo, r_hi, 550.0, turret_extent_front_m(cand))
            fw = analyze_front_wall(_ranges_to_lds_pts(driver.last_ranges, r_lo, r_hi), bumper_dict_to_bits(b), min_mm=lo_mm, max_mm=hi_mm)
            cand["turret_to_front_m"] = round(float(fw["turret_to_front_mm"]) / 1000.0, 4)
            cand["d_front_x"] = round(cand["turret_to_front_m"] + float(cand["laser_x_offset"]), 4)
            _log(driver, f"Phase 2 front wall: turret_to_front={cand['turret_to_front_m']:.4f}m d_front_x={cand['d_front_x']:.4f}m")
        except ValueError as exc:
            _log(driver, f"Phase 2 front wall skipped: {exc}")

    def _cal_front_wall(self, driver, wall: dict, world_yaw: float, cand: dict):
        if not rotate_ok(driver.execute_rotate_primitive(world_yaw, wait_scan=True)) or self._aborted(driver):
            return
        driver.execute_move_primitive(wall["dist_m"] + 0.05, 0.05, stop_on_obstacle=True)
        b = getattr(driver, "bumpers", None) or {}
        if front_bumper_hit(b):
            self._record_front_touch(driver, b, cand)
        back_off_front_wall(driver, self._aborted(driver), lambda rng, lo_d, hi_d: _arc_min(rng, lo_d, hi_d, *self._lds_bounds(driver)), cand)

    def _cal_right_wall(self, driver, world_yaw: float, cand: dict):
        from chassis_geom import normalize_wall_sensor
        params = side_wall_params(normalize_wall_sensor(cand))
        if params is None:
            return
        ang_off, lo_d, hi_d = params
        if not rotate_ok(driver.execute_rotate_primitive(wrap_angle(world_yaw + ang_off), wait_scan=True)):
            return
        r_lo, r_hi = self._lds_bounds(driver)
        d_side_m = _arc_median(getattr(driver, "last_ranges", []), lo_d, hi_d, r_lo, r_hi)
        apply_side_ir_if_ready(driver, d_side_m, float(getattr(driver, "wall_sensor_mm", 255.0)), getattr(driver, "bumpers", None) or {}, cand, r_lo, r_hi, analyze_right_wall, solve_ir_linear_fit, _ranges_to_lds_pts, _log)

    def _measure_rear_wall_if_touched(self, driver, mv: dict, cand: dict):
        if mv.get("status") != "stalled":
            return
        if hasattr(driver, "_wait_fresh_scan"):
            driver._wait_fresh_scan(timeout=1.5)
        try:
            from chassis_geom import turret_extent_rear_m
            r_lo, r_hi = self._lds_bounds(driver)
            lo_mm, hi_mm = wall_mm_bounds(r_lo, r_hi, 550.0, turret_extent_rear_m(cand))
            bw = analyze_rear_wall(_ranges_to_lds_pts(driver.last_ranges, r_lo, r_hi), min_mm=lo_mm, max_mm=hi_mm)
            cand["turret_to_rear_m"] = round(float(bw["turret_to_rear_mm"]) / 1000.0, 4)
            cand["d_rear_r"] = round(cand["turret_to_rear_m"] - float(cand["laser_x_offset"]), 4)
            _log(driver, f"Phase 2 rear wall ({bw.get('method')}): turret_to_rear={cand['turret_to_rear_m']:.4f}m d_rear_r={cand['d_rear_r']:.4f}m")
        except ValueError as exc:
            _log(driver, f"Phase 2 rear wall skipped: {exc}")

    def _rear_wall_rot_ready(self, driver, world_yaw: float) -> bool:
        return rotate_ok(driver.execute_rotate_primitive(wrap_angle(world_yaw + math.pi), wait_scan=True)) and not self._aborted(driver)

    def _cal_rear_wall(self, driver, world_yaw: float, cand: dict):
        if not self._rear_wall_rot_ready(driver, world_yaw): return
        from chassis_geom import turret_extent_front_m, turret_extent_rear_m
        r_lo, r_hi = self._lds_bounds(driver)
        rear_med = _arc_median(getattr(driver, "last_ranges", []), 170, 190, r_lo, r_hi)
        if rear_med is None or rear_med > max(0.45, turret_extent_front_m(cand) + 0.20, turret_extent_rear_m(cand) + 0.25):
            return
        mv = driver.execute_move_primitive(-(rear_med + 0.03), 0.05, stop_on_obstacle=True, allow_rear_touch=True) or {}
        self._measure_rear_wall_if_touched(driver, mv, cand)
        back_off_rear_wall(driver, lambda rng, lo_d, hi_d: _arc_min(rng, lo_d, hi_d, r_lo, r_hi), cand, aborted=self._aborted(driver))

    def _phase2_wall_dims(self, driver, cand: dict) -> dict:
        self._set_state("walls", "Calibrating front, right IR, and rear chassis offsets")
        wall = find_wall_for_lds(list(getattr(driver, "last_ranges", []) or []), self._lds_bounds(driver), find_best_flat_wall)
        if wall is None or self._aborted(driver):
            return cand
        cur_yaw = float((getattr(driver, "amcl_pose", None) or [0.0, 0.0, 0.0])[2])
        world_yaw = wrap_angle(cur_yaw + float(wall["normal_yaw_rad"]))
        self._cal_front_wall(driver, wall, world_yaw, cand)
        run_side_and_rear_cal(self, driver, world_yaw, cand)
        return cand

    def _phase3_odom_check(self, driver):
        self._set_state("odom_check", "Checking linear wheel odometry scale")
        r_lo, r_hi = self._lds_bounds(driver)
        r0 = _arc_median(getattr(driver, "last_ranges", []), -5, 5, r_lo, r_hi)
        if not odom_check_ready(r0, self._aborted(driver)): return None
        ox0, oy0 = float(getattr(driver, "odom_x", 0.0)), float(getattr(driver, "odom_y", 0.0))
        mv = driver.execute_move_primitive(0.45, 0.12, stop_on_obstacle=True) or {}
        if mv.get("status") != "done": return None
        wait_fresh_scan(driver, timeout=1.5)
        return compute_odom_scale(driver, r0, ox0, oy0, lambda rng, lo_d, hi_d: _arc_median(rng, lo_d, hi_d, r_lo, r_hi), compute_linear_odom_scale, _log)

    def _run_phases_locked(self, driver, base: dict) -> tuple:
        cand = dict(base)
        imu = self._phase0_imu_zero(driver)
        if imu is not None:
            cand["imu_pitch_zero_deg"], cand["imu_roll_zero_deg"] = imu
        if self._aborted(driver):
            return None, None
        copy_spin_fields(cand, self._phase1_spin(driver, cand))
        if self._aborted(driver):
            return None, None
        cand = self._phase2_wall_dims(driver, cand)
        return (None, None) if self._aborted(driver) else (cand, self._phase3_odom_check(driver))

    def _apply_and_persist_cal(self, driver, cand: dict, base: dict, odom_chk) -> dict:
        validated = validate_calibrated_kinematics(cand, base)
        sync_round_radius(validated, base)
        validated["calibrated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        from robot_profiles_helpers import restore_kin_files, snapshot_kin_files
        snaps = snapshot_kin_files()
        try:
            saved = save_kinematics(validated); sync_saved_kinematics_to_profiles(saved)
        except Exception:
            restore_kin_files(snaps); raise
        driver.kinematics = saved
        if getattr(driver, "motion_tracker", None) is not None: driver.motion_tracker.wall_sensor_zero_mm = float(saved.get("wall_sensor_zero_mm", 0.0))
        if hasattr(driver, "_send_geom_config"): driver._send_geom_config()
        with self._lock:
            self.result, self.odom_scale_check, self.error = saved, odom_chk, ""
        self._set_state("done", "Autonomous calibration saved & applied", active=False)
        _log(driver, f"Saved kinematics: {saved} odom_scale_check={odom_chk}")
        return {"success": True, "saved": saved, "odom_scale_check": odom_chk}

    def _cal_cancelled(self, cancel_ev, clear_stop: bool, stopped: bool) -> bool:
        return stopped or (not clear_stop and cancel_ev is not None and cancel_ev.is_set())

    def _bind_driver_stop_flag(self, driver, clear_stop: bool) -> bool:
        with self._lock:
            self._driver = driver
            if clear_stop: self._stop_ev.clear()
            return self._stop_ev.is_set()

    def _prepare_run_sync(self, driver, clear_stop: bool, reset_stop_ev: bool = True):
        ok, msg = driver_ready_for_cal(driver)
        if not ok:
            with self._lock: self.error = msg
            self._set_state("error", msg, active=False)
            return False, msg
        stopped = self._bind_driver_stop_flag(driver, clear_stop and reset_stop_ev)
        cancel_ev = getattr(driver, "goal_cancel_ev", None)
        if self._cal_cancelled(cancel_ev, clear_stop, stopped):
            self._set_state("cancelled", "Autonomous calibration cancelled", active=False)
            return False, "Cancelled"
        return True, ""

    def _exec_run_phases(self, driver, base: dict) -> dict:
        cand, odom_chk = self._run_phases_locked(driver, base)
        if cand is None or self._aborted(driver):
            self._set_state("cancelled", "Autonomous calibration cancelled", active=False)
            return {"success": False, "message": "Cancelled"}
        return self._apply_and_persist_cal(driver, cand, base, odom_chk)

    @staticmethod
    def _cleanup_after_cal(driver):
        from driver.follow_path_helpers import release_locked_maneuver
        ch_lock = getattr(driver, "_chamfer_lock", None)
        if ch_lock is not None:
            with ch_lock: driver._chamfer_scan = None
        tr = getattr(driver, "_realtime_tracker", None)
        if tr is not None and hasattr(tr, "reset"): tr.reset()
        release_locked_maneuver(driver)

    @staticmethod
    def _release_auto_cal_busy(driver):
        from driver.follow_path_helpers import release_locked_maneuver
        if getattr(driver, "busy_maneuver", None) == "auto_cal": release_locked_maneuver(driver)

    def _abort_owned_cal(self, driver, msg: str):
        self._maneuver_seq = None
        self._release_auto_cal_busy(driver)
        ph = "cancelled" if self._stop_ev.is_set() else "error"
        self._set_state(ph, f"Auto-calibration {ph}: {msg}", active=False)

    def _claim_unowned_cal(self, driver, clear_stop: bool) -> bool:
        from driver.follow_path_helpers import claim_auto_cal_maneuver
        if (seq := claim_auto_cal_maneuver(driver, clear_cancel=clear_stop)) is None: return False
        self._maneuver_seq = seq; return True

    def _run_cal_phases_safe(self, driver) -> dict:
        try: return self._exec_run_phases(driver, load_kinematics())
        except Exception as exc:
            with self._lock: self.error = str(exc)
            self._set_state("error", f"Auto-calibration failed: {exc}", active=False); return {"success": False, "message": str(exc)}
        finally: self._maneuver_seq = None; self._cleanup_after_cal(driver)

    def _exec_run_under_lock(self, driver, _owns_busy: bool, clear_stop: bool = False) -> dict:
        ok, msg = cal_under_lock_ready(self, driver, _owns_busy, clear_stop=clear_stop)
        if not ok:
            if _owns_busy: self._abort_owned_cal(driver, msg)
            return {"success": False, "message": msg}
        if (not _owns_busy) and (not self._claim_unowned_cal(driver, clear_stop)): return {"success": False, "message": "Driver busy with another maneuver"}
        return self._run_cal_phases_safe(driver)

    def run_sync(self, driver, clear_stop: bool = True, _owns_busy: bool = False) -> dict:
        """Execute full 4-phase calibration safely under ctrl_lock, persist, and push #GEOM."""
        if cal_entry_busy(driver, _owns_busy): return {"success": False, "message": "Driver busy with another maneuver"}
        ok, msg = self._prepare_run_sync(driver, clear_stop)
        if not ok:
            if _owns_busy: self._abort_owned_cal(driver, msg)
            return {"success": False, "message": msg}
        with (getattr(driver, "ctrl_lock", None) or nullcontext()): return self._exec_run_under_lock(driver, _owns_busy, clear_stop=clear_stop)
