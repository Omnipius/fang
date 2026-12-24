# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Autonomous in-session robot sensor, chassis dimension, and wheel kinematics calibrator."""

from contextlib import nullcontext
import math
import threading
import time

import numpy as np

from driver.dock_geometry import ols_y_of_x
from driver.geom_utils import wrap_angle
from kinematics_calibrator import (
    analyze_front_wall,
    analyze_rear_wall,
    analyze_right_wall,
    load_kinematics,
    save_kinematics,
    solve_spin_kinematics,
)


def _merge_wrap_run(runs: list) -> list:
    if len(runs) >= 2 and runs[0][0][0] == 0 and runs[-1][-1][0] == 359 and abs(runs[0][0][1] - runs[-1][-1][1]) <= 0.12:
        runs[0] = runs[-1] + runs[0]
        runs.pop()
    return runs


def _flush_run(runs: list, cur: list):
    if len(cur) >= 12: runs.append(cur)

def _segment_runs(ranges: list, min_dist_m: float, max_dist_m: float) -> list:
    runs, cur = [], []
    for d in range(min(360, len(ranges))):
        r = float(ranges[d])
        ok = math.isfinite(r) and min_dist_m <= r <= max_dist_m
        if ok and (not cur or abs(r - cur[-1][1]) <= 0.12):
            cur.append((d, r))
            continue
        _flush_run(runs, cur)
        cur = [(d, r)] if ok else []
    _flush_run(runs, cur)
    return _merge_wrap_run(runs)

def _corner_turn_deg(pts: list, i: int, step: int) -> float:
    v1x, v1y = pts[i][0] - pts[i - step][0], pts[i][1] - pts[i - step][1]
    v2x, v2y = pts[i + step][0] - pts[i][0], pts[i + step][1] - pts[i][1]
    l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
    return math.degrees(math.acos(max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2))))) if (l1 > 1e-4 and l2 > 1e-4) else 0.0

def _split_corners(run: list, step: int = 4, max_turn_deg: float = 22.0) -> list:
    if len(run) < 16: return [run]
    pts, segs, start = [(r * math.cos(math.radians(d)), r * math.sin(math.radians(d))) for d, r in run], [], 0
    for i in range(step, len(pts) - step):
        if _corner_turn_deg(pts, i, step) > max_turn_deg and (i - start) >= 12:
            segs.append(run[start:i])
            start = i
    if len(run) - start >= 12: segs.append(run[start:])
    return segs


def _wall_normal_yaw(m: float, swap: bool, mx: float, my: float) -> float:
    nx, ny = (1.0, -m) if swap else (-m, 1.0)
    if nx * mx + ny * my < 0.0:
        nx, ny = -nx, -ny
    return round(math.atan2(ny, nx), 4)


def _wall_line_metrics(pts: list):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    swap = (max(ys) - min(ys)) > (max(xs) - min(xs))
    fit_pts = [(y, x) for x, y in pts] if swap else pts
    fit = ols_y_of_x(fit_pts)
    if fit is None:
        return None
    m, b = fit
    denom = math.hypot(1.0, m)
    rms = math.sqrt(sum((y - (m * x + b)) ** 2 for x, y in fit_pts) / len(fit_pts)) / denom
    return m, b, denom, swap, rms, float(np.mean(xs)), float(np.mean(ys)), math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])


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
        for seg in _split_corners(run):
            info = _fit_wall_run(seg, min_width_m, max_rms_m)
            if info is not None:
                cands.append(info)
    cands.sort(key=lambda item: item["dist_m"])
    return cands[0] if cands else None


def compute_imu_zero_bias(samples: list) -> tuple:
    """Return median (imu_pitch_zero_deg, imu_roll_zero_deg) clamped to [-10, 10] deg."""
    if not samples:
        return 0.0, 0.0
    pitches = [float(p) for p, _r in samples if math.isfinite(float(p))]
    rolls = [float(r) for _p, r in samples if math.isfinite(float(r))]
    pb = float(np.clip(np.median(pitches), -10.0, 10.0)) if pitches else 0.0
    rb = float(np.clip(np.median(rolls), -10.0, 10.0)) if rolls else 0.0
    return round(pb, 3), round(rb, 3)


def _valid_ir_pairs(samples: list, d_half_w_mm: float) -> list:
    return [(float(lds) - float(d_half_w_mm), float(ir)) for lds, ir in (samples or []) if math.isfinite(lds) and math.isfinite(ir) and 0.0 < ir < 240.0]


def solve_ir_linear_fit(samples: list, d_half_w_mm: float) -> dict:
    """Fit ir_mm = ir_scale * (d_lds_mm - d_half_w_mm) + wall_sensor_zero_mm across standoffs."""
    valid = _valid_ir_pairs(samples, d_half_w_mm)
    if not valid:
        return {"ir_scale": 1.0, "wall_sensor_zero_mm": 0.0}
    xs, ys = np.asarray([p[0] for p in valid], dtype=np.float64), np.asarray([p[1] for p in valid], dtype=np.float64)
    if xs.size < 2 or float(np.ptp(xs)) < 15.0:
        return {"ir_scale": 1.0, "wall_sensor_zero_mm": round(float(np.clip(np.median(ys - xs), -40.0, 120.0)), 2)}
    slope, intercept = np.polyfit(xs, ys, 1)
    return {"ir_scale": round(float(np.clip(slope, 0.5, 1.5)), 4), "wall_sensor_zero_mm": round(float(np.clip(intercept, -40.0, 120.0)), 2)}


def compute_linear_odom_scale(d_odom_m: float, d_lidar_m: float) -> float:
    """Compute diagnostic linear wheel odometry scale clamped to [0.90, 1.10]."""
    if not (math.isfinite(d_odom_m) and math.isfinite(d_lidar_m)) or abs(d_odom_m) < 0.15:
        return 1.0
    return round(float(np.clip(float(d_lidar_m) / float(d_odom_m), 0.90, 1.10)), 4)


_PARAM_BOUNDS = {
    "wheel_base_m": (0.18, 0.35), "d_front_x": (0.10, 0.25), "d_half_w": (0.12, 0.22),
    "d_rear_r": (0.12, 0.25), "turret_to_front_m": (0.16, 0.35), "turret_to_rear_m": (0.05, 0.20),
    "laser_x_offset": (-0.18, 0.05), "laser_y_offset": (-0.08, 0.08),
    "wall_sensor_zero_mm": (-40.0, 120.0), "imu_pitch_zero_deg": (-10.0, 10.0), "imu_roll_zero_deg": (-10.0, 10.0),
}


def _validated_bound_value(k: str, v):
    lo, hi = _PARAM_BOUNDS[k]
    try:
        fv = float(v)
        return fv if (math.isfinite(fv) and lo <= fv <= hi) else None
    except (TypeError, ValueError):
        return None

def validate_calibrated_kinematics(cand: dict, base: dict) -> dict:
    """Keep validated calibrated parameters within physical bounds, falling back to base otherwise."""
    out = dict(base)
    for k, v in (cand or {}).items():
        if k in _PARAM_BOUNDS:
            if (fv := _validated_bound_value(k, v)) is not None: out[k] = fv
        elif k in ("lds_is_cw", "rms_residual_mm", "calibrated_at") and v is not None:
            out[k] = v
    return out


def _ranges_to_lds_pts(ranges: list) -> list:
    return [[d, int(round(float(ranges[d]) * 1000.0)), 100] for d in range(min(360, len(ranges))) if math.isfinite(float(ranges[d])) and 0.14 <= float(ranges[d]) <= 5.0]


def _arc_median(ranges: list, lo_deg: int, hi_deg: int):
    if not ranges or len(ranges) < 360:
        return None
    vals = [float(ranges[d % 360]) for d in range(lo_deg, hi_deg + 1) if math.isfinite(float(ranges[d % 360])) and 0.14 <= float(ranges[d % 360]) <= 5.0]
    return float(np.median(vals)) if vals else None


def _arc_min(ranges: list, lo_deg: int, hi_deg: int) -> float:
    if not ranges or len(ranges) < 360:
        return 0.0
    vals = [float(ranges[d % 360]) for d in range(lo_deg, hi_deg + 1) if math.isfinite(float(ranges[d % 360])) and float(ranges[d % 360]) > 0.14]
    return min(vals) if vals else 0.0


def _driver_ready_for_cal(driver) -> tuple:
    if not (getattr(driver, "engaged", False) and getattr(driver, "auto_mode", False) and getattr(driver, "sock", None)):
        return False, "Engage robot first"
    if getattr(driver, "wheel_drops", False):
        return False, "Wheel drop active"
    return True, ""


def _log(driver, msg: str):
    if hasattr(driver, "get_logger"):
        try:
            driver.get_logger().info(f"[AUTO_CAL] {msg}")
        except Exception:
            pass


def _bumper_dict_to_bits(bumpers: dict) -> dict:
    b = bumpers or {}
    return {
        "LFRONTBIT": int(bool(b.get("LFRONT"))),
        "RFRONTBIT": int(bool(b.get("RFRONT"))),
        "LSIDEBIT": int(bool(b.get("LSIDE"))),
        "RSIDEBIT": int(bool(b.get("RSIDE"))),
    }


class AutoCalibrator:
    """Autonomous 4-phase sensor, chassis dimension, and wheel kinematics calibrator."""

    def __init__(self):
        self._lock = threading.Lock()
        self._stop_ev = threading.Event()
        self._thread = None
        self._driver = None
        self.active = False
        self.phase = "idle"
        self.message = "Ready"
        self.error = ""
        self.result = None
        self.odom_scale_check = None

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
            drv = self._driver
        if drv is None:
            return
        cancel_ev = getattr(drv, "goal_cancel_ev", None)
        if cancel_ev is not None:
            cancel_ev.set()
        if getattr(drv, "sock", None) is not None and hasattr(drv, "_send_line"):
            try:
                drv._send_line("#STOP_WHEELS")
            except Exception:
                pass

    def start(self, driver):
        with self._lock:
            if self.active:
                return False
            self.active = True
            self.error = ""
            self._driver = driver
            self.phase = "starting"
            self.message = "Starting autonomous calibration"
            self._stop_ev.clear()
            cancel_ev = getattr(driver, "goal_cancel_ev", None)
            if cancel_ev is not None:
                cancel_ev.clear()
            self._thread = threading.Thread(target=self.run_sync, args=(driver, False), daemon=True)
            self._thread.start()
            return True

    def _aborted(self, driver) -> bool:
        cancel_ev = getattr(driver, "goal_cancel_ev", None)
        cancelled = bool(cancel_ev is not None and cancel_ev.is_set())
        return self._stop_ev.is_set() or cancelled or not getattr(driver, "engaged", False) or bool(getattr(driver, "wheel_drops", False))

    def _phase0_imu_zero(self, driver):
        self._set_state("imu_zero", "Zeroing stationary IMU level bias")
        if abs(float(getattr(driver, "vx", 0.0))) >= 0.015 or abs(float(getattr(driver, "vth", 0.0))) >= 0.025:
            _log(driver, "Phase 0 IMU skipped: robot moving")
            return None
        samples = []
        for _ in range(15):
            if self._aborted(driver):
                return None
            samples.append((float(getattr(driver, "tilt_pitch_deg", 0.0)), float(getattr(driver, "tilt_roll_deg", 0.0))))
            time.sleep(0.05)
        bias = compute_imu_zero_bias(samples)
        _log(driver, f"Phase 0 IMU zero bias: pitch={bias[0]:+.3f}deg roll={bias[1]:+.3f}deg")
        return bias

    def _phase1_spin(self, driver, base: dict) -> dict:
        self._set_state("spin", "Running 13-step 360-deg spin kinematics solve")
        ranges = list(getattr(driver, "last_ranges", []) or [])
        near = _arc_min(ranges, 0, 359)
        if near < 0.30:
            if _arc_min(ranges, 155, 205) < 0.35:
                return {}
            mv = driver.execute_move_primitive(-0.18, 0.08, stop_on_obstacle=True)
            if not (mv or {}).get("success", False):
                return {}
            if hasattr(driver, "_wait_fresh_scan"):
                driver._wait_fresh_scan(timeout=1.5)
        return self._collect_and_solve_spin(driver, base)

    def _advance_spin_step(self, driver, prev_th: float):
        cur_yaw = float((getattr(driver, "amcl_pose", None) or [0.0, 0.0, 0.0])[2])
        if not (driver.execute_rotate_primitive(cur_yaw + math.pi / 6.0, wait_scan=True) or {}).get("success", False): return None, prev_th
        now_th = float(getattr(driver, "odom_th", prev_th))
        dth = wrap_angle(now_th - prev_th)
        return (None, prev_th) if abs(dth) < 0.20 else (dth, now_th)

    def _collect_and_solve_spin(self, driver, base: dict) -> dict:
        steps, cum_th, prev_th = [], 0.0, float(getattr(driver, "odom_th", 0.0))
        wb_mm = float(base.get("wheel_base_m", 0.2555)) * 1000.0
        for i in range(13):
            if self._aborted(driver): return {}
            if i > 0:
                dth, prev_th = self._advance_spin_step(driver, prev_th)
                if dth is None: return {}
                cum_th += dth
            d_mm = int(round(cum_th * 0.5 * wb_mm))
            steps.append({"step": i, "left_mm": -d_mm, "right_mm": d_mm, "scan": _ranges_to_lds_pts(getattr(driver, "last_ranges", []))})
        res = solve_spin_kinematics(steps, turret_to_front_mm=float(base["turret_to_front_m"]) * 1000.0, turret_to_rear_mm=float(base["turret_to_rear_m"]) * 1000.0, d_half_w_mm=float(base["d_half_w"]) * 1000.0)
        rms = float(res.get("rms_residual_mm", 999.0))
        _log(driver, f"Phase 1 spin solve: wb={res.get('wheel_base_m')}m lx={res.get('laser_x_offset')}m ly={res.get('laser_y_offset')}m cw={res.get('lds_is_cw')} rms={rms:.2f}mm")
        return res if rms <= 10.0 else {}

    def _record_front_touch(self, driver, b: dict, cand: dict):
        if hasattr(driver, "_wait_fresh_scan"):
            driver._wait_fresh_scan(timeout=1.5)
        try:
            fw = analyze_front_wall(_ranges_to_lds_pts(driver.last_ranges), _bumper_dict_to_bits(b))
            cand["turret_to_front_m"] = round(float(fw["turret_to_front_mm"]) / 1000.0, 4)
            cand["d_front_x"] = round(cand["turret_to_front_m"] + float(cand["laser_x_offset"]), 4)
            _log(driver, f"Phase 2 front wall: turret_to_front={cand['turret_to_front_m']:.4f}m d_front_x={cand['d_front_x']:.4f}m")
        except ValueError as exc:
            _log(driver, f"Phase 2 front wall skipped: {exc}")

    def _cal_front_wall(self, driver, wall: dict, world_yaw: float, cand: dict):
        if not (driver.execute_rotate_primitive(world_yaw, wait_scan=True) or {}).get("success", False):
            return
        driver.execute_move_primitive(wall["dist_m"] + 0.05, 0.05, stop_on_obstacle=True)
        b = getattr(driver, "bumpers", None) or {}
        if b.get("LFRONT") or b.get("RFRONT"):
            self._record_front_touch(driver, b, cand)
        if not self._aborted(driver) and _arc_min(getattr(driver, "last_ranges", []), 155, 205) >= 0.28:
            driver.execute_move_primitive(-0.10, 0.08, stop_on_obstacle=True)

    def _cal_right_wall(self, driver, world_yaw: float, cand: dict):
        if not (driver.execute_rotate_primitive(wrap_angle(world_yaw + math.pi * 0.5), wait_scan=True) or {}).get("success", False):
            return
        d_right_m = _arc_median(getattr(driver, "last_ranges", []), 265, 276)
        b = getattr(driver, "bumpers", None) or {}
        ir_mm = float(getattr(driver, "wall_sensor_mm", 255.0))
        if d_right_m is not None and 0.15 <= d_right_m <= 0.42 and 0.0 < ir_mm < 230.0:
            if b.get("RSIDE"):
                rw = analyze_right_wall([ir_mm], scan_pts=_ranges_to_lds_pts(driver.last_ranges))
                cand["d_half_w"] = float(rw.get("d_half_w_est_m", cand["d_half_w"]))
            fit = solve_ir_linear_fit([(d_right_m * 1000.0, ir_mm)], float(cand["d_half_w"]) * 1000.0)
            cand["wall_sensor_zero_mm"] = float(fit["wall_sensor_zero_mm"])
            _log(driver, f"Phase 2 right wall IR: d_right={d_right_m:.3f}m ir={ir_mm:.1f}mm zero={cand['wall_sensor_zero_mm']:.2f}mm")

    def _measure_rear_wall_if_touched(self, driver, mv: dict, cand: dict):
        if mv.get("status") not in ("stalled", "touch"):
            return
        if hasattr(driver, "_wait_fresh_scan"):
            driver._wait_fresh_scan(timeout=1.5)
        try:
            bw = analyze_rear_wall(_ranges_to_lds_pts(driver.last_ranges))
            cand["turret_to_rear_m"] = round(float(bw["turret_to_rear_mm"]) / 1000.0, 4)
            cand["d_rear_r"] = round(cand["turret_to_rear_m"] - float(cand["laser_x_offset"]), 4)
            _log(driver, f"Phase 2 rear wall ({bw.get('method')}): turret_to_rear={cand['turret_to_rear_m']:.4f}m d_rear_r={cand['d_rear_r']:.4f}m")
        except ValueError as exc:
            _log(driver, f"Phase 2 rear wall skipped: {exc}")

    def _cal_rear_wall(self, driver, world_yaw: float, cand: dict):
        if not (driver.execute_rotate_primitive(wrap_angle(world_yaw + math.pi), wait_scan=True) or {}).get("success", False):
            return
        rear_med = _arc_median(getattr(driver, "last_ranges", []), 170, 190)
        if rear_med is None or rear_med > 0.45:
            return
        mv = driver.execute_move_primitive(-(rear_med + 0.03), 0.05, stop_on_obstacle=True) or {}
        self._measure_rear_wall_if_touched(driver, mv, cand)
        if _arc_min(getattr(driver, "last_ranges", []), -10, 10) >= 0.30:
            driver.execute_move_primitive(0.18, 0.08, stop_on_obstacle=True)

    def _phase2_wall_dims(self, driver, cand: dict) -> dict:
        self._set_state("walls", "Calibrating front, right IR, and rear chassis offsets")
        wall = find_best_flat_wall(list(getattr(driver, "last_ranges", []) or []))
        if wall is None or self._aborted(driver):
            return cand
        cur_yaw = float((getattr(driver, "amcl_pose", None) or [0.0, 0.0, 0.0])[2])
        world_yaw = wrap_angle(cur_yaw + float(wall["normal_yaw_rad"]))
        self._cal_front_wall(driver, wall, world_yaw, cand)
        if not self._aborted(driver):
            self._cal_right_wall(driver, world_yaw, cand)
        if not self._aborted(driver):
            self._cal_rear_wall(driver, world_yaw, cand)
        return cand

    def _phase3_odom_check(self, driver):
        self._set_state("odom_check", "Checking linear wheel odometry scale")
        r0 = _arc_median(getattr(driver, "last_ranges", []), -5, 5)
        if r0 is None or r0 < 0.70 or self._aborted(driver):
            return None
        ox0, oy0 = float(getattr(driver, "odom_x", 0.0)), float(getattr(driver, "odom_y", 0.0))
        mv = driver.execute_move_primitive(0.45, 0.12, stop_on_obstacle=True) or {}
        if mv.get("status") != "done":
            return None
        if hasattr(driver, "_wait_fresh_scan"):
            driver._wait_fresh_scan(timeout=1.5)
        r1 = _arc_median(getattr(driver, "last_ranges", []), -5, 5)
        d_odom = math.hypot(float(getattr(driver, "odom_x", 0.0)) - ox0, float(getattr(driver, "odom_y", 0.0)) - oy0)
        scale = compute_linear_odom_scale(d_odom, abs(r0 - r1)) if r1 is not None else None
        _log(driver, f"Phase 3 odom check: d_odom={d_odom:.3f}m r0={r0:.3f}m r1={r1} scale={scale}")
        return scale

    def _run_phases_locked(self, driver, base: dict) -> tuple:
        cand = dict(base)
        imu = self._phase0_imu_zero(driver)
        if imu is not None:
            cand["imu_pitch_zero_deg"], cand["imu_roll_zero_deg"] = imu
        if self._aborted(driver):
            return None, None
        sp = self._phase1_spin(driver, cand)
        for k in ("wheel_base_m", "laser_x_offset", "laser_y_offset", "lds_is_cw", "rms_residual_mm"):
            if k in sp:
                cand[k] = sp[k]
        if self._aborted(driver):
            return None, None
        cand = self._phase2_wall_dims(driver, cand)
        if self._aborted(driver):
            return None, None
        return cand, self._phase3_odom_check(driver)

    def _apply_and_persist_cal(self, driver, cand: dict, base: dict, odom_chk) -> dict:
        cand["calibrated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        saved = save_kinematics(validate_calibrated_kinematics(cand, base))
        driver.kinematics = saved
        if getattr(driver, "motion_tracker", None) is not None:
            driver.motion_tracker.wall_sensor_zero_mm = float(saved.get("wall_sensor_zero_mm", 0.0))
        if hasattr(driver, "_send_geom_config"):
            driver._send_geom_config()
        with self._lock:
            self.result, self.odom_scale_check, self.error = saved, odom_chk, ""
        self._set_state("done", "Autonomous calibration saved & applied", active=False)
        _log(driver, f"Saved kinematics: {saved} odom_scale_check={odom_chk}")
        return {"success": True, "saved": saved, "odom_scale_check": odom_chk}

    def _cal_cancelled(self, cancel_ev, clear_stop: bool, stopped: bool) -> bool:
        return stopped or (not clear_stop and cancel_ev is not None and cancel_ev.is_set())

    def _prepare_run_sync(self, driver, clear_stop: bool):
        ok, msg = _driver_ready_for_cal(driver)
        if not ok:
            with self._lock: self.error = msg
            self._set_state("error", msg, active=False)
            return False, msg
        with self._lock:
            self._driver = driver
            if clear_stop: self._stop_ev.clear()
            stopped = self._stop_ev.is_set()
        cancel_ev = getattr(driver, "goal_cancel_ev", None)
        if self._cal_cancelled(cancel_ev, clear_stop, stopped):
            self._set_state("cancelled", "Autonomous calibration cancelled", active=False)
            return False, "Cancelled"
        if clear_stop and cancel_ev is not None: cancel_ev.clear()
        return True, ""

    @staticmethod
    def _cleanup_after_cal(driver):
        ch_lock = getattr(driver, "_chamfer_lock", None)
        if ch_lock is not None:
            with ch_lock: driver._chamfer_scan = None
        tr = getattr(driver, "_realtime_tracker", None)
        if tr is not None and hasattr(tr, "reset"): tr.reset()
        driver.busy_maneuver = None

    def run_sync(self, driver, clear_stop: bool = True) -> dict:
        """Execute full 4-phase calibration safely under ctrl_lock, persist, and push #GEOM."""
        ok, msg = self._prepare_run_sync(driver, clear_stop)
        if not ok: return {"success": False, "message": msg}
        base = load_kinematics()
        with (getattr(driver, "ctrl_lock", None) or nullcontext()):
            driver.busy_maneuver = "auto_cal"
            try:
                cand, odom_chk = self._run_phases_locked(driver, base)
                if cand is None or self._aborted(driver):
                    self._set_state("cancelled", "Autonomous calibration cancelled", active=False)
                    return {"success": False, "message": "Cancelled"}
                return self._apply_and_persist_cal(driver, cand, base, odom_chk)
            except Exception as exc:
                with self._lock: self.error = str(exc)
                self._set_state("error", f"Auto-calibration failed: {exc}", active=False)
                return {"success": False, "message": str(exc)}
            finally:
                self._cleanup_after_cal(driver)
