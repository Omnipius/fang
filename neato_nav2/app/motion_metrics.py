# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Motion-quality telemetry ring buffers, scan summaries, and smoothness scoring."""

from collections import deque
from datetime import datetime, timezone
import math
import os
import threading
import time
from zoneinfo import ZoneInfo

_EVENT_KEYS = (
    "WALL_TOUCH",
    "BUMPER",
    "OBSTACLE",
    "CLIFF",
    "WHEEL_SNAG",
    "STALLED",
    "WATCHDOG",
    "WHEEL_DROP",
    "UART_FAULT",
    "UART_RECOVERED",
    "UART_DEAD",
    "REACHED",
    "EDGE_DONE",
)


def utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def local_iso(tz_name: str = None) -> str:
    """Return ISO-8601 timestamp in configured timezone (NEATO_TIMEZONE/TZ), falling back to UTC."""
    name = (tz_name or os.environ.get("NEATO_TIMEZONE") or os.environ.get("TZ") or "UTC").strip()
    try:
        tz = ZoneInfo(name)
    except Exception:
        tz = timezone.utc
    return datetime.now(tz).isoformat(timespec="seconds")


def _quantile(sorted_vals: list, q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, float(q))) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    return float(sorted_vals[lo] * (1.0 - (pos - lo)) + sorted_vals[hi] * (pos - lo))


def _gap_bucket_stats(vals: list) -> dict:
    svals = sorted(vals)
    n = len(svals)
    if not n:
        return {"samples": 0, "mean_mm": None, "median_mm": None, "p90_mm": None, "within_15mm_pct": None}
    return {
        "samples": n,
        "mean_mm": round(sum(svals) / n, 1),
        "median_mm": round(_quantile(svals, 0.5), 1),
        "p90_mm": round(_quantile(svals, 0.9), 1),
        "within_15mm_pct": round(100.0 * sum(1 for g in svals if g <= 15.0) / n, 1),
    }


def _grade_within(stops_per_min: float, stopped_pct: float, accel_rms: float, limits: tuple) -> bool:
    return stops_per_min <= limits[0] and stopped_pct <= limits[1] and accel_rms <= limits[2]


def _smoothness_grade(active_s: float, stops_per_min: float, stopped_pct: float, accel_rms: float) -> str:
    if active_s < 1.0:
        return "NO_DATA"
    if _grade_within(stops_per_min, stopped_pct, accel_rms, (2.0, 15.0, 0.18)):
        return "SMOOTH"
    return "MODERATE" if _grade_within(stops_per_min, stopped_pct, accel_rms, (6.0, 35.0, 0.32)) else "JERKY"


def format_segment_log(metrics: dict) -> str:
    """Format a compact single-line summary of segment motion quality for logs."""
    if not metrics:
        return "[MOTION] no data"
    kind = str(metrics.get("kind", "seg")).upper()
    wg = metrics.get("wall_gap_mm") or {}
    wg_med, wg_pct = wg.get("median_mm"), wg.get("within_15mm_pct")
    wg_str = f"{wg_med:.1f}mm (<=15mm:{wg_pct:.0f}%)" if wg_med is not None else "n/a"
    ev = metrics.get("events") or {}
    return (
        f"[MOTION_{kind}] label={metrics.get('label', '')} grade={metrics.get('smoothness_grade', 'NO_DATA')} "
        f"dur={metrics.get('duration_s', 0.0):.1f}s dist={metrics.get('distance_m', 0.0):.2f}m "
        f"mean_v={metrics.get('mean_v_mps', 0.0):.3f}m/s "
        f"stops={metrics.get('stop_count', 0)} ({metrics.get('stops_per_min', 0.0):.1f}/min) "
        f"stopped={metrics.get('stopped_pct', 0.0):.1f}% pivot={metrics.get('pivot_pct', 0.0):.1f}% "
        f"accel_rms={metrics.get('accel_rms_mps2', 0.0):.3f} jerk_rms={metrics.get('jerk_rms_mps3', 0.0):.3f} "
        f"wall_gap_med={wg_str} "
        f"touches={ev.get('WALL_TOUCH', 0)} bumpers={ev.get('BUMPER', 0)} "
        f"vac={metrics.get('vac_rpm_median', 0)} brush={metrics.get('brush_rpm_median', 0)}"
    )


def _append_if_in(bucket: list, r: float, cond: bool):
    if cond:
        bucket.append(r)


def _bin_scan_ray(deg: int, r: float, quads: dict, sectors: dict):
    _append_if_in(quads["fwd"], r, deg <= 20 or deg >= 340)
    _append_if_in(quads["left"], r, 70 <= deg <= 110)
    _append_if_in(quads["rear"], r, 160 <= deg <= 200)
    _append_if_in(quads["right"], r, 250 <= deg <= 290)
    sectors[(int(((deg + 15) % 360) // 30) * 30) % 360].append(r)


def _maybe_bin_scan_ray(deg: int, r: float, quads: dict, sectors: dict):
    if 0.16 <= r <= 5.05:
        _bin_scan_ray(deg, r, quads, sectors)


def _sector_summary(vals: list) -> dict:
    if not vals:
        return {"min": None, "med": None, "n": 0}
    return {"min": round(min(vals), 3), "med": round(_quantile(sorted(vals), 0.5), 3), "n": len(vals)}


def _round_min_or_none(vals: list):
    return round(min(vals), 3) if vals else None

def _valid_scan_ranges(ranges) -> bool:
    return bool(ranges) and len(ranges) >= 360


def _build_scan_summary(quads: dict, sectors: dict) -> dict:
    return {
        "quads": {k: _round_min_or_none(v) for k, v in quads.items()},
        "sectors_30deg": {str(deg): _sector_summary(vals) for deg, vals in sectors.items()},
    }


def summarize_scan(ranges: list) -> dict:
    """Compute 4-quadrant min distances and 30-degree sector stats from a 360-ray scan."""
    if not _valid_scan_ranges(ranges):
        return {"quads": {"fwd": None, "left": None, "rear": None, "right": None}, "sectors_30deg": {}}
    quads = {"fwd": [], "left": [], "rear": [], "right": []}
    sectors = {d: [] for d in range(0, 360, 30)}
    for deg in range(360):
        _maybe_bin_scan_ray(deg, float(ranges[deg]), quads, sectors)
    return _build_scan_summary(quads, sectors)


def _seg_weight(m: dict) -> float:
    return float(m.get("active_s", 0.0)) or float(m.get("duration_s", 0.0))


def _weighted_rms(segs: list, key: str, w_sum: float) -> float:
    return math.sqrt(sum(_seg_weight(m) * (float(m.get(key, 0.0)) ** 2) for m in segs) / w_sum)


def _empty_run_summary() -> dict:
    return {
        "segment_count": 0, "duration_s": 0.0, "distance_m": 0.0, "active_s": 0.0,
        "stopped_s": 0.0, "stopped_pct": 0.0, "stop_count": 0, "stops_per_min": 0.0,
        "stops_per_m": 0.0, "mean_v_mps": 0.0, "accel_rms_mps2": 0.0, "jerk_rms_mps3": 0.0,
        "wall_touch_total": 0, "bumper_total": 0, "smoothness_grade": "NO_DATA",
    }


def _sum_seg_field(segs: list, key: str, cast=float):
    return sum(cast(m.get(key, 0.0)) for m in segs)


def _sum_seg_event(segs: list, event_key: str) -> int:
    return sum(int((m.get("events") or {}).get(event_key, 0)) for m in segs)


def _stop_rates(act: float, dist: float, stopped: float, stops: int) -> tuple:
    stopped_pct = (100.0 * stopped / act) if act > 0.0 else 0.0
    stops_per_min = (stops * 60.0 / act) if act > 0.0 else 0.0
    stops_per_m = (stops / dist) if dist > 0.1 else 0.0
    return stopped_pct, stops_per_min, stops_per_m


def _valid_motion_segs(room_metrics: list) -> list:
    return [m for m in (room_metrics or []) if isinstance(m, dict) and m.get("duration_s", 0.0) > 0.0]

def summarize_run_motion(room_metrics: list) -> dict:
    """Aggregate overall mission motion metrics from per-segment records."""
    segs = _valid_motion_segs(room_metrics)
    if not segs: return _empty_run_summary()
    dur, dist = _sum_seg_field(segs, "duration_s"), _sum_seg_field(segs, "distance_m")
    act, stopped = _sum_seg_field(segs, "active_s"), _sum_seg_field(segs, "stopped_s")
    stops, w_sum = _sum_seg_field(segs, "stop_count", int), (sum(_seg_weight(m) for m in segs) or 1.0)
    mean_v = sum(_seg_weight(m) * float(m.get("mean_v_mps", 0.0)) for m in segs) / w_sum
    accel_rms, jerk_rms = _weighted_rms(segs, "accel_rms_mps2", w_sum), _weighted_rms(segs, "jerk_rms_mps3", w_sum)
    stopped_pct, stops_per_min, stops_per_m = _stop_rates(act, dist, stopped, stops)
    return {
        "segment_count": len(segs), "duration_s": round(dur, 1), "distance_m": round(dist, 2),
        "active_s": round(act, 1), "stopped_s": round(stopped, 1), "stopped_pct": round(stopped_pct, 1),
        "stop_count": stops, "stops_per_min": round(stops_per_min, 2), "stops_per_m": round(stops_per_m, 2),
        "mean_v_mps": round(mean_v, 3), "accel_rms_mps2": round(accel_rms, 3), "jerk_rms_mps3": round(jerk_rms, 3),
        "wall_touch_total": _sum_seg_event(segs, "WALL_TOUCH"), "bumper_total": _sum_seg_event(segs, "BUMPER"),
        "smoothness_grade": _smoothness_grade(act, stops_per_min, stopped_pct, accel_rms),
    }


def _record_stopped_tick(seg: dict, t: float):
    if not seg["_was_fast"]: return
    if seg["_stop_enter_ts"] is None:
        seg["_stop_enter_ts"] = t
    elif not seg["_stop_counted"] and (t - seg["_stop_enter_ts"]) >= 0.25:
        seg["stop_count"] += 1
        seg["_stop_counted"], seg["_was_fast"] = True, False

def _update_stop_counter(seg: dict, esp_mode: int, vx: float, vth: float, t: float):
    if int(esp_mode) not in (1, 6): return
    avx, avth = abs(float(vx)), abs(float(vth))
    if avx >= 0.045: seg["_was_fast"], seg["_stop_enter_ts"], seg["_stop_counted"] = True, None, False
    elif avx < 0.015 and avth < 0.15: _record_stopped_tick(seg, t)
    else: seg["_stop_enter_ts"] = None


def _record_lds_wall_match(lm: float, gap_val, out: dict):
    out["lds"].append(lm)
    if gap_val is not None and abs(gap_val - lm) <= 15.0:
        out["agreed"].append(lm)
        out["delta"].append(gap_val - lm)

def _record_wall_gap(gap_val, steady: bool, out: dict):
    if gap_val is None:
        return
    out["wall"].append(gap_val)
    if steady:
        out["steady"].append(gap_val)


def _wall_gap_or_none(wm: float, zero: float):
    lo = max(0.0, zero - 10.0)
    return max(0.0, wm - zero) if (lo <= wm <= zero + 120.0) else None


def _collect_wall_gaps(s: dict, zero: float, out: dict):
    steady = int(s.get("mode", 0)) == 1 and float(s["vx"]) >= 0.035
    gap_val = _wall_gap_or_none(float(s["wall_mm"]), zero)
    _record_wall_gap(gap_val, steady, out)
    lm = float(s.get("lds_wall_mm", -1.0))
    if steady and 0.0 <= lm <= 120.0:
        _record_lds_wall_match(lm, gap_val, out)


def _append_deriv_step(prev: dict, cur: dict, ax_list: list, ax_times: list, wz_list: list):
    dt_pair = cur["t"] - prev["t"]
    if not (0.02 <= dt_pair <= 0.6):
        return
    ax_list.append((float(cur["vx"]) - float(prev["vx"])) / dt_pair)
    ax_times.append(cur["t"])
    wz_list.append((float(cur["vth"]) - float(prev["vth"])) / dt_pair)


def _jerk_val_if_valid(ax_list: list, ax_times: list, k: int):
    dt = ax_times[k] - ax_times[k - 1]
    return (ax_list[k] - ax_list[k - 1]) / dt if (0.02 <= dt <= 0.6) else None


def _rms_arr(arr: list) -> float:
    return math.sqrt(sum(v * v for v in arr) / len(arr)) if arr else 0.0


def _compute_deriv_stats(samples: list) -> tuple:
    ax_list, ax_times, wz_list = [], [], []
    for idx in range(1, len(samples)):
        _append_deriv_step(samples[idx - 1], samples[idx], ax_list, ax_times, wz_list)
    jerk = list(filter(lambda v: v is not None, map(lambda k: _jerk_val_if_valid(ax_list, ax_times, k), range(1, len(ax_list)))))
    return _rms_arr(ax_list), _rms_arr(jerk), _rms_arr(wz_list)


def _bucket_sample_motion(acc: dict, dt: float, vx: float, vth: float):
    if abs(vx) < 0.015 and abs(vth) < 0.08: acc["stopped_s"] += dt
    elif abs(vx) < 0.02 and abs(vth) >= 0.12: acc["pivot_s"] += dt

def _append_pos(bucket: list, val, cast):
    if val > 0: bucket.append(cast(val))

def _accumulate_samples(samples: list, zero: float) -> dict:
    acc = {"active_s": 0.0, "stopped_s": 0.0, "pivot_s": 0.0, "speeds": [], "wall": [], "steady": [], "lds": [], "agreed": [], "delta": [], "vac": [], "brush": [], "lds_hz": []}
    for s in samples:
        dt, vx, vth = float(s["dt"]), float(s["vx"]), float(s["vth"])
        acc["active_s"] += dt
        acc["speeds"].append(abs(vx))
        _bucket_sample_motion(acc, dt, vx, vth)
        _collect_wall_gaps(s, zero, acc)
        _append_pos(acc["vac"], s["vac_rpm"], int)
        _append_pos(acc["brush"], s["brush_rpm"], int)
        _append_pos(acc["lds_hz"], s["lds_hz"], float)
    return acc


def _build_wall_gap_info(acc: dict) -> dict:
    info = _gap_bucket_stats(acc["wall"])
    info["steady_fwd"] = _gap_bucket_stats(acc["steady"])
    info["lds_steady_fwd"] = _gap_bucket_stats(acc["lds"])
    agreed = _gap_bucket_stats(acc["agreed"])
    deltas = acc["delta"]
    agreed["mean_ir_minus_lds_mm"] = round(sum(deltas) / len(deltas), 1) if deltas else None
    info["agreed_steady_fwd"] = agreed
    return info


class MotionQualityTracker:
    """Tracks high-rate #T/#E telemetry in ring buffers and scores segment smoothness."""

    def __init__(self, telemetry_cap: int = 360, events_cap: int = 80, wall_sensor_zero_mm: float = 0.0):
        self.lock = threading.Lock()
        self.telemetry = deque(maxlen=telemetry_cap)
        self.events = deque(maxlen=events_cap)
        self.wall_sensor_zero_mm = float(wall_sensor_zero_mm)
        self._last_t = None
        self.active = None

    @staticmethod
    def format_segment_log(metrics: dict) -> str:
        return format_segment_log(metrics)

    @staticmethod
    def summarize_scan(ranges: list) -> dict:
        return summarize_scan(ranges)

    def start_segment(self, kind: str, label: str = "", now_t: float = None):
        t = float(now_t) if now_t is not None else time.monotonic()
        with self.lock:
            self.active = {
                "kind": str(kind or "stripes"), "label": str(label or ""), "start_ts": t,
                "samples": deque(maxlen=7200), "events": {k: 0 for k in _EVENT_KEYS}, "last_odom": None,
                "distance_m": 0.0, "stop_count": 0, "_was_fast": False,
                "_stop_enter_ts": None, "_stop_counted": False,
            }

    @staticmethod
    def _build_telemetry_row(t, dt, esp_mode, pose, odom_x, odom_y, odom_th, vx, vth, wall_sensor_mm, lds_wall_gap_mm, bmask, wheel_drops, vac_rpm, brush_rpm, lds_hz) -> dict:
        return {
            "t": round(t, 3), "dt": round(dt, 3), "mode": int(esp_mode), "amcl": pose,
            "odom": [round(float(odom_x), 3), round(float(odom_y), 3), round(float(odom_th), 3)],
            "vx": round(float(vx), 3), "vth": round(float(vth), 3),
            "wall_mm": round(float(wall_sensor_mm), 1), "lds_wall_mm": round(float(lds_wall_gap_mm), 1),
            "bmask": int(bmask), "drop": bool(wheel_drops),
            "vac_rpm": int(vac_rpm), "brush_rpm": int(brush_rpm), "lds_hz": round(float(lds_hz), 2),
        }

    @staticmethod
    def _accum_seg_dist(seg: dict, cur_xy: tuple):
        if seg["last_odom"] is None:
            return
        step = math.hypot(cur_xy[0] - seg["last_odom"][0], cur_xy[1] - seg["last_odom"][1])
        if step < 0.5:
            seg["distance_m"] += step

    @staticmethod
    def _advance_seg_telemetry(seg: dict, row: dict, cur_xy: tuple, esp_mode: int, vx: float, vth: float, t: float):
        seg["samples"].append(row)
        MotionQualityTracker._accum_seg_dist(seg, cur_xy)
        seg["last_odom"] = cur_xy
        _update_stop_counter(seg, esp_mode, vx, vth, t)

    @staticmethod
    def _pose3(amcl_pose) -> list:
        if amcl_pose and len(amcl_pose) >= 3:
            return [round(float(amcl_pose[i]), 3) for i in range(3)]
        return [0.0, 0.0, 0.0]

    def _step_dt(self, t: float) -> float:
        raw_dt = (t - self._last_t) if (self._last_t is not None and t > self._last_t) else 0.10
        self._last_t = t
        return max(0.02, min(1.0, raw_dt))

    def record_telemetry(
        self, odom_x: float, odom_y: float, odom_th: float, amcl_pose: list,
        vx: float, vth: float, bmask: int, wheel_drops: bool, esp_mode: int,
        vac_rpm: int, brush_rpm: int, wall_sensor_mm: float, lds_hz: float,
        now_t: float = None, lds_wall_gap_mm: float = -1.0,
    ):
        t = float(now_t) if now_t is not None else time.monotonic()
        pose = self._pose3(amcl_pose)
        with self.lock:
            row = self._build_telemetry_row(t, self._step_dt(t), esp_mode, pose, odom_x, odom_y, odom_th, vx, vth, wall_sensor_mm, lds_wall_gap_mm, bmask, wheel_drops, vac_rpm, brush_rpm, lds_hz)
            self.telemetry.append(row)
            if self.active is not None:
                self._advance_seg_telemetry(self.active, row, (float(odom_x), float(odom_y)), esp_mode, vx, vth, t)

    @staticmethod
    def _inc_seg_event(seg, ev: str):
        if seg is None:
            return
        key = ev.split()[0]
        if key in seg["events"]:
            seg["events"][key] += 1

    def record_event(self, event: str, kind: str = "esp", now_t: float = None):
        t = float(now_t) if now_t is not None else time.monotonic()
        ev = str(event or "").strip()
        if not ev:
            return
        with self.lock:
            self.events.append({"t": round(t, 3), "kind": str(kind), "event": ev})
            self._inc_seg_event(self.active, ev)

    @staticmethod
    def _median_or_zero(vals: list) -> float:
        return _quantile(sorted(vals), 0.5) if vals else 0.0

    @staticmethod
    def _seg_duration_s(seg: dict, samples: list, t: float) -> float:
        dur = max(0.0, t - seg["start_ts"])
        return max(dur, samples[-1]["t"] - samples[0]["t"]) if len(samples) >= 2 else dur

    def _compute_metrics(self, seg: dict, now_t: float = None) -> dict:
        t, samples = (float(now_t) if now_t is not None else time.monotonic()), seg["samples"]
        acc = _accumulate_samples(samples, float(self.wall_sensor_zero_mm))
        active_s, (accel_rms, jerk_rms, yaw_accel_rms) = acc["active_s"], _compute_deriv_stats(samples)
        speeds_sorted, dist_m, stops = sorted(acc["speeds"]), float(seg["distance_m"]), int(seg["stop_count"])
        mean_v = sum(abs(float(s["vx"])) * float(s["dt"]) for s in samples) / active_s if active_s > 0.0 else 0.0
        stopped_pct, stops_per_min, stops_per_m = _stop_rates(active_s, dist_m, acc["stopped_s"], stops)
        pivot_pct = (100.0 * acc["pivot_s"] / active_s) if active_s > 0.0 else 0.0
        return {
            "kind": seg["kind"], "label": seg["label"], "duration_s": round(self._seg_duration_s(seg, samples, t), 1),
            "distance_m": round(dist_m, 2), "active_s": round(active_s, 1),
            "stopped_s": round(acc["stopped_s"], 1), "stopped_pct": round(stopped_pct, 1),
            "pivot_s": round(acc["pivot_s"], 1), "pivot_pct": round(pivot_pct, 1),
            "stop_count": stops, "stops_per_min": round(stops_per_min, 2), "stops_per_m": round(stops_per_m, 2),
            "mean_v_mps": round(mean_v, 3), "median_v_mps": round(_quantile(speeds_sorted, 0.5), 3),
            "p10_v_mps": round(_quantile(speeds_sorted, 0.1), 3), "p90_v_mps": round(_quantile(speeds_sorted, 0.9), 3),
            "accel_rms_mps2": round(accel_rms, 3), "jerk_rms_mps3": round(jerk_rms, 3),
            "yaw_accel_rms_rads2": round(yaw_accel_rms, 3), "wall_gap_mm": _build_wall_gap_info(acc),
            "vac_rpm_median": int(round(self._median_or_zero(acc["vac"]))),
            "brush_rpm_median": int(round(self._median_or_zero(acc["brush"]))),
            "lds_hz_median": round(self._median_or_zero(acc["lds_hz"]), 2),
            "events": dict(seg["events"]),
            "smoothness_grade": _smoothness_grade(active_s, stops_per_min, stopped_pct, accel_rms),
        }

    @staticmethod
    def _copy_seg_locked(seg: dict) -> dict:
        return {
            **seg,
            "samples": list(seg["samples"]),
            "events": dict(seg["events"]),
        }

    def finish_segment(self, now_t: float = None):
        with self.lock:
            seg = self.active
            self.active = None
            seg_copy = self._copy_seg_locked(seg) if seg is not None else None
        return self._compute_metrics(seg_copy, now_t=now_t) if seg_copy is not None else None

    def get_active_live(self, now_t: float = None):
        with self.lock:
            seg_copy = self._copy_seg_locked(self.active) if self.active is not None else None
        return self._compute_metrics(seg_copy, now_t=now_t) if seg_copy is not None else None

    def get_snapshot(self, status_dict: dict, ranges: list) -> dict:
        with self.lock:
            seg_copy = self._copy_seg_locked(self.active) if self.active is not None else None
            recent_events, recent_telemetry = list(self.events)[-60:], list(self.telemetry)[-180:]
        live_seg = self._compute_metrics(seg_copy) if seg_copy is not None else None
        return {
            "captured_at": utc_iso(),
            "status": dict(status_dict or {}),
            "clearances": summarize_scan(ranges),
            "active_segment_live": live_seg,
            "recent_events": recent_events,
            "recent_telemetry": recent_telemetry,
        }
