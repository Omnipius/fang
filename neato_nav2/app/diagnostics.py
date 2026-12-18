#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Motion-quality telemetry tracker and persistent fault/run flight recorder."""

from collections import deque
from datetime import datetime, timezone
import json
import math
import os
import re
import threading
import time


_EVENT_KEYS = (
    "WALL_TOUCH",
    "BUMPER",
    "OBSTACLE",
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


def _utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _quantile(sorted_vals: list, q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, float(q))) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def format_segment_log(metrics: dict) -> str:
    """Format a compact single-line summary of segment motion quality for logs."""
    if not metrics:
        return "[MOTION] no data"
    kind = str(metrics.get("kind", "seg")).upper()
    wg = metrics.get("wall_gap_mm") or {}
    wg_med = wg.get("median_mm")
    wg_pct = wg.get("within_15mm_pct")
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


def summarize_scan(ranges: list) -> dict:
    """Compute 4-quadrant min distances and 30-degree sector stats from a 360-ray scan."""
    if not ranges or len(ranges) < 360:
        return {
            "quads": {"fwd": None, "left": None, "rear": None, "right": None},
            "sectors_30deg": {},
        }
    fwd, left, rear, right = [], [], [], []
    sectors = {d: [] for d in range(0, 360, 30)}
    for deg in range(360):
        r = float(ranges[deg])
        if not (0.16 <= r <= 5.05):
            continue
        if deg <= 20 or deg >= 340:
            fwd.append(r)
        if 70 <= deg <= 110:
            left.append(r)
        if 160 <= deg <= 200:
            rear.append(r)
        if 250 <= deg <= 290:
            right.append(r)
        b = (int(((deg + 15) % 360) // 30) * 30) % 360
        sectors[b].append(r)

    sec_out = {}
    for deg, vals in sectors.items():
        if vals:
            vals.sort()
            sec_out[str(deg)] = {
                "min": round(vals[0], 3),
                "med": round(_quantile(vals, 0.5), 3),
                "n": len(vals),
            }
        else:
            sec_out[str(deg)] = {"min": None, "med": None, "n": 0}

    return {
        "quads": {
            "fwd": round(min(fwd), 3) if fwd else None,
            "left": round(min(left), 3) if left else None,
            "rear": round(min(rear), 3) if rear else None,
            "right": round(min(right), 3) if right else None,
        },
        "sectors_30deg": sec_out,
    }


def summarize_run_motion(room_metrics: list) -> dict:
    """Aggregate overall mission motion metrics from per-segment records."""
    segs = [m for m in (room_metrics or []) if isinstance(m, dict) and m.get("duration_s", 0.0) > 0.0]
    if not segs:
        return {
            "segment_count": 0,
            "duration_s": 0.0,
            "distance_m": 0.0,
            "active_s": 0.0,
            "stopped_s": 0.0,
            "stopped_pct": 0.0,
            "stop_count": 0,
            "stops_per_min": 0.0,
            "stops_per_m": 0.0,
            "mean_v_mps": 0.0,
            "accel_rms_mps2": 0.0,
            "jerk_rms_mps3": 0.0,
            "wall_touch_total": 0,
            "bumper_total": 0,
            "smoothness_grade": "NO_DATA",
        }
    dur = sum(float(m.get("duration_s", 0.0)) for m in segs)
    dist = sum(float(m.get("distance_m", 0.0)) for m in segs)
    act = sum(float(m.get("active_s", 0.0)) for m in segs)
    stopped = sum(float(m.get("stopped_s", 0.0)) for m in segs)
    stops = sum(int(m.get("stop_count", 0)) for m in segs)
    touches = sum(int((m.get("events") or {}).get("WALL_TOUCH", 0)) for m in segs)
    bumpers = sum(int((m.get("events") or {}).get("BUMPER", 0)) for m in segs)
    w_sum = sum(float(m.get("active_s", 0.0)) or float(m.get("duration_s", 0.0)) for m in segs) or 1.0
    mean_v = sum((float(m.get("active_s", 0.0)) or float(m.get("duration_s", 0.0))) * float(m.get("mean_v_mps", 0.0)) for m in segs) / w_sum
    accel_rms = math.sqrt(sum((float(m.get("active_s", 0.0)) or float(m.get("duration_s", 0.0))) * (float(m.get("accel_rms_mps2", 0.0)) ** 2) for m in segs) / w_sum)
    jerk_rms = math.sqrt(sum((float(m.get("active_s", 0.0)) or float(m.get("duration_s", 0.0))) * (float(m.get("jerk_rms_mps3", 0.0)) ** 2) for m in segs) / w_sum)
    stopped_pct = (100.0 * stopped / act) if act > 0.0 else 0.0
    stops_per_min = (stops * 60.0 / act) if act > 0.0 else 0.0
    stops_per_m = (stops / dist) if dist > 0.1 else 0.0
    if act < 1.0:
        grade = "NO_DATA"
    elif stops_per_min <= 2.0 and stopped_pct <= 15.0 and accel_rms <= 0.18:
        grade = "SMOOTH"
    elif stops_per_min <= 6.0 and stopped_pct <= 35.0 and accel_rms <= 0.32:
        grade = "MODERATE"
    else:
        grade = "JERKY"
    return {
        "segment_count": len(segs),
        "duration_s": round(dur, 1),
        "distance_m": round(dist, 2),
        "active_s": round(act, 1),
        "stopped_s": round(stopped, 1),
        "stopped_pct": round(stopped_pct, 1),
        "stop_count": stops,
        "stops_per_min": round(stops_per_min, 2),
        "stops_per_m": round(stops_per_m, 2),
        "mean_v_mps": round(mean_v, 3),
        "accel_rms_mps2": round(accel_rms, 3),
        "jerk_rms_mps3": round(jerk_rms, 3),
        "wall_touch_total": touches,
        "bumper_total": bumpers,
        "smoothness_grade": grade,
    }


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
                "kind": str(kind or "stripes"),
                "label": str(label or ""),
                "start_ts": t,
                "samples": [],
                "events": {k: 0 for k in _EVENT_KEYS},
                "last_odom": None,
                "distance_m": 0.0,
                "stop_count": 0,
                "_was_fast": False,
                "_stop_enter_ts": None,
                "_stop_counted": False,
            }

    def record_telemetry(
        self,
        odom_x: float,
        odom_y: float,
        odom_th: float,
        amcl_pose: list,
        vx: float,
        vth: float,
        bmask: int,
        wheel_drops: bool,
        esp_mode: int,
        vac_rpm: int,
        brush_rpm: int,
        wall_sensor_mm: float,
        lds_hz: float,
        now_t: float = None,
        lds_wall_gap_mm: float = -1.0,
    ):
        t = float(now_t) if now_t is not None else time.monotonic()
        with self.lock:
            dt = (t - self._last_t) if (self._last_t is not None and t > self._last_t) else 0.10
            if dt > 1.0:
                dt = 1.0
            elif dt < 0.02:
                dt = 0.02
            self._last_t = t

            row = {
                "t": round(t, 3),
                "dt": round(dt, 3),
                "mode": int(esp_mode),
                "amcl": [round(float(amcl_pose[0]), 3), round(float(amcl_pose[1]), 3), round(float(amcl_pose[2]), 3)]
                if amcl_pose and len(amcl_pose) >= 3
                else [0.0, 0.0, 0.0],
                "odom": [round(float(odom_x), 3), round(float(odom_y), 3), round(float(odom_th), 3)],
                "vx": round(float(vx), 3),
                "vth": round(float(vth), 3),
                "wall_mm": round(float(wall_sensor_mm), 1),
                "lds_wall_mm": round(float(lds_wall_gap_mm), 1),
                "bmask": int(bmask),
                "drop": bool(wheel_drops),
                "vac_rpm": int(vac_rpm),
                "brush_rpm": int(brush_rpm),
                "lds_hz": round(float(lds_hz), 2),
            }
            self.telemetry.append(row)

            seg = self.active
            if seg is not None:
                seg["samples"].append(row)
                prev_xy = seg["last_odom"]
                cur_xy = (float(odom_x), float(odom_y))
                if prev_xy is not None:
                    step = math.hypot(cur_xy[0] - prev_xy[0], cur_xy[1] - prev_xy[1])
                    if step < 0.5:
                        seg["distance_m"] += step
                seg["last_odom"] = cur_xy

                if int(esp_mode) in (1, 6):
                    avx = abs(float(vx))
                    avth = abs(float(vth))
                    if avx >= 0.045:
                        seg["_was_fast"] = True
                        seg["_stop_enter_ts"] = None
                        seg["_stop_counted"] = False
                    elif avx < 0.015 and avth < 0.15:
                        if seg["_was_fast"]:
                            if seg["_stop_enter_ts"] is None:
                                seg["_stop_enter_ts"] = t
                            elif not seg["_stop_counted"] and (t - seg["_stop_enter_ts"]) >= 0.25:
                                seg["stop_count"] += 1
                                seg["_stop_counted"] = True
                                seg["_was_fast"] = False
                    else:
                        seg["_stop_enter_ts"] = None

    def record_event(self, event: str, kind: str = "esp", now_t: float = None):
        t = float(now_t) if now_t is not None else time.monotonic()
        ev = str(event or "").strip()
        if not ev:
            return
        with self.lock:
            self.events.append({"t": round(t, 3), "kind": str(kind), "event": ev})
            seg = self.active
            if seg is not None:
                tok = ev.split()[0]
                if tok in seg["events"]:
                    seg["events"][tok] += 1

    def _compute_metrics(self, seg: dict, now_t: float = None) -> dict:
        t = float(now_t) if now_t is not None else time.monotonic()
        samples = seg["samples"]
        duration_s = max(0.0, t - seg["start_ts"])
        if len(samples) >= 2:
            duration_s = max(duration_s, samples[-1]["t"] - samples[0]["t"])

        active_s = 0.0
        stopped_s = 0.0
        pivot_s = 0.0
        speeds = []
        wall_gaps = []
        steady_wall_gaps = []
        lds_steady_gaps = []
        agreed_steady_gaps = []
        agreed_ir_minus_lds = []
        vac_vals = []
        brush_vals = []
        lds_vals = []
        ax_list = []
        ax_times = []
        wz_list = []

        for idx, s in enumerate(samples):
            dt = float(s["dt"])
            vx = float(s["vx"])
            vth = float(s["vth"])
            active_s += dt
            speeds.append(abs(vx))
            if abs(vx) < 0.015 and abs(vth) < 0.08:
                stopped_s += dt
            elif abs(vx) < 0.02 and abs(vth) >= 0.12:
                pivot_s += dt

            wm = float(s["wall_mm"])
            zero = float(self.wall_sensor_zero_mm)
            ir_ok = max(0.0, zero - 10.0) <= wm <= (zero + 120.0)
            if ir_ok:
                gap_val = max(0.0, wm - zero)
                wall_gaps.append(gap_val)
                if int(s.get("mode", 0)) == 1 and vx >= 0.035:
                    steady_wall_gaps.append(gap_val)
            else:
                gap_val = None
            lm = float(s.get("lds_wall_mm", -1.0))
            if int(s.get("mode", 0)) == 1 and vx >= 0.035 and 0.0 <= lm <= 120.0:
                lds_steady_gaps.append(lm)
                if gap_val is not None and abs(gap_val - lm) <= 15.0:
                    agreed_steady_gaps.append(lm)
                    agreed_ir_minus_lds.append(gap_val - lm)
            if s["vac_rpm"] > 0:
                vac_vals.append(int(s["vac_rpm"]))
            if s["brush_rpm"] > 0:
                brush_vals.append(int(s["brush_rpm"]))
            if s["lds_hz"] > 0:
                lds_vals.append(float(s["lds_hz"]))

            if idx > 0:
                prev = samples[idx - 1]
                dt_pair = s["t"] - prev["t"]
                if 0.02 <= dt_pair <= 0.6:
                    ax_list.append((vx - float(prev["vx"])) / dt_pair)
                    ax_times.append(s["t"])
                    wz_list.append((vth - float(prev["vth"])) / dt_pair)

        jerk_list = []
        for k in range(1, len(ax_list)):
            dt_j = ax_times[k] - ax_times[k - 1]
            if 0.02 <= dt_j <= 0.6:
                jerk_list.append((ax_list[k] - ax_list[k - 1]) / dt_j)

        speeds_sorted = sorted(speeds)
        mean_v = (
            sum(abs(float(s["vx"])) * float(s["dt"]) for s in samples) / active_s
            if active_s > 0.0
            else 0.0
        )
        accel_rms = math.sqrt(sum(a * a for a in ax_list) / len(ax_list)) if ax_list else 0.0
        jerk_rms = math.sqrt(sum(j * j for j in jerk_list) / len(jerk_list)) if jerk_list else 0.0
        yaw_accel_rms = math.sqrt(sum(w * w for w in wz_list) / len(wz_list)) if wz_list else 0.0

        stopped_pct = (100.0 * stopped_s / active_s) if active_s > 0.0 else 0.0
        pivot_pct = (100.0 * pivot_s / active_s) if active_s > 0.0 else 0.0
        dist_m = float(seg["distance_m"])
        stops = int(seg["stop_count"])
        stops_per_min = (stops * 60.0 / active_s) if active_s > 0.0 else 0.0
        stops_per_m = (stops / dist_m) if dist_m > 0.1 else 0.0

        if active_s < 1.0:
            grade = "NO_DATA"
        elif stops_per_min <= 2.0 and stopped_pct <= 15.0 and accel_rms <= 0.18:
            grade = "SMOOTH"
        elif stops_per_min <= 6.0 and stopped_pct <= 35.0 and accel_rms <= 0.32:
            grade = "MODERATE"
        else:
            grade = "JERKY"

        wg_sorted = sorted(wall_gaps)
        sf_sorted = sorted(steady_wall_gaps)
        lsf_sorted = sorted(lds_steady_gaps)
        ag_sorted = sorted(agreed_steady_gaps)
        wall_gap_info = {
            "samples": len(wg_sorted),
            "mean_mm": round(sum(wg_sorted) / len(wg_sorted), 1) if wg_sorted else None,
            "median_mm": round(_quantile(wg_sorted, 0.5), 1) if wg_sorted else None,
            "p90_mm": round(_quantile(wg_sorted, 0.9), 1) if wg_sorted else None,
            "within_15mm_pct": round(100.0 * sum(1 for g in wg_sorted if g <= 15.0) / len(wg_sorted), 1)
            if wg_sorted
            else None,
            "steady_fwd": {
                "samples": len(sf_sorted),
                "mean_mm": round(sum(sf_sorted) / len(sf_sorted), 1) if sf_sorted else None,
                "median_mm": round(_quantile(sf_sorted, 0.5), 1) if sf_sorted else None,
                "p90_mm": round(_quantile(sf_sorted, 0.9), 1) if sf_sorted else None,
                "within_15mm_pct": round(100.0 * sum(1 for g in sf_sorted if g <= 15.0) / len(sf_sorted), 1)
                if sf_sorted
                else None,
            },
            "lds_steady_fwd": {
                "samples": len(lsf_sorted),
                "mean_mm": round(sum(lsf_sorted) / len(lsf_sorted), 1) if lsf_sorted else None,
                "median_mm": round(_quantile(lsf_sorted, 0.5), 1) if lsf_sorted else None,
                "p90_mm": round(_quantile(lsf_sorted, 0.9), 1) if lsf_sorted else None,
                "within_15mm_pct": round(100.0 * sum(1 for g in lsf_sorted if g <= 15.0) / len(lsf_sorted), 1)
                if lsf_sorted
                else None,
            },
            "agreed_steady_fwd": {
                "samples": len(ag_sorted),
                "mean_mm": round(sum(ag_sorted) / len(ag_sorted), 1) if ag_sorted else None,
                "median_mm": round(_quantile(ag_sorted, 0.5), 1) if ag_sorted else None,
                "p90_mm": round(_quantile(ag_sorted, 0.9), 1) if ag_sorted else None,
                "within_15mm_pct": round(100.0 * sum(1 for g in ag_sorted if g <= 15.0) / len(ag_sorted), 1)
                if ag_sorted
                else None,
                "mean_ir_minus_lds_mm": round(sum(agreed_ir_minus_lds) / len(agreed_ir_minus_lds), 1)
                if agreed_ir_minus_lds
                else None,
            },
        }

        vac_vals.sort()
        brush_vals.sort()
        lds_vals.sort()

        return {
            "kind": seg["kind"],
            "label": seg["label"],
            "duration_s": round(duration_s, 1),
            "distance_m": round(dist_m, 2),
            "active_s": round(active_s, 1),
            "stopped_s": round(stopped_s, 1),
            "stopped_pct": round(stopped_pct, 1),
            "pivot_s": round(pivot_s, 1),
            "pivot_pct": round(pivot_pct, 1),
            "stop_count": stops,
            "stops_per_min": round(stops_per_min, 2),
            "stops_per_m": round(stops_per_m, 2),
            "mean_v_mps": round(mean_v, 3),
            "median_v_mps": round(_quantile(speeds_sorted, 0.5), 3),
            "p10_v_mps": round(_quantile(speeds_sorted, 0.1), 3),
            "p90_v_mps": round(_quantile(speeds_sorted, 0.9), 3),
            "accel_rms_mps2": round(accel_rms, 3),
            "jerk_rms_mps3": round(jerk_rms, 3),
            "yaw_accel_rms_rads2": round(yaw_accel_rms, 3),
            "wall_gap_mm": wall_gap_info,
            "vac_rpm_median": int(round(_quantile(vac_vals, 0.5))) if vac_vals else 0,
            "brush_rpm_median": int(round(_quantile(brush_vals, 0.5))) if brush_vals else 0,
            "lds_hz_median": round(_quantile(lds_vals, 0.5), 2) if lds_vals else 0.0,
            "events": dict(seg["events"]),
            "smoothness_grade": grade,
        }

    def finish_segment(self, now_t: float = None):
        with self.lock:
            seg = self.active
            self.active = None
            if seg is None:
                return None
            return self._compute_metrics(seg, now_t=now_t)

    def get_active_live(self, now_t: float = None):
        with self.lock:
            if self.active is None:
                return None
            return self._compute_metrics(self.active, now_t=now_t)

    def get_snapshot(self, status_dict: dict, ranges: list) -> dict:
        with self.lock:
            live_seg = self._compute_metrics(self.active) if self.active is not None else None
            recent_events = list(self.events)[-60:]
            recent_telemetry = list(self.telemetry)[-180:]
        return {
            "captured_at": _utc_iso(),
            "status": dict(status_dict or {}),
            "clearances": summarize_scan(ranges),
            "active_segment_live": live_seg,
            "recent_events": recent_events,
            "recent_telemetry": recent_telemetry,
        }


class DiagnosticsStore:
    """Persists latched fault snapshots and historical run flight logs."""

    def __init__(self, base_dir: str = "/data/diagnostics"):
        self.base_dir = base_dir
        self.runs_dir = os.path.join(base_dir, "runs")
        self.fault_path = os.path.join(base_dir, "last_fault.json")
        self.lock = threading.Lock()
        os.makedirs(self.runs_dir, exist_ok=True)

    @staticmethod
    def _write_json_atomic(path: str, payload: dict):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, path)

    @staticmethod
    def compact_error_summary(fault_rec: dict) -> dict:
        if not fault_rec:
            return None
        snap = fault_rec.get("snapshot") or {}
        st = snap.get("status") or {}
        clr = (snap.get("clearances") or {}).get("quads") or {}
        ev = [f"{e.get('event')}" for e in (snap.get("recent_events") or [])[-8:]]
        ms = fault_rec.get("mission") or {}
        return {
            "code": fault_rec.get("code", "ERROR"),
            "message": fault_rec.get("message", "Robot entered error state"),
            "time": fault_rec.get("time", ""),
            "version": fault_rec.get("version", ""),
            "zone": (ms.get("active_zones") or [""])[0] if ms.get("wp_index") == 0 else ms.get("message", ""),
            "step": f"{ms.get('wp_index', 0)}/{ms.get('wp_total', 0)}",
            "pose": st.get("amcl") or [0.0, 0.0, 0.0],
            "clearances": clr,
            "last_events": ev,
        }

    def load_last_fault_full(self):
        with self.lock:
            if not os.path.exists(self.fault_path):
                return None
            try:
                with open(self.fault_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return None

    def load_active_error(self):
        rec = self.load_last_fault_full()
        if not rec or rec.get("acknowledged", False):
            return None
        return self.compact_error_summary(rec)

    def latch_fault(
        self,
        fault_code: str,
        message: str,
        version: str,
        mission_info: dict,
        snapshot: dict,
        room_metrics: list = None,
    ) -> dict:
        rec = {
            "code": str(fault_code or "FAULT"),
            "message": str(message or "Unknown fault"),
            "time": _utc_iso(),
            "version": str(version or ""),
            "acknowledged": False,
            "mission": dict(mission_info or {}),
            "snapshot": dict(snapshot or {}),
            "room_metrics": list(room_metrics or []),
        }
        with self.lock:
            self._write_json_atomic(self.fault_path, rec)
        return rec

    def clear_error(self) -> bool:
        with self.lock:
            if not os.path.exists(self.fault_path):
                return False
            try:
                with open(self.fault_path, "r", encoding="utf-8") as f:
                    rec = json.load(f)
                rec["acknowledged"] = True
                rec["cleared_at"] = _utc_iso()
                self._write_json_atomic(self.fault_path, rec)
                return True
            except Exception:
                return False

    def save_run(self, run_rec: dict) -> str:
        raw_id = str(run_rec.get("run_id") or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"))
        run_id = re.sub(r"[^A-Za-z0-9_-]", "_", raw_id)
        rec = dict(run_rec)
        rec["run_id"] = run_id
        path = os.path.join(self.runs_dir, f"{run_id}.json")
        with self.lock:
            self._write_json_atomic(path, rec)
            files = sorted(
                (f for f in os.listdir(self.runs_dir) if f.endswith(".json")),
                key=lambda fn: os.path.getmtime(os.path.join(self.runs_dir, fn)),
            )
            while len(files) > 20:
                oldest = files.pop(0)
                try:
                    os.remove(os.path.join(self.runs_dir, oldest))
                except OSError:
                    pass
        return run_id

    def list_runs(self, limit: int = 15) -> list:
        with self.lock:
            if not os.path.isdir(self.runs_dir):
                return []
            files = sorted(
                (f for f in os.listdir(self.runs_dir) if f.endswith(".json")),
                key=lambda fn: os.path.getmtime(os.path.join(self.runs_dir, fn)),
                reverse=True,
            )[: max(1, int(limit))]
            out = []
            for fn in files:
                try:
                    with open(os.path.join(self.runs_dir, fn), "r", encoding="utf-8") as f:
                        d = json.load(f)
                    out.append({
                        "run_id": d.get("run_id", fn[:-5]),
                        "started_at": d.get("started_at"),
                        "ended_at": d.get("ended_at"),
                        "version": d.get("version"),
                        "outcome": d.get("outcome"),
                        "fault_code": d.get("fault_code"),
                        "message": d.get("message"),
                        "zones": d.get("zones"),
                        "wp_done": d.get("wp_done"),
                        "wp_total": d.get("wp_total"),
                        "battery_start_pct": d.get("battery_start_pct"),
                        "battery_end_pct": d.get("battery_end_pct"),
                        "overall_motion": d.get("overall_motion"),
                    })
                except Exception:
                    continue
            return out

    def load_run(self, run_id: str):
        if not run_id or not re.fullmatch(r"[A-Za-z0-9_-]+", str(run_id)):
            return None
        path = os.path.join(self.runs_dir, f"{run_id}.json")
        with self.lock:
            if not os.path.exists(path):
                return None
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return None
