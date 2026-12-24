#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Persistent fault/run flight recorder (re-exporting motion quality helpers)."""

import json
import os
import re
import threading
from datetime import datetime, timezone

from motion_metrics import (  # noqa: F401
    MotionQualityTracker,
    format_segment_log,
    summarize_run_motion,
    summarize_scan,
    utc_iso as _utc_iso,
)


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
    def _error_zone_label(ms: dict) -> str:
        zones = ms.get("active_zones") or [""]
        return zones[0] if ms.get("wp_index") == 0 else ms.get("message", "")

    @staticmethod
    def _recent_event_names(snap: dict, limit: int = 8) -> list:
        return [f"{e.get('event')}" for e in (snap.get("recent_events") or [])[-limit:]]

    @staticmethod
    def _error_clearances(snap: dict) -> dict:
        return (snap.get("clearances") or {}).get("quads") or {}

    @staticmethod
    def _error_pose(snap: dict) -> list:
        return (snap.get("status") or {}).get("amcl") or [0.0, 0.0, 0.0]

    @staticmethod
    def compact_error_summary(fault_rec: dict) -> dict:
        if not fault_rec:
            return None
        snap = fault_rec.get("snapshot") or {}
        ms = fault_rec.get("mission") or {}
        return {
            "code": fault_rec.get("code", "ERROR"),
            "message": fault_rec.get("message", "Robot entered error state"),
            "time": fault_rec.get("time", ""),
            "version": fault_rec.get("version", ""),
            "zone": DiagnosticsStore._error_zone_label(ms),
            "step": f"{ms.get('wp_index', 0)}/{ms.get('wp_total', 0)}",
            "pose": DiagnosticsStore._error_pose(snap),
            "clearances": DiagnosticsStore._error_clearances(snap),
            "last_events": DiagnosticsStore._recent_event_names(snap),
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
