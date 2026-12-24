# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure helpers for Nav2Manager HTTP, startup, and dock reconnect logic."""

from datetime import datetime, timezone
import json
import os
import signal
import subprocess


def empty_diag_snapshot(latest_status: dict) -> dict:
    return {
        "captured_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": dict(latest_status),
        "clearances": {"quads": {"fwd": None, "left": None, "rear": None, "right": None}, "sectors_30deg": {}},
        "active_segment_live": None, "recent_events": [], "recent_telemetry": [],
    }


def close_quiet(conn) -> None:
    try:
        conn.close()
    except Exception:
        pass


def wait_proc_sig(proc, pgid: int, sig, wait_s: float) -> bool:
    os.killpg(pgid, sig)
    try:
        proc.wait(timeout=wait_s)
        return True
    except subprocess.TimeoutExpired:
        return False


def _kill_proc_group_sigs(proc, pgid: int) -> None:
    sigs = ((signal.SIGINT, 8.0), (signal.SIGTERM, 3.0), (signal.SIGKILL, 2.0))
    idx, done = 0, False
    while (not done) and idx < len(sigs):
        done = wait_proc_sig(proc, pgid, *sigs[idx])
        idx += 1


def terminate_proc_group(proc) -> None:
    try:
        _kill_proc_group_sigs(proc, os.getpgid(proc.pid))
    except (ProcessLookupError, OSError):
        pass


def count_enabled_keepouts(zones_mgr) -> int:
    return sum(1 for z in zones_mgr.get_all()["keepout_zones"] if z.get("enabled", True))


def dock_msg_indicates_disconnect(msg_low: str) -> bool:
    return any(k in msg_low for k in ("tcp", "connection", "disconnected", "engage robot first"))


def build_nav_goal_payload(x: float, y: float, yaw: float, has_yaw: bool, mid_goal: bool, goal_id, line_start, via_points) -> dict:
    payload = {"x": float(x), "y": float(y), "yaw": float(yaw), "has_yaw": bool(has_yaw), "mid_goal": bool(mid_goal)}
    if goal_id:
        payload["id"] = goal_id
    if line_start is not None:
        payload["line_start"] = [float(line_start[0]), float(line_start[1])]
    if via_points:
        payload["via_points"] = [[float(p[0]), float(p[1])] for p in via_points]
    return payload


def cached_state_fresh(mgr, force: bool, now: float) -> bool:
    return (not force) and mgr._state_cache_val is not None and (now - mgr._state_cache_ts) < 0.4


def store_keepout_sync(mgr, ks):
    if ks:
        mgr.keepout_sync_ok = bool(ks.get("ok"))
        mgr.keepout_sync_msg = ks.get("message") or mgr.keepout_sync_msg


def standby_state_snapshot(mgr) -> dict:
    with mgr._state_lock:
        st = dict(mgr.latest_status)
        st["amcl"] = list(mgr.last_amcl)
        return {"status": st, "scan": [], "nav_state": "standby", "keepout_sync": {"ok": mgr.keepout_sync_ok, "message": mgr.keepout_sync_msg}}


def current_state_snapshot(mgr) -> dict:
    with mgr._state_lock:
        return {"status": mgr.latest_status, "scan": mgr.latest_scan, "nav_state": mgr.nav_state, "keepout_sync": {"ok": mgr.keepout_sync_ok, "message": mgr.keepout_sync_msg}}


def apply_idle_mode(mgr, enabled_cnt: int) -> None:
    mode = "error" if mgr.error_state else "standby"
    with mgr._state_lock:
        mgr._state_cache_val, mgr._state_cache_ts = None, 0.0
        amcl_saved = list(mgr.last_amcl)
        mgr.latest_status = dict(mgr._default_status_fn())
        mgr.latest_status["amcl"] = amcl_saved
        mgr.latest_scan = []
        mgr.stack_mode = mgr.nav_state = mode
        mgr.keepout_sync_ok = True
        mgr.keepout_sync_msg = f"Standby ({enabled_cnt} active)"


def checkpoint_before_fault(mgr, fault_code: str) -> None:
    try:
        mgr.checkpoint_mapping(tag=f"fault_{fault_code}")
    except Exception as exc:
        mgr.logger.warning(f"[SLAM_CHECKPOINT] Pre-fault checkpoint failed: {exc}")


def clean_outputs_exist(map_pgm: str, disp_pgm: str) -> bool:
    return os.path.exists(map_pgm) and os.path.exists(disp_pgm)


def encode_json_req(body):
    if body is None:
        return None, {"Connection": "keep-alive"}
    return json.dumps(body).encode("utf-8"), {"Content-Type": "application/json", "Connection": "keep-alive"}


def nav2_startup_error_msg(timeout_s: float, reason: str) -> str:
    if reason == "timeout":
        return f"Nav2 stack timed out becoming active ({timeout_s:.0f}s)"
    return "Nav2 stack exited during startup"


def is_dock_retry_stop(dr: dict, cancelled: bool, attempt: int, max_retries: int, is_disc_fn) -> bool:
    if dr.get("success") or cancelled or attempt >= max_retries:
        return True
    return not is_disc_fn(dr)


def do_http_once(conn, method: str, path: str, data, headers: dict) -> dict:
    conn.request(method, path, body=data, headers=headers)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8")
    if resp.status >= 400:
        raise RuntimeError(f"HTTP {resp.status}: {raw[:160]}")
    return json.loads(raw)


def stop_if_mapping(mgr) -> None:
    running = mgr.is_running()
    with mgr._state_lock:
        was_mapping = running and mgr.stack_mode == "mapping"
    if was_mapping:
        mgr.stop_stack()


def mark_nav_idle(mgr, now_ts: float) -> None:
    with mgr._state_lock:
        mgr.last_activity_ts = now_ts
        if mgr.nav_state == "standby":
            mgr.nav_state = "idle"
