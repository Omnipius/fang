# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure helpers for Nav2Manager HTTP, startup, and dock reconnect logic."""

from datetime import datetime, timezone
import json, math, os, signal, subprocess, threading, time


_POSE_WRITE_LOCK = threading.Lock()


def build_launch_env() -> dict:
    """Build subprocess env merging os.environ with active robot profile overrides."""
    from robot_profiles import active_robot_env
    env = {**os.environ, **active_robot_env()}
    app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pp = env.get("PYTHONPATH", "")
    parts = [p for p in pp.split(os.pathsep) if p]
    if app_dir not in parts:
        env["PYTHONPATH"] = os.pathsep.join([app_dir, *parts])
    return env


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


def _resolve_proc_pgid(proc):
    try:
        return os.getpgid(proc.pid)
    except (ProcessLookupError, OSError):
        return getattr(proc, "pid", None)


def _pgid_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except (ProcessLookupError, PermissionError, OSError):
        return False


def _send_pgid_sig(pgid: int, sig, wait_s: float) -> bool:
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, OSError):
        return True
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline and _pgid_alive(pgid):
        time.sleep(0.05)
    return not _pgid_alive(pgid)


def _reap_orphan_pgid(pgid: int) -> None:
    if not _pgid_alive(pgid):
        return
    if not _send_pgid_sig(pgid, signal.SIGTERM, 2.0):
        _send_pgid_sig(pgid, signal.SIGKILL, 1.0)


def terminate_proc_group(proc) -> None:
    pgid = _resolve_proc_pgid(proc)
    if pgid is None:
        return
    try:
        if proc.poll() is not None:
            _reap_orphan_pgid(pgid)
        else:
            _kill_proc_group_sigs(proc, pgid)
    except (ProcessLookupError, OSError):
        pass


def apply_idle_if_stopped(mgr, enabled_cnt: int) -> bool:
    with mgr._proc_lock:
        if mgr.proc is not None:
            return False
        apply_idle_mode(mgr, enabled_cnt)
        return True


def _pop_dead_proc(mgr):
    if mgr.proc is None or mgr.proc.poll() is None:
        return None
    dead, mgr.proc = mgr.proc, None
    return dead


def _reap_stale_proc_locked(mgr) -> None:
    dead = _pop_dead_proc(mgr)
    if dead is None:
        return
    if hasattr(mgr, "_reset_http_conn"):
        mgr._reset_http_conn()
    if hasattr(mgr, "_terminate_proc_group"):
        mgr._terminate_proc_group(dead)


def reap_stale_proc_for_launch(mgr) -> None:
    with mgr._proc_lock:
        _reap_stale_proc_locked(mgr)


def _reap_dead_proc_locked(mgr, dead_proc) -> None:
    if hasattr(mgr, "_reset_http_conn"):
        mgr._reset_http_conn()
    if hasattr(mgr, "_terminate_proc_group"):
        mgr._terminate_proc_group(dead_proc)
    zm = getattr(mgr, "zones_mgr", None)
    n_ko = count_enabled_keepouts(zm) if zm is not None else 0
    apply_idle_if_stopped(mgr, n_ko)


def reap_dead_proc(mgr, dead_proc) -> None:
    from web.mapping_mixin import stop_proc_with_switch_lock
    stop_proc_with_switch_lock(mgr, lambda: _reap_dead_proc_locked(mgr, dead_proc))


def _is_enabled_keepout(z) -> bool:
    from zones_meta_helpers import zone_is_enabled
    return zone_is_enabled(z)


def count_enabled_keepouts(zones_mgr) -> int:
    raw = (zones_mgr.get_all() or {}).get("keepout_zones")
    return sum(1 for z in raw if _is_enabled_keepout(z)) if isinstance(raw, list) else 0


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
    if not ks:
        return
    if getattr(mgr, "_keepout_sync_local_err", False) and bool(ks.get("ok")):
        return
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


def is_valid_pose(p) -> bool:
    if not isinstance(p, (list, tuple)) or len(p) < 3:
        return False
    try:
        return all(math.isfinite(float(p[i])) for i in range(3))
    except (TypeError, ValueError):
        return False


def is_origin_pose(p) -> bool:
    return abs(float(p[0])) < 1e-4 and abs(float(p[1])) < 1e-4 and abs(float(p[2])) < 1e-4


def _to_pose_triple(pose):
    return [float(pose[0]), float(pose[1]), float(pose[2])] if is_valid_pose(pose) else None


def _load_json_dict_quiet(path: str):
    try:
        with open(path, "r", encoding="utf-8") as fp:
            return json.load(fp)
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def _read_pose_json_file(path: str):
    if not (path and os.path.isfile(path)):
        return None
    data = _load_json_dict_quiet(path)
    return _to_pose_triple(data.get("pose")) if isinstance(data, dict) else None


def load_persisted_pose(path: str, error_state=None) -> tuple:
    saved = _read_pose_json_file(path)
    if saved is not None:
        return saved, True
    err_pose = _to_pose_triple(error_state.get("pose")) if isinstance(error_state, dict) else None
    return (err_pose, True) if err_pose is not None else ([0.0, 0.0, 0.0], False)


def save_persisted_pose(path: str, pose: list) -> None:
    if not (path and is_valid_pose(pose)):
        return
    from web.atomic_io import atomic_write_text
    with _POSE_WRITE_LOCK:
        payload = {"pose": [round(float(pose[0]), 4), round(float(pose[1]), 4), round(float(pose[2]), 4)]}
        atomic_write_text(path, json.dumps(payload) + "\n")


def _pose_moved_enough(cur, prev) -> bool:
    return math.hypot(cur[0] - prev[0], cur[1] - prev[1]) >= 0.05 or abs(cur[2] - prev[2]) >= 0.08


def _pose_save_due(mgr, now: float, force: bool) -> bool:
    if force:
        return True
    if (now - float(getattr(mgr, "_last_pose_save_ts", 0.0) or 0.0)) < 2.0:
        return False
    prev = getattr(mgr, "_last_saved_pose", None)
    return (not is_valid_pose(prev)) or _pose_moved_enough(mgr.last_amcl, prev)


def _pose_floor_matches(ap: dict, expected_floor_id) -> bool:
    cur = ap.get("floor_id")
    return not (expected_floor_id and cur and cur != expected_floor_id)


def _write_pose_snapshot(mgr, ap: dict, now: float) -> None:
    try:
        save_persisted_pose(ap["last_pose_json"], mgr.last_amcl)
        mgr._last_pose_save_ts = now
        mgr._last_saved_pose = list(mgr.last_amcl)
    except OSError:
        pass


def maybe_persist_pose(mgr, force: bool = False, expected_floor_id: str = None) -> None:
    if not (getattr(mgr, "has_known_pose", False) and is_valid_pose(getattr(mgr, "last_amcl", None))):
        return
    now = time.monotonic()
    if not _pose_save_due(mgr, now, force):
        return
    from web.paths import active_paths
    ap = active_paths()
    if _pose_floor_matches(ap, expected_floor_id):
        _write_pose_snapshot(mgr, ap, now)


def _should_skip_origin_overwrite(mgr, st: dict, amcl) -> bool:
    return bool(getattr(mgr, "has_known_pose", False)) and is_origin_pose(amcl) and not st.get("engaged")


def _can_accept_amcl(mgr, st: dict, amcl) -> bool:
    return is_valid_pose(amcl) and not _should_skip_origin_overwrite(mgr, st, amcl)


def _restore_cached_amcl_if_known(mgr, st: dict) -> None:
    if getattr(mgr, "has_known_pose", False) and is_valid_pose(getattr(mgr, "last_amcl", None)):
        st["amcl"] = list(mgr.last_amcl)


def _apply_accepted_amcl(mgr, st: dict, amcl) -> None:
    mgr.last_amcl = _to_pose_triple(amcl)
    if not is_origin_pose(amcl):
        mgr.has_known_pose = True
    elif int(st.get("pose_fix_seq") or 0) > 0:
        mgr.has_known_pose = True
    maybe_persist_pose(mgr, force=False)


def preserve_or_update_amcl(mgr, st: dict, now: float) -> None:
    amcl = st.get("amcl")
    if _can_accept_amcl(mgr, st, amcl):
        _apply_accepted_amcl(mgr, st, amcl)
    else:
        _restore_cached_amcl_if_known(mgr, st)
    if st.get("engaged"):
        mgr.last_activity_ts = now


def _extract_fault_pose(snap, error_state):
    err_pose = _to_pose_triple(error_state.get("pose")) if isinstance(error_state, dict) else None
    if err_pose is not None:
        return err_pose
    snap_st = snap.get("status") if isinstance(snap, dict) else None
    return _to_pose_triple(snap_st.get("amcl")) if isinstance(snap_st, dict) else None


def capture_fault_pose(mgr, snap, error_state) -> None:
    pose = _extract_fault_pose(snap, error_state)
    if pose is not None and not is_origin_pose(pose):
        mgr.last_amcl = pose
        mgr.has_known_pose = True
    maybe_persist_pose(mgr, force=True)


def _apply_idle_keepout_status(mgr, enabled_cnt: int) -> None:
    if getattr(getattr(mgr, "zones_mgr", None), "_corrupt_on_disk", False) is True:
        mgr.keepout_sync_ok, mgr.keepout_sync_msg, mgr._keepout_sync_local_err = False, "Keepout sync skipped (corrupt zones.json)", True
    elif not getattr(mgr, "_keepout_sync_local_err", False):
        mgr.keepout_sync_ok, mgr.keepout_sync_msg = True, f"Standby ({enabled_cnt} active)"
def apply_idle_mode(mgr, enabled_cnt: int) -> None:
    mode = "error" if mgr.error_state else "standby"
    with mgr._state_lock:
        mgr._state_cache_val, mgr._state_cache_ts = None, 0.0
        amcl_saved = list(mgr.last_amcl)
        mgr.latest_status = dict(mgr._default_status_fn()); mgr.latest_status["amcl"] = amcl_saved
        mgr.latest_scan = []; mgr.stack_mode = mgr.nav_state = mode
        _apply_idle_keepout_status(mgr, enabled_cnt)
    maybe_persist_pose(mgr, force=True)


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


def _cal_active_err(mgr):
    if getattr(getattr(mgr, "calibrator", None), "active", False) is True:
        return {"success": False, "message": "Stop hardware calibration before starting Nav2", "_status": 409}
    return None


def _remap_nav_state(mgr, allow_remap: bool):
    if not mgr.is_running():
        return None
    sm = getattr(mgr, "stack_mode", "")
    if sm == "remap":
        return ("warm", None) if allow_remap else ("err", {"success": False, "message": "Stop active quiet remap before waking Nav2", "_status": 409})
    if sm == "mapping":
        return ("err", {"success": False, "message": "Stop active mapping run before waking Nav2", "_status": 409})
    return None


def _record_launched_proc(launched_out, proc) -> None:
    if launched_out is not None and proc is not None: launched_out.append(proc)
def _capture_warm_proc(mgr, launched_out) -> None:
    if launched_out is None: return
    plock = getattr(mgr, "_proc_lock", None)
    if plock is None: _record_launched_proc(launched_out, getattr(mgr, "proc", None)); return
    with plock: _record_launched_proc(launched_out, getattr(mgr, "proc", None))
def _warm_or_launch_nav(mgr, allow_remap: bool, launched_out=None) -> tuple:
    if mgr.is_running() and mgr._nav_stack_warm_and_synced(allow_remap=allow_remap):
        _capture_warm_proc(mgr, launched_out)
        return "warm", None
    from web.routes_map_helpers import compile_keepout_before_launch
    ko_err = compile_keepout_before_launch(mgr)
    if ko_err is not None: return "err", ko_err
    _record_launched_proc(launched_out, mgr._launch_nav_stack_locked())
    return "launched", None


def _acquire_map_lock_for_nav(lock_held: bool) -> bool:
    if lock_held: return True
    from web.routes_map import _MAPPING_OP_LOCK
    return _MAPPING_OP_LOCK.acquire(timeout=2.0)
def _release_map_lock_for_nav(lock_held: bool) -> None:
    if lock_held: return
    from web.routes_map import _MAPPING_OP_LOCK
    _MAPPING_OP_LOCK.release()
def prepare_nav_start_locked(mgr, allow_remap: bool = False, _lock_held: bool = False, launched_out=None) -> tuple:
    """Serialize Nav2 wake/launch against calibration and mapping/floor ops."""
    if not _acquire_map_lock_for_nav(_lock_held):
        return "err", {"success": False, "message": "Another mapping or floor operation is in progress", "_status": 409}
    try:
        err = _cal_active_err(mgr) or _remap_nav_state(mgr, allow_remap)
        if err is not None: return ("err", err) if isinstance(err, dict) else err
        return _warm_or_launch_nav(mgr, allow_remap, launched_out=launched_out)
    finally: _release_map_lock_for_nav(_lock_held)
def prepare_or_hot_nav(mgr, timeout_s: float, allow_remap: bool = False, _lock_held: bool = False, launched_out=None):
    state, err = prepare_nav_start_locked(mgr, allow_remap=allow_remap, _lock_held=_lock_held, launched_out=launched_out)
    if state != "warm": return (None, err) if state == "err" else (None, None)
    if mgr._hot_nav_ready(timeout_s, allow_remap=allow_remap): return {"success": True, "message": "Nav2 stack active"}, None
    state2, err2 = prepare_nav_start_locked(mgr, allow_remap=allow_remap, _lock_held=_lock_held, launched_out=launched_out)
    return (None, err2) if state2 == "err" else (None, None)


def _keepout_sync_result(ok: bool, code: int, count: int, msg: str, skipped: bool = False, standby: bool = False) -> dict:
    out = {"nav2_reload_ok": ok, "result": code, "enabled_keepouts": count, "message": msg}
    if skipped: out["skipped_corrupt"] = True
    if standby: out["standby"] = True
    return out


def _apply_keepout_result(mgr, ok: bool, msg: str, code: int, count: int, skipped: bool = False, standby: bool = False) -> dict:
    from web.routes_map_helpers import set_keepout_sync_state; set_keepout_sync_state(mgr, ok, msg, (not ok))
    return _keepout_sync_result(ok, code, count, msg, skipped=skipped, standby=standby)


def _reload_driver_keepout(mgr, ap: dict, cnt: int) -> dict:
    res = mgr.call_driver("POST", "/internal/reload_keepout", {"yaml_path": ap["keepout_yaml"]}, timeout=8.0)
    ok, code = bool(res.get("nav2_reload_ok")), int(res.get("result", -1))
    msg = f"KeepoutFilter synced ({cnt} active)" if ok else str(res.get("message") or f"load_map returned result={code}")
    mgr.logger.info(f"Keepout mask sync: ok={ok} result={code} ({msg})")
    return _apply_keepout_result(mgr, ok, msg, code, cnt)


def sync_keepout_mask_locked(mgr, active_paths_fn) -> dict:
    """Compile and reload keepout mask atomically under mgr.sync_lock without cross-floor races."""
    with mgr.sync_lock:
        ap = active_paths_fn()
        compiled = mgr.zones_mgr.compile_keepout_mask(mgr.meta, pgm_path=ap["keepout_pgm"], yaml_path=ap["keepout_yaml"])
        if compiled.get("skipped_corrupt"):
            return _apply_keepout_result(mgr, False, "Keepout sync skipped (corrupt zones.json)", -1, 0, skipped=True)
        cnt = compiled["enabled_keepouts"]
        if active_paths_fn()["floor_id"] != ap["floor_id"]:
            return _apply_keepout_result(mgr, False, "Keepout sync aborted (active floor changed)", -1, cnt)
        if not mgr.is_running():
            from web.routes_map_helpers import apply_standby_keepout_if_stopped
            sr = apply_standby_keepout_if_stopped(mgr, cnt)
            if sr is not None: return sr
        return _reload_driver_keepout(mgr, ap, cnt)
