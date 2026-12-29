# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Lifecycle helpers for MappingControllerMixin."""

import os
import socket
import threading
import time


def _handle_connect_err(conn_try: int, exc: Exception):
    if conn_try >= 3:
        raise exc
    time.sleep(0.8)


def _try_connect_once(host: str, port: int, conn_try: int):
    try:
        return socket.create_connection((host, port), timeout=3.5)
    except (ConnectionRefusedError, TimeoutError, OSError) as exc:
        _handle_connect_err(conn_try, exc)
        return None


def connect_bridge_tcp(host: str, port: int):
    s = None
    conn_try = 0
    while s is None:
        s = _try_connect_once(host, port, conn_try)
        conn_try += 1
    return s


def set_keepalive_opt(s, opt_name: str, opt_val: int):
    opt = getattr(socket, opt_name, None)
    if opt is not None:
        s.setsockopt(socket.IPPROTO_TCP, opt, opt_val)


def apply_tcp_keepalive(s):
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        for opt_name, opt_val in (("TCP_KEEPIDLE", 5), ("TCP_KEEPINTVL", 2), ("TCP_KEEPCNT", 3)):
            set_keepalive_opt(s, opt_name, opt_val)
    except OSError:
        pass


def start_rx_thread(ctrl, s):
    _join_rx_thread_quiet(ctrl)
    ctrl.sock = s
    ctrl.rx_thread = threading.Thread(target=ctrl._rx_loop, args=(s,), daemon=True)
    ctrl.rx_thread.start()


def safe_destroy_client(ctrl, cli):
    try:
        ctrl.destroy_client(cli)
    except Exception:
        pass


def checkpoint_yaml_text(res: float, ox: float, oy: float) -> str:
    return (
        f"image: map_checkpoint.raw.pgm\nmode: trinary\nresolution: {res}\n"
        f"origin: [{ox:.4f}, {oy:.4f}, 0.0]\nnegate: 0\n"
        f"occupied_thresh: 0.65\nfree_thresh: 0.196\n"
    )


def map_yaml_text(res: float, ox: float, oy: float) -> str:
    return (
        f"image: map.pgm\nmode: trinary\nresolution: {res}\n"
        f"origin: [{ox:.4f}, {oy:.4f}, 0.0]\nnegate: 0\n"
        f"occupied_thresh: 0.65\nfree_thresh: 0.196\n"
    )


def posegraph_ok(res_obj) -> bool:
    if res_obj is None:
        return False
    return (not hasattr(res_obj, "result")) or int(res_obj.result) == 0


def reset_mapping_caches(ctrl):
    ctrl._static_map_cache = ctrl._lidar_map_cache = ctrl._live_plan_map_cache = None
    ctrl._live_plan_map_ver = ctrl._nav2_live_map_ver = -1
    ctrl._nav2_live_map_syncing = False


_EPHEMERAL_LIVE_ENV_FILES = (
    "live_env_delta.npy",
    "map_live_plan.pgm",
    "map_live_plan.yaml",
)
_FRESH_ONLY_STALE_FILES = (
    "last_pose.json",
    "sensor_features.json",
)


def _remove_file_quiet(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _remove_stale_in_dir(directory: str, names: tuple) -> None:
    for name in names:
        _remove_file_quiet(os.path.join(directory, name))


def _remove_files_in_dirs(maps_dir: str, targets: list, names: tuple) -> None:
    dirs = {d for d in (maps_dir, *(targets or [])) if d}
    for d in dirs:
        _remove_stale_in_dir(d, names)


def clear_stale_fresh_map_artifacts(maps_dir: str, targets: list) -> None:
    _remove_files_in_dirs(maps_dir, targets, _EPHEMERAL_LIVE_ENV_FILES + _FRESH_ONLY_STALE_FILES)


def maybe_clear_fresh_map_artifacts(maps_dir: str, targets: list, is_fresh: bool) -> None:
    _remove_files_in_dirs(maps_dir, targets, _EPHEMERAL_LIVE_ENV_FILES)
    if is_fresh:
        _remove_files_in_dirs(maps_dir, targets, _FRESH_ONLY_STALE_FILES)


def capture_dock_calib_if_live(ctrl) -> None:
    if hasattr(ctrl, "scan_ev") and getattr(ctrl, "rx_thread", None) is not None:
        ctrl.scan_ev.clear()
        ctrl._capture_dock_calib_on_start()


def stop_active_background_tasks(drv) -> None:
    exp = getattr(drv, "_frontier_explorer", None)
    if exp is not None:
        exp.stop(stop_rx=False)
    cal = getattr(drv, "_auto_calibrator", None)
    if cal is not None and hasattr(cal, "stop"):
        cal.stop()


def _auto_cal_motion_conflict(ctrl) -> str:
    from driver.follow_path_helpers import _prev_goal_alive, maneuver_busy_name
    if (bm := maneuver_busy_name(ctrl)):
        return f"Robot busy ({bm})"
    return "Stop active navigation before calibrating" if _prev_goal_alive(ctrl) else ""


def auto_cal_start_conflict(ctrl) -> str:
    if getattr(getattr(ctrl, "backend", None), "uses_nav2_controller", False):
        return "Auto-calibration is not supported on ros2_cmd_vel backend"
    exp = getattr(ctrl, "_frontier_explorer", None)
    if exp is not None and getattr(exp, "active", False):
        return "Stop frontier exploration before calibrating"
    return _auto_cal_motion_conflict(ctrl)


def has_bumper_overhang(feats: list) -> bool:
    return any(f.get("kind") == "bumper_overhang" for f in feats)


def mirror_checkpoint_ha(ctrl, ha_ckpt: str, raw_img, yaml_text: str):
    try:
        ctrl._write_checkpoint_dir(ha_ckpt, raw_img, yaml_text)
    except Exception as exc:
        ctrl.get_logger().warning(f"HA checkpoint mirror skipped: {exc}")


def checkpoint_targets() -> tuple:
    from web.atomic_io import same_dir
    from web.paths import active_paths, ha_floor_mirror_dir, ha_mirror_root_available
    ckpt_dir, hd = os.path.join(active_paths()["maps_dir"], "checkpoint"), ha_floor_mirror_dir()
    ha_ckpt = os.path.join(hd, "checkpoint") if hd else ""
    ok_root, _base = ha_mirror_root_available()
    has_ha = bool(ha_ckpt) and ok_root and not same_dir(ha_ckpt, ckpt_dir)
    return ckpt_dir, ha_ckpt, [ckpt_dir] + ([ha_ckpt] if has_ha else [])


def save_mapping_targets() -> list:
    from web.atomic_io import same_dir
    from web.paths import active_paths, ha_floor_mirror_dir, ha_mirror_root_available
    maps_dir = active_paths()["maps_dir"]
    targets = [maps_dir]
    hd = ha_floor_mirror_dir()
    ok_root, _base = ha_mirror_root_available()
    if hd and ok_root and not same_dir(hd, maps_dir):
        targets.append(hd)
    return targets


def build_save_response(w: int, h: int, res: float, ox: float, oy: float, cardinal_deg: float, clean_stats, pg_saved: bool, sf_stats: dict, dock_cal: dict, aligned_dock) -> dict:
    out = {
        "success": True, "message": f"Saved map ({w}x{h} @ {res}m/px)",
        "meta": {"width": w, "height": h, "resolution": res, "origin": [ox, oy, 0.0]},
        "cardinal_align_deg": cardinal_deg, "map_clean": clean_stats,
        "posegraph_saved": pg_saved, "sensor_features": sf_stats, "dock_calibration": dock_cal,
    }
    if aligned_dock is not None:
        out["dock_pose"] = aligned_dock
    return out


def assert_hazard_clear(ctrl, context: str) -> None:
    from driver.dock_controller_helpers import dock_hazard_active
    if dock_hazard_active(ctrl):
        ctrl.auto_mode = ctrl.engaged = False
        raise RuntimeError(f"{context} blocked by safety hazard")


def poll_digital_wheel_drop(ctrl) -> bool:
    if not hasattr(ctrl, "_parse_kv"):
        return True
    from battery_cal import parse_wheel_drop_kv
    raw = ctrl._handshake_cmd("GetDigitalSensors", wait_s=2.0, expect="SNSR_LEFT_WHEEL_EXTENDED")
    ok, dropped = parse_wheel_drop_kv(ctrl._parse_kv(raw))
    if not ok:
        return False
    ctrl.wheel_drops = bool(dropped)
    return True


def assert_digital_sensors_safe(ctrl, context: str) -> None:
    if not poll_digital_wheel_drop(ctrl):
        ctrl.auto_mode = ctrl.engaged = False
        raise RuntimeError(f"{context} blocked: digital sensors unreadable")
    assert_hazard_clear(ctrl, context)


def run_engage_auto_handshake(drv) -> None:
    for cmd, ws in (("TestMode On", 3.0), ("SetLDSRotation On", 2.5)):
        drv._handshake_cmd(cmd, wait_s=ws)
    assert_digital_sensors_safe(drv, "Engage")
    drv._handshake_cmd("SetMotor LWheelEnable RWheelEnable", wait_s=2.5)
    drv._read_charger_kv()
    drv._reset_engage_state()
    time.sleep(drv._engage_settle_delay())
    drv._send_geom_config()
    ack = drv._handshake_cmd("#AUTO ON", wait_s=2.0, expect="#ACK AUTO_ON")
    if "AUTO_ON" not in ack:
        raise RuntimeError(f"Failed to enter #AUTO ON: {ack!r}")
    drv._engage_handshake_active = False
    assert_hazard_clear(drv, "Engage")


def start_manual_mapping_impl(ctrl) -> dict:
    assert_hazard_clear(ctrl, "Mapping")
    for cmd, ws in (("TestMode On", 3.0), ("SetLDSRotation On", 2.5)):
        ctrl._handshake_cmd(cmd, wait_s=ws)
    assert_digital_sensors_safe(ctrl, "Mapping")
    ctrl._handshake_cmd("SetMotor LWheelEnable RWheelEnable", wait_s=2.5)
    time.sleep(2.5)
    ctrl._send_geom_config()
    ack = ctrl._handshake_cmd("#AUTO ON", wait_s=2.0, expect="#ACK AUTO_ON")
    if "AUTO_ON" not in ack:
        raise RuntimeError(f"Failed to enter #AUTO ON: {ack!r}")
    assert_hazard_clear(ctrl, "Mapping")
    capture_dock_calib_if_live(ctrl)
    assert_hazard_clear(ctrl, "Mapping")
    ctrl.auto_mode = ctrl.engaged = True
    return {"success": True, "mode": "manual", "slam_active": ctrl.is_slam_active(), "message": "Manual mapping started (robot engaged)"}


def open_and_ping_mapping(ctrl, hot_reconnect: bool) -> None:
    if getattr(getattr(ctrl, "backend", None), "uses_nav2_controller", False):
        raise RuntimeError("Mapping not supported on ros2_cmd_vel backend")
    from driver.dock_controller_helpers import dock_hazard_active
    s = ctrl._open_bridge_socket(hot_reconnect)
    ctrl.rx_stop_ev.clear()
    invalidate_passive_reconnect(ctrl)
    stop_active_background_tasks(ctrl)
    ctrl.auto_mode = ctrl.passive_mapping = ctrl.engaged = False
    ctrl._frontier_explorer = None
    if not dock_hazard_active(ctrl):
        ctrl.last_error = ""
    start_rx_thread(ctrl, s)
    pong = ctrl._handshake_cmd("#PING", wait_s=2.0, expect="#PONG")
    if "#PONG" not in pong:
        raise RuntimeError(f"Unexpected PING response: {pong!r}")


def dispatch_mapping_mode(ctrl, mode: str, auto_save: bool, auto_calibrate: bool) -> dict:
    if mode == "frontier_explore":
        return ctrl._start_frontier_mapping(auto_save, auto_calibrate)
    return ctrl._start_manual_mapping() if mode == "manual" else ctrl._start_stock_mapping()


def send_passive_teardown(ctrl) -> None:
    if ctrl.ext_pwr == 0 and ctrl.vext_v < 5.0:
        ctrl._send_line("Clean Stop")
        time.sleep(0.3)
    ctrl._handshake_cmd("#PASSIVE OFF", wait_s=1.5, expect="#ACK PASSIVE_OFF")


def send_auto_teardown(ctrl) -> None:
    ctrl._send_line("#STOP")
    ctrl._handshake_cmd("#AUTO OFF", wait_s=1.5, expect="#ACK AUTO_OFF")
    ctrl._handshake_cmd("SetLDSRotation Off", wait_s=1.5)
    ctrl._handshake_cmd("TestMode Off", wait_s=1.5)


def _teardown_failed_engage_cmds(drv) -> None:
    if not getattr(drv, "sock", None):
        return
    try:
        send_auto_teardown(drv)
    except Exception:
        pass


def teardown_failed_engage(drv) -> None:
    _teardown_failed_engage_cmds(drv)
    drv._handle_disconnect()


def _teardown_failed_mapping_cmds(ctrl, force_passive: bool = False) -> None:
    if not getattr(ctrl, "sock", None):
        return
    try:
        send_passive_teardown(ctrl) if (force_passive or getattr(ctrl, "passive_mapping", False)) else send_auto_teardown(ctrl)
    except Exception:
        pass


def invalidate_passive_reconnect(drv) -> None:
    drv._passive_reconnect_gen = int(getattr(drv, "_passive_reconnect_gen", 0)) + 1
    drv._passive_reconnecting = False


def passive_reconnect_gen_stale(ctrl, gen) -> bool:
    return gen is not None and int(getattr(ctrl, "_passive_reconnect_gen", 0)) != gen


def passive_reconnect_blocked(ctrl, gen) -> bool:
    return passive_reconnect_gen_stale(ctrl, gen) or not ctrl._reconnect_safe_to_engage()


def _join_rx_thread_quiet(drv) -> None:
    import threading
    t = getattr(drv, "rx_thread", None)
    if t is not None and t is not threading.current_thread() and t.is_alive():
        t.join(timeout=1.0)


def _stop_rx_and_close_sock(drv) -> None:
    if (rx_ev := getattr(drv, "rx_stop_ev", None)) is not None:
        rx_ev.set()
    close_fn = getattr(drv, "_close_sock_quiet", None)
    if callable(close_fn):
        close_fn()
    _join_rx_thread_quiet(drv)


def teardown_stale_passive_for_engage(drv) -> None:
    was_passive = bool(getattr(drv, "passive_mapping", False))
    drv.passive_mapping = False
    if was_passive and getattr(drv, "sock", None):
        _teardown_failed_mapping_cmds(drv, force_passive=True)
    _stop_rx_and_close_sock(drv)


def reconnect_session_busy(ctrl) -> bool:
    return bool(getattr(ctrl, "engaged", False) or getattr(ctrl, "auto_mode", False) or getattr(ctrl, "_disengaging", False))


def _set_rx_stop_if_disconnect(ctrl, disconnect: bool) -> None:
    if disconnect:
        invalidate_passive_reconnect(ctrl)
    if disconnect and (rx_ev := getattr(ctrl, "rx_stop_ev", None)) is not None:
        rx_ev.set()


def teardown_failed_mapping(ctrl, disconnect: bool = True, force_passive: bool = False) -> None:
    was_passive = bool(force_passive or getattr(ctrl, "passive_mapping", False))
    ctrl.passive_mapping = False
    _teardown_failed_mapping_cmds(ctrl, force_passive=was_passive)
    _set_rx_stop_if_disconnect(ctrl, disconnect)
    fn = getattr(ctrl, "_handle_disconnect" if disconnect else "_close_sock_quiet", None)
    if callable(fn):
        fn()
    if not disconnect:
        _join_rx_thread_quiet(ctrl)


def send_disengage_teardown(drv) -> None:
    if not getattr(drv, "sock", None):
        return
    if getattr(drv, "passive_mapping", False):
        drv.passive_mapping = False
        send_passive_teardown(drv)
        return
    drv._send_line("#STOP")
    drv._handshake_cmd("#AUTO OFF", wait_s=1.5, expect="#ACK AUTO_OFF")
    drv.auto_mode = drv.vacuum_on = drv.brush_on = drv.side_brush_on = False
    drv._handshake_cmd("SetLDSRotation Off", wait_s=1.5)
    drv._handshake_cmd("TestMode Off", wait_s=1.5)


def send_mapping_teardown(ctrl) -> None:
    invalidate_passive_reconnect(ctrl)
    if not ctrl.sock:
        return
    if ctrl.passive_mapping:
        send_passive_teardown(ctrl)
    elif ctrl.auto_mode:
        send_auto_teardown(ctrl)


def dry_run_mapping_status(ctrl) -> dict:
    if getattr(getattr(ctrl, "backend", None), "uses_nav2_controller", False):
        return {"success": False, "slam_active": False, "message": "Mapping is not supported on ros2_cmd_vel backend"}
    slam_ok = bool(ctrl.is_slam_active())
    return {"success": slam_ok, "slam_active": slam_ok, "message": "Mapping stack active (dry run)" if slam_ok else "slam_toolbox not active yet"}
