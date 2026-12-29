# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat, zero-nesting helpers for web.mission_helpers (CC<=5, NEST_PEN=0)."""


def _rpm_low(rpm, min_rpm: int) -> bool:
    return int(rpm or 0) < min_rpm


def _has_rpm_telemetry(s: dict) -> bool:
    caps = s.get("bridge_caps")
    return not (isinstance(caps, dict) and caps.get("proto", 1) == 0)


def _cleaning_active_raw(s: dict) -> bool:
    if not _has_rpm_telemetry(s):
        return bool(s.get("vacuum_on") or s.get("brush_on"))
    return (not _rpm_low(s.get("vac_rpm"), 300)) or (not _rpm_low(s.get("brush_rpm"), 100))


def is_cleaning_active_status(s: dict, allow_eco: bool, vacuum: bool, brush: bool) -> bool:
    return _cleaning_active_raw(s) if (vacuum or brush) else bool(allow_eco)


def should_track_eco(allow_eco: bool, vacuum: bool, brush: bool) -> bool:
    return bool(allow_eco and (vacuum or brush))


def maybe_call_on_poll(on_poll, s: dict) -> None:
    if on_poll is not None:
        on_poll(s)


def maybe_cancel_nav(mgr) -> None:
    if hasattr(mgr, "cancel_nav"):
        mgr.cancel_nav()


def safe_call_driver(mgr, path: str, body=None, timeout: float = 6.0) -> None:
    try:
        mgr.call_driver("POST", path, body, timeout=timeout)
    except Exception:
        pass


def send_stop_paths(mgr, paths: tuple) -> None:
    try:
        running = bool(mgr.is_running())
    except Exception:
        return
    if not running:
        return
    for path, body in paths:
        safe_call_driver(mgr, path, body, timeout=6.0)


def safe_remove_path(os_mod, p: str) -> None:
    if not os_mod.path.exists(p):
        return
    try:
        os_mod.remove(p)
    except Exception:
        pass


def maybe_publish_mqtt(mgr) -> None:
    if mgr.mqtt_bridge:
        mgr.mqtt_bridge.publish_state()


def recharge_chg_txt(charger_ma, chg_s: str) -> str:
    return f"{charger_ma:.0f}mA" if charger_ma is not None else (chg_s or "unknown")


def step_wait_nav_deadline(now_loop: float, deadline: float, hard_deadline: float, goal_xy, last_ts: float, extend_fn):
    if now_loop < deadline:
        return deadline
    return extend_fn(now_loop, deadline, hard_deadline, goal_xy, last_ts)


def wait_nav_pause(wait_fn, time_mod) -> None:
    if wait_fn is not None:
        wait_fn(0.25)
    else:
        time_mod.sleep(0.25)


def engage_step_outcome(runner, attempt: int, max_tries: int, keep_stack_on_fail: bool, blocked_fn, retry_wait_s: float = 2.0):
    if blocked_fn(runner):
        return False
    if runner._try_engage_once(attempt, max_tries, keep_stack_on_fail):
        return True
    return False if runner.cancel_ev.wait(timeout=retry_wait_s) else None


def engage_deadline_ts(now_s: float, max_wait_s: float) -> float:
    return (now_s + max_wait_s) if max_wait_s > 0.0 else 0.0


def engage_loop_active(attempt: int, max_tries: int, res, deadline: float, now_s: float) -> bool:
    if res is not None or attempt > max_tries:
        return False
    return deadline <= 0.0 or now_s < deadline


def _motors_low_by_flag(cur: dict, vacuum: bool, brush: bool, wanted_fn) -> bool:
    return (vacuum and not cur.get("vacuum_on")) or (wanted_fn(brush) and not cur.get("brush_on"))


def _motors_low_by_rpm(cur: dict, vacuum: bool, brush: bool, wanted_fn) -> bool:
    return (vacuum and _rpm_low(cur.get("vac_rpm"), 300)) or (wanted_fn(brush) and _rpm_low(cur.get("brush_rpm"), 100))


def motors_low_flag(cur: dict, vacuum: bool, brush: bool, wanted_fn) -> bool:
    fn = _motors_low_by_rpm if _has_rpm_telemetry(cur) else _motors_low_by_flag
    return fn(cur, vacuum, brush, wanted_fn)


def maybe_note_brush_on(bg, is_rearm: bool) -> None:
    if bg is not None and not is_rearm:
        bg.note_brush_on()


def maybe_sync_brush_zone(bg, brush: bool, pose_fn, cur: dict, runner) -> None:
    if bg is not None and brush:
        bg.sync_zone(runner, pose_fn(cur), brush, status=cur)


def close_eco_off_timer(runner, now: float) -> None:
    if runner._eco_off_since is not None:
        runner._eco_off_s += max(0.0, now - runner._eco_off_since)
        runner._eco_off_since = None


def log_motors_off_if_was_on(runner, was_on: bool, reason: str) -> None:
    if was_on:
        runner.mgr.get_logger().info(f"[CLEAN_ECO] Motors OFF ({reason})")


def fuel_valid_flag(cur: dict, raw_fuel: float) -> bool:
    if "fuel_valid" in cur:
        return bool(cur["fuel_valid"])
    return raw_fuel > 0.0 or float(cur.get("fuel_pct") or 0.0) > 0.0


def record_good_fuel(runner, fuel_valid: bool, fuel: float) -> None:
    if fuel_valid and fuel > 0.0:
        runner._last_good_fuel_pct, runner._low_batt_streak = fuel, 0


def maybe_append_seg_motion(room_metrics: list, sr: dict) -> None:
    if sr.get("motion"):
        room_metrics.append(sr["motion"])


def transit_dist_or_zero(mgr, tx: float, ty: float, math_mod) -> float:
    try:
        st = mgr.get_live_state().get("status") or {}
        cp = st.get("amcl") or st.get("odom") or [0.0, 0.0]
        return math_mod.hypot(float(tx) - float(cp[0]), float(ty) - float(cp[1]))
    except Exception:
        return 0.0


def restore_profile_if_running(mgr, restore_profile: str) -> None:
    if mgr.is_running():
        mgr.call_driver("POST", "/internal/profile", {"profile": restore_profile}, timeout=5.0)


def _tcp_read_eom(sock, timeout_s: float = 4.0) -> str:
    import time
    buf = bytearray()
    deadline = time.monotonic() + timeout_s
    while b"\x1a" not in buf and time.monotonic() < deadline:
        chunk = sock.recv(4096)
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf.split(b"\x1a", 1)[0]).decode("utf-8", errors="replace")


def _parse_charger_kv(text: str) -> dict:
    kv = {}
    for line in text.splitlines():
        if "," in line:
            k, v = line.split(",", 1)
            kv[k.strip()] = v.strip()
    return kv


def _first_nonempty(*vals) -> str:
    for v in vals:
        s = str(v or "").strip()
        if s:
            return s
    return ""


def _parse_port_val(val, default: int = 9100) -> int:
    if isinstance(val, bool):
        return default
    try:
        port = int(str(val).strip() or str(default))
    except (ValueError, TypeError):
        return default
    return port if 1 <= port <= 65535 else default


def _robot_host_port(mgr) -> tuple:
    import os
    from robot_profiles_helpers import active_target_override, safe_robot_port
    from web.config import _env_port
    ov_h, ov_p, _ov_sw = active_target_override(mgr)
    host = _first_nonempty(ov_h, getattr(mgr, "robot_host", ""), os.environ.get("NEATO_HOST"), os.environ.get("NEATO_ROBOT_HOST"))
    env_port = _env_port("NEATO_PORT", _env_port("NEATO_ROBOT_PORT", 9100))
    if ov_p is not None and str(ov_p).strip():
        return host, safe_robot_port(ov_p, env_port)
    attr_port = getattr(mgr, "robot_port", None)
    if attr_port is not None and str(attr_port).strip():
        return host, _parse_port_val(attr_port, env_port)
    return host, env_port


def _tcp_query_charger(host: str, port: int, timeout_s: float) -> dict:
    import socket
    with socket.create_connection((host, int(port)), timeout=timeout_s) as sock:
        sock.settimeout(timeout_s)
        sock.sendall(b"GetCharger\n")
        return _parse_charger_kv(_tcp_read_eom(sock, timeout_s=timeout_s))


def _tcp_query_with_retry(host: str, port: int, timeout_s: float, retry_s: float = 3.0) -> dict:
    import time
    deadline = time.monotonic() + retry_s
    while time.monotonic() < deadline:
        try:
            return _tcp_query_charger(host, port, timeout_s)
        except OSError:
            time.sleep(0.25)
    return {}


def send_clear_err_via_tcp(host: str, port: int, timeout_s: float = 3.0) -> bool:
    """Send #CLEAR_ERR directly over TCP:9100 when running standalone without HA buttons."""
    if not host:
        return False
    import socket
    try:
        with socket.create_connection((host, int(port)), timeout=timeout_s) as sock:
            sock.settimeout(timeout_s)
            sock.sendall(b"#CLEAR_ERR\n")
            return "#ACK CLEAR_ERR" in _tcp_read_eom(sock, timeout_s=timeout_s)
    except OSError:
        return False


def _maybe_turn_off_switch(esphome_http_switch, host: str, should_turn_off_fn) -> None:
    if should_turn_off_fn is None or should_turn_off_fn():
        esphome_http_switch(host, "turn_off")


def _poll_charger_with_switch(host: str, port: int, timeout_s: float, should_turn_off_fn) -> dict:
    from kinematics_calibrator_helpers import esphome_http_switch, esphome_http_switch_enabled
    if not esphome_http_switch_enabled() or not esphome_http_switch(host, "turn_on"):
        return {}
    try:
        return _tcp_query_with_retry(host, port, timeout_s)
    finally:
        _maybe_turn_off_switch(esphome_http_switch, host, should_turn_off_fn)


def poll_charger_via_tcp(host: str, port: int, timeout_s: float = 4.0, should_turn_off_fn=None) -> dict:
    """Query GetCharger directly over TCP when running standalone without HA Supervisor."""
    if not host:
        return {}
    try:
        return _tcp_query_charger(host, port, timeout_s)
    except OSError:
        return _poll_charger_with_switch(host, port, timeout_s, should_turn_off_fn)


def _charger_flag_str(val) -> str:
    if str(val or "").strip() == "1":
        return "on"
    return "off" if str(val or "").strip() == "0" else "unknown"


def _recharge_mgr_idle_for_off(mgr) -> bool:
    from web.standby_helpers import _standby_op_busy
    fn = getattr(mgr, "is_running", None)
    if (callable(fn) and fn()) or _standby_op_busy(mgr, check_map_lock=True):
        return False
    return getattr(mgr, "stack_mode", "") not in ("mapping", "remap")


def _recharge_can_turn_off_switch(runner) -> bool:
    if runner.cancel_ev.is_set() or not _recharge_mgr_idle_for_off(runner.mgr):
        return False
    st = getattr(runner.mgr, "latest_status", None) or {}
    return not (st.get("engaged") or st.get("passive_mapping"))


def _tcp_recharge_reading(runner, parse_float, valid_fuel):
    if not _recharge_can_turn_off_switch(runner):
        return None
    host, port = _robot_host_port(runner.mgr)
    kv = poll_charger_via_tcp(host, port, should_turn_off_fn=lambda: _recharge_can_turn_off_switch(runner))
    raw_fuel = valid_fuel(parse_float(kv.get("FuelPercent")))
    if raw_fuel is None:
        return None
    charger_ma = parse_float(kv.get("Charger_mAH"))
    chg_s = _charger_flag_str(kv.get("ChargingActive"))
    return raw_fuel, charger_ma, chg_s


def _ha_recharge_ent(ha_entity_for, domain: str, suffix: str, env_key: str, sw: str, ov: bool, ros2: bool = False) -> str:
    if ros2:
        return ha_entity_for(domain, suffix, env_key, "")
    from web.standby_helpers import _lookup_standby_ent
    return _lookup_standby_ent(ha_entity_for, domain, suffix, "" if ov else env_key, sw, ov)


def _ha_recharge_reading(runner, parse_float, norm_state, valid_fuel, ha_entity_for, ha_get_state, ha_press_button):
    from web.standby_helpers import _is_ros2_cmd_vel_backend, _standby_sw_overridden, charging_entity_override_key, fuel_entity_override_key
    mgr = getattr(runner, "mgr", None)
    ros2 = _is_ros2_cmd_vel_backend(mgr)
    sw, ov = ("", False) if ros2 else _standby_sw_overridden(mgr)
    ha_press_button(_ha_recharge_ent(ha_entity_for, "button", "update_status", "NEATO_ENTITY_UPDATE_BUTTON", sw, ov, ros2=ros2))
    if any(runner.cancel_ev.wait(timeout=1.0) for _ in range(3)):
        return None
    raw_fuel = valid_fuel(parse_float(ha_get_state(_ha_recharge_ent(ha_entity_for, "sensor", "fuel_percent", fuel_entity_override_key(), sw, ov, ros2=ros2))))
    if raw_fuel is None:
        return None
    charger_ma = parse_float(ha_get_state(_ha_recharge_ent(ha_entity_for, "sensor", "charger_mah", "NEATO_ENTITY_CHARGER_MA_SENSOR", sw, ov, ros2=ros2)))
    chg_s = norm_state(ha_get_state(_ha_recharge_ent(ha_entity_for, "binary_sensor", "charging_active", charging_entity_override_key(), sw, ov, ros2=ros2)))
    return raw_fuel, charger_ma, chg_s


def _env_fuel_target_present(os_mod, fuel_key: str) -> bool:
    return bool(str(os_mod.environ.get(fuel_key) or "").strip())


def _has_ha_fuel_target(mgr, os_mod) -> bool:
    from web.standby_helpers import _is_ros2_cmd_vel_backend, _standby_sw_overridden, fuel_entity_override_key
    fuel_key = fuel_entity_override_key()
    if _is_ros2_cmd_vel_backend(mgr):
        return _env_fuel_target_present(os_mod, fuel_key)
    sw, ov = _standby_sw_overridden(mgr)
    return bool(sw) if ov else bool(sw or _env_fuel_target_present(os_mod, fuel_key))


def _has_sup_token(os_mod) -> bool:
    return bool(str(os_mod.environ.get("SUPERVISOR_TOKEN") or "").strip())


def _should_poll_tcp(runner, os_mod) -> bool:
    from web.standby_helpers import _store_corrupt_or_ros2
    mgr = getattr(runner, "mgr", None)
    if _store_corrupt_or_ros2(mgr):
        return False
    if mgr is None or not _robot_host_port(mgr)[0]:
        return False
    return (not _has_sup_token(os_mod)) or (not _has_ha_fuel_target(mgr, os_mod))


def _undock_state_from_status(mgr, st) -> str:
    from driver.robot_backend_ros2 import ros2_undock_service_configured
    from web.brush_guard import _ext_power_active
    from web.standby_helpers import _is_ros2_cmd_vel_backend
    if not _ext_power_active(st or {}):
        return "skip"
    return "skip" if (_is_ros2_cmd_vel_backend(mgr) and not ros2_undock_service_configured()) else "undock"


def _mission_undock_state(mgr) -> str:
    raw = mgr.get_live_state(force=True)
    if not isinstance(raw, dict) or raw.get("stale"):
        return "stale"
    return _undock_state_from_status(mgr, raw.get("status"))


def _skip_mission_undock(mgr) -> bool:
    return _mission_undock_state(mgr) == "skip"


def undock_http_timeout_s(mgr=None) -> float:
    from driver.robot_backend_ros2 import ros2_undock_timeout_s
    from web.standby_helpers import _is_ros2_cmd_vel_backend
    return max(35.0, ros2_undock_timeout_s() + 10.0) if _is_ros2_cmd_vel_backend(mgr) else 35.0


def undock_if_on_dock(mgr) -> bool:
    from web.standby_helpers import undock_backend_blocked_err
    ust = _mission_undock_state(mgr)
    if ust == "skip":
        return True
    if ust == "stale":
        mgr.get_logger().error("Resume undock aborted: live state stale")
        return False
    if (blk := undock_backend_blocked_err(mgr)) is not None:
        mgr.get_logger().error(f"Resume undock blocked: {blk['message']}")
        return False
    ur = mgr.call_driver("POST", "/internal/undock", timeout=undock_http_timeout_s(mgr))
    if not ur.get("success"):
        mgr.get_logger().error(f"Resume undock failed: {ur.get('message')}")
        return False
    return True


def recharge_dock_blocked_msg(mgr) -> str:
    from web.standby_helpers import dock_backend_blocked_err
    blk = dock_backend_blocked_err(mgr)
    return blk["message"] if blk is not None else ""


def _has_ha_recharge_target(runner, os_mod) -> bool:
    from robot_tuning_env import active_robot_backend_state
    if active_robot_backend_state()[1]:
        return False
    return _has_sup_token(os_mod) and _has_ha_fuel_target(getattr(runner, "mgr", None), os_mod)


def poll_recharge_reading(runner, os_mod, parse_float, norm_state, valid_fuel, ha_entity_for, ha_get_state, ha_press_button):
    """Fetch (raw_fuel, charger_ma, chg_s) via HA Supervisor when configured, else direct TCP."""
    if _should_poll_tcp(runner, os_mod):
        return _tcp_recharge_reading(runner, parse_float, valid_fuel)
    if not _has_ha_recharge_target(runner, os_mod):
        return None
    return _ha_recharge_reading(runner, parse_float, norm_state, valid_fuel, ha_entity_for, ha_get_state, ha_press_button)


def _valid_robot_entry(item) -> bool:
    return isinstance(item, dict) and isinstance(item.get("id"), str) and bool(item.get("id").strip())


def _robot_matches_id(item, aid: str) -> bool:
    return isinstance(item, dict) and item.get("id") == aid


def _pick_active_robot_entry(data: dict) -> dict:
    aid = str(data.get("active_robot") or "").strip()
    robots = data["robots"]
    return next((r for r in robots if _robot_matches_id(r, aid)), robots[0])


def _valid_robots_payload(data) -> bool:
    robots = data.get("robots") if isinstance(data, dict) else None
    return isinstance(robots, list) and bool(robots) and all(_valid_robot_entry(r) for r in robots)


def _read_active_robot_readonly() -> tuple:
    import json
    from robot_profiles_helpers import has_robots_file
    from web.paths import get_data_dir
    if not has_robots_file():
        return {}, False
    try:
        with open(f"{get_data_dir()}/robots.json", encoding="utf-8") as fp:
            data = json.load(fp)
    except Exception:
        return {}, True
    return (_pick_active_robot_entry(data), False) if _valid_robots_payload(data) else ({}, True)


def _clamp_finite_pct(raw_fuel) -> float:
    import math
    val = float(raw_fuel)
    return round(max(0.0, min(100.0, val)), 1) if math.isfinite(val) else 0.0


def calibrate_recharge_fuel(mgr, raw_fuel: float, calibrate_fn) -> float:
    """Calibrate HA/TCP standby/recharge battery % matching the active robot's profile."""
    from battery_cal import battery_profile_for_robot, calibrate_battery_pct as _cal_pct
    from web.standby_helpers import _is_ros2_cmd_vel_backend
    rec, corrupt = _read_active_robot_readonly()
    is_ros2 = _is_ros2_cmd_vel_backend(mgr)
    if corrupt:
        return _clamp_finite_pct(raw_fuel) if is_ros2 else float(calibrate_fn(raw_fuel))
    prof = battery_profile_for_robot(rec, is_ros2)
    return float(_cal_pct(raw_fuel, profile=prof)) if prof else float(calibrate_fn(raw_fuel))
