# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Standby sensor health probing and evidence-based automatic error clearing."""

import inspect
import math
import os
import socket
import time

from battery_cal import parse_ext_pwr_flag, parse_vext_volts

_ACTIVE_MISSION_STATES = frozenset(("running", "recharging", "stopping"))
_FAULT_MISSION_STATES = frozenset(("fault", "error"))
_OFFLINE_FAULT_CODES = frozenset(("ROBOT_OFFLINE", "UART_OFFLINE"))


def has_active_error(mgr, mission=None) -> bool:
    """Return True when the manager or idle mission has an active fault/error state."""
    if getattr(mgr, "error_state", None) or getattr(mgr, "stack_mode", "") == "error":
        return True
    return mission is not None and getattr(mission, "state", "") in _FAULT_MISSION_STATES


def standby_poll_interval_s(mgr, normal_s: float, error_s: float = 15.0) -> float:
    """Poll faster while an error is active so recovery and dock return clear promptly."""
    return float(error_s) if has_active_error(mgr) else float(normal_s)


def _valid_analog_pair(name: str, raw_val: str):
    if not name or name == "SensorName":
        return None
    try:
        val = float(raw_val)
    except (TypeError, ValueError):
        return None
    return (name, val) if math.isfinite(val) else None


def _parse_analog_row(line: str):
    parts = [p.strip() for p in line.split(",")]
    return _valid_analog_pair(parts[0], parts[2]) if len(parts) >= 3 else None


def parse_analog_sensor_values(text: str) -> dict:
    """Parse Neato GetAnalogSensors CSV output into {sensor_name: float_value}."""
    out = {}
    for line in str(text or "").splitlines():
        row = _parse_analog_row(line)
        if row is not None:
            out[row[0]] = row[1]
    return out


def _digital_bit(kv: dict, key: str):
    val = str(kv.get(key, "")).strip()
    if val == "1":
        return True
    return False if val == "0" else None


def parse_wheel_drops_from_digital(kv: dict):
    """Return True if either wheel is extended, False if both retracted, or None if unavailable."""
    data = kv or {}
    left = _digital_bit(data, "SNSR_LEFT_WHEEL_EXTENDED")
    right = _digital_bit(data, "SNSR_RIGHT_WHEEL_EXTENDED")
    return None if (left, right) == (None, None) else (left is True or right is True)


def _finite_pair_max(left, right):
    if left is None or right is None:
        return None
    lf, rf = float(left), float(right)
    return max(lf, rf) if (math.isfinite(lf) and math.isfinite(rf)) else None


def parse_cliff_from_analog(analog: dict, thresh_mm: float = 80.0):
    """Return True if either drop sensor >= thresh_mm, False if both clear, or None if missing."""
    data = analog or {}
    peak = _finite_pair_max(data.get("DropSensorLeft"), data.get("DropSensorRight"))
    return None if peak is None else peak >= float(thresh_mm)


def _query_raw_tcp_cmd(sock, cmd: bytes, timeout_s: float) -> str:
    from web.mission_helpers_ops import _tcp_read_eom
    sock.sendall(cmd)
    return _tcp_read_eom(sock, timeout_s=timeout_s)


def _query_health_on_sock(sock, need_analog: bool, timeout_s: float) -> tuple:
    from web.mission_helpers_ops import _parse_charger_kv
    chg_kv = _parse_charger_kv(_query_raw_tcp_cmd(sock, b"GetCharger\n", timeout_s))
    dig_kv = _parse_charger_kv(_query_raw_tcp_cmd(sock, b"GetDigitalSensors\n", timeout_s))
    analog = parse_analog_sensor_values(_query_raw_tcp_cmd(sock, b"GetAnalogSensors\n", timeout_s)) if need_analog else {}
    return chg_kv, dig_kv, analog


def _tcp_health_once(host: str, port: int, need_analog: bool, timeout_s: float) -> tuple:
    with socket.create_connection((host, int(port)), timeout=timeout_s) as sock:
        sock.settimeout(timeout_s)
        return _query_health_on_sock(sock, need_analog, timeout_s)


def _tcp_health_with_retry(host: str, port: int, need_analog: bool, timeout_s: float, retry_s: float = 3.0) -> tuple:
    deadline = time.monotonic() + retry_s
    while time.monotonic() < deadline:
        try:
            return _tcp_health_once(host, port, need_analog, timeout_s)
        except OSError:
            time.sleep(0.25)
    return {}, {}, {}


def _poll_health_with_switch(host: str, port: int, need_analog: bool, timeout_s: float, should_turn_off_fn) -> tuple:
    from kinematics_calibrator_helpers import esphome_http_switch, esphome_http_switch_enabled
    from web.mission_helpers_ops import _maybe_turn_off_switch
    if not esphome_http_switch_enabled() or not esphome_http_switch(host, "turn_on"):
        return {}, {}, {}
    try:
        return _tcp_health_with_retry(host, port, need_analog, timeout_s)
    finally:
        _maybe_turn_off_switch(esphome_http_switch, host, should_turn_off_fn)


def poll_standby_health_via_tcp(host: str, port: int, need_analog: bool = False, timeout_s: float = 4.0, should_turn_off_fn=None) -> tuple:
    """Query charger, digital, and optional analog sensors in one standby TCP session."""
    if not host:
        return {}, {}, {}
    try:
        return _tcp_health_once(host, port, need_analog, timeout_s)
    except OSError:
        return _poll_health_with_switch(host, port, need_analog, timeout_s, should_turn_off_fn)


def _ext_pwr_from_charger_kv(charger_kv: dict):
    ep = parse_ext_pwr_flag(charger_kv.get("ExtPwrPresent"))
    if ep is not None:
        return ep
    vext = parse_vext_volts(charger_kv.get("VExtV"))
    if vext is None:
        return None
    if vext >= 10.0:
        return 1
    return 0 if vext < 5.0 else None


def build_tcp_standby_health(charger_kv: dict, digital_kv: dict, analog_vals: dict, now: float, cliff_thresh_mm: float = 80.0) -> dict:
    """Build a normalized standby health dict from raw TCP sensor responses."""
    chg = charger_kv or {}
    dig = digital_kv or {}
    wd = parse_wheel_drops_from_digital(dig)
    cliff = parse_cliff_from_analog(analog_vals, cliff_thresh_mm)
    return {
        "ts": float(now),
        "source": "tcp",
        "ok": bool(chg or dig),
        "ext_pwr": _ext_pwr_from_charger_kv(chg),
        "charging": parse_ext_pwr_flag(chg.get("ChargingActive")),
        "wheel_drops": wd,
        "cliff_active": cliff,
        "battery_overtemp": str(chg.get("BatteryOverTemp", "")).strip() == "1",
        "battery_failure": str(chg.get("BatteryFailure", "")).strip() == "1",
        "sensors_ok": bool(chg) and (wd is not None),
    }


def _ha_flag_valid(has_flag: bool, val) -> bool:
    return bool(has_flag and val is not None)


def build_ha_standby_health(raw_fuel, has_pwr: bool, pwr_val, has_chg: bool, chg_val, now: float) -> dict:
    """Build a normalized standby health dict from Home Assistant entity states."""
    ok = (raw_fuel is not None) or _ha_flag_valid(has_pwr, pwr_val) or _ha_flag_valid(has_chg, chg_val)
    return {
        "ts": float(now),
        "source": "ha",
        "ok": ok,
        "ext_pwr": pwr_val if has_pwr else None,
        "charging": chg_val if has_chg else None,
        "wheel_drops": None,
        "cliff_active": None,
        "battery_overtemp": False,
        "battery_failure": False,
        "sensors_ok": False,
    }


def docked_from_power(ext_pwr, charging) -> bool:
    """Return True when external power is present or charging is active without ext_pwr=0."""
    return ext_pwr == 1 or (charging == 1 and ext_pwr != 0)


def active_hardware_blocker(health: dict) -> bool:
    """Return True when any live hardware hazard blocks clearing an error."""
    h = health or {}
    return bool(
        h.get("wheel_drops") is True
        or h.get("cliff_active") is True
        or h.get("battery_overtemp")
        or h.get("battery_failure")
    )


def _offline_restored(health: dict, live_engaged: bool, uart_fault: bool) -> bool:
    if live_engaged and not uart_fault:
        return True
    src = health.get("source")
    if src == "tcp":
        return bool(health.get("sensors_ok"))
    return src == "ha" and bool(health.get("ok"))


def _wheel_drop_clear_reason(health: dict, _live: bool, _uart: bool) -> str:
    return "wheel drop sensor cleared" if health.get("wheel_drops") is False else ""


def _cliff_clear_reason(health: dict, _live: bool, _uart: bool) -> str:
    return "cliff sensors clear" if health.get("cliff_active") is False else ""


def _offline_clear_reason(health: dict, live_engaged: bool, uart_fault: bool) -> str:
    return "robot telemetry restored" if _offline_restored(health, live_engaged, uart_fault) else ""


_OFF_DOCK_CLEAR_RULES = {
    "WHEEL_DROP": _wheel_drop_clear_reason,
    "CLIFF": _cliff_clear_reason,
    "ROBOT_OFFLINE": _offline_clear_reason,
    "UART_OFFLINE": _offline_clear_reason,
}


def _off_dock_clear_reason(code: str, health: dict, live_engaged: bool, uart_fault: bool) -> str:
    rule = _OFF_DOCK_CLEAR_RULES.get(code)
    return rule(health, live_engaged, uart_fault) if rule is not None else ""


def auto_clear_reason_for_fault(code: str, health: dict, live_engaged: bool = False, uart_fault: bool = False) -> str:
    """Return a human-readable auto-clear reason when evidence proves the fault is resolved."""
    h = health or {}
    if active_hardware_blocker(h):
        return ""
    if docked_from_power(h.get("ext_pwr"), h.get("charging")):
        return "robot returned to dock"
    return _off_dock_clear_reason(str(code or "").upper(), h, live_engaged, uart_fault)


def _live_health_snapshot(status: dict, ext_pwr, charging) -> dict:
    return {
        "source": "live",
        "ok": True,
        "ext_pwr": status.get("ext_pwr") if ext_pwr is None else ext_pwr,
        "charging": status.get("charging_active") if charging is None else charging,
        "wheel_drops": status.get("wheel_drops"),
        "cliff_active": status.get("cliff_active"),
        "battery_overtemp": False,
        "battery_failure": False,
        "sensors_ok": True,
    }


def _effective_health_snapshot(mgr, status: dict, ext_pwr, charging) -> dict:
    if status.get("engaged") or status.get("passive_mapping"):
        return _live_health_snapshot(status, ext_pwr, charging)
    return _standby_health_with_overlay(mgr, status, ext_pwr, charging)


def _standby_health_with_overlay(mgr, status: dict, ext_pwr, charging) -> dict:
    base = dict(getattr(mgr, "last_standby_health", None) or {})
    if ext_pwr is not None:
        base["ext_pwr"] = ext_pwr
    if charging is not None:
        base["charging"] = charging
    return base


def _call_diag_clear(mgr, reason: str) -> None:
    diag = getattr(mgr, "diag", None)
    fn = getattr(diag, "clear_error", None)
    if not callable(fn):
        return
    try:
        accepts_reason = "reason" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        accepts_reason = False
    if accepts_reason:
        fn(reason=reason)
    else:
        fn()


def _reset_cleared_status(mgr, status: dict) -> None:
    for target in (status, getattr(mgr, "latest_status", None)):
        if isinstance(target, dict):
            target["last_error"] = ""
            target["wheel_drops"] = False
            target["cliff_active"] = False


def _mgr_running(mgr) -> bool:
    fn = getattr(mgr, "is_running", None)
    return bool(callable(fn) and fn())


def _apply_auto_clear_fields(mgr, status: dict, mission) -> None:
    mgr.error_state = None
    _reset_cleared_status(mgr, status)
    if not _mgr_running(mgr):
        mgr.stack_mode = mgr.nav_state = "standby"
    mgr._state_cache_val, mgr._state_cache_ts = None, 0.0
    if mission is not None and callable(getattr(mission, "clear_error", None)):
        mission.clear_error()


def _log_auto_clear(mgr, code: str, reason: str) -> None:
    get_log = getattr(mgr, "get_logger", None)
    if callable(get_log):
        get_log().info(f"[ERROR_AUTO_CLEARED] code={code or 'MISSION_FAULT'} reason={reason}")


def _mission_busy(mission) -> bool:
    return mission is not None and getattr(mission, "state", "") in _ACTIVE_MISSION_STATES


def _commit_auto_clear(mgr, status: dict, mission, code: str, reason: str, publish_mqtt: bool) -> bool:
    _call_diag_clear(mgr, reason)
    lock = getattr(mgr, "_state_lock", None)
    if lock is not None:
        with lock:
            _apply_auto_clear_fields(mgr, status, mission)
    else:
        _apply_auto_clear_fields(mgr, status, mission)
    _log_auto_clear(mgr, code, reason)
    if publish_mqtt and getattr(mgr, "mqtt_bridge", None):
        mgr.mqtt_bridge.publish_state()
    return True


def _active_fault_code(mgr) -> str:
    err = getattr(mgr, "error_state", None)
    return str(err.get("code") or "").upper() if isinstance(err, dict) else ""


def reconcile_resolved_error(mgr, status: dict, ext_pwr=None, charging=None, mission=None, publish_mqtt: bool = True) -> bool:
    """Auto-clear active fault/error state when dock or sensor evidence confirms recovery."""
    st = status or {}
    if _mission_busy(mission) or not has_active_error(mgr, mission):
        return False
    health = _effective_health_snapshot(mgr, st, ext_pwr, charging)
    code = _active_fault_code(mgr)
    reason = auto_clear_reason_for_fault(code, health, live_engaged=bool(st.get("engaged")), uart_fault=bool(st.get("uart_fault_active")))
    return _commit_auto_clear(mgr, st, mission, code, reason, publish_mqtt) if reason else False


def cliff_thresh_mm_from_env() -> float:
    """Read configured cliff sensor threshold (mm) from environment with safe default."""
    raw = os.environ.get("NEATO_CLIFF_SENSOR_MM", "").strip()
    try:
        val = float(raw)
        return val if math.isfinite(val) and 20.0 <= val <= 300.0 else 80.0
    except (TypeError, ValueError):
        return 80.0


def tick_standby_watchdog(mgr, mission) -> None:
    """Refresh standby telemetry, snap dock pose, and auto-clear resolved errors in background."""
    from web.routes_control_helpers import resolve_standby_telemetry
    st = dict(getattr(mgr, "latest_status", None) or {})
    resolve_standby_telemetry(mgr, st, mission=mission, publish_mqtt=True)
