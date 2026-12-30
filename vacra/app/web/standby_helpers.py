# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Standby battery, dock, and charging telemetry helpers (HA Supervisor + optional TCP fallback)."""

import os
import threading
import time

_STANDBY_LOCK = threading.Lock()


def parse_ha_float(raw: str):
    try:
        val = float(raw)
        return round(val, 1) if 0.0 <= val <= 100.0 else None
    except (TypeError, ValueError):
        return None


def parse_ha_ext_pwr(raw: str):
    low = str(raw or "").strip().lower()
    if low == "on":
        return 1
    return 0 if low == "off" else None


def fuel_entity_override_key() -> str:
    return "NEATO_HA_FUEL_ENTITY" if os.environ.get("NEATO_HA_FUEL_ENTITY", "").strip() else "NEATO_ENTITY_FUEL_SENSOR"


def charging_entity_override_key() -> str:
    return "NEATO_HA_CHARGING_ENTITY" if os.environ.get("NEATO_HA_CHARGING_ENTITY", "").strip() else "NEATO_ENTITY_CHARGING_BINARY"


def _apply_standby_fuel(mgr, raw_fuel, calibrate_fn) -> None:
    if raw_fuel is None:
        mgr.standby_fuel_live = False
        return
    mgr.last_known_raw_fuel_pct = raw_fuel
    mgr.last_known_fuel_pct = round(float(calibrate_fn(raw_fuel)), 1)
    mgr.standby_fuel_live = True


def _apply_ha_opt(mgr, attr: str, val) -> None:
    if val is not None:
        setattr(mgr, attr, val)


_HA_STANDBY_ENV_KEYS = (
    "NEATO_HA_FUEL_ENTITY", "NEATO_ENTITY_FUEL_SENSOR",
    "NEATO_HA_CHARGING_ENTITY", "NEATO_ENTITY_CHARGING_BINARY",
    "NEATO_HA_EXT_PWR_ENTITY",
)


def _has_ha_standby_target(bridge_switch: str, sw_overridden: bool = False) -> bool:
    if bridge_switch:
        return True
    if sw_overridden:
        return False
    return any(os.environ.get(k, "").strip() for k in _HA_STANDBY_ENV_KEYS)


def _effective_standby_target(mgr) -> tuple:
    from web.config import BRIDGE_SWITCH, ROBOT_HOST, ROBOT_PORT
    from robot_profiles_helpers import active_target_override, safe_robot_port
    ov_h, ov_p, ov_sw = active_target_override(mgr)
    host = ov_h if ov_h else ROBOT_HOST
    port = safe_robot_port(ov_p, ROBOT_PORT) if ov_p is not None else ROBOT_PORT
    sw = ov_sw if ov_sw is not None else BRIDGE_SWITCH
    return host, port, sw


def _mgr_is_non_default_robot(mgr) -> bool:
    if getattr(mgr, "_robot_target_synced", False) and getattr(mgr, "active_robot_id", None):
        return str(mgr.active_robot_id) != "default"
    from robot_profiles_helpers import is_non_default_active_robot
    return is_non_default_active_robot()


def _unsynced_standby_sw() -> tuple:
    from web.config import BRIDGE_SWITCH
    from robot_tuning_env import active_robot_backend_state
    return ("", True) if active_robot_backend_state()[1] else (BRIDGE_SWITCH, False)


def _standby_sw_overridden(mgr) -> tuple:
    from web.config import BRIDGE_SWITCH
    from robot_profiles_helpers import active_target_override
    _h, _p, ov_sw = active_target_override(mgr)
    if ov_sw is None:
        return _unsynced_standby_sw()
    if ov_sw == "" and BRIDGE_SWITCH == "" and _mgr_is_non_default_robot(mgr):
        return "", True
    return ov_sw, (ov_sw != BRIDGE_SWITCH)


def _ha_poll_ready(mgr, now: float) -> bool:
    from web.config import SUPERVISOR_TOKEN
    from web.error_auto_clear import standby_poll_interval_s
    if _store_corrupt_or_ros2(mgr):
        return False
    sw, ov = _standby_sw_overridden(mgr)
    if not (SUPERVISOR_TOKEN and _has_ha_standby_target(sw, sw_overridden=ov)):
        return False
    prev = getattr(mgr, "_ha_standby_ts", None)
    return prev is None or (now - float(prev)) >= standby_poll_interval_s(mgr, 60.0)


def _standby_env_keys(ov: bool) -> tuple:
    if ov:
        return "", "", ""
    return fuel_entity_override_key(), "NEATO_HA_EXT_PWR_ENTITY", charging_entity_override_key()


def _lookup_standby_ent(fn, domain: str, suffix: str, key: str, sw: str, ov: bool) -> str:
    return fn(domain, suffix, key, bridge_switch=sw) if ov else fn(domain, suffix, key)


def _standby_poll_stale(mgr, gen: int, target: tuple) -> bool:
    return int(getattr(mgr, "_standby_gen", 0) or 0) != gen or _effective_standby_target(mgr) != target


def _fetch_ha_standby_vals(mgr) -> tuple:
    from web.config import _ha_entity_for, _ha_get_state
    sw, ov = _standby_sw_overridden(mgr)
    fuel_key, pwr_key, chg_key = _standby_env_keys(ov)
    fuel_ent = _lookup_standby_ent(_ha_entity_for, "sensor", "fuel_percent", fuel_key, sw, ov)
    pwr_ent = _lookup_standby_ent(_ha_entity_for, "binary_sensor", "ext_power_present", pwr_key, sw, ov)
    chg_ent = _lookup_standby_ent(_ha_entity_for, "binary_sensor", "charging_active", chg_key, sw, ov)
    raw_fuel = parse_ha_float(_ha_get_state(fuel_ent)) if fuel_ent else None
    pwr_val = parse_ha_ext_pwr(_ha_get_state(pwr_ent)) if pwr_ent else None
    chg_val = parse_ha_ext_pwr(_ha_get_state(chg_ent)) if chg_ent else None
    return raw_fuel, bool(pwr_ent), pwr_val, bool(chg_ent), chg_val


def _clear_stale_unpowered_if_charging(mgr, charging_now: bool) -> None:
    if charging_now and getattr(mgr, "last_known_ext_pwr", None) == 0:
        mgr.last_known_ext_pwr = None


def _apply_ha_charging(mgr, has_pwr: bool, pwr_val, has_chg: bool, chg_val) -> None:
    if has_pwr and pwr_val == 0:
        mgr.last_known_charging = 0
        return
    mgr.last_known_charging = chg_val if has_chg else None
    _clear_stale_unpowered_if_charging(mgr, bool(has_chg and chg_val == 1))


def _refresh_ha_locked(mgr, now: float) -> None:
    from web.config import calibrate_battery_pct
    from web.error_auto_clear import build_ha_standby_health
    from web.mission_helpers_ops import calibrate_recharge_fuel
    gen, target = int(getattr(mgr, "_standby_gen", 0) or 0), _effective_standby_target(mgr)
    raw_fuel, has_pwr, pwr_val, has_chg, chg_val = _fetch_ha_standby_vals(mgr)
    if _standby_poll_stale(mgr, gen, target):
        return
    mgr._ha_standby_ts = now
    _apply_standby_fuel(mgr, raw_fuel, lambda raw: calibrate_recharge_fuel(mgr, raw, calibrate_battery_pct))
    if has_pwr:
        _apply_ha_opt(mgr, "last_known_ext_pwr", pwr_val)
    _apply_ha_charging(mgr, has_pwr, pwr_val, has_chg, chg_val)
    mgr.last_standby_health = build_ha_standby_health(raw_fuel, has_pwr, pwr_val, has_chg, chg_val, now)


def _ha_standby_active(sw: str, ov: bool) -> bool:
    from web.config import SUPERVISOR_TOKEN
    return bool(SUPERVISOR_TOKEN and _has_ha_standby_target(sw, sw_overridden=ov))


def _is_ros2_cmd_vel_backend(mgr=None) -> bool:
    from robot_tuning_env import active_robot_backend_state
    bk, err = active_robot_backend_state()
    if not err:
        return bk == "ros2_cmd_vel"
    return bool(getattr(mgr, "_robot_target_synced", False) and getattr(mgr, "robot_backend", "") == "ros2_cmd_vel")


def _store_corrupt_or_ros2(mgr=None) -> bool:
    from robot_tuning_env import active_robot_backend_state
    return _is_ros2_cmd_vel_backend(mgr) or bool(active_robot_backend_state()[1])


def backend_op_blocked_err(op_name: str, extra_msg: str = "", mgr=None):
    if _is_ros2_cmd_vel_backend(mgr):
        return {"success": False, "message": f"{op_name} is not supported on ros2_cmd_vel backend{extra_msg}", "_status": 409}
    from robot_tuning_env import active_robot_backend_state
    _bk, err = active_robot_backend_state()
    if err:
        return {"success": False, "message": f"{op_name} blocked: {err}", "_status": 409}
    return None


def do_uart_recover(mgr) -> dict:
    if (bk := backend_op_blocked_err("UART recovery", mgr=mgr)) is not None:
        return bk
    return mgr.call_driver("POST", "/internal/uart_recover", {}, 35.0)


def dock_backend_blocked_err(mgr=None):
    from driver.robot_backend_ros2 import ros2_dock_service_configured
    if _is_ros2_cmd_vel_backend(mgr) and ros2_dock_service_configured():
        return None
    return backend_op_blocked_err("Dock", mgr=mgr)


def undock_backend_blocked_err(mgr=None):
    from driver.robot_backend_ros2 import ros2_undock_service_configured
    if _is_ros2_cmd_vel_backend(mgr) and ros2_undock_service_configured():
        return None
    return backend_op_blocked_err("Undock", mgr=mgr)


def _fallback_backend_token(mgr) -> str:
    if mgr is not None and getattr(mgr, "_robot_target_synced", False):
        return str(getattr(mgr, "robot_backend", "") or "esp32_bridge")
    return "esp32_bridge"


def backend_state_caps(mgr=None) -> dict:
    """Return effective backend token and ROS 2 dock/undock availability flags for Web UI."""
    from driver.robot_backend_ros2 import ros2_dock_service_configured, ros2_undock_service_configured
    from robot_tuning_env import active_robot_backend_state
    bk, err = active_robot_backend_state()
    if err:
        bk = _fallback_backend_token(mgr)
    is_r2 = bk == "ros2_cmd_vel"
    return {
        "robot_backend": bk,
        "ros2_dock_service": bool(is_r2 and ros2_dock_service_configured()),
        "ros2_undock_service": bool(is_r2 and ros2_undock_service_configured()),
    }


def undock_skip_or_err(mgr) -> tuple:
    from web.mission_phase_helpers import undock_live_status, undock_skip_for_status
    st, err = undock_live_status(mgr)
    if err: return False, err
    if undock_skip_for_status(mgr, st): return True, ""
    blk = undock_backend_blocked_err(mgr)
    return (False, blk["message"]) if blk is not None else (False, "")


async def handle_undock_req(ctx):
    from aiohttp import web
    from web.routes_control import run_reserved_bridge_op
    if (bk := undock_backend_blocked_err(ctx["mgr"])) is not None:
        return web.json_response({"success": False, "message": bk["message"]}, status=bk.get("_status", 409))
    from web.mission_helpers_ops import undock_http_timeout_s
    return await run_reserved_bridge_op(ctx, "undock", lambda: ctx["mgr"].call_driver("POST", "/internal/undock", None, undock_http_timeout_s(ctx["mgr"])))


def _default_tcp_standby(sw: str) -> bool:
    from web.config import SUPERVISOR_TOKEN
    return bool(SUPERVISOR_TOKEN) and sw == ""


def _tcp_standby_enabled(mgr) -> bool:
    if _store_corrupt_or_ros2(mgr):
        return False
    raw = os.environ.get("NEATO_STANDBY_TCP_POLL", "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    sw, ov = _standby_sw_overridden(mgr)
    if _ha_standby_active(sw, ov):
        return False
    return raw in ("1", "true", "yes", "on") or _default_tcp_standby(sw)


def _standby_cal_active(mgr) -> bool:
    return bool(getattr(mgr, "calib_active", False) or getattr(getattr(mgr, "calibrator", None), "active", False) is True)


def _standby_op_busy(mgr, check_map_lock: bool = True) -> bool:
    from web.bridge_op_guards import bridge_startup_busy_msg, dock_is_active
    from web.routes_map import _MAPPING_OP_LOCK
    if check_map_lock and _MAPPING_OP_LOCK.locked():
        return True
    return bool(bridge_startup_busy_msg(mgr) is not None or dock_is_active(mgr) or _standby_cal_active(mgr))


def _tcp_standby_blocked(mgr) -> bool:
    return _store_corrupt_or_ros2(mgr) or _tcp_session_busy(mgr)


def _tcp_session_busy(mgr) -> bool:
    if _standby_op_busy(mgr, check_map_lock=True) or getattr(mgr, "stack_mode", "") in ("mapping", "remap"):
        return True
    fn = getattr(mgr, "is_running", None)
    return bool(callable(fn) and fn())


def _tcp_standby_poll_due(mgr, now: float) -> bool:
    from web.error_auto_clear import standby_poll_interval_s
    host, _p, _sw = _effective_standby_target(mgr)
    if not host or not _tcp_standby_enabled(mgr) or _tcp_standby_blocked(mgr):
        return False
    prev = getattr(mgr, "_tcp_standby_ts", None)
    return prev is None or (now - float(prev)) >= standby_poll_interval_s(mgr, 120.0)


def _apply_tcp_flag(mgr, kv: dict, key: str, attr: str) -> None:
    from battery_cal import parse_ext_pwr_flag
    val = parse_ext_pwr_flag(kv.get(key))
    if val is not None:
        setattr(mgr, attr, val)


def _parse_raw_vext(raw):
    from battery_cal import parse_vext_volts
    return parse_vext_volts(raw)


def _vext_decisive(kv: dict) -> bool:
    vext = _parse_raw_vext(kv.get("VExtV"))
    return vext is not None and (vext >= 10.0 or vext < 5.0)


def _has_tcp_power_key(kv: dict) -> bool:
    from battery_cal import parse_ext_pwr_flag
    return parse_ext_pwr_flag(kv.get("ExtPwrPresent")) is not None or _vext_decisive(kv)


def _clear_charging_if_unpowered(mgr, kv: dict) -> None:
    from battery_cal import parse_ext_pwr_flag
    has_pwr = _has_tcp_power_key(kv)
    if has_pwr and getattr(mgr, "last_known_ext_pwr", None) == 0:
        mgr.last_known_charging = 0
    else:
        chg_on = parse_ext_pwr_flag(kv.get("ChargingActive")) == 1
        _clear_stale_unpowered_if_charging(mgr, (not has_pwr) and chg_on and getattr(mgr, "last_known_charging", None) == 1)


def _apply_tcp_vext(mgr, kv: dict) -> None:
    vext = _parse_raw_vext(kv.get("VExtV"))
    if vext is None:
        return
    if vext >= 10.0:
        mgr.last_known_ext_pwr = 1
    elif vext < 5.0:
        mgr.last_known_ext_pwr = 0


def _apply_tcp_power_flags(mgr, kv: dict) -> None:
    _apply_tcp_flag(mgr, kv, "ExtPwrPresent", "last_known_ext_pwr")
    _apply_tcp_vext(mgr, kv)
    _apply_tcp_flag(mgr, kv, "ChargingActive", "last_known_charging")
    _clear_charging_if_unpowered(mgr, kv)


def _poll_tcp_standby_data(mgr, host: str, port: int, off_fn) -> tuple:
    from web.error_auto_clear import has_active_error, poll_standby_health_via_tcp
    from web.mission_helpers_ops import poll_charger_via_tcp
    if not has_active_error(mgr):
        return (poll_charger_via_tcp(host, port, should_turn_off_fn=off_fn) or {}), {}, {}
    need_analog = str((getattr(mgr, "error_state", None) or {}).get("code") or "").upper() == "CLIFF"
    return poll_standby_health_via_tcp(host, port, need_analog=need_analog, should_turn_off_fn=off_fn)


def _refresh_tcp_standby(mgr, now: float) -> None:
    from web.config import calibrate_battery_pct
    from web.error_auto_clear import build_tcp_standby_health, cliff_thresh_mm_from_env
    from web.mission_helpers_ops import calibrate_recharge_fuel
    gen, target = int(getattr(mgr, "_standby_gen", 0) or 0), _effective_standby_target(mgr)
    host, port, _sw = target
    kv, dig_kv, analog = _poll_tcp_standby_data(mgr, host, port, lambda: not _tcp_session_busy(mgr) and not _standby_poll_stale(mgr, gen, target))
    if _standby_poll_stale(mgr, gen, target):
        return
    mgr._tcp_standby_ts = now
    _apply_standby_fuel(mgr, parse_ha_float(kv.get("FuelPercent")), lambda raw: calibrate_recharge_fuel(mgr, raw, calibrate_battery_pct))
    _apply_tcp_power_flags(mgr, kv)
    mgr.last_standby_health = build_tcp_standby_health(kv, dig_kv, analog, now, cliff_thresh_mm=cliff_thresh_mm_from_env())


def _resolve_raw_fuel(st: dict, fallback: float) -> float:
    raw_v = parse_ha_float(st.get("raw_fuel_pct"))
    return raw_v if (raw_v is not None and raw_v > 0.0) else fallback


def update_last_known_fuel(mgr, status: dict):
    """Persist calibrated and raw battery fuel percentages when live telemetry is valid."""
    st = status or {}
    fuel = float(st.get("fuel_pct") or 0.0)
    if st.get("fuel_valid") and fuel > 0.0:
        mgr.last_known_fuel_pct = round(fuel, 1)
        mgr.last_known_raw_fuel_pct = _resolve_raw_fuel(st, mgr.last_known_fuel_pct)
    return getattr(mgr, "last_known_fuel_pct", None)


def _dock_meta_ready(mgr) -> bool:
    meta = getattr(mgr, "meta", None)
    return isinstance(meta, dict) and meta.get("has_real_map") is not False


def _dock_status_idle(mgr, status: dict) -> bool:
    return not (status.get("engaged") or status.get("passive_mapping"))


def _mgr_stack_running(mgr) -> bool:
    fn = getattr(mgr, "is_running", None)
    return bool(callable(fn) and fn())


def _dock_pose_eligible(mgr, status: dict) -> bool:
    if not _dock_status_idle(mgr, status) or _standby_op_busy(mgr, check_map_lock=False) or _mgr_stack_running(mgr):
        return False
    return getattr(mgr, "stack_mode", "") not in ("mapping", "remap") and _dock_meta_ready(mgr)


def _dock_pose_needs_update(mgr, target: list) -> bool:
    from web.nav2_manager_helpers import _pose_moved_enough, is_valid_pose
    cur = getattr(mgr, "last_amcl", None)
    return (not getattr(mgr, "has_known_pose", False)) or (not is_valid_pose(cur)) or _pose_moved_enough(cur, target)


def _write_dock_pose_fields(mgr, status: dict, target: list) -> None:
    mgr.last_amcl = list(target)
    mgr.has_known_pose = True
    status["amcl"] = list(target)
    if isinstance(getattr(mgr, "latest_status", None), dict):
        mgr.latest_status["amcl"] = list(target)
    mgr._state_cache_val = None
    mgr._state_cache_ts = 0.0


def _apply_dock_pose_to_mgr(mgr, status: dict, target: list, floor_id) -> None:
    from web.nav2_manager_helpers import maybe_persist_pose
    lock = getattr(mgr, "_state_lock", None)
    if lock is not None:
        with lock:
            _write_dock_pose_fields(mgr, status, target)
    else:
        _write_dock_pose_fields(mgr, status, target)
    maybe_persist_pose(mgr, force=True, expected_floor_id=floor_id)


def _snap_dock_pose_under_sync(mgr, status: dict) -> None:
    from map_polish import compute_dock_meta
    from web.paths import active_paths
    if not _dock_pose_eligible(mgr, status):
        return
    dock = compute_dock_meta(mgr.meta)
    mgr._dock_snap_ext_pwr = 1
    if dock is None:
        return
    target = [float(dock["x"]), float(dock["y"]), float(dock["yaw"])]
    if _dock_pose_needs_update(mgr, target):
        _apply_dock_pose_to_mgr(mgr, status, target, active_paths().get("floor_id"))


def _snap_dock_pose_under_optional_sync(mgr, status: dict) -> None:
    lock = getattr(mgr, "sync_lock", None)
    if lock is None:
        _snap_dock_pose_under_sync(mgr, status)
        return
    if not lock.acquire(blocking=False):
        return
    try:
        _snap_dock_pose_under_sync(mgr, status)
    finally:
        lock.release()


def _commit_dock_pose_locked(mgr, status: dict) -> None:
    from web.routes_map import _MAPPING_OP_LOCK
    if not _MAPPING_OP_LOCK.acquire(blocking=False):
        return
    try:
        _snap_dock_pose_under_optional_sync(mgr, status)
    finally:
        _MAPPING_OP_LOCK.release()


def sync_docked_pose_on_ext_pwr(mgr, status: dict, ext_pwr, charging=None) -> None:
    """Snap to calibrated dock pose on transition onto external or charging power in standby."""
    from web.error_auto_clear import docked_from_power
    if docked_from_power(ext_pwr, charging):
        if getattr(mgr, "_dock_snap_ext_pwr", None) != 1:
            _commit_dock_pose_locked(mgr, status)
        return
    if ext_pwr == 0:
        mgr._dock_snap_ext_pwr = 0


def refresh_standby_cache(mgr) -> None:
    """Rate-limited, non-blocking standby telemetry refresh via HA Supervisor or opt-in TCP."""
    now = time.monotonic()
    if not _STANDBY_LOCK.acquire(blocking=False):
        return
    try:
        if _ha_poll_ready(mgr, now):
            _refresh_ha_locked(mgr, now)
        elif _tcp_standby_poll_due(mgr, now):
            _refresh_tcp_standby(mgr, now)
    finally:
        _STANDBY_LOCK.release()
