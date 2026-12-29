#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""On-Demand Nav2 Ingress Web UI & Mission Runner entrypoint (delegates to web/ and static/)."""

import atexit
import logging
import time  # noqa: F401 - re-exported for test clock patching

from aiohttp import web

from kinematics_calibrator import KinematicsCalibrator
from mqtt_bridge import MqttBridge
from web.cleaned_tracker import CleanedAreaTracker  # noqa: F401
from web.config import (  # noqa: F401
    ADDON_VERSION,
    BATT_EMPTY_RAW_PCT,
    BATT_FULL_RAW_PCT,
    BRIDGE_SWITCH,
    DRIVER_URL,
    KEEPOUT_PGM,
    KEEPOUT_YAML,
    LIVE_ENV_DELTA,
    LIVE_ENV_PGM,
    LIVE_ENV_YAML,
    MAP_DISPLAY_PGM,
    MAP_PGM,
    MAP_RAW_PGM,
    MAP_YAML,
    ROBOT_HOST,
    ROBOT_NAME,
    ROBOT_PORT,
    SUPERVISOR_TOKEN,
    WEB_PORT,
    calibrate_battery_pct,
    load_map_meta,
)
from web.mission_runner import CleanMissionRunner
from web.nav2_manager import Nav2Manager
from web.paths import ensure_floors_migrated
from web.routes_control import (
    build_mqtt_state,
    clear_all_errors,
    make_mqtt_handlers,
    register_control_routes,
    start_idle_watchdog,
)
from web.routes_floors import register_floor_routes
from web.routes_map import register_map_routes
from web.routes_zones import register_zone_routes

logging.basicConfig(level=logging.INFO, format="[%(name)s] %(levelname)s: %(message)s")


async def _shutdown_manager(mgr):
    mgr.stop_stack()
    if mgr.mqtt_bridge:
        mgr.mqtt_bridge.stop()


def _toggle_brush_off_mqtt(mgr, bid: str, val):
    from web.routes_map import _MAPPING_OP_LOCK
    if not _MAPPING_OP_LOCK.acquire(blocking=False):
        mgr.get_logger().warning(f"Ignoring MQTT brush-off toggle for '{bid}': mapping operation in progress")
        return
    try:
        mgr.zones_mgr.toggle_brush_off(bid, val)
        from web.routes_zones import bump_zones_version
        bump_zones_version(mgr)
        if mgr.mqtt_bridge:
            mgr.mqtt_bridge.publish_discovery()
            mgr.mqtt_bridge.publish_state()
    finally:
        _MAPPING_OP_LOCK.release()


def _persist_mqtt_suction(mgr, clean: str) -> None:
    try:
        from robot_profiles import get_active_robot, update_robot_tuning
        from robot_profiles_helpers import has_robots_file
        if has_robots_file():
            update_robot_tuning(get_active_robot()["id"], {"suction_preset": clean})
    except Exception as exc:
        mgr.get_logger().warning(f"Persist MQTT suction preset error: {exc}")


def _push_mqtt_suction(mgr, clean: str) -> None:
    if not mgr.is_running():
        return
    try:
        mgr.call_driver("POST", "/internal/suction_preset", {"preset": clean}, timeout=8.0)
    except Exception as exc:
        mgr.get_logger().warning(f"MQTT suction preset error: {exc}")


def _set_suction_preset_mqtt(mgr, preset: str):
    clean = str(preset or "").strip().lower()
    if clean not in ("eco", "normal", "turbo"):
        mgr.get_logger().warning(f"Ignoring invalid MQTT suction preset: {preset!r}")
        return
    mgr.suction_preset = clean
    _persist_mqtt_suction(mgr, clean)
    _push_mqtt_suction(mgr, clean)
    if mgr.mqtt_bridge:
        mgr.mqtt_bridge.publish_state()


def _floor_matches_want(f, want: str) -> bool:
    from mqtt_discovery import floor_option_label
    if not isinstance(f, dict) or not (isinstance(f.get("id"), str) and f["id"].strip()):
        return False
    return floor_option_label(f).lower() == want or f["id"].strip().lower() == want


def _is_valid_floor_item(f) -> bool:
    return isinstance(f, dict) and isinstance(f.get("id"), str) and bool(f["id"].strip())


def _first_floor_by(valid: list, key_fn, want: str):
    return next((f["id"] for f in valid if key_fn(f).lower() == want), None)


def _match_floor_choice(floors: list, choice: str) -> str:
    from mqtt_discovery import floor_option_label
    want = choice.strip().lower()
    valid = [f for f in floors if _is_valid_floor_item(f)]
    by_label = _first_floor_by(valid, floor_option_label, want)
    return by_label if by_label is not None else (_first_floor_by(valid, lambda f: f["id"].strip(), want) or choice)


def _select_floor_mqtt(mgr, mission, choice: str):
    from web.routes_floors import activate_floor_sync
    floors = _list_floors_safe(mgr.get_logger())
    if not floors:
        return
    fid = _match_floor_choice(floors, choice)
    body, code = activate_floor_sync(mgr, mission, fid)
    if code != 200:
        mgr.get_logger().warning(f"MQTT floor switch rejected ({choice}): {body.get('error')}")


def _list_floors_safe(logger) -> list:
    from web.paths import list_floors
    try:
        return list_floors().get("floors", [])
    except (RuntimeError, OSError) as exc:
        logger.warning(f"MQTT floor list skipped (floors.json error): {exc}")
        return []


def create_app():
    ensure_floors_migrated()
    meta = load_map_meta()
    mgr = Nav2Manager(meta)
    mission = CleanMissionRunner(mgr)
    calibrator = KinematicsCalibrator(ROBOT_HOST, ROBOT_PORT, BRIDGE_SWITCH, SUPERVISOR_TOKEN, logger=mgr.get_logger())
    mgr.calibrator = calibrator
    calibrator.mgr = mgr
    try:
        from robot_profiles import get_active_robot
        from robot_profiles_helpers import has_robots_file
        from web.routes_robots import _sync_active_mgr_fields
        if has_robots_file():
            _sync_active_mgr_fields(mgr, calibrator, get_active_robot())
    except Exception as exc:
        mgr.get_logger().warning(f"Active robot startup sync skipped: {exc}")
    atexit.register(mgr.stop_stack)

    on_toggle_keepout, on_stop, on_dock = make_mqtt_handlers(mgr, mission)
    mgr.mqtt_bridge = MqttBridge(
        mgr.zones_mgr,
        on_clean_all=lambda: mission.start(None, True, True, True),
        on_clean_zone=lambda zid: mission.start([zid], True, True, True),
        on_clean_zones=lambda zids, vac=True, br=True, dock=True: mission.start(zids, vac, br, dock),
        on_stop=on_stop,
        on_dock=on_dock,
        on_toggle_keepout=on_toggle_keepout,
        get_state_fn=lambda: build_mqtt_state(mgr, mission),
        logger=mgr.get_logger(),
        sw_version=ADDON_VERSION,
        on_clear_error=lambda: clear_all_errors(mgr, mission),
        on_pause=mission.pause,
        on_resume=mission.resume,
        on_toggle_brush_off=lambda bid, val: _toggle_brush_off_mqtt(mgr, bid, val),
        on_suction_preset=lambda preset: _set_suction_preset_mqtt(mgr, preset),
        on_select_floor=lambda choice: _select_floor_mqtt(mgr, mission, choice),
        get_floors_fn=lambda: _list_floors_safe(mgr.get_logger()),
        robot_name=getattr(mgr, "robot_name", None),
    )
    start_idle_watchdog(mgr, mission)

    app = web.Application()
    app.on_shutdown.append(lambda _app: _shutdown_manager(mgr))
    register_control_routes(app, mgr, mission, calibrator)
    register_floor_routes(app, mgr, mission)
    register_map_routes(app, mgr, mission)
    register_zone_routes(app, mgr, mission)
    from web.routes_robots import register_robot_routes
    register_robot_routes(app, mgr, mission, calibrator)
    return app


def main():
    web.run_app(create_app(), host="0.0.0.0", port=WEB_PORT, handle_signals=True)


if __name__ == "__main__":
    main()
