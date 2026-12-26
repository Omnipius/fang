# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Shared environment constants, HA Supervisor helpers, and map metadata loader."""

import json
import os

from PIL import Image

from ha_supervisor import supervisor_json, supervisor_request
from battery_cal import (  # noqa: F401
    BATT_EMPTY_RAW_PCT,
    BATT_FULL_RAW_PCT,
    _BATT_RAW_CURVE,
    _interp_curve,
    calibrate_battery_pct,
)

ROBOT_NAME = os.environ.get("NEATO_ROBOT_NAME", "Neato Nav2").strip() or "Neato Nav2"
ROBOT_HOST = os.environ.get("NEATO_HOST", "neato-vacuum.local").strip() or "neato-vacuum.local"
ROBOT_PORT = int(os.environ.get("NEATO_PORT", "9100") or "9100")
MAP_PGM = "/data/maps/map.pgm"
MAP_RAW_PGM = "/data/maps/map.raw.pgm"
MAP_DISPLAY_PGM = "/data/maps/map_display.pgm"
LIVE_ENV_PGM = "/data/maps/map_live_plan.pgm"
LIVE_ENV_YAML = "/data/maps/map_live_plan.yaml"
LIVE_ENV_DELTA = "/data/maps/live_env_delta.npy"
MAP_YAML = "/data/maps/map.yaml"
KEEPOUT_PGM = "/data/maps/keepout_mask.pgm"
KEEPOUT_YAML = "/data/maps/keepout_mask.yaml"
DRIVER_URL = "http://127.0.0.1:8098"
BRIDGE_SWITCH = os.environ.get("NEATO_BRIDGE_SWITCH", "").strip()
SUPERVISOR_TOKEN = os.environ.get("SUPERVISOR_TOKEN", "").strip()


def _turn_bridge_switch_off(logger):
    """Fail-safe turn off the ESPHome bridge switch if disengage RPC timed out."""
    if not BRIDGE_SWITCH or not SUPERVISOR_TOKEN:
        return
    try:
        supervisor_request("POST", "/core/api/services/switch/turn_off", SUPERVISOR_TOKEN, {"entity_id": BRIDGE_SWITCH}, timeout=5.0)
    except Exception as exc:
        logger.warning(f"Fail-safe bridge switch off error: {exc}")


def _ha_get_state(entity_id: str) -> str:
    """Query a Home Assistant entity state via Supervisor REST API."""
    if not SUPERVISOR_TOKEN:
        return ""
    try:
        return str(supervisor_json("GET", f"/core/api/states/{entity_id}", SUPERVISOR_TOKEN, timeout=5.0).get("state") or "")
    except Exception:
        return ""


def _bridge_entity_prefix():
    if not (BRIDGE_SWITCH.startswith("switch.") and BRIDGE_SWITCH.endswith("_nav2_bridge")):
        return ""
    return BRIDGE_SWITCH[len("switch."):-len("_nav2_bridge")]


def _ha_entity_for(domain: str, suffix: str, env_override: str = "") -> str:
    """Derive a companion HA entity ID from BRIDGE_SWITCH, with optional env override."""
    override = os.environ.get(env_override, "").strip() if env_override else ""
    if override:
        return override
    prefix = _bridge_entity_prefix() or "neato_vacuum"
    return f"{domain}.{prefix}_{suffix}"


def _ha_button_for(suffix: str) -> str:
    """Derive a Neato ESPHome button entity ID from BRIDGE_SWITCH (defaults to neato_vacuum)."""
    return _ha_entity_for("button", suffix)


def _ha_press_button(entity_id: str) -> bool:
    """Press a Home Assistant button entity via Supervisor REST API."""
    if not SUPERVISOR_TOKEN:
        return False
    try:
        status, _raw = supervisor_request("POST", "/core/api/services/button/press", SUPERVISOR_TOKEN, {"entity_id": entity_id}, timeout=5.0)
        return 200 <= status < 300
    except Exception:
        return False


def _fetch_supervisor_addon_ver() -> str:
    try:
        data = supervisor_json("GET", "/addons/self/info", SUPERVISOR_TOKEN, timeout=3.0).get("data", {})
        return str(data.get("version") or "").strip()
    except Exception:
        return ""


def _detect_addon_version() -> str:
    ver = _fetch_supervisor_addon_ver() if SUPERVISOR_TOKEN else ""
    return ver or "0.0.1-alpha.1"


ADDON_VERSION = _detect_addon_version()


def _apply_yaml_meta_line(meta: dict, ln: str):
    if ln.startswith("resolution:"):
        meta["resolution"] = float(ln.split(":", 1)[1])
    elif ln.startswith("origin:"):
        meta["origin"] = json.loads(ln.split(":", 1)[1])


def _load_yaml_meta(meta: dict):
    if not os.path.exists(MAP_YAML):
        return
    with open(MAP_YAML, "r", encoding="utf-8") as f:
        for ln in f:
            _apply_yaml_meta_line(meta, ln)


def load_map_meta() -> dict:
    meta = {"resolution": 0.05, "origin": [-4.0, -4.0, 0.0], "width": 160, "height": 160}
    _load_yaml_meta(meta)
    if os.path.exists(MAP_PGM):
        with Image.open(MAP_PGM) as im:
            meta["width"], meta["height"] = im.size
    return meta


def _default_status() -> dict:
    return {
        "engaged": False, "auto_mode": False, "busy": None, "nav_state": "standby",
        "odom": [0.0, 0.0, 0.0], "amcl": [0.0, 0.0, 0.0],
        "fuel_pct": 0.0, "raw_fuel_pct": 0.0, "fuel_valid": False,
        "ext_pwr": 0, "vext_v": 0.0, "valid_rays": 0, "lds_hz": 0.0,
        "lds_source": "unknown", "vacuum_on": False, "brush_on": False,
        "wheel_drops": False, "bumpers": {}, "last_event": "", "last_error": "",
    }
