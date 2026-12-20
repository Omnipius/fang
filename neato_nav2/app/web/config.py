# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Shared environment constants, HA Supervisor helpers, and map metadata loader."""

import json
import os
import urllib.request

from PIL import Image

ROBOT_NAME = os.environ.get("NEATO_ROBOT_NAME", "Neato Nav2").strip() or "Neato Nav2"
ROBOT_HOST = os.environ.get("NEATO_HOST", "192.168.1.100").strip() or "192.168.1.100"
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
BATT_EMPTY_RAW_PCT = float(os.environ.get("NEATO_BATT_EMPTY_RAW_PCT", "28.0"))
BATT_FULL_RAW_PCT = float(os.environ.get("NEATO_BATT_FULL_RAW_PCT", "100.0"))


def calibrate_battery_pct(
    raw_pct: float,
    empty_raw: float = BATT_EMPTY_RAW_PCT,
    full_raw: float = BATT_FULL_RAW_PCT,
) -> float:
    """Rescale raw Neato FuelPercent to 0-100% using observed shutdown cutoff."""
    span = max(1.0, float(full_raw) - float(empty_raw))
    return round(max(0.0, min(100.0, ((float(raw_pct) - float(empty_raw)) / span) * 100.0)), 1)


def _turn_bridge_switch_off(logger):
    """Fail-safe turn off the ESPHome bridge switch if disengage RPC timed out."""
    if not BRIDGE_SWITCH or not SUPERVISOR_TOKEN:
        return
    try:
        req = urllib.request.Request(
            "http://supervisor/core/api/services/switch/turn_off",
            data=json.dumps({"entity_id": BRIDGE_SWITCH}).encode(),
            headers={"Authorization": f"Bearer {SUPERVISOR_TOKEN}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as r:
            r.read()
    except Exception as exc:
        logger.warning(f"Fail-safe bridge switch off error: {exc}")


def _ha_get_state(entity_id: str) -> str:
    """Query a Home Assistant entity state via Supervisor REST API."""
    if not SUPERVISOR_TOKEN:
        return ""
    try:
        req = urllib.request.Request(
            f"http://supervisor/core/api/states/{entity_id}",
            headers={"Authorization": f"Bearer {SUPERVISOR_TOKEN}"},
        )
        with urllib.request.urlopen(req, timeout=5.0) as r:
            return str(json.loads(r.read().decode("utf-8")).get("state") or "")
    except Exception:
        return ""


def _ha_press_button(entity_id: str):
    """Press a Home Assistant button entity via Supervisor REST API."""
    if not SUPERVISOR_TOKEN:
        return
    try:
        req = urllib.request.Request(
            "http://supervisor/core/api/services/button/press",
            data=json.dumps({"entity_id": entity_id}).encode(),
            headers={"Authorization": f"Bearer {SUPERVISOR_TOKEN}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as r:
            r.read()
    except Exception:
        pass


def _detect_addon_version() -> str:
    if SUPERVISOR_TOKEN:
        try:
            req = urllib.request.Request(
                "http://supervisor/addons/self/info",
                headers={"Authorization": f"Bearer {SUPERVISOR_TOKEN}"},
            )
            with urllib.request.urlopen(req, timeout=3.0) as r:
                data = json.loads(r.read().decode("utf-8")).get("data", {})
            ver = str(data.get("version") or "").strip()
            if ver:
                return ver
        except Exception:
            pass
    return "0.0.1-alpha.1"


ADDON_VERSION = _detect_addon_version()


def load_map_meta() -> dict:
    meta = {"resolution": 0.05, "origin": [-4.0, -4.0, 0.0], "width": 160, "height": 160}
    if os.path.exists(MAP_YAML):
        with open(MAP_YAML, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("resolution:"):
                    meta["resolution"] = float(ln.split(":", 1)[1])
                elif ln.startswith("origin:"):
                    meta["origin"] = json.loads(ln.split(":", 1)[1])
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
