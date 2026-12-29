# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Shared environment constants, HA Supervisor helpers, and map metadata loader."""

import json
import os
import re
import threading
import time

from PIL import Image

from ha_supervisor import supervisor_json, supervisor_request
from map_yaml import is_placeholder_map, normalize_ros_map, parse_map_yaml
from web.paths import active_paths
from battery_cal import (  # noqa: F401
    BATT_EMPTY_RAW_PCT,
    BATT_FULL_RAW_PCT,
    _BATT_RAW_CURVE,
    _interp_curve,
    calibrate_battery_pct,
)

def _env_port(name: str, default: int) -> int:
    try:
        port = int(os.environ.get(name, "").strip() or str(default))
    except (ValueError, TypeError):
        return default
    return port if 1 <= port <= 65535 else default


ROBOT_NAME = os.environ.get("NEATO_ROBOT_NAME", "CordySweeps").strip() or "CordySweeps"
ROBOT_HOST = os.environ.get("NEATO_HOST", "neato-vacuum.local").strip() or "neato-vacuum.local"
ROBOT_PORT = _env_port("NEATO_PORT", 9100)
_ACTIVE_PATHS = active_paths()
MAP_PGM = _ACTIVE_PATHS["map_pgm"]
MAP_RAW_PGM = _ACTIVE_PATHS["map_raw_pgm"]
MAP_DISPLAY_PGM = _ACTIVE_PATHS["map_display_pgm"]
LIVE_ENV_PGM = _ACTIVE_PATHS["live_env_pgm"]
LIVE_ENV_YAML = _ACTIVE_PATHS["live_env_yaml"]
LIVE_ENV_DELTA = _ACTIVE_PATHS["live_env_delta"]
MAP_YAML = _ACTIVE_PATHS["map_yaml"]
KEEPOUT_PGM = _ACTIVE_PATHS["keepout_pgm"]
KEEPOUT_YAML = _ACTIVE_PATHS["keepout_yaml"]
DRIVER_PORT = _env_port("NEATO_DRIVER_PORT", 8098)
WEB_PORT = _env_port("NEATO_WEB_PORT", 8099)
DRIVER_URL = f"http://127.0.0.1:{DRIVER_PORT}"
def _env_bridge_switch() -> str:
    from robot_tuning_env import normalize_robot_backend
    if normalize_robot_backend(os.environ.get("NEATO_ROBOT_BACKEND")) == "ros2_cmd_vel":
        return ""
    return os.environ.get("NEATO_BRIDGE_SWITCH", "").strip()


BRIDGE_SWITCH = _env_bridge_switch()
SUPERVISOR_TOKEN = os.environ.get("SUPERVISOR_TOKEN", "").strip()


def default_suction_preset() -> str:
    raw = os.environ.get("NEATO_SUCTION_PRESET", "normal").strip().lower()
    return raw if raw in ("eco", "normal", "turbo") else "normal"


def _store_corrupt_bridge_override(ov_h):
    from robot_tuning_env import active_robot_backend_state
    return (ov_h or "", "") if active_robot_backend_state()[1] else None


def _resolved_bridge_target(mgr=None) -> tuple:
    from robot_profiles_helpers import active_target_override
    ov_h, _ov_p, ov_sw = active_target_override(mgr)
    if ov_sw is None and (bad := _store_corrupt_bridge_override(ov_h)) is not None:
        return bad
    return (ov_h or ROBOT_HOST), (BRIDGE_SWITCH if ov_sw is None else ov_sw)


def _is_ros2_target_backend(mgr=None) -> bool:
    if getattr(mgr, "_robot_target_synced", False):
        bk = getattr(mgr, "robot_backend", "")
        if bk in ("esp32_bridge", "ros2_cmd_vel"):
            return bk == "ros2_cmd_vel"
    from web.standby_helpers import _is_ros2_cmd_vel_backend
    return _is_ros2_cmd_vel_backend(mgr)


def _http_switch_off_opt_in(host: str, mgr=None) -> bool:
    if _is_ros2_target_backend(mgr):
        return True
    from kinematics_calibrator_helpers import esphome_http_switch, esphome_http_switch_enabled
    return bool(esphome_http_switch(host, "turn_off")) if esphome_http_switch_enabled() else True


def _unsynced_corrupt_bridge(mgr) -> bool:
    from robot_profiles_helpers import active_target_override
    ov_h, _ov_p, ov_sw = active_target_override(mgr)
    return ov_sw is None and _store_corrupt_bridge_override(ov_h) is not None


def _bridge_switch_off_prereq(logger, mgr):
    if _is_ros2_target_backend(mgr):
        return True
    if _unsynced_corrupt_bridge(mgr):
        logger.warning("Fail-safe bridge switch off blocked: robots.json is corrupt or unreadable")
        return False
    return None


def _turn_bridge_switch_off(logger, mgr=None) -> bool:
    """Fail-safe turn off the ESPHome bridge switch if disengage RPC timed out."""
    prereq = _bridge_switch_off_prereq(logger, mgr)
    if prereq is not None:
        return prereq
    host, sw = _resolved_bridge_target(mgr)
    if not sw or not SUPERVISOR_TOKEN:
        return _http_switch_off_opt_in(host, mgr=mgr)
    try:
        supervisor_request("POST", "/core/api/services/switch/turn_off", SUPERVISOR_TOKEN, {"entity_id": sw}, timeout=5.0)
        return True
    except Exception as exc:
        logger.warning(f"Fail-safe bridge switch off error: {exc}")
        return False


def _ha_get_state(entity_id: str) -> str:
    """Query a Home Assistant entity state via Supervisor REST API."""
    if not (SUPERVISOR_TOKEN and entity_id):
        return ""
    try:
        return str(supervisor_json("GET", f"/core/api/states/{entity_id}", SUPERVISOR_TOKEN, timeout=5.0).get("state") or "")
    except Exception:
        return ""


def _bridge_entity_prefix(bridge_switch: str = None):
    sw = BRIDGE_SWITCH if bridge_switch is None else str(bridge_switch or "").strip()
    if not (sw.startswith("switch.") and sw.endswith("_nav2_bridge")):
        return ""
    return sw[len("switch."):-len("_nav2_bridge")]


_HA_DEV_ENTITIES_CACHE = {"anchor": "", "ts": 0.0, "entities": []}
_HA_DEV_CACHE_LOCK = threading.Lock()
_ENTITY_ID_RE = re.compile(r"^[a-z_]+\.[a-z0-9_]+\Z")


def _cache_entry_for(anchor_entity: str):
    entry = _HA_DEV_ENTITIES_CACHE.get(anchor_entity)
    return entry if isinstance(entry, dict) else None


def _cache_fresh_for(anchor_entity: str, now: float) -> bool:
    entry = _cache_entry_for(anchor_entity)
    if entry is None:
        return False
    ts = float(entry.get("ts") or 0.0)
    ttl = 300.0 if entry.get("entities") else 45.0
    return ts > 0.0 and (now - ts) < ttl


def _fetch_device_entities_raw(anchor_entity: str) -> list:
    tpl = {"template": f"{{{{ device_entities(device_id('{anchor_entity}')) | tojson }}}}"}
    _st, raw = supervisor_request("POST", "/core/api/template", SUPERVISOR_TOKEN, tpl, timeout=5.0)
    parsed = json.loads(raw) if raw else []
    return [str(e) for e in parsed if isinstance(e, str)] if isinstance(parsed, list) else []


def _anchor_ready(anchor_entity: str) -> bool:
    return bool(SUPERVISOR_TOKEN and _ENTITY_ID_RE.fullmatch(anchor_entity or ""))


def _ha_device_entities(anchor_entity: str) -> list:
    now = time.monotonic()
    with _HA_DEV_CACHE_LOCK:
        if _cache_fresh_for(anchor_entity, now):
            return list(_HA_DEV_ENTITIES_CACHE[anchor_entity]["entities"])
    if not _anchor_ready(anchor_entity):
        return []
    try:
        ents = _fetch_device_entities_raw(anchor_entity)
    except Exception:
        ents = []
    with _HA_DEV_CACHE_LOCK:
        _HA_DEV_ENTITIES_CACHE[anchor_entity] = {"ts": now, "entities": ents}
    return list(ents)


def _exact_sibling(ents: list, domain: str, suffix: str, bridge_switch: str = None) -> str:
    pfx = _bridge_entity_prefix(bridge_switch)
    exact = f"{domain}.{pfx}_{suffix}" if pfx else ""
    return exact if (exact and exact in ents) else ""


def _suffix_match(e: str, pfx: str, sfx: str) -> bool:
    return e.startswith(pfx) and e.endswith(sfx)


def _pick_best_sibling(ents: list, domain: str, suffix: str, bridge_switch: str = None) -> str:
    exact = _exact_sibling(ents, domain, suffix, bridge_switch)
    if exact:
        return exact
    pfx, sfx = f"{domain}.", f"_{suffix}"
    cands = sorted((e for e in ents if _suffix_match(e, pfx, sfx)), key=len)
    return cands[0] if cands else ""


def _match_sibling_entity(domain: str, suffix: str, bridge_switch: str = None) -> str:
    sw = BRIDGE_SWITCH if bridge_switch is None else str(bridge_switch or "").strip()
    if not (sw and SUPERVISOR_TOKEN):
        return ""
    return _pick_best_sibling(_ha_device_entities(sw), domain, suffix, sw)


def _fallback_entity_id(domain: str, suffix: str, bridge_switch: str = None) -> str:
    pfx = _bridge_entity_prefix(bridge_switch)
    if not pfx:
        return ""
    return f"{domain}.{pfx}_{suffix}"


def _ha_entity_for(domain: str, suffix: str, env_override: str = "", bridge_switch: str = None) -> str:
    """Derive a companion HA entity ID from env override, device sibling, or bridge_switch prefix."""
    override = os.environ.get(env_override, "").strip() if env_override else ""
    if override:
        return override
    return _match_sibling_entity(domain, suffix, bridge_switch) or _fallback_entity_id(domain, suffix, bridge_switch)


def _ha_button_for(suffix: str, bridge_switch: str = None) -> str:
    """Derive a Neato ESPHome button entity ID from bridge_switch (defaults to BRIDGE_SWITCH)."""
    return _ha_entity_for("button", suffix, bridge_switch=bridge_switch)


def _ha_press_button(entity_id: str) -> bool:
    """Press a Home Assistant button entity via Supervisor REST API."""
    if not (SUPERVISOR_TOKEN and entity_id):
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


def _read_config_yaml_version() -> str:
    env_ver = os.environ.get("NEATO_ADDON_VERSION", "").strip()
    if env_ver:
        return env_ver
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "config.yaml"))
    if not os.path.isfile(base):
        return ""
    with open(base, "r", encoding="utf-8") as fp:
        return _extract_version_line(fp)


def _extract_version_line(fp) -> str:
    for line in fp:
        if line.startswith("version:"):
            return line.split(":", 1)[1].strip().strip('"').strip("'")
    return ""


def _detect_addon_version() -> str:
    ver = _fetch_supervisor_addon_ver() if SUPERVISOR_TOKEN else ""
    return ver or _read_config_yaml_version() or "0.0.1-dev"


ADDON_VERSION = _detect_addon_version()


def load_map_meta(yaml_path: str = None, pgm_path: str = None) -> dict:
    ap = active_paths()
    yp = yaml_path or ap["map_yaml"]
    pp = pgm_path or ap["map_pgm"]
    normalize_ros_map(pp, yp)
    meta = parse_map_yaml(yp)
    meta["width"], meta["height"] = 160, 160
    if os.path.exists(pp):
        with Image.open(pp) as im:
            meta["width"], meta["height"] = im.size
    meta["has_real_map"] = not is_placeholder_map(pp, yp)
    return meta


def status_hazard_active(s: dict) -> bool:
    return bool(s and (s.get("wheel_drops") or s.get("cliff_active")))


def _default_status() -> dict:
    return {
        "engaged": False, "auto_mode": False, "busy": None, "nav_state": "standby",
        "odom": [0.0, 0.0, 0.0], "amcl": [0.0, 0.0, 0.0],
        "fuel_pct": 0.0, "raw_fuel_pct": 0.0, "fuel_valid": False,
        "ext_pwr": 0, "charging_active": False, "vext_v": 0.0, "valid_rays": 0, "lds_hz": 0.0,
        "lds_source": "unknown", "vacuum_on": False, "brush_on": False,
        "wheel_drops": False, "cliff_active": False, "bumpers": {}, "last_event": "", "last_error": "",
    }
