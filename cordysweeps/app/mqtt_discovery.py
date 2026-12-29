# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Home Assistant MQTT Discovery payload builders and persisted topic registry."""

import json
import os

_VACUUM_STATE_MAP = {
    "cleaning": "cleaning",
    "navigating": "cleaning",
    "paused": "paused",
    "docked": "docked",
    "returning": "returning",
    "error": "error",
}


def device_block(prefix: str, robot_name: str, sw_version: str) -> dict:
    return {
        "identifiers": [prefix],
        "name": robot_name,
        "manufacturer": "CordySweeps",
        "model": "CordySweeps ROS 2 + Nav2",
        "sw_version": sw_version,
    }


def _base_cfg(prefix: str, avail: list, device: dict, oid: str, name, domain: str) -> dict:
    return {
        "has_entity_name": True,
        "name": name,
        "default_entity_id": f"{domain}.{prefix}_{oid}" if oid else f"{domain}.{prefix}",
        "unique_id": f"{prefix}_{oid}" if oid else f"{prefix}_vacuum",
        "availability": avail,
        "device": device,
    }


def _add_core_entities(desired: dict, prefix: str, avail: list, device: dict):
    vac = _base_cfg(prefix, avail, device, "", None, "vacuum")
    vac.update({
        "schema": "state",
        "state_topic": f"{prefix}/vacuum_state",
        "command_topic": f"{prefix}/cmd/vacuum",
        "set_fan_speed_topic": f"{prefix}/cmd/fan_speed",
        "fan_speed_list": ["eco", "normal", "turbo"],
        "supported_features": ["start", "stop", "pause", "return_home", "fan_speed"],
    })
    desired[f"homeassistant/vacuum/{prefix}/vacuum/config"] = vac

    state_cfg = _base_cfg(prefix, avail, device, "state", "State", "sensor")
    state_cfg.update({
        "state_topic": f"{prefix}/state",
        "value_template": "{{ value_json.state }}",
        "json_attributes_topic": f"{prefix}/state",
        "icon": "mdi:robot-vacuum",
    })
    desired[f"homeassistant/sensor/{prefix}/state/config"] = state_cfg

    batt_cfg = _base_cfg(prefix, avail, device, "battery", "Battery", "sensor")
    batt_cfg.update({
        "device_class": "battery",
        "unit_of_measurement": "%",
        "state_class": "measurement",
        "state_topic": f"{prefix}/state",
        "value_template": "{% if value_json.fuel_valid %}{{ value_json.fuel_pct }}{% elif value_json.last_known_fuel_pct is not none %}{{ value_json.last_known_fuel_pct }}{% else %}{{ none }}{% endif %}",
    })
    desired[f"homeassistant/sensor/{prefix}/battery/config"] = batt_cfg


def _add_binary_sensors(desired: dict, prefix: str, avail: list, device: dict):
    docked = _base_cfg(prefix, avail, device, "docked", "Docked", "binary_sensor")
    docked.update({
        "device_class": "plug",
        "state_topic": f"{prefix}/state",
        "value_template": "{% if value_json.ext_pwr is not none %}{{ 'ON' if value_json.ext_pwr == 1 else 'OFF' }}{% elif value_json.charging_active in [1, true] %}ON{% else %}{{ none }}{% endif %}",
        "payload_on": "ON",
        "payload_off": "OFF",
    })
    desired[f"homeassistant/binary_sensor/{prefix}/docked/config"] = docked

    err = _base_cfg(prefix, avail, device, "error", "Fault", "binary_sensor")
    err.update({
        "device_class": "problem",
        "entity_category": "diagnostic",
        "state_topic": f"{prefix}/state",
        "value_template": "{{ 'ON' if value_json.error_code else 'OFF' }}",
        "payload_on": "ON",
        "payload_off": "OFF",
    })
    desired[f"homeassistant/binary_sensor/{prefix}/error/config"] = err


import re


_VALID_MQTT_ZID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _zone_id_bad(zid: str) -> bool:
    return (not zid) or zid in (".", "..") or not _VALID_MQTT_ZID_RE.match(zid)


def _safe_zone_id(z) -> str:
    zid = str(z.get("id") or "").strip() if isinstance(z, dict) else ""
    return "" if _zone_id_bad(zid) else zid


def _zone_id_and_name(z):
    zid = _safe_zone_id(z)
    if not zid:
        return None, None
    return zid, str(z.get("name") or "").strip() or zid


def _unique_btn_oid(base: str, used: set) -> str:
    cand, n = base, 2
    while cand in used:
        cand = f"{base}_{n}"
        n += 1
    used.add(cand)
    return cand


def _add_clean_zone_button(desired: dict, prefix: str, avail: list, device: dict, z, used_oids: set = None):
    zid, zname = _zone_id_and_name(z)
    if not zid:
        return
    base_oid = "clean_zone_all" if zid.lower() == "all" else f"clean_{zid}"
    oid = _unique_btn_oid(base_oid, used_oids) if used_oids is not None else base_oid
    cfg = _base_cfg(prefix, avail, device, oid, f"Clean {zname}", "button")
    cfg.update({"command_topic": f"{prefix}/cmd/clean/{zid}", "icon": "mdi:robot-vacuum-variant"})
    desired[f"homeassistant/button/{prefix}/{oid}/config"] = cfg


def _dict_list(container, key: str) -> list:
    raw = container.get(key) if isinstance(container, dict) else None
    return raw if isinstance(raw, list) else []


def _emit_zone_btns(desired: dict, prefix: str, avail: list, device: dict, cz_items: list, match_all: bool, used_oids: set):
    for z in cz_items:
        is_all = (_safe_zone_id(z) or "").lower() == "all"
        if is_all == match_all:
            _add_clean_zone_button(desired, prefix, avail, device, z, used_oids)


def _add_zone_buttons(desired: dict, prefix: str, avail: list, device: dict, zones: dict, used_oids: set):
    cz_items = _dict_list(zones, "cleaning_zones")
    _emit_zone_btns(desired, prefix, avail, device, cz_items, False, used_oids)
    _emit_zone_btns(desired, prefix, avail, device, cz_items, True, used_oids)


def _add_buttons(desired: dict, prefix: str, avail: list, device: dict, zones: dict):
    used_oids = set()
    for oid, name, icon, cmd, cat in (
        ("clean_all", "Clean All Zones", "mdi:broom", f"{prefix}/cmd/clean_all", None),
        ("stop", "Stop", "mdi:stop-circle-outline", f"{prefix}/cmd/stop", None),
        ("dock", "Return to Dock", "mdi:home-import-outline", f"{prefix}/cmd/dock", None),
        ("clear_error", "Clear Error", "mdi:alert-remove-outline", f"{prefix}/cmd/clear_error", "diagnostic"),
    ):
        used_oids.add(oid)
        cfg = _base_cfg(prefix, avail, device, oid, name, "button")
        cfg.update({"command_topic": cmd, "icon": icon})
        if cat:
            cfg["entity_category"] = cat
        desired[f"homeassistant/button/{prefix}/{oid}/config"] = cfg
    _add_zone_buttons(desired, prefix, avail, device, zones, used_oids)


def _add_one_zone_switch(desired: dict, prefix: str, avail: list, device: dict, z, kind: str, label: str, icon: str, seen_zids: set = None):
    zid, zname = _zone_id_and_name(z)
    if not zid or (seen_zids is not None and zid in seen_zids):
        return
    if seen_zids is not None:
        seen_zids.add(zid)
    cfg = _base_cfg(prefix, avail, device, f"{kind}_{zid}", f"{label}: {zname}", "switch")
    cfg.update({
        "command_topic": f"{prefix}/cmd/{kind}/{zid}",
        "state_topic": f"{prefix}/{kind}/{zid}/state",
        "payload_on": "ON", "payload_off": "OFF",
        "state_on": "ON", "state_off": "OFF",
        "icon": icon,
    })
    desired[f"homeassistant/switch/{prefix}/{kind}_{zid}/config"] = cfg


def _add_zone_switches(desired: dict, prefix: str, avail: list, device: dict, items: list, kind: str, label: str, icon: str):
    seen_zids = set()
    for z in (items if isinstance(items, list) else []):
        _add_one_zone_switch(desired, prefix, avail, device, z, kind, label, icon, seen_zids)


def floor_option_label(f) -> str:
    if not isinstance(f, dict):
        return ""
    return str(f.get("name") or "").strip() or str(f.get("id") or "").strip()


_floor_option_label = floor_option_label


def _add_floor_select(desired: dict, prefix: str, avail: list, device: dict, floors: list):
    raw_opts = [lbl for f in (floors if isinstance(floors, list) else []) if (lbl := _floor_option_label(f))]
    options = list(dict.fromkeys(raw_opts))
    if not options:
        return
    cfg = _base_cfg(prefix, avail, device, "floor", "Floor", "select")
    cfg.update({
        "command_topic": f"{prefix}/cmd/floor",
        "state_topic": f"{prefix}/state",
        "value_template": "{{ value_json.active_floor_name }}",
        "options": options,
        "icon": "mdi:layers-outline",
    })
    desired[f"homeassistant/select/{prefix}/floor/config"] = cfg


def build_discovery_map(prefix: str, robot_name: str, sw_version: str, zones: dict, floors: list = None) -> dict:
    """Build complete Home Assistant MQTT Discovery topic->payload map."""
    device = device_block(prefix, robot_name, sw_version)
    avail = [{"topic": f"{prefix}/availability"}]
    desired = {}
    _add_core_entities(desired, prefix, avail, device)
    _add_binary_sensors(desired, prefix, avail, device)
    _add_buttons(desired, prefix, avail, device, zones)
    _add_floor_select(desired, prefix, avail, device, floors)
    _add_zone_switches(desired, prefix, avail, device, _dict_list(zones, "keepout_zones"), "keepout", "Keep-Out", "mdi:cancel")
    _add_zone_switches(desired, prefix, avail, device, _dict_list(zones, "brush_off_zones"), "brush_off", "Brush-Off", "mdi:brush-off")
    return desired


def build_vacuum_state_payload(state: dict) -> dict:
    """Build HA MQTT state-schema payload for the native vacuum entity."""
    raw = str((state or {}).get("state") or "idle").strip().lower()
    return {
        "state": _VACUUM_STATE_MAP.get(raw, "idle"),
        "fan_speed": str((state or {}).get("suction_preset") or "normal").strip().lower(),
    }


def load_persisted_topics(path: str) -> set:
    """Load previously published discovery topics from JSON (empty set if missing/corrupt)."""
    if not path or not os.path.isfile(path):
        return set()
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return set(data) if isinstance(data, list) else set()
    except Exception:
        return set()


def save_persisted_topics(path: str, topics: set) -> None:
    """Persist published discovery topics atomically so stale broker configs purge on restart."""
    if not path:
        return
    try:
        parent = os.path.dirname(path)
        if parent and not os.path.isdir(parent):
            return
        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(sorted(topics), f)
        os.replace(tmp, path)
    except Exception:
        pass
