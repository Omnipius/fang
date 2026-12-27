# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Multi-robot profiles, vacuum model calibration presets, and per-robot tunable parameters."""

import copy
from datetime import datetime, timezone
import json
import math
import os
import re
import threading

from chassis_geom import normalize_chassis_shape, normalize_wall_sensor
from kinematics_calibrator import DEFAULT_KINEMATICS, load_kinematics, save_kinematics
from kinematics_calibrator_helpers import coerce_kin_field, sync_derived_turret_dims
from web.paths import get_active_floor_id, get_data_dir

_ROBOTS_LOCK = threading.Lock()
_SAFE_SLUG_RE = re.compile(r"[^a-z0-9]+")

TUNING_SCHEMA = (
    {"key": "lane_spacing_m", "label": "Lane Spacing", "group": "planning", "type": "float", "unit": "m", "min": 0.12, "max": 0.35, "step": 0.005, "default": 0.19},
    {"key": "wall_clearance_m", "label": "Wall Clearance", "group": "planning", "type": "float", "unit": "m", "min": 0.01, "max": 0.12, "step": 0.005, "default": 0.025},
    {"key": "edge_clearance_m", "label": "Edge Pass Clearance", "group": "planning", "type": "float", "unit": "m", "min": 0.005, "max": 0.08, "step": 0.005, "default": 0.020},
    {"key": "leg_clearance_m", "label": "Chair-Leg Clearance", "group": "planning", "type": "float", "unit": "m", "min": 0.005, "max": 0.08, "step": 0.005, "default": 0.020},
    {"key": "max_linear_vel", "label": "Max Drive Speed", "group": "driving", "type": "float", "unit": "m/s", "min": 0.05, "max": 0.50, "step": 0.01, "default": 0.20},
    {"key": "max_angular_vel", "label": "Max Turn Speed", "group": "driving", "type": "float", "unit": "rad/s", "min": 0.20, "max": 2.00, "step": 0.05, "default": 0.75},
    {"key": "edge_linear_vel", "label": "Edge Follow Speed", "group": "driving", "type": "float", "unit": "m/s", "min": 0.04, "max": 0.30, "step": 0.01, "default": 0.12},
    {"key": "stop_dist_mm", "label": "Wheel Stop Buffer", "group": "driving", "type": "int", "unit": "mm", "min": 0, "max": 5, "step": 1, "default": 2},
    {"key": "suction_preset", "label": "Suction Preset", "group": "driving", "type": "select", "unit": "", "options": ["eco", "normal", "turbo"], "default": "normal"},
    {"key": "cliff_sensor_mm", "label": "Cliff Threshold", "group": "sensors", "type": "float", "unit": "mm", "min": 30.0, "max": 300.0, "step": 5.0, "default": 80.0},
    {"key": "lds_min_range_m", "label": "LiDAR Min Range", "group": "sensors", "type": "float", "unit": "m", "min": 0.05, "max": 0.50, "step": 0.01, "default": 0.16},
    {"key": "lds_max_range_m", "label": "LiDAR Max Range", "group": "sensors", "type": "float", "unit": "m", "min": 1.5, "max": 15.0, "step": 0.1, "default": 5.05},
    {"key": "brush_stall_rpm", "label": "Brush Stall RPM", "group": "sensors", "type": "int", "unit": "rpm", "min": 50, "max": 1500, "step": 25, "default": 450},
    {"key": "terrain_tilt_thresh_deg", "label": "Terrain Tilt Limit", "group": "sensors", "type": "float", "unit": "deg", "min": 2.0, "max": 12.0, "step": 0.5, "default": 3.5},
    {"key": "side_brush_enabled", "label": "Side Brush Installed", "group": "sensors", "type": "bool", "unit": "", "default": False},
)

_TUNING_BY_KEY = {s["key"]: s for s in TUNING_SCHEMA}
_BASE_TUNING = {s["key"]: s["default"] for s in TUNING_SCHEMA}

VACUUM_MODEL_PRESETS = {
    "neato_d3_d7": {
        "id": "neato_d3_d7", "label": "Neato Botvac D3-D7 (D-Shape)", "chassis_shape": "d_shape",
        "kinematics": {**DEFAULT_KINEMATICS, "chassis_shape": "d_shape", "wall_sensor": "right", "wheel_base_m": 0.2555, "d_front_x": 0.1525, "d_half_w": 0.1680, "d_rear_r": 0.1836, "corner_r": 0.018, "laser_x_offset": -0.0929, "laser_y_offset": -0.0007, "brush_width_m": 0.280, "brush_offset_x_m": 0.105},
        "tuning": {**_BASE_TUNING, "lane_spacing_m": 0.19, "side_brush_enabled": False},
    },
    "neato_d5_d7_sb": {
        "id": "neato_d5_d7_sb", "label": "Neato Botvac D5-D7 w/ Side Brush", "chassis_shape": "d_shape",
        "kinematics": {**DEFAULT_KINEMATICS, "chassis_shape": "d_shape", "wall_sensor": "right", "wheel_base_m": 0.2555, "d_front_x": 0.1525, "d_half_w": 0.1680, "d_rear_r": 0.1836, "corner_r": 0.018, "laser_x_offset": -0.0929, "laser_y_offset": -0.0007, "brush_width_m": 0.280, "brush_offset_x_m": 0.105},
        "tuning": {**_BASE_TUNING, "lane_spacing_m": 0.19, "side_brush_enabled": True},
    },
    "neato_d8_d10": {
        "id": "neato_d8_d10", "label": "Neato Botvac D8-D10 (D-Shape)", "chassis_shape": "d_shape",
        "kinematics": {**DEFAULT_KINEMATICS, "chassis_shape": "d_shape", "wall_sensor": "right", "wheel_base_m": 0.2555, "d_front_x": 0.1540, "d_half_w": 0.1680, "d_rear_r": 0.1840, "corner_r": 0.018, "laser_x_offset": -0.0920, "laser_y_offset": 0.0, "brush_width_m": 0.280, "brush_offset_x_m": 0.105},
        "tuning": {**_BASE_TUNING, "lane_spacing_m": 0.19, "side_brush_enabled": True},
    },
    "neato_xv": {
        "id": "neato_xv", "label": "Neato XV Series (D-Shape)", "chassis_shape": "d_shape",
        "kinematics": {**DEFAULT_KINEMATICS, "chassis_shape": "d_shape", "wall_sensor": "right", "wheel_base_m": 0.2480, "d_front_x": 0.1500, "d_half_w": 0.1650, "d_rear_r": 0.1800, "corner_r": 0.020, "laser_x_offset": -0.0880, "laser_y_offset": 0.0, "brush_width_m": 0.265, "brush_offset_x_m": 0.095},
        "tuning": {**_BASE_TUNING, "lane_spacing_m": 0.18, "side_brush_enabled": False},
    },
    "generic_round": {
        "id": "generic_round", "label": "Generic Round LiDAR Vacuum", "chassis_shape": "round",
        "kinematics": {**DEFAULT_KINEMATICS, "chassis_shape": "round", "wall_sensor": "none", "chassis_radius_m": 0.1750, "d_front_x": 0.1750, "d_half_w": 0.1750, "d_rear_r": 0.1750, "corner_r": 0.0, "wheel_base_m": 0.2350, "laser_x_offset": 0.0, "laser_y_offset": 0.0, "brush_width_m": 0.170, "brush_offset_x_m": 0.020},
        "tuning": {**_BASE_TUNING, "lane_spacing_m": 0.14, "side_brush_enabled": True},
    },
    "generic_rect": {
        "id": "generic_rect", "label": "Square / Rectangular Vacuum", "chassis_shape": "rect",
        "kinematics": {**DEFAULT_KINEMATICS, "chassis_shape": "rect", "wall_sensor": "right", "d_front_x": 0.1650, "d_half_w": 0.1650, "d_rear_r": 0.1650, "corner_r": 0.025, "wheel_base_m": 0.2500, "laser_x_offset": -0.0600, "laser_y_offset": 0.0, "brush_width_m": 0.260, "brush_offset_x_m": 0.090},
        "tuning": {**_BASE_TUNING, "lane_spacing_m": 0.18, "side_brush_enabled": True},
    },
    "custom": {
        "id": "custom", "label": "Custom / Manual", "chassis_shape": "d_shape",
        "kinematics": dict(DEFAULT_KINEMATICS),
        "tuning": dict(_BASE_TUNING),
    },
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _robots_path(data_dir: str = None) -> str:
    return os.path.join(data_dir or get_data_dir(), "robots.json")


def _slugify(name: str) -> str:
    return _SAFE_SLUG_RE.sub("_", (name or "").strip().lower()).strip("_") or "robot"


def _unique_id(base: str, taken: set) -> str:
    if base not in taken:
        return base
    i = 2
    while f"{base}_{i}" in taken:
        i += 1
    return f"{base}_{i}"


def _atomic_write(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fp:
        json.dump(payload, fp, indent=2)
        fp.write("\n")
    os.replace(tmp, path)


def _normalize_model_id(model: str) -> str:
    mid = str(model or "neato_d3_d7").strip().lower()
    return mid if mid in VACUUM_MODEL_PRESETS else "neato_d3_d7"


def model_preset_list() -> list:
    return [{"id": p["id"], "label": p["label"], "chassis_shape": p["chassis_shape"]} for p in VACUUM_MODEL_PRESETS.values()]


def get_model_preset(model: str) -> dict:
    return copy.deepcopy(VACUUM_MODEL_PRESETS[_normalize_model_id(model)])


def _coerce_bool_val(val, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes", "on")
    return default


def _coerce_num_spec(spec: dict, val):
    if isinstance(val, bool):
        return spec["default"]
    try:
        fv = float(val)
    except (TypeError, ValueError, OverflowError):
        return spec["default"]
    if not math.isfinite(fv):
        return spec["default"]
    clamped = max(float(spec["min"]), min(float(spec["max"]), fv))
    return int(round(clamped)) if spec["type"] == "int" else round(clamped, 4)


def _coerce_tuning_val(spec: dict, val):
    t = spec["type"]
    if t == "bool":
        return _coerce_bool_val(val, spec["default"])
    if t == "select":
        s = str(val or "").strip().lower()
        return s if s in spec["options"] else spec["default"]
    return _coerce_num_spec(spec, val)


def _overlay_raw_tuning(base: dict, raw: dict) -> None:
    for spec in TUNING_SCHEMA:
        if spec["key"] in raw:
            base[spec["key"]] = _coerce_tuning_val(spec, raw[spec["key"]])


def normalize_tuning(raw: dict | None, model: str = "neato_d3_d7") -> dict:
    base = dict(VACUUM_MODEL_PRESETS[_normalize_model_id(model)]["tuning"])
    if isinstance(raw, dict):
        _overlay_raw_tuning(base, raw)
    return base


def _copy_base_kin(base_kin: dict) -> dict:
    out = dict(DEFAULT_KINEMATICS)
    for k in DEFAULT_KINEMATICS:
        if isinstance(base_kin, dict) and k in base_kin:
            out[k] = base_kin[k]
    return out


def normalize_kin_updates(base_kin: dict, updates: dict) -> dict:
    out = _copy_base_kin(base_kin)
    for k, dv in DEFAULT_KINEMATICS.items():
        if k in updates and updates[k] is not None:
            out[k] = coerce_kin_field(k, updates[k], dv)
    out["chassis_shape"] = normalize_chassis_shape(out)
    out["wall_sensor"] = normalize_wall_sensor(out)
    return sync_derived_turret_dims(out, updates)


def _model_from_shape(kin: dict) -> str:
    sh = normalize_chassis_shape(kin)
    if sh == "round":
        return "generic_round"
    return "generic_rect" if sh == "rect" else "neato_d3_d7"


def _default_robot_from_env(data_dir: str = None) -> dict:
    name = os.environ.get("NEATO_ROBOT_NAME", "Neato Nav2").strip() or "Neato Nav2"
    host = os.environ.get("NEATO_HOST", "neato-vacuum.local").strip() or "neato-vacuum.local"
    kin = load_kinematics() if data_dir is None else dict(DEFAULT_KINEMATICS)
    model = _model_from_shape(kin)
    return {
        "id": "default", "name": name, "model": model, "host": host, "port": _safe_port(os.environ.get("NEATO_PORT"), 9100),
        "bridge_switch_entity": os.environ.get("NEATO_BRIDGE_SWITCH", "").strip(), "default_floor": get_active_floor_id(data_dir),
        "kinematics": kin, "tuning": normalize_tuning({}, model), "updated_at": _utc_now(),
    }


def _safe_port(raw, default: int = 9100) -> int:
    if isinstance(raw, bool):
        return default
    try:
        p = int(raw)
    except (TypeError, ValueError):
        return default
    return p if 1 <= p <= 65535 else default


def _valid_raw_robots(data) -> bool:
    return isinstance(data, dict) and isinstance(data.get("robots"), list) and bool(data["robots"])


def _load_raw_index(path: str):
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        return data if _valid_raw_robots(data) else None
    except (OSError, ValueError):
        return None


def _load_or_seed_locked(data_dir: str = None) -> tuple[str, dict]:
    p = _robots_path(data_dir)
    data = _load_raw_index(p)
    if data is None:
        r0 = _default_robot_from_env(data_dir)
        data = {"active_robot": r0["id"], "robots": [r0]}
        _atomic_write(p, data)
    return p, data


def _find_robot(data: dict, robot_id: str):
    return next((r for r in data["robots"] if isinstance(r, dict) and r.get("id") == robot_id), None)


def _active_robot_entry(data: dict) -> dict:
    hit = _find_robot(data, data.get("active_robot", ""))
    return hit if hit is not None else data["robots"][0]


def list_robots(data_dir: str = None) -> dict:
    """Return active robot id, all robot profiles, model presets, and tuning schema."""
    with _ROBOTS_LOCK:
        _, data = _load_or_seed_locked(data_dir)
        active = _active_robot_entry(data)
        return {
            "active_robot": active["id"],
            "robots": copy.deepcopy(data["robots"]),
            "models": model_preset_list(),
            "tuning_schema": copy.deepcopy(list(TUNING_SCHEMA)),
        }


def get_active_robot(data_dir: str = None) -> dict:
    with _ROBOTS_LOCK:
        _, data = _load_or_seed_locked(data_dir)
        return copy.deepcopy(_active_robot_entry(data))


def _validate_name(raw) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Robot name is required")
    return raw.strip()[:80]


def _validate_host(raw) -> str:
    s = str(raw or "").strip()
    if not s or len(s) > 128:
        raise ValueError("Robot host is required")
    return s


def _validate_port(raw) -> int:
    if isinstance(raw, bool):
        raise ValueError("Port must be an integer 1-65535")
    try:
        p = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("Port must be an integer 1-65535") from exc
    if not (1 <= p <= 65535):
        raise ValueError("Port must be between 1 and 65535")
    return p


def create_robot(payload: dict, data_dir: str = None) -> dict:
    name = _validate_name(payload.get("name"))
    model = _normalize_model_id(payload.get("model"))
    preset = get_model_preset(model)
    host = _validate_host(payload.get("host", "neato-vacuum.local"))
    port = _validate_port(payload.get("port", 9100))
    sw = str(payload.get("bridge_switch_entity") or "").strip()[:120]
    with _ROBOTS_LOCK:
        p, data = _load_or_seed_locked(data_dir)
        taken = {r.get("id") for r in data["robots"] if isinstance(r, dict)}
        entry = {
            "id": _unique_id(_slugify(name), taken), "name": name, "model": model,
            "host": host, "port": port, "bridge_switch_entity": sw,
            "default_floor": str(payload.get("default_floor") or get_active_floor_id(data_dir)).strip(),
            "kinematics": preset["kinematics"], "tuning": preset["tuning"], "updated_at": _utc_now(),
        }
        data["robots"].append(entry)
        _atomic_write(p, data)
        return copy.deepcopy(entry)


_META_SETTERS = {
    "name": _validate_name,
    "model": _normalize_model_id,
    "host": _validate_host,
    "port": _validate_port,
    "bridge_switch_entity": lambda v: str(v or "").strip()[:120],
}


def _apply_robot_meta_updates(r: dict, payload: dict) -> None:
    for k, fn in _META_SETTERS.items():
        if k in payload:
            r[k] = fn(payload[k])
    fl = payload.get("default_floor")
    if isinstance(fl, str) and fl.strip():
        r["default_floor"] = fl.strip()


def update_robot(robot_id: str, payload: dict, data_dir: str = None) -> dict:
    with _ROBOTS_LOCK:
        p, data = _load_or_seed_locked(data_dir)
        r = _find_robot(data, robot_id)
        if r is None:
            raise KeyError(f"Robot '{robot_id}' not found")
        _apply_robot_meta_updates(r, payload)
        r["updated_at"] = _utc_now()
        _atomic_write(p, data)
        return copy.deepcopy(r)


def _check_deletable(data: dict, robot_id: str) -> None:
    if len(data["robots"]) <= 1:
        raise RuntimeError("Cannot delete the last remaining robot")
    if data.get("active_robot") == robot_id:
        raise RuntimeError("Switch to another robot before deleting the active robot")


def delete_robot(robot_id: str, data_dir: str = None) -> dict:
    with _ROBOTS_LOCK:
        p, data = _load_or_seed_locked(data_dir)
        _check_deletable(data, robot_id)
        before = len(data["robots"])
        data["robots"] = [r for r in data["robots"] if r.get("id") != robot_id]
        if len(data["robots"]) == before:
            raise KeyError(f"Robot '{robot_id}' not found")
        _atomic_write(p, data)
        return {"deleted": robot_id}


def activate_robot(robot_id: str, data_dir: str = None, persist_kin: bool = True) -> dict:
    with _ROBOTS_LOCK:
        p, data = _load_or_seed_locked(data_dir)
        r = _find_robot(data, robot_id)
        if r is None:
            raise KeyError(f"Robot '{robot_id}' not found")
        data["active_robot"] = robot_id
        _atomic_write(p, data)
        snap = copy.deepcopy(r)
    if persist_kin:
        save_kinematics(snap.get("kinematics") or DEFAULT_KINEMATICS)
    return snap


def update_robot_tuning(robot_id: str, updates: dict, data_dir: str = None) -> dict:
    with _ROBOTS_LOCK:
        p, data = _load_or_seed_locked(data_dir)
        r = _find_robot(data, robot_id)
        if r is None:
            raise KeyError(f"Robot '{robot_id}' not found")
        merged = dict(r.get("tuning") or {})
        merged.update(updates if isinstance(updates, dict) else {})
        r["tuning"] = normalize_tuning(merged, r.get("model", "neato_d3_d7"))
        r["updated_at"] = _utc_now()
        _atomic_write(p, data)
        return copy.deepcopy(r["tuning"])


def reset_robot_tuning(robot_id: str, key: str = None, data_dir: str = None) -> dict:
    with _ROBOTS_LOCK:
        p, data = _load_or_seed_locked(data_dir)
        r = _find_robot(data, robot_id)
        if r is None:
            raise KeyError(f"Robot '{robot_id}' not found")
        defaults = get_model_preset(r.get("model", "neato_d3_d7"))["tuning"]
        if key:
            if key not in _TUNING_BY_KEY:
                raise ValueError(f"Unknown tuning key '{key}'")
            cur = normalize_tuning(r.get("tuning"), r.get("model", "neato_d3_d7"))
            cur[key] = defaults[key]
            r["tuning"] = cur
        else:
            r["tuning"] = defaults
        r["updated_at"] = _utc_now()
        _atomic_write(p, data)
        return copy.deepcopy(r["tuning"])


def sync_active_robot_kinematics(saved_kin: dict, model: str = None, data_dir: str = None) -> dict:
    with _ROBOTS_LOCK:
        p, data = _load_or_seed_locked(data_dir)
        r = _active_robot_entry(data)
        r["kinematics"] = copy.deepcopy(saved_kin)
        if model and model in VACUUM_MODEL_PRESETS:
            r["model"] = model
        r["updated_at"] = _utc_now()
        _atomic_write(p, data)
        return copy.deepcopy(r)


def apply_manual_kinematics(updates: dict, data_dir: str = None) -> dict:
    """Validate, persist, and sync manual calibration values to kinematics.json & active robot."""
    if not isinstance(updates, dict):
        raise ValueError("Calibration values object required")
    norm = normalize_kin_updates(load_kinematics(), updates)
    norm["calibrated_at"] = _utc_now()
    saved = save_kinematics(norm)
    sync_active_robot_kinematics(saved, data_dir=data_dir)
    return saved


def apply_preset_kinematics(model: str, data_dir: str = None) -> tuple[str, dict]:
    """Load a supported vacuum model preset into kinematics.json and active robot profile."""
    mid = _normalize_model_id(model)
    preset = get_model_preset(mid)
    kin = dict(preset["kinematics"])
    kin["calibrated_at"] = _utc_now()
    saved = save_kinematics(kin)
    sync_active_robot_kinematics(saved, model=mid, data_dir=data_dir)
    return mid, saved
