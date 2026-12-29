# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Multi-robot profiles, vacuum model calibration presets, and per-robot tunable parameters."""

from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import json
import os
import re
import threading

from chassis_geom import normalize_chassis_shape, normalize_wall_sensor
from kinematics_calibrator import DEFAULT_KINEMATICS, load_kinematics, save_kinematics
from kinematics_calibrator_helpers import coerce_kin_field, sync_derived_turret_dims
from robot_profiles_helpers import (
    backup_corrupt_file, build_plan_kwargs, build_robot_env, has_robots_file,
    load_kin_for_dir, overlay_raw_tuning, prepare_kin_shape_transition,
    require_model_id, save_kin_for_dir, validate_default_floor,
    validate_robot_host, validate_robot_name, validate_robot_port,
)
from robot_tuning_env import apply_backend_meta_update, normalize_robot_backend, resolve_create_robot_backend, sync_backend_on_model_change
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
    {"key": "stop_dist_mm", "label": "Wheel Stop Buffer", "group": "driving", "type": "int", "unit": "mm", "min": 0, "max": 5, "step": 1, "default": 1},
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
        "id": "neato_d8_d10", "label": "Neato Botvac D8-D10 (ROS 2 Transport)", "chassis_shape": "d_shape",
        "kinematics": {**DEFAULT_KINEMATICS, "chassis_shape": "d_shape", "wall_sensor": "right", "wheel_base_m": 0.2555, "d_front_x": 0.1540, "d_half_w": 0.1680, "d_rear_r": 0.1840, "corner_r": 0.018, "laser_x_offset": -0.0920, "laser_y_offset": 0.0, "brush_width_m": 0.280, "brush_offset_x_m": 0.105},
        "tuning": {**_BASE_TUNING, "lane_spacing_m": 0.19, "side_brush_enabled": True},
    },
    "neato_xv": {
        "id": "neato_xv", "label": "Neato XV Series (D-Shape)", "chassis_shape": "d_shape",
        "kinematics": {**DEFAULT_KINEMATICS, "chassis_shape": "d_shape", "wall_sensor": "right", "wheel_base_m": 0.2480, "d_front_x": 0.1500, "d_half_w": 0.1650, "d_rear_r": 0.1800, "corner_r": 0.020, "laser_x_offset": -0.0880, "laser_y_offset": 0.0, "brush_width_m": 0.265, "brush_offset_x_m": 0.095},
        "tuning": {**_BASE_TUNING, "lane_spacing_m": 0.18, "stop_dist_mm": 0, "side_brush_enabled": False},
    },
    "generic_round": {
        "id": "generic_round", "label": "Generic Round LiDAR Vacuum", "chassis_shape": "round",
        "kinematics": {**DEFAULT_KINEMATICS, "chassis_shape": "round", "wall_sensor": "none", "chassis_radius_m": 0.1750, "d_front_x": 0.1750, "d_half_w": 0.1750, "d_rear_r": 0.1750, "corner_r": 0.0, "wheel_base_m": 0.2350, "laser_x_offset": 0.0, "laser_y_offset": 0.0, "lds_lat_offset_m": 0.0, "brush_width_m": 0.170, "brush_offset_x_m": 0.020, "blind_sectors_deg": []},
        "tuning": {**_BASE_TUNING, "lane_spacing_m": 0.14, "side_brush_enabled": True},
    },
    "generic_rect": {
        "id": "generic_rect", "label": "Square / Rectangular Vacuum", "chassis_shape": "rect",
        "kinematics": {**DEFAULT_KINEMATICS, "chassis_shape": "rect", "wall_sensor": "right", "d_front_x": 0.1650, "d_half_w": 0.1650, "d_rear_r": 0.1650, "corner_r": 0.025, "wheel_base_m": 0.2500, "laser_x_offset": -0.0600, "laser_y_offset": 0.0, "lds_lat_offset_m": 0.0, "brush_width_m": 0.260, "brush_offset_x_m": 0.090, "blind_sectors_deg": []},
        "tuning": {**_BASE_TUNING, "lane_spacing_m": 0.18, "side_brush_enabled": True},
    },
    "custom": {
        "id": "custom", "label": "Custom / Manual", "chassis_shape": "d_shape",
        "kinematics": {**DEFAULT_KINEMATICS, "lds_lat_offset_m": 0.0, "blind_sectors_deg": []},
        "tuning": dict(_BASE_TUNING),
    },
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _robots_path(data_dir: str = None) -> str:
    return os.path.join(data_dir or get_data_dir(), "robots.json")


@contextmanager
def _robots_guard(data_dir: str = None):
    from web.file_lock import interprocess_file_lock
    with _ROBOTS_LOCK, interprocess_file_lock(_robots_path(data_dir) + ".lock"):
        yield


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
    from web.atomic_io import atomic_write_text
    atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def _normalize_model_id(model: str) -> str:
    mid = str(model or "neato_d3_d7").strip().lower()
    return mid if mid in VACUUM_MODEL_PRESETS else "neato_d3_d7"


def model_preset_list() -> list:
    return [{"id": p["id"], "label": p["label"], "chassis_shape": p["chassis_shape"]} for p in VACUUM_MODEL_PRESETS.values()]


def get_model_preset(model: str) -> dict:
    return copy.deepcopy(VACUUM_MODEL_PRESETS[_normalize_model_id(model)])


def normalize_tuning(raw: dict | None, model: str = "neato_d3_d7") -> dict:
    base = dict(VACUUM_MODEL_PRESETS[_normalize_model_id(model)]["tuning"])
    if isinstance(raw, dict):
        overlay_raw_tuning(base, raw, TUNING_SCHEMA)
    return base


def _copy_base_kin(base_kin: dict) -> dict:
    out = dict(DEFAULT_KINEMATICS)
    for k in DEFAULT_KINEMATICS:
        if isinstance(base_kin, dict) and k in base_kin:
            out[k] = base_kin[k]
    return out


def normalize_kin_updates(base_kin: dict, updates: dict) -> dict:
    from robot_profiles_helpers import apply_valid_kin_update
    out = _copy_base_kin(base_kin)
    prev_shape = normalize_chassis_shape(out)
    for k, dv in DEFAULT_KINEMATICS.items():
        if k in updates: apply_valid_kin_update(out, k, updates[k], dv)
    out["chassis_shape"] = normalize_chassis_shape(out)
    out["wall_sensor"] = normalize_wall_sensor(out)
    raw_for_offsets = prepare_kin_shape_transition(out, prev_shape, updates, base_kin=base_kin)
    return sync_derived_turret_dims(out, raw_for_offsets)


def _model_from_shape(kin: dict) -> str:
    sh = normalize_chassis_shape(kin)
    if sh == "round":
        return "generic_round"
    return "generic_rect" if sh == "rect" else "neato_d3_d7"


def _default_robot_from_env(data_dir: str = None) -> dict:
    name = os.environ.get("NEATO_ROBOT_NAME", "CordySweeps").strip() or "CordySweeps"
    host = os.environ.get("NEATO_HOST", "neato-vacuum.local").strip() or "neato-vacuum.local"
    kin = load_kin_for_dir(load_kinematics, data_dir)
    model = _model_from_shape(kin)
    return {
        "id": "default", "name": name, "model": model, "robot_backend": normalize_robot_backend(None, model), "host": host, "port": _safe_port(os.environ.get("NEATO_PORT"), 9100),
        "bridge_switch_entity": os.environ.get("NEATO_BRIDGE_SWITCH", "").strip(), "default_floor": get_active_floor_id(data_dir),
        "kinematics": kin, "tuning": normalize_tuning(__import__("robot_tuning_env").env_tuning_overrides(), model), "updated_at": _utc_now(),
    }


def _safe_port(raw, default: int = 9100) -> int:
    if isinstance(raw, bool):
        return default
    try:
        p = int(raw)
    except (TypeError, ValueError):
        return default
    return p if 1 <= p <= 65535 else default


def _valid_robot_entry(r) -> bool:
    return isinstance(r, dict) and isinstance(r.get("id"), str) and bool(r.get("id").strip())


def _valid_raw_robots(data) -> bool:
    robots = data.get("robots") if isinstance(data, dict) else None
    return isinstance(robots, list) and bool(robots) and all(_valid_robot_entry(r) for r in robots)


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
    if not os.path.exists(p):
        r0 = _default_robot_from_env(data_dir)
        data = {"active_robot": r0["id"], "robots": [r0]}
        _atomic_write(p, data)
        return p, data
    data = _load_raw_index(p)
    if data is None:
        bak = backup_corrupt_file(p)
        detail = f"backed up to {os.path.basename(bak)}" if bak else "backup failed"
        raise RuntimeError(f"robots.json is corrupt or unreadable ({detail}); refusing to overwrite")
    return p, data


def _normalized_robot_snap(r: dict, environ=None) -> dict:
    snap = copy.deepcopy(r); snap["robot_backend"] = normalize_robot_backend(snap.get("robot_backend"), snap.get("model", ""), environ=environ)
    snap["tuning"] = normalize_tuning(snap.get("tuning"), snap.get("model", "neato_d3_d7"))
    return snap


def model_tuning_defaults(model: str = "neato_d3_d7") -> dict:
    """Return model-specific default tuning values."""
    return copy.deepcopy(get_model_preset(model)["tuning"])


def list_robots(data_dir: str = None) -> dict:
    """Return active robot id, all robot profiles, model presets, and tuning schema."""
    with _robots_guard(data_dir):
        _, data = _load_or_seed_locked(data_dir)
        return {"active_robot": _active_robot_entry(data)["id"], "robots": [_normalized_robot_snap(r) for r in data["robots"]], "models": model_preset_list(), "tuning_schema": copy.deepcopy(list(TUNING_SCHEMA))}
def get_active_robot(data_dir: str = None, environ=None) -> dict:
    with _robots_guard(data_dir): return _normalized_robot_snap(_active_robot_entry(_load_or_seed_locked(data_dir)[1]), environ=environ)
def active_robot_env(data_dir: str = None) -> dict:
    """Return env var overrides for the active robot profile (empty if no robots.json)."""
    return build_robot_env(get_active_robot(data_dir)) if has_robots_file(data_dir) else {}


def active_plan_kwargs(kin: dict = None, lane_override=None, data_dir: str = None) -> dict:
    """Return plan_coverage kwargs converting active robot margin tunings to radii."""
    eff_kin = load_kinematics() if kin is None else kin
    tuning = get_active_robot(data_dir).get("tuning") or {} if has_robots_file(data_dir) else {}
    return build_plan_kwargs(tuning, eff_kin, lane_override=lane_override)


def _find_robot(data: dict, robot_id: str):
    return next((r for r in data["robots"] if isinstance(r, dict) and r.get("id") == robot_id), None)


def _active_robot_entry(data: dict) -> dict:
    hit = _find_robot(data, data.get("active_robot", ""))
    return hit if hit is not None else data["robots"][0]


_validate_name = validate_robot_name
_validate_host = validate_robot_host
_validate_port = validate_robot_port


def _opt_default_floor(payload: dict, data_dir: str = None) -> str:
    raw = payload.get("default_floor")
    fl = validate_default_floor(raw, data_dir) if raw is not None else ""
    return fl or get_active_floor_id(data_dir)


def _require_model_id(model) -> str:
    return require_model_id(model, VACUUM_MODEL_PRESETS)


def create_robot(payload: dict, data_dir: str = None) -> dict:
    from battery_cal import validate_battery_profile
    name, model = _validate_name(payload.get("name")), _require_model_id(payload.get("model"))
    preset, host, port = get_model_preset(model), _validate_host(payload.get("host", "neato-vacuum.local")), _validate_port(payload.get("port", 9100))
    sw, bp, default_floor = str(payload.get("bridge_switch_entity") or "").strip()[:120], validate_battery_profile(payload.get("battery_profile")), _opt_default_floor(payload, data_dir)
    with _robots_guard(data_dir):
        p, data = _load_or_seed_locked(data_dir)
        taken = {r.get("id") for r in data["robots"] if isinstance(r, dict)}
        entry = {"id": _unique_id(_slugify(name), taken), "name": name, "model": model, "robot_backend": resolve_create_robot_backend(payload, model), "host": host, "port": port, "bridge_switch_entity": sw, "default_floor": default_floor, "kinematics": preset["kinematics"], "tuning": preset["tuning"], "updated_at": _utc_now()}
        if bp: entry["battery_profile"] = bp
        data["robots"].append(entry); _atomic_write(p, data); return _normalized_robot_snap(entry)


_META_SETTERS = {"name": _validate_name, "model": _require_model_id, "host": _validate_host, "port": _validate_port, "bridge_switch_entity": lambda v: str(v or "").strip()[:120]}


def _apply_floor_meta_update(r: dict, payload: dict, data_dir: str = None) -> None:
    if "default_floor" not in payload:
        return
    fl = validate_default_floor(payload.get("default_floor"), data_dir)
    if fl:
        r["default_floor"] = fl


def _apply_robot_meta_updates(r: dict, payload: dict, data_dir: str = None) -> bool:
    prev_model = r.get("model")
    for k, fn in _META_SETTERS.items():
        if k in payload:
            r[k] = fn(payload[k])
    _apply_floor_meta_update(r, payload, data_dir)
    apply_backend_meta_update(r, payload)
    return _sync_model_preset_on_change(r, prev_model, payload)


def _sync_model_preset_on_change(r: dict, prev_model: str, payload: dict) -> bool:
    new_model = r.get("model")
    if new_model == prev_model or new_model == "custom" or payload.get("sync_preset") is False:
        return False
    preset = get_model_preset(new_model)
    r["kinematics"], r["tuning"] = preset["kinematics"], preset["tuning"]
    sync_backend_on_model_change(r, prev_model, new_model, payload)
    return True


def validate_robot_update(robot_id: str, payload: dict, data_dir: str = None) -> None:
    from robot_profiles_helpers import validate_robot_update_in_store
    validate_robot_update_in_store(_robots_guard(data_dir), _load_or_seed_locked, _find_robot, _apply_robot_meta_updates, robot_id, payload, data_dir)


def update_robot(robot_id: str, payload: dict, data_dir: str = None) -> dict:
    with _robots_guard(data_dir):
        p, data = _load_or_seed_locked(data_dir)
        r = _find_robot(data, robot_id)
        if r is None:
            raise KeyError(f"Robot '{robot_id}' not found")
        model_synced = _apply_robot_meta_updates(r, payload, data_dir)
        r["updated_at"] = _utc_now()
        if model_synced and _active_robot_entry(data).get("id") == robot_id:
            from robot_profiles_helpers import write_robots_and_kinematics
            write_robots_and_kinematics(_atomic_write, save_kinematics, p, data, r["kinematics"], data_dir)
        else: _atomic_write(p, data)
        return _normalized_robot_snap(r)


def _check_deletable(data: dict, robot_id: str) -> None:
    if len(data["robots"]) <= 1: raise RuntimeError("Cannot delete the last remaining robot")
    if _active_robot_entry(data).get("id") == robot_id: raise RuntimeError("Switch to another robot before deleting the active robot")


def delete_robot(robot_id: str, data_dir: str = None) -> dict:
    with _robots_guard(data_dir):
        p, data = _load_or_seed_locked(data_dir)
        _check_deletable(data, robot_id)
        before = len(data["robots"])
        data["robots"] = [r for r in data["robots"] if r.get("id") != robot_id]
        if len(data["robots"]) == before: raise KeyError(f"Robot '{robot_id}' not found")
        _atomic_write(p, data)
        return {"deleted": robot_id}


def activate_robot(robot_id: str, data_dir: str = None, persist_kin: bool = True) -> dict:
    with _robots_guard(data_dir):
        p, data = _load_or_seed_locked(data_dir)
        r = _find_robot(data, robot_id)
        if r is None: raise KeyError(f"Robot '{robot_id}' not found")
        data["active_robot"] = robot_id
        if persist_kin:
            from robot_profiles_helpers import write_robots_and_kinematics
            write_robots_and_kinematics(_atomic_write, save_kinematics, p, data, r.get("kinematics") or DEFAULT_KINEMATICS, data_dir)
        else: _atomic_write(p, data)
        return _normalized_robot_snap(r)


def update_robot_tuning(robot_id: str, updates: dict, data_dir: str = None) -> dict:
    with _robots_guard(data_dir):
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
    with _robots_guard(data_dir):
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
    with _robots_guard(data_dir):
        p, data = _load_or_seed_locked(data_dir)
        r = _active_robot_entry(data)
        r["kinematics"] = copy.deepcopy(saved_kin)
        if model and model in VACUUM_MODEL_PRESETS:
            r["model"] = model
        r["updated_at"] = _utc_now()
        _atomic_write(p, data)
        return copy.deepcopy(r)


def _save_and_sync_locked(p: str, data: dict, kin: dict, model: str = None, tuning: dict = None, data_dir: str = None) -> dict:
    from robot_profiles_helpers import write_robots_and_kinematics
    r = _active_robot_entry(data)
    prev_model = r.get("model", "")
    r["kinematics"], r["updated_at"] = copy.deepcopy(kin), _utc_now()
    if model and model in VACUUM_MODEL_PRESETS: r["model"] = model; sync_backend_on_model_change(r, prev_model, model, {})
    if isinstance(tuning, dict): r["tuning"] = copy.deepcopy(tuning)
    saved = write_robots_and_kinematics(_atomic_write, save_kinematics, p, data, kin, data_dir)
    r["kinematics"] = copy.deepcopy(saved)
    return saved


def robot_exists(robot_id: str, data_dir: str = None) -> bool:
    with _robots_guard(data_dir): return _find_robot(_load_or_seed_locked(data_dir)[1], robot_id) is not None
def is_active_robot_id(robot_id: str, data_dir: str = None) -> bool:
    with _robots_guard(data_dir): return _active_robot_entry(_load_or_seed_locked(data_dir)[1]).get("id") == robot_id


def apply_manual_kinematics(updates: dict, data_dir: str = None) -> dict:
    """Validate, persist, and sync manual calibration values to kinematics.json & active robot."""
    if not isinstance(updates, dict):
        raise ValueError("Calibration values object required")
    with _robots_guard(data_dir):
        p, data = _load_or_seed_locked(data_dir)
        norm = normalize_kin_updates(load_kin_for_dir(load_kinematics, data_dir), updates)
        norm["calibrated_at"] = _utc_now()
        return _save_and_sync_locked(p, data, norm, data_dir=data_dir)


def apply_preset_kinematics(model: str, data_dir: str = None) -> tuple[str, dict]:
    """Load a supported vacuum model preset (kinematics + tuning) into kinematics.json and active robot."""
    mid = _require_model_id(model)
    preset = get_model_preset(mid)
    with _robots_guard(data_dir):
        p, data = _load_or_seed_locked(data_dir)
        kin = dict(preset["kinematics"])
        kin["calibrated_at"] = _utc_now()
        saved = _save_and_sync_locked(p, data, kin, model=mid, tuning=preset["tuning"], data_dir=data_dir)
        return mid, saved


def reset_active_robot_kinematics_to_model(data_dir: str = None) -> tuple[str, dict]:
    """Reset kinematics.json and active robot profile to the active robot's model preset."""
    with _robots_guard(data_dir):
        p, data = _load_or_seed_locked(data_dir)
        mid = _normalize_model_id(_active_robot_entry(data).get("model", "neato_d3_d7"))
        kin = dict(get_model_preset(mid)["kinematics"])
        kin["calibrated_at"] = _utc_now()
        saved = _save_and_sync_locked(p, data, kin, data_dir=data_dir)
        return mid, saved


def _rewrite_deleted_floor_entries(robots: list, deleted_fid: str, fallback_fid: str) -> bool:
    changed = False
    for entry in robots:
        if isinstance(entry, dict) and entry.get("default_floor") == deleted_fid:
            entry["default_floor"], entry["updated_at"], changed = fallback_fid, _utc_now(), True
    return changed
def _load_robots_readonly(path: str):
    try:
        with open(path, "r", encoding="utf-8") as fp: data = json.load(fp)
    except (OSError, ValueError): return None
    return data if isinstance(data, dict) and isinstance(data.get("robots"), list) else None
def clear_deleted_floor_refs(deleted_fid: str, fallback_fid: str, data_dir: str = None) -> int:
    """Re-point any robot profiles whose default_floor references a deleted floor."""
    if not has_robots_file(data_dir): return 0
    with _robots_guard(data_dir):
        p = _robots_path(data_dir); data = _load_robots_readonly(p)
        if data is None:
            import logging; logging.getLogger("robot_profiles").warning("Skipping deleted-floor ref cleanup: %s is corrupt or unreadable", p); return 0
        if not _rewrite_deleted_floor_entries(data["robots"], deleted_fid, fallback_fid): return 0
        try: _atomic_write(p, data); return 1
        except OSError as exc:
            import logging; logging.getLogger("robot_profiles").warning("Failed updating %s after deleting floor %s: %s", p, deleted_fid, exc); return 0
