# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure validation, env-override, plan-kwargs, and corrupt-file helpers for robot_profiles."""

import math
import os
import re
import shutil
import time

from chassis_geom import chassis_half_w_m, normalize_chassis_shape

_FLOOR_SLUG_RE = re.compile(r"^[a-z0-9_-]{1,64}$")
_BAD_HOST_CHARS = (" ", "\t", "\r", "\n", "://", "/", "@", "?", "#")


def coerce_bool_val(val, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes", "on")
    return default


def coerce_num_spec(spec: dict, val):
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


def coerce_tuning_val(spec: dict, val):
    t = spec["type"]
    if t == "bool":
        return coerce_bool_val(val, spec["default"])
    if t == "select":
        s = str(val or "").strip().lower()
        return s if s in spec["options"] else spec["default"]
    return coerce_num_spec(spec, val)


def overlay_raw_tuning(base: dict, raw: dict, schema: tuple) -> None:
    for spec in schema:
        if spec["key"] in raw:
            base[spec["key"]] = coerce_tuning_val(spec, raw[spec["key"]])


def has_robots_file(data_dir: str = None) -> bool:
    from web.paths import get_data_dir
    return os.path.isfile(os.path.join(data_dir or get_data_dir(), "robots.json"))


def validate_robot_name(raw) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Robot name is required")
    return raw.strip()[:80]


def _has_bad_host_chars(s: str) -> bool:
    return any(tok in s for tok in _BAD_HOST_CHARS) or any(ord(ch) < 32 for ch in s)


def validate_robot_host(raw) -> str:
    if not isinstance(raw, str):
        raise ValueError("Robot host must be a string")
    s = raw.strip()
    if not s or len(s) > 128:
        raise ValueError("Robot host is required")
    if _has_bad_host_chars(s):
        raise ValueError("Robot host contains invalid characters")
    return s


def validate_robot_port(raw) -> int:
    if isinstance(raw, bool):
        raise ValueError("Port must be an integer 1-65535")
    try:
        p = int(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Port must be an integer 1-65535") from exc
    if not (1 <= p <= 65535):
        raise ValueError("Port must be between 1 and 65535")
    return p


def _floor_id_in_index(fid: str, data_dir: str = None) -> bool:
    from web.paths import list_floors
    return any(isinstance(f, dict) and f.get("id") == fid for f in (list_floors(data_dir).get("floors") or []))


def _check_known_floor(s: str, data_dir: str = None) -> None:
    from web.paths import has_floors_index
    if has_floors_index(data_dir) and not _floor_id_in_index(s, data_dir):
        raise ValueError(f"Unknown default_floor '{s}'")


def validate_default_floor(raw, data_dir: str = None) -> str:
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise ValueError("default_floor must be a string")
    s = raw.strip()
    if not s:
        return ""
    if not _FLOOR_SLUG_RE.match(s):
        raise ValueError(f"Invalid default_floor '{s}'")
    _check_known_floor(s, data_dir)
    return s


def _file_sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        h.update(fp.read())
    return h.hexdigest()


def _is_matching_backup(parent: str, name: str, prefix: str, target_digest: str) -> bool:
    if not name.startswith(prefix):
        return False
    cand = os.path.join(parent, name)
    return os.path.isfile(cand) and _file_sha256(cand) == target_digest


def _matching_corrupt_backup(path: str) -> str:
    parent, prefix = os.path.dirname(path) or ".", f"{os.path.basename(path)}.corrupt."
    try:
        digest = _file_sha256(path)
        for name in sorted(os.listdir(parent)):
            if _is_matching_backup(parent, name, prefix, digest):
                return os.path.join(parent, name)
    except OSError:
        pass
    return ""


def _next_corrupt_bak_path(path: str) -> str:
    base = f"{path}.corrupt.{int(time.time())}"
    if not os.path.exists(base):
        return base
    seq = 1
    while os.path.exists(f"{base}.{seq}"):
        seq += 1
    return f"{base}.{seq}"


def backup_corrupt_file(path: str) -> str:
    if not os.path.isfile(path):
        return ""
    existing = _matching_corrupt_backup(path)
    if existing:
        return existing
    bak = _next_corrupt_bak_path(path)
    try:
        shutil.copy2(path, bak)
        return bak
    except OSError:
        return ""


def _tuning_env_map(t: dict) -> dict:
    return {
        "NEATO_MAX_LIN": str(t.get("max_linear_vel", 0.20)),
        "NEATO_MAX_ANG": str(t.get("max_angular_vel", 0.75)),
        "NEATO_EDGE_LIN": str(t.get("edge_linear_vel", 0.12)),
        "NEATO_WALL_CLEARANCE_M": str(t.get("wall_clearance_m", 0.025)),
        "NEATO_STOP_DIST_MM": str(int(t.get("stop_dist_mm", 1))),
        "NEATO_SUCTION_PRESET": str(t.get("suction_preset", "normal")),
        "NEATO_CLIFF_THRESH_MM": str(t.get("cliff_sensor_mm", 80.0)),
        "NEATO_LDS_MIN_RANGE_M": str(t.get("lds_min_range_m", 0.16)),
        "NEATO_LDS_MAX_RANGE_M": str(t.get("lds_max_range_m", 5.05)),
        "NEATO_BRUSH_STALL_RPM": str(int(t.get("brush_stall_rpm", 450))),
        "NEATO_TERRAIN_TILT_DEG": str(t.get("terrain_tilt_thresh_deg", 3.5)),
        "NEATO_SIDE_BRUSH_ENABLED": "true" if t.get("side_brush_enabled") else "false",
    }


def _str_or(d: dict, key: str, default: str = "") -> str: return str(d.get(key) or default)


def _base_robot_env(robot: dict) -> dict:
    from robot_tuning_env import normalize_robot_backend
    bk = normalize_robot_backend(robot.get("robot_backend"), robot.get("model", ""))
    return {
        "NEATO_ROBOT_NAME": _str_or(robot, "name", "CordySweeps"),
        "NEATO_HOST": _str_or(robot, "host", "neato-vacuum.local"),
        "NEATO_PORT": str(safe_robot_port(robot.get("port"), 9100)),
        "NEATO_BRIDGE_SWITCH": "" if bk == "ros2_cmd_vel" else _str_or(robot, "bridge_switch_entity", ""),
        "NEATO_ROBOT_BACKEND": bk,
        "NEATO_CHASSIS_SHAPE": normalize_chassis_shape(robot.get("kinematics") or {}),
    }


def build_robot_env(robot: dict) -> dict:
    """Build subprocess environment overrides for an active robot profile."""
    from battery_cal import battery_profile_for_robot
    if not isinstance(robot, dict): return {}
    env = {**_base_robot_env(robot), **_tuning_env_map(robot.get("tuning") or {})}
    is_ros2 = env.get("NEATO_ROBOT_BACKEND") == "ros2_cmd_vel"
    if (bprof := battery_profile_for_robot(robot, is_ros2)):
        env["NEATO_BATT_PROFILE"] = bprof
        if is_ros2: env["NEATO_ROS2_BATT_PROFILE"] = bprof
    return env


def build_plan_kwargs(tuning: dict, kin: dict, lane_override=None) -> dict:
    """Convert additive margin tuning values into center-to-obstacle radii for plan_coverage."""
    t, hw = tuning or {}, chassis_half_w_m(kin or {})
    lane = float(lane_override) if lane_override is not None else float(t.get("lane_spacing_m", 0.19))
    return {"lane_spacing_m": round(lane, 4), "wall_clearance_m": round(hw + float(t.get("wall_clearance_m", 0.025)), 4), "edge_clearance_m": round(hw + float(t.get("edge_clearance_m", 0.020)), 4), "leg_clearance_m": round(hw + float(t.get("leg_clearance_m", 0.020)), 4)}


def apply_env_shape_sensor_defaults(out: dict) -> None:
    """Zero Neato-specific LDS offsets and blind sectors for env-configured round/rect robots."""
    from robot_tuning_env import apply_env_shape_defaults
    apply_env_shape_defaults(out, os.environ.get("NEATO_CHASSIS_SHAPE", "").strip().lower())


def _shape_lat_default(shape: str, raw: dict):
    if shape in ("round", "rect"):
        return 0.0
    rs = raw.get("chassis_shape")
    return 0.0135 if (isinstance(rs, str) and rs.strip().lower() == "d_shape") else None


def _explicit_d_shape(out: dict, raw: dict) -> bool:
    rs = raw.get("chassis_shape")
    return out.get("chassis_shape") == "d_shape" and isinstance(rs, str) and rs.strip().lower() == "d_shape"


def _restore_dshape_blind_sectors(out: dict, raw: dict) -> None:
    if _is_valid_list_kin_val("blind_sectors_deg", raw.get("blind_sectors_deg")):
        return
    if out.get("chassis_shape") in ("round", "rect"):
        out["blind_sectors_deg"] = []
    elif _explicit_d_shape(out, raw) and out.get("blind_sectors_deg") == []:
        out["blind_sectors_deg"] = [[248, 258], [294, 302]]


VALID_CHASSIS_SHAPES = frozenset(("d_shape", "round", "rect", "square", "rectangle"))


def _is_valid_enum_kin_val(k: str, val) -> bool:
    if k == "chassis_shape":
        return isinstance(val, str) and val.strip().lower() in VALID_CHASSIS_SHAPES
    return k != "wall_sensor" or (isinstance(val, str) and val.strip().lower() in ("right", "left", "none"))


def _is_valid_list_kin_val(k: str, val) -> bool:
    from kinematics_calibrator_helpers import _clean_blind_pairs
    if not isinstance(val, list):
        return False
    return k != "blind_sectors_deg" or len(val) == 0 or len(_clean_blind_pairs(val)) == len(val)


def is_valid_kin_update_val(k: str, val, default_val) -> bool:
    from kinematics_calibrator_helpers import coerce_float
    if val is None or not _is_valid_enum_kin_val(k, val):
        return False
    if isinstance(default_val, float):
        return coerce_float(val, None) is not None
    return _is_valid_list_kin_val(k, val) if isinstance(default_val, list) else True


def apply_valid_kin_update(out: dict, k: str, val, default_val) -> None:
    from kinematics_calibrator_helpers import coerce_kin_field
    if is_valid_kin_update_val(k, val, default_val):
        out[k] = coerce_kin_field(k, val, default_val)


def sync_unset_shape_lat_offset(out: dict, raw) -> None:
    """Default omitted lds_lat_offset_m and d_shape blind sectors instead of leaking env overrides."""
    from kinematics_calibrator_helpers import coerce_float
    if not isinstance(raw, dict):
        return
    if coerce_float(raw.get("lds_lat_offset_m"), None) is None:
        val = _shape_lat_default(out.get("chassis_shape"), raw)
        if val is not None:
            out["lds_lat_offset_m"] = val
    _restore_dshape_blind_sectors(out, raw)


def _transition_blind_sectors(out: dict, prev_shape: str, new_shape: str):
    if new_shape == "d_shape":
        return [[248, 258], [294, 302]]
    return [] if prev_shape == "d_shape" else out.get("blind_sectors_deg", [])


def _reset_transition_lat_and_blind(out: dict, prev_shape: str, new_shape: str, updates: dict) -> None:
    from kinematics_calibrator_helpers import coerce_float
    if coerce_float(updates.get("lds_lat_offset_m"), None) is None:
        out["lds_lat_offset_m"] = 0.0135 if new_shape == "d_shape" else 0.0
    if not _is_valid_list_kin_val("blind_sectors_deg", updates.get("blind_sectors_deg")):
        out["blind_sectors_deg"] = _transition_blind_sectors(out, prev_shape, new_shape)


def _sync_same_shape_round_radius(out: dict, shape: str, updates: dict) -> None:
    from kinematics_calibrator_helpers import coerce_float
    if shape == "round" and coerce_float(updates.get("d_half_w"), None) is not None and coerce_float(updates.get("chassis_radius_m"), None) is None:
        out["chassis_radius_m"] = out["d_half_w"]


def _preserve_non_d_blind(out: dict, prev_shape: str, new_shape: str, updates: dict, base_kin) -> dict:
    if "d_shape" in (prev_shape, new_shape) or not isinstance(base_kin, dict): return updates
    keep = _is_valid_list_kin_val("blind_sectors_deg", base_kin.get("blind_sectors_deg")) and not _is_valid_list_kin_val("blind_sectors_deg", updates.get("blind_sectors_deg"))
    return {**updates, "blind_sectors_deg": out["blind_sectors_deg"]} if keep else updates
def _same_shape_raw(out: dict, base_kin, updates: dict) -> dict:
    if not isinstance(base_kin, dict): return out
    from kinematics_calibrator import DEFAULT_KINEMATICS
    return {**base_kin, **{k: v for k, v in updates.items() if k in DEFAULT_KINEMATICS and is_valid_kin_update_val(k, v, DEFAULT_KINEMATICS[k])}}
def prepare_kin_shape_transition(out: dict, prev_shape: str, updates: dict, base_kin: dict = None) -> dict:
    """Clear stale shape-specific dimensions and Neato offsets when changing chassis shape."""
    from kinematics_calibrator_helpers import coerce_float
    new_shape = out["chassis_shape"]
    if new_shape == prev_shape: _sync_same_shape_round_radius(out, new_shape, updates); return _same_shape_raw(out, base_kin, updates)
    if prev_shape == "round" and coerce_float(updates.get("corner_r"), None) is None: out["corner_r"] = 0.025 if new_shape == "rect" else 0.018
    _reset_transition_lat_and_blind(out, prev_shape, new_shape, updates)
    return _preserve_non_d_blind(out, prev_shape, new_shape, updates, base_kin)


def _mgr_synced_target(mgr):
    if mgr is None or not getattr(mgr, "_robot_target_synced", False):
        return None
    from robot_tuning_env import normalize_robot_backend
    sw = "" if normalize_robot_backend(getattr(mgr, "robot_backend", "")) == "ros2_cmd_vel" else getattr(mgr, "bridge_switch_entity", None)
    return (getattr(mgr, "robot_host", None), getattr(mgr, "robot_port", None), sw)


def _profile_target(data_dir: str = None) -> tuple:
    try:
        from robot_profiles import get_active_robot
        from robot_tuning_env import normalize_robot_backend
        r = get_active_robot(data_dir)
        sw = "" if normalize_robot_backend(r.get("robot_backend"), r.get("model", "")) == "ros2_cmd_vel" else str(r.get("bridge_switch_entity") or "")
        return r.get("host"), safe_robot_port(r.get("port"), 9100), sw
    except Exception:
        return (None, None, None)


def active_target_override(mgr=None, data_dir: str = None) -> tuple:
    """Return (host, port, bridge_switch) from mgr/active profile, or (None, None, None) if unconfigured."""
    synced = _mgr_synced_target(mgr)
    if synced is not None:
        return synced
    return _profile_target(data_dir) if has_robots_file(data_dir) else (None, None, None)


def _multi_robot_non_default(info: dict) -> bool:
    return str(info.get("active_robot") or "default") != "default"


def is_non_default_active_robot(data_dir: str = None) -> bool:
    if not has_robots_file(data_dir):
        return False
    try:
        from robot_profiles import list_robots
        return _multi_robot_non_default(list_robots(data_dir))
    except Exception:
        return True


def require_model_id(model, presets: dict) -> str:
    raw = "" if model is None else str(model).strip().lower()
    if not raw:
        return "neato_d3_d7"
    if raw not in presets:
        raise ValueError(f"Unknown vacuum model preset '{raw}'")
    return raw


def load_kin_for_dir(load_fn, data_dir: str = None) -> dict:
    return load_fn() if data_dir is None else load_fn(path=os.path.join(data_dir, "kinematics.json"))


def save_kin_for_dir(save_fn, kin: dict, data_dir: str = None) -> dict:
    if data_dir is None:
        return save_fn(kin)
    return save_fn(kin, path=os.path.join(data_dir, "kinematics.json"), mirror_path="")


def _kin_file_paths(data_dir: str = None) -> list:
    if data_dir is not None:
        return [os.path.join(data_dir, "kinematics.json")]
    from kinematics_calibrator_helpers import resolved_kin_paths
    prim, mirror = resolved_kin_paths(None, None)
    return [p for p in (prim, mirror) if p]


def snapshot_kin_files(data_dir: str = None) -> list:
    snaps = []
    for p in _kin_file_paths(data_dir):
        if os.path.isfile(p):
            with open(p, "rb") as fp:
                snaps.append((p, True, fp.read()))
        else:
            snaps.append((p, False, None))
    return snaps


def restore_kin_files(snaps: list) -> None:
    from web.atomic_io import atomic_write_bytes, rm_quiet
    for p, existed, raw in snaps:
        try:
            atomic_write_bytes(p, raw) if existed else rm_quiet(p)
        except OSError:
            pass


def write_robots_and_kinematics(atomic_write_fn, save_kin_fn, robots_path: str, data: dict, kin: dict, data_dir: str = None) -> dict:
    """Save kinematics.json (and HA mirror) and robots.json together, rolling back on write failure."""
    snaps = snapshot_kin_files(data_dir)
    saved = save_kin_for_dir(save_kin_fn, kin, data_dir)
    try:
        atomic_write_fn(robots_path, data)
    except Exception:
        restore_kin_files(snaps)
        raise
    return saved


def safe_robot_port(raw, default: int = 9100) -> int:
    """Coerce a stored robot port value safely without crashing on corrupt entries."""
    if isinstance(raw, bool):
        return default
    try:
        p = int(raw)
    except (TypeError, ValueError, OverflowError):
        return default
    return p if 1 <= p <= 65535 else default


_ROBOT_VAL_NORMALIZERS = {
    "port": lambda v, _m: safe_robot_port(v, -1),
    "robot_backend": lambda v, m: __import__("robot_tuning_env").normalize_robot_backend(v, m),
    "model": lambda v, _m: str(v or "").strip().lower(),
}


def _norm_robot_val(key: str, val, model: str = ""):
    fn = _ROBOT_VAL_NORMALIZERS.get(key)
    return fn(val, model) if fn is not None else str(val or "").strip()


def _field_changed(existing: dict, body: dict, k: str) -> bool:
    if k not in body: return False
    em = existing.get("model", "")
    return _norm_robot_val(k, body[k], body.get("model") or em) != _norm_robot_val(k, existing.get(k), em)


def _publish_discovery_quiet(bridge) -> None:
    if hasattr(bridge, "publish_discovery"):
        try:
            bridge.publish_discovery()
        except Exception:
            pass


def _store_mgr_robot_name(mgr, clean: str) -> None:
    if clean and mgr is not None:
        mgr.robot_name = clean


def sync_mqtt_robot_name(mgr, name: str) -> None:
    """Keep MQTT discovery device name aligned with the active robot profile."""
    clean = str(name or "").strip()
    _store_mgr_robot_name(mgr, clean)
    bridge = getattr(mgr, "mqtt_bridge", None)
    if not (bridge and clean and getattr(bridge, "robot_name", "") != clean):
        return
    bridge.robot_name = clean
    _publish_discovery_quiet(bridge)


def robot_target_changes(existing: dict, body: dict) -> tuple:
    """Return (any_target_or_model_changed, model_changed) comparing values to existing."""
    from battery_cal import battery_profile_changed
    if not isinstance(existing, dict) or not isinstance(body, dict):
        return False, False
    changed = any(_field_changed(existing, body, k) for k in ("host", "port", "bridge_switch_entity", "model", "robot_backend")) or battery_profile_changed(existing, body)
    return changed, _field_changed(existing, body, "model")


def validate_robot_update_in_store(lock, load_fn, find_fn, apply_fn, robot_id: str, payload: dict, data_dir: str = None) -> None:
    """Validate a robot profile update against a deepcopy without writing to disk."""
    import copy
    with lock:
        _p, data = load_fn(data_dir)
        r = find_fn(data, robot_id)
        if r is None:
            raise KeyError(f"Robot '{robot_id}' not found")
        apply_fn(copy.deepcopy(r), payload, data_dir)
