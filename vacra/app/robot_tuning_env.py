# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Environment-variable seeding helpers for initial per-robot tuning profiles."""

import math
import os

TUNING_ENV_KEYS = (
    ("NEATO_MAX_LIN", "max_linear_vel", "float"),
    ("NEATO_MAX_ANG", "max_angular_vel", "float"),
    ("NEATO_EDGE_LIN", "edge_linear_vel", "float"),
    ("NEATO_WALL_CLEARANCE_M", "wall_clearance_m", "float"),
    ("NEATO_STOP_DIST_MM", "stop_dist_mm", "int"),
    ("NEATO_SUCTION_PRESET", "suction_preset", "select"),
    ("NEATO_CLIFF_THRESH_MM", "cliff_sensor_mm", "float"),
    ("NEATO_LDS_MIN_RANGE_M", "lds_min_range_m", "float"),
    ("NEATO_LDS_MAX_RANGE_M", "lds_max_range_m", "float"),
    ("NEATO_BRUSH_STALL_RPM", "brush_stall_rpm", "int"),
    ("NEATO_TERRAIN_TILT_DEG", "terrain_tilt_thresh_deg", "float"),
    ("NEATO_SIDE_BRUSH_ENABLED", "side_brush_enabled", "bool"),
)
_TRUE_TOKENS = frozenset(("1", "true", "yes", "on"))
_FALSE_TOKENS = frozenset(("0", "false", "no", "off"))
_SUCTION_TOKENS = frozenset(("eco", "normal", "turbo"))


def _parse_bool_env(low: str):
    if low in _TRUE_TOKENS:
        return True
    return False if low in _FALSE_TOKENS else None


def _parse_num_env(raw: str):
    try:
        fv = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return fv if math.isfinite(fv) else None


def _parse_env_tuning_val(kind: str, raw: str):
    low = raw.lower()
    if kind == "bool":
        return _parse_bool_env(low)
    if kind == "select":
        return low if low in _SUCTION_TOKENS else None
    return _parse_num_env(raw)


def _apply_env_tuning(out: dict, env, env_name: str, key: str, kind: str) -> None:
    raw = str(env.get(env_name) or "").strip()
    if not raw:
        return
    val = _parse_env_tuning_val(kind, raw)
    if val is not None:
        out[key] = val


def env_tuning_overrides(environ=None) -> dict:
    """Read valid configured NEATO_* tuning overrides from environment for initial profile seeding."""
    env = os.environ if environ is None else environ
    out = {}
    for env_name, key, kind in TUNING_ENV_KEYS:
        _apply_env_tuning(out, env, env_name, key, kind)
    return out


_ENV_ROUND_KIN = {
    "wall_sensor": "none", "chassis_radius_m": 0.1750,
    "d_front_x": 0.1750, "d_half_w": 0.1750, "d_rear_r": 0.1750, "corner_r": 0.0,
    "wheel_base_m": 0.2350, "laser_x_offset": 0.0, "laser_y_offset": 0.0,
    "lds_lat_offset_m": 0.0, "brush_width_m": 0.170, "brush_offset_x_m": 0.020,
}
_ENV_RECT_KIN = {
    "d_front_x": 0.1650, "d_half_w": 0.1650, "d_rear_r": 0.1650, "corner_r": 0.025,
    "wheel_base_m": 0.2500, "laser_x_offset": -0.0600, "laser_y_offset": 0.0,
    "lds_lat_offset_m": 0.0, "brush_width_m": 0.260, "brush_offset_x_m": 0.090,
}


def apply_env_shape_defaults(out: dict, raw_shape: str) -> None:
    """Apply shape-matched geometry and sensor defaults for env-configured round or rect robots."""
    if raw_shape not in ("round", "rect", "square", "rectangle"):
        return
    out.update(_ENV_ROUND_KIN if raw_shape == "round" else _ENV_RECT_KIN)
    out["blind_sectors_deg"] = []


_VALID_ROBOT_BACKENDS = frozenset(("esp32_bridge", "ros2_cmd_vel"))
_BRIDGE_BACKEND_ALIASES = frozenset(("fang_esp32", "vacra_bridge", "cordysweeps_bridge", "tcp_bridge", "rooted_bridge"))


def _canon_backend_token(raw) -> str:
    if not isinstance(raw, str):
        return ""
    tok = raw.strip().lower()
    if tok in _BRIDGE_BACKEND_ALIASES:
        return "esp32_bridge"
    return tok if tok in _VALID_ROBOT_BACKENDS else ""


def _env_robot_backend(environ=None) -> str:
    env = os.environ if environ is None else environ
    return _canon_backend_token(env.get("NEATO_ROBOT_BACKEND")) or "esp32_bridge"


def normalize_robot_backend(raw=None, model: str = "", environ=None) -> str:
    """Normalize a robot transport backend token, honoring model and env fallbacks."""
    tok = _canon_backend_token(raw)
    if tok:
        return tok
    if str(model or "").strip().lower() == "neato_d8_d10":
        return "ros2_cmd_vel"
    return _env_robot_backend(environ)


def _is_blank_backend(raw) -> bool:
    return raw is None or (isinstance(raw, str) and not raw.strip())


def validate_robot_backend(raw, model: str = "") -> str:
    """Validate an explicit robot_backend value for API creation or updates."""
    if _is_blank_backend(raw):
        return normalize_robot_backend(None, model)
    if not isinstance(raw, str):
        raise ValueError("robot_backend must be 'esp32_bridge' or 'ros2_cmd_vel'")
    tok = _canon_backend_token(raw)
    if not tok:
        raise ValueError(f"Unknown robot_backend '{raw.strip()}'")
    return tok


def resolve_create_robot_backend(payload: dict, model: str) -> str:
    """Resolve robot_backend for create_robot from explicit payload or model/env default."""
    raw = payload.get("robot_backend")
    if "robot_backend" in payload and not _is_blank_backend(raw):
        return validate_robot_backend(raw, model)
    return normalize_robot_backend(None, model)


def _apply_battery_profile_update(r: dict, payload: dict) -> None:
    if "battery_profile" not in payload:
        return
    from battery_cal import validate_battery_profile
    bp = validate_battery_profile(payload.get("battery_profile"))
    if bp:
        r["battery_profile"] = bp
    else:
        r.pop("battery_profile", None)


def apply_backend_meta_update(r: dict, payload: dict) -> None:
    """Apply explicit robot_backend and battery_profile updates with model fallback."""
    if "robot_backend" in payload:
        r["robot_backend"] = validate_robot_backend(payload["robot_backend"], r.get("model", ""))
    _apply_battery_profile_update(r, payload)


def _has_explicit_backend(payload: dict) -> bool:
    return "robot_backend" in payload and not _is_blank_backend(payload.get("robot_backend"))


def sync_backend_on_model_change(r: dict, prev_model: str, new_model: str, payload: dict) -> None:
    """Auto-align robot_backend when switching to/from neato_d8_d10 unless explicitly set."""
    if new_model == "custom" or _has_explicit_backend(payload):
        return
    if new_model == "neato_d8_d10":
        r["robot_backend"] = "ros2_cmd_vel"
    elif prev_model == "neato_d8_d10":
        r["robot_backend"] = "esp32_bridge"


def active_robot_backend_state(data_dir: str = None, environ=None) -> tuple:
    """Return (backend, error_msg) for the active robot profile without masking corrupt stores."""
    from robot_profiles_helpers import has_robots_file
    if not has_robots_file(data_dir):
        return (normalize_robot_backend(None, "", environ=environ), "")
    try:
        from robot_profiles import get_active_robot
        r = get_active_robot(data_dir, environ=environ)
        return (normalize_robot_backend(r.get("robot_backend"), r.get("model", ""), environ=environ), "")
    except Exception as exc:
        return ("", f"Robot profiles store (robots.json) is corrupt or unreadable: {exc}")


def active_robot_backend(data_dir: str = None, environ=None) -> str:
    """Return the effective transport backend for the active robot profile or env fallback."""
    bk, err = active_robot_backend_state(data_dir=data_dir, environ=environ)
    if err:
        raise RuntimeError(err)
    return bk


def env_stop_dist_mm(environ=None):
    """Return bounded integer stop_dist_mm from NEATO_STOP_DIST_MM, or None if unset/invalid."""
    env = os.environ if environ is None else environ
    raw = str(env.get("NEATO_STOP_DIST_MM") or "").strip()
    fv = _parse_num_env(raw) if raw else None
    return None if fv is None else max(0, min(5, int(round(fv))))


def sync_cal_stop_dist(calibrator, tuning) -> None:
    """Sync robot tuning stop_dist_mm onto a KinematicsCalibrator instance when present."""
    if calibrator is None or not isinstance(tuning, dict) or "stop_dist_mm" not in tuning:
        return
    fv = _parse_num_env(str(tuning.get("stop_dist_mm")))
    if fv is not None:
        calibrator.stop_dist_mm = max(0, min(5, int(round(fv))))
