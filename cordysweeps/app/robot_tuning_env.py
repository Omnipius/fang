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


_ENV_RECT_KIN = {
    "d_front_x": 0.1650, "d_half_w": 0.1650, "d_rear_r": 0.1650, "corner_r": 0.025,
    "wheel_base_m": 0.2500, "laser_x_offset": -0.0600, "laser_y_offset": 0.0,
    "lds_lat_offset_m": 0.0, "brush_width_m": 0.260, "brush_offset_x_m": 0.090,
}


def apply_env_shape_defaults(out: dict, raw_shape: str) -> None:
    """Apply shape-matched geometry and sensor defaults for env-configured round or rect robots."""
    if raw_shape not in ("round", "rect", "square", "rectangle"):
        return
    if raw_shape == "round":
        out["lds_lat_offset_m"] = 0.0
        out["blind_sectors_deg"] = []
        out["laser_x_offset"] = 0.0
        out["laser_y_offset"] = 0.0
        return
    out.update(_ENV_RECT_KIN)
    out["blind_sectors_deg"] = []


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
