# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Generate dynamic Nav2 static TF arguments and runtime params YAML from kinematics.json."""

import json
import math
import os
import re

from chassis_geom import (
    _opt_float,
    chassis_front_x_m,
    chassis_half_w_m,
    chassis_radius_m,
    chassis_rear_radius_m,
    laser_x_offset_m,
    laser_y_offset_m,
    normalize_chassis_shape,
)
from kinematics_calibrator import load_kinematics


def laser_tf_args(kin: dict = None) -> list:
    """Build static_transform_publisher arguments from calibrated kinematics."""
    k = load_kinematics() if kin is None else kin
    lx = laser_x_offset_m(k)
    ly = laser_y_offset_m(k)
    lz = _opt_float(k, "laser_z_offset", 0.08, lo=0.0, hi=0.5)
    return [
        "--x", f"{lx:.4f}", "--y", f"{ly:.4f}", "--z", f"{lz:.4f}",
        "--yaw", "0", "--pitch", "0", "--roll", "0",
        "--frame-id", "base_link", "--child-frame-id", "base_laser",
    ]


def _round_footprint(radius_m: float, sides: int = 12) -> list:
    r = max(0.08, float(radius_m))
    return [
        [round(r * math.cos(2.0 * math.pi * i / sides), 4), round(r * math.sin(2.0 * math.pi * i / sides), 4)]
        for i in range(sides)
    ]


def _d_shape_footprint(fx: float, hw: float, rr: float) -> list:
    diag = round(rr * math.sqrt(0.5), 4)
    return [
        [round(fx, 4), round(hw, 4)],
        [round(fx, 4), round(-hw, 4)],
        [0.0, round(-hw, 4)],
        [round(-0.5 * rr, 4), round(-hw * 0.946, 4)],
        [-diag, -diag],
        [round(-rr, 4), 0.0],
        [-diag, diag],
        [round(-0.5 * rr, 4), round(hw * 0.946, 4)],
        [0.0, round(hw, 4)],
    ]


def build_footprint_polygon(kin: dict = None) -> list:
    """Build Nav2 footprint polygon from kinematics (D-shape or round chassis)."""
    k = load_kinematics() if kin is None else kin
    if normalize_chassis_shape(k) == "round":
        return _round_footprint(chassis_radius_m(k))
    return _d_shape_footprint(chassis_front_x_m(k), chassis_half_w_m(k), chassis_rear_radius_m(k))


def _env_float(name: str, default_val: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default_val
    try:
        return float(raw)
    except ValueError:
        return default_val


def _replace_yaml_scalar(text: str, key: str, value_str: str) -> str:
    pat = re.compile(rf"^(\s*{re.escape(key)}:\s*).*$", re.MULTILINE)
    return pat.sub(lambda m: f"{m.group(1)}{value_str}", text)


def _replace_section_yaml_filename(text: str, section: str, yaml_path: str) -> str:
    pat = re.compile(rf"(^{re.escape(section)}:.*?^\s*yaml_filename:\s*)([^\n]*)", re.MULTILINE | re.DOTALL)
    return pat.sub(lambda m: f'{m.group(1)}"{yaml_path}"', text, count=1)


def _lidar_yaml_or_fallback(map_paths: dict):
    ly, my = map_paths.get("map_lidar_yaml"), map_paths.get("map_yaml")
    if ly and os.path.isfile(ly):
        return ly
    return my if (my and os.path.isfile(my)) else ly


def _apply_map_path_overrides(text: str, map_paths: dict) -> str:
    out = text
    resolved = {**map_paths, "map_lidar_yaml": _lidar_yaml_or_fallback(map_paths)}
    for sec, key in (
        ("map_server", "map_yaml"),
        ("lidar_map_server", "map_lidar_yaml"),
        ("filter_mask_server", "keepout_yaml"),
    ):
        val = resolved.get(key)
        if val:
            out = _replace_section_yaml_filename(out, sec, val)
    return out


def use_nav2_controller(backend: str = None) -> bool:
    """Return True when generic ROS 2 /cmd_vel backend requires nav2_controller."""
    raw = os.environ.get("NEATO_ROBOT_BACKEND", "fang_esp32") if backend is None else backend
    return str(raw).strip().lower() == "ros2_cmd_vel"


def _replace_yaml_scalar_lt(text: str, key: str, value_str: str, max_existing: float) -> str:
    pat = re.compile(rf"^(\s*{re.escape(key)}:\s*)([0-9]+(?:\.[0-9]+)?)\s*$", re.MULTILINE)
    return pat.sub(lambda m: f"{m.group(1)}{value_str}" if float(m.group(2)) < max_existing else m.group(0), text)


def publish_laser_tf_enabled() -> bool:
    raw = os.environ.get("NEATO_PUBLISH_LASER_TF", "").strip().lower()
    return True if not raw else raw not in ("0", "false", "no", "off")


def _apply_vel_overrides(out: str) -> str:
    max_v = _env_float("NEATO_MAX_LIN", 0.0)
    if max_v > 0.0:
        out = _replace_yaml_scalar(out, "desired_linear_vel", f"{max_v:.2f}")
    max_w = _env_float("NEATO_MAX_ANG", 0.0)
    if max_w > 0.0:
        out = _replace_yaml_scalar(out, "rotate_to_heading_angular_vel", f"{max_w:.2f}")
    return out


def _replace_yaml_scalar_gt(text: str, key: str, value_str: str, min_existing: float) -> str:
    pat = re.compile(rf"(^\s*{re.escape(key)}\s*:\s*)(-?\d+(?:\.\d+)?)", re.MULTILINE)
    return pat.sub(lambda m: f"{m.group(1)}{value_str}" if float(m.group(2)) > min_existing else m.group(0), text)


def _apply_nav2_overrides(text: str, kin: dict, lds_min_m: float, lds_max_m: float, map_paths: dict = None) -> str:
    fp_str = json.dumps(build_footprint_polygon(kin))
    out = _replace_yaml_scalar(text, "footprint", f'"{fp_str}"')
    out = _replace_yaml_scalar(out, "laser_min_range", f"{lds_min_m:.2f}")
    out = _replace_yaml_scalar(out, "laser_max_range", f"{lds_max_m:.2f}")
    out = _replace_yaml_scalar(out, "raytrace_min_range", f"{lds_min_m:.2f}")
    out = _replace_yaml_scalar_gt(out, "obstacle_min_range", f"{lds_min_m:.2f}", 0.0)
    out = _replace_yaml_scalar_lt(out, "raytrace_max_range", f"{max(1.5, lds_max_m - 0.5):.2f}", 20.0)
    out = _replace_yaml_scalar_lt(out, "obstacle_max_range", f"{max(1.2, lds_max_m - 1.0):.2f}", 20.0)
    half_w = float(kin.get("chassis_radius_m", kin.get("d_half_w", 0.168))) if str(kin.get("chassis_shape", "")).lower() == "round" else float(kin.get("d_half_w", 0.168))
    out = _replace_yaml_scalar(out, "inflation_radius", f"{max(0.10, round(half_w + 0.027, 3)):.3f}")
    out = _apply_vel_overrides(out)
    return _apply_map_path_overrides(out, map_paths) if map_paths else out


def _resolve_lds_bounds(lds_min_m, lds_max_m) -> tuple:
    r_min = _env_float("NEATO_LDS_MIN_RANGE_M", 0.16) if lds_min_m is None else float(lds_min_m)
    r_max = _env_float("NEATO_LDS_MAX_RANGE_M", 5.05) if lds_max_m is None else float(lds_max_m)
    return r_min, r_max


def _default_runtime_params_path() -> str:
    data_dir = os.environ.get("NEATO_DATA_DIR", "/data").strip() or "/data"
    return os.path.join(data_dir, "nav2_params_runtime.yaml")


def _active_map_paths_if_present(map_paths):
    if map_paths is not None:
        return map_paths
    from web.paths import active_paths
    return active_paths()


def write_runtime_nav2_params(
    base_path: str,
    out_path: str = None,
    kin: dict = None,
    lds_min_m: float = None,
    lds_max_m: float = None,
    map_paths: dict = None,
) -> str:
    """Write a runtime Nav2 params YAML with dynamic footprint, LIDAR ranges, and floor map paths."""
    if not os.path.isfile(base_path):
        return base_path
    k = load_kinematics() if kin is None else kin
    r_min, r_max = _resolve_lds_bounds(lds_min_m, lds_max_m)
    target = out_path or _default_runtime_params_path()
    with open(base_path, "r", encoding="utf-8") as f:
        text = f.read()
    updated = _apply_nav2_overrides(text, k, r_min, r_max, map_paths=_active_map_paths_if_present(map_paths))
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="\n") as f:
        f.write(updated)
    return target
