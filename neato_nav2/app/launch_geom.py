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
    rear_cx = min(0.0, -(float(rr) - float(hw)))
    pts = [[round(fx, 4), round(hw, 4)], [round(fx, 4), round(-hw, 4)]]
    for deg in (-90, -120, -150, 180, 150, 120, 90):
        a = math.radians(deg)
        pts.append([round(rear_cx + hw * math.cos(a), 4), round(hw * math.sin(a), 4)])
    return pts


def _rect_footprint(fx: float, hw: float, rr: float, corner_r: float = 0.025) -> list:
    cr = max(0.0, min(float(corner_r), min(0.5 * (fx + rr), hw) * 0.9))
    if cr < 0.003:
        return [[round(fx, 4), round(hw, 4)], [round(fx, 4), round(-hw, 4)], [round(-rr, 4), round(-hw, 4)], [round(-rr, 4), round(hw, 4)]]
    corners = ((fx - cr, hw - cr, 0, 90), (-rr + cr, hw - cr, 90, 180), (-rr + cr, -hw + cr, 180, 270), (fx - cr, -hw + cr, 270, 360))
    pts = []
    for cx, cy, a0, a1 in corners:
        for a_deg in (a0, (a0 + a1) * 0.5, a1):
            a = math.radians(a_deg)
            pts.append([round(cx + cr * math.cos(a), 4), round(cy + cr * math.sin(a), 4)])
    return pts


def build_footprint_polygon(kin: dict = None) -> list:
    """Build Nav2 footprint polygon from kinematics (D-shape, round, or rect chassis)."""
    k = load_kinematics() if kin is None else kin
    sh = normalize_chassis_shape(k)
    if sh == "round":
        return _round_footprint(chassis_radius_m(k))
    fx, hw, rr = chassis_front_x_m(k), chassis_half_w_m(k), chassis_rear_radius_m(k)
    if sh == "rect":
        return _rect_footprint(fx, hw, rr, _opt_float(k, "corner_r", 0.025, lo=0.0, hi=0.5))
    return _d_shape_footprint(fx, hw, rr)


from launch_yaml_edit import (
    _first_ws_hash,
    _is_doc_marker_line,
    _replace_section_yaml_filename,
    _replace_yaml_scalar,
    _split_crlf_keepends,
    _split_line_eol,
)


def _clamp_val(val: float, lo: float = None, hi: float = None) -> float:
    if lo is not None and val < lo:
        return lo
    return hi if (hi is not None and val > hi) else val


def _env_float(name: str, default_val: float, lo: float = None, hi: float = None) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default_val
    try:
        val = float(raw)
    except ValueError:
        return default_val
    return _clamp_val(val, lo, hi) if math.isfinite(val) else default_val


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
    return _replace_yaml_scalar(text, key, value_str, pred=lambda v: v < max_existing)


def publish_laser_tf_enabled() -> bool:
    raw = os.environ.get("NEATO_PUBLISH_LASER_TF", "").strip().lower()
    return True if not raw else raw not in ("0", "false", "no", "off")


def _apply_vel_overrides(out: str) -> str:
    max_v = _env_float("NEATO_MAX_LIN", 0.0, lo=0.0, hi=1.0)
    if max_v > 0.0:
        out = _replace_yaml_scalar(out, "desired_linear_vel", f"{max(0.05, max_v):.2f}")
    max_w = _env_float("NEATO_MAX_ANG", 0.0, lo=0.0, hi=3.0)
    if max_w > 0.0:
        out = _replace_yaml_scalar(out, "rotate_to_heading_angular_vel", f"{max(0.20, max_w):.2f}")
    return out


def _replace_yaml_scalar_gt(text: str, key: str, value_str: str, min_existing: float) -> str:
    return _replace_yaml_scalar(text, key, value_str, pred=lambda v: v > min_existing)


def _apply_nav2_overrides(text: str, kin: dict, lds_min_m: float, lds_max_m: float, map_paths: dict = None) -> str:
    fp_str = json.dumps(build_footprint_polygon(kin))
    out = _replace_yaml_scalar(text, "footprint", f'"{fp_str}"')
    out = _replace_yaml_scalar(out, "laser_min_range", f"{lds_min_m:.2f}")
    out = _replace_yaml_scalar(out, "laser_max_range", f"{lds_max_m:.2f}")
    out = _replace_yaml_scalar(out, "raytrace_min_range", f"{lds_min_m:.2f}")
    out = _replace_yaml_scalar_gt(out, "obstacle_min_range", f"{lds_min_m:.2f}", 0.0)
    rt_max = min(lds_max_m, max(lds_min_m + 0.10, lds_max_m - 0.5))
    obs_max = min(rt_max, max(lds_min_m + 0.05, lds_max_m - 1.0))
    out = _replace_yaml_scalar_lt(out, "raytrace_max_range", f"{rt_max:.2f}", 20.0)
    out = _replace_yaml_scalar_lt(out, "obstacle_max_range", f"{obs_max:.2f}", 20.0)
    half_w = chassis_half_w_m(kin)
    wall_margin = _env_float("NEATO_WALL_CLEARANCE_M", 0.027, lo=0.01, hi=0.12)
    out = _replace_yaml_scalar(out, "inflation_radius", f"{max(0.10, round(half_w + wall_margin, 3)):.3f}")
    out = _apply_vel_overrides(out)
    return _apply_map_path_overrides(out, map_paths) if map_paths else out


def _finite_bound(val, fallback: float, lo: float, hi: float) -> float:
    if isinstance(val, bool):
        return fallback
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return fallback
    return _clamp_val(f, lo, hi) if math.isfinite(f) else fallback


def _resolve_lds_bounds(lds_min_m, lds_max_m) -> tuple:
    raw_min = _env_float("NEATO_LDS_MIN_RANGE_M", 0.16, lo=0.05, hi=1.0) if lds_min_m is None else lds_min_m
    raw_max = _env_float("NEATO_LDS_MAX_RANGE_M", 5.05, lo=1.0, hi=30.0) if lds_max_m is None else lds_max_m
    r_min = _finite_bound(raw_min, 0.16, 0.05, 1.0)
    r_max = _finite_bound(raw_max, 5.05, max(1.0, r_min + 0.5), 30.0)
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
    with open(base_path, "r", encoding="utf-8-sig") as f:
        text = f.read()
    updated = _apply_nav2_overrides(text, k, r_min, r_max, map_paths=_active_map_paths_if_present(map_paths))
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="\n") as f:
        f.write(updated)
    return target
