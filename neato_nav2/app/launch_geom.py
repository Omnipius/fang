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


def build_footprint_polygon(kin: dict = None) -> list:
    """Build Nav2 footprint polygon from kinematics (D-shape or round chassis)."""
    k = load_kinematics() if kin is None else kin
    if normalize_chassis_shape(k) == "round":
        return _round_footprint(chassis_radius_m(k))
    return _d_shape_footprint(chassis_front_x_m(k), chassis_half_w_m(k), chassis_rear_radius_m(k))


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


def _first_ws_hash(val: str) -> int:
    i, n = 1, len(val)
    while i < n:
        if val[i] == "#" and val[i - 1].isspace():
            return i
        i += 1
    return -1


def _unquoted_comment_tail(val: str, had_ws: bool) -> str:
    if val.startswith("#"):
        return (" " + val) if had_ws else ""
    idx = _first_ws_hash(val)
    return "" if idx < 0 else val[len(val[:idx].rstrip()):]


def _scalar_comment_tail(val: str, had_ws: bool = False) -> str:
    if val[:1] in ('"', "'"):
        end = _find_quoted_val_end(val)
        return val[end:] if end >= 0 else ""
    return _unquoted_comment_tail(val, had_ws)


def _replace_scalar_at(lines: list, i: int, pat, value_str: str) -> int:
    body, eol = _split_line_eol(lines[i])
    m = pat.match(body)
    if not m:
        return i + 1
    val = body[m.end():]
    if val[:1] in ('"', "'") and _find_quoted_val_end(val) < 0:
        _replace_yaml_fn_multiline(lines, i, f"{m.group(1)}{value_str}", val, eol)
        return i + 1
    lines[i] = f"{m.group(1)}{value_str}{_scalar_comment_tail(val, m.group(1)[-1:].isspace())}{eol}"
    return i + 1


def _replace_yaml_scalar(text: str, key: str, value_str: str) -> str:
    pat = re.compile(rf"^(\s*{re.escape(key)}:\s*)")
    lines, i = _split_crlf_keepends(text), 0
    while i < len(lines):
        i = _replace_scalar_at(lines, i, pat, value_str)
    return "".join(lines)


def _sec_header_match(ln: str, section: str) -> bool:
    return bool(re.match(rf"^{re.escape(section)}:\s*(?:#.*)?$", _split_line_eol(ln)[0]))


def _is_top_level_key_line(ln: str) -> bool:
    return bool(ln.strip()) and not ln[0].isspace() and not ln.lstrip().startswith("#")


_CRLF_SPLIT_RE = re.compile(r"\r\n|\n|\r|\u2028|\u2029|\x85")
_UNICODE_LINE_SEPS = ("\u2028", "\u2029", "\x85", "\x0b", "\x0c")


def _split_crlf_keepends(text: str) -> list:
    parts, pos = [], 0
    for m in _CRLF_SPLIT_RE.finditer(text):
        parts.append(text[pos : m.end()])
        pos = m.end()
    if pos < len(text):
        parts.append(text[pos:])
    return parts


def _split_line_eol(raw: str) -> tuple:
    if raw.endswith("\r\n"):
        return raw[:-2], "\r\n"
    if raw.endswith(("\n", "\r", "\u2028", "\u2029", "\x85")):
        return raw[:-1], raw[-1]
    return raw, ""


def _is_escaped_quote_char(val: str, i: int, q: str) -> bool:
    return q == '"' and val[i] == "\\"


def _is_doubled_single(val: str, i: int, n: int, q: str) -> bool:
    return q == "'" and val[i] == "'" and i + 1 < n and val[i + 1] == "'"


def _quoted_step(val: str, i: int, n: int, q: str) -> tuple:
    if _is_escaped_quote_char(val, i, q) or _is_doubled_single(val, i, n, q):
        return i + 2, False
    return (i + 1, True) if val[i] == q else (i + 1, False)


def _find_quoted_val_end(val: str) -> int:
    q, i, n = val[0], 1, len(val)
    while i < n:
        i, done = _quoted_step(val, i, n, q)
        if done:
            return i
    return -1


def _quoted_val_end(val: str) -> int:
    end = _find_quoted_val_end(val)
    return end if end >= 0 else len(val)


def _first_unicode_sep(val: str) -> int:
    idxs = [pos for sep in _UNICODE_LINE_SEPS if (pos := val.find(sep)) >= 0]
    return min(idxs) if idxs else len(val)


def _yaml_fn_tail(val: str) -> str:
    if val[:1] in ('"', "'"):
        return val[_quoted_val_end(val):]
    return val[_first_unicode_sep(val):]


def _escape_json_yaml(yaml_path: str) -> str:
    from map_yaml_scalars import _escape_ctrl_char
    return "".join(_escape_ctrl_char(ch) for ch in json.dumps(yaml_path, ensure_ascii=False))


def _is_doc_marker_line(ln: str) -> bool:
    body = _split_line_eol(ln)[0]
    return body in ("---", "...") or body.startswith(("--- ", "---\t", "... ", "...\t"))


def _yaml_fn_multiline_tail(lines: list, start: int, q: str) -> tuple:
    from map_yaml_scalars import _line_closes_quote
    cur = start
    while cur < len(lines) and not _is_doc_marker_line(lines[cur]):
        body, _eol = _split_line_eol(lines[cur])
        if _line_closes_quote(body, q, _find_closing_q):
            return cur, _closed_tail(body, q)
        cur += 1
    return cur - 1, ""


def _find_closing_q(text: str, _q: str) -> int:
    return _find_quoted_val_end(text)


def _closed_tail(body: str, q: str) -> str:
    end = _find_quoted_val_end(q + body)
    return body[max(0, end - 1):] if end >= 0 else ""


def _replace_yaml_fn_multiline(lines: list, i: int, prefix: str, val: str, eol: str) -> None:
    last_i, tail = _yaml_fn_multiline_tail(lines, i + 1, val[0])
    end_eol = _split_line_eol(lines[last_i])[1] if last_i >= i else eol
    lines[i : last_i + 1] = [f"{prefix}{tail}{end_eol}"]


def _replace_yaml_fn_line(lines: list, i: int, escaped: str) -> bool:
    body, eol = _split_line_eol(lines[i])
    m = re.match(r"^(\s*yaml_filename:\s*)", body)
    if not m:
        return False
    val = body[m.end():]
    if val[:1] in ('"', "'") and _find_quoted_val_end(val) < 0:
        _replace_yaml_fn_multiline(lines, i, f"{m.group(1)}{escaped}", val, eol)
    else:
        lines[i] = f"{m.group(1)}{escaped}{_yaml_fn_tail(val)}{eol}"
    return True


def _strip_seq_markers(s: str) -> str:
    t = s.lstrip()
    while t.startswith("- ") or t.startswith("-\t"):
        t = t[2:].lstrip()
    return t


def _after_quoted_key(s: str) -> str:
    end = _find_quoted_val_end(s)
    rest = s[end:] if end >= 0 else ""
    return rest[1:].lstrip() if rest.startswith(":") else ""


def _after_yaml_key(s: str) -> str:
    if s[:1] in ('"', "'"):
        return _after_quoted_key(s)
    idx = s.find(":")
    return s[idx + 1:].lstrip() if idx >= 0 else ""


def _opens_unclosed_q(val: str) -> str:
    return val[0] if (val[:1] in ('"', "'") and _find_quoted_val_end(val) < 0) else ""


def _line_opens_quote(body: str) -> str:
    s = _strip_seq_markers(body)
    return _opens_unclosed_q(s) or _opens_unclosed_q(_after_yaml_key(s))


def _step_open_quote(body: str, open_q: str) -> str:
    from map_yaml_scalars import _line_closes_quote
    return "" if _line_closes_quote(body, open_q, _find_closing_q) else open_q


def _step_section_line(lines: list, i: int, open_q: str, escaped: str):
    if _is_doc_marker_line(lines[i]):
        return True, ""
    body = _split_line_eol(lines[i])[0]
    if open_q:
        return False, _step_open_quote(body, open_q)
    if _is_top_level_key_line(lines[i]) or _replace_yaml_fn_line(lines, i, escaped):
        return True, ""
    return False, _line_opens_quote(body)


def _replace_in_section(lines: list, start: int, escaped: str) -> None:
    i, open_q = start, ""
    while i < len(lines):
        done, open_q = _step_section_line(lines, i, open_q, escaped)
        if done:
            return
        i += 1


def _replace_section_yaml_filename(text: str, section: str, yaml_path: str) -> str:
    lines = _split_crlf_keepends(text)
    idx = next((i for i, ln in enumerate(lines) if _sec_header_match(ln, section)), -1)
    if idx >= 0:
        _replace_in_section(lines, idx + 1, _escape_json_yaml(yaml_path))
    return "".join(lines)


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


def _scalar_cmp_pat(key: str):
    return re.compile(rf"^(\s*{re.escape(key)}\s*:\s*)([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(\s*(?:#.*)?)$")


def _replace_scalar_cmp_line(raw: str, pat, value_str: str, pred) -> str:
    body, eol = _split_line_eol(raw)
    m = pat.match(body)
    return f"{m.group(1)}{value_str}{m.group(3)}{eol}" if (m and pred(float(m.group(2)))) else raw


def _replace_yaml_scalar_lt(text: str, key: str, value_str: str, max_existing: float) -> str:
    pat = _scalar_cmp_pat(key)
    return "".join(_replace_scalar_cmp_line(raw, pat, value_str, lambda v: v < max_existing) for raw in _split_crlf_keepends(text))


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
    pat = _scalar_cmp_pat(key)
    return "".join(_replace_scalar_cmp_line(raw, pat, value_str, lambda v: v > min_existing) for raw in _split_crlf_keepends(text))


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
    out = _replace_yaml_scalar(out, "inflation_radius", f"{max(0.10, round(half_w + 0.027, 3)):.3f}")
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
    with open(base_path, "r", encoding="utf-8") as f:
        text = f.read()
    updated = _apply_nav2_overrides(text, k, r_min, r_max, map_paths=_active_map_paths_if_present(map_paths))
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="\n") as f:
        f.write(updated)
    return target
