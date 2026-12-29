# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat CC<=5 zero-nesting helpers for kinematics_calibrator."""

import json
import math
import os
import socket
import time


_KIN_FLOAT_BOUNDS = {
    "wheel_base_m": (0.15, 0.45), "d_front_x": (0.08, 0.60), "d_half_w": (0.08, 0.60),
    "d_rear_r": (0.08, 0.60), "chassis_radius_m": (0.08, 0.60),
    "turret_to_front_m": (0.05, 1.00), "turret_to_rear_m": (0.05, 1.00),
    "laser_x_offset": (-0.50, 0.50), "laser_y_offset": (-0.30, 0.30),
    "laser_z_offset": (0.00, 0.50), "lds_lat_offset_m": (-0.20, 0.20),
    "corner_r": (0.00, 0.50), "brush_offset_x_m": (-0.50, 0.50),
    "brush_width_m": (0.08, 1.00), "brush_depth_m": (0.04, 0.50),
    "wall_sensor_zero_mm": (-40.0, 120.0), "imu_pitch_zero_deg": (-15.0, 15.0),
    "imu_roll_zero_deg": (-15.0, 15.0),
}
_TRUE_BOOL_STRS = ("1", "true", "yes", "on")
_FALSE_BOOL_STRS = ("0", "false", "no", "off", "")


def coerce_float(val, default_val):
    if val is None or isinstance(val, bool):
        return default_val
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError):
        return default_val
    return out if math.isfinite(out) else default_val


def _coerce_bool_num(val, default_val: bool) -> bool:
    try:
        fv = float(val)
    except (TypeError, ValueError, OverflowError):
        return default_val
    return bool(fv) if math.isfinite(fv) else default_val


def _coerce_bool_str(val: str, default_val: bool) -> bool:
    norm = val.strip().lower()
    if norm in _TRUE_BOOL_STRS:
        return True
    if norm in _FALSE_BOOL_STRS:
        return False
    try:
        fv = float(norm)
    except (ValueError, OverflowError):
        return default_val
    return bool(fv) if math.isfinite(fv) else default_val


def _coerce_bool(val, default_val: bool) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return _coerce_bool_str(val, default_val)
    return _coerce_bool_num(val, default_val) if isinstance(val, (int, float)) else default_val


def _norm_kin_enum(key: str, val):
    if key == "chassis_shape":
        from chassis_geom import normalize_chassis_shape
        return normalize_chassis_shape({"chassis_shape": val})
    if key == "wall_sensor":
        from chassis_geom import normalize_wall_sensor
        return normalize_wall_sensor({"wall_sensor": val})
    return val


def coerce_kin_field(key: str, val, default_val):
    out = coerce_value(val, default_val)
    bounds = _KIN_FLOAT_BOUNDS.get(key)
    if bounds is not None and isinstance(out, float):
        return max(bounds[0], min(bounds[1], out))
    return _norm_kin_enum(key, out)


def _pair_deg_int(val):
    if isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return int(fv) if math.isfinite(fv) else None


def _coerce_blind_pair(pair):
    if not isinstance(pair, (list, tuple)) or len(pair) < 2:
        return None
    lo, hi = _pair_deg_int(pair[0]), _pair_deg_int(pair[1])
    return None if (lo is None or hi is None) else [lo, hi]


def _clean_blind_pairs(val) -> list:
    return [p for item in val if (p := _coerce_blind_pair(item)) is not None]


def _nonempty_blind_pairs(val, default_val):
    clean = _clean_blind_pairs(val)
    return clean if clean else [list(p) for p in default_val]


def _coerce_list(val, default_val):
    if not isinstance(val, (list, tuple)):
        return [list(p) for p in default_val]
    return [] if len(val) == 0 else _nonempty_blind_pairs(val, default_val)


def coerce_value(val, default_val):
    if isinstance(default_val, bool):
        return _coerce_bool(val, default_val)
    if isinstance(default_val, float):
        return coerce_float(val, default_val)
    if isinstance(default_val, list):
        return _coerce_list(val, default_val)
    return str(val) if isinstance(default_val, str) else default_val


def apply_wheel_base_env(out: dict):
    raw = os.environ.get("NEATO_WHEEL_BASE", "").strip()
    if not raw:
        return
    try:
        wb = float(raw)
    except ValueError:
        return
    if 0.15 <= wb <= 0.45:
        out["wheel_base_m"] = wb


def _apply_env_float(out: dict, env_name: str, key: str, lo: float, hi: float):
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return
    try:
        val = float(raw)
    except ValueError:
        return
    if lo <= val <= hi:
        out[key] = val


def _apply_env_choice(out: dict, env_name: str, key: str, allowed: tuple):
    raw = os.environ.get(env_name, "").strip().lower()
    if raw in allowed:
        out[key] = raw


def apply_env_kinematics_defaults(out: dict):
    """Apply optional env overrides for wheelbase, chassis shape/radius, brush, laser offsets, and wall sensor."""
    _apply_env_choice(out, "NEATO_CHASSIS_SHAPE", "chassis_shape", ("d_shape", "round", "rect", "square", "rectangle"))
    if out.get("chassis_shape") in ("square", "rectangle"): out["chassis_shape"] = "rect"
    from robot_profiles_helpers import apply_env_shape_sensor_defaults; apply_env_shape_sensor_defaults(out)
    apply_wheel_base_env(out)
    _apply_env_float(out, "NEATO_CHASSIS_RADIUS_M", "chassis_radius_m", *_KIN_FLOAT_BOUNDS["chassis_radius_m"])
    _apply_env_float(out, "NEATO_LASER_X_OFFSET", "laser_x_offset", *_KIN_FLOAT_BOUNDS["laser_x_offset"])
    _apply_env_float(out, "NEATO_LASER_Y_OFFSET", "laser_y_offset", *_KIN_FLOAT_BOUNDS["laser_y_offset"])
    _apply_env_float(out, "NEATO_BRUSH_OFFSET_X_M", "brush_offset_x_m", *_KIN_FLOAT_BOUNDS["brush_offset_x_m"])
    _apply_env_float(out, "NEATO_BRUSH_WIDTH_M", "brush_width_m", *_KIN_FLOAT_BOUNDS["brush_width_m"])
    _apply_env_choice(out, "NEATO_WALL_SENSOR", "wall_sensor", ("right", "left", "none"))


def esphome_http_switch_enabled() -> bool:
    return os.environ.get("NEATO_ESPHOME_HTTP_SWITCH", "").strip().lower() in ("1", "true", "yes", "on")
def esphome_http_switch(host: str, action: str) -> bool:
    """Toggle an ESPHome nav2_bridge switch over LAN HTTP when Supervisor is unavailable."""
    clean_host = str(host or "").strip()
    if not clean_host:
        return False
    import http.client
    conn = None
    try:
        conn = http.client.HTTPConnection(clean_host, 80, timeout=2.0)
        conn.request("POST", f"/switch/nav2_bridge/{action}")
        resp = conn.getresponse()
        resp.read()
        return 200 <= int(resp.status) < 300
    except Exception:
        return False
    finally:
        if conn is not None:
            conn.close()


def resolved_kin_paths(path, mirror_path) -> tuple:
    """Resolve kinematics JSON paths dynamically from active_paths() when omitted."""
    if path is not None:
        return path, mirror_path
    from web.paths import active_paths, get_ha_mirror_dir
    ap = active_paths()
    if mirror_path is not None:
        return ap["kinematics_json"], mirror_path
    mirror_dir = get_ha_mirror_dir()
    return ap["kinematics_json"], (os.path.join(mirror_dir, "kinematics.json") if mirror_dir else "")


def _wall_side_code(wall_sensor: str) -> int:
    from chassis_geom import normalize_wall_sensor, wall_side_sign
    return wall_side_sign(normalize_wall_sensor({"wall_sensor": wall_sensor}))


def _optional_geom2_ints(stop_mm, vac_rearm, brush_rearm) -> str:
    parts = []
    for k, val in (("stop_mm", stop_mm), ("vac_rearm", vac_rearm), ("brush_rearm", brush_rearm)):
        if val is not None:
            parts.append(f" {k}={int(val)}")
    return "".join(parts)


def _blind_sector_pair(sectors, idx: int) -> str:
    if idx < len(sectors) and len(sectors[idx]) >= 2:
        return f" p{idx}_lo={int(sectors[idx][0]) % 360} p{idx}_hi={int(sectors[idx][1]) % 360}"
    return f" p{idx}_lo=-1 p{idx}_hi=-1"


def _format_blind_sector_fields(sectors, side_brush=None) -> str:
    base = "" if sectors is None else "".join(_blind_sector_pair(sectors, i) for i in range(4))
    sb_tok = "" if side_brush is None else f" side_brush={1 if side_brush else 0}"
    return f"{base}{sb_tok}"


def _geom_shape_code(nk: dict) -> int:
    sh = str(nk.get("chassis_shape", "")).strip().lower()
    if sh == "round":
        return 1
    return 2 if sh in ("rect", "square", "rectangle") else 0


def format_geom2_fields(
    nk: dict, max_lin: float, max_ang: float, lds_min_m: float, lds_max_m: float,
    cliff_mm: float = 80.0, clean_lin: float = None, edge_lin: float = None,
    stop_mm=None, vac_rearm=None, brush_rearm=None, side_brush=None,
) -> str:
    cw = 1 if nk.get("lds_is_cw") else 0
    shape_code = _geom_shape_code(nk)
    wall_side = _wall_side_code(nk.get("wall_sensor", "right"))
    mv = float(max_lin)
    cv = min(mv, 0.22) if clean_lin is None else float(clean_lin)
    ev = min(mv, 0.09) if edge_lin is None else float(edge_lin)
    opt = _optional_geom2_ints(stop_mm, vac_rearm, brush_rearm) + _format_blind_sector_fields(nk.get("blind_sectors_deg"), side_brush)
    return (
        f"#GEOM2 wb={nk['wheel_base_m']:.4f} dfx={nk['d_front_x']:.4f} "
        f"dhw={nk['d_half_w']:.4f} drr={nk['d_rear_r']:.4f} "
        f"lx={nk['laser_x_offset']:.4f} ly={nk['laser_y_offset']:.4f} "
        f"lds_lat={nk.get('lds_lat_offset_m', 0.0135):.4f} "
        f"wall0={nk['wall_sensor_zero_mm']:.2f} cw={cw} "
        f"corner_r={nk.get('corner_r', 0.018):.4f} "
        f"shape={shape_code} wall_side={wall_side} "
        f"max_v={mv:.3f} clean_v={cv:.3f} edge_v={ev:.3f} max_w={float(max_ang):.3f} "
        f"lds_min={int(round(float(lds_min_m) * 1000.0))} "
        f"lds_max={int(round(float(lds_max_m) * 1000.0))}{opt} "
        f"cliff_mm={float(cliff_mm):.1f}"
    )


def _deg_in_sector(dd: int, lo: int, hi: int) -> bool:
    return (lo <= dd <= hi) if lo <= hi else (dd >= lo or dd <= hi)


def angle_in_blind_sectors(deg: int, sectors) -> bool:
    dd = deg % 360
    eff = ((248, 258), (294, 302)) if sectors is None else sectors
    return any(len(p) >= 2 and _deg_in_sector(dd, int(p[0]) % 360, int(p[1]) % 360) for p in eff)


def try_load_json_file(candidate: str):
    if not (candidate and os.path.isfile(candidate)):
        return None
    try:
        with open(candidate, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _remove_tmp_quiet(path: str) -> None:
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


def mirror_json_atomic(mirror_path: str, norm: dict):
    from web.atomic_io import atomic_write_text
    try:
        atomic_write_text(mirror_path, json.dumps(norm, indent=2))
    except Exception:
        pass


def should_mirror_kin(eff_path: str, eff_mirror: str) -> bool:
    from web.atomic_io import same_dir
    if not eff_mirror:
        return False
    m_dir = os.path.dirname(os.path.abspath(eff_mirror))
    return os.path.isdir(m_dir) and not same_dir(m_dir, os.path.dirname(os.path.abspath(eff_path)))


def _is_unit_kv(parts: list) -> bool:
    return len(parts) >= 3 and parts[1].lower() in ("mv", "mm", "degc", "ma", "pct", "v")


def parse_kv_entry(out: dict, line: str):
    line = line.strip()
    if "," not in line:
        return
    parts = [p.strip() for p in line.split(",")]
    if _is_unit_kv(parts):
        out[parts[0]] = parts[-1]
    elif len(parts) >= 2:
        out[parts[0]] = parts[1]


_ROUND_STEP_KEYS = (("right_wall", "d_half_w"), ("front_wall", "d_front_x"), ("rear_wall", "d_rear_r"))


def _measured_round_keys(draft) -> tuple:
    if draft is None:
        return ("d_half_w", "d_front_x", "d_rear_r")
    return tuple(key for step, key in _ROUND_STEP_KEYS if draft.get(step))


def _round_dim_deltas(cand: dict, saved: dict, base_r: float, keys: tuple) -> list:
    return [float(cand[k]) for k in keys if k in cand and abs(float(cand[k]) - float(saved.get(k, base_r))) > 1e-5]


def sync_round_preview_radius(cand: dict, saved: dict, draft=None) -> None:
    if str(cand.get("chassis_shape", "")).strip().lower() != "round":
        return
    base_r = float(saved.get("chassis_radius_m", saved.get("d_half_w", 0.168)))
    deltas = _round_dim_deltas(cand, saved, base_r, _measured_round_keys(draft))
    r = round(max(deltas) if deltas else base_r, 4)
    cand["chassis_radius_m"] = cand["d_front_x"] = cand["d_half_w"] = cand["d_rear_r"] = cand["corner_r"] = r
    lx = float(cand.get("laser_x_offset", saved.get("laser_x_offset", 0.0)))
    cand["turret_to_front_m"] = round(max(0.05, r - lx), 4)
    cand["turret_to_rear_m"] = round(max(0.05, r + lx), 4)


def _restore_offset_if_unset(out: dict, raw: dict, key: str, env_name: str, val: float) -> None:
    if coerce_float(raw.get(key), None) is None and not os.environ.get(env_name, "").strip():
        out[key] = val


def zero_unset_round_laser_offsets(out: dict, raw) -> None:
    if not isinstance(raw, dict):
        return
    _restore_offset_if_unset(out, raw, "laser_x_offset", "NEATO_LASER_X_OFFSET", 0.0)
    _restore_offset_if_unset(out, raw, "laser_y_offset", "NEATO_LASER_Y_OFFSET", 0.0)


def _restore_dshape_laser_offsets(out: dict, raw) -> None:
    if not isinstance(raw, dict) or str(raw.get("chassis_shape") or "").strip().lower() != "d_shape":
        return
    _restore_offset_if_unset(out, raw, "laser_x_offset", "NEATO_LASER_X_OFFSET", -0.0929)
    _restore_offset_if_unset(out, raw, "laser_y_offset", "NEATO_LASER_Y_OFFSET", -0.0007)


def _round_radius_from_raw(out: dict, raw) -> float:
    if isinstance(raw, dict) and coerce_float(raw.get("chassis_radius_m"), None) is None and coerce_float(raw.get("d_half_w"), None) is not None:
        return float(out["d_half_w"])
    return float(out["chassis_radius_m"])


def sync_derived_turret_dims(out: dict, raw=None) -> dict:
    from chassis_geom import normalize_chassis_shape, normalize_wall_sensor
    out["chassis_shape"] = normalize_chassis_shape(out)
    out["wall_sensor"] = normalize_wall_sensor(out)
    from robot_profiles_helpers import sync_unset_shape_lat_offset
    if out["chassis_shape"] == "round":
        r = _round_radius_from_raw(out, raw)
        out["chassis_radius_m"] = out["d_front_x"] = out["d_half_w"] = out["d_rear_r"] = out["corner_r"] = r
        zero_unset_round_laser_offsets(out, raw)
    else:
        _restore_dshape_laser_offsets(out, raw)
    sync_unset_shape_lat_offset(out, raw)
    lx = float(out.get("laser_x_offset", 0.0))
    out["turret_to_front_m"] = round(max(0.05, float(out["d_front_x"]) - lx), 4)
    out["turret_to_rear_m"] = round(max(0.05, float(out["d_rear_r"]) + lx), 4)
    return out


def _bounded_env_float(env_name: str, default: float, lo: float, hi: float) -> float:
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
    except ValueError:
        return default
    return max(lo, min(hi, val)) if math.isfinite(val) else default


def require_wheel_positions(mot: dict, step: int) -> tuple:
    raw_l, raw_r = mot.get("LeftWheel_PositionInMM"), mot.get("RightWheel_PositionInMM")
    if raw_l is None or raw_r is None: raise RuntimeError(f"Missing wheel encoder readings at spin step {step}")
    try: return int(raw_l), int(raw_r)
    except (TypeError, ValueError) as exc: raise RuntimeError(f"Invalid wheel encoder readings at spin step {step}") from exc
def _finite_float_or(val, default: float) -> float:
    try: fv = float(val)
    except (TypeError, ValueError): return default
    return fv if math.isfinite(fv) else default


def _clamp_lds_mm_from_tuning(t: dict):
    if "lds_min_range_m" not in t and "lds_max_range_m" not in t:
        return None
    r_min = max(0.05, min(1.0, _finite_float_or(t.get("lds_min_range_m", 0.14), 0.14)))
    r_max = max(max(1.0, r_min + 0.5), min(30.0, _finite_float_or(t.get("lds_max_range_m", 5.0), 5.0)))
    return int(round(r_min * 1000.0)), int(round(r_max * 1000.0))


def _active_robot_lds_bounds():
    try:
        from robot_profiles import get_active_robot
        from robot_profiles_helpers import has_robots_file
        if not has_robots_file():
            return None
        return _clamp_lds_mm_from_tuning(get_active_robot().get("tuning") or {})
    except Exception:
        return None


def _env_lds_mm_bounds() -> tuple:
    active = _active_robot_lds_bounds()
    if active is not None:
        return active
    r_min = _bounded_env_float("NEATO_LDS_MIN_RANGE_M", 0.14, 0.05, 1.0)
    r_max = _bounded_env_float("NEATO_LDS_MAX_RANGE_M", 5.0, max(1.0, r_min + 0.5), 30.0)
    return int(round(r_min * 1000.0)), int(round(r_max * 1000.0))


def wall_lds_mm_window(base_max: float, ext_m: float = 0.0) -> tuple:
    lo, hi = _env_lds_mm_bounds()
    bm = max(float(base_max), float(lo) + 10.0, (float(ext_m) + 0.15) * 1000.0)
    eff_hi = min(float(hi), max(bm, float(lo) + float(base_max) - 140.0))
    return float(lo), max(float(lo), eff_hi)


def draft_half_w_mm(rw, saved: dict) -> float:
    if rw and "d_half_w_est_m" in rw:
        return float(rw["d_half_w_est_m"]) * 1000.0
    if rw and "right_wall_lds_mm" in rw:
        return float(rw["right_wall_lds_mm"])
    return saved["d_half_w"] * 1000.0


def lds_tuple_valid(err: int, dist: int, min_mm: int = None, max_mm: int = None) -> bool:
    lo, hi = _env_lds_mm_bounds()
    eff_lo = lo if min_mm is None else int(min_mm)
    eff_hi = hi if max_mm is None else int(max_mm)
    return err == 0 and eff_lo <= dist <= eff_hi


def recv_chunk_into(sock: socket.socket, buf: bytearray) -> bool:
    try:
        chunk = sock.recv(4096)
    except socket.timeout:
        return True
    if not chunk:
        raise ConnectionError("TCP connection closed by ESP32 bridge")
    buf.extend(chunk)
    return True


def drain_socket_once(sock: socket.socket) -> bool:
    try:
        return bool(sock.recv(4096))
    except socket.timeout:
        return False


def try_connect_once(host: str, port: int):
    try:
        return socket.create_connection((host, port), timeout=2.0)
    except OSError:
        time.sleep(0.4)
        return None


def safe_send_close_cmd(cal, sock, buf, cmd: str):
    try:
        cal._send_cmd(sock, buf, cmd, timeout=2.0)
    except Exception:
        pass


def read_wall_sensor_sample(cal, sock, buf):
    analog = cal._parse_kv_fn(cal._send_cmd(sock, buf, "GetAnalogSensors"))
    val = analog.get("WallSensorInMM") or analog.get("WallSensor")
    return float(val) if val is not None else None
