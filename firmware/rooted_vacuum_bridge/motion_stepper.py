# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Closed-loop motion stepper and protocol frame formatters for rooted-vacuum bridge."""

import math


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a)) if math.isfinite(a) else 0.0


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def safe_float(raw: str, default: float = 0.0) -> float:
    try:
        v = float(raw)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def safe_int(raw: str, default: int = 0) -> int:
    try:
        v = float(raw)
        return int(round(v)) if math.isfinite(v) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _parse_xy_token(tok: str):
    if "," not in tok:
        return None
    xs, ys = tok.split(",", 1)
    try:
        xv, yv = float(xs), float(ys)
    except (TypeError, ValueError):
        return None
    return (xv, yv) if (math.isfinite(xv) and math.isfinite(yv)) else None


def _valid_path_header(tokens: list) -> bool:
    try:
        int(tokens[0])
        return math.isfinite(float(tokens[1]))
    except (TypeError, ValueError):
        return False


def parse_path_points(arg: str) -> list:
    """Parse driver `#PATH <flags> <final_yaw> <x1,y1> <x2,y2> ...` waypoints."""
    tokens = arg.split()
    if len(tokens) < 3 or not _valid_path_header(tokens):
        return []
    pts = []
    for tok in tokens[2:]:
        xy = _parse_xy_token(tok)
        if xy is None:
            return []
        pts.append(xy)
    return pts


def parse_geom2_kv(arg: str, cur: dict) -> dict:
    """Parse `#GEOM2 key=val ...` overrides while ignoring unknown keys."""
    out = dict(cur)
    for tok in arg.split():
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        _apply_geom2_key(out, k.strip().lower(), v.strip())
    return out


_GEOM2_FLOAT_BOUNDS = {
    "max_v": ("max_lin", 0.05, 1.0),
    "clean_v": ("clean_lin", 0.04, 0.8),
    "edge_v": ("edge_lin", 0.03, 0.5),
    "max_w": ("max_ang", 0.20, 3.0),
}


def _apply_geom2_key(out: dict, key: str, raw: str) -> None:
    if (spec := _GEOM2_FLOAT_BOUNDS.get(key)) is not None:
        attr, lo, hi = spec
        out[attr] = clamp(safe_float(raw, out[attr]), lo, hi)
    elif key == "side_brush":
        out["side_brush_enabled"] = raw.lower() in ("1", "true", "yes", "on")


def format_caps_frame(caps: dict) -> str:
    """Format a #CAPS capability response matching the CordySweeps driver parser."""
    return (
        f"#CAPS gen={int(caps.get('gen', 0))} tap={int(bool(caps.get('tap', False)))} "
        f"accel={int(bool(caps.get('accel', False)))} analog={int(bool(caps.get('analog', False)))} "
        f"wall={int(bool(caps.get('wall', False)))} side_brush={int(bool(caps.get('side_brush', True)))} "
        f"roam={int(bool(caps.get('roam', False)))} proto={int(caps.get('proto', 3))}"
    )


def format_charger_reply(batt: dict) -> str:
    """Format a newline-separated GetCharger CSV reply for driver and standby parsers."""
    fuel = clamp(float(batt.get("fuel_pct", 0.0)), 0.0, 100.0)
    ep = 1 if int(batt.get("ext_pwr", 0)) else 0
    chg = 1 if int(batt.get("charging_active", 0)) else 0
    vext = max(0.0, float(batt.get("vext_v", 0.0)))
    return f"FuelPercent,{fuel:.1f}\nExtPwrPresent,{ep}\nChargingActive,{chg}\nVExtV,{vext:.2f}"


def _bit(bmask: int, mask: int) -> int:
    return 1 if (bmask & mask) else 0


def format_digital_sensors_reply(sensors: dict) -> str:
    """Format a newline-separated GetDigitalSensors reply for Tier-2 reconnect checks."""
    bmask = max(0, min(63, int(sensors.get("bmask", 0))))
    wd = 1 if sensors.get("wheel_drops") else 0
    return (
        f"SNSR_LEFT_WHEEL_EXTENDED,{wd}\n"
        f"SNSR_RIGHT_WHEEL_EXTENDED,{wd}\n"
        f"LSIDEBIT,{_bit(bmask, 1)}\n"
        f"LFRONTBIT,{_bit(bmask, 2)}\n"
        f"RFRONTBIT,{_bit(bmask, 4)}\n"
        f"RSIDEBIT,{_bit(bmask, 8)}"
    )


def format_telem_frame(odom: tuple, sensors: dict, batt: dict, mode: int, wp_idx: int, ts_ms: int = 0) -> str:
    """Format a timestamped #T telemetry frame for CordySweepsDriver FrameParserMixin."""
    ox, oy, oth, vx, vth = odom
    bmask = max(0, min(63, int(sensors.get("bmask", 0))))
    wd = 1 if sensors.get("wheel_drops") else 0
    ep = 1 if int(batt.get("ext_pwr", 0)) else 0
    fuel = clamp(float(batt.get("fuel_pct", 0.0)), 0.0, 100.0)
    vext = max(0.0, float(batt.get("vext_v", 0.0)))
    vac_rpm = int(sensors.get("vac_rpm", 0))
    brush_rpm = int(sensors.get("brush_rpm", 0))
    wall_mm = float(sensors.get("wall_mm", -1.0))
    pitch = float(sensors.get("pitch_deg", 0.0))
    roll = float(sensors.get("roll_deg", 0.0))
    return (
        f"#T {int(ts_ms) & 0xFFFFFFFF} {ox:.4f} {oy:.4f} {oth:.4f} {vx:.3f} {vth:.3f} "
        f"{bmask} {wd} {ep} {fuel:.1f} {int(mode)} {int(wp_idx)} "
        f"{vext:.2f} {vac_rpm} {brush_rpm} {wall_mm:.1f} -1.0 {pitch:.2f} {roll:.2f}"
    )


def format_scan_frame(seq: int, odom: tuple, sensors: dict, points: list) -> str:
    """Format a #S LIDAR scan frame with header pose, tilt, and deg:mm pairs."""
    ox, oy, oth = odom[0], odom[1], odom[2]
    pitch = float(sensors.get("pitch_deg", 0.0))
    roll = float(sensors.get("roll_deg", 0.0))
    pts = ",".join(f"{int(d)}:{int(mm)}" for d, mm in points if 0 <= int(d) < 360 and int(mm) > 0)
    return f"#S {int(seq)} {ox:.4f} {oy:.4f} {oth:.4f} {pitch:.2f} {roll:.2f}|{pts}"


def step_linear_move(session, m: dict, odom: tuple) -> list:
    travel = math.hypot(odom[0] - m["x0"], odom[1] - m["y0"])
    if travel >= abs(m["target"]):
        return session._finish_motion("#E MOVE_DONE")
    sign = 1.0 if m["target"] >= 0.0 else -1.0
    session.adapter.set_wheel_velocity(sign * m["speed"], 0.0)
    return []


def step_rotate_move(session, m: dict, odom: tuple) -> list:
    goal = wrap_angle(m["th0"] + m["target"]) if m["kind"] == "rotate_rel" else m["target"]
    err = wrap_angle(goal - odom[2])
    if abs(err) <= 0.03:
        return session._finish_motion("#E ROTATE_DONE")
    session.adapter.set_wheel_velocity(0.0, math.copysign(m["speed"], err))
    return []


def _should_emit_bumper(bmask: int, prev_bmask: int, was_dock: bool, active_motion: bool) -> bool:
    if bmask & ~prev_bmask:
        return True
    return bool(bmask and active_motion and not was_dock)


def bumper_dock_events(bmask: int, prev_bmask: int, was_dock: bool, docked_pwr: bool, active_motion: bool = False) -> list:
    out = [f"#E BUMPER {bmask}"] if _should_emit_bumper(bmask, prev_bmask, was_dock, active_motion) else []
    if bmask and was_dock and not docked_pwr:
        out.append("#E DOCK_MISS")
    return out


def clamp_dock_steer_target(backed: float, rem_m: float, init_max_m: float) -> float:
    hard_cap = min(float(init_max_m) + 0.12, 1.50)
    return -clamp(backed + rem_m, min(backed + 0.06, hard_cap), hard_cap)


def dock_steer_ang_vel(hold_yaw: float, cur_yaw: float) -> float:
    return clamp(1.8 * wrap_angle(hold_yaw - cur_yaw), -0.22, 0.22)


def step_dock_back(session, m: dict, odom: tuple) -> list:
    if session._docked_power_active():
        session._halt_on_hazard()
        return ["#E DOCKED"]
    travel = math.hypot(odom[0] - m["x0"], odom[1] - m["y0"])
    if travel >= abs(m["target"]):
        return session._finish_motion("#E DOCK_MISS")
    w = dock_steer_ang_vel(float(m.get("hold_yaw", m["th0"])), odom[2])
    session.adapter.set_wheel_velocity(-m["speed"], w)
    return []


def _path_lin_speed(session, ang_err: float) -> float:
    if abs(ang_err) >= 0.5:
        return 0.0
    speeds = {"EDGE": session.edge_lin, "CLEAN": getattr(session, "clean_lin", session.max_lin)}
    return speeds.get(session.profile, session.max_lin)


def step_path_follow(session, odom: tuple) -> list:
    if not session._path_wps:
        return session._finish_motion("#E REACHED")
    tx, ty = session._path_wps[0]
    if math.hypot(tx - odom[0], ty - odom[1]) <= 0.05:
        session._path_wps.pop(0)
        session.wp_idx += 1
        return session._finish_motion("#E REACHED") if not session._path_wps else []
    ang_err = wrap_angle(math.atan2(ty - odom[1], tx - odom[0]) - odom[2])
    lin = _path_lin_speed(session, ang_err)
    session.adapter.set_wheel_velocity(lin, clamp(ang_err * 1.5, -session.max_ang, session.max_ang))
    return []
