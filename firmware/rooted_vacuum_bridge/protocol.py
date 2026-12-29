# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""CordySweeps TCP:9100 Bridge Protocol v3 session handler for rooted Linux vacuums."""

import math
import time

FRAME_DELIM = "\x1A"


def _wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a)) if math.isfinite(a) else 0.0


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _safe_float(raw: str, default: float = 0.0) -> float:
    try:
        v = float(raw)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _safe_int(raw: str, default: int = 0) -> int:
    try:
        return int(round(float(raw)))
    except (TypeError, ValueError):
        return default


def format_caps_frame(caps: dict) -> str:
    """Format a #CAPS capability response matching the CordySweeps driver parser."""
    return (
        f"#CAPS gen={int(caps.get('gen', 0))} tap={int(bool(caps.get('tap', False)))} "
        f"accel={int(bool(caps.get('accel', False)))} analog={int(bool(caps.get('analog', False)))} "
        f"wall={int(bool(caps.get('wall', False)))} side_brush={int(bool(caps.get('side_brush', True)))} "
        f"roam={int(bool(caps.get('roam', False)))} proto={int(caps.get('proto', 3))}"
    )


def format_charger_reply(batt: dict) -> str:
    """Format a GetCharger CSV response compatible with driver and standby polling."""
    fuel = _clamp(float(batt.get("fuel_pct", 0.0)), 0.0, 100.0)
    ep = 1 if int(batt.get("ext_pwr", 0)) else 0
    chg = 1 if int(batt.get("charging_active", 0)) else 0
    vext = max(0.0, float(batt.get("vext_v", 0.0)))
    return f"FuelPercent,{fuel:.1f} ExtPwrPresent,{ep} ChargingActive,{chg} VExtV,{vext:.2f}"


def format_telem_frame(odom: tuple, sensors: dict, batt: dict, mode: int, wp_idx: int, ts_ms: int = 0) -> str:
    """Format a timestamped #T telemetry frame for CordySweepsDriver FrameParserMixin."""
    ox, oy, oth, vx, vth = odom
    bmask = max(0, min(63, int(sensors.get("bmask", 0))))
    wd = 1 if sensors.get("wheel_drops") else 0
    ep = 1 if int(batt.get("ext_pwr", 0)) else 0
    fuel = _clamp(float(batt.get("fuel_pct", 0.0)), 0.0, 100.0)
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


def _parse_path_points(arg: str) -> list:
    pts = []
    for tok in arg.split(";"):
        if "," not in tok:
            continue
        xs, ys = tok.split(",", 1)
        pts.append((_safe_float(xs), _safe_float(ys)))
    return pts


class BridgeProtocolSession:
    """Stateful protocol v3 command parser, safety interlock, and motion stepper."""

    def __init__(self, adapter):
        self.adapter = adapter
        self.auto_mode = False
        self.test_mode = False
        self.profile = "TRANSIT"
        self.max_lin = 0.22
        self.edge_lin = 0.12
        self.max_ang = 0.75
        self.mode = 0
        self.wp_idx = -1
        self._scan_seq = 0
        self._cliff_hold = False
        self._wheel_drop_hold = False
        self._prev_bmask = 0
        self._motion = None
        self._path_wps = []
        self._exact_handlers = self._build_exact_handlers()
        self._prefix_handlers = self._build_prefix_handlers()

    def _build_exact_handlers(self) -> dict:
        return {
            "#PING": lambda: ["#PONG"],
            "#CAPS": lambda: [format_caps_frame(self.adapter.capabilities())],
            "GetCharger": lambda: [format_charger_reply(self.adapter.read_battery())],
            "TestMode On": self._cmd_test_on,
            "TestMode Off": self._cmd_test_off,
            "SetLDSRotation On": self._cmd_lds_on,
            "SetLDSRotation Off": self._cmd_lds_off,
            "#AUTO ON": self._cmd_auto_on,
            "#AUTO OFF": self._cmd_auto_off,
            "#LDS_ON": self._cmd_lds_on,
            "#STOP": self._cmd_stop,
            "#STOP_WHEELS": self._cmd_stop_wheels,
            "#CLEAR_ERR": self._cmd_clear_err,
            "Clean Stop": self._cmd_stop,
        }

    def _build_prefix_handlers(self) -> list:
        return [
            ("#PROFILE ", self._cmd_profile),
            ("#GEOM2 ", self._cmd_geom2),
            ("#GEOM ", lambda _a: ["#ACK GEOM"]),
            ("#TF ", lambda _a: ["#ACK TF"]),
            ("#VEL ", self._cmd_vel),
            ("#VAC ", self._cmd_vac),
            ("#BRUSH ", self._cmd_brush),
            ("#SIDE_BRUSH ", self._cmd_side_brush),
            ("#MOVE ", self._cmd_move),
            ("#ROTATE_REL ", self._cmd_rotate_rel),
            ("#ROTATE ", self._cmd_rotate),
            ("#PATH ", self._cmd_path),
            ("#EDGE_HOLD", lambda _a: ["#ACK EDGE_HOLD"]),
            ("#DOCK_BACK", self._cmd_dock_back),
            ("#DOCK_STEER ", self._cmd_dock_steer),
            ("SetMotor ", lambda _a: ["#ACK MOTOR"]),
        ]

    def on_disconnect(self) -> None:
        self.auto_mode = False
        self.mode = 0
        self.wp_idx = -1
        self._motion = None
        self._path_wps = []
        self.adapter.stop_all()

    def _sync_single_hazard(self, sensors: dict, key: str, flag_attr: str, event: str, events: list) -> None:
        if sensors.get(key) and not getattr(self, flag_attr):
            setattr(self, flag_attr, True)
            self._halt_on_hazard()
            events.append(event)

    def _sync_hazards(self) -> list:
        sensors = self.adapter.read_sensors()
        events = []
        bmask = int(sensors.get("bmask", 0))
        if bmask and not self._prev_bmask:
            events.append(f"#E BUMPER {bmask}")
        self._prev_bmask = bmask
        self._sync_single_hazard(sensors, "cliff", "_cliff_hold", "#E CLIFF_HOLD", events)
        self._sync_single_hazard(sensors, "wheel_drops", "_wheel_drop_hold", "#E WHEEL_DROP", events)
        return events

    def _halt_on_hazard(self) -> None:
        self._motion = None
        self._path_wps = []
        self.mode = 0
        self.adapter.stop_all()

    def _hazard_active(self) -> str:
        sensors = self.adapter.read_sensors()
        if sensors.get("cliff") or self._cliff_hold:
            self._cliff_hold = True
            return "#E CLIFF_HOLD"
        if sensors.get("wheel_drops") or self._wheel_drop_hold:
            self._wheel_drop_hold = True
            return "#E WHEEL_DROP"
        return ""

    def _dispatch_prefix_cmd(self, line: str) -> list:
        for pfx, fn in self._prefix_handlers:
            if line.startswith(pfx):
                return fn(line[len(pfx):].strip())
        return [f"#E UNKNOWN_CMD {line[:40]}"]

    def handle_line(self, raw_line: str) -> list:
        line = str(raw_line or "").strip()
        if not line:
            return []
        exact = self._exact_handlers.get(line)
        return exact() if exact is not None else self._dispatch_prefix_cmd(line)

    def _cmd_test_on(self) -> list:
        self.test_mode = True
        return ["#ACK TEST_ON"]

    def _cmd_test_off(self) -> list:
        self.test_mode = False
        return ["#ACK TEST_OFF"]

    def _cmd_lds_on(self) -> list:
        self.adapter.set_lidar_running(True)
        return ["#ACK LDS_ON"]

    def _cmd_lds_off(self) -> list:
        self.adapter.set_lidar_running(False)
        return ["#ACK LDS_OFF"]

    def _cmd_auto_on(self) -> list:
        self.auto_mode = True
        return ["#ACK AUTO_ON"]

    def _cmd_auto_off(self) -> list:
        self.on_disconnect()
        return ["#ACK AUTO_OFF"]

    def _cmd_stop(self) -> list:
        self._motion = None
        self._path_wps = []
        self.mode = 0
        self.adapter.stop_all()
        return ["#ACK STOP"]

    def _cmd_stop_wheels(self) -> list:
        self._motion = None
        self._path_wps = []
        self.mode = 0
        self.adapter.set_wheel_velocity(0.0, 0.0)
        return ["#ACK STOP_WHEELS"]

    def _cmd_clear_err(self) -> list:
        self._cliff_hold = False
        self._wheel_drop_hold = False
        self.adapter.clear_error()
        return ["#ACK CLEAR_ERR"]

    def _cmd_profile(self, arg: str) -> list:
        tok = arg.strip().upper()
        if tok in ("TRANSIT", "CLEAN", "EDGE"):
            self.profile = tok
            return [f"#ACK PROFILE {tok}"]
        return [f"#E BAD_PROFILE {tok}"]

    def _cmd_geom2(self, arg: str) -> list:
        parts = arg.split()
        if len(parts) >= 3:
            self.max_lin = max(0.05, min(1.0, _safe_float(parts[0], self.max_lin)))
            self.edge_lin = max(0.03, min(0.5, _safe_float(parts[1], self.edge_lin)))
            self.max_ang = max(0.20, min(3.0, _safe_float(parts[2], self.max_ang)))
        return ["#ACK GEOM2"]

    def _cmd_motor(self, kind: str, val: int, setter) -> list:
        if val > 0 and self._hazard_active():
            return [f"#E MOTOR_INTERLOCK {kind}"]
        setter(val)
        return [f"#ACK {kind.upper()}"]

    def _cmd_vac(self, arg: str) -> list:
        return self._cmd_motor("vac", max(0, min(100, _safe_int(arg))), self.adapter.set_vacuum)

    def _cmd_brush(self, arg: str) -> list:
        return self._cmd_motor("brush", max(0, _safe_int(arg)), self.adapter.set_brush)

    def _cmd_side_brush(self, arg: str) -> list:
        return self._cmd_motor("side_brush", max(0, min(100, _safe_int(arg))), self.adapter.set_side_brush)

    def _cmd_vel(self, arg: str) -> list:
        parts = arg.split()
        if len(parts) < 2:
            return ["#E BAD_VEL"]
        haz = self._hazard_active()
        if haz:
            return [haz]
        lin = _clamp(_safe_float(parts[0]), -self.max_lin, self.max_lin)
        ang = _clamp(_safe_float(parts[1]), -self.max_ang, self.max_ang)
        self._motion = None
        self.adapter.set_wheel_velocity(lin, ang)
        return []

    def _start_move_cmd(self, kind: str, dist: float, speed: float, mode: int) -> list:
        haz = self._hazard_active()
        if haz:
            return [haz]
        ox, oy, oth, _vx, _vth = self.adapter.read_odometry()
        self.mode = mode
        self._motion = {"kind": kind, "x0": ox, "y0": oy, "th0": oth, "target": dist, "speed": speed}
        return [f"#ACK {kind.upper()}"]

    def _cmd_move(self, arg: str) -> list:
        parts = arg.split()
        dist = _safe_float(parts[0]) if parts else 0.0
        spd = _clamp(abs(_safe_float(parts[1], self.max_lin)) if len(parts) >= 2 else self.max_lin, 0.02, self.max_lin)
        return self._start_move_cmd("move", dist, spd, 2)

    def _cmd_rotate(self, arg: str) -> list:
        parts = arg.split()
        target = _wrap_angle(_safe_float(parts[0])) if parts else 0.0
        spd = _clamp(abs(_safe_float(parts[1], self.max_ang)) if len(parts) >= 2 else self.max_ang, 0.10, self.max_ang)
        return self._start_move_cmd("rotate_abs", target, spd, 3)

    def _cmd_rotate_rel(self, arg: str) -> list:
        parts = arg.split()
        delta = _safe_float(parts[0]) if parts else 0.0
        spd = _clamp(abs(_safe_float(parts[1], self.max_ang)) if len(parts) >= 2 else self.max_ang, 0.10, self.max_ang)
        return self._start_move_cmd("rotate_rel", delta, spd, 3)

    def _cmd_path(self, arg: str) -> list:
        haz = self._hazard_active()
        if haz:
            return [haz]
        wps = _parse_path_points(arg)
        if not wps:
            return ["#E BAD_PATH"]
        self._path_wps = wps
        self.wp_idx = 0
        self.mode = 1
        self._motion = {"kind": "path"}
        return [f"#ACK PATH {len(wps)}"]

    def _cmd_dock_back(self, arg: str) -> list:
        parts = arg.split()
        spd = _clamp(abs(_safe_float(parts[0], 0.05)) if parts else 0.05, 0.02, 0.12)
        return self._start_move_cmd("dock_back", -0.80, spd, 4)

    def _cmd_dock_steer(self, arg: str) -> list:
        parts = arg.split()
        ang = _clamp(_safe_float(parts[0]) if parts else 0.0, -0.45, 0.45)
        spd = _clamp(abs(_safe_float(parts[1], 0.04)) if len(parts) >= 2 else 0.04, 0.02, 0.10)
        self.adapter.set_wheel_velocity(-spd, ang)
        return []

    def _finish_motion(self, event: str) -> list:
        self._motion = None
        self.mode = 0
        self.adapter.set_wheel_velocity(0.0, 0.0)
        return [event]

    def _step_linear_move(self, m: dict, odom: tuple) -> list:
        ox, oy, _oth, _vx, _vth = odom
        travel = math.hypot(ox - m["x0"], oy - m["y0"])
        if travel >= abs(m["target"]):
            return self._finish_motion("#E MOVE_DONE")
        sign = 1.0 if m["target"] >= 0.0 else -1.0
        self.adapter.set_wheel_velocity(sign * m["speed"], 0.0)
        return []

    def _step_rotate_move(self, m: dict, odom: tuple) -> list:
        oth = odom[2]
        goal = _wrap_angle(m["th0"] + m["target"]) if m["kind"] == "rotate_rel" else m["target"]
        err = _wrap_angle(goal - oth)
        if abs(err) <= 0.03:
            return self._finish_motion("#E ROTATE_DONE")
        self.adapter.set_wheel_velocity(0.0, math.copysign(m["speed"], err))
        return []

    def _step_dock_back(self, m: dict) -> list:
        if int(self.adapter.read_battery().get("ext_pwr", 0)) == 1:
            return self._finish_motion("#E DOCK_OK")
        self.adapter.set_wheel_velocity(-m["speed"], 0.0)
        return []

    def _step_path(self, odom: tuple) -> list:
        if not self._path_wps:
            return self._finish_motion("#E REACHED")
        ox, oy, oth = odom[0], odom[1], odom[2]
        tx, ty = self._path_wps[0]
        dist = math.hypot(tx - ox, ty - oy)
        if dist <= 0.05:
            self._path_wps.pop(0)
            self.wp_idx += 1
            return self._finish_motion("#E REACHED") if not self._path_wps else []
        ang_err = _wrap_angle(math.atan2(ty - oy, tx - ox) - oth)
        lin = self.max_lin if abs(ang_err) < 0.5 else 0.0
        self.adapter.set_wheel_velocity(lin, _clamp(ang_err * 1.5, -self.max_ang, self.max_ang))
        return []

    def _dispatch_active_motion(self, odom: tuple) -> list:
        kind = self._motion["kind"]
        if kind == "move":
            return self._step_linear_move(self._motion, odom)
        if kind in ("rotate_abs", "rotate_rel"):
            return self._step_rotate_move(self._motion, odom)
        return self._step_dock_back(self._motion) if kind == "dock_back" else self._step_path(odom)

    def tick_motion(self, dt_s: float) -> list:
        """Advance simulator step (if supported), enforce hazards, and progress active motion."""
        events = self._sync_hazards()
        step_fn = getattr(self.adapter, "step", None)
        if callable(step_fn):
            step_fn(dt_s)
        return events if (events or self._motion is None) else self._dispatch_active_motion(self.adapter.read_odometry())

    def build_telem_frame(self) -> str:
        ts_ms = int(time.monotonic() * 1000) & 0xFFFFFFFF
        return format_telem_frame(self.adapter.read_odometry(), self.adapter.read_sensors(), self.adapter.read_battery(), self.mode, self.wp_idx, ts_ms=ts_ms)

    def build_scan_frame(self) -> str:
        self._scan_seq += 1
        return format_scan_frame(self._scan_seq, self.adapter.read_odometry(), self.adapter.read_sensors(), self.adapter.read_scan())
