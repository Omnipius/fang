# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""CordySweeps TCP:9100 Bridge Protocol v3 session handler for rooted Linux vacuums."""

import math
import time

try:
    from .motion_stepper import (
        bumper_dock_events,
        clamp,
        clamp_dock_steer_target,
        dock_steer_ang_vel,
        format_caps_frame,
        format_charger_reply,
        format_digital_sensors_reply,
        format_scan_frame,
        format_telem_frame,
        parse_geom2_kv,
        parse_path_points,
        safe_float,
        safe_int,
        step_dock_back,
        step_linear_move,
        step_path_follow,
        step_rotate_move,
        wrap_angle,
    )
except ImportError:
    from motion_stepper import (
        bumper_dock_events,
        clamp,
        clamp_dock_steer_target,
        dock_steer_ang_vel,
        format_caps_frame,
        format_charger_reply,
        format_digital_sensors_reply,
        format_scan_frame,
        format_telem_frame,
        parse_geom2_kv,
        parse_path_points,
        safe_float,
        safe_int,
        step_dock_back,
        step_linear_move,
        step_path_follow,
        step_rotate_move,
        wrap_angle,
    )

FRAME_DELIM = "\x1A"
_MAX_UNDOCK_MOVE_M = 0.60


def _is_bounded_undock_move(kind: str, dist: float) -> bool:
    return kind == "move" and 0.0 < float(dist) <= _MAX_UNDOCK_MOVE_M


def _parse_speed_mms(parts: list, idx: int, default_mps: float, lo: float, hi: float) -> float:
    if len(parts) <= idx:
        return clamp(default_mps, lo, hi)
    raw = abs(safe_float(parts[idx], 0.0))
    return clamp(default_mps if raw <= 0.0 else (raw / 1000.0), lo, hi)


def _parse_rot_speed(parts: list, default_ang: float) -> float:
    if len(parts) < 2:
        return default_ang
    raw = abs(safe_float(parts[1], 0.0))
    return default_ang if raw <= 0.0 else clamp(raw, 0.10, default_ang)


class BridgeProtocolSession:
    """Stateful protocol v3 command parser, safety interlock, and motion stepper."""

    def __init__(self, adapter):
        self.adapter = adapter
        self.auto_mode = False
        self.passive_mode = False
        self.test_mode = False
        self.profile = "TRANSIT"
        self.max_lin = 0.22
        self.clean_lin = 0.20
        self.edge_lin = 0.12
        self.max_ang = 0.75
        self.side_brush_enabled = True
        self.mode = 0
        self.wp_idx = -1
        self._scan_seq = 0
        self._cliff_hold = self._cliff_reported = False
        self._wheel_drop_hold = self._wheel_drop_reported = False
        self._hw_disc_emitted = False
        self._active_motors = set()
        self._wheels_active = False
        self._prev_bmask = 0
        self._motion = None
        self._path_wps = []
        self._exact_handlers = self._build_exact_handlers()
        self._prefix_handlers = self._build_prefix_handlers()

    def _build_exact_handlers(self) -> dict:
        return {
            "#PING": lambda: ["#PONG"],
            "#KEEPALIVE": lambda: [],
            "#ROAM_CHECK": lambda: ["#ACK ROAM_CHECK"],
            "#CAPS": lambda: [format_caps_frame(self.adapter.capabilities())],
            "GetCharger": lambda: [format_charger_reply(self.adapter.read_battery())],
            "GetDigitalSensors": lambda: [format_digital_sensors_reply(self._sensors_with_holds())],
            "TestMode On": self._cmd_test_on,
            "TestMode Off": self._cmd_test_off,
            "SetLDSRotation On": self._cmd_lds_on,
            "SetLDSRotation Off": self._cmd_lds_off,
            "#AUTO ON": self._cmd_auto_on,
            "#AUTO OFF": self._cmd_auto_off,
            "#PASSIVE ON": self._cmd_passive_on,
            "#PASSIVE OFF": self._cmd_passive_off,
            "#LDS_ON": self._cmd_lds_on,
            "#STOP": self._cmd_stop,
            "#STOP_WHEELS": self._cmd_stop_wheels,
            "#CLEAR_ERR": self._cmd_clear_err,
            "#UART_RECOVER": self._cmd_uart_recover,
            "#PATH": lambda: (self._halt_wheels_only(), ["#E BAD_PATH"])[1],
            "#DOCK_BACK": lambda: self._cmd_dock_back(""),
            "#EDGE_HOLD": lambda: ["#ACK EDGE_HOLD"],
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
            ("#EDGE_HOLD ", lambda _a: ["#ACK EDGE_HOLD"]),
            ("#DOCK_BACK ", self._cmd_dock_back),
            ("#DOCK_STEER ", self._cmd_dock_steer),
            ("SetMotor ", lambda _a: ["#ACK MOTOR"]),
        ]

    def streaming_enabled(self) -> bool:
        return bool(self.auto_mode or self.passive_mode)

    def is_motion_or_motor_active(self) -> bool:
        return bool(self._active_motors or self._wheels_active or self._motion is not None)

    def on_client_connected(self) -> None:
        self._hw_disc_emitted = self._cliff_reported = self._wheel_drop_reported = False

    def on_disconnect(self) -> None:
        self.auto_mode = False
        self.passive_mode = False
        self._active_motors.clear()
        self._wheels_active = False
        self._hw_disc_emitted = False
        self.mode = 0
        self.wp_idx = -1
        self._motion = None
        self._path_wps = []
        self.adapter.stop_all()

    def _sync_single_hazard(self, sensors: dict, key: str, flag_attr: str, event: str, events: list) -> bool:
        if not sensors.get(key) or getattr(self, flag_attr):
            return False
        setattr(self, flag_attr, True)
        self._halt_on_hazard()
        events.append(event)
        return True

    def _sync_bumper_hazard(self, sensors: dict, events: list, was_dock: bool = False) -> None:
        bmask = max(0, min(63, int(sensors.get("bmask", 0))))
        if (evs := bumper_dock_events(bmask, self._prev_bmask, was_dock, self._docked_power_active(), self._wheels_active or self._motion is not None)):
            self._halt_wheels_only(); events.extend(evs)
        self._prev_bmask = bmask

    def _is_undock_move(self) -> bool:
        return isinstance(self._motion, dict) and _is_bounded_undock_move(self._motion.get("kind", ""), self._motion.get("target", 0.0))

    def _stop_docked_motors(self, events: list) -> None:
        if not self._active_motors: return
        kinds = sorted(self._active_motors); self._stop_clean_motors()
        events.extend(f"#E MOTOR_INTERLOCK {k}" for k in kinds)

    def _motion_blocked_by_dock(self) -> bool:
        return (self._wheels_active or self._motion is not None) and not self._is_undock_move()

    def _dock_stop_event(self, was_dock_back: bool) -> str:
        if was_dock_back and not self._hazard_active(): return "#E DOCKED"
        return "#E BLOCKED docked" if self._motion_blocked_by_dock() else ""

    def _sync_dock_power_interlock(self, events: list, was_dock_back: bool = False) -> None:
        if self._in_dock_back_mode() or not self._docked_power_active(): return
        self._stop_docked_motors(events)
        if (ev := self._dock_stop_event(was_dock_back)): events.extend(self._finish_motion(ev))
    def _sync_hazards(self) -> list:
        sensors, events, was_dock = self.adapter.read_sensors(), [], self._in_dock_back_mode()
        self._sync_bumper_hazard(sensors, events, was_dock)
        if self._sync_single_hazard(sensors, "cliff", "_cliff_hold", "#E CLIFF front 0", events): self._cliff_reported = True
        if self._sync_single_hazard(sensors, "wheel_drops", "_wheel_drop_hold", "#E WHEEL_DROP", events): self._wheel_drop_reported = True
        self._sync_dock_power_interlock(events, was_dock); return events

    def _halt_wheels_only(self) -> None:
        self._motion = None
        self._path_wps = []
        self._wheels_active = False
        self.mode = 0
        self.adapter.set_wheel_velocity(0.0, 0.0)

    def _halt_on_hazard(self) -> None:
        self._motion = None
        self._path_wps = []
        self._active_motors.clear()
        self._wheels_active = False
        self.mode = 0
        self.adapter.stop_all()

    def _stop_clean_motors(self) -> None:
        self._active_motors.clear()
        self.adapter.set_vacuum(0)
        self.adapter.set_brush(0)
        self.adapter.set_side_brush(0)

    def _docked_power_active(self) -> bool:
        batt = self.adapter.read_battery()
        return int(batt.get("ext_pwr", 0)) != 0 or float(batt.get("vext_v", 0.0)) >= 10.0

    def _check_new_or_held_hazard(self, sensors: dict, key: str, flag_attr: str, new_ev: str, held_ev: str) -> str:
        if not sensors.get(key) and not getattr(self, flag_attr):
            return ""
        if getattr(self, flag_attr):
            return held_ev
        setattr(self, flag_attr, True)
        self._halt_on_hazard()
        return new_ev

    def _check_cliff_hazard(self, sensors: dict) -> str:
        if self._cliff_hold and not self._cliff_reported: self._cliff_reported = True; return "#E CLIFF front 0"
        ev = self._check_new_or_held_hazard(sensors, "cliff", "_cliff_hold", "#E CLIFF front 0", "#E CLIFF_HOLD")
        if ev == "#E CLIFF front 0": self._cliff_reported = True
        return ev

    def _check_wheel_drop_hazard(self, sensors: dict) -> str:
        ev = self._check_new_or_held_hazard(sensors, "wheel_drops", "_wheel_drop_hold", "#E WHEEL_DROP", "#E WHEEL_DROP")
        if ev == "#E WHEEL_DROP": self._wheel_drop_reported = True
        return ev

    def _hazard_active(self) -> str:
        if not self.adapter.is_healthy():
            self._halt_on_hazard()
            return "#E HW_DISCONNECTED"
        sensors = self.adapter.read_sensors()
        return self._check_cliff_hazard(sensors) or self._check_wheel_drop_hazard(sensors)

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

    def _cmd_test_on(self) -> list: self.test_mode = True; return ["#ACK TEST_ON"]
    def _cmd_test_off(self) -> list: self.test_mode = False; self.on_disconnect(); return ["#ACK TEST_OFF"]
    def _cmd_lds_on(self) -> list: self.adapter.set_lidar_running(True); return ["#ACK LDS_ON"]
    def _cmd_lds_off(self) -> list: self.adapter.set_lidar_running(False); return ["#ACK LDS_OFF"]

    def _unreported_hazards(self) -> list:
        ev = []
        if self._cliff_hold and not self._cliff_reported: self._cliff_reported = True; ev.append("#E CLIFF front 0")
        if self._wheel_drop_hold and not self._wheel_drop_reported: self._wheel_drop_reported = True; ev.append("#E WHEEL_DROP")
        return ev

    def _sync_live_safety_holds(self) -> None:
        s = self.adapter.read_sensors()
        if s.get("cliff") and not self._cliff_hold: self._cliff_hold = True; self._halt_on_hazard()
        if s.get("wheel_drops") and not self._wheel_drop_hold: self._wheel_drop_hold = True; self._halt_on_hazard()
    def _cmd_auto_on(self) -> list:
        self._sync_live_safety_holds(); self.auto_mode = True; return self._unreported_hazards() + ["#ACK AUTO_ON"]
    def _cmd_auto_off(self) -> list: self.on_disconnect(); return ["#ACK AUTO_OFF"]
    def _cmd_passive_on(self) -> list:
        self._sync_live_safety_holds(); self.passive_mode = True; return self._unreported_hazards() + ["#ACK PASSIVE_ON"]

    def _cmd_passive_off(self) -> list:
        self.on_disconnect()
        return ["#ACK PASSIVE_OFF"]

    def _cmd_stop(self) -> list:
        self._halt_on_hazard()
        return ["#ACK STOP"]

    def _cmd_stop_wheels(self) -> list:
        self._halt_wheels_only()
        return ["#ACK STOP_WHEELS"]

    def _cmd_clear_err(self) -> list:
        self._cliff_hold = self._cliff_reported = self._wheel_drop_hold = self._wheel_drop_reported = self._hw_disc_emitted = False
        self.adapter.clear_error(); return ["#ACK CLEAR_ERR"]

    def _cmd_uart_recover(self) -> list:
        return ["#ACK UART_RECOVER"]

    def _cmd_profile(self, arg: str) -> list:
        tok = arg.strip().upper()
        if tok in ("TRANSIT", "CLEAN", "EDGE"):
            self.profile = tok
            return [f"#ACK PROFILE {tok}"]
        return [f"#E BAD_PROFILE {tok}"]

    def _cmd_geom2(self, arg: str) -> list:
        keys = ("max_lin", "clean_lin", "edge_lin", "max_ang", "side_brush_enabled")
        updated = parse_geom2_kv(arg, {k: getattr(self, k) for k in keys})
        for k in keys: setattr(self, k, updated[k])
        return ["#ACK GEOM2"]

    def _motor_interlock_events(self, kind: str) -> list:
        haz = self._hazard_active()
        if haz: return [haz, f"#E MOTOR_INTERLOCK {kind}"]
        return [f"#E MOTOR_INTERLOCK {kind}"] if (self._docked_power_active() or self._in_dock_back_mode()) else []

    def _stop_if_docked_power(self, kind: str, setter) -> None:
        if self._docked_power_active():
            self._stop_clean_motors()
        else:
            self._active_motors.discard(kind)
            setter(0)

    def _cmd_motor(self, kind: str, val: int, setter) -> list:
        if val > 0:
            blk = self._motor_interlock_events(kind)
            if blk:
                self._stop_if_docked_power(kind, setter)
                return blk
            self._active_motors.add(kind)
        else:
            self._active_motors.discard(kind)
        setter(val)
        return [f"#ACK {kind.upper()}"]

    def _cmd_vac(self, arg: str) -> list: return self._cmd_motor("vac", max(0, min(100, safe_int(arg))), self.adapter.set_vacuum)
    def _cmd_brush(self, arg: str) -> list: return self._cmd_motor("brush", max(0, min(3000, safe_int(arg))), self.adapter.set_brush)
    def _cmd_side_brush(self, arg: str) -> list:
        return ["#E CAP_DISABLED side_brush"] if (not self.side_brush_enabled and safe_int(arg) > 0) else self._cmd_motor("side_brush", max(0, min(100, safe_int(arg))), self.adapter.set_side_brush)

    def _bumper_blk(self) -> list:
        bmask = max(0, min(63, int(self.adapter.read_sensors().get("bmask", 0))))
        return [] if not bmask else (self._halt_wheels_only(), [f"#E BUMPER {bmask}"])[1]
    def _vel_cmd_blk(self, nonzero: bool) -> list:
        if not nonzero: return (self._halt_wheels_only(), [])[1] if self._docked_power_active() else []
        return self._finish_motion("#E BLOCKED docked") if self._docked_power_active() else self._bumper_blk()
    def _apply_vel_cmd(self, lin: float, ang: float) -> list:
        nonzero = (lin != 0.0 or ang != 0.0)
        if (blk := self._vel_cmd_blk(nonzero)): return blk
        self._motion, self._path_wps, self.mode, self._wheels_active = None, [], (2 if nonzero else 0), nonzero; self.adapter.set_wheel_velocity(lin, ang); return []

    def _cmd_vel(self, arg: str) -> list:
        parts = arg.split()
        if len(parts) < 2: return ["#E BAD_VEL"]
        if (haz := self._hazard_active()): return [haz]
        return self._apply_vel_cmd(clamp(safe_float(parts[0]), -self.max_lin, self.max_lin), clamp(safe_float(parts[1]), -self.max_ang, self.max_ang))

    def _dock_or_bumper_blk(self, kind: str, dist: float) -> list:
        if self._docked_power_active() and not _is_bounded_undock_move(kind, dist):
            return self._finish_motion("#E DOCKED" if kind == "dock_back" else "#E BLOCKED docked")
        return self._bumper_blk()
    def _move_cmd_blocked(self, kind: str, dist: float) -> list:
        haz = self._hazard_active()
        return [haz] if haz else self._dock_or_bumper_blk(kind, dist)

    def _start_move_cmd(self, kind: str, dist: float, speed: float, mode: int, extra: dict = None) -> list:
        if (blk := self._move_cmd_blocked(kind, dist)): return blk
        ox, oy, oth, _vx, _vth = self.adapter.read_odometry()
        self.mode = mode
        motion = {"kind": kind, "x0": ox, "y0": oy, "th0": oth, "target": dist, "speed": speed}
        if kind == "dock_back": motion["hold_yaw"] = oth
        if extra: motion.update(extra)
        self._motion = motion; return [f"#ACK {kind.upper()}"]

    def _cmd_move(self, arg: str) -> list:
        parts = arg.split()
        dist_m = (safe_float(parts[0]) / 1000.0) if parts else 0.0
        spd = _parse_speed_mms(parts, 1, self.max_lin, 0.02, self.max_lin)
        rear_touch = len(parts) >= 3 and parts[2] == "1"
        return self._start_move_cmd("move", dist_m, spd, 3, {"allow_rear_touch": rear_touch})

    def _cmd_rotate(self, arg: str) -> list:
        parts = arg.split()
        target = wrap_angle(safe_float(parts[0])) if parts else 0.0
        return self._start_move_cmd("rotate_abs", target, _parse_rot_speed(parts, self.max_ang), 4)

    def _cmd_rotate_rel(self, arg: str) -> list:
        parts = arg.split()
        delta = safe_float(parts[0]) if parts else 0.0
        return self._start_move_cmd("rotate_rel", delta, _parse_rot_speed(parts, self.max_ang), 4)

    def _cmd_path(self, arg: str) -> list:
        if (haz := self._hazard_active()): return [haz]
        if self._docked_power_active(): return self._finish_motion("#E BLOCKED docked")
        if (blk := self._bumper_blk()): return blk
        wps = parse_path_points(arg)
        if not wps:
            self._halt_wheels_only(); return ["#E BAD_PATH"]
        self._path_wps = wps
        self.wp_idx = 0
        self.mode = 1
        self._motion = {"kind": "path"}
        return [f"#ACK PATH {len(wps)}"]

    def _cmd_dock_back(self, arg: str) -> list:
        self._stop_clean_motors(); parts = arg.split()
        max_m = clamp(abs(safe_float(parts[0], 800.0)) / 1000.0, 0.10, 1.50) if parts else 0.80
        spd = _parse_speed_mms(parts, 1, 0.025, 0.015, 0.035)
        wiggle_m = (abs(safe_float(parts[2], 0.0)) / 1000.0) if len(parts) >= 3 else 0.0
        return self._start_move_cmd("dock_back", -max_m, spd, 5, {"wiggle_m": wiggle_m, "init_max_m": max_m})

    def _apply_dock_steer_motion(self, dyaw: float, spd: float, rem_m: float) -> float:
        ox, oy, oth, _vx, _vth = self.adapter.read_odometry()
        hold_yaw = wrap_angle(oth + dyaw)
        self._motion["hold_yaw"], self._motion["speed"] = hold_yaw, spd
        if rem_m >= 0.02:
            backed = math.hypot(ox - self._motion["x0"], oy - self._motion["y0"])
            self._motion["target"] = clamp_dock_steer_target(backed, rem_m, self._motion.get("init_max_m", 1.50))
        return dock_steer_ang_vel(hold_yaw, oth)

    def _in_dock_back_mode(self) -> bool:
        return isinstance(self._motion, dict) and self._motion.get("kind") == "dock_back"

    def _dock_steer_blocked(self) -> list:
        if (haz := self._hazard_active()): return [haz]
        if self._docked_power_active(): return self._finish_motion("#E DOCKED")
        bmask = max(0, min(63, int(self.adapter.read_sensors().get("bmask", 0))))
        if not bmask: return []
        evs = bumper_dock_events(bmask, self._prev_bmask, True, False)
        self._prev_bmask = bmask; self._halt_wheels_only(); return evs

    def _cmd_dock_steer(self, arg: str) -> list:
        if not self._in_dock_back_mode(): return []
        if (blk := self._dock_steer_blocked()): return blk
        parts = arg.split()
        dyaw = clamp(safe_float(parts[0]) if parts else 0.0, -0.45, 0.45)
        spd = _parse_speed_mms(parts, 1, 0.024, 0.015, 0.035)
        rem_m = (safe_float(parts[2], 0.0) / 1000.0) if len(parts) >= 3 else 0.0
        w = self._apply_dock_steer_motion(dyaw, spd, rem_m)
        self.adapter.set_wheel_velocity(-spd, w); return []

    def _finish_motion(self, event: str) -> list:
        self._motion = None; self._path_wps = []; self._wheels_active = False
        self.mode = 0; self.adapter.set_wheel_velocity(0.0, 0.0); return [event]

    def _dispatch_active_motion(self, odom: tuple) -> list:
        kind = self._motion["kind"]
        if kind == "move":
            return step_linear_move(self, self._motion, odom)
        if kind in ("rotate_abs", "rotate_rel"):
            return step_rotate_move(self, self._motion, odom)
        return step_dock_back(self, self._motion, odom) if kind == "dock_back" else step_path_follow(self, odom)

    def _handle_hw_unhealthy_tick(self) -> list:
        if self._hw_disc_emitted:
            return []
        self._hw_disc_emitted = True
        self._halt_on_hazard()
        return ["#E HW_DISCONNECTED"]

    def _step_and_sync(self, dt_s: float) -> list:
        step_fn = getattr(self.adapter, "step", None)
        if not callable(step_fn): return []
        step_fn(dt_s)
        return self._handle_hw_unhealthy_tick() if not self.adapter.is_healthy() else self._sync_hazards()

    def tick_motion(self, dt_s: float) -> list:
        """Advance simulator step (if supported), enforce hazards, and progress active motion."""
        if not self.adapter.is_healthy(): return self._handle_hw_unhealthy_tick()
        self._hw_disc_emitted = False; events = self._sync_hazards() or self._step_and_sync(dt_s)
        return events if (events or self._motion is None) else self._dispatch_active_motion(self.adapter.read_odometry())

    def _sensors_with_holds(self) -> dict:
        sensors = dict(self.adapter.read_sensors())
        if self._wheel_drop_hold:
            sensors["wheel_drops"] = True
        return sensors

    def build_telem_frame(self) -> str:
        ts_ms = int(time.monotonic() * 1000) & 0xFFFFFFFF
        return format_telem_frame(self.adapter.read_odometry(), self._sensors_with_holds(), self.adapter.read_battery(), self.mode, self.wp_idx, ts_ms=ts_ms)

    def build_scan_frame(self) -> str:
        self._scan_seq += 1
        return format_scan_frame(self._scan_seq, self.adapter.read_odometry(), self.adapter.read_sensors(), self.adapter.read_scan())
