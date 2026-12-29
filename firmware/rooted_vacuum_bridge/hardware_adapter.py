# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pluggable hardware adapters for the standalone rooted-vacuum Linux bridge."""

import json
import math
import os
import shlex
import subprocess
import threading


def _read_text_quiet(path: str):
    try:
        with open(path, "r", encoding="utf-8") as fp:
            return fp.read().strip()
    except OSError:
        return None


def _write_text_quiet(path: str, val: str) -> bool:
    try:
        with open(path, "w", encoding="utf-8") as fp:
            fp.write(str(val))
        return True
    except OSError:
        return False


def _read_int_file(path: str, default: int = 0) -> int:
    raw = _read_text_quiet(path)
    if not raw:
        return default
    try:
        return int(float(raw))
    except ValueError:
        return default


def _default_sensors() -> dict:
    return {
        "bmask": 0, "wheel_drops": False, "cliff": False,
        "wall_mm": -1.0, "pitch_deg": 0.0, "roll_deg": 0.0,
        "vac_rpm": 0, "brush_rpm": 0,
    }


def _default_battery() -> dict:
    return {"fuel_pct": 100.0, "ext_pwr": 0, "charging_active": 0, "vext_v": 0.0}


class VacuumHardwareAdapter:
    """Minimal hardware interface implemented for any rooted Linux robot vacuum."""

    def is_healthy(self) -> bool:
        return True

    def capabilities(self) -> dict:
        return {
            "gen": 0, "tap": 0, "accel": 0, "analog": 0,
            "wall": 0, "side_brush": 1, "roam": 0, "proto": 3,
        }

    def read_odometry(self) -> tuple:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    def read_scan(self) -> list:
        return []

    def read_sensors(self) -> dict:
        return _default_sensors()

    def read_battery(self) -> dict:
        return _default_battery()

    def set_wheel_velocity(self, lin_x: float, ang_z: float) -> None:
        pass

    def set_vacuum(self, pct: int) -> None:
        pass

    def set_brush(self, rpm: int) -> None:
        pass

    def set_side_brush(self, pct: int) -> None:
        pass

    def set_lidar_running(self, on: bool) -> None:
        pass

    def clear_error(self) -> None:
        pass

    def stop_all(self) -> None:
        self.set_wheel_velocity(0.0, 0.0)
        self.set_vacuum(0)
        self.set_brush(0)
        self.set_side_brush(0)

    def close(self) -> None:
        self.stop_all()


def _ps_type(ps_dir: str) -> str:
    return (_read_text_quiet(os.path.join(ps_dir, "type")) or "").lower()


def _apply_battery_status(out: dict, status: str, saw_supply: bool = False) -> None:
    if status in ("discharging", "not charging"):
        out["charging_active"] = 0
        return
    if status not in ("charging", "full"):
        return
    if not saw_supply:
        out["ext_pwr"] = 1
    out["charging_active"] = int(status == "charging" and out["ext_pwr"] == 1)


def _apply_battery_ps(out: dict, ps_dir: str, saw_supply: bool = False) -> None:
    cap = _read_text_quiet(os.path.join(ps_dir, "capacity"))
    if cap:
        try:
            out["fuel_pct"] = max(0.0, min(100.0, float(cap)))
        except ValueError:
            pass
    _apply_battery_status(out, (_read_text_quiet(os.path.join(ps_dir, "status")) or "").lower(), saw_supply=saw_supply)


def _mains_supply_online(entries: list) -> tuple:
    vals = [_read_int_file(os.path.join(p, "online"), -1) for p, k in entries if k in ("mains", "usb", "dock")]
    valid = [v for v in vals if v in (0, 1)]
    return bool(valid), (1 in valid)


def _apply_mains_summary(out: dict, saw_supply: bool, any_online: bool) -> None:
    if not saw_supply:
        return
    if any_online:
        out["ext_pwr"] = 1
        out["vext_v"] = out["vext_v"] if out["vext_v"] > 0.0 else 19.0
        return
    out["ext_pwr"], out["charging_active"], out["vext_v"] = 0, 0, 0.0


def _apply_voltage_ps(out: dict, ps_dir: str) -> None:
    if _read_int_file(os.path.join(ps_dir, "online"), 0) != 1:
        return
    uv = _read_int_file(os.path.join(ps_dir, "voltage_now"), 0)
    if uv > 0 and out["ext_pwr"] == 1:
        out["vext_v"] = round(uv / 1_000_000.0, 2)


def _list_power_supplies(sysfs_root: str) -> list:
    ps_root = os.path.join(sysfs_root, "power_supply")
    if not os.path.isdir(ps_root):
        return []
    return [os.path.join(ps_root, name) for name in sorted(os.listdir(ps_root))]


def _read_gpio_bit(spec, default_on_err: bool = False) -> bool:
    path, active_val = spec if isinstance(spec, tuple) else (spec, 1)
    raw = _read_text_quiet(path)
    if raw is None:
        return bool(default_on_err)
    try:
        return int(float(raw)) == int(active_val)
    except ValueError:
        return bool(default_on_err)


_INVALID = object()


def _coerce_finite_float(val, default=_INVALID):
    try:
        num = float(val)
        return num if math.isfinite(num) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _coerce_finite_int(val, default=_INVALID):
    try:
        num = float(val)
        return int(round(num)) if math.isfinite(num) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _coerce_bool_msg(val):
    if isinstance(val, bool):
        return val
    if isinstance(val, int) or (isinstance(val, float) and math.isfinite(val)):
        return bool(val)
    return _INVALID


def _coerce_msg_val(val, default):
    if isinstance(default, bool):
        return _coerce_bool_msg(val)
    if isinstance(default, int):
        return _coerce_finite_int(val, _INVALID)
    return _coerce_finite_float(val, _INVALID) if isinstance(default, float) else val


def _parse_odom_msg(msg: dict, prev: tuple = (0.0, 0.0, 0.0, 0.0, 0.0)) -> tuple:
    vals = [_coerce_finite_float(msg.get(k, _INVALID), _INVALID) for k in ("x", "y", "th", "vx", "vth")]
    return tuple(p if v is _INVALID else v for v, p in zip(vals, prev))


def _parse_scan_pair(pt):
    if not (isinstance(pt, (list, tuple)) and len(pt) >= 2):
        return None
    deg = _coerce_finite_int(pt[0], -1)
    dist = _coerce_finite_int(pt[1], -1)
    return (deg, dist) if (0 <= deg < 360 and dist > 0) else None


def _parse_scan_msg(msg: dict):
    pts = msg.get("points")
    if not isinstance(pts, list):
        return _INVALID
    pairs = list(filter(None, map(_parse_scan_pair, pts)))
    return _INVALID if (pts and not pairs) else pairs


def _merge_msg_key(dst: dict, k: str, raw, default) -> None:
    val = _coerce_msg_val(raw, default)
    if val is not _INVALID:
        dst[k] = int(bool(val)) if k in ("ext_pwr", "charging_active") else val


def _merge_msg_keys(dst: dict, msg: dict, defaults: dict) -> None:
    for k, default in defaults.items():
        if k in msg:
            _merge_msg_key(dst, k, msg[k], default)


def _update_scan_if_valid(state: dict, msg: dict) -> None:
    sc = _parse_scan_msg(msg)
    if sc is not _INVALID:
        state["scan"] = sc


def _apply_hw_msg(state: dict, lock: threading.Lock, msg: dict) -> None:
    mtype = msg.get("type")
    with lock:
        if mtype == "odom": state["odom"] = _parse_odom_msg(msg, state["odom"])
        elif mtype == "scan": _update_scan_if_valid(state, msg)
        elif mtype == "sensors": _merge_msg_keys(state["sensors"], msg, _default_sensors())
        elif mtype == "battery": _merge_msg_keys(state["battery"], msg, _default_battery())


def _split_hw_cmd(hw_cmd) -> list:
    return list(hw_cmd) if isinstance(hw_cmd, (list, tuple)) else shlex.split(str(hw_cmd))


def _shutdown_subprocess(proc) -> None:
    if proc is None:
        return
    if proc.stdin is not None:
        try:
            proc.stdin.close()
        except OSError:
            pass
    try:
        proc.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        _terminate_and_reap(proc)


def _terminate_and_reap(proc) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=1.0)


class SysfsLinuxAdapter(VacuumHardwareAdapter):
    """Generic Linux adapter backed by sysfs power/PWM/GPIO and optional JSON-lines shim."""

    def __init__(self, sysfs_root: str = "/sys/class", pwm_paths: dict = None, gpio_paths: dict = None, hw_cmd=None):
        self.sysfs_root = sysfs_root
        self.pwm_paths = dict(pwm_paths or {})
        self.gpio_paths = dict(gpio_paths or {})
        self.hw_cmd = hw_cmd
        self._lock = threading.Lock()
        self._tx_lock = threading.Lock()
        self._hw_dead = False
        self._proc = None
        self._rx_thread = None
        self._state = {"odom": (0.0, 0.0, 0.0, 0.0, 0.0), "scan": [], "sensors": _default_sensors(), "battery": _default_battery()}
        if hw_cmd:
            self._start_hw_proc(hw_cmd)

    def is_healthy(self) -> bool:
        if not self.hw_cmd:
            return True
        return (not self._hw_dead) and (self._proc is not None and self._proc.poll() is None)

    def _start_hw_proc(self, hw_cmd) -> None:
        self._proc = subprocess.Popen(
            _split_hw_cmd(hw_cmd), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        )
        self._rx_thread = threading.Thread(target=self._read_hw_loop, daemon=True)
        self._rx_thread.start()

    def _read_hw_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            self._hw_dead = True
            return
        for raw in proc.stdout:
            self._handle_hw_line(raw.strip())
        self._hw_dead = True

    def _handle_hw_line(self, line: str) -> None:
        if not line:
            return
        try:
            msg = json.loads(line)
            if isinstance(msg, dict):
                _apply_hw_msg(self._state, self._lock, msg)
        except (TypeError, ValueError, KeyError, IndexError):
            return

    def _mark_hw_dead(self) -> bool:
        if self.hw_cmd:
            self._hw_dead = True
        return False

    def _write_hw_line(self, stdin, payload: dict) -> bool:
        try:
            stdin.write(json.dumps(payload) + "\n")
            stdin.flush()
            return True
        except (OSError, ValueError):
            return self._mark_hw_dead()

    def _send_hw_cmd(self, payload: dict) -> bool:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            return self._mark_hw_dead()
        with self._tx_lock:
            return self._write_hw_line(proc.stdin, payload)

    def capabilities(self) -> dict:
        return {
            "gen": 0, "tap": 0, "accel": 1 if self.hw_cmd else 0, "analog": 0,
            "wall": 1 if self.hw_cmd else 0, "side_brush": 1, "roam": 0, "proto": 3,
        }

    def read_odometry(self) -> tuple:
        with self._lock:
            return tuple(self._state["odom"])

    def read_scan(self) -> list:
        with self._lock:
            return list(self._state["scan"])

    def _overlay_bool_gpio(self, sensors: dict, key: str, out_key: str) -> None:
        if key in self.gpio_paths:
            sensors[out_key] = bool(sensors.get(out_key)) or _read_gpio_bit(self.gpio_paths[key], default_on_err=True)

    def _overlay_gpios(self, sensors: dict) -> None:
        bmask = int(sensors.get("bmask", 0))
        for bit, name in enumerate(("lside", "lfront", "rfront", "rside", "llds", "rlds")):
            bmask |= (1 << bit) if (name in self.gpio_paths and _read_gpio_bit(self.gpio_paths[name], default_on_err=True)) else 0
        sensors["bmask"] = bmask
        self._overlay_bool_gpio(sensors, "wheel_drop", "wheel_drops")
        self._overlay_bool_gpio(sensors, "cliff", "cliff")

    def read_sensors(self) -> dict:
        with self._lock:
            sensors = dict(self._state["sensors"])
        self._overlay_gpios(sensors)
        return sensors

    def _apply_ps_entries(self, out: dict, entries: list, kinds: tuple, fn) -> None:
        for ps_dir, kind in entries:
            if kind in kinds:
                fn(out, ps_dir)

    def read_battery(self) -> dict:
        with self._lock:
            out = dict(self._state["battery"])
        entries = [(ps_dir, _ps_type(ps_dir)) for ps_dir in _list_power_supplies(self.sysfs_root)]
        saw_supply, any_online = _mains_supply_online(entries)
        _apply_mains_summary(out, saw_supply, any_online)
        self._apply_ps_entries(out, entries, ("mains", "usb", "dock"), _apply_voltage_ps)
        self._apply_ps_entries(out, entries, ("battery",), lambda o, p: _apply_battery_ps(o, p, saw_supply))
        return out

    def _write_pwm(self, key: str, value: int) -> None:
        path = self.pwm_paths.get(key)
        if path:
            _write_text_quiet(path, str(int(value)))

    def set_wheel_velocity(self, lin_x: float, ang_z: float) -> None:
        self._send_hw_cmd({"cmd": "vel", "lin": round(float(lin_x), 4), "ang": round(float(ang_z), 4)})

    def set_vacuum(self, pct: int) -> None:
        val = max(0, min(100, int(pct)))
        self._write_pwm("vacuum", val)
        self._send_hw_cmd({"cmd": "vac", "pct": val})

    def set_brush(self, rpm: int) -> None:
        val = max(0, int(rpm))
        self._write_pwm("brush", val)
        self._send_hw_cmd({"cmd": "brush", "rpm": val})

    def set_side_brush(self, pct: int) -> None:
        val = max(0, min(100, int(pct)))
        self._write_pwm("side_brush", val)
        self._send_hw_cmd({"cmd": "side_brush", "pct": val})

    def set_lidar_running(self, on: bool) -> None:
        self._send_hw_cmd({"cmd": "lidar", "on": bool(on)})

    def clear_error(self) -> None:
        self._send_hw_cmd({"cmd": "clear_err"})

    def close(self) -> None:
        try:
            super().close()
        finally:
            _shutdown_subprocess(self._proc)


def _axis_ray_t(pos: float, comp: float, half_w: float) -> float:
    if comp > 1e-6:
        return (half_w - pos) / comp
    return (-half_w - pos) / comp if comp < -1e-6 else 9.9


def _ray_box_mm(px: float, py: float, ang: float, half_w: float) -> int:
    tx = _axis_ray_t(px, math.cos(ang), half_w)
    ty = _axis_ray_t(py, math.sin(ang), half_w)
    return max(160, min(5000, int(round(min(tx, ty) * 1000.0))))


class LoopbackSimAdapter(VacuumHardwareAdapter):
    """Deterministic differential-drive simulator adapter for dry-runs and protocol tests."""

    def __init__(self, room_half_m: float = 2.0, ext_pwr: int = 1, fuel_pct: float = 95.0):
        self.room_half_m = float(room_half_m)
        self.ox = self.oy = self.oth = self.vx = self.vth = 0.0
        self.vacuum_pct = self.brush_rpm = self.side_brush_pct = 0
        self.lidar_on = False
        self.fuel_pct = float(fuel_pct)
        self.ext_pwr = int(ext_pwr)
        self.charging_active = int(ext_pwr)
        self.vext_v = 19.0 if ext_pwr else 0.0
        self.sensors = _default_sensors()
        self.error_cleared_count = 0

    def step(self, dt_s: float) -> None:
        dt = max(0.0, float(dt_s))
        self.ox += self.vx * math.cos(self.oth) * dt
        self.oy += self.vx * math.sin(self.oth) * dt
        self.oth = math.atan2(math.sin(self.oth + self.vth * dt), math.cos(self.oth + self.vth * dt))

    def read_odometry(self) -> tuple:
        return self.ox, self.oy, self.oth, self.vx, self.vth

    def read_scan(self) -> list:
        if not self.lidar_on:
            return []
        return [(d, _ray_box_mm(self.ox, self.oy, self.oth + math.radians(d), self.room_half_m)) for d in range(360)]

    def read_sensors(self) -> dict:
        out = dict(self.sensors)
        out["vac_rpm"] = self.vacuum_pct * 90 if self.vacuum_pct > 0 else 0
        out["brush_rpm"] = self.brush_rpm
        return out

    def read_battery(self) -> dict:
        return {"fuel_pct": self.fuel_pct, "ext_pwr": self.ext_pwr, "charging_active": self.charging_active, "vext_v": self.vext_v}

    def set_wheel_velocity(self, lin_x: float, ang_z: float) -> None:
        self.vx, self.vth = float(lin_x), float(ang_z)

    def set_vacuum(self, pct: int) -> None:
        self.vacuum_pct = max(0, min(100, int(pct)))

    def set_brush(self, rpm: int) -> None:
        self.brush_rpm = max(0, int(rpm))

    def set_side_brush(self, pct: int) -> None:
        self.side_brush_pct = max(0, min(100, int(pct)))

    def set_lidar_running(self, on: bool) -> None:
        self.lidar_on = bool(on)

    def clear_error(self) -> None:
        self.error_cleared_count += 1
        self.sensors["cliff"] = False
        self.sensors["wheel_drops"] = False
