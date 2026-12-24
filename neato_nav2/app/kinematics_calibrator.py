#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Guided 4-step robot kinematics calibration, persistence, and #GEOM formatting."""

import json
import os
import socket
import threading
import time
import urllib.request

from spin_solver import (
    _best_fit_transform_2d,
    _estimate_normals_per_scan,
    _icp_2d,
    _icp_point_to_line_2d,
    _rot2d,
    _scan_to_xy,
    analyze_front_wall,
    analyze_rear_wall,
    analyze_right_wall,
    solve_spin_kinematics,
)

__all__ = [
    "KINEMATICS_PATH",
    "MIRROR_KINEMATICS_PATH",
    "DEFAULT_KINEMATICS",
    "SENSOR_FLAGS",
    "load_kinematics",
    "save_kinematics",
    "reset_kinematics",
    "format_geom_command",
    "format_cpp_snippet",
    "analyze_right_wall",
    "analyze_front_wall",
    "analyze_rear_wall",
    "solve_spin_kinematics",
    "KinematicsCalibrator",
    "_scan_to_xy",
    "_rot2d",
    "_best_fit_transform_2d",
    "_icp_2d",
    "_estimate_normals_per_scan",
    "_icp_point_to_line_2d",
]

KINEMATICS_PATH = "/data/kinematics.json"
MIRROR_KINEMATICS_PATH = "/homeassistant/neato_nav2/kinematics.json"

DEFAULT_KINEMATICS = {
    "wheel_base_m": 0.2555,
    "d_front_x": 0.1525,
    "d_half_w": 0.1680,
    "d_rear_r": 0.1836,
    "laser_x_offset": -0.0929,
    "laser_y_offset": -0.0007,
    "wall_sensor_zero_mm": 0.0,
    "imu_pitch_zero_deg": 0.0,
    "imu_roll_zero_deg": 0.0,
    "turret_to_front_m": 0.2454,
    "turret_to_rear_m": 0.0907,
    "lds_is_cw": False,
    "rms_residual_mm": 0.0,
    "calibrated_at": "",
}

SENSOR_FLAGS = (
    "LSIDEBIT",
    "LFRONTBIT",
    "RSIDEBIT",
    "RFRONTBIT",
    "SNSR_LEFT_WHEEL_EXTENDED",
    "SNSR_RIGHT_WHEEL_EXTENDED",
)


def _coerce_value(val, default_val):
    if isinstance(default_val, bool):
        return bool(val)
    if isinstance(default_val, float):
        try:
            return float(val)
        except (TypeError, ValueError):
            return default_val
    if isinstance(default_val, str):
        return str(val)
    return default_val


def _normalize_kinematics(raw: dict | None) -> dict:
    out = dict(DEFAULT_KINEMATICS)
    if not isinstance(raw, dict):
        return out
    for k, default_val in DEFAULT_KINEMATICS.items():
        if k in raw and raw[k] is not None:
            out[k] = _coerce_value(raw[k], default_val)
    return out


def load_kinematics(path: str = KINEMATICS_PATH) -> dict:
    """Load persisted robot kinematics JSON, falling back to Botvac D3 defaults."""
    for candidate in (path, MIRROR_KINEMATICS_PATH):
        if candidate and os.path.isfile(candidate):
            try:
                with open(candidate, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return _normalize_kinematics(data)
            except Exception:
                pass
    return dict(DEFAULT_KINEMATICS)


def save_kinematics(data: dict, path: str = KINEMATICS_PATH, mirror_path: str = MIRROR_KINEMATICS_PATH) -> dict:
    """Persist normalized kinematics atomically to /data and mirror under /homeassistant/neato_nav2 if present."""
    norm = _normalize_kinematics(data)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_p = f"{path}.tmp.{os.getpid()}"
    with open(tmp_p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(norm, f, indent=2)
    os.replace(tmp_p, path)
    if mirror_path and os.path.isdir(os.path.dirname(mirror_path)):
        try:
            mtmp = f"{mirror_path}.tmp.{os.getpid()}"
            with open(mtmp, "w", encoding="utf-8", newline="\n") as f:
                json.dump(norm, f, indent=2)
            os.replace(mtmp, mirror_path)
        except Exception:
            pass
    return norm


def reset_kinematics(path: str = KINEMATICS_PATH, mirror_path: str = MIRROR_KINEMATICS_PATH) -> dict:
    """Reset persisted kinematics back to factory/reference Botvac D3 defaults."""
    return save_kinematics(dict(DEFAULT_KINEMATICS), path=path, mirror_path=mirror_path)


def format_geom_command(k: dict) -> str:
    """Build onboard #GEOM command for nav2_tcp_bridge.h."""
    nk = _normalize_kinematics(k)
    return (
        f"#GEOM {nk['wheel_base_m']:.4f} {nk['d_front_x']:.4f} "
        f"{nk['d_half_w']:.4f} {nk['d_rear_r']:.4f} "
        f"{nk['laser_x_offset']:.4f} {nk['wall_sensor_zero_mm']:.2f}"
    )


def format_cpp_snippet(k: dict) -> str:
    """Generate C++ constexpr defaults matching config/comp/nav2_tcp_bridge.h."""
    nk = _normalize_kinematics(k)
    return "\n".join(
        [
            f"static constexpr float DEFAULT_WHEEL_BASE_M = {nk['wheel_base_m']:.4f}f;",
            f"static constexpr float DEFAULT_D_FRONT_X = {nk['d_front_x']:.4f}f;",
            f"static constexpr float DEFAULT_D_HALF_W = {nk['d_half_w']:.4f}f;",
            f"static constexpr float DEFAULT_D_REAR_R = {nk['d_rear_r']:.4f}f;",
            f"static constexpr float DEFAULT_LASER_X_OFFSET = {nk['laser_x_offset']:.4f}f;",
            f"static constexpr float DEFAULT_WALL_SENSOR_ZERO_MM = {nk['wall_sensor_zero_mm']:.1f}f;",
        ]
    )


def _parse_kv(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if "," not in line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[1].lower() in ("mv", "mm", "degc", "ma", "pct", "v"):
            out[parts[0]] = parts[-1]
        elif len(parts) >= 2:
            out[parts[0]] = parts[1]
    return out


def _parse_lds_line(line: str):
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 4 or not parts[0].isdigit():
        return None
    try:
        deg, dist, intensity, err = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
    except ValueError:
        return None
    return [deg, dist, intensity] if (err == 0 and 140 <= dist <= 5000) else None


def _parse_lds(text: str) -> list:
    pts = []
    for line in text.splitlines():
        if (pt := _parse_lds_line(line)) is not None:
            pts.append(pt)
    return pts


class KinematicsCalibrator:
    """Thread-safe raw-UART kinematics calibration runner exposed via Web UI & REST API."""

    def __init__(self, robot_host: str, robot_port: int, bridge_switch_entity: str, sup_token: str, logger=None):
        self.robot_host = robot_host
        self.robot_port = int(robot_port)
        self.bridge_switch_entity = (bridge_switch_entity or "").strip()
        self.sup_token = (sup_token or "").strip()
        self.logger = logger
        self.lock = threading.Lock()
        self.active = False
        self.current_step = ""
        self.progress = 0
        self.total_steps = 0
        self.message = "Ready"
        self.error = ""
        self.draft = {}

    def _log(self, msg: str):
        if self.logger:
            self.logger.info(f"[calibrator] {msg}")

    def _ha_switch(self, action: str):
        if not self.bridge_switch_entity or not self.sup_token:
            return
        req = urllib.request.Request(
            f"http://supervisor/core/api/services/switch/{action}",
            data=json.dumps({"entity_id": self.bridge_switch_entity}).encode(),
            headers={"Authorization": f"Bearer {self.sup_token}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8.0) as r:
            r.read()

    def _recv_eom(self, sock: socket.socket, buf: bytearray, timeout: float = 4.0):
        deadline = time.monotonic() + timeout
        sock.settimeout(0.4)
        while b"\x1a" not in buf:
            if time.monotonic() > deadline:
                raise TimeoutError("Timeout waiting for UART response")
            try:
                chunk = sock.recv(4096)
                if not chunk:
                    raise ConnectionError("TCP connection closed by ESP32 bridge")
                buf.extend(chunk)
            except socket.timeout:
                continue
        idx = buf.index(b"\x1a")
        msg = bytes(buf[:idx]).decode("utf-8", errors="replace")
        del buf[: idx + 1]
        return msg

    def _send_cmd(self, sock: socket.socket, buf: bytearray, cmd: str, timeout: float = 4.0) -> str:
        sock.sendall((cmd + "\n").encode("ascii"))
        return self._recv_eom(sock, buf, timeout=timeout)

    def _drain_socket(self, sock: socket.socket):
        sock.settimeout(0.1)
        while True:
            try:
                if not sock.recv(4096):
                    break
            except socket.timeout:
                break

    def _wait_tcp_connect(self, timeout: float = 20.0) -> socket.socket:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                return socket.create_connection((self.robot_host, self.robot_port), timeout=2.0)
            except OSError:
                time.sleep(0.4)
        raise RuntimeError(f"Could not connect to {self.robot_host}:{self.robot_port}")

    def _connect_raw(self, with_lds: bool = True, with_motors: bool = False):
        self._ha_switch("turn_on")
        sock = self._wait_tcp_connect()
        buf = bytearray()
        time.sleep(0.25)
        self._drain_socket(sock)
        self._send_cmd(sock, buf, "TestMode On")
        if with_lds:
            self._send_cmd(sock, buf, "SetLDSRotation On")
        if with_motors:
            self._send_cmd(sock, buf, "SetMotor LWheelEnable RWheelEnable")
        if with_lds:
            time.sleep(3.2)
            self._send_cmd(sock, buf, "GetLDSScan")
        return sock, buf

    @staticmethod
    def _close_raw_cmds(with_lds: bool, with_motors: bool) -> list:
        cmds = ["SetMotor LWheelDist 1 RWheelDist 1 Speed 20"] if with_motors else []
        if with_lds: cmds.append("SetLDSRotation Off")
        cmds.append("TestMode Off")
        return cmds

    def _send_close_cmds(self, sock, buf, cmds: list):
        for cmd in cmds:
            try: self._send_cmd(sock, buf, cmd, timeout=2.0)
            except Exception: pass
        try: sock.close()
        except Exception: pass

    def _close_raw(self, sock, buf, with_lds: bool = True, with_motors: bool = False):
        if sock is not None:
            self._send_close_cmds(sock, buf, self._close_raw_cmds(with_lds, with_motors))
        try: self._ha_switch("turn_off")
        except Exception: pass

    @staticmethod
    def _apply_rw_preview(cand: dict, rw):
        if rw:
            cand["wall_sensor_zero_mm"] = float(rw["wall_sensor_zero_mm"])
            if "d_half_w_est_m" in rw:
                cand["d_half_w"] = float(rw["d_half_w_est_m"])

    @staticmethod
    def _apply_spin_preview(cand: dict, sp) -> float:
        if not sp:
            return cand["laser_x_offset"] * 1000.0
        for k in ("wheel_base_m", "laser_x_offset", "laser_y_offset", "rms_residual_mm"):
            cand[k] = float(sp[k])
        cand["lds_is_cw"] = bool(sp["lds_is_cw"])
        return float(sp["laser_x_offset_mm"])

    def _compute_preview(self, draft: dict, saved: dict) -> dict | None:
        rw, fw, bw, sp = draft.get("right_wall"), draft.get("front_wall"), draft.get("rear_wall"), draft.get("spin")
        if not any((rw, fw, bw, sp)):
            return None
        cand = dict(saved)
        self._apply_rw_preview(cand, rw)
        t_front_mm = float(fw["turret_to_front_mm"]) if fw else round(cand["turret_to_front_m"] * 1000.0, 1)
        t_rear_mm = float(bw["turret_to_rear_mm"]) if bw else round(cand["turret_to_rear_m"] * 1000.0, 1)
        cand["turret_to_front_m"], cand["turret_to_rear_m"] = round(t_front_mm / 1000.0, 4), round(t_rear_mm / 1000.0, 4)
        lx_mm = self._apply_spin_preview(cand, sp)
        cand["d_front_x"], cand["d_rear_r"] = round((t_front_mm + lx_mm) / 1000.0, 4), round((t_rear_mm - lx_mm) / 1000.0, 4)
        return cand

    def start_step(self, step_name: str):
        if step_name not in ("right_wall", "front_wall", "rear_wall", "spin"):
            raise ValueError(f"Unknown calibration step: {step_name}")
        with self.lock:
            if self.active:
                raise RuntimeError(f"Calibration step '{self.current_step}' already running")
            self.active = True
            self.current_step = step_name
            self.progress = 0
            self.total_steps = 13 if step_name == "spin" else 1
            self.error = ""
            self.message = f"Running {step_name}..."
        threading.Thread(target=self._run_worker, args=(step_name,), daemon=True).start()

    def _capture_right_wall(self, sock, buf) -> tuple[dict, str]:
        samples = []
        for _ in range(5):
            analog = _parse_kv(self._send_cmd(sock, buf, "GetAnalogSensors"))
            val = analog.get("WallSensorInMM") or analog.get("WallSensor")
            if val is not None:
                samples.append(float(val))
            time.sleep(0.12)
        pts = _parse_lds(self._send_cmd(sock, buf, "GetLDSScan"))
        try:
            step_res = analyze_right_wall(samples, scan_pts=pts)
        except TypeError:
            step_res = analyze_right_wall(samples)
        return step_res, f"Right wall zero = {step_res['wall_sensor_zero_mm']:.1f} mm"

    def _capture_front_wall(self, sock, buf) -> tuple[dict, str]:
        dig = _parse_kv(self._send_cmd(sock, buf, "GetDigitalSensors"))
        pts = _parse_lds(self._send_cmd(sock, buf, "GetLDSScan"))
        step_res = analyze_front_wall(pts, {k: int(dig.get(k, "0")) for k in SENSOR_FLAGS})
        return step_res, f"Turret -> front bumper = {step_res['turret_to_front_mm']:.1f} mm ({step_res['n_rays']} rays)"

    def _capture_rear_wall(self, sock, buf) -> tuple[dict, str]:
        pts = _parse_lds(self._send_cmd(sock, buf, "GetLDSScan"))
        step_res = analyze_rear_wall(pts)
        msg = f"Turret -> rear edge = {step_res['turret_to_rear_mm']:.1f} mm ({step_res['method']}, {step_res['n_rays']} rays)"
        return step_res, msg

    def _capture_spin_steps(self, sock, buf) -> list:
        steps_data = []
        for step in range(13):
            dig = _parse_kv(self._send_cmd(sock, buf, "GetDigitalSensors"))
            tripped = [k for k in SENSOR_FLAGS if dig.get(k, "0") == "1"]
            if tripped:
                raise RuntimeError(f"Aborted at step {step}: tripped {tripped}")
            mot = _parse_kv(self._send_cmd(sock, buf, "GetMotors"))
            pts = _parse_lds(self._send_cmd(sock, buf, "GetLDSScan"))
            item = {
                "step": step,
                "left_mm": int(mot.get("LeftWheel_PositionInMM", "0")),
                "right_mm": int(mot.get("RightWheel_PositionInMM", "0")),
                "scan": pts,
            }
            steps_data.append(item)
            with self.lock:
                self.progress = step + 1
                self.message = f"Spin capture {step + 1}/13 (L={item['left_mm']} R={item['right_mm']} mm)"
            if step < 12:
                self._send_cmd(sock, buf, "SetMotor LWheelDist -67 RWheelDist 67 Speed 55")
                time.sleep(2.4)
        return steps_data

    def _solve_draft_spin(self, steps_data: list) -> tuple[dict, str]:
        saved = load_kinematics()
        with self.lock:
            fw, bw, rw = self.draft.get("front_wall"), self.draft.get("rear_wall"), self.draft.get("right_wall")
            t_front_mm = float(fw["turret_to_front_mm"]) if fw else saved["turret_to_front_m"] * 1000.0
            t_rear_mm = float(bw["turret_to_rear_mm"]) if bw else saved["turret_to_rear_m"] * 1000.0
            half_w_mm = float(rw["right_wall_lds_mm"]) if (rw and "right_wall_lds_mm" in rw) else saved["d_half_w"] * 1000.0
        step_res = solve_spin_kinematics(
            steps_data,
            turret_to_front_mm=t_front_mm,
            turret_to_rear_mm=t_rear_mm,
            d_half_w_mm=half_w_mm,
        )
        msg = (
            f"Spin solved: wb={step_res['wheel_base_m']:.4f}m, "
            f"lx={step_res['laser_x_offset']:.4f}m, RMS={step_res['rms_residual_mm']:.2f}mm"
        )
        return step_res, msg

    def _execute_step(self, step_name: str, sock, buf) -> tuple[dict, str]:
        if step_name == "right_wall":
            return self._capture_right_wall(sock, buf)
        if step_name == "front_wall":
            return self._capture_front_wall(sock, buf)
        if step_name == "rear_wall":
            return self._capture_rear_wall(sock, buf)
        return self._solve_draft_spin(self._capture_spin_steps(sock, buf))

    def _run_worker(self, step_name: str):
        sock = None
        buf = bytearray()
        with_lds = True
        with_motors = step_name == "spin"
        try:
            sock, buf = self._connect_raw(with_lds=with_lds, with_motors=with_motors)
            step_res, msg = self._execute_step(step_name, sock, buf)
            with self.lock:
                self.draft[step_name] = step_res
                self.message = msg
            self._log(msg)
        except Exception as exc:
            err_msg = f"{step_name} failed: {exc}"
            with self.lock:
                self.error = err_msg
                self.message = err_msg
            self._log(err_msg)
        finally:
            self._close_raw(sock, buf, with_lds=with_lds, with_motors=with_motors)
            with self.lock:
                self.active = False

    def apply_draft(self) -> dict:
        with self.lock:
            saved = load_kinematics()
            cand = self._compute_preview(self.draft, saved)
            if cand is None:
                raise ValueError("No calibration measurements captured yet")
            cand["calibrated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            saved_out = save_kinematics(cand)
            self.message = "Saved calibrated kinematics & ready for #GEOM apply"
            self.error = ""
            return saved_out

    def reset_defaults(self) -> dict:
        with self.lock:
            self.draft = {}
            self.error = ""
            saved_out = reset_kinematics()
            self.message = "Reset kinematics to reference Botvac D3 defaults"
            return saved_out

    def get_status(self) -> dict:
        saved = load_kinematics()
        with self.lock:
            preview = self._compute_preview(self.draft, saved)
            return {
                "active": self.active,
                "current_step": self.current_step,
                "progress": self.progress,
                "total_steps": self.total_steps,
                "message": self.message,
                "error": self.error,
                "draft": dict(self.draft),
                "preview": preview,
                "saved": saved,
                "cpp_snippet": format_cpp_snippet(preview or saved),
                "geom_cmd": format_geom_command(preview or saved),
            }
