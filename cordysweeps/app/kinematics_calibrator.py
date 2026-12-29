#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Guided 4-step robot kinematics calibration, persistence, and #GEOM formatting."""

import json
import math
import os
import socket
import threading
import time

from ha_supervisor import supervisor_request
from chassis_geom import chassis_half_w_m, laser_y_offset_m, normalize_wall_sensor, turret_extent_front_m, turret_extent_rear_m
from kinematics_calibrator_helpers import (
    apply_env_kinematics_defaults, coerce_kin_field, coerce_value, draft_half_w_mm, drain_socket_once,
    esphome_http_switch, esphome_http_switch_enabled, format_geom2_fields, lds_tuple_valid, mirror_json_atomic,
    parse_kv_entry, read_wall_sensor_sample, recv_chunk_into, require_wheel_positions, resolved_kin_paths,
    safe_send_close_cmd, sync_derived_turret_dims, try_connect_once, try_load_json_file, wall_lds_mm_window,
)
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
    "KINEMATICS_PATH", "MIRROR_KINEMATICS_PATH", "DEFAULT_KINEMATICS", "SENSOR_FLAGS",
    "load_kinematics", "save_kinematics", "reset_kinematics",
    "format_geom_command", "format_geom2_command", "format_cpp_snippet",
    "analyze_right_wall", "analyze_front_wall", "analyze_rear_wall", "solve_spin_kinematics",
    "KinematicsCalibrator", "_scan_to_xy", "_rot2d", "_best_fit_transform_2d",
    "_icp_2d", "_estimate_normals_per_scan", "_icp_point_to_line_2d",
]

KINEMATICS_PATH = "/data/kinematics.json"
MIRROR_KINEMATICS_PATH = "/homeassistant/neato_nav2/kinematics.json"

DEFAULT_KINEMATICS = {
    "chassis_shape": "d_shape",
    "chassis_radius_m": 0.1680,
    "brush_offset_x_m": 0.105,
    "brush_width_m": 0.280,
    "brush_depth_m": 0.105,
    "wall_sensor": "right",
    "wheel_base_m": 0.2555,
    "d_front_x": 0.1525,
    "d_half_w": 0.1680,
    "d_rear_r": 0.1836,
    "laser_x_offset": -0.0929,
    "laser_y_offset": -0.0007,
    "lds_lat_offset_m": 0.0135,
    "corner_r": 0.018,
    "blind_sectors_deg": [[248, 258], [294, 302]],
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
    "LSIDEBIT", "LFRONTBIT", "RSIDEBIT", "RFRONTBIT",
    "SNSR_LEFT_WHEEL_EXTENDED", "SNSR_RIGHT_WHEEL_EXTENDED",
)


def _coerce_value(val, default_val):
    return coerce_value(val, default_val)


def _apply_norm_field(out: dict, raw: dict, k: str, default_val):
    from robot_profiles_helpers import is_valid_kin_update_val
    val = raw.get(k)
    if not is_valid_kin_update_val(k, val, default_val): return
    out[k] = coerce_kin_field(k, val, out.get(k, default_val))
def _sync_round_dims(out: dict, raw=None) -> dict: return sync_derived_turret_dims(out, raw)


def _normalize_kinematics(raw: dict | None) -> dict:
    out = dict(DEFAULT_KINEMATICS)
    if isinstance(raw, dict):
        for k, default_val in DEFAULT_KINEMATICS.items():
            _apply_norm_field(out, raw, k, default_val)
    return _sync_round_dims(out, raw)


def _overlay_kin_fields(out: dict, hit) -> dict:
    if isinstance(hit, dict):
        for k, default_val in DEFAULT_KINEMATICS.items():
            _apply_norm_field(out, hit, k, default_val)
    return _sync_round_dims(out, hit)


def load_kinematics(path: str = None) -> dict:
    """Load persisted robot kinematics JSON; env overrides apply only to uncalibrated/missing keys."""
    eff_path, eff_mirror = resolved_kin_paths(path, None)
    cands = (eff_path, eff_mirror) if eff_mirror else (eff_path,)
    hit = next((d for c in cands if (d := try_load_json_file(c)) is not None), None)
    out = dict(DEFAULT_KINEMATICS)
    apply_env_kinematics_defaults(out)
    return _overlay_kin_fields(out, hit)


def save_kinematics(data: dict, path: str = None, mirror_path: str = None) -> dict:
    """Persist normalized kinematics atomically to active data dir and optional HA mirror."""
    from kinematics_calibrator_helpers import should_mirror_kin
    from web.atomic_io import atomic_write_text
    eff_path, eff_mirror = resolved_kin_paths(path, mirror_path)
    norm = _normalize_kinematics(data)
    atomic_write_text(eff_path, json.dumps(norm, indent=2))
    if should_mirror_kin(eff_path, eff_mirror):
        mirror_json_atomic(eff_mirror, norm)
    return norm


def reset_kinematics(path: str = None, mirror_path: str = None) -> dict:
    """Reset persisted kinematics back to factory/reference Botvac D3 defaults."""
    return save_kinematics(dict(DEFAULT_KINEMATICS), path=path, mirror_path=mirror_path)


def format_geom_command(k: dict) -> str:
    """Build onboard #GEOM command for cordysweeps_bridge.h."""
    nk = _normalize_kinematics(k)
    return (
        f"#GEOM {nk['wheel_base_m']:.4f} {nk['d_front_x']:.4f} "
        f"{nk['d_half_w']:.4f} {nk['d_rear_r']:.4f} "
        f"{nk['laser_x_offset']:.4f} {nk['wall_sensor_zero_mm']:.2f}"
    )


def format_geom2_command(k: dict, max_lin: float = 0.24, max_ang: float = 0.75, lds_min_m: float = 0.16, lds_max_m: float = 5.05, cliff_mm: float = 80.0, clean_lin: float = None, edge_lin: float = None, stop_mm=None, vac_rearm=None, brush_rearm=None, side_brush=None) -> str:
    """Build extended #GEOM2 key=value command for proto>=2 bridges."""
    return format_geom2_fields(_normalize_kinematics(k), max_lin, max_ang, lds_min_m, lds_max_m, cliff_mm=cliff_mm, clean_lin=clean_lin, edge_lin=edge_lin, stop_mm=stop_mm, vac_rearm=vac_rearm, brush_rearm=brush_rearm, side_brush=side_brush)


def format_cpp_snippet(k: dict) -> str:
    """Generate C++ constexpr defaults matching firmware/esp32_bridge/cordysweeps_bridge.h."""
    nk = _normalize_kinematics(k)
    return "\n".join([
        f"static constexpr float DEFAULT_WHEEL_BASE_M = {nk['wheel_base_m']:.4f}f;",
        f"static constexpr float DEFAULT_D_FRONT_X = {nk['d_front_x']:.4f}f;",
        f"static constexpr float DEFAULT_D_HALF_W = {nk['d_half_w']:.4f}f;",
        f"static constexpr float DEFAULT_D_REAR_R = {nk['d_rear_r']:.4f}f;",
        f"static constexpr float DEFAULT_LASER_X_OFFSET = {nk['laser_x_offset']:.4f}f;",
        f"static constexpr float DEFAULT_WALL_SENSOR_ZERO_MM = {nk['wall_sensor_zero_mm']:.1f}f;",
    ])


def _parse_kv(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        parse_kv_entry(out, line)
    return out


def _parse_lds_ints(parts: list):
    if len(parts) < 4 or not parts[0].isdigit():
        return None
    try:
        return int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
    except ValueError:
        return None


def _parse_lds_line(line: str):
    tup = _parse_lds_ints([p.strip() for p in line.split(",")])
    if tup is None:
        return None
    deg, dist, intensity, err = tup
    return [deg, dist, intensity] if lds_tuple_valid(err, dist) else None


def _parse_lds(text: str) -> list:
    parsed = (_parse_lds_line(line) for line in text.splitlines())
    return [pt for pt in parsed if pt is not None]


class KinematicsCalibrator:
    """Thread-safe raw-UART kinematics calibration runner exposed via Web UI & REST API."""

    def __init__(self, robot_host: str, robot_port: int, bridge_switch_entity: str, sup_token: str, logger=None, bridge_gen: int = 3):
        self.robot_host = robot_host
        self.robot_port = int(robot_port)
        self.bridge_switch_entity = (bridge_switch_entity or "").strip()
        self.sup_token = (sup_token or "").strip()
        self.bridge_gen = self.default_bridge_gen = int(bridge_gen or 3)
        self.stop_dist_mm = __import__("robot_tuning_env").env_stop_dist_mm()
        self.logger = logger
        self.lock = threading.RLock()
        self.active = False
        self.current_step = ""
        self.progress = 0
        self.total_steps = 0
        self.message = "Ready"
        self.error = ""
        self.draft = {}
        self.cancel_ev = threading.Event()

    def _log(self, msg: str):
        if self.logger:
            self.logger.info(f"[calibrator] {msg}")

    def _ha_switch(self, action: str):
        if self.bridge_switch_entity and self.sup_token:
            supervisor_request("POST", f"/core/api/services/switch/{action}", self.sup_token, {"entity_id": self.bridge_switch_entity}, timeout=8.0)
            return
        if esphome_http_switch_enabled():
            esphome_http_switch(self.robot_host, action)

    def _parse_kv_fn(self, text: str) -> dict:
        return _parse_kv(text)

    def _recv_eom(self, sock: socket.socket, buf: bytearray, timeout: float = 4.0):
        deadline = time.monotonic() + timeout
        sock.settimeout(0.4)
        while b"\x1a" not in buf and time.monotonic() <= deadline:
            recv_chunk_into(sock, buf)
        if b"\x1a" not in buf:
            raise TimeoutError("Timeout waiting for UART response")
        idx = buf.index(b"\x1a")
        msg = bytes(buf[:idx]).decode("utf-8", errors="replace")
        del buf[: idx + 1]
        return msg

    def _send_cmd(self, sock: socket.socket, buf: bytearray, cmd: str, timeout: float = 4.0) -> str:
        sock.sendall((cmd + "\n").encode("ascii"))
        return self._recv_eom(sock, buf, timeout=timeout)

    def _drain_socket(self, sock: socket.socket):
        sock.settimeout(0.1)
        while drain_socket_once(sock):
            pass

    def _wait_tcp_connect(self, timeout: float = 20.0) -> socket.socket:
        deadline = time.monotonic() + timeout
        sock = None
        while sock is None and time.monotonic() < deadline:
            sock = try_connect_once(self.robot_host, self.robot_port)
        if sock is None:
            raise RuntimeError(f"Could not connect to {self.robot_host}:{self.robot_port}")
        return sock

    def _probe_bridge_gen(self, sock, buf) -> None:
        try:
            resp = self._send_cmd(sock, buf, "#CAPS", timeout=1.5)
            for tok in resp.replace("#CAPS", "").split():
                if tok.startswith("gen="):
                    self.bridge_gen = int(tok.split("=", 1)[1])
        except Exception:
            pass

    def _connect_raw(self, with_lds: bool = True, with_motors: bool = False):
        self._ha_switch("turn_on")
        sock = self._wait_tcp_connect()
        buf = bytearray()
        time.sleep(0.25)
        self._drain_socket(sock)
        self.bridge_gen = int(getattr(self, "default_bridge_gen", 3) or 3)
        self._probe_bridge_gen(sock, buf)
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
    def _resolve_stop_dist(bridge_gen: int, stop_dist_mm) -> int:
        if int(bridge_gen) == 2:
            return 0
        return max(0, int(stop_dist_mm)) if stop_dist_mm is not None else 1
    @classmethod
    def _close_raw_cmds(cls, with_lds: bool, with_motors: bool, bridge_gen: int = 3, stop_dist_mm=None) -> list:
        stop_d = cls._resolve_stop_dist(bridge_gen, stop_dist_mm)
        cmds = [f"SetMotor LWheelDist {stop_d} RWheelDist {stop_d} Speed {0 if stop_d == 0 else 20}"] if with_motors else []
        if with_lds: cmds.append("SetLDSRotation Off")
        return cmds + ["TestMode Off"]

    def _send_close_cmds(self, sock, buf, cmds: list):
        for cmd in cmds:
            safe_send_close_cmd(self, sock, buf, cmd)
        try: sock.close()
        except Exception: pass

    def _close_raw(self, sock, buf, with_lds: bool = True, with_motors: bool = False):
        if sock is not None:
            gen = int(getattr(self, "bridge_gen", 3) or 3)
            sd = getattr(self, "stop_dist_mm", None)
            self._send_close_cmds(sock, buf, self._close_raw_cmds(with_lds, with_motors, bridge_gen=gen, stop_dist_mm=sd))
        try: self._ha_switch("turn_off")
        except Exception: pass

    @staticmethod
    def _apply_rw_preview(cand: dict, rw):
        if not rw:
            return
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
        from kinematics_calibrator_helpers import sync_round_preview_radius
        sync_round_preview_radius(cand, saved, draft=draft)
        return cand

    def start_step(self, step_name: str):
        from web.standby_helpers import backend_op_blocked_err
        if (bk := backend_op_blocked_err("Raw UART calibration steps", "; use manual calibration values.", mgr=getattr(self, "mgr", None))) is not None:
            raise RuntimeError(bk["message"])
        if step_name not in ("right_wall", "front_wall", "rear_wall", "spin"):
            raise ValueError(f"Unknown calibration step: {step_name}")
        with self.lock:
            if self.active:
                raise RuntimeError(f"Calibration step '{self.current_step}' already running")
            self.cancel_ev.clear()
            self.active, self.current_step, self.progress = True, step_name, 0
            self.total_steps = 13 if step_name == "spin" else 1
            self.error, self.message = "", f"Running {step_name}..."
        threading.Thread(target=self._run_worker, args=(step_name,), daemon=True).start()

    def cancel(self) -> dict:
        self.cancel_ev.set()
        with self.lock:
            if self.active:
                self.message = "Cancelling calibration..."
            return {"success": True, "cancelling": True, "active": self.active}

    def _sample_right_wall_once(self, sock, buf):
        val = read_wall_sensor_sample(self, sock, buf)
        time.sleep(0.12)
        return val

    def _capture_right_wall(self, sock, buf) -> tuple[dict, str]:
        kin = load_kinematics()
        ws = normalize_wall_sensor(kin)
        if ws == "none": raise RuntimeError("No side wall IR sensor configured")
        samples = [v for v in (self._sample_right_wall_once(sock, buf) for _ in range(5)) if v is not None]
        pts = _parse_lds(self._send_cmd(sock, buf, "GetLDSScan"))
        lo_mm, hi_mm = wall_lds_mm_window(600.0, chassis_half_w_m(kin))
        step_res = analyze_right_wall(samples, scan_pts=pts, wall_sensor=ws, min_mm=lo_mm, max_mm=hi_mm, laser_y_offset_mm=laser_y_offset_m(kin) * 1000.0)
        return step_res, f"{ws.capitalize()} wall zero = {step_res['wall_sensor_zero_mm']:.1f} mm"
    def _capture_front_wall(self, sock, buf) -> tuple[dict, str]:
        dig, pts = _parse_kv(self._send_cmd(sock, buf, "GetDigitalSensors")), _parse_lds(self._send_cmd(sock, buf, "GetLDSScan"))
        lo_mm, hi_mm = wall_lds_mm_window(550.0, turret_extent_front_m(load_kinematics()))
        step_res = analyze_front_wall(pts, {k: int(dig.get(k, "0")) for k in SENSOR_FLAGS}, min_mm=lo_mm, max_mm=hi_mm)
        return step_res, f"Turret -> front bumper = {step_res['turret_to_front_mm']:.1f} mm ({step_res['n_rays']} rays)"
    def _capture_rear_wall(self, sock, buf) -> tuple[dict, str]:
        pts = _parse_lds(self._send_cmd(sock, buf, "GetLDSScan"))
        lo_mm, hi_mm = wall_lds_mm_window(550.0, turret_extent_rear_m(load_kinematics()))
        step_res = analyze_rear_wall(pts, min_mm=lo_mm, max_mm=hi_mm)
        return step_res, f"Turret -> rear edge = {step_res['turret_to_rear_mm']:.1f} mm ({step_res['method']}, {step_res['n_rays']} rays)"

    def _capture_one_spin_step(self, sock, buf, step: int) -> dict:
        if self.cancel_ev.is_set():
            raise RuntimeError("Calibration cancelled by user")
        dig = _parse_kv(self._send_cmd(sock, buf, "GetDigitalSensors"))
        tripped = [k for k in SENSOR_FLAGS if dig.get(k, "0") == "1"]
        if tripped:
            raise RuntimeError(f"Aborted at step {step}: tripped {tripped}")
        mot = _parse_kv(self._send_cmd(sock, buf, "GetMotors"))
        wl, wr = require_wheel_positions(mot, step)
        item = {"step": step, "left_mm": wl, "right_mm": wr, "scan": _parse_lds(self._send_cmd(sock, buf, "GetLDSScan"))}
        with self.lock:
            self.progress, self.message = step + 1, f"Spin capture {step + 1}/13 (L={item['left_mm']} R={item['right_mm']} mm)"
        return item

    def _advance_spin_if_more(self, sock, buf, step: int):
        if step < 12:
            step_mm = max(25, min(140, int(round(float(load_kinematics().get("wheel_base_m", 0.2555)) * math.pi * 1000.0 / 12.0))))
            self._send_cmd(sock, buf, f"SetMotor LWheelDist -{step_mm} RWheelDist {step_mm} Speed 55")
            if self.cancel_ev.wait(timeout=2.4):
                raise RuntimeError("Calibration cancelled by user")

    def _capture_spin_steps(self, sock, buf) -> list:
        steps_data = []
        for step in range(13):
            steps_data.append(self._capture_one_spin_step(sock, buf, step))
            self._advance_spin_if_more(sock, buf, step)
        return steps_data

    def _solve_draft_spin(self, steps_data: list) -> tuple[dict, str]:
        saved = load_kinematics()
        with self.lock:
            fw, bw, rw = self.draft.get("front_wall"), self.draft.get("rear_wall"), self.draft.get("right_wall")
            t_front_mm = float(fw["turret_to_front_mm"]) if fw else saved["turret_to_front_m"] * 1000.0
            t_rear_mm = float(bw["turret_to_rear_mm"]) if bw else saved["turret_to_rear_m"] * 1000.0
            half_w_mm = draft_half_w_mm(rw, saved)
        step_res = solve_spin_kinematics(
            steps_data,
            turret_to_front_mm=t_front_mm,
            turret_to_rear_mm=t_rear_mm,
            d_half_w_mm=half_w_mm,
            lds_is_cw=bool(saved.get("lds_is_cw", False)),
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
            if self.active:
                raise RuntimeError("Calibration step is currently running")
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
            if self.active:
                raise RuntimeError("Calibration step is currently running")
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
                "active": self.active, "current_step": self.current_step, "progress": self.progress,
                "total_steps": self.total_steps, "message": self.message, "error": self.error,
                "draft": dict(self.draft), "preview": preview, "saved": saved,
                "cpp_snippet": format_cpp_snippet(preview or saved), "geom_cmd": format_geom_command(preview or saved),
            }
