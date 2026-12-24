# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat CC<=5 zero-nesting helpers for kinematics_calibrator."""

import json
import os
import socket
import time


def coerce_float(val, default_val):
    try:
        return float(val)
    except (TypeError, ValueError):
        return default_val


def coerce_value(val, default_val):
    if isinstance(default_val, bool):
        return bool(val)
    if isinstance(default_val, float):
        return coerce_float(val, default_val)
    return str(val) if isinstance(default_val, str) else default_val


def try_load_json_file(candidate: str):
    if not (candidate and os.path.isfile(candidate)):
        return None
    try:
        with open(candidate, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def mirror_json_atomic(mirror_path: str, norm: dict):
    try:
        mtmp = f"{mirror_path}.tmp.{os.getpid()}"
        with open(mtmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(norm, f, indent=2)
        os.replace(mtmp, mirror_path)
    except Exception:
        pass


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


def lds_tuple_valid(err: int, dist: int) -> bool:
    return err == 0 and 140 <= dist <= 5000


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
