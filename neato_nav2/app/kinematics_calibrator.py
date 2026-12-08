#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Guided 4-step robot kinematics calibration, ICP spin solver, and #GEOM persistence."""

import json
import math
import os
import socket
import threading
import time
import urllib.request

import numpy as np

KINEMATICS_PATH = "/data/kinematics.json"
MIRROR_KINEMATICS_PATH = "/homeassistant/neato_nav2/kinematics.json"

DEFAULT_KINEMATICS = {
    "wheel_base_m": 0.2555,
    "d_front_x": 0.1525,
    "d_half_w": 0.1680,
    "d_rear_r": 0.1836,
    "laser_x_offset": -0.0929,
    "laser_y_offset": -0.0007,
    "wall_sensor_zero_mm": 50.0,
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


def _normalize_kinematics(raw: dict | None) -> dict:
    out = dict(DEFAULT_KINEMATICS)
    if isinstance(raw, dict):
        for k, default_val in DEFAULT_KINEMATICS.items():
            if k not in raw or raw[k] is None:
                continue
            if isinstance(default_val, bool):
                out[k] = bool(raw[k])
            elif isinstance(default_val, float):
                try:
                    out[k] = float(raw[k])
                except (TypeError, ValueError):
                    pass
            elif isinstance(default_val, str):
                out[k] = str(raw[k])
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
    """Persist normalized kinematics to /data and mirror under /homeassistant/neato_nav2 if present."""
    norm = _normalize_kinematics(data)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(norm, f, indent=2)
    if mirror_path and os.path.isdir(os.path.dirname(mirror_path)):
        try:
            with open(mirror_path, "w", encoding="utf-8", newline="\n") as f:
                json.dump(norm, f, indent=2)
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


def _scan_to_xy(scan, flip_y: bool = False) -> np.ndarray:
    arr = np.asarray(scan, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    ang = np.deg2rad(arr[:, 0])
    dist = arr[:, 1]
    x = dist * np.cos(ang)
    y = dist * np.sin(ang)
    if flip_y:
        y = -y
    return np.column_stack([x, y])


def _rot2d(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _best_fit_transform_2d(src: np.ndarray, dst: np.ndarray):
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    H = (src - mu_s).T @ (dst - mu_d)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = mu_d - R @ mu_s
    return R, t


def _icp_2d(src: np.ndarray, dst: np.ndarray, init_theta: float = 0.0, init_t=None, max_dist: float = 150.0, max_iter: int = 60):
    R = _rot2d(init_theta)
    t = np.zeros(2, dtype=np.float64) if init_t is None else np.array(init_t, dtype=np.float64)
    for it in range(max_iter):
        transformed = (src @ R.T) + t
        diff = transformed[:, None, :] - dst[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        nn_idx = np.argmin(d2, axis=1)
        nn_d = np.sqrt(d2[np.arange(len(src)), nn_idx])
        thresh = max_dist if it < 10 else min(max_dist, max(35.0, float(np.percentile(nn_d, 85)) * 1.8))
        mask = nn_d <= thresh
        if np.sum(mask) < 15:
            mask = np.argsort(nn_d)[: max(15, len(src) // 3)]
        dR, dt = _best_fit_transform_2d(transformed[mask], dst[nn_idx[mask]])
        R = dR @ R
        t = dR @ t + dt
        if abs(math.atan2(dR[1, 0], dR[0, 0])) < 1e-6 and float(np.linalg.norm(dt)) < 1e-3 and it >= 10:
            break
    transformed = (src @ R.T) + t
    diff = transformed[:, None, :] - dst[None, :, :]
    nn_d = np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))
    inliers = nn_d <= 40.0
    rms = float(np.sqrt(np.mean(nn_d[inliers] ** 2))) if np.any(inliers) else float(np.sqrt(np.mean(nn_d ** 2)))
    return math.atan2(R[1, 0], R[0, 0]), t, rms, int(np.sum(inliers))


def _estimate_normals_per_scan(scans_world, max_step_mm: float = 180.0):
    all_n = []
    all_v = []
    for pts in scans_world:
        n = np.zeros_like(pts)
        v = np.zeros(len(pts), dtype=bool)
        for i in range(len(pts)):
            nbrs = pts[max(0, i - 3) : min(len(pts), i + 4)]
            d2 = np.sum((nbrs - pts[i]) ** 2, axis=1)
            nbrs = nbrs[d2 < max_step_mm ** 2]
            if len(nbrs) < 3:
                continue
            centered = nbrs - nbrs.mean(axis=0)
            eigvals, eigvecs = np.linalg.eigh(centered.T @ centered)
            if eigvals[1] > 6.0 * max(eigvals[0], 1e-6):
                n[i] = eigvecs[:, 0]
                v[i] = True
        all_n.append(n)
        all_v.append(v)
    return all_n, all_v


def _icp_point_to_line_2d(src, dst, dst_normals, dst_valid, init_theta, init_t, max_dist: float = 50.0, max_iter: int = 40):
    theta = float(init_theta)
    t = np.array(init_t, dtype=np.float64)
    for _ in range(max_iter):
        R = _rot2d(theta)
        p = (src @ R.T) + t
        diff = p[:, None, :] - dst[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        nn_idx = np.argmin(d2, axis=1)
        nn_d = np.sqrt(d2[np.arange(len(src)), nn_idx])
        mask = (nn_d <= max_dist) & dst_valid[nn_idx]
        if np.sum(mask) < 20:
            break
        pm = p[mask]
        qm = dst[nn_idx[mask]]
        nm = dst_normals[nn_idx[mask]]
        cross = pm[:, 0] * nm[:, 1] - pm[:, 1] * nm[:, 0]
        A = np.column_stack([cross, nm[:, 0], nm[:, 1]])
        b = -np.sum((pm - qm) * nm, axis=1)
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        dth, dtx, dty = float(sol[0]), float(sol[1]), float(sol[2])
        theta += dth
        t[0] += dtx
        t[1] += dty
        if abs(dth) < 1e-6 and math.hypot(dtx, dty) < 1e-3:
            break
    R = _rot2d(theta)
    p = (src @ R.T) + t
    diff = p[:, None, :] - dst[None, :, :]
    nn_d = np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))
    inliers = nn_d <= 35.0
    rms = float(np.sqrt(np.mean(nn_d[inliers] ** 2))) if np.any(inliers) else float(np.sqrt(np.mean(nn_d ** 2)))
    return theta, t, rms, int(np.sum(inliers))


def analyze_right_wall(wall_samples_mm, scan_pts=None) -> dict:
    """Measure WallSensor zero-gap IR reading when robot right side is flush to a wall."""
    vals = [float(x) for x in wall_samples_mm if x is not None and 20.0 <= float(x) <= 180.0]
    if not vals:
        raise ValueError("No valid WallSensor readings captured against right wall")
    arr = np.asarray(vals, dtype=np.float64)
    res = {
        "wall_sensor_zero_mm": round(float(np.median(arr)), 2),
        "min_mm": round(float(np.min(arr)), 2),
        "max_mm": round(float(np.max(arr)), 2),
        "samples": [round(float(v), 2) for v in vals],
        "n_samples": len(vals),
    }
    if scan_pts:
        right_proj = [
            -float(d) * math.sin(math.radians(float(deg)))
            for deg, d in ((p[0], p[1]) for p in scan_pts)
            if 245 <= int(deg) <= 295 and 140 <= float(d) <= 600
        ]
        if len(right_proj) >= 3:
            r_arr = np.asarray(right_proj, dtype=np.float64)
            res["right_wall_lds_mm"] = round(float(np.median(r_arr)), 1)
            res["d_half_w_est_m"] = round(float(np.median(r_arr)) / 1000.0, 4)
            res["n_right_rays"] = len(right_proj)
    return res


def analyze_front_wall(scan_pts, sensors=None) -> dict:
    """Measure LDS turret-to-flat-front distance when front bumper is flush to a wall."""
    proj = []
    at0_mm = None
    for p in scan_pts or []:
        deg = int(p[0])
        dist = float(p[1])
        if (deg <= 20 or deg >= 340) and 140 <= dist <= 500:
            perp = dist * math.cos(math.radians(deg))
            proj.append(perp)
            if deg == 0:
                at0_mm = dist
    if len(proj) < 3:
        raise ValueError(f"Insufficient front LIDAR rays (found {len(proj)}, need >= 3 within +-20 deg)")
    arr = np.asarray(proj, dtype=np.float64)
    out = {
        "turret_to_front_mm": round(float(np.median(arr)), 1),
        "min_mm": round(float(np.min(arr)), 1),
        "max_mm": round(float(np.max(arr)), 1),
        "at0_mm": round(float(at0_mm), 1) if at0_mm is not None else None,
        "n_rays": len(proj),
    }
    if isinstance(sensors, dict):
        out["lfront_hit"] = bool(sensors.get("LFRONTBIT", 0))
        out["rfront_hit"] = bool(sensors.get("RFRONTBIT", 0))
    return out


def analyze_rear_wall(scan_pts) -> dict:
    """Measure LDS turret-to-rear distance when rear edge is flush to a wall (using oblique rays when blind)."""
    direct_proj = []
    oblique_proj = []
    valid_rear_angles = set()
    for p in scan_pts or []:
        deg = int(p[0])
        dist = float(p[1])
        if 165 <= deg <= 195:
            valid_rear_angles.add(deg)
            if 140 <= dist <= 450:
                direct_proj.append(-dist * math.cos(math.radians(deg)))
        elif (110 <= deg <= 164 or 196 <= deg <= 250) and 140 <= dist <= 550:
            val = -dist * math.cos(math.radians(deg))
            if 40.0 <= val <= 240.0:
                oblique_proj.append(val)

    blind_rear_count = 31 - len(valid_rear_angles)
    if len(direct_proj) >= 3:
        arr = np.asarray(direct_proj, dtype=np.float64)
        method = "direct"
    elif len(oblique_proj) >= 3:
        raw = np.asarray(oblique_proj, dtype=np.float64)
        # Focus on the closest wall cluster within 25 mm of the 15th percentile to reject distant side returns
        anchor = float(np.percentile(raw, 15))
        cluster = raw[raw <= anchor + 25.0]
        arr = cluster if len(cluster) >= 3 else raw
        method = "oblique"
    else:
        raise ValueError(
            f"Insufficient rear LIDAR rays (direct={len(direct_proj)}, oblique={len(oblique_proj)})"
        )
    return {
        "turret_to_rear_mm": round(float(np.median(arr)), 1),
        "min_mm": round(float(np.min(arr)), 1),
        "max_mm": round(float(np.max(arr)), 1),
        "n_rays": int(len(arr)),
        "blind_rear_count": int(blind_rear_count),
        "method": method,
    }


def solve_spin_kinematics(
    steps,
    turret_to_front_mm: float = 245.4,
    turret_to_rear_mm: float = 90.7,
    d_half_w_mm: float = 168.0,
) -> dict:
    """Solve wheelbase and turret-to-axle offsets from a multi-step in-place spin scan set."""
    if not steps or len(steps) < 10:
        raise ValueError(f"Insufficient spin steps: {len(steps) if steps else 0} (need >= 10)")

    s0_raw = _scan_to_xy(steps[0]["scan"], flip_y=False)
    s1_raw = _scan_to_xy(steps[1]["scan"], flip_y=False)
    th_pos, _, rms_pos, inl_pos = _icp_2d(s1_raw, s0_raw, init_theta=math.radians(30.0))
    th_neg, _, rms_neg, inl_neg = _icp_2d(s1_raw, s0_raw, init_theta=math.radians(-30.0))
    dtheta_raw = th_pos if (inl_pos > inl_neg or (inl_pos == inl_neg and rms_pos < rms_neg)) else th_neg
    lds_is_cw = bool(dtheta_raw < 0.0)

    scans = [_scan_to_xy(s["scan"], flip_y=lds_is_cw) for s in steps]
    left_mm = np.array([s["left_mm"] for s in steps], dtype=np.float64)
    right_mm = np.array([s["right_mm"] for s in steps], dtype=np.float64)

    thetas = [0.0]
    ts = [np.zeros(2, dtype=np.float64)]
    for k in range(1, len(scans)):
        dth, dt, _, _ = _icp_2d(scans[k], scans[k - 1], init_theta=math.radians(30.0))
        R_prev = _rot2d(thetas[-1])
        thetas.append(thetas[-1] + dth)
        ts.append(ts[-1] + R_prev @ dt)

    scan_rms = []
    for _ in range(3):
        scans_world = [(scans[j] @ _rot2d(thetas[j]).T) + ts[j] for j in range(len(scans))]
        scan_normals, scan_valid = _estimate_normals_per_scan(scans_world)
        new_thetas = []
        new_ts = []
        scan_rms = []
        for k in range(len(scans)):
            cloud = np.vstack([scans_world[j] for j in range(len(scans)) if j != k])
            normals = np.vstack([scan_normals[j] for j in range(len(scans)) if j != k])
            valid = np.concatenate([scan_valid[j] for j in range(len(scans)) if j != k])
            th_k, t_k, rms_k, inl_k = _icp_point_to_line_2d(
                scans[k], cloud, normals, valid, thetas[k], ts[k]
            )
            new_thetas.append(th_k)
            new_ts.append(t_k)
            scan_rms.append((rms_k, inl_k))
        th0 = new_thetas[0]
        R0_inv = _rot2d(-th0)
        t0 = new_ts[0]
        thetas = [th - th0 for th in new_thetas]
        ts = [R0_inv @ (t - t0) for t in new_ts]

    thetas = np.unwrap(np.array(thetas, dtype=np.float64))
    ts = np.array(ts, dtype=np.float64)

    axle_xy = np.zeros_like(ts)
    for k in range(1, len(steps)):
        dL = left_mm[k] - left_mm[k - 1]
        dR = right_mm[k] - right_mm[k - 1]
        ds = 0.5 * (dL + dR)
        th_mid = 0.5 * (thetas[k - 1] + thetas[k])
        axle_xy[k] = axle_xy[k - 1] + ds * np.array([math.cos(th_mid), math.sin(th_mid)])
    ts_corr = ts - axle_xy

    wb_steps = []
    for k in range(1, len(steps)):
        dL = left_mm[k] - left_mm[k - 1]
        dR = right_mm[k] - right_mm[k - 1]
        dth = thetas[k] - thetas[k - 1]
        if abs(dth) > 0.05:
            wb_steps.append((dR - dL) / dth)
    total_dR_minus_dL = (right_mm[-1] - right_mm[0]) - (left_mm[-1] - left_mm[0])
    total_dtheta = thetas[-1] - thetas[0]
    wb_total = total_dR_minus_dL / total_dtheta

    rows = []
    rhs = []
    for k in range(len(steps)):
        c, s = math.cos(thetas[k]), math.sin(thetas[k])
        rows.append([1.0, 0.0, c, -s])
        rhs.append(ts_corr[k, 0])
        rows.append([0.0, 1.0, s, c])
        rhs.append(ts_corr[k, 1])
    M4 = np.array(rows, dtype=np.float64)
    b4 = np.array(rhs, dtype=np.float64)
    sol4, _, _, _ = np.linalg.lstsq(M4, b4, rcond=None)
    _, _, lx4, ly4 = [float(v) for v in sol4]
    pred4 = (M4 @ sol4).reshape(-1, 2)
    res4 = np.linalg.norm(ts_corr - pred4, axis=1)
    rms4 = float(np.sqrt(np.mean(res4 ** 2)))
    max4 = float(np.max(res4))

    d_front_x_mm = float(turret_to_front_mm) + lx4
    d_rear_r_mm = float(turret_to_rear_mm) - lx4
    d_corner_swing_mm = math.hypot(d_front_x_mm, float(d_half_w_mm))

    return {
        "ok": bool(rms4 <= 10.0 and len(steps) >= 10),
        "n_steps": len(steps),
        "lds_is_cw": lds_is_cw,
        "total_rotation_deg": round(float(math.degrees(total_dtheta)), 2),
        "wheel_base_median_mm": round(float(np.median(wb_steps)), 2) if wb_steps else round(wb_total, 2),
        "wheel_base_std_mm": round(float(np.std(wb_steps)), 2) if wb_steps else 0.0,
        "wheel_base_total_mm": round(float(wb_total), 2),
        "laser_x_offset_mm": round(lx4, 2),
        "laser_y_offset_mm": round(ly4, 2),
        "circle_radius_mm": round(math.hypot(lx4, ly4), 2),
        "rms_residual_mm": round(rms4, 2),
        "max_residual_mm": round(max4, 2),
        "scan_rms_max_mm": round(max(r[0] for r in scan_rms), 2) if scan_rms else 0.0,
        "wheel_base_m": round(wb_total / 1000.0, 4),
        "laser_x_offset": round(lx4 / 1000.0, 4),
        "laser_y_offset": round(ly4 / 1000.0, 4),
        "d_front_x": round(d_front_x_mm / 1000.0, 4),
        "d_rear_r": round(d_rear_r_mm / 1000.0, 4),
        "d_corner_swing_r": round(d_corner_swing_mm / 1000.0, 4),
    }


def _parse_kv(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if "," in line:
            k, v = line.split(",", 1)
            out[k.strip()] = v.strip()
    return out


def _parse_lds(text: str) -> list:
    pts = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4 and parts[0].isdigit():
            try:
                deg = int(parts[0])
                dist = int(parts[1])
                intensity = int(parts[2])
                err = int(parts[3])
            except ValueError:
                continue
            if err == 0 and 140 <= dist <= 5000:
                pts.append([deg, dist, intensity])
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

    def _connect_raw(self, with_lds: bool = True, with_motors: bool = False):
        self._ha_switch("turn_on")
        sock = None
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            try:
                sock = socket.create_connection((self.robot_host, self.robot_port), timeout=2.0)
                break
            except OSError:
                time.sleep(0.4)
        if sock is None:
            raise RuntimeError(f"Could not connect to {self.robot_host}:{self.robot_port}")
        buf = bytearray()
        time.sleep(0.25)
        sock.settimeout(0.1)
        while True:
            try:
                if not sock.recv(4096):
                    break
            except socket.timeout:
                break
        self._send_cmd(sock, buf, "TestMode On")
        if with_lds:
            self._send_cmd(sock, buf, "SetLDSRotation On")
        if with_motors:
            self._send_cmd(sock, buf, "SetMotor LWheelEnable RWheelEnable")
        if with_lds:
            time.sleep(3.2)
            self._send_cmd(sock, buf, "GetLDSScan")
        return sock, buf

    def _close_raw(self, sock, buf, with_lds: bool = True, with_motors: bool = False):
        if sock is not None:
            cmds = []
            if with_motors:
                cmds.append("SetMotor LWheelDist 1 RWheelDist 1 Speed 20")
            if with_lds:
                cmds.append("SetLDSRotation Off")
            cmds.append("TestMode Off")
            for cmd in cmds:
                try:
                    self._send_cmd(sock, buf, cmd, timeout=2.0)
                except Exception:
                    pass
            try:
                sock.close()
            except Exception:
                pass
        try:
            self._ha_switch("turn_off")
        except Exception:
            pass

    def _compute_preview(self, draft: dict, saved: dict) -> dict | None:
        rw = draft.get("right_wall")
        fw = draft.get("front_wall")
        bw = draft.get("rear_wall")
        sp = draft.get("spin")
        if not (rw or fw or bw or sp):
            return None
        cand = dict(saved)
        if rw:
            cand["wall_sensor_zero_mm"] = float(rw["wall_sensor_zero_mm"])
            if "d_half_w_est_m" in rw:
                cand["d_half_w"] = float(rw["d_half_w_est_m"])
        t_front_mm = float(fw["turret_to_front_mm"]) if fw else round(cand["turret_to_front_m"] * 1000.0, 1)
        t_rear_mm = float(bw["turret_to_rear_mm"]) if bw else round(cand["turret_to_rear_m"] * 1000.0, 1)
        cand["turret_to_front_m"] = round(t_front_mm / 1000.0, 4)
        cand["turret_to_rear_m"] = round(t_rear_mm / 1000.0, 4)
        if sp:
            half_w_mm = round(cand["d_half_w"] * 1000.0, 1)
            lx_mm = float(sp["laser_x_offset_mm"])
            cand["wheel_base_m"] = float(sp["wheel_base_m"])
            cand["laser_x_offset"] = float(sp["laser_x_offset"])
            cand["laser_y_offset"] = float(sp["laser_y_offset"])
            cand["lds_is_cw"] = bool(sp["lds_is_cw"])
            cand["rms_residual_mm"] = float(sp["rms_residual_mm"])
            cand["d_front_x"] = round((t_front_mm + lx_mm) / 1000.0, 4)
            cand["d_rear_r"] = round((t_rear_mm - lx_mm) / 1000.0, 4)
        else:
            lx_mm = cand["laser_x_offset"] * 1000.0
            cand["d_front_x"] = round((t_front_mm + lx_mm) / 1000.0, 4)
            cand["d_rear_r"] = round((t_rear_mm - lx_mm) / 1000.0, 4)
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

    def _run_worker(self, step_name: str):
        sock = None
        buf = bytearray()
        with_lds = step_name != "right_wall"
        with_motors = step_name == "spin"
        try:
            sock, buf = self._connect_raw(with_lds=with_lds, with_motors=with_motors)
            if step_name == "right_wall":
                samples = []
                for _ in range(5):
                    analog = _parse_kv(self._send_cmd(sock, buf, "GetAnalogSensors"))
                    val = analog.get("WallSensorInMM") or analog.get("WallSensor")
                    if val is not None:
                        samples.append(float(val))
                    time.sleep(0.12)
                step_res = analyze_right_wall(samples)
                msg = f"Right wall zero = {step_res['wall_sensor_zero_mm']:.1f} mm"
            elif step_name == "front_wall":
                dig = _parse_kv(self._send_cmd(sock, buf, "GetDigitalSensors"))
                pts = _parse_lds(self._send_cmd(sock, buf, "GetLDSScan"))
                step_res = analyze_front_wall(pts, {k: int(dig.get(k, "0")) for k in SENSOR_FLAGS})
                msg = f"Turret -> front bumper = {step_res['turret_to_front_mm']:.1f} mm ({step_res['n_rays']} rays)"
            elif step_name == "rear_wall":
                pts = _parse_lds(self._send_cmd(sock, buf, "GetLDSScan"))
                step_res = analyze_rear_wall(pts)
                msg = f"Turret -> rear edge = {step_res['turret_to_rear_mm']:.1f} mm ({step_res['method']}, {step_res['n_rays']} rays)"
            else:
                steps_data = []
                for step in range(13):
                    dig = _parse_kv(self._send_cmd(sock, buf, "GetDigitalSensors"))
                    tripped = [k for k in SENSOR_FLAGS if dig.get(k, "0") == "1"]
                    if tripped:
                        raise RuntimeError(f"Aborted at step {step}: tripped {tripped}")
                    mot = _parse_kv(self._send_cmd(sock, buf, "GetMotors"))
                    pts = _parse_lds(self._send_cmd(sock, buf, "GetLDSScan"))
                    steps_data.append(
                        {
                            "step": step,
                            "left_mm": int(mot.get("LeftWheel_PositionInMM", "0")),
                            "right_mm": int(mot.get("RightWheel_PositionInMM", "0")),
                            "scan": pts,
                        }
                    )
                    with self.lock:
                        self.progress = step + 1
                        self.message = f"Spin capture {step + 1}/13 (L={steps_data[-1]['left_mm']} R={steps_data[-1]['right_mm']} mm)"
                    if step < 12:
                        self._send_cmd(sock, buf, "SetMotor LWheelDist -67 RWheelDist 67 Speed 55")
                        time.sleep(2.4)
                saved = load_kinematics()
                with self.lock:
                    fw = self.draft.get("front_wall")
                    bw = self.draft.get("rear_wall")
                    rw = self.draft.get("right_wall")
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
