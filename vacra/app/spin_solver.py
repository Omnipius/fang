# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""2D ICP spin kinematics solver and wall-flush LIDAR/IR analyzers."""

import math

import numpy as np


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


def _icp_inlier_rms(src: np.ndarray, dst: np.ndarray, R: np.ndarray, t: np.ndarray, thresh_mm: float):
    transformed = (src @ R.T) + t
    diff = transformed[:, None, :] - dst[None, :, :]
    nn_d = np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))
    inliers = nn_d <= thresh_mm
    pool = nn_d[inliers] if np.any(inliers) else nn_d
    return float(np.sqrt(np.mean(pool ** 2))), int(np.sum(inliers))


def _icp_inlier_mask(nn_d: np.ndarray, it: int, max_dist: float, n_src: int):
    thresh = max_dist if it < 10 else min(max_dist, max(35.0, float(np.percentile(nn_d, 85)) * 1.8))
    mask = nn_d <= thresh
    return mask if np.sum(mask) >= 15 else np.argsort(nn_d)[: max(15, n_src // 3)]


def _icp_converged(it: int, dR: np.ndarray, dt: np.ndarray) -> bool:
    return it >= 10 and abs(math.atan2(dR[1, 0], dR[0, 0])) < 1e-6 and float(np.linalg.norm(dt)) < 1e-3


def _icp_step_2d(src: np.ndarray, dst: np.ndarray, R: np.ndarray, t: np.ndarray, it: int, max_dist: float):
    transformed = (src @ R.T) + t
    d2 = np.sum((transformed[:, None, :] - dst[None, :, :]) ** 2, axis=2)
    nn_idx = np.argmin(d2, axis=1)
    mask = _icp_inlier_mask(np.sqrt(d2[np.arange(len(src)), nn_idx]), it, max_dist, len(src))
    dR, dt = _best_fit_transform_2d(transformed[mask], dst[nn_idx[mask]])
    return dR @ R, dR @ t + dt, _icp_converged(it, dR, dt)


def _icp_2d(src: np.ndarray, dst: np.ndarray, init_theta: float = 0.0, init_t=None, max_dist: float = 150.0, max_iter: int = 60):
    R = _rot2d(init_theta)
    t = np.zeros(2, dtype=np.float64) if init_t is None else np.array(init_t, dtype=np.float64)
    it, done = 0, False
    while (not done) and it < max_iter:
        R, t, done = _icp_step_2d(src, dst, R, t, it, max_dist)
        it += 1
    rms, inl_count = _icp_inlier_rms(src, dst, R, t, 40.0)
    return math.atan2(R[1, 0], R[0, 0]), t, rms, inl_count


def _estimate_point_normal(pts: np.ndarray, idx: int, max_step_sq: float):
    nbrs = pts[max(0, idx - 3) : min(len(pts), idx + 4)]
    d2 = np.sum((nbrs - pts[idx]) ** 2, axis=1)
    nbrs = nbrs[d2 < max_step_sq]
    if len(nbrs) < 3:
        return None
    centered = nbrs - nbrs.mean(axis=0)
    eigvals, eigvecs = np.linalg.eigh(centered.T @ centered)
    if eigvals[1] > 6.0 * max(eigvals[0], 1e-6):
        return eigvecs[:, 0]
    return None


def _set_normal_at(n: np.ndarray, v: np.ndarray, pts: np.ndarray, i: int, max_step_sq: float):
    normal = _estimate_point_normal(pts, i, max_step_sq)
    if normal is not None:
        n[i], v[i] = normal, True


def _normals_for_scan(pts: np.ndarray, max_step_sq: float) -> tuple:
    n = np.zeros_like(pts)
    v = np.zeros(len(pts), dtype=bool)
    for i in range(len(pts)):
        _set_normal_at(n, v, pts, i, max_step_sq)
    return n, v


def _estimate_normals_per_scan(scans_world, max_step_mm: float = 180.0):
    max_step_sq = max_step_mm ** 2
    pairs = [_normals_for_scan(pts, max_step_sq) for pts in scans_world]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def _p2l_step(src, dst, dst_normals, dst_valid, theta: float, t: np.ndarray, max_dist: float):
    p = (src @ _rot2d(theta).T) + t
    diff = p[:, None, :] - dst[None, :, :]
    d2 = np.sum(diff * diff, axis=2)
    nn_idx = np.argmin(d2, axis=1)
    mask = (np.sqrt(d2[np.arange(len(src)), nn_idx]) <= max_dist) & dst_valid[nn_idx]
    if np.sum(mask) < 20:
        return True, theta, t
    pm, qm, nm = p[mask], dst[nn_idx[mask]], dst_normals[nn_idx[mask]]
    A = np.column_stack([pm[:, 0] * nm[:, 1] - pm[:, 1] * nm[:, 0], nm[:, 0], nm[:, 1]])
    sol, _, _, _ = np.linalg.lstsq(A, -np.sum((pm - qm) * nm, axis=1), rcond=None)
    dth, dtx, dty = float(sol[0]), float(sol[1]), float(sol[2])
    return (abs(dth) < 1e-6 and math.hypot(dtx, dty) < 1e-3), theta + dth, t + np.array([dtx, dty])


def _icp_point_to_line_2d(src, dst, dst_normals, dst_valid, init_theta, init_t, max_dist: float = 50.0, max_iter: int = 40):
    theta, t = float(init_theta), np.array(init_t, dtype=np.float64)
    it, done = 0, False
    while (not done) and it < max_iter:
        done, theta, t = _p2l_step(src, dst, dst_normals, dst_valid, theta, t, max_dist)
        it += 1
    rms, inl_count = _icp_inlier_rms(src, dst, _rot2d(theta), t, 35.0)
    return theta, t, rms, inl_count


def _side_wall_ray_proj(p, is_left: bool, min_mm: float = 140.0, max_mm: float = 600.0):
    deg, r = int(p[0]), float(p[1])
    lo_d, hi_d, sign = (65, 115, 1.0) if is_left else (245, 295, -1.0)
    if min_mm <= r <= max_mm and lo_d <= deg <= hi_d:
        return sign * r * math.sin(math.radians(float(p[0])))
    return None


def _right_wall_lds_estimate(scan_pts, wall_sensor: str = "right", min_mm: float = 140.0, max_mm: float = 600.0, laser_y_offset_mm: float = 0.0) -> dict:
    is_left = str(wall_sensor or "right").strip().lower() == "left"
    side_proj = list(filter(None, (_side_wall_ray_proj(p, is_left, min_mm, max_mm) for p in scan_pts)))
    if len(side_proj) < 3:
        return {}
    med = float(np.median(np.asarray(side_proj, dtype=np.float64)))
    d_half_w_mm = max(20.0, med + (1.0 if is_left else -1.0) * float(laser_y_offset_mm))
    return {
        "right_wall_lds_mm": round(med, 1),
        "d_half_w_est_m": round(d_half_w_mm / 1000.0, 4),
        "n_right_rays": len(side_proj),
    }


def _valid_wall_sample(x) -> bool:
    return x is not None and 20.0 <= float(x) <= 180.0


def analyze_right_wall(wall_samples_mm, scan_pts=None, wall_sensor: str = "right", min_mm: float = 140.0, max_mm: float = 600.0, laser_y_offset_mm: float = 0.0) -> dict:
    """Measure WallSensor zero-gap IR reading when robot side is flush to a wall."""
    vals = [float(x) for x in filter(_valid_wall_sample, wall_samples_mm)]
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
        res.update(_right_wall_lds_estimate(scan_pts, wall_sensor=wall_sensor, min_mm=min_mm, max_mm=max_mm, laser_y_offset_mm=laser_y_offset_mm))
    return res


def _is_front_ray(deg: int, dist: float, min_mm: float = 140.0, max_mm: float = 550.0) -> bool:
    return (deg <= 20 or deg >= 340) and min_mm <= dist <= max_mm


def _record_front_ray(p, proj: list, at0_mm, min_mm: float = 140.0, max_mm: float = 550.0):
    deg, dist = int(p[0]), float(p[1])
    if not _is_front_ray(deg, dist, min_mm, max_mm):
        return at0_mm
    proj.append(dist * math.cos(math.radians(deg)))
    return dist if deg == 0 else at0_mm


def _collect_front_rays(scan_pts, min_mm: float = 140.0, max_mm: float = 550.0):
    proj, at0_mm = [], None
    for p in scan_pts or []:
        at0_mm = _record_front_ray(p, proj, at0_mm, min_mm, max_mm)
    return proj, at0_mm


def analyze_front_wall(scan_pts, sensors=None, min_mm: float = 140.0, max_mm: float = 550.0) -> dict:
    """Measure LDS turret-to-flat-front distance when front bumper is flush to a wall."""
    proj, at0_mm = _collect_front_rays(scan_pts, min_mm, max_mm)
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


def _is_oblique_rear(deg: int, dist: float, min_mm: float = 140.0, max_mm: float = 550.0) -> bool:
    return (110 <= deg <= 164 or 196 <= deg <= 250) and min_mm <= dist <= max_mm


def _record_oblique_rear(deg: int, dist: float, oblique_proj: list, max_mm: float = 550.0):
    val = -dist * math.cos(math.radians(deg))
    if 40.0 <= val <= max_mm:
        oblique_proj.append(val)


def _record_direct_rear(deg: int, dist: float, direct_proj: list, valid_rear: set, min_mm: float = 140.0, max_mm: float = 550.0):
    valid_rear.add(deg)
    if min_mm <= dist <= max_mm:
        direct_proj.append(-dist * math.cos(math.radians(deg)))


def _record_rear_ray(deg: int, dist: float, direct_proj: list, oblique_proj: list, valid_rear: set, min_mm: float = 140.0, max_mm: float = 550.0):
    if 165 <= deg <= 195:
        _record_direct_rear(deg, dist, direct_proj, valid_rear, min_mm, max_mm)
    elif _is_oblique_rear(deg, dist, min_mm, max_mm):
        _record_oblique_rear(deg, dist, oblique_proj, max_mm)


def _collect_rear_rays(scan_pts, min_mm: float = 140.0, max_mm: float = 550.0):
    direct_proj, oblique_proj, valid_rear_angles = [], [], set()
    for p in scan_pts or []:
        _record_rear_ray(int(p[0]), float(p[1]), direct_proj, oblique_proj, valid_rear_angles, min_mm, max_mm)
    return direct_proj, oblique_proj, 31 - len(valid_rear_angles)


def _cluster_oblique_rear(oblique_proj: list):
    raw = np.asarray(oblique_proj, dtype=np.float64)
    cluster = raw[raw <= float(np.percentile(raw, 15)) + 25.0]
    return cluster if len(cluster) >= 3 else raw


def analyze_rear_wall(scan_pts, min_mm: float = 140.0, max_mm: float = 550.0) -> dict:
    """Measure LDS turret-to-rear distance when rear edge is flush to a wall (using oblique rays when blind)."""
    direct_proj, oblique_proj, blind_rear_count = _collect_rear_rays(scan_pts, min_mm, max_mm)
    if len(direct_proj) >= 3:
        arr, method = np.asarray(direct_proj, dtype=np.float64), "direct"
    elif len(oblique_proj) >= 3:
        arr, method = _cluster_oblique_rear(oblique_proj), "oblique"
    else:
        raise ValueError(f"Insufficient rear LIDAR rays (direct={len(direct_proj)}, oblique={len(oblique_proj)})")
    return {
        "turret_to_rear_mm": round(float(np.median(arr)), 1),
        "min_mm": round(float(np.min(arr)), 1),
        "max_mm": round(float(np.max(arr)), 1),
        "n_rays": int(len(arr)),
        "blind_rear_count": int(blind_rear_count),
        "method": method,
    }


def _encoder_turn_sign(steps) -> float:
    d_enc = (float(steps[1]["right_mm"]) - float(steps[0]["right_mm"])) - (float(steps[1]["left_mm"]) - float(steps[0]["left_mm"]))
    return 1.0 if d_enc >= 0.0 else -1.0


def _detect_spin_direction(steps) -> bool:
    enc_sign = _encoder_turn_sign(steps)
    s0_raw = _scan_to_xy(steps[0]["scan"], flip_y=False)
    s1_raw = _scan_to_xy(steps[1]["scan"], flip_y=False)
    th_pos, _, rms_pos, inl_pos = _icp_2d(s1_raw, s0_raw, init_theta=math.radians(30.0))
    th_neg, _, rms_neg, inl_neg = _icp_2d(s1_raw, s0_raw, init_theta=math.radians(-30.0))
    dtheta_raw = th_pos if (inl_pos > inl_neg or (inl_pos == inl_neg and rms_pos < rms_neg)) else th_neg
    return bool(dtheta_raw * enc_sign < 0.0)


def _align_spin_scans(scans, enc_sign: float = 1.0):
    thetas = [0.0]
    ts = [np.zeros(2, dtype=np.float64)]
    for k in range(1, len(scans)):
        dth, dt, _, _ = _icp_2d(scans[k], scans[k - 1], init_theta=math.radians(30.0 * enc_sign))
        R_prev = _rot2d(thetas[-1])
        thetas.append(thetas[-1] + dth)
        ts.append(ts[-1] + R_prev @ dt)
    return thetas, ts


def _icp_leave_one_out(k: int, scans: list, scans_world: list, scan_normals: list, scan_valid: list, th_k: float, t_k):
    others = list(filter(lambda j: j != k, range(len(scans))))
    cloud = np.vstack([scans_world[j] for j in others])
    normals = np.vstack([scan_normals[j] for j in others])
    valid = np.concatenate([scan_valid[j] for j in others])
    return _icp_point_to_line_2d(scans[k], cloud, normals, valid, th_k, t_k)


def _rebase_pose_pass(res: list) -> tuple:
    th0, t0 = res[0][0], res[0][1]
    R0_inv = _rot2d(-th0)
    return [r[0] - th0 for r in res], [R0_inv @ (r[1] - t0) for r in res], [(r[2], r[3]) for r in res]


def _refine_single_pose_pass(scans, thetas, ts):
    n = len(scans)
    scans_world = [(scans[j] @ _rot2d(thetas[j]).T) + ts[j] for j in range(n)]
    scan_normals, scan_valid = _estimate_normals_per_scan(scans_world)
    res = [_icp_leave_one_out(k, scans, scans_world, scan_normals, scan_valid, thetas[k], ts[k]) for k in range(n)]
    return _rebase_pose_pass(res)


def _refine_spin_poses(scans, thetas, ts):
    scan_rms = []
    for _ in range(3):
        thetas, ts, scan_rms = _refine_single_pose_pass(scans, thetas, ts)
    return np.unwrap(np.array(thetas, dtype=np.float64)), np.array(ts, dtype=np.float64), scan_rms


def _integrate_axle_odometry(left_mm, right_mm, thetas, ts):
    axle_xy = np.zeros_like(ts)
    for k in range(1, len(thetas)):
        ds = 0.5 * ((left_mm[k] - left_mm[k - 1]) + (right_mm[k] - right_mm[k - 1]))
        th_mid = 0.5 * (thetas[k - 1] + thetas[k])
        axle_xy[k] = axle_xy[k - 1] + ds * np.array([math.cos(th_mid), math.sin(th_mid)])
    return ts - axle_xy


def _wb_step_if_turn(left_mm, right_mm, thetas, k: int):
    dth = thetas[k] - thetas[k - 1]
    if abs(dth) <= 0.05:
        return None
    return ((right_mm[k] - right_mm[k - 1]) - (left_mm[k] - left_mm[k - 1])) / dth


def _wb_stats(wb_steps: list, wb_total: float) -> tuple:
    return (float(np.median(wb_steps)), float(np.std(wb_steps))) if wb_steps else (wb_total, 0.0)


def _estimate_wheelbase(left_mm, right_mm, thetas):
    raw_steps = (_wb_step_if_turn(left_mm, right_mm, thetas, k) for k in range(1, len(thetas)))
    wb_steps = [v for v in raw_steps if v is not None]
    total_dtheta = thetas[-1] - thetas[0]
    if abs(total_dtheta) < 1e-6:
        raise ValueError("Total spin rotation too small to estimate wheelbase")
    wb_total = ((right_mm[-1] - right_mm[0]) - (left_mm[-1] - left_mm[0])) / total_dtheta
    wb_median, wb_std = _wb_stats(wb_steps, wb_total)
    return wb_total, wb_median, wb_std, float(total_dtheta)


def _solve_laser_offsets(thetas, ts_corr):
    rows, rhs = [], []
    for k in range(len(thetas)):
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
    return lx4, ly4, float(np.sqrt(np.mean(res4 ** 2))), float(np.max(res4))


def _build_spin_summary(steps, lds_is_cw, total_dtheta, wb_median, wb_std, wb_total, lx4, ly4, rms4, max4, scan_rms, turret_to_front_mm, turret_to_rear_mm, d_half_w_mm) -> dict:
    d_front_x_mm, d_rear_r_mm = float(turret_to_front_mm) + lx4, float(turret_to_rear_mm) - lx4
    return {
        "ok": bool(rms4 <= 10.0 and len(steps) >= 10), "n_steps": len(steps), "lds_is_cw": lds_is_cw,
        "total_rotation_deg": round(float(math.degrees(total_dtheta)), 2),
        "wheel_base_median_mm": round(wb_median, 2), "wheel_base_std_mm": round(wb_std, 2), "wheel_base_total_mm": round(float(wb_total), 2),
        "laser_x_offset_mm": round(lx4, 2), "laser_y_offset_mm": round(ly4, 2), "circle_radius_mm": round(math.hypot(lx4, ly4), 2),
        "rms_residual_mm": round(rms4, 2), "max_residual_mm": round(max4, 2),
        "scan_rms_max_mm": round(max((r[0] for r in scan_rms), default=0.0), 2),
        "wheel_base_m": round(wb_total / 1000.0, 4), "laser_x_offset": round(lx4 / 1000.0, 4), "laser_y_offset": round(ly4 / 1000.0, 4),
        "d_front_x": round(d_front_x_mm / 1000.0, 4), "d_rear_r": round(d_rear_r_mm / 1000.0, 4),
        "d_corner_swing_r": round(math.hypot(d_front_x_mm, float(d_half_w_mm)) / 1000.0, 4),
    }


def _validate_spin_steps(steps) -> None:
    count = len(steps) if steps else 0
    if count < 10:
        raise ValueError(f"Insufficient spin steps: {count} (need >= 10)")


def solve_spin_kinematics(
    steps,
    turret_to_front_mm: float = 245.4,
    turret_to_rear_mm: float = 90.7,
    d_half_w_mm: float = 168.0,
    lds_is_cw: bool = False,
) -> dict:
    """Solve wheelbase and turret-to-axle offsets from a multi-step in-place spin scan set."""
    _validate_spin_steps(steps)
    if _detect_spin_direction(steps):
        raise ValueError("CW-indexed LiDAR angles detected; normalize scan angles to CCW before calibrating")
    enc_sign = _encoder_turn_sign(steps)
    scans = [_scan_to_xy(s["scan"], flip_y=False) for s in steps]
    left_mm = np.array([s["left_mm"] for s in steps], dtype=np.float64)
    right_mm = np.array([s["right_mm"] for s in steps], dtype=np.float64)
    init_thetas, init_ts = _align_spin_scans(scans, enc_sign=enc_sign)
    thetas, ts, scan_rms = _refine_spin_poses(scans, init_thetas, init_ts)
    ts_corr = _integrate_axle_odometry(left_mm, right_mm, thetas, ts)
    wb_total, wb_median, wb_std, total_dtheta = _estimate_wheelbase(left_mm, right_mm, thetas)
    lx4, ly4, rms4, max4 = _solve_laser_offsets(thetas, ts_corr)
    return _build_spin_summary(steps, bool(lds_is_cw), total_dtheta, wb_median, wb_std, wb_total, lx4, ly4, rms4, max4, scan_rms, turret_to_front_mm, turret_to_rear_mm, d_half_w_mm)
