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


def _icp_2d(src: np.ndarray, dst: np.ndarray, init_theta: float = 0.0, init_t=None, max_dist: float = 150.0, max_iter: int = 60):
    R = _rot2d(init_theta)
    t = np.zeros(2, dtype=np.float64) if init_t is None else np.array(init_t, dtype=np.float64)
    for it in range(max_iter):
        transformed = (src @ R.T) + t
        d2 = np.sum((transformed[:, None, :] - dst[None, :, :]) ** 2, axis=2)
        nn_idx = np.argmin(d2, axis=1)
        mask = _icp_inlier_mask(np.sqrt(d2[np.arange(len(src)), nn_idx]), it, max_dist, len(src))
        dR, dt = _best_fit_transform_2d(transformed[mask], dst[nn_idx[mask]])
        R, t = dR @ R, dR @ t + dt
        if _icp_converged(it, dR, dt):
            break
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


def _estimate_normals_per_scan(scans_world, max_step_mm: float = 180.0):
    all_n = []
    all_v = []
    max_step_sq = max_step_mm ** 2
    for pts in scans_world:
        n = np.zeros_like(pts)
        v = np.zeros(len(pts), dtype=bool)
        for i in range(len(pts)):
            normal = _estimate_point_normal(pts, i, max_step_sq)
            if normal is not None:
                n[i] = normal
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
    rms, inl_count = _icp_inlier_rms(src, dst, _rot2d(theta), t, 35.0)
    return theta, t, rms, inl_count


def _right_wall_lds_estimate(scan_pts) -> dict:
    right_proj = [
        -float(p[1]) * math.sin(math.radians(float(p[0])))
        for p in scan_pts
        if 245 <= int(p[0]) <= 295 and 140 <= float(p[1]) <= 600
    ]
    if len(right_proj) < 3:
        return {}
    med = float(np.median(np.asarray(right_proj, dtype=np.float64)))
    return {
        "right_wall_lds_mm": round(med, 1),
        "d_half_w_est_m": round(med / 1000.0, 4),
        "n_right_rays": len(right_proj),
    }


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
        res.update(_right_wall_lds_estimate(scan_pts))
    return res


def _collect_front_rays(scan_pts):
    proj = []
    at0_mm = None
    for p in scan_pts or []:
        deg, dist = int(p[0]), float(p[1])
        if (deg <= 20 or deg >= 340) and 140 <= dist <= 500:
            proj.append(dist * math.cos(math.radians(deg)))
            if deg == 0:
                at0_mm = dist
    return proj, at0_mm


def analyze_front_wall(scan_pts, sensors=None) -> dict:
    """Measure LDS turret-to-flat-front distance when front bumper is flush to a wall."""
    proj, at0_mm = _collect_front_rays(scan_pts)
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


def _record_rear_ray(deg: int, dist: float, direct_proj: list, oblique_proj: list, valid_rear: set):
    if 165 <= deg <= 195:
        valid_rear.add(deg)
        if 140 <= dist <= 450:
            direct_proj.append(-dist * math.cos(math.radians(deg)))
    elif (110 <= deg <= 164 or 196 <= deg <= 250) and 140 <= dist <= 550:
        val = -dist * math.cos(math.radians(deg))
        if 40.0 <= val <= 240.0:
            oblique_proj.append(val)


def _collect_rear_rays(scan_pts):
    direct_proj, oblique_proj, valid_rear_angles = [], [], set()
    for p in scan_pts or []:
        _record_rear_ray(int(p[0]), float(p[1]), direct_proj, oblique_proj, valid_rear_angles)
    return direct_proj, oblique_proj, 31 - len(valid_rear_angles)


def analyze_rear_wall(scan_pts) -> dict:
    """Measure LDS turret-to-rear distance when rear edge is flush to a wall (using oblique rays when blind)."""
    direct_proj, oblique_proj, blind_rear_count = _collect_rear_rays(scan_pts)
    if len(direct_proj) >= 3:
        arr = np.asarray(direct_proj, dtype=np.float64)
        method = "direct"
    elif len(oblique_proj) >= 3:
        raw = np.asarray(oblique_proj, dtype=np.float64)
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


def _detect_spin_direction(steps) -> bool:
    s0_raw = _scan_to_xy(steps[0]["scan"], flip_y=False)
    s1_raw = _scan_to_xy(steps[1]["scan"], flip_y=False)
    th_pos, _, rms_pos, inl_pos = _icp_2d(s1_raw, s0_raw, init_theta=math.radians(30.0))
    th_neg, _, rms_neg, inl_neg = _icp_2d(s1_raw, s0_raw, init_theta=math.radians(-30.0))
    dtheta_raw = th_pos if (inl_pos > inl_neg or (inl_pos == inl_neg and rms_pos < rms_neg)) else th_neg
    return bool(dtheta_raw < 0.0)


def _align_spin_scans(scans):
    thetas = [0.0]
    ts = [np.zeros(2, dtype=np.float64)]
    for k in range(1, len(scans)):
        dth, dt, _, _ = _icp_2d(scans[k], scans[k - 1], init_theta=math.radians(30.0))
        R_prev = _rot2d(thetas[-1])
        thetas.append(thetas[-1] + dth)
        ts.append(ts[-1] + R_prev @ dt)
    return thetas, ts


def _icp_leave_one_out(k: int, scans: list, scans_world: list, scan_normals: list, scan_valid: list, th_k: float, t_k):
    others = [j for j in range(len(scans)) if j != k]
    cloud = np.vstack([scans_world[j] for j in others])
    normals = np.vstack([scan_normals[j] for j in others])
    valid = np.concatenate([scan_valid[j] for j in others])
    return _icp_point_to_line_2d(scans[k], cloud, normals, valid, th_k, t_k)


def _refine_single_pose_pass(scans, thetas, ts):
    scans_world = [(scans[j] @ _rot2d(thetas[j]).T) + ts[j] for j in range(len(scans))]
    scan_normals, scan_valid = _estimate_normals_per_scan(scans_world)
    res = [_icp_leave_one_out(k, scans, scans_world, scan_normals, scan_valid, thetas[k], ts[k]) for k in range(len(scans))]
    th0, t0 = res[0][0], res[0][1]
    R0_inv = _rot2d(-th0)
    return [r[0] - th0 for r in res], [R0_inv @ (r[1] - t0) for r in res], [(r[2], r[3]) for r in res]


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


def _estimate_wheelbase(left_mm, right_mm, thetas):
    wb_steps = []
    for k in range(1, len(thetas)):
        dth = thetas[k] - thetas[k - 1]
        if abs(dth) > 0.05:
            wb_steps.append(((right_mm[k] - right_mm[k - 1]) - (left_mm[k] - left_mm[k - 1])) / dth)
    total_dR_minus_dL = (right_mm[-1] - right_mm[0]) - (left_mm[-1] - left_mm[0])
    total_dtheta = thetas[-1] - thetas[0]
    wb_total = total_dR_minus_dL / total_dtheta
    wb_median = float(np.median(wb_steps)) if wb_steps else wb_total
    wb_std = float(np.std(wb_steps)) if wb_steps else 0.0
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


def solve_spin_kinematics(
    steps,
    turret_to_front_mm: float = 245.4,
    turret_to_rear_mm: float = 90.7,
    d_half_w_mm: float = 168.0,
) -> dict:
    """Solve wheelbase and turret-to-axle offsets from a multi-step in-place spin scan set."""
    if not steps or len(steps) < 10:
        raise ValueError(f"Insufficient spin steps: {len(steps) if steps else 0} (need >= 10)")
    lds_is_cw = _detect_spin_direction(steps)
    scans = [_scan_to_xy(s["scan"], flip_y=lds_is_cw) for s in steps]
    left_mm = np.array([s["left_mm"] for s in steps], dtype=np.float64)
    right_mm = np.array([s["right_mm"] for s in steps], dtype=np.float64)
    init_thetas, init_ts = _align_spin_scans(scans)
    thetas, ts, scan_rms = _refine_spin_poses(scans, init_thetas, init_ts)
    ts_corr = _integrate_axle_odometry(left_mm, right_mm, thetas, ts)
    wb_total, wb_median, wb_std, total_dtheta = _estimate_wheelbase(left_mm, right_mm, thetas)
    lx4, ly4, rms4, max4 = _solve_laser_offsets(thetas, ts_corr)
    return _build_spin_summary(steps, lds_is_cw, total_dtheta, wb_median, wb_std, wb_total, lx4, ly4, rms4, max4, scan_rms, turret_to_front_mm, turret_to_rear_mm, d_half_w_mm)
