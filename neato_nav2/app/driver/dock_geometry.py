# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Map-independent LIDAR back-wall fitting and dock bump-out detection."""

import math


def _collect_rear_pts(ranges: list, min_deg: int = 125, max_deg: int = 235) -> list:
    pts = []
    n = len(ranges)
    if n < 360:
        return pts
    for d in range(min_deg, max_deg + 1):
        r = float(ranges[d % 360])
        if math.isfinite(r) and 0.16 <= r <= 1.80:
            rad = math.radians(d)
            pts.append((d, r * math.cos(rad), r * math.sin(rad)))
    return pts


def _ols_x_of_y(pts: list):
    n = len(pts)
    if n < 2:
        return None
    sy = sum(p[2] for p in pts)
    sx = sum(p[1] for p in pts)
    syy = sum(p[2] * p[2] for p in pts)
    sxy = sum(p[2] * p[1] for p in pts)
    den = n * syy - sy * sy
    if abs(den) < 1e-6:
        return None
    m = (n * sxy - sy * sx) / den
    return m, (sx - m * sy) / n


def _subsample_pts(pts: list, max_n: int = 45) -> list:
    if len(pts) <= max_n:
        return pts
    step = len(pts) / float(max_n)
    return [pts[int(i * step)] for i in range(max_n)]


def _score_wall_line(pts: list, m: float, c: float):
    nx = 1.0 / math.hypot(1.0, m)
    inliers, behind = [], 0
    for p in pts:
        sd = (p[1] - (m * p[2] + c)) * nx
        if abs(sd) <= 0.018:
            inliers.append(p)
        elif -0.16 <= sd < -0.025:
            behind += 1
    if len(inliers) < 8:
        return None
    ys = [p[2] for p in inliers]
    if (max(ys) - min(ys)) < 0.16:
        return None
    return len(inliers) - 2.5 * behind, inliers


def _best_ransac_pair(pts: list, sub: list, i: int, best):
    _, x1, y1 = sub[i]
    for _, x2, y2 in sub[i + 1 :]:
        if abs(y2 - y1) < 0.14:
            continue
        m = (x2 - x1) / (y2 - y1)
        if abs(m) > 0.85:
            continue
        res = _score_wall_line(pts, m, x1 - m * y1)
        if res is not None and res[0] > best[0]:
            best = res
    return best


def _ransac_back_wall(pts: list):
    sub = _subsample_pts(pts, 45)
    best = (-1e9, None)
    for i in range(len(sub)):
        best = _best_ransac_pair(pts, sub, i, best)
    return best[1]


def _line_rms(pts: list, m: float, c: float, inv_denom: float, idx_y: int = 2, idx_x: int = 1) -> float:
    return math.sqrt(sum(((p[idx_x] - (m * p[idx_y] + c)) * inv_denom) ** 2 for p in pts) / len(pts))


def _fit_valid_slope(pts: list):
    fit = _ols_x_of_y(pts) if len(pts) >= 8 else None
    return fit if (fit is not None and abs(fit[0]) <= 0.85) else None


def _refine_wall_fit(pts: list, fit1):
    if fit1 is None or abs(fit1[0]) > 0.85:
        return None
    nx1 = 1.0 / math.hypot(1.0, fit1[0])
    refined = [p for p in pts if abs((p[1] - (fit1[0] * p[2] + fit1[1])) * nx1) <= 0.015]
    fit2 = _fit_valid_slope(refined)
    if fit2 is None:
        return None
    m, c = fit2
    nx = 1.0 / math.hypot(1.0, m)
    rms = _line_rms(refined, m, c, nx, 2, 1)
    if rms > 0.018:
        return None
    return {"m": m, "c": c, "nx": nx, "ny": -m * nx, "tx": m * nx, "ty": nx, "d_back_wall": -c * nx, "back_wall_yaw": math.atan(m), "n_inliers": len(refined), "rms": rms}


def _rear_window(rear_angle_deg: float) -> tuple:
    ctr = int(round(float(rear_angle_deg)))
    return ctr - 65, ctr + 65


def fit_back_wall(ranges: list, min_deg: int = 115, max_deg: int = 245):
    """Fit flat rear wall x = m*y + c via deterministic pair RANSAC and 2-pass OLS."""
    pts = _collect_rear_pts(ranges, min_deg, max_deg)
    best_inliers = _ransac_back_wall(pts) if len(pts) >= 8 else None
    return _refine_wall_fit(pts, _ols_x_of_y(best_inliers)) if best_inliers else None


def _cluster_protrusions(cands: list) -> list:
    if not cands:
        return []
    clusters, cur = [], [cands[0]]
    for item in cands[1:]:
        prev = cur[-1]
        if (item[0] - prev[0]) <= 3 and abs(item[1] - prev[1]) <= 0.045 and abs(item[2] - prev[2]) <= 0.022:
            cur.append(item)
        else:
            clusters.append(cur)
            cur = [item]
    clusters.append(cur)
    return clusters


def _score_bumpout_cluster(cluster: list):
    if len(cluster) < 4:
        return None
    us = sorted(c[1] for c in cluster)
    ps = sorted(c[2] for c in cluster)
    w_u = us[-1] - us[0]
    if not (0.17 <= w_u <= 0.36):
        return None
    p10 = ps[int(0.1 * (len(ps) - 1))]
    p90 = ps[int(0.9 * (len(ps) - 1))]
    if (p90 - p10) > 0.045:
        return None
    u_mid = 0.5 * (us[0] + us[-1])
    med_p = ps[len(ps) // 2]
    score = abs(w_u - 0.25) * 4.0 + abs(med_p - 0.065) * 6.0 + abs(u_mid) * 2.5 - 0.02 * min(len(cluster), 20)
    return score, u_mid, w_u, med_p, len(cluster)


def _collect_bumpout_cands(ranges: list, wall_fit: dict, min_deg: int, max_deg: int, max_u_m: float) -> list:
    m, c, nx, tx, ty = wall_fit["m"], wall_fit["c"], wall_fit["nx"], wall_fit["tx"], wall_fit["ty"]
    cands = []
    for d, px, py in _collect_rear_pts(ranges, min_deg, max_deg):
        prot, u = (px - (m * py + c)) * nx, px * tx + py * ty
        if 0.030 <= prot <= 0.145 and abs(u) <= max_u_m:
            cands.append((d, u, prot))
    return cands


def find_dock_bumpout(ranges: list, wall_fit: dict, min_deg: int = 115, max_deg: int = 245, max_u_m: float = 0.35) -> dict:
    """Detect the flat dock tower protruding from the fitted rear wall and return its center offset."""
    if wall_fit is None:
        return {"found": False}
    best = None
    for cl in _cluster_protrusions(_collect_bumpout_cands(ranges, wall_fit, min_deg, max_deg, max_u_m)):
        cand = _score_bumpout_cluster(cl)
        if cand is not None and (best is None or cand[0] < best[0]):
            best = cand
    if best is None:
        return {"found": False}
    _, u_mid, w_u, med_p, n_pts = best
    return {
        "found": True, "u_dock": u_mid, "y_err": -u_mid, "width_m": w_u,
        "protrusion_m": med_p, "d_dock_face": wall_fit["d_back_wall"] - med_p, "n_pts": n_pts,
    }


def _ols_y_of_x(pts: list):
    n = len(pts)
    sx, sy = sum(p[0] for p in pts), sum(p[1] for p in pts)
    sxx, sxy = sum(p[0] * p[0] for p in pts), sum(p[0] * p[1] for p in pts)
    den = n * sxx - sx * sx
    if abs(den) < 1e-6:
        return None
    m = (n * sxy - sx * sy) / den
    return m, (sy - m * sx) / n


def _collect_right_wall_pts(ranges: list, dist_to_contacts: float) -> list:
    pts = []
    for d in range(225, 330):
        r = float(ranges[d])
        if not (0.16 <= r <= 1.05):
            continue
        px, py = r * math.cos(math.radians(d)), r * math.sin(math.radians(d))
        if -0.95 <= py <= -0.14 and 0.02 <= (px + dist_to_contacts) <= 1.05:
            pts.append((px, py))
    return pts


def _refit_side_wall(pts: list):
    fit1 = _ols_y_of_x(pts) if len(pts) >= 12 else None
    if fit1 is None:
        return None, []
    inliers = [p for p in pts if abs(p[1] - (fit1[0] * p[0] + fit1[1])) <= 0.015]
    return (_ols_y_of_x(inliers) if len(inliers) >= 10 else None), inliers


def _fit_side_wall(ranges: list, dist_to_contacts: float, default_yaw: float):
    pts = _collect_right_wall_pts(ranges, dist_to_contacts)
    fit2, inliers = _refit_side_wall(pts)
    if fit2 is not None and abs(fit2[0]) < 0.6 and _line_rms(inliers, fit2[0], fit2[1], 1.0, 0, 1) <= 0.015:
        return True, abs(fit2[1]) / math.hypot(1.0, fit2[0]), -math.atan(fit2[0]), len(inliers)
    return False, None, default_yaw, len(pts)


def _fallback_right_wall_d(ranges: list, dock_wall_target: float):
    vals = sorted(-float(ranges[d]) * math.sin(math.radians(d)) for d in range(268, 286) if 0.16 <= float(ranges[d]) <= 1.10)
    if len(vals) >= 5:
        return vals[len(vals) // 2], True
    return (None, True) if dock_wall_target <= 0.0 else (None, False)


def _measure_rear_fallback(ranges: list, rear_angle_deg: float):
    proj = {d: float(ranges[d]) * math.cos(math.radians(d - rear_angle_deg)) for d in range(158, 219) if 0.16 <= float(ranges[d]) <= 1.80}
    back_vals = sorted(proj[d] for d in range(160, 215) if d in proj)
    if len(back_vals) < 5:
        return None
    d_back = back_vals[len(back_vals) // 2]
    return d_back, len(back_vals)


def _resolve_rear_dist(ranges: list, wall_fit, dock_rear_angle_deg: float):
    if wall_fit is not None:
        return True, float(wall_fit["d_back_wall"]), int(wall_fit["n_inliers"])
    fb = _measure_rear_fallback(ranges, dock_rear_angle_deg)
    return None if fb is None else (False, fb[0], fb[1])


def _fallback_side_if_needed(ranges: list, dock_wall_target: float, back_fit_ok: bool, bump_found: bool, side_ok: bool, d_wall):
    if side_ok or (back_fit_ok and bump_found):
        return d_wall, True
    d_wall_fb, wall_ok = _fallback_right_wall_d(ranges, dock_wall_target)
    return d_wall_fb, (back_fit_ok or wall_ok)


def _resolve_rear_and_side(ranges: list, wall_fit, bump: dict, dock_wall_target: float, dock_rear_angle_deg: float, default_yaw: float):
    rd = _resolve_rear_dist(ranges, wall_fit, dock_rear_angle_deg)
    if rd is None:
        return None
    back_fit_ok, d_back, back_n = rd
    bump_found = bool(bump["found"])
    d_dock = float(bump["d_dock_face"]) if bump_found else d_back
    dist_to_contacts = max(0.05, (d_dock - 0.068) if bump_found else (d_back - 0.155))
    side_ok, d_wall, side_yaw, right_n = _fit_side_wall(ranges, dist_to_contacts, default_yaw)
    d_wall, ok = _fallback_side_if_needed(ranges, dock_wall_target, back_fit_ok, bump_found, side_ok, d_wall)
    return (back_fit_ok, d_back, back_n, d_dock, dist_to_contacts, side_ok, d_wall, side_yaw, right_n) if ok else None


def _build_dock_measurement(wall_fit, bump: dict, rear_side: tuple, dock_wall_yaw_ref: float) -> dict:
    back_fit_ok, d_back, back_n, d_dock, dist_to_contacts, side_ok, d_wall, side_yaw, right_n = rear_side
    found = bool(bump["found"])
    y_err = float(bump["y_err"]) if found else None
    return {
        "fit_ok": bool(back_fit_ok or side_ok), "back_fit_ok": back_fit_ok, "dock_bumpout": found,
        "bump_y_err": y_err, "bump_width_m": float(bump["width_m"]) if found else None,
        "bump_protrusion_m": float(bump["protrusion_m"]) if found else None,
        "wall_yaw": float(wall_fit["back_wall_yaw"]) if back_fit_ok else float(side_yaw),
        "wall_yaw_ref": 0.0 if back_fit_ok else float(dock_wall_yaw_ref),
        "d_wall": d_wall, "d_back": d_back, "d_dock": d_dock, "d_rear": d_back,
        "dist_to_contacts": dist_to_contacts, "dock_notch": found, "notch_deg": None, "notch_y_err": y_err,
        "back_n": back_n, "right_n": right_n,
    }


def ols_y_of_x(pts: list):
    """Ordinary least-squares fit y = m*x + b for (x, y) tuples."""
    return _ols_y_of_x(pts)


def estimate_rear_dock_angle(ranges: list) -> float:
    rear_pts = []
    for d in range(160, 201):
        r = ranges[d]
        if 0.16 <= r <= 1.20:
            a = math.radians(d)
            rear_pts.append((r * math.sin(a), r * math.cos(a)))
    if len(rear_pts) < 8:
        return 180.0
    fit_b = ols_y_of_x(rear_pts)
    if fit_b is None or abs(fit_b[0]) >= 0.45:
        return 180.0
    rear_ang = 180.0 - math.degrees(math.atan(fit_b[0]))
    return round(rear_ang, 1) if 165.0 <= rear_ang <= 195.0 else 180.0


def collect_dock_side_pts(ranges: list) -> list:
    pts = []
    for d in range(230, 320):
        r = ranges[d]
        if not (0.16 <= r <= 0.85):
            continue
        px, py = r * math.cos(math.radians(d)), r * math.sin(math.radians(d))
        if -0.65 <= py <= -0.15 and -0.45 <= px <= 0.45:
            pts.append((px, py))
    return pts


def _side_wall_fit_ok(m: float, b: float, inliers: list) -> tuple:
    rms = math.sqrt(sum((p[1] - (m * p[0] + b)) ** 2 for p in inliers) / len(inliers))
    d_wall = abs(b) / math.hypot(1.0, m)
    return (round(d_wall, 3), round(-math.atan(m), 3)) if (rms <= 0.015 and abs(m) < 0.45 and 0.18 <= d_wall <= 0.65) else None


def estimate_side_dock_wall(ranges: list):
    pts = collect_dock_side_pts(ranges)
    fit1 = ols_y_of_x(pts) if len(pts) >= 12 else None
    inliers = [p for p in pts if abs(p[1] - (fit1[0] * p[0] + fit1[1])) <= 0.015] if fit1 is not None else []
    fit2 = ols_y_of_x(inliers) if len(inliers) >= 10 else None
    return None if fit2 is None else _side_wall_fit_ok(fit2[0], fit2[1], inliers)


def measure_dock_from_scan(
    ranges: list,
    dock_wall_target: float = 0.0,
    dock_wall_yaw_ref: float = 0.0,
    dock_rear_angle_deg: float = 180.0,
    default_yaw: float = 0.0,
):
    """Measure dock bump-out relative to rear wall, falling back to side wall only if needed."""
    min_d, max_d = _rear_window(dock_rear_angle_deg)
    wall_fit = fit_back_wall(ranges, min_deg=min_d, max_deg=max_d)
    bump = find_dock_bumpout(ranges, wall_fit, min_deg=min_d, max_deg=max_d) if wall_fit is not None else {"found": False}
    rear_side = _resolve_rear_and_side(ranges, wall_fit, bump, dock_wall_target, dock_rear_angle_deg, default_yaw)
    if rear_side is None:
        return None
    return _build_dock_measurement(wall_fit, bump, rear_side, dock_wall_yaw_ref)
