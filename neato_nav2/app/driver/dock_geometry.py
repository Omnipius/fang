# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Map-independent LIDAR back-wall fitting and dock bump-out detection."""

import math

from driver.dock_geometry_helpers import (
    better_min_cand, better_score, build_wall_fit_dict, bumpout_cand_for_pt,
    cluster_item_matches, dock_side_pt_for_deg, fallback_right_d_res,
    fit_y_of_x_valid, left_wall_pt_for_deg, opt_float, pair_ransac_eval, rear_dock_pt_for_deg,
    right_wall_pt_for_deg, step_prot_cluster, valid_rear_ray, wall_line_cls,
)


def _collect_rear_pts(ranges: list, min_deg: int = 125, max_deg: int = 235, lds_min_m: float = 0.16) -> list:
    if len(ranges) < 360:
        return []
    return list(filter(None, (valid_rear_ray(ranges, d, lds_min_m=lds_min_m) for d in range(min_deg, max_deg + 1))))


def _ols_linear_fit(xs: list, ys: list):
    n = len(xs)
    if n < 2:
        return None
    sy, sx = sum(ys), sum(xs)
    syy, sxy = sum(y * y for y in ys), sum(x * y for x, y in zip(xs, ys))
    den = n * syy - sy * sy
    if abs(den) < 1e-6:
        return None
    m = (n * sxy - sy * sx) / den
    return m, (sx - m * sy) / n


def _ols_x_of_y(pts: list):
    return _ols_linear_fit([p[1] for p in pts], [p[2] for p in pts])


def _subsample_pts(pts: list, max_n: int = 45) -> list:
    if len(pts) <= max_n:
        return pts
    step = len(pts) / float(max_n)
    return [pts[int(i * step)] for i in range(max_n)]


def _tally_one_wall_pt(inliers: list, behind: int, p, m: float, c: float, nx: float) -> int:
    cls = wall_line_cls((p[1] - (m * p[2] + c)) * nx)
    if cls == 1:
        inliers.append(p)
    return behind + int(cls == -1)


def _tally_wall_line(pts: list, m: float, c: float, nx: float) -> tuple:
    inliers, behind = [], 0
    for p in pts:
        behind = _tally_one_wall_pt(inliers, behind, p, m, c, nx)
    return inliers, behind


def _score_wall_line(pts: list, m: float, c: float):
    inliers, behind = _tally_wall_line(pts, m, c, 1.0 / math.hypot(1.0, m))
    if len(inliers) < 8:
        return None
    ys = [p[2] for p in inliers]
    return None if (max(ys) - min(ys)) < 0.16 else (len(inliers) - 2.5 * behind, inliers)


def _best_ransac_pair(pts: list, sub: list, i: int, best):
    for j in range(i + 1, len(sub)):
        best = better_score(best, pair_ransac_eval(pts, sub[i], sub[j], _score_wall_line))
    return best


def _ransac_back_wall(pts: list):
    sub, best = _subsample_pts(pts, 45), (-1e9, None)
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
    refined = list(filter(lambda p: abs((p[1] - (fit1[0] * p[2] + fit1[1])) * nx1) <= 0.015, pts))
    fit2 = _fit_valid_slope(refined)
    if fit2 is None:
        return None
    m, c = fit2
    rms = _line_rms(refined, m, c, 1.0 / math.hypot(1.0, m), 2, 1)
    return build_wall_fit_dict(m, c, len(refined), rms) if rms <= 0.018 else None


def _safe_rear_deg(rear_angle_deg) -> float:
    if isinstance(rear_angle_deg, bool):
        return 180.0
    try:
        fv = float(rear_angle_deg)
    except (TypeError, ValueError, OverflowError):
        return 180.0
    return fv if math.isfinite(fv) else 180.0


def _rear_window(rear_angle_deg: float) -> tuple:
    ctr = int(round(_safe_rear_deg(rear_angle_deg)))
    return ctr - 65, ctr + 65


def fit_back_wall(ranges: list, min_deg: int = 115, max_deg: int = 245, lds_min_m: float = 0.16):
    """Fit flat rear wall x = m*y + c via deterministic pair RANSAC and 2-pass OLS."""
    pts = _collect_rear_pts(ranges, min_deg, max_deg, lds_min_m=lds_min_m)
    best_inliers = _ransac_back_wall(pts) if len(pts) >= 8 else None
    return _refine_wall_fit(pts, _ols_x_of_y(best_inliers)) if best_inliers else None


def _cluster_protrusions(cands: list) -> list:
    if not cands:
        return []
    clusters, cur = [], [cands[0]]
    for item in cands[1:]:
        cur = step_prot_cluster(clusters, cur, item, cluster_item_matches)
    clusters.append(cur)
    return clusters


def _bumpout_dims_bad(us: list, ps: list) -> bool:
    w_u = us[-1] - us[0]
    spread = ps[int(0.9 * (len(ps) - 1))] - ps[int(0.1 * (len(ps) - 1))]
    return not (0.17 <= w_u <= 0.36) or spread > 0.045


def _score_bumpout_cluster(cluster: list):
    if len(cluster) < 4:
        return None
    us, ps = sorted(c[1] for c in cluster), sorted(c[2] for c in cluster)
    if _bumpout_dims_bad(us, ps):
        return None
    w_u, u_mid, med_p = us[-1] - us[0], 0.5 * (us[0] + us[-1]), ps[len(ps) // 2]
    score = abs(w_u - 0.25) * 4.0 + abs(med_p - 0.065) * 6.0 + abs(u_mid) * 2.5 - 0.02 * min(len(cluster), 20)
    return score, u_mid, w_u, med_p, len(cluster)


def _collect_bumpout_cands(ranges: list, wall_fit: dict, min_deg: int, max_deg: int, max_u_m: float, lds_min_m: float = 0.16) -> list:
    m, c, nx, tx, ty = wall_fit["m"], wall_fit["c"], wall_fit["nx"], wall_fit["tx"], wall_fit["ty"]
    raw = (bumpout_cand_for_pt(d, px, py, m, c, nx, tx, ty, max_u_m) for d, px, py in _collect_rear_pts(ranges, min_deg, max_deg, lds_min_m=lds_min_m))
    return list(filter(None, raw))


def find_dock_bumpout(ranges: list, wall_fit: dict, min_deg: int = 115, max_deg: int = 245, max_u_m: float = 0.35, lds_min_m: float = 0.16) -> dict:
    """Detect the flat dock tower protruding from the fitted rear wall and return its center offset."""
    if wall_fit is None:
        return {"found": False}
    best = None
    for cl in _cluster_protrusions(_collect_bumpout_cands(ranges, wall_fit, min_deg, max_deg, max_u_m, lds_min_m=lds_min_m)):
        best = better_min_cand(best, _score_bumpout_cluster(cl))
    if best is None:
        return {"found": False}
    _, u_mid, w_u, med_p, n_pts = best
    return {"found": True, "u_dock": u_mid, "y_err": -u_mid, "width_m": w_u, "protrusion_m": med_p, "d_dock_face": wall_fit["d_back_wall"] - med_p, "n_pts": n_pts}


def _ols_y_of_x(pts: list):
    return _ols_linear_fit([p[1] for p in pts], [p[0] for p in pts])


def _collect_right_wall_pts(ranges: list, dist_to_contacts: float, lds_min_m: float = 0.16) -> list:
    return list(filter(None, (right_wall_pt_for_deg(ranges, d, dist_to_contacts, lds_min_m=lds_min_m) for d in range(225, 330))))


def _collect_left_wall_pts(ranges: list, dist_to_contacts: float, lds_min_m: float = 0.16) -> list:
    return list(filter(None, (left_wall_pt_for_deg(ranges, d, dist_to_contacts, lds_min_m=lds_min_m) for d in range(30, 135))))


def _refit_side_wall(pts: list):
    fit1 = _ols_y_of_x(pts) if len(pts) >= 12 else None
    if fit1 is None:
        return None, []
    inliers = list(filter(lambda p: abs(p[1] - (fit1[0] * p[0] + fit1[1])) <= 0.015, pts))
    return (_ols_y_of_x(inliers) if len(inliers) >= 10 else None), inliers


def _fit_side_wall_pts(pts: list, default_yaw: float, side_name: str):
    fit2, inliers = _refit_side_wall(pts)
    if fit_y_of_x_valid(fit2, inliers, _line_rms):
        return True, abs(fit2[1]) / math.hypot(1.0, fit2[0]), -math.atan(fit2[0]), len(inliers), side_name
    return False, None, default_yaw, len(pts), "none"


def _pick_closer_side(res_r: tuple, res_l: tuple) -> tuple:
    if not res_r[0]:
        return res_l if res_l[0] else res_r
    if not res_l[0]:
        return res_r
    return res_r if res_r[1] <= res_l[1] else res_l


def _preferred_side_result(ps: str, res_r: tuple, res_l: tuple):
    if ps == "right" and res_r[0]:
        return res_r
    return res_l if (ps == "left" and res_l[0]) else None


def _fit_side_wall(ranges: list, dist_to_contacts: float, default_yaw: float, preferred_side: str = "", lds_min_m: float = 0.16):
    res_r = _fit_side_wall_pts(_collect_right_wall_pts(ranges, dist_to_contacts, lds_min_m=lds_min_m), default_yaw, "right")
    res_l = _fit_side_wall_pts(_collect_left_wall_pts(ranges, dist_to_contacts, lds_min_m=lds_min_m), default_yaw, "left")
    pref = _preferred_side_result(str(preferred_side or "").strip().lower(), res_r, res_l)
    return pref if pref is not None else _pick_closer_side(res_r, res_l)


def _fallback_right_wall_d(ranges: list, dock_wall_target: float, lds_min_m: float = 0.16):
    if not _is_full_scan(ranges):
        return None, dock_wall_target <= 0.0
    from chassis_geom import safe_scan_range
    ds = [(-r * math.sin(math.radians(d))) for d in range(268, 286) if (r := safe_scan_range(ranges[d % 360])) is not None and lds_min_m <= r <= 1.15]
    return fallback_right_d_res(sorted(ds), dock_wall_target)


def _fallback_left_wall_d(ranges: list, dock_wall_target: float, lds_min_m: float = 0.16):
    if not _is_full_scan(ranges):
        return None, dock_wall_target <= 0.0
    from chassis_geom import safe_scan_range
    ds = [(r * math.sin(math.radians(d))) for d in range(74, 92) if (r := safe_scan_range(ranges[d % 360])) is not None and lds_min_m <= r <= 1.15]
    return fallback_right_d_res(sorted(ds), dock_wall_target)


def _rear_proj_vals(ranges: list, rear_angle_deg: float, center: int, lds_min_m: float) -> list:
    from chassis_geom import safe_scan_range
    return sorted(r * math.cos(math.radians(d - rear_angle_deg)) for d in range(center - 28, center + 28) if (r := safe_scan_range(ranges[d % 360])) is not None and lds_min_m <= r <= 1.80)


def _measure_rear_fallback(ranges: list, rear_angle_deg: float, lds_min_m: float = 0.16):
    if not _is_full_scan(ranges):
        return None
    r_deg = _safe_rear_deg(rear_angle_deg)
    back_vals = _rear_proj_vals(ranges, r_deg, int(round(r_deg)), lds_min_m)
    return (back_vals[len(back_vals) // 2], len(back_vals)) if len(back_vals) >= 5 else None


def _resolve_rear_dist(ranges: list, wall_fit, dock_rear_angle_deg: float, lds_min_m: float = 0.16):
    if wall_fit is not None:
        return True, float(wall_fit["d_back_wall"]), int(wall_fit["n_inliers"])
    fb = _measure_rear_fallback(ranges, dock_rear_angle_deg, lds_min_m=lds_min_m)
    return None if fb is None else (False, fb[0], fb[1])


def _try_one_fallback_side(side: str, ranges: list, dock_wall_target: float, back_fit_ok: bool, lds_min_m: float):
    fn = _fallback_left_wall_d if side == "left" else _fallback_right_wall_d
    d_val, ok_val = fn(ranges, dock_wall_target, lds_min_m=lds_min_m)
    return (d_val, (back_fit_ok or ok_val), side) if d_val is not None else (None, ok_val, "none")


def _fallback_order(preferred_side: str) -> tuple:
    return ("left", "right") if str(preferred_side or "").strip().lower() == "left" else ("right", "left")


def _try_fallback_sides(ranges: list, dock_wall_target: float, back_fit_ok: bool, preferred_side: str = "", lds_min_m: float = 0.16):
    s0, s1 = _fallback_order(preferred_side)
    first = _try_one_fallback_side(s0, ranges, dock_wall_target, back_fit_ok, lds_min_m)
    if first[0] is not None:
        return first
    second = _try_one_fallback_side(s1, ranges, dock_wall_target, back_fit_ok, lds_min_m)
    return second if second[0] is not None else (None, (back_fit_ok or first[1] or second[1]), "none")


def _fallback_side_if_needed(ranges: list, dock_wall_target: float, back_fit_ok: bool, bump_found: bool, side_ok: bool, d_wall, wall_side: str, preferred_side: str = "", lds_min_m: float = 0.16):
    if side_ok or (back_fit_ok and bump_found):
        return d_wall, True, wall_side
    return _try_fallback_sides(ranges, dock_wall_target, back_fit_ok, preferred_side=preferred_side, lds_min_m=lds_min_m)


def _resolve_rear_and_side(
    ranges: list, wall_fit, bump: dict, dock_wall_target: float, dock_rear_angle_deg: float, default_yaw: float,
    bump_contact_offset_m: float = 0.068, wall_contact_offset_m: float = 0.155, preferred_side: str = "",
    lds_min_m: float = 0.16,
):
    rd = _resolve_rear_dist(ranges, wall_fit, dock_rear_angle_deg, lds_min_m=lds_min_m)
    if rd is None:
        return None
    back_fit_ok, d_back, back_n = rd
    bump_found = bool(bump["found"])
    d_dock = float(bump["d_dock_face"]) if bump_found else d_back
    dist_to_contacts = max(0.05, (d_dock - bump_contact_offset_m) if bump_found else (d_back - wall_contact_offset_m))
    side_ok, d_wall, side_yaw, right_n, wall_side = _fit_side_wall(ranges, dist_to_contacts, default_yaw, preferred_side=preferred_side, lds_min_m=lds_min_m)
    d_wall, ok, wall_side = _fallback_side_if_needed(ranges, dock_wall_target, back_fit_ok, bump_found, side_ok, d_wall, wall_side, preferred_side=preferred_side, lds_min_m=lds_min_m)
    return (back_fit_ok, d_back, back_n, d_dock, dist_to_contacts, side_ok, d_wall, side_yaw, right_n, wall_side) if ok else None


def _build_dock_measurement(wall_fit, bump: dict, rear_side: tuple, dock_wall_yaw_ref: float) -> dict:
    back_fit_ok, d_back, back_n, d_dock, dist_to_contacts, side_ok, d_wall, side_yaw, right_n, wall_side = rear_side
    found = bool(bump["found"])
    y_err = opt_float(bump, "y_err", found)
    return {
        "fit_ok": bool(back_fit_ok or side_ok), "back_fit_ok": back_fit_ok, "dock_bumpout": found,
        "wall_side": wall_side,
        "bump_y_err": y_err, "bump_width_m": opt_float(bump, "width_m", found), "bump_protrusion_m": opt_float(bump, "protrusion_m", found),
        "wall_yaw": float(wall_fit["back_wall_yaw"]) if back_fit_ok else float(side_yaw),
        "wall_yaw_ref": 0.0 if back_fit_ok else float(dock_wall_yaw_ref),
        "d_wall": d_wall, "d_back": d_back, "d_dock": d_dock, "d_rear": d_back,
        "dist_to_contacts": dist_to_contacts, "dock_notch": found, "notch_deg": None, "notch_y_err": y_err,
        "back_n": back_n, "right_n": right_n,
    }


def ols_y_of_x(pts: list):
    """Ordinary least-squares fit y = m*x + b for (x, y) tuples."""
    return _ols_y_of_x(pts)


def _rear_fit_slope_bad(fit_b) -> bool:
    return fit_b is None or abs(fit_b[0]) >= 0.45


def _is_full_scan(ranges: list) -> bool:
    return bool(ranges) and len(ranges) >= 360


def _pick_dock_side_fit(right_fit, left_fit):
    if right_fit is None:
        return (left_fit[0], left_fit[1], "left") if left_fit is not None else None
    if left_fit is None:
        return (right_fit[0], right_fit[1], "right")
    return (right_fit[0], right_fit[1], "right") if right_fit[0] <= left_fit[0] else (left_fit[0], left_fit[1], "left")


def _rear_dock_angle_from_pts(rear_pts: list) -> float:
    fit_b = ols_y_of_x(rear_pts) if len(rear_pts) >= 8 else None
    if _rear_fit_slope_bad(fit_b):
        return 180.0
    rear_ang = 180.0 - math.degrees(math.atan(fit_b[0]))
    return round(rear_ang, 1) if 165.0 <= rear_ang <= 195.0 else 180.0


def estimate_rear_dock_angle(ranges: list, lds_min_m: float = 0.16) -> float:
    if not _is_full_scan(ranges):
        return 180.0
    return _rear_dock_angle_from_pts(list(filter(None, (rear_dock_pt_for_deg(ranges, d, lds_min_m=lds_min_m) for d in range(160, 201)))))


def collect_dock_side_pts(ranges: list, degs=range(230, 320), lds_min_m: float = 0.16) -> list:
    return list(filter(None, (dock_side_pt_for_deg(ranges, d, lds_min_m=lds_min_m) for d in degs)))


def _side_wall_fit_ok(m: float, b: float, inliers: list):
    rms = math.sqrt(sum((p[1] - (m * p[0] + b)) ** 2 for p in inliers) / len(inliers))
    d_wall = abs(b) / math.hypot(1.0, m)
    return (round(d_wall, 3), round(-math.atan(m), 3)) if (rms <= 0.015 and abs(m) < 0.45 and 0.10 <= d_wall <= 0.95) else None


def _side_wall_inliers(pts: list, fit1) -> list:
    return list(filter(lambda p: abs(p[1] - (fit1[0] * p[0] + fit1[1])) <= 0.015, pts))


def _fit_one_side_dock_wall(pts: list):
    fit1 = ols_y_of_x(pts) if len(pts) >= 12 else None
    inliers = _side_wall_inliers(pts, fit1) if fit1 is not None else []
    fit2 = ols_y_of_x(inliers) if len(inliers) >= 10 else None
    return None if fit2 is None else _side_wall_fit_ok(fit2[0], fit2[1], inliers)


def estimate_side_dock_wall(ranges: list, lds_min_m: float = 0.16):
    if not _is_full_scan(ranges):
        return None
    right_fit = _fit_one_side_dock_wall(collect_dock_side_pts(ranges, range(230, 320), lds_min_m=lds_min_m))
    left_fit = _fit_one_side_dock_wall(collect_dock_side_pts(ranges, range(40, 130), lds_min_m=lds_min_m))
    return _pick_dock_side_fit(right_fit, left_fit)


def _contact_offsets(turret_to_rear_m) -> tuple:
    from chassis_geom import _safe_finite_float
    tr = _safe_finite_float(turret_to_rear_m, -1.0)
    if tr < 0.0:
        return 0.068, 0.155
    tr = max(0.05, min(1.0, tr))
    return max(0.04, round(tr - 0.023, 4)), round(tr + 0.064, 4)


def _rotate_rear_ranges(ranges: list, rear_angle_deg: float) -> list:
    shift = int(round(float(rear_angle_deg) - 180.0)) % 360
    if shift == 0 or len(ranges) < 360:
        return ranges
    return [ranges[(d + shift) % 360] for d in range(360)]


def measure_dock_from_scan(
    ranges: list, dock_wall_target: float = 0.0, dock_wall_yaw_ref: float = 0.0,
    dock_rear_angle_deg: float = 180.0, default_yaw: float = 0.0,
    turret_to_rear_m: float = None, preferred_side: str = "",
    lds_min_m: float = 0.16,
):
    """Measure dock bump-out relative to rear wall, falling back to side wall only if needed."""
    if not _is_full_scan(ranges):
        return None
    eff_ranges = _rotate_rear_ranges(ranges, dock_rear_angle_deg)
    eff_rear = 180.0 if (eff_ranges is not ranges) else float(dock_rear_angle_deg)
    min_d, max_d = _rear_window(eff_rear)
    wall_fit = fit_back_wall(eff_ranges, min_deg=min_d, max_deg=max_d, lds_min_m=lds_min_m)
    bump = find_dock_bumpout(eff_ranges, wall_fit, min_deg=min_d, max_deg=max_d, lds_min_m=lds_min_m) if wall_fit is not None else {"found": False}
    bump_off, wall_off = _contact_offsets(turret_to_rear_m)
    rear_side = _resolve_rear_and_side(
        eff_ranges, wall_fit, bump, dock_wall_target, eff_rear, default_yaw,
        bump_contact_offset_m=bump_off, wall_contact_offset_m=wall_off, preferred_side=preferred_side,
        lds_min_m=lds_min_m,
    )
    return None if rear_side is None else _build_dock_measurement(wall_fit, bump, rear_side, dock_wall_yaw_ref)
