# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat zero-nesting helpers for driver.dock_geometry (CC<=5, NEST_PEN=0)."""

import math


def valid_rear_ray(ranges: list, d: int, lds_min_m: float = 0.16):
    if not _has_full_scan(ranges):
        return None
    from chassis_geom import safe_scan_range
    r = safe_scan_range(ranges[d % 360])
    if r is not None and lds_min_m <= r <= 1.80:
        rad = math.radians(d)
        return (d, r * math.cos(rad), r * math.sin(rad))
    return None


def wall_line_cls(sd: float) -> int:
    if abs(sd) <= 0.018:
        return 1
    return -1 if -0.16 <= sd < -0.025 else 0


def pair_ransac_eval(pts: list, sub_i: tuple, sub_j: tuple, score_fn):
    _, x1, y1 = sub_i
    _, x2, y2 = sub_j
    if abs(y2 - y1) < 0.14:
        return None
    m = (x2 - x1) / (y2 - y1)
    return score_fn(pts, m, x1 - m * y1) if abs(m) <= 0.85 else None


def better_score(best: tuple, cand):
    if cand is not None and cand[0] > best[0]:
        return cand
    return best


def cluster_item_matches(prev: tuple, item: tuple) -> bool:
    return (item[0] - prev[0]) <= 3 and abs(item[1] - prev[1]) <= 0.045 and abs(item[2] - prev[2]) <= 0.022


def step_prot_cluster(clusters: list, cur: list, item: tuple, match_fn) -> list:
    if match_fn(cur[-1], item):
        cur.append(item)
        return cur
    clusters.append(cur)
    return [item]


def bumpout_cand_for_pt(d: int, px: float, py: float, m: float, c: float, nx: float, tx: float, ty: float, max_u_m: float):
    prot, u = (px - (m * py + c)) * nx, px * tx + py * ty
    if 0.030 <= prot <= 0.145 and abs(u) <= max_u_m:
        return (d, u, prot)
    return None


def better_min_cand(best, cand):
    if cand is not None and (best is None or cand[0] < best[0]):
        return cand
    return best


def _has_full_scan(ranges: list) -> bool:
    return bool(ranges) and len(ranges) >= 360


def _safe_ray_in(ranges: list, d: int, lo_m: float, hi_m: float):
    if not _has_full_scan(ranges):
        return None
    from chassis_geom import safe_scan_range
    r = safe_scan_range(ranges[d % 360])
    return r if (r is not None and lo_m <= r <= hi_m) else None


def right_wall_pt_for_deg(ranges: list, d: int, dist_to_contacts: float, lds_min_m: float = 0.16):
    r = _safe_ray_in(ranges, d, lds_min_m, 1.45)
    if r is None:
        return None
    px, py = r * math.cos(math.radians(d)), r * math.sin(math.radians(d))
    return (px, py) if (-0.95 <= py <= -0.14 and 0.02 <= (px + dist_to_contacts) <= 1.05) else None


def left_wall_pt_for_deg(ranges: list, d: int, dist_to_contacts: float, lds_min_m: float = 0.16):
    r = _safe_ray_in(ranges, d, lds_min_m, 1.45)
    if r is None:
        return None
    px, py = r * math.cos(math.radians(d)), r * math.sin(math.radians(d))
    return (px, py) if (0.14 <= py <= 0.95 and 0.02 <= (px + dist_to_contacts) <= 1.05) else None


def dock_side_pt_for_deg(ranges: list, d: int, lds_min_m: float = 0.16):
    r = _safe_ray_in(ranges, d, lds_min_m, 1.15)
    if r is None:
        return None
    px, py = r * math.cos(math.radians(d)), r * math.sin(math.radians(d))
    return (px, py) if (0.10 <= abs(py) <= 0.95 and -0.55 <= px <= 0.55) else None


def rear_dock_pt_for_deg(ranges: list, d: int, lds_min_m: float = 0.16):
    r = _safe_ray_in(ranges, d, lds_min_m, 1.20)
    if r is None:
        return None
    a = math.radians(d)
    return (r * math.sin(a), r * math.cos(a))


def fallback_right_d_res(vals: list, dock_wall_target: float) -> tuple:
    if len(vals) >= 5:
        return vals[len(vals) // 2], True
    return (None, dock_wall_target <= 0.0)


def fit_y_of_x_valid(fit2, inliers: list, rms_fn) -> bool:
    return fit2 is not None and abs(fit2[0]) < 0.6 and rms_fn(inliers, fit2[0], fit2[1], 1.0, 0, 1) <= 0.015


def build_wall_fit_dict(m: float, c: float, n_inliers: int, rms: float) -> dict:
    nx = 1.0 / math.hypot(1.0, m)
    return {
        "m": m, "c": c, "nx": nx, "ny": -m * nx, "tx": m * nx, "ty": nx,
        "d_back_wall": -c * nx, "back_wall_yaw": math.atan(m), "n_inliers": n_inliers, "rms": rms,
    }


def opt_float(d: dict, key: str, enabled: bool):
    return float(d[key]) if enabled else None
