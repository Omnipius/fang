# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure map-context helpers classifying bumper taps near walls or known furniture legs."""

import math
import os

import numpy as np
from PIL import Image

from chassis_geom import chassis_front_x_m, chassis_half_w_m, laser_x_offset_m, turret_extent_front_m, turret_extent_rear_m
from driver.furniture_pose_fit import (  # noqa: F401
    _valid_range,
    clear_leg_patch,
    expand_leg_stamp_points,
    extract_nonwall_lidar_hits,
    filter_clearable_old_corners,
    fit_rigid_furniture_pose,
    update_session_legs_cache,
)
from kinematics_calibrator_helpers import angle_in_blind_sectors
from map_furniture_recognition import load_furniture_outlines


def _safe_mtime(path: str) -> float:
    try:
        return os.path.getmtime(path) if path and os.path.exists(path) else 0.0
    except OSError:
        return 0.0


def known_legs_cache_key(map_pgm: str, disp_pgm: str) -> tuple:
    """Return cache key covering nav map, display map, and furniture_outlines.json mtimes."""
    from web.paths import ha_floor_mirror_dir
    out_local = os.path.join(os.path.dirname(map_pgm), "furniture_outlines.json") if map_pgm else ""
    ha_dir = ha_floor_mirror_dir()
    out_ha = os.path.join(ha_dir, "furniture_outlines.json") if ha_dir else ""
    return (
        map_pgm,
        _safe_mtime(map_pgm),
        _safe_mtime(disp_pgm),
        _safe_mtime(out_local),
        _safe_mtime(out_ha),
    )


def _is_xy_pair(p) -> bool:
    return isinstance(p, (list, tuple)) and len(p) >= 2


def _append_xy_pair(pts: list, p) -> None:
    if _is_xy_pair(p):
        pts.append((float(p[0]), float(p[1])))


def _append_xy_pairs(pts: list, raw) -> None:
    for p in raw or []:
        _append_xy_pair(pts, p)


def _append_outline_item_pts(pts: list, item: dict):
    for key in ("legs", "corners"):
        _append_xy_pairs(pts, item.get(key))


def _maybe_append_outline_dict(pts: list, item) -> None:
    if isinstance(item, dict):
        _append_outline_item_pts(pts, item)


def _extract_outline_legs(outlines: list) -> list:
    pts = []
    for item in outlines or []:
        _maybe_append_outline_dict(pts, item)
    return pts


def _both_files_exist(a: str, b: str) -> bool:
    return bool(a and b and os.path.exists(a) and os.path.exists(b))


def _leg_arr_to_world(nav_arr: np.ndarray, disp_arr: np.ndarray, smap: dict) -> list:
    rs, cs = np.nonzero((nav_arr >= 230) & (disp_arr < 100))
    if not len(rs):
        return []
    res, ox, oy, h = float(smap.get("res", 0.05)), float(smap.get("ox", 0.0)), float(smap.get("oy", 0.0)), nav_arr.shape[0]
    return list(zip((ox + cs.astype(np.float64) * res).tolist(), (oy + ((h - 1) - rs.astype(np.float64)) * res).tolist()))


def _load_leg_pixels(map_pgm: str, display_pgm: str, smap: dict) -> list:
    if not _both_files_exist(map_pgm, display_pgm):
        return []
    with Image.open(map_pgm) as nim, Image.open(display_pgm) as dim:
        nav_arr, disp_arr = np.array(nim.convert("L")), np.array(dim.convert("L"))
    return _leg_arr_to_world(nav_arr, disp_arr, smap) if nav_arr.shape == disp_arr.shape else []


def load_known_leg_points(map_pgm: str, display_pgm: str, smap: dict, outlines_paths=None) -> tuple:
    """Return ((N, 2) float world leg coordinates, outlines list) from nav/display maps & outlines."""
    pts = _load_leg_pixels(map_pgm, display_pgm, smap)
    outlines = load_furniture_outlines(outlines_paths) if outlines_paths is not None else load_furniture_outlines()
    pts.extend(_extract_outline_legs(outlines))
    return (np.array(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)), (outlines or [])


def _nearest_wall_vec(struct_dmap: np.ndarray, rr: int, cc: int, h: int, w: int, res: float, ox: float, oy: float, cx: float, cy: float):
    pad = max(2, min(28, int(math.ceil(0.24 / max(1e-4, res)))))
    r0, r1 = max(0, rr - pad), min(h, rr + pad + 1)
    c0, c1 = max(0, cc - pad), min(w, cc + pad + 1)
    wr_l, wc_l = np.nonzero(struct_dmap[r0:r1, c0:c1] <= res * 0.75)
    if len(wr_l) == 0:
        return None
    dr, dc = (wr_l + r0) - rr, (wc_l + c0) - cc
    idx = int(np.argmin(dr * dr + dc * dc))
    return (ox + int(wc_l[idx] + c0) * res - cx, oy + ((h - 1) - int(wr_l[idx] + r0)) * res - cy)


def _rc_in_bounds(rr: int, cc: int, h: int, w: int) -> bool:
    return 0 <= rr < h and 0 <= cc < w


def nearest_wall_info(cx: float, cy: float, struct_dmap: np.ndarray, smap: dict) -> tuple:
    """Return (wall_dist_m, (dx, dy) toward nearest occupied wall cell) or (9.9, None)."""
    if struct_dmap is None or smap is None:
        return 9.9, None
    h, w, res, ox, oy = int(smap["h"]), int(smap["w"]), float(smap["res"]), float(smap["ox"]), float(smap["oy"])
    rr, cc = (h - 1) - int(round((cy - oy) / res)), int(round((cx - ox) / res))
    if not _rc_in_bounds(rr, cc, h, w):
        return 9.9, None
    wd = float(struct_dmap[rr, cc])
    return (wd, None) if wd > 0.22 else (wd, _nearest_wall_vec(struct_dmap, rr, cc, h, w, res, ox, oy, cx, cy))


def _extract_xy_pts(item: dict) -> list:
    raw = item.get("legs") or item.get("corners") or []
    return [(float(p[0]), float(p[1])) for p in filter(_is_xy_pair, raw)]


def _valid_outline_xy(item) -> tuple:
    if not isinstance(item, dict):
        return [], []
    pts = _extract_xy_pts(item)
    return [p[0] for p in pts], [p[1] for p in pts]


def _item_near_point(item, cx: float, cy: float, max_dist_m: float):
    xs, ys = _valid_outline_xy(item)
    hit = bool(xs) and any(math.hypot(x - cx, y - cy) <= max_dist_m for x, y in zip(xs, ys))
    return str(item.get("kind") or "furniture") if hit else None


def _outline_near_point(cx: float, cy: float, outlines: list, max_dist_m: float = 0.15):
    return next((k for item in (outlines or []) if (k := _item_near_point(item, cx, cy, max_dist_m)) is not None), None)


def nearest_known_leg_info(
    cx: float, cy: float, leg_xy_arr: np.ndarray, outlines: list, max_leg_dist_m: float = 0.22
) -> dict:
    """Return proximity info to the nearest known furniture leg or outline."""
    leg_dist = 9.9
    leg_xy = None
    if leg_xy_arr is not None and len(leg_xy_arr) > 0:
        d2 = (leg_xy_arr[:, 0] - cx) ** 2 + (leg_xy_arr[:, 1] - cy) ** 2
        idx = int(np.argmin(d2))
        leg_dist = math.sqrt(float(d2[idx]))
        leg_xy = (float(leg_xy_arr[idx, 0]), float(leg_xy_arr[idx, 1]))
    okind = _outline_near_point(cx, cy, outlines, max_dist_m=0.15)
    near_leg = (leg_dist <= max_leg_dist_m) or (okind is not None)
    return {"near_leg": near_leg, "leg_dist_m": leg_dist, "leg_xy": leg_xy, "outline_kind": okind}


def compute_wall_nudge_candidate(
    cur_x: float, cur_y: float, cur_yaw: float, wall_vec, wall_dist_m: float, max_nudge_m: float = 0.06
):
    """Compute a small translation nudging a bumper contact flush with the nearest mapped wall."""
    if wall_vec is None or not (0.015 <= float(wall_dist_m) <= 0.12):
        return None
    vx, vy = float(wall_vec[0]), float(wall_vec[1])
    norm = math.hypot(vx, vy)
    if norm < 1e-4:
        return None
    step = min(float(max_nudge_m), float(wall_dist_m))
    return (cur_x + (vx / norm) * step, cur_y + (vy / norm) * step, cur_yaw)


def _ray_hits_near(tx: float, ty: float, rth: float, deg: int, rng, px: float, py: float, r2_lim: float, lds_min_m: float = 0.16, lds_max_m: float = 3.5, blind_sectors=None) -> bool:
    if blind_sectors is not None and angle_in_blind_sectors(deg, blind_sectors):
        return False
    r = _valid_range(rng, lds_min_m, lds_max_m)
    if r is None:
        return False
    ang = rth + math.radians(deg)
    hx, hy = tx + r * math.cos(ang), ty + r * math.sin(ang)
    return (hx - px) ** 2 + (hy - py) ** 2 <= r2_lim


def lidar_hits_near_point(
    rx: float, ry: float, rth: float, lx_off: float, ly_off: float,
    ranges: list, px: float, py: float, radius_m: float = 0.12,
    lds_min_m: float = 0.16, lds_max_m: float = 3.5, blind_sectors=None,
) -> bool:
    """Return True if any valid LIDAR return lands within radius_m of (px, py) in map frame."""
    if not ranges:
        return False
    ca, sa = math.cos(rth), math.sin(rth)
    tx, ty = rx + ca * lx_off - sa * ly_off, ry + sa * lx_off + ca * ly_off
    r2_lim = float(radius_m) * float(radius_m)
    return any(_ray_hits_near(tx, ty, rth, deg, rng, px, py, r2_lim, lds_min_m, lds_max_m, blind_sectors) for deg, rng in enumerate(ranges))


def _ray_clear_match(perp: float, r: float, d_pt: float, proj: float, pass_tol_m: float, beyond_m: float) -> bool:
    return perp <= pass_tol_m and r >= d_pt + beyond_m and proj <= r - beyond_m


def _ray_point_status(dx_p: float, dy_p: float, d_pt: float, r: float, ang: float, pass_tol_m: float, beyond_m: float) -> int:
    """Return -1 if ray hits near point, 1 if ray clearly passes beyond it, 0 otherwise."""
    ux, uy = math.cos(ang), math.sin(ang)
    proj = dx_p * ux + dy_p * uy
    if proj <= 0.10:
        return 0
    perp = abs(dx_p * (-uy) + dy_p * ux)
    if perp <= 0.03 and (d_pt - 0.06) <= r < (d_pt + beyond_m):
        return -1
    return 1 if _ray_clear_match(perp, r, d_pt, proj, pass_tol_m, beyond_m) else 0


def _ray_clear_status_at(dx_p: float, dy_p: float, d_pt: float, rth: float, deg: int, rng, pass_tol_m: float, beyond_m: float, lds_min_m: float = 0.16, lds_max_m: float = 5.0, blind_sectors=None) -> int:
    if blind_sectors is not None and angle_in_blind_sectors(deg, blind_sectors):
        return 0
    r = _valid_range(rng, lds_min_m, lds_max_m)
    if r is None:
        return 0
    return _ray_point_status(dx_p, dy_p, d_pt, r, rth + math.radians(deg), pass_tol_m, beyond_m)


def _ray_statuses_clear(sts: list) -> bool:
    return (not any(st < 0 for st in sts)) and any(st > 0 for st in sts)


def ray_clears_point(
    rx: float, ry: float, rth: float, lx_off: float, ly_off: float,
    ranges: list, px: float, py: float, pass_tol_m: float = 0.02, beyond_m: float = 0.12,
    lds_min_m: float = 0.16, lds_max_m: float = 5.0, blind_sectors=None,
) -> bool:
    """Return True if LIDAR sees no hit at (px, py) and a ray passes within pass_tol_m going beyond it."""
    if not ranges:
        return False
    ca, sa = math.cos(rth), math.sin(rth)
    dx_p, dy_p = px - (rx + ca * lx_off - sa * ly_off), py - (ry + sa * lx_off + ca * ly_off)
    d_pt = math.hypot(dx_p, dy_p)
    if d_pt < max(0.05, float(lds_min_m) + 0.02):
        return False
    ptol, bnd = float(pass_tol_m), float(beyond_m)
    return _ray_statuses_clear([_ray_clear_status_at(dx_p, dy_p, d_pt, rth, deg, rng, ptol, bnd, lds_min_m, lds_max_m, blind_sectors) for deg, rng in enumerate(ranges)])


def _side_pt_in_band(px: float, s_py: float, d_half_w: float, d_front_x: float = 0.17, d_rear_r: float = 0.172) -> bool:
    return -(d_rear_r + 0.03) <= px <= (d_front_x + 0.09) and (d_half_w - 0.02) <= s_py <= (d_half_w + 0.28)


def _side_ray_skip(ranges: list, d: int, blind_sectors) -> bool:
    return not ranges or len(ranges) < 360 or angle_in_blind_sectors(d, blind_sectors)


def kin_lat_offset_m(kin) -> float:
    from chassis_geom import _opt_float, normalize_chassis_shape
    default_lat = 0.0135 if normalize_chassis_shape(kin) == "d_shape" else 0.0
    return _opt_float(kin, "lds_lat_offset_m", default_lat, lo=-0.20, hi=0.20)


def lds_ray_body_xy(r: float, deg: int, lx_off: float, ly_off: float = 0.0, lat_off: float = 0.0) -> tuple:
    rad = math.radians(deg)
    px_raw, py_raw = r * math.cos(rad), r * math.sin(rad)
    u = (lat_off / r) if (lat_off and r > 1e-6) else 0.0
    inv_s = 1.0 / (1.0 + 0.5 * u * u) if u else 1.0
    return lx_off + (px_raw + py_raw * u) * inv_s, ly_off + (py_raw - px_raw * u) * inv_s


def side_ray_to_pt(
    ranges: list, d: int, side_sign: int, lx_off: float, d_half_w: float,
    blind_sectors=None, lds_min_m: float = 0.14, lds_max_m: float = 5.05,
    ly_off: float = 0.0, d_front_x: float = 0.17, d_rear_r: float = 0.172,
    lat_off: float = 0.0,
):
    if _side_ray_skip(ranges, d, blind_sectors):
        return None
    r = _valid_range(ranges[d % 360], lds_min_m, lds_max_m)
    if r is None:
        return None
    px, py = lds_ray_body_xy(r, d, lx_off, ly_off, lat_off)
    s_py = side_sign * py
    return (px, s_py) if _side_pt_in_band(px, s_py, d_half_w, d_front_x, d_rear_r) else None


def bumper_side_sign(bmask: int) -> int:
    if bool(bmask & 12) and not (bmask & 3):
        return -1
    return 1 if (bool(bmask & 3) and not (bmask & 12)) else 0


def bumper_kin_params(kin: dict) -> tuple:
    src = kin or {}
    return (
        turret_extent_front_m(src),
        turret_extent_rear_m(src),
        chassis_half_w_m(src),
        chassis_front_x_m(src),
        laser_x_offset_m(src),
    )


def mapped_wall_eligible(profile: str, bmask: int, is_snag: bool, is_center_frontal: bool) -> bool:
    return (not is_snag) and bool(bmask) and (not is_center_frontal) and profile == "edge"


def front_tap_far_from_pose(on_mapped_wall: bool, bmask: int, x: float, y: float, amcl_pose) -> bool:
    return (not on_mapped_wall) and bool(bmask & 6) and math.hypot(x - amcl_pose[0], y - amcl_pose[1]) >= 0.28


def nudge_cell_free(smap: dict, nx: float, ny: float) -> bool:
    hb, wb = int(smap["h"]), int(smap["w"])
    rr, cc = (hb - 1) - int(round((ny - float(smap["oy"])) / float(smap["res"]))), int(round((nx - float(smap["ox"])) / float(smap["res"])))
    return 0 <= rr < hb and 0 <= cc < wb and bool(smap["free"][rr, cc]) and float(smap["dist_map"][rr, cc]) >= 0.14


def nudge_err_ok(cur_err: float, new_err: float, cur_inl: float, new_inl: float) -> bool:
    err_ok = (new_err <= cur_err) if cur_err <= 0.04 else (new_err <= cur_err + 0.002)
    return err_ok and new_err <= 0.065 and new_inl >= max(0.45, cur_inl - 0.02)


def _mean_xy(inliers: list) -> tuple:
    n = len(inliers)
    return sum(p[0] for p in inliers) / n, sum(p[1] for p in inliers) / n


def _ols_rmse(inliers: list, slope: float, ry0: float) -> float:
    return math.sqrt(sum((p[1] - (ry0 + slope * p[0])) ** 2 for p in inliers) / len(inliers))


def ols_line_fit(inliers: list):
    mx, my = _mean_xy(inliers)
    sxx = sum((p[0] - mx) ** 2 for p in inliers)
    if sxx <= 0.004:
        return None
    slope = sum((p[0] - mx) * (p[1] - my) for p in inliers) / sxx
    ry0 = my - slope * mx
    return slope, ry0, _ols_rmse(inliers, slope, ry0)


def terrain_hazard_points(rx: float, ry: float, rth: float, ahead_m: float = 0.16) -> list:
    """Return 3 world points forming an ~18 cm transverse hazard bar ahead of (rx, ry, rth)."""
    c, s = math.cos(rth), math.sin(rth)
    cx, cy = rx + ahead_m * c, ry + ahead_m * s
    px, py = -s * 0.08, c * 0.08
    return [(round(cx, 3), round(cy, 3)), (round(cx + px, 3), round(cy + py, 3)), (round(cx - px, 3), round(cy - py, 3))]
