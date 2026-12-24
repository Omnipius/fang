# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure map-context helpers classifying bumper taps near walls or known furniture legs."""

import math
import os

import numpy as np
from PIL import Image

from driver.furniture_pose_fit import (  # noqa: F401
    _valid_range,
    clear_leg_patch,
    expand_leg_stamp_points,
    extract_nonwall_lidar_hits,
    filter_clearable_old_corners,
    fit_rigid_furniture_pose,
    update_session_legs_cache,
)
from map_furniture_recognition import load_furniture_outlines


def _safe_mtime(path: str) -> float:
    try:
        return os.path.getmtime(path) if path and os.path.exists(path) else 0.0
    except OSError:
        return 0.0


def known_legs_cache_key(map_pgm: str, disp_pgm: str) -> tuple:
    """Return cache key covering nav map, display map, and furniture_outlines.json mtimes."""
    out_local = os.path.join(os.path.dirname(map_pgm), "furniture_outlines.json") if map_pgm else ""
    out_ha = "/homeassistant/neato_nav2/furniture_outlines.json"
    return (
        map_pgm,
        _safe_mtime(map_pgm),
        _safe_mtime(disp_pgm),
        _safe_mtime(out_local),
        _safe_mtime(out_ha),
    )


def _append_outline_item_pts(pts: list, item: dict):
    for key in ("legs", "corners"):
        for p in item.get(key) or []:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                pts.append((float(p[0]), float(p[1])))


def _extract_outline_legs(outlines: list) -> list:
    pts = []
    for item in outlines or []:
        if isinstance(item, dict):
            _append_outline_item_pts(pts, item)
    return pts


def _load_leg_pixels(map_pgm: str, display_pgm: str, smap: dict) -> list:
    if not (map_pgm and display_pgm and os.path.exists(map_pgm) and os.path.exists(display_pgm)):
        return []
    with Image.open(map_pgm) as nim, Image.open(display_pgm) as dim:
        nav_arr, disp_arr = np.array(nim.convert("L")), np.array(dim.convert("L"))
    if nav_arr.shape != disp_arr.shape:
        return []
    rs, cs = np.nonzero((nav_arr >= 230) & (disp_arr < 100))
    if not len(rs):
        return []
    res, ox, oy, h = float(smap.get("res", 0.05)), float(smap.get("ox", 0.0)), float(smap.get("oy", 0.0)), nav_arr.shape[0]
    return list(zip((ox + cs.astype(np.float64) * res).tolist(), (oy + ((h - 1) - rs.astype(np.float64)) * res).tolist()))


def load_known_leg_points(map_pgm: str, display_pgm: str, smap: dict, outlines_paths=None) -> tuple:
    """Return ((N, 2) float world leg coordinates, outlines list) from nav/display maps & outlines."""
    pts = _load_leg_pixels(map_pgm, display_pgm, smap)
    outlines = load_furniture_outlines(outlines_paths) if outlines_paths is not None else load_furniture_outlines()
    pts.extend(_extract_outline_legs(outlines))
    return (np.array(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)), (outlines or [])


def nearest_wall_info(cx: float, cy: float, struct_dmap: np.ndarray, smap: dict) -> tuple:
    """Return (wall_dist_m, (dx, dy) toward nearest occupied wall cell) or (9.9, None)."""
    if struct_dmap is None or smap is None:
        return 9.9, None
    h, w = int(smap["h"]), int(smap["w"])
    res = float(smap["res"])
    ox, oy = float(smap["ox"]), float(smap["oy"])
    rr = (h - 1) - int(round((cy - oy) / res))
    cc = int(round((cx - ox) / res))
    if not (0 <= rr < h and 0 <= cc < w):
        return 9.9, None
    wd = float(struct_dmap[rr, cc])
    if wd > 0.22:
        return wd, None
    pad = max(2, min(28, int(math.ceil(0.24 / max(1e-4, res)))))
    r0, r1 = max(0, rr - pad), min(h, rr + pad + 1)
    c0, c1 = max(0, cc - pad), min(w, cc + pad + 1)
    sub = struct_dmap[r0:r1, c0:c1]
    wr_l, wc_l = np.nonzero(sub <= res * 0.75)
    if len(wr_l) == 0:
        return wd, None
    dr = (wr_l + r0) - rr
    dc = (wc_l + c0) - cc
    idx = int(np.argmin(dr * dr + dc * dc))
    wx = ox + int(wc_l[idx] + c0) * res
    wy = oy + ((h - 1) - int(wr_l[idx] + r0)) * res
    return wd, (wx - cx, wy - cy)


def _extract_xy_pts(item: dict) -> list:
    raw = item.get("legs") or item.get("corners") or []
    return [(float(p[0]), float(p[1])) for p in raw if isinstance(p, (list, tuple)) and len(p) >= 2]


def _valid_outline_xy(item) -> tuple:
    if not isinstance(item, dict):
        return [], []
    pts = _extract_xy_pts(item)
    return [p[0] for p in pts], [p[1] for p in pts]


def _outline_near_point(cx: float, cy: float, outlines: list, max_dist_m: float = 0.15):
    for item in outlines or []:
        xs, ys = _valid_outline_xy(item)
        if xs and any(math.hypot(x - cx, y - cy) <= max_dist_m for x, y in zip(xs, ys)):
            return str(item.get("kind") or "furniture")
    return None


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


def lidar_hits_near_point(
    rx: float, ry: float, rth: float, lx_off: float, ly_off: float,
    ranges: list, px: float, py: float, radius_m: float = 0.12,
) -> bool:
    """Return True if any valid LIDAR return lands within radius_m of (px, py) in map frame."""
    if not ranges:
        return False
    ca, sa = math.cos(rth), math.sin(rth)
    tx, ty = rx + ca * lx_off - sa * ly_off, ry + sa * lx_off + ca * ly_off
    r2_lim = float(radius_m) * float(radius_m)
    for deg, rng in enumerate(ranges):
        r = _valid_range(rng, 0.16, 3.5)
        if r is None:
            continue
        ang = rth + math.radians(deg)
        hx, hy = tx + r * math.cos(ang), ty + r * math.sin(ang)
        if (hx - px) ** 2 + (hy - py) ** 2 <= r2_lim:
            return True
    return False


def _ray_point_status(dx_p: float, dy_p: float, d_pt: float, r: float, ang: float, pass_tol_m: float, beyond_m: float) -> int:
    """Return -1 if ray hits near point, 1 if ray clearly passes beyond it, 0 otherwise."""
    ux, uy = math.cos(ang), math.sin(ang)
    proj = dx_p * ux + dy_p * uy
    if proj <= 0.10:
        return 0
    perp = abs(dx_p * (-uy) + dy_p * ux)
    if perp <= 0.03 and (d_pt - 0.06) <= r < (d_pt + beyond_m):
        return -1
    return 1 if (perp <= pass_tol_m and r >= d_pt + beyond_m and proj <= r - beyond_m) else 0


def ray_clears_point(
    rx: float, ry: float, rth: float, lx_off: float, ly_off: float,
    ranges: list, px: float, py: float, pass_tol_m: float = 0.02, beyond_m: float = 0.12,
) -> bool:
    """Return True if LIDAR sees no hit at (px, py) and a ray passes within pass_tol_m going beyond it."""
    if not ranges:
        return False
    ca, sa = math.cos(rth), math.sin(rth)
    tx, ty = rx + ca * lx_off - sa * ly_off, ry + sa * lx_off + ca * ly_off
    dx_p, dy_p = px - tx, py - ty
    d_pt = math.hypot(dx_p, dy_p)
    if d_pt < 0.18:
        return False
    saw_clear = False
    for deg, rng in enumerate(ranges):
        r = _valid_range(rng, 0.16, 5.0)
        if r is None:
            continue
        st = _ray_point_status(dx_p, dy_p, d_pt, r, rth + math.radians(deg), float(pass_tol_m), float(beyond_m))
        if st < 0:
            return False
        saw_clear = saw_clear or (st > 0)
    return saw_clear


def side_ray_to_pt(ranges: list, d: int, side_sign: int, lx_off: float, d_half_w: float):
    dd = d % 360
    if (248 <= dd <= 258) or (294 <= dd <= 302):
        return None
    r = _valid_range(ranges[dd], 0.14, 5.05)
    if r is None:
        return None
    px, s_py = r * math.cos(math.radians(d)) + lx_off, side_sign * r * math.sin(math.radians(d))
    return (px, s_py) if (-0.20 <= px <= 0.26 and (d_half_w - 0.02) <= s_py <= (d_half_w + 0.28)) else None


def bumper_side_sign(bmask: int) -> int:
    if bool(bmask & 12) and not (bmask & 3):
        return -1
    return 1 if (bool(bmask & 3) and not (bmask & 12)) else 0


def bumper_kin_params(kin: dict) -> tuple:
    return (
        float(kin.get("turret_to_front_m", 0.2454)),
        float(kin.get("turret_to_rear_m", 0.0907)),
        float(kin.get("d_half_w", 0.1680)),
        float(kin.get("d_front_x", 0.1525)),
        float(kin.get("laser_x_offset", -0.0929)),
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


def ols_line_fit(inliers: list):
    n = len(inliers)
    mx, my = sum(p[0] for p in inliers) / n, sum(p[1] for p in inliers) / n
    sxx = sum((p[0] - mx) ** 2 for p in inliers)
    if sxx <= 0.004:
        return None
    slope = sum((p[0] - mx) * (p[1] - my) for p in inliers) / sxx
    ry0 = my - slope * mx
    return slope, ry0, math.sqrt(sum((p[1] - (ry0 + slope * p[0])) ** 2 for p in inliers) / n)


def terrain_hazard_points(rx: float, ry: float, rth: float, ahead_m: float = 0.16) -> list:
    """Return 3 world points forming an ~18 cm transverse hazard bar ahead of (rx, ry, rth)."""
    c, s = math.cos(rth), math.sin(rth)
    cx, cy = rx + ahead_m * c, ry + ahead_m * s
    px, py = -s * 0.08, c * 0.08
    return [(round(cx, 3), round(cy, 3)), (round(cx + px, 3), round(cy + py, 3)), (round(cx - px, 3), round(cy - py, 3))]
