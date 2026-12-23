# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure map-context helpers classifying bumper taps near walls or known furniture legs."""

import math
import os

import numpy as np
from PIL import Image

from map_furniture_recognition import load_furniture_outlines


def _extract_outline_legs(outlines: list) -> list:
    pts = []
    for item in outlines or []:
        if not isinstance(item, dict):
            continue
        for key in ("legs", "corners"):
            for p in item.get(key) or []:
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    pts.append((float(p[0]), float(p[1])))
    return pts


def load_known_leg_points(
    map_pgm: str, display_pgm: str, smap: dict, outlines_paths=None
) -> tuple:
    """Return ((N, 2) float world leg coordinates, outlines list) from nav/display maps & outlines."""
    pts = []
    if map_pgm and display_pgm and os.path.exists(map_pgm) and os.path.exists(display_pgm):
        with Image.open(map_pgm) as nim, Image.open(display_pgm) as dim:
            nav_arr = np.array(nim.convert("L"))
            disp_arr = np.array(dim.convert("L"))
        if nav_arr.shape == disp_arr.shape:
            rs, cs = np.where((nav_arr >= 230) & (disp_arr < 100))
            res = float(smap.get("res", 0.05))
            ox, oy = float(smap.get("ox", 0.0)), float(smap.get("oy", 0.0))
            h = nav_arr.shape[0]
            if len(rs):
                xs = ox + cs.astype(np.float64) * res
                ys = oy + ((h - 1) - rs.astype(np.float64)) * res
                pts.extend(zip(xs.tolist(), ys.tolist()))
    outlines = load_furniture_outlines(outlines_paths) if outlines_paths is not None else load_furniture_outlines()
    pts.extend(_extract_outline_legs(outlines))
    arr = np.array(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)
    return arr, (outlines or [])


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
    wr_l, wc_l = np.where(sub <= res * 0.75)
    if len(wr_l) == 0:
        return wd, None
    dr = (wr_l + r0) - rr
    dc = (wc_l + c0) - cc
    idx = int(np.argmin(dr * dr + dc * dc))
    wx = ox + int(wc_l[idx] + c0) * res
    wy = oy + ((h - 1) - int(wr_l[idx] + r0)) * res
    return wd, (wx - cx, wy - cy)


def _valid_outline_xy(item) -> tuple:
    if not isinstance(item, dict):
        return [], []
    pts = [p for p in (item.get("legs") or item.get("corners") or []) if isinstance(p, (list, tuple)) and len(p) >= 2]
    return [float(p[0]) for p in pts], [float(p[1]) for p in pts]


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
        r = float(rng)
        if not (0.16 <= r <= 3.5 and math.isfinite(r)):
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
        r = float(rng)
        if not (0.16 <= r <= 5.0 and math.isfinite(r)):
            continue
        st = _ray_point_status(dx_p, dy_p, d_pt, r, rth + math.radians(deg), float(pass_tol_m), float(beyond_m))
        if st < 0:
            return False
        saw_clear = saw_clear or (st > 0)
    return saw_clear


def _world_to_rc(x: float, y: float, smap: dict) -> tuple:
    h = int(smap["h"])
    res = float(smap["res"])
    ox, oy = float(smap["ox"]), float(smap["oy"])
    return (h - 1) - int(round((y - oy) / res)), int(round((x - ox) / res))


def _wall_dist_at(x: float, y: float, struct_dmap, smap: dict):
    rr, cc = _world_to_rc(x, y, smap)
    if not (0 <= rr < int(smap["h"]) and 0 <= cc < int(smap["w"])):
        return None
    return float(struct_dmap[rr, cc]) if struct_dmap is not None else 9.9


def _outline_leg_corners(item) -> list:
    if not isinstance(item, dict):
        return []
    out = []
    for p in (item.get("legs") or item.get("corners") or []):
        if not (isinstance(p, (list, tuple)) and len(p) >= 2):
            continue
        xy = (float(p[0]), float(p[1]))
        if all(math.hypot(xy[0] - q[0], xy[1] - q[1]) >= 0.02 for q in out):
            out.append(xy)
    return out


def extract_nonwall_lidar_hits(
    rx: float, ry: float, rth: float, lx_off: float, ly_off: float,
    ranges: list, struct_dmap, smap: dict,
) -> np.ndarray:
    """Project valid LIDAR returns to map frame, excluding hits within 0.08 m of structural walls."""
    if not ranges or smap is None:
        return np.zeros((0, 2), dtype=np.float64)
    ca, sa = math.cos(rth), math.sin(rth)
    tx, ty = rx + ca * lx_off - sa * ly_off, ry + sa * lx_off + ca * ly_off
    hits = []
    for deg, rng in enumerate(ranges):
        r = float(rng)
        if not (0.16 <= r <= 3.5 and math.isfinite(r)):
            continue
        ang = rth + math.radians(deg)
        hx, hy = tx + r * math.cos(ang), ty + r * math.sin(ang)
        wd = _wall_dist_at(hx, hy, struct_dmap, smap)
        if wd is not None and wd >= 0.08:
            hits.append((hx, hy))
    return np.array(hits, dtype=np.float64) if hits else np.zeros((0, 2), dtype=np.float64)


def _other_outline_legs(outlines: list, skip_idx: int) -> np.ndarray:
    pts = []
    for idx, item in enumerate(outlines or []):
        if idx != skip_idx:
            pts.extend(_outline_leg_corners(item))
    return np.array(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)


def _min_dist_to_arr(px: float, py: float, arr: np.ndarray) -> float:
    if arr is None or len(arr) == 0:
        return 9.9
    d2 = (arr[:, 0] - px) ** 2 + (arr[:, 1] - py) ** 2
    return math.sqrt(float(np.min(d2)))


def _score_rigid_corners(
    new_corners: list, pivot_idx: int, nonwall_hits: np.ndarray,
    other_legs_arr: np.ndarray, struct_dmap, smap: dict,
):
    for cx, cy in new_corners:
        wd = _wall_dist_at(cx, cy, struct_dmap, smap)
        if wd is None or wd < 0.035:
            return None
    prox_score = 0.0
    other_hits = 0
    distinct_other_hits = 0
    for j, (cx, cy) in enumerate(new_corners):
        if j == pivot_idx:
            continue
        dj = _min_dist_to_arr(cx, cy, nonwall_hits)
        near_other = _min_dist_to_arr(cx, cy, other_legs_arr) <= 0.07
        if dj <= 0.06:
            other_hits += 1
            distinct_other_hits += 0 if near_other else 1
        weight = 0.35 if near_other else 1.0
        prox_score += weight * max(0.0, 1.0 - dj / 0.08)
    return (prox_score, other_hits, distinct_other_hits)


def _rigid_transform_corners(corners: list, pivot_idx: int, px: float, py: float, dth_rad: float) -> list:
    p0x, p0y = corners[pivot_idx]
    ca, sa = math.cos(dth_rad), math.sin(dth_rad)
    return [(px + ca * (x - p0x) - sa * (y - p0y), py + sa * (x - p0x) + ca * (y - p0y)) for x, y in corners]


def _grid_best_pose(cx: float, cy: float, corners: list, pivot_idx: int, dxs, dys, degs, nonwall_hits, other_legs_arr, struct_dmap, smap):
    best = None
    for dx in dxs:
        for dy in dys:
            for deg in degs:
                nc = _rigid_transform_corners(corners, pivot_idx, cx + dx, cy + dy, math.radians(deg))
                sc = _score_rigid_corners(nc, pivot_idx, nonwall_hits, other_legs_arr, struct_dmap, smap)
                if sc is None:
                    continue
                key = (sc[0], sc[2], sc[1], -abs(deg), -(dx * dx + dy * dy))
                if best is None or key > best[0]:
                    best = (key, sc, nc, float(deg), float(dx), float(dy))
    return best


def _search_outline_rigid_pose(
    cx: float, cy: float, corners: list, pivot_idx: int,
    nonwall_hits: np.ndarray, other_legs_arr: np.ndarray, struct_dmap, smap: dict,
):
    coarse = _grid_best_pose(
        cx, cy, corners, pivot_idx, (-0.03, 0.0, 0.03), (-0.03, 0.0, 0.03),
        range(-36, 37, 3), nonwall_hits, other_legs_arr, struct_dmap, smap,
    )
    if coarse is None:
        return None
    _, _, _, cdeg, cdx, cdy = coarse
    dxs = (cdx - 0.015, cdx, cdx + 0.015)
    dys = (cdy - 0.015, cdy, cdy + 0.015)
    degs = tuple(cdeg + off for off in (-2, -1, 0, 1, 2))
    fine = _grid_best_pose(cx, cy, corners, pivot_idx, dxs, dys, degs, nonwall_hits, other_legs_arr, struct_dmap, smap)
    if fine is None:
        return None
    _, sc, nc, deg, _, _ = fine
    return (sc[0], sc[1], sc[2], nc, deg)


def _any_pred_leg_cleared(new_corners, pivot_idx, rx, ry, rth, lx_off, ly_off, ranges) -> bool:
    return any(
        j != pivot_idx and ray_clears_point(rx, ry, rth, lx_off, ly_off, ranges, nc[0], nc[1])
        for j, nc in enumerate(new_corners)
    )


def _compute_rigid_margin(
    prox_score, corners, new_corners, pivot_idx, rx, ry, rth, lx_off, ly_off, ranges,
    nonwall_hits, other_legs_arr, struct_dmap, smap,
) -> float:
    base_sc = _score_rigid_corners(corners, pivot_idx, nonwall_hits, other_legs_arr, struct_dmap, smap)
    base_prox = base_sc[0] if base_sc is not None else 0.0
    px, py = corners[pivot_idx]
    old_pivot_hit = lidar_hits_near_point(rx, ry, rth, lx_off, ly_off, ranges, px, py, radius_m=0.06)
    old_pivot_clr = ray_clears_point(rx, ry, rth, lx_off, ly_off, ranges, px, py)
    old_other_clr = sum(
        1 for j, oc in enumerate(corners)
        if j != pivot_idx
        and min(math.hypot(oc[0] - nc[0], oc[1] - nc[1]) for nc in new_corners) > 0.06
        and ray_clears_point(rx, ry, rth, lx_off, ly_off, ranges, oc[0], oc[1])
    )
    return (prox_score + (0.5 if old_pivot_clr else 0.0) + 0.25 * old_other_clr) - (base_prox + (0.75 if old_pivot_hit else 0.0))


def _build_rigid_result(idx, item, corners, new_corners, dyaw_deg, other_hits, margin) -> dict:
    old_cx, old_cy = sum(p[0] for p in corners) / len(corners), sum(p[1] for p in corners) / len(corners)
    new_cx, new_cy = sum(p[0] for p in new_corners) / len(new_corners), sum(p[1] for p in new_corners) / len(new_corners)
    return {
        "outline_idx": idx, "kind": str(item.get("kind") or "furniture"),
        "old_corners": list(corners), "new_corners": list(new_corners),
        "dpos_m": math.hypot(new_cx - old_cx, new_cy - old_cy), "dyaw_deg": dyaw_deg,
        "other_hits": other_hits, "total_other": len(corners) - 1, "margin": margin,
    }


def _evaluate_rigid_candidate(
    idx: int, item: dict, corners: list, pivot_idx: int, cx: float, cy: float,
    rx: float, ry: float, rth: float, lx_off: float, ly_off: float, ranges: list,
    nonwall_hits: np.ndarray, outlines: list, struct_dmap, smap: dict,
):
    other_legs_arr = _other_outline_legs(outlines, idx)
    found = _search_outline_rigid_pose(cx, cy, corners, pivot_idx, nonwall_hits, other_legs_arr, struct_dmap, smap)
    if found is None:
        return None
    prox_score, other_hits, distinct_hits, new_corners, dyaw_deg = found
    max_shift = max(math.hypot(n[0] - o[0], n[1] - o[1]) for n, o in zip(new_corners, corners))
    if (max_shift < 0.035 and abs(dyaw_deg) < 4.0) or other_hits < 1 or distinct_hits < 1:
        return None
    if _any_pred_leg_cleared(new_corners, pivot_idx, rx, ry, rth, lx_off, ly_off, ranges):
        return None
    margin = _compute_rigid_margin(
        prox_score, corners, new_corners, pivot_idx, rx, ry, rth, lx_off, ly_off, ranges,
        nonwall_hits, other_legs_arr, struct_dmap, smap,
    )
    if margin < 0.55:
        return None
    return _build_rigid_result(idx, item, corners, new_corners, dyaw_deg, other_hits, margin)


def _best_outline_fit(
    idx: int, item: dict, cx: float, cy: float, max_leg_dist_m: float,
    rx, ry, rth, lx_off, ly_off, ranges, nonwall_hits, outlines, struct_dmap, smap,
):
    corners = _outline_leg_corners(item)
    if len(corners) < 3:
        return None
    near = sorted((math.hypot(p[0] - cx, p[1] - cy), j) for j, p in enumerate(corners))
    best = None
    for dist_m, pivot_idx in near[:2]:
        if dist_m > max_leg_dist_m:
            break
        cand = _evaluate_rigid_candidate(
            idx, item, corners, pivot_idx, cx, cy,
            rx, ry, rth, lx_off, ly_off, ranges, nonwall_hits, outlines, struct_dmap, smap,
        )
        if cand is not None and (best is None or cand["margin"] > best["margin"]):
            best = cand
    return best


def fit_rigid_furniture_pose(
    cx: float, cy: float, outlines: list,
    rx: float, ry: float, rth: float, lx_off: float, ly_off: float,
    ranges: list, struct_dmap, smap: dict, max_leg_dist_m: float = 0.25,
):
    """Fit a rigid SE(2) pose to a nearby furniture outline confirmed by other legs' LIDAR returns."""
    if not outlines or smap is None or not ranges:
        return None
    nonwall_hits = extract_nonwall_lidar_hits(rx, ry, rth, lx_off, ly_off, ranges, struct_dmap, smap)
    if len(nonwall_hits) == 0:
        return None
    cands = [
        _best_outline_fit(idx, item, cx, cy, max_leg_dist_m, rx, ry, rth, lx_off, ly_off, ranges, nonwall_hits, outlines, struct_dmap, smap)
        for idx, item in enumerate(outlines)
    ]
    valid = [c for c in cands if c is not None]
    return max(valid, key=lambda c: c["margin"]) if valid else None


def filter_clearable_old_corners(
    old_corners: list, new_corners: list, outlines: list, outline_idx: int, struct_dmap, smap: dict
) -> list:
    """Drop old corners near walls, other outlines' legs, or the newly fitted corners."""
    other_legs = _other_outline_legs(outlines, outline_idx)
    keep = []
    for ox, oy in old_corners:
        wd = _wall_dist_at(ox, oy, struct_dmap, smap)
        if wd is None or wd < 0.07:
            continue
        if _min_dist_to_arr(ox, oy, other_legs) <= 0.07:
            continue
        if any(math.hypot(ox - nx, oy - ny) <= 0.06 for nx, ny in new_corners):
            continue
        keep.append((float(ox), float(oy)))
    return keep


def expand_leg_stamp_points(corners: list, res_m: float, rx: float, ry: float) -> list:
    """Expand leg centers to a small cross patch on fine grids, skipping points on the robot center."""
    offsets = ((0.0, 0.0), (res_m, 0.0), (-res_m, 0.0), (0.0, res_m), (0.0, -res_m)) if res_m <= 0.03 else ((0.0, 0.0),)
    pts = []
    for lx, ly in corners:
        for dx, dy in offsets:
            px, py = float(lx) + dx, float(ly) + dy
            if math.hypot(px - rx, py - ry) >= 0.16:
                pts.append((px, py))
    return pts


def clear_leg_patch(lo, leg_clr, pinned, struct_mask, smap: dict, leg_xy: tuple):
    """Mark a small patch around a moved furniture leg as ephemerally cleared in live-env arrays."""
    h, w = int(smap["h"]), int(smap["w"])
    res, ox, oy = float(smap["res"]), float(smap["ox"]), float(smap["oy"])
    rr, cc = (h - 1) - int(round((float(leg_xy[1]) - oy) / res)), int(round((float(leg_xy[0]) - ox) / res))
    r_px = max(1, min(2, int(round(0.035 / max(1e-4, res)))))
    for dr in range(-r_px, r_px + 1):
        for dc in range(-r_px, r_px + 1):
            nr, nc = rr + dr, cc + dc
            if 0 <= nr < h and 0 <= nc < w and not (struct_mask is not None and struct_mask[nr, nc]):
                lo[nr, nc] = min(float(lo[nr, nc]), -3.0)
                leg_clr[nr, nc] = True
                if pinned is not None and pinned.shape == (h, w):
                    pinned[nr, nc] = False


def _replace_legs_arr(legs_arr, old_corners: list, new_corners: list) -> np.ndarray:
    new_np = np.array(new_corners, dtype=np.float64)
    if legs_arr is None or len(legs_arr) == 0:
        return new_np
    keep = np.array([all(math.hypot(p[0] - oc[0], p[1] - oc[1]) > 0.03 for oc in old_corners) for p in legs_arr], dtype=bool)
    rem = legs_arr[keep]
    return np.vstack([rem, new_np]) if len(rem) else new_np


def update_session_legs_cache(cache, outline_idx: int, old_corners: list, new_corners: list):
    """Return an updated in-memory (legs_arr, outlines) copy without mutating disk files."""
    if not cache or len(cache) != 2:
        return cache
    legs_arr, outlines = cache
    if not (0 <= outline_idx < len(outlines)):
        return cache
    new_outlines = list(outlines)
    updated = dict(new_outlines[outline_idx])
    pts_list = [[float(c[0]), float(c[1])] for c in new_corners]
    updated["corners"] = pts_list
    if "legs" in updated:
        updated["legs"] = pts_list
    new_outlines[outline_idx] = updated
    return (_replace_legs_arr(legs_arr, old_corners, new_corners), new_outlines)
