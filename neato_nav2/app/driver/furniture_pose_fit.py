# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Rigid SE(2) multi-leg furniture pose fitting and ephemeral leg-patch helpers."""

import math

import numpy as np


def _valid_range(rng, lo: float, hi: float):
    if rng is None:
        return None
    try:
        r = float(rng)
    except (TypeError, ValueError):
        return None
    return r if (lo <= r <= hi and math.isfinite(r)) else None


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


def _append_distinct_leg(out: list, p):
    if not (isinstance(p, (list, tuple)) and len(p) >= 2): return
    xy = (float(p[0]), float(p[1]))
    if all(math.hypot(xy[0] - q[0], xy[1] - q[1]) >= 0.02 for q in out): out.append(xy)

def _outline_leg_corners(item) -> list:
    if not isinstance(item, dict): return []
    out = []
    for p in (item.get("legs") or item.get("corners") or []): _append_distinct_leg(out, p)
    return out


def _project_nonwall_hit(tx: float, ty: float, rth: float, deg: int, rng, struct_dmap, smap: dict):
    r = _valid_range(rng, 0.16, 3.5)
    if r is None:
        return None
    ang = rth + math.radians(deg)
    hx, hy = tx + r * math.cos(ang), ty + r * math.sin(ang)
    wd = _wall_dist_at(hx, hy, struct_dmap, smap)
    return (hx, hy) if (wd is not None and wd >= 0.08) else None


def extract_nonwall_lidar_hits(
    rx: float, ry: float, rth: float, lx_off: float, ly_off: float,
    ranges: list, struct_dmap, smap: dict,
) -> np.ndarray:
    """Project valid LIDAR returns to map frame, excluding hits within 0.08 m of structural walls."""
    if not ranges or smap is None:
        return np.zeros((0, 2), dtype=np.float64)
    ca, sa = math.cos(rth), math.sin(rth)
    tx, ty = rx + ca * lx_off - sa * ly_off, ry + sa * lx_off + ca * ly_off
    hits = [h for deg, rng in enumerate(ranges) if (h := _project_nonwall_hit(tx, ty, rth, deg, rng, struct_dmap, smap)) is not None]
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


def _corners_clear_walls(new_corners: list, struct_dmap, smap: dict) -> bool:
    for cx, cy in new_corners:
        wd = _wall_dist_at(cx, cy, struct_dmap, smap)
        if wd is None or wd < 0.035: return False
    return True

def _score_rigid_corners(new_corners: list, pivot_idx: int, nonwall_hits: np.ndarray, other_legs_arr: np.ndarray, struct_dmap, smap: dict):
    if not _corners_clear_walls(new_corners, struct_dmap, smap): return None
    prox_score, other_hits, distinct_other_hits = 0.0, 0, 0
    for j, (cx, cy) in enumerate(new_corners):
        if j == pivot_idx: continue
        dj, near_other = _min_dist_to_arr(cx, cy, nonwall_hits), (_min_dist_to_arr(cx, cy, other_legs_arr) <= 0.07)
        if dj <= 0.06:
            other_hits += 1
            distinct_other_hits += 0 if near_other else 1
        prox_score += (0.35 if near_other else 1.0) * max(0.0, 1.0 - dj / 0.08)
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


def _any_pred_leg_cleared(new_corners, pivot_idx, rx, ry, rth, lx_off, ly_off, ranges, ray_clear_fn) -> bool:
    return any(
        j != pivot_idx and ray_clear_fn(rx, ry, rth, lx_off, ly_off, ranges, nc[0], nc[1])
        for j, nc in enumerate(new_corners)
    )


def _old_corner_cleared(j: int, oc, pivot_idx: int, new_corners: list, rx, ry, rth, lx_off, ly_off, ranges, ray_clear_fn) -> bool:
    return j != pivot_idx and min(math.hypot(oc[0] - nc[0], oc[1] - nc[1]) for nc in new_corners) > 0.06 and ray_clear_fn(rx, ry, rth, lx_off, ly_off, ranges, oc[0], oc[1])

def _compute_rigid_margin(
    prox_score, corners, new_corners, pivot_idx, rx, ry, rth, lx_off, ly_off, ranges,
    nonwall_hits, other_legs_arr, struct_dmap, smap, old_pivot_clr: bool,
    hit_near_fn, ray_clear_fn,
) -> float:
    base_sc = _score_rigid_corners(corners, pivot_idx, nonwall_hits, other_legs_arr, struct_dmap, smap)
    base_prox = base_sc[0] if base_sc is not None else 0.0
    px, py = corners[pivot_idx]
    old_pivot_hit = hit_near_fn(rx, ry, rth, lx_off, ly_off, ranges, px, py, radius_m=0.06)
    old_other_clr = sum(1 for j, oc in enumerate(corners) if _old_corner_cleared(j, oc, pivot_idx, new_corners, rx, ry, rth, lx_off, ly_off, ranges, ray_clear_fn))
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


def _has_sufficient_leg_hits(n_corners: int, other_hits: int, distinct_hits: int, old_pivot_clr: bool) -> bool:
    if other_hits < 1 or distinct_hits < 1:
        return False
    return (other_hits >= 2 or old_pivot_clr) if n_corners >= 4 else True


def _rigid_shift_ok(new_corners: list, corners: list, dyaw_deg: float, other_hits: int, distinct_hits: int, old_pivot_clr: bool) -> bool:
    max_shift = max(math.hypot(n[0] - o[0], n[1] - o[1]) for n, o in zip(new_corners, corners))
    if max_shift < 0.035 and abs(dyaw_deg) < 4.0:
        return False
    return _has_sufficient_leg_hits(len(corners), other_hits, distinct_hits, old_pivot_clr)


def _evaluate_rigid_candidate(
    idx: int, item: dict, corners: list, pivot_idx: int, cx: float, cy: float,
    rx: float, ry: float, rth: float, lx_off: float, ly_off: float, ranges: list,
    nonwall_hits: np.ndarray, outlines: list, struct_dmap, smap: dict,
    hit_near_fn, ray_clear_fn,
):
    other_legs_arr = _other_outline_legs(outlines, idx)
    found = _search_outline_rigid_pose(cx, cy, corners, pivot_idx, nonwall_hits, other_legs_arr, struct_dmap, smap)
    if found is None:
        return None
    prox_score, other_hits, distinct_hits, new_corners, dyaw_deg = found
    px, py = corners[pivot_idx]
    old_pivot_clr = ray_clear_fn(rx, ry, rth, lx_off, ly_off, ranges, px, py)
    if not _rigid_shift_ok(new_corners, corners, dyaw_deg, other_hits, distinct_hits, old_pivot_clr):
        return None
    if _any_pred_leg_cleared(new_corners, pivot_idx, rx, ry, rth, lx_off, ly_off, ranges, ray_clear_fn):
        return None
    margin = _compute_rigid_margin(
        prox_score, corners, new_corners, pivot_idx, rx, ry, rth, lx_off, ly_off, ranges,
        nonwall_hits, other_legs_arr, struct_dmap, smap, old_pivot_clr, hit_near_fn, ray_clear_fn,
    )
    return _build_rigid_result(idx, item, corners, new_corners, dyaw_deg, other_hits, margin) if margin >= 0.55 else None


def _better_rigid_cand(best, cand):
    return cand if (cand is not None and (best is None or cand["margin"] > best["margin"])) else best


def _best_outline_fit(
    idx: int, item: dict, cx: float, cy: float, max_leg_dist_m: float,
    rx, ry, rth, lx_off, ly_off, ranges, nonwall_hits, outlines, struct_dmap, smap,
    hit_near_fn, ray_clear_fn,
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
            hit_near_fn, ray_clear_fn,
        )
        best = _better_rigid_cand(best, cand)
    return best


def _resolve_fit_fns(hit_near_fn, ray_clear_fn) -> tuple:
    if hit_near_fn is not None and ray_clear_fn is not None:
        return hit_near_fn, ray_clear_fn
    from driver.bumper_context import lidar_hits_near_point, ray_clears_point
    return (hit_near_fn or lidar_hits_near_point), (ray_clear_fn or ray_clears_point)


def _pick_best_rigid_outline(cx, cy, outlines, max_leg_dist_m, rx, ry, rth, lx_off, ly_off, ranges, nonwall_hits, struct_dmap, smap, hn_fn, rc_fn):
    valid = [c for idx, item in enumerate(outlines) if (c := _best_outline_fit(idx, item, cx, cy, max_leg_dist_m, rx, ry, rth, lx_off, ly_off, ranges, nonwall_hits, outlines, struct_dmap, smap, hn_fn, rc_fn)) is not None]
    return max(valid, key=lambda c: c["margin"]) if valid else None

def fit_rigid_furniture_pose(
    cx: float, cy: float, outlines: list, rx: float, ry: float, rth: float, lx_off: float, ly_off: float,
    ranges: list, struct_dmap, smap: dict, max_leg_dist_m: float = 0.25, hit_near_fn=None, ray_clear_fn=None,
):
    """Fit a rigid SE(2) pose to a nearby furniture outline confirmed by other legs' LIDAR returns."""
    if not outlines or smap is None or not ranges: return None
    hn_fn, rc_fn = _resolve_fit_fns(hit_near_fn, ray_clear_fn)
    nonwall_hits = extract_nonwall_lidar_hits(rx, ry, rth, lx_off, ly_off, ranges, struct_dmap, smap)
    return None if len(nonwall_hits) == 0 else _pick_best_rigid_outline(cx, cy, outlines, max_leg_dist_m, rx, ry, rth, lx_off, ly_off, ranges, nonwall_hits, struct_dmap, smap, hn_fn, rc_fn)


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
    """Expand leg centers to a small cross patch on fine grids, skipping points inside the robot footprint."""
    offsets = ((0.0, 0.0), (res_m, 0.0), (-res_m, 0.0), (0.0, res_m), (0.0, -res_m)) if res_m <= 0.03 else ((0.0, 0.0),)
    pts = []
    for lx, ly in corners:
        for dx, dy in offsets:
            px, py = float(lx) + dx, float(ly) + dy
            if math.hypot(px - rx, py - ry) >= 0.16:
                pts.append((px, py))
    return pts


def _clear_single_leg_cell(lo, leg_clr, pinned, struct_mask, h: int, w: int, nr: int, nc: int):
    if not (0 <= nr < h and 0 <= nc < w) or (struct_mask is not None and struct_mask[nr, nc]): return
    lo[nr, nc], leg_clr[nr, nc] = min(float(lo[nr, nc]), -3.0), True
    if pinned is not None and pinned.shape == (h, w): pinned[nr, nc] = False

def clear_leg_patch(lo, leg_clr, pinned, struct_mask, smap: dict, leg_xy: tuple):
    """Mark a small patch around a moved furniture leg as ephemerally cleared in live-env arrays."""
    h, w, res, ox, oy = int(smap["h"]), int(smap["w"]), float(smap["res"]), float(smap["ox"]), float(smap["oy"])
    rr, cc = (h - 1) - int(round((float(leg_xy[1]) - oy) / res)), int(round((float(leg_xy[0]) - ox) / res))
    r_px = max(1, min(2, int(round(0.035 / max(1e-4, res)))))
    for dr in range(-r_px, r_px + 1):
        for dc in range(-r_px, r_px + 1): _clear_single_leg_cell(lo, leg_clr, pinned, struct_mask, h, w, rr + dr, cc + dc)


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
