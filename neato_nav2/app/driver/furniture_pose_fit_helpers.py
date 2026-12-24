# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat zero-nesting helpers for driver.furniture_pose_fit (CC<=5, NEST_PEN=0)."""

import math


def valid_corner_tuple(p) -> bool:
    return isinstance(p, (list, tuple)) and len(p) >= 2


def extend_other_legs(pts: list, idx: int, skip_idx: int, item, corners_fn) -> None:
    if idx != skip_idx:
        pts.extend(corners_fn(item))


def _distinct_hit(hit: int, near_other: bool) -> int:
    if not hit:
        return 0
    return 0 if near_other else 1


def score_one_rigid_corner(cx: float, cy: float, nonwall_hits, other_legs_arr, dist_fn) -> tuple:
    dj = dist_fn(cx, cy, nonwall_hits)
    near_other = dist_fn(cx, cy, other_legs_arr) <= 0.07
    hit = 1 if dj <= 0.06 else 0
    wt = 0.35 if near_other else 1.0
    return wt * max(0.0, 1.0 - dj / 0.08), hit, _distinct_hit(hit, near_other)


def eval_grid_pose_key(corners: list, pivot_idx: int, cx: float, cy: float, dx: float, dy: float, deg: float, nonwall_hits, other_legs_arr, struct_dmap, smap: dict, tf_fn, score_fn):
    nc = tf_fn(corners, pivot_idx, cx + dx, cy + dy, math.radians(deg))
    sc = score_fn(nc, pivot_idx, nonwall_hits, other_legs_arr, struct_dmap, smap)
    if sc is None:
        return None
    key = (sc[0], sc[2], sc[1], -abs(deg), -(dx * dx + dy * dy))
    return (key, sc, nc, float(deg), float(dx), float(dy))


def update_best_pose(best, cand):
    if cand is not None and (best is None or cand[0] > best[0]):
        return cand
    return best


def corners_for_dxs(best, cx: float, cy: float, corners: list, pivot_idx: int, dx: float, dy: float, degs, nonwall_hits, other_legs_arr, struct_dmap, smap: dict, tf_fn, score_fn):
    for deg in degs:
        best = update_best_pose(best, eval_grid_pose_key(corners, pivot_idx, cx, cy, dx, dy, deg, nonwall_hits, other_legs_arr, struct_dmap, smap, tf_fn, score_fn))
    return best


def corners_for_dx(best, cx: float, cy: float, corners: list, pivot_idx: int, dx: float, dys, degs, nonwall_hits, other_legs_arr, struct_dmap, smap: dict, tf_fn, score_fn):
    for dy in dys:
        best = corners_for_dxs(best, cx, cy, corners, pivot_idx, dx, dy, degs, nonwall_hits, other_legs_arr, struct_dmap, smap, tf_fn, score_fn)
    return best


def keep_clearable_old_pt(ox: float, oy: float, new_corners: list, other_legs, struct_dmap, smap: dict, wd_fn, dist_fn) -> bool:
    wd = wd_fn(ox, oy, struct_dmap, smap)
    if wd is None or wd < 0.07 or dist_fn(ox, oy, other_legs) <= 0.07:
        return False
    return not any(math.hypot(ox - nx, oy - ny) <= 0.06 for nx, ny in new_corners)


def append_stamp_pt_if_far(pts: list, lx: float, ly: float, dx: float, dy: float, rx: float, ry: float) -> None:
    px, py = float(lx) + dx, float(ly) + dy
    if math.hypot(px - rx, py - ry) >= 0.16:
        pts.append((px, py))


def clear_leg_row(lo, leg_clr, pinned, struct_mask, h: int, w: int, nr: int, cc: int, r_px: int, cell_fn) -> None:
    for dc in range(-r_px, r_px + 1):
        cell_fn(lo, leg_clr, pinned, struct_mask, h, w, nr, cc + dc)


def cell_in_bounds_free(nr: int, nc: int, h: int, w: int, struct_mask) -> bool:
    return 0 <= nr < h and 0 <= nc < w and not (struct_mask is not None and struct_mask[nr, nc])


def unpin_if_sized(pinned, nr: int, nc: int, h: int, w: int) -> None:
    if pinned is not None and pinned.shape == (h, w):
        pinned[nr, nc] = False


def has_mean_pts(corners: list) -> tuple:
    n = len(corners)
    return sum(p[0] for p in corners) / n, sum(p[1] for p in corners) / n


def outline_far_from_old(p, old_corners: list) -> bool:
    return all(math.hypot(p[0] - oc[0], p[1] - oc[1]) > 0.03 for oc in old_corners)


def valid_cache_pair(cache, outline_idx: int) -> bool:
    return bool(cache and len(cache) == 2 and 0 <= outline_idx < len(cache[1]))
