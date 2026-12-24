# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat CC<=5 zero-nesting helpers extracted from map_cleaner."""

from collections import deque
import math

import numpy as np

from grid_ops import _ndi
from map_clean_helpers import border_coords, drop_wedge_pts, morph_cross_np, morph_disk_np, wedge_lens_ok


def _morph_ndi(mask: np.ndarray, r: int, cross: bool, dilate_op: bool) -> np.ndarray:
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    st = (np.abs(xx) + np.abs(yy) <= r) if cross else (xx * xx + yy * yy <= r * r)
    return _ndi.binary_dilation(mask, structure=st, border_value=0) if dilate_op else _ndi.binary_erosion(mask, structure=st, border_value=1)


def _morph_py(mask: np.ndarray, r: int, cross: bool, dilate_op: bool) -> np.ndarray:
    return morph_cross_np(mask, r, not dilate_op, dilate_op) if cross else morph_disk_np(mask, r, not dilate_op, dilate_op)


def morph_mask(mask: np.ndarray, radius: int, cross: bool, dilate_op: bool) -> np.ndarray:
    r = int(radius)
    if r <= 0:
        return mask.copy()
    return _morph_py(mask, r, cross, dilate_op) if _ndi is None else _morph_ndi(mask, r, cross, dilate_op)


def is_diagonal_edge(ax: float, ay: float, bx: float, by: float) -> bool:
    ang = abs(math.degrees(math.atan2(by - ay, bx - ax))) % 90.0
    return min(ang, 90.0 - ang) >= 14.0


def _wedge_base_diag_ok(p_prev, t1, t2, p_next, resolution: float) -> bool:
    base_w = math.hypot(p_next[0] - p_prev[0], p_next[1] - p_prev[1]) * resolution
    return base_w <= 0.65 and (is_diagonal_edge(p_prev[0], p_prev[1], t1[0], t1[1]) or is_diagonal_edge(t2[0], t2[1], p_next[0], p_next[1]))


def wedge_vec_ok(p_prev, t1, t2, p_next, resolution: float) -> bool:
    v1x, v1y, v2x, v2y = p_prev[0] - t1[0], p_prev[1] - t1[1], p_next[0] - t2[0], p_next[1] - t2[1]
    l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
    if not wedge_lens_ok(l1, l2, resolution) or (-v1x) * v2y - (-v1y) * v2x >= 0:
        return False
    cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
    return math.degrees(math.acos(cos_a)) <= 62.0 and _wedge_base_diag_ok(p_prev, t1, t2, p_next, resolution)


def find_wedge_for_span(pts: list, tip_span: int, resolution: float, check_fn):
    i, wg = 0, None
    while wg is None and i < len(pts):
        wg = check_fn(pts, i, tip_span, resolution)
        i += 1
    return (wg, drop_wedge_pts(pts, i - 1, tip_span)) if wg is not None else (None, pts)


def maybe_enqueue_obs(group_obs: np.ndarray, vis: np.ndarray, q: deque, ny: int, nx: int):
    if group_obs[ny, nx] and not vis[ny, nx]:
        vis[ny, nx] = True
        q.append((ny, nx))


def _bfs_border_if_needed(not_free: np.ndarray, ext: np.ndarray, y: int, x: int, bfs_fn):
    if not_free[y, x] and not ext[y, x]:
        bfs_fn(not_free, ext, y, x)


def flood_exterior_mask(main_free: np.ndarray, bfs_fn) -> np.ndarray:
    h, w = main_free.shape
    ext, not_free = np.zeros((h, w), dtype=bool), ~main_free
    for y, x in border_coords(h, w):
        _bfs_border_if_needed(not_free, ext, y, x, bfs_fn)
    return ext


def comp_if_unvisited(free: np.ndarray, vis: np.ndarray, y0: int, x0: int, bfs_fn) -> list:
    return [] if vis[y0, x0] else bfs_fn(free, vis, y0, x0)


def largest_free_comp(free: np.ndarray, bfs_fn) -> np.ndarray:
    h, w = free.shape
    vis, rs_cs = np.zeros((h, w), dtype=bool), np.nonzero(free)
    comps = [comp_if_unvisited(free, vis, y0, x0, bfs_fn) for y0, x0 in zip(rs_cs[0].tolist(), rs_cs[1].tolist())]
    best_comp = max(comps, key=len, default=[])
    main_free = np.zeros((h, w), dtype=bool)
    if best_comp:
        by, bx = zip(*best_comp)
        main_free[list(by), list(bx)] = True
    return main_free
