# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure helpers for map_wall_features ghost-line and bump-out processing."""

import numpy as np


def _expand_side(occ_v: np.ndarray, r: int, start: int, step: int, other: int, max_t: int) -> int:
    w, p = occ_v.shape[1], start
    while 0 <= p + step < w and occ_v[r, p + step] and (abs(p - other) + 1) <= max_t:
        p += step
    return p


def expand_thick_bounds(occ_v: np.ndarray, r: int, c: int, max_t: int) -> tuple:
    lo = _expand_side(occ_v, r, c, -1, c, max_t)
    hi = _expand_side(occ_v, r, c, 1, lo, max_t)
    return lo, hi


def slit_loop_end(occ_v, ext_v, r: int, p: int, gap: int) -> bool:
    return 0 <= p < occ_v.shape[1] and gap >= 1 and bool(ext_v[r, p])


def ratio_match_count(rs: list, pred) -> float:
    return sum(1 for r in rs if pred(r)) / float(len(rs))


def ghost_rs_dense(rs: list, r0: int, r1: int, min_hits: int) -> bool:
    return len(rs) >= min_hits and (len(rs) / float(r1 - r0 + 1)) >= 0.65


def wall_dist_slice(w: int, d: int, wdir: int, alive: np.ndarray):
    if d == 0:
        return slice(0, w), slice(0, w)
    if d >= w:
        return None, None
    if wdir > 0:
        alive[:, w - d :] = False
        return slice(0, w - d), slice(d, w)
    alive[:, :d] = False
    return slice(d, w), slice(0, w - d)


def _mask_unvisited(mask: np.ndarray, vis: np.ndarray, ny: int, nx: int, h: int, w: int) -> bool:
    return 0 <= ny < h and 0 <= nx < w and bool(mask[ny, nx]) and not bool(vis[ny, nx])


def enqueue_4_mask(mask: np.ndarray, vis: np.ndarray, q, cy: int, cx: int, h: int, w: int) -> None:
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ny, nx = cy + dy, cx + dx
        if _mask_unvisited(mask, vis, ny, nx, h, w):
            vis[ny, nx] = True
            q.append((ny, nx))


def recess_depths_row(ext_v, vis_v, s0: int, s1: int, face_c: int, wdir: int, max_depth: int, dist_fn) -> np.ndarray:
    vals = []
    for r in range(s0, s1 + 1):
        d = dist_fn(ext_v, vis_v, r, face_c, wdir, max_depth)
        vals.append(-1 if d is None else d)
    return np.array(vals, dtype=np.int16)


def recess_row_flags(fill_v, trim_v, ext_v, vis_v, close_v, br: int, bc: int, wdir: int, res: float, bounds: tuple, face_fn, dist_fn, stamp_fn, trim_fn) -> bool:
    s0, s1, max_depth = bounds
    face_c = face_fn(close_v, s0, s1, br, bc, wdir)
    depths = recess_depths_row(ext_v, vis_v, s0, s1, face_c, wdir, max_depth, dist_fn)
    if not np.any(depths >= 2):
        return False
    stamp_fn(fill_v, s0, face_c, wdir, depths)
    trim_fn(trim_v, ext_v, s0, s1, face_c, bc, wdir, res)
    return True
