# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure zero-nesting helpers for map_wall_features ghost-line and bump-out processing."""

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


def _try_enqueue(mask: np.ndarray, vis: np.ndarray, q, ny: int, nx: int, h: int, w: int) -> None:
    if _mask_unvisited(mask, vis, ny, nx, h, w):
        vis[ny, nx] = True
        q.append((ny, nx))


def enqueue_4_mask(mask: np.ndarray, vis: np.ndarray, q, cy: int, cx: int, h: int, w: int) -> None:
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        _try_enqueue(mask, vis, q, cy + dy, cx + dx, h, w)


def recess_depths_row(ext_v, vis_v, s0: int, s1: int, face_c: int, wdir: int, max_depth: int, dist_fn) -> np.ndarray:
    return np.array([-1 if d is None else d for d in (dist_fn(ext_v, vis_v, r, face_c, wdir, max_depth) for r in range(s0, s1 + 1))], dtype=np.int16)


def recess_row_flags(fill_v, trim_v, ext_v, vis_v, close_v, br: int, bc: int, wdir: int, res: float, bounds: tuple, face_fn, dist_fn, stamp_fn, trim_fn) -> bool:
    s0, s1, max_depth = bounds
    face_c = face_fn(close_v, s0, s1, br, bc, wdir)
    depths = recess_depths_row(ext_v, vis_v, s0, s1, face_c, wdir, max_depth, dist_fn)
    if not np.any(depths >= 2):
        return False
    stamp_fn(fill_v, s0, face_c, wdir, depths)
    trim_fn(trim_v, ext_v, s0, s1, face_c, bc, wdir, res)
    return True


def step_1d_run(runs: list, state: list, v: int, max_gap: int, break_pred=None) -> None:
    s, prev = state[0], state[1]
    if v - prev - 1 > max_gap or (break_pred is not None and break_pred(prev, v)):
        runs.append((s, prev))
        state[0] = v
    state[1] = v


def mark_ghost_col_runs(out: np.ndarray, occ_v, free_v, ext_v, vis_v, c: int, bridge: int, min_len: int, params: tuple, min_hits: int, runs_fn, ok_fn) -> None:
    for r0, r1 in runs_fn(occ_v[:, c], bridge):
        _mark_ghost_run(out, occ_v, free_v, ext_v, vis_v, r0, r1, c, min_len, params, min_hits, ok_fn)


def _mark_ghost_run(out: np.ndarray, occ_v, free_v, ext_v, vis_v, r0: int, r1: int, c: int, min_len: int, params: tuple, min_hits: int, ok_fn) -> None:
    if (r1 - r0 + 1) < min_len:
        return
    hit = ok_fn(occ_v, free_v, ext_v, vis_v, r0, r1, c, -1, params, min_hits) or ok_fn(occ_v, free_v, ext_v, vis_v, r0, r1, c, 1, params, min_hits)
    for rr in hit:
        out[rr, c] = True


def apply_wall_dist_step(dist: np.ndarray, alive: np.ndarray, ext_v, vis_v, d: int, w: int, wdir: int) -> bool:
    dst, src = wall_dist_slice(w, d, wdir, alive)
    if dst is None:
        return False
    if vis_v is not None:
        alive[:, dst] &= ~vis_v[:, src]
    hit = alive[:, dst] & ext_v[:, src]
    dist[:, dst][hit] = d
    alive[:, dst][hit] = False
    return True


def stamp_recess_row(fill_v, g0: int, off: int, c: int, wdir: int, d_raw: int) -> None:
    if d_raw < 2:
        return
    w = fill_v.shape[1]
    a, b = (c, c + d_raw) if wdir > 0 else (c - d_raw + 1, c + 1)
    fill_v[g0 + off, max(0, a) : min(w, b)] = True


def step_contig_run(run_state: list, v: bool, min_run: int) -> bool:
    run_state[0] = (run_state[0] + 1) if v else 0
    return run_state[0] >= min_run


def bridge_specular_run(fill_v, anchor_v, free_v, dist_col, vis_v, band, active, r0: int, r1: int, c: int, wdir: int, params: tuple, dense_fn, extend_fn, fill_fn) -> None:
    max_gap, min_span, min_hits, touch_px = params
    if not dense_fn(active, r0, r1, min_span, min_hits):
        return
    ext_span = extend_fn(band, dist_col, r0, r1, max_gap, touch_px)
    if ext_span is not None:
        fill_fn(fill_v, anchor_v, free_v, dist_col, vis_v, ext_span[0], ext_span[1], c, wdir)


def try_bumper_comp(mask: np.ndarray, vis: np.ndarray, y0: int, x0: int, comps: list, bfs_fn) -> None:
    if not vis[y0, x0]:
        comps.append(bfs_fn(mask, vis, y0, x0))


def trim_overhang_if_open(trim_v, ext_v, r: int, s0: int, s1: int, face_c: int, wdir: int, c_room: int, max_trim: int, trim_row_fn) -> None:
    if not ext_v[r, c_room]:
        trim_row_fn(trim_v, ext_v, r, s0, s1, face_c, wdir, max_trim)


def try_square_axis(fill_mask, trim_mask, ext, vis, close_anchor, my: int, mx: int, horiz: bool, wdir: int, res: float, axis_fn, sq_fn) -> bool:
    vv = axis_fn(vis, horiz) if vis is not None else None
    cv = axis_fn(close_anchor, horiz) if close_anchor is not None else None
    r0, c0 = (mx, my) if horiz else (my, mx)
    return sq_fn(axis_fn(fill_mask, horiz), axis_fn(trim_mask, horiz), axis_fn(ext, horiz), vv, cv, r0, c0, wdir, res)


def specular_valid_col(anchor_v, c: int, w: int) -> bool:
    return 1 <= c < w - 1 and int(np.count_nonzero(anchor_v[:, c])) >= 2


def solid_return_at(occ_v: np.ndarray, ext_v: np.ndarray, rr: int, c: int, wdir: int, d: int):
    p = c + wdir * d
    if not (0 <= p < occ_v.shape[1]):
        return False
    if not ext_v[rr, p]:
        return None
    a, b = (c, p + 1) if wdir > 0 else (p, c + 1)
    return (int(np.count_nonzero(occ_v[rr, a:b])) / float(b - a)) >= 0.75


def slit_step_state(occ_v, ext_v, vis_v, r: int, p: int, gap: int, blocked_fn):
    if ext_v[r, p]:
        return gap >= 1
    return False if blocked_fn(occ_v, vis_v, r, p) else None
