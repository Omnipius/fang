# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""General geometric wall-feature cleanup: ghost lines, specular fronts, and bumper-anchored bump-outs."""

from collections import deque

import numpy as np

from map_clean_helpers import bumpout_face_hits, is_overhang_cell_isolated
from map_wall_helpers import (
    apply_wall_dist_step, bridge_specular_run, enqueue_4_mask, expand_thick_bounds,
    ghost_rs_dense, mark_ghost_col_runs, ratio_match_count, recess_row_flags,
    slit_loop_end, slit_step_state, solid_return_at, stamp_recess_row, step_1d_run,
    step_contig_run, trim_overhang_if_open, try_bumper_comp, try_square_axis,
)


def _axis_view(arr: np.ndarray, horizontal: bool) -> np.ndarray:
    return arr.T if horizontal else arr


def _find_1d_runs(sig: np.ndarray, max_gap: int) -> list:
    idx = np.nonzero(sig)[0]
    if idx.size == 0:
        return []
    runs, state = [], [int(idx[0]), int(idx[0])]
    for v in idx[1:].tolist():
        step_1d_run(runs, state, v, max_gap)
    runs.append((state[0], state[1]))
    return runs


def _find_1d_runs_bounded(sig: np.ndarray, valid_bg: np.ndarray, max_gap: int) -> list:
    idx = np.nonzero(sig)[0]
    if idx.size == 0:
        return []
    runs, state = [], [int(idx[0]), int(idx[0])]
    pred = lambda prev, v: not bool(np.all(valid_bg[prev + 1 : v]))
    for v in idx[1:].tolist():
        step_1d_run(runs, state, v, max_gap, break_pred=pred)
    runs.append((state[0], state[1]))
    return runs


def _thick_at(occ_v: np.ndarray, r: int, c: int, max_t: int) -> bool:
    lo, hi = expand_thick_bounds(occ_v, r, c, max_t)
    return (hi - lo + 1) <= max_t


def _is_inb_occ(occ_v: np.ndarray, r: int, p: int) -> bool:
    return 0 <= p < occ_v.shape[1] and bool(occ_v[r, p])


def _skip_occ_run(occ_v: np.ndarray, r: int, c: int, wdir: int, max_gap: int):
    p = c + wdir
    while _is_inb_occ(occ_v, r, p) and abs(p - c) < max_gap:
        p += wdir
    return None if _is_inb_occ(occ_v, r, p) else p


def _slit_cell_blocked(occ_v, vis_v, r: int, p: int) -> bool:
    return bool(occ_v[r, p]) or (vis_v is not None and bool(vis_v[r, p]))


def _scan_slit_gap(occ_v, ext_v, vis_v, r: int, p: int, wdir: int, max_gap: int):
    w, gap, res = occ_v.shape[1], 0, None
    while 0 <= p < w and gap < max_gap and res is None:
        res = slit_step_state(occ_v, ext_v, vis_v, r, p, gap, _slit_cell_blocked)
        gap, p = gap + 1, p + wdir
    return slit_loop_end(occ_v, ext_v, r, p, gap) if res is None else res


def _has_narrow_wall_slit(occ_v, ext_v, vis_v, r: int, c: int, wdir: int, max_gap: int) -> bool:
    p = _skip_occ_run(occ_v, r, c, wdir, max_gap)
    return False if p is None else _scan_slit_gap(occ_v, ext_v, vis_v, r, p, wdir, max_gap)


def _has_open_room_side(free_v, r: int, c: int, rdir: int, need_px: int) -> bool:
    w = free_v.shape[1]
    lo, hi = c + rdir, c + rdir * need_px
    if not (0 <= lo < w and 0 <= hi < w):
        return False
    a, b = (lo, hi + 1) if rdir > 0 else (hi, lo + 1)
    return bool(np.all(free_v[r, a:b]))


def _row_is_solid_return(occ_v: np.ndarray, ext_v: np.ndarray, rr: int, c: int, wdir: int, max_gap: int) -> bool:
    d, res = 2, None
    while d <= max_gap and res is None:
        res, d = solid_return_at(occ_v, ext_v, rr, c, wdir, d), d + 1
    return bool(res)


def _end_row_has_return(occ_v, ext_v, rr: int, c: int, wdir: int, max_gap: int) -> bool:
    return 0 <= rr < occ_v.shape[0] and _row_is_solid_return(occ_v, ext_v, rr, c, wdir, max_gap)


def _end_has_return(occ_v, ext_v, r_end: int, c: int, wdir: int, max_gap: int) -> bool:
    return any(_end_row_has_return(occ_v, ext_v, r_end + dr, c, wdir, max_gap) for dr in (-2, -1, 0, 1, 2))


def _has_wide_return_end(occ_v, ext_v, r0: int, r1: int, c: int, wdir: int, max_gap: int) -> bool:
    """Require solid return walls at BOTH ends so single-corner ghost lines are still pruned."""
    return _end_has_return(occ_v, ext_v, r0, c, wdir, max_gap) and _end_has_return(occ_v, ext_v, r1, c, wdir, max_gap)


def _ghost_run_scores(occ_v, free_v, ext_v, vis_v, rs: list, c: int, wdir: int, params: tuple) -> tuple:
    max_t, max_gap, need_room = params
    thin = ratio_match_count(rs, lambda r: _thick_at(occ_v, r, c, max_t))
    slit_rs = list(filter(lambda r: _has_narrow_wall_slit(occ_v, ext_v, vis_v, r, c, wdir, max_gap), rs))
    room = ratio_match_count(rs, lambda r: _has_open_room_side(free_v, r, c, -wdir, need_room))
    return thin, slit_rs, room


def _ghost_thresh_ok(thin: float, slit_rs: list, n_rs: int, room: float) -> bool:
    return thin >= 0.68 and (len(slit_rs) / float(n_rs)) >= 0.80 and room >= 0.75


def _ghost_run_ok(occ_v, free_v, ext_v, vis_v, r0: int, r1: int, c: int, wdir: int, params: tuple, min_hits: int) -> list:
    rs = list(filter(lambda r: bool(occ_v[r, c]), range(r0, r1 + 1)))
    if not ghost_rs_dense(rs, r0, r1, min_hits) or _has_wide_return_end(occ_v, ext_v, r0, r1, c, wdir, params[1]):
        return []
    thin, slit_rs, room = _ghost_run_scores(occ_v, free_v, ext_v, vis_v, rs, c, wdir, params)
    return slit_rs if _ghost_thresh_ok(thin, slit_rs, len(rs), room) else []


def _prune_ghost_axis(occ_v, free_v, ext_v, vis_v, res: float) -> np.ndarray:
    out = np.zeros_like(occ_v, dtype=bool)
    min_len, min_hits, bridge = max(4, int(round(0.14 / res))), max(4, int(round(0.10 / res))), max(2, int(round(0.06 / res)))
    params = (max(1, int(round(0.025 / res))), max(2, int(round(0.08 / res))), max(2, int(round(0.06 / res))))
    for c in range(1, occ_v.shape[1] - 1):
        mark_ghost_col_runs(out, occ_v, free_v, ext_v, vis_v, c, bridge, min_len, params, min_hits, _find_1d_runs, _ghost_run_ok)
    return out


def prune_wall_ghost_lines(raw_occ: np.ndarray, main_free: np.ndarray, ext: np.ndarray, res: float, visited_mask=None) -> np.ndarray:
    """Detect thin wall-parallel ghost lines separated from a solid wall by a narrow unvisited slit."""
    r = max(0.01, float(res))
    vis = visited_mask if (visited_mask is not None and visited_mask.shape == raw_occ.shape) else None
    g_v = _prune_ghost_axis(raw_occ, main_free, ext, vis, r)
    vis_t = _axis_view(vis, True) if vis is not None else None
    g_h = _prune_ghost_axis(_axis_view(raw_occ, True), _axis_view(main_free, True), _axis_view(ext, True), vis_t, r).T
    return g_v | g_h


def _compute_wall_dist_2d(ext_v: np.ndarray, vis_v, wdir: int, max_depth: int) -> np.ndarray:
    """Vectorized distance (0..max_depth, or -1) to ext_v along wdir; checks vis_v before ext_v."""
    h, w = ext_v.shape
    dist, alive, d, ok = np.full((h, w), -1, dtype=np.int16), np.ones((h, w), dtype=bool), 0, True
    while d <= max_depth and ok:
        ok, d = apply_wall_dist_step(dist, alive, ext_v, vis_v, d, w, wdir), d + 1
    return dist


def _wall_dist_step(ext_v, vis_v, r: int, p: int, d: int):
    if not (0 <= p < ext_v.shape[1]) or (vis_v is not None and vis_v[r, p]):
        return -1
    return d if ext_v[r, p] else None


def _wall_dist_at(ext_v, vis_v, r: int, c: int, wdir: int, max_depth: int):
    d, res = 0, None
    while d <= max_depth and res is None:
        res, d = _wall_dist_step(ext_v, vis_v, r, c + wdir * d, d), d + 1
    return None if (res is None or res < 0) else res


def _stamp_recess_rows(fill_v, g0: int, c: int, wdir: int, depths: np.ndarray):
    for off, d_raw in enumerate(depths.tolist()):
        stamp_recess_row(fill_v, g0, off, c, wdir, d_raw)


def _has_contiguous_run(mask: np.ndarray, min_run: int) -> bool:
    state = [0]
    return any(step_contig_run(state, v, min_run) for v in mask.tolist())


def _deep_hits_dense(anchor_col: np.ndarray, deep: np.ndarray, n_deep: int) -> bool:
    hits = anchor_col & deep
    n_hits = int(np.count_nonzero(hits))
    return (n_hits >= 4 and (n_hits / float(n_deep)) >= 0.25) or _has_contiguous_run(hits, 3)


def _wall_hits_bracket_deep(anchor_col: np.ndarray, depths: np.ndarray, deep: np.ndarray) -> bool:
    deep_idx = np.nonzero(deep)[0]
    d0, d1 = int(deep_idx[0]), int(deep_idx[-1])
    wall_hits = anchor_col & (depths >= 0) & (depths <= 1)
    return int(np.count_nonzero(wall_hits[:d0])) >= 4 and int(np.count_nonzero(wall_hits[d1 + 1 :])) >= 4


def _has_dense_deep_hits(anchor_col: np.ndarray, depths: np.ndarray) -> bool:
    deep = depths >= 2
    n_deep = int(np.count_nonzero(deep))
    if n_deep == 0:
        return False
    return _deep_hits_dense(anchor_col, deep, n_deep) or _wall_hits_bracket_deep(anchor_col, depths, deep)


def _gap_room_ok(free_v, dist_col: np.ndarray, g0: int, g1: int, c: int, wdir: int) -> bool:
    rc, n = c - wdir, float(g1 - g0 + 1)
    room_ok = int(np.count_nonzero(free_v[g0 : g1 + 1, rc])) if 0 <= rc < free_v.shape[1] else 0
    return (room_ok / n) >= 0.70 and (int(np.count_nonzero(dist_col[g0 : g1 + 1] >= 0)) / n) >= 0.85


def _fill_gap_vis_clear(vis_v, g0: int, g1: int, c: int) -> bool:
    return vis_v is None or not bool(np.any(vis_v[g0 : g1 + 1, c]))


def _fill_gap_if_valid(fill_v, anchor_v, free_v, dist_col: np.ndarray, vis_v, g0: int, g1: int, c: int, wdir: int) -> bool:
    if not _fill_gap_vis_clear(vis_v, g0, g1, c):
        return False
    depths, acol = dist_col[g0 : g1 + 1], anchor_v[g0 : g1 + 1, c]
    if int(np.count_nonzero(acol)) < 2 or not _has_dense_deep_hits(acol, depths):
        return False
    if not _gap_room_ok(free_v, dist_col, g0, g1, c, wdir):
        return False
    _stamp_recess_rows(fill_v, g0, c, wdir, depths)
    return True


def _specular_run_dense(active: np.ndarray, r0: int, r1: int, min_span: int, min_hits: int) -> bool:
    span = r1 - r0 + 1
    if span < min_span:
        return False
    hits = int(np.count_nonzero(active[r0 : r1 + 1]))
    return hits >= min_hits and (hits / float(span)) >= 0.22


def _contact_at(band: np.ndarray, dist_col: np.ndarray, rr: int, touch_px: int):
    if not (0 <= rr < band.shape[0]) or dist_col[rr] < 0:
        return -1
    return rr if (band[rr] and 0 <= dist_col[rr] <= touch_px) else None


def _step_to_contact(band: np.ndarray, dist_col: np.ndarray, start: int, step: int, max_gap: int, touch_px: int):
    k, res = 1, None
    while k <= max_gap and res is None:
        res, k = _contact_at(band, dist_col, start + step * k, touch_px), k + 1
    return None if (res is None or res < 0) else res


def _pick_contact_span(r0: int, r1: int, er0, er1):
    if er0 is None and er1 is None:
        return None
    return (r0 if er0 is None else er0), (r1 if er1 is None else er1)


def _extend_to_ext_contact(band: np.ndarray, dist_col: np.ndarray, r0: int, r1: int, max_gap: int, touch_px: int):
    seg_d = dist_col[r0 : r1 + 1]
    if bool(np.any((seg_d >= 0) & (seg_d <= touch_px))):
        return r0, r1
    er0 = _step_to_contact(band, dist_col, r0, -1, max_gap, touch_px)
    er1 = _step_to_contact(band, dist_col, r1, 1, max_gap, touch_px)
    return _pick_contact_span(r0, r1, er0, er1)


def _bridge_specular_col(fill_v, anchor_v, free_v, dist_col, vis_v, c: int, wdir: int, params: tuple):
    rc = c - wdir
    band = np.any(anchor_v[:, max(0, c - 1) : min(anchor_v.shape[1], c + 2)], axis=1)
    has_bg = dist_col >= 0
    active = (anchor_v[:, c] | (band & (dist_col >= 2))) & free_v[:, rc] & has_bg
    for r0, r1 in _find_1d_runs_bounded(active, has_bg, params[0]):
        bridge_specular_run(fill_v, anchor_v, free_v, dist_col, vis_v, band, active, r0, r1, c, wdir, params, _specular_run_dense, _extend_to_ext_contact, _fill_gap_if_valid)


def _bridge_specular_dir(fill_v, anchor_v, free_v, ext_v, vis_v, hit_cols: list, wdir: int, max_depth: int, params: tuple) -> None:
    dist_2d = _compute_wall_dist_2d(ext_v, vis_v, wdir, max_depth)
    for c in hit_cols:
        _bridge_specular_col(fill_v, anchor_v, free_v, dist_2d[:, c], vis_v, c, wdir, params)


def _bridge_specular_axis(fill_v, anchor_v, free_v, ext_v, vis_v, res: float):
    w = anchor_v.shape[1]
    max_depth = max(3, int(round(0.25 / res)))
    params = (max(4, int(round(0.55 / res))), max(4, int(round(0.20 / res))), max(5, int(round(0.10 / res))), 1)
    hit_cols = np.nonzero(np.count_nonzero(anchor_v, axis=0) >= 2)[0]
    cols = hit_cols[(hit_cols >= 1) & (hit_cols < w - 1)].tolist()
    if not cols:
        return
    _bridge_specular_dir(fill_v, anchor_v, free_v, ext_v, vis_v, cols, -1, max_depth, params)
    _bridge_specular_dir(fill_v, anchor_v, free_v, ext_v, vis_v, cols, 1, max_depth, params)


def _bfs_bumper_comp(mask: np.ndarray, vis: np.ndarray, y0: int, x0: int) -> list:
    h, w = mask.shape
    q, pts = deque([(y0, x0)]), []
    vis[y0, x0] = True
    while q:
        cy, cx = q.popleft()
        pts.append((cy, cx))
        enqueue_4_mask(mask, vis, q, cy, cx, h, w)
    return pts


def _bumper_components(mask: np.ndarray) -> list:
    vis, comps = np.zeros(mask.shape, dtype=bool), []
    rs, cs = np.nonzero(mask)
    for y0, x0 in zip(rs.tolist(), cs.tolist()):
        try_bumper_comp(mask, vis, y0, x0, comps, _bfs_bumper_comp)
    return comps


def _step_bumpout_ok(ext_v, vis_v, rn: int, c: int, wdir: int, max_depth: int) -> bool:
    return 0 <= rn < ext_v.shape[0] and _wall_dist_at(ext_v, vis_v, rn, c, wdir, max_depth) is not None


def _step_bumpout_r(ext_v, vis_v, r: int, step: int, c: int, wdir: int, max_depth: int) -> tuple:
    rn = r + step
    return (rn, True) if _step_bumpout_ok(ext_v, vis_v, rn, c, wdir, max_depth) else (r, False)


def _walk_bumpout_side(ext_v, vis_v, r_start: int, step: int, c: int, wdir: int, max_depth: int, max_len: int) -> int:
    r, k, ok = r_start, 0, True
    while k < max_len and ok:
        r, ok = _step_bumpout_r(ext_v, vis_v, r, step, c, wdir, max_depth)
        k += 1
    return r


def _retreat_step(ext_v, rr: int, c: int, wdir: int, min_ret: int):
    h, w = ext_v.shape
    if not (0 <= rr < h):
        return False
    return True if not any(0 <= c + wdir * d < w and ext_v[rr, c + wdir * d] for d in range(0, min_ret)) else None


def _retreats_deeper(ext_v, r_end: int, step: int, c: int, wdir: int, win: int, min_ret: int) -> bool:
    k, res = 1, None
    while k <= win and res is None:
        res, k = _retreat_step(ext_v, r_end + step * k, c, wdir, min_ret), k + 1
    return bool(res)


def _bumpout_bounds(ext_v, vis_v, br: int, bc: int, wdir: int, res: float):
    w, max_depth = ext_v.shape[1], max(3, int(round(0.25 / res)))
    if _wall_dist_at(ext_v, vis_v, br, bc, wdir, max_depth) is None:
        return None
    max_len, tol = max(10, int(round(1.40 / res))), max(1, int(round(0.04 / res)))
    r_lo = _walk_bumpout_side(ext_v, vis_v, br, -1, bc, wdir, max_depth, max_len)
    r_hi = _walk_bumpout_side(ext_v, vis_v, br, 1, bc, wdir, max_depth, max_len)
    c0, c1 = max(0, bc - tol), min(w, bc + tol + 1)
    hits = list(filter(lambda r: bool(np.any(ext_v[r, c0:c1])), range(r_lo, r_hi + 1)))
    if len(hits) < max(2, int(round(0.06 / res))):
        return None
    return min(min(hits), br), max(max(hits), br), max_depth


def _pick_bumpout_face_c(close_v, s0: int, s1: int, br: int, bc: int, wdir: int) -> int:
    """Snap a bumper-anchored bump-out to the close-range corner leg hit near the bumper tap."""
    hits = bumpout_face_hits(close_v, s0, s1, br, bc, wdir) if close_v is not None else []
    if not hits:
        return bc
    return max(hits) if wdir < 0 else min(hits)


def _trim_overhang_cell(trim_v, ext_v, s0: int, s1: int, r: int, c: int, h_v: int, w_v: int) -> None:
    if is_overhang_cell_isolated(ext_v, s0, s1, r, c, h_v, w_v):
        trim_v[r, c] = True


def _trim_overhang_row(trim_v, ext_v, r: int, s0: int, s1: int, face_c: int, wdir: int, max_trim: int):
    h_v, w_v = ext_v.shape
    for d in range(1, max_trim + 1):
        _trim_overhang_cell(trim_v, ext_v, s0, s1, r, face_c - wdir * d, h_v, w_v)


def _mark_shallow_overhang_trim(trim_v, ext_v, s0: int, s1: int, face_c: int, bc: int, wdir: int, res: float):
    max_trim = max(2, int(round(0.08 / res)))
    c_room = face_c - wdir * (max_trim + 1)
    if face_c == bc or abs(face_c - bc) > max_trim or not (0 <= c_room < ext_v.shape[1]):
        return
    for r in range(s0, s1 + 1):
        trim_overhang_if_open(trim_v, ext_v, r, s0, s1, face_c, wdir, c_room, max_trim, _trim_overhang_row)


def _bumpout_span_valid(ext_v, s0: int, s1: int, bc: int, wdir: int, res: float) -> bool:
    if (s1 - s0 + 1) < max(4, int(round(0.16 / res))):
        return False
    win, min_ret = max(2, int(round(0.16 / res))), max(3, int(round(0.12 / res)))
    return _retreats_deeper(ext_v, s0, -1, bc, wdir, win, min_ret) and _retreats_deeper(ext_v, s1, 1, bc, wdir, win, min_ret)


def _square_one_bumpout(fill_v, trim_v, ext_v, vis_v, close_v, br: int, bc: int, wdir: int, res: float) -> bool:
    bounds = _bumpout_bounds(ext_v, vis_v, br, bc, wdir, res)
    if bounds is None or not _bumpout_span_valid(ext_v, bounds[0], bounds[1], bc, wdir, res):
        return False
    return recess_row_flags(fill_v, trim_v, ext_v, vis_v, close_v, br, bc, wdir, res, bounds, _pick_bumpout_face_c, _wall_dist_at, _stamp_recess_rows, _mark_shallow_overhang_trim)


def _square_comp_primary_axis(fill_mask, trim_mask, ext, vis, close_anchor, pts: list, res: float):
    ys, xs = zip(*pts)
    my, mx = int(round(np.mean(ys))), int(round(np.mean(xs)))
    axes = ((False, -1), (False, 1), (True, -1), (True, 1))
    i, done = 0, False
    while i < len(axes) and not done:
        done = try_square_axis(fill_mask, trim_mask, ext, vis, close_anchor, my, mx, axes[i][0], axes[i][1], res, _axis_view, _square_one_bumpout)
        i += 1


def _square_bumper_anchored_bumpouts(fill_mask, trim_mask, ext, vis, close_anchor, bm: np.ndarray, res: float):
    for pts in _bumper_components(bm):
        _square_comp_primary_axis(fill_mask, trim_mask, ext, vis, close_anchor, pts, res)


def _coerce_bool_grid(mask, shape: tuple):
    if mask is None or getattr(mask, "shape", None) != shape:
        return None
    return np.asarray(mask, dtype=bool)


def _prepare_recess_anchors(occ: np.ndarray, close_occ, bumper_mask) -> tuple:
    c_occ = _coerce_bool_grid(close_occ, occ.shape)
    close_anchor = (occ & c_occ) if c_occ is not None else occ.copy()
    bm = _coerce_bool_grid(bumper_mask, occ.shape)
    has_bumper = bm is not None and bool(np.any(bm))
    return close_anchor, (close_anchor | bm if has_bumper else close_anchor), bm, has_bumper


def _bridge_specular_both(fill_mask, anchor, main_free, ext, vis, r: float) -> None:
    _bridge_specular_axis(fill_mask, anchor, main_free, ext, vis, r)
    vis_t = _axis_view(vis, True) if vis is not None else None
    _bridge_specular_axis(_axis_view(fill_mask, True), _axis_view(anchor, True), _axis_view(main_free, True), _axis_view(ext, True), vis_t, r)


def close_unvisited_wall_recesses(main_free: np.ndarray, ext: np.ndarray, occ: np.ndarray, close_occ, visited_mask, res: float, bumper_mask=None) -> tuple:
    """Close unvisited specular wall-front gaps and bumper-anchored rectangular bump-outs."""
    r = max(0.01, float(res))
    vis = _coerce_bool_grid(visited_mask, occ.shape)
    close_anchor, anchor, bm, has_bumper = _prepare_recess_anchors(occ, close_occ, bumper_mask)
    fill_mask, trim_mask = np.zeros_like(main_free, dtype=bool), np.zeros_like(main_free, dtype=bool)
    if r < 0.035:
        _bridge_specular_both(fill_mask, anchor, main_free, ext, vis, r)
    if has_bumper:
        _square_bumper_anchored_bumpouts(fill_mask, trim_mask, ext, vis, close_anchor, bm, r)
    trim_only = trim_mask & (~fill_mask)
    return (main_free & (~fill_mask)) | trim_only, (ext | fill_mask) & (~trim_only), fill_mask
