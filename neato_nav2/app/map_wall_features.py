# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""General geometric wall-feature cleanup: ghost lines, specular fronts, and bumper-anchored bump-outs."""

from collections import deque

import numpy as np


def _axis_view(arr: np.ndarray, horizontal: bool) -> np.ndarray:
    return arr.T if horizontal else arr


def _find_1d_runs(sig: np.ndarray, max_gap: int) -> list:
    idx = np.nonzero(sig)[0]
    if idx.size == 0:
        return []
    runs = []
    s = prev = int(idx[0])
    for v in idx[1:].tolist():
        if v - prev - 1 > max_gap:
            runs.append((s, prev))
            s = v
        prev = v
    runs.append((s, prev))
    return runs


def _find_1d_runs_bounded(sig: np.ndarray, valid_bg: np.ndarray, max_gap: int) -> list:
    idx = np.nonzero(sig)[0]
    if idx.size == 0:
        return []
    runs = []
    s = prev = int(idx[0])
    for v in idx[1:].tolist():
        if v - prev - 1 > max_gap or not bool(np.all(valid_bg[prev + 1 : v])):
            runs.append((s, prev))
            s = v
        prev = v
    runs.append((s, prev))
    return runs


def _thick_at(occ_v: np.ndarray, r: int, c: int, max_t: int) -> bool:
    w = occ_v.shape[1]
    lo = hi = c
    while lo > 0 and occ_v[r, lo - 1] and (hi - lo + 1) <= max_t:
        lo -= 1
    while hi + 1 < w and occ_v[r, hi + 1] and (hi - lo + 1) <= max_t:
        hi += 1
    return (hi - lo + 1) <= max_t


def _skip_occ_run(occ_v: np.ndarray, r: int, c: int, wdir: int, max_gap: int):
    w = occ_v.shape[1]
    p = c + wdir
    while 0 <= p < w and occ_v[r, p]:
        if abs(p - c) >= max_gap:
            return None
        p += wdir
    return p


def _slit_cell_blocked(occ_v, vis_v, r: int, p: int) -> bool:
    return bool(occ_v[r, p]) or (vis_v is not None and bool(vis_v[r, p]))


def _has_narrow_wall_slit(occ_v, ext_v, vis_v, r: int, c: int, wdir: int, max_gap: int) -> bool:
    w = occ_v.shape[1]
    p = _skip_occ_run(occ_v, r, c, wdir, max_gap)
    if p is None:
        return False
    gap = 0
    while 0 <= p < w and gap < max_gap:
        if ext_v[r, p]:
            return gap >= 1
        if _slit_cell_blocked(occ_v, vis_v, r, p):
            return False
        gap += 1
        p += wdir
    return 0 <= p < w and gap >= 1 and bool(ext_v[r, p])


def _has_open_room_side(free_v, r: int, c: int, rdir: int, need_px: int) -> bool:
    w = free_v.shape[1]
    lo, hi = c + rdir, c + rdir * need_px
    if not (0 <= lo < w and 0 <= hi < w):
        return False
    a, b = (lo, hi + 1) if rdir > 0 else (hi, lo + 1)
    return bool(np.all(free_v[r, a:b]))


def _row_is_solid_return(occ_v: np.ndarray, ext_v: np.ndarray, rr: int, c: int, wdir: int, max_gap: int) -> bool:
    w = occ_v.shape[1]
    for d in range(2, max_gap + 1):
        p = c + wdir * d
        if not (0 <= p < w):
            return False
        if ext_v[rr, p]:
            a, b = (c, p + 1) if wdir > 0 else (p, c + 1)
            return (int(np.count_nonzero(occ_v[rr, a:b])) / float(b - a)) >= 0.75
    return False


def _end_has_return(occ_v, ext_v, r_end: int, c: int, wdir: int, max_gap: int) -> bool:
    h = occ_v.shape[0]
    for dr in (-2, -1, 0, 1, 2):
        rr = r_end + dr
        if 0 <= rr < h and _row_is_solid_return(occ_v, ext_v, rr, c, wdir, max_gap):
            return True
    return False


def _has_wide_return_end(occ_v, ext_v, r0: int, r1: int, c: int, wdir: int, max_gap: int) -> bool:
    """Require solid return walls at BOTH ends so single-corner ghost lines are still pruned."""
    return _end_has_return(occ_v, ext_v, r0, c, wdir, max_gap) and _end_has_return(occ_v, ext_v, r1, c, wdir, max_gap)


def _ghost_run_scores(occ_v, free_v, ext_v, vis_v, rs: list, c: int, wdir: int, params: tuple) -> tuple:
    max_t, max_gap, need_room = params
    n = float(len(rs))
    thin = sum(1 for r in rs if _thick_at(occ_v, r, c, max_t)) / n
    slit_rs = [r for r in rs if _has_narrow_wall_slit(occ_v, ext_v, vis_v, r, c, wdir, max_gap)]
    room = sum(1 for r in rs if _has_open_room_side(free_v, r, c, -wdir, need_room)) / n
    return thin, slit_rs, room


def _ghost_thresh_ok(thin: float, slit_rs: list, n_rs: int, room: float) -> bool:
    return thin >= 0.68 and (len(slit_rs) / float(n_rs)) >= 0.80 and room >= 0.75


def _ghost_run_ok(occ_v, free_v, ext_v, vis_v, r0: int, r1: int, c: int, wdir: int, params: tuple, min_hits: int) -> list:
    rs = [r for r in range(r0, r1 + 1) if occ_v[r, c]]
    if len(rs) < min_hits or (len(rs) / float(r1 - r0 + 1)) < 0.65:
        return []
    if _has_wide_return_end(occ_v, ext_v, r0, r1, c, wdir, params[1]):
        return []
    thin, slit_rs, room = _ghost_run_scores(occ_v, free_v, ext_v, vis_v, rs, c, wdir, params)
    return slit_rs if _ghost_thresh_ok(thin, slit_rs, len(rs), room) else []


def _prune_ghost_axis(occ_v, free_v, ext_v, vis_v, res: float) -> np.ndarray:
    out = np.zeros_like(occ_v, dtype=bool)
    min_len = max(4, int(round(0.14 / res)))
    min_hits = max(4, int(round(0.10 / res)))
    bridge = max(2, int(round(0.06 / res)))
    params = (max(1, int(round(0.025 / res))), max(2, int(round(0.08 / res))), max(2, int(round(0.06 / res))))
    for c in range(1, occ_v.shape[1] - 1):
        for r0, r1 in _find_1d_runs(occ_v[:, c], bridge):
            if (r1 - r0 + 1) < min_len:
                continue
            hit = _ghost_run_ok(occ_v, free_v, ext_v, vis_v, r0, r1, c, -1, params, min_hits)
            if not hit:
                hit = _ghost_run_ok(occ_v, free_v, ext_v, vis_v, r0, r1, c, 1, params, min_hits)
            for rr in hit:
                out[rr, c] = True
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
    dist = np.full((h, w), -1, dtype=np.int16)
    alive = np.ones((h, w), dtype=bool)
    for d in range(0, max_depth + 1):
        if d == 0:
            dst, src = slice(0, w), slice(0, w)
        elif wdir > 0:
            if d >= w:
                break
            dst, src = slice(0, w - d), slice(d, w)
            alive[:, w - d :] = False
        else:
            if d >= w:
                break
            dst, src = slice(d, w), slice(0, w - d)
            alive[:, :d] = False
        if vis_v is not None:
            alive[:, dst] &= ~vis_v[:, src]
        hit = alive[:, dst] & ext_v[:, src]
        dist[:, dst][hit] = d
        alive[:, dst][hit] = False
    return dist


def _wall_dist_at(ext_v, vis_v, r: int, c: int, wdir: int, max_depth: int):
    w = ext_v.shape[1]
    for d in range(0, max_depth + 1):
        p = c + wdir * d
        if not (0 <= p < w):
            return None
        if vis_v is not None and vis_v[r, p]:
            return None
        if ext_v[r, p]:
            return d
    return None


def _stamp_recess_rows(fill_v, g0: int, c: int, wdir: int, depths: np.ndarray):
    w = fill_v.shape[1]
    for off, d_raw in enumerate(depths.tolist()):
        if d_raw < 2:
            continue
        a, b = (c, c + d_raw) if wdir > 0 else (c - d_raw + 1, c + 1)
        fill_v[g0 + off, max(0, a) : min(w, b)] = True


def _has_contiguous_run(mask: np.ndarray, min_run: int) -> bool:
    run = 0
    for v in mask.tolist():
        run = (run + 1) if v else 0
        if run >= min_run:
            return True
    return False


def _has_dense_deep_hits(anchor_col: np.ndarray, depths: np.ndarray) -> bool:
    deep = depths >= 2
    n_deep = int(np.count_nonzero(deep))
    if n_deep == 0:
        return False
    hits = anchor_col & deep
    n_hits = int(np.count_nonzero(hits))
    if n_hits >= 4 and (n_hits / float(n_deep)) >= 0.25:
        return True
    if _has_contiguous_run(hits, 3):
        return True
    deep_idx = np.nonzero(deep)[0]
    d0, d1 = int(deep_idx[0]), int(deep_idx[-1])
    wall_hits = anchor_col & (depths >= 0) & (depths <= 1)
    return int(np.count_nonzero(wall_hits[:d0])) >= 4 and int(np.count_nonzero(wall_hits[d1 + 1 :])) >= 4


def _fill_gap_if_valid(fill_v, anchor_v, free_v, dist_col: np.ndarray, vis_v, g0: int, g1: int, c: int, wdir: int) -> bool:
    if vis_v is not None and np.any(vis_v[g0 : g1 + 1, c]):
        return False
    if int(np.count_nonzero(anchor_v[g0 : g1 + 1, c])) < 2:
        return False
    depths = dist_col[g0 : g1 + 1]
    if not _has_dense_deep_hits(anchor_v[g0 : g1 + 1, c], depths):
        return False
    w = fill_v.shape[1]
    rc = c - wdir
    n = float(g1 - g0 + 1)
    room_ok = int(np.count_nonzero(free_v[g0 : g1 + 1, rc])) if 0 <= rc < w else 0
    if (room_ok / n) < 0.70 or (int(np.count_nonzero(depths >= 0)) / n) < 0.85:
        return False
    _stamp_recess_rows(fill_v, g0, c, wdir, depths)
    return True


def _specular_run_dense(active: np.ndarray, r0: int, r1: int, min_span: int, min_hits: int) -> bool:
    span = r1 - r0 + 1
    if span < min_span:
        return False
    hits = int(np.count_nonzero(active[r0 : r1 + 1]))
    return hits >= min_hits and (hits / float(span)) >= 0.22


def _step_to_contact(band: np.ndarray, dist_col: np.ndarray, start: int, step: int, max_gap: int, touch_px: int):
    h = band.shape[0]
    for k in range(1, max_gap + 1):
        rr = start + step * k
        if not (0 <= rr < h) or dist_col[rr] < 0:
            return None
        if band[rr] and 0 <= dist_col[rr] <= touch_px:
            return rr
    return None


def _extend_to_ext_contact(band: np.ndarray, dist_col: np.ndarray, r0: int, r1: int, max_gap: int, touch_px: int):
    seg_d = dist_col[r0 : r1 + 1]
    if bool(np.any((seg_d >= 0) & (seg_d <= touch_px))):
        return r0, r1
    er0 = _step_to_contact(band, dist_col, r0, -1, max_gap, touch_px)
    er1 = _step_to_contact(band, dist_col, r1, 1, max_gap, touch_px)
    if er0 is None and er1 is None:
        return None
    return (r0 if er0 is None else er0), (r1 if er1 is None else er1)


def _bridge_specular_col(fill_v, anchor_v, free_v, dist_col, vis_v, c: int, wdir: int, params: tuple):
    max_gap, min_span, min_hits, touch_px = params
    rc = c - wdir
    band = np.any(anchor_v[:, max(0, c - 1) : min(anchor_v.shape[1], c + 2)], axis=1)
    seed = anchor_v[:, c] | (band & (dist_col >= 2))
    has_bg = dist_col >= 0
    active = seed & free_v[:, rc] & has_bg
    for r0, r1 in _find_1d_runs_bounded(active, has_bg, max_gap):
        if not _specular_run_dense(active, r0, r1, min_span, min_hits):
            continue
        ext_span = _extend_to_ext_contact(band, dist_col, r0, r1, max_gap, touch_px)
        if ext_span is not None:
            _fill_gap_if_valid(fill_v, anchor_v, free_v, dist_col, vis_v, ext_span[0], ext_span[1], c, wdir)


def _bridge_specular_axis(fill_v, anchor_v, free_v, ext_v, vis_v, res: float):
    w = anchor_v.shape[1]
    max_depth = max(3, int(round(0.25 / res)))
    params = (max(4, int(round(0.55 / res))), max(4, int(round(0.20 / res))), max(5, int(round(0.10 / res))), 1)
    hit_cols = np.nonzero(np.count_nonzero(anchor_v, axis=0) >= 2)[0]
    hit_cols = hit_cols[(hit_cols >= 1) & (hit_cols < w - 1)]
    if hit_cols.size == 0:
        return
    for wdir in (-1, 1):
        dist_2d = _compute_wall_dist_2d(ext_v, vis_v, wdir, max_depth)
        for c in hit_cols.tolist():
            _bridge_specular_col(fill_v, anchor_v, free_v, dist_2d[:, c], vis_v, c, wdir, params)


def _bfs_bumper_comp(mask: np.ndarray, vis: np.ndarray, y0: int, x0: int) -> list:
    h, w = mask.shape
    q, pts = deque([(y0, x0)]), []
    vis[y0, x0] = True
    while q:
        cy, cx = q.popleft()
        pts.append((cy, cx))
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not vis[ny, nx]:
                vis[ny, nx] = True
                q.append((ny, nx))
    return pts


def _bumper_components(mask: np.ndarray) -> list:
    vis, comps = np.zeros(mask.shape, dtype=bool), []
    rs, cs = np.nonzero(mask)
    for y0, x0 in zip(rs.tolist(), cs.tolist()):
        if not vis[y0, x0]:
            comps.append(_bfs_bumper_comp(mask, vis, y0, x0))
    return comps


def _walk_bumpout_side(ext_v, vis_v, r_start: int, step: int, c: int, wdir: int, max_depth: int, max_len: int) -> int:
    h = ext_v.shape[0]
    r = last_ok = r_start
    for _ in range(max_len):
        rn = r + step
        if not (0 <= rn < h) or _wall_dist_at(ext_v, vis_v, rn, c, wdir, max_depth) is None:
            break
        last_ok = r = rn
    return last_ok


def _retreats_deeper(ext_v, r_end: int, step: int, c: int, wdir: int, win: int, min_ret: int) -> bool:
    h, w = ext_v.shape
    for k in range(1, win + 1):
        rr = r_end + step * k
        if not (0 <= rr < h):
            return False
        if not any(0 <= c + wdir * d < w and ext_v[rr, c + wdir * d] for d in range(0, min_ret)):
            return True
    return False


def _bumpout_bounds(ext_v, vis_v, br: int, bc: int, wdir: int, res: float):
    w = ext_v.shape[1]
    max_depth = max(3, int(round(0.25 / res)))
    if _wall_dist_at(ext_v, vis_v, br, bc, wdir, max_depth) is None:
        return None
    max_len = max(10, int(round(1.40 / res)))
    r_lo = _walk_bumpout_side(ext_v, vis_v, br, -1, bc, wdir, max_depth, max_len)
    r_hi = _walk_bumpout_side(ext_v, vis_v, br, 1, bc, wdir, max_depth, max_len)
    tol = max(1, int(round(0.04 / res)))
    c0, c1 = max(0, bc - tol), min(w, bc + tol + 1)
    hits = [r for r in range(r_lo, r_hi + 1) if np.any(ext_v[r, c0:c1])]
    if len(hits) < max(2, int(round(0.06 / res))):
        return None
    return min(min(hits), br), max(max(hits), br), max_depth


def _pick_bumpout_face_c(close_v, s0: int, s1: int, br: int, bc: int, wdir: int) -> int:
    """Snap a bumper-anchored bump-out to the close-range corner leg hit near the bumper tap."""
    if close_v is None:
        return bc
    w = close_v.shape[1]
    hits = [
        bc + wdir * d
        for r in range(max(s0, br - 2), min(s1, br + 2) + 1)
        for d in range(0, 4)
        if 0 <= bc + wdir * d < w and close_v[r, bc + wdir * d]
    ]
    if not hits:
        return bc
    return max(hits) if wdir < 0 else min(hits)


def _trim_overhang_row(trim_v, ext_v, r: int, s0: int, s1: int, face_c: int, wdir: int, max_trim: int):
    h_v, w_v = ext_v.shape
    for d in range(1, max_trim + 1):
        c = face_c - wdir * d
        if not (0 <= c < w_v) or not ext_v[r, c]:
            continue
        cont_lo = s0 > 0 and bool(ext_v[s0 - 1, c])
        cont_hi = s1 + 1 < h_v and bool(ext_v[s1 + 1, c])
        if not (cont_lo or cont_hi):
            trim_v[r, c] = True


def _mark_shallow_overhang_trim(trim_v, ext_v, s0: int, s1: int, face_c: int, bc: int, wdir: int, res: float):
    # Trim shallow overhanging tabletop/shadow cells inside a standalone corner-leg-anchored bump-out
    # while never carving into walls that continue past s0/s1 or deeper into the room side.
    max_trim = max(2, int(round(0.08 / res)))
    if face_c == bc or abs(face_c - bc) > max_trim:
        return
    c_room = face_c - wdir * (max_trim + 1)
    if not (0 <= c_room < ext_v.shape[1]):
        return
    for r in range(s0, s1 + 1):
        if not ext_v[r, c_room]:
            _trim_overhang_row(trim_v, ext_v, r, s0, s1, face_c, wdir, max_trim)


def _bumpout_span_valid(ext_v, s0: int, s1: int, bc: int, wdir: int, res: float) -> bool:
    if (s1 - s0 + 1) < max(4, int(round(0.16 / res))):
        return False
    win, min_ret = max(2, int(round(0.16 / res))), max(3, int(round(0.12 / res)))
    return _retreats_deeper(ext_v, s0, -1, bc, wdir, win, min_ret) and _retreats_deeper(ext_v, s1, 1, bc, wdir, win, min_ret)


def _square_one_bumpout(fill_v, trim_v, ext_v, vis_v, close_v, br: int, bc: int, wdir: int, res: float) -> bool:
    bounds = _bumpout_bounds(ext_v, vis_v, br, bc, wdir, res)
    if bounds is None or not _bumpout_span_valid(ext_v, bounds[0], bounds[1], bc, wdir, res):
        return False
    s0, s1, max_depth = bounds
    face_c = _pick_bumpout_face_c(close_v, s0, s1, br, bc, wdir)
    depths = np.array([-1 if d is None else d for d in (_wall_dist_at(ext_v, vis_v, r, face_c, wdir, max_depth) for r in range(s0, s1 + 1))], dtype=np.int16)
    if not np.any(depths >= 2):
        return False
    _stamp_recess_rows(fill_v, s0, face_c, wdir, depths)
    _mark_shallow_overhang_trim(trim_v, ext_v, s0, s1, face_c, bc, wdir, res)
    return True


def _square_bumper_anchored_bumpouts(fill_mask, trim_mask, ext, vis, close_anchor, bm: np.ndarray, res: float):
    for pts in _bumper_components(bm):
        ys, xs = zip(*pts)
        # Only square the primary wall-facing axis (skip perpendicular side-wall false matches).
        for horiz, wdir in ((False, -1), (False, 1), (True, -1), (True, 1)):
            fv, tv, ev = _axis_view(fill_mask, horiz), _axis_view(trim_mask, horiz), _axis_view(ext, horiz)
            vv = _axis_view(vis, horiz) if vis is not None else None
            cv = _axis_view(close_anchor, horiz) if close_anchor is not None else None
            r0 = int(round(np.mean(xs if horiz else ys)))
            c0 = int(round(np.mean(ys if horiz else xs)))
            if _square_one_bumpout(fv, tv, ev, vv, cv, r0, c0, wdir, res):
                break


def _coerce_bool_grid(mask, shape: tuple):
    if mask is None or getattr(mask, "shape", None) != shape:
        return None
    return np.asarray(mask, dtype=bool)


def close_unvisited_wall_recesses(main_free: np.ndarray, ext: np.ndarray, occ: np.ndarray, close_occ, visited_mask, res: float, bumper_mask=None) -> tuple:
    """Close unvisited specular wall-front gaps and bumper-anchored rectangular bump-outs."""
    r = max(0.01, float(res))
    vis = _coerce_bool_grid(visited_mask, occ.shape)
    c_occ = _coerce_bool_grid(close_occ, occ.shape)
    close_anchor = (occ & c_occ) if c_occ is not None else occ.copy()
    anchor = close_anchor
    bm = _coerce_bool_grid(bumper_mask, occ.shape)
    has_bumper = bm is not None and bool(np.any(bm))
    if has_bumper:
        anchor = close_anchor | bm
    fill_mask = np.zeros_like(main_free, dtype=bool)
    trim_mask = np.zeros_like(main_free, dtype=bool)
    if r < 0.035:
        _bridge_specular_axis(fill_mask, anchor, main_free, ext, vis, r)
        vis_t = _axis_view(vis, True) if vis is not None else None
        _bridge_specular_axis(_axis_view(fill_mask, True), _axis_view(anchor, True), _axis_view(main_free, True), _axis_view(ext, True), vis_t, r)
    if has_bumper:
        _square_bumper_anchored_bumpouts(fill_mask, trim_mask, ext, vis, close_anchor, bm, r)
    trim_only = trim_mask & (~fill_mask)
    return (main_free & (~fill_mask)) | trim_only, (ext | fill_mask) & (~trim_only), fill_mask
