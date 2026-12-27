# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Physics-based pruning of specular/glass ray-bleed fans and unwalled window-escape cones."""

from collections import deque

import numpy as np

from grid_ops import _ndi


def _coerce_bool_mask(mask, shape: tuple):
    if mask is None:
        return None
    arr = np.asarray(mask, dtype=bool)
    return arr if arr.shape == shape else None


def _cross_struct(radius: int) -> np.ndarray:
    r = int(radius)
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    return (np.abs(xx) + np.abs(yy)) <= r


def _apply_morph_slice(out: np.ndarray, sl: np.ndarray, dilate_op: bool):
    if dilate_op:
        out |= sl
    else:
        out &= sl


def _cross_op_row(out: np.ndarray, padded: np.ndarray, r: int, h: int, w: int, dy: int, dilate_op: bool):
    rem = r - abs(dy)
    for dx in range(-rem, rem + 1):
        _apply_morph_slice(out, padded[r + dy : r + dy + h, r + dx : r + dx + w], dilate_op)


def _cross_op_np(mask: np.ndarray, r: int, dilate_op: bool) -> np.ndarray:
    h, w = mask.shape
    padded = np.pad(mask, r, mode="constant", constant_values=False)
    out = np.zeros((h, w), dtype=bool) if dilate_op else np.ones((h, w), dtype=bool)
    for dy in range(-r, r + 1):
        _cross_op_row(out, padded, r, h, w, dy, dilate_op)
    return out


def _cross_op_ndi(mask: np.ndarray, r: int, dilate_op: bool) -> np.ndarray:
    st = _cross_struct(r)
    return _ndi.binary_dilation(mask, structure=st, border_value=0) if dilate_op else _ndi.binary_erosion(mask, structure=st, border_value=0)


def _cross_op(mask: np.ndarray, radius: int, dilate_op: bool) -> np.ndarray:
    r = int(radius)
    if r <= 0:
        return mask.copy()
    return _cross_op_ndi(mask, r, dilate_op) if _ndi is not None else _cross_op_np(mask, r, dilate_op)


def _op_1d_slice(padded: np.ndarray, r: int, h: int, w: int, axis: int, d: int) -> np.ndarray:
    return padded[r + d : r + d + h, :] if axis == 0 else padded[:, r + d : r + d + w]


def _op_1d_np(mask: np.ndarray, r: int, axis: int, dilate_op: bool) -> np.ndarray:
    h, w = mask.shape
    pad_spec = ((r, r), (0, 0)) if axis == 0 else ((0, 0), (r, r))
    padded = np.pad(mask, pad_spec, mode="constant", constant_values=False)
    out = np.zeros((h, w), dtype=bool) if dilate_op else np.ones((h, w), dtype=bool)
    for d in range(-r, r + 1):
        _apply_morph_slice(out, _op_1d_slice(padded, r, h, w, axis, d), dilate_op)
    return out


def _op_1d_ndi(mask: np.ndarray, r: int, axis: int, dilate_op: bool) -> np.ndarray:
    st = np.ones((1, 2 * r + 1), dtype=bool) if axis == 1 else np.ones((2 * r + 1, 1), dtype=bool)
    return _ndi.binary_dilation(mask, structure=st, border_value=0) if dilate_op else _ndi.binary_erosion(mask, structure=st, border_value=0)


def _op_1d(mask: np.ndarray, radius: int, axis: int, dilate_op: bool) -> np.ndarray:
    r = int(radius)
    if r <= 0:
        return mask.copy()
    return _op_1d_ndi(mask, r, axis, dilate_op) if _ndi is not None else _op_1d_np(mask, r, axis, dilate_op)


def _close_1d(mask: np.ndarray, radius: int, axis: int) -> np.ndarray:
    return _op_1d(_op_1d(mask, radius, axis, True), radius, axis, False)


def _morph_close_cross(mask: np.ndarray, radius: int) -> np.ndarray:
    return _cross_op(_cross_op(mask, radius, True), radius, False)


def _disk_struct(radius: int) -> np.ndarray:
    r = int(radius)
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    return (xx * xx + yy * yy) <= (r * r)


def _disk_op_row(out: np.ndarray, padded: np.ndarray, r: int, h: int, w: int, dy: int, dilate_op: bool):
    max_dx = int(np.floor(np.sqrt(max(0, r * r - dy * dy))))
    for dx in range(-max_dx, max_dx + 1):
        _apply_morph_slice(out, padded[r + dy : r + dy + h, r + dx : r + dx + w], dilate_op)


def _disk_op_np(mask: np.ndarray, r: int, dilate_op: bool) -> np.ndarray:
    h, w = mask.shape
    padded = np.pad(mask, r, mode="constant", constant_values=False)
    out = np.zeros((h, w), dtype=bool) if dilate_op else np.ones((h, w), dtype=bool)
    for dy in range(-r, r + 1):
        _disk_op_row(out, padded, r, h, w, dy, dilate_op)
    return out


def _disk_erode_ndi(mask: np.ndarray, r: int) -> np.ndarray:
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    return _ndi.distance_transform_edt(padded)[1:-1, 1:-1] > float(r)


def _disk_dilate_ndi(mask: np.ndarray, r: int) -> np.ndarray:
    if not np.any(mask):
        return mask.copy()
    return _ndi.distance_transform_edt(~mask) <= float(r)


def _disk_op_ndi(mask: np.ndarray, r: int, dilate_op: bool) -> np.ndarray:
    return _disk_dilate_ndi(mask, r) if dilate_op else _disk_erode_ndi(mask, r)


def _disk_op(mask: np.ndarray, radius: int, dilate_op: bool) -> np.ndarray:
    r = int(radius)
    if r <= 0:
        return mask.copy()
    return _disk_op_ndi(mask, r, dilate_op) if _ndi is not None else _disk_op_np(mask, r, dilate_op)


def _disk_open(mask: np.ndarray, radius: int) -> np.ndarray:
    return _disk_op(_disk_op(mask, radius, False), radius, True)


def _box_open(mask: np.ndarray, radius: int) -> np.ndarray:
    e = _op_1d(_op_1d(mask, radius, 0, False), radius, 1, False)
    return _op_1d(_op_1d(e, radius, 0, True), radius, 1, True)


def _border_coords(h: int, w: int) -> list:
    top_bot = [(y, x) for x in range(w) for y in (0, h - 1)]
    sides = [(y, x) for y in range(1, h - 1) for x in (0, w - 1)]
    return top_bot + sides


def _seed_at_if_unvisited(not_free: np.ndarray, ext: np.ndarray, y: int, x: int):
    if not_free[y, x] and not ext[y, x]:
        _bfs_comp(not_free, ext, y, x)


def _seed_border_bfs(not_free: np.ndarray) -> np.ndarray:
    h, w = not_free.shape
    ext = np.zeros((h, w), dtype=bool)
    for y, x in _border_coords(h, w):
        _seed_at_if_unvisited(not_free, ext, y, x)
    return ext


def _fill_interior_holes(mask: np.ndarray) -> np.ndarray:
    if not np.any(mask):
        return mask.copy()
    if _ndi is not None:
        return _ndi.binary_fill_holes(mask)
    return ~_seed_border_bfs(~mask)


def _push_4nbr(mask: np.ndarray, vis: np.ndarray, q: deque, h: int, w: int, ny: int, nx: int):
    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not vis[ny, nx]:
        vis[ny, nx] = True
        q.append((ny, nx))


def _push_4nbrs(mask: np.ndarray, vis: np.ndarray, q: deque, h: int, w: int, cy: int, cx: int):
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        _push_4nbr(mask, vis, q, h, w, cy + dy, cx + dx)


def _bfs_comp(mask: np.ndarray, vis: np.ndarray, y0: int, x0: int) -> list:
    h, w = mask.shape
    q = deque([(y0, x0)])
    vis[y0, x0] = True
    comp = []
    while q:
        cy, cx = q.popleft()
        comp.append((cy, cx))
        _push_4nbrs(mask, vis, q, h, w, cy, cx)
    return comp


def _comp_slice_item(pts: list) -> tuple:
    ys, xs = zip(*pts)
    y_lo, y_hi, x_lo, x_hi = min(ys), max(ys) + 1, min(xs), max(xs) + 1
    cm = np.zeros((y_hi - y_lo, x_hi - x_lo), dtype=bool)
    cm[np.asarray(ys) - y_lo, np.asarray(xs) - x_lo] = True
    return cm, (slice(y_lo, y_hi), slice(x_lo, x_hi))


def _append_comp_np(mask: np.ndarray, vis: np.ndarray, comps: list, y0: int, x0: int):
    if not vis[y0, x0]:
        comps.append(_comp_slice_item(_bfs_comp(mask, vis, y0, x0)))


def _iter_components_np(mask: np.ndarray) -> list:
    vis = np.zeros(mask.shape, dtype=bool)
    comps = []
    rs, cs = np.nonzero(mask)
    for y0, x0 in zip(rs.tolist(), cs.tolist()):
        _append_comp_np(mask, vis, comps, y0, x0)
    return comps


def _iter_components(mask: np.ndarray) -> list:
    if not np.any(mask):
        return []
    if _ndi is None:
        return _iter_components_np(mask)
    lbl, _n = _ndi.label(mask, structure=_cross_struct(1))
    slices = _ndi.find_objects(lbl)
    return [(lbl[sl] == idx, sl) for idx, sl in enumerate(slices, 1) if sl is not None]


def _pad_slice(sl: tuple, shape: tuple, pad: int = 1) -> tuple:
    h, w = shape
    return slice(max(0, sl[0].start - pad), min(h, sl[0].stop + pad)), slice(max(0, sl[1].start - pad), min(w, sl[1].stop + pad))


def _outer_wall_support(cm: np.ndarray, sl: tuple, occ_near: np.ndarray, exclude_m: np.ndarray) -> float:
    psl = _pad_slice(sl, occ_near.shape, 1)
    local_cm = np.zeros((psl[0].stop - psl[0].start, psl[1].stop - psl[1].start), dtype=bool)
    ry0, cx0 = sl[0].start - psl[0].start, sl[1].start - psl[1].start
    local_cm[ry0 : ry0 + cm.shape[0], cx0 : cx0 + cm.shape[1]] = cm
    ring = _cross_op(local_cm, 1, True) & (~local_cm) & (~exclude_m[psl])
    tot = int(np.count_nonzero(ring))
    if tot == 0:
        return 1.0
    return float(np.count_nonzero(ring & occ_near[psl])) / float(tot)


def _has_visited(cm: np.ndarray, sl: tuple, visited_mask) -> bool:
    return visited_mask is not None and bool(np.any(cm & visited_mask[sl]))


def _stage_a_support_ok(area_m2: float, support: float) -> bool:
    return (area_m2 >= 0.45 and support >= 0.55) or (area_m2 >= 0.50 and support >= 0.42)


def _keep_stage_a_comp(cm: np.ndarray, sl: tuple, area_m2: float, support: float, visited_mask) -> bool:
    if _has_visited(cm, sl, visited_mask) or _stage_a_support_ok(area_m2, support):
        return True
    return area_m2 >= 0.20 and support >= 0.55


def _restore_one_bridge(out: np.ndarray, cm: np.ndarray, sl: tuple, kept_dil: np.ndarray, pruned_dil: np.ndarray):
    if np.any(cm & kept_dil[sl]) and not np.any(cm & pruned_dil[sl]):
        out[sl] |= cm


def _restore_safe_bridges(free: np.ndarray, closed_occ: np.ndarray, kept: np.ndarray, pruned_mask: np.ndarray) -> np.ndarray:
    """Restore narrow free gaps connecting only to kept floor, never bleed stems or trapped pockets."""
    bridges = free & closed_occ
    if not np.any(bridges):
        return kept
    kept_dil, pruned_dil, out = _cross_op(kept, 1, True), _cross_op(pruned_mask, 1, True), kept.copy()
    for cm, sl in _iter_components(bridges):
        _restore_one_bridge(out, cm, sl, kept_dil, pruned_dil)
    return out


def _classify_stage_a_comp(kept: np.ndarray, pruned_mask: np.ndarray, cm: np.ndarray, sl: tuple, occ_near: np.ndarray, bridge_only: np.ndarray, res: float, visited_mask) -> int:
    area_m2 = int(np.count_nonzero(cm)) * res * res
    support = _outer_wall_support(cm, sl, occ_near, bridge_only)
    if _keep_stage_a_comp(cm, sl, area_m2, support, visited_mask):
        kept[sl] |= cm
        return 0
    pruned_mask[sl] |= cm
    return 1


def _stage_a_specular_fans(free: np.ndarray, occ: np.ndarray, occ_near: np.ndarray, res: float, visited_mask) -> tuple:
    r_bar = max(1, int(round(0.06 / res)))
    r_1d = max(r_bar, int(round(0.08 / res)))
    p8 = np.pad(occ.astype(np.uint8), 1, mode="constant", constant_values=0)
    n8 = p8[:-2, :-2] + p8[:-2, 1:-1] + p8[:-2, 2:] + p8[1:-1, :-2] + p8[1:-1, 2:] + p8[2:, :-2] + p8[2:, 1:-1] + p8[2:, 2:]
    occ_wall = occ & (n8 > 0)
    closed_occ = _morph_close_cross(occ_wall, r_bar) | (_close_1d(occ_wall, r_1d, 1) & (~occ_wall)) | (_close_1d(occ_wall, r_1d, 0) & (~occ_wall))
    bridge_only = closed_occ & (~occ)
    comps = _iter_components(free & (~closed_occ))
    if len(comps) <= 1:
        return free.copy(), np.zeros_like(free, dtype=bool), 0, 0
    comps.sort(key=lambda item: int(np.count_nonzero(item[0])), reverse=True)
    kept, pruned_mask = np.zeros_like(free, dtype=bool), np.zeros_like(free, dtype=bool)
    kept[comps[0][1]] |= comps[0][0]
    pruned_lobes = sum(_classify_stage_a_comp(kept, pruned_mask, cm, sl, occ_near, bridge_only, res, visited_mask) for cm, sl in comps[1:])
    kept = _restore_safe_bridges(free, closed_occ, kept, pruned_mask)
    spec_bar = _cross_op(pruned_mask, r_bar + 1, True) & closed_occ & _cross_op(kept, r_bar + 1, True)
    return kept, spec_bar, int(np.count_nonzero(pruned_mask)), pruned_lobes


def _prune_one_horn(out: np.ndarray, cm: np.ndarray, sl: tuple, occ_near: np.ndarray, opened: np.ndarray, min_support: float, visited_mask) -> tuple:
    if _has_visited(cm, sl, visited_mask) or _outer_wall_support(cm, sl, occ_near, opened) >= min_support:
        return 0, 0
    out[sl][cm] = False
    return int(np.count_nonzero(cm)), 1


def _open_stage_b(main_free: np.ndarray, r: int, visited_mask) -> np.ndarray:
    return _disk_open(main_free, r) if visited_mask is None else _box_open(main_free, r)


def _stage_b_horn_pass(main_free: np.ndarray, occ_near: np.ndarray, radius_m: float, min_support: float, res: float, visited_mask) -> tuple:
    opened = _open_stage_b(main_free, max(2, int(round(radius_m / res))), visited_mask)
    if not np.any(opened):
        return main_free, 0, 0
    out = main_free.copy()
    stats = [_prune_one_horn(out, cm, sl, occ_near, opened, min_support, visited_mask) for cm, sl in _iter_components(main_free & (~opened))]
    return out, sum(c for c, _ in stats), sum(l for _, l in stats)


def prune_ray_bleed_lobes(raw_arr: np.ndarray, resolution: float = 0.05, visited_mask: np.ndarray = None) -> tuple:
    """Prune specular/glass bleed fans and unwalled window-escape cones from raw occupancy grids."""
    res = max(0.01, float(resolution))
    free = raw_arr >= 230
    occ = raw_arr < 100
    vis = _coerce_bool_mask(visited_mask, raw_arr.shape)
    if not np.any(free):
        return free, np.zeros_like(free, dtype=bool), {"pruned_bleed_cells": 0, "pruned_lobes": 0}
    occ_near = _cross_op(occ, max(1, int(round(0.04 / res))), True)
    kept_a, spec_bar, c_a, l_a = _stage_a_specular_fans(free, occ, occ_near, res, vis)
    env = _fill_interior_holes(kept_a)
    env, c_b1, l_b1 = _stage_b_horn_pass(env, occ_near, 0.22, 0.42, res, vis)
    env, c_b2, l_b2 = _stage_b_horn_pass(env, occ_near, 0.34, 0.22, res, vis)
    cur = kept_a & env
    if vis is not None:
        cur |= free & vis
    return cur, spec_bar, {"pruned_bleed_cells": c_a + c_b1 + c_b2, "pruned_lobes": l_a + l_b1 + l_b2}
