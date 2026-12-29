#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Light, general furniture-leg cleanup for fine-resolution occupancy grids."""

from collections import deque
import math

import numpy as np


def _enqueue_nbr_8(mask: np.ndarray, vis: np.ndarray, q: deque, ny: int, nx: int) -> None:
    if mask[ny, nx] and not vis[ny, nx]:
        vis[ny, nx] = True
        q.append((ny, nx))


def _enqueue_row_8(mask: np.ndarray, vis: np.ndarray, q: deque, ny: int, x0: int, x1: int) -> None:
    for nx in range(x0, x1):
        _enqueue_nbr_8(mask, vis, q, ny, nx)


def _enqueue_patch_8(mask: np.ndarray, vis: np.ndarray, q: deque, cy: int, cx: int, h: int, w: int) -> None:
    x0, x1 = max(0, cx - 1), min(w, cx + 2)
    for ny in range(max(0, cy - 1), min(h, cy + 2)):
        _enqueue_row_8(mask, vis, q, ny, x0, x1)


def _bfs_component_8(mask: np.ndarray, vis: np.ndarray, y0: int, x0: int) -> list:
    h, w = mask.shape
    q = deque([(y0, x0)])
    vis[y0, x0] = True
    pts = []
    while q:
        cy, cx = q.popleft()
        pts.append((cy, cx))
        _enqueue_patch_8(mask, vis, q, cy, cx, h, w)
    return pts


def _maybe_append_comp(mask: np.ndarray, vis: np.ndarray, comps: list, y0: int, x0: int) -> None:
    if not vis[y0, x0]:
        comps.append(_bfs_component_8(mask, vis, y0, x0))


def _extract_components_8conn(mask: np.ndarray) -> list:
    vis = np.zeros(mask.shape, dtype=bool)
    comps = []
    rs, cs = np.nonzero(mask)
    for y0, x0 in zip(rs.tolist(), cs.tolist()):
        _maybe_append_comp(mask, vis, comps, y0, x0)
    return comps


def _comp_centroid(pts: list) -> tuple:
    n = float(len(pts))
    return sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n


def _pt_near_anchor(py: int, px: int, anchor_mask: np.ndarray, h: int, w: int, rad: int, r2: int) -> bool:
    y0, y1 = max(0, py - rad), min(h, py + rad + 1)
    x0, x1 = max(0, px - rad), min(w, px + rad + 1)
    ys, xs = np.nonzero(anchor_mask[y0:y1, x0:x1])
    return any((ry * ry + rx * rx) <= r2 for ry, rx in zip((ys + y0 - py).tolist(), (xs + x0 - px).tolist()))


def _is_near_anchor_mask(pts: list, anchor_mask: np.ndarray, rad: int) -> bool:
    h, w = anchor_mask.shape
    r2 = rad * rad
    return any(_pt_near_anchor(py, px, anchor_mask, h, w, rad, r2) for py, px in pts)


def _mark_anchor_if_large(anchor_mask: np.ndarray, pts: list, cell_area: float) -> bool:
    if len(pts) * cell_area < 0.0010:
        return False
    _copy_pts(anchor_mask, pts)
    return True


def _build_anchor_mask(comps: list, shape: tuple, cell_area: float) -> tuple:
    anchor_mask = np.zeros(shape, dtype=bool)
    flags = [_mark_anchor_if_large(anchor_mask, pts, cell_area) for pts in comps]
    return anchor_mask, any(flags)


def _is_splinter(pts: list, max_px: int, close_occ, anchor_mask: np.ndarray, rad: int) -> bool:
    if len(pts) > max_px:
        return False
    if close_occ is not None and any(bool(close_occ[y, x]) for y, x in pts):
        return False
    return _is_near_anchor_mask(pts, anchor_mask, rad)


def _prune_splinters(comps: list, shape: tuple, res: float, close_occ=None) -> list:
    """Drop tiny non-close grazing splinters within <=10 cm of any larger leg/bar pixel."""
    anchor_mask, has_anchor = _build_anchor_mask(comps, shape, res * res)
    if not has_anchor:
        return comps
    max_splinter_px = max(1, int(round(0.02 / res)))
    rad = max(1, int(round(0.10 / res)))
    return [pts for pts in comps if not _is_splinter(pts, max_splinter_px, close_occ, anchor_mask, rad)]


def _pts_to_local_mask(pts: list) -> tuple:
    ys = [p[0] for p in pts]
    xs = [p[1] for p in pts]
    r0, r1, c0, c1 = min(ys), max(ys), min(xs), max(xs)
    sub = np.zeros((r1 - r0 + 1, c1 - c0 + 1), dtype=bool)
    for y, x in pts:
        sub[y - r0, x - c0] = True
    return sub, r0, c0


def _local_mask_to_pts(sub: np.ndarray, r0: int, c0: int) -> list:
    ys, xs = np.nonzero(sub)
    return [(int(y) + r0, int(x) + c0) for y, x in zip(ys.tolist(), xs.tolist())]


def _trim_whiskers(sub: np.ndarray) -> np.ndarray:
    """Strip 1-px grazing whiskers (<=1 cardinal neighbor) when >=2 core cells remain."""
    p = np.pad(sub, 1, mode="constant", constant_values=False)
    n4 = (
        p[:-2, 1:-1].astype(np.uint8)
        + p[2:, 1:-1].astype(np.uint8)
        + p[1:-1, :-2].astype(np.uint8)
        + p[1:-1, 2:].astype(np.uint8)
    )
    core = sub & (n4 >= 2)
    return core if int(np.count_nonzero(core)) >= 2 else sub


def _try_enqueue_empty(empty: np.ndarray, vis: np.ndarray, q: deque, ny: int, nx: int, h: int, w: int) -> None:
    if 0 <= ny < h and 0 <= nx < w:
        _enqueue_nbr_8(empty, vis, q, ny, nx)


def _push_empty_nbrs(empty: np.ndarray, vis: np.ndarray, q: deque, cy: int, cx: int, h: int, w: int) -> None:
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        _try_enqueue_empty(empty, vis, q, cy + dy, cx + dx, h, w)


def _flood_outside_empty(empty: np.ndarray) -> np.ndarray:
    h, w = empty.shape
    vis = np.zeros((h, w), dtype=bool)
    q = deque([(0, 0)])
    vis[0, 0] = True
    while q:
        cy, cx = q.popleft()
        _push_empty_nbrs(empty, vis, q, cy, cx, h, w)
    return vis


def _is_hollow_ring(sub: np.ndarray) -> bool:
    """Return True if sub encloses any interior empty hole."""
    if min(sub.shape) < 3:
        return False
    empty = ~np.pad(sub, 1, mode="constant", constant_values=False)
    return bool(np.any(empty & (~_flood_outside_empty(empty))))


def _core_bbox_fill(core: np.ndarray) -> float:
    ys, xs = np.nonzero(core)
    if len(ys) == 0:
        return 1.0
    bh = int(ys.max()) - int(ys.min()) + 1
    bw = int(xs.max()) - int(xs.min()) + 1
    return len(ys) / float(max(1, bh * bw))


def _seam_ratio_at(cut: list, k: int, max_bridge: int):
    pk = min(max(cut[:k]), max(cut[k + 1 :]))
    return (cut[k] / float(pk)) if (cut[k] <= max_bridge and cut[k] < pk) else None


def _cut_cand_at(cut: list, k: int, max_bridge: int, axis: int, kind: str):
    ratio = _seam_ratio_at(cut, k, max_bridge)
    return None if ratio is None else (ratio, k, axis, kind)


def _best_cut_candidate(cut: list, max_bridge: int, axis: int, kind: str):
    cands = [c for k in range(1, len(cut) - 1) if (c := _cut_cand_at(cut, k, max_bridge, axis, kind)) is not None]
    return min(cands, key=lambda item: item[0]) if cands else None


def _find_seam_split(core: np.ndarray, axis: int, res: float):
    """Find a thin adjacent-slice overlap bridge between two merged legs along axis."""
    arr = core if axis == 0 else core.T
    length = arr.shape[0]
    if length < 4:
        return None
    cut = [int(np.count_nonzero(arr[k] & arr[k + 1])) for k in range(length - 1)]
    return _best_cut_candidate(cut, max(1, int(round(0.02 / res))), axis, "seam")


def _slice_widths(mask: np.ndarray, axis: int) -> list:
    arr = mask if axis == 0 else mask.T
    return [int(np.count_nonzero(arr[k])) for k in range(arr.shape[0])]


def _waist_ratio_at(widths: list, c_widths: list, c_max: int, min_drop: int, k: int):
    peak_lo, peak_hi = max(widths[:k]), max(widths[k + 1 :])
    pk = min(peak_lo, peak_hi)
    if widths[k] < pk and c_widths[k] < c_max and max(peak_lo, peak_hi) - widths[k] >= min_drop:
        return widths[k] / float(pk)
    return None


def _waist_cand_at(widths: list, c_widths: list, c_max: int, min_drop: int, k: int, axis: int):
    ratio = _waist_ratio_at(widths, c_widths, c_max, min_drop, k)
    return None if ratio is None else (ratio, k, axis, "waist")


def _best_waist_candidate(widths: list, core: np.ndarray, axis: int, res: float):
    c_widths, min_drop = _slice_widths(core, axis), max(2, int(round(0.04 / res)))
    c_max = max(c_widths)
    cands = [c for k in range(1, len(widths) - 1) if (c := _waist_cand_at(widths, c_widths, c_max, min_drop, k, axis)) is not None]
    return min(cands, key=lambda item: item[0]) if cands else None


def _find_waist_split(sub: np.ndarray, core: np.ndarray, axis: int, res: float):
    """Find a narrow-waist slice width dip between two paired legs along axis."""
    if _core_bbox_fill(core) >= 0.88:
        return None
    widths = _slice_widths(sub, axis)
    return None if len(widths) < 4 else _best_waist_candidate(widths, core, axis, res)


def _apply_split(mask: np.ndarray, k: int, axis: int, kind: str, r0: int, c0: int) -> tuple:
    stop_a = k + 1 if kind == "seam" else k
    start_b = k + 1
    if axis == 0:
        pts_a = _local_mask_to_pts(mask[:stop_a, :], r0, c0)
        pts_b = _local_mask_to_pts(mask[start_b:, :], r0 + start_b, c0)
    else:
        pts_a = _local_mask_to_pts(mask[:, :stop_a], r0, c0)
        pts_b = _local_mask_to_pts(mask[:, start_b:], r0, c0 + start_b)
    return pts_a, pts_b


def _non_none_pair(a, b) -> list:
    return [c for c in (a, b) if c is not None]


def _pick_split_candidate(core: np.ndarray, sub: np.ndarray, res: float):
    seam_cands = _non_none_pair(_find_seam_split(core, 0, res), _find_seam_split(core, 1, res))
    if seam_cands:
        return min(seam_cands, key=lambda item: item[0]), core
    waist_cands = _non_none_pair(_find_waist_split(sub, core, 0, res), _find_waist_split(sub, core, 1, res))
    return (min(waist_cands, key=lambda item: item[0]), sub) if waist_cands else (None, None)


def _is_preserved_bar(area_m2: float, bh: int, bw: int, res: float) -> bool:
    major_m = max(bh, bw) * res
    aspect = max(bh, bw) / float(max(1, min(bh, bw)))
    return area_m2 > 0.009 or major_m > 0.18 or (major_m >= 0.12 and aspect >= 2.2)


def _blob_splittable(sub: np.ndarray, area_m2: float, res: float) -> bool:
    bh, bw = sub.shape
    major_m = max(bh, bw) * res
    return (0.10 <= major_m <= 0.18) and not (_is_preserved_bar(area_m2, bh, bw, res) or _is_hollow_ring(sub))


def _split_halves_valid(pts_a: list, pts_b: list, cell_area: float, res: float) -> bool:
    if min(len(pts_a), len(pts_b)) * cell_area < 0.0012:
        return False
    cya, cxa = _comp_centroid(pts_a)
    cyb, cxb = _comp_centroid(pts_b)
    return math.hypot(cya - cyb, cxa - cxb) * res >= 0.045


def _maybe_split_blob(pts: list, res: float) -> list:
    """Split pinched or L-touched 2-leg blobs without splitting solid legs, rings, or bars."""
    cell_area = res * res
    area_m2 = len(pts) * cell_area
    if not (0.0040 <= area_m2 <= 0.0090):
        return [pts]
    sub, r0, c0 = _pts_to_local_mask(pts)
    if not _blob_splittable(sub, area_m2, res):
        return [pts]
    cand, src_mask = _pick_split_candidate(_trim_whiskers(sub), sub, res)
    if cand is None:
        return [pts]
    pts_a, pts_b = _apply_split(src_mask, cand[1], cand[2], cand[3], r0, c0)
    return [pts_a, pts_b] if _split_halves_valid(pts_a, pts_b, cell_area, res) else [pts]


def _copy_pts(dst: np.ndarray, pts: list) -> None:
    ys = [p[0] for p in pts]
    xs = [p[1] for p in pts]
    dst[ys, xs] = True


def _elongated_or_sparse(major_m: float, fill: float, aspect: float) -> bool:
    return major_m >= 0.10 and (fill < 0.50 or aspect >= 1.75)


def _should_preserve_verbatim(sub: np.ndarray, core_area_m2: float, area_m2: float, res: float) -> bool:
    bh, bw = sub.shape
    major_m = max(bh, bw) * res
    aspect = max(bh, bw) / float(max(1, min(bh, bw)))
    fill = area_m2 / float(max(1e-9, bh * bw * res * res))
    if _is_preserved_bar(area_m2, bh, bw, res) or _is_hollow_ring(sub):
        return True
    return (core_area_m2 < 0.0008 or core_area_m2 > 0.0058) or _elongated_or_sparse(major_m, fill, aspect)


def _stamp_clean_leg(clean_legs: np.ndarray, nav_free: np.ndarray, pts: list, res: float) -> None:
    if len(pts) == 1:
        _copy_pts(clean_legs, pts)
        return
    sub, r0, c0 = _pts_to_local_mask(pts)
    area_m2 = len(pts) * res * res
    core = _trim_whiskers(sub)
    cys, cxs = np.nonzero(core)
    core_area_m2 = int(len(cys)) * res * res
    if _should_preserve_verbatim(sub, core_area_m2, area_m2, res):
        _copy_pts(clean_legs, pts)
        return
    cy = float(cys.mean()) + r0
    cx = float(cxs.mean()) + c0
    side = max(3, int(round(0.06 / res))) if core_area_m2 > 0.0035 else max(2, int(round(0.04 / res)))
    h, w = clean_legs.shape
    sr0 = max(0, int(round(cy - (side - 1) / 2.0)))
    sc0 = max(0, int(round(cx - (side - 1) / 2.0)))
    sr1, sc1 = min(h, sr0 + side), min(w, sc0 + side)
    patch = nav_free[sr0:sr1, sc0:sc1]
    if np.any(patch):
        clean_legs[sr0:sr1, sc0:sc1] |= patch
    else:
        _copy_pts(clean_legs, _local_mask_to_pts(core, r0, c0))


def _refine_fine_legs(raw_legs: np.ndarray, nav_free: np.ndarray, comps: list, res: float, close_occ) -> tuple:
    valid_close = close_occ if (close_occ is not None and close_occ.shape == raw_legs.shape) else None
    kept = _prune_splinters(comps, raw_legs.shape, res, close_occ=valid_close)
    final_legs = []
    for pts in kept:
        final_legs.extend(_maybe_split_blob(pts, res))
    clean_legs = np.zeros_like(raw_legs, dtype=bool)
    for pts in final_legs:
        _stamp_clean_leg(clean_legs, nav_free, pts, res)
    return clean_legs, raw_legs & (~clean_legs), len(_extract_components_8conn(clean_legs))


def clean_leg_clusters(legs_mask: np.ndarray, nav_free: np.ndarray, resolution: float, close_occ=None) -> tuple:
    """Prune leg splinters, split touching leg pairs, and lightly regularize leg footprints."""
    res = max(0.01, float(resolution))
    raw_legs = np.asarray(legs_mask, dtype=bool) & np.asarray(nav_free, dtype=bool)
    empty_noise = np.zeros_like(raw_legs, dtype=bool)
    if not np.any(raw_legs):
        return empty_noise.copy(), empty_noise, 0
    comps = _extract_components_8conn(raw_legs)
    return (raw_legs.copy(), empty_noise, len(comps)) if res >= 0.025 else _refine_fine_legs(raw_legs, nav_free, comps, res, close_occ)
