# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Resolution-independent grid morphology, distance transforms, and coarse Dijkstra helpers."""

from collections import OrderedDict, deque
import heapq
import math
import threading

import numpy as np

from grid_ops_helpers import (
    add_coarse_target, add_seed_if_valid, append_diag_edges, append_horiz_edges,
    append_vert_edges, disk_dilate_row, disk_erode_row, dt_step_iter,
    enqueue_rad_row, lru_put_csgraph, mark_bnd_dir, prop_bnd_step,
    relax_one_flat_nbr, seed_one_flat_pq, shift_in_box, step_coarse_bfs,
    target_flat_inb, try_push_bfs_4,
)

try:
    from scipy import ndimage as _ndi
    from scipy.sparse import coo_matrix as _coo_matrix
    from scipy.sparse.csgraph import dijkstra as _cs_dijkstra
except ImportError:
    _ndi = None
    _coo_matrix = None
    _cs_dijkstra = None

_CSGRAPH_CACHE = OrderedDict()
_CSGRAPH_CACHE_MAX = 32
_CSGRAPH_CACHE_LOCK = threading.Lock()

_RT2 = math.sqrt(2.0)
_NBRS_8 = (
    (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
    (-1, -1, _RT2), (-1, 1, _RT2), (1, -1, _RT2), (1, 1, _RT2),
)


def cells_for_m(dist_m: float, res: float, min_cells: int = 1) -> int:
    """Convert physical meters to integer grid cells at resolution `res`."""
    return max(int(min_cells), int(round(float(dist_m) / max(1e-4, float(res)))))


def area_cells_for_m2(area_m2: float, res: float, min_cells: int = 1) -> int:
    """Convert physical area (m^2) to integer cell count at resolution `res`."""
    return max(int(min_cells), int(round(float(area_m2) / max(1e-6, float(res) * float(res)))))


def _dt_fallback(occ: np.ndarray, res_f: float, cap_f: float) -> np.ndarray:
    dist_map, diag = np.where(occ, 0.0, cap_f).astype(np.float32), res_f * 1.41421356
    max_it, it, changed = int(math.ceil(cap_f / max(res_f, 0.01))), 0, True
    while it < max_it and changed:
        dist_map, changed = dt_step_iter(dist_map, res_f, diag, cap_f)
        it += 1
    return dist_map


def distance_transform_m(occ: np.ndarray, res: float, d_cap: float = 1.5) -> np.ndarray:
    """Compute Euclidean distance transform (m, capped at d_cap) from True cells in `occ`."""
    res_f, cap_f = float(res), float(d_cap)
    if occ.size == 0 or not np.any(occ):
        return np.full(occ.shape, cap_f, dtype=np.float32)
    if _ndi is not None:
        return np.minimum(cap_f, _ndi.distance_transform_edt(~occ) * res_f).astype(np.float32)
    return _dt_fallback(occ, res_f, cap_f)


def _disk_struct(radius_cells: float) -> np.ndarray:
    r = int(math.ceil(float(radius_cells)))
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    return (xx * xx + yy * yy) <= (float(radius_cells) ** 2 + 1e-6)


def disk_erosion(mask: np.ndarray, radius_cells: float) -> np.ndarray:
    """Erode a boolean 2D grid by a Euclidean disk structuring element."""
    rf = float(radius_cells)
    if rf <= 0.0:
        return mask.copy()
    if _ndi is not None:
        return _ndi.binary_erosion(mask, structure=_disk_struct(rf), border_value=0)
    r, (h, w) = int(math.ceil(rf)), mask.shape
    padded, eroded, r2 = np.pad(mask, r, mode="constant", constant_values=False), np.ones((h, w), dtype=bool), rf * rf + 1e-6
    for dy in range(-r, r + 1):
        disk_erode_row(eroded, padded, dy, r, h, w, r2)
    return eroded


def disk_dilation(mask: np.ndarray, radius_cells: float) -> np.ndarray:
    """Dilate a boolean 2D grid by a Euclidean disk structuring element."""
    rf = float(radius_cells)
    if rf <= 0.0:
        return mask.copy()
    if _ndi is not None:
        return _ndi.binary_dilation(mask, structure=_disk_struct(rf), border_value=0)
    r, (h, w) = int(math.ceil(rf)), mask.shape
    padded, out, r2 = np.pad(mask, r, mode="constant", constant_values=False), np.zeros((h, w), dtype=bool), rf * rf + 1e-6
    for dy in range(-r, r + 1):
        disk_dilate_row(out, padded, dy, r, h, w, r2)
    return out


def box_erosion(mask: np.ndarray, radius_cells: int) -> np.ndarray:
    """Erode a boolean 2D grid by a separable Chebyshev square (preserves 90-deg corners)."""
    r = int(radius_cells)
    if r <= 0:
        return mask.copy()
    if _ndi is not None:
        return _ndi.binary_erosion(mask, structure=np.ones((2 * r + 1, 2 * r + 1), dtype=bool), border_value=0)
    h, w = mask.shape
    pad_v, vert = np.pad(mask, ((r, r), (0, 0)), mode="constant", constant_values=False), np.ones((h, w), dtype=bool)
    for dy in range(-r, r + 1):
        vert &= pad_v[r + dy : r + dy + h, :]
    pad_h, out = np.pad(vert, ((0, 0), (r, r)), mode="constant", constant_values=False), np.ones((h, w), dtype=bool)
    for dx in range(-r, r + 1):
        out &= pad_h[:, r + dx : r + dx + w]
    return out


def dilate_8(mask: np.ndarray, steps: int = 1) -> np.ndarray:
    """8-connected binary dilation for `steps` cells."""
    st = int(steps)
    if st <= 0:
        return mask.copy()
    if _ndi is not None:
        return _ndi.binary_dilation(mask, structure=np.ones((3, 3), dtype=bool), iterations=st, border_value=0)
    cur = mask.copy()
    for _ in range(st):
        p = np.pad(cur, 1, constant_values=False)
        cur = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:] | cur
    return cur


def erode_8(mask: np.ndarray, steps: int = 1) -> np.ndarray:
    """8-connected binary erosion for `steps` cells."""
    st = int(steps)
    if st <= 0:
        return mask.copy()
    if _ndi is not None:
        return _ndi.binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), iterations=st, border_value=0)
    cur = mask.copy()
    for _ in range(st):
        p = np.pad(cur, 1, constant_values=False)
        cur = p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:] & p[:-2, :-2] & p[:-2, 2:] & p[2:, :-2] & p[2:, 2:] & cur
    return cur


def _pool_mask_all(mask: np.ndarray, k: int) -> np.ndarray:
    h, w = mask.shape
    hc, wc = int(math.ceil(h / float(k))), int(math.ceil(w / float(k)))
    ph, pw = hc * k - h, wc * k - w
    padded = np.pad(mask, ((0, ph), (0, pw)), mode="constant", constant_values=False) if (ph or pw) else mask
    return padded.reshape(hc, k, wc, k).all(axis=(1, 3))


def _seed_flat_pq(m: bytearray, dist: list, h: int, w: int, w1: int, seeds: list) -> list:
    pq = []
    for d0, sr, sc in seeds:
        seed_one_flat_pq(m, dist, pq, h, w, w1, d0, sr, sc)
    return pq


def _build_8conn_csgraph(mask_2d: np.ndarray):
    h, w = mask_2d.shape
    n, m = h * w, mask_2d.astype(bool, copy=False)
    idx, rows, cols, data = np.arange(n, dtype=np.int32).reshape(h, w), [], [], []
    append_horiz_edges(m, idx, rows, cols, data)
    append_vert_edges(m, idx, rows, cols, data)
    append_diag_edges(m, idx, rows, cols, data, _RT2)
    if not rows:
        return _coo_matrix((n, n), dtype=np.float64).tocsr()
    return _coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()


def _cached_8conn_csgraph(mask_2d: np.ndarray):
    key = (mask_2d.shape, np.packbits(np.ascontiguousarray(mask_2d, dtype=bool)).tobytes())
    with _CSGRAPH_CACHE_LOCK:
        g = _CSGRAPH_CACHE.get(key)
        if g is not None:
            _CSGRAPH_CACHE.move_to_end(key)
            return g
    g = _build_8conn_csgraph(mask_2d)
    lru_put_csgraph(_CSGRAPH_CACHE, _CSGRAPH_CACHE_LOCK, _CSGRAPH_CACHE_MAX, key, g)
    return g


def _flat_targets_rem(m: bytearray, h: int, w: int, w1: int, targets):
    if not targets:
        return None
    raw = [target_flat_inb(m, h, w, w1, tr, tc) for tr, tc in targets]
    return set(filter(lambda v: v is not None, raw))


def _flat_dijkstra_8_py(mask_2d: np.ndarray, seeds: list, targets: set = None) -> np.ndarray:
    """Pure-Python 8-connected Dijkstra fallback using a 1-cell False-padded flat bytearray."""
    h, w = mask_2d.shape
    w1 = w + 2
    padded = np.zeros((h + 2, w1), dtype=np.uint8)
    padded[1 : h + 1, 1 : w + 1] = mask_2d
    m, dist = bytearray(padded.ravel()), [float("inf")] * ((h + 2) * w1)
    pq, rem = _seed_flat_pq(m, dist, h, w, w1, seeds), _flat_targets_rem(m, h, w, w1, targets)
    if targets and not rem:
        return np.full((h, w), np.inf, dtype=np.float64)
    nbrs = ((-w1, 0, 0, 1.0), (w1, 0, 0, 1.0), (-1, 0, 0, 1.0), (1, 0, 0, 1.0), (-w1 - 1, -w1, -1, _RT2), (-w1 + 1, -w1, 1, _RT2), (w1 - 1, w1, -1, _RT2), (w1 + 1, w1, 1, _RT2))
    _run_flat_heap(m, dist, pq, rem, nbrs)
    return np.array(dist, dtype=np.float64).reshape(h + 2, w1)[1 : h + 1, 1 : w + 1].copy()


def _collect_valid_seeds(mask_2d: np.ndarray, seeds: list) -> dict:
    h, w = mask_2d.shape
    best_seeds = {}
    for d0, sr, sc in seeds:
        add_seed_if_valid(best_seeds, mask_2d, h, w, d0, sr, sc)
    return best_seeds


def _targets_reachable_in_mask(mask_2d: np.ndarray, targets) -> bool:
    if not targets:
        return True
    h, w = mask_2d.shape
    return any(0 <= tr < h and 0 <= tc < w and mask_2d[tr, tc] for tr, tc in targets)


def _cs_dijkstra_single(graph, idx: int, off: float, h: int, w: int) -> np.ndarray:
    d = _cs_dijkstra(graph, directed=False, indices=idx)
    return (d + off if abs(off) > 1e-12 else d).reshape(h, w).copy()


def _cs_dijkstra_min(graph, best_seeds: dict, h: int, w: int) -> np.ndarray:
    indices, offsets = list(best_seeds.keys()), np.array(list(best_seeds.values()), dtype=np.float64)
    if len(indices) == 1:
        return _cs_dijkstra_single(graph, indices[0], float(offsets[0]), h, w)
    return np.min(_cs_dijkstra(graph, directed=False, indices=indices) + offsets[:, None], axis=0).reshape(h, w).copy()


def _flat_dijkstra_8(mask_2d: np.ndarray, seeds: list, targets: set = None) -> np.ndarray:
    """Fast 8-connected Dijkstra on a 2D bool mask (scipy C csgraph when available)."""
    if _cs_dijkstra is None or _coo_matrix is None:
        return _flat_dijkstra_8_py(mask_2d, seeds, targets=targets)
    best_seeds = _collect_valid_seeds(mask_2d, seeds)
    if not best_seeds or not _targets_reachable_in_mask(mask_2d, targets):
        return np.full(mask_2d.shape, np.inf, dtype=np.float64)
    return _cs_dijkstra_min(_cached_8conn_csgraph(mask_2d), best_seeds, *mask_2d.shape)


def _relax_flat_nbrs(m: bytearray, dist: list, pq: list, idx: int, d: float, nbrs: tuple, heappush) -> None:
    for didx, c1, c2, step in nbrs:
        relax_one_flat_nbr(m, dist, pq, idx, d, didx, c1, c2, step, heappush)


def _discard_target_done(rem, idx: int) -> bool:
    if rem is None:
        return False
    rem.discard(idx)
    return not rem


def _run_flat_heap(m: bytearray, dist: list, pq: list, rem, nbrs: tuple) -> None:
    heappop, heappush, done = heapq.heappop, heapq.heappush, False
    while pq and not done:
        d, idx = heappop(pq)
        done = _step_flat_heap(m, dist, pq, rem, nbrs, d, idx, heappush)


def _step_flat_heap(m: bytearray, dist: list, pq: list, rem, nbrs: tuple, d: float, idx: int, heappush) -> bool:
    if d > dist[idx] + 1e-9:
        return False
    if _discard_target_done(rem, idx):
        return True
    _relax_flat_nbrs(m, dist, pq, idx, d, nbrs, heappush)
    return False


def _push_bfs_4(q: deque, vis: set, sub_mask: np.ndarray, d: int, cr: int, cc: int, sh: int, sw: int) -> None:
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        try_push_bfs_4(q, vis, sub_mask, d, cr + dr, cc + dc, sh, sw)


def _seed_coarse_from_fine(sub_mask: np.ndarray, cmask: np.ndarray, s_local: tuple, k: int) -> list:
    sr, sc = s_local
    if cmask[sr // k, sc // k]:
        return [(0.0, sr // k, sc // k)]
    sh, sw = sub_mask.shape
    max_d, q, vis, found = 3 * k, deque([(0, sr, sc)]), {(sr, sc)}, {}
    while q:
        step_coarse_bfs(q, vis, sub_mask, cmask, found, max_d, k, sh, sw, _push_bfs_4)
    return [(val, kr, kc) for (kr, kc), val in found.items()]


def _target_in_mask(sub_mask: np.ndarray, tr: int, tc: int, sh: int, sw: int) -> bool:
    return 0 <= tr < sh and 0 <= tc < sw and bool(sub_mask[tr, tc])


def _coarse_targets_for(sub_mask: np.ndarray, cmask: np.ndarray, local_targets, k: int):
    if not local_targets:
        return None
    sh, sw, out = sub_mask.shape[0], sub_mask.shape[1], set()
    for tr, tc in local_targets:
        add_coarse_target(out, sub_mask, cmask, tr, tc, sh, sw, k, _target_in_mask, _seed_coarse_from_fine)
    return out or None


def _propagate_boundary_dists(up: np.ndarray, sub_mask: np.ndarray, steps: int) -> np.ndarray:
    if not np.any(sub_mask & (~np.isfinite(up))):
        return np.where(sub_mask, up, np.inf)
    cur, it, changed = np.where(sub_mask, up, np.inf).astype(np.float32, copy=False), 0, True
    while it < steps and changed:
        cur, changed = prop_bnd_step(cur, sub_mask)
        it += 1
    return cur.astype(np.float64)


def _snap_start_in_mask(mask: np.ndarray, start_rc: tuple):
    h, w, sr, sc = mask.shape[0], mask.shape[1], int(round(start_rc[0])), int(round(start_rc[1]))
    if 0 <= sr < h and 0 <= sc < w and mask[sr, sc]:
        return (sr, sc)
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        return None
    idx = int(np.argmin((rows - sr) ** 2 + (cols - sc) ** 2))
    return (int(rows[idx]), int(cols[idx]))


def _sub_bounds_and_targets(mask: np.ndarray, s: tuple, bound_box, targets):
    h, w = mask.shape
    r_lo, r_hi, c_lo, c_hi = bound_box if bound_box is not None else (0, h - 1, 0, w - 1)
    r_lo, r_hi = max(0, min(r_lo, s[0])), min(h - 1, max(r_hi, s[0]))
    c_lo, c_hi = max(0, min(c_lo, s[1])), min(w - 1, max(c_hi, s[1]))
    return r_lo, r_hi, c_lo, c_hi, (shift_in_box(targets, r_lo, r_hi, c_lo, c_hi) if targets else None)


def _all_targets_finite(arr: np.ndarray, loc_t) -> bool:
    return bool(loc_t) and all(math.isfinite(float(arr[r, c])) for r, c in loc_t)


def _solve_coarse_dijkstra(sub_mask: np.ndarray, s_loc: tuple, loc_t, k: int) -> np.ndarray:
    cmask = _pool_mask_all(sub_mask, k)
    seeds = _seed_coarse_from_fine(sub_mask, cmask, s_loc, k)
    if not seeds:
        return _flat_dijkstra_8(sub_mask, [(0.0, s_loc[0], s_loc[1])], targets=loc_t)
    dist_c = _flat_dijkstra_8(cmask, seeds, targets=_coarse_targets_for(sub_mask, cmask, loc_t, k))
    up = np.repeat(np.repeat(dist_c, k, axis=0), k, axis=1)[: sub_mask.shape[0], : sub_mask.shape[1]] * float(k)
    if sub_mask[s_loc]:
        up[s_loc] = 0.0
    if _all_targets_finite(up, loc_t):
        return up
    return _propagate_boundary_dists(up, sub_mask, 3 * k)


def _coarse_k(res: float, coarse_res: float) -> int:
    return max(1, int(math.floor(float(coarse_res) / max(1e-4, float(res)) + 0.5)))


def downsample_dijkstra_grid(
    mask: np.ndarray, start_rc: tuple, res: float, coarse_res: float = 0.05,
    bound_box: tuple = None, targets: set = None,
) -> np.ndarray:
    """Barrier-safe coarse (.all()-pooled) 8-connected Dijkstra with fine boundary propagation."""
    out, s = np.full(mask.shape, np.inf, dtype=np.float64), _snap_start_in_mask(mask, start_rc)
    if s is None:
        return out
    r_lo, r_hi, c_lo, c_hi, loc_t = _sub_bounds_and_targets(mask, s, bound_box, targets)
    sub_mask, s_loc = mask[r_lo : r_hi + 1, c_lo : c_hi + 1], (s[0] - r_lo, s[1] - c_lo)
    k = _coarse_k(res, coarse_res)
    out[r_lo : r_hi + 1, c_lo : c_hi + 1] = _flat_dijkstra_8(sub_mask, [(0.0, s_loc[0], s_loc[1])], targets=loc_t) if k <= 1 else _solve_coarse_dijkstra(sub_mask, s_loc, loc_t, k)
    return out


def _in_roi(pt, r_lo: int, r_hi: int, c_lo: int, c_hi: int) -> bool:
    return pt is not None and r_lo <= pt[0] <= r_hi and c_lo <= pt[1] <= c_hi


def _upsample_coarse_row(dist_c_1d: np.ndarray, cshape: tuple, sub_mask: np.ndarray, s_loc: tuple, loc_t, k: int) -> np.ndarray:
    dist_c = dist_c_1d.reshape(cshape)
    up = np.repeat(np.repeat(dist_c, k, axis=0), k, axis=1)[: sub_mask.shape[0], : sub_mask.shape[1]] * float(k)
    if sub_mask[s_loc]:
        up[s_loc] = 0.0
    return up if _all_targets_finite(up, loc_t) else _propagate_boundary_dists(up, sub_mask, 3 * k)


def _register_batch_start(mask: np.ndarray, rc: tuple, box: tuple, cmask: np.ndarray, k: int, i: int, fast: dict, uniq: list) -> None:
    r_lo, r_hi, c_lo, c_hi = box
    s = _snap_start_in_mask(mask, rc)
    if not _in_roi(s, r_lo, r_hi, c_lo, c_hi):
        return
    sl = (s[0] - r_lo, s[1] - c_lo)
    if not cmask[sl[0] // k, sl[1] // k]:
        return
    ci = (sl[0] // k) * cmask.shape[1] + (sl[1] // k)
    if ci not in uniq:
        uniq.append(ci)
    fast[i] = (sl, ci)


def _classify_batch_starts(mask: np.ndarray, start_rcs: list, bound_box: tuple, cmask: np.ndarray, k: int) -> tuple:
    fast, uniq = {}, []
    for i, rc in enumerate(start_rcs):
        _register_batch_start(mask, rc, bound_box, cmask, k, i, fast, uniq)
    return fast, uniq


def _build_batch_outputs(mask: np.ndarray, start_rcs: list, bound_box: tuple, sub_mask: np.ndarray, cmask: np.ndarray, fast: dict, uniq: list, mat: np.ndarray, loc_t, res: float, coarse_res: float, targets, k: int) -> list:
    r_lo, r_hi, c_lo, c_hi = bound_box
    row_of = {ci: ri for ri, ci in enumerate(uniq)}
    out = []
    for i, rc in enumerate(start_rcs):
        hit = fast.get(i)
        if hit is None:
            out.append(downsample_dijkstra_grid(mask, rc, res, coarse_res=coarse_res, bound_box=bound_box, targets=targets))
            continue
        arr = np.full(mask.shape, np.inf, dtype=np.float64)
        arr[r_lo : r_hi + 1, c_lo : c_hi + 1] = _upsample_coarse_row(mat[row_of[hit[1]]], cmask.shape, sub_mask, hit[0], loc_t, k)
        out.append(arr)
    return out


def _batch_eligible(start_rcs: list, bound_box, k: int) -> bool:
    return len(start_rcs) > 1 and bound_box is not None and k > 1 and _cs_dijkstra is not None and _coo_matrix is not None


def _run_single_dijkstra_list(mask: np.ndarray, start_rcs: list, res: float, coarse_res: float, bound_box, targets) -> list:
    return [downsample_dijkstra_grid(mask, rc, res, coarse_res=coarse_res, bound_box=bound_box, targets=targets) for rc in start_rcs]


def downsample_dijkstra_batch(
    mask: np.ndarray, start_rcs: list, res: float, coarse_res: float = 0.05,
    bound_box: tuple = None, targets: set = None,
) -> list:
    """Multi-source coarse Dijkstra batch over a shared ROI csgraph."""
    k = _coarse_k(res, coarse_res)
    if not _batch_eligible(start_rcs, bound_box, k):
        return _run_single_dijkstra_list(mask, start_rcs, res, coarse_res, bound_box, targets)
    h, w = mask.shape
    box = (max(0, bound_box[0]), min(h - 1, bound_box[1]), max(0, bound_box[2]), min(w - 1, bound_box[3]))
    sub_mask = mask[box[0] : box[1] + 1, box[2] : box[3] + 1]
    cmask = _pool_mask_all(sub_mask, k)
    fast, uniq = _classify_batch_starts(mask, start_rcs, box, cmask, k)
    if not uniq:
        return _run_single_dijkstra_list(mask, start_rcs, res, coarse_res, bound_box, targets)
    loc_t = shift_in_box(targets, *box) if targets else None
    mat = np.atleast_2d(_cs_dijkstra(_cached_8conn_csgraph(cmask), directed=False, indices=uniq))
    return _build_batch_outputs(mask, start_rcs, box, sub_mask, cmask, fast, uniq, mat, loc_t, res, coarse_res, targets, k)


def extract_boundary_cells(cells: np.ndarray, h: int, w: int) -> np.ndarray:
    """Return subset of `cells` that have at least one 4-neighbor outside the set."""
    mask, rs, cs = np.zeros((h, w), dtype=bool), cells[:, 0], cells[:, 1]
    mask[rs, cs] = True
    is_bnd = np.zeros(len(cells), dtype=bool)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        mark_bnd_dir(is_bnd, mask, rs, cs, dr, dc, h, w)
    return cells[is_bnd]


def _enqueue_rad_cells(mask: np.ndarray, vis: np.ndarray, q: deque, cr: int, cc: int, h: int, w: int, rad: int) -> None:
    c_lo, c_hi = max(0, cc - rad), min(w, cc + rad + 1)
    for nr in range(max(0, cr - rad), min(h, cr + rad + 1)):
        enqueue_rad_row(mask, vis, q, nr, c_lo, c_hi)


def bfs_radius_component(mask: np.ndarray, vis: np.ndarray, r0: int, c0: int, rad: int = 2) -> list:
    """Collect a connected component using a Chebyshev radius-`rad` neighborhood BFS."""
    h, w, comp, q = mask.shape[0], mask.shape[1], [], deque([(r0, c0)])
    vis[r0, c0] = True
    while q:
        cr, cc = q.popleft()
        comp.append((cr, cc))
        _enqueue_rad_cells(mask, vis, q, cr, cc, h, w, rad)
    return comp
