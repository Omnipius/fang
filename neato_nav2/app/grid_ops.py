# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Resolution-independent grid morphology, distance transforms, and coarse Dijkstra helpers."""

from collections import OrderedDict, deque
import heapq
import math
import threading

import numpy as np

try:
    from scipy import ndimage as _ndi
    from scipy.sparse import coo_matrix as _coo_matrix
    from scipy.sparse.csgraph import dijkstra as _cs_dijkstra
except ImportError:
    _ndi = None
    _coo_matrix = None
    _cs_dijkstra = None

_CSGRAPH_CACHE = OrderedDict()
_CSGRAPH_CACHE_MAX = 8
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
    cell_a = max(1e-6, float(res) * float(res))
    return max(int(min_cells), int(round(float(area_m2) / cell_a)))


def distance_transform_m(occ: np.ndarray, res: float, d_cap: float = 1.5) -> np.ndarray:
    """Compute Euclidean distance transform (m, capped at d_cap) from True cells in `occ`."""
    res_f = float(res)
    cap_f = float(d_cap)
    if occ.size == 0 or not np.any(occ):
        return np.full(occ.shape, cap_f, dtype=np.float32)
    if _ndi is not None:
        return np.minimum(cap_f, _ndi.distance_transform_edt(~occ) * res_f).astype(np.float32)
    dist_map = np.where(occ, 0.0, cap_f).astype(np.float32)
    diag = res_f * 1.41421356
    for _ in range(int(math.ceil(cap_f / max(res_f, 0.01)))):
        dp = np.pad(dist_map, 1, constant_values=cap_f)
        nd = np.minimum(dist_map, np.minimum(dp[:-2, 1:-1] + res_f, dp[2:, 1:-1] + res_f))
        nd = np.minimum(nd, np.minimum(dp[1:-1, :-2] + res_f, dp[1:-1, 2:] + res_f))
        nd = np.minimum(nd, np.minimum(dp[:-2, :-2] + diag, dp[:-2, 2:] + diag))
        nd = np.minimum(nd, np.minimum(dp[2:, :-2] + diag, dp[2:, 2:] + diag))
        if np.array_equal(nd, dist_map):
            break
        dist_map = nd
    return dist_map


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
    r = int(math.ceil(rf))
    h, w = mask.shape
    padded = np.pad(mask, r, mode="constant", constant_values=False)
    eroded = np.ones((h, w), dtype=bool)
    r2 = rf * rf + 1e-6
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r2:
                eroded &= padded[r + dy : r + dy + h, r + dx : r + dx + w]
    return eroded


def disk_dilation(mask: np.ndarray, radius_cells: float) -> np.ndarray:
    """Dilate a boolean 2D grid by a Euclidean disk structuring element."""
    rf = float(radius_cells)
    if rf <= 0.0:
        return mask.copy()
    if _ndi is not None:
        return _ndi.binary_dilation(mask, structure=_disk_struct(rf), border_value=0)
    r = int(math.ceil(rf))
    h, w = mask.shape
    padded = np.pad(mask, r, mode="constant", constant_values=False)
    out = np.zeros((h, w), dtype=bool)
    r2 = rf * rf + 1e-6
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r2:
                out |= padded[r + dy : r + dy + h, r + dx : r + dx + w]
    return out


def box_erosion(mask: np.ndarray, radius_cells: int) -> np.ndarray:
    """Erode a boolean 2D grid by a separable Chebyshev square (preserves 90-deg corners)."""
    r = int(radius_cells)
    if r <= 0:
        return mask.copy()
    if _ndi is not None:
        return _ndi.binary_erosion(mask, structure=np.ones((2 * r + 1, 2 * r + 1), dtype=bool), border_value=0)
    h, w = mask.shape
    pad_v = np.pad(mask, ((r, r), (0, 0)), mode="constant", constant_values=False)
    vert = np.ones((h, w), dtype=bool)
    for dy in range(-r, r + 1):
        vert &= pad_v[r + dy : r + dy + h, :]
    pad_h = np.pad(vert, ((0, 0), (r, r)), mode="constant", constant_values=False)
    out = np.ones((h, w), dtype=bool)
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
        cur = (
            p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
            | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:] | cur
        )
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
        cur = (
            p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
            & p[:-2, :-2] & p[:-2, 2:] & p[2:, :-2] & p[2:, 2:] & cur
        )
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
        if 0 <= sr < h and 0 <= sc < w:
            si = (sr + 1) * w1 + (sc + 1)
            if m[si] and d0 < dist[si]:
                dist[si] = d0
                heapq.heappush(pq, (d0, si))
    return pq


def _build_8conn_csgraph(mask_2d: np.ndarray):
    h, w = mask_2d.shape
    n = h * w
    m = mask_2d.astype(bool, copy=False)
    idx = np.arange(n, dtype=np.int32).reshape(h, w)
    rows, cols, data = [], [], []
    hm = m[:, :-1] & m[:, 1:]
    if np.any(hm):
        rows.append(idx[:, :-1][hm]); cols.append(idx[:, 1:][hm]); data.append(np.ones(int(hm.sum()), dtype=np.float64))
    vm = m[:-1, :] & m[1:, :]
    if np.any(vm):
        rows.append(idx[:-1, :][vm]); cols.append(idx[1:, :][vm]); data.append(np.ones(int(vm.sum()), dtype=np.float64))
    b2 = m[:-1, :-1] & m[:-1, 1:] & m[1:, :-1] & m[1:, 1:]
    if np.any(b2):
        cnt = int(b2.sum())
        w_d = np.full(cnt, _RT2, dtype=np.float64)
        rows.extend((idx[:-1, :-1][b2], idx[:-1, 1:][b2]))
        cols.extend((idx[1:, 1:][b2], idx[1:, :-1][b2]))
        data.extend((w_d, w_d))
    if not rows:
        return _coo_matrix((n, n), dtype=np.float64).tocsr()
    return _coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()


def _cached_8conn_csgraph(mask_2d: np.ndarray):
    key = (mask_2d.shape, np.ascontiguousarray(mask_2d, dtype=bool).tobytes())
    with _CSGRAPH_CACHE_LOCK:
        g = _CSGRAPH_CACHE.get(key)
        if g is not None:
            _CSGRAPH_CACHE.move_to_end(key)
            return g
    g = _build_8conn_csgraph(mask_2d)
    with _CSGRAPH_CACHE_LOCK:
        if key not in _CSGRAPH_CACHE:
            if len(_CSGRAPH_CACHE) >= _CSGRAPH_CACHE_MAX:
                _CSGRAPH_CACHE.popitem(last=False)
            _CSGRAPH_CACHE[key] = g
        else:
            _CSGRAPH_CACHE.move_to_end(key)
    return g


def _flat_dijkstra_8_py(mask_2d: np.ndarray, seeds: list, targets: set = None) -> np.ndarray:
    """Pure-Python 8-connected Dijkstra fallback using a 1-cell False-padded flat bytearray."""
    h, w = mask_2d.shape
    w1 = w + 2
    padded = np.zeros((h + 2, w1), dtype=np.uint8)
    padded[1 : h + 1, 1 : w + 1] = mask_2d
    m = bytearray(padded.ravel())
    dist = [float("inf")] * ((h + 2) * w1)
    pq = _seed_flat_pq(m, dist, h, w, w1, seeds)
    rem = None
    if targets:
        rem = {(tr + 1) * w1 + (tc + 1) for tr, tc in targets if 0 <= tr < h and 0 <= tc < w and m[(tr + 1) * w1 + (tc + 1)]}
        if not rem:
            return np.full((h, w), np.inf, dtype=np.float64)
    nbrs = (
        (-w1, 0, 0, 1.0), (w1, 0, 0, 1.0), (-1, 0, 0, 1.0), (1, 0, 0, 1.0),
        (-w1 - 1, -w1, -1, _RT2), (-w1 + 1, -w1, 1, _RT2),
        (w1 - 1, w1, -1, _RT2), (w1 + 1, w1, 1, _RT2),
    )
    _run_flat_heap(m, dist, pq, rem, nbrs)
    return np.array(dist, dtype=np.float64).reshape(h + 2, w1)[1 : h + 1, 1 : w + 1].copy()


def _collect_valid_seeds(mask_2d: np.ndarray, seeds: list) -> dict:
    h, w = mask_2d.shape
    best_seeds = {}
    for d0, sr, sc in seeds:
        if 0 <= sr < h and 0 <= sc < w and mask_2d[sr, sc]:
            fi = sr * w + sc
            if fi not in best_seeds or float(d0) < best_seeds[fi]:
                best_seeds[fi] = float(d0)
    return best_seeds


def _targets_reachable_in_mask(mask_2d: np.ndarray, targets) -> bool:
    if not targets:
        return True
    h, w = mask_2d.shape
    return any(0 <= tr < h and 0 <= tc < w and mask_2d[tr, tc] for tr, tc in targets)


def _cs_dijkstra_min(graph, best_seeds: dict, h: int, w: int) -> np.ndarray:
    indices = list(best_seeds.keys())
    offsets = np.array([best_seeds[i] for i in indices], dtype=np.float64)
    if len(indices) == 1:
        d = _cs_dijkstra(graph, directed=False, indices=indices[0])
        return (d + offsets[0] if abs(offsets[0]) > 1e-12 else d).reshape(h, w).copy()
    dm = _cs_dijkstra(graph, directed=False, indices=indices)
    return np.min(dm + offsets[:, None], axis=0).reshape(h, w).copy()


def _flat_dijkstra_8(mask_2d: np.ndarray, seeds: list, targets: set = None) -> np.ndarray:
    """Fast 8-connected Dijkstra on a 2D bool mask (scipy C csgraph when available)."""
    if _cs_dijkstra is None or _coo_matrix is None:
        return _flat_dijkstra_8_py(mask_2d, seeds, targets=targets)
    h, w = mask_2d.shape
    best_seeds = _collect_valid_seeds(mask_2d, seeds)
    if not best_seeds or not _targets_reachable_in_mask(mask_2d, targets):
        return np.full((h, w), np.inf, dtype=np.float64)
    return _cs_dijkstra_min(_cached_8conn_csgraph(mask_2d), best_seeds, h, w)


def _relax_flat_nbrs(m: bytearray, dist: list, pq: list, idx: int, d: float, nbrs: tuple, heappush) -> None:
    for didx, c1, c2, step in nbrs:
        ni = idx + didx
        if m[ni] and (c1 == 0 or (m[idx + c1] and m[idx + c2])):
            nd = d + step
            if nd < dist[ni] - 1e-9:
                dist[ni] = nd
                heappush(pq, (nd, ni))


def _run_flat_heap(m: bytearray, dist: list, pq: list, rem, nbrs: tuple) -> None:
    heappop, heappush = heapq.heappop, heapq.heappush
    while pq:
        d, idx = heappop(pq)
        if d > dist[idx] + 1e-9:
            continue
        if rem is not None:
            rem.discard(idx)
            if not rem:
                return
        _relax_flat_nbrs(m, dist, pq, idx, d, nbrs, heappush)


def _push_bfs_4(q: deque, vis: set, sub_mask: np.ndarray, d: int, cr: int, cc: int, sh: int, sw: int) -> None:
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = cr + dr, cc + dc
        if 0 <= nr < sh and 0 <= nc < sw and sub_mask[nr, nc] and (nr, nc) not in vis:
            vis.add((nr, nc))
            q.append((d + 1, nr, nc))


def _seed_coarse_from_fine(sub_mask: np.ndarray, cmask: np.ndarray, s_local: tuple, k: int) -> list:
    sr, sc = s_local
    if cmask[sr // k, sc // k]:
        return [(0.0, sr // k, sc // k)]
    sh, sw = sub_mask.shape
    max_d, q, vis, found = 3 * k, deque([(0, sr, sc)]), {(sr, sc)}, {}
    while q:
        d, cr, cc = q.popleft()
        key = (cr // k, cc // k)
        if cmask[key]:
            found.setdefault(key, d / float(k))
            continue
        if d < max_d:
            _push_bfs_4(q, vis, sub_mask, d, cr, cc, sh, sw)
    return [(val, kr, kc) for (kr, kc), val in found.items()]


def _target_in_mask(sub_mask: np.ndarray, tr: int, tc: int, sh: int, sw: int) -> bool:
    return 0 <= tr < sh and 0 <= tc < sw and bool(sub_mask[tr, tc])


def _coarse_targets_for(sub_mask: np.ndarray, cmask: np.ndarray, local_targets, k: int):
    if not local_targets:
        return None
    sh, sw = sub_mask.shape
    out = set()
    for tr, tc in local_targets:
        if _target_in_mask(sub_mask, tr, tc, sh, sw):
            out.update((kr, kc) for _d, kr, kc in _seed_coarse_from_fine(sub_mask, cmask, (tr, tc), k))
    return out or None


def _propagate_boundary_dists(up: np.ndarray, sub_mask: np.ndarray, steps: int) -> np.ndarray:
    if not np.any(sub_mask & (~np.isfinite(up))):
        return np.where(sub_mask, up, np.inf)
    cur = np.where(sub_mask, up, np.inf).astype(np.float32, copy=False)
    for _ in range(steps):
        p = np.pad(cur, 1, constant_values=np.float32(np.inf))
        nd = np.minimum(cur, np.minimum(np.minimum(p[:-2, 1:-1], p[2:, 1:-1]), np.minimum(p[1:-1, :-2], p[1:-1, 2:])) + np.float32(1.0))
        nxt = np.where(sub_mask, nd, np.float32(np.inf))
        if np.array_equal(nxt, cur):
            break
        cur = nxt
    return cur.astype(np.float64)


def _snap_start_in_mask(mask: np.ndarray, start_rc: tuple):
    h, w = mask.shape
    sr, sc = int(round(start_rc[0])), int(round(start_rc[1]))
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
    loc_t = {(tr - r_lo, tc - c_lo) for tr, tc in targets if r_lo <= tr <= r_hi and c_lo <= tc <= c_hi} if targets else None
    return r_lo, r_hi, c_lo, c_hi, loc_t


def _solve_coarse_dijkstra(sub_mask: np.ndarray, s_loc: tuple, loc_t, k: int) -> np.ndarray:
    cmask = _pool_mask_all(sub_mask, k)
    seeds = _seed_coarse_from_fine(sub_mask, cmask, s_loc, k)
    if not seeds:
        return _flat_dijkstra_8(sub_mask, [(0.0, s_loc[0], s_loc[1])], targets=loc_t)
    dist_c = _flat_dijkstra_8(cmask, seeds, targets=_coarse_targets_for(sub_mask, cmask, loc_t, k))
    up = np.repeat(np.repeat(dist_c, k, axis=0), k, axis=1)[: sub_mask.shape[0], : sub_mask.shape[1]] * float(k)
    if sub_mask[s_loc]:
        up[s_loc] = 0.0
    return _propagate_boundary_dists(up, sub_mask, 3 * k)


def downsample_dijkstra_grid(
    mask: np.ndarray, start_rc: tuple, res: float, coarse_res: float = 0.05,
    bound_box: tuple = None, targets: set = None,
) -> np.ndarray:
    """Barrier-safe coarse (.all()-pooled) 8-connected Dijkstra with fine boundary propagation."""
    out = np.full(mask.shape, np.inf, dtype=np.float64)
    s = _snap_start_in_mask(mask, start_rc)
    if s is None:
        return out
    r_lo, r_hi, c_lo, c_hi, loc_t = _sub_bounds_and_targets(mask, s, bound_box, targets)
    sub_mask, s_loc = mask[r_lo : r_hi + 1, c_lo : c_hi + 1], (s[0] - r_lo, s[1] - c_lo)
    k = max(1, int(round(float(coarse_res) / max(1e-4, float(res)))))
    out[r_lo : r_hi + 1, c_lo : c_hi + 1] = (
        _flat_dijkstra_8(sub_mask, [(0.0, s_loc[0], s_loc[1])], targets=loc_t)
        if k <= 1 else _solve_coarse_dijkstra(sub_mask, s_loc, loc_t, k)
    )
    return out


def extract_boundary_cells(cells: np.ndarray, h: int, w: int) -> np.ndarray:
    """Return subset of `cells` that have at least one 4-neighbor outside the set."""
    mask = np.zeros((h, w), dtype=bool)
    rs, cs = cells[:, 0], cells[:, 1]
    mask[rs, cs] = True
    is_bnd = np.zeros(len(cells), dtype=bool)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = rs + dr, cs + dc
        oob = (nr < 0) | (nr >= h) | (nc < 0) | (nc >= w)
        inb = ~oob
        is_bnd |= oob
        if np.any(inb):
            is_bnd[inb] |= ~mask[nr[inb], nc[inb]]
    return cells[is_bnd]


def _enqueue_rad_cells(mask: np.ndarray, vis: np.ndarray, q: deque, cr: int, cc: int, h: int, w: int, rad: int) -> None:
    for nr in range(max(0, cr - rad), min(h, cr + rad + 1)):
        for nc in range(max(0, cc - rad), min(w, cc + rad + 1)):
            if mask[nr, nc] and not vis[nr, nc]:
                vis[nr, nc] = True
                q.append((nr, nc))


def bfs_radius_component(mask: np.ndarray, vis: np.ndarray, r0: int, c0: int, rad: int = 2) -> list:
    """Collect a connected component using a Chebyshev radius-`rad` neighborhood BFS."""
    h, w = mask.shape
    comp, q = [], deque([(r0, c0)])
    vis[r0, c0] = True
    while q:
        cr, cc = q.popleft()
        comp.append((cr, cc))
        _enqueue_rad_cells(mask, vis, q, cr, cc, h, w, rad)
    return comp
