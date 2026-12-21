# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Resolution-independent grid morphology, distance transforms, and coarse Dijkstra helpers."""

from collections import deque
import heapq
import math

import numpy as np

try:
    from scipy import ndimage as _ndi
except ImportError:
    _ndi = None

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


def _pool_mask_any(mask: np.ndarray, k: int) -> np.ndarray:
    h, w = mask.shape
    hc, wc = int(math.ceil(h / float(k))), int(math.ceil(w / float(k)))
    ph, pw = hc * k - h, wc * k - w
    padded = np.pad(mask, ((0, ph), (0, pw)), mode="constant", constant_values=False) if (ph or pw) else mask
    return padded.reshape(hc, k, wc, k).any(axis=(1, 3))


def _relax_coarse_nbrs(cmask: np.ndarray, dist_c: np.ndarray, pq: list, cr: int, cc: int, d: float):
    hc, wc = cmask.shape
    for dr, dc, cost in _NBRS_8:
        nr, nc = cr + dr, cc + dc
        if not (0 <= nr < hc and 0 <= nc < wc and cmask[nr, nc]):
            continue
        if dr != 0 and dc != 0 and not (cmask[cr + dr, cc] and cmask[cr, cc + dc]):
            continue
        nd = d + cost
        if nd < dist_c[nr, nc] - 1e-9:
            dist_c[nr, nc] = nd
            heapq.heappush(pq, (nd, nr, nc))


def downsample_dijkstra_grid(mask: np.ndarray, start_rc: tuple, res: float, coarse_res: float = 0.05) -> np.ndarray:
    """Run full-map 8-connected Dijkstra on a coarse pooled grid and upsample distances (in cells)."""
    h, w = mask.shape
    k = max(1, int(round(float(coarse_res) / max(1e-4, float(res)))))
    cmask = _pool_mask_any(mask, k)
    hc, wc = cmask.shape
    sr = min(hc - 1, max(0, int(round(start_rc[0] / float(k)))))
    sc = min(wc - 1, max(0, int(round(start_rc[1] / float(k)))))
    rows, cols = np.where(cmask)
    if len(rows) == 0:
        return np.full((h, w), np.inf, dtype=np.float64)
    if not cmask[sr, sc]:
        idx = int(np.argmin((rows - sr) ** 2 + (cols - sc) ** 2))
        sr, sc = int(rows[idx]), int(cols[idx])
    dist_c = np.full((hc, wc), np.inf, dtype=np.float64)
    dist_c[sr, sc] = 0.0
    pq = [(0.0, sr, sc)]
    while pq:
        d, cr, cc = heapq.heappop(pq)
        if d <= dist_c[cr, cc] + 1e-9:
            _relax_coarse_nbrs(cmask, dist_c, pq, cr, cc, d)
    up = np.repeat(np.repeat(dist_c, k, axis=0), k, axis=1)[:h, :w] * float(k)
    return np.where(mask, up, np.inf)
