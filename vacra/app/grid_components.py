# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""C-accelerated 4-connected grid labeling, largest component, and exterior flood helpers."""

from collections import deque

import numpy as np

try:
    from scipy import ndimage as _ndi
except ImportError:
    _ndi = None

_CROSS_4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


def _enqueue_if_open(mask: np.ndarray, labels: np.ndarray, q: deque, lid: int, r: int, c: int, h: int, w: int) -> None:
    if 0 <= r < h and 0 <= c < w and mask[r, c] and labels[r, c] == 0:
        labels[r, c] = lid
        q.append((r, c))


def _bfs_fill_label(mask: np.ndarray, labels: np.ndarray, lid: int, y0: int, x0: int) -> None:
    h, w, q = mask.shape[0], mask.shape[1], deque([(y0, x0)])
    labels[y0, x0] = lid
    while q:
        cy, cx = q.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            _enqueue_if_open(mask, labels, q, lid, cy + dy, cx + dx, h, w)


def _label_components_py(mask: np.ndarray) -> tuple:
    labels, lid = np.zeros(mask.shape, dtype=np.int32), 0
    rs, cs = np.nonzero(mask)
    for y0, x0 in zip(rs.tolist(), cs.tolist()):
        if labels[y0, x0] == 0:
            lid += 1
            _bfs_fill_label(mask, labels, lid, y0, x0)
    return labels, lid


def label_components_4(mask: np.ndarray) -> tuple:
    """Return (int32 labels, count) for 4-connected True cells using scipy when available."""
    bm = np.asarray(mask, dtype=bool)
    if bm.size == 0 or not np.any(bm):
        return np.zeros(bm.shape, dtype=np.int32), 0
    if _ndi is not None:
        lbl, n = _ndi.label(bm, structure=_CROSS_4)
        return lbl.astype(np.int32, copy=False), int(n)
    return _label_components_py(bm)


def largest_component_4(mask: np.ndarray) -> np.ndarray:
    """Return boolean mask of the largest 4-connected True component."""
    labels, n = label_components_4(mask)
    if n <= 0:
        return np.zeros(mask.shape, dtype=bool)
    counts = np.bincount(labels.ravel())[1:]
    best_id = int(np.argmax(counts)) + 1
    return labels == best_id


def exterior_flood_4(free_mask: np.ndarray) -> np.ndarray:
    """Return boolean mask of non-free cells 4-connected to the image border."""
    not_free = ~np.asarray(free_mask, dtype=bool)
    labels, n = label_components_4(not_free)
    if n <= 0:
        return np.zeros(not_free.shape, dtype=bool)
    edges = np.concatenate((labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]))
    border_ids = np.unique(edges[edges > 0])
    if border_ids.size == 0:
        return np.zeros(not_free.shape, dtype=bool)
    return np.isin(labels, border_ids)
