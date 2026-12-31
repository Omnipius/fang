# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Cached live-map diff helpers with shifted small-obstacle deduplication for reachability."""

from collections import OrderedDict
import threading

import numpy as np

from planner.live_map_prep import _drop_stale_shifted_legs, _solid_added_live, _split_solid_and_small_obs

_DIFF_LOCK = threading.Lock()
_DIFF_CACHE = OrderedDict()
_DIFF_CACHE_MAX = 8


def _diff_lru_get(key):
    with _DIFF_LOCK:
        val = _DIFF_CACHE.get(key)
        if val is not None:
            _DIFF_CACHE.move_to_end(key)
        return val


def _diff_lru_put(key, val):
    with _DIFF_LOCK:
        _DIFF_CACHE[key] = val
        while len(_DIFF_CACHE) > _DIFF_CACHE_MAX:
            _DIFF_CACHE.popitem(last=False)
    return val


def _stale_static_small_legs(base_arr: np.ndarray, live_arr: np.ndarray, res: float) -> np.ndarray:
    empty = np.zeros(base_arr.shape, dtype=bool)
    static_free = base_arr >= 230
    _, added_small = _solid_added_live(static_free & (live_arr < 100), res=res)
    if not np.any(added_small):
        return empty
    _, static_small = _split_solid_and_small_obs(base_arr < 100, empty, res=res)
    if not np.any(static_small):
        return empty
    kept_small = _drop_stale_shifted_legs(static_small, live_arr, added_small, res)
    return static_small & (~kept_small)


def _compute_live_diff_pair(base_arr: np.ndarray, live_arr: np.ndarray, res: float) -> tuple:
    live_added = (base_arr >= 100) & (live_arr < 100)
    stale_static = _stale_static_small_legs(base_arr, live_arr, res)
    live_cleared = ((base_arr < 230) & (live_arr >= 230)) | (live_arr == 255) | stale_static
    return live_added, live_cleared


def cached_live_diff_masks(base_arr: np.ndarray, live_arr, res: float, base_sig, live_sig) -> tuple:
    """Return (live_added, live_cleared) masks, dropping stale shifted static small-obstacle cells."""
    if live_arr is None:
        empty = np.zeros(base_arr.shape, dtype=bool)
        return empty, empty
    key = (base_sig, live_sig, round(float(res), 4))
    hit = _diff_lru_get(key)
    if hit is not None:
        return hit
    return _diff_lru_put(key, _compute_live_diff_pair(base_arr, live_arr, float(res)))
