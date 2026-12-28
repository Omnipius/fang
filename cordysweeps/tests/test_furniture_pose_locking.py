# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for rigid furniture pose locking, static-hit confirmation, and shift guards."""

import unittest
import numpy as np

from furniture_island_match import (
    _accept_shift,
    _collect_shifted_islands,
    _maybe_lock_unmoved,
    _orig_boundary_hit_bool,
)


def _is_rect_edge(r: int, c: int, r0: int, r1: int, c0: int, c1: int) -> bool:
    return r in (r0, r1 - 1) or c in (c0, c1 - 1)


def _make_rect_island(iid: int, r0: int, r1: int, c0: int, c1: int) -> dict:
    cells = np.array([(r, c) for r in range(r0, r1) for c in range(c0, c1)], dtype=np.int32)
    bnd = np.array([(r, c) for r, c in cells if _is_rect_edge(r, c, r0, r1, c0, c1)], dtype=np.int32)
    return {"id": iid, "cells": cells, "boundary": bnd, "area": len(cells)}


def _fill_static_hits(shc: np.ndarray, bnd: np.ndarray, r_edge: int, c_edge: int) -> None:
    for r, c in bnd:
        if r == r_edge or c == c_edge:
            shc[r, c] = 3


class FurniturePoseLockingTests(unittest.TestCase):
    def test_orig_boundary_hit_bool_includes_static_hits(self):
        isl = _make_rect_island(1, 10, 18, 10, 18)
        hit_near = np.zeros((40, 40), dtype=bool)
        shc = np.zeros((40, 40), dtype=np.int32)
        shc[10, 10:18] = 2
        self.assertGreaterEqual(int(np.sum(_orig_boundary_hit_bool(isl["boundary"], hit_near, shc))), 8)

    def test_unmoved_island_locks_from_static_hit_counts(self):
        isl = _make_rect_island(2, 10, 18, 10, 18)
        hit_near = np.zeros((40, 40), dtype=bool)
        free_mask = np.zeros((40, 40), dtype=bool)
        shc = np.zeros((40, 40), dtype=np.int32)
        _fill_static_hits(shc, isl["boundary"], 10, 10)
        locked, cands = {}, {}
        for _ in range(3):
            _maybe_lock_unmoved(isl, locked, cands, hit_near, free_mask, 0.05, static_hit_counts=shc)
        self.assertIn(2, locked)
        self.assertFalse(locked[2]["shifted"])

    def test_confirmed_island_refuses_shift_under_grazing_clearing(self):
        isl = _make_rect_island(3, 10, 18, 10, 18)
        h, w = 40, 40
        hit_mask, hit_near = np.zeros((h, w), dtype=bool), np.zeros((h, w), dtype=bool)
        free_mask, struct_mask = np.zeros((h, w), dtype=bool), np.zeros((h, w), dtype=bool)
        shc = np.zeros((h, w), dtype=np.int32)
        _fill_static_hits(shc, isl["boundary"], 10, 10)
        free_mask[17, 10:18] = True
        hit_mask[10:18, 22] = True
        hit_near[10:18, 21:24] = True
        shifted, _p, _s, _a = _collect_shifted_islands(
            [isl], hit_mask, hit_near, free_mask, struct_mask, h, w,
            max_shift=9, min_gain=4.0, static_hit_counts=shc, res=0.05,
        )
        self.assertEqual(shifted, [])

    def test_accept_shift_rejects_worse_boundary_support(self):
        self.assertFalse(_accept_shift(2, 0, 0.0, 10.0, 6.0, 8, 24, 6, 10, min_fc=3, min_area_fc=5, static_near_0=10))
        self.assertTrue(_accept_shift(2, 0, 0.0, 10.0, 6.0, 8, 24, 12, 10, min_fc=3, min_area_fc=5, static_near_0=10))

    def test_moved_island_without_orig_confirmation_still_shifts(self):
        isl = _make_rect_island(4, 10, 16, 10, 16)
        h, w = 40, 40
        hit_mask, hit_near = np.zeros((h, w), dtype=bool), np.zeros((h, w), dtype=bool)
        free_mask, struct_mask = np.zeros((h, w), dtype=bool), np.zeros((h, w), dtype=bool)
        free_mask[10:16, 10:16] = True
        for r in range(10, 16):
            hit_mask[r, 15] = hit_mask[r, 20] = True
        for c in range(15, 21):
            hit_mask[10, c] = hit_mask[15, c] = True
        hit_near[9:17, 14:22] = hit_mask[9:17, 14:22]
        shifted, _p, _s, _a = _collect_shifted_islands(
            [isl], hit_mask, hit_near, free_mask, struct_mask, h, w,
            max_shift=9, min_gain=6.0, res=0.05,
        )
        self.assertEqual(len(shifted), 1)
        self.assertGreaterEqual(shifted[0]["dc"], 4)
