#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for light, general furniture-leg cleanup and LiDAR whisker suppression."""

import os
import sys
import unittest

import numpy as np

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from map_cleaner import reconstruct_multilayer_maps
from map_furniture_layers import apply_furniture_sensor_layers
from map_leg_cleanup import _extract_components_8conn, clean_leg_clusters


def _stamp_row(mask: np.ndarray, r: int, c0: int, row: str) -> None:
    for dc, ch in enumerate(row):
        if ch == "#":
            mask[r, c0 + dc] = True


def _stamp_pattern(mask: np.ndarray, r0: int, c0: int, pattern: list) -> None:
    for dr, row in enumerate(pattern):
        _stamp_row(mask, r0 + dr, c0, row)


def _comp_shapes(mask: np.ndarray) -> list:
    shapes = []
    for pts in _extract_components_8conn(mask):
        ys = [p[0] for p in pts]
        xs = [p[1] for p in pts]
        cy, cx = sum(ys) / len(ys), sum(xs) / len(xs)
        shapes.append((round(cy, 1), round(cx, 1), len(pts), max(ys) - min(ys) + 1, max(xs) - min(xs) + 1))
    return sorted(shapes)


class TestLegCleanup(unittest.TestCase):
    def test_splinters_pruned_while_isolated_and_bar_end_checked(self):
        legs = np.zeros((60, 60), dtype=bool)
        nav_free = np.ones((60, 60), dtype=bool)
        # Real chair leg near (20, 20) plus grazing 1-px splinter 3 px (6 cm) away.
        legs[20:22, 20:22] = True
        legs[20, 24] = True
        # Long bar (16x4 cm = 8x2 px) with 1-px splinter 2 px (4 cm) off its far end.
        legs[32:34, 10:26] = True
        legs[32, 28] = True
        # Standalone isolated 1-px leg far away (40+ cm).
        legs[50, 50] = True

        clean, removed, count = clean_leg_clusters(legs, nav_free, resolution=0.02)
        self.assertEqual(count, 3)
        self.assertFalse(clean[20, 24])
        self.assertTrue(removed[20, 24])
        self.assertFalse(clean[32, 28])
        self.assertTrue(removed[32, 28])
        self.assertTrue(clean[50, 50])
        self.assertEqual(int(clean[19:23, 19:23].sum()), 4)

    def test_seam_split_table_and_chair_leg_blob(self):
        legs = np.zeros((40, 40), dtype=bool)
        nav_free = np.ones((40, 40), dtype=bool)
        # SE table + South chair L-touched via 1-px bridge at col 3->4.
        _stamp_pattern(legs, 10, 10, [
            "#.......",
            "####....",
            "########",
            "....####",
            "....###.",
            "....##..",
        ])
        clean, _removed, count = clean_leg_clusters(legs, nav_free, resolution=0.02)
        self.assertEqual(count, 2)
        sizes = sorted(s[2] for s in _comp_shapes(clean))
        self.assertEqual(sizes, [4, 9])

    def test_waist_split_paired_chair_legs(self):
        legs = np.zeros((40, 40), dtype=bool)
        nav_free = np.ones((40, 40), dtype=bool)
        _stamp_pattern(legs, 8, 8, [
            ".##.",
            "####",
            "##..",
            "###.",
            "##..",
        ])
        _stamp_pattern(legs, 8, 22, [
            "###.",
            "####",
            ".##.",
            "##..",
            "###.",
            "###.",
        ])
        clean, _removed, count = clean_leg_clusters(legs, nav_free, resolution=0.02)
        self.assertEqual(count, 4)
        for _cy, _cx, n, bh, bw in _comp_shapes(clean):
            self.assertEqual((n, bh, bw), (4, 2, 2))

    def test_solid_posts_hollow_rings_bars_and_whiskered_leg_preserved(self):
        legs = np.zeros((90, 90), dtype=bool)
        nav_free = np.ones((90, 90), dtype=bool)
        # Solid 6x6 cm table leg (3x3 at 2 cm/px) must stay 3x3 (not shrink to 2x2).
        legs[5:8, 5:8] = True
        # Solid 10x10 cm post (5x5), 16x8 cm bench foot (4x8), 12x4 cm bar (2x6).
        legs[5:10, 15:20] = True
        legs[5:9, 28:36] = True
        legs[5:7, 44:50] = True
        # Hollow 12x12 cm ring (6x6 outline).
        _stamp_pattern(legs, 20, 5, [
            "######",
            "#....#",
            "#....#",
            "#....#",
            "#....#",
            "######",
        ])
        # Solid 5x3 leg with 1-px side whiskers (must NOT false waist-split).
        _stamp_pattern(legs, 20, 20, [
            "#####",
            ".###.",
            ".###.",
            "#####",
            ".###.",
        ])
        # Pinched elongated bar with aspect >= 2.2 (must NOT split).
        _stamp_pattern(legs, 20, 35, [
            "##.##.##",
            "########",
            ".#..#...",
        ])
        # Long couch-end bar (6x16 = 12x32 cm).
        legs[40:46, 10:26] = True
        orig_preserved = legs.copy()

        clean, _removed, count = clean_leg_clusters(legs, nav_free, resolution=0.02)
        self.assertEqual(count, 8)
        np.testing.assert_array_equal(clean[5:8, 5:8], orig_preserved[5:8, 5:8])
        np.testing.assert_array_equal(clean[5:10, 15:20], orig_preserved[5:10, 15:20])
        np.testing.assert_array_equal(clean[5:9, 28:36], orig_preserved[5:9, 28:36])
        np.testing.assert_array_equal(clean[5:7, 44:50], orig_preserved[5:7, 44:50])
        np.testing.assert_array_equal(clean[20:26, 5:11], orig_preserved[20:26, 5:11])
        np.testing.assert_array_equal(clean[20:23, 35:43], orig_preserved[20:23, 35:43])
        np.testing.assert_array_equal(clean[40:46, 10:26], orig_preserved[40:46, 10:26])
        # Whiskered solid leg keeps row 21 intact (no false split).
        self.assertEqual(int(clean[21, 20:25].sum()), 3)

    def test_1cm_preserves_2x2_leg_and_close_occ_and_avoids_bloat(self):
        legs = np.zeros((60, 60), dtype=bool)
        nav_free = np.ones((60, 60), dtype=bool)
        close_occ = np.zeros((60, 60), dtype=bool)
        # Real 2x2 cm leg 6 cm away from a larger 4x4 cm leg (must survive at 1 cm/px).
        legs[20:22, 20:22] = True
        legs[20:24, 28:32] = True
        # 1-px splinter confirmed by close_occ (must survive).
        legs[20, 35] = True
        close_occ[20, 35] = True
        # 2-px cluster (must NOT bloat 8x to 4x4 cm).
        legs[40, 40:42] = True
        # Solid 6x6 cm table leg (6x6 px at 1 cm/px -> stays 6x6).
        legs[40:46, 10:16] = True

        clean, _removed, count = clean_leg_clusters(legs, nav_free, resolution=0.01, close_occ=close_occ)
        self.assertEqual(count, 5)
        self.assertEqual(int(clean[20:22, 20:22].sum()), 4)
        self.assertTrue(clean[20, 35])
        self.assertEqual(int(clean[38:44, 38:44].sum()), 2)
        self.assertEqual(int(clean[40:46, 10:16].sum()), 36)

    def test_bypass_at_3cm_and_5cm_and_empty_and_border_leg(self):
        empty = np.zeros((20, 20), dtype=bool)
        c, r, n = clean_leg_clusters(empty, np.ones((20, 20), dtype=bool), resolution=0.02)
        self.assertEqual((n, int(c.sum()), int(r.sum())), (0, 0, 0))

        legs = np.zeros((20, 20), dtype=bool)
        nav_free = np.ones((20, 20), dtype=bool)
        legs[0:2, 0:2] = True
        for res in (0.03, 0.05):
            clean, removed, count = clean_leg_clusters(legs, nav_free, resolution=res)
            self.assertEqual(count, 1)
            np.testing.assert_array_equal(clean, legs)
            self.assertEqual(int(removed.sum()), 0)

    def test_lidar_suppresses_open_floor_whiskers_keeps_close_occ_and_no_synth_squares(self):
        raw = np.full((120, 120), 205, dtype=np.uint8)
        raw[10:110, 10:110] = 254
        raw[9:11, 10:110] = 0
        raw[109:111, 10:110] = 0
        raw[10:110, 9:11] = 0
        raw[10:110, 109:111] = 0
        close_occ = np.zeros_like(raw, dtype=bool)
        # Open-floor chair leg with grazing tail (well away from walls).
        raw[40:42, 40:42] = 0
        raw[42, 42] = 0
        raw[43, 43] = 0
        # Leg with one corner missing in raw (lidar must NOT synthesize pixel (40, 25)).
        raw[40, 24] = 0
        raw[41, 24:26] = 0
        # Close-range confirmed splinter near leg (must survive in lidar).
        raw[40, 46] = 0
        close_occ[40, 46] = True
        # Wall-adjacent reflection 1 px (2 cm) from north wall.
        raw[11:13, 60:64] = 0
        # Coffee-table style solid island (unknown interior with lidar hit inside).
        raw[65:85, 60:90] = 205
        raw[72:76, 70:78] = 0

        out = reconstruct_multilayer_maps(raw, resolution=0.02, close_occ=close_occ)
        ir = np.full(raw.shape, 205, dtype=np.uint8)
        apply_furniture_sensor_layers(raw, out["nav"], out["lidar"], ir, out["islands"], resolution=0.02, display_arr=out["display"])

        self.assertEqual(int(out["display"][43, 43]), 254)
        self.assertEqual(int(out["lidar"][43, 43]), 254)
        self.assertEqual(int(out["lidar"][40, 25]), 254)
        self.assertEqual(int(out["lidar"][40, 46]), 0)
        self.assertEqual(int(out["lidar"][11, 61]), 0)
        self.assertEqual(int(out["lidar"][73, 72]), 0)


if __name__ == "__main__":
    unittest.main()
