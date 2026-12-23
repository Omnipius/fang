# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for ghost-line pruning, specular wall-front closing, bumper bump-outs, and wall-bow straightening."""

import os
import sys
import time
import unittest

import numpy as np

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from ros_stubs import install_ros_stubs  # noqa: E402

install_ros_stubs()
from map_cleaner import reconstruct_multilayer_maps  # noqa: E402
from map_layers import IR_AGREES, IR_CLOSER_LOW, rasterize_bumper_overhangs, rebuild_layers_from_clean  # noqa: E402
from map_wall_features import (  # noqa: E402
    close_unvisited_wall_recesses,
    prune_wall_ghost_lines,
)
from poly_regularize import _regularize_poly  # noqa: E402


def _make_room(h: int, w: int, margin: int = 12) -> np.ndarray:
    arr = np.full((h, w), 205, dtype=np.uint8)
    arr[margin : h - margin, margin : w - margin] = 254
    arr[margin, margin : w - margin] = 0
    arr[h - margin - 1, margin : w - margin] = 0
    arr[margin : h - margin, margin] = 0
    arr[margin : h - margin, w - margin - 1] = 0
    return arr


class WallFeaturesTests(unittest.TestCase):
    def test_bowed_wall_straightens_while_3_pane_sliding_door_stays_stepped(self):
        bow = [
            [20, 120], [20, 40],
            [36, 40], [36, 38],
            [85, 38], [85, 37],
            [90, 37], [90, 36],
            [115, 36], [115, 38],
            [135, 38], [135, 120],
        ]
        out = _regularize_poly(bow, tol_deg=15.0, resolution=0.02)
        self.assertEqual(sorted({y for x, y in out if y < 80}), [38])

        # 3-pane sliding glass door with 4 cm (2 px) steps across 70 cm (35 px) panes -> stays 3 panes.
        door = [
            [10, 120], [10, 40],
            [45, 40], [45, 38],
            [80, 38], [80, 36],
            [115, 36], [115, 120],
        ]
        out_door = _regularize_poly(door, tol_deg=15.0, resolution=0.02)
        self.assertEqual(sorted({y for x, y in out_door if y < 80}), [36, 38, 40])

    def test_monotone_corner_staircase_straightens_to_90_deg(self):
        stair = [
            [100, 80], [30, 80],
            [30, 77], [29, 77],
            [29, 74], [28, 74],
            [28, 68], [27, 68],
            [27, 59], [26, 59],
            [26, 20], [100, 20],
        ]
        out = _regularize_poly(stair, tol_deg=15.0, resolution=0.02)
        self.assertEqual(sorted({x for x, y in out if x < 50}), [26])

    def test_specular_range_closes_nav_to_lidar_line_and_keeps_lidar_hits(self):
        arr = _make_room(140, 140, margin=15)
        close = np.zeros_like(arr, dtype=bool)
        vis = np.zeros_like(arr, dtype=bool)
        arr[40, 15:22] = 0
        close[40, 15:22] = True
        for r in range(48, 86, 3):
            arr[r, 21] = 0
            close[r, 21] = True
        vis[:, 30:] = True
        rec = reconstruct_multilayer_maps(arr, resolution=0.02, close_occ=close, visited_mask=vis)
        self.assertTrue(bool(np.all(rec["nav"][42:82, 18:22] != 254)))
        self.assertTrue(bool(np.any(rec["nav"][42:82, 21] < 100)))
        self.assertGreaterEqual(int(np.sum(rec["lidar"][48:86, 21] < 100)), 5)

    def test_two_wine_fridges_glass_bleed_gap_gt_2r1d_closes_collinearly(self):
        arr = _make_room(160, 140, margin=15)
        close = np.zeros_like(arr, dtype=bool)
        vis = np.zeros_like(arr, dtype=bool)
        # 12 px (24 cm > 2*r_1d = 16 cm) glass bleed pocket (20 cm deep <= 25 cm max_depth) between collinear faces at c=32.
        arr[28:39, 15:33] = 205
        arr[28:39, 32] = 0
        arr[51:86, 15:33] = 205
        arr[51:86, 32] = 0
        close[28:39, 32] = True
        close[51:86, 32] = True
        vis[:, 38:] = True
        free, occ = arr >= 230, arr < 100
        ext = np.zeros_like(free)
        ext[:, :23] = True
        ext[28:39, 15:33] = True
        ext[51:86, 15:33] = True
        _, _, closed = close_unvisited_wall_recesses(free, ext, occ, close, vis, 0.02)
        self.assertTrue(bool(np.all(closed[39:51, 23:33])))

    def test_powder_nw_ghost_line_removed_at_2cm_and_1cm_without_hurting_cabinet_end(self):
        arr2 = _make_room(160, 160, margin=20)
        close2 = np.zeros_like(arr2, dtype=bool)
        arr2[30:42, 23] = 0
        arr2[43:53, 23] = 0
        close2[30:53, 23] = True
        # 2 cm/px perpendicular 4 cm cabinet end tab protruding from west wall (r=90, c=21..22)
        arr2[90, 21:23] = 0
        close2[90, 21:23] = True
        rec2 = reconstruct_multilayer_maps(arr2, resolution=0.02, close_occ=close2)
        self.assertTrue(bool(np.all(rec2["nav"][32:52, 23] >= 230)))
        self.assertEqual(int(np.sum(rec2["nav"][90, 21:23] < 100)), 2)

        # 1 cm/px: ghost line removed, 4x1 cm (r=90..93) cabinet end kept, sparse 3-hit line kept.
        arr1 = _make_room(220, 220, margin=20)
        close1 = np.zeros_like(arr1, dtype=bool)
        arr1[30:52, 24] = 0
        close1[30:52, 24] = True
        arr1[90:94, 21] = 0
        close1[90:94, 21] = True
        for rr in (130, 136, 142):
            arr1[rr, 24] = 0
        free1, occ1 = arr1 >= 230, arr1 < 100
        ext1 = np.zeros_like(free1)
        ext1[:, :21] = True
        ghost1 = prune_wall_ghost_lines(occ1, free1, ext1, 0.01)
        self.assertTrue(bool(np.all(ghost1[30:52, 24])))
        self.assertFalse(bool(np.any(ghost1[90:94, 21])))
        self.assertFalse(bool(np.any(ghost1[130:143, 24])))

    def test_entryway_console_and_bumper_guards_with_real_disk_radius(self):
        h, w, res = 160, 140, 0.02
        arr = _make_room(h, w, margin=15)
        close = np.zeros_like(arr, dtype=bool)
        vis = np.zeros_like(arr, dtype=bool)
        # Console projecting from c=15 to c=35 (r=50..100), recessed under-shelf at c=30..34.
        arr[50:58, 15:36] = 205
        arr[58:96, 15:30] = 205
        arr[96:101, 15:31] = 205
        arr[50:58, 35] = 0
        close[50:58, 35] = True
        vis[:, 42:] = True
        feats = [{"id": "ovh_1", "kind": "bumper_overhang", "x": 35 * res, "y": (h - 1 - 100) * res, "radius_m": 0.045, "hits": 2, "runs_seen": 1}]
        bumper = rasterize_bumper_overhangs(feats, h, w, res, 0.0, 0.0, min_hits=2)
        free, occ = arr >= 230, arr < 100
        ext = np.zeros_like(free)
        ext[:, :16] = True
        ext[50:58, 15:36] = True
        ext[58:96, 15:30] = True
        ext[96:101, 15:31] = True
        _, _, closed = close_unvisited_wall_recesses(free, ext, occ, close, vis, res, bumper_mask=bumper)
        self.assertTrue(bool(np.all(closed[58:100, 31:36])))
        # Must NOT bloat outward past c=35 by +radius_m (4.5 cm).
        self.assertFalse(bool(np.any(closed[:, 36:])))

        # Freestanding bumper-tapped box 20 cm (10 px) off flat wall must NOT weld to the wall.
        ext_flat = np.zeros_like(free)
        ext_flat[:, :16] = True
        box_f = [{"id": "ovh_2", "kind": "bumper_overhang", "x": 26 * res, "y": (h - 1 - 80) * res, "radius_m": 0.045, "hits": 2, "runs_seen": 1}]
        b_box = rasterize_bumper_overhangs(box_f, h, w, res, 0.0, 0.0, min_hits=2)
        _, _, closed_box = close_unvisited_wall_recesses(free, ext_flat, np.zeros_like(free), None, vis, res, bumper_mask=b_box)
        self.assertFalse(bool(np.any(closed_box)))

    def test_no_solid_wall_1px_bloat_and_no_1cm_rear_leg_weld(self):
        # 3 m wall at c=15 (res=0.01) with 1 notch at r=150 and 2 stray hits at c=16.
        arr = _make_room(340, 120, margin=15)
        close = np.zeros_like(arr, dtype=bool)
        free, occ = arr >= 230, arr < 100
        ext = np.zeros_like(free)
        ext[:, :16] = True
        ext[150, 15] = False
        occ[10, 16] = close[10, 16] = True
        occ[250, 16] = close[250, 16] = True
        _, _, closed = close_unvisited_wall_recesses(free, ext, occ, close, None, 0.01)
        self.assertFalse(bool(np.any(closed[:, 16])))

        # Two 3 cm rear legs 30 cm apart, 5 cm off west wall at 1 cm/px -> must NOT weld to wall.
        arr2 = _make_room(200, 160, margin=20)
        close2 = np.zeros_like(arr2, dtype=bool)
        for ry in (80, 113):
            arr2[ry : ry + 3, 25:28] = 0
            close2[ry : ry + 3, 25:28] = True
        free2, occ2 = arr2 >= 230, arr2 < 100
        ext2 = np.zeros_like(free2)
        ext2[:, :21] = True
        _, _, closed2 = close_unvisited_wall_recesses(free2, ext2, occ2, close2, None, 0.01)
        self.assertFalse(bool(np.any(closed2)))

    def test_vectorized_wall_recess_perf_1000x1000_1cm(self):
        free = np.ones((1000, 1000), dtype=bool)
        ext = np.zeros((1000, 1000), dtype=bool)
        ext[:, :20] = True
        occ = np.zeros((1000, 1000), dtype=bool)
        occ[100:900:5, 25] = True
        t0 = time.perf_counter()
        close_unvisited_wall_recesses(free, ext, occ, occ, None, 0.01)
        self.assertLess(time.perf_counter() - t0, 1.0)

    def test_solid_ottoman_with_drift_rim_has_no_ir_lidar_disagreement(self):
        import tempfile
        from PIL import Image
        arr = _make_room(180, 180, margin=15)
        # Solid 76x76 cm ottoman (38x38 px at 2 cm/px) with a 6 cm (3 px) drift-shifted inner rim.
        arr[40:78, 40:78] = 205
        arr[40, 40:78] = arr[77, 40:78] = arr[40:78, 40] = arr[40:78, 77] = 0
        arr[43, 44:72] = 0
        # Open-shelf coffee table (70x140 cm = 35x70 px) with real central 50% shelf returns.
        arr[100:135, 40:110] = 205
        arr[100, 40:110] = arr[134, 40:110] = arr[100:135, 40] = arr[100:135, 109] = 0
        arr[114:120, 68:74] = 0
        rec = reconstruct_multilayer_maps(arr, resolution=0.02)
        otto = [i for i in rec["islands"] if i["bbox"][1] < 90][0]
        table = [i for i in rec["islands"] if i["bbox"][0] >= 95][0]
        self.assertFalse(otto["is_overhang_shelf"])
        self.assertTrue(table["is_overhang_shelf"])
        with tempfile.TemporaryDirectory() as td:
            rebuild_layers_from_clean(rec["lidar"], rec["display"], td, 0.02, 0.0, 0.0, raw_arr=arr, islands=rec["islands"])
            ir = np.array(Image.open(os.path.join(td, "map_ir.pgm")))
            lid = np.array(Image.open(os.path.join(td, "map_lidar.pgm")))
            self.assertFalse(bool(np.any(ir[40:78, 40:78] == IR_CLOSER_LOW)))
            self.assertTrue(bool(np.all(ir[40, 40:78] == IR_AGREES)))
            self.assertGreaterEqual(int(np.sum(lid[114:120, 68:74] < 100)), 20)


if __name__ == "__main__":
    unittest.main()
