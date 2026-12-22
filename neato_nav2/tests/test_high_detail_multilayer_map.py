# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for 1 cm/px mapping, cabinet-end preservation, near-wall legs, and multi-layer furniture."""

import math
import os
import sys
import tempfile
import unittest

import numpy as np

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from ros_stubs import install_ros_stubs  # noqa: E402

install_ros_stubs()
from driver.remap_2cm_builder import Remap2cmBuilder  # noqa: E402
from driver.slam_realtime import RealtimeMappingTracker, deskew_scan_points  # noqa: E402
from map_cleaner import reconstruct_multilayer_maps  # noqa: E402
from map_furniture_layers import _has_interior_raw_occ, regularize_interior_island  # noqa: E402
from map_layers import IR_CLOSER_LOW, IR_RECESSED, rebuild_layers_from_clean  # noqa: E402
from map_ray_prune import prune_ray_bleed_lobes  # noqa: E402


def _make_room(h: int, w: int, margin: int = 20):
    arr = np.full((h, w), 205, dtype=np.uint8)
    arr[margin : h - margin, margin : w - margin] = 254
    arr[margin, margin : w - margin] = 0
    arr[h - margin - 1, margin : w - margin] = 0
    arr[margin : h - margin, margin] = 0
    arr[margin : h - margin, w - margin - 1] = 0
    return arr


def _room_scan(rx: float, ry: float, rth: float, half_w: float = 2.5, half_h: float = 2.0) -> list:
    out = [float("inf")] * 360
    for d in range(360):
        a = rth + math.radians(d)
        ca, sa = math.cos(a), math.sin(a)
        cands = []
        if ca > 1e-5:
            cands.append((half_w - rx) / ca)
        elif ca < -1e-5:
            cands.append((-half_w - rx) / ca)
        if sa > 1e-5:
            cands.append((half_h - ry) / sa)
        elif sa < -1e-5:
            cands.append((-half_h - ry) / sa)
        r = min(cands) if cands else float("inf")
        if 0.16 <= r <= 4.2:
            out[d] = r
    return out


class HighDetailMultilayerMapTests(unittest.TestCase):
    def test_1cm_cabinet_end_4x1cm_protrusion_preserved(self):
        arr = _make_room(260, 260, margin=20)
        close = np.zeros_like(arr, dtype=bool)
        # 4 cm wide x 1 cm deep cabinet-end protrusion on west wall (x=21, y=100..103)
        arr[100:104, 21] = 0
        close[100:104, 21] = True
        rec = reconstruct_multilayer_maps(arr, resolution=0.01, close_occ=close)
        # All 4 pixels of the 4x1 cm protrusion must remain occupied on both nav and lidar.
        self.assertEqual(int(np.sum(rec["nav"][100:104, 21] < 100)), 4)
        self.assertEqual(int(np.sum(rec["lidar"][100:104, 21] < 100)), 4)

    def test_near_wall_4_leg_clusters_preserved_on_nav_and_lidar(self):
        arr = _make_room(300, 300, margin=20)
        close = np.zeros_like(arr, dtype=bool)
        # Barstool / couch 4-leg footprint with rear legs only 2 cm (2 px) from north wall (y=20)
        legs = [(22, 100), (22, 130), (52, 100), (52, 130)]
        for ly, lx in legs:
            arr[ly : ly + 2, lx : lx + 2] = 0
            close[ly : ly + 2, lx : lx + 2] = True
        rec = reconstruct_multilayer_maps(arr, resolution=0.01, close_occ=close)
        for ly, lx in legs:
            self.assertTrue(bool(np.any(rec["display"][ly : ly + 2, lx : lx + 2] < 100)))
            self.assertTrue(bool(np.any(rec["lidar"][ly : ly + 2, lx : lx + 2] < 100)))
        self.assertGreaterEqual(rec["stats"]["leg_clusters"], 4)

    def test_small_rectangular_garbage_can_and_dense_coffee_table_shelf(self):
        arr = _make_room(260, 260, margin=20)
        close = np.zeros_like(arr, dtype=bool)
        vis = np.zeros_like(arr, dtype=bool)
        # Kitchen garbage can (30x40 cm at 2 cm/px = 15x20 px) separated by 8 cm (4 px) from north wall
        arr[25:45, 80:95] = 205
        arr[25, 80:95] = 0
        arr[44, 80:95] = 0
        arr[25:45, 80] = 0
        arr[25:45, 94] = 0
        close[25:45, 80:95] = True
        # Coffee table (60x100 cm at 2 cm/px = 30x50 px) with dense shelf (<10% free inside)
        arr[110:160, 120:150] = 205
        arr[110, 120:150] = 0
        arr[159, 120:150] = 0
        arr[110:160, 120] = 0
        arr[110:160, 149] = 0
        # Irregular internal shelf LiDAR return (18 occ cells) and small free pocket (6% free)
        arr[120:126, 128:131] = 0
        arr[135:142, 130:139] = 254
        rec = reconstruct_multilayer_maps(arr, resolution=0.02, close_occ=close, visited_mask=vis)
        # Garbage can stays separated from north wall (row 21-24 stays free)
        self.assertTrue(bool(np.any(rec["nav"][21:25, 82:93] >= 230)))
        self.assertGreaterEqual(rec["stats"]["nested_furniture_count"], 2)
        with tempfile.TemporaryDirectory() as td:
            rebuild_layers_from_clean(
                rec["lidar"], rec["display"], td, 0.02, 0.0, 0.0,
                raw_arr=arr, islands=rec["islands"], specular_mask=rec["specular_mask"],
            )
            from PIL import Image
            lid = np.array(Image.open(os.path.join(td, "map_lidar.pgm")))
            nav = np.array(Image.open(os.path.join(td, "map.pgm")))
            # Coffee table perimeter is crisp in nav, AND internal shelf returns preserved in lidar!
            self.assertTrue(bool(np.all(nav[110, 120:150] < 100)))
            self.assertGreaterEqual(int(np.sum(lid[120:126, 128:131] < 100)), 12)

    def test_ir_layer_marks_discrepancy_when_nav_has_barrier_without_lidar(self):
        with tempfile.TemporaryDirectory() as td:
            nav = _make_room(100, 100, margin=10)
            lid = nav.copy()
            # Simulate wall-inset barrier (e.g. overhang/bench edge) visible on nav but absent in lidar
            nav[50, 30:45] = 0
            lid[50, 30:45] = 254
            rebuild_layers_from_clean(lid, nav, td, 0.02, 0.0, 0.0)
            from PIL import Image
            ir = np.array(Image.open(os.path.join(td, "map_ir.pgm")))
            self.assertTrue(bool(np.any(ir[50, 30:45] == IR_CLOSER_LOW)))

    def test_1cm_builder_expands_past_22m_and_realtime_tracker_locks(self):
        b = Remap2cmBuilder(resolution=0.01)
        s0 = _room_scan(0.0, 0.0, 0.0)
        lx, ly, _, _ = deskew_scan_points(s0, 0.0, 0.0, 5.0, False)
        for _ in range(16):
            self.assertTrue(b.integrate_deskewed_scan(0.0, 0.0, 0.0, lx, ly))
        for px in (5.0, 9.0, 13.0, 17.0, 20.0):
            self.assertTrue(b.ensure_dynamic_bounds(px, 0.0, reach_m=2.0))
        self.assertGreater(b.w, 2200)
        tr = RealtimeMappingTracker()
        res = tr.align_and_score(b, lx, ly, (0.04, -0.03, math.radians(5.0)), wide=False)
        self.assertTrue(res["accepted"])
        self.assertLess(abs(res["x"]), 0.03)
        self.assertLess(abs(res["y"]), 0.03)
        self.assertLess(abs(res["th"]), math.radians(2.5))

    def test_bleed_stem_and_10cm_glass_gap_not_restored(self):
        arr = _make_room(260, 260, margin=20)
        # Create a 10 cm (5 px at 2 cm/px) gap in the north wall leading to a small unwalled bleed lobe
        arr[20, 120:125] = 254
        arr[5:20, 118:127] = 254
        pruned_free, _spec, stats = prune_ray_bleed_lobes(arr, resolution=0.02)
        self.assertGreaterEqual(stats["pruned_lobes"], 1)
        self.assertFalse(bool(np.any(pruned_free[5:21, 118:127])))

    def test_1cm_builder_no_scan2_realloc_and_axis_independent_cap(self):
        b = Remap2cmBuilder(resolution=0.01)
        self.assertTrue(b.ensure_dynamic_bounds(0.0, 0.0, reach_m=4.2))
        self.assertEqual((b.h, b.w), (1000, 1000))
        self.assertTrue(b.ensure_dynamic_bounds(0.0, 0.0, reach_m=4.2))
        self.assertEqual((b.h, b.w), (1000, 1000))
        # Clamp width to max_dim (3200) and verify height still expands independently.
        b.w = 3200
        b.h = 1000
        b.log_odds = np.zeros((b.h, b.w), dtype=np.float32)
        b.obs_mask = np.zeros((b.h, b.w), dtype=bool)
        b.close_hits = np.zeros((b.h, b.w), dtype=np.int32)
        b.barrier_contra = np.zeros((b.h, b.w), dtype=np.uint8)
        b.visited_mask = np.zeros((b.h, b.w), dtype=bool)
        b.ir_recessed_hits = np.zeros((b.h, b.w), dtype=np.uint16)
        b.ir_passthrough_hits = np.zeros((b.h, b.w), dtype=np.uint16)
        b.ir_closer_hits = np.zeros((b.h, b.w), dtype=np.uint16)
        self.assertTrue(b._expand_arrays(200, 0, 0, 200))
        self.assertEqual(b.w, 3200)
        self.assertEqual(b.h, 1200)

    def test_small_round_island_and_isolated_interior_specks(self):
        arr = _make_room(120, 120, margin=10)
        # 22x22 cm (22x22 px at 1 cm) circle with single center raw hit — must not score 4 corners.
        yy, xx = np.ogrid[0:120, 0:120]
        disk = (yy - 60) ** 2 + (xx - 60) ** 2 <= 10 ** 2
        pts = list(zip(*np.where(disk)))
        unk_pts = [p for p in pts]
        arr[59:62, 59:62] = 0
        info = regularize_interior_island(arr, unk_pts, [(60, 60)], resolution=0.01)
        self.assertFalse(info["snapped_rect"])
        # Four isolated 1-px specks inside a solid 40x40 cm ottoman must NOT trigger shelf mode.
        otto = _make_room(100, 100, margin=5)
        otto[30:70, 30:70] = 205
        for ry, rx in ((42, 42), (42, 58), (58, 42), (58, 58)):
            otto[ry, rx] = 0
        self.assertFalse(_has_interior_raw_occ(otto, (30, 69, 30, 69), 0.01))

    def test_specular_mask_marks_ir_recessed_before_nav_lidar_diff(self):
        with tempfile.TemporaryDirectory() as td:
            nav = _make_room(80, 80, margin=10)
            lid = nav.copy()
            nav[40, 25:35] = 0
            lid[40, 25:35] = 254
            spec = np.zeros_like(nav, dtype=bool)
            spec[40, 25:35] = True
            rebuild_layers_from_clean(lid, nav, td, 0.02, 0.0, 0.0, specular_mask=spec)
            from PIL import Image
            ir = np.array(Image.open(os.path.join(td, "map_ir.pgm")))
            # Specular mask applies to IR_AGREES; since lid[40,25:35]==254 it's IR_UNOBSERVED -> IR_CLOSER_LOW.
            # On cells where lid==0 & spec==True (so IR_AGREES initially), specular_mask must yield IR_RECESSED.
            lid2 = nav.copy()
            rebuild_layers_from_clean(lid2, nav, td, 0.02, 0.0, 0.0, specular_mask=spec)
            ir2 = np.array(Image.open(os.path.join(td, "map_ir.pgm")))
            self.assertTrue(bool(np.all(ir2[40, 25:35] == IR_RECESSED)))
            self.assertTrue(bool(np.all(ir[40, 25:35] == IR_CLOSER_LOW)))


if __name__ == "__main__":
    unittest.main()
