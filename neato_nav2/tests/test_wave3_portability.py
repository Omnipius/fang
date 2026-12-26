# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for Wave 3 250 m2 scaling, generalization, and symmetric dock detection."""

import math
import os
import tempfile
import unittest

import numpy as np
from PIL import Image

from ros_stubs import install_ros_stubs

install_ros_stubs()

from driver.chamfer_match import ChamferMatchMixin
from driver.dock_controller import DockControllerMixin
from driver import dock_geometry as dg
from driver.live_env_helpers import build_border_and_free_halo
from grid_components import exterior_flood_4, label_components_4, largest_component_4
import local_replan as lr
from map_clean_helpers import quad_opp_err
from map_furniture_radial import detect_radial_clusters, near_tripod_nbrs
from map_glass_panels import _panel_spans_ok, _panels_monotone_stepped, is_flush_coplanar_glass
from map_ray_prune import _keep_stage_a_comp
from planner.stripe_planner import _room_orthogonal_angles
from planner.zone_order import _boundary_cells_rc
from poly_regularize import _snap_edge_hv


class _FakeDockCtrl(DockControllerMixin):
    def __init__(self, ranges, rear_deg=180.0):
        self.last_ranges = ranges
        self.dock_rear_angle_deg = rear_deg


class ScalingAndGridTests(unittest.TestCase):
    def test_grid_components_and_halo(self):
        mask = np.zeros((10, 10), dtype=bool)
        mask[1:3, 1:3] = True
        mask[5:9, 5:9] = True
        lbl, n = label_components_4(mask)
        self.assertEqual(n, 2)
        self.assertEqual(int(np.count_nonzero(largest_component_4(mask))), 16)
        self.assertEqual(int(np.count_nonzero(lbl > 0)), 20)
        free = np.zeros((12, 12), dtype=bool)
        free[2:10, 2:10] = True
        free[4:8, 4:8] = False  # interior island
        ext = exterior_flood_4(free)
        self.assertTrue(ext[0, 0])
        self.assertFalse(ext[5, 5])
        empty_ext = exterior_flood_4(np.ones((4, 4), dtype=bool))
        self.assertFalse(np.any(empty_ext))
        big_free = np.zeros((80, 80), dtype=bool)
        big_free[40, 40] = True
        _b1, _b2, halo = build_border_and_free_halo(big_free, 80, 80, 0.05)
        self.assertTrue(halo[40, 60])
        self.assertFalse(halo[0, 0])

    def test_global_chamfer_coarse_pyramid(self):
        small = {"h": 200, "w": 200, "res": 0.05, "ox": 0.0, "oy": 0.0, "free": np.ones((200, 200), dtype=bool)}
        large = {"h": 600, "w": 600, "res": 0.02, "ox": 0.0, "oy": 0.0, "free": np.ones((600, 600), dtype=bool)}
        _sx, _sy, syaws, _pw, _tk = ChamferMatchMixin._chamfer_search_grid(small, 0.0, 0.0, 0.0, force_global=True)
        _lx, _ly, lyaws, _lpw, _ltk = ChamferMatchMixin._chamfer_search_grid(large, 0.0, 0.0, 0.0, force_global=True)
        self.assertEqual(len(syaws), 24)
        self.assertEqual(len(lyaws), 18)

    def test_pgm_cache_and_boundary_sampling(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "m.pgm")
            Image.fromarray(np.full((10, 10), 254, dtype=np.uint8)).save(p)
            a1 = lr.load_pgm_gray(p)
            a1[0, 0] = 0
            a2 = lr.load_pgm_gray(p)
            self.assertEqual(int(a2[0, 0]), 254)
        box = np.zeros((20, 20), dtype=bool)
        box[2:18, 2:18] = True
        rs, _cs = _boundary_cells_rc(box)
        self.assertLess(len(rs), int(np.count_nonzero(box)))


class FloorplanGlassFurnitureTests(unittest.TestCase):
    def test_diagonal_wall_preservation_and_sweep_angles(self):
        bay = [[0.0, 0.0], [30.0, 30.0], [60.0, 30.0], [60.0, 60.0]]
        _snap_edge_hv(bay, 0, tol_deg=15.0, resolution=0.05)
        self.assertAlmostEqual(bay[1][0], 30.0, places=3)
        self.assertAlmostEqual(bay[1][1], 30.0, places=3)
        noisy = [[0.0, 0.0], [20.0, 1.5], [20.0, 20.0], [0.0, 20.0]]
        _snap_edge_hv(noisy, 0, tol_deg=15.0, resolution=0.05)
        self.assertAlmostEqual(noisy[0][1], noisy[1][1], places=3)
        th = math.radians(22.0)
        c, s = math.cos(th), math.sin(th)
        rect = [(0.0, 0.0), (4.0 * c, 4.0 * s), (4.0 * c - 2.0 * s, 4.0 * s + 2.0 * c), (-2.0 * s, 2.0 * c)]
        angs = _room_orthogonal_angles(rect, 0.05, -5.0, -5.0, 200)
        grid_th = math.pi - th
        self.assertTrue(any(abs(a - grid_th) < math.radians(3.0) for a in angs))

    def test_glass_panels_flush_and_narrow(self):
        self.assertTrue(_panel_spans_ok([(0, 25), (25, 50)], res=0.02))
        self.assertTrue(is_flush_coplanar_glass([10, 10, 10], res=0.02))
        self.assertFalse(_panels_monotone_stepped([10, 10, 10], res=0.02))
        self.assertTrue(_panels_monotone_stepped([10, 12, 14], res=0.02))

    def test_expanded_furniture_radial_and_ray_prune(self):
        self.assertIsNotNone(quad_opp_err([2.20, 0.95, 2.20, 0.95]))
        res = 0.02
        nodes = [
            {"i": k, "y": 50.0 + (0.28 / res) * math.sin(2.0 * math.pi * k / 5.0),
             "x": 50.0 + (0.28 / res) * math.cos(2.0 * math.pi * k / 5.0), "n": 4, "d": 3, "bar": False}
            for k in range(5)
        ]
        used = set()
        found = detect_radial_clusters(nodes, res, used)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0][1], "radial")
        self.assertEqual(len(used), 5)
        many = [{"i": k, "y": float(k * 20), "x": 0.0} for k in range(40)]
        self.assertLessEqual(len(near_tripod_nbrs(many, many[0], 0.02)), 12)
        self.assertTrue(_keep_stage_a_comp(np.ones((5, 5), dtype=bool), (slice(0, 5), slice(0, 5)), 0.70, 0.60, None))
        self.assertFalse(_keep_stage_a_comp(np.ones((5, 5), dtype=bool), (slice(0, 5), slice(0, 5)), 0.70, 0.25, None))


class SymmetricDockTests(unittest.TestCase):
    def test_left_wall_dock_and_dynamic_rear_sector(self):
        ranges = [3.0] * 360
        for d in range(155, 206):
            ranges[d] = 0.45 / max(0.2, math.cos(math.radians(d - 180)))
        for d in range(55, 125):
            ranges[d] = 0.30 / max(0.2, math.sin(math.radians(d)))
        ok, d_wall, _yaw, _n, side = dg._fit_side_wall(ranges, 0.20, 0.0)
        self.assertTrue(ok)
        self.assertEqual(side, "left")
        self.assertAlmostEqual(d_wall, 0.30, delta=0.05)
        rot_ranges = [3.0] * 360
        for d in range(135, 166):
            rot_ranges[d] = 0.20
        ctrl = _FakeDockCtrl(rot_ranges, rear_deg=150.0)
        self.assertTrue(ctrl._rear_tight_fwd_open())
        fb = dg._measure_rear_fallback(rot_ranges, 150.0)
        self.assertIsNotNone(fb)
        self.assertAlmostEqual(fb[0], 0.20, delta=0.03)


if __name__ == "__main__":
    unittest.main()
