# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for deterministic kinematic_sim and kinematic_sim_helpers."""

import math
import os
import tempfile
import unittest

import numpy as np
from PIL import Image

from ros_stubs import install_ros_stubs

install_ros_stubs()
import kinematic_sim as ks  # noqa: E402
import kinematic_sim_helpers as ksh  # noqa: E402


def _write_room_pgm(td: str, h: int = 80, w: int = 80, res: float = 0.05) -> tuple:
    arr = np.full((h, w), 254, dtype=np.uint8)
    arr[:2, :] = arr[-2:, :] = arr[:, :2] = arr[:, -2:] = 0
    arr[35:45, 35:45] = 0
    map_p = os.path.join(td, "map.pgm")
    ko_p = os.path.join(td, "keepout.pgm")
    ko = np.full((h, w), 254, dtype=np.uint8)
    ko[10:18, 10:18] = 0
    Image.fromarray(arr, mode="L").save(map_p, format="PPM")
    Image.fromarray(ko, mode="L").save(ko_p, format="PPM")
    meta = {"resolution": res, "origin": [0.0, 0.0, 0.0]}
    return map_p, ko_p, meta


class KinematicSimHelperTests(unittest.TestCase):
    def test_clamp_percentile_and_deviation_stats(self):
        self.assertEqual(ksh.clamp(-1.0, 0.0, 2.0), 0.0)
        self.assertEqual(ksh.clamp(5.0, 0.0, 2.0), 2.0)
        self.assertEqual(ksh.clamp(1.2, 0.0, 2.0), 1.2)
        self.assertEqual(ksh.percentile([], 50), 0.0)
        self.assertEqual(ksh.percentile([2.0, 4.0, 6.0], 50), 4.0)
        self.assertAlmostEqual(ksh.percentile([1.0, 3.0], 25), 1.5, places=4)
        empty = ksh._deviation_stats([])
        self.assertEqual((empty["sample_count"], empty["sim_mean_cm"]), (0, 0.0))
        filled = ksh._deviation_stats([2.0, 4.0, 8.0, 12.0])
        self.assertEqual(filled["sample_count"], 4)
        self.assertAlmostEqual(filled["sim_mean_cm"], 6.5, places=1)
        self.assertAlmostEqual(filled["le5_pct"], 50.0, places=1)
        self.assertAlmostEqual(filled["le10_pct"], 75.0, places=1)

    def test_compute_solid_obstacles_filters_small_leg(self):
        obs = np.zeros((60, 60), dtype=bool)
        obs[10:20, 10:20] = True  # 100 cells * 0.0025 = 0.25 m^2 -> solid
        obs[40:42, 40:42] = True  # 4 cells * 0.0025 = 0.01 m^2 -> leg
        solid = ksh.compute_solid_obstacles(obs, res=0.05)
        self.assertTrue(bool(solid[15, 15]))
        self.assertFalse(bool(solid[41, 41]))

    def test_load_sim_maps_applies_keepout_and_handles_missing(self):
        with tempfile.TemporaryDirectory() as td:
            map_p, ko_p, meta = _write_room_pgm(td)
            m_no_ko = ksh.load_sim_maps(map_p, meta, keepout_pgm="")
            m_ko = ksh.load_sim_maps(map_p, meta, keepout_pgm=ko_p)
            self.assertEqual((m_ko["h"], m_ko["w"]), (80, 80))
            self.assertTrue(bool(m_no_ko["safe_cells"][14, 14]))
            self.assertFalse(bool(m_ko["safe_cells"][14, 14]))
            self.assertTrue(bool(m_ko["solid_obs"][40, 40]))

    def test_find_carrot_point_single_mid_multi_and_end(self):
        cx, cy, cte, idx = ksh.find_carrot_point([(1.0, 2.0)], 1.0, 2.3, 0, 0.26)
        self.assertAlmostEqual(cte, 0.3, places=4)
        self.assertEqual((cx, cy, idx), (1.0, 2.0, 0))
        poly = [(0.0, 0.0), (0.2, 0.0), (0.6, 0.0)]
        cx2, cy2, cte2, idx2 = ksh.find_carrot_point(poly, 0.05, 0.02, 0, 0.26)
        self.assertGreater(cx2, 0.20)
        self.assertAlmostEqual(cy2, 0.0, places=4)
        self.assertAlmostEqual(cte2, 0.02, places=4)
        self.assertEqual(idx2, 0)
        # Past end returns final point
        cxe, cye, _ctee, _ie = ksh.find_carrot_point(poly, 0.58, 0.0, 5, 0.26)
        self.assertEqual((cxe, cye), (0.6, 0.0))
        # Zero-length segment handled safely
        cxz, cyz, _, _ = ksh.find_carrot_point([(0.0, 0.0), (0.0, 0.0), (1.0, 0.0)], 0.0, 0.0, 0, 0.26)
        self.assertGreater(cxz, 0.1)
        self.assertAlmostEqual(cyz, 0.0, places=4)

    def test_point_to_seg_dist_handles_degenerate_and_clamped(self):
        self.assertAlmostEqual(ks._point_to_seg_dist(3.0, 4.0, 0.0, 0.0, 0.0, 0.0), 5.0, places=5)
        self.assertAlmostEqual(ks._point_to_seg_dist(2.0, 1.0, 0.0, 0.0, 1.0, 0.0), math.sqrt(2.0), places=5)
        self.assertAlmostEqual(ks._point_to_seg_dist(0.5, 0.3, 0.0, 0.0, 1.0, 0.0), 0.3, places=5)


class KinematicSimRunnerTests(unittest.TestCase):
    def _make_runner(self, td: str):
        map_p, ko_p, meta = _write_room_pgm(td)
        maps = ksh.load_sim_maps(map_p, meta, keepout_pgm=ko_p)
        runner = ks._KinematicRunner(
            maps["obs_dist_m"], maps["solid_obs"], maps["safe_cells"],
            maps["res"], maps["ox"], maps["oy"], maps["h"], maps["w"], {},
        )
        return runner, maps, map_p, ko_p, meta

    def test_rotate_move_linear_and_collision_recording(self):
        with tempfile.TemporaryDirectory() as td:
            runner, _maps, _mp, _kp, _meta = self._make_runner(td)
            runner.set_pose(0.6, 0.6, 0.0)
            runner.rotate_to(math.pi * 0.5, "edge", "z1", (0.6, 0.6, 0.6, 0.6))
            self.assertAlmostEqual(runner.th, math.pi * 0.5, delta=0.06)
            runner.move_linear(0.005, 0.06, "edge", "z1", (0.6, 0.6, 0.6, 0.6))
            runner.move_linear(0.25, 0.08, "edge", "z1", (0.6, 0.6, 0.6, 0.9))
            self.assertGreater(runner.y, 0.78)
            # Trigger IR falloff check when reversing away from empty center
            runner.move_linear(-0.10, 0.06, "edge_rev", "z1", (0.6, 0.8, 0.6, 0.7), stop_on_ir_falloff=True)
            # Force collision logging dedup + far-away log
            runner.x, runner.y = 2.0, 2.0
            runner._maybe_record_collision(-0.05, "stripe", "z1")
            runner._maybe_record_collision(-0.05, "stripe", "z1")
            self.assertEqual(len(runner.collisions), 1)
            runner.t_s += 5.0
            runner._maybe_record_collision(-0.05, "stripe", "z1")
            self.assertEqual(len(runner.collisions), 2)

    def test_edge_plane_rotate_flag_and_transit_between(self):
        with tempfile.TemporaryDirectory() as td:
            runner, maps, _mp, _kp, _meta = self._make_runner(td)
            runner.set_pose(0.5, 0.5, 0.0)
            self.assertTrue(runner._update_rotate_flag(False, 1.2, False))
            self.assertFalse(runner._update_rotate_flag(True, 0.1, False))
            self.assertTrue(runner._update_rotate_flag(True, 0.5, False))
            self.assertFalse(runner._update_rotate_flag(True, 1.2, True))
            runner.vx = 0.05
            self.assertEqual(runner._rotate_cmd(0.5, "clean"), (0.0, 0.0))
            runner.vx = 0.0
            self.assertLess(runner._rotate_cmd(-0.5, "transit")[1], 0.0)
            runner.follow_polyline([], "clean", "stripe", "z1", (0, 0, 0, 0))
            # Transit around the central obstacle box (1.75..2.25, 1.75..2.25)
            ksh.transit_between(runner, maps, 3.2, 3.2, "z1")
            self.assertLess(math.hypot(runner.x - 3.2, runner.y - 3.2), 0.15)
            rep = ksh.build_sim_report(runner)
            self.assertGreater(rep["summary"]["dist_m"], 2.0)
            self.assertGreater(rep["summary"]["sample_count"], 5)

    def test_simulate_plan_runs_edge_furniture_and_stripes(self):
        with tempfile.TemporaryDirectory() as td:
            _runner, _maps, map_p, ko_p, meta = self._make_runner(td)
            plan = {
                "zone_plans": [{
                    "zone_id": "z1",
                    "edge_waypoints": [
                        {"x": 0.6, "y": 0.6, "yaw": 0.0, "action": "drive", "phase": "edge"},
                        {"x": 1.2, "y": 0.6, "yaw": 0.0, "action": "drive", "phase": "edge"},
                        {"x": 1.2, "y": 0.6, "yaw": 1.57, "action": "rotate", "phase": "edge"},
                        {"x": 1.2, "y": 0.5, "yaw": 1.57, "action": "reverse", "phase": "edge_rev", "dist_m": 0.08},
                        {"x": 1.2, "y": 1.0, "yaw": 1.57, "action": "drive", "phase": "edge"},
                    ],
                    "furniture_edge_waypoints": [[
                        {"x": 1.0, "y": 1.2, "yaw": 0.0, "action": "drive", "phase": "furniture"},
                        {"x": 1.4, "y": 1.2, "yaw": 0.0, "action": "drive", "phase": "furniture"},
                    ]],
                    "stripe_waypoints": [
                        {"x": 0.8, "y": 3.0, "yaw": 0.0, "action": "drive", "phase": "stripe"},
                        {"x": 0.8, "y": 3.0, "yaw": 0.0, "action": "rotate", "phase": "stripe_turn"},
                        {"x": 1.6, "y": 3.0, "yaw": 0.0, "action": "drive", "phase": "stripe"},
                        {"x": 3.2, "y": 1.0, "yaw": -1.0, "action": "drive", "phase": "stripe"},
                    ],
                }],
            }
            rep = ks.simulate_plan(plan, map_p, meta, keepout_pgm=ko_p, start_xy=(0.5, 0.5), start_yaw=0.0)
            self.assertIn("summary", rep)
            self.assertIn("sim_path", rep)
            self.assertGreater(rep["summary"]["dist_m"], 3.0)
            self.assertGreater(rep["summary"]["dur_s"], 10.0)
            self.assertGreater(len(rep["sim_path"]), 10)
            # Empty stripes branch
            rep_e = ks.simulate_plan({"zone_plans": [{"zone_id": "z2", "stripe_waypoints": []}]}, map_p, meta, start_xy=(0.5, 0.5))
            self.assertEqual(rep_e["summary"]["dist_m"], 0.0)


if __name__ == "__main__":
    unittest.main()
