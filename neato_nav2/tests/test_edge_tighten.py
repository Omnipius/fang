#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for wall-hugging leg-aware edging, lollipop snipping, and gentle corner handling."""

import math
import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from coverage_planner import plan_coverage
from planner.edge_planner import _annotate_edge_corners, _expand_kinematic_edge_waypoints
from planner.edge_tighten import tighten_edge_ring


class EdgeTightenTests(unittest.TestCase):
    def _write_pgm(self, path: str, arr: np.ndarray) -> None:
        Image.fromarray(arr, "L").save(path, format="PPM")

    def test_wall_hugging_edge_passes_behind_interior_leg_cluster(self):
        with tempfile.TemporaryDirectory() as td:
            h, w, res = 160, 160, 0.02
            nav = np.full((h, w), 205, dtype=np.uint8)
            nav[10:150, 10:150] = 254
            nav[9, 10:150] = nav[150, 10:150] = nav[10:150, 9] = nav[10:150, 150] = 0
            disp = nav.copy()
            # 12-leg cluster in south-east area leaving a 0.48 m corridor (24 px) behind south & east walls.
            for rr in (76, 94, 112):
                for cc in (62, 80, 98, 116):
                    disp[rr : rr + 2, cc : cc + 2] = 0
            p_nav, p_disp = os.path.join(td, "map.pgm"), os.path.join(td, "map_display.pgm")
            self._write_pgm(p_nav, nav)
            self._write_pgm(p_disp, disp)
            meta = {"resolution": res, "origin": [0.0, 0.0, 0.0], "width": w, "height": h}
            zones = [{"id": "d", "name": "Dining", "polygon": [[0.2, 0.2], [3.0, 0.2], [3.0, 3.0], [0.2, 3.0]]}]
            plan = plan_coverage(zones, meta, p_nav, os.path.join(td, "no_ko.pgm"), start_xy=(0.45, 0.45), display_pgm=p_disp, live_env_pgm=os.path.join(td, "no_live.pgm"), all_zones=zones)
            self.assertEqual(plan["stats"]["furniture_loop_count"], 0)
            edge_wps = plan["zone_plans"][0]["edge_waypoints"]
            self.assertTrue(any(wp["y"] <= 0.45 and 1.2 <= wp["x"] <= 2.4 for wp in edge_wps), "Edging skipped south wall behind legs")
            self.assertTrue(any(wp["x"] >= 2.72 and 0.6 <= wp["y"] <= 1.8 for wp in edge_wps), "Edging skipped east wall behind legs")

    def test_wall_hugging_edge_ducks_between_wall_legs_and_back_to_wall(self):
        with tempfile.TemporaryDirectory() as td:
            h, w, res = 180, 140, 0.02
            nav = np.full((h, w), 205, dtype=np.uint8)
            nav[10:170, 10:130] = 254
            nav[9, 10:130] = nav[170, 10:130] = nav[10:170, 9] = nav[10:170, 130] = 0
            disp = nav.copy()
            # Two-leg bookcase along west wall with wide interior gap + end-table leg slightly south-east.
            disp[45:47, 25:27] = 0
            disp[85:87, 25:27] = 0
            disp[112:114, 34:36] = 0
            p_nav, p_disp = os.path.join(td, "map.pgm"), os.path.join(td, "map_display.pgm")
            self._write_pgm(p_nav, nav)
            self._write_pgm(p_disp, disp)
            meta = {"resolution": res, "origin": [0.0, 0.0, 0.0], "width": w, "height": h}
            zones = [{"id": "lr", "name": "LR", "polygon": [[0.2, 0.2], [2.6, 0.2], [2.6, 3.4], [0.2, 3.4]]}]
            plan = plan_coverage(zones, meta, p_nav, os.path.join(td, "no_ko.pgm"), start_xy=(1.5, 1.5), display_pgm=p_disp, live_env_pgm=os.path.join(td, "no_live.pgm"), all_zones=zones)
            edge_wps = plan["zone_plans"][0]["edge_waypoints"]
            # Must duck back close to west wall (x <= 0.44) between bookcase legs (y ~ 1.9..2.5) AND south of bookcase (y ~ 0.8..1.6).
            self.assertTrue(any(wp["x"] <= 0.44 and 1.9 <= wp["y"] <= 2.5 for wp in edge_wps), "Did not duck under bookcase to west wall")
            self.assertTrue(any(wp["x"] <= 0.44 and 0.6 <= wp["y"] <= 1.6 for wp in edge_wps), "Did not return to west wall between bookcase and end table")

    def test_tighten_edge_ring_snips_360_leg_lollipop_and_preserves_wall_corners(self):
        h, w, res = 120, 120, 0.02
        edge_mask = np.ones((h, w), dtype=bool)
        solid_dist_m = np.full((h, w), 0.165, dtype=np.float32)
        solid_dist_m[20:100, 20:100] = 0.60
        leg_dist_m = np.full((h, w), 0.90, dtype=np.float32)
        # Isolated leg near (24, 80) creating a 360-deg lollipop hanging into the room.
        for r in range(15, 48):
            for c in range(65, 95):
                leg_dist_m[r, c] = math.hypot(r - 24, c - 80) * res
        ring = [
            (10.0, 10.0), (10.0, 77.0),
            (22.0, 72.0), (32.0, 72.0), (36.0, 80.0), (32.0, 88.0), (22.0, 88.0),
            (10.0, 83.0), (10.0, 110.0), (110.0, 110.0), (110.0, 10.0), (10.0, 10.0),
        ]
        tctx = {"solid_dist_m": solid_dist_m, "leg_dist_m": leg_dist_m, "wall_offset_m": 0.165, "tight_leg_m": 0.183}
        out = tighten_edge_ring(ring, edge_mask, tctx, res=res)
        self.assertLess(len(out), len(ring))
        for corner in ((10.0, 10.0), (10.0, 110.0), (110.0, 110.0), (110.0, 10.0)):
            self.assertIn(corner, out)
        self.assertFalse(any(p[0] >= 30.0 and p[1] >= 70.0 and p[1] <= 90.0 for p in out))

    def test_gentle_diagonal_leg_bend_skips_corner_reverse_ticks(self):
        h, w, res = 120, 120, 0.02
        obs_dist = np.full((h, w), 0.50, dtype=np.float32)
        solid_obs = np.zeros((h, w), dtype=bool)
        edge_safe = np.ones((h, w), dtype=bool)
        # Closed loop with 4 real 90-deg corners + one gentle ~40-deg diagonal bend along the bottom edge.
        pts = [(0.2, 0.2), (1.0, 0.2), (1.3, 0.45), (1.6, 0.2), (2.2, 0.2), (2.2, 2.0), (0.2, 2.0), (0.2, 0.2)]
        wps = _annotate_edge_corners(
            [{"x": x, "y": y, "yaw": 0.0, "zone_id": "z", "zone_name": "Z", "phase": "edge"} for x, y in pts],
            inside_backup_m=0.075, outside_backup_max_m=0.19,
        )
        exp = _expand_kinematic_edge_waypoints(wps, obs_dist, solid_obs, edge_safe, res, 0.0, 0.0, h, w, {}, ref_xy=(0.6, 0.2))
        revs = [w for w in exp if w.get("phase") == "edge_rev"]
        # Gentle bend points near (1.0, 0.2), (1.3, 0.45), (1.6, 0.2) must NOT emit reverse ticks.
        self.assertFalse(any(0.95 <= w["x"] <= 1.65 and w["y"] <= 0.55 for w in revs), f"Unexpected reverse tick on gentle bend: {revs}")
        # Real 90-deg corners must still emit reverse backups.
        self.assertGreaterEqual(len(revs), 3)


if __name__ == "__main__":
    unittest.main()
