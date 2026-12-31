#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit and coverage tests for ~75% robot-width sweep endpoint insets and brush-front trimming."""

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

from planner.plan_builder import plan_coverage
from planner.pocket_planner import _stamp_polyline
from planner.sweep_trim_helpers import compute_edge_sweep_inset_m, trim_ordered_runs_against_covered
from robot_profiles import VACUUM_MODEL_PRESETS


def _synthetic_room_hall_plan(td: str) -> dict:
    res, h, w = 0.02, 200, 260
    arr = np.full((h, w), 0, dtype=np.uint8)
    arr[30:180, 20:150] = 254
    arr[72:120, 150:240] = 254
    map_pgm = os.path.join(td, "map.pgm")
    Image.fromarray(arr, "L").save(map_pgm, format="PPM")
    meta = {"resolution": res, "origin": [0.0, 0.0, 0.0], "width": w, "height": h}
    zones = [
        {"id": "room", "name": "Room", "polygon": [[0.4, 0.4], [3.0, 0.4], [3.0, 3.4], [0.4, 3.4]]},
        {"id": "hall", "name": "Hallway", "polygon": [[3.0, 1.44], [4.8, 1.44], [4.8, 2.40], [3.0, 2.40]]},
    ]
    d3 = VACUUM_MODEL_PRESETS["neato_d3_d7"]["kinematics"]
    return plan_coverage(
        zones, meta, map_pgm=map_pgm, start_xy=(0.8, 0.8),
        lane_spacing_m=0.19, wall_clearance_m=0.193, edge_clearance_m=0.188, leg_clearance_m=0.188,
        all_zones=zones, kin_loader=lambda: d3,
    )


def _drive_wps(zp: dict) -> list:
    return [wp for wp in zp["stripe_waypoints"] if wp.get("action", "drive") == "drive"]


class SweepEndpointOverlapTests(unittest.TestCase):
    def test_edge_sweep_inset_scales_by_robot_width_and_brush_cap(self):
        d3 = VACUUM_MODEL_PRESETS["neato_d3_d7"]
        xv = VACUUM_MODEL_PRESETS["neato_xv"]
        rect = VACUUM_MODEL_PRESETS["generic_rect"]
        rnd = VACUUM_MODEL_PRESETS["generic_round"]
        self.assertAlmostEqual(compute_edge_sweep_inset_m(d3["kinematics"], 0.1680, 0.19), 0.2464, places=4)
        self.assertAlmostEqual(compute_edge_sweep_inset_m(xv["kinematics"], 0.1650, 0.18), 0.2332, places=4)
        self.assertAlmostEqual(compute_edge_sweep_inset_m(rect["kinematics"], 0.1650, 0.18), 0.2288, places=4)
        self.assertAlmostEqual(compute_edge_sweep_inset_m(rnd["kinematics"], 0.1750, 0.14), 0.1496, places=4)

    def test_trim_ordered_runs_pulls_back_into_overlap_without_shortening_uncovered_runs(self):
        res = 0.02
        kin = {"brush_width_m": 0.28, "brush_offset_x_m": 0.105}
        cov = np.zeros((100, 100), dtype=bool)
        # Edge swath covers rows 0..25 across full width (0.50m tall).
        cov[:26, :] = True
        run_into_edge = [(60.0, 50.0), (14.0, 50.0)]  # drives deep into covered band
        run_uncovered = [(80.0, 80.0), (45.0, 80.0)]  # ends well outside covered band
        run_short = [(20.0, 20.0), (12.0, 20.0)]      # shorter than 0.22m min trim length

        out = trim_ordered_runs_against_covered([run_into_edge, run_uncovered, run_short], cov, res, kin, _stamp_polyline)
        # Trimmed endpoint stopped further south (higher row) than 14.0 while keeping positive overlap.
        self.assertGreater(out[0][-1][0], 20.0)
        self.assertLess(out[0][-1][0], 35.0)
        self.assertEqual(out[1], run_uncovered)
        self.assertEqual(out[2], run_short)

    def test_plan_coverage_insets_room_endpoints_and_preserves_narrow_hallway_center(self):
        with tempfile.TemporaryDirectory() as td:
            plan = _synthetic_room_hall_plan(td)
        by_id = {zp["zone_id"]: zp for zp in plan["zone_plans"]}
        r_wps, h_wps = _drive_wps(by_id["room"]), _drive_wps(by_id["hall"])
        self.assertGreaterEqual(3.4 - max(wp["y"] for wp in r_wps), 0.34)
        self.assertGreaterEqual(math.fabs(max(wp["x"] for wp in h_wps) - min(wp["x"] for wp in h_wps)), 0.70)


if __name__ == "__main__":
    unittest.main()
