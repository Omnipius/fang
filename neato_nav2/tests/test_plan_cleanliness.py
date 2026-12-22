#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Regression tests for clean coverage path planning on fine-resolution maps."""

import json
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
from planner.edge_planner import _annotate_edge_corners
from planner.plan_builder import _emit_stripe_segments
from planner.pocket_planner import _plan_leg_maze_probes
from planner.ring_cleaner import _extract_edge_loops
from planner.stripe_planner import _choose_min_turn_stripes
from planner.sweep_subdivider import plan_subdivided_stripes


class PlanCleanlinessTests(unittest.TestCase):
    def test_plan_coverage_ignores_sensor_features_bumper_overhangs(self):
        with tempfile.TemporaryDirectory() as td:
            h, w = 100, 100
            nav = np.full((h, w), 205, dtype=np.uint8)
            nav[10:90, 10:90] = 254
            nav[9, 10:90] = 0
            nav[90, 10:90] = 0
            nav[10:90, 9] = 0
            nav[10:90, 90] = 0
            disp = nav.copy()
            p_nav = os.path.join(td, "map.pgm")
            p_disp = os.path.join(td, "map_display.pgm")
            Image.fromarray(nav, "L").save(p_nav, format="PPM")
            Image.fromarray(disp, "L").save(p_disp, format="PPM")
            meta = {"resolution": 0.02, "origin": [0.0, 0.0, 0.0], "width": w, "height": h}
            zones = [{"id": "r1", "name": "Room", "polygon": [[0.2, 0.2], [1.8, 0.2], [1.8, 1.8], [0.2, 1.8]]}]

            p_clean = plan_coverage(zones, meta, p_nav, os.path.join(td, "no_ko.pgm"), display_pgm=p_disp, live_env_pgm=os.path.join(td, "no_live.pgm"), all_zones=zones)
            # Inject multiple confirmed bumper_overhang dots right across the middle of the room.
            feats = [
                {"id": f"ovh_{i}", "kind": "bumper_overhang", "x": 0.7 + i * 0.2, "y": 1.0, "hits": 4, "runs_seen": 2}
                for i in range(4)
            ]
            with open(os.path.join(td, "sensor_features.json"), "w", encoding="utf-8") as fh:
                json.dump(feats, fh)
            p_with_sf = plan_coverage(zones, meta, p_nav, os.path.join(td, "no_ko.pgm"), display_pgm=p_disp, live_env_pgm=os.path.join(td, "no_live.pgm"), all_zones=zones)

            self.assertEqual(p_clean["stats"], p_with_sf["stats"])
            self.assertEqual(p_clean["segments"], p_with_sf["segments"])

    def test_extract_edge_loops_excludes_inner_furniture_holes(self):
        mask = np.zeros((80, 80), dtype=bool)
        mask[5:75, 5:75] = True
        mask[25:45, 25:45] = False  # inner furniture island hole
        loops = _extract_edge_loops(mask, (10, 10), inside_shift_cells=0.26, res=0.02)
        self.assertEqual(len(loops), 1)
        # Disconnected outer rooms still both appear.
        two = np.zeros((40, 80), dtype=bool)
        two[5:35, 5:30] = True
        two[5:35, 50:75] = True
        self.assertEqual(len(_extract_edge_loops(two, (10, 10), inside_shift_cells=0.26, res=0.02)), 2)

    def test_choose_min_turn_stripes_prefers_long_vertical_hallway_runs(self):
        res = 0.02
        h, w = 220, 120
        mask = np.zeros((h, w), dtype=bool)
        # Narrow N-S hallway with a wider alcove at the top (mirroring real hallway).
        mask[20:200, 40:68] = True
        mask[20:60, 15:68] = True
        poly = [[0.3, 0.4], [1.4, 0.4], [1.4, 4.0], [0.8, 4.0], [0.8, 1.2], [0.3, 1.2]]
        chosen = _choose_min_turn_stripes(mask, mask, poly, lane_step=12, start_rc=(190, 50), res=res, ox=0.0, oy=0.0, h=h)
        self.assertEqual(chosen["angle_deg"], 90.0)
        self.assertLessEqual(chosen["u_turns"], 8)

    def test_leg_maze_probes_do_not_bridge_across_swept_open_floor(self):
        res = 0.02
        h, w = 80, 260
        z_mask = np.zeros((h, w), dtype=bool)
        z_mask[10:70, 10:250] = True
        safe_leg = z_mask.copy()
        legs_occ = np.zeros((h, w), dtype=bool)
        # Two separate leg clusters 3 m apart with wide already-covered open floor between them.
        for base_c in (30, 200):
            for rr in (28, 52):
                for cc in (base_c, base_c + 10, base_c + 20):
                    legs_occ[rr - 1 : rr + 2, cc - 1 : cc + 2] = True
                    safe_leg[rr - 2 : rr + 3, cc - 2 : cc + 3] = False
        covered = z_mask.copy()
        covered[34:46, 30:52] = False
        covered[34:46, 200:222] = False

        probes = _plan_leg_maze_probes(safe_leg, z_mask, legs_occ, covered, angles=(0.0, 1.5708), start_rc=(40, 15), res=res)
        self.assertGreaterEqual(len(probes), 1)
        for p0, p1 in probes:
            span_m = ((p0[0] - p1[0]) ** 2 + (p0[1] - p1[1]) ** 2) ** 0.5 * res
            self.assertLess(span_m, 1.5, f"Probe bridged swept floor: {span_m:.2f}m")

    def test_annotate_edge_corners_skips_micro_z_jog_but_tags_real_corners(self):
        # Closed loop with a 6 cm Z-jog along the north wall; real outer corners remain tagged.
        pts = [
            (0.0, 0.0), (2.0, 0.0), (2.0, 2.0),
            (1.1, 2.0), (1.1, 2.06), (0.0, 2.06),
            (0.0, 0.0),
        ]
        wps = [{"x": x, "y": y, "yaw": 0.0, "zone_id": "z", "zone_name": "Z", "phase": "edge"} for x, y in pts]
        out = _annotate_edge_corners(wps, inside_backup_m=0.075, outside_backup_max_m=0.19)
        self.assertNotIn("corner", out[3])
        self.assertNotIn("corner", out[4])
        self.assertEqual(out[1].get("corner"), "inside")
        self.assertEqual(out[2].get("corner"), "inside")
        self.assertEqual(out[5].get("corner"), "inside")

        # Staircase +90/-90/+90 with 7 cm steps (<=8 cm) must NOT lose its real corner tags.
        stair = [(0.0, 0.0), (2.0, 0.0), (2.0, 0.07), (2.07, 0.07), (2.07, 2.0), (0.0, 2.0), (0.0, 0.0)]
        swps = [{"x": x, "y": y, "yaw": 0.0, "zone_id": "z", "zone_name": "Z", "phase": "edge"} for x, y in stair]
        sout = _annotate_edge_corners(swps, inside_backup_m=0.075, outside_backup_max_m=0.19)
        self.assertEqual(sout[1].get("corner"), "inside")
        self.assertEqual(sout[3].get("corner"), "inside")

        # Minor wiggle before sharp corner must NOT suppress the sharp corner.
        wig = [(0.0, 0.0), (2.0, 0.0), (2.12, -0.05), (2.12, 2.0), (0.0, 2.0), (0.0, 0.0)]
        wwps = [{"x": x, "y": y, "yaw": 0.0, "zone_id": "z", "zone_name": "Z", "phase": "edge"} for x, y in wig]
        wout = _annotate_edge_corners(wwps, inside_backup_m=0.075, outside_backup_max_m=0.19)
        self.assertEqual(wout[2].get("corner"), "inside")

    def test_subdivider_splits_l_shaped_and_island_rooms_to_cut_turns(self):
        res = 0.02
        # L-shaped room: wide N-S hallway (1.0 x 3.2 m) + wide E-W wing (2.2 x 0.9 m).
        h, w = 200, 180
        l_mask = np.zeros((h, w), dtype=bool)
        l_mask[20:180, 110:160] = True
        l_mask[20:65, 15:160] = True
        l_poly = [[0.3, 0.4], [3.2, 0.4], [3.2, 3.6], [2.2, 3.6], [2.2, 1.3], [0.3, 1.3]]
        whole_l = _choose_min_turn_stripes(l_mask, l_mask, l_poly, 12, (170, 130), res, 0.0, 0.0, h)
        sub_l = plan_subdivided_stripes(l_mask, l_mask, l_poly, 12, (170, 130), res, 0.0, 0.0, h)
        self.assertGreaterEqual(sub_l["subzone_count"], 2)
        self.assertLess(sub_l["u_turns"], whole_l["u_turns"])
        self.assertGreaterEqual(sub_l["covered_cells"], 0.96 * whole_l["covered_cells"])

        # Non-viable whole_cand (>4% lower coverage) must never be reverted to.
        from planner.sweep_subdivider import _select_best_partition
        wc = {"covered_cells": 900, "_cost": 10.0, "subzone_count": 1}
        sub_hi = {"covered_cells": 1000, "_cost": 11.0, "subzone_count": 2}
        picked = _select_best_partition([wc, sub_hi], wc, wc["_cost"])
        self.assertEqual(picked["subzone_count"], 2)

    def test_emit_stripe_segments_preserves_short_transit_phase(self):
        state = {"prev_rc": None, "segments": [], "est_len": 0.0, "transit_len": 0.0}
        ctx = {"h": 100, "res": 0.02, "ox": 0.0, "oy": 0.0, "safe": np.ones((100, 100), dtype=bool), "safe_leg": np.ones((100, 100), dtype=bool), "lane_step": 12, "has_leg_probes": False}
        wps = [
            {"x": 0.40, "y": 0.40, "phase": "stripe", "action": "drive"},
            {"x": 0.80, "y": 0.60, "phase": "transit_stripe", "action": "drive"},
            {"x": 1.20, "y": 0.60, "phase": "stripe", "action": "drive"},
        ]
        _emit_stripe_segments(state, wps, "living_room", ctx)
        phases = [s[2] for s in state["segments"]]
        self.assertEqual(phases, ["transit_stripe", "stripe"])
        self.assertGreater(state["transit_len"], 0.4)


if __name__ == "__main__":
    unittest.main()
