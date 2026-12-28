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

    @staticmethod
    def _stamp_leg_grid(disp: np.ndarray, rows: tuple, cols: tuple):
        for rr in rows:
            for cc in cols:
                disp[rr : rr + 2, cc : cc + 2] = 0

    def test_wall_hugging_edge_passes_behind_interior_leg_cluster(self):
        with tempfile.TemporaryDirectory() as td:
            h, w, res = 160, 160, 0.02
            nav = np.full((h, w), 205, dtype=np.uint8)
            nav[10:150, 10:150] = 254
            nav[9, 10:150] = nav[150, 10:150] = nav[10:150, 9] = nav[10:150, 150] = 0
            disp = nav.copy()
            self._stamp_leg_grid(disp, (76, 94, 112), (62, 80, 98, 116))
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

    @staticmethod
    def _stamp_leg_dist(leg_dist_m: np.ndarray, res: float):
        for r in range(15, 48):
            for c in range(65, 95):
                leg_dist_m[r, c] = math.hypot(r - 24, c - 80) * res

    def test_tighten_edge_ring_snips_360_leg_lollipop_and_preserves_wall_corners(self):
        h, w, res = 120, 120, 0.02
        edge_mask = np.ones((h, w), dtype=bool)
        solid_dist_m = np.full((h, w), 0.165, dtype=np.float32)
        solid_dist_m[20:100, 20:100] = 0.60
        leg_dist_m = np.full((h, w), 0.90, dtype=np.float32)
        self._stamp_leg_dist(leg_dist_m, res)
        ring = [(10.0, 10.0), (10.0, 77.0), (22.0, 72.0), (32.0, 72.0), (36.0, 80.0), (32.0, 88.0), (22.0, 88.0), (10.0, 83.0), (10.0, 110.0), (110.0, 110.0), (110.0, 10.0), (10.0, 10.0)]
        tctx = {"solid_dist_m": solid_dist_m, "leg_dist_m": leg_dist_m, "wall_offset_m": 0.165, "tight_leg_m": 0.183}
        out = tighten_edge_ring(ring, edge_mask, tctx, res=res)
        self.assertLess(len(out), len(ring))
        for corner in ((10.0, 10.0), (10.0, 110.0), (110.0, 110.0), (110.0, 10.0)):
            self.assertIn(corner, out)
        self.assertFalse(any(p[0] >= 30.0 and 70.0 <= p[1] <= 90.0 for p in out))

    @staticmethod
    def _band_x_vals(wps: list, y_lo: float, y_hi: float) -> list:
        return [wp["x"] for wp in wps if y_lo <= wp["y"] <= y_hi]

    def test_gentle_diagonal_leg_bend_skips_corner_reverse_ticks(self):
        h, w, res = 120, 120, 0.02
        obs_dist = np.full((h, w), 0.50, dtype=np.float32)
        solid_obs, edge_safe = np.zeros((h, w), dtype=bool), np.ones((h, w), dtype=bool)
        pts = [(0.2, 0.2), (1.0, 0.2), (1.3, 0.45), (1.6, 0.2), (2.2, 0.2), (2.2, 2.0), (0.2, 2.0), (0.2, 0.2)]
        wps = _annotate_edge_corners([{"x": x, "y": y, "yaw": 0.0, "zone_id": "z", "zone_name": "Z", "phase": "edge"} for x, y in pts], inside_backup_m=0.075, outside_backup_max_m=0.19)
        exp = _expand_kinematic_edge_waypoints(wps, obs_dist, solid_obs, edge_safe, res, 0.0, 0.0, h, w, {}, ref_xy=(0.6, 0.2))
        revs = [w for w in exp if w.get("phase") == "edge_rev"]
        self.assertFalse(any(0.95 <= x <= 1.65 for x in self._band_x_vals(revs, -9.0, 0.55)), f"Unexpected reverse tick on gentle bend: {revs}")
        self.assertGreaterEqual(len(revs), 3)

    def test_divider_edging_offset_into_each_room_at_sweep_spacing(self):
        with tempfile.TemporaryDirectory() as td:
            h, w, res = 120, 180, 0.02
            nav = np.full((h, w), 205, dtype=np.uint8)
            nav[10:110, 10:170] = 254
            nav[9, 10:170] = nav[110, 10:170] = nav[10:110, 9] = nav[10:110, 170] = 0
            p_nav = os.path.join(td, "map.pgm")
            self._write_pgm(p_nav, nav)
            meta = {"resolution": res, "origin": [0.0, 0.0, 0.0], "width": w, "height": h}
            zones = [{"id": "left", "name": "Left", "polygon": [[0.2, 0.2], [1.80, 0.2], [1.80, 2.2], [0.2, 2.2]]}, {"id": "right", "name": "Right", "polygon": [[1.80, 0.2], [3.4, 0.2], [3.4, 2.2], [1.80, 2.2]]}]
            plan = plan_coverage(zones, meta, p_nav, os.path.join(td, "no_ko.pgm"), lane_spacing_m=0.25, start_xy=(0.5, 0.5), live_env_pgm=os.path.join(td, "no_live.pgm"), all_zones=zones)
            by_id = {zp["zone_id"]: zp["edge_waypoints"] for zp in plan["zone_plans"]}
            left_x = max(self._band_x_vals(by_id["left"], 0.6, 1.8))
            right_x = min(self._band_x_vals(by_id["right"], 0.6, 1.8))
            self.assertLess(left_x, 1.74, f"Left divider edge too close to divider center: {left_x}")
            self.assertGreater(right_x, 1.86, f"Right divider edge too close to divider center: {right_x}")
            self.assertAlmostEqual(right_x - left_x, 0.25, delta=0.04)

    def _check_edge_seg_ortho(self, a: dict, b: dict):
        if a.get("phase") == "edge_reengage" or b.get("phase") == "edge_reengage":
            return
        if math.hypot(b["x"] - a["x"], b["y"] - a["y"]) < 0.06:
            return
        ang = math.degrees(math.atan2(b["y"] - a["y"], b["x"] - a["x"])) % 90.0
        self.assertLessEqual(min(ang, 90.0 - ang), 10.0, f"Unexpected bevel {a} -> {b}")

    def _assert_no_edge_bevels(self, ew: list):
        for a, b in zip(ew[:-1], ew[1:]):
            self._check_edge_seg_ortho(a, b)

    def test_architectural_wall_steps_preserve_inside_and_outside_corners(self):
        with tempfile.TemporaryDirectory() as td:
            h, w, res = 140, 140, 0.02
            nav = np.full((h, w), 205, dtype=np.uint8)
            nav[10:130, 10:130] = 254
            nav[9, 10:130] = nav[130, 10:130] = nav[10:130, 9] = nav[10:130, 130] = 0
            # 10 cm range bump-out on west wall (cols 10..14 -> 5 px) and 10 cm step near north wall (rows 10..14 -> 5 px).
            nav[60:95, 10:15] = 0
            nav[10:15, 10:45] = 0
            p_nav = os.path.join(td, "map.pgm")
            self._write_pgm(p_nav, nav)
            meta = {"resolution": res, "origin": [0.0, 0.0, 0.0], "width": w, "height": h}
            zones = [{"id": "k", "name": "Kitchen", "polygon": [[0.2, 0.2], [2.6, 0.2], [2.6, 2.6], [0.2, 2.6]]}]
            plan = plan_coverage(zones, meta, p_nav, os.path.join(td, "no_ko.pgm"), start_xy=(1.4, 1.4), live_env_pgm=os.path.join(td, "no_live.pgm"), all_zones=zones)
            self._assert_no_edge_bevels(plan["zone_plans"][0]["edge_waypoints"])
            # Both inside and outside corners must be present for the bump-out and step.
            self.assertGreaterEqual(plan["zone_plans"][0]["inside_corners"], 6)
            self.assertGreaterEqual(plan["zone_plans"][0]["outside_corners"], 3)

    def test_rubber_band_preserves_wall_corner_and_divider_near_legs(self):
        h, w, res = 120, 120, 0.02
        edge_mask = np.ones((h, w), dtype=bool)
        solid_dist_m = np.full((h, w), 0.165, dtype=np.float32)
        solid_dist_m[20:100, 20:100] = 0.60
        leg_dist_m = np.full((h, w), 0.18, dtype=np.float32)
        div_band = np.zeros((h, w), dtype=bool)
        div_band[10:25, 58:63] = True
        ring = [(10.0, 10.0), (10.0, 60.0), (22.0, 60.0), (22.0, 90.0), (10.0, 90.0), (10.0, 110.0), (110.0, 110.0), (110.0, 10.0), (10.0, 10.0)]
        tctx = {"solid_dist_m": solid_dist_m, "leg_dist_m": leg_dist_m, "wall_offset_m": 0.165, "tight_leg_m": 0.183, "div_band": div_band}
        out = tighten_edge_ring(ring, edge_mask, tctx, res=res)
        # Wall corner (10, 10) and divider-band corners (10, 60), (22, 60) must be preserved.
        self.assertIn((10.0, 10.0), out)
        self.assertIn((10.0, 60.0), out)
        self.assertIn((22.0, 60.0), out)

    def test_pocket_planner_cleans_alcove_between_edging_passes(self):
        with tempfile.TemporaryDirectory() as td:
            h, w, res = 150, 140, 0.02
            nav = np.full((h, w), 205, dtype=np.uint8)
            # Main room (x: 0.2..1.6, y: 0.2..2.8) + SE alcove (x: 1.6..2.6, y: 0.2..1.04 -> 0.84 m tall).
            nav[10:140, 10:80] = 254
            nav[98:140, 80:130] = 254
            # Solid perimeter walls around main room + alcove.
            nav[9, 10:80] = nav[140, 10:130] = nav[10:140, 9] = 0
            nav[10:98, 80] = nav[97, 80:130] = nav[98:140, 130] = 0
            p_nav = os.path.join(td, "map.pgm")
            self._write_pgm(p_nav, nav)
            meta = {"resolution": res, "origin": [0.0, 0.0, 0.0], "width": w, "height": h}
            zones = [{"id": "e", "name": "Entryway", "polygon": [[0.2, 0.2], [2.6, 0.2], [2.6, 1.04], [1.6, 1.04], [1.6, 2.8], [0.2, 2.8]]}]
            plan = plan_coverage(zones, meta, p_nav, os.path.join(td, "no_ko.pgm"), lane_spacing_m=0.25, start_xy=(0.6, 0.6), live_env_pgm=os.path.join(td, "no_live.pgm"), all_zones=zones)
            sw = plan["zone_plans"][0]["stripe_waypoints"]
            self.assertTrue(
                any(wp["x"] >= 1.95 and 0.45 <= wp["y"] <= 0.78 for wp in sw),
                f"Expected a pocket/stripe pass inside the SE alcove, got: {[(w['x'], w['y']) for w in sw]}",
            )

    @staticmethod
    def _bbox_xy(wps: list) -> tuple:
        xs = [wp["x"] for wp in wps if wp.get("action", "drive") == "drive"]
        ys = [wp["y"] for wp in wps if wp.get("action", "drive") == "drive"]
        return (min(xs), max(xs)), (min(ys), max(ys))

    @staticmethod
    def _stripe_axis_sums(segments: list) -> tuple:
        dx_sum = sum(abs(s[1][0] - s[0][0]) for s in segments if s[2] == "stripe")
        dy_sum = sum(abs(s[1][1] - s[0][1]) for s in segments if s[2] == "stripe")
        return dx_sum, dy_sum

    @staticmethod
    def _sweep_edge_gaps(plan: dict) -> tuple:
        zp = plan["zone_plans"][0]
        e_xs, e_ys = EdgeTightenTests._bbox_xy(zp["edge_waypoints"])
        s_xs, s_ys = EdgeTightenTests._bbox_xy(zp["stripe_waypoints"])
        dx_sum, dy_sum = EdgeTightenTests._stripe_axis_sums(plan["segments"])
        if dy_sum >= dx_sum:
            return (s_xs[0] - e_xs[0], e_xs[1] - s_xs[1]), (s_ys[0] - e_ys[0], e_ys[1] - s_ys[1])
        return (s_ys[0] - e_ys[0], e_ys[1] - s_ys[1]), (s_xs[0] - e_xs[0], e_xs[1] - s_xs[1])

    def test_sweeps_overlap_edging_without_wide_perimeter_gap(self):
        from planner.pocket_planner import _stamp_segment

        with tempfile.TemporaryDirectory() as td:
            h, w, res = 120, 120, 0.02
            nav = np.full((h, w), 205, dtype=np.uint8)
            nav[10:110, 10:110] = 254
            nav[9, 10:110] = nav[110, 10:110] = nav[10:110, 9] = nav[10:110, 110] = 0
            p_nav = os.path.join(td, "map.pgm")
            self._write_pgm(p_nav, nav)
            meta = {"resolution": res, "origin": [0.0, 0.0, 0.0], "width": w, "height": h}
            zones = [{"id": "r", "name": "Room", "polygon": [[0.2, 0.2], [2.2, 0.2], [2.2, 2.2], [0.2, 2.2]]}]
            plan = plan_coverage(zones, meta, p_nav, os.path.join(td, "no_ko.pgm"), lane_spacing_m=0.25, start_xy=(0.5, 0.5), live_env_pgm=os.path.join(td, "no_live.pgm"), all_zones=zones)
            side_gaps, end_gaps = self._sweep_edge_gaps(plan)
            self.assertLessEqual(max(side_gaps), 0.25, f"Parallel sweep gap too wide: {side_gaps}")
            self.assertGreaterEqual(min(end_gaps), 0.16, f"Perpendicular sweep endpoint gap too narrow: {end_gaps}")
            self.assertLessEqual(max(end_gaps), 0.25, f"Perpendicular sweep endpoint gap too wide: {end_gaps}")
            cov = np.zeros((h, w), dtype=bool)
            for seg in (s for s in plan["segments"] if not s[2].startswith("transit")):
                p0 = ((h - 1) - seg[0][1] / res, seg[0][0] / res)
                p1 = ((h - 1) - seg[1][1] / res, seg[1][0] / res)
                _stamp_segment(cov, p0, p1, brush_r=0.140 / res)
            safe_interior = np.zeros((h, w), dtype=bool)
            safe_interior[20:100, 20:100] = True
            self.assertEqual(int(np.count_nonzero(safe_interior & (~cov))), 0)

    def test_edge_start_uses_shortest_path_around_wall_not_euclidean(self):
        with tempfile.TemporaryDirectory() as td:
            h, w, res = 140, 140, 0.02
            nav = np.full((h, w), 205, dtype=np.uint8)
            nav[10:130, 10:130] = 254
            nav[9, 10:130] = nav[130, 10:130] = nav[10:130, 9] = nav[10:130, 130] = 0
            # Solid dividing wall at x=1.40m (cols 69..71) from north down to y=0.90m (row 95).
            # Only doorway is at the south end (rows 95..130 => y in 0.20..0.90 m).
            nav[10:95, 69:72] = 0
            p_nav = os.path.join(td, "map.pgm")
            self._write_pgm(p_nav, nav)
            meta = {"resolution": res, "origin": [0.0, 0.0, 0.0], "width": w, "height": h}
            # Start in west room right across the north wall from east room's NW corner (x=1.2, y=2.2).
            zones = [{"id": "east", "name": "East", "polygon": [[1.42, 0.2], [2.6, 0.2], [2.6, 2.6], [1.42, 2.6]]}]
            plan = plan_coverage(zones, meta, p_nav, os.path.join(td, "no_ko.pgm"), lane_spacing_m=0.25, start_xy=(1.2, 2.2), live_env_pgm=os.path.join(td, "no_live.pgm"), all_zones=zones)
            e0 = plan["zone_plans"][0]["edge_waypoints"][0]
            # Shortest path from (1.2, 2.2) must go through the south doorway (y < 1.1), not behind the north wall.
            self.assertLess(e0["y"], 1.10, f"Expected south-doorway entry, got ({e0['x']}, {e0['y']})")


if __name__ == "__main__":
    unittest.main()
