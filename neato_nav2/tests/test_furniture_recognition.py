# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for geometric legged-furniture recognition and ghost outlines."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app")))

from map_furniture_recognition import recognize_legged_furniture  # noqa: E402
from map_furniture_fit import fit_exact_rect3, fit_exact_rect4, fit_exact_tripod  # noqa: E402


def _room_nav(h=160, w=160, m=15):
    nav = np.full((h, w), 205, dtype=np.uint8)
    nav[m : h - m, m : w - m] = 254
    nav[m - 1, m - 1 : w - m + 1] = 0
    nav[h - m, m - 1 : w - m + 1] = 0
    nav[m - 1 : h - m + 1, m - 1] = 0
    nav[m - 1 : h - m + 1, w - m] = 0
    return nav


def _stamp(mask, r, c, sz=2):
    mask[r : r + sz, c : c + sz] = True


class TestFurnitureRecognition(unittest.TestCase):
    def test_rect4_cardinal_and_rotated_detected_and_noise_dropped(self):
        nav = _room_nav()
        legs = np.zeros_like(nav, dtype=bool)
        # Cardinal 40x40 cm chair at (40, 40)
        for r, c in ((40, 40), (40, 60), (60, 40), (60, 60)):
            _stamp(legs, r, c, 2)
        # Rotated ~45 deg 40x40 cm chair
        for r, c in ((90, 100), (104, 114), (118, 100), (104, 86)):
            _stamp(legs, r, c, 2)
        # Unmatched wall-adjacent speckles (must be dropped)
        legs[15, 50] = True
        legs[15, 80] = True
        legs[15, 110] = True
        # Stray 1-px interior noise dot (must be dropped)
        legs[120, 40] = True
        meta = {"width": 160, "height": 160, "resolution": 0.02, "origin": [0.0, 0.0, 0.0]}
        kept, outlines = recognize_legged_furniture(legs, nav, 0.02, meta=meta)
        self.assertEqual(len([o for o in outlines if o["kind"] == "rect4"]), 2)
        self.assertTrue(all(len(o["corners"]) == 4 for o in outlines))
        self.assertFalse(bool(kept[15, 50]))
        self.assertFalse(bool(kept[15, 80]))
        self.assertFalse(bool(kept[120, 40]))
        self.assertTrue(bool(kept[40, 40]))
        self.assertTrue(bool(kept[90, 100]))

    def test_two_pass_detects_dining_table_and_tucked_chair(self):
        nav = _room_nav(200, 200, m=15)
        legs = np.zeros_like(nav, dtype=bool)
        # Large dining table (120x64 cm, 3x3 legs)
        for r, c in ((60, 70), (60, 102), (120, 70), (120, 102)):
            _stamp(legs, r, c, 3)
        # Tucked-under chair on west edge (front legs inside table edge)
        for r, c in ((78, 52), (78, 72), (98, 52), (98, 72)):
            _stamp(legs, r, c, 2)
        kept, outlines = recognize_legged_furniture(legs, nav, 0.02)
        rects = [o for o in outlines if o["kind"] == "rect4"]
        self.assertEqual(len(rects), 2)
        self.assertTrue(bool(kept[60, 70]))
        self.assertTrue(bool(kept[78, 52]))

    def test_rect3_wall_occluded_detected_only_on_wall_boundary(self):
        nav = _room_nav(140, 140, m=15)
        legs = np.zeros_like(nav, dtype=bool)
        # 3-leg barstool near south wall (r=125); implied 4th leg lands right on south wall (r=124)
        for r, c in ((108, 40), (108, 56), (123, 40)):
            _stamp(legs, r, c, 2)
        kept, outlines = recognize_legged_furniture(legs, nav, 0.02)
        r3 = [o for o in outlines if o["kind"] == "rect3"]
        self.assertEqual(len(r3), 1)
        self.assertTrue(bool(kept[108, 40]))
        self.assertTrue(bool(kept[123, 40]))

        # Same 3 legs floating in the middle of the room (no wall at 4th corner) -> must NOT match rect3
        legs2 = np.zeros_like(nav, dtype=bool)
        for r, c in ((50, 50), (50, 66), (65, 50)):
            _stamp(legs2, r, c, 2)
        _kept2, outlines2 = recognize_legged_furniture(legs2, nav, 0.02)
        self.assertEqual(len([o for o in outlines2 if o["kind"] == "rect3"]), 0)

    def test_tripod_equilateral_detected(self):
        nav = _room_nav(140, 140, m=15)
        legs = np.zeros_like(nav, dtype=bool)
        # Equilateral triangle, side ~20 px (40 cm)
        for r, c in ((50, 70), (67, 60), (67, 80)):
            _stamp(legs, r, c, 2)
        kept, outlines = recognize_legged_furniture(legs, nav, 0.02)
        tris = [o for o in outlines if o["kind"] == "tripod"]
        self.assertEqual(len(tris), 1)
        self.assertEqual(len(tris[0]["corners_px"]), 3)
        self.assertTrue(bool(kept[50, 70]))

    def test_interior_node_prevents_merging_adjacent_barstools_into_fake_rect(self):
        nav = _room_nav(140, 180, m=15)
        legs = np.zeros_like(nav, dtype=bool)
        # Three aligned pairs of barstool legs in front of south wall (r=125)
        for c in (40, 56, 80, 96, 120, 136):
            _stamp(legs, 108, c, 2)
        # Only one rear leg on each stool
        for c in (40, 80, 120):
            _stamp(legs, 122, c, 2)
        _kept, outlines = recognize_legged_furniture(legs, nav, 0.02)
        # Should NOT create one giant wide rect across all 3 stools
        self.assertTrue(all(o["length_m"] < 0.65 for o in outlines))

    def test_preserved_floor_bar_kept(self):
        nav = _room_nav(120, 120, m=15)
        legs = np.zeros_like(nav, dtype=bool)
        # Floor rail bar 30 cm long x 4 cm wide
        legs[60:62, 40:55] = True
        kept, _outlines = recognize_legged_furniture(legs, nav, 0.02)
        self.assertTrue(bool(np.all(kept[60:62, 40:55])))

    def test_exact_rect4_rect3_and_tripod_geometry(self):
        import math

        # Slightly skewed 4-leg quad -> exact 90.0 deg corners, exact equal opposite sides
        pts4 = [{"y": 40.0, "x": 40.0}, {"y": 41.0, "x": 60.5}, {"y": 60.8, "x": 59.5}, {"y": 59.6, "x": 40.4}]
        c4, w4, l4, _a4 = fit_exact_rect4(pts4, 0.02)
        sides4 = [math.hypot(c4[(k + 1) % 4][0] - c4[k][0], c4[(k + 1) % 4][1] - c4[k][1]) for k in range(4)]
        self.assertAlmostEqual(sides4[0], sides4[2], places=5)
        self.assertAlmostEqual(sides4[1], sides4[3], places=5)
        d0 = math.hypot(c4[2][0] - c4[0][0], c4[2][1] - c4[0][1])
        d1 = math.hypot(c4[3][0] - c4[1][0], c4[3][1] - c4[1][1])
        self.assertAlmostEqual(d0, d1, places=5)
        self.assertAlmostEqual(min(w4, l4), min(sides4[0], sides4[1]) * 0.02, places=5)

        # Slightly skewed 3-leg corner -> exact 90.0 deg rectangle
        c3, inf_d, _w3, _l3, _a3 = fit_exact_rect3({"y": 40.0, "x": 60.0}, {"y": 40.5, "x": 40.0}, {"y": 61.0, "x": 41.2}, 0.02)
        q = c3 + [inf_d]
        ds0 = math.hypot(q[2][0] - q[0][0], q[2][1] - q[0][1])
        ds1 = math.hypot(q[3][0] - q[1][0], q[3][1] - q[1][1])
        self.assertAlmostEqual(ds0, ds1, places=5)

        # Slightly skewed 3-leg tripod -> exact equilateral triangle
        pts3 = [{"y": 50.0, "x": 70.0}, {"y": 67.5, "x": 59.5}, {"y": 66.2, "x": 80.5}]
        _ord, ct, side_m, _at = fit_exact_tripod(pts3, 0.02)
        st = [math.hypot(ct[(k + 1) % 3][0] - ct[k][0], ct[(k + 1) % 3][1] - ct[k][1]) * 0.02 for k in range(3)]
        self.assertAlmostEqual(st[0], st[1], places=5)
        self.assertAlmostEqual(st[1], st[2], places=5)
        self.assertAlmostEqual(st[0], side_m, places=5)

    def test_l_corner_modular_section_detected_and_near_leg_noise_dropped(self):
        nav = _room_nav(240, 200, m=15)
        legs = np.zeros_like(nav, dtype=bool)
        # West couch section (r=115..165, c=22..62 -> 100x80 cm)
        for r, c in ((115, 22), (115, 62), (165, 22), (165, 62)):
            _stamp(legs, r, c, 2)
        # North couch section (r=60..98, c=76..118 -> 76x84 cm)
        for r, c in ((60, 76), (60, 118), (98, 76), (98, 118)):
            _stamp(legs, r, c, 2)
        # Corner hits inside the L-bend (r=60..98, c=22..62)
        _stamp(legs, 62, 62, 2)
        _stamp(legs, 98, 22, 2)
        # Stray 1-px noise dot 8 cm (4 px) from a matched leg -> must be dropped
        legs[102, 118] = True
        # Isolated close-range leg far away -> must be kept
        close_occ = np.zeros_like(nav, dtype=bool)
        legs[200, 160] = True
        close_occ[200, 160] = True

        kept, outlines = recognize_legged_furniture(legs, nav, 0.02, close_occ=close_occ)
        r4 = [o for o in outlines if o["kind"] == "rect4"]
        self.assertEqual(len(r4), 3)
        self.assertFalse(bool(kept[102, 118]))
        self.assertTrue(bool(kept[200, 160]))

    def test_l_corner_wing_order_independent_and_blocks_swallowed_chair(self):
        from map_furniture_fit import detect_l_corner_sections
        nav = _room_nav(240, 200, m=15)
        nav_free = nav == 254
        # West wing smaller area than North wing (tests _l_junction_boxes tie-bug fix)
        west = (0.0, "rect4", [], None, 0.60, 0.80, 0.0, [(115, 22), (115, 52), (155, 52), (155, 22)], [])
        north = (0.0, "rect4", [], None, 0.90, 0.80, 0.0, [(60, 76), (60, 121), (100, 121), (100, 76)], [])
        nodes = [
            {"i": 1, "y": 62.0, "x": 52.0, "n": 4, "d": 4, "bar": False},
            {"i": 2, "y": 98.0, "x": 22.0, "n": 4, "d": 4, "bar": False},
        ]
        found = detect_l_corner_sections([west, north], nodes, set(), nav_free, 0.02)
        self.assertEqual(len(found), 1)
        # Must pick NW L-bend (y=60..100, x=22..52), NOT empty SE corner
        ys = [p[0] for p in found[0][7]]
        xs = [p[1] for p in found[0][7]]
        self.assertLess(max(ys), 105.0)
        self.assertLess(max(xs), 60.0)
        # A small chair fully inside the NW box must block L-corner creation
        chair = (0.0, "rect4", [], None, 0.40, 0.40, 0.0, [(70, 28), (70, 48), (90, 48), (90, 28)], [])
        self.assertEqual(detect_l_corner_sections([west, north, chair], nodes, set(), nav_free, 0.02), [])

    def test_keep_thin_wall_comp_monotonic_depth(self):
        from map_polish import keep_thin_wall_comp
        # Narrow close-range 6 cm deep (max_d=3) tab must NOT be dropped at 2 cm/px (min_proj=4)
        self.assertTrue(keep_thin_wall_comp([(0, 0), (0, 1), (0, 2)], [1, 2, 3], 3, 4, 5.0, True, 0.02))


if __name__ == "__main__":
    unittest.main()
