# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for geometric legged-furniture recognition and ghost outlines."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app")))

from map_furniture_recognition import recognize_legged_furniture  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
