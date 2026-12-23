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

    def _stamp_rect_legs(self, legs, corners):
        for r, c in corners:
            _stamp(legs, r, c, 2)

    def test_satellite_leg_merged_and_same_room_furniture_harmonized(self):
        nav = _room_nav(240, 280, m=15)
        legs = np.zeros_like(nav, dtype=bool)
        self._stamp_rect_legs(legs, ((50, 40), (50, 56), (67, 40), (67, 56)))
        self._stamp_rect_legs(legs, ((50, 100), (50, 115), (68, 100), (68, 115)))
        self._stamp_rect_legs(legs, ((50, 160), (50, 176), (67, 160), (67, 176)))
        _stamp(legs, 47, 158, 2)  # split satellite leg 3 px NW of barstool 3 NW corner
        self._stamp_rect_legs(legs, ((130, 60), (130, 120), (170, 60), (170, 120)))
        nav[:, 208:212] = 0
        self._stamp_rect_legs(legs, ((50, 225), (50, 242), (68, 225), (68, 242)))

        kept, outlines = recognize_legged_furniture(legs, nav, 0.02, close_occ=legs)
        stools = [o for o in outlines if o["length_m"] < 0.50 and o["corners_px"][0][0] < 200]
        self.assertEqual(len(stools), 3)
        self.assertEqual(len({(o["width_m"], o["length_m"]) for o in stools}), 1)
        self.assertFalse(bool(np.any(kept[47:49, 158:160])))
        tables = [o for o in outlines if o["length_m"] >= 1.0]
        self.assertEqual(len(tables), 1)
        self.assertGreater(tables[0]["width_m"], 0.70)
        other_room = [o for o in outlines if o["corners_px"][0][0] > 210]
        self.assertEqual(len(other_room), 1)
        self.assertNotEqual(other_room[0]["width_m"], stools[0]["width_m"])

    def test_unclaimed_wall_tab_stamped_while_claimed_leg_stays_free(self):
        from map_furniture_recognition import apply_unclaimed_wall_tabs
        nav = _room_nav(60, 60, m=10)
        disp = nav.copy()
        tabs = np.zeros_like(nav, dtype=bool)
        tabs[20, 10:12] = True  # unclaimed cabinet tab
        tabs[40, 10:12] = True  # claimed by leg
        legs = np.zeros_like(nav, dtype=bool)
        legs[40, 12] = True
        apply_unclaimed_wall_tabs(nav, disp, tabs, legs, [])
        self.assertEqual(int(nav[20, 11]), 0)
        self.assertEqual(int(nav[40, 11]), 254)

    def test_pro_review_v154_harmonize_and_jitter_guards(self):
        from map_furniture_fit import wall_dist_8
        from map_furniture_harmonize import _in_same_room, _cluster_similar_items
        # 1. Shared 8-conn Chebyshev distance gives d=3 on diagonal stub (matches split_thin_wall_keep)
        nf = np.ones((8, 8), dtype=bool)
        nf[0, 0] = nf[0, 1] = nf[1, 0] = False
        self.assertEqual(int(wall_dist_8(nf, 4)[2, 4]), 3)
        # 2. _in_same_room must NOT cross a 1-px cardinal or diagonal wall
        rm = np.ones((40, 40), dtype=bool)
        rm[:, 20] = False
        self.assertFalse(_in_same_room((10, 10), (10, 30), rm, 0.02))
        rm2 = np.ones((40, 40), dtype=bool)
        for k in range(40):
            rm2[k, 39 - k] = False
        self.assertFalse(_in_same_room((5, 5), (35, 35), rm2, 0.02))
        # 3. No median chaining on [0.35, 0.41, 0.47]
        def _fake_rect(cx, s):
            return (0.0, "rect4", [], None, s, s, 0.0, [(10, cx), (10, cx + 10), (20, cx + 10), (20, cx)], [(10, cx)])
        items = [_fake_rect(5, 0.35), _fake_rect(25, 0.41), _fake_rect(45, 0.47)]
        groups = _cluster_similar_items(items, np.ones((40, 80), dtype=bool), 0.02)
        self.assertGreaterEqual(len(groups), 2)
        # 4. 1-px solid wall prevents cross-wall harmonization
        nav = _room_nav(120, 160, m=15)
        nav[:, 80] = 0
        legs = np.zeros_like(nav, dtype=bool)
        self._stamp_rect_legs(legs, ((40, 40), (40, 56), (57, 40), (57, 56)))
        self._stamp_rect_legs(legs, ((40, 100), (40, 118), (58, 100), (58, 118)))
        _, outlines = recognize_legged_furniture(legs, nav, 0.02, close_occ=legs)
        self.assertEqual(len(outlines), 2)
        self.assertNotEqual(outlines[0]["width_m"], outlines[1]["width_m"])

    def test_jittered_rect4_and_satellite_wall_and_neighbor_guards(self):
        from map_furniture_harmonize import detect_jittered_rect4, refine_satellite_legs
        from map_furniture_recognition import _on_wall_boundary, _quad_angles_ok, _quad_edges_valid, _seg_clear
        nav = _room_nav(120, 120, m=10)
        # 1. detect_jittered_rect4 recovers split corner without stealing a >5 cm neighbor leg
        nodes = [
            {"i": 0, "y": 40.0, "x": 40.0, "n": 4, "d": 4, "bar": False, "close": True},
            {"i": 1, "y": 40.0, "x": 56.0, "n": 4, "d": 4, "bar": False, "close": True},
            {"i": 2, "y": 56.0, "x": 56.0, "n": 4, "d": 4, "bar": False, "close": True},
            {"i": 3, "y": 56.0, "x": 40.0, "n": 4, "d": 4, "bar": False, "close": True},
            {"i": 4, "y": 59.5, "x": 40.0, "n": 4, "d": 4, "bar": False, "close": True},  # neighbor 7 cm away
        ]
        used = set()
        out, absorbed = detect_jittered_rect4(nodes, nav, 0.02, used, _quad_edges_valid, _quad_angles_ok)
        self.assertEqual(len(out), 1)
        self.assertNotIn(4, used)
        self.assertNotIn(4, absorbed)
        # 2. refine_satellite_legs blocks cross-wall rect3->rect4 upgrade (0-valued 1-px & 2-px wall) and keeps n=6, close=True blob
        nav_w = _room_nav(120, 120, m=10)
        nav_w[:, 60] = 0
        r3_pts = [
            {"i": 10, "y": 30.0, "x": 58.0, "n": 4, "d": 2, "bar": False, "close": True},
            {"i": 11, "y": 30.0, "x": 42.0, "n": 4, "d": 4, "bar": False, "close": True},
            {"i": 12, "y": 46.0, "x": 42.0, "n": 4, "d": 4, "bar": False, "close": True},
        ]
        r3_item = (0.0, "rect3", r3_pts, (46.0, 58.0), 0.32, 0.32, 0.0, [(30, 58), (30, 42), (46, 42), (46, 58)], [(30, 58), (30, 42), (46, 42)])
        cross_wall_node = {"i": 13, "y": 46.0, "x": 63.0, "n": 4, "d": 2, "bar": False, "close": True}
        cross_wall_splinter = {"i": 15, "y": 46.0, "x": 62.0, "n": 1, "d": 2, "bar": False, "close": False}
        big_close_blob = {"i": 14, "y": 48.0, "x": 40.0, "n": 6, "d": 4, "bar": False, "close": True}
        m_list = [r3_item]
        abs_ids = refine_satellite_legs(m_list, r3_pts + [cross_wall_node, cross_wall_splinter, big_close_blob], {10, 11, 12}, nav_w, nav_w == 254, nav_w == 254, 0.02, _seg_clear, _on_wall_boundary)
        self.assertEqual(m_list[0][1], "rect3")
        self.assertNotIn(14, abs_ids)
        self.assertNotIn(15, abs_ids)


if __name__ == "__main__":
    unittest.main()
