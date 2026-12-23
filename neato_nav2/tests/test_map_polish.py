# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for map polish helpers: doors, short walls, legs, twins, ghosts, console, and dock."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app")))

import map_cleaner as mc  # noqa: E402
from map_furniture_layers import harmonize_twin_solid_islands  # noqa: E402
from map_polish import (  # noqa: E402
    build_island_mask,
    compute_dock_meta,
    extract_wall_adjacent_legs,
    preserve_dock_bumpout,
)
from map_ray_prune import prune_ray_bleed_lobes  # noqa: E402
from map_wall_features import (  # noqa: E402
    close_unvisited_wall_recesses,
    prune_wall_ghost_lines,
)
from poly_regularize import _clean_collinear, _edge_axis, _is_smooth_arc_edge  # noqa: E402
from poly_straighten import straighten_cardinal_wall_runs  # noqa: E402


class TestMapPolish(unittest.TestCase):
    def test_stepped_multi_pane_door_preserves_step_and_flattens_notches_and_hooks(self):
        # 3-pane sliding door at 2 cm/px: west y=88, center y=88 (with 1-px dip and micro-hook), east y=85 (with 1-px dip)
        poly = [
            [94, 88],
            [151, 88], [151, 90], [154, 90], [154, 86], [155, 86], [155, 88],  # micro-hook at mullion
            [176, 88], [176, 89], [182, 89], [182, 88],  # 1-px interior dip
            [212, 88], [212, 90], [213, 90], [213, 88],  # 1-px spike
            [214, 88], [214, 85],
            [228, 85], [228, 86], [233, 86], [233, 85],  # 1-px dip in east pane
            [272, 85], [272, 160], [94, 160],
        ]
        out = straighten_cardinal_wall_runs(poly, 0.02, _edge_axis, _is_smooth_arc_edge, _clean_collinear)
        north_ys = {round(pt[1], 1) for pt in out if 94 < pt[0] < 272 and pt[1] < 100}
        self.assertIn(85.0, north_ys)
        self.assertIn(88.0, north_ys)
        self.assertNotIn(90.0, north_ys)
        self.assertNotIn(89.0, north_ys)
        self.assertNotIn(86.0, north_ys)

    def test_short_mantle_wall_one_px_step_straightened(self):
        # 60 cm wall (30 px at 2 cm/px) with a tiny 1-px step in the middle
        poly = [
            [20, 20], [32, 20], [32, 21], [38, 21], [38, 20], [50, 20],
            [50, 60], [20, 60],
        ]
        out = straighten_cardinal_wall_runs(poly, 0.02, _edge_axis, _is_smooth_arc_edge, _clean_collinear)
        top_ys = {round(pt[1], 1) for pt in out if pt[1] < 40}
        self.assertEqual(top_ys, {20.0})

    def test_isolated_barstool_legs_near_wall_do_not_bridge_into_bump(self):
        h, w = 100, 100
        arr = np.full((h, w), 205, dtype=np.uint8)
        arr[15:85, 15:85] = 254
        arr[14, 14:86] = 0
        arr[85, 14:86] = 0
        arr[14:86, 14] = 0
        arr[14:86, 85] = 0
        # Two isolated 1-px barstool rear legs near the south wall (r=82, c=40 & c=43)
        arr[82, 40] = 0
        arr[82, 43] = 0
        vis = np.zeros_like(arr, dtype=bool)
        vis[20:75, 20:80] = True
        pruned_free, _spec, _stats = prune_ray_bleed_lobes(arr, resolution=0.02, visited_mask=vis)
        # Gap between the two isolated legs and the wall must remain free (not bridged into a solid bump)
        self.assertTrue(bool(pruned_free[83, 41]))
        self.assertTrue(bool(pruned_free[82, 41]))

    def test_wall_adjacent_legs_preserved_and_island_perimeter_excluded(self):
        h, w = 80, 80
        nav_free = np.zeros((h, w), dtype=bool)
        nav_free[10:70, 10:70] = True
        # Interior island at r=30..45, c=30..45
        nav_free[30:46, 30:46] = False
        raw_occ = np.zeros((h, w), dtype=bool)
        close_occ = np.zeros((h, w), dtype=bool)
        # Compact leg right next to outer west wall (r=20..21, c=10)
        raw_occ[20:22, 10] = True
        close_occ[20:22, 10] = True
        # Spurious perimeter hit right against the interior island (r=29, c=35)
        raw_occ[29, 35] = True
        close_occ[29, 35] = True
        isl_nav = np.zeros((h, w), dtype=bool)
        isl_nav[30:46, 30:46] = True
        island_mask = build_island_mask([{"snapped_rect": True, "nav_mask": isl_nav}], (h, w), pad=1)
        legs = extract_wall_adjacent_legs(raw_occ, nav_free, close_occ, island_mask, None, resolution=0.02)
        self.assertTrue(bool(np.all(legs[20:22, 10])))
        self.assertFalse(bool(legs[29, 35]))

    def test_harmonize_twin_solid_islands_matches_dimensions(self):
        h, w = 120, 120
        raw = np.full((h, w), 254, dtype=np.uint8)
        m1 = np.zeros((h, w), dtype=bool)
        m1[20:58, 40:78] = True  # 38x38
        m2 = np.zeros((h, w), dtype=bool)
        m2[70:110, 40:79] = True  # 40x39
        raw[m1] = 205
        raw[m2] = 205
        # Stamp scanned occupied perimeter on the larger reference twin (realistic ottoman)
        raw[70, 40:79] = 0
        raw[109, 40:79] = 0
        raw[70:110, 40] = 0
        raw[70:110, 78] = 0
        islands = [
            {"nav_mask": m1, "bbox": (20, 57, 40, 77), "snapped_rect": True, "is_overhang_shelf": False},
            {"nav_mask": m2, "bbox": (70, 109, 40, 78), "snapped_rect": True, "is_overhang_shelf": False},
        ]
        changed = harmonize_twin_solid_islands(islands, raw, resolution=0.02)
        self.assertTrue(changed)
        b0, b1 = islands[0]["bbox"], islands[1]["bbox"]
        self.assertEqual((b0[1] - b0[0] + 1, b0[3] - b0[2] + 1), (b1[1] - b1[0] + 1, b1[3] - b1[2] + 1))

    def test_single_corner_ghost_pruned_while_two_ended_recess_protected(self):
        h, w = 120, 100
        free = np.ones((h, w), dtype=bool)
        free[:, :15] = False
        ext = ~free
        occ = np.zeros((h, w), dtype=bool)
        # Single-corner ghost line at c=18, r=20..40 (return wall only at top r=20, open at bottom r=40)
        occ[20:41, 18] = True
        occ[20, 15:19] = True
        # Two-ended recess wall at c=18, r=70..90 (solid returns at BOTH r=70 and r=90)
        occ[70:91, 18] = True
        occ[70, 15:19] = True
        occ[90, 15:19] = True
        ghost = prune_wall_ghost_lines(occ, free, ext, res=0.02)
        self.assertTrue(bool(np.any(ghost[22:39, 18])))
        self.assertFalse(bool(np.any(ghost[70:91, 18])))

    def test_entryway_console_aligns_to_close_leg_and_trims_shallow_overhang(self):
        h, w, res = 140, 120, 0.02
        free = np.ones((h, w), dtype=bool)
        ext = np.zeros((h, w), dtype=bool)
        ext[:, :15] = True
        # Console r=40..90: ragged overhang sticks out to c=35 at r=40..55, recessed to c=30 at r=56..90
        ext[40:56, 15:36] = True
        ext[56:91, 15:30] = True
        free &= ~ext
        occ = np.zeros((h, w), dtype=bool)
        close_occ = np.zeros((h, w), dtype=bool)
        # SE corner leg close hit at c=32, r=89..90
        occ[89:91, 32] = True
        close_occ[89:91, 32] = True
        # Bumper event centered at r=90, c=34
        bm = np.zeros((h, w), dtype=bool)
        bm[89:92, 33:36] = True
        vis = np.zeros((h, w), dtype=bool)
        vis[:, 42:] = True
        mf2, ext2, closed = close_unvisited_wall_recesses(free, ext, occ, close_occ, vis, res, bumper_mask=bm)
        # Recess filled cleanly out to SE leg column c=32
        self.assertTrue(bool(np.all(closed[56:91, 30:33])))
        # Shallow ragged overhang at c=33..35 (r=40..55) trimmed back cleanly to c=32
        self.assertFalse(bool(np.any(ext2[40:56, 33:36])))
        self.assertTrue(bool(np.all(mf2[40:56, 33:36])))

    def test_keep_thin_wall_comp_preserves_cabinet_end_and_rejects_noise(self):
        # At 1 cm/px, 4 cm x 1 cm close-range cabinet end tab (max(ds)==1) must be kept
        self.assertTrue(mc._keep_thin_wall_comp([(0, 0), (1, 0), (2, 0), (3, 0)], [1, 1, 1, 1], 4, 8, 5.0, True, 0.01))
        # At 2 cm/px, flat wall-jitter sliver (max(ds)==1) is dropped; perpendicular tab (max(ds)==2) is kept
        self.assertFalse(mc._keep_thin_wall_comp([(0, 0), (1, 0)], [1, 1], 2, 4, 5.0, True, 0.02))
        self.assertTrue(mc._keep_thin_wall_comp([(0, 0), (0, 1)], [1, 2], 2, 4, 5.0, True, 0.02))
        # Non-close stub shorter than min_proj must be rejected
        self.assertFalse(mc._keep_thin_wall_comp([(0, 0), (0, 1)], [1, 2], 2, 4, 5.0, False, 0.02))
        # Thick blob exceeding max_thick must be rejected
        self.assertFalse(mc._keep_thin_wall_comp([(r, c) for r in range(3) for c in range(3)], [1] * 9, 3, 2, 2.0, True, 0.02))

    def test_dock_bumpout_preservation_and_meta(self):
        h, w, res = 100, 100, 0.02
        ox, oy = -0.60, -1.00
        meta = {"resolution": res, "origin": [ox, oy, 0.0], "width": w, "height": h}
        dm = compute_dock_meta(meta, dock_pose=(0.0, 0.0, 0.0), rear_wall_m=0.28)
        self.assertAlmostEqual(dm["wall_x"], -0.28, places=3)
        self.assertAlmostEqual(dm["wall_y"], 0.0, places=3)
        self.assertAlmostEqual(dm["width_m"], 0.25, places=3)
        # Missing/out-of-bounds meta returns None instead of fabricating a dock at origin
        self.assertIsNone(compute_dock_meta({"resolution": 0.02, "origin": [5.0, 5.0, 0.0], "width": 50, "height": 50}))

        dr = (h - 1) - int(round((0.0 - oy) / res))
        dc = int(round((0.0 - ox) / res))
        wc = dc - int(round(0.28 / res))
        raw = np.full((h, w), 205, dtype=np.uint8)
        raw[dr - 20 : dr + 20, wc + 1 : 80] = 254
        raw[dr - 20 : dr + 20, wc] = 0
        # Dock tower proud by 3 px (6 cm) centered on dr, width 13 px (26 cm)
        raw[dr - 6 : dr + 7, wc - 0 : wc + 4] = 0
        # Perpendicular south wall at dr + 10
        raw[dr + 10, wc : wc + 20] = 0
        # 1-px raw obstacle stub at dr - 9 must stop upward reopening
        raw[dr - 9, wc + 2] = 0
        close_occ = raw < 100
        nav = np.full((h, w), 205, dtype=np.uint8)
        nav[dr - 18 : dr + 10, wc + 1 : 78] = 254
        nav[dr - 11 : dr - 7, wc + 1 : wc + 4] = 205
        disp = nav.copy()
        ok = preserve_dock_bumpout(nav, disp, raw, close_occ, meta, dock_pose=(0.0, 0.0, 0.0))
        self.assertTrue(ok)
        # Dock front face is marked occupied; south wall & raw stub block reopening into 205 behind stub
        self.assertEqual(int(nav[dr, wc + 3]), 0)
        self.assertEqual(int(nav[dr + 12, wc + 2]), 205)
        self.assertEqual(int(nav[dr - 10, wc + 2]), 205)

    def test_pro_review_regression_guards(self):
        # 1. extract_wall_adjacent_legs(None, ...) must not crash
        self.assertEqual(extract_wall_adjacent_legs(None, None).size, 0)
        # 2. build_island_mask(..., snapped_only=False) keeps non-rectangular islands
        m = np.zeros((20, 20), dtype=bool)
        m[5:10, 5:10] = True
        self.assertFalse(bool(np.any(build_island_mask([{"snapped_rect": False, "nav_mask": m}], (20, 20), pad=0, snapped_only=True))))
        self.assertTrue(bool(np.all(build_island_mask([{"snapped_rect": False, "nav_mask": m}], (20, 20), pad=0, snapped_only=False)[5:10, 5:10])))
        # 3. Narrow stepped door pane (26 cm) must NOT collapse into neighboring pane
        narrow_door = [[50, 88], [110, 88], [110, 86], [123, 86], [123, 84], [183, 84], [183, 160], [50, 160]]
        out_nd = straighten_cardinal_wall_runs(narrow_door, 0.02, _edge_axis, _is_smooth_arc_edge, _clean_collinear)
        self.assertEqual(sorted({round(pt[1], 1) for pt in out_nd if pt[1] < 100}), [84.0, 86.0, 88.0])
        # 4. Micro-hook collapse must NOT inject diagonal edges
        hook_poly = [[0, 10], [40, 10], [40, 12], [42, 12], [42, 9], [44, 9], [46, 9], [46, 50], [0, 50]]
        out_hk = straighten_cardinal_wall_runs(hook_poly, 0.02, _edge_axis, _is_smooth_arc_edge, _clean_collinear)
        for i in range(len(out_hk)):
            a, b = out_hk[i], out_hk[(i + 1) % len(out_hk)]
            self.assertIn(_edge_axis(a, b), ("H", "V"), f"Unexpected diagonal edge {a}->{b}")

    def test_wall_smear_and_chatter_filtered_while_cabinet_ends_kept(self):
        from map_polish import filter_thin_wall_smears, keep_thin_wall_comp
        # Long shallow wall smear (3x39 px, max_d=3 < min_proj=4) rejected
        smear = [(r, c) for r in range(3) for c in range(39)]
        self.assertFalse(keep_thin_wall_comp(smear, [1, 2, 3] * 39, 39, 4, 5.0, True, 0.02))
        # Perpendicular close-range cabinet end tab kept at 2 cm/px; flat 1-px jitter dropped
        self.assertFalse(keep_thin_wall_comp([(0, 0), (1, 0)], [1, 1], 2, 4, 5.0, True, 0.02))
        self.assertTrue(keep_thin_wall_comp([(0, 0), (0, 1)], [1, 2], 2, 4, 5.0, True, 0.02))
        # Collinear 1-px wall chatter (>=3 fragments along same row) dropped; isolated tab kept
        chatter = [
            ((10, 10), (10, 11), 1),
            ((10, 10), (14, 15), 1),
            ((10, 10), (18, 19), 1),
            ((40, 41), (80, 81), 1),  # isolated cabinet tab far away
        ]
        filtered = filter_thin_wall_smears([(list(y), list(x), d) for y, x, d in chatter], 0.02)
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0][0], [40, 41])

    def test_residual_1x2_diagonal_squared_and_straightened(self):
        from poly_regularize import _regularize_poly
        # Long north wall with a tiny 1x2 residual diagonal step (like kitchen north wall)
        poly = [[10, 100], [10, 20], [100, 20], [101, 18], [130, 18], [130, 100]]
        out = _regularize_poly(poly, tol_deg=15.0, resolution=0.02)
        for i in range(len(out)):
            a, b = out[i], out[(i + 1) % len(out)]
            self.assertIn(_edge_axis(a, b), ("H", "V"), f"Residual diagonal {a}->{b}")

    def test_clean_collinear_multipass_and_bevel_and_bumpout_align(self):
        from poly_regularize import _clean_collinear
        # Duplicate + collinear triple collapses cleanly in multi-pass
        pts = [[0, 0], [10, 0], [10, 0], [20, 0], [20, 20], [0, 20]]
        self.assertEqual(len(_clean_collinear(pts)), 4)
        # Monotone 90-deg corner bevel squared to single exact corner
        bevel = [[0, 0], [50, 0], [50, 2], [52, 2], [52, 50], [0, 50]]
        out_b = straighten_cardinal_wall_runs(bevel, 0.02, _edge_axis, _is_smooth_arc_edge, _clean_collinear)
        self.assertEqual(len(out_b), 4)
        # Reversing U-shaped cabinet tab preserved (NOT squared away by _square_corner_bevels)
        from poly_straighten import _square_corner_bevels
        tab = [[0, 0], [50, 0], [50, 2], [48, 2], [48, 4], [50, 4], [50, 50], [0, 50]]
        out_t = _square_corner_bevels(tab, 0.02, _is_smooth_arc_edge, _edge_axis, _clean_collinear)
        self.assertEqual(len(out_t), 8)
        # Collinear walls across compact bump-out align; across large offset (>4.2 cm) stay separate
        bump = [[10, 100], [10, 60], [16, 60], [16, 30], [11, 30], [11, 0], [80, 0], [80, 100]]
        out_a = straighten_cardinal_wall_runs(bump, 0.02, _edge_axis, _is_smooth_arc_edge, _clean_collinear)
        xs_vert = sorted({round(p[0], 1) for p in out_a if p[0] < 20})
        self.assertEqual(xs_vert, [10.0, 16.0])
        big_off = [[10, 100], [10, 60], [18, 60], [18, 30], [14, 30], [14, 0], [80, 0], [80, 100]]
        out_bo = straighten_cardinal_wall_runs(big_off, 0.02, _edge_axis, _is_smooth_arc_edge, _clean_collinear)
        self.assertIn(10.0, {round(p[0], 1) for p in out_bo})
        self.assertIn(14.0, {round(p[0], 1) for p in out_bo})

    def test_pro_review_v154_poly_safety_guards(self):
        from poly_straighten import _square_corner_bevels
        # 1. _square_corner_bevels must NOT mutate caller input in place
        bevel = [[0, 0], [50, 0], [50, 2], [52, 2], [52, 50], [0, 50]]
        snap = [list(pt) for pt in bevel]
        _square_corner_bevels(bevel, 0.02, _is_smooth_arc_edge, _edge_axis, _clean_collinear)
        self.assertEqual(bevel, snap)
        # 2. 5 cm x 24 cm stepped end door pane must NOT be flattened
        pane = [[0, 0], [50, 0], [50, 2.5], [62, 2.5], [62, 42.5], [0, 42.5]]
        out_p = straighten_cardinal_wall_runs(pane, 0.02, _edge_axis, _is_smooth_arc_edge, _clean_collinear)
        self.assertIn(2.5, {round(pt[1], 1) for pt in out_p})
        # 3. Pocket bump-out alignment must NOT self-intersect
        pocket = [[12, 100], [12, 70], [20, 70], [20, 40], [10, 40], [10, 0], [80, 0], [80, 110], [9, 110], [9, 95], [11, 95], [11, 100]]
        out_pk = straighten_cardinal_wall_runs(pocket, 0.02, _edge_axis, _is_smooth_arc_edge, _clean_collinear)
        self.assertIn(12.0, {round(pt[0], 1) for pt in out_pk if pt[1] >= 70})
        # 4. 1.60 m x 0.70 m doorway/alcove must NOT be aligned across
        alcove = [[10, 120], [10, 90], [45, 90], [45, 10], [12, 10], [12, 0], [90, 0], [90, 120]]
        out_al = straighten_cardinal_wall_runs(alcove, 0.02, _edge_axis, _is_smooth_arc_edge, _clean_collinear)
        self.assertEqual(sorted({round(pt[0], 1) for pt in out_al if pt[0] < 20}), [10.0, 12.0])

    def test_v155_preserves_cabinet_tabs_noisy_sliding_door_and_stair_post(self):
        # 1. Kitchen-style reversing terminal cabinet end tab preserved while wall flattens
        cab = [[10, 480], [10, 415], [60, 415], [60, 414], [100, 414], [100, 416], [103, 416], [103, 410], [115, 410], [115, 480]]
        out_cab = straighten_cardinal_wall_runs(cab, 0.02, _edge_axis, _is_smooth_arc_edge, _clean_collinear)
        self.assertIn((103.0, 416.0), {(round(x, 1), round(y, 1)) for x, y in out_cab})
        # 2. Noisy stepped multi-pane sliding glass door keeps distinct panes (y=88 and y=85)
        noisy_door = [
            [70, 140], [70, 92], [90, 92], [90, 88],
            [115, 88], [115, 89], [135, 89], [135, 87], [155, 87], [155, 88], [180, 88],
            [180, 85], [205, 85], [205, 86], [228, 86], [228, 85], [250, 85], [250, 140],
        ]
        out_nd = straighten_cardinal_wall_runs(noisy_door, 0.02, _edge_axis, _is_smooth_arc_edge, _clean_collinear)
        ys_top = sorted({round(y, 0) for x, y in out_nd if y < 100})
        self.assertGreaterEqual(len(ys_top), 2)
        self.assertEqual(min(ys_top), 85.0)
        # 3. Stair post bump-out (6 cm x 20 cm) at end of long wall preserved
        stair_post = [[45, 1000], [45, 934], [88, 934], [88, 937], [98, 937], [98, 860], [140, 860], [140, 1000]]
        out_sp = straighten_cardinal_wall_runs(stair_post, 0.02, _edge_axis, _is_smooth_arc_edge, _clean_collinear)
        self.assertIn(937.0, {round(y, 1) for x, y in out_sp})
        # 4. 6 cm thick (max_d=4, thick=2.75) cabinet end protrusion preserved while flat max_d=1 dots dropped
        arr = np.full((60, 60), 205, dtype=np.uint8)
        arr[10:50, 10:50] = 254
        close = np.zeros_like(arr, dtype=bool)
        arr[25:29, 10:14] = 0
        arr[25, 10] = 254  # 11 px / span 4 = thick 2.75, max_d=4
        arr[40:42, 10] = 0  # flat max_d=1 noise
        close[25:29, 10:14] = True
        close[40:42, 10] = True
        raw_occ = arr < 100
        nav_free = arr == 254
        raw_occ[25:29, 10:14] = True
        raw_occ[40:42, 10] = True
        nav_free[25:29, 10:14] = True
        nav_free[40:42, 10] = True
        nav_free[25, 10] = True
        raw_occ[25, 10] = False
        tk = mc._preserve_thin_wall_features(raw_occ, nav_free, resolution=0.02, close_occ=close)
        self.assertTrue(bool(np.any(tk[25:29, 10:14])))
        self.assertFalse(bool(np.any(tk[40:42, 10])))
        # 5. Reversed (leading) cabinet end tab and CCW leading tab must both survive
        out_rev = straighten_cardinal_wall_runs(list(reversed(cab)), 0.02, _edge_axis, _is_smooth_arc_edge, _clean_collinear)
        self.assertIn((103.0, 416.0), {(round(x, 1), round(y, 1)) for x, y in out_rev})
        ccw = [[0, 0], [10, 0], [10, 6], [13, 6], [13, 4], [53, 4], [53, 5], [103, 5], [103, 60], [0, 60]]
        out_ccw = straighten_cardinal_wall_runs(ccw, 0.02, _edge_axis, _is_smooth_arc_edge, _clean_collinear)
        self.assertIn((10.0, 6.0), {(round(x, 1), round(y, 1)) for x, y in out_ccw})
        # 6. Shared _pane_step prevents merging a 1.76 px (3.52 cm) stepped pane
        from poly_straighten import _flatten_stepped_panes, _is_stepped_multi_pane
        segs_edge = [(0, 1, 45.0, 88.0, 0.0), (2, 3, 45.0, 89.76, 1.76)]
        self.assertTrue(_is_stepped_multi_pane(segs_edge, 0.02))
        pts_edge = [[0.0, 88.0], [45.0, 88.0], [45.0, 89.76], [90.0, 89.76]]
        self.assertFalse(_flatten_stepped_panes(pts_edge, segs_edge, "H", 0.02))

    def test_v156_gradual_drift_flattens_and_jamb_wobble_cleans(self):
        # Kitchen-style north wall with gradual 1.0-1.5 px SLAM drift ending in a reversing 3x2 px cabinet end tab
        kit = [
            [86, 480], [86, 416.5], [102, 416.5], [102, 414.5],
            [151, 414.5], [151, 413.0], [156, 413.0], [156, 412.0],
            [179, 412.0], [179, 413.0], [201, 413.0], [201, 416.0],
            [204, 416.0], [204, 410.0], [220, 410.0], [220, 480],
        ]
        out_k = straighten_cardinal_wall_runs(kit, 0.02, _edge_axis, _is_smooth_arc_edge, _clean_collinear)
        mid_ys = sorted({round(y, 1) for x, y in out_k if 86 <= x < 201 and y < 440})
        self.assertEqual(len(mid_ys), 1)
        self.assertIn((204.0, 416.0), {(round(x, 1), round(y, 1)) for x, y in out_k})
        # 1-px wobble immediately after a door jamb flattens when adjacent wall continues
        jamb = [[20, 140], [20, 85], [60, 85], [60, 94], [66, 94], [66, 93], [96, 93], [96, 140]]
        out_j = straighten_cardinal_wall_runs(jamb, 0.02, _edge_axis, _is_smooth_arc_edge, _clean_collinear)
        east_ys = sorted({round(y, 1) for x, y in out_j if x > 60 and y < 110})
        self.assertEqual(east_ys, [93.0])

    def test_v156_glass_door_panel_alignment_and_negative_cases(self):
        from map_glass_panels import align_glass_door_panels
        h, w, res = 140, 260, 0.02
        fe = np.zeros((h, w), dtype=bool)
        fe[52:120, 20:240] = True
        fe[48:52, 40:220] = True  # merged glass opening (180 px = 3.60 m)
        fe[48:50, 99:102] = False  # mullion 1
        fe[48:50, 159:162] = False  # mullion 2
        pruned_out = np.zeros((h, w), dtype=bool)
        pruned_out[30:48, 55:110] = True  # large bleed lobe over west/mid pane
        pruned_out[28:48, 155:210] = True  # large bleed lobe over east pane (gap <= 1.30 m)
        co = np.zeros((h, w), dtype=bool)
        co[48, 44:96] = True  # west pane rail -> fy = 49
        co[46, 104:156] = True  # mid pane rail -> fy = 47
        co[44, 164:216] = True  # east pane rail -> fy = 45
        co[47:50, 99:102] = True  # mullion 1 close hits
        co[45:49, 159:162] = True  # mullion 2 close hits
        occ = co.copy()
        occ_lidar = occ.copy()
        vis = np.zeros((h, w), dtype=bool)
        vis[55:115, 25:235] = True
        ok = align_glass_door_panels(fe, pruned_out, co, vis, occ, res)
        self.assertTrue(ok)
        # Verify 3 flat stepped panels: y=49, y=47, y=45
        def top_y(c):
            return int(np.where(fe[40:60, c])[0][0] + 40)
        self.assertEqual(top_y(70), 49)
        self.assertEqual(top_y(130), 47)
        self.assertEqual(top_y(190), 45)
        # Mullion nub cleared from nav occ copy, untouched in occ_lidar
        self.assertFalse(bool(np.any(occ[49:52, 99:102])))
        self.assertTrue(bool(np.any(occ_lidar[49:50, 99:102])))
        # Visited-floor safety guard: visited pixel inside west pane prevents pushing wall over it
        fe2 = np.zeros((h, w), dtype=bool)
        fe2[52:120, 20:240] = True
        fe2[48:52, 40:220] = True
        fe2[48:50, 99:102] = False
        fe2[48:50, 159:162] = False
        vis2 = vis.copy()
        vis2[47, 65] = True
        co2 = co.copy()
        occ2 = co.copy()
        self.assertTrue(align_glass_door_panels(fe2, pruned_out, co2, vis2, occ2, res))
        self.assertTrue(bool(fe2[47, 65]))
        # Negative case: flat single-level glass window (step span < 2 px) stays untouched
        fe3 = np.zeros((h, w), dtype=bool)
        fe3[52:120, 20:240] = True
        fe3[48:52, 40:220] = True
        co3 = np.zeros((h, w), dtype=bool)
        co3[47, 44:96] = True
        co3[47, 104:156] = True
        co3[47, 164:216] = True
        co3[48:50, 99:102] = True
        co3[48:50, 159:162] = True
        self.assertFalse(align_glass_door_panels(fe3, pruned_out, co3, vis, co3.copy(), res))

    def test_v156_diagonal_corner_noise_off_island_not_restored(self):
        h, w = 80, 80
        nav_free = np.ones((h, w), dtype=bool)
        nav_free[20:41, 20:41] = False  # interior island (coffee table) r=20..40, c=20..40
        isl_nav = np.zeros((h, w), dtype=bool)
        isl_nav[20:41, 20:41] = True
        island_mask = build_island_mask([{"snapped_rect": True, "nav_mask": isl_nav}], (h, w), pad=1, snapped_only=False)
        raw_occ = np.zeros((h, w), dtype=bool)
        close_occ = np.zeros((h, w), dtype=bool)
        # 2-px streak diagonally touching SE corner (40, 40) at (41, 41..42)
        raw_occ[41, 41:43] = True
        close_occ[41, 41:43] = True
        tk = mc._preserve_thin_wall_features(raw_occ, nav_free, resolution=0.02, close_occ=close_occ, exclude_mask=island_mask)
        self.assertFalse(bool(np.any(tk[41, 41:43])))


if __name__ == "__main__":
    unittest.main()
