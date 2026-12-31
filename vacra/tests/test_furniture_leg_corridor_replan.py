#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for stale shifted chair-leg deduplication and leg-corridor stripe preservation."""

import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import local_replan as lr
from local_replan_helpers import _compute_full_split
from local_stripe_replan import patch_stripes_local
from local_stripe_replan_helpers import filter_patched_subruns, reachable_subrun_mask
from planner.live_map_prep import _drop_stale_shifted_legs, _merge_live_env


def _save_pgm(path: str, arr: np.ndarray) -> None:
    Image.fromarray(arr.astype(np.uint8), "L").save(path, format="PPM")


def _make_leg_shift_maps(td: str, shift_cols: int = 3):
    """Room (res=0.02) with two chair legs flanking a corridor that shift right by shift_cols (6cm)."""
    h, w, res = 120, 120, 0.02
    base = np.full((h, w), 0, dtype=np.uint8)
    base[10:110, 10:110] = 254
    disp = base.copy()
    # Two static 4x4cm chair legs at cols 46..47 and 72..73 (gap = 24 cells = 48cm center aisle at col 59)
    disp[58:60, 46:48] = 0
    disp[58:60, 72:74] = 0
    live = base.copy()
    # Shifted live legs: moved right by shift_cols (still ~48cm gap, but centered at col 59+shift_cols)
    live[58:60, 46 + shift_cols : 48 + shift_cols] = 0
    live[58:60, 72 + shift_cols : 74 + shift_cols] = 0
    map_pgm = os.path.join(td, "map.pgm")
    disp_pgm = os.path.join(td, "map_display.pgm")
    live_pgm = os.path.join(td, "map_live_plan.pgm")
    _save_pgm(map_pgm, base)
    _save_pgm(disp_pgm, disp)
    _save_pgm(live_pgm, live)
    meta = {"resolution": res, "origin": [0.0, 0.0, 0.0]}
    poly = [[0.2, 0.2], [2.2, 0.2], [2.2, 2.2], [0.2, 2.2]]
    return map_pgm, disp_pgm, live_pgm, meta, poly, base, disp, live


class FurnitureLegCorridorReplanTests(unittest.TestCase):
    def test_drop_stale_shifted_legs_removes_only_replaced_free_static_legs(self):
        res = 0.02
        legs_occ = np.zeros((60, 60), dtype=bool)
        legs_occ[20:22, 10:12] = True  # shifted leg (now free on live, replaced 6cm right)
        legs_occ[20:22, 40:42] = True  # unshifted leg (no nearby live small obs)
        legs_occ[40:42, 10:12] = True  # still occupied on live (< 100)
        larr = np.full((60, 60), 254, dtype=np.uint8)
        larr[40:42, 10:12] = 0
        added_small = np.zeros((60, 60), dtype=bool)
        added_small[20:22, 13:15] = True  # 3 cells = 6cm right of first leg

        out = _drop_stale_shifted_legs(legs_occ, larr, added_small, res)
        self.assertFalse(bool(np.any(out[20:22, 10:12])))
        self.assertTrue(bool(np.all(out[20:22, 40:42])))
        self.assertTrue(bool(np.all(out[40:42, 10:12])))

    def test_merge_live_env_and_compute_full_split_dedup_shifted_legs(self):
        with tempfile.TemporaryDirectory() as td:
            map_pgm, disp_pgm, live_pgm, meta, _poly, base, disp, live = _make_leg_shift_maps(td, shift_cols=3)
            static_free = base >= 230
            legs_static = static_free & (disp < 100)
            _free, _wall, merged_legs, _clr = _merge_live_env(base, static_free.copy(), base < 100, legs_static, live_pgm, res=0.02)
            # Old static positions (46..47 and 72..73) are dropped; live positions (49..50 and 75..76) are kept.
            self.assertFalse(bool(np.any(merged_legs[58:60, 46:48])))
            self.assertTrue(bool(np.all(merged_legs[58:60, 49:51])))

            solid_s, small_s = _compute_full_split(base, live, disp, res=0.02)
            self.assertFalse(bool(np.any(solid_s[58:60, 46:51])))
            self.assertFalse(bool(np.any(small_s[58:60, 46:48])))
            self.assertTrue(bool(np.all(small_s[58:60, 49:51])))

    def test_build_local_roi_exposes_safe_leg_with_tighter_leg_clearance_only(self):
        with tempfile.TemporaryDirectory() as td:
            map_pgm, disp_pgm, live_pgm, meta, poly, _b, _d, _l = _make_leg_shift_maps(td, shift_cols=3)
            roi = lr.build_local_roi_masks(
                map_pgm, live_pgm, meta, [[1.2, 1.2]], display_pgm=disp_pgm, zone_poly=poly,
                wall_clearance_m=0.193, edge_clearance_m=0.188, leg_clearance_m=0.188, kin={"half_w": 0.168},
            )
            self.assertIn("safe_leg", roi)
            # safe_leg is a superset of safe, and never violates safe_walls.
            self.assertTrue(bool(np.all(roi["safe_leg"][roi["safe"]])))
            self.assertTrue(bool(np.all(roi["safe_walls"][roi["safe_leg"]])))
            self.assertGreater(int(np.count_nonzero(roi["safe_leg"])), int(np.count_nonzero(roi["safe"])))

    def test_patch_stripes_preserves_leg_corridor_and_recenters_laterally(self):
        with tempfile.TemporaryDirectory() as td:
            # Shift legs 4 cols (8cm) right so original x=1.18 centerline gets tight, but x=1.24 is wide open.
            map_pgm, disp_pgm, live_pgm, meta, poly, _b, _d, _l = _make_leg_shift_maps(td, shift_cols=4)
            run = [
                {"x": 1.18, "y": 0.60, "yaw": 1.57, "phase": "stripe", "action": "drive", "run_id": 1},
                {"x": 1.18, "y": 1.20, "yaw": 1.57, "phase": "stripe", "action": "drive", "run_id": 1},
                {"x": 1.18, "y": 1.80, "yaw": 1.57, "phase": "stripe", "action": "drive", "run_id": 1},
            ]
            res = patch_stripes_local(
                run, 0, (1.18, 0.50), poly, 90.0, 0.19, meta, map_pgm, live_pgm,
                display_pgm=disp_pgm, zid="dr", zname="Dining", blocked=True,
                kin={"half_w": 0.168}, wall_clearance_m=0.193, edge_clearance_m=0.188, leg_clearance_m=0.188,
            )
            self.assertIsNotNone(res)
            patched, info = res
            drives = [w for w in patched if w.get("action", "drive") == "drive"]
            self.assertGreaterEqual(len(drives), 2)
            # Continuous run spans the full corridor across y=1.2 (row 59) instead of being deleted!
            ys = [w["y"] for w in drives]
            self.assertLessEqual(min(ys), 0.70)
            self.assertGreaterEqual(max(ys), 1.70)
            self.assertEqual(info["mode"], "blocked")

    def test_patch_stripes_clips_solid_obstacle_and_skips_far_live_obs(self):
        with tempfile.TemporaryDirectory() as td:
            h, w, res = 120, 120, 0.02
            base = np.full((h, w), 0, dtype=np.uint8)
            base[10:110, 10:110] = 254
            live_far = base.copy()
            # Live obstacle 28cm east (14 cells) of stripe at x=1.00 (col 50 -> col 64)
            live_far[56:64, 64:68] = 0
            map_pgm = os.path.join(td, "map.pgm")
            far_pgm = os.path.join(td, "live_far.pgm")
            _save_pgm(map_pgm, base)
            _save_pgm(far_pgm, live_far)
            meta = {"resolution": res, "origin": [0.0, 0.0, 0.0]}
            poly = [[0.2, 0.2], [2.2, 0.2], [2.2, 2.2], [0.2, 2.2]]
            run = [
                {"x": 1.00, "y": 0.60, "yaw": 1.57, "phase": "stripe", "action": "drive", "run_id": 1},
                {"x": 1.00, "y": 1.20, "yaw": 1.57, "phase": "stripe", "action": "drive", "run_id": 1},
                {"x": 1.00, "y": 1.80, "yaw": 1.57, "phase": "stripe", "action": "drive", "run_id": 1},
            ]
            patched_far, info_far = patch_stripes_local(
                run, 0, (1.0, 0.5), poly, 90.0, 0.19, meta, map_pgm, far_pgm,
                zid="z", zname="Room", blocked=True, kin={"half_w": 0.168}, wall_clearance_m=0.193,
            )
            self.assertEqual(info_far["affected_runs"], 0)
            self.assertEqual(len(patched_far), 3)

            # Solid wall blocking the entire width forces a clean clip/split.
            live_wall = base.copy()
            live_wall[52:68, 10:110] = 0
            wall_pgm = os.path.join(td, "live_wall.pgm")
            _save_pgm(wall_pgm, live_wall)
            patched_w, info_w = patch_stripes_local(
                run, 0, (1.0, 0.5), poly, 90.0, 0.19, meta, map_pgm, wall_pgm,
                zid="z", zname="Room", blocked=True, kin={"half_w": 0.168}, wall_clearance_m=0.193,
            )
            self.assertEqual(info_w["affected_runs"], 1)
            ys = [w["y"] for w in patched_w if w.get("action", "drive") == "drive"]
            # Must NOT jump straight across the sealed solid wall (no single segment crossing y=1.0..1.4).
            self.assertTrue(any(abs(b - a) > 0.30 for a, b in zip(ys[:-1], ys[1:])) or len(ys) < 4)

    def test_filter_patched_subruns_drops_unreachable_and_short_split_stubs(self):
        nav = np.ones((100, 100), dtype=bool)
        # Solid horizontal divider seals rows 45..55.
        nav[45:55, :] = False
        roi = {"h": 100, "w": 100, "res": 0.02, "ox": 0.0, "oy": 0.0}
        reach = reachable_subrun_mask(nav, roi, (0.5, 0.4), lr.w2roi)
        # Bottom half (y < 0.90) is reachable; top half (y > 1.10) is sealed off.
        len_fn = lambda pts: sum(((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5 for a, b in zip(pts[:-1], pts[1:]))
        single_short = [[(0.5, 0.30), (0.5, 0.55)]]  # 0.25m, intact single run
        self.assertEqual(len(filter_patched_subruns(single_short, roi, reach, lr.w2roi, len_fn)), 1)

        split_stubs = [
            [(0.5, 0.30), (0.5, 0.55)],  # 0.25m stub on reachable side -> drop
            [(1.5, 0.30), (1.5, 0.55)],  # 0.25m stub on reachable side -> drop
            [(0.5, 1.25), (0.5, 1.85)],  # 0.60m on unreachable side -> drop
            [(1.0, 0.20), (1.0, 0.75)],  # 0.55m on reachable side -> keep
        ]
        kept = filter_patched_subruns(split_stubs, roi, reach, lr.w2roi, len_fn)
        self.assertEqual(kept, [[(1.0, 0.20), (1.0, 0.75)]])

        # Pose far outside ROI leaves nav unfiltered.
        self.assertIs(reachable_subrun_mask(nav, roi, (9.0, 9.0), lr.w2roi), nav)


if __name__ == "__main__":
    unittest.main()
