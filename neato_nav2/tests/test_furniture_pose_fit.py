#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for rigid multi-leg fit hardening, atomic ephemeral leg deltas, and cache keys."""

import math
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
TESTS_DIR = os.path.dirname(__file__)
for _p in (APP_DIR, TESTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from driver.bumper_context import (
    extract_nonwall_lidar_hits,
    fit_rigid_furniture_pose,
    known_legs_cache_key,
    lidar_hits_near_point,
    ray_clears_point,
)
from driver.live_env_scan import LiveEnvScanMixin
from driver.live_env_store import LiveEnvStoreMixin
from test_bumper_context import _make_smap, _rigid_transform, _simulate_leg_scan, _StubBumperDriver


class FurniturePoseFitTests(unittest.TestCase):
    def test_rigid_4leg_requires_two_hits_when_old_pivot_not_cleared(self):
        td = tempfile.mkdtemp(prefix="fpf_4leg_")
        try:
            smap = _make_smap(td, h=150, w=150, res=0.02)
            old_chair = [(1.295, 1.28), (1.705, 1.28), (1.705, 1.72), (1.295, 1.72)]
            new_chair = _rigid_transform(old_chair, dx=0.12, dy=-0.05, deg=15.0)
            outlines = [{"kind": "rect4", "corners": [list(p) for p in old_chair]}]
            rx, ry, rth = 0.90, 1.20, 0.0
            # Only 1 other leg hit (corner 1); blind-out old pivot & remaining 2 corners (<0.16 m = no hit, no clear).
            ranges = _simulate_leg_scan(rx, ry, rth, [new_chair[1]], default_r=3.0, cone_deg=1)
            for c_pt in (old_chair[0], new_chair[2], new_chair[3]):
                ang = int(round(math.degrees(math.atan2(c_pt[1] - ry, c_pt[0] - rx) - rth)))
                for off in range(-4, 5):
                    ranges[(ang + off) % 360] = 0.12
            self.assertIsNone(fit_rigid_furniture_pose(new_chair[0][0], new_chair[0][1], outlines, rx, ry, rth, 0.0, 0.0, ranges, smap["dist_map"], smap))
            # Leave old pivot ray-cleared -> other_hits == 1 with old_pivot_clr is accepted.
            ranges_clr = _simulate_leg_scan(rx, ry, rth, [new_chair[1]], default_r=3.0, cone_deg=1)
            for c_pt in (new_chair[2], new_chair[3]):
                ang = int(round(math.degrees(math.atan2(c_pt[1] - ry, c_pt[0] - rx) - rth)))
                for off in range(-4, 5):
                    ranges_clr[(ang + off) % 360] = 0.12
            rf = fit_rigid_furniture_pose(new_chair[0][0], new_chair[0][1], outlines, rx, ry, rth, 0.0, 0.0, ranges_clr, smap["dist_map"], smap)
            self.assertIsNotNone(rf)
            self.assertEqual(rf["other_hits"], 1)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_ranges_with_none_and_non_numeric_entries_do_not_crash(self):
        td = tempfile.mkdtemp(prefix="fpf_none_")
        try:
            smap = _make_smap(td, h=100, w=100, res=0.02)
            bad = [None, "bad", float("nan"), float("inf")] * 90
            bad[0] = 0.80
            self.assertTrue(lidar_hits_near_point(0.5, 1.0, 0.0, 0.0, 0.0, bad, 1.30, 1.0, radius_m=0.05))
            self.assertTrue(ray_clears_point(0.5, 1.0, 0.0, 0.0, 0.0, bad, 0.90, 1.0))
            hits = extract_nonwall_lidar_hits(0.5, 1.0, 0.0, 0.0, 0.0, bad, smap["dist_map"], smap)
            self.assertEqual(len(hits), 1)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_atomic_leg_delta_re_stamp_after_clear_and_bookkeeping(self):
        td = tempfile.mkdtemp(prefix="fpf_atomic_")
        try:
            smap = _make_smap(td, h=100, w=100, res=0.02)

            class _AtomicStub(_StubBumperDriver, LiveEnvScanMixin, LiveEnvStoreMixin):
                def _env_paths(self):
                    return (os.path.join(td, "live.yaml"), os.path.join(td, "map_live_plan.pgm"))

                def _env_yaml_path(self):
                    return os.path.join(td, "live.yaml")

                def _compute_live_env_masks(self, free):
                    return (self._env_log_odds >= 2.2) & free, self._env_log_odds <= -2.0

                def _sync_nav2_live_map_async(self, path, force=False):
                    pass

            drv = _AtomicStub(smap, pose=(0.50, 0.50, 0.0))
            drv._env_log_odds = np.zeros((100, 100), dtype=np.float32)
            drv._env_leg_cleared_mask = np.zeros((100, 100), dtype=bool)
            drv._env_bumper_pinned = np.zeros((100, 100), dtype=bool)
            drv._env_structural_mask = smap["occ"]
            drv._ensure_live_env_grid = lambda sm: True
            self.assertTrue(drv._apply_ephemeral_leg_delta([(1.00, 1.00)], []))
            rr, cc = 99 - int(round(1.00 / 0.02)), int(round(1.00 / 0.02))
            self.assertLessEqual(float(drv._env_log_odds[rr, cc]), -3.0)
            self.assertTrue(drv._env_leg_cleared_mask[rr, cc])
            self.assertTrue(drv._env_dirty)
            self.assertGreater(drv._live_env_cleared_cells, 0)
            self.assertTrue(drv._apply_ephemeral_leg_delta([], [(1.00, 1.00)]))
            self.assertAlmostEqual(float(drv._env_log_odds[rr, cc]), 2.5, places=4)
            self.assertFalse(drv._env_leg_cleared_mask[rr, cc])
            self.assertGreater(drv._live_env_added_cells, 0)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_known_legs_cache_key_invalidates_on_outlines_mtime(self):
        td = tempfile.mkdtemp(prefix="fpf_key_")
        try:
            mp = os.path.join(td, "map.pgm")
            dp = os.path.join(td, "map_display.pgm")
            op = os.path.join(td, "furniture_outlines.json")
            for p in (mp, dp, op):
                with open(p, "w", encoding="utf-8") as f:
                    f.write("[]")
            k1 = known_legs_cache_key(mp, dp)
            os.utime(op, (k1[3] + 5.0, k1[3] + 5.0))
            k2 = known_legs_cache_key(mp, dp)
            self.assertNotEqual(k1, k2)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_session_cache_unchanged_when_live_env_inactive(self):
        td = tempfile.mkdtemp(prefix="fpf_noenv_")
        try:
            smap = _make_smap(td, h=150, w=150, res=0.02)
            old_chair = [(1.295, 1.28), (1.705, 1.28), (1.705, 1.72), (1.295, 1.72)]
            new_chair = _rigid_transform(old_chair, dx=0.12, dy=-0.05, deg=15.0)
            outlines = [{"kind": "rect4", "corners": [list(p) for p in old_chair]}]

            class _NoEnvStub(_StubBumperDriver, LiveEnvStoreMixin):
                def _apply_ephemeral_leg_delta(self, clear_pts, stamp_pts):
                    return LiveEnvStoreMixin._apply_ephemeral_leg_delta(self, clear_pts, stamp_pts)

            drv = _NoEnvStub(smap, pose=(0.90, 1.20, 0.0))
            drv._env_log_odds = None
            drv._ensure_live_env_grid = lambda sm: False
            drv._known_legs_cache_key = (smap["pgm_path"], 0.0, 0.0, 0.0, 0.0)
            drv._known_legs_cache = (np.array(old_chair, dtype=np.float64), outlines)
            drv._get_known_legs_and_outlines = lambda sm: drv._known_legs_cache
            leg_info = {"rigid_fit": {"outline_idx": 0, "kind": "rect4", "old_corners": old_chair, "new_corners": new_chair, "dpos_m": 0.13, "dyaw_deg": 15.0, "other_hits": 3, "total_other": 3}}
            drv._apply_furniture_shift(new_chair[0][0], new_chair[0][1], leg_info, True)
            _, cached_outlines = drv._known_legs_cache
            self.assertEqual(cached_outlines[0]["corners"], [list(p) for p in old_chair])
        finally:
            shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
