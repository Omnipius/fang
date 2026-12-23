#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Regression tests for swath-aware mid-sweep replanning and transit_stripe preservation."""

import logging
import os
import shutil
import sys
import tempfile
import threading
import types
import unittest

import numpy as np
from PIL import Image

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import live_replan
from web.cleaned_tracker import CleanedAreaTracker
from web.mission_replan import MissionReplanMixin
from web.mission_stripes import MissionStripesMixin
from web.replan_guard import ReplanGuard


def _make_tracker(h: int = 120, w: int = 120, res: float = 0.02) -> CleanedAreaTracker:
    return CleanedAreaTracker({"width": w, "height": h, "resolution": res, "origin": [0.0, 0.0, 0.0]})


class _StubMission(MissionStripesMixin, MissionReplanMixin):
    def __init__(self, new_zp):
        self.lock = threading.Lock()
        self.wp_total = 10
        self._new_zp = new_zp
        self.mgr = types.SimpleNamespace(
            get_logger=lambda: logging.getLogger("test_replan"),
            last_preview={"zone_plans": [{"zone_id": "z", "orig": True}], "segments": [[[0.5, 0.4], [0.5, 1.4], "stripe", "z", 1]]},
        )

    def _eval_replan_trigger(self, *args, **kwargs):
        return False, (0.5, 0.5)

    def _replan_single_zone(self, zid, cur_xy):
        return dict(self._new_zp)


class LiveReplanSwathTests(unittest.TestCase):
    def test_narrow_uncleaned_strip_between_passes_is_kept(self):
        # 2 cm grid: two parallel cleaned passes leave an 8 cm (4 px) uncleaned strip at cols 58..61 (x=1.16..1.22).
        # Old rad=2 (+-4 cm) np.any check touches col 62 (True) from x=1.20 (col 60), falsely scoring 1.00.
        tr = _make_tracker(h=120, w=120, res=0.02)
        tr.grid[10:110, 35:58] = True
        tr.grid[10:110, 62:78] = True
        narrow_stripe = [
            {"x": 1.20, "y": 0.40, "yaw": 1.571, "action": "drive", "phase": "stripe", "run_id": 0},
            {"x": 1.20, "y": 1.80, "yaw": 1.571, "action": "drive", "phase": "stripe", "run_id": 0},
        ]
        # Meanwhile a stripe whose entire +-11 cm brush swath is cleaned (centered at x=0.92, cols 40..52) is dropped.
        cleaned_stripe = [
            {"x": 0.92, "y": 0.40, "yaw": 1.571, "action": "drive", "phase": "stripe", "run_id": 1},
            {"x": 0.92, "y": 1.80, "yaw": 1.571, "action": "drive", "phase": "stripe", "run_id": 1},
        ]
        self.assertGreater(live_replan.segment_cleaned_fraction(narrow_stripe, tr), 0.95)
        self.assertEqual(live_replan.segment_cleaned_fraction(narrow_stripe, tr, radius_cells=0), 0.0)
        rem = live_replan.filter_uncleaned_stripes(narrow_stripe + cleaned_stripe, tr, (1.20, 0.35))
        self.assertEqual(len(rem), 2)
        self.assertAlmostEqual(rem[0]["x"], 1.20, places=2)
        self.assertAlmostEqual(rem[1]["x"], 1.20, places=2)

    def test_transit_stripe_start_waypoint_with_run_id_is_preserved(self):
        wps = [
            {"x": 0.2, "y": 0.2, "action": "drive", "phase": "stripe", "run_id": 0},
            {"x": 0.2, "y": 1.0, "action": "drive", "phase": "stripe", "run_id": 0},
            {"x": 1.5, "y": 0.2, "action": "drive", "phase": "transit_stripe", "run_id": None},
            {"x": 2.0, "y": 0.2, "action": "drive", "phase": "transit_stripe", "run_id": 1},
            {"x": 2.0, "y": 1.2, "action": "drive", "phase": "stripe", "run_id": 1},
        ]
        runs = live_replan._split_stripe_runs(wps)
        self.assertEqual(len(runs), 3)
        self.assertEqual(runs[1][0]["run_id"], None)
        self.assertEqual(len(runs[2]), 2)
        self.assertEqual(runs[2][0]["phase"], "stripe")
        self.assertAlmostEqual(runs[2][0]["x"], 2.0)
        self.assertAlmostEqual(runs[2][0]["y"], 0.2)

        tr = _make_tracker(h=120, w=140, res=0.02)
        rem = live_replan.filter_uncleaned_stripes(wps, tr, (2.0, 0.1))
        # Standalone run_id=None transit waypoint is dropped; both run 0 and full run 1 are kept.
        self.assertEqual(len(rem), 4)
        self.assertTrue(all(w.get("phase") == "stripe" for w in rem))

    def test_zone_has_newly_opened_floor_ignores_small_wall_jitter_but_catches_furniture(self):
        tmp = tempfile.mkdtemp(prefix="lr_jit_")
        try:
            base = np.full((100, 100), 254, dtype=np.uint8)
            live = base.copy()
            # 50 cells at 2 cm = 0.02 m2 (below 0.06 m2 default) -> ignored
            base[20:25, 20:30] = 0
            bp, lp = os.path.join(tmp, "b.pgm"), os.path.join(tmp, "l.pgm")
            Image.fromarray(base).save(bp)
            Image.fromarray(live).save(lp)
            meta = {"resolution": 0.02, "origin": [0.0, 0.0, 0.0]}
            poly = [[0.2, 0.2], [1.8, 0.2], [1.8, 1.8], [0.2, 1.8]]
            self.assertFalse(live_replan.zone_has_newly_opened_floor(bp, lp, poly, meta))

            # 200 cells at 2 cm = 0.08 m2 (above 0.06 m2 default) -> triggers
            base[40:50, 40:60] = 0
            Image.fromarray(base).save(bp)
            self.assertTrue(live_replan.zone_has_newly_opened_floor(bp, lp, poly, meta))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_proactive_empty_replan_does_not_drop_remaining_uncleaned_stripes(self):
        stub = _StubMission(new_zp={"zone_id": "z", "stripe_waypoints": [], "edge_waypoints": [], "furniture_edge_waypoints": [], "_segments": []})
        tr = _make_tracker(h=100, w=100, res=0.02)
        stripes = [
            {"x": 0.5, "y": 0.4, "yaw": 1.571, "action": "drive", "phase": "stripe", "run_id": 0},
            {"x": 0.5, "y": 1.4, "yaw": 1.571, "action": "drive", "phase": "stripe", "run_id": 0},
        ]
        orig_zp = {"zone_id": "z", "orig": True}
        orig_segs = [[[0.5, 0.4], [0.5, 1.4], "stripe", "z", 1]]
        guard = ReplanGuard("stripe", plan_env_ver=1)
        rs = {"tracker": tr, "zone_plans": [orig_zp], "step_done": 1, "total_steps": 10}
        ctx = {"idx": 0, "guard": guard}
        out = stub._maybe_stripe_replan(rs, ctx, stripes, "z", "Room", 0, [], {"live_env_version": 5, "amcl": [0.5, 0.4, 0.0]})
        self.assertIsNone(out)
        self.assertEqual(guard.plan_env_ver, 1)
        self.assertEqual(stub.wp_total, 10)
        self.assertIs(rs["zone_plans"][0], orig_zp)
        self.assertEqual(stub.mgr.last_preview["segments"], orig_segs)


if __name__ == "__main__":
    unittest.main()
