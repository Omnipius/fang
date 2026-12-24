# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for v172 live-run fixes: anti-double-back, close-range hit-only live_env, post-skip entry."""

import math
import os
import sys
import threading
import time
import unittest

import numpy as np

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from web.cleaned_tracker import CleanedAreaTracker
from driver.bumper_context import terrain_hazard_points
from driver.bumper_tap_actions import BumperTapActionsMixin
from driver.live_env_scan import LiveEnvScanMixin
from driver.localization_helpers import eval_terrain_hazard
from driver.loc_guards import live_env_close_hits_trusted, live_env_scan_trusted
from driver.path_follower import PathFollowerMixin
from web.mission_eco import stripe_goal_already_covered, wp_already_passed_or_covered
from web.mission_replan import MissionReplanMixin


class _DummyLogger:
    def info(self, *_a, **_k): pass
    def warning(self, *_a, **_k): pass
    def error(self, *_a, **_k): pass


class _DummyDriver(LiveEnvScanMixin):
    def __init__(self, h=40, w=40, res=0.05):
        self._env_lock = threading.Lock()
        self._env_log_odds = np.zeros((h, w), dtype=np.float32)
        self._env_structural_mask = np.zeros((h, w), dtype=bool)
        self._env_interior_clearable = np.zeros((h, w), dtype=bool)
        self._env_interior_clearable[20, 20] = True
        self._env_added_mask = np.zeros((h, w), dtype=bool)
        self._env_cleared_mask = np.zeros((h, w), dtype=bool)
        self._env_close_hit_counts = np.zeros((h, w), dtype=np.int32)
        self._env_static_hit_counts = np.zeros((h, w), dtype=np.int32)
        self._env_free_ray_counts = np.zeros((h, w), dtype=np.uint8)
        self._env_last_save_ts = 0.0
        self._env_last_nav2_sync_ts = 0.0
        self._env_last_reconcile_ts = 0.0
        self._env_last_reconcile_sig = None
        self._live_env_version = 1
        self._nav2_live_map_ver = 0
        self.saved = 0
        self.smap = {
            "h": h, "w": w, "res": res, "ox": 0.0, "oy": 0.0,
            "free": np.ones((h, w), dtype=bool),
            "occ": np.zeros((h, w), dtype=bool),
        }

    def get_logger(self): return _DummyLogger()
    def _ensure_live_env_grid(self, _smap): return True
    def _laser_offset(self): return (0.0, 0.0)
    def _env_yaml_path(self): return ""
    def _record_ir_discrepancies(self, *_a, **_k): pass
    def _maybe_persist_live_env(self, *_a, **_k):
        self.saved += 1
        return True


class _DummyFollower(PathFollowerMixin):
    def __init__(self, profile="edge"):
        self.motion_profile = profile


class TestFixAAndCNavigation(unittest.TestCase):
    def test_wp_already_passed_or_covered(self):
        tr = CleanedAreaTracker({"width": 80, "height": 80, "resolution": 0.05, "origin": [0.0, 0.0, 0.0]})
        tr.stamp_pose(1.00, 1.00, 0.0)
        tr.stamp_pose(1.20, 1.00, 0.0)
        wp = {"x": 1.20, "y": 1.00}
        nxt = {"x": 2.00, "y": 1.00}
        self.assertTrue(wp_already_passed_or_covered((1.10, 1.00), wp, nxt, tr, is_corner=False))
        self.assertFalse(wp_already_passed_or_covered((1.10, 1.00), wp, nxt, tr, is_corner=True))
        self.assertTrue(wp_already_passed_or_covered((1.15, 1.00), wp, nxt, tr, is_corner=True))
        self.assertTrue(wp_already_passed_or_covered((1.40, 1.00), wp, nxt, None, is_corner=False))
        self.assertFalse(wp_already_passed_or_covered((0.85, 1.00), wp, nxt, None, is_corner=False))
        self.assertTrue(stripe_goal_already_covered(None, [1.20, 1.00, 0.0], (1.28, 1.00), goal_yaw=0.0, is_corner=False))
        self.assertFalse(stripe_goal_already_covered(None, [1.20, 1.00, 0.0], (1.28, 1.00), goal_yaw=0.0, is_corner=True))

    def test_chain_absorbs_micro_jogs(self):
        wps = [
            {"x": 4.59, "y": 18.43, "phase": "edge", "action": "drive"},
            {"x": 4.59, "y": 18.49, "phase": "edge", "action": "drive"},
            {"x": 4.61, "y": 18.49, "phase": "edge", "action": "drive"},
            {"x": 4.61, "y": 18.80, "phase": "edge", "action": "drive"},
        ]
        t_idx, _via, end_c = MissionReplanMixin._chain_straight_drive_run(wps, 0)
        self.assertEqual(t_idx, 3)
        self.assertFalse(end_c)

    def test_driver_goal_overshot_or_close(self):
        drv = _DummyFollower("edge")
        ps_mid = {"has_yaw": False, "mid_goal": True, "min_dist_goal": 0.50}
        self.assertFalse(drv._goal_overshot_or_close(ps_mid, 0.16))
        self.assertFalse(drv._goal_overshot_or_close(ps_mid, 0.18))
        self.assertTrue(drv._goal_overshot_or_close(ps_mid, 0.21))
        self.assertTrue(drv._goal_overshot_or_close({"has_yaw": False, "mid_goal": True, "min_dist_goal": 0.50}, 0.10))
        ps_end = {"has_yaw": False, "mid_goal": False, "min_dist_goal": 0.50}
        self.assertFalse(drv._goal_overshot_or_close(ps_end, 0.10))
        self.assertTrue(drv._goal_overshot_or_close(ps_end, 0.15))

    def test_advance_after_skipped_corner_preserves_edge_reengage(self):
        ring = [
            {"x": 0.0, "y": 0.0, "action": "drive", "phase": "edge"},
            {"x": 4.65, "y": 17.17, "action": "drive", "phase": "edge", "corner": "inside"},
            {"x": 4.60, "y": 17.17, "action": "reverse", "phase": "edge_rev"},
            {"x": 4.60, "y": 17.17, "action": "rotate", "phase": "edge"},
            {"x": 4.65, "y": 17.52, "action": "drive", "phase": "edge_reengage"},
            {"x": 4.65, "y": 18.41, "action": "drive", "phase": "edge"},
        ]
        self.assertEqual(MissionReplanMixin._advance_after_skipped_corner(ring, 1), 4)


class TestFixBCloseRangeLiveEnv(unittest.TestCase):
    def test_close_hits_trusted_gate(self):
        self.assertFalse(live_env_scan_trusted(0.14, 0.025, 0.42, ray_blocked_frac=0.35))
        self.assertTrue(live_env_close_hits_trusted(0.14, 0.025, 0.42))
        self.assertFalse(live_env_close_hits_trusted(0.14, 0.055, 0.42))
        self.assertFalse(live_env_close_hits_trusted(0.14, 0.025, 0.42, drift_streak=2))

    def test_close_hits_only_adds_hits_without_clearing_furniture(self):
        drv = _DummyDriver()
        ranges = [3.0] * 360
        for d in range(85, 95):
            ranges[d] = 0.80
        drv._update_live_env_from_scan(drv.smap, ranges, 1.0, 1.0, 0.0, close_hits_only=True)
        hit_r = (40 - 1) - int(round(1.80 / 0.05))
        self.assertAlmostEqual(float(drv._env_log_odds[hit_r, 20]), 1.15, places=2)
        self.assertEqual(float(drv._env_log_odds[20, 20]), 0.0)
        drv._update_live_env_from_scan(drv.smap, ranges, 1.0, 1.0, 0.0, close_hits_only=True)
        self.assertGreaterEqual(float(drv._env_log_odds[hit_r, 20]), 2.2)

    def test_reconcile_throttle_is_3_5s(self):
        drv = _DummyDriver()
        now = time.monotonic()
        drv._env_last_save_ts = now - 2.0
        self.assertTrue(drv._reconcile_throttle_skip(now, False))
        drv._env_last_save_ts = now - 4.0
        self.assertFalse(drv._reconcile_throttle_skip(now, False))


class _DummyHazardActions(BumperTapActionsMixin):
    def __init__(self):
        self.amcl_pose = [1.0, 2.0, 0.0]
        self.last_ranges = [2.0] * 360
        for d in range(285, 340):
            self.last_ranges[d] = 0.40
        self.rotate_done_ev = threading.Event()
        self.stalled_ev = threading.Event()
        self.motion_profile = "edge"
        self.stamped = None
        self.backed = None
        self.sent_cmds = []
        self.cleared = False
        self.edge_hold = 0.0

    def get_logger(self): return _DummyLogger()
    def _maybe_set_edge_hold(self, hold_m, active): self.edge_hold = hold_m if active else 0.0
    def _stamp_confirmed_obstacle_to_live_env(self, pts): self.stamped = pts
    def _send_back_wait(self, dist_m, timeout_s=3.5): self.backed = dist_m
    def _min_lidar_sector(self, ranges, lo, hi): return min(ranges[d % 360] for d in range(lo, hi + 1))
    def _send_line(self, cmd): self.sent_cmds.append(cmd)
    def _wait_motion_ev(self, _ev, _tout): return True
    def _clear_costmaps(self, **_k): self.cleared = True


class TestFixDTerrainHazard(unittest.TestCase):
    def test_eval_terrain_hazard_cases(self):
        # Normal flat floor driving
        ok, _, _ = eval_terrain_hazard({"tier": 1, "dpos": 0.02, "dyaw_deg": 1.5, "cur_err": 0.04, "best_err": 0.03}, [], 10.0, 0.05, 0.0, 0.5)
        self.assertFalse(ok)
        # Sudden spike
        ok, reason, win = eval_terrain_hazard({"tier": 1, "dpos": 0.09, "dyaw_deg": 2.0, "cur_err": 0.07, "best_err": 0.03}, [], 10.0, 0.05, 0.0, 0.5)
        self.assertTrue(ok)
        self.assertIn("spike", reason)
        self.assertEqual(win, [])
        # Cumulative rapid wheel slip over 3 scans within 1.0s
        win = []
        for t in (10.0, 10.4, 10.8):
            ok, reason, win = eval_terrain_hazard({"tier": 1, "dpos": 0.05, "dyaw_deg": 2.0, "cur_err": 0.06, "best_err": 0.03}, win, t, 0.05, 0.0, 0.5)
        self.assertTrue(ok)
        self.assertIn("slip", reason)
        # Tilt-assisted climb
        ok, reason, _ = eval_terrain_hazard({"tier": 1, "dpos": 0.05, "dyaw_deg": 1.0, "cur_err": 0.05, "best_err": 0.03}, [], 10.0, 0.03, 0.0, 4.5)
        self.assertTrue(ok)
        self.assertIn("tilt", reason)
        # Poor LIDAR match or stationary -> no false positive
        ok_bad, _, _ = eval_terrain_hazard({"tier": 1, "dpos": 0.12, "dyaw_deg": 15.0, "cur_err": 0.25, "best_err": 0.14}, [], 10.0, 0.05, 0.0, 5.0)
        ok_idle, _, _ = eval_terrain_hazard({"tier": 1, "dpos": 0.12, "dyaw_deg": 15.0, "cur_err": 0.08, "best_err": 0.03}, [], 10.0, 0.0, 0.0, 5.0)
        self.assertFalse(ok_bad)
        self.assertFalse(ok_idle)
        # Progressive heading relock during active turn must not trip cumulative yaw slip
        win = []
        for t in (10.0, 10.2, 10.4):
            ok_turn, _, win = eval_terrain_hazard({"tier": 1, "dpos": 0.02, "dyaw_deg": -12.0, "cur_err": 0.09, "best_err": 0.032}, win, t, 0.08, 0.12, 0.0)
            self.assertFalse(ok_turn)
        # Straight driving cumulative yaw slip must still trip
        win = []
        for t in (10.0, 10.2):
            ok_yaw, yaw_reason, win = eval_terrain_hazard({"tier": 1, "dpos": 0.02, "dyaw_deg": 10.0, "cur_err": 0.06, "best_err": 0.03}, win, t, 0.05, 0.0, 0.0)
        self.assertTrue(ok_yaw)
        self.assertIn("slip", yaw_reason)

    def test_snag_escape_marks_3_pts_backs_rotates_and_forces_nav2(self):
        drv = _DummyHazardActions()
        ctx = {"is_snag": True, "consec": 1, "max_back": 0.25}
        force_nav2, ec_handled, _, _ = drv._exec_non_grazing_action(ctx)
        self.assertTrue(force_nav2)
        self.assertFalse(ec_handled)
        self.assertEqual(len(drv.stamped), 3)
        self.assertEqual(drv.stamped, terrain_hazard_points(1.0, 2.0, 0.0))
        self.assertAlmostEqual(drv.backed, 0.16, places=3)
        self.assertTrue(drv.cleared)
        self.assertTrue(any(c.startswith("#ROTATE_REL ") and float(c.split()[1]) > 0 for c in drv.sent_cmds))


if __name__ == "__main__":
    unittest.main()
