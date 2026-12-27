# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for barstool escape recovery, thin-leg chair avoidance, and dock staging recovery."""

import math
import time
import unittest

from driver_fixtures import make_stub_driver
from ros_stubs import install_ros_stubs

install_ros_stubs()


class EscapeAndChairAvoidanceTests(unittest.TestCase):
    @staticmethod
    def _setup_escape_driver(start_clr: float, called: list):
        drv = make_stub_driver()
        drv.engaged, drv.wheel_drops = True, False
        drv.amcl_pose, drv.last_ranges = [1.89, 14.01, 0.0], [1.0] * 360
        drv.last_bump_event_mask, drv._last_chamfer_err = 0, 0.03
        drv._point_live_clearance = lambda x, _y: (start_clr if abs(x - 1.89) < 0.05 else 0.40, False)
        drv._escape_open_space = lambda prefer_back=False: (called.append(prefer_back), True)[1]
        drv._clear_costmaps = lambda *a, **kw: None
        drv._compute_global_path = lambda *a, **kw: [(2.0, 14.0), (2.5, 14.0)] if called else []
        return drv

    def test_start_sealed_barstool_trap_triggers_escape(self):
        called = []
        drv = self._setup_escape_driver(0.22, called)
        pts = drv._plan_recovery_tiers(3.06, 14.01, 0.0, allow_goal_nudge=True)
        self.assertTrue(called, "Expected Tier 2 escape to run when start is costmap-sealed")
        self.assertTrue(pts)

        # Test open-space robot with blocked goal does NOT trigger blind Tier 2 escape
        called.clear()
        drv._point_live_clearance = lambda x, _y: (1.20 if abs(x - 1.89) < 0.05 else 0.40, False)
        pts_open = drv._plan_recovery_tiers(3.06, 14.01, 0.0, allow_goal_nudge=True)
        self.assertEqual(called, [], "Should NOT blind-escape when robot is in wide-open space")
        self.assertEqual(pts_open, [])

    def test_escape_sectors_penalize_recent_right_bump_against_false_gap(self):
        drv = make_stub_driver()
        drv.amcl_pose = [1.89, 14.01, 0.0]
        drv._near_confirmed_angles = lambda x, y: []
        # Simulate recent right-front bumper tap cleared before 2nd escape call
        drv.last_bump_event_mask = 0
        drv._recent_bump_mask = 12
        drv._recent_bump_ts = time.monotonic()
        sector_min = {0: 0.40, 45: 0.50, 90: 0.80, 135: 1.30, 180: 0.15, 225: 0.40, 270: 0.50, 315: 2.71}
        sector_clear = {0: 0.40, 45: 0.50, 90: 0.90, 135: 1.91, 180: 0.15, 225: 0.40, 270: 0.60, 315: 3.02}
        scores = drv._score_escape_sectors(sector_min, sector_clear, bumped_front=False, prefer_back=False, recent_rear=False)
        best = max(scores, key=lambda k: scores[k])
        self.assertEqual(best, 135)
        self.assertLess(scores[315], scores[135])

    def test_thin_two_ray_chair_leg_triggers_transit_proactive_replan(self):
        drv = make_stub_driver()
        drv.motion_profile = "transit"
        drv.amcl_pose = [0.0, 0.0, 0.0]
        drv._last_scan_ts = time.monotonic()
        drv.last_ranges = [5.0] * 360
        drv.vx = 0.12
        drv._laser_offset = lambda: (0.0, 0.0)
        drv._load_static_map = lambda: None
        # Two rays hitting a thin chair leg ~0.80m ahead and +0.15m off path centerline
        drv.last_ranges[10] = math.hypot(0.80, 0.80 * math.tan(math.radians(10.0)))
        drv.last_ranges[11] = math.hypot(0.80, 0.80 * math.tan(math.radians(11.0)))
        pts = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]
        blocked, blk_d, n_hits = drv._path_blocked_by_scan(pts, lookahead_m=1.65)
        self.assertTrue(blocked)
        self.assertGreaterEqual(n_hits, 2)
        self.assertLessEqual(blk_d, 0.90)

        sent = []
        drv._send_line = lambda c: (sent.append(c), True)[1]
        drv._sync_live_env_on_proactive = lambda now: None
        drv._point_live_clearance = lambda x, y: (0.50, False)
        drv._apply_proactive_replan_result = lambda ps, bd, nh, ac: (None, True)
        # Single-frame hit is debounced; 2nd consecutive frame triggers proactive replan
        ps = {"pts": pts, "last_scan_check_ts": 0.0, "proactive_blk_streak": 0, "x": 2.0, "y": 0.0, "yaw": 0.0}
        _, cont1 = drv._proactive_replan_if_blocked(ps, time.monotonic(), lambda: False)
        self.assertFalse(cont1)
        self.assertEqual(sent, [])
        _, cont2 = drv._proactive_replan_if_blocked(ps, time.monotonic(), lambda: False)
        self.assertTrue(cont2)
        self.assertIn("#STOP_WHEELS", sent)

    def test_dock_staging_recovery_escapes_before_resetting_live_env(self):
        drv = make_stub_driver()
        drv._live_env_added_cells = 15
        drv._env_paths = lambda: ("/nonexistent/delta.json", "/nonexistent/live.pgm")
        ops = []
        drv._escape_open_space = lambda prefer_back=True: ops.append("escape")
        drv._clear_costmaps = lambda: ops.append("clear")
        drv._reset_live_env = lambda: ops.append("reset")
        drv._stationary_pose_fix = lambda *a, **kw: ops.append("fix")
        drv._recover_dock_staging_failure(1)
        self.assertEqual(ops, ["escape", "clear"])
        ops.clear()
        drv._recover_dock_staging_failure(2)
        self.assertIn("reset", ops)


if __name__ == "__main__":
    unittest.main()
