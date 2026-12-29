# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for direct extreme-tilt and wild-disagreement terrain hazard detection."""

import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from driver.localization_helpers import (
    check_direct_tilt_hazard,
    eval_sustained_tilt_hazard,
    eval_terrain_hazard,
)


def _mock_node(pitch_deg: float, roll_deg: float = 0.0, **extra):
    base = {
        "engaged": True, "auto_mode": True, "wheel_drops": False,
        "goal_cancel_ev": threading.Event(), "snag_ev": threading.Event(),
        "move_done_ev": threading.Event(), "esp_mode": 1, "busy_maneuver": None,
        "tilt_pitch_deg": pitch_deg, "tilt_roll_deg": roll_deg,
        "kinematics": {}, "_sustained_tilt_since": 0.0,
        "_last_terrain_hazard_ts": 0.0, "terrain_tilt_thresh_deg": 3.5,
        "_send_line": MagicMock(), "get_logger": lambda: MagicMock(),
    }
    base.update(extra)
    return SimpleNamespace(**base)


class TerrainHazardDetectionTests(unittest.TestCase):
    def test_direct_extreme_tilt_trips_without_lidar(self):
        node = _mock_node(8.0)
        self.assertFalse(check_direct_tilt_hazard(node, 10.0))
        self.assertTrue(check_direct_tilt_hazard(node, 10.30))
        self.assertTrue(node.snag_ev.is_set())
        self.assertTrue(node.move_done_ev.is_set())
        node._send_line.assert_called_once_with("#STOP_WHEELS")

    def test_moderate_tilt_trips_only_when_sustained(self):
        tripped, _r, t0 = eval_sustained_tilt_hazard(4.8, 0.0, 10.0, 1, None, 0.0)
        self.assertFalse(tripped)
        self.assertEqual(t0, 10.0)
        tripped, _r, t0 = eval_sustained_tilt_hazard(4.8, t0, 10.2, 1, None, 0.0)
        self.assertFalse(tripped)
        tripped, reason, t0 = eval_sustained_tilt_hazard(4.8, t0, 10.6, 1, None, 0.0)
        self.assertTrue(tripped)
        self.assertIn("sustained_extreme_tilt", reason)
        self.assertEqual(t0, 0.0)

    def test_normal_rug_tilt_and_docking_never_trip(self):
        self.assertFalse(eval_sustained_tilt_hazard(2.0, 1.0, 10.0, 1, None, 0.0)[0])
        self.assertFalse(eval_sustained_tilt_hazard(8.0, 1.0, 10.0, 1, "dock_backup", 0.0)[0])

    def test_tier2_wild_disagreement_requires_persistence_or_tilt(self):
        res = {"tier": 2, "accept": False, "cur_err": 0.233, "best_err": 0.017, "best_inlier": 0.72, "dpos": 0.33, "dyaw_deg": -72.0}
        tripped, _r, win = eval_terrain_hazard(res, [], 10.0, 0.10, 0.0, 0.5)
        self.assertFalse(tripped)
        self.assertEqual(len(win), 1)
        tripped, reason, _win = eval_terrain_hazard(res, win, 10.5, 0.10, 0.0, 0.5)
        self.assertTrue(tripped)
        self.assertIn("wild_tier2", reason)
        self.assertFalse(eval_terrain_hazard(res, [], 10.0, 0.10, 0.0, 3.0)[0])
        self.assertTrue(eval_terrain_hazard(res, [(10.0, 0.33, 72.0)], 10.1, 0.10, 0.0, 3.0)[0])

    def test_nan_tilt_resets_timer_and_auto_cal_excluded(self):
        self.assertEqual(eval_sustained_tilt_hazard(float("nan"), 10.0, 10.5, 1, None, 0.0), (False, "", 0.0))
        self.assertFalse(eval_sustained_tilt_hazard(8.0, 10.0, 10.5, 1, "auto_cal", 0.0)[0])
        self.assertFalse(eval_sustained_tilt_hazard(8.0, 10.0, 10.5, 1, None, 0.0, in_corner=True)[0])
        self.assertFalse(eval_sustained_tilt_hazard(8.0, 10.0, 10.5, 3, None, 0.0)[0])

    def test_unaccepted_wild_disagreement_trips_only_when_sustained_moving(self):
        res = {"tier": 1, "accept": False, "cur_err": 0.24, "cur_trim_err": 0.18, "best_err": 0.22}
        self.assertFalse(eval_terrain_hazard(res, [], 10.0, 0.0, 0.0, 0.2)[0])
        t1, _r, win = eval_terrain_hazard(res, [], 10.0, 0.10, 0.0, 0.2)
        t2, _r, win = eval_terrain_hazard(res, win, 10.4, 0.10, 0.0, 0.2)
        t3, reason, _win = eval_terrain_hazard(res, win, 10.9, 0.10, 0.0, 0.2)
        self.assertFalse(t1)
        self.assertFalse(t2)
        self.assertTrue(t3)
        self.assertIn("wild_unaccepted", reason)

    def test_eval_terrain_hazard_fails_closed_on_nonfinite_velocity_and_tilt(self):
        from driver.localization_helpers import _sustained_tilt_hit, eval_terrain_hazard
        tripped, reason, _ = eval_terrain_hazard({"tier": 1, "best_err": 0.05, "dpos": 0.2, "dyaw_deg": 0.0}, [], 10.0, float("nan"), 0.0, 4.0)
        self.assertFalse(tripped)
        self.assertEqual(reason, "")
        self.assertFalse(_sustained_tilt_hit(3, 0.5, 0.1, 0.0, float("nan"), 0.0, False))

    def test_clamped_damped_convergence_does_not_trip_hazard(self):
        win = []
        samples = (
            (10.0, 0.25, 2.0, 0.105),
            (10.45, 0.23, 0.0, 0.077),
            (10.94, 0.15, 0.0, 0.053),
        )
        for ts, dpos, dyaw, cur_err in samples:
            res = {"tier": 1, "dpos": dpos, "dyaw_deg": dyaw, "cur_err": cur_err, "best_err": 0.012}
            tripped, _reason, win = eval_terrain_hazard(res, win, ts, 0.08, 0.0, 0.5)
            self.assertFalse(tripped)
        self.assertEqual(len(win), 3)

    def test_flat_or_rising_sustained_slip_still_trips_hazard(self):
        win = []
        samples = ((10.0, 0.06, 0.5, 0.08), (10.35, 0.06, 0.5, 0.085), (10.70, 0.06, 0.5, 0.09))
        tripped, reason = False, ""
        for ts, dpos, dyaw, cur_err in samples:
            res = {"tier": 1, "dpos": dpos, "dyaw_deg": dyaw, "cur_err": cur_err, "best_err": 0.02}
            tripped, reason, win = eval_terrain_hazard(res, win, ts, 0.08, 0.0, 0.5)
        self.assertTrue(tripped)
        self.assertIn("sustained_slip", reason)

    def test_post_undock_grace_suppresses_terrain_hazard(self):
        from driver.localization_helpers import terrain_hazard_eligible
        self.assertFalse(terrain_hazard_eligible(1, None, False, 11.5, 0.0, 0.0, last_undock=10.0))
        self.assertTrue(terrain_hazard_eligible(1, None, False, 12.6, 0.0, 0.0, last_undock=10.0))
