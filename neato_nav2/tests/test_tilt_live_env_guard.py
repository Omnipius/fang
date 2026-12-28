# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for tilt gating of live-environment obstacle updates."""

from types import SimpleNamespace
import unittest

from driver.loc_guards import scan_unlevel_for_live_env


def _level_node(**extra):
    base = {"tilt_pitch_deg": 0.1, "tilt_roll_deg": -0.1, "kinematics": {}, "_last_tilt_ts": 0.0, "_scan_tilt_info_by_seq": {}}
    base.update(extra)
    return SimpleNamespace(**base)


class TiltLiveEnvGuardTests(unittest.TestCase):
    def test_level_scan_allowed(self):
        self.assertFalse(scan_unlevel_for_live_env(_level_node(), 10.0, scan_seq=1))

    def test_calibrated_tilt_blocks_live_env(self):
        self.assertTrue(scan_unlevel_for_live_env(_level_node(tilt_pitch_deg=0.8), 10.0, scan_seq=1))

    def test_zero_offset_keeps_level_scan_allowed(self):
        node = _level_node(tilt_pitch_deg=1.0, kinematics={"imu_pitch_zero_deg": 0.9})
        self.assertFalse(scan_unlevel_for_live_env(node, 10.0, scan_seq=1))

    def test_post_tilt_cooldown_blocks_until_expired(self):
        node = _level_node(_last_tilt_ts=9.5)
        self.assertTrue(scan_unlevel_for_live_env(node, 10.0, scan_seq=1))
        self.assertFalse(scan_unlevel_for_live_env(node, 10.8, scan_seq=1))

    def test_dropped_tilt_rays_block_live_env(self):
        node = _level_node(_scan_tilt_info_by_seq={7: (0.2, 5)})
        self.assertTrue(scan_unlevel_for_live_env(node, 10.0, scan_seq=7))
        self.assertFalse(scan_unlevel_for_live_env(node, 10.0, scan_seq=8))

    def test_nan_tilt_fails_closed(self):
        self.assertTrue(scan_unlevel_for_live_env(_level_node(tilt_pitch_deg=float("nan")), 10.0, scan_seq=1))
        self.assertTrue(scan_unlevel_for_live_env(_level_node(_scan_tilt_info_by_seq={9: (float("nan"), 0)}), 10.0, scan_seq=9))

    def test_filter_scan_by_tilt_fails_closed_on_nonfinite(self):
        from driver.geom_utils import filter_scan_by_tilt
        for bad in (float("nan"), float("inf")):
            filtered, dropped, _, cnt = filter_scan_by_tilt([1.0, 2.0], bad, 0.0)
            self.assertEqual(cnt, 2)
            self.assertEqual(dropped, [True, True])
            self.assertEqual(filtered, [float("inf"), float("inf")])
