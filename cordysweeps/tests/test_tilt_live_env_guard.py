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

    def test_optional_nonfinite_telemetry_preserves_tilt_and_wheel_drop_latch(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from driver.frame_parser import FrameParserMixin

        class _Parser(FrameParserMixin):
            def __init__(self):
                self.kinematics = {}
                self.last_error = ""
                self.bumpers = {}
                self.tilt_pitch_deg = 0.0
                self.tilt_roll_deg = 0.0
                self.vext_v = 12.0
                self.wall_sensor_mm = 42.0
                self.lds_wall_gap_mm = 40.0
                self.lds_hz = 5.0
                self.motion_tracker = SimpleNamespace(record_telemetry=lambda *_a, **_kw: None)
                self.snag_ev = self.move_done_ev = object()
                self._send_line = lambda _s: None
                self.amcl_pose = [0.0, 0.0, 0.0]
                self.synced = False

            def _update_amcl_from_tf(self):
                self.synced = True

        node = _Parser()
        with patch("driver.localization_helpers.check_direct_tilt_hazard") as mock_tilt:
            node._dispatch_telem_frame("#T 1 1.0 2.0 0.5 0.1 0.0 0 1 0 80 1 0 nan 2000 1200 nan nan 8.5 0.0")
            mock_tilt.assert_called_once()
        self.assertEqual(node.vext_v, 0.0)
        self.assertEqual(node.wall_sensor_mm, -1.0)
        self.assertEqual(node.lds_wall_gap_mm, -1.0)
        self.assertEqual(node.tilt_pitch_deg, 8.5)
        self.assertTrue(node.wheel_drops)
        self.assertTrue(node.last_error)
        self.assertTrue(node.synced)

    def test_bad_optional_rpm_tokens_preserve_tilt_and_wheel_drop(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from driver.frame_parser import FrameParserMixin

        class _Parser(FrameParserMixin):
            def __init__(self):
                self.kinematics = {}
                self.last_error = ""
                self.bumpers = {}
                self.tilt_pitch_deg = self.tilt_roll_deg = 0.0
                self.vac_rpm = 111
                self.brush_rpm = 222
                self.lds_hz = 5.0
                self.lds_wall_gap_mm = 15.0
                self.motion_tracker = SimpleNamespace(record_telemetry=lambda *_a, **_kw: None)
                self.snag_ev = self.move_done_ev = object()
                self._send_line = lambda _s: None
                self.amcl_pose = [0.0, 0.0, 0.0]

            def _update_amcl_from_tf(self):
                pass

        node = _Parser()
        with patch("driver.localization_helpers.check_direct_tilt_hazard") as mock_tilt:
            node._dispatch_telem_frame("#T 1 1.0 2.0 0.5 0.1 0.0 0 1 0 80 1 0 12.0 nan bad 42.0 nan 8.5 0.0")
            mock_tilt.assert_called_once()
        self.assertEqual((node.vac_rpm, node.brush_rpm, node.lds_wall_gap_mm, node.tilt_pitch_deg), (0, 0, -1.0, 8.5))

    def test_malformed_scan_header_tilt_and_odom_do_not_use_cached_values(self):
        from driver.frame_parser import FrameParserMixin

        class _ScanParser(FrameParserMixin):
            def __init__(self):
                self.kinematics = {}
                self.odom_x, self.odom_y, self.odom_th = 1.0, 2.0, 0.5
                self.tilt_pitch_deg = self.tilt_roll_deg = 0.0
                self._engage_handshake_active = False
                self._last_tilt_ts = 0.0
                self.parsed = False

            def _parse_and_mask_scan(self, *_a):
                self.parsed = True
                return [float("inf")] * 360, 0

        sp = _ScanParser()
        sp._dispatch_scan_frame("#S 100 0.1 0.2 0.3 nan nan|")
        self.assertFalse(sp.parsed)
        self.assertGreater(sp._last_tilt_ts, 0.0)
        sp._last_tilt_ts = 0.0
        sp._dispatch_scan_frame("#S 100 nan 0.2 0.3 0.0 0.0|")
        self.assertFalse(sp.parsed)

    def test_negative_bumper_mask_rejected_and_frozen_scan_stops_ros2_backend(self):
        from types import SimpleNamespace
        from driver.frame_parser import FrameParserMixin
        from driver.robot_backend import StandardRos2Backend

        class _Parser(FrameParserMixin):
            pass

        with self.assertRaises(ValueError):
            _Parser()._parse_required_telem(["#T", "0", "0", "0", "0", "0", "-1", "0", "0", "80", "0", "0"])
        stopped = []
        drv = SimpleNamespace(
            engaged=True, nav_state="navigating",
            _scan_signature=lambda _r: [1, 2],
            _is_frozen_scan=lambda *_a: True,
        )
        be = StandardRos2Backend(drv)
        be.stop_wheels = lambda: stopped.append(True)
        self.assertTrue(be._external_scan_frozen(drv, [1.0], 1, (0.0, 0.0, 0.0), 1.0))
        self.assertEqual(stopped, [True])

    def test_truncated_scan_hdr_flag_bounds_and_ros2_frozen_scan_wake(self):
        import threading
        from types import SimpleNamespace
        from driver.frame_parser import FrameParserMixin
        from driver.robot_backend import StandardRos2Backend

        class _Parser(FrameParserMixin):
            pass

        p = _Parser()
        self.assertIsNone(p._scan_hdr_odom(["100", "0.1", "0.2"]))
        with self.assertRaises(ValueError):
            p._parse_required_telem(["#T", "0", "0", "0", "0", "0", "64", "0", "0", "80", "0", "0"])
        with self.assertRaises(ValueError):
            p._parse_required_telem(["#T", "0", "0", "0", "0", "0", "0", "2", "0", "80", "0", "0"])
        woke = []
        drv = SimpleNamespace(
            engaged=True, nav_state="navigating", stalled_ev=threading.Event(),
            _notify_motion=lambda: woke.append(True),
        )
        be = StandardRos2Backend(drv)
        be.stop_wheels = lambda: True
        be._stop_on_frozen_scan(drv)
        self.assertTrue(drv.stalled_ev.is_set())
        self.assertEqual(woke, [True])
        self.assertFalse(be._valid_quat(SimpleNamespace(x=0.0, y=0.0, z=0.0, w=0.0)))
        self.assertFalse(be._valid_quat(SimpleNamespace(x=0.0, y=0.0, z=float("inf"), w=float("inf"))))
        self.assertTrue(be._valid_quat(SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)))
