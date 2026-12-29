# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for non-finite velocity safety, wrap_angle NaN guard, and calibration interlocks."""

import math
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from driver.auto_calibrator import AutoCalibrator
from driver.geom_utils import wrap_angle
from driver.mapping_lifecycle_helpers import auto_cal_start_conflict
from driver.robot_backend import FangEsp32Backend, StandardRos2Backend


class HardwareSafetyGuardsTests(unittest.TestCase):
    def test_wrap_angle_handles_non_finite(self):
        self.assertEqual(wrap_angle(float("nan")), 0.0)
        self.assertEqual(wrap_angle(float("inf")), 0.0)
        self.assertLess(abs(abs(wrap_angle(3.0 * math.pi)) - math.pi), 1e-6)

    def test_backends_zero_non_finite_velocity(self):
        drv = SimpleNamespace(engaged=True, auto_mode=True, sock=object(), _send_line=MagicMock(return_value=True), max_linear_vel=0.22, max_angular_vel=0.75)
        self.assertTrue(FangEsp32Backend(drv).send_velocity(float("nan"), 0.5))
        drv._send_line.assert_called_with("#VEL 0.000 0.000")
        ros_drv = SimpleNamespace(engaged=True, auto_mode=True, _send_line=MagicMock(return_value=True), max_linear_vel=0.22, max_angular_vel=0.75, pub_cmd_vel=MagicMock())
        ros = StandardRos2Backend(ros_drv)
        ros._publish_twist = MagicMock(return_value=True)
        ros.is_connected = lambda: True
        self.assertTrue(ros.send_velocity(0.1, float("inf")))
        ros._publish_twist.assert_called_with(0.0, 0.0)

    def test_auto_cal_conflict_and_touch_rejection(self):
        self.assertIn("frontier", auto_cal_start_conflict(SimpleNamespace(_frontier_explorer=SimpleNamespace(active=True), busy_maneuver=None)).lower())
        self.assertIn("busy", auto_cal_start_conflict(SimpleNamespace(_frontier_explorer=None, busy_maneuver="dock_backup")).lower())
        self.assertEqual(auto_cal_start_conflict(SimpleNamespace(_frontier_explorer=None, busy_maneuver=None)), "")
        cal = AutoCalibrator()
        drv = SimpleNamespace(_wait_fresh_scan=MagicMock(side_effect=AssertionError("must not measure touch")))
        cal._measure_rear_wall_if_touched(drv, {"status": "touch"}, {})
        self.assertFalse(cal.start(SimpleNamespace(busy_maneuver="dock_backup")))

    def test_rooted_bridge_reports_latched_wheel_drop_hold(self):
        from firmware.rooted_vacuum_bridge.hardware_adapter import LoopbackSimAdapter
        from firmware.rooted_vacuum_bridge.protocol import BridgeProtocolSession
        ad = LoopbackSimAdapter(ext_pwr=0, fuel_pct=85.0)
        sess = BridgeProtocolSession(ad)
        ad.sensors["wheel_drops"] = True
        sess.tick_motion(0.05)
        ad.sensors["wheel_drops"] = False
        self.assertEqual(sess.build_telem_frame().split()[8], "1")
        self.assertIn("SNSR_LEFT_WHEEL_EXTENDED,1", sess.handle_line("GetDigitalSensors")[0])
        sess.handle_line("#CLEAR_ERR")
        self.assertEqual(sess.build_telem_frame().split()[8], "0")
        self.assertIn("SNSR_LEFT_WHEEL_EXTENDED,0", sess.handle_line("GetDigitalSensors")[0])

    def test_rooted_bridge_mode_on_polls_sensors_and_bumper_dock_emits_docked(self):
        from firmware.rooted_vacuum_bridge.hardware_adapter import LoopbackSimAdapter
        from firmware.rooted_vacuum_bridge.protocol import BridgeProtocolSession
        ad = LoopbackSimAdapter(ext_pwr=0, fuel_pct=85.0)
        sess = BridgeProtocolSession(ad)
        ad.sensors["cliff"] = True
        self.assertEqual(sess.handle_line("#AUTO ON"), ["#E CLIFF front 0", "#ACK AUTO_ON"])
        ad.sensors["cliff"] = False; sess.handle_line("#CLEAR_ERR")
        ad.sensors["wheel_drops"] = True
        self.assertEqual(sess.handle_line("#PASSIVE ON"), ["#E WHEEL_DROP", "#ACK PASSIVE_ON"])
        ad.sensors["wheel_drops"] = False; sess.handle_line("#CLEAR_ERR")
        sess.handle_line("#DOCK_BACK 300 25 20")
        ad.sensors["bmask"] = 1
        ad.ext_pwr = 1
        ev = sess.tick_motion(0.05)
        self.assertIn("#E BUMPER 1", ev)
        self.assertIn("#E DOCKED", ev)
