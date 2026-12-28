# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for manual-mapping WiFi-roam hot-reconnect, frame continuity, and frontier replanning."""

import math
import os
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from ros_stubs import install_ros_stubs  # noqa: E402

install_ros_stubs()
from driver.frontier_explorer import FrontierExplorer  # noqa: E402
from driver.mapping_controller import MappingControllerMixin  # noqa: E402
from driver.odometry_tf import OdometryTfMixin  # noqa: E402
from driver.slam_2cm_feed import _scan_pose_in_map  # noqa: E402


class ZeroPriorReconnectTests(unittest.TestCase):
    def test_slam_offset_composed_in_2cm_feed_and_esp_tf(self):
        drv = SimpleNamespace(
            mode="mapping",
            tf_map_odom=[0.5, -0.2, 0.3],
            _slam_odom_offset=[4.0, 10.0, 1.2],
            _tf_lock=threading.Lock(),
        )
        rx, ry, rth = _scan_pose_in_map(drv, (0.2, -0.1, 0.05))
        # Compare against OdometryTfMixin's _effective_map_odom_tf composed with ESP odom
        class _TfStub(OdometryTfMixin):
            mode = "mapping"
            _slam_odom_offset = [4.0, 10.0, 1.2]

        etx, ety, etyaw = _TfStub()._effective_map_odom_tf(0.5, -0.2, 0.3)
        ce, se = math.cos(etyaw), math.sin(etyaw)
        exp_x = etx + ce * 0.2 - se * (-0.1)
        exp_y = ety + se * 0.2 + ce * (-0.1)
        exp_th = math.atan2(math.sin(etyaw + 0.05), math.cos(etyaw + 0.05))
        self.assertAlmostEqual(rx, exp_x, places=6)
        self.assertAlmostEqual(ry, exp_y, places=6)
        self.assertAlmostEqual(rth, exp_th, places=6)

    def test_manual_reconnect_rearms_lds_guards_watchdog_and_resets_scan_freshness(self):
        calls, flags = [], []

        class _MockRecNode(MappingControllerMixin):
            def __init__(self):
                self.ctrl_lock = threading.Lock()
                self.rx_stop_ev = threading.Event()
                self.goal_cancel_ev = threading.Event()
                self.goal_cancel_ev.set()
                self.wheel_drops = False
                self.last_error = "TCP bridge telemetry timeout (>15s)"
                self.engaged = False
                self.auto_mode = False
                self.sock = None
                self.valid_rays = 240
                self._last_scan_ts = 99.0
                self._last_telem_ts = 99.0
                self._engage_handshake_active = False

            def _accumulate_slam_odom_before_reset(self, zero_odom=True):
                calls.append(("accum", zero_odom, self._engage_handshake_active))

            def _open_bridge_socket(self, hot_reconnect=False):
                calls.append(("open", hot_reconnect))
                return SimpleNamespace(close=lambda: None)

            def _rx_loop(self, _s):
                flags.append(self._engage_handshake_active)

            def _handshake_cmd(self, cmd, wait_s=2.0, expect=None):
                calls.append(("cmd", cmd))
                if cmd == "#PING":
                    return "#PONG"
                if cmd == "#AUTO ON":
                    return "#ACK AUTO_ON"
                return "#OK"

            def _send_geom_config(self):
                calls.append(("geom",))

            def _push_initial_tf_line(self):
                calls.append(("tf",))

            def _close_sock_quiet(self):
                self.sock = None

            def get_logger(self):
                return SimpleNamespace(info=lambda _m: None, warning=lambda _m: None)

        rn = _MockRecNode()
        with patch("driver.mapping_controller.time.sleep", return_value=None):
            self.assertTrue(rn._reconnect_manual_mapping_once())
        self.assertTrue(rn.engaged)
        self.assertTrue(rn.auto_mode)
        self.assertFalse(rn._engage_handshake_active)
        self.assertEqual(flags, [True])  # _rx_loop started with handshake guard active
        self.assertEqual(rn.valid_rays, 0)
        self.assertEqual(rn._last_scan_ts, 0.0)
        self.assertEqual(rn._last_telem_ts, 0.0)
        cmd_names = [c[1] for c in calls if c[0] == "cmd"]
        self.assertIn("TestMode On", cmd_names)
        self.assertIn("SetLDSRotation On", cmd_names)
        self.assertIn("SetMotor LWheelEnable RWheelEnable", cmd_names)
        self.assertIn("#AUTO ON", cmd_names)
        self.assertIn(("geom",), calls)
        self.assertIn(("tf",), calls)

        # Watchdog error must prevent automatic re-engage
        rn.last_error = "ESP32 deadman watchdog triggered"
        self.assertFalse(rn._reconnect_manual_mapping_once())

    def test_frontier_explorer_recovers_mid_run_via_hot_reconnect(self):
        drv_rc = SimpleNamespace(
            engaged=False, sock=None, wheel_drops=False, last_error="",
            fuel_valid=True, fuel_pct=90.0, valid_rays=180, _last_telem_ts=1.0,
            _reconnect_manual_mapping_once=lambda: (setattr(drv_rc, "engaged", True), setattr(drv_rc, "sock", object()), True)[2],
        )
        exp_rc = FrontierExplorer(drv_rc)
        self.assertEqual(exp_rc._should_abort_safety(time.monotonic()), "")
        self.assertTrue(drv_rc.engaged)
        self.assertEqual(exp_rc._reconnect_count, 1)

    def test_partial_progress_replan_uses_spatial_radius_and_skips_disconnect(self):
        res, h, w = 0.02, 200, 200
        raw = np.full((h, w), 205, dtype=np.uint8)
        raw[30:170, 20:100] = 254
        raw[29, 20:100] = raw[170, 20:100] = raw[30:170, 19] = 0
        pose_seq = [[1.4, 2.0, 0.0], [1.4, 2.0, 0.0], [1.8, 2.0, 0.0]]
        drv_rp = SimpleNamespace(
            engaged=True, sock=object(), amcl_pose=[1.0, 2.0, 0.0],
            _extract_active_slam_raw=lambda: ((raw, w, h, res, 0.0, 0.0), ""),
        )
        exp_rp = FrontierExplorer(drv_rp)
        g1 = [{"x": 1.80, "y": 2.00, "dist_m": 0.8, "cells": 10, "score": 1.0, "near_wall": False}]
        g2 = [{"x": 1.88, "y": 2.06, "dist_m": 0.8, "cells": 10, "score": 1.0, "near_wall": False}]

        def _fake_drive(_wps):
            drv_rp.amcl_pose = list(pose_seq.pop(0)) if pose_seq else [1.8, 2.0, 0.0]
            return False

        with patch("driver.frontier_explorer.detect_frontiers", side_effect=[g1, g2]), \
             patch("driver.frontier_explorer.plan_frontier_path", return_value=[(1.4, 2.0), (1.8, 2.0)]), \
             patch.object(exp_rp, "_drive_waypoints", side_effect=_fake_drive):
            exp_rp._explore_step(0)
            self.assertEqual(exp_rp.failed_goals, [])  # attempt 1 with >=0.25m progress NOT blacklisted
            exp_rp._explore_step(0)
            self.assertEqual(len(exp_rp.failed_goals), 1)  # shifted centroid within 0.35m hits tries==2

        # Disconnect during leg must NOT blacklist the frontier
        drv_rp.engaged = False
        exp_rp._record_interrupted_goal(2.5, 2.5, 0.0)
        self.assertEqual(len(exp_rp.failed_goals), 1)


if __name__ == "__main__":
    unittest.main()
