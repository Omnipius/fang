# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for frame_parser (#T/#S/#E) and esp_transport handshake/reconnect logic."""

import math
import queue
import threading
import types
import unittest

from driver_fixtures import FakeClock, make_stub_driver
from ros_stubs import install_ros_stubs

install_ros_stubs()


def _make_parser_driver():
    drv = make_stub_driver()
    drv.motion_tracker = types.SimpleNamespace(
        record_telemetry=lambda *a, **k: None,
        record_event=lambda *a, **k: None,
    )
    drv._update_amcl_from_tf = lambda: None
    drv.pub_scan = types.SimpleNamespace(publish=lambda _m: None)
    drv.get_clock = lambda: types.SimpleNamespace(now=lambda: types.SimpleNamespace(to_msg=lambda: None))
    drv.scan_ev = threading.Event()
    drv.edge_done_ev = threading.Event()
    drv.last_event = ""
    drv.last_error = ""
    drv._lfront_onset_ts = drv._rfront_onset_ts = drv._front_clear_ts = 0.0
    drv._last_telem_ts = drv._last_scan_ts = drv._last_reverse_ts = 0.0
    drv._last_rear_collision_ts = drv._rear_clear_until_ts = 0.0
    drv.lds_hz = 5.0
    drv.ext_pwr = 0
    drv.vext_v = 0.0
    drv.raw_fuel_pct = drv.fuel_pct = 0.0
    drv.fuel_valid = False
    drv.vac_rpm = drv.brush_rpm = drv.valid_rays = 0
    drv.wall_sensor_mm = drv.lds_wall_gap_mm = -1.0
    drv.esp_wp_idx = 0
    drv.latest_scan_xy = []
    drv._last_scan_seq = 0
    drv._last_scan_odom = None
    drv._prev_scan_sig = drv._prev_scan_odom = None
    drv._frozen_scan_streak = 0
    drv._init_pose_sent = True
    return drv


class TransportAndParsingTests(unittest.TestCase):
    def test_bumper_event_infers_bare_mask_and_parses_differential(self):
        drv = _make_parser_driver()
        drv.bumpers = {"LFRONT": True, "RFRONT": True, "RSIDE": False, "LSIDE": False, "LLDS": False, "RLDS": False}
        drv._dispatch_frame("#E BUMPER")
        self.assertEqual(drv.last_bump_event_mask, 6)
        self.assertTrue(drv.bumper_ev.is_set())
        self.assertTrue(drv.move_done_ev.is_set())

        drv.bumper_ev.clear()
        drv._dispatch_frame("#E BUMPER 6 4 37.5")
        self.assertEqual(drv.last_bump_event_mask, 6)
        self.assertEqual(drv.last_bump_lead_bit, 4)
        self.assertAlmostEqual(drv.last_bump_diff_ms, 37.5, places=1)
        self.assertTrue(drv.bumper_ev.is_set())

    def test_rear_collision_sets_rear_clear_window_and_wheel_drop_suppression(self):
        drv = _make_parser_driver()
        with FakeClock() as clk:
            drv._last_reverse_ts = clk.now
            drv._dispatch_frame("#T 1 0.0 0.0 0.0 -0.05 0.0 0 1 0 80.0 0 0")
            self.assertEqual(drv.last_error, "")
            clk.advance(5.0)
            drv._dispatch_frame("#T 2 0.0 0.0 0.0 0.0 0.0 0 1 0 80.0 0 0")
            self.assertTrue(drv.wheel_drops)
            self.assertIn("Wheel extended", drv.last_error)

            drv._dispatch_frame("#E REAR_COLLISION")
            self.assertGreater(drv._rear_clear_until_ts, clk.now)

    def test_project_scan_xy_respects_lds_is_cw_deskew_sign(self):
        drv = _make_parser_driver()
        drv.tf_map_odom = [0.0, 0.0, 0.0]
        drv.vth = 1.0
        drv.lds_hz = 4.0
        drv.kinematics = {"laser_x_offset": 0.0, "laser_y_offset": 0.0, "lds_is_cw": False}
        ranges = [1.0] * 360
        ccw_pts = drv._project_scan_xy(ranges, 0.0, 0.0, 0.0)
        drv.kinematics["lds_is_cw"] = True
        cw_pts = drv._project_scan_xy(ranges, 0.0, 0.0, 0.0)
        # First ray (deg=0) has opposite sign deskew offset between CW and CCW
        self.assertGreater(math.hypot(ccw_pts[0][0] - cw_pts[0][0], ccw_pts[0][1] - cw_pts[0][1]), 0.05)

    def test_handshake_cmd_serializes_concurrent_callers(self):
        drv = _make_parser_driver()
        drv.tx_lock = threading.Lock()
        drv.handshake_q = queue.Queue()
        active, max_active = [0], [0]
        state_lock = threading.Lock()

        def _fake_send(cmd):
            with state_lock:
                active[0] += 1
                max_active[0] = max(max_active[0], active[0])
            drv.handshake_q.put("#PONG")
            return True

        drv._send_line = _fake_send
        orig_get = drv.handshake_q.get

        def _tracked_get(timeout=None):
            val = orig_get(timeout=timeout)
            with state_lock:
                active[0] -= 1
            return val

        drv.handshake_q.get = _tracked_get
        threads = [threading.Thread(target=drv._handshake_cmd, args=("#PING", 1.0, "#PONG")) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=2.0)
        self.assertEqual(max_active[0], 1)


if __name__ == "__main__":
    unittest.main()
