# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for driver.esp_transport, driver.driver_services, and driver.motion_primitives."""

import queue
import socket
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ros_stubs import install_ros_stubs

install_ros_stubs()
from driver.driver_services import DriverServicesMixin  # noqa: E402
from driver.esp_transport import EspTransportMixin  # noqa: E402
from driver.motion_primitives import MotionPrimitivesMixin  # noqa: E402


class _FakeSock:
    def __init__(self, chunks=None):
        self.sent = []
        self.chunks = list(chunks or [])
        self.closed = False

    def sendall(self, data: bytes):
        self.sent.append(data)

    def recv(self, _n: int) -> bytes:
        return self.chunks.pop(0) if self.chunks else b""

    def settimeout(self, _t):
        pass

    def setsockopt(self, *args):
        pass

    def close(self):
        self.closed = True


class _FakeDriver(EspTransportMixin, DriverServicesMixin, MotionPrimitivesMixin):
    def __init__(self):
        self.logger = MagicMock()
        self.tx_lock = threading.Lock()
        self.ctrl_lock = threading.Lock()
        self._tf_lock = threading.Lock()
        self._bumper_lock = threading.Lock()
        self._handshake_lock = threading.Lock()
        self._motion_cond = threading.Condition()
        self.sup_token = "tok"
        self.bridge_switch_entity = "switch.bridge"
        self.robot_host, self.robot_port = "127.0.0.1", 9999
        self.sock = _FakeSock()
        self.engaged = True
        self.auto_mode = True
        self.passive_mapping = False
        self.busy_maneuver = None
        self.mode = "nav"
        self.motion_profile = "transit"
        self.vacuum_on = self.brush_on = False
        self.wheel_drops = False
        self.uart_fault_active = False
        self.uart_recoveries = 0
        self.last_error = ""
        self.nav_state = "idle"
        self.odom_x = self.odom_y = self.odom_th = self.vx = self.vth = 0.0
        self.tf_map_odom = [0.0, 0.0, 0.0]
        self.amcl_pose = [0.0, 0.0, 0.0]
        self.last_known_amcl = None
        self.dock_staging_x, self.dock_staging_y, self.dock_staging_yaw = 0.5, 0.0, 0.0
        self.ext_pwr, self.vext_v, self.fuel_pct, self.raw_fuel_pct, self.fuel_valid = 0, 0.0, 80.0, 82.0, True
        self.wall_sensor_mm = 55.0
        self.valid_rays = 100
        self.last_ranges = [1.5] * 360
        self.kinematics = {"wall_sensor_zero_mm": 50.0, "turret_to_front_m": 0.245, "d_front_x": 0.1525, "d_half_w": 0.168}
        self._bumper_hits = []
        self._last_disconnect_ts = 0.0
        self._last_reverse_ts = 0.0
        self._last_telem_ts = 0.0
        self._last_wifi_roam_ts = 0.0
        self._last_scan_ts = 0.0
        self._last_scan_seq = 1
        self.handshake_q = queue.Queue()
        self.motion_tracker = MagicMock()
        self.frames = []
        for name in ("rx_stop_ev", "goal_cancel_ev", "edge_done_ev", "uart_fault_ev", "uart_recovered_ev", "uart_dead_ev", "stalled_ev", "snag_ev", "obstacle_ev", "bumper_ev", "move_done_ev", "scan_ev"):
            setattr(self, name, threading.Event())

    def get_logger(self):
        return self.logger

    def _dispatch_frame(self, frame: str):
        self.frames.append(frame)

    def _laser_offset(self):
        return (-0.09, 0.0)

    def _set_map_pose(self, x, y, th, **kw):
        self.amcl_pose = [x, y, th]

    def _auto_relocalize_if_drifted(self, force_global=False):
        return {"new_err": 0.02}

    def _clear_costmaps(self):
        pass

    def _wait_fresh_scan(self, timeout=2.0):
        return list(self.last_ranges)

    def _measure_dock_walls(self, ranges):
        return {"d_back": 0.6}

    def set_motion_profile(self, prof):
        self.motion_profile = prof

    def publish_initial_pose(self, x, y, yaw):
        self.amcl_pose = [x, y, yaw]

    def cancel_active_goal(self):
        self.goal_cancel_ev.set()


class EspTransportTests(unittest.TestCase):
    def test_send_handshake_frames_and_disconnect(self):
        d = _FakeDriver()
        with patch("driver.esp_transport.supervisor_request") as sup_mock:
            d.ha_switch(True)
            sup_mock.assert_called_once()
        with patch("driver.esp_transport.load_kinematics", return_value={"wall_sensor_zero_mm": 48.0}), \
             patch("driver.esp_transport.format_geom_command", return_value="#GEOM 1"):
            d.handshake_q.put("#ACK GEOM")
            d._send_geom_config()
            self.assertEqual(d.motion_tracker.wall_sensor_zero_mm, 48.0)

        self.assertTrue(d._send_line("#MOVE -100 60"))
        self.assertGreater(d._last_reverse_ts, 0.0)
        self.assertEqual(d._parse_kv("A,1\nB,2\nbad\n"), {"A": "1", "B": "2"})
        d.handshake_q.put("#PONG")
        with patch.object(d, "_send_line", side_effect=lambda _l: (d.handshake_q.put("#PONG"), True)[1]):
            self.assertEqual(d._handshake_cmd("#PING", wait_s=0.5), "#PONG")
        self.assertEqual(d._drain_rx_frames(b"f1\x1af2\x1arest"), b"rest")
        self.assertEqual(d.frames, ["f1", "f2"])

        d._last_telem_ts = time.monotonic() - 10.0
        d._maybe_keepalive_roam_hint()
        self.assertIn(b"#ROAM_CHECK\n", d.sock.sent)
        d._keepalive_tick()
        self.assertIn(b"#KEEPALIVE\n", d.sock.sent)

        with patch.object(d, "_send_line", side_effect=lambda _l: (d.uart_recovered_ev.set(), True)[1]), \
             patch.object(d, "_wait_fresh_scan"):
            self.assertTrue(d._recover_uart_link(request_esp=True))
        d.uart_recovered_ev.clear()
        d.goal_cancel_ev.set()
        with patch.object(d, "_wait_uart_tier1", return_value=False):
            self.assertFalse(d._recover_uart_link(request_esp=False))
        d._handle_disconnect()
        self.assertFalse(d.engaged)
        self.assertIsNone(d.sock)

    def test_rx_step_and_tier2_restore(self):
        d = _FakeDriver()
        s = _FakeSock([b"abc\x1a"])
        d.sock = s
        with patch("driver.esp_transport.select.select", return_value=([s], [], [])):
            ok, buf, _ts = d._rx_step(s, b"", time.monotonic())
            self.assertTrue(ok)
            self.assertEqual(buf, b"")
            self.assertEqual(d.frames, ["abc"])
        d.sock = _FakeSock()
        d.rx_stop_ev.clear()
        d._finish_tier2_restore(True, True, "clean", [1.0, 2.0, 0.5])
        self.assertTrue(d.vacuum_on and d.brush_on)
        self.assertEqual(d.uart_recoveries, 1)


class DriverServicesTests(unittest.TestCase):
    def test_charger_fuel_filter_motors_and_services(self):
        d = _FakeDriver()
        d._apply_charger_kv({"FuelPercent": "70", "VExtV": "12.5"})
        self.assertEqual(d.ext_pwr, 1)
        d._apply_charger_kv({"FuelPercent": "68", "VExtV": "2.0"})
        self.assertEqual(d.ext_pwr, 0)
        # Drop glitch filtered until 3rd sample
        d._record_raw_fuel(10.0)
        self.assertGreater(d.raw_fuel_pct, 50.0)
        d._record_raw_fuel(10.0)
        d._record_raw_fuel(10.0)
        self.assertLess(d.raw_fuel_pct, 50.0)

        res = SimpleNamespace(success=False, message="")
        self.assertTrue(d.srv_vacuum_on(None, res).success)
        self.assertTrue(d.srv_brush_on(None, res).success)
        self.assertTrue(d.srv_vacuum_off(None, res).success)
        self.assertTrue(d.srv_brush_off(None, res).success)
        self.assertTrue(d.srv_stop(None, res).success)
        self.assertTrue(d.clear_robot_error()["robot_cleared"])
        self.assertTrue(d.srv_undock(None, res).success)
        self.assertIn("Already off dock", res.message)

        # Engage already active + disengage clean
        self.assertTrue(d.srv_engage(None, res).success)
        self.assertEqual(res.message, "Already engaged")
        with patch.object(d, "_handshake_cmd", return_value="#ACK AUTO_OFF"), \
             patch.object(d, "ha_switch"):
            self.assertTrue(d.srv_disengage(None, res).success)
        self.assertFalse(d.engaged)

    def test_engage_handshake_and_slam_odom_offset(self):
        d = _FakeDriver()
        d.engaged = False
        d.sock = None
        d.mode = "mapping"
        d.odom_x, d.odom_y, d.odom_th = 1.0, 0.5, 0.2
        d._slam_odom_started = True
        d._slam_odom_offset = [0.0, 0.0, 0.0]
        d._accumulate_slam_odom_before_reset(zero_odom=True)
        self.assertEqual(d.odom_x, 0.0)
        self.assertAlmostEqual(d._slam_odom_offset[0], 1.0, places=2)
        d.ext_pwr = 1
        d._seed_engage_pose(None, got_fresh_scan=False, relocalize=False)
        self.assertAlmostEqual(d.amcl_pose[0], 0.09, places=2)
        d.ext_pwr = 0
        d._seed_engage_pose([2.0, 2.0, 0.5], got_fresh_scan=True, relocalize=True)
        self.assertEqual(d.amcl_pose[0], 2.0)


class MotionPrimitivesTests(unittest.TestCase):
    def test_move_primitive_ir_falloff_and_corner_creep(self):
        d = _FakeDriver()
        orig_send = d._send_line

        def _auto_done(line: str) -> bool:
            ok = orig_send(line)
            if line.startswith("#MOVE"):
                d.move_done_ev.set()
            return ok

        with patch.object(d, "_send_line", side_effect=_auto_done):
            res = d.execute_move_primitive(0.10, 0.08, stop_on_obstacle=True)
        self.assertTrue(res["success"])
        self.assertEqual(res["status"], "done")

        # IR falloff skips backup when no wall in IR range
        d.wall_sensor_mm = 300.0
        with patch("driver.motion_primitives.time.sleep", return_value=None):
            res_nw = d.execute_move_primitive(-0.08, 0.06, stop_on_ir_falloff=True)
        self.assertEqual(res_nw["status"], "no_wall_skip_backup")

        # IR falloff detects wall drop
        d.wall_sensor_mm = 60.0
        d.move_done_ev.clear()
        with patch("driver.motion_primitives.time.sleep", return_value=None):
            d.wall_sensor_mm = 250.0
            self.assertEqual(d._ir_falloff_poll(175.0), "corner_falloff")
        d.move_done_ev.set()

        # Corner creep already close and drive path
        d.last_ranges = [0.250] * 360
        cc_close = d.execute_corner_creep(target_gap_m=0.012)
        self.assertEqual(cc_close["status"], "already_close")
        d.last_ranges = [0.320] * 360
        with patch.object(d, "_send_line", side_effect=_auto_done):
            cc_drive = d.execute_corner_creep(target_gap_m=0.012, max_creep_m=0.095)
        self.assertTrue(cc_drive["success"])
        self.assertGreater(cc_drive["crept_m"], 0.0)

        # Disengaged rejects primitives
        d.engaged = False
        self.assertFalse(d.execute_move_primitive(0.1)["success"])
        self.assertFalse(d.execute_corner_creep()["success"])


if __name__ == "__main__":
    unittest.main()
