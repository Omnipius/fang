# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit and TCP loopback tests for the standalone zero-Valetudo rooted-vacuum bridge."""

import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_APP_DIR = os.path.join(_REPO_ROOT, "cordysweeps", "app")
for _p in (_REPO_ROOT, _APP_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ros_stubs import install_ros_stubs  # noqa: E402

install_ros_stubs()

from driver.frame_parser import FrameParserMixin  # noqa: E402
from firmware.rooted_vacuum_bridge import (  # noqa: E402
    BridgeProtocolSession,
    CordySweepsBridgeServer,
    LoopbackSimAdapter,
    SysfsLinuxAdapter,
)
from firmware.rooted_vacuum_bridge.cordysweeps_linux_bridge import _drain_lines  # noqa: E402
from firmware.rooted_vacuum_bridge.protocol import FRAME_DELIM  # noqa: E402


class _MinimalParser(FrameParserMixin):
    def __init__(self):
        self.odom_x = self.odom_y = self.odom_th = self.vx = self.vth = 0.0
        self.bumpers = {}
        self.wheel_drops = False
        self.ext_pwr = 0
        self.raw_fuel_pct = self.fuel_pct = 0.0
        self.fuel_valid = False
        self.esp_mode = self.esp_wp_idx = self.vac_rpm = self.brush_rpm = 0
        self.vext_v = 0.0
        self.wall_sensor_mm = self.lds_wall_gap_mm = -1.0
        self.tilt_pitch_deg = self.tilt_roll_deg = 0.0
        self.last_error = ""
        self.lds_min_range_m = 0.16
        self.lds_max_range_m = 5.05
        self.kinematics = {}
        self._last_telem_ts = self._last_scan_ts = 0.0
        self.lds_hz = 0.0
        self.last_ranges = []
        self.valid_rays = 0
        self.latest_scan_xy = []
        self.amcl_pose = [0.0, 0.0, 0.0]
        self.tf_map_odom = [0.0, 0.0, 0.0]
        self._tf_lock = threading.Lock()
        self._chamfer_lock = threading.Lock()
        self._chamfer_ev = threading.Event()
        self.scan_ev = threading.Event()
        self.motion_tracker = SimpleNamespace(record_telemetry=lambda *_a, **_kw: None)
        self.pub_scan = SimpleNamespace(publish=lambda _m: None)
        self.pub_scan_tilt_clear = None

    def _update_amcl_from_tf(self):
        self.amcl_pose = [self.odom_x, self.odom_y, self.odom_th]

    def _laser_offset(self):
        return (0.0, 0.0)

    def _publish_scan(self, *_a, **_kw):
        pass

    def _publish_tilt_clear_scan(self, *_a, **_kw):
        pass

    def get_clock(self):
        return SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: None))


class _RecvBuffer:
    def __init__(self, sock):
        self.sock = sock
        self.buf = ""

    def cmd(self, line: str) -> str:
        self.sock.sendall((line + "\n").encode("utf-8"))
        return self.next_matching(lambda f: not f.startswith("#T ") and not f.startswith("#S "))

    def _recv_more(self) -> bool:
        try:
            chunk = self.sock.recv(8192)
        except socket.timeout:
            return True
        if not chunk:
            return False
        self.buf += chunk.decode("utf-8", errors="ignore")
        return True

    def _pop_match(self, pred):
        lines, self.buf = _drain_lines(self.buf)
        return next((item for item in lines if pred(item)), None)

    def next_matching(self, pred, timeout_s: float = 3.0) -> str:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            hit = self._pop_match(pred)
            if hit is not None:
                return hit
            if not self._recv_more():
                break
        raise AssertionError("Timed out waiting for matching frame")


class RootedVacuumBridgeTests(unittest.TestCase):
    def test_protocol_handshake_and_safety_interlocks(self):
        ad = LoopbackSimAdapter(ext_pwr=1, fuel_pct=88.5)
        sess = BridgeProtocolSession(ad)
        self.assertEqual(sess.handle_line("#PING"), ["#PONG"])
        self.assertIn("proto=3", sess.handle_line("#CAPS")[0])
        self.assertIn("FuelPercent,88.5", sess.handle_line("GetCharger")[0])
        self.assertEqual(sess.handle_line("#GEOM2 0.20 0.10 0.70"), ["#ACK GEOM2"])
        self.assertEqual(sess.handle_line("#PROFILE CLEAN"), ["#ACK PROFILE CLEAN"])
        self.assertIn("#E BAD_PROFILE", sess.handle_line("#PROFILE NOPE")[0])
        self.assertEqual(sess.handle_line("#AUTO ON"), ["#ACK AUTO_ON"])
        self.assertEqual(sess.handle_line("#VAC 70"), ["#ACK VAC"])
        self.assertEqual(sess.handle_line("#BRUSH 1200"), ["#ACK BRUSH"])
        self.assertEqual(sess.handle_line("#SIDE_BRUSH 100"), ["#ACK SIDE_BRUSH"])
        ad.sensors["cliff"] = True
        self.assertIn("#E CLIFF_HOLD", sess.tick_motion(0.05))
        self.assertEqual(sess.handle_line("#VAC 70"), ["#E MOTOR_INTERLOCK vac"])
        self.assertEqual(sess.handle_line("#VEL 0.1 0.0"), ["#E CLIFF_HOLD"])
        self.assertEqual(sess.handle_line("#CLEAR_ERR"), ["#ACK CLEAR_ERR"])
        ad.sensors["cliff"] = False
        ad.sensors["wheel_drops"] = True
        self.assertEqual(sess.handle_line("#MOVE 0.5 0.1"), ["#E WHEEL_DROP"])
        sess.handle_line("#CLEAR_ERR")
        ad.sensors["wheel_drops"] = False
        self.assertEqual(sess.handle_line("#AUTO OFF"), ["#ACK AUTO_OFF"])
        self.assertEqual(ad.vacuum_pct, 0)

    def test_protocol_motion_primitives_and_dock(self):
        ad = LoopbackSimAdapter(ext_pwr=0, fuel_pct=75.0)
        sess = BridgeProtocolSession(ad)
        sess.handle_line("#MOVE 0.05 0.20")
        ev = []
        for _ in range(15):
            ev.extend(sess.tick_motion(0.05))
        self.assertIn("#E MOVE_DONE", ev)
        sess.handle_line("#ROTATE_REL 0.2 0.7")
        ev_r = []
        for _ in range(15):
            ev_r.extend(sess.tick_motion(0.05))
        self.assertIn("#E ROTATE_DONE", ev_r)
        sess.handle_line("#PATH 0.1,0.0;0.12,0.0")
        ev_p = []
        for _ in range(25):
            ev_p.extend(sess.tick_motion(0.05))
        self.assertIn("#E REACHED", ev_p)
        sess.handle_line("#DOCK_BACK 0.05")
        ad.ext_pwr = 1
        self.assertIn("#E DOCK_OK", sess.tick_motion(0.05))
        self.assertEqual(sess.handle_line("#STOP_WHEELS"), ["#ACK STOP_WHEELS"])
        self.assertEqual(sess.handle_line("#STOP"), ["#ACK STOP"])
        self.assertEqual(sess.handle_line("#DOCK_STEER 0.1 0.04"), [])
        self.assertEqual(sess.handle_line("#BAD"), ["#E UNKNOWN_CMD #BAD"])

    def test_sysfs_adapter_power_pwm_gpio_and_hw_cmd(self):
        with tempfile.TemporaryDirectory() as td:
            ps_bat = os.path.join(td, "power_supply", "BAT0")
            ps_ac = os.path.join(td, "power_supply", "AC")
            os.makedirs(ps_bat)
            os.makedirs(ps_ac)
            for path, val in (
                (os.path.join(ps_bat, "type"), "Battery"),
                (os.path.join(ps_bat, "capacity"), "82"),
                (os.path.join(ps_bat, "status"), "Charging"),
                (os.path.join(ps_bat, "voltage_now"), "16400000"),
                (os.path.join(ps_ac, "type"), "Mains"),
                (os.path.join(ps_ac, "online"), "1"),
            ):
                with open(path, "w", encoding="utf-8") as fp:
                    fp.write(val)
            pwm_vac = os.path.join(td, "vac_pwm")
            gpio_lf = os.path.join(td, "lfront")
            gpio_cl = os.path.join(td, "cliff")
            with open(gpio_lf, "w", encoding="utf-8") as fp:
                fp.write("1")
            with open(gpio_cl, "w", encoding="utf-8") as fp:
                fp.write("0")
            ad = SysfsLinuxAdapter(
                sysfs_root=td,
                pwm_paths={"vacuum": pwm_vac},
                gpio_paths={"lfront": gpio_lf, "cliff": (gpio_cl, 1)},
            )
            batt = ad.read_battery()
            self.assertEqual(batt["fuel_pct"], 82.0)
            self.assertEqual(batt["ext_pwr"], 1)
            self.assertAlmostEqual(batt["vext_v"], 16.4)
            sensors = ad.read_sensors()
            self.assertEqual(sensors["bmask"], 2)
            self.assertFalse(sensors["cliff"])
            ad.set_vacuum(55)
            with open(pwm_vac, "r", encoding="utf-8") as fp:
                self.assertEqual(fp.read().strip(), "55")
            ad._handle_hw_line('{"type":"odom","x":1.2,"y":0.3,"th":0.4,"vx":0.1,"vth":0.0}')
            ad._handle_hw_line('{"type":"scan","points":[[0,1000],[90,1500]]}')
            ad._handle_hw_line("not-json")
            self.assertAlmostEqual(ad.read_odometry()[0], 1.2)
            self.assertEqual(ad.read_scan()[0], (0, 1000))
            ad.close()

    def test_tcp_loopback_end_to_end_frame_parsing(self):
        ad = LoopbackSimAdapter(room_half_m=1.8, ext_pwr=1, fuel_pct=93.0)
        srv = CordySweepsBridgeServer(ad, host="127.0.0.1", port=0, telem_hz=25.0, scan_hz=10.0)
        port = srv.start()
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
                sock.settimeout(0.5)
                rb = _RecvBuffer(sock)
                self.assertEqual(rb.cmd("#PING"), "#PONG")
                self.assertIn("proto=3", rb.cmd("#CAPS"))
                self.assertIn("FuelPercent,93.0", rb.cmd("GetCharger"))
                self.assertEqual(rb.cmd("SetLDSRotation On"), "#ACK LDS_ON")
                self.assertEqual(rb.cmd("#GEOM2 0.22 0.12 0.75"), "#ACK GEOM2")
                self.assertEqual(rb.cmd("#AUTO ON"), "#ACK AUTO_ON")
                telem = rb.next_matching(lambda f: f.startswith("#T "))
                scan = rb.next_matching(lambda f: f.startswith("#S "))
                parser = _MinimalParser()
                from unittest.mock import patch as _patch
                mk_scan = lambda: SimpleNamespace(header=SimpleNamespace(stamp=None, frame_id=""))
                with _patch("driver.frame_parser.LaserScan", mk_scan):
                    parser._dispatch_frame(telem)
                    parser._dispatch_frame(scan)
                self.assertTrue(parser.fuel_valid)
                self.assertAlmostEqual(parser.raw_fuel_pct, 93.0)
                self.assertEqual(parser.ext_pwr, 1)
                self.assertGreater(parser.valid_rays, 300)
                self.assertEqual(rb.cmd("#VAC 60"), "#ACK VAC")
                self.assertEqual(rb.cmd("#STOP"), "#ACK STOP")
                self.assertEqual(rb.cmd("#AUTO OFF"), "#ACK AUTO_OFF")
                self.assertIn(FRAME_DELIM, FRAME_DELIM)
        finally:
            srv.stop()
