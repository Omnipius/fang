# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit and TCP loopback tests for the standalone zero-Valetudo rooted-vacuum bridge."""

import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_APP_DIR = os.path.join(_REPO_ROOT, "cordysweeps", "app")
for _p in (_REPO_ROOT, _APP_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ros_stubs import install_ros_stubs  # noqa: E402

install_ros_stubs()

from driver.esp_transport import EspTransportMixin  # noqa: E402
from driver.frame_events import FrameEventsMixin  # noqa: E402
from driver.frame_parser import FrameParserMixin  # noqa: E402
from firmware.rooted_vacuum_bridge import (  # noqa: E402
    BridgeProtocolSession,
    CordySweepsBridgeServer,
    LoopbackSimAdapter,
    SysfsLinuxAdapter,
)
from firmware.rooted_vacuum_bridge.cordysweeps_linux_bridge import _drain_lines, _flush_tx_bytes  # noqa: E402
from web.mission_helpers_ops import _parse_charger_kv  # noqa: E402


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


def _write_files(pairs: list) -> None:
    for path, val in pairs:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fp:
            fp.write(val)


def _step_n(sess, count: int, dt: float = 0.05) -> list:
    out = []
    for _ in range(count):
        out.extend(sess.tick_motion(dt))
    return out


class RootedVacuumBridgeTests(unittest.TestCase):
    def test_wire_protocol_units_and_kv_commands(self):
        ad = LoopbackSimAdapter(ext_pwr=1, fuel_pct=88.5)
        sess = BridgeProtocolSession(ad)
        self.assertEqual(sess.handle_line("#PING"), ["#PONG"])
        self.assertEqual(sess.handle_line("#KEEPALIVE"), [])
        self.assertEqual(sess.handle_line("#ROAM_CHECK"), ["#ACK ROAM_CHECK"])
        self.assertIn("proto=3", sess.handle_line("#CAPS")[0])
        charger = sess.handle_line("GetCharger")[0]
        self.assertIn("\n", charger)
        kv_d = EspTransportMixin()._parse_kv(charger)
        kv_m = _parse_charger_kv(charger)
        self.assertAlmostEqual(float(kv_d["FuelPercent"]), 88.5)
        self.assertEqual(kv_d["ExtPwrPresent"], "1")
        self.assertEqual(kv_m["ExtPwrPresent"], "1")
        dig = sess.handle_line("GetDigitalSensors")[0]
        self.assertIn("SNSR_LEFT_WHEEL_EXTENDED,0", dig)
        self.assertEqual(sess.handle_line("#GEOM2 wb=0.255 max_v=0.18 edge_v=0.09 max_w=0.65 side_brush=0"), ["#ACK GEOM2"])
        self.assertAlmostEqual(sess.max_lin, 0.18)
        self.assertAlmostEqual(sess.max_ang, 0.65)
        self.assertEqual(sess.handle_line("#SIDE_BRUSH 100"), ["#E CAP_DISABLED side_brush"])
        self.assertEqual(sess.handle_line("#PASSIVE ON"), ["#ACK PASSIVE_ON"])
        self.assertTrue(sess.streaming_enabled())
        self.assertEqual(sess.handle_line("#PASSIVE OFF"), ["#ACK PASSIVE_OFF"])
        self.assertEqual(sess.handle_line("#UART_RECOVER"), ["#ACK UART_RECOVER"])

    def test_protocol_move_rotate_path_and_dock_events(self):
        ad = LoopbackSimAdapter(ext_pwr=0, fuel_pct=75.0)
        sess = BridgeProtocolSession(ad)
        sess.handle_line("#MOVE 100 100 1")
        ev = _step_n(sess, 25)
        self.assertIn("#E MOVE_DONE", ev)
        self.assertAlmostEqual(ad.ox, 0.10, delta=0.02)
        sess.handle_line("#ROTATE 0.40 0")
        self.assertAlmostEqual(sess._motion["speed"], sess.max_ang)
        self.assertIn("#E ROTATE_DONE", _step_n(sess, 20))
        sess.handle_line("#PATH 1 0.0000 0.20,0.00 0.26,0.00")
        self.assertEqual(len(sess._path_wps), 2)
        self.assertIn("#E REACHED", _step_n(sess, 35))
        sess.handle_line("#DOCK_BACK 100 25 30")
        self.assertAlmostEqual(sess._motion["speed"], 0.025)
        sess.handle_line("#DOCK_STEER 0.10 24 80")
        self.assertAlmostEqual(sess._motion["hold_yaw"], 0.10, delta=0.5)
        self.assertIn("#E DOCK_MISS", _step_n(sess, 100))
        sess.handle_line("#DOCK_BACK 200 25 30")
        ad.ext_pwr = 1
        self.assertIn("#E DOCKED", sess.tick_motion(0.05))
        self.assertEqual(sess.handle_line("#BAD"), ["#E UNKNOWN_CMD #BAD"])

    def test_protocol_hazards_and_driver_cliff_hold(self):
        ad = LoopbackSimAdapter(ext_pwr=0, fuel_pct=70.0)
        sess = BridgeProtocolSession(ad)
        sess.handle_line("#MOVE 500 100")
        ad.sensors["bmask"] = 2
        self.assertIn("#E BUMPER 2", sess.tick_motion(0.05))
        self.assertIsNone(sess._motion)
        ad.sensors["bmask"] = 0
        ad.sensors["cliff"] = True
        self.assertIn("#E CLIFF front 0", sess.tick_motion(0.05))
        self.assertEqual(sess.handle_line("#DOCK_STEER 0.1 24 80"), [])
        self.assertEqual((ad.vx, ad.vth), (0.0, 0.0))
        self.assertEqual(sess.handle_line("#VAC 70"), ["#E CLIFF_HOLD", "#E MOTOR_INTERLOCK vac"])
        self.assertEqual(sess.handle_line("#CLEAR_ERR"), ["#ACK CLEAR_ERR"])
        ad.sensors["cliff"] = False
        ad.sensors["wheel_drops"] = True
        self.assertEqual(sess.handle_line("#MOVE 200 100"), ["#E WHEEL_DROP"])
        # Driver handles #E CLIFF as safety stop while keeping #E CLIFF_HOLD warn-only
        stamped, woken = [], []
        drv = SimpleNamespace(
            vacuum_on=True, brush_on=True, side_brush_on=True, last_error="",
            _stamp_cliff_hazard=lambda ev: stamped.append(ev),
            _wake_motion_interlock=lambda: woken.append(True),
        )
        FrameEventsMixin._handle_cliff_meta_ev(drv, "CLIFF_HOLD")
        self.assertTrue(drv.vacuum_on)
        FrameEventsMixin._handle_cliff_meta_ev(drv, "CLIFF front 0")
        self.assertFalse(drv.vacuum_on or drv.brush_on or drv.side_brush_on)
        self.assertEqual(stamped, ["CLIFF front 0"])
        self.assertEqual(woken, [True])
        hw_drv = SimpleNamespace(vacuum_on=True, brush_on=True, side_brush_on=True, last_error="", _wake_motion_interlock=lambda: woken.append("hw"))
        FrameEventsMixin._handle_cliff_meta_ev(hw_drv, "HW_DISCONNECTED")
        self.assertFalse(hw_drv.vacuum_on)
        self.assertIn("Hardware shim", hw_drv.last_error)
        sess.handle_line("#CLEAR_ERR")
        ad.sensors["wheel_drops"] = False
        ad.ext_pwr = 1
        self.assertEqual(sess.handle_line("#VAC 60"), ["#E MOTOR_INTERLOCK vac"])
        ad.ext_pwr = 0
        self.assertEqual(sess.handle_line("#DOCK_STEER 0.1 24 80"), [])
        self.assertEqual((ad.vx, ad.vth), (0.0, 0.0))
        ad.sensors["cliff"] = True
        sess._cliff_hold = False
        self.assertEqual(sess.handle_line("#VEL 0.1 0.0"), ["#E CLIFF front 0"])
        sess.handle_line("#AUTO ON")
        sess.handle_line("TestMode Off")
        self.assertFalse(sess.streaming_enabled())
        ad.is_healthy = lambda: False
        self.assertEqual(sess.tick_motion(0.05), ["#E HW_DISCONNECTED"])
        self.assertEqual(sess.tick_motion(0.05), [])

    def test_sysfs_power_ordering_gpio_fail_closed_and_malformed_shim(self):
        with tempfile.TemporaryDirectory() as td:
            _write_files([
                (os.path.join(td, "power_supply", "BAT0", "type"), "Battery"),
                (os.path.join(td, "power_supply", "BAT0", "capacity"), "100"),
                (os.path.join(td, "power_supply", "BAT0", "status"), "Full"),
                (os.path.join(td, "power_supply", "BAT0", "voltage_now"), "4200000"),
                (os.path.join(td, "power_supply", "USB0", "type"), "Mains"),
                (os.path.join(td, "power_supply", "USB0", "online"), "1"),
                (os.path.join(td, "power_supply", "USB0", "voltage_now"), "16700000"),
                (os.path.join(td, "power_supply", "USB1", "type"), "USB"),
                (os.path.join(td, "power_supply", "USB1", "online"), "0"),
                (os.path.join(td, "power_supply", "USB1", "voltage_now"), "5000000"),
                (os.path.join(td, "lfront"), "1"),
                (os.path.join(td, "cliff"), "0"),
            ])
            ad = SysfsLinuxAdapter(
                sysfs_root=td,
                pwm_paths={"vacuum": os.path.join(td, "vac_pwm")},
                gpio_paths={"lfront": os.path.join(td, "lfront"), "cliff": os.path.join(td, "cliff"), "wheel_drop": os.path.join(td, "missing_wd")},
            )
            batt = ad.read_battery()
            self.assertEqual(batt["ext_pwr"], 1)
            self.assertEqual(batt["charging_active"], 0)
            self.assertAlmostEqual(batt["vext_v"], 16.7)
            ad._handle_hw_line('{"type":"sensors","cliff":true}')
            ad._handle_hw_line('{"type":"odom","x":"bad"}')
            ad._handle_hw_line('{"type":"scan","points":[123]}')
            sensors = ad.read_sensors()
            self.assertTrue(sensors["cliff"])
            self.assertTrue(sensors["wheel_drops"])
            self.assertEqual(sensors["bmask"], 2)
            ad.hw_cmd = "fake"
            ad._hw_dead = True
            self.assertFalse(ad.is_healthy())
            sess = BridgeProtocolSession(ad)
            self.assertEqual(sess.tick_motion(0.05), ["#E HW_DISCONNECTED"])
            ad.hw_cmd = None
            ad.close()

    def test_nonblocking_tx_buffer_direct_import_and_deadman_timeout(self):
        class _BlockingSock:
            def send(self, _data):
                raise BlockingIOError("EAGAIN")
        rem, ok = _flush_tx_bytes(_BlockingSock(), b"#PONG\x1A")
        self.assertTrue(ok)
        self.assertEqual(rem, b"#PONG\x1A")
        script = os.path.join(_REPO_ROOT, "firmware", "rooted_vacuum_bridge", "cordysweeps_linux_bridge.py")
        proc = subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        ad = LoopbackSimAdapter(room_half_m=1.8, ext_pwr=1, fuel_pct=93.0)
        srv = CordySweepsBridgeServer(ad, host="127.0.0.1", port=0, telem_hz=25.0, scan_hz=10.0, deadman_timeout_s=0.5)
        port = srv.start()
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
                sock.settimeout(0.5)
                rb = _RecvBuffer(sock)
                self.assertEqual(rb.cmd("#PING"), "#PONG")
                self.assertEqual(rb.cmd("SetLDSRotation On"), "#ACK LDS_ON")
                self.assertEqual(rb.cmd("#GEOM2 wb=0.25 max_v=0.22 edge_v=0.12 max_w=0.75"), "#ACK GEOM2")
                self.assertEqual(rb.cmd("#AUTO ON"), "#ACK AUTO_ON")
                telem = rb.next_matching(lambda f: f.startswith("#T "))
                scan = rb.next_matching(lambda f: f.startswith("#S "))
                parser = _MinimalParser()
                with patch("driver.frame_parser.LaserScan", lambda: SimpleNamespace(header=SimpleNamespace(stamp=None, frame_id=""))):
                    parser._dispatch_frame(telem)
                    parser._dispatch_frame(scan)
                self.assertTrue(parser.fuel_valid)
                self.assertAlmostEqual(parser.raw_fuel_pct, 93.0)
                self.assertGreater(parser.valid_rays, 300)
                time.sleep(0.75)
                self.assertFalse(srv.session.auto_mode)
        finally:
            srv.stop()

    def test_motor_interlock_emits_hazard_event_and_clears_on_zero(self):
        ad = LoopbackSimAdapter(ext_pwr=0, fuel_pct=80.0)
        sess = BridgeProtocolSession(ad)
        ad.sensors["cliff"] = True
        self.assertEqual(sess.handle_line("#VAC 60"), ["#E CLIFF front 0", "#E MOTOR_INTERLOCK vac"])
        sess.handle_line("#CLEAR_ERR")
        ad.sensors["cliff"] = False
        ad.sensors["wheel_drops"] = True
        self.assertEqual(sess.handle_line("#BRUSH 1000"), ["#E WHEEL_DROP", "#E MOTOR_INTERLOCK brush"])
        sess.handle_line("#CLEAR_ERR")
        ad.sensors["wheel_drops"] = False
        self.assertEqual(sess.handle_line("#VAC 50"), ["#ACK VAC"])
        self.assertTrue(sess.is_motion_or_motor_active())
        self.assertEqual(sess.handle_line("#VAC 0"), ["#ACK VAC"])
        self.assertFalse(sess.is_motion_or_motor_active())

    def test_cmd_vel_resets_mode_and_safe_int_rejects_nonfinite(self):
        from firmware.rooted_vacuum_bridge.motion_stepper import safe_int
        self.assertEqual(safe_int("inf", 7), 7)
        self.assertEqual(safe_int("nan", 3), 3)
        ad = LoopbackSimAdapter(ext_pwr=0, fuel_pct=80.0)
        sess = BridgeProtocolSession(ad)
        self.assertEqual(sess.handle_line("#VAC inf"), ["#ACK VAC"])
        self.assertEqual(sess.handle_line("#BRUSH nan"), ["#ACK BRUSH"])
        sess.handle_line("#PATH 0 0 1.0,0.0 2.0,0.0")
        self.assertEqual(sess.mode, 1)
        self.assertEqual(sess.handle_line("#VEL 0.05 0.0"), [])
        self.assertEqual((sess.mode, sess._path_wps), (2, []))

    def test_malformed_shim_values_and_broken_pipe_mark_unhealthy(self):
        class _BrokenStdin:
            def write(self, _data):
                raise BrokenPipeError("pipe closed")
            def flush(self):
                pass
        with tempfile.TemporaryDirectory() as td:
            ad = SysfsLinuxAdapter(sysfs_root=td)
            ad._handle_hw_line('{"type":"battery","ext_pwr":null,"vext_v":"bad"}')
            ad._handle_hw_line('{"type":"sensors","cliff":"oops","bmask":"bad"}')
            ad._handle_hw_line('{"type":"odom","x":"inf","y":null}')
            ad._handle_hw_line('{"type":"scan","points":[["bad",100],[10,500]]}')
            self.assertEqual(ad.read_battery()["ext_pwr"], 0)
            self.assertEqual(ad.read_battery()["vext_v"], 0.0)
            self.assertEqual(ad.read_odometry()[0], 0.0)
            self.assertEqual(ad.read_scan(), [(10, 500)])
            ad.hw_cmd = "fake"
            ad._proc = SimpleNamespace(stdin=_BrokenStdin(), poll=lambda: None)
            self.assertFalse(ad._send_hw_cmd({"cmd": "vac", "pct": 0}))
            self.assertFalse(ad.is_healthy())
            sess = BridgeProtocolSession(ad)
            self.assertEqual(sess.tick_motion(0.05), ["#E HW_DISCONNECTED"])
            self.assertEqual(sess.tick_motion(0.05), [])
            sess.on_disconnect()
            self.assertEqual(sess.tick_motion(0.05), ["#E HW_DISCONNECTED"])
            sess.on_client_connected()
            self.assertEqual(sess.tick_motion(0.05), ["#E HW_DISCONNECTED"])
            ad.hw_cmd = None
            ad._proc = None

    def test_serve_iteration_stops_all_on_error_and_watchdog_emits_event(self):
        ad = LoopbackSimAdapter(ext_pwr=0, fuel_pct=85.0)
        srv = CordySweepsBridgeServer(ad, host="127.0.0.1", port=0, deadman_timeout_s=0.15)
        stopped = []
        orig_stop = ad.stop_all
        ad.stop_all = lambda: (stopped.append(True), orig_stop())
        orig_poll = srv._poll_client_io
        srv._poll_client_io = lambda *_a: (_ for _ in ()).throw(RuntimeError("boom"))
        self.assertEqual(srv._serve_iteration("partial", {"tick": time.monotonic(), "telem": 0.0, "scan": 0.0}), "")
        self.assertTrue(stopped)
        srv._poll_client_io = orig_poll
        port = srv.start()
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
                sock.settimeout(1.0)
                rb = _RecvBuffer(sock)
                self.assertEqual(rb.cmd("#AUTO ON"), "#ACK AUTO_ON")
                self.assertEqual(rb.next_matching(lambda f: f == "#E WATCHDOG"), "#E WATCHDOG")
        finally:
            srv.stop()

    def test_malformed_shim_preserves_live_state_and_mains_overrides_full(self):
        with tempfile.TemporaryDirectory() as td:
            _write_files([
                (os.path.join(td, "power_supply", "BAT0", "type"), "Battery"),
                (os.path.join(td, "power_supply", "BAT0", "capacity"), "100"),
                (os.path.join(td, "power_supply", "BAT0", "status"), "Full"),
                (os.path.join(td, "power_supply", "AC", "type"), "Mains"),
                (os.path.join(td, "power_supply", "AC", "online"), "0"),
            ])
            ad = SysfsLinuxAdapter(sysfs_root=td)
            batt = ad.read_battery()
            self.assertEqual((batt["ext_pwr"], batt["charging_active"]), (0, 0))
            ad._handle_hw_line('{"type":"sensors","cliff":true,"wheel_drops":true,"bmask":4}')
            ad._handle_hw_line('{"type":"sensors","cliff":"true","wheel_drops":null,"bmask":"bad"}')
            s = ad.read_sensors()
            self.assertEqual((s["cliff"], s["wheel_drops"], s["bmask"]), (True, True, 4))
            ad._handle_hw_line('{"type":"battery","fuel_pct":12.0}')
            ad._handle_hw_line('{"type":"battery","fuel_pct":"NaN"}')
            self.assertAlmostEqual(ad._state["battery"]["fuel_pct"], 12.0)
            ad._handle_hw_line('{"type":"odom","x":1.5,"y":2.0,"th":0.3,"vx":0.0,"vth":0.0}')
            ad._handle_hw_line('{"type":"odom","x":1e309,"y":"bad"}')
            self.assertEqual(ad.read_odometry()[:3], (1.5, 2.0, 0.3))

    def test_dock_power_nonzero_stops_motors_and_stop_all_errors_contained(self):
        ad = LoopbackSimAdapter(ext_pwr=0, fuel_pct=85.0)
        sess = BridgeProtocolSession(ad)
        sess.handle_line("#VAC 70")
        self.assertTrue(sess.is_motion_or_motor_active())
        sess.handle_line("#DOCK_BACK 300 25 20")
        self.assertFalse(sess._active_motors)
        self.assertEqual(sess.handle_line("#VAC 70"), ["#E MOTOR_INTERLOCK vac"]); self.assertFalse(sess._active_motors)
        ad.ext_pwr = 2
        self.assertTrue(sess._docked_power_active())
        self.assertIn("#E DOCKED", sess.tick_motion(0.05))
        self.assertFalse(sess.is_motion_or_motor_active())
        ad.ext_pwr = 0
        ad.vext_v = 18.5
        self.assertTrue(sess._docked_power_active())
        srv = CordySweepsBridgeServer(ad, host="127.0.0.1", port=0)
        ad.stop_all = lambda: (_ for _ in ()).throw(OSError("sysfs gone"))
        srv._poll_client_io = lambda *_a: (_ for _ in ()).throw(RuntimeError("io err"))
        self.assertEqual(srv._serve_iteration("x", {"tick": time.monotonic(), "telem": 0.0, "scan": 0.0}), "")
        srv.stop()

    def test_uart_recover_preserves_holds_malformed_scan_and_close_reaps(self):
        ad = LoopbackSimAdapter(ext_pwr=0, fuel_pct=85.0)
        sess = BridgeProtocolSession(ad)
        ad.sensors["cliff"] = True
        sess.tick_motion(0.05)
        self.assertTrue(sess._cliff_hold)
        self.assertEqual(sess.handle_line("#UART_RECOVER"), ["#ACK UART_RECOVER"])
        self.assertTrue(sess._cliff_hold and ad.sensors["cliff"])
        with tempfile.TemporaryDirectory() as td:
            sysfs = SysfsLinuxAdapter(sysfs_root=td)
            sysfs._handle_hw_line('{"type":"scan","points":[[0,1000]]}')
            sysfs._handle_hw_line('{"type":"scan","points":"bad"}')
            self.assertEqual(sysfs.read_scan(), [(0, 1000)])
            sysfs._handle_hw_line('{"type":"scan","points":["bad", null]}')
            self.assertEqual(sysfs.read_scan(), [(0, 1000)])
            sysfs._handle_hw_line('{"type":"scan","points":[]}')
            self.assertEqual(sysfs.read_scan(), [])
            reaped = []
            sysfs.stop_all = lambda: (_ for _ in ()).throw(OSError("gone"))
            with patch("firmware.rooted_vacuum_bridge.hardware_adapter._shutdown_subprocess", side_effect=lambda p: reaped.append(True)):
                with self.assertRaises(OSError):
                    sysfs.close()
            self.assertEqual(reaped, [True])

    def test_preconnect_cliff_reported_once_and_dock_power_stops_running_motors(self):
        ad = LoopbackSimAdapter(ext_pwr=0, fuel_pct=85.0)
        sess = BridgeProtocolSession(ad)
        ad.sensors["cliff"] = True
        sess.tick_motion(0.05)
        self.assertTrue(sess._cliff_hold)
        sess.on_client_connected()
        self.assertEqual(sess.handle_line("#AUTO ON"), ["#E CLIFF front 0", "#ACK AUTO_ON"])
        self.assertEqual(sess.handle_line("#VAC 60"), ["#E CLIFF_HOLD", "#E MOTOR_INTERLOCK vac"])
        sess.handle_line("#CLEAR_ERR")
        ad.sensors["cliff"] = False
        self.assertEqual(sess.handle_line("#VAC 60"), ["#ACK VAC"])
        self.assertEqual(sess.handle_line("#BRUSH 1000"), ["#ACK BRUSH"])
        ad.ext_pwr = 1
        ev = sess.tick_motion(0.05)
        self.assertIn("#E MOTOR_INTERLOCK brush", ev)
        self.assertIn("#E MOTOR_INTERLOCK vac", ev)
        self.assertFalse(sess._active_motors)
        ad.ext_pwr = 0
        sess.handle_line("#DOCK_BACK 300 25 20")
        ad.ext_pwr = 1
        self.assertEqual(sess.handle_line("#DOCK_STEER 0.1 24 80"), ["#E DOCKED"])

    def test_undock_move_allowed_mid_motion_dock_stop_and_passive_cliff_flush(self):
        ad = LoopbackSimAdapter(ext_pwr=1, fuel_pct=90.0)
        sess = BridgeProtocolSession(ad)
        self.assertEqual(sess.handle_line("#MOVE 340 120"), ["#ACK MOVE"])
        self.assertNotIn("#E DOCKED", sess.tick_motion(0.05))
        self.assertEqual(sess.handle_line("#MOVE -100 60"), ["#E BLOCKED docked"])
        self.assertEqual(sess.handle_line("#ROTATE 1.0 0.5"), ["#E BLOCKED docked"])
        ad.ext_pwr = 0
        ad.vext_v = 0.0
        sess.handle_line("#PATH 0 0.0 0.5,0.0 1.0,0.0")
        self.assertTrue(sess._path_wps)
        ad.ext_pwr = 1
        ev = sess.tick_motion(0.05)
        self.assertIn("#E BLOCKED docked", ev)
        self.assertEqual((sess._motion, sess._path_wps, sess._wheels_active), (None, [], False))
        ad.sensors["cliff"] = True
        sess.tick_motion(0.05)
        sess.on_client_connected()
        self.assertEqual(sess.handle_line("#PASSIVE ON"), ["#E CLIFF front 0", "#ACK PASSIVE_ON"])
        self.assertEqual(sess.handle_line("#PASSIVE ON"), ["#ACK PASSIVE_ON"])
        ad.sensors["cliff"] = False; sess.handle_line("#CLEAR_ERR")
        ad.ext_pwr, ad.vext_v = 1, 19.0; self.assertEqual(sess.handle_line("#MOVE 5000 220"), ["#E BLOCKED docked"])
        ad.ext_pwr, ad.vext_v = 0, 0.0; self.assertEqual(sess.handle_line("#MOVE 1500 120"), ["#ACK MOVE"])
        ad.ext_pwr, ad.vext_v = 1, 19.0; self.assertIn("#E BLOCKED docked", sess.tick_motion(0.05)); self.assertIsNone(sess._motion)
        ad.sensors["wheel_drops"] = True; sess.tick_motion(0.05)
        ad.sensors["wheel_drops"] = False; sess.on_client_connected()
        self.assertEqual((sess.handle_line("#AUTO ON"), sess.handle_line("#PASSIVE ON")), (["#E WHEEL_DROP", "#ACK AUTO_ON"], ["#ACK PASSIVE_ON"]))
