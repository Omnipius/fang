# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for the unified CommonRobotBackend, ROS 2 aux adapters, and file locking."""

import math
import os
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

_APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from ros_stubs import install_ros_stubs  # noqa: E402

install_ros_stubs()

from driver.dock_controller_helpers import (  # noqa: E402
    dock_abort_if_unengaged,
    maybe_ros2_dock,
    maybe_ros2_undock,
    undock_abort_reason,
)
from driver.robot_backend import (  # noqa: E402
    CommonRobotBackend,
    Esp32BridgeBackend,
    FangEsp32Backend,
    StandardRos2Backend,
    create_robot_backend,
)
from driver.robot_backend_ros2 import (  # noqa: E402
    call_ros2_trigger_service,
    ingest_ros2_brush_rpm,
    ingest_ros2_bumper,
    ingest_ros2_cliff,
    ingest_ros2_imu,
    ingest_ros2_wheel_drop,
    init_ros2_aux_interfaces,
    publish_ros2_bool,
    publish_ros2_float,
    quat_to_pitch_roll_deg,
    resample_laser_scan,
)
from robot_profiles import create_robot, list_robots, update_robot_tuning  # noqa: E402
from robot_tuning_env import normalize_robot_backend, validate_robot_backend  # noqa: E402
from web.file_lock import interprocess_file_lock  # noqa: E402
from web.standby_helpers import dock_backend_blocked_err, undock_backend_blocked_err  # noqa: E402


class _FakePub:
    def __init__(self):
        self.msgs = []

    def publish(self, msg):
        self.msgs.append(msg)


class _FakeFuture:
    def __init__(self, result=None, done=True):
        self._res = result
        self._done = done

    def done(self):
        return self._done

    def result(self):
        return self._res


class _FakeTriggerClient:
    def __init__(self, ready=True, success=True, message="ok", done=True):
        self._ready = ready
        self._res = SimpleNamespace(success=success, message=message)
        self._done = done

    def wait_for_service(self, timeout_sec=3.0):
        return self._ready

    def call_async(self, _req):
        return _FakeFuture(self._res, done=self._done)


class _FakeDriver:
    def __init__(self):
        self.engaged = True
        self.auto_mode = True
        self.side_brush_enabled = True
        self.vacuum_on = self.brush_on = self.side_brush_on = False
        self.wheel_drops = False
        self.last_error = ""
        self.brush_rpm = 0
        self.bumpers = {}
        self.bumper_ev = threading.Event()
        self.obstacle_ev = threading.Event()
        self.snag_ev = threading.Event()
        self.move_done_ev = threading.Event()
        self.pub_cmd_vel = _FakePub()
        self.pub_ros2_vacuum = _FakePub()
        self.pub_ros2_brush = _FakePub()
        self.pub_ros2_side_brush = _FakePub()
        self.cli_ros2_dock = _FakeTriggerClient(message="docked")
        self.cli_ros2_undock = _FakeTriggerClient(message="undocked")
        self.cb_group = object()
        self.tilt_pitch_deg = 0.0
        self.tilt_roll_deg = 0.0
        self.sent = []
        self.sock = object()
        self.notified = 0
        self.onsets = []
        self.tilt_records = []
        self.max_linear_vel = 0.25
        self.max_angular_vel = 0.80

    def _send_line(self, line):
        self.sent.append(line)
        return True

    def _notify_motion(self):
        self.notified += 1

    def _update_front_bumper_onsets(self, bmask, ts):
        self.onsets.append((bmask, ts))

    def _record_telem_tilt(self, p, r):
        self.tilt_records.append((p, r))
        self.tilt_pitch_deg, self.tilt_roll_deg = p, r

    def _vac_cmd_pct(self):
        return 65

    def _brush_cmd_rpm(self):
        return 1200

    def create_publisher(self, _cls, topic, _qos):
        return (topic, _FakePub())

    def create_subscription(self, _cls, topic, cb, _qos, callback_group=None):
        return (topic, cb)

    def create_client(self, _cls, name, callback_group=None):
        return (name, _FakeTriggerClient())

    def get_logger(self):
        return SimpleNamespace(warning=lambda *_a: None, info=lambda *_a: None)


def _make_twist():
    return SimpleNamespace(linear=SimpleNamespace(x=0.0), angular=SimpleNamespace(z=0.0))


class CommonRobotBackendTests(unittest.TestCase):
    def test_backend_aliases_and_factory(self):
        drv = _FakeDriver()
        for alias in ("esp32_bridge", "fang_esp32", "cordysweeps_bridge", "tcp_bridge", "rooted_bridge"):
            self.assertEqual(normalize_robot_backend(alias), "esp32_bridge")
            self.assertEqual(validate_robot_backend(alias), "esp32_bridge")
        self.assertIs(FangEsp32Backend, Esp32BridgeBackend)
        be_br = create_robot_backend(drv, "esp32_bridge")
        be_r2 = create_robot_backend(drv, "ros2_cmd_vel")
        self.assertIsInstance(be_br, CommonRobotBackend)
        self.assertIsInstance(be_r2, CommonRobotBackend)
        self.assertFalse(be_br.uses_nav2_controller)
        self.assertTrue(be_r2.uses_nav2_controller)
        self.assertTrue(be_br.send_velocity(0.1, 0.2))
        self.assertIn("#VEL 0.100 0.200", drv.sent)
        self.assertEqual(be_br.set_vacuum(True, 50)[0], True)
        self.assertEqual(be_br.set_brush(True, 1000)[0], True)
        self.assertEqual(be_br.set_side_brush(True)[0], True)
        self.assertTrue(be_br.stop_wheels())
        self.assertTrue(be_br.stop()[0])
        self.assertTrue(be_br.engage()[0])
        self.assertTrue(be_br.disengage()[0])
        self.assertTrue(be_br.is_connected())
        self.assertIn("proto", be_br.capabilities())

    def test_ros2_motor_topics_and_zeroing(self):
        drv = _FakeDriver()
        be = StandardRos2Backend(drv)
        self.assertTrue(be.set_vacuum(True, 0)[0])
        self.assertTrue(be.set_brush(True, 0)[0])
        self.assertTrue(be.set_side_brush(True)[0])
        self.assertEqual(drv.pub_ros2_vacuum.msgs[-1].data, 65.0)
        self.assertEqual(drv.pub_ros2_brush.msgs[-1].data, 1200.0)
        self.assertTrue(drv.pub_ros2_side_brush.msgs[-1].data)
        with patch("driver.robot_backend.Twist", _make_twist):
            self.assertTrue(be.stop()[0])
            self.assertEqual(drv.pub_ros2_vacuum.msgs[-1].data, 0.0)
            self.assertEqual(drv.pub_ros2_brush.msgs[-1].data, 0.0)
            self.assertFalse(drv.pub_ros2_side_brush.msgs[-1].data)
            self.assertTrue(be.disengage()[0])
        self.assertFalse(drv.engaged)
        self.assertFalse(publish_ros2_float(SimpleNamespace(), "pub_ros2_vacuum", 1.0))
        self.assertFalse(publish_ros2_bool(SimpleNamespace(), "pub_ros2_side_brush", True))

    def test_ros2_sensor_telemetry_ingestion(self):
        drv = _FakeDriver()
        be = StandardRos2Backend(drv)
        with patch("driver.robot_backend.Twist", _make_twist):
            ingest_ros2_bumper(be, drv, SimpleNamespace(data=6))
            self.assertTrue(drv.bumpers["LFRONT"] and drv.bumpers["RFRONT"])
            self.assertTrue(drv.bumper_ev.is_set())
            ingest_ros2_bumper(be, drv, SimpleNamespace(data=True))
            self.assertFalse(any(drv.bumpers.values()))
            ingest_ros2_bumper(be, drv, SimpleNamespace(data="bad"))
            ingest_ros2_cliff(be, drv, SimpleNamespace(data=False))
            self.assertFalse(drv.obstacle_ev.is_set())
            ingest_ros2_cliff(be, drv, SimpleNamespace(data=True))
            self.assertTrue(drv.obstacle_ev.is_set())
            drv.obstacle_ev.clear()
            ingest_ros2_wheel_drop(be, drv, SimpleNamespace(data=True))
            self.assertTrue(drv.wheel_drops and drv.last_error)
            ingest_ros2_wheel_drop(be, drv, SimpleNamespace(data=False))
            self.assertFalse(drv.wheel_drops)
        ingest_ros2_brush_rpm(drv, SimpleNamespace(data=1349.6))
        self.assertEqual(drv.brush_rpm, 1350)
        ingest_ros2_brush_rpm(drv, SimpleNamespace(data=float("nan")))
        self.assertEqual(drv.brush_rpm, 1350)

    def test_ros2_imu_and_quaternion_conversion(self):
        drv = _FakeDriver()
        p, r = quat_to_pitch_roll_deg(SimpleNamespace(x=0.0, y=math.sin(0.1), z=0.0, w=math.cos(0.1)))
        self.assertAlmostEqual(p, math.degrees(0.2), places=3)
        self.assertAlmostEqual(r, 0.0, places=3)
        self.assertTrue(math.isnan(quat_to_pitch_roll_deg(SimpleNamespace(x=0, y=0, z=0, w=0))[0]))
        self.assertTrue(math.isnan(quat_to_pitch_roll_deg(None)[0]))
        self.assertTrue(math.isnan(quat_to_pitch_roll_deg(SimpleNamespace(x=float("nan"), y=0, z=0, w=1))[0]))
        ingest_ros2_imu(drv, SimpleNamespace(orientation=None))
        ingest_ros2_imu(drv, SimpleNamespace(orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=0.0)))
        ingest_ros2_imu(drv, SimpleNamespace(orientation=SimpleNamespace(x=0.0, y=math.sin(0.05), z=0.0, w=math.cos(0.05))))
        self.assertEqual(len(drv.tilt_records), 1)
        drv2 = SimpleNamespace(tilt_pitch_deg=0.0, tilt_roll_deg=0.0)
        ingest_ros2_imu(drv2, SimpleNamespace(orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)))
        self.assertAlmostEqual(drv2.tilt_pitch_deg, 0.0, places=3)

    def test_ros2_dock_undock_services_and_guards(self):
        drv = _FakeDriver()
        drv.backend = StandardRos2Backend(drv)
        res = SimpleNamespace(success=False, message="")
        with patch.dict(os.environ, {"NEATO_ROS2_DOCK_SERVICE": "", "NEATO_ROS2_UNDOCK_SERVICE": ""}, clear=False):
            self.assertFalse(maybe_ros2_dock(drv, res))
            self.assertFalse(maybe_ros2_undock(drv, res))
            self.assertIn("not supported", undock_abort_reason(drv))
            self.assertTrue(dock_abort_if_unengaged(drv, res))
        env = {"NEATO_ROS2_DOCK_SERVICE": "/dock", "NEATO_ROS2_UNDOCK_SERVICE": "/undock", "NEATO_ROS2_IMU_TOPIC": "/imu"}
        drv.sub_ros2_imu = object()
        with patch.dict(os.environ, env, clear=False):
            self.assertTrue(maybe_ros2_dock(drv, res) and res.success)
            self.assertTrue(maybe_ros2_undock(drv, res) and res.success)
            self.assertEqual(undock_abort_reason(drv), "")
            self.assertFalse(dock_abort_if_unengaged(drv, res))
            caps = drv.backend.capabilities()
            self.assertEqual((caps["accel"], caps["dock_service"], caps["undock_service"]), (True, True, True))
            mgr = SimpleNamespace(_robot_target_synced=True, robot_backend="ros2_cmd_vel", latest_status={"ext_pwr": 1})
            with patch("robot_tuning_env.active_robot_backend_state", return_value=("ros2_cmd_vel", "")):
                self.assertIsNone(dock_backend_blocked_err(mgr))
                self.assertIsNone(undock_backend_blocked_err(mgr))
                from web.standby_helpers import backend_state_caps, undock_skip_or_err
                caps_ui = backend_state_caps(mgr)
                self.assertEqual((caps_ui["ros2_dock_service"], caps_ui["ros2_undock_service"]), (True, True))
                self.assertEqual(undock_skip_or_err(mgr), (False, ""))
            with patch("robot_tuning_env.active_robot_backend_state", return_value=("", "corrupt")):
                unsynced = SimpleNamespace(_robot_target_synced=False, robot_backend="ros2_cmd_vel")
                self.assertEqual(backend_state_caps(unsynced)["robot_backend"], "esp32_bridge")
        drv.cli_ros2_dock = drv.cli_ros2_undock = None
        self.assertFalse(drv.backend.capabilities()["dock_service"])
        self.assertFalse(call_ros2_trigger_service(None, "Dock")[0])
        self.assertFalse(call_ros2_trigger_service(_FakeTriggerClient(ready=False), "Dock")[0])
        self.assertFalse(call_ros2_trigger_service(_FakeTriggerClient(done=False), "Dock", timeout_s=0.05)[0])

    def test_ros2_wheel_drop_bumper_delta_tilt_and_robot_validate(self):
        drv = _FakeDriver()
        drv.backend = StandardRos2Backend(drv)
        drv.wheel_drops = True
        with patch("driver.robot_backend.Twist", _make_twist):
            self.assertFalse(drv.backend.send_velocity(0.1, 0.0))
        self.assertFalse(drv.backend.set_vacuum(True, 60)[0])
        self.assertFalse(drv.backend.set_brush(True, 1000)[0])
        drv.wheel_drops = False
        drv.cliff_active = False
        with patch("driver.robot_backend.Twist", _make_twist):
            ingest_ros2_cliff(drv.backend, drv, SimpleNamespace(data=True))
            self.assertTrue(drv.cliff_active)
            self.assertFalse(drv.backend.send_velocity(0.1, 0.0))
        self.assertFalse(drv.backend.set_vacuum(True, 60)[0])
        drv.cliff_active = False
        drv.ext_pwr = 1
        self.assertFalse(drv.backend.set_vacuum(True, 60)[0])
        drv.ext_pwr = 0
        drv.bumpers = {"LSIDE": True, "LFRONT": False, "RFRONT": False, "RSIDE": False, "LLDS": False, "RLDS": False}
        with patch("driver.robot_backend.Twist", _make_twist):
            ingest_ros2_bumper(drv.backend, drv, SimpleNamespace(data=3))
        self.assertTrue(drv.bumper_ev.is_set())
        drv.engaged, drv.vx, drv.busy_maneuver = True, 0.15, None
        drv._tilt_hazard_since_ts, drv._last_terrain_hazard_ts = 0.0, -10.0
        with patch("driver.robot_backend.Twist", _make_twist):
            ingest_ros2_imu(drv, SimpleNamespace(orientation=SimpleNamespace(x=0.0, y=math.sin(0.12), z=0.0, w=math.cos(0.12))))
            drv._tilt_hazard_since_ts -= 1.0
            ingest_ros2_imu(drv, SimpleNamespace(orientation=SimpleNamespace(x=0.0, y=math.sin(0.12), z=0.0, w=math.cos(0.12))))
        self.assertTrue(drv.snag_ev.is_set())
        from robot_profiles import validate_robot_update
        with tempfile.TemporaryDirectory() as td:
            r = create_robot({"name": "R2", "model": "neato_d8_d10"}, data_dir=td)
            validate_robot_update(r["id"], {"name": "R2b"}, data_dir=td)

    def test_ros2_aux_init_and_scan_resampler(self):
        drv = _FakeDriver()
        env = {"NEATO_ROS2_VACUUM_TOPIC": "/vac", "NEATO_ROS2_CLIFF_TOPIC": "/cliff", "NEATO_ROS2_DOCK_SERVICE": "/dock"}
        with patch.dict(os.environ, env, clear=False):
            init_ros2_aux_interfaces(drv, StandardRos2Backend(drv))
        self.assertEqual(drv.pub_ros2_vacuum[0], "/vac")
        self.assertEqual(drv.sub_ros2_cliff[0], "/cliff")
        self.assertEqual(drv.cli_ros2_dock[0], "/dock")
        msg = SimpleNamespace(ranges=[1.0] * 360, angle_min=0.0, angle_increment=math.radians(1.0))
        out, valid = resample_laser_scan(msg, 0.16, 5.05)
        self.assertEqual(valid, 360)
        self.assertAlmostEqual(out[0], 1.0)
        self.assertEqual(resample_laser_scan(SimpleNamespace(ranges=[], angle_min=0.0, angle_increment=0.0), 0.16, 5.05)[1], 0)

    def test_interprocess_file_lock_and_robot_profiles(self):
        with tempfile.TemporaryDirectory() as td:
            lock_path = os.path.join(td, "sub", "test.lock")
            with interprocess_file_lock(lock_path):
                self.assertTrue(os.path.exists(lock_path))
            r = create_robot({"name": "Rooted Bot", "model": "generic_round", "robot_backend": "rooted_bridge"}, data_dir=td)
            self.assertEqual(r["robot_backend"], "esp32_bridge")
            update_robot_tuning(r["id"], {"max_linear_vel": 0.28}, data_dir=td)
            found = [x for x in list_robots(td)["robots"] if x["id"] == r["id"]][0]
            self.assertAlmostEqual(found["tuning"]["max_linear_vel"], 0.28)
