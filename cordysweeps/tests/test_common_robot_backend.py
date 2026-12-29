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
from unittest.mock import MagicMock, patch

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

    def test_cliff_active_blocks_path_goals_and_dock_services(self):
        import driver.path_follower as pf_mod
        drv = _FakeDriver()
        drv.backend = StandardRos2Backend(drv)
        drv.cliff_active = True
        pf = pf_mod.PathFollowerMixin()
        pf.backend = drv.backend
        pf.engaged = True
        pf.auto_mode = True
        pf.sock = None
        pf.wheel_drops = False
        pf.cliff_active = True
        pf.reached_ev = threading.Event()
        pf.goal_cancel_ev = threading.Event()
        gr_stub = SimpleNamespace(ACCEPT=1, REJECT=0)
        gs_stub = SimpleNamespace(STATUS_ABORTED=6)
        with patch.object(pf_mod, "GoalResponse", gr_stub), patch.object(pf_mod, "GoalStatus", gs_stub):
            self.assertFalse(pf._goal_conn_ready())
            self.assertEqual(pf.goal_nav_cb(None), gr_stub.REJECT)
            self.assertTrue(pf._path_abort_ready())
            res_start = pf.start_goal(1.0, 2.0)
            self.assertFalse(res_start["success"])
            self.assertIn("hazard", res_start["message"].lower())
            self.assertEqual(pf.execute_path_goal(1.0, 2.0), gs_stub.STATUS_ABORTED)
        pf.cliff_active = False
        self.assertTrue(pf._goal_conn_ready())
        env = {"NEATO_ROS2_DOCK_SERVICE": "/dock", "NEATO_ROS2_UNDOCK_SERVICE": "/undock"}
        drv.cliff_active = True
        res = SimpleNamespace(success=False, message="")
        with patch.dict(os.environ, env, clear=False):
            self.assertIn("Cliff", undock_abort_reason(drv))
            self.assertTrue(dock_abort_if_unengaged(drv, res))
            self.assertIn("Cliff", res.message)

    def test_ros2_preserved_bridge_switch_does_not_leak_ha_calls(self):
        import web.config as wcfg
        import web.mission_helpers_ops as mho
        from web.routes_robots import _apply_cal_target_fields
        mgr = SimpleNamespace(_robot_target_synced=True, robot_backend="ros2_cmd_vel", bridge_switch_entity="switch.old_nav2_bridge")
        with patch("robot_tuning_env.active_robot_backend_state", return_value=("ros2_cmd_vel", "")):
            with patch.object(wcfg, "SUPERVISOR_TOKEN", "tok"), patch.object(wcfg, "supervisor_request") as m_sup:
                self.assertTrue(wcfg._turn_bridge_switch_off(MagicMock(), mgr=mgr))
                m_sup.assert_not_called()
            hb, hg = MagicMock(), MagicMock()
            runner = SimpleNamespace(mgr=mgr, cancel_ev=MagicMock())
            runner.cancel_ev.wait.return_value = False
            with patch.dict(os.environ, {"SUPERVISOR_TOKEN": "tok", "NEATO_ENTITY_FUEL_SENSOR": ""}, clear=False):
                with patch("robot_profiles_helpers.active_target_override", return_value=("old.local", 9100, "switch.old_nav2_bridge")):
                    self.assertIsNone(mho.poll_recharge_reading(runner, os, float, str, lambda x: x, MagicMock(), hg, hb))
            hb.assert_not_called()
            hg.assert_not_called()
            seen_args = []
            def _cap_ent(*args):
                seen_args.append(args)
                return "sensor.explicit_bat" if args[1] == "fuel_percent" else ""
            with patch.dict(os.environ, {"SUPERVISOR_TOKEN": "tok", "NEATO_ENTITY_FUEL_SENSOR": "sensor.explicit_bat"}, clear=False):
                with patch("robot_profiles_helpers.active_target_override", return_value=("old.local", 9100, "switch.old_nav2_bridge")):
                    got = mho.poll_recharge_reading(runner, os, float, str, lambda x: x, _cap_ent, lambda _e: "72", hb)
            self.assertEqual(got[0], 72.0)
            self.assertTrue(all(a[3] == "" for a in seen_args))
        cal = SimpleNamespace(robot_host="old", robot_port=9100, bridge_switch_entity="switch.old_nav2_bridge", bridge_gen=3, default_bridge_gen=3)
        _apply_cal_target_fields(cal, {"robot_backend": "ros2_cmd_vel", "host": "r2", "port": 9100, "bridge_switch_entity": "switch.old_nav2_bridge"})
        self.assertEqual(cal.bridge_switch_entity, "")

    def test_bridge_cliff_latch_cmd_vel_nan_and_toctou_abort(self):
        import driver.frame_events as fe_mod
        import driver.odometry_tf as ot_mod
        import driver.path_events as pe_mod
        import driver.path_follower as pf_mod
        from robot_profiles_helpers import build_robot_env
        drv = _FakeDriver()
        drv.cliff_active = False
        drv._stamp_cliff_hazard = lambda _ev: None
        drv._wake_motion_interlock = lambda: None
        fe_mod.FrameEventsMixin._handle_cliff_meta_ev(drv, "CLIFF front 0")
        self.assertTrue(drv.cliff_active)
        sent = []
        od = ot_mod.OdometryTfMixin()
        od.backend = None
        od.engaged = od.auto_mode = True
        od.sock = object()
        od.busy_maneuver = od.goal_thread = None
        od.wheel_drops = False
        od.cliff_active = False
        od._send_line = sent.append
        od.on_cmd_vel(SimpleNamespace(linear=SimpleNamespace(x=float("nan")), angular=SimpleNamespace(z=0.1)))
        od.cliff_active = True
        od.on_cmd_vel(SimpleNamespace(linear=SimpleNamespace(x=0.1), angular=SimpleNamespace(z=0.0)))
        self.assertEqual(sent, ["#VEL 0.000 0.000", "#VEL 0.000 0.000"])
        stopped = []
        pe = pe_mod.PathEventsMixin()
        pe.wheel_drops, pe.cliff_active = False, True
        pe._stop_all_motion = lambda: stopped.append("all")
        with patch.object(pe_mod, "GoalStatus", SimpleNamespace(STATUS_ABORTED=6, STATUS_CANCELED=5)):
            self.assertEqual(pe._ev_abort_status(), 6)
        self.assertEqual(stopped, ["all"])
        pf = pf_mod.PathFollowerMixin()
        pf.backend = None
        pf.engaged = pf.auto_mode = True
        pf.sock = object()
        pf.wheel_drops = pf.cliff_active = False
        pf.goal_cancel_ev = threading.Event()
        pf.reached_ev = threading.Event()
        pf.bumper_ev = threading.Event()
        pf.obstacle_ev = threading.Event()
        pf.snag_ev = threading.Event()
        pf.stalled_ev = threading.Event()
        def _trip_during_plan(*_a):
            pf.cliff_active = True
            return None, [(1.0, 0.0)], True, None
        pf._prepare_goal_path = _trip_during_plan
        pf._send_goal_path = lambda *_a: self.fail("should not send path after cliff tripped")
        with patch.object(pf_mod, "GoalStatus", SimpleNamespace(STATUS_ABORTED=6, STATUS_CANCELED=5)):
            self.assertEqual(pf.execute_path_goal(1.0, 0.0), 6)
        env = build_robot_env({"name": "R", "model": "neato_d8_d10", "robot_backend": "ros2_cmd_vel", "bridge_switch_entity": "switch.old"})
        self.assertEqual(env["NEATO_BRIDGE_SWITCH"], "")

    def test_dock_inflight_cliff_guards_and_switch_backend_isolation(self):
        from driver.dock_controller import DockControllerMixin
        from driver.dock_controller_helpers import _undock_interlock_tripped, dock_backup_abort_reason
        from driver.esp_transport import EspTransportMixin
        import web.config as wcfg
        drv = _FakeDriver()
        drv.engaged, drv.sock, drv.wheel_drops, drv.cliff_active = True, object(), False, True
        drv.goal_cancel_ev = threading.Event()
        drv.dock_result = None
        self.assertFalse(DockControllerMixin._dock_alive(drv))
        self.assertTrue(DockControllerMixin._staging_stop_now(drv, 6))
        self.assertTrue(_undock_interlock_tripped(drv))
        self.assertEqual(dock_backup_abort_reason(drv), "CLIFF")
        esp = EspTransportMixin()
        esp.backend = StandardRos2Backend(drv)
        esp.sup_token, esp.bridge_switch_entity = "tok", "switch.old"
        self.assertTrue(esp._skip_ha_switch(False))
        mgr_esp = SimpleNamespace(_robot_target_synced=True, robot_backend="esp32_bridge")
        with patch("robot_tuning_env.active_robot_backend_state", return_value=("ros2_cmd_vel", "")):
            self.assertFalse(wcfg._is_ros2_target_backend(mgr_esp))
