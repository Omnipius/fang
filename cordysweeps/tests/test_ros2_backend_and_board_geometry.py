# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for ros2_cmd_vel end-to-end, ESPHome/Gen2 firmware, costmaps, and round/non-D3 geometry."""

import math
import os
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from ros_stubs import install_ros_stubs

install_ros_stubs()

from driver.dock_geometry import _contact_offsets
from driver.frame_events import FrameEventsMixin
from driver.odometry_tf import OdometryTfMixin
from driver.path_follower import PathFollowerMixin
from driver.robot_backend import StandardRos2Backend
import kinematics_calibrator as kc
import launch_geom
from web.mission_helpers_ops import is_cleaning_active_status, motors_low_flag

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as fp:
        return fp.read()

class _CapDriver(FrameEventsMixin):
    def __init__(self):
        self.bridge_caps = {"gen": 3, "proto": 2, "accel": True, "analog": True, "wall": True, "side_brush": False}
        self.logger = MagicMock()

    def get_logger(self):
        return self.logger

class TestRos2BackendAndBoardGeometryFirmware(unittest.TestCase):
    def test_overlay_uses_framework_agnostic_on_boot_and_docs(self):
        yaml_txt = _read_text(os.path.join(REPO_ROOT, "firmware", "esphome", "cordysweeps-neato.yaml"))
        self.assertNotIn("platformio_options:", yaml_txt)
        self.assertIn("on_boot:", yaml_txt)
        self.assertIn("NAV2_LDS_TAP_RX_PIN", yaml_txt)
        self.assertIn("USB_SERIAL_JTAG", yaml_txt)
        self.assertIn("cordysweeps_bridge::poll(id(uart_bus), true);", yaml_txt)

    def test_cap_disabled_event_updates_bridge_caps(self):
        drv = _CapDriver()
        drv._handle_meta_event("CAP_DISABLED accel")
        self.assertFalse(drv.bridge_caps["accel"])
        drv._handle_meta_event("CAP_DISABLED analog")
        self.assertFalse(drv.bridge_caps["analog"])
        drv._handle_meta_event("CAP_DISABLED unknown_cap")
        self.assertTrue(drv.bridge_caps["wall"])

class TestRos2BackendAndBoardGeometry(unittest.TestCase):
    def test_ros2_battery_and_scan_republish(self):
        drv = SimpleNamespace(
            lds_min_range_m=0.12, lds_max_range_m=6.0, odom_x=0.0, odom_y=0.0, odom_th=0.0,
            pub_scan=MagicMock(), _record_scan_rate=MagicMock(),
            _project_scan_xy=lambda ranges, x, y, th: [],
            _queue_chamfer_scan=MagicMock(),
            raw_fuel_pct=0.0, fuel_pct=0.0, fuel_valid=False, ext_pwr=0,
        )
        be = StandardRos2Backend(drv)
        be.ingest_external_battery(SimpleNamespace(percentage=0.73, power_supply_status=1))
        self.assertTrue(drv.fuel_valid)
        self.assertAlmostEqual(drv.fuel_pct, 73.0, places=1)
        self.assertEqual(drv.ext_pwr, 1)
        be.ingest_external_battery(SimpleNamespace(percentage=42.0, power_supply_status=2))
        self.assertAlmostEqual(drv.fuel_pct, 42.0, places=1)
        self.assertEqual(drv.ext_pwr, 0)
        scan_msg = SimpleNamespace(header=SimpleNamespace(frame_id="base_laser"), angle_min=0.0, angle_increment=math.radians(1.0), ranges=[1.0] * 360)
        with patch("sensor_msgs.msg.LaserScan", side_effect=lambda: SimpleNamespace(header=None, angle_min=0.0, angle_max=0.0, angle_increment=0.0, range_min=0.0, range_max=0.0, ranges=[])):
            be.ingest_external_scan(scan_msg)
        drv.pub_scan.publish.assert_called_once()
        drv._record_scan_rate.assert_called_once()
        drv._queue_chamfer_scan.assert_called_once()

    def test_non_rpm_cleaning_and_rearm_fallback(self):
        s_on = {"bridge_caps": {"proto": 0}, "vacuum_on": True, "brush_on": False, "vac_rpm": 0, "brush_rpm": 0}
        self.assertTrue(is_cleaning_active_status(s_on, False, True, False))
        self.assertFalse(motors_low_flag(s_on, True, False, lambda b: b))
        self.assertTrue(motors_low_flag(s_on, False, True, lambda b: b))
        s_off = {"bridge_caps": {"proto": 0}, "vacuum_on": False, "brush_on": False, "vac_rpm": 0, "brush_rpm": 0}
        self.assertFalse(is_cleaning_active_status(s_off, False, True, True))

    def test_path_follower_uses_backend_conn_and_cancel(self):
        pf = PathFollowerMixin()
        pf.engaged = True
        pf.auto_mode = True
        pf.sock = None
        pf.goal_cancel_ev = threading.Event()
        pf.goal_lock = threading.Lock()
        pf.goal_thread = None
        pf.active_nav_path = [[1.0, 2.0]]
        pf.backend = MagicMock()
        pf.backend.is_connected.return_value = True
        pf.backend.uses_nav2_controller = True
        self.assertTrue(pf._goal_conn_ready())
        pf.cancel_active_goal()
        pf.backend.send_velocity.assert_called_once_with(0.0, 0.0)
        self.assertEqual(pf.nav_state, "cancelled")

    def test_odom_tf_env_suppression(self):
        ot = OdometryTfMixin()
        with patch.dict(os.environ, {"NEATO_PUBLISH_ODOM_TF": "false"}):
            self.assertFalse(ot._publish_odom_tf_enabled())
        with patch.dict(os.environ, {"NEATO_PUBLISH_ODOM_TF": ""}):
            self.assertTrue(ot._publish_odom_tf_enabled())

class TestRos2BackendAndBoardGeometry(unittest.TestCase):
    def test_round_chassis_sync_and_gen2_stop_cmd(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "kin.json")
            with patch.dict(os.environ, {"NEATO_CHASSIS_SHAPE": "round", "NEATO_CHASSIS_RADIUS_M": "0.175"}):
                k = kc.load_kinematics(path=p)
                self.assertEqual(k["d_front_x"], 0.175)
                self.assertEqual(k["d_half_w"], 0.175)
                self.assertEqual(k["d_rear_r"], 0.175)
 # Persisted calibrated values beat env overrides, while missing keys inherit env
            import json
            with open(p, "w", encoding="utf-8") as fp:
                json.dump({"wheel_base_m": 0.268}, fp)
            with patch.dict(os.environ, {"NEATO_WHEEL_BASE": "0.240", "NEATO_WALL_SENSOR": "left"}):
                k2 = kc.load_kinematics(path=p)
                self.assertAlmostEqual(k2["wheel_base_m"], 0.268, places=4)
                self.assertEqual(k2["wall_sensor"], "left")
        self.assertIn("LWheelDist 0 RWheelDist 0 Speed 0", kc.KinematicsCalibrator._close_raw_cmds(False, True, bridge_gen=2)[0])
        self.assertIn("LWheelDist 1 RWheelDist 1 Speed 20", kc.KinematicsCalibrator._close_raw_cmds(False, True, bridge_gen=3)[0])

    def test_launch_geom_scales_costmap_and_preserves_bumper_range(self):
        base = os.path.join(REPO_ROOT, "cordysweeps", "app", "nav2_params.yaml")
        with tempfile.TemporaryDirectory() as td:
            out_p = os.path.join(td, "runtime.yaml")
            kin = {**kc.DEFAULT_KINEMATICS, "chassis_shape": "round", "chassis_radius_m": 0.20}
            launch_geom.write_runtime_nav2_params(base, out_path=out_p, kin=kin, lds_min_m=0.12, lds_max_m=8.0)
            txt = _read_text(out_p)
            self.assertEqual(txt.count("footprint:"), 2)
            self.assertIn("inflation_radius: 0.227", txt)
            self.assertIn("raytrace_max_range: 7.50", txt)
            self.assertIn("obstacle_max_range: 7.00", txt)
            self.assertIn("obstacle_max_range: 25.0", txt)

    def test_dock_contact_offsets_scale_with_turret_to_rear(self):
        self.assertEqual(_contact_offsets(None), (0.068, 0.155))
        bump_o, wall_o = _contact_offsets(0.14)
        self.assertAlmostEqual(bump_o, 0.117, places=3)
        self.assertAlmostEqual(wall_o, 0.204, places=3)

    def test_ros2_trigger_timeouts_cancel_and_recharge_fuel_profiles(self):
        import threading
        from battery_cal import calibrate_battery_pct
        from driver.robot_backend import StandardRos2Backend
        from driver.robot_backend_ros2 import call_ros2_trigger_service, ros2_dock_timeout_s, ros2_undock_timeout_s
        from web.mission_helpers_ops import calibrate_recharge_fuel
        with patch.dict(os.environ, {"NEATO_ROS2_DOCK_TIMEOUT_S": "240", "NEATO_ROS2_UNDOCK_TIMEOUT_S": "45"}):
            self.assertEqual((ros2_dock_timeout_s(), ros2_undock_timeout_s()), (240.0, 45.0))
        with patch.dict(os.environ, {"NEATO_ROS2_DOCK_TIMEOUT_S": "bad", "NEATO_ROS2_UNDOCK_TIMEOUT_S": "1"}):
            self.assertEqual((ros2_dock_timeout_s(), ros2_undock_timeout_s()), (120.0, 5.0))
        fake_fut = type("F", (), {"done": lambda self: False, "cancel": lambda self: setattr(self, "cancelled", True)})()
        wfs_calls, async_calls = [], []
        fake_cli = type("C", (), {
            "wait_for_service": lambda self, timeout_sec=1.0: (wfs_calls.append(timeout_sec), True)[1],
            "call_async": lambda self, _r: (async_calls.append(1), fake_fut)[1],
            "remove_pending_request": lambda self, _f: None,
        })()
        ce = threading.Event(); ce.set()
        fake_srv = type("M", (), {"Trigger": type("T", (), {"Request": staticmethod(lambda: object())})})()
        with patch.dict("sys.modules", {"std_srvs": type("P", (), {"srv": fake_srv})(), "std_srvs.srv": fake_srv}):
            ok, msg = call_ros2_trigger_service(fake_cli, "Dock", timeout_s=30.0, cancel_ev=ce)
        self.assertEqual((ok, "cancelled" in msg, wfs_calls, async_calls), (False, True, [], []))
        be = StandardRos2Backend(type("D", (), {"cli_ros2_dock": fake_cli, "cli_ros2_undock": fake_cli, "goal_cancel_ev": ce})())
        self.assertFalse(be.call_dock()[0]); self.assertFalse(be.call_undock()[0])
        self.assertEqual(calibrate_battery_pct(60.0, empty_raw=20.0, full_raw=100.0, profile="linear"), 50.0)
        self.assertEqual(calibrate_battery_pct(74.0, empty_raw=20.0, full_raw=100.0, profile="raw"), 74.0)
        from robot_profiles_helpers import build_robot_env
        from web.mission_helpers_ops import undock_http_timeout_s
        self.assertEqual(build_robot_env({"model": "generic_round", "host": "h", "port": 9100})["NEATO_BATT_PROFILE"], "raw")
        self.assertEqual(build_robot_env({"model": "neato_d8_d10", "robot_backend": "ros2_cmd_vel", "host": "h", "port": 9100})["NEATO_BATT_PROFILE"], "raw")
        with patch("web.standby_helpers._is_ros2_cmd_vel_backend", return_value=True):
            with patch.dict(os.environ, {"NEATO_ROS2_UNDOCK_TIMEOUT_S": "90"}):
                self.assertEqual(undock_http_timeout_s(object()), 100.0)
            with patch("web.mission_helpers_ops._read_active_robot_readonly", return_value=({}, False)):
                self.assertEqual(calibrate_recharge_fuel(object(), 80.0, lambda _v: 59.7), 80.0)
            with patch("web.mission_helpers_ops._read_active_robot_readonly", return_value=({"battery_profile": "neato_d3_liion_degraded"}, False)):
                self.assertLess(calibrate_recharge_fuel(object(), 80.0, lambda _v: 80.0), 70.0)
        with patch("web.standby_helpers._is_ros2_cmd_vel_backend", return_value=False):
            self.assertEqual(undock_http_timeout_s(object()), 35.0)
            with patch("web.mission_helpers_ops._read_active_robot_readonly", return_value=({"model": "generic_round"}, False)):
                self.assertEqual(calibrate_recharge_fuel(object(), 80.0, lambda _v: 59.7), 80.0)
            with patch("web.mission_helpers_ops._read_active_robot_readonly", return_value=({}, True)):
                self.assertEqual(calibrate_recharge_fuel(object(), 80.0, lambda _v: 59.7), 59.7)

    def test_ros2_undock_clears_cancel_and_dock_nav_skips_power_abort(self):
        import threading
        from driver.driver_services import DriverServicesMixin
        from driver.robot_backend import StandardRos2Backend
        ev = threading.Event()
        d_ud = type("D", (), {
            "engaged": True, "auto_mode": True, "sock": None, "wheel_drops": False, "cliff_active": False,
            "ctrl_lock": threading.Lock(), "goal_cancel_ev": ev, "busy_maneuver": None,
            "cancel_active_goal": lambda self: self.goal_cancel_ev.set(),
            "backend": type("B", (), {"uses_nav2_controller": True, "call_undock": lambda self: (not ev.is_set(), "ok")})(),
        })()
        res = type("R", (), {"success": False, "message": ""})()
        with patch.dict(os.environ, {"NEATO_ROS2_UNDOCK_SERVICE": "/undock"}):
            DriverServicesMixin._run_undock_guarded(d_ud, res)
        self.assertTrue(res.success)
        dk_ev = threading.Event()
        stopped = []
        d_dk = type("D", (), {
            "busy_maneuver": "dock_nav", "engaged": True, "vacuum_on": True, "brush_on": False, "side_brush_on": False,
            "goal_cancel_ev": dk_ev, "_follow_path_handle": None,
        })()
        be = StandardRos2Backend(d_dk)
        be.stop_wheels = lambda: stopped.append(1)
        with patch("driver.robot_backend_ros2.publish_ros2_motors_off"), patch("driver.robot_backend_ros2.abort_active_goal_on_dock", side_effect=lambda d: d.goal_cancel_ev.set()):
            be._halt_on_dock_power(d_dk)
        self.assertEqual((d_dk.vacuum_on, dk_ev.is_set(), stopped), (False, False, []))

    def test_live_caps_stop_seq_battery_profile_and_service_ready_backoff(self):
        import math, threading, time as _t
        from driver.robot_backend_ros2 import (
            _service_ready_step, activate_locked_maneuver, bump_stop_cancel_seq,
            ingest_ros2_brush_rpm, live_bridge_caps, ros2_calibrated_fuel_pct, snapshot_and_cancel_goal,
        )
        from web.mission_helpers_ops import _pick_active_robot_entry, _valid_robots_payload, calibrate_recharge_fuel
        drv = type("D", (), {"bridge_caps": {"proto": 0, "brush_rpm": True, "brush_rpm_live": False}, "_ros2_brush_rpm_ts": 0.0})()
        self.assertFalse(live_bridge_caps(drv)["brush_rpm_live"])
        ingest_ros2_brush_rpm(drv, type("M", (), {"data": 1200.0})())
        self.assertTrue(live_bridge_caps(drv)["brush_rpm_live"])
        drv._ros2_brush_rpm_ts = _t.monotonic() - 20.0
        self.assertFalse(live_bridge_caps(drv)["brush_rpm_live"])
        ev = threading.Event()
        md = type("M", (), {"goal_cancel_ev": ev, "busy_maneuver": None, "cancel_active_goal": lambda self: self.goal_cancel_ev.set()})()
        pre = snapshot_and_cancel_goal(md)
        self.assertTrue(ev.is_set())
        bump_stop_cancel_seq(md)
        self.assertEqual(activate_locked_maneuver(md, "undock", pre), "Cancelled by stop")
        self.assertTrue(ev.is_set())
        pre2 = snapshot_and_cancel_goal(md)
        self.assertEqual(activate_locked_maneuver(md, "undock", pre2), "")
        self.assertEqual((md.busy_maneuver, ev.is_set()), ("undock", False))
        with patch.dict(os.environ, {"NEATO_BATT_PROFILE": "neato_d3_liion_degraded", "NEATO_ROS2_BATT_PROFILE": "neato_d3_liion_degraded"}):
            self.assertLess(ros2_calibrated_fuel_pct(80.0), 70.0)
        self.assertEqual(_pick_active_robot_entry({"active_robot": "missing", "robots": [{"id": "first"}]}), {"id": "first"})
        self.assertFalse(_valid_robots_payload({"robots": []}))
        with patch("web.standby_helpers._is_ros2_cmd_vel_backend", return_value=True), patch("web.mission_helpers_ops._read_active_robot_readonly", return_value=({}, True)):
            self.assertEqual(calibrate_recharge_fuel(object(), math.nan, lambda _v: 50.0), 0.0)
        fake_rcl = type("R", (), {"ok": staticmethod(lambda: False)})()
        with patch.dict("sys.modules", {"rclpy": fake_rcl}):
            self.assertEqual(_service_ready_step(None, _t.monotonic() + 2.0, None), "unavailable")
        cli_imm = type("C", (), {"wait_for_service": lambda self, timeout_sec=0.1: False})()
        with patch("driver.robot_backend_ros2._rclpy_ctx_down", return_value=False), patch("driver.robot_backend_ros2.time.sleep") as m_sl:
            self.assertEqual(_service_ready_step(cli_imm, _t.monotonic() + 2.0, None), "")
            m_sl.assert_called_once()

    def test_ros2_battery_profile_env_isolation_and_robot_entry_validation(self):
        from battery_cal import validate_battery_profile
        from driver.robot_backend_ros2 import ros2_calibrated_fuel_pct
        from robot_profiles_helpers import build_robot_env
        from robot_tuning_env import apply_backend_meta_update
        from web.mission_helpers_ops import _valid_robot_entry
        with patch.dict(os.environ, {"NEATO_BATT_PROFILE": "liion_standard"}, clear=False):
            os.environ.pop("NEATO_ROS2_BATT_PROFILE", None)
            self.assertEqual(ros2_calibrated_fuel_pct(50.0), 50.0)
        env_raw = build_robot_env({"model": "neato_d8_d10", "robot_backend": "ros2_cmd_vel", "host": "h", "port": 9100})
        env_exp = build_robot_env({"model": "neato_d8_d10", "robot_backend": "ros2_cmd_vel", "battery_profile": "neato_d3_liion_degraded", "host": "h", "port": 9100})
        self.assertEqual((env_raw["NEATO_ROS2_BATT_PROFILE"], env_exp["NEATO_ROS2_BATT_PROFILE"]), ("raw", "neato_d3_liion_degraded"))
        self.assertEqual(validate_battery_profile(" Raw "), "raw")
        self.assertEqual(validate_battery_profile(None), "")
        with self.assertRaises(ValueError): validate_battery_profile("bad_curve")
        with self.assertRaises(ValueError): validate_battery_profile(123)
        rec = {"model": "neato_d8_d10"}
        apply_backend_meta_update(rec, {"battery_profile": "neato_d3_liion_degraded"})
        self.assertEqual(rec["battery_profile"], "neato_d3_liion_degraded")
        apply_backend_meta_update(rec, {"battery_profile": ""})
        self.assertNotIn("battery_profile", rec)
        self.assertFalse(_valid_robot_entry({"id": "   "}))
        self.assertFalse(_valid_robot_entry({"id": 123}))
        self.assertTrue(_valid_robot_entry({"id": "bot_1"}))

    def test_cancel_sequence_guards_cover_all_abort_paths_and_ros2_dock_power(self):
        import threading
        from driver.dock_controller_helpers import maybe_ros2_dock
        from driver.driver_services import DriverServicesMixin
        from driver.internal_http import _cancel_nav_resp
        from driver.path_follower import PathFollowerMixin
        from driver.robot_backend import StandardRos2Backend
        from driver.robot_backend_ros2 import abort_active_goal_on_dock, activate_locked_maneuver, bump_stop_cancel_seq, snapshot_and_cancel_goal
        ev = threading.Event()
        d = type("D", (), {
            "goal_cancel_ev": ev, "engaged": True, "auto_mode": False, "vacuum_on": False, "brush_on": False, "side_brush_on": False,
            "ctrl_lock": threading.Lock(), "busy_maneuver": None, "sock": None, "ext_pwr": 1, "vext_v": 19.0,
            "pub_ros2_cmd_vel": None, "pub_ros2_vacuum": None, "pub_ros2_brush": None, "pub_ros2_side_brush": None,
            "cancel_active_goal": lambda self: self.goal_cancel_ev.set(), "_notify_motion": lambda self: None,
        })()
        pre = snapshot_and_cancel_goal(d); seq1 = bump_stop_cancel_seq(d)
        self.assertTrue(ev.is_set()); self.assertEqual(activate_locked_maneuver(d, "dock_nav", pre), "Cancelled by stop")
        StandardRos2Backend(d).disengage(); self.assertGreater(d._stop_cancel_seq, seq1)
        seq2 = d._stop_cancel_seq; abort_active_goal_on_dock(d); self.assertGreater(d._stop_cancel_seq, seq2)
        seq3 = d._stop_cancel_seq; self.assertTrue(_cancel_nav_resp(d)["success"]); self.assertGreater(d._stop_cancel_seq, seq3)
        seq4 = d._stop_cancel_seq; PathFollowerMixin.on_goal_cmd(d, type("M", (), {"data": '{"cancel": true}'})()); self.assertGreater(d._stop_cancel_seq, seq4)
        seq5 = d._stop_cancel_seq; res = type("R", (), {"success": False, "message": ""})()
        with patch("driver.driver_services.maybe_backend_trigger", return_value=True):
            DriverServicesMixin.srv_disengage(d, None, res)
        self.assertGreater(d._stop_cancel_seq, seq5)
        called = []
        d.backend = type("B", (), {"uses_nav2_controller": True, "call_dock": lambda self: (called.append(1), (True, "ok"))[1]})()
        with patch.dict(os.environ, {"NEATO_ROS2_DOCK_SERVICE": "/dock"}), patch("driver.robot_backend_ros2.publish_ros2_motors_off"):
            self.assertTrue(maybe_ros2_dock(d, res))
        self.assertTrue(res.success); self.assertIn("Already docked", res.message); self.assertEqual(called, [])

    def test_dock_heartbeat_skips_cancel_bump_and_goal_launch_checks_cancel_seq(self):
        import threading
        from driver.path_follower import PathFollowerMixin
        from driver.robot_backend import StandardRos2Backend
        from driver.robot_backend_ros2 import bump_stop_cancel_seq, has_active_nav_goal
        from robot_profiles_helpers import robot_target_changes
        from action_msgs.msg import GoalStatus
        ev = threading.Event()
        d = type("D", (), {
            "engaged": True, "ext_pwr": 1, "charging_active": True, "busy_maneuver": None,
            "vacuum_on": False, "brush_on": False, "side_brush_on": False,
            "_follow_path_handle": None, "nav_state": "standby", "goal_cancel_ev": ev,
            "goal_lock": threading.Lock(), "wheel_drops": False, "cliff_active": False, "vext_v": 0.0,
            "_stop_cancel_seq": 0, "_goal_gen": 0, "_goal_conn_ready": lambda self: True,
            "_notify_motion": lambda self: None, "cancel_active_goal": lambda self: self.goal_cancel_ev.set(),
            "_clear_goal_events": lambda self, evs: [e.clear() for e in evs],
            "_start_goal_reject_msg": lambda self: "",
            "_finish_goal_handle": lambda self, gh, st: setattr(gh, "status", st),
            "reached_ev": threading.Event(), "bumper_ev": threading.Event(),
            "obstacle_ev": threading.Event(), "snag_ev": threading.Event(), "stalled_ev": threading.Event(),
        })()
        be = StandardRos2Backend(d); be.stop_wheels = lambda: True
        with patch("driver.robot_backend_ros2.publish_ros2_motors_off"):
            be.ingest_external_battery(type("B", (), {"percentage": 0.9, "power_supply_status": 1})())
            self.assertEqual(d._stop_cancel_seq, 0)
            d.ext_pwr = 0
            be.ingest_external_battery(type("B", (), {"percentage": 0.9, "power_supply_status": 1})())
            self.assertEqual(d._stop_cancel_seq, 1)
        d.nav_state = "navigating"; self.assertTrue(has_active_nav_goal(d))
        self.assertEqual(robot_target_changes({"battery_profile": "raw"}, {"battery_profile": "neato_d3_liion_degraded"})[0], True)
        self.assertEqual(robot_target_changes({"battery_profile": "raw"}, {"battery_profile": " RAW "})[0], False)
        pre = d._stop_cancel_seq
        with patch("driver.follow_path_helpers.read_stop_cancel_seq", side_effect=lambda drv: (bump_stop_cancel_seq(drv), pre)[1]):
            res = PathFollowerMixin.start_goal(d, 1.0, 2.0)
        self.assertFalse(res["success"]); self.assertTrue(ev.is_set())
        self.assertEqual(PathFollowerMixin.execute_path_goal(d, 1.0, 2.0, pre_stop_seq=pre), GoalStatus.STATUS_CANCELED)
        self.assertTrue(ev.is_set())
        gh = type("GH", (), {"status": None})()
        with patch("driver.follow_path_helpers.read_stop_cancel_seq", side_effect=lambda drv: (bump_stop_cancel_seq(drv), pre)[1]):
            PathFollowerMixin._run_nav_pose_locked(d, gh, 1.0, 2.0, 0.0)
        self.assertEqual(gh.status, GoalStatus.STATUS_CANCELED)

    def test_sequenced_cancel_check_dock_pre_seq_and_effective_battery_profile_sync(self):
        import threading
        from driver.dock_controller import DockControllerMixin
        from driver.follow_path_helpers import clear_goal_cancel_for_seq
        from driver.frame_events import FrameEventsMixin
        from driver.path_follower import PathFollowerMixin
        from robot_profiles_helpers import robot_target_changes
        from web.routes_robots import _sync_active_mgr_fields
        ev = threading.Event(); ev.set()
        d = type("D", (), {
            "_stop_cancel_seq": 3, "goal_cancel_ev": ev, "dock_ev": threading.Event(), "move_done_ev": threading.Event(),
            "rotate_done_ev": threading.Event(), "_notify_motion": lambda self: None, "get_logger": lambda self: type("L", (), {"info": lambda *a: None, "warning": lambda *a: None})(),
        })()
        self.assertFalse(clear_goal_cancel_for_seq(d, 3)); self.assertTrue(ev.is_set())
        self.assertTrue(clear_goal_cancel_for_seq(d, None)); self.assertFalse(ev.is_set())
        with patch("driver.path_follower.CancelResponse", type("CR", (), {"ACCEPT": 2})):
            s0 = d._stop_cancel_seq; PathFollowerMixin.cancel_nav_cb(d, None); self.assertGreater(d._stop_cancel_seq, s0)
        s1 = d._stop_cancel_seq; FrameEventsMixin._on_watchdog_ev(d); self.assertGreater(d._stop_cancel_seq, s1)
        s2 = d._stop_cancel_seq; FrameEventsMixin._wake_motion_interlock(d); self.assertGreater(d._stop_cancel_seq, s2)
        seen_seq = []
        dk = type("DK", (), {
            "engaged": True, "auto_mode": True, "sock": object(), "wheel_drops": False, "cliff_active": False,
            "ext_pwr": 0, "vext_v": 0.0, "vacuum_on": False, "brush_on": False, "side_brush_on": False,
            "goal_cancel_ev": threading.Event(), "_stop_cancel_seq": 7, "busy_maneuver": None, "dock_result": "",
            "_send_line": lambda self, _l: True, "_wait_fresh_scan": lambda self, timeout=3.0: None,
            "_measure_dock_walls": lambda self, _s: None, "_in_dock_staging": lambda self, _m: False,
            "_navigate_to_dock_staging": lambda self, pre_stop_seq=None: (seen_seq.append(pre_stop_seq), 5)[1],
            "_ensure_in_staging": DockControllerMixin._ensure_in_staging, "_run_dock_sequence": DockControllerMixin._run_dock_sequence,
        })()
        dk._ensure_in_staging = dk._ensure_in_staging.__get__(dk)
        dk._dock_stage_and_restage_err = DockControllerMixin._dock_stage_and_restage_err.__get__(dk)
        dk._run_dock_sequence = dk._run_dock_sequence.__get__(dk)
        res = type("R", (), {"success": False, "message": ""})()
        DockControllerMixin._run_dock_locked(dk, res, 7); self.assertEqual(seen_seq, [7])
        self.assertEqual(robot_target_changes({"model": "generic_round", "battery_profile": ""}, {"battery_profile": "raw"}), (False, False))
        self.assertEqual(robot_target_changes({"model": "neato_d8_d10", "robot_backend": "ros2_cmd_vel"}, {"battery_profile": "raw"}), (False, False))
        self.assertEqual(robot_target_changes({"model": "generic_round", "battery_profile": "raw"}, {"battery_profile": "neato_d3_liion_degraded"}), (True, False))
        mgr = type("M", (), {
            "_robot_target_synced": True, "robot_host": "h", "robot_port": 9100, "bridge_switch_entity": "",
            "robot_backend": "esp32_bridge", "battery_profile": "raw", "last_known_fuel_pct": 88.0, "standby_fuel_live": True,
        })()
        with patch("robot_profiles_helpers.sync_mqtt_robot_name"), patch("web.routes_robots._forward_suction_preset"):
            _sync_active_mgr_fields(mgr, None, {"id": "r1", "host": "h", "port": 9100, "robot_backend": "esp32_bridge", "battery_profile": "neato_d3_liion_degraded"})
        self.assertEqual((mgr.battery_profile, mgr.last_known_fuel_pct), ("neato_d3_liion_degraded", None))

    def test_busy_maneuver_guards_staging_cancel_error_preserve_and_battery_env(self):
        import threading
        from action_msgs.msg import GoalStatus
        from battery_cal import effective_battery_profile
        from driver.dock_controller import DockControllerMixin
        from driver.follow_path_helpers import check_and_clear_goal_cancel
        from driver.path_follower import PathFollowerMixin
        notified, finished = [], []
        ev = threading.Event()
        d = type("D", (), {
            "busy_maneuver": "dock_nav", "engaged": True, "wheel_drops": False, "cliff_active": False,
            "ext_pwr": 0, "vext_v": 0.0, "last_error": "watchdog fault", "_stop_cancel_seq": 4,
            "goal_cancel_ev": ev, "goal_lock": threading.Lock(),
            "reached_ev": threading.Event(), "bumper_ev": threading.Event(), "obstacle_ev": threading.Event(),
            "snag_ev": threading.Event(), "stalled_ev": threading.Event(),
            "_goal_conn_ready": lambda self: True, "_goal_hazard_blocked": lambda self: False,
            "_notify_motion": lambda self: notified.append(1),
            "_finish_goal_handle": lambda self, _gh, st: finished.append(st),
            "_clear_goal_events": lambda self, evs: [e.clear() for e in evs],
            "_start_goal_reject_msg": PathFollowerMixin._start_goal_reject_msg,
            "_pre_send_goal_abort": PathFollowerMixin._pre_send_goal_abort,
            "_goal_wait_aborted": PathFollowerMixin._goal_wait_aborted,
        })()
        d._start_goal_reject_msg = d._start_goal_reject_msg.__get__(d)
        d._pre_send_goal_abort = d._pre_send_goal_abort.__get__(d)
        self.assertFalse(check_and_clear_goal_cancel(d, 4))
        self.assertIn("busy", PathFollowerMixin.start_goal(d, 1.0, 2.0)["message"])
        with patch("driver.path_follower.GoalResponse", type("GR", (), {"ACCEPT": 1, "REJECT": 2})), patch("driver.path_follower.CancelResponse", type("CR", (), {"ACCEPT": 2})):
            self.assertEqual(PathFollowerMixin.goal_nav_cb(d, None), 2)
            PathFollowerMixin.cancel_nav_cb(d, None); self.assertEqual(notified, [1])
        PathFollowerMixin._run_nav_pose_locked(d, object(), 1.0, 2.0, 0.0); self.assertEqual(finished, [GoalStatus.STATUS_ABORTED])
        d.snag_ev.set(); self.assertEqual(PathFollowerMixin.execute_path_goal(d, 1.0, 2.0, pre_stop_seq=4), GoalStatus.STATUS_CANCELED)
        self.assertEqual((d.last_error, d.snag_ev.is_set()), ("watchdog fault", True))
        self.assertEqual(d._pre_send_goal_abort(pre_stop_seq=4), GoalStatus.STATUS_CANCELED)
        self.assertTrue(d._goal_wait_aborted(pre_stop_seq=4))
        ev.clear(); self.assertTrue(DockControllerMixin._staging_stop_now(d, GoalStatus.STATUS_CANCELED, 4))
        self.assertTrue(DockControllerMixin._staging_stop_now(d, GoalStatus.STATUS_ABORTED, 4))
        self.assertEqual(effective_battery_profile({"model": "neato_d8_d10", "robot_backend": "ros2_cmd_vel"}, environ={"NEATO_ROS2_BATT_PROFILE": "neato_d3_liion_degraded"}), "neato_d3_liion_degraded")

    def test_maneuver_pending_exclusion_stop_seq_and_dock_power_guards(self):
        import threading
        from action_msgs.msg import GoalStatus
        from driver.bumper_sensors import BumperSensorsMixin
        from driver.dock_controller import DockControllerMixin
        from driver.dock_controller_helpers import _dock_link_abort_reason, _undock_interlock_tripped
        from driver.driver_services import DriverServicesMixin
        from driver.follow_path_helpers import (
            activate_locked_maneuver, begin_maneuver_cancel, cancel_prev_goal_for_nav,
            dock_seq_aborted, end_maneuver_pending, release_locked_maneuver,
        )
        from driver.path_follower import PathFollowerMixin
        ev, stops, fin = threading.Event(), [], []
        clk = threading.Lock()
        d = type("D", (), {
            "engaged": True, "auto_mode": True, "sock": object(), "wheel_drops": False, "cliff_active": False,
            "ext_pwr": 0, "vext_v": 0.0, "busy_maneuver": None, "_stop_cancel_seq": 0, "ctrl_lock": clk,
            "goal_cancel_ev": ev, "goal_lock": threading.Lock(), "last_error": "", "dock_result": None,
            "goal_thread": type("T", (), {"is_alive": lambda self: True})(),
            "_goal_conn_ready": lambda self: True, "_stop_motion_for_cancel": lambda self: stops.append(1),
            "_join_other_goal_thread": lambda self: None, "cancel_active_goal": lambda self: self.goal_cancel_ev.set(),
            "_finish_goal_handle": lambda self, _gh, st: fin.append(st), "_send_line": lambda self, _l: True,
            "_goal_cancelled": BumperSensorsMixin._goal_cancelled,
            "_wait_fresh_scan": lambda self, timeout=3.0: [], "_measure_dock_walls": lambda self, _s: {},
            "_in_dock_staging": lambda self, _m: True, "_dock_alive": DockControllerMixin._dock_alive,
        })()
        d._start_goal_reject_msg = PathFollowerMixin._start_goal_reject_msg.__get__(d)
        d._goal_cancelled = d._goal_cancelled.__get__(d)
        pre = begin_maneuver_cancel(d)
        self.assertIn("maneuver", PathFollowerMixin.start_goal(d, 1.0, 2.0)["message"])
        PathFollowerMixin._run_nav_pose_locked(d, object(), 1.0, 2.0, 0.0)
        self.assertEqual((fin, stops, ev.is_set()), ([GoalStatus.STATUS_ABORTED], [], True))
        end_maneuver_pending(d)
        self.assertEqual(activate_locked_maneuver(d, "dock_backup", pre), "")
        with clk:
            self.assertEqual(cancel_prev_goal_for_nav(d, pre)[0], "busy")
        res = type("R", (), {"success": False, "message": ""})()
        with patch("driver.driver_services.maybe_backend_trigger", return_value=False), patch("driver.mapping_lifecycle_helpers.stop_active_background_tasks"):
            DriverServicesMixin.srv_stop(d, None, res)
        self.assertEqual(d.busy_maneuver, "dock_backup")
        ev.clear()
        self.assertFalse(DockControllerMixin._dock_alive(d))
        self.assertEqual(_dock_link_abort_reason(d), "CANCELLED")
        self.assertTrue(_undock_interlock_tripped(d))
        release_locked_maneuver(d)
        self.assertEqual((d.busy_maneuver, d._active_maneuver_seq), (None, None))
        d.ext_pwr = 1
        self.assertTrue(dock_seq_aborted(d, d._stop_cancel_seq))
        self.assertFalse(BumperSensorsMixin._escape_ready(d))
        self.assertEqual(DockControllerMixin._ensure_in_staging(d, d._stop_cancel_seq), "Dock staging aborted")

if __name__ == "__main__":
    unittest.main()
