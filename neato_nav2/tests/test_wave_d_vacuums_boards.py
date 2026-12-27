# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for Wave D: ros2_cmd_vel end-to-end, ESPHome/Gen2 firmware, costmaps, and round/non-D3 geometry."""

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


class TestWaveDFirmwareAndOverlay(unittest.TestCase):
    def test_overlay_uses_framework_agnostic_on_boot_and_docs(self):
        yaml_txt = _read_text(os.path.join(REPO_ROOT, "config", "comp", "nav2_bridge.yaml"))
        self.assertNotIn("platformio_options:", yaml_txt)
        self.assertIn("on_boot:", yaml_txt)
        self.assertIn("NAV2_LDS_TAP_RX_PIN", yaml_txt)
        self.assertIn("USB_SERIAL_JTAG", yaml_txt)

    def test_bridge_headers_guards_gen2_side_brush_and_motion_cfg(self):
        hdr = _read_text(os.path.join(REPO_ROOT, "config", "comp", "nav2_bridge", "00_header_and_types.h"))
        tap = _read_text(os.path.join(REPO_ROOT, "config", "comp", "nav2_bridge", "10_lds_tap_and_transport.h"))
        uart = _read_text(os.path.join(REPO_ROOT, "config", "comp", "nav2_bridge", "20_uart_and_sensors.h"))
        mot = _read_text(os.path.join(REPO_ROOT, "config", "comp", "nav2_bridge", "35_motion_control.h"))
        sch = _read_text(os.path.join(REPO_ROOT, "config", "comp", "nav2_bridge", "50_scheduler_and_wifi.h"))
        self.assertIn("#if NAV2_LDS_TAP_RX_PIN >= 0", hdr)
        self.assertIn("#if NAV2_WIFI_ROAM_ENABLED", hdr)
        self.assertIn("NAV2_SIDE_BRUSH_ENABLED", hdr)
        self.assertIn("VERSION_CODE(2026, 3, 0)", hdr)
        self.assertIn("#if NAV2_LDS_TAP_RX_PIN < 0", tap)
        self.assertIn("ExternalVoltageInmV,", uart)
        self.assertIn("LeftDropInMM,", uart)
        self.assertIn("RightDropInMM,", uart)
        self.assertIn("SideBrush_mA,", uart)
        self.assertIn("edge_max_lin_vel_cfg", mot)
        self.assertIn("d_half_w - 0.013f", mot)
        self.assertNotIn("0.155f", mot)
        self.assertIn("max_ang_vel_cfg", mot)
        self.assertIn("ctrl_mode != MODE_DOCK_BACK || !analog_seen", sch)
        self.assertIn("VERSION_CODE(2026, 3, 0)", sch)

    def test_cap_disabled_event_updates_bridge_caps(self):
        drv = _CapDriver()
        drv._handle_meta_event("CAP_DISABLED accel")
        self.assertFalse(drv.bridge_caps["accel"])
        drv._handle_meta_event("CAP_DISABLED analog")
        self.assertFalse(drv.bridge_caps["analog"])
        drv._handle_meta_event("CAP_DISABLED unknown_cap")
        self.assertTrue(drv.bridge_caps["wall"])


class TestWaveDRos2BackendAndTelemetry(unittest.TestCase):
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


class TestWaveDKinematicsCostmapAndGeometry(unittest.TestCase):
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
        base = os.path.join(REPO_ROOT, "neato_nav2", "app", "nav2_params.yaml")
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


if __name__ == "__main__":
    unittest.main()
