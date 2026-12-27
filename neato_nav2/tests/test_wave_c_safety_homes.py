# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for Wave C: safety, standalone recharge/switch, TLS, dock geometry, and home portability."""

import math
import os
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from ros_stubs import install_ros_stubs

install_ros_stubs()

import battery_cal
import diagnostics
from driver.dock_controller import DockControllerMixin
from driver.dock_controller_helpers import dock_staging_xy, in_staging_box_ok, in_staging_pose_err
from driver.dock_geometry import estimate_side_dock_wall, measure_dock_from_scan
from driver.esp_transport import EspTransportMixin
from driver.frame_events import FrameEventsMixin
from driver.geom_utils import wrap_angle
import kinematics_calibrator as kc
import map_ray_prune as mrp
from mqtt_bridge import MqttBridge
from web.mission_helpers_ops import (
    _charger_flag_str,
    _parse_charger_kv,
    poll_charger_via_tcp,
    poll_recharge_reading,
)


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as fp:
        return fp.read()


class TestWaveCFirmwareAndGeom(unittest.TestCase):
    def test_analog_poll_faster_while_moving(self):
        src = _read_text(os.path.join(REPO_ROOT, "config", "comp", "nav2_bridge", "50_scheduler_and_wifi.h"))
        self.assertIn("is_moving ? 150u : ANALOG_IDLE_INTERVAL_MS", src)
        bundle = _read_text(os.path.join(REPO_ROOT, "config", "comp", "nav2_tcp_bridge.h"))
        self.assertIn("is_moving ? 150u : ANALOG_IDLE_INTERVAL_MS", bundle)

    def test_format_geom2_emits_cliff_and_profile_speeds(self):
        cmd = kc.format_geom2_command(kc.DEFAULT_KINEMATICS, max_lin=0.20, cliff_mm=95.5)
        self.assertIn("cliff_mm=95.5", cmd)
        self.assertIn("clean_v=0.200", cmd)
        self.assertIn("edge_v=0.090", cmd)
        cmd2 = kc.format_geom2_command(kc.DEFAULT_KINEMATICS, max_lin=0.24, clean_lin=0.19, edge_lin=0.08, cliff_mm=70.0)
        self.assertIn("clean_v=0.190", cmd2)
        self.assertIn("edge_v=0.080", cmd2)
        self.assertIn("cliff_mm=70.0", cmd2)

    def test_kinematics_paths_respect_env_data_dir(self):
        with tempfile.TemporaryDirectory() as td:
            mirror = os.path.join(td, "mirror")
            os.makedirs(mirror, exist_ok=True)
            with patch.dict(os.environ, {"NEATO_DATA_DIR": td, "NEATO_HA_MIRROR_DIR": mirror}):
                saved = kc.save_kinematics({**kc.DEFAULT_KINEMATICS, "wheel_base_m": 0.271})
                self.assertAlmostEqual(saved["wheel_base_m"], 0.271, places=4)
                self.assertTrue(os.path.isfile(os.path.join(td, "kinematics.json")))
                self.assertTrue(os.path.isfile(os.path.join(mirror, "kinematics.json")))
                loaded = kc.load_kinematics()
                self.assertAlmostEqual(loaded["wheel_base_m"], 0.271, places=4)

    def test_config_yaml_and_dockerfile_defaults(self):
        cfg = _read_text(os.path.join(REPO_ROOT, "neato_nav2", "config.yaml"))
        self.assertIn('robot_host: "neato-vacuum.local"', cfg)
        self.assertIn('bridge_switch_entity: ""', cfg)
        self.assertIn('battery_profile: "liion_standard"', cfg)
        df = _read_text(os.path.join(REPO_ROOT, "neato_nav2", "Dockerfile"))
        self.assertIn("tzdata", df)
        self.assertIn("EXPOSE 8099", df)
        self.assertIn("HEALTHCHECK", df)


class _CliffDriver(FrameEventsMixin):
    def __init__(self):
        self.events = []
        self.stamped = []
        self.published = 0
        self.last_error = ""
        self.cliff_seen = False

    def _append_hazard_pts(self, now_h: float, pts: list):
        self.events.append((now_h, pts))

    def _stamp_confirmed_obstacle_to_live_env(self, pts):
        self.stamped.append(pts)

    def _publish_bumper_cloud(self):
        self.published += 1

    def get_logger(self):
        return MagicMock()


class TestWaveCSafetyAndDock(unittest.TestCase):
    def test_stamp_cliff_hazard_uses_live_env_helpers_and_sets_error(self):
        drv = _CliffDriver()
        drv.amcl_pose = (1.0, 2.0, 0.0)
        drv._stamp_cliff_hazard("CLIFF L 95")
        self.assertTrue(drv.events)
        self.assertTrue(drv.stamped)
        self.assertEqual(drv.published, 1)
        self.assertIn("Cliff hazard", drv.last_error)

    def test_esphome_http_switch_fallback_when_no_supervisor(self):
        drv = EspTransportMixin()
        drv.sup_token = ""
        drv.bridge_switch_entity = ""
        drv.robot_host = "10.0.0.5"
        conn = MagicMock()
        with patch("http.client.HTTPConnection", return_value=conn) as m_conn:
            drv._esphome_http_switch("turn_on")
            m_conn.assert_called_once_with("10.0.0.5", 80, timeout=2.0)
            conn.request.assert_called_once_with("POST", "/switch/nav2_bridge/turn_on")
            conn.getresponse.return_value.read.assert_called_once()
            conn.close.assert_called_once()

    def test_dock_staging_rotates_with_dock_yaw(self):
        owner = SimpleNamespace(dock_staging_x=1.0, dock_staging_y=2.0, dock_staging_yaw=math.pi / 2.0, amcl_pose=[1.0, 2.05, math.pi / 2.0])
        sx, sy = dock_staging_xy(owner, ((0.10, 0.0),), 0)
        self.assertAlmostEqual(sx, 1.0, places=4)
        self.assertAlmostEqual(sy, 2.10, places=4)
        self.assertFalse(in_staging_pose_err(owner, wrap_angle))
        self.assertTrue(in_staging_box_ok(owner, {"d_back": 0.8}, wrap_angle))
        owner.amcl_pose = [1.0, 2.30, math.pi / 2.0]
        self.assertTrue(in_staging_pose_err(owner, wrap_angle))

    def test_left_side_dock_wall_detection_and_sign(self):
        ranges = [float("inf")] * 360
        for deg in range(50, 121):
            ranges[deg] = 0.50 / math.sin(math.radians(deg))
        for deg in range(155, 206):
            ranges[deg] = 0.60 / abs(math.cos(math.radians(deg)))
        fit = estimate_side_dock_wall(ranges)
        self.assertIsNotNone(fit)
        self.assertAlmostEqual(fit[0], 0.50, places=2)
        m = measure_dock_from_scan(ranges, dock_wall_target=0.50)
        self.assertIsNotNone(m)
        self.assertEqual(m["wall_side"], "left")
        ctrl = DockControllerMixin.__new__(DockControllerMixin)
        ctrl.dock_wall_side = ""
        right_err = ctrl._side_wall_err({"d_wall": 0.55, "wall_side": "right"}, True, 0.50)
        left_err = ctrl._side_wall_err({"d_wall": 0.55, "wall_side": "left"}, True, 0.50)
        self.assertGreater(right_err, 0.0)
        self.assertLess(left_err, 0.0)


class TestWaveCDiagnosticsMqttBatteryAndMap(unittest.TestCase):
    def test_diagnostics_store_default_base_dir_and_local_time(self):
        with tempfile.TemporaryDirectory() as td:
            with patch.dict(os.environ, {"NEATO_DATA_DIR": td, "NEATO_TIMEZONE": "UTC"}):
                store = diagnostics.DiagnosticsStore()
                self.assertEqual(store.base_dir, os.path.join(td, "diagnostics"))
                rec = store.latch_fault("TEST", "boom", "1.0", {}, {})
                self.assertTrue(rec.get("local_time"))
                summary = store.load_active_error()
                self.assertEqual(summary["local_time"], rec["local_time"])
                rid = store.save_run({"run_id": "r1", "outcome": "ok"})
                self.assertEqual(rid, "r1")
                self.assertTrue(store.list_runs()[0].get("local_time"))

    def test_battery_rescale_curve_endpoints(self):
        self.assertAlmostEqual(battery_cal.calibrate_battery_pct(50.0, profile="liion_standard"), 48.0, places=1)
        pct_lo = battery_cal.calibrate_battery_pct(15.0, profile="liion_standard", empty_raw=15.0, full_raw=95.0)
        pct_hi = battery_cal.calibrate_battery_pct(95.0, profile="liion_standard", empty_raw=15.0, full_raw=95.0)
        self.assertAlmostEqual(pct_lo, 0.0, places=1)
        self.assertAlmostEqual(pct_hi, 100.0, places=1)

    def test_mqtt_tls_configuration(self):
        client = MagicMock()
        MqttBridge._apply_mqtt_tls(client, {"ssl": True})
        client.tls_set.assert_called_once_with(ca_certs=None)
        client2 = MagicMock()
        with patch.dict(os.environ, {"MQTT_TLS": "true", "MQTT_CA_CERTS": "/etc/ssl/ca.pem"}):
            MqttBridge._apply_mqtt_tls(client2, {})
            client2.tls_set.assert_called_once_with(ca_certs="/etc/ssl/ca.pem")
        client3 = MagicMock()
        with patch.dict(os.environ, {"MQTT_TLS": "false", "NEATO_MQTT_TLS": ""}):
            MqttBridge._apply_mqtt_tls(client3, {})
            client3.tls_set.assert_not_called()

    def test_standalone_tcp_recharge_polling(self):
        kv = _parse_charger_kv("FuelPercent,82\nChargingActive,1\nCharger_mAH,450\n")
        self.assertEqual(kv["FuelPercent"], "82")
        self.assertEqual(_charger_flag_str("1"), "on")
        self.assertEqual(_charger_flag_str("0"), "off")
        fake_sock = MagicMock()
        fake_sock.recv.return_value = b"FuelPercent,76\nChargingActive,1\nCharger_mAH,300\x1a"
        cm = MagicMock()
        cm.__enter__.return_value = fake_sock
        cm.__exit__.return_value = False
        runner = MagicMock()
        runner.mgr.robot_host = "10.0.0.7"
        runner.mgr.robot_port = 9100
        runner.cancel_ev = threading.Event()
        with patch("socket.create_connection", return_value=cm):
            got = poll_charger_via_tcp("10.0.0.7", 9100)
            self.assertEqual(got["FuelPercent"], "76")
            with patch.dict(os.environ, {"SUPERVISOR_TOKEN": ""}):
                res = poll_recharge_reading(
                    runner, os, lambda x: float(x) if x is not None else None,
                    lambda x: str(x or "").lower(), lambda x: x,
                    MagicMock(), MagicMock(), MagicMock(),
                )
                self.assertEqual(res, (76.0, 300.0, "on"))

    def test_disk_open_is_isotropic(self):
        mask = np.zeros((25, 25), dtype=bool)
        mask[7:18, 7:18] = True
        opened = mrp._disk_open(mask, 3)
        # Disk opening rounds corners whereas box opening keeps exact corners
        self.assertFalse(bool(opened[7, 7]))
        self.assertTrue(bool(opened[12, 12]))
        # Stage B uses disk opening when visited_mask is None
        with patch.object(mrp, "_disk_open", wraps=mrp._disk_open) as m_disk:
            mrp._stage_b_horn_pass(mask, np.zeros_like(mask), 0.10, 0.3, 0.05, None)
            m_disk.assert_called_once()


if __name__ == "__main__":
    unittest.main()
