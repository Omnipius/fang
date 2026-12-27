# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for Wave L fixes addressing all v9 adversarial findings."""

import math
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from driver import (  # noqa: E402
    bumper_sensors,
    bumper_sensors_helpers,
    dock_controller_helpers,
    driver_services,
    esp_transport,
    localization,
    mapping_lifecycle_helpers,
    robot_backend,
)
import kinematics_calibrator  # noqa: E402
from kinematics_calibrator_helpers import (  # noqa: E402
    format_geom2_fields,
    lds_tuple_valid,
    sync_round_preview_radius,
)
import launch_geom  # noqa: E402
import map_layers  # noqa: E402
from web import config as web_config  # noqa: E402
from web import paths as web_paths  # noqa: E402
from web import routes_floors  # noqa: E402
from web import standby_helpers  # noqa: E402


def _read_repo(rel_path: str) -> str:
    with open(os.path.join(REPO_DIR, rel_path), "r", encoding="utf-8") as fp:
        return fp.read()


class TestWaveLFirmware(unittest.TestCase):
    def test_firmware_side_brush_round_clearance_and_rotated_edge_frame(self):
        proto = _read_repo("config/comp/nav2_bridge/40_tcp_protocol.h")
        self.assertIn('memcmp(p, "side_brush", 10) == 0', proto)
        clr = _read_repo("config/comp/nav2_bridge/30_path_and_clearance.h")
        self.assertIn("fmaxf(d_front_x, fmaxf(d_half_w, d_rear_r))", clr)
        sens = _read_repo("config/comp/nav2_bridge/20_uart_and_sensors.h")
        self.assertIn("ry_w = -side_s * (py_w + laser_y_offset);", sens)
        self.assertIn("ry_pt = -side_s * (py + laser_y_offset);", sens)
        self.assertIn("lds_edge_fit_ry_zero + lds_edge_fit_slope * px", sens)


class TestWaveLVacuumPortability(unittest.TestCase):
    def test_resample_scan_ray_handles_minus_pi_and_cw_scans(self):
        ccw = [1.0 + i * 0.01 for i in range(360)]
        inc = math.radians(1.0)
        v_0 = robot_backend._resample_scan_ray(ccw, -math.pi, inc, 0, 0.1, 10.0)
        v_270 = robot_backend._resample_scan_ray(ccw, -math.pi, inc, 270, 0.1, 10.0)
        self.assertAlmostEqual(v_0, ccw[180], places=5)
        self.assertAlmostEqual(v_270, ccw[90], places=5)
        cw = [2.0 + i * 0.01 for i in range(360)]
        v_cw90 = robot_backend._resample_scan_ray(cw, 0.0, -inc, 90, 0.1, 10.0)
        self.assertAlmostEqual(v_cw90, cw[270], places=5)
        partial = [1.5] * 180
        self.assertEqual(robot_backend._resample_scan_ray(partial, 0.0, inc, 250, 0.1, 10.0), float("inf"))

    def test_geom2_side_brush_and_esp_transport_caps(self):
        nk = {"wheel_base_m": 0.25, "d_front_x": 0.16, "d_half_w": 0.16, "d_rear_r": 0.16, "laser_x_offset": -0.05, "laser_y_offset": 0.0, "wall_sensor_zero_mm": 0.0}
        self.assertIn("side_brush=1", format_geom2_fields(nk, 0.24, 0.75, 0.1, 6.0, side_brush=True))
        drv = esp_transport.EspTransportMixin.__new__(esp_transport.EspTransportMixin)
        drv.kinematics = dict(kinematics_calibrator.DEFAULT_KINEMATICS)
        drv.side_brush_enabled = True
        drv.bridge_caps = {"proto": 2, "side_brush": False}
        drv._handshake_cmd = MagicMock(return_value="#ACK GEOM2")
        drv._send_geom2_or_legacy(drv.bridge_caps)
        self.assertTrue(drv.bridge_caps["side_brush"])
        self.assertIn("side_brush=1", drv._handshake_cmd.call_args.args[0])

    def test_round_manual_calibrator_syncs_radius(self):
        saved = dict(kinematics_calibrator.DEFAULT_KINEMATICS, chassis_shape="round", chassis_radius_m=0.168, d_front_x=0.168, d_half_w=0.168, d_rear_r=0.168)
        cand = dict(saved, d_half_w=0.145)
        sync_round_preview_radius(cand, saved)
        self.assertEqual(cand["chassis_radius_m"], 0.145)
        self.assertEqual(cand["d_front_x"], 0.145)
        self.assertEqual(cand["d_rear_r"], 0.145)

    def test_escape_sector_vals_and_lds_tuple_valid_respect_custom_bounds(self):
        rng = [float("inf")] * 360
        for d in range(-10, 11):
            rng[d % 360] = 8.5
        lo, p20 = bumper_sensors_helpers.scan_sector_vals(rng, 0, lds_min_m=0.08, lds_max_m=10.0)
        self.assertAlmostEqual(lo, 8.5, places=3)
        self.assertAlmostEqual(p20, 8.5, places=3)
        s_min, _ = bumper_sensors.BumperSensorsMixin._scan_sector_stats(rng, 0.08, 10.0)
        self.assertAlmostEqual(s_min[0], 8.5, places=3)
        with patch.dict(os.environ, {"NEATO_LDS_MIN_RANGE_M": "0.08", "NEATO_LDS_MAX_RANGE_M": "10.0"}, clear=False):
            self.assertTrue(lds_tuple_valid(0, 100))
            self.assertTrue(lds_tuple_valid(0, 9000))
            self.assertFalse(lds_tuple_valid(0, 11000))

    def test_try_back_for_spin_includes_laser_x_offset(self):
        loc = localization.LocalizationMixin.__new__(localization.LocalizationMixin)
        loc.kinematics = {"d_rear_r": 0.16, "laser_x_offset": 0.04}
        loc.get_logger = MagicMock()
        loc._clear_costmaps = MagicMock()
        with patch.object(loc, "_rear_spin_clear", return_value=False, create=True) as mock_clr:
            loc._try_back_for_spin()
        self.assertAlmostEqual(mock_clr.call_args.args[2], 0.295, places=4)

    def test_ros2_cmd_vel_dock_and_undock_report_unsupported(self):
        owner = types.SimpleNamespace(backend=types.SimpleNamespace(uses_nav2_controller=True), engaged=True, auto_mode=True, sock=None)
        res = types.SimpleNamespace(success=True, message="")
        self.assertTrue(dock_controller_helpers.dock_abort_if_unengaged(owner, res))
        self.assertIn("ros2_cmd_vel", res.message)
        drv = driver_services.DriverServicesMixin.__new__(driver_services.DriverServicesMixin)
        drv.backend = owner.backend
        drv.engaged, drv.auto_mode, drv.sock = True, True, None
        drv.srv_undock(None, res)
        self.assertFalse(res.success)
        self.assertIn("ros2_cmd_vel", res.message)


class TestWaveLHomePortability(unittest.TestCase):
    def test_standby_env_key_charging_binary(self):
        with patch.dict(os.environ, {"NEATO_ENTITY_CHARGING_BINARY": "binary_sensor.vac_chg"}, clear=True):
            self.assertTrue(standby_helpers._has_ha_standby_target(""))

    def test_mirror_prune_includes_live_plan_and_delta(self):
        run_sh = _read_repo("neato_nav2/run.sh")
        for name in ("map_live_plan.pgm", "map_live_plan.yaml", "live_env_delta.npy"):
            self.assertIn(name, web_paths._MIRROR_OPTIONAL_PRUNE)
            self.assertIn(name, run_sh)

    def test_activate_floor_rollback_preserves_in_memory_mgr(self):
        old_meta, old_zm = {"floor": "a"}, MagicMock()
        mgr = types.SimpleNamespace(meta=old_meta, zones_mgr=old_zm, stack_mode="standby", docking_active=False, calib_active=False)
        mission = MagicMock()
        mission.get_status.return_value = {"state": "idle"}
        with patch.object(routes_floors, "_floor_switch_busy", return_value=False), \
             patch.object(routes_floors, "_floor_exists", return_value=True), \
             patch.object(routes_floors, "get_active_floor_id", return_value="a"), \
             patch.object(routes_floors, "activate_floor", return_value={"active_floor": "b"}), \
             patch.object(routes_floors, "_load_floor_meta", return_value=({"has_real_map": True}, False)), \
             patch.object(routes_floors, "ZonesManager") as mock_zm_cls, \
             patch.object(routes_floors, "_rollback_active_floor") as mock_rb:
            mock_zm_cls.return_value.get_all.return_value = {"cleaning_zones": [{"id": "z1"}]}
            mock_zm_cls.return_value.compile_keepout_mask.side_effect = RuntimeError("corrupt map")
            _body, status = routes_floors.activate_floor_sync(mgr, mission, "b")
        self.assertEqual(status, 500)
        self.assertIs(mgr.meta, old_meta)
        self.assertIs(mgr.zones_mgr, old_zm)
        mock_rb.assert_called_once_with("a")

    def test_publish_laser_tf_suction_preset_and_max_ang(self):
        with patch.dict(os.environ, {"NEATO_PUBLISH_LASER_TF": "false", "NEATO_SUCTION_PRESET": "turbo", "NEATO_MAX_ANG": "0.35"}, clear=False):
            self.assertFalse(launch_geom.publish_laser_tf_enabled())
            self.assertEqual(web_config.default_suction_preset(), "turbo")
            out = launch_geom._apply_vel_overrides("desired_linear_vel: 0.24\nrotate_to_heading_angular_vel: 0.75\n")
            self.assertIn("rotate_to_heading_angular_vel: 0.35", out)
        mapping_src = _read_repo("neato_nav2/app/mapping_launch.py")
        self.assertIn("publish_laser_tf_enabled()", mapping_src)

    def test_non_default_floor_mirror_available_when_only_parent_exists(self):
        with tempfile.TemporaryDirectory() as td:
            mirror_base = os.path.join(td, "neato_nav2")
            floor_mir = os.path.join(mirror_base, "upstairs")
            with patch.dict(os.environ, {"NEATO_HA_MIRROR_DIR": mirror_base}, clear=False):
                ok, base = web_paths.ha_mirror_root_available()
                self.assertTrue(ok)
                self.assertEqual(base, mirror_base)
                self.assertTrue(map_layers._ensure_mirror_subdir(floor_mir))
                self.assertTrue(os.path.isdir(floor_mir))
                with patch.object(web_paths, "active_paths", return_value={"maps_dir": td}), \
                     patch.object(web_paths, "ha_floor_mirror_dir", return_value=floor_mir):
                    self.assertIn(floor_mir, mapping_lifecycle_helpers.save_mapping_targets())


if __name__ == "__main__":
    unittest.main()
