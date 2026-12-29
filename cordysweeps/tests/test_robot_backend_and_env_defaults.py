# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for per-robot backend selection, env shape defaults, and upfront ros2_cmd_vel guards."""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ros_stubs import install_ros_stubs

install_ros_stubs()

import robot_profiles as rp
import robot_profiles_helpers as rph
import robot_tuning_env as rte
from driver.mapping_lifecycle_helpers import dry_run_mapping_status
from kinematics_calibrator import KinematicsCalibrator
from kinematics_calibrator_helpers import apply_env_kinematics_defaults
from web import routes_control_helpers as rch
from web import standby_helpers as sh
from web.mapping_mixin import MappingManagerMixin


class RobotBackendAndEnvDefaultsTests(unittest.TestCase):
    def test_gen2_bridge_forces_zero_stop_dist(self):
        self.assertEqual(KinematicsCalibrator._resolve_stop_dist(2, 3), 0)
        self.assertEqual(KinematicsCalibrator._resolve_stop_dist(3, 3), 3)
        self.assertEqual(KinematicsCalibrator._resolve_stop_dist(3, None), 1)

    def test_ros2_cmd_vel_blocks_mapping_and_autocal_upfront(self):
        mgr = object.__new__(MappingManagerMixin)
        mgr.is_running = MagicMock(return_value=True)
        mgr.stop_stack = MagicMock()
        mgr._spawn_stack_if_idle = MagicMock()
        with patch("web.standby_helpers._is_ros2_cmd_vel_backend", return_value=True):
            res = mgr.start_mapping(mode="manual")
            self.assertFalse(res["success"])
            mgr.stop_stack.assert_not_called()
            mgr._spawn_stack_if_idle.assert_not_called()
            cal_res = rch._do_auto_cal_start_locked(mgr, None, None)
            self.assertFalse(cal_res["success"])
            self.assertEqual(cal_res["_status"], 409)
        dry = dry_run_mapping_status(SimpleNamespace(uses_nav2_controller=True, is_slam_active=lambda: True))
        self.assertFalse(dry["success"])
        self.assertFalse(dry["slam_active"])
        dry_ok = dry_run_mapping_status(SimpleNamespace(uses_nav2_controller=False, is_slam_active=lambda: True))
        self.assertTrue(dry_ok["success"])

    def test_env_round_shape_defaults_and_run_sh_d3_guards(self):
        k_round = {"chassis_shape": "d_shape", "wheel_base_m": 0.2555, "wall_sensor": "right", "brush_width_m": 0.28, "blind_sectors_deg": [[248, 258]]}
        with patch.dict(os.environ, {"NEATO_CHASSIS_SHAPE": "round"}, clear=False):
            apply_env_kinematics_defaults(k_round)
        self.assertEqual((k_round["wall_sensor"], k_round["wheel_base_m"], k_round["chassis_radius_m"]), ("none", 0.235, 0.175))
        self.assertEqual((k_round["brush_width_m"], k_round["brush_offset_x_m"], k_round["blind_sectors_deg"]), (0.17, 0.02, []))
        with open(os.path.join(os.path.dirname(__file__), "..", "run.sh"), encoding="utf-8") as f:
            run_sh = f.read()
        self.assertIn('if [ -z "${_CS_NORM}" ] || [ "${_CS_NORM}" = "d_shape" ]; then', run_sh)
        self.assertIn("(.wheel_base_m | tonumber) != 0.255", run_sh)
        self.assertIn("(.chassis_radius_m | tonumber) != 0.168", run_sh)
        self.assertIn("(.brush_offset_x_m | tonumber) != 0.105", run_sh)
        self.assertIn("(.brush_width_m | tonumber) != 0.28", run_sh)
        self.assertIn('(.wall_sensor | tostring | ascii_downcase) != "right"', run_sh)

    def test_per_robot_backend_validation_env_and_active_lookup(self):
        with tempfile.TemporaryDirectory() as tmp:
            r_d8 = rp.create_robot({"name": "D8 Bot", "model": "neato_d8_d10"}, data_dir=tmp)
            self.assertEqual(r_d8["robot_backend"], "ros2_cmd_vel")
            r_d3 = rp.create_robot({"name": "D3 Bot", "model": "neato_d3_d7", "robot_backend": "fang_esp32"}, data_dir=tmp)
            self.assertEqual(r_d3["robot_backend"], "esp32_bridge")
            self.assertEqual(rph.build_robot_env(r_d8)["NEATO_ROBOT_BACKEND"], "ros2_cmd_vel")
            self.assertEqual(rph.robot_target_changes(r_d3, {"robot_backend": "ros2_cmd_vel"}), (True, False))
            with self.assertRaises(ValueError):
                rte.validate_robot_backend("invalid_backend")
            with self.assertRaises(ValueError):
                rte.validate_robot_backend(123)
            self.assertEqual(rte.validate_robot_backend(""), "esp32_bridge")
            rp.activate_robot(r_d8["id"], data_dir=tmp, persist_kin=False)
            with patch.dict(os.environ, {"NEATO_ROBOT_BACKEND": "esp32_bridge"}, clear=False):
                self.assertEqual(rte.active_robot_backend(data_dir=tmp), "ros2_cmd_vel")
            updated = rp.update_robot(r_d8["id"], {"model": "neato_d3_d7"}, data_dir=tmp)
            self.assertEqual(updated["robot_backend"], "esp32_bridge")
            re_d8 = rp.update_robot(r_d8["id"], {"model": "neato_d8_d10"}, data_dir=tmp)
            self.assertEqual(re_d8["robot_backend"], "ros2_cmd_vel")
            with patch("robot_tuning_env.active_robot_backend", return_value="ros2_cmd_vel"):
                self.assertTrue(sh._is_ros2_cmd_vel_backend())


if __name__ == "__main__":
    unittest.main()
