# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for kinematics type coercion and YAML quoting."""

import asyncio
import json
import math
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import chassis_geom as cg
import kinematics_calibrator as kc
import kinematics_calibrator_helpers as kch
import launch_geom as lg
import map_yaml
from map_yaml_helpers import _format_yaml_image, _replace_image_lines, _unescape_double
from driver import auto_calibrator as ac
from driver import auto_calibrator_helpers as ach
from driver.bumper_sensors import BumperSensorsMixin
from driver.bumper_sensors_helpers import scan_sector_vals
from driver.dock_geometry import _contact_offsets
from driver.live_env_scan_helpers import ir_wall_xy_for_kin, wall_sensor_ray_idx
from driver.motion_primitives import MotionPrimitivesMixin
from driver.odometry_tf import OdometryTfMixin
from driver.robot_backend import _resample_laser_scan
from web import routes_map_helpers as rmh
from web import routes_zones as rz
from web.nav2_manager import Nav2Manager

class _FakeReq:
    def __init__(self, raw: bytes, match_info=None):
        self._raw = raw
        self.match_info = match_info or {"id": "z1"}

    async def read(self):
        return self._raw

    async def json(self):
        return json.loads(self._raw.decode("utf-8"))

class TestKinematicsCoercionAndYamlQuotingVacuum(unittest.TestCase):
    def test_launch_geom_inflation_lds_vel_and_dshape_footprint(self):
        txt = "inflation_radius: 0.20\ndesired_linear_vel: 0.2\nrotate_to_heading_angular_vel: 0.7\n"
        out = lg._apply_nav2_overrides(txt, {"chassis_shape": " round ", "chassis_radius_m": True, "d_half_w": 0.168}, 0.16, 5.0)
        self.assertIn("inflation_radius: 0.195", out)
        with patch.dict(os.environ, {"NEATO_MAX_LIN": "inf", "NEATO_MAX_ANG": "99", "NEATO_LDS_MIN_RANGE_M": "0.80", "NEATO_LDS_MAX_RANGE_M": "0.50"}):
            self.assertEqual(lg._resolve_lds_bounds(None, None), (0.8, 1.3))
            v_out = lg._apply_vel_overrides(txt)
            self.assertIn("desired_linear_vel: 0.2", v_out)
            self.assertIn("rotate_to_heading_angular_vel: 3.00", v_out)
        fp = lg._d_shape_footprint(0.15, 0.12, 0.30)
        self.assertLessEqual(max(abs(p[1]) for p in fp), 0.1201)

    def test_kinematics_coercion_env_bounds_and_dshape_restore(self):
        bad = {"chassis_shape": "round", "chassis_radius_m": float("nan"), "laser_x_offset": True, "laser_y_offset": float("inf"), "wheel_base_m": "nan", "lds_is_cw": "false"}
        nk = kc._normalize_kinematics(bad)
        self.assertTrue(math.isfinite(nk["chassis_radius_m"]))
        self.assertEqual(nk["laser_x_offset"], 0.0)
        self.assertEqual(nk["laser_y_offset"], 0.0)
        self.assertFalse(nk["lds_is_cw"])
        self.assertNotIn("nan", kc.format_geom_command(nk).lower())
        with patch.dict(os.environ, {"NEATO_LDS_MIN_RANGE_M": "nan", "NEATO_LDS_MAX_RANGE_M": "nan"}):
            self.assertEqual(kch._env_lds_mm_bounds(), (140, 5000))
        self.assertGreaterEqual(kch.wall_lds_mm_window(550.0, 0.60)[1], 750.0)
        with tempfile.TemporaryDirectory() as td:
            kp = os.path.join(td, "kin.json")
            with open(kp, "w", encoding="utf-8") as f:
                json.dump({"chassis_shape": "d_shape", "d_front_x": 0.1525}, f)
            with patch.dict(os.environ, {"NEATO_CHASSIS_SHAPE": "round"}):
                os.environ.pop("NEATO_LASER_X_OFFSET", None)
                os.environ.pop("NEATO_LASER_Y_OFFSET", None)
                got = kc.load_kinematics(kp)
                self.assertEqual((got["laser_x_offset"], got["laser_y_offset"]), (-0.0929, -0.0007))

    def test_wall_sensor_consistency_and_clearance_and_cal_guards(self):
        self.assertEqual(cg.normalize_wall_sensor({"wall_sensor": None}), "right")
        self.assertEqual(kch._wall_side_code("bogus"), -1)
        self.assertEqual(wall_sensor_ray_idx({"wall_sensor": None}), 270)
        self.assertAlmostEqual(ir_wall_xy_for_kin({"chassis_shape": "round", "chassis_radius_m": 0.25}, 0, 0, 0)[1], -0.25, places=4)
        self.assertEqual(cg.chassis_point_clearance(float("nan"), 0.0, 0.15, 0.16, 0.0), float("inf"))
        self.assertIsNone(ac._validated_bound_value("wall_sensor_zero_mm", True))
        out = {}
        ach.assign_validated_kin(out, "rms_residual_mm", float("nan"), ac._PARAM_BOUNDS, ac._validated_bound_value)
        self.assertNotIn("rms_residual_mm", out)
        cand = {"chassis_shape": "round", "chassis_radius_m": float("nan"), "d_front_x": 0.168, "d_half_w": 0.168, "d_rear_r": 0.168}
        ach.sync_round_radius(cand, {"chassis_shape": "round", "chassis_radius_m": 0.18, "d_front_x": 0.168, "d_half_w": 0.168, "d_rear_r": 0.168})
        self.assertEqual(cand["chassis_radius_m"], 0.18)
        fit = MagicMock()
        ach.apply_right_wall_ir(None, 0.20, 50.0, {"RSIDE": True}, {"wall_sensor": "none"}, MagicMock(), fit, lambda r: [], lambda *a: None)
        fit.assert_not_called()

    def test_backend_nan_short_scans_dock_offsets_and_large_rot_arc(self):
        msg = SimpleNamespace(ranges=[1.0] * 10, angle_increment=float("nan"), angle_min=0.0)
        self.assertEqual(_resample_laser_scan(msg, 0.16, 5.0)[1], 0)
        self.assertEqual(_contact_offsets(True), (0.068, 0.155))
        self.assertEqual(_contact_offsets(float("nan")), (0.068, 0.155))
        self.assertEqual(scan_sector_vals([1.0] * 5, 0), (0.0, 0.0))
        mp = MotionPrimitivesMixin()
        mp.last_ranges = [1.0] * 5
        self.assertEqual(mp._front_min_lidar(), 9.9)
        od = OdometryTfMixin()
        od._last_scan_odom = (0.0, 0.0, 0.0)
        od.mode = "nav"
        od.last_ranges = [1.0] * 10
        od._laser_offset = lambda: (0.0, 0.0)
        od._reproject_last_scan(0, 0, 0, 0, 0, 0)
        self.assertEqual(od.latest_scan_xy, [])
        bs = BumperSensorsMixin()
        self.assertEqual(bs._ray_rot_arc_hit(0.73, 30, -0.25, 0.0, 0.40, 0.40, 0.0, [(1.0, 0.0)], hi_m=0.70), 0)
        self.assertEqual(bs._ray_rot_arc_hit(0.73, 30, -0.25, 0.0, 0.40, 0.40, 0.0, [(1.0, 0.0)], hi_m=0.90), 1)
        bs.lds_min_range_m = 0.16
        bs._ray_hits_rotation_arc = lambda *a, **k: True
        self.assertTrue(bs._rotation_arc_hits([0.73] * 360, -0.25, 0.0, 0.40, 0.40, 0.0, 0.5))

class TestKinematicsCoercionAndYamlQuoting(unittest.TestCase):
    def test_yaml_quoting_unicode_controls_spaces_and_colon_scalar(self):
        self.assertEqual(_format_yaml_image("? map.pgm"), '"? map.pgm"')
        self.assertEqual(_format_yaml_image("café #1.pgm"), '"café #1.pgm"')
        self.assertEqual(_unescape_double(r"caf\u00e9 #1.pgm"), "café #1.pgm")
        self.assertEqual(_unescape_double(r"a\tb\nc"), "a\tb\nc")
        self.assertEqual(_replace_image_lines(['image: "map #1.pgm"', "resolution: 0.02"], "map #1.pgm")[0], 'image: "map #1.pgm"')
        with tempfile.TemporaryDirectory() as td:
            yp = os.path.join(td, "map.yaml")
            pp = os.path.join(td, "map #1.pgm")
            with open(pp, "wb") as f:
                f.write(b"P5\n2 2\n255\n\xfe\xfe\xfe\xfe")
            with open(yp, "w", encoding="utf-8") as f:
                f.write('image: "map #1.pgm"\nmode: trinary\nresolution: 0.05\norigin: [0,0,0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n')
            self.assertFalse(map_yaml._sync_yaml_image_if_needed(pp, yp))
            self.assertEqual(map_yaml.parse_map_yaml(yp)["image"], "map #1.pgm")
            with open(yp, "w", encoding="utf-8") as f:
                f.write('image: " lead.pgm"\nresolution: 0.05\n')
            self.assertEqual(map_yaml.parse_map_yaml(yp)["image"], " lead.pgm")
            with open(yp, "w", encoding="utf-8") as f:
                f.write('{note: a:"b, image: real.pgm, resolution: 0.02}')
            self.assertEqual(map_yaml.parse_map_yaml(yp)["image"], "real.pgm")

    def test_engage_keep_stack_bool_opt_and_strict_zone_upserts(self):
        mgr = Nav2Manager.__new__(Nav2Manager)
        mgr.logger = MagicMock()
        mgr.stop_stack = MagicMock()
        mgr._wait_driver_ready = MagicMock(return_value=(False, "timeout"))
        with patch("web.nav2_manager_helpers.prepare_or_hot_nav", return_value=(None, None)):
            res = mgr.ensure_started(timeout_s=1.0, allow_remap=True, keep_stack_on_fail=True)
        self.assertFalse(res["success"])
        mgr.stop_stack.assert_not_called()
        self.assertFalse(rmh.parse_bool_opt({"auto_save": "false"}, "auto_save", True))
        self.assertTrue(rmh.parse_bool_opt({"auto_save": "true"}, "auto_save", False))
        zm = MagicMock()
        for fn in (rz._h_brush_off_upsert, rz._h_keepout_upsert, rz._h_cleaning_upsert, rz._h_dividers_add, rz._h_room_rename):
            self.assertEqual(asyncio.run(fn(zm, _FakeReq(b"{bad"))).status, 400)
            self.assertEqual(asyncio.run(fn(zm, _FakeReq(b"[]"))).status, 400)

if __name__ == "__main__":
    unittest.main()
