# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for YAML separators and rear rotation clearance."""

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
import kinematic_sim as ks
import kinematics_calibrator as kc
import kinematics_calibrator_helpers as kch
import launch_geom as lg
import local_replan as lr
import map_yaml
from map_yaml_helpers import _format_yaml_image, _replace_image_lines, _unescape_double
from driver import auto_calibrator as ac
from driver import auto_calibrator_helpers as ach
from driver.bumper_sensors import BumperSensorsMixin
from driver.corner_rotate import CornerRotateMixin
from driver.dock_controller import DockControllerMixin
from driver.localization import LocalizationMixin
from driver.motion_primitives import MotionPrimitivesMixin
from driver.robot_backend import _resample_laser_scan
from driver.slam_2cm_feed import _side_ray_info
from driver.stripe_path import StripePathMixin
from planner.edge_planner import _expand_kinematic_edge_waypoints
from planner.plan_builder import _resolve_chassis_dims
from web import routes_floors as rf
from web import routes_map_helpers as rmh
from web import routes_zones as rz
from web.nav2_manager import Nav2Manager
from zones_manager import ZonesManager

class _FakeReq:
    def __init__(self, raw: bytes, match_info=None):
        self._raw = raw
        self.match_info = match_info or {"id": "z1"}

    async def read(self):
        return self._raw

    async def json(self):
        return json.loads(self._raw.decode("utf-8"))

class TestYamlSeparatorsAndRearRotation(unittest.TestCase):
    def test_yaml_line_separators_json_flow_unicode_ws_and_inline_block(self):
        for bad_name in ("map #1\u2028bar.pgm", "map #1\x85bar.pgm", "map\x0b.pgm", "map\xa0#1.pgm", "map.pgm:", "..."):
            with tempfile.TemporaryDirectory() as td:
                yp = os.path.join(td, "map.yaml")
                with open(yp, "w", encoding="utf-8", newline="") as fp:
                    fp.write(f"image: {_format_yaml_image(bad_name)}\nresolution: 0.02\n")
                self.assertEqual(map_yaml.parse_map_yaml(yp)["image"], bad_name)
        self.assertEqual(_unescape_double(r"caf\xe9.pgm"), "café.pgm")
        with tempfile.TemporaryDirectory() as td:
            yp = os.path.join(td, "map.yaml")
            for txt, want in (
                ('{"image":"map #1.pgm","origin":[1.0,2.0,0.0]}', "map #1.pgm"),
                ('{"image":"a,b} #x.pgm","resolution":0.02}', "a,b} #x.pgm"),
                ('{image:1: bad.pgm, resolution: 0.02}', "map.pgm"),
            ):
                with open(yp, "w", encoding="utf-8") as fp:
                    fp.write(txt)
                self.assertEqual(map_yaml.parse_map_yaml(yp)["image"], want)
        seq = ["--- origin:", "      - 1.0", "      - 2.0", "    resolution: 0.02"]
        self.assertEqual(_replace_image_lines(seq, "map.pgm"), ["--- origin:", "      - 1.0", "      - 2.0", "    image: map.pgm", "    resolution: 0.02"])
        sc = ["--- note: |", "      hello", "      image: not_a_key", "    resolution: 0.02"]
        self.assertEqual(_replace_image_lines(sc, "map.pgm"), ["--- note: |", "      hello", "      image: not_a_key", "    image: map.pgm", "    resolution: 0.02"])

    def test_bool_opt_zones_manager_floors_and_nav2_exited(self):
        self.assertTrue(rmh.parse_bool_opt({"vacuum": None}, "vacuum", True))
        with self.assertRaises(ValueError):
            rmh.parse_bool_opt({"vacuum": "flase"}, "vacuum", False)
        self.assertFalse(rmh.parse_bool_opt({"vacuum": "0.0"}, "vacuum", True))
        with tempfile.TemporaryDirectory() as td:
            zm = ZonesManager(path=os.path.join(td, "zones.json"))
            ko = zm.upsert_keepout({"name": "K", "enabled": "false", "polygon": [[0, 0], [1, 0], [1, 1]]})
            self.assertFalse(ko["enabled"])
            self.assertTrue(zm.toggle_keepout(ko["id"], "true")["enabled"])
            self.assertFalse(zm.toggle_keepout(ko["id"], "false")["enabled"])
            with self.assertRaises(TypeError):
                zm.upsert_keepout({"name": 123, "polygon": [[0, 0], [1, 0], [1, 1]]})
            with self.assertRaises(TypeError):
                zm.rename_room("r1", 123)
            self.assertEqual(asyncio.run(rz._h_brush_off_upsert(SimpleNamespace(zones_mgr=zm), _FakeReq(b'{"name":123}'))).status, 400)
        self.assertEqual(asyncio.run(rf._h_create_floor(MagicMock(), _FakeReq(b"{bad"))).status, 400)
        self.assertEqual(asyncio.run(rf._h_rename_floor(MagicMock(), _FakeReq(b"[]"))).status, 400)
        mgr = Nav2Manager.__new__(Nav2Manager)
        mgr.stop_stack = MagicMock()
        mgr._stop_on_timeout("exited")
        mgr.stop_stack.assert_called_once()

class TestYamlSeparatorsAndRearRotationVacuum(unittest.TestCase):
    def test_short_scans_rear_rot_arc_dock_scaling_and_backend_none(self):
        loc = LocalizationMixin()
        loc.last_ranges = [1.0] * 5
        self.assertFalse(loc._rear_spin_clear(0.16, 5.0, 0.2))
        sp = StripePathMixin()
        sp.last_ranges = [1.0] * 5
        self.assertEqual(sp._recovery_front_min(), 9.9)
        cr = CornerRotateMixin()
        cr.last_ranges = [1.0] * 5
        self.assertEqual(cr._rear_arc_ranges(), [])
        self.assertEqual(cr._rear_vals_min([1.0] * 5, 0.16, 5.0), 0.0)
        bs = BumperSensorsMixin()
        bs.lds_min_range_m = 0.16
        rng = [2.0] * 360
        for d in range(173, 177):
            rng[d] = 0.895
        self.assertTrue(bs._rotation_arc_hits(rng, 0.40, 0.0, 0.10, 0.25, -0.25, -0.4))
        dc = DockControllerMixin()
        dc.kinematics = {"chassis_shape": "round", "chassis_radius_m": 0.28}
        dc.lds_min_range_m = 0.16
        dc.dock_rear_angle_deg = 180.0
        r_dock = [0.45] * 360
        for d in range(155, 206):
            r_dock[d] = 0.30
        dc.last_ranges = r_dock
        self.assertFalse(dc._rear_tight_fwd_open())
        r_open = [0.60] * 360
        for d in range(155, 206):
            r_open[d] = 0.30
        dc.last_ranges = r_open
        self.assertTrue(dc._rear_tight_fwd_open())
        msg = SimpleNamespace(ranges=[1.0] * 10, angle_increment=None, angle_min=0.0)
        self.assertEqual(_resample_laser_scan(msg, 0.16, 5.0)[1], 0)

    def test_bounds_wall_sensor_launch_section_and_clearance(self):
        self.assertEqual(ac._PARAM_BOUNDS["d_half_w"], kch._KIN_FLOAT_BOUNDS["d_half_w"])
        self.assertEqual(ac._PARAM_BOUNDS["laser_x_offset"], (-0.50, 0.50))
        with patch.dict(os.environ, {"NEATO_LDS_MIN_RANGE_M": "0.80", "NEATO_LDS_MAX_RANGE_M": "20.0"}):
            self.assertEqual(kch._env_lds_mm_bounds(), (800, 20000))
        self.assertEqual(_side_ray_info({"wall_sensor": None}), ("right", 270))
        self.assertEqual(_resolve_chassis_dims({"d_front_x": None}, 0.165)[3], cg.DEFAULT_D_FRONT_X)
        yaml_txt = "map_server:\n  ros__parameters:\n    foo: 1\nother:\n  ros__parameters:\n    yaml_filename: \"/keep.yaml\"\n"
        out = lg._replace_section_yaml_filename(yaml_txt, "map_server", '/tmp/a"b.yaml')
        self.assertIn('"/keep.yaml"', out)
        with patch.dict(os.environ, {"NEATO_CHASSIS_SHAPE": "round"}):
            os.environ.pop("NEATO_LASER_X_OFFSET", None)
            os.environ.pop("NEATO_LASER_Y_OFFSET", None)
            nk = kch.sync_derived_turret_dims({"chassis_shape": "D-SHAPE_TYPO", "d_front_x": 0.15, "d_half_w": 0.16, "d_rear_r": 0.18, "chassis_radius_m": 0.16, "laser_x_offset": 0.0, "laser_y_offset": 0.0}, {"chassis_shape": "D-SHAPE_TYPO"})
            self.assertEqual(nk["laser_x_offset"], -0.0929)
        self.assertTrue(math.isfinite(cg.chassis_point_clearance(-0.5, 0.0, 0.15, float("nan"), 0.0)))
        misc = {}
        ach._assign_misc_kin(misc, "lds_is_cw", "false")
        self.assertFalse(misc["lds_is_cw"])
        self.assertEqual(ks._KinematicRunner.__init__.__code__.co_varnames[0], "self")
        self.assertIsNotNone(lr.build_local_roi_masks)
        self.assertIsNotNone(_expand_kinematic_edge_waypoints)

if __name__ == "__main__":
    unittest.main()
