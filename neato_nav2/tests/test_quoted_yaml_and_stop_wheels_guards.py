# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for quoted YAML scalars and wheel-stop safety guards."""

import math
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

_APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

if "aiohttp" not in sys.modules:
    aio = types.ModuleType("aiohttp")
    aw = types.ModuleType("aiohttp.web")
    aw.json_response = lambda data, status=200: types.SimpleNamespace(data=data, status=status)
    aw.Response = lambda body=b"", status=200, content_type="": types.SimpleNamespace(body=body, status=status, content_type=content_type)
    aio.web = aw
    sys.modules["aiohttp"] = aio
    sys.modules["aiohttp.web"] = aw

if "geometry_msgs.msg" not in sys.modules:
    gm = types.ModuleType("geometry_msgs")
    gmm = types.ModuleType("geometry_msgs.msg")
    gmm.Twist = type("Twist", (), {"__init__": lambda self: None, "linear": types.SimpleNamespace(x=0.0), "angular": types.SimpleNamespace(z=0.0)})
    sys.modules.setdefault("geometry_msgs", gm)
    sys.modules.setdefault("geometry_msgs.msg", gmm)

if "nav2_msgs.action" not in sys.modules:
    nm = types.ModuleType("nav2_msgs")
    nma = types.ModuleType("nav2_msgs.action")
    nma.ComputePathToPose = type("ComputePathToPose", (), {})
    sys.modules.setdefault("nav2_msgs", nm)
    sys.modules.setdefault("nav2_msgs.action", nma)

if "action_msgs.msg" not in sys.modules:
    am = types.ModuleType("action_msgs")
    amm = types.ModuleType("action_msgs.msg")
    amm.GoalStatus = type("GoalStatus", (), {"STATUS_SUCCEEDED": 4, "STATUS_ABORTED": 6, "STATUS_CANCELED": 5})
    sys.modules.setdefault("action_msgs", am)
    sys.modules.setdefault("action_msgs.msg", amm)

from chassis_geom import _clamped_corner_r  # noqa: E402
from driver.bumper_context import lidar_hits_near_point, ray_clears_point  # noqa: E402
from driver.bumper_sensors import BumperSensorsMixin  # noqa: E402
from driver.driver_services import DriverServicesMixin  # noqa: E402
from driver.localization_helpers import stop_wheels_for_guard  # noqa: E402
from driver.map_persistence import build_raw_map_from_msg  # noqa: E402
from driver.mapping_lifecycle_helpers import checkpoint_yaml_text, map_yaml_text  # noqa: E402
from driver.motion_primitives import MotionPrimitivesMixin  # noqa: E402
from driver.robot_backend import StandardRos2Backend  # noqa: E402
from driver.stripe_path_helpers import edge_hit_corridor  # noqa: E402
from map_furniture_recognition import _default_furniture_outlines_path  # noqa: E402
from map_yaml import _replace_image_lines, normalize_ros_map, parse_map_yaml  # noqa: E402
from web import paths as wp  # noqa: E402
from web import routes_floors, routes_map  # noqa: E402
from web.routes_map_helpers import apply_one_patch, is_int_like, valid_patch_item  # noqa: E402

class TestQuotedYamlAndStopWheelsGuardsHomePortability(unittest.TestCase):
    def test_map_yaml_quoted_scalars_flow_origin_bad_res_and_doc_marker(self):
        with tempfile.TemporaryDirectory() as td:
            yp = os.path.join(td, "map.yaml")
            with open(yp, "w", encoding="utf-8") as fp:
                fp.write('# hdr\n--- # doc\nresolution: "0.025"\noccupied_thresh: "0.75"\nfree_thresh: "0.15"\nnegate: "true"\norigin: [-2., .5, +1.0]\n')
            meta = parse_map_yaml(yp)
            self.assertEqual(meta["resolution"], 0.025)
            self.assertEqual(meta["occupied_thresh"], 0.75)
            self.assertEqual(meta["free_thresh"], 0.15)
            self.assertEqual(meta["negate"], 1)
            self.assertEqual(meta["origin"], [-2.0, 0.5, 1.0])
            with open(yp, "w", encoding="utf-8") as fp:
                fp.write("resolution: 0.0\norigin: [0.0, 0.0, 0.5]\n")
            self.assertEqual(parse_map_yaml(yp)["resolution"], 0.05)
            lines = _replace_image_lines(["# hdr", "--- # doc", "mode: trinary"], "map.pgm")
            self.assertEqual(lines, ["# hdr", "--- # doc", "image: map.pgm", "mode: trinary"])

    def test_normalize_writes_empty_outlines_and_syncs_mirror(self):
        with tempfile.TemporaryDirectory() as dd, tempfile.TemporaryDirectory() as mir:
            maps_dir = os.path.join(dd, "maps")
            os.makedirs(maps_dir)
            pgm = os.path.join(maps_dir, "map.pgm")
            yml = os.path.join(maps_dir, "map.yaml")
            Image.fromarray(np.full((8, 8), 254, dtype=np.uint8), mode="L").save(pgm, format="PPM")
            with open(yml, "w", encoding="utf-8") as fp:
                fp.write("image: map.pgm\nmode: trinary\nresolution: 0.05\norigin: [0.0, 0.0, 0.5]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
            with open(os.path.join(mir, "furniture_outlines.json"), "w", encoding="utf-8") as fp:
                fp.write('[{"stale": true}]')
            with patch.dict(os.environ, {"NEATO_DATA_DIR": dd, "NEATO_HA_MIRROR_DIR": mir}):
                self.assertTrue(normalize_ros_map(pgm, yml))
            with open(os.path.join(maps_dir, "furniture_outlines.json"), "r", encoding="utf-8") as fp:
                self.assertEqual(fp.read().strip(), "[]")
            self.assertFalse(os.path.exists(os.path.join(mir, "furniture_outlines.json")))

    def test_default_outlines_respects_mirror_availability_and_non_ascii_floor_dedupe(self):
        with tempfile.TemporaryDirectory() as dd:
            missing_mir = os.path.join(dd, "nonexistent_parent", "neato_nav2")
            with patch.dict(os.environ, {"NEATO_DATA_DIR": dd, "NEATO_HA_MIRROR_DIR": missing_mir}):
                self.assertTrue(_default_furniture_outlines_path().startswith(dd))
                f1 = wp.create_floor("二階", data_dir=dd)
                f2 = wp.create_floor("三階", data_dir=dd)
                self.assertEqual(f1["id"], "floor")
                self.assertEqual(f2["id"], "floor_2")

    def test_four_decimal_origins_in_slam_yaml_and_map_persistence(self):
        self.assertIn("origin: [-4.1234, -2.5678, 0.0]", checkpoint_yaml_text(0.05, -4.1234, -2.5678))
        self.assertIn("origin: [-4.1234, -2.5678, 0.0]", map_yaml_text(0.05, -4.1234, -2.5678))
        msg = types.SimpleNamespace(
            info=types.SimpleNamespace(width=2, height=2, resolution=0.05, origin=types.SimpleNamespace(position=types.SimpleNamespace(x=-1.2345, y=2.3456))),
            data=[0, 100, -1, 0],
        )
        _grid, _w, _h, _res, ox, oy = build_raw_map_from_msg(msg)
        self.assertEqual((ox, oy), (-1.2345, 2.3456))

class TestQuotedYamlAndStopWheelsGuardsVacuumPortability(unittest.TestCase):
    def test_ros2_stop_wheels_preserves_goal_and_tools(self):
        cancelled = []
        sent = []
        drv = types.SimpleNamespace(
            pub_cmd_vel=types.SimpleNamespace(publish=lambda m: sent.append(m)),
            cancel_active_goal=lambda: cancelled.append(True),
            vacuum_on=True, brush_on=True, side_brush_on=True,
        )
        be = StandardRos2Backend(drv)
        drv.backend = be
        fake_twist = lambda: types.SimpleNamespace(linear=types.SimpleNamespace(x=0.0), angular=types.SimpleNamespace(z=0.0))
        with patch("driver.robot_backend.Twist", fake_twist):
            stop_wheels_for_guard(drv)
        self.assertEqual(len(sent), 1)
        self.assertEqual(cancelled, [])
        self.assertTrue(drv.vacuum_on and drv.brush_on and drv.side_brush_on)

    def test_corner_r_clamp_matches_firmware_and_side_brush_guard(self):
        self.assertAlmostEqual(_clamped_corner_r(0.12, 0.15, 0.16), 0.12, places=4)
        mp = MotionPrimitivesMixin()
        mp.kinematics = {"d_front_x": 0.15, "d_half_w": 0.16, "corner_r": 0.12}
        self.assertAlmostEqual(mp._corner_creep_dims()[2], math.hypot(0.03, 0.04) + 0.12, places=4)
        ds = DriverServicesMixin()
        ds.bridge_caps = {"side_brush": True}
        ds.side_brush_enabled = False
        ds.engaged = ds.auto_mode = True
        ds.sock = None
        ok, msg = ds._set_side_brush(True)
        self.assertTrue(ok)
        self.assertIn("disabled", msg.lower())

    def test_bumper_rotation_arc_corner_r_edge_mirror_and_blind_sectors(self):
        bs = BumperSensorsMixin()
        seen_cr = []
        bs._d_chassis_clr = lambda px, py, dfx, dhw, rcx, corner_r=0.018: seen_cr.append(corner_r) or 0.05
        bs.kinematics = {"d_front_x": 0.15, "d_half_w": 0.16, "d_rear_r": 0.18, "corner_r": 0.06}
        bs.last_ranges = [0.35] * 360
        bs._laser_offset = lambda: (0.0, 0.0)
        bs._front_corner_tight(turn_rad=0.5)
        self.assertTrue(seen_cr and all(c == 0.06 for c in seen_cr))
        self.assertIsNotNone(edge_hit_corridor(0.0, 0.14, 0.5, wall_side_sign=-1))
        self.assertIsNone(edge_hit_corridor(0.0, 0.14, 0.5, wall_side_sign=1))
        ranges = [float("inf")] * 360
        ranges[15] = 0.50
        self.assertFalse(lidar_hits_near_point(0.0, 0.0, 0.0, 0.0, 0.0, ranges, 0.48, 0.13, blind_sectors=[[10, 20]]))
        self.assertFalse(ray_clears_point(0.0, 0.0, 0.0, 0.0, 0.0, ranges, 0.25, 0.067, blind_sectors=[[10, 20]]))

class TestQuotedYamlAndStopWheelsGuardsWebRoutes(unittest.TestCase):
    def test_patch_validation_rejects_bool_and_float_strings(self):
        self.assertFalse(is_int_like(True))
        self.assertFalse(is_int_like("1.5"))
        self.assertFalse(is_int_like("1e2"))
        self.assertTrue(is_int_like(5))
        self.assertTrue(is_int_like("5"))
        self.assertTrue(valid_patch_item({"r0": "0", "r1": 2.0, "c0": 0, "c1": 2, "val": 255}))
        arr = np.zeros((4, 4), dtype=np.uint8)
        apply_one_patch(arr, {"r0": "0", "r1": 2.0, "c0": 0, "c1": 2, "val": 200}, 4, 4)
        self.assertEqual(int(arr[0, 0]), 200)

    def test_floor_lock_calib_busy_full_rollback_and_delete_missing_feature(self):
        mgr = types.SimpleNamespace(
            meta={"w": 1}, zones_mgr=object(), last_amcl=[1.0, 2.0, 0.0], has_known_pose=True,
            last_preview={"p": 1}, _last_pose_save_ts=9.0, _last_saved_pose=[1.0, 2.0, 0.0],
            zones_version=7, latest_status={"amcl": [1.0, 2.0, 0.0]},
            calibrator=types.SimpleNamespace(active=True), mqtt_bridge=None, is_running=lambda: False,
        )
        mission = types.SimpleNamespace(active_tracker="trk", completed_zones={"r1"}, get_status=lambda: {"state": "idle"})
        self.assertTrue(routes_floors._dock_or_calib_busy(mgr))
        mgr.calibrator.active = False
        routes_map._MAPPING_OP_LOCK.acquire()
        try:
            _b, code = routes_floors.activate_floor_sync(mgr, mission, "upstairs")
        finally:
            routes_map._MAPPING_OP_LOCK.release()
        self.assertEqual(code, 409)
        snap = routes_floors._snapshot_mgr_floor(mgr, mission)
        routes_floors._reset_floor_overlays(mgr, mission)
        routes_floors._restore_mgr_floor(mgr, snap, mission)
        self.assertEqual(mgr.zones_version, 7)
        self.assertEqual(mission.active_tracker, "trk")
        self.assertEqual(mission.completed_zones, {"r1"})
        with patch.object(routes_map, "load_sensor_features", return_value=[{"id": "f1"}]), \
             patch.object(routes_map, "save_sensor_features") as mock_save:
            res = routes_map._delete_sensor_feature_sync(mgr, "missing_id")
        self.assertEqual(res.get("_status"), 404)
        mock_save.assert_not_called()

if __name__ == "__main__":
    unittest.main()
