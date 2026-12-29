# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for map origin precision and YAML mode parsing."""

import json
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
    gmm.Twist = type("Twist", (), {"__init__": lambda self: None})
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

from chassis_geom import chassis_perimeter_points, chassis_point_clearance  # noqa: E402
from driver.bumper_recovery import BumperRecoveryMixin  # noqa: E402
from driver.bumper_sensors import BumperSensorsMixin  # noqa: E402
from driver.corner_rotate import CornerRotateMixin  # noqa: E402
from driver.furniture_pose_fit import extract_nonwall_lidar_hits  # noqa: E402
from driver.localization_helpers import calibrated_tilt_deg, stop_wheels_for_guard  # noqa: E402
from driver.motion_primitives import MotionPrimitivesMixin  # noqa: E402
from driver.stripe_path import StripePathMixin  # noqa: E402
from kinematics_calibrator import DEFAULT_KINEMATICS, KinematicsCalibrator, _normalize_kinematics  # noqa: E402
from kinematics_calibrator_helpers import sync_round_preview_radius  # noqa: E402
from map_furniture_recognition import _default_furniture_outlines_path  # noqa: E402
from map_layers import _layer_meta_matches, _yaml_for  # noqa: E402
from map_yaml import classify_pgm_occ_free, normalize_ros_map, parse_map_yaml  # noqa: E402
from web import paths as wp  # noqa: E402
from web import routes_floors, routes_map  # noqa: E402
from web.standby_helpers import charging_entity_override_key, fuel_entity_override_key  # noqa: E402
from zones_manager import ZonesManager  # noqa: E402

class TestOriginPrecisionAndYamlModesHomePortability(unittest.TestCase):
    def test_four_decimal_origin_preserved_and_legacy_tolerance(self):
        yml_txt = _yaml_for("map_lidar.pgm", 0.05, -4.1234, -2.5678)
        self.assertIn("origin: [-4.1234, -2.5678, 0.0]", yml_txt)
        with tempfile.TemporaryDirectory() as td:
            yp = os.path.join(td, "map_lidar.yaml")
            with open(yp, "w", encoding="utf-8") as fp:
                fp.write("image: map_lidar.pgm\nresolution: 0.05\norigin: [-4.123, -2.568, 0.0]\n")
            self.assertTrue(_layer_meta_matches(yp, 0.05, -4.1234, -2.5678))
            zp = os.path.join(td, "zones.json")
            zm = ZonesManager(zp)
            kp = os.path.join(td, "keepout.pgm")
            ky = os.path.join(td, "keepout.yaml")
            zm.compile_keepout_mask({"width": 10, "height": 10, "resolution": 0.05, "origin": [-4.1234, -2.5678]}, pgm_path=kp, yaml_path=ky)
            with open(ky, "r", encoding="utf-8") as fp:
                self.assertIn("origin: [-4.1234, -2.5678, 0.0]", fp.read())

    def test_map_yaml_modes_comments_bom_and_doc_marker(self):
        with tempfile.TemporaryDirectory() as td:
            yp = os.path.join(td, "map.yaml")
            pgm = os.path.join(td, "map.pgm")
            Image.fromarray(np.full((8, 8), 254, dtype=np.uint8), mode="L").save(pgm, format="PPM")
            with open(yp, "w", encoding="utf-8-sig") as fp:
                fp.write("---\nmode: \"raw\" # raw occupancy\nresolution: 0.05\norigin: [0, 0, 0]\nnegate: true\n")
            meta = parse_map_yaml(yp)
            self.assertEqual(meta["mode"], "raw")
            self.assertEqual(meta["negate"], 1)
            self.assertTrue(normalize_ros_map(pgm, yp))
            arr = np.array([[0, 100, 255]], dtype=np.uint8)
            occ, free = classify_pgm_occ_free(arr, {"mode": "raw", "negate": 0, "occupied_thresh": 0.65, "free_thresh": 0.196})
            self.assertEqual(occ.tolist(), [[False, True, False]])
            self.assertEqual(free.tolist(), [[True, False, False]])
            occ_s, free_s = classify_pgm_occ_free(np.array([[0, 254, 255]], dtype=np.uint8), {"mode": "scale", "negate": 0, "occupied_thresh": 0.65, "free_thresh": 0.196})
            self.assertEqual(occ_s.tolist(), [[True, False, False]])
            self.assertEqual(free_s.tolist(), [[False, True, False]])

    def test_yaml_doc_marker_image_insert_and_stale_companion_cleanup(self):
        with tempfile.TemporaryDirectory() as td:
            yp = os.path.join(td, "map.yaml")
            pgm = os.path.join(td, "map.pgm")
            Image.fromarray(np.full((8, 8), 254, dtype=np.uint8), mode="L").save(pgm, format="PPM")
            with open(yp, "w", encoding="utf-8-sig") as fp:
                fp.write("---\nmode: trinary\nresolution: 0.05\norigin: [0.0, 0.0, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
            self.assertTrue(normalize_ros_map(pgm, yp))
            with open(yp, "r", encoding="utf-8") as fp:
                lines = fp.read().splitlines()
            self.assertEqual(lines[0], "---")
            self.assertEqual(lines[1], "image: map.pgm")
            aux = os.path.join(td, "map_aux.npz")
            with open(aux, "wb") as fp:
                fp.write(b"stale")
            with open(yp, "w", encoding="utf-8") as fp:
                fp.write("image: map.pgm\nmode: trinary\nresolution: 0.05\norigin: [0.0, 0.0, 0.5]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
            self.assertTrue(normalize_ros_map(pgm, yp))
            self.assertFalse(os.path.exists(aux))

    def test_reserved_floor_id_and_checkpoint_mirror_preservation(self):
        with tempfile.TemporaryDirectory() as dd, tempfile.TemporaryDirectory() as mir:
            with patch.dict(os.environ, {"NEATO_DATA_DIR": dd, "NEATO_HA_MIRROR_DIR": mir}):
                wp.ensure_floors_migrated(dd)
                entry = wp.create_floor("Checkpoint", data_dir=dd)
                self.assertEqual(entry["id"], "checkpoint_floor")
                with self.assertRaises(ValueError):
                    wp.create_floor("Custom", floor_id="checkpoint", data_dir=dd)
                wp.activate_floor("checkpoint_floor", data_dir=dd)
                os.makedirs(os.path.join(mir, "checkpoint"))
                with open(os.path.join(mir, "map.pgm"), "w", encoding="utf-8") as fp:
                    fp.write("x")
                wp.delete_floor(wp.DEFAULT_FLOOR_ID, data_dir=dd)
                self.assertFalse(os.path.exists(os.path.join(mir, "map.pgm")))
                self.assertFalse(os.path.exists(os.path.join(mir, "checkpoint")))
                self.assertTrue(ZonesManager().path.startswith(dd) or ZonesManager(os.path.join(dd, "z.json")).path.endswith("z.json"))
                self.assertTrue(_default_furniture_outlines_path().startswith(dd))

    def test_whitespace_ha_entity_env_falls_back(self):
        with patch.dict(os.environ, {"NEATO_HA_FUEL_ENTITY": "   ", "NEATO_HA_CHARGING_ENTITY": "  "}):
            self.assertEqual(fuel_entity_override_key(), "NEATO_ENTITY_FUEL_SENSOR")
            self.assertEqual(charging_entity_override_key(), "NEATO_ENTITY_CHARGING_BINARY")

class TestOriginPrecisionAndYamlModesVacuumAndFirmware(unittest.TestCase):
    def test_spin_only_round_preview_does_not_inflate_radius(self):
        saved = {**DEFAULT_KINEMATICS, "chassis_shape": "round", "chassis_radius_m": 0.175, "d_front_x": 0.175, "d_half_w": 0.175, "d_rear_r": 0.175, "laser_x_offset": 0.0, "turret_to_front_m": 0.175, "turret_to_rear_m": 0.175}
        cand = {**saved, "d_front_x": 0.125, "d_rear_r": 0.225, "laser_x_offset": -0.05}
        sync_round_preview_radius(cand, saved, draft={"spin": {"wheel_base_m": 0.25}})
        self.assertEqual(cand["chassis_radius_m"], 0.175)
        self.assertEqual(cand["turret_to_front_m"], 0.225)
        self.assertEqual(cand["turret_to_rear_m"], 0.125)
        norm = _normalize_kinematics({**saved, "chassis_radius_m": 0.15, "turret_to_front_m": 0.999})
        self.assertEqual(norm["turret_to_front_m"], 0.15)
        self.assertEqual(norm["turret_to_rear_m"], 0.15)

    def test_solve_draft_spin_preserves_lds_is_cw(self):
        cal = KinematicsCalibrator("127.0.0.1", 9100, "", "")
        with patch("kinematics_calibrator.load_kinematics", return_value={**DEFAULT_KINEMATICS, "lds_is_cw": True}), patch("kinematics_calibrator.solve_spin_kinematics", return_value={"wheel_base_m": 0.25, "laser_x_offset": 0.0, "rms_residual_mm": 1.0, "lds_is_cw": True}) as mock_solve:
            cal._solve_draft_spin([])
            self.assertTrue(mock_solve.call_args.kwargs["lds_is_cw"])

    def test_furniture_fit_and_nudge_forward_scan_bounds(self):
        br = BumperRecoveryMixin()
        br.lds_min_range_m = 0.08
        br.lds_max_range_m = 7.0
        br.kinematics = {"blind_sectors_deg": [[10, 20]]}
        br._laser_offset = lambda: (0.0, 0.0)
        seen = {}
        br._extract_chamfer_pts = lambda ranges, **kw: seen.update(kw) or None
        br._extract_nudge_pts([1.0] * 360)
        self.assertEqual(seen["min_range"], 0.08)
        self.assertEqual(seen["max_range"], 7.0)
        self.assertEqual(seen["blind_sectors"], [[10, 20]])
        smap = {"h": 40, "w": 40, "res": 0.05, "ox": -1.0, "oy": -1.0}
        dmap = np.full((40, 40), 1.0, dtype=np.float32)
        ranges = [float("inf")] * 360
        ranges[15] = 0.5
        ranges[0] = 0.10
        hits = extract_nonwall_lidar_hits(0.0, 0.0, 0.0, 0.0, 0.0, ranges, dmap, smap, lds_min_m=0.08, lds_max_m=3.5, blind_sectors=[[10, 20]])
        self.assertEqual(len(hits), 1)
        self.assertAlmostEqual(hits[0, 0], 0.10, places=3)

    def test_chassis_geom_corner_r_and_scaled_bumper_stripe_thresholds(self):
        pts = chassis_perimeter_points(0.11, 0.14, 0.12, shape="d_shape", corner_r=0.03)
        self.assertTrue(all(x <= 0.1101 for x, _y in pts))
        self.assertAlmostEqual(chassis_point_clearance(0.11, 0.14, 0.11, 0.14, -0.02, corner_r=0.0), 0.0, places=4)
        cr = CornerRotateMixin()
        cr.kinematics = {"d_rear_r": 0.18, "laser_x_offset": 0.12}
        cr.last_ranges = [0.40] * 360
        self.assertFalse(cr._rear_clear_for_turn_back())
        bs = BumperSensorsMixin()
        bs.kinematics = {"d_rear_r": 0.18, "laser_x_offset": 0.10}
        self.assertAlmostEqual(bs._rear_escape_min_m(0.21), 0.49, places=4)
        mp = MotionPrimitivesMixin()
        mp.kinematics = {"d_front_x": 0.15, "d_half_w": 0.17, "corner_r": 0.04}
        self.assertAlmostEqual(mp._corner_creep_dims()[2], math.hypot(0.11, 0.13) + 0.04, places=4)
        sp = StripePathMixin()
        sp.kinematics = {"d_half_w": 0.22}
        sp.motion_profile = "clean"
        self.assertAlmostEqual(sp._corridor_radius(), 0.217, places=4)

    def test_calibrated_tilt_and_ros2_guard_stop_and_firmware_wall_restore(self):
        sent = []
        stopped = []
        drv = types.SimpleNamespace(
            kinematics={"imu_pitch_zero_deg": 4.0, "imu_roll_zero_deg": -2.0},
            tilt_pitch_deg=4.5, tilt_roll_deg=-1.8,
            backend=types.SimpleNamespace(uses_nav2_controller=True, stop=lambda: stopped.append(True)),
            _send_line=lambda line: sent.append(line),
        )
        self.assertAlmostEqual(calibrated_tilt_deg(drv), (0.5 ** 2 + 0.2 ** 2) ** 0.5, places=4)
        stop_wheels_for_guard(drv)
        self.assertEqual(stopped, [True])
        self.assertEqual(sent, [])
        hdr = os.path.abspath(os.path.join(_APP_DIR, "..", "..", "firmware", "esp32_bridge", "parts", "40_tcp_protocol.h"))
        with open(hdr, "r", encoding="utf-8") as fp:
            self.assertIn("cap_wall_sensor = (wall_sensor_side != 0) && cap_analog;", fp.read())

class TestOriginPrecisionAndYamlModesWebRoutes(unittest.TestCase):
    def test_delete_sensor_feature_blank_id_rejected_and_quiet_remap_rejects_paused(self):
        mgr = types.SimpleNamespace(meta={}, zones_mgr=None, last_amcl=[0, 0, 0], has_known_pose=False)
        res = routes_map._delete_sensor_feature_sync(mgr, "")
        self.assertFalse(res["success"])
        mission = types.SimpleNamespace(get_status=lambda: {"state": "paused"})
        err = routes_map._quiet_remap_body_err(mission, {})
        self.assertIn("paused", err)
        self.assertIsNotNone(routes_map._with_mapping_lock(lambda: {"success": True}))

    def test_activate_floor_rollback_restores_mgr_state(self):
        old_zm = object()
        mgr = types.SimpleNamespace(meta={"w": 1}, zones_mgr=old_zm, last_amcl=[1.0, 2.0, 0.0], has_known_pose=True, mqtt_bridge=None, is_running=lambda: False)
        mission = types.SimpleNamespace(get_status=lambda: {"state": "idle"})
        with patch.object(routes_floors, "_floor_exists", return_value=True), \
             patch.object(routes_floors, "get_active_floor_id", return_value="main_floor"), \
             patch.object(routes_floors, "activate_floor", return_value={"active_floor": "upstairs"}), \
             patch.object(routes_floors, "_reload_mgr_for_floor", side_effect=RuntimeError("bad map")):
            _body, code = routes_floors.activate_floor_sync(mgr, mission, "upstairs")
        self.assertEqual(code, 500)
        self.assertEqual(mgr.meta, {"w": 1})
        self.assertIs(mgr.zones_mgr, old_zm)
        self.assertTrue(mgr.has_known_pose)

if __name__ == "__main__":
    unittest.main()
