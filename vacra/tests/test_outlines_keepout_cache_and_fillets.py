# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for furniture outlines, keepout cache invalidation, and fillets."""

import json
import math
import os
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import chassis_geom as cg
from driver.auto_calibrator_helpers import find_wall_for_lds, sync_round_radius
from driver.bumper_sensors import BumperSensorsMixin
from driver.bumper_sensors_helpers import side_bumper_pts
from driver.bumper_tap_actions_helpers import halt_bumper_wheels, stop_wheels_if_sock
from driver.driver_services import DriverServicesMixin
from driver.frontier_explorer_helpers import valid_arc_min
from driver.remap_2cm_builder import Remap2cmBuilder
from driver.robot_backend import FangEsp32Backend, StandardRos2Backend
from driver.stripe_path import StripePathMixin
from driver.stripe_path_helpers import build_keepout_occ_mask, keepout_cell_blocked, world_to_keepout_rc
from driver.stripe_rejoin import StripeRejoinMixin
import map_furniture_recognition as mfr
import map_yaml
from planner.grid_routing import d_shape_min_clearance_m
from web import paths as web_paths
from web import routes_control_helpers as rch
from web import routes_floors as rf
from web import routes_map as rm

def _make_trinary_pgm(path: str, arr: np.ndarray) -> None:
    Image.fromarray(arr.astype(np.uint8), mode="L").save(path, format="PPM")

def _write_text(path: str, txt: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fp:
        fp.write(txt)

class _StripeKeepoutStub(StripePathMixin):
    def __init__(self):
        self._keepout_mask_cache = None
        self._keepout_mask_mtime = None

class _RejoinStub(StripeRejoinMixin):
    def __init__(self, wall_sign: int = 1):
        self._ws = wall_sign

    def _wall_side_sign(self) -> int:
        return self._ws

class _BumperStub(BumperSensorsMixin):
    def __init__(self, kin: dict, ranges=None):
        self.kinematics = kin
        self.last_ranges = list(ranges) if ranges is not None else [1.0] * 360
        self.motion_profile = "edge"
        self.lds_min_range_m = 0.16

    def _laser_offset(self):
        return 0.0, 0.0

class _SideBrushStub(DriverServicesMixin):
    def __init__(self):
        self.bridge_caps = {"side_brush": True}
        self.engaged = True
        self.auto_mode = True
        self.sock = object()
        self.side_brush_on = False

class TestOutlinesKeepoutCacheAndFilletsHomePortability(unittest.TestCase):
    def test_outlines_save_local_first_and_mirror(self):
        with tempfile.TemporaryDirectory() as td:
            loc = os.path.join(td, "local", "furniture_outlines.json")
            mir = os.path.join(td, "mirror")
            os.makedirs(os.path.dirname(loc), exist_ok=True)
            os.makedirs(mir, exist_ok=True)
            _write_text(loc, "[]\n")
            sample = [{"kind": "rect4", "corners": [[0, 0], [1, 0], [1, 1], [0, 1]]}]
            with patch.object(mfr, "_active_paths", return_value={"furniture_outlines_json": loc}), \
                    patch.object(mfr, "_ha_floor_mirror_dir", return_value=mir), \
                    patch.object(web_paths, "ha_mirror_root_available", return_value=(True, mir)):
                mfr.save_furniture_outlines(sample)
                loaded = mfr.load_furniture_outlines()
            self.assertEqual(len(loaded), 1)
            with open(loc, "r", encoding="utf-8") as fp:
                self.assertEqual(len(json.load(fp)), 1)
            with open(os.path.join(mir, "furniture_outlines.json"), "r", encoding="utf-8") as fp:
                self.assertEqual(len(json.load(fp)), 1)

    def test_keepout_cache_yaml_mtime_yaw_and_raw_mode(self):
        arr = np.full((10, 10), 0, dtype=np.uint8)
        arr[2, 7] = 100
        meta_raw = {"mode": "raw", "negate": 0, "occupied_thresh": 0.65, "free_thresh": 0.196}
        occ = build_keepout_occ_mask(arr, meta_raw)
        self.assertTrue(keepout_cell_blocked(occ, 2, 7, 10, 10))
        self.assertFalse(keepout_cell_blocked(occ, 0, 0, 10, 10))
        row, col = world_to_keepout_rc(0.0, 1.0, 0.0, 0.0, math.pi * 0.5, 0.1, 10)
        self.assertEqual((row, col), (9, 10))
        with tempfile.TemporaryDirectory() as td:
            kp, ky = os.path.join(td, "keepout_mask.pgm"), os.path.join(td, "keepout_mask.yaml")
            _make_trinary_pgm(kp, np.full((10, 10), 254, dtype=np.uint8))
            _write_text(ky, "image: keepout_mask.pgm\nresolution: 0.1\norigin: [0.0, 0.0, 0.0]\n")
            stub = _StripeKeepoutStub()
            first = stub._ensure_keepout_cache(ky, kp)
            self.assertAlmostEqual(first[2], 0.0)
            _write_text(ky, "image: keepout_mask.pgm\nresolution: 0.1\norigin: [2.0, 3.0, 0.5]\n")
            os.utime(ky, (os.path.getatime(ky), os.path.getmtime(ky) + 2.0))
            second = stub._ensure_keepout_cache(ky, kp)
            self.assertAlmostEqual(second[2], 2.0)
            self.assertAlmostEqual(second[4], 0.5)

    def test_map_yaml_directive_quotes_bounds_and_block_origin(self):
        out = map_yaml._replace_image_lines(["%YAML 1.2", "resolution: 0.05"], "map.pgm")
        self.assertEqual(out, ["%YAML 1.2", "---", "image: map.pgm", "resolution: 0.05"])
        self.assertEqual(map_yaml._strip_yaml_comment("'it''s # fine' # tail"), "'it''s # fine'")
        self.assertEqual(map_yaml._unquote_scalar("'it''s'"), "it's")
        self.assertEqual(map_yaml._unquote_scalar('"a\\"b"'), 'a"b')
        with self.assertRaises(ValueError):
            map_yaml._parse_float_list("1.0, , 2.0")
        with tempfile.TemporaryDirectory() as td:
            yp = os.path.join(td, "map.yaml")
            _write_text(yp, "image: map.pgm\nresolution: 0.05\norigin:\n  - -1.5\n  - 2.5\n  - 0.25\noccupied_thresh: 0.2\nfree_thresh: 0.8\n")
            meta = map_yaml.parse_map_yaml(yp)
            self.assertEqual(meta["origin"], [-1.5, 2.5, 0.25])
            self.assertAlmostEqual(meta["occupied_thresh"], 0.65)
            self.assertAlmostEqual(meta["free_thresh"], 0.196)

    def test_normalize_non_primary_preserves_companions(self):
        with tempfile.TemporaryDirectory() as td:
            kp, ky = os.path.join(td, "keepout.pgm"), os.path.join(td, "keepout.yaml")
            disp = os.path.join(td, "map_display.pgm")
            _make_trinary_pgm(kp, np.full((10, 10), 254, dtype=np.uint8))
            _make_trinary_pgm(disp, np.full((10, 10), 254, dtype=np.uint8))
            _write_text(ky, "image: keepout.pgm\nresolution: 0.05\norigin: [0.0, 0.0, 0.0]\nnegate: 1\n")
            self.assertTrue(map_yaml.normalize_ros_map(kp, ky))
            self.assertTrue(os.path.isfile(disp))

    def test_ha_mirror_root_available_rejects_fs_root_parent(self):
        with patch.object(web_paths, "get_ha_mirror_dir", return_value="/nonexistent_neato_mirror_xyz"):
            ok, _ = web_paths.ha_mirror_root_available()
            self.assertFalse(ok)
        with tempfile.TemporaryDirectory() as td:
            child = os.path.join(td, "sub")
            with patch.object(web_paths, "get_ha_mirror_dir", return_value=child):
                ok, _ = web_paths.ha_mirror_root_available()
                self.assertTrue(ok)

    def test_floor_autocal_busy_keyerror_rollback_and_calib_busy(self):
        mgr = MagicMock()
        mgr.latest_status = {"busy": "auto_cal"}
        mgr.docking_active = False
        mgr.calib_active = False
        mgr.calibrator.active = False
        with patch("web.routes_control.is_dock_job_running", return_value=False):
            self.assertTrue(rf._dock_or_calib_busy(mgr))
        mgr.latest_status = {}
        mgr.is_running.return_value = False
        mission = MagicMock()
        mission.get_status.return_value = {"state": "paused"}
        with patch("web.routes_control.is_dock_job_running", return_value=False):
            self.assertTrue(rch.calib_busy(mgr, mission))
        mission.get_status.return_value = {"state": "idle"}
        mgr.docking_active = True
        with patch("web.routes_control.is_dock_job_running", return_value=False):
            self.assertTrue(rch.calib_busy(mgr, mission))
        with patch.object(rf, "_floor_switch_busy_msg", return_value=None), \
                patch.object(rf, "_floor_exists", return_value=True), \
                patch.object(rf, "get_active_floor_id", return_value="main_floor"), \
                patch.object(rf, "activate_floor", side_effect=KeyError("gone")), \
                patch.object(rf, "_rollback_active_floor") as rb:
            body, status = rf._activate_floor_locked(mgr, mission, "missing")
        self.assertEqual(status, 404)
        self.assertIn("not found", body["error"].lower())
        rb.assert_called_once_with("main_floor")

    def test_remap_live_meta_origin_4_decimals(self):
        b = Remap2cmBuilder(resolution=0.02)
        b.w, b.h, b.ox, b.oy = 100, 100, -1.23456, -2.34567
        b.initialized = True
        b.obs_mask = np.zeros((100, 100), dtype=bool)
        b.obs_mask[50, 50] = True
        b.scan_count = 1
        meta = b.export_live_meta()
        self.assertEqual(len(str(meta["origin"][0]).split(".")[-1]), 4)

class TestOutlinesKeepoutCacheAndFillets(unittest.TestCase):
    def test_stripe_rejoin_mirrors_d0_for_left_wall(self):
        stub = _RejoinStub(wall_sign=1)
        self.assertTrue(stub._edge_arc_rejected(0.15, 0.5, 0.15, wall_sign=1))
        self.assertFalse(stub._edge_arc_rejected(-0.15, 0.5, 0.15, wall_sign=1))
        self.assertIsNone(stub._edge_end_offset_pt({}, 0.08, wall_sign=1))

    def test_ros2_stop_wheels_cancels_follow_path_and_bumper_abort(self):
        cancelled = []
        fake_gh = types.SimpleNamespace(cancel_goal_async=lambda: cancelled.append(True))
        drv = types.SimpleNamespace(_follow_path_handle=fake_gh, _fp_gen=0, pub_cmd_vel=MagicMock(), sent=[])
        drv._send_line = lambda line: drv.sent.append(line)
        drv.backend = StandardRos2Backend(drv)
        fake_twist = lambda: types.SimpleNamespace(linear=types.SimpleNamespace(x=0.0), angular=types.SimpleNamespace(z=0.0))
        with patch("driver.robot_backend.Twist", fake_twist):
            self.assertTrue(drv.backend.stop_wheels())
            self.assertEqual(cancelled, [True])
            self.assertEqual(drv.sent, [])
            halt_bumper_wheels(drv, False)
            stop_wheels_if_sock(drv)
        self.assertEqual(drv.sent, [])

    def test_scaled_front_corner_tight_and_d_shape_fillet_pts(self):
        big_kin = {"chassis_shape": "d_shape", "d_front_x": 0.25, "d_half_w": 0.24, "d_rear_r": 0.26, "turret_to_front_m": 0.34}
        ranges = [0.30] * 360
        stub = _BumperStub(big_kin, ranges)
        self.assertTrue(stub._front_corner_tight(None))
        pts = cg._d_shape_perimeter_points(0.20, 0.10, 0.20, corner_r=0.08)
        for px, py in pts:
            if px == 0.20:
                self.assertLessEqual(abs(py), 0.10 - 0.08 + 1e-6)
        obs = np.full((20, 20), 0.5, dtype=np.float64)
        self.assertAlmostEqual(d_shape_min_clearance_m(0.5, 0.5, 0.0, obs, 0.05, 0.0, 0.0, 20, 20, corner_r=0.05), 0.5)

    def test_side_brush_default_false_frontier_lds_min_and_left_standoff(self):
        d = _SideBrushStub()
        ok, msg = d._set_side_brush(True)
        self.assertTrue(ok)
        self.assertIn("disabled", msg.lower())
        esp = FangEsp32Backend(d)
        ok2, msg2 = esp.set_side_brush(True)
        self.assertTrue(ok2)
        self.assertIn("disabled", msg2.lower())
        ranges = [0.18] * 360
        self.assertEqual(valid_arc_min(ranges, 0, 5, lds_min_m=0.22), 0.0)
        self.assertAlmostEqual(valid_arc_min(ranges, 0, 5, lds_min_m=0.16), 0.18)
        left_pts = side_bumper_pts(1, "edge", d_front_x=0.16, d_half_w=0.17, wall_sensor="left")
        right_pts = side_bumper_pts(1, "edge", d_front_x=0.16, d_half_w=0.17, wall_sensor="right")
        self.assertGreater(left_pts[0][1], right_pts[0][1])

    def test_auto_cal_wall_bounds_and_round_radius_changed_only(self):
        seen = {}
        find_wall_for_lds([1.0] * 360, (0.40, 1.20), lambda rng, min_dist_m, max_dist_m: seen.update({"lo": min_dist_m, "hi": max_dist_m}))
        self.assertAlmostEqual(seen["lo"], 0.45)
        self.assertAlmostEqual(seen["hi"], 1.10)
        base = {"chassis_shape": "round", "chassis_radius_m": 0.17, "d_half_w": 0.17, "d_front_x": 0.17, "d_rear_r": 0.17}
        cand = dict(base, d_rear_r=0.21)
        sync_round_radius(cand, base)
        self.assertAlmostEqual(cand["chassis_radius_m"], 0.21)
        cand2 = dict(base)
        sync_round_radius(cand2, base)
        self.assertAlmostEqual(cand2["chassis_radius_m"], 0.17)

    def test_mapping_lock_returns_409_without_leaking_status_key(self):
        rm._MAPPING_OP_LOCK.acquire()
        try:
            res = rm._with_mapping_lock(lambda: {"success": True})
            self.assertEqual(res.get("_status"), 409)
            self.assertFalse(res.get("success"))
            res_pop = dict(res)
            code = int(res_pop.pop("_status", 200))
            self.assertEqual(code, 409)
            self.assertNotIn("_status", res_pop)
        finally:
            rm._MAPPING_OP_LOCK.release()
