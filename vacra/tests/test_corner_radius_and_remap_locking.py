# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for corner radius geometry and remap locking."""

import asyncio
import json
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from driver.auto_calibrator_helpers import stop_driver_motion
from driver.bumper_sensors import BumperSensorsMixin
from driver.bumper_tap_actions_helpers import halt_bumper_wheels
from driver.frontier_explorer import FrontierExplorer
from driver.frontier_explorer_helpers import stop_wheels_quiet, valid_arc_min
from driver.localization_helpers import has_motion_transport
from driver.remap_2cm_builder import Remap2cmBuilder
from driver.robot_backend import StandardRos2Backend
from driver.stripe_path import StripePathMixin
from driver.stripe_path_helpers import edge_hit_corridor
from driver.stripe_rejoin import StripeRejoinMixin
import map_furniture_recognition as mfr
import map_yaml
from planner import edge_planner as ep
from planner.grid_routing import _min_rot_clearance_m, d_shape_min_clearance_m
from web import routes_control_helpers as rch
from web import routes_floors as rf
from web import routes_map as rm
from web import routes_zones as rz

class _RejoinStub(StripeRejoinMixin):
    def _wall_side_sign(self) -> int:
        return 0

class _CompactBumperStub(BumperSensorsMixin):
    def __init__(self, kin: dict, ranges: list):
        self.kinematics = kin
        self.last_ranges = ranges
        self.lds_min_range_m = 0.14

    def _laser_offset(self):
        return 0.0, 0.0

class _ReqStub:
    def __init__(self, payload, raise_json: bool = False):
        self._payload = payload
        self._raise = raise_json
        self.app = {}

    async def json(self):
        if self._raise:
            raise ValueError("bad json")
        return self._payload

class TestCornerRadiusAndRemapLockingHomePortability(unittest.TestCase):
    def test_routes_floors_autocal_uses_busy_key(self):
        mgr = MagicMock()
        mgr.latest_status = {"busy": "auto_cal"}
        mgr.docking_active = False
        mgr.calib_active = False
        mgr.calibrator.active = False
        with patch("web.routes_control.is_dock_job_running", return_value=False):
            self.assertTrue(rf._dock_or_calib_busy(mgr))
        mgr.latest_status = {"busy_maneuver": "auto_cal"}
        mgr.is_running.return_value = False
        with patch("web.routes_control.is_dock_job_running", return_value=False):
            self.assertFalse(rf._dock_or_calib_busy(mgr))

    def test_outlines_mirror_oserror_safe_and_creates_subdir(self):
        with tempfile.TemporaryDirectory() as td:
            loc = os.path.join(td, "local", "furniture_outlines.json")
            sub = os.path.join(td, "mirror", "floor_2")
            sample = [{"kind": "rect4", "corners": [[0, 0], [1, 0], [1, 1], [0, 1]]}]
            with patch.object(mfr, "_active_paths", return_value={"furniture_outlines_json": loc}), \
                    patch.object(mfr, "_ha_floor_mirror_dir", return_value=sub), \
                    patch("web.paths.ha_mirror_root_available", return_value=(True, os.path.dirname(sub))):
                mfr.save_furniture_outlines(sample)
            self.assertTrue(os.path.isfile(os.path.join(sub, "furniture_outlines.json")))
            with patch.object(mfr, "_active_paths", return_value={"furniture_outlines_json": loc}), \
                    patch.object(mfr, "_ha_floor_mirror_dir", return_value=sub), \
                    patch("web.paths.ha_mirror_root_available", return_value=(True, os.path.dirname(sub))), \
                    patch.object(mfr, "_write_outlines_atomic", side_effect=[None, OSError("ro")]):
                mfr.save_furniture_outlines(sample)
            with patch.object(mfr, "persist_outline_dir", side_effect=[None, OSError("ro")]):
                mfr.persist_furniture_outlines(sample, [os.path.dirname(loc), sub])

    def test_remap_origins_4_decimals_and_keepout_ns_size_key(self):
        b = Remap2cmBuilder(resolution=0.02)
        b._alloc_initial_dynamic(0.12345, 0.23456)
        b.obs_mask[50, 50] = True
        raw_out = b.export_raw_map()
        self.assertEqual(len(str(b.ox).split(".")[-1]), 4)
        self.assertEqual(len(str(raw_out[4]).split(".")[-1]), 4)
        with tempfile.TemporaryDirectory() as td:
            kp, ky = os.path.join(td, "k.pgm"), os.path.join(td, "k.yaml")
            from PIL import Image
            Image.fromarray(np.full((4, 4), 254, dtype=np.uint8)).save(kp, format="PPM")
            with open(ky, "w", encoding="utf-8") as fp:
                fp.write("image: k.pgm\nresolution: 0.05\norigin: [0.0, 0.0, 0.0]\n")
            s = StripePathMixin()
            s._keepout_mask_cache = None
            s._keepout_mask_mtime = None
            s._ensure_keepout_cache(ky, kp)
            self.assertEqual(len(s._keepout_mask_mtime), 6)

    def test_calib_busy_mapping_lock_and_yaml_inline_hash(self):
        mgr = MagicMock()
        mgr.is_running.return_value = False
        mgr.docking_active = False
        mission = MagicMock()
        mission.get_status.return_value = {"state": "idle"}
        rm._MAPPING_OP_LOCK.acquire()
        try:
            with patch("web.routes_control.is_dock_job_running", return_value=False):
                self.assertTrue(rch.calib_busy(mgr, mission))
        finally:
            rm._MAPPING_OP_LOCK.release()
        self.assertEqual(map_yaml._strip_yaml_comment("map#1.pgm # comment"), "map#1.pgm")
        self.assertEqual(map_yaml._strip_yaml_comment("# only comment"), "")

class TestCornerRadiusAndRemapLocking(unittest.TestCase):
    def test_ros2_side_brush_gate_and_caps(self):
        drv = types.SimpleNamespace(engaged=True, auto_mode=True, side_brush_on=False, side_brush_enabled=False)
        be = StandardRos2Backend(drv)
        self.assertFalse(be.capabilities()["side_brush"])
        ok, msg = be.set_side_brush(True)
        self.assertTrue(ok)
        self.assertIn("disabled", msg.lower())
        self.assertFalse(drv.side_brush_on)
        drv.side_brush_enabled = True
        self.assertTrue(be.capabilities()["side_brush"])

    def test_corner_r_forwarded_through_rot_clearance_and_edge_planner(self):
        obs = np.full((30, 30), 0.5, dtype=np.float64)
        with patch("planner.grid_routing.d_shape_min_clearance_m", return_value=0.2) as mock_d:
            _min_rot_clearance_m(0.5, 0.5, 0.0, 0.5, obs, 0.05, 0.0, 0.0, 30, 30, 0.15, 0.16, 0.18, corner_r=0.06)
            self.assertEqual(mock_d.call_args.kwargs["corner_r"], 0.06)
        ctx = {
            "obs_dist_m": obs, "res": 0.05, "ox": 0.0, "oy": 0.0, "h": 30, "w": 30,
            "d_front_x": 0.15, "d_half_w": 0.16, "d_rear_r": 0.18, "corner_r": 0.07,
        }
        with patch.object(ep, "d_shape_min_clearance_m", return_value=0.2) as mock_ep, \
                patch.object(ep, "_min_rot_clearance_m", return_value=0.2) as mock_rot:
            ep._pose_clr(0.5, 0.5, 0.0, ctx)
            ep._rot_clr(0.5, 0.5, 0.0, 0.5, ctx)
            self.assertEqual(mock_ep.call_args.kwargs["corner_r"], 0.07)
            self.assertEqual(mock_rot.call_args.kwargs["corner_r"], 0.07)

    def test_ros2_stop_wheels_and_halt_bumper_preserves_nav_state(self):
        stops = []
        be = types.SimpleNamespace(uses_nav2_controller=True, stop_wheels=lambda: stops.append("sw"))
        drv = types.SimpleNamespace(backend=be, sock=None, goal_cancel_ev=None, nav_state="navigating", vacuum_on=True, brush_on=True, side_brush_on=True)
        stop_driver_motion(drv)
        stop_wheels_quiet(drv)
        self.assertTrue(has_motion_transport(drv))
        halt_bumper_wheels(drv, wheel_drops=True)
        self.assertEqual(stops, ["sw", "sw", "sw"])
        self.assertEqual(drv.nav_state, "navigating")
        self.assertFalse(drv.vacuum_on or drv.brush_on or drv.side_brush_on)

    def test_compact_bumper_thresholds_and_frontier_safe_backoff(self):
        kin = {"chassis_shape": "d_shape", "d_front_x": 0.10, "d_half_w": 0.12, "laser_x_offset": -0.04}
        stub = _CompactBumperStub(kin, [0.21] * 360)
        self.assertFalse(stub._front_corner_tight(None))
        self.assertAlmostEqual(stub._turret_front_m(), 0.14)
        self.assertIsNone(stub._pick_turn_room_cmd({0: 0.23, 180: 0.1}, False, False)[1])
        self.assertEqual(stub._pick_turn_room_cmd({0: 0.26, 180: 0.1}, False, False)[1], "#MOVE 90 70")
        self.assertEqual(valid_arc_min([99.0] * 360, 0, 5, lds_min_m=0.16, lds_max_m=5.0), 0.0)
        calls = []
        drv = types.SimpleNamespace(
            kinematics={"d_rear_r": 0.26, "laser_x_offset": 0.0},
            lds_min_range_m=0.16, lds_max_range_m=5.05, last_ranges=[0.30] * 360,
            execute_move_primitive=lambda *a, **kw: calls.append(a),
        )
        FrontierExplorer(drv)._safe_backoff()
        self.assertEqual(calls, [])

    def test_wall_sensor_none_symmetric_corridor_and_rejoin(self):
        stub = _RejoinStub()
        self.assertEqual(stub._edge_arc_rejected(-0.15, 0.05, 0.15, wall_sign=0), stub._edge_arc_rejected(0.15, 0.05, 0.15, wall_sign=0))
        self.assertIsNotNone(edge_hit_corridor(0.0, -0.14, 0.5, wall_side_sign=0))
        self.assertIsNotNone(edge_hit_corridor(0.0, 0.14, 0.5, wall_side_sign=0))

    def test_routes_zones_remap_lock_409_and_pose_400_validation(self):
        rm._MAPPING_OP_LOCK.acquire()
        try:
            res = rz._start_clean_in_remap(MagicMock(), MagicMock(), None, {}, 0.5)
            self.assertEqual(res.get("_status"), 409)
        finally:
            rm._MAPPING_OP_LOCK.release()
        mgr = MagicMock()
        async def _run():
            req_bad = _ReqStub(None, raise_json=True)
            req_bad.app["_rc_ctx"] = {"mgr": mgr}
            r1 = await rch.h_nav(req_bad)
            req_missing = _ReqStub({"x": 1.0})
            req_missing.app["_rc_ctx"] = {"mgr": mgr}
            r2 = await rch.h_nav(req_missing)
            req_nan = _ReqStub({"x": "nan", "y": 1.0})
            req_nan.app["_rc_ctx"] = {"mgr": mgr}
            r3 = await rch.h_initialpose(req_nan)
            req_list = _ReqStub([1, 2])
            req_list.app["_rc_ctx"] = {"mgr": mgr}
            r4 = await rch.h_initialpose(req_list)
            return r1.status, r2.status, r3.status, r4.status
        self.assertEqual(asyncio.run(_run()), (400, 400, 400, 400))
