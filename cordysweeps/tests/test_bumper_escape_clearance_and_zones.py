# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for bumper escape clearance and zone validation."""

import asyncio
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from driver.auto_calibrator_helpers import back_off_for_spin, back_off_front_wall, back_off_rear_wall, spin_room_min_m
from driver.bumper_sensors import BumperSensorsMixin
from driver.stripe_path import StripePathMixin
import map_yaml
import spin_solver as ss
from web import nav2_manager as nm
from web import routes_control_helpers as rch
from web import routes_floors as rf
from web import routes_map as rm
from web import routes_zones as rz

class _BumperV17Stub(BumperSensorsMixin):
    def __init__(self, kin: dict):
        self.kinematics = kin
        self.motion_profile = "edge"
        self.last_ranges = [0.20] * 360

class _StripeV17Stub(StripePathMixin):
    def __init__(self, kin: dict, profile: str = "edge"):
        self.kinematics = kin
        self.motion_profile = profile
        self.last_ranges = [0.25] * 360
        self.lds_min_range_m = 0.16

    def _laser_offset(self):
        return 0.0, 0.0

    def _load_static_map(self):
        return None

class _JsonReqStub:
    def __init__(self, payload: dict):
        self._payload = payload
        self.app = {}

    async def json(self):
        return self._payload

class TestBumperEscapeClearanceAndZonesHomePortability(unittest.TestCase):
    def test_map_yaml_flow_indented_root_and_unquote_key(self):
        for lines in (
            ["%YAML 1.2", "---", "{resolution: 0.02, origin: [-1.0, -2.0, 0.0]}"],
            ["{resolution: 0.02, origin: [-1.0, -2.0, 0.0]}"],
            ["%YAML 1.2", "---", "# header", "{resolution: 0.02, origin: [-1.0, -2.0, 0.0]}"],
        ):
            self.assertEqual(map_yaml._replace_image_lines(lines, "map.pgm"), lines)
        with tempfile.TemporaryDirectory() as td:
            yp = os.path.join(td, "map.yaml")
            with open(yp, "w", encoding="utf-8", newline="\n") as fp:
                fp.write("  image: old.pgm\n  resolution: 0.02\n  origin: [-1.0, -2.0, 0.0]\n")
            meta = map_yaml.parse_map_yaml(yp)
            self.assertAlmostEqual(meta["resolution"], 0.02)
            self.assertEqual(meta["origin"], [-1.0, -2.0, 0.0])
            out = map_yaml._replace_image_lines(["  image: old.pgm", "  resolution: 0.02"], "map.pgm")
            self.assertEqual(out[0], "  image: map.pgm")
            out2 = map_yaml._replace_image_lines(["---", "  resolution: 0.02"], "map.pgm")
            self.assertEqual(out2, ["---", "  image: map.pgm", "  resolution: 0.02"])
        self.assertEqual(map_yaml._unquote_key('"image "'), "image ")
        self.assertEqual(map_yaml._find_image_line_idx(['"image ": old.pgm', "resolution: 0.05"]), -1)
        m2 = dict(map_yaml.DEFAULT_MAP_META)
        map_yaml._apply_line(m2, '"resolution ": 0.02')
        self.assertAlmostEqual(m2["resolution"], 0.05)

    def test_calibrator_active_and_mission_starting_guards(self):
        mgr = nm.Nav2Manager.__new__(nm.Nav2Manager)
        mgr.calibrator = types.SimpleNamespace(active=True)
        res = mgr.ensure_started()
        self.assertFalse(res["success"])
        self.assertIn("calibration", res["message"].lower())
        mission = MagicMock()
        mission.get_status.return_value = {"state": "idle"}
        mission._starting = True
        mgr_idle = MagicMock()
        mgr_idle.is_running.return_value = False
        mgr_idle.docking_active = False
        mgr_idle.calib_active = False
        mgr_idle.calibrator.active = False
        mgr_idle.stack_mode = "standby"
        with patch("web.routes_control.is_dock_job_running", return_value=False):
            self.assertTrue(rch.calib_busy(mgr_idle, mission))
            self.assertTrue(rf._floor_switch_busy(mgr_idle, mission))
        self.assertIn("starting", rm._quiet_remap_body_err(mission, {}).lower())
        async def _clean():
            return await rz._h_clean(mgr, mission, _JsonReqStub({}))
        self.assertEqual(asyncio.run(_clean()).status, 409)

class TestBumperEscapeClearanceAndZones(unittest.TestCase):
    def test_bumper_escape_180_checks_front_clearance_and_round_extents(self):
        d3 = _BumperV17Stub({"d_front_x": 0.1525, "d_rear_r": 0.1836, "laser_x_offset": -0.0929})
        with patch.object(d3, "_score_escape_sectors", return_value={180: -1.0}):
            self.assertFalse(d3._execute_escape_direction({180: 0.20}, {180: 0.20}, True, False, False))
            self.assertFalse(d3._execute_escape_direction({180: 0.50}, {180: 0.50}, True, False, True))
        rnd = _BumperV17Stub({"chassis_shape": "round", "chassis_radius_m": 0.22, "laser_x_offset": 0.0})
        self.assertAlmostEqual(rnd._rear_escape_min_m(0.10), 0.32)
        self.assertAlmostEqual(rnd._turret_front_m(), 0.22)

    def test_auto_cal_scaled_clearances_and_spin_solver_bounds(self):
        big = types.SimpleNamespace(kinematics={"d_front_x": 0.22, "d_rear_r": 0.26, "laser_x_offset": 0.08}, last_ranges=[0.29] * 360)
        calls = []
        big.execute_move_primitive = lambda *a, **kw: calls.append(a)
        self.assertGreater(spin_room_min_m(big), 0.35)
        back_off_front_wall(big, False, lambda *_a: 0.35)
        self.assertEqual(calls, [])
        self.assertFalse(back_off_for_spin(big, [0.40] * 360, lambda *_a: 0.40))
        back_off_rear_wall(big, lambda *_a: 0.18)
        self.assertEqual(calls, [])
        pts_ob = [(130, 420.0, 50), (135, 440.0, 50), (140, 460.0, 50)]
        bw = ss.analyze_rear_wall(pts_ob, min_mm=100.0, max_mm=600.0)
        self.assertEqual(bw["method"], "oblique")
        self.assertGreater(bw["turret_to_rear_mm"], 250.0)
        pts_f = [(0, 120.0, 50), (5, 120.0, 50), (355, 120.0, 50)]
        fw = ss.analyze_front_wall(pts_f, min_mm=100.0, max_mm=550.0)
        self.assertAlmostEqual(fw["turret_to_front_mm"], 120.0, delta=1.0)

    def test_stripe_path_round_half_w_and_scaled_wall_ignore(self):
        rnd = _StripeV17Stub({"chassis_shape": "round", "chassis_radius_m": 0.22})
        self.assertAlmostEqual(rnd._robot_half_w(), 0.22)
        narrow = _StripeV17Stub({"chassis_shape": "d_shape", "d_half_w": 0.12}, profile="edge")
        seen = []
        narrow._append_non_wall_hit = lambda hits, smap, tx, ty, rth, deg, r, wi: seen.append(wi)
        narrow._non_wall_scan_hits(0.0, 0.0, 0.0)
        self.assertTrue(seen and abs(seen[0] - 0.132) < 1e-4)

    def test_routes_zones_parse_zone_ids_across_endpoints(self):
        mgr = MagicMock()
        mission = MagicMock()
        async def _run():
            r1 = await rz._h_preview(mgr, mission, _JsonReqStub({"zone_ids": "kitchen"}))
            r2 = await rz._h_simulate(mgr, mission, _JsonReqStub({"zone_ids": [{}]}))
            r3 = await rz._h_clean(mgr, mission, _JsonReqStub({"zone_ids": [{}]}))
            return r1.status, r2.status, r3.status
        self.assertEqual(asyncio.run(_run()), (400, 400, 400))
