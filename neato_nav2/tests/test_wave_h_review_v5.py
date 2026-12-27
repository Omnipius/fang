# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Regression tests for Wave H (v5 adversarial review fixes)."""

import math
import os
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from ros_stubs import install_ros_stubs

install_ros_stubs()

from driver.auto_calibrator import validate_calibrated_kinematics
from driver.dock_geometry import _try_fallback_sides, measure_dock_from_scan
from driver.path_follower import PathFollowerMixin
from driver.remap_2cm_builder import Remap2cmBuilder
from kinematics_calibrator import _normalize_kinematics, format_geom2_command
from kinematics_calibrator_helpers import esphome_http_switch
import map_layers
from planner.edge_planner import _annotate_edge_corners
from planner.ring_cleaner import _clean_orthogonal_ring_rc, _signed_world_area2
from spin_solver import _right_wall_lds_estimate
from web import mission_helpers_ops as mho
from web.routes_floors import _floor_switch_busy

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _read(path: str) -> str:
    with open(path, "r", encoding="utf-8") as fp:
        return fp.read()


class _FakeHttpResp:
    def __init__(self, status=200):
        self.status = status

    def read(self):
        return b""


class _FakeHttpConn:
    def __init__(self, status=200):
        self.status = status
        self.requests = []
        self.closed = False

    def request(self, method, path):
        self.requests.append((method, path))

    def getresponse(self):
        return _FakeHttpResp(self.status)

    def close(self):
        self.closed = True


class TestWaveHReviewFixes(unittest.TestCase):
    def test_esphome_http_switch_returns_bool_and_poll_charger_uses_it(self):
        conn_ok = _FakeHttpConn(200)
        with patch("http.client.HTTPConnection", return_value=conn_ok):
            self.assertTrue(esphome_http_switch("10.1.2.3", "turn_on"))
        self.assertTrue(conn_ok.closed)
        conn_bad = _FakeHttpConn(500)
        with patch("http.client.HTTPConnection", return_value=conn_bad):
            self.assertFalse(esphome_http_switch("10.1.2.3", "turn_on"))
        self.assertFalse(esphome_http_switch("", "turn_on"))

        conns = [_FakeHttpConn(200), _FakeHttpConn(200)]
        with patch("http.client.HTTPConnection", side_effect=conns), \
             patch.object(mho, "_tcp_query_charger", side_effect=OSError("closed")), \
             patch.object(mho, "_tcp_query_with_retry", return_value={"FuelPercent": "77"}):
            res = mho.poll_charger_via_tcp("10.1.2.3", 9100)
        self.assertEqual(res, {"FuelPercent": "77"})
        self.assertEqual(conns[0].requests, [("POST", "/switch/nav2_bridge/turn_on")])
        self.assertEqual(conns[1].requests, [("POST", "/switch/nav2_bridge/turn_off")])

    def test_geom2_omits_stop_mm_and_rearm_unless_explicit(self):
        nk = _normalize_kinematics({})
        cmd_def = format_geom2_command(nk)
        self.assertNotIn("stop_mm=", cmd_def)
        self.assertNotIn("vac_rearm=", cmd_def)
        self.assertNotIn("brush_rearm=", cmd_def)
        cmd_exp = format_geom2_command(nk, stop_mm=0, vac_rearm=400, brush_rearm=150)
        self.assertIn("stop_mm=0", cmd_exp)
        self.assertIn("vac_rearm=400", cmd_exp)
        self.assertIn("brush_rearm=150", cmd_exp)

    def test_stop_all_motion_avoids_backend_stop_deadlock(self):
        calls = []
        be = SimpleNamespace(
            uses_nav2_controller=True,
            send_velocity=lambda v, w: calls.append(("vel", v, w)),
            set_vacuum=lambda on: calls.append(("vac", on)),
            set_brush=lambda on: calls.append(("brush", on)),
            set_side_brush=lambda on: calls.append(("side", on)),
            stop=lambda: calls.append(("DEADLOCK_STOP",)),
        )
        owner = type("_O", (PathFollowerMixin,), {})()
        owner.backend = be
        owner._fp_gen = 1
        owner._follow_path_handle = None
        owner._stop_all_motion()
        self.assertNotIn(("DEADLOCK_STOP",), calls)
        self.assertIn(("vel", 0.0, 0.0), calls)
        self.assertIn(("vac", False), calls)
        self.assertIn(("brush", False), calls)

    def test_left_wall_ring_offset_stays_inside_room_and_bevel_flips(self):
        # Free room [10..20] x [10..20]
        mask = np.zeros((32, 32), dtype=bool)
        mask[10:21, 10:21] = True
        poly = [(10, 10), (20, 10), (20, 20), (10, 20)]
        loop_l = _clean_orthogonal_ring_rc(poly, inside_shift_cells=0.5, mask=mask, is_hole=False, res=0.05, wall_sensor="left")
        self.assertTrue(len(loop_l) >= 4)
        for r, c in loop_l:
            self.assertGreaterEqual(r, 10.5)
            self.assertLessEqual(r, 19.5)
            self.assertGreaterEqual(c, 10.5)
            self.assertLessEqual(c, 19.5)
        self.assertLess(_signed_world_area2(loop_l[:-1], is_rc=True), 0.0)

        # Bevel corner (two consecutive ~0.42 rad turns) flips inside <-> outside for left sensor
        wps = [
            {"x": 0.0, "y": 0.0},
            {"x": 0.5, "y": 0.0},
            {"x": 0.6, "y": -0.045},
            {"x": 0.65, "y": -0.145},
            {"x": 0.65, "y": -0.60},
        ]
        _annotate_edge_corners(wps, 0.06, 0.18, wall_sensor="left")
        self.assertEqual(wps[2].get("corner"), "inside")

    def test_validate_calibrated_kinematics_preserves_round_radius_and_left_lds_rays(self):
        base = {"chassis_shape": "round", "chassis_radius_m": 0.168}
        out = validate_calibrated_kinematics({"chassis_radius_m": 0.179}, base)
        self.assertEqual(out["chassis_radius_m"], 0.179)
        pts_l = [(90, 210, 100), (85, 211, 100), (95, 209, 100)]
        est = _right_wall_lds_estimate(pts_l, wall_sensor="left")
        self.assertAlmostEqual(est["d_half_w_est_m"], 0.21, delta=0.005)

    def test_remap_2cm_ir_hit_mirrors_for_left_wall_sensor(self):
        b = Remap2cmBuilder(resolution=0.02)
        b._alloc_grids(100, 100)
        b.ox, b.oy, b.initialized = -1.0, -1.0, True
        b.record_ir_sample(0.0, 0.0, 0.0, ir_mm=30.0, lds_mm=150.0, right_range_m=0.60, wall_zero_mm=0.0, d_half_w=0.168, wall_sensor="left")
        # Left side of robot at yaw=0 is +y (smaller row index in image)
        rs, _cs = np.nonzero(b.ir_passthrough_hits > 0)
        self.assertTrue(len(rs) > 0)
        self.assertLess(int(rs[0]), 50)

    def test_ensure_map_layers_regenerates_mismatched_shape_and_origin(self):
        with tempfile.TemporaryDirectory() as td:
            nav_pgm = os.path.join(td, "map.pgm")
            nav_yml = os.path.join(td, "map.yaml")
            Image.fromarray(np.full((40, 50), 254, dtype=np.uint8), mode="L").save(nav_pgm)
            with open(nav_yml, "w", encoding="utf-8") as fp:
                fp.write("image: map.pgm\nresolution: 0.05\norigin: [-1.0, -2.0, 0.0]\n")
            # Seed stale mismatched map_lidar
            Image.fromarray(np.full((10, 10), 254, dtype=np.uint8), mode="L").save(os.path.join(td, "map_lidar.pgm"))
            with open(os.path.join(td, "map_lidar.yaml"), "w", encoding="utf-8") as fp:
                fp.write("image: map_lidar.pgm\nresolution: 0.02\norigin: [0.0, 0.0, 0.0]\n")
            with patch.dict(os.environ, {"NEATO_HA_MIRROR_DIR": ""}):
                res = map_layers.ensure_map_layers(td)
            self.assertTrue(res["changed"])
            with Image.open(os.path.join(td, "map_lidar.pgm")) as im:
                self.assertEqual((im.height, im.width), (40, 50))

    def test_floor_switch_busy_blocks_when_docking_active(self):
        mgr = SimpleNamespace(docking_active=True, stack_mode="nav2")
        mission = SimpleNamespace(get_status=lambda: {"state": "idle"})
        self.assertTrue(_floor_switch_busy(mgr, mission))

    def test_dock_fallback_honors_preferred_side_and_lds_min_m(self):
        ranges = [float("inf")] * 360
        for d in range(268, 286):
            ranges[d] = 0.20
        for d in range(74, 92):
            ranges[d] = 0.35
        d_val, _ok, side = _try_fallback_sides(ranges, 0.0, False, preferred_side="left", lds_min_m=0.25)
        self.assertEqual(side, "left")
        self.assertIsNotNone(d_val)
        self.assertIsNone(measure_dock_from_scan(ranges, dock_rear_angle_deg=180.0, lds_min_m=0.50))

    def test_firmware_left_wall_symmetry_and_stop_dist_auto_guard(self):
        hdr = _read(os.path.join(REPO_ROOT, "config", "comp", "nav2_bridge", "00_header_and_types.h"))
        yml = _read(os.path.join(REPO_ROOT, "config", "comp", "nav2_bridge.yaml"))
        uart_h = _read(os.path.join(REPO_ROOT, "config", "comp", "nav2_bridge", "20_uart_and_sensors.h"))
        mot_h = _read(os.path.join(REPO_ROOT, "config", "comp", "nav2_bridge", "35_motion_control.h"))
        self.assertIn("NAV2_STOP_DIST_MM_AUTO", hdr)
        self.assertIn("#ifdef NAV2_STOP_DIST_MM_AUTO", yml)
        self.assertIn("scan_oth - side_s * fit_th", uart_h)
        self.assertIn("motion_profile == PROFILE_EDGE && wall_sensor_side != 0", mot_h)
        self.assertIn("w_t = side_s * w_t_away;", mot_h)
