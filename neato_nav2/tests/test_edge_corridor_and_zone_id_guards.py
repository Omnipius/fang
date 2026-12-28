# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for edge corridor geometry and zone ID guards."""

import asyncio
import os
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import chassis_geom as cg
from driver.auto_calibrator import _arc_min
from driver.bumper_sensors import BumperSensorsMixin
from driver.stripe_path_helpers import edge_hit_corridor
import map_yaml
from web import routes_control_helpers as rch
from web import routes_floors as rf
from web import routes_map as rm
from web import routes_zones as rz

class _BumperEscStub(BumperSensorsMixin):
    def __init__(self, kin: dict):
        self.kinematics = kin
        self.motion_profile = "edge"

class _JsonReqStub:
    def __init__(self, payload: dict, ctx: dict):
        self._payload = payload
        self.app = {"_rc_ctx": ctx}

    async def json(self):
        return self._payload

class TestEdgeCorridorAndZoneIdGuardsHomePortability(unittest.TestCase):
    def test_outline_persist_dirs_gates_on_ha_mirror_root_available(self):
        with patch("web.paths.ha_mirror_root_available", return_value=(False, "/homeassistant/neato_nav2")), \
                patch("web.paths.ha_floor_mirror_dir", return_value="/homeassistant/neato_nav2"):
            self.assertEqual(rm._outline_persist_dirs("/tmp/maps"), ("/tmp/maps",))
        with patch("web.paths.ha_mirror_root_available", return_value=(True, "/mnt/mir")), \
                patch("web.paths.ha_floor_mirror_dir", return_value="/mnt/mir"):
            self.assertEqual(rm._outline_persist_dirs("/tmp/maps"), ("/tmp/maps", "/mnt/mir"))

    def test_auto_cal_busy_checks_is_running_and_prefers_live(self):
        mgr = MagicMock()
        mgr.latest_status = {"busy": "auto_cal"}
        mgr.is_running.return_value = False
        self.assertFalse(rf._auto_cal_busy(mgr))
        mgr.is_running.return_value = True
        mgr.get_live_state.return_value = {"status": {"busy": None}}
        self.assertFalse(rf._auto_cal_busy(mgr))
        mgr.get_live_state.return_value = {"status": {"busy": "auto_cal"}}
        self.assertTrue(rf._auto_cal_busy(mgr))

    def test_map_yaml_top_level_indent_quoted_image_and_flow_header(self):
        meta = dict(map_yaml.DEFAULT_MAP_META)
        map_yaml._apply_line(meta, "  resolution: 0.25")
        self.assertAlmostEqual(meta["resolution"], 0.05)
        self.assertFalse(map_yaml._is_origin_header("  origin:"))
        lines_nested = ["metadata:", "  image: thumb.png", "resolution: 0.05"]
        self.assertEqual(map_yaml._find_image_line_idx(lines_nested), -1)
        lines_quoted = ['"image": old.pgm', "resolution: 0.05"]
        self.assertEqual(map_yaml._find_image_line_idx(lines_quoted), 0)
        self.assertEqual(map_yaml._replace_image_lines(lines_quoted, "map.pgm")[0], "image: map.pgm")
        lines_flow = ["%YAML 1.2", "--- {resolution: 0.05, origin: [0, 0, 0]}"]
        self.assertEqual(map_yaml._replace_image_lines(lines_flow, "map.pgm"), lines_flow)
        lines_bare = ["%YAML 1.2", "---", "resolution: 0.05"]
        self.assertEqual(map_yaml._replace_image_lines(lines_bare, "map.pgm"), ["%YAML 1.2", "---", "image: map.pgm", "resolution: 0.05"])

class TestEdgeCorridorAndZoneIdGuards(unittest.TestCase):
    def test_edge_hit_corridor_scales_with_d_half_w(self):
        self.assertIsNotNone(edge_hit_corridor(0.0, 0.19, 0.5, wall_side_sign=-1, d_half_w=0.22))
        self.assertIsNone(edge_hit_corridor(0.0, 0.19, 0.5, wall_side_sign=-1, d_half_w=0.168))

    def test_bumper_escape_thresholds_scale_with_turret_front(self):
        big = _BumperEscStub({"d_front_x": 0.22, "laser_x_offset": -0.10, "d_rear_r": 0.20})
        self.assertTrue(big._can_escape_back(True, False, {0: 0.30, 180: 0.80}, True, False))
        self.assertEqual(big._escape_drive_params(0, {0: 0.35})[0], 80)
        d3 = _BumperEscStub({"d_front_x": 0.1525, "laser_x_offset": -0.0929, "d_rear_r": 0.1836})
        d3.last_ranges = [0.23] * 360
        with patch.object(d3, "_score_escape_sectors", return_value={0: 1.0}):
            self.assertFalse(d3._execute_escape_direction({0: 0.23}, {0: 0.23}, False, False, False))

    def test_auto_cal_arc_min_enforces_hi_r_and_dshape_samples_rear_cx(self):
        self.assertEqual(_arc_min([99.0] * 360, 0, 10, lo_r=0.16, hi_r=5.0), 0.0)
        self.assertAlmostEqual(_arc_min([2.0] * 360, 0, 10, lo_r=0.16, hi_r=5.0), 2.0)
        pts = cg._d_shape_perimeter_points(0.15, 0.16, 0.28, corner_r=0.018)
        side_xs = [px for px, py in pts if abs(abs(py) - 0.16) < 1e-6]
        self.assertLessEqual(min(side_xs), -0.119)

    def test_calib_step_atomic_lock_and_routes_map_blocks_active_cal(self):
        mgr = MagicMock()
        mgr.is_running.return_value = False
        mgr.docking_active = False
        mgr.calibrator.active = True
        mission = MagicMock()
        mission.get_status.return_value = {"state": "idle"}
        rm._MAPPING_OP_LOCK.acquire()
        try:
            st, err, code = rch._start_calib_step_locked(mgr, mission, mgr.calibrator, "spin")
            self.assertIsNone(st)
            self.assertEqual(code, 409)
            self.assertIn("progress", err.lower())
        finally:
            rm._MAPPING_OP_LOCK.release()
        r_map = rm._start_mapping_mode_sync(mgr, mission, {"mode": "stock_clean"})
        self.assertEqual(r_map.get("_status"), 409)
        self.assertIn("calibration", r_map.get("message", "").lower())
        r_rem = rm._start_quiet_remap_locked(mgr, mission, {})
        self.assertEqual(r_rem.get("_status"), 409)

    def test_routes_zones_non_list_zone_ids_400_and_null_yaw_false(self):
        mgr = MagicMock()
        mission = MagicMock()
        async def _run():
            r1 = await rz._h_clean(mgr, mission, _JsonReqStub({"zone_ids": "kitchen"}, {}))
            r2 = await rz._h_clean(mgr, mission, _JsonReqStub({"zone_ids": 123}, {}))
            return r1.status, r2.status
        self.assertEqual(asyncio.run(_run()), (400, 400))
        _x, _y, _yaw, has_yaw = rch._parse_pose_req({"x": 1.0, "y": 2.0, "yaw": None}, True)
        self.assertFalse(has_yaw)
