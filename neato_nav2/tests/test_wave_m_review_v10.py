# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for Wave M fixes addressing all v10 adversarial findings."""

import asyncio
import math
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from driver import (  # noqa: E402
    auto_calibrator,
    bumper_sensors,
    bumper_sensors_helpers,
    chamfer_match,
    corner_rotate,
    frame_parser,
    localization_helpers,
    map_persistence,
    mapping_controller,
    motion_primitives,
    slam_realtime,
)
import furniture_map  # noqa: E402
from kinematics_calibrator_helpers import format_geom2_fields  # noqa: E402
import launch_geom  # noqa: E402
import map_layers  # noqa: E402
import spin_solver  # noqa: E402
from web import routes_map  # noqa: E402
from web import routes_zones  # noqa: E402


def _read_repo(rel_path: str) -> str:
    with open(os.path.join(REPO_DIR, rel_path), "r", encoding="utf-8") as fp:
        return fp.read()


class TestWaveMHomePortability(unittest.TestCase):
    def test_mirror_writes_map_yaml_and_hash_after_batch(self):
        with tempfile.TemporaryDirectory() as td:
            maps_d, mir_d = os.path.join(td, "maps"), os.path.join(td, "mir")
            os.makedirs(maps_d, exist_ok=True)
            os.makedirs(mir_d, exist_ok=True)
            with open(os.path.join(maps_d, "map.pgm"), "wb") as fp:
                fp.write(b"PGM")
            with open(os.path.join(maps_d, "map.yaml"), "w", encoding="utf-8") as fp:
                fp.write("resolution: 0.05\nnegate: 0\n")
            copied = []
            with patch.object(routes_map, "_copy_map_atomic", side_effect=lambda s, d: copied.append(os.path.basename(d))), \
                 patch("web.paths.write_mirror_hash") as mock_wh:
                routes_map._mirror_restored_layers(maps_d, mir_d)
            self.assertIn("map.yaml", copied)
            mock_wh.assert_called_once_with(maps_d, mir_d)

    def test_furniture_commit_hash_sync_and_three_mirror_gates(self):
        with tempfile.TemporaryDirectory() as td:
            mir_base = os.path.join(td, "neato_nav2")
            ha_floor = os.path.join(mir_base, "upstairs")
            maps_d = os.path.join(td, "maps")
            os.makedirs(maps_d, exist_ok=True)
            map_pgm = os.path.join(maps_d, "map.pgm")
            dock_cal = os.path.join(td, "dock_calibration.json")
            with patch.dict(os.environ, {"NEATO_HA_MIRROR_DIR": mir_base}, clear=False), \
                 patch("web.paths.active_paths", return_value={"map_pgm": map_pgm, "dock_cal_json": dock_cal}), \
                 patch("web.paths.ha_floor_mirror_dir", return_value=ha_floor), \
                 patch("web.paths.write_mirror_hash") as mock_wh:
                self.assertTrue(map_persistence._dock_mirror_needed(dock_cal))
                self.assertTrue(furniture_map._ha_mirror_matches(map_pgm, ha_floor))
                furniture_map._sync_mirror_hash_after_commit(True, map_pgm)
                mock_wh.assert_called_once_with(maps_d, ha_floor)
            mc = mapping_controller.MappingControllerMixin.__new__(mapping_controller.MappingControllerMixin)
            mc._write_map_dir = MagicMock()
            with patch.dict(os.environ, {"NEATO_HA_MIRROR_DIR": mir_base}, clear=False):
                mc._safe_write_ha_mirror(ha_floor, None, None, None, "")
            mc._write_map_dir.assert_called_once()

    def test_preview_and_simulate_do_not_overwrite_active_mission_preview(self):
        mgr = types.SimpleNamespace(last_preview={"orig": True})
        mission = MagicMock()
        mission.get_status.return_value = {"state": "running"}
        req = MagicMock()
        req.json = MagicMock(return_value=asyncio.sleep(0, result={}))

        async def _run():
            with patch.object(routes_zones, "_compute_preview", return_value={"new": True}), \
                 patch.object(routes_zones, "_compute_simulation", return_value={"preview": {"sim": True}}), \
                 patch.object(routes_zones.web, "json_response", create=True, side_effect=lambda payload, status=200: (payload, status)):
                await routes_zones._h_preview(mgr, mission, req)
                await routes_zones._h_simulate(mgr, mission, req)

        asyncio.run(_run())
        self.assertEqual(mgr.last_preview, {"orig": True})


class TestWaveMVacuumPortability(unittest.TestCase):
    def test_firmware_blind_sector_wall_side_and_bounds(self):
        hdr = _read_repo("config/comp/nav2_bridge/00_header_and_types.h")
        self.assertIn("inline bool is_pillar_blind_deg(int deg)", hdr)
        tap = _read_repo("config/comp/nav2_bridge/10_lds_tap_and_transport.h")
        self.assertIn("is_pillar_blind_deg(deg)", tap)
        sens = _read_repo("config/comp/nav2_bridge/20_uart_and_sensors.h")
        self.assertIn("fmaxf(0.06f, t_front - 0.105f)", sens)
        self.assertIn("if (wall_sensor_side != 0) cap_wall_sensor = true;", sens)
        self.assertIn("if (is_pillar_blind_deg(deg)) { lds_dist_mm[deg] = 0; continue; }", sens)
        proto = _read_repo("config/comp/nav2_bridge/40_tcp_protocol.h")
        self.assertIn("clampf(v, 0.08f, 0.60f)", proto)
        self.assertIn("clampf(v, -0.50f, 0.50f)", proto)
        self.assertIn("cap_wall_sensor = (wall_sensor_side != 0) && cap_analog;", proto)
        sched = _read_repo("config/comp/nav2_bridge/50_scheduler_and_wifi.h")
        self.assertIn("bool edge_wall_close = (wall_sensor_side != 0)", sched)
        self.assertEqual(auto_calibrator._PARAM_BOUNDS["laser_x_offset"], (-0.50, 0.50))

    def test_launch_geom_preserves_bumper_layer_zero_min_range(self):
        sample = "obstacle_layer:\n  scan:\n    obstacle_min_range: 0.16\nbumper_layer:\n  bumper_hits:\n    obstacle_min_range: 0.0\n"
        out = launch_geom._replace_yaml_scalar_gt(sample, "obstacle_min_range", "0.25", 0.0)
        self.assertIn("scan:\n    obstacle_min_range: 0.25", out)
        self.assertIn("bumper_hits:\n    obstacle_min_range: 0.0", out)

    def test_spin_solver_checks_encoder_sign_and_side_brush_zero_emitted(self):
        steps = [{"left_mm": 0, "right_mm": 0, "scan": []}, {"left_mm": 50, "right_mm": -50, "scan": []}]
        self.assertEqual(spin_solver._encoder_turn_sign(steps), -1.0)
        with patch.object(spin_solver, "_detect_spin_direction", return_value=True):
            with self.assertRaises(ValueError):
                spin_solver.solve_spin_kinematics([{"scan": [], "left_mm": 0, "right_mm": 0}] * 10)
        nk = {"wheel_base_m": 0.25, "d_front_x": 0.16, "d_half_w": 0.16, "d_rear_r": 0.16, "laser_x_offset": -0.05, "laser_y_offset": 0.0, "wall_sensor_zero_mm": 0.0}
        self.assertIn("side_brush=0", format_geom2_fields(nk, 0.24, 0.75, 0.1, 6.0, side_brush=False))

    def test_blind_sectors_chamfer_bounds_and_wall_zero_aux(self):
        ranges = [1.0] * 360
        kept = frame_parser.FrameParserMixin._mask_blind_sectors(ranges, [(10, 12)], 360)
        self.assertEqual(kept, 357)
        self.assertTrue(math.isinf(ranges[11]))
        r_big = [8.5] * 360
        pts = chamfer_match.ChamferMatchMixin._extract_chamfer_pts(r_big, step=3, min_range=0.10, max_range=10.0, blind_sectors=[(0, 30)])
        self.assertIsNotNone(pts)
        self.assertLess(pts[0].size, 120)
        mask = slam_realtime._valid_scan_mask(np.full(360, 1.0, dtype=np.float32), 5.0, None, min_range=0.16, blind_sectors=[(0, 9)])
        self.assertFalse(bool(mask[5]))
        nav_smap = {"h": 10, "w": 10}
        aux = localization_helpers.build_chamfer_aux_dict(nav_smap, 80.0, False, 0, None, d_half_w=0.168, wall_sensor="right", wall_zero_mm=50.0)
        self.assertIsNotNone(aux)
        self.assertAlmostEqual(aux["y"][0], -(0.168 + 0.030), places=4)

    def test_bumper_coords_scale_with_chassis_and_ros2_motion_reason(self):
        pts_sm = bumper_sensors_helpers.side_bumper_pts(1, "clean", d_front_x=0.12, d_half_w=0.12)
        self.assertAlmostEqual(pts_sm[0][0], 0.06, places=3)
        self.assertAlmostEqual(pts_sm[0][1], 0.132, places=3)
        drv = bumper_sensors.BumperSensorsMixin.__new__(bumper_sensors.BumperSensorsMixin)
        drv.kinematics = {"chassis_shape": "round", "chassis_radius_m": 0.12}
        drv.motion_profile = "clean"
        drv._classify_front_bumper_differential = lambda m, lead_bit=None, diff_ms=None: {"kind": "side", "side_sign": 1, "diff_ratio": 0.0}
        self.assertAlmostEqual(drv._bumper_local_points(1)[0][1], 0.132, places=3)
        mp = motion_primitives.MotionPrimitivesMixin.__new__(motion_primitives.MotionPrimitivesMixin)
        mp.backend = types.SimpleNamespace(uses_nav2_controller=True)
        self.assertIn("ros2_cmd_vel", mp._motion_abort_reason())
        cr = corner_rotate.CornerRotateMixin.__new__(corner_rotate.CornerRotateMixin)
        cr.backend = mp.backend
        self.assertIn("ros2_cmd_vel", cr.execute_rotate_primitive(0.0)["message"])


if __name__ == "__main__":
    unittest.main()
