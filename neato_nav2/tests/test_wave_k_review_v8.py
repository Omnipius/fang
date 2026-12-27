# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for Wave K fixes addressing all v8 adversarial findings."""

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
    bumper_context,
    bumper_recovery,
    driver_services,
    live_env_helpers,
    mapping_controller,
    remap_2cm_builder,
    robot_backend,
)
from kinematics_calibrator_helpers import (  # noqa: E402
    angle_in_blind_sectors,
    format_geom2_fields,
)
import map_layers  # noqa: E402
import map_yaml  # noqa: E402
from web import config as web_config  # noqa: E402
from web import paths as web_paths  # noqa: E402
from web import routes_control_helpers  # noqa: E402
from web import routes_map  # noqa: E402
from web import standby_helpers  # noqa: E402


def _read_repo(rel_path: str) -> str:
    with open(os.path.join(REPO_DIR, rel_path), "r", encoding="utf-8") as fp:
        return fp.read()


class TestWaveKFirmware(unittest.TestCase):
    def test_firmware_blind_sectors_side_brush_slow_start_and_wb(self):
        hdr = _read_repo("config/comp/nav2_bridge/00_header_and_types.h")
        self.assertIn("pillar_blind_lo[4] = {248, 294, -1, -1};", hdr)
        self.assertIn("pillar_blind_hi[4] = {258, 302, -1, -1};", hdr)
        lds = _read_repo("config/comp/nav2_bridge/10_lds_tap_and_transport.h")
        self.assertIn("side_brush_rpm_seen = false;", lds)
        self.assertIn("side_brush_ma_seen = false;", lds)
        sens = _read_repo("config/comp/nav2_bridge/20_uart_and_sensors.h")
        self.assertIn("for (int i = 0; i < 4; ++i)", sens)
        self.assertIn("(lo <= hi) ? (deg >= lo && deg <= hi) : (deg >= lo || deg <= hi)", sens)
        mot = _read_repo("config/comp/nav2_bridge/35_motion_control.h")
        self.assertIn("fmaxf(clean_prof ? 0.50f : 0.44f, front_stop + (clean_prof ? 0.25f : 0.20f))", mot)
        proto = _read_repo("config/comp/nav2_bridge/40_tcp_protocol.h")
        self.assertIn("clampf(v, 0.15f, 0.45f)", proto)
        self.assertIn("clampf(wb, 0.15f, 0.45f)", proto)
        self.assertIn("p[1] >= '0' && p[1] <= '3'", proto)


class TestWaveKVacuumPortability(unittest.TestCase):
    def test_blind_sectors_wraparound_and_four_slots(self):
        sectors = [(350, 10), (90, 95), (180, 185), (270, 275)]
        self.assertTrue(angle_in_blind_sectors(355, sectors))
        self.assertTrue(angle_in_blind_sectors(5, sectors))
        self.assertFalse(angle_in_blind_sectors(20, sectors))
        nk = {
            "wheel_base_m": 0.40,
            "d_front_x": 0.20,
            "d_half_w": 0.22,
            "d_rear_r": 0.24,
            "laser_x_offset": -0.05,
            "laser_y_offset": 0.0,
            "wall_sensor_zero_mm": 0.0,
            "blind_sectors_deg": sectors,
        }
        cmd = format_geom2_fields(nk, 0.24, 0.75, 0.08, 8.0)
        self.assertIn("p3_lo=270 p3_hi=275", cmd)
        self.assertEqual(auto_calibrator._PARAM_BOUNDS["wheel_base_m"], (0.15, 0.45))

    def test_lds_bounds_threaded_across_live_env_bumper_and_remap(self):
        ranges = [float("inf")] * 360
        ranges[0] = 0.10
        degs = np.arange(360, dtype=np.int32)
        smap = {"h": 100, "w": 100, "res": 0.05, "ox": -2.5, "oy": -2.5}
        rs, *_ = live_env_helpers.project_scan_hits(ranges, 0.0, 0.0, 0.0, 0.0, 0.0, smap, 5.0, degs, min_r=0.08)
        self.assertEqual(rs.size, 1)
        self.assertAlmostEqual(float(rs[0]), 0.10, places=3)
        self.assertAlmostEqual(
            bumper_recovery.BumperRecoveryMixin._min_lidar_sector(ranges, -5, 5, lds_min_m=0.08, lds_max_m=8.0),
            0.10,
            places=3,
        )
        ranges[270] = 0.12
        pt = bumper_context.side_ray_to_pt(ranges, 270, -1, 0.0, 0.12, lds_min_m=0.08, lds_max_m=8.0)
        self.assertIsNotNone(pt)
        b_rng = [0.09 if d < 20 else float("inf") for d in range(360)]
        b = remap_2cm_builder.Remap2cmBuilder(resolution=0.02, pad_m=0.50)
        ok = b.integrate_scan(None, b_rng, 0.0, 0.0, 0.0, laser_x=0.0, laser_y=0.0, min_range=0.08, max_range=8.0)
        self.assertTrue(ok)
        self.assertGreater(b.scan_count, 0)

    def test_mapping_controller_forwards_lds_min_range(self):
        mc = mapping_controller.MappingControllerMixin.__new__(mapping_controller.MappingControllerMixin)
        mc.lds_min_range_m = 0.09
        with patch.object(mapping_controller, "estimate_rear_dock_angle", return_value=180.0) as mock_rear, \
             patch.object(mapping_controller, "estimate_side_dock_wall", return_value=None) as mock_side:
            mc._compute_dock_calibration([1.0] * 360)
        self.assertEqual(mock_rear.call_args.kwargs["lds_min_m"], 0.09)
        self.assertEqual(mock_side.call_args.kwargs["lds_min_m"], 0.09)

    def test_ros_battery_not_charging_preserves_ext_pwr(self):
        drv = types.SimpleNamespace(raw_fuel_pct=None, fuel_pct=None, fuel_valid=False, ext_pwr=1, charging_active=True)
        be = robot_backend.StandardRos2Backend(drv)
        be.ingest_external_battery(types.SimpleNamespace(percentage=0.95, power_supply_status=3))
        self.assertEqual(drv.ext_pwr, 1)
        self.assertFalse(drv.charging_active)
        be.ingest_external_battery(types.SimpleNamespace(percentage=0.90, power_supply_status=2))
        self.assertEqual(drv.ext_pwr, 0)
        self.assertFalse(drv.charging_active)

    def test_srv_stop_stops_frontier_explorer(self):
        drv = driver_services.DriverServicesMixin.__new__(driver_services.DriverServicesMixin)
        drv.cancel_active_goal = MagicMock()
        drv._frontier_explorer = MagicMock()
        drv.busy_maneuver = "x"
        drv.sock = None
        res = types.SimpleNamespace(success=False, message="")
        with patch.object(driver_services, "maybe_backend_trigger", return_value=False):
            drv.srv_stop(None, res)
        drv._frontier_explorer.stop.assert_called_once()


class TestWaveKHomeAndUiMeta(unittest.TestCase):
    def test_normalize_refreshes_companions_and_raw_backup(self):
        with tempfile.TemporaryDirectory() as td:
            pgm = os.path.join(td, "map.pgm")
            raw = os.path.join(td, "map.raw.pgm")
            yml = os.path.join(td, "map.yaml")
            for name in ("map_display.pgm", "map_lidar.pgm", "map_lidar.yaml", "map_ir.pgm", "map_ir.yaml"):
                with open(os.path.join(td, name), "wb") as fp:
                    fp.write(b"stale")
            Image.fromarray(np.full((8, 8), 254, dtype=np.uint8)).save(pgm)
            with open(raw, "wb") as fp:
                fp.write(b"old-raw")
            with open(yml, "w", encoding="utf-8") as fp:
                fp.write("resolution: 0.05\norigin: [0.0, 0.0, 0.0]\nnegate: 1\n")
            self.assertTrue(map_yaml.normalize_ros_map(pgm, yml))
            for name in ("map_display.pgm", "map_lidar.pgm", "map_lidar.yaml", "map_ir.pgm", "map_ir.yaml"):
                self.assertFalse(os.path.exists(os.path.join(td, name)))
            with open(pgm, "rb") as f1, open(raw, "rb") as f2:
                self.assertEqual(f1.read(), f2.read())

    def test_mirror_restore_and_sync_seed_raw_and_prune_dock_posegraph(self):
        with tempfile.TemporaryDirectory() as td:
            maps_d, floor_d, mir_d = os.path.join(td, "maps"), os.path.join(td, "floor"), os.path.join(td, "mir")
            for d in (maps_d, floor_d, mir_d):
                os.makedirs(d, exist_ok=True)
            for name, data in (("map.pgm", b"NEW"), ("map.yaml", b"resolution: 0.05\n")):
                with open(os.path.join(mir_d, name), "wb") as fp:
                    fp.write(data)
            with open(os.path.join(maps_d, "map.posegraph"), "wb") as fp:
                fp.write(b"pg")
            with open(os.path.join(floor_d, "dock_calibration.json"), "w", encoding="utf-8") as fp:
                fp.write("{}")
            self.assertTrue(web_paths.sync_floor_mirror_if_changed(maps_d, floor_d, mir_d))
            self.assertFalse(os.path.exists(os.path.join(maps_d, "map.posegraph")))
            self.assertFalse(os.path.exists(os.path.join(floor_d, "dock_calibration.json")))
            self.assertTrue(os.path.isfile(os.path.join(maps_d, "map.raw.pgm")))
            with patch.object(routes_map, "_copy_map_atomic") as mock_cp, \
                 patch.object(web_paths, "write_mirror_hash") as mock_wh:
                with open(os.path.join(maps_d, "map.pgm"), "wb") as fp:
                    fp.write(b"RESTORED")
                routes_map._mirror_restored_layers(maps_d, mir_d)
                self.assertTrue(mock_cp.called)
                mock_wh.assert_called_once_with(maps_d, mir_d)

    def test_ha_get_state_empty_entity_and_standby_env_target(self):
        with patch.object(web_config, "SUPERVISOR_TOKEN", "tok"), \
             patch.object(web_config, "supervisor_json") as mock_sup:
            self.assertEqual(web_config._ha_get_state(""), "")
            mock_sup.assert_not_called()
        with patch.dict(os.environ, {"NEATO_HA_FUEL_ENTITY": "sensor.vac_batt"}, clear=False):
            self.assertTrue(standby_helpers._has_ha_standby_target(""))
        self.assertFalse(standby_helpers._has_ha_standby_target(""))

    def test_map_layers_default_active_paths_and_meta_includes_chassis_fields(self):
        with tempfile.TemporaryDirectory() as td:
            with patch.object(web_paths, "active_paths", return_value={"maps_dir": td}):
                self.assertEqual(map_layers._default_sensor_features_path(None), os.path.join(td, "sensor_features.json"))
                self.assertEqual(map_layers.ensure_map_layers(None), {"ok": False})
        mgr = types.SimpleNamespace(stack_mode="standby")
        kin = {"chassis_shape": "round", "chassis_radius_m": 0.19, "wall_sensor": "left"}
        with patch.object(routes_control_helpers, "pick_active_meta", return_value={"width": 100, "height": 100, "resolution": 0.05, "origin": [0, 0, 0]}), \
             patch.object(routes_control_helpers, "load_furniture_outlines", return_value=[]), \
             patch.object(routes_control_helpers, "compute_dock_meta", return_value=None), \
             patch("kinematics_calibrator.load_kinematics", return_value=kin):
            out = routes_control_helpers.live_or_static_meta(mgr)
        self.assertEqual(out["chassis_shape"], "round")
        self.assertEqual(out["chassis_radius_m"], 0.19)
        self.assertEqual(out["wall_sensor"], "left")


if __name__ == "__main__":
    unittest.main()
