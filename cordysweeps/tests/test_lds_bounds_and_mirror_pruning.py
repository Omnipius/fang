# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for LDS range bounds and mirror companion pruning."""

import os
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from driver import auto_calibrator, dock_geometry, esp_transport, geom_utils, robot_backend, slam_realtime  # noqa: E402
from driver import map_persistence  # noqa: E402
from driver import slam_2cm_feed  # noqa: E402
from kinematics_calibrator_helpers import format_geom2_fields  # noqa: E402
import map_yaml  # noqa: E402
import room_partition  # noqa: E402
from web import config as web_config  # noqa: E402
from web import mission_helpers_ops  # noqa: E402
from web import paths as web_paths  # noqa: E402
from web import routes_floors  # noqa: E402
from web import standby_helpers  # noqa: E402

class TestLdsBoundsAndMirrorPruningVacuumPortability(unittest.TestCase):
    def test_standby_tcp_poll_imports_correct_module(self):
        mgr = types.SimpleNamespace(last_known_fuel_pct=None, last_known_raw_fuel_pct=None, last_known_ext_pwr=None, last_known_charging=None, standby_fuel_live=False)
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {"NEATO_DATA_DIR": td}), \
             patch.object(mission_helpers_ops, "poll_charger_via_tcp", return_value={"FuelPercent": "77.0", "ExtPwrPresent": "1", "ChargingActive": "0"}):
            standby_helpers._refresh_tcp_standby(mgr, 10.0)
        self.assertEqual(mgr.last_known_raw_fuel_pct, 77.0)
        self.assertTrue(0.0 < mgr.last_known_fuel_pct <= 100.0)
        self.assertEqual(mgr.last_known_ext_pwr, 1)
        self.assertEqual(mgr.last_known_charging, 0)

    def test_deskew_and_tilt_respect_custom_lds_bounds(self):
        ranges = [float("inf")] * 360
        ranges[0] = 0.10
        ranges[90] = 6.50
        lx, ly, rs, _ = slam_realtime.deskew_scan_points(ranges, 0.0, 0.0, 5.0, False, min_range=0.08, max_range=8.0)
        self.assertEqual(lx.size, 2)
        self.assertAlmostEqual(float(rs[0]), 0.10, places=3)
        self.assertAlmostEqual(float(rs[1]), 6.50, places=3)
        filt, _drop, _cr, _cnt = geom_utils.filter_scan_by_tilt(ranges, 2.0, 0.0, r_min=0.08, r_max=8.0)
        self.assertTrue(np.isfinite(filt[0]))
        self.assertTrue(np.isfinite(filt[90]))

    def test_slam_2cm_feed_forwards_lds_bounds(self):
        drv = types.SimpleNamespace(lds_hz=5.0, lds_min_range_m=0.09, lds_max_range_m=7.5, kinematics={})
        with patch.object(slam_2cm_feed, "deskew_scan_points", return_value=(np.array([]), np.array([]), np.array([]), np.array([]))) as mock_ds:
            slam_2cm_feed._deskew_for_driver(drv, [1.0] * 360, 0.0, 0.0, None)
        self.assertEqual(mock_ds.call_args.kwargs["min_range"], 0.09)
        self.assertEqual(mock_ds.call_args.kwargs["max_range"], 7.5)

    def test_tier2_restore_handles_side_brush(self):
        sent = []
        drv = esp_transport.EspTransportMixin.__new__(esp_transport.EspTransportMixin)
        drv.bridge_caps = {"side_brush": True}
        drv.side_brush_enabled = True
        drv.side_brush_on = False
        drv._send_line = lambda s: (sent.append(s), True)[1]
        drv._restore_tier2_motors(False, False, True)
        self.assertTrue(drv.side_brush_on)
        self.assertIn("#SIDE_BRUSH 100", sent)
        drv.bridge_caps = {"side_brush": False}
        drv._restore_tier2_motors(False, False, True)
        self.assertFalse(drv.side_brush_on)

    def test_geom2_emits_blind_sectors_and_auto_cal_bounds(self):
        nk = {"wheel_base_m": 0.25, "d_front_x": 0.20, "d_half_w": 0.22, "d_rear_r": 0.24, "laser_x_offset": -0.05, "laser_y_offset": 0.0, "wall_sensor_zero_mm": 0.0, "blind_sectors_deg": []}
        cmd = format_geom2_fields(nk, 0.24, 0.75, 0.08, 8.0)
        self.assertIn("p0_lo=-1 p0_hi=-1 p1_lo=-1 p1_hi=-1", cmd)
        cand = auto_calibrator.validate_calibrated_kinematics({"turret_to_front_m": 0.42, "turret_to_rear_m": 0.34}, nk)
        self.assertEqual(cand["turret_to_front_m"], 0.42)
        self.assertEqual(cand["turret_to_rear_m"], 0.34)

    def test_estimate_side_dock_wall_and_ros_battery_charging(self):
        ranges = [float("inf")] * 360
        for d in range(250, 290):
            ranges[d] = 0.35 / max(0.2, -np.sin(np.radians(d)))
        self.assertIsNotNone(dock_geometry.estimate_side_dock_wall(ranges, lds_min_m=0.10))
        drv = types.SimpleNamespace(raw_fuel_pct=None, fuel_pct=None, fuel_valid=False, ext_pwr=0, charging_active=False)
        be = robot_backend.StandardRos2Backend(drv)
        be.ingest_external_battery(types.SimpleNamespace(percentage=0.82, power_supply_status=1))
        self.assertEqual(drv.ext_pwr, 1)
        self.assertTrue(drv.charging_active)
        be.ingest_external_battery(types.SimpleNamespace(percentage=1.0, power_supply_status=4))
        self.assertEqual(drv.ext_pwr, 1)
        self.assertFalse(drv.charging_active)

class TestLdsBoundsAndMirrorPruningHomePortability(unittest.TestCase):
    def test_mirror_sync_overwrites_and_prunes_stale_files(self):
        with tempfile.TemporaryDirectory() as td:
            maps_d, floor_d, mir_d = os.path.join(td, "maps"), os.path.join(td, "floor"), os.path.join(td, "mir")
            for d in (maps_d, floor_d, mir_d):
                os.makedirs(d, exist_ok=True)
            with open(os.path.join(maps_d, "map.pgm"), "wb") as fp:
                fp.write(b"OLD")
            with open(os.path.join(maps_d, "map.yaml"), "w", encoding="utf-8") as fp:
                fp.write("resolution: 0.05\n")
            with open(os.path.join(maps_d, "furniture_outlines.json"), "w", encoding="utf-8") as fp:
                fp.write("{}")
            with open(os.path.join(mir_d, "map.pgm"), "wb") as fp:
                fp.write(b"NEW_MAP")
            with open(os.path.join(mir_d, "map.yaml"), "w", encoding="utf-8") as fp:
                fp.write("resolution: 0.02\n")
            self.assertTrue(web_paths.sync_floor_mirror_if_changed(maps_d, floor_d, mir_d))
            with open(os.path.join(maps_d, "map.pgm"), "rb") as fp:
                self.assertEqual(fp.read(), b"NEW_MAP")
            self.assertFalse(os.path.exists(os.path.join(maps_d, "furniture_outlines.json")))

    def test_empty_bridge_switch_no_cross_robot_fallback(self):
        with patch.object(web_config, "BRIDGE_SWITCH", ""), patch.object(web_config, "SUPERVISOR_TOKEN", "tok"):
            self.assertEqual(web_config._fallback_entity_id("button", "clear_errors"), "")
            self.assertFalse(web_config._ha_press_button(""))
            runner = types.SimpleNamespace(mgr=types.SimpleNamespace(robot_host="10.0.0.5", robot_port=9100))
            fake_os = types.SimpleNamespace(environ={"SUPERVISOR_TOKEN": "tok"})
            self.assertTrue(mission_helpers_ops._should_poll_tcp(runner, fake_os))

    def test_room_partition_prefers_custom_name_and_guards_meta(self):
        existing = [
            {"id": "room_1", "name": "Room 1", "anchor": [1.0, 1.0]},
            {"id": "dining_room", "name": "Dining Room", "anchor": [1.2, 1.2]},
        ]
        mask = np.ones((80, 80), dtype=bool)
        meta = {"resolution": 0.05, "origin": [0.0, 0.0, 0.0]}
        chosen = room_partition._match_room_label(mask, existing, set(), meta)
        self.assertEqual(chosen["name"], "Dining Room")
        self.assertEqual(room_partition.partition_rooms_data({}, {}, "nonexistent.pgm", lambda s, d: s, lambda s, u: s), [])

    def test_map_yaml_malformed_and_display_invalidation_and_makedirs(self):
        with tempfile.TemporaryDirectory() as td:
            yml = os.path.join(td, "map.yaml")
            pgm = os.path.join(td, "map.pgm")
            disp = os.path.join(td, "map_display.pgm")
            with open(yml, "w", encoding="utf-8") as fp:
                fp.write("resolution: bad\norigin: [not_json\nnegate: 1\n")
            parsed = map_yaml.parse_map_yaml(yml)
            self.assertEqual(parsed["resolution"], 0.05)
            Image.fromarray(np.full((10, 10), 254, dtype=np.uint8)).save(pgm)
            Image.fromarray(np.full((10, 10), 100, dtype=np.uint8)).save(disp)
            self.assertTrue(map_yaml.normalize_ros_map(pgm, yml))
            self.assertFalse(os.path.exists(disp))
            nested = os.path.join(td, "a", "b", "dock.json")
            map_persistence._atomic_write_json(nested, {"ok": True})
            self.assertTrue(os.path.isfile(nested))

    def test_floor_reload_recomputes_rooms_when_empty(self):
        mgr = types.SimpleNamespace(meta={}, zones_mgr=None, mqtt_bridge=None, _last_pose_save_ts=0.0, _last_saved_pose=None)
        fake_zm = MagicMock()
        fake_zm.get_all.return_value = {"cleaning_zones": []}
        fp = {"maps_dir": "/tmp", "floor_dir": "/tmp", "map_pgm": "/tmp/m.pgm", "map_yaml": "/tmp/m.yaml", "zones_json": "/tmp/z.json", "keepout_pgm": "/tmp/k.pgm", "keepout_yaml": "/tmp/k.yaml", "last_pose_json": "/tmp/p.json"}
        with patch.object(routes_floors, "_load_floor_meta", return_value=({"has_real_map": True, "width": 100, "height": 100, "resolution": 0.05, "origin": [0, 0, 0]}, False)), \
             patch.object(routes_floors, "ZonesManager", return_value=fake_zm):
            routes_floors._reload_mgr_for_floor(mgr, fp, mission=None, floor_id="f1")
        fake_zm.recompute_rooms.assert_called_once()

if __name__ == "__main__":
    unittest.main()
