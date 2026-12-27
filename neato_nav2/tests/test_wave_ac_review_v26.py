# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Regression tests for Wave AC (v26 adversarial review fixes)."""

import asyncio
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

_APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

import driver.auto_calibrator as ac
import driver.auto_calibrator_helpers as ach
import driver.bumper_recovery as br
import driver.bumper_tap_actions as bta
import driver.bumper_tap_actions_helpers as btah
import driver.corner_rotate as cr
import driver.esp_transport as et
import launch_geom as lg
import map_yaml as my
import map_yaml_helpers as myh
import mqtt_bridge as mb
import mqtt_discovery as md
import neato_driver as nd
import room_partition_helpers as rph
import web.routes_control as rc
import zones_manager as zm


class TestWaveACFirmwareAndYaml(unittest.TestCase):
    def test_firmware_headers_wave_ac(self):
        base = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "config", "comp", "nav2_bridge"))
        def _rd(name):
            with open(os.path.join(base, name), encoding="utf-8") as f:
                return f.read()
        self.assertIn("#include <cmath>", _rd("00_header_and_types.h"))
        h10 = _rd("10_lds_tap_and_transport.h")
        self.assertIn("d_rear_r + laser_x_offset", h10)
        self.assertIn("if (max_wall_mm <= min_wall_mm)", h10)
        self.assertIn("return false;", h10)
        self.assertIn("-(d_rear_r + 0.09f) - laser_x_offset", _rd("20_uart_and_sensors.h"))
        self.assertIn("lds_left_lat_m", _rd("35_motion_control.h"))
        self.assertIn("if (lds_max_mm <= lds_min_mm)", _rd("40_tcp_protocol.h"))

    def test_yaml_no_esc_carry_unicode_split_and_short_lds_bounds(self):
        with tempfile.TemporaryDirectory() as td:
            p1 = os.path.join(td, "a.yaml")
            with open(p1, "w", encoding="utf-8", newline="") as f:
                f.write('note: "foo\\\n"\nimage: real.pgm\nresolution: 0.02\n')
            parsed = my.parse_map_yaml(p1)
            p2 = os.path.join(td, "b.yaml")
            with open(p2, "w", encoding="utf-8", newline="") as f:
                f.write('note: "ok"\u2028image: u.pgm\u2028resolution: 0.03\n')
            up = my.parse_map_yaml(p2)
        self.assertEqual(parsed["image"], "real.pgm")
        self.assertEqual(parsed["resolution"], 0.02)
        self.assertEqual(up["image"], "u.pgm")
        self.assertEqual(up["resolution"], 0.03)
        sec = 'map_server:\n  yaml_filename: "p1\\\n"\n  use_sim_time: true\nfilter_mask_server:\n  yaml_filename: "k.yaml"\n'
        out = lg._replace_section_yaml_filename(sec, "map_server", "/data/m.yaml")
        self.assertIn("use_sim_time: true", out)
        self.assertIn('yaml_filename: "k.yaml"', out)
        nav = "footprint: \"[]\"\nlaser_min_range: 0.1\nlaser_max_range: 5.0\nraytrace_min_range: 0.1\nobstacle_min_range: 0.1\nraytrace_max_range: 4.5\nobstacle_max_range: 4.0\ninflation_radius: 0.2\n"
        short = lg._apply_nav2_overrides(nav, {"d_half_w": 0.16}, 0.80, 1.30)
        self.assertIn("raytrace_max_range: 0.90", short)
        self.assertIn("obstacle_max_range: 0.85", short)


class TestWaveACPortabilityAndZones(unittest.TestCase):
    def test_mqtt_safe_ids_nonlist_zones_and_floor_dedupe(self):
        disc = md.build_discovery_map(
            "p", "Bot", "1.0",
            {"cleaning_zones": None, "keepout_zones": [{"id": "a#b/c", "name": "Bad"}, {"id": "k1"}], "brush_off_zones": "bad"},
            floors=[{"name": "Main"}, {"name": "Main"}, None],
        )
        self.assertIn("homeassistant/switch/p/keepout_k1/config", disc)
        self.assertFalse(any("#" in k for k in disc))
        self.assertEqual(disc["homeassistant/select/p/floor/config"]["options"], ["Main"])
        self.assertEqual(mb.MqttBridge._valid_zone_id({"id": ".."}), "")
        self.assertEqual(mb.MqttBridge._valid_zone_id({"id": "a+b"}), "")

    def test_zones_update_only_and_malformed_entries(self):
        self.assertIsNone(rph.base_mask_for_divider(None, 10, 10, 0, 0, 0.05, 1, None, None))
        rph.raster_one_divider(0, "bad", None, [], None, 10, 10, 0, 0, 0.05, 1, 1, None, None, None)
        with tempfile.TemporaryDirectory() as td:
            z = zm.ZonesManager(os.path.join(td, "zones.json"))
            z.data["keepout_zones"] = ["bad", {"id": "k1", "name": "K", "polygon": [[0, 0], [1, 0], [1, 1]]}]
            z.data["cleaning_zones"] = ["bad", {"id": "c1", "name": "C", "polygon": [[0, 0], [1, 0], [1, 1]]}]
            self.assertEqual(z._find_idx_by_id(z.data["keepout_zones"], "k1"), 1)
            with self.assertRaises(KeyError):
                z.upsert_keepout({"id": "missing", "name": "No", "polygon": [[0, 0], [1, 0], [1, 1]]}, update_only=True)
            with self.assertRaises(ValueError):
                z.compile_keepout_mask({"width": 0, "height": 10, "resolution": 0.05, "origin": [0, 0, 0]}, os.path.join(td, "a.pgm"), os.path.join(td, "a.yaml"))
            with self.assertRaises(ValueError):
                z.compile_keepout_mask({"width": 10, "height": 10, "resolution": 0.05, "origin": [float("nan"), 0]}, os.path.join(td, "a.pgm"), os.path.join(td, "a.yaml"))

    def test_suction_preset_error_strips_internal_status(self):
        mgr = MagicMock()
        mgr.is_running.return_value = True
        mgr.call_driver.return_value = {"success": False, "message": "nope", "_status": 400}
        with patch.object(rc.web, "json_response", create=True, side_effect=lambda payload, status=200: types.SimpleNamespace(body=str(payload).encode("utf-8"), status=status)):
            resp, err = asyncio.run(rc._apply_suction_preset_driver(mgr, "eco"))
        self.assertIsNone(resp)
        self.assertEqual(err.status, 502)
        self.assertNotIn(b"_status", err.body)


class TestWaveACVacuumAndDriver(unittest.TestCase):
    def test_fail_closed_scans_cal_bounds_and_env(self):
        self.assertEqual(br.BumperRecoveryMixin._min_lidar_sector([float("inf")] * 360, -5, 5), 0.0)
        self.assertEqual(br.BumperRecoveryMixin._min_lidar_sector([6.0] * 360, -5, 5), 9.9)
        stub = cr.CornerRotateMixin()
        stub.last_ranges = []
        self.assertEqual(stub._rear_backup_for_bump(0.09, 0.09), 0.0)
        ctx = {"dist_goal": 0.05, "edge_corner_stop_d": 0.15, "front_min": 0.0, "t_front": 0.17, "ls_xy": (0, 0), "lidar_overshot": False, "bmask": 2}
        self.assertFalse(btah.edge_wall_stop_ok(ctx))
        self.assertFalse(bta.BumperTapActionsMixin._clean_wall_stop_reached(ctx))
        self.assertEqual(ac._PARAM_BOUNDS["turret_to_front_m"][0], 0.05)
        self.assertEqual(ac._PARAM_BOUNDS["turret_to_rear_m"][0], 0.05)
        called = []
        ach.apply_side_ir_if_ready(None, 0.12, 100.0, {}, {"d_half_w": 0.168, "laser_y_offset": 0.08, "wall_sensor": "left"}, 0.1, 5.0, None, lambda p, h: {"wall_sensor_zero_mm": 0.0}, None, lambda *a: called.append(a))
        self.assertTrue(called)
        with patch.dict(os.environ, {"NEATO_PORT": "bad", "NEATO_SIDE_BRUSH_ENABLED": ""}, clear=False):
            self.assertEqual(nd.NeatoDriver._env_port("NEATO_PORT", 9100), 9100)
            self.assertIsNone(et.EspTransportMixin._geom2_side_brush_arg(types.SimpleNamespace(side_brush_enabled=False)))


if __name__ == "__main__":
    unittest.main()
