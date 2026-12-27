# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Regression tests for Wave AD (v27 adversarial review fixes)."""

import asyncio
import json
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

_APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

import chassis_geom as cg
import driver.auto_calibrator_helpers as ach
import driver.dock_controller as dc
import kinematics_calibrator_helpers as kch
import launch_geom as lg
import mqtt_bridge as mb
import mqtt_discovery as md
import neato_driver as nd
import room_partition as rp
import room_partition_helpers as rph
import web.config as wcfg
import web.routes_control_helpers as rch
import web.routes_zones as rz
import zones_manager as zm


class TestWaveADFirmwareAndLaunch(unittest.TestCase):
    def test_firmware_headers_wave_ad(self):
        base = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "config", "comp", "nav2_bridge"))
        def _rd(name):
            with open(os.path.join(base, name), encoding="utf-8") as f:
                return f.read()
        self.assertIn("lds_left_lat_m", _rd("00_header_and_types.h"))
        self.assertIn("out_conf = 0.0f;", _rd("10_lds_tap_and_transport.h"))
        h20 = _rd("20_uart_and_sensors.h")
        self.assertIn("fb_x_min", h20)
        self.assertIn("lds_left_lat_m = ml_lat;", h20)
        self.assertIn("lds_front_m = lds_left_m = lds_right_m = lds_rear_m = 9.9f;", h20)
        h35 = _rd("35_motion_control.h")
        self.assertIn("t_front + 0.295f", h35)
        self.assertIn("lds_left_lat_m < nudge_near", h35)
        h50 = _rd("50_scheduler_and_wifi.h")
        self.assertIn("t_front + 0.235f", h50)
        self.assertIn("t_front + 0.155f", h50)

    def test_launch_geom_unicode_split_and_config_env_port(self):
        txt = 'map_server:\u2028  yaml_filename: "old.yaml"\n'
        out = lg._replace_section_yaml_filename(txt, "map_server", "/m.yaml")
        self.assertIn('"/m.yaml"', out)
        with patch.dict(os.environ, {"NEATO_PORT": "bad"}, clear=False):
            self.assertEqual(wcfg._env_port("NEATO_PORT", 9100), 9100)
        with patch.dict(os.environ, {"NEATO_PORT": "99999"}, clear=False):
            self.assertEqual(wcfg._env_port("NEATO_PORT", 9100), 9100)
        self.assertFalse(rch._live_meta_valid({"width": True, "height": 10, "resolution": 0.05, "origin": [0, 0]}))
        self.assertTrue(rch._live_meta_valid({"width": 10, "height": 10, "resolution": 0.05, "origin": [0, 0]}))


class TestWaveADMqttZonesAndPartition(unittest.TestCase):
    def test_mqtt_nondict_zones_and_all_collision(self):
        disc = md.build_discovery_map("p", "Bot", "1.0", None)
        self.assertIn("homeassistant/button/p/clean_all/config", disc)
        disc2 = md.build_discovery_map("p", "Bot", "1.0", {"cleaning_zones": [{"id": "all", "name": "All"}]})
        self.assertEqual(disc2["homeassistant/button/p/clean_all/config"]["command_topic"], "p/cmd/clean_all")
        self.assertIn("homeassistant/button/p/clean_zone_all/config", disc2)
        self.assertEqual(zm._slugify("All", "room"), "room_all")

    def test_zones_update_only_bool_loading_and_meta_validation(self):
        self.assertFalse(rph._is_finite_xy([True, 1.0]))
        self.assertEqual(rph._divider_pts_if_valid({"points": [["bad", 0], [1, 2]]}), [])
        self.assertIsNone(rp._label_anchor_eligible(0, "bad", set()))
        self.assertFalse(rp._is_custom_room_name(None))
        with tempfile.TemporaryDirectory() as td:
            zp = os.path.join(td, "zones.json")
            with open(zp, "w", encoding="utf-8") as f:
                json.dump({"keepout_zones": None, "cleaning_zones": None, "room_dividers": "bad"}, f)
            z = zm.ZonesManager(zp)
            self.assertEqual(z.data["keepout_zones"], [])
            self.assertEqual(z.data["room_dividers"], [])
            self.assertEqual(z._poly_centroid([None, [True, 1]]), [0.0, 0.0])
            with self.assertRaises(ValueError):
                z.compile_keepout_mask({"width": True, "height": 10, "resolution": 0.05, "origin": [0, 0]}, os.path.join(td, "k.pgm"), os.path.join(td, "k.yaml"))
            with self.assertRaises(ValueError):
                z.compile_keepout_mask({}, os.path.join(td, "k.pgm"), os.path.join(td, "k.yaml"))
            req = types.SimpleNamespace(read=None, json=lambda: asyncio.sleep(0, result={"name": "N", "polygon": [[0, 0], [1, 0], [1, 1]], "update_only": "false"}))
            mgr = types.SimpleNamespace(zones_mgr=z, sync_keepout_mask=lambda: {"nav2_reload_ok": True}, mqtt_bridge=None, zones_version=0)
            with patch.object(rz.web, "json_response", create=True, side_effect=lambda payload, status=200: types.SimpleNamespace(body=payload, status=status)):
                resp = asyncio.run(rz._h_keepout_upsert(mgr, req))
            self.assertEqual(resp.status, 200)
            self.assertTrue(resp.body["success"])


class TestWaveADVacuumAndBounds(unittest.TestCase):
    def test_dock_pull_fail_closed_cal_ext_and_bounds(self):
        stub = dc.DockControllerMixin()
        stub.last_ranges = []
        self.assertEqual(stub._cap_pull_forward_mm(300), 0)
        stub.last_ranges = [float("nan")] * 360
        self.assertEqual(stub._cap_pull_forward_mm(300), 0)
        self.assertEqual(cg.turret_extent_rear_m({"turret_to_rear_m": 0.02}), 0.05)
        out = dict(d_front_x=0.10, d_half_w=0.10, d_rear_r=0.10, chassis_radius_m=0.10, laser_x_offset=-0.09, chassis_shape="d_shape", wall_sensor="right")
        kch.sync_derived_turret_dims(out)
        self.assertEqual(out["turret_to_rear_m"], 0.05)
        seen = {}
        ach.apply_side_ir_if_ready(
            None, 0.65, 100.0, {}, {"d_half_w": 0.45, "laser_y_offset": 0.20, "wall_sensor": "right"}, 0.1, 5.0,
            None, lambda p, h: {"wall_sensor_zero_mm": 0.0}, None, lambda *a: seen.setdefault("log", a),
        )
        self.assertIn("log", seen)


if __name__ == "__main__":
    unittest.main()
