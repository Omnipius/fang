# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Focused tests for multi-floor isolation, map normalization, and MQTT floor select."""

import asyncio
import math
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from ros_stubs import install_ros_stubs

install_ros_stubs()

import launch_geom
import map_polish
import map_yaml
import mqtt_discovery as md
from mqtt_bridge import MqttBridge
from web import paths as wp, routes_floors as rf

class _FakeReq:
    def __init__(self, body=None, match_info=None):
        self._body = body or {}
        self.match_info = match_info or {}

    async def json(self):
        return self._body

class TestMultifloorMirrorAndMqttSelect(unittest.TestCase):
    def test_is_placeholder_and_normalize_ros_map(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            pgm = os.path.join(td, "map.pgm")
            yml = os.path.join(td, "map.yaml")
            blank = np.full((160, 160), 254, dtype=np.uint8)
            blank[0, :] = blank[-1, :] = blank[:, 0] = blank[:, -1] = 0
            Image.fromarray(blank, mode="L").save(pgm)
            self.assertTrue(map_yaml.is_placeholder_map(pgm))
            blank[40:60, 40:42] = 0
            Image.fromarray(blank, mode="L").save(pgm)
            self.assertFalse(map_yaml.is_placeholder_map(pgm))

 # Negated + rotated map
            arr = np.full((20, 30), 20, dtype=np.uint8)
            arr[2:18, 2:28] = 10
            arr[5, 5:15] = 240
            Image.fromarray(arr, mode="L").save(pgm)
            with open(yml, "w", encoding="utf-8") as fp:
                fp.write(f"image: map.pgm\nresolution: 0.05\norigin: [1.0, 2.0, {math.pi / 2:.6f}]\nnegate: 1\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
            self.assertTrue(map_yaml.normalize_ros_map(pgm, yml))
            meta = map_yaml.parse_map_yaml(yml)
            self.assertEqual(meta["negate"], 0)
            self.assertAlmostEqual(meta["origin_yaw"], 0.0, places=4)
            self.assertFalse(map_yaml.normalize_ros_map(pgm, yml))
            with Image.open(pgm) as im:
                norm_arr = np.array(im.convert("L"), dtype=np.uint8)
            self.assertTrue(np.any(norm_arr == 0))
            self.assertTrue(np.any(norm_arr == 254))

    def test_multifloor_rename_mirror_and_fallback(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            ha_dir = os.path.join(td, "ha")
            os.makedirs(ha_dir, exist_ok=True)
            with patch.dict(os.environ, {"NEATO_DATA_DIR": td, "NEATO_HA_MIRROR_DIR": ha_dir}):
                wp.ensure_floors_migrated(td)
                self.assertEqual(wp.ha_floor_mirror_dir("main_floor", td), ha_dir)
                self.assertEqual(wp.ha_floor_mirror_dir("upstairs", td), os.path.join(ha_dir, "upstairs"))
                fl = wp.create_floor("Upstairs", data_dir=td)
                renamed = wp.rename_floor(fl["id"], "Second Floor", data_dir=td)
                self.assertEqual(renamed["name"], "Second Floor")
                with self.assertRaises(KeyError):
                    wp.rename_floor("missing", "X", data_dir=td)
                wp.activate_floor(fl["id"], data_dir=td)
                self.assertIsNone(map_polish._default_origin_pose({"width": 200, "height": 200, "resolution": 0.05, "origin": [-5.0, -5.0, 0.0]}))
                mgr = MagicMock(stack_mode="standby", docking_active=False, calib_active=False, last_preview={"x": 1}, last_amcl=[1, 2, 3], latest_status={"amcl": [1, 2, 3]}, zones_version=0)
                mgr.is_running.return_value = False
                mission = MagicMock(active_tracker="old", completed_zones={"r1"})
                mission.get_status.return_value = {"state": "paused"}
                body, code = rf.activate_floor_sync(mgr, mission, "main_floor")
                self.assertEqual(code, 409)
                mission.get_status.return_value = {"state": "idle"}
                mgr.stack_mode = "mapping"
                _, code_m = rf.activate_floor_sync(mgr, mission, "main_floor")
                self.assertEqual(code_m, 409)
                mgr.stack_mode = "standby"
                body2, code2 = rf.activate_floor_sync(mgr, mission, "main_floor")
                self.assertEqual(code2, 200)
                self.assertEqual(body2["active_floor"], "main_floor")
                self.assertIsNone(mission.active_tracker)
                self.assertEqual(mission.completed_zones, set())

 # launch_geom fallback when map_yaml exists and map_lidar_yaml missing
                my = os.path.join(td, "m.yaml")
                with open(my, "w", encoding="utf-8") as fp:
                    fp.write("image: m.pgm\n")
                out = launch_geom._apply_map_path_overrides("lidar_map_server:\n  ros__parameters:\n    yaml_filename: old.yaml\n", {"map_yaml": my, "map_lidar_yaml": os.path.join(td, "missing_lidar.yaml")})
                import json
                self.assertIn(json.dumps(my, ensure_ascii=False), out)

    def test_mqtt_floor_select_discovery_and_dispatch(self):
        floors = [{"id": "main_floor", "name": "Main Floor"}, {"id": "upstairs", "name": "Upstairs"}]
        desired = md.build_discovery_map("slugo_nav2", "Slugo Nav2", "0.0.1-alpha.179", {"cleaning_zones": [], "keepout_zones": [], "brush_off_zones": []}, floors=floors)
        sel = desired["homeassistant/select/slugo_nav2/floor/config"]
        self.assertEqual(sel["options"], ["Main Floor", "Upstairs"])
        self.assertEqual(sel["command_topic"], "slugo_nav2/cmd/floor")
        br = MqttBridge.__new__(MqttBridge)
        br.prefix = "slugo_nav2"
        br.on_select_floor = MagicMock()
        br._dispatch_command("slugo_nav2/cmd/floor", "Upstairs")
        br.on_select_floor.assert_called_once_with("Upstairs")

if __name__ == "__main__":
    unittest.main()
