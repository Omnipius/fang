# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for multi-floor migration, standalone Docker/MQTT, map.yaml, dock Dijkstra, and cliff/rug safety."""

import asyncio
import json
import os
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from ros_stubs import install_ros_stubs

install_ros_stubs()

from aiohttp import web as _aiohttp_web  # noqa: E402
from driver.frame_events import FrameEventsMixin  # noqa: E402
from driver.localization_helpers import eval_terrain_hazard  # noqa: E402
import ha_supervisor  # noqa: E402
import launch_geom  # noqa: E402
from map_yaml import classify_pgm_occ_free, parse_map_yaml  # noqa: E402
from motion_metrics import local_iso  # noqa: E402
from mqtt_bridge import MqttBridge  # noqa: E402
import web.config as web_cfg  # noqa: E402
from web.mission_ops_helpers import estimate_dock_return_dist_m  # noqa: E402
from web import paths as wp  # noqa: E402
from web import routes_floors as rf  # noqa: E402

class _FakeWebResp:
    def __init__(self, body=b"", status=200, headers=None):
        self.body = body
        self.status = status
        self.headers = dict(headers or {})

def _ensure_web_stubs():
    if not hasattr(_aiohttp_web, "json_response"):
        _aiohttp_web.json_response = lambda data, status=200, headers=None: _FakeWebResp(
            body=json.dumps(data).encode("utf-8"), status=status, headers=headers,
        )

_ensure_web_stubs()

class _FakeReq:
    def __init__(self, body=None, match_info=None):
        self._body = body
        self.match_info = dict(match_info or {})

    async def json(self):
        return {} if self._body is None else self._body

class _FakeRouter:
    def __init__(self):
        self.routes = []

    def add_get(self, path, handler):
        self.routes.append(("GET", path, handler))

    def add_post(self, path, handler):
        self.routes.append(("POST", path, handler))

    def add_patch(self, path, handler):
        self.routes.append(("PATCH", path, handler))

    def add_delete(self, path, handler):
        self.routes.append(("DELETE", path, handler))

def _resp_json(resp) -> dict:
    return json.loads(resp.body.decode("utf-8"))

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BRIDGE_DIR = os.path.join(REPO_ROOT, "firmware", "esp32_bridge", "parts")
SLUGOS_ROOM_IDS = ["entryway", "hallway", "dining_room", "powder_room", "kitchen", "living_room"]

def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as fp:
        return fp.read()

def _write_wall_map(td: str):
    pgm = os.path.join(td, "map.pgm")
    yml = os.path.join(td, "map.yaml")
    arr = np.full((60, 60), 254, dtype=np.uint8)
    arr[20:40, 28:32] = 0  # vertical wall forcing detour
    Image.fromarray(arr).save(pgm)
    with open(yml, "w", encoding="utf-8") as fp:
        fp.write("image: map.pgm\nresolution: 0.05\norigin: [0.0, 0.0, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
    return pgm, yml

class _FakeLogger:
    def __init__(self):
        self.logs = []

    def info(self, msg):
        self.logs.append(("info", msg))

    def warning(self, msg):
        self.logs.append(("warn", msg))

class _FakeEventDriver(FrameEventsMixin):
    def __init__(self):
        self.logger = _FakeLogger()
        self.amcl_pose = [1.0, 2.0, 0.0]
        self.obstacle_ev = threading.Event()
        self.goal_cancel_ev = threading.Event()
        self.motion_tracker = MagicMock()
        self.stamped = []
        self._motion_cond = threading.Condition()

    def get_logger(self):
        return self.logger

    def _stamp_confirmed_obstacle_to_live_env(self, pts):
        self.stamped.extend(pts)

    def _notify_motion(self):
        return None

class _FakeMgr:
    def __init__(self):
        self.meta = {"resolution": 0.05, "origin": [0.0, 0.0, 0.0], "width": 160, "height": 160}
        self.zones_mgr = None
        self.mqtt_bridge = None
        self.running = False

    def is_running(self):
        return self.running

    def stop_stack(self):
        self.running = False

class _FakeMission:
    def __init__(self, state="idle"):
        self.state = state

    def get_status(self):
        return {"state": self.state}

class MultiFloorAndPathsTests(unittest.TestCase):
    def test_idempotent_migration_preserves_slugo_room_ids(self):
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "maps"), exist_ok=True)
            with open(os.path.join(td, "maps", "map.yaml"), "w", encoding="utf-8") as fp:
                fp.write("resolution: 0.02\norigin: [0.0, 0.0, 0.0]\n")
            legacy_zones = {"cleaning_zones": [{"id": rid, "name": rid.title()} for rid in SLUGOS_ROOM_IDS]}
            with open(os.path.join(td, "zones.json"), "w", encoding="utf-8") as fp:
                json.dump(legacy_zones, fp)
            with open(os.path.join(td, "dock_calibration.json"), "w", encoding="utf-8") as fp:
                json.dump({"dock_pose": [1.0, 2.0, 0.0]}, fp)
            idx = wp.ensure_floors_migrated(td)
            self.assertEqual(idx["active_floor"], "main_floor")
            fp_main = wp.floor_paths("main_floor", td)
            migrated = json.loads(_read_text(fp_main["zones_json"]))
            self.assertEqual([z["id"] for z in migrated["cleaning_zones"]], SLUGOS_ROOM_IDS)
            idx2 = wp.ensure_floors_migrated(td)
            self.assertEqual(len(idx2["floors"]), 1)

    def test_floor_crud_and_guards(self):
        with tempfile.TemporaryDirectory() as td:
            wp.ensure_floors_migrated(td)
            with self.assertRaises(ValueError):
                wp.delete_floor("main_floor", td)
            with self.assertRaises(ValueError):
                wp.create_floor("", data_dir=td)
            created = wp.create_floor("Upstairs Loft", data_dir=td)
            self.assertEqual(created["id"], "upstairs_loft")
            with self.assertRaises(ValueError):
                wp.create_floor("Upstairs Loft", data_dir=td)
            with self.assertRaises(ValueError):
                wp.delete_floor("main_floor", td)
            with self.assertRaises(KeyError):
                wp.activate_floor("nope", td)
            wp.activate_floor("upstairs_loft", td)
            self.assertEqual(wp.list_floors(td)["active_floor"], "upstairs_loft")
            res = wp.delete_floor("main_floor", td)
            self.assertEqual(res["deleted"], "main_floor")
            with self.assertRaises(KeyError):
                wp.delete_floor("missing", td)

    def test_env_path_overrides(self):
        with patch.dict(os.environ, {"NEATO_DATA_DIR": "/custom_data", "NEATO_HA_MIRROR_DIR": ""}):
            self.assertEqual(wp.get_data_dir(), "/custom_data")
            self.assertEqual(wp.get_ha_mirror_dir(), "")
            self.assertEqual(wp.legacy_paths()["ha_mirror_dir"], "")

class FloorRoutesTests(unittest.TestCase):
    def test_floor_api_lifecycle_and_registration(self):
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {"NEATO_DATA_DIR": td, "NEATO_HA_MIRROR_DIR": ""}):
            wp.ensure_floors_migrated(td)
            mgr, mission = _FakeMgr(), _FakeMission("idle")
            app = type("App", (), {"router": _FakeRouter()})()
            rf.register_floor_routes(app, mgr, mission)
            self.assertEqual(len(app.router.routes), 5)
            self.assertEqual(_resp_json(asyncio.run(rf._h_list_floors(_FakeReq())))["active_floor"], "main_floor")
            self.assertEqual(asyncio.run(rf._h_create_floor(mgr, _FakeReq({"name": ""}))).status, 400)
            self.assertEqual(asyncio.run(rf._h_create_floor(mgr, _FakeReq({"name": "Basement"}))).status, 201)
            self.assertEqual(asyncio.run(rf._h_create_floor(mgr, _FakeReq({"name": "Basement"}))).status, 409)
            self.assertEqual(asyncio.run(rf._h_rename_floor(mgr, _FakeReq({"name": "Lower Level"}, match_info={"id": "basement"}))).status, 200)
            mission.state = "running"
            self.assertEqual(asyncio.run(rf._h_activate_floor(mgr, mission, _FakeReq(match_info={"id": "basement"}))).status, 409)
            mission.state = "idle"
            self.assertEqual(asyncio.run(rf._h_activate_floor(mgr, mission, _FakeReq(match_info={"id": "unknown"}))).status, 404)
            mgr.running = True
            act = asyncio.run(rf._h_activate_floor(mgr, mission, _FakeReq(match_info={"id": "basement"})))
            self.assertEqual(act.status, 200)
            self.assertFalse(mgr.running)
            self.assertEqual(_resp_json(act)["active_floor"], "basement")
            self.assertEqual(asyncio.run(rf._h_delete_floor(mgr, _FakeReq(match_info={"id": "basement"}))).status, 409)
            self.assertEqual(asyncio.run(rf._h_delete_floor(mgr, _FakeReq(match_info={"id": "missing"}))).status, 404)
            self.assertEqual(asyncio.run(rf._h_delete_floor(mgr, _FakeReq(match_info={"id": "main_floor"}))).status, 200)

class MapYamlMqttAndSafetyTests(unittest.TestCase):
    def test_map_yaml_origin_yaw_negate_and_thresholds(self):
        with tempfile.TemporaryDirectory() as td:
            yml = os.path.join(td, "map.yaml")
            with open(yml, "w", encoding="utf-8") as fp:
                fp.write("# comment\nimage: custom.pgm\nresolution: 0.02\norigin: [1.0, -2.0, 0.52]\nnegate: 1\noccupied_thresh: 0.70\nfree_thresh: 0.20\n")
            meta = parse_map_yaml(yml)
            self.assertAlmostEqual(meta["origin_yaw"], 0.52, places=3)
            self.assertEqual(meta["negate"], 1)
            self.assertEqual(meta["image"], "custom.pgm")
            arr = np.array([[220, 20]], dtype=np.uint8)
            occ, free = classify_pgm_occ_free(arr, meta)
            self.assertTrue(occ[0, 0])
            self.assertTrue(free[0, 1])
            occ_def, free_def = classify_pgm_occ_free(np.array([[10, 250]], dtype=np.uint8), {"negate": 0, "occupied_thresh": 0.65, "free_thresh": 0.196})
            self.assertTrue(occ_def[0, 0])
            self.assertTrue(free_def[0, 1])

    def test_standalone_mqtt_supervisor_version_and_timezone(self):
        self.assertFalse(ha_supervisor.has_supervisor(""))
        self.assertTrue(ha_supervisor.has_supervisor("tok"))
        bridge = object.__new__(MqttBridge)
        bridge.sup_token = ""
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(bridge._fetch_mqtt_creds())
        with patch.dict(os.environ, {"MQTT_HOST": "broker.local", "MQTT_PORT": "1884", "MQTT_USERNAME": "u", "MQTT_PASSWORD": "p"}, clear=True):
            creds = bridge._fetch_mqtt_creds()
            self.assertEqual(creds["host"], "broker.local")
            self.assertEqual(creds["port"], 1884)
        self.assertTrue(web_cfg._read_config_yaml_version())
        self.assertIn("T", local_iso("America/Los_Angeles"))
        self.assertIn("T", local_iso("Invalid/Zone"))

    def test_dock_return_dijkstra_and_fallback(self):
        self.assertAlmostEqual(estimate_dock_return_dist_m([3.0, 2.0], dock_xy=(3.0, 2.0)), 0.0, places=3)
        with tempfile.TemporaryDirectory() as td:
            pgm, yml = _write_wall_map(td)
            d_wall = estimate_dock_return_dist_m([1.0, 1.5], dock_xy=(2.0, 1.5), map_pgm=pgm, map_yaml=yml)
            self.assertGreater(d_wall, 1.15)
            self.assertLess(d_wall, 3.0)
            pgm2 = os.path.join(td, "map_2cm.pgm")
            yml2 = os.path.join(td, "map_2cm.yaml")
            Image.fromarray(np.full((100, 100), 254, dtype=np.uint8)).save(pgm2)
            with open(yml2, "w", encoding="utf-8") as fp:
                fp.write("image: map_2cm.pgm\nresolution: 0.02\norigin: [0.0, 0.0, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
            d_open = estimate_dock_return_dist_m([0.5, 1.0], dock_xy=(1.5, 1.0), map_pgm=pgm2, map_yaml=yml2)
            self.assertGreaterEqual(d_open, 0.8)
            self.assertLessEqual(d_open, 1.3)

    def test_cliff_guard_and_configurable_tilt_threshold(self):
        hdr = _read_text(os.path.join(BRIDGE_DIR, "00_header_and_types.h"))
        uart_h = _read_text(os.path.join(BRIDGE_DIR, "20_uart_and_sensors.h"))
        proto = _read_text(os.path.join(BRIDGE_DIR, "40_tcp_protocol.h"))
        self.assertIn("cliff_thresh_mm", hdr)
        self.assertIn("DropSensorLeft", uart_h)
        self.assertIn("#E CLIFF", uart_h)
        self.assertIn("cliff_mm", proto)
        drv = _FakeEventDriver()
        drv._dispatch_event_frame("CLIFF L 140")
        self.assertTrue(drv.goal_cancel_ev.is_set())
        self.assertEqual(len(drv.stamped), 3)
        res = {"tier": 1, "cur_err": 0.08, "best_err": 0.04, "dpos": 0.07, "dyaw_deg": 2.0}
        win = [(0.0, 0.07, 2.0)]
        trip_low, _r1, _w1 = eval_terrain_hazard(res, win, 0.5, 0.12, 0.0, 4.5, tilt_thresh_deg=6.0)
        trip_hi, r2, _w2 = eval_terrain_hazard(res, win, 0.5, 0.12, 0.0, 6.5, tilt_thresh_deg=6.0)
        self.assertFalse(trip_low)
        self.assertTrue(trip_hi)
        self.assertIn("sustained_tilt=6.5deg", r2)

    def test_launch_geom_overrides_floor_yaml_paths(self):
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "nav2_params.yaml")
            dst = os.path.join(td, "runtime.yaml")
            with open(src, "w", encoding="utf-8") as fp:
                fp.write('map_server:\n  ros__parameters:\n    yaml_filename: "/data/maps/map.yaml"\nlidar_map_server:\n  ros__parameters:\n    yaml_filename: "/data/maps/map_lidar.yaml"\nfilter_mask_server:\n  ros__parameters:\n    yaml_filename: "/data/maps/keepout_mask.yaml"\nfootprint: "[[0,0]]"\nlaser_min_range: 0.16\nlaser_max_range: 5.0\nraytrace_min_range: 0.16\nobstacle_min_range: 0.16\n')
            mpaths = {"map_yaml": "/d/floors/loft/maps/map.yaml", "map_lidar_yaml": "/d/floors/loft/maps/map_lidar.yaml", "keepout_yaml": "/d/floors/loft/maps/keepout_mask.yaml"}
            out = _read_text(launch_geom.write_runtime_nav2_params(src, dst, map_paths=mpaths))
            self.assertIn("/d/floors/loft/maps/map.yaml", out)
            self.assertIn("/d/floors/loft/maps/map_lidar.yaml", out)
            self.assertIn("/d/floors/loft/maps/keepout_mask.yaml", out)

if __name__ == "__main__":
    unittest.main()
