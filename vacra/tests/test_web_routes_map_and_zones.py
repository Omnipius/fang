# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for web.routes_map and web.routes_zones."""

import asyncio
import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from contextlib import contextmanager

import numpy as np
from PIL import Image

from ros_stubs import install_ros_stubs

install_ros_stubs()
from aiohttp import web as _aiohttp_web  # noqa: E402
from web import routes_map as rm  # noqa: E402
from web import routes_zones as rz  # noqa: E402


class _FakeWebResp:
    def __init__(self, body=b"", text=None, content_type="application/json", status=200, headers=None):
        self.body = text.encode("utf-8") if (text is not None and not body) else body
        self.content_type = content_type
        self.status = status
        self.headers = dict(headers or {})


def _ensure_web_stubs():
    if not hasattr(_aiohttp_web, "Response"):
        _aiohttp_web.Response = _FakeWebResp
    if not hasattr(_aiohttp_web, "json_response"):
        _aiohttp_web.json_response = lambda data, status=200, headers=None: _FakeWebResp(
            body=json.dumps(data).encode("utf-8"), status=status, headers=headers,
        )


_ensure_web_stubs()
_ORIG_IMAGE_OPEN = Image.open


@contextmanager
def _closing_open(path):
    im = _ORIG_IMAGE_OPEN(path)
    try:
        im.load()
        yield im
    finally:
        im.close()


def _resp_json(resp) -> dict:
    return json.loads(resp.body.decode("utf-8"))


class _FakeReq:
    def __init__(self, body=None, match_info=None, query=None):
        self._body = body
        self.match_info = dict(match_info or {})
        self.query = dict(query or {})

    async def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


class _FakeRouter:
    def __init__(self):
        self.routes = {}

    def add_get(self, path, handler):
        self.routes[("GET", path)] = handler

    def add_post(self, path, handler):
        self.routes[("POST", path)] = handler

    def add_patch(self, path, handler):
        self.routes[("PATCH", path)] = handler

    def add_delete(self, path, handler):
        self.routes[("DELETE", path)] = handler


class _FakeApp:
    def __init__(self):
        self.router = _FakeRouter()


def _save_gray(path: str, val: int = 254, size=(20, 20)):
    Image.new("L", size, val).save(path, format="PPM")


def _make_map_mgr(running=False, stack_mode="standby"):
    mgr = MagicMock()
    mgr.meta = {"width": 20, "height": 20, "resolution": 0.05, "origin": [0.0, 0.0, 0.0]}
    mgr.stack_mode = stack_mode
    mgr.is_running.return_value = running
    mgr.get_live_state.return_value = {"status": {"engaged": False}}
    mgr.get_live_map_png.return_value = b"PNGDATA"
    mgr.call_driver.return_value = {"success": True, "state": "running"}
    mgr.start_quiet_remap.return_value = {"success": True}
    mgr.start_mapping.return_value = {"success": True, "mode": "stock_clean"}
    mgr.stop_mapping.return_value = {"success": True}
    mgr.save_mapping.return_value = {"success": True}
    mgr.stop_stack.return_value = {"success": True}
    mgr.zones_mgr.recompute_rooms.return_value = [{"id": "r1"}]
    return mgr


class RoutesMapTests(unittest.TestCase):
    def test_layer_flag_parsing_and_png_dispatch(self):
        self.assertEqual(rm._parse_layer_flags({}), (True, True, None))
        sl, si, flags = rm._parse_layer_flags({"lidar": "0", "legs": "1", "ir_both": "false", "glass": "no"})
        self.assertFalse(sl)
        self.assertTrue(si)
        self.assertTrue(flags["legs"])
        self.assertFalse(flags["ir_both"])
        self.assertFalse(flags["glass"])

        mgr = _make_map_mgr(stack_mode="mapping")
        body, status = rm._map_png_response_sync(mgr, "slam", True, True)
        self.assertEqual((body, status), (b"PNGDATA", 200))
        mgr.get_live_map_png.return_value = None
        self.assertEqual(rm._map_png_response_sync(mgr, "slam", True, True)[1], 404)
        with patch("web.routes_map._render_static_map_png", return_value=b"STATIC"):
            mgr.stack_mode = "standby"
            self.assertEqual(rm._map_png_response_sync(mgr, "composite", True, True), (b"STATIC", 200))

    def test_patch_restore_clean_features_and_live_env(self):
        with tempfile.TemporaryDirectory() as td:
            mp = os.path.join(td, "map.pgm")
            dp = os.path.join(td, "map_display.pgm")
            rp = os.path.join(td, "map_raw.pgm")
            lp = os.path.join(td, "map_lidar.pgm")
            ip = os.path.join(td, "map_ir.pgm")
            fj = os.path.join(td, "features.json")
            lv = os.path.join(td, "live.pgm")
            for p in (mp, dp, rp, lp, ip, lv):
                _save_gray(p, 254)
            mgr = _make_map_mgr()
            with patch("web.paths.active_paths", return_value={"maps_dir": td, "map_pgm": mp, "map_display_pgm": dp, "map_raw_pgm": rp, "map_lidar_pgm": lp, "map_ir_pgm": ip, "sensor_features_json": fj, "live_env_delta": lv, "live_env_pgm": lv, "live_env_yaml": lv}), \
                 patch("web.routes_map.Image.open", side_effect=_closing_open), \
                 patch("web.routes_map.load_map_meta", return_value=mgr.meta), \
                 patch("web.routes_map.reconstruct_multilayer_maps", return_value={"lidar": np.full((20, 20), 254, np.uint8), "display": np.full((20, 20), 254, np.uint8), "nav": np.full((20, 20), 254, np.uint8), "islands": [], "specular_mask": None, "furniture_outlines": [], "stats": {"ok": 1}}), \
                 patch("web.routes_map.persist_furniture_outlines"), \
                 patch("web.routes_map.rebuild_layers_from_clean", return_value={"nav": True}), \
                 patch("web.routes_map.load_sensor_features", return_value=[{"id": "f1", "kind": "low"}, {"id": "f2", "kind": "glass"}]), \
                 patch("web.routes_map.save_sensor_features"), \
                 patch("web.routes_map._mirror_to_ha"), \
                 patch("web.routes_map.build_ir_layer_array", return_value=np.full((20, 20), 254, np.uint8)), \
                 patch("web.routes_map.load_aux_layers", return_value={}), \
                 patch("web.routes_map._overlay_aux_ir_layers"), \
                 patch("web.routes_map._mark_nav_lidar_discrepancies"):
                pres = rm._do_map_patch_cells(mgr, [{"r0": 1, "r1": 3, "c0": 1, "c1": 3, "val": 0}], include_raw=True)
                self.assertEqual(pres["room_count"], 1)
                self.assertEqual(rm._map_layers_payload(mgr)["feature_counts"], {"low": 1, "glass": 1})
                self.assertEqual(rm._delete_sensor_feature_sync(mgr, "f1")["remaining"], 1)
                self.assertTrue(rm._do_map_clean(mgr)["success"])
                self.assertTrue(rm._do_map_restore_raw(mgr)["success"])
                self.assertTrue(rm._reset_live_env_sync(mgr)["success"])
                mgr.is_running.return_value = True
                self.assertTrue(rm._reset_live_env_sync(mgr)["success"])

    def test_quiet_remap_validation_and_route_handlers(self):
        mgr = _make_map_mgr()
        mission = MagicMock()
        mission.get_status.return_value = {"state": "idle"}
        mission.active_tracker = None
        mission.start.return_value = {"success": True}
        self.assertIn("object", rm._validate_quiet_remap_req(mission, "bad")[1])
        self.assertIn("non-empty", rm._validate_quiet_remap_req(mission, {"zone_ids": []})[1])
        self.assertIn("between", rm._validate_quiet_remap_req(mission, {"lane_spacing_m": 5.0})[1])
        self.assertIn("finite", rm._validate_quiet_remap_req(mission, {"lane_spacing_m": "abc"})[1])
        opts, err = rm._validate_quiet_remap_req(mission, {"zone_ids": ["lr"], "lane_spacing_m": 0.4})
        self.assertIsNone(err)
        self.assertEqual(opts["lane_spacing_m"], 0.4)
        res = rm._start_mapping_mode_sync(mgr, mission, {"mode": "quiet_remap"})
        self.assertEqual(res["mode"], "quiet_remap")
        mission.start.side_effect = RuntimeError("fail")
        self.assertFalse(rm._launch_quiet_remap_mission(mgr, mission, opts)["success"])
        mission.start.side_effect = None
        self.assertTrue(rm._start_mapping_mode_sync(mgr, mission, {"mode": "stock_clean"})["success"])
        self.assertTrue(rm._save_mapping_sync(mgr)["success"])
        mgr.stack_mode = "remap"
        self.assertTrue(rm._stop_mapping_sync(mgr, mission)["success"])

        app = _FakeApp()
        rm.register_map_routes(app, mgr, mission)
        self.assertEqual(asyncio.run(app.router.routes[("GET", "/api/cleaned.png")](_FakeReq())).status, 200)
        self.assertEqual(asyncio.run(app.router.routes[("GET", "/api/mapping/explore_status")](_FakeReq())).status, 200)
        self.assertEqual(asyncio.run(app.router.routes[("POST", "/api/mapping/start")](_FakeReq(body=[1]))).status, 400)
        self.assertEqual(asyncio.run(app.router.routes[("POST", "/api/map/patch_cells")](_FakeReq(body={}))).status, 400)
        with patch("web.routes_map._render_static_map_png", return_value=b"PNG"):
            self.assertEqual(asyncio.run(app.router.routes[("GET", "/api/map.png")](_FakeReq(query={"layer": "nav"}))).status, 200)


class RoutesZonesTests(unittest.TestCase):
    def _make_zone_mgr(self):
        mgr = MagicMock()
        mgr.meta = {"width": 20, "height": 20, "resolution": 0.05, "origin": [0.0, 0.0, 0.0]}
        mgr.last_amcl = [1.0, 2.0, 0.5]
        mgr.stack_mode = "nav"
        mgr.sync_keepout_mask.return_value = {"nav2_reload_ok": True}
        zm = mgr.zones_mgr
        zm.get_all.return_value = {"cleaning_zones": [{"id": "lr", "name": "LR"}], "keepout_zones": [], "brush_off_zones": []}
        zm.upsert_brush_off.return_value = {"id": "b1"}
        zm.toggle_brush_off.return_value = {"id": "b1", "enabled": False}
        zm.delete_brush_off.return_value = True
        zm.upsert_keepout.return_value = {"id": "k1"}
        zm.toggle_keepout.return_value = {"id": "k1", "enabled": False}
        zm.delete_keepout.return_value = True
        zm.upsert_cleaning_zone.return_value = {"id": "c1"}
        zm.delete_cleaning_zone.return_value = True
        zm.add_divider.return_value = {"divider": {"id": "d1"}, "cleaning_zones": []}
        zm.update_divider.return_value = {"divider": {"id": "d1", "points": [[0, 0], [1, 2]]}, "cleaning_zones": []}
        zm.delete_divider.return_value = (True, [])
        zm.rename_room.return_value = {"id": "lr", "name": "Living"}
        zm.clear_dividers.return_value = []
        return mgr

    def test_brush_off_keepout_divider_preview_sim_and_clean(self):
        mgr, mission = self._make_zone_mgr(), MagicMock()
        mission.start.return_value = {"success": True}
        app = _FakeApp()
        rz.register_zone_routes(app, mgr, mission)
        rt = app.router.routes
        self.assertEqual(asyncio.run(rt[("GET", "/api/zones")](_FakeReq())).status, 200)
        self.assertEqual(asyncio.run(rt[("POST", "/api/zones/brush_off")](_FakeReq(body={"name": "Rug"}))).status, 200)
        self.assertEqual(asyncio.run(rt[("POST", "/api/zones/brush_off/{id}/toggle")](_FakeReq(match_info={"id": "b1"}, body={"enabled": False}))).status, 200)
        mgr.zones_mgr.upsert_brush_off.side_effect = ValueError("bad poly")
        self.assertEqual(asyncio.run(rt[("POST", "/api/zones/brush_off")](_FakeReq(body={}))).status, 400)
        mgr.zones_mgr.toggle_brush_off.side_effect = KeyError("missing")
        self.assertEqual(asyncio.run(rt[("POST", "/api/zones/brush_off/{id}/toggle")](_FakeReq(match_info={"id": "x"}, body={}))).status, 404)
        self.assertTrue(_resp_json(asyncio.run(rt[("DELETE", "/api/zones/brush_off/{id}")](_FakeReq(match_info={"id": "b1"}))))["success"])
        self.assertEqual(asyncio.run(rt[("POST", "/api/zones/keepout")](_FakeReq(body={"name": "K"}))).status, 200)
        self.assertEqual(asyncio.run(rt[("POST", "/api/zones/keepout/{id}/toggle")](_FakeReq(match_info={"id": "k1"}, body={}))).status, 200)
        self.assertEqual(asyncio.run(rt[("DELETE", "/api/zones/keepout/{id}")](_FakeReq(match_info={"id": "k1"}))).status, 200)
        self.assertEqual(asyncio.run(rt[("POST", "/api/zones/cleaning")](_FakeReq(body={"name": "C"}))).status, 200)
        self.assertEqual(asyncio.run(rt[("DELETE", "/api/zones/cleaning/{id}")](_FakeReq(match_info={"id": "c1"}))).status, 200)
        self.assertEqual(asyncio.run(rt[("POST", "/api/zones/dividers")](_FakeReq(body={"points": [[0, 0], [1, 1]]}))).status, 200)
        self.assertEqual(asyncio.run(rt[("PATCH", "/api/zones/dividers/{id}")](_FakeReq(match_info={"id": "d1"}, body={"points": [[0, 0], [1, 2]]}))).status, 200)
        mgr.zones_mgr.update_divider.assert_called_once_with("d1", [[0, 0], [1, 2]], mgr.meta, rz.active_paths()["map_pgm"])
        self.assertEqual(asyncio.run(rt[("PATCH", "/api/zones/dividers/{id}")](_FakeReq(match_info={"id": "d1"}, body=[1]))).status, 400)
        mgr.zones_mgr.update_divider.side_effect = ValueError("bad points")
        self.assertEqual(asyncio.run(rt[("PATCH", "/api/zones/dividers/{id}")](_FakeReq(match_info={"id": "d1"}, body={"points": [[0, 0]]}))).status, 400)
        mgr.zones_mgr.update_divider.side_effect = KeyError("missing")
        self.assertEqual(asyncio.run(rt[("PATCH", "/api/zones/dividers/{id}")](_FakeReq(match_info={"id": "x"}, body={"points": [[0, 0], [1, 2]]}))).status, 404)
        mgr.zones_mgr.update_divider.side_effect = None
        self.assertEqual(asyncio.run(rt[("DELETE", "/api/zones/dividers/{id}")](_FakeReq(match_info={"id": "d1"}))).status, 200)
        self.assertEqual(asyncio.run(rt[("POST", "/api/zones/rooms/{id}/rename")](_FakeReq(match_info={"id": "lr"}, body={"name": "Living"}))).status, 200)
        self.assertEqual(asyncio.run(rt[("POST", "/api/zones/reset_rooms")](_FakeReq())).status, 200)

        with patch("web.routes_zones.plan_coverage", return_value={"waypoints": []}), \
             patch("web.routes_zones.simulate_plan", return_value={"ok": True}), \
             patch("web.routes_zones.load_kinematics", return_value={}):
            self.assertEqual(asyncio.run(rt[("POST", "/api/preview_coverage")](_FakeReq(body={"zone_ids": ["lr"]}))).status, 200)
            self.assertEqual(asyncio.run(rt[("POST", "/api/simulate_plan")](_FakeReq(body={"zone_ids": []}))).status, 200)
        self.assertFalse(_resp_json(asyncio.run(rt[("POST", "/api/clean_zones")](_FakeReq(body={"zone_ids": []}))))["success"])
        self.assertTrue(_resp_json(asyncio.run(rt[("POST", "/api/clean_zones")](_FakeReq(body={"zone_ids": ["lr"]}))))["success"])
        mgr.stack_mode = "remap"
        self.assertEqual(asyncio.run(rt[("POST", "/api/clean_zones")](_FakeReq(body={"zone_ids": ["lr"], "lane_spacing_m": 9.0}))).status, 400)
        self.assertEqual(asyncio.run(rt[("POST", "/api/clean_zones")](_FakeReq(body={"zone_ids": ["lr"], "lane_spacing_m": 0.4}))).status, 200)


if __name__ == "__main__":
    unittest.main()
