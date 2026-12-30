# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for backend web API & MQTT discovery overhaul."""

import asyncio
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ros_stubs import install_ros_stubs

install_ros_stubs()
from aiohttp import web as _aiohttp_web  # noqa: E402
import kinematics_calibrator as kc  # noqa: E402
import mqtt_bridge as mb  # noqa: E402
import mqtt_discovery as md  # noqa: E402
from web import mission_runner as mr  # noqa: E402
from web import routes_control as rc  # noqa: E402
from web import routes_control_helpers as rch  # noqa: E402
from web import routes_map as rm  # noqa: E402
from web import routes_zones as rz  # noqa: E402
import zones_manager as zm_mod  # noqa: E402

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

class _FakeMqttClient:
    def __init__(self):
        self.published = []

    def publish(self, topic, payload="", qos=0, retain=False):
        self.published.append((topic, payload, retain))

class _FakeReq:
    def __init__(self, app=None, body=None, match_info=None, query=None, path="/"):
        self.app = app if app is not None else {}
        self._body = body
        self.match_info = dict(match_info or {})
        self.query = dict(query or {})
        self.path = path

    async def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body

class TestBackendLifecycleAndMqtt(unittest.TestCase):
    def test_quiet_remap_live_map_enabled(self):
        self.assertTrue(rm._should_use_live_map("composite", "remap"))
        self.assertTrue(rm._should_use_live_map("slam", "remap"))
        self.assertTrue(rm._should_use_live_map("composite", "mapping"))
        self.assertFalse(rm._should_use_live_map("composite", "nav"))
        self.assertFalse(rm._should_use_live_map("nav", "remap"))

    def test_mission_pause_resume_and_cancel(self):
        mgr = MagicMock()
        mgr.is_running.return_value = True
        mgr.mqtt_bridge = MagicMock()
        runner = mr.CleanMissionRunner(mgr)
        self.assertFalse(runner.pause()["success"])
        self.assertFalse(runner.resume()["success"])
        runner.state = "running"
        self.assertTrue(runner.pause()["success"])
        self.assertEqual(runner.state, "paused")
        self.assertTrue(runner.pause_ev.is_set())
        mgr.cancel_nav.assert_called_once()
        self.assertTrue(runner.resume()["success"])
        self.assertEqual(runner.state, "running")
        self.assertFalse(runner.pause_ev.is_set())
        self.assertTrue(runner.wait_if_paused())
        runner.pause_ev.set()
        runner.cancel()
        self.assertFalse(runner.wait_if_paused())

    def test_calibrator_cancel_and_security_headers(self):
        cal = kc.KinematicsCalibrator("neato-vacuum.local", 9100, "", "")
        cal.active = True
        res = cal.cancel()
        self.assertTrue(res["cancelling"])
        self.assertTrue(cal.cancel_ev.is_set())
        with self.assertRaises(RuntimeError):
            cal._capture_one_spin_step(None, None, 0)
        cal._send_cmd = lambda *a, **kw: ""
        with self.assertRaises(RuntimeError):
            cal._advance_spin_if_more(None, None, 0)
        resp = SimpleNamespace(headers={}, content_type="text/html")
        asyncio.run(rc._on_static_response_prepare(_FakeReq(path="/"), resp))
        self.assertIn("default-src 'self'", resp.headers["Content-Security-Policy"])
        self.assertEqual(resp.headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(resp.headers["Referrer-Policy"], "no-referrer")
        js_resp = SimpleNamespace(headers={}, content_type="application/javascript")
        asyncio.run(rc._on_static_response_prepare(_FakeReq(path="/static/app.js"), js_resp))
        self.assertEqual(js_resp.headers["Cache-Control"], "no-cache")

    def test_slim_state_async_dock_and_paused_top_state(self):
        mgr = SimpleNamespace(
            error_state=None, docking_active=False, stack_mode="nav",
            keepout_sync_ok=True, last_motion_summary=None,
            last_preview={"segments": [[0, 0, "stripe"]], "waypoints": [1, 2], "zone_plans": [3]},
            get_live_state=lambda: {"status": {"fuel_valid": True, "fuel_pct": 72.4, "ext_pwr": 0}, "scan": [], "nav_state": "idle", "keepout_sync": {"ok": True}},
        )
        mission = SimpleNamespace(
            get_status=lambda: {"state": "paused", "message": "Cleaning paused", "actual_path": [[0, 0, 1], [1, 0, 1], [2, 0, 1]]},
            pause=lambda: {"success": True, "state": "paused"},
            resume=lambda: {"success": True, "state": "running"},
        )
        self.assertEqual(rch.derive_top_state(mgr, mgr.get_live_state(), mission.get_status()), "paused")
        payload = rch.build_state_payload(mgr, mission, since_path_idx=1)
        self.assertNotIn("waypoints", payload["preview"])
        self.assertNotIn("zone_plans", payload["preview"])
        self.assertEqual(len(payload["mission"]["actual_path"]), 2)
        self.assertEqual(payload["mission"]["actual_path_offset"], 1)
        self.assertEqual(payload["last_known_fuel_pct"], 72.4)
        self.assertIsNone(rch._parse_since_path_idx({"since_path_idx": "bad"}))
        self.assertEqual(rch._parse_since_path_idx({"since_path_idx": "5"}), 5)

        dock_calls = []
        app = {"_rc_ctx": {"mgr": mgr, "mission": mission, "calibrator": SimpleNamespace(cancel=lambda: {"success": True}), "start_dock": lambda m, ms, ctx, blocking: (dock_calls.append(blocking), {"success": True, "docking": True})[1]}}
        self.assertEqual(asyncio.run(rch.h_dock(_FakeReq(app=app))).status, 200)
        self.assertEqual(dock_calls, [False])
        self.assertEqual(asyncio.run(rch.h_pause(_FakeReq(app=app))).status, 200)
        self.assertEqual(asyncio.run(rch.h_resume(_FakeReq(app=app))).status, 200)
        self.assertEqual(asyncio.run(rch.h_calib_cancel(_FakeReq(app=app))).status, 200)
        self.assertEqual(asyncio.run(rch.h_state(_FakeReq(app=app, query={"since_path_idx": "2"}))).status, 200)

    def test_zones_immutable_rename_and_400_404_errors(self):
        with tempfile.TemporaryDirectory() as td:
            zm = zm_mod.ZonesManager(os.path.join(td, "zones.json"))
            zm.data["cleaning_zones"] = [{"id": "room_1", "name": "Room 1", "polygon": [[0, 0], [1, 0], [1, 1]]}]
            renamed = zm.rename_room("room_1", "Dining Room", "#22c55e")
            self.assertEqual(renamed["id"], "room_1")
            self.assertEqual(renamed["name"], "Dining Room")
        mgr = MagicMock()
        mgr.zones_mgr.upsert_keepout.side_effect = ValueError("bad poly")
        mgr.zones_mgr.toggle_keepout.side_effect = KeyError("missing")
        mgr.zones_mgr.rename_room.side_effect = KeyError("nope")
        self.assertEqual(asyncio.run(rz._h_keepout_upsert(mgr, _FakeReq(body={}))).status, 400)
        self.assertEqual(asyncio.run(rz._h_keepout_toggle(mgr, _FakeReq(match_info={"id": "x"}, body={}))).status, 404)
        self.assertEqual(asyncio.run(rz._h_room_rename(mgr, _FakeReq(match_info={"id": "x"}, body={"name": "A"}))).status, 404)
        self.assertEqual(asyncio.run(rz._h_clean(mgr, MagicMock(), _FakeReq(body={"zone_ids": []}))).status, 400)

class TestBackendLifecycleAndMqtt(unittest.TestCase):
    def test_discovery_persisted_cleanup_and_retained_change_gated_state(self):
        with tempfile.TemporaryDirectory() as td:
            store = os.path.join(td, "topics.json")
            zm = zm_mod.ZonesManager(os.path.join(td, "zones.json"))
            zm.upsert_cleaning_zone({"id": "lr", "name": "Living Room", "polygon": [[0, 0], [1, 0], [1, 1]]})
            zm.upsert_keepout({"id": "k1", "name": "Rug", "polygon": [[0, 0], [1, 0], [1, 1]]})
            zm.upsert_brush_off({"id": "b1", "name": "Tassels", "polygon": [[0, 0], [1, 0], [1, 1]]})
            md.save_persisted_topics(store, {"homeassistant/switch/neato_nav2/keepout_old/config"})
            self.assertEqual(md.load_persisted_topics(store), {"homeassistant/switch/neato_nav2/keepout_old/config"})
            self.assertEqual(md.load_persisted_topics(os.path.join(td, "missing.json")), set())

            pause_cb, resume_cb, bo_cb = MagicMock(), MagicMock(), MagicMock()
            state_box = {"state": "cleaning", "fuel_pct": 66.2, "ext_pwr": 0, "error_code": None}
            with patch.object(mb.MqttBridge, "_run", lambda self: None):
                b = mb.MqttBridge(
                    zm, MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(),
                    get_state_fn=lambda: dict(state_box), logger=MagicMock(),
                    on_pause=pause_cb, on_resume=resume_cb, on_toggle_brush_off=bo_cb,
                    discovery_store_path=store,
                )
            b.client = _FakeMqttClient()
            b.connected = True
            b.publish_discovery()
            topics = [t for t, _, _ in b.client.published]
            self.assertIn(f"homeassistant/vacuum/{b.prefix}/vacuum/config", topics)
            self.assertIn(f"homeassistant/sensor/{b.prefix}/battery/config", topics)
            self.assertIn(f"homeassistant/binary_sensor/{b.prefix}/docked/config", topics)
            self.assertIn(f"homeassistant/binary_sensor/{b.prefix}/error/config", topics)
            self.assertIn(f"homeassistant/switch/{b.prefix}/brush_off_b1/config", topics)
            self.assertIn(("homeassistant/switch/neato_nav2/keepout_old/config", "", True), b.client.published)
            vac_cfg = json.loads(next(p for t, p, _ in b.client.published if t.endswith("/vacuum/config")))
            self.assertTrue(vac_cfg["has_entity_name"])

            b.client.published.clear()
            b.publish_state()
            self.assertEqual(len(b.client.published), 2)
            self.assertTrue(all(ret for _, _, ret in b.client.published))
            b.client.published.clear()
            b.publish_state()
            self.assertEqual(b.client.published, [])
            state_box["fuel_pct"] = 60.0
            b.publish_state()
            self.assertEqual(len(b.client.published), 2)

            b._on_message(None, None, SimpleNamespace(topic=f"{b.prefix}/cmd/vacuum", payload=b"pause"))
            b._on_message(None, None, SimpleNamespace(topic=f"{b.prefix}/cmd/brush_off/b1", payload=b"OFF"))
            pause_cb.assert_called_once()
            bo_cb.assert_called_once_with("b1", False)

    def test_select_cleaning_zones_resolves_ids_names_and_slugs(self):
        from zones_meta_helpers import select_cleaning_zones
        zones = [
            {"id": "room_1", "name": "Entryway"},
            {"id": "room_2", "name": "Hallway"},
            {"id": "room_2_2", "name": "Dining Room"},
            {"id": "entryway", "name": "Custom"},
        ]
        def _ids(items):
            return [z["id"] for z in items]
        self.assertEqual(_ids(select_cleaning_zones(zones, ["entryway"])), ["entryway"])
        self.assertEqual(_ids(select_cleaning_zones(zones[:3], ["entryway", "hallway"])), ["room_1", "room_2"])
        self.assertEqual(_ids(select_cleaning_zones(zones[:3], ["Dining Room"])), ["room_2_2"])
        self.assertEqual(_ids(select_cleaning_zones(zones[:3], ["dining_room", "room_1"])), ["room_1", "room_2_2"])
        self.assertEqual(_ids(select_cleaning_zones(zones[:3], None)), ["room_1", "room_2", "room_2_2"])
        self.assertEqual(select_cleaning_zones(zones[:3], ["missing"]), [])

    def test_mqtt_clean_zones_logs_rejected_dispatch(self):
        log = MagicMock()
        rej = {"success": False, "message": "No valid cleaning zones"}
        with patch.object(mb.MqttBridge, "_run", lambda self: None):
            b = mb.MqttBridge(
                MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(),
                get_state_fn=lambda: {}, on_clean_zones=lambda *_a: rej, logger=log, discovery_store_path="",
            )
        b._handle_clean_zones('{"zone_ids": ["unknown_room"]}')
        log.warning.assert_called_once()
        self.assertIn("No valid cleaning zones", log.warning.call_args[0][0])

if __name__ == "__main__":
    unittest.main()
