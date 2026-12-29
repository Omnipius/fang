# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for web.routes_control and web.routes_control_helpers."""

import asyncio
import hashlib
import json
import os
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ros_stubs import install_ros_stubs

install_ros_stubs()
from aiohttp import web as _aiohttp_web  # noqa: E402
from web import routes_control as rc  # noqa: E402
from web import routes_control_helpers as rch  # noqa: E402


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


def _resp_json(resp) -> dict:
    return json.loads(resp.body.decode("utf-8"))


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


class _FakeRouter:
    def __init__(self):
        self.routes = []

    def add_get(self, path, handler):
        self.routes.append(("GET", path, handler))

    def add_post(self, path, handler):
        self.routes.append(("POST", path, handler))

    def add_delete(self, path, handler):
        self.routes.append(("DELETE", path, handler))

    def add_static(self, prefix, path):
        self.routes.append(("STATIC", prefix, path))


class _FakeApp(dict):
    def __init__(self):
        super().__init__()
        self.router = _FakeRouter()
        self.on_response_prepare = []


class _FakeMgr:
    def __init__(self, running=True, engaged=False, stack_mode="nav", nav_state="idle"):
        self._running = running
        self.stack_mode = stack_mode
        self.docking_active = False
        self.error_state = None
        self.keepout_sync_ok = True
        self.last_motion_summary = {"grade": "A"}
        self.last_preview = {"waypoints": [1, 2]}
        self.last_activity_ts = time.monotonic()
        self.meta = {"width": 100, "height": 80, "resolution": 0.05, "origin": [0.0, 0.0, 0.0]}
        self.status = {"engaged": engaged, "fuel_pct": 85, "fuel_valid": True, "raw_fuel_pct": 88, "ext_pwr": 0, "amcl": [1.0, 2.0, 0.5]}
        self.nav_state = nav_state
        self.logger = MagicMock()
        self.mqtt_bridge = MagicMock()
        self.zones_mgr = MagicMock()
        self.diag = MagicMock()
        self.diag.load_last_fault_full.return_value = {"code": "F1"}
        self.diag.list_runs.return_value = [{"id": "r1"}]
        self.diag.load_run.side_effect = lambda rid: {"id": rid} if rid == "ok" else None
        self.calls = []

    def is_running(self):
        return self._running

    def get_logger(self):
        return self.logger

    def get_live_state(self, force=False):
        return {"status": dict(self.status), "scan": [], "nav_state": self.nav_state, "keepout_sync": {"ok": True}}

    def call_driver(self, method, path, body=None, timeout=10.0):
        self.calls.append((method, path, body))
        if path == "/internal/mapping/explore_status":
            return {"state": "completed", "running": False}
        return {"success": True, "path": path}

    def engage(self, _lock_held=False):
        self.status["engaged"] = True
        return {"success": True}

    def disengage(self):
        self.status["engaged"] = False
        return {"success": True}

    def ensure_started(self, timeout_s=45.0, _lock_held=False):
        self._running = True
        return {"success": True}

    def stop_stack(self):
        self._running = False
        return {"success": True, "message": "stopped"}

    def stop_mapping(self):
        self._running = False
        return {"success": True}

    def sync_keepout_mask(self):
        return {"nav2_reload_ok": True}

    def dock_with_reconnect(self, context="dock", cancel_ev=None):
        return {"success": True, "message": f"docked ({context})"}

    def capture_snapshot(self):
        return {"pose": [1.0, 2.0, 0.0]}

    def send_nav_goal(self, x, y, yaw=0.0, has_yaw=False, _nav_token=None):
        return {"success": True, "goal": [x, y, yaw, has_yaw]}

    def publish_initial_pose(self, x, y, yaw):
        return {"success": True, "pose": [x, y, yaw]}

    def clear_error(self):
        self.error_state = None
        return {"success": True, "robot_cleared": True}


class _FakeMission:
    def __init__(self, state="idle"):
        self.state = state
        self.thread = None
        self.cancelled = 0
        self.cleared = 0

    def get_status(self):
        return {
            "state": self.state, "active_zones": ["lr"], "wp_index": 1,
            "wp_total": 4, "message": "Returning to dock" if self.state == "ret" else "ok",
            "actual_path": [],
        }

    def cancel(self):
        self.cancelled += 1

    def clear_error(self):
        self.cleared += 1


class _FakeCalibrator:
    def __init__(self):
        self.fail = False

    def start_step(self, step):
        if self.fail:
            raise RuntimeError("busy")

    def get_status(self):
        return {"active": False, "draft": {}}

    def apply_draft(self):
        if self.fail:
            raise ValueError("incomplete")
        return {"wheel_base_m": 0.25}

    def reset_defaults(self):
        return {"wheel_base_m": 0.24}


class RoutesControlHelperTests(unittest.TestCase):
    def test_derive_top_state_variants(self):
        mgr = _FakeMgr()
        self.assertEqual(rch.derive_top_state(mgr, {"status": {"wheel_drops": 1}, "nav_state": "idle"}, {"state": "idle"}), "error")
        mgr.docking_active = True
        self.assertEqual(rch.derive_top_state(mgr, {"status": {}, "nav_state": "idle"}, {"state": "idle"}), "returning")
        mgr.docking_active = False
        self.assertEqual(rch.derive_top_state(mgr, {"status": {}, "nav_state": "idle"}, {"state": "running", "message": "Returning to dock"}), "returning")
        self.assertEqual(rch.derive_top_state(mgr, {"status": {}, "nav_state": "idle"}, {"state": "running", "message": "cleaning"}), "cleaning")
        self.assertEqual(rch.derive_top_state(mgr, {"status": {"ext_pwr": 1}, "nav_state": "idle"}, {"state": "idle"}), "docked")
        self.assertEqual(rch.derive_top_state(mgr, {"status": {}, "nav_state": "navigating"}, {"state": "idle"}), "navigating")
        self.assertEqual(rch.derive_top_state(mgr, {"status": {}, "nav_state": "idle"}, {"state": "idle"}), "idle")

    def test_idle_estop_mqtt_and_hash_helpers(self):
        mgr, mission = _FakeMgr(engaged=False), _FakeMission("idle")
        self.assertTrue(rch.is_idle_for_dock(mgr, mission))
        self.assertTrue(rch.check_idle_once(mgr, mission))
        mission.state = "running"
        self.assertFalse(rch.is_idle_for_dock(mgr, mission))
        mission.state = "idle"
        mgr.get_live_state = MagicMock(side_effect=RuntimeError("boom"))
        self.assertFalse(rch.check_idle_once(mgr, mission))

        mgr2 = _FakeMgr(running=True)
        rch.estop_halt_motors(mgr2)
        self.assertEqual([c[1] for c in mgr2.calls], ["/internal/stop", "/internal/vacuum_off", "/internal/brush_off"])
        mgr2.call_driver = MagicMock(side_effect=RuntimeError("down"))
        rch.estop_call_path(mgr2, "/internal/stop")
        self.assertIsNone(rch.engaged_dock_err(_FakeMgr(running=True, engaged=True)))
        self.assertIsNone(rch.engaged_dock_err(_FakeMgr(running=True, engaged=False)))

        mgr3 = _FakeMgr()
        rch.mqtt_toggle_keepout(mgr3, "k1", False)
        mgr3.zones_mgr.toggle_keepout.assert_called_once_with("k1", False)
        mgr3.mqtt_bridge.publish_discovery.assert_called_once()
        rch.mqtt_stop(mgr3, mission)
        self.assertEqual(mission.cancelled, 1)

        with tempfile.TemporaryDirectory() as td:
            fp = os.path.join(td, "a.js")
            with open(fp, "wb") as f:
                f.write(b"abc")
            h = hashlib.sha256()
            rch.hash_asset_file(h, fp)
            rch.hash_asset_file(h, os.path.join(td, "missing.js"))
            self.assertEqual(h.hexdigest(), hashlib.sha256(b"abc").hexdigest())

    def test_meta_sleep_payloads_and_autocal(self):
        mgr, mission = _FakeMgr(stack_mode="mapping"), _FakeMission("idle")
        mgr.status["live_map_meta"] = {"width": 50, "height": 50, "resolution": 0.05, "origin": [0, 0, 0]}
        self.assertEqual(rch.pick_active_meta(mgr)["width"], 50)
        with patch("web.routes_control_helpers.load_furniture_outlines", return_value=[{"id": "t1"}]), \
             patch("web.routes_control_helpers.compute_dock_meta", return_value={"x": 1.0}):
            m_out = rch.live_or_static_meta(mgr)
            self.assertEqual(m_out["furniture_outlines"], [])
            self.assertEqual(m_out["dock"], {"x": 1.0})
            mgr.stack_mode = "nav"
            self.assertEqual(len(rch.live_or_static_meta(mgr)["furniture_outlines"]), 1)

        self.assertTrue(rch.sleep_stack(_FakeMgr(running=False))["success"])
        self.assertFalse(rch.sleep_stack(_FakeMgr(running=True, engaged=True))["success"])
        self.assertTrue(rch.sleep_stack(_FakeMgr(running=True, engaged=False))["success"])
        self.assertIsNone(rch.build_state_payload(mgr, mission)["preview"])
        mission.state = "running"
        self.assertIsNotNone(rch.build_state_payload(mgr, mission)["preview"])
        self.assertEqual(rch.build_diag_payload(mgr)["last_fault"]["code"], "F1")

        self.assertFalse(rch.do_auto_cal_status(_FakeMgr(running=False))["active"])
        self.assertTrue(rch.do_auto_cal_status(_FakeMgr(running=True))["success"])
        self.assertTrue(rch.do_auto_cal_start(_FakeMgr(running=False, engaged=False))["success"])
        self.assertTrue(rch.calib_busy(_FakeMgr(running=True), mission))
        self.assertEqual(asyncio.run(rch.read_json_dict(_FakeReq(body=ValueError("bad")))), {})
        self.assertEqual(asyncio.run(rch.read_json_dict(_FakeReq(body=[1, 2]))), {})
        obj = SimpleNamespace()
        rch.set_app_ctx(obj, {"k": 1})
        self.assertEqual(rch._ctx(SimpleNamespace(app=obj)), {"k": 1})


class RoutesControlHandlerTests(unittest.TestCase):
    def _make_app_ctx(self, running=True, engaged=False):
        app, mgr, mission, cal = _FakeApp(), _FakeMgr(running=running, engaged=engaged), _FakeMission(), _FakeCalibrator()
        rc.register_control_routes(app, mgr, mission, cal)
        return app, mgr, mission, cal

    def test_build_mqtt_state_dock_job_estop_and_watchdog(self):
        mgr, mission = _FakeMgr(running=True, engaged=False), _FakeMission("idle")
        st = rc.build_mqtt_state(mgr, mission)
        self.assertEqual(st["fuel_pct"], 85)
        self.assertEqual(st["mission_state"], "idle")
        res = rc._start_dock_job(mgr, mission, "test", blocking=True)
        self.assertTrue(res["success"])
        self.assertIn("docked", res["message"])
        rc._log_dock_result(mgr, "ctx", {"success": False, "message": "err"})
        mgr.logger.warning.assert_called()
        estop = rc._do_estop(mgr, mission)
        self.assertTrue(estop["success"])
        self.assertEqual(rc.clear_all_errors(mgr, mission)["robot_cleared"], True)

        handlers = rc.make_mqtt_handlers(mgr, mission)
        self.assertEqual(len(handlers), 3)
        handlers[0]("k1", True)
        handlers[1]()
        mgr.last_activity_ts = time.monotonic() - 200.0
        mgr._running = True
        mgr.stack_mode = "nav"
        rc._idle_watchdog_tick(mgr, mission)
        self.assertFalse(mgr.is_running())
        mgr._running = True
        mgr.stack_mode = "mapping"
        rc._idle_watchdog_tick(mgr, mission)
        self.assertFalse(mgr.is_running())

    def test_all_registered_handlers_execute(self):
        app, mgr, mission, cal = self._make_app_ctx(running=False, engaged=False)
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {"NEATO_DATA_DIR": td}):
            self.assertGreater(len(app.router.routes), 20)
            rc._INDEX_HTML_CACHE[0] = None
            with patch("builtins.open", unittest.mock.mock_open(read_data="<h1>__ROBOT_NAME__ __ASSET_VER__</h1>")), \
                 patch("web.routes_control._compute_asset_ver", return_value="1.0-abc12345"):
                idx_resp = asyncio.run(rch.h_index(_FakeReq(app=app)))
                self.assertEqual(idx_resp.status, 200)
            rc._INDEX_HTML_CACHE[0] = None

            prep_resp = SimpleNamespace(headers={})
            asyncio.run(rc._on_static_response_prepare(_FakeReq(path="/static/app.js"), prep_resp))
            self.assertEqual(prep_resp.headers["Cache-Control"], "no-cache")

            self.assertEqual(asyncio.run(rch.h_calib_step(_FakeReq(app=app, body={"step": "front_wall"}))).status, 200)
            cal.fail = True
            self.assertEqual(asyncio.run(rch.h_calib_step(_FakeReq(app=app, body={"step": "front_wall"}))).status, 409)
            self.assertEqual(asyncio.run(rch.h_calib_apply(_FakeReq(app=app))).status, 400)
            cal.fail = False
            self.assertEqual(asyncio.run(rch.h_calib_apply(_FakeReq(app=app))).status, 200)
            self.assertEqual(asyncio.run(rch.h_calib_reset(_FakeReq(app=app))).status, 200)
            self.assertEqual(asyncio.run(rch.h_calibration(_FakeReq(app=app))).status, 200)
            self.assertEqual(asyncio.run(rch.h_calib_step(_FakeReq(app=app, body={"step": "x"}))).status, 200)

            mgr._running = True
            self.assertEqual(asyncio.run(rch.h_calib_step(_FakeReq(app=app, body={"step": "x"}))).status, 409)
            self.assertEqual(asyncio.run(rch.h_diag_run(_FakeReq(app=app, match_info={"id": "ok"}))).status, 200)
            self.assertEqual(asyncio.run(rch.h_diag_run(_FakeReq(app=app, match_info={"id": "miss"}))).status, 404)
            self.assertTrue(_resp_json(asyncio.run(rch.h_stop(_FakeReq(app=app, body={"dock": True}))))["docking"])
            cur_t, _h, _ev = rc.current_dock_job()
            if cur_t is not None:
                cur_t.join(timeout=5.0)
            self.assertTrue(_resp_json(asyncio.run(rch.h_initialpose(_FakeReq(app=app, body={"x": 1.0, "y": 2.0}))))["success"])
            self.assertTrue(_resp_json(asyncio.run(rch.h_nav(_FakeReq(app=app, body={"x": 1.0, "y": 2.0, "yaw": 0.5}))))["success"])
            mgr.nav_state = "idle"
            self.assertTrue(_resp_json(asyncio.run(rch.h_relocalize(_FakeReq(app=app, body={"force_global": True}))))["success"])
            for fn in (rch.h_meta, rch.h_state, rch.h_wake, rch.h_sleep, rch.h_engage, rch.h_undock, rch.h_uart_recover, rch.h_error_clear, rch.h_diag, rch.h_disengage, rch.h_estop, rch.h_dock, rch.h_auto_cal_start, rch.h_auto_cal_stop, rch.h_auto_cal_status):
                self.assertEqual(asyncio.run(fn(_FakeReq(app=app))).status, 200)
            self.assertEqual(asyncio.run(rch.make_driver_post_handler("vacuum_on")(_FakeReq(app=app))).status, 200)


if __name__ == "__main__":
    unittest.main()
