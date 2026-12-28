# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Regression tests for pause/resume lifecycle and brush-off route handlers."""

import asyncio
import os
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from ros_stubs import install_ros_stubs

install_ros_stubs()

import mqtt_discovery as md
from mqtt_bridge import MqttBridge
from web import routes_control_helpers as rch, routes_zones as rz
from web.cleaned_tracker import CleanedAreaTracker
from web.mission_runner import CleanMissionRunner
from web.mission_stripes_helpers import handle_stripe_non_ok_impl

class _FakeReq:
    def __init__(self, body=None, match_info=None):
        self._body = body or {}
        self.match_info = match_info or {}

    async def json(self):
        return self._body

class TestPauseResumeAndBrushOffRoutes(unittest.TestCase):
    def _make_pause_runner(self):
        runner = CleanMissionRunner.__new__(CleanMissionRunner)
        runner.cancel_ev = threading.Event()
        runner.pause_ev = threading.Event()
        runner._motors_desired_on = True
        runner._brush_guard = None
        runner._set_clean_motors = MagicMock()
        runner.mgr = MagicMock()
        runner.mgr.is_running.return_value = True
        runner.mgr.get_live_state.return_value = {
            "nav_state": "cancelled",
            "status": {"engaged": True, "wheel_drops": False, "amcl": [0.0, 0.0, 0.0]},
        }
        return runner

    def test_poll_and_stripe_return_paused_and_resume(self):
        runner = self._make_pause_runner()
        runner.pause_ev.set()
        st, _xy, _ts = runner._poll_nav_step(None, False, True, True, (1.0, 0.0), None, 0.0)
        self.assertEqual(st, "paused")
        self.assertEqual(runner._poll_done_reason({"nav_state": "cancelled"}, {}, [0.0, 0.0, 0.0], False, True, True), "paused")
        runner.pause_ev.clear()
        self.assertTrue(handle_stripe_non_ok_impl(runner, {"vacuum": True, "brush": True}, {"idx": 2}, "paused", 3, "Hall"))
        runner._set_clean_motors.assert_called_once()
        runner.mgr.call_driver.assert_called_with("POST", "/internal/profile", {"profile": "clean"}, timeout=5.0)

    def test_mqtt_vacuum_discovery_fan_speed_and_resume(self):
        desired = md.build_discovery_map("slugo_nav2", "Slugo Nav2", "0.0.1-alpha.179", {"cleaning_zones": [], "keepout_zones": [], "brush_off_zones": []})
        vac = desired["homeassistant/vacuum/slugo_nav2/vacuum/config"]
        self.assertNotIn("battery", vac["supported_features"])
        self.assertNotIn("status", vac["supported_features"])
        self.assertIn("fan_speed", vac["supported_features"])
        self.assertEqual(vac["fan_speed_list"], ["eco", "normal", "turbo"])
        self.assertIn("fuel_valid", desired["homeassistant/sensor/slugo_nav2/battery/config"]["value_template"])
        self.assertIn("ext_pwr is not none", desired["homeassistant/binary_sensor/slugo_nav2/docked/config"]["value_template"])
        vp = md.build_vacuum_state_payload({"state": "docked", "suction_preset": "turbo"})
        self.assertEqual(vp, {"state": "docked", "fan_speed": "turbo"})
        self.assertNotIn("battery_level", vp)

        br = MqttBridge.__new__(MqttBridge)
        br.prefix = "slugo_nav2"
        br.on_resume = MagicMock()
        br.on_clean_all = MagicMock()
        br.on_pause = MagicMock()
        br.on_stop = MagicMock()
        br.on_dock = MagicMock()
        br.on_suction_preset = MagicMock()
        br.get_state_fn = lambda: {"mission_state": "paused", "state": "paused"}
        br._dispatch_command("slugo_nav2/cmd/vacuum", "start")
        br.on_resume.assert_called_once()
        br.on_clean_all.assert_not_called()
        br._dispatch_command("slugo_nav2/cmd/fan_speed", "turbo")
        br.on_suction_preset.assert_called_once_with("turbo")

    def test_brush_off_routes_publish_discovery_and_bump_version(self):
        mgr = MagicMock()
        mgr.zones_version = 0
        mgr.zones_mgr.upsert_brush_off.return_value = {"id": "b1", "name": "Rug", "enabled": True}
        mgr.zones_mgr.toggle_brush_off.return_value = {"id": "b1", "enabled": False}
        mgr.zones_mgr.delete_brush_off.return_value = True
        asyncio.run(rz._h_brush_off_upsert(mgr, _FakeReq(body={"name": "Rug"})))
        asyncio.run(rz._h_brush_off_toggle(mgr, _FakeReq(body={"enabled": False}, match_info={"id": "b1"})))
        asyncio.run(rz._h_brush_off_del(mgr, _FakeReq(match_info={"id": "b1"})))
        self.assertEqual(mgr.zones_version, 3)
        self.assertEqual(mgr.mqtt_bridge.publish_discovery.call_count, 3)
        self.assertEqual(mgr.mqtt_bridge.publish_state.call_count, 3)

    def test_standby_telemetry_and_path_rev(self):
        mgr = SimpleNamespace(last_known_fuel_pct=None, last_known_ext_pwr=1, _ha_standby_ts=1e9)
        fv, lf, ep = rch.resolve_standby_telemetry(mgr, {"engaged": False, "fuel_valid": False, "fuel_pct": 0.0, "ext_pwr": 0})
        self.assertEqual((fv, lf, ep), (False, None, 1))
        self.assertEqual(rch.derive_top_state(SimpleNamespace(error_state=None, docking_active=False), {"status": {"engaged": False, "ext_pwr": 0}, "nav_state": "standby"}, {"state": "idle"}, eff_ext_pwr=1), "docked")

        tr = CleanedAreaTracker({"width": 80, "height": 80, "resolution": 0.05, "origin": [0.0, 0.0, 0.0]})
        tr.actual_path = [[0.0, 0.0, 1], [0.2, 0.0, 1], [0.4, 0.0, 1]]
        tr._path_meta = [[0.0, 0.0, 0.0, 0.0], [0.2, 0.0, 0.2, 0.0], [0.4, 0.0, 0.4, 0.0]]
        self.assertEqual(tr.path_rev, 0)
        tr._apply_tail_warp(0, 3, 0.05, 0.02, 0.0, 0.4, 0.0)
        self.assertEqual(tr.path_rev, 1)

if __name__ == "__main__":
    unittest.main()
