# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for Web UI / MQTT Clear Error propagation to robot and mission state."""

import os
import sys
import threading
import types
import unittest
from unittest.mock import MagicMock, patch

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)


def _register_stub_mod(mod_name: str, attrs: dict):
    if mod_name in sys.modules:
        return
    m = types.ModuleType(mod_name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[mod_name] = m


def _install_driver_stubs():
    """Install minimal ROS message stubs only when running outside ROS 2."""
    for mod_name, attrs in (
        ("aiohttp", {"web": types.SimpleNamespace()}),
        ("geometry_msgs", {}),
        ("geometry_msgs.msg", {"Quaternion": type("Quaternion", (), {})}),
        ("std_srvs", {}),
        ("std_srvs.srv", {"Trigger": type("Trigger", (), {})}),
    ):
        _register_stub_mod(mod_name, attrs)


_install_driver_stubs()

from driver.driver_services import DriverServicesMixin  # noqa: E402
from driver.internal_http import _handle_post  # noqa: E402
from web import config as web_config  # noqa: E402
from web import nav2_manager as nm_mod  # noqa: E402
from web.nav2_manager import Nav2Manager  # noqa: E402
from web.routes_control import build_mqtt_state, clear_all_errors  # noqa: E402


class _FakeDriver(DriverServicesMixin):
    srv_dock = None

    def __init__(self, sock=None):
        self.sock = sock
        self.last_error = "stale fault"
        self.sent = []

    def _send_line(self, line: str) -> bool:
        self.sent.append(line)
        return True


class _FakeMission:
    def __init__(self, state="fault", msg="Localization lost"):
        self.lock = threading.Lock()
        self.thread = None
        self.state = state
        self.message = msg

    def clear_error(self) -> bool:
        with self.lock:
            if self.state in ("fault", "error") and not (self.thread and self.thread.is_alive()):
                self.state, self.message = "idle", "Idle"
                return True
        return False

    def get_status(self) -> dict:
        return {
            "state": self.state, "active_zones": [], "wp_index": 0,
            "wp_total": 0, "message": self.message,
        }


def _make_stub_mgr(running=False, engaged=False, driver_resp=None):
    mgr = object.__new__(Nav2Manager)
    mgr.diag = MagicMock()
    mgr.error_state = {"code": "ROBOT_FAULT", "message": "oops"}
    mgr.latest_status = {"engaged": engaged, "last_error": "boom", "ext_pwr": 1}
    mgr.stack_mode = "error"
    mgr.nav_state = "error"
    mgr.mqtt_bridge = MagicMock()
    mgr.keepout_sync_ok = True
    mgr.last_motion_summary = None
    mgr.docking_active = False
    mgr.is_running = MagicMock(return_value=running)
    mgr.call_driver = MagicMock(return_value=driver_resp or {"success": True, "robot_cleared": True})
    mgr.get_live_state = MagicMock(return_value={"status": mgr.latest_status, "nav_state": mgr.nav_state})
    return mgr


class ClearErrorTests(unittest.TestCase):
    def test_ha_button_for_derives_entity_id(self):
        with patch.object(web_config, "BRIDGE_SWITCH", "switch.neato_vacuum_nav2_bridge"):
            self.assertEqual(web_config._ha_button_for("clear_errors"), "button.neato_vacuum_clear_errors")
        with patch.object(web_config, "BRIDGE_SWITCH", "switch.slugo_bot_nav2_bridge"):
            self.assertEqual(web_config._ha_button_for("update_status"), "button.slugo_bot_update_status")
        with patch.object(web_config, "BRIDGE_SWITCH", ""):
            self.assertEqual(web_config._ha_button_for("clear_errors"), "")

    def test_driver_clear_robot_error_connected_and_disconnected(self):
        drv = _FakeDriver(sock=object())
        res = drv.clear_robot_error()
        self.assertTrue(res["success"])
        self.assertTrue(res["robot_cleared"])
        self.assertEqual(drv.last_error, "")
        self.assertEqual(drv.sent, ["SetUIError clearall"])

        drv_off = _FakeDriver(sock=None)
        res_off = drv_off.clear_robot_error()
        self.assertTrue(res_off["success"])
        self.assertFalse(res_off["robot_cleared"])
        self.assertEqual(drv_off.last_error, "")
        self.assertEqual(drv_off.sent, [])

    def test_internal_http_dispatches_clear_error(self):
        drv = _FakeDriver(sock=object())
        body, status = _handle_post(drv, "/internal/clear_error", {})
        self.assertEqual(status, 200)
        self.assertTrue(body["robot_cleared"])
        self.assertEqual(drv.sent, ["SetUIError clearall"])

    def test_nav2_manager_clear_error_standby_uses_ha_buttons(self):
        mgr = _make_stub_mgr(running=False, engaged=False)
        pressed = []
        with patch.object(nm_mod, "_ha_button_for", side_effect=lambda s: f"button.test_{s}"), \
             patch.object(nm_mod, "_ha_press_button", side_effect=lambda e: (pressed.append(e), True)[1]):
            res = mgr.clear_error()
        self.assertTrue(res["success"])
        self.assertTrue(res["robot_cleared"])
        self.assertEqual(res["robot_clear_via"], "ha_button")
        self.assertEqual(pressed, ["button.test_clear_errors", "button.test_update_status"])
        self.assertIsNone(mgr.error_state)
        self.assertEqual(mgr.latest_status["last_error"], "")
        self.assertEqual(mgr.stack_mode, "standby")
        self.assertEqual(mgr.nav_state, "standby")
        mgr.diag.clear_error.assert_called_once()
        mgr.mqtt_bridge.publish_state.assert_called_once()

    def test_nav2_manager_clear_error_engaged_uses_bridge_only(self):
        mgr = _make_stub_mgr(running=True, engaged=True, driver_resp={"success": True, "robot_cleared": True})
        with patch.object(nm_mod, "_ha_press_button") as mock_btn:
            res = mgr.clear_error()
        self.assertTrue(res["robot_cleared"])
        self.assertEqual(res["robot_clear_via"], "tcp_bridge")
        mgr.call_driver.assert_called_once_with("POST", "/internal/clear_error", {}, timeout=5.0)
        mock_btn.assert_not_called()

    def test_nav2_manager_clear_error_running_disengaged_clears_cliff_latch(self):
        mgr = _make_stub_mgr(running=True, engaged=False, driver_resp={"success": True, "robot_cleared": False})
        mgr.latest_status["cliff_active"] = True
        with patch.object(nm_mod, "_ha_press_button", return_value=True) as mock_btn:
            res = mgr.clear_error()
        self.assertFalse(mgr.latest_status["cliff_active"])
        mgr.call_driver.assert_called_once_with("POST", "/internal/clear_error", {}, timeout=5.0)
        self.assertEqual(res["robot_clear_via"], "ha_button")
        self.assertTrue(mock_btn.called)

    def test_clear_all_errors_resets_mission_fault_for_mqtt(self):
        mgr = _make_stub_mgr(running=False, engaged=False)
        mgr.latest_status["ext_pwr"] = 0
        mission = _FakeMission(state="fault", msg="Localization lost")
        with patch.object(nm_mod, "_ha_press_button", return_value=True):
            res = clear_all_errors(mgr, mission)
        self.assertTrue(res["success"])
        self.assertEqual(mission.state, "idle")
        self.assertEqual(build_mqtt_state(mgr, mission)["state"], "idle")


if __name__ == "__main__":
    unittest.main()
