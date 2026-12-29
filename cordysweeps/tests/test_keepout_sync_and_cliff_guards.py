# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for fail-closed keepout sync, cliff retract guards, and startup MQTT naming."""

import os
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from ros_stubs import install_ros_stubs

install_ros_stubs()

from web import routes_control as rc
from web import routes_map as rm
from web import routes_map_helpers as rmh
from web import standby_helpers as sh


def _read_part(name: str) -> str:
    path = os.path.abspath(os.path.join(APP_DIR, "..", "..", "firmware", "esp32_bridge", "parts", name))
    with open(path, "r", encoding="utf-8") as fp:
        return fp.read()


class KeepoutSyncAndCliffGuardsTests(unittest.TestCase):
    """Covers fail-closed keepout checks, cliff retract guards, and standby charging parity."""

    def test_firmware_cliff_deadline_and_setmotor_stop_guards(self):
        p10 = _read_part("10_lds_tap_and_transport.h")
        self.assertIn("inline uint32_t nonzero_deadline(uint32_t now_ms, uint32_t dur_ms)", p10)
        self.assertIn("inline bool cliff_retracting_now(uint32_t now_ms)", p10)
        self.assertIn("pending_stop_wheels = false;", p10)
        p20 = _read_part("20_uart_and_sensors.h")
        self.assertIn("wheel_drop_settle_tries < 2 && !cliff_hold_active(now_ms)", p20)
        self.assertIn("char lbuf[96];", p20)
        self.assertIn("else if (seen_left && seen_right)", p20)
        self.assertIn("if (ext_pwr == 0) vext_v = 0.0f;", p20)
        p40 = _read_part("40_tcp_protocol.h")
        self.assertIn("if (managed_wheel_stop && !cliff_retr)", p40)
        self.assertIn("if (is_wheel_stop && cliff_retr)", p40)
        p50 = _read_part("50_scheduler_and_wifi.h")
        self.assertEqual(p50.count("if (pending_stop_wheels && !cliff_retracting_now(now_ms))"), 2)
        self.assertGreaterEqual(p50.count("if (cliff_hold_active(now_ms)) return;"), 2)

    def test_finish_nav_ensure_started_fails_when_stack_exited(self):
        stop_mock = MagicMock()
        mgr = SimpleNamespace(sync_keepout_mask=lambda: {"nav2_reload_ok": True}, is_running=lambda: False, stop_stack=stop_mock)
        res = rmh.finish_nav_ensure_started(mgr, keep_stack_on_fail=False)
        self.assertFalse(res["success"])
        self.assertIn("exited", res["message"])
        stop_mock.assert_called_once()

    def test_quiet_remap_fails_closed_on_corrupt_and_reload_failure(self):
        from web.mapping_mixin import MappingManagerMixin
        mm = SimpleNamespace(
            is_running=lambda: False, stop_stack=MagicMock(), logger=MagicMock(),
            _state_lock=threading.Lock(), meta={}, keepout_sync_ok=True, keepout_sync_msg="",
            _keepout_sync_local_err=False, _state_cache_val=None, _state_cache_ts=0.0,
            zones_mgr=SimpleNamespace(compile_keepout_mask=MagicMock(return_value={"skipped_corrupt": True})),
            _apply_standby_keepout_status=lambda _c: setattr(mm, "keepout_sync_msg", "corrupt zones"),
            _spawn_stack_if_idle=MagicMock(),
            _compile_remap_keepout=lambda: MappingManagerMixin._compile_remap_keepout(mm),
        )
        res = MappingManagerMixin.start_quiet_remap(mm)
        self.assertFalse(res["success"])
        self.assertFalse(res["nav2_reload_ok"])
        mm._spawn_stack_if_idle.assert_not_called()
        mm.sync_keepout_mask = lambda: {"nav2_reload_ok": False, "message": "reload err"}
        mm.is_running = lambda: True
        fin = MappingManagerMixin._finish_remap_start(mm)
        self.assertFalse(fin["success"])
        self.assertEqual(fin["keepout_sync_msg"], "reload err")
        mm.stop_stack.assert_called_once()

    def test_mission_start_locked_fails_closed_on_keepout_reload_error(self):
        from web.mission_runner import CleanMissionRunner
        runner = object.__new__(CleanMissionRunner)
        runner.mgr = SimpleNamespace(sync_keepout_mask=lambda: {"nav2_reload_ok": False, "message": "bad mask"})
        res = runner._start_locked(None, True, True, True)
        self.assertFalse(res["success"])
        self.assertFalse(res["keepout_sync_ok"])
        self.assertEqual(res["keepout_sync_msg"], "bad mask")

    def test_disengage_rpc_http_200_success_false_triggers_switch_off(self):
        from web.nav2_manager import Nav2Manager
        mgr = SimpleNamespace(_http_json=lambda *_a, **_kw: {"success": False, "message": "err"}, logger=MagicMock())
        self.assertTrue(Nav2Manager._send_disengage_rpc(mgr))
        mgr._http_json = lambda *_a, **_kw: {"success": True}
        self.assertFalse(Nav2Manager._send_disengage_rpc(mgr))

    def test_standby_ha_and_tcp_clear_charging_when_ext_pwr_zero(self):
        mgr = SimpleNamespace(_standby_gen=0, last_known_ext_pwr=1, last_known_charging=1, last_known_fuel_pct=None, last_known_raw_fuel_pct=None, _robot_target_synced=True, robot_host="10.0.0.2", robot_port=9100, bridge_switch_entity="")
        with patch.object(sh, "_fetch_ha_standby_vals", return_value=(None, True, 0, True, 1)):
            sh._refresh_ha_locked(mgr, 100.0)
        self.assertEqual((mgr.last_known_ext_pwr, mgr.last_known_charging), (0, 0))
        mgr.last_known_ext_pwr, mgr.last_known_charging = 1, 1
        with patch("web.mission_helpers_ops.poll_charger_via_tcp", return_value={"ExtPwrPresent": "0"}):
            sh._refresh_tcp_standby(mgr, 200.0)
        self.assertEqual((mgr.last_known_ext_pwr, mgr.last_known_charging), (0, 0))

    def test_mqtt_robot_name_saved_before_bridge_init(self):
        from mqtt_bridge import MqttBridge
        from robot_profiles_helpers import sync_mqtt_robot_name
        mgr = SimpleNamespace(mqtt_bridge=None)
        sync_mqtt_robot_name(mgr, "Upstairs Bot")
        self.assertEqual(mgr.robot_name, "Upstairs Bot")
        with tempfile.TemporaryDirectory() as td, patch("threading.Thread"):
            bridge = MqttBridge(None, None, None, None, None, None, None, discovery_store_path=os.path.join(td, "disc.json"), robot_name=mgr.robot_name)
        self.assertEqual(bridge.robot_name, "Upstairs Bot")

    def test_watchdog_skips_stop_mapping_when_map_lock_held(self):
        mgr = SimpleNamespace(stop_mapping=MagicMock(), get_logger=lambda: MagicMock())
        with patch.object(rc, "_mapping_explore_done", return_value=(True, "completed")):
            rm._MAPPING_OP_LOCK.acquire()
            try:
                rc._check_mapping_idle_done(mgr)
            finally:
                rm._MAPPING_OP_LOCK.release()
        mgr.stop_mapping.assert_not_called()


if __name__ == "__main__":
    unittest.main()
