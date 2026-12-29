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
        p00 = _read_part("00_header_and_types.h")
        self.assertIn("inline uint8_t standalone_suppress_replies = 0;", p00)
        self.assertIn("inline uint32_t standalone_suppress_until_ms = 0;", p00)
        p10 = _read_part("10_lds_tap_and_transport.h")
        self.assertIn("inline uint32_t nonzero_deadline(uint32_t now_ms, uint32_t dur_ms)", p10)
        self.assertIn("inline bool cliff_retracting_now(uint32_t now_ms)", p10)
        self.assertIn("pending_stop_wheels = false;", p10)
        self.assertIn("standalone_suppress_replies = 0;", p10)
        p20 = _read_part("20_uart_and_sensors.h")
        self.assertIn("wheel_drop_settle_tries < 2 && !cliff_hold_active(now_ms)", p20)
        self.assertIn("char lbuf[96];", p20)
        self.assertIn("else if (seen_left && seen_right)", p20)
        self.assertIn("if (ext_pwr == 0) vext_v = 0.0f;", p20)
        self.assertIn("inline bool is_standalone_injected_stop_ack(", p20)
        self.assertNotIn("is_standalone_setmotor_ack", p20)
        self.assertIn("setmotor lwheeldist 0 rwheeldist 0 speed 0", p20)
        self.assertIn("setmotor lwheeldist %d rwheeldist %d speed 20", p20)
        self.assertIn("} else if (is_standalone_injected_stop_ack(payload)) {", p20)
        self.assertIn("if (!wheels_moving && raw_clean_motor_mask == 0) motors_active = false;", p20)
        self.assertLess(p20.index("sniff_standalone_interlocks(uart, payload);", p20.index("on_uart_rx_body")), p20.index("is_standalone_injected_stop_ack(payload)", p20.index("on_uart_rx_body")))
        self.assertIn("standalone_suppress_replies--;", p20)
        p40 = _read_part("40_tcp_protocol.h")
        self.assertIn("inline void apply_vext_hysteresis(float vext, int raw_ext = -1)", p20)
        self.assertIn("apply_vext_hysteresis(raw_vext, raw_ext);", p20)
        self.assertIn("if (chassis_is_round) {", p20)
        self.assertIn("lds_scan_front_box_sym = 9.9f;", p10)
        self.assertIn("const float fb_x_min = fmaxf(0.05f, t_front - 0.02f);", p20)
        self.assertIn("const float eff_hw = chassis_eff_half_w();", p20)
        self.assertIn("bool in_round_w = (!chassis_is_round) || (fabsf(by_body) <= (eff_hw - 0.005f));", p20)
        self.assertIn("if (fabsf(by_body) <= (eff_hw - 0.005f) && eff_fwd && eff_px < lds_scan_front_box_sym)", p20)
        self.assertIn("bool vext_ok = (raw_vext >= 0.0f && raw_vext <= 100.0f);", p20)
        self.assertIn("if (vext_ok || ext_ok) auto_power_polled = true;", p20)
        self.assertIn("else if (raw_ext == 0 || raw_ext == 1) ext_pwr = raw_ext;", p20)
        self.assertIn("mv >= 0.0f && mv <= 100000.0f", p20)
        self.assertIn("float r_eff = fmaxf(0.05f, base_r + fmaxf(0.0f, half_w_eff - d_half_w));", _read_part("30_path_and_clearance.h"))
        self.assertIn("lds_edge_fit_ry_center_proj - chassis_eff_half_w()", _read_part("35_motion_control.h")); self.assertIn("1.15f * chassis_eff_front_x()", _read_part("35_motion_control.h"))
        self.assertIn("ascii_lower_str(payload.substr(s, e - s))", p20)
        self.assertNotIn("if (!managed_mode) {\n      standalone_suppress_replies = 0;", p40)
        self.assertNotIn("if (is_standalone_injected_stop_ack(line))", p40)
        self.assertEqual(p40.count("if (!managed_mode) flush_standalone_rejected_stops(uart, final_off_mask, has_wheel_ctrl && !wheel_nz && !wheel_act && !cliff_retr);"), 3)
        self.assertIn("lds_scan_front_box_sym", _read_part("00_header_and_types.h"))
        self.assertIn("lds_lat_offset_m / r", p20[p20.index("ingest_lds_scan_360"):])
        self.assertIn("float box_front = (motion_profile == PROFILE_EDGE && wall_sensor_side != 0) ? front_box_x : lds_scan_front_box_sym;", _read_part("35_motion_control.h"))
        self.assertIn("if (managed_wheel_stop && !cliff_retr)", p40)
        self.assertIn("if (is_wheel_stop && cliff_retr)", p40)
        p50 = _read_part("50_scheduler_and_wifi.h")
        self.assertEqual(p50.count("if (pending_stop_wheels && !cliff_retracting_now(now_ms))"), 2)
        self.assertGreaterEqual(p50.count("if (cliff_hold_active(now_ms)) return;"), 2)

    def test_finish_nav_ensure_started_fails_when_stack_exited(self):
        stop_mock = MagicMock()
        mgr = SimpleNamespace(_state_lock=threading.Lock(), keepout_sync_ok=True, keepout_sync_msg="", _keepout_sync_local_err=False, _state_cache_val=None, _state_cache_ts=0.0, sync_keepout_mask=lambda: {"nav2_reload_ok": True}, is_running=lambda: False, stop_stack=stop_mock)
        res = rmh.finish_nav_ensure_started(mgr, keep_stack_on_fail=False)
        self.assertFalse(res["success"])
        self.assertIn("exited", res["message"])
        self.assertNotIn("keepout_sync_ok", res)
        stop_mock.assert_called_once()
        restarted = SimpleNamespace(_state_lock=threading.Lock(), keepout_sync_ok=True, keepout_sync_msg="", _keepout_sync_local_err=False, _state_cache_val=None, _state_cache_ts=0.0, sync_keepout_mask=lambda: {"nav2_reload_ok": True, "standby": True}, is_running=lambda: True, stop_stack=MagicMock())
        r2 = rmh.finish_nav_ensure_started(restarted, keep_stack_on_fail=False)
        self.assertFalse(r2["success"])
        self.assertFalse(restarted.keepout_sync_ok)
        restarted.stop_stack.assert_not_called()
        restarted._proc_lock = threading.Lock()
        own_proc = SimpleNamespace(poll=lambda: None)
        other_proc = SimpleNamespace(poll=lambda: None)
        restarted.proc = own_proc
        self.assertIsNone(rmh.apply_standby_keepout_if_stopped(restarted, 1))
        rmh._eval_standby_or_exit(restarted, "Nav2 stack", False, expected_proc=other_proc)
        restarted.stop_stack.assert_not_called()
        rmh._eval_standby_or_exit(restarted, "Nav2 stack", False, expected_proc=own_proc)
        restarted.stop_stack.assert_called_once()

    def test_quiet_remap_fails_closed_on_corrupt_and_reload_failure(self):
        from web.mapping_mixin import MappingManagerMixin
        mm = SimpleNamespace(
            is_running=lambda: True, stop_stack=MagicMock(), logger=MagicMock(),
            _state_lock=threading.Lock(), meta={}, keepout_sync_ok=True, keepout_sync_msg="",
            _keepout_sync_local_err=False, _state_cache_val=None, _state_cache_ts=0.0,
            zones_mgr=SimpleNamespace(compile_keepout_mask=MagicMock(return_value={"skipped_corrupt": True})),
            _apply_standby_keepout_status=lambda _c: setattr(mm, "keepout_sync_msg", "corrupt zones"),
            _spawn_stack_if_idle=MagicMock(),
            _with_keepout_sync_fields=lambda r: MappingManagerMixin._with_keepout_sync_fields(mm, r),
            _compile_remap_keepout=lambda: MappingManagerMixin._compile_remap_keepout(mm),
        )
        res = MappingManagerMixin.start_quiet_remap(mm)
        self.assertFalse(res["success"])
        self.assertFalse(res["nav2_reload_ok"])
        mm.stop_stack.assert_not_called()
        mm._spawn_stack_if_idle.assert_not_called()
        mm.sync_keepout_mask = lambda: {"nav2_reload_ok": False, "message": "reload err"}
        fin = MappingManagerMixin._finish_remap_start(mm)
        self.assertFalse(fin["success"])
        self.assertEqual(fin["keepout_sync_msg"], "reload err")
        mm.stop_stack.assert_called_once()
        mm.keepout_sync_ok, mm.keepout_sync_msg = False, "corrupt zones"
        mm._in_mapping_or_remap = lambda: False
        mm.stop_stack = lambda: {"success": True}
        self.assertFalse(MappingManagerMixin.stop_mapping(mm)["keepout_sync_ok"])

    def test_mission_start_locked_clears_error_before_launch_and_guards_toctou(self):
        from web.mission_runner import CleanMissionRunner
        runner = object.__new__(CleanMissionRunner)
        runner.message = "ok"
        runner.mgr = SimpleNamespace(_state_lock=threading.Lock(), keepout_sync_ok=True, keepout_sync_msg="", _keepout_sync_local_err=False, _state_cache_val=None, _state_cache_ts=0.0, sync_keepout_mask=lambda: {"nav2_reload_ok": False, "message": "bad mask"}, is_running=lambda: True)
        res = runner._start_locked(None, True, True, True)
        self.assertFalse(res["success"])
        self.assertEqual(res["keepout_sync_msg"], "bad mask")
        runner.mgr.sync_keepout_mask = lambda: {"nav2_reload_ok": True, "standby": True}
        r_toctou = runner._start_locked(None, True, True, True)
        self.assertFalse(r_toctou["success"])
        self.assertFalse(runner.mgr.keepout_sync_ok)
        self.assertFalse(r_toctou["keepout_sync"]["nav2_reload_ok"])
        self.assertEqual(r_toctou["keepout_sync"]["result"], -1)
        self.assertFalse(r_toctou["keepout_sync"]["standby"])
        order = []
        runner.mgr.is_running = lambda: False
        runner.mgr.error_state = {"code": "old"}
        runner.mgr.last_preview = None
        runner.mgr.clear_error = lambda: order.append("clear")
        runner.mgr.mqtt_bridge = SimpleNamespace(publish_state=lambda: order.append("pub"))
        runner._select_zones = lambda _z: ([], [{"id": "z1"}])
        runner._build_start_plan = lambda *_a: ({"stats": {}}, [{"waypoints": [1]}])
        runner._count_plan_wps = lambda _zp: 1
        runner._launch_mission_thread = lambda *_a, **_kw: order.append("launch")
        self.assertTrue(runner._start_locked(None, True, True, True)["success"])
        self.assertEqual(order, ["clear", "launch", "pub"])

    def test_disengage_rpc_fails_closed_on_missing_or_false_success(self):
        from web.nav2_manager import Nav2Manager
        mgr = SimpleNamespace(_http_json=lambda *_a, **_kw: {"success": False, "message": "err"}, logger=MagicMock())
        self.assertTrue(Nav2Manager._send_disengage_rpc(mgr))
        mgr._http_json = lambda *_a, **_kw: {}
        self.assertTrue(Nav2Manager._send_disengage_rpc(mgr))
        mgr._http_json = lambda *_a, **_kw: {"success": True}
        self.assertFalse(Nav2Manager._send_disengage_rpc(mgr))
        crashed = SimpleNamespace(stack_mode="nav", is_running=lambda: False, stop_stack=MagicMock(), logger=MagicMock())
        standby = SimpleNamespace(stack_mode="standby", is_running=lambda: False, stop_stack=MagicMock(), logger=MagicMock())
        with patch("web.nav2_manager._turn_bridge_switch_off") as sw_off:
            Nav2Manager.disengage(crashed)
            Nav2Manager.disengage(standby)
        sw_off.assert_called_once_with(crashed.logger, crashed)

    def test_standby_ha_and_tcp_only_clear_charging_on_fresh_zero(self):
        mgr = SimpleNamespace(_standby_gen=0, last_known_ext_pwr=0, last_known_charging=0, last_known_fuel_pct=None, last_known_raw_fuel_pct=None, _robot_target_synced=True, robot_host="10.0.0.2", robot_port=9100, bridge_switch_entity="")
        with patch.object(sh, "_fetch_ha_standby_vals", return_value=(None, True, None, True, 1)):
            sh._refresh_ha_locked(mgr, 100.0)
        self.assertEqual((mgr.last_known_ext_pwr, mgr.last_known_charging), (None, 1))
        mgr.last_known_ext_pwr = 0
        with patch.object(sh, "_fetch_ha_standby_vals", return_value=(None, True, 0, True, 1)):
            sh._refresh_ha_locked(mgr, 101.0)
        self.assertEqual((mgr.last_known_ext_pwr, mgr.last_known_charging), (0, 0))
        with patch("web.mission_helpers_ops.poll_charger_via_tcp", return_value={}):
            sh._refresh_tcp_standby(mgr, 199.0)
        self.assertEqual(mgr.last_known_ext_pwr, 0)
        with patch("web.mission_helpers_ops.poll_charger_via_tcp", return_value={"ChargingActive": "1"}):
            sh._refresh_tcp_standby(mgr, 200.0)
        self.assertEqual((mgr.last_known_ext_pwr, mgr.last_known_charging), (None, 1))
        with patch("web.mission_helpers_ops.poll_charger_via_tcp", return_value={"ExtPwrPresent": "0", "ChargingActive": "1"}):
            sh._refresh_tcp_standby(mgr, 201.0)
        self.assertEqual((mgr.last_known_ext_pwr, mgr.last_known_charging), (0, 0))

    def test_spawn_resets_keepout_and_valid_remap_preserves_live_error(self):
        from web.mapping_mixin import MappingManagerMixin
        from web.nav2_manager import Nav2Manager
        nm = SimpleNamespace(_state_lock=threading.Lock(), logger=MagicMock(), proc=None, stack_mode="standby", keepout_sync_ok=True, keepout_sync_msg="Standby", _keepout_sync_local_err=False, _state_cache_val=None, _state_cache_ts=0.0)
        with patch("web.nav2_manager.subprocess.Popen", return_value=SimpleNamespace(poll=lambda: None)), patch("web.nav2_manager_helpers.build_launch_env", return_value={}):
            Nav2Manager._spawn_nav_proc(nm)
        self.assertEqual((nm.keepout_sync_ok, nm.keepout_sync_msg), (False, "Pending startup sync"))
        self.assertFalse(Nav2Manager._nav_stack_warm_and_synced(nm))
        mm = SimpleNamespace(_state_lock=threading.Lock(), meta={}, keepout_sync_ok=False, keepout_sync_msg="live err", _keepout_sync_local_err=True, zones_mgr=SimpleNamespace(compile_keepout_mask=MagicMock(return_value={"enabled_keepouts": 1})))
        self.assertIsNone(MappingManagerMixin._compile_remap_keepout(mm))
        self.assertEqual((mm.keepout_sync_ok, mm.keepout_sync_msg, mm._keepout_sync_local_err), (False, "live err", True))

    def test_mqtt_robot_name_saved_before_bridge_init(self):
        from mqtt_bridge import MqttBridge
        from robot_profiles_helpers import sync_mqtt_robot_name
        mgr = SimpleNamespace(mqtt_bridge=None)
        sync_mqtt_robot_name(mgr, "Upstairs Bot")
        self.assertEqual(mgr.robot_name, "Upstairs Bot")
        with tempfile.TemporaryDirectory() as td, patch("threading.Thread"):
            bridge = MqttBridge(None, None, None, None, None, None, None, discovery_store_path=os.path.join(td, "disc.json"), robot_name=mgr.robot_name)
        self.assertEqual(bridge.robot_name, "Upstairs Bot")

    def test_watchdog_skips_stop_mapping_when_lock_held_or_mode_changed(self):
        mgr = SimpleNamespace(is_running=lambda: True, stack_mode="nav", get_live_state=lambda force=True: {"status": {"engaged": False}}, stop_mapping=MagicMock(), get_logger=lambda: MagicMock())
        with patch.object(rc, "_mapping_explore_done", return_value=(True, "completed")):
            rc._check_mapping_idle_done(mgr)
            mgr.stop_mapping.assert_not_called()
            mgr.stack_mode = "mapping"
            rm._MAPPING_OP_LOCK.acquire()
            try:
                rc._check_mapping_idle_done(mgr)
            finally:
                rm._MAPPING_OP_LOCK.release()
        mgr.stop_mapping.assert_not_called()

    def test_reaped_crash_disengage_and_floor_busy_and_derive_charging(self):
        from web import nav2_manager_helpers as nmh, routes_control_helpers as rch, routes_floors as rf
        from web.nav2_manager import Nav2Manager
        dead = SimpleNamespace(poll=lambda: 1, pid=99999)
        crashed = object.__new__(Nav2Manager)
        crashed._proc_lock, crashed._state_lock, crashed.sync_lock = threading.RLock(), threading.RLock(), threading.Lock()
        crashed.proc, crashed.stack_mode, crashed.nav_state, crashed.error_state = dead, "nav", "idle", None
        crashed._bridge_switch_dirty, crashed.last_amcl, crashed.has_known_pose = True, [0.0, 0.0, 0.0], False
        crashed.latest_status, crashed.latest_scan, crashed.zones_mgr, crashed.logger = {}, [], SimpleNamespace(get_all=lambda: {}), MagicMock()
        crashed._default_status_fn = lambda: {}
        crashed._reset_http_conn = lambda: None
        crashed._terminate_proc_group = lambda _p: None
        self.assertFalse(crashed.is_running())
        self.assertEqual(crashed.stack_mode, "standby")
        with patch("web.nav2_manager._turn_bridge_switch_off", return_value=False) as sw_fail:
            crashed.disengage()
        sw_fail.assert_called_once_with(crashed.logger, crashed)
        self.assertTrue(crashed._bridge_switch_dirty)
        with patch("web.nav2_manager._turn_bridge_switch_off", return_value=True) as sw_off:
            crashed.disengage()
        sw_off.assert_called_once_with(crashed.logger, crashed)
        self.assertFalse(crashed._bridge_switch_dirty)
        crashed.proc, crashed._bridge_switch_dirty = SimpleNamespace(poll=lambda: None), True
        with patch("web.nav2_manager._turn_bridge_switch_off", return_value=True) as sw_skip:
            from web.mapping_mixin import finish_disengage_switch
            finish_disengage_switch(crashed, True, sw_skip)
        sw_skip.assert_not_called()
        self.assertTrue(crashed._bridge_switch_dirty)
        self.assertTrue(rf._floor_switch_busy(SimpleNamespace(_nav_starting_cnt=1, stack_mode="standby"), None))
        calls = iter([{"floor_id": "main", "keepout_pgm": "p", "keepout_yaml": "y"}, {"floor_id": "upper"}])
        smgr = SimpleNamespace(sync_lock=threading.Lock(), _state_lock=threading.Lock(), meta={}, zones_mgr=SimpleNamespace(compile_keepout_mask=lambda *_a, **_kw: {"enabled_keepouts": 1}), is_running=lambda: False)
        self.assertFalse(nmh.sync_keepout_mask_locked(smgr, lambda: next(calls))["nav2_reload_ok"])
        idle_m = SimpleNamespace(error_state=None, docking_active=False)
        self.assertEqual(rch.derive_top_state(idle_m, {"status": {}, "nav_state": "standby"}, {"state": "idle"}, eff_ext_pwr=None, eff_chg=1), "docked")
        self.assertEqual(rch.derive_top_state(idle_m, {"status": {}, "nav_state": "standby"}, {"state": "idle"}, eff_ext_pwr=0, eff_chg=1), "idle")

    def test_proc_replacement_guards_vext_mqtt_and_busy_routes(self):
        import asyncio
        from mqtt_discovery import _add_binary_sensors
        from web import routes_control_helpers as rch, routes_floors as rf
        p_old, p_new = SimpleNamespace(poll=lambda: None), SimpleNamespace(poll=lambda: None)
        mm = SimpleNamespace(_proc_lock=threading.Lock(), _state_lock=threading.Lock(), proc=p_new, keepout_sync_ok=True, keepout_sync_msg="ok", _keepout_sync_local_err=False, _state_cache_val=None, _state_cache_ts=0.0, is_running=lambda: True, stop_stack=MagicMock(), sync_keepout_mask=lambda: {"nav2_reload_ok": True, "standby": True})
        r_rep = rmh.finish_nav_ensure_started(mm, keep_stack_on_fail=False, expected_proc=p_old)
        self.assertIn("replaced", r_rep["message"])
        self.assertTrue(mm.keepout_sync_ok)
        mm.stop_stack.assert_not_called()
        mm.sync_keepout_mask = lambda: {"nav2_reload_ok": True}
        r_rep2 = rmh.finish_nav_ensure_started(mm, keep_stack_on_fail=False, expected_proc=p_old)
        self.assertFalse(r_rep2["success"])
        self.assertIn("replaced", r_rep2["message"])
        self.assertEqual(rm._map_start_precheck_err(SimpleNamespace(_nav_starting_cnt=1, calibrator=None))["_status"], 409)
        self.assertIn("startup", rf._activate_floor_locked(SimpleNamespace(_nav_starting_cnt=1), None, "main")[0]["error"])
        tmgr = SimpleNamespace(_standby_gen=0, last_known_ext_pwr=0, last_known_charging=0, last_known_fuel_pct=None, last_known_raw_fuel_pct=None, _robot_target_synced=True, robot_host="10.0.0.2", robot_port=9100, bridge_switch_entity="")
        with patch("web.mission_helpers_ops.poll_charger_via_tcp", return_value={"ExtPwrPresent": "0", "VExtV": "16.50"}):
            sh._refresh_tcp_standby(tmgr, 300.0)
        self.assertEqual(tmgr.last_known_ext_pwr, 1)
        desired = {}
        _add_binary_sensors(desired, "bot", [], {})
        self.assertIn("charging_active", desired["homeassistant/binary_sensor/bot/docked/config"]["value_template"])
        bmgr = SimpleNamespace(_nav_starting_cnt=1, stack_mode="standby", docking_active=False, error_state=None, last_motion_summary=None, last_preview=None, last_known_fuel_pct=90.0, last_known_ext_pwr=1, last_known_charging=0, last_known_raw_fuel_pct=90.0, standby_fuel_live=True, get_live_state=lambda force=False: {"status": {"engaged": False, "fuel_valid": False}, "scan": [], "nav_state": "standby", "keepout_sync": {"ok": True}})
        bmiss = SimpleNamespace(get_status=lambda: {"state": "idle"})
        self.assertTrue(rch.build_state_payload(bmgr, bmiss)["nav_starting"])
        req = SimpleNamespace(app={"_rc_ctx": {"mgr": bmgr, "mission": bmiss, "calibrator": None}})
        self.assertEqual(asyncio.run(rch.h_engage(req)).status, 409)
        self.assertEqual(asyncio.run(rch.h_undock(req)).status, 409)

    def test_standalone_switch_off_vext_low_dock_map_block_and_engage_guard(self):
        from web import config as wcfg, routes_control as rc_mod, routes_floors as rf, routes_robots as rr
        with patch.object(wcfg, "BRIDGE_SWITCH", ""), patch.object(wcfg, "SUPERVISOR_TOKEN", "tok"):
            self.assertTrue(wcfg._turn_bridge_switch_off(MagicMock()))
        dmgr = SimpleNamespace(is_running=lambda: False, _bridge_switch_dirty=True, stop_stack=MagicMock())
        dmgr.disengage = MagicMock(side_effect=lambda **_kw: setattr(dmgr, "_bridge_switch_dirty", False))
        rr._stop_stack_if_running(dmgr)
        dmgr._bridge_switch_dirty = True
        rf._stop_stack_if_running(dmgr)
        self.assertEqual(dmgr.disengage.call_count, 2)
        dmgr.disengage.assert_called_with(_lock_held=True)
        dmgr.stop_stack.assert_not_called()
        self.assertEqual(rm._map_start_precheck_err(SimpleNamespace(calibrator=None, _nav_starting_cnt=0, docking_active=True))["_status"], 409)
        self.assertEqual(rm._map_start_precheck_err(SimpleNamespace(calibrator=None, _nav_starting_cnt=0, _undock_active=True))["_status"], 409)
        umgr = SimpleNamespace(calibrator=None, _nav_starting_cnt=0, _undock_active=True, stack_mode="nav", docking_active=False)
        self.assertIn("undock", rc_mod.nav_busy_msg({"mgr": umgr, "mission": SimpleNamespace(get_status=lambda: {"state": "idle"}), "calibrator": None}).lower())
        tmgr = SimpleNamespace(_standby_gen=0, last_known_ext_pwr=1, last_known_charging=1, last_known_fuel_pct=None, last_known_raw_fuel_pct=None, _robot_target_synced=True, robot_host="10.0.0.2", robot_port=9100, bridge_switch_entity="")
        with patch("web.mission_helpers_ops.poll_charger_via_tcp", return_value={"ExtPwrPresent": "1", "VExtV": "0.2", "ChargingActive": "1"}):
            sh._refresh_tcp_standby(tmgr, 400.0)
        self.assertEqual((tmgr.last_known_ext_pwr, tmgr.last_known_charging), (0, 0))
        from web.nav2_manager import Nav2Manager
        emgr = object.__new__(Nav2Manager)
        emgr._state_lock, emgr._proc_lock = threading.RLock(), threading.RLock()
        emgr.proc, emgr.has_known_pose, emgr.last_amcl, emgr.logger = SimpleNamespace(poll=lambda: None), False, [0.0, 0.0, 0.0], MagicMock()
        seen = []
        emgr.ensure_started = lambda **_kw: {"success": True}
        emgr.call_driver = lambda *_a, **_kw: (seen.append(emgr._nav_starting_cnt), {"success": False, "message": "boom"})[1]
        emgr.stop_proc_if_same = MagicMock(return_value=True)
        self.assertFalse(emgr.engage()["success"])
        self.assertEqual(seen, [1])
        self.assertEqual(emgr._nav_starting_cnt, 0)
        emgr.stop_proc_if_same.assert_called_once_with(emgr.proc)

    def test_bridge_switch_lock_spawn_gen_robot_abort_and_deadband_vext(self):
        from driver.esp_transport import EspTransportMixin
        from web import mapping_mixin as mm, mission_runner as mr, routes_control as rc_mod, routes_control_helpers as rch, routes_robots as rr
        p2 = SimpleNamespace(poll=lambda: None)
        real_mgr = SimpleNamespace(_proc_lock=threading.RLock(), _bridge_switch_lock=threading.Lock(), _spawn_gen=1, proc=p2, _bridge_switch_dirty=True, stop_stack=MagicMock(), logger=MagicMock())
        mm._stop_target_or_stack(real_mgr, None)
        real_mgr.stop_stack.assert_not_called()
        real_mgr.proc = None
        sw_fn = MagicMock(return_value=True)
        rm._MAPPING_OP_LOCK.acquire()
        try:
            self.assertTrue(mm.finish_disengage_switch(real_mgr, True, sw_fn, expected_gen=1))
        finally:
            rm._MAPPING_OP_LOCK.release()
        sw_fn.assert_called_once()
        bad_sw = SimpleNamespace(is_running=lambda: False, _bridge_switch_dirty=True, disengage=lambda **_kw: {"success": True})
        with self.assertRaises(RuntimeError):
            rr._stop_stack_if_running(bad_sw)
        et = object.__new__(EspTransportMixin)
        et.bridge_switch_entity, et.sup_token, et._esphome_http_switch = "", "tok", MagicMock()
        et.ha_switch(False)
        et._esphome_http_switch.assert_not_called()
        self.assertTrue(bool(rch._auto_cal_busy_msg(SimpleNamespace(_undock_cnt=1), None, None)))
        self.assertEqual(rc_mod._start_dock_job(SimpleNamespace(_nav_starting_cnt=1), MagicMock(), "t")["_status"], 409)
        mrun = object.__new__(mr.CleanMissionRunner)
        mrun.mgr = SimpleNamespace(_undock_cnt=1)
        self.assertEqual(mrun._start_conflict_err(False)["_status"], 409)
        ctx = {"mgr": SimpleNamespace(_nav_starting_cnt=0, _undock_cnt=0, calibrator=None, stack_mode="nav", docking_active=False), "mission": SimpleNamespace(get_status=lambda: {"state": "idle"}), "calibrator": None}
        self.assertIsNone(rc_mod.try_begin_bridge_op(ctx, "undock"))
        self.assertIsNotNone(rc_mod.try_begin_bridge_op(ctx, "undock"))
        rc_mod.end_bridge_op(ctx["mgr"], "undock")
        self.assertFalse(rc_mod.undock_is_active(ctx["mgr"]))
        dm = SimpleNamespace(last_known_ext_pwr=0, last_known_charging=0)
        sh._apply_tcp_power_flags(dm, {"VExtV": "7.5", "ChargingActive": "1"})
        self.assertEqual((dm.last_known_ext_pwr, dm.last_known_charging), (None, 1))
        dm2 = SimpleNamespace(last_known_ext_pwr=1, last_known_charging=1)
        sh._apply_tcp_power_flags(dm2, {"VExtV": "7.5"})
        self.assertEqual((dm2.last_known_ext_pwr, dm2.last_known_charging), (1, 1))
        dm3 = SimpleNamespace(last_known_ext_pwr=1, last_known_charging=1)
        sh._apply_tcp_power_flags(dm3, {"ExtPwrPresent": "1", "VExtV": "0.0"})
        self.assertEqual((dm3.last_known_ext_pwr, dm3.last_known_charging), (0, 0))
        dm4 = SimpleNamespace(last_known_ext_pwr=1, last_known_charging=1)
        sh._apply_tcp_power_flags(dm4, {"VExtV": "4.97"})
        self.assertEqual(dm4.last_known_ext_pwr, 0)
        dm5 = SimpleNamespace(last_known_ext_pwr=0, last_known_charging=0)
        sh._apply_tcp_power_flags(dm5, {"VExtV": "9.97"})
        self.assertEqual(dm5.last_known_ext_pwr, 0)

    def test_bridge_op_lock_order_cancel_safety_and_route_guards(self):
        import asyncio
        from web import mapping_mixin as mm, mission_runner as mr, nav2_manager_helpers as nmh, routes_control as rc_mod, routes_control_helpers as rch, routes_floors as rf
        ctx = {"mgr": SimpleNamespace(_nav_starting_cnt=0, _undock_cnt=0, calibrator=None, stack_mode="nav", nav_state="idle", docking_active=False, get_live_state=MagicMock(side_effect=AssertionError("no HTTP"))), "mission": SimpleNamespace(get_status=lambda: {"state": "idle"}), "calibrator": None}
        rm._MAPPING_OP_LOCK.acquire()
        try:
            self.assertIn("mapping", rc_mod.try_begin_bridge_op(ctx, "engage").lower())
        finally:
            rm._MAPPING_OP_LOCK.release()
        ctx["mgr"].nav_state = "navigating"
        self.assertIn("navigation", rc_mod.try_begin_bridge_op(ctx, "engage").lower())
        ctx["mgr"].nav_state = "idle"
        self.assertIsNone(rc_mod.try_begin_bridge_op(ctx, "engage"))
        rc_mod._exec_reserved_bridge_op(ctx["mgr"], "engage", lambda: {"success": True}, ())
        self.assertEqual(ctx["mgr"]._nav_starting_cnt, 0)
        ctx["mgr"].get_live_state.assert_not_called()
        ctx["mgr"].nav_state = "navigating"
        self.assertTrue(rch.calib_busy(SimpleNamespace(is_running=lambda: False, nav_state="navigating", docking_active=False, _nav_starting_cnt=0, _undock_cnt=0), SimpleNamespace(get_status=lambda: {"state": "idle"})))
        self.assertTrue(rf._floor_switch_busy(SimpleNamespace(stack_mode="nav", nav_state="navigating", docking_active=False, calib_active=False, calibrator=None, _nav_starting_cnt=0, _undock_cnt=0), None))
        self.assertEqual(asyncio.run(rch.h_initialpose(SimpleNamespace(app={"_rc_ctx": ctx}))).status, 409)
        refused = rch._maybe_start_stop_dock(lambda *_a, **_kw: {"success": False, "message": "busy"}, SimpleNamespace(is_running=lambda: True), ctx["mission"], {"success": True}, True)
        self.assertEqual((refused["docking"], refused["dock_error"]), (False, "busy"))
        undock_err = rm._map_start_precheck_err(SimpleNamespace(calibrator=None, _nav_starting_cnt=0, _undock_cnt=1, docking_active=False))
        self.assertIn("undock", undock_err["message"].lower())
        dock_err = rm._map_start_precheck_err(SimpleNamespace(calibrator=None, _nav_starting_cnt=0, _undock_cnt=0, docking_active=True))
        self.assertIn("docking", dock_err["message"].lower())
        dirty = SimpleNamespace(is_running=lambda: False, _bridge_switch_dirty=True, disengage=MagicMock(), calibrator=None, _nav_starting_cnt=0, _undock_cnt=0, nav_state="idle", stack_mode="standby")
        self.assertFalse(rf._stop_stack_if_running(dirty))
        with patch.object(rf, "_resolve_floor_switch_prev", return_value=("main", None)):
            self.assertEqual(rf._activate_floor_locked(dirty, None, "main")[1], 409)
        self.assertEqual(rf._activate_floor_locked(SimpleNamespace(stack_mode="nav", nav_state="standby", _nav_starting_cnt=0, _undock_cnt=1, calibrator=None, calib_active=False, docking_active=False), None, "main")[1], 409)
        mrun = object.__new__(mr.CleanMissionRunner)
        mrun.mgr, mrun.lock, mrun._starting, mrun.thread = SimpleNamespace(_nav_starting_cnt=0, _undock_cnt=0, docking_active=True), threading.Lock(), False, None
        self.assertEqual(mrun._reserve_mission_start(False)["_status"], 409)
        bs_locked = []
        class _TrackLock:
            def __enter__(self): bs_locked.append(1)
            def __exit__(self, *_a): pass
        nmh.reap_dead_proc(SimpleNamespace(_bridge_switch_lock=_TrackLock(), _proc_lock=threading.RLock(), _state_lock=threading.RLock(), proc=None, last_amcl=[0.0, 0.0, 0.0], error_state=None, _default_status_fn=lambda: {}, _reset_http_conn=lambda: None, _terminate_proc_group=lambda _p: None), SimpleNamespace(poll=lambda: 1))
        self.assertEqual(bs_locked, [1])
        self.assertEqual(len(mm._capture_disengage_target(SimpleNamespace(_proc_lock=threading.RLock(), _state_lock=threading.RLock(), proc=None, _spawn_gen=3, _bridge_switch_dirty=False, stack_mode="standby"))), 3)

    def test_dock_sleep_wake_nav_parallax_and_multi_robot_guards(self):
        import asyncio
        from driver import bumper_context as bc
        from driver.esp_transport import EspTransportMixin
        from web import bridge_op_guards as bog, mission_runner as mr, nav2_manager as nm, routes_control as rc_mod, routes_control_helpers as rch, routes_floors as rf, routes_robots as rr
        tx = object.__new__(EspTransportMixin)
        tx.bridge_switch_entity, tx.sup_token, tx._esphome_http_switch = "", "", MagicMock()
        tx.ha_switch(False)
        tx._esphome_http_switch.assert_not_called()
        px, py = bc.lds_ray_body_xy(0.25, 315, -0.0929, -0.0007, 0.0135)
        self.assertNotAlmostEqual(py, 0.25 * -0.70710678 - 0.0007, places=3)
        sm = SimpleNamespace(_robot_target_synced=True, robot_host="10.0.0.9", robot_port=9100, bridge_switch_entity="")
        with patch.dict(os.environ, {"NEATO_STANDBY_TCP_POLL": ""}, clear=False), patch("web.config.SUPERVISOR_TOKEN", "tok"), patch("web.config.BRIDGE_SWITCH", "switch.floor1_nav2_bridge"):
            self.assertTrue(sh._tcp_standby_enabled(sm))
        with patch.dict(os.environ, {"NEATO_STANDBY_TCP_POLL": "true"}, clear=False), patch("web.config.SUPERVISOR_TOKEN", ""):
            self.assertTrue(sh._tcp_standby_enabled(sm))
        with patch.dict(os.environ, {"NEATO_STANDBY_TCP_POLL": ""}, clear=False), patch("web.config.SUPERVISOR_TOKEN", ""), patch("web.config.BRIDGE_SWITCH", "switch.floor1_nav2_bridge"):
            self.assertFalse(sh._tcp_standby_enabled(sm))
        dmgr = SimpleNamespace(_nav_starting_cnt=0, _undock_cnt=0, calibrator=None, stack_mode="nav", nav_state="idle", docking_active=True)
        self.assertEqual(bog.reserve_dock_slot(dmgr, SimpleNamespace(_starting=False))[2]["_status"], 409)
        self.assertEqual(bog.reserve_dock_slot(SimpleNamespace(_nav_starting_cnt=0, _undock_cnt=0, calibrator=None, stack_mode="nav", nav_state="idle", docking_active=False), SimpleNamespace(_starting=True))[2]["_status"], 409)
        dmgr.docking_active = False
        self.assertTrue(bool(bog.sleep_stack_busy_msg(SimpleNamespace(_nav_starting_cnt=1, _undock_cnt=0, calibrator=None, stack_mode="nav", nav_state="idle", docking_active=False), None)))
        self.assertEqual(rch._auto_cal_job_busy_msg(SimpleNamespace(nav_state="navigating", docking_active=False, stack_mode="nav"), None).lower().count("navigation"), 1)
        self.assertEqual(rm._map_start_precheck_err(SimpleNamespace(calibrator=None, _nav_starting_cnt=0, _undock_cnt=0, nav_state="navigating", docking_active=False))["_status"], 409)
        mrun = object.__new__(mr.CleanMissionRunner)
        mrun.mgr = SimpleNamespace(_nav_starting_cnt=0, _undock_cnt=0, nav_state="navigating", docking_active=False)
        self.assertEqual(mrun._start_job_conflict_err(False)["_status"], 409)
        nav_m = SimpleNamespace(is_running=lambda: True, nav_state="idle", call_driver=lambda *_a, **_kw: {"success": False})
        self.assertFalse(nm.Nav2Manager.send_nav_goal(nav_m, 1.0, 2.0)["success"])
        self.assertEqual(nav_m.nav_state, "idle")
        self.assertIn("navigation", rf._floor_switch_busy_msg(SimpleNamespace(_nav_starting_cnt=0, _undock_cnt=0, nav_state="navigating", calibrator=None, calib_active=False, docking_active=False, stack_mode="nav"), None).lower())
        self.assertEqual(rr._robot_edit_busy_msg(SimpleNamespace(is_running=lambda: True, _nav_starting_cnt=0, _undock_cnt=0, nav_state="idle", calibrator=None, calib_active=False, docking_active=False, stack_mode="nav"), None, None), "")
        nav_ctx = {"mgr": SimpleNamespace(_nav_starting_cnt=0, _undock_cnt=0, nav_state="navigating", calibrator=None, calib_active=False, docking_active=False, stack_mode="nav"), "mission": SimpleNamespace(get_status=lambda: {"state": "idle"}), "calibrator": None}
        self.assertEqual(rch._initialpose_locked(nav_ctx, 0.0, 0.0, 0.0)["_status"], 409)
        with patch.object(rc_mod, "is_dock_job_running", return_value=True):
            self.assertTrue(rch.build_state_payload(SimpleNamespace(docking_active=False, _nav_starting_cnt=0, _undock_cnt=0, stack_mode="standby", error_state=None, last_motion_summary=None, last_preview=None, last_known_fuel_pct=90.0, last_known_ext_pwr=1, last_known_charging=0, last_known_raw_fuel_pct=90.0, standby_fuel_live=True, get_live_state=lambda force=False: {"status": {"engaged": False, "fuel_valid": False}, "scan": [], "nav_state": "standby", "keepout_sync": {"ok": True}}), SimpleNamespace(get_status=lambda: {"state": "idle"}))["docking_active"])
        st_res = rch._stop_with_failsafe(SimpleNamespace(is_running=lambda: False), MagicMock(), lambda *_a, **_kw: {"success": True}, True)
        self.assertEqual((st_res["success"], st_res["docking"]), (True, True))
        self.assertEqual(asyncio.run(rch.h_wake(SimpleNamespace(app={"_rc_ctx": nav_ctx}))).status, 409)
        self.assertEqual(bc.kin_lat_offset_m({"lds_lat_offset_m": "bad"}), 0.0135)
        self.assertEqual(bc.kin_lat_offset_m({"lds_lat_offset_m": float("nan")}), 0.0135)
        from robot_profiles import VACUUM_MODEL_PRESETS
        for mid in ("generic_round", "generic_rect", "custom"):
            self.assertEqual(VACUUM_MODEL_PRESETS[mid]["kinematics"]["lds_lat_offset_m"], 0.0)
        nm_tok = SimpleNamespace(nav_state="idle", _nav_goal_gen=0, calibrator=None, stack_mode="nav", _nav_starting_cnt=0, _undock_cnt=0, docking_active=False)
        tctx = {"mgr": nm_tok, "mission": SimpleNamespace(get_status=lambda: {"state": "idle"}), "calibrator": None}
        p1, g1, b1 = bog.try_begin_nav_goal(tctx)
        p2, g2, b2 = bog.try_begin_nav_goal(tctx)
        self.assertIsNone(b1); self.assertIsNone(b2)
        bog.revert_nav_goal_if_current(nm_tok, p1, g1)
        self.assertEqual(nm_tok.nav_state, "navigating")
        bog.revert_nav_goal_if_current(nm_tok, p2, g2)
        self.assertEqual(nm_tok.nav_state, "navigating")
        nm_tok.nav_state = "idle"
        p3, g3, b3 = bog.try_begin_nav_goal(tctx)
        self.assertIsNone(b3)
        bog.revert_nav_goal_if_current(nm_tok, p3, g3)
        self.assertEqual(nm_tok.nav_state, "idle")
        self.assertIsNone(bog.try_begin_sleep_op(nm_tok, tctx["mission"]))
        self.assertTrue(bog.sleep_is_active(nm_tok))
        bog.end_sleep_op(nm_tok)
        self.assertFalse(bog.sleep_is_active(nm_tok))
        bog.begin_dock_flag(nm_tok); bog.begin_dock_flag(nm_tok)
        bog.end_dock_flag(nm_tok)
        self.assertTrue(nm_tok.docking_active)
        bog.end_dock_flag(nm_tok)
        self.assertFalse(nm_tok.docking_active)
        self.assertTrue(sh._standby_op_busy(SimpleNamespace(_nav_starting_cnt=1), check_map_lock=False))
        fs_res = rch._stop_dock_result({"success": True, "message": "Bridge asleep", "disengaged": True}, {"success": False, "message": "cal busy"}, running=True)
        self.assertEqual((fs_res["success"], fs_res["docking"], fs_res["dock_error"]), (True, False, "cal busy"))
        wd_mgr = SimpleNamespace(last_activity_ts=0.0, nav_state="idle", _nav_starting_cnt=0, _undock_cnt=0, docking_active=False, stop_stack=MagicMock(), get_logger=lambda: MagicMock(), get_live_state=lambda force=True: {"status": {"engaged": False}, "stale": False})
        rc_mod._check_nav_idle_timeout(wd_mgr, SimpleNamespace(get_status=lambda: {"state": "paused"}))
        wd_mgr.stop_stack.assert_not_called()
        self.assertIn("setting pose", rc_mod.nav_busy_msg({"mgr": SimpleNamespace(_nav_starting_cnt=0, _undock_cnt=0, stack_mode="mapping", docking_active=False, calibrator=None), "mission": SimpleNamespace(get_status=lambda: {"state": "idle"}), "calibrator": None}, action="setting pose"))


if __name__ == "__main__":
    unittest.main()
