#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for standby health probing, docked pose snapping from error, and automatic error clearing."""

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

from diagnostics import DiagnosticsStore
from driver.dock_controller_helpers import apply_telem_power_and_drops
from web import error_auto_clear as eac
from web import routes_control as rc
from web import routes_control_helpers as rch
from web import standby_helpers as sh


def _make_mgr(td: str, code: str = "WHEEL_DROP", pose=None, ext_pwr=1, charging=1, mission_state: str = "idle"):
    diag = DiagnosticsStore(os.path.join(td, "diag"))
    rec = diag.latch_fault(code, f"fault {code}", "0.0.1-alpha.334", {"state": mission_state}, {"status": {"amcl": list(pose or [0.84, 5.16, -1.62])}})
    mgr = SimpleNamespace(
        meta={"has_real_map": True, "resolution": 0.05, "origin": [-5.0, -5.0, 0.0], "width": 200, "height": 200},
        diag=diag,
        error_state=diag.compact_error_summary(rec),
        stack_mode="error",
        nav_state="error",
        latest_status={"engaged": False, "fuel_valid": False, "amcl": list(pose or [0.84, 5.16, -1.62]), "wheel_drops": code == "WHEEL_DROP", "cliff_active": code == "CLIFF", "last_error": "err"},
        last_amcl=list(pose or [0.84, 5.16, -1.62]),
        has_known_pose=True,
        last_known_ext_pwr=ext_pwr,
        last_known_charging=charging,
        last_known_fuel_pct=92.0,
        last_known_raw_fuel_pct=94.0,
        standby_fuel_live=True,
        _ha_standby_ts=1e9,
        _tcp_standby_ts=1e9,
        _dock_snap_ext_pwr=None,
        _state_lock=threading.RLock(),
        sync_lock=threading.Lock(),
        _state_cache_val={"stale": True},
        _state_cache_ts=10.0,
        docking_active=False,
        calib_active=False,
        calibrator=None,
        _engage_handshake_active=False,
        is_running=lambda: False,
        mqtt_bridge=MagicMock(),
        get_logger=lambda: MagicMock(),
        last_standby_health=None,
    )
    return mgr


class ErrorAutoClearTests(unittest.TestCase):
    def test_parsers_handle_analog_digital_and_missing_values(self):
        analog_txt = (
            "GetAnalogSensors\nSensorName,Unit,Value\n"
            "DropSensorLeft,mm,12,\nDropSensorRight,mm,45,\n"
            "BadRow,mm,not_a_num,\nNanRow,mm,nan,\nShortRow,mm\n"
        )
        parsed = eac.parse_analog_sensor_values(analog_txt)
        self.assertEqual(parsed, {"DropSensorLeft": 12.0, "DropSensorRight": 45.0})
        self.assertFalse(eac.parse_cliff_from_analog(parsed, 80.0))
        self.assertTrue(eac.parse_cliff_from_analog({"DropSensorLeft": 85.0, "DropSensorRight": 10.0}, 80.0))
        self.assertIsNone(eac.parse_cliff_from_analog({"DropSensorLeft": 10.0}, 80.0))
        self.assertIsNone(eac.parse_cliff_from_analog({"DropSensorLeft": float("nan"), "DropSensorRight": 10.0}, 80.0))

        self.assertIsNone(eac.parse_wheel_drops_from_digital({}))
        self.assertFalse(eac.parse_wheel_drops_from_digital({"SNSR_LEFT_WHEEL_EXTENDED": "0", "SNSR_RIGHT_WHEEL_EXTENDED": "0"}))
        self.assertTrue(eac.parse_wheel_drops_from_digital({"SNSR_LEFT_WHEEL_EXTENDED": "0", "SNSR_RIGHT_WHEEL_EXTENDED": "1"}))

    def test_build_standby_health_and_vext_fallbacks(self):
        h_tcp = eac.build_tcp_standby_health({"VExtV": "18.5", "ChargingActive": "1", "BatteryOverTemp": "0", "BatteryFailure": "0"}, {"SNSR_LEFT_WHEEL_EXTENDED": "0", "SNSR_RIGHT_WHEEL_EXTENDED": "0"}, {}, 10.0)
        self.assertEqual((h_tcp["ext_pwr"], h_tcp["charging"], h_tcp["wheel_drops"], h_tcp["sensors_ok"]), (1, 1, False, True))
        h_low = eac.build_tcp_standby_health({"VExtV": "1.2"}, {}, {}, 10.0)
        self.assertEqual((h_low["ext_pwr"], h_low["sensors_ok"]), (0, False))
        h_mid = eac.build_tcp_standby_health({"VExtV": "7.5"}, {}, {}, 10.0)
        self.assertIsNone(h_mid["ext_pwr"])
        h_ha = eac.build_ha_standby_health(95.0, True, 1, True, 1, 12.0)
        self.assertEqual((h_ha["source"], h_ha["ok"], h_ha["ext_pwr"], h_ha["charging"]), ("ha", True, 1, 1))
        self.assertFalse(eac.build_ha_standby_health(None, False, None, False, None, 12.0)["ok"])

    def test_poll_standby_health_via_tcp_reads_charger_digital_and_analog(self):
        replies = [
            b"ExtPwrPresent,1\nChargingActive,1\x1a",
            b"SNSR_LEFT_WHEEL_EXTENDED,0\nSNSR_RIGHT_WHEEL_EXTENDED,0\x1a",
            b"DropSensorLeft,mm,10,\nDropSensorRight,mm,15,\x1a",
        ]
        sent = []

        class _FakeSock:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def settimeout(self, _t): pass
            def sendall(self, data): sent.append(data)
            def recv(self, _n): return replies.pop(0) if replies else b""

        self.assertEqual(eac.poll_standby_health_via_tcp("", 9100), ({}, {}, {}))
        with patch.object(eac.socket, "create_connection", return_value=_FakeSock()):
            chg, dig, ana = eac.poll_standby_health_via_tcp("10.0.0.2", 9100, need_analog=True)
        self.assertEqual(sent, [b"GetCharger\n", b"GetDigitalSensors\n", b"GetAnalogSensors\n"])
        self.assertEqual(chg["ExtPwrPresent"], "1")
        self.assertEqual(dig["SNSR_LEFT_WHEEL_EXTENDED"], "0")
        self.assertEqual(ana["DropSensorRight"], 15.0)

    def test_poll_standby_health_via_tcp_switch_fallback(self):
        sw_calls = []
        with patch.object(eac.socket, "create_connection", side_effect=OSError("closed")), \
             patch("kinematics_calibrator_helpers.esphome_http_switch_enabled", return_value=True), \
             patch("kinematics_calibrator_helpers.esphome_http_switch", side_effect=lambda _h, act: (sw_calls.append(act), True)[1]), \
             patch.object(eac, "_tcp_health_with_retry", return_value=({"ExtPwrPresent": "1"}, {}, {})):
            chg, _, _ = eac.poll_standby_health_via_tcp("10.0.0.2", 9100, should_turn_off_fn=lambda: True)
        self.assertEqual(chg["ExtPwrPresent"], "1")
        self.assertEqual(sw_calls, ["turn_on", "turn_off"])

    def test_dock_return_from_error_snaps_pose_and_auto_clears_preserving_fault_record(self):
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {"NEATO_DATA_DIR": td}):
            for code in ("WHEEL_DROP", "CLIFF", "E_STUCK", "DOCK_FAILED", "ROBOT_OFFLINE"):
                mgr = _make_mgr(td, code=code, ext_pwr=1, charging=1)
                mission = SimpleNamespace(state="fault", message="stopped", clear_error=MagicMock())
                st = dict(mgr.latest_status)
                with patch("map_polish.compute_dock_meta", return_value={"x": 0.0, "y": 0.0, "yaw": 0.0}):
                    rch.resolve_standby_telemetry(mgr, st, mission=mission, publish_mqtt=True)
                self.assertEqual(mgr.last_amcl, [0.0, 0.0, 0.0])
                self.assertIsNone(mgr.error_state)
                self.assertEqual((mgr.stack_mode, mgr.nav_state), ("standby", "standby"))
                self.assertEqual((st["last_error"], st["wheel_drops"], st["cliff_active"]), ("", False, False))
                mission.clear_error.assert_called_once()
                mgr.mqtt_bridge.publish_state.assert_called_once()
                full = mgr.diag.load_last_fault_full()
                self.assertTrue(full["acknowledged"])
                self.assertEqual(full["auto_cleared_reason"], "robot returned to dock")

    def test_charging_without_ext_pwr_zero_snaps_pose_and_manual_set_pose_preserved(self):
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {"NEATO_DATA_DIR": td}):
            mgr = _make_mgr(td, code="WHEEL_DROP", ext_pwr=None, charging=1)
            st = dict(mgr.latest_status)
            with patch("map_polish.compute_dock_meta", return_value={"x": 0.1, "y": -0.2, "yaw": 0.3}):
                rch.resolve_standby_telemetry(mgr, st)
                self.assertEqual(mgr.last_amcl, [0.1, -0.2, 0.3])
                self.assertIsNone(mgr.error_state)
                mgr.last_amcl = [2.2, 1.1, 0.4]
                rch.resolve_standby_telemetry(mgr, st)
                self.assertEqual(mgr.last_amcl, [2.2, 1.1, 0.4])

    def test_off_dock_resolution_rules_and_active_hardware_blockers(self):
        # Active hardware blockers never auto-clear even when on dock power.
        for blocker in ({"wheel_drops": True}, {"cliff_active": True}, {"battery_overtemp": True}, {"battery_failure": True}):
            self.assertEqual(eac.auto_clear_reason_for_fault("WHEEL_DROP", {"ext_pwr": 1, "charging": 1, **blocker}), "")
        # Off-dock WHEEL_DROP requires wheel_drops explicitly False.
        self.assertEqual(eac.auto_clear_reason_for_fault("WHEEL_DROP", {"ext_pwr": 0, "wheel_drops": False}), "wheel drop sensor cleared")
        self.assertEqual(eac.auto_clear_reason_for_fault("WHEEL_DROP", {"ext_pwr": 0, "wheel_drops": None}), "")
        # Off-dock CLIFF requires cliff_active explicitly False.
        self.assertEqual(eac.auto_clear_reason_for_fault("CLIFF", {"ext_pwr": 0, "cliff_active": False}), "cliff sensors clear")
        self.assertEqual(eac.auto_clear_reason_for_fault("CLIFF", {"ext_pwr": 0, "cliff_active": None}), "")
        # Off-dock ROBOT_OFFLINE/UART_OFFLINE clear once telemetry or health succeeds.
        self.assertEqual(eac.auto_clear_reason_for_fault("ROBOT_OFFLINE", {"source": "tcp", "sensors_ok": True}), "robot telemetry restored")
        self.assertEqual(eac.auto_clear_reason_for_fault("UART_OFFLINE", {"source": "ha", "ok": True}), "robot telemetry restored")
        self.assertEqual(eac.auto_clear_reason_for_fault("UART_OFFLINE", {}, live_engaged=True, uart_fault=False), "robot telemetry restored")
        self.assertEqual(eac.auto_clear_reason_for_fault("UART_OFFLINE", {}, live_engaged=True, uart_fault=True), "")
        # Generic faults remain latched while off-dock.
        self.assertEqual(eac.auto_clear_reason_for_fault("E_STUCK", {"ext_pwr": 0, "wheel_drops": False, "cliff_active": False}), "")

    def test_reconcile_skips_when_mission_active_or_diag_clear_has_no_reason_param(self):
        with tempfile.TemporaryDirectory() as td:
            mgr = _make_mgr(td, code="WHEEL_DROP", ext_pwr=1, charging=1)
            active_m = SimpleNamespace(state="running", clear_error=MagicMock())
            self.assertFalse(eac.reconcile_resolved_error(mgr, dict(mgr.latest_status), ext_pwr=1, charging=1, mission=active_m))
            self.assertIsNotNone(mgr.error_state)
            active_m.clear_error.assert_not_called()

            # Legacy 0-arg diag.clear_error stub still works cleanly.
            called = []
            mgr.diag = SimpleNamespace(clear_error=lambda: called.append(True))
            self.assertTrue(eac.reconcile_resolved_error(mgr, dict(mgr.latest_status), ext_pwr=1, charging=1))
            self.assertEqual(called, [True])

    def test_reconcile_live_driver_clears_resolved_error_and_respects_active_hazard(self):
        with tempfile.TemporaryDirectory() as td:
            mgr = _make_mgr(td, code="WHEEL_DROP", ext_pwr=0, charging=0)
            st_bad = {"engaged": True, "ext_pwr": 0, "charging_active": False, "wheel_drops": True, "cliff_active": False}
            self.assertFalse(eac.reconcile_resolved_error(mgr, st_bad, ext_pwr=0, charging=0))
            self.assertIsNotNone(mgr.error_state)
            st_ok = {"engaged": True, "ext_pwr": 0, "charging_active": False, "wheel_drops": False, "cliff_active": False}
            self.assertTrue(eac.reconcile_resolved_error(mgr, st_ok, ext_pwr=0, charging=0))
            self.assertIsNone(mgr.error_state)

    def test_standby_poll_cadence_speeds_up_during_error_and_watchdog_ticks(self):
        mgr = SimpleNamespace(error_state={"code": "CLIFF"}, stack_mode="error", _ha_standby_ts=100.0, _tcp_standby_ts=100.0)
        self.assertEqual(eac.standby_poll_interval_s(mgr, 60.0), 15.0)
        self.assertEqual(eac.standby_poll_interval_s(mgr, 120.0), 15.0)
        mgr.error_state, mgr.stack_mode = None, "standby"
        self.assertEqual(eac.standby_poll_interval_s(mgr, 60.0), 60.0)
        self.assertEqual(eac.standby_poll_interval_s(mgr, 120.0), 120.0)

        with patch.object(eac, "tick_standby_watchdog") as tick_spy:
            rc._idle_watchdog_tick(SimpleNamespace(is_running=lambda: False), SimpleNamespace(state="fault"))
        tick_spy.assert_called_once()
        with tempfile.TemporaryDirectory() as td:
            wmgr = _make_mgr(td, code="WHEEL_DROP", ext_pwr=1, charging=1)
            with patch("map_polish.compute_dock_meta", return_value={"x": 0.0, "y": 0.0, "yaw": 0.0}):
                eac.tick_standby_watchdog(wmgr, SimpleNamespace(state="fault", clear_error=MagicMock()))
            self.assertIsNone(wmgr.error_state)
            self.assertEqual(wmgr.last_amcl, [0.0, 0.0, 0.0])

    def test_refresh_tcp_standby_uses_health_probe_when_error_active(self):
        with tempfile.TemporaryDirectory() as td:
            mgr = _make_mgr(td, code="CLIFF", ext_pwr=0, charging=0)
            mgr._standby_gen = 0
            mgr._robot_target_synced = True
            mgr.robot_host, mgr.robot_port, mgr.bridge_switch_entity = "10.0.0.2", 9100, ""
            with patch.object(eac, "poll_standby_health_via_tcp", return_value=({"ExtPwrPresent": "0"}, {"SNSR_LEFT_WHEEL_EXTENDED": "0", "SNSR_RIGHT_WHEEL_EXTENDED": "0"}, {"DropSensorLeft": 12.0, "DropSensorRight": 20.0})) as probe_spy:
                sh._refresh_tcp_standby(mgr, 200.0)
            probe_spy.assert_called_once()
            self.assertTrue(probe_spy.call_args.kwargs["need_analog"])
            self.assertFalse(mgr.last_standby_health["cliff_active"])
            self.assertTrue(eac.reconcile_resolved_error(mgr, dict(mgr.latest_status), ext_pwr=0, charging=0))
            self.assertIsNone(mgr.error_state)

    def test_cliff_thresh_mm_from_env_and_driver_ext_pwr_auto_clear(self):
        with patch.dict(os.environ, {"NEATO_CLIFF_SENSOR_MM": "95"}):
            self.assertEqual(eac.cliff_thresh_mm_from_env(), 95.0)
        with patch.dict(os.environ, {"NEATO_CLIFF_SENSOR_MM": "bad"}):
            self.assertEqual(eac.cliff_thresh_mm_from_env(), 80.0)

        snaps = []
        node = SimpleNamespace(
            engaged=True, mode="auto", parallel_slam=False, busy_maneuver=None,
            wheel_drops=False, cliff_active=True, last_error="Wheel extended (pickup/drop)",
            _engage_handshake_active=False, _goal_thread_alive=lambda: False,
            _set_docked_seed_pose=lambda: snaps.append(1),
        )
        apply_telem_power_and_drops(node, False, 0, 0, 0.0)
        self.assertEqual(node.last_error, "")
        node.last_error = "Cliff hazard"
        apply_telem_power_and_drops(node, False, 1, 0, 0.0)
        apply_telem_power_and_drops(node, False, 1, 0, 0.0)
        self.assertFalse(node.cliff_active)
        self.assertEqual(node.last_error, "")
        self.assertEqual(snaps, [1])

        # Active wheel drop still blocks dock snap and cliff clear.
        node.cliff_active = True
        apply_telem_power_and_drops(node, True, 1, 0, 0.0)
        apply_telem_power_and_drops(node, True, 1, 0, 0.0)
        self.assertTrue(node.cliff_active)
        self.assertEqual(snaps, [1])

    def test_standby_tcp_active_wheel_drop_blocks_auto_clear_on_dock(self):
        with tempfile.TemporaryDirectory() as td:
            mgr = _make_mgr(td, code="WHEEL_DROP", ext_pwr=1, charging=1)
            mgr.last_standby_health = eac.build_tcp_standby_health(
                {"ExtPwrPresent": "1", "ChargingActive": "1"},
                {"SNSR_LEFT_WHEEL_EXTENDED": "1", "SNSR_RIGHT_WHEEL_EXTENDED": "0"},
                {}, 10.0,
            )
            self.assertFalse(eac.reconcile_resolved_error(mgr, dict(mgr.latest_status), ext_pwr=1, charging=1))
            self.assertIsNotNone(mgr.error_state)


if __name__ == "__main__":
    unittest.main()
