# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Regression tests for bridge concurrency guards, HTTP switch opt-in, and chassis portability."""

import os
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ros_stubs import install_ros_stubs

install_ros_stubs()

import robot_profiles_helpers as rph
from driver import bumper_context as bc
from driver.esp_transport import EspTransportMixin
from kinematics_calibrator import KinematicsCalibrator
from web import bridge_op_guards as bog
from web import config as wcfg
from web import nav2_manager as nm
from web import routes_control as rc
from web import routes_control_helpers as rch
from web import standby_helpers as sh


class BridgeGuardsAndPortabilityTests(unittest.TestCase):
    def test_http_switch_opt_in_gating_and_return_value(self):
        tx = object.__new__(EspTransportMixin)
        tx.bridge_switch_entity, tx.sup_token, tx._esphome_http_switch = "switch.bot_nav2_bridge", "", MagicMock()
        with patch.dict(os.environ, {"NEATO_ESPHOME_HTTP_SWITCH": ""}, clear=False):
            tx.ha_switch(True)
            tx._esphome_http_switch.assert_not_called()
            cal = KinematicsCalibrator("10.0.0.9", 9100, "", "")
            with patch("kinematics_calibrator.esphome_http_switch") as mock_cal:
                cal._ha_switch("turn_on")
                mock_cal.assert_not_called()
            with patch.object(wcfg, "SUPERVISOR_TOKEN", ""), patch.object(wcfg, "BRIDGE_SWITCH", "switch.bot_nav2_bridge"), patch("kinematics_calibrator_helpers.esphome_http_switch") as mock_off:
                self.assertTrue(wcfg._turn_bridge_switch_off(MagicMock()))
                mock_off.assert_not_called()
        with patch.dict(os.environ, {"NEATO_ESPHOME_HTTP_SWITCH": "1"}, clear=False), patch.object(wcfg, "SUPERVISOR_TOKEN", "tok"), patch.object(wcfg, "BRIDGE_SWITCH", ""), patch("kinematics_calibrator_helpers.esphome_http_switch", return_value=False) as mock_off:
            self.assertFalse(wcfg._turn_bridge_switch_off(MagicMock()))
            mock_off.assert_called_once()

    def test_standby_nav_disengage_stop_and_pose_commit_guards(self):
        idle_ms = SimpleNamespace(get_status=lambda: {"state": "idle"})
        sb_nav = SimpleNamespace(is_running=lambda: False, nav_state="standby", _nav_goal_gen=0, calibrator=None, stack_mode="standby", _nav_starting_cnt=0, _undock_cnt=0, docking_active=False)
        self.assertEqual(bog.try_begin_nav_goal({"mgr": sb_nav, "mission": idle_ms, "calibrator": None}), (None, -1, None))
        self.assertEqual(sb_nav.nav_state, "standby")
        self.assertEqual(rch._nav_goal_locked({"mgr": sb_nav, "mission": idle_ms, "calibrator": None}, 1.0, 2.0, 0.0, False)["message"], "Connect bridge first")
        nav_stop_m = SimpleNamespace(is_running=lambda: False, nav_state="navigating", _nav_goal_gen=1, call_driver=MagicMock())
        self.assertFalse(nm.Nav2Manager.send_nav_goal(nav_stop_m, 1.0, 2.0, _nav_token=("standby", 1))["success"])
        self.assertEqual(nav_stop_m.nav_state, "standby")
        dis_mgr = SimpleNamespace(nav_state="idle", stack_mode="nav", _nav_starting_cnt=0, _undock_cnt=0, docking_active=True, calibrator=None, disengage=MagicMock())
        self.assertEqual(bog.disengage_stack(dis_mgr, idle_ms)["_status"], 409)
        dis_mgr.disengage.assert_not_called()
        self.assertFalse(bog.disengage_result(False)["success"])
        self.assertFalse(bog.stop_disengage_result({"success": False, "bridge_switch_off_ok": False})["success"])
        self.assertFalse(bog.estop_result({"success": False, "bridge_switch_off_ok": False})["success"])
        self.assertEqual(rch._stop_with_failsafe(SimpleNamespace(is_running=lambda: False), MagicMock(), MagicMock(), False)["message"], "Already stopped (standby)")
        dock_spy = MagicMock()
        fail_stop_mgr = SimpleNamespace(is_running=lambda: True, call_driver=lambda *_a, **_kw: {"success": False}, disengage=lambda: {"success": True, "bridge_switch_off_ok": True})
        fail_stop_res = rch._stop_with_failsafe(fail_stop_mgr, MagicMock(), dock_spy, True)
        self.assertTrue(fail_stop_res["disengaged"])
        dock_spy.assert_not_called()
        ip_commits = []
        ip_mgr = SimpleNamespace(is_running=lambda: True, call_driver=lambda *_a, **_kw: {"success": False, "message": "rejected"}, _apply_initial_pose_sync=lambda *a: ip_commits.append(a))
        self.assertFalse(nm.Nav2Manager.publish_initial_pose(ip_mgr, 1.0, 2.0, 0.3)["success"])
        self.assertEqual(ip_commits, [])

    def test_blocking_dock_joins_existing_and_cancel_stops_standby_wait(self):
        gate = threading.Event()
        holder = []
        def _worker():
            gate.wait(2.0)
            holder.append({"success": True, "message": "existing done"})
        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        with rc._DOCK_LOCK:
            prev_st = list(rc._DOCK_STATE)
            rc._DOCK_STATE[:] = [t, holder, threading.Event(), prev_st[3], False, False]
        try:
            mgr = SimpleNamespace(_nav_starting_cnt=0, _undock_cnt=0, docking_active=True, calibrator=None, stack_mode="nav", nav_state="idle", _dock_cnt=0, is_running=lambda: True)
            mission = SimpleNamespace(_starting=False, cancel=MagicMock(), get_status=lambda: {"state": "idle"})
            stop_driver = MagicMock(return_value={"success": True, "message": "stopped"})
            self.assertTrue(rch._stop_with_failsafe(mgr, mission, MagicMock(), True)["docking"])
            stop_driver.assert_not_called()
            with rc._DOCK_LOCK:
                cancel_ev = threading.Event()
                cancel_ev.set()
                rc._DOCK_STATE[:] = [t, holder, cancel_ev, prev_st[3], False, False]
            self.assertEqual(bog.reserve_dock_slot(mgr, mission)[2]["_status"], 409)
            canc_res = bog.stop_with_failsafe_core(mgr, mission, lambda *_a, **_kw: {"success": False, "message": "Previous dock is cancelling; retry in a moment"}, True, stop_driver)
            self.assertFalse(canc_res["docking"])
            mission.cancel.assert_called_once()
            stop_driver.assert_called_once_with(mgr)
            with rc._DOCK_LOCK:
                rc._DOCK_STATE[:] = [t, holder, threading.Event(), prev_st[3], False, False]
            timer = threading.Timer(0.05, gate.set)
            timer.start()
            res = rc._start_dock_job(mgr, mission, "test", blocking=True)
            timer.join()
            self.assertEqual(res["message"], "existing done")
        finally:
            gate.set()
            t.join(timeout=2.0)
            with rc._DOCK_LOCK:
                rc._DOCK_STATE[:] = prev_st
        # Pending reservation blocks duplicate stop-dock and returns idempotent in-progress
        mgr_pend = SimpleNamespace(_nav_starting_cnt=0, _undock_cnt=0, docking_active=False, _dock_cnt=0, calibrator=None, stack_mode="nav", nav_state="idle", is_running=lambda: True)
        with rc._DOCK_LOCK:
            saved_pend = list(rc._DOCK_STATE)
            rc._DOCK_STATE[:] = [None, None, None, saved_pend[3], True, False]
        try:
            self.assertEqual(bog.reserve_dock_slot(mgr_pend, SimpleNamespace(_starting=False))[:2], (False, "pending"))
            self.assertTrue(bog._active_dock_stop_result()["docking"])
            sd_res = rc._start_dock_job(mgr_pend, SimpleNamespace(_starting=False), "test", blocking=False)
            self.assertEqual((sd_res["success"], sd_res["docking"], sd_res["message"]), (True, True, "Dock already in progress"))
        finally:
            with rc._DOCK_LOCK:
                rc._DOCK_STATE[:] = saved_pend
        # Reservation-to-spawn cancel generation aborts thread spawn cleanly and releases _dock_cnt
        mgr_gen = SimpleNamespace(_nav_starting_cnt=0, _undock_cnt=0, docking_active=False, _dock_cnt=0, calibrator=None, stack_mode="nav", nav_state="idle")
        with rc._DOCK_LOCK:
            gen_before = rc._DOCK_STATE[3]
        def _cancel_during_mission():
            rc.cancel_dock_job()
        miss_gen = SimpleNamespace(_starting=False, cancel=_cancel_during_mission, get_status=lambda: {"state": "idle"})
        res_cancel = rc._start_dock_job(mgr_gen, miss_gen, "test", blocking=False)
        self.assertEqual((res_cancel["success"], res_cancel["docking"], mgr_gen._dock_cnt), (False, False, 0))
        self.assertGreater(rc.current_dock_cancel_gen(), gen_before)
        ev = threading.Event()
        ev.set()
        t0 = time.monotonic()
        rc._wait_idle_for_stop_dock(SimpleNamespace(), SimpleNamespace(thread=None), timeout_s=5.0, cancel_ev=ev)
        self.assertLess(time.monotonic() - t0, 1.0)
        self.assertEqual(rc._exec_dock_core(SimpleNamespace(), SimpleNamespace(thread=None), "api", cancel_ev=ev)["message"], "Dock cancelled")

    def test_shape_lat_offset_env_defaults_transitions_and_vext_parsing(self):
        self.assertEqual(bc.kin_lat_offset_m({"chassis_shape": "round"}), 0.0)
        self.assertEqual(bc.kin_lat_offset_m({"chassis_shape": "rect"}), 0.0)
        out = {"chassis_shape": "round", "lds_lat_offset_m": 0.0135, "blind_sectors_deg": [[248, 258]], "laser_x_offset": -0.09, "laser_y_offset": -0.01}
        with patch.dict(os.environ, {"NEATO_CHASSIS_SHAPE": "round"}, clear=False):
            rph.apply_env_shape_sensor_defaults(out)
        self.assertEqual((out["lds_lat_offset_m"], out["blind_sectors_deg"], out["laser_x_offset"]), (0.0, [], 0.0))
        raw_d = {"chassis_shape": "d_shape"}
        d_out = {"chassis_shape": "d_shape", "blind_sectors_deg": []}
        rph.sync_unset_shape_lat_offset(d_out, raw_d)
        self.assertEqual((d_out["lds_lat_offset_m"], d_out["blind_sectors_deg"]), (0.0135, [[248, 258], [294, 302]]))
        rd_out = {"chassis_shape": "round", "d_half_w": 0.19, "chassis_radius_m": 0.175}
        rph.prepare_kin_shape_transition(rd_out, "round", {"d_half_w": 0.19})
        self.assertEqual(rd_out["chassis_radius_m"], 0.19)
        self.assertTrue(rph._multi_robot_non_default({"active_robot": "upstairs", "robots": [{"id": "upstairs"}]}))
        import battery_cal as bc_mod
        from driver.driver_services import DriverServicesMixin
        self.assertIsNone(bc_mod.parse_vext_volts("nan"))
        self.assertIsNone(bc_mod.parse_vext_volts("-1.0"))
        self.assertIsNone(bc_mod.parse_vext_volts(True))
        self.assertEqual(bc_mod.parse_ext_pwr_flag("1.0"), 1)
        self.assertIsNone(bc_mod.parse_ext_pwr_flag("bad"))
        drv = SimpleNamespace(vext_v=18.5, ext_pwr=1, charging_active=True, _record_raw_fuel=MagicMock())
        drv._ext_pwr_from_vext = lambda v, kv: DriverServicesMixin._ext_pwr_from_vext(drv, v, kv)
        drv._apply_power_kv = lambda kv: DriverServicesMixin._apply_power_kv(drv, kv)
        drv._apply_charging_kv = lambda kv: DriverServicesMixin._apply_charging_kv(drv, kv)
        DriverServicesMixin._apply_charger_kv(drv, {"FuelPercent": "bad", "ExtPwrPresent": "0", "ChargingActive": "true"})
        self.assertEqual((drv.ext_pwr, drv.vext_v, drv.charging_active), (0, 0.0, False))
        dm = SimpleNamespace(last_known_ext_pwr=1, last_known_charging=1)
        sh._apply_tcp_flag(dm, {"ExtPwrPresent": "N/A"}, "ExtPwrPresent", "last_known_ext_pwr")
        self.assertEqual(dm.last_known_ext_pwr, 1)
        sh._apply_tcp_flag(dm, {"ExtPwrPresent": "1.0"}, "ExtPwrPresent", "last_known_ext_pwr")
        self.assertEqual(dm.last_known_ext_pwr, 1)
        from kinematics_calibrator_helpers import sync_derived_turret_dims
        r_trans = {"chassis_shape": "round", "d_half_w": 0.19, "chassis_radius_m": 0.168}
        sync_derived_turret_dims(r_trans, {"chassis_shape": "round", "d_half_w": 0.19})
        self.assertEqual(r_trans["chassis_radius_m"], 0.19)
        typo_out = {"chassis_shape": "d_shape", "blind_sectors_deg": []}
        rph.sync_unset_shape_lat_offset(typo_out, {"chassis_shape": "roumd"})
        self.assertEqual(typo_out["blind_sectors_deg"], [])
        none_tr = {"chassis_shape": "round", "corner_r": 0.17, "lds_lat_offset_m": 0.0135, "blind_sectors_deg": [[248, 258]]}
        rph.prepare_kin_shape_transition(none_tr, "d_shape", {"chassis_shape": "round", "blind_sectors_deg": None})
        self.assertEqual((none_tr["lds_lat_offset_m"], none_tr["blind_sectors_deg"]), (0.0, []))
        tr_out = {"chassis_shape": "round", "corner_r": 0.17, "lds_lat_offset_m": 0.0135, "blind_sectors_deg": [[248, 258]]}
        rph.prepare_kin_shape_transition(tr_out, "d_shape", {"chassis_shape": "round"})
        self.assertEqual((tr_out["lds_lat_offset_m"], tr_out["blind_sectors_deg"]), (0.0, []))
        tr_back = {"chassis_shape": "d_shape", "corner_r": 0.17, "lds_lat_offset_m": 0.0, "blind_sectors_deg": []}
        rph.prepare_kin_shape_transition(tr_back, "round", {"chassis_shape": "d_shape"})
        self.assertEqual((tr_back["lds_lat_offset_m"], tr_back["blind_sectors_deg"]), (0.0135, [[248, 258], [294, 302]]))
        self.assertAlmostEqual(sh._parse_raw_vext("4.97"), 4.97, places=4)
        self.assertIsNone(sh._parse_raw_vext("bad"))
        self.assertIsNone(sh._parse_raw_vext("-1.0"))

    def test_charger_validity_and_kin_override_sanitization(self):
        import battery_cal as bc_mod
        from kinematics_calibrator import _normalize_kinematics
        from robot_profiles import normalize_kin_updates
        self.assertFalse(bc_mod.has_valid_power_kv(None))
        self.assertFalse(bc_mod.has_valid_power_kv({"ExtPwrPresent": "bad", "VExtV": "-5"}))
        self.assertTrue(bc_mod.has_valid_power_kv({"ExtPwrPresent": "1"}))
        self.assertTrue(bc_mod.has_valid_power_kv({"VExtV": "18.2"}))
        self.assertFalse(bc_mod.has_valid_charger_kv({"FuelPercent": "150"}))
        self.assertTrue(bc_mod.has_valid_charger_kv({"FuelPercent": "82.5"}))
        self.assertFalse(bc_mod.has_valid_charger_kv("not-a-dict"))
        dm = SimpleNamespace(last_known_ext_pwr=None, last_known_charging=1)
        sh._clear_charging_if_unpowered(dm, {"ChargingActive": "0"})
        self.assertEqual(dm.last_known_charging, 1)
        norm = _normalize_kinematics({"chassis_shape": "bogus", "d_half_w": "bad", "chassis_radius_m": "bad"})
        self.assertEqual(norm["chassis_shape"], "d_shape")
        self.assertAlmostEqual(norm["d_half_w"], 0.168, places=3)
        upd = normalize_kin_updates({"chassis_shape": "round", "chassis_radius_m": 0.18, "d_half_w": 0.18, "d_front_x": 0.18, "d_rear_r": 0.18, "corner_r": 0.18, "lds_lat_offset_m": 0.0, "blind_sectors_deg": []}, {"d_half_w": "bad", "lds_lat_offset_m": "bad", "blind_sectors_deg": "bad"})
        self.assertEqual((upd["chassis_radius_m"], upd["lds_lat_offset_m"], upd["blind_sectors_deg"]), (0.18, 0.0, []))
        fw_p = os.path.join(os.path.dirname(__file__), "..", "..", "firmware", "esp32_bridge", "parts")
        with open(os.path.join(fw_p, "20_uart_and_sensors.h"), encoding="utf-8") as f:
            fw20 = f.read()
        self.assertIn("num[0] == '0' && (num[1] == 'x' || num[1] == 'X')", fw20)
        self.assertIn("chassis_is_round ? (eff_hw - 0.005f) : (eff_hw - 0.022f)", fw20)
        self.assertIn("chassis_eff_front_x() + 0.25f", fw20)
        with open(os.path.join(fw_p, "30_path_and_clearance.h"), encoding="utf-8") as f:
            self.assertIn("chassis_eff_half_w() + fmaxf(0.0f, half_w - d_half_w)", f.read())
        with open(os.path.join(fw_p, "35_motion_control.h"), encoding="utf-8") as f:
            self.assertIn("chassis_eff_half_w() + 0.072f", f.read())
        self.assertIn("strtof(p, &end)", fw20)
        self.assertIn("strtol(p, &end, 10)", fw20)
        self.assertIn("(*num >= '0' && *num <= '9') || *num == '.'", fw20)
        # cancel_dock_job clears pending reservation and returns True so stop(dock=true) halts
        from driver.driver_services import DriverServicesMixin
        from driver.esp_transport import EspTransportMixin
        from kinematics_calibrator import _apply_norm_field
        with rc._DOCK_LOCK:
            saved_c = list(rc._DOCK_STATE)
            rc._DOCK_STATE[:] = [None, None, None, saved_c[3], True, False]
        try:
            self.assertTrue(rc.cancel_dock_job())
            self.assertFalse(rc.dock_reservation_pending())
            self.assertTrue(rc.dock_pending_cancelling())
            self.assertIsNone(bog._active_dock_stop_result())
            mgr_c = SimpleNamespace(_nav_starting_cnt=0, _undock_cnt=0, docking_active=True, _dock_cnt=1, calibrator=None, stack_mode="nav", nav_state="idle", is_running=lambda: True)
            self.assertIn("cancelling", bog._dock_slot_taken_outcome(mgr_c)[2]["message"].lower())
            miss_c, stop_drv = SimpleNamespace(_starting=False, cancel=MagicMock()), MagicMock(return_value={"success": True, "message": "stopped"})
            res_c = bog.stop_with_failsafe_core(mgr_c, miss_c, lambda *_a, **_kw: {"success": False, "message": "busy"}, True, stop_drv)
            miss_c.cancel.assert_called_once()
            stop_drv.assert_called_once_with(mgr_c)
            self.assertFalse(res_c["docking"])
            self.assertEqual(rc._acquire_dock_thread(mgr_c, miss_c, "test", expected_gen=saved_c[3]), (None, None, False))
            self.assertTrue(rc.dock_pending_cancelling())
            bog.end_dock_flag(mgr_c)
            self.assertFalse(rc.dock_pending_cancelling())
            self.assertFalse(mgr_c.docking_active)
        finally:
            with rc._DOCK_LOCK:
                rc._DOCK_STATE[:] = saved_c
        # _verify_tier2_charger retries past FuelPercent-only frame until power telemetry arrives
        seq = iter([{"FuelPercent": "80"}, {"ExtPwrPresent": "1", "VExtV": "18.2"}])
        t2 = SimpleNamespace(_parse_kv=lambda r: r, _handshake_cmd=lambda *_a, **_kw: next(seq), _apply_charger_kv=MagicMock())
        t2._try_read_charger_once = lambda require_power=False: DriverServicesMixin._try_read_charger_once(t2, require_power=require_power)
        t2._read_charger_kv = lambda require_power=False: DriverServicesMixin._read_charger_kv(t2, require_power=require_power)
        with patch("time.sleep"):
            self.assertTrue(EspTransportMixin._verify_tier2_charger(t2))
        # _apply_norm_field skips non-list and malformed/mixed blind_sectors_deg preserving env round [] default
        k_out = {"blind_sectors_deg": []}
        for bad_val in ("bad", ["bad"], [[]], [[248, "bad"]], [[248, 258], [294, "oops"]]):
            self.assertFalse(rph.is_valid_kin_update_val("blind_sectors_deg", bad_val, [[248, 258], [294, 302]]))
            _apply_norm_field(k_out, {"blind_sectors_deg": bad_val}, "blind_sectors_deg", [[248, 258], [294, 302]])
        self.assertEqual(k_out["blind_sectors_deg"], [])
        # Shape transition & unset sync reset malformed/missing blind_sectors_deg to shape defaults
        tr_bad = {"chassis_shape": "round", "corner_r": 0.17, "lds_lat_offset_m": 0.0135, "blind_sectors_deg": [[248, 258], [294, 302]]}
        rph.prepare_kin_shape_transition(tr_bad, "d_shape", {"chassis_shape": "round", "blind_sectors_deg": ["bad"]})
        self.assertEqual(tr_bad["blind_sectors_deg"], [])
        rd_bad = {"chassis_shape": "round", "blind_sectors_deg": [[248, 258], [294, 302]]}
        rph.sync_unset_shape_lat_offset(rd_bad, {"chassis_shape": "round", "blind_sectors_deg": "bad"})
        self.assertEqual(rd_bad["blind_sectors_deg"], [])
        ds_bad = {"chassis_shape": "d_shape", "blind_sectors_deg": []}
        rph.sync_unset_shape_lat_offset(ds_bad, {"chassis_shape": "d_shape", "blind_sectors_deg": "bad"})
        self.assertEqual(ds_bad["blind_sectors_deg"], [[248, 258], [294, 302]])
        # _tcp_standby_enabled and _clear_via_tcp_standby skip TCP on ros2_cmd_vel; run.sh normalizes case
        from web.nav2_manager import Nav2Manager
        sm_r2 = SimpleNamespace(_robot_target_synced=True, robot_host="10.0.0.9", robot_port=9100, bridge_switch_entity="")
        with patch.dict(os.environ, {"NEATO_STANDBY_TCP_POLL": "1", "NEATO_ROBOT_BACKEND": "ros2_cmd_vel"}, clear=False), patch("web.config.SUPERVISOR_TOKEN", "tok"):
            self.assertFalse(sh._tcp_standby_enabled(sm_r2))
            self.assertFalse(sh._tcp_standby_poll_due(sm_r2, 999.0))
            self.assertFalse(Nav2Manager._clear_via_tcp_standby(sm_r2, ""))
        # Partial round <-> rect transitions preserve custom blind_sectors_deg; unnormalized/omitted clear to []
        r_cust = normalize_kin_updates({"chassis_shape": "rect", "blind_sectors_deg": [[170, 190]]}, {"chassis_shape": "round"})
        self.assertEqual(r_cust["blind_sectors_deg"], [[170, 190]])
        rect_cust = normalize_kin_updates({"chassis_shape": "round", "blind_sectors_deg": [[170, 190]]}, {"chassis_shape": "rect"})
        self.assertEqual(rect_cust["blind_sectors_deg"], [[170, 190]])
        self.assertEqual(normalize_kin_updates({"chassis_shape": "round"}, {"chassis_shape": "rect"})["blind_sectors_deg"], [])
        self.assertEqual(normalize_kin_updates({"chassis_shape": "round", "blind_sectors_deg": "bad"}, {"chassis_shape": "rect"})["blind_sectors_deg"], [])
        d_to_r = normalize_kin_updates({"chassis_shape": "d_shape", "blind_sectors_deg": [[248, 258], [294, 302]]}, {"chassis_shape": "round"})
        self.assertEqual(d_to_r["blind_sectors_deg"], [])
        # _should_poll_tcp returns False on ros2_cmd_vel backend
        from web import mission_helpers_ops as mho
        with patch.dict(os.environ, {"NEATO_ROBOT_BACKEND": "ros2_cmd_vel"}, clear=False):
            self.assertFalse(mho._should_poll_tcp(SimpleNamespace(mgr=sm_r2), os))
        # MOTOR_INTERLOCK wheels clears host rear-clear window and wakes motion waiters
        from driver.frame_events import FrameEventsMixin
        fe = SimpleNamespace(
            _rear_clear_until_ts=99.0,
            last_error="",
            goal_cancel_ev=threading.Event(),
            move_done_ev=threading.Event(),
            rotate_done_ev=threading.Event(),
            dock_ev=threading.Event(),
            _notify_motion=MagicMock(),
            get_logger=lambda: MagicMock(),
            _motor_cutoff_attr=lambda ev: FrameEventsMixin._motor_cutoff_attr(fe, ev),
            _wake_motion_interlock=lambda: FrameEventsMixin._wake_motion_interlock(fe),
        )
        self.assertTrue(FrameEventsMixin._handle_motor_cutoff_ev(fe, "MOTOR_INTERLOCK wheels"))
        self.assertEqual(fe._rear_clear_until_ts, 0.0)
        self.assertEqual(fe.dock_result, "MOTOR_INTERLOCK")
        self.assertTrue(fe.goal_cancel_ev.is_set() and fe.move_done_ev.is_set() and fe.rotate_done_ev.is_set() and fe.dock_ev.is_set())
        fe._notify_motion.assert_called_once()
        with open(os.path.join(os.path.dirname(__file__), "..", "run.sh"), encoding="utf-8") as rf_h:
            self.assertIn("tr '[:upper:]' '[:lower:]'", rf_h.read())
        # Strict wheel-drop validation requires BOTH left and right keys with strict '0'/'1'
        self.assertEqual(bc_mod.parse_wheel_drop_kv({}), (False, False))
        self.assertEqual(bc_mod.parse_wheel_drop_kv({"SNSR_LEFT_WHEEL_EXTENDED": "0"}), (False, False))
        self.assertEqual(bc_mod.parse_wheel_drop_kv({"SNSR_LEFT_WHEEL_EXTENDED": "", "SNSR_RIGHT_WHEEL_EXTENDED": "x"}), (False, False))
        self.assertEqual(bc_mod.parse_wheel_drop_kv({"SNSR_LEFT_WHEEL_EXTENDED": "0", "SNSR_RIGHT_WHEEL_EXTENDED": "1"}), (True, True))
        td_one = SimpleNamespace(_parse_kv=lambda _r: {"SNSR_LEFT_WHEEL_EXTENDED": "0"}, _handshake_cmd=lambda *_a, **_kw: "raw", wheel_drops=True)
        self.assertFalse(EspTransportMixin._verify_tier2_digital(td_one))
        self.assertTrue(td_one.wheel_drops)
        td_bad = SimpleNamespace(_parse_kv=lambda _r: {"SNSR_LEFT_WHEEL_EXTENDED": "", "SNSR_RIGHT_WHEEL_EXTENDED": "x"}, _handshake_cmd=lambda *_a, **_kw: "raw", wheel_drops=True)
        self.assertFalse(EspTransportMixin._verify_tier2_digital(td_bad))
        self.assertTrue(td_bad.wheel_drops)
        td_ok = SimpleNamespace(_parse_kv=lambda _r: {"SNSR_LEFT_WHEEL_EXTENDED": "0", "SNSR_RIGHT_WHEEL_EXTENDED": "0"}, _handshake_cmd=lambda *_a, **_kw: "raw", wheel_drops=True)
        self.assertTrue(EspTransportMixin._verify_tier2_digital(td_ok))
        self.assertFalse(td_ok.wheel_drops)
        # Firmware active/passive digital parsers require both wheel-drop keys + parse_strict_int
        self.assertGreaterEqual(fw20.count("seen_left_drop"), 4)
        self.assertGreaterEqual(fw20.count("both_drops_seen"), 4)
        self.assertIn("bool single_drop = both_drops_seen && (left_drop != right_drop);", fw20)
        self.assertIn("(!both_drops_seen && raw_drop)", fw20)
        with open(os.path.join(fw_p, "10_lds_tap_and_transport.h"), encoding="utf-8") as f:
            fw10 = f.read()
        self.assertIn("if (aux_has_wheel_activate(cmd)) {\n    rear_clear_until_ms = 0;\n    rear_clear_recovery_cmd.clear();", fw10)
        with open(os.path.join(fw_p, "00_header_and_types.h"), encoding="utf-8") as f:
            self.assertIn("inline std::string rear_clear_recovery_cmd;", f.read())
        with open(os.path.join(fw_p, "50_scheduler_and_wifi.h"), encoding="utf-8") as f:
            fw50 = f.read()
        self.assertIn("bool is_single_drop_recovery =", fw50)
        self.assertIn("(raw_wheel_drop && !is_single_drop_recovery)", fw50)
        self.assertIn("bool bump_blocks_recovery =", fw50)
        self.assertIn("!bump_blocks_recovery", fw50)
        self.assertIn("if (bmask == 0 && lds_fresh_fwd && lds_front_lunge_clear(0.10f)) {", fw20)
        self.assertIn("bool rot_clear = (bmask == 0) && lds_fresh_rot && lds_rotate_unwind_clear(0.04f);", fw20)
        self.assertIn("if ((bmask & 48) == 0 && lds_fresh && lds_rear_retract_clear(0.10f)) {", fw20)
        # poll_recharge_reading skips HA wait on ros2_cmd_vel or unconfigured HA target
        hb, hg = MagicMock(), MagicMock()
        r_ev = SimpleNamespace(mgr=sm_r2, cancel_ev=MagicMock())
        with patch.dict(os.environ, {"NEATO_ROBOT_BACKEND": "ros2_cmd_vel", "SUPERVISOR_TOKEN": ""}, clear=False):
            self.assertIsNone(mho.poll_recharge_reading(r_ev, os, float, str, lambda x: x, MagicMock(), hg, hb))
        with patch.dict(os.environ, {"NEATO_ROBOT_BACKEND": "ros2_cmd_vel", "SUPERVISOR_TOKEN": "tok", "NEATO_ENTITY_FUEL_SENSOR": ""}, clear=False):
            self.assertIsNone(mho.poll_recharge_reading(r_ev, os, float, str, lambda x: x, MagicMock(), hg, hb))
        hb.assert_not_called(); hg.assert_not_called(); r_ev.cancel_ev.wait.assert_not_called()
        with patch.dict(os.environ, {"NEATO_ROBOT_BACKEND": "ros2_cmd_vel", "SUPERVISOR_TOKEN": "tok", "NEATO_ENTITY_FUEL_SENSOR": "sensor.vac_bat"}, clear=False):
            r_ev.cancel_ev.wait.return_value = False
            self.assertEqual(mho.poll_recharge_reading(r_ev, os, float, str, lambda x: x, lambda *_a: "sensor.vac_bat", lambda _e: "64", hb), (64.0, 64.0, "64"))
        # Same-shape normalize_kin_updates clears Neato defaults on round/rect while keeping valid base_kin
        rnd_same = normalize_kin_updates({"chassis_shape": "round"}, {"d_half_w": 0.18})
        self.assertEqual((rnd_same["blind_sectors_deg"], rnd_same["lds_lat_offset_m"], rnd_same["laser_x_offset"], rnd_same["laser_y_offset"], rnd_same["chassis_radius_m"]), ([], 0.0, 0.0, 0.0, 0.18))
        rect_same = normalize_kin_updates({"chassis_shape": "rect"}, {"d_half_w": 0.18})
        self.assertEqual((rect_same["blind_sectors_deg"], rect_same["lds_lat_offset_m"]), ([], 0.0))
        self.assertEqual(normalize_kin_updates({"chassis_shape": "round", "blind_sectors_deg": [[170, 190]]}, {"blind_sectors_deg": "bad"})["blind_sectors_deg"], [[170, 190]])
        # Autonomous wheel gate, turret/non-forward bumper dead-stop, and polled/slot-checked clean-motor rearm
        self.assertIn("auto_digital_polled && !wheel_drops && !raw_wheel_drop", fw20)
        self.assertIn("bool turret_bump = (bmask & 48) != 0;\n          bool no_retract = rear_tight || turret_bump || !fwd_motion;", fw20)
        self.assertEqual(fw20.count("if (no_retract) {"), 2)
        with open(os.path.join(fw_p, "35_motion_control.h"), encoding="utf-8") as f:
            self.assertIn("if (!auto_digital_polled || (!auto_power_polled && !is_bounded_undock_move())) {", f.read())
        self.assertIn("if (auto_digital_polled && auto_power_polled &&", fw50)
        self.assertIn("if (aux_free_slots() >= 1) {", fw50)
        self.assertEqual(fw50.count("if (aux_free_slots() >= 2) {"), 2)
        # Passive wheel drop stops clean motors; obstacle cooldown rate-limits only frame emit; interlocks stop running motors
        self.assertEqual(fw20.count("disable_clean_motors_with_interlock(any_vac, any_brush, any_side);"), 2)
        with open(os.path.join(fw_p, "35_motion_control.h"), encoding="utf-8") as f:
            fw35 = f.read()
        self.assertEqual(fw35.count("ctrl_mode = MODE_IDLE;\n                immediate_stop = true;\n                if (obstacle_cooldown_ms == 0 || (now_ms - obstacle_cooldown_ms > 2000)) {"), 2)
        with open(os.path.join(fw_p, "40_tcp_protocol.h"), encoding="utf-8") as f:
            fw40 = f.read()
        self.assertIn('if (was_on) stop_clean_motor(uart, RAW_CLEAN_VAC, "Vacuum", "SetMotor VacuumOff");', fw40)
        self.assertIn('if (was_on) stop_clean_motor(uart, RAW_CLEAN_BRUSH, "Brush", "SetMotor BrushDisable", "SideBrush");', fw40)
        self.assertIn('if (was_on) stop_clean_motor(uart, RAW_CLEAN_SIDE, "SideBrush", "SetMotor SideBrushDisable");', fw40)
        self.assertIn("auto_digital_polled = false;\n  auto_power_polled = false;", fw10)
        self.assertIn("last_chg_ms = 0;\n      auto_digital_polled = false;\n      auto_power_polled = false;", fw20)
        # Blocked Tier-2 motor restore clears host motor state flags
        t2_blk = SimpleNamespace(vacuum_on=True, brush_on=True, side_brush_on=True, _tier2_restore_blocked=lambda: True)
        EspTransportMixin._restore_tier2_motors(t2_blk, True, True, True)
        self.assertEqual((t2_blk.vacuum_on, t2_blk.brush_on, t2_blk.side_brush_on), (False, False, False))
        # Active dual-drop stop, standalone stop echo suppression, initial WAIT_CHARGER retry, Tier-1 flag clear
        self.assertIn("if (!single_drop) {\n      disable_clean_motors_with_interlock(any_vac, any_brush, any_side);\n    }", fw20)
        self.assertIn("disable_clean_motors_with_interlock(any_vac, any_brush, any_side);", fw20)
        self.assertIn("ctrl_mode == MODE_PATH && !rotating_in_place && side_graze_until_ms > 0", fw20)
        self.assertIn("bmask == side_graze_last_mask", fw20)
        self.assertGreaterEqual(fw10.count("side_graze_until_ms = 0;"), 3)
        self.assertGreaterEqual(fw40.count("side_graze_until_ms = 0;"), 7)
        self.assertIn('if (aux_has_wheel_activate(peek_cmd) && cap_analog &&\n        (analog_refresh_pending || (is_single_drop_recovery && drop_clear_is_fwd && last_analog_ms == 0))) {', fw50)
        self.assertIn("if (!pop_first_non_activating_aux(cmd)) return false;", fw50)
        self.assertIn("bool wheel_conflict = wheel_held && is_any_wheel_setmotor(c);", fw50)
        self.assertIn("bool clean_conflict = (raw_clean_off_mask_of(c) & clean_held) != 0;", fw50)
        self.assertNotIn("if (aux_has_wheel_activate(cmd)) {\n    rear_clear_until_ms = 0;\n    rear_clear_recovery_cmd.clear();\n    analog_refresh_pending = false;", fw10)
        self.assertEqual(fw20.count("rear_clear_until_ms = nonzero_deadline(now_ms, 1400u);"), 3)
        with open(os.path.join(fw_p, "00_header_and_types.h"), encoding="utf-8") as f:
            self.assertIn("inline bool analog_refresh_pending = false;", f.read())
        self.assertIn("analog_refresh_pending = cap_analog;", fw20)
        self.assertIn("if (wait_state == WAIT_ANALOG && analog_refresh_pending) last_analog_ms = 0;", fw20)
        self.assertIn("last_analog_ms = analog_refresh_pending ? 0 : now_ms;", fw50)
        self.assertIn("inline void evict_rear_clear_recovery_aux()", fw10)
        self.assertIn("evict_rear_clear_recovery_aux();", fw20)
        self.assertIn("evict_rear_clear_recovery_aux();", fw50)
        self.assertIn("inline void fail_closed_analog_refresh()", fw10)
        self.assertIn("fail_closed_analog_refresh();", fw20)
        self.assertIn("fail_closed_analog_refresh();", fw50)
        self.assertIn("drop_queued_wheel_activates();", fw10)
        self.assertIn("inline bool has_wheel_power_cmd(", fw10)
        self.assertIn("inline bool is_any_wheel_setmotor(", fw10)
        self.assertIn("aux_queue_has_wheel_activate()", fw20)
        self.assertEqual(fw40.count("if (wheel_nz) wheels_moving = true;"), 0)
        self.assertIn("else if (wheel_nz) {\n      wheels_moving = true;\n    }", fw40)
        self.assertIn("if (turret_bump || bumper_cooldown_ms == 0 || (now_ms - bumper_cooldown_ms > 450)) {", fw20)
        self.assertIn('if (reject_if_cliff_hold()) { emit_frame("#E MOTOR_INTERLOCK vac\\x1A"); return; }', fw40)
        self.assertIn('if (reject_if_cliff_hold()) { emit_frame("#E MOTOR_INTERLOCK brush\\x1A"); return; }', fw40)
        self.assertIn('if (reject_if_cliff_hold()) { emit_frame("#E MOTOR_INTERLOCK side_brush\\x1A"); return; }', fw40)
        self.assertIn("bool both_drops_seen = seen_left_drop && seen_right_drop;", fw20)
        self.assertIn("if (both_drops_seen) { analog_refresh_pending = false; analog_refresh_until_ms = 0; }", fw20)
        self.assertIn("last_analog_ms = (analog_refresh_pending && !both_drops_seen) ? 0 : esphome::millis();", fw20)
        self.assertGreaterEqual(fw10.count("rear_clear_recovery_cmd.clear();"), 4)
        self.assertGreaterEqual(fw40.count("rear_clear_recovery_cmd.clear();"), 16)
        self.assertIn("analog_refresh_until_ms", fw20)
        self.assertIn("analog_refresh_until_ms", fw50)
        self.assertIn("(!analog_refresh_pending || fast_cycles_since_analog >= 1)", fw50)
        self.assertIn("inline bool reject_if_analog_refresh_pending()", fw10)
        self.assertGreaterEqual(fw40.count("reject_if_analog_refresh_pending()"), 6)
        self.assertIn("if (((final_on_mask & RAW_CLEAN_SIDE) != 0) && !cap_side_brush)", fw40)
        self.assertIn("bool emitted_wheels = drop_queued_wheel_activates();", fw10)
        self.assertIn("if (wheels_moving) {\n      pending_stop_wheels = true;\n    } else {\n      clear_wheels_after_stop();\n    }", fw10)
        self.assertIn("if (!emitted_wheels) emit_frame(\"#E MOTOR_INTERLOCK wheels\\x1A\");", fw10)
        self.assertIn("if ((v != 0.0f || w != 0.0f) && reject_if_analog_refresh_pending()) return;", fw40)
        self.assertIn("if (!aux_queue_has_wheel_activate() && ctrl_mode == MODE_IDLE &&\n        !wheels_moving && !pending_stop_wheels)", fw10)
        self.assertIn("if (v != 0.0f || w != 0.0f) pending_stop_wheels = false;", fw40)
        self.assertIn("if (managed_mode && wheel_act && reject_if_analog_refresh_pending()) return;", fw40)
        self.assertIn('payload.find("DropSensorRight") != std::string::npos', fw20)
        self.assertIn('payload.find("RightDropInMM") != std::string::npos', fw20)
        self.assertIn("if (analog_refresh_pending && cap_analog) {", open_text := __import__("pathlib").Path(fw_p, "35_motion_control.h").read_text(encoding="utf-8"))
        self.assertEqual(fw40.count("analog_refresh_pending = false;"), 2)
        self.assertEqual(fw40.count("analog_refresh_until_ms = 0;"), 2)
        self.assertIn("note_standalone_injected_stop(1);", fw10)
        self.assertIn("note_standalone_injected_stop(1);", fw40)
        self.assertIn("} else if (wait_state == WAIT_CHARGER && !auto_power_polled) {\n        last_chg_ms = 0;", fw50)
        fe_rec = SimpleNamespace(uart_fault_active=True, vacuum_on=True, brush_on=True, side_brush_on=True, uart_dead_ev=MagicMock(), uart_fault_ev=MagicMock(), uart_recovered_ev=MagicMock(), uart_recoveries=0, get_logger=lambda: MagicMock())
        FrameEventsMixin._on_uart_fault_ev(fe_rec, "UART_FAULT test")
        self.assertEqual((fe_rec.vacuum_on, fe_rec.brush_on, fe_rec.side_brush_on), (True, True, True))
        FrameEventsMixin._on_uart_recovered_ev(fe_rec)
        self.assertEqual((fe_rec.vacuum_on, fe_rec.brush_on, fe_rec.side_brush_on), (False, False, False))
        # Dockerfile includes config.yaml; env_tuning_overrides preserves configured defaults
        with open(os.path.join(os.path.dirname(__file__), "..", "Dockerfile"), encoding="utf-8") as df:
            self.assertIn("COPY config.yaml /config.yaml", df.read())
        import robot_tuning_env as rte
        got_t = rte.env_tuning_overrides({"NEATO_SUCTION_PRESET": "turbo", "NEATO_SIDE_BRUSH_ENABLED": "false", "NEATO_MAX_LIN": "0.18", "NEATO_BRUSH_STALL_RPM": "600", "NEATO_LDS_MAX_RANGE_M": "bad"})
        self.assertEqual(got_t, {"suction_preset": "turbo", "side_brush_enabled": False, "max_linear_vel": 0.18, "brush_stall_rpm": 600.0})
        self.assertEqual(rte.env_tuning_overrides({}), {})
        # Disconnect & engage reset clear host motor flags; ros2_cmd_vel rejects mapping & raw calib steps
        dc_s = SimpleNamespace(_last_disconnect_ts=0.0, _engage_handshake_active=True, engaged=True, auto_mode=True, passive_mapping=False, vacuum_on=True, brush_on=True, side_brush_on=True, goal_cancel_ev=MagicMock(), edge_done_ev=MagicMock(), _close_sock_quiet=MagicMock(), _should_spawn_passive_reconnect=lambda _w: False)
        EspTransportMixin._handle_disconnect(dc_s)
        self.assertEqual((dc_s.vacuum_on, dc_s.brush_on, dc_s.side_brush_on), (False, False, False))
        rs_s = SimpleNamespace(_accumulate_slam_odom_before_reset=MagicMock(), _last_telem_ts=1.0, wheel_drops=True, vacuum_on=True, brush_on=True, side_brush_on=True, uart_fault_active=True, uart_fault_ev=MagicMock(), uart_dead_ev=MagicMock(), uart_recovered_ev=MagicMock(), last_error="e", nav_state="x", _bumper_lock=threading.Lock(), _bumper_hits=[1])
        DriverServicesMixin._reset_engage_state(rs_s)
        self.assertEqual((rs_s.vacuum_on, rs_s.brush_on, rs_s.side_brush_on), (False, False, False))
        from driver.mapping_lifecycle_helpers import open_and_ping_mapping
        from kinematics_calibrator import KinematicsCalibrator
        with self.assertRaises(RuntimeError):
            open_and_ping_mapping(SimpleNamespace(backend=SimpleNamespace(uses_nav2_controller=True)), False)
        with patch.dict(os.environ, {"NEATO_ROBOT_BACKEND": "ros2_cmd_vel"}, clear=False):
            with self.assertRaises(RuntimeError):
                KinematicsCalibrator("h", 9100, "", "").start_step("right_wall")
        # Env rect defaults match generic_rect while respecting explicit NEATO_WHEEL_BASE
        from kinematics_calibrator_helpers import apply_env_kinematics_defaults
        k_rect = {"chassis_shape": "d_shape", "wheel_base_m": 0.2555, "laser_x_offset": -0.0929, "laser_y_offset": -0.0007, "lds_lat_offset_m": 0.0135, "blind_sectors_deg": [[248, 258]]}
        with patch.dict(os.environ, {"NEATO_CHASSIS_SHAPE": "rect", "NEATO_WHEEL_BASE": "0.28"}, clear=False):
            apply_env_kinematics_defaults(k_rect)
        self.assertEqual((k_rect["d_front_x"], k_rect["laser_x_offset"], k_rect["corner_r"], k_rect["wheel_base_m"]), (0.165, -0.06, 0.025, 0.28))
        # Dockerfile HEALTHCHECK honors NEATO_WEB_PORT; calibrator initializes/syncs stop_dist_mm
        with open(os.path.join(os.path.dirname(__file__), "..", "Dockerfile"), encoding="utf-8") as df:
            self.assertIn("NEATO_WEB_PORT", df.read())
        with patch.dict(os.environ, {"NEATO_STOP_DIST_MM": "0"}, clear=False):
            cal_sd = KinematicsCalibrator("h", 9100, "", "")
        self.assertEqual(cal_sd.stop_dist_mm, 0)
        rte.sync_cal_stop_dist(cal_sd, {"stop_dist_mm": 3})
        self.assertEqual(cal_sd.stop_dist_mm, 3)


if __name__ == "__main__":
    unittest.main()
