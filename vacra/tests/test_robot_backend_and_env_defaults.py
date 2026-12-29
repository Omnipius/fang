# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for per-robot backend selection, env shape defaults, and upfront ros2_cmd_vel guards."""

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ros_stubs import install_ros_stubs

install_ros_stubs()

import robot_profiles as rp
import robot_profiles_helpers as rph
import robot_tuning_env as rte
from driver.esp_transport import EspTransportMixin
from driver.internal_http import _uart_recover_resp
from driver.mapping_lifecycle_helpers import dry_run_mapping_status
from kinematics_calibrator import KinematicsCalibrator
from kinematics_calibrator_helpers import apply_env_kinematics_defaults
from web import routes_control_helpers as rch
from web import routes_robots as rr
from web import standby_helpers as sh
from web.mapping_mixin import MappingManagerMixin


class RobotBackendAndEnvDefaultsTests(unittest.TestCase):
    def test_gen2_bridge_forces_zero_stop_dist(self):
        self.assertEqual(KinematicsCalibrator._resolve_stop_dist(2, 3), 0)
        self.assertEqual(KinematicsCalibrator._resolve_stop_dist(3, 3), 3)
        self.assertEqual(KinematicsCalibrator._resolve_stop_dist(3, None), 1)

    def test_ros2_cmd_vel_blocks_mapping_autocal_and_uart_recover(self):
        mgr = object.__new__(MappingManagerMixin)
        mgr.is_running = MagicMock(return_value=True)
        mgr.stop_stack = MagicMock()
        mgr._spawn_stack_if_idle = MagicMock()
        with patch("web.standby_helpers._is_ros2_cmd_vel_backend", return_value=True):
            self.assertFalse(mgr.start_mapping(mode="manual")["success"])
            mgr.stop_stack.assert_not_called()
            mgr._spawn_stack_if_idle.assert_not_called()
            cal_res = rch._do_auto_cal_start_locked(mgr, None, None)
            self.assertEqual((cal_res["success"], cal_res["_status"]), (False, 409))
            rec_res = sh.do_uart_recover(mgr)
            self.assertEqual((rec_res["success"], rec_res["_status"]), (False, 409))
        dry_blocked = dry_run_mapping_status(SimpleNamespace(backend=SimpleNamespace(uses_nav2_controller=True), is_slam_active=lambda: True))
        self.assertEqual((dry_blocked["success"], dry_blocked["slam_active"]), (False, False))
        dry_ok = dry_run_mapping_status(SimpleNamespace(backend=SimpleNamespace(uses_nav2_controller=False), is_slam_active=lambda: True))
        self.assertTrue(dry_ok["success"])
        tx = SimpleNamespace(backend=SimpleNamespace(uses_nav2_controller=True), last_error="", _wait_uart_tier1=MagicMock())
        self.assertFalse(EspTransportMixin._recover_uart_link(tx, request_esp=True))
        self.assertIn("ros2_cmd_vel", tx.last_error)
        tx._wait_uart_tier1.assert_not_called()
        self.assertFalse(_uart_recover_resp(tx)["success"])

    def test_env_round_shape_defaults_and_run_sh_d3_guards(self):
        k_round = {"chassis_shape": "d_shape", "wheel_base_m": 0.2555, "wall_sensor": "right", "brush_width_m": 0.28, "blind_sectors_deg": [[248, 258]]}
        with patch.dict(os.environ, {"NEATO_CHASSIS_SHAPE": "round"}, clear=False):
            apply_env_kinematics_defaults(k_round)
        self.assertEqual((k_round["wall_sensor"], k_round["wheel_base_m"], k_round["chassis_radius_m"]), ("none", 0.235, 0.175))
        self.assertEqual((k_round["brush_width_m"], k_round["brush_offset_x_m"], k_round["blind_sectors_deg"]), (0.17, 0.02, []))
        with open(os.path.join(os.path.dirname(__file__), "..", "run.sh"), encoding="utf-8") as f:
            run_sh = f.read()
        self.assertIn('if [ -z "${_CS_NORM}" ] || [ "${_CS_NORM}" = "d_shape" ]; then', run_sh)
        self.assertIn("(.wheel_base_m | tonumber?) as $n | if $n != null and $n != 0.255", run_sh)
        self.assertIn("(.chassis_radius_m | tonumber?) as $n | if $n != null and $n != 0.168", run_sh)
        self.assertIn("(.brush_offset_x_m | tonumber?) as $n | if $n != null and $n != 0.105", run_sh)
        self.assertIn("(.brush_width_m | tonumber?) as $n | if $n != null and $n != 0.28", run_sh)
        self.assertIn('gsub("^\\\\s+|\\\\s+$"; "") | ascii_downcase', run_sh)

    def test_per_robot_backend_validation_env_and_active_lookup(self):
        with tempfile.TemporaryDirectory() as tmp:
            r_d8 = rp.create_robot({"name": "D8 Bot", "model": "neato_d8_d10", "robot_backend": "   "}, data_dir=tmp)
            self.assertEqual(r_d8["robot_backend"], "ros2_cmd_vel")
            r_d3 = rp.create_robot({"name": "D3 Bot", "model": "neato_d3_d7", "robot_backend": "fang_esp32"}, data_dir=tmp)
            self.assertEqual(r_d3["robot_backend"], "esp32_bridge")
            self.assertEqual(rph.build_robot_env(r_d8)["NEATO_ROBOT_BACKEND"], "ros2_cmd_vel")
            self.assertEqual(rph.robot_target_changes(r_d3, {"robot_backend": "ros2_cmd_vel"}), (True, False))
            self.assertEqual(rph.robot_target_changes(r_d8, {"robot_backend": ""}), (False, False))
            self.assertEqual(rph.robot_target_changes({"model": "neato_d8_d10"}, {"robot_backend": "esp32_bridge"}), (True, False))
            with patch("web.standby_helpers._is_ros2_cmd_vel_backend", return_value=True):
                from web import bridge_op_guards as bog
                from web import mission_phase_helpers as mph
                from web import routes_control_helpers as rch_local
                from web import routes_map as rm
                from web.mission_helpers import MissionHelpersMixin
                from web.mission_runner import CleanMissionRunner
                from web.nav2_manager import Nav2Manager
                self.assertEqual(bog.reserve_dock_slot(SimpleNamespace(), None)[2]["_status"], 409)
                self.assertEqual(rch_local.engaged_dock_err(SimpleNamespace())["_status"], 409)
                self.assertEqual(sh.undock_backend_blocked_err()["_status"], 409)
                self.assertFalse(mph.can_final_dock({"final_state": "done", "dock_after": True}, False, False))
                self.assertEqual(Nav2Manager.dock_with_reconnect(SimpleNamespace())["_status"], 409)
                mh = object.__new__(MissionHelpersMixin)
                self.assertEqual(mh._maybe_recharge({}, 0.0, True, [], True, True), ("ok", 0.0, False))
                mr = SimpleNamespace(mgr=SimpleNamespace(latest_status={"ext_pwr": 1}, call_driver=MagicMock()), _set_msg=MagicMock())
                CleanMissionRunner._undock_if_needed(mr)
                mr.mgr.call_driver.assert_not_called()
                self.assertEqual(rm._map_start_precheck_err(SimpleNamespace())["_status"], 409)
                rm_mgr = object.__new__(MappingManagerMixin); rm_mgr.stop_stack = MagicMock()
                self.assertEqual(rm_mgr.start_quiet_remap()["_status"], 409)
                rm_mgr.stop_stack.assert_not_called()
            unsynced = SimpleNamespace(_robot_target_synced=False, robot_backend="esp32_bridge")
            with patch.dict(os.environ, {"NEATO_ROBOT_BACKEND": "esp32_bridge"}, clear=False):
                self.assertTrue(rr._target_changed(unsynced, ("h", 9100, "", "ros2_cmd_vel", "raw")))
            with self.assertRaises(ValueError):
                rte.validate_robot_backend("invalid_backend")
            with self.assertRaises(ValueError):
                rte.validate_robot_backend(123)
            self.assertEqual(rte.validate_robot_backend("", "neato_d8_d10"), "ros2_cmd_vel")
            rp.activate_robot(r_d8["id"], data_dir=tmp, persist_kin=False)
            self.assertEqual(rp.update_robot(r_d8["id"], {"robot_backend": ""}, data_dir=tmp)["robot_backend"], "ros2_cmd_vel")
            with patch.dict(os.environ, {"NEATO_ROBOT_BACKEND": "esp32_bridge"}, clear=False):
                self.assertEqual(rte.active_robot_backend(data_dir=tmp), "ros2_cmd_vel")
            self.assertEqual(rp.update_robot(r_d8["id"], {"model": "neato_d3_d7"}, data_dir=tmp)["robot_backend"], "esp32_bridge")
            self.assertEqual(rp.update_robot(r_d8["id"], {"model": "neato_d8_d10", "robot_backend": "   "}, data_dir=tmp)["robot_backend"], "ros2_cmd_vel")
            with patch("robot_tuning_env.active_robot_backend_state", return_value=("ros2_cmd_vel", "")):
                self.assertTrue(sh._is_ros2_cmd_vel_backend())

    def test_preset_sync_standby_reset_and_caller_environ(self):
        with tempfile.TemporaryDirectory() as tmp:
            rp.create_robot({"name": "Default", "model": "neato_d3_d7"}, data_dir=tmp)
            rp.apply_preset_kinematics("neato_d8_d10", data_dir=tmp)
            self.assertEqual(rp.get_active_robot(data_dir=tmp)["robot_backend"], "ros2_cmd_vel")
            rp.apply_preset_kinematics("neato_d3_d7", data_dir=tmp)
            self.assertEqual(rp.get_active_robot(data_dir=tmp)["robot_backend"], "esp32_bridge")
            rp.apply_preset_kinematics("neato_d8_d10", data_dir=tmp)
            rp.apply_preset_kinematics("custom", data_dir=tmp)
            self.assertEqual(rp.get_active_robot(data_dir=tmp)["robot_backend"], "ros2_cmd_vel")
            with patch.dict(os.environ, {"NEATO_ROBOT_BACKEND": "ros2_cmd_vel"}, clear=False):
                rp.apply_preset_kinematics("neato_d8_d10", data_dir=tmp)
                rp.apply_preset_kinematics("neato_d3_d7", data_dir=tmp)
                self.assertEqual(rp.get_active_robot(data_dir=tmp)["robot_backend"], "esp32_bridge")
                rp.apply_preset_kinematics("neato_d8_d10", data_dir=tmp)
                aid = rp.get_active_robot(data_dir=tmp)["id"]
                self.assertEqual(rp.update_robot(aid, {"model": "neato_d3_d7"}, data_dir=tmp)["robot_backend"], "esp32_bridge")
                self.assertEqual(rp.update_robot(aid, {"model": "generic_round", "robot_backend": "ros2_cmd_vel"}, data_dir=tmp)["robot_backend"], "ros2_cmd_vel")
            # Calibration reset preserves explicit esp32_bridge override on neato_d8_d10
            rp.update_robot(aid, {"model": "neato_d8_d10", "robot_backend": "esp32_bridge"}, data_dir=tmp)
            rp.reset_active_robot_kinematics_to_model(data_dir=tmp)
            self.assertEqual(rp.get_active_robot(data_dir=tmp)["robot_backend"], "esp32_bridge")
            # Driver-side auto-calibration rejects ros2_cmd_vel backend directly
            from driver.mapping_controller import MappingControllerMixin
            from driver.mapping_lifecycle_helpers import auto_cal_start_conflict
            ros2_ctrl = SimpleNamespace(backend=SimpleNamespace(uses_nav2_controller=True), _frontier_explorer=None, busy_maneuver=None)
            self.assertIn("ros2_cmd_vel", auto_cal_start_conflict(ros2_ctrl))
            self.assertFalse(MappingControllerMixin.start_auto_calibration(ros2_ctrl)["success"])
            self.assertIn("ros2_cmd_vel", MappingControllerMixin.start_auto_calibration(ros2_ctrl)["message"])
            rpath = os.path.join(tmp, "robots.json")
            with open(rpath, "r", encoding="utf-8") as f:
                raw = json.load(f)
            raw["robots"][0].pop("robot_backend", None)
            with open(rpath, "w", encoding="utf-8") as f:
                json.dump(raw, f)
            with patch.dict(os.environ, {"NEATO_ROBOT_BACKEND": "esp32_bridge"}, clear=False):
                self.assertEqual(rte.active_robot_backend(data_dir=tmp, environ={"NEATO_ROBOT_BACKEND": "ros2_cmd_vel"}), "ros2_cmd_vel")
            # Corrupt robots.json fails closed without masquerading as ros2_cmd_vel
            with open(rpath, "w", encoding="utf-8") as f:
                f.write("{not-valid-json")
            with patch.dict(os.environ, {"NEATO_ROBOT_BACKEND": "esp32_bridge", "NEATO_DATA_DIR": tmp}, clear=False):
                with self.assertRaises(RuntimeError):
                    rte.active_robot_backend(data_dir=tmp)
                with self.assertRaises(RuntimeError):
                    rp.active_robot_env(data_dir=tmp)
                from web import nav2_manager_helpers as nmh
                with self.assertRaises(RuntimeError):
                    nmh.build_launch_env()
                err_dock = sh.backend_op_blocked_err("Dock")
                self.assertEqual(err_dock["_status"], 409)
                self.assertIn("corrupt or unreadable", err_dock["message"])
                ros2_mgr = SimpleNamespace(_robot_target_synced=True, active_robot_id="d8", robot_host="h", robot_port=9100, bridge_switch_entity="", robot_backend="ros2_cmd_vel")
                err_r2 = sh.backend_op_blocked_err("Dock", mgr=ros2_mgr)
                self.assertEqual(err_r2["_status"], 409)
                self.assertIn("ros2_cmd_vel", err_r2["message"])
                nd_mgr = SimpleNamespace(_robot_target_synced=True, active_robot_id="robot_b", robot_host="h", robot_port=9100, bridge_switch_entity="", robot_backend="esp32_bridge")
                self.assertFalse(sh._is_ros2_cmd_vel_backend(nd_mgr))
                self.assertFalse(sh._ha_poll_ready(nd_mgr, 999.0))
                from web import config as wcfg, mission_helpers_ops as mho, mission_phase_helpers as mph, brush_guard as bg
                self.assertFalse(mho._should_poll_tcp(SimpleNamespace(mgr=nd_mgr), os))
                self.assertEqual(wcfg._resolved_bridge_target(None)[1], "")
                self.assertFalse(mph.can_final_dock({"final_state": "done", "dock_after": True}, False, False, mgr=ros2_mgr))
                with self.assertRaises(RuntimeError):
                    rp.active_plan_kwargs(data_dir=tmp)
                with self.assertRaises(RuntimeError):
                    bg._profile_stall_rpm()
                with patch("web.config.BRIDGE_SWITCH", ""):
                    self.assertEqual(sh._standby_sw_overridden(nd_mgr), ("", True))
                    self.assertEqual(sh._standby_sw_overridden(None), ("", True))
        mgr = SimpleNamespace(_robot_target_synced=True, robot_host="h", robot_port=9100, bridge_switch_entity="", robot_backend="esp32_bridge", _standby_gen=0, last_known_fuel_pct=88.0, last_known_raw_fuel_pct=90.0, last_known_ext_pwr=1, last_known_charging=1, _ha_standby_ts=1.0, _tcp_standby_ts=1.0, _dock_snap_ext_pwr=1, standby_fuel_live=True, robot_name="Bot", suction_preset="normal")
        rr._sync_active_mgr_fields(mgr, None, {"name": "Bot", "host": "h", "port": 9100, "bridge_switch_entity": "", "model": "neato_d8_d10", "robot_backend": "ros2_cmd_vel", "tuning": {}})
        self.assertEqual((mgr.robot_backend, mgr.last_known_fuel_pct, mgr.standby_fuel_live), ("ros2_cmd_vel", None, False))

    def test_corrupt_store_startup_mission_and_bridge_failsafe(self):
        import tempfile
        from unittest.mock import MagicMock
        from web import config as wcfg, mission_runner as mr
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "robots.json"), "w", encoding="utf-8") as f:
                f.write("{bad")
            with patch.dict(os.environ, {"NEATO_DATA_DIR": tmp, "NEATO_ESPHOME_HTTP_SWITCH": ""}, clear=False):
                fake_mgr = SimpleNamespace(meta={}, latest_status={}, error_state="", mqtt_bridge=None, get_logger=lambda: MagicMock(), capture_snapshot=lambda: None, is_running=lambda: False)
                runner = mr.CleanMissionRunner(fake_mgr)
                self.assertIsNone(runner._brush_guard)
                runner.state = "running"
                runner._finalize_mission_run = lambda rs: setattr(runner, "state", rs["final_state"])
                runner._run([], True, True, True)
                self.assertEqual(runner.state, "error")
                with patch.object(wcfg, "SUPERVISOR_TOKEN", "tok"), patch.object(wcfg, "BRIDGE_SWITCH", "switch.bot_nav2_bridge"):
                    self.assertFalse(wcfg._turn_bridge_switch_off(MagicMock(), mgr=None))

    def test_stop_dock_refused_returns_409_and_mgr_reason_forwarded(self):
        import asyncio
        import tempfile
        from unittest.mock import MagicMock
        from aiohttp import web
        from kinematics_calibrator import KinematicsCalibrator
        from web import bridge_op_guards as bog, routes_control_helpers as rch
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "robots.json"), "w", encoding="utf-8") as f:
                f.write("{bad")
            ros2_mgr = SimpleNamespace(_robot_target_synced=True, active_robot_id="d8", robot_host="h", robot_port=9100, bridge_switch_entity="", robot_backend="ros2_cmd_vel", is_running=lambda: False, docking_active=False, _dock_cnt=0, calibrator=None, nav_state="standby", stack_mode="standby")
            with patch.dict(os.environ, {"NEATO_DATA_DIR": tmp}, clear=False):
                ok, _gen, err = bog.reserve_dock_slot(ros2_mgr, SimpleNamespace(get_status=lambda: {"state": "idle"}))
                self.assertFalse(ok)
                self.assertIn("ros2_cmd_vel", err["message"])
                self.assertIn("ros2_cmd_vel", rch.engaged_dock_err(ros2_mgr)["message"])
                cal = KinematicsCalibrator("h", 9100, "", "")
                cal.mgr = ros2_mgr
                with self.assertRaisesRegex(RuntimeError, "ros2_cmd_vel"):
                    cal.start_step("spin")
                standby_ref = rch._stop_dock_result({"success": True}, {"success": False, "message": "Dock blocked", "_status": 409}, running=False)
                self.assertEqual(standby_ref["_status"], 409)
                run_ref = rch._stop_dock_result({"success": True}, {"success": False, "message": "Dock blocked", "_status": 409}, running=True)
                self.assertNotIn("_status", run_ref)
                self.assertFalse(run_ref["docking"])

                async def _run_h_stop():
                    app = {"_rc_ctx": {"mgr": ros2_mgr, "mission": MagicMock(cancel=MagicMock()), "start_dock": lambda *_a, **_kw: {"success": False, "message": "Dock blocked", "_status": 409}}}
                    req = SimpleNamespace(app=app, json=lambda: asyncio.sleep(0, result={"dock": True}))
                    return await rch.h_stop(req)

                self.assertEqual(asyncio.run(_run_h_stop()).status, 409)

    def test_corrupt_store_recharge_and_undock_safety(self):
        import tempfile
        from unittest.mock import MagicMock
        from web import mission_helpers as mh, mission_helpers_ops as mho
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "robots.json"), "w", encoding="utf-8") as f:
                f.write("{bad")
            synced_mgr = SimpleNamespace(_robot_target_synced=True, active_robot_id="b", robot_host="h", robot_port=9100, bridge_switch_entity="switch.bot_nav2_bridge", robot_backend="esp32_bridge", get_live_state=lambda force=False: {"status": {"ext_pwr": 1}}, call_driver=MagicMock(), get_logger=lambda: MagicMock())
            with patch.dict(os.environ, {"NEATO_DATA_DIR": tmp, "SUPERVISOR_TOKEN": "tok"}, clear=False):
                self.assertFalse(mho._has_ha_recharge_target(SimpleNamespace(mgr=synced_mgr), os))
                self.assertFalse(mho.undock_if_on_dock(synced_mgr))
                synced_mgr.call_driver.assert_not_called()
                dummy = SimpleNamespace(mgr=synced_mgr, _check_recharge_needed=lambda *_a: (True, "low battery"))
                dummy._exec_recharge_cycle = lambda *a: mh.MissionHelpersMixin._exec_recharge_cycle(dummy, *a)
                res = mh.MissionHelpersMixin._maybe_recharge(dummy, {}, 0.0, True, [], True, True)
                self.assertEqual(res[0], "error")
                self.assertIn("corrupt", res[1])
                dummy._remap_low_batt_res = lambda *a: mh.MissionHelpersMixin._remap_low_batt_res(dummy, *a)
                remap_res = mh.MissionHelpersMixin._maybe_recharge(dummy, {}, 0.0, True, [], True, True, remap_mode=True)
                self.assertEqual(remap_res[0], "error")
                self.assertIn("corrupt", remap_res[1])

    def test_clear_ha_button_blocked_and_autocal_rollback(self):
        import tempfile
        from unittest.mock import MagicMock
        from driver.auto_calibrator import AutoCalibrator
        from web import nav2_manager as nm
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "robots.json"), "w", encoding="utf-8") as f:
                f.write("{bad")
            with patch.dict(os.environ, {"NEATO_DATA_DIR": tmp}, clear=False):
                with patch("web.nav2_manager._ha_press_button") as mock_press:
                    self.assertFalse(nm.Nav2Manager._clear_via_ha_button(SimpleNamespace(_robot_target_synced=False), None))
                    mock_press.assert_not_called()
            cal = AutoCalibrator()
            with patch("driver.auto_calibrator.snapshot_kin_files", return_value=[("p", b"old")], create=True), \
                 patch("driver.auto_calibrator.save_kinematics", return_value={"wheel_base_m": 0.25}), \
                 patch("driver.auto_calibrator.sync_saved_kinematics_to_profiles", side_effect=RuntimeError("corrupt")), \
                 patch("robot_profiles_helpers.restore_kin_files") as mock_restore, \
                 patch("robot_profiles_helpers.snapshot_kin_files", return_value=[("p", b"old")]):
                with self.assertRaises(RuntimeError):
                    cal._apply_and_persist_cal(SimpleNamespace(), {}, {"wheel_base_m": 0.25}, {})
                mock_restore.assert_called_once()

    def test_remap_skipped_dock_ros2_http_switch_and_spin_scaling(self):
        import tempfile
        import threading
        from unittest.mock import MagicMock
        from driver.auto_calibrator_helpers import driver_ready_for_cal
        from kinematics_calibrator import KinematicsCalibrator
        from web import config as wcfg, mission_stripes_helpers as msh
        mgr = SimpleNamespace(checkpoint_mapping=MagicMock(), is_running=lambda: True, call_driver=MagicMock(), save_mapping=MagicMock(return_value={"success": True}))
        runner = SimpleNamespace(mgr=mgr, cancel_ev=threading.Event())
        rs_wd = {"final_state": "partial_low_batt", "final_msg": "low batt", "remap_mode": True}
        msh.finalize_remap_skipped_dock(runner, rs_wd, True)
        self.assertEqual(rs_wd["final_state"], "fault")
        mgr.checkpoint_mapping.assert_called_once()
        rs_as = {"final_state": "done", "final_msg": "ok", "remap_mode": True, "remap_auto_save": True, "entered_any_zone": True}
        msh.finalize_remap_skipped_dock(runner, rs_as, False)
        mgr.save_mapping.assert_called_once()
        rs_ck = {"final_state": "partial_low_batt", "final_msg": "low batt", "remap_mode": True, "remap_auto_save": False}
        msh.finalize_remap_skipped_dock(runner, rs_ck, False)
        self.assertTrue(rs_ck["preserve_remap_stack"])
        mgr.call_driver.assert_called_once()
        ros2_mgr = SimpleNamespace(_robot_target_synced=True, robot_backend="ros2_cmd_vel", robot_host="10.0.0.9", robot_port=9100, bridge_switch_entity="")
        with patch.dict(os.environ, {"NEATO_ESPHOME_HTTP_SWITCH": "1"}, clear=False), patch("kinematics_calibrator_helpers.esphome_http_switch") as mock_http:
            self.assertTrue(wcfg._turn_bridge_switch_off(MagicMock(), mgr=ros2_mgr))
            mock_http.assert_not_called()
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "robots.json"), "w", encoding="utf-8") as f:
                f.write("{bad")
            with patch.dict(os.environ, {"NEATO_DATA_DIR": tmp}, clear=False):
                ok, err = driver_ready_for_cal(SimpleNamespace(engaged=True, auto_mode=True, sock=object(), wheel_drops=False))
                self.assertFalse(ok)
                self.assertIn("corrupt", err)
        cal = KinematicsCalibrator("h", 9100, "", "")
        cal.cancel_ev.wait = lambda timeout=2.4: False
        sent = []
        cal._send_cmd = lambda _s, _b, cmd: sent.append(cmd)
        with patch("kinematics_calibrator.load_kinematics", return_value={"wheel_base_m": 0.30}):
            cal._advance_spin_if_more(None, None, 0)
        self.assertEqual(sent, ["SetMotor LWheelDist -79 RWheelDist 79 Speed 55"])


if __name__ == "__main__":
    unittest.main()
