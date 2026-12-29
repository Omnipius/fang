# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for non-finite velocity safety, wrap_angle NaN guard, and calibration interlocks."""

import math
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from driver.auto_calibrator import AutoCalibrator
from driver.geom_utils import wrap_angle
from driver.mapping_lifecycle_helpers import auto_cal_start_conflict
from driver.robot_backend import FangEsp32Backend, StandardRos2Backend


class HardwareSafetyGuardsTests(unittest.TestCase):
    def test_wrap_angle_handles_non_finite(self):
        self.assertEqual(wrap_angle(float("nan")), 0.0)
        self.assertEqual(wrap_angle(float("inf")), 0.0)
        self.assertLess(abs(abs(wrap_angle(3.0 * math.pi)) - math.pi), 1e-6)

    def test_backends_zero_non_finite_velocity(self):
        drv = SimpleNamespace(engaged=True, auto_mode=True, sock=object(), _send_line=MagicMock(return_value=True), max_linear_vel=0.22, max_angular_vel=0.75)
        self.assertTrue(FangEsp32Backend(drv).send_velocity(float("nan"), 0.5))
        drv._send_line.assert_called_with("#VEL 0.000 0.000")
        ros_drv = SimpleNamespace(engaged=True, auto_mode=True, _send_line=MagicMock(return_value=True), max_linear_vel=0.22, max_angular_vel=0.75, pub_cmd_vel=MagicMock())
        ros = StandardRos2Backend(ros_drv)
        ros._publish_twist = MagicMock(return_value=True)
        ros.is_connected = lambda: True
        self.assertTrue(ros.send_velocity(0.1, float("inf")))
        ros._publish_twist.assert_called_with(0.0, 0.0)

    def test_auto_cal_conflict_and_touch_rejection(self):
        self.assertIn("frontier", auto_cal_start_conflict(SimpleNamespace(_frontier_explorer=SimpleNamespace(active=True), busy_maneuver=None)).lower())
        self.assertIn("busy", auto_cal_start_conflict(SimpleNamespace(_frontier_explorer=None, busy_maneuver="dock_backup")).lower())
        self.assertEqual(auto_cal_start_conflict(SimpleNamespace(_frontier_explorer=None, busy_maneuver=None)), "")
        cal = AutoCalibrator()
        drv = SimpleNamespace(_wait_fresh_scan=MagicMock(side_effect=AssertionError("must not measure touch")))
        cal._measure_rear_wall_if_touched(drv, {"status": "touch"}, {})
        self.assertFalse(cal.start(SimpleNamespace(busy_maneuver="dock_backup")))

    def test_rooted_bridge_reports_latched_wheel_drop_hold(self):
        from firmware.rooted_vacuum_bridge.hardware_adapter import LoopbackSimAdapter
        from firmware.rooted_vacuum_bridge.protocol import BridgeProtocolSession
        ad = LoopbackSimAdapter(ext_pwr=0, fuel_pct=85.0)
        sess = BridgeProtocolSession(ad)
        ad.sensors["wheel_drops"] = True
        sess.tick_motion(0.05)
        ad.sensors["wheel_drops"] = False
        self.assertEqual(sess.build_telem_frame().split()[8], "1")
        self.assertIn("SNSR_LEFT_WHEEL_EXTENDED,1", sess.handle_line("GetDigitalSensors")[0])
        sess.handle_line("#CLEAR_ERR")
        self.assertEqual(sess.build_telem_frame().split()[8], "0")
        self.assertIn("SNSR_LEFT_WHEEL_EXTENDED,0", sess.handle_line("GetDigitalSensors")[0])

    def test_rooted_bridge_mode_on_polls_sensors_and_bumper_dock_emits_docked(self):
        from firmware.rooted_vacuum_bridge.hardware_adapter import LoopbackSimAdapter
        from firmware.rooted_vacuum_bridge.protocol import BridgeProtocolSession
        ad = LoopbackSimAdapter(ext_pwr=0, fuel_pct=85.0)
        sess = BridgeProtocolSession(ad)
        ad.sensors["cliff"] = True
        self.assertEqual(sess.handle_line("#AUTO ON"), ["#E CLIFF front 0", "#ACK AUTO_ON"])
        ad.sensors["cliff"] = False; sess.handle_line("#CLEAR_ERR")
        ad.sensors["wheel_drops"] = True
        self.assertEqual(sess.handle_line("#PASSIVE ON"), ["#E WHEEL_DROP", "#ACK PASSIVE_ON"])
        ad.sensors["wheel_drops"] = False; sess.handle_line("#CLEAR_ERR")
        sess.handle_line("#DOCK_BACK 300 25 20")
        ad.sensors["bmask"] = 1
        ad.ext_pwr = 1
        ev = sess.tick_motion(0.05)
        self.assertIn("#E BUMPER 1", ev)
        self.assertIn("#E DOCKED", ev)

    def test_engage_initial_scan_hazard_and_floor_dock_snap_reset(self):
        from driver.driver_services import DriverServicesMixin
        from web.routes_floors import _reset_floor_overlays, _restore_mgr_floor, _snapshot_mgr_floor
        ds = DriverServicesMixin.__new__(DriverServicesMixin)
        ds.engaged, ds.sock, ds.cliff_active, ds.wheel_drops, ds.auto_mode = True, object(), True, False, True
        with self.assertRaises(RuntimeError):
            ds._fresh_auto_scan_ready(0)
        ds.cliff_active = False
        ds._push_initial_tf_line = ds._capture_dock_calib_if_docked = lambda *_a, **_kw: None
        ds._wait_engage_initial_scan = lambda _seq: (setattr(ds, "cliff_active", True), True)[1]
        ds._seed_engage_pose = lambda *_a, **_kw: self.fail("must not seed pose on cliff")
        with self.assertRaises(RuntimeError):
            ds._run_engaged_initial_fix(None, 0)
        self.assertFalse(ds.engaged or ds.auto_mode)
        mgr = SimpleNamespace(
            preview_gen=1, last_preview={}, error_state=None, last_amcl=[1.0, 2.0, 0.0], has_known_pose=True,
            _last_pose_save_ts=5.0, _last_saved_pose=[1.0, 2.0, 0.0], _dock_snap_ext_pwr=1,
            _state_cache_val={"x": 1}, _state_cache_ts=9.0, latest_status={}, zones_mgr=None,
            zones_version=0, keepout_sync_ok=True, keepout_sync_msg="", _keepout_sync_local_err=False,
        )
        snap = _snapshot_mgr_floor(mgr)
        _reset_floor_overlays(mgr, bump_zones=False)
        self.assertIsNone(mgr._dock_snap_ext_pwr)
        self.assertIsNone(mgr._state_cache_val)
        self.assertEqual(mgr._state_cache_ts, 0.0)
        _restore_mgr_floor(mgr, snap)
        self.assertEqual(mgr._dock_snap_ext_pwr, 1)
        self.assertIsNone(mgr._state_cache_val)

    def test_tier2_handshake_fails_closed_when_sensors_unreadable(self):
        from driver.esp_transport import EspTransportMixin
        for chg_ok, dig_ok in ((False, True), (True, False), (False, False)):
            drv = SimpleNamespace(
                uart_fault_ev=MagicMock(is_set=lambda: False), uart_dead_ev=MagicMock(is_set=lambda: False),
                goal_cancel_ev=MagicMock(is_set=lambda: False),
                wheel_drops=False, cliff_active=False, busy_maneuver=None,
                _handshake_cmd=MagicMock(return_value="#PONG"),
                _send_geom_config=lambda: None,
                _verify_tier2_charger=lambda c=chg_ok: c,
                _verify_tier2_digital=lambda d=dig_ok: d,
            )
            drv._assert_tier2_auto_on = lambda target=drv: EspTransportMixin._assert_tier2_auto_on(target)
            with self.assertRaises(RuntimeError):
                EspTransportMixin._run_tier2_handshake(drv)
            sent_cmds = [c.args[0] for c in drv._handshake_cmd.call_args_list]
            self.assertNotIn("#AUTO ON", sent_cmds)

    def test_srv_engage_runs_auto_teardown_on_post_handshake_failure(self):
        from driver.driver_services import DriverServicesMixin
        import threading
        cmds = []
        ds = DriverServicesMixin.__new__(DriverServicesMixin)
        ds.ctrl_lock = threading.Lock()
        ds.engaged = ds.auto_mode = ds._engage_handshake_active = False
        ds.sock = object()
        ds.last_known_amcl = None
        ds._start_engage_handshake = MagicMock(side_effect=RuntimeError("Engage blocked by safety hazard"))
        ds._send_line = lambda line: cmds.append(line)
        ds._handshake_cmd = lambda cmd, **_kw: cmds.append(cmd)
        ds._handle_disconnect = lambda: cmds.append("DISCONNECT")
        res = SimpleNamespace(success=True, message="")
        ds.srv_engage(None, res)
        self.assertFalse(res.success)
        self.assertEqual(cmds, ["#STOP", "#AUTO OFF", "SetLDSRotation Off", "TestMode Off", "DISCONNECT"])

    def test_tier2_recovery_and_abort_verify_sensors_before_wheels_and_teardown(self):
        from driver.dock_controller_helpers import abort_tier2_restore
        from driver.esp_transport import EspTransportMixin
        cmds = []
        drv = SimpleNamespace(
            uart_fault_ev=MagicMock(is_set=lambda: False), uart_dead_ev=MagicMock(is_set=lambda: False),
            goal_cancel_ev=MagicMock(is_set=lambda: False),
            wheel_drops=False, cliff_active=False, busy_maneuver=None, sock=object(),
            _handshake_cmd=lambda cmd, **_kw: (cmds.append(cmd), "#PONG")[1],
            _send_geom_config=lambda: cmds.append("GEOM"),
            _verify_tier2_charger=lambda: True, _verify_tier2_digital=lambda: False,
        )
        drv._assert_tier2_auto_on = lambda: EspTransportMixin._assert_tier2_auto_on(drv)
        with self.assertRaises(RuntimeError):
            EspTransportMixin._run_tier2_handshake(drv)
        self.assertNotIn("SetMotor LWheelEnable RWheelEnable", cmds)
        ab_cmds = []
        ab_drv = SimpleNamespace(
            sock=object(), vacuum_on=True, brush_on=True, side_brush_on=True,
            _send_line=lambda line: ab_cmds.append(line),
            _handshake_cmd=lambda cmd, **_kw: ab_cmds.append(cmd),
            _handle_disconnect=lambda: ab_cmds.append("DISCONNECT"),
        )
        self.assertFalse(abort_tier2_restore(ab_drv))
        self.assertEqual(ab_cmds, ["#STOP", "#AUTO OFF", "SetLDSRotation Off", "TestMode Off", "DISCONNECT"])

    def test_mapping_start_and_manual_reconnect_failure_run_teardown(self):
        from driver.mapping_controller import MappingControllerMixin
        import threading
        mc = MappingControllerMixin.__new__(MappingControllerMixin)
        cmds = []
        mc.ctrl_lock, mc.rx_stop_ev = threading.Lock(), threading.Event()
        mc._last_disconnect_ts, mc.sock, mc.passive_mapping = 0.0, object(), True
        mc.ext_pwr, mc.vext_v, mc.wheel_drops, mc.cliff_active = 0, 0.0, True, False
        mc.get_logger = lambda: MagicMock()
        mc._send_line = lambda line: cmds.append(line)
        mc._handshake_cmd = lambda cmd, **_kw: (cmds.append(cmd), "#ACK PASSIVE_ON")[1]
        mc._handle_disconnect = lambda: cmds.append("DISCONNECT")
        mc._close_sock_quiet = lambda: (setattr(mc, "sock", None), cmds.append("CLOSE"))
        mc._reset_mapping_session_state = lambda: None
        mc.scan_ev = MagicMock(wait=lambda **_kw: False)
        import driver.mapping_controller as mc_mod
        orig_op, orig_disp = mc_mod.open_and_ping_mapping, mc_mod.dispatch_mapping_mode
        try:
            mc_mod.open_and_ping_mapping = lambda *_a: None
            mc_mod.dispatch_mapping_mode = lambda *_a: mc._start_stock_mapping()
            res = mc.start_mapping(mode="stock_clean")
            self.assertFalse(res["success"])
            self.assertFalse(mc.passive_mapping)
            self.assertEqual(cmds, ["#PASSIVE ON", "Clean Stop", "#PASSIVE OFF", "CLOSE", "DISCONNECT"])
            cmds.clear()
            mc.sock = object()
            mc.wheel_drops = False
            mc._reconnect_safe_to_engage = lambda: True
            mc._try_reconnect_manual_inner = MagicMock(side_effect=RuntimeError("boom"))
            self.assertFalse(mc._reconnect_manual_mapping_once())
            self.assertEqual(cmds, ["#STOP", "#AUTO OFF", "SetLDSRotation Off", "TestMode Off", "CLOSE"])
        finally:
            mc_mod.open_and_ping_mapping, mc_mod.dispatch_mapping_mode = orig_op, orig_disp
