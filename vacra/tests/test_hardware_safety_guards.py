# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for non-finite velocity safety, wrap_angle NaN guard, and calibration interlocks."""

import math
import threading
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

    def test_ros2_send_velocity_and_imu_tilt_respect_dock_hazard_and_cancel(self):
        from driver.robot_backend_ros2 import _check_imu_tilt_hazard
        ros_drv = SimpleNamespace(engaged=True, auto_mode=True, ext_pwr=1, vext_v=0.0, max_linear_vel=0.22, max_angular_vel=0.75, pub_cmd_vel=MagicMock())
        be = StandardRos2Backend(ros_drv)
        be._publish_twist = MagicMock(return_value=True)
        be.is_connected = lambda: True
        self.assertFalse(be.send_velocity(0.15, 0.0))
        be._publish_twist.assert_called_with(0.0, 0.0)
        ros_drv.ext_pwr, ros_drv.vext_v = 0, 18.5
        self.assertFalse(be.send_velocity(0.15, 0.0))
        import threading
        t_drv = SimpleNamespace(engaged=True, nav_state="navigating", cliff_active=True, wheel_drops=False, goal_cancel_ev=threading.Event(), snag_ev=threading.Event(), move_done_ev=threading.Event(), _tilt_hazard_since_ts=5.0)
        _check_imu_tilt_hazard(t_drv)
        self.assertEqual(t_drv._tilt_hazard_since_ts, 0.0)
        t_drv.cliff_active = False; t_drv.goal_cancel_ev.set(); t_drv._tilt_hazard_since_ts = 5.0
        _check_imu_tilt_hazard(t_drv)
        self.assertEqual(t_drv._tilt_hazard_since_ts, 0.0)

    def test_rooted_passive_off_and_srv_disengage_passive_mapping_teardown(self):
        from driver.driver_services import DriverServicesMixin
        from firmware.rooted_vacuum_bridge.hardware_adapter import LoopbackSimAdapter
        from firmware.rooted_vacuum_bridge.protocol import BridgeProtocolSession
        import threading
        ad = LoopbackSimAdapter(ext_pwr=0, fuel_pct=85.0)
        sess = BridgeProtocolSession(ad)
        sess.handle_line("#PASSIVE ON")
        sess.handle_line("#VAC 65")
        self.assertEqual(sess.handle_line("#PASSIVE OFF"), ["#ACK PASSIVE_OFF"])
        self.assertFalse(sess.passive_mode)
        self.assertFalse(bool(sess._active_motors))
        cmds = []
        ds = DriverServicesMixin.__new__(DriverServicesMixin)
        ds.ctrl_lock, ds.rx_stop_ev = threading.Lock(), threading.Event()
        ds.engaged, ds.passive_mapping, ds.auto_mode = True, True, False
        ds.ext_pwr, ds.vext_v, ds.sock, ds._last_disconnect_ts = 0, 0.0, object(), 0.0
        ds.cancel_active_goal = lambda: None
        ds._send_line = lambda line: cmds.append(line)
        ds._handshake_cmd = lambda cmd, **_kw: cmds.append(cmd)
        ds._close_sock_quiet = lambda: setattr(ds, "sock", None)
        ds.ha_switch = lambda _on: None
        res = SimpleNamespace(success=False, message="")
        ds.srv_disengage(None, res)
        self.assertTrue(res.success)
        self.assertFalse(ds.passive_mapping)
        self.assertGreater(ds._last_disconnect_ts, 0.0)
        self.assertEqual(cmds, ["Clean Stop", "#PASSIVE OFF"])

    def test_tier2_restore_drop_passive_reconnect_abort_and_clean_house_send_fail(self):
        from driver.dock_controller_helpers import tier2_restore_blocked
        from driver.esp_transport import EspTransportMixin
        from driver.mapping_controller import MappingControllerMixin
        import threading
        ev = threading.Event(); ev.set()
        self.assertTrue(tier2_restore_blocked(SimpleNamespace(_tier2_sensors_verified=True, goal_cancel_ev=ev, wheel_drops=False, cliff_active=False, ext_pwr=0, vext_v=0.0)))
        drv = SimpleNamespace(
            uart_fault_ev=threading.Event(), uart_dead_ev=threading.Event(), stalled_ev=threading.Event(),
            goal_cancel_ev=threading.Event(), wheel_drops=False, cliff_active=False, ext_pwr=0, vext_v=0.0,
            sock=object(), engaged=False, auto_mode=False, uart_recoveries=0, vacuum_on=True, brush_on=False, side_brush_on=False,
            _tier2_sensors_verified=True, _tier2_restore_blocked=lambda: False,
            set_motion_profile=lambda _p: None,
            _restore_tier2_motors=lambda *_a: setattr(drv, "sock", None),
            _send_line=lambda _l: False, _handshake_cmd=lambda *_a, **_kw: "",
            _handle_disconnect=MagicMock(),
        )
        self.assertFalse(EspTransportMixin._finish_tier2_restore(drv, True, False, "clean", [0, 0, 0], False))
        drv._handle_disconnect.assert_called_once()
        cmds = []
        mc = MappingControllerMixin.__new__(MappingControllerMixin)
        mc.ctrl_lock, mc.rx_stop_ev, mc.sock, mc.passive_mapping = threading.Lock(), threading.Event(), object(), False
        mc.ext_pwr, mc.vext_v, mc.wheel_drops, mc.cliff_active = 0, 0.0, False, False
        mc.get_logger = lambda: MagicMock()
        mc._send_line = lambda line: (cmds.append(line), False)[1]
        mc._handshake_cmd = lambda cmd, **_kw: (cmds.append(cmd), "#ACK PASSIVE_ON")[1]
        mc._close_sock_quiet = lambda: setattr(mc, "sock", None)
        mc._reconnect_safe_to_engage = lambda: True
        mc._try_reconnect_passive_inner = MagicMock(side_effect=RuntimeError("aborted"))
        self.assertFalse(mc._reconnect_passive_mapping_once())
        self.assertEqual(cmds, ["Clean Stop", "#PASSIVE OFF"])
        cmds.clear(); mc.sock = object()
        mc.scan_ev = MagicMock(wait=lambda **_kw: False)
        with self.assertRaises(RuntimeError):
            mc._start_stock_mapping()

    def test_ros2_battery_dock_power_halts_active_motors_and_motion(self):
        from driver.path_follower import PathFollowerMixin
        import threading
        notified = []
        ros_drv = SimpleNamespace(
            engaged=True, auto_mode=True, vacuum_on=True, brush_on=True, side_brush_on=False,
            ext_pwr=0, charging_active=False, busy_maneuver=None, _follow_path_handle=object(),
            goal_cancel_ev=threading.Event(), _notify_motion=lambda: notified.append(True),
            pub_vac=MagicMock(), pub_brush=MagicMock(), pub_side_brush=MagicMock(),
        )
        be = StandardRos2Backend(ros_drv)
        be.stop_wheels = MagicMock(return_value=True)
        be.ingest_external_battery(SimpleNamespace(percentage=0.8, power_supply_status=1))
        self.assertEqual((ros_drv.ext_pwr, ros_drv.charging_active), (1, True))
        self.assertFalse(ros_drv.vacuum_on or ros_drv.brush_on)
        self.assertTrue(ros_drv.goal_cancel_ev.is_set() and bool(notified))
        be.stop_wheels.assert_called_once()
        ros_drv.engaged = False; ros_drv.goal_cancel_ev.clear(); be.stop_wheels.reset_mock()
        be.ingest_external_battery(SimpleNamespace(percentage=0.8, power_supply_status=4))
        be.stop_wheels.assert_called_once()
        self.assertTrue(ros_drv.goal_cancel_ev.is_set())
        ros_drv.vacuum_on = True; ros_drv.busy_maneuver = "undock"; be.stop_wheels.reset_mock()
        be.ingest_external_battery(SimpleNamespace(percentage=0.8, power_supply_status=4))
        self.assertTrue(ros_drv.vacuum_on)
        be.stop_wheels.assert_not_called()
        pf = PathFollowerMixin.__new__(PathFollowerMixin)
        pf.wheel_drops, pf.cliff_active, pf.ext_pwr, pf.vext_v, pf.busy_maneuver = False, False, 1, 0.0, None
        pf.follow_path_client = MagicMock()
        self.assertTrue(pf._goal_hazard_blocked())
        self.assertFalse(pf._send_follow_path([(0.0, 0.0)], 0.0, False))
        pf.busy_maneuver = "undock"
        self.assertFalse(pf._goal_hazard_blocked())

    def test_passive_teardown_clears_flag_first_and_tier2_abort_preserves_fault_flags(self):
        from driver.esp_transport import EspTransportMixin
        from driver.mapping_lifecycle_helpers import send_disengage_teardown, teardown_failed_mapping
        import threading
        seen = []
        ctrl = SimpleNamespace(
            sock=object(), passive_mapping=True, ext_pwr=0, vext_v=0.0, rx_stop_ev=threading.Event(),
            _send_line=lambda line: (seen.append((line, ctrl.passive_mapping)), False)[1],
            _handshake_cmd=lambda cmd, **_kw: seen.append((cmd, ctrl.passive_mapping)),
            _handle_disconnect=lambda: seen.append(("DISC", ctrl.rx_stop_ev.is_set())),
        )
        teardown_failed_mapping(ctrl, disconnect=True)
        self.assertEqual(seen, [("Clean Stop", False), ("#PASSIVE OFF", False), ("DISC", True)])
        seen.clear(); ctrl.passive_mapping = True
        send_disengage_teardown(ctrl)
        self.assertEqual(seen, [("Clean Stop", False), ("#PASSIVE OFF", False)])
        uf, ud, st = threading.Event(), threading.Event(), threading.Event(); uf.set()
        drv = SimpleNamespace(
            uart_fault_ev=uf, uart_dead_ev=ud, stalled_ev=st, goal_cancel_ev=threading.Event(),
            wheel_drops=False, cliff_active=False, ext_pwr=0, vext_v=0.0, sock=object(),
            engaged=False, auto_mode=False, uart_fault_active=True, uart_recoveries=0,
            vacuum_on=True, brush_on=False, side_brush_on=False, _tier2_sensors_verified=True,
            _tier2_restore_blocked=lambda: False, set_motion_profile=lambda _p: None,
            _restore_tier2_motors=lambda *_a: setattr(drv, "sock", None),
            _send_line=lambda _l: False, _handshake_cmd=lambda *_a, **_kw: "", _handle_disconnect=MagicMock(),
        )
        self.assertFalse(EspTransportMixin._finish_tier2_restore(drv, True, False, "clean", [0, 0, 0], False))
        self.assertTrue(drv.uart_fault_active and drv.uart_fault_ev.is_set())
        self.assertEqual(drv.uart_recoveries, 0)

    def test_passive_reconnect_generation_and_tier2_fresh_uart_fault_and_power(self):
        from driver.esp_transport import EspTransportMixin
        from driver.mapping_controller import MappingControllerMixin
        from driver.mapping_lifecycle_helpers import invalidate_passive_reconnect
        import threading
        obj = SimpleNamespace(
            rx_stop_ev=threading.Event(), _passive_reconnect_gen=3, _passive_reconnecting=True,
            _disengaging=True, sock=None, _reconnect_passive_mapping_once=MagicMock(return_value=True),
        )
        self.assertFalse(EspTransportMixin._should_spawn_passive_reconnect(obj, True))
        obj._passive_reconnect_stale = lambda g: EspTransportMixin._passive_reconnect_stale(obj, g)
        obj._passive_reconnect_hit = lambda a, g=0: EspTransportMixin._passive_reconnect_hit(obj, a, g)
        invalidate_passive_reconnect(obj)
        self.assertTrue(EspTransportMixin._try_passive_reconnect_once(obj, 1, 3))
        obj._reconnect_passive_mapping_once.assert_not_called()
        mc = MappingControllerMixin.__new__(MappingControllerMixin)
        mc.rx_stop_ev, mc.wheel_drops, mc.cliff_active, mc.engaged, mc.auto_mode = threading.Event(), False, False, True, False
        self.assertFalse(mc._reconnect_safe_to_engage())
        mc.engaged, mc.auto_mode = False, True
        self.assertFalse(mc._reconnect_safe_to_engage())
        uf, ud, st = threading.Event(), threading.Event(), threading.Event(); uf.set()
        drv = SimpleNamespace(
            uart_fault_ev=uf, uart_dead_ev=ud, stalled_ev=st, goal_cancel_ev=threading.Event(),
            wheel_drops=False, cliff_active=False, ext_pwr=0, vext_v=0.0, sock=object(),
            engaged=True, auto_mode=True, uart_fault_active=True, uart_recoveries=0,
            _uart_fault_seq=2, _tier2_uart_seq=2, vacuum_on=True, brush_on=False, side_brush_on=False,
            _tier2_sensors_verified=True, _tier2_restore_blocked=lambda: False,
            set_motion_profile=lambda _p: None, _restore_tier2_motors=lambda *_a: None,
            _wait_fresh_scan=lambda **_kw: setattr(drv, "_uart_fault_seq", 3),
            _send_line=MagicMock(return_value=True), _handshake_cmd=lambda *_a, **_kw: "", _handle_disconnect=MagicMock(),
        )
        self.assertFalse(EspTransportMixin._finish_tier2_restore(drv, True, False, "clean", [0, 0, 0], False))
        self.assertTrue(drv.uart_fault_active and drv.uart_fault_ev.is_set())
        self.assertEqual(drv.uart_recoveries, 0)
        drv._uart_fault_seq, drv.engaged, drv.sock = 2, True, object()
        drv._wait_fresh_scan = lambda **_kw: setattr(drv, "ext_pwr", 1)
        drv.publish_initial_pose = drv._auto_relocalize_if_drifted = drv._clear_costmaps = lambda *_a, **_kw: None
        self.assertTrue(EspTransportMixin._finish_tier2_restore(drv, True, False, "clean", [0, 0, 0], False))
        self.assertFalse(drv.vacuum_on)
        drv._send_line.assert_any_call("#STOP")

    def test_invalidate_passive_reconnect_and_engage_teardown_passive_session(self):
        from driver.driver_services import DriverServicesMixin
        from driver.mapping_lifecycle_helpers import invalidate_passive_reconnect
        obj = SimpleNamespace(_passive_reconnect_gen=2, _passive_reconnecting=True)
        invalidate_passive_reconnect(obj)
        self.assertEqual((obj._passive_reconnect_gen, obj._passive_reconnecting), (3, False))
        sent, closed = [], []
        drv = DriverServicesMixin.__new__(DriverServicesMixin)
        drv.ctrl_lock, drv.rx_stop_ev = threading.Lock(), threading.Event()
        drv.passive_mapping, drv.sock, drv.engaged, drv.auto_mode = True, object(), False, False
        drv.backend, drv.last_known_amcl = SimpleNamespace(uses_nav2_controller=False), None
        drv._passive_reconnect_gen, drv._passive_reconnecting = 1, True
        drv._send_line = lambda line: (sent.append(line), True)[1]
        drv._handshake_cmd = lambda cmd, **_kw: (sent.append(cmd), "")[1]
        drv._close_sock_quiet = lambda: (closed.append(True), setattr(drv, "sock", None))
        drv._start_engage_handshake = lambda _saved: setattr(drv, "engaged", True)
        drv.ext_pwr, drv.vext_v, drv.fuel_pct, drv.valid_rays = 0, 0.0, 80.0, 360
        res = SimpleNamespace(success=False, message="")
        drv.srv_engage(SimpleNamespace(), res)
        self.assertTrue(res.success and closed and not drv.passive_mapping)
        self.assertIn("Clean Stop", sent)
        self.assertIn("#PASSIVE OFF", sent)

    def test_tier2_pre_motor_uart_fault_and_power_off_stop_failure_abort(self):
        from driver.dock_controller_helpers import finish_tier2_restore_impl
        from driver.path_follower import PathFollowerMixin
        uf, ud, st = threading.Event(), threading.Event(), threading.Event()
        set_prof, restore_mot = MagicMock(), MagicMock()
        drv = SimpleNamespace(
            uart_fault_ev=uf, uart_dead_ev=ud, stalled_ev=st, goal_cancel_ev=threading.Event(),
            wheel_drops=False, cliff_active=False, ext_pwr=0, vext_v=0.0, sock=object(),
            engaged=False, auto_mode=False, uart_fault_active=True, uart_recoveries=0,
            _uart_fault_seq=5, _tier2_uart_seq=4, vacuum_on=True, brush_on=False, side_brush_on=False,
            _tier2_sensors_verified=True, _tier2_restore_blocked=lambda: False,
            set_motion_profile=set_prof, _restore_tier2_motors=restore_mot,
            _wait_fresh_scan=lambda **_kw: None, _send_line=lambda _l: True,
            _handshake_cmd=lambda *_a, **_kw: "", _handle_disconnect=MagicMock(),
        )
        self.assertFalse(finish_tier2_restore_impl(drv, True, False, "clean", [0, 0, 0], False))
        self.assertFalse(drv.engaged)
        set_prof.assert_not_called(); restore_mot.assert_not_called()
        drv._uart_fault_seq, drv._tier2_uart_seq, drv.vacuum_on = 4, 4, True
        drv._wait_fresh_scan = lambda **_kw: setattr(drv, "ext_pwr", 1)
        drv._send_line = lambda _l: False
        self.assertFalse(finish_tier2_restore_impl(drv, True, False, "clean", [0, 0, 0], False))
        self.assertEqual(drv.uart_recoveries, 0)
        pf = PathFollowerMixin.__new__(PathFollowerMixin)
        pf.wheel_drops, pf.cliff_active, pf.ext_pwr, pf.vext_v = False, False, 1, 19.0
        pf._goal_dock_power_blocked = lambda: True
        self.assertEqual(pf._goal_blocked_msg(), "Robot is docked on external power \u2014 undock first")
        pf.cliff_active = True
        self.assertEqual(pf._goal_blocked_msg(), "Robot hazard active (cliff or wheel drop)")

    def test_passive_reconnect_gen_fence_tier2_motor_recheck_and_stale_rx_guard(self):
        from driver.esp_transport import EspTransportMixin
        from driver.mapping_controller import MappingControllerMixin
        mc = MappingControllerMixin.__new__(MappingControllerMixin)
        mc.ctrl_lock, mc._passive_reconnect_gen = threading.Lock(), 2
        mc._reconnect_safe_to_engage = lambda: True
        mc._open_bridge_socket = MagicMock()
        self.assertFalse(mc._reconnect_passive_mapping_once(1))
        mc._open_bridge_socket.assert_not_called()
        sent = []
        drv = EspTransportMixin.__new__(EspTransportMixin)
        drv.bridge_caps, drv.side_brush_enabled = {"side_brush": True}, True
        drv._vac_cmd_pct, drv._brush_cmd_rpm = lambda: 65, lambda: 1200
        blocked = [False]
        drv._tier2_restore_blocked = lambda: blocked[0]
        def send_and_block(line):
            sent.append(line)
            if line.startswith("#VAC"):
                blocked[0] = True
            return True
        drv._send_line = send_and_block
        drv._restore_tier2_motors(True, True, True)
        self.assertEqual(sent, ["#VAC 65"])
        self.assertFalse(drv.brush_on or drv.side_brush_on)
        sock_old, sock_new = object(), object()
        rx = EspTransportMixin.__new__(EspTransportMixin)
        rx.rx_stop_ev, rx.engaged, rx.passive_mapping = threading.Event(), True, False
        rx.sock, rx._last_wifi_roam_ts, rx.uart_fault_active = sock_new, 0.0, False
        rx._handle_disconnect, rx.get_logger = MagicMock(), lambda: MagicMock()
        self.assertFalse(rx._rx_active(sock_old))
        rx._rx_fail("old eof", sock_old)
        self.assertFalse(rx._rx_timeout_exceeded(0.0, sock_old))
        rx._handle_disconnect.assert_not_called()
        self.assertTrue(rx._rx_active(sock_new))
