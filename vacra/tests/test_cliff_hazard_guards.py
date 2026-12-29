# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests verifying latched cliff hazards and ROS 2 bridge-switch isolation across driver and web layers."""

import os
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

_APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from ros_stubs import install_ros_stubs  # noqa: E402

install_ros_stubs()


def _cliff_driver(**kw):
    base = dict(
        engaged=True, auto_mode=True, sock=object(), backend=None,
        wheel_drops=False, cliff_active=True, ext_pwr=0, vext_v=0.0,
        goal_cancel_ev=threading.Event(), uart_recovered_ev=threading.Event(),
        stalled_ev=threading.Event(), snag_ev=threading.Event(),
        obstacle_ev=threading.Event(), bumper_ev=threading.Event(),
        move_done_ev=threading.Event(), rotate_done_ev=threading.Event(),
        _tier2_sensors_verified=True, _engage_handshake_active=False,
        _stop_ev=threading.Event(), last_error="", motion_profile="clean",
        bumpers={}, wall_sensor_mm=-1.0, amcl_pose=[0.0, 0.0, 0.0],
        _send_line=lambda _s: True, set_motion_profile=MagicMock(),
    )
    base.update(kw)
    return SimpleNamespace(**base)


class CliffHazardGuardsTests(unittest.TestCase):
    def test_status_dict_and_web_guards_surface_cliff_active(self):
        from driver.odometry_tf import OdometryTfMixin
        import web.config as wcfg
        from web.mission_phase_helpers import disconnect_abort_reason
        from web.nav2_manager import Nav2Manager
        from web.routes_control_helpers import is_error_top_state
        self.assertIn("cliff_active", wcfg._default_status())
        self.assertFalse(wcfg._default_status()["cliff_active"])
        self.assertTrue(wcfg.status_hazard_active({"cliff_active": True}))
        self.assertFalse(wcfg.status_hazard_active({"cliff_active": False, "wheel_drops": False}))
        self.assertIsNotNone(disconnect_abort_reason((0.0, 0.0), {"ext_pwr": 0, "cliff_active": True}))
        mgr_err = SimpleNamespace(error_state=None)
        self.assertTrue(is_error_top_state(mgr_err, {"cliff_active": True}, "idle"))
        nm = Nav2Manager.__new__(Nav2Manager)
        nm.get_live_state = lambda force=True: {"status": {"engaged": False, "cliff_active": True}}
        self.assertFalse(nm._is_dock_disconnect({"message": "TCP disconnected"}))
        drv = _cliff_driver(
            odom_x=0.0, odom_y=0.0, odom_th=0.0, vx=0.0, vth=0.0,
            busy_maneuver=None, nav_state="idle", tf_map_odom=[0.0, 0.0, 0.0],
            vac_rpm=0, brush_rpm=0,
            fuel_pct=80.0, valid_rays=100, lds_hz=5.0,
            vacuum_on=False, brush_on=False, esp_mode=0, esp_wp_idx=0,
            uart_fault_active=False, uart_recoveries=0, last_event="",
            _scan_age_s=lambda: 0.1, _live_map_meta_dict=lambda: {},
        )
        self.assertTrue(OdometryTfMixin.get_status_dict(drv)["cliff_active"])

    def test_motion_primitives_corner_rotate_and_tier2_block_on_cliff(self):
        from driver.corner_rotate import CornerRotateMixin
        from driver.dock_controller_helpers import _dock_snap_safe, tier2_restore_blocked
        from driver.esp_transport import EspTransportMixin
        from driver.motion_primitives import MotionPrimitivesMixin
        drv = _cliff_driver()
        drv.goal_cancel_ev.set()
        mp = MotionPrimitivesMixin()
        for k, v in vars(drv).items():
            setattr(mp, k, v)
        self.assertEqual(mp._post_uart_wait_status(), "fault")
        self.assertEqual(mp._uart_abort_check(), "fault")
        self.assertEqual(mp._check_abort_flags(), "fault")
        self.assertEqual(mp._ir_falloff_poll(50.0), "fault")
        self.assertIn("Cliff", mp._motion_abort_reason())
        self.assertFalse(mp._ready_for_motion())
        self.assertFalse(mp.execute_move_primitive(0.1)["success"])
        self.assertFalse(mp.execute_corner_creep()["success"])
        self.assertTrue(drv.goal_cancel_ev.is_set())
        cr = CornerRotateMixin()
        for k, v in vars(drv).items():
            setattr(cr, k, v)
        self.assertEqual(cr._abort_status()["status"], "fault")
        self.assertIn("Cliff", cr._rotate_ready_err())
        self.assertFalse(cr.execute_rotate_primitive(0.5)["success"])
        self.assertTrue(tier2_restore_blocked(drv))
        drv_vext = _cliff_driver(cliff_active=False, vext_v=19.0)
        self.assertTrue(tier2_restore_blocked(drv_vext))
        self.assertFalse(_dock_snap_safe(drv, 0.0))
        drv.uart_fault_ev = threading.Event()
        drv.uart_dead_ev = threading.Event()
        drv.uart_recoveries = 0
        drv._wait_fresh_scan = lambda timeout=4.0: []
        drv.publish_initial_pose = lambda *_a: None
        drv._auto_relocalize_if_drifted = lambda **_kw: None
        drv._clear_costmaps = lambda: None
        drv._restore_tier2_motors = lambda *_a: None
        EspTransportMixin._finish_tier2_restore(drv, True, True, "clean", [0, 0, 0], False)
        drv.set_motion_profile.assert_not_called()

    def test_bumper_calibrator_frontier_mapping_and_loc_block_on_cliff(self):
        from driver.auto_calibrator import AutoCalibrator
        from driver.auto_calibrator_helpers import driver_ready_for_cal
        from driver.bumper_recovery import BumperRecoveryMixin
        from driver.bumper_sensors import BumperSensorsMixin
        from driver.bumper_tap_actions import BumperTapActionsMixin
        from driver.frontier_grid import driver_has_fault, explore_attempt_aborted
        from driver.localization import LocalizationMixin
        from driver.localization_helpers import _direct_tilt_active, spin_alive
        from driver.mapping_controller import MappingControllerMixin
        from driver.stripe_path import StripePathMixin
        drv = _cliff_driver()
        with patch("driver.bumper_recovery.GoalStatus", SimpleNamespace(STATUS_ABORTED=6, STATUS_CANCELED=5)):
            self.assertEqual(BumperRecoveryMixin._abort_bumper_tap(drv)[0], 6)
        self.assertTrue(BumperTapActionsMixin._recovery_aborted(drv))
        self.assertFalse(BumperSensorsMixin._escape_ready(drv))
        self.assertTrue(StripePathMixin._plan_aborted(drv))
        self.assertFalse(driver_ready_for_cal(drv)[0])
        self.assertIn("Cliff", driver_ready_for_cal(drv)[1])
        ac = AutoCalibrator.__new__(AutoCalibrator)
        ac._stop_ev = threading.Event()
        self.assertTrue(ac._aborted(drv))
        self.assertTrue(explore_attempt_aborted(threading.Event(), drv, 1))
        self.assertTrue(driver_has_fault(drv))
        self.assertFalse(_direct_tilt_active(drv))
        self.assertFalse(spin_alive(drv))
        self.assertTrue(LocalizationMixin._fix_aborted(drv))
        self.assertEqual(LocalizationMixin._apply_accepted_stationary_fix(drv, "t", {}, None, [], None, 0, 0.0, 0.0)["reason"], "wheel_drop_or_snag")
        mc = MappingControllerMixin()
        mc.rx_stop_ev = threading.Event()
        mc.last_error = "Cliff hazard (CLIFF front 0)"
        mc.wheel_drops, mc.cliff_active = False, True
        self.assertTrue(mc._last_error_blocks_reconnect())
        self.assertFalse(mc._reconnect_safe_to_engage())

    def test_path_events_toctou_and_bridge_switch_blanked_at_source(self):
        import driver.path_events as pe_mod
        from robot_profiles import create_robot
        from robot_profiles_helpers import active_target_override
        from web.routes_robots import _resolved_robot_target
        sent = []
        pe = pe_mod.PathEventsMixin()
        pe.engaged, pe.wheel_drops, pe.cliff_active = True, False, True
        pe.goal_cancel_ev = threading.Event()
        pe._send_path_to_esp = lambda *a, **kw: sent.append(a)
        pe._stop_all_motion = lambda: None
        pe._send_path_ps([(1.0, 0.0)], {"yaw": 0.0, "has_yaw": False})
        self.assertEqual(sent, [])
        with patch.object(pe_mod, "GoalStatus", SimpleNamespace(STATUS_ABORTED=6, STATUS_CANCELED=5)):
            self.assertEqual(pe._send_or_abort_replan({}, [(1.0, 0.0)], False, False, 1.0, 8.5), 6)
        mgr_r2 = SimpleNamespace(_robot_target_synced=True, robot_host="r2", robot_port=9100, bridge_switch_entity="switch.old", robot_backend="ros2_cmd_vel")
        self.assertEqual(active_target_override(mgr_r2)[2], "")
        self.assertEqual(_resolved_robot_target(mgr_r2, {"robot_backend": "ros2_cmd_vel", "bridge_switch_entity": "switch.old"})[2], "")
        with tempfile.TemporaryDirectory() as td:
            create_robot({"name": "R2", "model": "neato_d8_d10", "robot_backend": "ros2_cmd_vel", "bridge_switch_entity": "switch.old"}, data_dir=td)
            self.assertEqual(active_target_override(None, data_dir=td)[2], "")
        with open(os.path.join(_APP_DIR, "..", "run.sh"), encoding="utf-8") as fh:
            run_sh = fh.read()
        self.assertIn('export NEATO_BRIDGE_SWITCH=""', run_sh)

    def test_web_stall_engage_uart_and_fault_classification_on_cliff(self):
        from driver.esp_transport import EspTransportMixin
        from driver.localization import LocalizationMixin
        from web.brush_guard import BrushGuard
        import web.config as wcfg
        from web.mission_ops_helpers import engage_blocked
        from web.mission_phases import MissionPhasesMixin
        from web.mission_phases_helpers import edge_fault_reason
        from web.mission_stripes_helpers import classify_mission_fault_code, finalize_remap_skipped_dock, handle_stripe_fault_impl
        from web.routes_robots import _cal_bridge_switch_for
        self.assertFalse(BrushGuard._sensor_allows_stall_check({"cliff_active": True, "brush_on": True, "ext_pwr": 0}))
        mgr = SimpleNamespace(latest_status={"wheel_drops": False, "cliff_active": True}, capture_snapshot=lambda: {})
        runner = SimpleNamespace(cancel_ev=threading.Event(), mgr=mgr, _abort=lambda rs, st, msg, **_kw: (st, msg) and False)
        self.assertTrue(engage_blocked(runner))
        self.assertEqual(edge_fault_reason(mgr), "cliff")
        self.assertEqual(classify_mission_fault_code("fault", "stopped", False, True), "CLIFF")
        rs = {"final_state": "done", "final_msg": "ok"}
        with patch("web.mission_stripes_helpers._checkpoint_remap_safe"):
            finalize_remap_skipped_dock(runner, rs, False, True)
        self.assertIn("cliff hazard prevented docking", rs["final_msg"])
        aborted = []
        runner._abort = lambda _rs, st, msg, **_kw: (aborted.append((st, msg)), False)[1]
        self.assertFalse(handle_stripe_fault_impl(runner, rs, {"rec_tries": 0}, "Kitchen"))
        self.assertIn("(cliff)", aborted[0][1])
        mp = MissionPhasesMixin.__new__(MissionPhasesMixin)
        mp.mgr, mp._abort = mgr, runner._abort
        mp._ensure_engaged = lambda **_kw: self.fail("should not re-engage on cliff")
        self.assertFalse(mp._ensure_pre_zone_engaged({}, {"engaged": False, "cliff_active": True}, "Den"))
        drv = _cliff_driver(wheel_drops=True, cliff_active=False, busy_maneuver=None, lds_stalled_ev=threading.Event())
        self.assertFalse(EspTransportMixin._recover_uart_link(drv))
        self.assertIn("safety hazard", drv.last_error)
        self.assertTrue(LocalizationMixin._guard_blocked(_cliff_driver(busy_maneuver=None, lds_stalled_ev=threading.Event())))
        self.assertEqual(_cal_bridge_switch_for({"model": "neato_d8_d10", "bridge_switch_entity": "switch.old"}), "")
        self.assertEqual(_cal_bridge_switch_for({"robot_backend": "ROS2_CMD_VEL", "bridge_switch_entity": "switch.old"}), "")
        with patch.dict(os.environ, {"NEATO_ROBOT_BACKEND": "ros2_cmd_vel", "NEATO_BRIDGE_SWITCH": "switch.old"}, clear=False):
            self.assertEqual(wcfg._env_bridge_switch(), "")

    def test_path_events_abort_propagation_when_send_blocked(self):
        import driver.path_events as pe_mod
        pe = pe_mod.PathEventsMixin()
        pe.engaged, pe.wheel_drops, pe.cliff_active = True, False, True
        pe.goal_cancel_ev = threading.Event()
        pe.motion_profile, pe._edge_hold_next_m = "edge", 0.25
        pe._send_path_to_esp = lambda *_a, **_kw: self.fail("must not send path")
        pe._send_line = lambda *_a: self.fail("must not send EDGE_HOLD")
        pe._stop_all_motion = lambda: None
        self.assertFalse(pe._send_path_ps([(1.0, 0.0)], {"yaw": 0.0, "has_yaw": False}))
        with patch.object(pe_mod, "GoalStatus", SimpleNamespace(STATUS_ABORTED=6, STATUS_CANCELED=5)):
            self.assertEqual(pe._flush_edge_hold_and_send({}, [(1.0, 0.0)], lambda: False), 6)
            self.assertEqual(pe._send_proactive_pts({"progress_anchor": (0, 0, 0, 0)}, [(1.0, 0.0)], lambda: False), (6, True))
            self.assertEqual(pe._proactive_resume_if_needed({"pts": [(1.0, 0.0)]}, None, False, True), (6, True))
        ps = {"x": 1.0, "y": 0.0, "yaw": 0.0, "ls_xy": (0.0, 0.0), "pts_is_ideal_line": True, "pts": [(0.0, 0.0)]}
        pe._build_stripe_line_path = lambda *_a, **_kw: [(1.0, 0.0)]
        pe._rejoin_after_off_path_drift(ps, 1.0)
        pe._apply_ideal_line_rejoin(ps, 2.0)
        self.assertEqual(ps["pts"], [(0.0, 0.0)])

    def test_bumper_replan_and_rejoin_atomicity(self):
        import driver.path_events as pe_mod
        pe = pe_mod.PathEventsMixin()
        pe.engaged, pe.wheel_drops, pe.cliff_active = True, False, False
        pe.goal_cancel_ev, pe.bumper_ev, pe.snag_ev = threading.Event(), threading.Event(), threading.Event()
        pe.motion_profile, pe._edge_hold_next_m = "clean", 0.0
        pe.amcl_pose = [0.0, 0.0, 0.0]
        pe.get_logger = lambda: MagicMock()
        resets = []
        pe._suppress_rejoin_if_needed = lambda *_a: None
        pe._bump_event_counter = lambda *_a: None
        pe._handle_bumper_tap = lambda *_a, **_kw: (None, [(1.0, 0.0)], True)
        pe._reset_after_replan = lambda *a: resets.append(a[2])
        pe._send_path_ps = lambda *_a: True
        pe._ev_abort_status = lambda: 6
        pe._path_send_blocked = lambda: False
        ps = {"x": 1.0, "y": 0.0, "yaw": 0.0, "ls_xy": (0.0, 0.0), "has_yaw": False, "allow_goal_nudge": False, "recoveries": 0, "max_recoveries": 5, "last_rec_dist_goal": 2.0, "consec_collisions": 0}
        self.assertIsNone(pe._handle_goal_bumper_ev(ps, lambda: False))
        self.assertEqual(resets, [True])
        ps2 = {"x": 1.0, "y": 0.0, "yaw": 0.0, "ls_xy": (0.0, 0.0), "allow_goal_nudge": False, "pts_is_ideal_line": True, "pts": [(0.0, 0.0)], "last_path_was_rejoin": False, "last_replan_ts": 0.0}
        pe._build_stripe_line_path = lambda *_a, **_kw: [(2.0, 0.0)]
        pe._send_path_ps = lambda *_a: False
        pe._rejoin_after_off_path_drift(ps2, 5.0)
        pe._apply_ideal_line_rejoin(ps2, 6.0)
        self.assertEqual((ps2["pts"], ps2["last_replan_ts"], ps2["last_path_was_rejoin"]), ([(0.0, 0.0)], 0.0, False))
        pe._send_path_ps = lambda *_a: True
        pe._rejoin_after_off_path_drift(ps2, 7.0)
        self.assertEqual((ps2["pts"], ps2["pts_is_ideal_line"], ps2["last_replan_ts"]), ([(2.0, 0.0)], True, 7.0))

    def test_uart_abort_fault_state_and_tier2_profile_gate(self):
        from driver.esp_transport import EspTransportMixin
        drv = _cliff_driver(cliff_active=False, vext_v=19.0)
        drv.uart_fault_ev, drv.uart_dead_ev, drv.uart_recoveries = threading.Event(), threading.Event(), 0
        drv.uart_fault_ev.set()
        drv._wait_fresh_scan = lambda timeout=4.0: []
        drv.publish_initial_pose = lambda *_a: None
        drv._auto_relocalize_if_drifted = lambda **_kw: None
        drv._clear_costmaps = lambda: None
        drv._restore_tier2_motors = lambda *_a: None
        drv._tier2_restore_blocked = lambda: EspTransportMixin._tier2_restore_blocked(drv)
        self.assertTrue(EspTransportMixin._finish_tier2_restore(drv, True, True, "clean", [0, 0, 0], False))
        drv.set_motion_profile.assert_not_called()
        drv_c = _cliff_driver(cliff_active=True)
        drv_c.uart_fault_ev, drv_c.uart_dead_ev = threading.Event(), threading.Event()
        drv_c.uart_fault_ev.set()
        self.assertTrue(EspTransportMixin._uart_tier1_done(drv_c))
        self.assertFalse(EspTransportMixin._finish_tier2_restore(drv_c, True, True, "clean", [0, 0, 0], False))
        drv_h = _cliff_driver(cliff_active=False)
        drv_h.uart_fault_ev, drv_h.uart_dead_ev = threading.Event(), threading.Event()
        drv_h.uart_fault_ev.set()
        drv_h._handshake_cmd = lambda *_a, **_kw: "#PONG"
        drv_h._send_geom_config = lambda: None
        drv_h._verify_tier2_charger = lambda: True
        drv_h._verify_tier2_digital = lambda: (setattr(drv_h, "cliff_active", True) or True)
        drv_h._assert_tier2_auto_on = lambda: EspTransportMixin._assert_tier2_auto_on(drv_h)
        with self.assertRaises(RuntimeError):
            EspTransportMixin._run_tier2_handshake(drv_h)
        for t1_ok in (True, False):
            drv_a = _cliff_driver(cliff_active=False, busy_maneuver=None, lds_stalled_ev=threading.Event(), get_logger=lambda: MagicMock())
            drv_a.uart_fault_ev, drv_a.uart_dead_ev = threading.Event(), threading.Event()
            drv_a.uart_fault_ev.set()
            drv_a._wait_uart_tier1 = lambda _req, ok=t1_ok: (setattr(drv_a, "cliff_active", True) or ok)
            self.assertFalse(EspTransportMixin._recover_uart_link(drv_a))
            self.assertTrue(drv_a.uart_fault_ev.is_set())
            self.assertTrue(drv_a.uart_fault_active)

    def test_motor_services_brush_cooldown_and_hazard_abort_reasons(self):
        from driver.driver_services import DriverServicesMixin
        from web.brush_guard import BrushGuard
        from web.mission_phases import MissionPhasesMixin
        from web.mission_stripes_helpers import handle_stripe_rotate_fault_impl
        drv_raw = _cliff_driver(cliff_active=True, bridge_caps={"side_brush": True}, side_brush_enabled=True)
        drv = DriverServicesMixin()
        for k, v in vars(drv_raw).items():
            setattr(drv, k, v)
        for fn in (DriverServicesMixin.srv_vacuum_on, DriverServicesMixin.srv_brush_on, DriverServicesMixin.srv_side_brush_on):
            res = SimpleNamespace(success=True, message="")
            fn(drv, None, res)
            self.assertFalse(res.success)
            self.assertIn("Cliff", res.message)
        bg = BrushGuard()
        bg.suppressed_stall, bg.stall_ts, bg.stall_xy = True, 0.0, (0.0, 0.0)
        calls = []
        runner = SimpleNamespace(_motors_desired_on=True, mgr=SimpleNamespace(call_driver=lambda *_a, **_kw: calls.append(_a) or {"success": False}))
        bg.check_entanglement(runner, {"engaged": True, "cliff_active": True, "ext_pwr": 0}, (1.0, 0.0), True, True, now=20.0)
        bg.check_entanglement(runner, {"engaged": True, "cliff_active": False, "ext_pwr": 1}, (1.0, 0.0), True, True, now=20.0)
        self.assertTrue(bg.suppressed_stall)
        self.assertEqual(calls, [])
        bg.check_entanglement(runner, {"engaged": True, "cliff_active": False, "ext_pwr": 0}, (1.0, 0.0), True, True, now=20.0)
        self.assertTrue(bg.suppressed_stall)
        self.assertEqual(len(calls), 1)
        aborted = []
        m_runner = SimpleNamespace(mgr=SimpleNamespace(latest_status={"wheel_drops": True, "cliff_active": False}, capture_snapshot=lambda: {}), _abort=lambda _rs, st, msg, **_kw: (aborted.append((st, msg)), False)[1])
        self.assertFalse(handle_stripe_rotate_fault_impl(m_runner, {}, {"rec_tries": 0}, "Hall"))
        self.assertIn("(wheel_drop)", aborted[-1][1])
        mp = MissionPhasesMixin.__new__(MissionPhasesMixin)
        mp.mgr, mp._abort = m_runner.mgr, m_runner._abort
        mp._ensure_engaged = lambda **_kw: self.fail("must not re-engage on cliff")
        self.assertFalse(mp._ensure_pre_zone_engaged({}, {"engaged": False, "cliff_active": True}, "Den"))
        self.assertIn("(cliff)", aborted[-1][1])

    def test_dock_power_tier2_abort_teardown_and_send_failures(self):
        from driver.corner_rotate import CornerRotateMixin
        from driver.dock_controller_helpers import clean_motor_ready_err
        from driver.driver_services import DriverServicesMixin
        from driver.esp_transport import EspTransportMixin
        from driver.motion_primitives import MotionPrimitivesMixin
        from driver.stripe_path import StripePathMixin
        self.assertIn("power", clean_motor_ready_err(_cliff_driver(cliff_active=False, ext_pwr=1)))
        self.assertIn("power", clean_motor_ready_err(_cliff_driver(cliff_active=False, vext_v=19.0)))
        sent, disc = [], []
        drv_t = _cliff_driver(cliff_active=True, _send_line=lambda c: (sent.append(c), True)[1], _handshake_cmd=lambda c, **_kw: (sent.append(c), "")[1], _handle_disconnect=lambda: disc.append(True))
        drv_t.uart_fault_ev, drv_t.uart_fault_active = threading.Event(), True
        drv_t.uart_fault_ev.set()
        self.assertFalse(EspTransportMixin._finish_tier2_restore(drv_t, True, True, "clean", [0, 0, 0], False))
        self.assertEqual((sent, disc, drv_t.uart_fault_ev.is_set(), drv_t.uart_fault_active), (["#STOP", "#AUTO OFF", "SetLDSRotation Off", "TestMode Off"], [True], True, True))
        drv_c = _cliff_driver(cliff_active=False)
        drv_c.goal_cancel_ev.set()
        drv_c._handshake_cmd = lambda *_a, **_kw: "#PONG"
        with self.assertRaises(RuntimeError):
            EspTransportMixin._run_tier2_handshake(drv_c)
        drv_f = _cliff_driver(cliff_active=False, bridge_caps={"side_brush": True}, side_brush_enabled=True, _send_line=lambda _c: False)
        ds = DriverServicesMixin()
        for k, v in vars(drv_f).items(): setattr(ds, k, v)
        ds._vac_cmd_pct, ds._brush_cmd_rpm = (lambda: 65), (lambda: 1200)
        ds._can_restore_side_brush = lambda saved: EspTransportMixin._can_restore_side_brush(ds, saved)
        ds._tier2_restore_blocked = lambda: False
        ds.vacuum_on = ds.brush_on = ds.side_brush_on = False
        for fn in (DriverServicesMixin.srv_vacuum_on, DriverServicesMixin.srv_brush_on, DriverServicesMixin.srv_side_brush_on):
            r = SimpleNamespace(success=True, message=""); fn(ds, None, r); self.assertFalse(r.success)
        self.assertEqual((ds.vacuum_on, ds.brush_on, ds.side_brush_on), (False, False, False))
        EspTransportMixin._restore_tier2_vac(ds); EspTransportMixin._restore_tier2_brush(ds); EspTransportMixin._restore_tier2_side_brush(ds, True)
        self.assertEqual((ds.vacuum_on, ds.brush_on, ds.side_brush_on), (False, False, False))
        sp = StripePathMixin(); sp._send_line = lambda _c: False; sp.active_nav_path = [[0.0, 0.0]]; sp.get_logger = lambda: MagicMock()
        self.assertFalse(sp._send_path_to_esp([(1.0, 0.0)], 0.0, False))
        self.assertEqual(sp.active_nav_path, [[0.0, 0.0]])
        cr, mp = CornerRotateMixin(), MotionPrimitivesMixin()
        for obj in (cr, mp):
            for k, v in vars(_cliff_driver(cliff_active=True)).items(): setattr(obj, k, v)
        self.assertEqual(cr.execute_rotate_primitive(0.5)["status"], "fault")
        self.assertEqual(mp.execute_move_primitive(0.1)["status"], "fault")

    def test_brush_vext_zone_exit_and_mission_hazard_classification(self):
        from web.brush_guard import BrushGuard
        from web.mission_phases import MissionPhasesMixin
        from web.mission_phases_helpers import entry_abort_msg, quick_wp_call_status
        from web.mission_stripes_helpers import ensure_stripe_engaged_impl, prepare_furn_step_impl
        bg = BrushGuard()
        self.assertFalse(BrushGuard._sensor_allows_stall_check({"cliff_active": False, "brush_on": True, "ext_pwr": 0, "vext_v": 19.0}))
        bg.suppressed_zone, bg.suppressed_stall, bg.stall_ts, bg.stall_xy = True, False, 0.0, (0.0, 0.0)
        calls = []
        zm = SimpleNamespace(get_all=lambda: {"brush_off_zones": [{"id": "r", "enabled": True, "polygon": [[1, 1], [2, 1], [2, 2], [1, 2]]}]})
        runner = SimpleNamespace(_motors_desired_on=True, mgr=SimpleNamespace(zones_mgr=zm, latest_status={"engaged": True, "ext_pwr": 0, "vext_v": 19.0}, call_driver=lambda *_a, **_kw: calls.append(_a) or {"success": True}, get_logger=lambda: MagicMock()))
        bg.sync_zone(runner, (0.0, 0.0, 0.0), True, status={"engaged": True, "ext_pwr": 0, "vext_v": 19.0})
        bg.suppressed_stall = True
        bg.check_entanglement(runner, {"engaged": True, "ext_pwr": 0, "vext_v": 19.0}, (1.0, 0.0), True, True, now=20.0)
        self.assertEqual((calls, bg.suppressed_zone, bg.suppressed_stall), ([], True, True))
        aborted = []
        m_mgr = SimpleNamespace(latest_status={"wheel_drops": False, "cliff_active": True}, capture_snapshot=lambda: {}, get_live_state=lambda **_kw: {"status": {"engaged": True, "cliff_active": True}})
        m_run = SimpleNamespace(cancel_ev=threading.Event(), mgr=m_mgr, _abort=lambda _rs, st, msg, **_kw: (aborted.append(msg), False)[1], _recover_disconnect=lambda *_a, **_kw: self.fail("must not recover on cliff"))
        mp = MissionPhasesMixin.__new__(MissionPhasesMixin)
        mp.mgr, mp._abort, mp._recover_disconnect, mp.cancel_ev = m_mgr, m_run._abort, m_run._recover_disconnect, m_run.cancel_ev
        self.assertFalse(mp._ensure_pre_zone_engaged({}, {"engaged": True, "cliff_active": True}, "Den"))
        self.assertFalse(mp._ensure_edge_engaged({"vacuum": True, "brush": True}, {"engaged": True, "cliff_active": True}, "Den")[1])
        self.assertFalse(prepare_furn_step_impl(m_run, {"vacuum": True, "brush": True}, {}, "Den")[2])
        self.assertFalse(ensure_stripe_engaged_impl(m_run, {"vacuum": True, "brush": True}, {"engaged": True, "cliff_active": True}, 0, "Den"))
        self.assertIn("(cliff)", entry_abort_msg("fault", "Den", m_mgr))
        self.assertEqual(quick_wp_call_status(threading.Event(), {"success": False, "status": "fault"}), "fault")
        self.assertTrue(all("(cliff)" in m for m in aborted))

    def test_path_send_abort_brush_sync_tier2_non_short_circuit_and_vext_undock(self):
        from driver.driver_services import DriverServicesMixin
        from driver.esp_transport import EspTransportMixin
        import driver.path_follower as pf_mod
        from web.mission_helpers_ops import _skip_mission_undock
        from web.standby_helpers import undock_skip_or_err
        pf = pf_mod.PathFollowerMixin()
        pf.follow_path_client = None
        pf.backend = SimpleNamespace(uses_nav2_controller=True, is_connected=lambda: True)
        pf.wheel_drops, pf.cliff_active, pf.engaged, pf.auto_mode, pf.sock = False, False, True, True, object()
        pf.goal_cancel_ev, pf.reached_ev, pf.bumper_ev = threading.Event(), threading.Event(), threading.Event()
        pf.obstacle_ev, pf.snag_ev, pf.stalled_ev = threading.Event(), threading.Event(), threading.Event()
        pf._goal_hazard_blocked = lambda: False
        pf._goal_conn_ready = lambda: True
        pf._clear_goal_events = lambda *_a: None
        pf._prepare_or_abort_goal = lambda *_a: (None, [(1.0, 0.0)], False, None)
        with patch.object(pf_mod, "GoalStatus", SimpleNamespace(STATUS_ABORTED=6, STATUS_CANCELED=5)):
            self.assertFalse(pf._send_follow_path([(1.0, 0.0)], 0.0, False))
            self.assertEqual(pf.execute_path_goal(1.0, 0.0), 6)
        sent = []
        ds = DriverServicesMixin()
        for k, v in vars(_cliff_driver(cliff_active=False, bridge_caps={"side_brush": True}, side_brush_enabled=True)).items(): setattr(ds, k, v)
        ds._vac_cmd_pct, ds._brush_cmd_rpm = (lambda: 65), (lambda: 1200)
        ds._send_line = lambda c: (sent.append(c), c.startswith("#BRUSH"))[1]
        r = SimpleNamespace(success=True, message="")
        self.assertFalse(ds.srv_brush_on(None, r).success)
        self.assertFalse(ds.brush_on)
        dig_called = []
        drv_t = _cliff_driver(cliff_active=False)
        drv_t._handshake_cmd = lambda *_a, **_kw: "#PONG"
        drv_t._send_geom_config = lambda: None
        drv_t._verify_tier2_charger = lambda: False
        drv_t._verify_tier2_digital = lambda: (dig_called.append(True), True)[1]
        drv_t._assert_tier2_auto_on = lambda: None
        with self.assertRaises(RuntimeError):
            EspTransportMixin._run_tier2_handshake(drv_t)
        self.assertEqual((dig_called, drv_t._tier2_sensors_verified), ([True], False))
        mgr_v = SimpleNamespace(latest_status={"ext_pwr": 0, "vext_v": 19.0}, get_live_state=lambda force=True: {"status": {"ext_pwr": 0, "vext_v": 19.0}})
        with patch("web.standby_helpers._is_ros2_cmd_vel_backend", return_value=False), patch("web.standby_helpers.undock_backend_blocked_err", return_value=None):
            self.assertFalse(_skip_mission_undock(mgr_v))
            self.assertEqual(undock_skip_or_err(mgr_v), (False, ""))

    def test_pre_recharge_hazards_quick_pause_and_fault_suffixes(self):
        from web.mission_phases_helpers import corner_abort_msg, edge_retry_abort_msg, prepare_edge_step_impl, quick_edge_precheck_impl, quick_wp_call_status, resume_fault_msg, run_quick_edge_loop_body
        from web.mission_stripes_helpers import check_stripe_pre_hazard, handle_stripe_fault_impl, run_furn_corner_impl
        mgr = SimpleNamespace(latest_status={"wheel_drops": False, "cliff_active": True}, capture_snapshot=lambda: {}, get_live_state=lambda **_kw: {"status": {"engaged": True, "cliff_active": True}})
        msgs = []
        runner = SimpleNamespace(mgr=mgr, cancel_ev=threading.Event(), _abort=lambda _rs, st, msg, **_kw: (msgs.append(msg), False)[1], _check_recharge_and_resume=lambda *_a: self.fail("must not recharge on cliff"), _recover_disconnect=lambda *_a, **_kw: (mgr.latest_status.update({"wheel_drops": True}), False)[1], _run_corner_action_with_recovery=lambda *_a, **_kw: "fault")
        self.assertEqual(quick_edge_precheck_impl(runner, {}, [{"x": 0, "y": 0}], "Den"), "fault")
        self.assertFalse(prepare_edge_step_impl(runner, {}, [{"x": 0, "y": 0}], 0, "Den")[2])
        self.assertFalse(check_stripe_pre_hazard(runner, {}, {"cliff_active": True}, "Den"))
        self.assertEqual(quick_wp_call_status(threading.Event(), {"success": False, "message": "rpc err"}), "fault")
        runner._quick_edge_precheck = lambda *_a: "ok"
        runner._step_quick_edge_item = lambda *_a: ("paused", 1)
        self.assertEqual(run_quick_edge_loop_body(runner, [{"x": 0}, {"x": 1}], "Den", None, True, True, {}), "paused")
        self.assertIn("(cliff)", corner_abort_msg("fault", "Den", "rotate", mgr))
        self.assertIn("(cliff)", resume_fault_msg("Den", mgr))
        self.assertIn("(cliff)", edge_retry_abort_msg("Den edge", "fault", mgr))
        self.assertFalse(run_furn_corner_impl(runner, {}, {"action": "rotate"}, 0, "Den")[1])
        self.assertIn("(cliff)", msgs[-1])
        mgr_r = SimpleNamespace(latest_status={"wheel_drops": False, "cliff_active": False}, capture_snapshot=lambda: {})
        r2 = SimpleNamespace(mgr=mgr_r, _abort=lambda _rs, _st, msg, **_kw: (msgs.append(msg), False)[1], _recover_disconnect=lambda *_a, **_kw: (mgr_r.latest_status.update({"wheel_drops": True}), False)[1])
        self.assertFalse(handle_stripe_fault_impl(r2, {"vacuum": True, "brush": True}, {"rec_tries": 0, "idx": 0}, "Hall"))
        self.assertIn("(wheel_drop)", msgs[-1])
