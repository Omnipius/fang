# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for pause handling, concurrent send-abort classification, RPC faults, and mapping cliff guard."""

import os
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

_APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from ros_stubs import install_ros_stubs  # noqa: E402

install_ros_stubs()


def _trip_cliff_on_auto(target, cmd: str, **_kw) -> str:
    if cmd == "#PING":
        return "#PONG"
    if cmd == "#AUTO ON":
        target.cliff_active = True
        return "#ACK AUTO_ON"
    return "OK"


class MissionPauseAndFaultPropagationTests(unittest.TestCase):
    def test_quick_edge_loop_resumes_paused_waypoint_and_marks_paused_failed(self):
        from web.mission_phases_helpers import run_quick_edge_loop_body
        from web.mission_stripes_helpers import q_loop_failed
        self.assertTrue(q_loop_failed("paused"))
        calls, resumed = [], []
        runner = SimpleNamespace(
            cancel_ev=threading.Event(),
            mgr=SimpleNamespace(get_live_state=lambda **_kw: {"status": {"engaged": True}}),
            _quick_edge_precheck=lambda *_a: "ok",
            resume_from_pause=lambda _rs, profile="edge": (resumed.append(profile), True)[1],
            _step_quick_edge_item=lambda _fl, wi, *_a: (calls.append(wi), ("paused" if len(calls) == 1 else "ok", wi + 1))[1],
        )
        self.assertEqual(run_quick_edge_loop_body(runner, [{"x": 0}, {"x": 1}], "Den", None, True, True, {}), "ok")
        self.assertEqual((calls, resumed), ([0, 0, 1], ["edge"]))
        runner.resume_from_pause = lambda *_a, **_kw: False
        calls.clear()
        self.assertEqual(run_quick_edge_loop_body(runner, [{"x": 0}], "Den", None, True, True, {}), "cancelled")

    def test_path_events_distinguish_concurrent_cancel_from_send_failure(self):
        import driver.path_events as pe_mod
        stops = []
        pe = pe_mod.PathEventsMixin()
        pe.engaged, pe.wheel_drops, pe.cliff_active = True, False, False
        pe.goal_cancel_ev = threading.Event()
        pe.motion_profile, pe._edge_hold_next_m = "edge", 0.25
        pe._stop_motion_for_cancel = lambda: stops.append("cancel")
        pe._stop_all_motion = lambda: stops.append("all")
        pe._send_line = lambda *_a: True
        pe._send_goal_path = lambda *_a: (pe.goal_cancel_ev.set(), False)[1]
        ps = {"yaw": 0.0, "has_yaw": False, "progress_anchor": (0, 0, 0, 0)}
        with patch.object(pe_mod, "GoalStatus", SimpleNamespace(STATUS_ABORTED=6, STATUS_CANCELED=5)):
            self.assertEqual(pe._send_or_abort_replan(ps, [(1.0, 0.0)], False, False, 1.0, 8.5), 5)
            pe.goal_cancel_ev.clear()
            self.assertEqual(pe._flush_edge_hold_and_send(ps, [(1.0, 0.0)], lambda: False), 5)
            pe.goal_cancel_ev.clear()
            self.assertEqual(pe._send_proactive_pts(ps, [(1.0, 0.0)], lambda: False), (5, True))
            pe.goal_cancel_ev.clear()
            pe._send_goal_path = lambda *_a: False
            self.assertEqual(pe._send_or_abort_replan(ps, [(1.0, 0.0)], False, False, 1.0, 8.5), 6)
        self.assertEqual(len(stops), 3)

    def test_vext_disconnect_abort_untagged_rpc_faults_and_stock_mapping_cliff(self):
        from driver.mapping_controller import MappingControllerMixin
        from web.mission_phase_helpers import disconnect_abort_reason
        from web.mission_phases import MissionPhasesMixin
        from web.mission_phases_helpers import corner_recovery_status
        from web.mission_stripes import MissionStripesMixin
        self.assertIsNotNone(disconnect_abort_reason((0.0, 0.0), {"ext_pwr": 0, "vext_v": 19.0}))
        rpc_err = {"success": False, "message": "Driver error"}
        self.assertEqual(corner_recovery_status(threading.Event(), rpc_err), "fault")
        rec = []
        mp = MissionPhasesMixin.__new__(MissionPhasesMixin)
        mp.cancel_ev = threading.Event()
        mp.mgr = SimpleNamespace(get_live_state=lambda: {"status": {"engaged": True}})
        mp._exec_corner_action = lambda *_a: rpc_err
        mp._recover_corner_action = lambda *_a: (rec.append(True), "fault")[1]
        self.assertEqual(mp._run_corner_action_with_recovery({}, "rotate", {}, "lbl", "Den"), "fault")
        self.assertEqual(rec, [True])
        ms = MissionStripesMixin.__new__(MissionStripesMixin)
        ms._skip_orphan_stripe_rotate = lambda *_a: False
        ms._keep_motors_after_rotate = lambda *_a: True
        ms._record_tracker_from_status = lambda *_a: None
        ms._post_rotate_stop_check = lambda *_a, **_kw: None
        ms._handle_stripe_rotate_fault = lambda *_a: (rec.append("stripe"), False)[1]
        ms.mgr = SimpleNamespace(call_driver=lambda *_a, **_kw: rpc_err, get_live_state=lambda **_kw: {"status": {}})
        self.assertFalse(ms._exec_stripe_rotate({"tracker": None}, {"idx": 0}, [{}], {"yaw": 0.0}, {}, "Den"))
        self.assertEqual(rec, [True, "stripe"])
        mc = MappingControllerMixin.__new__(MappingControllerMixin)
        mc.scan_ev, mc.wheel_drops, mc.cliff_active = threading.Event(), False, True
        mc._handshake_cmd = lambda *_a, **_kw: "#ACK PASSIVE_ON"
        mc._capture_dock_calib_on_start = lambda: None
        mc._send_line = lambda *_a: self.fail("must not send Clean House on cliff")
        with self.assertRaises(RuntimeError):
            mc._start_stock_mapping()

    def test_passive_hazard_reconnect_disconnect_status_and_driver_cancel(self):
        import driver.path_events as pe_mod
        from driver.mapping_controller import MappingControllerMixin
        from web.mission_phases_helpers import corner_recovery_status, quick_wp_call_status, step_quick_wp_checked
        from web.mission_stripes import MissionStripesMixin
        mc = MappingControllerMixin.__new__(MappingControllerMixin)
        mc.ctrl_lock, mc.rx_stop_ev, mc.scan_ev = threading.Lock(), threading.Event(), threading.Event()
        mc.wheel_drops, mc.cliff_active, mc.last_error, mc.passive_mapping = False, True, "", False
        mc._handshake_cmd = lambda *_a, **_kw: "#ACK PASSIVE_ON"
        mc._capture_dock_calib_on_start = lambda: None
        mc._send_line = lambda *_a: self.fail("must not send Clean House on cliff")
        with self.assertRaises(RuntimeError):
            mc._start_stock_mapping()
        self.assertFalse(mc.passive_mapping)
        self.assertFalse(mc._reconnect_passive_mapping_once())
        mc.cliff_active, mc.last_error = False, "Cliff hazard"
        self.assertFalse(mc._reconnect_passive_mapping_once())
        pe = pe_mod.PathEventsMixin()
        pe.engaged, pe.wheel_drops, pe.cliff_active, pe.goal_cancel_ev = False, False, False, threading.Event()
        pe.goal_cancel_ev.set()
        pe._stop_motion_for_cancel = lambda: None
        with patch.object(pe_mod, "GoalStatus", SimpleNamespace(STATUS_ABORTED=6, STATUS_CANCELED=5)):
            self.assertEqual(pe._send_fail_status(), 6)
            pe.engaged = True
            self.assertEqual(pe._send_fail_status(), 5)
        pause_ev = threading.Event(); pause_ev.set()
        r_p = SimpleNamespace(cancel_ev=threading.Event(), pause_ev=pause_ev, _step_quick_edge_item=lambda *_a: self.fail("must not step while paused"))
        self.assertEqual(step_quick_wp_checked(r_p, [], 0, "Den", None, True, True), ("paused", 0))
        self.assertEqual(quick_wp_call_status(threading.Event(), {"success": False, "status": "cancelled"}, pause_ev), "paused")
        drv_cxl = {"success": False, "status": "cancelled"}
        self.assertEqual(quick_wp_call_status(threading.Event(), drv_cxl), "fault")
        self.assertEqual(corner_recovery_status(threading.Event(), drv_cxl), "fault")
        rec = []
        ms = MissionStripesMixin.__new__(MissionStripesMixin)
        ms._skip_orphan_stripe_rotate = lambda *_a: False
        ms._keep_motors_after_rotate = lambda *_a: True
        ms._record_tracker_from_status = lambda *_a: None
        ms._post_rotate_stop_check = lambda *_a, **_kw: None
        ms._handle_stripe_rotate_fault = lambda *_a: (rec.append(True), False)[1]
        ms.mgr = SimpleNamespace(call_driver=lambda *_a, **_kw: drv_cxl, get_live_state=lambda **_kw: {"status": {}})
        self.assertFalse(ms._exec_stripe_rotate({"tracker": None}, {"idx": 0}, [{}], {"yaw": 0.0}, {}, "Den"))
        self.assertEqual(rec, [True])

    def test_corner_pause_and_resume_ordering_and_disconnect_block(self):
        from web.mission_helpers import MissionHelpersMixin
        from web.mission_phases import MissionPhasesMixin
        from web.mission_phases_helpers import _resume_paused_quick_step, quick_wp_call_status
        from web.mission_stripes_helpers import run_furn_corner_impl
        pause_ev, cancel_ev = threading.Event(), threading.Event()
        pause_ev.set()
        self.assertEqual(quick_wp_call_status(cancel_ev, {"success": False, "status": "fault"}, pause_ev), "fault")
        resumed, rec = [], []
        mp = MissionPhasesMixin.__new__(MissionPhasesMixin)
        mp.cancel_ev, mp.pause_ev = cancel_ev, pause_ev
        mp.mgr = SimpleNamespace(get_live_state=lambda: {"status": {"engaged": True}})
        mp.resume_from_pause = lambda _rs, profile="edge": (resumed.append(profile), True)[1]
        mp._exec_corner_action = lambda *_a: {"success": False, "status": "cancelled"}
        mp._recover_corner_action = lambda *_a: (rec.append(True), "fault")[1]
        self.assertEqual(mp._run_corner_action_with_recovery({}, "rotate", {}, "lbl", "Den"), "paused")
        pause_ev.clear()
        mp._exec_corner_action = lambda *_a: (pause_ev.set(), {"success": False, "status": "cancelled"})[1]
        self.assertEqual(mp._run_corner_action_with_recovery({}, "rotate", {}, "lbl", "Den"), "paused")
        pause_ev.clear()
        mp._exec_corner_action = lambda *_a: (pause_ev.set(), {"success": True})[1]
        self.assertEqual(mp._run_corner_action_with_recovery({}, "rotate", {}, "lbl", "Den"), "ok")
        mp._run_corner_action_with_recovery = lambda *_a, **_kw: "paused"
        self.assertEqual(mp._step_edge_corner_wp({}, "rotate", {}, 3, 5, "Den"), ("paused", 3, None, True))
        self.assertEqual(run_furn_corner_impl(mp, {}, {"action": "rotate"}, 2, "Den"), (2, True))
        self.assertEqual(rec, [])
        self.assertEqual(resumed, ["edge", "edge", "edge"])
        mh = MissionHelpersMixin.__new__(MissionHelpersMixin)
        mh.cancel_ev, mh.pause_ev, mh.mgr = cancel_ev, pause_ev, SimpleNamespace(latest_status={})
        self.assertTrue(mh._disconnect_blocked())
        r_pre = SimpleNamespace(mgr=SimpleNamespace(get_live_state=lambda **_kw: {"status": {"engaged": True}}), resume_from_pause=lambda *_a, **_kw: True, _quick_edge_precheck=lambda *_a: "fault")
        self.assertEqual(_resume_paused_quick_step(r_pre, {}, [{"x": 0}], "Den", 1), ("fault", 1))

    def test_hard_fault_beats_pause_in_corner_and_stripe_rotate(self):
        from web.mission_phases import MissionPhasesMixin
        from web.mission_stripes import MissionStripesMixin
        pause_ev, cancel_ev, rec = threading.Event(), threading.Event(), []
        pause_ev.set()
        mp = MissionPhasesMixin.__new__(MissionPhasesMixin)
        mp.cancel_ev, mp.pause_ev = cancel_ev, threading.Event()
        mp.mgr = SimpleNamespace(get_live_state=lambda: {"status": {"engaged": True, "cliff_active": True}})
        mp._exec_corner_action = lambda *_a: (mp.pause_ev.set(), {"success": True})[1]
        mp._recover_corner_action = lambda *_a: (rec.append("corner"), "fault")[1]
        self.assertEqual(mp._run_corner_action_with_recovery({}, "rotate", {}, "lbl", "Den"), "fault")
        ms = MissionStripesMixin.__new__(MissionStripesMixin)
        ms.cancel_ev, ms.pause_ev = cancel_ev, pause_ev
        ms._skip_orphan_stripe_rotate = lambda *_a: False
        ms._keep_motors_after_rotate = lambda *_a: True
        ms._record_tracker_from_status = lambda *_a: None
        ms._handle_stripe_rotate_fault = lambda *_a: (rec.append("stripe"), False)[1]
        ms.mgr = SimpleNamespace(
            call_driver=lambda *_a, **_kw: {"success": False, "status": "fault"},
            get_live_state=lambda **_kw: {"status": {"engaged": True}},
        )
        self.assertFalse(ms._exec_stripe_rotate({"tracker": None}, {"idx": 0}, [{}], {"yaw": 0.0}, {}, "Den"))
        self.assertEqual(rec, ["corner", "stripe"])

    def test_mapping_open_clears_stale_explorer_and_non_hazard_error(self):
        from driver.mapping_lifecycle_helpers import open_and_ping_mapping
        ctrl = SimpleNamespace(
            backend=None, rx_stop_ev=threading.Event(), auto_mode=True, passive_mapping=True, engaged=True,
            _frontier_explorer=SimpleNamespace(stop=lambda **_kw: None), last_error="stale err", wheel_drops=False, cliff_active=False,
            _open_bridge_socket=lambda _hot: object(), _handshake_cmd=lambda *_a, **_kw: "#PONG",
        )
        with patch("driver.mapping_lifecycle_helpers.start_rx_thread"):
            open_and_ping_mapping(ctrl, False)
        self.assertIsNone(ctrl._frontier_explorer)
        self.assertEqual(ctrl.last_error, "")
        ctrl.cliff_active, ctrl.last_error, ctrl._frontier_explorer = True, "Cliff hazard", SimpleNamespace(stop=lambda **_kw: None)
        with patch("driver.mapping_lifecycle_helpers.start_rx_thread"):
            open_and_ping_mapping(ctrl, False)
        self.assertIsNone(ctrl._frontier_explorer)
        self.assertEqual(ctrl.last_error, "Cliff hazard")

    def test_disconnect_returns_aborted_on_goal_and_bumper_paths(self):
        import driver.bumper_recovery as br_mod
        import driver.bumper_tap_actions as bta_mod
        import driver.path_follower as pf_mod
        gs = SimpleNamespace(STATUS_ABORTED=6, STATUS_CANCELED=5)
        pf = pf_mod.PathFollowerMixin.__new__(pf_mod.PathFollowerMixin)
        pf.goal_cancel_ev = threading.Event(); pf.goal_cancel_ev.set()
        pf._goal_hazard_blocked = lambda: False
        pf._goal_conn_ready = lambda: False
        br = br_mod.BumperRecoveryMixin.__new__(br_mod.BumperRecoveryMixin)
        br.wheel_drops, br.cliff_active, br.engaged = False, False, False
        br._send_line = lambda *_a: True
        bta = bta_mod.BumperTapActionsMixin.__new__(bta_mod.BumperTapActionsMixin)
        bta.wheel_drops, bta.cliff_active, bta.engaged = False, False, False
        bta.get_logger = lambda: MagicMock()
        bta._send_line = lambda *_a: True
        bta._grazing_backup_dist = lambda *_a: (0.0, False)
        bta._grazing_tag = lambda *_a: "[TEST]"
        bta._back_and_rotate = lambda *_a: None
        bta._exec_non_grazing_action = lambda *_a: (False, False, 0.0, 0.0)
        ctx = {"bmask": 2, "consec": 1, "front_min": 0.5, "lds_summary": "", "is_snag": False}
        with patch.object(pf_mod, "GoalStatus", gs), patch.object(br_mod, "GoalStatus", gs), patch("action_msgs.msg.GoalStatus", gs):
            self.assertEqual(pf._pre_send_goal_abort(), 6)
            self.assertEqual(br._abort_bumper_tap()[0], 6)
            self.assertEqual(bta._exec_grazing_nudge(ctx, 0.1, 0.0, lambda: True)[0], 6)
            self.assertEqual(bta._exec_non_grazing_recovery(ctx, lambda: True)[0], 6)

    def test_paused_statuses_skip_live_retry_preserve_furn_idx_and_avoid_double_reverse(self):
        from web.mission_phases import MissionPhasesMixin
        from web.mission_phases_helpers import edge_retry_status_needed, quick_wp_call_status, quick_wp_live_status
        from web.mission_replan_helpers import edge_retry_status_ok
        from web.mission_stripes_helpers import finish_furn_drive_impl, is_clean_stripe_done
        self.assertTrue(is_clean_stripe_done("paused"))
        self.assertFalse(edge_retry_status_ok({"x": 0}, "paused"))
        self.assertFalse(edge_retry_status_needed("paused", (0.0, 0.0)))
        pause_ev, cancel_ev, resumed = threading.Event(), threading.Event(), []
        pause_ev.set()
        self.assertEqual(quick_wp_call_status(cancel_ev, {"success": True}, pause_ev), "ok")
        r_live = SimpleNamespace(cancel_ev=cancel_ev, pause_ev=pause_ev, mgr=SimpleNamespace(get_live_state=lambda: {"status": {"engaged": False}}))
        self.assertEqual(quick_wp_live_status(r_live, {"success": False, "status": "cancelled"}), "fault")
        r_cliff = SimpleNamespace(cancel_ev=cancel_ev, pause_ev=pause_ev, mgr=SimpleNamespace(get_live_state=lambda: {"status": {"engaged": True, "cliff_active": True}}))
        self.assertEqual(quick_wp_live_status(r_cliff, {"success": False, "status": "cancelled"}), "fault")
        mp = MissionPhasesMixin.__new__(MissionPhasesMixin)
        mp.mgr = SimpleNamespace(get_live_state=lambda **_kw: {"status": {"engaged": True}})
        mp.resume_from_pause = lambda _rs, profile="edge": (resumed.append(profile), True)[1]
        mp._retry_edge_goal_live_map = lambda *_a, **_kw: self.fail("must not retry on pause")
        self.assertEqual(mp._finish_edge_goal_status({}, {}, "paused", 10.0, "Den", (0, 0), False), ("paused", True))
        self.assertEqual(resumed, ["edge"])
        mp._driver_drift_aborted = lambda st: st == "done:6"
        mp._chain_straight_drive_run = lambda *_a, **_kw: (0, None, True)
        mp._quick_drive_once = lambda *_a, **_kw: "done:6"
        self.assertEqual(mp._exec_quick_edge_drive([{"x": 0, "y": 0, "yaw": 0}], 0, "Den", None, True, True), ("fault", 1))
        self.assertEqual(finish_furn_drive_impl(mp, {}, [{"x": 0}], 2, 4, {"x": 0}, "paused", True, "Den"), (2, True))

    def test_furniture_commit_rejection_and_motor_enable_blocked_when_paused(self):
        from web.mission_helpers import MissionHelpersMixin
        from web.mission_stripes_helpers import try_commit_furniture_impl
        mgr_bad = SimpleNamespace(call_driver=lambda *_a, **_kw: {"success": False, "message": "err"}, get_logger=lambda: MagicMock())
        self.assertFalse(try_commit_furniture_impl(mgr_bad))
        calls = []
        mh = MissionHelpersMixin.__new__(MissionHelpersMixin)
        mh.cancel_ev, mh.pause_ev = threading.Event(), threading.Event()
        mh.mgr = SimpleNamespace(latest_status={}, call_driver=lambda *_a, **_kw: calls.append(True))
        mh._motors_desired_on, mh._motors_last_change_ts, mh._motor_zero_since = False, 0.0, 0.0
        mh._brush_wanted = lambda _b: True
        mh.pause_ev.set()
        mh._set_clean_motors(True, True, True, reason="edge", force=True)
        mh._motors_desired_on = True
        self.assertFalse(mh._rearm_needed({"vac_rpm": 0, "brush_rpm": 0}, True, True))
        mh.pause_ev.clear(); mh.cancel_ev.set()
        mh._set_clean_motors(True, True, True, reason="edge", force=True)
        self.assertFalse(mh._rearm_needed({"vac_rpm": 0, "brush_rpm": 0}, True, True))
        self.assertEqual(calls, [])

    def test_engage_and_manual_mapping_block_hazards_and_stop_explorer(self):
        from driver.driver_services import DriverServicesMixin
        from driver.mapping_lifecycle_helpers import open_and_ping_mapping, start_manual_mapping_impl
        stopped = []
        exp = SimpleNamespace(stop=lambda stop_rx=False: stopped.append(stop_rx))
        ctrl = SimpleNamespace(
            backend=None, rx_stop_ev=threading.Event(), auto_mode=True, passive_mapping=True, engaged=True,
            _frontier_explorer=exp, last_error="old", wheel_drops=False, cliff_active=False,
            _open_bridge_socket=lambda _hot: object(), _handshake_cmd=lambda *_a, **_kw: "#PONG",
        )
        with patch("driver.mapping_lifecycle_helpers.start_rx_thread"):
            open_and_ping_mapping(ctrl, False)
        self.assertEqual(stopped, [False])
        self.assertIsNone(ctrl._frontier_explorer)
        ctrl.cliff_active = True
        with self.assertRaises(RuntimeError):
            start_manual_mapping_impl(ctrl)
        ctrl.cliff_active, ctrl.wheel_drops = False, False
        ctrl._send_geom_config = lambda: None
        ctrl._handshake_cmd = lambda cmd, **kw: _trip_cliff_on_auto(ctrl, cmd, **kw)
        with self.assertRaises(RuntimeError):
            start_manual_mapping_impl(ctrl)
        self.assertFalse(ctrl.engaged)
        ds = DriverServicesMixin.__new__(DriverServicesMixin)
        ds._open_and_spawn_rx = lambda: None
        ds._read_charger_kv = ds._reset_engage_state = ds._send_geom_config = lambda: None
        ds._engage_settle_delay = lambda: 0.0
        ds.cliff_active = ds.wheel_drops = False
        ds._handshake_cmd = lambda cmd, **kw: _trip_cliff_on_auto(ds, cmd, **kw)
        with self.assertRaises(RuntimeError):
            ds._start_engage_handshake(None)

    def test_ros2_halt_bumper_wheels_stops_motors_and_wall_stop_rechecks_abort(self):
        import driver.bumper_recovery as br_mod
        from driver.bumper_tap_actions_helpers import halt_bumper_wheels
        off_calls = []
        be = SimpleNamespace(
            uses_nav2_controller=True, stop_wheels=lambda: off_calls.append("wheels"),
            set_vacuum=lambda v: off_calls.append(("vac", v)), set_brush=lambda v: off_calls.append(("brush", v)),
            set_side_brush=lambda v: off_calls.append(("side", v)),
        )
        owner = SimpleNamespace(backend=be, vacuum_on=True, brush_on=True, side_brush_on=True)
        halt_bumper_wheels(owner, wheel_drops=True)
        self.assertEqual(off_calls, ["wheels", ("vac", False), ("brush", False), ("side", False)])
        self.assertFalse(owner.vacuum_on or owner.brush_on or owner.side_brush_on)
        br = br_mod.BumperRecoveryMixin.__new__(br_mod.BumperRecoveryMixin)
        br._wait_fresh_scan = lambda **_kw: None
        br._reloc_or_wall_nudge_on_tap = lambda: False
        br._abort_bumper_tap = lambda: (6, None, False)
        checks = iter([False, True])
        br._build_bumper_ctx = lambda *_a, **_kw: {}
        self.assertEqual(br._handle_bumper_tap(0, 0, 0, None, False, 1, False, lambda: next(checks))[0], 6)

    def test_engage_digital_sensor_check_disengage_cliff_and_preset_guard(self):
        from driver.driver_services import DriverServicesMixin
        from driver.mapping_lifecycle_helpers import assert_digital_sensors_safe, run_engage_auto_handshake, start_manual_mapping_impl
        from driver.robot_backend import StandardRos2Backend
        ds = DriverServicesMixin.__new__(DriverServicesMixin)
        ds.ctrl_lock, ds.rx_stop_ev, ds._bumper_lock = threading.Lock(), threading.Event(), threading.Lock()
        ds.uart_fault_ev, ds.uart_dead_ev, ds.uart_recovered_ev = threading.Event(), threading.Event(), threading.Event()
        ds._bumper_hits, ds.sock, ds._last_telem_ts, ds.wheel_drops, ds.cliff_active = [], None, 0.0, True, True
        ds.last_error, ds._accumulate_slam_odom_before_reset = "Wheel drop", lambda **_kw: None
        ds._reset_engage_state()
        self.assertTrue(ds.wheel_drops)
        self.assertEqual(ds.last_error, "Wheel drop")
        ds.wheel_drops = False
        ds._close_sock_quiet = ds.ha_switch = lambda *_a: None
        ds.cancel_active_goal = lambda: None
        res = SimpleNamespace(success=False, message="")
        ds.srv_disengage(None, res)
        self.assertTrue(ds.cliff_active)
        be_drv = SimpleNamespace(engaged=True, auto_mode=True, vacuum_on=True, brush_on=True, side_brush_on=True, cliff_active=True, cancel_active_goal=lambda: None, pub_cmd_vel=None)
        StandardRos2Backend(be_drv).disengage()
        self.assertTrue(be_drv.cliff_active)
        sent = []
        ds.engaged, ds.auto_mode, ds.vacuum_on, ds.brush_on, ds._send_line = True, True, True, True, lambda c: sent.append(c)
        ds._apply_live_preset(90, 1500)
        self.assertEqual(sent, [])
        ds.cliff_active, ds.wheel_drops = False, False
        ds._parse_kv = lambda _r: {}
        ds._handshake_cmd = lambda *_a, **_kw: ""
        with self.assertRaises(RuntimeError):
            assert_digital_sensors_safe(ds, "Engage")
        ds._read_charger_kv = ds._send_geom_config = lambda: None
        ds._engage_settle_delay = lambda: 0.0
        ds._parse_kv = lambda _r: {"SNSR_LEFT_WHEEL_EXTENDED": "0", "SNSR_RIGHT_WHEEL_EXTENDED": "0"}
        ds._handshake_cmd = lambda cmd, **kw: _trip_cliff_on_auto(ds, cmd, **kw)
        ds._engage_handshake_active = True
        with self.assertRaises(RuntimeError):
            run_engage_auto_handshake(ds)
        self.assertFalse(ds._engage_handshake_active)
        mc = SimpleNamespace(
            cliff_active=False, wheel_drops=False, engaged=False, auto_mode=False, _parse_kv=ds._parse_kv,
            _send_geom_config=lambda: None, _handshake_cmd=lambda cmd, **_kw: "#ACK AUTO_ON" if cmd == "#AUTO ON" else "OK",
            scan_ev=threading.Event(), _capture_dock_calib_on_start=lambda: setattr(mc, "cliff_active", True),
            rx_thread=object(), is_slam_active=lambda: True,
        )
        with patch("driver.mapping_lifecycle_helpers.time.sleep", return_value=None), self.assertRaises(RuntimeError):
            start_manual_mapping_impl(mc)
        self.assertFalse(mc.engaged or mc.auto_mode)

    def test_remap_undocked_error_dock_reengage_error_step_dedup_and_motor_guards(self):
        from web.mission_helpers import MissionHelpersMixin
        from web.mission_phases_helpers import _runner_live_status, count_step_once
        from web.mission_stripes_helpers import ensure_dock_engaged_impl, finalize_remap_undocked_save
        rs = {"final_state": "done", "final_msg": "ok"}
        mgr_s = SimpleNamespace(save_mapping=lambda: {"success": False, "message": "disk full"})
        finalize_remap_undocked_save(mgr_s, rs, "dock skipped")
        self.assertEqual(rs["final_state"], "error")
        self.assertTrue(rs["preserve_remap_stack"])
        mgr_d = SimpleNamespace(get_live_state=lambda force=False: {"status": {"engaged": False}}, latest_status={"engaged": False}, capture_snapshot=lambda: {"s": 1})
        r_d = SimpleNamespace(mgr=mgr_d, _ensure_engaged=lambda **_kw: False)
        rs_nr = {"remap_mode": False, "final_state": "done", "final_msg": "ok"}
        self.assertFalse(ensure_dock_engaged_impl(r_d, rs_nr, lambda *_a, **_kw: None))
        self.assertEqual(rs_nr["final_state"], "error")
        seen_force = []
        r_f = SimpleNamespace(mgr=SimpleNamespace(get_live_state=lambda force=False: (seen_force.append(force), {"status": {"engaged": True}})[1]))
        _runner_live_status(r_f)
        self.assertEqual(seen_force, [True])
        rs_cnt = {"step_done": 0}
        self.assertTrue(count_step_once(rs_cnt, ("Den", "edge", 1, 2), 1))
        self.assertFalse(count_step_once(rs_cnt, ("Den", "edge", 1, 2), 1))
        self.assertEqual(rs_cnt["step_done"], 1)
        mh = MissionHelpersMixin.__new__(MissionHelpersMixin)
        mh.cancel_ev, mh.pause_ev, mh._brush_guard = threading.Event(), threading.Event(), None
        mh._motors_desired_on, mh._motors_last_change_ts, mh._motor_zero_since = True, 0.0, 0.0
        mh._brush_wanted = lambda _b: True
        mh.mgr = SimpleNamespace(latest_status={}, get_live_state=lambda **_kw: {"status": {"vac_rpm": 0, "brush_rpm": 0}}, call_driver=lambda *_a, **_kw: {"success": False})
        self.assertFalse(mh._rearm_needed({"cliff_active": True, "vac_rpm": 0, "brush_rpm": 0}, True, True))
        mh._motors_desired_on = False
        mh._motors_turn_on(True, True, "start", True, 1.0)
        self.assertFalse(mh._motors_desired_on)

    def test_quick_loop_stops_on_recharge_abort_and_corner_recovery_pause(self):
        from web.mission_phases_helpers import _quick_loop_stop, _resume_paused_quick_step, recover_corner_action_impl
        self.assertTrue(_quick_loop_stop("partial_low_batt"))
        self.assertTrue(_quick_loop_stop("error"))
        seen_fl = []
        r_fl = SimpleNamespace(mgr=SimpleNamespace(get_live_state=lambda **_kw: {"status": {"engaged": True}}), resume_from_pause=lambda *_a, **_kw: True, _quick_edge_precheck=lambda _rs, fl, _z: (seen_fl.append(fl), "ok")[1])
        self.assertEqual(_resume_paused_quick_step(r_fl, {}, [{"x": 0}, {"x": 1}], "Den", 1), ("ok", 1))
        self.assertEqual(seen_fl, [[{"x": 1}]])
        pause_ev, cancel_ev, resumed = threading.Event(), threading.Event(), []
        pause_ev.set()
        mp = SimpleNamespace(
            cancel_ev=cancel_ev, pause_ev=pause_ev,
            mgr=SimpleNamespace(get_live_state=lambda **_kw: {"status": {"engaged": True}}),
            resume_from_pause=lambda _rs, profile="edge": (resumed.append(profile), True)[1],
            _recover_disconnect=lambda *_a, **_kw: False,
            _exec_corner_action=lambda *_a: {"success": False, "status": "cancelled"},
        )
        rs = {"vacuum": True, "brush": True}
        self.assertEqual(recover_corner_action_impl(mp, rs, "rotate", {}, "lbl", "edge"), "paused")
        mp._recover_disconnect = lambda *_a, **_kw: True
        self.assertEqual(recover_corner_action_impl(mp, rs, "rotate", {}, "lbl", "edge"), "paused")
        mp.mgr = SimpleNamespace(get_live_state=lambda **_kw: {"status": {"engaged": True, "cliff_active": True}})
        self.assertEqual(recover_corner_action_impl(mp, rs, "rotate", {}, "lbl", "edge"), "fault")
        self.assertEqual(resumed, ["edge", "edge"])

    def test_clean_motor_atomicity_rollback_and_non_remap_skipped_dock_fault(self):
        from web.mission_eco import ensure_clean_motors_ok
        from web.mission_stripes_helpers import finalize_skipped_dock_impl
        calls, force_seen = [], []
        mgr_vac_fail = SimpleNamespace(
            get_live_state=lambda force=False: (force_seen.append(force), {"status": {"vac_rpm": 0}})[1],
            call_driver=lambda _m, path, **_kw: (calls.append(path), {"success": False})[1],
        )
        r_vf = SimpleNamespace(mgr=mgr_vac_fail, _ensure_brush_motor=lambda *_a, **_kw: (calls.append("brush"), True)[1])
        self.assertFalse(ensure_clean_motors_ok(r_vf, True, True, force=True))
        self.assertEqual(calls, ["/internal/vacuum_on"])
        self.assertEqual(force_seen, [True])
        calls.clear()
        mgr_br_fail = SimpleNamespace(
            get_live_state=lambda force=False: {"status": {"vac_rpm": 0}},
            call_driver=lambda _m, path, **_kw: (calls.append(path), {"success": True})[1],
        )
        r_bf = SimpleNamespace(mgr=mgr_br_fail, _ensure_brush_motor=lambda *_a, **_kw: False)
        self.assertFalse(ensure_clean_motors_ok(r_bf, True, True, force=True))
        self.assertEqual(calls, ["/internal/vacuum_on", "/internal/vacuum_off"])
        r_sd = SimpleNamespace(cancel_ev=threading.Event(), mgr=SimpleNamespace(capture_snapshot=lambda: {"s": 1}))
        rs_sd = {"remap_mode": False, "dock_after": True, "final_state": "done", "final_msg": "Clean completed"}
        finalize_skipped_dock_impl(r_sd, rs_sd, wd=False, cliff=True)
        self.assertEqual(rs_sd["final_state"], "fault")
        self.assertIn("cliff hazard prevented docking", rs_sd["final_msg"])
