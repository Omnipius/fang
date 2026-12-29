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


class MissionPauseAndFaultPropagationTests(unittest.TestCase):
    def test_quick_edge_loop_resumes_paused_waypoint_and_marks_paused_failed(self):
        from web.mission_phases_helpers import run_quick_edge_loop_body
        from web.mission_stripes_helpers import q_loop_failed
        self.assertTrue(q_loop_failed("paused"))
        calls, resumed = [], []
        runner = SimpleNamespace(
            cancel_ev=threading.Event(),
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
        ms._post_rotate_stop_check = lambda *_a: None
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
        ms._post_rotate_stop_check = lambda *_a: None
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
        r_pre = SimpleNamespace(resume_from_pause=lambda *_a, **_kw: True, _quick_edge_precheck=lambda *_a: "fault")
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
            _frontier_explorer=object(), last_error="stale err", wheel_drops=False, cliff_active=False,
            _open_bridge_socket=lambda _hot: object(), _handshake_cmd=lambda *_a, **_kw: "#PONG",
        )
        with patch("driver.mapping_lifecycle_helpers.start_rx_thread"):
            open_and_ping_mapping(ctrl, False)
        self.assertIsNone(ctrl._frontier_explorer)
        self.assertEqual(ctrl.last_error, "")
        ctrl.cliff_active, ctrl.last_error, ctrl._frontier_explorer = True, "Cliff hazard", object()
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
