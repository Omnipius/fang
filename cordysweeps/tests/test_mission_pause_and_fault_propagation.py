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
