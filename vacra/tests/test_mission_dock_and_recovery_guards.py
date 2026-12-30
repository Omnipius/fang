# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for final dock cancellation, floor error resets, recovery guards, and stale state snapshots."""

import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from web.mission_phases import MissionPhasesMixin
from web.mission_phases_helpers import (
    _corner_pause_only_blocked, abort_or_pause_recovery_fail, edge_retry_status_needed,
    entry_fault_terminal_status, finish_edge_goal_status_impl,
)
from web.mission_stripes import MissionStripesMixin
from web.mission_stripes_helpers import (
    _ensure_furn_engaged, ensure_dock_engaged_impl, ensure_stripe_engaged_impl,
    handle_stripe_fault_impl, handle_stripe_rotate_fault_impl,
)
from web.routes_floors import (
    _reset_floor_overlays, _restore_mgr_floor, _snapshot_mgr_floor,
)


def _abort_stub(rs: dict):
    def _abort(_rs, st, msg, capture_snap=False):
        rs["final_state"], rs["final_msg"] = st, msg
        if capture_snap:
            rs["fault_snapshot"] = {"snap": True}
        return False
    return _abort


def _make_recovery_runner(latest_status=None, live_raw=None, paused=False, cancelled=False, resume_ok=True):
    pause_ev, cancel_ev = threading.Event(), threading.Event()
    if paused:
        pause_ev.set()
    if cancelled:
        cancel_ev.set()
    st_dict = latest_status if latest_status is not None else {"engaged": True}
    raw = live_raw if live_raw is not None else {"status": {"engaged": True}}
    mgr = SimpleNamespace(
        latest_status=st_dict,
        capture_snapshot=lambda: {"cap": 1},
        get_live_state=lambda **_kw: raw,
        disengage=MagicMock(),
        is_running=lambda: True,
        call_driver=MagicMock(return_value={"success": True}),
        checkpoint_mapping=MagicMock(),
        get_logger=lambda: MagicMock(),
    )
    rs = {"vacuum": True, "brush": True, "final_state": "done", "final_msg": "Done"}
    r = SimpleNamespace(
        mgr=mgr, pause_ev=pause_ev, cancel_ev=cancel_ev,
        _abort=_abort_stub(rs),
        _recover_disconnect=lambda *_a, **_kw: False,
        _ensure_engaged=lambda **_kw: False,
        resume_from_pause=lambda *_a, **_kw: resume_ok,
    )
    return r, rs


class MissionDockAndRecoveryGuardsTests(unittest.TestCase):
    def test_cancel_during_final_dock_does_not_latch_dock_failed_or_auto_save(self):
        r, rs = _make_recovery_runner(latest_status={"engaged": False}, live_raw={"status": {"engaged": False}}, cancelled=True)
        rs.update({"remap_mode": True, "remap_auto_save": True, "entered_any_zone": True})
        r.mgr.save_mapping = MagicMock()
        r._finalize_remap_save = MagicMock()
        self.assertFalse(ensure_dock_engaged_impl(r, rs, r._finalize_remap_save))
        self.assertEqual(rs["final_state"], "cancelled")
        self.assertTrue(rs.get("preserve_remap_stack"))
        r.mgr.save_mapping.assert_not_called()
        r.mgr.checkpoint_mapping.assert_called_once()
        r._finalize_remap_save.assert_not_called()

        r2, rs2 = _make_recovery_runner(cancelled=True)
        r2.mgr.latest_status = {"engaged": False}
        ms = MissionStripesMixin.__new__(MissionStripesMixin)
        ms.mgr, ms.cancel_ev = r2.mgr, r2.cancel_ev
        ms._finalize_remap_save = MagicMock()
        ms._finish_dock_outcome(rs2, {"success": False, "message": "cancelled"})
        self.assertEqual(rs2["final_state"], "cancelled")
        r2.mgr.disengage.assert_called_once()

    def test_cancel_with_active_hazard_during_final_dock_records_error(self):
        r, rs = _make_recovery_runner(latest_status={"engaged": False, "cliff_active": True}, cancelled=True)
        rs["remap_mode"] = False
        ms = MissionStripesMixin.__new__(MissionStripesMixin)
        ms.mgr, ms.cancel_ev = r.mgr, r.cancel_ev
        ms._finalize_remap_save = MagicMock()
        ms._finish_dock_outcome(rs, {"success": False, "message": "cliff"})
        self.assertEqual(rs["final_state"], "error")
        self.assertIn("dock failed", rs["final_msg"].lower())

    def test_floor_switch_resets_and_restores_error_and_mission_state(self):
        mgr = SimpleNamespace(
            preview_gen=1, last_preview={}, error_state={"code": "CLIFF"}, last_amcl=[0.0, 0.0, 0.0],
            has_known_pose=True, _last_pose_save_ts=2.0, _last_saved_pose=[0.0, 0.0, 0.0],
            _dock_snap_ext_pwr=1, _state_cache_val={"a": 1}, _state_cache_ts=4.0,
            latest_status={}, zones_mgr=None, zones_version=0, keepout_sync_ok=True,
            keepout_sync_msg="", _keepout_sync_local_err=False,
            stack_mode="error", nav_state="error", last_motion_summary={"stops": 3},
            is_running=lambda: False,
        )
        mission = SimpleNamespace(
            active_tracker=object(), completed_zones={"z1"}, active_zones=["z1"],
            active_zone_id="z1", active_phase="edge", wp_index=2, wp_total=5,
            state="fault", message="Cliff tripped",
        )
        snap = _snapshot_mgr_floor(mgr, mission)
        _reset_floor_overlays(mgr, mission=mission, bump_zones=False)
        self.assertEqual((mgr.stack_mode, mgr.nav_state, mgr.last_motion_summary), ("standby", "standby", None))
        self.assertEqual((mission.state, mission.message), ("idle", "Idle"))
        _restore_mgr_floor(mgr, snap, mission=mission)
        self.assertEqual((mgr.stack_mode, mgr.nav_state, mgr.last_motion_summary), ("error", "error", {"stops": 3}))
        self.assertEqual((mission.state, mission.message), ("fault", "Cliff tripped"))
        _restore_mgr_floor(mgr, snap[:14], mission=None)
        self.assertIsNone(mgr._dock_snap_ext_pwr)

    def test_recovery_handlers_honor_cancel_pause_and_hazard_priority(self):
        r_p, rs_p = _make_recovery_runner(paused=True)
        self.assertEqual(abort_or_pause_recovery_fail(r_p, rs_p, "edge", "cancel", "fault"), "paused")
        self.assertTrue(handle_stripe_rotate_fault_impl(r_p, rs_p, {"rec_tries": 0, "idx": 0}, "Den"))
        self.assertTrue(handle_stripe_fault_impl(r_p, rs_p, {"rec_tries": 0, "idx": 0}, "Den"))
        self.assertTrue(ensure_stripe_engaged_impl(r_p, rs_p, {"engaged": False}, 0, "Den"))
        self.assertTrue(_ensure_furn_engaged(r_p, rs_p, {"engaged": False}, False, "Den")[2])

        r_c, rs_c = _make_recovery_runner(cancelled=True)
        self.assertEqual(abort_or_pause_recovery_fail(r_c, rs_c, "edge", "cancel", "fault"), "cancelled")
        self.assertEqual(entry_fault_terminal_status(r_c, "fault"), "cancelled")
        r_p2, _rs_p2 = _make_recovery_runner(paused=True)
        self.assertEqual(entry_fault_terminal_status(r_p2, "fault"), "paused")

        r_h, rs_h = _make_recovery_runner(latest_status={"engaged": False, "cliff_active": True}, paused=True)
        self.assertEqual(abort_or_pause_recovery_fail(r_h, rs_h, "edge", "cancel", "fault"), "fault")
        self.assertEqual(entry_fault_terminal_status(r_h, "fault"), "fault")

    def test_phase_engage_and_edge_fault_helpers_respect_cancel_and_pause(self):
        r_p, rs_p = _make_recovery_runner(paused=True)
        mp = MissionPhasesMixin.__new__(MissionPhasesMixin)
        mp.mgr, mp.pause_ev, mp.cancel_ev = r_p.mgr, r_p.pause_ev, r_p.cancel_ev
        mp._abort, mp._ensure_engaged, mp._recover_disconnect = r_p._abort, r_p._ensure_engaged, r_p._recover_disconnect
        mp.resume_from_pause = r_p.resume_from_pause
        self.assertTrue(mp._ensure_pre_zone_engaged(rs_p, {"engaged": False}, "Hall"))
        self.assertTrue(mp._retry_edge_fault(rs_p, 0, "Hall edge", "edging Hall"))

        r_c, rs_c = _make_recovery_runner(cancelled=True)
        mp.mgr, mp.pause_ev, mp.cancel_ev, mp._abort = r_c.mgr, r_c.pause_ev, r_c.cancel_ev, r_c._abort
        self.assertFalse(mp._ensure_pre_zone_engaged(rs_c, {"engaged": False}, "Hall"))
        self.assertEqual(rs_c["final_state"], "cancelled")
        self.assertFalse(mp._retry_edge_fault(rs_c, 0, "Hall edge", "edging Hall"))
        self.assertEqual(rs_c["final_state"], "cancelled")

    def test_edge_retry_and_finish_do_not_swallow_terminal_statuses(self):
        self.assertFalse(edge_retry_status_needed("fault", (0.0, 0.0)))
        self.assertFalse(edge_retry_status_needed("cancelled", (0.0, 0.0)))
        r, rs = _make_recovery_runner()
        r._retry_edge_goal_live_map = MagicMock(return_value=("done:4", True))
        self.assertEqual(finish_edge_goal_status_impl(r, rs, {"x": 1.0, "y": 0.0}, "fault", 30.0, "Den edge", (0.0, 0.0), False), ("fault", False))
        self.assertEqual(rs["final_state"], "fault")
        r._retry_edge_goal_live_map.assert_not_called()

        mp = MissionPhasesMixin.__new__(MissionPhasesMixin)
        mp.mgr, mp._abort = r.mgr, _abort_stub(rs)
        mp._edge_wp_retry_covered = MagicMock(return_value=True)
        self.assertEqual(mp._retry_edge_goal_live_map(rs, {"x": 1.0, "y": 0.0}, "cancelled", 30.0, "Den edge"), ("cancelled", False))
        self.assertEqual(rs["final_state"], "cancelled")
        mp._edge_wp_retry_covered.assert_not_called()

    def test_stale_or_missing_engaged_live_state_blocks_pause_only_check(self):
        from web.nav2_manager import Nav2Manager
        mgr = Nav2Manager.__new__(Nav2Manager)
        mgr._state_lock = threading.Lock()
        mgr.latest_status, mgr.latest_scan, mgr.nav_state = {"engaged": True}, [], "navigating"
        mgr.keepout_sync_ok, mgr.keepout_sync_msg = True, ""
        mgr._state_cache_val, mgr._state_cache_ts = None, 0.0
        mgr.is_running = lambda: True
        mgr._refresh_state_from_driver = MagicMock(side_effect=OSError("timeout"))
        snap = mgr.get_live_state(force=True)
        self.assertTrue(snap.get("stale"))

        r_stale, _ = _make_recovery_runner(live_raw={"status": {"engaged": True}, "stale": True}, paused=True)
        self.assertFalse(_corner_pause_only_blocked(r_stale))
        r_miss, _ = _make_recovery_runner(live_raw={"status": {}}, paused=True)
        self.assertFalse(_corner_pause_only_blocked(r_miss))
        r_ok, _ = _make_recovery_runner(live_raw={"status": {"engaged": True}}, paused=True)
        self.assertTrue(_corner_pause_only_blocked(r_ok))

    def test_final_dock_cancel_checks_live_hazard_stale_and_result_message(self):
        from web.mission_stripes_helpers import dock_cancelled_without_hazard
        r_hz, _ = _make_recovery_runner(latest_status={"engaged": False}, live_raw={"status": {"engaged": False, "cliff_active": True}}, cancelled=True)
        self.assertFalse(dock_cancelled_without_hazard(r_hz, {"success": False, "message": "cancelled"}))
        r_st, _ = _make_recovery_runner(latest_status={"engaged": False}, live_raw={"status": {"engaged": False}, "stale": True}, cancelled=True)
        self.assertFalse(dock_cancelled_without_hazard(r_st, {"success": False, "message": "cancelled"}))
        r_msg, _ = _make_recovery_runner(latest_status={"engaged": False}, live_raw={"status": {"engaged": False}}, cancelled=True)
        self.assertFalse(dock_cancelled_without_hazard(r_msg, {"success": False, "message": "Cliff hazard active"}))
        self.assertTrue(dock_cancelled_without_hazard(r_msg, {"success": False, "message": "cancelled"}))

    def test_floor_rollback_guards_stopped_stack_and_clears_diag_only_on_success(self):
        from web.routes_floors import _activate_floor_locked, _restore_mgr_error_fields
        import web.routes_floors as rf
        mgr = SimpleNamespace(stack_mode="standby", nav_state="standby", last_motion_summary=None, is_running=lambda: False)
        snap_nav = (None,) * 15 + ("nav", "idle", {"stops": 1})
        _restore_mgr_error_fields(mgr, snap_nav)
        self.assertEqual((mgr.stack_mode, mgr.nav_state, mgr.last_motion_summary), ("standby", "standby", {"stops": 1}))
        mgr.diag = MagicMock()
        orig_act, orig_rel, orig_pre, orig_stop = rf.activate_floor, rf._reload_mgr_for_floor, rf._precheck_floor_switch, rf._stop_stack_if_running
        try:
            rf._precheck_floor_switch = lambda *_a: ("f1", None)
            rf._stop_stack_if_running = lambda *_a: True
            rf.activate_floor = lambda fid: {"active_floor": fid}
            rf._reload_mgr_for_floor = lambda *_a, **_kw: (_ for _ in ()).throw(OSError("boom"))
            mgr.latest_status, mgr.zones_mgr, mgr.meta = {}, None, {}
            mgr.last_amcl, mgr.has_known_pose, mgr.last_preview = [0.0, 0.0, 0.0], False, {}
            mgr._last_pose_save_ts, mgr._last_saved_pose, mgr.zones_version = 0.0, None, 0
            mgr.error_state, mgr.keepout_sync_ok, mgr.keepout_sync_msg, mgr._keepout_sync_local_err = {"code": "E1"}, True, "", False
            mgr._dock_snap_ext_pwr = None
            self.assertEqual(_activate_floor_locked(mgr, None, "f2")[1], 500)
            mgr.diag.clear_error.assert_not_called()
            rf._reload_mgr_for_floor = lambda *_a, **_kw: {"ok": True}
            self.assertEqual(_activate_floor_locked(mgr, None, "f2")[1], 200)
            mgr.diag.clear_error.assert_called_once()
        finally:
            rf.activate_floor, rf._reload_mgr_for_floor, rf._precheck_floor_switch, rf._stop_stack_if_running = orig_act, orig_rel, orig_pre, orig_stop

    def test_recovery_hazard_refreshes_live_and_post_resume_rechecks_engaged(self):
        from web.mission_phases_helpers import _recovery_hazard_active, can_restore_after_pause, ensure_edge_engaged_impl
        from web.mission_runner import CleanMissionRunner
        r_live, rs_live = _make_recovery_runner(latest_status={"engaged": True}, live_raw={"status": {"engaged": True, "cliff_active": True}}, cancelled=True)
        self.assertTrue(_recovery_hazard_active(r_live))
        self.assertEqual(abort_or_pause_recovery_fail(r_live, rs_live, "edge", "c", "f"), "fault")
        r_stale, _ = _make_recovery_runner(latest_status={"engaged": True}, live_raw={"status": {"engaged": True}, "stale": True}, cancelled=True)
        self.assertTrue(_recovery_hazard_active(r_stale))
        self.assertFalse(can_restore_after_pause(r_stale))
        calls = [({"status": {"engaged": True}},), ({"status": {"engaged": False, "cliff_active": True}},)]
        idx = [0]
        r_p, rs_p = _make_recovery_runner(paused=True)
        r_p.mgr.get_live_state = lambda **_kw: calls[min(idx[0], 1)][0] if not (idx.__setitem__(0, idx[0] + 1)) else None
        self.assertEqual(ensure_edge_engaged_impl(r_p, rs_p, {"engaged": False}, "Den"), (None, False))
        self.assertEqual(rs_p["final_state"], "fault")
        runner = CleanMissionRunner.__new__(CleanMissionRunner)
        runner.mgr, runner._motors_desired_on = r_stale.mgr, True
        runner._set_clean_motors = MagicMock()
        runner._restore_after_pause({"vacuum": True, "brush": True}, profile="edge")
        runner._set_clean_motors.assert_not_called()

    def test_post_resume_verification_on_entry_edge_and_stripe_paths(self):
        from web.mission_phases_helpers import _paused_non_fault, can_restore_after_pause, enter_first_candidate
        from web.mission_stripes_helpers import _dock_result_has_hazard
        for msg in ("Wheel extended (pickup/drop) active", "MOTOR_INTERLOCK tripped", "WATCHDOG timeout"):
            self.assertTrue(_dock_result_has_hazard({"message": msg}))
        r_miss, _ = _make_recovery_runner(live_raw={"status": {}, "stale": False}, paused=True)
        self.assertFalse(can_restore_after_pause(r_miss))
        r_dis, rs_dis = _make_recovery_runner(live_raw={"status": {"engaged": False}}, paused=True)
        self.assertEqual(_paused_non_fault(r_dis, rs_dis, "edging Den"), (False, False))
        self.assertEqual(rs_dis["final_state"], "fault")
        self.assertFalse(handle_stripe_rotate_fault_impl(r_dis, rs_dis, {"rec_tries": 0, "idx": 0}, "Den"))
        self.assertEqual(rs_dis["final_state"], "fault")
        self.assertFalse(handle_stripe_fault_impl(r_dis, rs_dis, {"rec_tries": 0, "idx": 0}, "Den"))
        self.assertEqual(rs_dis["final_state"], "fault")
        mp = MissionPhasesMixin.__new__(MissionPhasesMixin)
        mp.mgr, mp.pause_ev, mp.cancel_ev, mp._abort = r_dis.mgr, r_dis.pause_ev, r_dis.cancel_ev, r_dis._abort
        mp.resume_from_pause = r_dis.resume_from_pause
        mp._recover_disconnect = r_dis._recover_disconnect
        self.assertFalse(mp._retry_edge_fault(rs_dis, 0, "Den edge", "edging Den"))
        self.assertEqual(rs_dis["final_state"], "fault")
        cands_seen = []
        mp._try_enter_candidate = lambda _rs, wp, *_a, **_kw: (cands_seen.append(wp["x"]), "paused")[1]
        self.assertEqual(enter_first_candidate(mp, rs_dis, [{"x": 1}, {"x": 2}], [0, 1], "Den", "edge", 1), (None, False))
        self.assertEqual(cands_seen, [1])
        self.assertEqual(rs_dis["final_state"], "fault")

    def test_can_final_dock_ros2_service_and_fail_closed_hard_fault_checks(self):
        from unittest.mock import patch
        from web.mission_phase_helpers import can_final_dock
        from web.mission_phases_helpers import _corner_hard_fault, _corner_pause_outcome, _quick_live_hard_fault, _resume_paused_quick_step, paused_edge_goal_res
        from web.mission_stripes_helpers import handle_stripe_pause_impl, stripe_rotate_hard_fault
        mgr_ros = SimpleNamespace(robot_backend="ros2_cmd_vel", _robot_target_synced=True)
        rs_dock = {"final_state": "done", "dock_after": True}
        with patch("robot_tuning_env.active_robot_backend_state", return_value=("ros2_cmd_vel", "")):
            with patch("driver.robot_backend_ros2.ros2_dock_service_configured", return_value=True):
                self.assertTrue(can_final_dock(rs_dock, False, False, mgr=mgr_ros))
            with patch("driver.robot_backend_ros2.ros2_dock_service_configured", return_value=False):
                self.assertFalse(can_final_dock(rs_dock, False, False, mgr=mgr_ros))
        r_stale, rs_s = _make_recovery_runner(live_raw={"status": {"engaged": True}, "stale": True}, paused=True)
        self.assertTrue(_quick_live_hard_fault(r_stale))
        self.assertTrue(_corner_hard_fault({"success": True}, {"engaged": True}, is_stale=True))
        self.assertTrue(_corner_hard_fault({"success": True}, {}))
        self.assertTrue(stripe_rotate_hard_fault({"success": True}, {}, is_stale=False))
        self.assertTrue(stripe_rotate_hard_fault({"success": True}, {"engaged": True}, is_stale=True))
        self.assertEqual(_corner_pause_outcome(r_stale, rs_s, "edge", retry_on_resume=False), "fault")
        self.assertEqual(paused_edge_goal_res(r_stale, rs_s, "Den edge"), ("fault", False))
        self.assertEqual(_resume_paused_quick_step(r_stale, rs_s, [{"x": 0}], "Den", 0), ("fault", 0))
        self.assertFalse(handle_stripe_pause_impl(r_stale, rs_s, "Den"))

    def test_ensure_dock_engaged_rejects_stale_and_furniture_replan_scales_clearance(self):
        from web.mission_replan import MissionReplanMixin
        r_st, rs_st = _make_recovery_runner(latest_status={"engaged": False}, live_raw={"status": {"engaged": True}, "stale": True})
        r_st._ensure_engaged = MagicMock()
        r_st._finalize_remap_save = MagicMock()
        self.assertFalse(ensure_dock_engaged_impl(r_st, rs_st, r_st._finalize_remap_save))
        r_st._ensure_engaged.assert_called_once()
        seen_clr = []
        ms = MissionStripesMixin.__new__(MissionStripesMixin)
        ms._stripe_replan_due = lambda *_a: True
        ms._fl_replan_needed = lambda *_a: "sig"
        ms._scaled_wp_clearance = lambda _p, extra, floor_m: max(floor_m, 0.25 + extra)
        ms._eval_replan_trigger = lambda _g, _ce, _p, _wps, clr, *_a: (seen_clr.append(clr), (None, None))[1]
        ms._fl_replan_blocked_xy({"zone_plans": [{}], "tracker": None}, {"guard": MagicMock()}, [{"x": 0.0, "y": 0.0}], 0, {"live_env_version": 2, "amcl": [0.0, 0.0, 0.0]}, 0, [])
        self.assertGreater(seen_clr[0], 0.10)
        mr_clr = []
        mr = MissionReplanMixin.__new__(MissionReplanMixin)
        mr._replan_single_zone = lambda *_a: {"stripe_waypoints": [{"x": 0.0, "y": 0.0}]}
        mr._collect_replan_floops = lambda *_a, **_kw: []
        mr._scaled_wp_clearance = lambda _p, extra, floor_m: max(floor_m, 0.25 + extra)
        mr._waypoint_blocked_by_live_env = lambda _w, clearance_m=0.10: (mr_clr.append(clearance_m), False)[1]
        mr._apply_replan_segments = lambda *_a, **_kw: None
        mr.mgr = SimpleNamespace(get_logger=lambda: MagicMock())
        old_st = [{"x": float(i) * 0.2, "y": 0.0} for i in range(8)]
        mr._maybe_replan_furniture_live("z0", "Den", 2, 1, (0.0, 0.0), None, [{"stripe_waypoints": old_st}], 0, 0)
        self.assertTrue(mr_clr and mr_clr[0] > 0.10)

    def test_engage_and_dock_engage_reject_stale_live_snapshots(self):
        from web.mission_helpers import MissionHelpersMixin
        mh = MissionHelpersMixin.__new__(MissionHelpersMixin)
        mh._set_msg = lambda _m: None
        mh.cancel_ev = threading.Event()
        mh.mgr = SimpleNamespace(
            is_running=lambda: True,
            latest_status={},
            engage=MagicMock(return_value={"success": True}),
            get_live_state=lambda force=True: {"status": {"engaged": True}, "stale": True},
        )
        self.assertFalse(mh._try_engage_once(1, 2, False))
        self.assertFalse(mh._ensure_engaged(max_tries=1))
        self.assertEqual(mh.mgr.engage.call_count, 2)
        r_st, rs_st = _make_recovery_runner(latest_status={"engaged": True}, live_raw={"status": {"engaged": True}, "stale": True})
        r_st._ensure_engaged = MagicMock()
        r_st._finalize_remap_save = MagicMock()
        self.assertFalse(ensure_dock_engaged_impl(r_st, rs_st, r_st._finalize_remap_save))
        r_st._ensure_engaged.assert_called_once()

    def test_stale_live_snapshots_fail_safely_across_poll_recover_and_routes(self):
        from web.mission_helpers import MissionHelpersMixin
        from web.mission_helpers_ops import _skip_mission_undock, undock_if_on_dock
        from web.routes_control_helpers import _ensure_engaged_for_cal, engaged_dock_err, sleep_stack
        from web.routes_map import _refresh_after_map_change
        stale_eng = {"status": {"engaged": True, "ext_pwr": 0}, "stale": True, "nav_state": "navigating"}
        stale_dis = {"status": {"engaged": False, "ext_pwr": 0}, "stale": True}
        on_poll = MagicMock()
        mh = MissionHelpersMixin.__new__(MissionHelpersMixin)
        mh.cancel_ev, mh.pause_ev, mh._motors_desired_on = threading.Event(), None, True
        mh._ensure_engaged = lambda **_kw: True
        mh._restore_after_disconnect = MagicMock()
        mh._set_clean_motors = MagicMock()
        mh.mgr = SimpleNamespace(
            latest_status={"engaged": True, "amcl": [0.0, 0.0, 0.0]}, last_amcl=[0.0, 0.0, 0.0],
            get_live_state=lambda force=True: stale_eng, get_logger=lambda: MagicMock(),
            disengage=MagicMock(), stop_stack=MagicMock(), call_driver=MagicMock(),
            is_running=lambda: True, engage=MagicMock(return_value={"success": False, "message": "stale"}),
        )
        done, _, _ = mh._poll_nav_step(None, False, True, True, None, None, 0.0, on_poll=on_poll)
        self.assertEqual(done, "fault"); on_poll.assert_not_called()
        self.assertFalse(mh._recover_disconnect("Den", rearm_clean=True))
        mh.mgr.disengage.assert_called_once(); mh._restore_after_disconnect.assert_not_called()
        self.assertFalse(_skip_mission_undock(mh.mgr))
        self.assertFalse(undock_if_on_dock(mh.mgr)); mh.mgr.call_driver.assert_not_called()
        self.assertIsNotNone(engaged_dock_err(mh.mgr))
        self.assertIsNotNone(_ensure_engaged_for_cal(mh.mgr))
        mh.mgr.get_live_state = lambda force=True: stale_dis
        self.assertFalse(sleep_stack(mh.mgr)["success"]); mh.mgr.stop_stack.assert_not_called()
        from unittest.mock import patch
        mh.mgr.meta = {}
        with patch("web.routes_map.load_map_meta", return_value={}), \
             patch("web.routes_map_helpers.safe_recompute_rooms"), \
             patch("web.routes_zones.bump_zones_version"), \
             patch("web.routes_map_helpers.notify_mqtt_discovery"):
            _refresh_after_map_change(mh.mgr)
        mh.mgr.stop_stack.assert_not_called()

    def test_idle_watchdog_dock_prewait_mission_start_and_pre_zone_guard_stale(self):
        from web import routes_control, routes_control_helpers as rch
        from web.mission_phases import MissionPhasesMixin
        from web.mission_runner import CleanMissionRunner
        from web.nav2_manager import Nav2Manager
        from web.standby_helpers import undock_skip_or_err
        stale_dis = {"status": {"engaged": False, "busy": None}, "nav_state": "idle", "stale": True}
        stale_eng = {"status": {"engaged": True, "ext_pwr": 0}, "nav_state": "idle", "stale": True}
        mgr = SimpleNamespace(
            is_running=lambda: True, stack_mode="nav", nav_state="idle", last_activity_ts=0.0,
            get_live_state=lambda force=True: stale_dis, stop_stack=MagicMock(), stop_mapping=MagicMock(),
            call_driver=MagicMock(), get_logger=lambda: MagicMock(),
        )
        mission = SimpleNamespace(get_status=lambda: {"state": "idle"})
        routes_control._idle_watchdog_tick(mgr, mission)
        routes_control._check_nav_idle_timeout(mgr, mission)
        mgr.stack_mode = "mapping"
        self.assertEqual(routes_control._mapping_idle_ready_locked(mgr), (False, None))
        mgr.stop_stack.assert_not_called(); mgr.stop_mapping.assert_not_called()
        self.assertFalse(rch.is_idle_for_dock(mgr, mission))
        nm = Nav2Manager.__new__(Nav2Manager)
        nm.get_live_state = lambda force=True: stale_dis
        self.assertFalse(nm._is_dock_disconnect({"message": "TCP disconnected"}))
        mgr.get_live_state = lambda force=True: stale_eng
        self.assertFalse(undock_skip_or_err(mgr)[0])
        mr = CleanMissionRunner.__new__(CleanMissionRunner)
        mr.mgr = SimpleNamespace(error_state=None, get_live_state=lambda force=True: stale_eng)
        mr._ensure_engaged = lambda **_kw: True
        with self.assertRaises(RuntimeError):
            mr._prepare_mission_start({})
        mp = MissionPhasesMixin.__new__(MissionPhasesMixin)
        mp.mgr = SimpleNamespace(capture_snapshot=lambda: {}, get_live_state=lambda force=True: stale_eng)
        mp.lock, mp.cancel_ev = threading.Lock(), threading.Event()
        mp._ensure_engaged = MagicMock(return_value=True)
        mp._abort = lambda _rs, _st, _msg: False
        self.assertEqual(mp._pre_zone_prepare({}, {"zone_id": "z1", "zone_name": "Den"}, 0), (None, False))
        mp._ensure_engaged.assert_called_once()
        # _resolve_pre_zone_cur aborts if fresh post-stale snapshot reports hazard or disengaged
        mp2 = MissionPhasesMixin.__new__(MissionPhasesMixin)
        mp2.mgr = SimpleNamespace(capture_snapshot=lambda: {"s": 1}, get_live_state=lambda force=True: {"status": {"engaged": True, "cliff_active": True}, "stale": False})
        mp2._ensure_pre_zone_engaged = lambda *_a, **_kw: True
        mp2._abort = MagicMock(return_value=False)
        self.assertIsNone(mp2._resolve_pre_zone_cur({}, {"engaged": True}, "Den", True))
        mp2._abort.assert_called_once()
        mp2.mgr.get_live_state = lambda force=True: {"status": {"engaged": False}, "stale": False}
        self.assertIsNone(mp2._resolve_pre_zone_cur({}, {"engaged": True}, "Den", True))
        self.assertEqual(mp2._abort.call_count, 2)
        # Non-stale disengaged state also re-fetches fresh snapshot after re-engage
        self.assertIsNone(mp2._resolve_pre_zone_cur({}, {"engaged": False}, "Den", False))
        self.assertEqual(mp2._abort.call_count, 3)
        # _check_nav_idle_timeout checks live_disengaged_fresh before acquiring _BRIDGE_OP_LOCK
        lock_state = {"held": False}
        class SpyLock:
            def __enter__(self): lock_state["held"] = True; return self
            def __exit__(self, *_a): lock_state["held"] = False
        seen_held = []
        mgr_idle = SimpleNamespace(
            latest_status={"engaged": False}, nav_state="idle", last_activity_ts=time.monotonic() - 200.0,
            get_live_state=lambda force=True: (seen_held.append(lock_state["held"]), {"status": {"engaged": False}, "stale": False})[1],
            stop_stack=MagicMock(), get_logger=lambda: MagicMock(),
        )
        from unittest.mock import patch
        with patch.object(routes_control, "_BRIDGE_OP_LOCK", SpyLock()), \
             patch.object(routes_control, "_nav_idle_busy_locked", return_value=False):
            routes_control._check_nav_idle_timeout(mgr_idle, mission)
        self.assertEqual(seen_held, [False])
        mgr_idle.stop_stack.assert_called_once()
