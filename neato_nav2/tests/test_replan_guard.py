# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for ReplanGuard v2, loop isolation, recharge ordering, and file-sig caching."""

import os
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from web.mission_runner import CleanMissionRunner
from web.mission_stripes import _stripe_lookahead_wps
from web.replan_guard import ReplanGuard, _find_nearest


class _FakeLogger:
    def info(self, *_a, **_k):
        pass

    def warning(self, *_a, **_k):
        pass


class _FakeMgr:
    def __init__(self, status=None):
        self.meta = {"resolution": 0.02, "origin": [0.0, 0.0, 0.0]}
        self.last_preview = None
        self.error_state = None
        self._status = status or {"live_env_version": 0, "engaged": True, "fuel_pct": 90.0, "fuel_valid": True}

    def get_logger(self):
        return _FakeLogger()

    def get_live_state(self, force=False):
        return {"status": dict(self._status)}

    def call_driver(self, *_a, **_k):
        return {"success": True}

    def is_running(self):
        return True


def _make_runner(status=None):
    r = CleanMissionRunner.__new__(CleanMissionRunner)
    r.mgr = _FakeMgr(status=status)
    r.lock = threading.Lock()
    r.cancel_ev = threading.Event()
    r.wp_total = 10
    r.active_phase = "stripe"
    r._active_skip_furniture_loops = False
    return r


class TestReplanGuardV2(unittest.TestCase):
    def test_unlimited_room_wide_replans(self):
        guard = ReplanGuard("stripe", plan_env_ver=0)
        for i in range(1, 28):
            pose = (float(i) * 0.6, 1.0)
            target = (float(i) * 0.6 + 0.5, 1.0)
            self.assertTrue(guard.can_replan_blocked(i, pose, target))
            guard.record_result(i, pose, target, accepted=True, blocked=True, now=float(i))
        self.assertEqual(guard.replan_count, 27)
        self.assertEqual(guard.plan_env_ver, 27)

    def test_same_target_same_env_blocked_and_max_target_attempts_trips(self):
        guard = ReplanGuard("edge", plan_env_ver=1, max_target_attempts=2, max_pose_attempts=3)
        pose, target = (2.0, 3.0), (2.4, 3.0)
        self.assertTrue(guard.can_replan_blocked(2, pose, target))
        guard.record_result(2, pose, target, accepted=False, blocked=True, now=1.0)
        # Same target & same env=2 must never retry immediately.
        self.assertFalse(guard.can_replan_blocked(2, pose, target))
        # Env=3 allows the second attempt at this target.
        self.assertTrue(guard.can_replan_blocked(3, pose, target))
        guard.record_result(3, pose, target, accepted=False, blocked=True, now=2.0)
        # Env=4 must now trip max_target_attempts=2 (permanent, no cleaned_m2 reset exploit).
        self.assertFalse(guard.can_replan_blocked(4, pose, target))
        # A distinct target >=0.30 m away from a different pose still succeeds.
        self.assertTrue(guard.can_replan_blocked(4, (2.6, 3.0), (3.0, 3.0)))

    def test_radius_matching_and_find_nearest_order_independent(self):
        recs = [
            {"xy": (2.10, 5.0), "count": 1, "last_env": 1},
            {"xy": (2.26, 5.0), "count": 2, "last_env": 2},
        ]
        # Query (2.24, 5.0) is 0.14 m from first and 0.02 m from second -> must pick nearest.
        nearest = _find_nearest(recs, (2.24, 5.0), 0.25)
        self.assertEqual(nearest["xy"], (2.26, 5.0))
        # Straddling 0.25 m grid-bucket boundary (2.12 vs 2.13) still trips pose breaker.
        guard = ReplanGuard("edge", plan_env_ver=0, local_radius_m=0.25, max_pose_attempts=2)
        guard.record_result(1, (2.12, 5.0), (3.0, 5.0), accepted=False, blocked=True, now=1.0)
        guard.record_result(2, (2.13, 5.0), (3.5, 5.0), accepted=False, blocked=True, now=2.0)
        self.assertFalse(guard.can_replan_blocked(3, (2.14, 5.0), (4.0, 5.0)))

    def test_proactive_and_reactive_state_are_completely_isolated(self):
        guard = ReplanGuard("stripe", plan_env_ver=0, max_proactive_pose_attempts=1, min_proactive_move_m=0.50, min_proactive_dt_s=15.0)
        pose, target = (1.0, 1.0), (1.4, 1.0)
        # Proactive attempt (rejected near corner) exhausts proactive disk at pose P.
        self.assertTrue(guard.can_replan_proactive(1, pose, now=10.0))
        guard.record_result(1, pose, target, accepted=False, blocked=False, now=10.0)
        self.assertFalse(guard.can_replan_proactive(2, (1.05, 1.02), now=11.0))
        # Reactive blocked trigger at EXACT same pose, target, and env=1 MUST still be allowed!
        self.assertTrue(guard.can_replan_blocked(1, pose, target))
        # Moving >= 0.50 m away re-enables proactive checks after corner rejection.
        self.assertTrue(guard.can_replan_proactive(2, (1.60, 1.00), now=11.0))

    def test_eval_zone_opened_gates_first_caches_by_file_sig_and_skips_exceptions(self):
        guard = ReplanGuard("edge", plan_env_ver=0, min_proactive_move_m=0.50, min_proactive_dt_s=15.0)
        with tempfile.TemporaryDirectory() as td:
            m_path = os.path.join(td, "map.pgm")
            l_path = os.path.join(td, "live.pgm")
            with open(m_path, "wb") as fp:
                fp.write(b"P5\n1 1\n255\n\x00")
            with open(l_path, "wb") as fp:
                fp.write(b"P5\n1 1\n255\n\x00")
            calls = []

            def fail_once():
                calls.append("err")
                raise OSError("transient read error")

            # Exception must NOT be cached.
            self.assertFalse(guard.eval_zone_opened(1, (0.0, 0.0), m_path, l_path, fail_once, now=1.0))
            self.assertFalse(guard.eval_zone_opened(1, (0.0, 0.0), m_path, l_path, lambda: (calls.append("false"), False)[1], now=2.0))
            # Repeated check on unchanged file hits file-sig cache (no extra disk/meshgrid call).
            self.assertFalse(guard.eval_zone_opened(2, (0.0, 0.0), m_path, l_path, lambda: (calls.append("cached"), True)[1], now=3.0))
            self.assertEqual(calls, ["err", "false"])
            # Updating file contents invalidates signature cache automatically.
            time.sleep(0.02)
            with open(l_path, "wb") as fp:
                fp.write(b"P5\n1 1\n255\n\xff\xff")
            self.assertTrue(guard.eval_zone_opened(2, (0.0, 0.0), m_path, l_path, lambda: (calls.append("fresh"), True)[1], now=4.0))
            self.assertEqual(calls, ["err", "false", "fresh"])
            # When proactive replanning is debounced/blocked, check_fn must NOT be called at all.
            guard.record_result(2, (0.0, 0.0), (0.5, 0.0), accepted=True, blocked=False, now=5.0)
            self.assertFalse(guard.eval_zone_opened(3, (0.05, 0.0), m_path, l_path, lambda: (calls.append("thrash"), True)[1], now=6.0))
            self.assertEqual(calls, ["err", "false", "fresh"])

    def test_filter_new_extra_loops_overlap_and_mark_done_only_after_run(self):
        guard = ReplanGuard("stripe", plan_env_ver=0)
        empty_loop = []
        rot_only = [{"x": 0.0, "y": 0.0, "action": "rotate"}, {"x": 0.0, "y": 0.0, "action": "reverse"}]
        l1 = [{"x": 1.0, "y": 1.0, "action": "drive"}, {"x": 1.5, "y": 1.0, "action": "drive"}, {"x": 1.5, "y": 1.5, "action": "drive"}, {"x": 1.0, "y": 1.5, "action": "drive"}]
        # Distinct loop only 0.30 m offset in the SAME batch must NOT suppress itself.
        l2 = [{"x": 1.0, "y": 1.3, "action": "drive"}, {"x": 1.5, "y": 1.3, "action": "drive"}, {"x": 1.5, "y": 1.8, "action": "drive"}, {"x": 1.0, "y": 1.8, "action": "drive"}]
        # Calling filter_new_extra_loops is read-only (does not mark l1/l2 done).
        kept = guard.filter_new_extra_loops([empty_loop, rot_only, l1, l2])
        self.assertEqual(len(kept), 2)
        self.assertEqual(len(guard.filter_new_extra_loops([l1])), 1)
        # Mark l1 done -> partial sub-arc whose points overlap >=70% of l1 is dropped even with shifted centroid!
        guard.mark_extra_loop_done(l1)
        sub_arc = [{"x": 1.05, "y": 1.02, "action": "drive"}, {"x": 1.50, "y": 1.02, "action": "drive"}, {"x": 1.52, "y": 1.48, "action": "drive"}]
        self.assertEqual(guard.filter_new_extra_loops([sub_arc]), [])
        # Completely new location still passes.
        far = [{"x": 4.0, "y": 4.0, "action": "drive"}, {"x": 4.5, "y": 4.0, "action": "drive"}]
        self.assertEqual(len(guard.filter_new_extra_loops([far])), 1)

    def test_cross_phase_cross_zone_isolation_and_recharge_and_undock(self):
        runner = _make_runner({"live_env_version": 0, "engaged": True, "fuel_pct": 85.0, "fuel_valid": True})
        zp0 = {"zone_id": "z0", "zone_name": "Living", "polygon": [], "_planned_env_ver": 0, "edge_waypoints": [], "furniture_edge_waypoints": [], "stripe_waypoints": []}
        zp1 = {"zone_id": "z1", "zone_name": "Kitchen", "polygon": [], "_planned_env_ver": 0, "edge_waypoints": [], "furniture_edge_waypoints": [], "stripe_waypoints": []}
        rs = {"zone_plans": [zp0, zp1], "planned_env_ver": 0, "tracker": None, "step_done": 0, "total_steps": 10, "vacuum": True, "brush": True, "recharge_cycles": 0, "leg_start_ts": 0.0, "dock_after": True, "room_metrics": [], "remap_mode": False}

        # Undock bumps live_env_version 0 -> 3; _prepare_mission_start must keep init_ver=0 on zone_plans.
        runner._ensure_engaged = lambda **_k: True
        runner._undock_if_needed = lambda: runner.mgr._status.update({"live_env_version": 3})
        self.assertTrue(runner._prepare_mission_start(rs))
        self.assertEqual(zp0["_planned_env_ver"], 0)
        self.assertEqual(zp1["_planned_env_ver"], 0)

        # Recharge-and-resume must NOT overwrite rs["planned_env_ver"].
        runner.mgr._status["live_env_version"] = 9
        runner._maybe_recharge = lambda *_a, **_k: ("ok", 1.0, True)
        runner._resume_to_waypoint = lambda *_a, **_k: "ok"
        ok, did_rc, _ = runner._check_recharge_and_resume(rs, runner.mgr._status, {"x": 0.0, "y": 0.0, "yaw": 0.0}, "Living", "edge", "Living", "edge")
        self.assertTrue(ok and did_rc)
        self.assertEqual(rs["planned_env_ver"], 0)

        # Edge accepting env=10 updates z0._planned_env_ver=10, leaving z1._planned_env_ver=0 untouched.
        runner._first_blocked_wp = lambda _wps, clearance_m=0.10: {"x": 1.0, "y": 0.0, "action": "drive"}
        ring = [{"x": 0.0, "y": 0.0, "phase": "edge", "action": "drive"}, {"x": 1.0, "y": 0.0, "phase": "edge", "action": "drive"}, {"x": 2.0, "y": 0.0, "phase": "edge", "action": "drive"}]
        ectx = {"ring_end_xy": (2.0, 0.0), "orig_ring_len": 3, "consec_skips": 0, "guard": ReplanGuard("edge", plan_env_ver=0)}
        runner._try_mid_edge_splice = lambda _rs, r, *_a, cur_env=None, **_k: (r, {"_planned_env_ver": cur_env})
        _nr, nzp = runner._maybe_replan_edge_step(rs, ectx, ring, 1, {"live_env_version": 10}, "z0", 0, [], (0.5, 0.0, 0.0))
        self.assertEqual(nzp["_planned_env_ver"], 10)
        self.assertEqual(rs["planned_env_ver"], 0)
        self.assertEqual(zp1["_planned_env_ver"], 0)

    def test_fl_replan_wiring_reopened_abort_and_recharge_before_replan(self):
        runner = _make_runner({"live_env_version": 5, "engaged": True, "fuel_pct": 50.0, "fuel_valid": True})
        fl = [{"x": 0.0, "y": 0.0, "action": "drive"}, {"x": 0.5, "y": 0.0, "action": "drive"}]
        rs = {"zone_plans": [{"_planned_env_ver": 0}], "planned_env_ver": 0, "tracker": None, "step_done": 0, "total_steps": 5, "vacuum": True, "brush": True, "final_state": "done", "final_msg": "", "room_metrics": []}
        fctx = {"f_base": 3, "fl_idx": 2, "guard": ReplanGuard("furniture", plan_env_ver=0)}
        runner._first_blocked_wp = lambda _wps, clearance_m=0.10: fl[1]
        # Rejected furniture replan keeps fl_idx/f_base unchanged and records rejected target.
        runner._maybe_replan_furniture_live = lambda *_a, **_k: (None, None, 5)
        self.assertEqual(runner._maybe_replan_fl_step(rs, fctx, fl, 0, {"live_env_version": 5, "amcl": [0.0, 0.0, 0.0]}, "z0", "Living", 0, []), (None, None))
        self.assertEqual((fctx["fl_idx"], fctx["f_base"]), (2, 3))
        # Accepted furniture replan at new env=6 resets fl_idx/f_base to 0.
        runner._maybe_replan_furniture_live = lambda *_a, **_k: ([fl], [], 6)
        nfl, _nst = runner._maybe_replan_fl_step(rs, fctx, fl, 0, {"live_env_version": 6, "amcl": [0.0, 0.0, 0.0]}, "z0", "Living", 0, [])
        self.assertEqual(nfl, [fl])
        self.assertEqual((fctx["fl_idx"], fctx["f_base"]), (0, 0))

        # Reopened loop cancel abort does NOT call mark_extra_loop_done.
        g = ReplanGuard("stripe", plan_env_ver=0)
        sctx = {}
        runner._run_quick_edge_loops = lambda *_a, **_k: "cancelled"
        self.assertFalse(runner._run_reopened_loops(rs, sctx, g, [fl], "Living"))
        self.assertEqual(sctx["abort_state"], "cancelled")
        self.assertEqual(len(g.filter_new_extra_loops([fl])), 1)

        # Recharge-before-replan ordering verified in both _run_one_furniture_loop and _run_zone_stripes.
        order = []
        runner._check_recharge_and_resume = lambda *_a, **_k: (order.append("recharge"), (False, False, {}))[1]
        runner._maybe_replan_fl_step = lambda *_a, **_k: (order.append("replan"), (None, None))[1]
        runner._run_one_furniture_loop(rs, {"f_base": 0, "fl_idx": 0, "guard": g}, [fl], [], "z0", "Living", 0, [])
        self.assertEqual(order, ["recharge"])
        order.clear()
        runner._maybe_stripe_replan = lambda *_a, **_k: (order.append("replan"), None)[1]
        runner._run_zone_stripes(rs, {"zone_id": "z0", "zone_name": "Living", "polygon": []}, 0, fl)
        self.assertEqual(order, ["recharge"])

    def test_stripe_lookahead_boundary_target_attribution_and_cumulative_splice_bound(self):
        runner = _make_runner()
        stripes = [
            {"x": 0.0, "y": 1.0, "action": "drive", "run_id": 1, "phase": "stripe"},
            {"x": 1.0, "y": 1.0, "action": "drive", "run_id": 1, "phase": "stripe"},
            {"x": 2.0, "y": 1.0, "action": "drive", "run_id": 1, "phase": "stripe"},
            {"x": 3.0, "y": 1.0, "action": "drive", "run_id": 2, "phase": "transit_stripe"},
            {"x": 4.0, "y": 1.0, "action": "drive", "run_id": 2, "phase": "stripe"},
        ]
        rs = {"zone_plans": [{"_planned_env_ver": 0}], "planned_env_ver": 0, "tracker": None, "step_done": 0, "total_steps": 5}
        g = ReplanGuard("stripe", plan_env_ver=0)
        sctx = {"idx": 0, "guard": g}
        seen = []

        def fake_blocked(wps, clearance_m=0.18):
            seen.append([w["x"] for w in wps])
            return next((w for w in wps if abs(w["x"] - 2.0) < 0.01), None)

        runner._first_blocked_wp = fake_blocked
        runner._maybe_replan_stripes_live = lambda *_a, filter_floops_fn=None, **_k: (stripes[1:], [], 5)
        res = runner._maybe_stripe_replan(rs, sctx, stripes, "z0", "Living", 0, [], {"live_env_version": 5, "amcl": [0.0, 1.0, 0.0]})
        self.assertIsNotNone(res)
        # Lookahead stopped before transit_stripe/run_id=2!
        self.assertEqual(seen[0], [0.0, 1.0, 2.0])
        # target_xy was attributed to the actual blocked wp (2.0, 1.0), not (0.0, 1.0).
        self.assertEqual(g._blocked_target_recs[0]["xy"], (2.0, 1.0))

        # Cumulative edge splice growth bound rejects oversized ring.
        ring = [{"x": float(i), "y": 0.0, "phase": "edge", "action": "drive"} for i in range(6)]
        runner._replan_single_zone = lambda _z, _xy: {"edge_waypoints": ring}
        runner._splice_anchor_xy = lambda *_a, **_k: (1.0, 0.0)
        runner._splice_mid_edge_replan = lambda *_a, **_k: [{"x": float(i), "y": 0.0, "phase": "edge", "action": "drive"} for i in range(20)]
        runner._should_prepend_ring_start = lambda *_a, **_k: False
        runner._update_zone_preview_and_total = lambda *_a, **_k: None
        self.assertEqual(runner._try_mid_edge_splice(rs, ring, 2, "z0", 0, (5.0, 0.0), (1.0, 0.0), cur_env=2, max_ring_len=10), (None, None))

    def test_polyline_overlap_and_intra_batch_dedupe(self):
        guard = ReplanGuard("stripe", plan_env_ver=0)
        # Sparse 2-point segment vs dense 10-point collinear segment along same line.
        sparse = [{"x": 0.0, "y": 0.0, "action": "drive"}, {"x": 2.0, "y": 0.0, "action": "drive"}]
        dense = [{"x": i * 0.2, "y": 0.0, "action": "drive"} for i in range(11)]
        # Overlapping loops inside the SAME batch dedupe to 1.
        self.assertEqual(len(guard.filter_new_extra_loops([sparse, dense])), 1)
        # Marking sparse done also drops dense (invariant to vertex density).
        guard.mark_extra_loop_done(sparse)
        self.assertEqual(guard.filter_new_extra_loops([dense]), [])
        # Two distinct loops offset by 0.30 m in the same batch both survive.
        l1 = [{"x": 1.0, "y": 2.0, "action": "drive"}, {"x": 1.5, "y": 2.0, "action": "drive"}, {"x": 1.5, "y": 2.5, "action": "drive"}]
        l2 = [{"x": 1.0, "y": 2.3, "action": "drive"}, {"x": 1.5, "y": 2.3, "action": "drive"}, {"x": 1.5, "y": 2.8, "action": "drive"}]
        self.assertEqual(len(guard.filter_new_extra_loops([l1, l2])), 2)

    def test_reopened_loop_recharge_abort_segment_and_single_profile_switch(self):
        runner = _make_runner()
        profiles = []
        seg_calls = []
        runner.mgr.call_driver = lambda _m, path, body=None, **_k: (profiles.append(body.get("profile")) if path == "/internal/profile" and body else None, {"success": True})[1]
        runner._chain_straight_drive_run = lambda fl, wi, **_k: (len(fl) - 1, None, False)
        runner._waypoint_blocked_by_live_env = lambda *_a, **_k: True

        def fake_recharge(rs, _cur, _wp, zname, seg_kind, seg_label, restore_profile):
            seg_calls.append((seg_kind, seg_label, restore_profile))
            return True, False, runner.mgr._status

        runner._check_recharge_and_resume = fake_recharge
        l1 = [{"x": 0.0, "y": 0.0, "yaw": 0.0, "action": "drive"}]
        l2 = [{"x": 2.0, "y": 0.0, "yaw": 0.0, "action": "drive"}]
        g = ReplanGuard("stripe", plan_env_ver=0)
        rs = {"tracker": None, "vacuum": True, "brush": True, "final_state": "done", "final_msg": ""}
        sctx = {}
        self.assertTrue(runner._run_reopened_loops(rs, sctx, g, [l1, l2], "Living"))
        # Profile toggled once to edge and once back to clean across both loops.
        self.assertEqual(profiles, ["edge", "clean"])
        # Recharge inside reopened loop preserves zone's "stripes" segment label.
        self.assertEqual(seg_calls, [("stripes", "Living", "edge"), ("stripes", "Living", "edge")])
        # Both loops marked done after completing.
        self.assertEqual(g.filter_new_extra_loops([l1, l2]), [])

        # Recharge abort ("partial_low_batt") preserves rs["final_msg"] and does NOT mark loop done.
        g2 = ReplanGuard("stripe", plan_env_ver=0)
        rs2 = {"tracker": None, "vacuum": True, "brush": True, "final_state": "done", "final_msg": ""}
        sctx2 = {}
        l3 = [{"x": 4.0, "y": 0.0, "yaw": 0.0, "action": "drive"}]

        def abort_recharge(rs_i, *_a, **_k):
            rs_i["final_state"] = "partial_low_batt"
            rs_i["final_msg"] = "Remap paused on low battery"
            return False, False, {}

        runner._check_recharge_and_resume = abort_recharge
        self.assertFalse(runner._run_reopened_loops(rs2, sctx2, g2, [l3], "Living"))
        self.assertEqual(sctx2["abort_state"], "partial_low_batt")
        self.assertEqual(rs2["final_msg"], "Remap paused on low battery")
        self.assertEqual(len(g2.filter_new_extra_loops([l3])), 1)

    def test_edge_window_opened_not_globally_latched(self):
        runner = _make_runner()
        guard = ReplanGuard("edge", plan_env_ver=0)
        ring = [{"x": float(i), "y": 0.0, "phase": "edge", "action": "drive"} for i in range(6)]
        runner._first_blocked_wp = lambda *_a, **_k: None
        window_state = {"open": False}
        runner._edge_waypoints_opened_by_live_env = lambda _wps: window_state["open"]
        with patch("web.mission_phases.zone_has_newly_opened_floor", return_value=False):
            # At ei=0, both window-local and zone-wide return False.
            self.assertEqual(runner._eval_edge_replan_trigger(guard, 1, (0.0, 0.0), ring, 0, [], None), (None, None))
            # Later at ei=2, EXACT same cur_env=1 triggers when window-local becomes True!
            window_state["open"] = True
            blocked, target_xy = runner._eval_edge_replan_trigger(guard, 1, (2.0, 0.0), ring, 2, [], None)
        self.assertIs(blocked, False)
        self.assertEqual(target_xy, (2.0, 0.0))

    def test_end_to_end_stripe_replan_wp_total_and_run_id_none_lookahead(self):
        runner = _make_runner()
        g = ReplanGuard("stripe", plan_env_ver=0)
        fl1 = [{"x": 1.0, "y": 1.0, "action": "drive"}, {"x": 1.5, "y": 1.0, "action": "drive"}]
        fl2 = [{"x": 4.0, "y": 4.0, "action": "drive"}, {"x": 4.5, "y": 4.0, "action": "drive"}]
        g.mark_extra_loop_done(fl1)
        stripes = [{"x": 0.0, "y": 0.0, "action": "drive", "phase": "stripe"}, {"x": 0.5, "y": 0.0, "action": "drive", "phase": "stripe"}]
        zp = {"zone_id": "z0", "zone_name": "Living", "polygon": [], "_planned_env_ver": 0, "edge_waypoints": [], "furniture_edge_waypoints": [fl1, fl2], "stripe_waypoints": stripes, "_segments": []}
        rs = {"zone_plans": [zp], "planned_env_ver": 0, "tracker": None, "step_done": 0, "total_steps": 10, "vacuum": True, "brush": True}
        runner._first_blocked_wp = lambda wps, clearance_m=0.18: wps[0]
        runner._replan_single_zone = lambda _z, _xy: dict(zp)
        runner._run_quick_edge_loops = lambda *_a, **_k: "ok"
        with patch("web.mission_replan.filter_uncleaned_stripes", return_value=stripes), \
             patch("web.mission_replan.filter_uncleaned_edge_arcs", return_value=[]), \
             patch("web.mission_replan.filter_uncleaned_furniture_loops", return_value=[fl1, fl2]):
            sctx = {"idx": 0, "guard": g}
            rem = runner._maybe_stripe_replan(rs, sctx, stripes, "z0", "Living", 0, [], {"live_env_version": 5, "amcl": [0.0, 0.0, 0.0]})
        self.assertEqual(rem, stripes)
        # wp_total must count only stripes (2) + filtered fl2 (2) = 4, excluding already-done fl1!
        self.assertEqual(runner.wp_total, 4)
        self.assertEqual(rs["total_steps"], 4)
        # _segments must contain only fl2 furniture segments, not fl1.
        furn_segs = [s for s in rs["zone_plans"][0]["_segments"] if s[2] == "furniture"]
        self.assertEqual(len(furn_segs), 1)
        self.assertEqual(furn_segs[0][0], [4.0, 4.0])

        # _stripe_lookahead_wps with run_id=None skips rotate without crashing and stops at transit_stripe.
        seq = [
            {"x": 0.0, "y": 0.0, "action": "drive", "phase": "stripe"},
            {"x": 0.0, "y": 0.0, "action": "rotate", "phase": "stripe_turn"},
            {"x": 1.0, "y": 0.0, "action": "drive", "phase": "stripe"},
            {"x": 2.0, "y": 0.0, "action": "drive", "phase": "transit_stripe"},
            {"x": 3.0, "y": 0.0, "action": "drive", "phase": "stripe"},
        ]
        self.assertEqual([w["x"] for w in _stripe_lookahead_wps(seq, 0, max_wps=6)], [0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
