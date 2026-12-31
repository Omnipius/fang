#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit and integration tests for waypoint achievability lookahead (live obstacles, LIDAR scans, reachability)."""

import os
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from web.mission_phases import MissionPhasesMixin
from web.mission_phases_helpers import enter_first_candidate
from web.mission_stripes import MissionStripesMixin
import web.waypoint_achievability as wa


def _make_two_room_map(td: str, close_door_on_live: bool = False):
    """Build two rooms separated at y=2.5 (row 49) with a doorway at x=[1.0, 1.8] (cols 20..36)."""
    res, h, w = 0.05, 100, 100
    base = np.full((h, w), 0, dtype=np.uint8)
    base[10:90, 10:90] = 254
    base[48:52, 10:90] = 0
    base[48:52, 20:36] = 254
    live = base.copy()
    if close_door_on_live:
        live[48:52, 20:36] = 0
    map_pgm = os.path.join(td, "map.pgm")
    live_pgm = os.path.join(td, "map_live_plan.pgm")
    Image.fromarray(base, "L").save(map_pgm, format="PPM")
    Image.fromarray(live, "L").save(live_pgm, format="PPM")
    meta = {"resolution": res, "origin": [0.0, 0.0, 0.0], "width": w, "height": h}
    ap = {"map_pgm": map_pgm, "live_env_pgm": live_pgm}
    return ap, meta


def _closed_door_scan_pts():
    """Dense LIDAR scan points sealing the doorway at y=2.5 (row 49), x=1.0..1.8."""
    return [[round(1.0 + i * 0.05, 3), 2.50] for i in range(17)]


def _make_runner(meta=None, scan=None, stale=False, blocked_wps=None, pose=(1.4, 1.2, 0.0)):
    blocked_set = set(blocked_wps or ())
    live_ref = {"scan": list(scan or []), "stale": bool(stale), "status": {"amcl": list(pose), "engaged": True}}
    mgr = SimpleNamespace(
        meta=meta,
        latest_scan=list(scan or []),
        latest_status={"amcl": list(pose), "engaged": True},
        get_live_state=lambda force=False: live_ref,
        get_logger=lambda: MagicMock(),
    )
    runner = SimpleNamespace(
        mgr=mgr,
        lock=threading.Lock(),
        cancel_ev=threading.Event(),
        pause_ev=threading.Event(),
        _waypoint_blocked_by_live_env=lambda wp, clearance_m=None: (round(wp["x"], 2), round(wp["y"], 2)) in blocked_set,
        _scaled_wp_clearance=lambda _c, extra, floor: max(floor, 0.168 + extra),
    )
    return runner, live_ref


def _wp(x: float, y: float, action: str = "drive", corner=None) -> dict:
    w = {"x": x, "y": y, "yaw": 0.0, "action": action, "phase": "edge"}
    if corner:
        w["corner"] = corner
    return w


class WaypointAchievabilityTests(unittest.TestCase):
    def test_skips_consecutive_live_map_blocked_waypoints_to_first_achievable(self):
        runner, _ = _make_runner(blocked_wps={(1.0, 1.0), (1.2, 1.0), (1.4, 1.0)})
        wps = [_wp(1.0, 1.0), _wp(1.2, 1.0), _wp(1.4, 1.0), _wp(1.6, 1.0), _wp(1.8, 1.0)]
        checker = wa.AchievabilityChecker(runner, (0.8, 1.0), clearance_m=0.14, scan_clr_m=0.12)
        self.assertEqual(wa.find_next_achievable_wp_idx(wps, 0, checker.is_achievable), 3)

    def test_scan_proximity_requires_multiple_hits_and_ignores_stale(self):
        wps = [_wp(1.0, 1.0), _wp(1.5, 1.0)]
        runner_two, _ = _make_runner(scan=[[1.02, 1.02], [1.04, 1.00]])
        c_two = wa.AchievabilityChecker(runner_two, (0.5, 1.0), clearance_m=0.14, scan_clr_m=0.12)
        self.assertEqual(wa.find_next_achievable_wp_idx(wps, 0, c_two.is_achievable), 1)

        runner_one, _ = _make_runner(scan=[[1.02, 1.02]])
        c_one = wa.AchievabilityChecker(runner_one, (0.5, 1.0), clearance_m=0.14, scan_clr_m=0.12)
        self.assertEqual(wa.find_next_achievable_wp_idx(wps, 0, c_one.is_achievable), 0)

        runner_stale, _ = _make_runner(scan=[[1.02, 1.02], [1.04, 1.00]], stale=True)
        c_stale = wa.AchievabilityChecker(runner_stale, (0.5, 1.0), clearance_m=0.14, scan_clr_m=0.12)
        self.assertEqual(wa.find_next_achievable_wp_idx(wps, 0, c_stale.is_achievable), 0)

    def test_static_wall_scan_points_do_not_skip_wall_hugging_edge_waypoint(self):
        with tempfile.TemporaryDirectory() as td:
            ap, meta = _make_two_room_map(td, close_door_on_live=False)
            # Wall is at col 9 (x=0.45); edge waypoint is at x=0.60 (0.15m off static wall).
            wall_scan = [[0.45, 1.20], [0.45, 1.25], [0.45, 1.30], [0.45, 1.35]]
            runner, _ = _make_runner(meta=meta, scan=wall_scan, pose=(1.4, 1.2, 0.0))
            with patch("web.waypoint_achievability._ap", return_value=ap):
                checker = wa.AchievabilityChecker(runner, (1.4, 1.2), clearance_m=0.14, scan_clr_m=0.12)
            self.assertTrue(checker.is_achievable(_wp(0.60, 1.25)))

    def test_closed_door_only_in_live_scan_seals_room_and_skips_entry(self):
        with tempfile.TemporaryDirectory() as td:
            ap, meta = _make_two_room_map(td, close_door_on_live=False)
            runner, _ = _make_runner(meta=meta, scan=_closed_door_scan_pts(), pose=(1.4, 1.2, 0.0))
            sent_goals = []
            runner._try_enter_candidate = lambda *_a, **_k: (sent_goals.append(1), "done:4")[1]
            runner._enter_cand_outcome = lambda *_a, **_k: True
            room_b_wps = [_wp(1.4, 3.3), _wp(2.2, 3.8), _wp(3.0, 3.8), _wp(1.8, 4.1)]
            with patch("web.waypoint_achievability._ap", return_value=ap):
                checker = wa.AchievabilityChecker(runner, (1.4, 1.2), clearance_m=0.14, scan_clr_m=0.12)
                self.assertEqual(wa.find_next_achievable_wp_idx(room_b_wps, 0, checker.is_achievable), len(room_b_wps))
                idx, cont = enter_first_candidate(runner, {}, room_b_wps, [0, 1, 2, 3], "Powder Room", "wall edge", 2)
            self.assertEqual((idx, cont, sent_goals), (None, True, []))

    def test_closed_door_on_live_map_seals_room_completely(self):
        with tempfile.TemporaryDirectory() as td:
            ap, meta = _make_two_room_map(td, close_door_on_live=True)
            runner, _ = _make_runner(meta=meta, scan=[], pose=(1.4, 1.2, 0.0))
            room_b_wps = [_wp(1.4, 3.3), _wp(2.5, 3.8)]
            with patch("web.waypoint_achievability._ap", return_value=ap):
                checker = wa.AchievabilityChecker(runner, (1.4, 1.2), clearance_m=0.14, scan_clr_m=0.12)
                self.assertEqual(wa.find_next_achievable_wp_idx(room_b_wps, 0, checker.is_achievable), len(room_b_wps))

    def test_open_door_with_blocked_sampled_candidates_uses_achievable_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            ap, meta = _make_two_room_map(td, close_door_on_live=False)
            runner, _ = _make_runner(meta=meta, scan=[], blocked_wps={(1.4, 3.3), (2.2, 3.8)}, pose=(1.4, 1.2, 0.0))
            entered = []
            runner._try_enter_candidate = lambda _rs, wp0, *_a, **_k: (entered.append((wp0["x"], wp0["y"])), "done:4")[1]
            runner._enter_cand_outcome = lambda _rs, st, _z: st == "done:4"
            room_b_wps = [_wp(1.4, 3.3), _wp(2.2, 3.8), _wp(3.0, 3.8)]
            with patch("web.waypoint_achievability._ap", return_value=ap):
                idx, cont = enter_first_candidate(runner, {}, room_b_wps, [0, 1], "Dining", "wall edge", 2)
            self.assertEqual((idx, cont, entered), (2, True, [(3.0, 3.8)]))

    def test_dynamic_recheck_skips_remaining_entry_candidates_after_door_closes(self):
        with tempfile.TemporaryDirectory() as td:
            ap, meta = _make_two_room_map(td, close_door_on_live=False)
            runner, live_ref = _make_runner(meta=meta, scan=[], pose=(1.4, 1.2, 0.0))
            attempts = []

            def _try_cand(_rs, wp0, *_a, **_k):
                attempts.append((wp0["x"], wp0["y"]))
                live_ref["scan"] = _closed_door_scan_pts()
                return "failed"

            runner._try_enter_candidate = _try_cand
            runner._enter_cand_outcome = lambda *_a, **_k: False
            room_b_wps = [_wp(1.4, 3.3), _wp(2.2, 3.8), _wp(3.0, 3.8)]
            with patch("web.waypoint_achievability._ap", return_value=ap):
                idx, cont = enter_first_candidate(runner, {}, room_b_wps, [0, 1, 2], "Powder Room", "wall edge", 2)
            self.assertEqual((idx, cont), (None, True))
            self.assertEqual(attempts, [(1.4, 3.3)])

    def test_orphan_rotate_and_trailing_corner_actions_handling(self):
        wps = [
            _wp(1.0, 1.0, action="drive", corner="inside"),
            _wp(1.0, 1.0, action="reverse"),
            _wp(1.0, 1.0, action="rotate"),
            _wp(2.0, 1.0, action="drive"),
        ]
        # Drive 0 blocked -> skips drive 0, reverse 1, rotate 2 -> picks drive 3.
        self.assertEqual(wa.find_next_achievable_wp_idx(wps, 0, lambda w: w["x"] >= 2.0), 3)
        # Immediate reverse at start_idx is preserved.
        self.assertEqual(wa.find_next_achievable_wp_idx(wps, 1, lambda w: w["x"] >= 2.0), 1)
        # Rotate before achievable drive is preserved.
        self.assertEqual(wa.find_next_achievable_wp_idx(wps, 2, lambda w: w["x"] >= 2.0), 2)
        # Rotate before unachievable drive is skipped to end.
        self.assertEqual(wa.find_next_achievable_wp_idx(wps, 2, lambda _w: False), 4)

    def test_edge_ring_step_handles_empty_unreachable_ring_and_skips_with_did_rc(self):
        runner = MissionPhasesMixin()
        runner.lock = threading.Lock()
        runner.mgr = SimpleNamespace(meta=None, latest_scan=[], get_live_state=lambda: {"scan": []}, get_logger=lambda: MagicMock())
        runner._prepare_edge_step = lambda *_a: ({"amcl": [0.5, 1.0, 0.0]}, False, True)
        runner._apply_edge_replan_if_any = lambda *_a: ([], {}, [0.5, 1.0, 0.0], [], [], True)
        r_out, ei_out, fl_out, st_out, ok = runner._edge_ring_step({}, {}, [_wp(1.0, 1.0)], 0, "z", 0, "Room", [], [], [])
        self.assertEqual((r_out, ei_out, fl_out, st_out, ok), ([], 0, [], [], True))

        seen = []
        ring = [_wp(0.5, 1.0), _wp(1.0, 1.0), _wp(1.2, 1.0), _wp(1.6, 1.0)]
        runner._apply_edge_replan_if_any = lambda *_a: (ring, {"amcl": [0.5, 1.0, 0.0]}, [0.5, 1.0, 0.0], [], [], True)
        runner._waypoint_blocked_by_live_env = lambda wp, clearance_m=None: wp["x"] in (1.0, 1.2)
        runner._step_edge_waypoint = lambda _rs, _r, ei, _cur, did_rc, _cp, _zn: (seen.append((ei, did_rc)), ("done:4", ei, ring[ei], True))[1]
        runner._finish_edge_ring_step = lambda _rs, _ec, r, ei, st, _ti, _tw, _zn, fl, sp, ok: (r, ei + 1, fl, sp, ok)
        rs = {"step_done": 0}
        with patch("web.waypoint_achievability._ap", return_value={}):
            _, nxt, _, _, ok = runner._edge_ring_step(rs, {"consec_skips": 0}, ring, 1, "z", 0, "Room", [], [], [])
        self.assertEqual((ok, nxt, seen), (True, 4, [(3, True)]))
        self.assertEqual(rs["step_done"], 2)

    def test_stripe_and_furniture_steps_skip_unachievable_waypoints(self):
        sr = MissionStripesMixin()
        sr.lock = threading.Lock()
        sr.cancel_ev = threading.Event()
        sr.mgr = SimpleNamespace(meta=None, latest_scan=[], get_live_state=lambda: {"scan": []}, get_logger=lambda: MagicMock())
        sr._waypoint_blocked_by_live_env = lambda wp, clearance_m=None: wp["x"] < 2.0
        stripes = [_wp(1.0, 1.0, action="rotate"), _wp(1.0, 1.0), _wp(1.5, 1.0), _wp(2.2, 1.0)]
        ctx = {"idx": 0, "rec_tries": 0, "snag_tries": 0}
        rs = {"step_done": 0}
        seen_stripe = []
        sr._prep_stripe_motors_and_idx = lambda *_a, **_k: None
        sr._exec_stripe_drive_chain = lambda _rs, _ctx, _s, idx, _z, _c, did_rc: (seen_stripe.append((idx, did_rc)), True)[1]
        with patch("web.waypoint_achievability._ap", return_value={}), patch("web.mission_stripes.ensure_stripe_engaged_impl", return_value=True):
            self.assertTrue(sr._exec_stripe_step(rs, ctx, stripes, 0, "Kitchen", {"amcl": [0.5, 1.0, 0.0]}, False))
        self.assertEqual(seen_stripe, [(3, True)])

        sr._prepare_furniture_step = lambda *_a: ({"amcl": [0.5, 1.0, 0.0]}, False, True)
        sr._maybe_replan_fl_step = lambda *_a: (None, None)
        seen_fl = []
        sr._exec_furniture_wp = lambda _rs, _fl, wi, _fb, _c, did_rc, _z: (seen_fl.append((wi, did_rc)), (wi + 1, True))[1]
        fl = [_wp(1.0, 1.0), _wp(1.5, 1.0), _wp(2.4, 1.0)]
        with patch("web.waypoint_achievability._ap", return_value={}):
            _, _, nxt_wi, ok = sr._step_one_fl_wp({"step_done": 0}, {"f_base": 0}, fl, 0, "z", "Kitchen", 0, [])
        self.assertEqual((ok, nxt_wi, seen_fl), (True, 3, [(2, True)]))

        # When all furniture wps are unachievable, loop finishes cleanly.
        with patch("web.waypoint_achievability._ap", return_value={}):
            _, _, end_wi, ok = sr._step_one_fl_wp({"step_done": 0}, {"f_base": 0}, fl[:2], 0, "z", "Kitchen", 0, [])
        self.assertEqual((ok, end_wi), (True, 2))

    def test_stripe_clearance_preserves_passable_leg_corridor_and_skips_blocked_obs(self):
        # D3-like half_w=0.168 gives stripe clr=0.150m, scan clr=0.138m.
        seen_clrs = []
        runner, _ = _make_runner(scan=[], pose=(0.5, 1.0, 0.0))

        def _check_dist(wp, clearance_m=None):
            seen_clrs.append(clearance_m)
            # Simulate live obstacle 0.155m from wp 0, 0.085m from wp 1, and 0.300m from wp 2.
            dist_to_obs = {1.0: 0.155, 1.5: 0.085, 2.0: 0.300}[round(wp["x"], 2)]
            return dist_to_obs < float(clearance_m)

        runner._waypoint_blocked_by_live_env = _check_dist
        stripes = [_wp(1.0, 1.0), _wp(1.5, 1.0), _wp(2.0, 1.0)]
        stripes[0]["phase"] = stripes[1]["phase"] = stripes[2]["phase"] = "stripe"
        ctx = {"idx": 0, "rec_tries": 0, "snag_tries": 0}
        with patch("web.waypoint_achievability._ap", return_value={}):
            nxt, did_rc = wa.advance_stripe_to_achievable(runner, {"step_done": 0}, ctx, stripes, {"amcl": [0.5, 1.0, 0.0]}, False, "Dining")
        self.assertEqual((nxt, did_rc), (0, False))
        self.assertAlmostEqual(seen_clrs[0], 0.150, places=3)
        self.assertTrue(all(c <= 0.150 + 1e-9 for c in seen_clrs if c is not None))

        # Starting at truly blocked wp (0.085m clearance) skips ahead to wp 2.
        ctx2 = {"idx": 1, "rec_tries": 0, "snag_tries": 0}
        with patch("web.waypoint_achievability._ap", return_value={}):
            nxt2, did_rc2 = wa.advance_stripe_to_achievable(runner, {"step_done": 0}, ctx2, stripes, {"amcl": [0.5, 1.0, 0.0]}, False, "Dining")
        self.assertEqual((nxt2, did_rc2), (2, True))

    def test_shifted_static_and_live_small_legs_do_not_falsely_seal_reachability(self):
        with tempfile.TemporaryDirectory() as td:
            res, h, w = 0.02, 100, 100
            base = np.full((h, w), 0, dtype=np.uint8)
            base[5:95, 5:95] = 254
            # Static chair leg pair leaving a 0.30m gap (cols 42..43 and 59..60).
            base[48:50, 42:44] = 0
            base[48:50, 59:61] = 0
            # Live map shifts both legs 3 cols (6cm) right; old positions are now free (254).
            live = np.full((h, w), 0, dtype=np.uint8)
            live[5:95, 5:95] = 254
            live[48:50, 45:47] = 0
            live[48:50, 62:64] = 0
            map_pgm = os.path.join(td, "map.pgm")
            live_pgm = os.path.join(td, "map_live_plan.pgm")
            Image.fromarray(base, "L").save(map_pgm, format="PPM")
            Image.fromarray(live, "L").save(live_pgm, format="PPM")
            meta = {"resolution": res, "origin": [0.0, 0.0, 0.0], "width": w, "height": h}
            ap = {"map_pgm": map_pgm, "live_env_pgm": live_pgm}
            runner, _ = _make_runner(meta=meta, scan=[], pose=(1.08, 0.40, 0.0))
            with patch("web.waypoint_achievability._ap", return_value=ap):
                checker = wa.AchievabilityChecker(runner, (1.08, 0.40), clearance_m=0.14, scan_clr_m=0.12)
            # Center of shifted gap (col 54 -> x=1.08, row 49 -> y=1.00) must remain reachable.
            self.assertTrue(checker.is_achievable(_wp(1.08, 1.00)))


if __name__ == "__main__":
    unittest.main()
