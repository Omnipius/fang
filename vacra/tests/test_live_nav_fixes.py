# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for anti-double-back, close-range hit-only live_env, and post-skip entry."""

import json
import math
import os
import sys
import tempfile
import threading
import time
import unittest

import numpy as np
from PIL import Image

from ros_stubs import install_ros_stubs

install_ros_stubs()

from web.cleaned_tracker import CleanedAreaTracker
from driver.bumper_context import terrain_hazard_points
from driver.bumper_tap_actions import BumperTapActionsMixin
from driver.corner_rotate import CornerRotateMixin
from driver.live_env_scan import LiveEnvScanMixin
from driver.localization import LocalizationMixin
from driver.localization_helpers import eval_terrain_hazard
from driver.loc_guards import live_env_close_hits_trusted, live_env_scan_trusted
from driver.motion_primitives import MotionPrimitivesMixin
from driver.path_follower import PathFollowerMixin
from live_replan import zone_live_env_sig
from planner.plan_builder import plan_coverage
from web.mission_eco import stripe_goal_already_covered, wp_already_passed_or_covered
from web.mission_replan import MissionReplanMixin
from web.mission_runner import CleanMissionRunner
from web.mission_stripes_helpers import is_lane_stepover


class _DummyLogger:
    def info(self, *_a, **_k): pass
    def warning(self, *_a, **_k): pass
    def error(self, *_a, **_k): pass


class _DummyDriver(LiveEnvScanMixin):
    def __init__(self, h=40, w=40, res=0.05):
        self._env_lock = threading.Lock()
        self._env_log_odds = np.zeros((h, w), dtype=np.float32)
        self._env_structural_mask = np.zeros((h, w), dtype=bool)
        self._env_interior_clearable = np.zeros((h, w), dtype=bool)
        self._env_interior_clearable[20, 20] = True
        self._env_added_mask = np.zeros((h, w), dtype=bool)
        self._env_cleared_mask = np.zeros((h, w), dtype=bool)
        self._env_close_hit_counts = np.zeros((h, w), dtype=np.int32)
        self._env_static_hit_counts = np.zeros((h, w), dtype=np.int32)
        self._env_free_ray_counts = np.zeros((h, w), dtype=np.uint8)
        self._env_last_save_ts = 0.0
        self._env_last_nav2_sync_ts = 0.0
        self._env_last_reconcile_ts = 0.0
        self._env_last_reconcile_sig = None
        self._live_env_version = 1
        self._nav2_live_map_ver = 0
        self.saved = 0
        self.smap = {
            "h": h, "w": w, "res": res, "ox": 0.0, "oy": 0.0,
            "free": np.ones((h, w), dtype=bool),
            "occ": np.zeros((h, w), dtype=bool),
        }

    def get_logger(self): return _DummyLogger()
    def _ensure_live_env_grid(self, _smap): return True
    def _laser_offset(self): return (0.0, 0.0)
    def _env_yaml_path(self): return ""
    def _record_ir_discrepancies(self, *_a, **_k): pass
    def _maybe_persist_live_env(self, *_a, **_k):
        self.saved += 1
        return True


class _DummyFollower(PathFollowerMixin):
    def __init__(self, profile="edge"):
        self.motion_profile = profile


class TestFixAAndCNavigation(unittest.TestCase):
    def test_wp_already_passed_or_covered(self):
        tr = CleanedAreaTracker({"width": 80, "height": 80, "resolution": 0.05, "origin": [0.0, 0.0, 0.0]})
        tr.stamp_pose(1.00, 1.00, 0.0)
        tr.stamp_pose(1.20, 1.00, 0.0)
        wp = {"x": 1.20, "y": 1.00}
        nxt = {"x": 2.00, "y": 1.00}
        self.assertTrue(wp_already_passed_or_covered((1.10, 1.00), wp, nxt, tr, is_corner=False))
        self.assertFalse(wp_already_passed_or_covered((1.10, 1.00), wp, nxt, tr, is_corner=True))
        self.assertTrue(wp_already_passed_or_covered((1.15, 1.00), wp, nxt, tr, is_corner=True))
        self.assertTrue(wp_already_passed_or_covered((1.40, 1.00), wp, nxt, None, is_corner=False))
        self.assertFalse(wp_already_passed_or_covered((0.85, 1.00), wp, nxt, None, is_corner=False))
        self.assertFalse(stripe_goal_already_covered(None, [1.20, 1.00, 0.0], (1.28, 1.00), goal_yaw=0.0, is_corner=False))
        tr.stamp_pose(1.30, 1.00, 0.0)
        self.assertTrue(stripe_goal_already_covered(tr, [1.20, 1.00, 0.0], (1.28, 1.00), goal_yaw=0.0, is_corner=False))
        self.assertFalse(stripe_goal_already_covered(tr, [1.20, 1.00, 0.0], (1.28, 1.00), goal_yaw=0.0, is_corner=True))

    def test_chain_absorbs_micro_jogs(self):
        wps = [
            {"x": 4.59, "y": 18.43, "phase": "edge", "action": "drive"},
            {"x": 4.59, "y": 18.49, "phase": "edge", "action": "drive"},
            {"x": 4.61, "y": 18.49, "phase": "edge", "action": "drive"},
            {"x": 4.61, "y": 18.80, "phase": "edge", "action": "drive"},
        ]
        t_idx, _via, end_c = MissionReplanMixin._chain_straight_drive_run(wps, 0)
        self.assertEqual(t_idx, 3)
        self.assertFalse(end_c)

    def test_driver_goal_overshot_or_close(self):
        drv = _DummyFollower("edge")
        ps_mid = {"has_yaw": False, "mid_goal": True, "min_dist_goal": 0.50}
        self.assertFalse(drv._goal_overshot_or_close(ps_mid, 0.16))
        self.assertFalse(drv._goal_overshot_or_close(ps_mid, 0.18))
        self.assertTrue(drv._goal_overshot_or_close(ps_mid, 0.21))
        self.assertTrue(drv._goal_overshot_or_close({"has_yaw": False, "mid_goal": True, "min_dist_goal": 0.50}, 0.10))
        ps_end = {"has_yaw": False, "mid_goal": False, "min_dist_goal": 0.50}
        self.assertFalse(drv._goal_overshot_or_close(ps_end, 0.10))
        self.assertTrue(drv._goal_overshot_or_close(ps_end, 0.15))

    def test_advance_after_skipped_corner_preserves_edge_reengage(self):
        ring = [
            {"x": 0.0, "y": 0.0, "action": "drive", "phase": "edge"},
            {"x": 4.65, "y": 17.17, "action": "drive", "phase": "edge", "corner": "inside"},
            {"x": 4.60, "y": 17.17, "action": "reverse", "phase": "edge_rev"},
            {"x": 4.60, "y": 17.17, "action": "rotate", "phase": "edge"},
            {"x": 4.65, "y": 17.52, "action": "drive", "phase": "edge_reengage"},
            {"x": 4.65, "y": 18.41, "action": "drive", "phase": "edge"},
        ]
        self.assertEqual(MissionReplanMixin._advance_after_skipped_corner(ring, 1), 4)


class TestFixBCloseRangeLiveEnv(unittest.TestCase):
    def test_close_hits_trusted_gate(self):
        self.assertFalse(live_env_scan_trusted(0.14, 0.025, 0.42, ray_blocked_frac=0.35))
        self.assertTrue(live_env_close_hits_trusted(0.14, 0.025, 0.42))
        self.assertFalse(live_env_close_hits_trusted(0.14, 0.055, 0.42))
        self.assertFalse(live_env_close_hits_trusted(0.14, 0.025, 0.42, drift_streak=2))

    def test_close_hits_only_adds_hits_without_clearing_furniture(self):
        drv = _DummyDriver()
        ranges = [3.0] * 360
        for d in range(85, 95):
            ranges[d] = 0.80
        drv._update_live_env_from_scan(drv.smap, ranges, 1.0, 1.0, 0.0, close_hits_only=True)
        hit_r = (40 - 1) - int(round(1.80 / 0.05))
        self.assertAlmostEqual(float(drv._env_log_odds[hit_r, 20]), 1.15, places=2)
        self.assertEqual(float(drv._env_log_odds[20, 20]), 0.0)
        drv._update_live_env_from_scan(drv.smap, ranges, 1.0, 1.0, 0.0, close_hits_only=True)
        self.assertGreaterEqual(float(drv._env_log_odds[hit_r, 20]), 2.2)

    def test_reconcile_throttle_is_2_0s(self):
        drv = _DummyDriver()
        now = time.monotonic()
        drv._env_last_save_ts = now - 1.5
        self.assertTrue(drv._reconcile_throttle_skip(now, False))
        drv._env_last_save_ts = now - 2.5
        self.assertFalse(drv._reconcile_throttle_skip(now, False))


class _DummyHazardActions(BumperTapActionsMixin):
    def __init__(self):
        self.amcl_pose = [1.0, 2.0, 0.0]
        self.last_ranges = [2.0] * 360
        for d in range(285, 340):
            self.last_ranges[d] = 0.40
        self.rotate_done_ev = threading.Event()
        self.stalled_ev = threading.Event()
        self.snag_ev = threading.Event()
        self.bumper_ev = threading.Event()
        self.motion_profile = "edge"
        self.stamped = None
        self.backed = None
        self.sent_cmds = []
        self.cleared = False
        self.edge_hold = 0.0

    def get_logger(self): return _DummyLogger()
    def _maybe_set_edge_hold(self, hold_m, active): self.edge_hold = hold_m if active else 0.0
    def _stamp_confirmed_obstacle_to_live_env(self, pts): self.stamped = pts
    def _send_back_wait(self, dist_m, timeout_s=3.5): self.backed = dist_m; return True
    def _min_lidar_sector(self, ranges, lo, hi, lds_min_m=0.14, lds_max_m=5.05): return min(ranges[d % 360] for d in range(lo, hi + 1))
    def _send_line(self, cmd): self.sent_cmds.append(cmd)
    def _wait_motion_ev(self, _ev, _tout, **_kw): return True
    def _clear_costmaps(self, **_k): self.cleared = True


class TestFixDTerrainHazard(unittest.TestCase):
    def test_transient_spikes_and_converging_relock_do_not_trip(self):
        # Normal flat floor driving
        ok, _, _ = eval_terrain_hazard({"tier": 1, "dpos": 0.02, "dyaw_deg": 1.5, "cur_err": 0.04, "best_err": 0.03}, [], 10.0, 0.05, 0.0, 0.5)
        self.assertFalse(ok)
        # Single-scan translational spike followed by clean scan clears window
        ok_spk, _, win = eval_terrain_hazard({"tier": 1, "dpos": 0.25, "dyaw_deg": 1.0, "cur_err": 0.100, "best_err": 0.012}, [], 10.0, 0.05, 0.0, 0.5)
        self.assertFalse(ok_spk)
        self.assertEqual(len(win), 1)
        ok_clr, _, win = eval_terrain_hazard({"tier": 1, "dpos": 0.01, "dyaw_deg": 0.5, "cur_err": 0.018, "best_err": 0.012}, win, 10.2, 0.05, 0.0, 0.5)
        self.assertFalse(ok_clr)
        self.assertEqual(win, [])
        # Single-scan tilt blip does not trip
        ok_tilt, _, _ = eval_terrain_hazard({"tier": 1, "dpos": 0.05, "dyaw_deg": 1.0, "cur_err": 0.05, "best_err": 0.03}, [], 10.0, 0.03, 0.0, 4.5)
        self.assertFalse(ok_tilt)
        # Clamped Tier-1 post-undock convergence sequence does not trip
        win = []
        for t, dpos in ((10.0, 0.25), (10.2, 0.17), (10.4, 0.09), (10.6, 0.01)):
            ok_conv, _, win = eval_terrain_hazard({"tier": 1, "dpos": dpos, "dyaw_deg": 1.0, "cur_err": 0.09, "best_err": 0.02}, win, t, 0.05, 0.0, 0.0)
            self.assertFalse(ok_conv)
        self.assertEqual(win, [])
        # Poor LIDAR match or stationary -> no false positive
        ok_bad, _, _ = eval_terrain_hazard({"tier": 1, "dpos": 0.12, "dyaw_deg": 15.0, "cur_err": 0.25, "best_err": 0.14}, [], 10.0, 0.05, 0.0, 5.0)
        ok_idle, _, _ = eval_terrain_hazard({"tier": 1, "dpos": 0.12, "dyaw_deg": 15.0, "cur_err": 0.08, "best_err": 0.03}, [], 10.0, 0.0, 0.0, 5.0)
        self.assertFalse(ok_bad or ok_idle)

    def test_sustained_slip_and_tilt_climb_trigger(self):
        # Sustained translational slip over 3 scans spanning 0.70s
        win = []
        r1 = eval_terrain_hazard({"tier": 1, "dpos": 0.05, "dyaw_deg": 2.0, "cur_err": 0.06, "best_err": 0.03}, win, 10.0, 0.05, 0.0, 0.5)
        r2 = eval_terrain_hazard({"tier": 1, "dpos": 0.05, "dyaw_deg": 2.0, "cur_err": 0.06, "best_err": 0.03}, r1[2], 10.35, 0.05, 0.0, 0.5)
        r3 = eval_terrain_hazard({"tier": 1, "dpos": 0.05, "dyaw_deg": 2.0, "cur_err": 0.06, "best_err": 0.03}, r2[2], 10.7, 0.05, 0.0, 0.5)
        self.assertFalse(r1[0] or r2[0])
        self.assertTrue(r3[0])
        self.assertIn("sustained_slip", r3[1])
        self.assertEqual(r3[2], [])
        # Sustained straight-driving yaw slip over 3 scans spanning 0.70s
        win = []
        for t in (10.0, 10.35, 10.7):
            ok_yaw, yaw_reason, win = eval_terrain_hazard({"tier": 1, "dpos": 0.02, "dyaw_deg": 9.0, "cur_err": 0.06, "best_err": 0.03}, win, t, 0.05, 0.0, 0.0)
        self.assertTrue(ok_yaw)
        self.assertIn("sustained_slip", yaw_reason)
        # Sustained tilt-assisted climb over 2 scans spanning 0.35s
        t1 = eval_terrain_hazard({"tier": 1, "dpos": 0.04, "dyaw_deg": 1.0, "cur_err": 0.05, "best_err": 0.03}, [], 10.0, 0.03, 0.0, 4.5)
        t2 = eval_terrain_hazard({"tier": 1, "dpos": 0.04, "dyaw_deg": 1.0, "cur_err": 0.05, "best_err": 0.03}, t1[2], 10.35, 0.03, 0.0, 4.5)
        self.assertFalse(t1[0])
        self.assertTrue(t2[0])
        self.assertIn("sustained_tilt", t2[1])

    def test_turning_post_turn_and_capped_spike_do_not_trip(self):
        # Progressive heading relock during active turn must not trip sustained yaw slip
        win = []
        for t in (10.0, 10.35, 10.7):
            ok_turn, _, win = eval_terrain_hazard({"tier": 1, "dpos": 0.02, "dyaw_deg": -12.0, "cur_err": 0.09, "best_err": 0.032}, win, t, 0.08, 0.12, 0.0)
            self.assertFalse(ok_turn)
        # Zero/tiny translation post-turn yaw relock near dock must not trip
        ok1, _, win = eval_terrain_hazard({"tier": 1, "dpos": 0.0, "dyaw_deg": -13.0, "cur_err": 0.082, "best_err": 0.010}, [], 10.0, 0.05, 0.10, 0.0)
        ok2, _, _ = eval_terrain_hazard({"tier": 1, "dpos": 0.025, "dyaw_deg": -5.0, "cur_err": 0.040, "best_err": 0.011}, win, 10.25, 0.05, 0.0, 0.0)
        self.assertFalse(ok1 or ok2)
        # Per-sample cap keeps a single spike + 2 small scans below threshold (0.075 + 0.03 + 0.03 = 0.135 < 0.14)
        win = []
        for t, dpos in ((10.0, 0.25), (10.3, 0.03), (10.6, 0.03)):
            ok_cap, _, win = eval_terrain_hazard({"tier": 1, "dpos": dpos, "dyaw_deg": 1.0, "cur_err": 0.08, "best_err": 0.02}, win, t, 0.05, 0.0, 0.0)
            self.assertFalse(ok_cap)

    def test_snag_escape_marks_3_pts_backs_rotates_and_forces_nav2(self):
        drv = _DummyHazardActions()
        ctx = {"is_snag": True, "consec": 1, "max_back": 0.25}
        force_nav2, ec_handled, _, _ = drv._exec_non_grazing_action(ctx)
        self.assertTrue(force_nav2)
        self.assertFalse(ec_handled)
        self.assertEqual(len(drv.stamped), 3)
        from chassis_geom import chassis_front_x_m
        self.assertEqual(drv.stamped, terrain_hazard_points(1.0, 2.0, 0.0, ahead_m=chassis_front_x_m(None) + 0.025))
        self.assertAlmostEqual(drv.backed, 0.16, places=3)
        self.assertTrue(drv.cleared)
        self.assertTrue(any(c.startswith("#ROTATE_REL ") and float(c.split()[1]) > 0 for c in drv.sent_cmds))


class _PrimitiveHarness(CornerRotateMixin, MotionPrimitivesMixin):
    def __init__(self):
        self.engaged = self.auto_mode = self.sock = True
        self.wheel_drops = False
        self.esp_mode = 0
        self.vx = self.vth = 0.0
        self.amcl_pose = [0.0, 0.0, 0.0]
        self.odom_x = self.odom_y = self.odom_th = 0.0
        self.last_ranges = [0.25] * 360
        self.kinematics = {"wall_sensor_zero_mm": 50.0, "turret_to_front_m": 0.245, "d_front_x": 0.1525, "d_half_w": 0.168}
        self._last_chamfer_run_ts = self._last_bump_ts = 0.0
        self._in_corner_maneuver = False
        self.sent = []
        for n in ("goal_cancel_ev", "rotate_done_ev", "move_done_ev", "stalled_ev", "bumper_ev", "obstacle_ev", "snag_ev", "uart_fault_ev", "uart_recovered_ev"):
            setattr(self, n, threading.Event())

    def get_logger(self):
        return _DummyLogger()

    def _send_line(self, line: str):
        self.sent.append(line)
        return True

    def _wait_fresh_scan(self, timeout=1.0):
        return list(self.last_ranges)

    def _stationary_pose_fix(self, *a, **kw):
        return {"ok": True}

    def _wait_motion_ev(self, ev, timeout_s=2.0, **kw):
        return "cancelled" if self.goal_cancel_ev.is_set() else "done"


class _GuardHarness(LocalizationMixin):
    def __init__(self):
        self.esp_mode = 1
        self.busy_maneuver = None
        self._in_corner_maneuver = False
        self._last_corner_maneuver_end_ts = 0.0
        self._last_terrain_hazard_ts = 0.0
        self._last_bump_ts = 0.0
        self.tilt_pitch_deg = self.tilt_roll_deg = 0.0
        self.vx = 0.05
        self.vth = 0.0
        self._terrain_slip_win = [(9.8, 0.02, 10.0)]
        self.goal_cancel_ev = threading.Event()
        self.snag_ev = threading.Event()
        self.move_done_ev = threading.Event()
        self.sent = []

    def get_logger(self):
        return _DummyLogger()

    def _send_line(self, line: str):
        self.sent.append(line)


class TestLiveNavigationRecoveryGuards(unittest.TestCase):
    def test_zone_live_env_sig_is_json_serializable(self):
        base = np.full((20, 20), 254, dtype=np.uint8)
        live = np.array(base, copy=True)
        live[8:12, 8:12] = 0
        meta = {"resolution": 0.05, "origin": [0.0, 0.0, 0.0]}
        poly = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        with tempfile.TemporaryDirectory() as td:
            bp, lp = os.path.join(td, "map.pgm"), os.path.join(td, "live.pgm")
            Image.fromarray(base, mode="L").save(bp, format="PPM")
            Image.fromarray(live, mode="L").save(lp, format="PPM")
            sig = zone_live_env_sig(bp, lp, poly, meta)
        self.assertIsInstance(sig, tuple)
        self.assertIsInstance(sig[2], str)
        self.assertEqual(json.loads(json.dumps(sig))[2], sig[2])

    def test_primitives_clear_stale_goal_cancel_ev(self):
        p = _PrimitiveHarness()
        p.goal_cancel_ev.set()
        rot = p.execute_rotate_primitive(0.0, wait_scan=False)
        self.assertTrue(rot["success"])
        self.assertFalse(p.goal_cancel_ev.is_set())
        p.goal_cancel_ev.set()
        mv = p.execute_move_primitive(0.08, 0.06)
        self.assertEqual(mv["status"], "done")
        self.assertFalse(p.goal_cancel_ev.is_set())
        p.goal_cancel_ev.set()
        cc = p.execute_corner_creep(target_gap_m=0.012)
        self.assertTrue(cc["success"])
        self.assertFalse(p.goal_cancel_ev.is_set())

    def test_guard_hazard_respects_cancel_and_scan_vth(self):
        g = _GuardHarness()
        g._terrain_slip_win = [(9.3, 0.02, 10.0), (9.65, 0.02, 10.0)]
        res = {"tier": 1, "dpos": 0.02, "dyaw_deg": 10.0, "cur_err": 0.06, "best_err": 0.03}
        g._check_terrain_hazard_from_guard(res, 10.0, abs_vth=0.12)
        self.assertFalse(g.snag_ev.is_set())
        g.goal_cancel_ev.set()
        g._terrain_slip_win = [(9.3, 0.06, 2.0), (9.65, 0.06, 2.0)]
        g._check_terrain_hazard_from_guard({"tier": 1, "dpos": 0.06, "dyaw_deg": 2.0, "cur_err": 0.10, "best_err": 0.02}, 10.0, abs_vth=0.0)
        self.assertFalse(g.snag_ev.is_set())
        self.assertEqual(g._terrain_slip_win, [])

    def test_guard_clears_slip_window_when_ineligible_or_clean(self):
        g = _GuardHarness()
        g.esp_mode = 0
        g._terrain_slip_win = [(9.3, 0.06, 2.0)]
        g._check_terrain_hazard_from_guard({"tier": 1, "dpos": 0.06, "dyaw_deg": 2.0, "cur_err": 0.08, "best_err": 0.02}, 10.0, abs_vth=0.0)
        self.assertEqual(g._terrain_slip_win, [])
        g._terrain_slip_win = [(9.3, 0.06, 2.0)]
        g._update_drift_streak({"cur_err": 0.02}, False)
        self.assertEqual(g._terrain_slip_win, [])


def _make_stripe_runner(pose_xy, calls: list, wait_calls: list):
    st = {"engaged": True, "wheel_drops": False, "amcl": [pose_xy[0], pose_xy[1], 0.0], "vx": 0.0, "vth": 0.0, "vac_rpm": 8000, "brush_rpm": 1200}
    mgr = type("Mgr", (), {
        "is_running": lambda _s: True,
        "latest_status": st,
        "get_live_state": lambda _s, force=False: {"status": st, "nav_state": "navigating"},
        "send_nav_goal": lambda _s, *a, **kw: calls.append(("goal", a, kw)),
        "cancel_nav": lambda _s: calls.append(("cancel",)),
        "call_driver": lambda _s, m, p, b=None, **k: (calls.append(("call", p)), {"success": True})[1],
        "get_logger": lambda _s: _DummyLogger(),
    })()
    runner = CleanMissionRunner(mgr)
    runner._motors_desired_on = True
    runner._set_clean_motors = lambda *_a, **_k: None
    runner._waypoint_blocked_by_live_env = lambda _w, clearance_m=0.18: False
    runner._wait_nav_done = lambda **kw: (wait_calls.append(kw), "done:4")[1]
    return runner


def _drive_xy_bounds(wps: list) -> tuple:
    pts = [(w["x"], w["y"]) for w in wps if w.get("action", "drive") == "drive"]
    xs, ys = zip(*pts)
    return min(xs), max(xs), min(ys), max(ys)


class TestStepoverNotSkipped(unittest.TestCase):
    def test_lane_stepover_helper_and_early_done_guard(self):
        tr = CleanedAreaTracker({"width": 80, "height": 80, "resolution": 0.05, "origin": [0.0, 0.0, 0.0]})
        for sx in (1.00, 0.89, 0.78, 0.67, 0.56):
            tr.stamp_pose(sx, 2.24, math.pi)
        self.assertTrue(tr.brush_sweep_already_cleaned(0.89, 2.24, 0.67, 2.24, min_ratio=0.96))
        stripes = [
            {"x": 0.89, "y": 2.24, "yaw": math.pi / 2, "phase": "stripe", "action": "drive"},
            {"x": 0.89, "y": 2.24, "yaw": math.pi, "phase": "stripe_turn", "action": "rotate"},
            {"x": 0.67, "y": 2.24, "yaw": math.pi, "phase": "stripe", "action": "drive"},
            {"x": 0.67, "y": 2.24, "yaw": -math.pi / 2, "phase": "stripe_turn", "action": "rotate"},
            {"x": 0.67, "y": 0.04, "yaw": -math.pi / 2, "phase": "stripe", "action": "drive"},
        ]
        self.assertTrue(is_lane_stepover(stripes, 2, (0.89, 2.24), math.pi, tracker=tr))
        self.assertFalse(is_lane_stepover(stripes, 0, (0.89, 0.04), math.pi / 2, tracker=tr))
        self.assertFalse(is_lane_stepover(stripes, 4, (0.67, 2.24), -math.pi / 2, tracker=tr))
        tr.stamp_pose(0.67, 2.24, -math.pi / 2)
        tr.stamp_pose(0.67, 2.10, -math.pi / 2)
        short_done = stripes[:4] + [{"x": 0.67, "y": 2.10, "yaw": -math.pi / 2, "phase": "stripe", "action": "drive"}]
        self.assertFalse(is_lane_stepover(short_done, 2, (0.89, 2.24), math.pi, tracker=tr))
        self.assertFalse(stripe_goal_already_covered(tr, [0.83, 2.14, math.pi], (0.67, 2.24), goal_yaw=math.pi, is_corner=True))

    def test_stripe_stepover_not_skipped_and_orphan_rotate_skipped(self):
        tr = CleanedAreaTracker({"width": 80, "height": 80, "resolution": 0.05, "origin": [0.0, 0.0, 0.0]})
        for sx in (1.00, 0.89, 0.78, 0.67, 0.56):
            tr.stamp_pose(sx, 2.24, math.pi)
        self.assertTrue(tr.brush_sweep_already_cleaned(0.89, 2.24, 0.67, 2.24, min_ratio=0.96))
        calls, wait_calls = [], []
        runner = _make_stripe_runner((0.89, 2.24), calls, wait_calls)
        rs = {"tracker": tr, "vacuum": True, "brush": True, "step_done": 0, "total_steps": 6}
        stripes = [
            {"x": 0.89, "y": 0.04, "yaw": math.pi / 2, "phase": "stripe", "action": "drive"},
            {"x": 0.89, "y": 2.24, "yaw": math.pi, "phase": "stripe_turn", "action": "rotate"},
            {"x": 0.67, "y": 2.24, "yaw": math.pi, "phase": "stripe", "action": "drive"},
            {"x": 0.67, "y": 2.24, "yaw": -math.pi / 2, "phase": "stripe_turn", "action": "rotate"},
            {"x": 0.67, "y": 0.04, "yaw": -math.pi / 2, "phase": "stripe", "action": "drive"},
        ]
        ctx = {"idx": 2, "rec_tries": 0, "consec_fail": 0}
        self.assertTrue(runner._exec_stripe_step(rs, ctx, stripes, 0, "Entryway", runner.mgr.latest_status, False))
        self.assertEqual(len(wait_calls), 1)
        self.assertTrue(wait_calls[0]["is_corner"])
        self.assertEqual(ctx["idx"], 3)
        calls2, wait_calls2 = [], []
        runner2 = _make_stripe_runner((0.89, 2.24), calls2, wait_calls2)
        end_stub = [
            {"x": 0.89, "y": 2.24, "yaw": math.pi, "phase": "stripe_turn", "action": "rotate"},
            {"x": 0.67, "y": 2.24, "yaw": math.pi, "phase": "stripe", "action": "drive"},
        ]
        ctx2 = {"idx": 0, "rec_tries": 0, "consec_fail": 0}
        self.assertTrue(runner2._exec_stripe_step(rs, ctx2, end_stub, 0, "Entryway", runner2.mgr.latest_status, False))
        self.assertEqual(calls2, [])
        self.assertEqual(ctx2["idx"], 1)

    def test_uncleaned_brush_sweep_ahead_is_not_skipped_or_cut_short(self):
        tr = CleanedAreaTracker({"width": 80, "height": 80, "resolution": 0.05, "origin": [0.0, 0.0, 0.0]})
        tr.stamp_pose(1.00, 1.00, 0.0)
        self.assertFalse(tr.brush_sweep_already_cleaned(1.00, 1.00, 1.10, 1.00, min_ratio=0.95))
        self.assertFalse(stripe_goal_already_covered(tr, [1.00, 1.00, 0.0], (1.10, 1.00), goal_yaw=0.0, is_corner=False))
        calls, wait_calls = [], []
        runner = _make_stripe_runner((1.00, 1.00), calls, wait_calls)
        rs = {"tracker": tr, "vacuum": True, "brush": True, "step_done": 0, "total_steps": 1}
        ctx = {"idx": 0, "rec_tries": 0, "consec_fail": 0}
        stripes = [{"x": 1.10, "y": 1.00, "yaw": 0.0, "phase": "stripe", "action": "drive"}]
        self.assertTrue(runner._exec_stripe_step(rs, ctx, stripes, 0, "Entryway", runner.mgr.latest_status, False))
        self.assertEqual(len(wait_calls), 1)
        self.assertEqual(ctx["idx"], 1)

    def test_planned_stripes_symmetrically_inset_from_edging(self):
        arr = np.full((160, 160), 254, dtype=np.uint8)
        arr[:5, :] = arr[-5:, :] = arr[:, :5] = arr[:, -5:] = 0
        meta = {"width": 160, "height": 160, "resolution": 0.02, "origin": [0.0, 0.0, 0.0]}
        zones = [{"id": "r1", "name": "Room", "polygon": [[0.0, 0.0], [3.2, 0.0], [3.2, 3.2], [0.0, 3.2]]}]
        with tempfile.TemporaryDirectory() as td:
            mp = os.path.join(td, "map.pgm")
            Image.fromarray(arr, mode="L").save(mp, format="PPM")
            zp = plan_coverage(zones, meta, map_pgm=mp, keepout_pgm="", display_pgm="", live_env_pgm="", start_xy=(1.0, 1.0))["zone_plans"][0]
        ex0, ex1, ey0, ey1 = _drive_xy_bounds(zp["edge_waypoints"])
        sx0, sx1, sy0, sy1 = _drive_xy_bounds(zp["stripe_waypoints"])
        for gap in (sx0 - ex0, ex1 - sx1, sy0 - ey0, ey1 - sy1):
            self.assertGreaterEqual(gap, 0.16)
            self.assertLessEqual(gap, 0.27)


if __name__ == "__main__":
    unittest.main()
