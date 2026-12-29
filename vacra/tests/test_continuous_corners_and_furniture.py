# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Regression tests for continuous chaining, furniture shift adaptation, inside corners, and mission metrics."""

import math
import os
import shutil
import sys
import tempfile
import threading
import time
import types
import unittest

import numpy as np
from PIL import Image

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from ros_stubs import install_ros_stubs  # noqa: E402

install_ros_stubs()
from driver_fixtures import make_behavior_driver  # noqa: E402
import furniture_map  # noqa: E402
import live_replan  # noqa: E402
from planner.live_map_prep import _merge_live_env  # noqa: E402
from planner.ring_cleaner import _extract_edge_loops, _smooth_micro_ledges  # noqa: E402
import room_partition  # noqa: E402
from web.mission_runner import CleanMissionRunner  # noqa: E402


def _make_room(h=80, w=80, r0=30, r1=42, c0=30, c1=42):
    arr = np.full((h, w), 254, dtype=np.uint8)
    arr[0:2, :] = arr[-2:, :] = arr[:, 0:2] = arr[:, -2:] = 0
    arr[r0:r1, c0:c1] = 0
    occ, free = arr < 100, arr >= 230
    return {"arr": arr, "occ": occ, "free": free, "res": 0.05, "ox": 0.0, "oy": 0.0, "h": h, "w": w}


def _make_runner_stub():
    mgr = types.SimpleNamespace(
        is_running=lambda: True,
        latest_status={"fuel_pct": 72.5, "wheel_drops": False, "engaged": True, "ext_pwr": 0},
        get_live_state=lambda force=False: {"status": mgr.latest_status, "nav_state": "idle"},
        call_driver=lambda *a, **k: {"success": True},
        cancel_nav=lambda: None,
        dock_with_reconnect=lambda **k: {"success": True},
        disengage=lambda: mgr.latest_status.clear(),
        mqtt_bridge=None,
        diag=types.SimpleNamespace(save_run=lambda rec: mgr._saved.append(rec)),
        _saved=[],
        get_logger=lambda: types.SimpleNamespace(info=lambda m: None, warning=lambda m: None, error=lambda m: None),
        last_motion_summary={},
    )
    return CleanMissionRunner(mgr)


class _SimpleTracker:
    def __init__(self, h=80, w=80):
        self.h, self.w, self.res, self.ox, self.oy = h, w, 0.05, 0.0, 0.0
        self.grid = np.zeros((h, w), dtype=bool)

    def _w2rc(self, x, y):
        return (self.h - 1) - int(round(y / self.res)), int(round(x / self.res))

    def cleaned_area_m2(self):
        return 0.0


class ContinuousCornersAndFurnitureTests(unittest.TestCase):
    def test_chain_straight_drive_run_chains_collinear_and_stops_at_corner_or_block(self):
        wps = [
            {"x": 0.0, "y": 0.0, "phase": "edge_reengage", "action": "drive"},
            {"x": 0.2, "y": 0.0, "phase": "edge", "action": "drive"},
            {"x": 1.2, "y": 0.0, "phase": "edge", "action": "drive", "mid_segment": True},
            {"x": 2.2, "y": 0.0, "phase": "edge", "action": "drive", "mid_segment": True},
            {"x": 3.0, "y": 0.1, "phase": "edge", "action": "drive", "corner": "inside"},
            {"x": 3.0, "y": 1.0, "phase": "edge", "action": "drive"},
        ]
        t_idx, via, end_corner = CleanMissionRunner._chain_straight_drive_run(wps, 0)
        self.assertEqual(t_idx, 4)
        self.assertTrue(end_corner)
        self.assertIn((0.0, 0.0), via)
        self.assertNotIn((1.2, 0.0), via)  # collinear mid_segment omitted

        # Truncate cleanly before a live-blocked waypoint.
        t_idx2, _, end_c2 = CleanMissionRunner._chain_straight_drive_run(
            wps, 0, blocked_fn=lambda w: w["x"] >= 2.2
        )
        self.assertEqual(t_idx2, 2)
        self.assertFalse(end_c2)

    def test_start_goal_skips_idle_stop_and_notifies_and_scales_timeout(self):
        drv = make_behavior_driver()
        sent = []
        notified = []
        drv.goal_thread = None
        drv.goal_lock = threading.Lock()
        drv._send_line = lambda cmd: (sent.append(cmd), True)[1]
        drv._notify_motion = lambda: notified.append(1)
        drv.execute_path_goal = lambda *a, **k: 4
        drv.start_goal(1.0, 0.0, 0.0, has_yaw=False)
        drv.goal_thread.join(timeout=2.0)
        self.assertNotIn("#STOP_WHEELS", sent)
        self.assertTrue(notified)
        ps = drv._init_path_state(4.0, 0.0, 0.0, False, 45.0, True, None, [(0.0, 0.0), (5.0, 0.0)], True)
        self.assertGreater(ps["eff_timeout"], 120.0)

    def test_live_map_prep_preserves_untouched_static_legs_and_clears_255(self):
        tmp = tempfile.mkdtemp(prefix="legs_sentinel_")
        try:
            arr = np.full((30, 30), 254, dtype=np.uint8)
            arr[0, :] = arr[-1, :] = arr[:, 0] = arr[:, -1] = 0
            legs = np.zeros((30, 30), dtype=bool)
            legs[10, 10] = True
            legs[12, 12] = True
            larr = arr.copy()
            larr[12, 12] = 255  # explicitly ray-cleared
            env_p = os.path.join(tmp, "map_live_plan.pgm")
            Image.fromarray(larr, mode="L").save(env_p, format="PPM")
            _free, _wall, out_legs, cleared = _merge_live_env(arr, arr >= 230, arr < 100, legs, env_p)
            self.assertTrue(bool(out_legs[10, 10]))
            self.assertFalse(bool(out_legs[12, 12]))
            self.assertTrue(bool(cleared[12, 12]))
            self.assertFalse(bool(cleared[10, 10]))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_35cm_shift_and_unmatched_live_clearing_and_static_hit_anchor(self):
        smap = _make_room(r0=30, r1=42, c0=30, c1=42)
        islands = furniture_map.extract_furniture_islands(smap)
        h, w = smap["h"], smap["w"]
        st = np.zeros((h, w), dtype=bool)
        st[:4, :] = st[-4:, :] = st[:, :4] = st[:, -4:] = True
        ic = smap["occ"] & (~st)

        # 35 cm (7-cell) horizontal shift
        lo = np.zeros((h, w), dtype=np.float32)
        lo[30:42, 30:35] = -3.0
        lo[30:42, 42:49] = 3.5
        lo[30, 37:49] = 3.5
        rec = furniture_map.reconcile_furniture_map(smap, islands, lo, st, smap["occ"] & st, ic, live_clear_unmatched=True)
        self.assertEqual(len(rec["shifted_islands"]), 1)
        self.assertEqual((rec["shifted_islands"][0]["dr"], rec["shifted_islands"][0]["dc"]), (0, 7))

        # Stationary furniture with real static_hit_counts does NOT drift on slight free noise
        lo_s = np.zeros((h, w), dtype=np.float32)
        lo_s[30:32, 30:42] = -2.2
        lo_s[31:43, 30:42] = 0.0
        shc = np.zeros((h, w), dtype=np.int32)
        shc[30:42, 30:42] = 4
        bdr, bdc, _g, _nh, _fc = furniture_map.match_island_shift(islands[0], lo_s >= 2.2, furniture_map.dilate_8(lo_s >= 2.2, 1), ic & (lo_s <= -1.8), st, static_hit_counts=shc)
        self.assertEqual((bdr, bdc), (0, 0))

        # Strongly ray-pierced unmatched static island is preserved on both live and static maps
        lo_p = np.zeros((h, w), dtype=np.float32)
        lo_p[30:42, 30:42] = -3.5
        rec_live = furniture_map.reconcile_furniture_map(smap, islands, lo_p, st, smap["occ"] & st, ic, live_clear_unmatched=True)
        rec_stat = furniture_map.reconcile_furniture_map(smap, islands, lo_p, st, smap["occ"] & st, ic, live_clear_unmatched=False)
        self.assertTrue(np.all(rec_live["arr"][30:42, 30:42] < 230))
        self.assertTrue(np.all(rec_stat["arr"][30:42, 30:42] < 230))

    def test_bumper_pinned_cell_survives_free_ray_decay(self):
        drv = make_behavior_driver()
        smap = _make_room(h=40, w=40, r0=15, r1=18, c0=15, c1=18)
        drv._env_log_odds = np.zeros((40, 40), dtype=np.float32)
        drv._env_interior_clearable = np.zeros((40, 40), dtype=bool)
        drv._env_bumper_pinned = np.zeros((40, 40), dtype=bool)
        drv._env_structural_mask = np.zeros((40, 40), dtype=bool)
        drv._stamp_pts_unlocked(smap, [(0.50, 0.50)], 2.5, pin_bumper=True)
        # row = 39 - 10 = 29, col = 10
        self.assertTrue(bool(drv._env_bumper_pinned[29, 10]))
        before = float(drv._env_log_odds[29, 10])
        drv._apply_scan_free_rays(0.0, 0.50, np.array([1.20], dtype=np.float32), np.array([1.0], dtype=np.float32), np.array([0.0], dtype=np.float32), np.array([True]), 0.0, 0.0, 20.0, 40, 40)
        self.assertAlmostEqual(float(drv._env_log_odds[29, 10]), before, places=4)

    def test_cancelled_mission_skips_static_commit_and_stripe_reversal(self):
        runner = _make_runner_stub()
        calls = []
        runner.mgr.call_driver = lambda m, p, b=None, **k: (calls.append(p), {"success": True})[1]
        runner._clear_ephemeral_live_env = lambda: calls.append("reset")
        runner._commit_or_clear_live_env({"entered_any_zone": True, "final_state": "cancelled"})
        self.assertNotIn("/internal/live_env/commit_furniture", calls)
        runner._commit_or_clear_live_env({"entered_any_zone": True, "final_state": "done"})
        self.assertIn("/internal/live_env/commit_furniture", calls)

        stripes = [
            {"x": 1.0, "y": 1.0, "yaw": 0.0, "action": "rotate", "phase": "stripe_turn"},
            {"x": 1.0, "y": 1.0, "yaw": 0.0, "action": "drive", "phase": "stripe"},
            {"x": 1.9, "y": 1.0, "yaw": 0.0, "action": "drive", "phase": "stripe"},
        ]
        rem = live_replan.filter_uncleaned_stripes(stripes, _SimpleTracker(), (2.0, 1.0))
        self.assertEqual(rem[0].get("action"), "drive")
        self.assertAlmostEqual(rem[0]["x"], 1.9)
        self.assertAlmostEqual(rem[0]["yaw"], math.pi, delta=0.05)

    def test_smooth_micro_ledge_multi_contour_and_partition_alignment(self):
        mask = np.ones((40, 40), dtype=bool)
        # Simulated Kitchen range micro-ledge: southbound -> 1.16-cell step -> southbound
        raw_ring = [(10.0, 10.0), (20.0, 10.0), (20.0, 11.16), (30.0, 11.16), (30.0, 25.0), (10.0, 25.0), (10.0, 10.0)]
        smoothed = _smooth_micro_ledges(raw_ring, mask, max_step=2.4)
        # The 1.16-cell horizontal ledge is replaced by an oblique segment (>= 3 cells).
        min_seg = min(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(smoothed[:-1], smoothed[1:]))
        self.assertGreater(min_seg, 2.5)

        two = np.zeros((30, 50), dtype=bool)
        two[4:16, 4:16] = True
        two[4:16, 30:42] = True
        loops = _extract_edge_loops(two, (10, 10), inside_shift_cells=0.26)
        self.assertEqual(len(loops), 2)

        lg = np.full((20, 20), -1, dtype=np.int32)
        lg[5:10, 5:10] = 0
        objs = room_partition._build_room_objects(lg, 1, {"resolution": 0.05, "origin": [0.0, 0.0, 0.0]})
        xs = [p[0] for p in objs[0]["polygon"]]
        self.assertAlmostEqual(min(xs), 0.225, delta=0.005)
        self.assertAlmostEqual(max(xs), 0.475, delta=0.005)

    def test_corner_creep_rear_backup_and_wall_stop_guards(self):
        drv = make_behavior_driver()
        drv.last_ranges = [0.2454 + 0.152] * 360  # 0.140 m short of target 0.012 m gap
        crept = []
        drv._do_corner_creep_drive = lambda d, *a: (crept.append(d), {"success": True, "crept_m": d, "status": "done"})[1]
        res = drv.execute_corner_creep(target_gap_m=0.012, max_creep_m=0.095)
        self.assertTrue(crept and crept[0] > 0.100, res)

        drv.last_ranges = [0.16] * 360
        # t_rear = d_rear_r (0.1836) + laser_x_offset (-0.0929) = 0.0907 m
        self.assertAlmostEqual(drv._rear_backup_for_bump(0.090, 0.090), 0.16 - (0.0907 + 0.04), places=4)
        drv.kinematics = {**drv.kinematics, "d_rear_r": 0.25, "laser_x_offset": 0.0}
        self.assertEqual(drv._rear_backup_for_bump(0.090, 0.090), 0.0)

        ctx = {"is_snag": False, "has_yaw": False, "dist_goal": 0.135, "edge_corner_stop_d": 0.18, "front_min": 0.60, "t_front": 0.2454}
        drv.motion_profile = "edge"
        self.assertFalse(drv._bumper_wall_stop_reached(ctx))
        ctx["front_min"] = 0.29
        self.assertTrue(drv._bumper_wall_stop_reached(ctx))

    def test_battery_end_pct_eco_transit_and_cancel_recharging(self):
        runner = _make_runner_stub()
        runner.active_zones = ["Kitchen"]
        runner.mgr.latest_status["fuel_pct"] = 68.4
        runner._finalize_mission_run({
            "run_id": "r1", "started_at": "2026-12-20T00:00:00Z", "final_state": "done",
            "final_msg": "Done", "step_done": 1, "total_steps": 1, "battery_start_pct": 85.0,
            "recharge_cycles": 0, "room_metrics": [], "tracker": _SimpleTracker(),
            "dock_after": True, "entered_any_zone": False, "fault_snapshot": None,
        })
        self.assertAlmostEqual(runner.mgr._saved[-1]["battery_end_pct"], 68.4, places=1)

        runner._eco_off_s, runner._eco_off_since, runner._motors_desired_on = 0.0, None, True
        runner._motors_turn_off("transit", True, time.monotonic(), count_eco=False)
        self.assertIsNone(runner._eco_off_since)

        with runner.lock:
            runner.state = "recharging"
        runner.cancel()
        self.assertEqual(runner.state, "stopping")

    def test_disconnect_beats_cancel_and_recovers_corner_action(self):
        drv = make_behavior_driver()
        drv.engaged = False
        drv.wheel_drops = False
        drv.goal_cancel_ev.set()
        self.assertEqual(drv._abort_status()["status"], "fault")

        runner = _make_runner_stub()
        attempts, recovered = [], []
        runner._exec_corner_action = lambda rs, act, wp, lbl: (attempts.append(1), {"success": len(attempts) >= 2, "status": "fault" if len(attempts) == 1 else "done"})[1]
        runner._recover_disconnect = lambda *a, **k: (recovered.append(1), True)[1]
        rs = {"vacuum": False, "brush": False}
        self.assertEqual(runner._run_corner_action_with_recovery(rs, "rotate", {"yaw": 0.0}, "Edge 3", "Kitchen"), "ok")
        self.assertEqual(len(recovered), 1)
        self.assertEqual(len(attempts), 2)

    def test_mid_edge_splice_blocks_duplicate_corner_and_guards_replan(self):
        runner = _make_runner_stub()
        ne_corner = {"x": 4.387, "y": 13.737, "phase": "edge", "action": "drive", "corner": "inside"}
        ne_rev = {"x": 4.387, "y": 13.672, "phase": "edge_rev", "action": "reverse"}
        ne_rot = {"x": 4.387, "y": 13.672, "phase": "edge", "action": "rotate"}
        ring = [
            {"x": 4.387, "y": 11.0, "phase": "edge", "action": "drive"},
            {"x": 4.387, "y": 12.5, "phase": "edge", "action": "drive"},
            ne_corner,
            ne_rev,
            ne_rot,
            {"x": 4.300, "y": 13.737, "phase": "edge", "action": "drive"},
            {"x": 3.300, "y": 13.737, "phase": "edge", "action": "drive"},
            {"x": 2.300, "y": 13.737, "phase": "edge", "action": "drive"},
            {"x": 1.300, "y": 13.737, "phase": "edge", "action": "drive"},
            {"x": 1.300, "y": 11.0, "phase": "edge", "action": "drive"},
            {"x": 4.387, "y": 11.0, "phase": "edge", "action": "drive"},
        ]
        # Immediately after rotate or on edge_reengage, splicing is blocked; valid edge drive allows immediate replan when env advances.
        self.assertFalse(runner._edge_replan_eligible(ring[5], 8, 7, 6, prev_wp=ne_rot))
        self.assertFalse(runner._edge_replan_eligible({"x": 4.2, "y": 13.7, "phase": "edge_reengage", "action": "drive"}, 8, 7, 6))
        self.assertFalse(runner._edge_replan_eligible(ring[6], 7, 7, 5, prev_wp=ring[5]))
        self.assertTrue(runner._edge_replan_eligible(ring[6], 8, 7, 5, prev_wp=ring[5]))

        # Even if _try_mid_edge_splice runs at ei=5 right after NE corner, a replan whose tail restarts at NE corner is rejected.
        runner._edge_waypoints_blocked_by_live_env = lambda wps: False
        runner._replan_single_zone = lambda zid, c_xy: {"edge_waypoints": list(ring)}
        runner._splice_mid_edge_replan = lambda *a, **k: [ne_corner, ne_rev, ne_rot] + ring[5:]
        runner._update_zone_preview_and_total = lambda *a, **k: None
        rs = {"zone_plans": [{"_planned_env_ver": 4}], "planned_env_ver": 0, "step_done": 5, "total_steps": len(ring)}
        new_ring, new_zp = runner._try_mid_edge_splice(rs, ring, 5, "kitchen", 0, (4.387, 11.0), (4.387, 13.672))
        self.assertIsNone(new_ring)
        self.assertIsNone(new_zp)

        # Anchor skips waypoints within 0.15 m of the just-completed corner (4.387, 13.737); default cur_env preserves _planned_env_ver.
        seen_anchors = []
        runner._splice_mid_edge_replan = lambda r, ei, ne, anc, end, **k: (seen_anchors.append(anc), ring[6:])[1]
        new_ring2, new_zp2 = runner._try_mid_edge_splice(rs, ring, 5, "kitchen", 0, (4.387, 11.0), (4.387, 13.672))
        self.assertIsNotNone(new_ring2)
        self.assertEqual(seen_anchors[0], (3.300, 13.737))
        self.assertEqual(new_zp2["_planned_env_ver"], 4)


if __name__ == "__main__":
    unittest.main()
