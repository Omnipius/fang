# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for furniture shift guards, localization teleport guards, fast turns, eco pause, and stripe arrival."""

import math
import os
import shutil
import sys
import tempfile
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
from driver import loc_guards  # noqa: E402
import furniture_map  # noqa: E402
import neato_driver  # noqa: E402
from web.cleaned_tracker import CleanedAreaTracker  # noqa: E402
from web.mission_eco import stripe_goal_already_covered, update_stationary_pause_eco  # noqa: E402
from web.mission_runner import CleanMissionRunner  # noqa: E402


def _room_with_rects(h, w, res, rects):
    arr = np.full((h, w), 254, dtype=np.uint8)
    arr[0:2, :] = arr[-2:, :] = arr[:, 0:2] = arr[:, -2:] = 0
    for r0, r1, c0, c1 in rects:
        arr[r0:r1, c0:c1] = 0
    occ, free = arr < 100, arr >= 230
    return {
        "arr": arr, "occ": occ, "free": free, "res": res,
        "ox": 0.0, "oy": 0.0, "h": h, "w": w,
        "dist_map": neato_driver.NeatoDriver._compute_dist_map(occ, res),
    }


def _struct_masks(smap, border=4):
    h, w = smap["h"], smap["w"]
    st = np.zeros((h, w), dtype=bool)
    st[:border, :] = st[-border:, :] = st[:, :border] = st[:, -border:] = True
    return st, smap["occ"] & st, smap["occ"] & (~st)


def _make_mock_runner():
    events = []
    mgr = types.SimpleNamespace(
        is_running=lambda: True,
        latest_status={"engaged": True, "wheel_drops": False, "amcl": [1.0, 1.0, 0.0], "vx": 0.0, "vth": 0.0, "vac_rpm": 8000, "brush_rpm": 1200},
        get_live_state=lambda force=False: {"status": mgr.latest_status, "nav_state": "navigating"},
        send_nav_goal=lambda *a, **kw: events.append(("goal", a, kw)),
        cancel_nav=lambda: events.append(("cancel",)),
        call_driver=lambda m, p, b=None, **k: (events.append(("call", p)), {"success": True})[1],
        get_logger=lambda: types.SimpleNamespace(info=lambda m: events.append(("info", m)), warning=lambda m: None, error=lambda m: None),
    )
    runner = CleanMissionRunner(mgr)
    runner._motors_desired_on = True
    runner._set_clean_motors = lambda on, vac, brush, reason="", force=False, count_eco=True: (
        setattr(runner, "_motors_desired_on", bool(on)),
        events.append(("motors", bool(on), reason)),
    )
    return runner, events


class V165FixesTests(unittest.TestCase):
    def test_ottoman_cannot_shift_onto_coffee_table_or_open_floor_or_border_graze(self):
        smap = _room_with_rects(80, 80, 0.05, [(30, 42, 20, 30), (30, 42, 36, 48)])
        islands = furniture_map.extract_furniture_islands(smap)
        self.assertEqual(len(islands), 2)
        st, occ_st, ic = _struct_masks(smap)

        smap2 = _room_with_rects(120, 120, 0.02, [(40, 72, 24, 44), (40, 72, 58, 90)])
        isl2 = furniture_map.extract_furniture_islands(smap2)
        st2, occ_st2, ic2 = _struct_masks(smap2, border=4)
        lo2 = np.zeros((120, 120), dtype=np.float32)
        lo2[40, 58:90] = -3.0
        lo2[40:72, 43:45] = 4.0
        rec_graze = furniture_map.reconcile_furniture_map(smap2, isl2, lo2, st2, occ_st2, ic2, live_clear_unmatched=True)
        self.assertEqual(rec_graze["shifted_islands"], [])

        lo_gap = np.zeros((80, 80), dtype=np.float32)
        lo_gap[30:42, 42:48] = -3.5
        lo_gap[30:42, 29:31] = 4.0
        open_free = np.zeros((80, 80), dtype=bool)
        open_free[30:42, 30:36] = True
        rec_block = furniture_map.reconcile_furniture_map(
            smap, islands, lo_gap, st, occ_st, ic, live_clear_unmatched=True, open_floor_free=open_free,
        )
        self.assertEqual(rec_block["shifted_islands"], [])

        rec_ovl = furniture_map.reconcile_furniture_map(
            smap, islands, lo_gap, st, occ_st, ic, live_clear_unmatched=True, open_floor_free=None,
        )
        self.assertEqual(rec_ovl["shifted_islands"], [])

    def test_genuine_shift_into_previously_free_floor_and_static_commit_open_floor_guard(self):
        smap = _room_with_rects(80, 80, 0.05, [(30, 42, 30, 42)])
        islands = furniture_map.extract_furniture_islands(smap)
        st, occ_st, ic = _struct_masks(smap)
        # Entire new target interior was previously seen free (frc >= 3),
        # while the new outer boundary gets crisp LIDAR hits (east/south/north).
        open_free = np.ones((80, 80), dtype=bool)
        lo = np.zeros((80, 80), dtype=np.float32)
        lo[30:42, 30:35] = -3.0
        lo[30:42, 42:49] = 3.5
        lo[30, 37:49] = 3.5
        lo[41, 37:49] = 3.5
        rec_real = furniture_map.reconcile_furniture_map(
            smap, islands, lo, st, occ_st, ic, live_clear_unmatched=True, open_floor_free=open_free,
        )
        self.assertEqual(len(rec_real["shifted_islands"]), 1)
        self.assertEqual((rec_real["shifted_islands"][0]["dr"], rec_real["shifted_islands"][0]["dc"]), (0, 7))

        # Static commit MUST also honor open_floor_free to reject a false shift onto empty floor
        tmp = tempfile.mkdtemp(prefix="v165_static_open_")
        try:
            map_pgm, disp_pgm = os.path.join(tmp, "map.pgm"), os.path.join(tmp, "map_display.pgm")
            Image.fromarray(smap["arr"], mode="L").save(map_pgm, format="PPM")
            Image.fromarray(smap["arr"], mode="L").save(disp_pgm, format="PPM")
            lo_fake = np.zeros((80, 80), dtype=np.float32)
            lo_fake[30:42, 30:35] = -3.0
            lo_fake[30:42, 48] = 3.5  # only far east edge hit; north/south open floor unhit!
            res = furniture_map.commit_furniture_updates_to_static(
                map_pgm, disp_pgm, smap, islands, lo_fake, st, occ_st, ic, open_floor_free=open_free,
            )
            self.assertFalse(res["committed"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_reconcile_2cm_grid_benchmark_is_fast(self):
        smap = _room_with_rects(1150, 342, 0.02, [(120, 152, 120, 152), (170, 202, 120, 152), (130, 190, 70, 102)])
        islands = furniture_map.extract_furniture_islands(smap)
        self.assertEqual(len(islands), 3)
        st, occ_st, ic = _struct_masks(smap, border=4)
        lo = np.zeros((1150, 342), dtype=np.float32)
        # Also trigger one island past min_fc so local-bbox isolation path is exercised
        lo[120:124, 120:152] = -3.0
        t0 = time.monotonic()
        rec = furniture_map.reconcile_furniture_map(smap, islands, lo, st, occ_st, ic, live_clear_unmatched=True)
        dt = time.monotonic() - t0
        self.assertEqual(rec["shifted_islands"], [])
        self.assertLess(dt, 0.50)

    def test_persist_throttle_skips_reconcile_and_stationary_fix_sets_no_persist(self):
        drv = make_behavior_driver()
        smap = _room_with_rects(40, 40, 0.05, [(15, 22, 15, 22)])
        called = []
        drv._env_log_odds = np.zeros((40, 40), dtype=np.float32)
        drv._env_last_save_ts = time.monotonic()
        drv._env_last_nav2_sync_ts = time.monotonic()
        drv._compute_live_env_masks = lambda free: (called.append("compute"), (np.zeros_like(free), np.zeros_like(free)))[1]
        drv._nav2_live_sync_due = lambda *a: False
        # Case 1: save_ok is False -> skip reconcile
        self.assertFalse(drv._maybe_persist_live_env(smap, smap["free"], force_save=False))
        self.assertEqual(called, [])
        # Case 2: save_ok is True but threshold signature unchanged within 15s -> skip reconcile
        drv._env_last_save_ts = time.monotonic() - 20.0
        drv._env_last_reconcile_ts = time.monotonic()
        drv._env_last_reconcile_sig = (0, 0)
        self.assertFalse(drv._maybe_persist_live_env(smap, smap["free"], force_save=False))
        self.assertEqual(called, [])
        # Case 3: threshold signature changes -> reconcile runs
        drv._env_log_odds[10, 10] = 3.0
        drv._env_added_mask = np.zeros((40, 40), dtype=bool)
        drv._env_cleared_mask = np.zeros((40, 40), dtype=bool)
        drv._maybe_persist_live_env(smap, smap["free"], force_save=False)
        self.assertEqual(called, ["compute"])

        persists = []
        drv._update_live_env_from_scan = lambda *a, **kw: persists.append(kw.get("allow_persist", True))
        drv._maybe_integrate_remap_2cm = lambda *a, **kw: None
        drv._maybe_update_env_after_fix(
            {"accept": False, "cur_err": 0.03, "cur_trim_err": 0.02, "cur_inlier": 0.8},
            smap, [1.5] * 360, (1.0, 1.0, 0.0), scan_seq=1,
        )
        self.assertEqual(persists, [False])

    def test_stationary_teleport_guards_clutter_reset_and_corridor_recovery(self):
        drv = make_behavior_driver()
        drv.motion_profile = "edge"
        drv._pending_rec_tf = None
        res2 = {
            "tier": 2, "best_x": 2.46, "best_y": 16.89, "best_yaw": -2.57,
            "cur_err": 0.179, "best_err": 0.093, "cur_trim_err": 0.15, "cur_inlier": 0.30, "best_inlier": 0.55,
        }
        nx, _, _, skip = drv._resolve_guard_step(3.64, 17.89, -1.31, 0.0, 0.0, 0.0, res2, True, 10.0)
        self.assertTrue(skip)
        self.assertAlmostEqual(nx, 3.64)

        res3 = {
            "tier": 3, "best_x": 1.63, "best_y": 18.14, "best_yaw": 2.68,
            "cur_err": 0.171, "best_err": 0.061, "cur_trim_err": 0.12, "cur_inlier": 0.45, "best_inlier": 0.65,
        }
        nx3, _, _, skip3 = drv._resolve_guard_step(3.18, 18.07, -0.51, 0.0, 0.0, 0.0, res3, True, 12.0)
        self.assertTrue(skip3)
        self.assertAlmostEqual(nx3, 3.18)

        # Tier-4 also requires 2-scan confirmation
        res4 = {
            "tier": 4, "best_x": 4.0, "best_y": 17.89, "best_yaw": -1.30,
            "cur_err": 0.30, "best_err": 0.04, "cur_trim_err": 0.25, "cur_inlier": 0.20, "best_inlier": 0.85,
        }
        _, _, _, skip4_1 = drv._resolve_guard_step(3.10, 17.89, -1.30, 0.0, 0.0, 0.0, res4, True, 15.0)
        self.assertTrue(skip4_1)

        # Realistic local clutter (0.16 < cur_err < 0.20, low trim, good inlier) does NOT advance streak
        drv._high_err_streak = 2
        drv._drift_fix_needed = True
        drv._update_drift_streak({"cur_err": 0.18, "cur_trim_err": 0.045, "cur_inlier": 0.55}, False)
        self.assertEqual(drv._high_err_streak, 2)
        self.assertFalse(drv._drift_fix_needed)
        self.assertTrue(loc_guards.is_local_clutter_only({"cur_err": 0.18, "cur_trim_err": 0.045, "cur_inlier": 0.55}))

        # Corridor longitudinal slip: cur_trim=0.020, cur_inlier=0.75 -> true pose best_inlier=0.95, best_trim=0.015 MUST pass
        self.assertTrue(loc_guards.tier2_wide_proof_ok(0.020, 0.75, {"best_inlier": 0.95, "best_trim_err": 0.015}, 0.02))
        # Bogus jump near clutter: weak gain MUST fail
        self.assertFalse(loc_guards.tier2_wide_proof_ok(0.040, 0.55, {"best_inlier": 0.60, "best_trim_err": 0.038}, 0.02))

    def test_corner_rotate_fast_clean_turns_and_bump_guard(self):
        drv = make_behavior_driver()
        fixes, rotates = [], []
        drv.motion_profile = "clean"
        drv._last_chamfer_run_ts = time.monotonic()
        drv._last_chamfer_err = 0.030
        drv._high_err_streak = 0
        drv._last_bump_ts = time.monotonic() - 10.0
        drv.vx = drv.vth = 0.0
        drv.esp_mode = 0
        drv._stationary_pose_fix = lambda label: fixes.append(label)
        drv._abort_status = lambda: None
        drv._send_rotate_and_wait = lambda yaw, tout: (rotates.append(yaw), "done")[1]

        drv._stop_and_pre_fix(wait_scan=True)
        self.assertEqual(fixes, [])
        # Recent bump forces pre_turn fix
        drv._last_bump_ts = time.monotonic()
        drv._stop_and_pre_fix(wait_scan=True)
        self.assertEqual(fixes, ["pre_turn"])

        fixes.clear()
        drv.amcl_pose = [0.0, 0.0, math.radians(3.8)]
        drv._post_turn_trim(0.0)
        self.assertEqual(rotates, [])
        self.assertEqual(fixes, ["post_turn"])

        fixes.clear()
        drv.amcl_pose = [0.0, 0.0, math.radians(5.5)]
        drv._post_turn_trim(0.0)
        self.assertEqual(len(rotates), 1)
        self.assertEqual(fixes, ["post_turn"])

        # >6 deg trim on clean runs post_trim verification scan
        fixes.clear()
        rotates.clear()
        drv.amcl_pose = [0.0, 0.0, math.radians(7.5)]
        drv._post_turn_trim(0.0)
        self.assertEqual(len(rotates), 1)
        self.assertEqual(fixes, ["post_turn", "post_trim"])

    @staticmethod
    def _make_pause_status_drv():
        drv = make_behavior_driver()
        drv.busy_maneuver, drv.nav_state, drv.tf_map_odom = None, "navigating", [0.0, 0.0, 0.0]
        drv.fuel_pct, drv.ext_pwr, drv.vext_v, drv.valid_rays, drv.lds_hz = 80.0, 0, 0.0, 200, 5.0
        drv._last_scan_ts, drv.vacuum_on, drv.brush_on, drv.vac_rpm, drv.brush_rpm = 0.0, True, True, 8000, 1200
        drv.wall_sensor_mm, drv.bumpers, drv.esp_wp_idx = 255.0, {}, 0
        drv.uart_fault_active, drv.uart_recoveries, drv.last_event = False, 0, ""
        drv.vx, drv.vth = 0.05, -0.12
        return drv

    @staticmethod
    def _is_motor_evt(evt, state_filter) -> bool:
        if evt[0] != "motors":
            return False
        return state_filter is None or evt[1] is state_filter

    @staticmethod
    def _motor_events(events: list, state_filter=None) -> int:
        return sum(1 for e in events if V165FixesTests._is_motor_evt(e, state_filter))

    def test_stationary_pause_via_poll_nav_step_no_thrash_and_slow_resume(self):
        st = self._make_pause_status_drv().get_status_dict()
        self.assertIn("vx", st)
        self.assertIn("vth", st)
        runner, events = _make_mock_runner()
        tr = CleanedAreaTracker({"width": 80, "height": 80, "resolution": 0.05, "origin": [0.0, 0.0, 0.0]})
        runner._poll_nav_step(tr, True, True, True, (2.0, 1.0), None, time.monotonic())
        self.assertTrue(runner._motors_desired_on)
        runner._stationary_pause_since = time.monotonic() - 5.5
        runner._poll_nav_step(tr, True, True, True, (2.0, 1.0), None, time.monotonic())
        self.assertFalse(runner._motors_desired_on)
        self.assertEqual(self._motor_events(events, False), 1)
        for _ in range(5):
            runner._poll_nav_step(tr, True, True, True, (2.0, 1.0), None, time.monotonic())
        self.assertFalse(runner._motors_desired_on)
        self.assertEqual(self._motor_events(events), 1)
        self._assert_slow_resume_from_anchor(runner, tr)

    def _assert_slow_resume_from_anchor(self, runner, tr):
        runner.mgr.latest_status.pop("vx", None)
        runner.mgr.latest_status.pop("vth", None)
        runner.mgr.latest_status["amcl"] = [1.035, 1.0, 0.0]
        runner._poll_nav_step(tr, True, True, True, (2.0, 1.0), None, time.monotonic())
        self.assertFalse(runner._motors_desired_on)
        runner.mgr.latest_status["amcl"] = [1.060, 1.0, 0.0]
        runner._poll_nav_step(tr, True, True, True, (2.0, 1.0), None, time.monotonic())
        self.assertTrue(runner._motors_desired_on)

    def test_short_segment_cleaned_heading_guard_and_bumper_guards(self):
        tr = CleanedAreaTracker({"width": 80, "height": 80, "resolution": 0.05, "origin": [0.0, 0.0, 0.0]})
        tr.stamp_pose(1.00, 1.00, 0.0)
        tr.stamp_pose(1.20, 1.00, 0.0)
        self.assertTrue(tr.is_short_segment_cleaned(1.05, 1.00, 1.25, 1.00, min_ratio=0.90))
        self.assertFalse(tr.is_short_segment_cleaned(1.05, 1.00, 1.65, 1.00, min_ratio=0.90))

        # Heading guard prevents premature crossed-end-plane when approaching opposite/curved
        tr_empty = CleanedAreaTracker({"width": 80, "height": 80, "resolution": 0.05, "origin": [0.0, 0.0, 0.0]})
        # Fix A: <=0.12m non-corner is already covered; verify heading guard prevents cross-plane skip at 0.18m.
        self.assertTrue(stripe_goal_already_covered(tr_empty, [1.26, 1.06, 0.0], (1.25, 1.00), goal_yaw=0.0))
        self.assertTrue(stripe_goal_already_covered(tr_empty, [1.42, 1.06, 0.0], (1.25, 1.00), goal_yaw=0.0))
        self.assertFalse(stripe_goal_already_covered(tr_empty, [1.42, 1.06, math.pi], (1.25, 1.00), goal_yaw=0.0))
        self.assertFalse(stripe_goal_already_covered(tr_empty, [1.26, 1.06, math.pi], (1.25, 1.00), goal_yaw=0.0, is_corner=True))

        # _exec_stripe_step skips already-cleaned short stub (stamp through endpoint so full brush sweep is cleaned)
        tr.stamp_pose(1.25, 1.00, 0.0)
        runner2, events2 = _make_mock_runner()
        runner2.mgr.latest_status["amcl"] = [1.07, 1.00, 0.0]
        runner2._waypoint_blocked_by_live_env = lambda w, clearance_m=0.18: False
        rs = {"tracker": tr, "vacuum": True, "brush": True, "step_done": 0, "total_steps": 2}
        ctx = {"idx": 0, "rec_tries": 0, "consec_fail": 0}
        stripes = [{"x": 1.25, "y": 1.00, "yaw": 0.0, "phase": "stripe", "action": "drive"}]
        ok = runner2._exec_stripe_step(rs, ctx, stripes, 0, "Kitchen", runner2.mgr.latest_status, False)
        self.assertTrue(ok)
        self.assertEqual(ctx["idx"], 1)
        self.assertFalse(any(e[0] == "goal" for e in events2))

        # Bumper early wall-stop on clean requires stripe ls_xy, front bumper, no turret/low-obs, and front LIDAR close
        drv = make_behavior_driver()
        drv.motion_profile = "clean"
        good = {"is_snag": False, "has_yaw": False, "ls_xy": (0.0, 0.0), "bmask": 6, "lidar_overshot": False, "dist_goal": 0.16, "edge_corner_stop_d": 0.15, "front_min": 0.34, "t_front": 0.245}
        self.assertTrue(drv._bumper_wall_stop_reached(good))
        self.assertFalse(drv._bumper_wall_stop_reached({**good, "ls_xy": None}))
        self.assertFalse(drv._bumper_wall_stop_reached({**good, "lidar_overshot": True}))
        self.assertFalse(drv._bumper_wall_stop_reached({**good, "bmask": 1}))  # side-only
        self.assertFalse(drv._bumper_wall_stop_reached({**good, "front_min": 1.2}))  # invisible low obstacle


if __name__ == "__main__":
    unittest.main()
