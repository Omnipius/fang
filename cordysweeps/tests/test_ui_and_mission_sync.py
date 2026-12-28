# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for planner segment emission, UI preview sync, scan reprojection, and live-map catch-up."""

import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
import types
import unittest

import numpy as np
from PIL import Image

from driver_fixtures import FakeClock, make_behavior_driver
from ros_stubs import install_ros_stubs

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
install_ros_stubs()
import coverage_planner  # noqa: E402
import cordysweeps_driver  # noqa: E402
import web_status  # noqa: E402


def _segs_by_type(segs: list, seg_type: str) -> list:
    return [s for s in segs if s[2] == seg_type]


def _segs_for(preview: dict, zone_id: str, seg_type: str = None) -> list:
    out = [s for s in preview["segments"] if s[3] == zone_id]
    return out if seg_type is None else _segs_by_type(out, seg_type)


def _make_catchup_map(tmp: str):
    pgm = os.path.join(tmp, "map.pgm")
    h, w = 40, 40
    arr = np.full((h, w), 254, dtype=np.uint8)
    arr[0, :] = arr[-1, :] = arr[:, 0] = arr[:, -1] = 0
    Image.fromarray(arr, mode="L").save(pgm)
    with open(os.path.join(tmp, "map.yaml"), "w", encoding="utf-8") as yf:
        yf.write("image: map.pgm\nresolution: 0.05\norigin: [0.0, 0.0, 0.0]\n")
    occ = arr < 100
    return pgm, {
        "arr": arr, "pgm_path": pgm, "occ": occ, "free": arr >= 230,
        "dist_map": cordysweeps_driver.CordySweepsDriver._compute_dist_map(occ, 0.05),
        "res": 0.05, "ox": 0.0, "oy": 0.0, "h": h, "w": w,
    }


class UiAndMissionSyncTests(unittest.TestCase):
    @staticmethod
    def _is_furn_seg(seg) -> bool:
        return str(seg[2]).startswith("furniture") or seg[2] == "transit_furniture"

    @staticmethod
    def _build_indexed_plan(tmp: str) -> dict:
        arr = np.full((100, 100), 254, dtype=np.uint8)
        arr[0, :] = arr[-1, :] = arr[:, 0] = arr[:, -1] = 0
        arr[40:58, 40:58] = 0
        map_pgm = os.path.join(tmp, "m.pgm")
        Image.fromarray(arr, mode="L").save(map_pgm, format="PPM")
        zones = [{"id": "z1", "name": "Z1", "polygon": [[0.05, 0.05], [4.95, 0.05], [4.95, 4.95], [0.05, 4.95]]}]
        return coverage_planner.plan_coverage(zones, {"resolution": 0.05, "origin": [0.0, 0.0, 0.0]}, map_pgm=map_pgm, keepout_pgm="", display_pgm="", live_env_pgm="", start_xy=(0.5, 0.5))

    @staticmethod
    def _stripe_segs(segments: list) -> list:
        return [sg for sg in segments if sg[2] in ("stripe", "transit_stripe")]

    def test_planner_emits_indexed_uturn_and_furniture_segments(self):
        tmp = tempfile.mkdtemp()
        try:
            plan = self._build_indexed_plan(tmp)
            stripe_segs = self._stripe_segs(plan["segments"])
            sw_len = len(plan["zone_plans"][0]["stripe_waypoints"])
            self.assertTrue(stripe_segs)
            self.assertTrue(all(0 <= int(sg[4]) < sw_len for sg in stripe_segs), stripe_segs[:5])
            self.assertTrue(any(self._is_furn_seg(sg) for sg in plan["segments"]), {sg[2] for sg in plan["segments"]})
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_live_replan_updates_preview_segments_preserving_other_zones(self):
        runner = web_status.CleanMissionRunner.__new__(web_status.CleanMissionRunner)
        runner.active_phase = "edge"
        runner.mgr = types.SimpleNamespace(last_preview={
            "zone_plans": [{"zone_id": "lr"}, {"zone_id": "kt"}],
            "segments": [[[0, 0], [1, 0], "edge", "lr", 1], [[1, 0], [2, 0], "stripe", "lr", 1], [[5, 5], [6, 5], "edge", "kt", 1]],
        })
        zone_plans = [{"zone_id": "lr"}, {"zone_id": "kt"}]
        new_zp = {"zone_id": "lr", "_segments": [[[0, 0], [0.5, 0.5], "edge", "lr", 1], [[1, 1], [3, 1], "furniture", "lr", 1], [[2, 2], [4, 2], "stripe", "lr", 1]]}
        ring = [{"x": 0.0, "y": 0.0, "phase": "edge"}, {"x": 0.8, "y": 0.2, "phase": "edge"}, {"x": 1.6, "y": 0.2, "phase": "edge"}]
        runner._update_zone_preview_and_total(zone_plans, 0, new_zp, ring_override=ring)
        lr_edges = _segs_for(runner.mgr.last_preview, "lr", "edge")
        self.assertEqual(len(lr_edges), 2)
        self.assertEqual(lr_edges[0][1], [0.8, 0.2])
        self.assertEqual(len(_segs_for(runner.mgr.last_preview, "kt")), 1)
        runner.active_phase = "stripe"
        runner._update_zone_preview_and_total(zone_plans, 0, {"zone_id": "lr", "_segments": [[[9, 9], [9, 8], "stripe", "lr", 1]]})
        self.assertEqual(len(_segs_for(runner.mgr.last_preview, "lr", "edge")), 2)
        self.assertEqual(_segs_for(runner.mgr.last_preview, "lr", "stripe"), [[[9, 9], [9, 8], "stripe", "lr", 1]])

    def test_ui_phase_rank_prevents_early_hide_and_orphaned_uturns(self):
        with open(os.path.join(APP_DIR, "static", "app.js"), encoding="utf-8") as fh:
            src = fh.read()
        self.assertIn("function segPhaseRank(ph)", src)
        for token in (
            "edge: 0", "edge_rev: 0", "edge_reengage: 0", "transit: 0",
            "furniture: 1", "furniture_rev: 1", "furniture_reengage: 1", "transit_furniture: 1",
            "stripe: 2", "transit_stripe: 2",
        ):
            self.assertIn(token, src)
        self.assertIn("s.active_nav_path", src)

    def test_reproject_scan_uses_capture_odom_not_newer_live_yaw(self):
        drv = make_behavior_driver()
        drv.auto_mode = False
        drv.sock = None
        drv.kinematics = {"laser_x_offset": 0.0, "laser_y_offset": 0.0}
        drv._laser_offset = lambda: (0.0, 0.0)
        drv._broadcast_odom_tf = lambda stamp=None: None
        drv._update_amcl_from_tf = lambda: None
        drv.odom_x, drv.odom_y, drv.odom_th = 0.0, 0.0, math.pi / 2.0
        drv._last_scan_odom = (0.0, 0.0, 0.0)
        drv.last_ranges = [1.0] * 360
        drv._set_map_pose(0.0, 0.0, math.pi / 2.0, reproject_scan=True)
        self.assertAlmostEqual(drv.latest_scan_xy[0][0], 1.0, delta=0.01)
        self.assertAlmostEqual(drv.latest_scan_xy[0][1], 0.0, delta=0.01)

    def test_wait_nav_done_extends_deadline_while_robot_makes_progress(self):
        runner = web_status.CleanMissionRunner.__new__(web_status.CleanMissionRunner)
        runner.cancel_ev = threading.Event()
        runner._motors_desired_on = False
        polls = [0]

        def _moving_state(force=True):
            polls[0] += 1
            return {"nav_state": "done:4" if polls[0] >= 5 else "running", "status": {"engaged": True, "wheel_drops": False, "amcl": [0.25 * polls[0], 0.0, 0.0]}}

        runner.mgr = types.SimpleNamespace(get_live_state=_moving_state)
        with FakeClock():
            self.assertEqual(runner._wait_nav_done(timeout_s=0.45, goal_xy=(2.0, 0.0), max_progress_ext_s=3.0), "done:4")
        fake_t = [100.0]
        orig_mono, orig_sleep = web_status.time.monotonic, web_status.time.sleep
        web_status.time.monotonic = lambda: fake_t[0]
        web_status.time.sleep = lambda dt: fake_t.__setitem__(0, fake_t[0] + dt)
        try:
            runner.mgr = types.SimpleNamespace(get_live_state=lambda force=True: {"nav_state": "running", "status": {"engaged": True, "wheel_drops": False, "amcl": [0.0, 0.0, 0.0]}})
            self.assertEqual(runner._wait_nav_done(timeout_s=20.0, goal_xy=(2.0, 0.0), max_progress_ext_s=20.0), "timeout")
            self.assertLess(fake_t[0] - 100.0, 21.0)
        finally:
            web_status.time.monotonic, web_status.time.sleep = orig_mono, orig_sleep

    def test_ui_app_js_node_suite(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        mjs = os.path.abspath(os.path.join(os.path.dirname(__file__), "test_ui_app.mjs"))
        proc = subprocess.run([node, "--test", mjs], capture_output=True, text=True, timeout=20)
        self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)

    def test_live_env_catches_up_skipped_nav2_map_sync(self):
        tmp = tempfile.mkdtemp(prefix="neato_env_catchup_")
        try:
            drv = make_behavior_driver()
            for attr in ("_env_log_odds", "_env_structural_mask", "_env_occ_structural", "_env_wall_unk", "_env_wall_clearable", "_env_interior_clearable", "_env_added_mask", "_env_cleared_mask"):
                setattr(drv, attr, None)
            drv._live_env_version = drv._live_env_added_cells = drv._live_env_cleared_cells = 0
            drv.map_pgm_path, smap = _make_catchup_map(tmp)
            synced = []
            drv._sync_nav2_live_map_async = lambda p, force=False: synced.append((p, force))
            drv.nav_state, drv._nav2_live_map_ver = "navigating", 0
            sc = [float("inf")] * 360
            for dg in range(10, 45):
                sc[dg] = 0.70
            drv._env_last_save_ts = time.monotonic() - 20.0
            drv._env_last_nav2_sync_ts = time.monotonic()
            for _ in range(3):
                drv._update_live_env_from_scan(smap, sc, 0.50, 0.50, 0.0, force_save=False)
            self.assertGreater(drv._live_env_version, 0)
            self.assertEqual(len(synced), 0, synced)
            drv._env_last_nav2_sync_ts = time.monotonic() - 16.0
            drv._env_last_save_ts = time.monotonic()
            self.assertFalse(drv._update_live_env_from_scan(smap, sc, 0.50, 0.50, 0.0, force_save=False))
            self.assertEqual(len(synced), 1, synced)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_wait_nav_done_cancels_active_goal_on_timeout(self):
        runner = web_status.CleanMissionRunner.__new__(web_status.CleanMissionRunner)
        runner.cancel_ev = threading.Event()
        runner._motors_desired_on = False
        cancels, fake_t = [], [50.0]
        orig_mono, orig_sleep = web_status.time.monotonic, web_status.time.sleep
        web_status.time.monotonic = lambda: fake_t[0]
        web_status.time.sleep = lambda dt: fake_t.__setitem__(0, fake_t[0] + dt)
        try:
            runner.mgr = types.SimpleNamespace(
                get_live_state=lambda force=True: {"nav_state": "running", "status": {"engaged": True, "wheel_drops": False, "amcl": [0.0, 0.0, 0.0]}},
                cancel_nav=lambda: cancels.append(1),
            )
            self.assertEqual(runner._wait_nav_done(timeout_s=5.0, goal_xy=(2.0, 0.0), max_progress_ext_s=5.0), "timeout")
            self.assertEqual(len(cancels), 1)
        finally:
            web_status.time.monotonic, web_status.time.sleep = orig_mono, orig_sleep

    def test_ui_app_js_node_suite(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        mjs = os.path.abspath(os.path.join(os.path.dirname(__file__), "test_ui_app.mjs"))
        proc = subprocess.run([node, "--test", mjs], capture_output=True, text=True, timeout=20)
        self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)


if __name__ == "__main__":
    unittest.main()
