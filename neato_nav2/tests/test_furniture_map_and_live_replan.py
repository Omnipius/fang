# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for rigid furniture reconciliation, non-persistent live maps, and greedy replanning."""

import os
import shutil
import sys
import tempfile
import threading
import types
import unittest

import numpy as np
from PIL import Image

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from ros_stubs import install_ros_stubs  # noqa: E402

install_ros_stubs()
import coverage_planner  # noqa: E402
import furniture_map  # noqa: E402
import live_replan  # noqa: E402
import map_cleaner  # noqa: E402
import neato_driver  # noqa: E402


def _make_room_with_ottoman(h=80, w=80, r0=30, r1=42, c0=30, c1=42):
    arr = np.full((h, w), 254, dtype=np.uint8)
    arr[0:2, :] = 0
    arr[-2:, :] = 0
    arr[:, 0:2] = 0
    arr[:, -2:] = 0
    arr[r0:r1, c0:c1] = 0
    occ = arr < 100
    free = arr >= 230
    res = 0.05
    dmap = neato_driver.NeatoDriver._compute_dist_map(occ, res)
    return {"arr": arr, "occ": occ, "free": free, "dist_map": dmap, "res": res, "ox": 0.0, "oy": 0.0, "h": h, "w": w}


def _make_driver(map_pgm_path: str):
    drv = object.__new__(neato_driver.NeatoDriver)
    drv.map_pgm_path = map_pgm_path
    drv._env_lock = threading.Lock()
    drv._env_log_odds = None
    drv._env_added_mask = None
    drv._env_cleared_mask = None
    drv._env_structural_mask = None
    drv._env_interior_clearable = None
    drv._live_env_version = 0
    drv._live_env_added_cells = 0
    drv._live_env_cleared_cells = 0
    drv._live_plan_map_cache = None
    drv._live_plan_map_ver = -1
    drv._static_map_cache = None
    drv._env_last_save_ts = 0.0
    drv._env_last_nav2_sync_ts = 0.0
    drv.cli_load_map = None
    drv.get_logger = lambda: types.SimpleNamespace(info=lambda m: None, warning=lambda m: None)
    return drv


class _DummyTracker:
    def __init__(self, h=80, w=80, res=0.05, ox=0.0, oy=0.0):
        self.h = h
        self.w = w
        self.res = res
        self.ox = ox
        self.oy = oy
        self.grid = np.zeros((h, w), dtype=bool)

    def _w2rc(self, x, y):
        c = int(round((float(x) - self.ox) / self.res))
        r = (self.h - 1) - int(round((float(y) - self.oy) / self.res))
        return r, c

    def mark_rect(self, x0, y0, x1, y1):
        for r in range(self.h):
            wy = self.oy + (self.h - 1 - r) * self.res
            if not (y0 <= wy <= y1):
                continue
            for c in range(self.w):
                wx = self.ox + c * self.res
                if x0 <= wx <= x1:
                    self.grid[r, c] = True


class FurnitureMapAndLiveReplanTests(unittest.TestCase):
    def test_rigid_ottoman_relocation_preserves_area_and_opens_aisle(self):
        smap = _make_room_with_ottoman(r0=30, r1=42, c0=30, c1=42)
        islands = furniture_map.extract_furniture_islands(smap)
        self.assertEqual(len(islands), 1)
        orig_area = islands[0]["area"]

        h, w = smap["h"], smap["w"]
        structural = np.zeros((h, w), dtype=bool)
        structural[0:4, :] = True
        structural[-4:, :] = True
        structural[:, 0:4] = True
        structural[:, -4:] = True
        occ_st = smap["occ"] & structural
        interior_clr = smap["occ"] & (~structural)

        # Simulate ottoman shifted by (+2 rows, -1 col) with partial north/east side hits
        # and free through-rays along vacated north rows 30..31 and east cols 41.
        lo = np.zeros((h, w), dtype=np.float32)
        lo[30:32, 30:42] = -3.0
        lo[30:42, 41] = -3.0
        lo[42:44, 29:41] = 3.5
        lo[32:44, 29] = 3.5

        rec = furniture_map.reconcile_furniture_map(
            smap, islands, lo, structural, occ_st, interior_clr
        )
        self.assertEqual(len(rec["shifted_islands"]), 1)
        sh = rec["shifted_islands"][0]
        self.assertEqual((sh["dr"], sh["dc"]), (2, -1))
        self.assertEqual(int(np.sum(rec["shifted_occ"])), orig_area)
        # Vacated north edge is now free (254) and structural wall untouched
        self.assertTrue(np.all(rec["arr"][30:32, 30:42] >= 230))
        self.assertTrue(np.all(rec["arr"][0:2, :] == 0))
        # Shifted island uses canonical 205 interior + 1-cell 0 border (no hollow rims)
        self.assertTrue(np.all(rec["arr"][32:44, 29:41] < 230))
        self.assertTrue(np.all(rec["arr"][32, 29:41] == 0))
        self.assertTrue(np.all(rec["arr"][43, 29:41] == 0))
        self.assertTrue(np.all(rec["arr"][33:43, 30:40] == 205))
        # No bloat across the 50 cm west aisle (cols 19..28)
        self.assertTrue(np.all(rec["arr"][32:44, 19:29] >= 230))

    def test_static_furniture_island_never_deleted_on_negative_log_odds(self):
        smap = _make_room_with_ottoman(r0=30, r1=38, c0=30, c1=38)
        islands = furniture_map.extract_furniture_islands(smap)
        self.assertEqual(len(islands), 1)
        h, w = smap["h"], smap["w"]
        structural = np.zeros((h, w), dtype=bool)
        structural[0:4, :] = True
        structural[-4:, :] = True
        structural[:, 0:4] = True
        structural[:, -4:] = True
        lo = np.zeros((h, w), dtype=np.float32)
        lo[30:38, 30:38] = -5.0

        rec = furniture_map.reconcile_furniture_map(
            smap, islands, lo, structural, smap["occ"] & structural, smap["occ"] & (~structural)
        )
        self.assertEqual(rec["removed_islands"], [])
        self.assertTrue(np.all(rec["arr"][30:38, 30:38] < 230))

    def test_non_persistent_live_map_and_static_commit_updates_next_plan(self):
        tmp = tempfile.mkdtemp(prefix="furn_commit_")
        try:
            smap = _make_room_with_ottoman(r0=30, r1=42, c0=30, c1=42)
            map_pgm = os.path.join(tmp, "map.pgm")
            disp_pgm = os.path.join(tmp, "map_display.pgm")
            Image.fromarray(smap["arr"], mode="L").save(map_pgm, format="PPM")
            Image.fromarray(smap["arr"], mode="L").save(disp_pgm, format="PPM")

            # Place a stale live_env_delta.npy on disk and verify _ensure_live_env_grid ignores it
            delta_p = os.path.join(tmp, "live_env_delta.npy")
            stale = np.full((smap["h"], smap["w"]), 5.0, dtype=np.float32)
            np.save(delta_p, stale)

            drv = _make_driver(map_pgm)
            self.assertTrue(drv._ensure_live_env_grid(smap))
            self.assertEqual(float(np.max(np.abs(drv._env_log_odds))), 0.0)

            # Apply shifted ottoman evidence & persist ephemeral map_live_plan.pgm
            drv._env_log_odds[30:32, 30:42] = -3.0
            drv._env_log_odds[30:42, 41] = -3.0
            drv._env_log_odds[42:44, 29:41] = 3.5
            drv._env_log_odds[32:44, 29] = 3.5
            drv._env_added_mask, drv._env_cleared_mask = drv._compute_live_env_masks(smap["free"])
            os.remove(delta_p)
            drv._persist_live_env_unlocked(smap)
            self.assertFalse(os.path.exists(delta_p))
            self.assertTrue(os.path.exists(os.path.join(tmp, "map_live_plan.pgm")))

            # Commit updates to static maps & wipe live artifacts
            res = drv.commit_furniture_updates()
            self.assertTrue(res["committed"])
            self.assertEqual(res["shifted"], 1)
            self.assertFalse(os.path.exists(os.path.join(tmp, "map_live_plan.pgm")))

            for path in (map_pgm, disp_pgm):
                with Image.open(path) as im:
                    updated = np.array(im.convert("L"))
                self.assertTrue(np.all(updated[30:32, 30:42] >= 230))
                self.assertTrue(np.all(updated[32:44, 29:41] < 230))
                self.assertTrue(np.all(updated[32, 29:41] == 0))
                self.assertTrue(np.all(updated[33:43, 30:40] == 205))
                _nav, _disp, cstats = map_cleaner.clean_occupancy_map_layers(updated)
                self.assertEqual(cstats["nested_furniture_count"], 1)

            # Next run planning straight off static map.pgm routes around new location
            zones = [{"id": "lr", "name": "Living Room", "polygon": [[0.2, 0.2], [3.8, 0.2], [3.8, 3.8], [0.2, 3.8]]}]
            meta = {"resolution": 0.05, "origin": [0.0, 0.0, 0.0]}
            plan = coverage_planner.plan_coverage(
                zones, meta, map_pgm=map_pgm, keepout_pgm="", display_pgm="", live_env_pgm="", start_xy=(0.5, 0.5)
            )
            st_wps = plan["zone_plans"][0]["stripe_waypoints"]
            self.assertTrue(st_wps)
            for wp in st_wps:
                if wp.get("action") == "drive":
                    c = int(round(wp["x"] / 0.05))
                    r = 79 - int(round(wp["y"] / 0.05))
                    self.assertFalse(32 <= r < 44 and 29 <= c < 41, f"Stripe entered relocated ottoman at {wp}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_transient_small_clutter_not_committed_to_static_map(self):
        tmp = tempfile.mkdtemp(prefix="furn_clutter_")
        try:
            smap = _make_room_with_ottoman(r0=30, r1=42, c0=30, c1=42)
            map_pgm = os.path.join(tmp, "map.pgm")
            Image.fromarray(smap["arr"], mode="L").save(map_pgm, format="PPM")

            drv = _make_driver(map_pgm)
            self.assertTrue(drv._ensure_live_env_grid(smap))
            # 6-cell transient clutter + single bumper stamp stay in session mask but must NOT commit statically
            drv._env_log_odds[15:17, 15:18] = 3.5
            drv._env_log_odds[55, 55] = 4.5
            added, _ = drv._compute_live_env_masks(smap["free"])
            self.assertTrue(bool(added[55, 55]))
            self.assertEqual(int(np.sum(added[15:17, 15:18])), 6)

            res = drv.commit_furniture_updates()
            self.assertFalse(res["committed"])
            self.assertEqual(res["added_clusters"], 0)
            with Image.open(map_pgm) as im:
                after = np.array(im.convert("L"))
            self.assertTrue(np.all(after[15:17, 15:18] >= 230))
            self.assertTrue(after[55, 55] >= 230)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_greedy_replan_filters_cleaned_and_orders_nearest_first(self):
        tr = _DummyTracker()
        tr.mark_rect(0.2, 0.2, 1.4, 1.4)

        loop_clean = [{"x": 0.4, "y": 0.4}, {"x": 1.0, "y": 0.4}, {"x": 1.0, "y": 1.0}, {"x": 0.4, "y": 0.4}]
        loop_far = [{"x": 3.0, "y": 3.0}, {"x": 3.4, "y": 3.0}, {"x": 3.4, "y": 3.4}, {"x": 3.0, "y": 3.0}]
        loop_near = [{"x": 1.8, "y": 1.8}, {"x": 2.2, "y": 1.8}, {"x": 2.2, "y": 2.2}, {"x": 1.8, "y": 1.8}]

        kept_fl = live_replan.filter_uncleaned_furniture_loops([loop_clean, loop_far, loop_near], tr, (1.5, 1.5))
        self.assertEqual(len(kept_fl), 2)
        self.assertAlmostEqual(kept_fl[0][0]["x"], 1.8)
        self.assertAlmostEqual(kept_fl[1][0]["x"], 3.0)

        stripes = [
            {"x": 0.4, "y": 0.5, "yaw": 0.0},
            {"x": 1.2, "y": 0.5, "yaw": 0.0},
            {"x": 3.0, "y": 3.0, "yaw": 0.0},
            {"x": 3.6, "y": 3.0, "yaw": 0.0},
            {"x": 1.7, "y": 1.7, "yaw": 0.0},
            {"x": 2.3, "y": 1.7, "yaw": 0.0},
        ]
        rem = live_replan.filter_uncleaned_stripes(stripes, tr, (1.6, 1.6))
        self.assertEqual(len(rem), 4)
        self.assertAlmostEqual(rem[0]["x"], 1.7)
        self.assertAlmostEqual(rem[2]["x"], 3.0)

    def test_confirmed_bumper_stamp_preserves_shifted_furniture_islands(self):
        tmp = tempfile.mkdtemp(prefix="furn_stamp_")
        try:
            smap = _make_room_with_ottoman(r0=30, r1=42, c0=30, c1=42)
            map_pgm = os.path.join(tmp, "map.pgm")
            Image.fromarray(smap["arr"], mode="L").save(map_pgm, format="PPM")

            drv = _make_driver(map_pgm)
            drv._load_static_map = lambda: smap
            drv._sync_nav2_live_map_async = lambda *a, **kw: None
            self.assertTrue(drv._ensure_live_env_grid(smap))

            # Establish a rigidly shifted ottoman (+2 rows, -1 col)
            drv._env_log_odds[30:32, 30:42] = -3.0
            drv._env_log_odds[30:42, 41] = -3.0
            drv._env_log_odds[42:44, 29:41] = 3.5
            drv._env_log_odds[32:44, 29] = 3.5
            drv._env_added_mask, drv._env_cleared_mask = drv._compute_live_env_masks(smap["free"])
            shifted_cells = drv._env_shifted_occ.copy()
            self.assertEqual(int(np.sum(shifted_cells)), 144)

            # Stamp a confirmed bumper obstacle at (0.50, 0.50) -> row 69, col 10
            drv._stamp_confirmed_obstacle_to_live_env([(0.50, 0.50)])
            self.assertTrue(bool(drv._env_added_mask[69, 10]))
            self.assertTrue(bool(drv._env_reconciled_arr[69, 10] == 0))
            # Shifted ottoman cells MUST remain intact in canonical format (0 border, 205 interior)
            self.assertTrue(np.all(drv._env_reconciled_arr[32:44, 29:41] < 230))
            self.assertTrue(np.all(drv._env_reconciled_arr[32, 29:41] == 0))
            self.assertTrue(np.all(drv._env_reconciled_arr[33:43, 30:40] == 205))
            self.assertTrue(np.all(drv._env_reconciled_arr[30:32, 30:42] >= 230))
            self.assertGreaterEqual(int(drv._live_env_added_cells), 25)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_commit_skips_temporary_clusters_and_high_drift_runs(self):
        tmp = tempfile.mkdtemp(prefix="furn_drift_gate_")
        try:
            smap = _make_room_with_ottoman(r0=30, r1=42, c0=30, c1=42)
            map_pgm = os.path.join(tmp, "map.pgm")
            Image.fromarray(smap["arr"], mode="L").save(map_pgm, format="PPM")

            # Large 36-cell new cluster (e.g. seasonal tree) must NOT be baked into static map
            drv = _make_driver(map_pgm)
            self.assertTrue(drv._ensure_live_env_grid(smap))
            drv._env_log_odds[10:16, 10:16] = 4.5
            res_cl = drv.commit_furniture_updates()
            self.assertFalse(res_cl["committed"])
            self.assertEqual(res_cl["added_clusters"], 0)
            with Image.open(map_pgm) as im:
                after_cl = np.array(im.convert("L"))
            self.assertTrue(np.all(after_cl[10:16, 10:16] >= 230))

            # High drift streak must gate static furniture commit even for valid shift
            self.assertTrue(drv._ensure_live_env_grid(smap))
            drv._env_log_odds[30:32, 30:42] = -3.0
            drv._env_log_odds[30:42, 41] = -3.0
            drv._env_log_odds[42:44, 29:41] = 3.5
            drv._env_log_odds[32:44, 29] = 3.5
            drv._run_max_drift_streak = 25
            res_dg = drv.commit_furniture_updates()
            self.assertFalse(res_dg["committed"])
            self.assertEqual(res_dg.get("skipped_reason"), "localization_drift")
            with Image.open(map_pgm) as im:
                after_dg = np.array(im.convert("L"))
            self.assertTrue(np.all(after_dg[30:42, 30:42] == 0))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_map_cleaner_preserves_solid_black_furniture_island(self):
        smap = _make_room_with_ottoman(r0=30, r1=40, c0=30, c1=40)
        nav_arr, _disp_arr, stats = map_cleaner.clean_occupancy_map_layers(smap["arr"])
        self.assertEqual(stats["nested_furniture_count"], 1)
        self.assertTrue(np.all(nav_arr[30:40, 30:40] < 230))

    def test_stationary_pose_fix_drift_guard_allows_crisp_recovery_only(self):
        smap = _make_room_with_ottoman(r0=30, r1=40, c0=30, c1=40)

        def _run_fix(label: str):
            drv = _make_driver("")
            drv.goal_cancel_ev = threading.Event()
            drv.snag_ev = threading.Event()
            drv.engaged = True
            drv.wheel_drops = False
            drv.esp_mode = 0
            drv.vx = 0.0
            drv.vth = 0.0
            drv.lds_source = "tap"
            drv.sock = None
            drv._wait_fresh_scan = lambda timeout=1.0: None
            drv._last_wait_scan_fresh = True
            drv._load_static_map = lambda: smap
            drv.last_ranges = [1.5] * 360
            drv._last_scan_odom = None
            drv._last_scan_seq = 5
            drv.amcl_pose = [1.0, 1.0, 0.0]
            drv._laser_offset = lambda: (0.0, 0.0)
            drv._high_err_streak = 12
            drv._chamfer_track_step = lambda *a, **kw: {
                "ok": True,
                "accept": True,
                "tier": 2,
                "dpos": 0.70,
                "dyaw_deg": 5.0,
                "cur_err": 0.35,
                "best_err": 0.04,
                "cur_trim_err": 0.30,
                "best_trim_err": 0.03,
                "best_inlier": 0.80,
                "best_x": 1.70,
                "best_y": 1.00,
                "best_yaw": 0.08,
            }
            drv._extract_chamfer_pts = lambda *a, **kw: (np.zeros(10), np.zeros(10))
            drv._chamfer_ray_blocked_frac = lambda *a, **kw: 0.0
            drv._set_map_pose = lambda x, y, yaw, **kw: setattr(drv, "amcl_pose", [x, y, yaw])
            drv._clear_costmaps = lambda *a, **kw: None
            drv._update_live_env_from_scan = lambda *a, **kw: None
            return drv._stationary_pose_fix(label=label, wait_timeout=0.5, force_rescan=False)

        r_turn = _run_fix("turn")
        self.assertFalse(r_turn.get("ok"))
        self.assertEqual(r_turn.get("reason"), "excessive_tier2_jump")

        r_dg = _run_fix("drift_guard")
        self.assertTrue(r_dg.get("ok"))
        self.assertTrue(r_dg.get("accept"))

    def test_commit_sensor_features_updates_ir_and_json_without_mutating_nav_map(self):
        tmp = tempfile.mkdtemp(prefix="sf_nomut_")
        try:
            smap = _make_room_with_ottoman(r0=30, r1=40, c0=30, c1=40)
            map_pgm = os.path.join(tmp, "map.pgm")
            disp_pgm = os.path.join(tmp, "map_display.pgm")
            lidar_pgm = os.path.join(tmp, "map_lidar.pgm")
            nav_before = np.array(smap["arr"], dtype=np.uint8, copy=True)
            disp_arr = np.array(smap["arr"], dtype=np.uint8, copy=True)
            disp_arr[55, 55] = 0  # interior furniture leg only on display layer
            Image.fromarray(nav_before, mode="L").save(map_pgm, format="PPM")
            Image.fromarray(disp_arr, mode="L").save(disp_pgm, format="PPM")
            Image.fromarray(nav_before, mode="L").save(lidar_pgm, format="PPM")

            drv = _make_driver(map_pgm)
            drv._load_static_map = lambda: smap
            self.assertTrue(drv._ensure_live_env_grid(smap))
            drv._session_overhang_obs = [(1.00, 1.00), (1.01, 1.00)]
            drv._session_passthrough_obs = [{"x": 1.25, "y": 1.25, "yaw": 0.0}, {"x": 1.25, "y": 1.25, "yaw": 0.0}]
            drv.commit_furniture_updates()

            sf_path = os.path.join(tmp, "sensor_features.json")
            ir_path = os.path.join(tmp, "map_ir.pgm")
            self.assertTrue(os.path.exists(sf_path))
            self.assertTrue(os.path.exists(ir_path))
            import map_layers
            feats = map_layers.load_sensor_features(sf_path)
            kinds = {f.get("kind") for f in feats}
            self.assertIn("bumper_overhang", kinds)
            self.assertIn("lidar_passthrough", kinds)

            with Image.open(map_pgm) as im:
                nav_after = np.array(im.convert("L"), dtype=np.uint8)
            np.testing.assert_array_equal(nav_after, nav_before)
            self.assertGreaterEqual(int(nav_after[55, 55]), 230)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_rebuild_layers_without_baking_features_and_delete_feature_preserves_nav_map(self):
        tmp = tempfile.mkdtemp(prefix="reb_nobake_")
        try:
            import types
            from unittest import mock
            import map_layers
            from web import routes_map
            h, w, res = 60, 60, 0.05
            clean_nav = np.full((h, w), 254, dtype=np.uint8)
            clean_nav[:2, :] = clean_nav[-2:, :] = clean_nav[:, :2] = clean_nav[:, -2:] = 0
            lid_arr = clean_nav.copy()
            disp_arr = clean_nav.copy()
            disp_arr[35, 35] = 0  # interior furniture leg only on display layer
            sf_path = os.path.join(tmp, "sensor_features.json")
            feats = [
                {"id": "ovh_1", "kind": "bumper_overhang", "x": 1.0, "y": 1.0, "hits": 3},
                {"id": "pt_1", "kind": "lidar_passthrough", "x": 0.5, "y": 0.5, "hits": 3},
            ]
            map_layers.save_sensor_features(feats, sf_path)
            map_layers.rebuild_layers_from_clean(
                lid_arr, disp_arr, tmp, res, 0.0, 0.0, nav_arr=clean_nav, bake_features_to_nav=False,
            )
            nav_out = np.array(Image.open(os.path.join(tmp, "map.pgm")).convert("L"), dtype=np.uint8)
            ir_out = np.array(Image.open(os.path.join(tmp, "map_ir.pgm")).convert("L"), dtype=np.uint8)
            np.testing.assert_array_equal(nav_out, clean_nav)
            self.assertGreaterEqual(int(nav_out[35, 35]), 230)
            self.assertEqual(int(ir_out[(h - 1) - 10, 10]), map_layers.IR_PASSTHROUGH_BARRIER)

            # Deleting a feature updates sensor_features.json + map_ir.pgm without mutating map.pgm.
            mgr = types.SimpleNamespace(meta={"resolution": res, "origin": [0.0, 0.0, 0.0]})
            with mock.patch("web.paths.active_paths", return_value={
                "maps_dir": tmp,
                "map_pgm": os.path.join(tmp, "map.pgm"),
                "map_lidar_pgm": os.path.join(tmp, "map_lidar.pgm"),
                "map_ir_pgm": os.path.join(tmp, "map_ir.pgm"),
                "sensor_features_json": sf_path,
            }):
                dres = routes_map._delete_sensor_feature_sync(mgr, "pt_1")
            self.assertTrue(dres["success"])
            self.assertEqual(dres["remaining"], 1)
            nav_after = np.array(Image.open(os.path.join(tmp, "map.pgm")).convert("L"), dtype=np.uint8)
            ir_after = np.array(Image.open(os.path.join(tmp, "map_ir.pgm")).convert("L"), dtype=np.uint8)
            np.testing.assert_array_equal(nav_after, clean_nav)
            self.assertNotEqual(int(ir_after[(h - 1) - 10, 10]), map_layers.IR_PASSTHROUGH_BARRIER)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
