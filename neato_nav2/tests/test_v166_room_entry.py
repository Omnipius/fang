# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for room-entry speedups, scipy parity, furniture integrity, and landmark locking."""

import os
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

# Stub ROS2/nav2_msgs imports when running outside container.
if "nav2_msgs" not in sys.modules:
    nav2_mod = types.ModuleType("nav2_msgs")
    srv_mod = types.ModuleType("nav2_msgs.srv")
    srv_mod.ClearEntireCostmap = MagicMock()
    srv_mod.LoadMap = MagicMock()
    sys.modules["nav2_msgs"] = nav2_mod
    sys.modules["nav2_msgs.srv"] = srv_mod
if "action_msgs" not in sys.modules:
    am = types.ModuleType("action_msgs")
    am_msg = types.ModuleType("action_msgs.msg")
    am_msg.GoalStatus = MagicMock(STATUS_ABORTED=6, STATUS_SUCCEEDED=4)
    sys.modules["action_msgs"] = am
    sys.modules["action_msgs.msg"] = am_msg
if "geometry_msgs" not in sys.modules:
    gm = types.ModuleType("geometry_msgs")
    gm_msg = types.ModuleType("geometry_msgs.msg")
    gm_msg.Quaternion = MagicMock()
    sys.modules["geometry_msgs"] = gm
    sys.modules["geometry_msgs.msg"] = gm_msg

import furniture_map
import grid_ops
from driver import live_env_store, loc_guards, localization, path_events
from live_replan import ENV_SIG_UNAVAILABLE, zone_live_env_sig
from planner import grid_routing, live_map_prep
from web.mission_phases import MissionPhasesMixin
from web.mission_runner import CleanMissionRunner
from web.nav2_manager import Nav2Manager
from web.transit_replan import TransitPreReplanner, zone_needs_live_replan


def _make_smap_with_two_ottomans(h=80, w=80, res=0.05):
    arr = np.full((h, w), 254, dtype=np.uint8)
    arr[0:2, :] = arr[-2:, :] = arr[:, 0:2] = arr[:, -2:] = 0
    # South ottoman (r=44..55, c=30..41) and north ottoman (r=20..31, c=30..41)
    arr[44:56, 30:42] = 0
    arr[45:55, 31:41] = 205
    arr[20:32, 30:42] = 0
    arr[21:31, 31:41] = 205
    occ = arr < 100
    free = arr >= 230
    return {"arr": arr, "occ": occ, "free": free, "h": h, "w": w, "res": res, "ox": 0.0, "oy": 0.0}


def _struct_mask(smap):
    st = np.zeros((smap["h"], smap["w"]), dtype=bool)
    st[0:4, :] = st[-4:, :] = st[:, 0:4] = st[:, -4:] = True
    return st


class ScipyParityTests(unittest.TestCase):
    def test_dijkstra_parity_corner_cut_multiseed_and_mutation_safety(self):
        if grid_ops._cs_dijkstra is None:
            self.skipTest("scipy not installed")
        m = np.ones((14, 14), dtype=bool)
        # Checkerboard wall blocking diagonal corner-cutting at (6,6)-(7,7)
        m[6, 7] = False
        m[7, 6] = False
        # Disconnected pocket
        m[0:3, 0:3] = False
        m[1, 1] = True
        seeds = [(0.5, 5, 5), (0.0, 8, 8)]
        d_sc = grid_ops._flat_dijkstra_8(m, seeds)
        d_py = grid_ops._flat_dijkstra_8_py(m, seeds)
        np.testing.assert_allclose(d_sc, d_py, rtol=1e-12, atol=1e-12, equal_nan=True)
        # In-place mutation must not hit a stale csgraph cache entry
        m[6, 6] = False
        d_sc2 = grid_ops._flat_dijkstra_8(m, [(0.0, 5, 5)])
        d_py2 = grid_ops._flat_dijkstra_8_py(m, [(0.0, 5, 5)])
        np.testing.assert_allclose(d_sc2, d_py2, rtol=1e-12, atol=1e-12, equal_nan=True)
        # Unreachable target returns all inf
        d_unreach = grid_ops._flat_dijkstra_8(m, [(0.0, 5, 5)], targets={(0, 0)})
        self.assertTrue(np.all(np.isinf(d_unreach)))

    def test_keep_reachable_solidify_and_split_parity(self):
        if grid_routing._ndi is None or live_map_prep._ndi is None:
            self.skipTest("scipy not installed")
        m = np.zeros((20, 20), dtype=bool)
        m[2:14, 2:14] = True
        m[17:19, 17:19] = True
        orig_ndi = grid_routing._ndi
        try:
            a = grid_routing._keep_reachable_component(m, (5, 5))
            grid_routing._ndi = None
            b = grid_routing._keep_reachable_component(m, (5, 5))
            np.testing.assert_array_equal(a, b)
            obs = np.zeros((24, 24), dtype=bool)
            obs[6:14, 6] = obs[6:14, 13] = obs[6, 6:14] = obs[13, 6:14] = True
            grid_routing._ndi = orig_ndi
            sa = grid_routing._solidify_live_obstacles(obs, max_hole_cells=200, close_steps=1)
            grid_routing._ndi = None
            sb = grid_routing._solidify_live_obstacles(obs, max_hole_cells=200, close_steps=1)
            np.testing.assert_array_equal(sa, sb)
        finally:
            grid_routing._ndi = orig_ndi

        raw = np.zeros((30, 30), dtype=bool)
        raw[2:12, 2:12] = True  # solid (100 cells * 0.05^2 = 0.25 m2 >= 0.14)
        raw[20:22, 20:22] = True  # small leg
        legs = np.zeros_like(raw)
        legs[25, 25] = True
        orig_lndi = live_map_prep._ndi
        try:
            s1, sm1 = live_map_prep._split_solid_and_small_obs(raw, legs, 0.05)
            l1 = live_map_prep._label_leg_ids(sm1)
            live_map_prep._ndi = None
            s2, sm2 = live_map_prep._split_solid_and_small_obs(raw, legs, 0.05)
            l2 = live_map_prep._label_leg_ids(sm2)
            np.testing.assert_array_equal(s1, s2)
            np.testing.assert_array_equal(sm1, sm2)
            self.assertEqual(int(l1.max()), int(l2.max()))
        finally:
            live_map_prep._ndi = orig_lndi


class ZoneScopedAndTransitReplanTests(unittest.TestCase):
    def test_zone_live_env_sig_cross_room_skip_and_missing_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            mp = os.path.join(td, "map.pgm")
            lp = os.path.join(td, "map_live_plan.pgm")
            base = np.full((60, 60), 254, dtype=np.uint8)
            live = base.copy()
            # Diff only in east room (x >= 2.0 -> col >= 40)
            live[10:20, 44:50] = 0
            Image.fromarray(base, mode="L").save(mp, format="PPM")
            Image.fromarray(live, mode="L").save(lp, format="PPM")
            meta = {"resolution": 0.05, "origin": [0.0, 0.0, 0.0]}
            poly_west = [[0.1, 0.1], [1.2, 0.1], [1.2, 2.5], [0.1, 2.5]]
            poly_east = [[2.0, 1.5], [2.9, 1.5], [2.9, 2.9], [2.0, 2.9]]
            zp_w = {"zone_id": "w", "zone_name": "West", "polygon": poly_west, "_planned_env_ver": 0, "_planned_env_sig": None}
            zp_e = {"zone_id": "e", "zone_name": "East", "polygon": poly_east, "_planned_env_ver": 0, "_planned_env_sig": None}
            need_w, sig_w = zone_needs_live_replan(zp_w, 2, 0, mp, lp, meta)
            need_e, sig_e = zone_needs_live_replan(zp_e, 2, 0, mp, lp, meta)
            self.assertFalse(need_w)
            self.assertIsNone(sig_w)
            self.assertTrue(need_e)
            self.assertIsNotNone(sig_e)
            self.assertEqual(zone_live_env_sig(os.path.join(td, "missing.pgm"), lp, poly_west, meta), ENV_SIG_UNAVAILABLE)

    def test_transit_pre_replanner_adopts_without_mutating_preview_on_worker(self):
        thread_ids = {}
        runner = MagicMock()
        runner.lock = threading.Lock()
        runner.cancel_ev = threading.Event()
        runner.mgr.meta = {"resolution": 0.05, "origin": [0.0, 0.0, 0.0]}
        runner.mgr.last_preview = {"segments": []}
        runner.mgr.get_live_state.return_value = {"status": {"amcl": [1.0, 1.0, 0.0]}}
        runner._recompute_total_steps.return_value = 12
        new_zp = {
            "zone_id": "lr", "zone_name": "Living Room", "polygon": [[0, 0], [2, 0], [2, 2], [0, 2]],
            "edge_waypoints": [{"x": 1.0, "y": 1.0, "yaw": 0.0, "phase": "edge", "action": "drive"},
                               {"x": 1.5, "y": 1.0, "yaw": 0.0, "phase": "edge", "action": "drive"}],
            "furniture_edge_waypoints": [], "stripe_waypoints": [],
        }

        def fake_replan(zid, xy):
            thread_ids["worker"] = threading.get_ident()
            return dict(new_zp)

        runner._replan_single_zone.side_effect = fake_replan
        runner._update_zone_preview_and_total.side_effect = lambda *a, **k: thread_ids.setdefault("adopt", threading.get_ident())
        zp = {"zone_id": "lr", "zone_name": "Living Room", "polygon": [[0, 0], [2, 0], [2, 2], [0, 2]], "_planned_env_ver": 0, "_planned_env_sig": None}
        pre = TransitPreReplanner(runner, zp, (1.0, 1.0), poll_interval_s=0.0)
        with patch("web.transit_replan.zone_needs_live_replan", return_value=(True, (1, 0, b"x"))):
            pre.maybe_start({"live_env_version": 2})
        # Wait for worker completion
        if pre._thread is not None:
            pre._thread.join(timeout=2.0)
        self.assertNotEqual(thread_ids["worker"], threading.get_ident())
        self.assertNotIn("adopt", thread_ids)
        rs = {"zone_plans": [zp], "step_done": 1, "total_steps": 10}
        out_zp, out_edge, out_ei = pre.adopt_if_ready(runner, rs, zp, 0, 0, zp.get("edge_waypoints", []))
        self.assertEqual(thread_ids["adopt"], threading.get_ident())
        self.assertEqual(out_zp["_planned_env_ver"], 2)
        self.assertEqual(len(out_edge), 2)
        self.assertEqual(out_ei, 0)

    def test_edge_ring_loop_recovers_disconnect_after_replan(self):
        class _Dummy(MissionPhasesMixin):
            pass

        d = _Dummy()
        d.cancel_ev = threading.Event()
        d.lock = threading.Lock()
        d.mgr = MagicMock()
        states = [
            {"status": {"engaged": True, "amcl": [1.0, 1.0, 0.0], "live_env_version": 2}},
            {"status": {"engaged": False, "amcl": [1.0, 1.0, 0.0], "live_env_version": 2}},
            {"status": {"engaged": True, "amcl": [1.05, 1.0, 0.0], "live_env_version": 2}},
        ]
        d.mgr.get_live_state.side_effect = lambda force=False: states.pop(0) if states else {"status": {"engaged": True, "amcl": [1.05, 1.0, 0.0]}}
        d._prepare_edge_step = lambda rs, ring, ei, zname: (d.mgr.get_live_state()["status"], False, True)
        d._maybe_replan_edge_step = lambda *a, **k: (a[2], {"furniture_edge_waypoints": [], "stripe_waypoints": []})
        rec_called = []
        d._recover_disconnect = lambda ctx, **kw: (rec_called.append(ctx), True)[1]
        d._step_edge_waypoint = lambda rs, ring, ei, cur, did_rc, cp, zname: ("done:4", ei, ring[ei], True)
        d._driver_drift_aborted = lambda st: False
        d._advance_edge_index = lambda ectx, ring, ei, st, tidx, twp, zname: len(ring)
        ring = [{"x": 1.0, "y": 1.0, "yaw": 0.0, "phase": "edge"}, {"x": 1.5, "y": 1.0, "yaw": 0.0, "phase": "edge"}]
        rs = {"vacuum": True, "brush": True, "final_state": "done", "final_msg": ""}
        ectx = {"guard": MagicMock(), "consec_skips": 0}
        _, _, ok = d._edge_ring_loop(rs, ectx, ring, "lr", 0, "Living Room", [], [], [])
        self.assertTrue(ok)
        self.assertEqual(rec_called, ["edging Living Room"])

    def test_nav2_manager_hot_stack_skips_redundant_keepout_sync(self):
        mgr = Nav2Manager.__new__(Nav2Manager)
        mgr._state_lock = threading.RLock()
        mgr._proc_lock = threading.RLock()
        mgr.stack_mode = "nav"
        mgr.nav_state = "idle"
        mgr.zones_mgr = MagicMock()
        mgr.is_running = MagicMock(return_value=True)
        mgr._wait_driver_ready = MagicMock(return_value=(True, ""))
        mgr.sync_keepout_mask = MagicMock()
        mgr.keepout_sync_ok = True
        res = mgr.ensure_started(timeout_s=10.0)
        self.assertTrue(res["success"])
        mgr.zones_mgr.compile_keepout_mask.assert_not_called()
        mgr.sync_keepout_mask.assert_not_called()


class FurnitureIntegrityAndLockTests(unittest.TestCase):
    def test_protected_island_never_eroded_and_halo_blocks_jitter_hits(self):
        smap = _make_smap_with_two_ottomans()
        islands = furniture_map.extract_furniture_islands(smap)
        st = _struct_mask(smap)
        occ_st = smap["occ"] & st
        ic = smap["occ"] & (~st)
        lo = np.zeros((smap["h"], smap["w"]), dtype=np.float32)
        # Strong negative rays inside south ottoman + jitter hits 1 cell outside south ottoman + distant new obstacle
        lo[44:56, 30:42] = -4.5
        lo[56, 32:40] = 3.5  # 1 cell (5 cm) jitter outside south ottoman -> must be suppressed by 8 cm halo
        lo[65:68, 65:68] = 3.5  # > 8 cm open floor obstacle (e.g., Christmas tree) -> must be kept
        # Static wall clearable rays must NEVER erase structural wall
        wall_clr = st.copy()
        lo[0:2, 10:20] = -4.0
        rec = furniture_map.reconcile_furniture_map(
            smap, islands, lo, st, occ_st, ic, wall_clearable=wall_clr, live_clear_unmatched=True
        )
        self.assertTrue(np.all(rec["arr"][44:56, 30:42] < 230))
        self.assertTrue(np.all(rec["arr"][56, 32:40] >= 230))
        self.assertTrue(np.all(rec["arr"][65:68, 65:68] == 0))
        self.assertTrue(np.all(rec["arr"][0:2, 10:20] == 0))

    def test_mask_clearable_by_lidar_layer_excludes_passthrough_interior(self):
        with tempfile.TemporaryDirectory() as td:
            ic = np.zeros((20, 20), dtype=bool)
            ic[4:10, 4:10] = True  # ottoman (opaque in lidar map)
            ic[12:18, 12:18] = True  # coffee table (free in lidar map)
            lidar = np.full((20, 20), 254, dtype=np.uint8)
            lidar[4:10, 4:10] = 0
            Image.fromarray(lidar, mode="L").save(os.path.join(td, "map_lidar.pgm"), format="PPM")
            out = furniture_map.mask_clearable_by_lidar_layer(ic, td)
            self.assertTrue(np.all(out[4:10, 4:10]))
            self.assertFalse(np.any(out[12:18, 12:18]))

    def test_live_env_scan_trusted_and_proactive_gate(self):
        self.assertTrue(loc_guards.live_env_scan_trusted(0.030, 0.025, 0.70))
        self.assertFalse(loc_guards.live_env_scan_trusted(0.150, 0.050, 0.70))
        self.assertFalse(loc_guards.live_env_scan_trusted(0.025, 0.020, 0.50))
        self.assertFalse(loc_guards.live_env_scan_trusted(0.025, 0.020, 0.80, abs_vth=0.20))
        self.assertFalse(loc_guards.live_env_scan_trusted(0.025, 0.020, 0.80, drift_streak=1))
        self.assertFalse(loc_guards.live_env_scan_trusted(0.025, 0.020, 0.80, since_bump_s=0.5))

        class _P(path_events.PathEventsMixin):
            pass

        p = _P()
        p._load_static_map = lambda: {"h": 10, "w": 10}
        p._last_chamfer_run_ts = 10.0
        p._last_chamfer_err = 0.14
        p._last_chamfer_trim_err = 0.08
        p._last_chamfer_inlier = 0.50
        p._update_live_env_from_scan = MagicMock()
        p._live_env_version = 0
        p._nav2_live_map_ver = 0
        p._sync_live_env_on_proactive(10.5)
        p._update_live_env_from_scan.assert_not_called()

    def test_localization_passes_nav_static_map_not_lidar_map(self):
        class _L(localization.LocalizationMixin):
            pass

        loc = _L()
        nav_smap = {"name": "nav"}
        lidar_smap = {"name": "lidar"}
        loc._load_static_map = lambda: nav_smap
        loc._laser_offset = lambda: (0.0, 0.0)
        loc._update_live_env_from_scan = MagicMock()
        loc._maybe_integrate_remap_2cm = MagicMock()
        res = {"accept": True, "best_x": 1.0, "best_y": 2.0, "best_yaw": 0.0, "best_err": 0.02, "best_trim_err": 0.02, "best_inlier": 0.80}
        loc._maybe_update_env_after_fix(res, lidar_smap, [1.0] * 360, (1.0, 2.0, 0.0))
        self.assertIs(loc._update_live_env_from_scan.call_args[0][0], nav_smap)

    def test_confirm_and_lock_static_and_shifted_landmarks_update_lidar_smap(self):
        smap = _make_smap_with_two_ottomans()
        islands = furniture_map.extract_furniture_islands(smap)
        self.assertEqual(len(islands), 2)
        st = _struct_mask(smap)
        occ_st = smap["occ"] & st
        ic = smap["occ"] & (~st)
        locked, cands = {}, {}

        # Frame 1: Confirm south ottoman unmoved (two-side corner hits), shift north ottoman +4 cols with two-side hits
        lo1 = np.zeros((smap["h"], smap["w"]), dtype=np.float32)
        s_isl = max(islands, key=lambda it: float(np.mean(it["cells"][:, 0])))
        n_isl = min(islands, key=lambda it: float(np.mean(it["cells"][:, 0])))
        lo1[55, 30:42] = 3.5  # south face
        lo1[44:56, 41] = 3.5  # east face
        # North ottoman shifted by dc=+4 (old c=30..41 -> new c=34..45)
        lo1[20:32, 30:34] = -3.5
        lo1[20:32, 45] = 3.5
        lo1[31, 34:46] = 3.5
        # Single frame must NOT permanently lock either island
        furniture_map.reconcile_furniture_map(smap, islands, lo1, st, occ_st, ic, live_clear_unmatched=True, locked_islands=locked, lock_candidates=cands)
        self.assertEqual(locked, {})
        # Two more agreeing frames promote both landmarks to locked_islands
        for _ in range(2):
            furniture_map.reconcile_furniture_map(smap, islands, lo1, st, occ_st, ic, live_clear_unmatched=True, locked_islands=locked, lock_candidates=cands)
        self.assertIn(s_isl["id"], locked)
        self.assertFalse(locked[s_isl["id"]]["shifted"])
        self.assertIn(n_isl["id"], locked)
        self.assertTrue(locked[n_isl["id"]]["shifted"])
        self.assertEqual(locked[n_isl["id"]]["dc"], 4)

        # Later noisy scan tries to pull locked south ottoman away -> must stay locked at (0,0)
        lo2 = np.zeros((smap["h"], smap["w"]), dtype=np.float32)
        lo2[44:56, 30:36] = -4.0
        lo2[44:56, 46] = 3.5
        lo2[55, 36:48] = 3.5
        rec2 = furniture_map.reconcile_furniture_map(smap, islands, lo2, st, occ_st, ic, live_clear_unmatched=True, locked_islands=locked, lock_candidates=cands)
        moved_ids = {sh["id"] for sh in rec2["shifted_islands"]}
        self.assertNotIn(s_isl["id"], moved_ids)
        self.assertIn(n_isl["id"], moved_ids)

        # Overlay locked shifted landmark onto LIDAR localization map -> occ moves to c=34..45
        lidar_out, lsig = furniture_map.apply_locked_islands_to_lidar_smap(smap, locked, grid_ops.distance_transform_m)
        self.assertTrue(len(lsig) == 1)
        self.assertFalse(bool(np.any(lidar_out["occ"][20:32, 30:34])))
        self.assertTrue(bool(np.any(lidar_out["occ"][20:32, 45])))
        self.assertTrue(np.isfinite(lidar_out["dist_map"][25, 45]))

    def test_lock_candidate_polarity_and_degraded_scan_clears_snapshot(self):
        from furniture_island_match import _bump_lock_candidate
        from driver.localization import LocalizationMixin

        locked, cands = {}, {}
        _bump_lock_candidate(cands, locked, {"id": "a", "dr": 1, "dc": 0, "deg": 0.0, "shifted": True}, min_confirm=3)
        _bump_lock_candidate(cands, locked, {"id": "a", "dr": 1, "dc": 0, "deg": 0.0, "shifted": True}, min_confirm=3)
        self.assertEqual(cands["a"]["count"], 2)
        # Unmoved frame at (0,0) must NOT combine with shifted (1,0) candidate
        _bump_lock_candidate(cands, locked, {"id": "a", "dr": 0, "dc": 0, "deg": 0.0, "shifted": False}, min_confirm=3)
        self.assertNotIn("a", locked)
        self.assertEqual(cands["a"]["count"], 1)
        self.assertFalse(cands["a"]["shifted"])

        class _L(LocalizationMixin):
            pass

        loc = _L()
        loc._last_chamfer_snapshot = (1.0, 0.02, 0.02, 0.9, 0.0)
        loc._update_drift_streak = lambda *_a: True
        loc._apply_guard_result(None, None, 0, 0, 0, 0, 0, 0, {"accept": False, "cur_err": 0.08}, False, False, 0.0, 0.0, 0.0, 1.0, 1)
        self.assertIsNone(loc._last_chamfer_snapshot)


if __name__ == "__main__":
    unittest.main()
