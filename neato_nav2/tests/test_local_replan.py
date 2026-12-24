# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for local-ROI patch replanning and ReplanGuard local_only semantics."""

import math
import os
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from local_replan import build_local_roi_masks, patch_edge_ring_local, patch_zone_plan_local  # noqa: E402
from local_stripe_replan import patch_stripes_local  # noqa: E402
from web.replan_guard import ReplanGuard  # noqa: E402


def _save_pgm(path: str, arr: np.ndarray):
    Image.fromarray(arr.astype(np.uint8), mode="L").save(path)


def _make_room(tmp: str, h: int, w: int, res: float):
    base = np.full((h, w), 254, dtype=np.uint8)
    base[0, :] = 0
    base[-1, :] = 0
    base[:, 0] = 0
    base[:, -1] = 0
    live = base.copy()
    bp = os.path.join(tmp, "map.pgm")
    lp = os.path.join(tmp, "live.pgm")
    _save_pgm(bp, base)
    _save_pgm(lp, live)
    meta = {"resolution": res, "origin": [0.0, 0.0, 0.0]}
    poly = [[0.0, 0.0], [w * res, 0.0], [w * res, h * res], [0.0, h * res]]
    return bp, lp, base, live, meta, poly


def _paint_world_rect(arr: np.ndarray, meta: dict, x0: float, y0: float, x1: float, y1: float, val: int):
    h, w = arr.shape
    res = float(meta["resolution"])
    ox, oy = float(meta["origin"][0]), float(meta["origin"][1])
    c0 = max(0, int(math.floor((x0 - ox) / res)))
    c1 = min(w, int(math.ceil((x1 - ox) / res)) + 1)
    r0 = max(0, (h - 1) - int(math.ceil((y1 - oy) / res)))
    r1 = min(h, (h - 1) - int(math.floor((y0 - oy) / res)) + 1)
    arr[r0:r1, c0:c1] = val


def _line_wps(x0: float, y0: float, x1: float, y1: float, n: int, phase: str = "edge", run_id=None) -> list:
    out = []
    yaw = round(math.atan2(y1 - y0, x1 - x0), 3)
    for i in range(n):
        t = i / float(max(1, n - 1))
        wp = {"x": round(x0 + t * (x1 - x0), 3), "y": round(y0 + t * (y1 - y0), 3), "yaw": yaw, "zone_id": "lr", "zone_name": "Living Room", "phase": phase, "action": "drive"}
        if run_id is not None:
            wp["run_id"] = run_id
        out.append(wp)
    return out


class TestLocalReplan(unittest.TestCase):
    def test_edge_ring_patch_detours_only_blocked_arc_and_fast_on_2cm(self):
        with tempfile.TemporaryDirectory() as tmp:
            bp, lp, base, live, meta, poly = _make_room(tmp, h=200, w=300, res=0.02)
            _paint_world_rect(live, meta, 2.2, 0.2, 2.6, 0.7, 0)
            _save_pgm(lp, live)
            ring = _line_wps(0.4, 0.4, 5.2, 0.4, n=25, phase="edge")
            t0 = time.perf_counter()
            res = patch_edge_ring_local(ring, ei=2, pose_xy=(0.8, 0.4), zone_poly=poly, meta=meta, map_pgm=bp, live_env_pgm=lp, zid="lr", zname="Living Room")
            dt = time.perf_counter() - t0
            self.assertIsNotNone(res)
            self.assertLess(dt, 1.5)
            new_ring, info = res
            self.assertEqual(new_ring[: info["a_idx"]], ring[: info["a_idx"]])
            self.assertEqual(new_ring[info["a_idx"] + info["patch_len"] :], ring[info["b_idx"] :])
            roi = build_local_roi_masks(bp, lp, meta, [(w["x"], w["y"]) for w in new_ring], zone_poly=poly, pad_m=0.5)
            for wp in new_ring[info["a_idx"] : info["a_idx"] + info["patch_len"]]:
                if wp.get("action") == "drive":
                    self.assertFalse(2.2 <= wp["x"] <= 2.6 and 0.2 <= wp["y"] <= 0.7, f"Patched wp inside obstacle: {wp}")
            self.assertIsNotNone(roi)

    def test_edge_ring_patch_returns_none_when_corridor_sealed(self):
        with tempfile.TemporaryDirectory() as tmp:
            bp, lp, base, live, meta, poly = _make_room(tmp, h=100, w=120, res=0.05)
            _paint_world_rect(live, meta, 2.6, 0.0, 3.0, 5.0, 0)
            _save_pgm(lp, live)
            ring = _line_wps(0.5, 1.5, 5.0, 1.5, n=19, phase="edge")
            res = patch_edge_ring_local(ring, ei=0, pose_xy=(0.5, 1.5), zone_poly=poly, meta=meta, map_pgm=bp, live_env_pgm=lp, zid="lr", zname="Living Room")
            self.assertIsNone(res)

    def _assert_no_wp_in_rect(self, wps: list, x0: float, y0: float, x1: float, y1: float):
        for wp in wps:
            if wp.get("action") == "drive":
                self.assertFalse(x0 <= wp["x"] <= x1 and y0 <= wp["y"] <= y1, f"Stripe wp hits obstacle: {wp}")

    def test_stripes_blocked_leaves_unaffected_runs_verbatim_and_clips_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            bp, lp, _base, live, meta, poly = _make_room(tmp, h=100, w=140, res=0.05)
            _paint_world_rect(live, meta, 3.0, 1.25, 3.8, 1.75, 0)
            _save_pgm(lp, live)
            r0 = _line_wps(0.6, 0.8, 6.0, 0.8, n=10, phase="stripe", run_id=0)
            r1 = _line_wps(6.0, 1.5, 0.6, 1.5, n=10, phase="stripe", run_id=1)
            r2 = _line_wps(0.6, 3.8, 6.0, 3.8, n=10, phase="stripe", run_id=2)
            res = patch_stripes_local(r0 + r1 + r2, 0, (0.6, 0.8), poly, 0.0, 0.25, meta, bp, lp, zid="lr", zname="Living Room", blocked=True)
            self.assertIsNotNone(res)
            new_rem, info = res
            self.assertEqual((info["mode"], info["affected_runs"], info["kept_runs"]), ("blocked", 1, 2))
            r0_out = [w for w in new_rem if w.get("run_id") == 0]
            r2_out = [w for w in new_rem if w.get("run_id") == 2]
            self.assertEqual((len(r0_out), len(r2_out)), (len(r0), len(r2)))
            self.assertEqual([(w["x"], w["y"]) for w in r2_out], [(w["x"], w["y"]) for w in r2])
            self._assert_no_wp_in_rect(new_rem, 3.0, 1.25, 3.8, 1.75)

    def test_stripes_blocked_bridges_small_leg_obstacle(self):
        with tempfile.TemporaryDirectory() as tmp:
            bp, lp, base, live, meta, poly = _make_room(tmp, h=100, w=140, res=0.05)
            _paint_world_rect(live, meta, 3.2, 2.45, 3.25, 2.50, 0)
            _save_pgm(lp, live)
            r0 = _line_wps(0.6, 2.48, 6.0, 2.48, n=20, phase="stripe", run_id=0)
            res = patch_stripes_local(r0, 0, (0.6, 2.48), poly, 0.0, 0.25, meta, bp, lp, zid="lr", zname="Living Room", blocked=True)
            self.assertIsNotNone(res)
            new_rem, info = res
            self.assertEqual(info["affected_runs"], 1)
            rids = {w.get("run_id") for w in new_rem if w.get("action") == "drive"}
            # Bridged cleanly into a single continuous run when possible.
            self.assertEqual(len(rids), 1)
            self.assertTrue(any(abs(w["y"] - 2.48) > 0.12 for w in new_rem if w.get("action") == "drive"))

    def test_stripes_opened_plans_local_patch_and_rejects_large_clear(self):
        with tempfile.TemporaryDirectory() as tmp:
            bp, lp, base, live, meta, poly = _make_room(tmp, h=100, w=140, res=0.05)
            _paint_world_rect(base, meta, 1.5, 1.5, 2.2, 2.2, 0)
            _save_pgm(bp, base)
            existing = _line_wps(4.0, 3.8, 6.0, 3.8, n=6, phase="stripe", run_id=5)
            res = patch_stripes_local(existing, 0, (1.8, 1.8), poly, 0.0, 0.25, meta, bp, lp, zid="lr", zname="Living Room", blocked=False)
            self.assertIsNotNone(res)
            new_rem, info = res
            self.assertEqual(info["mode"], "opened")
            self.assertGreaterEqual(info["added_runs"], 1)
            self.assertEqual(info["kept_runs"], 1)
            kept = [w for w in new_rem if w.get("run_id") == 5]
            self.assertEqual(len(kept), len(existing))
            added = [w for w in new_rem if w.get("run_id") != 5 and w.get("action") == "drive"]
            self.assertTrue(all(1.0 <= w["x"] <= 2.7 and 1.0 <= w["y"] <= 2.7 for w in added))
            # Clearing > 35% of the zone should return None (fall back to full replan).
            _paint_world_rect(base, meta, 0.2, 0.2, 5.8, 4.0, 0)
            _save_pgm(bp, base)
            self.assertIsNone(patch_stripes_local(existing, 0, (1.8, 1.8), poly, 0.0, 0.25, meta, bp, lp, zid="lr", zname="Living Room", blocked=False))

    def test_patch_zone_plan_local_does_not_call_plan_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            bp, lp, base, live, meta, poly = _make_room(tmp, h=100, w=140, res=0.05)
            _paint_world_rect(live, meta, 2.5, 0.3, 2.9, 0.7, 0)
            _save_pgm(lp, live)
            zp = {
                "zone_id": "lr", "zone_name": "Living Room", "polygon": poly, "sweep_angle_deg": 0.0,
                "edge_waypoints": _line_wps(0.5, 0.5, 5.5, 0.5, n=21, phase="edge"),
                "furniture_edge_waypoints": [],
                "stripe_waypoints": _line_wps(0.6, 3.8, 5.8, 3.8, n=10, phase="stripe", run_id=1),
            }
            with patch("coverage_planner.plan_coverage", side_effect=AssertionError("should not call full plan_coverage")):
                out = patch_zone_plan_local(zp, (0.5, 0.5), meta, bp, lp)
            self.assertIsNotNone(out)
            self.assertTrue(out.get("_segments"))
            self.assertEqual(len(out["stripe_waypoints"]), len(zp["stripe_waypoints"]))

    def test_replan_guard_local_only_keeps_plan_env_ver_for_far_spot(self):
        g = ReplanGuard("edge", plan_env_ver=1)
        self.assertTrue(g.can_replan_blocked(cur_env=2, pose_xy=(0.5, 0.5), target_xy=(1.0, 0.5)))
        g.record_result(cur_env=2, pose_xy=(0.5, 0.5), target_xy=(1.0, 0.5), accepted=True, blocked=True, local_only=True)
        self.assertEqual(g.plan_env_ver, 1)
        self.assertEqual(g.replan_count, 1)
        # Spot 1 is blocked from looping on the same env_ver.
        self.assertFalse(g.can_replan_blocked(cur_env=2, pose_xy=(0.5, 0.5), target_xy=(1.0, 0.5)))
        # Spot 2 on the far side of the room can still trigger on the same env_ver=2!
        self.assertTrue(g.can_replan_blocked(cur_env=2, pose_xy=(4.5, 3.5), target_xy=(5.0, 3.5)))

    def test_round3_fixes_opened_dedup_zone_stripe_fail_and_bridge_outside_zone(self):
        from local_stripe_replan import _try_bridge_gap_roi
        from web.transit_replan import try_local_fl_replan

        with tempfile.TemporaryDirectory() as tmp:
            bp, lp, base, live, meta, poly = _make_room(tmp, h=100, w=140, res=0.05)
            # ReplanGuard.mark_opened_handled blocks duplicate proactive trigger on same map pair
            g = ReplanGuard("stripe", plan_env_ver=1)
            g.mark_opened_handled(bp, lp)
            self.assertFalse(g.eval_zone_opened(2, (2.0, 2.0), bp, lp, lambda: True))
            # While reactive blocked trigger still works!
            self.assertTrue(g.can_replan_blocked(2, (4.0, 3.0), (4.5, 3.0)))

            # patch_zone_plan_local returns None if _patch_zone_stripes fails
            _paint_world_rect(live, meta, 2.5, 2.0, 2.9, 2.4, 0)
            _save_pgm(lp, live)
            zp = {
                "zone_id": "lr", "zone_name": "Living Room", "polygon": poly, "sweep_angle_deg": 0.0,
                "edge_waypoints": _line_wps(0.5, 0.5, 5.5, 0.5, n=15, phase="edge"),
                "furniture_edge_waypoints": [],
                "stripe_waypoints": _line_wps(0.5, 2.2, 5.5, 2.2, n=15, phase="stripe", run_id=1),
            }
            with patch("local_replan._patch_zone_stripes", return_value=None):
                self.assertIsNone(patch_zone_plan_local(zp, (0.5, 0.5), meta, bp, lp))

            # _try_bridge_gap_roi must NOT snap endpoints outside zone_sub across an obstacle
            roi = build_local_roi_masks(bp, lp, meta, [(2.0, 2.0), (3.0, 2.0)], zone_poly=[[0, 0], [1, 0], [1, 1], [0, 1]], pad_m=1.25)
            self.assertIsNotNone(roi)
            # Both points are outside zone_sub, so routing uses roi["safe"] cleanly (not empty zone_sub snap)
            detour = _try_bridge_gap_roi([(2.0, 2.2)], [(3.2, 2.2)], roi)
            self.assertIsNone(detour)  # gap > 0.70m

            # try_local_fl_replan tags detour as "furniture", uses active_floops, and avoids double-counting prefix
            fl = _line_wps(0.5, 2.2, 5.0, 2.2, n=19, phase="furniture")
            orig_other = _line_wps(0.5, 4.0, 2.0, 4.0, n=4, phase="furniture")
            zp_fl = {"zone_id": "lr", "zone_name": "Living Room", "polygon": poly, "furniture_edge_waypoints": [orig_other, fl], "stripe_waypoints": [], "_segments": []}
            runner = type("_R", (), {})()
            runner.lock = __import__("threading").Lock()
            runner.wp_total = 0
            runner._is_non_edge_seg = lambda s: len(s) >= 3 and s[2] not in ("edge", "edge_rev", "edge_reengage", "transit")
            runner._update_zone_preview_and_total = lambda *a, **k: None
            totals = []
            runner._recompute_total_steps = lambda sd, zps, zi, floops=None, stripes=None: (totals.append(sum(len(f) for f in (floops or []))), sd + sum(len(f) for f in (floops or [])))[1]
            runner.mgr = type("_M", (), {"meta": meta, "get_logger": lambda _s: type("_L", (), {"info": lambda *a: None})()})()
            rs = {"zone_plans": [zp_fl], "step_done": 3}
            active_floops = [fl]
            with patch("web.transit_replan.MAP_PGM", bp), patch("web.transit_replan.LIVE_ENV_PGM", lp), patch("web.transit_replan.KEEPOUT_PGM", ""), patch("web.transit_replan.MAP_DISPLAY_PGM", ""):
                ok = try_local_fl_replan(runner, rs, fl, w_idx=3, fl_idx=0, z_idx=0, zone_poly=poly, pose_xy=(1.25, 2.2), blocked=True, cur_env=2, guard=g, target_xy=(2.7, 2.2), active_floops=active_floops)
            self.assertTrue(ok)
            self.assertEqual(zp_fl["furniture_edge_waypoints"][0], fl)
            self.assertTrue(all(w.get("phase") == "furniture" for w in fl))
            self.assertEqual(totals[-1], len(fl) - 3)
            self.assertTrue(any(s[2] == "furniture" for s in zp_fl["_segments"]))
            self.assertFalse(any(s[2] == "edge" for s in zp_fl["_segments"]))
