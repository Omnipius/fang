#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Regression tests for clean coverage path planning on fine-resolution maps."""

import json
import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from coverage_planner import plan_coverage
from grid_ops import downsample_dijkstra_grid
from live_replan import _orient_stripe_run
from planner.edge_planner import _annotate_edge_corners, _start_closed_loop_mid_edge
from planner.grid_routing import _line_clear_on_mask
from planner.plan_builder import _emit_stripe_segments
from planner.pocket_planner import _plan_leg_maze_probes
from planner.ring_cleaner import _extract_edge_loops
from planner.stripe_planner import _choose_min_turn_stripes, _compute_lane_v_vals, count_diversion_turns
from planner.sweep_subdivider import _held_karp_subzone_order, _routed_jump_cells, _structural_split_mask, _subzone_dmap, plan_subdivided_stripes
from planner.zone_order import order_zones_optimal


class PlanCleanlinessTests(unittest.TestCase):
    def test_plan_coverage_ignores_sensor_features_bumper_overhangs(self):
        with tempfile.TemporaryDirectory() as td:
            h, w = 100, 100
            nav = np.full((h, w), 205, dtype=np.uint8)
            nav[10:90, 10:90] = 254
            nav[9, 10:90] = 0
            nav[90, 10:90] = 0
            nav[10:90, 9] = 0
            nav[10:90, 90] = 0
            disp = nav.copy()
            p_nav = os.path.join(td, "map.pgm")
            p_disp = os.path.join(td, "map_display.pgm")
            Image.fromarray(nav, "L").save(p_nav, format="PPM")
            Image.fromarray(disp, "L").save(p_disp, format="PPM")
            meta = {"resolution": 0.02, "origin": [0.0, 0.0, 0.0], "width": w, "height": h}
            zones = [{"id": "r1", "name": "Room", "polygon": [[0.2, 0.2], [1.8, 0.2], [1.8, 1.8], [0.2, 1.8]]}]

            p_clean = plan_coverage(zones, meta, p_nav, os.path.join(td, "no_ko.pgm"), display_pgm=p_disp, live_env_pgm=os.path.join(td, "no_live.pgm"), all_zones=zones)
            # Inject multiple confirmed bumper_overhang dots right across the middle of the room.
            feats = [
                {"id": f"ovh_{i}", "kind": "bumper_overhang", "x": 0.7 + i * 0.2, "y": 1.0, "hits": 4, "runs_seen": 2}
                for i in range(4)
            ]
            with open(os.path.join(td, "sensor_features.json"), "w", encoding="utf-8") as fh:
                json.dump(feats, fh)
            p_with_sf = plan_coverage(zones, meta, p_nav, os.path.join(td, "no_ko.pgm"), display_pgm=p_disp, live_env_pgm=os.path.join(td, "no_live.pgm"), all_zones=zones)

            self.assertEqual(p_clean["stats"], p_with_sf["stats"])
            self.assertEqual(p_clean["segments"], p_with_sf["segments"])

    def test_extract_edge_loops_excludes_inner_furniture_holes(self):
        mask = np.zeros((80, 80), dtype=bool)
        mask[5:75, 5:75] = True
        mask[25:45, 25:45] = False  # inner furniture island hole
        loops = _extract_edge_loops(mask, (10, 10), inside_shift_cells=0.26, res=0.02)
        self.assertEqual(len(loops), 1)
        # Disconnected outer rooms still both appear.
        two = np.zeros((40, 80), dtype=bool)
        two[5:35, 5:30] = True
        two[5:35, 50:75] = True
        self.assertEqual(len(_extract_edge_loops(two, (10, 10), inside_shift_cells=0.26, res=0.02)), 2)

    def test_choose_min_turn_stripes_prefers_long_vertical_hallway_runs(self):
        res = 0.02
        h, w = 220, 120
        mask = np.zeros((h, w), dtype=bool)
        # Narrow N-S hallway with a wider alcove at the top (mirroring real hallway).
        mask[20:200, 40:68] = True
        mask[20:60, 15:68] = True
        poly = [[0.3, 0.4], [1.4, 0.4], [1.4, 4.0], [0.8, 4.0], [0.8, 1.2], [0.3, 1.2]]
        chosen = _choose_min_turn_stripes(mask, mask, poly, lane_step=12, start_rc=(190, 50), res=res, ox=0.0, oy=0.0, h=h)
        self.assertEqual(chosen["angle_deg"], 90.0)
        self.assertLessEqual(chosen["u_turns"], 8)

    @staticmethod
    def _stamp_leg_cluster(safe_leg, legs_occ, base_c: int):
        for rr in (28, 52):
            for cc in (base_c, base_c + 10, base_c + 20):
                legs_occ[rr - 1 : rr + 2, cc - 1 : cc + 2] = True
                safe_leg[rr - 2 : rr + 3, cc - 2 : cc + 3] = False

    def test_leg_maze_probes_do_not_bridge_across_swept_open_floor(self):
        res = 0.02
        h, w = 80, 260
        z_mask = np.zeros((h, w), dtype=bool)
        z_mask[10:70, 10:250] = True
        safe_leg = z_mask.copy()
        legs_occ = np.zeros((h, w), dtype=bool)
        # Two separate leg clusters 3 m apart with wide already-covered open floor between them.
        self._stamp_leg_cluster(safe_leg, legs_occ, 30)
        self._stamp_leg_cluster(safe_leg, legs_occ, 200)
        covered = z_mask.copy()
        covered[34:46, 30:52] = False
        covered[34:46, 200:222] = False

        probes = _plan_leg_maze_probes(safe_leg, z_mask, legs_occ, covered, angles=(0.0, 1.5708), start_rc=(40, 15), res=res)
        self.assertGreaterEqual(len(probes), 1)
        for p0, p1 in probes:
            span_m = ((p0[0] - p1[0]) ** 2 + (p0[1] - p1[1]) ** 2) ** 0.5 * res
            self.assertLess(span_m, 1.5, f"Probe bridged swept floor: {span_m:.2f}m")

    def test_annotate_edge_corners_skips_micro_z_jog_but_tags_real_corners(self):
        # Closed loop with a 6 cm Z-jog along the north wall; real outer corners remain tagged.
        pts = [
            (0.0, 0.0), (2.0, 0.0), (2.0, 2.0),
            (1.1, 2.0), (1.1, 2.06), (0.0, 2.06),
            (0.0, 0.0),
        ]
        wps = [{"x": x, "y": y, "yaw": 0.0, "zone_id": "z", "zone_name": "Z", "phase": "edge"} for x, y in pts]
        out = _annotate_edge_corners(wps, inside_backup_m=0.075, outside_backup_max_m=0.19)
        self.assertNotIn("corner", out[3])
        self.assertNotIn("corner", out[4])
        self.assertEqual(out[1].get("corner"), "inside")
        self.assertEqual(out[2].get("corner"), "inside")
        self.assertEqual(out[5].get("corner"), "inside")

        # Staircase +90/-90/+90 with 7 cm steps (<=8 cm) must NOT lose its real corner tags.
        stair = [(0.0, 0.0), (2.0, 0.0), (2.0, 0.07), (2.07, 0.07), (2.07, 2.0), (0.0, 2.0), (0.0, 0.0)]
        swps = [{"x": x, "y": y, "yaw": 0.0, "zone_id": "z", "zone_name": "Z", "phase": "edge"} for x, y in stair]
        sout = _annotate_edge_corners(swps, inside_backup_m=0.075, outside_backup_max_m=0.19)
        self.assertEqual(sout[1].get("corner"), "inside")
        self.assertEqual(sout[3].get("corner"), "inside")

        # Minor wiggle before sharp corner must NOT suppress the sharp corner.
        wig = [(0.0, 0.0), (2.0, 0.0), (2.12, -0.05), (2.12, 2.0), (0.0, 2.0), (0.0, 0.0)]
        wwps = [{"x": x, "y": y, "yaw": 0.0, "zone_id": "z", "zone_name": "Z", "phase": "edge"} for x, y in wig]
        wout = _annotate_edge_corners(wwps, inside_backup_m=0.075, outside_backup_max_m=0.19)
        self.assertEqual(wout[2].get("corner"), "inside")

    def test_subdivider_splits_l_shaped_and_island_rooms_to_cut_turns(self):
        res = 0.02
        # L-shaped room: wide N-S hallway (1.0 x 3.2 m) + wide E-W wing (2.2 x 0.9 m).
        h, w = 200, 180
        l_mask = np.zeros((h, w), dtype=bool)
        l_mask[20:180, 110:160] = True
        l_mask[20:65, 15:160] = True
        l_poly = [[0.3, 0.4], [3.2, 0.4], [3.2, 3.6], [2.2, 3.6], [2.2, 1.3], [0.3, 1.3]]
        whole_l = _choose_min_turn_stripes(l_mask, l_mask, l_poly, 12, (170, 130), res, 0.0, 0.0, h)
        sub_l = plan_subdivided_stripes(l_mask, l_mask, l_poly, 12, (170, 130), res, 0.0, 0.0, h)
        self.assertGreaterEqual(sub_l["subzone_count"], 2)
        self.assertLess(sub_l["u_turns"], whole_l["u_turns"])
        self.assertGreaterEqual(sub_l["covered_cells"], 0.96 * whole_l["covered_cells"])

        # Non-viable whole_cand (>4% lower coverage) must never be reverted to.
        from planner.sweep_subdivider import _select_best_partition
        wc = {"covered_cells": 900, "_cost": 10.0, "subzone_count": 1}
        sub_hi = {"covered_cells": 1000, "_cost": 11.0, "subzone_count": 2}
        picked = _select_best_partition([wc, sub_hi], wc, wc["_cost"])
        self.assertEqual(picked["subzone_count"], 2)

    def test_emit_stripe_segments_preserves_short_transit_phase(self):
        state = {"prev_rc": None, "segments": [], "est_len": 0.0, "transit_len": 0.0}
        ctx = {"h": 100, "res": 0.02, "ox": 0.0, "oy": 0.0, "safe": np.ones((100, 100), dtype=bool), "safe_leg": np.ones((100, 100), dtype=bool), "lane_step": 12, "has_leg_probes": False}
        wps = [
            {"x": 0.40, "y": 0.40, "phase": "stripe", "action": "drive"},
            {"x": 0.80, "y": 0.60, "phase": "transit_stripe", "action": "drive"},
            {"x": 1.20, "y": 0.60, "phase": "stripe", "action": "drive"},
        ]
        _emit_stripe_segments(state, wps, "living_room", ctx)
        phases = [s[2] for s in state["segments"]]
        self.assertEqual(phases, ["transit_stripe", "stripe"])
        self.assertGreater(state["transit_len"], 0.4)

    def test_order_zones_optimal_visits_branch_before_continuing(self):
        h, w, res = 120, 120, 0.05
        nav = np.zeros((h, w), dtype=bool)
        # Vertical hallway connecting entryway (south) to dining/kitchen (east) and powder (west branch).
        nav[70:110, 45:65] = True   # entryway
        nav[25:75, 48:62] = True    # hallway
        nav[22:42, 15:52] = True    # powder room (dead-end west branch)
        nav[25:60, 60:90] = True    # dining room (slightly closer to hallway entry than powder)
        nav[15:55, 88:112] = True   # kitchen
        zones = [
            {"id": "entryway", "name": "Entryway", "polygon": [[2.2, 0.5], [3.3, 0.5], [3.3, 2.5], [2.2, 2.5]]},
            {"id": "hallway", "name": "Hallway", "polygon": [[2.35, 2.25], [3.15, 2.25], [3.15, 4.75], [2.35, 4.75]]},
            {"id": "dining_room", "name": "Dining", "polygon": [[3.0, 3.0], [4.55, 3.0], [4.55, 4.75], [3.0, 4.75]]},
            {"id": "powder_room", "name": "Powder", "polygon": [[0.7, 3.9], [2.5, 3.9], [2.5, 4.9], [0.7, 4.9]]},
            {"id": "kitchen", "name": "Kitchen", "polygon": [[4.4, 3.25], [5.65, 3.25], [5.65, 5.25], [4.4, 5.25]]},
        ]
        ctx = {"h": h, "w": w, "res": res, "ox": 0.0, "oy": 0.0, "alcove_by_zid": {}, "zone_masks": {}}
        ordered, reps = order_zones_optimal(zones, nav, nav, ctx, start_rc=(105, 55))
        ids = [z["id"] for z in ordered]
        self.assertEqual(ids, ["entryway", "hallway", "powder_room", "dining_room", "kitchen"])
        self.assertEqual(len(reps), len(zones))

    def test_start_closed_loop_mid_edge_prefers_boundary_near_ref(self):
        pts = [(0.0, 0.0), (1.0, 0.0), (1.0, 4.0), (0.0, 4.0), (0.0, 0.0)]
        wps = [{"x": x, "y": y, "yaw": 0.0, "zone_id": "hall", "zone_name": "Hall", "phase": "edge", "corner": "inside"} for x, y in pts]
        rot = _start_closed_loop_mid_edge(wps, ctx=None, ref_xy=(0.5, -0.05))
        self.assertAlmostEqual(rot[0]["y"], 0.0, places=2)
        self.assertLessEqual(abs(rot[0]["x"] - 0.5), 0.35)

    def test_hallway_alcove_subdivides_to_cut_turns(self):
        res = 0.02
        h, w = 260, 120
        mask = np.zeros((h, w), dtype=bool)
        # Main vertical hallway (0.48 m x 4.4 m) + narrow NW alcove (1.0 m x 0.34 m).
        mask[20:240, 70:94] = True
        mask[20:37, 20:94] = True
        poly = [[0.4, 4.4], [1.88, 4.4], [1.88, 0.4], [1.4, 0.4], [1.4, 4.06], [0.4, 4.06]]
        whole = _choose_min_turn_stripes(mask, mask, poly, 12, (230, 82), res, 0.0, 0.0, h)
        sub = plan_subdivided_stripes(mask, mask, poly, 12, (230, 82), res, 0.0, 0.0, h, safe_walls=mask)
        self.assertGreaterEqual(sub["subzone_count"], 2)
        self.assertLess(sub["u_turns"], whole["u_turns"])
        self.assertGreaterEqual(sub["covered_cells"], 0.96 * whole["covered_cells"])

    def _assert_runs_clear(self, runs: list, safe_nav: np.ndarray):
        for run in runs:
            for pr, pc in run:
                self.assertTrue(bool(safe_nav[int(round(pr)), int(round(pc))]))
            for a_pt, b_pt in zip(run[:-1], run[1:]):
                self.assertTrue(_line_clear_on_mask(safe_nav, a_pt, b_pt), f"Segment clipped leg_blocked: {a_pt}->{b_pt}")

    def test_leg_diversion_bridges_isolated_leg_not_solid_wall(self):
        res, h, w = 0.02, 80, 240
        safe_walls = np.zeros((h, w), dtype=bool)
        safe_walls[10:70, 10:230] = True
        leg_blocked = np.zeros((h, w), dtype=bool)
        leg_blocked[32:48, 114:126] = True
        safe_nav = safe_walls & (~leg_blocked)
        poly = [[0.2, 0.2], [4.6, 0.2], [4.6, 1.4], [0.2, 1.4]]
        bridged = _choose_min_turn_stripes(safe_nav, safe_nav, poly, 12, (40, 20), res, 0.0, 0.0, h, leg_blocked=leg_blocked, safe_walls=safe_walls)
        self.assertTrue(any(len(run) >= 3 for run in bridged["runs"]), "Expected polyline diversion around isolated leg")
        self._assert_runs_clear(bridged["runs"], safe_nav)
        solid_walls = safe_walls.copy()
        solid_walls[:, 114:126] = False
        blocked = _choose_min_turn_stripes(solid_walls.copy(), solid_walls.copy(), poly, 12, (40, 20), res, 0.0, 0.0, h, leg_blocked=leg_blocked, safe_walls=solid_walls)
        self.assertTrue(all(len(run) == 2 for run in blocked["runs"]), "Must not bridge across solid divider/wall")

    def test_held_karp_parity_lane_spacing_structural_mask_and_leg_fallback(self):
        # 1. Held-Karp excludes d_start[first] from jump_len (matches greedy & whole cost parity).
        nav = np.ones((80, 120), dtype=bool)
        rl = [[((40.0, 80.0), (40.0, 100.0))], [((41.0, 80.0), (41.0, 100.0))]]
        _runs, _dist_m, jump_cells = _held_karp_subzone_order(rl, nav, start_rc=(40, 10), exit_rc=None, roi=(0, 79, 0, 119), res=0.02)
        self.assertLessEqual(jump_cells, 1.5, f"d_start leaked into jump_len: {jump_cells}")

        # 2. _compute_lane_v_vals returns 1 centered lane for span in (0.85, 1.0] * lane_step.
        self.assertEqual(len(_compute_lane_v_vals(0.0, 11.4, lane_step=12)), 1)
        self.assertEqual(len(_compute_lane_v_vals(0.0, 16.0, lane_step=12)), 2)

        # 3. _structural_split_mask plugs enclosed interior holes, NOT bbox-edge notches.
        sc = np.zeros((60, 60), dtype=bool)
        sc[10:50, 10:50] = True
        sc[26:32, 26:32] = False  # enclosed interior hole
        sc[10:14, 10:12] = False  # notch touching sc bbox edge
        sw = np.zeros((60, 60), dtype=bool)
        sw[4:56, 4:56] = True
        lb = np.zeros((60, 60), dtype=bool)
        lb[26:32, 26:32] = True
        lb[10:14, 10:12] = True
        sm = _structural_split_mask(sc, lb, sw, res=0.02)
        self.assertTrue(bool(sm[29, 29]))
        self.assertFalse(bool(sm[12, 11]))

        # 4. zone_order falls back to safe_leg for a middle leg_only zone between two edge_safe zones.
        edge_safe = np.zeros((60, 110), dtype=bool)
        edge_safe[10:50, 5:30] = True
        edge_safe[10:50, 75:105] = True
        safe_leg = np.zeros((60, 110), dtype=bool)
        safe_leg[10:50, 5:105] = True
        zs = [
            {"id": "a", "name": "A", "polygon": [[0.2, 0.2], [1.5, 0.2], [1.5, 2.2], [0.2, 2.2]]},
            {"id": "c", "name": "C", "polygon": [[3.75, 0.2], [5.25, 0.2], [5.25, 2.2], [3.75, 2.2]]},
            {"id": "mid", "name": "Mid", "polygon": [[1.7, 0.2], [3.55, 0.2], [3.55, 2.2], [1.7, 2.2]]},
        ]
        ctx = {"h": 60, "w": 110, "res": 0.05, "ox": 0.0, "oy": 0.0, "alcove_by_zid": {}, "zone_masks": {}}
        ordered, _reps = order_zones_optimal(zs, edge_safe, safe_leg, ctx, start_rc=(30, 15))
        self.assertEqual([z["id"] for z in ordered], ["a", "mid", "c"])

    def test_downsample_dijkstra_does_not_bridge_thin_barrier_at_1cm(self):
        import math
        from planner.grid_routing import _dijkstra_dist_map
        m = np.ones((100, 100), dtype=bool)
        m[:, 49:51] = False  # 2 cm solid wall at 1 cm/px
        dist = downsample_dijkstra_grid(m, (50, 20), res=0.01)
        self.assertTrue(math.isfinite(float(dist[50, 40])))
        self.assertFalse(math.isfinite(float(dist[50, 60])))
        self.assertFalse(math.isfinite(float(dist[20, 80])))

        # Narrow 2 px doorway straddling coarse boundary must remain reachable via fine fallback.
        sq = np.zeros((40, 40), dtype=bool)
        sq[5:35, 2:19] = True
        sq[5:35, 21:38] = True
        sq[19:21, 18:22] = True  # 2-px doorway straddling row 20 (k=2 at res=0.02)
        d_sq = _dijkstra_dist_map(sq, (20, 10), bound_box=None, targets={(20, 30)}, res=0.02)
        self.assertTrue(math.isfinite(float(d_sq[20, 30])))

        # Fine-only bridge of length 3*k (6 cells at k=2) must have zero interior inf holes.
        br = np.zeros((20, 20), dtype=bool)
        br[0:2, 0:2] = True
        br[0, 0:7] = True
        br[0:2, 6:8] = True
        d_br = downsample_dijkstra_grid(br, (0, 0), res=0.02)
        self.assertTrue(all(math.isfinite(float(d_br[0, c])) for c in range(7)))

        # Narrow 2-px doorway in _zone_pairwise_costs (dm0_edge) and _extract_edge_loops (nav_mask).
        from planner.zone_order import _zone_pairwise_costs
        door = np.zeros((60, 80), dtype=bool)
        door[10:50, 5:35] = True    # west room with start_rc at south
        door[10:50, 39:75] = True   # east room
        door[11:13, 34:40] = True   # off-center north 2-px doorway (k=2 at res=0.02)
        dzs = [
            {"id": "west", "name": "West", "polygon": [[0.1, 0.2], [0.7, 0.2], [0.7, 1.0], [0.1, 1.0]]},
            {"id": "east", "name": "East", "polygon": [[0.78, 0.2], [1.5, 0.2], [1.5, 1.0], [0.78, 1.0]]},
        ]
        dctx = {"h": 60, "w": 80, "res": 0.02, "ox": 0.0, "oy": 0.0, "alcove_by_zid": {}, "zone_masks": {}}
        _reps_d, d_start_d, _dist_d = _zone_pairwise_costs(dzs, door, door, dctx, start_rc=(45, 15))
        self.assertLess(d_start_d[1], 100.0, f"dm0_edge failed to cross 2-px doorway: {d_start_d[1]}")
        east_mask = np.zeros_like(door)
        east_mask[10:50, 39:75] = True
        loops = _extract_edge_loops(east_mask, start_rc=(45, 15), inside_shift_cells=0.26, res=0.02, nav_mask=door)
        self.assertEqual(len(loops), 1)
        # Entry must rotate to the north doorway corner (~10.3, 39.3), NOT Euclidean-nearest south corner (~48.7, 39.3).
        self.assertLess(loops[0][0][0], 20.0, f"Loop did not rotate to north doorway: {loops[0][0]}")

    def test_orient_stripe_run_preserves_mid_run_rotates(self):
        run = [
            {"x": 0.0, "y": 0.0, "yaw": 0.0, "phase": "stripe_turn", "action": "rotate", "zone_id": "z", "zone_name": "Z"},
            {"x": 0.0, "y": 0.0, "yaw": 0.0, "phase": "stripe", "action": "drive", "zone_id": "z", "zone_name": "Z"},
            {"x": 0.5, "y": 0.0, "yaw": 0.0, "phase": "stripe", "action": "drive", "zone_id": "z", "zone_name": "Z"},
            {"x": 0.5, "y": 0.0, "yaw": 0.78, "phase": "stripe_turn", "action": "rotate", "zone_id": "z", "zone_name": "Z"},
            {"x": 0.8, "y": 0.3, "yaw": 0.78, "phase": "stripe", "action": "drive", "zone_id": "z", "zone_name": "Z"},
            {"x": 1.3, "y": 0.3, "yaw": 0.0, "phase": "stripe_turn", "action": "rotate", "zone_id": "z", "zone_name": "Z"},
            {"x": 1.3, "y": 0.3, "yaw": 0.0, "phase": "stripe", "action": "drive", "zone_id": "z", "zone_name": "Z"},
            {"x": 1.3, "y": 0.3, "yaw": 1.57, "phase": "stripe_turn", "action": "rotate", "zone_id": "z", "zone_name": "Z"},
        ]
        fwd = _orient_stripe_run(run, (0.0, 0.0))
        self.assertEqual(fwd[0]["action"], "drive")
        self.assertEqual(fwd[-1]["action"], "drive")
        self.assertEqual(sum(1 for w in fwd if w["action"] == "rotate"), 2)

        rev = _orient_stripe_run(run, (1.4, 0.3))
        self.assertEqual(rev[0]["action"], "drive")
        self.assertEqual(rev[-1]["action"], "drive")
        self.assertAlmostEqual(rev[0]["x"], 1.3, places=2)
        self.assertAlmostEqual(abs(rev[0]["yaw"]), 3.142, places=2)
        self.assertGreaterEqual(sum(1 for w in rev if w["action"] == "rotate"), 2)

        # Reversed run starting with a < 0.08 m step still backfills leading yaw accurately.
        short_lead = [
            {"x": 0.50, "y": 0.30, "yaw": 0.0, "phase": "stripe", "action": "drive", "zone_id": "z", "zone_name": "Z"},
            {"x": 1.25, "y": 0.30, "yaw": 0.0, "phase": "stripe", "action": "drive", "zone_id": "z", "zone_name": "Z"},
            {"x": 1.30, "y": 0.30, "yaw": 0.0, "phase": "stripe", "action": "drive", "zone_id": "z", "zone_name": "Z"},
        ]
        rev_s = _orient_stripe_run(short_lead, (1.40, 0.30))
        self.assertAlmostEqual(abs(rev_s[0]["yaw"]), 3.142, places=2)
        self.assertAlmostEqual(abs(rev_s[1]["yaw"]), 3.142, places=2)

    def test_diversion_turns_counted_on_bridged_runs(self):
        self.assertEqual(count_diversion_turns([((0.0, 0.0), (0.0, 20.0))]), 0)
        # Duplicate consecutive vertices must never count as phantom 90-deg turns.
        self.assertEqual(count_diversion_turns([((0.0, 10.0), (0.0, 0.0), (0.0, 0.0), (0.0, -10.0))]), 0)
        self.assertEqual(count_diversion_turns([((0.0, 0.0), (0.0, 10.0), (6.0, 15.0), (0.0, 20.0), (0.0, 30.0))]), 3)
        with tempfile.TemporaryDirectory() as td:
            h, w = 80, 80
            nav = np.full((h, w), 205, dtype=np.uint8)
            nav[10:70, 10:70] = 254
            nav[9, 10:70] = nav[70, 10:70] = nav[10:70, 9] = nav[10:70, 70] = 0
            p_nav = os.path.join(td, "map.pgm")
            Image.fromarray(nav, "L").save(p_nav, format="PPM")
            meta = {"resolution": 0.02, "origin": [0.0, 0.0, 0.0], "width": w, "height": h}
            zones = [{"id": "r1", "name": "Room", "polygon": [[0.2, 0.2], [1.4, 0.2], [1.4, 1.4], [0.2, 1.4]]}]
            plan = plan_coverage(zones, meta, p_nav, os.path.join(td, "no_ko.pgm"), live_env_pgm=os.path.join(td, "no_live.pgm"), all_zones=zones)
            self.assertEqual(plan["stats"]["diversion_turns"], 0)

    def test_subzone_dmap_fast_fallback_and_routed_jump_cells(self):
        import math
        # Disconnected pocket at 1 cm/px uses downsampled fallback cleanly.
        m = np.zeros((100, 100), dtype=bool)
        m[10:40, 10:40] = True
        m[60:90, 60:90] = True
        dmap = _subzone_dmap(m, (20, 20), (0, 45, 0, 45), {(75, 75)}, res=0.01)
        self.assertTrue(math.isfinite(float(dmap[30, 30])))
        self.assertFalse(math.isfinite(float(dmap[75, 75])))

        # Obstacle-aware jump distance strictly exceeds Euclidean when a wall intervenes.
        wmask = np.ones((60, 60), dtype=bool)
        wmask[10:50, 28:32] = False
        jd = _routed_jump_cells(wmask, (30.0, 15.0), (30.0, 45.0))
        self.assertGreater(jd, math.hypot(0.0, 30.0) + 10.0)

    def test_cell_order_closest_endpoint_and_multi_variant_hk(self):
        from planner.cell_order import build_cell_seq, cell_variants, order_blocks_hk_multi
        cell = [
            {"lane_idx": 0, "p0": (10.0, 10.0), "p1": (50.0, 10.0), "pts": [(10.0, 10.0), (50.0, 10.0)]},
            {"lane_idx": 1, "p0": (55.0, 22.0), "p1": (100.0, 22.0), "pts": [(55.0, 22.0), (100.0, 22.0)]},
        ]
        runs, intra = build_cell_seq(cell, rev_order=False, init_rev=False, res=0.02)
        self.assertEqual(runs[1][0], (55.0, 22.0))
        self.assertLess(intra, 20.0)
        self.assertGreaterEqual(len(cell_variants(cell, res=0.02)), 2)
        nav = np.ones((120, 120), dtype=bool)
        b0 = [[((20.0, 20.0), (80.0, 20.0))], [((80.0, 20.0), (20.0, 20.0))]]
        b1 = [[((20.0, 60.0), (80.0, 60.0))], [((80.0, 60.0), (20.0, 60.0))]]
        ordered, _dm, _jc, _ds, de = order_blocks_hk_multi([b0, b1], nav, (20, 15), (80, 65), (0, 119, 0, 119), 0.02)
        self.assertEqual((ordered[0][0], ordered[-1][-1]), ((20.0, 20.0), (80.0, 60.0)))
        self.assertLess(de, 10.0)

    def test_odd_parity_corridor_eliminates_deadhead(self):
        import math
        from planner.stripe_planner import _plan_stripes_for_angle
        res, h, w = 0.02, 220, 80
        cleanable = np.zeros((h, w), dtype=bool)
        cleanable[20:190, 30:48] = True
        safe_nav = np.zeros((h, w), dtype=bool)
        safe_nav[10:205, 15:65] = True
        r = _plan_stripes_for_angle(cleanable, safe_nav, math.pi * 0.5, 12, (195, 39), res=res, safe_walls=safe_nav, exit_rc=(15, 39))
        self.assertEqual(r["num_runs"], 3)
        d_se = (math.hypot(r["runs"][0][0][0] - 195, r["runs"][0][0][1] - 39) + math.hypot(r["runs"][-1][-1][0] - 15, r["runs"][-1][-1][1] - 39)) * res
        self.assertLess(d_se, 0.6)

    def test_insert_pockets_min_cost_and_parity_propagation(self):
        from planner.cell_order import insert_pockets_min_cost
        nav = np.ones((120, 120), dtype=bool)
        runs = [((10.0, 10.0), (80.0, 10.0)), ((80.0, 30.0), (10.0, 30.0)), ((10.0, 50.0), (80.0, 50.0)), ((80.0, 70.0), (10.0, 70.0))]
        pocket = ((80.0, 20.0), (10.0, 20.0))
        out = insert_pockets_min_cost(runs, [pocket], nav, res=0.02)
        self.assertEqual((len(out), out[1]), (5, pocket))
        for a, b in zip(out[:-1], out[1:]):
            self.assertLess(((b[0][0] - a[-1][0]) ** 2 + (b[0][1] - a[-1][1]) ** 2) ** 0.5 * 0.02, 0.45)
        # With start_rc at (0,0) and exit_rc at (0,100), a distant pocket must append (idx=1), not prepend (idx=0).
        pk_far = ((50.0, 60.0), (50.0, 80.0))
        out_s = insert_pockets_min_cost([((0.0, 0.0), (0.0, 100.0))], [pk_far], nav, res=0.02, exit_rc=(0.0, 100.0), start_rc=(0.0, 0.0))
        self.assertEqual(out_s[0], ((0.0, 0.0), (0.0, 100.0)))

    def test_filter_and_cluster_leg_probes_drops_micro_slivers_keeps_real_clusters(self):
        from planner.pocket_planner import filter_and_cluster_leg_probes
        z_mask = np.zeros((220, 220), dtype=bool)
        z_mask[10:210, 10:210] = True
        probes = [((20.0, 20.0), (20.0, 26.0)), ((140.0, 120.0), (180.0, 120.0)), ((140.0, 134.0), (180.0, 134.0))]
        clusters = filter_and_cluster_leg_probes(probes, z_mask, z_mask, np.zeros_like(z_mask), (100, 100), res=0.02)
        self.assertEqual([len(c) for c in clusters], [2])

    def test_order_furniture_loops_opt_snaps_touching_islands_to_junction(self):
        import math
        from planner.cell_order import order_furniture_loops_opt
        from planner.plan_builder import _floop_pt_dist, _snap_floop_pts
        h, w, res = 140, 140, 0.02
        edge_safe = np.ones((h, w), dtype=bool)
        z_mask = np.zeros((h, w), dtype=bool)
        z_mask[10:130, 10:130] = True
        l1 = [(20.0, 20.0), (20.0, 60.0), (70.0, 60.0), (70.0, 20.0), (20.0, 20.0)]
        l2 = [(72.0, 20.0), (72.0, 60.0), (120.0, 60.0), (120.0, 20.0), (72.0, 20.0)]
        ctx = {"h": h, "w": w, "res": res, "edge_safe": edge_safe, "leg_blocked": np.zeros((h, w), dtype=bool)}
        floops, _end = order_furniture_loops_opt([l1, l2], {"id": "z", "name": "Z"}, z_mask, (20, 40), ctx, _snap_floop_pts, _floop_pt_dist)
        self.assertEqual(len(floops), 2)
        self.assertLessEqual(math.hypot(floops[1][0][0] - floops[0][-1][0], floops[1][0][1] - floops[0][-1][1]) * res, 0.12)

    def test_find_zone_doorway_rc_returns_boundary_not_far_medoid(self):
        from planner.zone_order import find_zone_doorway_rc
        nav = np.zeros((100, 120), dtype=bool)
        nav[10:90, 5:45] = nav[10:90, 55:115] = nav[12:18, 44:56] = True
        za = {"id": "a", "name": "A", "polygon": [[0.25, 0.5], [2.25, 0.5], [2.25, 4.5], [0.25, 4.5]]}
        zb = {"id": "b", "name": "B", "polygon": [[2.75, 0.5], [5.75, 0.5], [5.75, 4.5], [2.75, 4.5]]}
        ctx = {"h": 100, "w": 120, "res": 0.05, "ox": 0.0, "oy": 0.0, "alcove_by_zid": {}, "zone_masks": {}}
        dr = find_zone_doorway_rc(za, zb, nav, nav, ctx)
        self.assertTrue(dr[1] < 65 and dr[0] < 35)


if __name__ == "__main__":
    unittest.main()
