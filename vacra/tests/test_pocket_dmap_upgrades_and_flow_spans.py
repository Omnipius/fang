# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for pocket distance-map upgrades and YAML flow spans."""

import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
APP_DIR = REPO / "vacra" / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from grid_ops import _coarse_k, downsample_dijkstra_batch, downsample_dijkstra_grid
from launch_yaml_edit import _effective_cmp_head, _replace_next_line_scalar, _replace_section_yaml_filename, _replace_yaml_scalar
from launch_yaml_scan import find_flow_yaml_fn_span
from map_yaml import parse_map_yaml
from planner import cell_order_helpers as coh
from planner.pocket_planner import _bbox_slice, _maybe_keep_probe, _stamp_pocket_gain
from web.routes_control import nav_busy_msg
from web.standby_helpers import update_last_known_fuel
from zones_manager import ZonesManager

class TestPocketDmapUpgradesAndFlowSpansPlanner(unittest.TestCase):
    def test_coarse_k_half_up(self):
        self.assertEqual(_coarse_k(0.02, 0.05), 3)
        self.assertEqual(_coarse_k(0.025, 0.05), 2)
        self.assertEqual(_coarse_k(0.05, 0.05), 1)

    def test_downsample_batch_matches_single(self):
        mask = np.ones((24, 24), dtype=bool)
        mask[10:14, 12] = False
        roi = (2, 21, 2, 21)
        starts = [(4, 4), (18, 18), (4, 18)]
        tgts = {(18, 4), (4, 18)}
        batch = downsample_dijkstra_batch(mask, starts, 0.02, bound_box=roi, targets=tgts)
        singles = [downsample_dijkstra_grid(mask, s, 0.02, bound_box=roi, targets=tgts) for s in starts]
        for b, s in zip(batch, singles):
            np.testing.assert_allclose(b, s, equal_nan=True)

    def test_room_dmap_cache_respects_res_and_complete(self):
        nav = np.ones((10, 10), dtype=bool)
        dm = np.zeros((10, 10), dtype=np.float64)
        with coh.room_dmap_cache():
            coh.store_room_sub_dmap(nav, (1, 1), (0, 9, 0, 9), dm, res=0.02, is_complete=False, used_full=True)
            self.assertIsNone(coh.room_cached_sub_dmap(nav, (1, 1), (0, 9, 0, 9), None, res=0.02))
            self.assertIsNone(coh.room_cached_sub_dmap(nav, (1, 1), (0, 9, 0, 9), {(5, 5)}, res=0.05))
            self.assertIs(coh.room_cached_sub_dmap(nav, (1, 1), (0, 9, 0, 9), {(5, 5)}, res=0.02), dm)

    def test_pocket_dmap_upgrade_uses_all_targets_and_marks_full(self):
        nav = np.ones((8, 8), dtype=bool)
        dm_inf = np.full((8, 8), np.inf)
        calls = []

        def fake_full(sn, ka, bound_box=None, targets=None, res=0.05):
            calls.append((bound_box, targets))
            return np.zeros((8, 8))

        dmaps = {(0, 0): (dm_inf, False)}
        out = coh._upgrade_pocket_dmap(dmaps, dmaps[(0, 0)], nav, (0, 0), (5, 5), True, None, 0.05, fake_full)
        self.assertEqual(calls, [(None, None)])
        self.assertTrue(dmaps[(0, 0)][1])
        self.assertEqual(float(out[5, 5]), 0.0)

    def test_bbox_slice_oob_clamped(self):
        r0, r1, c0, c1 = _bbox_slice([(100.0, 100.0)], (10, 10), 2.0)
        self.assertEqual((r0, r1, c0, c1), (10, 10, 10, 10))
        mask = np.zeros((10, 10), dtype=bool)
        self.assertIsNone(_stamp_pocket_gain((100.0, 100.0), (102.0, 102.0), mask, mask.copy(), 1, 1.0))
        kept = []
        _maybe_keep_probe(kept, mask.copy(), ((100.0, 100.0), (102.0, 102.0)), mask, mask, 1.0, 0.05)
        self.assertEqual(kept, [])

    def test_filter_pockets_by_cleanable_gain_filters_slivers_and_overlaps(self):
        from planner.pocket_helpers import filter_pockets_by_cleanable_gain
        from planner.pocket_planner import _stamp_polyline

        covered = np.zeros((100, 100), dtype=bool)
        cleanable = np.ones((100, 100), dtype=bool)
        # Restrict cleanable around the sliver so its brush disk gains < 0.055 m^2.
        cleanable[:30, :30] = False
        cleanable[10, 10:12] = True
        sliver = ((10.0, 10.0), (10.0, 11.0))
        real = ((50.0, 20.0), (50.0, 50.0))
        overlap = ((50.0, 22.0), (50.0, 48.0))
        oob = ((150.0, 150.0), (160.0, 160.0))
        kept = filter_pockets_by_cleanable_gain(
            [oob, sliver, real, overlap], covered, cleanable, 0.02, 0.140, 0.055, _bbox_slice, _stamp_polyline
        )
        self.assertEqual(kept, [real])
        self.assertTrue(bool(covered[50, 35]))

    def test_post_probe_pockets_recovers_leg_adjacent_gap_without_open_room_bloat(self):
        from planner import plan_builder as pb

        res, h, w = 0.02, 160, 160
        z_mask = np.zeros((h, w), dtype=bool)
        z_mask[10:150, 10:150] = True
        small_obs = np.zeros((h, w), dtype=bool)
        small_obs[78:82, 78:82] = True
        covered = z_mask.copy()
        # Leave an open 0.12 m^2 pocket near small_obs (inside 0.45 m deep_int dilation) uncovered.
        covered[62:80, 50:68] = False
        chosen = {"runs": [((20.0, 20.0), (20.0, 140.0))]}
        ctx = {"res": res, "safe": z_mask, "lane_step": 12, "brush_half_w": 0.140}
        extra = pb._plan_post_probe_pockets(covered, z_mask, chosen, [], [0.0, 1.5708], (20, 20), ctx)
        self.assertGreaterEqual(len(extra), 1)
        # Already-covered open room produces zero extra pocket runs.
        self.assertEqual(pb._plan_post_probe_pockets(z_mask.copy(), z_mask, chosen, [], [0.0, 1.5708], (20, 20), ctx), [])

class TestPocketDmapUpgradesAndFlowSpansPortability(unittest.TestCase):
    def test_flow_val_end_comment_and_nested(self):
        src = "map_server:\n  ros__parameters: { yaml_filename: old.yaml # keep comment\n  }\n"
        out = _replace_section_yaml_filename(src, "map_server", "/new/map.yaml")
        self.assertIn('yaml_filename: "/new/map.yaml" # keep comment', out)

    def test_flow_span_ignores_list_and_nested_map(self):
        self.assertIsNone(find_flow_yaml_fn_span("other: [yaml_filename: bad]"))
        self.assertIsNone(find_flow_yaml_fn_span("outer: { inner: { yaml_filename: bad } }", target_depth=1))
        span = find_flow_yaml_fn_span("}, yaml_filename: good.yaml", start_depth=2, target_depth=1)
        self.assertIsNotNone(span)

    def test_anchored_params_flow_and_nested_close(self):
        src = "map_server:\n  ros__parameters: &p { nested: { a: 1 }, yaml_filename: old.yaml }\n"
        out = _replace_section_yaml_filename(src, "map_server", "/new/map.yaml")
        self.assertIn('yaml_filename: "/new/map.yaml"', out)
        self.assertIn("nested: { a: 1 }", out)

    def test_header_line_nested_flow_section(self):
        src = "map_server: {\n  ros__parameters: { yaml_filename: old.yaml }\n}\n"
        out = _replace_section_yaml_filename(src, "map_server", "/new/map.yaml")
        self.assertIn('yaml_filename: "/new/map.yaml"', out)

    def test_effective_cmp_head_strips_tag(self):
        lines = ["cost: !!float\n", "  0.22\n"]
        self.assertEqual(_effective_cmp_head("!!float", lines, 0).strip(), "0.22")

    def test_next_line_scalar_preserves_comments(self):
        lines = ["k:\n", "  # keep me\n", "  # and me\n"]
        self.assertFalse(_replace_next_line_scalar(lines, 0, "k: new", "", "\n"))
        out = _replace_yaml_scalar("k:\n  # keep me\n", "k", "new")
        self.assertIn("# keep me", out)

    def test_map_yaml_strips_props(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "map.yaml"
            p.write_text('image: &img "a # b.pgm"\nresolution: !!float "0.025"\norigin: &orig [-1.0, -2.0, 0.0]\n', encoding="utf-8")
            meta = parse_map_yaml(str(p))
        self.assertEqual(meta["image"], "a # b.pgm")
        self.assertAlmostEqual(meta["resolution"], 0.025)
        self.assertEqual(meta["origin"], [-1.0, -2.0, 0.0])

    def test_nav_busy_msg_checks_auto_cal_and_docking(self):
        mgr = SimpleNamespace(stack_mode="nav", calib_active=False, docking_active=True, is_running=lambda: False)
        self.assertIn("docking", nav_busy_msg({"mgr": mgr}))
        mgr2 = SimpleNamespace(stack_mode="nav", calib_active=True, docking_active=False, is_running=lambda: False)
        self.assertIn("calibration", nav_busy_msg({"mgr": mgr2}))
        mgr3 = SimpleNamespace(stack_mode="nav", calib_active=False, docking_active=False, is_running=lambda: True, get_live_state=lambda: {"status": {"busy": "auto_cal"}})
        self.assertIn("calibration", nav_busy_msg({"mgr": mgr3}))

    def test_upsert_cleaning_zone_preserves_meta_and_syncs_label(self):
        with tempfile.TemporaryDirectory() as td:
            zm = ZonesManager(str(pathlib.Path(td) / "zones.json"))
            zm.data["cleaning_zones"] = [{"id": "r1", "name": "Old", "color": "#ff0000", "color_custom": True, "label_xy": [1.0, 2.0], "area_m2": 9.5, "polygon": [[0, 0], [1, 0], [1, 1]]}]
            zm.data["room_labels"] = [{"id": "r1", "name": "Old", "color": "#ff0000", "color_custom": True, "anchor": [1.0, 2.0]}]
            out = zm.upsert_cleaning_zone({"id": "r1", "name": "New", "polygon": [[0, 0], [2, 0], [2, 2]]})
            self.assertEqual(out["label_xy"], [1.0, 2.0])
            self.assertEqual(out["area_m2"], 9.5)
            self.assertEqual(out["color"], "#ff0000")
            self.assertTrue(out["color_custom"])
            self.assertEqual(zm.data["room_labels"][0]["name"], "New")
            self.assertEqual(zm.data["room_labels"][0]["color"], "#ff0000")

    def test_update_last_known_fuel_updates_raw(self):
        mgr = SimpleNamespace()
        update_last_known_fuel(mgr, {"fuel_valid": True, "fuel_pct": 64.2, "raw_fuel_pct": 70.4})
        self.assertEqual(mgr.last_known_fuel_pct, 64.2)
        self.assertEqual(mgr.last_known_raw_fuel_pct, 70.4)
        mgr2 = SimpleNamespace()
        update_last_known_fuel(mgr2, {"fuel_valid": True, "fuel_pct": 55.0})
        self.assertEqual(mgr2.last_known_raw_fuel_pct, 55.0)

if __name__ == "__main__":
    unittest.main()
