# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Wave AN (v37) adversarial review regression tests."""

import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
APP_DIR = REPO / "neato_nav2" / "app"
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


class TestWaveAnFirmware(unittest.TestCase):
    def test_v1_v2_v3_v4_v5_firmware_guards(self):
        t10 = (REPO / "config" / "comp" / "nav2_bridge" / "10_lds_tap_and_transport.h").read_text(encoding="utf-8")
        t20 = (REPO / "config" / "comp" / "nav2_bridge" / "20_uart_and_sensors.h").read_text(encoding="utf-8")
        t40 = (REPO / "config" / "comp" / "nav2_bridge" / "40_tcp_protocol.h").read_text(encoding="utf-8")
        t50 = (REPO / "config" / "comp" / "nav2_bridge" / "50_scheduler_and_wifi.h").read_text(encoding="utf-8")
        self.assertIn("inline void clear_aux_wheel_cmds()", t10)
        self.assertIn("LWheelDist", t10)
        self.assertEqual(t10.count("rear_clear_until_ms = 0;"), 3)
        self.assertIn("side_brush_host_disabled = false;", t50)
        self.assertIn("drop_clear_is_fwd || (bmask & 48) != 0", t20)
        self.assertIn("SetMotor SideBrushDisable", t40)
        self.assertGreaterEqual(t40.count("clear_aux_wheel_cmds();"), 9)


class TestWaveAnPlanner(unittest.TestCase):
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

    def test_v6_room_dmap_cache_respects_res_and_complete(self):
        nav = np.ones((10, 10), dtype=bool)
        dm = np.zeros((10, 10), dtype=np.float64)
        with coh.room_dmap_cache():
            coh.store_room_sub_dmap(nav, (1, 1), (0, 9, 0, 9), dm, res=0.02, is_complete=False, used_full=True)
            self.assertIsNone(coh.room_cached_sub_dmap(nav, (1, 1), (0, 9, 0, 9), None, res=0.02))
            self.assertIsNone(coh.room_cached_sub_dmap(nav, (1, 1), (0, 9, 0, 9), {(5, 5)}, res=0.05))
            self.assertIs(coh.room_cached_sub_dmap(nav, (1, 1), (0, 9, 0, 9), {(5, 5)}, res=0.02), dm)

    def test_v7_pocket_dmap_upgrade_uses_all_targets_and_marks_full(self):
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

    def test_v8_bbox_slice_oob_clamped(self):
        r0, r1, c0, c1 = _bbox_slice([(100.0, 100.0)], (10, 10), 2.0)
        self.assertEqual((r0, r1, c0, c1), (10, 10, 10, 10))
        mask = np.zeros((10, 10), dtype=bool)
        self.assertIsNone(_stamp_pocket_gain((100.0, 100.0), (102.0, 102.0), mask, mask.copy(), 1, 1.0))
        kept = []
        _maybe_keep_probe(kept, mask.copy(), ((100.0, 100.0), (102.0, 102.0)), mask, mask, 1.0, 0.05)
        self.assertEqual(kept, [])


class TestWaveAnYamlAndPortability(unittest.TestCase):
    def test_h1_flow_val_end_comment_and_nested(self):
        src = "map_server:\n  ros__parameters: { yaml_filename: old.yaml # keep comment\n  }\n"
        out = _replace_section_yaml_filename(src, "map_server", "/new/map.yaml")
        self.assertIn('yaml_filename: "/new/map.yaml" # keep comment', out)

    def test_h2_flow_span_ignores_list_and_nested_map(self):
        self.assertIsNone(find_flow_yaml_fn_span("other: [yaml_filename: bad]"))
        self.assertIsNone(find_flow_yaml_fn_span("outer: { inner: { yaml_filename: bad } }", target_depth=1))
        span = find_flow_yaml_fn_span("}, yaml_filename: good.yaml", start_depth=2, target_depth=1)
        self.assertIsNotNone(span)

    def test_h2_h3_anchored_params_flow_and_nested_close(self):
        src = "map_server:\n  ros__parameters: &p { nested: { a: 1 }, yaml_filename: old.yaml }\n"
        out = _replace_section_yaml_filename(src, "map_server", "/new/map.yaml")
        self.assertIn('yaml_filename: "/new/map.yaml"', out)
        self.assertIn("nested: { a: 1 }", out)

    def test_h2_header_line_nested_flow_section(self):
        src = "map_server: {\n  ros__parameters: { yaml_filename: old.yaml }\n}\n"
        out = _replace_section_yaml_filename(src, "map_server", "/new/map.yaml")
        self.assertIn('yaml_filename: "/new/map.yaml"', out)

    def test_h4_effective_cmp_head_strips_tag(self):
        lines = ["cost: !!float\n", "  0.22\n"]
        self.assertEqual(_effective_cmp_head("!!float", lines, 0).strip(), "0.22")

    def test_h8_next_line_scalar_preserves_comments(self):
        lines = ["k:\n", "  # keep me\n", "  # and me\n"]
        self.assertFalse(_replace_next_line_scalar(lines, 0, "k: new", "", "\n"))
        out = _replace_yaml_scalar("k:\n  # keep me\n", "k", "new")
        self.assertIn("# keep me", out)

    def test_h5_map_yaml_strips_props(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "map.yaml"
            p.write_text('image: &img "a # b.pgm"\nresolution: !!float "0.025"\norigin: &orig [-1.0, -2.0, 0.0]\n', encoding="utf-8")
            meta = parse_map_yaml(str(p))
        self.assertEqual(meta["image"], "a # b.pgm")
        self.assertAlmostEqual(meta["resolution"], 0.025)
        self.assertEqual(meta["origin"], [-1.0, -2.0, 0.0])

    def test_h7_nav_busy_msg_checks_auto_cal_and_docking(self):
        mgr = SimpleNamespace(stack_mode="nav", calib_active=False, docking_active=True, is_running=lambda: False)
        self.assertIn("docking", nav_busy_msg({"mgr": mgr}))
        mgr2 = SimpleNamespace(stack_mode="nav", calib_active=True, docking_active=False, is_running=lambda: False)
        self.assertIn("calibration", nav_busy_msg({"mgr": mgr2}))
        mgr3 = SimpleNamespace(stack_mode="nav", calib_active=False, docking_active=False, is_running=lambda: True, get_live_state=lambda: {"status": {"busy": "auto_cal"}})
        self.assertIn("calibration", nav_busy_msg({"mgr": mgr3}))

    def test_h9_upsert_cleaning_zone_preserves_meta_and_syncs_label(self):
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

    def test_u6_update_last_known_fuel_updates_raw(self):
        mgr = SimpleNamespace()
        update_last_known_fuel(mgr, {"fuel_valid": True, "fuel_pct": 64.2, "raw_fuel_pct": 70.4})
        self.assertEqual(mgr.last_known_fuel_pct, 64.2)
        self.assertEqual(mgr.last_known_raw_fuel_pct, 70.4)
        mgr2 = SimpleNamespace()
        update_last_known_fuel(mgr2, {"fuel_valid": True, "fuel_pct": 55.0})
        self.assertEqual(mgr2.last_known_raw_fuel_pct, 55.0)


if __name__ == "__main__":
    unittest.main()
