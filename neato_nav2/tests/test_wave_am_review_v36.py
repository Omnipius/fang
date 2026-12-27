# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Regression tests for Wave AM (v36 adversarial review fixes)."""

import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock

import numpy as np

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FW_DIR = os.path.join(REPO_ROOT, "config", "comp", "nav2_bridge")


def _read_fw(name: str) -> str:
    with open(os.path.join(FW_DIR, name), "r", encoding="utf-8") as f:
        return f.read()


class TestWaveAmFirmwareV36(unittest.TestCase):
    def test_v1_v2_v3_v4_v5_v9_firmware_guards(self):
        h00 = _read_fw("00_header_and_types.h")
        self.assertIn("inline bool side_brush_host_disabled = false;", h00)
        t10 = _read_fw("10_lds_tap_and_transport.h")
        self.assertIn("side_brush_host_disabled = false;", t10)
        self.assertIn("(int32_t)(now_ms - prev_odom_ms) > 0", t10)
        t20 = _read_fw("20_uart_and_sensors.h")
        self.assertIn("if (!side_brush_host_disabled) cap_side_brush = true;", t20)
        self.assertIn("if (side_brush_ma > 0 && !side_brush_host_disabled) cap_side_brush = true;", t20)
        self.assertNotIn("write_wheel_stop(uart);", t20.split("wheel_drop_ctx_fwd")[1].split("emit_frame")[0])
        self.assertIn("(rear_clear_until_ms != 0 && ms_before(now_ms, rear_clear_until_ms))", t20)
        self.assertIn("(int32_t)(now_ms - accel_prev_ms) > 0", t20)
        t35 = _read_fw("35_motion_control.h")
        self.assertIn("(int32_t)(now_ms - last_ctrl_ms) > 0", t35)
        t40 = _read_fw("40_tcp_protocol.h")
        self.assertIn("side_brush_host_disabled = !sb_en;", t40)
        self.assertGreaterEqual(t40.count("rear_clear_until_ms = 0;"), 7)
        t50 = _read_fw("50_scheduler_and_wifi.h")
        self.assertIn("bool ma_overcurrent = side_brush_ma_seen && side_brush_ma >= SIDE_BRUSH_STALL_MA;", t50)
        self.assertIn("(rear_clear_until_ms != 0 && ms_before(now_ms, rear_clear_until_ms))", t50)


class TestWaveAmYamlV36(unittest.TestCase):
    def test_h1_h2_h4_h7_launch_yaml_flow_comments_props_and_pred(self):
        import launch_yaml_edit as lye

        c_src = "map_server:\n  ros__parameters:\n    use_sim_time: false # {yaml_filename: /tmp/fake.yaml}\n    yaml_filename: /old/map.yaml\n"
        c_out = lye._replace_section_yaml_filename(c_src, "map_server", "/new/map.yaml")
        self.assertIn("# {yaml_filename: /tmp/fake.yaml}", c_out)
        self.assertIn('yaml_filename: "/new/map.yaml"', c_out)

        q_src = 'map_server:\n  ros__parameters: { note: "{yaml_filename: fake}", yaml_filename: !str "/tmp/a,b/map.yaml" }\n'
        q_out = lye._replace_section_yaml_filename(q_src, "map_server", "/new/map.yaml")
        self.assertIn('note: "{yaml_filename: fake}"', q_out)
        self.assertIn('yaml_filename: "/new/map.yaml"', q_out)
        self.assertNotIn("b/map.yaml", q_out)

        ml_flow = 'map_server:\n  ros__parameters: { yaml_filename: "line1\n    line2", use_sim_time: false }\n'
        ml_out = lye._replace_section_yaml_filename(ml_flow, "map_server", "/new/map.yaml")
        self.assertNotIn("line2", ml_out)
        self.assertIn('yaml_filename: "/new/map.yaml"', ml_out)

        inl_sec = 'map_server: { ros__parameters: { yaml_filename: "/old.yaml" } }\n'
        self.assertIn('yaml_filename: "/new.yaml"', lye._replace_section_yaml_filename(inl_sec, "map_server", "/new.yaml"))

        mb_flow = 'map_server:\n  ros__parameters: {\n    yaml_filename: "/old.yaml",\n    use_sim_time: false\n  }\n'
        self.assertIn('yaml_filename: "/new.yaml"', lye._replace_section_yaml_filename(mb_flow, "map_server", "/new.yaml"))

        nl_cmt = "map_server:\n  yaml_filename: # overridden\n    /old.yaml\n"
        self.assertIn('yaml_filename: "/new.yaml" # overridden', lye._replace_section_yaml_filename(nl_cmt, "map_server", "/new.yaml"))

        pred_nl = "local_costmap:\n  raytrace_max_range: # override\n    3.0\n"
        self.assertIn("raytrace_max_range: 4.50 # override", lye._replace_yaml_scalar(pred_nl, "raytrace_max_range", "4.50", pred=lambda v: v < 20.0))

    def test_h5_map_yaml_node_props_before_quotes(self):
        import map_yaml_helpers as myh
        import map_yaml_scalars as mys

        self.assertEqual(myh._strip_yaml_comment('!str "my # map.pgm"'), '!str "my # map.pgm"')
        self.assertEqual(myh._strip_yaml_comment('&a "my # map.pgm"'), '&a "my # map.pgm"')
        self.assertEqual(
            mys._line_opens_quote('note: !str "line1 # c', "", myh._split_yaml_kv, myh._find_quoted_end),
            '"',
        )


class TestWaveAmPlannerAndPortabilityV36(unittest.TestCase):
    def test_v6_v7_v8_pocket_cache_and_coarse_targets(self):
        import planner.cell_order_helpers as coh
        import planner.grid_routing as gr

        self.assertIsNone(gr._try_coarse_dist(np.ones((20, 20), dtype=bool), (2, 2), None, None, 0.02))
        nav = np.ones((10, 10), dtype=bool)
        nav[0, 0] = False
        dmaps = {}
        calls = []

        def fake_dmap(mask, src, bound_box=None, targets=None, res=0.05):
            calls.append((src, bound_box, targets))
            return np.full(mask.shape, 3.0)

        def fake_sub(mask, src, roi, tgts, res=0.05):
            return fake_dmap(mask, src, roi, tgts, res), roi is None

        all_t = {(2, 2), (8, 8)}
        d_ab = coh.pocket_dmap_dist(dmaps, nav, (0, 0), (5, 5), None, 0.05, lambda *_: False, fake_sub, fake_dmap, lambda dm, h, w, p, c: float(dm[int(p[0]), int(p[1])]), all_targets=all_t)
        self.assertEqual(d_ab, 3.0)
        dmaps[(5, 5)] = (np.full((10, 10), np.inf), True)
        # Reversed entry must NOT be reused when ka=(0,0) is outside nav
        d_rev = coh.pocket_dmap_dist(dmaps, nav, (0, 0), (5, 5), None, 0.05, lambda *_: False, fake_sub, fake_dmap, lambda dm, h, w, p, c: float(dm[int(p[0]), int(p[1])]), all_targets=all_t)
        self.assertEqual(d_rev, 3.0)
        self.assertTrue(all(t == all_t for _, _, t in calls))

    def test_h6_h8_h9_h10_and_nav_busy_guard(self):
        import room_partition as rp
        from web import routes_control as rc
        import web_status as ws
        from zones_manager import ZonesManager

        floors = [{"id": "main_floor", "name": "Downstairs"}, {"id": "level_1", "name": "Main Floor"}]
        self.assertEqual(ws._match_floor_choice(floors, "Main Floor"), "level_1")
        self.assertEqual(ws._match_floor_choice(floors, "main_floor"), "main_floor")

        hits = [(0, {"name": "Room 2", "color": "#a855f7"}), (1, {"name": "Room 1", "color": "#ff00aa", "color_custom": True})]
        self.assertEqual(rp._pick_preferred_label_hit(hits)[0], 1)

        with tempfile.TemporaryDirectory() as td:
            zm = ZonesManager(os.path.join(td, "zones.json"))
            with self.assertRaises(ValueError):
                zm.upsert_cleaning_zone({"name": "Bad", "color": "not-a-color", "polygon": [[0, 0], [1, 0], [1, 1]]})
            ok = zm.upsert_cleaning_zone({"name": "Good", "color": "#AABBCC", "polygon": [[0, 0], [1, 0], [1, 1]]})
            self.assertEqual(ok["color"], "#aabbcc")

        self.assertIsNotNone(rc.nav_busy_msg({"mgr": MagicMock(stack_mode="mapping"), "calibrator": None, "mission": None}))
        self.assertIsNotNone(rc.nav_busy_msg({"mgr": MagicMock(stack_mode="nav"), "calibrator": MagicMock(active=True), "mission": None}))
        self.assertIsNone(rc.nav_busy_msg({"mgr": MagicMock(stack_mode="nav"), "calibrator": MagicMock(active=False), "mission": None}))


if __name__ == "__main__":
    unittest.main()
