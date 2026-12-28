# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Regression tests for Wave AK (v34 adversarial review fixes)."""

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FW_DIR = os.path.join(REPO_ROOT, "config", "comp", "nav2_bridge")


def _read_fw(name: str) -> str:
    with open(os.path.join(FW_DIR, name), "r", encoding="utf-8") as f:
        return f.read()


class TestWaveAkFirmwareV34(unittest.TestCase):
    def test_cliff_rear_check_motors_off_wheel_drop_side_brush_and_ms_before(self):
        h00 = _read_fw("00_header_and_types.h")
        self.assertIn("SIDE_BRUSH_STALL_MA = 250;", h00)
        t20 = _read_fw("20_uart_and_sensors.h")
        self.assertIn("inline bool handle_cliff_sensor(", t20)
        self.assertIn("lds_fresh && lds_rear_m >= (turret_to_rear_m() + 0.10f)", t20)
        self.assertIn("disable_clean_motors_queue();", t20)
        self.assertIn("inline void maybe_stop_clean_motors_on_pwr()", t20)
        self.assertIn("if (single_drop && wheel_drop_ctx_backing && !dock_seated_drop)", t20)
        self.assertIn("if (side_brush_rpm > 0) {\n          side_brush_rpm_seen = true;", t20)
        self.assertIn("if (ms_before(lfront_onset_ms, rfront_onset_ms))", t20)
        self.assertIn('payload.find("DropSensorLeft")', t20)
        self.assertIn('payload.find("WallSensor")', t20)
        t50 = _read_fw("50_scheduler_and_wifi.h")
        self.assertIn("side_brush_ma >= SIDE_BRUSH_STALL_MA", t50)


class TestWaveAkPythonV34(unittest.TestCase):
    def test_driver_dock_wheel_drop_cliff_ahead_and_brush_guard(self):
        from driver.frame_events import FrameEventsMixin
        from web.brush_guard import BrushGuard

        class _Drv(FrameEventsMixin):
            vacuum_on = True
            brush_on = True
            side_brush_on = True
            wheel_drops = False
            dock_result = ""
            last_error = ""
            amcl_pose = (0.0, 0.0, 0.0)
            kinematics = {"d_front_x": 0.30, "chassis_shape": "d_shape"}
            dock_ev = MagicMock()
            goal_cancel_ev = MagicMock()
            logger = MagicMock()

            def get_logger(self):
                return self.logger

            def _notify_motion(self):
                return None

            def _get_map_pose(self):
                return (0.0, 0.0, 0.0)

            def _append_hazard_locked(self, pts):
                self.seen_pts = pts

            def _call_if_present(self, *a, **kw):
                return None

        d = _Drv()
        d._on_dock_ev("DOCKED")
        self.assertFalse(d.vacuum_on or d.brush_on or d.side_brush_on)
        d.vacuum_on = d.brush_on = d.side_brush_on = True
        d._on_wheel_drop_ev()
        self.assertFalse(d.vacuum_on or d.brush_on or d.side_brush_on)
        with patch("driver.bumper_context.terrain_hazard_points", return_value=[(0.325, 0.0)]) as thp:
            d._stamp_cliff_hazard("CLIFF L 100")
            self.assertAlmostEqual(thp.call_args.kwargs["ahead_m"], 0.325, places=3)
        self.assertFalse(BrushGuard._motors_both_off(False, 0, 0))
        self.assertTrue(BrushGuard._rpm_indicates_stall({"brush_rpm": 0, "vac_rpm": 0}, False, 200)[0])

    def test_launch_yaml_flow_quote_prop_next_line_seq_indent_plain_and_cmp(self):
        import launch_geom as lg
        import launch_yaml_edit as lye
        self.assertEqual(lye._replace_yaml_scalar('a: ["l1\n  b"]\nuse_sim_time: false\nx: 1\n', "a", '"[]"'), 'a: "[]"\nuse_sim_time: false\nx: 1\n')
        self.assertEqual(lye._replace_yaml_scalar("footprint: &fp [\n  [0.1, 0.1],\n  [-0.1, -0.1]\n]\nx: 1\n", "footprint", '"[]"'), 'footprint: "[]"\nx: 1\n')
        self.assertEqual(lye._replace_section_yaml_filename('map_server:\n  yaml_filename: !!str "old\n    path.yaml"\n  use_sim_time: false\n', "map_server", "/new.yaml"), 'map_server:\n  yaml_filename: "/new.yaml"\n  use_sim_time: false\n')
        out_nl = lye._replace_section_yaml_filename("map_server:\n  ros__parameters:\n    yaml_filename:\n      /old/map.yaml\n    use_sim_time: false\n", "map_server", "/new/map.yaml")
        self.assertNotIn("/old/map.yaml", out_nl)
        self.assertIn('yaml_filename: "/new/map.yaml"', out_nl)
        out_sq = lye._replace_section_yaml_filename("map_server:\n  items:\n    - name: |\n        hello\n      yaml_filename: /real.yaml\n", "map_server", "/new.yaml")
        self.assertIn('yaml_filename: "/new.yaml"', out_sq)
        out_pl = lye._replace_section_yaml_filename("intro: the '90s were great\nmap_server:\n  yaml_filename: /real.yaml\n", "map_server", "/new.yaml")
        self.assertIn('yaml_filename: "/new.yaml"', out_pl)
        out_br = lye._replace_section_yaml_filename("intro: see [note\nmap_server:\n  yaml_filename: /real.yaml\n", "map_server", "/new.yaml")
        self.assertIn('yaml_filename: "/new.yaml"', out_br)
        self.assertIn('obstacle_min_range: 0.25', lg._replace_yaml_scalar_gt('obstacle_min_range: "0.05"\n', "obstacle_min_range", "0.25", 0.0))
        self.assertIn("obstacle_min_range: 0.25", lg._replace_yaml_scalar_gt("obstacle_min_range: !!float 0.5\n", "obstacle_min_range", "0.25", 0.0))

    def test_floor_slug_collision_w2rc_corner_mqtt_label_and_switch_dedup(self):
        import mqtt_discovery as md
        import room_partition as rp
        from web import paths as wp, routes_control as rc
        import web_status as ws
        self.assertEqual(rp._w2rc(-0.05, 1.0, 20, 0.0, 0.0, 0.05), (-1, -1))
        self.assertIsNone(rp._w2rc(1e300, 0.0, 20, 0.0, 0.0, 1e-5))
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "floors.json"), "w", encoding="utf-8") as f:
                json.dump({"active_floor": "main_floor", "floors": [{"id": "main_floor", "name": "Main"}, {"id": "!!!", "name": "Bad"}, {"id": "upstairs", "name": "Up"}, {"id": "UPSTAIRS", "name": "Dup"}]}, f)
            idx = wp.load_floors_index(td)
            self.assertEqual([fl["id"] for fl in idx["floors"]], ["main_floor", "upstairs"])
            with self.assertRaises(RuntimeError):
                wp.create_floor("Other", floor_id="UPSTAIRS", data_dir=td)
        floors = [{"id": "upstairs", "name": "   "}, {"id": "basement", "name": " Basement "}]
        self.assertEqual(rc._lookup_floor_name(floors, "upstairs"), "upstairs")
        self.assertEqual(rc._lookup_floor_name(floors, "basement"), "Basement")
        self.assertEqual(ws._match_floor_choice(floors, "Basement"), "basement")
        disc = md.build_discovery_map("neato_nav2", "Bot", "1.0", {"keepout_zones": [{"id": "ko1", "name": "A"}, {"id": "ko1", "name": "B"}]})
        ko_keys = [k for k in disc if "/switch/neato_nav2/keepout_" in k]
        self.assertEqual(ko_keys, ["homeassistant/switch/neato_nav2/keepout_ko1/config"])


if __name__ == "__main__":
    unittest.main()
