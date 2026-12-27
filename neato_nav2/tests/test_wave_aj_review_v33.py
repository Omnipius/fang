# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Regression tests for Wave AJ (v33 adversarial review fixes)."""

import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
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


class TestWaveAjFirmwareV33(unittest.TestCase):
    def test_cli_zero_valid_rays_dock_stage2_cliff_aux_and_wrap_safe_ms(self):
        h00 = _read_fw("00_header_and_types.h")
        self.assertIn("inline bool ms_before(uint32_t now_ms, uint32_t deadline_ms)", h00)
        self.assertIn("inline bool ms_reached(uint32_t now_ms, uint32_t deadline_ms)", h00)
        t20 = _read_fw("20_uart_and_sensors.h")
        self.assertIn("int valid_cnt = 0;", t20)
        self.assertIn("if ((lds_rot_rpm >= 0.0f && lds_rot_rpm < 1.0f) || valid_cnt == 0)", t20)
        self.assertNotIn("dock_seat_stage >= 2", t20)
        self.assertGreaterEqual(t20.count("dock_seat_stage == 2"), 3)
        self.assertIn("lds_tap_active = false;\n      last_lds_ms = 0;", t20)
        self.assertIn("clear_aux();\n          disable_clean_motors_queue();", t20)
        self.assertIn("desired_vac_pct = 0;", t20)
        self.assertNotIn("now_ms < rear_clear_until_ms", t20)
        self.assertNotIn("now_ms >= dock_seat_until_ms", t20)
        self.assertNotIn("now_ms < side_graze_until_ms", t20)
        t35 = _read_fw("35_motion_control.h")
        self.assertIn("ms_reached(now_ms, dock_seat_until_ms + 3000)", t35)
        self.assertNotIn("now_ms < side_graze_until_ms", t35)
        t40 = _read_fw("40_tcp_protocol.h")
        self.assertIn('if (starts_with(line, "#SIDE_BRUSH ")) {\n    int pct = atoi(line.c_str() + 12);\n    last_motion_ms = esphome::millis();\n    if (pct <= 0) {\n      clean_motor_rearm_ms = last_motion_ms;', t40)


class TestWaveAjPythonV33(unittest.TestCase):
    def test_motor_cutoff_events_clear_driver_flags(self):
        from driver.frame_events import FrameEventsMixin

        class _Drv(FrameEventsMixin):
            vacuum_on = True
            brush_on = True
            side_brush_on = True
            last_error = ""
            logger = MagicMock()

            def get_logger(self):
                return self.logger

        d = _Drv()
        self.assertTrue(d._handle_motor_cutoff_ev("VAC_STALLED"))
        self.assertFalse(d.vacuum_on)
        self.assertTrue(d._handle_motor_cutoff_ev("BRUSH_STALLED"))
        self.assertFalse(d.brush_on)
        self.assertTrue(d._handle_motor_cutoff_ev("SIDE_BRUSH_STALLED"))
        self.assertFalse(d.side_brush_on)
        d.vacuum_on = d.brush_on = d.side_brush_on = True
        self.assertTrue(d._handle_motor_cutoff_ev("MOTOR_INTERLOCK vac"))
        self.assertFalse(d.vacuum_on)
        self.assertTrue(d._handle_motor_cutoff_ev("MOTOR_INTERLOCK brush"))
        self.assertFalse(d.brush_on)
        self.assertTrue(d._handle_motor_cutoff_ev("MOTOR_INTERLOCK side_brush"))
        self.assertFalse(d.side_brush_on)
        self.assertFalse(d._handle_motor_cutoff_ev("MOTOR_INTERLOCK unknown"))

    def test_launch_yaml_cmp_tagged_seq_flow_quote_rem_and_header_skip(self):
        import launch_geom as lg
        doc_cmp = "global_costmap:\n  note: |\n    obstacle_min_range: 0.5\n    raytrace_max_range: 3.0\n    obstacle_max_range: 2.5\n"
        out_cmp = lg._apply_nav2_overrides(doc_cmp, {"chassis_shape": "d"}, 0.25, 6.0)
        self.assertIn("obstacle_min_range: 0.5", out_cmp)
        self.assertIn("raytrace_max_range: 3.0", out_cmp)
        doc_seq = "other:\n  notes:\n    - |\n      laser_min_range: 9.9\n    - !!str |\n      laser_min_range: 8.8\namcl:\n  laser_min_range: 0.16\n"
        out_seq = lg._replace_yaml_scalar(doc_seq, "laser_min_range", "0.20")
        self.assertIn("laser_min_range: 9.9", out_seq)
        self.assertIn("laser_min_range: 8.8", out_seq)
        self.assertIn("laser_min_range: 0.20", out_seq)
        doc_tag = "map_server:\n  ros__parameters:\n    yaml_filename: !!str |\n      /old/map.yaml\n    use_sim_time: false\n"
        out_tag = lg._replace_section_yaml_filename(doc_tag, "map_server", "/new/map.yaml")
        self.assertNotIn("/old/map.yaml", out_tag)
        self.assertIn('yaml_filename: "/new/map.yaml"', out_tag)
        doc_flow = 'map_server:\n  extra: {\n    yaml_filename: /fake.yaml\n  }\n  yaml_filename: /real.yaml\n'
        out_flow = lg._replace_section_yaml_filename(doc_flow, "map_server", "/new.yaml")
        self.assertIn("yaml_filename: /fake.yaml", out_flow)
        self.assertIn('yaml_filename: "/new.yaml"', out_flow)
        doc_qclose = 'map_server:\n  a: "l1\n  l2", b: "l3\n  yaml_filename: /fake.yaml\n  "\n  yaml_filename: /real.yaml\n'
        out_qc = lg._replace_section_yaml_filename(doc_qclose, "map_server", "/new.yaml")
        self.assertIn("yaml_filename: /fake.yaml", out_qc)
        self.assertIn('yaml_filename: "/new.yaml"', out_qc)
        doc_hdr = 'intro: "l1\nmap_server:\n  yaml_filename: /fake.yaml\n"\nmap_server:\n  yaml_filename: /real.yaml\n'
        out_hdr = lg._replace_section_yaml_filename(doc_hdr, "map_server", "/new.yaml")
        self.assertIn("yaml_filename: /fake.yaml", out_hdr)
        self.assertIn('yaml_filename: "/new.yaml"', out_hdr)
        doc_fc = 'a: ["l1\n  b"]\nuse_sim_time: false\nx: 1\n'
        out_fc = lg._replace_yaml_scalar(doc_fc, "a", '"[]"')
        self.assertEqual(out_fc, 'a: "[]"\nuse_sim_time: false\nx: 1\n')

    def test_room_partition_bounds_reserved_ids_and_floors_mqtt_parity(self):
        import mqtt_discovery as md
        import room_partition as rp
        from web import paths as wp, routes_control_helpers as rch
        import zones_meta_helpers as zmh
        from zones_manager import _slugify
        mf = np.ones((20, 20), dtype=bool)
        meta = {"resolution": 0.05, "origin": [0.0, 0.0, 0.0]}
        self.assertEqual(rp._sample_edge_inside_runs(0.0, 0.0, 1e308, 0.0, mf, meta), [])
        self.assertFalse(np.any(rp._rasterize_divider_mask(mf, [{"id": "d1", "points": [[1e300, 0.0], [0.5, 0.5]]}], meta)))
        for raw, name, exp in (("zone_all", "Kitchen", "kitchen"), ("_all", "Kitchen", "kitchen"), ("ZONE_ALL", "Living", "living")):
            self.assertEqual(rp._clean_item_name_id({"id": raw, "name": name}, "Room", _slugify)[0], exp)
        for s in ("++0x0", "--0x0", "+-0b0", "-+0o0", "++0x0_0"):
            self.assertTrue(zmh.zone_is_enabled({"enabled": s}), f"Expected True for {s!r}")
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "floors.json"), "w", encoding="utf-8") as f:
                json.dump({"active_floor": " upstairs ", "floors": [{"id": " upstairs ", "name": "Up"}, {"id": "main", "name": "Main"}, {"id": "main", "name": "Dup"}]}, f)
            idx = wp.load_floors_index(td)
            self.assertEqual([fl["id"] for fl in idx["floors"]], ["main"])
            self.assertEqual(idx["active_floor"], "main")
        disc = md.build_discovery_map("neato_nav2", "Bot", "1.0", {}, floors=[{"id": "upstairs", "name": "   "}])
        self.assertIn("homeassistant/select/neato_nav2/floor/config", disc)
        self.assertEqual(disc["homeassistant/select/neato_nav2/floor/config"]["options"], ["upstairs"])
        mgr = SimpleNamespace(standby_fuel_live=True, last_known_fuel_pct=85.0, last_known_ext_pwr=1, calibrator=SimpleNamespace(active=True))
        rch.resolve_standby_telemetry(mgr, {"engaged": True, "fuel_valid": False, "ext_pwr": 0})
        self.assertFalse(mgr.standby_fuel_live)
        mission = SimpleNamespace(get_status=lambda: {"state": "idle", "actual_path": []})
        mgr.get_live_state = lambda: {"status": {"engaged": False}, "scan": [], "nav_state": "standby", "keepout_sync": {"ok": True}}
        mgr.stack_mode = "standby"
        mgr.error_state = None
        mgr.last_motion_summary = None
        mgr.last_preview = None
        self.assertTrue(rch.build_state_payload(mgr, mission)["calib_active"])


if __name__ == "__main__":
    unittest.main()
