# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Regression tests for Wave AG (v30 adversarial review fixes)."""

import os
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace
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


class TestWaveAgReviewV30(unittest.TestCase):
    def test_firmware_bumper_latch_lds_backoff_and_dock_miss(self):
        self.assertIn("bumper_rear_tight_latched = false;", _read_fw("00_header_and_types.h"))
        self.assertIn("bumper_rear_tight_latched = false;", _read_fw("10_lds_tap_and_transport.h"))
        t20 = _read_fw("20_uart_and_sensors.h")
        self.assertIn("vel_target_v > 0.01f || fabsf(vel_target_w) > 0.05f", t20)
        self.assertIn("lds_age_lim = lds_fresh_window_ms();", t20)
        self.assertIn("if (lds_fresh) bumper_rear_tight_latched = live_rear_tight;", t20)
        self.assertIn("brake_and_retract(uart, stop_dist_mm, stop_dist_mm, (stop_dist_mm > 0) ? 20 : 0);", t20)
        self.assertIn("last_lds_attempt_ms = now_ms;\n      fast_cycles_since_lds = 0;", t20)
        self.assertGreaterEqual(t20.count('emit_frame("#E DOCK_MISS\\x1A");'), 2)
        t35 = _read_fw("35_motion_control.h")
        self.assertIn("if (v_t > stale_cap) v_t = stale_cap;", t35)
        self.assertIn("spd = fminf(spd, 0.05f);", t35)
        t50 = _read_fw("50_scheduler_and_wifi.h")
        self.assertIn("? 1800 : ((motion_profile == PROFILE_CLEAN || contact_zone) ? 1700 : 2000)", t50)

    def test_zone_is_enabled_huge_int_toggle_and_bounds(self):
        import json
        import zones_meta_helpers as zmh
        from zones_manager import ZonesManager
        self.assertTrue(zmh.zone_is_enabled({"enabled": 10 ** 400}))
        self.assertFalse(zmh.zone_is_enabled({"enabled": []}))
        self.assertFalse(zmh.zone_is_enabled({"enabled": {}}))
        self.assertFalse(zmh.zone_is_enabled({"enabled": "0.0"}))
        self.assertFalse(zmh.zone_is_enabled({"enabled": "-0"}))
        self.assertFalse(zmh.zone_is_enabled({"enabled": "nan"}))
        self.assertTrue(zmh.zone_is_enabled({"enabled": "yes"}))
        with self.assertRaises(ValueError):
            zmh.keepout_meta_params({"width": 10, "height": 10, "resolution": 1e308, "origin": [0.0, 0.0]})
        with self.assertRaises(ValueError):
            zmh.keepout_meta_params({"width": 1_000_000, "height": 400, "resolution": 1e-4, "origin": [0.0, 0.0]})
        with tempfile.TemporaryDirectory() as td:
            zp = os.path.join(td, "zones.json")
            with open(zp, "w", encoding="utf-8") as f:
                json.dump({"keepout_zones": [{"id": "k1", "name": "K1", "enabled": "false", "polygon": [[0, 0], [1, 0], [1, 1]]}]}, f)
            zm = ZonesManager(zp)
            toggled = zm.toggle_keepout("k1", None)
            self.assertTrue(toggled["enabled"])

    def test_launch_geom_comments_doc_markers_and_quoted_keys(self):
        import launch_geom as lg
        self.assertEqual(lg._replace_yaml_scalar("laser_min_range: # set by runtime\n", "laser_min_range", "0.15"), "laser_min_range: 0.15 # set by runtime\n")
        self.assertTrue(lg._is_doc_marker_line("---\trest\n"))
        self.assertTrue(lg._is_doc_marker_line("...\trest\n"))
        yaml_q = 'map_server:\n  "a:b": "line1\n  yaml_filename: /fake\n"\n  yaml_filename: "old.yaml"\n'
        self.assertIn('yaml_filename: "new.yaml"', lg._replace_section_yaml_filename(yaml_q, "map_server", "new.yaml"))
        yaml_l = 'map_server:\n  items:\n    - "line1\n  yaml_filename: /fake\n"\n  yaml_filename: "old.yaml"\n'
        self.assertIn('yaml_filename: "new.yaml"', lg._replace_section_yaml_filename(yaml_l, "map_server", "new.yaml"))
        yaml_doc = 'map_server:\n  note: "unclosed\n---\nyaml_filename: "other.yaml"\n'
        self.assertIn('yaml_filename: "other.yaml"', lg._replace_section_yaml_filename(yaml_doc, "map_server", "new.yaml"))

    def test_room_id_sanitize_brush_poly_strict_and_port_fallback(self):
        import room_partition as rp
        from web import brush_guard as bg, mission_helpers_ops as mho
        slug = lambda s, d="room": "".join(ch if ch.isalnum() else "_" for ch in str(s).lower()).strip("_") or d
        self.assertEqual(rp._clean_item_name_id({"id": "Kitchen/Main", "name": "Kitchen"}, "Room", slug)[0], "kitchen_main")
        self.assertEqual(rp._clean_item_name_id({"id": "..", "name": "Den"}, "Room", slug)[0], "den")
        self.assertEqual(rp._clean_item_name_id({"id": "all", "name": "All"}, "Room", slug)[0], "room_all")
        self.assertFalse(bg._zone_matches_pts({"enabled": True, "polygon": [[0, 0], [2, 0], ["bad", 2], [0, 2]]}, [(0.2, 0.2)], 0.08))
        with patch.dict(os.environ, {"NEATO_PORT": "9200"}):
            self.assertEqual(mho._robot_host_port(SimpleNamespace(robot_port=0)), ("", 9200))
            self.assertEqual(mho._robot_host_port(SimpleNamespace(robot_port=False)), ("", 9200))
            self.assertEqual(mho._robot_host_port(SimpleNamespace(robot_port="invalid")), ("", 9200))

    def test_dock_pre_rotate_and_restage_wait_for_fresh_scan(self):
        stubs = {
            "action_msgs": types.ModuleType("action_msgs"),
            "action_msgs.msg": SimpleNamespace(GoalStatus=SimpleNamespace(STATUS_SUCCEEDED=4)),
            "geometry_msgs": types.ModuleType("geometry_msgs"),
            "geometry_msgs.msg": SimpleNamespace(Quaternion=object),
            "rclpy": types.ModuleType("rclpy"),
            "rclpy.action": SimpleNamespace(ActionClient=object),
        }
        p = patch.dict(sys.modules, stubs)
        p.start()
        self.addCleanup(p.stop)
        from driver.dock_controller import DockControllerMixin

        class _Dock(DockControllerMixin):
            def __init__(self, fresh):
                self.last_ranges = [1.0] * 360
                self.lds_min_range_m = 0.14
                self.lds_max_range_m = 5.0
                self.kinematics = {}
                self.move_done_ev = None
                self._last_wait_scan_fresh = fresh
                self.waits = 0
                self.cmds = []
                self.logger = MagicMock()

            def get_logger(self):
                return self.logger

            def _wait_fresh_scan(self, timeout=2.0):
                self.waits += 1
                return self.last_ranges

            def _dock_aborted(self):
                return False

            def _send_wait_dock_step(self, cmd, ev, timeout_s):
                self.cmds.append(cmd)
                return True

        d = _Dock(False)
        self.assertFalse(d._pull_fwd_pre_rotate_ok())
        self.assertEqual(d.waits, 1)
        self.assertEqual(d.cmds, [])
        self.assertFalse(d._pre_restage_pull_fwd())
        self.assertEqual(d.waits, 2)
        self.assertEqual(d.cmds, [])


if __name__ == "__main__":
    unittest.main()
