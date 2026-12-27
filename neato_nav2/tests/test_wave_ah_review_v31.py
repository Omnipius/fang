# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Regression tests for Wave AH (v31 adversarial review fixes)."""

import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FW_DIR = os.path.join(REPO_ROOT, "config", "comp", "nav2_bridge")


def _read_fw(name: str) -> str:
    with open(os.path.join(FW_DIR, name), "r", encoding="utf-8") as f:
        return f.read()


class TestWaveAhReviewV31(unittest.TestCase):
    def test_firmware_dock_back_stall_tap_guard_and_fresh_window(self):
        h00 = _read_fw("00_header_and_types.h")
        self.assertIn("LDS_CLI_FRESH_MS = 3000;", h00)
        self.assertIn("lds_fresh_window_ms()", h00)
        t20 = _read_fw("20_uart_and_sensors.h")
        self.assertIn("if (lds_tap_active && (now_ms - lds_tap_last_good_scan_ms < 1500))", t20)
        self.assertGreaterEqual(t20.count("ctrl_mode == MODE_DOCK_BACK"), 3)
        self.assertGreaterEqual(t20.count("bool dock_seated = (ctrl_mode == MODE_DOCK_BACK)"), 2)
        self.assertIn("if (lds_fresh) bumper_rear_tight_latched = live_rear_tight;", t20)
        t35 = _read_fw("35_motion_control.h")
        self.assertNotIn("(lds_tap_active ? 1200u : 2500u)", t35)
        self.assertIn("stale_cap = (lds_front_m < (turret_to_front_m() + 0.235f)) ? 0.06f : 0.08f;", t35)
        t50 = _read_fw("50_scheduler_and_wifi.h")
        self.assertIn("lds_front_m < (t_front + 0.235f) && v_cmd <= 0.02f", t50)

    def test_launch_geom_ws_hash_and_complex_quoted_keys(self):
        import launch_geom as lg
        self.assertEqual(lg._replace_yaml_scalar("laser_min_range: foo#bar # real comment\n", "laser_min_range", "0.15"), "laser_min_range: 0.15 # real comment\n")
        self.assertEqual(lg._replace_yaml_scalar("laser_min_range: foo#bar\t# real\n", "laser_min_range", "0.15"), "laser_min_range: 0.15\t# real\n")
        for doc in (
            'map_server:\n  "a:b\\"c": "line1\n  yaml_filename: /fake\n"\n  yaml_filename: "old.yaml"\n',
            "map_server:\n  'a:b''c': \"line1\n  yaml_filename: /fake\n\"\n  yaml_filename: \"old.yaml\"\n",
            'map_server:\n  my note: "line1\n  yaml_filename: /fake\n"\n  yaml_filename: "old.yaml"\n',
            'map_server:\n  items:\n    - note: "line1\n  yaml_filename: /fake\n"\n  yaml_filename: "old.yaml"\n',
            'map_server:\n  items:\n    - - "line1\n  yaml_filename: /fake\n"\n  yaml_filename: "old.yaml"\n',
        ):
            out = lg._replace_section_yaml_filename(doc, "map_server", "new.yaml")
            self.assertIn("yaml_filename: /fake", out)
            self.assertIn('yaml_filename: "new.yaml"', out)

    def test_room_id_newline_and_punct(self):
        import room_partition as rp
        self.assertFalse(rp._valid_legacy_room_id("room1\n"))
        slug = lambda s, d="room": "".join(ch if ch.isalnum() else "_" for ch in str(s).lower()).strip("_") or d
        self.assertEqual(rp._clean_item_name_id({"id": "///", "name": "Kitchen"}, "Room", slug)[0], "kitchen")
        self.assertEqual(rp._clean_item_name_id({"id": "all", "name": "All"}, "Room", slug)[0], "room_all")

    def test_radix_and_special_enabled_strings(self):
        import zones_meta_helpers as zmh
        for fval in ("0x0", "0b0", "0o0", "-0x0", "0x0_0", "nan", "NaN", "-inf", "Infinity", "0_0"):
            self.assertFalse(zmh.zone_is_enabled({"enabled": fval}), f"Expected False for {fval!r}")
        for tval in ("0x1", "0b1", "0o7", "0xnothex", "yes"):
            self.assertTrue(zmh.zone_is_enabled({"enabled": tval}), f"Expected True for {tval!r}")

    def test_dock_restage_skips_goal_when_pre_pull_fails(self):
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
            amcl_pose = [0.0, 0.0, 0.0]
            dock_staging_x = 1.0
            dock_staging_y = 0.0
            dock_staging_yaw = 0.0
            last_ranges = [1.0] * 360
            _last_wait_scan_fresh = False
            logger = MagicMock()
            goal_called = False

            def get_logger(self):
                return self.logger

            def _stationary_pose_fix(self, *a, **kw):
                return None

            def _wait_fresh_scan(self, timeout=3.5):
                return self.last_ranges

            def _dock_aborted(self):
                return False

            def execute_path_goal(self, *a, **kw):
                self.goal_called = True
                return 4

        d = _Dock()
        with patch("driver.dock_controller.in_staging_pose_err", return_value=True):
            ok = d._maybe_restage_after_drift()
        self.assertFalse(ok)
        self.assertFalse(d.goal_called)


if __name__ == "__main__":
    unittest.main()
