# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for YAML block scalars and ASCII zone identifiers."""

import json
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FW_DIR = os.path.join(REPO_ROOT, "firmware", "esp32_bridge", "parts")

def _read_fw(name: str) -> str:
    with open(os.path.join(FW_DIR, name), "r", encoding="utf-8") as f:
        return f.read()

class _FakeDockDepsMixin:
    def _install_dock_stubs(self):
        stubs = {
            "action_msgs": types.ModuleType("action_msgs"),
            "action_msgs.msg": types.SimpleNamespace(GoalStatus=types.SimpleNamespace(STATUS_SUCCEEDED=4)),
            "geometry_msgs": types.ModuleType("geometry_msgs"),
            "geometry_msgs.msg": types.SimpleNamespace(Quaternion=object),
            "rclpy": types.ModuleType("rclpy"),
            "rclpy.action": types.SimpleNamespace(ActionClient=object),
        }
        p = patch.dict(sys.modules, stubs)
        p.start()
        self.addCleanup(p.stop)

class TestYamlBlockScalarsAndZoneAscii(unittest.TestCase, _FakeDockDepsMixin):
    def test_launch_geom_comments_colon_keys_block_and_flow(self):
        import launch_geom as lg
        doc_cmt = 'map_server:\n  ros__parameters:\n    # e.g.: "old.yaml\n    yaml_filename: "old.yaml"\n'
        self.assertIn('yaml_filename: "new.yaml"', lg._replace_section_yaml_filename(doc_cmt, "map_server", "new.yaml"))
        doc_colon = 'map_server:\n  foo:bar: "l1\n    yaml_filename: /fake\n"\n    yaml_filename: "old.yaml"\n'
        out_c = lg._replace_section_yaml_filename(doc_colon, "map_server", "new.yaml")
        self.assertIn("yaml_filename: /fake", out_c)
        self.assertIn('yaml_filename: "new.yaml"', out_c)
        doc_qs = 'map_server:\n  "a" : "l1\n    yaml_filename: /fake\n"\n    yaml_filename: "old.yaml"\n'
        out_q = lg._replace_section_yaml_filename(doc_qs, "map_server", "new.yaml")
        self.assertIn("yaml_filename: /fake", out_q)
        self.assertIn('yaml_filename: "new.yaml"', out_q)

    def test_launch_geom_block_scalar_flow_seq_and_scalar_guards(self):
        import launch_geom as lg
        doc_blk = "filter_mask_server:\n  ros__parameters:\n    yaml_filename: >\n      /old/k.yaml\n    use_sim_time: false\n"
        out_b = lg._replace_section_yaml_filename(doc_blk, "filter_mask_server", "/new/k.yaml")
        self.assertNotIn("/old/k.yaml", out_b)
        self.assertIn('yaml_filename: "/new/k.yaml"', out_b)
        self.assertIn("use_sim_time: false", out_b)
        doc_flw = "local_costmap:\n  footprint: [\n    [0.1, 0.1],\n    [-0.1, -0.1]\n  ]\n  x: 1\n"
        out_f = lg._replace_yaml_scalar(doc_flw, "footprint", '"[]"')
        self.assertNotIn("[0.1, 0.1]", out_f)
        self.assertIn("x: 1", out_f)
        doc_ml = 'other:\n  note: "hello\n  laser_min_range: 9.9\n"\nlaser_min_range: 0.16\n'
        out_m = lg._replace_yaml_scalar(doc_ml, "laser_min_range", "0.20")
        self.assertIn("laser_min_range: 9.9", out_m)
        self.assertIn("laser_min_range: 0.20", out_m)
        self.assertEqual(lg._replace_yaml_scalar("laser_min_range:foo\n", "laser_min_range", "0.15"), "laser_min_range:foo\n")
        self.assertEqual(lg._replace_yaml_scalar("laser_min_range: foo\u00a0#bar\n", "laser_min_range", "0.15"), "laser_min_range: 0.15\n")

    def test_zone_enabled_strict_pep515_and_ascii(self):
        import zones_meta_helpers as zmh
        for s in ("0_", "_0", "_", "__", "._", "0.__0", "0._0", "0_.0", "0_e0", "0e_0", "1e_", "0_e0_", "0x0_", "0x_0", "0x0__0"):
            self.assertTrue(zmh.zone_is_enabled({"enabled": s}), f"Expected True for {s!r}")
        for s in ("\u0660", "\uff10", "\x1c0"):
            self.assertTrue(zmh.zone_is_enabled({"enabled": s}), f"Expected True for {s!r}")
        for s in ("0_0", "0x0_0", "0b0_0", "0o0_0", "0.0_0", "0e0_0", "nan", "-inf"):
            self.assertFalse(zmh.zone_is_enabled({"enabled": s}), f"Expected False for {s!r}")

    def test_room_id_slugify_bounds_floors_and_mqtt_name(self):
        import room_partition as rp
        from zones_manager import _slugify
        from web import paths as wp
        import mqtt_discovery as md
        self.assertEqual(_slugify("all", ""), "zone_all")
        for raw, name, exp in (
            ("all", "All", "room_all"),
            ("ALL", "Living Room", "living_room"),
            (" all ", "Kitchen", "kitchen"),
            ("all/", "Bedroom", "bedroom"),
            ("all/", "All", "room_all"),
        ):
            self.assertEqual(rp._clean_item_name_id({"id": raw, "name": name}, "Room", _slugify)[0], exp)
        self.assertFalse(rp._resolution_valid(1e-10))
        self.assertFalse(rp._origin_valid([1e300, 0.0]))
        self.assertIsNone(rp._w2rc(0.0, 0.0, 10, 1e300, 0.0, 1e-5))
        self.assertEqual(md._zone_id_and_name({"id": "rug", "name": "   "}), ("rug", "rug"))
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "floors.json"), "w", encoding="utf-8") as f:
                json.dump({"active_floor": "deleted_floor", "floors": [{"id": "upstairs", "name": "Upstairs"}]}, f)
            self.assertEqual(wp.load_floors_index(td)["active_floor"], "upstairs")

    def test_dock_recovery_abort_side_brush_and_restage_fail(self):
        self._install_dock_stubs()
        from driver.dock_controller import DockControllerMixin

        class _Dock(DockControllerMixin):
            def __init__(self, aborted=False, fresh=True):
                self.last_ranges = [1.0] * 360
                self.lds_min_range_m = 0.14
                self.lds_max_range_m = 5.0
                self.kinematics = {}
                self.move_done_ev = None
                self.aborted = aborted
                self._last_wait_scan_fresh = fresh
                self.ext_pwr = 0
                self.vext_v = 0.0
                self.side_brush_on = True
                self.last_error = ""
                self.cmds = []
                self.logger = MagicMock()

            def get_logger(self):
                return self.logger

            def _send_line(self, cmd):
                self.cmds.append(cmd)
                return True

            def _wait_fresh_scan(self, timeout=3.5):
                return self.last_ranges

            def _dock_aborted(self):
                return self.aborted

            def _ensure_in_staging(self, pre_stop_seq=None):
                return None

            def _maybe_restage_after_drift(self, pre_stop_seq=None):
                return False

            def _lidar_dock_servo(self):
                raise AssertionError("Should not run blind dock servo after failed restage")

        d_abort = _Dock(aborted=True, fresh=True)
        self.assertEqual(d_abort._fresh_pull_mm(240), 0)
        d_seq = _Dock(aborted=False, fresh=True)
        ok, msg = d_seq._run_dock_sequence()
        self.assertFalse(ok)
        self.assertIn("#SIDE_BRUSH 0", d_seq.cmds)
        self.assertFalse(d_seq.side_brush_on)
        self.assertIn("re-staging failed", msg)

if __name__ == "__main__":
    unittest.main()
