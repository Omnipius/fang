# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Regression tests for Wave AF (v29 adversarial review fixes)."""

import os
import sys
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


class TestWaveAfReviewV29(unittest.TestCase):
    def test_firmware_last_lds_attempt_separation_and_safety(self):
        self.assertIn("last_lds_attempt_ms = 0;", _read_fw("00_header_and_types.h"))
        self.assertIn("last_lds_attempt_ms = 0;", _read_fw("10_lds_tap_and_transport.h"))
        t20 = _read_fw("20_uart_and_sensors.h")
        self.assertIn("const float x_lo = -(turret_to_rear_m() + 0.09f);", t20)
        self.assertIn("const float x_hi = turret_to_front_m() + 0.08f;", t20)
        self.assertIn("lds_edge_fit_ry_front_proj = (ry_zero + slope * turret_to_front_m()) * cos_fit;", t20)
        self.assertGreaterEqual(t20.count("ctrl_mode == MODE_VEL"), 2)
        self.assertGreaterEqual(t20.count("brake_and_retract(uart, stop_dist_mm, stop_dist_mm,"), 2)
        t50 = _read_fw("50_scheduler_and_wifi.h")
        self.assertIn("if (wait_state == WAIT_LDS) {\n        last_lds_attempt_ms = now_ms;", t50)
        self.assertNotIn("if (wait_state == WAIT_LDS) {\n        last_lds_ms = now_ms;", t50)
        self.assertIn("last_lds_attempt_ms == 0 && fast_cycles_since_lds >= 1", t50)

    def test_keepout_overflow_bounds_and_shared_zone_enabled(self):
        import zones_meta_helpers as zmh
        from zones_manager import ZonesManager
        from web import brush_guard as bg, nav2_manager_helpers as nmh
        self.assertEqual(ZonesManager._keepout_px_pts([[1e308, 0.0], [1e308, 1.0], [1e308 - 1.0, 1.0]], 20, 0.05, -1e308, 0.0), [])
        self.assertEqual(ZonesManager._keepout_px_pts([[1.0, 0.0], [2.0, 0.0], [2.0, 1.0]], 20, 1e-309, 0.0, 0.0), [])
        self.assertIsNone(ZonesManager._keepout_px_pt([1e25, 0.0], 20, 0.05, 0.0, 0.0))
        with self.assertRaises(ValueError):
            zmh.keepout_meta_params({"width": 20, "height": 20, "resolution": 1e-6, "origin": [0.0, 0.0]})
        with self.assertRaises(ValueError):
            zmh.keepout_meta_params({"width": 1_000_000, "height": 1_000_000, "resolution": 0.05, "origin": [0.0, 0.0]})
        self.assertFalse(zmh.zone_is_enabled({"enabled": "false"}))
        self.assertFalse(zmh.zone_is_enabled({"enabled": 0}))
        self.assertFalse(zmh.zone_is_enabled({"enabled": None}))
        self.assertTrue(zmh.zone_is_enabled({}))
        self.assertEqual(nmh.count_enabled_keepouts(SimpleNamespace(get_all=lambda: {"keepout_zones": [{"enabled": "false"}, {"enabled": 0}, {"enabled": True}]})), 1)
        self.assertFalse(bg._zone_matches_pts({"enabled": True, "polygon": [["bad", 0], [1, 0], [1, 1]]}, [(0.2, 0.2)], 0.08))
        self.assertFalse(bg._zone_matches_pts({"enabled": 0, "polygon": [[0, 0], [1, 0], [1, 1]]}, [(0.2, 0.2)], 0.08))

    def test_room_partition_unhashable_id_and_whitespace_name(self):
        import room_partition as rp
        from web.mission_runner import CleanMissionRunner
        lbl = rp._make_legacy_label(
            {"name": 123, "polygon": [[0, 0], [1, 0], [1, 1]]}, 0,
            np.array([0]), np.array([0]), np.ones((2, 2), dtype=bool),
            {"resolution": 0.05, "origin": [0.0, 0.0]}, lambda s, d="r": s.lower(),
        )
        self.assertEqual((lbl["id"], lbl["name"]), ("123", "123"))
        rid, rname, _c, _cust = rp._assign_room_identity(
            {"mask": np.ones((2, 2), dtype=bool)}, 0,
            [{"id": ["bad"], "name": "   ", "anchor": [0.0, 0.0]}],
            set(), set(), set(), False, {"resolution": 0.05, "origin": [0.0, 0.0]},
            lambda s, d="r": s.lower().replace(" ", "_"), lambda s, u: s,
        )
        self.assertEqual((rid, rname), ("room_1", "Room 1"))
        mr = CleanMissionRunner.__new__(CleanMissionRunner)
        mr.mgr = SimpleNamespace(zones_mgr=SimpleNamespace(get_all=lambda: {"cleaning_zones": [{"id": ["bad"]}, {"id": "r1"}]}))
        _all_z, sel = mr._select_zones(["r1"])
        self.assertEqual([z["id"] for z in sel], ["r1"])

    def test_port_empty_attr_launch_geom_and_mqtt_order(self):
        import launch_geom as lg
        import mqtt_discovery as md
        from web import mission_helpers_ops as mho
        with patch.dict(os.environ, {"NEATO_PORT": "9200"}):
            self.assertEqual(mho._robot_host_port(SimpleNamespace(robot_port="   ")), ("", 9200))
        self.assertFalse(lg._is_doc_marker_line("    ---\n"))
        self.assertTrue(lg._is_doc_marker_line("---\n"))
        yaml_txt = 'map_server:\n  note: "line1\ncol0_cont"\n  yaml_filename: "old.yaml"\nother:\n  x: 1\n'
        updated = lg._replace_section_yaml_filename(yaml_txt, "map_server", "new.yaml")
        self.assertIn('yaml_filename: "new.yaml"', updated)
        out_c = lg._replace_yaml_scalar("k: 1.0  # keep me\n", "k", "2.0")
        self.assertEqual(out_c, "k: 2.0  # keep me\n")
        out_ml = lg._replace_yaml_scalar('footprint: "[[0,0],\n[1,0]]"\nnext: 1\n', "footprint", '"[]"')
        self.assertEqual(out_ml, 'footprint: "[]"\nnext: 1\n')
        d1 = md.build_discovery_map("neato", "Bot", "1.0", {"cleaning_zones": [{"id": "zone_all", "name": "Zone All"}]})
        d2 = md.build_discovery_map("neato", "Bot", "1.0", {"cleaning_zones": [{"id": "all", "name": "All"}, {"id": "zone_all", "name": "Zone All"}]})
        self.assertEqual(d1["homeassistant/button/neato/clean_zone_all/config"]["command_topic"], "neato/cmd/clean/zone_all")
        self.assertEqual(d2["homeassistant/button/neato/clean_zone_all/config"]["command_topic"], "neato/cmd/clean/zone_all")
        self.assertEqual(d2["homeassistant/button/neato/clean_zone_all_2/config"]["command_topic"], "neato/cmd/clean/all")

    def test_dock_recovery_fails_closed_on_stale_scan(self):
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

        class _StaleDock(DockControllerMixin):
            last_ranges = [1.0] * 360
            lds_min_range_m = 0.14
            lds_max_range_m = 5.0
            kinematics = {}
            move_done_ev = None
            cmds = []
            _last_wait_scan_fresh = False
            logger = MagicMock()

            def get_logger(self):
                return self.logger

            def _wait_fresh_scan(self, timeout=2.0):
                return self.last_ranges

            def _dock_aborted(self):
                return False

            def _send_wait_dock_step(self, cmd, ev, timeout_s):
                self.cmds.append(cmd)
                return True

        sd = _StaleDock()
        self.assertFalse(sd._capped_recovery_pull(320, "dock_miss_fix_1"))
        self.assertEqual(sd.cmds, [])


if __name__ == "__main__":
    unittest.main()
