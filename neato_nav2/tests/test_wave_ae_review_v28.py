# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Regression tests for Wave AE (v28 adversarial review findings)."""

import json
import os
import sys
import tempfile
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


class TestWaveAeReviewV28(unittest.TestCase):
    def test_firmware_stall_reset_floors_and_body_frame_skip(self):
        hdr = _read_fw("00_header_and_types.h")
        self.assertIn("turret_to_front_m() { return fmaxf(0.05f, d_front_x - laser_x_offset); }", hdr)
        self.assertIn("turret_to_rear_m() { return fmaxf(0.05f, d_rear_r + laser_x_offset); }", hdr)
        t10 = _read_fw("10_lds_tap_and_transport.h")
        self.assertIn("lds_left_lat_m = 9.9f;", t10)
        self.assertIn("lds_right_lat_m = 9.9f;", t10)
        t20 = _read_fw("20_uart_and_sensors.h")
        self.assertIn("turret_to_rear_m() + 0.10f", t20)
        self.assertGreaterEqual(t20.count("lds_left_lat_m = lds_right_lat_m = 9.9f;"), 2)
        self.assertIn("last_lds_ms = 0;\n        last_lds_attempt_ms = 0;\n        fast_cycles_since_lds = 0;\n        clear_lds_scan_cache();", t20)
        t30 = _read_fw("30_path_and_clearance.h")
        self.assertIn("if (!full_ring && px < -0.05f) continue;", t30)
        self.assertNotIn("b > 15 && b < 57", t30)

    def test_launch_geom_nel_and_multiline_safe_scalar_replace(self):
        import launch_geom as lg
        txt = "key: 1.0\x85next: 2.0\u2028obstacle_max_range: 10.0\u2029raytrace_max_range: 25.0\r\n"
        out = lg._replace_yaml_scalar(txt, "key", "3.0")
        self.assertEqual(out, "key: 3.0\x85next: 2.0\u2028obstacle_max_range: 10.0\u2029raytrace_max_range: 25.0\r\n")
        out_lt = lg._replace_yaml_scalar_lt(out, "obstacle_max_range", "4.0", 20.0)
        self.assertIn("obstacle_max_range: 4.0\u2029raytrace_max_range: 25.0", out_lt)
        out_gt = lg._replace_yaml_scalar_gt("a: 0.2\x85b: 0.5\n", "a", "0.1", 0.0)
        self.assertEqual(out_gt, "a: 0.1\x85b: 0.5\n")

    def test_mqtt_discovery_disambiguates_all_zone_oids(self):
        import mqtt_discovery as md
        zones = {"cleaning_zones": [{"id": "all", "name": "All"}, {"id": "zone_all", "name": "Zone All"}]}
        desired = md.build_discovery_map("neato", "Bot", "1.0", zones)
        self.assertIn("homeassistant/button/neato/clean_zone_all/config", desired)
        self.assertIn("homeassistant/button/neato/clean_zone_all_2/config", desired)

    def test_room_partition_sanitized_poly_meta_and_non_string_name(self):
        import room_partition as rp
        import room_partition_helpers as rph
        self.assertFalse(rp._has_valid_meta("bad"))
        self.assertFalse(rp._has_valid_meta({"resolution": True, "origin": [0, 0]}))
        self.assertFalse(rp._has_valid_meta({"resolution": 0.05, "origin": ["0", "0"]}))
        self.assertTrue(rp._has_valid_meta({"resolution": 0.05, "origin": [0.0, 0.0]}))
        seen = {}
        rph.migrate_one_zone(
            {"id": "r1", "polygon": [[0, 0, 99], [1, 0], [1, 1]]},
            [], [], np.array([0]), np.array([0]), np.ones((2, 2), dtype=bool),
            {"resolution": 0.05, "origin": [0.0, 0.0]}, lambda s, d="z": s,
            lambda z, *a: seen.setdefault("poly", z["polygon"]) or {}, lambda *a: [],
        )
        self.assertEqual(seen["poly"], [[0, 0, 99], [1, 0], [1, 1]])
        rid, rname, _col, _cust = rp._assign_room_identity(
            {"mask": np.ones((2, 2), dtype=bool)}, 0,
            [{"id": "r1", "name": 123, "anchor": [0.0, 0.0]}],
            set(), set(), set(), False, {"resolution": 0.05, "origin": [0.0, 0.0]},
            lambda s, d="r": str(s), lambda s, u: s,
        )
        self.assertEqual((rid, rname), ("r1", "123"))

    def test_zones_meta_and_manager_strictness_and_warning(self):
        import zones_meta_helpers as zmh
        from zones_manager import ZonesManager
        with self.assertRaises(ValueError):
            zmh.pos_nonbool_int(10.9, "width")
        with self.assertRaises(ValueError):
            zmh.pos_nonbool_int("10", "width")
        self.assertIsNone(zmh.valid_centroid_pt(["0", "0"]))
        self.assertEqual(zmh.pos_nonbool_int(10.0, "width"), 10)
        with tempfile.TemporaryDirectory() as td:
            zp = os.path.join(td, "zones.json")
            with open(zp, "w", encoding="utf-8") as f:
                json.dump({"cleaning_zones": [None, {"id": "r1"}], "keepout_zones": ["bad", {"id": "ko1", "enabled": True, "polygon": [[True, False], [1, 0], [1, 1]]}], "room_dividers": [None]}, f)
            zm = ZonesManager(zp)
            self.assertEqual(len(zm.data["cleaning_zones"]), 1)
            self.assertEqual(len(zm.data["keepout_zones"]), 1)
            self.assertEqual(len(zm.data["room_dividers"]), 0)
            with self.assertLogs("zones_manager", level="WARNING") as cm:
                res = zm.compile_keepout_mask({"width": 20, "height": 20, "resolution": 0.05, "origin": [0.0, 0.0]}, os.path.join(td, "k.pgm"), os.path.join(td, "k.yaml"))
            self.assertEqual(res["enabled_keepouts"], 0)
            self.assertTrue(any("ko1" in msg for msg in cm.output))

    def test_non_dict_zone_consumers_and_port_helper(self):
        from web import brush_guard as bg, mission_helpers_ops as mho, nav2_manager_helpers as nmh
        from web.mission_runner import CleanMissionRunner
        from web.mission_replan import MissionReplanMixin
        zm = SimpleNamespace(get_all=lambda: {"keepout_zones": [None, "bad", {"enabled": True}], "cleaning_zones": [None, {"id": "r1"}]})
        self.assertEqual(nmh.count_enabled_keepouts(zm), 1)
        self.assertFalse(bg._zone_matches_pts("bad", [(0.0, 0.0)], 0.1))
        mr = CleanMissionRunner.__new__(CleanMissionRunner)
        mr.mgr = SimpleNamespace(zones_mgr=zm)
        _all_z, sel = mr._select_zones(["r1"])
        self.assertEqual([z["id"] for z in sel], ["r1"])
        rp_obj = MissionReplanMixin()
        rp_obj.mgr = SimpleNamespace(zones_mgr=zm, get_logger=lambda: MagicMock())
        with patch.object(rp_obj, "_build_single_zone_plan", return_value={"id": "r1"}):
            self.assertEqual(rp_obj._replan_single_zone("r1", (0.0, 0.0)), {"id": "r1"})
        with patch.dict(os.environ, {"NEATO_PORT": "bad", "NEATO_ROBOT_PORT": "9200"}):
            self.assertEqual(mho._robot_host_port(SimpleNamespace()), ("", 9200))
        self.assertEqual(mho._robot_host_port(SimpleNamespace(robot_port="99999")), ("", 9100))

    def test_dock_recovery_pull_caps_and_side_ir_margin(self):
        import types
        from driver.auto_calibrator_helpers import right_ir_in_range, wall_mm_bounds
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

        class _FakeDock(DockControllerMixin):
            def __init__(self, ranges):
                self.last_ranges = ranges
                self.lds_min_range_m = 0.14
                self.lds_max_range_m = 5.0
                self.kinematics = {}
                self.move_done_ev = None
                self.wheel_drops = []
                self.cmds = []
                self.logger = MagicMock()

            def get_logger(self):
                return self.logger

            def _send_wait_dock_step(self, cmd, ev, timeout_s):
                self.cmds.append(cmd)
                return True

            def _dock_recover_lost(self, label):
                self.cmds.append(f"RECOVER:{label}")

            def _wait_fresh_scan(self, timeout=2.0):
                self._last_wait_scan_fresh = True
                return self.last_ranges

            def _dock_aborted(self):
                return False

        tight = _FakeDock([0.28] * 360)
        self.assertEqual(tight._retry_after_dock_miss(1), "fail")
        self.assertEqual(tight.cmds, [])
        open_d = _FakeDock([0.50] * 360)
        with patch("time.sleep"):
            self.assertEqual(open_d._recover_dock_rear_bump(1, True), "retry")
        self.assertTrue(open_d.cmds[0].startswith("#MOVE "))
        self.assertTrue(right_ir_in_range(0.65, 100.0, d_half_w=0.45))
        _lo, hi = wall_mm_bounds(0.14, 5.0, 600.0, 0.65)
        self.assertGreaterEqual(hi, 900.0)


if __name__ == "__main__":
    unittest.main()
