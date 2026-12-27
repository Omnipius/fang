# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Regression tests for Wave F (v3 adversarial review fixes)."""

import math
import os
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from ros_stubs import install_ros_stubs

install_ros_stubs()

import battery_cal
from driver.dock_geometry import _pick_closer_side, _rotate_rear_ranges, measure_dock_from_scan
from driver.frame_events import FrameEventsMixin
from driver.localization_helpers import build_chamfer_aux_dict
from driver.map_persistence import _dock_mirror_needed
from driver.path_follower import PathFollowerMixin
import furniture_map
import map_layers_helpers as mlh
from web import paths as wp
from web.mission_helpers_ops import _robot_host_port
from web import routes_control, routes_map

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _read(path: str) -> str:
    with open(path, "r", encoding="utf-8") as fp:
        return fp.read()


class _CliffWithRealSignature(FrameEventsMixin):
    def __init__(self):
        self.amcl_pose = (1.0, 2.0, 0.0)
        self._bumper_lock = threading.Lock()
        self.got = None
        self.last_error = ""
        self.vacuum_on = True
        self.brush_on = True
        self.side_brush_on = True
        self.dock_ev = threading.Event()
        self.move_done_ev = threading.Event()
        self.rotate_done_ev = threading.Event()
        self.goal_cancel_ev = threading.Event()
        self.logger = MagicMock()

    def _append_hazard_pts(self, now_h: float, pts: list):
        self.got = (now_h, pts)

    def _notify_motion(self):
        return None

    def get_logger(self):
        return self.logger


class TestWaveFReviewFixes(unittest.TestCase):
    def test_cliff_passes_timestamp_and_pts_and_watchdog_clears_side_brush(self):
        drv = _CliffWithRealSignature()
        drv._stamp_cliff_hazard("CLIFF L 120")
        self.assertIsNotNone(drv.got)
        self.assertIsInstance(drv.got[0], float)
        self.assertTrue(drv.got[1])
        drv._on_watchdog_ev()
        self.assertFalse(drv.side_brush_on)

    def test_firmware_guards_caps_side_brush_and_wall0_clamp(self):
        hdr = _read(os.path.join(REPO_ROOT, "config", "comp", "nav2_bridge", "00_header_and_types.h"))
        proto = _read(os.path.join(REPO_ROOT, "config", "comp", "nav2_bridge", "40_tcp_protocol.h"))
        self.assertNotIn("#define UART_NUM_MAX", hdr)
        self.assertIn("LDS_TAP_PORT_NONE", hdr)
        self.assertIn("NAV2_LDS_TAP_RX_PIN >= 0 && lds_tap_rx_pin >= 0", proto)
        self.assertIn('clampf(v, -40.0f, 120.0f)', proto)
        self.assertIn('emit_frame("#E CAP_DISABLED side_brush', proto)

    def test_routes_control_imports_web_and_routes_map_dynamic_paths(self):
        self.assertTrue(hasattr(routes_control, "web"))
        with tempfile.TemporaryDirectory() as td:
            with patch.dict(os.environ, {"NEATO_DATA_DIR": td}):
                wp.ensure_floors_migrated(td)
                fl = wp.create_floor("Loft", data_dir=td)
                wp.activate_floor(fl["id"], td)
                ap = wp.active_paths(td)
                os.makedirs(ap["maps_dir"], exist_ok=True)
                with open(ap["live_env_pgm"], "wb") as fp:
                    fp.write(b"x")
                routes_map._remove_live_env_files()
                self.assertFalse(os.path.exists(ap["live_env_pgm"]))

    def test_standalone_host_env_and_battery_d3_curve_with_default_10(self):
        with patch.dict(os.environ, {"NEATO_HOST": "10.1.2.3", "NEATO_PORT": "9200"}):
            self.assertEqual(_robot_host_port(SimpleNamespace()), ("10.1.2.3", 9200))
        self.assertEqual(
            battery_cal.calibrate_battery_pct(55.0, profile="neato_d3_liion_degraded"),
            14.0,
        )
        self.assertEqual(
            battery_cal.calibrate_battery_pct(30.0, empty_raw=10.0, full_raw=100.0, profile="neato_d3_liion_degraded"),
            12.4,
        )

    def test_multifloor_mirror_targets_and_dock_cal_mirror(self):
        with tempfile.TemporaryDirectory() as td:
            mirror = os.path.join(td, "ha")
            os.makedirs(mirror, exist_ok=True)
            with patch.dict(os.environ, {"NEATO_DATA_DIR": td, "NEATO_HA_MIRROR_DIR": mirror}):
                wp.ensure_floors_migrated(td)
                fl = wp.create_floor("Basement", data_dir=td)
                wp.activate_floor(fl["id"], td)
                ap = wp.active_paths(td)
                self.assertTrue(_dock_mirror_needed(ap["dock_cal_json"]))
                self.assertTrue(mlh.ha_aux_path_if_default(ap["maps_dir"]).endswith(os.path.join("basement", "map_aux.npz")))
                os.makedirs(os.path.join(mirror, "basement"), exist_ok=True)
                tgs = furniture_map._ha_mirror_targets(ap["map_pgm"], False)
                self.assertTrue(any("basement" in p for p in tgs))

    def test_dock_closer_side_and_rear_angle_rotation(self):
        self.assertEqual(_pick_closer_side((True, 0.70, 0.0, 12, "right"), (True, 0.35, 0.0, 12, "left"))[4], "left")
        ranges = [float("inf")] * 360
        for deg in range(60, 121):
            ranges[deg] = 0.60 / max(0.2, math.sin(math.radians(deg)))
        rot = _rotate_rear_ranges(ranges, 90.0)
        self.assertAlmostEqual(rot[180], ranges[90], places=4)
        m = measure_dock_from_scan(ranges, dock_rear_angle_deg=90.0)
        self.assertIsNotNone(m)

    def test_follow_path_callbacks_and_chamfer_aux_wall_sensor(self):
        pf = PathFollowerMixin()
        pf.reached_ev = threading.Event()
        pf.stalled_ev = threading.Event()
        pf._fp_gen = 2
        pf._on_follow_path_result(2, SimpleNamespace(result=lambda: SimpleNamespace(status=4)))
        self.assertTrue(pf.reached_ev.is_set())
        pf._fp_gen = 3
        pf._on_follow_path_result(3, SimpleNamespace(result=lambda: SimpleNamespace(status=6)))
        self.assertTrue(pf.stalled_ev.is_set())
        gh = MagicMock()
        pf._follow_path_handle = gh
        pf.backend = SimpleNamespace(uses_nav2_controller=True, send_velocity=MagicMock())
        pf._stop_motion_for_cancel()
        gh.cancel_goal_async.assert_called_once()
        pf.backend.send_velocity.assert_called_once_with(0.0, 0.0)
        d_left = build_chamfer_aux_dict({}, 30.0, False, 0, None, d_half_w=0.18, wall_sensor="left")
        self.assertGreater(d_left["y"][0], 0.20)
        d_none = build_chamfer_aux_dict({}, 30.0, False, 0, None, d_half_w=0.18, wall_sensor="none")
        self.assertIsNone(d_none)


if __name__ == "__main__":
    unittest.main()
