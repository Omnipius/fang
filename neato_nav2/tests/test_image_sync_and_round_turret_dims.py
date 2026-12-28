# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for map image sync and round chassis turret dimensions."""

import json
import math
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

_APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

if "geometry_msgs.msg" not in sys.modules:
    gm = types.ModuleType("geometry_msgs")
    gmm = types.ModuleType("geometry_msgs.msg")
    gmm.Twist = type("Twist", (), {"__init__": lambda self: None})
    sys.modules.setdefault("geometry_msgs", gm)
    sys.modules.setdefault("geometry_msgs.msg", gmm)

if "nav2_msgs.action" not in sys.modules:
    nm = types.ModuleType("nav2_msgs")
    nma = types.ModuleType("nav2_msgs.action")
    nma.ComputePathToPose = type("ComputePathToPose", (), {})
    sys.modules.setdefault("nav2_msgs", nm)
    sys.modules.setdefault("nav2_msgs.action", nma)

if "action_msgs.msg" not in sys.modules:
    am = types.ModuleType("action_msgs")
    amm = types.ModuleType("action_msgs.msg")
    amm.GoalStatus = type("GoalStatus", (), {"STATUS_SUCCEEDED": 4, "STATUS_ABORTED": 6, "STATUS_CANCELED": 5})
    sys.modules.setdefault("action_msgs", am)
    sys.modules.setdefault("action_msgs.msg", amm)

from driver.bumper_context import lidar_hits_near_point, ray_clears_point  # noqa: E402
from driver.bumper_recovery import BumperRecoveryMixin  # noqa: E402
from driver.esp_transport import EspTransportMixin  # noqa: E402
from driver.localization import LocalizationMixin  # noqa: E402
from driver.robot_backend import StandardRos2Backend  # noqa: E402
from driver.stripe_path import StripePathMixin  # noqa: E402
from driver.stripe_path_helpers import scan_range_valid  # noqa: E402
from kinematics_calibrator import DEFAULT_KINEMATICS, _normalize_kinematics, format_geom2_command  # noqa: E402
from kinematics_calibrator_helpers import format_geom2_fields, sync_round_preview_radius  # noqa: E402
from map_yaml import normalize_ros_map, parse_map_yaml  # noqa: E402
from web.paths import DEFAULT_FLOOR_ID, delete_floor  # noqa: E402

def _write_trinary_pgm(path: str):
    arr = np.full((12, 12), 254, dtype=np.uint8)
    arr[0, :] = 0
    Image.fromarray(arr, mode="L").save(path, format="PPM")

class _DummyEsp(EspTransportMixin):
    def __init__(self, sb_en=False):
        self.kinematics = dict(DEFAULT_KINEMATICS)
        self.side_brush_enabled = sb_en
        self.bridge_caps = {"proto": 2, "side_brush": True}
        self.cmds = []

    def _handshake_cmd(self, cmd, wait_s=1.0, expect=None):
        self.cmds.append(cmd)
        return "#ACK GEOM2"

class _DummyLoc(LocalizationMixin):
    def __init__(self):
        self.vx = 0.1
        self.vth = 0.05
        self.lds_hz = 5.0
        self.lds_min_range_m = 0.09
        self.lds_max_range_m = 8.0
        self.kinematics = {"lds_is_cw": True, "blind_sectors_deg": [[10, 20]]}
        self.calls = []
        self.last_ranges = [1.0] * 360
        self._last_scan_odom = None
        self._last_scan_seq = 1
        self.amcl_pose = [0.0, 0.0, 0.0]

    def _laser_offset(self):
        return (-0.05, 0.01)

    def _extract_chamfer_pts(self, ranges, **kw):
        self.calls.append(("extract", kw))
        return (np.array([1.0]), np.array([0.0]))

    def _chamfer_ray_blocked_frac(self, smap, rx, ry, x, y, yaw, **kw):
        return 0.05

    def _chamfer_track_step(self, smap, ranges, x, y, yaw, **kw):
        self.calls.append(("track", kw))
        return {"ok": False}

    def _match_scan_chamfer(self, smap, ranges, x, y, yaw, **kw):
        self.calls.append(("global", kw))
        return {"ok": False}

    def _build_chamfer_aux(self, scan_seq=None):
        return None

class TestImageSyncAndRoundTurretDimsHomePortability(unittest.TestCase):
    def test_normalize_rewrites_mismatched_image_without_wiping_companions(self):
        with tempfile.TemporaryDirectory() as td:
            pgm_p = os.path.join(td, "map.pgm")
            yml_p = os.path.join(td, "map.yaml")
            disp_p = os.path.join(td, "map_display.pgm")
            _write_trinary_pgm(pgm_p)
            _write_trinary_pgm(disp_p)
            with open(yml_p, "w", encoding="utf-8") as fp:
                fp.write("image: custom_floor.pgm\nresolution: 0.05\norigin: [0.0, 0.0, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
            self.assertTrue(normalize_ros_map(pgm_p, yml_p))
            self.assertEqual(parse_map_yaml(yml_p)["image"], "map.pgm")
            self.assertTrue(os.path.isfile(disp_p))
            self.assertFalse(normalize_ros_map(pgm_p, yml_p))

    def test_normalize_prepends_image_when_missing(self):
        with tempfile.TemporaryDirectory() as td:
            pgm_p = os.path.join(td, "map.pgm")
            yml_p = os.path.join(td, "map.yaml")
            _write_trinary_pgm(pgm_p)
            with open(yml_p, "w", encoding="utf-8") as fp:
                fp.write("resolution: 0.05\norigin: [0.0, 0.0, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
            self.assertTrue(normalize_ros_map(pgm_p, yml_p))
            self.assertEqual(parse_map_yaml(yml_p)["image"], "map.pgm")

    def test_delete_inactive_default_floor_clears_root_mirror_only(self):
        with tempfile.TemporaryDirectory() as dd, tempfile.TemporaryDirectory() as mir:
            idx = {"active_floor": "upstairs", "floors": [{"id": DEFAULT_FLOOR_ID, "name": "Main"}, {"id": "upstairs", "name": "Up"}]}
            with open(os.path.join(dd, "floors.json"), "w", encoding="utf-8") as fp:
                json.dump(idx, fp)
            os.makedirs(os.path.join(dd, "floors", DEFAULT_FLOOR_ID, "maps"))
            for fname in ("map.pgm", "map.yaml", "dock_calibration.json", "kinematics.json"):
                with open(os.path.join(mir, fname), "w", encoding="utf-8") as fp:
                    fp.write("x")
            os.makedirs(os.path.join(mir, "checkpoint"))
            os.makedirs(os.path.join(mir, "upstairs"))
            with open(os.path.join(mir, "upstairs", "map.pgm"), "w", encoding="utf-8") as fp:
                fp.write("u")
            with patch.dict(os.environ, {"NEATO_HA_MIRROR_DIR": mir}):
                delete_floor(DEFAULT_FLOOR_ID, data_dir=dd)
            self.assertFalse(os.path.exists(os.path.join(mir, "map.pgm")))
            self.assertFalse(os.path.exists(os.path.join(mir, "dock_calibration.json")))
            self.assertFalse(os.path.exists(os.path.join(mir, "checkpoint")))
            self.assertTrue(os.path.isfile(os.path.join(mir, "kinematics.json")))
            self.assertTrue(os.path.isfile(os.path.join(mir, "upstairs", "map.pgm")))

class TestImageSyncAndRoundTurretDimsVacuumPortability(unittest.TestCase):
    def test_round_turret_dims_and_blind_sector_wrap(self):
        cand = {"chassis_shape": "round", "d_half_w": 0.14, "laser_x_offset": -0.02}
        sync_round_preview_radius(cand, {"chassis_radius_m": 0.168, "laser_x_offset": -0.02})
        self.assertEqual(cand["turret_to_front_m"], 0.16)
        self.assertEqual(cand["turret_to_rear_m"], 0.12)
        norm = _normalize_kinematics({"chassis_shape": "round", "chassis_radius_m": 0.15, "laser_x_offset": -0.03})
        self.assertEqual(norm["turret_to_front_m"], 0.18)
        self.assertEqual(norm["turret_to_rear_m"], 0.12)
        cmd = format_geom2_fields({**DEFAULT_KINEMATICS, "blind_sectors_deg": [[-10, 370]]}, 0.24, 0.75, 0.16, 5.05)
        self.assertIn("p0_lo=350 p0_hi=10", cmd)
        self.assertNotIn("side_brush=", cmd)

    def test_geom2_side_brush_omitted_when_none_and_not_clobbered_by_esp(self):
        self.assertNotIn("side_brush=", format_geom2_command(DEFAULT_KINEMATICS))
        self.assertIn("side_brush=0", format_geom2_command(DEFAULT_KINEMATICS, side_brush=False))
        self.assertIn("side_brush=1", format_geom2_command(DEFAULT_KINEMATICS, side_brush=True))
        d_off = _DummyEsp(sb_en=False)
        self.assertTrue(d_off._try_send_geom2())
        self.assertNotIn("side_brush=", d_off.cmds[0])
        d_on = _DummyEsp(sb_en=True)
        self.assertTrue(d_on._try_send_geom2())
        self.assertIn("side_brush=1", d_on.cmds[0])

    def test_ros2_ingest_external_scan_masks_blind_sectors(self):
        calls = []

        class _Drv:
            lds_min_range_m = 0.16
            lds_max_range_m = 5.05
            kinematics = {"blind_sectors_deg": [[10, 20]]}
            pub_scan = None
            odom_x = odom_y = odom_th = 0.0

            @staticmethod
            def _mask_blind_sectors(ranges, blind, valid):
                calls.append(blind)
                ranges[15] = float("inf")
                return max(0, valid - 1)

            _project_scan_xy = lambda self, r, x, y, th: []
            _queue_chamfer_scan = lambda self, r, o, a, b: None

        msg = types.SimpleNamespace(
            angle_min=0.0,
            angle_increment=math.radians(1.0),
            ranges=[1.0] * 360,
        )
        drv = _Drv()
        StandardRos2Backend(drv).ingest_external_scan(msg)
        self.assertEqual(calls, [[[10, 20]]])
        self.assertTrue(math.isinf(drv.last_ranges[15]))
        self.assertEqual(drv.valid_rays, 359)

    def test_localization_forwards_scan_and_deskew_kwargs(self):
        loc = _DummyLoc()
        loc._high_err_streak = 6
        loc._allow_drift_guard_tier2_jump("drift_guard", {"best_err": 0.03, "cur_err": 0.30, "best_inlier": 0.85, "best_x": 0.0, "best_y": 0.0, "best_yaw": 0.0}, {}, [1.0] * 360, -0.05, 0.01)
        loc._maybe_ray_blocked_frac({}, [1.0] * 360, 0.0, 0.0, 0.0, 0.045, -0.05, 0.01)
        loc._run_stationary_match_locked("turn", {})
        loc._run_reloc_match({}, [1.0] * 360, 0.0, 0.0, 0.0, True, -0.05, 0.01)
        loc._run_reloc_match({}, [1.0] * 360, 0.0, 0.0, 0.0, False, -0.05, 0.01)
        for tag, kw in loc.calls:
            self.assertEqual(kw["min_range"], 0.09, tag)
            self.assertEqual(kw["max_range"], 8.0, tag)
            self.assertEqual(kw["blind_sectors"], [[10, 20]], tag)
            if tag != "global":
                self.assertEqual(kw["lds_is_cw"], True, tag)

    def test_stripe_and_bumper_context_honor_custom_lds_bounds(self):
        self.assertFalse(scan_range_valid(0.10))
        self.assertTrue(scan_range_valid(0.10, lds_min_m=0.08))
        sp = StripePathMixin()
        sp.lds_min_range_m = 0.08
        sp.last_ranges = [float("inf")] * 360
        sp.last_ranges[0] = 0.10
        self.assertAlmostEqual(sp._recovery_front_min(), 0.10)
        ranges = [float("inf")] * 360
        ranges[0] = 0.10
        self.assertTrue(lidar_hits_near_point(0.0, 0.0, 0.0, 0.0, 0.0, ranges, 0.10, 0.0, radius_m=0.05, lds_min_m=0.08))
        ranges[0] = 0.50
        self.assertTrue(ray_clears_point(0.0, 0.0, 0.0, 0.0, 0.0, ranges, 0.12, 0.0, lds_min_m=0.08))
        self.assertFalse(ray_clears_point(0.0, 0.0, 0.0, 0.0, 0.0, ranges, 0.12, 0.0, lds_min_m=0.16))
        br = BumperRecoveryMixin()
        br.lds_min_range_m = 0.08
        br.lds_max_range_m = 2.0
        old_clr, moved = br._eval_single_leg_shift(0.10, 0.10, {"leg_xy": (0.12, 0.0), "leg_dist_m": 0.10}, 0.0, 0.0, 0.0, 0.0, 0.0, ranges)
        self.assertTrue(old_clr)
        self.assertFalse(moved)

if __name__ == "__main__":
    unittest.main()
