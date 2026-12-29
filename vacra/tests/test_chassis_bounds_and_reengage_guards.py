# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for chassis dimension bounds and re-engage guards."""

import asyncio
import json
import math
import os
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import chassis_geom as cg
import launch_geom as lg
import map_yaml
from map_yaml_helpers import _extract_flow_inner, _first_doc_lines, _replace_image_lines
import kinematics_calibrator as kc
import kinematics_calibrator_helpers as kch
from driver.auto_calibrator import AutoCalibrator
from driver.auto_calibrator_helpers import (
    apply_right_wall_ir,
    apply_side_ir_if_ready,
    solve_spin_safe,
    sync_round_radius,
    wall_mm_bounds,
)
from driver.bumper_recovery import BumperRecoveryMixin
from driver.bumper_sensors import BumperSensorsMixin
from driver.motion_primitives import MotionPrimitivesMixin
from driver.odometry_tf import OdometryTfMixin
from web import nav2_manager_helpers as nmh
from web import routes_map as rm
from web import routes_map_helpers as rmh
from web import routes_zones as rz
from web.nav2_manager import Nav2Manager

class _FakeReq:
    def __init__(self, raw: bytes, match_info=None):
        self._raw = raw
        self.match_info = match_info or {"id": "z1"}

    async def read(self):
        return self._raw

    async def json(self):
        return json.loads(self._raw.decode("utf-8"))

class _DummyOdom(OdometryTfMixin):
    pass

class _DummyMotion(MotionPrimitivesMixin):
    pass

class _DummyBumper(BumperSensorsMixin):
    pass

class _DummyRec(BumperRecoveryMixin):
    pass

class TestChassisBoundsAndReengageGuardsVacuum(unittest.TestCase):
    def test_chassis_geom_finite_bounds_and_none_safety(self):
        self.assertEqual(cg.laser_x_offset_m({"laser_x_offset": float("nan")}), -0.0929)
        self.assertEqual(cg.laser_y_offset_m({"laser_y_offset": float("nan")}), -0.0007)
        self.assertEqual(cg.chassis_radius_m({"chassis_shape": "round", "chassis_radius_m": float("nan"), "d_half_w": 0.20}), 0.20)
        self.assertEqual(cg.chassis_radius_m({"chassis_shape": "round", "chassis_radius_m": 99.0}), 0.6)
        self.assertEqual(cg.chassis_front_x_m({"d_front_x": float("inf")}), cg.DEFAULT_D_FRONT_X)
        self.assertEqual(cg.turret_extent_front_m({"d_front_x": 0.1525, "laser_x_offset": -10.0}), 0.6525)
        self.assertEqual(cg.chassis_swing_radius_m({"d_front_x": 10.0, "d_half_w": 10.0}), math.hypot(0.582, 0.582) + 0.018)
        self.assertEqual(cg.brush_geometry({"brush_offset_x_m": None, "brush_width_m": "bad", "brush_depth_m": True}), (cg.DEFAULT_BRUSH_OFFSET_X, cg.DEFAULT_BRUSH_WIDTH, cg.DEFAULT_BRUSH_DEPTH))
        self.assertAlmostEqual(cg.chassis_point_clearance(0.2, 0.0, 0.15, 0.15, 0.0, shape="round", radius_m=None), 0.2 - cg.DEFAULT_D_HALF_W, places=4)

    def test_four_bypassed_call_sites_honor_partial_round_and_none(self):
        od = _DummyOdom()
        od.kinematics = {"chassis_shape": "round", "chassis_radius_m": 0.20}
        self.assertEqual(od._laser_offset(), (0.0, 0.0))
        od.kinematics = {"laser_x_offset": None, "laser_y_offset": None}
        self.assertEqual(od._laser_offset(), (-0.0929, -0.0007))
        mp = _DummyMotion()
        mp.kinematics = {"chassis_shape": "round", "chassis_radius_m": 0.20}
        self.assertEqual(mp._corner_creep_dims(), (0.20, 0.20, 0.20))
        args = lg.laser_tf_args({"chassis_shape": "round", "chassis_radius_m": 0.20})
        self.assertEqual(args[1], "0.0000")
        self.assertEqual(args[3], "0.0000")
        self.assertEqual(len(lg.build_footprint_polygon({"chassis_shape": "round", "chassis_radius_m": None})), 12)
        rec = _DummyRec()
        rec.kinematics = None
        rec.last_bump_event_mask = 0
        rec.last_ranges = [1.0] * 360
        rec.amcl_pose = [0.0, 0.0, 0.0]
        rec.motion_profile = "clean"
        rec._analyze_bumper_lidar = lambda *a, **k: {"has_wall": False, "wall_angle_rad": 0.0, "wall_gap_m": 1.0, "protrusion": False, "bump_sector_min": 1.0, "rear_min": 1.0, "front_min": 1.0, "max_safe_back_m": 0.2}
        rec._classify_front_bumper_differential = lambda *a, **k: {"kind": "none", "is_center_frontal": False, "diff_ratio": 0.0, "side_sign": 0.0}
        rec._bumper_on_mapped_wall = lambda *a, **k: False
        rec._load_static_map = lambda: None
        rec._contact_wall_info = lambda *a, **k: (9.9, None)
        rec._contact_centroid = lambda *a, **k: None
        rec.kinematics = {"chassis_shape": "round", "chassis_radius_m": 0.20}
        ctx = rec._build_bumper_ctx(0.0, 0.0, 0.0, None, False, 0, False, False)
        self.assertEqual(ctx["t_front"], 0.20)

    def test_load_kinematics_partial_round_and_env_preservation(self):
        with tempfile.TemporaryDirectory() as td:
            kp = os.path.join(td, "kin.json")
            with open(kp, "w", encoding="utf-8") as f:
                json.dump({"chassis_shape": "round", "chassis_radius_m": 0.20}, f)
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("NEATO_CHASSIS_SHAPE", None)
                os.environ.pop("NEATO_LASER_X_OFFSET", None)
                os.environ.pop("NEATO_LASER_Y_OFFSET", None)
                got = kc.load_kinematics(kp)
                self.assertEqual((got["laser_x_offset"], got["laser_y_offset"]), (0.0, 0.0))
                self.assertEqual((got["turret_to_front_m"], got["turret_to_rear_m"]), (0.20, 0.20))
                out = {"chassis_shape": "round", "laser_x_offset": -0.05, "laser_y_offset": 0.02}
                kch.apply_env_kinematics_defaults(out)
                self.assertEqual((out["laser_x_offset"], out["laser_y_offset"]), (-0.05, 0.02))

    def test_wall_bounds_and_ir_range_and_round_helpers(self):
        with patch.dict(os.environ, {"NEATO_LDS_MIN_RANGE_M": "0.50"}):
            lo, hi = kch.wall_lds_mm_window(100.0)
            self.assertLessEqual(lo, hi)
        self.assertEqual(wall_mm_bounds(0.14, 5.0, 550.0, 0.57), (140.0, 820.0))
        self.assertEqual(wall_mm_bounds(0.56, 5.0, 600.0, 0.168), (560.0, 1020.0))
        fit = MagicMock()
        logs = []
        apply_right_wall_ir(None, 0.20, 210.0, {"RSIDE": True}, {"wall_sensor": "right", "d_half_w": 0.168}, MagicMock(), fit, lambda r: [], lambda _d, m: logs.append(m))
        fit.assert_not_called()
        self.assertTrue(any("out of range" in m for m in logs))
        cand = {"chassis_shape": "round", "chassis_radius_m": 0.22, "d_front_x": 0.168, "d_half_w": 0.168, "d_rear_r": 0.168}
        sync_round_radius(cand, {"chassis_shape": "round", "chassis_radius_m": 0.168, "d_front_x": 0.168, "d_half_w": 0.168, "d_rear_r": 0.168})
        self.assertEqual(cand["chassis_radius_m"], 0.22)
        seen = {}
        solve_spin_safe(None, [], {"chassis_shape": "round", "chassis_radius_m": 0.20}, lambda _s, **kw: seen.update(kw) or {"rms_residual_mm": 1.0}, lambda _d, _m: None)
        self.assertEqual(seen["turret_to_front_mm"], 200.0)
        self.assertEqual(seen["d_half_w_mm"], 200.0)

    def test_auto_calibrator_rear_cap_side_bounds_and_short_scan(self):
        cal = AutoCalibrator()
        drv = SimpleNamespace(engaged=True, last_ranges=[0.60] * 360, execute_move_primitive=MagicMock(return_value={"status": "done"}))
        cand = {"chassis_shape": "d_shape", "turret_to_rear_m": 0.55, "turret_to_front_m": 0.25}
        with patch.object(cal, "_lds_bounds", return_value=(0.14, 5.0)), patch.object(drv, "execute_move_primitive", return_value={"status": "done"}) as mv:
            drv.execute_rotate_primitive = lambda *a, **k: {"success": True}
            cal._cal_rear_wall(drv, 0.0, cand)
            mv.assert_called()
        captured = {}
        apply_side_ir_if_ready(drv, 0.35, 50.0, {"RSIDE": True}, {"wall_sensor": "right", "d_half_w": 0.168}, 0.56, 5.0, lambda *a, **kw: captured.update(kw) or {}, lambda _p, _hw: {"wall_sensor_zero_mm": 0.0}, lambda r, _lo, _hi: [], lambda *a: None)
        self.assertGreaterEqual(captured["max_mm"], 1000.0)
        bs = _DummyBumper()
        bs.lds_min_range_m = 0.16
        self.assertFalse(bs._front_sector_tight_hits([], 0.0, 0.0, 0.16, 0.25))
        self.assertFalse(bs._rotation_arc_hits([0.2] * 10, 0.0, 0.0, 0.15, 0.16, 0.0, 0.5))

class TestChassisBoundsAndReengageGuards(unittest.TestCase):
    def test_multiline_flow_comments_plain_scalar_quote_and_inline_indent(self):
        lines = ["{", '  note: "line 1', '  still # inside",', '  image: "real.pgm",', "  resolution: 0.02", "}"]
        with tempfile.TemporaryDirectory() as td:
            yp = os.path.join(td, "map.yaml")
            with open(yp, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
            self.assertEqual(map_yaml.parse_map_yaml(yp)["image"], "real.pgm")
            with open(yp, "w", encoding="utf-8") as f:
                f.write('{\n  note: "line 1\n  ", # comment\n  image: "real2.pgm",\n  resolution: 0.02\n}')
            self.assertEqual(map_yaml.parse_map_yaml(yp)["image"], "real2.pgm")
            with open(yp, "w", encoding="utf-8") as f:
                f.write("{note: it is 'fine, image: plain.pgm, resolution: 0.02}")
            self.assertEqual(map_yaml.parse_map_yaml(yp)["image"], "plain.pgm")
            with open(yp, "w", encoding="utf-8") as f:
                f.write("image: map.pgm\nresolution: 0.05\norigin: [-1.0, -2.0, 0.0,]")
            self.assertEqual(map_yaml.parse_map_yaml(yp)["origin"], [-1.0, -2.0, 0.0])
            map_yaml._write_canonical_yaml(yp, "map #1.pgm", {"resolution": 0.02}, -1.0, -2.0)
            self.assertEqual(map_yaml.parse_map_yaml(yp)["image"], "map #1.pgm")
        inl = ["--- image: floor1.pgm", "    resolution: 0.02", "    image: dup.pgm"]
        doc_lines, _bi, _dk, ind = _first_doc_lines(inl)
        self.assertEqual(ind, "    ")
        self.assertTrue(doc_lines[0].startswith("    image:"))
        self.assertEqual(_replace_image_lines(inl, "new.pgm"), ["--- image: new.pgm", "    resolution: 0.02"])
        self.assertIsNotNone(_extract_flow_inner(["{a: 1}"], 0, 1))

    def test_reengage_remap_mapping_guard_and_stop_no_deadlock(self):
        mgr = Nav2Manager.__new__(Nav2Manager)
        mgr.stack_mode = "remap"
        mgr._dock_cancelled = lambda _ev: False
        mgr.engage = MagicMock(return_value={"success": True})
        self.assertTrue(mgr._try_reengage_step(0, None))
        mgr.engage.assert_called_once_with(keep_stack_on_fail=True, allow_remap=True)
        fake_mgr = MagicMock(is_running=lambda: True, stack_mode="mapping")
        state, err = nmh.prepare_nav_start_locked(fake_mgr, allow_remap=False)
        self.assertEqual(state, "err")
        self.assertEqual(err["_status"], 409)
        lock_state = {}
        ev = threading.Event()
        def worker():
            lock_state["held"] = rm._MAPPING_OP_LOCK.locked()
            ev.wait(timeout=0.3)
        t = threading.Thread(target=worker)
        t.start()
        fake_m = SimpleNamespace(cancel=ev.set, thread=t)
        fake_stop = SimpleNamespace(stack_mode="remap", stop_mapping=lambda: {"success": True})
        res = rm._stop_mapping_sync(fake_stop, fake_m)
        t.join(timeout=1.0)
        self.assertEqual(lock_state.get("held"), False)
        self.assertTrue(res["success"])

    def test_quiet_remap_atomic_status_mapping_mode_and_toggle_strict_json(self):
        busy_mission = SimpleNamespace(get_status=lambda: {"state": "running"}, is_busy=lambda: True)
        with patch.object(rm, "mission_is_busy", return_value=True):
            res = rm._start_quiet_remap_locked(SimpleNamespace(calibrator=None), busy_mission, [])
            self.assertEqual(res["_status"], 400)
            opts, err = rm._validate_quiet_remap_req(busy_mission, {"zone_ids": ["z1"]})
            self.assertIsNone(opts)
            self.assertIn("running", err)
        self.assertEqual(rmh.parse_mapping_mode({"mode": None})[0], None)
        self.assertEqual(rmh.parse_mapping_mode({"mode": 123})[0], None)
        self.assertEqual(rmh.parse_mapping_mode({"mode": "bogus"})[0], None)
        self.assertEqual(rmh.parse_mapping_mode({"mode": " QUIET_REMAP "}), ("quiet_remap", None))
        mgr = MagicMock()
        mgr.zones_mgr.toggle_brush_off = MagicMock()
        mgr.zones_mgr.toggle_keepout = MagicMock()
        self.assertEqual(rz._parse_remap_clean_opts({"lane_spacing_m": True})[0], None)
        resp_bo = asyncio.run(rz._h_brush_off_toggle(mgr, _FakeReq(b"{bad")))
        resp_ko = asyncio.run(rz._h_keepout_toggle(mgr, _FakeReq(b"[]")))
        self.assertEqual(resp_bo.status, 400)
        self.assertEqual(resp_ko.status, 400)
        mgr.zones_mgr.toggle_brush_off.assert_not_called()
        mgr.zones_mgr.toggle_keepout.assert_not_called()

if __name__ == "__main__":
    unittest.main()
