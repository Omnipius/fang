# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for single-pass zero-prior 2 cm mapping (Pillars A-C) and autonomous calibration (Pillar D)."""

import math
import os
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from ros_stubs import install_ros_stubs  # noqa: E402
from scan_fixtures import box_scan as _box_scan  # noqa: E402

install_ros_stubs()
from driver.auto_calibrator import (  # noqa: E402
    AutoCalibrator,
    compute_imu_zero_bias,
    compute_linear_odom_scale,
    find_best_flat_wall,
    solve_ir_linear_fit,
    validate_calibrated_kinematics,
)
from driver.frontier_explorer import (  # noqa: E402
    FrontierExplorer,
    detect_frontiers,
    plan_frontier_path,
)
from driver.mapping_controller import MappingControllerMixin  # noqa: E402
from driver.remap_2cm_builder import Remap2cmBuilder  # noqa: E402
from driver.slam_2cm_feed import feed_zero_prior_2cm_scan  # noqa: E402
from map_cardinal_align import align_raw_map_cardinal, estimate_dominant_wall_angle  # noqa: E402


def _make_rotated_room(angle_deg: float, h: int = 240, w: int = 240, res: float = 0.02):
    raw = np.full((h, w), 205, dtype=np.uint8)
    visited = np.zeros((h, w), dtype=bool)
    cy, cx = h * 0.5, w * 0.5
    ang = math.radians(angle_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    yy, xx = np.indices((h, w), dtype=np.float32)
    dx, dy = xx - cx, cy - yy
    rx = ca * dx + sa * dy
    ry = -sa * dx + ca * dy
    inside = (np.abs(rx) <= 55.0) & (np.abs(ry) <= 40.0)
    border = (np.abs(rx) <= 57.0) & (np.abs(ry) <= 42.0) & (~inside)
    raw[inside] = 254
    raw[border] = 0
    visited[(np.abs(rx) <= 15.0) & (np.abs(ry) <= 10.0)] = True
    return raw, visited, res


class ZeroPriorMappingAndAutoCalTests(unittest.TestCase):
    def test_auto_cardinal_align_rotates_tilted_rooms_and_preserves_aligned(self):
        for tilt in (23.0, -31.0):
            raw, vis, res = _make_rotated_room(tilt)
            ang, conf = estimate_dominant_wall_angle(raw, resolution=res)
            self.assertGreater(conf, 0.70)
            self.assertLess(abs(math.degrees(ang) - tilt), 2.5)
            out = align_raw_map_cardinal(raw, res, -2.0, -2.0, aux_layers={"visited": vis}, dock_pose=(0.4, 0.4, math.radians(tilt)))
            self.assertTrue(out["rotated"])
            ang_after, conf_after = estimate_dominant_wall_angle(out["raw"], resolution=res)
            self.assertGreater(conf_after, 0.70)
            self.assertLess(abs(math.degrees(ang_after)), 2.0)
            self.assertEqual(out["aux_layers"]["visited"].shape, out["raw"].shape)
            self.assertTrue(bool(np.any(out["aux_layers"]["visited"])))
            self.assertLess(abs(out["dock_pose"][2]), math.radians(3.0))

        raw0, vis0, res0 = _make_rotated_room(0.4)
        out0 = align_raw_map_cardinal(raw0, res0, -1.0, -1.0, aux_layers={"visited": vis0})
        self.assertFalse(out0["rotated"])
        self.assertIs(out0["raw"], raw0)

    def test_dynamic_2cm_builder_expands_all_four_edges_without_prior_map(self):
        b = Remap2cmBuilder(resolution=0.02)
        ranges = _box_scan(1.5, 1.5, 1.5, 1.5)
        self.assertTrue(b.integrate_scan(None, ranges, 0.0, 0.0, 0.0, laser_x=-0.09, laser_y=0.0))
        self.assertEqual((b.h, b.w), (600, 600))
        for rx, ry in ((3.5, 0.0), (-3.5, 0.0), (0.0, 3.5), (0.0, -3.5)):
            self.assertTrue(b.integrate_scan(None, ranges, rx, ry, 0.0, laser_x=-0.09, laser_y=0.0))
        self.assertGreater(b.w, 600)
        self.assertGreater(b.h, 600)
        raw, vis, res, _ox, _oy = b.export_live_grid()
        self.assertEqual(raw.shape, vis.shape)
        self.assertAlmostEqual(res, 0.02)
        self.assertTrue(bool(np.any(vis)))

    def test_slam_2cm_feed_transforms_odom_and_forwards_ir(self):
        class _FakeDriver:
            def __init__(self):
                self._remap_2cm = Remap2cmBuilder(resolution=0.02)
                self.tf_map_odom = [1.0, 2.0, math.pi * 0.5]
                self.wall_sensor_mm = 75.0
                self.lds_wall_gap_mm = 30.0
                self.kinematics = {"wall_sensor_zero_mm": 50.0, "d_half_w": 0.168}
                self._scan_tilt_by_seq = {7: ([False] * 360, [0.0] * 360)}

            def _laser_offset(self):
                return (-0.0929, -0.0007)

        drv = _FakeDriver()
        self.assertTrue(feed_zero_prior_2cm_scan(drv, _box_scan(1.2, 1.2, 1.2, 1.2), (0.5, 0.0, 0.0), scan_seq=7))
        self.assertEqual(drv._remap_2cm.scan_count, 1)

    def test_rotated_mapping_save_updates_close_occ_and_skips_unrotated_posegraph(self):
        raw, vis, res = _make_rotated_room(23.0)
        close_occ = raw < 100

        class _Logger:
            def info(self, _m):
                pass

            def warning(self, _m):
                pass

        class _FakeNode(MappingControllerMixin):
            def __init__(self):
                self.mode = "mapping"
                self.parallel_slam = False
                self._remap_2cm = SimpleNamespace(
                    export_snapshot=lambda: {
                        "exported": (raw, raw.shape[1], raw.shape[0], res, -2.0, -2.0),
                        "close_occ": close_occ,
                        "aux_layers": {"close_occ": close_occ, "visited": vis},
                    }
                )
                self.dock_calib_ranges = None
                self.pg_called = False
                self.removed_pg = False

            def get_logger(self):
                return _Logger()

            def _serialize_slam_posegraph(self, _targets):
                self.pg_called = True
                return True

            def _remove_stale_posegraphs(self, _targets):
                self.removed_pg = True

            def _persist_remap_sensor_features(self, _d):
                return {}

            def _persist_dock_calibration(self, cal_path="/data/dock_calibration.json", dock_pose=None):
                return {}

        node = _FakeNode()
        with patch("driver.mapping_controller.MappingControllerMixin._write_map_dir"), \
             patch("driver.mapping_controller.MappingControllerMixin._safe_write_ha_mirror"), \
             patch("driver.mapping_controller.rebuild_layers_from_clean"), \
             patch("driver.mapping_controller.reconstruct_multilayer_maps", side_effect=lambda arr, resolution, close_occ=None, aux_layers=None, **_kw: {"nav": arr, "display": arr, "lidar": arr, "stats": {}, "islands": [], "furniture_outlines": [], "specular_mask": np.zeros_like(arr, dtype=bool)} if (close_occ is not None and close_occ.shape == arr.shape) else (_ for _ in ()).throw(AssertionError("close_occ shape mismatch"))):
            res_d = node._save_mapping_locked()
        self.assertTrue(res_d["success"])
        self.assertGreater(abs(res_d["cardinal_align_deg"]), 15.0)
        self.assertFalse(node.pg_called)
        self.assertTrue(node.removed_pg)
        self.assertIn("dock_pose", res_d)

    def test_frontier_explorer_safety_touch_reject_and_mapping_dock(self):
        res, h, w = 0.02, 200, 200
        raw = np.full((h, w), 205, dtype=np.uint8)
        raw[30:170, 20:100] = 254
        raw[29, 20:100] = raw[170, 20:100] = raw[30:170, 19] = 0
        fronts = detect_frontiers(raw, np.zeros_like(raw, dtype=bool), res, 0.0, 0.0, (1.0, 2.0))
        self.assertGreaterEqual(len(fronts), 1)
        self.assertGreaterEqual(len(plan_frontier_path(raw, res, 0.0, 0.0, (1.0, 2.0), (fronts[0]["x"], fronts[0]["y"]))), 2)

        closed = raw.copy()
        closed[30:170, 100] = 0

        class _MockExploreDriver:
            def __init__(self, grid, mode="mapping"):
                self.mode = mode
                self.grid = grid
                self.engaged = True
                self.sock = object()
                self.amcl_pose = [1.0, 2.0, 0.0]
                self.ext_pwr = 1
                self.vext_v = 16.0
                self.valid_rays = 180
                self.last_ranges = _box_scan()
                self.wheel_drops = False
                self.last_error = ""
                self.fuel_valid = True
                self.fuel_pct = 90.0
                self.busy_maneuver = None
                self.docked = self.servo_docked = self.saved = self.undocked = self.moved = False

            def srv_undock(self, _req, res_obj):
                self.undocked = True
                self.ext_pwr = 0
                res_obj.success, res_obj.message = True, "ok"
                return res_obj

            def srv_dock(self, _req, res_obj):
                self.docked = True
                res_obj.success, res_obj.message = True, "ok"
                return res_obj

            def _lidar_dock_servo(self):
                self.servo_docked = True
                return True, 1

            def save_mapping(self):
                self.saved = True
                return {"success": True}

            def execute_rotate_primitive(self, yaw, wait_scan=True):
                self.amcl_pose[2] = yaw
                return {"success": True}

            def execute_move_primitive(self, dist_m, speed_mps, stop_on_obstacle=True, allow_rear_touch=False):
                self.moved = True
                return {"success": True, "status": "touch"}

            def _extract_active_slam_raw(self):
                return (self.grid, self.grid.shape[1], self.grid.shape[0], 0.02, 0.0, 0.0), ""

        # Complete mapping run uses _lidar_dock_servo (not Nav2 srv_dock) and saves
        md = _MockExploreDriver(closed, mode="mapping")
        exp = FrontierExplorer(md)
        with patch("driver.frontier_explorer.time.sleep", return_value=None):
            exp._run(auto_save=True, auto_calibrate=False)
        self.assertTrue(md.undocked)
        self.assertTrue(md.servo_docked)
        self.assertFalse(md.docked)
        self.assertTrue(md.saved)
        self.assertFalse(exp._drive_leg_to(2.0, 2.0))  # "touch" must NOT count as done

        # Fault / cancelled must NOT drive or dock
        md_f = _MockExploreDriver(raw, mode="mapping")
        md_f.wheel_drops = True
        exp_f = FrontierExplorer(md_f)
        exp_f._run(auto_save=True, auto_calibrate=False)
        self.assertFalse(md_f.servo_docked)
        self.assertFalse(md_f.saved)

        # Undock must happen BEFORE auto_calibrate, and stop() mid-return skips docking
        import threading
        order = []
        md_seq = _MockExploreDriver(closed, mode="mapping")
        md_seq.goal_cancel_ev = threading.Event()
        md_seq.goal_cancel_ev.set()
        orig_undock = md_seq.srv_undock

        def _seq_undock(req, res_obj):
            order.append("undock")
            return orig_undock(req, res_obj)

        md_seq.srv_undock = _seq_undock
        exp_seq = FrontierExplorer(md_seq)
        with patch("driver.auto_calibrator.AutoCalibrator.run_sync", side_effect=lambda _d, **_kw: (order.append("autocal"), {"success": True})[1]):
            exp_seq._maybe_prepare_start(auto_calibrate=True)
        self.assertEqual(order, ["undock", "autocal"])
        exp_seq._stop_ev.set()
        exp_seq._return_and_save(auto_save=False, reason="complete")
        self.assertFalse(md_seq.servo_docked)

    def test_auto_calibrator_guards_world_yaw_bounds_and_solvers(self):
        w_info = find_best_flat_wall(_box_scan(dist_front=0.80, dist_back=1.40, dist_left=1.20, dist_right=1.10))
        self.assertIsNotNone(w_info)
        self.assertAlmostEqual(w_info["dist_m"], 0.80, delta=0.05)
        pb, rb = compute_imu_zero_bias([(1.2, -0.5), (1.0, -0.7), (15.0, -0.6)])
        self.assertAlmostEqual(pb, 1.2, delta=0.05)
        self.assertAlmostEqual(rb, -0.6, delta=0.05)
        fit = solve_ir_linear_fit([(188.0, 72.0), (218.0, 105.0), (248.0, 138.0)], d_half_w_mm=168.0)
        self.assertAlmostEqual(fit["ir_scale"], 1.1, delta=0.02)
        self.assertAlmostEqual(compute_linear_odom_scale(0.50, 0.525), 1.05, delta=0.001)
        base = {"wheel_base_m": 0.2555, "d_front_x": 0.1525, "d_half_w": 0.168, "d_rear_r": 0.1836, "turret_to_front_m": 0.2454, "turret_to_rear_m": 0.0907, "laser_x_offset": -0.0929, "laser_y_offset": -0.0007}
        val = validate_calibrated_kinematics({"wheel_base_m": 0.99, "turret_to_front_m": 1.05, "turret_to_rear_m": 0.01}, base)
        self.assertEqual(val["wheel_base_m"], 0.2555)
        self.assertEqual(val["turret_to_front_m"], 0.2454)
        self.assertEqual(val["turret_to_rear_m"], 0.0907)

        # Unengaged driver must fail immediately without touching kinematics
        uneng = SimpleNamespace(engaged=False, auto_mode=False, sock=None, wheel_drops=False, busy_maneuver="auto_cal")
        res_u = AutoCalibrator().run_sync(uneng)
        self.assertFalse(res_u["success"])
        self.assertEqual(uneng.busy_maneuver, "auto_cal")
        res_owned = AutoCalibrator().run_sync(uneng, _owns_busy=True)
        self.assertFalse(res_owned["success"])
        self.assertIsNone(uneng.busy_maneuver)
        from driver.auto_calibrator_helpers import imu_samples_valid
        self.assertFalse(imu_samples_valid([(float("nan"), 0.0)], True))
        self.assertFalse(imu_samples_valid([(0.5, -0.2)], True))
        self.assertFalse(imu_samples_valid([(0.5, -0.2)] + [(float("nan"), float("nan"))] * 14, True))
        self.assertTrue(imu_samples_valid([(0.5, -0.2)] * 5, True))

        # Engaged run with world yaw offset converts wall normal to world frame
        seen_yaws = []

        class _FakeCalDriver:
            def __init__(self):
                self.engaged = self.auto_mode = True
                self.sock = object()
                self.wheel_drops = False
                self.vx = self.vth = 0.0
                self.tilt_pitch_deg, self.tilt_roll_deg = 0.8, -0.4
                self.wall_sensor_mm, self.odom_x, self.odom_y, self.odom_th = 70.0, 0.0, 0.0, 0.0
                self.amcl_pose = [0.0, 0.0, 0.70]
                self.bumpers = {"LFRONT": False, "RFRONT": False, "RSIDE": False}
                self.last_ranges = _box_scan(0.80, 1.30, 1.20, 1.10)
                self.kinematics = dict(base)
                self.geom_sent = False

            def execute_rotate_primitive(self, yaw, wait_scan=True):
                seen_yaws.append(yaw)
                self.odom_th += math.pi / 6.0
                self.amcl_pose[2] = yaw
                return {"success": True}

            def execute_move_primitive(self, dist_m, speed_mps, stop_on_obstacle=True, allow_rear_touch=False):
                self.odom_x += dist_m
                return {"success": True, "status": "done"}

            def _send_geom_config(self):
                self.geom_sent = True

        drv = _FakeCalDriver()
        cal = AutoCalibrator()
        with patch("driver.auto_calibrator.time.sleep", return_value=None), \
             patch("driver.auto_calibrator.save_kinematics", side_effect=lambda d: d), \
             patch("driver.auto_calibrator.load_kinematics", return_value=drv.kinematics), \
             patch("driver.auto_calibrator.solve_spin_kinematics", return_value={"wheel_base_m": 0.258, "laser_x_offset": -0.092, "laser_y_offset": 0.001, "lds_is_cw": False, "rms_residual_mm": 3.5}):
            res_ok = cal.run_sync(drv)
        self.assertTrue(res_ok["success"])
        self.assertTrue(drv.geom_sent)
        self.assertAlmostEqual(seen_yaws[12], 0.70, delta=0.15)  # world yaw = amcl_pose[2] + local normal(~0)

    def test_alpha138_low_items_and_mapping_stationary_fix_guard(self):
        from driver.localization import LocalizationMixin

        # AutoCalibrator.start() clears _stop_ev before spawning; immediate stop() must win
        cal = AutoCalibrator()
        drv_race = SimpleNamespace(engaged=True, auto_mode=True, sock=object(), wheel_drops=False, goal_cancel_ev=__import__("threading").Event())
        cal._stop_ev.set()
        res_cancel = cal.run_sync(drv_race, clear_stop=False)
        self.assertFalse(res_cancel["success"])
        self.assertEqual(res_cancel["message"], "Cancelled")

        # Spin solve with RMS > 10.0 mm must be rejected
        drv_rms = SimpleNamespace(
            engaged=True, auto_mode=True, sock=object(), wheel_drops=False,
            odom_th=0.0, amcl_pose=[0.0, 0.0, 0.0], last_ranges=_box_scan(0.8, 1.3, 1.2, 1.1),
            execute_rotate_primitive=lambda yaw, wait_scan=True: (setattr(drv_rms, "odom_th", drv_rms.odom_th + math.pi / 6.0), {"success": True})[1],
        )
        base = {"wheel_base_m": 0.2555, "turret_to_front_m": 0.2454, "turret_to_rear_m": 0.0907, "d_half_w": 0.168}
        with patch("driver.auto_calibrator.solve_spin_kinematics", return_value={"wheel_base_m": 0.258, "rms_residual_mm": 15.0}):
            self.assertEqual(cal._collect_and_solve_spin(drv_rms, base), {})

        # _stationary_pose_fix in mapping mode must NOT touch static map or tf_map_odom
        class _MappingLoc(LocalizationMixin):
            mode = "mapping"
            engaged = True
            wheel_drops = False
            goal_cancel_ev = __import__("threading").Event()
            snag_ev = __import__("threading").Event()
            tf_map_odom = [1.0, 2.0, 0.5]
            prep_called = False
            load_called = False

            def _prepare_stationary_scan(self, *_args):
                self.prep_called = True
                return True

            def _load_lidar_map(self):
                self.load_called = True
                return {}

            def _load_static_map(self):
                self.load_called = True
                return {}

        ml = _MappingLoc()
        out_m = ml._stationary_pose_fix("pre_turn", force_rescan=True)
        self.assertEqual(out_m, {"ok": False, "reason": "mapping_mode"})
        self.assertTrue(ml.prep_called)
        self.assertFalse(ml.load_called)
        self.assertEqual(ml.tf_map_odom, [1.0, 2.0, 0.5])

        # FrontierExplorer._return_and_save rotates to start_pose[2] before docking; stop() guards self-join
        import threading
        events = []
        drv_ret = SimpleNamespace(
            mode="mapping", engaged=True, sock=object(), wheel_drops=False,
            amcl_pose=[0.4, 0.0, 1.5], busy_maneuver=None,
            execute_rotate_primitive=lambda yaw, wait_scan=True: (events.append(("rot", round(yaw, 3))), {"success": True})[1],
            _lidar_dock_servo=lambda: (events.append(("dock",)), (True, 1))[1],
            _extract_active_slam_raw=lambda: (None, ""),
            save_mapping=lambda: (events.append(("save",)), {"success": True})[1],
        )
        exp = FrontierExplorer(drv_ret)
        exp.start_pose = (0.4, 0.0, 0.25)
        exp._return_and_save(auto_save=True, reason="complete")
        self.assertEqual([e[0] for e in events], ["rot", "dock", "save"])
        self.assertAlmostEqual(events[0][1], 0.25, delta=0.01)
        self.assertEqual(drv_ret.dock_staging_yaw, 0.25)
        self.assertEqual(drv_ret.dock_wall_target, 0.0)
        exp._thread = threading.current_thread()
        exp.stop(timeout_s=0.1)

    def test_pro_review_guards_blind_arc_cancel_and_teardown(self):
        import threading
        from driver.auto_calibrator import _arc_min
        from driver.frontier_explorer import _arc_min_range

        # Blind rear arc (< 0.16 m -> inf) must return 0.0 (never 9.9)
        blind = [float("inf")] * 360
        self.assertEqual(_arc_min(blind, 155, 205), 0.0)
        self.assertEqual(_arc_min_range(blind, 155, 205), 0.0)

        # run_sync(..., clear_stop=False) must NOT clear a pre-set goal_cancel_ev
        cal = AutoCalibrator()
        cancel_ev = threading.Event()
        cancel_ev.set()
        drv_c = SimpleNamespace(engaged=True, auto_mode=True, sock=object(), wheel_drops=False, goal_cancel_ev=cancel_ev)
        self.assertFalse(cal.run_sync(drv_c, clear_stop=False)["success"])
        self.assertTrue(cancel_ev.is_set())

        # Return path failure / far from dock skips blind dock servo; disengage still runs even if save fails
        cmds, docked = [], []
        drv_far = SimpleNamespace(
            mode="mapping", engaged=True, auto_mode=True, vacuum_on=False, brush_on=False,
            sock=object(), wheel_drops=False, amcl_pose=[3.0, 3.0, 0.0], busy_maneuver=None,
            _send_line=lambda c: cmds.append(c),
            _handshake_cmd=lambda c, **_kw: (cmds.append(c), "#ACK")[1],
            rx_stop_ev=threading.Event(),
            _handle_disconnect=lambda: setattr(drv_far, "sock", None),
            ha_switch=lambda on: cmds.append(f"switch:{on}"),
            _lidar_dock_servo=lambda: (docked.append(True), (True, 1))[1],
            _extract_active_slam_raw=lambda: (None, ""),
            save_mapping=lambda: {"success": False},
        )
        exp_far = FrontierExplorer(drv_far)
        exp_far.start_pose = (0.4, 0.0, 0.0)
        exp_far._return_and_save(auto_save=True, reason="complete")
        self.assertEqual(docked, [])
        self.assertIn("SetLDSRotation Off", cmds)
        self.assertIn("#AUTO OFF", cmds)
        self.assertLess(cmds.index("#AUTO OFF"), cmds.index("SetLDSRotation Off"))
        self.assertFalse(drv_far.engaged)
        self.assertFalse(drv_far.auto_mode)

        # _wait_initial_sensors must not early-return on scan alone when _last_telem_ts == 0
        drv_t = SimpleNamespace(valid_rays=200, _last_telem_ts=0.0)
        exp_t = FrontierExplorer(drv_t)
        calls = {"n": 0}
        def _fake_sleep(_s):
            calls["n"] += 1
            if calls["n"] >= 2:
                drv_t._last_telem_ts = 1.0
        with patch("driver.frontier_explorer.time.sleep", side_effect=_fake_sleep):
            exp_t._wait_initial_sensors(timeout_s=1.0)
        self.assertEqual(drv_t._last_telem_ts, 1.0)
        self.assertGreaterEqual(calls["n"], 2)


if __name__ == "__main__":
    unittest.main()
