# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for realtime per-ray motion deskew, 2 cm correlative realignment, and authoritative mapping TF."""

import math
import os
import sys
import threading
from types import SimpleNamespace
import unittest

import numpy as np

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from ros_stubs import install_ros_stubs  # noqa: E402

install_ros_stubs()
from driver.frame_parser import FrameParserMixin  # noqa: E402
from driver.odometry_tf import OdometryTfMixin  # noqa: E402
from driver.remap_2cm_builder import Remap2cmBuilder  # noqa: E402
from driver.slam_2cm_feed import feed_zero_prior_2cm_scan  # noqa: E402
from driver.slam_realtime import RealtimeMappingTracker, deskew_scan_points  # noqa: E402


def _room_scan(rx: float, ry: float, rth: float, half_w: float = 2.0, half_h: float = 1.6, lx: float = -0.0929, ly: float = -0.0007) -> list:
    ca, sa = math.cos(rth), math.sin(rth)
    tx, ty = rx + ca * lx - sa * ly, ry + sa * lx + ca * ly
    ranges = [float("inf")] * 360
    for deg in range(360):
        a = rth + math.radians(deg)
        dx, dy = math.cos(a), math.sin(a)
        cands = []
        if dx > 1e-4:
            cands.append((half_w - tx) / dx)
        elif dx < -1e-4:
            cands.append((-half_w - tx) / dx)
        if dy > 1e-4:
            cands.append((half_h - ty) / dy)
        elif dy < -1e-4:
            cands.append((-half_h - ty) / dy)
        r = min(cands) if cands else float("inf")
        if 0.16 <= r <= 5.0:
            ranges[deg] = r
    return ranges


def _skewed_room_scan(rx: float, ry: float, rth: float, vth: float, lds_hz: float = 5.0, lds_is_cw: bool = False) -> list:
    """Synthesize a scan where each ray was fired at the rotating turret pose."""
    dir_sign = -1.0 if lds_is_cw else 1.0
    ranges = [float("inf")] * 360
    for deg in range(360):
        dt = dir_sign * ((deg - 180.0) / 360.0) / lds_hz
        a_pose = rth + vth * dt
        ca, sa = math.cos(a_pose), math.sin(a_pose)
        tx, ty = rx + ca * (-0.0929) - sa * (-0.0007), ry + sa * (-0.0929) + ca * (-0.0007)
        a_ray = a_pose + math.radians(deg)
        dx, dy = math.cos(a_ray), math.sin(a_ray)
        cands = []
        if dx > 1e-4:
            cands.append((2.0 - tx) / dx)
        elif dx < -1e-4:
            cands.append((-2.0 - tx) / dx)
        if dy > 1e-4:
            cands.append((1.6 - ty) / dy)
        elif dy < -1e-4:
            cands.append((-1.6 - ty) / dy)
        r = min(cands) if cands else float("inf")
        if 0.16 <= r <= 5.0:
            ranges[deg] = r
    return ranges


class RealtimeMappingAlignTests(unittest.TestCase):
    def test_per_ray_deskew_removes_rotational_smear(self):
        vth = 0.30
        skewed = _skewed_room_scan(0.0, 0.0, 0.0, vth=vth, lds_hz=5.0)
        lx_raw, ly_raw, _, _ = deskew_scan_points(skewed, 0.0, 0.0, 5.0, False)
        lx_fix, ly_fix, _, _ = deskew_scan_points(skewed, 0.0, vth, 5.0, False)
        # Measure wall alignment error against ideal box x=+-2.0, y=+-1.6
        err_raw = float(np.mean(np.minimum(np.abs(np.abs(lx_raw) - 2.0), np.abs(np.abs(ly_raw) - 1.6))))
        err_fix = float(np.mean(np.minimum(np.abs(np.abs(lx_fix) - 2.0), np.abs(np.abs(ly_fix) - 1.6))))
        self.assertGreater(err_raw, 0.010)
        self.assertLess(err_fix, 0.004)
        self.assertLess(err_fix, err_raw * 0.25)

    def test_correlative_aligner_recovers_10deg_and_10cm_error(self):
        b = Remap2cmBuilder(resolution=0.02)
        true_scan = _room_scan(0.0, 0.0, 0.0)
        lx, ly, _, _ = deskew_scan_points(true_scan, 0.0, 0.0, 5.0, False)
        for _ in range(18):
            b.integrate_deskewed_scan(0.0, 0.0, 0.0, lx, ly)
        tr = RealtimeMappingTracker()
        # Predict pose shifted by (+0.08, -0.06) m and +10 deg
        res = tr.align_and_score(b, lx, ly, (0.08, -0.06, math.radians(10.0)))
        self.assertTrue(res["accepted"])
        self.assertLess(math.hypot(res["x"], res["y"]), 0.03)
        self.assertLess(abs(math.degrees(res["th"])), 1.0)

    def test_misaligned_lost_scan_rejected_without_corrupting_grid(self):
        b = Remap2cmBuilder(resolution=0.02)
        true_scan = _room_scan(0.0, 0.0, 0.0)
        lx, ly, _, _ = deskew_scan_points(true_scan, 0.0, 0.0, 5.0, False)
        for _ in range(18):
            b.integrate_deskewed_scan(0.0, 0.0, 0.0, lx, ly)
        snap_before = b.log_odds.copy()
        drv = SimpleNamespace(
            mode="mapping", _remap_2cm=b, _realtime_tracker=RealtimeMappingTracker(),
            tf_map_odom=[0.0, 0.0, 0.0], _slam_odom_offset=[0.0, 0.0, 0.0], _tf_lock=threading.Lock(),
            vx=0.0, vth=0.0, lds_hz=5.0, kinematics={}, busy_maneuver=None,
            wall_sensor_mm=255.0, lds_wall_gap_mm=-1.0,
        )
        # Misaligned scan strictly inside the observed [-2,2]x[-1.6,1.6] room (all rays in free observed space!)
        bad_scan = _room_scan(0.0, 0.0, math.radians(40.0), half_w=1.2, half_h=1.0)
        drv._realtime_tracker.commit_pose(0.0, 0.0, 0.0, (0.0, 0.0, 0.0))
        ok = feed_zero_prior_2cm_scan(drv, bad_scan, (0.0, 0.0, 0.0))
        self.assertFalse(ok)
        self.assertTrue(drv._realtime_tracker.needs_wide_search)
        np.testing.assert_array_equal(b.log_odds, snap_before)

    def test_autocal_and_high_vth_skip_integration(self):
        b = Remap2cmBuilder(resolution=0.02)
        scan = _room_scan(0.0, 0.0, 0.0)
        drv = SimpleNamespace(
            mode="mapping", _remap_2cm=b, _realtime_tracker=None,
            tf_map_odom=[0.0, 0.0, 0.0], _slam_odom_offset=[0.0, 0.0, 0.0], _tf_lock=threading.Lock(),
            vx=0.0, vth=0.0, lds_hz=5.0, kinematics={}, busy_maneuver="auto_cal",
        )
        self.assertFalse(feed_zero_prior_2cm_scan(drv, scan, (0.2, 0.1, 0.3)))
        self.assertEqual(b.scan_count, 0)
        drv.busy_maneuver = None
        drv.vth = 0.50
        self.assertFalse(feed_zero_prior_2cm_scan(drv, scan, (0.2, 0.1, 0.4)))
        self.assertEqual(b.scan_count, 0)
        self.assertTrue(drv._realtime_tracker.needs_wide_search)

    def test_mapping_launch_removes_slam_toolbox_and_tf_composes_offset(self):
        launch_path = os.path.join(APP_DIR, "mapping_launch.py")
        with open(launch_path, "r", encoding="utf-8") as f:
            src = f.read()
        self.assertNotIn("slam_toolbox", src)

        # Verify _set_map_pose sends offset-composed #TF and _project_scan_xy composes offset
        sent = []

        class _Node(OdometryTfMixin, FrameParserMixin):
            def __init__(self):
                self.mode = "mapping"
                self.auto_mode = True
                self.sock = object()
                self._tf_lock = threading.Lock()
                self.tf_map_odom = [0.0, 0.0, 0.0]
                self._slam_odom_offset = [1.5, -0.5, 0.4]
                self.odom_x = self.odom_y = self.odom_th = 0.0
                self.vx = self.vth = 0.0
                self.lds_hz = 5.0
                self.kinematics = {}
                self.engaged = True
                self.passive_mapping = False
                self.amcl_pose = [0.0, 0.0, 0.0]
                self.last_ranges = [float("inf")] * 360
                self._pose_fix_seq = 0
                self._remap_2cm = Remap2cmBuilder(resolution=0.02)

            def _send_line(self, line):
                sent.append(line)

            def _broadcast_odom_tf(self, stamp=None):
                pass

            def _reproject_last_scan(self, *_a):
                pass

        n = _Node()
        self.assertTrue(n.is_slam_active())
        n._set_map_pose(2.0, 3.0, 0.8, ox=1.5, oy=-0.5, oth=0.4, reproject_scan=False)
        tf_lines = [ln for ln in sent if ln.startswith("#TF ")]
        self.assertEqual(len(tf_lines), 1)
        # Re-evaluating effective TF at ESP odom (0,0,0) must equal world pose (2.0, 3.0, 0.8)
        parts = [float(x) for x in tf_lines[0].split()[1:4]]
        self.assertAlmostEqual(parts[0], 2.0, places=3)
        self.assertAlmostEqual(parts[1], 3.0, places=3)
        self.assertAlmostEqual(parts[2], 0.8, places=3)
        # Verify _project_scan_xy actually composes _slam_odom_offset
        r_proj = [float("inf")] * 360
        r_proj[0] = 1.0
        n.tf_map_odom = [0.0, 0.0, 0.0]
        n._slam_odom_offset = [2.0, 1.0, 0.0]
        pts = n._project_scan_xy(r_proj, 0.5, 0.0, 0.0)
        self.assertEqual(len(pts), 1)
        self.assertAlmostEqual(pts[0][0], 2.0 + 0.5 - 0.0929 + 1.0, delta=0.02)
        self.assertAlmostEqual(pts[0][1], 1.0 - 0.0007, delta=0.02)

    def test_new_room_unobserved_accepted_live_meta_parity_and_publish_initial_pose(self):
        b = Remap2cmBuilder(resolution=0.02)
        true_scan = _room_scan(0.0, 0.0, 0.0)
        lx, ly, _, _ = deskew_scan_points(true_scan, 0.0, 0.0, 5.0, False)
        for _ in range(18):
            b.integrate_deskewed_scan(0.0, 0.0, 0.0, lx, ly)
        # export_live_meta() must match export_raw_map()
        raw_out = b.export_raw_map()
        meta_out = b.export_live_meta()
        self.assertEqual((meta_out["width"], meta_out["height"]), (raw_out[1], raw_out[2]))
        self.assertEqual(meta_out["origin"][:2], [raw_out[4], raw_out[5]])

        # Robot moved into a brand-new unexplored region where < 12 rays hit observed cells -> accepted!
        tr = RealtimeMappingTracker()
        res_new = tr.align_and_score(b, lx, ly, (8.0, 8.0, 0.0))
        self.assertTrue(res_new["accepted"])
        self.assertLess(res_new["n_obs"], 12)

        # publish_initial_pose() with non-zero _slam_odom_offset must use effective odom
        class _InitNode(OdometryTfMixin):
            mode = "mapping"
            auto_mode = False
            sock = None
            _tf_lock = threading.Lock()
            tf_map_odom = [0.0, 0.0, 0.0]
            _slam_odom_offset = [3.0, 4.0, 0.0]
            odom_x = odom_y = odom_th = 0.0
            engaged = True
            passive_mapping = False
            amcl_pose = [0.0, 0.0, 0.0]
            _pose_fix_seq = 0
            _realtime_tracker = tr

            def _broadcast_odom_tf(self, stamp=None):
                pass

            def _reproject_last_scan(self, *_a):
                pass

        in_n = _InitNode()
        in_n.publish_initial_pose(5.0, 6.0, 0.0)
        self.assertAlmostEqual(in_n.tf_map_odom[0], 2.0, places=4)
        self.assertAlmostEqual(in_n.tf_map_odom[1], 2.0, places=4)
        self.assertIsNone(tr.last_pose)

    def test_misaligned_reject_fallback_after_3_and_reset_thread_safety(self):
        b = Remap2cmBuilder(resolution=0.02)
        true_scan = _room_scan(0.0, 0.0, 0.0)
        lx, ly, _, _ = deskew_scan_points(true_scan, 0.0, 0.0, 5.0, False)
        for _ in range(18):
            b.integrate_deskewed_scan(0.0, 0.0, 0.0, lx, ly)
        tr = RealtimeMappingTracker()
        tr.commit_pose(0.0, 0.0, 0.0, (0.0, 0.0, 0.0))
        drv = SimpleNamespace(
            mode="mapping", _remap_2cm=b, _realtime_tracker=tr,
            tf_map_odom=[0.0, 0.0, 0.0], _slam_odom_offset=[0.0, 0.0, 0.0], _tf_lock=threading.Lock(),
            vx=0.0, vth=0.0, lds_hz=5.0, kinematics={}, busy_maneuver=None,
            wall_sensor_mm=255.0, lds_wall_gap_mm=-1.0,
        )
        bad_scan = _room_scan(0.0, 0.0, math.radians(40.0), half_w=1.2, half_h=1.0)
        self.assertFalse(feed_zero_prior_2cm_scan(drv, bad_scan, (0.0, 0.0, 0.0)))
        self.assertFalse(feed_zero_prior_2cm_scan(drv, bad_scan, (0.0, 0.0, 0.0)))
        # 3rd consecutive reject at low |vth| falls back to integrating on odom pred
        self.assertTrue(feed_zero_prior_2cm_scan(drv, bad_scan, (0.0, 0.0, 0.0)))
        self.assertEqual(tr.reject_streak, 0)

        # Concurrent reset() must never raise NoneType error
        errors = []
        stop_ev = threading.Event()

        def _resetter():
            while not stop_ev.is_set():
                b.reset()
                tr.reset()

        t = threading.Thread(target=_resetter, daemon=True)
        t.start()
        try:
            for _ in range(25):
                try:
                    feed_zero_prior_2cm_scan(drv, true_scan, (0.0, 0.0, 0.0))
                except Exception as exc:
                    errors.append(exc)
        finally:
            stop_ev.set()
            t.join(timeout=2.0)
        self.assertEqual(errors, [])

    def test_chamfer_guard_accepts_9_tuple_scan(self):
        from driver.localization import LocalizationMixin

        called = []

        class _GuardNode(LocalizationMixin):
            def _guard_scan_too_fast(self, _abs_vth, _valid):
                return False

            def _guard_skip_stationary(self, *_a):
                return False

            def _guard_load_map(self):
                called.append("loaded")
                return None

        node = _GuardNode()
        item_9 = ([1.0] * 360, 0.0, 0.0, 0.0, 0.0, 360, 42, 0.12, -0.05)
        node._run_chamfer_guard_once(item_9, 100.0)
        self.assertEqual(called, ["loaded"])

    def test_cardinal_align_anchors_dock_at_origin_and_rotates_yaw(self):
        from map_cardinal_align import align_raw_map_cardinal

        raw = np.full((240, 240), 205, dtype=np.uint8)
        ang = math.radians(18.0)
        ca, sa = math.cos(ang), math.sin(ang)
        yy, xx = np.indices((240, 240), dtype=np.float32)
        dx, dy = xx - 120.0, 120.0 - yy
        rx = ca * dx + sa * dy
        ry = -sa * dx + ca * dy
        inside = (np.abs(rx) <= 55.0) & (np.abs(ry) <= 40.0)
        border = (np.abs(rx) <= 57.0) & (np.abs(ry) <= 42.0) & (~inside)
        raw[inside] = 254
        raw[border] = 0
        res = 0.02
        ox_in, oy_in = -1.5, -1.2
        out = align_raw_map_cardinal(raw, res, ox_in, oy_in, dock_pose=(0.0, 0.0, 0.0))
        self.assertTrue(out["rotated"])
        self.assertEqual(out["dock_pose"][:2], (0.0, 0.0))
        self.assertAlmostEqual(out["dock_pose"][2], math.radians(out["angle_deg"]), delta=0.02)
        # Verify the original dock pixel rotates to world (0, 0) in the aligned map frame.
        c0 = int(round((0.0 - ox_in) / res))
        r0 = (raw.shape[0] - 1) - int(round((0.0 - oy_in) / res))
        cx_old, cy_old = 0.5 * (raw.shape[1] - 1), 0.5 * (raw.shape[0] - 1)
        cx_new, cy_new = 0.5 * (out["w"] - 1), 0.5 * (out["h"] - 1)
        rr = math.radians(out["angle_deg"])
        cr, sr = math.cos(rr), math.sin(rr)
        dx_o, dy_o = c0 - cx_old, cy_old - r0
        c_new = cx_new + cr * dx_o - sr * dy_o
        r_new = cy_new - (sr * dx_o + cr * dy_o)
        wx_new = out["ox"] + c_new * res
        wy_new = out["oy"] + (out["h"] - 1 - r_new) * res
        self.assertAlmostEqual(wx_new, 0.0, delta=0.02)
        self.assertAlmostEqual(wy_new, 0.0, delta=0.02)

    def test_dock_calibration_round_trip_and_rotated_seed_pose(self):
        import tempfile
        from driver.driver_services import DriverServicesMixin
        from driver.map_persistence import load_dock_calibration, persist_dock_calibration

        with tempfile.TemporaryDirectory() as tmp:
            cal_path = os.path.join(tmp, "dock_calibration.json")
            saved = persist_dock_calibration(
                None,
                lambda _r: {"dock_wall_target_m": 0.26, "dock_wall_yaw_ref_rad": 0.02, "dock_rear_angle_deg": 180.0},
                cal_path=cal_path,
                dock_pose=(0.0, 0.0, math.pi * 0.5),
            )
            loaded = load_dock_calibration(cal_path)
            self.assertEqual(loaded["dock_pose"], [0.0, 0.0, round(math.pi * 0.5, 4)])
            self.assertAlmostEqual(loaded["dock_staging_x"], 0.0, delta=0.002)
            self.assertAlmostEqual(loaded["dock_staging_y"], 0.48, delta=0.002)
            self.assertAlmostEqual(loaded["dock_staging_yaw"], math.pi * 0.5, delta=0.002)
            self.assertEqual(saved["dock_wall_target_m"], 0.26)
            # Quiet remap (dock_pose=None, fresh dock_calib_ranges) must preserve dock_pose & staging.
            updated = persist_dock_calibration(
                [1.0] * 360,
                lambda _r: {"dock_wall_target_m": 0.28, "dock_wall_yaw_ref_rad": 0.03, "dock_rear_angle_deg": 179.0},
                cal_path=cal_path,
                dock_pose=None,
            )
            self.assertEqual(updated["dock_wall_target_m"], 0.28)
            self.assertEqual(updated["dock_pose"], loaded["dock_pose"])
            self.assertEqual(updated["dock_staging_y"], loaded["dock_staging_y"])

            posed = []

            class _SeedNode(DriverServicesMixin):
                ext_pwr = 1
                dock_staging_yaw = loaded["dock_staging_yaw"]

                def _laser_offset(self):
                    return (-0.10, 0.0)

                def _set_map_pose(self, x, y, yaw):
                    posed.append((x, y, yaw))

            _SeedNode()._seed_engage_pose(None, got_fresh_scan=False, relocalize=False)
            self.assertEqual(len(posed), 1)
            self.assertAlmostEqual(posed[0][0], 0.0, delta=0.002)
            self.assertAlmostEqual(posed[0][1], 0.10, delta=0.002)
            self.assertAlmostEqual(posed[0][2], math.pi * 0.5, delta=0.002)

    def test_frontier_return_retries_with_replan_and_aborts_on_stall(self):
        from driver.frontier_explorer import FrontierExplorer
        from unittest.mock import patch

        grid = np.full((120, 120), 254, dtype=np.uint8)
        vis = np.ones((120, 120), dtype=bool)
        docked = []
        poses = [[3.0, 0.0, 0.0]]

        class _FakeDrv:
            mode = "mapping"
            engaged = True
            sock = object()
            wheel_drops = False
            last_ranges = [1.5] * 360

            @property
            def amcl_pose(self):
                return list(poses[0])

            def execute_rotate_primitive(self, _yaw, wait_scan=True):
                return {"success": True}

            def execute_move_primitive(self, *_a, **_k):
                return {"success": True, "status": "done"}

        exp = FrontierExplorer(_FakeDrv())
        exp.start_pose = (0.0, 0.0, 0.0)
        exp._export_grid = lambda: (grid, vis, 0.02, -1.0, -1.0)
        exp._dock_after_return = lambda: docked.append("docked")
        attempts = [0]

        def _fake_drive(_wps):
            attempts[0] += 1
            if attempts[0] == 1:
                poses[0] = [1.5, 0.0, 0.0]
                return False
            poses[0] = [0.1, 0.0, 0.0]
            return True

        exp._drive_waypoints = _fake_drive
        with patch("driver.frontier_explorer.plan_frontier_path", return_value=[(1.5, 0.0), (0.0, 0.0)]):
            exp._drive_return_and_dock("complete")
        self.assertEqual(attempts[0], 2)
        self.assertEqual(docked, ["docked"])

        # Stalled return must abort cleanly without blind dock servo.
        docked.clear()
        poses[0] = [3.0, 0.0, 0.0]
        stall_calls = [0]

        def _stalled_drive(_wps):
            stall_calls[0] += 1
            return False

        exp._drive_waypoints = _stalled_drive
        with patch("driver.frontier_explorer.plan_frontier_path", return_value=[(1.5, 0.0), (0.0, 0.0)]):
            exp._drive_return_and_dock("complete")
        self.assertEqual(stall_calls[0], 2)
        self.assertEqual(docked, [])


if __name__ == "__main__":
    unittest.main()
