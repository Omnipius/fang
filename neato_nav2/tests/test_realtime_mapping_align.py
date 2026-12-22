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


if __name__ == "__main__":
    unittest.main()
