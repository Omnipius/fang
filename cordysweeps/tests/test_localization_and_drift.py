# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for Chamfer scan-matching localization, drift guards, and handshake isolation."""

import math
import threading
import time
import types
import unittest

import numpy as np

from driver_fixtures import make_stub_driver
from ros_stubs import install_ros_stubs

install_ros_stubs()
import cordysweeps_driver  # noqa: E402


_ASYM_ROOM_SEGS = (
    (0.40, 0.40, 5.20, 0.40),
    (5.20, 0.40, 5.20, 3.10),
    (5.20, 3.10, 3.40, 3.10),
    (3.40, 3.10, 3.40, 4.90),
    (3.40, 4.90, 0.40, 4.90),
    (0.40, 4.90, 0.40, 0.40),
    (1.70, 2.50, 2.20, 2.50),
    (1.70, 2.50, 1.70, 3.20),
)


def _seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    vx, vy = x2 - x1, y2 - y1
    l2 = vx * vx + vy * vy
    t = 0.0 if l2 < 1e-9 else max(0.0, min(1.0, ((px - x1) * vx + (py - y1) * vy) / l2))
    return math.hypot(px - (x1 + t * vx), py - (y1 + t * vy))


def _build_seg_map(h: int, w: int, res: float, segs: tuple, inside_fn) -> dict:
    occ = np.zeros((h, w), dtype=bool)
    free = np.ones((h, w), dtype=bool)
    dist = np.full((h, w), 3.0, dtype=np.float32)
    for r_i in range(h):
        wy = (h - 1 - r_i) * res
        for c_i in range(w):
            _fill_map_cell(occ, free, dist, r_i, c_i, c_i * res, wy, segs, inside_fn)
    return {"dist_map": dist, "free": free, "occ": occ, "res": res, "ox": 0.0, "oy": 0.0, "h": h, "w": w}


def _fill_map_cell(occ, free, dist, r_i: int, c_i: int, wx: float, wy: float, segs: tuple, inside_fn):
    d_m = min(_seg_dist(wx, wy, *sg) for sg in segs)
    dist[r_i, c_i] = d_m
    if d_m < 0.035:
        occ[r_i, c_i] = True
        free[r_i, c_i] = False
    elif not inside_fn(wx, wy):
        free[r_i, c_i] = False


def _in_asym_room(wx: float, wy: float) -> bool:
    return (0.40 < wx < 5.20 and 0.40 < wy < 3.10) or (0.40 < wx < 3.40 and 0.40 < wy < 4.90)


def _in_square_room(wx: float, wy: float) -> bool:
    return 0.5 < wx < 4.5 and 0.5 < wy < 4.5


def _build_asym_room_map() -> dict:
    return _build_seg_map(120, 120, 0.05, _ASYM_ROOM_SEGS, _in_asym_room)


def _build_symmetric_square_map() -> tuple:
    segs = ((0.5, 0.5, 4.5, 0.5), (4.5, 0.5, 4.5, 4.5), (4.5, 4.5, 0.5, 4.5), (0.5, 4.5, 0.5, 0.5))
    return _build_seg_map(100, 100, 0.05, segs, _in_square_room), segs


def _seg_ray_t(tx: float, ty: float, dx: float, dy: float, seg):
    x1, y1, x2, y2 = seg
    sx, sy = x2 - x1, y2 - y1
    den = dx * sy - dy * sx
    if abs(den) < 1e-8:
        return None
    qpx, qpy = x1 - tx, y1 - ty
    t, u = (qpx * sy - qpy * sx) / den, (qpx * dy - qpy * dx) / den
    return t if t >= 0.16 and 0.0 <= u <= 1.0 else None


def _ray_hit_dist(tx: float, ty: float, dx: float, dy: float, segs) -> float:
    hits = [t for seg in segs if (t := _seg_ray_t(tx, ty, dx, dy, seg)) is not None]
    return min([5.0, *hits])


def _raycast_segments(rx: float, ry: float, rth: float, segs, lx: float = -0.0929, ly: float = -0.0007) -> list:
    tx = rx + math.cos(rth) * lx - math.sin(rth) * ly
    ty = ry + math.sin(rth) * lx + math.cos(rth) * ly
    rng = [float("inf")] * 360
    for deg in range(0, 360, 3):
        a = rth + math.radians(deg)
        best_t = _ray_hit_dist(tx, ty, math.cos(a), math.sin(a), segs)
        if best_t <= 4.95:
            rng[deg] = best_t
    return rng


def _add_wedge_occlusion(scan: list, width_deg: int) -> list:
    out = list(scan)
    for d in range(0, width_deg):
        if out[d] > 0.75:
            out[d] = 0.60 + 0.10 * ((d % 5) / 4.0)
    return out


class LocalizationAndDriftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.smap = _build_asym_room_map()
        cls.tx, cls.ty, cls.tyaw = 2.60, 1.65, 0.25
        cls.scan = _raycast_segments(cls.tx, cls.ty, cls.tyaw, _ASYM_ROOM_SEGS)

    def test_chamfer_tier2_recovers_beyond_tier1_box(self):
        res = cordysweeps_driver.CordySweepsDriver._chamfer_track_step(
            self.smap, self.scan, self.tx - 0.30, self.ty - 0.12, self.tyaw - math.radians(18.0),
            allow_wide=True, allow_full_yaw=False,
        )
        self.assertTrue(res.get("accept"))
        self.assertEqual(res.get("tier"), 2)
        self.assertLess(math.hypot(res["best_x"] - self.tx, res["best_y"] - self.ty), 0.08)

    def _inject_clutter(self, scan: list) -> list:
        cluttered = list(scan)
        hit_degs = [d for d in range(0, 360, 3) if cluttered[d] < 4.5]
        for deg in hit_degs[4::5]:
            cluttered[deg] = max(0.35, cluttered[deg] - 0.45)
        return cluttered

    def test_chamfer_tier2_tolerates_unmodeled_clutter(self):
        cluttered = self._inject_clutter(self.scan)
        res = cordysweeps_driver.CordySweepsDriver._chamfer_track_step(
            self.smap, cluttered, self.tx - 0.35, self.ty + 0.25, self.tyaw - math.radians(22.0),
            allow_wide=True, allow_full_yaw=False,
        )
        self.assertTrue(res.get("accept"))
        self.assertEqual(res.get("tier"), 2)
        self.assertLess(math.hypot(res["best_x"] - self.tx, res["best_y"] - self.ty), 0.12)

    def test_chamfer_tier3_accepts_asymmetric_and_rejects_symmetric_square(self):
        res_ok = cordysweeps_driver.CordySweepsDriver._chamfer_track_step(
            self.smap, self.scan, self.tx - 1.10, self.ty + 0.40,
            cordysweeps_driver.wrap_angle(self.tyaw + math.radians(135.0)),
            allow_wide=True, allow_full_yaw=True,
        )
        self.assertTrue(res_ok.get("accept"))
        self.assertEqual(res_ok.get("tier"), 3)
        self.assertLess(math.hypot(res_ok["best_x"] - self.tx, res_ok["best_y"] - self.ty), 0.12)

        sq_map, sq_segs = _build_symmetric_square_map()
        sq_scan = _raycast_segments(2.50, 2.50, 0.0, sq_segs, lx=0.0, ly=0.0)
        res_sym = cordysweeps_driver.CordySweepsDriver._chamfer_track_step(
            sq_map, sq_scan, 1.90, 2.50, math.radians(90.0),
            allow_wide=False, allow_full_yaw=True, laser_x=0.0, laser_y=0.0,
        )
        self.assertIs(res_sym.get("accept"), False)

    def test_chamfer_tier4_global_fallback_recovers_large_slip(self):
        res = cordysweeps_driver.CordySweepsDriver._chamfer_track_step(
            self.smap, self.scan, 1.50, 4.10,
            cordysweeps_driver.wrap_angle(self.tyaw + math.radians(160.0)),
            allow_wide=True, allow_full_yaw=True, allow_global=True,
        )
        self.assertTrue(res.get("accept"))
        self.assertEqual(res.get("tier"), 4)
        self.assertLess(math.hypot(res["best_x"] - self.tx, res["best_y"] - self.ty), 0.12)

    def test_large_unmapped_obstacle_wedge_keeps_tier1_lock_and_recovers_slip(self):
        tree_scan = _add_wedge_occlusion(self.scan, 145)
        pts = cordysweeps_driver.CordySweepsDriver._extract_chamfer_pts(tree_scan, step=3)
        raw_err, trim_err, inl = cordysweeps_driver.CordySweepsDriver._chamfer_eval_stats(self.smap, pts[0], pts[1], self.tx, self.ty, self.tyaw)
        self.assertGreater(raw_err, 0.14)
        self.assertLess(trim_err, 0.05)
        self.assertGreaterEqual(inl, 0.55)
        hold = cordysweeps_driver.CordySweepsDriver._chamfer_track_step(
            self.smap, tree_scan, self.tx + 0.04, self.ty - 0.03, self.tyaw + math.radians(3.0),
            allow_wide=True, allow_full_yaw=True, allow_global=True,
        )
        self.assertEqual(hold.get("tier"), 1)
        self.assertLess(math.hypot(hold["best_x"] - self.tx, hold["best_y"] - self.ty), 0.08)
        self.assertLess(abs(math.degrees(cordysweeps_driver.wrap_angle(hold["best_yaw"] - self.tyaw))), 6.0)

        smaller_tree = _add_wedge_occlusion(self.scan, 75)
        slip = cordysweeps_driver.CordySweepsDriver._chamfer_track_step(
            self.smap, smaller_tree, self.tx - 0.40, self.ty + 0.15, self.tyaw - math.radians(25.0),
            allow_wide=True, allow_full_yaw=True, allow_global=True,
        )
        self.assertTrue(slip.get("accept"))
        self.assertLess(math.hypot(slip["best_x"] - self.tx, slip["best_y"] - self.ty), 0.15)

    def test_stale_scan_odom_is_ignored_in_auto_relocalize(self):
        drv = make_stub_driver()
        drv._load_static_map = lambda: self.smap
        drv.tf_map_odom = [4.31, 14.33, 0.70]
        drv.amcl_pose = [4.31, 14.33, 0.70]
        drv.last_known_amcl = [4.31, 14.33, 0.70]
        drv._last_scan_odom = (-12.16, 1.15, 3.14)
        drv._last_scan_seq = 5
        drv._last_scan_ts = time.monotonic()
        drv._broadcast_odom_tf = lambda stamp=None: None
        drv._update_amcl_from_tf = lambda: cordysweeps_driver.CordySweepsDriver._update_amcl_from_tf(drv)
        drv._clear_costmaps = lambda: None
        drv._send_line = lambda *a, **kw: True
        drv._wait_fresh_scan = lambda timeout=2.5: True
        drv._match_scan_chamfer = lambda *a, **kw: {
            "ok": True, "accept": True, "tier": 0,
            "best_x": 4.30, "best_y": 14.45, "best_yaw": 0.70,
            "cur_err": 0.40, "best_err": 0.062, "dpos": 12.21, "dyaw_deg": 179.8,
        }
        res = cordysweeps_driver.CordySweepsDriver._auto_relocalize_if_drifted(drv, force_global=True)
        self.assertIs(res.get("reseeded"), True)
        self.assertLess(math.hypot(drv.amcl_pose[0] - 4.30, drv.amcl_pose[1] - 14.45), 0.02)
        self.assertLess(math.hypot(drv.last_known_amcl[0] - 4.30, drv.last_known_amcl[1] - 14.45), 0.02)

    def test_dispatch_frame_drops_telemetry_and_scan_during_handshake(self):
        drv = make_stub_driver()
        drv._engage_handshake_active = True
        drv.valid_rays = 0
        drv._last_scan_seq = 0
        drv._last_scan_odom = None
        drv._dispatch_frame("#T 1000 -12.1600 1.1500 3.1400 0.000 0.000 0 0 0 80.0 0 0 0.00 0 0 999.0")
        drv._dispatch_frame("#S 1000 -12.1600 1.1500 3.1400|0:1000,90:1000,180:1000,270:1000")
        self.assertEqual(drv.odom_x, 0.0)
        self.assertEqual(drv._last_scan_seq, 0)
        self.assertIsNone(drv._last_scan_odom)

    def test_out_of_bounds_amcl_pose_does_not_corrupt_last_known_amcl(self):
        drv = make_stub_driver()
        drv._tf_lock = threading.Lock()
        drv.passive_mapping = False
        drv._static_map = {"origin_x": -2.0, "origin_y": -2.0, "w": 200, "h": 440, "res": 0.05}
        drv.last_known_amcl = [4.31, 14.33, 0.70]
        drv.tf_map_odom = [-7.86, 13.30, -2.44]
        cordysweeps_driver.CordySweepsDriver._update_amcl_from_tf(drv)
        self.assertEqual(drv.amcl_pose, [-7.86, 13.3, -2.44])
        self.assertEqual(drv.last_known_amcl, [4.31, 14.33, 0.70])
        drv.tf_map_odom = [4.30, 14.45, 0.70]
        cordysweeps_driver.CordySweepsDriver._update_amcl_from_tf(drv)
        self.assertEqual(drv.last_known_amcl, [4.3, 14.45, 0.7])

    def test_scan_frame_does_not_overwrite_live_odom(self):
        drv = make_stub_driver()
        drv.odom_x, drv.odom_y, drv.odom_th = 1.25, 2.50, 0.45
        drv._engage_handshake_active = False
        drv._last_scan_seq = 0
        drv._last_scan_ts = 0.0
        drv._last_scan_odom = None
        drv._prev_scan_sig = None
        drv._prev_scan_odom = None
        drv._frozen_scan_streak = 0
        drv.scan_ev = threading.Event()
        drv._publish_scan_msg = lambda ranges, dt: None
        drv._broadcast_odom_tf = lambda stamp=None: None
        drv._update_amcl_from_tf = lambda: None
        drv._dispatch_frame("#S 2000 0.1000 0.2000 1.5000|0:1200,90:1200,180:1200,270:1200")
        self.assertAlmostEqual(drv.odom_x, 1.25, places=4)
        self.assertAlmostEqual(drv.odom_y, 2.50, places=4)
        self.assertAlmostEqual(drv.odom_th, 0.45, places=4)

    def _make_reloc_stub(self, res_dict: dict):
        drv = make_stub_driver()
        drv._load_static_map = lambda: self.smap
        drv.tf_map_odom = [3.87, 18.02, 0.0]
        drv.amcl_pose = [3.87, 18.02, 0.0]
        drv.last_known_amcl = [3.87, 18.02, 0.0]
        drv._last_scan_odom = (0.0, 0.0, 0.0)
        drv._last_scan_seq = 5
        drv._last_scan_ts = time.monotonic()
        drv._broadcast_odom_tf = lambda stamp=None: None
        drv._update_amcl_from_tf = lambda: cordysweeps_driver.CordySweepsDriver._update_amcl_from_tf(drv)
        drv._clear_costmaps = lambda: None
        drv._send_line = lambda *a, **kw: True
        drv._wait_fresh_scan = lambda timeout=2.5: True
        drv._chamfer_track_step = lambda *a, **kw: dict(res_dict)
        return drv

    def test_auto_relocalize_rejects_excessive_non_global_tier2_jump(self):
        drv = self._make_reloc_stub({
            "ok": True, "accept": True, "tier": 2, "dpos": 1.28, "dyaw_deg": -68.0,
            "cur_err": 0.214, "best_err": 0.096, "cur_trim_err": 0.16, "best_trim_err": 0.075,
            "cur_inlier": 0.30, "best_inlier": 0.60, "best_ray_blocked": 0.0,
            "best_x": 3.42, "best_y": 16.82, "best_yaw": -1.19,
        })
        res = cordysweeps_driver.CordySweepsDriver._auto_relocalize_if_drifted(drv, force_global=False)
        self.assertIs(res.get("reseeded"), False)
        self.assertEqual(res.get("reason"), "excessive_jump")
        self.assertEqual(drv.amcl_pose, [3.87, 18.02, 0.0])

    def test_auto_relocalize_allows_moderate_tier2_and_strict_drift_recovery(self):
        from driver.loc_guards import reloc_jump_rejected
        drv = self._make_reloc_stub({
            "ok": True, "accept": True, "tier": 2, "dpos": 0.43, "dyaw_deg": 3.0,
            "cur_err": 0.288, "best_err": 0.044, "cur_trim_err": 0.22, "best_trim_err": 0.032,
            "cur_inlier": 0.20, "best_inlier": 0.72, "best_ray_blocked": 0.02,
            "best_x": 4.05, "best_y": 14.15, "best_yaw": -0.03,
        })
        res = cordysweeps_driver.CordySweepsDriver._auto_relocalize_if_drifted(drv, force_global=False)
        self.assertIs(res.get("reseeded"), True)
        self.assertFalse(reloc_jump_rejected({
            "tier": 2, "dpos": 0.80, "dyaw_deg": 10.0, "best_err": 0.055, "best_trim_err": 0.040,
            "best_inlier": 0.72, "cur_err": 0.25, "cur_trim_err": 0.18, "cur_inlier": 0.30, "best_ray_blocked": 0.05,
        }, force_global=False))

    def test_wide_chamfer_rejects_ray_blocked_jump_even_when_raw_err_low(self):
        pts = cordysweeps_driver.CordySweepsDriver._extract_chamfer_pts(self.scan, step=3)
        orig_fn = cordysweeps_driver.CordySweepsDriver._chamfer_ray_blocked_frac
        calls = []

        def _fake_blk(*a, **kw):
            calls.append(1)
            return 0.32

        cordysweeps_driver.CordySweepsDriver._chamfer_ray_blocked_frac = classmethod(_fake_blk)
        try:
            ok, blk = cordysweeps_driver.CordySweepsDriver._accept_wide_chamfer(
                self.smap, pts[0], pts[1], 1.8, 1.8, 0.0, -0.0929, -0.0007,
                0.24, 0.30, 0.085, 0.050, 0.65, 0.12, 0.80, 12.0,
            )
        finally:
            cordysweeps_driver.CordySweepsDriver._chamfer_ray_blocked_frac = orig_fn
        self.assertEqual(len(calls), 1)
        self.assertFalse(ok)
        self.assertGreater(blk, 0.18)

    def test_start_goal_unhandled_exception_aborts_cleanly(self):
        from action_msgs.msg import GoalStatus
        drv = cordysweeps_driver.CordySweepsDriver.__new__(cordysweeps_driver.CordySweepsDriver)
        drv.engaged, drv.auto_mode, drv.sock = True, True, object()
        drv.goal_lock = threading.Lock()
        drv.goal_cancel_ev = threading.Event()
        drv.goal_thread, drv.active_nav_path = None, [(1.0, 1.0)]
        sent, notified = [], []
        drv._send_line = lambda line: sent.append(line)
        drv._notify_motion = lambda: notified.append(1)
        drv.get_logger = lambda: cordysweeps_driver.logging.getLogger("test_path_err") if hasattr(cordysweeps_driver, "logging") else type("L", (), {"error": lambda *a, **k: None})()

        def _boom(*a, **kw):
            raise RuntimeError("simulated crash")

        drv.execute_path_goal = _boom
        res = drv.start_goal(1.0, 2.0, goal_id="g_boom")
        self.assertTrue(res["success"])
        drv.goal_thread.join(timeout=3.0)
        self.assertEqual(drv.nav_state, f"done:{GoalStatus.STATUS_ABORTED}")
        self.assertEqual(drv.active_nav_path, [])
        self.assertIn("simulated crash", drv.last_error)
        self.assertIn("#STOP_WHEELS", sent)
        self.assertEqual(notified, [1])


if __name__ == "__main__":
    unittest.main()
