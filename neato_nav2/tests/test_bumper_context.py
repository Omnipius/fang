#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for bumper-tap wall localization nudge and known-furniture-leg shift handling."""

import logging
import math
import os
import shutil
import sys
import tempfile
import threading
import types
import unittest

import numpy as np
from PIL import Image

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from driver.bumper_context import (
    compute_wall_nudge_candidate,
    expand_leg_stamp_points,
    filter_clearable_old_corners,
    fit_rigid_furniture_pose,
    lidar_hits_near_point,
    nearest_wall_info,
    ray_clears_point,
)
from driver.bumper_recovery import BumperRecoveryMixin
from driver.live_env_scan import LiveEnvScanMixin
from driver.live_env_store import LiveEnvStoreMixin
from grid_ops import distance_transform_m


def _simulate_leg_scan(rx: float, ry: float, rth: float, legs: list, default_r: float = 2.5, cone_deg: int = 1) -> list:
    ranges = [default_r] * 360
    for lx, ly in legs:
        d = math.hypot(lx - rx, ly - ry)
        ang = int(round(math.degrees(math.atan2(ly - ry, lx - rx) - rth)))
        for off in range(-cone_deg, cone_deg + 1):
            idx = (ang + off) % 360
            ranges[idx] = min(ranges[idx], d)
    return ranges


def _rigid_transform(corners: list, dx: float, dy: float, deg: float) -> list:
    cx = sum(p[0] for p in corners) / len(corners)
    cy = sum(p[1] for p in corners) / len(corners)
    th = math.radians(deg)
    ca, sa = math.cos(th), math.sin(th)
    return [(cx + dx + ca * (x - cx) - sa * (y - cy), cy + dy + sa * (x - cx) + ca * (y - cy)) for x, y in corners]


def _side_lengths(corners: list) -> list:
    n = len(corners)
    return [math.hypot(corners[(i + 1) % n][0] - corners[i][0], corners[(i + 1) % n][1] - corners[i][1]) for i in range(n)]


def _make_smap(td: str, h: int = 100, w: int = 100, res: float = 0.02, leg_rc=None):
    nav = np.full((h, w), 254, dtype=np.uint8)
    nav[:2, :] = nav[-2:, :] = nav[:, :2] = nav[:, -2:] = 0
    disp = nav.copy()
    if leg_rc is not None:
        disp[leg_rc[0], leg_rc[1]] = 0
    map_pgm = os.path.join(td, "map.pgm")
    disp_pgm = os.path.join(td, "map_display.pgm")
    Image.fromarray(nav, mode="L").save(map_pgm, format="PPM")
    Image.fromarray(disp, mode="L").save(disp_pgm, format="PPM")
    occ = nav < 100
    return {
        "arr": nav, "pgm_path": map_pgm, "occ": occ, "free": nav >= 230,
        "dist_map": distance_transform_m(occ, res, d_cap=1.5),
        "res": res, "ox": 0.0, "oy": 0.0, "h": h, "w": w,
    }


class _StubBumperDriver(BumperRecoveryMixin):
    def __init__(self, smap: dict, pose=(1.0, 1.0, 0.0)):
        self._smap = smap
        self.map_pgm_path = smap["pgm_path"]
        self.amcl_pose = list(pose)
        self.kinematics = {"turret_to_front_m": 0.2454, "d_half_w": 0.168}
        self.motion_profile = "clean"
        self.last_bump_event_mask = 2
        self.last_ranges = [2.5] * 360
        self._last_chamfer_inlier = 0.85
        self._session_overhang_obs = []
        self._recent_tap_log = []
        self._sensor_features = []
        self._stamped = []
        self._cleared_legs = []
        self._pose_updates = []
        self._env_lock = threading.Lock()
        self._log = logging.getLogger("test_bumper_ctx")

    def get_logger(self):
        return self._log

    def _load_static_map(self):
        return self._smap

    def _load_lidar_map(self):
        return self._smap

    def _laser_offset(self):
        return (0.0, 0.0)

    def _bumper_contact_points(self, mask: int):
        rx, ry, rth = self.amcl_pose
        return [(rx + 0.18 * math.cos(rth), ry + 0.18 * math.sin(rth))]

    def _set_map_pose(self, x, y, yaw, **kw):
        self.amcl_pose = [x, y, yaw]
        self._pose_updates.append((x, y, yaw))

    def _stamp_live_env_obstacle(self, pts):
        self._stamped.extend(pts)

    def _clear_ephemeral_moved_legs(self, leg_xys):
        self._cleared_legs.extend(leg_xys)

    def _extract_chamfer_pts(self, ranges, laser_x=0.0, laser_y=0.0):
        return np.zeros(20), np.zeros(20)

    def _chamfer_eval_stats(self, smap, rel_x, rel_y, x, y, yaw):
        return (0.030, 0.025, 0.80)


class BumperContextTests(unittest.TestCase):
    def test_wall_tap_triggers_lidar_validated_pose_nudge_and_skips_overhang(self):
        td = tempfile.mkdtemp(prefix="bctx_wall_")
        try:
            smap = _make_smap(td)
            # East wall is at col 98 (x=1.96). Place robot so contact (x+0.18=1.93) is 3 cm west of wall.
            drv = _StubBumperDriver(smap, pose=(1.75, 1.00, 0.0))
            wd, wvec = drv._contact_wall_info(2, smap)
            self.assertAlmostEqual(wd, 0.03, delta=0.015)
            self.assertTrue(drv._try_wall_bumper_pose_nudge(smap, wvec, wd))
            self.assertEqual(len(drv._pose_updates), 1)
            self.assertGreater(drv.amcl_pose[0], 1.76)

            ctx = {"loc_fixed_on_tap": True, "near_wall": True, "furniture_shifted": False, "lidar_overshot": True, "on_mapped_wall": False, "front_min": 0.9, "t_front": 0.25}
            drv._maybe_record_overhang_obs(ctx, 1.93, 1.00)
            self.assertEqual(drv._session_overhang_obs, [])

            # Even without loc_fixed, near_wall alone suppresses fake bumper_overhang.
            ctx2 = {**ctx, "loc_fixed_on_tap": False}
            drv._maybe_record_overhang_obs(ctx2, 1.93, 1.00)
            self.assertEqual(drv._session_overhang_obs, [])
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_leg_tap_after_localization_fix_skips_overhang_and_shift(self):
        td = tempfile.mkdtemp(prefix="bctx_locfix_")
        try:
            smap = _make_smap(td, leg_rc=(50, 59))  # leg at (1.18, 0.98)
            drv = _StubBumperDriver(smap, pose=(1.00, 0.98, 0.0))
            leg_info, shifted, cleared = drv._classify_leg_context(1.18, 0.98, smap, loc_fixed=True, near_wall=False)
            self.assertFalse(leg_info["near_leg"])
            self.assertFalse(shifted)
            self.assertFalse(cleared)
            ctx = {"loc_fixed_on_tap": True, "near_wall": False, "furniture_shifted": False, "lidar_overshot": True, "on_mapped_wall": False, "front_min": 0.9, "t_front": 0.25}
            drv._maybe_record_overhang_obs(ctx, 1.18, 0.98)
            self.assertEqual(drv._session_overhang_obs, [])
            self.assertEqual(drv._stamped, [])
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_moved_furniture_leg_stamps_ephemeral_obstacle_and_skips_overhang(self):
        td = tempfile.mkdtemp(prefix="bctx_shift_")
        try:
            # Mapped leg at (1.18, 0.98) -> row 50, col 59. Robot at (0.95, 0.98) facing East (0 deg).
            smap = _make_smap(td, leg_rc=(50, 59))
            drv = _StubBumperDriver(smap, pose=(0.95, 0.98, 0.0))
            # Ray at 0 deg passes right through old leg (d=0.23) and hits 1.17 m beyond -> old leg ray-cleared!
            drv.last_ranges[0] = 1.40
            leg_info, shifted, old_cleared = drv._classify_leg_context(1.13, 0.92, smap, loc_fixed=False, near_wall=False)
            self.assertTrue(leg_info["near_leg"])
            self.assertTrue(old_cleared)
            self.assertTrue(shifted)
            drv._apply_furniture_shift(1.13, 0.92, leg_info, old_cleared)
            self.assertEqual(drv._stamped, [(1.13, 0.92)])
            self.assertEqual(len(drv._cleared_legs), 1)
            ctx = {"loc_fixed_on_tap": False, "near_wall": False, "furniture_shifted": True, "lidar_overshot": True, "on_mapped_wall": False, "front_min": 1.4, "t_front": 0.25}
            drv._maybe_record_overhang_obs(ctx, 1.13, 0.92)
            self.assertEqual(drv._session_overhang_obs, [])
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_low_floor_foot_near_leg_still_records_overhang_feature(self):
        td = tempfile.mkdtemp(prefix="bctx_foot_")
        try:
            # Mapped leg post at (1.28, 0.98) -> row 50, col 64 (0.10 m from low foot contact at x=1.18).
            # Robot at (1.00, 0.98) taps low floor foot at (1.18, 0.98) which LIDAR overshoots,
            # while the thin upper post at (1.28, 0.98) blocks a realistic +-3 deg cone (NOT ray-cleared).
            smap = _make_smap(td, leg_rc=(50, 64))
            drv = _StubBumperDriver(smap, pose=(1.00, 0.98, 0.0))
            drv.last_ranges = [2.5] * 360
            for d in range(-3, 4):
                drv.last_ranges[d % 360] = 0.28
            leg_info, shifted, old_cleared = drv._classify_leg_context(1.18, 0.98, smap, loc_fixed=False, near_wall=False)
            self.assertTrue(leg_info["near_leg"])
            self.assertFalse(old_cleared)
            self.assertFalse(shifted)
            ctx = {"loc_fixed_on_tap": False, "near_wall": False, "furniture_shifted": False, "lidar_overshot": True, "on_mapped_wall": False, "front_min": 0.9, "t_front": 0.25}
            drv._maybe_record_overhang_obs(ctx, 1.18, 0.98)
            self.assertEqual(drv._session_overhang_obs, [(1.18, 0.98)])
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_wall_nudge_rejects_stale_odom_and_worse_chamfer(self):
        td = tempfile.mkdtemp(prefix="bctx_reject_")
        try:
            smap = _make_smap(td)
            drv = _StubBumperDriver(smap, pose=(1.75, 1.00, 0.0))
            wd, wvec = drv._contact_wall_info(2, smap)
            # Stale scan_odom rejected.
            drv._last_scan_odom = (5.0, 5.0, 0.0)
            drv._validated_scan_odom = lambda o: None
            self.assertFalse(drv._try_wall_bumper_pose_nudge(smap, wvec, wd))
            self.assertEqual(drv._pose_updates, [])

            # Valid scan_odom, but Chamfer error gets worse (0.030 -> 0.038) -> rejected.
            drv._last_scan_odom = None
            drv._chamfer_eval_stats = lambda sm, rx, ry, x, y, yaw: (0.030 if x < 1.76 else 0.038, 0.025, 0.80)
            self.assertFalse(drv._try_wall_bumper_pose_nudge(smap, wvec, wd))
            self.assertEqual(drv._pose_updates, [])
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_pure_context_helpers_edge_cases(self):
        self.assertIsNone(compute_wall_nudge_candidate(0.0, 0.0, 0.0, None, 0.05))
        self.assertIsNone(compute_wall_nudge_candidate(0.0, 0.0, 0.0, (0.05, 0.0), 0.20))
        self.assertFalse(lidar_hits_near_point(0.0, 0.0, 0.0, 0.0, 0.0, [], 1.0, 0.0))
        self.assertFalse(ray_clears_point(0.0, 0.0, 0.0, 0.0, 0.0, [0.5] * 360, 0.10, 0.0))
        self.assertEqual(nearest_wall_info(5.0, 5.0, None, None), (9.9, None))

    def test_rigid_chair_translation_and_rotation_confirmed_by_other_legs(self):
        td = tempfile.mkdtemp(prefix="bctx_rigid_")
        try:
            smap = _make_smap(td, h=150, w=150, res=0.02)
            # 0.41 x 0.44 m dining chair centered around (1.50, 1.50)
            old_chair = [(1.295, 1.28), (1.705, 1.28), (1.705, 1.72), (1.295, 1.72)]
            new_chair = _rigid_transform(old_chair, dx=0.12, dy=-0.05, deg=15.0)
            outlines = [{"kind": "rect4", "corners": [list(p) for p in old_chair]}]
            rx, ry, rth = 0.90, 1.20, 0.0
            ranges = _simulate_leg_scan(rx, ry, rth, new_chair, default_r=3.0, cone_deg=1)
            tap_x, tap_y = new_chair[0]

            class _FullLiveStub(_StubBumperDriver, LiveEnvScanMixin, LiveEnvStoreMixin):
                def _env_paths(self):
                    return (os.path.join(td, "live.yaml"), os.path.join(td, "map_live_plan.pgm"))

                def _env_yaml_path(self):
                    return os.path.join(td, "live.yaml")

                def _compute_live_env_masks(self, free):
                    return (self._env_log_odds >= 2.2) & free, self._env_log_odds <= -2.0

                def _sync_nav2_live_map_async(self, path, force=False):
                    pass

            drv = _FullLiveStub(smap, pose=(rx, ry, rth))
            drv.last_ranges = ranges
            drv._known_legs_cache_key = (smap["pgm_path"], 0.0, 0.0)
            drv._known_legs_cache = (np.array(old_chair, dtype=np.float64), outlines)
            drv._get_known_legs_and_outlines = lambda sm: drv._known_legs_cache
            drv._env_log_odds = np.zeros((150, 150), dtype=np.float32)
            drv._env_leg_cleared_mask = np.zeros((150, 150), dtype=bool)
            drv._env_bumper_pinned = np.zeros((150, 150), dtype=bool)
            drv._env_structural_mask = smap["occ"]
            drv._env_added_mask = np.zeros((150, 150), dtype=bool)
            drv._env_cleared_mask = np.zeros((150, 150), dtype=bool)
            drv._ensure_live_env_grid = lambda sm: True

            leg_info, shifted, old_cleared = drv._classify_leg_context(tap_x, tap_y, smap, loc_fixed=False, near_wall=False)
            self.assertTrue(shifted)
            rf = leg_info["rigid_fit"]
            self.assertIsNotNone(rf)
            self.assertGreaterEqual(rf["other_hits"], 2)
            old_sides = _side_lengths(old_chair)
            new_sides = _side_lengths(rf["new_corners"])
            for os_, ns_ in zip(old_sides, new_sides):
                self.assertAlmostEqual(ns_, os_, places=6)
            for exp, got in zip(new_chair, rf["new_corners"]):
                self.assertLessEqual(math.hypot(exp[0] - got[0], exp[1] - got[1]), 0.03)

            drv._apply_furniture_shift(tap_x, tap_y, leg_info, old_cleared)
            # Old legs > 6 cm from every new corner are marked cleared (255); any overlapping old leg stays protected.
            live_arr = np.array(Image.open(os.path.join(td, "map_live_plan.pgm")).convert("L"))
            for ox, oy in old_chair:
                rr, cc = 149 - int(round(oy / 0.02)), int(round(ox / 0.02))
                min_new_d = min(math.hypot(ox - nx, oy - ny) for nx, ny in rf["new_corners"])
                if min_new_d > 0.06:
                    self.assertTrue(drv._env_leg_cleared_mask[rr, cc])
                    self.assertEqual(int(live_arr[rr, cc]), 255)
                else:
                    self.assertFalse(drv._env_leg_cleared_mask[rr, cc])
            # All 4 new legs stamped as occupied (0) in map_live_plan.pgm.
            for nx, ny in rf["new_corners"]:
                rr, cc = 149 - int(round(ny / 0.02)), int(round(nx / 0.02))
                self.assertEqual(int(live_arr[rr, cc]), 0)
            # Session outline cache updated in memory.
            _, updated_outlines = drv._known_legs_cache
            for exp, got in zip(rf["new_corners"], updated_outlines[0]["corners"]):
                self.assertAlmostEqual(exp[0], got[0], places=6)
                self.assertAlmostEqual(exp[1], got[1], places=6)
            # No bumper_overhang recorded.
            ctx = {"loc_fixed_on_tap": False, "near_wall": False, "furniture_shifted": True, "lidar_overshot": True, "on_mapped_wall": False, "front_min": 0.9, "t_front": 0.25}
            drv._maybe_record_overhang_obs(ctx, tap_x, tap_y)
            self.assertEqual(drv._session_overhang_obs, [])
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_rigid_fit_rejects_unmoved_chair_wrong_shape_and_ray_cleared_leg(self):
        td = tempfile.mkdtemp(prefix="bctx_rigid_rej_")
        try:
            smap = _make_smap(td, h=150, w=150, res=0.02)
            old_chair = [(1.295, 1.28), (1.705, 1.28), (1.705, 1.72), (1.295, 1.72)]
            outlines = [{"kind": "rect4", "corners": [list(p) for p in old_chair]}]
            rx, ry, rth = 0.90, 1.20, 0.0
            # (a) Unmoved chair.
            r_unmoved = _simulate_leg_scan(rx, ry, rth, old_chair, default_r=3.0, cone_deg=1)
            self.assertIsNone(fit_rigid_furniture_pose(old_chair[0][0], old_chair[0][1], outlines, rx, ry, rth, 0.0, 0.0, r_unmoved, smap["dist_map"], smap))
            # (b) Random clutter not matching chair dimensions.
            new_chair = _rigid_transform(old_chair, dx=0.12, dy=-0.05, deg=15.0)
            clutter = [(1.55, 1.05), (2.10, 1.95), (1.10, 2.10)]
            r_clutter = _simulate_leg_scan(rx, ry, rth, clutter, default_r=3.0, cone_deg=1)
            self.assertIsNone(fit_rigid_furniture_pose(new_chair[0][0], new_chair[0][1], outlines, rx, ry, rth, 0.0, 0.0, r_clutter, smap["dist_map"], smap))
            # (c) One predicted leg (index 2) is ray-cleared (absent from LIDAR scan).
            r_missing = _simulate_leg_scan(rx, ry, rth, [new_chair[0], new_chair[1], new_chair[3]], default_r=3.0, cone_deg=1)
            self.assertIsNone(fit_rigid_furniture_pose(new_chair[0][0], new_chair[0][1], outlines, rx, ry, rth, 0.0, 0.0, r_missing, smap["dist_map"], smap))
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_rigid_fit_distinguishes_chair_under_table_and_preserves_table_legs(self):
        td = tempfile.mkdtemp(prefix="bctx_table_")
        try:
            smap = _make_smap(td, h=180, w=180, res=0.02)
            # Dining table surrounding a chair; chair shifts while table stays completely still.
            table = [(1.10, 1.10), (2.30, 1.10), (2.30, 1.80), (1.10, 1.80)]
            chair = [(1.25, 1.24), (1.66, 1.24), (1.66, 1.68), (1.25, 1.68)]
            moved_chair = _rigid_transform(chair, dx=-0.08, dy=0.10, deg=-18.0)
            outlines = [
                {"kind": "rect4", "corners": [list(p) for p in table]},
                {"kind": "rect4", "corners": [list(p) for p in chair]},
            ]
            rx, ry, rth = 0.70, 1.45, 0.0
            ranges = _simulate_leg_scan(rx, ry, rth, table + moved_chair, default_r=3.5, cone_deg=1)
            rf = fit_rigid_furniture_pose(moved_chair[0][0], moved_chair[0][1], outlines, rx, ry, rth, 0.0, 0.0, ranges, smap["dist_map"], smap)
            self.assertIsNotNone(rf)
            self.assertEqual(rf["outline_idx"], 1)
            # Even if an old chair corner sits close to a table leg, filter_clearable_old_corners preserves table legs.
            near_tbl = list(rf["old_corners"]) + [(table[0][0] + 0.03, table[0][1] + 0.02)]
            clearable = filter_clearable_old_corners(near_tbl, rf["new_corners"], outlines, 1, smap["dist_map"], smap)
            for tleg in table:
                for cx, cy in clearable:
                    self.assertGreater(math.hypot(cx - tleg[0], cy - tleg[1]), 0.07)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_shifted_leg_updates_live_map_even_on_first_lidar_visible_tap(self):
        td = tempfile.mkdtemp(prefix="bctx_gate_")
        try:
            smap = _make_smap(td, leg_rc=(50, 59))  # leg at (1.18, 0.98)
            drv = _StubBumperDriver(smap, pose=(0.95, 0.98, 0.0))
            drv.last_ranges[0] = 1.40  # old leg ray-cleared
            ctx = {
                "bmask": 2, "is_snag": False, "front_min": 0.25, "t_front": 0.2454,
                "consec": 1, "on_mapped_wall": False, "x": 1.00, "y": 0.98,
                "lidar_overshot": False, "loc_fixed_on_tap": False, "near_wall": False,
                "furniture_shifted": True, "old_leg_cleared": True,
                "leg_info": {"near_leg": True, "leg_dist_m": 0.08, "leg_xy": (1.18, 0.98), "outline_kind": None, "rigid_fit": None},
            }
            self.assertFalse(drv._tap_qualifies_for_confirm(ctx))
            drv._update_tap_confirmation(ctx)
            self.assertEqual(len(drv._stamped), 1)
            self.assertEqual(len(drv._cleared_legs), 1)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_leg_context_rejects_snag_stale_scan_and_inside_robot_stamp(self):
        td = tempfile.mkdtemp(prefix="bctx_guards_")
        try:
            smap = _make_smap(td, leg_rc=(50, 59))
            drv = _StubBumperDriver(smap, pose=(0.95, 0.98, 0.0))
            drv.last_ranges[0] = 1.40
            # Snag short-circuits before leg classification.
            li, sh, cl = drv._classify_leg_context(1.13, 0.92, smap, loc_fixed=False, near_wall=False, is_snag=True)
            self.assertFalse(li["near_leg"] or sh or cl)
            # Stale scan short-circuits before leg classification.
            drv._scan_too_stale_for_reloc = lambda _g: True
            li, sh, cl = drv._classify_leg_context(1.13, 0.92, smap, loc_fixed=False, near_wall=False, is_snag=False)
            self.assertFalse(li["near_leg"] or sh or cl)
            # Stamp expansion excludes points inside robot footprint (< 0.16 m).
            pts = expand_leg_stamp_points([(1.05, 1.00), (1.40, 1.00)], 0.02, 1.00, 1.00)
            self.assertTrue(all(math.hypot(px - 1.00, py - 1.00) >= 0.16 for px, py in pts))
            self.assertTrue(len(pts) == 5)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_seed_sensor_features_does_not_pin_prior_bumper_overhangs_to_live_env(self):
        import json

        class _EnvStub(LiveEnvStoreMixin, LiveEnvScanMixin):
            def __init__(self, pgm_path: str):
                self.map_pgm_path = pgm_path
                self._env_lock = threading.Lock()
                self._env_log_odds = None
                self._confirmed_obstacles = []
                self._recent_tap_log = []
                self._live_env_version = 0

        td = tempfile.mkdtemp(prefix="bctx_noseed_")
        try:
            smap = _make_smap(td)
            sf_path = os.path.join(td, "sensor_features.json")
            with open(sf_path, "w", encoding="utf-8") as fh:
                json.dump([{"id": "ovh_1", "kind": "bumper_overhang", "x": 1.0, "y": 1.0, "hits": 5, "runs_seen": 2}], fh)
            env = _EnvStub(smap["pgm_path"])
            self.assertTrue(env._ensure_live_env_grid(smap))
            self.assertFalse(np.any(env._env_bumper_pinned))
            self.assertEqual(env._confirmed_obstacles, [])
            self.assertEqual(env._live_env_added_cells, 0)
            self.assertEqual(len(env._sensor_features), 1)
            # _reset_live_env clears runtime bumper confirmations and tap log.
            env._confirmed_obstacles = [(1.0, 1.0, 1.0)]
            env._recent_tap_log = [(1.0, 1.0, 1.0, True)]
            env._reset_live_env()
            self.assertEqual(env._confirmed_obstacles, [])
            self.assertEqual(env._recent_tap_log, [])
        finally:
            shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
