# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for bumper tap classification, differential contacts, and obstacle stamping."""

import math
import os
import tempfile
import time
import types
import unittest

import numpy as np

from driver_fixtures import FakeClock, make_behavior_driver
from ros_stubs import install_ros_stubs

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
install_ros_stubs()
import vacra_driver  # noqa: E402


def _first_sent_val(lines: list, prefix: str, parse_fn):
    vals = [parse_fn(s.split()[1]) for s in lines if s.startswith(prefix)]
    return vals[0] if vals else 0


def _measure_bumper_reaction(mask: int, lead_bit: int = 0, diff_ms=None) -> tuple:
    d = make_behavior_driver()
    d.amcl_pose = [0.50, 0.50, 0.0]
    d.last_bump_event_mask, d.last_bump_lead_bit, d.last_bump_diff_ms = mask, lead_bit, diff_ms
    with FakeClock():
        d._handle_bumper_tap(2.20, 0.50, 0.0, (0.50, 0.50), True, 1, False, lambda: False)
    mv = _first_sent_val(d._sent_lines, "#MOVE -", lambda s: abs(int(s)))
    rt = float(_first_sent_val(d._sent_lines, "#ROTATE_REL", lambda s: abs(math.degrees(float(s)))))
    headon = any("BUMPER_HEADON" in m for _, m in d._logger.msgs)
    return (mv, rt, headon)


class BumperAndObstacleStampingTests(unittest.TestCase):
    def test_gentle_first_tap_low_obstacle_reaction(self):
        drv = make_behavior_driver()
        drv.last_bump_event_mask = 2
        drv._handle_bumper_tap(2.20, 0.50, 0.0, (0.50, 0.50), True, 1, False, lambda: False)
        self.assertTrue(any(s.startswith("#MOVE -30") for s in drv._sent_lines), drv._sent_lines)
        rot_degs = [math.degrees(float(s.split()[1])) for s in drv._sent_lines if s.startswith("#ROTATE_REL")]
        self.assertTrue(rot_degs and -12.1 <= rot_degs[0] <= -7.9, rot_degs)
        self.assertAlmostEqual(drv._edge_hold_next_m, 0.22, places=4)

    def test_confirmed_obstacle_stamp_marks_single_cell_preserving_narrow_lane(self):
        drv = make_behavior_driver()
        smap = {
            "h": 20, "w": 20, "res": 0.05, "ox": 0.0, "oy": 0.0,
            "occ": np.zeros((20, 20), dtype=bool),
            "free": np.ones((20, 20), dtype=bool),
        }
        drv._load_static_map = lambda: smap
        drv._ensure_live_env_grid = lambda s: True
        drv._env_structural_mask = np.zeros((20, 20), dtype=bool)
        drv._env_log_odds = np.zeros((20, 20), dtype=np.float32)
        drv._env_added_mask = np.zeros((20, 20), dtype=bool)
        drv._live_env_version = 0
        persisted, synced = [], []
        with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False) as tf:
            yml_path = tf.name
        try:
            drv._env_yaml_path = lambda: yml_path
            drv._persist_live_env_unlocked = lambda s: persisted.append(True)
            drv._sync_nav2_live_map_async = lambda p, force=False: synced.append((p, force))
            drv._stamp_confirmed_obstacle_to_live_env([(0.50, 0.50)])
        finally:
            if os.path.exists(yml_path):
                os.remove(yml_path)
        self.assertEqual(drv._live_env_added_cells, 1)
        self.assertEqual(int(np.sum(drv._env_added_mask)), 1)
        col, row = int(round(0.50 / 0.05)), 19 - int(round(0.50 / 0.05))
        self.assertTrue(bool(drv._env_added_mask[row, col]))
        self.assertFalse(bool(drv._env_added_mask[row, col + 1]))
        self.assertFalse(bool(drv._env_added_mask[row, col - 1]))
        self.assertEqual(len(persisted), 1)
        self.assertEqual(synced, [(yml_path, True)])

    def test_costmap_inflation_allows_tight_obstacle_hugging(self):
        with open(os.path.join(APP_DIR, "nav2_params.yaml"), encoding="utf-8") as fh:
            txt = fh.read()
        inf_r, cost_s = None, None
        for line in txt.splitlines():
            s = line.strip()
            if s.startswith("inflation_radius:"):
                inf_r = float(s.split(":", 1)[1].strip())
            elif s.startswith("cost_scaling_factor:"):
                cost_s = float(s.split(":", 1)[1].strip())
        self.assertIsNotNone(inf_r)
        self.assertIsNotNone(cost_s)
        self.assertLessEqual(inf_r, 0.20)
        self.assertGreaterEqual(cost_s, 20.0)
        self.assertIn("0.1525", txt)

    def test_confirmed_bumper_cloud_publishes_single_point_without_cross_bloat(self):
        orig_pc, orig_pf = vacra_driver.PointCloud2, vacra_driver.PointField
        published = []
        vacra_driver.PointCloud2 = lambda: types.SimpleNamespace(
            header=types.SimpleNamespace(stamp=None, frame_id=""),
            height=0, width=0, fields=[], is_bigendian=False,
            point_step=0, row_step=0, is_dense=False, data=b"",
        )
        vacra_driver.PointField = type("_PF", (), {"FLOAT32": 7, "__init__": lambda self, **k: self.__dict__.update(k)})
        drv = make_behavior_driver()
        drv._bumper_hits = [(time.monotonic(), 1.0, 2.0)]
        drv._confirmed_obstacles = [(time.monotonic(), 3.0, 4.0)]
        drv.get_clock = lambda: types.SimpleNamespace(now=lambda: types.SimpleNamespace(to_msg=lambda: None))
        drv.pub_bumper_cloud = types.SimpleNamespace(publish=lambda msg: published.append(msg))
        try:
            drv._publish_bumper_cloud()
        finally:
            vacra_driver.PointCloud2, vacra_driver.PointField = orig_pc, orig_pf
        self.assertEqual(len(published), 1)
        self.assertEqual(published[0].width, 2)
        self.assertEqual(published[0].row_step, 24)

    def test_edge_escape_stays_compact_near_obstacles(self):
        drv = make_behavior_driver()
        drv.last_ranges = [1.5] * 360
        drv.last_bump_event_mask = 2
        drv._front_corner_tight = lambda r=0.245: False
        vacra_driver.VacRaDriver._escape_open_space(drv, prefer_back=False)
        moves = [s for s in drv._sent_lines if s.startswith("#MOVE ")]
        self.assertTrue(moves, drv._sent_lines)
        self.assertLessEqual(abs(float(moves[0].split()[1])), 120.0, moves)

    @staticmethod
    def _has_confirmed(recorded: list) -> bool:
        return any(c for _, c in recorded)

    def test_mid_segment_close_front_obstacle_confirms_on_second_tap_and_detours(self):
        drv = make_behavior_driver()
        drv.amcl_pose, drv.last_bump_event_mask, drv.last_ranges = [4.10, 19.24, math.pi], 2, [1.5] * 360
        for dg in range(-18, 19):
            drv.last_ranges[dg % 360] = 0.25
        recorded, planned, striped = [], [], []
        drv._record_bumper_obstacle = lambda m, confirmed=False: recorded.append((m, confirmed))
        drv._build_stripe_line_path = lambda *a, **k: (striped.append(True) or [(4.10, 19.24), (3.57, 19.29)])
        drv._plan_with_recovery = lambda *a, **k: (planned.append(True) or [(4.10, 19.24), (4.00, 18.90), (3.57, 19.29)])
        st1, _, _ = drv._handle_bumper_tap(3.57, 19.29, math.pi, (4.31, 19.25), True, 1, False, lambda: False)
        self.assertIsNone(st1)
        self.assertEqual(len(drv._recent_tap_log), 1)
        self.assertFalse(self._has_confirmed(recorded))
        striped.clear()
        st2, pts2, ideal2 = drv._handle_bumper_tap(3.57, 19.29, math.pi, (4.31, 19.25), True, 2, False, lambda: False)
        self.assertIsNone(st2)
        self.assertFalse(ideal2)
        self.assertTrue(self._has_confirmed(recorded), recorded)
        self.assertTrue(planned)
        self.assertEqual((len(striped), len(pts2)), (0, 3))

    def test_third_consecutive_collision_forces_nav2_detour_after_escape(self):
        drv = make_behavior_driver()
        drv.amcl_pose = [4.10, 19.24, math.pi]
        drv.last_bump_event_mask = 2
        drv.last_ranges = [1.5] * 360
        for dg in range(-18, 19):
            drv.last_ranges[dg % 360] = 0.26
        escaped, planned, striped = [], [], []
        drv._escape_open_space = lambda prefer_back=True: escaped.append(prefer_back)
        drv._build_stripe_line_path = lambda *a, **k: (striped.append(True) or [(4.10, 19.24), (3.57, 19.29)])
        drv._plan_with_recovery = lambda *a, **k: (planned.append(True) or [(4.20, 19.24), (4.00, 18.85), (3.57, 19.29)])
        st, pts, ideal = drv._handle_bumper_tap(3.57, 19.29, math.pi, (4.31, 19.25), True, 3, False, lambda: False)
        self.assertIsNone(st)
        self.assertTrue(escaped)
        self.assertFalse(ideal)
        self.assertTrue(planned)
        self.assertEqual(len(striped), 0)
        self.assertEqual(len(pts), 3)

    def test_front_bumper_differential_places_outer_contact_and_scales_avoidance(self):
        drv = make_behavior_driver()
        drv.amcl_pose = [0.0, 0.0, 0.0]
        pts_outer = drv._bumper_contact_points(12)
        self.assertEqual(len(pts_outer), 1)
        self.assertAlmostEqual(pts_outer[0][0], 0.155, places=3)
        self.assertAlmostEqual(pts_outer[0][1], -0.155, places=3)
        pts_single = drv._bumper_contact_points(4)
        self.assertEqual(len(pts_single), 1)
        self.assertAlmostEqual(pts_single[0][0], 0.175, places=3)
        self.assertAlmostEqual(pts_single[0][1], -0.125, places=3)
        pts_lag = drv._bumper_contact_points(6, lead_bit=4, diff_ms=60.0)
        self.assertEqual(len(pts_lag), 1)
        self.assertLess(pts_lag[0][1], -0.06)
        pts_center = drv._bumper_contact_points(6, lead_bit=0, diff_ms=0.0)
        self.assertEqual([round(p[1], 3) for p in pts_center], [-0.071, 0.0, 0.071])
        b_outer, r_outer, h_outer = _measure_bumper_reaction(12)
        b_single, r_single, h_single = _measure_bumper_reaction(4)
        b_lag60, r_lag60, h_lag60 = _measure_bumper_reaction(6, lead_bit=4, diff_ms=60.0)
        b_lag24, r_lag24, h_lag24 = _measure_bumper_reaction(6, lead_bit=4, diff_ms=24.0)
        b_center, _, h_center = _measure_bumper_reaction(6, lead_bit=0, diff_ms=0.0)
        self.assertFalse(any((h_outer, h_single, h_lag60, h_lag24)))
        self.assertTrue(h_center)
        self.assertTrue(b_outer < b_single < b_lag60 < b_lag24 < b_center)
        self.assertTrue(r_outer < r_single < r_lag60 < r_lag24)

    def test_telemetry_tracks_front_bumper_lead_lag_differential(self):
        drv = make_behavior_driver()
        drv.last_bump_lead_bit, drv.last_bump_diff_ms = 0, None
        drv._lfront_onset_ts = drv._rfront_onset_ts = drv._front_clear_ts = drv._last_telem_ts = drv._last_reverse_ts = 0.0
        drv.motion_tracker = types.SimpleNamespace(record_telemetry=lambda *a, **k: None, record_event=lambda *a, **k: None)
        drv._update_amcl_from_tf = lambda: None
        drv.bumpers, drv.lds_hz, drv.ext_pwr, drv.vext_v = {}, 5.0, 0, 0.0
        drv.raw_fuel_pct, drv.fuel_valid, drv.fuel_pct = 0.0, False, 0.0
        drv.vac_rpm = drv.brush_rpm = 0
        drv.wall_sensor_mm = drv.lds_wall_gap_mm = -1.0
        with FakeClock():
            drv._dispatch_frame("#T 1 0.0 0.0 0.0 0.1 0.0 2 0 0 80.0 1 0")
            time.sleep(0.055)
            drv._dispatch_frame("#T 2 0.0 0.0 0.0 0.1 0.0 6 0 0 80.0 1 0")
            drv._dispatch_frame("#E BUMPER 6")
        self.assertEqual(drv.last_bump_lead_bit, 2)
        self.assertIsNotNone(drv.last_bump_diff_ms)
        self.assertGreaterEqual(drv.last_bump_diff_ms, 30.0)
        fb = drv._classify_front_bumper_differential(6)
        self.assertEqual(fb["kind"], "lead_lag_front")
        self.assertFalse(fb["is_center_frontal"])

    def test_stationary_pose_fix_blocks_wheel_drop_and_rejects_huge_tier2_jump(self):
        drv = make_behavior_driver()
        drv._stationary_fix_active = False
        drv.last_ranges = [1.0] * 360
        drv._last_wait_scan_fresh = True
        drv._wait_fresh_scan = lambda *a, **k: None
        drv._load_static_map = lambda: {"h": 10, "w": 10}
        drv._update_live_env_from_scan = lambda *a, **k: False
        drv.wheel_drops = True
        self.assertFalse(vacra_driver.VacRaDriver._stationary_pose_fix(drv, label="post_turn")["ok"])
        drv.wheel_drops = False
        drv.snag_ev.set()
        self.assertFalse(vacra_driver.VacRaDriver._stationary_pose_fix(drv, label="post_turn")["ok"])
        drv.snag_ev.clear()
        drv._chamfer_track_step = lambda *a, **k: {
            "ok": True, "accept": True, "tier": 2, "dpos": 1.085, "dyaw_deg": -71.0,
            "cur_err": 0.184, "best_err": 0.091, "best_x": 2.21, "best_y": 15.46, "best_yaw": -0.21,
        }
        applied = []
        drv._set_map_pose = lambda *a, **k: applied.append(a)
        res_jmp = vacra_driver.VacRaDriver._stationary_pose_fix(drv, label="post_turn")
        self.assertFalse(res_jmp["ok"])
        self.assertEqual(res_jmp["reason"], "excessive_tier2_jump")
        self.assertEqual(applied, [])

    def test_bumper_tap_uses_tier1_only_and_suppresses_stamping_when_drifted(self):
        drv = make_behavior_driver()
        calls = []
        drv._auto_relocalize_if_drifted = lambda **kw: (calls.append(kw), {"reseeded": True})[1]
        self.assertTrue(drv._reloc_or_wall_nudge_on_tap())
        self.assertEqual(calls, [{"force_global": False, "allow_wide": False, "allow_full_yaw": False}])
        drv._high_err_streak = 10
        ctx = {"bmask": 2, "is_snag": False, "front_min": 0.9, "t_front": 0.24, "consec": 4, "on_mapped_wall": False, "x": 1.0, "y": 1.0}
        self.assertFalse(drv._tap_qualifies_for_confirm(ctx))
        self.assertTrue(drv._leg_scan_unavailable(False, False, False, {"h": 10, "w": 10}))

    def test_wall_bumper_pose_nudge_handles_none_chamfer_pts(self):
        drv = make_behavior_driver()
        drv._nudge_ready = lambda _smap: True
        drv._snapshot_nudge_scan = lambda: ([0.0] * 360, (0.0, 0.0, 0.0))
        drv._laser_offset = lambda: (-0.0929, -0.0007)
        drv._extract_chamfer_pts = lambda *a, **kw: None
        self.assertFalse(drv._try_wall_bumper_pose_nudge({"h": 10, "w": 10}, (1.0, 0.0), 0.05))

    def test_protruding_wall_obstacle_confirms_faster_than_flat_wall(self):
        from driver.bumper_recovery_helpers import tap_force_count

        drv = make_behavior_driver()
        drv.motion_profile = "edge"
        protruding = {
            "bmask": 4, "is_snag": False, "front_min": 0.25, "t_front": 0.24,
            "consec": 1, "on_mapped_wall": True, "lidar_overshot": False,
            "bl": {"has_wall": False, "protrusion": True},
        }
        flat_wall = {
            "bmask": 4, "is_snag": False, "front_min": 0.25, "t_front": 0.24,
            "consec": 1, "on_mapped_wall": True, "lidar_overshot": False,
            "bl": {"has_wall": True, "protrusion": False},
        }
        self.assertTrue(tap_force_count(protruding))
        self.assertEqual(drv._tap_recurring_threshold(protruding), 2)
        self.assertFalse(tap_force_count(flat_wall))
        self.assertEqual(drv._tap_recurring_threshold(flat_wall), 5)


if __name__ == "__main__":
    unittest.main()
