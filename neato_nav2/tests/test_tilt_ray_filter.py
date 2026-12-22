# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for per-ray 3D tilt filtering, clear-to-invalid, #DOCK_STEER, and layered map denoising."""

import math
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
APP_DIR = os.path.join(REPO_ROOT, "neato_nav2", "app")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from driver_fixtures import make_stub_driver  # noqa: E402
from ros_stubs import install_ros_stubs  # noqa: E402

install_ros_stubs()
from driver import frame_parser  # noqa: E402

from driver.geom_utils import filter_scan_by_tilt  # noqa: E402
from map_cleaner import clean_occupancy_map_layers  # noqa: E402
from map_layers import IR_CLOSER_LOW, IR_PASSTHROUGH_BARRIER, rebuild_layers_from_clean  # noqa: E402
from web import routes_map  # noqa: E402


class _FakePub:
    def __init__(self):
        self.msgs = []

    def publish(self, msg):
        self.msgs.append(msg)


class _FakeClock:
    class _Now:
        def to_msg(self):
            return None

    def now(self):
        return self._Now()


class TestTiltRayFilterAndMapLayers(unittest.TestCase):
    def test_nose_up_filters_far_front_and_rear_keeps_close_and_lateral(self):
        ranges = [float("inf")] * 360
        ranges[0] = 0.35      # close forward -> still in band [0.02, 0.11]
        ranges[2] = 1.80      # far forward -> > 0.11 m (above clearance)
        ranges[180] = 1.80    # far rear -> < 0.02 m (floor hit)
        ranges[90] = 3.00     # lateral left -> unaffected by pitch
        ranges[270] = 3.00    # lateral right -> unaffected by pitch
        filt, dropped, clr, cnt = filter_scan_by_tilt(ranges, pitch_deg=3.5, roll_deg=0.0)
        self.assertGreaterEqual(cnt, 2)
        self.assertTrue(dropped[2])
        self.assertTrue(dropped[180])
        self.assertFalse(dropped[0])
        self.assertFalse(dropped[90])
        self.assertFalse(dropped[270])
        self.assertTrue(math.isfinite(filt[0]))
        self.assertTrue(math.isinf(filt[2]))
        self.assertTrue(math.isinf(filt[180]))
        self.assertAlmostEqual(filt[90], 3.00, places=2)
        self.assertAlmostEqual(filt[270], 3.00, places=2)
        self.assertTrue(0.30 < clr[2] < 0.65)
        self.assertTrue(0.80 < clr[180] < 1.20)

    def test_nose_down_roll_and_deadband(self):
        ranges = [float("inf")] * 360
        ranges[0] = 1.80
        ranges[90] = 1.80
        ranges[270] = 1.80
        _, dropped_d, _, cnt_d = filter_scan_by_tilt(ranges, pitch_deg=-3.5, roll_deg=0.0)
        self.assertTrue(dropped_d[0])
        self.assertFalse(dropped_d[90])
        self.assertGreaterEqual(cnt_d, 1)

        _, dropped_r, _, cnt_r = filter_scan_by_tilt(ranges, pitch_deg=0.0, roll_deg=3.5)
        self.assertTrue(dropped_r[90])
        self.assertTrue(dropped_r[270])
        self.assertFalse(dropped_r[0])
        self.assertGreaterEqual(cnt_r, 2)

        # Raw inf ray tilted nose-up 3.5 deg exits z_max before 4.5 m -> flagged dropped with bounded clear_reach
        inf_ranges = [float("inf")] * 360
        filt_inf, drop_inf, clr_inf, cnt_inf = filter_scan_by_tilt(inf_ranges, pitch_deg=3.5, roll_deg=0.0)
        self.assertGreater(cnt_inf, 0)
        self.assertTrue(drop_inf[0])
        self.assertTrue(math.isinf(filt_inf[0]))
        self.assertTrue(0.30 < clr_inf[0] < 0.70)
        self.assertFalse(drop_inf[90])
        # Surviving finite hits must NOT be reduced by dropped raw inf rays
        mixed = [float("inf")] * 360
        mixed[90] = 1.5
        mixed[270] = 1.5
        m_filt, _m_drop, _m_clr, m_cnt = filter_scan_by_tilt(mixed, pitch_deg=3.5, roll_deg=0.0)
        self.assertGreater(m_cnt, 100)
        self.assertEqual(sum(1 for r in m_filt if math.isfinite(r)), 2)

        filt_db, dropped_db, clr_db, cnt_db = filter_scan_by_tilt(ranges, pitch_deg=0.4, roll_deg=0.3)
        self.assertEqual(cnt_db, 0)
        self.assertFalse(any(dropped_db))
        self.assertIsNone(clr_db)
        self.assertAlmostEqual(filt_db[0], 1.80, places=4)

    def test_publish_scan_nan_vs_inf_and_tilt_clear_topic(self):
        drv = make_stub_driver()
        drv.pub_scan = _FakePub()
        drv.pub_scan_tilt_clear = _FakePub()
        drv.get_clock = lambda: _FakeClock()
        orig_ls = frame_parser.LaserScan
        frame_parser.LaserScan = lambda: SimpleNamespace(header=SimpleNamespace(stamp=None, frame_id=""))
        try:
            ranges = [float("inf")] * 360
            ranges[10] = 1.2
            ranges[20] = float("inf")
            dropped = [False] * 360
            dropped[20] = True
            dropped[25] = True
            clr = [float("nan")] * 360
            clr[20] = 0.62
            clr[25] = 6.0  # > 4.5 m must clamp to 4.5 m instead of becoming NaN
            drv._publish_scan_msg(ranges, 0.2, tilt_dropped=dropped, clear_reach=clr)
        finally:
            frame_parser.LaserScan = orig_ls
        self.assertEqual(len(drv.pub_scan.msgs), 1)
        self.assertEqual(len(drv.pub_scan_tilt_clear.msgs), 1)
        scan_r = drv.pub_scan.msgs[0].ranges
        clr_r = drv.pub_scan_tilt_clear.msgs[0].ranges
        self.assertTrue(math.isnan(scan_r[20]))
        self.assertTrue(math.isinf(scan_r[30]))
        self.assertAlmostEqual(scan_r[10], 1.2, places=3)
        self.assertAlmostEqual(clr_r[20], 0.62, places=3)
        self.assertAlmostEqual(clr_r[25], 4.5, places=3)
        self.assertTrue(math.isnan(clr_r[10]))
        self.assertTrue(math.isnan(clr_r[30]))

        params_path = os.path.join(APP_DIR, "nav2_params.yaml")
        with open(params_path, "r", encoding="utf-8") as fp:
            txt = fp.read()
        self.assertIn("observation_sources: scan scan_tilt_clear", txt)
        self.assertIn('topic: "/scan_tilt_clear"', txt)
        self.assertIn("marking: false", txt)

    def test_live_env_tilt_clears_to_invalid_without_marking_or_overclearing(self):
        h, w, res, ox, oy = 100, 100, 0.05, 0.0, 0.0
        arr = np.full((h, w), 254, dtype=np.uint8)
        arr[0, :] = 0
        arr[-1, :] = 0
        arr[:, 0] = 0
        arr[:, -1] = 0
        free = arr >= 230
        smap = {"arr": arr, "occ": arr < 100, "free": free, "unk": np.zeros_like(free), "h": h, "w": w, "res": res, "ox": ox, "oy": oy}
        drv = make_stub_driver()
        drv._env_lock = None
        drv._env_log_odds = np.zeros((h, w), dtype=np.float32)
        drv._env_structural_mask = arr < 100
        drv._env_occ_structural = arr < 100
        drv._env_wall_unk = np.zeros_like(free)
        drv._env_wall_clearable = np.zeros_like(free)
        drv._env_interior_clearable = np.zeros_like(free)
        drv._env_added_mask = np.zeros_like(free)
        drv._env_cleared_mask = np.zeros_like(free)
        drv._ensure_live_env_grid = lambda _s: True
        drv._maybe_persist_live_env = lambda _s, _f, _fs: False
        drv._laser_offset = lambda: (0.0, 0.0)
        drv.motion_profile = "clean"

        # Seed previously occupied cells along +X (deg=0) at x=2.6m (in-band) and x=3.2m (past invalid)
        rx, ry = 2.0, 2.5
        r_row = (h - 1) - int(round((ry - oy) / res))
        c_in = int(round((2.60 - ox) / res))
        c_past = int(round((3.20 - ox) / res))
        c_hit = int(round((3.60 - ox) / res))
        drv._env_log_odds[r_row, c_in] = 2.0
        drv._env_log_odds[r_row, c_past] = 2.0

        ranges = [float("inf")] * 360
        for d in range(80, 102, 2):
            ranges[d] = 1.0  # valid orthogonal hits at ~y=3.5
        dropped = [False] * 360
        dropped[0] = True
        clr = [float("nan")] * 360
        clr[0] = 0.85     # clears through 2.60m, stops before 3.20m
        drv._update_live_env_from_scan(smap, ranges, rx, ry, 0.0, tilt_dropped=dropped, clear_reach=clr)
        # In-band cell cleared, beyond-band cell untouched, dropped hit not marked, valid orthogonal hit marked
        self.assertLess(drv._env_log_odds[r_row, c_in], 2.0)
        self.assertEqual(drv._env_log_odds[r_row, c_past], 2.0)
        self.assertEqual(drv._env_log_odds[r_row, c_hit], 0.0)
        r_orth = (h - 1) - int(round((3.50 - oy) / res))
        c_orth = int(round((rx - ox) / res))
        self.assertGreater(drv._env_log_odds[r_orth, c_orth], 0.0)

    def test_scan_tilt_by_seq_rejects_mismatched_seq(self):
        drv = make_stub_driver()
        td = [False] * 360
        td[0] = True
        clr = [float("nan")] * 360
        clr[0] = 0.5
        drv._scan_tilt_by_seq = {10: (td, clr)}
        drv._chamfer_lock = None
        self.assertEqual(drv._extract_scan_tilt_meta(None, None, scan_seq=9), (None, None))
        self.assertEqual(drv._extract_scan_tilt_meta(None, None, scan_seq=None), (None, None))
        self.assertEqual(drv._extract_scan_tilt_meta(None, None, scan_seq=10), (td, clr))

    def test_dock_steer_safety_timeout_stop_and_pull_forward_scaling(self):
        drv = make_stub_driver()
        sent = []
        drv.engaged, drv.sock, drv.wheel_drops = True, object(), False
        drv.ext_pwr, drv.vext_v, drv.dock_result = 0, 0.0, None
        import threading
        drv.dock_ev = threading.Event()
        drv.scan_ev = threading.Event()
        drv.goal_cancel_ev = threading.Event()
        drv._send_line = lambda c: (sent.append(c), True)[1]
        drv._steer_dock_backup_loop(0.0, True, 0.28, timeout_s=0.05)
        self.assertIn("#STOP_WHEELS", sent)

        # Pull-forward threshold scales with |y_err|
        stepped = []
        drv._dock_step_and_remeasure = lambda cmd, _ev, _t: (stepped.append(cmd), ({"d_back": 0.55}, False))[1]
        drv._dock_pull_forward_if_tight({"d_back": 0.34}, y_err=0.13)
        self.assertTrue(stepped and stepped[0].startswith("#MOVE "))

    def test_telem_and_scan_tilt_backwards_compat_and_bundle(self):
        drv = make_stub_driver()
        drv.tilt_pitch_deg = 0.0
        drv.tilt_roll_deg = 0.0
        drv._apply_optional_telem_fields(["0"] * 17)
        self.assertEqual(drv.tilt_pitch_deg, 0.0)
        drv._apply_optional_telem_fields(["0"] * 17 + ["2.35", "-1.10"])
        self.assertAlmostEqual(drv.tilt_pitch_deg, 2.35, places=2)
        self.assertAlmostEqual(drv.tilt_roll_deg, -1.10, places=2)
        self.assertAlmostEqual(drv._scan_hdr_tilt(["1", "0", "0", "0"])[0], 2.35, places=2)
        self.assertEqual(drv._scan_hdr_tilt(["1", "0", "0", "0", "1.20", "-0.40"]), (1.20, -0.40))

        hdr_path = os.path.join(REPO_ROOT, "config", "comp", "nav2_tcp_bridge.h")
        with open(hdr_path, "r", encoding="utf-8") as fp:
            hdr = fp.read()
        for tok in ("PitchInDegrees,", "GetAccel", "tilt_pitch_deg", "ACCEL_MOVING_INTERVAL_MS", "#DOCK_STEER ", "dock_init_max_m", "now_ms - dock_stall_ms > 3000"):
            self.assertIn(tok, hdr)
        steer_blk = hdr.split('starts_with(line, "#DOCK_STEER ")', 1)[1].split("return;", 1)[0]
        self.assertNotIn("dock_in_wiggle = false", steer_blk)

    def test_wall_denoising_preserves_thin_features_and_composite_layers(self):
        arr = np.full((60, 60), 205, dtype=np.uint8)
        arr[10:50, 10:50] = 254
        # 1-cell wall noise bump on top wall
        arr[10, 25] = 0
        # Thin 1x4 protruding cabinet end projecting inward from left wall
        arr[30, 10:15] = 0
        nav, disp, stats = clean_occupancy_map_layers(arr, resolution=0.05)
        self.assertEqual(stats["diag_edges"], 0)
        # Thin cabinet end preserved in both nav & display
        self.assertEqual(int(nav[30, 13]), 0)
        self.assertEqual(int(disp[30, 13]), 0)

        with tempfile.TemporaryDirectory() as td:
            lidar = nav.copy()
            lidar[30, 13] = 0
            # Live-cleared cell at (30, 13) must stay cleared after _overlay_lidar_layer
            live = nav.copy()
            live[30, 13] = 254
            ir_arr = np.full_like(nav, 205)
            ir_arr[20, 48] = IR_PASSTHROUGH_BARRIER
            ir_arr[25, 48] = IR_CLOSER_LOW
            rebuild_layers_from_clean(lidar, disp, td, 0.05, 0.0, 0.0)
            Image.fromarray(ir_arr, mode="L").save(os.path.join(td, "map_ir.pgm"), format="PPM")
            live_p = os.path.join(td, "map_live_plan.pgm")
            Image.fromarray(live, mode="L").save(live_p, format="PPM")
            old = (routes_map.MAP_PGM, routes_map.MAP_LIDAR_PGM, routes_map.MAP_IR_PGM, routes_map.MAP_DISPLAY_PGM, routes_map.LIVE_ENV_PGM, routes_map.SENSOR_FEATURES_JSON)
            try:
                routes_map.MAP_PGM = os.path.join(td, "map.pgm")
                routes_map.MAP_LIDAR_PGM = os.path.join(td, "map_lidar.pgm")
                routes_map.MAP_IR_PGM = os.path.join(td, "map_ir.pgm")
                routes_map.MAP_DISPLAY_PGM = os.path.join(td, "map_display.pgm")
                routes_map.LIVE_ENV_PGM = live_p
                routes_map.SENSOR_FEATURES_JSON = os.path.join(td, "missing_sf.json")
                import io
                p_both = routes_map._render_static_map_png("composite", None, True, True)
                p_no_ir = routes_map._render_static_map_png("composite", None, True, False)
                p_no_lidar = routes_map._render_static_map_png("composite", None, False, True)
                p_none = routes_map._render_static_map_png("composite", None, False, False)
                self.assertEqual(len({p_both, p_no_ir, p_no_lidar, p_none}), 4)
                rgb_both = np.array(Image.open(io.BytesIO(p_both)))
                # Live-cleared cell (30, 13) shows live-cleared tint (246, 250, 252), not static LIDAR blue
                self.assertEqual(tuple(int(v) for v in rgb_both[30, 13]), (246, 250, 252))
                self.assertTrue(p_both.startswith(b"\x89PNG"))
                # Even with only IR_AGREES (no discrepancy features), all 4 toggle combos stay visibly distinct.
                ir_agrees = np.full_like(nav, 205)
                ir_agrees[nav < 100] = 254
                Image.fromarray(ir_agrees, mode="L").save(os.path.join(td, "map_ir.pgm"), format="PPM")
                renders = {
                    (True, True): (109, 40, 217),
                    (True, False): (29, 78, 216),
                    (False, True): (219, 39, 119),
                    (False, False): (71, 85, 105),
                }
                pngs = set()
                for (sl, si), exp_rgb in renders.items():
                    png = routes_map._render_static_map_png("composite", None, sl, si)
                    pngs.add(png)
                    rgb = np.array(Image.open(io.BytesIO(png)))
                    self.assertEqual(tuple(int(v) for v in rgb[30, 10]), exp_rgb)
                self.assertEqual(len(pngs), 4)
            finally:
                (routes_map.MAP_PGM, routes_map.MAP_LIDAR_PGM, routes_map.MAP_IR_PGM, routes_map.MAP_DISPLAY_PGM, routes_map.LIVE_ENV_PGM, routes_map.SENSOR_FEATURES_JSON) = old


if __name__ == "__main__":
    unittest.main()
