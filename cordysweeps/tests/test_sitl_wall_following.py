# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""SITL wall-following tests using the virtual Slugo simulator in tests/sim/."""

import math
import os
import tempfile
import unittest

import numpy as np
from PIL import Image

from ros_stubs import install_ros_stubs
from sim import SimConfig, VirtualSlugoHarness, WorldModel

install_ros_stubs()
from diagnostics import MotionQualityTracker  # noqa: E402


def _make_test_room_pgm(h: int = 240, w: int = 340) -> str:
    img = np.full((h, w), 254, dtype=np.uint8)
    img[:20, :] = img[-20:, :] = img[:, :20] = img[:, -20:] = 0
    tf = tempfile.NamedTemporaryFile(suffix=".pgm", delete=False)
    tf.close()
    Image.fromarray(img).save(tf.name)
    return tf.name


def _biased_ir(orig_ir, ir_bias_mm: float, tx: float, ty: float, th: float, rng) -> float:
    v = orig_ir(tx, ty, th, rng)
    return 255.0 if v >= 254.0 else max(0.0, v + ir_bias_mm)


def _record_wall_step(harness, orig_step, y_wall: float, d_half_w: float, gaps: list, reeng: list, max_w: list, vt: float, wt: float, phase, zid, planned_seg, active_clean):
    pg = (harness.plant.true_y - y_wall - d_half_w) * 1000.0
    reeng.append((pg, abs(harness.plant.true_th)))
    if 1.15 <= harness.plant.true_x <= 2.20 and vt > 0.04:
        gaps.append(pg)
        max_w[0] = max(max_w[0], abs(wt))
    return orig_step(vt, wt, phase, zid, planned_seg, active_clean)


def _build_reengage_vias(bx: float, y_tgt: float, lat: float) -> list:
    as_len = math.sqrt(2.0 * 1.00 * lat - lat * lat)
    rad = (as_len * as_len + lat * lat) / (2.0 * lat)
    a0 = 2.0 * math.atan2(lat, as_len)
    return [(bx + as_len - rad * math.sin(a0 * (1.0 - k / 6.0)), y_tgt + rad * (1.0 - math.cos(a0 * (1.0 - k / 6.0)))) for k in range(1, 7)]


def _run_wall_sitl(ir_bias_mm: float = 0.0, fw: str = "alpha91") -> dict:
    pgm = _make_test_room_pgm()
    meta = {"resolution": 0.01, "origin": [0.0, 0.0, 0.0], "width": 340, "height": 240}
    cfg = SimConfig(firmware_version=fw, ir_zero_mm=0.0, lidar_moving_period_s=0.20, lidar_stationary_period_s=0.20, lds_lat_offset_m=0.0135, lidar_noise_m=0.004, ir_noise_mm=1.5, save_live_env=False)
    world = WorldModel(pgm, meta, cfg=cfg)
    orig_ir = world.read_wall_ir
    y_probe = 0.200 + cfg.d_half_w + 0.020
    y_wall = y_probe - cfg.d_half_w - orig_ir(1.0, y_probe, 0.0, np.random.default_rng(1)) * 0.001
    if ir_bias_mm != 0.0:
        world.read_wall_ir = lambda tx, ty, th, rng: _biased_ir(orig_ir, ir_bias_mm, tx, ty, th, rng)
    harness = VirtualSlugoHarness(world, cfg)
    gaps, reeng, max_w = [], [], [0.0]
    try:
        orig_step = harness._step_and_record
        harness._step_and_record = lambda *a: _record_wall_step(harness, orig_step, y_wall, cfg.d_half_w, gaps, reeng, max_w, *a)
        y_tgt = y_wall + cfg.d_half_w + 0.020
        harness.set_start_pose(0.40, y_tgt + 0.065, 0.0)
        harness.follow_goal((2.40, y_tgt), 0.0, False, "edge", "edge", "entryway", (0.40, y_tgt, 2.40, y_tgt), line_start=(0.40, y_tgt), active_clean=True, via_points=_build_reengage_vias(0.40, y_tgt, 0.065))
        return {"mean_mm": sum(gaps) / len(gaps), "med_mm": sorted(gaps)[len(gaps) // 2], "max_w": max_w[0], "cols": len(harness.collisions), "bmps": len(harness.bumper_events), "reeng": reeng}
    finally:
        harness.cleanup()
        if os.path.exists(pgm):
            os.unlink(pgm)


def _mean_band_ang(reeng: list, lo: float, hi: float) -> float:
    vals = [th for g, th in reeng if lo <= g <= hi]
    return sum(vals) / len(vals)


class SitlWallFollowingTests(unittest.TestCase):
    def test_baseline_straight_wall_and_progressive_tangent_arc(self):
        res = _run_wall_sitl(ir_bias_mm=0.0, fw="alpha91")
        self.assertEqual((res["cols"], res["bmps"]), (0, 0))
        self.assertLessEqual(res["max_w"], 0.12)
        self.assertTrue(9.5 <= res["mean_mm"] <= 15.5, res)
        self.assertTrue(9.5 <= res["med_mm"] <= 15.5, res)
        self.assertGreater(_mean_band_ang(res["reeng"], 40.0, 60.0), _mean_band_ang(res["reeng"], 20.0, 35.0))
        self.assertGreater(_mean_band_ang(res["reeng"], 20.0, 35.0), _mean_band_ang(res["reeng"], 10.0, 16.0))

    def test_ir_overread_fused_with_lidar_holds_tight_clearance(self):
        res = _run_wall_sitl(ir_bias_mm=+15.0, fw="alpha91")
        self.assertEqual(res["cols"], 0)
        self.assertEqual(res["bmps"], 0)
        self.assertLessEqual(res["max_w"], 0.12)
        self.assertTrue(9.5 <= res["mean_mm"] <= 15.5, res)
        self.assertTrue(9.5 <= res["med_mm"] <= 15.5, res)

    def test_low_protrusion_below_lidar_uses_ir_minimum_fusion(self):
        res = _run_wall_sitl(ir_bias_mm=-15.0, fw="alpha90")
        self.assertEqual(res["cols"], 0)
        self.assertEqual(res["bmps"], 0)
        self.assertTrue(23.0 <= res["mean_mm"] <= 30.5, res)
        self.assertTrue(23.0 <= res["med_mm"] <= 30.5, res)

    def test_side_graze_adds_adaptive_cushion_and_decays(self):
        pgm = _make_test_room_pgm()
        meta = {"resolution": 0.01, "origin": [0.0, 0.0, 0.0], "width": 340, "height": 240}
        cfg = SimConfig(firmware_version="alpha91", ir_zero_mm=0.0, lidar_moving_period_s=0.20, lidar_stationary_period_s=0.20, lds_lat_offset_m=0.0135, lidar_noise_m=0.002, ir_noise_mm=1.0, save_live_env=False)
        world = WorldModel(pgm, meta, cfg=cfg)
        y_probe = 0.200 + cfg.d_half_w + 0.020
        y_wall = y_probe - cfg.d_half_w - world.read_wall_ir(1.0, y_probe, 0.0, np.random.default_rng(1)) * 0.001
        harness = VirtualSlugoHarness(world, cfg)
        try:
            harness.esp.edge_psi_trim = -0.05
            harness.esp.on_bumper_mask(8, 1.0)
            self.assertEqual(harness.esp.edge_psi_trim, 0.0)
            self.assertAlmostEqual(harness.esp.edge_graze_cushion_m, 0.004, places=6)
            harness.esp.on_bumper_mask(8, 1.6)
            self.assertAlmostEqual(harness.esp.edge_graze_cushion_m, 0.008, places=6)
            harness.esp.on_bumper_mask(8, 4.2)
            harness.esp.on_bumper_mask(8, 4.8)
            self.assertAlmostEqual(harness.esp.edge_graze_cushion_m, 0.012, places=6)
            self._verify_graze_decay_run(harness, cfg, y_wall)
        finally:
            harness.cleanup()
            if os.path.exists(pgm):
                os.unlink(pgm)

    def _graze_step_hook(self, harness, cfg, y_wall: float, grazed: list, post_gaps: list, orig_step, args):
        vt, wt, phase, zid, planned_seg, active_clean = args
        if (not grazed[0]) and harness.plant.true_x >= 0.75:
            grazed[0] = True
            harness.esp.edge_psi_trim = -0.04
            self.assertTrue(harness.esp.on_bumper_mask(8, harness.plant.t_s))
            self.assertEqual(harness.esp.edge_psi_trim, 0.0)
        if 1.15 <= harness.plant.true_x <= 1.75 and vt > 0.04:
            post_gaps.append((harness.plant.true_y - y_wall - cfg.d_half_w) * 1000.0)
        return orig_step(vt, wt, phase, zid, planned_seg, active_clean)

    def _verify_graze_decay_run(self, harness, cfg, y_wall: float):
        harness.esp.edge_graze_cushion_m = harness.esp.side_graze_until_s = harness.esp.side_graze_window_s = 0.0
        harness.esp.side_graze_count = 0
        harness.esp.side_graze_emit_s = -1.0
        y_tgt = y_wall + cfg.d_half_w + 0.020
        harness.set_start_pose(0.40, y_wall + cfg.d_half_w + 0.012, 0.0)
        grazed, post_gaps, orig_step = [False], [], harness._step_and_record
        harness._step_and_record = lambda *a: self._graze_step_hook(harness, cfg, y_wall, grazed, post_gaps, orig_step, a)
        harness.follow_goal((2.10, y_tgt), 0.0, False, "edge", "edge", "entryway", (0.40, y_tgt, 2.10, y_tgt), line_start=(0.40, y_tgt), active_clean=True)
        post_med = sorted(post_gaps)[len(post_gaps) // 2]
        self.assertEqual(len(harness.collisions), 0)
        self.assertEqual(len(harness.bumper_events), 0)
        self.assertTrue(12.5 <= post_med <= 19.0, post_med)
        self.assertLess(harness.esp.edge_graze_cushion_m, 0.0035)

    def test_diagnostics_agreed_lidar_and_ir_metrics(self):
        mq = MotionQualityTracker(wall_sensor_zero_mm=0.0)
        mq.start_segment("edge", "Entryway", now_t=0.0)
        mq.record_telemetry(0.0, 0.0, 0.0, [0.0, 0.0, 0.0], 0.06, 0.0, 0, False, 1, 8400, 1168, 22.0, 5.0, now_t=0.1, lds_wall_gap_mm=12.0)
        mq.record_telemetry(0.1, 0.0, 0.0, [0.1, 0.0, 0.0], 0.06, 0.0, 0, False, 1, 8400, 1168, 20.0, 5.0, now_t=0.2, lds_wall_gap_mm=14.0)
        mq.record_telemetry(0.2, 0.0, 0.0, [0.2, 0.0, 0.0], 0.06, 0.0, 0, False, 1, 8400, 1168, 60.0, 5.0, now_t=0.3, lds_wall_gap_mm=10.0)
        met = mq._compute_metrics(mq.active, now_t=0.4)["wall_gap_mm"]
        self.assertEqual(met["lds_steady_fwd"]["samples"], 3)
        self.assertAlmostEqual(met["lds_steady_fwd"]["mean_mm"], 12.0, delta=0.05)
        self.assertEqual(met["agreed_steady_fwd"]["samples"], 2)
        self.assertAlmostEqual(met["agreed_steady_fwd"]["mean_mm"], 13.0, delta=0.05)
        self.assertAlmostEqual(met["agreed_steady_fwd"]["mean_ir_minus_lds_mm"], 8.0, delta=0.05)


if __name__ == "__main__":
    unittest.main()
