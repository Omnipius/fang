#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for general chair/table leg-corridor probing and polyline probes."""

import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from coverage_planner import plan_coverage
from planner.pocket_planner import (
    _keep_high_value_probes,
    _stamp_segment,
    filter_and_cluster_leg_probes,
)


def _save_pgm(path: str, arr: np.ndarray) -> None:
    Image.fromarray(arr.astype(np.uint8), "L").save(path, format="PPM")


def _write_room_with_legs(td: str, legs_rc: list, h: int = 180, w: int = 180, res: float = 0.02):
    nav = np.full((h, w), 205, dtype=np.uint8)
    nav[10 : h - 10, 10 : w - 10] = 254
    nav[9, 10 : w - 10] = 0
    nav[h - 10, 10 : w - 10] = 0
    nav[10 : h - 10, 9] = 0
    nav[10 : h - 10, w - 10] = 0
    disp = nav.copy()
    for r, c in legs_rc:
        disp[r - 1 : r + 2, c - 1 : c + 2] = 0
    p_nav = os.path.join(td, "map.pgm")
    p_disp = os.path.join(td, "map_display.pgm")
    _save_pgm(p_nav, nav)
    _save_pgm(p_disp, disp)
    meta = {"resolution": res, "origin": [0.0, 0.0, 0.0], "width": w, "height": h}
    zones = [{
        "id": "dining",
        "name": "Dining",
        "polygon": [[0.2, 0.2], [(w - 10) * res, 0.2], [(w - 10) * res, (h - 10) * res], [0.2, (h - 10) * res]],
    }]
    return p_nav, p_disp, meta, zones


def _measure_bbox_coverage(plan: dict, bbox_rc: tuple, h: int, res: float = 0.02) -> float:
    r0, r1, c0, c1 = bbox_rc
    cov = np.zeros((h, h), dtype=bool)
    br = 0.140 / res
    for seg in plan["segments"]:
        (x0, y0), (x1, y1), ph = seg[0], seg[1], seg[2]
        if ph.startswith("transit"):
            continue
        p0 = ((h - 1) - y0 / res, x0 / res)
        p1 = ((h - 1) - y1 / res, x1 / res)
        _stamp_segment(cov, p0, p1, brush_r=br)
    sub = cov[r0:r1, c0:c1]
    return float(np.count_nonzero(sub)) / float(max(1, sub.size))


def _in_bbox(mr: float, mc: float, bbox: tuple) -> bool:
    r0, r1, c0, c1 = bbox
    return r0 <= mr <= r1 and c0 <= mc <= c1


def _axis_pass_hit(seg: tuple, bbox: tuple, h: int, res: float) -> tuple:
    (x0, y0), (x1, y1), ph = seg[:3]
    mr, mc = (h - 1) - 0.5 * (y0 + y1) / res, 0.5 * (x0 + x1) / res
    if ph != "stripe" or not _in_bbox(mr, mc, bbox):
        return 0, 0
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    return int(dy > 2.0 * dx and dy >= 0.40), int(dx > 2.0 * dy and dx >= 0.40)


def _count_table_axis_passes(plan: dict, bbox: tuple, h: int, res: float) -> tuple:
    ns_cnt = ew_cnt = 0
    for seg in plan["segments"]:
        ns_inc, ew_inc = _axis_pass_hit(seg, bbox, h, res)
        ns_cnt += ns_inc
        ew_cnt += ew_inc
    return ns_cnt, ew_cnt


class LegProbeTests(unittest.TestCase):
    def test_dining_grid_discovers_ns_and_ew_straight_through_corridors(self):
        row_pairs = [(52, 52, 50, 50), (72, 72, 70, 70), (94, 94, 94, 94), (114, 114, 114, 114)]
        legs = [
            pt
            for idx, (rw0, rw1, re0, re1) in enumerate(row_pairs)
            for drift in (-3 if idx == 1 else 0,)
            for pt in ((rw0, 55), (rw1, 75 + drift), (re0, 110 + drift), (re1, 130))
        ]
        with tempfile.TemporaryDirectory() as td:
            p_nav, p_disp, meta, zones = _write_room_with_legs(td, legs, h=180, w=180, res=0.02)
            plan = plan_coverage(zones, meta, p_nav, os.path.join(td, "no_ko.pgm"), display_pgm=p_disp, live_env_pgm=os.path.join(td, "no_live.pgm"), start_xy=(0.5, 0.5), all_zones=zones)
            self.assertGreaterEqual(plan["stats"]["leg_probe_runs"], 3)
            ns_inside, ew_inside = _count_table_axis_passes(plan, (50, 116, 54, 131), 180, 0.02)
            self.assertGreaterEqual(ns_inside, 1, "Expected N-S straight-through pass inside table grid")
            self.assertGreaterEqual(ew_inside, 2, "Expected E-W straight-through passes inside table grid")
            cov_frac = _measure_bbox_coverage(plan, (50, 116, 54, 131), h=180, res=0.02)
            self.assertGreater(cov_frac, 0.70, f"Expected >70% under-table coverage, got {cov_frac:.2%}")

    def _assert_no_seg_in_gap(self, segments: list):
        for (x0, y0), (x1, y1), ph in (s[:3] for s in segments):
            if ph.startswith("transit"):
                continue
            mr, mc = (180 - 1) - 0.5 * (y0 + y1) / 0.02, 0.5 * (x0 + x1) / 0.02
            self.assertFalse(62 <= mr <= 112 and 64 <= mc <= 114, f"Segment penetrated 32 cm gap: {((x0, y0), (x1, y1), ph)}")

    def test_narrow_32cm_gap_produces_no_corridor_probes(self):
        legs = [(rr, cc) for rr in (60, 78, 96, 114) for cc in (62, 80, 98, 116)]
        with tempfile.TemporaryDirectory() as td:
            p_nav, p_disp, meta, zones = _write_room_with_legs(td, legs, h=180, w=180, res=0.02)
            plan = plan_coverage(zones, meta, p_nav, os.path.join(td, "no_ko.pgm"), display_pgm=p_disp, live_env_pgm=os.path.join(td, "no_live.pgm"), start_xy=(0.5, 0.5), all_zones=zones)
            self.assertEqual(plan["stats"]["leg_probe_runs"], 0)
            self._assert_no_seg_in_gap(plan["segments"])

    def test_polyline_probes_stamp_cluster_and_order_with_hk8(self):
        res = 0.02
        h, w = 220, 220
        z_mask = np.zeros((h, w), dtype=bool)
        z_mask[10:210, 10:210] = True
        safe_leg = z_mask.copy()
        covered = np.zeros((h, w), dtype=bool)

        # Build 8 distinct 3-vertex polyline probes spanning a single cluster.
        probes = []
        for k in range(8):
            r = 40 + k * 14
            probes.append(((float(r), 40.0), (float(r + 2), 62.0), (float(r), 84.0)))

        kept = _keep_high_value_probes(probes, safe_leg, z_mask, covered, res=res)
        self.assertEqual(len(kept), 8)
        for pr, gain_m2, plen_m in kept:
            self.assertEqual(len(pr), 3)
            self.assertGreaterEqual(gain_m2, 0.055)
            self.assertGreater(plen_m, 0.80)

        clusters = filter_and_cluster_leg_probes(probes, safe_leg, z_mask, covered, start_rc=(40, 35), res=res)
        self.assertEqual(len(clusters), 1)
        self.assertEqual(len(clusters[0]), 8)
        # Verify Held-Karp produced a monotonic row sweep (no wild back-and-forth jumps).
        row_mids = [p[0][0] for p in clusters[0]]
        jumps = sum(abs(row_mids[i] - row_mids[i - 1]) for i in range(1, len(row_mids)))
        self.assertLessEqual(jumps, 120.0, f"Expected ordered HK-8 sweep, got row_mids={row_mids}")


if __name__ == "__main__":
    unittest.main()
