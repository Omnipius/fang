# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for coverage planning, cleaned-area tracking, map cleaning, replan splicing, and MQTT."""

import math
import os
import shutil
import tempfile
import types
import unittest

import numpy as np
from PIL import Image

from ros_stubs import install_ros_stubs

install_ros_stubs()
import coverage_planner  # noqa: E402
import map_cleaner  # noqa: E402
import mqtt_bridge  # noqa: E402
import web_status  # noqa: E402


def _make_rect_ring() -> list:
    pts = [(round(0.1 * i, 3), 0.0) for i in range(17)]
    pts += [(1.6, round(0.1 * i, 3)) for i in range(1, 23)]
    pts += [(round(1.6 - 0.1 * i, 3), 2.2) for i in range(1, 17)]
    pts += [(0.0, round(2.2 - 0.2 * i, 3)) for i in range(1, 12)]
    ring = [{"x": x, "y": y, "phase": "edge", "action": "drive"} for x, y in pts]
    ring.append(dict(ring[0]))
    return ring


class CoverageAndCleaningTests(unittest.TestCase):
    def test_cleaned_area_tracker_rebuilds_after_pose_fix(self):
        tr = web_status.CleanedAreaTracker({"width": 80, "height": 80, "resolution": 0.05, "origin": [-1.0, -1.0, 0.0]})
        tr.record_pose(0.0, 0.0, True, odom=[0.0, 0.0, 0.0], tf_map_odom=[0.0, 0.0, 0.0], pose_fix_seq=1, th=0.0)
        for k in range(1, 6):
            u, yd = k * 0.2, 0.20 * (k / 5.0)
            tr.record_pose(u, yd, True, odom=[u, yd, 0.0], tf_map_odom=[0.0, 0.0, 0.0], pose_fix_seq=1, th=0.0)
        r_drift, c_drift = tr._w2rc(1.00, 0.22)
        self.assertTrue(tr.grid[r_drift, c_drift])
        ver_before = tr.version
        tr.record_pose(1.0, 0.0, True, odom=[1.0, 0.20, 0.0], tf_map_odom=[0.0, -0.20, 0.0], pose_fix_seq=2, th=0.0)
        self.assertGreater(tr.version, ver_before)
        self.assertFalse(tr.grid[r_drift, c_drift])
        for x in (0.15, 0.35, 0.55, 0.75, 0.95, 1.12):
            rc, cc = tr._w2rc(x, 0.0)
            self.assertTrue(tr.grid[rc, cc])

    def test_cleaned_area_tracker_continuous_sweep_leaves_no_gap(self):
        tr = web_status.CleanedAreaTracker({"width": 80, "height": 80, "resolution": 0.05, "origin": [-1.0, -1.0, 0.0]})
        tr.record_pose(0.0, 0.0, True, odom=[0.0, 0.0, 0.0], tf_map_odom=[0.0, 0.0, 0.0], pose_fix_seq=1, th=0.0)
        tr.record_pose(0.45, 0.0, True, odom=[0.45, 0.0, 0.0], tf_map_odom=[0.0, 0.0, 0.0], pose_fix_seq=1, th=0.0)
        for x in (0.08, 0.13, 0.18, 0.23, 0.28, 0.33, 0.38, 0.43, 0.48, 0.53):
            rb, cb = tr._w2rc(x, 0.0)
            self.assertTrue(tr.grid[rb, cb], f"Gap at x={x:.2f}")

    def test_between_furniture_aisle_is_planned_and_covered(self):
        tmp = tempfile.mkdtemp(prefix="aisle_")
        try:
            arr = np.full((120, 120), 254, dtype=np.uint8)
            arr[:2, :] = arr[-2:, :] = arr[:, :2] = arr[:, -2:] = 0
            arr[40:60, 24:44] = 0
            arr[40:60, 55:75] = 0
            pgm = os.path.join(tmp, "m.pgm")
            Image.fromarray(arr, mode="L").save(pgm, format="PPM")
            zones = [{"id": "r1", "name": "R1", "polygon": [[0.1, 0.1], [5.9, 0.1], [5.9, 5.9], [0.1, 5.9]]}]
            plan = coverage_planner.plan_coverage(zones, {"resolution": 0.05, "origin": [0.0, 0.0, 0.0]}, map_pgm=pgm, start_xy=(0.5, 0.5))
            cov = np.zeros((120, 120), dtype=bool)
            for seg in plan["segments"]:
                if seg[2] == "transit":
                    continue
                coverage_planner._stamp_segment(cov, (119 - seg[0][1] / 0.05, seg[0][0] / 0.05), (119 - seg[1][1] / 0.05, seg[1][0] / 0.05), brush_r=2.8)
            aisle_pct = 100.0 * float(np.mean(cov[42:58, 46:53]))
            self.assertGreaterEqual(aisle_pct, 85.0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_splice_mid_edge_replan_blocks_wraparound_and_allows_mid_detour(self):
        rect = _make_rect_ring()
        self.assertEqual(len(rect), 67)
        end_xy = (rect[-1]["x"], rect[-1]["y"])
        self.assertEqual(web_status.CleanMissionRunner._splice_mid_edge_replan(rect, ei=64, new_edge=rect, anchor=end_xy, ring_end_xy=end_xy, max_extra_wps=35), [])
        for ei, ak in ((64, 1), (64, 2), (61, 1), (61, 2), (55, 2)):
            anc = (rect[ak]["x"], rect[ak]["y"])
            self.assertEqual(web_status.CleanMissionRunner._splice_mid_edge_replan(rect, ei=ei, new_edge=rect, anchor=anc, ring_end_xy=end_xy, max_extra_wps=35), [])
        detour = [{"x": 1.4 - 0.06 * j, "y": round(1.8 + 0.04 * (j % 2), 3), "phase": "edge", "action": "drive"} for j in range(10)]
        tail = web_status.CleanMissionRunner._splice_mid_edge_replan(rect, ei=32, new_edge=rect[:33] + detour + rect[33:], anchor=(rect[32]["x"], rect[32]["y"]), ring_end_xy=end_xy, max_extra_wps=35)
        self.assertTrue(35 <= len(tail) <= 50, len(tail))
        self.assertLessEqual(math.hypot(tail[-1]["x"] - end_xy[0], tail[-1]["y"] - end_xy[1]), 0.15)

    def test_advance_after_skipped_corner_skips_coupled_maneuver_wps(self):
        ring = [
            {"x": 0.0, "y": 0.0, "action": "drive", "phase": "edge"},
            {"x": 1.0, "y": 0.0, "action": "drive", "phase": "edge", "corner": "inside"},
            {"x": 0.92, "y": 0.0, "action": "reverse", "phase": "edge_rev"},
            {"x": 0.92, "y": 0.0, "action": "rotate", "phase": "edge"},
            {"x": 0.95, "y": 0.2, "action": "drive", "phase": "edge_reengage"},
            {"x": 1.0, "y": 0.4, "action": "drive", "phase": "edge_reengage"},
            {"x": 1.0, "y": 1.4, "action": "drive", "phase": "edge"},
        ]
        # Fix C: preserve edge_reengage drive waypoints (idx 4) after a skipped corner; only skip reverse/rotate.
        self.assertEqual(web_status.CleanMissionRunner._advance_after_skipped_corner(ring, 1), 4)
        self.assertEqual(web_status.CleanMissionRunner._advance_after_skipped_corner(ring, 0), 1)

    def test_mqtt_bridge_parses_multizone_command_formats(self):
        calls = []
        bridge = mqtt_bridge.MqttBridge.__new__(mqtt_bridge.MqttBridge)
        bridge.prefix, bridge.logger = "slugo_nav2", None
        bridge.on_clean_all = lambda: calls.append(("all",))
        bridge.on_clean_zone = lambda zid: calls.append(("one", zid))
        bridge.on_clean_zones = lambda zids, vac, br, dock: calls.append(("multi", zids, vac, br, dock))
        bridge.on_stop = lambda: calls.append(("stop",))
        bridge.on_dock = lambda: calls.append(("dock",))
        bridge.on_toggle_keepout = lambda zid, val: calls.append(("ko", zid, val))
        bridge.on_clear_error = lambda: calls.append(("clear",))
        for payload in (
            '{"zone_ids": ["entryway", "hallway"], "vacuum": true, "brush": false, "dock_after": true}',
            '["kitchen", "dining_room"]',
            "entryway, hallway",
            "",
        ):
            bridge._on_message(None, None, types.SimpleNamespace(topic="slugo_nav2/cmd/clean_zones", payload=payload.encode("utf-8")))
        self.assertEqual(calls, [
            ("multi", ["entryway", "hallway"], True, False, True),
            ("multi", ["kitchen", "dining_room"], True, True, True),
            ("multi", ["entryway", "hallway"], True, True, True),
            ("multi", None, True, True, True),
        ])

    def test_map_cleaner_preserves_kitchen_appliance_bumpins(self):
        # Synthetic kitchen: outer room with left-wall range bump-in (15 cm / 3 cells)
        # and south-wall refrigerator bump-in (10 cm / 2 cells).
        h, w, res = 80, 100, 0.05
        raw = np.full((h, w), 205, dtype=np.uint8)
        raw[10:65, 15:85] = 254
        # Outer walls
        raw[9, 14:86] = raw[65, 14:86] = 0
        raw[9:66, 14] = raw[9:66, 85] = 0
        # Left-wall range bump-in (protrudes +3 cells east along rows 20..32)
        raw[20:32, 15:18] = 0
        # South-wall refrigerator bump-in (protrudes +2 cells north along cols 30..46)
        raw[63:65, 30:46] = 0
        cleaned, _ = map_cleaner.clean_occupancy_map(raw, resolution=res)
        # Verify range bump-in east face is further east than adjacent cabinet wall
        cab_left = [c for r in range(38, 52) for c in (int(np.argmax(cleaned[r, :] >= 230)),)]
        rng_left = [c for r in range(22, 30) for c in (int(np.argmax(cleaned[r, :] >= 230)),)]
        self.assertGreaterEqual(min(rng_left) - max(cab_left), 2, (rng_left, cab_left))
        # Verify refrigerator bump-in north face is further north (smaller row index) than south cabinet wall
        frg_rows = [int(np.where(cleaned[15:68, c] >= 230)[0][-1]) + 15 for c in range(32, 44)]
        cab_rows = [int(np.where(cleaned[15:68, c] >= 230)[0][-1]) + 15 for c in range(54, 72)]
        self.assertLessEqual(max(frg_rows), min(cab_rows) - 1, (frg_rows, cab_rows))


if __name__ == "__main__":
    unittest.main()
