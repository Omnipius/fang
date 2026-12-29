# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for DiagnosticsStore and motion_metrics helpers/tracker."""

import os
import tempfile
import unittest

import diagnostics as diag
import motion_metrics as mm


def _make_sample_seg(kind: str = "edge", label: str = "Kitchen", grade: str = "SMOOTH") -> dict:
    return {
        "kind": kind,
        "label": label,
        "duration_s": 20.0,
        "distance_m": 2.0,
        "active_s": 20.0,
        "stopped_s": 1.0,
        "stopped_pct": 5.0,
        "pivot_s": 2.0,
        "pivot_pct": 10.0,
        "stop_count": 1 if grade == "SMOOTH" else 5,
        "stops_per_min": 3.0,
        "mean_v_mps": 0.1,
        "accel_rms_mps2": 0.1,
        "jerk_rms_mps3": 0.2,
        "events": {"WALL_TOUCH": 1, "BUMPER": 2},
        "wall_gap_mm": {"median_mm": 12.0, "within_15mm_pct": 85.0},
        "vac_rpm_median": 8000,
        "brush_rpm_median": 1200,
        "smoothness_grade": grade,
    }


class DiagnosticsStoreTests(unittest.TestCase):
    def test_fault_latch_load_compact_and_clear(self):
        with tempfile.TemporaryDirectory() as td:
            store = diag.DiagnosticsStore(base_dir=td)
            self.assertIsNone(store.load_active_error())
            self.assertFalse(store.clear_error())
            self.assertIsNone(store.compact_error_summary(None))
            snap = {
                "status": {"amcl": [1.0, 2.0, 0.5]},
                "clearances": {"quads": {"fwd": 0.2}},
                "recent_events": [{"event": "BUMPER"}, {"event": "STALLED"}],
            }
            ms = {"active_zones": ["Kitchen"], "wp_index": 0, "wp_total": 10, "message": "Edge"}
            store.latch_fault("STALL", "Wheel stalled", "0.0.1", ms, snap, room_metrics=[_make_sample_seg()])
            err = store.load_active_error()
            self.assertEqual(err["code"], "STALL")
            self.assertEqual(err["zone"], "Kitchen")
            self.assertEqual(err["last_events"], ["BUMPER", "STALLED"])
            self.assertEqual(err["clearances"], {"fwd": 0.2})
            self.assertTrue(store.clear_error())
            self.assertIsNone(store.load_active_error())

    def test_save_list_load_and_prune_runs(self):
        with tempfile.TemporaryDirectory() as td:
            store = diag.DiagnosticsStore(base_dir=td)
            self.assertIsNone(store.load_run("../bad"))
            self.assertIsNone(store.load_run("missing"))
            for i in range(22):
                rid = store.save_run({"run_id": f"run_{i:02d}", "outcome": "done", "zones": ["LR"], "wp_done": 5, "wp_total": 5})
                self.assertEqual(rid, f"run_{i:02d}")
            runs = store.list_runs(limit=10)
            self.assertEqual(len(runs), 10)
            loaded = store.load_run("run_21")
            self.assertEqual(loaded["outcome"], "done")
            self.assertLessEqual(len(os.listdir(store.runs_dir)), 20)

    def test_corrupt_fault_and_run_files_handled_gracefully(self):
        with tempfile.TemporaryDirectory() as td:
            store = diag.DiagnosticsStore(base_dir=td)
            with open(store.fault_path, "w", encoding="utf-8") as fp:
                fp.write("{bad json")
            self.assertIsNone(store.load_last_fault_full())
            self.assertFalse(store.clear_error())
            bad_run = os.path.join(store.runs_dir, "bad.json")
            with open(bad_run, "w", encoding="utf-8") as fp:
                fp.write("{bad json")
            self.assertIsNone(store.load_run("bad"))
            self.assertEqual(store.list_runs(), [])


class MotionMetricsTests(unittest.TestCase):
    def test_format_log_and_summarize_scan_and_run_motion(self):
        self.assertEqual(mm.format_segment_log(None), "[MOTION] no data")
        line = mm.format_segment_log(_make_sample_seg())
        self.assertIn("[MOTION_EDGE]", line)
        self.assertIn("wall_gap_med=12.0mm", line)
        empty_scan = mm.summarize_scan([])
        self.assertIsNone(empty_scan["quads"]["fwd"])
        ranges = [float("inf")] * 360
        ranges[0], ranges[90], ranges[180], ranges[270] = 0.4, 0.8, 1.2, 0.3
        sc = mm.summarize_scan(ranges)
        self.assertEqual(sc["quads"], {"fwd": 0.4, "left": 0.8, "rear": 1.2, "right": 0.3})
        self.assertEqual(sc["sectors_30deg"]["0"]["n"], 1)
        self.assertEqual(mm.summarize_run_motion([])["smoothness_grade"], "NO_DATA")
        agg = mm.summarize_run_motion([_make_sample_seg(grade="SMOOTH"), _make_sample_seg(kind="stripes", grade="MODERATE")])
        self.assertEqual(agg["segment_count"], 2)
        self.assertEqual(agg["wall_touch_total"], 2)
        self.assertEqual(agg["bumper_total"], 4)
        self.assertIn(agg["smoothness_grade"], ("SMOOTH", "MODERATE", "JERKY"))

    def test_quantile_and_grade_thresholds(self):
        self.assertEqual(mm._quantile([], 0.5), 0.0)
        self.assertEqual(mm._quantile([7.0], 0.5), 7.0)
        self.assertAlmostEqual(mm._quantile([1.0, 2.0, 3.0, 4.0], 0.5), 2.5, places=4)
        self.assertEqual(mm._smoothness_grade(0.5, 0.0, 0.0, 0.0), "NO_DATA")
        self.assertEqual(mm._smoothness_grade(5.0, 1.0, 5.0, 0.1), "SMOOTH")
        self.assertEqual(mm._smoothness_grade(5.0, 4.0, 20.0, 0.2), "MODERATE")
        self.assertEqual(mm._smoothness_grade(5.0, 10.0, 50.0, 0.5), "JERKY")

    def test_tracker_lifecycle_stop_count_events_and_snapshot(self):
        tr = mm.MotionQualityTracker(wall_sensor_zero_mm=10.0)
        tr.record_event("  ")
        tr.record_event("BUMPER 2", now_t=0.0)
        tr.start_segment("edge", "Hall", now_t=0.0)
        # Fast -> stopped for >= 0.25s counts 1 stop; pivot counts pivot_s
        rows = [
            (0.0, 0.0, 0.0, 0.08, 0.0, 22.0, 12.0),
            (0.2, 0.02, 0.0, 0.08, 0.0, 24.0, 14.0),
            (0.4, 0.04, 0.0, 0.00, 0.0, 23.0, 13.0),
            (0.8, 0.04, 0.0, 0.00, 0.0, 23.0, 13.0),
            (1.0, 0.04, 0.0, 0.00, 0.25, 25.0, -1.0),
            (1.2, 0.06, 0.0, 0.07, 0.0, 26.0, 15.0),
        ]
        for t, ox, oy, vx, vth, wm, lm in rows:
            tr.record_telemetry(ox, oy, 0.0, [ox, oy, 0.0], vx, vth, 0, False, 1, 8000, 1200, wm, 5.0, now_t=t, lds_wall_gap_mm=lm)
        tr.record_event("WALL_TOUCH", now_t=0.5)
        live = tr.get_active_live(now_t=1.2)
        self.assertEqual(live["stop_count"], 1)
        self.assertEqual(live["events"]["WALL_TOUCH"], 1)
        self.assertGreater(live["pivot_s"], 0.0)
        self.assertGreater(live["distance_m"], 0.0)
        snap = tr.get_snapshot({"engaged": True}, [1.0] * 360)
        self.assertEqual(snap["clearances"]["quads"]["fwd"], 1.0)
        self.assertEqual(len(snap["recent_telemetry"]), 6)
        fin = tr.finish_segment(now_t=1.2)
        self.assertEqual(fin["stop_count"], 1)
        self.assertIsNone(tr.finish_segment(now_t=1.5))


if __name__ == "__main__":
    unittest.main()
