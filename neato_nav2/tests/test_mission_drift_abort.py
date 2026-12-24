# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Regression tests ensuring missions abort cleanly on unrecoverable localization drift."""

import os
import sys
import threading
import types
import unittest

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from web.mission_helpers import MissionHelpersMixin  # noqa: E402
from web.mission_phases import MissionPhasesMixin  # noqa: E402
from web.mission_replan import MissionReplanMixin  # noqa: E402
from web.mission_stripes import MissionStripesMixin  # noqa: E402


class _FakeRunner(MissionHelpersMixin, MissionReplanMixin, MissionPhasesMixin, MissionStripesMixin):
    def __init__(self, last_error: str):
        self.lock = threading.Lock()
        self.cancel_ev = threading.Event()
        self.wp_index = 0
        self.active_phase = "edge"
        self.phase_wp_seq = 0
        self.message = ""
        self._last_error = last_error
        self.mgr = types.SimpleNamespace(
            meta={"resolution": 0.05, "origin": [0.0, 0.0, 0.0]},
            latest_status={"wheel_drops": False},
            get_live_state=lambda force=False: {"status": {"engaged": True, "last_error": self._last_error, "amcl": [1.0, 1.0, 0.0]}},
            get_logger=lambda: types.SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None),
            capture_snapshot=lambda: {"snap": True},
        )


class MissionDriftAbortTests(unittest.TestCase):
    def test_should_not_retry_edge_waypoint_on_localization_drift(self):
        r = _FakeRunner("Localization drift unrecoverable")
        r._edge_waypoints_blocked_by_live_env = lambda wps: False
        r._waypoint_blocked_by_live_env = lambda wp, clearance_m=0.15: False
        self.assertFalse(r._should_retry_edge_waypoint_via_live_map({"x": 1.0, "y": 2.0}, "done:6", "Localization drift unrecoverable"))

    def test_edge_ring_step_aborts_on_driver_drift_abort(self):
        r = _FakeRunner("Localization drift unrecoverable")
        r._prepare_edge_step = lambda *a, **k: ({"amcl": [1.0, 1.0, 0.0]}, False, True)
        r._apply_edge_replan_if_any = lambda rs, ectx, ring, ei, cur, zid, z_idx, zname, zp, cp, fl, st: (ring, cur, cp, fl, st, True)
        r._step_edge_waypoint = lambda *a, **k: ("done:6", 1, {"x": 1.0, "y": 2.0}, True)
        rs = {"final_state": "", "final_msg": "", "fault_snapshot": None}
        ring = [{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 2.0}]
        _, _, _, _, ok = r._edge_ring_step(rs, {}, ring, 1, "living_room", 0, "Living Room", [], [], [])
        self.assertFalse(ok)
        self.assertEqual(rs["final_state"], "fault")
        self.assertIn("Localization lost", rs["final_msg"])

    def test_handle_stripe_result_aborts_on_driver_drift_abort(self):
        r = _FakeRunner("Localization drift unrecoverable")
        rs = {"final_state": "", "final_msg": "", "fault_snapshot": None}
        ctx = {"idx": 0, "consec_fail": 0, "rec_tries": 0, "snag_tries": 0}
        ok = r._handle_stripe_result(rs, ctx, "done:6", 5, "Living Room", next_idx=1)
        self.assertFalse(ok)
        self.assertEqual(rs["final_state"], "fault")
        self.assertIn("Localization lost", rs["final_msg"])

    def test_handle_stripe_result_skips_normal_abort(self):
        r = _FakeRunner("ComputePathToPose found no path")
        rs = {"final_state": "", "final_msg": "", "fault_snapshot": None}
        ctx = {"idx": 0, "consec_fail": 0, "rec_tries": 0, "snag_tries": 0}
        ok = r._handle_stripe_result(rs, ctx, "done:6", 5, "Living Room", next_idx=1)
        self.assertTrue(ok)
        self.assertEqual(ctx["idx"], 1)


if __name__ == "__main__":
    unittest.main()
