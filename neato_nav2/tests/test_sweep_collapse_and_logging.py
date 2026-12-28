# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for sweep collapse preservation and distinct guard-log call sites."""

import inspect
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from driver.localization_helpers import emit_guard_log
from web.mission_replan_helpers import preserve_stripes_on_collapse, reject_collapsed_stripe_replan, restore_collapsed_zp_stripes


def _wps(n: int) -> list:
    return [{"x": float(i) * 0.2, "y": 0.0, "phase": "stripe", "action": "drive"} for i in range(n)]


class SweepCollapseAndLoggingTests(unittest.TestCase):
    def test_preserve_stripes_keeps_existing_on_collapse(self):
        kept, collapsed = preserve_stripes_on_collapse(_wps(20), _wps(3), blocked_fn=lambda _w: False)
        self.assertTrue(collapsed)
        self.assertEqual(len(kept), 20)

    def test_preserve_stripes_accepts_replan_when_old_blocked(self):
        kept, collapsed = preserve_stripes_on_collapse(_wps(20), _wps(3), blocked_fn=lambda _w: True)
        self.assertFalse(collapsed)
        self.assertEqual(len(kept), 3)

    def test_preserve_stripes_accepts_normal_size_replan(self):
        kept, collapsed = preserve_stripes_on_collapse(_wps(20), _wps(15), blocked_fn=lambda _w: False)
        self.assertFalse(collapsed)
        self.assertEqual(len(kept), 15)

    def test_restore_collapsed_zp_stripes_keeps_old_segments(self):
        runner = SimpleNamespace(
            _edge_waypoints_blocked_by_live_env_single=lambda _w: False,
            mgr=SimpleNamespace(get_logger=lambda: MagicMock()),
        )
        old_seg = [[0, 0], [1, 0], "stripe", "lr", 0]
        new_edge = [[0, 0], [0, 1], "edge", "lr", 0]
        old_zp = {"stripe_waypoints": _wps(20), "_segments": [old_seg]}
        new_zp = {"stripe_waypoints": _wps(2), "_segments": [new_edge]}
        restore_collapsed_zp_stripes(runner, new_zp, old_zp, "lr")
        self.assertEqual(len(new_zp["stripe_waypoints"]), 20)
        self.assertIn(old_seg, new_zp["_segments"])
        self.assertIn(new_edge, new_zp["_segments"])

    def test_reject_collapsed_stripe_replan_flags_collapse(self):
        runner = SimpleNamespace(
            _waypoint_blocked_by_live_env=lambda _w, clearance_m=0.1: False,
            mgr=SimpleNamespace(get_logger=lambda: MagicMock()),
        )
        out = reject_collapsed_stripe_replan(
            runner, False, _wps(2), [], _wps(20), 0, None, (0.0, 0.0), "lr",
            lambda _b, rs, nf: (not rs and not nf), lambda ws, _t, _p: ws, 0.1,
        )
        self.assertTrue(out)

    def test_emit_guard_log_uses_distinct_call_sites(self):
        lines = []

        def _rec(kind):
            def _fn(_msg):
                lines.append((kind, inspect.stack()[1].lineno))
            return _fn

        logger = SimpleNamespace(info=_rec("info"), warning=_rec("warning"))
        emit_guard_log(logger, "info", "a")
        emit_guard_log(logger, "warning", "b")
        emit_guard_log(logger, None, "c")
        self.assertEqual(len(lines), 2)
        self.assertNotEqual(lines[0][1], lines[1][1])
