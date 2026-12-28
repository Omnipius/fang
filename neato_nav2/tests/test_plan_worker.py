# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for the planning subprocess worker and fallback behavior."""

import os
import unittest
from unittest.mock import MagicMock, patch

from web import plan_worker


class PlanWorkerTests(unittest.TestCase):
    def test_monkeypatched_plan_fn_runs_in_process(self):
        mock_fn = MagicMock(return_value={"zone_plans": [], "stats": {}})
        out = plan_worker.run_plan_coverage(mock_fn, [], {"resolution": 0.05, "origin": [0, 0, 0]})
        self.assertEqual(out, {"zone_plans": [], "stats": {}})
        mock_fn.assert_called_once()

    def test_in_process_env_bypasses_pool(self):
        with patch.dict(os.environ, {"NEATO_PLAN_IN_PROCESS": "1"}):
            with patch.object(plan_worker, "_get_pool", side_effect=AssertionError("pool must not be called")):
                out = plan_worker.run_plan_coverage(plan_worker._ORIG_PLAN_COVERAGE, [], {"resolution": 0.05, "origin": [0, 0, 0]})
        self.assertEqual(out["zone_plans"], [])

    def test_custom_kin_loader_bypasses_pool(self):
        mock_plan = MagicMock(return_value={"zone_plans": []})
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NEATO_PLAN_IN_PROCESS", None)
            with patch.object(plan_worker, "_ORIG_PLAN_COVERAGE", mock_plan), \
                 patch.object(plan_worker, "_get_pool", side_effect=AssertionError("pool must not be called")):
                out = plan_worker.run_plan_coverage(mock_plan, [], {"resolution": 0.05, "origin": [0, 0, 0]}, kin_loader=lambda: {})
        self.assertEqual(out["zone_plans"], [])

    def test_pool_failure_falls_back_in_process(self):
        bad_pool = MagicMock()
        bad_pool.submit.side_effect = OSError("pool boom")
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NEATO_PLAN_IN_PROCESS", None)
            with patch.object(plan_worker, "_get_pool", return_value=bad_pool):
                out = plan_worker.run_plan_coverage(plan_worker._ORIG_PLAN_COVERAGE, [], {"resolution": 0.05, "origin": [0, 0, 0]})
        self.assertEqual(out["zone_plans"], [])

    def test_worker_empty_zones_and_sim_env_bypass(self):
        with patch.dict(os.environ, {"NEATO_PLAN_IN_PROCESS": "1"}):
            res = plan_worker._worker_plan_coverage([], {"resolution": 0.05, "origin": [0, 0, 0]}, {})
            self.assertEqual(res["zone_plans"], [])
            mock_sim = MagicMock(return_value={"ok": True})
            self.assertEqual(plan_worker.run_simulate_plan(mock_sim, {}, "", {}), {"ok": True})

    def test_domain_error_propagates_without_pool_shutdown(self):
        bad_pool = MagicMock()
        bad_pool.submit.side_effect = ValueError("invalid zone")
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NEATO_PLAN_IN_PROCESS", None)
            with patch.object(plan_worker, "_get_pool", return_value=bad_pool), \
                 patch.object(plan_worker, "shutdown_plan_worker") as mock_sd:
                with self.assertRaises(ValueError):
                    plan_worker.run_plan_coverage(plan_worker._ORIG_PLAN_COVERAGE, [], {"resolution": 0.05, "origin": [0, 0, 0]})
                mock_sd.assert_not_called()

    def test_submit_shutdown_runtime_error_falls_back_in_process(self):
        bad_pool = MagicMock()
        bad_pool.submit.side_effect = RuntimeError("cannot schedule new futures after shutdown")
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NEATO_PLAN_IN_PROCESS", None)
            with patch.object(plan_worker, "_get_pool", return_value=bad_pool):
                out = plan_worker.run_plan_coverage(plan_worker._ORIG_PLAN_COVERAGE, [], {"resolution": 0.05, "origin": [0, 0, 0]})
        self.assertEqual(out["zone_plans"], [])
