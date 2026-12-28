# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for web.mission_stripes, mission_stripes_helpers, mission_runner, mission_replan, and mission_helpers."""

import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from ros_stubs import install_ros_stubs

install_ros_stubs()
from web import mission_runner as mr  # noqa: E402
from web import mission_stripes_helpers as msh  # noqa: E402
from web import mission_replan as mrp  # noqa: E402


def _make_mgr():
    mgr = MagicMock()
    mgr.meta = {"width": 40, "height": 40, "resolution": 0.05, "origin": [0.0, 0.0, 0.0]}
    mgr.latest_status = {"engaged": True, "amcl": [0.5, 0.5, 0.0], "odom": [0.5, 0.5, 0.0], "fuel_pct": 80.0, "raw_fuel_pct": 82.0, "fuel_valid": True, "ext_pwr": 0, "vac_rpm": 4000, "brush_rpm": 1200, "live_env_version": 0}
    mgr.last_amcl = [0.5, 0.5, 0.0]
    mgr.stack_mode = "nav"
    mgr.error_state = None
    mgr.last_preview = {"zones": [], "segments": [], "stats": {}}
    mgr.is_running.return_value = True
    mgr.get_live_state.side_effect = lambda force=False: {"status": dict(mgr.latest_status), "nav_state": "done:4"}
    mgr.call_driver.return_value = {"success": True, "motion": {"distance_m": 1.0, "stop_count": 0, "stops_per_min": 0.0, "stopped_pct": 0.0, "smoothness_grade": "A"}}
    mgr.sync_keepout_mask.return_value = {"nav2_reload_ok": True}
    mgr.dock_with_reconnect.return_value = {"success": True, "message": "docked"}
    mgr.save_mapping.return_value = {"success": True}
    mgr.engage.return_value = {"success": True}
    mgr.disengage.return_value = {"success": True}
    mgr.capture_snapshot.return_value = {"pose": [0.5, 0.5, 0.0]}
    mgr.zones_mgr.get_all.return_value = {"cleaning_zones": [{"id": "lr", "name": "LR", "polygon": [[0, 0], [3, 0], [3, 3]]}], "keepout_zones": [], "brush_off_zones": []}
    return mgr


def _sample_zp(with_fl=True):
    fl = [[{"x": 0.6, "y": 0.6, "yaw": 0.0, "phase": "furniture", "action": "drive"}]] if with_fl else []
    return {
        "zone_id": "lr", "zone_name": "LR", "polygon": [[0, 0], [3, 0], [3, 3]],
        "edge_waypoints": [{"x": 0.2, "y": 0.2, "yaw": 0.0, "phase": "edge", "action": "drive"}, {"x": 1.2, "y": 0.2, "yaw": 0.0, "phase": "edge", "action": "drive"}],
        "furniture_edge_waypoints": fl,
        "stripe_waypoints": [
            {"x": 0.5, "y": 0.5, "yaw": 0.0, "phase": "stripe", "action": "drive", "run_id": 1},
            {"x": 1.5, "y": 0.5, "yaw": 0.0, "phase": "stripe", "action": "drive", "run_id": 1},
            {"x": 1.5, "y": 0.5, "yaw": 1.57, "phase": "stripe", "action": "rotate"},
        ],
    }


class MissionStripesHelpersTests(unittest.TestCase):
    def test_pure_stripe_and_finalize_helpers(self):
        self.assertEqual(msh.fault_code_from_msg("uart lost"), "UART_OFFLINE")
        self.assertEqual(msh.fault_code_from_msg("dock failed"), "DOCK_FAILED")
        self.assertIsNone(msh.fault_code_from_msg("other"))
        self.assertTrue(msh.is_remap_stack({"remap_mode": True}, MagicMock()))
        mgr = _make_mgr()
        self.assertTrue(msh.try_checkpoint_mapping(mgr))
        mgr.checkpoint_mapping.side_effect = RuntimeError("fail")
        self.assertFalse(msh.try_checkpoint_mapping(mgr))
        mgr.checkpoint_mapping.side_effect = None
        self.assertTrue(msh.q_loop_failed("fault"))
        self.assertFalse(msh.q_loop_failed("ok"))
        self.assertTrue(msh.empty_replan_candidates(False, [], []))
        self.assertTrue(msh.is_clean_stripe_done("brush_snag"))
        self.assertTrue(msh.is_brush_snag_retry("brush_snag", {"snag_tries": 0}))
        self.assertFalse(msh.is_brush_snag_retry("brush_snag", {"snag_tries": 1}))
        self.assertEqual(msh.live_pose_xy_from_status({"amcl": [1.0, 2.0, 0.0]}), (1.0, 2.0))
        self.assertIsNone(msh.live_pose_xy_from_status({}))

        rs = {"remap_mode": True, "remap_auto_save": True, "entered_any_zone": True, "final_state": "done", "final_msg": "Done"}
        msh.finalize_remap_no_save(mgr, dict(rs))
        msh.finalize_remap_auto_save(mgr, dict(rs))
        mgr.save_mapping.return_value = {"success": False, "message": "disk"}
        rs_fail = dict(rs)
        msh.finalize_remap_auto_save(mgr, rs_fail)
        self.assertTrue(rs_fail["preserve_remap_stack"])
        mgr.save_mapping.return_value = {"success": True}
        msh.finalize_remap_undocked_save(mgr, dict(rs), "no dock")
        rs_und = dict(rs)
        msh.finalize_remap_save_impl(mgr, rs_und, False, "no dock", lambda r, a: None)
        self.assertIn("2cm map saved", rs_und["final_msg"])
        msh.record_dock_success(mgr, dict(rs, remap_mode=False), lambda *a, **k: None)
        msh.record_dock_failure(mgr, dict(rs, remap_mode=False), {"message": "miss"}, lambda *a, **k: None)
        mgr.get_logger().warning.assert_called()


class MissionRunnerAndStripesTests(unittest.TestCase):
    def test_start_cancel_clear_error_and_full_run(self):
        mgr = _make_mgr()
        runner = mr.CleanMissionRunner(mgr)
        self.assertEqual(runner.get_status()["state"], "idle")
        self.assertFalse(runner.clear_error())
        runner.state = "fault"
        self.assertTrue(runner.clear_error())

        plan = {"zone_plans": [_sample_zp(with_fl=True)], "segments": [[0, 0, "furniture", "lr"], [0, 0, "stripe", "lr"]], "stats": {"furniture_loop_count": 1}}
        with patch("web.mission_runner.plan_coverage", return_value=plan), \
             patch("web.mission_runner.os.path.exists", return_value=False), \
             patch("web.mission_stripes.time.sleep", return_value=None), \
             patch.object(runner, "_wait_nav_done", return_value="done:4"), \
             patch.object(runner, "_clear_ephemeral_live_env"):
            res = runner.start(zone_ids=["lr"], skip_furniture_loops=True)
            self.assertTrue(res["success"])
            self.assertEqual(plan["stats"]["furniture_loop_count"], 0)
            runner.thread.join(timeout=10.0)
        st = runner.get_status()
        self.assertEqual(st["state"], "done")
        self.assertIn("lr", st["completed_zones"])
        mgr.diag.save_run.assert_called_once()
        runner.cancel()

    def test_furniture_loops_stripes_fault_and_replan(self):
        mgr = _make_mgr()
        runner = mr.CleanMissionRunner(mgr)
        zp = _sample_zp(with_fl=True)
        rs = runner._init_run_state([zp], True, True, True)
        with patch.object(runner, "_wait_nav_done", return_value="done:4"), \
             patch("web.mission_stripes.zone_needs_live_replan", return_value=(False, "s0")):
            rem_st, ok = runner._run_furniture_loops(rs, zp, 0, zp["furniture_edge_waypoints"], zp["stripe_waypoints"])
            self.assertTrue(ok)
            self.assertTrue(runner._run_zone_stripes(rs, zp, 0, rem_st))
        # Brush snag retry and non-ok stripe handling
        ctx = {"idx": 0, "consec_fail": 0, "rec_tries": 0, "snag_tries": 0}
        self.assertTrue(runner._handle_stripe_result(rs, ctx, "brush_snag", 3, "LR"))
        self.assertEqual(ctx["snag_tries"], 1)
        self.assertTrue(runner._handle_stripe_result(rs, ctx, "timeout", 3, "LR", next_idx=1))
        self.assertEqual(ctx["consec_fail"], 1)
        with patch.object(runner, "_recover_disconnect", return_value=False):
            self.assertFalse(runner._handle_stripe_result(rs, ctx, "fault", 3, "LR"))
        self.assertFalse(runner._handle_stripe_result(rs, ctx, "cancelled", 3, "LR"))

    def test_mission_helpers_motors_battery_and_reconnect(self):
        mgr = _make_mgr()
        runner = mr.CleanMissionRunner(mgr)
        runner._motors_desired_on, runner._motors_last_change_ts = False, 0.0
        runner._last_good_fuel_pct, runner._low_batt_streak = 0.0, 0
        runner._eco_off_s, runner._eco_off_since, runner._motor_zero_since = 0.0, None, 0.0
        runner._set_clean_motors(True, True, True, reason="start", force=True)
        self.assertTrue(runner._motors_desired_on)
        runner._set_clean_motors(False, True, True, reason="eco", force=True)
        self.assertFalse(runner._motors_desired_on)
        # Rearm when RPM drops while desired ON
        runner._motors_desired_on = True
        runner._motors_last_change_ts = time.monotonic() - 10.0
        runner._check_rearm_clean_motors({"vac_rpm": 0, "brush_rpm": 0}, True, True, at_wp_start=True)
        self.assertGreater(mgr.call_driver.call_count, 0)

        # Battery recharge decision & glitch filter
        need, msg = runner._needs_recharge({"fuel_pct": 15.0, "raw_fuel_pct": 20.0, "fuel_valid": True, "amcl": [3.0, 0.0, 0.0]}, 0.0)
        self.assertTrue(need)
        self.assertIn("fuel=15%", msg)
        runner._last_good_fuel_pct, runner._low_batt_streak = 55.0, 0
        self.assertTrue(runner._is_battery_drop_glitch({"fuel_pct": 10.0, "raw_fuel_pct": 15.0, "fuel_valid": True}, True))
        self.assertTrue(runner._recharge_ready("off", 0.0, 80.0, 80.0, elapsed_s=200.0))
        self.assertFalse(runner._recharge_ready("on", 500.0, 60.0, 80.0, elapsed_s=200.0))
        runner._low_batt_streak = 3
        with patch.object(runner, "_prep_dock_for_recharge", return_value=True), \
             patch.object(runner, "_wait_until_recharged", return_value=True), \
             patch.object(runner, "_ensure_engaged", return_value=True), \
             patch.object(runner, "_undock_if_on_dock", return_value=True):
            st, _ts, did_rc = runner._maybe_recharge({"fuel_pct": 15.0, "raw_fuel_pct": 20.0, "fuel_valid": True, "amcl": [1.0, 0.0, 0.0]}, 0.0, True, [], True, True, seg_kind="stripes", seg_label="LR")
            self.assertEqual((st, did_rc), ("ok", True))

        # Disconnect recovery blocked by wheel_drops and happy path
        mgr.latest_status["wheel_drops"] = True
        self.assertFalse(runner._recover_disconnect("test"))
        mgr.latest_status["wheel_drops"] = False
        with patch.object(runner, "_ensure_engaged", return_value=True):
            self.assertTrue(runner._recover_disconnect("test", rearm_clean=True, profile="clean"))

    def test_mission_replan_chain_splice_and_live_diff(self):
        mgr = _make_mgr()
        runner = mr.CleanMissionRunner(mgr)
        straight = [
            {"x": 0.0, "y": 0.0, "yaw": 0.0, "phase": "edge", "action": "drive"},
            {"x": 0.5, "y": 0.0, "yaw": 0.0, "phase": "edge", "action": "drive"},
            {"x": 1.0, "y": 0.0, "yaw": 0.0, "phase": "edge", "action": "drive"},
            {"x": 1.0, "y": 0.5, "yaw": 1.57, "phase": "edge", "action": "drive"},
        ]
        t_idx, via, end_c = runner._chain_straight_drive_run(straight, 0)
        self.assertEqual(t_idx, 2)
        self.assertFalse(end_c)
        self.assertIsNotNone(via)
        self.assertEqual(runner._advance_after_skipped_corner([{"corner": "inside"}, {"action": "reverse"}, {"action": "drive"}], 0), 2)

        ring = [{"x": 0.0, "y": 0.0, "phase": "edge", "action": "drive"}, {"x": 1.0, "y": 0.0, "phase": "edge", "action": "drive"}, {"x": 1.0, "y": 1.0, "phase": "edge", "action": "drive"}, {"x": 0.0, "y": 1.0, "phase": "edge", "action": "drive"}, {"x": 0.0, "y": 0.0, "phase": "edge", "action": "drive"}]
        tail = runner._splice_mid_edge_replan(ring, 1, ring, (1.0, 0.0), (0.0, 0.0))
        self.assertGreaterEqual(len(tail), 2)
        self.assertEqual(mrp._wrap_diff(0.0, 0.0), 0.0)
        self.assertAlmostEqual(mrp._polyline_len(ring[:3]), 2.0, places=3)
        with patch("web.mission_replan.plan_coverage", return_value={"zone_plans": [_sample_zp()], "segments": [[0, 0, "edge", "lr"]]}):
            z_new = runner._replan_single_zone("lr", (0.5, 0.5))
            self.assertEqual(z_new["zone_id"], "lr")


if __name__ == "__main__":
    unittest.main()
