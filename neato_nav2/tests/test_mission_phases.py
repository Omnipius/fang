# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for web.mission_phases, web.mission_phases_helpers, and web.mission_phase_helpers."""

import threading
import unittest
from unittest.mock import MagicMock, patch

from ros_stubs import install_ros_stubs

install_ros_stubs()
from web import mission_phase_helpers as mph  # noqa: E402
from web import mission_phases as mp  # noqa: E402
from web import mission_phases_helpers as mphs  # noqa: E402


class _FakeRunner(mp.MissionPhasesMixin):
    def __init__(self, status=None, nav_done="done:4"):
        self.lock = threading.Lock()
        self.cancel_ev = threading.Event()
        self.mgr = MagicMock()
        self.mgr.meta = {"width": 40, "height": 40, "resolution": 0.05, "origin": [0.0, 0.0, 0.0]}
        self.mgr.latest_status = dict(status or {"engaged": True, "amcl": [1.0, 1.0, 0.0], "live_env_version": 0})
        self.mgr.is_running.return_value = True
        self.mgr.get_live_state.side_effect = lambda force=False: {"status": dict(self.mgr.latest_status), "nav_state": "idle"}
        self.mgr.call_driver.return_value = {"success": True, "status": "ok", "motion": {"dist_m": 0.5}}
        self.mgr.capture_snapshot.return_value = {"pose": [1.0, 1.0, 0.0]}
        self.mgr.last_preview = {"zones": [], "segments": []}
        self.active_phase = "edge"
        self.active_zone_id = "lr"
        self.phase_wp_seq = 0
        self.wp_index = 0
        self.wp_total = 10
        self.message = ""
        self._motors_desired_on = True
        self._nav_done_seq = [nav_done]
        self._blocked = False
        self._opened = False

    def _wait_nav_done(self, **kwargs):
        return self._nav_done_seq.pop(0) if len(self._nav_done_seq) > 1 else self._nav_done_seq[0]

    def _waypoint_blocked_by_live_env(self, wp, clearance_m=0.15):
        return self._blocked

    def _edge_waypoints_blocked_by_live_env(self, wps):
        return self._blocked

    def _edge_waypoints_opened_by_live_env(self, wps):
        return self._opened

    def _first_blocked_wp(self, wps, clearance_m=0.10):
        return wps[0] if (self._blocked and wps) else None

    def _chain_straight_drive_run(self, wps, idx, blocked_fn=None):
        return idx, None, wps[idx].get("corner") in ("inside", "outside")

    def _set_clean_motors(self, *args, **kwargs):
        self._motors_desired_on = bool(args[0])

    def _check_rearm_clean_motors(self, *args, **kwargs):
        pass

    def _record_tracker_from_status(self, *args, **kwargs):
        pass

    def _set_msg(self, txt):
        self.message = txt

    def _transit_timeout_for(self, tx, ty):
        return 30.0

    def _ensure_engaged(self, max_tries=2):
        return True

    def _recover_disconnect(self, *args, **kwargs):
        return False

    def _maybe_recharge(self, cur, leg_start_ts, dock_after, room_metrics, vacuum, brush, **kw):
        return ("ok", leg_start_ts, False)

    def _resume_to_waypoint(self, *args, **kwargs):
        return "ok"

    def _should_retry_edge_waypoint_via_live_map(self, *args, **kwargs):
        return False

    def _driver_drift_aborted(self, st):
        return False

    def _advance_after_skipped_corner(self, ring, target_idx):
        return target_idx + 1

    def _replan_single_zone(self, zid, c_xy):
        return {"zone_id": zid, "zone_name": "LR", "edge_waypoints": [{"x": 1.0, "y": 1.0, "yaw": 0.0, "phase": "edge"}, {"x": 2.0, "y": 1.0, "yaw": 0.0, "phase": "edge"}]}

    def _splice_mid_edge_replan(self, ring, ei, ewps, anchor, end_xy, max_extra_wps=65):
        return list(ewps)

    def _update_zone_preview_and_total(self, zone_plans, z_idx, new_zp, ring_override=None):
        zone_plans[z_idx] = new_zp

    def _recompute_total_steps(self, step_done, zone_plans, z_idx, rem_edge=0, floops=None, stripes=None):
        return max(1, step_done + rem_edge + len(floops or []) + len(stripes or []))


def _make_rs():
    tr = MagicMock()
    tr.is_segment_cleaned.return_value = False
    return {
        "tracker": tr, "vacuum": True, "brush": True, "dock_after": True,
        "leg_start_ts": 0.0, "room_metrics": [], "recharge_cycles": 0,
        "planned_env_ver": 0, "step_done": 0, "total_steps": 10,
        "zone_plans": [{"zone_id": "lr", "zone_name": "LR", "polygon": [[0, 0], [3, 0], [3, 3]], "edge_waypoints": [], "furniture_edge_waypoints": [], "stripe_waypoints": []}],
        "final_state": "done", "final_msg": "", "entered_any_zone": False,
    }


def _ring_wps():
    return [
        {"x": 0.0, "y": 0.0, "yaw": 0.0, "phase": "edge", "action": "drive"},
        {"x": 1.0, "y": 0.0, "yaw": 0.0, "phase": "edge", "action": "drive", "corner": "inside"},
        {"x": 1.0, "y": 0.0, "yaw": 0.0, "phase": "edge", "action": "reverse", "dist_m": 0.06},
        {"x": 1.0, "y": 0.0, "yaw": 1.57, "phase": "edge", "action": "rotate"},
        {"x": 1.0, "y": 1.0, "yaw": 1.57, "phase": "edge", "action": "drive"},
        {"x": 0.0, "y": 0.0, "yaw": 0.0, "phase": "edge", "action": "drive"},
    ]


class MissionPhaseHelperTests(unittest.TestCase):
    def test_pure_phase_helpers(self):
        wps = _ring_wps()
        self.assertEqual(mph.drive_phase_indices(wps, "edge"), [0, 1, 4, 5])
        self.assertEqual(mph.pick_splice_start_idx(wps, (1.0, 1.0), lambda o, idxs, a: idxs[0]), 0)
        self.assertEqual(mph.recharge_abort_info("remap_stop_save", "low", "LR")[0], "partial_low_batt")
        self.assertEqual(mph.recharge_abort_info("cancelled", "c", "LR")[0], "cancelled")
        self.assertEqual(mph.recharge_abort_info("error", "e", "LR")[0], "error")
        self.assertIsNone(mph.recharge_abort_info("ok", 0, "LR"))
        self.assertTrue(mph.is_safe_splice_anchor(wps[0], lambda _w: False, lambda _w, _p, tol_m=0.15: False, []))
        self.assertFalse(mph.is_safe_splice_anchor(wps[2], lambda _w: False, lambda _w, _p, tol_m=0.15: False, []))
        self.assertGreaterEqual(mph.edge_replan_max_len({"orig_ring_len": 10}, 10), 100)
        self.assertTrue(mph.can_final_dock({"final_state": "done", "dock_after": True}, False, False))
        self.assertFalse(mph.can_final_dock({"final_state": "fault", "dock_after": True}, False, False))
        self.assertIsNotNone(mph.disconnect_abort_reason((0.0, 0.0), {"ext_pwr": 1}))
        self.assertIsNotNone(mph.disconnect_abort_reason((0.0, 0.0), {"amcl": [2.0, 0.0, 0.0]}))
        self.assertIsNone(mph.disconnect_abort_reason((0.0, 0.0), {"amcl": [0.2, 0.0, 0.0]}))
        self.assertTrue(mph.should_skip_motor_off(False, False, 10.0, 12.0))
        self.assertFalse(mph.should_skip_motor_off(True, False, 10.0, 12.0))
        self.assertTrue(mph.should_skip_motor_off(False, True, 10.0, 12.0))
        self.assertEqual(mph.valid_fuel_percent(50.0), 50.0)
        self.assertIsNone(mph.valid_fuel_percent(0.0))
        self.assertEqual(mph.resume_goal_outcome("done:4", False), "ok")
        self.assertEqual(mph.resume_goal_outcome("timeout", True), "cancelled")
        self.assertEqual(len(mph.rotate_ring_to_entry(wps, 2)), len(wps))
        self.assertEqual(mph.recent_corner_xys(wps, 4, lookback=5), [(1.0, 0.0)])
        self.assertTrue(mph.tail_repeats_recent_corner(wps[1:3], [(1.0, 0.0)]))
        self.assertIsNotNone(mph.line_start_for_wp(wps, 4, wps[4], False))
        self.assertIsNone(mph.line_start_for_wp(wps, 0, wps[0], False))
        self.assertIsNotNone(mph.next_drive_wp(wps, 2))
        self.assertAlmostEqual(mph.edge_goal_yaw({"x": 1.0, "y": 1.0, "yaw": 0.0}, (0.0, 1.0)), 0.0, places=3)

    def test_phases_helpers_edge_utilities(self):
        wps = _ring_wps()
        self.assertEqual(mphs.plain_edge_indices(wps), [0, 4])
        self.assertEqual(mphs.drive_edge_indices(wps), [0, 1, 4])
        self.assertIn("Cancelled", mphs.entry_abort_msg("cancelled", "LR"))
        self.assertIn("offline", mphs.entry_abort_msg("fault", "LR"))
        self.assertIn("Fault", mphs.corner_abort_msg("fault", "LR", "rotate"))
        self.assertTrue(mphs.edge_retry_status_needed("timeout", (0.0, 0.0)))
        self.assertFalse(mphs.edge_retry_status_needed("done:4", (0.0, 0.0)))
        self.assertEqual(mphs.adjust_reverse_wp({"success": True, "recommended_back_m": 0.05}, {"dist_m": 0.08})["dist_m"], 0.05)
        self.assertEqual(mphs.adjust_reverse_wp({"success": True, "crept_m": 0.02}, {"dist_m": 0.06})["dist_m"], 0.07)
        self.assertEqual(mphs.adjust_reverse_wp({"success": False}, {"dist_m": 0.06})["dist_m"], 0.06)
        self.assertEqual(mphs.corner_action_req("rotate", {"yaw": 1.0})[0], "/internal/rotate")
        self.assertEqual(mphs.corner_action_req("reverse", {"dist_m": 0.05})[0], "/internal/move")
        self.assertEqual(mphs.corner_recovery_status(threading.Event(), {"status": "fault"}), "fault")
        self.assertEqual(mphs.corner_recovery_status(threading.Event(), {"status": "ok"}), "ok")
        self.assertIsNone(mphs.fallback_anchor([(1, 1)], (0, 0)))
        self.assertEqual(mphs.fallback_anchor([], (0, 0)), (0, 0))
        self.assertTrue(mphs.ring_entry_terminal("cancelled"))
        self.assertFalse(mphs.ring_entry_terminal("done:4"))
        self.assertEqual(mphs.edge_timeout_s(2.0), 100.0)
        self.assertEqual(mphs.edge_fault_reason(type("_M", (), {"latest_status": {"wheel_drops": True}})()), "wheel_drop")
        self.assertEqual(mphs.edge_fault_reason(type("_M", (), {"latest_status": {"wheel_drops": False}})()), "offline")
        self.assertEqual(mphs.stripe_entry_cands(wps, {"amcl": [1.0, 1.0, 0.0]})[0], 4)


class MissionPhasesMixinTests(unittest.TestCase):
    def test_quick_edge_loops_and_corner_actions(self):
        r, rs = _FakeRunner(), _make_rs()
        fl = [
            {"x": 0.5, "y": 0.5, "yaw": 0.0, "phase": "furniture", "action": "drive"},
            {"x": 0.5, "y": 0.5, "yaw": 1.57, "phase": "furniture", "action": "rotate"},
            {"x": 0.5, "y": 0.5, "yaw": 1.57, "phase": "furniture", "action": "reverse", "dist_m": 0.05},
        ]
        done_loops = []
        self.assertEqual(r._run_quick_edge_loops([fl], "LR", rs["tracker"], True, True, rs=rs, on_loop_done=done_loops.append), "ok")
        self.assertEqual(len(done_loops), 1)
        r.mgr.call_driver.assert_any_call("POST", "/internal/rotate", {"yaw": 1.57, "wait_scan": True}, timeout=28.0)
        r.mgr.call_driver.assert_any_call("POST", "/internal/move", {"dist_m": -0.05, "speed_mps": 0.06, "stop_on_ir_falloff": False}, timeout=15.0)
        r._nav_done_seq = ["fault"]
        self.assertEqual(r._run_quick_edge_loops([fl], "LR", rs["tracker"], True, True, rs=rs, on_loop_done=done_loops.append), "fault")
        self.assertEqual(len(done_loops), 1)
        r._nav_done_seq = ["done:4"]
        r._nav_done_seq = ["brush_snag", "done:4"]
        self.assertEqual(r._exec_quick_edge_drive([fl[0]], 0, "LR", rs["tracker"], True, True)[0], "done:4")
        self.assertEqual(r._exec_quick_edge_drive_wp(fl[0], rs["tracker"], True, True), "done:4")
        r._blocked = True
        self.assertEqual(r._exec_quick_edge_drive_wp(fl[0], rs["tracker"], True, True), "ok")
        r.cancel_ev.set()
        self.assertEqual(r._run_corner_action_with_recovery(rs, "rotate", fl[1], "E", "LR"), "cancelled")

    def test_pre_zone_enter_ring_and_mid_edge_replan(self):
        r, rs = _FakeRunner(), _make_rs()
        zp = dict(rs["zone_plans"][0], edge_waypoints=_ring_wps())
        with patch("web.mission_phases.zone_needs_live_replan", return_value=(False, "s0")):
            zp2, ok = r._pre_zone_prepare(rs, zp, 0)
            self.assertTrue(ok)
            self.assertEqual(zp2["zone_id"], "lr")
        with patch("web.mission_phases.zone_needs_live_replan", return_value=(True, "s1")), \
             patch("web.mission_phases.replan_or_patch_zone", return_value=zp):
            r.mgr.latest_status["live_env_version"] = 1
            self.assertEqual(r._maybe_pre_zone_replan(rs, zp, 0, r.mgr.latest_status)["_planned_env_ver"], 1)

        idx, ok = r._enter_zone_edge(rs, _ring_wps(), "LR")
        self.assertTrue(ok)
        self.assertEqual(idx, 0)
        ok_s, cont_s = r._enter_zone_stripes_fallback(rs, _ring_wps(), "LR")
        self.assertTrue(ok_s and cont_s)

        r.mgr.latest_status["live_env_version"] = 0
        with patch("web.mission_phases.zone_needs_live_replan", return_value=(False, "s0")):
            floops, stripes, ok_ring = r._run_edge_ring(rs, zp, 0, _ring_wps(), 0)
            self.assertTrue(ok_ring)
            self.assertEqual((floops, stripes), ([], []))
            self.assertGreaterEqual(rs["step_done"], 5)

        r.mgr.latest_status["live_env_version"] = 2
        r._blocked = True
        with patch("web.mission_phases.zone_needs_live_replan", return_value=(True, "s2")), \
             patch("web.mission_phases.try_local_edge_replan", return_value=None):
            ectx = mphs.build_edge_replan_ctx(_ring_wps(), zp, rs, 0, mp.ReplanGuard)
            new_ring, new_zp = r._maybe_replan_edge_step(rs, ectx, _ring_wps(), 0, r.mgr.latest_status, "lr", 0, zp["polygon"], [0.0, 0.0, 0.0])
            self.assertIsNotNone(new_zp)
            self.assertEqual(len(new_ring), 2)

        r._nav_done_seq = ["timeout"]
        st, ok_ret = r._send_edge_goal_with_retry(rs, _ring_wps()[0], (0.0, 0.0), None, 1.0, "LR", "edging LR")
        self.assertTrue(ok_ret)
        self.assertEqual(st, "timeout")
        r._nav_done_seq = ["cancelled"]
        st_c, ok_c = r._send_edge_goal_with_retry(rs, _ring_wps()[0], (0.0, 0.0), None, 1.0, "LR", "edging LR")
        self.assertFalse(ok_c)
        self.assertEqual(st_c, "cancelled")


if __name__ == "__main__":
    unittest.main()
