# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for edge-following detours, tangent-arc rejoins, and waypoint retries."""

import threading
import time
import types
import unittest

import numpy as np

from driver_fixtures import FakeClock, make_behavior_driver
from ros_stubs import install_ros_stubs

GoalStatus = install_ros_stubs()
import vacra_driver  # noqa: E402
import web_status  # noqa: E402


def _suppressed_rejoin_blocked(pts, lookahead_m=1.1):
    is_bad = bool(pts) and pts[0][0] == 0.70 and len(pts) == 3 and pts[1][0] == 0.16
    return (True, 0.55, 8) if is_bad else (False, 0.0, 0)


def _mock_stripe_pair(stripe_calls: list, second_path: list):
    stripe_calls[0] += 1
    return [] if stripe_calls[0] == 1 else second_path


def _make_suppressed_rejoin_driver():
    drv = make_behavior_driver()
    drv.amcl_pose = [0.70, 19.00, -1.57]
    drv._last_scan_ts = 1.0
    stripe_calls = [0]
    second = [(0.70, 18.50), (0.16, 18.10), (0.16, 16.50)]
    drv._build_stripe_line_path = lambda ls, goal, **k: _mock_stripe_pair(stripe_calls, second)
    drv._plan_with_recovery = lambda *a, **k: [(0.70, 19.00), (0.70, 18.20), (0.16, 16.50)]
    drv._compute_global_path = lambda *a, **k: [(0.70, 18.50), (1.10, 18.30), (0.70, 17.70), (0.16, 16.50)]
    drv._path_blocked_by_scan = _suppressed_rejoin_blocked
    return drv


def _mark_rejoin_pose(drv, flags: dict, key: str, pose: list):
    if not flags[key]:
        flags[key], drv.amcl_pose = True, pose


def _advance_rejoin_later(drv, n: int, elapsed: float, flags: dict):
    if n >= 4 and elapsed >= 8.0:
        drv.reached_ev.set()
    elif n == 3 and elapsed >= 6.0:
        _mark_rejoin_pose(drv, flags, "cleared", [0.70, 17.70, -1.57])


def _advance_rejoin_state(drv, sent: list, elapsed: float, flags: dict):
    drv._last_telem_ts = time.monotonic()
    n = len(sent)
    if n == 1:
        _mark_rejoin_pose(drv, flags, "moved", [0.70, 18.60, -1.57])
    elif n == 2 and elapsed >= 3.0:
        drv._last_scan_ts += 1.0
    else:
        _advance_rejoin_later(drv, n, elapsed, flags)


def _wait_step_and_check(drv, clk, hook, timeout=0.35):
    hook(clk)
    if drv.reached_ev.is_set():
        return True
    clk.advance(timeout or 0.35)
    return drv.reached_ev.is_set()


def _send_and_set_when_two(drv, sent: list, val):
    sent.append(val)
    if len(sent) >= 2:
        drv.reached_ev.set()


def _rejoin_lockout_hook(drv, clk, sent_times: list, moved: list):
    drv._last_telem_ts = clk.now
    if sent_times and not moved[0]:
        moved[0] = True
        drv.amcl_pose = [0.40, 17.80, -1.57]


def _rejoin_clear_wait_hook(drv, clk, sent_times: list, moved: list):
    drv._last_telem_ts = clk.now
    if sent_times and not moved[0] and (clk.now - sent_times[0]) >= 4.2:
        moved[0] = True
        drv.amcl_pose = [0.60, 18.70, -1.57]


def _widening_wait_hook(drv, clk, t0: float):
    drv._last_telem_ts = clk.now
    if (clk.now - t0) >= 6.8:
        drv.reached_ev.set()


def _suppressed_send(drv, sent: list, pts):
    sent.append(pts)
    if len(sent) == 2:
        drv.amcl_pose = [0.70, 18.50, -1.57]
        drv._last_scan_ts = time.monotonic() + 1.0


def _proactive_wait_hook(drv, clk, calls: list):
    drv._last_telem_ts, drv._last_scan_ts = clk.now, clk.now + 1.0
    if calls[0] >= 6:
        drv.reached_ev.set()


class EdgeDetourAndRejoinTests(unittest.TestCase):
    def test_edge_detour_accepts_wall_rejoin_and_rejects_cross_room_joyride(self):
        drv = make_behavior_driver()
        sofa_rejoin = [(0.37, 15.36), (0.50, 15.74), (1.48, 14.02)]
        self.assertTrue(drv._edge_detour_acceptable(sofa_rejoin, (0.37, 15.36), (1.48, 14.02), (0.37, 14.02)))
        west_joyride = [(0.61, 19.20), (1.35, 19.17), (2.60, 18.16), (1.50, 17.90), (0.16, 17.78)]
        self.assertFalse(drv._edge_detour_acceptable(west_joyride, (0.61, 19.20), (0.16, 17.78), (0.16, 19.05)))
        wide_detour = [(0.56, 19.13), (1.89, 18.50), (0.16, 18.68)]
        self.assertFalse(drv._edge_detour_acceptable(wide_detour, (0.56, 19.13), (0.16, 18.68), (0.16, 19.05)))

    def test_edge_mode_actively_rejoins_ideal_wall_line(self):
        drv = make_behavior_driver()
        drv.amcl_pose = [0.40, 18.20, -1.57]
        drv._last_scan_ts = 0.0
        stripe_calls = [0]

        def _mock_stripe(ls, goal, **k):
            stripe_calls[0] += 1
            return [] if stripe_calls[0] == 1 else [(0.40, 18.20), (0.16, 17.80), (0.16, 16.50)]

        drv._build_stripe_line_path = _mock_stripe
        drv._plan_with_recovery = lambda *a, **k: [(0.40, 18.20), (0.40, 17.50), (0.16, 16.50)]
        sent_paths = []

        def _mock_send_path(pts, yaw, has_yaw):
            sent_paths.append(pts)
            if len(sent_paths) >= 2:
                drv.reached_ev.set()

        with FakeClock() as clk:
            drv._last_telem_ts = clk.now
            drv._send_path_to_esp = _mock_send_path
            drv.reached_ev.wait = lambda timeout=0.35: (clk.advance(timeout or 0.35), drv.reached_ev.is_set())[1]
            st = drv.execute_path_goal(0.16, 16.50, -1.57, has_yaw=False, line_start=[0.16, 19.05], timeout_s=10.0)
        self.assertEqual(st, GoalStatus.STATUS_SUCCEEDED)
        self.assertEqual(len(sent_paths), 2)
        self.assertTrue(any("Rejoining ideal edge wall line" in m for _, m in drv._logger.msgs))

    def test_edge_detour_accepts_corner_bypasses_and_rejects_cross_room_joyrides(self):
        drv = make_behavior_driver()
        tree_bypass = [(4.46, 16.58), (3.62, 17.50), (3.62, 18.50), (4.22, 19.29), (4.74, 19.29)]
        self.assertTrue(drv._edge_detour_acceptable(tree_bypass, (4.46, 16.58), (4.74, 19.29), (4.74, 16.58)))
        chair_bypass = [(0.23, 15.02), (0.80, 15.02), (1.20, 14.50), (0.16, 14.06)]
        self.assertTrue(drv._edge_detour_acceptable(chair_bypass, (0.23, 15.02), (0.16, 14.06), (0.16, 15.02)))
        west_joyride = [(0.61, 19.20), (1.35, 19.17), (2.60, 18.16), (1.50, 17.90), (0.16, 17.78)]
        self.assertFalse(drv._edge_detour_acceptable(west_joyride, (0.61, 19.20), (0.16, 17.78), (0.16, 19.05)))
        wide_detour = [(0.56, 19.13), (1.89, 18.50), (0.16, 18.68)]
        self.assertFalse(drv._edge_detour_acceptable(wide_detour, (0.56, 19.13), (0.16, 18.68), (0.16, 19.05)))

    def test_edge_mode_rejoins_wall_without_long_post_recovery_lockout(self):
        drv = make_behavior_driver()
        drv.amcl_pose, drv._last_scan_ts = [0.40, 18.20, -1.57], 0.0
        stripe_calls, sent_times, moved = [0], [], [False]
        second = [(0.40, 18.20), (0.16, 17.80), (0.16, 16.50)]
        drv._build_stripe_line_path = lambda ls, g, **k: _mock_stripe_pair(stripe_calls, second)
        drv._plan_with_recovery = lambda *a, **k: [(0.40, 18.20), (0.40, 17.50), (0.16, 16.50)]
        drv._send_path_to_esp = lambda pts, yaw, has_yaw: _send_and_set_when_two(drv, sent_times, time.monotonic())
        with FakeClock() as clk:
            drv._last_telem_ts = clk.now
            drv.reached_ev.wait = lambda timeout=0.35: _wait_step_and_check(drv, clk, lambda c: _rejoin_lockout_hook(drv, c, sent_times, moved), timeout)
            st = drv.execute_path_goal(0.16, 16.50, -1.57, has_yaw=False, line_start=[0.16, 19.05], timeout_s=10.0)
        self.assertEqual(st, GoalStatus.STATUS_SUCCEEDED)
        self.assertEqual(len(sent_times), 2)
        self.assertLess(sent_times[1] - sent_times[0], 5.5)

    def test_edge_rejoin_returns_to_wall_on_tangent_arc_without_wall_dive(self):
        drv = make_behavior_driver()
        drv.amcl_pose = [0.40, 14.95, -1.57]
        drv._last_scan_ts = 0.0
        smap = {
            "h": 40, "w": 40, "res": 0.05, "ox": 0.0, "oy": 13.5,
            "free": np.ones((40, 40), dtype=bool),
            "dist_map": np.full((40, 40), 0.50, dtype=np.float32),
        }
        drv._get_live_plan_map = lambda s: smap
        drv._load_static_map = lambda: smap
        drv._path_blocked_by_scan = lambda pts, lookahead_m=1.25: (False, 0.0, 0)
        pts = vacra_driver.VacRaDriver._build_stripe_line_path(drv, (0.163, 15.0), (0.163, 14.0))
        self.assertTrue(pts)
        self.assertLessEqual(pts[-1][0], 0.175, pts)

    def test_edge_detour_rejects_cross_room_joyride_when_start_is_upstream_of_segment(self):
        drv = make_behavior_driver()
        egregious = [(0.584, 19.156), (1.581, 18.930), (2.064, 18.554), (1.747, 17.205), (0.150, 15.950)]
        self.assertFalse(drv._edge_detour_acceptable(egregious, (0.584, 19.156), (0.163, 15.926), (0.163, 16.849)))
        tree_bypass = [(4.46, 16.58), (3.62, 17.50), (3.62, 18.50), (4.22, 19.29), (4.74, 19.29)]
        self.assertTrue(drv._edge_detour_acceptable(tree_bypass, (4.46, 16.58), (4.74, 19.29), (4.74, 16.58)))
        chair_bypass = [(0.23, 15.02), (0.80, 15.02), (1.20, 14.50), (0.16, 14.06)]
        self.assertTrue(drv._edge_detour_acceptable(chair_bypass, (0.23, 15.02), (0.16, 14.06), (0.16, 15.02)))
        sofa_rejoin = [(0.37, 15.36), (0.50, 15.74), (1.48, 14.02)]
        self.assertTrue(drv._edge_detour_acceptable(sofa_rejoin, (0.37, 15.36), (1.48, 14.02), (0.37, 14.02)))

    def test_edge_rejoin_waits_until_robot_clears_obstacle_detour_start(self):
        drv = make_behavior_driver()
        drv.amcl_pose, drv._last_scan_ts = [0.60, 19.10, -1.57], 0.0
        stripe_calls, sent_times, moved = [0], [], [False]
        second = [(0.60, 18.70), (0.16, 18.30), (0.16, 16.85)]
        drv._build_stripe_line_path = lambda ls, g, **k: _mock_stripe_pair(stripe_calls, second)
        drv._plan_with_recovery = lambda *a, **k: [(0.60, 19.10), (0.60, 18.40), (0.16, 16.85)]
        drv._send_path_to_esp = lambda pts, yaw, has_yaw: _send_and_set_when_two(drv, sent_times, time.monotonic())
        with FakeClock() as clk:
            drv._last_telem_ts = clk.now
            drv.reached_ev.wait = lambda timeout=0.35: _wait_step_and_check(drv, clk, lambda c: _rejoin_clear_wait_hook(drv, c, sent_times, moved), timeout)
            st = drv.execute_path_goal(0.16, 16.85, -1.57, has_yaw=False, line_start=[0.16, 19.05], timeout_s=10.0)
        self.assertEqual(st, GoalStatus.STATUS_SUCCEEDED)
        self.assertEqual(len(sent_times), 2)
        dt = sent_times[1] - sent_times[0]
        self.assertGreaterEqual(dt, 2.8, f"Rejoined too early ({dt:.2f}s)")
        self.assertLess(dt, 5.5, f"Should rejoin promptly ({dt:.2f}s)")

    def test_edge_goal_follows_nav2_detour_to_original_waypoint_and_only_skips_when_unreachable(self):
        self._assert_follows_bypass([4.46, 16.58, 1.57], (4.74, 19.29), [4.74, 16.58], [(4.46, 16.58), (2.80, 17.50), (2.80, 19.00), (4.74, 19.29)])
        self._assert_follows_bypass([0.23, 15.02, -1.57], (0.16, 14.06), [0.16, 15.02], [(0.23, 15.02), (1.80, 15.02), (1.80, 14.06), (0.16, 14.06)])
        drv3 = make_behavior_driver()
        drv3.amcl_pose = [0.23, 15.02, -1.57]
        drv3._build_stripe_line_path = lambda *a, **k: []
        drv3._plan_with_recovery = lambda *a, **k: []
        self.assertEqual(drv3.execute_path_goal(0.16, 14.06, -1.57, has_yaw=False, line_start=[0.16, 15.02], timeout_s=5.0), GoalStatus.STATUS_ABORTED)
        self._assert_third_tap_skip_semantics()

    def _assert_follows_bypass(self, start_pose: list, goal_xy: tuple, line_start: list, path: list):
        drv = make_behavior_driver()
        drv.amcl_pose = list(start_pose)
        drv._last_scan_ts = 0.0
        drv._build_stripe_line_path = lambda *a, **k: []
        drv._plan_with_recovery = lambda *a, **k: path
        sent = []
        drv._send_path_to_esp = lambda pts, yaw, has_yaw: (sent.append(pts), drv.reached_ev.set())
        st = drv.execute_path_goal(goal_xy[0], goal_xy[1], start_pose[2], has_yaw=False, line_start=line_start, timeout_s=5.0)
        self.assertEqual(st, GoalStatus.STATUS_SUCCEEDED)
        self.assertEqual(sent[0], path)

    def _assert_third_tap_skip_semantics(self):
        drv = make_behavior_driver()
        drv.amcl_pose = [0.60, 18.30, -1.40]
        drv.last_bump_event_mask = 2
        drv._recent_tap_log = [(time.monotonic(), 0.71, 18.12, True), (time.monotonic(), 0.71, 18.12, True)]
        drv._build_stripe_line_path = lambda *a, **k: []
        drv._plan_with_recovery = lambda *a, **k: [(0.60, 18.30), (0.30, 18.40), (0.16, 17.78)]
        escaped = []
        drv._escape_open_space = lambda prefer_back=True: escaped.append(prefer_back)
        st4, pts4, ideal4 = drv._handle_bumper_tap(0.16, 17.78, -1.57, (0.16, 19.05), True, 3, False, lambda: False)
        self.assertIsNone(st4)
        self.assertTrue(escaped)
        self.assertFalse(ideal4)
        self.assertEqual(pts4[-1], (0.16, 17.78))
        drv._plan_with_recovery = lambda *a, **k: []
        st5, _, _ = drv._handle_bumper_tap(0.16, 17.78, -1.57, (0.16, 19.05), True, 3, False, lambda: False)
        self.assertEqual(st5, GoalStatus.STATUS_ABORTED)

    def test_edge_runner_retries_unblocked_waypoint_via_live_map_before_skipping(self):
        runner = web_status.CleanMissionRunner.__new__(web_status.CleanMissionRunner)
        wp = {"x": 4.74, "y": 19.29, "yaw": 1.57, "corner": "inside"}
        runner._edge_waypoints_blocked_by_live_env = lambda wps: False
        runner._waypoint_blocked_by_live_env = lambda wp, clearance_m=0.15: False
        self.assertTrue(runner._should_retry_edge_waypoint_via_live_map(wp, "done:6", "Too many recoveries during path"))
        self.assertTrue(runner._should_retry_edge_waypoint_via_live_map(wp, "timeout", ""))
        self.assertFalse(runner._should_retry_edge_waypoint_via_live_map(wp, "done:6", "ComputePathToPose found no path: target (4.74, 17.26) occupied on live map"))
        self.assertFalse(runner._should_retry_edge_waypoint_via_live_map(wp, "done:6", "ComputePathToPose found no path to (4.74, 19.29) after recovery"))
        self.assertFalse(runner._should_retry_edge_waypoint_via_live_map(wp, "done:6", "No recovery path after collision"))
        self.assertFalse(runner._should_retry_edge_waypoint_via_live_map(wp, "cancelled", ""))
        runner._edge_waypoints_blocked_by_live_env = lambda wps: True
        self.assertFalse(runner._should_retry_edge_waypoint_via_live_map(wp, "done:6", "Too many recoveries during path"))

    def test_edge_rejoin_does_not_interrupt_widening_nav2_detour(self):
        drv = make_behavior_driver()
        drv.amcl_pose, drv._last_scan_ts = [0.65, 19.20, -1.57], 0.0
        widening = [(0.65, 19.20), (1.05, 19.19), (1.40, 19.17), (1.35, 18.40), (0.16, 17.78)]
        self.assertTrue(drv._detour_still_widening(widening, 0.65, 19.20, (0.16, 19.05), (0.16, 17.78)))
        self.assertFalse(drv._detour_still_widening(widening, 1.35, 18.40, (0.16, 19.05), (0.16, 17.78)))
        stripe_calls, sent = [0], []
        drv._build_stripe_line_path = lambda ls, g, **k: _mock_stripe_pair(stripe_calls, [(0.65, 19.20), (0.16, 18.50), (0.16, 17.78)])
        drv._plan_with_recovery = lambda *a, **k: widening
        drv._send_path_to_esp = lambda pts, yaw, has_yaw: sent.append(pts)
        with FakeClock() as clk:
            t0, drv._last_telem_ts = clk.now, clk.now
            drv.reached_ev.wait = lambda timeout=0.35: _wait_step_and_check(drv, clk, lambda c: _widening_wait_hook(drv, c, t0), timeout)
            st = drv.execute_path_goal(0.16, 17.78, -1.57, has_yaw=False, line_start=[0.16, 19.05], timeout_s=10.0)
        self.assertEqual(st, GoalStatus.STATUS_SUCCEEDED)
        self.assertEqual(len(sent), 1)
        self.assertFalse(any("Rejoining ideal edge wall line" in m for _, m in drv._logger.msgs))

    def test_edge_rejoin_suppressed_after_rejoin_hits_obstacle(self):
        drv, sent = _make_suppressed_rejoin_driver(), []
        drv._send_path_to_esp = lambda pts, yaw, has_yaw: _suppressed_send(drv, sent, pts)
        with FakeClock() as clk:
            t0, flags = clk.now, {"moved": False, "cleared": False}
            drv._last_telem_ts = clk.now
            drv.reached_ev.wait = lambda timeout=0.35: _wait_step_and_check(drv, clk, lambda c: _advance_rejoin_state(drv, sent, c.now - t0, flags), timeout)
            st = drv.execute_path_goal(0.16, 16.50, -1.57, has_yaw=False, line_start=[0.16, 19.05], timeout_s=15.0)
        self.assertEqual(st, GoalStatus.STATUS_SUCCEEDED)
        self.assertGreaterEqual(sum(1 for _, m in drv._logger.msgs if "Rejoining ideal edge wall line" in m), 2)
        self.assertTrue(any("[EDGE_REJOIN_SUPPRESS]" in m for _, m in drv._logger.msgs), drv._logger.msgs)

    def test_edge_rejoin_requires_footprint_clearance_on_live_map(self):
        drv = make_behavior_driver()
        drv.amcl_pose = [0.60, 19.00, -1.57]
        drv._last_scan_ts = 0.0
        drv._path_blocked_by_scan = lambda pts, lookahead_m=1.4: (False, 0.0, 0)
        narrow_map = {
            "h": 60, "w": 60, "res": 0.05, "ox": 0.0, "oy": 16.5,
            "free": np.ones((60, 60), dtype=bool),
            "dist_map": np.full((60, 60), 0.15, dtype=np.float32),
        }
        drv._get_live_plan_map = lambda s: narrow_map
        drv._load_static_map = lambda: narrow_map
        self.assertEqual(vacra_driver.VacRaDriver._build_stripe_line_path(drv, (0.16, 19.05), (0.16, 17.78), min_wall_d=0.19), [])
        drv._env_added_mask = np.zeros((60, 60), dtype=bool)
        self.assertTrue(vacra_driver.VacRaDriver._build_stripe_line_path(drv, (0.16, 19.05), (0.16, 17.78), live_obs_clearance_m=0.18))
        live_added = np.zeros((60, 60), dtype=bool)
        live_added[int(round(59 - (18.40 - 16.5) / 0.05)), int(round(0.16 / 0.05))] = True
        drv._env_added_mask = live_added
        self.assertEqual(vacra_driver.VacRaDriver._build_stripe_line_path(drv, (0.16, 19.05), (0.16, 17.78), live_obs_clearance_m=0.18), [])
        open_map = {**narrow_map, "dist_map": np.full((60, 60), 0.25, dtype=np.float32)}
        drv._env_added_mask = np.zeros((60, 60), dtype=bool)
        drv._get_live_plan_map = lambda s: open_map
        drv._load_static_map = lambda: open_map
        self.assertTrue(vacra_driver.VacRaDriver._build_stripe_line_path(drv, (0.16, 19.05), (0.16, 17.78), min_wall_d=0.19))

    def test_proactive_replan_never_skips_while_live_map_route_exists(self):
        drv = make_behavior_driver()
        drv.amcl_pose = [4.00, 18.00, 0.0]
        drv._build_stripe_line_path = lambda *a, **k: []
        drv._point_live_clearance = lambda x, y: (0.40, False)
        east = [(4.00, 18.00), (4.35, 18.05), (4.65, 17.80), (4.74, 17.26)]
        west = [(4.00, 18.00), (3.65, 17.95), (3.55, 17.50), (4.74, 17.26)]
        drv._plan_with_recovery = lambda *a, **k: east
        calls = [0]
        drv._compute_global_path = lambda *a, **k: (calls.__setitem__(0, calls[0] + 1) or (west if calls[0] % 2 else east))
        drv._path_blocked_by_scan = lambda pts, lookahead_m=1.1: ((True, 0.45, 8) if lookahead_m < 1.0 else (False, 0.0, 0))
        drv._send_path_to_esp = lambda *a, **k: None
        with FakeClock() as clk:
            drv._last_scan_ts, drv._last_telem_ts = clk.now + 1.0, clk.now
            drv.reached_ev.wait = lambda timeout=0.35: _wait_step_and_check(drv, clk, lambda c: _proactive_wait_hook(drv, c, calls), timeout)
            self.assertEqual(drv.execute_path_goal(4.74, 17.26, 0.0, has_yaw=False, line_start=[4.68, 16.50], timeout_s=45.0), GoalStatus.STATUS_SUCCEEDED)
            self.assertGreaterEqual(calls[0], 6)
            self._assert_proactive_abort_cases(drv, east, calls)

    def _assert_proactive_abort_cases(self, drv, east: list, calls: list):
        calls[0] = 0
        drv.reached_ev.clear()
        drv._point_live_clearance = lambda x, y: (0.05, True)
        drv._compute_global_path = lambda *a, **k: east
        self.assertEqual(drv.execute_path_goal(4.74, 17.26, 0.0, has_yaw=False, line_start=[4.68, 16.50], timeout_s=10.0), GoalStatus.STATUS_ABORTED)
        self.assertIn("occupied on live map", drv.last_error.lower())
        calls[0] = 0
        drv.reached_ev.clear()
        drv._point_live_clearance = lambda x, y: (0.40, False)
        drv._compute_global_path = lambda *a, **k: []
        first_p = [True]
        drv._plan_with_recovery = lambda *a, **k: (first_p.__setitem__(0, False) or east) if first_p[0] else []
        self.assertEqual(drv.execute_path_goal(4.74, 17.26, 0.0, has_yaw=False, line_start=[4.68, 16.50], timeout_s=10.0), GoalStatus.STATUS_ABORTED)
        self.assertIn("no path", drv.last_error.lower())

    def test_plan_with_recovery_nudges_blocked_goal_without_backing_up_when_robot_is_clear(self):
        drv = make_behavior_driver()
        drv.amcl_pose = [3.80, 17.50, 0.0]
        drv.last_ranges = [2.0] * 360
        drv.last_bump_event_mask = 0
        drv._last_chamfer_err = 0.03
        drv._point_live_clearance = lambda x, y: (0.45, False) if ((x - 3.80) ** 2 + (y - 17.50) ** 2) ** 0.5 < 0.1 else (0.05, True)
        escaped, moved = [], []
        drv._escape_open_space = lambda *a, **k: (escaped.append(1), True)[1]
        drv._spin_relocalize = lambda *a, **k: escaped.append(2)
        drv._send_line = lambda line: moved.append(line)
        drv._clear_costmaps = drv._wait_fresh_scan = lambda *a, **k: None
        drv._auto_relocalize_if_drifted = lambda *a, **k: {"reseeded": False}
        drv._compute_global_path = lambda gx, gy, gyaw=0.0: [] if ((gx - 4.74) ** 2 + (gy - 17.26) ** 2) ** 0.5 < 0.05 else [(3.80, 17.50), (4.54, 17.26)]
        self.assertTrue(vacra_driver.VacRaDriver._plan_with_recovery(drv, 4.74, 17.26, 0.0, allow_goal_nudge=True))
        self.assertEqual(escaped, [])
        self.assertFalse(any(m.startswith("#MOVE -") for m in moved), moved)

    def test_plan_with_recovery_exits_promptly_when_cancelled(self):
        drv = make_behavior_driver()
        drv.goal_cancel_ev.set()
        called = []
        drv._compute_global_path = lambda *a, **k: []
        drv._clear_costmaps = lambda *a, **k: called.append("clear")
        drv._wait_fresh_scan = lambda *a, **k: called.append("wait")
        drv._escape_open_space = lambda *a, **k: called.append("escape")
        drv._spin_relocalize = lambda *a, **k: called.append("spin")
        self.assertEqual(vacra_driver.VacRaDriver._plan_with_recovery(drv, 1.0, 2.0, 0.0, allow_goal_nudge=True), [])
        self.assertEqual(called, [])

    def test_blocked_edge_replan_triggers_at_14cm_and_after_rotate(self):
        from unittest.mock import MagicMock
        from web.mission_phases import MissionPhasesMixin

        runner = MissionPhasesMixin()
        seen_clrs = []
        wp = {"action": "drive", "phase": "edge", "x": 1.0, "y": 2.0}
        prev_rot = {"action": "rotate", "phase": "edge", "x": 1.0, "y": 1.5}
        runner._waypoint_blocked_by_live_env = lambda _w, clearance_m=None: (seen_clrs.append(clearance_m), True)[1]
        runner._first_blocked_wp = lambda wps, clearance_m=None: (seen_clrs.append(clearance_m), wps[0])[1]
        self.assertTrue(runner._edge_replan_eligible(wp, cur_env=3, planned_env=1, rem_len=5, prev_wp=prev_rot))
        guard = MagicMock()
        guard.can_replan_blocked.return_value = True
        guard.can_replan_proactive.return_value = True
        self.assertEqual(runner._eval_edge_replan_trigger(guard, 3, (0.5, 2.0), [prev_rot, wp], 1, [], None, prev_wp=prev_rot), (True, (1.0, 2.0)))
        self.assertAlmostEqual(seen_clrs[0], 0.14, places=3)
        self.assertAlmostEqual(seen_clrs[1], 0.14, places=3)
        # Proactive opened-floor replan stays blocked right after a rotate waypoint.
        runner._first_blocked_wp = lambda _wps, clearance_m=None: None
        self.assertEqual(runner._eval_edge_replan_trigger(guard, 3, (0.5, 2.0), [prev_rot, wp], 1, [], None, prev_wp=prev_rot), (None, None))

    def test_confirmed_obs_covering_edge_goal_aborts_without_replanning_into_it(self):
        drv = make_behavior_driver()
        drv.motion_profile = "edge"
        drv.amcl_pose = [1.30, 1.75, 0.1]
        drv.last_bump_event_mask = 4
        drv._recent_tap_log = [(time.monotonic(), 1.46, 1.77, True), (time.monotonic(), 1.46, 1.77, True)]
        drv._contact_centroid = lambda _m: (1.46, 1.77)
        plan_calls = []
        drv._plan_with_recovery = lambda *a, **k: (plan_calls.append(1), [(1.30, 1.75), (1.55, 1.81)])[1]
        drv._build_stripe_line_path = lambda *a, **k: []
        st, pts, ideal = drv._handle_bumper_tap(1.55, 1.81, 0.0, (1.00, 1.81), True, 2, False, lambda: False)
        self.assertEqual((st, pts, ideal), (GoalStatus.STATUS_ABORTED, None, False))
        self.assertIn("occupied on live map", drv.last_error.lower())
        self.assertEqual(plan_calls, [])

        # Obstacle farther than 0.22 m from the goal still plans a bypass.
        drv2 = make_behavior_driver()
        drv2.motion_profile = "edge"
        drv2.amcl_pose = [1.30, 1.75, 0.1]
        drv2.last_bump_event_mask = 4
        drv2._recent_tap_log = [(time.monotonic(), 1.46, 1.77, True), (time.monotonic(), 1.46, 1.77, True)]
        drv2._contact_centroid = lambda _m: (1.46, 1.77)
        bypass_calls = []
        drv2._plan_with_recovery = lambda *a, **k: (bypass_calls.append(1), [(1.30, 1.75), (1.80, 2.20), (2.20, 1.81)])[1]
        drv2._build_stripe_line_path = lambda *a, **k: []
        st2, pts2, _ = drv2._handle_bumper_tap(2.20, 1.81, 0.0, (1.00, 1.81), True, 2, False, lambda: False)
        self.assertIsNone(st2)
        self.assertTrue(pts2)
        self.assertEqual(len(bypass_calls), 1)

    def test_execute_escape_direction_reverses_directly_when_rear_sector_best(self):
        drv = make_behavior_driver()
        drv.motion_profile = "edge"
        drv.last_bump_event_mask = 0
        sent = []
        drv._send_line = lambda line: (sent.append(line), True)[1]
        drv._drive_escape_move = lambda cmd, t1, t2: sent.append(cmd)
        drv._score_escape_sectors = lambda *a, **k: {180: 5.0, 90: 1.0, 270: 1.0}
        drv._rear_escape_min_m = lambda d: d
        self.assertTrue(drv._execute_escape_direction({180: 1.52, 90: 0.40, 270: 0.40}, {180: 1.60, 90: 0.40, 270: 0.40}, True, False, False))
        self.assertTrue(any(c.startswith("#MOVE -") for c in sent), sent)
        self.assertFalse(any(c.startswith("#ROTATE_REL") for c in sent), sent)

        # Non-rear best sector still rotates before driving.
        sent2 = []
        drv._send_line = lambda line: (sent2.append(line), True)[1]
        drv._drive_escape_move = lambda cmd, t1, t2: sent2.append(cmd)
        drv._escape_turn_allowed = lambda rel, *a: (sent2.append(f"#ROTATE_REL {rel:.4f}"), True)[1]
        drv._score_escape_sectors = lambda *a, **k: {180: 1.0, 90: 5.0, 270: 1.0}
        self.assertTrue(drv._execute_escape_direction({180: 1.52, 90: 0.80, 270: 0.40}, {180: 1.60, 90: 0.90, 270: 0.40}, True, False, False))
        self.assertTrue(any(c.startswith("#ROTATE_REL") for c in sent2), sent2)


if __name__ == "__main__":
    unittest.main()
