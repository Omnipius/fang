# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for edge-following detours, tangent-arc rejoins, and waypoint retries."""

import threading
import time
import types
import unittest

import numpy as np

from driver_fixtures import make_behavior_driver
from ros_stubs import install_ros_stubs

GoalStatus = install_ros_stubs()
import neato_driver  # noqa: E402
import web_status  # noqa: E402


def _make_suppressed_rejoin_driver():
    drv = make_behavior_driver()
    drv.amcl_pose = [0.70, 19.00, -1.57]
    drv._last_scan_ts = 1.0
    stripe_calls = [0]

    def _mock_stripe(ls, goal, **k):
        stripe_calls[0] += 1
        return [] if stripe_calls[0] == 1 else [(0.70, 18.50), (0.16, 18.10), (0.16, 16.50)]

    drv._build_stripe_line_path = _mock_stripe
    drv._plan_with_recovery = lambda *a, **k: [(0.70, 19.00), (0.70, 18.20), (0.16, 16.50)]
    drv._compute_global_path = lambda *a, **k: [(0.70, 18.50), (1.10, 18.30), (0.70, 17.70), (0.16, 16.50)]
    drv._path_blocked_by_scan = lambda pts, lookahead_m=1.1: (
        (True, 0.55, 8) if pts and pts[0][0] == 0.70 and len(pts) == 3 and pts[1][0] == 0.16 else (False, 0.0, 0)
    )
    return drv


def _advance_rejoin_state(drv, sent: list, elapsed: float, flags: dict):
    drv._last_telem_ts = time.monotonic()
    if len(sent) == 1 and not flags["moved"]:
        flags["moved"] = True
        drv.amcl_pose = [0.70, 18.60, -1.57]
    if len(sent) == 2 and elapsed >= 3.0:
        drv._last_scan_ts += 1.0
    if len(sent) == 3 and not flags["cleared"] and elapsed >= 6.0:
        flags["cleared"] = True
        drv.amcl_pose = [0.70, 17.70, -1.57]
    if len(sent) >= 4 and elapsed >= 8.0:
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

        drv._send_path_to_esp = _mock_send_path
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
        drv.amcl_pose = [0.40, 18.20, -1.57]
        drv._last_scan_ts = 0.0
        stripe_calls = [0]

        def _mock_stripe(ls, goal, **k):
            stripe_calls[0] += 1
            return [] if stripe_calls[0] == 1 else [(0.40, 18.20), (0.16, 17.80), (0.16, 16.50)]

        drv._build_stripe_line_path = _mock_stripe
        drv._plan_with_recovery = lambda *a, **k: [(0.40, 18.20), (0.40, 17.50), (0.16, 16.50)]
        sent_times, moved = [], [False]

        def _mock_send_path(pts, yaw, has_yaw):
            sent_times.append(time.monotonic())
            if len(sent_times) >= 2:
                drv.reached_ev.set()

        orig_wait = drv.reached_ev.wait

        def _step_wait(timeout=0.35):
            if sent_times and not moved[0]:
                moved[0] = True
                drv.amcl_pose = [0.40, 17.80, -1.57]
            return orig_wait(timeout=timeout)

        drv._send_path_to_esp = _mock_send_path
        drv.reached_ev.wait = _step_wait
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
        pts = neato_driver.NeatoDriver._build_stripe_line_path(drv, (0.163, 15.0), (0.163, 14.0))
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
        drv.amcl_pose = [0.60, 19.10, -1.57]
        drv._last_scan_ts = 0.0
        stripe_calls = [0]

        def _mock_stripe(ls, goal, **k):
            stripe_calls[0] += 1
            return [] if stripe_calls[0] == 1 else [(0.60, 18.70), (0.16, 18.30), (0.16, 16.85)]

        drv._build_stripe_line_path = _mock_stripe
        drv._plan_with_recovery = lambda *a, **k: [(0.60, 19.10), (0.60, 18.40), (0.16, 16.85)]
        sent_times, moved = [], [False]
        drv._send_path_to_esp = lambda pts, yaw, has_yaw: (sent_times.append(time.monotonic()), drv.reached_ev.set() if len(sent_times) >= 2 else None)
        orig_wait = drv.reached_ev.wait

        def _step_wait(timeout=0.35):
            if sent_times and not moved[0] and (time.monotonic() - sent_times[0]) >= 4.2:
                moved[0] = True
                drv.amcl_pose = [0.60, 18.70, -1.57]
            return orig_wait(timeout=timeout)

        drv.reached_ev.wait = _step_wait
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
        drv.amcl_pose = [0.65, 19.20, -1.57]
        drv._last_scan_ts = 0.0
        widening = [(0.65, 19.20), (1.05, 19.19), (1.40, 19.17), (1.35, 18.40), (0.16, 17.78)]
        self.assertTrue(drv._detour_still_widening(widening, 0.65, 19.20, (0.16, 19.05), (0.16, 17.78)))
        self.assertFalse(drv._detour_still_widening(widening, 1.35, 18.40, (0.16, 19.05), (0.16, 17.78)))
        stripe_calls = [0]
        drv._build_stripe_line_path = lambda ls, g, **k: (stripe_calls.__setitem__(0, stripe_calls[0] + 1) or ([] if stripe_calls[0] == 1 else [(0.65, 19.20), (0.16, 18.50), (0.16, 17.78)]))
        drv._plan_with_recovery = lambda *a, **k: widening
        sent = []
        drv._send_path_to_esp = lambda pts, yaw, has_yaw: sent.append(pts)
        t0, orig_wait = time.monotonic(), drv.reached_ev.wait

        def _step_wait(timeout=0.35):
            if (time.monotonic() - t0) >= 6.8:
                drv.reached_ev.set()
            return orig_wait(timeout=timeout)

        drv.reached_ev.wait = _step_wait
        st = drv.execute_path_goal(0.16, 17.78, -1.57, has_yaw=False, line_start=[0.16, 19.05], timeout_s=10.0)
        self.assertEqual(st, GoalStatus.STATUS_SUCCEEDED)
        self.assertEqual(len(sent), 1)
        self.assertFalse(any("Rejoining ideal edge wall line" in m for _, m in drv._logger.msgs))

    def test_edge_rejoin_suppressed_after_rejoin_hits_obstacle(self):
        drv = _make_suppressed_rejoin_driver()
        sent = []

        def _mock_send(pts, yaw, has_yaw):
            sent.append(pts)
            if len(sent) == 2:
                drv.amcl_pose = [0.70, 18.50, -1.57]
                drv._last_scan_ts = time.monotonic() + 1.0

        drv._send_path_to_esp = _mock_send
        t0, flags, orig_wait = time.monotonic(), {"moved": False, "cleared": False}, drv.reached_ev.wait

        def _step_wait(timeout=0.35):
            _advance_rejoin_state(drv, sent, time.monotonic() - t0, flags)
            return orig_wait(timeout=timeout)

        drv.reached_ev.wait = _step_wait
        st = drv.execute_path_goal(0.16, 16.50, -1.57, has_yaw=False, line_start=[0.16, 19.05], timeout_s=15.0)
        self.assertEqual(st, GoalStatus.STATUS_SUCCEEDED)
        rejoin_logs = [m for _, m in drv._logger.msgs if "Rejoining ideal edge wall line" in m]
        suppress_logs = [m for _, m in drv._logger.msgs if "[EDGE_REJOIN_SUPPRESS]" in m]
        self.assertGreaterEqual(len(rejoin_logs), 2, rejoin_logs)
        self.assertTrue(suppress_logs, drv._logger.msgs)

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
        self.assertEqual(neato_driver.NeatoDriver._build_stripe_line_path(drv, (0.16, 19.05), (0.16, 17.78), min_wall_d=0.19), [])
        drv._env_added_mask = np.zeros((60, 60), dtype=bool)
        self.assertTrue(neato_driver.NeatoDriver._build_stripe_line_path(drv, (0.16, 19.05), (0.16, 17.78), live_obs_clearance_m=0.18))
        live_added = np.zeros((60, 60), dtype=bool)
        live_added[int(round(59 - (18.40 - 16.5) / 0.05)), int(round(0.16 / 0.05))] = True
        drv._env_added_mask = live_added
        self.assertEqual(neato_driver.NeatoDriver._build_stripe_line_path(drv, (0.16, 19.05), (0.16, 17.78), live_obs_clearance_m=0.18), [])
        open_map = {**narrow_map, "dist_map": np.full((60, 60), 0.25, dtype=np.float32)}
        drv._env_added_mask = np.zeros((60, 60), dtype=bool)
        drv._get_live_plan_map = lambda s: open_map
        drv._load_static_map = lambda: open_map
        self.assertTrue(neato_driver.NeatoDriver._build_stripe_line_path(drv, (0.16, 19.05), (0.16, 17.78), min_wall_d=0.19))

    def test_proactive_replan_never_skips_while_live_map_route_exists(self):
        drv = make_behavior_driver()
        drv.amcl_pose = [4.00, 18.00, 0.0]
        drv._last_scan_ts = time.monotonic() + 1.0
        drv._last_telem_ts = time.monotonic()
        drv._build_stripe_line_path = lambda *a, **k: []
        drv._point_live_clearance = lambda x, y: (0.40, False)
        east = [(4.00, 18.00), (4.35, 18.05), (4.65, 17.80), (4.74, 17.26)]
        west = [(4.00, 18.00), (3.65, 17.95), (3.55, 17.50), (4.74, 17.26)]
        drv._plan_with_recovery = lambda *a, **k: east
        calls = [0]
        drv._compute_global_path = lambda *a, **k: (calls.__setitem__(0, calls[0] + 1) or (west if calls[0] % 2 else east))
        drv._path_blocked_by_scan = lambda pts, lookahead_m=1.1: ((True, 0.45, 8) if lookahead_m < 1.0 else (False, 0.0, 0))
        drv._send_path_to_esp = lambda *a, **k: None
        orig_wait = drv.reached_ev.wait

        def _step_wait(timeout=0.35):
            drv._last_telem_ts, drv._last_scan_ts = time.monotonic(), time.monotonic() + 1.0
            if calls[0] >= 6:
                drv.reached_ev.set()
            return orig_wait(timeout=0.05)

        drv.reached_ev.wait = _step_wait
        self.assertEqual(drv.execute_path_goal(4.74, 17.26, 0.0, has_yaw=False, line_start=[4.68, 16.50], timeout_s=45.0), GoalStatus.STATUS_SUCCEEDED)
        self.assertGreaterEqual(calls[0], 6)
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
        self.assertTrue(neato_driver.NeatoDriver._plan_with_recovery(drv, 4.74, 17.26, 0.0, allow_goal_nudge=True))
        self.assertEqual(escaped, [])
        self.assertFalse(any(m.startswith("#MOVE -") for m in moved), moved)

    def test_proactive_replan_resets_reversals_after_progress_on_transit_goal(self):
        drv = make_behavior_driver()
        drv.motion_profile = "transit"
        drv.amcl_pose = [2.00, 15.00, -1.57]
        drv._last_scan_ts = time.monotonic() + 1.0
        drv._last_telem_ts = time.monotonic()
        drv._build_stripe_line_path = lambda *a, **k: []
        drv._plan_with_recovery = lambda *a, **k: [(2.00, 15.00), (2.00, 14.50), (0.48, 0.00)]
        calls = [0]

        def _mock_compute(*a, **k):
            calls[0] += 1
            if calls[0] == 1:
                drv.amcl_pose = [2.00, 14.00, -1.57]
                return [(2.00, 14.00), (2.00, 14.55), (0.48, 0.00)]
            if calls[0] == 2:
                drv.amcl_pose = [2.00, 13.00, 1.57]
                return [(2.00, 13.00), (2.00, 12.40), (0.48, 0.00)]
            return [(2.00, 13.00), (2.00, 12.20), (0.48, 0.00)]

        drv._compute_global_path = _mock_compute
        drv._path_blocked_by_scan = lambda pts, lookahead_m=1.65: ((True, 0.45, 8) if lookahead_m > 1.2 and calls[0] < 2 else (False, 0.0, 0))
        drv._send_path_to_esp = lambda *a, **k: None
        orig_wait = drv.reached_ev.wait

        def _step_wait(timeout=0.35):
            drv._last_telem_ts, drv._last_scan_ts = time.monotonic(), time.monotonic() + 1.0
            if calls[0] >= 2:
                drv.reached_ev.set()
            return orig_wait(timeout=0.05)

        drv.reached_ev.wait = _step_wait
        st = drv.execute_path_goal(0.48, 0.00, 0.0, has_yaw=True, timeout_s=20.0)
        self.assertEqual(st, GoalStatus.STATUS_SUCCEEDED, drv.last_error)
        self.assertFalse(any("[PROACTIVE_OSCILLATION]" in m for _, m in drv._logger.msgs))

    def test_plan_with_recovery_exits_promptly_when_cancelled(self):
        drv = make_behavior_driver()
        drv.goal_cancel_ev.set()
        called = []
        drv._compute_global_path = lambda *a, **k: []
        drv._clear_costmaps = lambda *a, **k: called.append("clear")
        drv._wait_fresh_scan = lambda *a, **k: called.append("wait")
        drv._escape_open_space = lambda *a, **k: called.append("escape")
        drv._spin_relocalize = lambda *a, **k: called.append("spin")
        self.assertEqual(neato_driver.NeatoDriver._plan_with_recovery(drv, 1.0, 2.0, 0.0, allow_goal_nudge=True), [])
        self.assertEqual(called, [])


if __name__ == "__main__":
    unittest.main()
