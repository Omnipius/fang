# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for driver.path_events, driver.path_follower, driver.stripe_path, and driver.dock_controller."""

import json
import math
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ros_stubs import install_ros_stubs

install_ros_stubs()
from action_msgs.msg import GoalStatus  # noqa: E402
from driver.dock_controller import DockControllerMixin  # noqa: E402
from driver import dock_controller_helpers as dch  # noqa: E402
from driver.path_events import PathEventsMixin  # noqa: E402
from driver.path_follower import PathFollowerMixin  # noqa: E402
from driver.stripe_path import StripePathMixin  # noqa: E402


class _FakeClock:
    def now(self):
        return SimpleNamespace(to_msg=lambda: None)


class _FakeNav(PathEventsMixin, PathFollowerMixin, StripePathMixin, DockControllerMixin):
    def __init__(self):
        self.logger = MagicMock()
        self.goal_lock = threading.Lock()
        self.ctrl_lock = threading.Lock()
        self._motion_cond = threading.Condition()
        self.sock = True
        self.engaged = True
        self.auto_mode = True
        self.wheel_drops = False
        self.esp_mode = 1
        self.motion_profile = "clean"
        self.busy_maneuver = None
        self.vacuum_on = self.brush_on = False
        self.last_error = ""
        self.nav_state = "idle"
        self.active_goal_id = "g1"
        self.active_nav_path = []
        self.goal_thread = None
        self.amcl_pose = [0.0, 0.0, 0.0]
        self.odom_x = self.odom_y = self.odom_th = self.vx = self.vth = 0.0
        self.ext_pwr, self.vext_v = 0, 0.0
        self.dock_result = None
        self.dock_staging_x, self.dock_staging_y, self.dock_staging_yaw = 0.5, 0.0, 0.0
        self.dock_wall_target, self.dock_wall_yaw_ref, self.dock_rear_angle_deg = 0.0, 0.0, 180.0
        self.last_ranges = [1.5] * 360
        self.kinematics = {"turret_to_front_m": 0.245}
        self._last_scan_ts = time.monotonic()
        self._last_telem_ts = time.monotonic()
        self._last_rear_collision_ts = 0.0
        self._last_bump_ts = 0.0
        self._last_chamfer_err = 0.02
        self._high_err_streak = 0
        self._drift_fix_needed = False
        self._keepout_mask_cache = None
        self._keepout_mask_mtime = 0.0
        self.plan_client = MagicMock()
        self.sent_lines = []
        for n in ("goal_cancel_ev", "reached_ev", "bumper_ev", "obstacle_ev", "snag_ev", "stalled_ev", "uart_fault_ev", "move_done_ev", "rotate_done_ev", "scan_ev", "dock_ev"):
            setattr(self, n, threading.Event())

    def get_logger(self):
        return self.logger

    def get_clock(self):
        return _FakeClock()

    def _send_line(self, line: str) -> bool:
        self.sent_lines.append(line)
        return True

    def _laser_offset(self):
        return (-0.09, 0.0)

    def _wait_fresh_scan(self, timeout=2.0):
        return list(self.last_ranges)

    def _wait_motion_ev(self, ev, timeout_s=2.0, **kw):
        return "done"

    def _clear_costmaps(self, **kw):
        pass

    def _load_static_map(self):
        return None

    def _get_live_plan_map(self, smap):
        return None

    def _build_stripe_line_path(self, ls_xy, goal_xy, **kw):
        return [ls_xy, goal_xy]

    def _edge_detour_acceptable(self, *a, **kw):
        return True

    def _send_back_wait(self, *a, **kw):
        pass

    def _escape_open_space(self, prefer_back=True):
        return True

    def _spin_relocalize(self):
        pass

    def _stationary_pose_fix(self, **kw):
        pass

    def _auto_relocalize_if_drifted(self, **kw):
        return {"reseeded": False}

    def _analyze_bumper_lidar(self, ranges, mask):
        return {"max_safe_back_m": 0.08}

    def _min_lidar_sector(self, ranges, lo, hi, lds_min_m=0.14, lds_max_m=5.05):
        return 1.2

    def _handle_bumper_tap(self, *a, **kw):
        return None, [(0.0, 0.0), (0.5, 0.0)], False

    def _recover_uart_link(self, request_esp=False):
        return True

    def _point_live_clearance(self, wx, wy):
        return (0.5, False)

    def _compute_global_path(self, x, y, yaw=0.0):
        return [(0.0, 0.0), (float(x), float(y))]


class PathFollowerAndEventsTests(unittest.TestCase):
    def test_execute_path_goal_and_events(self):
        nav = _FakeNav()
        with patch.object(nav, "_send_line", side_effect=lambda l: (nav.sent_lines.append(l), nav.reached_ev.set() if l.startswith("#PATH") else None, True)[2]):
            st = nav.execute_path_goal(1.0, 0.0, line_start=[0.0, 0.0], timeout_s=5.0)
        self.assertEqual(st, GoalStatus.STATUS_SUCCEEDED)
        nav.reached_ev.clear()
        nav.engaged = False
        self.assertEqual(nav.execute_path_goal(1.0, 0.0), GoalStatus.STATUS_ABORTED)
        nav.engaged = True

        ps = nav._init_path_state(1.0, 0.0, 0.0, False, 30.0, True, (0.0, 0.0), [(0.0, 0.0), (1.0, 0.0)], True)
        self.assertIsNone(nav._handle_goal_uart_fault(ps))
        with patch("driver.path_events.time.sleep", return_value=None):
            self.assertIsNone(nav._handle_goal_obstacle_ev(ps, lambda: False))
            self.assertIsNone(nav._handle_goal_bumper_ev(ps, lambda: False))
            self.assertIsNone(nav._handle_goal_stall(ps, 0.8, lambda: False))
            self.assertIsNone(nav._handle_goal_drift_pause(ps, time.monotonic(), lambda: False))
        # Early arrive & drift abort
        ps["min_dist_goal"] = 0.08
        self.assertTrue(nav._goal_overshot_or_close(ps, 0.14))
        ps["drift_fixes"] = 3
        nav._high_err_streak, nav._last_chamfer_err = 35, 0.35
        self.assertTrue(nav._drift_abort_due(ps))
        self.assertEqual(nav._abort_unrecoverable_drift(ps)[0], GoalStatus.STATUS_ABORTED)

        # Line rejoin and goal cmd JSON parsing
        ps["pts_is_ideal_line"] = False
        ps["last_evt_rejoin_guard"] = 0.0
        nav.motion_profile = "edge"
        nav.amcl_pose = [0.2, 0.25, 0.0]
        nav._maybe_rejoin_ideal_line(ps, time.monotonic())
        nav.on_goal_cmd(SimpleNamespace(data=json.dumps({"cancel": True})))
        self.assertEqual(nav.nav_state, "cancelled")
        nav.on_goal_cmd(SimpleNamespace(data="{bad"))

    def test_stripe_path_densify_corridor_and_recovery(self):
        nav = _FakeNav()
        dense = nav._densify_path([(0.0, 0.0), (1.0, 0.0)], max_step=0.20)
        self.assertGreaterEqual(len(dense), 6)
        self.assertAlmostEqual(nav._point_to_polyline_dist(0.5, 0.2, [(0.0, 0.0), (1.0, 0.0)]), 0.2, places=3)
        self.assertEqual(nav._point_to_polyline_dist(0.3, 0.4, [(0.0, 0.0)]), 0.5)
        self.assertEqual(len(nav._plan_with_recovery(1.0, 0.0, 0.0)), 2)
        with patch.object(nav, "_compute_global_path", side_effect=[[], [(0.0, 0.0), (1.0, 0.0)]]), \
             patch("driver.stripe_path.time.sleep", return_value=None):
            self.assertEqual(len(nav._plan_with_recovery(1.0, 0.0, 0.0)), 2)

        nav.last_ranges = [0.6 if (-8 <= (d if d < 180 else d - 360) <= 8) else 2.5 for d in range(360)]
        blk, d_min, hits = nav._path_blocked_by_scan([(0.0, 0.0), (1.5, 0.0)], lookahead_m=1.4)
        self.assertTrue(blk)
        self.assertGreater(hits, 0)
        self.assertGreater(d_min, 0.0)
        self.assertTrue(nav._detour_still_widening([(0.0, 0.0), (0.5, 0.3), (1.0, 0.0)], 0.0, 0.0, (0.0, 0.0), (1.0, 0.0)))
        hvec = nav._path_initial_heading([(0.0, 0.0), (1.0, 0.0)], 0.0, 0.0)
        self.assertAlmostEqual(hvec[0], 1.0, places=3)
        nav._send_path_to_esp([(0.0, 0.0), (1.0, 0.0)], 0.0, True, mid_goal=True)
        self.assertTrue(nav.sent_lines[-1].startswith("#PATH 3 "))


class DockControllerTests(unittest.TestCase):
    def test_dock_helpers_and_servo_flow(self):
        self.assertEqual(dch.steer_speed_mms(0.30), 32)
        self.assertEqual(dch.steer_speed_mms(0.15), 24)
        self.assertEqual(dch.steer_speed_mms(0.05), 18)
        self.assertEqual(dch.fmt_opt_m(None), "None")
        self.assertEqual(dch.fmt_opt_m(0.123, signed=True), "+0.123m")
        self.assertEqual(dch.fmt_wall_err({"d_wall": 0.2}, 0.1, True), "+0.100m")
        self.assertEqual(dch.fmt_wall_err({}, 0.1, False), "disabled")
        self.assertTrue(dch.dock_close_back_ok({"dock_bumpout": False, "back_fit_ok": True, "dist_to_contacts": 0.10}))

        nav = _FakeNav()
        m = {"fit_ok": True, "wall_yaw": 0.02, "wall_yaw_ref": 0.0, "d_back": 0.45, "d_dock": 0.40, "dist_to_contacts": 0.30, "dock_bumpout": True, "bump_y_err": 0.01, "bump_width_m": 0.2, "bump_protrusion_m": 0.05, "d_wall": None}
        dyaw, spd, rem = nav._compute_dock_steer_cmd(m, 0.0, False, 0.0)
        self.assertTrue(-0.42 <= dyaw <= 0.42)
        self.assertEqual(spd, 32)
        self.assertGreater(rem, 100)
        nav._log_dock_walls("TEST", m, 0.0, False)

        # Already docked short-circuit
        res = SimpleNamespace(success=False, message="")
        nav.ext_pwr = 1
        self.assertTrue(nav.srv_dock(None, res).success)
        self.assertIn("Already docked", res.message)

        # Servo happy path
        nav.ext_pwr = 0
        with patch.object(nav, "_measure_dock_walls", return_value=m), \
             patch.object(nav, "_send_line", side_effect=lambda l: (nav.sent_lines.append(l), setattr(nav, "dock_result", "DOCKED") if l.startswith("#DOCK_BACK") else None, True)[2]), \
             patch.object(nav, "_steer_dock_backup_loop"), \
             patch("driver.dock_controller.time.sleep", return_value=None):
            ok, attempts = nav._run_dock_servo_offsets(False)
            self.assertTrue(ok)
            self.assertEqual(attempts, 1)

        # Rear bump recovery + miss retry
        nav.dock_result = "WHEEL_DROP"
        self.assertEqual(nav._eval_dock_backup_post_wait(1, True), "fail")
        nav.dock_result = "DOCK_REAR_BUMP"
        with patch("driver.dock_controller.time.sleep", return_value=None):
            self.assertEqual(nav._eval_dock_backup_post_wait(1, True), "retry")
        nav.dock_result = None
        nav.amcl_pose = [0.5, 0.0, 0.0]
        self.assertFalse(dch.in_staging_box_ok(nav, None, lambda a: a))
        self.assertTrue(dch.in_staging_box_ok(nav, {"d_back": 0.5}, lambda a: a))
        self.assertFalse(dch.in_staging_pose_err(nav, lambda a: a))
        self.assertTrue(math.isfinite(dch.dock_staging_xy(nav, ((0.0, 0.0),), 0)[0]))


if __name__ == "__main__":
    unittest.main()
