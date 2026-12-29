# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Safety regression tests for wheel interlocks, undock verification, and recovery cancellation."""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from ros_stubs import install_ros_stubs

install_ros_stubs()

from driver.bumper_sensors import BumperSensorsMixin
from driver.bumper_tap_actions import BumperTapActionsMixin
from driver.dock_controller import DockControllerMixin
from driver.driver_services import DriverServicesMixin
from driver.motion_primitives import MotionPrimitivesMixin
from driver.path_events import PathEventsMixin


def _make_base_driver():
    ev_cancel = threading.Event()
    ev_move = threading.Event()
    ev_rot = threading.Event()
    ev_dock = threading.Event()
    ev_stall = threading.Event()
    ev_snag = threading.Event()
    ev_obs = threading.Event()
    ev_bump = threading.Event()
    ev_uart = threading.Event()
    sent = []
    return SimpleNamespace(
        engaged=True,
        auto_mode=True,
        sock=object(),
        wheel_drops=False,
        ext_pwr=1,
        vext_v=14.0,
        odom_x=0.0,
        odom_y=0.0,
        odom_th=0.0,
        last_error="Motor cutoff (MOTOR_INTERLOCK wheels)",
        dock_result=None,
        motion_profile="clean",
        last_ranges=[1.0] * 360,
        lds_min_range_m=0.16,
        lds_max_range_m=5.05,
        last_bump_event_mask=0,
        _last_rear_collision_ts=0.0,
        goal_cancel_ev=ev_cancel,
        move_done_ev=ev_move,
        rotate_done_ev=ev_rot,
        dock_ev=ev_dock,
        stalled_ev=ev_stall,
        snag_ev=ev_snag,
        obstacle_ev=ev_obs,
        bumper_ev=ev_bump,
        uart_fault_ev=ev_uart,
        _send_line=lambda line: sent.append(line),
        _send_move_m=lambda dist, spd, **_kw: sent.append(f"#MOVE {int(round(dist * 1000))} {int(round(spd * 1000))}"),
        _wait_fresh_scan=lambda timeout=2.0: None,
        _measure_dock_walls=lambda _scan: None,
        _front_corner_tight=lambda _scan: True,
        _pick_turn_room_cmd=lambda *_a: ("room", "#MOVE -40 60"),
        _turret_front_m=lambda: 0.16,
        _rear_escape_min_m=lambda base: base,
        _min_lidar_sector=lambda *_a: 1.0,
        _build_stripe_line_path=lambda *_a, **_kw: [],
        _plan_with_recovery=lambda *_a, **_kw: [],
        get_logger=lambda: MagicMock(),
        _sent=sent,
    )


class InterlockAndUndockSafetyTests(unittest.TestCase):
    def test_undock_aborts_on_interlock_or_persistent_ext_pwr(self):
        drv = _make_base_driver()
        drv._already_off_dock = lambda: None
        drv.move_done_ev.wait = lambda timeout=10.0: (drv.goal_cancel_ev.set(), True)[1]
        ok, msg = DriverServicesMixin._run_undock_move(drv)
        self.assertFalse(ok)
        self.assertIn("Undock aborted", msg)

        drv2 = _make_base_driver()
        drv2._already_off_dock = lambda: None
        drv2.move_done_ev.wait = lambda timeout=10.0: True
        drv2.ext_pwr = 1
        ok2, msg2 = DriverServicesMixin._run_undock_move(drv2)
        self.assertFalse(ok2)
        self.assertIn("still on external power", msg2)

    def test_dock_post_wait_fails_on_motor_interlock_even_with_ext_pwr(self):
        drv = _make_base_driver()
        drv.dock_result = "MOTOR_INTERLOCK"
        drv.ext_pwr = 1
        drv.vext_v = 14.5
        drv._dock_no_motion_detected = lambda _o: False
        drv._dock_contacts_made = lambda: True
        drv._dock_abort_reason = lambda: DockControllerMixin._dock_abort_reason(drv)
        drv._eval_dock_backup_post_wait = lambda a, h: DockControllerMixin._eval_dock_backup_post_wait(drv, a, h)
        self.assertEqual(DockControllerMixin._eval_dock_backup_result(drv, 1, True, (0.0, 0.0, 0.0)), "fail")

    def test_finish_motion_wait_checks_cancel_and_wheel_drop_at_deadline(self):
        drv = _make_base_driver()
        drv.ext_pwr, drv.vext_v = 0, 0.0
        drv._check_motion_interrupt = lambda *_a: None
        drv._motion_fault_active = lambda *_a: MotionPrimitivesMixin._motion_fault_active(drv, *_a)
        drv._stop_wheels_on_dock_fault = lambda *_a: MotionPrimitivesMixin._stop_wheels_on_dock_fault(drv, *_a)
        drv._check_abort_flags = lambda *_a: MotionPrimitivesMixin._check_abort_flags(drv, *_a)
        drv.goal_cancel_ev.set()
        drv.move_done_ev.set()
        self.assertEqual(MotionPrimitivesMixin._finish_motion_wait(drv, drv.move_done_ev, False, False), "cancelled")
        drv.wheel_drops = True
        self.assertEqual(MotionPrimitivesMixin._finish_motion_wait(drv, drv.move_done_ev, False, False), "fault")

    def test_recovery_paths_stop_sending_motion_after_cancel(self):
        drv = _make_base_driver()
        drv.goal_cancel_ev.set()
        drv._recovery_aborted = lambda: BumperTapActionsMixin._recovery_aborted(drv)
        drv._send_back_wait = lambda d, timeout_s=3.5: BumperTapActionsMixin._send_back_wait(drv, d, timeout_s)
        drv._wait_motion_ev = lambda *_a, **_kw: "cancelled"
        drv._goal_cancelled = lambda: BumperSensorsMixin._goal_cancelled(drv)
        drv._escape_ready = lambda: BumperSensorsMixin._escape_ready(drv)
        drv._wait_escape_ev = lambda ev, timeout_s: BumperSensorsMixin._wait_escape_ev(drv, ev, timeout_s)
        drv._sidestep_turn_sign = lambda: PathEventsMixin._sidestep_turn_sign(drv)
        drv._sidestep_backup_and_rot = lambda r, t: PathEventsMixin._sidestep_backup_and_rot(drv, r, t)
        BumperTapActionsMixin._back_and_rotate(drv, 0.05, True, 0.4)
        BumperTapActionsMixin._hazard_single_step(drv, 0.12)
        BumperTapActionsMixin._rotate_away_front_bump(drv, 2)
        ps = {"consec_obstacles": 1, "ls_xy": (0.0, 0.0), "x": 1.0, "y": 1.0, "yaw": 0.0, "allow_goal_nudge": False}
        self.assertEqual(PathEventsMixin._edge_obstacle_sidestep(drv, ps, 0.10), ([], False))
        self.assertFalse(BumperSensorsMixin._escape_open_space(drv, prefer_back=True))
        BumperSensorsMixin._make_turn_room(drv, {0: 0.2, 180: 1.0}, True, False)
        BumperSensorsMixin._drive_escape_move(drv, "#MOVE -50 60", 1.0, 0.5)
        self.assertEqual(drv._sent, [])

    def test_dock_recover_and_spin_relocalize_abort_on_cancel(self):
        from driver.localization import LocalizationMixin
        drv = _make_base_driver()
        drv.goal_cancel_ev.set()
        drv.dock_staging_yaw = 1.5
        drv.amcl_pose = [0.0, 0.0, 0.0]
        drv._dock_alive = lambda: DockControllerMixin._dock_alive(drv)
        drv._stationary_pose_fix = lambda **_kw: None
        DockControllerMixin._dock_recover_lost(drv, "dock_retry")
        LocalizationMixin._spin_relocalize(drv)
        self.assertEqual(drv._sent, [])

    def test_dock_abort_beats_rear_bump_and_skips_sleep_on_wheel_drop(self):
        drv = _make_base_driver()
        drv.dock_result = "DOCK_REAR_BUMP"
        drv.wheel_drops = True
        drv._dock_no_motion_detected = lambda _o: False
        drv._dock_abort_reason = lambda: DockControllerMixin._dock_abort_reason(drv)
        drv._eval_dock_backup_post_wait = lambda a, h: DockControllerMixin._eval_dock_backup_post_wait(drv, a, h)
        drv._recover_dock_rear_bump = MagicMock(return_value="retry")
        from unittest.mock import patch
        with patch("driver.dock_controller.time.sleep") as mock_sleep:
            self.assertEqual(DockControllerMixin._eval_dock_backup_result(drv, 1, True, (0.0, 0.0, 0.0)), "fail")
        mock_sleep.assert_not_called()
        drv._recover_dock_rear_bump.assert_not_called()

    def test_undock_abort_checks_link_and_high_vext(self):
        from driver.dock_controller_helpers import undock_move_aborted, wait_undock_ext_pwr_clear
        drv = _make_base_driver()
        drv.engaged = False
        self.assertIn("Undock aborted", undock_move_aborted(drv))
        drv2 = _make_base_driver()
        drv2.sock = None
        self.assertIn("Undock aborted", undock_move_aborted(drv2))
        drv3 = _make_base_driver()
        drv3.ext_pwr = 0
        drv3.vext_v = 12.5
        self.assertIn("still on external power", wait_undock_ext_pwr_clear(drv3, 0.05))

    def test_prepare_undock_wait_clears_stale_dock_result(self):
        drv = _make_base_driver()
        drv.dock_result = "MOTOR_INTERLOCK"
        drv.ext_pwr = 0
        drv.vext_v = 0.0
        drv._already_off_dock = lambda: None
        drv.move_done_ev.wait = lambda timeout=10.0: True
        ok, _msg = DriverServicesMixin._run_undock_move(drv)
        self.assertTrue(ok)
        self.assertIsNone(drv.dock_result)

    def test_dock_recover_rotate_clears_events_and_stops_on_timeout(self):
        from driver.dock_controller_helpers import dock_recover_rotate
        drv = _make_base_driver()
        drv.snag_ev.set()
        drv.stalled_ev.set()
        drv.bumper_ev.set()
        drv._dock_alive = lambda: True
        drv.rotate_done_ev.wait = lambda timeout=6.0: False
        dock_recover_rotate(drv, 0.5)
        self.assertFalse(drv.snag_ev.is_set())
        self.assertFalse(drv.stalled_ev.is_set())
        self.assertFalse(drv.bumper_ev.is_set())
        self.assertIn("#STOP_WHEELS", drv._sent)

        drv2 = _make_base_driver()
        drv2._send_line = lambda line: (drv2._sent.append(line), False)[1]
        drv2._dock_alive = lambda: True
        dock_recover_rotate(drv2, 0.5)
        self.assertEqual(len(drv2._sent), 1)

    def test_motion_interrupts_preserve_onboard_retract_and_reject_snag(self):
        drv = _make_base_driver()
        drv.bumper_ev.set()
        self.assertEqual(MotionPrimitivesMixin._check_obstacle_interrupt(drv, False, True), "bumper")
        drv.stalled_ev.set()
        self.assertEqual(MotionPrimitivesMixin._check_motion_interrupt(drv, False, False), "stalled")
        drv.snag_ev.set()
        self.assertEqual(MotionPrimitivesMixin._check_motion_interrupt(drv, False, False), "snag")
        self.assertEqual(drv._sent, [])
        drv._recovery_aborted = lambda: False
        drv._escape_ready = lambda: True
        drv._wait_motion_ev = lambda *_a, **_kw: "snag"
        drv.snag_ev.set()
        self.assertFalse(BumperTapActionsMixin._send_back_wait(drv, 0.08))
        self.assertFalse(drv.snag_ev.is_set())
        drv.snag_ev.set()
        self.assertFalse(BumperTapActionsMixin._wait_raw_backup(drv, 0.08))
        self.assertFalse(drv.snag_ev.is_set())
        self.assertFalse(BumperSensorsMixin._wait_escape_ev(drv, drv.move_done_ev, 2.0))

    def test_wheel_drop_wakes_move_and_rotate_events(self):
        from driver.frame_events import FrameEventsMixin
        drv = _make_base_driver()
        drv._notify_motion = lambda: None
        FrameEventsMixin._on_wheel_drop_ev(drv)
        self.assertTrue(drv.move_done_ev.is_set())
        self.assertTrue(drv.rotate_done_ev.is_set())
        self.assertTrue(drv.dock_ev.is_set())
        self.assertTrue(drv.goal_cancel_ev.is_set())

    def test_wait_spin_ev_rejects_stalled_and_snag(self):
        from driver.localization_helpers import wait_spin_ev
        drv = _make_base_driver()
        drv.auto_mode = True
        drv._wait_motion_ev = lambda *_a, **_kw: "stalled"
        self.assertFalse(wait_spin_ev(drv, drv.rotate_done_ev, 2.0))
        drv._wait_motion_ev = lambda *_a, **_kw: "snag"
        self.assertFalse(wait_spin_ev(drv, drv.rotate_done_ev, 2.0))
        drv._wait_motion_ev = lambda *_a, **_kw: "done"
        self.assertTrue(wait_spin_ev(drv, drv.rotate_done_ev, 2.0))

    def test_dock_abort_reason_includes_cancel_and_disconnect(self):
        from unittest.mock import patch
        drv = _make_base_driver()
        drv.goal_cancel_ev.set()
        self.assertEqual(DockControllerMixin._dock_abort_reason(drv), "CANCELLED")
        drv._dock_no_motion_detected = lambda _o: False
        drv._dock_abort_reason = lambda: DockControllerMixin._dock_abort_reason(drv)
        drv._eval_dock_backup_post_wait = lambda a, h: DockControllerMixin._eval_dock_backup_post_wait(drv, a, h)
        with patch("driver.dock_controller.time.sleep") as mock_sleep:
            self.assertEqual(DockControllerMixin._eval_dock_backup_result(drv, 1, True, (0.0, 0.0, 0.0)), "fail")
        mock_sleep.assert_not_called()
        drv2 = _make_base_driver()
        drv2.engaged = False
        self.assertEqual(DockControllerMixin._dock_abort_reason(drv2), "DISCONNECTED")

    def test_undock_wheel_drop_send_fail_and_spin_bumper_guards(self):
        from driver.dock_controller_helpers import undock_abort_reason
        from driver.localization_helpers import clear_spin_ev, wait_spin_ev
        drv = _make_base_driver()
        drv.wheel_drops = True
        self.assertIn("Wheel extended", undock_abort_reason(drv))
        drv2 = _make_base_driver()
        drv2._already_off_dock = lambda: None
        drv2._send_line = lambda _line: False
        ok, msg = DriverServicesMixin._run_undock_move(drv2)
        self.assertFalse(ok)
        self.assertIn("disconnected", msg)
        seen_kw = {}
        drv3 = _make_base_driver()
        drv3.bumper_ev.set()
        drv3.snag_ev.set()
        clear_spin_ev(drv3, drv3.rotate_done_ev)
        self.assertFalse(drv3.bumper_ev.is_set())
        self.assertFalse(drv3.snag_ev.is_set())
        drv3._wait_motion_ev = lambda _ev, _t, **kw: (seen_kw.update(kw), "bumper")[1]
        self.assertFalse(wait_spin_ev(drv3, drv3.rotate_done_ev, 2.0))
        self.assertTrue(seen_kw.get("stop_on_bumper"))

    def test_dock_eval_checks_abort_before_no_motion_log(self):
        from unittest.mock import patch
        drv = _make_base_driver()
        drv.goal_cancel_ev.set()
        drv._dock_no_motion_detected = MagicMock(return_value=True)
        drv._dock_abort_reason = lambda: DockControllerMixin._dock_abort_reason(drv)
        drv._eval_dock_backup_post_wait = lambda a, h: DockControllerMixin._eval_dock_backup_post_wait(drv, a, h)
        with patch("driver.dock_controller.time.sleep") as mock_sleep:
            self.assertEqual(DockControllerMixin._eval_dock_backup_result(drv, 1, True, (0.0, 0.0, 0.0)), "fail")
        drv._dock_no_motion_detected.assert_not_called()
        mock_sleep.assert_not_called()

    def test_escape_rotate_and_trim_and_move_reject_snag(self):
        from driver.bumper_sensors import BumperSensorsMixin
        from driver.corner_rotate import CornerRotateMixin
        drv = _make_base_driver()
        drv._make_turn_room = lambda *_a: None
        drv._escape_ready = lambda: True
        drv._escape_turn_ready = lambda: True
        drv.snag_ev.set()
        drv.stalled_ev.set()
        drv.bumper_ev.set()
        seen = {}
        drv._wait_motion_ev = lambda _ev, _t, **kw: (seen.update(kw), "stalled")[1]
        drv._wait_escape_ev = lambda ev, t, stop_on_bumper=False: BumperSensorsMixin._wait_escape_ev(drv, ev, t, stop_on_bumper=stop_on_bumper)
        self.assertFalse(BumperSensorsMixin._rotate_for_escape(drv, 0.5, {0: 1.0}, False, False))
        self.assertFalse(drv.snag_ev.is_set() or drv.stalled_ev.is_set() or drv.bumper_ev.is_set())
        self.assertTrue(seen.get("stop_on_bumper"))
        drv._send_rotate_uart_retry = lambda *_a: "snag"
        self.assertEqual(CornerRotateMixin._run_trim_rotate(drv, 1.0, 0.2, True)["status"], "snag")
        drv._wait_motion_ev = lambda *_a, **_kw: "snag"
        self.assertFalse(MotionPrimitivesMixin._run_move_primitive_body(drv, 0.1, 0.06, False, False)["success"])
        drv.snag_ev.set()
        drv._ir_snag_or_stall = lambda: MotionPrimitivesMixin._ir_snag_or_stall(drv)
        self.assertEqual(MotionPrimitivesMixin._ir_wall_abort(drv, 200.0), "snag")

    def test_confirmed_obs_and_pre_turn_and_edge_hold_abort_guards(self):
        from driver.corner_rotate import CornerRotateMixin
        drv = _make_base_driver()
        drv._send_back_wait = lambda *_a: False
        drv._rotate_away_front_bump = MagicMock()
        drv._maybe_set_edge_hold = lambda *_a: None
        drv._clear_costmaps = lambda **_kw: None
        BumperTapActionsMixin._exec_confirmed_obs_action(drv, {"bmask": 4, "consec": 1, "local_tap_count": 0, "max_back": 0.1, "x": 0.0, "y": 0.0})
        drv._rotate_away_front_bump.assert_not_called()
        drv2 = _make_base_driver()
        drv2.kinematics = {}
        drv2._front_corner_tight = lambda *_a, **_kw: True
        drv2._rear_clear_for_turn_back = lambda: True
        drv2._wait_motion_ev = lambda *_a, **_kw: "snag"
        drv2._abort_status = lambda: None
        drv2._run_pre_turn_backup = lambda: CornerRotateMixin._run_pre_turn_backup(drv2)
        self.assertFalse(CornerRotateMixin._maybe_back_before_rotate(drv2, 0.5))
        drv3 = _make_base_driver()
        drv3.motion_profile = "edge"
        drv3._edge_hold_next_m = 0.4
        drv3._ev_abort_status = lambda: "aborted"
        drv3._path_send_blocked = lambda: PathEventsMixin._path_send_blocked(drv3)
        self.assertEqual(PathEventsMixin._flush_edge_hold_and_send(drv3, {}, [], lambda: True), "aborted")
        self.assertEqual(drv3._sent, [])

    def test_undock_snag_no_stop_dock_wheel_drop_and_spin_obstacle(self):
        from driver.dock_controller_helpers import dock_abort_if_unengaged, send_and_wait_undock_move
        from driver.localization_helpers import clear_spin_ev, wait_spin_ev
        drv = _make_base_driver()
        drv.snag_ev.set()
        drv._wait_motion_ev = lambda *_a, **_kw: "snag"
        self.assertIn("snag", send_and_wait_undock_move(drv))
        self.assertNotIn("#STOP", drv._sent)
        res = SimpleNamespace(success=True, message="")
        drv.wheel_drops = True
        self.assertTrue(dock_abort_if_unengaged(drv, res))
        self.assertFalse(res.success)
        drv2 = _make_base_driver()
        drv2.obstacle_ev.set()
        clear_spin_ev(drv2, drv2.move_done_ev)
        self.assertFalse(drv2.obstacle_ev.is_set())
        seen = {}
        drv2._wait_motion_ev = lambda _ev, _t, **kw: (seen.update(kw), "touch")[1]
        self.assertFalse(wait_spin_ev(drv2, drv2.move_done_ev, 4.0, stop_on_obstacle=True))
        self.assertTrue(seen.get("stop_on_obstacle"))

    def test_undock_pre_move_and_motion_primitives_respect_stop_seq(self):
        from driver.corner_rotate import CornerRotateMixin
        from driver.dock_controller_helpers import send_and_wait_undock_move
        from driver.follow_path_helpers import bump_stop_cancel_seq, prepare_undock_move_locked
        from driver.motion_primitives import MotionPrimitivesMixin
        drv = _make_base_driver()
        drv._active_maneuver_seq = 0
        drv._stop_cancel_seq = 0
        drv._already_off_dock = lambda: 0.6
        bump_stop_cancel_seq(drv)
        ok, msg = DriverServicesMixin._run_undock_move(drv)
        self.assertFalse(ok); self.assertIn("aborted", msg)
        self.assertFalse(prepare_undock_move_locked(drv))
        self.assertIn("aborted", send_and_wait_undock_move(drv))
        self.assertEqual(drv._sent, [])
        self.assertTrue(drv.goal_cancel_ev.is_set())
        drv.goal_cancel_ev.clear()
        drv.uart_recovered_ev = threading.Event()
        drv._motion_fault_active = lambda _ad=False: False
        drv._stop_wheels_on_dock_fault = lambda _ad=False: None
        drv._motion_abort_reason = lambda allow_dock_power=False: ""
        drv._rotate_ready_err = lambda: ""
        self.assertEqual(MotionPrimitivesMixin._check_abort_flags(drv), "cancelled")
        self.assertEqual(MotionPrimitivesMixin._uart_abort_check(drv), "cancelled")
        self.assertEqual(MotionPrimitivesMixin._post_uart_wait_status(drv), "cancelled")
        self.assertEqual(CornerRotateMixin._abort_status(drv)["status"], "cancelled")
        self.assertEqual(MotionPrimitivesMixin.execute_move_primitive(drv, 0.1)["status"], "cancelled")
        self.assertEqual(MotionPrimitivesMixin.execute_corner_creep(drv)["status"], "cancelled")
        self.assertEqual(CornerRotateMixin.execute_rotate_primitive(drv, 0.2)["status"], "cancelled")

    def test_maneuver_ownership_auto_cal_goal_join_and_pending_dock_power(self):
        from driver.auto_calibrator import AutoCalibrator
        from driver.dock_controller import DockControllerMixin
        from driver.dock_controller_helpers import _dock_snap_mode_ok
        from driver.follow_path_helpers import (
            activate_locked_maneuver, begin_maneuver_cancel, cancel_prev_goal_for_nav,
            claim_auto_cal_maneuver, claim_goal_start, end_maneuver_pending,
        )
        from driver.mapping_lifecycle_helpers import auto_cal_start_conflict
        from driver.odometry_tf import OdometryTfMixin
        from driver.robot_backend import StandardRos2Backend
        drv = _make_base_driver()
        drv.backend = None; drv.goal_thread = None; drv._stop_cancel_seq = 0; drv.ctrl_lock = threading.Lock()
        drv.busy_maneuver = "auto_cal"; drv.goal_cancel_ev.set()
        self.assertIn("auto_cal", activate_locked_maneuver(drv, "dock_nav", 0))
        self.assertTrue(drv.goal_cancel_ev.is_set())
        drv.busy_maneuver = None; drv.goal_cancel_ev.clear()
        self.assertEqual(claim_auto_cal_maneuver(drv, clear_cancel=False), 0)
        self.assertEqual(drv._active_maneuver_seq, 0)
        drv.busy_maneuver = None; drv.goal_cancel_ev.set()
        self.assertIsNone(claim_auto_cal_maneuver(drv, clear_cancel=False))
        drv.goal_cancel_ev.clear()
        live_t = SimpleNamespace(is_alive=lambda: True)
        drv.goal_thread = live_t
        self.assertIn("navigation", auto_cal_start_conflict(drv).lower())
        self.assertEqual(claim_goal_start(drv, 0)[0], "busy")
        drv._join_other_goal_thread = lambda: None
        drv._stop_motion_for_cancel = lambda: None
        self.assertIn("stopping", cancel_prev_goal_for_nav(drv, 0)[1])
        drv.goal_thread = None
        drv.vacuum_on = drv.brush_on = drv.side_brush_on = False
        drv._follow_path_handle = None; drv.nav_state = "navigating"
        pre = begin_maneuver_cancel(drv, "undock")
        self.assertFalse(_dock_snap_mode_ok(drv, 0))
        drv._cmd_vel_conn_ok = lambda: True; drv._goal_thread_alive = lambda: False
        self.assertTrue(OdometryTfMixin._cmd_vel_suppressed(drv))
        self.assertIn("undock", auto_cal_start_conflict(drv))
        be = StandardRos2Backend(drv); stopped = []
        be.stop_wheels = lambda: stopped.append(1)
        be._halt_on_dock_power(drv, rising_pwr=True)
        self.assertEqual((drv._stop_cancel_seq, stopped), (pre, []))
        end_maneuver_pending(drv, "undock")
        begin_maneuver_cancel(drv, "dock_nav")
        self.assertFalse(be._can_abort_dock_power(drv, "dock_nav"))
        end_maneuver_pending(drv, "dock_nav")
        drv.ext_pwr = 1; drv.vext_v = 18.0
        drv._dock_stage_and_restage_err = lambda _s=None: (setattr(drv, "ext_pwr", 1), "")[1]
        drv._lidar_dock_servo = lambda: self.fail("should not run servo when powered")
        self.assertTrue(DockControllerMixin._run_dock_sequence(drv, 0)[0])
        cal = AutoCalibrator(); cal._maneuver_seq = 0; drv._stop_cancel_seq = 1
        drv.goal_cancel_ev.clear()
        self.assertTrue(cal._aborted(drv))

    def test_normal_undock_no_deadlock_pending_motor_shutoff_and_cal_stop_ev(self):
        from unittest.mock import patch
        from driver.auto_calibrator import AutoCalibrator
        from driver.auto_calibrator_helpers import cal_under_lock_ready
        from driver.follow_path_helpers import (
            begin_maneuver_cancel, end_maneuver_pending, exec_undock_locked, prepare_undock_move_locked,
        )
        from driver.robot_backend import StandardRos2Backend
        drv = _make_base_driver()
        drv.backend = None; drv.ext_pwr = 1; drv.vext_v = 18.0; drv._stop_cancel_seq = 0
        drv._already_off_dock = lambda: None
        drv._run_undock_move = lambda: DriverServicesMixin._run_undock_move(drv)
        drv.move_done_ev.wait = lambda timeout=10.0: True
        drv._wait_fresh_scan = lambda timeout=3.0: []
        drv._measure_dock_walls = lambda _s: {}
        drv._wait_motion_ev = lambda *_a, **_kw: (setattr(drv, "ext_pwr", 0), setattr(drv, "vext_v", 0.0), "done")[2]
        res = SimpleNamespace(success=False, message="")
        exec_undock_locked(drv, res, 0)
        self.assertTrue(res.success); self.assertIn("#MOVE 340 120", drv._sent)
        drv._active_maneuver_seq = 0; drv.goal_cancel_ev.clear(); drv._stop_cancel_seq = 0
        self.assertTrue(prepare_undock_move_locked(drv))
        drv.vacuum_on = True; drv.brush_on = drv.side_brush_on = False; drv.busy_maneuver = None
        drv._follow_path_handle = None; drv.nav_state = "navigating"
        pre = begin_maneuver_cancel(drv, "undock")
        be = StandardRos2Backend(drv); stopped = []
        be.stop_wheels = lambda: stopped.append(1)
        with patch("driver.robot_backend_ros2.publish_ros2_motors_off") as m_off:
            be._halt_on_dock_power(drv, rising_pwr=True)
        m_off.assert_called_once()
        self.assertEqual((drv.vacuum_on, drv._stop_cancel_seq, stopped), (False, pre, []))
        end_maneuver_pending(drv, "undock")
        cal = AutoCalibrator(); cal._stop_ev.set(); drv.busy_maneuver = "other"
        self.assertFalse(cal_under_lock_ready(cal, drv, False, clear_stop=True)[0])
        self.assertTrue(cal._stop_ev.is_set())
        drv.busy_maneuver = None
        with patch("driver.auto_calibrator.driver_ready_for_cal", return_value=(True, "")):
            self.assertFalse(cal_under_lock_ready(cal, drv, False, clear_stop=True)[0])
        self.assertTrue(cal._stop_ev.is_set())


if __name__ == "__main__":
    unittest.main()
