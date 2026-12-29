# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Regression tests for RX thread fencing, passive reconnect gating, Tier-2 abort, and dock interlocks."""

import pathlib
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock


class RxAndDockInterlocksTests(unittest.TestCase):
    def test_drain_rx_frames_fenced_and_rx_step_catches_value_error(self):
        from driver.esp_transport import EspTransportMixin
        seen = []
        rx = EspTransportMixin.__new__(EspTransportMixin)
        rx.rx_stop_ev, rx.sock = threading.Event(), object()
        rx.get_logger = lambda: MagicMock()
        rx._dispatch_frame = lambda f: seen.append(f)
        old_sock = object()
        self.assertEqual(rx._drain_rx_frames(b"a\x1ab\x1a", old_sock), b"")
        self.assertEqual(seen, [])
        rx.rx_stop_ev.set()
        self.assertEqual(rx._drain_rx_frames(b"a\x1ab\x1a", rx.sock), b"")
        self.assertEqual(seen, [])
        rx.rx_stop_ev.clear()
        rx._recv_rx_chunk = MagicMock(side_effect=ValueError("negative fd"))
        rx._rx_fail = MagicMock()
        ok, buf, _ = rx._rx_step(rx.sock, b"keep", 1.0)
        self.assertFalse(ok)
        self.assertEqual(buf, b"keep")
        rx._rx_fail.assert_called_once()

    def test_teardown_stale_passive_joins_rx_thread_when_sock_none(self):
        from driver.mapping_lifecycle_helpers import teardown_stale_passive_for_engage
        ev = threading.Event()
        fake_t = SimpleNamespace(is_alive=lambda: True, join=MagicMock())
        drv = SimpleNamespace(
            passive_mapping=False, sock=None, rx_stop_ev=ev, rx_thread=fake_t,
            _close_sock_quiet=MagicMock(),
        )
        teardown_stale_passive_for_engage(drv)
        self.assertTrue(ev.is_set())
        fake_t.join.assert_called_once()

    def test_passive_reconnect_rechecks_gen_and_disengaging_after_handshake(self):
        from driver.mapping_controller import MappingControllerMixin
        from driver.mapping_lifecycle_helpers import reconnect_session_busy
        mc = MappingControllerMixin.__new__(MappingControllerMixin)
        mc.rx_stop_ev, mc.engaged, mc.auto_mode, mc._disengaging = threading.Event(), False, False, True
        self.assertTrue(reconnect_session_busy(mc))
        mc._disengaging, mc._passive_reconnect_gen = False, 1
        mc._reconnect_safe_to_engage = lambda: True
        mc._open_bridge_socket = lambda hot_reconnect=True: SimpleNamespace(close=lambda: None)
        def bump_during_handshake():
            mc._passive_reconnect_gen = 2
            return True
        mc._finish_passive_handshake = bump_during_handshake
        mc.passive_mapping = False
        from unittest.mock import patch
        with patch("driver.mapping_controller.start_rx_thread"):
            with self.assertRaises(RuntimeError):
                mc._try_reconnect_passive_inner(1)
        self.assertFalse(mc.passive_mapping)

    def test_tier2_reconnect_aborts_before_switch_bounce_when_aborted(self):
        from driver.esp_transport import EspTransportMixin
        drv = EspTransportMixin.__new__(EspTransportMixin)
        drv.goal_cancel_ev = threading.Event()
        drv.goal_cancel_ev.set()
        drv.ha_switch = MagicMock()
        with self.assertRaises(RuntimeError):
            drv._reconnect_bridge_tier2(True, False, "clean", [0, 0, 0], False)
        drv.ha_switch.assert_not_called()

    def test_esp_path_send_and_ev_abort_enforce_dock_external_power(self):
        from action_msgs.msg import GoalStatus
        from driver.path_events import PathEventsMixin
        from driver.stripe_path import StripePathMixin
        pe = PathEventsMixin.__new__(PathEventsMixin)
        pe.goal_cancel_ev, pe.engaged = threading.Event(), True
        pe.wheel_drops, pe.cliff_active, pe.ext_pwr, pe.vext_v = False, False, 1, 19.0
        pe._stop_all_motion, pe._stop_motion_for_cancel = MagicMock(), MagicMock()
        self.assertTrue(pe._path_send_blocked())
        self.assertEqual(pe._ev_abort_status(), GoalStatus.STATUS_ABORTED)
        pe._stop_all_motion.assert_called_once()
        pe._stop_motion_for_cancel.assert_not_called()
        sp = StripePathMixin.__new__(StripePathMixin)
        sp._goal_dock_power_blocked = lambda: True
        sp._send_line = MagicMock(return_value=True)
        sp.get_logger = lambda: MagicMock()
        self.assertFalse(sp._send_path_to_esp([(1.0, 0.0)], 0.0, False))
        sp._send_line.assert_not_called()

    def test_firmware_dock_power_interlocks_present(self):
        root = pathlib.Path(__file__).resolve().parents[2] / "firmware" / "esp32_bridge" / "parts"
        proto = (root / "40_tcp_protocol.h").read_text(encoding="utf-8")
        sensors = (root / "20_uart_and_sensors.h").read_text(encoding="utf-8")
        motion = (root / "35_motion_control.h").read_text(encoding="utf-8")
        self.assertIn('if (is_docked_power()) { emit_frame("#E BLOCKED docked\\x1A"); return; }', proto)
        self.assertIn("if (nz && is_docked_power())", proto)
        self.assertGreaterEqual(proto.count('if (is_docked_power()) { emit_frame("#E BLOCKED docked\\x1A"); return; }'), 3)
        self.assertIn("if (!dock_drive && (ctrl_mode != MODE_IDLE || wheels_moving))", sensors)
        self.assertIn("inline bool is_bounded_undock_move()", sensors)
        self.assertIn('emit_frame("#E BLOCKED docked\\x1A");', sensors)
        self.assertIn("if (is_docked_power() && !dock_drive_allowed)", motion)
        self.assertIn("(!auto_power_polled && !is_bounded_undock_move())", motion)
        self.assertIn("if ((dist_mm <= 0.0f || dist_mm > 600.0f) && is_docked_power())", proto)
        self.assertIn("if (!nz && (is_docked_power() || wheel_drops || raw_wheel_drop || cliff_hold_active(vel_now_ms)))", proto)

    def test_undock_move_allowed_and_creep_reverse_oversized_uart_blocked_on_dock_power(self):
        from driver.dock_controller_helpers import send_and_wait_undock_move
        from driver.motion_primitives import MotionPrimitivesMixin
        mp = MotionPrimitivesMixin.__new__(MotionPrimitivesMixin)
        mp.engaged, mp.auto_mode, mp.wheel_drops, mp.cliff_active = True, True, False, False
        mp.ext_pwr, mp.vext_v, mp.sock = 1, 19.0, object()
        mp._send_line = MagicMock(return_value=True)
        mp.goal_cancel_ev, mp.stalled_ev, mp.snag_ev, mp.move_done_ev = (threading.Event() for _ in range(4))
        mp.obstacle_ev, mp.bumper_ev, mp.uart_fault_ev, mp.uart_recovered_ev = (threading.Event() for _ in range(4))
        sent = []
        mp._send_line = lambda line: (sent.append(line), mp.move_done_ev.set() if line == "#MOVE 340 120" else None, True)[2]
        mp._wait_motion_cond = lambda _t: None
        self.assertEqual(send_and_wait_undock_move(mp), "")
        self.assertEqual(sent, ["#MOVE 340 120"])
        sent.clear()
        self.assertFalse(mp.execute_corner_creep()["success"])
        self.assertFalse(mp.execute_move_primitive(-0.15)["success"])
        self.assertFalse(mp.execute_move_primitive(1.0)["success"])
        self.assertEqual(sent, [])
        mp.uart_fault_ev.set()
        self.assertEqual(mp._wait_uart_during_motion(allow_dock_power=False), "fault")
        mp.ext_pwr, mp.vext_v, mp.sock = 0, 0.0, None
        self.assertEqual(mp._wait_uart_during_motion(allow_dock_power=False), "fault")

    def test_rooted_bridge_zero_vel_docked_and_hazard_beats_docked_event(self):
        import sys
        root = pathlib.Path(__file__).resolve().parents[2]
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from firmware.rooted_vacuum_bridge import BridgeProtocolSession, LoopbackSimAdapter
        ad = LoopbackSimAdapter(ext_pwr=1, fuel_pct=90.0)
        sess = BridgeProtocolSession(ad)
        self.assertEqual(sess.handle_line("#VEL 0 0"), [])
        self.assertEqual(sess.handle_line("#VEL 0.1 0"), ["#E BLOCKED docked"])
        ad.ext_pwr = 0; ad.vext_v = 0.0
        sess.handle_line("#DOCK_BACK 300 25 20")
        ad.ext_pwr = 1; ad.sensors["wheel_drops"] = True
        ev = sess.tick_motion(0.05)
        self.assertIn("#E WHEEL_DROP", ev)
        self.assertNotIn("#E DOCKED", ev)

    def test_motion_primitives_abort_on_dock_power_and_on_dock_ev_latches_ext_pwr(self):
        from driver.frame_events import FrameEventsMixin
        from driver.motion_primitives import MotionPrimitivesMixin
        mp = MotionPrimitivesMixin.__new__(MotionPrimitivesMixin)
        mp.engaged, mp.wheel_drops, mp.cliff_active = True, False, False
        mp.ext_pwr, mp.vext_v, mp.sock = 1, 19.0, object()
        mp._send_line = MagicMock(return_value=True)
        mp.goal_cancel_ev, mp.stalled_ev, mp.snag_ev, mp.move_done_ev = (threading.Event() for _ in range(4))
        mp.wall_sensor_mm = 20.0
        self.assertEqual(mp._check_abort_flags(allow_dock_power=False), "fault")
        self.assertIsNone(mp._check_abort_flags(allow_dock_power=True))
        self.assertEqual(mp._ir_falloff_poll(125.0), "fault")
        fe = FrameEventsMixin.__new__(FrameEventsMixin)
        fe.ext_pwr, fe.vacuum_on, fe.brush_on, fe.side_brush_on = 0, True, True, True
        fe.dock_ev, fe.dock_result, fe._notify_motion = threading.Event(), "", MagicMock()
        fe._on_dock_ev("DOCKED")
        self.assertEqual(fe.ext_pwr, 1)
        self.assertFalse(fe.vacuum_on or fe.brush_on or fe.side_brush_on)
        self.assertTrue(fe.dock_ev.is_set())

    def test_teardown_failed_mapping_preserves_rx_stop_ev_and_handles_blocked_event(self):
        from driver.frame_events import FrameEventsMixin
        from driver.mapping_lifecycle_helpers import teardown_failed_mapping
        ev = threading.Event()
        fake_t = SimpleNamespace(is_alive=lambda: True, join=MagicMock())
        ctrl = SimpleNamespace(
            passive_mapping=True, sock=None, rx_stop_ev=ev, rx_thread=fake_t,
            _close_sock_quiet=MagicMock(),
        )
        teardown_failed_mapping(ctrl, disconnect=False, force_passive=True)
        self.assertFalse(ev.is_set())
        ctrl._close_sock_quiet.assert_called_once()
        fake_t.join.assert_called_once()
        fe = FrameEventsMixin.__new__(FrameEventsMixin)
        fe.vacuum_on = fe.brush_on = fe.side_brush_on = True
        fe.ext_pwr, fe.last_error = 0, ""
        fe.motion_tracker = SimpleNamespace(record_event=lambda *_a, **_kw: None)
        fe.get_logger = lambda: MagicMock()
        fe._wake_motion_interlock = MagicMock()
        fe._dispatch_event_frame("BLOCKED docked")
        self.assertEqual(fe.ext_pwr, 1)
        self.assertFalse(fe.vacuum_on or fe.brush_on or fe.side_brush_on)
        self.assertIn("docked", fe.last_error)
        fe._wake_motion_interlock.assert_called_once()
        fe.wheel_drops, fe.dock_result = False, ""
        fe._dispatch_event_frame("BLOCKED wheel_drop")
        self.assertEqual((fe.wheel_drops, fe.dock_result), (True, "WHEEL_DROP"))

    def test_esp32_dock_uart_and_standalone_wheel_interlocks(self):
        root = pathlib.Path(__file__).resolve().parents[2]
        fw_dir = root / "firmware" / "esp32_bridge"
        parts = sorted((fw_dir / "parts").glob("*.h"))
        fw20 = (fw_dir / "parts" / "20_uart_and_sensors.h").read_text(encoding="utf-8")
        fw40 = (fw_dir / "parts" / "40_tcp_protocol.h").read_text(encoding="utf-8")
        self.assertEqual((fw_dir / "cordysweeps_bridge.h").read_bytes(), b"".join(p.read_bytes() for p in parts))
        self.assertNotIn("if (ctrl_mode == MODE_DOCK_BACK) return;", fw20)
        self.assertIn("if ((raw_wheel_drop || wheel_drops || is_docked_power()) && wheels_moving)", fw20)
        self.assertIn("desired_vac_pct = 0;\n      desired_brush_rpm = 0;\n      desired_side_brush_pct = 0;\n      raw_clean_motor_mask = 0;\n      clear_aux();", fw20)
        self.assertIn("inline bool reject_if_uart_fault()", fw40)
        self.assertIn("stop_clean_motors_for_dock(uart);", fw40)
        self.assertGreaterEqual(fw40.count("ctrl_mode == MODE_DOCK_BACK || uart_recovering || uart_dead"), 3)
        self.assertIn("uart_recovering || uart_dead || (managed_mode && final_on_mask != 0 && ctrl_mode == MODE_DOCK_BACK)", fw40)
        self.assertIn("inline bool reject_if_wheel_drop()", fw40)
        self.assertGreaterEqual(fw40.count("reject_if_wheel_drop()) return;"), 6)
        self.assertIn("&& v_cmd <= 0.005f && !(bmask & 48)", fw20)
        self.assertIn("ctrl_mode != MODE_ROTATE || rot_rem >= -0.01f", fw20)
        fw35 = (fw_dir / "parts" / "35_motion_control.h").read_text(encoding="utf-8")
        self.assertGreaterEqual(fw35.count("last_bump_mask == 0 &&"), 3)
        self.assertIn("if (near_edge_plane && last_bump_mask == 0)", fw35)
        self.assertIn("if (last_bump_mask != 0 && !active_side_graze)", fw35)
        self.assertIn("inline void clear_motion_targets_only()", fw40)
        self.assertIn("inline void halt_motion_to_idle(esphome::uart::UARTComponent *uart)", fw40)
        self.assertIn("stop_wheels_only(uart);", fw40)
        self.assertIn("if (active_rec) clear_motion_targets_only();", fw40)
        self.assertIn("side_switched = (side_graze_until_ms > 0", fw20)
        self.assertIn("pending_motor_update = false;", fw40)
        self.assertIn('emit_frame("#E BAD_PATH\\x1A");', fw40)
        self.assertIn("if (was_dock) halt_motion_to_idle(uart);", fw40)
        self.assertIn('if (was_dock) emit_frame("#E DOCK_MISS\\x1A");', fw40)
        self.assertNotIn("|| bmask != side_graze_last_mask", fw20)
        self.assertIn("clampf(spd_mms * 0.001f, 0.015f, 0.035f)", fw40)
        self.assertIn("if (nz && reject_if_cliff_hold()) return;", fw40)
        self.assertIn("if (last_bump_mask != 0) {", fw40)
        self.assertIn("} else if (wheels_moving || v_cmd != 0.0f || w_cmd != 0.0f) {\n        stop_wheels_only(uart);", fw40)
        tm_off = fw40[fw40.index("if (is_testmode_off_cmd(line))"):fw40.index('} else if (istarts_with_word(line, "setmotor"))')]
        self.assertNotIn("uart_recovering = false;", tm_off)
        pwr_fn = fw20[fw20.index("inline void maybe_stop_clean_motors_on_pwr()"):fw20.index("inline bool handle_cliff_sensor(")]
        self.assertNotIn("analog_refresh_pending = false;", pwr_fn)

    def test_rooted_bridge_dock_steer_cap_and_bumper_dock_miss(self):
        import sys
        root = pathlib.Path(__file__).resolve().parents[2]
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from firmware.rooted_vacuum_bridge import BridgeProtocolSession, LoopbackSimAdapter
        ad = LoopbackSimAdapter(ext_pwr=0, fuel_pct=85.0)
        sess = BridgeProtocolSession(ad)
        self.assertEqual(sess.handle_line("#DOCK_BACK 50000 25 20"), ["#ACK DOCK_BACK"])
        self.assertEqual(sess._motion["target"], -1.50)
        x0, y0 = sess._motion["x0"], sess._motion["y0"]
        ad.odom_x = x0 - 0.50
        sess.handle_line("#DOCK_STEER 0 25 5000")
        self.assertEqual((sess._motion["x0"], sess._motion["y0"]), (x0, y0))
        self.assertEqual(sess._motion["target"], -1.50)
        ad.sensors["bmask"] = 2
        ev = sess.tick_motion(0.05)
        self.assertIn("#E BUMPER 2", ev)
        self.assertIn("#E DOCK_MISS", ev)
        # Held bumper bit during dock_back still halts with #E DOCK_MISS; negative rem_mm ignored when clear
        ad.sensors["bmask"] = 0; sess._prev_bmask = 0
        self.assertEqual(sess.handle_line("#DOCK_BACK 400 25 20"), ["#ACK DOCK_BACK"])
        self.assertEqual(sess.handle_line("#VAC 70"), ["#E MOTOR_INTERLOCK vac"])
        self.assertEqual(sess.handle_line("#BRUSH 1200"), ["#E MOTOR_INTERLOCK brush"])
        self.assertEqual(sess.handle_line("#SIDE_BRUSH 50"), ["#E MOTOR_INTERLOCK side_brush"])
        sess.handle_line("#DOCK_STEER 0 25 -500")
        self.assertEqual(sess._motion["target"], -0.4)
        ad.sensors["bmask"] = 2; sess._prev_bmask = 2
        self.assertIn("#E DOCK_MISS", sess.tick_motion(0.05))
        # step() setting ext_pwr + wheel_drops in same tick reports WHEEL_DROP, not DOCKED
        ad.sensors["bmask"] = 0; sess._prev_bmask = 0; ad.ext_pwr = 0; ad.vext_v = 0.0
        self.assertEqual(sess.handle_line("#DOCK_BACK 400 25 20"), ["#ACK DOCK_BACK"])
        ad.step = lambda _dt: (setattr(ad, "ext_pwr", 1), ad.sensors.__setitem__("wheel_drops", True))
        ev2 = sess.tick_motion(0.05)
        self.assertIn("#E WHEEL_DROP", ev2)
        self.assertNotIn("#E DOCKED", ev2)
        self.assertTrue(sess._wheel_drop_hold)

    def test_ir_falloff_poll_uart_fault_and_timeout_stops_wheels(self):
        from driver.motion_primitives import MotionPrimitivesMixin
        mp = MotionPrimitivesMixin.__new__(MotionPrimitivesMixin)
        mp.engaged, mp.wheel_drops, mp.cliff_active = True, False, False
        mp.ext_pwr, mp.vext_v, mp.sock = 0, 0.0, object()
        mp.wall_sensor_mm = 20.0
        mp.goal_cancel_ev, mp.stalled_ev, mp.snag_ev, mp.move_done_ev, mp.uart_fault_ev, mp.obstacle_ev, mp.bumper_ev = (threading.Event() for _ in range(7))
        sent = []
        mp._send_line = lambda line: (sent.append(line), True)[1]
        mp._wait_motion_cond = lambda _t: None
        mp._wait_uart_during_motion = MagicMock(return_value="uart_recovered")
        mp.uart_fault_ev.set()
        self.assertEqual(mp._ir_falloff_poll(125.0), "uart_recovered")
        mp._wait_uart_during_motion.assert_called_once_with(allow_dock_power=False)
        mp.uart_fault_ev.clear()
        self.assertEqual(mp._wait_ir_falloff_loop(0.0, 125.0), "timeout")
        self.assertEqual(sent, ["#STOP_WHEELS"])
        # All three motion primitives report success=False on timeout and uart_recovered
        mp._send_move_m = MagicMock(return_value=True)
        mp._wait_fresh_scan = MagicMock()
        mp._front_min_lidar = MagicMock(return_value=9.9)
        mp._recommended_corner_back = MagicMock(return_value=0.05)
        mp.odom_x = mp.odom_y = 0.0
        mp.bridge_caps = {"wall": True}
        mp.kinematics = {"wall_sensor_side": "right"}
        mp.get_logger = lambda: MagicMock()
        for bad_st in ("timeout", "uart_recovered"):
            mp._wait_motion_ev = MagicMock(return_value=bad_st)
            mp._wait_ir_falloff_loop = MagicMock(return_value=bad_st)
            self.assertFalse(mp._run_move_primitive_body(0.2, 0.1, False, False)["success"])
            self.assertFalse(mp._do_corner_creep_drive(0.05, 0.1, 0.15, 0.15, 0.05)["success"])
            self.assertFalse(mp._move_reverse_with_ir_falloff(-0.1, 0.06, 0.0)["success"])

    def test_stale_live_state_aborts_edge_furn_stripe_and_recovery_loops(self):
        from web.mission_phase_helpers import post_recover_fresh_status, runner_fresh_status
        from web.mission_phases import MissionPhasesMixin
        from web.mission_phases_helpers import ensure_edge_engaged_impl, prepare_edge_step_impl, quick_edge_precheck_impl
        from web.mission_stripes import MissionStripesMixin
        from web.mission_stripes_helpers import _ensure_furn_engaged, ensure_stripe_engaged_impl, prepare_furn_step_impl
        aborts = []
        stale_mgr = SimpleNamespace(get_live_state=lambda **_kw: {"status": {"engaged": True}, "stale": True})
        runner = SimpleNamespace(
            mgr=stale_mgr, cancel_ev=threading.Event(),
            _abort=lambda _rs, st, msg, **_kw: (aborts.append((st, msg)), False)[1],
            _recover_disconnect=lambda *_a, **_kw: True,
            _resume_after_recharge=lambda *_a, **_kw: True,
            _check_recharge_and_resume=lambda *_a, **_kw: (True, False, {"engaged": True}),
            _maybe_recharge=lambda *_a, **_kw: ("ok", 1.0, True),
        )
        rs = {"vacuum": True, "brush": True, "leg_start_ts": 0.0, "dock_after": False, "room_metrics": [], "recharge_cycles": 0, "step_done": 0, "total_steps": 1}
        self.assertEqual(runner_fresh_status(runner), ({"engaged": True}, True))
        self.assertEqual(post_recover_fresh_status(runner, rs, "ctx"), (None, False))
        self.assertEqual(quick_edge_precheck_impl(runner, rs, [], "Kitchen"), "fault")
        self.assertFalse(prepare_edge_step_impl(runner, rs, [{"x": 0, "y": 0}], 0, "Kitchen")[2])
        self.assertFalse(ensure_edge_engaged_impl(runner, rs, {"engaged": False}, "Kitchen")[1])
        self.assertFalse(prepare_furn_step_impl(runner, rs, {"x": 0, "y": 0}, "Kitchen")[2])
        self.assertFalse(_ensure_furn_engaged(runner, rs, {"engaged": False}, False, "Kitchen")[2])
        self.assertFalse(ensure_stripe_engaged_impl(runner, rs, {"engaged": False}, 0, "Kitchen"))
        self.assertFalse(MissionStripesMixin._step_stripe_loop_iter(runner, rs, {"idx": 0}, [{"x": 0, "y": 0}], "z1", "Kitchen", 0, [])[1])
        self.assertFalse(MissionPhasesMixin._check_recharge_and_resume(runner, rs, {"x": 0, "y": 0}, "Kitchen", "edge", "Kitchen", "edge", "edge")[0])
        self.assertEqual(MissionPhasesMixin._retry_edge_goal_live_map_checked(runner, rs, {"x": 0, "y": 0}, "fail", 5.0, "edge", False), ("fault", False))
        self.assertFalse(MissionPhasesMixin._refresh_after_edge_replan(runner, rs, "Kitchen", (0.0, 0.0, 0.0))[2])
        self.assertGreaterEqual(len(aborts), 10)

    def test_mid_mission_recharge_ros2_requires_dock_and_undock_and_shared_floor_reset(self):
        from unittest.mock import patch
        from web.mission_phase_helpers import can_mid_mission_recharge
        from web.routes_floors import reset_shared_floor_robot_state
        with patch("web.standby_helpers._is_ros2_cmd_vel_backend", return_value=True):
            with patch("driver.robot_backend_ros2.ros2_dock_service_configured", return_value=True):
                with patch("driver.robot_backend_ros2.ros2_undock_service_configured", return_value=True):
                    with patch("web.mission_helpers_ops._has_sup_token", return_value=False):
                        self.assertFalse(can_mid_mission_recharge(SimpleNamespace(), True))
                    with patch("robot_tuning_env.active_robot_backend_state", return_value=("", "corrupt")):
                        self.assertFalse(can_mid_mission_recharge(SimpleNamespace(), True))
                    with patch("robot_tuning_env.active_robot_backend_state", return_value=("ros2_cmd_vel", "")), patch("web.mission_helpers_ops._has_sup_token", return_value=True), patch("web.mission_helpers_ops._has_ha_fuel_target", return_value=True):
                        self.assertTrue(can_mid_mission_recharge(SimpleNamespace(), True))
                with patch("driver.robot_backend_ros2.ros2_undock_service_configured", return_value=False):
                    self.assertFalse(can_mid_mission_recharge(SimpleNamespace(), True))
        self.assertFalse(can_mid_mission_recharge(SimpleNamespace(), False))
        diag = SimpleNamespace(clear_error=MagicMock())
        mgr = SimpleNamespace(
            preview_gen=1, last_preview={"w": 1}, error_state="boom", last_motion_summary="bad",
            stack_mode="error", nav_state="error", last_amcl=[1.0, 2.0, 0.5], has_known_pose=True,
            _last_pose_save_ts=5.0, _last_saved_pose=[1.0, 2.0, 0.5], _dock_snap_ext_pwr=1,
            _state_cache_val={"x": 1}, _state_cache_ts=9.0, latest_status={"amcl": [1.0, 2.0, 0.5]},
            is_running=lambda: False, diag=diag,
        )
        mission = SimpleNamespace(state="fault", message="err", active_tracker=None, completed_zones=set(), active_zones=[], active_zone_id=None, active_phase="", wp_index=0, wp_total=0)
        reset_shared_floor_robot_state(mgr, mission, {"id": "a"}, {"id": "b"}, switched=False)
        self.assertIsNone(mgr.error_state)
        diag.clear_error.assert_called_once()
        self.assertEqual((mgr.stack_mode, mgr.nav_state, mgr.has_known_pose, mission.state), ("standby", "standby", False, "idle"))

    def test_dirty_switch_calib_guard_and_target_edit_resets_state(self):
        from web.routes_robots import _calib_write_busy_msg, _sync_updated_robot
        dirty_mgr = SimpleNamespace(_bridge_switch_dirty=True, is_running=lambda: False, active_zone_id=None)
        self.assertIn("bridge switch", _calib_write_busy_msg(dirty_mgr, None, SimpleNamespace(active=False)))
        diag = SimpleNamespace(clear_error=MagicMock())
        mgr = SimpleNamespace(
            preview_gen=1, last_preview={"w": 1}, error_state="old", last_motion_summary="bad",
            stack_mode="error", nav_state="error", last_amcl=[1.0, 2.0, 0.5], has_known_pose=True,
            _last_pose_save_ts=5.0, _last_saved_pose=[1.0, 2.0, 0.5], _dock_snap_ext_pwr=1,
            _state_cache_val={"x": 1}, _state_cache_ts=9.0, latest_status={"amcl": [1.0, 2.0, 0.5]},
            is_running=lambda: False, diag=diag, robot_host="old", robot_port=9100,
            bridge_switch_entity="", robot_backend="esp32_bridge", active_robot_id="a", _robot_target_synced=True,
        )
        cal = SimpleNamespace(draft={"wheel_base_m": 0.25}, error="", message="", lock=None, robot_host="old", robot_port=9100, bridge_switch_entity="")
        mission = SimpleNamespace(state="fault", message="err", active_tracker=None, completed_zones=set(), active_zones=[], active_zone_id=None, active_phase="", wp_index=0, wp_total=0)
        _sync_updated_robot(mgr, mission, cal, "a", {"id": "a", "name": "A", "host": "new", "port": 9100}, True, {"active_robot": "a"})
        self.assertEqual(cal.draft, {})
        self.assertEqual(mgr.last_preview, {"waypoints": [], "segments": [], "stats": {}})
        self.assertIsNone(mgr.error_state)
        self.assertFalse(mgr.has_known_pose)
        self.assertEqual(mission.state, "idle")
        diag.clear_error.assert_called_once()

    def test_stale_disconnect_drift_stripe_and_corner_creep_timeout(self):
        from driver.motion_primitives import MotionPrimitivesMixin
        from web.mission_helpers import MissionHelpersMixin
        from web.mission_phase_helpers import disconnect_abort_reason
        from web.mission_stripes import MissionStripesMixin
        from firmware.rooted_vacuum_bridge import BridgeProtocolSession, LoopbackSimAdapter
        self.assertEqual(disconnect_abort_reason((0, 0), {"engaged": False})[1], "disengaged")
        stale_mgr = SimpleNamespace(get_live_state=lambda **_kw: {"status": {"amcl": [0, 0, 0], "last_error": ""}, "stale": True}, get_logger=lambda: MagicMock())
        r = SimpleNamespace(mgr=stale_mgr, _stripe_retry_cleaned_ok=lambda *_a: False, _should_retry_edge_waypoint_via_live_map=lambda *_a: False)
        self.assertIsNone(MissionStripesMixin._live_pose_xy(r))
        self.assertEqual(MissionStripesMixin._retry_stripe_via_live_map(r, {"tracker": None}, {"x": 0, "y": 0, "yaw": 0}, "fail", 5.0, "R", 0, False), "fault")
        self.assertTrue(MissionHelpersMixin._driver_drift_aborted(r, "done:6"))
        mp = MotionPrimitivesMixin.__new__(MotionPrimitivesMixin)
        mp.odom_x = mp.odom_y = 0.0; mp.engaged, mp.wheel_drops, mp.cliff_active = True, False, False
        mp.ext_pwr, mp.vext_v, mp.sock = 0, 0.0, object()
        mp.goal_cancel_ev, mp.stalled_ev, mp.snag_ev, mp.move_done_ev, mp.uart_fault_ev, mp.obstacle_ev, mp.bumper_ev = (threading.Event() for _ in range(7))
        mp._send_move_m = MagicMock(return_value=True); mp._wait_fresh_scan = MagicMock()
        mp._front_min_lidar = MagicMock(return_value=9.9); mp._recommended_corner_back = MagicMock(return_value=0.05)
        touts = []
        mp._wait_motion_ev = lambda _ev, t, **_kw: (touts.append(t), "done")[1]
        mp._do_corner_creep_drive(0.16, 0.16, 0.15, 0.15, 0.05)
        self.assertGreaterEqual(touts[0], 5.5)
        ad = LoopbackSimAdapter(ext_pwr=0, fuel_pct=85.0); sess = BridgeProtocolSession(ad)
        sess.handle_line("#DOCK_BACK 400 25 20"); ad.sensors["bmask"] = 2
        ev = sess.handle_line("#DOCK_STEER 0 25 200")
        self.assertIn("#E BUMPER 2", ev); self.assertIn("#E DOCK_MISS", ev)
        self.assertIsNone(sess._motion)
        # Corner creep skips safely when front LIDAR returns sentinel 9.9
        self.assertEqual(mp._corner_creep_after_scan(0.012, 0.095)["status"], "no_front_lidar")
        self.assertFalse(mp._corner_creep_after_scan(0.012, 0.095)["success"])
        # Rooted bridge blocks held bumper on #VEL/#MOVE/#PATH and handles health drop in step()
        ad.sensors["bmask"] = 2; sess._prev_bmask = 2
        self.assertEqual(sess.handle_line("#VEL 0.2 0"), ["#E BUMPER 2"])
        self.assertEqual(sess.handle_line("#MOVE 200 100"), ["#E BUMPER 2"])
        self.assertEqual(sess.handle_line("#PATH 0 0 0.5,0.0"), ["#E BUMPER 2"])
        self.assertEqual(sess.handle_line("#ROTATE 1.0 0.5"), ["#E BUMPER 2"])
        self.assertEqual(sess.handle_line("#ROTATE_REL 0.5 0.5"), ["#E BUMPER 2"])
        self.assertIsNone(sess._motion)
        ad.sensors["bmask"] = 0; sess._prev_bmask = 0
        sess.handle_line("#MOVE 200 100")
        ad.step = lambda _dt: setattr(ad, "_healthy", False)
        ad.is_healthy = lambda: getattr(ad, "_healthy", True)
        self.assertEqual(sess.tick_motion(0.05), ["#E HW_DISCONNECTED"])

    def test_ros2_skips_turn_primitives_and_rooted_bridge_path_and_edge_speed(self):
        from web.mission_phase_helpers import uses_nav2_turn_primitives
        from web.mission_phases import MissionPhasesMixin
        from web.mission_stripes import MissionStripesMixin
        from web.mission_stripes_helpers import run_furn_corner_impl
        from firmware.rooted_vacuum_bridge import BridgeProtocolSession, LoopbackSimAdapter
        from firmware.rooted_vacuum_bridge.motion_stepper import parse_path_points, step_path_follow
        from unittest.mock import patch
        ros2_mgr = SimpleNamespace(robot_backend="ros2_cmd_vel", _robot_target_synced=True, call_driver=MagicMock())
        r = SimpleNamespace(mgr=ros2_mgr, _advance_stripe_skip=lambda ctx, ni: (ctx.__setitem__("idx", ni), True)[1])
        with patch("robot_tuning_env.active_robot_backend_state", return_value=("ros2_cmd_vel", "")):
            self.assertTrue(uses_nav2_turn_primitives(ros2_mgr))
            self.assertEqual(MissionPhasesMixin._exec_quick_edge_wp(r, {"action": "rotate", "yaw": 0.5}, None, True, True), "ok")
            self.assertEqual(MissionPhasesMixin._step_edge_corner_wp(r, {}, "rotate", {}, 0, 2, "R"), ("next", 1, None, True))
            MissionPhasesMixin._finish_corner_after_drive(r, [{"corner": "inside"}, {"action": "reverse"}], 0, {"corner": "inside"}, "R")
            self.assertEqual(run_furn_corner_impl(r, {}, {"action": "reverse"}, 2, "R"), (3, True))
            self.assertTrue(MissionStripesMixin._exec_stripe_rotate(r, {"tracker": None}, {"idx": 0}, [], {"action": "rotate"}, {}, "R"))
        ros2_mgr.call_driver.assert_not_called()
        self.assertEqual(parse_path_points("0 0 0.5,0.0 0.5,nan 1.0,0.0"), [])
        ad = LoopbackSimAdapter(ext_pwr=0, fuel_pct=90.0); sess = BridgeProtocolSession(ad)
        sess.handle_line("#GEOM2 max_v=0.22 edge_v=0.09"); sess.handle_line("#PROFILE EDGE")
        self.assertEqual(sess.handle_line("#PATH 0 0 0.5,0.0 0.5,nan 1.0,0.0"), ["#E BAD_PATH"])
        self.assertEqual(sess.handle_line("#PATH 0 0 0.5,0.0"), ["#ACK PATH 1"])
        step_path_follow(sess, (0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertAlmostEqual(ad.vx, 0.09, places=3)

    def test_esp32_halt_and_graze_guards_plus_rooted_deadman_filtering(self):
        from firmware.rooted_vacuum_bridge import BridgeProtocolSession, LoopbackSimAdapter
        from firmware.rooted_vacuum_bridge.cordysweeps_linux_bridge import CordySweepsBridgeServer
        root = pathlib.Path(__file__).resolve().parents[2] / "firmware" / "esp32_bridge" / "parts"
        proto = (root / "40_tcp_protocol.h").read_text(encoding="utf-8")
        sensors = (root / "20_uart_and_sensors.h").read_text(encoding="utf-8")
        self.assertIn("edge_hold_rem_m = 0.0f;", proto)
        self.assertIn("bool active_rec = !is_docked_power() && !wheel_drops && !raw_wheel_drop &&", proto)
        self.assertIn("side_graze_until_ms = nonzero_deadline(now_ms, 550u);", sensors)
        self.assertIn("if (turret_bump || side_switched || bumper_cooldown_ms == 0", sensors)
        self.assertIn("retract_hold_until_ms = 0;\n    if (!cliff_hold_active(esphome::millis())) cliff_retract_hold_until_ms = 0;", sensors)
        self.assertNotIn("retract_hold_until_ms = 0; cliff_retract_hold_until_ms = 0;", proto.split("stop_clean_motors_for_dock")[0])
        ad = LoopbackSimAdapter(ext_pwr=0, fuel_pct=90.0)
        srv = CordySweepsBridgeServer.__new__(CordySweepsBridgeServer)
        srv.session = BridgeProtocolSession(ad)
        for cmd, out in (
            ("#EDGE_HOLD", ["#ACK EDGE_HOLD"]), ("#EDGE_HOLD 0.1", ["#ACK EDGE_HOLD"]),
            ("SetMotor VacuumOn", ["#ACK MOTOR"]), ("#PATH", ["#E BAD_PATH"]),
            ("#VEL 0.1", ["#E BAD_VEL"]), ("#PROFILE nope", ["#E BAD_PROFILE nope"]),
            ("BOGUS", ["#E UNKNOWN_CMD BOGUS"]), ("#DOCK_STEER 0.1 24 80", []),
        ):
            self.assertFalse(srv._is_keepalive_cmd(cmd, out), cmd)
        self.assertTrue(srv._is_keepalive_cmd("#ROAM_CHECK", ["#ACK ROAM_CHECK"]))
        self.assertTrue(srv._is_keepalive_cmd("#VEL 0.1 0.0", []))
        srv.session._motion = {"kind": "dock_back"}
        self.assertTrue(srv._is_keepalive_cmd("#DOCK_STEER 0.1 24 80", []))
