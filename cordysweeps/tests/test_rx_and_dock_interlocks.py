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
        self.assertIn("if ((v != 0.0f || w != 0.0f) && is_docked_power())", proto)
        self.assertGreaterEqual(proto.count('if (is_docked_power()) { emit_frame("#E BLOCKED docked\\x1A"); return; }'), 3)
        self.assertIn("if (!dock_forward_undock && (ctrl_mode != MODE_IDLE || wheels_moving))", sensors)
        self.assertIn("inline bool is_bounded_undock_move()", sensors)
        self.assertIn('emit_frame("#E BLOCKED docked\\x1A");', sensors)
        self.assertIn("if (is_docked_power() && !dock_drive_allowed)", motion)
        self.assertIn("(!auto_power_polled && !is_bounded_undock_move())", motion)
        self.assertIn("if ((dist_mm <= 0.0f || dist_mm > 605.0f) && is_docked_power())", proto)
        self.assertIn("if (v == 0.0f && w == 0.0f && is_docked_power())", proto)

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
