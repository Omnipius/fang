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
        self.assertIn("if (ctrl_mode != MODE_IDLE && !(ctrl_mode == MODE_MOVE && move_dir > 0.0f))", sensors)
        self.assertIn("if (is_docked_power() && !dock_drive_allowed)", motion)
