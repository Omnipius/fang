#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit and firmware-contract tests for cliff sensor debouncing, backoff, and avoid-before-latch."""

import os
from pathlib import Path
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_DIR = str(REPO_ROOT / "vacra" / "app")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from ros_stubs import install_ros_stubs  # noqa: E402

install_ros_stubs()

from driver.cliff_avoid import (
    handle_cliff_avoid_frame,
    handle_goal_cliff_avoid,
    record_cliff_avoid_or_escalate,
    retry_rotate_after_cliff_avoid,
    wait_cliff_hold_settle,
)
from driver.corner_rotate import CornerRotateMixin
from driver.frame_events import FrameEventsMixin
from driver.motion_primitives import MotionPrimitivesMixin
from driver.path_follower import PathFollowerMixin


def _make_cliff_driver():
    drv = SimpleNamespace(
        amcl_pose=(1.0, 2.0, 0.0),
        kinematics={},
        vacuum_on=True,
        brush_on=True,
        side_brush_on=False,
        cliff_active=False,
        wheel_drops=False,
        engaged=True,
        last_error="",
        cliff_avoid_ev=threading.Event(),
        _cliff_avoid_history=[],
        _bumper_lock=threading.Lock(),
        stamped=[],
        hazards=[],
        published=0,
        notified=0,
        woken=0,
        logger=MagicMock(),
    )
    drv._append_hazard_pts = lambda now_h, pts: drv.hazards.append((now_h, pts))
    drv._stamp_confirmed_obstacle_to_live_env = lambda pts: drv.stamped.append(pts)
    drv._publish_bumper_cloud = lambda: setattr(drv, "published", drv.published + 1)
    drv._notify_motion = lambda: setattr(drv, "notified", drv.notified + 1)
    drv._wake_motion_interlock = lambda: setattr(drv, "woken", drv.woken + 1)
    drv.get_logger = lambda: drv.logger
    drv._append_hazard_locked = lambda pts: FrameEventsMixin._append_hazard_locked(drv, pts)
    drv._call_if_present = lambda name, *args: FrameEventsMixin._call_if_present(drv, name, *args)
    drv._stamp_cliff_hazard = lambda ev, set_error=True: FrameEventsMixin._stamp_cliff_hazard(drv, ev, set_error=set_error)
    drv._latch_cliff_fault = lambda ev: FrameEventsMixin._latch_cliff_fault(drv, ev)
    return drv


def _make_path_ps(max_rec: int = 4) -> dict:
    return {"x": 2.0, "y": 2.0, "yaw": 0.0, "allow_goal_nudge": True, "recoveries": 0, "max_recoveries": max_rec}


class CliffDebounceAndAvoidanceTests(unittest.TestCase):
    def test_firmware_debounce_backoff_and_fail_closed_contracts(self):
        parts = REPO_ROOT / "firmware" / "esp32_bridge" / "parts"
        hdr = (parts / "00_header_and_types.h").read_text(encoding="utf-8")
        lds = (parts / "10_lds_tap_and_transport.h").read_text(encoding="utf-8")
        uart = (parts / "20_uart_and_sensors.h").read_text(encoding="utf-8")
        mot = (parts / "35_motion_control.h").read_text(encoding="utf-8")
        tcp = (parts / "40_tcp_protocol.h").read_text(encoding="utf-8")
        sched = (parts / "50_scheduler_and_wifi.h").read_text(encoding="utf-8")

        for sym in ("cliff_streak", "cliff_confirm_pending", "cliff_post_retract_verify", "cliff_avoid_count"):
            self.assertIn(sym, hdr)
        self.assertIn("inline void reset_cliff_debounce_state()", lds)
        self.assertIn("inline void reset_cliff_avoid_budget()", lds)
        self.assertIn('emit_cliff_event("CLIFF_AVOID", side_ch, dm, now_ms);', uart)
        self.assertIn('emit_cliff_event("CLIFF", side_ch, dm, now_ms);', uart)
        self.assertIn("dm < (cliff_thresh_mm + 40.0f)", uart)
        self.assertIn("if (cliff_confirm_pending)", mot)
        self.assertIn("if (cliff_post_retract_verify) last_analog_ms = 0;", mot)
        self.assertGreaterEqual(tcp.count("reset_cliff_debounce_state();"), 3)
        self.assertGreaterEqual(sched.count('emit_cliff_event("CLIFF", s_ch, s_mm, now_ms);'), 2)

        # Bundled vacra_bridge.h must stay in sync with parts/*.h.
        from importlib.util import module_from_spec, spec_from_file_location
        spec = spec_from_file_location("bundle_vacra_bridge", str(REPO_ROOT / "scripts" / "bundle_vacra_bridge.py"))
        mod = module_from_spec(spec)
        spec.loader.exec_module(mod)
        bundled = (REPO_ROOT / "firmware" / "esp32_bridge" / "vacra_bridge.h").read_bytes()
        expected, _ = mod.build_bundle(str(parts))
        self.assertEqual(bundled, expected)
        bundle_txt = expected.decode("utf-8")
        self.assertLess(
            bundle_txt.index("inline void reset_cliff_debounce_state()"),
            bundle_txt.index("reset_cliff_debounce_state();"),
        )
        self.assertLess(
            bundle_txt.index("inline void reset_cliff_avoid_budget()"),
            bundle_txt.index("reset_cliff_avoid_budget();"),
        )

    def test_cliff_avoid_stamps_barrier_without_latching_until_repeated(self):
        drv = _make_cliff_driver()
        FrameEventsMixin._handle_cliff_meta_ev(drv, "CLIFF_AVOID L 82")
        self.assertFalse(drv.cliff_active)
        self.assertEqual(drv.last_error, "")
        self.assertTrue(drv.cliff_avoid_ev.is_set())
        self.assertEqual(drv.published, 1)
        self.assertTrue(drv.stamped and drv.hazards)
        self.assertEqual(drv.woken, 0)
        self.assertEqual(drv.notified, 1)

        # Second avoid within window stays non-latched.
        drv.cliff_avoid_ev.clear()
        FrameEventsMixin._handle_cliff_meta_ev(drv, "CLIFF_AVOID L 84")
        self.assertFalse(drv.cliff_active)
        self.assertEqual(drv.woken, 0)

        # Third avoid within 45s escalates to full latched cliff fault.
        FrameEventsMixin._handle_cliff_meta_ev(drv, "CLIFF_AVOID L 85")
        self.assertTrue(drv.cliff_active)
        self.assertFalse(drv.vacuum_on)
        self.assertFalse(drv.brush_on)
        self.assertIn("Cliff hazard", drv.last_error)
        self.assertEqual(drv.woken, 1)

        # Old history outside 45s prunes cleanly.
        self.assertFalse(record_cliff_avoid_or_escalate(drv, "CLIFF_AVOID L 82", now_m=1e9))
        self.assertEqual(len(drv._cliff_avoid_history), 1)

    def test_goal_cliff_avoid_backs_off_replans_and_skips_when_unreachable(self):
        drv = _make_cliff_driver()
        drv.cliff_avoid_ev.set()
        ps = _make_path_ps()
        calls = []
        drv._suppress_rejoin_if_needed = lambda _ps: calls.append("suppress")
        drv._obstacle_rear_ok = lambda: 0.12
        drv._send_back_wait = lambda d, t: (calls.append(("back", round(d, 3))), True)[1]
        drv._recovery_aborted = lambda: False
        drv._clear_costmaps = lambda: calls.append("clear")
        drv._wait_fresh_scan = lambda timeout=2.0: calls.append("scan")
        drv._plan_with_recovery = lambda *a, **kw: [(1.0, 2.0), (1.5, 2.5)]
        drv._flush_edge_hold_and_send = lambda _ps, pts, _ab, is_ideal=False: (calls.append(("send", pts, is_ideal)), None)[1]
        drv._stop_motion_for_cancel = lambda: calls.append("stop")
        drv._ev_abort_status = lambda: 6

        with patch("driver.cliff_avoid.time.sleep"):
            res = handle_goal_cliff_avoid(drv, ps, lambda: False)
        self.assertIsNone(res)
        self.assertFalse(drv.cliff_avoid_ev.is_set())
        self.assertFalse(drv.cliff_active)
        self.assertIn(("back", 0.06), calls)
        self.assertIn("clear", calls)
        self.assertIn(("send", [(1.0, 2.0), (1.5, 2.5)], False), calls)

        # When replan yields no path, skip single waypoint without latching cliff_active.
        drv._plan_with_recovery = lambda *a, **kw: []
        with patch("driver.cliff_avoid.time.sleep"):
            res_skip = handle_goal_cliff_avoid(drv, ps, lambda: False)
        self.assertEqual(res_skip, 6)
        self.assertFalse(drv.cliff_active)
        self.assertIn("waypoint skipped", drv.last_error)

        # If ESP32 escalates to cliff_active during settle, abort immediately.
        drv.cliff_active = True
        self.assertFalse(wait_cliff_hold_settle(drv, None, settle_s=0.1))
        self.assertEqual(handle_goal_cliff_avoid(drv, ps, lambda: False), 6)

    def test_motion_interrupt_and_path_events_route_cliff_avoid(self):
        drv = SimpleNamespace(
            cliff_avoid_ev=threading.Event(),
            stalled_ev=threading.Event(),
            snag_ev=threading.Event(),
            obstacle_ev=threading.Event(),
            bumper_ev=threading.Event(),
            _uart_fault_due=lambda _t: False,
        )
        drv.cliff_avoid_ev.set()
        self.assertEqual(MotionPrimitivesMixin._check_motion_interrupt(drv, True, True), "cliff_avoid")
        self.assertFalse(drv.cliff_avoid_ev.is_set())

        drv.cliff_avoid_ev.set()
        with patch("driver.cliff_avoid.handle_goal_cliff_avoid", return_value=None) as h_mock:
            st, handled = PathFollowerMixin._step_path_events(drv, _make_path_ps(), 0.0, lambda: False)
        self.assertEqual((st, handled), (None, True))
        h_mock.assert_called_once()

    def test_rotate_retries_once_on_cliff_avoid_and_maps_repeat_to_stalled(self):
        cr = CornerRotateMixin()
        cr.cliff_active = False
        cr.wheel_drops = False
        cr.engaged = True
        cr._active_maneuver_seq = None
        cr._stop_cancel_seq = 0
        seq = iter(["cliff_avoid", "cliff_avoid"])
        backed = []
        cr._send_rotate_uart_retry = lambda *_a: next(seq)
        cr._send_rotate_and_wait = lambda *_a: next(seq)
        cr._rear_backup_for_bump = lambda _d, m: m
        cr._back_after_rotate_bump = lambda b, _w: (backed.append(b), None)[1]
        cr._stationary_pose_fix = lambda _lbl: None
        with patch("driver.cliff_avoid.time.sleep"):
            st_r, err = cr._run_rotate_with_retries(1.57)
        self.assertEqual((st_r, err), ("stalled", None))
        self.assertEqual(backed, [0.06])
        self.assertEqual(cr._finish_rotate_result(1.57, "cliff_avoid", False)["status"], "cliff_avoid")

        # If escalated to cliff_active during settle, returns fault dict.
        cr.cliff_active = True
        st_f, err_f = retry_rotate_after_cliff_avoid(cr, 1.57)
        self.assertIsNone(st_f)
        self.assertEqual(err_f["status"], "fault")


if __name__ == "__main__":
    unittest.main()
