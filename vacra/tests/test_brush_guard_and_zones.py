# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for Brush-Off zones and autonomous brush entanglement protection."""

import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from web.brush_guard import BrushGuard, brush_in_brush_off_zones
from zones_manager import ZonesManager


def _make_runner(zones_mgr=None):
    runner = MagicMock()
    runner._motors_desired_on = True
    runner.mgr = MagicMock()
    runner.mgr.zones_mgr = zones_mgr
    return runner


class BrushOffZoneTests(unittest.TestCase):
    def test_zones_manager_brush_off_crud_and_not_in_keepout_mask(self):
        with tempfile.TemporaryDirectory() as td:
            zp = os.path.join(td, "zones.json")
            zm = ZonesManager(zp)
            poly = [[1.0, 1.0], [2.0, 1.0], [2.0, 1.5], [1.0, 1.5]]
            created = zm.upsert_brush_off({"name": "Rug Tassels", "enabled": True, "polygon": poly})
            self.assertEqual(created["name"], "Rug Tassels")
            self.assertTrue(created["enabled"])

            # Persistence across reload
            zm2 = ZonesManager(zp)
            all_z = zm2.get_all()
            self.assertEqual(len(all_z["brush_off_zones"]), 1)

            # Toggle off & back on
            toggled = zm2.toggle_brush_off(created["id"])
            self.assertFalse(toggled["enabled"])
            toggled2 = zm2.toggle_brush_off(created["id"], True)
            self.assertTrue(toggled2["enabled"])

            # Brush-off zones must NEVER block Nav2 keepout_mask.pgm
            meta = {"width": 60, "height": 60, "resolution": 0.05, "origin": [0.0, 0.0, 0.0]}
            pgm_p = os.path.join(td, "ko.pgm")
            yml_p = os.path.join(td, "ko.yaml")
            res = zm2.compile_keepout_mask(meta, pgm_path=pgm_p, yaml_path=yml_p)
            self.assertEqual(res["enabled_keepouts"], 0)
            from PIL import Image
            with open(pgm_p, "rb") as fp:
                with Image.open(fp) as im:
                    arr = np.array(im.convert("L"))
            self.assertTrue(np.all(arr == 254))

            self.assertTrue(zm2.delete_brush_off(created["id"]))
            self.assertEqual(zm2.get_all()["brush_off_zones"], [])

    def test_front_brush_bar_geometry_and_hysteresis(self):
        zones = [{"id": "rug", "name": "Rug", "enabled": True, "polygon": [[1.0, 1.0], [2.0, 1.0], [2.0, 1.4], [1.0, 1.4]]}]
        # Robot center at x=0.84 (16 cm outside), facing east (+x): front brush at x=0.945 is within 0.08m enter pad!
        self.assertTrue(brush_in_brush_off_zones([0.84, 1.2, 0.0], zones, pad_m=0.08))
        # Facing west (-x) from x=0.84: front brush at x=0.735 -> center is 0.16m outside (> 0.08m)
        self.assertFalse(brush_in_brush_off_zones([0.84, 1.2, 3.14159], zones, pad_m=0.08))
        # Disabled zone never suppresses
        disabled = [{**zones[0], "enabled": False}]
        self.assertFalse(brush_in_brush_off_zones([1.5, 1.2, 0.0], disabled, pad_m=0.08))

    def test_brush_guard_sync_zone_toggles_brush_without_stopping_vacuum(self):
        with tempfile.TemporaryDirectory() as td:
            zm = ZonesManager(os.path.join(td, "zones.json"))
            zm.upsert_brush_off({"name": "Rug", "enabled": True, "polygon": [[1.0, 1.0], [2.0, 1.0], [2.0, 1.5], [1.0, 1.5]]})
            runner = _make_runner(zm)
            bg = BrushGuard()

            # Enter zone
            self.assertTrue(bg.sync_zone(runner, [1.5, 1.2, 0.0], True))
            self.assertFalse(bg.brush_allowed(True))
            calls = [c.args[1] for c in runner.mgr.call_driver.call_args_list]
            self.assertEqual(calls, ["/internal/brush_off"])

            # Slightly outside 0.08m enter pad (0.09m away) stays suppressed due to 0.10m exit hysteresis
            self.assertTrue(bg.sync_zone(runner, [0.91, 1.2, 3.14159], True))

            # Clear outside exit pad -> brush re-enabled
            runner.mgr.call_driver.reset_mock()
            self.assertFalse(bg.sync_zone(runner, [0.50, 1.2, 3.14159], True))
            self.assertTrue(bg.brush_allowed(True))
            calls = [c.args[1] for c in runner.mgr.call_driver.call_args_list]
            self.assertEqual(calls, ["/internal/brush_on"])


class BrushEntanglementTests(unittest.TestCase):
    def test_ignores_spinup_and_dual_motor_drop(self):
        runner = _make_runner()
        bg = BrushGuard()
        bg.note_brush_on(now=10.0)
        # During 4s spin-up grace, low brush RPM is ignored
        self.assertFalse(bg.check_entanglement(runner, {"engaged": True, "ext_pwr": 0, "vac_rpm": 7200, "brush_rpm": 0}, [0, 0, 0], True, True, now=12.0))
        # After spin-up, dual-motor drop (vac < 300 and brush < 100) is ignored
        self.assertFalse(bg.check_entanglement(runner, {"engaged": True, "ext_pwr": 0, "vac_rpm": 0, "brush_rpm": 0}, [0, 0, 0], True, True, now=20.0))
        self.assertFalse(bg.check_entanglement(runner, {"engaged": True, "ext_pwr": 0, "vac_rpm": 0, "brush_rpm": 0}, [0, 0, 0], True, True, now=25.0))
        runner.mgr.call_driver.assert_not_called()

    def test_stall_stops_cancels_backs_off_resumes_then_latches_on_repeat(self):
        runner = _make_runner()
        bg = BrushGuard()
        bg.note_brush_on(now=0.0)
        stalled = {"engaged": True, "ext_pwr": 0, "vac_rpm": 7200, "brush_rpm": 120}

        with patch("web.brush_guard.time.sleep", return_value=None):
            # First low RPM reading starts timer
            self.assertFalse(bg.check_entanglement(runner, stalled, [1.0, 1.0, 0.0], True, True, now=10.0))
            # Held for >= 2.0s triggers stop + cancel + back off 12 cm
            self.assertTrue(bg.check_entanglement(runner, stalled, [1.0, 1.0, 0.0], True, True, now=12.1))
            self.assertTrue(bg.suppressed_stall)
            self.assertFalse(bg.latched_off)
            self.assertFalse(bg.brush_allowed(True))
            runner.mgr.cancel_nav.assert_called_once()
            paths = [c.args[1] for c in runner.mgr.call_driver.call_args_list]
            self.assertEqual(paths, ["/internal/brush_off", "/internal/move"])
            move_body = runner.mgr.call_driver.call_args_list[1].args[2]
            self.assertAlmostEqual(move_body["dist_m"], -0.12, places=3)

            # Too soon or too close does NOT clear cooldown
            runner.mgr.call_driver.reset_mock()
            self.assertFalse(bg.check_entanglement(runner, stalled, [1.1, 1.0, 0.0], True, True, now=30.0))
            self.assertTrue(bg.suppressed_stall)

            # After >=15s and >=0.45m, brush re-enables
            self.assertFalse(bg.check_entanglement(runner, {"engaged": True, "ext_pwr": 0, "vac_rpm": 7200, "brush_rpm": 0}, [1.6, 1.0, 0.0], True, True, now=30.0))
            self.assertFalse(bg.suppressed_stall)
            self.assertEqual([c.args[1] for c in runner.mgr.call_driver.call_args_list], ["/internal/brush_on"])

            # Second entanglement within 90s latches brush OFF for remainder of clean
            runner.mgr.call_driver.reset_mock()
            self.assertFalse(bg.check_entanglement(runner, stalled, [1.6, 1.0, 0.0], True, True, now=40.0))
            self.assertTrue(bg.check_entanglement(runner, stalled, [1.6, 1.0, 0.0], True, True, now=42.2))
            self.assertTrue(bg.latched_off)
            # Even after long cooldown & distance, latched brush stays OFF
            runner.mgr.call_driver.reset_mock()
            self.assertFalse(bg.check_entanglement(runner, {"engaged": True, "ext_pwr": 0, "vac_rpm": 7200, "brush_rpm": 0}, [5.0, 5.0, 0.0], True, True, now=200.0))
            self.assertTrue(bg.latched_off)
            runner.mgr.call_driver.assert_not_called()

    def test_brush_snag_retries_stripe_instead_of_skipping_and_missing_rpm_ignored(self):
        from web.mission_stripes import MissionStripesMixin
        runner = _make_runner()
        bg = BrushGuard()
        bg.note_brush_on(now=0.0)
        # Missing brush_rpm key must NOT falsely trip entanglement
        self.assertFalse(bg.check_entanglement(runner, {"engaged": True, "ext_pwr": 0, "vac_rpm": 7200}, [0, 0, 0], True, True, now=10.0))
        self.assertFalse(bg.check_entanglement(runner, {"engaged": True, "ext_pwr": 0, "vac_rpm": 7200}, [0, 0, 0], True, True, now=15.0))

        # _handle_stripe_result retries same stripe once on brush_snag (vacuum continues)
        class _S(MissionStripesMixin):
            pass

        s = _S()
        s.mgr = MagicMock()
        s._driver_drift_aborted = lambda st: False
        ctx = {"idx": 2, "consec_fail": 0, "rec_tries": 0}
        self.assertTrue(s._handle_stripe_result({}, ctx, "brush_snag", 10, "Living Room", next_idx=6))
        self.assertEqual(ctx["idx"], 2)
        self.assertEqual(ctx["consec_fail"], 0)
        # Second brush_snag on same segment advances cleanly without infinite loop
        self.assertTrue(s._handle_stripe_result({}, ctx, "brush_snag", 10, "Living Room", next_idx=6))
        self.assertEqual(ctx["idx"], 6)

    def test_brush_snag_does_not_double_count_step_done_and_wait_forces_refresh(self):
        from web.brush_guard import _wait_nav_settled
        from web.mission_stripes import MissionStripesMixin

        class _S(MissionStripesMixin):
            pass

        s = _S()
        s.lock = __import__("threading").Lock()
        s.mgr = MagicMock()
        s._motors_desired_on = True
        s._check_rearm_clean_motors = lambda *a, **k: None
        rs = {"step_done": 5, "total_steps": 20, "vacuum": True, "brush": True, "tracker": MagicMock()}
        ctx = {"idx": 2, "rec_tries": 0, "snag_tries": 1}
        wp = {"x": 1.0, "y": 1.0, "yaw": 0.0, "phase": "stripe", "action": "drive"}
        s._prep_stripe_motors_and_idx(rs, ctx, wp, 0, "Living Room", {"amcl": [0.9, 1.0, 0.0]})
        self.assertEqual(rs["step_done"], 5)

        calls = []
        r = MagicMock()
        r.mgr.get_live_state.side_effect = lambda force=False: (calls.append(force), {"nav_state": "cancelled"})[1]
        _wait_nav_settled(r, max_s=0.3)
        self.assertEqual(calls, [True])

    def test_brush_guard_respects_ros2_rpm_capabilities_and_skips_move_primitive(self):
        from unittest.mock import patch
        from web.brush_guard import BrushGuard
        bg = BrushGuard(stall_rpm=450)
        bg.spinup_until = 0.0
        runner = MagicMock()
        runner._motors_desired_on = True
        no_rpm_status = {"engaged": True, "brush_on": True, "brush_rpm": 0, "vac_rpm": 0, "bridge_caps": {"proto": 0, "brush_rpm": False}}
        self.assertFalse(bg.check_entanglement(runner, no_rpm_status, (0.0, 0.0, 0.0), False, True, now=1.0))
        self.assertFalse(bg.check_entanglement(runner, no_rpm_status, (0.0, 0.0, 0.0), False, True, now=5.0))
        rpm_status = {"engaged": True, "brush_on": True, "brush_rpm": 0, "vac_rpm": 0, "bridge_caps": {"proto": 0, "brush_rpm": True, "brush_rpm_live": False}}
        self.assertFalse(bg.check_entanglement(runner, rpm_status, (0.0, 0.0, 0.0), True, True, now=6.0))
        self.assertFalse(bg.check_entanglement(runner, rpm_status, (0.0, 0.0, 0.0), True, True, now=9.0))
        rpm_live = {"engaged": True, "brush_on": True, "brush_rpm": 0, "vac_rpm": 0, "bridge_caps": {"proto": 0, "brush_rpm": True, "brush_rpm_live": True}}
        with patch("web.mission_phase_helpers.uses_nav2_turn_primitives", return_value=True):
            self.assertFalse(bg.check_entanglement(runner, rpm_live, (0.0, 0.0, 0.0), True, True, now=10.0))
            self.assertTrue(bg.check_entanglement(runner, rpm_live, (0.0, 0.0, 0.0), True, True, now=13.0))
        move_calls = [c for c in runner.mgr.call_driver.call_args_list if "/internal/move" in c.args]
        self.assertEqual(move_calls, [])


if __name__ == "__main__":
    unittest.main()
