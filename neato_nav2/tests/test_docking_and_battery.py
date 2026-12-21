# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for calibrated battery math, recharge policy, telemetry fuel parsing, and dock abort."""

import inspect
import math
import threading
import time
import types
import unittest

from driver_fixtures import DummyLogger, FakeClock, make_stub_driver
from ros_stubs import install_ros_stubs

install_ros_stubs()
import neato_driver  # noqa: E402
from web import mission_helpers  # noqa: E402
import web_status  # noqa: E402


class _FakeMgr:
    def __init__(self):
        self.mqtt_bridge = None

    def is_running(self):
        return False

    def get_logger(self):
        return DummyLogger()

    def dock_with_reconnect(self, context="", cancel_ev=None):
        return {"success": True}

    def disengage(self):
        pass

    def get_live_state(self, force=False):
        return {"status": {"ext_pwr": 0}}


class DockingAndBatteryTests(unittest.TestCase):
    def test_calibrate_battery_pct_matches_shutdown_floor(self):
        expected = (
            (28.0, 0.0),
            (27.0, 0.0),
            (42.4, 20.0),
            (48.5, 28.5),
            (64.0, 50.0),
            (85.6, 80.0),
            (100.0, 100.0),
        )
        for mod in (neato_driver, web_status):
            for raw, cal in expected:
                self.assertEqual(mod.calibrate_battery_pct(raw), cal)

    def test_needs_recharge_uses_calibrated_reserve_and_no_duration_cap(self):
        runner = object.__new__(web_status.CleanMissionRunner)
        now = time.monotonic()
        old_start = now - 180.0 * 60.0

        need_dock, msg_dock = runner._needs_recharge(
            {"fuel_pct": 20.0, "raw_fuel_pct": 42.4, "fuel_valid": True, "amcl": [0.0, 0.0, 0.0]}, now
        )
        self.assertTrue(need_dock)
        self.assertIn("raw 42%", msg_dock)

        need_far, msg_far = runner._needs_recharge(
            {"fuel_pct": 28.5, "raw_fuel_pct": 48.5, "fuel_valid": True, "amcl": [0.0, 16.3, 0.0]}, now
        )
        self.assertTrue(need_far)
        self.assertTrue("raw 48%" in msg_far or "raw 49%" in msg_far, msg_far)

        need_ok, _ = runner._needs_recharge(
            {"fuel_pct": 30.0, "raw_fuel_pct": 49.6, "fuel_valid": True, "amcl": [0.0, 16.3, 0.0]}, now
        )
        self.assertFalse(need_ok)

        need_zero, msg_zero = runner._needs_recharge(
            {"fuel_pct": 0.0, "raw_fuel_pct": 28.0, "fuel_valid": True, "amcl": [0.0, 0.0, 0.0]}, now
        )
        self.assertTrue(need_zero)
        self.assertIn("fuel=0%", msg_zero)

        self.assertFalse(runner._needs_recharge(
            {"fuel_pct": 0.0, "raw_fuel_pct": 0.0, "fuel_valid": False, "amcl": [0.0, 0.0, 0.0]}, old_start
        )[0])
        self.assertFalse(runner._needs_recharge(
            {"fuel_pct": 50.0, "raw_fuel_pct": 64.0, "fuel_valid": True, "amcl": [0.0, 16.3, 0.0]}, old_start
        )[0])

    def test_recharge_and_resume_targets_80_calibrated_from_ha_raw(self):
        default_target = inspect.signature(web_status.CleanMissionRunner._recharge_and_resume).parameters["target_pct"].default
        self.assertEqual(default_target, 80.0)
        orig_get = mission_helpers._ha_get_state
        orig_btn = mission_helpers._ha_press_button
        orig_mono = mission_helpers.time.monotonic
        polls, seq, msgs, fake_t = [0], ["80", "86"], [], [100.0]

        def _fake_mono():
            val = fake_t[0]
            fake_t[0] += 65.0
            return val

        def _fake_get(eid):
            if eid == "sensor.neato_vacuum_fuel_percent":
                i = min(polls[0], len(seq) - 1)
                polls[0] += 1
                return seq[i]
            return "on" if eid == "binary_sensor.neato_vacuum_charging_active" else ""

        with FakeClock() as clk:
            runner = object.__new__(web_status.CleanMissionRunner)
            runner.mgr = _FakeMgr()
            runner.lock = threading.Lock()
            runner.cancel_ev = threading.Event()
            runner.cancel_ev.wait = clk.make_wait(runner.cancel_ev)
            runner.state, runner.message = "running", ""
            runner._set_msg = msgs.append
            runner._ensure_engaged = lambda max_tries=3: True
            mission_helpers._ha_get_state = _fake_get
            mission_helpers._ha_press_button = lambda eid: None
            mission_helpers.time.monotonic = _fake_mono
            try:
                self.assertTrue(runner._recharge_and_resume("test_reason"))
            finally:
                mission_helpers._ha_get_state = orig_get
                mission_helpers._ha_press_button = orig_btn
                mission_helpers.time.monotonic = orig_mono
        self.assertEqual(polls[0], 2)
        self.assertTrue(any("72% / 80%, raw 80%" in m for m in msgs), msgs)
        self.assertTrue(any("81% / 80%, raw 86%" in m for m in msgs), msgs)

    def test_telemetry_frame_calibrates_fuel_pct(self):
        drv = make_stub_driver()
        drv._engage_handshake_active = False
        drv._last_telem_ts = 0.0
        drv.bumpers = {}
        drv.motion_tracker = types.SimpleNamespace(record_telemetry=lambda *a, **k: None, record_event=lambda *a, **k: None)
        drv._update_amcl_from_tf = lambda: None
        drv._dispatch_frame("#T 1000 0.0 0.0 0.0 0.0 0.0 0 0 0 65.0 1 1 0.0 0 0 18.0 12.0")
        self.assertEqual(drv.raw_fuel_pct, 65.0)
        self.assertAlmostEqual(drv.fuel_pct, 51.4, places=1)
        self.assertTrue(drv.fuel_valid)

    def test_recover_disconnect_aborts_when_robot_back_on_dock(self):
        disengaged = []
        runner = object.__new__(web_status.CleanMissionRunner)
        runner.cancel_ev = threading.Event()
        runner.cancel_ev.wait = lambda timeout=None: False
        runner._motors_desired_on = False
        runner._motors_last_change_ts = 0.0
        runner._motor_zero_since = 0.0
        runner._eco_off_since = None
        runner._set_msg = lambda m: None
        runner._ensure_engaged = lambda max_tries=5, keep_stack_on_fail=True: True
        runner.mgr = types.SimpleNamespace(
            latest_status={"wheel_drops": False, "amcl": [1.0, 2.0, 0.0]},
            last_amcl=[1.0, 2.0, 0.0],
            get_logger=lambda: DummyLogger(),
            get_live_state=lambda force=False: {"status": {"ext_pwr": 1, "vext_v": 18.5, "amcl": [0.0, 0.0, 0.0]}},
            call_driver=lambda *a, **kw: {},
            disengage=lambda: disengaged.append(True),
        )
        res = runner._recover_disconnect("edge", rearm_clean=True)
        self.assertFalse(res)
        self.assertTrue(disengaged)

    def test_dock_steer_trusts_side_wall_over_disagreeing_notch_without_sidestep(self):
        drv = make_stub_driver()
        drv.dock_wall_target = 0.282
        drv.dock_wall_yaw_ref = -0.117
        drv.dock_staging_yaw = 0.0
        drv.amcl_pose = [0.40, 0.0, 0.0]
        faulty_m = {
            "fit_ok": True,
            "d_wall": 0.412,
            "wall_yaw": -0.117,
            "d_back": 0.50,
            "dist_to_contacts": 0.34,
            "dock_notch": True,
            "notch_y_err": -0.164,
        }
        # Too far left (+0.130m) -> positive delta_yaw angles nose left so reverse swings rear right
        dyaw, spd_mms, rem_mm = drv._compute_dock_steer_cmd(faulty_m, lat_off=0.0, use_side_wall=True, eff_target=0.282)
        self.assertGreater(dyaw, 0.10)
        self.assertEqual(spd_mms, 32)
        self.assertEqual(rem_mm, 410)
        # Near contact (<0.04m) -> tapers lateral offset angle to 0 to square up straight on contacts
        near_m = dict(faulty_m, dist_to_contacts=0.03)
        dyaw_near, spd_near, _ = drv._compute_dock_steer_cmd(near_m, lat_off=0.0, use_side_wall=True, eff_target=0.282)
        self.assertAlmostEqual(dyaw_near, 0.0, places=3)
        self.assertEqual(spd_near, 18)
        # No 90-deg sidestep commands emitted by _dock_align_to_walls when enough runway exists
        sent = []
        drv.engaged, drv.sock, drv.wheel_drops = True, object(), False
        drv._send_line = lambda c: (sent.append(c), True)[1]
        drv._dock_align_to_walls(dict(faulty_m, d_back=0.58), 1, 0.0, True, 0.282)
        self.assertEqual(sent, [])

        open_err = drv._select_dock_lateral_err(faulty_m, lat_off=0.04, use_side_wall=False, eff_target=0.0)
        self.assertAlmostEqual(open_err, -0.204, places=3)

    def test_measure_dock_walls_on_synthetic_corner_scan(self):
        drv = make_stub_driver()
        drv.dock_wall_target = 0.28
        drv.dock_wall_yaw_ref = 0.0
        drv.dock_rear_angle_deg = 180.0
        drv.dock_staging_yaw = 0.0
        drv.amcl_pose = [0.40, 0.0, 0.0]
        ranges = [2.0] * 360
        for deg in range(155, 220):
            ca = math.cos(math.radians(deg - 180.0))
            if ca > 0.2:
                ranges[deg] = 0.50 / ca
        for deg in range(225, 330):
            sa = -math.sin(math.radians(deg))
            if sa > 0.2:
                r = 0.30 / sa
                if r <= 1.05:
                    ranges[deg] = r
        m = drv._measure_dock_walls(ranges)
        self.assertIsNotNone(m)
        self.assertTrue(m["fit_ok"])
        self.assertAlmostEqual(m["d_wall"], 0.30, delta=0.02)
        self.assertAlmostEqual(m["wall_yaw"], 0.0, delta=0.05)
        self.assertAlmostEqual(m["d_back"], 0.50, delta=0.02)
        self.assertAlmostEqual(m["dist_to_contacts"], 0.34, delta=0.03)


if __name__ == "__main__":
    unittest.main()
