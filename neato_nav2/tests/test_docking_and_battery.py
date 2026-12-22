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
import battery_cal  # noqa: E402
import neato_driver  # noqa: E402
from web import mission_helpers  # noqa: E402
import web_status  # noqa: E402


def _ray_hits_seg(ox, oy, dx, dy, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    det = dx * (-vy) - dy * (-vx)
    if abs(det) < 1e-9:
        return None
    t = ((ax - ox) * (-vy) - (ay - oy) * (-vx)) / det
    u = (dx * (ay - oy) - dy * (ax - ox)) / det
    return t if (t > 0.0 and 0.0 <= u <= 1.0) else None


def _synth_dock_scan(rx, ry, rth, include_corner_shelf=False, laser_x_offset=0.0):
    # Back wall along x = 0.0, dock tower centered at y = 0.0 (w=0.25m, protrusion=0.075m)
    ox = rx + laser_x_offset * math.cos(rth)
    oy = ry + laser_x_offset * math.sin(rth)
    if include_corner_shelf:
        segs = [
            (0.0, -0.30, 0.0, -0.125),
            (0.0, -0.30, 1.20, -0.30),
            (0.075, -0.125, 0.075, 0.125),
            (0.0, 0.125, 0.0, 0.26),
            (0.38, 0.26, 0.38, 0.68),
            (0.0, 0.26, 0.38, 0.26),
        ]
    else:
        segs = [
            (0.0, -0.45, 0.0, -0.125),
            (0.075, -0.125, 0.075, 0.125),
            (0.0, 0.125, 0.0, 0.65),
        ]
    ranges = [5.0] * 360
    for deg in range(360):
        ang = rth + math.radians(deg)
        dx, dy = math.cos(ang), math.sin(ang)
        best = min((t for seg in segs if (t := _ray_hits_seg(ox, oy, dx, dy, *seg)) is not None), default=5.0)
        ranges[deg] = best if best >= 0.16 else float("nan")
    return ranges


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
            (-5.0, 0.0),
            (0.0, 0.0),
            (28.0, 0.0),
            (39.0, 0.0),
            (40.0, 0.0),
            (55.0, 14.0),
            (65.0, 28.0),
            (74.0, 45.0),
            (85.0, 72.0),
            (92.5, 86.0),
            (100.0, 100.0),
            (105.0, 100.0),
        )
        for mod in (battery_cal, neato_driver, web_status):
            for raw, cal in expected:
                self.assertEqual(mod.calibrate_battery_pct(raw), cal)
            for bad in (float("nan"), float("inf"), float("-inf")):
                self.assertEqual(mod.calibrate_battery_pct(bad), 0.0)
            self.assertEqual(mod.calibrate_battery_pct(64.0, empty_raw=28.0, full_raw=100.0), 50.0)
        # Strict monotonicity over [-10, 110].
        vals = [battery_cal.calibrate_battery_pct(i * 0.5) for i in range(-20, 221)]
        self.assertTrue(all(b >= a for a, b in zip(vals, vals[1:])))
        # Env override works dynamically and does not break explicit bounds.
        orig_empty = battery_cal.BATT_EMPTY_RAW_PCT
        try:
            battery_cal.BATT_EMPTY_RAW_PCT = 28.0
            self.assertEqual(battery_cal.calibrate_battery_pct(64.0), 50.0)
            self.assertEqual(battery_cal.calibrate_battery_pct(64.0, empty_raw=28.0, full_raw=100.0), 50.0)
            self.assertEqual(battery_cal.calibrate_battery_pct(64.0, empty_raw=40.0, full_raw=100.0), 26.6)
        finally:
            battery_cal.BATT_EMPTY_RAW_PCT = orig_empty

    def test_needs_recharge_uses_calibrated_reserve_and_no_duration_cap(self):
        runner = object.__new__(web_status.CleanMissionRunner)
        now = time.monotonic()
        old_start = now - 180.0 * 60.0

        need_dock, msg_dock = runner._needs_recharge(
            {"fuel_pct": 20.0, "raw_fuel_pct": 59.3, "fuel_valid": True, "amcl": [0.0, 0.0, 0.0]}, now
        )
        self.assertTrue(need_dock)
        self.assertIn("raw 59%", msg_dock)

        need_far, msg_far = runner._needs_recharge(
            {"fuel_pct": 28.5, "raw_fuel_pct": 65.3, "fuel_valid": True, "amcl": [0.0, 16.3, 0.0]}, now
        )
        self.assertTrue(need_far)
        self.assertIn("raw 65%", msg_far)

        need_ok, _ = runner._needs_recharge(
            {"fuel_pct": 30.0, "raw_fuel_pct": 66.1, "fuel_valid": True, "amcl": [0.0, 16.3, 0.0]}, now
        )
        self.assertFalse(need_ok)

        need_zero, msg_zero = runner._needs_recharge(
            {"fuel_pct": 0.0, "raw_fuel_pct": 40.0, "fuel_valid": True, "amcl": [0.0, 0.0, 0.0]}, now
        )
        self.assertTrue(need_zero)
        self.assertIn("fuel=0%", msg_zero)

        self.assertFalse(runner._needs_recharge(
            {"fuel_pct": 0.0, "raw_fuel_pct": 0.0, "fuel_valid": False, "amcl": [0.0, 0.0, 0.0]}, old_start
        )[0])
        self.assertFalse(runner._needs_recharge(
            {"fuel_pct": 50.0, "raw_fuel_pct": 76.0, "fuel_valid": True, "amcl": [0.0, 16.3, 0.0]}, old_start
        )[0])

    def test_recharge_and_resume_targets_80_calibrated_from_ha_raw(self):
        default_target = inspect.signature(web_status.CleanMissionRunner._recharge_and_resume).parameters["target_pct"].default
        self.assertEqual(default_target, 80.0)
        orig_get = mission_helpers._ha_get_state
        orig_btn = mission_helpers._ha_press_button
        orig_mono = mission_helpers.time.monotonic
        polls, seq, chg_ma_seq, msgs, fake_t = [0], ["92.5", "95", "92.5"], ["1400", "1200", "250"], [], [100.0]

        def _fake_mono():
            val = fake_t[0]
            fake_t[0] += 65.0
            return val

        def _fake_get(eid):
            if eid == "sensor.neato_vacuum_fuel_percent":
                i = min(polls[0], len(seq) - 1)
                polls[0] += 1
                return seq[i]
            if eid == "sensor.neato_vacuum_charger_mah":
                i = min(max(0, polls[0] - 1), len(chg_ma_seq) - 1)
                return chg_ma_seq[i]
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
        # Bulk charging (1400 mA, 1200 mA) must block resume even above target SOC until taper <= 300 mA.
        self.assertEqual(polls[0], 3)
        self.assertTrue(any("86% / 80%, raw 92%, 1400mA" in m for m in msgs), msgs)
        self.assertTrue(any("91% / 80%, raw 95%, 1200mA" in m for m in msgs), msgs)
        self.assertTrue(any("86% / 80%, raw 92%, 250mA" in m for m in msgs), msgs)

    def test_recharge_ready_and_poll_edge_cases(self):
        rr = web_status.CleanMissionRunner._recharge_ready
        # Bulk & boundary current gating
        self.assertFalse(rr("on", 1400.0, 95.0, 80.0, 60.0))
        self.assertFalse(rr("ON", 300.1, 100.0, 80.0, 60.0))
        self.assertTrue(rr("ON", 300.0, 80.0, 80.0, 60.0))
        # charging_active == off dwell & threshold checks
        self.assertFalse(rr("off", 0.0, 90.0, 80.0, 0.0))
        self.assertTrue(rr("OFF", 0.0, 75.0, 80.0, 120.0))
        self.assertFalse(rr("off", 0.0, 74.9, 80.0, 120.0))
        self.assertTrue(rr("off", 0.0, 60.0, 50.0, 120.0))
        self.assertFalse(rr("off", 0.0, 49.9, 50.0, 120.0))
        # Missing / invalid charger_ma or state fails closed until safety dwell
        self.assertFalse(rr("on", None, 90.0, 80.0, 300.0))
        self.assertFalse(rr("on", float("nan"), 90.0, 80.0, 300.0))
        self.assertTrue(rr("on", None, 90.0, 80.0, 1800.0))
        self.assertFalse(rr("unavailable", 0.0, 90.0, 80.0, 300.0))
        self.assertFalse(rr("", 1200.0, 95.0, 80.0, 900.0))
        self.assertTrue(rr("unavailable", 0.0, 90.0, 80.0, 600.0))
        self.assertFalse(rr("on", 0.0, float("nan"), 80.0, 1800.0))
        # _poll_recharge_done rejects non-finite / out-of-range fuel strings
        orig_get = mission_helpers._ha_get_state
        orig_btn = mission_helpers._ha_press_button
        runner = object.__new__(web_status.CleanMissionRunner)
        runner.cancel_ev = threading.Event()
        runner.cancel_ev.wait = lambda timeout=None: False
        runner._set_msg = lambda _m: None
        mission_helpers._ha_press_button = lambda _eid: None
        try:
            for bad_fuel in ("nan", "inf", "-inf", "150", "0", "-5", "unavailable"):
                mission_helpers._ha_get_state = lambda eid, bf=bad_fuel: (
                    bf if eid == "sensor.neato_vacuum_fuel_percent" else ("0" if "mah" in eid else "off")
                )
                self.assertFalse(runner._poll_recharge_done(80.0, 600.0), bad_fuel)
        finally:
            mission_helpers._ha_get_state = orig_get
            mission_helpers._ha_press_button = orig_btn

    def test_telemetry_frame_calibrates_fuel_pct(self):
        drv = make_stub_driver()
        drv._engage_handshake_active = False
        drv._last_telem_ts = 0.0
        drv.bumpers = {}
        drv.motion_tracker = types.SimpleNamespace(record_telemetry=lambda *a, **k: None, record_event=lambda *a, **k: None)
        drv._update_amcl_from_tf = lambda: None
        drv._dispatch_frame("#T 1000 0.0 0.0 0.0 0.0 0.0 0 0 0 65.0 1 1 0.0 0 0 18.0 12.0")
        self.assertEqual(drv.raw_fuel_pct, 65.0)
        self.assertAlmostEqual(drv.fuel_pct, 28.0, places=1)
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

    def test_dock_bumpout_primary_and_side_wall_fallback(self):
        drv = make_stub_driver()
        drv.dock_wall_target = 0.282
        drv.dock_wall_yaw_ref = -0.117
        drv.dock_staging_yaw = 0.0
        drv.amcl_pose = [0.40, 0.0, 0.0]
        # Primary: dock bump-out overrides disagreeing stale side wall target
        bump_m = {
            "fit_ok": True,
            "back_fit_ok": True,
            "dock_bumpout": True,
            "bump_y_err": 0.10,
            "wall_yaw": 0.0,
            "wall_yaw_ref": 0.0,
            "d_wall": 0.412,
            "d_back": 0.50,
            "dist_to_contacts": 0.34,
        }
        self.assertAlmostEqual(drv._select_dock_lateral_err(bump_m, lat_off=0.0, use_side_wall=True, eff_target=0.282), 0.10, places=3)
        dyaw, spd_mms, rem_mm = drv._compute_dock_steer_cmd(bump_m, lat_off=0.0, use_side_wall=True, eff_target=0.282)
        self.assertGreater(dyaw, 0.15)
        self.assertEqual(spd_mms, 32)
        self.assertEqual(rem_mm, 410)
        # Close-range (<0.14m): bump-out drops below LDS 0.16m min range -> hold square to back wall (y_err=0)
        close_m = dict(bump_m, dock_bumpout=False, bump_y_err=None, dist_to_contacts=0.10)
        self.assertAlmostEqual(drv._select_dock_lateral_err(close_m, lat_off=0.0, use_side_wall=True, eff_target=0.282), 0.0, places=3)
        dyaw_near, spd_near, _ = drv._compute_dock_steer_cmd(dict(bump_m, dist_to_contacts=0.03), lat_off=0.0, use_side_wall=True, eff_target=0.282)
        self.assertAlmostEqual(dyaw_near, 0.0, places=3)
        self.assertEqual(spd_near, 18)
        # Fallback to side wall only when no bump-out and beyond close range
        fb_m = dict(bump_m, dock_bumpout=False, bump_y_err=None, dist_to_contacts=0.35)
        self.assertAlmostEqual(drv._select_dock_lateral_err(fb_m, lat_off=0.0, use_side_wall=True, eff_target=0.282), 0.13, places=3)
        # No 90-deg sidestep commands emitted by _dock_align_to_walls when enough runway exists
        sent = []
        drv.engaged, drv.sock, drv.wheel_drops = True, object(), False
        drv._send_line = lambda c: (sent.append(c), True)[1]
        drv._dock_align_to_walls(dict(bump_m, d_back=0.58), 1, 0.0, True, 0.282)
        self.assertEqual(sent, [])

    def test_dock_bumpout_open_wall_corner_shelf_and_closed_loop_reverse(self):
        from driver.dock_geometry import measure_dock_from_scan

        # 1. Open flat wall (no side wall at all!)
        m_open = measure_dock_from_scan(_synth_dock_scan(0.55, 0.08, 0.0, False))
        self.assertIsNotNone(m_open)
        self.assertTrue(m_open["back_fit_ok"])
        self.assertTrue(m_open["dock_bumpout"])
        self.assertAlmostEqual(m_open["bump_y_err"], 0.08, delta=0.015)
        self.assertAlmostEqual(m_open["wall_yaw"], 0.0, delta=0.03)
        self.assertAlmostEqual(m_open["wall_yaw_ref"], 0.0, places=4)

        # 2. Corner + adjacent black shelf matching photo, laterally offset +12cm and yawed +/-10deg
        for yaw_deg in (-10.0, 0.0, 10.0):
            y_r = 0.12
            m_cs = measure_dock_from_scan(_synth_dock_scan(0.55, y_r, math.radians(yaw_deg), True), dock_wall_target=0.282, dock_wall_yaw_ref=-0.117)
            self.assertIsNotNone(m_cs, f"yaw={yaw_deg}")
            self.assertTrue(m_cs["dock_bumpout"], f"yaw={yaw_deg} m={m_cs}")
            self.assertAlmostEqual(m_cs["bump_y_err"], y_r, delta=0.018, msg=f"yaw={yaw_deg} m={m_cs}")
            self.assertAlmostEqual(m_cs["wall_yaw"], math.radians(yaw_deg), delta=0.035)
            self.assertAlmostEqual(m_cs["wall_yaw_ref"], 0.0, places=4)

        # 3. Closed-loop kinematic reverse backup simulation with real LDS turret offset (-0.0929m) & 0.20s scan cadence
        drv = make_stub_driver()
        drv.dock_wall_target, drv.dock_wall_yaw_ref, drv.dock_staging_yaw, drv.dock_rear_angle_deg = 0.282, -0.117, 0.0, 180.0
        drv._dock_target_odom_th = None
        rx, ry, rth, dt, last_spd, last_w = 0.64, 0.12, -0.15, 0.20, 24, 0.0
        for _ in range(160):
            drv.amcl_pose, drv.odom_th = [rx, ry, rth], rth
            drv.last_ranges = _synth_dock_scan(rx, ry, rth, True, laser_x_offset=-0.0929)
            m = drv._measure_dock_walls(drv.last_ranges)
            if (rx - 0.0929) >= 0.30:
                self.assertIsNotNone(m, f"rx={rx:.3f} ry={ry:.3f} rth={rth:.3f}")
            if m is not None and m.get("back_fit_ok") and float(m.get("d_back", 1.0)) < 0.26:
                cmd = drv._close_range_square_steer(m)
                last_w = max(-0.22, min(0.22, 1.8 * cmd[0])) if cmd is not None else 0.0
                last_spd = cmd[1] if cmd is not None else 18
            elif m is not None:
                drv._dock_target_odom_th = rth - (float(m["wall_yaw"]) - float(m.get("wall_yaw_ref", 0.0)))
                dyaw, last_spd, _ = drv._compute_dock_steer_cmd(m, lat_off=0.0, use_side_wall=True, eff_target=0.282)
                last_w = max(-0.22, min(0.22, 1.8 * dyaw))
            else:
                last_w = 0.0
            v = -last_spd * 0.001
            rth += last_w * dt
            rx += v * math.cos(rth) * dt
            ry += v * math.sin(rth) * dt
            if (rx - 0.0929) <= 0.143:
                break
        self.assertLess(abs(ry), 0.035, f"final y={ry:.3f}m th={rth:.3f}")
        self.assertLess(abs(rth), 0.06, f"final y={ry:.3f}m th={rth:.3f}")

    def test_dock_geometry_rejects_recessed_doorway_and_side_bag_and_freezes_close_range(self):
        from driver.dock_geometry import measure_dock_from_scan

        # Recessed doorway behind the dock wall (x=-0.20) must not steal fit_back_wall
        segs_door = [
            (0.0, -0.50, 0.0, -0.125),
            (0.075, -0.125, 0.075, 0.125),
            (0.0, 0.125, 0.0, 0.30),
            (-0.20, 0.30, -0.20, 0.90),
        ]
        ranges_door = [5.0] * 360
        for deg in range(360):
            dx, dy = math.cos(math.radians(deg)), math.sin(math.radians(deg))
            best = min((t for seg in segs_door if (t := _ray_hits_seg(0.55, 0.0, dx, dy, *seg)) is not None), default=5.0)
            ranges_door[deg] = best if best >= 0.16 else float("nan")
        m_door = measure_dock_from_scan(ranges_door)
        self.assertIsNotNone(m_door)
        self.assertAlmostEqual(m_door["d_back"], 0.55, delta=0.03)
        self.assertTrue(m_door["dock_bumpout"])

        # Side bag at y=+0.42m with no dock must NOT trigger a false bump-out (max_u_m=0.35)
        segs_bag = [
            (0.0, -0.50, 0.0, 0.31),
            (0.08, 0.31, 0.08, 0.53),
            (0.0, 0.53, 0.0, 0.90),
        ]
        ranges_bag = [5.0] * 360
        for deg in range(360):
            dx, dy = math.cos(math.radians(deg)), math.sin(math.radians(deg))
            best = min((t for seg in segs_bag if (t := _ray_hits_seg(0.55, 0.0, dx, dy, *seg)) is not None), default=5.0)
            ranges_bag[deg] = best if best >= 0.16 else float("nan")
        m_bag = measure_dock_from_scan(ranges_bag)
        self.assertIsNotNone(m_bag)
        self.assertFalse(m_bag["dock_bumpout"])

        # Close-range < 0.26m squares using last clean odometry heading, NOT phantom -15.3deg LIDAR yaw
        drv = make_stub_driver()
        drv.dock_wall_target, drv.dock_wall_yaw_ref, drv.dock_staging_yaw, drv.dock_rear_angle_deg = 0.282, -0.117, 0.0, 180.0
        drv.amcl_pose, drv.odom_th, drv._dock_target_odom_th = [0.21, 0.10, 0.0], 0.0, 0.0
        drv.last_ranges = _synth_dock_scan(0.21, 0.10, 0.0, True)
        sent = []
        drv._send_line = lambda c: (sent.append(c), True)[1]
        drv._try_send_dock_steer(0.0, True, 0.282, 0.0)
        self.assertEqual(len(sent), 1)
        self.assertTrue(sent[0].startswith("#DOCK_STEER 0.0000 18 "), sent)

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
