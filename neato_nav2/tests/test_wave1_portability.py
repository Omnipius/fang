# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for Wave 1 firmware safety, #CAPS/#GEOM2, Gen2/Gen3 overlay, and config wiring."""

import os
import re
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

from ros_stubs import install_ros_stubs

install_ros_stubs()

import battery_cal
from driver.bumper_context import side_ray_to_pt
from driver.driver_services import DriverServicesMixin, SUCTION_PRESETS
from driver.esp_transport import EspTransportMixin, _parse_caps_reply
from driver.frame_parser import FrameParserMixin
from driver.odometry_tf import OdometryTfMixin
import kinematics_calibrator as kc
from kinematics_calibrator_helpers import (
    angle_in_blind_sectors,
    apply_wheel_base_env,
    coerce_value,
    format_geom2_fields,
)
import launch_geom
from web.brush_guard import BrushGuard
import web.config as web_cfg
from web.mission_helpers import MissionHelpersMixin
from web.mission_ops_helpers import charger_ma_over_limit

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BRIDGE_DIR = os.path.join(REPO_ROOT, "config", "comp", "nav2_bridge")


def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as fp:
        return fp.read()


class _FakeReq:
    pass


class _FakeRes:
    success = False
    message = ""


class _FakeLogger:
    def __init__(self):
        self.logs = []

    def info(self, msg):
        self.logs.append(("info", msg))

    def warning(self, msg):
        self.logs.append(("warn", msg))

    def error(self, msg):
        self.logs.append(("err", msg))


class _FakeDriver(EspTransportMixin, DriverServicesMixin, OdometryTfMixin, FrameParserMixin):
    def __init__(self, caps_reply: str = "", geom2_reply: str = "", geom_reply: str = "#ACK GEOM"):
        self.logger = _FakeLogger()
        self.sent = []
        self.caps_reply = caps_reply
        self.geom2_reply = geom2_reply
        self.geom_reply = geom_reply
        self.engaged = True
        self.auto_mode = True
        self.sock = object()
        self.busy_maneuver = None
        self.goal_thread = None
        self.vacuum_on = False
        self.brush_on = False
        self.side_brush_on = False
        self.side_brush_enabled = True
        self.suction_preset = "normal"
        self.max_linear_vel = 0.18
        self.max_angular_vel = 0.60
        self.lds_min_range_m = 0.16
        self.lds_max_range_m = 5.05
        self.bridge_caps = {"gen": 3, "proto": 1, "side_brush": False}
        self.kinematics = dict(kc.DEFAULT_KINEMATICS)
        self.motion_tracker = MagicMock()
        self.last_error = "stale"

    def get_logger(self):
        return self.logger

    def _send_line(self, line: str) -> bool:
        self.sent.append(line)
        return True

    def _handshake_cmd(self, cmd_str: str, wait_s: float = 2.5, expect: str = None) -> str:
        self.sent.append(cmd_str)
        if cmd_str == "#CAPS":
            return self.caps_reply
        if cmd_str.startswith("#GEOM2 "):
            return self.geom2_reply
        if cmd_str.startswith("#GEOM "):
            return self.geom_reply
        return ""


class _FakeTwist:
    def __init__(self, lin_x: float, ang_z: float):
        self.linear = type("L", (), {"x": lin_x})()
        self.angular = type("A", (), {"z": ang_z})()


class _FakeMissionRunner(MissionHelpersMixin):
    def __init__(self):
        self.cancel_ev = threading.Event()
        self.msgs = []

    def _set_msg(self, msg: str):
        self.msgs.append(msg)


def _record_yaml_key(line: str, keys: set) -> None:
    m = re.match(r"^  ([a-zA-Z0-9_]+):", line)
    if m:
        keys.add(m.group(1))


def _step_yaml_section(line: str, section: str, in_sec: bool, keys: set) -> bool:
    if line.startswith(f"{section}:"):
        return True
    if not in_sec or (line and not line.startswith(" ")):
        return False
    _record_yaml_key(line, keys)
    return True


def _extract_yaml_keys(yaml_text: str, section: str) -> set:
    in_sec, keys = False, set()
    for line in yaml_text.splitlines():
        in_sec = _step_yaml_section(line, section, in_sec, keys)
    return keys


class FirmwareSafetyAndOverlayTests(unittest.TestCase):
    def test_lds_tap_opt_in_and_no_uart0_fallback(self):
        hdr = _read_text(os.path.join(BRIDGE_DIR, "00_header_and_types.h"))
        lds = _read_text(os.path.join(BRIDGE_DIR, "10_lds_tap_and_transport.h"))
        self.assertIn("#define NAV2_LDS_TAP_RX_PIN (-1)", hdr)
        self.assertIn("#define NAV2_WIFI_ROAM_ENABLED 0", hdr)
        self.assertIn("if (lds_tap_rx_pin < 0)", lds)
        self.assertNotIn("uart_is_driver_installed(UART_NUM_0)", lds)
        self.assertIn("SideBrushDisable", lds)

    def test_unknown_cmd_does_not_trip_testmode_lost(self):
        uart_h = _read_text(os.path.join(BRIDGE_DIR, "20_uart_and_sensors.h"))
        self.assertIn("cap_accel = false;", uart_h)
        self.assertIn("cap_analog = false;", uart_h)
        self.assertIn('emit_frame("#E CAP_DISABLED accel\\x1A");', uart_h)
        tm_block = uart_h.split('trigger_uart_recovery(uart, "testmode_lost")', 1)[0][-300:]
        self.assertNotIn("Unknown Cmd", tm_block)

    def test_protocol_commands_and_laser_x_clamp(self):
        proto = _read_text(os.path.join(BRIDGE_DIR, "40_tcp_protocol.h"))
        for token in ('"#CAPS"', '"#GEOM2 "', '"#SIDE_BRUSH "', '"#CLEAR_ERR"', "clampf(lx, -0.18f, 0.05f)"):
            self.assertIn(token, proto)

    def test_wifi_roam_is_compile_time_gated(self):
        sched = _read_text(os.path.join(BRIDGE_DIR, "50_scheduler_and_wifi.h"))
        self.assertIn("#if !NAV2_WIFI_ROAM_ENABLED", sched)
        self.assertIn("ESPHOME_VERSION_CODE >= VERSION_CODE(2024, 1, 0)", sched)

    def test_yaml_safety_and_composable_wrappers(self):
        gen3 = _read_text(os.path.join(REPO_ROOT, "config", "comp", "gen3.yaml"))
        gen2 = _read_text(os.path.join(REPO_ROOT, "config", "comp", "gen2.yaml"))
        gen3_n2 = _read_text(os.path.join(REPO_ROOT, "config", "comp", "gen3-nav2.yaml"))
        gen2_n2 = _read_text(os.path.join(REPO_ROOT, "config", "comp", "gen2-nav2.yaml"))
        overlay = _read_text(os.path.join(REPO_ROOT, "config", "comp", "nav2_bridge.yaml"))
        self.assertNotIn("abort();", gen3)
        self.assertNotIn("make-it-suck-again", gen3)
        self.assertNotIn("make-it-suck-again", gen2)
        self.assertLess(len(gen3_n2.splitlines()), 100)
        self.assertIn("nav2_bridge.yaml", gen3_n2)
        self.assertIn("nav2_bridge.yaml", gen2_n2)
        self.assertIn("NAV2_LDS_TAP_RX_PIN", overlay)


class EntityAndBatteryConfigTests(unittest.TestCase):
    def test_ha_entity_derivation_and_override(self):
        with patch.object(web_cfg, "BRIDGE_SWITCH", "switch.upstairs_bot_nav2_bridge"):
            self.assertEqual(web_cfg._ha_entity_for("sensor", "fuel_percent"), "sensor.upstairs_bot_fuel_percent")
            self.assertEqual(web_cfg._ha_button_for("update_status"), "button.upstairs_bot_update_status")
            with patch.dict(os.environ, {"NEATO_ENTITY_FUEL_SENSOR": "sensor.custom_fuel"}):
                self.assertEqual(web_cfg._ha_entity_for("sensor", "fuel_percent", "NEATO_ENTITY_FUEL_SENSOR"), "sensor.custom_fuel")

    def test_poll_recharge_done_uses_derived_entities(self):
        runner = _FakeMissionRunner()
        states = {
            "sensor.upstairs_bot_fuel_percent": "90",
            "sensor.upstairs_bot_charger_mah": "120",
            "binary_sensor.upstairs_bot_charging_active": "on",
        }
        pressed = []
        with patch.object(web_cfg, "BRIDGE_SWITCH", "switch.upstairs_bot_nav2_bridge"), \
             patch("web.mission_helpers._ha_press_button", side_effect=lambda e: pressed.append(e) or True), \
             patch("web.mission_helpers._ha_get_state", side_effect=lambda e: states.get(e, "")):
            done = runner._poll_recharge_done(80.0, elapsed_s=60.0)
        self.assertTrue(done)
        self.assertEqual(pressed, ["button.upstairs_bot_update_status"])

    def test_battery_profiles_and_charge_done_limit(self):
        self.assertEqual(battery_cal.calibrate_battery_pct(40.0, profile="neato_d3_liion_degraded"), 0.0)
        self.assertGreater(battery_cal.calibrate_battery_pct(50.0, profile="liion_standard"), 40.0)
        self.assertAlmostEqual(battery_cal.calibrate_battery_pct(55.0, profile="nimh_gen2"), 50.0, places=1)
        self.assertAlmostEqual(battery_cal.calibrate_battery_pct(60.0, empty_raw=20.0, full_raw=100.0, profile="custom"), 50.0, places=1)
        self.assertEqual(battery_cal.calibrate_battery_pct(float("nan"), profile="liion_standard"), 0.0)
        self.assertTrue(charger_ma_over_limit("on", 400.0, limit_ma=300.0))
        self.assertFalse(charger_ma_over_limit("on", 250.0, limit_ma=300.0))

    def test_brush_guard_configurable_stall_rpm(self):
        bg = BrushGuard(stall_rpm=700)
        self.assertEqual(bg.stall_rpm_limit, 700)
        low, rpm = BrushGuard._rpm_indicates_stall({"brush_rpm": 600, "vac_rpm": 3000}, True, bg.stall_rpm_limit)
        self.assertTrue(low)
        self.assertEqual(rpm, 600)

    def test_translations_cover_all_config_options(self):
        cfg = _read_text(os.path.join(REPO_ROOT, "neato_nav2", "config.yaml"))
        tr = _read_text(os.path.join(REPO_ROOT, "neato_nav2", "translations", "en.yaml"))
        opt_keys = _extract_yaml_keys(cfg, "options")
        tr_keys = _extract_yaml_keys(tr, "configuration")
        self.assertEqual(sorted(opt_keys - tr_keys), [])


class DriverCapsGeomAndLaunchTests(unittest.TestCase):
    def test_parse_caps_and_legacy_fallback(self):
        self.assertIsNone(_parse_caps_reply(""))
        caps = _parse_caps_reply("#CAPS gen=2 tap=0 accel=0 analog=1 wall=1 side_brush=1 roam=0 proto=2")
        self.assertEqual(caps["gen"], 2)
        self.assertEqual(caps["proto"], 2)
        self.assertFalse(caps["accel"])
        self.assertTrue(caps["side_brush"])
        drv = _FakeDriver(caps_reply="")
        drv._send_geom_config()
        self.assertEqual(drv.bridge_caps["proto"], 1)
        self.assertTrue(any(c.startswith("#GEOM ") for c in drv.sent))

    def test_geom2_handshake_and_fallback(self):
        caps_txt = "#CAPS gen=3 tap=1 accel=1 analog=1 wall=1 side_brush=1 roam=0 proto=2"
        drv = _FakeDriver(caps_reply=caps_txt, geom2_reply="#ACK GEOM2")
        drv._send_geom_config()
        self.assertTrue(any(c.startswith("#GEOM2 ") and "max_v=0.180" in c for c in drv.sent))
        drv_fb = _FakeDriver(caps_reply=caps_txt, geom2_reply="")
        drv_fb._send_geom_config()
        self.assertTrue(any(c.startswith("#GEOM ") for c in drv_fb.sent))

    def test_suction_presets_side_brush_and_clear_error(self):
        drv = _FakeDriver()
        drv.bridge_caps = {"gen": 3, "proto": 2, "side_brush": True}
        res = drv.set_suction_preset("turbo")
        self.assertTrue(res["success"])
        self.assertEqual((res["vac_pct"], res["brush_rpm"]), SUCTION_PRESETS["turbo"])
        self.assertFalse(drv.set_suction_preset("invalid")["success"])
        r = _FakeRes()
        drv.srv_vacuum_on(_FakeReq(), r)
        drv.srv_brush_on(_FakeReq(), r)
        self.assertIn("#VAC 90", drv.sent)
        self.assertIn("#BRUSH 1500", drv.sent)
        self.assertIn("#SIDE_BRUSH 100", drv.sent)
        drv.srv_brush_off(_FakeReq(), r)
        self.assertIn("#SIDE_BRUSH 0", drv.sent)
        drv.srv_side_brush_on(_FakeReq(), r)
        self.assertTrue(r.success)
        drv.clear_robot_error()
        self.assertEqual(drv.sent[-1], "#CLEAR_ERR")
        drv.bridge_caps = {"gen": 2, "proto": 1, "side_brush": False}
        drv.clear_robot_error()
        self.assertEqual(drv.sent[-1], "GetErr clear")
        drv.srv_side_brush_on(_FakeReq(), r)
        self.assertTrue(r.success)

    def test_cmd_vel_clamp_and_frame_parser_ranges(self):
        drv = _FakeDriver()
        drv.on_cmd_vel(_FakeTwist(0.50, -2.0))
        self.assertEqual(drv.sent[-1], "#VEL 0.180 -0.600")
        drv.lds_min_range_m = 0.25
        drv.lds_max_range_m = 3.00
        ranges, cnt = FrameParserMixin._parse_scan_ranges("0:200,1:500,2:3500", min_mm=250, max_mm=3000)
        self.assertEqual(cnt, 1)
        self.assertAlmostEqual(ranges[1], 0.5, places=3)
        self.assertEqual(drv._lds_range_bounds_m(), (0.25, 3.0))

    def test_wheel_base_env_blind_sectors_and_geom2(self):
        out = dict(kc.DEFAULT_KINEMATICS)
        with patch.dict(os.environ, {"NEATO_WHEEL_BASE": "0.270"}):
            apply_wheel_base_env(out)
        self.assertAlmostEqual(out["wheel_base_m"], 0.270, places=3)
        self.assertEqual(coerce_value([[10, 20], "bad"], [[248, 258]]), [[10, 20]])
        self.assertTrue(angle_in_blind_sectors(250, None))
        self.assertFalse(angle_in_blind_sectors(250, [[10, 20]]))
        ranges = [0.5] * 360
        self.assertIsNone(side_ray_to_pt(ranges, 250, -1, -0.09, 0.168))
        cmd = format_geom2_fields(out, 0.22, 0.75, 0.16, 5.05)
        self.assertIn("wb=0.2700", cmd)
        self.assertIn("lds_max=5050", cmd)

    def test_launch_geom_helpers(self):
        args = launch_geom.laser_tf_args({"laser_x_offset": -0.10, "laser_y_offset": 0.01, "laser_z_offset": 0.09})
        self.assertIn("-0.1000", args)
        d_poly = launch_geom.build_footprint_polygon({"d_front_x": 0.15, "d_half_w": 0.16, "d_rear_r": 0.18})
        r_poly = launch_geom.build_footprint_polygon({"chassis_shape": "round", "chassis_radius_m": 0.17})
        self.assertEqual(len(d_poly), 9)
        self.assertEqual(len(r_poly), 12)
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "nav2_params.yaml")
            dst = os.path.join(td, "out.yaml")
            with open(src, "w", encoding="utf-8") as fp:
                fp.write('footprint: "[[0,0]]"\nlaser_min_range: 0.16\nlaser_max_range: 5.0\nraytrace_min_range: 0.16\nobstacle_min_range: 0.16\n')
            written = launch_geom.write_runtime_nav2_params(src, dst, kin={"chassis_shape": "round", "chassis_radius_m": 0.17}, lds_min_m=0.22, lds_max_m=6.0)
            txt = _read_text(written)
            self.assertIn("laser_min_range: 0.22", txt)
            self.assertIn("laser_max_range: 6.00", txt)
            self.assertIn("0.17", txt)
            self.assertEqual(launch_geom.write_runtime_nav2_params(os.path.join(td, "missing.yaml")), os.path.join(td, "missing.yaml"))


if __name__ == "__main__":
    unittest.main()
