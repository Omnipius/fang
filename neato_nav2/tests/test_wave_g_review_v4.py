# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Regression tests for Wave G (v4 adversarial review fixes)."""

import math
import os
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from ros_stubs import install_ros_stubs

install_ros_stubs()

import battery_cal
from driver import follow_path_helpers as fph
from driver.dock_geometry import _fit_side_wall, estimate_side_dock_wall
from driver.live_env_scan_helpers import right_range_val, tilt_dropped_270, wall_sensor_ray_idx
from driver.robot_backend import StandardRos2Backend
from kinematics_calibrator import _normalize_kinematics
from kinematics_calibrator_helpers import format_geom2_fields
from mqtt_discovery import build_discovery_map
from planner.edge_planner import _annotate_edge_corners
from web import config as web_cfg
from web import mission_helpers_ops as mho
from web import paths as wp
from web import routes_control, routes_control_helpers as rch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _read(path: str) -> str:
    with open(path, "r", encoding="utf-8") as fp:
        return fp.read()


class _MockFuture:
    def __init__(self, res=None, exc=None):
        self._res = res
        self._exc = exc
        self._cbs = []

    def result(self):
        if self._exc is not None:
            raise self._exc
        return self._res

    def add_done_callback(self, cb):
        self._cbs.append(cb)
        cb(self)


class TestWaveGReviewFixes(unittest.TestCase):
    def test_firmware_vac_not_gated_by_side_brush_and_geom2_round_wall_side(self):
        proto = _read(os.path.join(REPO_ROOT, "config", "comp", "nav2_bridge", "40_tcp_protocol.h"))
        vac_block = proto.split('if (starts_with(line, "#VAC "))', 1)[1].split('if (starts_with(line, "#BRUSH "))', 1)[0]
        self.assertNotIn("cap_side_brush", vac_block)
        self.assertIn("CAP_DISABLED side_brush", proto)
        self.assertIn('"shape"', proto)
        self.assertIn('"wall_side"', proto)
        self.assertIn("clampf(wall0, -40.0f, 120.0f)", proto)

        clr_h = _read(os.path.join(REPO_ROOT, "config", "comp", "nav2_bridge", "30_path_and_clearance.h"))
        self.assertIn("if (chassis_is_round)", clr_h)

        uart_h = _read(os.path.join(REPO_ROOT, "config", "comp", "nav2_bridge", "20_uart_and_sensors.h"))
        self.assertIn("wall_sensor_side != 0", uart_h)
        self.assertIn("-side_s * (py_w + laser_y_offset)", uart_h)

    def test_standard_ros2_backend_ingest_external_scan_passes_now_m(self):
        called = []
        drv = SimpleNamespace(
            lds_min_range_m=0.16,
            lds_max_range_m=5.05,
            odom_x=0.0,
            odom_y=0.0,
            odom_th=0.0,
            _record_scan_rate=lambda now_m: called.append(now_m) or 5.0,
            _project_scan_xy=lambda *a: [],
            _queue_chamfer_scan=lambda *a: None,
            pub_scan=MagicMock(),
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: None)),
        )
        be = StandardRos2Backend(drv)
        msg = SimpleNamespace(
            header=SimpleNamespace(frame_id="base_laser", stamp=None),
            angle_min=0.0,
            angle_increment=math.radians(1.0),
            ranges=[1.0] * 360,
        )
        with patch("sensor_msgs.msg.LaserScan", side_effect=lambda: SimpleNamespace(header=None)):
            be.ingest_external_scan(msg)
        self.assertEqual(len(called), 1)
        self.assertIsInstance(called[0], float)

    def test_follow_path_stale_cancel_and_unexpected_cancel_notify(self):
        notified = []
        owner = SimpleNamespace(
            _fp_gen=2,
            _follow_path_handle=None,
            reached_ev=threading.Event(),
            stalled_ev=threading.Event(),
            _notify_motion=lambda: notified.append(1),
        )
        stale_gh = MagicMock()
        stale_gh.accepted = True
        fph.apply_follow_path_goal(owner, 1, _MockFuture(res=stale_gh), lambda *a: None)
        stale_gh.cancel_goal_async.assert_called_once()

        fph.apply_follow_path_goal(owner, 2, _MockFuture(exc=RuntimeError("boom")), lambda *a: None)
        self.assertTrue(owner.stalled_ev.is_set())
        self.assertTrue(notified)

        owner.stalled_ev.clear()
        fph.apply_follow_path_result(owner, 2, _MockFuture(res=SimpleNamespace(status=5)), 4)
        self.assertTrue(owner.stalled_ev.is_set())
        self.assertGreaterEqual(len(notified), 2)

    def test_web_config_turn_bridge_switch_off_uses_robot_host(self):
        with patch.object(web_cfg, "BRIDGE_SWITCH", ""), \
             patch.object(web_cfg, "SUPERVISOR_TOKEN", ""), \
             patch.object(web_cfg, "ROBOT_HOST", "10.9.9.9"), \
             patch("kinematics_calibrator_helpers.esphome_http_switch") as mock_sw:
            web_cfg._turn_bridge_switch_off(MagicMock())
            mock_sw.assert_called_once_with("10.9.9.9", "turn_off")

    def test_standalone_poll_charger_toggles_switch_on_and_off(self):
        conns = [
            SimpleNamespace(requests=[], request=lambda m, p, i=i: conns[i].requests.append((m, p)), getresponse=lambda: SimpleNamespace(status=200, read=lambda: b""), close=lambda: None)
            for i in range(2)
        ]
        with patch.object(mho, "_tcp_query_charger", side_effect=OSError("closed")), \
             patch.object(mho, "_tcp_query_with_retry", return_value={"FuelPercent": "80"}), \
             patch("http.client.HTTPConnection", side_effect=conns):
            res = mho.poll_charger_via_tcp("10.2.3.4", 9100)
        self.assertEqual(res, {"FuelPercent": "80"})
        self.assertEqual([c.requests[0][1] for c in conns], ["/switch/nav2_bridge/turn_on", "/switch/nav2_bridge/turn_off"])

    def test_mqtt_discovery_none_templates_and_standby_cache_refresh(self):
        cfgs = build_discovery_map("test_bot", "Test Bot", "0.0.1", {"cleaning_zones": [], "keepout_zones": [], "brush_off_zones": []})
        self.assertIn("{{ none }}", cfgs["homeassistant/sensor/test_bot/battery/config"]["value_template"])
        self.assertIn("{{ none }}", cfgs["homeassistant/binary_sensor/test_bot/docked/config"]["value_template"])

        mgr = SimpleNamespace(last_known_fuel_pct=42.0, last_known_ext_pwr=1, _ha_standby_ts=0.0)
        with patch.object(rch, "_refresh_ha_standby_cache", side_effect=lambda m: setattr(m, "last_known_fuel_pct", 88.0)):
            _fv, fuel, ep = rch.resolve_standby_telemetry(mgr, {"engaged": False, "fuel_valid": False, "fuel_pct": 0.0})
        self.assertEqual(fuel, 88.0)
        self.assertEqual(ep, 1)

    def test_active_floor_safe_and_duplicate_floor_names_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            mirror = os.path.join(td, "mirror")
            os.makedirs(mirror, exist_ok=True)
            with patch.dict(os.environ, {"NEATO_DATA_DIR": td, "NEATO_HA_MIRROR_DIR": mirror}):
                wp.ensure_floors_migrated(td)
                fl = wp.create_floor("Upstairs", data_dir=td)
                wp.activate_floor(fl["id"], td)
                self.assertEqual(rch._active_floor_safe(), fl["id"])
                with self.assertRaises(ValueError):
                    wp.create_floor("upstairs", floor_id="upstairs_2", data_dir=td)
                sub = wp.ha_floor_mirror_dir(fl["id"], td)
                os.makedirs(sub, exist_ok=True)
                wp.activate_floor("main_floor", td)
                wp.delete_floor(fl["id"], td)
                self.assertFalse(os.path.isdir(sub))

    def test_round_corner_r_geom2_wall_ray_and_left_corner_sign(self):
        nk = _normalize_kinematics({"chassis_shape": "round", "chassis_radius_m": 0.175, "wall_sensor": "left"})
        self.assertEqual(nk["corner_r"], 0.175)
        g2 = format_geom2_fields(nk, 0.20, 0.75, 0.16, 5.05, stop_mm=0, vac_rearm=1200, brush_rearm=800)
        for tok in ("shape=1", "wall_side=1", "stop_mm=0", "vac_rearm=1200", "brush_rearm=800", "corner_r=0.1750"):
            self.assertIn(tok, g2)
        self.assertEqual(wall_sensor_ray_idx({"wall_sensor": "left"}), 90)
        self.assertEqual(wall_sensor_ray_idx({"wall_sensor": "right"}), 270)
        self.assertIsNone(wall_sensor_ray_idx({"wall_sensor": "none"}))
        self.assertEqual(right_range_val([float(i) for i in range(360)], None), -1.0)
        self.assertFalse(tilt_dropped_270([True] * 360, None))

        cw_box = [
            {"x": 0.0, "y": 0.0},
            {"x": 0.0, "y": 1.0},
            {"x": 1.0, "y": 1.0},
            {"x": 1.0, "y": 0.0},
            {"x": 0.0, "y": 0.0},
        ]
        _annotate_edge_corners(cw_box, 0.06, 0.18, wall_sensor="left")
        self.assertEqual(cw_box[1].get("corner"), "inside")

    @staticmethod
    def _fill_wall_arc(ranges: list, start_d: int, end_d: int, dist_m: float, sign: float):
        for d in range(start_d, end_d):
            s = sign * math.sin(math.radians(d))
            if s > 0.2:
                ranges[d] = dist_m / s

    def test_battery_cal_explicit_bounds_and_preferred_dock_side(self):
        self.assertAlmostEqual(
            battery_cal.calibrate_battery_pct(55.0, profile="nimh_gen2"),
            50.0,
            places=1,
        )
        self.assertEqual(
            battery_cal.calibrate_battery_pct(30.0, empty_raw=10.0, full_raw=100.0, profile="neato_d3_liion_degraded"),
            12.4,
        )
        ranges = [float("inf")] * 360
        self._fill_wall_arc(ranges, 240, 310, 0.50, -1.0)
        self._fill_wall_arc(ranges, 50, 120, 0.30, 1.0)
        side_auto = estimate_side_dock_wall(ranges)
        self.assertEqual(side_auto[2], "left")
        side_pref = _fit_side_wall(ranges, 0.0, 0.0, preferred_side="right")
        self.assertEqual(side_pref[4], "right")

    def test_build_mqtt_state_nulls_invalid_fuel(self):
        mgr = SimpleNamespace(
            get_live_state=lambda: {"status": {"engaged": False, "fuel_valid": False, "fuel_pct": 0.0}, "nav_state": "standby"},
            error_state=None, keepout_sync_ok=True, last_motion_summary=None, docking_active=False,
            last_known_fuel_pct=None, last_known_ext_pwr=None, _ha_standby_ts=0.0,
        )
        mission = SimpleNamespace(get_status=lambda: {"state": "idle", "active_zones": [], "wp_index": 0, "wp_total": 0, "message": "Idle"})
        payload = routes_control.build_mqtt_state(mgr, mission)
        self.assertIsNone(payload["fuel_pct"])
