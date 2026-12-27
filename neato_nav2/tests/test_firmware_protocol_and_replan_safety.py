# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for firmware protocol safety, Gen2 stop buffer, YAML origin parsing, and replan clearances."""

import json
import pathlib
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

REPO = pathlib.Path(__file__).resolve().parents[2]
APP_DIR = REPO / "neato_nav2" / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import local_replan as lr
import local_stripe_replan as lsr
import map_yaml as my
import robot_profiles as rp
from driver.auto_calibrator import AutoCalibrator
from driver.bumper_sensors import BumperSensorsMixin
from driver.esp_transport import EspTransportMixin
from driver.frame_events import FrameEventsMixin
from driver.frame_parser import FrameParserMixin
from driver.motion_primitives import MotionPrimitivesMixin
from web import routes_robots as rr
from web import transit_replan as tr


class FirmwareProtocolSafetyTests(unittest.TestCase):
    def test_bundle_contains_per_motor_mask_lds_queue_rear_touch_and_side_brush_flush(self):
        bundle = (REPO / "config" / "comp" / "nav2_tcp_bridge.h").read_text(encoding="utf-8")
        self.assertIn("inline uint8_t raw_clean_motor_mask = 0;", bundle)
        self.assertIn("update_raw_clean_motor_mask(line, raw_clean_motor_mask)", bundle)
        self.assertIn("raw_clean_motor_mask &= (uint8_t) ~RAW_CLEAN_VAC;", bundle)
        self.assertIn("raw_clean_motor_mask &= (uint8_t) ~RAW_CLEAN_BRUSH;", bundle)
        self.assertIn("raw_clean_motor_mask &= (uint8_t) ~RAW_CLEAN_SIDE;", bundle)
        self.assertIn('if (line == "#LDS_ON")', bundle)
        self.assertIn('if (auto_mode && line == "SetLDSRotation On")', bundle)
        self.assertIn("move_allow_rear_touch = (touch != 0);", bundle)
        self.assertIn('#E REAR_CLEARANCE_STOP', bundle)
        self.assertIn("motors_active || wheels_moving || auto_mode || pending_side_brush_disable", bundle)


class HardwareAndReplanSafetyTests(unittest.TestCase):
    def test_gen2_stop_distance_defaults_to_zero(self):
        self.assertEqual(rp.get_model_preset("neato_d3_d7")["tuning"]["stop_dist_mm"], 1)
        self.assertEqual(rp.get_model_preset("neato_xv")["tuning"]["stop_dist_mm"], 0)
        et = EspTransportMixin()
        et.bridge_caps = {"gen": 2, "proto": 2}
        et.stop_dist_mm = 2
        self.assertEqual(et._effective_stop_mm(), 0)
        et.bridge_caps = {"gen": 3, "proto": 2}
        self.assertEqual(et._effective_stop_mm(), 2)

    def test_frozen_lds_rearm_queues_via_protocol_command(self):
        sent = []
        fp = FrameParserMixin()
        fp.sock, fp.auto_mode, fp.nav_state = object(), True, "idle"
        fp.bridge_caps = {"proto": 2}
        fp._send_line = sent.append
        fp._rearm_lds_after_freeze()
        self.assertEqual(sent, ["#LDS_ON"])
        sent.clear()
        fp.bridge_caps = {"proto": 1}
        fp._rearm_lds_after_freeze()
        self.assertEqual(sent, ["SetLDSRotation On"])

    def test_rear_touch_move_and_clearance_stop_event(self):
        sent = []
        mp = MotionPrimitivesMixin()
        mp._send_line = sent.append
        mp._send_move_m(-0.30, 0.05, allow_rear_touch=True)
        mp._send_move_m(-0.30, 0.05, allow_rear_touch=False)
        self.assertEqual(sent, ["#MOVE -300 50 1", "#MOVE -300 50"])

        fe = FrameEventsMixin()
        fe.obstacle_ev = threading.Event()
        fe.move_done_ev = threading.Event()
        fe._notify_motion = lambda: None
        fe.get_logger = lambda: MagicMock()
        self.assertTrue(fe._handle_simple_event("REAR_CLEARANCE_STOP"))
        self.assertTrue(fe.obstacle_ev.is_set())
        self.assertTrue(fe.move_done_ev.is_set())

        cal = AutoCalibrator()
        drv = SimpleNamespace(last_ranges=[0.30] * 360, execute_rotate_primitive=lambda *_a, **_k: {"success": True}, execute_move_primitive=MagicMock(return_value={"status": "done"}))
        with patch.object(cal, "_lds_bounds", return_value=(0.14, 5.0)):
            cal._cal_rear_wall(drv, 0.0, dict(rp.DEFAULT_KINEMATICS))
        self.assertTrue(drv.execute_move_primitive.call_args.kwargs.get("allow_rear_touch"))

    def test_rect_turn_room_checks_rear_corner_sectors(self):
        bm = BumperSensorsMixin()
        bm.kinematics = {"chassis_shape": "rect", "d_half_w": 0.165, "d_rear_r": 0.165, "laser_x_offset": -0.06}
        sec = {0: 0.60, 180: 0.80, 135: 0.22, 225: 0.80}
        self.assertFalse(bm._rear_turn_room_clear(sec))
        sec[135] = 0.80
        self.assertTrue(bm._rear_turn_room_clear(sec))

    def test_map_yaml_origin_props_comments_and_malformed_values(self):
        cases = [
            ("origin: !!seq\n[-1.5, -2.5, 0.25] # comment\n", [-1.5, -2.5, 0.25]),
            ("origin:\n  &orig [-1.0, -2.0, 0.5]\n", [-1.0, -2.0, 0.5]),
            ("origin: !!seq\n[-1.5, # x\n -2.5, # y\n 0.25]\n", [-1.5, -2.5, 0.25]),
            ("origin: !!seq\n[foo, bar]\n", [-4.0, -4.0, 0.0]),
            ("origin: [\n -1.5, foo]\n", [-4.0, -4.0, 0.0]),
        ]
        with tempfile.TemporaryDirectory() as td:
            for idx, (body, exp) in enumerate(cases):
                yp = pathlib.Path(td) / f"m{idx}.yaml"
                yp.write_text(f"image: map.pgm\nresolution: 0.02\n{body}", encoding="utf-8")
                self.assertEqual(my.parse_map_yaml(str(yp))["origin"], exp, body)

    def test_stripe_replan_forwards_edge_and_leg_clearances(self):
        seen = {}
        def _fake_patch(*_a, **kw):
            seen.update(kw)
            return ([], {"affected_runs": 1})
        runner = SimpleNamespace(
            _active_plan_kwargs={"wall_clearance_m": 0.18, "edge_clearance_m": 0.175, "leg_clearance_m": 0.172},
            _active_lane_spacing_m=0.19,
            kinematics={"chassis_shape": "d_shape", "d_half_w": 0.168},
            mgr=SimpleNamespace(meta={}, get_logger=lambda: MagicMock()),
            lock=threading.Lock(),
            _update_zone_preview_and_total=lambda *_a, **_k: None,
            _recompute_total_steps=lambda *_a, **_k: 0,
            _first_blocked_wp=lambda *_a, **_k: None,
            _is_non_edge_seg=lambda _s: False,
        )
        zp = {"zone_id": "z1", "zone_name": "Living", "sweep_angle_deg": 0.0, "stripe_waypoints": []}
        with patch.object(tr, "patch_stripes_local", side_effect=_fake_patch):
            tr.try_local_stripe_replan(runner, {"zone_plans": [zp], "step_done": 0}, {"idx": 0}, [], 0, [], (0.0, 0.0), 1, True, "s", MagicMock(), (0.0, 0.0))
        self.assertEqual(seen["leg_clearance_m"], 0.172)
        self.assertEqual(seen["edge_clearance_m"], 0.175)
        with patch.object(lsr, "build_local_roi_masks", return_value=None) as spy:
            lsr._build_blocked_roi("a", "b", {}, [(0.0, 0.0)], None, None, [], 0.18, {}, (0.18, 0.175, 0.172))
        self.assertEqual(spy.call_args.kwargs["leg_clearance_m"], 0.172)
        self.assertEqual(spy.call_args.kwargs["edge_clearance_m"], 0.175)
        with patch("local_stripe_replan.patch_stripes_local", return_value=([], {})) as spy2:
            lr._patch_zone_stripes({"stripe_waypoints": [{"x": 0, "y": 0}]}, (0, 0), [], 0.19, {}, "a", "b", None, None, "z", "Z", {}, (0.18, 0.175, 0.172))
        self.assertEqual(spy2.call_args.kwargs["leg_clearance_m"], 0.172)

    def test_default_robot_seed_reads_data_dir_kinematics(self):
        with tempfile.TemporaryDirectory() as td:
            kp = pathlib.Path(td) / "kinematics.json"
            kp.write_text(json.dumps({**rp.DEFAULT_KINEMATICS, "chassis_shape": "round", "chassis_radius_m": 0.19, "wheel_base_m": 0.28}), encoding="utf-8")
            r0 = rp._default_robot_from_env(data_dir=td)
            self.assertEqual(r0["model"], "generic_round")
            self.assertEqual(r0["kinematics"]["chassis_shape"], "round")
            self.assertAlmostEqual(r0["kinematics"]["wheel_base_m"], 0.28, places=3)

    def test_calibration_status_includes_active_auto_calibration(self):
        cal = SimpleNamespace(get_status=lambda: {"active": False, "draft": {}})
        mgr = SimpleNamespace(is_running=lambda: True, call_driver=lambda *_a, **_k: {"active": True, "phase": "walls", "message": "Measuring"})
        st = rr.calibration_status_with_auto(mgr, cal)
        self.assertTrue(st["auto_cal_active"])
        self.assertEqual(st["auto_cal"]["message"], "Measuring")
        mgr_idle = SimpleNamespace(is_running=lambda: False)
        self.assertNotIn("auto_cal_active", rr.calibration_status_with_auto(mgr_idle, cal))


if __name__ == "__main__":
    unittest.main()
