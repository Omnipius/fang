# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for RobotBackend abstraction, generalized chassis schema, and naming cleanup."""

import math
import os
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from ros_stubs import install_ros_stubs

install_ros_stubs()

import chassis_geom as cg
from driver.bumper_recovery import BumperRecoveryMixin
from driver.bumper_sensors import BumperSensorsMixin
from driver.motion_primitives import MotionPrimitivesMixin
from driver import robot_backend as rb
from driver.robot_backend import (
    FangEsp32Backend,
    StandardRos2Backend,
    create_robot_backend,
    dispatch_backend_trigger,
    maybe_backend_trigger,
)
import kinematics_calibrator as kc
from kinematics_calibrator_helpers import angle_in_blind_sectors, apply_env_kinematics_defaults
import launch_geom as lg
from planner.grid_routing import _min_rot_clearance_m, d_shape_min_clearance_m, has_wall_on_map
from planner.plan_builder import _build_plan_context
from web.brush_guard import BrushGuard, brush_in_brush_off_zones
from web.cleaned_tracker import CleanedAreaTracker
from web.cleaned_tracker_helpers import init_brush_offsets

class _FakeDriver:
    def __init__(self, backend_name="fang_esp32"):
        self.engaged = False
        self.auto_mode = False
        self.sock = None
        self.vacuum_on = False
        self.brush_on = False
        self.side_brush_on = False
        self.side_brush_enabled = True
        self.max_linear_vel = 0.25
        self.max_angular_vel = 0.80
        self.lds_min_range_m = 0.16
        self.lds_max_range_m = 5.05
        self.odom_x = self.odom_y = self.odom_th = 0.0
        self.vx = self.vth = 0.0
        self._last_telem_ts = 0.0
        self.sent = []
        self.published = []
        self.queued = []
        self.bridge_caps = {"gen": 3, "proto": 2, "side_brush": True, "wall": True}
        self.pub_cmd_vel = types.SimpleNamespace(publish=lambda msg: self.published.append(msg))
        self.backend = create_robot_backend(self, backend_name)

    def _send_line(self, line: str) -> bool:
        self.sent.append(line)
        return True

    def cancel_active_goal(self):
        self.sent.append("CANCEL_GOAL")

    def _apply_telem_pose(self, x, y, th, vx, vth):
        self.odom_x, self.odom_y, self.odom_th, self.vx, self.vth = x, y, th, vx, vth

    def _project_scan_xy(self, ranges, ox, oy, oth):
        return [(ox + r, oy) for r in ranges if math.isfinite(r)]

    def _queue_chamfer_scan(self, ranges, odom, drop, reach):
        self.queued.append((odom, len(ranges)))

class _FakeBumperCtrl(BumperSensorsMixin):
    def __init__(self, kin):
        self.kinematics = kin
        self.last_ranges = [0.22] * 360
        self.motion_profile = "transit"
        self.last_bump_lead_bit = 0
        self.last_bump_diff_ms = None

    def _laser_offset(self):
        return 0.0, 0.0

class _FakeMotionCtrl(MotionPrimitivesMixin):
    def __init__(self, kin, caps):
        self.kinematics = kin
        self.bridge_caps = caps

class ChassisAndKinematicsTests(unittest.TestCase):
    def test_chassis_geom_round_and_d_shape(self):
        self.assertEqual(cg.normalize_chassis_shape({"chassis_shape": "ROUND"}), "round")
        self.assertEqual(cg.normalize_chassis_shape({}), "d_shape")
        self.assertEqual(cg.normalize_wall_sensor({"wall_sensor": "left"}), "left")
        self.assertEqual(cg.normalize_wall_sensor({"wall_sensor": "none"}), "none")
        self.assertEqual(cg.normalize_wall_sensor({}), "right")
        self.assertEqual((cg.wall_side_sign("right"), cg.wall_side_sign("left"), cg.wall_side_sign("none")), (-1, 1, 0))
        self.assertAlmostEqual(cg.chassis_radius_m({"chassis_radius_m": 0.175}), 0.175)
        self.assertEqual(cg.brush_geometry({"brush_offset_x_m": 0.0, "brush_width_m": 0.24, "brush_depth_m": 0.08}), (0.0, 0.24, 0.08))
        self.assertAlmostEqual(cg.chassis_point_clearance(0.10, 0.0, 0.15, 0.17, -0.02, shape="round", radius_m=0.18), -0.08, places=4)
        self.assertLess(cg.chassis_point_clearance(0.0, 0.0, 0.15, 0.17, -0.02, shape="d_shape"), 0.0)
        self.assertLess(cg.chassis_point_clearance(-0.10, 0.0, 0.15, 0.17, -0.02, shape="d_shape"), 0.0)
        self.assertEqual(len(cg.chassis_perimeter_points(0.15, 0.17, 0.18, shape="round", radius_m=0.17)), 16)
        self.assertGreater(len(cg.chassis_perimeter_points(0.15, 0.17, 0.18, shape="d_shape")), 20)

    def test_blind_sectors_empty_preserved_and_env_defaults(self):
        norm = kc._normalize_kinematics({"blind_sectors_deg": [], "chassis_shape": "round", "wall_sensor": "none"})
        self.assertEqual(norm["blind_sectors_deg"], [])
        self.assertEqual(norm["chassis_shape"], "round")
        self.assertEqual(norm["wall_sensor"], "none")
        self.assertFalse(angle_in_blind_sectors(250, []))
        self.assertTrue(angle_in_blind_sectors(250, None))
        env = {
            "NEATO_WHEEL_BASE": "0.28",
            "NEATO_CHASSIS_SHAPE": "round",
            "NEATO_CHASSIS_RADIUS_M": "0.175",
            "NEATO_BRUSH_OFFSET_X_M": "0.0",
            "NEATO_BRUSH_WIDTH_M": "0.26",
            "NEATO_WALL_SENSOR": "left",
        }
        out = dict(kc.DEFAULT_KINEMATICS)
        with patch.dict(os.environ, env, clear=False):
            apply_env_kinematics_defaults(out)
        self.assertEqual((out["chassis_shape"], out["wall_sensor"], out["brush_offset_x_m"]), ("round", "left", 0.0))
        self.assertAlmostEqual(out["chassis_radius_m"], 0.175)
        self.assertAlmostEqual(out["wheel_base_m"], 0.28)
        bad_out = dict(kc.DEFAULT_KINEMATICS)
        with patch.dict(os.environ, {"NEATO_CHASSIS_RADIUS_M": "bad"}, clear=False):
            apply_env_kinematics_defaults(bad_out)
        self.assertEqual(bad_out["chassis_radius_m"], kc.DEFAULT_KINEMATICS["chassis_radius_m"])

class PlannerTrackerBumperTests(unittest.TestCase):
    def test_round_clearance_wall_sensor_and_plan_context(self):
        obs_dist = np.full((60, 60), 0.50, dtype=np.float64)
        c_rnd = d_shape_min_clearance_m(1.0, 1.0, 0.0, obs_dist, 0.05, 0.0, 0.0, 60, 60, chassis_shape="round", chassis_radius_m=0.17)
        c_rot = _min_rot_clearance_m(1.0, 1.0, 0.0, 1.5, obs_dist, 0.05, 0.0, 0.0, 60, 60, 0.17, 0.17, 0.17, chassis_shape="round", chassis_radius_m=0.17)
        self.assertAlmostEqual(c_rnd, 0.50)
        self.assertAlmostEqual(c_rot, 0.50)
        solid = np.zeros((60, 60), dtype=bool)
        solid[20, :] = True  # wall on +y (left side for yaw=0)
        self.assertTrue(has_wall_on_map(1.0, 1.75, 0.0, solid, 0.05, 0.0, 0.0, 60, 60, wall_sensor="left"))
        self.assertFalse(has_wall_on_map(1.0, 1.75, 0.0, solid, 0.05, 0.0, 0.0, 60, 60, wall_sensor="right"))
        self.assertFalse(has_wall_on_map(1.0, 1.75, 0.0, solid, 0.05, 0.0, 0.0, 60, 60, wall_sensor="none"))
        with tempfile.TemporaryDirectory() as td:
            mp = os.path.join(td, "map.pgm")
            kp = os.path.join(td, "keepout.pgm")
            arr = np.full((40, 40), 254, dtype=np.uint8)
            arr[0, :] = arr[-1, :] = arr[:, 0] = arr[:, -1] = 0
            Image.fromarray(arr).save(mp)
            Image.fromarray(np.full((40, 40), 254, dtype=np.uint8)).save(kp)
            meta = {"resolution": 0.05, "origin": [0.0, 0.0, 0.0]}
            zones = [{"id": "r1", "name": "Room", "polygon": [[0.2, 0.2], [1.8, 0.2], [1.8, 1.8], [0.2, 1.8]]}]
            ctx = _build_plan_context(zones, meta, mp, kp, 0.25, 0.20, (1.0, 1.0), True, 0.165, None, 0.175, os.path.join(td, "none.pgm"), zones, {"chassis_shape": "round", "chassis_radius_m": 0.17, "wall_sensor": "none"})
            self.assertEqual(ctx["chassis_shape"], "round")
            self.assertEqual(ctx["wall_sensor"], "none")
            self.assertEqual(ctx["inside_backup_m"], 0.0)

    def test_center_brush_tracker_and_brush_guard(self):
        _sp, offs = init_brush_offsets(0.02, brush_offset_x_m=0.0, brush_width_m=0.20, brush_depth_m=0.08)
        xs = [p[0] for p in offs]
        self.assertAlmostEqual(min(xs) + max(xs), 0.0, delta=1e-4)
        meta = {"width": 100, "height": 100, "resolution": 0.02, "origin": [0.0, 0.0, 0.0]}
        tr = CleanedAreaTracker(meta, kin={"brush_offset_x_m": 0.0, "brush_width_m": 0.20, "brush_depth_m": 0.08})
        tr.stamp_pose(1.0, 1.0, 0.0)
        self.assertGreater(tr.cleaned_area_m2(), 0.0)
        zone = [{"enabled": True, "polygon": [[0.03, -0.2], [0.12, -0.2], [0.12, 0.2], [0.03, 0.2]]}]
        self.assertFalse(brush_in_brush_off_zones((0.0, 0.0, 0.0), zone, pad_m=0.0, brush_offset_x_m=0.0, brush_half_w=0.05))
        self.assertTrue(brush_in_brush_off_zones((0.0, 0.0, 0.0), zone, pad_m=0.0, brush_offset_x_m=0.105, brush_half_w=0.05))
        bg = BrushGuard(kin={"brush_offset_x_m": 0.0, "brush_width_m": 0.20})
        self.assertEqual((bg.brush_offset_x_m, bg.brush_half_w), (0.0, 0.1))

    def test_round_bumper_blind_sectors_and_wall_skip(self):
        ctrl = _FakeBumperCtrl({"chassis_shape": "round", "chassis_radius_m": 0.175})
        self.assertFalse(ctrl._front_corner_tight())
        pts = ctrl._bumper_local_points(6)
        self.assertEqual(len(pts), 3)
        self.assertAlmostEqual(pts[1][0], 0.175)
        ranges = [0.25] * 360
        pts_empty = BumperRecoveryMixin._collect_side_pts(ranges, range(248, 255), -1, 0.0, 0.168, blind_sectors=[])
        pts_def = BumperRecoveryMixin._collect_side_pts(ranges, range(248, 255), -1, 0.0, 0.168, blind_sectors=None)
        self.assertGreater(len(pts_empty), 0)
        self.assertEqual(pts_def, [])
        mc = _FakeMotionCtrl({"wall_sensor": "none"}, {"wall": True})
        self.assertEqual(mc._move_reverse_with_ir_falloff(-0.1, 0.05, 50.0)["status"], "no_wall_sensor_skip")

class RobotBackendAndLaunchTests(unittest.TestCase):
    def test_esp32_bridge_and_ros2_backends(self):
        from driver.robot_backend import Esp32BridgeBackend
        d_new = _FakeDriver("esp32_bridge")
        self.assertIsInstance(d_new.backend, Esp32BridgeBackend)
        self.assertEqual(d_new.backend.name, "esp32_bridge")
        d_esp = _FakeDriver("fang_esp32")
        self.assertIsInstance(d_esp.backend, Esp32BridgeBackend)
        self.assertIs(FangEsp32Backend, Esp32BridgeBackend)
        self.assertFalse(d_esp.backend.uses_nav2_controller)
        self.assertFalse(d_esp.backend.is_connected())
        d_esp.engaged = d_esp.auto_mode = True
        d_esp.sock = object()
        self.assertTrue(d_esp.backend.send_velocity(1.0, -2.0))
        self.assertEqual(d_esp.sent[-1], "#VEL 0.250 -0.800")
        self.assertTrue(d_esp.backend.engage()[0])
        self.assertTrue(d_esp.backend.disengage()[0])
        self.assertEqual(d_esp.backend.capabilities()["gen"], 3)
        self.assertTrue(d_esp.backend.set_vacuum(True, 70)[0])
        self.assertTrue(d_esp.backend.set_brush(True, 1100)[0])
        self.assertTrue(d_esp.backend.set_side_brush(True)[0])
        self.assertTrue(d_esp.backend.stop()[0])
        res = types.SimpleNamespace(success=False, message="")
        self.assertFalse(maybe_backend_trigger(d_esp, "engage", res))

        d_ros = _FakeDriver("ros2_cmd_vel")
        self.assertIsInstance(d_ros.backend, StandardRos2Backend)
        self.assertTrue(d_ros.backend.uses_nav2_controller)
        self.assertFalse(d_ros.backend.send_velocity(0.1, 0.0))
        self.assertFalse(d_ros.backend.set_vacuum(True)[0])
        fake_twist = lambda: types.SimpleNamespace(
            linear=types.SimpleNamespace(x=0.0),
            angular=types.SimpleNamespace(z=0.0),
        )
        with patch.object(rb, "Twist", fake_twist):
            self.assertTrue(maybe_backend_trigger(d_ros, "engage", res))
            self.assertTrue(res.success)
            self.assertTrue(dispatch_backend_trigger(d_ros, "vacuum_on")[0])
            self.assertTrue(dispatch_backend_trigger(d_ros, "brush_on")[0])
            self.assertTrue(dispatch_backend_trigger(d_ros, "side_brush_on")[0])
            self.assertTrue(d_ros.backend.send_velocity(0.9, -1.5))
            self.assertAlmostEqual(d_ros.published[-1].linear.x, 0.25)
            self.assertAlmostEqual(d_ros.published[-1].angular.z, -0.80)
            odom_msg = types.SimpleNamespace(
                pose=types.SimpleNamespace(pose=types.SimpleNamespace(position=types.SimpleNamespace(x=1.2, y=0.5), orientation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0))),
                twist=types.SimpleNamespace(twist=types.SimpleNamespace(linear=types.SimpleNamespace(x=0.1), angular=types.SimpleNamespace(z=0.2))),
            )
            d_ros.backend.ingest_external_odom(odom_msg)
            self.assertAlmostEqual(d_ros.odom_x, 1.2)
            scan_msg = types.SimpleNamespace(angle_min=0.0, angle_increment=math.pi / 180.0, ranges=[1.0] * 360)
            d_ros.backend.ingest_external_scan(scan_msg)
            self.assertEqual(len(d_ros.queued), 1)
            self.assertEqual(d_ros.valid_rays, 360)
            empty_scan = types.SimpleNamespace(angle_min=0.0, angle_increment=0.0, ranges=[])
            d_ros.backend.ingest_external_scan(empty_scan)
            self.assertEqual(d_ros.valid_rays, 0)
            self.assertTrue(dispatch_backend_trigger(d_ros, "stop")[0])
            self.assertTrue(dispatch_backend_trigger(d_ros, "disengage")[0])

    def test_launch_geom_controller_and_core_docstrings(self):
        self.assertFalse(lg.use_nav2_controller("fang_esp32"))
        self.assertTrue(lg.use_nav2_controller("ros2_cmd_vel"))
        with tempfile.TemporaryDirectory() as td:
            out_p = os.path.join(td, "nav2_rt.yaml")
            base_p = os.path.join(os.path.dirname(__file__), "..", "app", "nav2_params.yaml")
            with patch.dict(os.environ, {"NEATO_MAX_LIN": "0.31"}, clear=False):
                lg.write_runtime_nav2_params(base_p, out_path=out_p, kin={"chassis_shape": "round", "chassis_radius_m": 0.175}, map_paths={})
            with open(out_p, "r", encoding="utf-8") as f:
                txt = f.read()
            self.assertIn("desired_linear_vel: 0.31", txt)
            self.assertIn("[0.175, 0.0]", txt)
        for rel in ("planner/__init__.py", "kinematic_sim.py"):
            p = os.path.join(os.path.dirname(__file__), "..", "app", rel)
            with open(p, "r", encoding="utf-8") as f:
                self.assertNotIn("slugo", f.read().lower())

    def test_standalone_tcp_clear_err_standby_poll_and_switch_skip(self):
        from web import mission_helpers_ops as mho
        from web import standby_helpers as sh
        from driver.esp_transport import EspTransportMixin
        sent = []
        class _FakeConn:
            def __enter__(self): return self
            def __exit__(self, *_a): return False
            def settimeout(self, _t): pass
            def sendall(self, data): sent.append(data)
            def recv(self, _n): return b"#ACK CLEAR_ERR\x1a"
        with patch("socket.create_connection", return_value=_FakeConn()):
            self.assertTrue(mho.send_clear_err_via_tcp("10.0.0.5", 9100))
        self.assertEqual(sent, [b"#CLEAR_ERR\n"])
        with patch("socket.create_connection", side_effect=OSError("refused")):
            self.assertFalse(mho.send_clear_err_via_tcp("10.0.0.5", 9100))
        mgr = types.SimpleNamespace(_robot_target_synced=True, robot_host="10.0.0.5", robot_port=9100, bridge_switch_entity="", _tcp_standby_ts=None)
        with tempfile.TemporaryDirectory() as td, \
             patch.dict(os.environ, {"NEATO_DATA_DIR": td, "NEATO_STANDBY_TCP_POLL": "1"}), \
             patch("web.config.SUPERVISOR_TOKEN", "tok"):
            self.assertTrue(sh._tcp_standby_poll_due(mgr, 100.0))
            mgr.bridge_switch_entity = "switch.bot_nav2_bridge"
            self.assertFalse(sh._tcp_standby_poll_due(mgr, 100.0))
        tx = EspTransportMixin()
        tx.sup_token, tx.bridge_switch_entity, tx.robot_host, tx.robot_port = "tok", "", "10.0.0.5", 9100
        with patch.object(tx, "_tcp_bridge_reachable", return_value=True), \
             patch.object(tx, "_esphome_http_switch") as mock_http:
            tx.ha_switch(True)
            mock_http.assert_not_called()

if __name__ == "__main__":
    unittest.main()
