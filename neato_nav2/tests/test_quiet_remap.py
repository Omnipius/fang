# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for quiet brushless parallel-SLAM 2 cm auto-remap mode."""

import math
import os
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import numpy as np  # noqa: E402
from ros_stubs import install_ros_stubs  # noqa: E402

install_ros_stubs()

# Ensure tf2_msgs.msg.TFMessage stub exists for unit tests outside ROS 2.
if "tf2_msgs.msg" not in sys.modules:
    tf2_mod = types.ModuleType("tf2_msgs")
    tf2_msg = types.ModuleType("tf2_msgs.msg")

    class _TFMessage:
        def __init__(self, transforms=None):
            self.transforms = list(transforms or [])

    tf2_msg.TFMessage = _TFMessage
    tf2_mod.msg = tf2_msg
    sys.modules["tf2_msgs"] = tf2_mod
    sys.modules["tf2_msgs.msg"] = tf2_msg

from driver.driver_services import DriverServicesMixin  # noqa: E402
from driver.mapping_controller import MappingControllerMixin  # noqa: E402
from driver.odometry_tf import OdometryTfMixin  # noqa: E402
from web.mapping_mixin import MappingManagerMixin  # noqa: E402
from web.mission_stripes import MissionStripesMixin  # noqa: E402


class _FakePub:
    def __init__(self):
        self.msgs = []

    def publish(self, msg):
        self.msgs.append(msg)


class _DummyDriver(OdometryTfMixin, DriverServicesMixin):
    def __init__(self):
        self.parallel_slam = True
        self._slam_odom_offset = [0.0, 0.0, 0.0]
        self._slam_odom_started = False
        self.odom_x = self.odom_y = self.odom_th = 0.0
        self.vx = self.vth = 0.0
        self.wheel_drops = False
        self.uart_fault_active = False
        self.uart_fault_ev = threading.Event()
        self.uart_dead_ev = threading.Event()
        self.uart_recovered_ev = threading.Event()
        self.last_error = ""
        self.nav_state = "idle"
        self._bumper_lock = threading.Lock()
        self._bumper_hits = []
        self.pub_slam_tf = _FakePub()


class QuietRemapTests(unittest.TestCase):
    def test_remap_launch_uses_parallel_slam_without_slam_toolbox(self):
        path = os.path.join(APP_DIR, "remap_launch.py")
        with open(path, encoding="utf-8") as fp:
            src = fp.read()
        self.assertIn("--parallel-slam", src)
        self.assertNotIn("slam_toolbox", src)
        self.assertNotIn("slam_base_to_laser_tf", src)
        self.assertNotIn("lifecycle_manager_mapping", src)

    def test_slam_odom_accumulates_continuously_across_reconnect(self):
        class _TS:
            def __init__(self):
                self.header = types.SimpleNamespace(stamp=None, frame_id="")
                self.child_frame_id = ""
                self.transform = types.SimpleNamespace(
                    translation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
                    rotation=None,
                )

        class _Quat:
            x = y = z = w = 0.0

        drv = _DummyDriver()
        with mock.patch("driver.odometry_tf.TransformStamped", _TS), mock.patch("driver.geom_utils.Quaternion", _Quat):
            drv._reset_engage_state()
            drv.odom_x, drv.odom_y, drv.odom_th = 1.0, 0.5, math.pi / 2.0
            drv._publish_slam_odom_tf(0.0, drv.odom_x, drv.odom_y, drv.odom_th)
            first = drv.pub_slam_tf.msgs[-1].transforms[0].transform
            self.assertAlmostEqual(first.translation.x, 1.0, places=4)
            self.assertAlmostEqual(first.translation.y, 0.5, places=4)

            # Simulate TCP reconnect reset followed by 0.4 m forward drive in the rotated frame.
            drv._reset_engage_state()
            self.assertEqual((drv.odom_x, drv.odom_y, drv.odom_th), (0.0, 0.0, 0.0))
            drv._publish_slam_odom_tf(1.0, 0.4, 0.0, 0.0)
            after = drv.pub_slam_tf.msgs[-1].transforms[0].transform
            # Heading was +90 deg, so +0.4 m local X advances world +0.4 m in Y.
            self.assertAlmostEqual(after.translation.x, 1.0, places=4)
            self.assertAlmostEqual(after.translation.y, 0.9, places=4)

    def test_save_mapping_rebuilds_layers_for_every_target(self):
        dummy_msg = types.SimpleNamespace(
            info=types.SimpleNamespace(
                width=10,
                height=10,
                resolution=0.02,
                origin=types.SimpleNamespace(position=types.SimpleNamespace(x=-1.0, y=-2.0)),
            ),
            data=[0] * 100,
        )

        class _DummyMapper(MappingControllerMixin):
            def __init__(self):
                self.map_lock = threading.Lock()
                self.latest_map = dummy_msg
                self.dock_calib_ranges = None

            def get_logger(self):
                return types.SimpleNamespace(info=lambda *_: None, warning=lambda *_: None)

            def _serialize_slam_posegraph(self, targets):
                return False

        rebuilt_dirs = []
        with tempfile.TemporaryDirectory() as tmp:
            ha_dir = os.path.join(tmp, "ha")
            os.makedirs(ha_dir, exist_ok=True)
            mapper = _DummyMapper()
            clean_arr = np.full((10, 10), 254, dtype=np.uint8)
            with (
                mock.patch("driver.mapping_controller.os.path.isdir", return_value=True),
                mock.patch("driver.mapping_controller.reconstruct_multilayer_maps", return_value={"nav": clean_arr, "display": clean_arr, "lidar": clean_arr, "islands": [], "specular_mask": None, "stats": {}}),
                mock.patch("driver.mapping_controller.rebuild_layers_from_clean", side_effect=lambda *_a, **_k: rebuilt_dirs.append(_a[2])),
                mock.patch.object(_DummyMapper, "_write_map_dir"),
                mock.patch("builtins.open", mock.mock_open()),
                mock.patch("driver.mapping_controller.os.replace"),
            ):
                res = mapper.save_mapping()
        self.assertTrue(res["success"])
        self.assertEqual([p.replace("\\", "/") for p in rebuilt_dirs], ["/data/maps"])

    def test_remap_low_battery_returns_stop_save_instead_of_killing_slam(self):
        from web.mission_helpers import MissionHelpersMixin

        called = []

        class _H(MissionHelpersMixin):
            mgr = types.SimpleNamespace(
                get_logger=lambda: types.SimpleNamespace(warning=lambda *_: None),
                disengage=lambda: called.append("disengage"),
            )

            def _needs_recharge(self, _cur, _ts):
                return (True, "fuel=25% <= 28%")

        st, val, did_rc = _H()._maybe_recharge({}, 0.0, True, [], False, False, remap_mode=True)
        self.assertEqual((st, did_rc), ("remap_stop_save", False))
        self.assertIn("25%", val)
        self.assertEqual(called, [])

    def test_remap_save_failure_preserves_slam_stack(self):
        called = []

        class _FakeMgr:
            latest_status = {"engaged": True, "wheel_drops": False}

            def is_running(self):
                return True

            def get_live_state(self, force=False):
                return {"status": dict(self.latest_status)}

            def call_driver(self, *_a, **_k):
                return {"success": True}

            def dock_with_reconnect(self, **_k):
                return {"success": True, "message": "Docked"}

            def save_mapping(self):
                return {"success": False, "message": "timeout"}

            def disengage(self):
                called.append("disengage")

            def capture_snapshot(self):
                return {}

            def get_logger(self):
                return types.SimpleNamespace(warning=lambda *_: None, info=lambda *_: None)

        class _Runner(MissionStripesMixin):
            def __init__(self):
                self.mgr = _FakeMgr()
                self.cancel_ev = threading.Event()

            def _set_msg(self, _txt):
                pass

        rs = {
            "remap_mode": True,
            "remap_auto_save": True,
            "entered_any_zone": True,
            "final_state": "done",
            "final_msg": "Remap completed",
            "dock_after": True,
        }
        _Runner()._maybe_final_dock(rs)
        self.assertEqual(rs["final_state"], "error")
        self.assertTrue(rs.get("preserve_remap_stack"))
        self.assertEqual(called, [])

    def test_validate_quiet_remap_req_guards_inputs_and_active_mission(self):
        from web.routes_map import _validate_quiet_remap_req

        idle_m = types.SimpleNamespace(get_status=lambda: {"state": "idle"})
        run_m = types.SimpleNamespace(get_status=lambda: {"state": "running"})
        opts, err = _validate_quiet_remap_req(idle_m, {})
        self.assertIsNone(err)
        self.assertEqual(opts["lane_spacing_m"], 0.50)
        self.assertIsNotNone(_validate_quiet_remap_req(run_m, {})[1])
        self.assertIsNotNone(_validate_quiet_remap_req(idle_m, {"lane_spacing_m": float("nan")})[1])
        self.assertIsNotNone(_validate_quiet_remap_req(idle_m, {"lane_spacing_m": 0.05})[1])
        self.assertIsNotNone(_validate_quiet_remap_req(idle_m, {"zone_ids": []})[1])

    def test_remap_early_low_batt_keeps_existing_map(self):
        called = []

        class _FakeMgr:
            latest_status = {"engaged": True, "wheel_drops": False}

            def is_running(self):
                return True

            def get_live_state(self, force=False):
                return {"status": dict(self.latest_status)}

            def call_driver(self, *_a, **_k):
                return {"success": True}

            def dock_with_reconnect(self, **_k):
                return {"success": True, "message": "Docked"}

            def save_mapping(self):
                called.append("save_mapping")
                return {"success": True}

            def disengage(self):
                called.append("disengage")

        class _Runner(MissionStripesMixin):
            def __init__(self):
                self.mgr = _FakeMgr()
                self.cancel_ev = threading.Event()

            def _set_msg(self, _txt):
                pass

        rs = {
            "remap_mode": True,
            "remap_auto_save": True,
            "entered_any_zone": False,
            "final_state": "partial_low_batt",
            "final_msg": "Remap paused on low battery",
            "dock_after": True,
        }
        _Runner()._maybe_final_dock(rs)
        self.assertEqual(called, ["disengage"])
        self.assertIn("existing map kept", rs["final_msg"])


if __name__ == "__main__":
    unittest.main()
