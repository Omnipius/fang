# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for driver.mapping_controller, live_env_store, odometry_tf, bumper_sensors, frame_events, and localization."""

import json
import os
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from ros_stubs import install_ros_stubs

install_ros_stubs()
from driver.bumper_sensors import BumperSensorsMixin  # noqa: E402
from driver.frame_events import FrameEventsMixin  # noqa: E402
from driver.live_env_store import LiveEnvStoreMixin  # noqa: E402
from driver.localization import LocalizationMixin  # noqa: E402
from driver.mapping_controller import MappingControllerMixin  # noqa: E402
from driver.odometry_tf import OdometryTfMixin  # noqa: E402


class _FakeDriver(MappingControllerMixin, LiveEnvStoreMixin, OdometryTfMixin, BumperSensorsMixin, FrameEventsMixin, LocalizationMixin):
    def __init__(self):
        self.logger = MagicMock()
        self.ctrl_lock = threading.Lock()
        self.map_lock = threading.Lock()
        self._tf_lock = threading.Lock()
        self._bumper_lock = threading.Lock()
        self._env_lock = threading.Lock()
        self._loc_lock = threading.Lock()
        self._chamfer_lock = threading.Lock()
        self.mode = "nav"
        self.motion_profile = "clean"
        self.busy_maneuver = None
        self.engaged = True
        self.auto_mode = True
        self.passive_mapping = False
        self.sock = True
        self.wheel_drops = False
        self.vacuum_on = self.brush_on = False
        self.vac_rpm = self.brush_rpm = 0
        self.ext_pwr, self.vext_v, self.fuel_pct, self.raw_fuel_pct = 0, 0.0, 80.0, 82.0
        self.valid_rays, self.lds_hz, self.lds_source = 120, 5.0, "esp"
        self.wall_sensor_mm, self.lds_wall_gap_mm = 55.0, 50.0
        self.bumpers = {"LSIDE": 0, "LFRONT": 0, "RFRONT": 0, "RSIDE": 0}
        self.esp_mode, self.esp_wp_idx = 0, 0
        self.uart_fault_active, self.uart_recoveries = False, 0
        self.last_event = self.last_error = self.dock_result = ""
        self.nav_state = "idle"
        self.odom_x = self.odom_y = self.odom_th = self.vx = self.vth = 0.0
        self.tf_map_odom = [0.0, 0.0, 0.0]
        self.amcl_pose = [1.0, 1.0, 0.0]
        self.last_known_amcl = None
        self.last_ranges = [1.5] * 360
        self.kinematics = {"d_front_x": 0.1525, "d_half_w": 0.168, "d_rear_r": 0.1836}
        self.latest_map = None
        self._static_map_cache = None
        self._env_log_odds = None
        self._bumper_hits = []
        self._confirmed_obstacles = []
        self.last_bump_event_mask = 0
        self._last_rear_collision_ts = 0.0
        self._last_scan_ts = 0.0
        self._last_corner_maneuver_end_ts = 0.0
        self._last_bump_ts = 0.0
        self._last_reseed_ts = 0.0
        self._in_corner_maneuver = False
        self._last_chamfer_err = 0.02
        self._last_chamfer_inlier = 0.9
        self._high_err_streak = 0
        self._odom_idle_div = 0
        self._idle_tick = 0
        self._init_pose_sent = False
        self.tf_broadcaster = MagicMock()
        self.pub_odom = MagicMock()
        self.pub_status = MagicMock()
        self.pub_bumper_cloud = MagicMock()
        self.cli_clear_global = MagicMock()
        self.cli_clear_global.wait_for_service.return_value = False
        self.cli_load_mask = MagicMock()
        self.cli_load_mask.wait_for_service.return_value = False
        self.cli_slam_state = MagicMock()
        self.cli_slam_state.service_is_ready.return_value = False
        self.plan_client = MagicMock()
        self.plan_client.server_is_ready.return_value = True
        self.motion_tracker = MagicMock()
        self.goal_thread = None
        self.sent_lines = []
        for n in ("rx_stop_ev", "goal_cancel_ev", "dock_ev", "reached_ev", "move_done_ev", "rotate_done_ev", "edge_done_ev", "obstacle_ev", "bumper_ev", "snag_ev", "stalled_ev", "uart_fault_ev", "uart_recovered_ev", "uart_dead_ev", "scan_ev", "lds_stalled_ev", "_chamfer_ev"):
            setattr(self, n, threading.Event())

    def get_logger(self):
        return self.logger

    def get_clock(self):
        return SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: None))

    def _send_line(self, line: str) -> bool:
        self.sent_lines.append(line)
        return True

    def _notify_motion(self):
        pass

    def _handshake_cmd(self, cmd, wait_s=2.0, expect=None):
        return "#ACK PROFILE"

    def _wait_fresh_scan(self, timeout=2.0):
        return list(self.last_ranges)

    def _chamfer_track_step(self, *a, **kw):
        return {"ok": True, "accept": True, "tier": 1, "best_x": 1.02, "best_y": 1.0, "best_yaw": 0.0, "cur_err": 0.04, "best_err": 0.02, "dpos": 0.02, "dyaw_deg": 0.5, "best_inlier": 0.9}

    def ha_switch(self, _on: bool):
        pass

    def _handle_disconnect(self):
        pass


class _MsgStub:
    FLOAT32 = 7

    def __init__(self, **kw):
        self.header = SimpleNamespace(stamp=None, frame_id="")
        self.transform = SimpleNamespace(translation=SimpleNamespace(x=0.0, y=0.0, z=0.0), rotation=None)
        self.pose = SimpleNamespace(pose=SimpleNamespace(position=SimpleNamespace(x=0.0, y=0.0), orientation=None))
        self.twist = SimpleNamespace(twist=SimpleNamespace(linear=SimpleNamespace(x=0.0), angular=SimpleNamespace(z=0.0)))
        self.data = ""
        for k, v in kw.items():
            setattr(self, k, v)


class MappingAndLiveEnvTests(unittest.TestCase):
    def test_mapping_render_and_dock_cal(self):
        d = _FakeDriver()
        self.assertEqual(d._compute_dock_calibration([])["dock_rear_angle_deg"], 180.0)
        self.assertEqual(d._compute_dock_calibration([1.0] * 360)["dock_rear_angle_deg"] > 0.0, True)
        self.assertIsNone(d.render_live_map_png())
        d.latest_map = SimpleNamespace(info=SimpleNamespace(width=10, height=10), data=[0] * 50 + [100] * 50)
        png = d.render_live_map_png()
        self.assertTrue(png.startswith(b"\x89PNG"))
        self.assertTrue(d._dry_run_mapping_status()["success"] is False)
        self.assertFalse(d.stop_auto_calibration()["success"] is False)
        self.assertFalse(d._explorer_stopped())
        self.assertFalse(d._last_error_blocks_reconnect())
        d.last_error = "watchdog tripped"
        self.assertTrue(d._last_error_blocks_reconnect())
        with patch.object(d, "ha_switch"), patch.object(d, "_handle_disconnect"):
            self.assertTrue(d.stop_mapping()["success"])

    def test_live_env_store_grid_init_and_delta(self):
        d = _FakeDriver()
        arr = np.full((24, 24), 254, dtype=np.uint8)
        arr[0, :] = arr[-1, :] = arr[:, 0] = arr[:, -1] = 0
        arr[10:13, 10:13] = 0
        occ, free = arr < 100, arr >= 230
        smap = {"arr": arr, "occ": occ, "free": free, "dist_map": d._compute_dist_map(occ, 0.05), "res": 0.05, "ox": 0.0, "oy": 0.0, "h": 24, "w": 24}
        with tempfile.TemporaryDirectory() as td:
            d.map_pgm_path = os.path.join(td, "map.pgm")
            with patch("driver.live_env_store.load_sensor_features", return_value=[]):
                self.assertTrue(d._ensure_live_env_grid(smap))
            self.assertTrue(d._env_log_odds.shape == (24, 24))
            d._env_log_odds[5:7, 5:7] = 3.0
            added, _clr = d._compute_live_env_masks(free)
            self.assertTrue(added.shape == (24, 24))
            d._static_map_cache = smap
            with patch.object(d, "_load_static_map", return_value=smap):
                self.assertTrue(d._apply_ephemeral_leg_delta([(0.5, 0.5)], []))
            self.assertGreater(d._live_env_version, 0)
            self.assertEqual(d._filter_live_added_clusters(np.zeros((10, 10), dtype=bool)).sum(), 0)


class OdometryBumperFrameLocTests(unittest.TestCase):
    def test_odometry_tf_pose_status_and_profile(self):
        d = _FakeDriver()
        with patch("driver.odometry_tf.TransformStamped", _MsgStub), \
             patch("driver.odometry_tf.Odometry", _MsgStub), \
             patch("driver.odometry_tf.String", _MsgStub), \
             patch("driver.odometry_tf.yaw_to_quat", return_value=None):
            d.publish_odom()
            d.pub_odom.publish.assert_called_once()
            d._set_map_pose(2.0, 3.0, 0.5, reproject_scan=False, is_pose_fix=True)
            self.assertEqual(d.amcl_pose, [2.0, 3.0, 0.5])
            st = d.get_status_dict()
            self.assertEqual(st["pose_fix_seq"], 1)
            d.publish_status()
            d.pub_status.publish.assert_called_once()
        self.assertTrue(d.reload_keepout_mask()["nav2_reload_ok"] is False)
        self.assertTrue(d.set_motion_profile("edge")["success"])
        d.on_cmd_vel(SimpleNamespace(linear=SimpleNamespace(x=0.5), angular=SimpleNamespace(z=-1.0)))
        self.assertIn("#VEL 0.220 -0.750", d.sent_lines)
        self.assertTrue(d._point_in_poly(0.5, 0.5, [[0, 0], [1, 0], [1, 1], [0, 1]]))
        self.assertAlmostEqual(d._dist_to_poly_edges(0.5, 0.2, [[0, 0], [1, 0], [1, 1], [0, 1]]), 0.2, places=3)

    def test_bumper_sensors_classify_and_escape(self):
        d = _FakeDriver()
        d.last_bump_lead_bit, d.last_bump_diff_ms = 2, 40.0
        pts = d._bumper_contact_points(2)
        self.assertEqual(len(pts), 1)
        self.assertEqual(d._classify_front_bumper_differential(3)["kind"], "outer_corner")
        self.assertEqual(d._classify_front_bumper_differential(6, lead_bit=0, diff_ms=0.0)["kind"], "center_frontal")
        nd_stub = SimpleNamespace(PointCloud2=_MsgStub, PointField=_MsgStub)
        with patch.dict("sys.modules", {"cordysweeps_driver": nd_stub}), \
             patch("driver.bumper_sensors.PointCloud2", _MsgStub), \
             patch("driver.bumper_sensors.PointField", _MsgStub):
            d._record_bumper_obstacle(2, confirmed=False)
            self.assertEqual(len(d._bumper_hits), 1)
            d._record_rear_obstacle()
            self.assertEqual(len(d._bumper_hits), 4)
            self.assertFalse(d._front_corner_tight(0.26))
            d.last_bump_event_mask = 2
            d.move_done_ev.set()
            d.rotate_done_ev.set()
            self.assertTrue(d._escape_open_space(prefer_back=True))
            d._clear_costmaps(keep_bumpers=False)
            self.assertEqual(len(d._bumper_hits), 0)

    def test_frame_events_dispatch_all_families(self):
        d = _FakeDriver()
        for ev in ("DOCKED", "REACHED", "MOVE_DONE", "ROTATE_DONE", "EDGE_DONE", "OBSTACLE", "WHEEL_SNAG", "STALLED", "REAR_COLLISION", "WIFI_ROAM", "LDS_STALLED", "UART_FAULT x", "UART_RETRY", "UART_RECOVERED", "UART_DEAD", "BUMPER 6 2 35", "SIDE_GRAZE 1", "LDS_SOURCE tap"):
            d._dispatch_event_frame(ev)
        self.assertEqual(d.lds_source, "tap")
        self.assertEqual(d.last_bump_lead_bit, 2)
        self.assertEqual(d.uart_recoveries, 1)
        d._dispatch_event_frame("WATCHDOG")
        self.assertEqual(d.dock_result, "WATCHDOG")
        d._dispatch_event_frame("WHEEL_DROP")
        self.assertTrue(d.wheel_drops)

    def test_localization_stationary_fix_and_reloc(self):
        d = _FakeDriver()
        smap = {"occ": np.zeros((20, 20), dtype=bool), "free": np.ones((20, 20), dtype=bool), "dist_map": np.ones((20, 20)), "res": 0.05, "ox": 0.0, "oy": 0.0, "h": 20, "w": 20}
        with patch.object(d, "_load_static_map", return_value=smap), \
             patch.object(d, "_set_map_pose"), \
             patch.object(d, "_maybe_update_env_after_fix"):
            fx = d._stationary_pose_fix(label="test", wait_timeout=0.5)
            self.assertTrue(fx["accept"])
            rel = d._auto_relocalize_if_drifted(force_global=False)
            self.assertTrue(rel["reseeded"])
        d.last_ranges = [0.6] * 360
        d.move_done_ev.set()
        d.rotate_done_ev.set()
        with patch.object(d, "_front_corner_tight", return_value=False):
            d._spin_relocalize()
        self.assertIn("#ROTATE_REL 0.6000", d.sent_lines)


if __name__ == "__main__":
    unittest.main()
