# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for SLAM checkpointing, remap fault preservation, and WiFi roaming hardening."""

import os
import sys
import threading
import types
import unittest
from unittest import mock

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from ros_stubs import install_ros_stubs  # noqa: E402

install_ros_stubs()

from driver.driver_services import DriverServicesMixin  # noqa: E402
from driver.esp_transport import EspTransportMixin  # noqa: E402
from driver.mapping_controller import MappingControllerMixin  # noqa: E402
from driver.odometry_tf import OdometryTfMixin  # noqa: E402
from web.mission_runner import CleanMissionRunner  # noqa: E402
from web.nav2_manager import Nav2Manager  # noqa: E402
from web.routes_zones import _parse_remap_clean_opts  # noqa: E402


class RemapHardeningTests(unittest.TestCase):
    def test_checkpoint_mapping_writes_only_checkpoint_dir(self):
        dummy_msg = types.SimpleNamespace(
            info=types.SimpleNamespace(
                width=6,
                height=6,
                resolution=0.02,
                origin=types.SimpleNamespace(position=types.SimpleNamespace(x=0.0, y=0.0)),
            ),
            data=[0] * 36,
        )

        class _CkptMapper(MappingControllerMixin):
            def __init__(self):
                self.map_lock = threading.Lock()
                self.latest_map = dummy_msg

            def get_logger(self):
                return types.SimpleNamespace(info=lambda *_: None, warning=lambda *_: None)

            def _serialize_posegraph_to(self, src_dir, base_name, targets):
                self.last_pg = (src_dir, base_name, list(targets))
                return True

        written_dirs = []
        mapper = _CkptMapper()
        with (
            mock.patch("driver.mapping_controller.os.path.isdir", return_value=True),
            mock.patch.object(_CkptMapper, "_write_checkpoint_dir", side_effect=lambda d, *_a: written_dirs.append(d)),
            mock.patch.object(_CkptMapper, "_write_map_dir", side_effect=AssertionError("must not overwrite active map")),
        ):
            res = mapper.checkpoint_mapping(tag="entryway")
        self.assertTrue(res["success"])
        self.assertEqual([p.replace("\\", "/") for p in written_dirs], ["/data/maps/checkpoint", "/homeassistant/vacra/checkpoint"])
        self.assertEqual(mapper.last_pg[0].replace("\\", "/"), "/data/maps/checkpoint")
        self.assertEqual(mapper.last_pg[1], "map_checkpoint")

    def test_latch_error_checkpoints_once_before_disengage_during_remap(self):
        order = []

        class _FakeMgr(Nav2Manager):
            def __init__(self):
                self.stack_mode = "remap"
                self.logger = types.SimpleNamespace(error=lambda *_: None, warning=lambda *_: None)
                self.diag = types.SimpleNamespace(
                    latch_fault=lambda *_a, **_k: {},
                    compact_error_summary=lambda _r: {"pose": [0, 0, 0], "clearances": {}},
                )
                self.mqtt_bridge = None

            def is_running(self):
                return True

            def checkpoint_mapping(self, tag=""):
                order.append(("checkpoint", tag))
                return {"success": True}

            def capture_snapshot(self):
                return {}

            def disengage(self):
                order.append(("disengage", ""))

        _FakeMgr().latch_error("ROBOT_OFFLINE", "lost link")
        self.assertEqual(order, [("checkpoint", "fault_ROBOT_OFFLINE"), ("disengage", "")])
        order.clear()
        _FakeMgr().latch_error("ROBOT_OFFLINE", "lost link", already_checkpointed=True)
        self.assertEqual(order, [("disengage", "")])

    def test_skip_furniture_loops_strips_waypoints_and_segments(self):
        captured = {}

        class _FakeZones:
            def get_all(self):
                return {"cleaning_zones": [{"id": "dining", "name": "Dining Room"}]}

        class _FakeMgr:
            meta = {"resolution": 0.05, "origin": [0.0, 0.0, 0.0]}
            last_amcl = [0.0, 0.0, 0.0]
            error_state = None
            mqtt_bridge = None
            zones_mgr = _FakeZones()

            def sync_keepout_mask(self):
                return {"ok": True}

        class _TestRunner(CleanMissionRunner):
            def _clear_ephemeral_live_env(self):
                pass

            def _launch_mission_thread(self, zone_plans, total_wps, vacuum, brush, dock_after, remap_mode=False, remap_auto_save=False, skip_furniture_loops=False):
                captured["zone_plans"] = zone_plans
                captured["total_wps"] = total_wps
                captured["skip_furniture_loops"] = skip_furniture_loops

        fake_plan = {
            "zone_plans": [{
                "zone_id": "dining",
                "zone_name": "Dining Room",
                "edge_waypoints": [{"x": 0.0, "y": 0.0}],
                "furniture_edge_waypoints": [[{"x": 1.0, "y": 1.0}, {"x": 2.0, "y": 2.0}]],
                "stripe_waypoints": [{"x": 0.5, "y": 0.5}],
            }],
            "segments": [
                [[0, 0], [1, 1], "edge", "dining", 0],
                [[1, 1], [2, 2], "furniture", "dining", 1],
            ],
            "stats": {"furniture_loop_count": 2},
        }
        with mock.patch("web.mission_runner.plan_coverage", return_value=fake_plan):
            res = _TestRunner(_FakeMgr()).start(zone_ids=["dining"], vacuum=False, brush=False, dock_after=True, remap_mode=True, skip_furniture_loops=True)
        self.assertTrue(res["success"])
        self.assertEqual(captured["zone_plans"][0]["furniture_edge_waypoints"], [])
        self.assertEqual(captured["total_wps"], 2)
        self.assertEqual(len(fake_plan["segments"]), 1)
        self.assertEqual(fake_plan["stats"]["furniture_loop_count"], 0)

    def test_keepalive_roam_hint_fires_in_auto_and_passive_modes(self):
        sent = []

        class _T(EspTransportMixin):
            def __init__(self, auto_mode, passive_mapping):
                self.engaged = auto_mode
                self.auto_mode = auto_mode
                self.passive_mapping = passive_mapping
                self.sock = object()
                self.uart_fault_ev = threading.Event()
                self._last_telem_ts = 1.0
                self._last_keepalive_roam_hint_ts = 0.0

            def _send_line(self, line):
                sent.append(line)
                return True

            def get_logger(self):
                return types.SimpleNamespace(info=lambda *_: None)

        with mock.patch("driver.esp_transport.time.monotonic", return_value=10.0):
            _T(True, False)._maybe_keepalive_roam_hint()
            _T(False, True)._maybe_keepalive_roam_hint()
        self.assertEqual(sent, ["#ROAM_CHECK", "#ROAM_CHECK"])

    def test_parse_remap_clean_opts_validates_lane_spacing(self):
        self.assertEqual(_parse_remap_clean_opts({}), (0.50, None))
        self.assertIsNotNone(_parse_remap_clean_opts({"lane_spacing_m": "bad"})[1])
        self.assertIsNotNone(_parse_remap_clean_opts({"lane_spacing_m": float("nan")})[1])
        self.assertIsNotNone(_parse_remap_clean_opts({"lane_spacing_m": 0.05})[1])

    def test_passive_reconnect_respects_stop_event_and_preserves_slam_odom(self):
        sent_tfs, sent_odom = [], []

        class _TS:
            def __init__(self):
                self.header = types.SimpleNamespace(stamp=None, frame_id="")
                self.child_frame_id = ""
                self.transform = types.SimpleNamespace(
                    translation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
                    rotation=None,
                )

        class _OdomMsg:
            def __init__(self):
                self.header = types.SimpleNamespace(stamp=None, frame_id="")
                self.child_frame_id = ""
                self.pose = types.SimpleNamespace(
                    pose=types.SimpleNamespace(
                        position=types.SimpleNamespace(x=0.0, y=0.0),
                        orientation=None,
                    )
                )
                self.twist = types.SimpleNamespace(
                    twist=types.SimpleNamespace(linear=types.SimpleNamespace(x=0.0), angular=types.SimpleNamespace(z=0.0))
                )

        class _Mapper(MappingControllerMixin, DriverServicesMixin, OdometryTfMixin):
            def __init__(self):
                self.mode = "mapping"
                self.parallel_slam = False
                self.engaged = False
                self.ctrl_lock = threading.Lock()
                self._tf_lock = threading.Lock()
                self.rx_stop_ev = threading.Event()
                self.odom_x, self.odom_y, self.odom_th = 2.0, 1.0, 0.0
                self.vx = self.vth = 0.0
                self.tf_map_odom = [0.0, 0.0, 0.0]
                self._slam_odom_offset = [0.0, 0.0, 0.0]
                self._slam_odom_started = True
                self.sock = None
                self.passive_mapping = False
                self.opened = 0
                self._odom_idle_div = 0
                self.tf_broadcaster = types.SimpleNamespace(sendTransform=lambda tf: sent_tfs.append(tf))
                self.pub_odom = types.SimpleNamespace(publish=lambda msg: sent_odom.append(msg))

            def get_clock(self):
                return types.SimpleNamespace(now=lambda: types.SimpleNamespace(to_msg=lambda: 0))

            def get_logger(self):
                return types.SimpleNamespace(warning=lambda *_: None)

            def _open_bridge_socket(self, hot_reconnect=True):
                self.opened += 1
                return types.SimpleNamespace(close=lambda: None)

            def _rx_loop(self, _s):
                pass

            def _handshake_cmd(self, cmd, wait_s=2.0, expect=None):
                return "#PONG" if cmd == "#PING" else "#ACK PASSIVE_ON"

        m = _Mapper()
        m.rx_stop_ev.set()
        self.assertFalse(m._reconnect_passive_mapping_once())
        self.assertTrue(m.rx_stop_ev.is_set())
        self.assertEqual(m.opened, 0)
        m.rx_stop_ev.clear()
        self.assertTrue(m._reconnect_passive_mapping_once())
        self.assertEqual(m.odom_x, 0.0)
        m.odom_x, m.odom_y = 0.5, 0.25
        with (
            mock.patch("driver.odometry_tf.TransformStamped", _TS),
            mock.patch("driver.odometry_tf.Odometry", _OdomMsg),
            mock.patch("driver.odometry_tf.yaw_to_quat", lambda y: types.SimpleNamespace(x=0.0, y=0.0, z=y, w=1.0)),
        ):
            m.publish_odom()
            m._update_amcl_from_tf()
        self.assertAlmostEqual(sent_tfs[-1].transform.translation.x, 2.5, places=4)
        self.assertAlmostEqual(sent_tfs[-1].transform.translation.y, 1.25, places=4)
        self.assertAlmostEqual(sent_odom[-1].pose.pose.position.x, 2.5, places=4)
        self.assertAlmostEqual(sent_odom[-1].pose.pose.position.y, 1.25, places=4)
        self.assertEqual(m.amcl_pose[:2], [2.5, 1.25])

    def test_firmware_header_contains_passive_safe_roaming_fixes(self):
        hdr = os.path.abspath(os.path.join(APP_DIR, "..", "..", "firmware", "esp32_bridge", "vacra_bridge.h"))
        with open(hdr, encoding="utf-8") as fp:
            src = fp.read()
        for token in (
            "clear_pinned_bssid_and_reconnect",
            "!passive_mode && (wheels_moving || motors_active)",
            "last_host_rx_ms",
            "WIFI_ROAM_COOLDOWN_MS = 60000",
            "silent_host",
        ):
            self.assertIn(token, src)


    def test_addon_slug_and_mirror_defaults_use_vacra(self):
        import kinematics_calibrator
        import map_layers
        cfg_path = os.path.abspath(os.path.join(APP_DIR, "..", "config.yaml"))
        with open(cfg_path, encoding="utf-8") as fp:
            cfg_txt = fp.read()
        self.assertIn('slug: "vacra"', cfg_txt)
        self.assertEqual(map_layers.HA_MIRROR_DIR, "/homeassistant/vacra")
        self.assertEqual(kinematics_calibrator.MIRROR_KINEMATICS_PATH, "/homeassistant/vacra/kinematics.json")


if __name__ == "__main__":
    unittest.main()
