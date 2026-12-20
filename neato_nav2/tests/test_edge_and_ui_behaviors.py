"""Unit tests for edge-following obstacle reactions, route planning segments, UI state sync, and scan projection."""

import math
import os
import shutil
import sys
import tempfile
import threading
import time
import types
import unittest

import numpy as np
from PIL import Image


def _install_ros_stubs():
    """Install minimal ROS 2 module stubs so neato_driver imports without ROS."""
    for mod_name in [
        "rclpy",
        "rclpy.action",
        "rclpy.callback_groups",
        "rclpy.executors",
        "rclpy.node",
        "lifecycle_msgs",
        "lifecycle_msgs.srv",
        "action_msgs",
        "action_msgs.msg",
        "geometry_msgs",
        "geometry_msgs.msg",
        "nav_msgs",
        "nav_msgs.msg",
        "nav2_msgs",
        "nav2_msgs.action",
        "nav2_msgs.srv",
        "sensor_msgs",
        "sensor_msgs.msg",
        "std_msgs",
        "std_msgs.msg",
        "std_srvs",
        "std_srvs.srv",
        "tf2_ros",
    ]:
        if mod_name not in sys.modules:
            sys.modules[mod_name] = types.ModuleType(mod_name)

    class _Node:
        pass

    class _GoalStatus:
        STATUS_SUCCEEDED = 4
        STATUS_CANCELED = 5
        STATUS_ABORTED = 6

    sys.modules["rclpy.node"].Node = _Node
    sys.modules["rclpy.action"].ActionClient = object
    sys.modules["rclpy.action"].ActionServer = object
    sys.modules["rclpy.action"].CancelResponse = object
    sys.modules["rclpy.action"].GoalResponse = object
    sys.modules["rclpy.callback_groups"].ReentrantCallbackGroup = object
    sys.modules["rclpy.executors"].MultiThreadedExecutor = object
    sys.modules["lifecycle_msgs.srv"].GetState = object
    sys.modules["action_msgs.msg"].GoalStatus = _GoalStatus
    for attr in ["PoseStamped", "PoseWithCovarianceStamped", "Quaternion", "TransformStamped", "Twist"]:
        setattr(sys.modules["geometry_msgs.msg"], attr, object)
    sys.modules["nav_msgs.msg"].OccupancyGrid = object
    sys.modules["nav_msgs.msg"].Odometry = object
    for attr in ["ComputePathToPose", "NavigateToPose"]:
        setattr(sys.modules["nav2_msgs.action"], attr, object)
    sys.modules["nav2_msgs.srv"].ClearEntireCostmap = object
    sys.modules["nav2_msgs.srv"].LoadMap = object
    for attr in ["LaserScan", "PointCloud2", "PointField"]:
        setattr(sys.modules["sensor_msgs.msg"], attr, object)
    sys.modules["std_msgs.msg"].String = object
    sys.modules["std_srvs.srv"].Trigger = object
    for attr in ["Buffer", "TransformBroadcaster", "TransformListener"]:
        setattr(sys.modules["tf2_ros"], attr, object)
    for mod_name in ("aiohttp", "aiohttp.web", "yaml", "paho", "paho.mqtt", "paho.mqtt.client"):
        if mod_name not in sys.modules:
            sys.modules[mod_name] = types.ModuleType(mod_name)
    sys.modules["aiohttp"].web = sys.modules["aiohttp.web"]
    sys.modules["paho.mqtt.client"].Client = object
    return _GoalStatus


APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

GoalStatus = _install_ros_stubs()
import coverage_planner  # noqa: E402
import neato_driver  # noqa: E402
import web_status  # noqa: E402


class _DummyLogger:
    def __init__(self):
        self.msgs = []

    def info(self, msg):
        self.msgs.append(("info", msg))

    def warning(self, msg):
        self.msgs.append(("warn", msg))

    def error(self, msg):
        self.msgs.append(("err", msg))


def _make_driver():
    d = neato_driver.NeatoDriver.__new__(neato_driver.NeatoDriver)
    d.motion_profile = "edge"
    d.amcl_pose = [0.50, 0.50, 0.0]
    d.odom_x = 0.0
    d.odom_y = 0.0
    d.odom_th = 0.0
    d.tf_map_odom = [0.0, 0.0, 0.0]
    d._bumper_lock = threading.Lock()
    d._tf_lock = threading.Lock()
    d._loc_lock = threading.Lock()
    d._chamfer_lock = threading.Lock()
    d._env_lock = threading.Lock()
    d._last_scan_ts = time.monotonic()
    d._last_scan_odom = None
    d.last_ranges = [2.0] * 360
    d.latest_scan_xy = []
    d.active_nav_path = []
    d.kinematics = {"turret_to_front_m": 0.2454, "laser_x_offset": -0.0929, "laser_y_offset": -0.0007}
    d.rotate_done_ev = threading.Event()
    d.move_done_ev = threading.Event()
    d.stalled_ev = threading.Event()
    d.obstacle_ev = threading.Event()
    d.bumper_ev = threading.Event()
    d.snag_ev = threading.Event()
    d.uart_fault_ev = threading.Event()
    d.reached_ev = threading.Event()
    d.goal_cancel_ev = threading.Event()
    d.engaged = True
    d.auto_mode = True
    d.sock = object()
    d.wheel_drops = False
    d.mode = "nav"
    d.esp_mode = 1
    d._last_telem_ts = time.monotonic()
    d._last_rear_collision_ts = 0.0
    d._high_err_streak = 0
    d._drift_fix_needed = False
    d._bumper_hits = []
    d._recent_tap_log = []
    d._confirmed_obstacles = []
    d._edge_hold_next_m = 0.0
    d.last_error = ""
    d._sent_lines = []
    d._logger = _DummyLogger()
    d.get_logger = lambda: d._logger

    def _send_line(s):
        d._sent_lines.append(s)
        if s.startswith("#ROTATE_REL"):
            d.rotate_done_ev.set()
        elif s.startswith("#MOVE"):
            d.move_done_ev.set()
        return True

    d._send_line = _send_line
    d._wait_fresh_scan = lambda timeout=2.5: True
    d._load_static_map = lambda: None
    d._is_world_keepout = lambda x, y: False
    d._record_bumper_obstacle = lambda m, confirmed=False: None
    d._clear_costmaps = lambda keep_bumpers=False: None
    d._auto_relocalize_if_drifted = lambda force_global=False: None
    d._escape_open_space = lambda prefer_back=True: None
    d._build_stripe_line_path = lambda *a, **k: [(0.5, 0.5), (1.0, 0.5)]
    d._plan_with_recovery = lambda *a, **k: [(0.5, 0.5), (1.0, 0.5)]
    return d


class EdgeAndUiBehaviorTests(unittest.TestCase):
    def test_gentle_first_tap_low_obstacle_reaction(self):
        drv = _make_driver()
        drv.last_bump_event_mask = 2
        drv._handle_bumper_tap(2.20, 0.50, 0.0, (0.50, 0.50), True, 1, False, lambda: False)
        self.assertTrue(any(s.startswith("#MOVE -40") for s in drv._sent_lines), drv._sent_lines)
        rot_degs = [math.degrees(float(s.split()[1])) for s in drv._sent_lines if s.startswith("#ROTATE_REL")]
        self.assertTrue(rot_degs and -16.1 <= rot_degs[0] <= -9.9, rot_degs)
        self.assertAlmostEqual(drv._edge_hold_next_m, 0.28, places=4)

    def test_edge_detour_accepts_wall_rejoin_and_rejects_cross_room_joyride(self):
        drv = _make_driver()
        sofa_rejoin = [(0.37, 15.36), (0.50, 15.74), (1.48, 14.02)]
        self.assertTrue(drv._edge_detour_acceptable(sofa_rejoin, (0.37, 15.36), (1.48, 14.02), (0.37, 14.02)))
        west_joyride = [(0.61, 19.20), (1.35, 19.17), (2.60, 18.16), (1.50, 17.90), (0.16, 17.78)]
        self.assertFalse(drv._edge_detour_acceptable(west_joyride, (0.61, 19.20), (0.16, 17.78), (0.16, 19.05)))
        wide_detour = [(0.56, 19.13), (1.89, 18.50), (0.16, 18.68)]
        self.assertFalse(drv._edge_detour_acceptable(wide_detour, (0.56, 19.13), (0.16, 18.68), (0.16, 19.05)))

    def test_edge_mode_actively_rejoins_ideal_wall_line(self):
        drv = _make_driver()
        drv.amcl_pose = [0.40, 18.20, -1.57]
        drv._last_scan_ts = 0.0
        stripe_calls = [0]

        def _mock_stripe(ls, goal, **k):
            stripe_calls[0] += 1
            if stripe_calls[0] == 1:
                return []
            return [(0.40, 18.20), (0.16, 17.80), (0.16, 16.50)]

        drv._build_stripe_line_path = _mock_stripe
        drv._plan_with_recovery = lambda *a, **k: [(0.40, 18.20), (0.40, 17.50), (0.16, 16.50)]
        sent_paths = []

        def _mock_send_path(pts, yaw, has_yaw):
            sent_paths.append(pts)
            if len(sent_paths) >= 2:
                drv.reached_ev.set()

        drv._send_path_to_esp = _mock_send_path
        st = drv.execute_path_goal(0.16, 16.50, -1.57, has_yaw=False, line_start=[0.16, 19.05], timeout_s=10.0)
        self.assertEqual(st, GoalStatus.STATUS_SUCCEEDED)
        self.assertEqual(len(sent_paths), 2)
        self.assertTrue(any("Rejoining ideal edge wall line" in m for _, m in drv._logger.msgs))

    def test_planner_emits_indexed_uturn_and_furniture_segments(self):
        tmp = tempfile.mkdtemp()
        try:
            arr = np.full((100, 100), 254, dtype=np.uint8)
            arr[0, :] = 0
            arr[-1, :] = 0
            arr[:, 0] = 0
            arr[:, -1] = 0
            arr[40:58, 40:58] = 0
            map_pgm = os.path.join(tmp, "m.pgm")
            Image.fromarray(arr, mode="L").save(map_pgm, format="PPM")
            zones = [{"id": "z1", "name": "Z1", "polygon": [[0.05, 0.05], [4.95, 0.05], [4.95, 4.95], [0.05, 4.95]]}]
            meta = {"resolution": 0.05, "origin": [0.0, 0.0, 0.0]}
            plan = coverage_planner.plan_coverage(
                zones, meta, map_pgm=map_pgm, keepout_pgm="", display_pgm="", live_env_pgm="", start_xy=(0.5, 0.5)
            )
            stripe_segs = [sg for sg in plan["segments"] if sg[2] in ("stripe", "transit_stripe")]
            self.assertTrue(stripe_segs)
            self.assertTrue(all(int(sg[4]) >= 0 for sg in stripe_segs), stripe_segs[:5])
            sw_len = len(plan["zone_plans"][0]["stripe_waypoints"])
            self.assertTrue(all(int(sg[4]) < sw_len for sg in stripe_segs))
            furn_segs = [sg for sg in plan["segments"] if str(sg[2]).startswith("furniture") or sg[2] == "transit_furniture"]
            self.assertTrue(furn_segs, {sg[2] for sg in plan["segments"]})
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_live_replan_updates_preview_segments_preserving_other_zones(self):
        runner = web_status.CleanMissionRunner.__new__(web_status.CleanMissionRunner)
        runner.active_phase = "edge"
        runner.mgr = types.SimpleNamespace(last_preview={
            "zone_plans": [{"zone_id": "lr"}, {"zone_id": "kt"}],
            "segments": [
                [[0, 0], [1, 0], "edge", "lr", 1],
                [[1, 0], [2, 0], "stripe", "lr", 1],
                [[5, 5], [6, 5], "edge", "kt", 1],
            ],
        })
        zone_plans = [{"zone_id": "lr"}, {"zone_id": "kt"}]
        new_zp = {
            "zone_id": "lr",
            "_segments": [
                [[0, 0], [0.5, 0.5], "edge", "lr", 1],
                [[1, 1], [3, 1], "furniture", "lr", 1],
                [[2, 2], [4, 2], "stripe", "lr", 1],
            ],
        }
        ring = [{"x": 0.0, "y": 0.0, "phase": "edge"}, {"x": 0.8, "y": 0.2, "phase": "edge"}, {"x": 1.6, "y": 0.2, "phase": "edge"}]
        runner._update_zone_preview_and_total(zone_plans, 0, new_zp, ring_override=ring)
        lr_edges = [s for s in runner.mgr.last_preview["segments"] if s[3] == "lr" and s[2] == "edge"]
        kt_segs = [s for s in runner.mgr.last_preview["segments"] if s[3] == "kt"]
        self.assertEqual(len(lr_edges), 2)
        self.assertEqual(lr_edges[0][1], [0.8, 0.2])
        self.assertEqual(len(kt_segs), 1)

        runner.active_phase = "stripe"
        post_edge_zp = {"zone_id": "lr", "_segments": [[[9, 9], [9, 8], "stripe", "lr", 1]]}
        runner._update_zone_preview_and_total(zone_plans, 0, post_edge_zp)
        lr_edges_after = [s for s in runner.mgr.last_preview["segments"] if s[3] == "lr" and s[2] == "edge"]
        lr_stripes_after = [s for s in runner.mgr.last_preview["segments"] if s[3] == "lr" and s[2] == "stripe"]
        self.assertEqual(len(lr_edges_after), 2)
        self.assertEqual(lr_stripes_after, [[[9, 9], [9, 8], "stripe", "lr", 1]])

    def test_ui_phase_rank_prevents_early_hide_and_orphaned_uturns(self):
        with open(os.path.join(APP_DIR, "web_status.py"), encoding="utf-8") as fh:
            src = fh.read()
        self.assertIn("function segPhaseRank(ph)", src)
        self.assertIn("if (ph === 'furniture' || ph === 'furniture_rev' || ph === 'furniture_reengage' || ph === 'transit_furniture') return 1;", src)
        self.assertIn("if (ph === 'stripe' || ph === 'transit_stripe') return 2;", src)
        self.assertIn("s.active_nav_path", src)

    def test_reproject_scan_uses_capture_odom_not_newer_live_yaw(self):
        drv = _make_driver()
        drv.auto_mode = False
        drv.sock = None
        drv.kinematics = {"laser_x_offset": 0.0, "laser_y_offset": 0.0}
        drv._laser_offset = lambda: (0.0, 0.0)
        drv._broadcast_odom_tf = lambda stamp=None: None
        drv._update_amcl_from_tf = lambda: None
        drv.odom_x, drv.odom_y, drv.odom_th = 0.0, 0.0, math.pi / 2.0
        drv._last_scan_odom = (0.0, 0.0, 0.0)
        drv.last_ranges = [1.0] * 360
        drv._set_map_pose(0.0, 0.0, math.pi / 2.0, reproject_scan=True)
        self.assertAlmostEqual(drv.latest_scan_xy[0][0], 1.0, delta=0.01)
        self.assertAlmostEqual(drv.latest_scan_xy[0][1], 0.0, delta=0.01)


if __name__ == "__main__":
    unittest.main()
