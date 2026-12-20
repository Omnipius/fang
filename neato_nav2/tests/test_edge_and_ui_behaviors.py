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
        self.assertTrue(any(s.startswith("#MOVE -30") for s in drv._sent_lines), drv._sent_lines)
        rot_degs = [math.degrees(float(s.split()[1])) for s in drv._sent_lines if s.startswith("#ROTATE_REL")]
        self.assertTrue(rot_degs and -12.1 <= rot_degs[0] <= -7.9, rot_degs)
        self.assertAlmostEqual(drv._edge_hold_next_m, 0.22, places=4)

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

    def test_confirmed_obstacle_stamp_marks_single_cell_preserving_narrow_lane(self):
        drv = _make_driver()
        smap = {
            "h": 20,
            "w": 20,
            "res": 0.05,
            "ox": 0.0,
            "oy": 0.0,
            "occ": np.zeros((20, 20), dtype=bool),
            "free": np.ones((20, 20), dtype=bool),
        }
        drv._load_static_map = lambda: smap
        drv._ensure_live_env_grid = lambda s: True
        drv._env_structural_mask = np.zeros((20, 20), dtype=bool)
        drv._env_log_odds = np.zeros((20, 20), dtype=np.float32)
        drv._env_added_mask = np.zeros((20, 20), dtype=bool)
        drv._live_env_version = 0
        persisted = []
        synced = []
        with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False) as tf:
            yml_path = tf.name
        try:
            drv._env_yaml_path = lambda: yml_path
            drv._persist_live_env_unlocked = lambda s: persisted.append(True)
            drv._sync_nav2_live_map_async = lambda p, force=False: synced.append((p, force))
            drv._stamp_confirmed_obstacle_to_live_env([(0.50, 0.50)])
        finally:
            if os.path.exists(yml_path):
                os.remove(yml_path)
        self.assertEqual(drv._live_env_added_cells, 1)
        self.assertEqual(int(np.sum(drv._env_added_mask)), 1)
        # Adjacent cells stay unstamped so narrow passages remain navigable
        col = int(round(0.50 / 0.05))
        row = 19 - int(round(0.50 / 0.05))
        self.assertTrue(bool(drv._env_added_mask[row, col]))
        self.assertFalse(bool(drv._env_added_mask[row, col + 1]))
        self.assertFalse(bool(drv._env_added_mask[row, col - 1]))
        self.assertEqual(len(persisted), 1)
        self.assertEqual(synced, [(yml_path, True)])

    def test_edge_detour_accepts_corner_bypasses_and_rejects_cross_room_joyrides(self):
        drv = _make_driver()
        # ~1.05 m bypass around Christmas tree into top-right corner
        tree_corner_bypass = [(4.46, 16.58), (3.62, 17.50), (3.62, 18.50), (4.22, 19.29), (4.74, 19.29)]
        self.assertTrue(drv._edge_detour_acceptable(tree_corner_bypass, (4.46, 16.58), (4.74, 19.29), (4.74, 16.58)))
        # ~1.04 m bypass around chair leg into bottom-left corner
        chair_corner_bypass = [(0.23, 15.02), (0.80, 15.02), (1.20, 14.50), (0.16, 14.06)]
        self.assertTrue(drv._edge_detour_acceptable(chair_corner_bypass, (0.23, 15.02), (0.16, 14.06), (0.16, 15.02)))
        # Wide cross-room joyrides stay rejected
        west_joyride = [(0.61, 19.20), (1.35, 19.17), (2.60, 18.16), (1.50, 17.90), (0.16, 17.78)]
        self.assertFalse(drv._edge_detour_acceptable(west_joyride, (0.61, 19.20), (0.16, 17.78), (0.16, 19.05)))
        wide_detour = [(0.56, 19.13), (1.89, 18.50), (0.16, 18.68)]
        self.assertFalse(drv._edge_detour_acceptable(wide_detour, (0.56, 19.13), (0.16, 18.68), (0.16, 19.05)))

    def test_edge_mode_rejoins_wall_without_long_post_recovery_lockout(self):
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
        sent_times = []
        moved = [False]

        def _mock_send_path(pts, yaw, has_yaw):
            sent_times.append(time.monotonic())
            if len(sent_times) >= 2:
                drv.reached_ev.set()

        orig_wait = drv.reached_ev.wait

        def _step_wait(timeout=0.35):
            if sent_times and not moved[0]:
                moved[0] = True
                drv.amcl_pose = [0.40, 17.80, -1.57]
            return orig_wait(timeout=timeout)

        drv._send_path_to_esp = _mock_send_path
        drv.reached_ev.wait = _step_wait
        st = drv.execute_path_goal(0.16, 16.50, -1.57, has_yaw=False, line_start=[0.16, 19.05], timeout_s=10.0)
        self.assertEqual(st, GoalStatus.STATUS_SUCCEEDED)
        self.assertEqual(len(sent_times), 2)
        self.assertLess(sent_times[1] - sent_times[0], 5.5)

    def test_wait_nav_done_extends_deadline_while_robot_makes_progress(self):
        runner = web_status.CleanMissionRunner.__new__(web_status.CleanMissionRunner)
        runner.cancel_ev = threading.Event()
        runner._motors_desired_on = False

        # Case 1: robot keeps advancing >= 0.20 m past short initial timeout -> succeeds
        polls = [0]

        def _moving_state(force=True):
            polls[0] += 1
            t = polls[0]
            return {
                "nav_state": "done:4" if t >= 5 else "running",
                "status": {"engaged": True, "wheel_drops": False, "amcl": [0.25 * t, 0.0, 0.0]},
            }

        runner.mgr = types.SimpleNamespace(get_live_state=_moving_state)
        st_ok = runner._wait_nav_done(timeout_s=0.45, goal_xy=(2.0, 0.0), max_progress_ext_s=3.0)
        self.assertEqual(st_ok, "done:4")

        # Case 2: stationary robot with fake monotonic clock hits timeout promptly without extension
        fake_t = [100.0]
        orig_mono = web_status.time.monotonic
        orig_sleep = web_status.time.sleep
        web_status.time.monotonic = lambda: fake_t[0]
        web_status.time.sleep = lambda dt: fake_t.__setitem__(0, fake_t[0] + dt)
        try:
            runner.mgr = types.SimpleNamespace(
                get_live_state=lambda force=True: {
                    "nav_state": "running",
                    "status": {"engaged": True, "wheel_drops": False, "amcl": [0.0, 0.0, 0.0]},
                }
            )
            st_to = runner._wait_nav_done(timeout_s=20.0, goal_xy=(2.0, 0.0), max_progress_ext_s=20.0)
            self.assertEqual(st_to, "timeout")
            self.assertLess(fake_t[0] - 100.0, 21.0)
        finally:
            web_status.time.monotonic = orig_mono
            web_status.time.sleep = orig_sleep

    def test_costmap_inflation_allows_tight_obstacle_hugging(self):
        params_path = os.path.join(APP_DIR, "nav2_params.yaml")
        with open(params_path, encoding="utf-8") as fh:
            txt = fh.read()
        inf_r = None
        cost_s = None
        for line in txt.splitlines():
            s = line.strip()
            if s.startswith("inflation_radius:"):
                inf_r = float(s.split(":", 1)[1].strip())
            elif s.startswith("cost_scaling_factor:"):
                cost_s = float(s.split(":", 1)[1].strip())
        self.assertIsNotNone(inf_r)
        self.assertIsNotNone(cost_s)
        self.assertLessEqual(inf_r, 0.20)
        self.assertGreaterEqual(cost_s, 20.0)
        self.assertIn("0.155", txt)

    def test_confirmed_bumper_cloud_publishes_single_point_without_cross_bloat(self):
        orig_pc = neato_driver.PointCloud2
        orig_pf = neato_driver.PointField
        published = []
        neato_driver.PointCloud2 = lambda: types.SimpleNamespace(
            header=types.SimpleNamespace(stamp=None, frame_id=""),
            height=0,
            width=0,
            fields=[],
            is_bigendian=False,
            point_step=0,
            row_step=0,
            is_dense=False,
            data=b"",
        )
        neato_driver.PointField = type("_PF", (), {"FLOAT32": 7, "__init__": lambda self, **k: self.__dict__.update(k)})
        drv = _make_driver()
        drv._bumper_hits = [(time.monotonic(), 1.0, 2.0)]
        drv._confirmed_obstacles = [(time.monotonic(), 3.0, 4.0)]
        drv.get_clock = lambda: types.SimpleNamespace(now=lambda: types.SimpleNamespace(to_msg=lambda: None))
        drv.pub_bumper_cloud = types.SimpleNamespace(publish=lambda msg: published.append(msg))
        try:
            drv._publish_bumper_cloud()
        finally:
            neato_driver.PointCloud2 = orig_pc
            neato_driver.PointField = orig_pf
        self.assertEqual(len(published), 1)
        self.assertEqual(published[0].width, 2)
        self.assertEqual(published[0].row_step, 24)

    def test_edge_rejoin_returns_to_wall_on_tangent_arc_without_wall_dive(self):
        drv = _make_driver()
        drv.amcl_pose = [0.40, 14.95, -1.57]
        drv._last_scan_ts = 0.0
        smap = {
            "h": 40,
            "w": 40,
            "res": 0.05,
            "ox": 0.0,
            "oy": 13.5,
            "free": np.ones((40, 40), dtype=bool),
            "dist_map": np.full((40, 40), 0.50, dtype=np.float32),
        }
        drv._get_live_plan_map = lambda s: smap
        drv._load_static_map = lambda: smap
        drv._path_blocked_by_scan = lambda pts, lookahead_m=1.25: (False, 0.0, 0)
        pts = neato_driver.NeatoDriver._build_stripe_line_path(drv, (0.163, 15.0), (0.163, 14.0))
        self.assertTrue(pts)
        self.assertLessEqual(pts[-1][0], 0.175, pts)

    def test_edge_escape_stays_compact_near_obstacles(self):
        drv = _make_driver()
        drv.last_ranges = [1.5] * 360
        drv.last_bump_event_mask = 2
        drv._front_corner_tight = lambda r=0.245: False
        neato_driver.NeatoDriver._escape_open_space(drv, prefer_back=False)
        moves = [s for s in drv._sent_lines if s.startswith("#MOVE ")]
        self.assertTrue(moves, drv._sent_lines)
        move_mm = abs(float(moves[0].split()[1]))
        self.assertLessEqual(move_mm, 120.0, moves)

    def test_mid_segment_close_front_obstacle_confirms_on_second_tap_and_detours(self):
        drv = _make_driver()
        drv.amcl_pose = [4.10, 19.24, math.pi]
        drv.last_bump_event_mask = 2
        drv.last_ranges = [1.5] * 360
        for dg in range(-18, 19):
            drv.last_ranges[dg % 360] = 0.25
        recorded = []
        planned = []
        striped = []
        drv._record_bumper_obstacle = lambda m, confirmed=False: recorded.append((m, confirmed))
        drv._build_stripe_line_path = lambda *a, **k: (striped.append(True) or [(4.10, 19.24), (3.57, 19.29)])
        drv._plan_with_recovery = lambda *a, **k: (planned.append(True) or [(4.10, 19.24), (4.00, 18.90), (3.57, 19.29)])

        st1, _, _ = drv._handle_bumper_tap(3.57, 19.29, math.pi, (4.31, 19.25), True, 1, False, lambda: False)
        self.assertIsNone(st1)
        self.assertEqual(len(drv._recent_tap_log), 1)
        self.assertFalse(any(c for _, c in recorded))
        striped.clear()

        st2, pts2, ideal2 = drv._handle_bumper_tap(3.57, 19.29, math.pi, (4.31, 19.25), True, 2, False, lambda: False)
        self.assertIsNone(st2)
        self.assertFalse(ideal2)
        self.assertTrue(any(c for _, c in recorded), recorded)
        self.assertTrue(planned, "Expected Nav2 detour after second close front tap")
        self.assertEqual(len(striped), 0)
        self.assertEqual(len(pts2), 3)

    def test_third_consecutive_collision_forces_nav2_detour_after_escape(self):
        drv = _make_driver()
        drv.amcl_pose = [4.10, 19.24, math.pi]
        drv.last_bump_event_mask = 2
        drv.last_ranges = [1.5] * 360
        for dg in range(-18, 19):
            drv.last_ranges[dg % 360] = 0.26
        escaped = []
        planned = []
        striped = []
        drv._escape_open_space = lambda prefer_back=True: escaped.append(prefer_back)
        drv._build_stripe_line_path = lambda *a, **k: (striped.append(True) or [(4.10, 19.24), (3.57, 19.29)])
        drv._plan_with_recovery = lambda *a, **k: (planned.append(True) or [(4.20, 19.24), (4.00, 18.85), (3.57, 19.29)])

        st, pts, ideal = drv._handle_bumper_tap(3.57, 19.29, math.pi, (4.31, 19.25), True, 3, False, lambda: False)
        self.assertIsNone(st)
        self.assertTrue(escaped)
        self.assertFalse(ideal)
        self.assertTrue(planned)
        self.assertEqual(len(striped), 0)
        self.assertEqual(len(pts), 3)

    def test_edge_detour_rejects_cross_room_joyride_when_start_is_upstream_of_segment(self):
        drv = _make_driver()
        egregious_joyride = [
            (0.584, 19.156),
            (1.581, 18.930),
            (2.064, 18.554),
            (1.747, 17.205),
            (0.150, 15.950),
        ]
        self.assertFalse(
            drv._edge_detour_acceptable(egregious_joyride, (0.584, 19.156), (0.163, 15.926), (0.163, 16.849))
        )
        # Valid tree bypass, chair bypass, and sofa wall rejoin stay accepted
        tree_corner_bypass = [(4.46, 16.58), (3.62, 17.50), (3.62, 18.50), (4.22, 19.29), (4.74, 19.29)]
        self.assertTrue(drv._edge_detour_acceptable(tree_corner_bypass, (4.46, 16.58), (4.74, 19.29), (4.74, 16.58)))
        chair_corner_bypass = [(0.23, 15.02), (0.80, 15.02), (1.20, 14.50), (0.16, 14.06)]
        self.assertTrue(drv._edge_detour_acceptable(chair_corner_bypass, (0.23, 15.02), (0.16, 14.06), (0.16, 15.02)))
        sofa_rejoin = [(0.37, 15.36), (0.50, 15.74), (1.48, 14.02)]
        self.assertTrue(drv._edge_detour_acceptable(sofa_rejoin, (0.37, 15.36), (1.48, 14.02), (0.37, 14.02)))

    def test_edge_rejoin_waits_until_robot_clears_obstacle_detour_start(self):
        drv = _make_driver()
        drv.amcl_pose = [0.60, 19.10, -1.57]
        drv._last_scan_ts = 0.0
        stripe_calls = [0]

        def _mock_stripe(ls, goal, **k):
            stripe_calls[0] += 1
            if stripe_calls[0] == 1:
                return []
            return [(0.60, 18.70), (0.16, 18.30), (0.16, 16.85)]

        drv._build_stripe_line_path = _mock_stripe
        drv._plan_with_recovery = lambda *a, **k: [(0.60, 19.10), (0.60, 18.40), (0.16, 16.85)]
        sent_times = []
        moved = [False]

        def _mock_send_path(pts, yaw, has_yaw):
            sent_times.append(time.monotonic())
            if len(sent_times) >= 2:
                drv.reached_ev.set()

        orig_wait = drv.reached_ev.wait

        def _step_wait(timeout=0.35):
            if sent_times and not moved[0] and (time.monotonic() - sent_times[0]) >= 4.2:
                moved[0] = True
                drv.amcl_pose = [0.60, 18.70, -1.57]  # moved 0.40 m past detour start
            return orig_wait(timeout=timeout)

        drv._send_path_to_esp = _mock_send_path
        drv.reached_ev.wait = _step_wait
        st = drv.execute_path_goal(0.16, 16.85, -1.57, has_yaw=False, line_start=[0.16, 19.05], timeout_s=10.0)
        self.assertEqual(st, GoalStatus.STATUS_SUCCEEDED)
        self.assertEqual(len(sent_times), 2)
        dt = sent_times[1] - sent_times[0]
        self.assertGreaterEqual(dt, 2.8, f"Rejoined too early before clearing obstacle ({dt:.2f}s)")
        self.assertLess(dt, 5.5, f"Should rejoin promptly after clearing >=0.20m / 3.0s ({dt:.2f}s)")

    def test_front_bumper_differential_places_outer_contact_and_scales_avoidance(self):
        drv = _make_driver()
        drv.amcl_pose = [0.0, 0.0, 0.0]

        pts_outer = drv._bumper_contact_points(12)
        self.assertEqual(len(pts_outer), 1)
        self.assertAlmostEqual(pts_outer[0][0], 0.155, places=3)
        self.assertAlmostEqual(pts_outer[0][1], -0.155, places=3)

        pts_single = drv._bumper_contact_points(4)
        self.assertEqual(len(pts_single), 1)
        self.assertAlmostEqual(pts_single[0][0], 0.175, places=3)
        self.assertAlmostEqual(pts_single[0][1], -0.125, places=3)

        pts_lag = drv._bumper_contact_points(6, lead_bit=4, diff_ms=60.0)
        self.assertEqual(len(pts_lag), 1)
        self.assertLess(pts_lag[0][1], -0.06)

        pts_center = drv._bumper_contact_points(6, lead_bit=0, diff_ms=0.0)
        self.assertEqual([round(p[1], 3) for p in pts_center], [-0.07, 0.0, 0.07])

        def _measure_reaction(mask, lead_bit=0, diff_ms=None):
            d = _make_driver()
            d.amcl_pose = [0.50, 0.50, 0.0]
            d.last_bump_event_mask = mask
            d.last_bump_lead_bit = lead_bit
            d.last_bump_diff_ms = diff_ms
            d._handle_bumper_tap(2.20, 0.50, 0.0, (0.50, 0.50), True, 1, False, lambda: False)
            mv = [abs(int(s.split()[1])) for s in d._sent_lines if s.startswith("#MOVE -")]
            rt = [abs(math.degrees(float(s.split()[1]))) for s in d._sent_lines if s.startswith("#ROTATE_REL")]
            headon = any("BUMPER_HEADON" in m for _, m in d._logger.msgs)
            return (mv[0] if mv else 0, rt[0] if rt else 0.0, headon)

        b_outer, r_outer, h_outer = _measure_reaction(12)
        b_single, r_single, h_single = _measure_reaction(4)
        b_lag60, r_lag60, h_lag60 = _measure_reaction(6, lead_bit=4, diff_ms=60.0)
        b_lag24, r_lag24, h_lag24 = _measure_reaction(6, lead_bit=4, diff_ms=24.0)
        b_center, _, h_center = _measure_reaction(6, lead_bit=0, diff_ms=0.0)

        self.assertFalse(h_outer)
        self.assertFalse(h_single)
        self.assertFalse(h_lag60)
        self.assertFalse(h_lag24)
        self.assertTrue(h_center)

        self.assertLess(b_outer, b_single)
        self.assertLess(b_single, b_lag60)
        self.assertLess(b_lag60, b_lag24)
        self.assertLess(b_lag24, b_center)

        self.assertLess(r_outer, r_single)
        self.assertLess(r_single, r_lag60)
        self.assertLess(r_lag60, r_lag24)

    def test_telemetry_tracks_front_bumper_lead_lag_differential(self):
        drv = _make_driver()
        drv.last_bump_lead_bit = 0
        drv.last_bump_diff_ms = None
        drv._lfront_onset_ts = 0.0
        drv._rfront_onset_ts = 0.0
        drv._front_clear_ts = 0.0
        drv._last_telem_ts = 0.0
        drv._last_reverse_ts = 0.0
        drv.motion_tracker = types.SimpleNamespace(record_telemetry=lambda *a, **k: None, record_event=lambda *a, **k: None)
        drv._update_amcl_from_tf = lambda: None
        drv.bumpers = {}
        drv.lds_hz = 5.0
        drv.ext_pwr = 0
        drv.vext_v = 0.0
        drv.raw_fuel_pct = 0.0
        drv.fuel_valid = False
        drv.fuel_pct = 0.0
        drv.vac_rpm = 0
        drv.brush_rpm = 0
        drv.wall_sensor_mm = -1.0
        drv.lds_wall_gap_mm = -1.0

        drv._dispatch_frame("#T 1 0.0 0.0 0.0 0.1 0.0 2 0 0 80.0 1 0")
        time.sleep(0.055)
        drv._dispatch_frame("#T 2 0.0 0.0 0.0 0.1 0.0 6 0 0 80.0 1 0")
        drv._dispatch_frame("#E BUMPER 6")

        self.assertEqual(drv.last_bump_lead_bit, 2)
        self.assertIsNotNone(drv.last_bump_diff_ms)
        self.assertGreaterEqual(drv.last_bump_diff_ms, 30.0)
        fb = drv._classify_front_bumper_differential(6)
        self.assertEqual(fb["kind"], "lead_lag_front")
        self.assertFalse(fb["is_center_frontal"])

    def test_edge_goal_follows_nav2_detour_to_original_waypoint_and_only_skips_when_unreachable(self):
        # 1) Wide bypass around Christmas tree to top-right corner is followed, NOT skipped
        drv = _make_driver()
        drv.amcl_pose = [4.46, 16.58, 1.57]
        drv._last_scan_ts = 0.0
        drv._build_stripe_line_path = lambda *a, **k: []
        tree_bypass = [(4.46, 16.58), (2.80, 17.50), (2.80, 19.00), (4.74, 19.29)]
        drv._plan_with_recovery = lambda *a, **k: tree_bypass
        sent = []

        def _send_and_reach(pts, yaw, has_yaw):
            sent.append(pts)
            drv.reached_ev.set()

        drv._send_path_to_esp = _send_and_reach
        st = drv.execute_path_goal(4.74, 19.29, 1.57, has_yaw=False, line_start=[4.74, 16.58], timeout_s=5.0)
        self.assertEqual(st, GoalStatus.STATUS_SUCCEEDED)
        self.assertEqual(sent[0], tree_bypass)

        # 2) Wide bypass around floor lamp to bottom-left corner is followed, NOT skipped
        drv2 = _make_driver()
        drv2.amcl_pose = [0.23, 15.02, -1.57]
        drv2._last_scan_ts = 0.0
        drv2._build_stripe_line_path = lambda *a, **k: []
        lamp_bypass = [(0.23, 15.02), (1.80, 15.02), (1.80, 14.06), (0.16, 14.06)]
        drv2._plan_with_recovery = lambda *a, **k: lamp_bypass
        sent2 = []

        def _send_and_reach2(pts, yaw, has_yaw):
            sent2.append(pts)
            drv2.reached_ev.set()

        drv2._send_path_to_esp = _send_and_reach2
        st2 = drv2.execute_path_goal(0.16, 14.06, -1.57, has_yaw=False, line_start=[0.16, 15.02], timeout_s=5.0)
        self.assertEqual(st2, GoalStatus.STATUS_SUCCEEDED)
        self.assertEqual(sent2[0], lamp_bypass)

        # 3) Only aborts when Nav2 genuinely finds no path on live map
        drv3 = _make_driver()
        drv3.amcl_pose = [0.23, 15.02, -1.57]
        drv3._build_stripe_line_path = lambda *a, **k: []
        drv3._plan_with_recovery = lambda *a, **k: []
        st3 = drv3.execute_path_goal(0.16, 14.06, -1.57, has_yaw=False, line_start=[0.16, 15.02], timeout_s=5.0)
        self.assertEqual(st3, GoalStatus.STATUS_ABORTED)

        # 4) Confirmed obstacle at consec_collisions == 3 escapes & follows Nav2 route when reachable
        drv4 = _make_driver()
        drv4.amcl_pose = [0.60, 18.30, -1.40]
        drv4.last_bump_event_mask = 2
        drv4._recent_tap_log = [(time.monotonic(), 0.71, 18.12, True), (time.monotonic(), 0.71, 18.12, True)]
        drv4._build_stripe_line_path = lambda *a, **k: []
        drv4._plan_with_recovery = lambda *a, **k: [(0.60, 18.30), (0.30, 18.40), (0.16, 17.78)]
        escaped = []
        drv4._escape_open_space = lambda prefer_back=True: escaped.append(prefer_back)
        st4, pts4, ideal4 = drv4._handle_bumper_tap(0.16, 17.78, -1.57, (0.16, 19.05), True, 3, False, lambda: False)
        self.assertIsNone(st4)
        self.assertTrue(escaped)
        self.assertFalse(ideal4)
        self.assertEqual(pts4[-1], (0.16, 17.78))

        # 5) Confirmed obstacle at consec_collisions == 3 aborts ONLY when no route exists
        drv4._plan_with_recovery = lambda *a, **k: []
        st5, _, _ = drv4._handle_bumper_tap(0.16, 17.78, -1.57, (0.16, 19.05), True, 3, False, lambda: False)
        self.assertEqual(st5, GoalStatus.STATUS_ABORTED)

    def test_edge_runner_retries_unblocked_waypoint_via_live_map_before_skipping(self):
        runner = web_status.CleanMissionRunner.__new__(web_status.CleanMissionRunner)
        wp = {"x": 4.74, "y": 19.29, "yaw": 1.57, "corner": "inside"}

        runner._edge_waypoints_blocked_by_live_env = lambda wps: False
        runner._waypoint_blocked_by_live_env = lambda wp, clearance_m=0.15: False
        self.assertTrue(runner._should_retry_edge_waypoint_via_live_map(wp, "done:6", "Too many recoveries during path"))
        self.assertTrue(runner._should_retry_edge_waypoint_via_live_map(wp, "timeout", ""))
        self.assertFalse(
            runner._should_retry_edge_waypoint_via_live_map(
                wp, "done:6", "ComputePathToPose found no path: target (4.74, 17.26) occupied on live map"
            )
        )
        self.assertFalse(
            runner._should_retry_edge_waypoint_via_live_map(
                wp, "done:6", "ComputePathToPose found no path to (4.74, 19.29) after recovery"
            )
        )
        self.assertFalse(runner._should_retry_edge_waypoint_via_live_map(wp, "done:6", "No recovery path after collision"))
        self.assertFalse(runner._should_retry_edge_waypoint_via_live_map(wp, "cancelled", ""))

        runner._edge_waypoints_blocked_by_live_env = lambda wps: True
        self.assertFalse(runner._should_retry_edge_waypoint_via_live_map(wp, "done:6", "Too many recoveries during path"))

    def test_edge_rejoin_does_not_interrupt_widening_nav2_detour(self):
        drv = _make_driver()
        drv.amcl_pose = [0.65, 19.20, -1.57]
        drv._last_scan_ts = 0.0
        widening = [(0.65, 19.20), (1.05, 19.19), (1.40, 19.17), (1.35, 18.40), (0.16, 17.78)]
        self.assertTrue(drv._detour_still_widening(widening, 0.65, 19.20, (0.16, 19.05), (0.16, 17.78)))
        # Once past the widest point and curving back toward the wall, rejoin is allowed
        self.assertFalse(drv._detour_still_widening(widening, 1.35, 18.40, (0.16, 19.05), (0.16, 17.78)))

        stripe_calls = [0]

        def _mock_stripe(ls, goal, **k):
            stripe_calls[0] += 1
            if stripe_calls[0] == 1:
                return []
            return [(0.65, 19.20), (0.16, 18.50), (0.16, 17.78)]

        drv._build_stripe_line_path = _mock_stripe
        drv._plan_with_recovery = lambda *a, **k: widening
        sent = []

        def _mock_send(pts, yaw, has_yaw):
            sent.append(pts)

        drv._send_path_to_esp = _mock_send
        t0 = [time.monotonic()]
        orig_wait = drv.reached_ev.wait

        def _step_wait(timeout=0.35):
            if (time.monotonic() - t0[0]) >= 6.8:
                drv.reached_ev.set()
            return orig_wait(timeout=timeout)

        drv.reached_ev.wait = _step_wait
        st = drv.execute_path_goal(0.16, 17.78, -1.57, has_yaw=False, line_start=[0.16, 19.05], timeout_s=10.0)
        self.assertEqual(st, GoalStatus.STATUS_SUCCEEDED)
        self.assertEqual(len(sent), 1)
        self.assertFalse(any("Rejoining ideal edge wall line" in m for _, m in drv._logger.msgs))

    def test_edge_rejoin_suppressed_after_rejoin_hits_obstacle(self):
        drv = _make_driver()
        drv.amcl_pose = [0.70, 19.00, -1.57]
        drv._last_scan_ts = 1.0
        stripe_calls = [0]

        def _mock_stripe(ls, goal, **k):
            stripe_calls[0] += 1
            if stripe_calls[0] == 1:
                return []
            return [(0.70, 18.50), (0.16, 18.10), (0.16, 16.50)]

        drv._build_stripe_line_path = _mock_stripe
        drv._plan_with_recovery = lambda *a, **k: [(0.70, 19.00), (0.70, 18.20), (0.16, 16.50)]
        drv._compute_global_path = lambda *a, **k: [(0.70, 18.50), (1.10, 18.30), (0.70, 17.70), (0.16, 16.50)]
        drv._path_blocked_by_scan = lambda pts, lookahead_m=1.1: (
            (True, 0.55, 8) if pts and pts[0][0] == 0.70 and len(pts) == 3 and pts[1][0] == 0.16 else (False, 0.0, 0)
        )
        sent = []

        def _mock_send(pts, yaw, has_yaw):
            sent.append(pts)
            # After rejoin fires (2nd path), bump scan_ts so proactive replan runs
            if len(sent) == 2:
                drv.amcl_pose = [0.70, 18.50, -1.57]
                drv._last_scan_ts = time.monotonic() + 1.0

        drv._send_path_to_esp = _mock_send
        # While near bump spot (0.70, 18.50), rejoin stays suppressed; once >=0.35m past curve apex, rejoin is allowed again
        t0 = [time.monotonic()]
        moved = [False]
        cleared_obs = [False]
        orig_wait = drv.reached_ev.wait

        def _step_wait(timeout=0.35):
            drv._last_telem_ts = time.monotonic()
            elapsed = time.monotonic() - t0[0]
            if len(sent) == 1 and not moved[0]:
                moved[0] = True
                drv.amcl_pose = [0.70, 18.60, -1.57]
            if len(sent) == 2 and elapsed >= 3.0:
                drv._last_scan_ts += 1.0
            if len(sent) == 3 and not cleared_obs[0] and elapsed >= 6.0:
                cleared_obs[0] = True
                drv.amcl_pose = [0.70, 17.70, -1.57]
            if len(sent) >= 4 and elapsed >= 8.0:
                drv.reached_ev.set()
            return orig_wait(timeout=timeout)

        drv.reached_ev.wait = _step_wait
        st = drv.execute_path_goal(0.16, 16.50, -1.57, has_yaw=False, line_start=[0.16, 19.05], timeout_s=15.0)
        self.assertEqual(st, GoalStatus.STATUS_SUCCEEDED)
        rejoin_logs = [m for _, m in drv._logger.msgs if "Rejoining ideal edge wall line" in m]
        suppress_logs = [m for _, m in drv._logger.msgs if "[EDGE_REJOIN_SUPPRESS]" in m]
        self.assertGreaterEqual(len(rejoin_logs), 2, f"Expected rejoin suppressed near obstacle then re-enabled past 0.35m: {rejoin_logs}")
        self.assertTrue(suppress_logs, drv._logger.msgs)

    def test_edge_rejoin_requires_footprint_clearance_on_live_map(self):
        drv = _make_driver()
        drv.amcl_pose = [0.60, 19.00, -1.57]
        drv._last_scan_ts = 0.0
        drv._path_blocked_by_scan = lambda pts, lookahead_m=1.4: (False, 0.0, 0)

        narrow_map = {
            "h": 60,
            "w": 60,
            "res": 0.05,
            "ox": 0.0,
            "oy": 16.5,
            "free": np.ones((60, 60), dtype=bool),
            "dist_map": np.full((60, 60), 0.15, dtype=np.float32),
        }
        drv._get_live_plan_map = lambda s: narrow_map
        drv._load_static_map = lambda: narrow_map
        self.assertEqual(
            neato_driver.NeatoDriver._build_stripe_line_path(drv, (0.16, 19.05), (0.16, 17.78), min_wall_d=0.19),
            [],
        )
        # Static wall at 0.15m IS permitted when checking only live_obs_clearance_m=0.18
        drv._env_added_mask = np.zeros((60, 60), dtype=bool)
        pts_static_ok = neato_driver.NeatoDriver._build_stripe_line_path(
            drv, (0.16, 19.05), (0.16, 17.78), live_obs_clearance_m=0.18
        )
        self.assertTrue(pts_static_ok)
        # Newly added live obstacle near the rejoin path IS rejected
        live_added = np.zeros((60, 60), dtype=bool)
        obs_col = int(round((0.16 - 0.0) / 0.05))
        obs_row = int(round(59 - (18.40 - 16.5) / 0.05))
        live_added[obs_row, obs_col] = True
        drv._env_added_mask = live_added
        self.assertEqual(
            neato_driver.NeatoDriver._build_stripe_line_path(
                drv, (0.16, 19.05), (0.16, 17.78), live_obs_clearance_m=0.18
            ),
            [],
        )

        open_map = {**narrow_map, "dist_map": np.full((60, 60), 0.25, dtype=np.float32)}
        drv._env_added_mask = np.zeros((60, 60), dtype=bool)
        drv._get_live_plan_map = lambda s: open_map
        drv._load_static_map = lambda: open_map
        pts_ok = neato_driver.NeatoDriver._build_stripe_line_path(drv, (0.16, 19.05), (0.16, 17.78), min_wall_d=0.19)
        self.assertTrue(pts_ok)

    def test_proactive_replan_never_skips_while_live_map_route_exists(self):
        drv = _make_driver()
        drv.amcl_pose = [4.00, 18.00, 0.0]
        drv._last_scan_ts = time.monotonic() + 1.0
        drv._last_telem_ts = time.monotonic()
        drv._build_stripe_line_path = lambda *a, **k: []
        drv._point_live_clearance = lambda x, y: (0.40, False)

        # 6 reroutes alternating headings MUST continue cleanly while Nav2 finds a route
        east_path = [(4.00, 18.00), (4.35, 18.05), (4.65, 17.80), (4.74, 17.26)]
        west_path = [(4.00, 18.00), (3.65, 17.95), (3.55, 17.50), (4.74, 17.26)]
        drv._plan_with_recovery = lambda *a, **k: east_path
        plan_calls = [0]

        def _mock_compute(*a, **k):
            plan_calls[0] += 1
            return west_path if (plan_calls[0] % 2 == 1) else east_path

        drv._compute_global_path = _mock_compute
        drv._path_blocked_by_scan = lambda pts, lookahead_m=1.1: (
            (True, 0.45, 8) if lookahead_m < 1.0 else (False, 0.0, 0)
        )
        sent = []
        drv._send_path_to_esp = lambda pts, yaw, has_yaw: sent.append(pts)
        orig_wait = drv.reached_ev.wait

        def _step_wait(timeout=0.35):
            drv._last_telem_ts = time.monotonic()
            drv._last_scan_ts = time.monotonic() + 1.0
            if plan_calls[0] >= 6:
                drv.reached_ev.set()
            return orig_wait(timeout=0.05)

        drv.reached_ev.wait = _step_wait
        st = drv.execute_path_goal(4.74, 17.26, 0.0, has_yaw=False, line_start=[4.68, 16.50], timeout_s=45.0)
        self.assertEqual(st, GoalStatus.STATUS_SUCCEEDED)
        self.assertGreaterEqual(plan_calls[0], 6)

        # Now mark target occupied on live map -> aborts cleanly
        plan_calls[0] = 0
        drv.reached_ev.clear()
        drv._point_live_clearance = lambda x, y: (0.05, True)
        drv._compute_global_path = lambda *a, **k: east_path
        st_occ = drv.execute_path_goal(4.74, 17.26, 0.0, has_yaw=False, line_start=[4.68, 16.50], timeout_s=10.0)
        self.assertEqual(st_occ, GoalStatus.STATUS_ABORTED)
        self.assertIn("occupied on live map", drv.last_error.lower())

        # Open target again, but Nav2 returns [] after recovery -> aborts cleanly
        plan_calls[0] = 0
        drv.reached_ev.clear()
        drv._point_live_clearance = lambda x, y: (0.40, False)
        drv._compute_global_path = lambda *a, **k: []
        drv._plan_with_recovery = lambda *a, **k: east_path
        drv._plan_with_recovery_orig = None
        first_p = [True]

        def _plan_once(*a, **k):
            if first_p[0]:
                first_p[0] = False
                return east_path
            return []

        drv._plan_with_recovery = _plan_once
        st_no = drv.execute_path_goal(4.74, 17.26, 0.0, has_yaw=False, line_start=[4.68, 16.50], timeout_s=10.0)
        self.assertEqual(st_no, GoalStatus.STATUS_ABORTED)
        self.assertIn("no path", drv.last_error.lower())

    def test_plan_with_recovery_nudges_blocked_goal_without_backing_up_when_robot_is_clear(self):
        drv = _make_driver()
        drv.amcl_pose = [3.80, 17.50, 0.0]
        drv.last_ranges = [2.0] * 360
        drv.last_bump_event_mask = 0
        drv._last_chamfer_err = 0.03
        drv._point_live_clearance = lambda x, y: (0.45, False) if math.hypot(x - 3.80, y - 17.50) < 0.1 else (0.05, True)
        escaped = []
        moved = []
        drv._escape_open_space = lambda *a, **k: (escaped.append(1), True)[1]
        drv._spin_relocalize = lambda *a, **k: escaped.append(2)
        drv._send_line = lambda line: moved.append(line)
        drv._clear_costmaps = lambda *a, **k: None
        drv._wait_fresh_scan = lambda *a, **k: None
        drv._auto_relocalize_if_drifted = lambda *a, **k: {"reseeded": False}

        def _mock_compute(gx, gy, gyaw=0.0):
            # Original goal (4.74, 17.26) fails; nudged goal succeeds
            if math.hypot(gx - 4.74, gy - 17.26) < 0.05:
                return []
            return [(3.80, 17.50), (4.54, 17.26)]

        drv._compute_global_path = _mock_compute
        pts = neato_driver.NeatoDriver._plan_with_recovery(drv, 4.74, 17.26, 0.0, allow_goal_nudge=True)
        self.assertTrue(pts)
        self.assertEqual(escaped, [], f"Should nudge without escaping/spinning when robot is clear: {escaped}")
        self.assertFalse(any(m.startswith("#MOVE -") for m in moved), moved)

    def test_stationary_pose_fix_blocks_wheel_drop_and_rejects_huge_tier2_jump(self):
        drv = _make_driver()
        drv._stationary_fix_active = False
        drv.last_ranges = [1.0] * 360
        drv._last_wait_scan_fresh = True
        drv._wait_fresh_scan = lambda *a, **k: None
        drv._load_static_map = lambda: {"h": 10, "w": 10}
        drv._update_live_env_from_scan = lambda *a, **k: False

        # 1) Aborts on wheel_drops or snag_ev
        drv.wheel_drops = True
        res_wd = neato_driver.NeatoDriver._stationary_pose_fix(drv, label="post_turn")
        self.assertFalse(res_wd["ok"])
        drv.wheel_drops = False
        drv.snag_ev.set()
        res_snag = neato_driver.NeatoDriver._stationary_pose_fix(drv, label="post_turn")
        self.assertFalse(res_snag["ok"])
        drv.snag_ev.clear()

        # 2) Rejects bogus 1.085m / -71deg tier=2 jump
        drv._chamfer_track_step = lambda *a, **k: {
            "ok": True,
            "accept": True,
            "tier": 2,
            "dpos": 1.085,
            "dyaw_deg": -71.0,
            "cur_err": 0.184,
            "best_err": 0.091,
            "best_x": 2.21,
            "best_y": 15.46,
            "best_yaw": -0.21,
        }
        applied = []
        drv._set_map_pose = lambda *a, **k: applied.append(a)
        res_jmp = neato_driver.NeatoDriver._stationary_pose_fix(drv, label="post_turn")
        self.assertFalse(res_jmp["ok"])
        self.assertEqual(res_jmp["reason"], "excessive_tier2_jump")
        self.assertEqual(applied, [])

    def test_live_env_catches_up_skipped_nav2_map_sync(self):
        import tempfile, shutil
        from PIL import Image
        tmp = tempfile.mkdtemp(prefix="neato_env_catchup_")
        try:
            drv = _make_driver()
            drv._env_lock = threading.Lock()
            drv._env_log_odds = None
            drv._env_structural_mask = None
            drv._env_occ_structural = None
            drv._env_wall_unk = None
            drv._env_wall_clearable = None
            drv._env_interior_clearable = None
            drv._env_added_mask = None
            drv._env_cleared_mask = None
            drv._live_env_version = 0
            drv._live_env_added_cells = 0
            drv._live_env_cleared_cells = 0
            drv.map_pgm_path = os.path.join(tmp, "map.pgm")
            h, w = 40, 40
            arr = np.full((h, w), 254, dtype=np.uint8)
            arr[0, :] = 0
            arr[-1, :] = 0
            arr[:, 0] = 0
            arr[:, -1] = 0
            Image.fromarray(arr, mode="L").save(drv.map_pgm_path)
            with open(os.path.join(tmp, "map.yaml"), "w", encoding="utf-8") as yf:
                yf.write("image: map.pgm\nresolution: 0.05\norigin: [0.0, 0.0, 0.0]\n")
            occ = arr < 100
            free = arr >= 230
            smap = {
                "arr": arr,
                "pgm_path": drv.map_pgm_path,
                "occ": occ,
                "free": free,
                "dist_map": neato_driver.NeatoDriver._compute_dist_map(occ, 0.05),
                "res": 0.05,
                "ox": 0.0,
                "oy": 0.0,
                "h": h,
                "w": w,
            }
            synced = []
            drv._sync_nav2_live_map_async = lambda p, force=False: synced.append((p, force))
            drv.nav_state = "navigating"
            drv._nav2_live_map_ver = 0
            sc = [float("inf")] * 360
            for dg in range(10, 45):
                sc[dg] = 0.70
            # First save inside 15s Nav2 sync cooldown skips sync
            drv._env_last_save_ts = time.monotonic() - 20.0
            drv._env_last_nav2_sync_ts = time.monotonic()
            for _ in range(3):
                drv._update_live_env_from_scan(smap, sc, 0.50, 0.50, 0.0, force_save=False)
            self.assertGreater(drv._live_env_version, 0)
            self.assertEqual(len(synced), 0, f"Expected initial sync skipped inside 15s cooldown: {synced}")

            # Once >=15s elapses, even a scan with diff_n < 6 catches up the skipped Nav2 map sync
            drv._env_last_nav2_sync_ts = time.monotonic() - 16.0
            drv._env_last_save_ts = time.monotonic()
            res = drv._update_live_env_from_scan(smap, sc, 0.50, 0.50, 0.0, force_save=False)
            self.assertFalse(res)
            self.assertEqual(len(synced), 1, f"Expected catch-up sync when diff_n < 6: {synced}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_proactive_replan_resets_reversals_after_progress_on_transit_goal(self):
        drv = _make_driver()
        drv.motion_profile = "transit"
        drv.amcl_pose = [2.00, 15.00, -1.57]
        drv._last_scan_ts = time.monotonic() + 1.0
        drv._last_telem_ts = time.monotonic()
        drv._build_stripe_line_path = lambda *a, **k: []

        init_path = [(2.00, 15.00), (2.00, 14.50), (0.48, 0.00)]
        drv._plan_with_recovery = lambda *a, **k: init_path
        calls = [0]

        def _mock_compute(*a, **k):
            calls[0] += 1
            if calls[0] == 1:
                # Reversal 1 (+y) after moving >=0.25m closer to dock (y: 15 -> 14)
                drv.amcl_pose = [2.00, 14.00, -1.57]
                return [(2.00, 14.00), (2.00, 14.55), (0.48, 0.00)]
            if calls[0] == 2:
                # Reversal 2 (-y) after moving >=0.25m closer again (y: 14 -> 13)
                drv.amcl_pose = [2.00, 13.00, 1.57]
                return [(2.00, 13.00), (2.00, 12.40), (0.48, 0.00)]
            return [(2.00, 13.00), (2.00, 12.20), (0.48, 0.00)]

        drv._compute_global_path = _mock_compute
        drv._path_blocked_by_scan = lambda pts, lookahead_m=1.65: (
            (True, 0.45, 8) if lookahead_m > 1.2 and calls[0] < 2 else (False, 0.0, 0)
        )
        sent = []
        drv._send_path_to_esp = lambda pts, yaw, has_yaw: sent.append(pts)
        orig_wait = drv.reached_ev.wait

        def _step_wait(timeout=0.35):
            drv._last_telem_ts = time.monotonic()
            drv._last_scan_ts = time.monotonic() + 1.0
            if calls[0] >= 2:
                drv.reached_ev.set()
            return orig_wait(timeout=0.05)

        drv.reached_ev.wait = _step_wait
        st = drv.execute_path_goal(0.48, 0.00, 0.0, has_yaw=True, timeout_s=20.0)
        self.assertEqual(st, GoalStatus.STATUS_SUCCEEDED, drv.last_error)
        self.assertFalse(any("[PROACTIVE_OSCILLATION]" in m for _, m in drv._logger.msgs))

    def test_wait_nav_done_cancels_active_goal_on_timeout(self):
        runner = web_status.CleanMissionRunner.__new__(web_status.CleanMissionRunner)
        runner.cancel_ev = threading.Event()
        runner._motors_desired_on = False
        cancels = []
        fake_t = [50.0]
        orig_mono = web_status.time.monotonic
        orig_sleep = web_status.time.sleep
        web_status.time.monotonic = lambda: fake_t[0]
        web_status.time.sleep = lambda dt: fake_t.__setitem__(0, fake_t[0] + dt)
        try:
            runner.mgr = types.SimpleNamespace(
                get_live_state=lambda force=True: {
                    "nav_state": "running",
                    "status": {"engaged": True, "wheel_drops": False, "amcl": [0.0, 0.0, 0.0]},
                },
                cancel_nav=lambda: cancels.append(1),
            )
            st = runner._wait_nav_done(timeout_s=5.0, goal_xy=(2.0, 0.0), max_progress_ext_s=5.0)
            self.assertEqual(st, "timeout")
            self.assertEqual(len(cancels), 1)
        finally:
            web_status.time.monotonic = orig_mono
            web_status.time.sleep = orig_sleep

    def test_plan_with_recovery_exits_promptly_when_cancelled(self):
        drv = _make_driver()
        drv.goal_cancel_ev.set()
        called = []
        drv._compute_global_path = lambda *a, **k: []
        drv._clear_costmaps = lambda *a, **k: called.append("clear")
        drv._wait_fresh_scan = lambda *a, **k: called.append("wait")
        drv._escape_open_space = lambda *a, **k: called.append("escape")
        drv._spin_relocalize = lambda *a, **k: called.append("spin")
        res = neato_driver.NeatoDriver._plan_with_recovery(drv, 1.0, 2.0, 0.0, allow_goal_nudge=True)
        self.assertEqual(res, [])
        self.assertEqual(called, [])


if __name__ == "__main__":
    unittest.main()
