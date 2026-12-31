#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Async ROS 2 Jazzy bridge connecting Neato's ESP32 onboard smooth controller to Nav2."""

import argparse
import math
import os
import queue
import threading

from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from nav2_msgs.srv import ClearEntireCostmap, LoadMap
from nav_msgs.msg import OccupancyGrid, Odometry
import rclpy
from rclpy.action import ActionClient, ActionServer
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import LaserScan, PointCloud2, PointField
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformBroadcaster, TransformListener

from diagnostics import MotionQualityTracker
from driver.bumper_recovery import BumperRecoveryMixin
from driver.bumper_sensors import BumperSensorsMixin
from driver.bumper_tap_actions import BumperTapActionsMixin
from driver.chamfer_match import ChamferMatchMixin
from driver.chamfer_tiers import ChamferTiersMixin
from driver.corner_rotate import CornerRotateMixin
from driver.dock_controller import DockControllerMixin
from driver.driver_services import DriverServicesMixin
from driver.esp_transport import EspTransportMixin
from driver.frame_parser import FrameParserMixin
from driver.geom_utils import (
    BATT_EMPTY_RAW_PCT,
    BATT_FULL_RAW_PCT,
    calibrate_battery_pct,
    quat_to_yaw,
    wrap_angle,
    yaw_to_quat,
)
from driver.internal_http import InternalHttpMixin
from driver.live_env_scan import LiveEnvScanMixin
from driver.live_env_store import LiveEnvStoreMixin
from driver.localization import LocalizationMixin
from driver.mapping_controller import MappingControllerMixin
from driver.motion_primitives import MotionPrimitivesMixin
from driver.odometry_tf import OdometryTfMixin
from driver.path_events import PathEventsMixin
from driver.path_follower import PathFollowerMixin
from driver.remap_2cm_builder import Remap2cmBuilder
from driver.robot_backend import create_robot_backend
from driver.stripe_path import StripePathMixin
from driver.stripe_rejoin import StripeRejoinMixin
from kinematics_calibrator import load_kinematics

__all__ = [
    "BATT_EMPTY_RAW_PCT",
    "BATT_FULL_RAW_PCT",
    "VacRaDriver",
    "PointCloud2",
    "PointField",
    "calibrate_battery_pct",
    "main",
    "quat_to_yaw",
    "wrap_angle",
    "yaw_to_quat",
]


class VacRaDriver(
    EspTransportMixin,
    FrameParserMixin,
    OdometryTfMixin,
    MotionPrimitivesMixin,
    CornerRotateMixin,
    MappingControllerMixin,
    InternalHttpMixin,
    StripePathMixin,
    StripeRejoinMixin,
    BumperSensorsMixin,
    LiveEnvStoreMixin,
    LiveEnvScanMixin,
    ChamferMatchMixin,
    ChamferTiersMixin,
    LocalizationMixin,
    BumperRecoveryMixin,
    BumperTapActionsMixin,
    PathEventsMixin,
    PathFollowerMixin,
    DriverServicesMixin,
    DockControllerMixin,
    Node,
):
    def __init__(self, mode: str = "nav", parallel_slam: bool = False):
        super().__init__("vacra_driver")
        self.mode = mode
        self.parallel_slam = bool(parallel_slam)
        self._init_params()
        self._init_ros_interfaces()
        self._init_telemetry_state()
        self._init_event_state()
        self._init_localization_state()
        self._init_threads()
        self.get_logger().info(f"Vac'Ra async driver ready. Target ESP32 bridge {self.robot_host}:{self.robot_port}")

    def _init_backend_params(self):
        self.robot_backend_name = os.environ.get("NEATO_ROBOT_BACKEND", "esp32_bridge").strip().lower() or "esp32_bridge"
        self.backend = create_robot_backend(self, self.robot_backend_name)
        def_caps = {"gen": 3, "proto": 1, "tap": False, "accel": True, "analog": True, "wall": True, "side_brush": False, "roam": False}
        self.bridge_caps = self.backend.capabilities() if self.backend.uses_nav2_controller else def_caps
        self.side_brush_on = False

    @staticmethod
    def _env_clamped_float(name: str, default: float, lo: float, hi: float) -> float:
        raw = os.environ.get(name, "").strip()
        try:
            fv = float(raw) if raw else float(default)
        except (ValueError, OverflowError):
            fv = float(default)
        if not math.isfinite(fv):
            fv = float(default)
        return max(lo, min(hi, fv))

    @staticmethod
    def _env_port(name: str, default: int) -> int:
        try:
            port = int(os.environ.get(name, "").strip() or str(default))
        except (ValueError, TypeError):
            return default
        return port if 1 <= port <= 65535 else default

    def _init_params(self):
        self.robot_host = os.environ.get("NEATO_HOST", "neato-vacuum.local").strip() or "neato-vacuum.local"
        self.robot_port = self._env_port("NEATO_PORT", 9100)
        self.driver_port = self._env_port("NEATO_DRIVER_PORT", 8098)
        self.sup_token = os.environ.get("SUPERVISOR_TOKEN", "")
        self.bridge_switch_entity = str(os.environ.get("NEATO_BRIDGE_SWITCH", "")).strip()
        self.max_linear_vel = self._env_clamped_float("NEATO_MAX_LIN", 0.22, 0.05, 1.00)
        self.edge_linear_vel = self._env_clamped_float("NEATO_EDGE_LIN", 0.12, 0.03, 0.50)
        self.max_angular_vel = self._env_clamped_float("NEATO_MAX_ANG", 0.75, 0.20, 3.00)
        self.lds_min_range_m = self._env_clamped_float("NEATO_LDS_MIN_RANGE_M", 0.16, 0.05, 1.00)
        self.lds_max_range_m = max(
            self._env_clamped_float("NEATO_LDS_MAX_RANGE_M", 5.05, 1.00, 30.0),
            min(30.0, self.lds_min_range_m + 0.5),
        )
        self.terrain_tilt_thresh_deg = self._env_clamped_float("NEATO_TERRAIN_TILT_DEG", 3.5, 2.0, 12.0)
        self.cliff_sensor_mm = self._env_clamped_float("NEATO_CLIFF_THRESH_MM", 80.0, 30.0, 300.0)
        self.suction_preset = os.environ.get("NEATO_SUCTION_PRESET", "normal").strip().lower() or "normal"
        self.side_brush_enabled = os.environ.get("NEATO_SIDE_BRUSH_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")
        self._init_backend_params()
        self.dock_wall_target = self._env_clamped_float("NEATO_DOCK_WALL_TARGET_M", 0.0, 0.0, 5.0)
        self.dock_wall_yaw_ref = self._env_clamped_float("NEATO_DOCK_WALL_YAW_REF", 0.0, -3.1416, 3.1416)
        self.dock_wall_side = str(os.environ.get("NEATO_DOCK_WALL_SIDE", "")).strip().lower()
        self.dock_rear_angle_deg = self._env_clamped_float("NEATO_DOCK_REAR_ANGLE_DEG", 180.0, -360.0, 360.0)
        self.dock_pose = None
        self.dock_staging_x = self._env_clamped_float("NEATO_DOCK_STAGING_X", 0.48, -10.0, 10.0)
        self.dock_staging_y = self._env_clamped_float("NEATO_DOCK_STAGING_Y", 0.0, -10.0, 10.0)
        self.dock_staging_yaw = self._env_clamped_float("NEATO_DOCK_STAGING_YAW", 0.0, -3.1416, 3.1416)
        self._apply_saved_dock_calibration()

    def _apply_saved_dock_wall_side(self, cal: dict):
        if not getattr(self, "dock_wall_side", "") and cal.get("dock_wall_side"):
            self.dock_wall_side = str(cal["dock_wall_side"]).strip().lower()

    def _apply_saved_dock_wall_target(self, cal: dict):
        if self.dock_wall_target > 0.0:
            return
        self._apply_saved_dock_wall_side(cal)
        wt = float(cal.get("dock_wall_target_m", 0.0))
        wy = float(cal.get("dock_wall_yaw_ref_rad", self.dock_wall_yaw_ref))
        if math.isfinite(wt) and wt > 0.0 and math.isfinite(wy):
            self.dock_wall_target, self.dock_wall_yaw_ref = wt, wy

    def _apply_saved_dock_wall(self, cal: dict):
        try:
            rear = float(cal.get("dock_rear_angle_deg", self.dock_rear_angle_deg))
            if math.isclose(self.dock_rear_angle_deg, 180.0, abs_tol=1e-6) and math.isfinite(rear):
                self.dock_rear_angle_deg = rear
            self._apply_saved_dock_wall_target(cal)
        except (TypeError, ValueError):
            pass

    @staticmethod
    def _finite_pose3(vals: list):
        return vals if all(math.isfinite(v) for v in vals) else None

    @staticmethod
    def _parse_dock_pose3(dp):
        if not isinstance(dp, (list, tuple)) or len(dp) < 3:
            return None
        try:
            vals = [float(dp[0]), float(dp[1]), float(dp[2])]
        except (TypeError, ValueError):
            return None
        return VacRaDriver._finite_pose3(vals)

    def _apply_saved_dock_pose(self, cal: dict):
        vals = self._parse_dock_pose3(cal.get("dock_pose"))
        if vals is not None:
            self.dock_pose = vals

    def _apply_saved_dock_staging(self, cal: dict):
        self._apply_saved_dock_pose(cal)
        if (self.dock_staging_x, self.dock_staging_y, self.dock_staging_yaw) != (0.48, 0.0, 0.0):
            return
        try:
            sx = float(cal.get("dock_staging_x", 0.48))
            sy = float(cal.get("dock_staging_y", 0.0))
            syaw = float(cal.get("dock_staging_yaw", 0.0))
            if all(math.isfinite(v) for v in (sx, sy, syaw)):
                self.dock_staging_x, self.dock_staging_y, self.dock_staging_yaw = sx, sy, syaw
        except (TypeError, ValueError):
            pass

    def _apply_saved_dock_calibration(self, cal_path: str = None):
        from driver.map_persistence import load_dock_calibration
        from web.paths import active_paths
        path = cal_path or active_paths()["dock_cal_json"]
        cal = load_dock_calibration(path)
        if cal:
            self._apply_saved_dock_wall(cal)
            self._apply_saved_dock_staging(cal)

    def _transport_connected(self) -> bool:
        be = getattr(self, "backend", None)
        if be is not None:
            return bool(be.is_connected())
        return bool(self.engaged and self.auto_mode and self.sock)

    def _init_ros2_battery_sub(self):
        try:
            from sensor_msgs.msg import BatteryState
            topic = os.environ.get("NEATO_ROS2_BATTERY_TOPIC", "/battery_state")
            self.sub_ext_battery = self.create_subscription(BatteryState, topic, self.backend.ingest_external_battery, 10, callback_group=self.cb_group)
        except Exception:
            self.sub_ext_battery = None

    def _init_follow_path_client(self):
        try:
            from nav2_msgs.action import FollowPath
            self.follow_path_client = ActionClient(self, FollowPath, "follow_path", callback_group=self.cb_group)
        except Exception:
            self.follow_path_client = None

    @staticmethod
    def _ext_scan_qos():
        try:
            from rclpy.qos import qos_profile_sensor_data
            return qos_profile_sensor_data
        except Exception:
            return 10

    def _init_cmd_vel_iface(self):
        if getattr(self, "backend", None) and self.backend.uses_nav2_controller:
            self.pub_cmd_vel = self.create_publisher(Twist, os.environ.get("NEATO_ROS2_CMD_VEL_TOPIC", "/cmd_vel"), 10)
            self.sub_ext_odom = self.create_subscription(Odometry, os.environ.get("NEATO_ROS2_ODOM_TOPIC", "/odom_raw"), self.backend.ingest_external_odom, 10, callback_group=self.cb_group)
            self.sub_ext_scan = self.create_subscription(LaserScan, os.environ.get("NEATO_ROS2_SCAN_TOPIC", "/scan_raw"), self.backend.ingest_external_scan, self._ext_scan_qos(), callback_group=self.cb_group)
            self._init_ros2_battery_sub()
            from driver.robot_backend_ros2 import init_ros2_aux_interfaces
            init_ros2_aux_interfaces(self, self.backend)
            self.bridge_caps = self.backend.capabilities()
            self._init_follow_path_client()
            return
        self.pub_cmd_vel = None
        self.follow_path_client = None
        self.sub_cmd_vel = self.create_subscription(Twist, "/cmd_vel", self.on_cmd_vel, 10, callback_group=self.cb_group)

    def _init_ros_interfaces(self):
        self.pub_scan = self.create_publisher(LaserScan, "/scan", 10)
        self.pub_scan_tilt_clear = self.create_publisher(LaserScan, "/scan_tilt_clear", 10)
        self.pub_bumper_cloud = self.create_publisher(PointCloud2, "/bumper_obstacles", 10)
        self._bumper_hits = []
        self._bumper_lock = threading.Lock()
        self.pub_odom = self.create_publisher(Odometry, "/odom", 10)
        self.pub_status = self.create_publisher(String, "/neato/status", 10)
        self.pub_init_pose = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.cb_group = ReentrantCallbackGroup()
        self._init_cmd_vel_iface()
        self.sub_goal_cmd = self.create_subscription(String, "/neato/goal_cmd", self.on_goal_cmd, 10, callback_group=self.cb_group)
        self.sub_goal_pose = self.create_subscription(PoseStamped, "/goal_pose", self.on_ros_goal_pose, 10, callback_group=self.cb_group)
        if self.parallel_slam:
            from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
            from tf2_msgs.msg import TFMessage
            slam_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
            self.sub_map = self.create_subscription(OccupancyGrid, "/slam_map", self.on_map, slam_qos, callback_group=self.cb_group)
            self.pub_slam_tf = self.create_publisher(TFMessage, "/slam_tf", 100)
        else:
            self.sub_map = self.create_subscription(OccupancyGrid, "/map", self.on_map, 10, callback_group=self.cb_group)
            self.pub_slam_tf = None
        self.plan_client = ActionClient(self, ComputePathToPose, "compute_path_to_pose", callback_group=self.cb_group)
        self.cli_clear_global = self.create_client(ClearEntireCostmap, "/global_costmap/clear_entirely_global_costmap", callback_group=self.cb_group)
        self.cli_load_mask = self.create_client(LoadMap, "/filter_mask_server/load_map", callback_group=self.cb_group)
        self.cli_load_map = self.create_client(LoadMap, "/map_server/load_map", callback_group=self.cb_group)
        self.cli_slam_state = self.create_client(GetState, "/slam_toolbox/get_state", callback_group=self.cb_group)
        self.nav_action_server = None
        if self.mode == "nav":
            self.nav_action_server = ActionServer(
                self, NavigateToPose, "navigate_to_pose",
                execute_callback=self.execute_navigate_to_pose,
                goal_callback=self.goal_nav_cb,
                cancel_callback=self.cancel_nav_cb,
                callback_group=self.cb_group,
            )
            self.get_logger().info("NavigateToPose action server ready")
        for path, cb in (
            ("/neato/engage", self.srv_engage), ("/neato/disengage", self.srv_disengage),
            ("/neato/undock", self.srv_undock), ("/neato/dock", self.srv_dock),
            ("/neato/stop", self.srv_stop), ("/neato/vacuum_on", self.srv_vacuum_on),
            ("/neato/vacuum_off", self.srv_vacuum_off), ("/neato/brush_on", self.srv_brush_on),
            ("/neato/brush_off", self.srv_brush_off),
            ("/neato/side_brush_on", self.srv_side_brush_on),
            ("/neato/side_brush_off", self.srv_side_brush_off),
        ):
            self.create_service(Trigger, path, cb, callback_group=self.cb_group)

    def _init_telemetry_state(self):
        self.tx_lock, self.ctrl_lock, self.goal_lock = threading.Lock(), threading.Lock(), threading.Lock()
        self.sock = self.rx_thread = None
        self.rx_stop_ev = threading.Event()
        self.handshake_q = queue.Queue(maxsize=64)
        self.engaged = self.auto_mode = self.passive_mapping = False
        self.motion_profile, self.busy_maneuver, self._edge_hold_next_m, self.last_error = "transit", None, 0.0, ""
        self.odom_x = self.odom_y = self.odom_th = self.vx = self.vth = 0.0
        self.amcl_pose, self.tf_map_odom, self._pose_fix_seq = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0
        self.fuel_pct = self.raw_fuel_pct = self.vext_v = self.lds_hz = 0.0
        self.fuel_valid, self.ext_pwr, self.wheel_drops, self.cliff_active = False, 0, False, False
        self.bumpers = {"LSIDE": False, "LFRONT": False, "RFRONT": False, "RSIDE": False, "LLDS": False, "RLDS": False}
        self.esp_mode = self.esp_wp_idx = self.valid_rays = self.vac_rpm = self.brush_rpm = 0
        self.lds_source = "unknown"
        self._last_scan_ts = self._last_telem_ts = 0.0
        self.last_ranges, self.latest_scan_xy, self.active_nav_path = [float("inf")] * 360, [], []
        self.vacuum_on = self.brush_on = False
        self.wall_sensor_mm = self.lds_wall_gap_mm = -1.0
        self.tilt_pitch_deg = self.tilt_roll_deg = 0.0
        self._tilt_filtered_rays_total = 0
        self._last_tilt_log_ts = 0.0
        self._scan_tilt_by_seq = {}
        self.keepout_sync_ok, self.keepout_sync_msg = False, "Pending startup sync"
        self.map_lock, self.latest_map, self.latest_map_ts = threading.Lock(), None, 0.0
        self.dock_calib_ranges = self._keepout_mask_cache = None
        self._keepout_mask_mtime = 0.0

    def _init_event_state(self):
        self.scan_ev, self.reached_ev = threading.Event(), threading.Event()
        self.move_done_ev, self.rotate_done_ev = threading.Event(), threading.Event()
        self.edge_done_ev, self.dock_ev = threading.Event(), threading.Event()
        self.dock_result = None
        self._last_rear_collision_ts = self._last_reverse_ts = 0.0
        self.bumper_ev, self.obstacle_ev = threading.Event(), threading.Event()
        self.cliff_avoid_ev, self._cliff_avoid_history = threading.Event(), []
        self.snag_ev, self.stalled_ev = threading.Event(), threading.Event()
        self.last_bump_event_mask = self.last_bump_lead_bit = self._recent_bump_mask = 0
        self.last_bump_diff_ms = self._recent_bump_pose = None
        self._lfront_onset_ts = self._rfront_onset_ts = self._front_clear_ts = self._last_bump_ts = self._recent_bump_ts = 0.0
        self._recent_tap_log, self._confirmed_obstacles, self.last_known_amcl, self.last_event = [], [], None, ""
        self.uart_fault_ev, self.uart_recovered_ev, self.uart_dead_ev = threading.Event(), threading.Event(), threading.Event()
        self.uart_fault_active, self.uart_recoveries = False, 0
        self._last_wifi_roam_ts = self._last_disconnect_ts = self._last_engage_ok_ts = 0.0
        self._last_keepalive_roam_hint_ts = 0.0
        self.lds_stalled_ev = threading.Event()
        self._slam_odom_offset = [0.0, 0.0, 0.0]
        self._slam_odom_started = False

    def _init_remap_builder(self):
        map_res = self._env_clamped_float("NEATO_MAP_RESOLUTION", 0.02, 0.01, 0.05)
        self._remap_2cm = Remap2cmBuilder(resolution=map_res) if (self.parallel_slam or self.mode == "mapping") else None

    def _init_localization_state(self):
        self._tf_lock, self._loc_lock, self._chamfer_lock, self._env_lock = threading.Lock(), threading.Lock(), threading.Lock(), threading.Lock()
        self._handshake_lock = threading.Lock()
        self._save_lock = threading.Lock()
        self._motion_cond = threading.Condition()
        self._shutdown_ev = threading.Event()
        self._pending_nav2_map_sync = None
        self._chamfer_ev = threading.Event()
        self._chamfer_scan = self._last_chamfer_odom = self._last_scan_odom = self._prev_scan_sig = self._prev_scan_odom = None
        self._last_reseed_ts = self._last_chamfer_run_ts = self._last_live_env_ts = self._pending_yaw_ts = 0.0
        self._last_chamfer_err = 9.9
        self._last_scan_seq = self._pending_yaw_sign = self._frozen_scan_streak = self._high_err_streak = 0
        self._last_localized_scan_seq = -1
        self._last_lds_rearm_ts = self._env_last_save_ts = self._env_last_nav2_sync_ts = self._last_corner_maneuver_end_ts = 0.0
        self._stationary_fix_active = self._drift_fix_needed = self._in_corner_maneuver = self._nav2_live_map_syncing = False
        self._last_wait_scan_fresh = True
        self._env_log_odds = self._env_structural_mask = self._env_occ_structural = self._env_wall_unk = None
        self._env_wall_clearable = self._env_interior_clearable = self._env_added_mask = self._env_cleared_mask = None
        self._live_env_version = self._live_env_added_cells = self._live_env_cleared_cells = 0
        from chassis_geom import _opt_float
        self.kinematics = load_kinematics()
        self.motion_tracker = MotionQualityTracker(wall_sensor_zero_mm=_opt_float(self.kinematics, "wall_sensor_zero_mm", 0.0, lo=-40.0, hi=120.0))
        self._static_map_cache = self._live_plan_map_cache = self.active_goal_id = self.goal_thread = None
        self._init_remap_builder()
        self._realtime_tracker = None
        self._frontier_explorer = self._auto_calibrator = None
        self._live_plan_map_ver = self._nav2_live_map_ver = -1
        self.nav_state, self.goal_cancel_ev = "idle", threading.Event()
        self._idle_tick, self._odom_idle_div, self._init_pose_sent = 0, 20, False
        if self.mode == "nav" and hasattr(self, "_remove_live_env_files"):
            self._remove_live_env_files()

    def _init_threads(self):
        self.create_timer(0.05, self.publish_odom, callback_group=self.cb_group)
        self.create_timer(0.5, self.tf_sync_and_idle_tick, callback_group=self.cb_group)
        threading.Thread(target=self._chamfer_guard_loop, daemon=True).start()
        if not (getattr(self, "backend", None) and self.backend.uses_nav2_controller):
            threading.Thread(target=self._keepalive_loop, daemon=True).start()
        self.start_internal_http(int(getattr(self, "driver_port", 8098)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["nav", "mapping"], default="nav")
    parser.add_argument("--parallel-slam", action="store_true")
    args, _ = parser.parse_known_args()
    rclpy.init()
    node = VacRaDriver(mode=args.mode, parallel_slam=args.parallel_slam)
    exe = MultiThreadedExecutor(num_threads=6)
    exe.add_node(node)
    try:
        exe.spin()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
