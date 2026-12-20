#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Async ROS 2 Jazzy bridge connecting Neato's ESP32 onboard smooth controller to Nav2."""

import argparse
from collections import deque
from contextlib import nullcontext
import io
import json
import math
import os
import queue
import select
import socket
import struct
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Quaternion, TransformStamped, Twist
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from nav2_msgs.srv import ClearEntireCostmap, LoadMap
from nav_msgs.msg import OccupancyGrid, Odometry
import numpy as np
from PIL import Image
import rclpy
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import LaserScan, PointCloud2, PointField
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformBroadcaster, TransformListener

from diagnostics import MotionQualityTracker, summarize_scan
from furniture_map import (
    commit_furniture_updates_to_static,
    extract_furniture_islands,
    reconcile_furniture_map,
)
from kinematics_calibrator import format_geom_command, load_kinematics
from map_cleaner import clean_occupancy_map_layers


def yaw_to_quat(yaw: float) -> Quaternion:
    q = Quaternion()
    q.x = 0.0
    q.y = 0.0
    q.z = math.sin(0.5 * yaw)
    q.w = math.cos(0.5 * yaw)
    return q


def quat_to_yaw(q: Quaternion) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


BATT_EMPTY_RAW_PCT = float(os.environ.get("NEATO_BATT_EMPTY_RAW_PCT", "28.0"))
BATT_FULL_RAW_PCT = float(os.environ.get("NEATO_BATT_FULL_RAW_PCT", "100.0"))


def calibrate_battery_pct(
    raw_pct: float,
    empty_raw: float = BATT_EMPTY_RAW_PCT,
    full_raw: float = BATT_FULL_RAW_PCT,
) -> float:
    """Rescale raw Neato FuelPercent to 0-100% using observed shutdown cutoff."""
    span = max(1.0, float(full_raw) - float(empty_raw))
    return round(max(0.0, min(100.0, ((float(raw_pct) - float(empty_raw)) / span) * 100.0)), 1)


class NeatoDriver(Node):
    def __init__(self, mode: str = "nav"):
        super().__init__("neato_driver")
        self.mode = mode

        self.robot_host = os.environ.get("NEATO_HOST", "192.168.1.100")
        self.robot_port = int(os.environ.get("NEATO_PORT", "9100"))
        self.sup_token = os.environ.get("SUPERVISOR_TOKEN", "")
        self.bridge_switch_entity = os.environ.get("NEATO_BRIDGE_SWITCH", "switch.neato_vacuum_nav2_bridge").strip()
        self.dock_wall_target = float(os.environ.get("NEATO_DOCK_WALL_TARGET_M", "0.0"))
        self.dock_wall_yaw_ref = float(os.environ.get("NEATO_DOCK_WALL_YAW_REF", "0.0"))
        self.dock_rear_angle_deg = float(os.environ.get("NEATO_DOCK_REAR_ANGLE_DEG", "180.0"))
        self.dock_staging_x = float(os.environ.get("NEATO_DOCK_STAGING_X", "0.48"))
        self.dock_staging_y = float(os.environ.get("NEATO_DOCK_STAGING_Y", "0.0"))
        self.dock_staging_yaw = float(os.environ.get("NEATO_DOCK_STAGING_YAW", "0.0"))

        self.pub_scan = self.create_publisher(LaserScan, "/scan", 10)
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

        self.sub_cmd_vel = self.create_subscription(Twist, "/cmd_vel", self.on_cmd_vel, 10, callback_group=self.cb_group)
        self.sub_goal_cmd = self.create_subscription(String, "/neato/goal_cmd", self.on_goal_cmd, 10, callback_group=self.cb_group)
        self.sub_goal_pose = self.create_subscription(PoseStamped, "/goal_pose", self.on_ros_goal_pose, 10, callback_group=self.cb_group)
        self.sub_map = self.create_subscription(OccupancyGrid, "/map", self.on_map, 10, callback_group=self.cb_group)

        self.plan_client = ActionClient(self, ComputePathToPose, "compute_path_to_pose", callback_group=self.cb_group)
        self.cli_clear_global = self.create_client(
            ClearEntireCostmap, "/global_costmap/clear_entirely_global_costmap", callback_group=self.cb_group
        )
        self.cli_load_mask = self.create_client(
            LoadMap, "/filter_mask_server/load_map", callback_group=self.cb_group
        )
        self.cli_load_map = self.create_client(
            LoadMap, "/map_server/load_map", callback_group=self.cb_group
        )
        self.cli_slam_state = self.create_client(
            GetState, "/slam_toolbox/get_state", callback_group=self.cb_group
        )

        self.nav_action_server = None
        if self.mode == "nav":
            self.nav_action_server = ActionServer(
                self,
                NavigateToPose,
                "navigate_to_pose",
                execute_callback=self.execute_navigate_to_pose,
                goal_callback=self.goal_nav_cb,
                cancel_callback=self.cancel_nav_cb,
                callback_group=self.cb_group,
            )
            self.get_logger().info("NavigateToPose action server ready")

        self.create_service(Trigger, "/neato/engage", self.srv_engage, callback_group=self.cb_group)
        self.create_service(Trigger, "/neato/disengage", self.srv_disengage, callback_group=self.cb_group)
        self.create_service(Trigger, "/neato/undock", self.srv_undock, callback_group=self.cb_group)
        self.create_service(Trigger, "/neato/dock", self.srv_dock, callback_group=self.cb_group)
        self.create_service(Trigger, "/neato/stop", self.srv_stop, callback_group=self.cb_group)
        self.create_service(Trigger, "/neato/vacuum_on", self.srv_vacuum_on, callback_group=self.cb_group)
        self.create_service(Trigger, "/neato/vacuum_off", self.srv_vacuum_off, callback_group=self.cb_group)
        self.create_service(Trigger, "/neato/brush_on", self.srv_brush_on, callback_group=self.cb_group)
        self.create_service(Trigger, "/neato/brush_off", self.srv_brush_off, callback_group=self.cb_group)

        self.tx_lock = threading.Lock()
        self.ctrl_lock = threading.Lock()
        self.goal_lock = threading.Lock()

        self.sock = None
        self.rx_thread = None
        self.rx_stop_ev = threading.Event()
        self.handshake_q = queue.Queue(maxsize=64)

        self.engaged = False
        self.auto_mode = False
        self.passive_mapping = False
        self.motion_profile = "transit"
        self.busy_maneuver = None
        self._edge_hold_next_m = 0.0
        self.last_error = ""

        # Live telemetry from ESP32
        self.odom_x = 0.0
        self.odom_y = 0.0
        self.odom_th = 0.0
        self.vx = 0.0
        self.vth = 0.0
        self.amcl_pose = [0.0, 0.0, 0.0]
        self.tf_map_odom = [0.0, 0.0, 0.0]
        self._pose_fix_seq = 0

        self.fuel_pct = 0.0
        self.raw_fuel_pct = 0.0
        self.fuel_valid = False
        self.ext_pwr = 0
        self.vext_v = 0.0
        self.bumpers = {"LSIDE": False, "LFRONT": False, "RFRONT": False, "RSIDE": False, "LLDS": False, "RLDS": False}
        self.wheel_drops = False
        self.esp_mode = 0
        self.esp_wp_idx = 0
        self.valid_rays = 0
        self.lds_hz = 0.0
        self.lds_source = "unknown"
        self._last_scan_ts = 0.0
        self._last_telem_ts = 0.0
        self.last_ranges = [float("inf")] * 360
        self.latest_scan_xy = []
        self.active_nav_path = []
        self.vacuum_on = False
        self.brush_on = False
        self.vac_rpm = 0
        self.brush_rpm = 0
        self.wall_sensor_mm = -1.0
        self.lds_wall_gap_mm = -1.0
        self.keepout_sync_ok = False
        self.keepout_sync_msg = "Pending startup sync"
        self.map_lock = threading.Lock()
        self.latest_map = None
        self.latest_map_ts = 0.0
        self.dock_calib_ranges = None
        self._keepout_mask_cache = None
        self._keepout_mask_mtime = 0.0

        # Async ESP32 event synchronization
        self.scan_ev = threading.Event()
        self.reached_ev = threading.Event()
        self.move_done_ev = threading.Event()
        self.rotate_done_ev = threading.Event()
        self.edge_done_ev = threading.Event()
        self.dock_ev = threading.Event()
        self.dock_result = None
        self._last_rear_collision_ts = 0.0
        self._last_reverse_ts = 0.0
        self.bumper_ev = threading.Event()
        self.obstacle_ev = threading.Event()
        self.snag_ev = threading.Event()
        self.stalled_ev = threading.Event()
        self.last_bump_event_mask = 0
        self.last_bump_lead_bit = 0
        self.last_bump_diff_ms = None
        self._lfront_onset_ts = 0.0
        self._rfront_onset_ts = 0.0
        self._front_clear_ts = 0.0
        self._last_bump_ts = 0.0
        self._recent_tap_log = []
        self._confirmed_obstacles = []
        self.last_known_amcl = None
        self.last_event = ""
        self.uart_fault_ev = threading.Event()
        self.uart_recovered_ev = threading.Event()
        self.uart_dead_ev = threading.Event()
        self.uart_fault_active = False
        self.uart_recoveries = 0
        self._last_wifi_roam_ts = 0.0
        self._last_disconnect_ts = 0.0
        self._last_engage_ok_ts = 0.0
        self._tf_lock = threading.Lock()
        self._loc_lock = threading.Lock()
        self._last_reseed_ts = 0.0
        self._chamfer_ev = threading.Event()
        self._chamfer_lock = threading.Lock()
        self._chamfer_scan = None
        self._last_chamfer_run_ts = 0.0
        self._last_chamfer_odom = None
        self._last_chamfer_err = 9.9
        self._last_live_env_ts = 0.0
        self._last_scan_seq = 0
        self._last_localized_scan_seq = -1
        self._last_scan_odom = None
        self._prev_scan_sig = None
        self._prev_scan_odom = None
        self._pending_yaw_sign = 0
        self._pending_yaw_ts = 0.0
        self._frozen_scan_streak = 0
        self.lds_stalled_ev = threading.Event()
        self._last_lds_rearm_ts = 0.0
        self._stationary_fix_active = False
        self._last_wait_scan_fresh = True
        self._high_err_streak = 0
        self._drift_fix_needed = False
        self._env_lock = threading.Lock()
        self._env_log_odds = None
        self._env_structural_mask = None
        self._env_occ_structural = None
        self._env_wall_unk = None
        self._env_wall_clearable = None
        self._env_interior_clearable = None
        self._env_added_mask = None
        self._env_cleared_mask = None
        self._env_last_save_ts = 0.0
        self._env_last_nav2_sync_ts = 0.0
        self._live_env_version = 0
        self._live_env_added_cells = 0
        self._live_env_cleared_cells = 0
        self._in_corner_maneuver = False
        self._last_corner_maneuver_end_ts = 0.0
        self.kinematics = load_kinematics()
        self.motion_tracker = MotionQualityTracker(
            wall_sensor_zero_mm=float(self.kinematics.get("wall_sensor_zero_mm", 0.0))
        )
        self._static_map_cache = None
        self._live_plan_map_cache = None
        self._live_plan_map_ver = -1
        self._nav2_live_map_ver = -1
        self._nav2_live_map_syncing = False

        # Active goal tracking
        self.nav_state = "idle"
        self.active_goal_id = None
        self.goal_cancel_ev = threading.Event()
        self.goal_thread = None

        self._idle_tick = 0
        self._odom_idle_div = 20
        self._init_pose_sent = False

        self.create_timer(0.05, self.publish_odom, callback_group=self.cb_group)
        self.create_timer(0.5, self.tf_sync_and_idle_tick, callback_group=self.cb_group)
        threading.Thread(target=self._chamfer_guard_loop, daemon=True).start()
        threading.Thread(target=self._keepalive_loop, daemon=True).start()
        self.start_internal_http(8098)
        self.get_logger().info(f"Neato async driver ready. Target ESP32 bridge {self.robot_host}:{self.robot_port}")

    def ha_switch(self, turn_on: bool):
        if not self.sup_token or not self.bridge_switch_entity:
            return
        svc = "turn_on" if turn_on else "turn_off"
        req = urllib.request.Request(
            f"http://supervisor/core/api/services/switch/{svc}",
            data=json.dumps({"entity_id": self.bridge_switch_entity}).encode(),
            headers={"Authorization": f"Bearer {self.sup_token}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8) as r:
            r.read()

    def _send_geom_config(self):
        try:
            self.kinematics = load_kinematics()
            self.motion_tracker.wall_sensor_zero_mm = float(self.kinematics.get("wall_sensor_zero_mm", 0.0))
            ack = self._handshake_cmd(format_geom_command(self.kinematics), wait_s=1.0, expect="#ACK GEOM")
            if "#ACK GEOM" not in ack:
                self.get_logger().warning(f"Bridge #GEOM skipped/unsupported: {ack!r}")
        except Exception as exc:
            self.get_logger().warning(f"Bridge #GEOM send failed: {exc}")

    def _send_line(self, line: str) -> bool:
        with self.tx_lock:
            if not self.sock:
                return False
            try:
                if line.startswith("#MOVE -"):
                    self._last_reverse_ts = time.monotonic()
                if not line.endswith("\n"):
                    line += "\n"
                self.sock.sendall(line.encode())
                return True
            except OSError as exc:
                self.last_error = f"TCP send error: {exc}"
                self.get_logger().error(self.last_error)
                self._handle_disconnect()
                return False

    def _handle_disconnect(self):
        self._last_disconnect_ts = time.monotonic()
        self.engaged = False
        self.auto_mode = False
        self.passive_mapping = False
        self.goal_cancel_ev.set()
        self.edge_done_ev.set()
        if self.sock:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

    def _clear_handshake_q(self):
        while not self.handshake_q.empty():
            try:
                self.handshake_q.get_nowait()
            except queue.Empty:
                break

    def _handshake_cmd(self, cmd_str: str, wait_s: float = 2.5, expect: str = None) -> str:
        self._clear_handshake_q()
        if not self._send_line(cmd_str):
            raise RuntimeError("TCP bridge not connected")
        exp = expect or ("#PONG" if cmd_str.strip() == "#PING" else cmd_str.strip().split()[0])
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            rem = max(0.05, deadline - time.monotonic())
            try:
                txt = self.handshake_q.get(timeout=rem)
            except queue.Empty:
                break
            if exp in txt:
                return txt
        return ""

    def _rx_loop(self, sock):
        buf = b""
        sock.settimeout(4.0)
        last_rx_ts = time.monotonic()
        while not self.rx_stop_ev.is_set() and self.sock is sock:
            try:
                ready, _, _ = select.select([sock], [], [], 0.5)
                if not ready:
                    raise socket.timeout("rx poll")
                chunk = sock.recv(8192)
                if not chunk:
                    if not self.rx_stop_ev.is_set() and (self.engaged or self.passive_mapping):
                        self.last_error = "TCP bridge closed by ESP32"
                        self.get_logger().error(self.last_error)
                        self._handle_disconnect()
                    break
                last_rx_ts = time.monotonic()
                buf += chunk
                while b"\x1a" in buf:
                    idx = buf.index(b"\x1a")
                    frame = buf[:idx].decode(errors="replace")
                    buf = buf[idx + 1 :]
                    self._dispatch_frame(frame)
            except socket.timeout:
                lim_s = (
                    22.0
                    if (self.uart_fault_active or (time.monotonic() - self._last_wifi_roam_ts) < 25.0)
                    else 15.0
                )
                if (self.engaged or self.passive_mapping) and (time.monotonic() - last_rx_ts) > lim_s:
                    self.last_error = f"TCP bridge telemetry timeout (>{lim_s:.0f}s — robot offline or powered down)"
                    self.get_logger().error(self.last_error)
                    self._handle_disconnect()
                    break
                continue
            except OSError as exc:
                if not self.rx_stop_ev.is_set() and (self.engaged or self.passive_mapping):
                    self.last_error = f"TCP recv error: {exc}"
                    self.get_logger().error(self.last_error)
                    self._handle_disconnect()
                break

    def _dispatch_frame(self, frame: str):
        if not frame:
            return
        if frame.startswith("#T "):
            if getattr(self, "_engage_handshake_active", False):
                return
            parts = frame[3:].split()
            if len(parts) >= 12:
                try:
                    self.odom_x = float(parts[1])
                    self.odom_y = float(parts[2])
                    self.odom_th = float(parts[3])
                    self.vx = float(parts[4])
                    self.vth = float(parts[5])
                    self._last_telem_ts = time.monotonic()
                    if self.vx < -0.015:
                        self._last_reverse_ts = time.monotonic()
                    bmask = int(parts[6])
                    now_b = time.monotonic()
                    lf_on = bool(bmask & 2)
                    rf_on = bool(bmask & 4)
                    if lf_on and getattr(self, "_lfront_onset_ts", 0.0) <= 0.0:
                        self._lfront_onset_ts = now_b
                    if rf_on and getattr(self, "_rfront_onset_ts", 0.0) <= 0.0:
                        self._rfront_onset_ts = now_b
                    if not lf_on and not rf_on:
                        if getattr(self, "_front_clear_ts", 0.0) <= 0.0:
                            self._front_clear_ts = now_b
                        if (now_b - getattr(self, "_front_clear_ts", 0.0)) >= 0.35:
                            self._lfront_onset_ts = 0.0
                            self._rfront_onset_ts = 0.0
                    else:
                        self._front_clear_ts = 0.0
                    self.bumpers = {
                        "LSIDE": bool(bmask & 1),
                        "LFRONT": bool(bmask & 2),
                        "RFRONT": bool(bmask & 4),
                        "RSIDE": bool(bmask & 8),
                        "LLDS": bool(bmask & 16),
                        "RLDS": bool(bmask & 32),
                    }
                    self.wheel_drops = bool(int(parts[7]))
                    self.ext_pwr = int(parts[8])
                    raw_fuel = float(parts[9])
                    if raw_fuel > 0.0:
                        self.raw_fuel_pct = raw_fuel
                        self.fuel_valid = True
                        self.fuel_pct = calibrate_battery_pct(raw_fuel)
                    self.esp_mode = int(parts[10])
                    self.esp_wp_idx = int(parts[11])
                    if len(parts) >= 13:
                        self.vext_v = float(parts[12])
                    if len(parts) >= 14:
                        self.vac_rpm = int(parts[13])
                    if len(parts) >= 15:
                        self.brush_rpm = int(parts[14])
                    if len(parts) >= 16:
                        self.wall_sensor_mm = float(parts[15])
                    self.lds_wall_gap_mm = float(parts[16]) if len(parts) >= 17 else -1.0
                    if self.wheel_drops and not self.last_error:
                        self.last_error = "Wheel extended (pickup/drop) triggered safe stop"
                    self._update_amcl_from_tf()
                    self.motion_tracker.record_telemetry(
                        self.odom_x,
                        self.odom_y,
                        self.odom_th,
                        self.amcl_pose,
                        self.vx,
                        self.vth,
                        bmask,
                        self.wheel_drops,
                        self.esp_mode,
                        self.vac_rpm,
                        self.brush_rpm,
                        self.wall_sensor_mm,
                        self.lds_hz,
                        lds_wall_gap_mm=self.lds_wall_gap_mm,
                    )
                except ValueError:
                    pass
            return

        if frame.startswith("#S "):
            if getattr(self, "_engage_handshake_active", False):
                return
            if "|" not in frame:
                return
            hdr, pts_str = frame[3:].split("|", 1)
            hp = hdr.split()
            scan_ox = float(getattr(self, "odom_x", 0.0))
            scan_oy = float(getattr(self, "odom_y", 0.0))
            scan_oth = float(getattr(self, "odom_th", 0.0))
            if len(hp) >= 4:
                try:
                    scan_ox = float(hp[1])
                    scan_oy = float(hp[2])
                    scan_oth = float(hp[3])
                except ValueError:
                    pass
            now_m = time.monotonic()
            ranges = [float("inf")] * 360
            valid = 0
            if pts_str:
                for tok in pts_str.split(","):
                    if ":" not in tok:
                        continue
                    try:
                        d_s, mm_s = tok.split(":", 1)
                        deg = int(d_s)
                        dist_mm = int(mm_s)
                        if 0 <= deg < 360 and 160 <= dist_mm <= 5050:
                            ranges[deg] = dist_mm / 1000.0
                            valid += 1
                    except ValueError:
                        continue
            sig = [(d, int(round(ranges[d] * 1000.0))) for d in range(360) if math.isfinite(ranges[d])]
            prev_sig = getattr(self, "_prev_scan_sig", None)
            prev_odom = getattr(self, "_prev_scan_odom", None)
            if valid >= 30 and prev_sig is not None and len(sig) == len(prev_sig):
                same = sum(1 for a, b in zip(sig, prev_sig) if a == b)
                moved = False
                if prev_odom is not None:
                    moved = (
                        math.hypot(scan_ox - prev_odom[0], scan_oy - prev_odom[1]) >= 0.04
                        or abs(wrap_angle(scan_oth - prev_odom[2])) >= 0.12
                    )
                streak = int(getattr(self, "_frozen_scan_streak", 0))
                if same >= int(0.98 * len(sig)) and (
                    moved
                    or (
                        streak >= 2
                        and getattr(self, "auto_mode", False)
                        and (abs(float(getattr(self, "vx", 0.0))) > 0.015 or abs(float(getattr(self, "vth", 0.0))) > 0.05)
                    )
                ):
                    self._frozen_scan_streak = streak + 1
                    if hasattr(self, "lds_stalled_ev"):
                        self.lds_stalled_ev.set()
                    self.get_logger().warning(
                        f"[LDS_FROZEN] Scan unchanged across robot motion ({same}/{len(sig)} rays, streak={self._frozen_scan_streak}) -> halting localization & re-enabling LDS"
                    )
                    if (now_m - float(getattr(self, "_last_lds_rearm_ts", 0.0))) >= 5.0:
                        self._last_lds_rearm_ts = now_m
                        if getattr(self, "sock", None) is not None and getattr(self, "auto_mode", False):
                            if getattr(self, "nav_state", "") == "navigating":
                                self._send_line("#STOP_WHEELS")
                            self._send_line("SetLDSRotation On")
                    return
            self._frozen_scan_streak = 0
            if hasattr(self, "lds_stalled_ev"):
                self.lds_stalled_ev.clear()
            self._prev_scan_sig = sig
            self._prev_scan_odom = (scan_ox, scan_oy, scan_oth)
            dt = (now_m - self._last_scan_ts) if self._last_scan_ts > 0 else 1.1
            self._last_scan_ts = now_m
            if 0.05 < dt < 5.0:
                inst = 1.0 / dt
                self.lds_hz = round(0.35 * inst + 0.65 * self.lds_hz, 2) if self.lds_hz > 0.0 else round(inst, 2)
            self.valid_rays = valid
            self.last_ranges = ranges
            stamp = self.get_clock().now().to_msg()
            if not getattr(self, "init_pose_sent", False) and not getattr(self, "_init_pose_sent", False):
                self._update_amcl_from_tf()
            with self._tf_lock:
                tx, ty, tyaw = self.tf_map_odom
            ct_tf, st_tf = math.cos(tyaw), math.sin(tyaw)
            ax = tx + ct_tf * scan_ox - st_tf * scan_oy
            ay = ty + st_tf * scan_ox + ct_tf * scan_oy
            ath = wrap_angle(tyaw + scan_oth)
            lx_off, ly_off = self._laser_offset()
            vth_s = float(getattr(self, "vth", 0.0))
            hz_s = max(2.0, float(getattr(self, "lds_hz", 5.0)))
            do_deskew = abs(vth_s) > 0.03
            ca_s, sa_s = math.cos(ath), math.sin(ath)
            tx_s = ax + ca_s * lx_off - sa_s * ly_off
            ty_s = ay + sa_s * lx_off + ca_s * ly_off
            scan_xy = []
            for deg in range(0, 360, 3):
                r = ranges[deg]
                if 0.16 <= r <= 5.05:
                    if do_deskew:
                        ath_d = ath + vth_s * ((deg - 180.0) / 360.0) / hz_s
                        cd, sd = math.cos(ath_d), math.sin(ath_d)
                        tx_d = ax + cd * lx_off - sd * ly_off
                        ty_d = ay + sd * lx_off + cd * ly_off
                        ang = ath_d + math.radians(deg)
                        scan_xy.append([round(tx_d + r * math.cos(ang), 3), round(ty_d + r * math.sin(ang), 3)])
                    else:
                        ang = ath + math.radians(deg)
                        scan_xy.append([round(tx_s + r * math.cos(ang), 3), round(ty_s + r * math.sin(ang), 3)])
            self.latest_scan_xy = scan_xy
            msg = LaserScan()
            msg.header.stamp = stamp
            msg.header.frame_id = "base_laser"
            msg.angle_min = 0.0
            msg.angle_increment = math.pi / 180.0
            msg.angle_max = 359.0 * msg.angle_increment
            msg.scan_time = min(2.0, max(0.2, dt))
            msg.range_min = 0.16
            msg.range_max = 5.05
            msg.ranges = ranges
            self.pub_scan.publish(msg)
            with self._chamfer_lock:
                self._last_scan_seq = int(getattr(self, "_last_scan_seq", 0)) + 1
                self._last_scan_odom = (scan_ox, scan_oy, scan_oth)
                self._chamfer_scan = (
                    list(ranges),
                    scan_ox,
                    scan_oy,
                    scan_oth,
                    abs(self.vth),
                    valid,
                    self._last_scan_seq,
                )
            self._chamfer_ev.set()
            self.scan_ev.set()
            return

        if frame.startswith("#E "):
            ev = frame[3:].strip()
            self.last_event = ev
            self.motion_tracker.record_event(ev, kind="esp")
            self.get_logger().info(f"ESP32 event: {ev}")
            if ev == "REACHED":
                self.active_nav_path = []
                self.reached_ev.set()
            elif ev == "MOVE_DONE":
                self.move_done_ev.set()
            elif ev == "ROTATE_DONE":
                self.rotate_done_ev.set()
            elif ev == "EDGE_DONE":
                self.edge_done_ev.set()
            elif ev in ("DOCKED", "DOCK_MISS"):
                self.dock_result = ev
                self.dock_ev.set()
            elif ev == "DOCK_REAR_BUMP":
                self.dock_result = "DOCK_REAR_BUMP"
                self.dock_ev.set()
            elif ev == "REAR_COLLISION":
                self._last_rear_collision_ts = time.monotonic()
                self.get_logger().warning("Rear wheel-drop while backing cleared by driving forward")
                self.move_done_ev.set()
            elif ev.startswith("BUMPER"):
                parts = ev.split()
                if len(parts) >= 2:
                    try:
                        self.last_bump_event_mask = int(parts[1])
                    except ValueError:
                        pass
                bmask_ev = int(getattr(self, "last_bump_event_mask", 0) or 0)
                if len(parts) >= 4:
                    try:
                        self.last_bump_lead_bit = int(parts[2])
                        self.last_bump_diff_ms = float(parts[3])
                    except ValueError:
                        self.last_bump_lead_bit = 0
                        self.last_bump_diff_ms = None
                elif (bmask_ev & 6) == 6:
                    lf_ts = float(getattr(self, "_lfront_onset_ts", 0.0) or 0.0)
                    rf_ts = float(getattr(self, "_rfront_onset_ts", 0.0) or 0.0)
                    if lf_ts > 0.0 and rf_ts > 0.0:
                        dt_ms = abs(lf_ts - rf_ts) * 1000.0
                        if dt_ms >= 5.0:
                            self.last_bump_lead_bit = 2 if lf_ts < rf_ts else 4
                            self.last_bump_diff_ms = dt_ms
                        else:
                            self.last_bump_lead_bit = 0
                            self.last_bump_diff_ms = 0.0
                    else:
                        self.last_bump_lead_bit = 0
                        self.last_bump_diff_ms = 0.0
                elif (bmask_ev & 6) == 2:
                    self.last_bump_lead_bit = 2
                    self.last_bump_diff_ms = None
                elif (bmask_ev & 6) == 4:
                    self.last_bump_lead_bit = 4
                    self.last_bump_diff_ms = None
                else:
                    self.last_bump_lead_bit = 0
                    self.last_bump_diff_ms = None
                self._last_bump_ts = time.monotonic()
                self.bumper_ev.set()
                self.move_done_ev.set()
            elif ev.startswith("SIDE_GRAZE"):
                parts = ev.split()
                gmask = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
                self.get_logger().info(f"[SIDE_GRAZE] Smooth onboard side deflection (mask={gmask})")
            elif ev == "OBSTACLE":
                self.obstacle_ev.set()
            elif ev == "WHEEL_SNAG":
                self._last_bump_ts = time.monotonic()
                self.snag_ev.set()
            elif ev == "STALLED":
                self.stalled_ev.set()
                self.move_done_ev.set()
                self.rotate_done_ev.set()
            elif ev == "WHEEL_DROP":
                self.wheel_drops = True
                self.dock_result = "WHEEL_DROP"
                self.dock_ev.set()
                self.last_error = "Wheel extended (pickup/drop) triggered safe stop"
                self.goal_cancel_ev.set()
            elif ev == "WATCHDOG":
                self.vacuum_on = False
                self.brush_on = False
                self.dock_result = "WATCHDOG"
                self.last_error = "ESP32 deadman watchdog triggered"
                self.dock_ev.set()
                self.move_done_ev.set()
                self.rotate_done_ev.set()
                self.goal_cancel_ev.set()
            elif ev == "UART_FAULT" or ev.startswith("UART_FAULT "):
                self.uart_fault_active = True
                self.uart_recovered_ev.clear()
                self.uart_fault_ev.set()
                self.get_logger().warning(f"[UART_FAULT] ESP32 bridge reported mainboard UART fault ({ev})")
            elif ev == "UART_RETRY":
                self.uart_fault_active = True
                self.get_logger().info("[UART_RETRY] ESP32 bridge attempting in-band UART resync")
            elif ev == "UART_RECOVERED":
                self.uart_fault_active = False
                self.uart_dead_ev.clear()
                self.uart_fault_ev.clear()
                self.uart_recovered_ev.set()
                self.uart_recoveries += 1
                self.get_logger().info(f"[UART_RECOVERED] ESP32 bridge resynced mainboard UART (total={self.uart_recoveries})")
            elif ev == "UART_DEAD":
                self.uart_fault_active = True
                self.uart_dead_ev.set()
                self.uart_fault_ev.set()
                self.get_logger().error("[UART_DEAD] ESP32 bridge exhausted in-band UART retries")
            elif ev == "WIFI_ROAM":
                self._last_wifi_roam_ts = time.monotonic()
                self.get_logger().info("[WIFI_ROAM] ESP32 initiating proactive AP roam")
            elif ev == "LDS_STALLED":
                if hasattr(self, "lds_stalled_ev"):
                    self.lds_stalled_ev.set()
                self.get_logger().warning("[LDS_STALLED] ESP32 reported LDS rotation stalled -> awaiting LDS restart")
            elif ev.startswith("LDS_SOURCE "):
                src = ev.split(None, 1)[1].strip()
                if src:
                    self.lds_source = src
                    self.get_logger().info(f"[LDS_SOURCE] Active LIDAR source: {self.lds_source}")
            return

        try:
            self.handshake_q.put_nowait(frame)
        except queue.Full:
            try:
                self.handshake_q.get_nowait()
                self.handshake_q.put_nowait(frame)
            except queue.Empty:
                pass

    def _parse_kv(self, resp: str) -> dict:
        out = {}
        for ln in resp.splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 2:
                out[p[0]] = p[1]
        return out

    def _broadcast_odom_tf(self, stamp=None):
        now = stamp if stamp is not None else self.get_clock().now().to_msg()
        if self.mode == "nav":
            with self._tf_lock:
                tx, ty, tyaw = self.tf_map_odom
            tf_map = TransformStamped()
            tf_map.header.stamp = now
            tf_map.header.frame_id = "map"
            tf_map.child_frame_id = "odom"
            tf_map.transform.translation.x = float(tx)
            tf_map.transform.translation.y = float(ty)
            tf_map.transform.translation.z = 0.0
            tf_map.transform.rotation = yaw_to_quat(float(tyaw))
            self.tf_broadcaster.sendTransform(tf_map)
        q = yaw_to_quat(self.odom_th)
        tf = TransformStamped()
        tf.header.stamp = now
        tf.header.frame_id = "odom"
        tf.child_frame_id = "base_link"
        tf.transform.translation.x = self.odom_x
        tf.transform.translation.y = self.odom_y
        tf.transform.translation.z = 0.0
        tf.transform.rotation = q
        self.tf_broadcaster.sendTransform(tf)
        return now

    def _update_amcl_from_tf(self):
        with self._tf_lock:
            tx, ty, tyaw = self.tf_map_odom
        c, s = math.cos(tyaw), math.sin(tyaw)
        mx = tx + c * self.odom_x - s * self.odom_y
        my = ty + s * self.odom_x + c * self.odom_y
        mth = wrap_angle(tyaw + self.odom_th)
        self.amcl_pose = [round(mx, 3), round(my, 3), round(mth, 3)]
        if self.engaged or self.passive_mapping:
            in_bounds = True
            smap = getattr(self, "_static_map", None)
            if isinstance(smap, dict) and all(k in smap for k in ("origin_x", "origin_y", "w", "h", "res")):
                ox = float(smap["origin_x"])
                oy = float(smap["origin_y"])
                res = float(smap["res"])
                in_bounds = (
                    (ox - 1.0) <= mx <= (ox + float(smap["w"]) * res + 1.0)
                    and (oy - 1.0) <= my <= (oy + float(smap["h"]) * res + 1.0)
                )
            if in_bounds:
                self.last_known_amcl = list(self.amcl_pose)

    def publish_odom(self):
        if not (self.engaged or self.passive_mapping):
            self._odom_idle_div += 1
            if self._odom_idle_div < 20:
                return
            self._odom_idle_div = 0
        else:
            self._odom_idle_div = 0

        now = self._broadcast_odom_tf()
        q = yaw_to_quat(self.odom_th)

        od = Odometry()
        od.header.stamp = now
        od.header.frame_id = "odom"
        od.child_frame_id = "base_link"
        od.pose.pose.position.x = self.odom_x
        od.pose.pose.position.y = self.odom_y
        od.pose.pose.orientation = q
        od.twist.twist.linear.x = self.vx
        od.twist.twist.angular.z = self.vth
        self.pub_odom.publish(od)

    def _keepalive_loop(self):
        """Dedicated heartbeat so synchronous ROS/Nav2 waits never trip ESP32 deadman watchdog."""
        while True:
            time.sleep(1.5)
            try:
                if self.engaged and self.auto_mode and self.sock:
                    self._send_line("#KEEPALIVE")
            except Exception:
                pass

    def tf_sync_and_idle_tick(self):
        active_conn = self.engaged or self.passive_mapping
        if self.mode == "nav":
            self._init_pose_sent = True
            self._update_amcl_from_tf()
            with self._tf_lock:
                tx, ty, tyaw = self.tf_map_odom
            if active_conn and self.auto_mode and self.sock:
                self._send_line(f"#TF {tx:.4f} {ty:.4f} {tyaw:.4f}")
            self.publish_status()
            return

        if not active_conn:
            do_sync = (self._idle_tick % 4 == 0)
            self._idle_tick += 1
            if not do_sync:
                return
            try:
                t = self.tf_buffer.lookup_transform("map", "odom", rclpy.time.Time())
                tx = t.transform.translation.x
                ty = t.transform.translation.y
                tyaw = quat_to_yaw(t.transform.rotation)
                with self._tf_lock:
                    self.tf_map_odom = [tx, ty, tyaw]
                self._update_amcl_from_tf()
            except Exception:
                pass
            self.publish_status()
            return

        try:
            t = self.tf_buffer.lookup_transform("map", "odom", rclpy.time.Time())
            tx = t.transform.translation.x
            ty = t.transform.translation.y
            tyaw = quat_to_yaw(t.transform.rotation)
            with self._tf_lock:
                self.tf_map_odom = [tx, ty, tyaw]
            self._update_amcl_from_tf()
            if self.auto_mode and self.sock:
                self._send_line(f"#TF {tx:.4f} {ty:.4f} {tyaw:.4f}")
        except Exception:
            if self.auto_mode and self.sock:
                self._send_line("#KEEPALIVE")

        self.publish_status()

    def get_status_dict(self) -> dict:
        return {
            "engaged": self.engaged,
            "auto_mode": self.auto_mode,
            "busy": self.busy_maneuver,
            "nav_state": self.nav_state,
            "odom": [round(self.odom_x, 3), round(self.odom_y, 3), round(self.odom_th, 3)],
            "amcl": self.amcl_pose,
            "tf_map_odom": [round(float(v), 4) for v in self.tf_map_odom],
            "pose_fix_seq": int(getattr(self, "_pose_fix_seq", 0)),
            "fuel_pct": self.fuel_pct,
            "raw_fuel_pct": round(float(getattr(self, "raw_fuel_pct", 0.0)), 1),
            "fuel_valid": bool(getattr(self, "fuel_valid", False)),
            "ext_pwr": self.ext_pwr,
            "vext_v": round(self.vext_v, 2),
            "valid_rays": self.valid_rays,
            "lds_hz": self.lds_hz,
            "lds_source": getattr(self, "lds_source", "unknown"),
            "scan_age_s": round(time.monotonic() - self._last_scan_ts, 1) if self._last_scan_ts > 0 else -1.0,
            "vacuum_on": self.vacuum_on,
            "brush_on": self.brush_on,
            "vac_rpm": self.vac_rpm,
            "brush_rpm": self.brush_rpm,
            "wall_sensor_mm": round(self.wall_sensor_mm, 1),
            "lds_wall_gap_mm": round(float(getattr(self, "lds_wall_gap_mm", -1.0)), 1),
            "wheel_drops": self.wheel_drops,
            "bumpers": self.bumpers,
            "esp_mode": self.esp_mode,
            "esp_wp_idx": self.esp_wp_idx,
            "uart_fault": self.uart_fault_active,
            "uart_recoveries": self.uart_recoveries,
            "last_event": self.last_event,
            "last_error": self.last_error,
            "live_env_version": int(getattr(self, "_live_env_version", 0)),
            "live_env_added_cells": int(getattr(self, "_live_env_added_cells", 0)),
            "live_env_cleared_cells": int(getattr(self, "_live_env_cleared_cells", 0)),
            "active_nav_path": list(getattr(self, "active_nav_path", [])),
        }

    def publish_status(self):
        msg = String()
        msg.data = json.dumps(self.get_status_dict())
        self.pub_status.publish(msg)

    def _laser_offset(self) -> tuple:
        """Return calibrated (laser_x_offset, laser_y_offset) of LDS turret in base_link frame."""
        kin = getattr(self, "kinematics", None) or {}
        return (float(kin.get("laser_x_offset", -0.0929)), float(kin.get("laser_y_offset", -0.0007)))

    def _set_map_pose(
        self,
        x: float,
        y: float,
        yaw: float,
        ox: float = None,
        oy: float = None,
        oth: float = None,
        reproject_scan: bool = True,
        is_pose_fix: bool = False,
    ):
        """Authoritatively set map->odom TF from (x, y, yaw) and broadcast TF + #TF + scan overlay."""
        x = float(x)
        y = float(y)
        yaw = wrap_angle(float(yaw))
        use_ox = self.odom_x if ox is None else float(ox)
        use_oy = self.odom_y if oy is None else float(oy)
        use_oth = self.odom_th if oth is None else float(oth)
        new_tyaw = wrap_angle(yaw - use_oth)
        ct, st = math.cos(new_tyaw), math.sin(new_tyaw)
        new_tx = x - (ct * use_ox - st * use_oy)
        new_ty = y - (st * use_ox + ct * use_oy)

        with self._tf_lock:
            self.tf_map_odom = [new_tx, new_ty, new_tyaw]
            if is_pose_fix:
                self._pose_fix_seq = int(getattr(self, "_pose_fix_seq", 0)) + 1
        self._init_pose_sent = True
        self._update_amcl_from_tf()
        self._broadcast_odom_tf()

        if self.auto_mode and self.sock:
            self._send_line(f"#TF {new_tx:.4f} {new_ty:.4f} {new_tyaw:.4f}")

        if reproject_scan:
            scan_odom = getattr(self, "_last_scan_odom", None)
            if scan_odom is not None:
                sox, soy, soth = float(scan_odom[0]), float(scan_odom[1]), float(scan_odom[2])
                ax = new_tx + ct * sox - st * soy
                ay = new_ty + st * sox + ct * soy
                ath = wrap_angle(new_tyaw + soth)
            else:
                ax, ay, ath = x, y, yaw
            lx_off, ly_off = self._laser_offset()
            ca_s, sa_s = math.cos(ath), math.sin(ath)
            tx_s = ax + ca_s * lx_off - sa_s * ly_off
            ty_s = ay + sa_s * lx_off + ca_s * ly_off
            ranges = list(self.last_ranges)
            scan_xy = []
            for deg in range(0, 360, 3):
                r = ranges[deg]
                if 0.16 <= r <= 5.05:
                    ang = ath + math.radians(deg)
                    scan_xy.append([round(tx_s + r * math.cos(ang), 3), round(ty_s + r * math.sin(ang), 3)])
            self.latest_scan_xy = scan_xy

    def publish_initial_pose(self, x: float, y: float, yaw: float) -> dict:
        self._set_map_pose(x, y, yaw)
        return {"success": True, "message": f"Pose set to ({float(x):.2f}, {float(y):.2f}, {float(yaw):.2f})"}

    def reload_keepout_mask(self, yaml_path: str = "/data/maps/keepout_mask.yaml") -> dict:
        ok = False
        result_code = -1
        msg_txt = "filter_mask_server unavailable"
        if self.cli_load_mask.wait_for_service(timeout_sec=3.0):
            req = LoadMap.Request()
            req.map_url = str(yaml_path)
            fut = self.cli_load_mask.call_async(req)
            ev = threading.Event()
            fut.add_done_callback(lambda _: ev.set())
            if ev.wait(timeout=6.0) and fut.result() is not None:
                result_code = int(fut.result().result)
                ok = (result_code == 0)
                msg_txt = "KeepoutFilter synced" if ok else f"load_map returned result={result_code}"
            else:
                msg_txt = "filter_mask_server/load_map timed out"
        self.keepout_sync_ok = ok
        self.keepout_sync_msg = msg_txt
        return {"nav2_reload_ok": ok, "result": result_code, "message": msg_txt}

    def is_slam_active(self) -> bool:
        try:
            if not self.cli_slam_state.service_is_ready():
                return False
            ev = threading.Event()
            holder = {"id": 0}
            fut = self.cli_slam_state.call_async(GetState.Request())
            def _done(f):
                try:
                    r = f.result()
                    if r is not None:
                        holder["id"] = int(r.current_state.id)
                except Exception:
                    pass
                ev.set()
            fut.add_done_callback(_done)
            ev.wait(timeout=2.0)
            return holder["id"] == 3
        except Exception:
            return False

    def is_nav2_ready(self) -> bool:
        if self.mode == "mapping":
            return self.is_slam_active()
        return bool(
            self.plan_client.server_is_ready()
            and self.cli_load_mask.service_is_ready()
            and self._init_pose_sent
        )

    def on_map(self, msg: OccupancyGrid):
        with self.map_lock:
            self.latest_map = msg
            self.latest_map_ts = time.monotonic()

    @staticmethod
    def _point_in_poly(x: float, y: float, poly: list) -> bool:
        inside = False
        n = len(poly)
        j = n - 1
        for i in range(n):
            xi, yi = float(poly[i][0]), float(poly[i][1])
            xj, yj = float(poly[j][0]), float(poly[j][1])
            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-9) + xi):
                inside = not inside
            j = i
        return inside

    def set_motion_profile(self, profile: str) -> dict:
        p = str(profile).strip().lower()
        prof = p if p in ("clean", "edge") else "transit"
        self.motion_profile = prof
        if self.sock and self.auto_mode:
            ack = self._handshake_cmd(f"#PROFILE {prof.upper()}", wait_s=1.5, expect="#ACK PROFILE")
            return {"success": "PROFILE" in ack, "profile": prof, "message": ack or f"Profile {prof} set"}
        return {"success": True, "profile": prof, "message": f"Profile {prof} queued"}

    @staticmethod
    def _dist_to_poly_edges(x: float, y: float, poly: list) -> float:
        best2 = 1e9
        n = len(poly)
        for i in range(n):
            ax, ay = float(poly[i][0]), float(poly[i][1])
            bx, by = float(poly[(i + 1) % n][0]), float(poly[(i + 1) % n][1])
            vx, vy = bx - ax, by - ay
            v2 = vx * vx + vy * vy
            t = 0.0 if v2 < 1e-9 else max(0.0, min(1.0, ((x - ax) * vx + (y - ay) * vy) / v2))
            qx, qy = ax + t * vx, ay + t * vy
            d2 = (x - qx) ** 2 + (y - qy) ** 2
            if d2 < best2:
                best2 = d2
        return math.sqrt(best2)

    def run_edge_follow(self, max_m: float = 12.0, max_s: float = 60.0, polygon: list = None, label: str = "") -> dict:
        if not self.engaged or not self.auto_mode or not self.sock:
            return {"success": False, "message": "Engage robot first"}
        self.edge_done_ev.clear()
        self.goal_cancel_ev.clear()
        self.motion_tracker.start_segment("edge", label or "edge")
        ack = self._handshake_cmd(f"#EDGE {float(max_m):.2f} {float(max_s):.1f}", wait_s=2.0, expect="#ACK EDGE")
        if "EDGE" not in ack:
            self.motion_tracker.finish_segment()
            return {"success": False, "message": f"Failed to start edge follow: {ack!r}"}
        deadline = time.monotonic() + float(max_s) + 3.0
        last_ka_ts = time.monotonic()
        last_roam_hint_ts = 0.0
        reason = "completed"
        uart_rec_count = 0
        try:
            while time.monotonic() < deadline:
                now_m = time.monotonic()
                if now_m - last_ka_ts >= 1.5:
                    self._send_line("#KEEPALIVE")
                    last_ka_ts = now_m
                if self.edge_done_ev.wait(timeout=0.35):
                    reason = "edge_done"
                    break
                if self.goal_cancel_ev.is_set():
                    self._send_line("#STOP_WHEELS")
                    reason = "cancelled"
                    break
                if not self.engaged or self.wheel_drops:
                    reason = "interrupted"
                    break
                if (
                    not self.uart_fault_ev.is_set()
                    and getattr(self, "_last_telem_ts", 0.0) > 0
                    and (now_m - self._last_telem_ts) > 7.5
                    and (now_m - last_roam_hint_ts) >= 45.0
                ):
                    last_roam_hint_ts = now_m
                    self._send_line("#ROAM_CHECK")
                    self.get_logger().info(
                        f"[WIFI_HINT] Telemetry silent for {now_m - self._last_telem_ts:.1f}s -> sent #ROAM_CHECK"
                    )
                if self.uart_fault_ev.is_set() or (
                    getattr(self, "_last_telem_ts", 0.0) > 0
                    and (now_m - self._last_telem_ts) > 15.0
                ):
                    if uart_rec_count >= 2:
                        self._send_line("#STOP_WHEELS")
                        self.last_error = "Repeated UART faults during edge follow"
                        reason = "uart_fault"
                        break
                    uart_rec_count += 1
                    t0 = time.monotonic()
                    req_esp = not self.uart_fault_ev.is_set()
                    if not self._recover_uart_link(request_esp=req_esp):
                        reason = "uart_fault"
                        break
                    deadline += (time.monotonic() - t0)
                    rem_s = max(5.0, deadline - time.monotonic() - 3.0)
                    self.edge_done_ev.clear()
                    self._handshake_cmd(f"#EDGE {float(max_m):.2f} {rem_s:.1f}", wait_s=2.0, expect="#ACK EDGE")
                    last_ka_ts = time.monotonic()
                    continue
                if polygon and len(polygon) >= 3:
                    cx, cy = self.amcl_pose[0], self.amcl_pose[1]
                    inside = self._point_in_poly(cx, cy, polygon)
                    if not inside:
                        d_edge = self._dist_to_poly_edges(cx, cy, polygon)
                        if d_edge > 0.25:
                            self._send_line("#STOP_WHEELS")
                            reason = "boundary_exit"
                            break
            else:
                self._send_line("#STOP_WHEELS")
                reason = "timeout"
        finally:
            metrics = self.motion_tracker.finish_segment()
            if metrics:
                self.get_logger().info(self.motion_tracker.format_segment_log(metrics))
        return {"success": True, "message": f"Edge follow ended ({reason})", "reason": reason, "motion": metrics}

    def _wait_motion_ev(self, ev: threading.Event, timeout_s: float, stop_on_obstacle: bool = False, stop_on_bumper: bool = False) -> str:
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            if self.goal_cancel_ev.is_set():
                self._send_line("#STOP_WHEELS")
                return "cancelled"
            if not self.engaged or self.wheel_drops:
                return "fault"
            if ev.wait(timeout=0.08):
                return "done"
            if self.uart_fault_ev.is_set():
                rec_deadline = time.monotonic() + 5.5
                while time.monotonic() < rec_deadline:
                    if self.goal_cancel_ev.is_set():
                        self._send_line("#STOP_WHEELS")
                        return "cancelled"
                    if not self.engaged or self.wheel_drops:
                        return "fault"
                    if self.uart_recovered_ev.wait(timeout=0.10):
                        break
                if self.goal_cancel_ev.is_set():
                    self._send_line("#STOP_WHEELS")
                    return "cancelled"
                if not self.engaged or self.wheel_drops:
                    return "fault"
                if self.uart_recovered_ev.is_set():
                    self.uart_fault_ev.clear()
                    return "uart_recovered"
                return "fault"
            if self.stalled_ev.is_set():
                self.stalled_ev.clear()
                return "stalled"
            if self.snag_ev.is_set():
                self.snag_ev.clear()
                return "snag"
            if stop_on_bumper and self.bumper_ev.is_set():
                self.bumper_ev.clear()
                return "bumper"
            if stop_on_obstacle and (self.obstacle_ev.is_set() or self.bumper_ev.is_set()):
                self.obstacle_ev.clear()
                self.bumper_ev.clear()
                self._send_line("#STOP_WHEELS")
                return "touch"
        self._send_line("#STOP_WHEELS")
        return "timeout"

    def _send_move_m(self, dist_m: float, speed_mps: float = 0.06):
        """Send #MOVE with firmware units (millimeters and mm/s)."""
        dist_mm = int(round(float(dist_m) * 1000.0))
        spd_mms = int(round(max(0.05, float(speed_mps)) * 1000.0))
        self._send_line(f"#MOVE {dist_mm} {spd_mms}")

    def execute_move_primitive(
        self,
        dist_m: float,
        speed_mps: float = 0.06,
        stop_on_ir_falloff: bool = False,
        stop_on_obstacle: bool = False,
    ) -> dict:
        """Execute an explicit linear move (m) with optional right-IR corner-falloff stop."""
        if not self.engaged or not self.auto_mode or not self.sock:
            return {"success": False, "message": "Engage robot first"}
        self._in_corner_maneuver = True
        try:
            d_m = float(dist_m)
            spd = max(0.05, float(speed_mps))
            zero = float(self.kinematics.get("wall_sensor_zero_mm", 0.0))
            if stop_on_ir_falloff and d_m < 0.0:
                time.sleep(0.15)
                ws0 = self.wall_sensor_mm
                if not (max(0.0, zero - 12.0) <= ws0 <= (zero + 115.0)):
                    self.get_logger().info(
                        f"[CORNER_OUTSIDE] No right wall in IR range ({ws0:.0f}mm) after turn -> skipping backup"
                    )
                    return {"success": True, "status": "no_wall_skip_backup"}
                self.move_done_ev.clear()
                self.stalled_ev.clear()
                self._send_move_m(d_m, spd)
                deadline = time.monotonic() + max(3.5, abs(d_m) / spd + 2.5)
                res_st = "done"
                while time.monotonic() < deadline:
                    if self.goal_cancel_ev.is_set():
                        self._send_line("#STOP_WHEELS")
                        res_st = "cancelled"
                        break
                    if not self.engaged or self.wheel_drops:
                        res_st = "fault"
                        break
                    if self.move_done_ev.wait(timeout=0.04):
                        res_st = "move_done"
                        break
                    if self.stalled_ev.is_set():
                        self.stalled_ev.clear()
                        res_st = "stalled"
                        break
                    ws = self.wall_sensor_mm
                    if ws < 0.0 or ws > (zero + 125.0):
                        self._send_line("#STOP_WHEELS")
                        res_st = "corner_falloff"
                        break
                return {"success": res_st not in ("cancelled", "fault"), "status": res_st}

            self.move_done_ev.clear()
            self.stalled_ev.clear()
            self.obstacle_ev.clear()
            self.bumper_ev.clear()
            self._send_move_m(d_m, spd)
            tout = max(3.5, abs(d_m) / spd + 2.5)
            st_m = self._wait_motion_ev(self.move_done_ev, tout, stop_on_obstacle=bool(stop_on_obstacle))
            return {"success": st_m not in ("cancelled", "fault"), "status": st_m}
        finally:
            self._last_corner_maneuver_end_ts = time.monotonic()
            self._in_corner_maneuver = False

    def execute_corner_creep(self, target_gap_m: float = 0.012, max_creep_m: float = 0.095) -> dict:
        """Creep smoothly into an inside corner until front bumper sits ~12mm from the physical end wall."""
        if not self.engaged or not self.auto_mode or not self.sock:
            return {"success": False, "crept_m": 0.0, "recommended_back_m": 0.065, "message": "Engage robot first"}
        self._in_corner_maneuver = True
        try:
            self._wait_fresh_scan(timeout=1.2)
            t_front = float(self.kinematics.get("turret_to_front_m", 0.2454))
            d_front_x = float(self.kinematics.get("d_front_x", 0.1525))
            d_half_w = float(self.kinematics.get("d_half_w", 0.1680))
            corner_r = math.hypot(d_front_x - 0.018, d_half_w - 0.018) + 0.018
            front_vals = [
                self.last_ranges[d % 360]
                for d in range(-10, 11)
                if math.isfinite(self.last_ranges[d % 360]) and self.last_ranges[d % 360] > 0.14
            ]
            front_min = min(front_vals) if front_vals else 9.9
            pre_front_gap = max(0.0, front_min - t_front) if front_min < 5.0 else 0.020
            creep = front_min - (t_front + max(0.008, float(target_gap_m)))
            if not (0.012 <= creep <= 0.100):
                rec_back_m = max(0.035, min(0.088, (corner_r + 0.008) - (d_front_x + pre_front_gap)))
                return {
                    "success": True,
                    "crept_m": 0.0,
                    "front_min": round(front_min, 3),
                    "front_gap_m": round(pre_front_gap, 4),
                    "recommended_back_m": round(rec_back_m, 3),
                    "status": "already_close",
                }
            dist_cmd = min(float(max_creep_m), creep)
            ox0, oy0 = float(self.odom_x), float(self.odom_y)
            self.move_done_ev.clear()
            self.stalled_ev.clear()
            self.obstacle_ev.clear()
            self.bumper_ev.clear()
            self._send_move_m(dist_cmd, 0.05)
            st_c = self._wait_motion_ev(self.move_done_ev, 3.5, stop_on_obstacle=True)
            crept_m = min(dist_cmd, math.hypot(float(self.odom_x) - ox0, float(self.odom_y) - oy0))
            if st_c == "done" and crept_m < 0.005:
                crept_m = dist_cmd
            post_front_gap = max(0.0, pre_front_gap - crept_m)
            if crept_m > 0.0:
                self._wait_fresh_scan(timeout=0.9)
                front_vals2 = [
                    self.last_ranges[d % 360]
                    for d in range(-10, 11)
                    if math.isfinite(self.last_ranges[d % 360]) and self.last_ranges[d % 360] > 0.14
                ]
                if front_vals2:
                    post_front_gap = max(0.0, min(front_vals2) - t_front)
            rec_back_m = max(0.035, min(0.088, (corner_r + 0.008) - (d_front_x + post_front_gap)))
            return {
                "success": st_c not in ("cancelled", "fault"),
                "crept_m": round(crept_m, 3),
                "front_gap_m": round(post_front_gap, 4),
                "recommended_back_m": round(rec_back_m, 3),
                "status": st_c,
            }
        finally:
            self._last_corner_maneuver_end_ts = time.monotonic()
            self._in_corner_maneuver = False

    def _stationary_pose_fix(self, label: str = "turn", wait_timeout: float = 3.8, force_rescan: bool = True) -> dict:
        """Wait for a fresh stationary LIDAR scan and run synchronous Chamfer pose fix."""
        if self.goal_cancel_ev.is_set() or not self.engaged or self.wheel_drops:
            return {"ok": False, "reason": "aborted"}
        self._stationary_fix_active = True
        try:
            already_stopped = (
                int(getattr(self, "esp_mode", 0)) == 0
                and abs(float(getattr(self, "vx", 0.0))) <= 0.015
                and abs(float(getattr(self, "vth", 0.0))) <= 0.02
            )
            is_tap = getattr(self, "lds_source", "") == "tap"
            if getattr(self, "sock", None) is not None and (not already_stopped or (force_rescan and not is_tap)):
                self._send_line("#STOP_WHEELS")
            eff_wait = min(float(wait_timeout), 1.8) if is_tap else float(wait_timeout)
            self._last_wait_scan_fresh = True
            self._wait_fresh_scan(timeout=eff_wait)
            if not getattr(self, "_last_wait_scan_fresh", True):
                self.get_logger().warning(
                    f"[TURN_FIX:{label}] no fresh scan within {eff_wait:.1f}s -> skipping stale match"
                )
                return {"ok": False, "reason": "stale_scan_timeout"}
            if self.goal_cancel_ev.is_set() or not self.engaged or self.wheel_drops or self.snag_ev.is_set():
                return {"ok": False, "reason": "aborted"}
            smap = self._load_static_map()
            if smap is None:
                return {"ok": False, "reason": "no_static_map"}
            loc_lock = getattr(self, "_loc_lock", None)
            with (loc_lock if loc_lock is not None else nullcontext()):
                chamfer_lock = getattr(self, "_chamfer_lock", None)
                with (chamfer_lock if chamfer_lock is not None else nullcontext()):
                    ranges = list(self.last_ranges)
                    scan_odom = getattr(self, "_last_scan_odom", None)
                    scan_seq = int(getattr(self, "_last_scan_seq", 0))
                if scan_odom is not None:
                    tf_lock = getattr(self, "_tf_lock", None)
                    with (tf_lock if tf_lock is not None else nullcontext()):
                        tx, ty, tyaw = self.tf_map_odom
                    c, s = math.cos(tyaw), math.sin(tyaw)
                    cur_x = tx + c * scan_odom[0] - s * scan_odom[1]
                    cur_y = ty + s * scan_odom[0] + c * scan_odom[1]
                    cur_yaw = wrap_angle(tyaw + scan_odom[2])
                else:
                    cur_x, cur_y, cur_yaw = float(self.amcl_pose[0]), float(self.amcl_pose[1]), float(self.amcl_pose[2])
                lx_off, ly_off = self._laser_offset()
                res = self._chamfer_track_step(
                    smap, ranges, cur_x, cur_y, cur_yaw, allow_wide=True, allow_full_yaw=True, laser_x=lx_off, laser_y=ly_off
                )
                if res.get("ok") and res.get("accept"):
                    if self.wheel_drops or self.snag_ev.is_set():
                        return {"ok": False, "reason": "wheel_drop_or_snag"}
                    if int(res.get("tier", 1)) >= 2 and (
                        float(res.get("dpos", 0.0)) > 0.45 or abs(float(res.get("dyaw_deg", 0.0))) > 45.0
                    ):
                        allow_drift_rec = False
                        if label == "drift_guard" and int(getattr(self, "_high_err_streak", 0)) >= 6:
                            dpos_r = float(res.get("dpos", 0.0))
                            berr_r = float(res.get("best_err", 9.9))
                            cerr_r = float(res.get("cur_err", 0.0))
                            binl_r = float(res.get("best_inlier", 0.0))
                            if dpos_r <= 1.50 and berr_r <= 0.085 and binl_r >= 0.55 and (cerr_r - berr_r) >= 0.10:
                                pts_dg = self._extract_chamfer_pts(ranges, step=3, laser_x=lx_off, laser_y=ly_off)
                                blk_dg = 1.0
                                if pts_dg is not None:
                                    blk_dg = self._chamfer_ray_blocked_frac(
                                        smap,
                                        pts_dg[0],
                                        pts_dg[1],
                                        float(res["best_x"]),
                                        float(res["best_y"]),
                                        float(res["best_yaw"]),
                                        laser_x=lx_off,
                                        laser_y=ly_off,
                                    )
                                allow_drift_rec = blk_dg <= 0.18
                        if not allow_drift_rec:
                            self.get_logger().warning(
                                f"[TURN_FIX:{label}] Rejected excessive tier={int(res.get('tier', 2))} jump "
                                f"(dpos={float(res.get('dpos', 0.0)):.3f}m, dyaw={float(res.get('dyaw_deg', 0.0)):+.1f}deg)"
                            )
                            return {"ok": False, "reason": "excessive_tier2_jump"}
                    bx, by, byaw = float(res["best_x"]), float(res["best_y"]), float(res["best_yaw"])
                    if scan_odom is not None:
                        self._set_map_pose(
                            bx,
                            by,
                            byaw,
                            ox=scan_odom[0],
                            oy=scan_odom[1],
                            oth=scan_odom[2],
                            reproject_scan=True,
                            is_pose_fix=True,
                        )
                    else:
                        self._set_map_pose(bx, by, byaw, reproject_scan=True, is_pose_fix=True)
                    self._last_localized_scan_seq = scan_seq
                    self._high_err_streak = 0
                    self._drift_fix_needed = False
                    if int(res.get("tier", 1)) >= 2:
                        self._clear_costmaps()
                    if float(res.get("dpos", 0.0)) >= 0.015 or abs(float(res.get("dyaw_deg", 0.0))) >= 1.0:
                        self.get_logger().info(
                            f"[TURN_FIX:{label}] tier={res.get('tier', 1)} err={res['cur_err']:.3f}->{res['best_err']:.3f}m "
                            f"dpos={res['dpos']:.3f}m dyaw={res['dyaw_deg']:+.1f}deg "
                            f"pose=({bx:.2f},{by:.2f},{math.degrees(byaw):+.1f}deg)"
                        )
                if res.get("ok"):
                    if res.get("accept"):
                        ux, uy, uyaw = float(res["best_x"]), float(res["best_y"]), float(res["best_yaw"])
                        uerr = float(res.get("best_err", 9.9))
                        u_trim = float(res.get("best_trim_err", uerr))
                        u_inlier = float(res.get("best_inlier", 1.0))
                    else:
                        ux, uy, uyaw = cur_x, cur_y, cur_yaw
                        uerr = float(res.get("cur_err", 9.9))
                        u_trim = float(res.get("cur_trim_err", uerr))
                        u_inlier = float(res.get("cur_inlier", 1.0))
                    self._last_chamfer_inlier = u_inlier
                    if uerr < 0.085 or (u_trim < 0.055 and u_inlier >= 0.42):
                        self._update_live_env_from_scan(smap, ranges, ux, uy, uyaw)
            return res
        finally:
            self._stationary_fix_active = False

    def execute_rotate_primitive(self, target_yaw: float, wait_scan: bool = True) -> dict:
        """Stop, scan & fix pose -> rotate to target_yaw -> stop, scan & fix pose -> fine heading trim."""
        if not self.engaged or not self.auto_mode or not self.sock:
            return {"success": False, "message": "Engage robot first"}
        self._in_corner_maneuver = True
        try:
            tyaw = wrap_angle(float(target_yaw))
            if abs(float(getattr(self, "vx", 0.0))) > 0.015 or abs(float(getattr(self, "vth", 0.0))) > 0.02 or int(getattr(self, "esp_mode", 0)) != 0:
                self._send_line("#STOP_WHEELS")
                time.sleep(0.15)
            if wait_scan:
                self._stationary_pose_fix("pre_turn")
            if self.goal_cancel_ev.is_set():
                return {"success": False, "status": "cancelled"}
            if not self.engaged or self.wheel_drops:
                return {"success": False, "status": "fault"}

            pre_err = wrap_angle(tyaw - float(self.amcl_pose[2]))
            if abs(pre_err) <= math.radians(2.5):
                return {"success": True, "status": "already_aligned", "err_deg": round(math.degrees(pre_err), 1)}

            if self._front_corner_tight(0.255, turn_rad=pre_err):
                ranges_rot = self.last_ranges
                rear_vals = [ranges_rot[d % 360] for d in range(155, 206) if 0.16 <= ranges_rot[d % 360] <= 5.0]
                if (
                    rear_vals
                    and min(rear_vals) > 0.34
                    and (time.monotonic() - float(getattr(self, "_last_rear_collision_ts", 0.0))) >= 30.0
                ):
                    self.get_logger().info("[TURN_CLEAR] Front corner tight -> backing 65mm before rotation")
                    self.move_done_ev.clear()
                    self.stalled_ev.clear()
                    self._send_move_m(-0.065, 0.06)
                    self._wait_motion_ev(self.move_done_ev, 3.5)
                    self._stationary_pose_fix("pre_turn_clear")

            self.rotate_done_ev.clear()
            self.stalled_ev.clear()
            self.bumper_ev.clear()
            self._send_line(f"#ROTATE {tyaw:.4f} 0")
            st_r = self._wait_motion_ev(self.rotate_done_ev, 12.0, stop_on_bumper=True)
            if st_r == "uart_recovered":
                self.get_logger().info("[TURN_UART_RETRY] Re-issuing rotate after UART recovery")
                self.rotate_done_ev.clear()
                self.stalled_ev.clear()
                self.bumper_ev.clear()
                self._send_line(f"#ROTATE {tyaw:.4f} 0")
                st_r = self._wait_motion_ev(self.rotate_done_ev, 12.0, stop_on_bumper=True)
            if st_r in ("bumper", "stalled", "timeout") and abs(wrap_angle(tyaw - float(self.amcl_pose[2]))) > math.radians(15.0):
                back_tb = 0.090
                if st_r == "bumper":
                    bmask_tb = int(getattr(self, "last_bump_event_mask", 0) or 0)
                    if not bmask_tb:
                        bm = getattr(self, "bumpers", None) or {}
                        bmask_tb = (
                            (1 if bm.get("LSIDE") else 0)
                            | (2 if bm.get("LFRONT") else 0)
                            | (4 if bm.get("RFRONT") else 0)
                            | (8 if bm.get("RSIDE") else 0)
                            | (16 if bm.get("LLDS") else 0)
                            | (32 if bm.get("RLDS") else 0)
                        )
                    if bmask_tb:
                        self._record_bumper_obstacle(bmask_tb, confirmed=False)
                    rear_vals_tb = [
                        r for deg in range(155, 206)
                        for r in (self.last_ranges[deg % 360],)
                        if 0.16 <= r <= 5.05 and math.isfinite(r)
                    ]
                    if rear_vals_tb:
                        back_tb = max(0.060, min(0.090, min(rear_vals_tb) - 0.22))
                self.get_logger().info(f"[TURN_BUMP] Rotate interrupted ({st_r}) -> backing {int(round(back_tb * 1000))}mm and retrying")
                self.move_done_ev.clear()
                self.stalled_ev.clear()
                self._send_move_m(-back_tb, 0.06)
                self._wait_motion_ev(self.move_done_ev, 3.5)
                if self.goal_cancel_ev.is_set():
                    return {"success": False, "status": "cancelled"}
                if not self.engaged or self.wheel_drops:
                    return {"success": False, "status": "fault"}
                self._stationary_pose_fix("turn_retry")
                if self.goal_cancel_ev.is_set():
                    return {"success": False, "status": "cancelled"}
                if not self.engaged or self.wheel_drops:
                    return {"success": False, "status": "fault"}
                self.rotate_done_ev.clear()
                self.stalled_ev.clear()
                self.bumper_ev.clear()
                self._send_line(f"#ROTATE {tyaw:.4f} 0")
                st_r = self._wait_motion_ev(self.rotate_done_ev, 12.0, stop_on_bumper=True)
                if st_r == "bumper" and abs(wrap_angle(tyaw - float(self.amcl_pose[2]))) > math.radians(15.0):
                    bmask_tb2 = int(getattr(self, "last_bump_event_mask", 0) or 0)
                    if not bmask_tb2:
                        bm2 = getattr(self, "bumpers", None) or {}
                        bmask_tb2 = (
                            (1 if bm2.get("LSIDE") else 0)
                            | (2 if bm2.get("LFRONT") else 0)
                            | (4 if bm2.get("RFRONT") else 0)
                            | (8 if bm2.get("RSIDE") else 0)
                            | (16 if bm2.get("LLDS") else 0)
                            | (32 if bm2.get("RLDS") else 0)
                        )
                    if bmask_tb2:
                        self._record_bumper_obstacle(bmask_tb2, confirmed=True)
                    back_tb2 = 0.150
                    rear_vals_tb2 = [
                        r for deg in range(155, 206)
                        for r in (self.last_ranges[deg % 360],)
                        if 0.16 <= r <= 5.05 and math.isfinite(r)
                    ]
                    if rear_vals_tb2:
                        back_tb2 = max(0.060, min(0.150, min(rear_vals_tb2) - 0.22))
                    self.get_logger().info(f"[TURN_BUMP_2] Second rotate bump -> backing {int(round(back_tb2 * 1000))}mm and retrying")
                    self.move_done_ev.clear()
                    self.stalled_ev.clear()
                    self._send_move_m(-back_tb2, 0.06)
                    self._wait_motion_ev(self.move_done_ev, 4.0)
                    if self.goal_cancel_ev.is_set():
                        return {"success": False, "status": "cancelled"}
                    if not self.engaged or self.wheel_drops:
                        return {"success": False, "status": "fault"}
                    self._stationary_pose_fix("turn_retry2")
                    if self.goal_cancel_ev.is_set():
                        return {"success": False, "status": "cancelled"}
                    if not self.engaged or self.wheel_drops:
                        return {"success": False, "status": "fault"}
                    self.rotate_done_ev.clear()
                    self.stalled_ev.clear()
                    self.bumper_ev.clear()
                    self._send_line(f"#ROTATE {tyaw:.4f} 0")
                    st_r = self._wait_motion_ev(self.rotate_done_ev, 12.0, stop_on_bumper=True)
            if st_r in ("cancelled", "fault", "snag", "stalled"):
                return {"success": False, "status": st_r}

            final_err_deg = round(math.degrees(wrap_angle(tyaw - float(self.amcl_pose[2]))), 1)
            if wait_scan:
                time.sleep(0.15)
                self._stationary_pose_fix("post_turn")
                if self.goal_cancel_ev.is_set():
                    return {"success": False, "status": "cancelled"}
                if not self.engaged or self.wheel_drops:
                    return {"success": False, "status": "fault"}
                post_err = wrap_angle(tyaw - float(self.amcl_pose[2]))
                if abs(post_err) > math.radians(3.5):
                    self.get_logger().info(
                        f"[TURN_TRIM] post_err={math.degrees(post_err):+.1f}deg -> fine rotate to {math.degrees(tyaw):+.1f}deg"
                    )
                    self.rotate_done_ev.clear()
                    self.stalled_ev.clear()
                    self.bumper_ev.clear()
                    self._send_line(f"#ROTATE {tyaw:.4f} 0")
                    st_t = self._wait_motion_ev(self.rotate_done_ev, 5.0, stop_on_bumper=True)
                    if st_t == "uart_recovered":
                        self.get_logger().info("[TURN_UART_RETRY] Re-issuing fine trim after UART recovery")
                        self.rotate_done_ev.clear()
                        self.stalled_ev.clear()
                        self.bumper_ev.clear()
                        self._send_line(f"#ROTATE {tyaw:.4f} 0")
                        st_t = self._wait_motion_ev(self.rotate_done_ev, 5.0, stop_on_bumper=True)
                    if st_t in ("cancelled", "fault"):
                        return {"success": False, "status": st_t}
                    time.sleep(0.12)
                    self._stationary_pose_fix("post_trim")
                final_err_deg = round(math.degrees(wrap_angle(tyaw - float(self.amcl_pose[2]))), 1)
            return {"success": True, "status": st_r, "final_err_deg": final_err_deg}
        finally:
            self._last_corner_maneuver_end_ts = time.monotonic()
            self._in_corner_maneuver = False

    def execute_corner_maneuver(
        self,
        kind: str,
        next_yaw: float,
        backup_m: float = 0.075,
        backup_max_m: float = 0.198,
    ) -> dict:
        """Execute exact kinematic inside/outside corner entry, rotation, and wall reacquisition."""
        if not self.engaged or not self.auto_mode or not self.sock:
            return {"success": False, "message": "Engage robot first"}

        self._in_corner_maneuver = True
        try:
            kind_s = str(kind or "").strip().lower()
            zero = float(self.kinematics.get("wall_sensor_zero_mm", 0.0))
            if kind_s == "inside":
                t_front = float(self.kinematics.get("turret_to_front_m", 0.2454))
                front_vals = [
                    self.last_ranges[d % 360]
                    for d in range(-10, 11)
                    if math.isfinite(self.last_ranges[d % 360]) and self.last_ranges[d % 360] > 0.14
                ]
                front_min = min(front_vals) if front_vals else 9.9
                creep = front_min - (t_front + 0.022)
                if 0.015 <= creep <= 0.085:
                    self.move_done_ev.clear()
                    self.stalled_ev.clear()
                    self.obstacle_ev.clear()
                    self.bumper_ev.clear()
                    self._send_move_m(min(0.055, creep), 0.06)
                    self._wait_motion_ev(self.move_done_ev, 2.5, stop_on_obstacle=True)

                self.move_done_ev.clear()
                self.stalled_ev.clear()
                self._send_move_m(-max(0.065, min(0.10, float(backup_m))), 0.07)
                st_b = self._wait_motion_ev(self.move_done_ev, 5.0)
                if st_b in ("cancelled", "fault"):
                    return {"success": False, "status": st_b}

                self.rotate_done_ev.clear()
                self.stalled_ev.clear()
                self._send_line(f"#ROTATE {float(next_yaw):.4f} 0")
                st_r = self._wait_motion_ev(self.rotate_done_ev, 6.0)
                if st_r not in ("cancelled", "fault"):
                    self._wait_fresh_scan(timeout=1.5)
                return {"success": st_r not in ("cancelled", "fault"), "kind": "inside", "status": st_r}

            if kind_s == "outside":
                # Phase 1: If right IR sensor still sees the old wall, creep forward until corner falloff
                if max(0.0, zero - 12.0) <= self.wall_sensor_mm <= (zero + 95.0):
                    self.move_done_ev.clear()
                    self.stalled_ev.clear()
                    self.obstacle_ev.clear()
                    self.bumper_ev.clear()
                    self._send_move_m(0.120, 0.06)
                    deadline_clr = time.monotonic() + 3.5
                    while time.monotonic() < deadline_clr:
                        if self.goal_cancel_ev.is_set() or not self.engaged or self.wheel_drops:
                            self._send_line("#STOP_WHEELS")
                            break
                        if self.move_done_ev.wait(timeout=0.04):
                            break
                        if self.stalled_ev.is_set() or self.obstacle_ev.is_set() or self.bumper_ev.is_set():
                            self.stalled_ev.clear()
                            self.obstacle_ev.clear()
                            self.bumper_ev.clear()
                            self._send_line("#STOP_WHEELS")
                            break
                        ws_clr = self.wall_sensor_mm
                        if ws_clr < 0.0 or ws_clr > (zero + 115.0):
                            self._send_line("#STOP_WHEELS")
                            break
                    if self.goal_cancel_ev.is_set() or not self.engaged or self.wheel_drops:
                        return {"success": False, "status": "cancelled" if self.goal_cancel_ev.is_set() else "fault"}

                # Phase 2: Rotate right 90 deg to align right side with new wall
                self.rotate_done_ev.clear()
                self.stalled_ev.clear()
                self._send_line(f"#ROTATE {float(next_yaw):.4f} 0")
                st_r = self._wait_motion_ev(self.rotate_done_ev, 6.0)
                if st_r in ("cancelled", "fault"):
                    return {"success": False, "status": st_r}

                # Phase 3: Only back up if right IR sensor actually sees a new wall; never back blindly into open space
                time.sleep(0.20)
                ws0 = self.wall_sensor_mm
                has_new_wall = max(0.0, zero - 12.0) <= ws0 <= (zero + 115.0)
                if not has_new_wall:
                    self.get_logger().info(
                        f"[CORNER_OUTSIDE] No right wall in IR range ({ws0:.0f}mm) after turn -> skipping backup"
                    )
                    return {"success": True, "kind": "outside", "status": "no_wall_skip_backup"}

                self.move_done_ev.clear()
                self.stalled_ev.clear()
                max_bk = max(0.06, min(0.14, float(backup_max_m)))
                self._send_move_m(-max_bk, 0.06)
                deadline = time.monotonic() + 4.5
                res_st = "done"
                while time.monotonic() < deadline:
                    if self.goal_cancel_ev.is_set():
                        self._send_line("#STOP_WHEELS")
                        res_st = "cancelled"
                        break
                    if not self.engaged or self.wheel_drops:
                        res_st = "fault"
                        break
                    if self.move_done_ev.wait(timeout=0.04):
                        res_st = "move_done"
                        break
                    if self.stalled_ev.is_set():
                        self.stalled_ev.clear()
                        res_st = "stalled"
                        break
                    ws = self.wall_sensor_mm
                    if ws < 0.0 or ws > (zero + 125.0):
                        self._send_line("#STOP_WHEELS")
                        res_st = "corner_falloff"
                        break
                return {"success": res_st not in ("cancelled", "fault"), "kind": "outside", "status": res_st}

            return {"success": False, "message": f"Unknown corner kind: {kind}"}
        finally:
            self._last_corner_maneuver_end_ts = time.monotonic()
            self._in_corner_maneuver = False

    def _compute_dock_calibration(self, ranges: list) -> dict:
        cal = {
            "dock_wall_target_m": 0.0,
            "dock_wall_yaw_ref_rad": 0.0,
            "dock_rear_angle_deg": 180.0,
        }
        if not ranges or len(ranges) < 360:
            return cal
        # Estimate rear-wall normal angle where back wall is flattest around 180 deg
        rear_pts = []
        for d in range(160, 201):
            r = ranges[d]
            if 0.16 <= r <= 1.20:
                a = math.radians(d)
                rear_pts.append((r * math.sin(a), r * math.cos(a)))
        if len(rear_pts) >= 8:
            fit_b = self._ols_line(rear_pts)
            if fit_b is not None and abs(fit_b[0]) < 0.45:
                rear_ang = 180.0 - math.degrees(math.atan(fit_b[0]))
                if 165.0 <= rear_ang <= 195.0:
                    cal["dock_rear_angle_deg"] = round(rear_ang, 1)

        # Detect optional right-side reference wall within 0.18..0.65m
        pts = []
        for d in range(230, 320):
            r = ranges[d]
            if 0.16 <= r <= 0.85:
                a = math.radians(d)
                px, py = r * math.cos(a), r * math.sin(a)
                if -0.65 <= py <= -0.15 and -0.45 <= px <= 0.45:
                    pts.append((px, py))
        if len(pts) >= 12:
            fit1 = self._ols_line(pts)
            if fit1 is not None:
                m1, b1 = fit1
                inliers = [p for p in pts if abs(p[1] - (m1 * p[0] + b1)) <= 0.015]
                if len(inliers) >= 10:
                    fit2 = self._ols_line(inliers)
                    if fit2 is not None:
                        m, b = fit2
                        rms = math.sqrt(sum((p[1] - (m * p[0] + b)) ** 2 for p in inliers) / len(inliers))
                        d_wall = abs(b) / math.hypot(1.0, m)
                        if rms <= 0.015 and abs(m) < 0.45 and 0.18 <= d_wall <= 0.65:
                            cal["dock_wall_target_m"] = round(d_wall, 3)
                            cal["dock_wall_yaw_ref_rad"] = round(-math.atan(m), 3)
        return cal

    def start_mapping(self, mode: str = "stock_clean", dry_run: bool = False) -> dict:
        if dry_run:
            slam_ok = self.is_slam_active()
            return {
                "success": bool(slam_ok),
                "slam_active": bool(slam_ok),
                "message": "Mapping stack active (dry run)" if slam_ok else "slam_toolbox not active yet",
            }
        with self.ctrl_lock:
            try:
                now_eng = time.monotonic()
                hot_reconnect = (self._last_disconnect_ts > 0.0 and (now_eng - self._last_disconnect_ts) < 60.0)
                try:
                    self.ha_switch(True)
                except Exception as exc:
                    if not hot_reconnect:
                        raise
                    self.get_logger().warning(f"Hot reconnect HA switch call skipped: {exc}")
                time.sleep(0.2 if hot_reconnect else 0.8)
                s = None
                for conn_try in range(4):
                    try:
                        s = socket.create_connection((self.robot_host, self.robot_port), timeout=3.5)
                        break
                    except (ConnectionRefusedError, TimeoutError, OSError):
                        if conn_try >= 3:
                            raise
                        time.sleep(0.8)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                try:
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                    for opt_name, opt_val in (("TCP_KEEPIDLE", 5), ("TCP_KEEPINTVL", 2), ("TCP_KEEPCNT", 3)):
                        opt = getattr(socket, opt_name, None)
                        if opt is not None:
                            s.setsockopt(socket.IPPROTO_TCP, opt, opt_val)
                except OSError:
                    pass
                self.rx_stop_ev.clear()
                self.auto_mode = False
                self.passive_mapping = False
                self.engaged = False
                self.sock = s
                self.rx_thread = threading.Thread(target=self._rx_loop, args=(s,), daemon=True)
                self.rx_thread.start()

                pong = self._handshake_cmd("#PING", wait_s=2.0, expect="#PONG")
                if "#PONG" not in pong:
                    raise RuntimeError(f"Unexpected PING response: {pong!r}")

                self.odom_x = 0.0
                self.odom_y = 0.0
                self.odom_th = 0.0
                self.vx = 0.0
                self.vth = 0.0
                with self.map_lock:
                    self.latest_map = None
                self.dock_calib_ranges = None

                if mode == "manual":
                    self._handshake_cmd("TestMode On", wait_s=3.0)
                    self._handshake_cmd("SetLDSRotation On", wait_s=2.5)
                    self._handshake_cmd("SetMotor LWheelEnable RWheelEnable", wait_s=2.5)
                    time.sleep(2.5)
                    ack = self._handshake_cmd("#AUTO ON", wait_s=2.0, expect="#ACK AUTO_ON")
                    if "AUTO_ON" not in ack:
                        raise RuntimeError(f"Failed to enter #AUTO ON: {ack!r}")
                    self._send_geom_config()
                    self.auto_mode = True
                    self.engaged = True
                    return {"success": True, "mode": "manual", "slam_active": self.is_slam_active(), "message": "Manual mapping started (robot engaged)"}

                ack = self._handshake_cmd("#PASSIVE ON", wait_s=2.0, expect="#ACK PASSIVE_ON")
                if "PASSIVE_ON" not in ack:
                    raise RuntimeError(f"Failed to enter #PASSIVE ON: {ack!r}")
                self.passive_mapping = True
                self.scan_ev.clear()
                if self.scan_ev.wait(timeout=3.5) and (self.ext_pwr == 1 or self.vext_v >= 10.0 or len(self.last_ranges) == 360):
                    self.dock_calib_ranges = list(self.last_ranges)
                self._send_line("Clean House")
                return {
                    "success": True,
                    "mode": "stock_clean",
                    "slam_active": self.is_slam_active(),
                    "message": "Mapping started (stock Clean House + slam_toolbox)",
                }
            except Exception as exc:
                self.last_error = str(exc)
                self._handle_disconnect()
                return {"success": False, "message": f"Mapping start failed: {exc}"}

    def render_live_map_png(self):
        with self.map_lock:
            msg = self.latest_map
        if msg is None or msg.info.width == 0 or msg.info.height == 0:
            return None
        w = int(msg.info.width)
        h = int(msg.info.height)
        raw = np.array(msg.data, dtype=np.int16).reshape((h, w))
        grid = np.full((h, w), 205, dtype=np.uint8)
        known = raw >= 0
        vals = np.clip(raw[known], 0, 100).astype(np.float32)
        grid[known] = np.clip(254.0 - (vals * 2.54), 0, 254).astype(np.uint8)
        grid[raw >= 65] = 0
        grid[(raw >= 0) & (raw <= 25)] = 254
        img = Image.fromarray(np.flipud(grid), mode="L").convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def save_mapping(self) -> dict:
        with self.map_lock:
            msg = self.latest_map
        if msg is None or msg.info.width == 0 or msg.info.height == 0:
            return {"success": False, "message": "No SLAM map received yet — let the robot scan more before saving"}

        w = int(msg.info.width)
        h = int(msg.info.height)
        res = round(float(msg.info.resolution), 4)
        ox = round(float(msg.info.origin.position.x), 3)
        oy = round(float(msg.info.origin.position.y), 3)

        raw = np.array(msg.data, dtype=np.int16).reshape((h, w))
        grid = np.full((h, w), 205, dtype=np.uint8)
        grid[raw >= 65] = 0
        grid[(raw >= 0) & (raw <= 25)] = 254
        raw_arr = np.flipud(grid)
        raw_img = Image.fromarray(raw_arr, mode="L")
        cleaned_arr, display_arr, clean_stats = clean_occupancy_map_layers(raw_arr, resolution=res)
        img = Image.fromarray(cleaned_arr, mode="L")
        disp_img = Image.fromarray(display_arr, mode="L")

        yaml_text = (
            f"image: map.pgm\n"
            f"mode: trinary\n"
            f"resolution: {res}\n"
            f"origin: [{ox:.3f}, {oy:.3f}, 0.0]\n"
            f"negate: 0\n"
            f"occupied_thresh: 0.65\n"
            f"free_thresh: 0.196\n"
        )

        targets = ["/data/maps"]
        if os.path.isdir("/homeassistant"):
            targets.append("/homeassistant/neato_nav2")
        for d in targets:
            os.makedirs(d, exist_ok=True)
            raw_p = os.path.join(d, "map.raw.pgm")
            pgm_p = os.path.join(d, "map.pgm")
            disp_p = os.path.join(d, "map_display.pgm")
            yml_p = os.path.join(d, "map.yaml")
            tmp_raw = f"{raw_p}.tmp.{os.getpid()}.pgm"
            raw_img.save(tmp_raw, format="PPM")
            os.replace(tmp_raw, raw_p)
            tmp_p = f"{pgm_p}.tmp.{os.getpid()}.pgm"
            img.save(tmp_p, format="PPM")
            os.replace(tmp_p, pgm_p)
            tmp_d = f"{disp_p}.tmp.{os.getpid()}.pgm"
            disp_img.save(tmp_d, format="PPM")
            os.replace(tmp_d, disp_p)
            tmp_y = f"{yml_p}.tmp.{os.getpid()}"
            with open(tmp_y, "w", encoding="utf-8", newline="\n") as f:
                f.write(yaml_text)
            os.replace(tmp_y, yml_p)

        self._static_map_cache = None
        self._live_plan_map_cache = None
        self._live_plan_map_ver = -1
        self._nav2_live_map_ver = -1
        self._nav2_live_map_syncing = False
        dock_cal = self._compute_dock_calibration(self.dock_calib_ranges)
        with open("/data/dock_calibration.json", "w", encoding="utf-8", newline="\n") as f:
            json.dump(dock_cal, f, indent=2)
            f.write("\n")

        self.get_logger().info(f"Saved SLAM map {w}x{h}@{res} origin=({ox},{oy}) clean={clean_stats} and dock_cal={dock_cal}")
        return {
            "success": True,
            "message": f"Saved map ({w}x{h} @ {res}m/px)",
            "meta": {"width": w, "height": h, "resolution": res, "origin": [ox, oy, 0.0]},
            "map_clean": clean_stats,
            "dock_calibration": dock_cal,
        }

    def stop_mapping(self) -> dict:
        with self.ctrl_lock:
            try:
                if self.sock:
                    if self.passive_mapping:
                        if self.ext_pwr == 0 and self.vext_v < 5.0:
                            self._send_line("Clean Stop")
                            time.sleep(0.3)
                        self._handshake_cmd("#PASSIVE OFF", wait_s=1.5, expect="#ACK PASSIVE_OFF")
                    elif self.auto_mode:
                        self._send_line("#STOP")
                        self._handshake_cmd("#AUTO OFF", wait_s=1.5, expect="#ACK AUTO_OFF")
                        self._handshake_cmd("SetLDSRotation Off", wait_s=1.5)
                        self._handshake_cmd("TestMode Off", wait_s=1.5)
                self.rx_stop_ev.set()
                self._handle_disconnect()
                self.ha_switch(False)
                return {"success": True, "message": "Mapping stopped"}
            except Exception as exc:
                self.rx_stop_ev.set()
                self._handle_disconnect()
                return {"success": True, "message": f"Mapping stopped ({exc})"}

    def goal_nav_cb(self, _goal_request):
        return GoalResponse.ACCEPT if (self.engaged and self.auto_mode and self.sock) else GoalResponse.REJECT

    def cancel_nav_cb(self, _goal_handle):
        self.goal_cancel_ev.set()
        return CancelResponse.ACCEPT

    def on_ros_goal_pose(self, msg: PoseStamped):
        x = float(msg.pose.position.x)
        y = float(msg.pose.position.y)
        yaw = quat_to_yaw(msg.pose.orientation)
        self.start_goal(x, y, yaw=yaw, has_yaw=True)

    def execute_navigate_to_pose(self, goal_handle):
        p = goal_handle.request.pose.pose
        x = float(p.position.x)
        y = float(p.position.y)
        yaw = quat_to_yaw(p.orientation)
        res = NavigateToPose.Result()
        if not self.engaged or not self.auto_mode or not self.sock:
            goal_handle.abort()
            return res

        self.cancel_active_goal()
        with self.goal_lock:
            self.nav_state = "navigating"
            self.goal_cancel_ev.clear()
            done_ev = threading.Event()
            st_holder = {"st": GoalStatus.STATUS_ABORTED}

            def _run_nav():
                st_holder["st"] = self.execute_path_goal(x, y, yaw=yaw, has_yaw=True, timeout_s=180.0)
                done_ev.set()

            t = threading.Thread(target=_run_nav, daemon=True)
            self.goal_thread = t
            t.start()
            while not done_ev.wait(timeout=0.5):
                if goal_handle.is_cancel_requested:
                    self.goal_cancel_ev.set()
                    break
                fb = NavigateToPose.Feedback()
                fb.distance_remaining = float(math.hypot(x - self.amcl_pose[0], y - self.amcl_pose[1]))
                goal_handle.publish_feedback(fb)
            t.join(timeout=3.0)
            st = st_holder["st"]
            self.nav_state = f"done:{st}"

        if goal_handle.is_cancel_requested or st == GoalStatus.STATUS_CANCELED:
            goal_handle.canceled()
        elif st == GoalStatus.STATUS_SUCCEEDED:
            goal_handle.succeed()
        else:
            goal_handle.abort()
        return res

    def start_internal_http(self, port: int = 8098):
        node = self

        class _ReusableHTTPServer(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def _send_json(self, obj: dict, status: int = 200):
                body = json.dumps(obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> dict:
                try:
                    n = int(self.headers.get("Content-Length", "0") or "0")
                except ValueError:
                    n = 0
                if n <= 0:
                    return {}
                raw = self.rfile.read(n).decode("utf-8", errors="replace")
                return json.loads(raw) if raw.strip() else {}

            def do_GET(self):
                if self.path == "/internal/ready":
                    self._send_json({"ready": True, "nav2_active": node.is_nav2_ready(), "mode": node.mode})
                elif self.path == "/internal/state":
                    self._send_json({
                        "status": node.get_status_dict(),
                        "scan": node.latest_scan_xy,
                        "nav_state": node.nav_state,
                        "mode": node.mode,
                        "keepout_sync": {"ok": node.keepout_sync_ok, "message": node.keepout_sync_msg},
                    })
                elif self.path == "/internal/diagnostics/snapshot":
                    snap = node.motion_tracker.get_snapshot(node.get_status_dict(), node.last_ranges)
                    self._send_json(snap)
                elif self.path == "/internal/live_map.png":
                    png = node.render_live_map_png()
                    if png is None:
                        self._send_json({"error": "No map yet"}, status=404)
                    else:
                        self.send_response(200)
                        self.send_header("Content-Type", "image/png")
                        self.send_header("Content-Length", str(len(png)))
                        self.end_headers()
                        self.wfile.write(png)
                else:
                    self._send_json({"error": "Not found"}, status=404)

            def do_POST(self):
                trig_map = {
                    "/internal/engage": node.srv_engage,
                    "/internal/disengage": node.srv_disengage,
                    "/internal/undock": node.srv_undock,
                    "/internal/dock": node.srv_dock,
                    "/internal/stop": node.srv_stop,
                    "/internal/vacuum_on": node.srv_vacuum_on,
                    "/internal/vacuum_off": node.srv_vacuum_off,
                    "/internal/brush_on": node.srv_brush_on,
                    "/internal/brush_off": node.srv_brush_off,
                }
                if self.path in trig_map:
                    res = trig_map[self.path](Trigger.Request(), Trigger.Response())
                    self._send_json({"success": bool(res.success), "message": res.message})
                    return
                body = self._read_json()
                if self.path == "/internal/navigate":
                    res = node.start_goal(
                        float(body["x"]),
                        float(body["y"]),
                        float(body.get("yaw", 0.0)),
                        bool(body.get("has_yaw", "yaw" in body)),
                        body.get("id"),
                        line_start=body.get("line_start"),
                        via_points=body.get("via_points"),
                    )
                    self._send_json(res)
                elif self.path == "/internal/cancel_nav":
                    node.cancel_active_goal()
                    self._send_json({"success": True, "message": "Cancelled"})
                elif self.path == "/internal/initialpose":
                    res = node.publish_initial_pose(
                        float(body.get("x", 0.0)),
                        float(body.get("y", 0.0)),
                        float(body.get("yaw", 0.0)),
                    )
                    self._send_json(res)
                elif self.path == "/internal/relocalize":
                    res = node._auto_relocalize_if_drifted(force_global=bool(body.get("force_global", False)))
                    self._send_json(res)
                elif self.path == "/internal/uart_recover":
                    ok = node._recover_uart_link(request_esp=True)
                    self._send_json({
                        "success": bool(ok),
                        "uart_recoveries": node.uart_recoveries,
                        "valid_rays": node.valid_rays,
                        "ext_pwr": node.ext_pwr,
                        "fuel_pct": node.fuel_pct,
                        "raw_fuel_pct": round(float(getattr(node, "raw_fuel_pct", 0.0)), 1),
                        "fuel_valid": bool(getattr(node, "fuel_valid", False)),
                        "message": "UART recovery succeeded" if ok else (node.last_error or "UART recovery failed"),
                    })
                elif self.path == "/internal/reload_keepout":
                    res = node.reload_keepout_mask(body.get("yaml_path", "/data/maps/keepout_mask.yaml"))
                    self._send_json(res)
                elif self.path == "/internal/profile":
                    res = node.set_motion_profile(body.get("profile", "transit"))
                    self._send_json(res)
                elif self.path == "/internal/edge_follow":
                    res = node.run_edge_follow(
                        float(body.get("max_m", 12.0)),
                        float(body.get("max_s", 60.0)),
                        body.get("polygon"),
                        str(body.get("label", "")),
                    )
                    self._send_json(res)
                elif self.path == "/internal/corner_maneuver":
                    res = node.execute_corner_maneuver(
                        str(body.get("kind", "inside")),
                        float(body.get("next_yaw", 0.0)),
                        float(body.get("backup_m", 0.075)),
                        float(body.get("backup_max_m", 0.198)),
                    )
                    self._send_json(res)
                elif self.path == "/internal/corner_creep":
                    res = node.execute_corner_creep(
                        target_gap_m=float(body.get("target_gap_m", 0.012)),
                        max_creep_m=float(body.get("max_creep_m", 0.095)),
                    )
                    self._send_json(res)
                elif self.path == "/internal/move":
                    res = node.execute_move_primitive(
                        float(body.get("dist_m", 0.0)),
                        float(body.get("speed_mps", 0.06)),
                        stop_on_ir_falloff=bool(body.get("stop_on_ir_falloff", False)),
                        stop_on_obstacle=bool(body.get("stop_on_obstacle", False)),
                    )
                    self._send_json(res)
                elif self.path == "/internal/rotate":
                    res = node.execute_rotate_primitive(
                        float(body.get("yaw", 0.0)),
                        wait_scan=bool(body.get("wait_scan", True)),
                    )
                    self._send_json(res)
                elif self.path == "/internal/diagnostics/segment_start":
                    node.motion_tracker.start_segment(
                        str(body.get("kind", "stripes")),
                        str(body.get("label", "")),
                    )
                    self._send_json({"success": True})
                elif self.path == "/internal/diagnostics/segment_end":
                    metrics = node.motion_tracker.finish_segment()
                    if metrics:
                        node.get_logger().info(node.motion_tracker.format_segment_log(metrics))
                    self._send_json({"success": True, "motion": metrics})
                elif self.path == "/internal/mapping/start":
                    res = node.start_mapping(
                        str(body.get("mode", "stock_clean")),
                        bool(body.get("dry_run", False)),
                    )
                    self._send_json(res)
                elif self.path == "/internal/mapping/save":
                    res = node.save_mapping()
                    self._send_json(res)
                elif self.path == "/internal/mapping/stop":
                    res = node.stop_mapping()
                    self._send_json(res)
                elif self.path == "/internal/live_env/reset":
                    res = node._reset_live_env()
                    self._send_json(res)
                elif self.path == "/internal/live_env/commit_furniture":
                    res = node.commit_furniture_updates()
                    self._send_json(res)
                else:
                    self._send_json({"error": "Not found"}, status=404)

        srv = _ReusableHTTPServer(("127.0.0.1", port), Handler)
        self._internal_http = srv
        threading.Thread(target=srv.serve_forever, daemon=True).start()

    def on_cmd_vel(self, msg: Twist):
        if not self.engaged or not self.auto_mode or not self.sock:
            return
        if self.busy_maneuver or (self.goal_thread and self.goal_thread.is_alive()):
            return
        v = max(-0.22, min(0.22, float(msg.linear.x)))
        w = max(-0.75, min(0.75, float(msg.angular.z)))
        self._send_line(f"#VEL {v:.3f} {w:.3f}")

    def _compute_global_path(self, x: float, y: float, yaw: float = 0.0) -> list:
        if not self.plan_client.wait_for_server(timeout_sec=3.0):
            return []
        goal = ComputePathToPose.Goal()
        goal.goal = PoseStamped()
        goal.goal.header.frame_id = "map"
        goal.goal.header.stamp = self.get_clock().now().to_msg()
        goal.goal.pose.position.x = float(x)
        goal.goal.pose.position.y = float(y)
        goal.goal.pose.orientation = yaw_to_quat(float(yaw))
        goal.start = PoseStamped()
        goal.start.header.frame_id = "map"
        goal.start.header.stamp = goal.goal.header.stamp
        goal.start.pose.position.x = float(self.amcl_pose[0])
        goal.start.pose.position.y = float(self.amcl_pose[1])
        goal.start.pose.orientation = yaw_to_quat(float(self.amcl_pose[2]))
        goal.planner_id = "GridBased"
        goal.use_start = True

        ev = threading.Event()
        holder = {"res": None}
        fut = self.plan_client.send_goal_async(goal)

        def on_goal(f):
            gh = f.result()
            if not gh or not gh.accepted:
                ev.set()
                return
            gh.get_result_async().add_done_callback(lambda rf: (holder.update({"res": rf.result().result}), ev.set()))

        fut.add_done_callback(on_goal)
        if not ev.wait(timeout=6.0):
            self.get_logger().warning("ComputePathToPose timed out waiting 6s")
            return []
        if holder["res"] is None:
            self.get_logger().warning("ComputePathToPose goal rejected or empty result")
            return []
        poses = holder["res"].path.poses
        if not poses:
            self.get_logger().warning("ComputePathToPose returned 0 poses")
            return []

        raw = [(p.pose.position.x, p.pose.position.y) for p in poses]
        if len(raw) == 1 and math.hypot(raw[0][0] - self.amcl_pose[0], raw[0][1] - self.amcl_pose[1]) > 0.25:
            return []
        if len(raw) >= 2 and math.hypot(raw[0][0] - self.amcl_pose[0], raw[0][1] - self.amcl_pose[1]) < 0.12:
            raw = raw[1:]
        sampled = [raw[0]]
        min_step = 0.15
        for px, py in raw[1:-1]:
            if math.hypot(px - sampled[-1][0], py - sampled[-1][1]) >= min_step:
                sampled.append((px, py))
        if math.hypot(raw[-1][0] - sampled[-1][0], raw[-1][1] - sampled[-1][1]) > 0.03 or len(sampled) == 1:
            sampled.append(raw[-1])

        return self._densify_path(sampled, max_step=0.15, max_pts=90)

    @staticmethod
    def _densify_path(pts: list, max_step: float = 0.15, max_pts: int = 90) -> list:
        """Subdivide path segments so adjacent waypoints never exceed max_step (within max_pts cap)."""
        if len(pts) < 2:
            return list(pts)
        out = [(float(pts[0][0]), float(pts[0][1]))]
        step = max(0.05, float(max_step))
        for bx, by in pts[1:]:
            ax, ay = out[-1]
            bx, by = float(bx), float(by)
            seg = math.hypot(bx - ax, by - ay)
            if seg > step:
                n = int(math.ceil(seg / step))
                for k in range(1, n):
                    t = k / float(n)
                    out.append((ax + t * (bx - ax), ay + t * (by - ay)))
            if math.hypot(bx - out[-1][0], by - out[-1][1]) > 1e-4:
                out.append((bx, by))
        if len(out) > max_pts:
            stride = int(math.ceil((len(out) - 1) / float(max(1, max_pts - 2))))
            trimmed = out[:-1:stride]
            if trimmed[-1] != out[-1]:
                trimmed.append(out[-1])
            out = trimmed[:max_pts]
        return out

    @staticmethod
    def _point_to_polyline_dist(rx: float, ry: float, pts: list) -> float:
        """Compute minimum Euclidean distance from (rx, ry) to any segment of polyline pts."""
        if not pts:
            return 0.0
        if len(pts) == 1:
            return math.hypot(float(pts[0][0]) - rx, float(pts[0][1]) - ry)
        best2 = 1e12
        for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
            sx, sy = float(bx) - float(ax), float(by) - float(ay)
            seg2 = sx * sx + sy * sy
            t = 0.0 if seg2 <= 1e-9 else max(0.0, min(1.0, ((rx - float(ax)) * sx + (ry - float(ay)) * sy) / seg2))
            qx, qy = float(ax) + t * sx, float(ay) + t * sy
            d2 = (rx - qx) ** 2 + (ry - qy) ** 2
            if d2 < best2:
                best2 = d2
        return math.sqrt(best2)

    def _is_world_keepout(self, x: float, y: float) -> bool:
        """Return True if world point (x, y) falls inside an enabled keepout zone."""
        yaml_p = "/data/maps/keepout_mask.yaml"
        pgm_p = "/data/maps/keepout_mask.pgm"
        if not (os.path.exists(yaml_p) and os.path.exists(pgm_p)):
            return False
        try:
            mt = os.path.getmtime(pgm_p)
            if self._keepout_mask_cache is None or mt != self._keepout_mask_mtime:
                res = 0.05
                ox, oy = 0.0, 0.0
                with open(yaml_p, "r", encoding="utf-8") as f:
                    for ln in f:
                        if ln.startswith("resolution:"):
                            res = float(ln.split(":", 1)[1])
                        elif ln.startswith("origin:"):
                            orig = json.loads(ln.split(":", 1)[1])
                            ox, oy = float(orig[0]), float(orig[1])
                with Image.open(pgm_p) as im:
                    arr = np.array(im.convert("L"))
                h, w = arr.shape
                self._keepout_mask_cache = (arr, res, ox, oy, h, w)
                self._keepout_mask_mtime = mt
            arr, res, ox, oy, h, w = self._keepout_mask_cache
            col = int(round((x - ox) / res))
            row = int(round((h - 1) - (y - oy) / res))
            if not (0 <= row < h and 0 <= col < w):
                return True
            return int(arr[row, col]) < 200
        except Exception:
            return False

    def _point_live_clearance(self, wx: float, wy: float) -> tuple:
        """Return (clearance_m, in_live_obs) for world point (wx, wy) on the live plan map."""
        smap = self._get_live_plan_map(self._load_static_map())
        if smap is None:
            return (9.9, False)
        res = float(smap["res"])
        ox, oy, h, w = float(smap["ox"]), float(smap["oy"]), int(smap["h"]), int(smap["w"])
        col = int(round((float(wx) - ox) / res))
        row = int(round((h - 1) - (float(wy) - oy) / res))
        if not (0 <= row < h and 0 <= col < w):
            return (0.0, False)
        d_m = float(smap["dist_map"][row, col]) if smap["free"][row, col] else 0.0
        in_live_obs = False
        added = getattr(self, "_env_added_mask", None)
        if added is not None and added.shape == (h, w) and np.any(added):
            rad = max(1, int(round(0.15 / max(1e-6, res))))
            rad2 = rad * rad
            for dr in range(-rad, rad + 1):
                rr = row + dr
                if rr < 0 or rr >= h:
                    continue
                for dc in range(-rad, rad + 1):
                    if dr * dr + dc * dc > rad2:
                        continue
                    cc = col + dc
                    if 0 <= cc < w and added[rr, cc]:
                        in_live_obs = True
                        break
                if in_live_obs:
                    break
        return (d_m, in_live_obs)

    def _build_stripe_line_path(
        self,
        line_start: tuple,
        goal_xy: tuple,
        hold_offset_m: float = 0.0,
        lateral_shift_m: float = 0.0,
        via_points: list = None,
        min_wall_d: float = None,
        live_obs_clearance_m: float = 0.0,
    ) -> list:
        """Build collision-checked rejoin polyline back onto intended stripe line (line_start -> goal_xy)."""
        if self.motion_profile not in ("clean", "edge") or not line_start:
            return []
        sx, sy = float(line_start[0]), float(line_start[1])
        gx, gy = float(goal_xy[0]), float(goal_xy[1])
        vx, vy = gx - sx, gy - sy
        seg_len = math.hypot(vx, vy)
        min_seg = 0.12 if self.motion_profile == "edge" else 0.22
        if seg_len < min_seg:
            return []
        ux, uy = vx / seg_len, vy / seg_len
        rx, ry = float(self.amcl_pose[0]), float(self.amcl_pose[1])
        proj_s = max(0.0, min(seg_len, (rx - sx) * ux + (ry - sy) * uy))
        px, py = sx + proj_s * ux, sy + proj_s * uy
        cte = math.hypot(rx - px, ry - py)
        min_rem = 0.08 if self.motion_profile == "edge" else 0.15
        if cte > 0.75 or (seg_len - proj_s) < min_rem:
            return []

        smap = self._get_live_plan_map(self._load_static_map())
        if smap is None:
            return []
        dmap, free, res = smap["dist_map"], smap["free"], smap["res"]
        ox, oy, h, w = smap["ox"], smap["oy"], smap["h"], smap["w"]
        now = time.monotonic()
        with self._bumper_lock:
            bhits = [(mx, my) for ts, mx, my in self._bumper_hits if (now - ts) <= 180.0]
            chits = [(mx, my) for ts, mx, my in getattr(self, "_confirmed_obstacles", []) if (now - ts) <= 900.0]

        def _validate_and_densify(cand_pts: list, step_m: float = 0.15) -> list:
            if len(cand_pts) < 2:
                return []
            seg_min_wall_d = (
                float(min_wall_d)
                if min_wall_d is not None
                else (0.135 if self.motion_profile == "edge" else 0.18)
            )
            for (ax, ay), (bx, by) in zip(cand_pts[:-1], cand_pts[1:]):
                slen = math.hypot(bx - ax, by - ay)
                n = max(2, int(math.ceil(slen / 0.05)))
                for k in range(1, n + 1):
                    t = k / float(n)
                    wx = ax + t * (bx - ax)
                    wy = ay + t * (by - ay)
                    col = int(round((wx - ox) / res))
                    row = int(round((h - 1) - (wy - oy) / res))
                    if not (0 <= row < h and 0 <= col < w):
                        return []
                    if not free[row, col] or float(dmap[row, col]) < seg_min_wall_d:
                        return []
                    if self._is_world_keepout(wx, wy):
                        return []
                    if hold_offset_m <= 0.0:
                        for hx, hy in bhits:
                            if math.hypot(wx - hx, wy - hy) < 0.22:
                                return []
                    for cx_o, cy_o in chits:
                        if math.hypot(wx - cx_o, wy - cy_o) < 0.20:
                            return []
                    if live_obs_clearance_m > 0.0:
                        added_mask = getattr(self, "_env_added_mask", None)
                        if added_mask is not None and added_mask.shape == (h, w) and np.any(added_mask):
                            rad = max(1, int(round(float(live_obs_clearance_m) / max(1e-6, res))))
                            rad2 = rad * rad
                            for dr in range(-rad, rad + 1):
                                rr = row + dr
                                if rr < 0 or rr >= h:
                                    continue
                                for dc in range(-rad, rad + 1):
                                    if dr * dr + dc * dc > rad2:
                                        continue
                                    cc = col + dc
                                    if 0 <= cc < w and added_mask[rr, cc]:
                                        return []
            dense_pts = self._densify_path(cand_pts, max_step=step_m, max_pts=90)
            if len(dense_pts) >= 3 and math.hypot(dense_pts[0][0] - rx, dense_pts[0][1] - ry) < 0.08:
                dense_pts = dense_pts[1:]
            look_m = 1.5 if hold_offset_m > 0.0 else (1.40 if self.motion_profile == "edge" else 2.0)
            if dense_pts and self._path_blocked_by_scan(dense_pts, lookahead_m=look_m)[0]:
                return []
            return dense_pts

        if via_points and hold_offset_m <= 0.0:
            filtered_vias = []
            prev_s = 0.0
            for vp in via_points:
                try:
                    vx_p, vy_p = float(vp[0]), float(vp[1])
                except Exception:
                    continue
                along = (vx_p - rx) * ux + (vy_p - ry) * uy
                if along <= max(0.02, prev_s + 0.01):
                    continue
                if math.hypot(vx_p - rx, vy_p - ry) < 0.035 or math.hypot(gx - vx_p, gy - vy_p) < 0.035:
                    continue
                filtered_vias.append((vx_p, vy_p))
                prev_s = along
            if filtered_vias:
                via_dense = _validate_and_densify([(rx, ry)] + filtered_vias + [(gx, gy)], step_m=0.08)
                if via_dense:
                    return via_dense

        if hold_offset_m > 0.0:
            hold_s = min(seg_len - proj_s, float(hold_offset_m))
            nx, ny = -uy, ux
            cur_lat = (rx - px) * nx + (ry - py) * ny
            if lateral_shift_m > 0.0:
                hold_lat = cur_lat if cur_lat >= 0.12 else min(0.12, cur_lat + float(lateral_shift_m))
            elif lateral_shift_m < 0.0:
                hold_lat = cur_lat if cur_lat <= -0.12 else max(-0.12, cur_lat + float(lateral_shift_m))
            else:
                hold_lat = cur_lat
            hx = sx + (proj_s + hold_s) * ux + hold_lat * nx
            hy = sy + (proj_s + hold_s) * uy + hold_lat * ny
            if self.motion_profile == "edge" and abs(hold_lat) >= 0.04:
                rejoin_s = proj_s + hold_s + max(0.28, min(0.55, 2.4 * abs(hold_lat)))
                if (seg_len - rejoin_s) > 0.10:
                    re_dx = rejoin_s - (proj_s + hold_s)
                    lat_d = abs(hold_lat)
                    sign_d = 1.0 if hold_lat >= 0.0 else -1.0
                    r_arc = (re_dx * re_dx + lat_d * lat_d) / max(1e-5, 2.0 * lat_d)
                    alpha0 = 2.0 * math.atan2(lat_d, re_dx)
                    cand_rejoin = [(rx, ry), (hx, hy)]
                    for k in range(1, 4):
                        theta_k = alpha0 * (1.0 - k / 3.0)
                        s_k = rejoin_s - r_arc * math.sin(theta_k)
                        d_k = sign_d * r_arc * (1.0 - math.cos(theta_k))
                        cand_rejoin.append((sx + s_k * ux + d_k * nx, sy + s_k * uy + d_k * ny))
                    cand_rejoin.append((gx, gy))
                    rejoin_dense = _validate_and_densify(cand_rejoin, step_m=0.15)
                    if rejoin_dense:
                        return rejoin_dense
            cand = [(rx, ry), (hx, hy)]
            if (seg_len - (proj_s + hold_s)) > 0.05 and math.hypot(gx - hx, gy - hy) > 0.05:
                cand.append((gx, gy))
        else:
            if self.motion_profile == "edge":
                rem_s = seg_len - proj_s
                rejoin_s = min(seg_len, proj_s + max(0.24, min(0.38, 3.6 * cte)))
                cand = [(rx, ry)]
                if cte >= 0.05 and rem_s <= 0.20:
                    lat_left = (rx - px) * (-uy) + (ry - py) * ux
                    if lat_left < -0.05:
                        return []
                    end_x = gx + (rx - px)
                    end_y = gy + (ry - py)
                    e_col = int(round((end_x - ox) / res))
                    e_row = int(round((h - 1) - (end_y - oy) / res))
                    g_col = int(round((gx - ox) / res))
                    g_row = int(round((h - 1) - (gy - oy) / res))
                    if not (0 <= e_row < h and 0 <= e_col < w) or not free[e_row, e_col]:
                        return []
                    g_dist = float(dmap[g_row, g_col]) if (0 <= g_row < h and 0 <= g_col < w) else 0.18
                    if float(dmap[e_row, e_col]) < (g_dist - 0.02):
                        return []
                    cand.append((end_x, end_y))
                else:
                    if cte >= 0.04:
                        d0 = (rx - px) * (-uy) + (ry - py) * ux
                        if d0 < -0.12:
                            return []
                        if d0 >= 0.04 and rem_s < 1.10 * cte:
                            return []
                        if (seg_len - rejoin_s) > 0.05 or cte >= 0.12:
                            re_dx = rejoin_s - proj_s
                            lat_d = abs(d0)
                            sign_d = 1.0 if d0 >= 0.0 else -1.0
                            r_arc = (re_dx * re_dx + lat_d * lat_d) / max(1e-5, 2.0 * lat_d)
                            alpha0 = 2.0 * math.atan2(lat_d, re_dx)
                            for k in range(1, 5):
                                theta_k = alpha0 * (1.0 - k / 4.0)
                                s_k = rejoin_s - r_arc * math.sin(theta_k)
                                d_k = sign_d * r_arc * (1.0 - math.cos(theta_k))
                                cand.append((sx + s_k * ux - d_k * uy, sy + s_k * uy + d_k * ux))
                    cand.append((gx, gy))
            else:
                rejoin_s = min(seg_len, proj_s + max(0.25, min(0.45, 1.5 * cte)))
                cand = [(rx, ry)]
                if cte >= 0.04 and (seg_len - rejoin_s) > 0.05:
                    cand.append((sx + rejoin_s * ux, sy + rejoin_s * uy))
                cand.append((gx, gy))

        return _validate_and_densify(cand, step_m=0.15)

    def _path_blocked_by_scan(self, pts: list, lookahead_m: float = 1.25) -> tuple:
        """Check whether live non-wall LIDAR hits block upcoming points along pts."""
        if not pts or len(pts) < 2 or self._last_scan_ts <= 0 or (time.monotonic() - self._last_scan_ts) > 4.0:
            return (False, 0.0, 0)
        rx, ry, rth = float(self.amcl_pose[0]), float(self.amcl_pose[1]), float(self.amcl_pose[2])
        # Use static map dist_map so newly mapped live obstacles are NOT filtered out by wall_ignore_m
        smap = self._load_static_map()
        dmap = smap["dist_map"] if smap is not None else None
        ox, oy = (smap["ox"], smap["oy"]) if smap is not None else (0.0, 0.0)
        res = float(smap["res"]) if smap is not None else 0.05
        sh, sw = (smap["h"], smap["w"]) if smap is not None else (0, 0)

        lx_off, ly_off = self._laser_offset()
        ca_s, sa_s = math.cos(rth), math.sin(rth)
        tx_s = rx + ca_s * lx_off - sa_s * ly_off
        ty_s = ry + sa_s * lx_off + ca_s * ly_off
        hits = []
        for deg, r in enumerate(list(self.last_ranges)):
            if not (0.16 <= r <= 2.20) or not math.isfinite(r):
                continue
            ang = rth + math.radians(deg)
            hx = tx_s + r * math.cos(ang)
            hy = ty_s + r * math.sin(ang)
            if dmap is not None:
                col = int(round((hx - ox) / res))
                row = int(round((sh - 1) - (hy - oy) / res))
                wall_ignore_m = 0.18 if self.motion_profile == "edge" else 0.16
                if 0 <= row < sh and 0 <= col < sw and float(dmap[row, col]) < wall_ignore_m:
                    continue
            hits.append((hx, hy))
        if not hits:
            return (False, 0.0, 0)

        best_i = 0
        best_proj = (float(pts[0][0]), float(pts[0][1]))
        best_d2 = 1e9
        for i in range(len(pts) - 1):
            ax, ay = float(pts[i][0]), float(pts[i][1])
            bx, by = float(pts[i + 1][0]), float(pts[i + 1][1])
            vx, vy = bx - ax, by - ay
            l2 = vx * vx + vy * vy
            t = 0.0 if l2 < 1e-9 else max(0.0, min(1.0, ((rx - ax) * vx + (ry - ay) * vy) / l2))
            px, py = ax + t * vx, ay + t * vy
            d2 = (rx - px) * (rx - px) + (ry - py) * (ry - py)
            if d2 < best_d2:
                best_d2 = d2
                best_i = i
                best_proj = (px, py)

        rem_poly = [best_proj] + [(float(p[0]), float(p[1])) for p in pts[best_i + 1 :]]
        cum_s = [0.0]
        for (ax, ay), (bx, by) in zip(rem_poly[:-1], rem_poly[1:]):
            cum_s.append(cum_s[-1] + math.hypot(bx - ax, by - ay))
        rem_len = cum_s[-1]
        s_end = min(float(lookahead_m), rem_len - 0.10)
        if s_end < 0.20:
            return (False, 0.0, 0)

        samples = []
        for idx_seg, ((ax, ay), (bx, by)) in enumerate(zip(rem_poly[:-1], rem_poly[1:])):
            sa, sb = cum_s[idx_seg], cum_s[idx_seg + 1]
            seg_l = sb - sa
            if seg_l < 1e-6 or sb < 0.20 or sa > s_end:
                continue
            seg_raw = math.hypot(bx - ax, by - ay)
            if seg_raw < 1e-6:
                continue
            ux, uy = (bx - ax) / seg_raw, (by - ay) / seg_raw
            n_sub = max(1, int(math.ceil(seg_l / 0.10)))
            for k in range(n_sub + 1):
                u = k / float(n_sub)
                s_val = sa + u * seg_l
                if 0.20 <= s_val <= s_end:
                    samples.append((ax + u * (bx - ax), ay + u * (by - ay), s_val, ux, uy))
        if not samples:
            return (False, 0.0, 0)

        is_edge = self.motion_profile == "edge"
        corridor_r = 0.155 if is_edge else (0.165 if self.motion_profile == "clean" else 0.180)
        corridor_r2 = corridor_r * corridor_r
        hit_count = 0
        min_s = 1e9
        dead_center_close = False
        for hx, hy in hits:
            d2_min = 1e9
            best_sample = None
            for smp in samples:
                sx, sy, s_val, ux, uy = smp
                d2 = (hx - sx) * (hx - sx) + (hy - sy) * (hy - sy)
                if d2 < d2_min:
                    d2_min = d2
                    best_sample = smp
            if best_sample is not None and d2_min <= corridor_r2:
                sx, sy, s_val, ux, uy = best_sample
                if is_edge:
                    along = (hx - sx) * ux + (hy - sy) * uy
                    lat = (hx - sx) * (-uy) + (hy - sy) * ux
                    if abs(along) <= 0.11 and -0.110 <= lat <= 0.150:
                        hit_count += 1
                        if s_val < min_s:
                            min_s = s_val
                        if abs(lat) <= 0.105 and s_val <= 0.85:
                            dead_center_close = True
                else:
                    hit_count += 1
                    if s_val < min_s:
                        min_s = s_val
                    if d2_min <= 0.12 * 0.12 and s_val <= 0.85:
                        dead_center_close = True
        if hit_count >= 4 or (dead_center_close and hit_count >= 2):
            return (True, min_s, hit_count)
        return (False, 0.0, 0)

    def _send_path_to_esp(self, pts: list, final_yaw: float, has_yaw: bool):
        self.active_nav_path = [[round(float(px), 3), round(float(py), 3)] for px, py in pts]
        pts_str = " ".join(f"{px:.3f},{py:.3f}" for px, py in pts)
        cmd = f"#PATH {1 if has_yaw else 0} {final_yaw:.4f} {pts_str}"
        ok = self._send_line(cmd)
        self.get_logger().info(f"Sent #PATH ({len(pts)} pts, ok={ok}, yaw={has_yaw}:{final_yaw:.2f}): {cmd[:140]}")

    def _publish_bumper_cloud(self):
        """Publish active transient + confirmed low-obstacle bumper hits to /bumper_obstacles."""
        now = time.monotonic()
        with self._bumper_lock:
            self._bumper_hits = [(ts, mx, my) for ts, mx, my in self._bumper_hits if (now - ts) <= 180.0][-120:]
            self._confirmed_obstacles = [
                (ts, mx, my) for ts, mx, my in getattr(self, "_confirmed_obstacles", []) if (now - ts) <= 900.0
            ][-240:]
            pts = list(self._bumper_hits)
            for _, mx, my in getattr(self, "_confirmed_obstacles", []):
                pts.append((0.0, mx, my))
        if not pts:
            return
        pc = PointCloud2()
        pc.header.stamp = self.get_clock().now().to_msg()
        pc.header.frame_id = "map"
        pc.height = 1
        pc.width = len(pts)
        pc.fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        pc.is_bigendian = False
        pc.point_step = 12
        pc.row_step = 12 * len(pts)
        pc.is_dense = True
        buf = bytearray()
        for _, mx, my in pts:
            buf.extend(struct.pack("<fff", float(mx), float(my), 0.05))
        pc.data = bytes(buf)
        self.pub_bumper_cloud.publish(pc)

    def _classify_front_bumper_differential(
        self, mask: int, lead_bit: int = None, diff_ms: float = None
    ) -> dict:
        """Classify bumper switch asymmetry into side_sign, diff_ratio [0..1], and contact kind.

        Larger diff_ratio means the contact is further from robot center (smaller avoidance warranted).
        side_sign: +1.0 = left obstacle (trim right / negative yaw), -1.0 = right obstacle, 0.0 = center.
        """
        if lead_bit is None:
            lead_bit = int(getattr(self, "last_bump_lead_bit", 0) or 0)
        if diff_ms is None:
            diff_ms = getattr(self, "last_bump_diff_ms", None)
        lf = bool(mask & 2)
        rf = bool(mask & 4)
        ls = bool(mask & 1)
        rs = bool(mask & 8)
        if (lf and not rf and ls) or (rf and not lf and rs):
            return {
                "kind": "outer_corner",
                "side_sign": 1.0 if lf else -1.0,
                "diff_ratio": 1.0,
                "is_center_frontal": False,
            }
        if lf != rf:
            return {
                "kind": "single_front",
                "side_sign": 1.0 if lf else -1.0,
                "diff_ratio": 0.75,
                "is_center_frontal": False,
            }
        if lf and rf:
            if lead_bit == 2 or (ls and not rs):
                side_sign = 1.0
            elif lead_bit == 4 or (rs and not ls):
                side_sign = -1.0
            else:
                side_sign = 0.0
            ratio = (
                min(0.70, max(0.0, float(diff_ms) / 120.0))
                if (diff_ms is not None and side_sign != 0.0)
                else 0.0
            )
            if (ls != rs) and ratio < 0.55:
                ratio = 0.55
            if side_sign != 0.0 and ratio >= 0.15:
                return {
                    "kind": "lead_lag_front",
                    "side_sign": side_sign,
                    "diff_ratio": ratio,
                    "is_center_frontal": False,
                }
            return {
                "kind": "center_frontal",
                "side_sign": 0.0,
                "diff_ratio": 0.0,
                "is_center_frontal": True,
            }
        if mask in (1, 8):
            return {
                "kind": "side",
                "side_sign": 1.0 if mask == 1 else -1.0,
                "diff_ratio": 1.0,
                "is_center_frontal": False,
            }
        return {
            "kind": "other",
            "side_sign": 0.0,
            "diff_ratio": 0.0,
            "is_center_frontal": False,
        }

    def _bumper_contact_points(
        self, mask: int, lead_bit: int = None, diff_ms: float = None
    ) -> list:
        """Compute map-frame bumper contact points for bitmask at current pose."""
        rx, ry, ryaw = float(self.amcl_pose[0]), float(self.amcl_pose[1]), float(self.amcl_pose[2])
        fb = self._classify_front_bumper_differential(mask, lead_bit=lead_bit, diff_ms=diff_ms)
        kind = fb["kind"]
        local_pts = []
        if kind == "outer_corner":
            local_pts.append((0.155, fb["side_sign"] * 0.155))
        elif kind == "single_front":
            local_pts.append((0.175, fb["side_sign"] * 0.125))
        elif kind == "lead_lag_front":
            local_pts.append((0.180, fb["side_sign"] * round(0.03 + 0.11 * fb["diff_ratio"], 3)))
        elif kind == "center_frontal":
            local_pts.extend([(0.18, -0.07), (0.18, 0.0), (0.18, 0.07)])
        else:
            if mask & 1:
                local_pts.append((0.08, 0.18))
            if mask & 8:
                local_pts.append((0.08, -0.22 if (self.motion_profile == "edge" and mask == 8) else -0.18))
            if not local_pts:
                local_pts.append((0.18, 0.0))
        ca, sa = math.cos(ryaw), math.sin(ryaw)
        return [(rx + lx * ca - ly * sa, ry + lx * sa + ly * ca) for lx, ly in local_pts]

    def _record_bumper_obstacle(self, mask: int, confirmed: bool = False):
        """Record low-obstacle contact point(s) in map frame and publish to bumper_layer."""
        if self.mode != "nav" or not self.engaged or self.busy_maneuver == "dock_backup":
            return
        pts = self._bumper_contact_points(mask)
        rx, ry = float(self.amcl_pose[0]), float(self.amcl_pose[1])
        confirmed_pts = [(mx, my) for mx, my in pts if math.hypot(mx - rx, my - ry) >= 0.16]
        now = time.monotonic()
        with self._bumper_lock:
            for mx, my in pts:
                self._bumper_hits.append((now, mx, my))
            if confirmed and confirmed_pts:
                if not hasattr(self, "_confirmed_obstacles"):
                    self._confirmed_obstacles = []
                for mx, my in confirmed_pts:
                    if not any(math.hypot(mx - ex, my - ey) < 0.06 for _, ex, ey in self._confirmed_obstacles):
                        self._confirmed_obstacles.append((now, mx, my))
        self._publish_bumper_cloud()
        if confirmed and confirmed_pts and float(getattr(self, "_last_chamfer_inlier", 1.0)) >= 0.40:
            self._stamp_confirmed_obstacle_to_live_env(confirmed_pts)

    def _stamp_confirmed_obstacle_to_live_env(self, pts: list):
        """Stamp confirmed low/soft bumper obstacles into live_env log-odds so Nav2 persists them."""
        if not pts:
            return
        smap = self._load_static_map()
        if smap is None:
            return
        env_lock = getattr(self, "_env_lock", None)
        with (env_lock if env_lock is not None else nullcontext()):
            if not self._ensure_live_env_grid(smap):
                return
            h, w, res, ox, oy = int(smap["h"]), int(smap["w"]), float(smap["res"]), float(smap["ox"]), float(smap["oy"])
            free = smap["free"]
            struct_mask = getattr(self, "_env_structural_mask", np.zeros((h, w), dtype=bool))
            stamped = 0
            for mx, my in pts:
                col = int(round((float(mx) - ox) / res))
                row = (h - 1) - int(round((float(my) - oy) / res))
                if 0 <= row < h and 0 <= col < w and free[row, col] and not struct_mask[row, col]:
                    self._env_log_odds[row, col] = min(6.0, float(self._env_log_odds[row, col]) + 2.5)
                    stamped += 1
            if stamped > 0:
                self._env_dirty = True
                self._live_env_version = int(getattr(self, "_live_env_version", 0)) + 1
                self._live_plan_map_ver = -1
                if getattr(self, "_env_interior_clearable", None) is not None:
                    new_added, new_cleared = self._compute_live_env_masks(free)
                else:
                    new_added = (~struct_mask) & free & (self._env_log_odds >= 2.2)
                    new_cleared = getattr(self, "_env_cleared_mask", None)
                changed_add = self._env_added_mask is None or int(np.sum(new_added != self._env_added_mask)) >= 1
                changed_clr = new_cleared is not None and (
                    self._env_cleared_mask is None or int(np.sum(new_cleared != self._env_cleared_mask)) >= 1
                )
                if changed_add or changed_clr:
                    self._env_added_mask = new_added
                    self._live_env_added_cells = int(np.sum(new_added))
                    if new_cleared is not None:
                        self._env_cleared_mask = new_cleared
                        self._live_env_cleared_cells = int(np.sum(new_cleared))
                    self._env_last_save_ts = time.monotonic()
                    try:
                        self._persist_live_env_unlocked(smap)
                        self.get_logger().info(
                            f"[LIVE_ENV] Stamped confirmed bumper obstacle v{self._live_env_version}: "
                            f"+{self._live_env_added_cells} occ cells"
                        )
                    except Exception as exc:
                        self.get_logger().warning(f"Live env confirmed bumper save failed: {exc}")
        yml_p = self._env_yaml_path()
        if stamped > 0 and yml_p and os.path.exists(yml_p):
            self._sync_nav2_live_map_async(yml_p, force=True)

    def _record_rear_obstacle(self):
        """Record a rear un-bumpered contact point in map frame and publish to bumper_layer."""
        if self.mode != "nav" or not self.engaged or self.busy_maneuver == "dock_backup":
            return
        rx, ry, ryaw = float(self.amcl_pose[0]), float(self.amcl_pose[1]), float(self.amcl_pose[2])
        ca, sa = math.cos(ryaw), math.sin(ryaw)
        now = time.monotonic()
        with self._bumper_lock:
            for lx, ly in ((-0.18, -0.08), (-0.18, 0.0), (-0.18, 0.08)):
                mx = rx + lx * ca - ly * sa
                my = ry + lx * sa + ly * ca
                self._bumper_hits.append((now, mx, my))
        self._publish_bumper_cloud()

    def _clear_costmaps(self, keep_bumpers: bool = False, drop_nearby_confirmed_m: float = 0.0):
        """Clear global costmap to recover from stale transient obstacles."""
        if not keep_bumpers or drop_nearby_confirmed_m > 0.0:
            rx, ry = float(self.amcl_pose[0]), float(self.amcl_pose[1])
            with self._bumper_lock:
                if not keep_bumpers:
                    self._bumper_hits.clear()
                if drop_nearby_confirmed_m > 0.0 and hasattr(self, "_confirmed_obstacles"):
                    self._confirmed_obstacles = [
                        (ts, mx, my)
                        for ts, mx, my in self._confirmed_obstacles
                        if math.hypot(mx - rx, my - ry) >= float(drop_nearby_confirmed_m)
                    ]
        try:
            if self.cli_clear_global.wait_for_service(timeout_sec=1.0):
                ev = threading.Event()
                fut = self.cli_clear_global.call_async(ClearEntireCostmap.Request())
                fut.add_done_callback(lambda _: ev.set())
                ev.wait(timeout=2.0)
                self._wait_fresh_scan(timeout=2.0)
                time.sleep(0.35)
        except Exception:
            pass
        has_confirmed = bool(getattr(self, "_confirmed_obstacles", []))
        if keep_bumpers or has_confirmed:
            self._publish_bumper_cloud()
            time.sleep(0.40)
            time.sleep(0.20)

    def _front_corner_tight(self, thresh_m: float = 0.260, turn_rad: float = 0.0) -> bool:
        """True if D-corner swing arc will collide (>=2 rays) during rotation or tight front-corner sector."""
        ranges = self.last_ranges
        lx_off, ly_off = self._laser_offset()
        d_front_x = float(self.kinematics.get("d_front_x", 0.1525))
        d_half_w = float(self.kinematics.get("d_half_w", 0.165))
        d_rear_r = float(self.kinematics.get("d_rear_r", 0.175))
        rear_cx = min(0.0, -(d_rear_r - d_half_w))

        def _d_clr(px: float, py: float) -> float:
            if px >= rear_cx:
                dx = px - d_front_x
                dy = abs(py) - d_half_w
                if dx <= 0.0 and dy <= 0.0:
                    return max(dx, dy)
                return math.hypot(max(0.0, dx), max(0.0, dy))
            return math.hypot(px - rear_cx, py) - d_half_w

        if abs(float(turn_rad)) > 0.05:
            n_steps = max(2, int(math.ceil(abs(float(turn_rad)) / math.radians(12.0))))
            angs = [float(turn_rad) * (k / float(n_steps)) for k in range(1, n_steps + 1)]
            rot_cs = [(math.cos(a), math.sin(a)) for a in angs]
            hits = 0
            for deg in range(360):
                r = ranges[deg]
                if not (0.16 <= r <= 0.70):
                    continue
                a = math.radians(deg)
                px = lx_off + r * math.cos(a)
                py = ly_off + r * math.sin(a)
                clr0 = _d_clr(px, py)
                min_clr = min(_d_clr(c * px + s * py, -s * px + c * py) for c, s in rot_cs)
                # Ignore parallel side wall that is outside or moving strictly further away
                if clr0 < 0.025 and min_clr >= (clr0 - 0.002) and min_clr > 0.0:
                    continue
                if min_clr < 0.006:
                    hits += 1
                    if hits >= 2:
                        return True
            return False

        tight = 0
        for deg in range(360):
            r = ranges[deg]
            if not (0.16 <= r <= 1.2):
                continue
            a = math.radians(deg)
            px = lx_off + r * math.cos(a)
            py = ly_off + r * math.sin(a)
            if px >= 0.06 and abs(py) <= (d_half_w + 0.025) and math.hypot(px, py) < thresh_m:
                tight += 1
                if tight >= 2:
                    return True
        return False

    def _escape_open_space(self, prefer_back: bool = True) -> bool:
        """Scan 8 LIDAR sectors and drive toward the clearest direction."""
        if not self.engaged or not self.auto_mode or not self.sock or self.wheel_drops:
            return False
        ranges = list(self.last_ranges)
        sector_min = {}
        sector_clear = {}
        for center in (0, 45, 90, 135, 180, 225, 270, 315):
            vals = []
            for d_off in range(-20, 21):
                deg = (center + d_off) % 360
                r = ranges[deg]
                if 0.16 <= r <= 5.05:
                    vals.append(r)
            if len(vals) >= 4:
                vals.sort()
                sector_min[center] = vals[0]
                sector_clear[center] = vals[max(0, int(0.20 * (len(vals) - 1)))]
            else:
                sector_min[center] = 0.0
                sector_clear[center] = 0.0

        bumped_front = bool(self.last_bump_event_mask & 15)
        recent_rear = (time.monotonic() - self._last_rear_collision_ts) < 30.0
        tight_profile = self.motion_profile in ("edge", "clean")
        if (
            prefer_back
            and not recent_rear
            and sector_min.get(180, 0.0) > 0.30
            and ((not tight_profile) or bumped_front or sector_min.get(0, 0.0) < 0.28)
        ):
            bk_mm = 55 if tight_profile else 120
            bk_spd = 60 if tight_profile else 70
            self.get_logger().info(
                f"Recovery escape: backing {bk_mm}mm (rear_min={sector_min[180]:.2f}m, fwd_min={sector_min.get(0, 0.0):.2f}m, bump_mask={self.last_bump_event_mask})"
            )
            self.move_done_ev.clear()
            self._send_line(f"#MOVE -{bk_mm} {bk_spd}")
            self.move_done_ev.wait(timeout=4.5)
            self.last_bump_event_mask = 0
            self._wait_fresh_scan(timeout=2.0)
            return True

        scores = {c: 0.6 * sector_min[c] + 0.4 * sector_clear[c] for c in sector_min}
        if bumped_front or prefer_back:
            scores[0] = scores.get(0, 0.0) - 2.0
        if self.last_bump_event_mask & 3:
            scores[45] = scores.get(45, 0.0) - 0.15
        if self.last_bump_event_mask & 12:
            scores[315] = scores.get(315, 0.0) - 0.15
        rx_o, ry_o, rth_o = float(self.amcl_pose[0]), float(self.amcl_pose[1]), float(self.amcl_pose[2])
        now_o = time.monotonic()
        with self._bumper_lock:
            near_conf = [
                math.atan2(my - ry_o, mx - rx_o)
                for ts, mx, my in getattr(self, "_confirmed_obstacles", [])
                if (now_o - ts) <= 900.0 and 0.05 <= math.hypot(mx - rx_o, my - ry_o) <= 0.60
            ]
        for c in list(scores.keys()):
            w_ang = wrap_angle(rth_o + math.radians(c))
            if any(abs(wrap_angle(w_ang - c_ang)) <= math.radians(45.0) for c_ang in near_conf):
                scores[c] = scores.get(c, 0.0) - 1.5
        if sector_min.get(180, 0.0) <= 0.30 or recent_rear:
            scores[180] = -1.0
        best_sec = max(scores, key=lambda k: scores[k])
        if sector_min.get(best_sec, 0.0) <= 0.22:
            return False

        rel = math.radians(best_sec if best_sec <= 180 else best_sec - 360)
        move_mm = (110 if sector_min[best_sec] >= 0.34 else 80) if self.motion_profile == "edge" else (220 if sector_min[best_sec] >= 0.34 else 120)
        move_spd = 80 if sector_min[best_sec] >= 0.34 else 70
        self.get_logger().info(
            f"Recovery escape: turning {math.degrees(rel):+.0f}deg (min={sector_min[best_sec]:.2f}m, clr={sector_clear[best_sec]:.2f}m) -> +{move_mm}mm"
        )
        if abs(rel) > 0.15:
            if self._front_corner_tight(0.245):
                if not recent_rear and sector_min.get(180, 0.0) > 0.36:
                    self.get_logger().info("D-corner tight before escape rotation -> backing 55mm first")
                    self.move_done_ev.clear()
                    self._send_line("#MOVE -55 60")
                    self.move_done_ev.wait(timeout=4.0)
                    self._wait_fresh_scan(timeout=2.0)
                elif not bumped_front and sector_min.get(0, 0.0) >= 0.32:
                    self.get_logger().info("D-corner tight before escape rotation -> pulling forward 90mm first")
                    self.move_done_ev.clear()
                    self._send_line("#MOVE 90 70")
                    self.move_done_ev.wait(timeout=4.0)
                    self._wait_fresh_scan(timeout=2.0)
            self.rotate_done_ev.clear()
            self._send_line(f"#ROTATE_REL {rel:.4f}")
            self.rotate_done_ev.wait(timeout=5.0)
        self.move_done_ev.clear()
        self._send_line(f"#MOVE {move_mm} {move_spd}")
        self.move_done_ev.wait(timeout=5.5)
        self.last_bump_event_mask = 0
        self._wait_fresh_scan(timeout=2.5)
        return True

    def _spin_relocalize(self):
        """Perform small +/-0.60 rad sweeps with fresh scans to refresh AMCL and clear costmaps."""
        if not self.engaged or not self.auto_mode or not self.sock or self.wheel_drops:
            return
        if self._front_corner_tight(0.245):
            rear_vals = [self.last_ranges[d] for d in range(155, 206) if 0.16 <= self.last_ranges[d] <= 5.05]
            rear_min = min(rear_vals) if rear_vals else 0.0
            if rear_min > 0.28:
                self.get_logger().info("D-corner tight before spin relocalize -> backing 90mm first")
                self.move_done_ev.clear()
                self._send_line("#MOVE -90 70")
                self.move_done_ev.wait(timeout=4.0)
                self._wait_fresh_scan(timeout=2.0)
            else:
                self.get_logger().info("Skipping spin relocalize: boxed in around D-corners")
                self._clear_costmaps()
                return
        self.get_logger().info("Recovery spin relocalization (+/-0.60 rad)")
        for ang in (0.60, -0.60):
            self.rotate_done_ev.clear()
            self._send_line(f"#ROTATE_REL {ang:.4f}")
            self.rotate_done_ev.wait(timeout=5.0)
            self._wait_fresh_scan(timeout=2.5)
        self._clear_costmaps()

    def _load_static_map(self):
        """Lazily load and cache static house map arrays from /data/maps for scan-to-map matching."""
        if self._static_map_cache is not None:
            return self._static_map_cache
        yaml_p = "/data/maps/map.yaml"
        pgm_p = "/data/maps/map.pgm"
        if not (os.path.exists(yaml_p) and os.path.exists(pgm_p)):
            return None
        try:
            res = 0.05
            ox, oy = 0.0, 0.0
            with open(yaml_p, "r", encoding="utf-8") as f:
                for ln in f:
                    if ln.startswith("resolution:"):
                        res = float(ln.split(":", 1)[1])
                    elif ln.startswith("origin:"):
                        orig = json.loads(ln.split(":", 1)[1])
                        ox, oy = float(orig[0]), float(orig[1])
            with Image.open(pgm_p) as im:
                arr = np.array(im.convert("L"))
            h, w = arr.shape
            occ = arr < 100
            free = arr >= 230
            dist_map = self._compute_dist_map(occ, res)
            self._static_map_cache = {
                "arr": arr,
                "pgm_path": pgm_p,
                "occ": occ,
                "free": free,
                "dist_map": dist_map,
                "res": res,
                "ox": ox,
                "oy": oy,
                "h": h,
                "w": w,
            }
            return self._static_map_cache
        except Exception as exc:
            self.get_logger().warning(f"Static map load failed: {exc}")
            return None

    @staticmethod
    def _compute_dist_map(occ: np.ndarray, res: float, d_cap: float = 1.5) -> np.ndarray:
        """Compute Euclidean-like distance transform (capped at d_cap m) from occupied cells."""
        dist_map = np.where(occ, 0.0, d_cap).astype(np.float32)
        diag = float(res) * 1.41421356
        max_steps = int(math.ceil(d_cap / max(float(res), 0.01)))
        for _ in range(max_steps):
            dp = np.pad(dist_map, 1, constant_values=d_cap)
            nd = np.minimum(dist_map, np.minimum(dp[:-2, 1:-1] + res, dp[2:, 1:-1] + res))
            nd = np.minimum(nd, np.minimum(dp[1:-1, :-2] + res, dp[1:-1, 2:] + res))
            nd = np.minimum(nd, np.minimum(dp[:-2, :-2] + diag, dp[:-2, 2:] + diag))
            nd = np.minimum(nd, np.minimum(dp[2:, :-2] + diag, dp[2:, 2:] + diag))
            if np.array_equal(nd, dist_map):
                break
            dist_map = nd
        return dist_map

    def _env_paths(self) -> tuple:
        map_pgm = getattr(self, "map_pgm_path", None)
        base_dir = os.path.dirname(map_pgm) if map_pgm else "/data/maps"
        return (os.path.join(base_dir, "live_env_delta.npy"), os.path.join(base_dir, "map_live_plan.pgm"))

    def _env_yaml_path(self) -> str:
        _, pgm_p = self._env_paths()
        return os.path.join(os.path.dirname(pgm_p), "map_live_plan.yaml")

    @staticmethod
    def _filter_live_added_clusters(added_mask: np.ndarray, min_cells: int = 6) -> np.ndarray:
        """Drop isolated <min_cells speckles using 5x5 neighborhood BFS, matching coverage_planner."""
        if added_mask is None or not np.any(added_mask):
            return added_mask if added_mask is not None else np.zeros((0, 0), dtype=bool)
        h, w = added_mask.shape
        out = np.zeros((h, w), dtype=bool)
        vis = np.zeros((h, w), dtype=bool)
        ay_list, ax_list = np.where(added_mask)
        for r0, c0 in zip(ay_list.tolist(), ax_list.tolist()):
            if vis[r0, c0]:
                continue
            comp = []
            q = deque([(r0, c0)])
            vis[r0, c0] = True
            while q:
                cr, cc = q.popleft()
                comp.append((cr, cc))
                for dr in (-2, -1, 0, 1, 2):
                    nr = cr + dr
                    if nr < 0 or nr >= h:
                        continue
                    for dc in (-2, -1, 0, 1, 2):
                        if dr == 0 and dc == 0:
                            continue
                        nc = cc + dc
                        if 0 <= nc < w and added_mask[nr, nc] and not vis[nr, nc]:
                            vis[nr, nc] = True
                            q.append((nr, nc))
            if len(comp) >= min_cells:
                for rr, cc in comp:
                    out[rr, cc] = True
        return out

    def _get_live_plan_map(self, smap: dict):
        """Return planning map dict incorporating live furniture additions & clearings."""
        if smap is None:
            return None
        h, w = int(smap["h"]), int(smap["w"])
        ver = int(getattr(self, "_live_env_version", 0))
        added_m = getattr(self, "_env_added_mask", None)
        cleared_m = getattr(self, "_env_cleared_mask", None)
        has_mem = (
            added_m is not None and cleared_m is not None
            and added_m.shape == (h, w) and cleared_m.shape == (h, w)
        )
        _, pgm_p = self._env_paths()
        has_disk = bool(pgm_p and os.path.exists(pgm_p))
        if has_mem and not (np.any(added_m) or np.any(cleared_m)):
            return smap
        if (not has_mem) and (not has_disk):
            return smap
        disk_key = os.path.getmtime(pgm_p) if ((not has_mem) and has_disk) else 0.0
        cache_key = (ver, h, w, disk_key)
        cached = getattr(self, "_live_plan_map_cache", None)
        if cached is not None and getattr(self, "_live_plan_map_ver", None) == cache_key:
            return cached
        if has_mem:
            shifted_occ = getattr(self, "_env_shifted_occ", None)
            if shifted_occ is not None and shifted_occ.shape == (h, w):
                non_shifted = added_m & smap["free"] & (~shifted_occ)
                added_solid = (
                    self._filter_live_added_clusters(non_shifted, min_cells=6)
                    | (added_m & shifted_occ)
                    | (added_m & (~smap["free"]))
                )
            else:
                added_solid = self._filter_live_added_clusters(added_m & smap["free"], min_cells=6) | (added_m & (~smap["free"]))
            if not (np.any(added_solid) or np.any(cleared_m)):
                return smap
            occ_live = (smap["occ"] | added_solid) & (~cleared_m)
            free_live = (smap["free"] & (~added_solid)) | cleared_m
            arr_live = np.array(smap.get("arr", np.where(smap["occ"], 0, np.where(smap["free"], 254, 205))), dtype=np.uint8, copy=True)
            arr_live[added_solid] = 0
            arr_live[cleared_m] = 254
        else:
            try:
                with open(pgm_p, "rb") as _lfp:
                    with Image.open(_lfp) as lim:
                        arr_live = np.array(lim.convert("L"))
                if arr_live.shape != (h, w):
                    return smap
                base_arr = smap.get("arr")
                added_raw = smap["free"] & (arr_live < 100)
                added_unk = (~smap["free"]) & (~smap["occ"]) & (arr_live < 100)
                added_solid = self._filter_live_added_clusters(added_raw, min_cells=6) | added_unk
                if base_arr is not None and base_arr.shape == (h, w):
                    cleared_d = (base_arr < 230) & (arr_live >= 230)
                else:
                    cleared_d = (~smap["free"]) & (arr_live >= 230)
                if not (np.any(added_solid) or np.any(cleared_d)):
                    return smap
                occ_live = (smap["occ"] | added_solid) & (~cleared_d)
                free_live = (smap["free"] & (~added_solid)) | cleared_d
                arr_live = np.array(
                    base_arr if base_arr is not None else np.where(smap["occ"], 0, np.where(smap["free"], 254, 205)),
                    dtype=np.uint8,
                    copy=True,
                )
                arr_live[added_solid] = 0
                arr_live[cleared_d] = 254
            except Exception:
                return smap
        dist_live = self._compute_dist_map(occ_live, float(smap["res"]))
        live_smap = {
            "arr": arr_live,
            "pgm_path": pgm_p if has_disk else smap.get("pgm_path", "/data/maps/map.pgm"),
            "occ": occ_live,
            "free": free_live,
            "dist_map": dist_live,
            "res": float(smap["res"]),
            "ox": float(smap["ox"]),
            "oy": float(smap["oy"]),
            "h": h,
            "w": w,
        }
        self._live_plan_map_cache = live_smap
        self._live_plan_map_ver = cache_key
        return live_smap

    def _sync_nav2_live_map_async(self, yaml_path: str, force: bool = False):
        """Non-blocking LoadMap call on /map_server/load_map + clear global costmap."""
        cli_load = getattr(self, "cli_load_map", None)
        if cli_load is None or not yaml_path or not os.path.exists(yaml_path):
            return
        ver = int(getattr(self, "_live_env_version", 0))
        if (not force) and ver == int(getattr(self, "_nav2_live_map_ver", -1)):
            return
        if getattr(self, "_nav2_live_map_syncing", False):
            return
        self._nav2_live_map_syncing = True

        def _worker():
            try:
                if not cli_load.wait_for_service(timeout_sec=1.5):
                    return
                req = LoadMap.Request()
                req.map_url = str(yaml_path)
                fut = cli_load.call_async(req)
                ev = threading.Event()
                fut.add_done_callback(lambda _: ev.set())
                if ev.wait(timeout=5.0) and fut.result() is not None and int(fut.result().result) == 0:
                    self._nav2_live_map_ver = ver
                    cli_clr = getattr(self, "cli_clear_global", None)
                    if cli_clr is not None and cli_clr.service_is_ready():
                        cli_clr.call_async(ClearEntireCostmap.Request())
                    self.get_logger().info(f"[LIVE_ENV] Nav2 map_server synced -> {yaml_path} (v{ver})")
            except Exception as exc:
                self.get_logger().warning(f"Nav2 live map sync failed: {exc}")
            finally:
                self._nav2_live_map_syncing = False

        threading.Thread(target=_worker, daemon=True, name="nav2_live_map_sync").start()

    @staticmethod
    def _dilate_8(mask: np.ndarray, steps: int = 2) -> np.ndarray:
        """8-connected binary dilation for `steps` cells."""
        out = mask.copy()
        for _ in range(steps):
            p = np.pad(out, 1, constant_values=False)
            out = (
                p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
                | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:] | out
            )
        return out

    def _compute_live_env_masks(self, free: np.ndarray) -> tuple:
        """Compute live added/cleared masks using rigid island reconciliation when available."""
        base_smap = getattr(self, "_env_base_smap", None)
        islands = getattr(self, "_env_furniture_islands", None)
        if base_smap is not None and islands is not None:
            rec = reconcile_furniture_map(
                base_smap,
                islands,
                self._env_log_odds,
                self._env_structural_mask,
                getattr(self, "_env_occ_structural", None),
                self._env_interior_clearable,
                wall_clearable=getattr(self, "_env_wall_clearable", None),
                wall_unk=getattr(self, "_env_wall_unk", None),
            )
            self._env_reconciled_arr = rec["arr"]
            self._env_shifted_occ = rec["shifted_occ"]
            self._env_shifted_islands = rec["shifted_islands"]
            self._env_removed_islands = rec["removed_islands"]
            return rec["added_mask"], rec["cleared_mask"]
        log_odds = self._env_log_odds
        interior_clr = self._env_interior_clearable
        wall_clr = getattr(self, "_env_wall_clearable", None)
        occ_st = getattr(self, "_env_occ_structural", None)
        rev_unk = getattr(self, "_env_wall_unk", None)
        cleared_int = interior_clr & (log_odds <= -2.0)
        new_cleared = (cleared_int | (wall_clr & (log_odds <= -2.6))) if wall_clr is not None else cleared_int
        if occ_st is not None and np.any(new_cleared & occ_st):
            wall_add_guard = self._dilate_8(occ_st & (~new_cleared), 2)
        else:
            wall_add_guard = self._env_structural_mask
        new_added = (~wall_add_guard) & free & (log_odds >= 2.2)
        if rev_unk is not None and np.any(new_cleared):
            near_cleared_2 = self._dilate_8(new_cleared, 2)
            new_added = new_added | (rev_unk & near_cleared_2 & (log_odds >= 2.2))
        return new_added, new_cleared

    def _ensure_live_env_grid(self, smap: dict) -> bool:
        """Initialize passive remapping log-odds grid separating walls from interior & wall-adjacent furniture."""
        h, w = int(smap["h"]), int(smap["w"])
        if self._env_log_odds is not None and self._env_log_odds.shape == (h, w):
            return True
        occ = smap.get("occ")
        free = smap.get("free")
        dmap = smap.get("dist_map")
        if occ is None or free is None or dmap is None:
            return False
        unknown = (~occ) & (~free)
        border_mask = np.zeros((h, w), dtype=bool)
        border_mask[0, :] = True
        border_mask[-1, :] = True
        border_mask[:, 0] = True
        border_mask[:, -1] = True
        ext_unk = np.zeros((h, w), dtype=bool)
        sy_list, sx_list = np.where(unknown & border_mask)
        if len(sy_list) > 0:
            q_ext = deque(zip(sy_list.tolist(), sx_list.tolist()))
            ext_unk[sy_list, sx_list] = True
            while q_ext:
                cr, cc = q_ext.popleft()
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and unknown[nr, nc] and not ext_unk[nr, nc]:
                        ext_unk[nr, nc] = True
                        q_ext.append((nr, nc))
        near_ext = self._dilate_8(ext_unk | border_mask, 3)
        interior_unk = unknown & (~ext_unk)
        solid_or_int = occ | interior_unk
        occ_structural = np.zeros((h, w), dtype=bool)
        occ_clearable = np.zeros((h, w), dtype=bool)
        vis = np.zeros((h, w), dtype=bool)
        oy_list, ox_list = np.where(solid_or_int)
        for r0, c0 in zip(oy_list.tolist(), ox_list.tolist()):
            if vis[r0, c0]:
                continue
            comp = []
            touches_ext = False
            q = deque([(r0, c0)])
            vis[r0, c0] = True
            while q:
                cr, cc = q.popleft()
                comp.append((cr, cc))
                if near_ext[cr, cc]:
                    touches_ext = True
                for dr in (-1, 0, 1):
                    nr = cr + dr
                    if nr < 0 or nr >= h:
                        continue
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nc = cc + dc
                        if 0 <= nc < w and solid_or_int[nr, nc] and not vis[nr, nc]:
                            vis[nr, nc] = True
                            q.append((nr, nc))
            if touches_ext or len(comp) > 700:
                for cr, cc in comp:
                    if occ[cr, cc]:
                        occ_structural[cr, cc] = True
            else:
                for cr, cc in comp:
                    occ_clearable[cr, cc] = True

        # Protect a 2-cell (0.10m) buffer ONLY around structural walls, never around clearable furniture islands
        structural = self._dilate_8(occ_structural, 2)
        interior_clearable = occ_clearable & (~structural)
        disp_p = os.path.join(os.path.dirname(self._env_paths()[1]), "map_display.pgm")
        if os.path.exists(disp_p):
            try:
                with open(disp_p, "rb") as _dfp:
                    with Image.open(_dfp) as dim:
                        darr = np.array(dim.convert("L"))
                if darr.shape == (h, w):
                    interior_clearable |= free & (darr < 50) & (~structural)
            except Exception:
                pass

        # Allow wall-adjacent furniture (<= 1.25m behind static free floor) to clear when through-rays prove space open
        border2 = np.zeros((h, w), dtype=bool)
        border2[:min(2, h), :] = True
        border2[max(0, h - 2):, :] = True
        border2[:, :min(2, w)] = True
        border2[:, max(0, w - 2):] = True
        near_static_free = free.copy()
        for _ in range(25):
            pf = np.pad(near_static_free, 1, constant_values=False)
            near_static_free = pf[:-2, 1:-1] | pf[2:, 1:-1] | pf[1:-1, :-2] | pf[1:-1, 2:] | near_static_free
        wall_clearable = (occ_structural | unknown) & near_static_free & (~border2) & (~interior_clearable)

        log_odds = np.zeros((h, w), dtype=np.float32)

        self._env_structural_mask = structural
        self._env_occ_structural = occ_structural
        self._env_wall_unk = unknown & (~interior_clearable)
        self._env_wall_clearable = wall_clearable
        self._env_interior_clearable = interior_clearable
        self._env_near_static_free = near_static_free
        self._env_log_odds = log_odds
        self._env_base_smap = smap
        self._env_furniture_islands = extract_furniture_islands(smap)
        self._env_reconciled_arr = None
        self._env_shifted_occ = np.zeros((h, w), dtype=bool)
        self._env_shifted_islands = []
        self._env_removed_islands = []
        self._env_added_mask, self._env_cleared_mask = self._compute_live_env_masks(free)
        self._live_env_added_cells = int(np.sum(self._env_added_mask))
        self._live_env_cleared_cells = int(np.sum(self._env_cleared_mask))
        return True

    def _persist_live_env_unlocked(self, smap: dict):
        _, pgm_p = self._env_paths()
        os.makedirs(os.path.dirname(pgm_p), exist_ok=True)
        rec_arr = getattr(self, "_env_reconciled_arr", None)
        if rec_arr is not None and rec_arr.shape == (int(smap["h"]), int(smap["w"])):
            out_arr = np.array(rec_arr, dtype=np.uint8, copy=True)
        else:
            arr = smap.get("arr")
            if arr is None:
                arr = np.where(smap["occ"], 0, np.where(smap["free"], 254, 205)).astype(np.uint8)
            out_arr = np.array(arr, dtype=np.uint8, copy=True)
        out_arr[self._env_added_mask] = 0
        out_arr[self._env_cleared_mask] = 254
        tmp_pgm = f"{pgm_p}.tmp.{os.getpid()}.pgm"
        Image.fromarray(out_arr, mode="L").save(tmp_pgm, format="PPM")
        os.replace(tmp_pgm, pgm_p)
        yaml_p = self._env_yaml_path()
        res = float(smap.get("res", 0.05))
        ox = float(smap.get("ox", 0.0))
        oy = float(smap.get("oy", 0.0))
        yaml_txt = (
            f"image: {os.path.basename(pgm_p)}\n"
            f"resolution: {res:.6f}\n"
            f"origin: [{ox:.6f}, {oy:.6f}, 0.0]\n"
            "negate: 0\n"
            "occupied_thresh: 0.65\n"
            "free_thresh: 0.196\n"
        )
        tmp_yml = f"{yaml_p}.tmp.{os.getpid()}.yaml"
        with open(tmp_yml, "w", encoding="utf-8") as yf:
            yf.write(yaml_txt)
        os.replace(tmp_yml, yaml_p)
        self._live_plan_map_cache = None
        self._live_plan_map_ver = -1

    def _update_live_env_from_scan(
        self,
        smap: dict,
        ranges: list,
        rx: float,
        ry: float,
        rth: float,
        force_save: bool = False,
    ) -> bool:
        """Passively accumulate localized LIDAR hits & free rays into live furniture overlay."""
        if smap is None or ranges is None:
            return False
        env_lock = getattr(self, "_env_lock", None)
        with (env_lock if env_lock is not None else nullcontext()):
            if not self._ensure_live_env_grid(smap):
                return False
            h, w, res, ox, oy = int(smap["h"]), int(smap["w"]), float(smap["res"]), float(smap["ox"]), float(smap["oy"])
            inv_res = 1.0 / res
            free = smap["free"]
            degs = np.arange(0, 360, 2)
            r_sub = np.asarray(ranges, dtype=np.float32)[degs]
            valid = np.isfinite(r_sub) & (r_sub >= 0.16) & (r_sub <= 3.80)
            if int(np.sum(valid)) < 10:
                return False

            lx_off, ly_off = self._laser_offset()
            ca_s, sa_s = math.cos(rth), math.sin(rth)
            tx_s = float(rx) + ca_s * lx_off - sa_s * ly_off
            ty_s = float(ry) + sa_s * lx_off + ca_s * ly_off

            rs = r_sub[valid]
            angs = float(rth) + np.radians(degs[valid]).astype(np.float32)
            cs = np.cos(angs)
            ss = np.sin(angs)

            occ_st = getattr(self, "_env_occ_structural", None)
            rev_unk = getattr(self, "_env_wall_unk", None)
            wall_clr = getattr(self, "_env_wall_clearable", None)
            cur_cleared = self._env_cleared_mask
            if occ_st is not None and np.any(cur_cleared & occ_st):
                wall_add_guard = self._dilate_8(occ_st & (~cur_cleared), 2)
            else:
                wall_add_guard = self._env_structural_mask
            near_cleared_2 = self._dilate_8(cur_cleared, 2) if np.any(cur_cleared) else np.zeros((h, w), dtype=bool)

            # Hit cells (+0.85 on non-structural free cells, interior clearables, returning wall furniture, & revealed drywall)
            hx = tx_s + rs * cs
            hy = ty_s + rs * ss
            hc = np.rint((hx - ox) * inv_res).astype(np.int32)
            hr = (h - 1) - np.rint((hy - oy) * inv_res).astype(np.int32)
            inb_h = (hr >= 0) & (hr < h) & (hc >= 0) & (hc < w)
            near_sf = getattr(self, "_env_near_static_free", None)
            if near_sf is not None:
                hr_c = np.clip(hr, 0, h - 1)
                hc_c = np.clip(hc, 0, w - 1)
                hit_backs_alcove = inb_h & near_sf[hr_c, hc_c]
            else:
                hit_backs_alcove = inb_h
            if np.any(inb_h):
                h_flat = np.unique(hr[inb_h] * w + hc[inb_h])
                hr_u = h_flat // w
                hc_u = h_flat % w
                free_ok = free[hr_u, hc_u] & (~wall_add_guard[hr_u, hc_u])
                ic_ok = self._env_interior_clearable[hr_u, hc_u] & (~self._env_structural_mask[hr_u, hc_u])
                wall_restore_ok = (
                    (wall_clr[hr_u, hc_u] & occ_st[hr_u, hc_u] & (self._env_log_odds[hr_u, hc_u] < 0.0))
                    if (wall_clr is not None and occ_st is not None)
                    else np.zeros_like(free_ok)
                )
                revealed_wall_ok = (
                    (rev_unk[hr_u, hc_u] & near_cleared_2[hr_u, hc_u])
                    if rev_unk is not None
                    else np.zeros_like(free_ok)
                )
                keep_h = free_ok | ic_ok | wall_restore_ok | revealed_wall_ok
                if np.any(keep_h):
                    hr_k = hr_u[keep_h]
                    hc_k = hc_u[keep_h]
                    nv = self._env_log_odds[hr_k, hc_k] + 0.85
                    static_ic = (ic_ok[keep_h] & (~free[hr_k, hc_k])) | wall_restore_ok[keep_h]
                    nv = np.where(static_ic, np.minimum(0.0, nv), nv)
                    self._env_log_odds[hr_k, hc_k] = nv

            # Free through-ray cells (-0.55 on positive live hits, -0.45 on interior clearable, -0.30 on high-confidence wall alcoves)
            max_r = float(np.max(rs))
            steps = np.arange(0.22, max_r, 0.05, dtype=np.float32)
            if steps.size > 0:
                mask_s = steps[None, :] <= np.maximum(0.22, rs[:, None] - 0.12)
                if np.any(mask_s):
                    fx = (tx_s + steps[None, :] * cs[:, None])[mask_s]
                    fy = (ty_s + steps[None, :] * ss[:, None])[mask_s]
                    fc = np.rint((fx - ox) * inv_res).astype(np.int32)
                    fr = (h - 1) - np.rint((fy - oy) * inv_res).astype(np.int32)
                    inb_f = (fr >= 0) & (fr < h) & (fc >= 0) & (fc < w)
                    if np.any(inb_f):
                        f_flat = np.unique(fr[inb_f] * w + fc[inb_f])
                        fr_u = f_flat // w
                        fc_u = f_flat % w
                        decay = np.where(
                            self._env_log_odds[fr_u, fc_u] > 0.0,
                            0.55,
                            np.where(self._env_interior_clearable[fr_u, fc_u], 0.45, 0.0),
                        )
                        nz_d = decay > 0.0
                        if np.any(nz_d):
                            self._env_log_odds[fr_u[nz_d], fc_u[nz_d]] -= decay[nz_d]

                mask_ic_extra = (
                    (steps[None, :] > np.maximum(0.22, rs[:, None] - 0.12))
                    & (steps[None, :] <= np.maximum(0.22, rs[:, None] - 0.05))
                )
                if np.any(mask_ic_extra):
                    fxi = (tx_s + steps[None, :] * cs[:, None])[mask_ic_extra]
                    fyi = (ty_s + steps[None, :] * ss[:, None])[mask_ic_extra]
                    fci = np.rint((fxi - ox) * inv_res).astype(np.int32)
                    fri = (h - 1) - np.rint((fyi - oy) * inv_res).astype(np.int32)
                    inb_i = (fri >= 0) & (fri < h) & (fci >= 0) & (fci < w)
                    if np.any(inb_i):
                        i_flat = np.unique(fri[inb_i] * w + fci[inb_i])
                        fri_u = i_flat // w
                        fci_u = i_flat % w
                        ic_hit = self._env_interior_clearable[fri_u, fci_u]
                        if np.any(ic_hit):
                            self._env_log_odds[fri_u[ic_hit], fci_u[ic_hit]] -= 0.45

                if wall_clr is not None and occ_st is not None:
                    # Wall face requires >=0.20m through-ray margin behind hit (0.42 <= rs <= 2.20m) & hit must terminate within alcove band
                    valid_w = (rs >= 0.42) & (rs <= 2.20) & hit_backs_alcove
                    if np.any(valid_w):
                        mask_w = (steps[None, :] <= (rs[valid_w, None] - 0.20))
                        if np.any(mask_w):
                            fxw = (tx_s + steps[None, :] * cs[valid_w, None])[mask_w]
                            fyw = (ty_s + steps[None, :] * ss[valid_w, None])[mask_w]
                            fcw = np.rint((fxw - ox) * inv_res).astype(np.int32)
                            frw = (h - 1) - np.rint((fyw - oy) * inv_res).astype(np.int32)
                            inb_w = (frw >= 0) & (frw < h) & (fcw >= 0) & (fcw < w)
                            if np.any(inb_w):
                                fw_flat = np.unique(frw[inb_w] * w + fcw[inb_w])
                                frw_u = fw_flat // w
                                fcw_u = fw_flat % w
                                keep_w = wall_clr[frw_u, fcw_u] & occ_st[frw_u, fcw_u] & (self._env_log_odds[frw_u, fcw_u] <= 0.0)
                                if np.any(keep_w):
                                    self._env_log_odds[frw_u[keep_w], fcw_u[keep_w]] -= 0.30

                if wall_clr is not None and occ_st is not None:
                    # Unknown behind moved wall furniture requires >=0.08m margin (0.30 <= rs <= 2.20m) & hit must terminate within alcove band
                    valid_u = (rs >= 0.30) & (rs <= 2.20) & hit_backs_alcove
                    if np.any(valid_u):
                        mask_u = (steps[None, :] <= (rs[valid_u, None] - 0.08))
                        if np.any(mask_u):
                            fxu = (tx_s + steps[None, :] * cs[valid_u, None])[mask_u]
                            fyu = (ty_s + steps[None, :] * ss[valid_u, None])[mask_u]
                            fcu = np.rint((fxu - ox) * inv_res).astype(np.int32)
                            fru = (h - 1) - np.rint((fyu - oy) * inv_res).astype(np.int32)
                            inb_u = (fru >= 0) & (fru < h) & (fcu >= 0) & (fcu < w)
                            if np.any(inb_u):
                                fu_flat = np.unique(fru[inb_u] * w + fcu[inb_u])
                                fru_u = fu_flat // w
                                fcu_u = fu_flat % w
                                keep_u = wall_clr[fru_u, fcu_u] & (~occ_st[fru_u, fcu_u]) & (self._env_log_odds[fru_u, fcu_u] <= 0.0)
                                if np.any(keep_u):
                                    self._env_log_odds[fru_u[keep_u], fcu_u[keep_u]] -= 0.30

            np.clip(self._env_log_odds, -4.0, 6.0, out=self._env_log_odds)
            new_added, new_cleared = self._compute_live_env_masks(free)
            diff_n = int(np.sum(new_added != self._env_added_mask) + np.sum(new_cleared != self._env_cleared_mask))
            now_m = time.monotonic()
            last_nav2_sync_ts = float(getattr(self, "_env_last_nav2_sync_ts", 0.0))
            if ((diff_n >= 6) or (force_save and diff_n >= 1)) and (
                force_save or ((now_m - float(getattr(self, "_env_last_save_ts", 0.0))) >= 15.0)
            ):
                self._env_added_mask = new_added
                self._env_cleared_mask = new_cleared
                self._live_env_added_cells = int(np.sum(new_added))
                self._live_env_cleared_cells = int(np.sum(new_cleared))
                self._live_env_version = int(getattr(self, "_live_env_version", 0)) + 1
                self._env_last_save_ts = now_m
                try:
                    self._persist_live_env_unlocked(smap)
                    should_sync_nav2 = force_save or ((now_m - last_nav2_sync_ts) >= 15.0)
                    if should_sync_nav2:
                        self._env_last_nav2_sync_ts = now_m
                        self._sync_nav2_live_map_async(self._env_yaml_path())
                    self.get_logger().info(
                        f"[LIVE_ENV] Updated live furniture map v{self._live_env_version}: "
                        f"+{self._live_env_added_cells} occ / -{self._live_env_cleared_cells} cleared cells"
                    )
                except Exception as exc:
                    self.get_logger().warning(f"Live env save failed: {exc}")
                return True
            if (
                int(getattr(self, "_live_env_version", 0)) > int(getattr(self, "_nav2_live_map_ver", -1))
                and (now_m - last_nav2_sync_ts) >= 15.0
                and os.path.exists(self._env_yaml_path())
            ):
                self._env_last_nav2_sync_ts = now_m
                self._sync_nav2_live_map_async(self._env_yaml_path())
            return False

    def _stamp_live_env_obstacle(self, pts: list) -> bool:
        """Stamp confirmed recurring bumper obstacle points into the live furniture overlay."""
        if not pts:
            return False
        smap = self._load_static_map()
        if smap is None:
            return False
        env_lock = getattr(self, "_env_lock", None)
        with (env_lock if env_lock is not None else nullcontext()):
            if not self._ensure_live_env_grid(smap):
                return False
            h, w, res, ox, oy = int(smap["h"]), int(smap["w"]), float(smap["res"]), float(smap["ox"]), float(smap["oy"])
            free = smap["free"]
            rx, ry = float(self.amcl_pose[0]), float(self.amcl_pose[1])
            for mx, my in pts:
                if math.hypot(float(mx) - rx, float(my) - ry) < 0.16:
                    continue
                c = int(round((float(mx) - ox) / res))
                r = (h - 1) - int(round((float(my) - oy) / res))
                if 0 <= r < h and 0 <= c < w and free[r, c] and not self._env_structural_mask[r, c]:
                    self._env_log_odds[r, c] = min(6.0, float(self._env_log_odds[r, c]) + 3.5)
            if getattr(self, "_env_interior_clearable", None) is not None:
                new_added, new_cleared = self._compute_live_env_masks(free)
            else:
                new_added = (~self._env_structural_mask) & free & (self._env_log_odds >= 2.2)
                new_cleared = None
            diff_n = int(np.sum(new_added != self._env_added_mask))
            if diff_n >= 1:
                self._env_added_mask = new_added
                self._live_env_added_cells = int(np.sum(new_added))
                if new_cleared is not None:
                    self._env_cleared_mask = new_cleared
                    self._live_env_cleared_cells = int(np.sum(new_cleared))
                self._live_env_version = int(getattr(self, "_live_env_version", 0)) + 1
                self._env_last_save_ts = time.monotonic()
                try:
                    self._persist_live_env_unlocked(smap)
                    self._env_last_nav2_sync_ts = time.monotonic()
                    self._sync_nav2_live_map_async(self._env_yaml_path())
                    self.get_logger().info(
                        f"[LIVE_ENV] Stamped bumper obstacle in live map v{self._live_env_version}: "
                        f"+{self._live_env_added_cells} occ cells"
                    )
                except Exception as exc:
                    self.get_logger().warning(f"Live env bumper stamp failed: {exc}")
                return True
            return False

    def commit_furniture_updates(self) -> dict:
        """Commit verified session furniture updates to static maps and clear ephemeral live state."""
        res = {"committed": False, "shifted": 0, "removed": 0, "added_clusters": 0, "cleared_alcove_cells": 0}
        max_streak = int(getattr(self, "_run_max_drift_streak", 0))
        drift_pauses = int(getattr(self, "_run_drift_pauses", 0))
        if max_streak >= 20 or drift_pauses >= 2:
            self.get_logger().warning(
                f"[STATIC_FURNITURE_COMMIT] Skipped due to localization drift "
                f"(max_streak={max_streak}, drift_pauses={drift_pauses})"
            )
            self._static_map_cache = None
            self._env_base_smap = None
            self._env_furniture_islands = None
            self._env_reconciled_arr = None
            self._reset_live_env()
            return {**res, "skipped_reason": "localization_drift"}
        env_lock = getattr(self, "_env_lock", None)
        with (env_lock if env_lock is not None else nullcontext()):
            base_smap = getattr(self, "_env_base_smap", None)
            islands = getattr(self, "_env_furniture_islands", None)
            log_odds = getattr(self, "_env_log_odds", None)
            if log_odds is not None and base_smap is not None and islands is not None:
                map_pgm = getattr(self, "map_pgm_path", None) or "/data/maps/map.pgm"
                disp_pgm = os.path.join(os.path.dirname(map_pgm), "map_display.pgm")
                try:
                    res = commit_furniture_updates_to_static(
                        map_pgm,
                        disp_pgm,
                        base_smap,
                        islands,
                        log_odds,
                        self._env_structural_mask,
                        getattr(self, "_env_occ_structural", None),
                        self._env_interior_clearable,
                        wall_clearable=getattr(self, "_env_wall_clearable", None),
                        wall_unk=getattr(self, "_env_wall_unk", None),
                    )
                    if res.get("committed"):
                        self.get_logger().info(f"[STATIC_FURNITURE_COMMIT] {res}")
                except Exception as exc:
                    self.get_logger().warning(f"Static furniture commit failed: {exc}")
            self._static_map_cache = None
            self._env_base_smap = None
            self._env_furniture_islands = None
            self._env_reconciled_arr = None
        self._reset_live_env()
        return res

    def _reset_live_env(self) -> dict:
        """Clear ephemeral live furniture deltas and delete map_live_plan.pgm/yaml."""
        env_lock = getattr(self, "_env_lock", None)
        with (env_lock if env_lock is not None else nullcontext()):
            if self._env_log_odds is not None:
                self._env_log_odds.fill(0.0)
                if self._env_added_mask is not None:
                    self._env_added_mask.fill(False)
                if self._env_cleared_mask is not None:
                    self._env_cleared_mask.fill(False)
            self._env_reconciled_arr = None
            self._env_shifted_occ = None
            self._env_shifted_islands = []
            self._env_removed_islands = []
            self._live_env_added_cells = 0
            self._live_env_cleared_cells = 0
            self._run_max_drift_streak = 0
            self._run_drift_pauses = 0
            self._live_env_version = int(getattr(self, "_live_env_version", 0)) + 1
            self._live_plan_map_cache = None
            self._live_plan_map_ver = -1
            for p in (*self._env_paths(), self._env_yaml_path()):
                try:
                    if os.path.exists(p):
                        os.remove(p)
                except Exception:
                    pass
        if os.path.exists("/data/maps/map.yaml"):
            self._sync_nav2_live_map_async("/data/maps/map.yaml", force=True)
        return {"success": True, "live_env_version": self._live_env_version}

    @staticmethod
    def _extract_chamfer_pts(ranges: list, step: int = 3, laser_x: float = -0.0929, laser_y: float = -0.0007):
        rx_l = []
        ry_l = []
        for deg in range(0, 360, step):
            r = ranges[deg]
            if 0.20 <= r <= 4.80:
                a = math.radians(deg)
                rx_l.append(laser_x + r * math.cos(a))
                ry_l.append(laser_y + r * math.sin(a))
        if len(rx_l) < 30:
            return None
        return np.asarray(rx_l, dtype=np.float32), np.asarray(ry_l, dtype=np.float32)

    @staticmethod
    def _chamfer_eval_single(smap: dict, rel_x: np.ndarray, rel_y: np.ndarray, x: float, y: float, yaw: float) -> float:
        """Mean capped Chamfer distance (m, cap 0.40m) from projected scan points to nearest static map wall."""
        dist_map = smap["dist_map"]
        h, w, res, ox, oy = smap["h"], smap["w"], smap["res"], smap["ox"], smap["oy"]
        ca = math.cos(yaw)
        sa = math.sin(yaw)
        wx = x + ca * rel_x - sa * rel_y
        wy = y + sa * rel_x + ca * rel_y
        cols = np.rint((wx - ox) / res).astype(np.int32)
        rows = (h - 1) - np.rint((wy - oy) / res).astype(np.int32)
        inb = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        errs = np.full(rel_x.shape[0], 0.40, dtype=np.float32)
        if np.any(inb):
            errs[inb] = np.minimum(dist_map[rows[inb], cols[inb]], 0.40)
        return float(np.mean(errs))

    @staticmethod
    def _chamfer_eval_stats(
        smap: dict,
        rel_x: np.ndarray,
        rel_y: np.ndarray,
        x: float,
        y: float,
        yaw: float,
        keep_frac: float = 0.62,
    ) -> tuple:
        """Return (raw_mean, trimmed_err, inlier_frac) against static map walls (cap 0.40m, inlier <= 0.10m)."""
        dist_map = smap["dist_map"]
        h, w, res, ox, oy = smap["h"], smap["w"], smap["res"], smap["ox"], smap["oy"]
        ca = math.cos(yaw)
        sa = math.sin(yaw)
        wx = x + ca * rel_x - sa * rel_y
        wy = y + sa * rel_x + ca * rel_y
        cols = np.rint((wx - ox) / res).astype(np.int32)
        rows = (h - 1) - np.rint((wy - oy) / res).astype(np.int32)
        inb = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        errs = np.full(rel_x.shape[0], 0.40, dtype=np.float32)
        if np.any(inb):
            errs[inb] = np.minimum(dist_map[rows[inb], cols[inb]], 0.40)
        raw_mean = float(np.mean(errs))
        k = max(1, min(int(errs.size), int(round(float(errs.size) * float(keep_frac)))))
        trimmed_err = float(np.mean(np.partition(errs, k - 1)[:k]))
        inlier_frac = float(np.mean(errs <= 0.10))
        return raw_mean, trimmed_err, inlier_frac

    @staticmethod
    def _eval_pose_grid(
        smap: dict,
        rel_x: np.ndarray,
        rel_y: np.ndarray,
        cand_x: np.ndarray,
        cand_y: np.ndarray,
        yaws: np.ndarray,
        cur_x: float,
        cur_y: float,
        cur_yaw: float,
        prior_pos_w: float = 0.0,
        prior_yaw_w: float = 0.0,
        top_k: int = 6,
    ) -> list:
        """Vectorized evaluation over (cand_x/y, yaws), returning top scored tuples."""
        dist_map = smap["dist_map"]
        h, w, res, ox, oy = smap["h"], smap["w"], smap["res"], smap["ox"], smap["oy"]
        inv_res = 1.0 / res
        dpos_vec = np.hypot(cand_x - cur_x, cand_y - cur_y) if prior_pos_w > 0.0 else None
        out = []
        for tyaw in yaws:
            tyaw_f = float(tyaw)
            ca = math.cos(tyaw_f)
            sa = math.sin(tyaw_f)
            rot_x = ca * rel_x - sa * rel_y
            rot_y = sa * rel_x + ca * rel_y
            wx = cand_x[:, None] + rot_x[None, :]
            wy = cand_y[:, None] + rot_y[None, :]
            cols = np.rint((wx - ox) * inv_res).astype(np.int32)
            rows = (h - 1) - np.rint((wy - oy) * inv_res).astype(np.int32)
            inb = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
            errs = np.full(wx.shape, 0.40, dtype=np.float32)
            if np.any(inb):
                errs[inb] = np.minimum(dist_map[rows[inb], cols[inb]], 0.40)
            raw_sc = np.mean(errs, axis=1)
            tot_sc = raw_sc
            if dpos_vec is not None:
                tot_sc = tot_sc + prior_pos_w * dpos_vec
            if prior_yaw_w > 0.0:
                tot_sc = tot_sc + prior_yaw_w * abs(wrap_angle(tyaw_f - cur_yaw))
            k = min(top_k, int(tot_sc.size))
            top_idx = np.argpartition(tot_sc, k - 1)[:k]
            for idx in top_idx:
                out.append((float(tot_sc[idx]), float(raw_sc[idx]), float(cand_x[idx]), float(cand_y[idx]), tyaw_f))
        out.sort(key=lambda t: t[0])
        return out

    @classmethod
    def _fine_refine_peaks(
        cls,
        smap: dict,
        rel_x: np.ndarray,
        rel_y: np.ndarray,
        peaks: list,
        cur_x: float,
        cur_y: float,
        cur_yaw: float,
        xy_half_m: float = 0.10,
        xy_step_m: float = 0.025,
        yaw_half_deg: int = 4,
        yaw_step_deg: int = 1,
        prior_pos_w: float = 0.0,
        prior_yaw_w: float = 0.0,
    ):
        """Refine around distinct coarse peaks, returning (best_tot, best_raw, best_x, best_y, best_yaw)."""
        offs = np.arange(-xy_half_m, xy_half_m + 1e-4, xy_step_m, dtype=np.float32)
        dyaws = np.radians(np.arange(-yaw_half_deg, yaw_half_deg + 1, yaw_step_deg, dtype=np.float32))
        best = (9.9, 9.9, cur_x, cur_y, cur_yaw)
        for _, _, px, py, pyaw in peaks:
            fx, fy = np.meshgrid(px + offs, py + offs, indexing="ij")
            cand = cls._eval_pose_grid(
                smap,
                rel_x,
                rel_y,
                fx.ravel(),
                fy.ravel(),
                pyaw + dyaws,
                cur_x,
                cur_y,
                cur_yaw,
                prior_pos_w=prior_pos_w,
                prior_yaw_w=prior_yaw_w,
                top_k=1,
            )
            if cand and cand[0][0] < best[0]:
                t = cand[0]
                best = (t[0], t[1], t[2], t[3], wrap_angle(t[4]))
        return best

    @staticmethod
    def _filter_free_cands(smap: dict, cand_x: np.ndarray, cand_y: np.ndarray, require_strict_free: bool = True):
        h, w, res, ox, oy = smap["h"], smap["w"], smap["res"], smap["ox"], smap["oy"]
        mask_arr = smap["free"] if require_strict_free else (~smap["occ"])
        c_idx = np.rint((cand_x - ox) / res).astype(np.int32)
        r_idx = (h - 1) - np.rint((cand_y - oy) / res).astype(np.int32)
        inb = (r_idx >= 0) & (r_idx < h) & (c_idx >= 0) & (c_idx < w)
        ok = np.zeros_like(inb)
        ok[inb] = mask_arr[r_idx[inb], c_idx[inb]]
        return cand_x[ok], cand_y[ok]

    @staticmethod
    def _chamfer_ray_blocked_frac(
        smap: dict,
        rel_x: np.ndarray,
        rel_y: np.ndarray,
        x: float,
        y: float,
        yaw: float,
        laser_x: float = -0.0929,
        laser_y: float = -0.0007,
    ) -> float:
        """Fraction of interior laser rays (>=0.45m) passing through occupied or OOB static-map cells."""
        occ = smap["occ"]
        h, w, res, ox, oy = smap["h"], smap["w"], smap["res"], smap["ox"], smap["oy"]
        inv_res = 1.0 / res
        ca = math.cos(yaw)
        sa = math.sin(yaw)
        tx = x + ca * laser_x - sa * laser_y
        ty = y + sa * laser_x + ca * laser_y
        ex = x + ca * rel_x - sa * rel_y
        ey = y + sa * rel_x + ca * rel_y
        dx = ex - tx
        dy = ey - ty
        lengths = np.hypot(dx, dy)
        keep = lengths >= 0.45
        if int(np.sum(keep)) < 5:
            return 0.0
        dx = dx[keep]
        dy = dy[keep]
        lengths = lengths[keep]
        ux = dx / lengths
        uy = dy / lengths
        u = np.linspace(0.0, 1.0, 16, dtype=np.float32)[None, :]
        dists = 0.16 + u * (lengths[:, None] - 0.34)
        xs = tx + ux[:, None] * dists
        ys = ty + uy[:, None] * dists
        cols = np.rint((xs - ox) * inv_res).astype(np.int32)
        rows = (h - 1) - np.rint((ys - oy) * inv_res).astype(np.int32)
        inb = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        blocked_cells = ~inb
        if np.any(inb):
            blocked_cells[inb] = occ[rows[inb], cols[inb]]
        return float(np.mean(np.any(blocked_cells, axis=1)))

    @classmethod
    def _match_scan_chamfer(
        cls,
        smap: dict,
        ranges: list,
        cur_x: float,
        cur_y: float,
        cur_yaw: float,
        force_global: bool = False,
        laser_x: float = -0.0929,
        laser_y: float = -0.0007,
    ) -> dict:
        """Vectorized NumPy Chamfer scan matcher (wide or full-map global) against the static map distance field."""
        pts = cls._extract_chamfer_pts(ranges, step=3, laser_x=laser_x, laser_y=laser_y)
        if pts is None:
            return {"ok": False, "reason": "insufficient_scan"}
        rel_x, rel_y = pts
        h, w, res, ox, oy = smap["h"], smap["w"], smap["res"], smap["ox"], smap["oy"]
        raw_cur_err, cur_trim, cur_inlier = cls._chamfer_eval_stats(smap, rel_x, rel_y, cur_x, cur_y, cur_yaw)

        if force_global:
            rr = np.arange(4, h - 4, 5)
            cc = np.arange(4, w - 4, 5)
            r_grid, c_grid = np.meshgrid(rr, cc, indexing="ij")
            mask = smap["free"][r_grid, c_grid]
            cand_x = ox + c_grid[mask].astype(np.float32) * res
            cand_y = oy + ((h - 1) - r_grid[mask]).astype(np.float32) * res
            yaws = np.radians(np.arange(-180, 180, 15, dtype=np.float32))
            prior_pos_w = 0.0
            yaw_half = 7
        else:
            offs = np.arange(-1.10, 1.11, 0.10, dtype=np.float32)
            gx, gy = np.meshgrid(cur_x + offs, cur_y + offs, indexing="ij")
            cand_x, cand_y = cls._filter_free_cands(smap, gx.ravel(), gy.ravel(), require_strict_free=True)
            yaws = cur_yaw + np.radians(np.arange(-68, 69, 4, dtype=np.float32))
            prior_pos_w = 0.012
            yaw_half = 4

        if cand_x.size == 0:
            return {"ok": False, "cur_err": round(raw_cur_err, 4), "reason": "no_candidates"}

        cands = cls._eval_pose_grid(
            smap,
            rel_x,
            rel_y,
            cand_x,
            cand_y,
            yaws,
            cur_x,
            cur_y,
            cur_yaw,
            prior_pos_w=prior_pos_w,
            prior_yaw_w=0.0,
            top_k=16 if force_global else 6,
        )
        if not cands:
            return {"ok": False, "cur_err": round(raw_cur_err, 4), "reason": "no_candidates"}

        max_peaks = 8 if force_global else 3
        peaks = []
        for item in cands:
            if all(
                math.hypot(item[2] - p[2], item[3] - p[3]) > 0.40
                or abs(wrap_angle(item[4] - p[4])) > math.radians(25.0)
                for p in peaks
            ):
                peaks.append(item)
                if len(peaks) >= max_peaks:
                    break
        if force_global:
            cur_c = int(round((cur_x - ox) / res))
            cur_r = (h - 1) - int(round((cur_y - oy) / res))
            if 0 <= cur_r < h and 0 <= cur_c < w and bool(smap["free"][cur_r, cur_c]):
                if all(
                    math.hypot(cur_x - p[2], cur_y - p[3]) > 0.40
                    or abs(wrap_angle(cur_yaw - p[4])) > math.radians(25.0)
                    for p in peaks
                ):
                    peaks.append((0.0, raw_cur_err, cur_x, cur_y, cur_yaw))

        cur_blk = cls._chamfer_ray_blocked_frac(
            smap, rel_x, rel_y, cur_x, cur_y, cur_yaw, laser_x=laser_x, laser_y=laser_y
        )
        cur_eff = raw_cur_err + 0.30 * cur_blk

        refined = []
        for pk in peaks:
            _, r_raw, rx, ry, ryaw = cls._fine_refine_peaks(
                smap,
                rel_x,
                rel_y,
                [pk],
                cur_x,
                cur_y,
                cur_yaw,
                xy_half_m=0.10,
                xy_step_m=0.025,
                yaw_half_deg=yaw_half,
                yaw_step_deg=1,
                prior_pos_w=0.0,
                prior_yaw_w=0.0,
            )
            if force_global:
                r_blk = cls._chamfer_ray_blocked_frac(
                    smap, rel_x, rel_y, rx, ry, ryaw, laser_x=laser_x, laser_y=laser_y
                )
                r_eff = r_raw + 0.30 * r_blk
            else:
                r_blk = 0.0
                r_eff = r_raw
            refined.append((r_eff, r_raw, r_blk, rx, ry, ryaw))
        refined.sort(key=lambda t: t[0])
        best_eff, best_raw, best_blk, bx, by, byaw = refined[0]
        _, best_trim, best_inlier = cls._chamfer_eval_stats(smap, rel_x, rel_y, bx, by, byaw)
        second_raw = refined[1][1] if len(refined) >= 2 else 9.9
        dpos = math.hypot(bx - cur_x, by - cur_y)
        dyaw_deg = math.degrees(wrap_angle(byaw - cur_yaw))
        if force_global:
            accept = (best_raw < 0.12) and (best_blk <= 0.25)
            if accept and raw_cur_err < 0.055 and cur_inlier >= 0.70 and cur_blk <= 0.10 and dpos > 0.80:
                accept = (best_eff <= cur_eff - 0.035) and (best_blk <= 0.10)
        else:
            if best_raw >= 0.105 and raw_cur_err >= 0.20:
                best_blk = cls._chamfer_ray_blocked_frac(
                    smap, rel_x, rel_y, bx, by, byaw, laser_x=laser_x, laser_y=laser_y
                )
            unique_ok = (dpos < 0.30 and abs(dyaw_deg) < 18.0) or (second_raw - best_raw >= 0.012)
            inlier_ok = (dpos < 0.30 and abs(dyaw_deg) < 18.0) or (
                best_inlier >= max(0.50, cur_inlier + 0.08)
                and (cur_inlier < 0.58 or best_inlier >= cur_inlier + 0.15)
            )
            accept = (
                raw_cur_err > 0.085
                and (dpos >= 0.06 or abs(dyaw_deg) >= 4.0)
                and unique_ok
                and inlier_ok
                and (
                    (best_raw < 0.078 and best_raw <= raw_cur_err - 0.040)
                    or (
                        best_raw < 0.105
                        and best_raw <= raw_cur_err - 0.055
                        and best_raw <= raw_cur_err * 0.65
                        and (second_raw - best_raw >= 0.010)
                    )
                    or (
                        raw_cur_err >= 0.20
                        and best_raw < 0.145
                        and best_trim < 0.055
                        and best_inlier >= max(0.55, cur_inlier + 0.10)
                        and best_raw <= raw_cur_err - 0.080
                        and best_raw <= raw_cur_err * 0.62
                        and best_blk <= 0.22
                        and (second_raw - best_raw >= 0.012)
                    )
                )
            )
        return {
            "ok": True,
            "accept": bool(accept),
            "tier": 0 if force_global else 2,
            "cur_err": round(raw_cur_err, 4),
            "best_err": round(best_raw, 4),
            "cur_trim_err": round(cur_trim, 4),
            "best_trim_err": round(best_trim, 4),
            "cur_inlier": round(cur_inlier, 3),
            "best_inlier": round(best_inlier, 3),
            "cur_ray_blocked": round(cur_blk, 3),
            "best_ray_blocked": round(best_blk, 3),
            "second_err": round(second_raw, 4),
            "best_x": bx,
            "best_y": by,
            "best_yaw": byaw,
            "dpos": round(dpos, 3),
            "dyaw_deg": round(dyaw_deg, 1),
        }

    @classmethod
    def _chamfer_track_step(
        cls,
        smap: dict,
        ranges: list,
        cur_x: float,
        cur_y: float,
        cur_yaw: float,
        allow_wide: bool = True,
        allow_full_yaw: bool = True,
        laser_x: float = -0.0929,
        laser_y: float = -0.0007,
        allow_global: bool = False,
    ) -> dict:
        """4-tier continuous Chamfer localizer: tight tracking (Tier 1) + wide/full-yaw/global slip recovery (Tiers 2/3/4)."""
        pts = cls._extract_chamfer_pts(ranges, step=3, laser_x=laser_x, laser_y=laser_y)
        if pts is None:
            return {"ok": False, "reason": "insufficient_scan"}
        rel_x, rel_y = pts
        raw_cur_err, cur_trim, cur_inlier = cls._chamfer_eval_stats(smap, rel_x, rel_y, cur_x, cur_y, cur_yaw)

        # Tier 1: tight local continuous tracking (±0.20m / ±16deg) with gentle odom prior
        t1_accept = False
        t1_raw = 9.9
        t1_well_locked = False
        cur_well_locked = (cur_inlier >= 0.48 and cur_trim < 0.060)
        t1_result = None
        need_wide = bool(allow_wide and raw_cur_err > 0.085)
        offs1 = np.arange(-0.20, 0.201, 0.05, dtype=np.float32)
        gx1, gy1 = np.meshgrid(cur_x + offs1, cur_y + offs1, indexing="ij")
        cx1, cy1 = cls._filter_free_cands(smap, gx1.ravel(), gy1.ravel(), require_strict_free=False)
        if cx1.size > 0:
            yaws1 = cur_yaw + np.radians(np.arange(-16, 17, 4, dtype=np.float32))
            cands1 = cls._eval_pose_grid(
                smap,
                rel_x,
                rel_y,
                cx1,
                cy1,
                yaws1,
                cur_x,
                cur_y,
                cur_yaw,
                prior_pos_w=0.04,
                prior_yaw_w=0.02,
                top_k=3,
            )
            if cands1:
                _, t1_raw, t1x, t1y, t1yaw = cls._fine_refine_peaks(
                    smap,
                    rel_x,
                    rel_y,
                    [cands1[0]],
                    cur_x,
                    cur_y,
                    cur_yaw,
                    xy_half_m=0.05,
                    xy_step_m=0.025,
                    yaw_half_deg=4,
                    yaw_step_deg=1,
                    prior_pos_w=0.04,
                    prior_yaw_w=0.02,
                )
                _, t1_trim, t1_inlier = cls._chamfer_eval_stats(smap, rel_x, rel_y, t1x, t1y, t1yaw)
                t1_dpos = math.hypot(t1x - cur_x, t1y - cur_y)
                t1_dyaw_deg = math.degrees(wrap_angle(t1yaw - cur_yaw))
                t1_at_edge = (abs(t1x - cur_x) >= 0.175) or (abs(t1y - cur_y) >= 0.175) or (abs(t1_dyaw_deg) >= 13.5)
                t1_accept = (
                    (t1_raw < 0.085 and (t1_raw <= raw_cur_err - 0.002 or t1_raw < 0.045))
                    or (
                        (not t1_at_edge)
                        and t1_dpos <= 0.14
                        and t1_inlier >= 0.45
                        and t1_trim < 0.060
                        and (t1_trim <= cur_trim - 0.002 or t1_trim < 0.040)
                    )
                )
                cur_well_locked = (cur_inlier >= 0.48 and cur_trim < 0.060 and not t1_at_edge)
                t1_well_locked = (t1_inlier >= 0.48 and t1_trim < 0.055 and not t1_at_edge and t1_dpos <= 0.14)
                need_wide = bool(
                    allow_wide
                    and not t1_well_locked
                    and (
                        (raw_cur_err > 0.085 and t1_raw > 0.065)
                        or (raw_cur_err > 0.11 and t1_at_edge)
                        or (raw_cur_err > 0.14)
                    )
                )
                if t1_accept:
                    blend = 0.65 if (t1_dpos < 0.10 and abs(t1_dyaw_deg) < 12.0) else 1.0
                    ox = cur_x + blend * (t1x - cur_x)
                    oy = cur_y + blend * (t1y - cur_y)
                    oyaw = wrap_angle(cur_yaw + blend * wrap_angle(t1yaw - cur_yaw))
                    _, o_trim, o_inlier = cls._chamfer_eval_stats(smap, rel_x, rel_y, ox, oy, oyaw)
                    t1_result = {
                        "ok": True,
                        "accept": True,
                        "tier": 1,
                        "cur_err": round(raw_cur_err, 4),
                        "best_err": round(t1_raw, 4),
                        "cur_trim_err": round(cur_trim, 4),
                        "best_trim_err": round(o_trim, 4),
                        "cur_inlier": round(cur_inlier, 3),
                        "best_inlier": round(o_inlier, 3),
                        "best_x": ox,
                        "best_y": oy,
                        "best_yaw": oyaw,
                        "dpos": round(math.hypot(ox - cur_x, oy - cur_y), 3),
                        "dyaw_deg": round(math.degrees(wrap_angle(oyaw - cur_yaw)), 1),
                    }
                    if not need_wide:
                        return t1_result

        # Tier 2: wide slip recovery (±1.10m / ±68deg)
        if allow_wide and raw_cur_err > 0.085 and not (t1_accept and (t1_well_locked or cur_well_locked)):
            res2 = cls._match_scan_chamfer(
                smap, ranges, cur_x, cur_y, cur_yaw, force_global=False, laser_x=laser_x, laser_y=laser_y
            )
            if res2.get("ok") and res2.get("accept"):
                if (not t1_accept) or float(res2["best_err"]) <= t1_raw - 0.012 or t1_raw > 0.075:
                    return res2

        if t1_result is not None and (t1_raw < 0.075 or t1_well_locked):
            return t1_result

        # Tier 3: full-yaw recovery (±1.50m / ±180deg) for bumper wheel-slip > 68deg
        if allow_full_yaw and raw_cur_err > 0.13 and not cur_well_locked and cur_inlier < 0.50:
            offs3 = np.arange(-1.50, 1.51, 0.15, dtype=np.float32)
            gx3, gy3 = np.meshgrid(cur_x + offs3, cur_y + offs3, indexing="ij")
            cx3, cy3 = cls._filter_free_cands(smap, gx3.ravel(), gy3.ravel(), require_strict_free=True)
            if cx3.size > 0:
                yaws3 = cur_yaw + np.radians(np.arange(-180, 180, 10, dtype=np.float32))
                cands3 = cls._eval_pose_grid(
                    smap,
                    rel_x,
                    rel_y,
                    cx3,
                    cy3,
                    yaws3,
                    cur_x,
                    cur_y,
                    cur_yaw,
                    prior_pos_w=0.008,
                    prior_yaw_w=0.0,
                    top_k=6,
                )
                peaks3 = []
                for item in cands3:
                    if all(
                        math.hypot(item[2] - p[2], item[3] - p[3]) > 0.40
                        or abs(wrap_angle(item[4] - p[4])) > math.radians(25.0)
                        for p in peaks3
                    ):
                        peaks3.append(item)
                        if len(peaks3) >= 3:
                            break
                if peaks3:
                    refined3 = []
                    for pk3 in peaks3:
                        _, r3, x3, y3, yaw3 = cls._fine_refine_peaks(
                            smap,
                            rel_x,
                            rel_y,
                            [pk3],
                            cur_x,
                            cur_y,
                            cur_yaw,
                            xy_half_m=0.10,
                            xy_step_m=0.025,
                            yaw_half_deg=8,
                            yaw_step_deg=1,
                            prior_pos_w=0.0,
                            prior_yaw_w=0.0,
                        )
                        refined3.append((r3, x3, y3, yaw3))
                    refined3.sort(key=lambda t: t[0])
                    best_raw3, bx3, by3, byaw3 = refined3[0]
                    _, best_trim3, best_inlier3 = cls._chamfer_eval_stats(smap, rel_x, rel_y, bx3, by3, byaw3)
                    second_raw3 = refined3[1][0] if len(refined3) >= 2 else 9.9
                    if (
                        (
                            (best_raw3 < 0.072 and best_raw3 <= raw_cur_err - 0.070)
                            or (
                                best_raw3 < 0.095
                                and best_raw3 <= raw_cur_err - 0.085
                                and best_raw3 <= raw_cur_err * 0.55
                            )
                        )
                        and (second_raw3 - best_raw3 >= 0.012)
                        and best_inlier3 >= max(0.55, cur_inlier + 0.15)
                        and cls._chamfer_ray_blocked_frac(
                            smap, rel_x, rel_y, bx3, by3, byaw3, laser_x=laser_x, laser_y=laser_y
                        ) <= 0.18
                    ):
                        return {
                            "ok": True,
                            "accept": True,
                            "tier": 3,
                            "cur_err": round(raw_cur_err, 4),
                            "best_err": round(best_raw3, 4),
                            "cur_trim_err": round(cur_trim, 4),
                            "best_trim_err": round(best_trim3, 4),
                            "cur_inlier": round(cur_inlier, 3),
                            "best_inlier": round(best_inlier3, 3),
                            "second_err": round(second_raw3, 4),
                            "best_x": bx3,
                            "best_y": by3,
                            "best_yaw": byaw3,
                            "dpos": round(math.hypot(bx3 - cur_x, by3 - cur_y), 3),
                            "dyaw_deg": round(math.degrees(wrap_angle(byaw3 - cur_yaw)), 1),
                        }

        # Tier 4: automatic full-map global recovery for large slips > 1.5m when unique peak exists
        if allow_global and raw_cur_err > 0.16 and cur_inlier < 0.35:
            res4 = cls._match_scan_chamfer(
                smap, ranges, cur_x, cur_y, cur_yaw, force_global=True, laser_x=laser_x, laser_y=laser_y
            )
            if (
                res4.get("ok")
                and float(res4.get("best_err", 9.9)) < 0.095
                and float(res4.get("best_err", 9.9)) <= raw_cur_err - 0.080
                and float(res4.get("best_err", 9.9)) <= raw_cur_err * 0.55
                and (float(res4.get("second_err", 9.9)) - float(res4.get("best_err", 9.9)) >= 0.015)
                and float(res4.get("best_inlier", 0.0)) >= 0.65
            ):
                res4["tier"] = 4
                res4["accept"] = True
                return res4

        return {
            "ok": True,
            "accept": False,
            "tier": 0,
            "cur_err": round(raw_cur_err, 4),
            "best_err": round(raw_cur_err, 4),
            "cur_trim_err": round(cur_trim, 4),
            "best_trim_err": round(cur_trim, 4),
            "cur_inlier": round(cur_inlier, 3),
            "best_inlier": round(cur_inlier, 3),
            "best_x": cur_x,
            "best_y": cur_y,
            "best_yaw": cur_yaw,
            "dpos": 0.0,
            "dyaw_deg": 0.0,
        }

    def _auto_relocalize_if_drifted(self, force_global: bool = False) -> dict:
        """Detect pose drift via Chamfer scan-to-map matcher and update map->odom TF directly."""
        if (getattr(self, "lds_stalled_ev", None) is not None and self.lds_stalled_ev.is_set()) or (
            not force_global and float(getattr(self, "_last_scan_ts", 0.0)) > 0.0 and (time.monotonic() - float(self._last_scan_ts)) > 8.0
        ):
            return {"reseeded": False, "reason": "stale_or_frozen_scan"}
        smap = self._load_static_map()
        if smap is None:
            return {"reseeded": False, "reason": "no_static_map"}
        loc_lock = getattr(self, "_loc_lock", None)
        with (loc_lock if loc_lock is not None else nullcontext()):
            chamfer_lock = getattr(self, "_chamfer_lock", None)
            with (chamfer_lock if chamfer_lock is not None else nullcontext()):
                ranges = list(self.last_ranges)
                scan_odom = getattr(self, "_last_scan_odom", None)
                scan_seq = int(getattr(self, "_last_scan_seq", 0))
            if scan_odom is not None:
                cur_ox = float(getattr(self, "odom_x", 0.0))
                cur_oy = float(getattr(self, "odom_y", 0.0))
                cur_oth = float(getattr(self, "odom_th", 0.0))
                if (
                    math.hypot(float(scan_odom[0]) - cur_ox, float(scan_odom[1]) - cur_oy) > 0.35
                    or abs(wrap_angle(float(scan_odom[2]) - cur_oth)) > 0.50
                ):
                    self.get_logger().warning(
                        f"[LOC_RECOVER] Ignoring stale scan_odom=({float(scan_odom[0]):.2f},{float(scan_odom[1]):.2f},{float(scan_odom[2]):.2f}) "
                        f"vs live odom=({cur_ox:.2f},{cur_oy:.2f},{cur_oth:.2f})"
                    )
                    scan_odom = None
            if scan_odom is not None:
                tf_lock = getattr(self, "_tf_lock", None)
                with (tf_lock if tf_lock is not None else nullcontext()):
                    tx, ty, tyaw = self.tf_map_odom
                c, s = math.cos(tyaw), math.sin(tyaw)
                cur_x = tx + c * scan_odom[0] - s * scan_odom[1]
                cur_y = ty + s * scan_odom[0] + c * scan_odom[1]
                cur_yaw = wrap_angle(tyaw + scan_odom[2])
            else:
                cur_x, cur_y, cur_yaw = float(self.amcl_pose[0]), float(self.amcl_pose[1]), float(self.amcl_pose[2])
            lx_off, ly_off = self._laser_offset()
            if force_global:
                res = self._match_scan_chamfer(
                    smap, ranges, cur_x, cur_y, cur_yaw, force_global=True, laser_x=lx_off, laser_y=ly_off
                )
            else:
                res = self._chamfer_track_step(
                    smap,
                    ranges,
                    cur_x,
                    cur_y,
                    cur_yaw,
                    allow_wide=True,
                    allow_full_yaw=True,
                    laser_x=lx_off,
                    laser_y=ly_off,
                    allow_global=False,
                )
            if not res.get("ok"):
                return {"reseeded": False, **res}
            if not res.get("accept"):
                return {
                    "reseeded": False,
                    "cur_err": res["cur_err"],
                    "best_err": res["best_err"],
                    "reason": "pose_ok" if (not force_global and res["cur_err"] <= 0.10) else "no_confident_match",
                }
            bx, by, byaw = res["best_x"], res["best_y"], res["best_yaw"]
            if scan_odom is not None:
                self._set_map_pose(bx, by, byaw, ox=scan_odom[0], oy=scan_odom[1], oth=scan_odom[2], is_pose_fix=True)
            else:
                self._set_map_pose(bx, by, byaw, is_pose_fix=True)
            self._last_localized_scan_seq = scan_seq
            self._high_err_streak = 0
            self._drift_fix_needed = False
            self.get_logger().warning(
                f"[LOC_RECOVER] tier={res.get('tier', 0)} old=({cur_x:.2f},{cur_y:.2f},{cur_yaw:.2f}) err={res['cur_err']:.3f}m -> "
                f"new=({bx:.2f},{by:.2f},{byaw:.2f}) err={res['best_err']:.3f}m (dpos={res['dpos']:.2f}m, dyaw={res['dyaw_deg']:+.1f}deg)"
            )
        self._clear_costmaps()
        self._wait_fresh_scan(timeout=2.5)
        return {
            "reseeded": True,
            "old_amcl": [round(cur_x, 3), round(cur_y, 3), round(cur_yaw, 3)],
            "old_err": res["cur_err"],
            "new_amcl": list(self.amcl_pose),
            "new_err": res["best_err"],
        }

    def _compute_moving_tier1_step(
        self,
        cur_x: float,
        cur_y: float,
        cur_yaw: float,
        res: dict,
        now_c: float,
    ) -> tuple:
        """Compute per-scan moving Tier-1 pose step with crisp heading relock and outlier guard."""
        bx, by, byaw = float(res["best_x"]), float(res["best_y"]), float(res["best_yaw"])
        raw_dpos = math.hypot(bx - cur_x, by - cur_y)
        raw_dyaw_deg = math.degrees(wrap_angle(byaw - cur_yaw))
        best_err = float(res.get("best_err", 9.9))
        best_inlier = float(res.get("best_inlier", 0.0))
        is_clean = self.motion_profile in ("clean", "edge")
        needs_confirm = (
            abs(raw_dyaw_deg) >= 8.0 and (best_err >= 0.050 or not is_clean)
        )
        if needs_confirm:
            sgn = 1 if raw_dyaw_deg > 0.0 else -1
            p_sgn = int(getattr(self, "_pending_yaw_sign", 0))
            p_ts = float(getattr(self, "_pending_yaw_ts", 0.0))
            confirmed = (p_sgn == sgn and (now_c - p_ts) <= 1.8)
            self._pending_yaw_sign = sgn
            self._pending_yaw_ts = now_c
            if not confirmed:
                return (cur_x, cur_y, cur_yaw, True)
        else:
            self._pending_yaw_sign = 0

        if is_clean:
            crisp = (best_err < 0.055 and best_inlier >= 0.45)
            alpha_pos, max_dpos = (0.65, 0.055) if crisp else (0.50, 0.045)
            alpha_yaw, max_dyaw_deg = (0.85, 8.0) if crisp else (0.65, 5.0)
        else:
            alpha_pos, max_dpos = 0.55, 0.045
            alpha_yaw, max_dyaw_deg = 0.60, 4.0

        step_x = alpha_pos * (bx - cur_x)
        step_y = alpha_pos * (by - cur_y)
        step_d = math.hypot(step_x, step_y)
        if step_d > max_dpos:
            scale_d = max_dpos / step_d
            step_x *= scale_d
            step_y *= scale_d
        max_dyaw_step = math.radians(max_dyaw_deg)
        step_yaw = max(-max_dyaw_step, min(max_dyaw_step, alpha_yaw * wrap_angle(byaw - cur_yaw)))
        skip_pose_fix = (raw_dpos < 0.012 and abs(raw_dyaw_deg) < 0.4)
        return (cur_x + step_x, cur_y + step_y, wrap_angle(cur_yaw + step_yaw), skip_pose_fix)

    def _chamfer_guard_loop(self):
        """Continuous Chamfer scan-to-map tracker woken on each incoming #S scan."""
        while True:
            self._chamfer_ev.wait(timeout=2.0)
            self._chamfer_ev.clear()
            if not (self.engaged and self.auto_mode and self.mode == "nav"):
                continue
            if self.busy_maneuver in ("dock_backup", "undock") or self.wheel_drops:
                continue
            if getattr(self, "lds_stalled_ev", None) is not None and self.lds_stalled_ev.is_set():
                continue
            if getattr(self, "_stationary_fix_active", False):
                continue
            if getattr(self, "_in_corner_maneuver", False) or int(getattr(self, "esp_mode", 0)) in (3, 4):
                continue
            with self._chamfer_lock:
                item = self._chamfer_scan
                self._chamfer_scan = None
            if not item:
                continue
            ranges, ox, oy, oth, abs_vth, valid, scan_seq = item
            max_vth = 0.25
            if abs_vth >= max_vth or abs(float(getattr(self, "vth", 0.0))) >= max_vth or valid < 60:
                continue
            now_c = time.monotonic()
            last_c_ts = float(getattr(self, "_last_chamfer_run_ts", 0.0))
            last_c_odom = getattr(self, "_last_chamfer_odom", None)
            last_c_err = float(getattr(self, "_last_chamfer_err", 9.9))
            is_stationary = abs(float(getattr(self, "vx", 0.0))) < 0.015 and abs(float(getattr(self, "vth", 0.0))) < 0.02
            if is_stationary and last_c_odom is not None and last_c_err < 0.065 and (now_c - last_c_ts) < 2.0:
                if math.hypot(ox - last_c_odom[0], oy - last_c_odom[1]) < 0.015 and abs(wrap_angle(oth - last_c_odom[2])) < 0.02:
                    continue
            smap = self._load_static_map()
            if smap is None:
                continue
            try:
                loc_lock = getattr(self, "_loc_lock", None)
                with (loc_lock if loc_lock is not None else nullcontext()):
                    if getattr(self, "_stationary_fix_active", False) or scan_seq <= int(
                        getattr(self, "_last_localized_scan_seq", -1)
                    ):
                        continue
                    with self._tf_lock:
                        tx, ty, tyaw = self.tf_map_odom
                    c, s = math.cos(tyaw), math.sin(tyaw)
                    cur_x = tx + c * ox - s * oy
                    cur_y = ty + s * ox + c * oy
                    cur_yaw = wrap_angle(tyaw + oth)
                    p_rec_chk = getattr(self, "_pending_rec_tf", None)
                    pending_rec_active = bool(p_rec_chk is not None and (now_c - float(p_rec_chk[0])) <= 12.0)
                    min_reseed_gap = 0.0 if pending_rec_active else (2.0 if is_stationary else 4.0)
                    allow_recovery = (abs_vth < (0.12 if is_stationary else 0.06)) and (
                        (time.monotonic() - self._last_reseed_ts) >= min_reseed_gap
                    )
                    allow_global = bool(
                        allow_recovery
                        and self.busy_maneuver is not None
                        and self.motion_profile not in ("clean", "edge")
                        and (int(getattr(self, "_high_err_streak", 0)) >= 8)
                    )
                    lx_off, ly_off = self._laser_offset()
                    res = self._chamfer_track_step(
                        smap,
                        ranges,
                        cur_x,
                        cur_y,
                        cur_yaw,
                        allow_wide=allow_recovery,
                        allow_full_yaw=is_stationary,
                        laser_x=lx_off,
                        laser_y=ly_off,
                        allow_global=allow_global,
                    )
                    self._last_localized_scan_seq = scan_seq
                    self._last_chamfer_run_ts = time.monotonic()
                    self._last_chamfer_odom = (ox, oy, oth)
                    if res.get("ok"):
                        self._last_chamfer_err = float(res["best_err"]) if res.get("accept") else float(res.get("cur_err", 9.9))
                    if res.get("ok") and res.get("accept"):
                        self._high_err_streak = 0
                        bx, by, byaw = res["best_x"], res["best_y"], res["best_yaw"]
                        tier = int(res.get("tier", 1))
                        raw_dpos = math.hypot(bx - cur_x, by - cur_y)
                        raw_dyaw_deg = math.degrees(wrap_angle(byaw - cur_yaw))
                        skip_pose_fix = False
                        if tier == 1 and not is_stationary:
                            self._pending_rec_tf = None
                            nx, ny, nyaw, skip_pose_fix = self._compute_moving_tier1_step(
                                cur_x, cur_y, cur_yaw, res, now_c
                            )
                        elif tier in (2, 3) and not is_stationary and (raw_dpos >= 0.30 or abs(raw_dyaw_deg) >= 15.0):
                            if tier == 2 and (
                                abs(raw_dyaw_deg) > 45.0
                                or (raw_dpos > 0.45 and (float(res.get("best_err", 9.0)) > 0.060 or self.motion_profile in ("edge", "clean")))
                            ):
                                self._pending_rec_tf = None
                                skip_pose_fix = True
                            else:
                                self._pending_yaw_sign = 0
                                c_tyaw = wrap_angle(byaw - oth)
                                ct_c, st_c = math.cos(c_tyaw), math.sin(c_tyaw)
                                c_tx = bx - (ct_c * ox - st_c * oy)
                                c_ty = by - (st_c * ox + ct_c * oy)
                                p_rec = getattr(self, "_pending_rec_tf", None)
                                confirmed_rec = False
                                if p_rec is not None:
                                    p_ts, p_tx, p_ty, p_tyaw = p_rec
                                    ct_p, st_p = math.cos(p_tyaw), math.sin(p_tyaw)
                                    exp_x = p_tx + ct_p * ox - st_p * oy
                                    exp_y = p_ty + st_p * ox + ct_p * oy
                                    exp_yaw = wrap_angle(p_tyaw + oth)
                                    if (
                                        (now_c - p_ts) <= 12.0
                                        and math.hypot(bx - exp_x, by - exp_y) <= 0.28
                                        and abs(math.degrees(wrap_angle(byaw - exp_yaw))) <= 10.0
                                    ):
                                        confirmed_rec = True
                                if confirmed_rec:
                                    self._pending_rec_tf = None
                                    nx, ny, nyaw = bx, by, byaw
                                else:
                                    self._pending_rec_tf = (now_c, c_tx, c_ty, c_tyaw)
                                    skip_pose_fix = True
                        else:
                            self._pending_yaw_sign = 0
                            self._pending_rec_tf = None
                            nx, ny, nyaw = bx, by, byaw
                        if not skip_pose_fix:
                            self._drift_fix_needed = False
                            self._set_map_pose(nx, ny, nyaw, ox=ox, oy=oy, oth=oth, reproject_scan=True, is_pose_fix=True)
                        elif float(res.get("cur_err", 0.0)) < 0.22:
                            self._drift_fix_needed = False
                        was_reversing = (self.vx < -0.015) or ((time.monotonic() - self._last_reverse_ts) <= 2.5)
                        err_drop = float(res["cur_err"]) - float(res["best_err"])
                        dpos = float(res["dpos"])
                        dyaw = abs(float(res["dyaw_deg"]))
                        if (
                            (not skip_pose_fix)
                            and tier == 1
                            and (self.vx < -0.015)
                            and not self._in_corner_maneuver
                            and (time.monotonic() - self._last_corner_maneuver_end_ts) > 4.0
                            and (time.monotonic() - self._last_bump_ts) > 4.0
                            and float(res["best_err"]) < 0.080
                            and err_drop >= 0.035
                            and (dpos >= 0.09 or dyaw >= 15.0)
                        ):
                            self._send_line("#STOP_WHEELS")
                            self._record_rear_obstacle()
                            self._last_rear_collision_ts = time.monotonic()
                            self.move_done_ev.set()
                            self.bumper_ev.set()
                            self.get_logger().warning(
                                f"[REAR_IMPACT] Sudden odom-vs-LIDAR mismatch while backing "
                                f"(dpos={dpos:.2f}m, dyaw={dyaw:.1f}deg, err={res['cur_err']:.3f}->{res['best_err']:.3f}m) -> stopped wheels & marked rear obstacle"
                            )
                        if tier in (2, 3, 4):
                            if skip_pose_fix:
                                self.get_logger().info(
                                    f"[LOC_CANDIDATE] tier={tier} awaiting 2nd scan old=({cur_x:.2f},{cur_y:.2f},{cur_yaw:.2f}) "
                                    f"err={res['cur_err']:.3f}m -> cand=({bx:.2f},{by:.2f},{byaw:.2f}) err={res['best_err']:.3f}m "
                                    f"(dpos={res['dpos']:.2f}m, dyaw={res['dyaw_deg']:+.1f}deg)"
                                )
                            else:
                                self._last_reseed_ts = time.monotonic()
                                self.get_logger().warning(
                                    f"[LOC_RECOVER] tier={tier} old=({cur_x:.2f},{cur_y:.2f},{cur_yaw:.2f}) err={res['cur_err']:.3f}m -> "
                                    f"new=({bx:.2f},{by:.2f},{byaw:.2f}) err={res['best_err']:.3f}m "
                                    f"(dpos={res['dpos']:.2f}m, dyaw={res['dyaw_deg']:+.1f}deg)"
                                )
                        elif not skip_pose_fix and (res["dpos"] >= 0.06 or abs(res["dyaw_deg"]) >= 4.0):
                            self.get_logger().info(
                                f"[LOC_TRACK] err={res['cur_err']:.3f}->{res['best_err']:.3f}m "
                                f"(dpos={res['dpos']:.2f}m, dyaw={res['dyaw_deg']:+.1f}deg)"
                            )
                    elif res.get("ok") and float(res.get("cur_err", 0.0)) > 0.16:
                        self._high_err_streak = int(getattr(self, "_high_err_streak", 0)) + 1
                        self._run_max_drift_streak = max(
                            int(getattr(self, "_run_max_drift_streak", 0)),
                            self._high_err_streak,
                        )
                        cur_err_dg = float(res.get("cur_err", 0.0))
                        cur_trim_dg = float(res.get("cur_trim_err", cur_err_dg))
                        if (
                            (self._high_err_streak >= 6 or (pending_rec_active and self._high_err_streak >= 4))
                            and cur_err_dg >= 0.22
                            and cur_trim_dg >= 0.12
                            and self.motion_profile in ("clean", "edge")
                            and not getattr(self, "_in_corner_maneuver", False)
                        ):
                            self._drift_fix_needed = True
                        if (
                            self._high_err_streak >= 4
                            and cur_err_dg >= 0.22
                            and cur_trim_dg >= 0.14
                            and self.motion_profile in ("clean", "edge")
                            and not getattr(self, "_in_corner_maneuver", False)
                        ):
                            self.get_logger().warning(
                                f"[LOC_DRIFT_GUARD] Persistent drift (streak={self._high_err_streak}, err={cur_err_dg:.3f}m)"
                            )
                    else:
                        self._high_err_streak = 0
                        self._drift_fix_needed = False
                    if (
                        res.get("ok")
                        and not getattr(self, "_in_corner_maneuver", False)
                        and int(getattr(self, "esp_mode", 0)) not in (3, 4)
                        and abs_vth < 0.05
                        and abs(float(getattr(self, "vth", 0.0))) < 0.05
                        and abs(float(res.get("dyaw_deg", 0.0))) < 2.5
                        and (now_c - float(getattr(self, "_last_live_env_ts", 0.0))) >= 1.0
                    ):
                        if res.get("accept"):
                            ux, uy, uyaw = float(res["best_x"]), float(res["best_y"]), float(res["best_yaw"])
                            uerr = float(res.get("best_err", 9.9))
                            u_trim = float(res.get("best_trim_err", uerr))
                            u_inlier = float(res.get("best_inlier", 1.0))
                        else:
                            ux, uy, uyaw = cur_x, cur_y, cur_yaw
                            uerr = float(res.get("cur_err", 9.9))
                            u_trim = float(res.get("cur_trim_err", uerr))
                            u_inlier = float(res.get("cur_inlier", 1.0))
                        self._last_chamfer_inlier = u_inlier
                        live_env_ok = (uerr < 0.050) or (uerr < 0.080 and u_trim < 0.042 and u_inlier >= 0.55)
                        if live_env_ok and uerr >= 0.050:
                            pts_le = self._extract_chamfer_pts(ranges, step=3, laser_x=lx_off, laser_y=ly_off)
                            if pts_le is not None:
                                blk_le = self._chamfer_ray_blocked_frac(
                                    smap, pts_le[0], pts_le[1], ux, uy, uyaw, laser_x=lx_off, laser_y=ly_off
                                )
                                if blk_le > 0.22:
                                    live_env_ok = False
                        if live_env_ok:
                            self._last_live_env_ts = now_c
                            self._update_live_env_from_scan(smap, ranges, ux, uy, uyaw)
            except Exception as exc:
                self.get_logger().warning(f"Chamfer guard check failed: {exc}")

    def _plan_with_recovery(self, x: float, y: float, yaw: float, allow_goal_nudge: bool = True) -> list:
        """Tiered global planner: direct -> clear costmaps -> local relocalize -> escape -> spin -> nudge."""
        pts = self._compute_global_path(x, y, yaw)
        if pts or self.goal_cancel_ev.is_set() or not self.engaged or self.wheel_drops:
            return pts

        self.get_logger().info("Plan recovery tier 1: clearing costmaps & refreshing scan")
        self._clear_costmaps(drop_nearby_confirmed_m=0.30)
        self._wait_fresh_scan(timeout=2.5)
        pts = self._compute_global_path(x, y, yaw)
        if pts or self.goal_cancel_ev.is_set() or not self.engaged or self.wheel_drops:
            return pts

        if self._auto_relocalize_if_drifted(force_global=False).get("reseeded"):
            pts = self._compute_global_path(x, y, yaw)
            if pts or self.goal_cancel_ev.is_set() or not self.engaged or self.wheel_drops:
                return pts

        rx, ry = float(self.amcl_pose[0]), float(self.amcl_pose[1])
        rob_clr, _ = self._point_live_clearance(rx, ry)
        goal_clr, goal_live_obs = self._point_live_clearance(x, y)
        fwd_vals = [
            self.last_ranges[d % 360]
            for d in range(-18, 19)
            if math.isfinite(self.last_ranges[d % 360]) and self.last_ranges[d % 360] > 0.14
        ]
        fwd_min = min(fwd_vals) if fwd_vals else 9.9
        bumped_front_pr = bool(int(getattr(self, "last_bump_event_mask", 0)) & 15)
        robot_tight = (rob_clr < 0.19) or (fwd_min < 0.28) or bumped_front_pr

        nudged_early = False

        def _try_nudge() -> list:
            cands = [(x + 0.20, y), (x - 0.20, y), (x, y + 0.20), (x, y - 0.20)]
            cands.sort(key=lambda c: math.hypot(c[0] - rx, c[1] - ry))
            for nx, ny in cands:
                if self.goal_cancel_ev.is_set() or not self.engaged or self.wheel_drops:
                    return []
                p = self._compute_global_path(nx, ny, yaw)
                if p:
                    self.get_logger().info(f"Plan recovery tier 4: nudged goal to ({nx:.2f}, {ny:.2f})")
                    return p
            return []

        if allow_goal_nudge and (not robot_tight or goal_clr < 0.14 or goal_live_obs):
            nudged_early = True
            pts = _try_nudge()
            if pts or self.goal_cancel_ev.is_set() or not self.engaged or self.wheel_drops:
                return pts

        if self.goal_cancel_ev.is_set() or not self.engaged or self.wheel_drops:
            return []
        if robot_tight:
            self.get_logger().info("Plan recovery tier 2: escaping to open LIDAR space")
            if self._escape_open_space(prefer_back=(bumped_front_pr or fwd_min < 0.26)):
                self._clear_costmaps()
                pts = self._compute_global_path(x, y, yaw)
                if pts or self.goal_cancel_ev.is_set() or not self.engaged or self.wheel_drops:
                    return pts

        if self.goal_cancel_ev.is_set() or not self.engaged or self.wheel_drops:
            return []
        if self.motion_profile != "clean" and float(getattr(self, "_last_chamfer_err", 9.9)) >= 0.080:
            self.get_logger().info("Plan recovery tier 3: spin relocalize")
            self._spin_relocalize()
            pts = self._compute_global_path(x, y, yaw)
            if pts or self.goal_cancel_ev.is_set() or not self.engaged or self.wheel_drops:
                return pts

        if allow_goal_nudge and not nudged_early:
            return _try_nudge()
        return []

    def _recover_uart_link(self, request_esp: bool = False) -> bool:
        """Gracefully recover mainboard UART sync via Tier-1 ESP resync or Tier-2 bridge reconnect."""
        self.get_logger().warning("[UART_RECOVER] Starting Tier-1 in-bridge UART recovery")
        self.uart_fault_active = True
        if request_esp:
            self.uart_recovered_ev.clear()
            self.uart_dead_ev.clear()
            if self.sock and self.auto_mode:
                self._send_line("#UART_RECOVER")

        wait_until = time.monotonic() + 12.0
        while time.monotonic() < wait_until:
            if self.uart_recovered_ev.is_set():
                break
            if self.uart_dead_ev.is_set() or self.goal_cancel_ev.is_set() or not self.sock:
                break
            time.sleep(0.25)

        if self.uart_recovered_ev.is_set():
            self.uart_fault_active = False
            self.uart_fault_ev.clear()
            self.stalled_ev.clear()
            self._wait_fresh_scan(timeout=4.0)
            self._auto_relocalize_if_drifted(force_global=False)
            self._clear_costmaps()
            self.get_logger().info("[UART_RECOVER] Tier-1 recovery succeeded")
            return True

        if self.goal_cancel_ev.is_set():
            self.uart_fault_active = False
            self.uart_fault_ev.clear()
            return False

        self.get_logger().warning("[UART_RECOVER] Tier-1 failed; starting Tier-2 bridge reconnect")
        saved_vac = bool(self.vacuum_on)
        saved_brush = bool(self.brush_on)
        saved_profile = str(self.motion_profile or "transit")
        saved_amcl = list(self.amcl_pose)
        with self.ctrl_lock:
            try:
                self.auto_mode = False
                self.rx_stop_ev.set()
                old_sock = self.sock
                self.sock = None
                if old_sock:
                    try:
                        old_sock.close()
                    except OSError:
                        pass

                self.ha_switch(False)
                time.sleep(2.0)
                self.ha_switch(True)
                time.sleep(1.5)

                s = socket.create_connection((self.robot_host, self.robot_port), timeout=5.0)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.rx_stop_ev.clear()
                self.sock = s
                self.rx_thread = threading.Thread(target=self._rx_loop, args=(s,), daemon=True)
                self.rx_thread.start()

                pong = self._handshake_cmd("#PING", wait_s=2.0, expect="#PONG")
                if "#PONG" not in pong:
                    raise RuntimeError(f"Unexpected PING after bridge bounce: {pong!r}")
                self._handshake_cmd("TestMode On", wait_s=3.0)
                self._handshake_cmd("SetLDSRotation On", wait_s=2.5)
                self._handshake_cmd("SetMotor LWheelEnable RWheelEnable", wait_s=2.5)
                time.sleep(3.0)
                ack = self._handshake_cmd("#AUTO ON", wait_s=2.0, expect="#ACK AUTO_ON")
                if "AUTO_ON" not in ack:
                    raise RuntimeError(f"Failed to re-enter #AUTO ON: {ack!r}")
                self._send_geom_config()

                self.auto_mode = True
                self.engaged = True
                self.uart_fault_active = False
                self.uart_fault_ev.clear()
                self.uart_dead_ev.clear()
                self.stalled_ev.clear()
                self.uart_recoveries += 1

                self.set_motion_profile(saved_profile)
                if saved_vac:
                    self._send_line("#VAC 65")
                    self.vacuum_on = True
                if saved_brush:
                    self._send_line("#BRUSH 1200")
                    self.brush_on = True

                self._wait_fresh_scan(timeout=4.0)
                self.publish_initial_pose(saved_amcl[0], saved_amcl[1], saved_amcl[2])
                self._auto_relocalize_if_drifted(force_global=False)
                self._clear_costmaps()
                self.get_logger().info("[UART_RECOVER] Tier-2 reconnect succeeded")
                return True
            except Exception as exc:
                self.last_error = f"UART link unrecoverable: {exc}"
                self.get_logger().error(self.last_error)
                self._handle_disconnect()
                return False

    def _analyze_bumper_lidar(self, ranges: list, bmask: int) -> dict:
        """Validate bumper contact geometry against the live 360-deg LIDAR scan."""
        t_front = float(self.kinematics.get("turret_to_front_m", 0.2454))
        t_rear = float(self.kinematics.get("turret_to_rear_m", 0.0907))
        d_half_w = float(self.kinematics.get("d_half_w", 0.1680))
        d_front_x = float(self.kinematics.get("d_front_x", 0.1525))
        lx_off = float(self.kinematics.get("laser_x_offset", -0.0929))

        def _min_sector(deg_lo: int, deg_hi: int) -> float:
            vals = [
                ranges[d % 360]
                for d in range(deg_lo, deg_hi + 1)
                if math.isfinite(ranges[d % 360]) and 0.14 < ranges[d % 360] <= 5.05
            ]
            return min(vals) if vals else 9.9

        front_min = _min_sector(-18, 18)
        rear_min = _min_sector(155, 205)
        max_safe_back_m = max(0.0, rear_min - t_rear - 0.030)

        is_right = bool(bmask & 12) and not (bmask & 3)
        is_left = bool(bmask & 3) and not (bmask & 12)
        side_sign = -1 if is_right else (1 if is_left else 0)
        is_front_corner = bool(bmask & 6) and ((bmask & 6) != 6)

        bump_sector_min = 9.9
        if is_right:
            bump_sector_min = _min_sector(-55, -15) if is_front_corner else _min_sector(-115, -55)
        elif is_left:
            bump_sector_min = _min_sector(15, 55) if is_front_corner else _min_sector(55, 115)

        has_wall = False
        wall_angle_rad = 0.0
        wall_gap_m = 9.9
        protrusion = False
        if side_sign != 0:
            deg_range = range(245, 336) if side_sign < 0 else range(25, 116)
            pts_side = []
            for d in deg_range:
                r = ranges[d % 360]
                if not (math.isfinite(r) and 0.14 < r <= 5.05):
                    continue
                ang = math.radians(d)
                px = r * math.cos(ang) + lx_off
                py = r * math.sin(ang)
                s_py = side_sign * py
                if -0.20 <= px <= 0.26 and (d_half_w - 0.02) <= s_py <= (d_half_w + 0.28):
                    pts_side.append((px, s_py))
            if len(pts_side) >= 4:
                med_y = sorted(p[1] for p in pts_side)[len(pts_side) // 2]
                inliers = [p for p in pts_side if abs(p[1] - med_y) <= 0.05]
                if len(inliers) >= 4:
                    x_min = min(p[0] for p in inliers)
                    x_max = max(p[0] for p in inliers)
                    if (x_max - x_min) >= 0.14:
                        mean_x = sum(p[0] for p in inliers) / len(inliers)
                        mean_y = sum(p[1] for p in inliers) / len(inliers)
                        sxx = sum((p[0] - mean_x) ** 2 for p in inliers)
                        sxy = sum((p[0] - mean_x) * (p[1] - mean_y) for p in inliers)
                        if sxx > 0.004:
                            slope = sxy / sxx
                            ry0 = mean_y - slope * mean_x
                            rms = math.sqrt(sum((p[1] - (ry0 + slope * p[0])) ** 2 for p in inliers) / len(inliers))
                            if rms <= 0.028:
                                has_wall = True
                                fit_th = math.atan(slope)
                                wall_angle_rad = fit_th if side_sign < 0 else -fit_th
                                ry_front = ry0 + slope * d_front_x
                                wall_gap_m = max(0.0, min(ry0, ry_front) * math.cos(fit_th) - d_half_w)
                                for d in deg_range:
                                    r = ranges[d % 360]
                                    if not (math.isfinite(r) and 0.14 < r <= 5.05):
                                        continue
                                    ang = math.radians(d)
                                    px = r * math.cos(ang) + lx_off
                                    py = r * math.sin(ang)
                                    s_py = side_sign * py
                                    if 0.08 <= px <= (t_front + 0.14) and (d_half_w - 0.055) <= s_py <= (d_half_w + 0.030):
                                        if s_py < (ry0 + slope * px) - 0.018:
                                            protrusion = True
                                            break
        if not has_wall and bump_sector_min <= (t_front + 0.06):
            protrusion = True

        return {
            "front_min": front_min,
            "rear_min": rear_min,
            "max_safe_back_m": max_safe_back_m,
            "side_sign": side_sign,
            "bump_sector_min": bump_sector_min,
            "has_wall": has_wall,
            "wall_angle_rad": wall_angle_rad,
            "wall_gap_m": wall_gap_m,
            "protrusion": protrusion,
        }

    def _edge_detour_acceptable(
        self,
        pts2: list,
        cur_xy: tuple,
        goal_xy: tuple,
        ls_xy: tuple = None,
        max_dev_m: float = 1.15,
        max_len_floor: float = 2.60,
    ) -> bool:
        """Keep edge-mode Nav2 detours tightly bounded near the wall line; skip single <=1m wp instead of wandering."""
        if not pts2:
            return False
        straight_d = math.hypot(goal_xy[0] - cur_xy[0], goal_xy[1] - cur_xy[1])
        detour_len = sum(
            math.hypot(float(b[0]) - float(a[0]), float(b[1]) - float(a[1]))
            for a, b in zip(pts2[:-1], pts2[1:])
        )
        chord_line = [cur_xy, goal_xy]
        max_chord_dev = max((self._point_to_polyline_dist(float(px), float(py), chord_line) for px, py in pts2), default=0.0)
        if ls_xy is not None:
            seg_dx = float(goal_xy[0]) - float(ls_xy[0])
            seg_dy = float(goal_xy[1]) - float(ls_xy[1])
            seg_l = math.hypot(seg_dx, seg_dy)
            if seg_l > 0.05:
                ux, uy = seg_dx / seg_l, seg_dy / seg_l
                def _perp(pt):
                    return abs((float(pt[0]) - float(ls_xy[0])) * (-uy) + (float(pt[1]) - float(ls_xy[1])) * ux)
                cur_perp = _perp(cur_xy)
                end_perp = _perp(pts2[-1])
                max_perp = max((_perp(p) for p in pts2), default=0.0)
                extra_allow = 0.45 if (cur_perp > 0.25 and end_perp <= 0.15) else 0.25
                dev_ok = (max_perp <= max(float(max_dev_m), cur_perp + extra_allow)) and (max_chord_dev <= float(max_dev_m))
            else:
                dev_ok = max_chord_dev <= float(max_dev_m)
        else:
            dev_ok = max_chord_dev <= float(max_dev_m)
        return detour_len <= max(float(max_len_floor), 1.65 * straight_d + 0.45) and dev_ok

    def _handle_bumper_tap(
        self,
        x: float,
        y: float,
        yaw: float,
        ls_xy: tuple,
        allow_goal_nudge: bool,
        consec_collisions: int,
        is_snag: bool,
        abort_check,
        has_yaw: bool = False,
    ) -> tuple:
        """Stop -> fresh LIDAR scan -> LIDAR-validated minimal trim + proportionate backup -> replan."""
        time.sleep(0.12)
        if abort_check():
            self._send_line("#STOP" if self.wheel_drops else "#STOP_WHEELS")
            return (GoalStatus.STATUS_CANCELED if not self.wheel_drops else GoalStatus.STATUS_ABORTED, None, False)
        self._wait_fresh_scan(timeout=2.5)
        self._auto_relocalize_if_drifted(force_global=False)
        t_front = float(self.kinematics.get("turret_to_front_m", 0.2454))
        bmask = int(self.last_bump_event_mask)
        bl = self._analyze_bumper_lidar(list(self.last_ranges), bmask)
        fb = self._classify_front_bumper_differential(bmask)
        is_diff_front = fb["kind"] in ("outer_corner", "single_front", "lead_lag_front")
        is_center_frontal = bool(fb["is_center_frontal"])
        diff_ratio = float(fb["diff_ratio"])
        fb_side_sign = float(fb["side_sign"])
        dist_goal = math.hypot(x - self.amcl_pose[0], y - self.amcl_pose[1])
        edge_corner_stop_d = 0.28 if (self.motion_profile == "edge" and is_diff_front) else 0.35
        front_min = bl["front_min"]
        max_back = bl["max_safe_back_m"]
        lds_summary = (
            f"lds_wall={math.degrees(bl['wall_angle_rad']):+.1f}deg(gap={int(round(bl['wall_gap_m']*1000))}mm,prot={int(bl['protrusion'])})"
            if bl["has_wall"]
            else f"lds_wall=none(sec={bl['bump_sector_min']:.2f}m,prot={int(bl['protrusion'])})"
        ) + f" rear={bl['rear_min']:.2f}m diff={diff_ratio:.2f}({fb['kind']})"

        on_mapped_wall = False
        if not is_snag and bmask != 0 and not is_center_frontal and self.motion_profile == "edge":
            smap_b = self._load_static_map()
            if smap_b is not None and smap_b.get("dist_map") is not None:
                dm_b = smap_b["dist_map"]
                hb, wb = int(smap_b["h"]), int(smap_b["w"])
                res_b, ox_b, oy_b = float(smap_b["res"]), float(smap_b["ox"]), float(smap_b["oy"])
                for cpx, cpy in self._bumper_contact_points(bmask):
                    rc_r = (hb - 1) - int(round((cpy - oy_b) / res_b))
                    rc_c = int(round((cpx - ox_b) / res_b))
                    if 0 <= rc_r < hb and 0 <= rc_c < wb and float(dm_b[rc_r, rc_c]) <= 0.15:
                        on_mapped_wall = True
                        break

        lidar_overshot = (
            (not is_snag)
            and (not on_mapped_wall)
            and bool(bmask & 6)
            and (front_min > (t_front + 0.08))
            and (is_center_frontal or (not bl["has_wall"]) or (bl["wall_gap_m"] > 0.032))
        )
        is_confirmed_obs = False
        local_tap_count = 0
        conf_cx, conf_cy = None, None
        if (
            not is_snag
            and bmask != 0
            and (
                front_min > (t_front + 0.07)
                or consec_collisions >= 3
                or (
                    not on_mapped_wall
                    and bool(bmask & 6)
                    and math.hypot(x - self.amcl_pose[0], y - self.amcl_pose[1]) >= 0.28
                )
            )
        ):
            cpts = self._bumper_contact_points(bmask)
            cx = sum(p[0] for p in cpts) / len(cpts)
            cy = sum(p[1] for p in cpts) / len(cpts)
            conf_cx, conf_cy = cx, cy
            now_tap = time.monotonic()
            if not hasattr(self, "_recent_tap_log"):
                self._recent_tap_log = []
            self._recent_tap_log = [(ts, tx, ty, ifr) for ts, tx, ty, ifr in self._recent_tap_log if (now_tap - ts) <= 180.0]
            self._recent_tap_log.append((now_tap, cx, cy, bool(bmask & 6)))
            prox_r = 0.55 if lidar_overshot else 0.28
            local_tap_count = sum(
                1
                for _, tx, ty, ifr in self._recent_tap_log
                if math.hypot(tx - cx, ty - cy) <= prox_r
                and (front_min > (t_front + 0.07) or consec_collisions >= 3 or ifr)
            )
            flat_wall_edge = (
                (not lidar_overshot)
                and self.motion_profile == "edge"
                and (on_mapped_wall or (bl["has_wall"] and not bl["protrusion"]))
                and (bmask & 6) != 6
            )
            recurring_threshold = 5 if on_mapped_wall else (4 if flat_wall_edge else (2 if (lidar_overshot or (bmask & 6)) else 3))
            if local_tap_count >= recurring_threshold:
                is_confirmed_obs = True
                if not on_mapped_wall:
                    self._record_bumper_obstacle(bmask, confirmed=True)
                self.get_logger().warning(
                    f"[CONFIRMED_OBSTACLE] Recurring bumper tap (#{local_tap_count}) at ({cx:.2f},{cy:.2f}) "
                    f"mask={bmask} {lds_summary} -> marked obstacle & routing around via Nav2"
                )
        if lidar_overshot and not is_confirmed_obs:
            self._record_bumper_obstacle(bmask, confirmed=False)

        dyaw = 0.0
        into_wall = 0.0
        is_pure_side = bmask in (1, 8)
        is_front_corner = is_diff_front
        wall_low_protrusion = bool(
            on_mapped_wall and is_diff_front and bl["has_wall"] and (bl["wall_gap_m"] > 0.028 or bl["protrusion"])
        )
        is_flat_wall = bool(
            (not lidar_overshot)
            and ((on_mapped_wall and not wall_low_protrusion) or (bl["has_wall"] and not bl["protrusion"] and bl["wall_gap_m"] <= 0.028))
        )
        is_wall_prot = bool((not lidar_overshot) and (not on_mapped_wall) and bl["has_wall"] and bl["protrusion"])
        inv_diff = 1.0 - min(1.0, diff_ratio)
        if (
            not is_snag
            and not is_confirmed_obs
            and (bmask & 48) == 0
            and consec_collisions <= 3
            and (
                front_min > (t_front + 0.07)
                or (is_diff_front and consec_collisions == 1 and dist_goal >= edge_corner_stop_d)
            )
        ):
            seg_yaw = math.atan2(y - ls_xy[1], x - ls_xy[0]) if (ls_xy and math.hypot(x - ls_xy[0], y - ls_xy[1]) > 0.05) else None
            rel_yaw = wrap_angle(float(self.amcl_pose[2]) - seg_yaw) if seg_yaw is not None else 0.0
            eff_rel_yaw = bl["wall_angle_rad"] if bl["has_wall"] else rel_yaw
            if is_diff_front and fb_side_sign != 0.0:
                if fb["kind"] == "outer_corner":
                    c_min = math.radians(6.0)
                    c_max = math.radians(10.0)
                elif fb["kind"] == "single_front":
                    if is_flat_wall or is_wall_prot or wall_low_protrusion:
                        c_min = math.radians(6.0)
                        c_max = math.radians(14.0 if on_mapped_wall else 12.0)
                    else:
                        c_min = math.radians(8.0 if consec_collisions == 1 else 11.0)
                        c_max = math.radians(12.0 if consec_collisions == 1 else 16.0)
                else:
                    c_min = math.radians(6.0 + 10.0 * inv_diff)
                    c_max = math.radians(10.0 + 12.0 * inv_diff)
                into_wall = max(0.0, fb_side_sign * eff_rel_yaw)
                dyaw = -fb_side_sign * max(c_min, min(c_max, into_wall + c_min))
            elif is_pure_side:
                side_min = math.radians(5.0 if (bl["protrusion"] or lidar_overshot) else 3.0)
                if bmask == 8:
                    into_wall = max(0.0, -eff_rel_yaw)
                    dyaw = max(side_min, min(math.radians(12.0), into_wall + side_min))
                elif bmask == 1:
                    into_wall = max(0.0, eff_rel_yaw)
                    dyaw = -max(side_min, min(math.radians(12.0), into_wall + side_min))

        if dyaw != 0.0:
            if is_diff_front:
                if fb["kind"] == "outer_corner":
                    raw_back = 0.022
                elif fb["kind"] == "single_front":
                    if is_flat_wall or is_wall_prot or wall_low_protrusion:
                        raw_back = 0.035 if into_wall > 0.12 else 0.030
                    else:
                        raw_back = 0.030 if consec_collisions == 1 else 0.045
                else:
                    raw_back = round(0.022 + 0.038 * inv_diff, 3)
                back_m = -min(raw_back, max_back)
                do_backup = abs(back_m) >= 0.010
            else:
                back_m = -min(0.025, max_back)
                do_backup = (consec_collisions >= 2) and (abs(back_m) >= 0.010)
            if is_diff_front and lidar_overshot:
                back_txt = f"back {int(round(abs(back_m) * 1000))}mm & " if do_backup else ""
                self.get_logger().info(
                    f"[BUMPER_LOW_OBS] Low-obstacle front-corner tap (mask={bmask}, consec={consec_collisions}, front={front_min:.2f}m, {lds_summary}) "
                    f"-> {back_txt}trim {math.degrees(dyaw):+.1f}deg & hold bypass"
                )
            elif is_diff_front:
                back_txt = f"back {int(round(abs(back_m) * 1000))}mm & " if do_backup else ""
                self.get_logger().info(
                    f"[BUMPER_CORNER] Front-corner tap (mask={bmask}, consec={consec_collisions}, front={front_min:.2f}m, {lds_summary}) "
                    f"-> {back_txt}trim {math.degrees(dyaw):+.1f}deg"
                )
            elif do_backup:
                self.get_logger().info(
                    f"[BUMPER_SIDE] Pure side graze (mask={bmask}, consec={consec_collisions}, front={front_min:.2f}m, {lds_summary}) "
                    f"-> back {int(round(abs(back_m) * 1000))}mm & trim {math.degrees(dyaw):+.1f}deg"
                )
            else:
                self.get_logger().info(
                    f"[BUMPER_SIDE] Pure side graze (mask={bmask}, consec={consec_collisions}, front={front_min:.2f}m, {lds_summary}) "
                    f"-> heading trim {math.degrees(dyaw):+.1f}deg"
                )
            if do_backup:
                self.move_done_ev.clear()
                self.stalled_ev.clear()
                self._send_move_m(back_m, 0.06)
                self._wait_motion_ev(self.move_done_ev, 3.5)
            self.rotate_done_ev.clear()
            self.stalled_ev.clear()
            self._send_line(f"#ROTATE_REL {dyaw:.4f}")
            self._wait_motion_ev(self.rotate_done_ev, 4.5)
            self.bumper_ev.clear()
            if abort_check():
                self._send_line("#STOP" if self.wheel_drops else "#STOP_WHEELS")
                return (GoalStatus.STATUS_CANCELED if not self.wheel_drops else GoalStatus.STATUS_ABORTED, None, False)
            self._wait_fresh_scan(timeout=1.5)
            if lidar_overshot:
                time.sleep(0.35)
            if ls_xy:
                if is_diff_front:
                    if fb["kind"] == "outer_corner":
                        if wall_low_protrusion:
                            hold_m = 0.24 if consec_collisions == 1 else 0.34
                            lat_mag = min(0.055, max(0.030, (bl["wall_gap_m"] + 0.012) if bl["has_wall"] else 0.040))
                            if self.motion_profile == "edge":
                                self._edge_hold_next_m = hold_m
                        else:
                            hold_m = 0.18 if consec_collisions == 1 else 0.26
                            lat_mag = 0.025 if consec_collisions == 1 else 0.040
                            if self.motion_profile == "edge" and lidar_overshot:
                                self._edge_hold_next_m = hold_m
                    elif fb["kind"] == "single_front":
                        if wall_low_protrusion:
                            hold_m = 0.32 if consec_collisions == 1 else 0.45
                            lat_mag = min(0.075, max(0.035, (bl["wall_gap_m"] + 0.020) if bl["has_wall"] else 0.045))
                            if self.motion_profile == "edge":
                                self._edge_hold_next_m = hold_m
                        elif is_flat_wall:
                            hold_m = 0.18 if consec_collisions == 1 else 0.26
                            lat_mag = 0.018 if consec_collisions == 1 else 0.030
                        elif is_wall_prot:
                            hold_m = 0.22 if consec_collisions == 1 else 0.32
                            lat_mag = 0.022 if consec_collisions == 1 else 0.040
                        else:
                            hold_m = 0.22 if consec_collisions == 1 else 0.34
                            lat_mag = 0.035 if consec_collisions == 1 else 0.060
                            if self.motion_profile == "edge" and lidar_overshot:
                                self._edge_hold_next_m = hold_m
                    else:
                        hold_base = round(0.18 + 0.18 * inv_diff, 3)
                        lat_base = round(0.025 + 0.045 * inv_diff, 3)
                        hold_m = hold_base if consec_collisions == 1 else round(hold_base * 1.35, 3)
                        lat_mag = lat_base if consec_collisions == 1 else round(lat_base * 1.45, 3)
                        if self.motion_profile == "edge" and lidar_overshot:
                            self._edge_hold_next_m = hold_m
                    lat_m = lat_mag if dyaw > 0.0 else -lat_mag
                else:
                    hold_m = 0.0
                    lat_m = 0.0
                pts2 = self._build_stripe_line_path(
                    ls_xy,
                    (x, y),
                    hold_offset_m=hold_m,
                    lateral_shift_m=lat_m,
                )
            else:
                pts2 = []
            pts2_ideal = bool(pts2)
            if not pts2:
                pts2 = self._plan_with_recovery(x, y, yaw, allow_goal_nudge=allow_goal_nudge)
                pts2_ideal = False
                if (
                    pts2
                    and self.motion_profile == "edge"
                    and not self._edge_detour_acceptable(pts2, (self.amcl_pose[0], self.amcl_pose[1]), (x, y), ls_xy)
                ):
                    self.get_logger().info(
                        f"[EDGE_DETOUR_WIDE] Bumper grazing detour exceeds ideal corridor for edge wp ({x:.2f},{y:.2f}); keeping original wp"
                    )
            if not pts2:
                self._send_line("#STOP_WHEELS")
                self.last_error = "No recovery path after grazing bumper nudge"
                return (GoalStatus.STATUS_ABORTED, None, False)
            return (None, pts2, pts2_ideal)

        if (
            not is_snag
            and self.motion_profile in ("clean", "edge")
            and not has_yaw
            and (
                dist_goal < 0.14
                or (
                    dist_goal < edge_corner_stop_d
                    and front_min <= (t_front + 0.08)
                )
            )
        ):
            self.get_logger().info("Clean/edge bumper wall-stop reached")
            time.sleep(0.25)
            return (GoalStatus.STATUS_SUCCEEDED, None, False)

        is_turret = (not is_snag) and bool(bmask & 48)
        is_headon = (not is_snag) and is_center_frontal and (not is_confirmed_obs) and (not is_turret)
        force_nav2_detour = bool(is_confirmed_obs or is_turret or is_headon)
        if not is_snag and not force_nav2_detour and self.motion_profile != "edge" and front_min > (t_front + 0.06):
            self._record_bumper_obstacle(bmask)
        edge_corner_handled = False
        edge_corner_hold_m = 0.0
        edge_corner_lat_m = 0.0
        if is_turret:
            b_dist = min(0.080, max_back)
            self.get_logger().info(
                f"[BUMPER_TURRET] Overhang bump (mask={bmask}, consec={consec_collisions}, {lds_summary}) -> backing straight out {int(round(b_dist*1000))}mm & replanning"
            )
            if not is_confirmed_obs:
                self._record_bumper_obstacle(bmask, confirmed=False)
            if b_dist >= 0.010:
                self.move_done_ev.clear()
                self.stalled_ev.clear()
                self._send_move_m(-b_dist, 0.06)
                self._wait_motion_ev(self.move_done_ev, 3.5)
            self._clear_costmaps(keep_bumpers=True)
        elif is_headon:
            b_dist = min(0.060, max_back)
            self.get_logger().info(
                f"[BUMPER_HEADON] Head-on bump (mask={bmask}, consec={consec_collisions}, front={front_min:.2f}m, {lds_summary}) -> backing {int(round(b_dist*1000))}mm & routing around via Nav2"
            )
            if not lidar_overshot:
                self._record_bumper_obstacle(bmask, confirmed=False)
            if self.motion_profile == "edge":
                self._edge_hold_next_m = 0.30
            if consec_collisions >= 3:
                self._escape_open_space(prefer_back=True)
            elif b_dist >= 0.010:
                self.move_done_ev.clear()
                self.stalled_ev.clear()
                self._send_move_m(-b_dist, 0.06)
                self._wait_motion_ev(self.move_done_ev, 3.0)
            self._clear_costmaps(keep_bumpers=True)
        elif is_confirmed_obs:
            b_dist = min(0.065 if consec_collisions == 1 else 0.095, max_back)
            if self.motion_profile == "edge":
                self._edge_hold_next_m = 0.38
            if consec_collisions >= 3 or (local_tap_count >= 3 and self.motion_profile != "edge"):
                self.get_logger().info(
                    f"[CONFIRMED_OBSTACLE_DETOUR] Persistent confirmed obstacle (consec={consec_collisions}) -> escaping & replanning to original wp ({x:.2f},{y:.2f})"
                )
                self._escape_open_space(prefer_back=True)
            else:
                if b_dist >= 0.010:
                    self.move_done_ev.clear()
                    self.stalled_ev.clear()
                    self._send_move_m(-b_dist, 0.06)
                    self._wait_motion_ev(self.move_done_ev, 3.5)
                if (bmask & 6) in (2, 4):
                    dyaw_co = math.radians(14.0 if (bmask & 4) else -14.0)
                    self.rotate_done_ev.clear()
                    self.stalled_ev.clear()
                    self._send_line(f"#ROTATE_REL {dyaw_co:.4f}")
                    self._wait_motion_ev(self.rotate_done_ev, 4.5)
            self._clear_costmaps(keep_bumpers=True)
        elif consec_collisions <= 2:
            seg_yaw_c = math.atan2(y - ls_xy[1], x - ls_xy[0]) if (ls_xy and math.hypot(x - ls_xy[0], y - ls_xy[1]) > 0.05) else None
            rel_yaw_c = wrap_angle(float(self.amcl_pose[2]) - seg_yaw_c) if seg_yaw_c is not None else 0.0
            angled_into_wall = ((bmask & 12) and rel_yaw_c <= -0.22) or ((bmask & 3) and rel_yaw_c >= 0.22)
            if (not is_snag) and self.motion_profile == "edge" and is_front_corner and ((bmask & 6) in (2, 4)) and (consec_collisions >= 2 or angled_into_wall):
                b_dist = min(0.045, max_back)
                dyaw_c = math.radians(16.0 if (bmask & 12) else -16.0)
                self.get_logger().info(
                    f"[BUMPER_EDGE_CORNER] Edge front-corner tap (mask={bmask}, consec={consec_collisions}, front={front_min:.2f}m, {lds_summary}) "
                    f"-> back {int(round(b_dist*1000))}mm & trim {math.degrees(dyaw_c):+.1f}deg"
                )
                if b_dist >= 0.010:
                    self.move_done_ev.clear()
                    self.stalled_ev.clear()
                    self._send_move_m(-b_dist, 0.06)
                    self._wait_motion_ev(self.move_done_ev, 3.0)
                self.rotate_done_ev.clear()
                self.stalled_ev.clear()
                self._send_line(f"#ROTATE_REL {dyaw_c:.4f}")
                self._wait_motion_ev(self.rotate_done_ev, 4.0)
                self.bumper_ev.clear()
                edge_corner_handled = True
                edge_corner_hold_m = 0.25 if consec_collisions == 1 else 0.35
                edge_corner_lat_m = (0.035 if consec_collisions == 1 else 0.055) * (1.0 if dyaw_c > 0.0 else -1.0)
                self._edge_hold_next_m = edge_corner_hold_m
            else:
                b_dist = min(0.030, max_back)
                if b_dist >= 0.010:
                    self.move_done_ev.clear()
                    self.stalled_ev.clear()
                    self._send_move_m(-b_dist, 0.06)
                    self._wait_motion_ev(self.move_done_ev, 3.0)
        else:
            if not is_snag and self.motion_profile == "edge":
                self._record_bumper_obstacle(bmask)
            self._escape_open_space(prefer_back=True)
            self._clear_costmaps(keep_bumpers=True)
            force_nav2_detour = True
        if abort_check():
            self._send_line("#STOP" if self.wheel_drops else "#STOP_WHEELS")
            return (GoalStatus.STATUS_CANCELED if not self.wheel_drops else GoalStatus.STATUS_ABORTED, None, False)
        if getattr(self, "sock", None) is not None:
            self._send_line("#STOP_WHEELS")
        self._wait_fresh_scan(timeout=3.5)
        self._auto_relocalize_if_drifted(force_global=False)
        if edge_corner_handled and ls_xy:
            pts2 = self._build_stripe_line_path(
                ls_xy,
                (x, y),
                hold_offset_m=edge_corner_hold_m,
                lateral_shift_m=edge_corner_lat_m,
            )
        else:
            pts2 = self._build_stripe_line_path(ls_xy, (x, y)) if (ls_xy and self.motion_profile == "edge" and not force_nav2_detour) else []
        pts2_ideal = bool(pts2)
        if not pts2:
            pts2 = self._plan_with_recovery(x, y, yaw, allow_goal_nudge=allow_goal_nudge)
            pts2_ideal = False
        if (
            is_confirmed_obs
            and self.motion_profile == "edge"
            and consec_collisions >= 2
            and pts2
            and conf_cx is not None
            and any(math.hypot(float(px) - conf_cx, float(py) - conf_cy) < 0.185 for px, py in pts2[:6])
        ):
            if pts2_ideal:
                pts2 = self._plan_with_recovery(x, y, yaw, allow_goal_nudge=allow_goal_nudge)
                pts2_ideal = False
            else:
                self.get_logger().info(
                    f"[CONFIRMED_OBSTACLE_RETRY] Nav2 path passes near confirmed obstacle ({conf_cx:.2f},{conf_cy:.2f}); keeping original wp ({x:.2f},{y:.2f})"
                )
        if (not pts2_ideal) and pts2 and self.motion_profile == "edge" and not self._edge_detour_acceptable(pts2, (self.amcl_pose[0], self.amcl_pose[1]), (x, y), ls_xy):
            self.get_logger().info(f"[EDGE_DETOUR_WIDE] Collision detour exceeds ideal corridor for edge wp ({x:.2f},{y:.2f}); keeping original wp")
        if not pts2:
            self._send_line("#STOP_WHEELS")
            self.last_error = "No recovery path after collision"
            return (GoalStatus.STATUS_ABORTED, None, False)
        return (None, pts2, pts2_ideal)

    def _detour_still_widening(
        self,
        pts: list,
        rx: float,
        ry: float,
        ls_xy: tuple,
        goal_xy: tuple,
        margin_m: float = 0.12,
    ) -> bool:
        """True if the active Nav2 detour ahead still curves further away from the wall line."""
        if not pts or ls_xy is None:
            return False
        wall_line = [ls_xy, goal_xy]
        ci = min(range(len(pts)), key=lambda i: math.hypot(float(pts[i][0]) - rx, float(pts[i][1]) - ry))
        cur_perp = self._point_to_polyline_dist(rx, ry, wall_line)
        ahead_max_perp = max(
            (self._point_to_polyline_dist(float(px), float(py), wall_line) for px, py in pts[ci : ci + 18]),
            default=cur_perp,
        )
        return ahead_max_perp > (cur_perp + float(margin_m))

    @staticmethod
    def _path_initial_heading(pts: list, rx: float, ry: float, min_step_m: float = 0.25):
        """Unit heading vector along initial segment of pts starting from (rx, ry)."""
        if not pts:
            return None
        chosen = None
        for px, py in pts:
            if math.hypot(float(px) - rx, float(py) - ry) >= min_step_m:
                chosen = (float(px), float(py))
                break
        if chosen is None:
            chosen = (float(pts[-1][0]), float(pts[-1][1]))
        dx, dy = chosen[0] - rx, chosen[1] - ry
        d = math.hypot(dx, dy)
        if d < 0.05:
            return None
        return (dx / d, dy / d)

    def execute_path_goal(
        self,
        x: float,
        y: float,
        yaw: float = 0.0,
        has_yaw: bool = False,
        timeout_s: float = 120.0,
        allow_goal_nudge: bool = True,
        line_start: list = None,
        via_points: list = None,
    ) -> int:
        if not self.engaged or not self.auto_mode or not self.sock:
            return GoalStatus.STATUS_ABORTED

        self.last_error = ""
        self._edge_hold_next_m = 0.0
        self.goal_cancel_ev.clear()
        self.reached_ev.clear()
        self.bumper_ev.clear()
        self.obstacle_ev.clear()
        self.snag_ev.clear()
        self.stalled_ev.clear()

        ls_xy = (float(line_start[0]), float(line_start[1])) if (line_start and len(line_start) >= 2) else None
        if ls_xy:
            pts = (
                self._build_stripe_line_path(ls_xy, (x, y), via_points=via_points)
                if via_points
                else self._build_stripe_line_path(ls_xy, (x, y))
            )
        else:
            pts = []
        pts_is_ideal_line = bool(pts)
        if not pts:
            pts = self._plan_with_recovery(x, y, yaw, allow_goal_nudge=allow_goal_nudge)
            if (
                pts
                and self.motion_profile == "edge"
                and ls_xy is not None
                and not self._edge_detour_acceptable(
                    pts,
                    (self.amcl_pose[0], self.amcl_pose[1]),
                    (x, y),
                    ls_xy,
                    max_dev_m=1.15,
                    max_len_floor=2.60,
                )
            ):
                self.get_logger().info(
                    f"[EDGE_DETOUR_WIDE] Initial Nav2 plan exceeds ideal corridor for edge wp ({x:.2f},{y:.2f}); keeping original wp"
                )
        if not pts:
            self.last_error = f"ComputePathToPose found no path to ({x:.2f}, {y:.2f}) after recovery"
            self.get_logger().warning(self.last_error)
            return GoalStatus.STATUS_ABORTED

        self.stalled_ev.clear()
        self.bumper_ev.clear()
        self.obstacle_ev.clear()
        self._send_path_to_esp(pts, yaw, has_yaw)
        dist_start = math.hypot(x - self.amcl_pose[0], y - self.amcl_pose[1])
        eff_timeout = (
            max(float(timeout_s), min(420.0, dist_start * 20.0 + 90.0))
            if self.motion_profile not in ("clean", "edge")
            else float(timeout_s)
        )
        deadline = time.monotonic() + eff_timeout
        last_ka_ts = time.monotonic()
        last_roam_hint_ts = 0.0
        recoveries = 0
        max_recoveries = 12 if self.motion_profile in ("edge", "clean") else 10
        last_rec_dist_goal = dist_start
        consec_obstacles = 0
        consec_collisions = 0
        stall_count = 0
        last_evt_xy = (self.amcl_pose[0], self.amcl_pose[1])
        last_replan_ts = time.monotonic()
        last_evt_rejoin_guard = (time.monotonic() + (0.0 if self.motion_profile == "edge" else 5.0)) if (ls_xy and not pts_is_ideal_line) else 0.0
        detour_anchor_xy = (float(self.amcl_pose[0]), float(self.amcl_pose[1]))
        rejoin_suppress_xy = None
        last_path_was_rejoin = False
        last_scan_check_ts = self._last_scan_ts
        proactive_blk_streak = 0
        progress_anchor = (self.amcl_pose[0], self.amcl_pose[1], self.amcl_pose[2], time.monotonic())
        uart_rec_count = 0
        drift_fixes = 0
        last_drift_fix_ts = 0.0

        def abort_check():
            return self.goal_cancel_ev.is_set() or not self.engaged or self.wheel_drops

        while time.monotonic() < deadline:
            if time.monotonic() - last_ka_ts >= 1.5:
                self._send_line("#KEEPALIVE")
                last_ka_ts = time.monotonic()
            if abort_check():
                self._send_line("#STOP" if self.wheel_drops else "#STOP_WHEELS")
                return GoalStatus.STATUS_CANCELED if not self.wheel_drops else GoalStatus.STATUS_ABORTED

            if self.reached_ev.wait(timeout=0.35):
                return GoalStatus.STATUS_SUCCEEDED

            now_m = time.monotonic()
            if (
                not self.uart_fault_ev.is_set()
                and getattr(self, "_last_telem_ts", 0.0) > 0
                and (now_m - self._last_telem_ts) > 7.5
                and self.esp_mode in (1, 6)
                and (now_m - last_roam_hint_ts) >= 45.0
            ):
                last_roam_hint_ts = now_m
                self._send_line("#ROAM_CHECK")
                self.get_logger().info(
                    f"[WIFI_HINT] Telemetry silent for {now_m - self._last_telem_ts:.1f}s -> sent #ROAM_CHECK"
                )

            if self.uart_fault_ev.is_set() or (
                getattr(self, "_last_telem_ts", 0.0) > 0
                and (now_m - self._last_telem_ts) > 15.0
                and self.esp_mode in (1, 6)
            ):
                if uart_rec_count >= 2:
                    self._send_line("#STOP_WHEELS")
                    self.last_error = "Repeated UART faults during path"
                    return GoalStatus.STATUS_ABORTED
                uart_rec_count += 1
                t0 = time.monotonic()
                req_esp = not self.uart_fault_ev.is_set()
                if not self._recover_uart_link(request_esp=req_esp):
                    return GoalStatus.STATUS_ABORTED
                deadline += (time.monotonic() - t0)
                pts2 = self._plan_with_recovery(x, y, yaw, allow_goal_nudge=allow_goal_nudge)
                if (
                    pts2
                    and self.motion_profile == "edge"
                    and ls_xy is not None
                    and not self._edge_detour_acceptable(pts2, (self.amcl_pose[0], self.amcl_pose[1]), (x, y), ls_xy)
                ):
                    self.get_logger().info(
                        f"[EDGE_DETOUR_WIDE] Post-UART edge detour exceeds ideal corridor for ({x:.2f},{y:.2f}); keeping original wp"
                    )
                if not pts2:
                    self.last_error = "No path after UART recovery"
                    return GoalStatus.STATUS_ABORTED
                pts = pts2
                pts_is_ideal_line = False
                last_replan_ts = time.monotonic()
                last_evt_rejoin_guard = last_replan_ts + (1.0 if self.motion_profile == "edge" else 8.5)
                detour_anchor_xy = (float(self.amcl_pose[0]), float(self.amcl_pose[1]))
                last_path_was_rejoin = False
                proactive_blk_streak = 0
                progress_anchor = (self.amcl_pose[0], self.amcl_pose[1], self.amcl_pose[2], last_replan_ts)
                self._send_path_to_esp(pts, yaw, has_yaw)
                continue

            if self.obstacle_ev.is_set():
                self.obstacle_ev.clear()
                if last_path_was_rejoin:
                    rejoin_suppress_xy = (float(self.amcl_pose[0]), float(self.amcl_pose[1]))
                    last_path_was_rejoin = False
                    self.get_logger().info(
                        f"[EDGE_REJOIN_SUPPRESS] Rejoin hit obstacle -> letting Nav2 clear area around ({rejoin_suppress_xy[0]:.2f},{rejoin_suppress_xy[1]:.2f})"
                    )
                front_vals = [
                    self.last_ranges[d % 360]
                    for d in range(-18, 19)
                    if math.isfinite(self.last_ranges[d % 360]) and self.last_ranges[d % 360] > 0.14
                ]
                front_min = min(front_vals) if front_vals else 9.9
                t_front = float(self.kinematics.get("turret_to_front_m", 0.2454))
                dist_goal_evt = math.hypot(x - self.amcl_pose[0], y - self.amcl_pose[1])
                if (
                    self.motion_profile in ("clean", "edge")
                    and not has_yaw
                    and (dist_goal_evt < 0.14 or (dist_goal_evt < 0.35 and front_min <= (t_front + 0.08)))
                ):
                    self.get_logger().info("Clean/edge waypoint LIDAR wall-stop reached")
                    time.sleep(0.25)
                    return GoalStatus.STATUS_SUCCEEDED
                recoveries += 1
                last_rec_dist_goal = min(last_rec_dist_goal, dist_goal_evt)
                if recoveries > max_recoveries:
                    self._send_line("#STOP_WHEELS")
                    self.last_error = "Too many recoveries during path"
                    return GoalStatus.STATUS_ABORTED
                if math.hypot(self.amcl_pose[0] - last_evt_xy[0], self.amcl_pose[1] - last_evt_xy[1]) < 0.35:
                    consec_obstacles += 1
                else:
                    consec_obstacles = 1
                last_evt_xy = (self.amcl_pose[0], self.amcl_pose[1])
                self.get_logger().info(f"Proactive obstacle brake (count={consec_obstacles}, rec={recoveries}/{max_recoveries})")
                time.sleep(0.25)
                if abort_check():
                    self._send_line("#STOP" if self.wheel_drops else "#STOP_WHEELS")
                    return GoalStatus.STATUS_CANCELED if not self.wheel_drops else GoalStatus.STATUS_ABORTED
                self._wait_fresh_scan(timeout=2.5)
                rear_ok_back = self._analyze_bumper_lidar(list(self.last_ranges), 0)["max_safe_back_m"]
                if (time.monotonic() - float(getattr(self, "_last_rear_collision_ts", 0.0))) < 8.0:
                    rear_ok_back = 0.0
                if self.motion_profile == "edge" and not has_yaw and front_min > (t_front + 0.12) and consec_obstacles <= 2 and ls_xy:
                    obs_hold = 0.35 if consec_obstacles == 1 else 0.55
                    obs_lat = 0.045 if consec_obstacles == 1 else 0.080
                    bk_d = min(0.035, rear_ok_back)
                    if bk_d >= 0.010:
                        self.move_done_ev.clear()
                        self.stalled_ev.clear()
                        self._send_move_m(-bk_d, 0.06)
                        self._wait_motion_ev(self.move_done_ev, 3.0)
                    self.rotate_done_ev.clear()
                    self.stalled_ev.clear()
                    self._send_line("#ROTATE_REL 0.1047")
                    self._wait_motion_ev(self.rotate_done_ev, 4.0)
                    self._wait_fresh_scan(timeout=1.5)
                    pts2 = self._build_stripe_line_path(ls_xy, (x, y), hold_offset_m=obs_hold, lateral_shift_m=obs_lat)
                    if self.motion_profile == "edge":
                        self._edge_hold_next_m = obs_hold
                    pts2_ideal = bool(pts2)
                    if not pts2:
                        pts2 = self._plan_with_recovery(x, y, yaw, allow_goal_nudge=allow_goal_nudge)
                        pts2_ideal = False
                else:
                    if consec_obstacles == 1:
                        bk_d = min(0.045, rear_ok_back)
                        if bk_d >= 0.010:
                            self.move_done_ev.clear()
                            self.stalled_ev.clear()
                            self._send_move_m(-bk_d, 0.06)
                            self._wait_motion_ev(self.move_done_ev, 3.0)
                        self._wait_fresh_scan(timeout=2.0)
                    elif consec_obstacles == 2:
                        bk_d = min(0.060, rear_ok_back)
                        if bk_d >= 0.010:
                            self.move_done_ev.clear()
                            self.stalled_ev.clear()
                            self._send_move_m(-bk_d, 0.06)
                            self._wait_motion_ev(self.move_done_ev, 3.0)
                        self._clear_costmaps()
                        self._wait_fresh_scan(timeout=2.0)
                    else:
                        self._escape_open_space(prefer_back=True)
                        self._clear_costmaps()
                        self._wait_fresh_scan(timeout=2.0)
                    pts2 = self._plan_with_recovery(x, y, yaw, allow_goal_nudge=allow_goal_nudge)
                    pts2_ideal = False
                if (not pts2_ideal) and pts2 and self.motion_profile == "edge" and not self._edge_detour_acceptable(pts2, (self.amcl_pose[0], self.amcl_pose[1]), (x, y), ls_xy):
                    self.get_logger().info(f"[EDGE_DETOUR_WIDE] Obstacle detour exceeds ideal corridor for edge wp ({x:.2f},{y:.2f}); keeping original wp")
                if not pts2:
                    self._send_line("#STOP_WHEELS")
                    self.last_error = "No bypass path around obstacle"
                    return GoalStatus.STATUS_ABORTED
                pts = pts2
                pts_is_ideal_line = pts2_ideal
                last_replan_ts = time.monotonic()
                last_evt_rejoin_guard = last_replan_ts + (1.0 if self.motion_profile == "edge" else 8.5)
                detour_anchor_xy = (float(self.amcl_pose[0]), float(self.amcl_pose[1]))
                last_path_was_rejoin = False
                proactive_blk_streak = 0
                progress_anchor = (self.amcl_pose[0], self.amcl_pose[1], self.amcl_pose[2], last_replan_ts)
                if self.motion_profile == "edge" and getattr(self, "_edge_hold_next_m", 0.0) > 0.0:
                    self._send_line(f"#EDGE_HOLD {self._edge_hold_next_m:.2f}")
                    self._edge_hold_next_m = 0.0
                if abort_check():
                    self._send_line("#STOP" if self.wheel_drops else "#STOP_WHEELS")
                    return GoalStatus.STATUS_CANCELED if not self.wheel_drops else GoalStatus.STATUS_ABORTED
                self._send_path_to_esp(pts, yaw, has_yaw)
                continue

            if self.bumper_ev.is_set() or self.snag_ev.is_set():
                is_snag = self.snag_ev.is_set()
                self.bumper_ev.clear()
                self.snag_ev.clear()
                if last_path_was_rejoin:
                    rejoin_suppress_xy = (float(self.amcl_pose[0]), float(self.amcl_pose[1]))
                    last_path_was_rejoin = False
                    self.get_logger().info(
                        f"[EDGE_REJOIN_SUPPRESS] Rejoin hit obstacle -> letting Nav2 clear area around ({rejoin_suppress_xy[0]:.2f},{rejoin_suppress_xy[1]:.2f})"
                    )
                recoveries += 1
                last_rec_dist_goal = min(
                    last_rec_dist_goal,
                    math.hypot(x - self.amcl_pose[0], y - self.amcl_pose[1]),
                )
                if recoveries > max_recoveries:
                    self._send_line("#STOP_WHEELS")
                    self.last_error = "Too many collisions/snags during path"
                    return GoalStatus.STATUS_ABORTED
                if math.hypot(self.amcl_pose[0] - last_evt_xy[0], self.amcl_pose[1] - last_evt_xy[1]) < 0.35:
                    consec_collisions += 1
                else:
                    consec_collisions = 1
                last_evt_xy = (self.amcl_pose[0], self.amcl_pose[1])
                self.get_logger().info(
                    f"Collision recovery ({'WHEEL_SNAG' if is_snag else 'BUMPER'}, "
                    f"consec={consec_collisions}, rec={recoveries}/{max_recoveries})"
                )
                if abort_check():
                    self._send_line("#STOP" if self.wheel_drops else "#STOP_WHEELS")
                    return GoalStatus.STATUS_CANCELED if not self.wheel_drops else GoalStatus.STATUS_ABORTED
                st_rec, pts2, pts2_ideal = self._handle_bumper_tap(
                    x,
                    y,
                    yaw,
                    ls_xy,
                    allow_goal_nudge,
                    consec_collisions,
                    is_snag,
                    abort_check,
                    has_yaw=has_yaw,
                )
                if st_rec is not None:
                    return st_rec
                pts = pts2
                pts_is_ideal_line = pts2_ideal
                last_replan_ts = time.monotonic()
                last_evt_rejoin_guard = last_replan_ts + (1.0 if self.motion_profile == "edge" else 8.5)
                detour_anchor_xy = (float(self.amcl_pose[0]), float(self.amcl_pose[1]))
                last_path_was_rejoin = False
                proactive_blk_streak = 0
                progress_anchor = (self.amcl_pose[0], self.amcl_pose[1], self.amcl_pose[2], last_replan_ts)
                if self.motion_profile == "edge" and getattr(self, "_edge_hold_next_m", 0.0) > 0.0:
                    self._send_line(f"#EDGE_HOLD {self._edge_hold_next_m:.2f}")
                    self._edge_hold_next_m = 0.0
                if abort_check():
                    self._send_line("#STOP" if self.wheel_drops else "#STOP_WHEELS")
                    return GoalStatus.STATUS_CANCELED if not self.wheel_drops else GoalStatus.STATUS_ABORTED
                self._send_path_to_esp(pts, yaw, has_yaw)
                continue

            now = time.monotonic()
            dist_goal = math.hypot(x - self.amcl_pose[0], y - self.amcl_pose[1])
            if self.motion_profile not in ("clean", "edge") and recoveries > 0 and dist_goal <= (last_rec_dist_goal - 2.0):
                self.get_logger().info(
                    f"Transit progress ({last_rec_dist_goal - dist_goal:.1f}m closer to goal); "
                    f"resetting recoveries ({recoveries}->0)"
                )
                recoveries = 0
                stall_count = 0
                last_rec_dist_goal = dist_goal
            elif self.motion_profile in ("clean", "edge") and recoveries > 0 and dist_goal <= (last_rec_dist_goal - 0.40):
                recoveries = 0
                stall_count = 0
                last_rec_dist_goal = dist_goal

            if (
                math.hypot(self.amcl_pose[0] - progress_anchor[0], self.amcl_pose[1] - progress_anchor[1]) > 0.10
                or abs(wrap_angle(self.amcl_pose[2] - progress_anchor[2])) > 0.15
                or dist_goal < 0.20
            ):
                progress_anchor = (self.amcl_pose[0], self.amcl_pose[1], self.amcl_pose[2], now)
                consec_obstacles = 0
                consec_collisions = 0
            elif self.stalled_ev.is_set() or (now - progress_anchor[3] > 15.0):
                self.stalled_ev.clear()
                recoveries += 1
                last_rec_dist_goal = min(last_rec_dist_goal, dist_goal)
                stall_count += 1
                if recoveries > max_recoveries:
                    self._send_line("#STOP_WHEELS")
                    self.last_error = "Stalled waiting for progress toward goal"
                    return GoalStatus.STATUS_ABORTED
                self.get_logger().warning(f"Progress stall detected (stall={stall_count}, rec={recoveries}/{max_recoveries})")
                self._send_line("#STOP_WHEELS")
                if stall_count >= 2 and self.motion_profile not in ("clean", "edge"):
                    self._spin_relocalize()
                self._escape_open_space(prefer_back=True)
                self._clear_costmaps()
                if abort_check():
                    self._send_line("#STOP" if self.wheel_drops else "#STOP_WHEELS")
                    return GoalStatus.STATUS_CANCELED if not self.wheel_drops else GoalStatus.STATUS_ABORTED
                pts2 = self._plan_with_recovery(x, y, yaw, allow_goal_nudge=allow_goal_nudge)
                if not pts2:
                    self.last_error = "Unable to recover from stall"
                    return GoalStatus.STATUS_ABORTED
                pts = pts2
                pts_is_ideal_line = False
                last_replan_ts = time.monotonic()
                last_evt_rejoin_guard = last_replan_ts + (1.0 if self.motion_profile == "edge" else 8.5)
                detour_anchor_xy = (float(self.amcl_pose[0]), float(self.amcl_pose[1]))
                proactive_blk_streak = 0
                progress_anchor = (self.amcl_pose[0], self.amcl_pose[1], self.amcl_pose[2], last_replan_ts)
                self._send_path_to_esp(pts, yaw, has_yaw)
                continue

            if (
                (
                    getattr(self, "_drift_fix_needed", False)
                    or (self.motion_profile in ("clean", "edge") and int(getattr(self, "_high_err_streak", 0)) >= 6)
                )
                and drift_fixes < 3
                and (now - last_drift_fix_ts) >= 10.0
            ):
                self._drift_fix_needed = False
                drift_fixes += 1
                self._run_drift_pauses = int(getattr(self, "_run_drift_pauses", 0)) + 1
                last_drift_fix_ts = now
                self.get_logger().warning(
                    f"[LOC_DRIFT_PAUSE] Persistent drift (streak={int(getattr(self, '_high_err_streak', 0))}, "
                    f"err={float(getattr(self, '_last_chamfer_err', 0.0)):.3f}m) -> pausing wheels for stationary pose fix ({drift_fixes}/3)"
                )
                self._send_line("#STOP_WHEELS")
                time.sleep(0.25)
                self._stationary_pose_fix(label="drift_guard", wait_timeout=3.5)
                if abort_check():
                    self._send_line("#STOP" if self.wheel_drops else "#STOP_WHEELS")
                    return GoalStatus.STATUS_CANCELED if not self.wheel_drops else GoalStatus.STATUS_ABORTED
                pts2 = self._build_stripe_line_path(ls_xy, (x, y)) if ls_xy else []
                pts2_ideal = bool(pts2)
                if not pts2:
                    pts2 = self._plan_with_recovery(x, y, yaw, allow_goal_nudge=allow_goal_nudge)
                    pts2_ideal = False
                if (
                    (not pts2_ideal)
                    and pts2
                    and self.motion_profile == "edge"
                    and not self._edge_detour_acceptable(pts2, (self.amcl_pose[0], self.amcl_pose[1]), (x, y), ls_xy)
                ):
                    self.get_logger().info(
                        f"[EDGE_DETOUR_WIDE] Drift-pause detour exceeds ideal corridor for edge wp ({x:.2f},{y:.2f}); keeping original wp"
                    )
                if not pts2:
                    self._send_line("#STOP_WHEELS")
                    self.last_error = "No path after drift pose fix"
                    return GoalStatus.STATUS_ABORTED
                pts = pts2
                pts_is_ideal_line = pts2_ideal
                last_path_was_rejoin = False
                proactive_blk_streak = 0
                last_replan_ts = time.monotonic()
                progress_anchor = (self.amcl_pose[0], self.amcl_pose[1], self.amcl_pose[2], last_replan_ts)
                self._send_path_to_esp(pts, yaw, has_yaw)
                continue

            if (
                drift_fixes >= 3
                and int(getattr(self, "_high_err_streak", 0)) >= 30
                and float(getattr(self, "_last_chamfer_err", 0.0)) >= 0.25
                and self.motion_profile in ("clean", "edge")
            ):
                self._send_line("#STOP_WHEELS")
                self.last_error = "Localization drift unrecoverable"
                self.get_logger().warning(
                    f"[LOC_DRIFT_ABORT] Unrecoverable drift (streak={int(getattr(self, '_high_err_streak', 0))}, "
                    f"err={float(getattr(self, '_last_chamfer_err', 0.0)):.3f}m, pauses={drift_fixes}) -> aborting safely"
                )
                return GoalStatus.STATUS_ABORTED

            if (
                pts
                and int(getattr(self, "_high_err_streak", 0)) < 4
                and self._last_scan_ts > last_scan_check_ts
                and (now - last_scan_check_ts) >= 0.45
                and (now - last_replan_ts > 2.5)
                and dist_goal > 0.28
            ):
                last_scan_check_ts = now
                proactive_look = 0.90 if self.motion_profile == "edge" else 1.65
                blocked, blk_d, n_hits = self._path_blocked_by_scan(pts, lookahead_m=proactive_look)
                if blocked:
                    proactive_blk_streak += 1
                else:
                    proactive_blk_streak = 0
                if blocked and (proactive_blk_streak >= 2 or (blk_d <= 0.65 and n_hits >= 5)):
                    smap_pr = self._load_static_map()
                    if smap_pr is not None:
                        self._update_live_env_from_scan(
                            smap_pr,
                            list(self.last_ranges),
                            float(self.amcl_pose[0]),
                            float(self.amcl_pose[1]),
                            float(self.amcl_pose[2]),
                            force_save=True,
                        )
                    if (
                        int(getattr(self, "_live_env_version", 0)) > int(getattr(self, "_nav2_live_map_ver", -1))
                        and os.path.exists(self._env_yaml_path())
                    ):
                        self._env_last_nav2_sync_ts = now
                        self._sync_nav2_live_map_async(self._env_yaml_path())
                    if self.motion_profile in ("edge", "clean"):
                        _, goal_in_live_obs = self._point_live_clearance(x, y)
                        if goal_in_live_obs:
                            self.get_logger().warning(
                                f"[PROACTIVE_GOAL_OCCUPIED] Target ({x:.2f},{y:.2f}) is occupied on live map -> aborting unreachable wp"
                            )
                            self._send_line("#STOP_WHEELS")
                            self.last_error = f"ComputePathToPose found no path: target ({x:.2f}, {y:.2f}) occupied on live map"
                            return GoalStatus.STATUS_ABORTED
                    pts2 = self._compute_global_path(x, y, yaw)
                    pts2_clear = bool(pts2) and not self._path_blocked_by_scan(pts2, lookahead_m=1.1)[0]
                    pts2_detour = bool(pts2) and any(
                        self._point_to_polyline_dist(px, py, pts) >= 0.08 for px, py in pts2[:14]
                    )
                    if (
                        pts2
                        and self.motion_profile == "edge"
                        and not self._edge_detour_acceptable(pts2, (self.amcl_pose[0], self.amcl_pose[1]), (x, y), ls_xy)
                    ):
                        self.get_logger().info(
                            f"[EDGE_DETOUR_WIDE] Proactive detour exceeds ideal corridor for ({x:.2f},{y:.2f}); keeping original wp"
                        )
                    if pts2 and (pts2_clear or pts2_detour):
                        if last_path_was_rejoin:
                            rejoin_suppress_xy = (float(self.amcl_pose[0]), float(self.amcl_pose[1]))
                            self.get_logger().info(
                                f"[EDGE_REJOIN_SUPPRESS] Rejoin hit obstacle -> letting Nav2 clear area around ({rejoin_suppress_xy[0]:.2f},{rejoin_suppress_xy[1]:.2f})"
                            )
                        self.get_logger().info(
                            f"[PROACTIVE_REPLAN] Live LIDAR obstacle on path ({blk_d:.2f}m ahead, {n_hits} hits) "
                            f"-> curving around via Nav2 ({len(pts2)} pts)"
                        )
                        pts = pts2
                        pts_is_ideal_line = False
                        last_path_was_rejoin = False
                        proactive_blk_streak = 0
                        last_replan_ts = now
                        last_evt_rejoin_guard = now + (1.0 if self.motion_profile == "edge" else 4.5)
                        detour_anchor_xy = (float(self.amcl_pose[0]), float(self.amcl_pose[1]))
                        if abort_check():
                            self._send_line("#STOP" if self.wheel_drops else "#STOP_WHEELS")
                            return GoalStatus.STATUS_CANCELED if not self.wheel_drops else GoalStatus.STATUS_ABORTED
                        self._send_path_to_esp(pts, yaw, has_yaw)
                        continue
                    elif not pts2:
                        pts2 = self._plan_with_recovery(x, y, yaw, allow_goal_nudge=allow_goal_nudge)
                        if pts2:
                            if last_path_was_rejoin:
                                rejoin_suppress_xy = (float(self.amcl_pose[0]), float(self.amcl_pose[1]))
                                self.get_logger().info(
                                    f"[EDGE_REJOIN_SUPPRESS] Rejoin hit obstacle -> letting Nav2 clear area around ({rejoin_suppress_xy[0]:.2f},{rejoin_suppress_xy[1]:.2f})"
                                )
                            self.get_logger().info(
                                f"[PROACTIVE_REPLAN] Recovery found route around live LIDAR obstacle to ({x:.2f},{y:.2f}) ({len(pts2)} pts)"
                            )
                            pts = pts2
                            pts_is_ideal_line = False
                            last_path_was_rejoin = False
                            proactive_blk_streak = 0
                            last_replan_ts = now
                            last_evt_rejoin_guard = now + (1.0 if self.motion_profile == "edge" else 4.5)
                            detour_anchor_xy = (float(self.amcl_pose[0]), float(self.amcl_pose[1]))
                            if abort_check():
                                self._send_line("#STOP" if self.wheel_drops else "#STOP_WHEELS")
                                return GoalStatus.STATUS_CANCELED if not self.wheel_drops else GoalStatus.STATUS_ABORTED
                            self._send_path_to_esp(pts, yaw, has_yaw)
                            continue
                        self.get_logger().warning(
                            f"[PROACTIVE_UNREACHABLE] No live-map route to ({x:.2f},{y:.2f}) around LIDAR obstacle "
                            f"({blk_d:.2f}m ahead, {n_hits} hits)"
                        )
                        self._send_line("#STOP_WHEELS")
                        self.last_error = "ComputePathToPose found no path around live LIDAR obstacle"
                        return GoalStatus.STATUS_ABORTED

            if pts and (now - last_replan_ts > 2.0) and dist_goal > 0.25:
                rx, ry = self.amcl_pose[0], self.amcl_pose[1]
                dist_pts = self._point_to_polyline_dist(rx, ry, pts)
                thresh = 0.16 if (self.motion_profile in ("clean", "edge") and pts_is_ideal_line) else 0.28
                want_replan = False
                if dist_pts > thresh:
                    self.get_logger().info(f"Off-path drift ({dist_pts:.2f}m > {thresh:.2f}m); proactive rejoin")
                    pts2 = self._build_stripe_line_path(ls_xy, (x, y)) if (ls_xy and pts_is_ideal_line) else []
                    if pts2:
                        pts_is_ideal_line = True
                    else:
                        pts2 = self._plan_with_recovery(x, y, yaw, allow_goal_nudge=allow_goal_nudge)
                        pts2_ideal = False
                        pts_is_ideal_line = False
                        if pts2 and self.motion_profile == "edge" and not self._edge_detour_acceptable(pts2, (rx, ry), (x, y), ls_xy):
                            self.get_logger().info(f"[EDGE_DETOUR_WIDE] Rejoin detour exceeds ideal corridor for edge wp ({x:.2f},{y:.2f}); keeping original wp")
                    if pts2:
                        pts = pts2
                        last_path_was_rejoin = False
                        want_replan = True
                elif (
                    ls_xy
                    and not pts_is_ideal_line
                    and (
                        rejoin_suppress_xy is None
                        or math.hypot(rx - rejoin_suppress_xy[0], ry - rejoin_suppress_xy[1]) >= 0.35
                    )
                    and (
                        (
                            self.motion_profile == "edge"
                            and dist_goal > 0.35
                            and (now - last_evt_rejoin_guard) > 1.5
                            and (math.hypot(rx - detour_anchor_xy[0], ry - detour_anchor_xy[1]) >= 0.20 or (now - last_replan_ts) >= 3.0)
                            and self._point_to_polyline_dist(rx, ry, [ls_xy, (x, y)]) > 0.08
                            and not self._detour_still_widening(pts, rx, ry, ls_xy, (x, y))
                        )
                        or (
                            self.motion_profile == "clean"
                            and recoveries == 0
                            and dist_goal > 0.65
                            and (now - last_evt_rejoin_guard) > 12.0
                            and self._point_to_polyline_dist(rx, ry, [ls_xy, (x, y)]) > thresh
                        )
                    )
                ):
                    pts2 = (
                        self._build_stripe_line_path(ls_xy, (x, y), live_obs_clearance_m=0.18)
                        if self.motion_profile == "edge"
                        else self._build_stripe_line_path(ls_xy, (x, y))
                    )
                    if pts2:
                        self.get_logger().info(
                            "Rejoining ideal edge wall line" if self.motion_profile == "edge" else "Rejoining ideal stripe line"
                        )
                        pts = pts2
                        pts_is_ideal_line = True
                        last_path_was_rejoin = True
                        want_replan = True
                    else:
                        last_evt_rejoin_guard = now
                if want_replan:
                    last_replan_ts = now
                    self._send_path_to_esp(pts, yaw, has_yaw)

        self.last_error = f"Timed out ({eff_timeout:.0f}s) navigating to ({x:.2f}, {y:.2f})"
        self.get_logger().warning(self.last_error)
        self._send_line("#STOP_WHEELS")
        return GoalStatus.STATUS_ABORTED

    def start_goal(
        self,
        x: float,
        y: float,
        yaw: float = 0.0,
        has_yaw: bool = False,
        goal_id: str = None,
        line_start: list = None,
        via_points: list = None,
    ) -> dict:
        if not self.engaged or not self.auto_mode or not self.sock:
            return {"success": False, "message": "Engage robot first"}
        gid = goal_id or f"g_{int(time.monotonic()*1000)}"
        self.cancel_active_goal()
        with self.goal_lock:
            self.active_goal_id = gid
            self.nav_state = "navigating"
            self.goal_cancel_ev.clear()

            def runner():
                st = self.execute_path_goal(
                    float(x),
                    float(y),
                    yaw=float(yaw),
                    has_yaw=bool(has_yaw),
                    timeout_s=120.0,
                    line_start=line_start,
                    via_points=via_points,
                )
                self.active_nav_path = []
                if self.active_goal_id == gid:
                    self.nav_state = f"done:{st}"

            self.goal_thread = threading.Thread(target=runner, daemon=True)
            self.goal_thread.start()
        return {"success": True, "message": f"Goal ({x:.2f}, {y:.2f}) accepted"}

    def on_goal_cmd(self, msg: String):
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        if data.get("cancel"):
            self.cancel_active_goal()
            return
        self.start_goal(
            float(data["x"]),
            float(data["y"]),
            float(data.get("yaw", 0.0)),
            bool(data.get("has_yaw", False)),
            data.get("id"),
            line_start=data.get("line_start"),
            via_points=data.get("via_points"),
        )

    def cancel_active_goal(self):
        self.goal_cancel_ev.set()
        self.active_nav_path = []
        if self.sock and self.auto_mode:
            self._send_line("#STOP_WHEELS")
        t = self.goal_thread
        if t and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=4.0)
        self.nav_state = "cancelled"

    def srv_engage(self, req, res):
        with self.ctrl_lock:
            if self.engaged and self.sock and self.auto_mode:
                self._last_engage_ok_ts = time.monotonic()
                res.success = True
                res.message = "Already engaged"
                return res
            try:
                saved_last_amcl = list(self.last_known_amcl) if self.last_known_amcl else None
                now_eng = time.monotonic()
                hot_reconnect = (self._last_disconnect_ts > 0.0 and (now_eng - self._last_disconnect_ts) < 60.0)
                try:
                    self.ha_switch(True)
                except Exception as exc:
                    if not hot_reconnect:
                        raise
                    self.get_logger().warning(f"Hot reconnect HA switch call skipped: {exc}")
                time.sleep(0.2 if hot_reconnect else 0.8)
                s = None
                for conn_try in range(4):
                    try:
                        s = socket.create_connection((self.robot_host, self.robot_port), timeout=3.5)
                        break
                    except (ConnectionRefusedError, TimeoutError, OSError):
                        if conn_try >= 3:
                            raise
                        time.sleep(0.8)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                try:
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                    for opt_name, opt_val in (("TCP_KEEPIDLE", 5), ("TCP_KEEPINTVL", 2), ("TCP_KEEPCNT", 3)):
                        opt = getattr(socket, opt_name, None)
                        if opt is not None:
                            s.setsockopt(socket.IPPROTO_TCP, opt, opt_val)
                except OSError:
                    pass

                self.rx_stop_ev.clear()
                self.auto_mode = False
                self._engage_handshake_active = True
                self.sock = s
                self.rx_thread = threading.Thread(target=self._rx_loop, args=(s,), daemon=True)
                self.rx_thread.start()

                pong = self._handshake_cmd("#PING", wait_s=2.0, expect="#PONG")
                if "#PONG" not in pong:
                    raise RuntimeError(f"Unexpected PING response: {pong!r}")

                self._handshake_cmd("TestMode On", wait_s=3.0)
                self._handshake_cmd("SetLDSRotation On", wait_s=2.5)
                self._handshake_cmd("SetMotor LWheelEnable RWheelEnable", wait_s=2.5)

                for _ in range(3):
                    chg = self._handshake_cmd("GetCharger", wait_s=2.0, expect="FuelPercent")
                    kv = self._parse_kv(chg)
                    if "ExtPwrPresent" in kv or "FuelPercent" in kv or "VExtV" in kv:
                        if "FuelPercent" in kv:
                            raw_fuel = float(kv["FuelPercent"])
                            if raw_fuel > 0.0:
                                self.raw_fuel_pct = raw_fuel
                                self.fuel_valid = True
                                self.fuel_pct = calibrate_battery_pct(raw_fuel)
                        if "VExtV" in kv:
                            self.vext_v = float(kv["VExtV"])
                            if self.vext_v >= 10.0:
                                self.ext_pwr = 1
                            elif self.vext_v < 5.0:
                                self.ext_pwr = 0
                            elif "ExtPwrPresent" in kv:
                                self.ext_pwr = int(kv["ExtPwrPresent"])
                        elif "ExtPwrPresent" in kv:
                            self.ext_pwr = int(kv["ExtPwrPresent"])
                        break
                    time.sleep(0.25)

                self.odom_x = 0.0
                self.odom_y = 0.0
                self.odom_th = 0.0
                self.vx = 0.0
                self.vth = 0.0
                self.wheel_drops = False
                self.uart_fault_active = False
                self.uart_fault_ev.clear()
                self.uart_dead_ev.clear()
                self.uart_recovered_ev.clear()
                self.last_error = ""
                self.nav_state = "idle"
                with self._bumper_lock:
                    self._bumper_hits.clear()

                fast_lds = (self._last_disconnect_ts > 0.0 and (time.monotonic() - self._last_disconnect_ts) < 30.0)
                time.sleep(0.6 if fast_lds else 2.5)
                ack = self._handshake_cmd("#AUTO ON", wait_s=2.0, expect="#ACK AUTO_ON")
                if "AUTO_ON" not in ack:
                    raise RuntimeError(f"Failed to enter #AUTO ON: {ack!r}")
                self.odom_x = 0.0
                self.odom_y = 0.0
                self.odom_th = 0.0
                self.vx = 0.0
                self.vth = 0.0
                self.valid_rays = 0
                self._last_scan_ts = 0.0
                self._prev_scan_sig = None
                self._prev_scan_odom = None
                self._frozen_scan_streak = 0
                if getattr(self, "lds_stalled_ev", None) is not None:
                    self.lds_stalled_ev.clear()
                _cl = getattr(self, "_chamfer_lock", None)
                with (_cl if _cl is not None else nullcontext()):
                    self._last_scan_odom = None
                    self._chamfer_scan = None
                    pre_auto_scan_seq = int(getattr(self, "_last_scan_seq", 0))
                self._engage_handshake_active = False
                self._send_geom_config()
                if self.ext_pwr == 1:
                    lx_off, ly_off = self._laser_offset()
                    self._set_map_pose(-lx_off, -ly_off, 0.0)
                elif saved_last_amcl and math.hypot(saved_last_amcl[0], saved_last_amcl[1]) > 0.6:
                    self._set_map_pose(
                        float(saved_last_amcl[0]),
                        float(saved_last_amcl[1]),
                        float(saved_last_amcl[2]),
                    )
                else:
                    self._set_map_pose(self.dock_staging_x, self.dock_staging_y, self.dock_staging_yaw)
                self.auto_mode = True
                self.engaged = True
                if hasattr(self, "tf_map_odom") and hasattr(self, "_send_line"):
                    with (self._tf_lock if getattr(self, "_tf_lock", None) is not None else nullcontext()):
                        tx0, ty0, tyaw0 = self.tf_map_odom
                    self._send_line(f"#TF {tx0:.4f} {ty0:.4f} {tyaw0:.4f}")

                got_fresh_scan = False
                for _ in range(3):
                    if not self.engaged or not self.sock:
                        raise RuntimeError(self.last_error or "TCP bridge disconnected waiting for initial scan")
                    if int(getattr(self, "_last_scan_seq", 0)) > pre_auto_scan_seq and self.valid_rays >= 50:
                        got_fresh_scan = True
                        break
                    self.scan_ev.clear()
                    self.scan_ev.wait(timeout=4.0)
                    if not self.engaged or not self.sock:
                        raise RuntimeError(self.last_error or "TCP bridge disconnected waiting for initial scan")
                    if int(getattr(self, "_last_scan_seq", 0)) > pre_auto_scan_seq and self.valid_rays >= 50:
                        got_fresh_scan = True
                        break

                if self.ext_pwr == 1:
                    lx_off, ly_off = self._laser_offset()
                    self._set_map_pose(-lx_off, -ly_off, 0.0)
                elif saved_last_amcl and math.hypot(saved_last_amcl[0], saved_last_amcl[1]) > 0.6:
                    self._set_map_pose(
                        float(saved_last_amcl[0]),
                        float(saved_last_amcl[1]),
                        float(saved_last_amcl[2]),
                    )
                    if got_fresh_scan:
                        r_loc = self._auto_relocalize_if_drifted(force_global=False)
                        loc_err = float(r_loc.get("new_err", r_loc.get("cur_err", 9.9))) if isinstance(r_loc, dict) else 9.9
                        if loc_err > 0.065:
                            self._auto_relocalize_if_drifted(force_global=True)
                    else:
                        self.get_logger().warning("[ENGAGE] No fresh post-#AUTO ON scan received; skipping initial relocalization")
                else:
                    self._set_map_pose(self.dock_staging_x, self.dock_staging_y, self.dock_staging_yaw)
                    if got_fresh_scan:
                        r_loc = self._auto_relocalize_if_drifted(force_global=False)
                        loc_err = float(r_loc.get("new_err", r_loc.get("cur_err", 9.9))) if isinstance(r_loc, dict) else 9.9
                        if loc_err > 0.065:
                            self._auto_relocalize_if_drifted(force_global=True)
                    else:
                        self.get_logger().warning("[ENGAGE] No fresh post-#AUTO ON scan received; skipping initial relocalization")

                self._last_engage_ok_ts = time.monotonic()
                res.success = True
                res.message = (
                    f"Engaged onboard controller (ext_pwr={self.ext_pwr}, "
                    f"vext={self.vext_v:.2f}V, fuel={self.fuel_pct:.1f}% "
                    f"(raw={getattr(self, 'raw_fuel_pct', 0.0):.0f}%), rays={self.valid_rays})"
                )
            except Exception as exc:
                self.last_error = str(exc)
                self._handle_disconnect()
                res.success = False
                res.message = f"Engage failed: {exc}"
            finally:
                self._engage_handshake_active = False
        return res

    def srv_disengage(self, req, res):
        self.cancel_active_goal()
        with self.ctrl_lock:
            self.engaged = False
            self.busy_maneuver = None
            try:
                if self.sock:
                    self._send_line("#STOP")
                    self._handshake_cmd("#AUTO OFF", wait_s=1.5, expect="#ACK AUTO_OFF")
                    self.auto_mode = False
                    self.vacuum_on = False
                    self.brush_on = False
                    self._handshake_cmd("SetLDSRotation Off", wait_s=1.5)
                    self._handshake_cmd("TestMode Off", wait_s=1.5)
                res.success = True
                res.message = "Disengaged cleanly"
            except Exception as exc:
                self.last_error = str(exc)
                res.success = False
                res.message = f"Disengage error: {exc}"
            finally:
                self.auto_mode = False
                self.rx_stop_ev.set()
                if self.sock:
                    try:
                        self.sock.close()
                    except OSError:
                        pass
                    self.sock = None
                try:
                    self.ha_switch(False)
                except Exception:
                    pass
        return res

    def srv_stop(self, req, res):
        self.cancel_active_goal()
        self.busy_maneuver = None
        if self.sock:
            self._send_line("#STOP")
        self.vacuum_on = False
        self.brush_on = False
        res.success = True
        res.message = "Stopped motors, vacuum, and brush"
        return res

    def srv_vacuum_on(self, req, res):
        if not self.engaged or not self.auto_mode:
            res.success = False
            res.message = "Not engaged"
            return res
        self._send_line("#VAC 65")
        self.vacuum_on = True
        res.success = True
        res.message = "Vacuum ON (65%)"
        return res

    def srv_vacuum_off(self, req, res):
        if self.sock and self.auto_mode:
            self._send_line("#VAC 0")
        self.vacuum_on = False
        res.success = True
        res.message = "Vacuum OFF"
        return res

    def srv_brush_on(self, req, res):
        if not self.engaged or not self.auto_mode:
            res.success = False
            res.message = "Not engaged"
            return res
        self._send_line("#BRUSH 1200")
        self.brush_on = True
        res.success = True
        res.message = "Brush ON (1200 RPM)"
        return res

    def srv_brush_off(self, req, res):
        if self.sock and self.auto_mode:
            self._send_line("#BRUSH 0")
        self.brush_on = False
        res.success = True
        res.message = "Brush OFF"
        return res

    def srv_undock(self, req, res):
        if not self.engaged or not self.auto_mode or not self.sock:
            res.success = False
            res.message = "Engage robot first"
            return res
        with self.ctrl_lock:
            self.busy_maneuver = "undock"
            try:
                if self.ext_pwr == 0 and self.vext_v < 5.0:
                    ranges = self._wait_fresh_scan(timeout=2.0)
                    wpre = self._measure_dock_walls(ranges)
                    if wpre is not None and wpre["d_back"] >= 0.45:
                        self.get_logger().info(
                            f"Undock skipped: already off dock (d_back={wpre['d_back']:.2f}m, ext_pwr=0, vext={self.vext_v:.2f}V)"
                        )
                        res.success = True
                        res.message = (
                            f"Already off dock (d_back={wpre['d_back']:.2f}m, "
                            f"ext_pwr=0, vext={self.vext_v:.2f}V)"
                        )
                        return res
                self.move_done_ev.clear()
                self._send_line("#MOVE 340 120")
                if not self.move_done_ev.wait(timeout=10.0):
                    self._send_line("#STOP")
                    res.success = False
                    res.message = "Undock move timed out"
                    return res
                deadline = time.monotonic() + 4.5
                while time.monotonic() < deadline and self.ext_pwr != 0:
                    time.sleep(0.20)
                ranges = self._wait_fresh_scan(timeout=3.0)
                wcheck = self._measure_dock_walls(ranges)
                self.get_logger().info(f"Post-undock wall check: {wcheck}")
                res.success = True
                res.message = (
                    f"Undocked to odom=({self.odom_x:.2f}, {self.odom_y:.2f}), "
                    f"ext_pwr={self.ext_pwr}, vext={self.vext_v:.2f}V"
                )
            except Exception as exc:
                self.last_error = str(exc)
                res.success = False
                res.message = f"Undock error: {exc}"
            finally:
                self.busy_maneuver = None
        return res

    def _wait_fresh_scan(self, timeout: float = 3.0) -> list:
        self.scan_ev.clear()
        got = bool(self.scan_ev.wait(timeout=timeout))
        self._last_wait_scan_fresh = got
        return list(self.last_ranges)

    @staticmethod
    def _ols_line(pts: list):
        n = len(pts)
        sx = sum(p[0] for p in pts)
        sy = sum(p[1] for p in pts)
        sxx = sum(p[0] * p[0] for p in pts)
        sxy = sum(p[0] * p[1] for p in pts)
        den = n * sxx - sx * sx
        if abs(den) < 1e-6:
            return None
        m = (n * sxy - sx * sy) / den
        b = (sy - m * sx) / n
        return m, b

    def _measure_dock_walls(self, ranges: list):
        """Measure dock tower face, rear wall, and optional 2-pass side-wall right-wall fit."""
        proj = {
            d: ranges[d] * math.cos(math.radians(d - self.dock_rear_angle_deg))
            for d in range(158, 219)
            if 0.16 <= ranges[d] <= 1.80
        }
        back_vals = sorted(proj[d] for d in range(160, 215) if d in proj)
        if len(back_vals) < 5:
            self.get_logger().warning(f"Dock measure_walls fail: back_n={len(back_vals)} (proj_n={len(proj)})")
            return None
        d_back = back_vals[len(back_vals) // 2]

        rear_vals = sorted(
            proj[d]
            for d in list(range(158, 173)) + list(range(204, 219))
            if d in proj
        )
        if len(rear_vals) >= 3:
            d_rear = rear_vals[len(rear_vals) // 2]
        else:
            all_sorted = sorted(proj.values())
            d_rear = all_sorted[int(0.75 * (len(all_sorted) - 1))] if all_sorted else None

        notch_rays = [
            d for d in range(166, 211)
            if d in proj and d_rear is not None and proj[d] <= d_rear - 0.040
        ]
        best_cluster = []
        cur_cluster = []
        for d in notch_rays:
            if not cur_cluster or (d - cur_cluster[-1]) <= 3:
                cur_cluster.append(d)
            else:
                if len(cur_cluster) > len(best_cluster):
                    best_cluster = cur_cluster
                cur_cluster = [d]
        if len(cur_cluster) > len(best_cluster):
            best_cluster = cur_cluster

        if len(best_cluster) >= 5:
            dock_notch = True
            c_vals = sorted(proj[d] for d in best_cluster)
            d_dock = c_vals[len(c_vals) // 2]
            notch_deg = 0.5 * (best_cluster[0] + best_cluster[-1])
        else:
            dock_notch = False
            notch_deg = None
            dock_vals = sorted(proj[d] for d in range(180, 196) if d in proj)
            d_dock = dock_vals[len(dock_vals) // 2] if len(dock_vals) >= 3 else None

        if dock_notch:
            dist_to_contacts = max(0.05, d_dock - 0.068)
        elif d_rear is not None:
            dist_to_contacts = max(0.05, d_rear - 0.160)
        else:
            dist_to_contacts = max(0.05, d_back - 0.160)

        pts = []
        for d in range(225, 330):
            r = ranges[d]
            if not (0.16 <= r <= 1.05):
                continue
            a = math.radians(d)
            px = r * math.cos(a)
            py = r * math.sin(a)
            if -0.95 <= py <= -0.14 and 0.02 <= (px + dist_to_contacts) <= 1.05:
                pts.append((px, py))

        fit_ok = False
        d_wall = None
        wall_yaw = self.dock_wall_yaw_ref + self.amcl_pose[2]
        inliers = []

        if len(pts) >= 12:
            fit1 = self._ols_line(pts)
            if fit1 is not None:
                m1, b1 = fit1
                inliers = [p for p in pts if abs(p[1] - (m1 * p[0] + b1)) <= 0.015]
                if len(inliers) >= 10:
                    fit2 = self._ols_line(inliers)
                    if fit2 is not None:
                        m, b = fit2
                        rms = math.sqrt(sum((p[1] - (m * p[0] + b)) ** 2 for p in inliers) / len(inliers))
                        if rms <= 0.015 and abs(m) < 0.6:
                            wall_yaw = -math.atan(m)
                            d_wall = abs(b) / math.hypot(1.0, m)
                            fit_ok = True

        if not fit_ok:
            right_vals = sorted(
                -ranges[d] * math.sin(math.radians(d))
                for d in range(268, 286)
                if 0.16 <= ranges[d] <= 1.10
            )
            if len(right_vals) >= 5:
                d_wall = right_vals[len(right_vals) // 2]
            elif self.dock_wall_target <= 0.0:
                d_wall = None
            else:
                self.get_logger().warning(
                    f"Dock measure_walls fail: back_n={len(back_vals)} right_pts={len(pts)} "
                    f"right_vals={len(right_vals)} d_back={d_back:.3f} contacts~={dist_to_contacts:.3f}"
                )
                return None

        notch_y_err = (
            d_dock * math.tan(math.radians(notch_deg - (180.0 - math.degrees(wall_yaw))))
            if (dock_notch and notch_deg is not None and d_dock is not None)
            else None
        )

        return {
            "d_wall": d_wall,
            "wall_yaw": wall_yaw,
            "d_back": d_back,
            "d_dock": d_dock if d_dock is not None else d_back,
            "d_rear": d_rear if d_rear is not None else d_back,
            "dock_notch": dock_notch,
            "notch_deg": notch_deg,
            "notch_y_err": notch_y_err,
            "dist_to_contacts": dist_to_contacts,
            "fit_ok": fit_ok,
            "right_n": len(inliers) if fit_ok else len(pts),
            "back_n": len(back_vals),
        }

    def _dock_recover_lost(self, label: str):
        """Re-localize via Chamfer and square up to dock_staging_yaw when dock walls are lost."""
        if not self.engaged or not self.sock or self.wheel_drops:
            return
        self._stationary_pose_fix(label=label, wait_timeout=5.5)
        if not self.engaged or not self.sock or self.wheel_drops:
            return
        dyaw = wrap_angle(self.dock_staging_yaw - float(self.amcl_pose[2]))
        if abs(dyaw) > 0.15:
            self.rotate_done_ev.clear()
            self._send_line(f"#ROTATE_REL {dyaw:.4f}")
            self.rotate_done_ev.wait(timeout=6.0)
            time.sleep(0.2)

    def _dock_sidestep_and_trim(self, m: dict, y_err: float, max_step_m: float = 0.35):
        """Sidestep laterally by y_err and re-trim heading parallel to the dock side wall."""
        if not self.engaged or not self.sock or self.wheel_drops:
            return None
        turn = (-math.pi / 2.0) if y_err > 0.0 else (math.pi / 2.0)
        step_mm = int(min(max_step_m, abs(y_err)) * 1000)
        if step_mm < 10:
            return m
        self.get_logger().info(f"Dock sidestep: y_err={y_err:+.3f}m -> turn={turn:+.2f} move={step_mm}mm")
        self.rotate_done_ev.clear()
        self._send_line(f"#ROTATE_REL {turn:.4f}")
        self.rotate_done_ev.wait(timeout=6.0)
        if not self.engaged or not self.sock or self.wheel_drops:
            return None
        self.move_done_ev.clear()
        self._send_line(f"#MOVE {step_mm} 80")
        self.move_done_ev.wait(timeout=7.0)
        if not self.engaged or not self.sock or self.wheel_drops:
            return None
        self.rotate_done_ev.clear()
        self._send_line(f"#ROTATE_REL {-turn:.4f}")
        self.rotate_done_ev.wait(timeout=6.0)
        if not self.engaged or not self.sock or self.wheel_drops:
            return None
        time.sleep(0.2)
        ranges = self._wait_fresh_scan(timeout=5.0)
        if not self.engaged or not self.sock or self.wheel_drops:
            return None
        m_new = self._measure_dock_walls(ranges)
        if m_new is None:
            return None
        m = m_new
        yaw_err_wall = wrap_angle(m["wall_yaw"] - self.dock_wall_yaw_ref)
        if m["fit_ok"] and 0.018 < abs(yaw_err_wall) < 0.55:
            self.get_logger().info(
                f"Dock post-sidestep trim: wall_yaw={m['wall_yaw']:+.3f} ref={self.dock_wall_yaw_ref:+.3f} err={yaw_err_wall:+.3f}rad"
            )
            self.rotate_done_ev.clear()
            self._send_line(f"#ROTATE_REL {-yaw_err_wall:.4f}")
            self.rotate_done_ev.wait(timeout=6.0)
            if not self.engaged or not self.sock or self.wheel_drops:
                return None
            time.sleep(0.2)
            ranges = self._wait_fresh_scan(timeout=5.0)
            m = self._measure_dock_walls(ranges)
        return m

    def _lidar_dock_servo(self) -> tuple:
        dock_wall_target = self.dock_wall_target
        use_side_wall = dock_wall_target > 0.0
        lateral_offsets = (0.0, -0.015, 0.015, -0.028)
        attempts_used = 0

        def _dock_aborted():
            if self.goal_cancel_ev.is_set() or not self.engaged or not self.sock or self.wheel_drops:
                self.get_logger().warning(
                    f"Dock servo aborted (cancel={self.goal_cancel_ev.is_set()}, engaged={self.engaged}, sock={bool(self.sock)}, wheel_drops={self.wheel_drops})"
                )
                return True
            return False

        if _dock_aborted():
            return False, attempts_used
        self._stationary_pose_fix(label="dock_pre", wait_timeout=5.5)
        if _dock_aborted():
            return False, attempts_used
        for attempt in range(len(lateral_offsets)):
            if _dock_aborted():
                return False, attempts_used
            attempts_used = attempt + 1
            if attempt == 0 or abs(wrap_angle(self.amcl_pose[2] - self.dock_staging_yaw)) > 0.15:
                rear_vals = [self.last_ranges[d % 360] for d in range(155, 206) if 0.14 <= self.last_ranges[d % 360] <= 5.0]
                fwd_vals = [self.last_ranges[d % 360] for d in range(-25, 26) if 0.14 <= self.last_ranges[d % 360] <= 5.0]
                if (rear_vals and min(rear_vals) < 0.24) and (fwd_vals and min(fwd_vals) > 0.42):
                    self.get_logger().info("Dock pre-rotate: rear tight (<0.24m) -> pulling forward 220mm into open space")
                    self.move_done_ev.clear()
                    self._send_line("#MOVE 220 75")
                    self.move_done_ev.wait(timeout=6.0)
                    if _dock_aborted():
                        return False, attempts_used
                    time.sleep(0.2)
                self.rotate_done_ev.clear()
                self._send_line(f"#ROTATE {self.dock_staging_yaw:.4f}")
                self.rotate_done_ev.wait(timeout=6.0)
                if _dock_aborted():
                    return False, attempts_used
                time.sleep(0.2)

            ranges = self._wait_fresh_scan(timeout=5.0)
            if _dock_aborted():
                return False, attempts_used
            m = self._measure_dock_walls(ranges)
            if m is None:
                self.get_logger().warning(f"Dock attempt {attempts_used}: dock walls LIDAR unavailable (amcl={self.amcl_pose})")
                self._dock_recover_lost(f"dock_miss_{attempts_used}")
                if _dock_aborted():
                    return False, attempts_used
                continue

            eff_target = dock_wall_target + lateral_offsets[attempt]
            dw_s = f"{m['d_wall']:.3f}m" if m["d_wall"] is not None else "None"
            err_s = f"{m['d_wall'] - eff_target:+.3f}m" if (use_side_wall and m["d_wall"] is not None) else "disabled"
            nd_s = f"{m['notch_deg']:.1f}" if m["notch_deg"] is not None else "None"
            nye_s = f"{m['notch_y_err']:+.3f}m" if m["notch_y_err"] is not None else "None"
            self.get_logger().info(
                f"Dock attempt {attempts_used} walls: d_wall={dw_s} "
                f"(target={eff_target:.3f}m, err={err_s}, "
                f"wall_yaw={m['wall_yaw']:+.3f}, ref={self.dock_wall_yaw_ref:+.3f}, fit={m['fit_ok']}, n={m['right_n']}) "
                f"d_back={m['d_back']:.3f}m d_dock={m['d_dock']:.3f}m d_rear={m['d_rear']:.3f}m "
                f"notch={m['dock_notch']} notch_deg={nd_s} notch_y={nye_s} contacts~={m['dist_to_contacts']:.3f}m amcl={self.amcl_pose}"
            )

            if m["d_back"] < 0.34:
                fwd_mm = int((0.44 - m["d_back"]) * 1000)
                if fwd_mm > 25:
                    self.move_done_ev.clear()
                    self._send_line(f"#MOVE {fwd_mm} 90")
                    self.move_done_ev.wait(timeout=7.0)
                    if _dock_aborted():
                        return False, attempts_used
                    time.sleep(0.2)
                    ranges = self._wait_fresh_scan(timeout=5.0)
                    if _dock_aborted():
                        return False, attempts_used
                    m = self._measure_dock_walls(ranges)
                    if m is None:
                        self.get_logger().warning(f"Dock attempt {attempts_used}: lost walls after back-clearance move")
                        self._dock_recover_lost(f"dock_lost_{attempts_used}")
                        if _dock_aborted():
                            return False, attempts_used
                        continue

            yaw_err_wall = wrap_angle(m["wall_yaw"] - self.dock_wall_yaw_ref)
            if use_side_wall and m["fit_ok"] and 0.020 < abs(yaw_err_wall) < 0.70:
                self.get_logger().info(
                    f"Dock square-up: wall_yaw={m['wall_yaw']:+.3f} ref={self.dock_wall_yaw_ref:+.3f} err={yaw_err_wall:+.3f}rad"
                )
                self.rotate_done_ev.clear()
                self._send_line(f"#ROTATE_REL {-yaw_err_wall:.4f}")
                self.rotate_done_ev.wait(timeout=6.0)
                if _dock_aborted():
                    return False, attempts_used
                time.sleep(0.2)
                ranges = self._wait_fresh_scan(timeout=5.0)
                if _dock_aborted():
                    return False, attempts_used
                m = self._measure_dock_walls(ranges)
                if m is None:
                    self.get_logger().warning(f"Dock attempt {attempts_used}: lost walls after square-up")
                    self._dock_recover_lost(f"dock_lost_{attempts_used}")
                    if _dock_aborted():
                        return False, attempts_used
                    continue

            if use_side_wall and m["fit_ok"] and m["d_wall"] is not None:
                for _ss_iter in range(2):
                    if m is None or not m["fit_ok"] or m["d_wall"] is None:
                        break
                    y_err = m["d_wall"] - eff_target
                    if not (0.18 <= m["d_wall"] <= 0.75 and abs(y_err) > 0.025):
                        break
                    m = self._dock_sidestep_and_trim(m, y_err, max_step_m=0.35)
                if _dock_aborted():
                    return False, attempts_used
                if m is None:
                    self.get_logger().warning(f"Dock attempt {attempts_used}: lost walls during sidestep")
                    self._dock_recover_lost(f"dock_lost_{attempts_used}")
                    if _dock_aborted():
                        return False, attempts_used
                    continue

            if m["dist_to_contacts"] > 0.46:
                bak_mm = int((m["dist_to_contacts"] - 0.32) * 1000)
                self.get_logger().info(f"Dock standoff back-in: {bak_mm}mm (contacts~={m['dist_to_contacts']:.3f}m)")
                self.move_done_ev.clear()
                self._send_line(f"#MOVE -{bak_mm} 45")
                self.move_done_ev.wait(timeout=7.0)
                if _dock_aborted():
                    return False, attempts_used
                time.sleep(0.2)
                ranges = self._wait_fresh_scan(timeout=5.0)
                if _dock_aborted():
                    return False, attempts_used
                m = self._measure_dock_walls(ranges)
                if m is None:
                    self.get_logger().warning(f"Dock attempt {attempts_used}: lost walls after standoff back-in")
                    self._dock_recover_lost(f"dock_lost_{attempts_used}")
                    if _dock_aborted():
                        return False, attempts_used
                    continue
                yaw_err_wall = wrap_angle(m["wall_yaw"] - self.dock_wall_yaw_ref)
                if use_side_wall and m["fit_ok"] and 0.020 < abs(yaw_err_wall) < 0.55:
                    self.rotate_done_ev.clear()
                    self._send_line(f"#ROTATE_REL {-yaw_err_wall:.4f}")
                    self.rotate_done_ev.wait(timeout=6.0)
                    if _dock_aborted():
                        return False, attempts_used
                    time.sleep(0.2)
                    ranges = self._wait_fresh_scan(timeout=5.0)
                    if _dock_aborted():
                        return False, attempts_used
                    m = self._measure_dock_walls(ranges)
                    if m is None:
                        self.get_logger().warning(f"Dock attempt {attempts_used}: lost walls after standoff trim")
                        self._dock_recover_lost(f"dock_lost_{attempts_used}")
                        if _dock_aborted():
                            return False, attempts_used
                        continue
            elif m["dist_to_contacts"] < 0.22:
                fwd_mm = int((0.34 - m["dist_to_contacts"]) * 1000)
                self.get_logger().info(f"Dock standoff pull-out: {fwd_mm}mm (contacts~={m['dist_to_contacts']:.3f}m)")
                self.move_done_ev.clear()
                self._send_line(f"#MOVE {fwd_mm} 80")
                self.move_done_ev.wait(timeout=7.0)
                if _dock_aborted():
                    return False, attempts_used
                time.sleep(0.2)
                ranges = self._wait_fresh_scan(timeout=5.0)
                if _dock_aborted():
                    return False, attempts_used
                m = self._measure_dock_walls(ranges)
                if m is None:
                    self.get_logger().warning(f"Dock attempt {attempts_used}: lost walls after standoff pull-out")
                    self._dock_recover_lost(f"dock_lost_{attempts_used}")
                    if _dock_aborted():
                        return False, attempts_used
                    continue

            if use_side_wall and m["fit_ok"] and m["d_wall"] is not None:
                y_err = m["d_wall"] - eff_target
                if 0.18 <= m["d_wall"] <= 0.75 and abs(y_err) > 0.015:
                    m = self._dock_sidestep_and_trim(m, y_err, max_step_m=0.15)
                    if _dock_aborted():
                        return False, attempts_used
                    if m is None:
                        self.get_logger().warning(f"Dock attempt {attempts_used}: lost walls during fine sidestep")
                        self._dock_recover_lost(f"dock_lost_{attempts_used}")
                        if _dock_aborted():
                            return False, attempts_used
                        continue

            if not m["fit_ok"] and abs(wrap_angle(m["wall_yaw"] - self.dock_wall_yaw_ref)) > 0.30:
                self.get_logger().warning(
                    f"Dock attempt {attempts_used}: aborting backup with poor wall fit (yaw={m['wall_yaw']:+.3f})"
                )
                self._dock_recover_lost(f"dock_lost_{attempts_used}")
                if _dock_aborted():
                    return False, attempts_used
                continue

            dist_to_contacts = m["dist_to_contacts"]
            wiggle_start_mm = max(0, int((dist_to_contacts - 0.100) * 1000))
            max_mm = min(580, max(160, int((dist_to_contacts + 0.055) * 1000)))
            dw_s2 = f"{m['d_wall']:.3f}m" if m["d_wall"] is not None else "None"
            nd_s2 = f"{m['notch_deg']:.1f}" if m["notch_deg"] is not None else "None"
            nye_s2 = f"{m['notch_y_err']:+.3f}m" if m["notch_y_err"] is not None else "None"
            self.get_logger().info(
                f"Dock attempt {attempts_used} backup: d_wall={dw_s2} (target={eff_target:.3f}m) "
                f"wall_yaw={m['wall_yaw']:+.3f} ref={self.dock_wall_yaw_ref:+.3f} fit={m['fit_ok']} d_back={m['d_back']:.3f}m "
                f"d_dock={m['d_dock']:.3f}m d_rear={m['d_rear']:.3f}m notch={m['dock_notch']} notch_deg={nd_s2} notch_y={nye_s2} "
                f"contacts~={dist_to_contacts:.3f}m wiggle_start_mm={wiggle_start_mm} max_mm={max_mm} amcl={self.amcl_pose}"
            )
            self.dock_result = None
            self.dock_ev.clear()
            self._send_line(f"#DOCK_BACK {max_mm} 25 {wiggle_start_mm}")
            self.dock_ev.wait(timeout=40.0)
            time.sleep(0.75)

            if self.dock_result == "DOCK_REAR_BUMP":
                self.get_logger().warning(
                    f"Dock attempt {attempts_used} hit rear wheel-drop; waiting for +80mm forward clear"
                )
                time.sleep(1.3)
                if self.wheel_drops:
                    self.get_logger().error(
                        f"Dock attempt {attempts_used}: wheel drop persisted after forward clear; aborting dock"
                    )
                    return False, attempts_used
                if attempt < len(lateral_offsets) - 1:
                    self._dock_recover_lost(f"dock_bump_{attempts_used}")
                    self.move_done_ev.clear()
                    self._send_line("#MOVE 240 75")
                    self.move_done_ev.wait(timeout=7.0)
                    continue
                return False, attempts_used

            if self.dock_result == "WHEEL_DROP" or self.wheel_drops:
                self.get_logger().error(f"Dock attempt {attempts_used} hit WHEEL_DROP; aborting dock")
                return False, attempts_used

            if self.dock_result == "DOCKED" or self.ext_pwr == 1 or self.vext_v >= 10.0:
                self.get_logger().info(
                    f"Docked cleanly via LIDAR + wiggle servo on attempt {attempts_used} "
                    f"(ext_pwr={self.ext_pwr}, vext={self.vext_v:.2f}V)"
                )
                return True, attempts_used

            if attempt < len(lateral_offsets) - 1 and not self.wheel_drops:
                self.get_logger().warning(f"Dock attempt {attempts_used} missed contacts; pulling forward 260mm")
                self._dock_recover_lost(f"dock_miss_fix_{attempts_used}")
                self.move_done_ev.clear()
                self._send_line("#MOVE 260 75")
                self.move_done_ev.wait(timeout=7.0)

        return (self.ext_pwr == 1 or self.dock_result == "DOCKED"), attempts_used

    def srv_dock(self, req, res):
        if not self.engaged or not self.auto_mode or not self.sock:
            res.success = False
            res.message = "Engage robot first"
            return res

        self.cancel_active_goal()
        self.goal_cancel_ev.clear()
        with self.ctrl_lock:
            self.busy_maneuver = "dock_nav"
            attempts_used = 0
            try:
                self._send_line("#VAC 0")
                self._send_line("#BRUSH 0")
                self.vacuum_on = False
                self.brush_on = False

                if self.ext_pwr == 1 or self.vext_v >= 10.0:
                    self.dock_result = "DOCKED"
                    res.success = True
                    res.message = f"Already docked (ext_pwr={self.ext_pwr}, vext={self.vext_v:.2f}V)"
                    return res

                ranges = self._wait_fresh_scan(timeout=3.0)
                pre_m = self._measure_dock_walls(ranges)
                in_staging = (
                    abs(self.amcl_pose[0] - self.dock_staging_x) < 0.45
                    and abs(self.amcl_pose[1] - self.dock_staging_y) < 0.25
                    and abs(wrap_angle(self.amcl_pose[2] - self.dock_staging_yaw)) < 0.55
                    and pre_m is not None
                    and pre_m["d_back"] < 1.15
                )
                if not in_staging:
                    st = GoalStatus.STATUS_ABORTED
                    staging_offsets = ((0.0, 0.0), (0.10, 0.05), (0.17, 0.0), (0.07, -0.05))
                    no_progress = 0
                    for attempt_idx in range(6):
                        dx, dy = staging_offsets[attempt_idx % len(staging_offsets)]
                        sx, sy = self.dock_staging_x + dx, self.dock_staging_y + dy
                        dist_before = math.hypot(self.amcl_pose[0] - sx, self.amcl_pose[1] - sy)
                        nav_timeout = max(150.0, min(420.0, dist_before * 20.0 + 90.0))
                        st = self.execute_path_goal(
                            sx,
                            sy,
                            yaw=self.dock_staging_yaw,
                            has_yaw=True,
                            timeout_s=nav_timeout,
                            allow_goal_nudge=True,
                        )
                        if st == GoalStatus.STATUS_SUCCEEDED or not self.engaged or self.wheel_drops or self.goal_cancel_ev.is_set():
                            break
                        dist_after = math.hypot(self.amcl_pose[0] - sx, self.amcl_pose[1] - sy)
                        if dist_after < dist_before - 1.5:
                            no_progress = 0
                            self.get_logger().warning(
                                f"Staging pose ({sx:.2f}, {sy:.2f}) attempt {attempt_idx + 1}/6 interrupted after "
                                f"{dist_before - dist_after:.1f}m progress ({self.last_error}); continuing"
                            )
                        else:
                            no_progress += 1
                            self.get_logger().warning(
                                f"Staging pose ({sx:.2f}, {sy:.2f}) attempt {attempt_idx + 1}/6 failed "
                                f"(status={st}, no_progress={no_progress}/3): {self.last_error}"
                            )
                            if no_progress >= 3:
                                break
                            if no_progress == 1 and (
                                int(getattr(self, "_live_env_added_cells", 0)) > 0
                                or os.path.exists(self._env_paths()[1])
                            ):
                                self.get_logger().warning(
                                    "[DOCK_LIVE_ENV_RESET] Dock staging failed with live_env active -> resetting live_env to static map"
                                )
                                self._reset_live_env()
                                time.sleep(0.5)
                                self._clear_costmaps()
                                self._stationary_pose_fix("dock_stage_fix", wait_timeout=3.5)
                            else:
                                self._escape_open_space(prefer_back=True)
                                self._clear_costmaps()
                    if st != GoalStatus.STATUS_SUCCEEDED or not self.engaged or self.goal_cancel_ev.is_set():
                        res.success = False
                        res.message = f"Failed to reach dock staging pose (status={st}): {self.last_error}"
                        return res

                self._stationary_pose_fix("post_stage", wait_timeout=4.5)
                if (
                    math.hypot(self.amcl_pose[0] - self.dock_staging_x, self.amcl_pose[1] - self.dock_staging_y) > 0.35
                    or abs(wrap_angle(self.amcl_pose[2] - self.dock_staging_yaw)) > 0.45
                    or self.amcl_pose[1] < -0.08
                ):
                    self.get_logger().warning(
                        f"Post-staging Chamfer drift detected (amcl={[round(v, 2) for v in self.amcl_pose]}); re-staging"
                    )
                    rear_vals = [self.last_ranges[d % 360] for d in range(155, 206) if 0.14 <= self.last_ranges[d % 360] <= 5.0]
                    fwd_vals = [self.last_ranges[d % 360] for d in range(-25, 26) if 0.14 <= self.last_ranges[d % 360] <= 5.0]
                    if (rear_vals and min(rear_vals) < 0.24) and (fwd_vals and min(fwd_vals) > 0.42):
                        self.get_logger().info("Pre-restage: rear tight (<0.24m) -> pulling forward 220mm into open space")
                        self.move_done_ev.clear()
                        self._send_line("#MOVE 220 75")
                        self.move_done_ev.wait(timeout=6.0)
                        time.sleep(0.2)
                    self.execute_path_goal(
                        self.dock_staging_x,
                        self.dock_staging_y,
                        yaw=self.dock_staging_yaw,
                        has_yaw=True,
                        timeout_s=60.0,
                        allow_goal_nudge=True,
                    )

                self.busy_maneuver = "dock_backup"
                docked, attempts_used = self._lidar_dock_servo()
                res.success = docked
                res.message = (
                    f"Dock contact ext_pwr={self.ext_pwr} vext={self.vext_v:.2f}V ({self.dock_result}), "
                    f"attempts={attempts_used}, amcl={self.amcl_pose}, odom=({self.odom_x:.2f},{self.odom_y:.2f})"
                )
            except Exception as exc:
                self.last_error = str(exc)
                res.success = False
                res.message = f"Dock error: {exc}"
            finally:
                self.busy_maneuver = None
        return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["nav", "mapping"], default="nav")
    args, _ = parser.parse_known_args()
    rclpy.init()
    node = NeatoDriver(mode=args.mode)
    exe = MultiThreadedExecutor(num_threads=6)
    exe.add_node(node)
    try:
        exe.spin()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
