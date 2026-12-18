# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""High-fidelity Software-in-the-Loop (SITL) simulator for Slugo Nav2 + Neato firmware."""

from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
import heapq
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import time
import types

import numpy as np
from PIL import Image, ImageDraw

from coverage_planner import (
    NEATO_FRONT_X,
    NEATO_HALF_W,
    NEATO_REAR_R,
    _distance_from_obstacles,
    _wrap_angle,
    plan_coverage,
)


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _point_to_seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _ensure_ros_stubs():
    """Install lightweight ROS 2 module stubs only when rclpy is unavailable (offline SITL)."""
    if "rclpy" in sys.modules:
        return
    try:
        import rclpy  # noqa: F401
        return
    except ImportError:
        pass

    for mod_name in (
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
    ):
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
    for attr in ("PoseStamped", "PoseWithCovarianceStamped", "Quaternion", "TransformStamped", "Twist"):
        setattr(sys.modules["geometry_msgs.msg"], attr, object)
    sys.modules["nav_msgs.msg"].OccupancyGrid = object
    sys.modules["nav_msgs.msg"].Odometry = object
    for attr in ("ComputePathToPose", "NavigateToPose"):
        setattr(sys.modules["nav2_msgs.action"], attr, object)
    sys.modules["nav2_msgs.srv"].ClearEntireCostmap = object
    sys.modules["nav2_msgs.srv"].LoadMap = object
    for attr in ("LaserScan", "PointCloud2", "PointField"):
        setattr(sys.modules["sensor_msgs.msg"], attr, object)
    sys.modules["std_msgs.msg"].String = object
    sys.modules["std_srvs.srv"].Trigger = object
    for attr in ("Buffer", "TransformBroadcaster", "TransformListener"):
        setattr(sys.modules["tf2_ros"], attr, object)


class _DummyLogger:
    """Thread-safe log collector mirroring rclpy logger methods."""

    def __init__(self):
        self.events = []

    def info(self, msg: str):
        self.events.append(("INFO", str(msg)))

    def warning(self, msg: str):
        self.events.append(("WARN", str(msg)))

    def error(self, msg: str):
        self.events.append(("ERROR", str(msg)))


@dataclass
class SimConfig:
    """Calibrated physical, sensor, and firmware parameters for virtual Slugo SITL."""

    wheel_base_m: float = 0.2555
    left_wheel_scale: float = 1.000
    right_wheel_scale: float = 1.022  # ~+5 deg/m CCW odom drift when driving straight
    turn_slip_std: float = 0.012
    seed: int = 42

    d_front_x: float = 0.162
    d_half_w: float = 0.168
    d_rear_r: float = 0.162
    turret_to_front_m: float = 0.2454
    laser_x_offset: float = -0.0929
    laser_y_offset: float = -0.0007

    lidar_noise_m: float = 0.006
    lidar_moving_period_s: float = 1.6
    lidar_stationary_period_s: float = 0.8
    lds_lat_offset_m: float = 0.0
    lds_turret_post_bias_m: float = 0.0

    ir_zero_mm: float = 0.0
    ir_max_gap_mm: float = 120.0
    ir_min_dropout_mm: float = 0.0
    ir_noise_mm: float = 2.5
    ir_mount_x: float = 0.08

    max_lin_accel: float = 0.14
    max_ang_accel: float = 0.42
    dt: float = 0.10

    firmware_version: str = "alpha71"  # "alpha68", "alpha69", "alpha71", "alpha80", "alpha83", "alpha86", "alpha87", "alpha88", "alpha90", or "alpha91"
    driver_legacy_proactive: bool = False  # True simulates alpha.68 proactive scan filter

    # Unmapped physical world perturbations:
    # extra_circles: ((cx, cy, r_m, label), ...) - visible to LIDAR + IR + bumper
    # extra_rects: ((x0, y0, x1, y1, label), ...) - visible to LIDAR + IR + bumper
    # low_obstacles: ((cx, cy, r_m, label), ...) - invisible to LIDAR, triggers bumper only
    extra_circles: tuple = ()
    extra_rects: tuple = ()
    low_obstacles: tuple = ()


class WorldModel:
    """Separates the 0.05m static planning map from the 0.025m true physical world."""

    def __init__(self, map_pgm: str, meta: dict, keepout_pgm: str = "", cfg: SimConfig = None):
        self.cfg = cfg or SimConfig()
        self.map_pgm = map_pgm
        self.keepout_pgm = keepout_pgm
        self.res = float(meta["resolution"])
        self.ox = float(meta["origin"][0])
        self.oy = float(meta["origin"][1])

        with Image.open(map_pgm) as im:
            arr = np.array(im.convert("L"))
        self.arr = arr
        self.h, self.w = arr.shape
        self.occ = arr < 100
        self.free = arr >= 230
        self.smap_dmap = np.minimum(1.5, _distance_from_obstacles(self.occ, max_dist=32.0) * self.res).astype(np.float32)

        self.keepout_occ = np.zeros_like(self.occ, dtype=bool)
        if keepout_pgm and os.path.exists(keepout_pgm):
            with Image.open(keepout_pgm) as kim:
                ko = np.array(kim.convert("L"))
            if ko.shape == arr.shape:
                self.keepout_occ = ko < 230

        # Static map dict compatible with NeatoDriver._load_static_map
        self.smap = {
            "arr": self.arr,
            "pgm_path": map_pgm,
            "occ": self.occ,
            "free": self.free,
            "dist_map": self.smap_dmap,
            "res": self.res,
            "ox": self.ox,
            "oy": self.oy,
            "h": self.h,
            "w": self.w,
        }

        # Physical world at 2x resolution (0.025 m/px)
        self.w_res = self.res * 0.5
        self.wh = self.h * 2
        self.ww = self.w * 2
        world_occ = np.repeat(np.repeat(self.occ, 2, axis=0), 2, axis=1)

        # Stamp unmapped extra_rects and extra_circles onto world_occ (LIDAR + bumper visible)
        for item in self.cfg.extra_rects:
            x0, y0, x1, y1 = float(item[0]), float(item[1]), float(item[2]), float(item[3])
            c0 = max(0, int(math.floor((min(x0, x1) - self.ox) / self.w_res)))
            c1 = min(self.ww - 1, int(math.ceil((max(x0, x1) - self.ox) / self.w_res)))
            r_hi = min(self.wh - 1, int(math.ceil((self.wh - 1) - (min(y0, y1) - self.oy) / self.w_res)))
            r_lo = max(0, int(math.floor((self.wh - 1) - (max(y0, y1) - self.oy) / self.w_res)))
            if r_lo <= r_hi and c0 <= c1:
                world_occ[r_lo : r_hi + 1, c0 : c1 + 1] = True

        for item in self.cfg.extra_circles:
            cx, cy, rad = float(item[0]), float(item[1]), float(item[2])
            self._stamp_circle(world_occ, cx, cy, rad)

        world_bumper_occ = world_occ.copy()
        for item in self.cfg.low_obstacles:
            cx, cy, rad = float(item[0]), float(item[1]), float(item[2])
            self._stamp_circle(world_bumper_occ, cx, cy, rad)

        self.world_occ = world_occ
        self.world_bumper_occ = world_bumper_occ
        # Subtract 0.5 cell so grid cell edge matches physical wall surface
        self.world_dist_m = np.maximum(
            0.0, (_distance_from_obstacles(world_occ, max_dist=20.0) - 0.5) * self.w_res
        ).astype(np.float32)
        self.world_bumper_dist_m = np.maximum(
            0.0, (_distance_from_obstacles(world_bumper_occ, max_dist=20.0) - 0.5) * self.w_res
        ).astype(np.float32)

        # Precompute 1D raycasting grids
        self._ray_steps = np.arange(0.16, 4.62, self.w_res, dtype=np.float32)
        angs_deg = np.arange(360, dtype=np.float32)
        self._ray_rad = np.radians(angs_deg)
        # Bumper sensor local sample points by switch bit
        self._bumper_zones = (
            (1, [(0.02 + 0.022 * k, self.cfg.d_half_w) for k in range(6)]),  # LSIDE
            (2, [(self.cfg.d_front_x, 0.02 + 0.025 * k) for k in range(6)]),  # LFRONT
            (4, [(self.cfg.d_front_x, -0.02 - 0.025 * k) for k in range(6)]),  # RFRONT
            (8, [(0.02 + 0.022 * k, -self.cfg.d_half_w) for k in range(6)]),  # RSIDE
        )

    def _stamp_circle(self, mask: np.ndarray, cx: float, cy: float, rad: float):
        pad = rad + self.w_res
        c0 = max(0, int(math.floor((cx - pad - self.ox) / self.w_res)))
        c1 = min(self.ww - 1, int(math.ceil((cx + pad - self.ox) / self.w_res)))
        r0 = max(0, int(math.floor((self.wh - 1) - (cy + pad - self.oy) / self.w_res)))
        r1 = min(self.wh - 1, int(math.ceil((self.wh - 1) - (cy - pad - self.oy) / self.w_res)))
        if r0 > r1 or c0 > c1:
            return
        rr, cc = np.meshgrid(np.arange(r0, r1 + 1), np.arange(c0, c1 + 1), indexing="ij")
        wx = self.ox + cc * self.w_res
        wy = self.oy + (self.wh - 1 - rr) * self.w_res
        hit = (wx - cx) ** 2 + (wy - cy) ** 2 <= (rad * rad)
        mask[r0 : r1 + 1, c0 : c1 + 1] |= hit

    def world_dist_at(self, wx: float, wy: float, bumper: bool = False) -> float:
        cc = int(round((wx - self.ox) / self.w_res))
        rr = int(round((self.wh - 1) - (wy - self.oy) / self.w_res))
        if not (0 <= rr < self.wh and 0 <= cc < self.ww):
            return 0.0
        arr = self.world_bumper_dist_m if bumper else self.world_dist_m
        return float(arr[rr, cc])

    def raycast_lidar(self, true_x: float, true_y: float, true_th: float, rng: np.random.Generator) -> tuple:
        """Raycast 360 deg LDS scan from true physical turret pose; returns (ranges_360, lds_ring_72)."""
        ca, sa = math.cos(true_th), math.sin(true_th)
        tx = true_x + ca * self.cfg.laser_x_offset - sa * self.cfg.laser_y_offset
        ty = true_y + sa * self.cfg.laser_x_offset + ca * self.cfg.laser_y_offset
        angs = true_th + self._ray_rad
        cos_a = np.cos(angs)[:, None]
        sin_a = np.sin(angs)[:, None]
        s = self._ray_steps[None, :]
        px = tx + s * cos_a
        py = ty + s * sin_a
        cc = np.rint((px - self.ox) / self.w_res).astype(np.int32)
        rr = (self.wh - 1) - np.rint((py - self.oy) / self.w_res).astype(np.int32)
        inb = (rr >= 0) & (rr < self.wh) & (cc >= 0) & (cc < self.ww)
        rr_c = np.clip(rr, 0, self.wh - 1)
        cc_c = np.clip(cc, 0, self.ww - 1)
        hits = (~inb) | self.world_occ[rr_c, cc_c]
        has_hit = np.any(hits, axis=1)
        first_idx = np.argmax(hits, axis=1)
        ranges = np.full(360, 5.2, dtype=np.float32)
        ranges[has_hit] = self._ray_steps[first_idx[has_hit]]
        if self.cfg.lidar_noise_m > 0.0:
            noise = rng.normal(0.0, self.cfg.lidar_noise_m, size=360).astype(np.float32)
            ranges[has_hit] = np.clip(ranges[has_hit] + noise[has_hit], 0.14, 5.1)
        if self.cfg.lds_lat_offset_m != 0.0:
            r_safe = np.maximum(0.18, ranges)
            shift_deg = np.degrees(np.arctan2(self.cfg.lds_lat_offset_m, r_safe))
            src_deg = np.rint(np.arange(360, dtype=np.float32) - shift_deg).astype(np.int32) % 360
            ranges = ranges[src_deg]
        if self.cfg.lds_turret_post_bias_m > 0.0:
            ranges[250:259] = np.clip(ranges[250:259] + float(self.cfg.lds_turret_post_bias_m), 0.14, 5.1)
        ranges_list = [round(float(r), 4) for r in ranges]
        # Bin into 72 x 5-degree sectors (min valid reading per bin) matching bridge
        lds_ring = [9.9] * 72
        for b in range(72):
            vals = [ranges_list[b * 5 + k] for k in range(5) if 0.14 <= ranges_list[b * 5 + k] <= 4.8]
            if vals:
                lds_ring[b] = min(vals)
        return ranges_list, lds_ring

    def read_wall_ir(self, true_x: float, true_y: float, true_th: float, rng: np.random.Generator) -> float:
        """Simulate Sharp right-side IR sensor (mm) relative to right chassis face."""
        c, s = math.cos(true_th), math.sin(true_th)
        sx = true_x + c * self.cfg.ir_mount_x + s * self.cfg.d_half_w
        sy = true_y + s * self.cfg.ir_mount_x - c * self.cfg.d_half_w
        nx, ny = s, -c
        max_g = (self.cfg.ir_max_gap_mm + 20.0) * 0.001
        g = 0.0
        while g <= max_g:
            px = sx + g * nx
            py = sy + g * ny
            cc = int(round((px - self.ox) / self.w_res))
            rr = int(round((self.wh - 1) - (py - self.oy) / self.w_res))
            if not (0 <= rr < self.wh and 0 <= cc < self.ww) or bool(self.world_occ[rr, cc]):
                if self.cfg.ir_min_dropout_mm > 0.0 and (g * 1000.0) < self.cfg.ir_min_dropout_mm:
                    return 255.0
                noise = float(rng.normal(0.0, self.cfg.ir_noise_mm)) if self.cfg.ir_noise_mm > 0 else 0.0
                return _clamp(self.cfg.ir_zero_mm + g * 1000.0 + noise, self.cfg.ir_zero_mm - 10.0, 255.0)
            g += 0.005
        return 255.0

    def check_bumper_mask(self, cx: float, cy: float, cth: float) -> tuple:
        """Return (bumper_bitmask, min_clearance_m) for D-shape body at pose (cx, cy, cth)."""
        c, s = math.cos(cth), math.sin(cth)
        bmask = 0
        min_clr = 9.9
        # General perimeter sample for continuous clearance metric
        for lx, ly in (
            (self.cfg.d_front_x, 0.0),
            (self.cfg.d_front_x, 0.08),
            (self.cfg.d_front_x, -0.08),
            (self.cfg.d_front_x, self.cfg.d_half_w - 0.015),
            (self.cfg.d_front_x, -(self.cfg.d_half_w - 0.015)),
            (0.0, self.cfg.d_half_w),
            (0.0, -self.cfg.d_half_w),
            (-self.cfg.d_rear_r * 0.7, self.cfg.d_rear_r * 0.7),
            (-self.cfg.d_rear_r * 0.7, -self.cfg.d_rear_r * 0.7),
            (-self.cfg.d_rear_r, 0.0),
        ):
            wx = cx + c * lx - s * ly
            wy = cy + s * lx + c * ly
            d = self.world_dist_at(wx, wy, bumper=True)
            if d < min_clr:
                min_clr = d
        for bit, pts in self._bumper_zones:
            for lx, ly in pts:
                wx = cx + c * lx - s * ly
                wy = cy + s * lx + c * ly
                d = self.world_dist_at(wx, wy, bumper=True)
                if d < min_clr:
                    min_clr = d
                if d <= 0.006:
                    bmask |= bit
                    break
        return bmask, min_clr


class VirtualRobotPlant:
    """Physical chassis kinematics with wheel-scale mismatch, quantization, and bumper clamping."""

    def __init__(self, world: WorldModel, cfg: SimConfig, rng: np.random.Generator):
        self.world = world
        self.cfg = cfg
        self.rng = rng
        self.true_x = 0.0
        self.true_y = 0.0
        self.true_th = 0.0
        self.odom_x = 0.0
        self.odom_y = 0.0
        self.odom_th = 0.0
        self.vx = 0.0
        self.vth = 0.0
        self.t_s = 0.0
        self.dist_m = 0.0

    def reset_pose(self, x: float, y: float, th: float):
        self.true_x = float(x)
        self.true_y = float(y)
        self.true_th = _wrap_angle(float(th))
        self.odom_x = 0.0
        self.odom_y = 0.0
        self.odom_th = 0.0
        self.vx = 0.0
        self.vth = 0.0

    def step_physics(self, vt: float, wt: float, dt: float = None) -> tuple:
        """Advance plant by dt seconds. Returns (bmask, min_clr_m)."""
        dt = self.cfg.dt if dt is None else float(dt)
        max_dv = self.cfg.max_lin_accel * dt
        max_dw = self.cfg.max_ang_accel * dt
        self.vx += _clamp(vt - self.vx, -max_dv, max_dv)
        self.vth += _clamp(wt - self.vth, -max_dw, max_dw)

        vL_cmd = self.vx - 0.5 * self.vth * self.cfg.wheel_base_m
        vR_cmd = self.vx + 0.5 * self.vth * self.cfg.wheel_base_m
        dL_enc = round(vL_cmd * dt * 1000.0) * 0.001
        dR_enc = round(vR_cmd * dt * 1000.0) * 0.001

        # Physical wheel travel includes systematic L/R scale mismatch + small turn slip
        dL_phys = dL_enc / self.cfg.left_wheel_scale
        dR_phys = dR_enc / self.cfg.right_wheel_scale
        if abs(dR_enc - dL_enc) > 1e-4 and self.cfg.turn_slip_std > 0.0:
            slip = 1.0 + float(self.rng.normal(0.0, self.cfg.turn_slip_std))
            d_turn = 0.5 * (dR_phys - dL_phys) * _clamp(slip, 0.85, 1.15)
            d_lin = 0.5 * (dL_phys + dR_phys)
            dL_phys = d_lin - d_turn
            dR_phys = d_lin + d_turn

        ds_phys = 0.5 * (dL_phys + dR_phys)
        dth_phys = (dR_phys - dL_phys) / self.cfg.wheel_base_m
        mid_phys = self.true_th + 0.5 * dth_phys
        cand_x = self.true_x + ds_phys * math.cos(mid_phys)
        cand_y = self.true_y + ds_phys * math.sin(mid_phys)
        cand_th = _wrap_angle(self.true_th + dth_phys)

        _, cur_clr = self.world.check_bumper_mask(self.true_x, self.true_y, self.true_th)
        bmask, cand_clr = self.world.check_bumper_mask(cand_x, cand_y, cand_th)
        if bmask != 0 and cand_clr < cur_clr and cand_clr <= 0.006:
            # Physical stop against obstacle: do not penetrate further, wheel encoders stall
            self.vx = 0.0
            self.vth = 0.0
            self.t_s += dt
            return bmask, cand_clr

        self.true_x = cand_x
        self.true_y = cand_y
        self.true_th = cand_th
        self.dist_m += abs(ds_phys)

        # Odometry integration from commanded/encoded L/R distances (blind to scale error)
        ds_odom = 0.5 * (dL_enc + dR_enc)
        dth_odom = (dR_enc - dL_enc) / self.cfg.wheel_base_m
        mid_odom = self.odom_th + 0.5 * dth_odom
        self.odom_x += ds_odom * math.cos(mid_odom)
        self.odom_y += ds_odom * math.sin(mid_odom)
        self.odom_th = _wrap_angle(self.odom_th + dth_odom)
        self.t_s += dt
        return bmask, cand_clr


class VirtualEspController:
    """Faithful Python mirror of ESP32-C6 nav2_tcp_bridge.h motion & edge wall controllers."""

    def __init__(self, plant: VirtualRobotPlant, cfg: SimConfig):
        self.plant = plant
        self.cfg = cfg
        self.tf_x = 0.0
        self.tf_y = 0.0
        self.tf_yaw = 0.0
        self.lds_ring = [9.9] * 72
        self.lds_ranges = None
        self.has_lds = False
        self.lds_scan_odom_x = 0.0
        self.lds_scan_odom_y = 0.0
        self.lds_scan_odom_th = 0.0
        self.wall_sensor_mm = 255.0
        self.prev_edge_gap_m = -1.0
        self.edge_psi_trim = 0.0
        self.edge_graze_cushion_m = 0.0
        self.side_graze_until_s = 0.0
        self.side_graze_dir = 0.0
        self.side_graze_count = 0
        self.side_graze_window_s = 0.0
        self.side_graze_last_mask = 0
        self.side_graze_emit_s = -1.0
        self.edge_hold_rem_m = 0.0

    def on_bumper_mask(self, bmask: int, t_s: float) -> bool:
        """Mirror ESP32-C6 parse_bumpers() side-graze handling + alpha.91 adaptive cushion."""
        if bmask not in (1, 8):
            return False
        if self.side_graze_window_s == 0.0 or (t_s - self.side_graze_window_s) > 2.5 or bmask != self.side_graze_last_mask:
            self.side_graze_count = 0
            self.side_graze_window_s = t_s
            self.side_graze_last_mask = bmask
        new_ep = (
            self.side_graze_until_s == 0.0
            or t_s >= self.side_graze_until_s
            or (self.side_graze_emit_s >= 0.0 and (t_s - self.side_graze_emit_s) >= 0.45)
        )
        if new_ep and self.side_graze_count < 255:
            self.side_graze_count += 1
        if self.side_graze_count <= 2:
            self.side_graze_until_s = t_s + 0.55
            self.side_graze_dir = 1.0 if bmask == 8 else -1.0
            if bmask == 8:
                if self.edge_psi_trim < 0.0:
                    self.edge_psi_trim = 0.0
                if new_ep:
                    self.edge_graze_cushion_m = min(0.012, self.edge_graze_cushion_m + 0.004)
            if self.side_graze_emit_s < 0.0 or (t_s - self.side_graze_emit_s) >= 0.45:
                self.side_graze_emit_s = t_s
            return True
        self.side_graze_until_s = 0.0
        return False
        self.edge_hold_ox = 0.0
        self.edge_hold_oy = 0.0
        self.motion_profile = "transit"
        self.rotating_in_place = False

    def set_tf(self, tx: float, ty: float, tyaw: float):
        self.tf_x = float(tx)
        self.tf_y = float(ty)
        self.tf_yaw = _wrap_angle(float(tyaw))

    def est_pose(self) -> tuple:
        c, s = math.cos(self.tf_yaw), math.sin(self.tf_yaw)
        ox, oy, oth = self.plant.odom_x, self.plant.odom_y, self.plant.odom_th
        return (
            self.tf_x + c * ox - s * oy,
            self.tf_y + s * ox + c * oy,
            _wrap_angle(self.tf_yaw + oth),
        )

    def _edge_wall_control(
        self,
        psi_wall: float,
        wall_aligned: bool,
        along_rem: float,
        d_goal: float,
        herr: float,
        cte: float,
        vt: float,
        wt: float,
    ) -> tuple:
        """Exact mirror of PROFILE_EDGE in nav2_tcp_bridge.h for alpha68 vs alpha69."""
        d_half_w = self.cfg.d_half_w
        t_front = self.cfg.turret_to_front_m
        front_box_x = 9.9
        fr_intrude = False
        fr_step_ahead = False
        theta_wall = psi_wall
        lds_right_gap_m = 9.9
        lds_center_gap_m = 9.9
        lds_front_gap_m = 9.9
        fit_ry_zero = 0.0
        fit_slope = 0.0
        has_lds_wall = False
        angle_err_68 = 0.0

        if self.has_lds:
            if self.cfg.firmware_version in ("alpha80", "alpha83", "alpha86", "alpha87", "alpha88", "alpha90", "alpha91"):
                is_86 = (self.cfg.firmware_version in ("alpha86", "alpha87", "alpha88", "alpha90", "alpha91"))
                is_87 = (self.cfg.firmware_version in ("alpha87", "alpha88", "alpha90", "alpha91"))
                is_88 = (self.cfg.firmware_version in ("alpha88", "alpha90", "alpha91"))
                lat_off = 0.0135
                rw_pts = []
                use_full = self.lds_ranges is not None and len(self.lds_ranges) == 360
                degs = range(0, 360, 2) if use_full else range(72)
                for idx_d in degs:
                    if use_full:
                        deg = idx_d
                        r = float(self.lds_ranges[deg])
                        if r < 0.160 or r > 5.050:
                            continue
                        ang = math.radians(deg)
                    else:
                        deg = idx_d * 5 + 2
                        r = float(self.lds_ring[idx_d])
                        if r >= 9.0 or r < 0.160 or r > 5.050:
                            continue
                        ang = (idx_d * 5.0 + 2.5) * (math.pi / 180.0)
                    px = r * math.cos(ang)
                    py = r * math.sin(ang)
                    if not is_86:
                        if px > 0.05 and -(d_half_w - 0.004) <= py <= (d_half_w + 0.010):
                            if px < front_box_x:
                                front_box_x = px
                        if 0.08 <= px <= (t_front + 0.08) and -(d_half_w - 0.002) <= py <= -(d_half_w - 0.045):
                            fr_intrude = True
                    if (248 <= deg <= 258) or (294 <= deg <= 302):
                        continue
                    ang_w = ang - math.atan2(lat_off, r)
                    px_w = r * math.cos(ang_w)
                    ry_w = -(r * math.sin(ang_w))
                    if -0.26 <= px_w <= 0.34 and (d_half_w - 0.02) <= ry_w <= (d_half_w + 0.28) and len(rw_pts) < 64:
                        rw_pts.append((px_w, ry_w))
                if len(rw_pts) >= 4:
                    ry_med = sorted(p[1] for p in rw_pts)[len(rw_pts) // 2]
                    inl = [(px_i, ry_i) for px_i, ry_i in rw_pts if abs(ry_i - ry_med) <= (0.08 if self.cfg.firmware_version in ("alpha83", "alpha86") else 0.05)]
                    if len(inl) >= 4 and (max(p[0] for p in inl) - min(p[0] for p in inl)) >= 0.14:
                        mean_x = sum(p[0] for p in inl) / len(inl)
                        mean_y = sum(p[1] for p in inl) / len(inl)
                        sxx = sum((p[0] - mean_x) ** 2 for p in inl)
                        sxy = sum((p[0] - mean_x) * (p[1] - mean_y) for p in inl)
                        if sxx > 0.004:
                            slope = sxy / sxx
                            fit_th = math.atan(slope)
                            ry_zero = mean_y - slope * mean_x
                            rms_err = math.sqrt(sum((ry_i - (ry_zero + slope * px_i)) ** 2 for px_i, ry_i in inl) / len(inl))
                            wall_odom_yaw = _wrap_angle(self.lds_scan_odom_th - fit_th)
                            prop_th = _wrap_angle(self.plant.odom_th - wall_odom_yaw)
                            if rms_err <= 0.028 and abs(_wrap_angle(prop_th - psi_wall)) <= 0.35:
                                has_lds_wall = True
                                fit_ry_zero = ry_zero
                                fit_slope = slope
                                theta_wall = _clamp(prop_th, -0.50, 0.50)
                                dx_o = self.plant.odom_x - self.lds_scan_odom_x
                                dy_o = self.plant.odom_y - self.lds_scan_odom_y
                                lat_away = -dx_o * math.sin(wall_odom_yaw) + dy_o * math.cos(wall_odom_yaw)
                                ry_center = ry_zero - slope * self.cfg.laser_x_offset
                                ry_front = ry_zero + slope * (self.cfg.d_front_x - self.cfg.laser_x_offset)
                                gap_center = max(0.0, ry_center * math.cos(fit_th) - d_half_w + lat_away)
                                gap_front = max(0.0, ry_front * math.cos(fit_th) - d_half_w + lat_away)
                                lds_center_gap_m = gap_center
                                lds_front_gap_m = gap_front
                                lds_right_gap_m = min(gap_center, gap_front)
                step_x_max = t_front + 0.28
                close_x_max = t_front + 0.14
                fr_step_hits = 0
                fr_intrude_hits = 0
                for idx_d in degs:
                    if use_full:
                        deg = idx_d
                        r = float(self.lds_ranges[deg])
                        if r < 0.160 or r > 5.050:
                            continue
                        ang = math.radians(deg)
                    else:
                        deg = idx_d * 5 + 2
                        r = float(self.lds_ring[idx_d])
                        if r >= 9.0 or r < 0.160 or r > 5.050:
                            continue
                        ang = (idx_d * 5.0 + 2.5) * (math.pi / 180.0)
                    px_raw = r * math.cos(ang)
                    py_raw = r * math.sin(ang)
                    fb_ry = -(d_half_w - 0.022) if (is_87 and px_raw > 0.14) else -(d_half_w - 0.004)
                    if self.cfg.firmware_version in ("alpha83", "alpha86", "alpha87", "alpha88", "alpha90", "alpha91") and px_raw > 0.05 and fb_ry <= py_raw <= (d_half_w + 0.010):
                        on_right_wall = has_lds_wall and py_raw < -0.05 and ((-py_raw) >= (fit_ry_zero + fit_slope * px_raw) - 0.025)
                        if not on_right_wall and px_raw < front_box_x:
                            front_box_x = px_raw
                    if (248 <= deg <= 258) or (294 <= deg <= 302):
                        continue
                    ang_w = ang - math.atan2(lat_off, r)
                    px = r * math.cos(ang_w)
                    py = r * math.sin(ang_w)
                    ry_pt = -py
                    if is_86 and 0.08 <= px <= (t_front + 0.08) and (d_half_w - 0.045) <= ry_pt <= (d_half_w - 0.002):
                        intr_hit = (ry_pt < (fit_ry_zero + fit_slope * px) - 0.022) if has_lds_wall else (ry_pt <= (d_half_w - 0.004))
                        if intr_hit:
                            fr_intrude_hits += 1
                    if not fr_step_ahead and 0.10 <= px <= step_x_max and -(d_half_w + 0.012) <= py <= -(d_half_w - 0.065):
                        if is_86:
                            step_hit = (ry_pt < (fit_ry_zero + fit_slope * px) - 0.022) if has_lds_wall else (px <= close_x_max and py >= -(d_half_w - 0.004))
                        else:
                            step_hit = (has_lds_wall and ry_pt < (fit_ry_zero + fit_slope * px) - 0.018) or (
                                px <= close_x_max and py >= -(d_half_w + 0.004)
                            )
                        if step_hit:
                            fr_step_hits += 1
                            if fr_step_hits >= 2:
                                fr_step_ahead = True
                                if self.cfg.firmware_version not in ("alpha83", "alpha86", "alpha87", "alpha88", "alpha90", "alpha91"):
                                    break
                if is_86:
                    near_end_wall = (along_rem <= 0.52 or d_goal <= 0.52 or front_box_x <= (t_front + 0.32))
                    fr_intrude = (not near_end_wall) and (fr_intrude_hits >= 2)
                    if near_end_wall:
                        fr_step_ahead = False
            elif self.cfg.firmware_version == "alpha68":
                y_fr, y_rr = 9.9, 9.9
                for b in range(72):
                    r = self.lds_ring[b]
                    if r >= 9.0:
                        continue
                    ang = (b * 5.0 + 2.5) * (math.pi / 180.0)
                    px = r * math.cos(ang)
                    py = r * math.sin(ang)
                    if px > 0.05 and -(d_half_w - 0.004) <= py <= (d_half_w + 0.010):
                        if px < front_box_x:
                            front_box_x = px
                    if 0.08 <= px <= (t_front + 0.10) and -(d_half_w + 0.014) <= py <= -(d_half_w - 0.045):
                        fr_intrude = True
                    ry_abs = -py
                    if 0.02 <= px <= 0.22 and (d_half_w - 0.02) <= ry_abs <= (d_half_w + 0.26):
                        if ry_abs < y_fr:
                            y_fr = ry_abs
                    if -0.18 <= px <= -0.02 and (d_half_w - 0.02) <= ry_abs <= (d_half_w + 0.26):
                        if ry_abs < y_rr:
                            y_rr = ry_abs
                has_lds_wall = (y_fr < 1.0 and y_rr < 1.0 and abs(y_fr - y_rr) <= 0.12)
                if has_lds_wall:
                    angle_err_68 = _clamp(y_rr - y_fr, -0.08, 0.08)
                    lds_right_gap_m = max(0.0, 0.5 * (y_fr + y_rr) - d_half_w)
            else:
                rw_pts = []
                for b in range(72):
                    r = self.lds_ring[b]
                    if r >= 9.0:
                        continue
                    ang = (b * 5.0 + 2.5) * (math.pi / 180.0)
                    px = r * math.cos(ang)
                    py = r * math.sin(ang)
                    if px > 0.05 and -(d_half_w - 0.004) <= py <= (d_half_w + 0.010):
                        if px < front_box_x:
                            front_box_x = px
                    if 0.08 <= px <= (t_front + 0.08) and -(d_half_w - 0.002) <= py <= -(d_half_w - 0.045):
                        fr_intrude = True
                    ry_abs = -py
                    if -0.20 <= px <= 0.24 and (d_half_w - 0.02) <= ry_abs <= (d_half_w + 0.28) and len(rw_pts) < 32:
                        rw_pts.append((px, ry_abs))
                if len(rw_pts) >= 4:
                    ry_med = sorted(p[1] for p in rw_pts)[len(rw_pts) // 2]
                    inl = [(px, ry) for px, ry in rw_pts if abs(ry - ry_med) <= 0.05]
                    if len(inl) >= 4 and (max(p[0] for p in inl) - min(p[0] for p in inl)) >= 0.14:
                        mean_x = sum(p[0] for p in inl) / len(inl)
                        mean_y = sum(p[1] for p in inl) / len(inl)
                        sxx = sum((p[0] - mean_x) ** 2 for p in inl)
                        sxy = sum((p[0] - mean_x) * (p[1] - mean_y) for p in inl)
                        if sxx > 0.004:
                            slope = sxy / sxx
                            fit_th = math.atan(slope)
                            ry_zero = mean_y - slope * mean_x
                            rms_err = math.sqrt(sum((ry - (ry_zero + slope * px)) ** 2 for px, ry in inl) / len(inl))
                            wall_odom_yaw = _wrap_angle(self.lds_scan_odom_th - fit_th)
                            prop_th = _wrap_angle(self.plant.odom_th - wall_odom_yaw)
                            if rms_err <= 0.028 and abs(_wrap_angle(prop_th - psi_wall)) <= 0.35:
                                has_lds_wall = True
                                fit_ry_zero = ry_zero
                                fit_slope = slope
                                theta_wall = _clamp(prop_th, -0.50, 0.50)
                                dx_o = self.plant.odom_x - self.lds_scan_odom_x
                                dy_o = self.plant.odom_y - self.lds_scan_odom_y
                                lat_away = -dx_o * math.sin(wall_odom_yaw) + dy_o * math.cos(wall_odom_yaw)
                                if self.cfg.firmware_version == "alpha69":
                                    lds_right_gap_m = max(0.0, ry_zero * math.cos(fit_th) - d_half_w + lat_away)
                                else:
                                    ry_center = ry_zero - slope * self.cfg.laser_x_offset
                                    ry_front = ry_zero + slope * (self.cfg.d_front_x - self.cfg.laser_x_offset)
                                    gap_center = max(0.0, ry_center * math.cos(fit_th) - d_half_w + lat_away)
                                    gap_front = max(0.0, ry_front * math.cos(fit_th) - d_half_w + lat_away)
                                    lds_right_gap_m = min(gap_center, gap_front)
                step_x_max = t_front + 0.28
                close_x_max = t_front + 0.14
                for b in range(72):
                    r = self.lds_ring[b]
                    if r >= 9.0:
                        continue
                    ang = (b * 5.0 + 2.5) * (math.pi / 180.0)
                    px = r * math.cos(ang)
                    py = r * math.sin(ang)
                    if 0.10 <= px <= step_x_max and -(d_half_w + 0.012) <= py <= -(d_half_w - 0.065):
                        ry_pt = -py
                        if (has_lds_wall and ry_pt < (fit_ry_zero + fit_slope * px) - 0.018) or (
                            px <= close_x_max and py >= -(d_half_w + 0.004)
                        ):
                            fr_step_ahead = True
                            break

        if self.cfg.firmware_version in ("alpha88", "alpha90", "alpha91"):
            approaching_corner = (along_rem <= 0.16 or d_goal <= 0.16 or front_box_x <= (t_front + 0.15))
        else:
            approaching_corner = (along_rem <= 0.18 or d_goal <= 0.18 or front_box_x <= (t_front + 0.16))
        wall_aligned_edge = abs(psi_wall) < 0.65
        zero_mm = self.cfg.ir_zero_mm
        if self.cfg.firmware_version == "alpha68":
            ir_valid = (zero_mm - 12.0) <= self.wall_sensor_mm <= (zero_mm + 90.0)
            if approaching_corner and wall_aligned:
                vt = min(vt, _clamp(0.30 * max(0.0, along_rem) + 0.025, 0.040, 0.09))
                if ir_valid:
                    gap_m = max(0.0, (self.wall_sensor_mm - zero_mm) * 0.001)
                    psi_des = _clamp(6.0 * (0.026 - gap_m), 0.0, 0.20) if gap_m < 0.026 else 0.0
                    wt = _clamp(2.4 * _wrap_angle(psi_des - psi_wall) + 1.2 * angle_err_68, -0.14, 0.24)
                    self.prev_edge_gap_m = gap_m
                elif has_lds_wall:
                    wt = _clamp(2.4 * _wrap_angle(0.0 - psi_wall) + 1.2 * angle_err_68, -0.14, 0.18)
                    self.prev_edge_gap_m = -1.0
                else:
                    wt = _clamp(2.4 * _wrap_angle(0.0 - psi_wall), -0.14, 0.14)
                    self.prev_edge_gap_m = -1.0
            elif not approaching_corner and d_goal > 0.07 and abs(herr) < 0.55 and wall_aligned_edge and front_box_x > (t_front + 0.045):
                target_gap = 0.032
                if ir_valid:
                    gap_m = max(0.0, (self.wall_sensor_mm - zero_mm) * 0.001)
                    gap_err = gap_m - target_gap
                    psi_des = (
                        -_clamp(math.atan2(2.6 * gap_err, 1.0), 0.0, 0.21)
                        if gap_err >= 0.0
                        else _clamp(math.atan2(-7.0 * gap_err, 1.0), 0.0, 0.26)
                    )
                    w_wall = _clamp(2.4 * _wrap_angle(psi_des - psi_wall) + 1.2 * angle_err_68, -0.22, 0.28)
                    if fr_intrude:
                        w_wall = max(w_wall, 0.28)
                        vt = min(vt, 0.08)
                    elif gap_m < 0.018:
                        w_wall = max(w_wall, 0.14)
                        vt = min(vt, 0.08)
                    elif gap_m < 0.024:
                        vt = min(vt, 0.10)
                    wt = w_wall if cte <= 0.12 else _clamp(0.55 * wt + 0.45 * w_wall, -0.35, 0.35)
                    vt = _clamp(vt, 0.08, 0.12)
                    self.prev_edge_gap_m = gap_m
                else:
                    self.prev_edge_gap_m = -1.0
                    if has_lds_wall and lds_right_gap_m <= 0.24 and cte <= 0.16:
                        lds_err = lds_right_gap_m - target_gap
                        psi_des = (
                            -_clamp(math.atan2(2.0 * lds_err, 1.0), 0.0, 0.21)
                            if lds_err >= 0.0
                            else _clamp(math.atan2(-6.0 * lds_err, 1.0), 0.0, 0.24)
                        )
                        wt = _clamp(2.4 * _wrap_angle(psi_des - psi_wall) + 1.2 * angle_err_68, -0.20, 0.24)
                        if fr_intrude:
                            wt = max(wt, 0.28)
                            vt = min(vt, 0.08)
                        else:
                            vt = _clamp(vt, 0.08, 0.12)
                    elif fr_intrude:
                        wt = max(wt, 0.28)
                        vt = min(vt, 0.08)
            else:
                self.prev_edge_gap_m = -1.0
            return vt, wt

        elif self.cfg.firmware_version == "alpha69":
            # Legacy alpha69 controller (assumed fw_zero_mm=50.0 -> ~82-95mm standoff on D3)
            eff_psi = theta_wall if has_lds_wall else psi_wall
            fw_zero_mm = 50.0 if zero_mm < 1.0 else zero_mm
            ir_valid = (fw_zero_mm - 12.0) <= self.wall_sensor_mm <= (fw_zero_mm + 70.0)
            if approaching_corner and wall_aligned:
                vt = min(vt, _clamp(0.30 * max(0.0, along_rem) + 0.025, 0.040, 0.09))
                if ir_valid:
                    gap_m = max(0.0, (self.wall_sensor_mm - fw_zero_mm) * 0.001)
                    psi_des = _clamp(4.5 * (0.024 - gap_m), 0.0, 0.16) if gap_m < 0.024 else 0.0
                    wt = _clamp(1.8 * _wrap_angle(psi_des - eff_psi), -0.14, 0.20)
                    self.prev_edge_gap_m = gap_m
                else:
                    wt = _clamp(1.8 * _wrap_angle(0.0 - eff_psi), -0.14, 0.16)
                    self.prev_edge_gap_m = -1.0
            elif not approaching_corner and d_goal > 0.07 and abs(herr) < 0.55 and wall_aligned_edge and front_box_x > (t_front + 0.045):
                target_gap = 0.032
                lds_valid = has_lds_wall and lds_right_gap_m <= 0.22
                if ir_valid or lds_valid:
                    raw_gap_m = max(0.0, (self.wall_sensor_mm - fw_zero_mm) * 0.001) if ir_valid else lds_right_gap_m
                    gap_m = (0.55 * raw_gap_m + 0.45 * self.prev_edge_gap_m) if self.prev_edge_gap_m >= 0.0 else raw_gap_m
                    self.prev_edge_gap_m = gap_m
                    gap_err = gap_m - target_gap
                    psi_des = (
                        -_clamp(math.atan2(1.8 * gap_err, 1.0), 0.0, 0.18)
                        if gap_err >= 0.0
                        else _clamp(math.atan2(-4.5 * gap_err, 1.0), 0.0, 0.22)
                    )
                    w_wall = _clamp(1.8 * _wrap_angle(psi_des - eff_psi), -0.18, 0.22)
                    if fr_intrude:
                        w_wall = max(w_wall, 0.16)
                        vt = min(vt, 0.08)
                    elif gap_m < 0.010:
                        w_wall = max(w_wall, 0.10)
                        vt = min(vt, 0.08)
                    elif gap_m < 0.020:
                        vt = min(vt, 0.095)
                    wt = w_wall if cte <= 0.25 else _clamp(0.55 * wt + 0.45 * w_wall, -0.30, 0.30)
                    vt = _clamp(vt, 0.08, 0.12)
                else:
                    self.prev_edge_gap_m = -1.0
                    if fr_intrude:
                        wt = max(wt, 0.16)
                        vt = min(vt, 0.08)
            else:
                self.prev_edge_gap_m = -1.0
            return vt, wt

        if self.cfg.firmware_version in ("alpha80", "alpha83", "alpha86", "alpha87", "alpha88", "alpha90", "alpha91"):
            is_86 = (self.cfg.firmware_version in ("alpha86", "alpha87", "alpha88", "alpha90", "alpha91"))
            is_87 = (self.cfg.firmware_version in ("alpha87", "alpha88", "alpha90", "alpha91"))
            is_88 = (self.cfg.firmware_version in ("alpha88", "alpha90", "alpha91"))
            is_90 = (self.cfg.firmware_version in ("alpha90", "alpha91"))
            is_91 = (self.cfg.firmware_version == "alpha91")
            dt_e = _clamp(float(self.cfg.dt), 0.02, 0.25)
            right_graze_active = is_91 and (self.side_graze_until_s > 0.0 and self.plant.t_s < self.side_graze_until_s and self.side_graze_dir > 0.0)
            if is_91 and self.edge_graze_cushion_m > 0.0 and not right_graze_active:
                self.edge_graze_cushion_m = max(0.0, self.edge_graze_cushion_m - 0.0005 * dt_e)
            eff_psi = theta_wall if has_lds_wall else psi_wall
            w_intr = _clamp(2.0 * _wrap_angle(0.22 - eff_psi), 0.0, 0.24) if is_86 else 0.26
            w_step = _clamp(1.8 * _wrap_angle(0.16 - eff_psi), 0.0, 0.18) if is_86 else 0.24
            ir_valid = max(0.0, zero_mm - 12.0) <= self.wall_sensor_mm <= (zero_mm + 165.0)
            if approaching_corner and wall_aligned:
                self.edge_psi_trim = 0.0
                if is_86:
                    vt = min(vt, _clamp(0.28 * max(0.0, along_rem) + 0.020, 0.030, 0.085))
                else:
                    vt = min(vt, _clamp(0.30 * max(0.0, along_rem) + 0.025, 0.040, 0.09))
                lds_valid_ac = is_90 and has_lds_wall and lds_center_gap_m <= 0.22
                if ir_valid or lds_valid_ac:
                    ir_gap_ac = max(0.0, (self.wall_sensor_mm - zero_mm) * 0.001)
                    if is_90:
                        gap_m = min(lds_center_gap_m, ir_gap_ac) if (lds_valid_ac and ir_valid) else (lds_center_gap_m if lds_valid_ac else ir_gap_ac)
                    else:
                        gap_m = ir_gap_ac
                    if is_88:
                        peel_lim = 0.010 + (self.edge_graze_cushion_m if is_91 else 0.0)
                        allow_hold = (self.edge_graze_cushion_m <= 0.001) if is_91 else True
                        if gap_m < peel_lim:
                            psi_des = _clamp(5.0 * (peel_lim - gap_m), 0.0, 0.16)
                        elif allow_hold and along_rem > 0.06 and 0.016 < gap_m < 0.035:
                            psi_des = -_clamp(1.8 * (gap_m - 0.012), 0.0, 0.035)
                        else:
                            psi_des = 0.0
                        if is_90 and has_lds_wall and lds_front_gap_m < 0.008:
                            psi_fc_ac = _clamp(4.5 * (0.008 - lds_front_gap_m), 0.0, 0.16)
                            if psi_des < psi_fc_ac:
                                psi_des = psi_fc_ac
                    else:
                        c_lim = 0.011 if is_87 else 0.016
                        c_g = 5.0 if is_87 else 4.5
                        psi_des = _clamp(c_g * (c_lim - gap_m), 0.0, 0.16) if gap_m < c_lim else 0.0
                    wt = _clamp(2.0 * _wrap_angle(psi_des - eff_psi), -0.06, 0.20)
                    self.prev_edge_gap_m = gap_m
                else:
                    wt = _clamp(2.0 * _wrap_angle(0.0 - eff_psi), -0.06, 0.16)
                    self.prev_edge_gap_m = -1.0
                if fr_intrude:
                    wt = max(wt, w_intr)
                    vt = min(vt, 0.075)
            elif not approaching_corner and d_goal > 0.07 and abs(herr) < 0.55 and wall_aligned_edge and front_box_x > (t_front + 0.045):
                target_gap = (0.011 if is_88 else (0.012 if is_87 else 0.018)) + (self.edge_graze_cushion_m if is_91 else 0.0)
                suppress_wall_pull = is_87 and ((self.edge_hold_rem_m > 0.0) or (cte > 0.08 and wt > 0.02))
                if is_88:
                    lds_valid = has_lds_wall and lds_center_gap_m <= 0.22
                    if ir_valid or lds_valid:
                        ir_gap_m = max(0.0, (self.wall_sensor_mm - zero_mm) * 0.001)
                        if is_90:
                            raw_gap_m = (
                                min(lds_center_gap_m, ir_gap_m)
                                if (lds_valid and ir_valid)
                                else (lds_center_gap_m if lds_valid else ir_gap_m)
                            )
                        else:
                            raw_gap_m = (
                                (min(ir_gap_m, lds_center_gap_m) if (has_lds_wall and lds_center_gap_m < 0.010) else ir_gap_m)
                                if ir_valid
                                else lds_center_gap_m
                            )
                        gap_m = (0.55 * raw_gap_m + 0.45 * self.prev_edge_gap_m) if self.prev_edge_gap_m >= 0.0 else raw_gap_m
                        self.prev_edge_gap_m = gap_m
                        raw_err = gap_m - target_gap
                        db = 0.0010
                        gap_err = 0.0 if abs(raw_err) < db else ((raw_err - db) if raw_err > 0.0 else (raw_err + db))
                        psi_cap = 0.22
                        if gap_err >= 0.0:
                            eff_cg = (min(lds_center_gap_m, gap_m) if is_90 else lds_center_gap_m) if has_lds_wall else gap_m
                            base_p = _clamp(math.atan2((7.5 if is_91 else 5.5) * gap_err, 1.0), 0.0, 0.28)
                            psi_cap = math.asin(_clamp((eff_cg - 0.008) / ((1.15 if is_91 else 1.35) * float(self.cfg.d_front_x)), 0.0, 0.22))
                            psi_arc = (
                                ((0.80 if is_91 else 0.75) * psi_cap)
                                if (not fr_step_ahead and not fr_intrude and gap_m > (0.024 if is_91 else 0.028) and eff_cg > (0.022 if is_91 else 0.026))
                                else 0.0
                            )
                            psi_des = -min(max(base_p, psi_arc), psi_cap)
                        else:
                            psi_des = _clamp(math.atan2(-5.0 * gap_err, 1.0), 0.0, 0.18)
                        if has_lds_wall and lds_front_gap_m < 0.008:
                            psi_fc = _clamp(4.5 * (0.008 - lds_front_gap_m), 0.0, 0.16)
                            if psi_des < psi_fc:
                                psi_des = psi_fc
                        if (not suppress_wall_pull) and (not right_graze_active) and (not (self.has_lds and not has_lds_wall)) and not fr_intrude and not fr_step_ahead and gap_m < 0.055:
                            if gap_err > 0.0:
                                self.edge_psi_trim = _clamp(self.edge_psi_trim - 0.55 * gap_err * dt_e, -0.09, 0.05)
                            elif gap_err < 0.0:
                                self.edge_psi_trim = _clamp(self.edge_psi_trim - 0.75 * gap_err * dt_e, -0.09, 0.05)
                            t_trim_chk = target_gap if is_91 else 0.011
                            if (gap_m < t_trim_chk or (has_lds_wall and lds_front_gap_m < 0.008)) and self.edge_psi_trim < 0.0:
                                self.edge_psi_trim *= 0.60
                        elif suppress_wall_pull or right_graze_active or fr_intrude or fr_step_ahead or (self.has_lds and not has_lds_wall):
                            self.edge_psi_trim = 0.0
                        else:
                            self.edge_psi_trim *= 0.85
                        arc_thr = 0.024 if is_91 else 0.028
                        psi_in_max = max(0.04, psi_cap) if gap_m > arc_thr else 0.28
                        psi_cmd = _clamp(psi_des + self.edge_psi_trim, -psi_in_max, 0.22)
                        w_in_lim = -0.20 if (not fr_step_ahead and not fr_intrude and gap_m > arc_thr) else -0.18
                        w_wall = _clamp(2.0 * _wrap_angle(psi_cmd - eff_psi), w_in_lim, 0.28)
                        if suppress_wall_pull or (self.has_lds and not has_lds_wall):
                            if fr_intrude:
                                wt = max(wt, w_intr)
                                vt = min(vt, 0.075)
                            elif fr_step_ahead:
                                wt = max(wt, w_step)
                                vt = min(vt, 0.080)
                            elif gap_m < 0.007:
                                wt = max(wt, 0.14)
                                vt = min(vt, 0.08)
                            elif gap_err < 0.0 and ((not suppress_wall_pull) or gap_m < 0.010):
                                wt = max(wt, w_wall)
                                if gap_m < 0.010:
                                    vt = min(vt, 0.095)
                        else:
                            if fr_intrude:
                                w_wall = max(w_wall, w_intr)
                                vt = min(vt, 0.075)
                            elif fr_step_ahead:
                                w_wall = max(w_wall, w_step)
                                vt = min(vt, 0.080)
                            elif gap_m < 0.007:
                                w_wall = max(w_wall, 0.14)
                                vt = min(vt, 0.08)
                            elif gap_m < 0.010:
                                vt = min(vt, 0.095)
                            wt = w_wall if cte <= 0.25 else _clamp(0.55 * wt + 0.45 * w_wall, -0.34, 0.34)
                        vt = _clamp(vt, 0.06, 0.09)
                    else:
                        self.prev_edge_gap_m = -1.0
                        self.edge_psi_trim = 0.0
                        if fr_intrude:
                            wt = max(wt, w_intr)
                            vt = min(vt, 0.075)
                        elif fr_step_ahead:
                            wt = max(wt, w_step)
                            vt = min(vt, 0.080)
                else:
                    lds_valid = has_lds_wall and lds_right_gap_m <= 0.22
                    if ir_valid or lds_valid:
                        ir_gap_m = max(0.0, (self.wall_sensor_mm - zero_mm) * 0.001)
                        raw_gap_m = (
                            (min(ir_gap_m, lds_right_gap_m) if (has_lds_wall and lds_right_gap_m < 0.012) else ir_gap_m)
                            if ir_valid
                            else lds_right_gap_m
                        )
                        gap_m = (0.55 * raw_gap_m + 0.45 * self.prev_edge_gap_m) if self.prev_edge_gap_m >= 0.0 else raw_gap_m
                        self.prev_edge_gap_m = gap_m
                        raw_err = gap_m - target_gap
                        db = 0.002 if is_87 else 0.003
                        gap_err = 0.0 if abs(raw_err) < db else ((raw_err - db) if raw_err > 0.0 else (raw_err + db))
                        psi_cap = 0.26
                        if is_87:
                            if gap_err >= 0.0:
                                eff_cg = lds_center_gap_m if has_lds_wall else gap_m
                                base_p = _clamp(math.atan2(3.2 * gap_err, 1.0), 0.0, 0.24)
                                psi_cap = math.asin(_clamp((eff_cg - 0.012) / (1.35 * float(self.cfg.d_front_x)), 0.0, 0.26))
                                psi_arc = (0.85 * psi_cap) if (not fr_step_ahead and not fr_intrude and gap_m > 0.025 and eff_cg > 0.024) else 0.0
                                psi_des = -min(max(base_p, psi_arc), max(base_p, psi_cap))
                            else:
                                psi_des = _clamp(math.atan2(-4.5 * gap_err, 1.0), 0.0, 0.18)
                        elif is_86:
                            if gap_err >= 0.0:
                                base_p = _clamp(math.atan2(2.4 * gap_err, 1.0), 0.0, 0.22)
                                psi_corner = (
                                    math.asin(_clamp((lds_center_gap_m - 0.028) / (1.8 * float(self.cfg.d_front_x)), 0.0, 0.26))
                                    if (has_lds_wall and lds_center_gap_m > 0.035 and lds_right_gap_m >= 0.020 and not fr_step_ahead and not fr_intrude)
                                    else 0.0
                                )
                                psi_des = -max(base_p, psi_corner)
                            else:
                                psi_des = _clamp(math.atan2(-3.2 * gap_err, 1.0), 0.0, 0.16)
                        elif self.cfg.firmware_version == "alpha83":
                            if gap_err >= 0.0:
                                base_p = _clamp(math.atan2(3.2 * gap_err, 1.0), 0.0, 0.20)
                                psi_corner = (
                                    math.asin(_clamp((min(gap_m, lds_center_gap_m) - 0.026) / float(self.cfg.d_front_x), 0.0, 0.36))
                                    if (has_lds_wall and lds_right_gap_m >= 0.018 and not fr_step_ahead and not fr_intrude)
                                    else 0.0
                                )
                                psi_des = -max(base_p, psi_corner)
                            else:
                                psi_des = _clamp(math.atan2(-4.5 * gap_err, 1.0), 0.0, 0.22)
                        else:
                            psi_des = (
                                -_clamp(math.atan2(3.2 * gap_err, 1.0), 0.0, 0.20)
                                if gap_err >= 0.0
                                else _clamp(math.atan2(-4.5 * gap_err, 1.0), 0.0, 0.22)
                            )
                        trim_gap_ok = (gap_m < 0.030) if is_87 else ((gap_m < 0.055) if self.cfg.firmware_version in ("alpha83", "alpha86") else True)
                        if (not suppress_wall_pull) and (not (self.has_lds and not has_lds_wall)) and not fr_intrude and not fr_step_ahead and trim_gap_ok:
                            dt_e = _clamp(float(self.cfg.dt), 0.02, 0.25)
                            if is_87:
                                if gap_err > 0.0:
                                    self.edge_psi_trim = _clamp(self.edge_psi_trim - 0.24 * gap_err * dt_e, -0.08, 0.04)
                                elif gap_err < 0.0:
                                    self.edge_psi_trim = _clamp(self.edge_psi_trim - 0.35 * gap_err * dt_e, -0.08, 0.04)
                                if gap_m < 0.011 and self.edge_psi_trim < 0.0:
                                    self.edge_psi_trim *= 0.80
                            elif is_86:
                                if gap_err > 0.0:
                                    self.edge_psi_trim = _clamp(self.edge_psi_trim - 0.14 * gap_err * dt_e, -0.06, 0.04)
                                elif gap_err < 0.0:
                                    self.edge_psi_trim = _clamp(self.edge_psi_trim - 0.40 * gap_err * dt_e, -0.06, 0.04)
                                if gap_m < 0.015 and self.edge_psi_trim < 0.0:
                                    self.edge_psi_trim *= 0.80
                            else:
                                if gap_err > 0.0:
                                    self.edge_psi_trim = _clamp(self.edge_psi_trim - 0.22 * gap_err * dt_e, -0.10, 0.06)
                                elif gap_err < 0.0:
                                    self.edge_psi_trim = _clamp(self.edge_psi_trim - 0.65 * gap_err * dt_e, -0.10, 0.06)
                                if gap_m < 0.015 and self.edge_psi_trim < 0.0:
                                    self.edge_psi_trim = 0.0
                        else:
                            self.edge_psi_trim = 0.0
                        if is_87:
                            psi_in_max = max(0.04, psi_cap) if gap_m > 0.025 else 0.26
                            psi_cmd = _clamp(psi_des + self.edge_psi_trim, -psi_in_max, 0.22)
                            w_in_lim = -0.28 if (not fr_step_ahead and not fr_intrude and gap_m > 0.025) else -0.20
                            w_wall = _clamp(1.8 * _wrap_angle(psi_cmd - eff_psi), w_in_lim, 0.26)
                        elif is_86:
                            psi_cmd = _clamp(psi_des + self.edge_psi_trim, -0.28, 0.20)
                            w_in_lim = -0.24 if (has_lds_wall and lds_center_gap_m > 0.050 and lds_right_gap_m >= 0.020 and not fr_step_ahead and not fr_intrude) else -0.18
                            w_wall = _clamp(1.5 * _wrap_angle(psi_cmd - eff_psi), w_in_lim, 0.24)
                        elif self.cfg.firmware_version == "alpha83":
                            psi_cmd = _clamp(psi_des + self.edge_psi_trim, -0.38, 0.24)
                            w_in_lim = -0.32 if (has_lds_wall and lds_center_gap_m > 0.045 and lds_right_gap_m >= 0.018 and not fr_step_ahead and not fr_intrude) else -0.22
                            w_wall = _clamp(2.0 * _wrap_angle(psi_cmd - eff_psi), w_in_lim, 0.34)
                        else:
                            psi_cmd = _clamp(psi_des + self.edge_psi_trim, -0.22, 0.22)
                            w_wall = _clamp(2.0 * _wrap_angle(psi_cmd - eff_psi), -0.22, 0.24)
                        peel_w = 0.12 if is_87 else (0.10 if is_86 else 0.12)
                        close_peel = 0.007 if is_87 else 0.008
                        close_slow = 0.011 if is_87 else 0.014
                        if suppress_wall_pull or (self.has_lds and not has_lds_wall):
                            if fr_intrude:
                                wt = max(wt, w_intr)
                                vt = min(vt, 0.075)
                            elif fr_step_ahead:
                                wt = max(wt, w_step)
                                vt = min(vt, 0.080)
                            elif gap_m < close_peel:
                                wt = max(wt, peel_w)
                                vt = min(vt, 0.08)
                            elif gap_err < 0.0 and ((not suppress_wall_pull) or gap_m < 0.010):
                                wt = max(wt, w_wall)
                                if gap_m < close_slow:
                                    vt = min(vt, 0.095)
                        else:
                            if fr_intrude:
                                w_wall = max(w_wall, w_intr)
                                vt = min(vt, 0.075)
                            elif fr_step_ahead:
                                w_wall = max(w_wall, w_step)
                                vt = min(vt, 0.080)
                            elif gap_m < close_peel:
                                w_wall = max(w_wall, peel_w)
                                vt = min(vt, 0.08)
                            elif gap_m < close_slow:
                                vt = min(vt, 0.095)
                            wt = w_wall if cte <= 0.25 else _clamp(0.55 * wt + 0.45 * w_wall, -0.34, 0.34)
                        vt = _clamp(vt, 0.06, 0.09)
                    else:
                        self.prev_edge_gap_m = -1.0
                        self.edge_psi_trim = 0.0
                        if fr_intrude:
                            wt = max(wt, w_intr)
                            vt = min(vt, 0.075)
                        elif fr_step_ahead:
                            wt = max(wt, w_step)
                            vt = min(vt, 0.080)
            else:
                self.prev_edge_gap_m = -1.0
                self.edge_psi_trim = 0.0
            return vt, wt

        # alpha71/72 controller (20 mm tight edge gap with true wall_sensor_zero_mm)
        eff_psi = theta_wall if has_lds_wall else psi_wall
        ir_valid = max(0.0, zero_mm - 12.0) <= self.wall_sensor_mm <= (zero_mm + 120.0)
        if approaching_corner and wall_aligned:
            vt = min(vt, _clamp(0.30 * max(0.0, along_rem) + 0.025, 0.040, 0.09))
            if ir_valid:
                gap_m = max(0.0, (self.wall_sensor_mm - zero_mm) * 0.001)
                psi_des = _clamp(4.5 * (0.016 - gap_m), 0.0, 0.16) if gap_m < 0.016 else 0.0
                wt = _clamp(2.0 * _wrap_angle(psi_des - eff_psi), -0.06, 0.20)
                self.prev_edge_gap_m = gap_m
            else:
                wt = _clamp(2.0 * _wrap_angle(0.0 - eff_psi), -0.06, 0.16)
                self.prev_edge_gap_m = -1.0
            if fr_intrude:
                wt = max(wt, 0.26)
                vt = min(vt, 0.075)
        elif not approaching_corner and d_goal > 0.07 and abs(herr) < 0.55 and wall_aligned_edge and front_box_x > (t_front + 0.045):
            target_gap = 0.020
            lds_valid = has_lds_wall and lds_right_gap_m <= 0.22
            if ir_valid or lds_valid:
                ir_gap_m = max(0.0, (self.wall_sensor_mm - zero_mm) * 0.001)
                raw_gap_m = (
                    (min(ir_gap_m, lds_right_gap_m) if (has_lds_wall and lds_right_gap_m < 0.012) else ir_gap_m)
                    if ir_valid
                    else lds_right_gap_m
                )
                gap_m = (0.55 * raw_gap_m + 0.45 * self.prev_edge_gap_m) if self.prev_edge_gap_m >= 0.0 else raw_gap_m
                self.prev_edge_gap_m = gap_m
                gap_err = gap_m - target_gap
                psi_des = (
                    -_clamp(math.atan2(3.2 * gap_err, 1.0), 0.0, 0.22)
                    if gap_err >= 0.0
                    else _clamp(math.atan2(-4.5 * gap_err, 1.0), 0.0, 0.22)
                )
                w_wall = _clamp(2.0 * _wrap_angle(psi_des - eff_psi), -0.20, 0.24)
                if self.has_lds and not has_lds_wall:
                    if fr_intrude:
                        wt = max(wt, 0.26)
                        vt = min(vt, 0.075)
                    elif fr_step_ahead:
                        wt = max(wt, 0.24)
                        vt = min(vt, 0.080)
                    elif gap_m < 0.008:
                        wt = max(wt, 0.12)
                        vt = min(vt, 0.08)
                    elif gap_err < 0.0:
                        wt = max(wt, w_wall)
                        if gap_m < 0.014:
                            vt = min(vt, 0.095)
                else:
                    if fr_intrude:
                        w_wall = max(w_wall, 0.26)
                        vt = min(vt, 0.075)
                    elif fr_step_ahead:
                        w_wall = max(w_wall, 0.24)
                        vt = min(vt, 0.080)
                    elif gap_m < 0.008:
                        w_wall = max(w_wall, 0.12)
                        vt = min(vt, 0.08)
                    elif gap_m < 0.014:
                        vt = min(vt, 0.095)
                    wt = w_wall if cte <= 0.25 else _clamp(0.55 * wt + 0.45 * w_wall, -0.30, 0.30)
                vt = _clamp(vt, 0.08, 0.12)
            else:
                self.prev_edge_gap_m = -1.0
                if fr_intrude:
                    wt = max(wt, 0.26)
                    vt = min(vt, 0.075)
                elif fr_step_ahead:
                    wt = max(wt, 0.24)
                    vt = min(vt, 0.080)
        else:
            self.prev_edge_gap_m = -1.0
        return vt, wt

    def compute_path_cmd(self, pts: list, final_yaw: float, has_yaw: bool) -> tuple:
        """Compute one ESP32 MODE_PATH tick (reached, vt, wt)."""
        mx, my, mth = self.est_pose()
        gx, gy = float(pts[-1][0]), float(pts[-1][1])
        d_goal = math.hypot(gx - mx, gy - my)
        edge_wall_leg = (self.motion_profile == "edge" and not has_yaw)
        psi_wall = _wrap_angle(mth - final_yaw)
        wall_aligned = abs(psi_wall) < 0.55
        fx_w, fy_w = math.cos(final_yaw), math.sin(final_yaw)
        along_rem = (gx - mx) * fx_w + (gy - my) * fy_w
        lat_err = -(gx - mx) * fy_w + (gy - my) * fx_w
        edge_plane_reached = (
            edge_wall_leg and wall_aligned
            and along_rem <= (0.012 if self.cfg.firmware_version in ("alpha86", "alpha87") else 0.035)
            and abs(lat_err) <= 0.18 and d_goal <= 0.22
        )
        is_clean = self.motion_profile in ("clean", "edge")
        if self.cfg.firmware_version in ("alpha86", "alpha87", "alpha88", "alpha90", "alpha91"):
            arrive_r = 0.020 if (not has_yaw and self.motion_profile == "edge") else (0.040 if (not has_yaw and is_clean) else 0.08)
        else:
            arrive_r = 0.045 if (not has_yaw and is_clean) else 0.08
        if d_goal < arrive_r or edge_plane_reached:
            self.rotating_in_place = False
            return True, 0.0, 0.0

        base_la = (
            _clamp(0.22 + 0.25 * abs(self.plant.vx), 0.22, 0.30)
            if is_clean
            else _clamp(0.36 + 0.45 * abs(self.plant.vx), 0.34, 0.48)
        )
        # find_carrot
        if len(pts) == 1:
            cx, cy, cte = gx, gy, d_goal
        else:
            best_seg = 0
            best_d2 = 1e9
            best_t = 0.0
            best_l = 0.0
            for si in range(len(pts) - 1):
                ax, ay = float(pts[si][0]), float(pts[si][1])
                bx, by = float(pts[si + 1][0]), float(pts[si + 1][1])
                vx, vy = bx - ax, by - ay
                s2 = vx * vx + vy * vy
                t = _clamp(((mx - ax) * vx + (my - ay) * vy) / s2, 0.0, 1.0) if s2 > 1e-8 else 0.0
                qx, qy = ax + t * vx, ay + t * vy
                d2 = (mx - qx) ** 2 + (my - qy) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_seg = si
                    best_t = t
                    best_l = math.sqrt(s2)
            cte = math.sqrt(best_d2)
            la = _clamp(base_la - 0.55 * cte, 0.14, base_la)
            rem = la
            cx, cy = gx, gy
            rem_seg = best_l * (1.0 - best_t)
            if best_l > 1e-4 and rem <= rem_seg:
                u = best_t + rem / best_l
                cx = float(pts[best_seg][0]) + u * (float(pts[best_seg + 1][0]) - float(pts[best_seg][0]))
                cy = float(pts[best_seg][1]) + u * (float(pts[best_seg + 1][1]) - float(pts[best_seg][1]))
            else:
                rem -= rem_seg
                for si in range(best_seg + 1, len(pts) - 1):
                    ax, ay = float(pts[si][0]), float(pts[si][1])
                    bx, by = float(pts[si + 1][0]), float(pts[si + 1][1])
                    sl = math.hypot(bx - ax, by - ay)
                    if sl > 1e-4 and rem <= sl:
                        u = rem / sl
                        cx = ax + u * (bx - ax)
                        cy = ay + u * (by - ay)
                        break
                    rem -= sl

        dx, dy = cx - mx, cy - my
        c, s = math.cos(mth), math.sin(mth)
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        herr = math.atan2(ly, lx)

        near_edge_plane = edge_wall_leg and wall_aligned and -0.05 < along_rem <= 0.22 and abs(lat_err) <= 0.22
        if near_edge_plane:
            self.rotating_in_place = False
        elif not self.rotating_in_place and abs(herr) > 0.90:
            self.rotating_in_place = True
        elif self.rotating_in_place and abs(herr) < 0.18:
            self.rotating_in_place = False

        if self.rotating_in_place:
            if abs(self.plant.vx) > 0.03:
                return False, 0.0, 0.0
            mag = _clamp(0.85 * abs(herr), 0.07, 0.34 if is_clean else 0.40)
            return False, 0.0, (mag if herr >= 0.0 else -mag)

        prof_max_v = 0.12 if self.motion_profile == "edge" else (0.14 if self.motion_profile == "clean" else 0.22)
        l_eff = max(0.16, math.hypot(lx, ly))
        kappa = (2.0 * ly) / (l_eff * l_eff)
        vt = prof_max_v / (1.0 + 1.8 * abs(kappa) + 1.5 * max(0.0, cte - 0.06))
        min_v = 0.035 if d_goal < 0.25 else 0.06
        if d_goal < 0.55:
            vt = min(vt, max(min_v, 0.34 * d_goal + 0.020))
        vt = _clamp(vt, min_v, prof_max_v)
        max_w = 0.40 if is_clean else 0.50
        wt = _clamp(vt * kappa, -max_w, max_w)
        if self.motion_profile == "edge":
            if self.edge_hold_rem_m > 0.0:
                dh = math.hypot(self.plant.odom_x - self.edge_hold_ox, self.plant.odom_y - self.edge_hold_oy)
                self.edge_hold_ox = self.plant.odom_x
                self.edge_hold_oy = self.plant.odom_y
                self.edge_hold_rem_m = max(0.0, self.edge_hold_rem_m - dh)
            vt, wt = self._edge_wall_control(psi_wall, wall_aligned, along_rem, d_goal, herr, cte, vt, wt)
        if self.cfg.firmware_version == "alpha91" and self.side_graze_until_s > 0.0 and self.plant.t_s < self.side_graze_until_s:
            vt = min(vt, 0.068)
            wt = max(wt, 0.28) if self.side_graze_dir > 0.0 else min(wt, -0.28)
        return False, vt, wt


class Nav2CostmapPlanner:
    """Replicates Nav2 global_costmap (inscribed 0.168, inflation 0.24, scale 10.0) + Navfn A*."""

    def __init__(self, world: WorldModel):
        self.world = world
        self.res = world.res
        self.ox = world.ox
        self.oy = world.oy
        self.h = world.h
        self.w = world.w
        self.static_obs = world.occ | world.keepout_occ
        self.dyn_obs = np.zeros_like(self.static_obs, dtype=bool)
        self._cost_cache = None

    def clear_dynamic(self, bumper_hits: list = None, confirmed: list = None):
        self.dyn_obs.fill(False)
        for mx, my in list(bumper_hits or []) + list(confirmed or []):
            self._stamp_world_pt(mx, my)
        self._cost_cache = None

    def _stamp_world_pt(self, wx: float, wy: float):
        c = int(round((wx - self.ox) / self.res))
        r = int(round((self.h - 1) - (wy - self.oy) / self.res))
        if 0 <= r < self.h and 0 <= c < self.w:
            self.dyn_obs[r, c] = True

    def update_from_scan(self, ranges: list, rx: float, ry: float, rth: float, lx_off: float, ly_off: float, bumper_pts: list = None):
        self.dyn_obs.fill(False)
        c, s = math.cos(rth), math.sin(rth)
        tx = rx + c * lx_off - s * ly_off
        ty = ry + s * lx_off + c * ly_off
        for deg in range(0, 360, 2):
            r = ranges[deg]
            if 0.16 <= r <= 3.80 and math.isfinite(r):
                a = rth + math.radians(deg)
                self._stamp_world_pt(tx + r * math.cos(a), ty + r * math.sin(a))
        for mx, my in bumper_pts or []:
            self._stamp_world_pt(mx, my)
        self._cost_cache = None

    def _get_cost_grid(self) -> np.ndarray:
        if self._cost_cache is not None:
            return self._cost_cache
        occ = self.static_obs | self.dyn_obs
        d_m = _distance_from_obstacles(occ, max_dist=8.0) * self.res
        # Nav2 inflation curve matching nav2_params.yaml: inscribed=0.168, inflation=0.24, scale=10.0
        lethal = d_m < 0.155
        cost = np.where(
            lethal,
            np.inf,
            np.where(d_m < 0.26, 1.0 + 18.0 * np.exp(-10.0 * np.maximum(0.0, d_m - 0.155)), 1.0),
        ).astype(np.float32)
        self._cost_cache = cost
        return cost

    def compute_path(self, sx: float, sy: float, gx: float, gy: float) -> list:
        cost = self._get_cost_grid()
        inv_res = 1.0 / self.res
        sc = _clamp(int(round((sx - self.ox) * inv_res)), 0, self.w - 1)
        sr = _clamp(int(round((self.h - 1) - (sy - self.oy) * inv_res)), 0, self.h - 1)
        gc = _clamp(int(round((gx - self.ox) * inv_res)), 0, self.w - 1)
        gr = _clamp(int(round((self.h - 1) - (gy - self.oy) * inv_res)), 0, self.h - 1)

        def snap_free(r0: int, c0: int) -> tuple:
            if math.isfinite(cost[r0, c0]):
                return r0, c0
            vis = {(r0, c0)}
            q = deque([(r0, c0)])
            while q and len(vis) < 120:
                cr, cc = q.popleft()
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < self.h and 0 <= nc < self.w and (nr, nc) not in vis:
                        if math.isfinite(cost[nr, nc]):
                            return nr, nc
                        vis.add((nr, nc))
                        q.append((nr, nc))
            return r0, c0

        sr, sc = snap_free(sr, sc)
        gr, gc = snap_free(gr, gc)
        if (sr, sc) == (gr, gc):
            return [(sx, sy), (gx, gy)]

        g_score = {(sr, sc): 0.0}
        came = {}
        pq = [(math.hypot(gr - sr, gc - sc), 0.0, sr, sc)]
        closed = set()
        nbrs = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142))
        found = False
        while pq:
            _, cur_g, cr, cc = heapq.heappop(pq)
            if (cr, cc) in closed:
                continue
            closed.add((cr, cc))
            if (cr, cc) == (gr, gc):
                found = True
                break
            if len(closed) > 30000:
                break
            for dr, dc, step_d in nbrs:
                nr, nc = cr + dr, cc + dc
                if not (0 <= nr < self.h and 0 <= nc < self.w) or (nr, nc) in closed:
                    continue
                cval = float(cost[nr, nc])
                if not math.isfinite(cval):
                    continue
                ng = cur_g + step_d * cval
                if ng < g_score.get((nr, nc), 1e12):
                    g_score[(nr, nc)] = ng
                    came[(nr, nc)] = (cr, cc)
                    heapq.heappush(pq, (ng + math.hypot(gr - nr, gc - nc), ng, nr, nc))

        if not found:
            return []
        raw = []
        cur = (gr, gc)
        while cur != (sr, sc):
            raw.append((self.ox + cur[1] * self.res, self.oy + (self.h - 1 - cur[0]) * self.res))
            cur = came[cur]
        raw.append((sx, sy))
        raw.reverse()
        raw[-1] = (gx, gy)
        # Light smoothing (matches Navfn gradient/potential path) without erasing inflation curve
        sm = list(raw)
        for _ in range(3):
            nxt = [sm[0]]
            for k in range(1, len(sm) - 1):
                nx = 0.25 * sm[k - 1][0] + 0.50 * sm[k][0] + 0.25 * sm[k + 1][0]
                ny = 0.25 * sm[k - 1][1] + 0.50 * sm[k][1] + 0.25 * sm[k + 1][1]
                nc = _clamp(int(round((nx - self.ox) * inv_res)), 0, self.w - 1)
                nr = _clamp(int(round((self.h - 1) - (ny - self.oy) * inv_res)), 0, self.h - 1)
                nxt.append((nx, ny) if math.isfinite(cost[nr, nc]) else sm[k])
            nxt.append(sm[-1])
            sm = nxt
        out = [sm[0]]
        for px, py in sm[1:-1]:
            if math.hypot(px - out[-1][0], py - out[-1][1]) >= 0.085:
                out.append((px, py))
        if math.hypot(sm[-1][0] - out[-1][0], sm[-1][1] - out[-1][1]) > 0.02:
            out.append(sm[-1])
        return out


class VirtualSlugoHarness:
    """Executes coverage plans using real NeatoDriver localization/path/replan logic in virtual time."""

    def __init__(self, world: WorldModel, cfg: SimConfig):
        _ensure_ros_stubs()
        import neato_driver  # imported lazily after stubbing ROS if needed

        self.neato_driver = neato_driver
        self.world = world
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.plant = VirtualRobotPlant(world, cfg, self.rng)
        self.esp = VirtualEspController(self.plant, cfg)
        self.planner = Nav2CostmapPlanner(world)

        self._tmp_dir = tempfile.mkdtemp(prefix="vslugo_env_")
        self.live_env_pgm = os.path.join(self._tmp_dir, "map_live_plan.pgm")

        drv = neato_driver.NeatoDriver.__new__(neato_driver.NeatoDriver)
        drv.mode = "nav"
        drv.engaged = True
        drv.auto_mode = True
        drv.busy_maneuver = None
        drv.motion_profile = "edge"
        drv.amcl_pose = [0.0, 0.0, 0.0]
        drv.odom_x = 0.0
        drv.odom_y = 0.0
        drv.odom_th = 0.0
        drv.vx = 0.0
        drv.vth = 0.0
        drv.last_ranges = [4.0] * 360
        drv.latest_scan_xy = []
        drv.tf_map_odom = [0.0, 0.0, 0.0]
        drv._last_scan_ts = 0.0
        drv._last_scan_seq = 0
        drv._last_localized_scan_seq = -1
        drv._last_scan_odom = None
        drv._stationary_fix_active = False
        drv._last_reseed_ts = -999.0
        drv._high_err_streak = 0
        drv._bumper_lock = threading.Lock()
        drv._tf_lock = threading.Lock()
        drv._loc_lock = threading.Lock()
        drv._chamfer_lock = threading.Lock()
        drv._bumper_hits = []
        drv._recent_tap_log = []
        drv._confirmed_obstacles = []
        drv._env_lock = threading.Lock()
        drv._env_log_odds = None
        drv._env_structural_mask = None
        drv._env_interior_clearable = None
        drv._env_added_mask = None
        drv._env_cleared_mask = None
        drv._env_last_save_ts = 0.0
        drv._live_env_version = 0
        drv._live_env_added_cells = 0
        drv._live_env_cleared_cells = 0
        drv._init_pose_sent = True
        drv._pose_fix_seq = 0
        drv._static_map_cache = world.smap
        drv.map_pgm_path = os.path.join(self._tmp_dir, "map.pgm")
        shutil.copy2(world.map_pgm, drv.map_pgm_path)
        drv.kinematics = {
            "wheel_base_m": cfg.wheel_base_m,
            "d_front_x": cfg.d_front_x,
            "laser_x_offset": cfg.laser_x_offset,
            "laser_y_offset": cfg.laser_y_offset,
            "turret_to_front_m": cfg.turret_to_front_m,
            "turret_to_rear_m": max(0.05, cfg.d_rear_r + cfg.laser_x_offset),
            "d_half_w": cfg.d_half_w,
            "wall_sensor_zero_mm": cfg.ir_zero_mm,
        }
        drv._logger_obj = _DummyLogger()
        drv.get_logger = lambda: drv._logger_obj
        drv._publish_bumper_cloud = lambda: None
        drv._load_static_map = lambda: world.smap
        drv._is_world_keepout = lambda x, y: self._is_keepout_pt(x, y)
        drv.get_clock = lambda: types.SimpleNamespace(now=lambda: types.SimpleNamespace(to_msg=lambda: None))
        drv.pub_scan = types.SimpleNamespace(publish=lambda msg: None)
        self.drv = drv

        self.true_path = []
        self.actual_path = []  # estimated poses recorded like CleanedAreaTracker
        self.samples = []
        self.collisions = []
        self.proactive_replans = []
        self.bumper_events = []
        self.loc_fixes = []
        self.pose_errors_m = []
        self._last_col_xy = None
        self._last_col_t = -99.0
        self._next_scan_t = 0.0
        self._last_bump_t = -99.0
        self._last_chamfer_t = -99.0
        self._last_proactive_t = -99.0

    def cleanup(self):
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def _is_keepout_pt(self, x: float, y: float) -> bool:
        c = int(round((x - self.world.ox) / self.world.res))
        r = int(round((self.world.h - 1) - (y - self.world.oy) / self.world.res))
        if not (0 <= r < self.world.h and 0 <= c < self.world.w):
            return True
        return bool(self.world.keepout_occ[r, c])

    def set_start_pose(self, x: float, y: float, th: float):
        self.plant.reset_pose(x, y, th)
        self.drv.odom_x = 0.0
        self.drv.odom_y = 0.0
        self.drv.odom_th = 0.0
        self.drv.tf_map_odom = [float(x), float(y), _wrap_angle(float(th))]
        self.drv.amcl_pose = [float(x), float(y), _wrap_angle(float(th))]
        self.esp.set_tf(x, y, th)
        self.true_path.append([round(x, 3), round(y, 3), 0])
        self.actual_path.append([round(x, 3), round(y, 3), 0])
        self._deliver_scan_and_localize(force=True, save_env=False)

    def _sync_driver_odom(self):
        self.drv.odom_x = self.plant.odom_x
        self.drv.odom_y = self.plant.odom_y
        self.drv.odom_th = self.plant.odom_th
        self.drv.vx = self.plant.vx
        self.drv.vth = self.plant.vth
        mx, my, mth = self.esp.est_pose()
        self.drv.amcl_pose = [mx, my, mth]

    def _deliver_scan_and_localize(self, force: bool = False, save_env: bool = True):
        """Emit virtual LDS scan, run real NeatoDriver Chamfer tracker + passive remapper."""
        moving = abs(self.plant.vx) > 0.02 or abs(self.plant.vth) > 0.02
        period = self.cfg.lidar_moving_period_s if moving else self.cfg.lidar_stationary_period_s
        if not force and self.plant.t_s < self._next_scan_t:
            return False
        self._next_scan_t = self.plant.t_s + period

        ranges, lds_ring = self.world.raycast_lidar(
            self.plant.true_x, self.plant.true_y, self.plant.true_th, self.rng
        )
        self.esp.lds_ring = lds_ring
        self.esp.lds_ranges = ranges
        self.esp.has_lds = True
        self.esp.lds_scan_odom_x = self.plant.odom_x
        self.esp.lds_scan_odom_y = self.plant.odom_y
        self.esp.lds_scan_odom_th = self.plant.odom_th
        self.drv.last_ranges = ranges
        self.drv._last_scan_ts = time.monotonic()
        self.drv._last_scan_seq += 1

        self._sync_driver_odom()
        if not force and (self.plant.t_s - self._last_chamfer_t) < 0.45:
            return True
        self._last_chamfer_t = self.plant.t_s
        cur_x, cur_y, cur_yaw = self.drv.amcl_pose
        allow_rec = abs(self.plant.vth) < 0.12 and (self.plant.t_s - self.drv._last_reseed_ts) >= 2.0
        res = self.neato_driver.NeatoDriver._chamfer_track_step(
            self.world.smap,
            ranges,
            cur_x,
            cur_y,
            cur_yaw,
            allow_wide=allow_rec,
            allow_full_yaw=allow_rec,
            laser_x=self.cfg.laser_x_offset,
            laser_y=self.cfg.laser_y_offset,
            allow_global=False,
        )
        if res.get("ok") and res.get("accept"):
            bx, by, byaw = float(res["best_x"]), float(res["best_y"]), float(res["best_yaw"])
            tier = int(res.get("tier", 1))
            if tier == 1 and moving:
                alpha = 0.85 if float(res["best_err"]) < 0.055 else 0.50
                nx = cur_x + alpha * (bx - cur_x)
                ny = cur_y + alpha * (by - cur_y)
                nyaw = _wrap_angle(cur_yaw + alpha * _wrap_angle(byaw - cur_yaw))
            else:
                nx, ny, nyaw = bx, by, byaw
            new_tyaw = _wrap_angle(nyaw - self.plant.odom_th)
            ct, st = math.cos(new_tyaw), math.sin(new_tyaw)
            new_tx = nx - (ct * self.plant.odom_x - st * self.plant.odom_y)
            new_ty = ny - (st * self.plant.odom_x + ct * self.plant.odom_y)
            self.drv.tf_map_odom = [new_tx, new_ty, new_tyaw]
            self.esp.set_tf(new_tx, new_ty, new_tyaw)
            self.drv.amcl_pose = [nx, ny, nyaw]
            if tier >= 2:
                self.drv._last_reseed_ts = self.plant.t_s
            self.loc_fixes.append({
                "t": round(self.plant.t_s, 1),
                "tier": tier,
                "dpos": res["dpos"],
                "dyaw_deg": res["dyaw_deg"],
                "err": res["best_err"],
            })

        if save_env and res.get("ok") and abs(self.plant.vth) < 0.12:
            ux, uy, uyaw = self.drv.amcl_pose
            uerr = float(res.get("best_err", 9.9) if res.get("accept") else res.get("cur_err", 9.9))
            if uerr < 0.085:
                self.drv._update_live_env_from_scan(self.world.smap, ranges, ux, uy, uyaw, force_save=True)

        bumper_pts = [(mx, my) for _, mx, my in self.drv._bumper_hits + self.drv._confirmed_obstacles]
        ax, ay, ath = self.drv.amcl_pose
        self.planner.update_from_scan(ranges, ax, ay, ath, self.cfg.laser_x_offset, self.cfg.laser_y_offset, bumper_pts)
        return True

    def _legacy_path_blocked(self, pts: list, lookahead_m: float = 1.65) -> tuple:
        """Reproduces alpha.68 _path_blocked_by_scan (wall_ignore_m=0.13, symmetric corridor=0.15)."""
        if not pts or len(pts) < 2:
            return (False, 0.0, 0)
        rx, ry, rth = self.drv.amcl_pose
        dmap = self.world.smap_dmap
        ox, oy, res = self.world.ox, self.world.oy, self.world.res
        sh, sw = self.world.h, self.world.w
        ca_s, sa_s = math.cos(rth), math.sin(rth)
        tx_s = rx + ca_s * self.cfg.laser_x_offset - sa_s * self.cfg.laser_y_offset
        ty_s = ry + sa_s * self.cfg.laser_x_offset + ca_s * self.cfg.laser_y_offset
        wall_ignore_m = 0.13 if self.drv.motion_profile == "edge" else 0.16
        hits = []
        for deg, r in enumerate(self.drv.last_ranges):
            if not (0.16 <= r <= 2.20):
                continue
            ang = rth + math.radians(deg)
            hx = tx_s + r * math.cos(ang)
            hy = ty_s + r * math.sin(ang)
            col = int(round((hx - ox) / res))
            row = int(round((sh - 1) - (hy - oy) / res))
            if 0 <= row < sh and 0 <= col < sw and float(dmap[row, col]) < wall_ignore_m:
                continue
            hits.append((hx, hy))
        if not hits:
            return (False, 0.0, 0)

        # Closest projection + samples
        best_i, best_d2, best_proj = 0, 1e9, (pts[0][0], pts[0][1])
        for i in range(len(pts) - 1):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            vx, vy = bx - ax, by - ay
            l2 = vx * vx + vy * vy
            t = 0.0 if l2 < 1e-9 else _clamp(((rx - ax) * vx + (ry - ay) * vy) / l2, 0.0, 1.0)
            px, py = ax + t * vx, ay + t * vy
            d2 = (rx - px) ** 2 + (ry - py) ** 2
            if d2 < best_d2:
                best_d2, best_i, best_proj = d2, i, (px, py)
        rem_poly = [best_proj] + list(pts[best_i + 1 :])
        cum_s = [0.0]
        for (ax, ay), (bx, by) in zip(rem_poly[:-1], rem_poly[1:]):
            cum_s.append(cum_s[-1] + math.hypot(bx - ax, by - ay))
        s_end = min(lookahead_m, cum_s[-1] - 0.10)
        if s_end < 0.20:
            return (False, 0.0, 0)
        samples = []
        for idx_s, ((ax, ay), (bx, by)) in enumerate(zip(rem_poly[:-1], rem_poly[1:])):
            sa, sb = cum_s[idx_s], cum_s[idx_s + 1]
            sl = sb - sa
            if sl < 1e-6 or sb < 0.20 or sa > s_end:
                continue
            nsub = max(1, int(math.ceil(sl / 0.10)))
            for k in range(nsub + 1):
                u = k / float(nsub)
                sv = sa + u * sl
                if 0.20 <= sv <= s_end:
                    samples.append((ax + u * (bx - ax), ay + u * (by - ay), sv))
        if not samples:
            return (False, 0.0, 0)
        corr = 0.150 if self.drv.motion_profile == "edge" else (0.165 if self.drv.motion_profile == "clean" else 0.180)
        corr2 = corr * corr
        hc, ms, dcc = 0, 1e9, False
        for hx, hy in hits:
            d2m, sm = 1e9, 1e9
            for sx, sy, sv in samples:
                d2 = (hx - sx) ** 2 + (hy - sy) ** 2
                if d2 < d2m:
                    d2m, sm = d2, sv
            if d2m <= corr2:
                hc += 1
                ms = min(ms, sm)
                if d2m <= 0.12 * 0.12 and sm <= 0.85:
                    dcc = True
        if hc >= 4 or (dcc and hc >= 2):
            return (True, ms, hc)
        return (False, 0.0, 0)

    def _check_blocked(self, pts: list, lookahead_m: float) -> tuple:
        if self.cfg.driver_legacy_proactive:
            return self._legacy_path_blocked(pts, lookahead_m=lookahead_m)
        return self.drv._path_blocked_by_scan(pts, lookahead_m=lookahead_m)

    def _build_initial_path(self, ls_xy: tuple, goal_xy: tuple, via_points: list = None) -> list:
        """Calls real NeatoDriver._build_stripe_line_path (or Nav2CostmapPlanner if rejected)."""
        if ls_xy is not None:
            self._sync_driver_odom()
            if self.cfg.driver_legacy_proactive:
                pts = self.drv._build_stripe_line_path(ls_xy, goal_xy, via_points=via_points) if via_points else self.drv._build_stripe_line_path(ls_xy, goal_xy)
                if pts and self._legacy_path_blocked(pts, lookahead_m=1.65)[0]:
                    pts = []
            else:
                pts = self.drv._build_stripe_line_path(ls_xy, goal_xy, via_points=via_points) if via_points else self.drv._build_stripe_line_path(ls_xy, goal_xy)
            if pts:
                return pts
        ax, ay = self.drv.amcl_pose[0], self.drv.amcl_pose[1]
        pts = self.planner.compute_path(ax, ay, goal_xy[0], goal_xy[1])
        return pts if pts else [(ax, ay), goal_xy]

    def _step_and_record(self, vt: float, wt: float, phase: str, zid: str, planned_seg: tuple, active_clean: bool) -> int:
        self.esp.wall_sensor_mm = self.world.read_wall_ir(self.plant.true_x, self.plant.true_y, self.plant.true_th, self.rng)
        bmask, clr = self.plant.step_physics(vt, wt)
        if self.cfg.firmware_version == "alpha91" and bmask in (1, 8):
            self.esp.on_bumper_mask(bmask, self.plant.t_s)
        self._sync_driver_odom()
        self._deliver_scan_and_localize(force=False, save_env=True)

        tx, ty, tth = self.plant.true_x, self.plant.true_y, self.plant.true_th
        ex, ey, eth = self.drv.amcl_pose
        self.pose_errors_m.append(math.hypot(tx - ex, ty - ey))

        dev = _point_to_seg_dist(tx, ty, planned_seg[0], planned_seg[1], planned_seg[2], planned_seg[3])
        self.samples.append((tx, ty, dev * 100.0, phase, zid, round(ex, 4), round(ey, 4)))

        if clr < -0.015:
            far_enough = self._last_col_xy is None or math.hypot(tx - self._last_col_xy[0], ty - self._last_col_xy[1]) > 0.20
            if far_enough or (self.plant.t_s - self._last_col_t) > 3.0:
                self.collisions.append({
                    "t": round(self.plant.t_s, 1),
                    "x": round(tx, 3),
                    "y": round(ty, 3),
                    "yaw_deg": round(math.degrees(tth), 1),
                    "clearance_cm": round(clr * 100.0, 1),
                    "phase": phase,
                    "zone_id": zid,
                })
                self._last_col_xy = (tx, ty)
                self._last_col_t = self.plant.t_s

        flag = 1 if active_clean else 0
        if not self.true_path or math.hypot(tx - self.true_path[-1][0], ty - self.true_path[-1][1]) >= 0.05:
            self.true_path.append([round(tx, 3), round(ty, 3), flag])
        if not self.actual_path or math.hypot(ex - self.actual_path[-1][0], ey - self.actual_path[-1][1]) >= 0.05:
            self.actual_path.append([round(ex, 3), round(ey, 3), flag])
        return bmask

    def rotate_to(self, target_yaw: float, phase: str, zid: str, planned_seg: tuple, active_clean: bool = True):
        self._deliver_scan_and_localize(force=True, save_env=True)  # pre-turn TURN_FIX
        ty = _wrap_angle(float(target_yaw))
        self.plant.vx = 0.0
        for _ in range(160):
            err = _wrap_angle(ty - self.drv.amcl_pose[2])
            if abs(err) < 0.025:
                break
            mag = _clamp(0.95 * abs(err), 0.07, 0.36)
            wt = mag if err >= 0.0 else -mag
            bmask = self._step_and_record(0.0, wt, phase, zid, planned_seg, active_clean)
            if bmask != 0 and (self.plant.t_s - self._last_bump_t) > 1.2:
                self._last_bump_t = self.plant.t_s
                self.bumper_events.append({"t": round(self.plant.t_s, 1), "mask": bmask, "phase": phase, "zone": zid})
                self.move_linear(-0.070, 0.06, phase, zid, planned_seg, active_clean=active_clean)
        self.plant.vx = 0.0
        self.plant.vth = 0.0
        self._deliver_scan_and_localize(force=True, save_env=True)  # post-turn TURN_FIX

    def rotate_rel(self, dyaw: float, phase: str, zid: str, planned_seg: tuple, active_clean: bool = True):
        target = _wrap_angle(self.drv.amcl_pose[2] + float(dyaw))
        self.rotate_to(target, phase, zid, planned_seg, active_clean=active_clean)

    def move_linear(
        self,
        dist_m: float,
        speed_mps: float,
        phase: str,
        zid: str,
        planned_seg: tuple,
        stop_on_ir_falloff: bool = False,
        active_clean: bool = True,
    ):
        if abs(dist_m) < 0.015:
            return
        direction = 1.0 if dist_m >= 0.0 else -1.0
        target = abs(float(dist_m))
        sx, sy = self.plant.odom_x, self.plant.odom_y
        self.plant.vth = 0.0
        for _ in range(140):
            self.esp.wall_sensor_mm = self.world.read_wall_ir(self.plant.true_x, self.plant.true_y, self.plant.true_th, self.rng)
            if stop_on_ir_falloff and dist_m < 0.0 and self.esp.wall_sensor_mm > (self.cfg.ir_zero_mm + self.cfg.ir_max_gap_mm):
                break
            traveled = math.hypot(self.plant.odom_x - sx, self.plant.odom_y - sy)
            rem = target - traveled
            move_tol = 0.006 if (self.cfg.firmware_version == "alpha87" and target <= 0.15) else 0.015
            if rem <= move_tol:
                break
            spd = min(float(speed_mps), max(0.030, 0.45 * rem + 0.020))
            self._step_and_record(direction * spd, 0.0, phase, zid, planned_seg, active_clean)
        self.plant.vx = 0.0
        self.plant.vth = 0.0

    def follow_goal(
        self,
        goal_xy: tuple,
        final_yaw: float,
        has_yaw: bool,
        profile: str,
        phase: str,
        zid: str,
        planned_seg: tuple,
        line_start: tuple = None,
        active_clean: bool = True,
        via_points: list = None,
    ):
        self.drv.motion_profile = profile
        self.esp.motion_profile = profile
        self.esp.prev_edge_gap_m = -1.0
        self.esp.edge_psi_trim = 0.0
        self.esp.edge_graze_cushion_m = 0.0
        self.esp.side_graze_until_s = 0.0
        self.esp.side_graze_count = 0
        self.esp.edge_hold_rem_m = 0.0
        self.esp.rotating_in_place = False

        pts = self._build_initial_path(line_start, goal_xy, via_points=via_points)
        last_scan_seq = self.drv._last_scan_seq
        last_replan_t = self.plant.t_s
        proactive_blk_streak = 0
        consec_coll = 0
        last_evt_xy = (self.drv.amcl_pose[0], self.drv.amcl_pose[1])
        bumper_recoveries = 0

        for _ in range(1200):
            reached, vt, wt = self.esp.compute_path_cmd(pts, final_yaw, has_yaw)
            if reached:
                if has_yaw:
                    self.rotate_to(final_yaw, phase, zid, planned_seg, active_clean=active_clean)
                break

            bmask = self._step_and_record(vt, wt, phase, zid, planned_seg, active_clean)

            if bmask != 0 and self.cfg.firmware_version == "alpha91" and bmask in (1, 8) and self.esp.side_graze_until_s > self.plant.t_s:
                continue
            if bmask != 0 and (self.plant.t_s - self._last_bump_t) > 1.0:
                self._last_bump_t = self.plant.t_s
                bumper_recoveries += 1
                self.bumper_events.append({
                    "t": round(self.plant.t_s, 1),
                    "x": round(self.plant.true_x, 3),
                    "y": round(self.plant.true_y, 3),
                    "mask": bmask,
                    "phase": phase,
                    "zone": zid,
                })
                d_goal = math.hypot(goal_xy[0] - self.drv.amcl_pose[0], goal_xy[1] - self.drv.amcl_pose[1])
                front_vals = [
                    self.drv.last_ranges[d % 360]
                    for d in range(-18, 19)
                    if 0.14 < self.drv.last_ranges[d % 360] < 4.5
                ]
                front_min = min(front_vals) if front_vals else 9.9
                if profile in ("clean", "edge") and not has_yaw and (
                    d_goal < 0.14 or (d_goal < 0.35 and front_min <= (self.cfg.turret_to_front_m + 0.08))
                ):
                    self.move_linear(-0.025, 0.05, phase, zid, planned_seg, active_clean=active_clean)
                    break
                if bumper_recoveries > 5:
                    break

                if math.hypot(self.drv.amcl_pose[0] - last_evt_xy[0], self.drv.amcl_pose[1] - last_evt_xy[1]) < 0.35:
                    consec_coll += 1
                else:
                    consec_coll = 1
                last_evt_xy = (self.drv.amcl_pose[0], self.drv.amcl_pose[1])

                # Switch-specific LIDAR-validated reaction matching NeatoDriver._handle_bumper_tap
                is_front_corner = bool(bmask & 6) and ((bmask & 6) != 6)
                is_pure_side = bmask in (1, 8)
                bl = self.drv._analyze_bumper_lidar(self.drv.last_ranges, bmask)
                front_min = bl["front_min"]
                max_back = bl["max_safe_back_m"]
                self.drv._record_bumper_obstacle(bmask, confirmed=(consec_coll >= 2))
                if (is_front_corner or is_pure_side) and consec_coll <= 2 and front_min > (self.cfg.turret_to_front_m + 0.06):
                    seg_yaw = math.atan2(goal_xy[1] - line_start[1], goal_xy[0] - line_start[0]) if (line_start and math.hypot(goal_xy[0] - line_start[0], goal_xy[1] - line_start[1]) > 0.05) else None
                    rel_yaw = _wrap_angle(self.drv.amcl_pose[2] - seg_yaw) if seg_yaw is not None else 0.0
                    eff_rel_yaw = bl["wall_angle_rad"] if bl["has_wall"] else rel_yaw
                    if is_front_corner:
                        if (bmask & 12) and not (bmask & 3):
                            into_wall = max(0.0, -eff_rel_yaw)
                            dyaw = max(math.radians(6.0), min(math.radians(16.0), into_wall + math.radians(6.0)))
                        else:
                            into_wall = max(0.0, eff_rel_yaw)
                            dyaw = -max(math.radians(6.0), min(math.radians(16.0), into_wall + math.radians(6.0)))
                        if bl["has_wall"] and not bl["protrusion"]:
                            raw_back = 0.040 if into_wall > 0.12 else 0.025
                        else:
                            raw_back = 0.050 if into_wall > 0.12 else 0.035
                        back_m = -min(raw_back, max_back)
                        if abs(back_m) >= 0.010:
                            self.move_linear(back_m, 0.06, phase, zid, planned_seg, active_clean=active_clean)
                    else:
                        side_min = math.radians(5.0 if bl["protrusion"] else 3.0)
                        if bmask == 8:
                            into_wall = max(0.0, -eff_rel_yaw)
                            dyaw = max(side_min, min(math.radians(12.0), into_wall + side_min))
                        else:
                            into_wall = max(0.0, eff_rel_yaw)
                            dyaw = -max(side_min, min(math.radians(12.0), into_wall + side_min))
                        if consec_coll >= 2:
                            back_m = -min(0.025, max_back)
                            if abs(back_m) >= 0.010:
                                self.move_linear(back_m, 0.06, phase, zid, planned_seg, active_clean=active_clean)
                    self.rotate_rel(dyaw, phase, zid, planned_seg, active_clean=active_clean)
                    self._deliver_scan_and_localize(force=True, save_env=True)
                    if is_front_corner:
                        if bl["has_wall"] and not bl["protrusion"]:
                            hold_m = 0.25 if consec_coll == 1 else 0.35
                            lat_mag = 0.025 if consec_coll == 1 else 0.045
                        else:
                            hold_m = 0.35 if consec_coll == 1 else 0.50
                            lat_mag = 0.045 if consec_coll == 1 else 0.075
                    else:
                        hold_m = 0.0
                        lat_mag = 0.0
                    lat_m = (lat_mag if dyaw > 0.0 else -lat_mag) if lat_mag > 0.0 else 0.0
                    pts2 = self.drv._build_stripe_line_path(line_start, goal_xy, hold_offset_m=hold_m, lateral_shift_m=lat_m) if line_start else []
                else:
                    back_m = -min(0.060, max_back)
                    if abs(back_m) >= 0.010:
                        self.move_linear(back_m, 0.06, phase, zid, planned_seg, active_clean=active_clean)
                    self._deliver_scan_and_localize(force=True, save_env=True)
                    ax, ay = self.drv.amcl_pose[0], self.drv.amcl_pose[1]
                    pts2 = self.planner.compute_path(ax, ay, goal_xy[0], goal_xy[1])
                if pts2:
                    pts = pts2
                    last_replan_t = self.plant.t_s
                    proactive_blk_streak = 0
                continue

            # Proactive LIDAR obstacle scan check on new scans (paced to match neato_driver.py ~2.2 Hz)
            d_goal_now = math.hypot(goal_xy[0] - self.drv.amcl_pose[0], goal_xy[1] - self.drv.amcl_pose[1])
            if (
                self.drv._last_scan_seq > last_scan_seq
                and (self.plant.t_s - self._last_proactive_t) >= 0.45
                and (self.plant.t_s - last_replan_t) > 2.5
                and d_goal_now > 0.28
            ):
                last_scan_seq = self.drv._last_scan_seq
                self._last_proactive_t = self.plant.t_s
                look = 1.65 if self.cfg.driver_legacy_proactive else (1.35 if profile == "edge" else 1.65)
                blocked, blk_d, n_hits = self._check_blocked(pts, lookahead_m=look)
                if blocked:
                    proactive_blk_streak += 1
                else:
                    proactive_blk_streak = 0
                trigger = blocked and (
                    self.cfg.driver_legacy_proactive
                    or proactive_blk_streak >= 2
                    or (blk_d <= 0.65 and n_hits >= 5)
                )
                if trigger:
                    ax, ay = self.drv.amcl_pose[0], self.drv.amcl_pose[1]
                    pts2 = self.planner.compute_path(ax, ay, goal_xy[0], goal_xy[1])
                    if pts2:
                        pts2_clear = not self._check_blocked(pts2, lookahead_m=1.1)[0]
                        if self.cfg.driver_legacy_proactive:
                            accept = pts2_clear or any(
                                self.drv._point_to_polyline_dist(px, py, pts) >= 0.08 for px, py in pts2[:8]
                            )
                        else:
                            accept = pts2_clear or (
                                profile != "edge"
                                and any(self.drv._point_to_polyline_dist(px, py, pts) >= 0.08 for px, py in pts2[:8])
                            )
                        if accept:
                            self.proactive_replans.append({
                                "t": round(self.plant.t_s, 1),
                                "x": round(self.plant.true_x, 3),
                                "y": round(self.plant.true_y, 3),
                                "blk_d": round(blk_d, 2),
                                "n_hits": n_hits,
                                "phase": phase,
                                "zone": zid,
                            })
                            pts = pts2
                            last_replan_t = self.plant.t_s
                            proactive_blk_streak = 0
                            continue
                    if d_goal_now < 1.15 and profile in ("clean", "edge"):
                        break

        self.plant.vx = 0.0
        self.plant.vth = 0.0

    def transit_to(self, goal_xy: tuple, zid: str):
        ax, ay = self.drv.amcl_pose[0], self.drv.amcl_pose[1]
        if math.hypot(goal_xy[0] - ax, goal_xy[1] - ay) < 0.08:
            return
        self.follow_goal(goal_xy, 0.0, False, "transit", "transit", zid, (ax, ay, goal_xy[0], goal_xy[1]), line_start=None, active_clean=False)

    def run_mission(self, zones: list, start_xy: tuple = (0.25, 0.0), start_yaw: float = 0.0) -> dict:
        meta = {"resolution": self.world.res, "origin": [self.world.ox, self.world.oy, 0.0]}
        initial_plan = plan_coverage(
            zones,
            meta,
            map_pgm=self.world.map_pgm,
            keepout_pgm=self.world.keepout_pgm,
            start_xy=start_xy,
        )
        self.set_start_pose(start_xy[0], start_xy[1], start_yaw)

        zone_plans = initial_plan.get("zone_plans") or []
        for idx, zp in enumerate(zone_plans):
            zid = str(zp.get("zone_id") or "")
            zdef = [z for z in zones if z.get("id") == zid]
            edge_loops = []
            if zp.get("edge_waypoints"):
                edge_loops.append(zp["edge_waypoints"])
            for fl in zp.get("furniture_edge_waypoints") or []:
                if fl:
                    edge_loops.append(fl)

            for ring in edge_loops:
                w0 = ring[0]
                self.transit_to((float(w0["x"]), float(w0["y"])), zid)
                ei = 0
                while ei < len(ring):
                    ewp = ring[ei]
                    act = str(ewp.get("action") or "drive")
                    ph = str(ewp.get("phase") or "edge")
                    wx, wy, wyaw = float(ewp["x"]), float(ewp["y"]), float(ewp["yaw"])
                    prev_wp = ring[ei - 1] if ei > 0 else w0
                    seg = (float(prev_wp["x"]), float(prev_wp["y"]), wx, wy)
                    if act == "rotate":
                        self.rotate_to(wyaw, ph, zid, (wx, wy, wx, wy), active_clean=True)
                        ei += 1
                    elif act == "reverse":
                        d_m = -abs(float(ewp.get("dist_m", 0.10)))
                        self.move_linear(
                            d_m,
                            0.06,
                            ph,
                            zid,
                            seg,
                            stop_on_ir_falloff=bool(ewp.get("stop_on_ir_falloff", False)),
                            active_clean=True,
                        )
                        ei += 1
                    else:
                        via_pts = None
                        target_idx = ei
                        if ph == "edge_reengage":
                            j = ei
                            while j < len(ring) and ring[j].get("phase") == "edge_reengage" and ring[j].get("action", "drive") == "drive":
                                j += 1
                            if j < len(ring) and ring[j].get("phase") == "edge" and ring[j].get("action", "drive") == "drive":
                                target_idx = j
                                via_pts = [(float(w["x"]), float(w["y"])) for w in ring[ei:j]]
                            elif j - 1 > ei:
                                target_idx = j - 1
                                via_pts = [(float(w["x"]), float(w["y"])) for w in ring[ei:target_idx]]
                        target_wp = ring[target_idx]
                        twx, twy, twyaw = float(target_wp["x"]), float(target_wp["y"]), float(target_wp["yaw"])
                        tph = str(target_wp.get("phase") or ph)
                        tseg = (float(prev_wp["x"]), float(prev_wp["y"]), twx, twy)
                        if ei == 0:
                            line_s = None
                        elif prev_wp.get("action") in ("rotate", "reverse"):
                            seg_d = max(0.35, math.hypot(twx - float(prev_wp["x"]), twy - float(prev_wp["y"])))
                            line_s = (twx - seg_d * math.cos(twyaw), twy - seg_d * math.sin(twyaw))
                        else:
                            line_s = (float(prev_wp["x"]), float(prev_wp["y"]))
                        self.follow_goal(
                            (twx, twy),
                            twyaw,
                            False,
                            "edge",
                            tph,
                            zid,
                            tseg,
                            line_start=line_s,
                            active_clean=True,
                            via_points=via_pts,
                        )
                        ei = target_idx + 1

            # Replan stripes with live furniture map if passive remapper created map_live_plan.pgm
            if zdef and os.path.exists(self.live_env_pgm):
                self._sync_driver_odom()
                replan = plan_coverage(
                    zdef,
                    meta,
                    map_pgm=self.world.map_pgm,
                    keepout_pgm=self.world.keepout_pgm,
                    start_xy=(self.drv.amcl_pose[0], self.drv.amcl_pose[1]),
                    live_env_pgm=self.live_env_pgm,
                )
                if replan.get("zone_plans"):
                    zp["stripe_waypoints"] = replan["zone_plans"][0].get("stripe_waypoints") or zp.get("stripe_waypoints")

            stripes = zp.get("stripe_waypoints") or []
            if stripes:
                sw0 = stripes[0]
                self.transit_to((float(sw0["x"]), float(sw0["y"])), zid)
                prev_xy = (float(sw0["x"]), float(sw0["y"]))
                for si, sw in enumerate(stripes[1:], 1):
                    act = str(sw.get("action") or "drive")
                    if act == "rotate":
                        self.rotate_to(float(sw["yaw"]), str(sw.get("phase") or "stripe_turn"), zid, (prev_xy[0], prev_xy[1], prev_xy[0], prev_xy[1]), active_clean=True)
                        continue
                    wx, wy, wyaw = float(sw["x"]), float(sw["y"]), float(sw["yaw"])
                    prev_act = str(stripes[si - 1].get("action") or "drive")
                    line_s = None if (si <= 1 or prev_act == "rotate" or math.hypot(wx - prev_xy[0], wy - prev_xy[1]) < 0.25) else prev_xy
                    self.follow_goal((wx, wy), wyaw, False, "clean", "stripe", zid, (prev_xy[0], prev_xy[1], wx, wy), line_start=line_s, active_clean=True)
                    prev_xy = (wx, wy)

        devs = sorted(s[2] for s in self.samples)
        n = len(devs)

        def _pct(p: float) -> float:
            if not devs:
                return 0.0
            i = (n - 1) * (p / 100.0)
            lo = int(math.floor(i))
            hi = min(n - 1, lo + 1)
            f = i - lo
            return devs[lo] * (1.0 - f) + devs[hi] * f

        pose_errs = sorted(self.pose_errors_m)
        return {
            "version": f"virtual-{self.cfg.firmware_version}",
            "summary": {
                "dur_s": round(self.plant.t_s, 1),
                "dist_m": round(self.plant.dist_m, 2),
                "sample_count": n,
                "collisions": len(self.collisions),
                "bumper_count": len(self.bumper_events),
                "proactive_replan_count": len(self.proactive_replans),
                "loc_fix_count": len(self.loc_fixes),
                "live_env_version": self.drv._live_env_version,
                "live_env_added_cells": self.drv._live_env_added_cells,
                "mean_cm": round(sum(devs) / n, 1) if n else 0.0,
                "p50_cm": round(_pct(50), 1) if n else 0.0,
                "p90_cm": round(_pct(90), 1) if n else 0.0,
                "max_cm": round(devs[-1], 1) if n else 0.0,
                "le5_pct": round(100.0 * sum(1 for v in devs if v <= 5.0) / n, 1) if n else 0.0,
                "le10_pct": round(100.0 * sum(1 for v in devs if v <= 10.0) / n, 1) if n else 0.0,
                "pose_err_mean_cm": round(100.0 * sum(pose_errs) / len(pose_errs), 1) if pose_errs else 0.0,
                "pose_err_max_cm": round(100.0 * pose_errs[-1], 1) if pose_errs else 0.0,
            },
            "proactive_replans": self.proactive_replans,
            "bumper_events": self.bumper_events,
            "collisions": self.collisions,
            "loc_fixes": self.loc_fixes,
            "true_path": self.true_path,
            # Expose true physical trajectory under mission.actual_path so eval_path_deviation renders it directly
            "mission": {
                "state": "completed",
                "actual_path": self.true_path,
                "est_path": self.actual_path,
            },
            "preview": initial_plan,
        }


def simulate_virtual_mission(
    zones: list,
    map_pgm: str,
    meta: dict,
    keepout_pgm: str = "",
    cfg: SimConfig = None,
    start_xy: tuple = (0.25, 0.0),
    start_yaw: float = 0.0,
) -> dict:
    """High-level entry point: run full SITL virtual mission and clean up temp overlay files."""
    cfg = cfg or SimConfig()
    world = WorldModel(map_pgm, meta, keepout_pgm=keepout_pgm, cfg=cfg)
    harness = VirtualSlugoHarness(world, cfg)
    try:
        return harness.run_mission(zones, start_xy=start_xy, start_yaw=start_yaw)
    finally:
        harness.cleanup()


def _load_yaml_meta(yaml_path: str) -> dict:
    meta = {"resolution": 0.05, "origin": [-1.05, -1.05, 0.0]}
    if not yaml_path or not os.path.exists(yaml_path):
        return meta
    with open(yaml_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s.startswith("resolution:"):
                meta["resolution"] = float(s.split(":", 1)[1].strip())
            elif s.startswith("origin:"):
                vals = s.split(":", 1)[1].strip().strip("[]").split(",")
                meta["origin"] = [float(v) for v in vals[:3]]
    return meta


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Virtual Slugo SITL Simulator")
    ap.add_argument("--map", required=True, help="Path to static map.pgm")
    ap.add_argument("--yaml", default="", help="Path to map.yaml")
    ap.add_argument("--keepout", default="", help="Optional keepout_mask.pgm")
    ap.add_argument("--zones-json", required=True, help="Path to cleaning_zones JSON")
    ap.add_argument("--zones", default="entryway", help="Comma-separated zone IDs")
    ap.add_argument("--fw", default="alpha91", choices=["alpha68", "alpha69", "alpha71", "alpha80", "alpha83", "alpha86", "alpha87", "alpha88", "alpha90", "alpha91"])
    ap.add_argument("--legacy-proactive", action="store_true")
    ap.add_argument("--door-offset", action="store_true", help="Add Entryway recessed front-door baseboard rect")
    ap.add_argument("--tree", action="store_true", help="Add unmapped round Christmas tree stand in Living Room")
    ap.add_argument("--start-x", type=float, default=0.25)
    ap.add_argument("--start-y", type=float, default=0.0)
    ap.add_argument("--out", required=True, help="Output JSON state path")
    args = ap.parse_args()

    meta = _load_yaml_meta(args.yaml)
    z_raw = json.load(open(args.zones_json, "r", encoding="utf-8"))
    all_z = z_raw if isinstance(z_raw, list) else (z_raw.get("cleaning_zones") or z_raw.get("zones") or [])
    wanted = [z.strip() for z in args.zones.split(",") if z.strip()]
    zones = [next(z for z in all_z if z.get("id") == wid) for wid in wanted]

    extra_rects = ()
    if args.door_offset:
        # Entryway front door trim/threshold protruding to y=-0.23 where map occ starts at y=-0.35
        extra_rects = ((0.40, -0.35, 1.18, -0.23, "entryway_front_door"),)
    extra_circles = ()
    if args.tree:
        # Unmapped round Christmas tree stand 2.2m down Living Room long wall (0.30, 18.7 -> 14.05)
        extra_circles = ((0.30, 16.50, 0.22, "christmas_tree_stand"),)

    cfg = SimConfig(
        firmware_version=args.fw,
        driver_legacy_proactive=args.legacy_proactive,
        extra_rects=extra_rects,
        extra_circles=extra_circles,
    )
    res = simulate_virtual_mission(
        zones,
        args.map,
        meta,
        keepout_pgm=args.keepout,
        cfg=cfg,
        start_xy=(args.start_x, args.start_y),
        start_yaw=0.0,
    )
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f)
    print(json.dumps(res["summary"], indent=2))
    print("proactive_replans:", res["proactive_replans"])
    print("bumper_events:", res["bumper_events"][:10])


if __name__ == "__main__":
    main()
