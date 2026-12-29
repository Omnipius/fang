# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Shared configuration, math helpers, and logger stub for the virtual Slugo simulator."""

from dataclasses import dataclass
import math
import os
import sys

TESTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
APP_DIR = os.path.abspath(os.path.join(TESTS_DIR, "..", "app"))


def ensure_ros_stubs():
    """Ensure app/ and tests/ are on sys.path and install ROS 2 stubs when needed."""
    if TESTS_DIR not in sys.path:
        sys.path.insert(0, TESTS_DIR)
    if APP_DIR not in sys.path:
        sys.path.insert(0, APP_DIR)
    if "rclpy" in sys.modules:
        return
    try:
        import rclpy  # noqa: F401
        return
    except ImportError:
        pass
    from ros_stubs import install_ros_stubs
    install_ros_stubs()


def clamp(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def point_to_seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = clamp(((px - ax) * vx + (py - ay) * vy) / l2, 0.0, 1.0)
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _parse_yaml_line(meta: dict, line: str):
    s = line.strip()
    if s.startswith("resolution:"):
        meta["resolution"] = float(s.split(":", 1)[1].strip())
    elif s.startswith("origin:"):
        vals = s.split(":", 1)[1].strip().strip("[]").split(",")
        meta["origin"] = [float(v) for v in vals[:3]]


def load_yaml_meta(yaml_path: str) -> dict:
    meta = {"resolution": 0.05, "origin": [-1.05, -1.05, 0.0]}
    if not yaml_path or not os.path.exists(yaml_path):
        return meta
    with open(yaml_path, "r", encoding="utf-8") as f:
        for line in f:
            _parse_yaml_line(meta, line)
    return meta


class DummyLogger:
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

    firmware_version: str = "alpha91"
    driver_legacy_proactive: bool = False
    save_live_env: bool = True
    enable_heading_lock: bool = False
    enable_arc_guard: bool = False

    # Unmapped physical world perturbations:
    # extra_circles: ((cx, cy, r_m, label), ...) - visible to LIDAR + IR + bumper
    # extra_rects: ((x0, y0, x1, y1, label), ...) - visible to LIDAR + IR + bumper
    # low_obstacles: ((cx, cy, r_m, label), ...) - invisible to LIDAR, triggers bumper only
    extra_circles: tuple = ()
    extra_rects: tuple = ()
    low_obstacles: tuple = ()
