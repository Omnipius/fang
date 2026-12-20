# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Idempotent ROS 2 / Nav2 / optional dependency stubs for offline unit tests."""

import os
import sys
import types

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))


class _StubNode:
    pass


class _StubGoalStatus:
    STATUS_SUCCEEDED = 4
    STATUS_CANCELED = 5
    STATUS_ABORTED = 6


_ROS_MODULES = (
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
)

_ATTR_BINDINGS = (
    ("rclpy.node", ("Node",), _StubNode),
    ("rclpy.action", ("ActionClient", "ActionServer", "CancelResponse", "GoalResponse"), object),
    ("rclpy.callback_groups", ("ReentrantCallbackGroup",), object),
    ("rclpy.executors", ("MultiThreadedExecutor",), object),
    ("lifecycle_msgs.srv", ("GetState",), object),
    ("action_msgs.msg", ("GoalStatus",), _StubGoalStatus),
    (
        "geometry_msgs.msg",
        ("PoseStamped", "PoseWithCovarianceStamped", "Quaternion", "TransformStamped", "Twist"),
        object,
    ),
    ("nav_msgs.msg", ("OccupancyGrid", "Odometry"), object),
    ("nav2_msgs.action", ("ComputePathToPose", "NavigateToPose"), object),
    ("nav2_msgs.srv", ("ClearEntireCostmap", "LoadMap"), object),
    ("sensor_msgs.msg", ("LaserScan", "PointCloud2", "PointField"), object),
    ("std_msgs.msg", ("String",), object),
    ("std_srvs.srv", ("Trigger",), object),
    ("tf2_ros", ("Buffer", "TransformBroadcaster", "TransformListener"), object),
)


def install_ros_stubs():
    """Ensure APP_DIR is on sys.path and install minimal ROS 2/Nav2 stubs idempotently."""
    if APP_DIR not in sys.path:
        sys.path.insert(0, APP_DIR)
    for mod_name in _ROS_MODULES:
        if mod_name not in sys.modules:
            sys.modules[mod_name] = types.ModuleType(mod_name)
    for mod_name, attrs, value in _ATTR_BINDINGS:
        mod = sys.modules[mod_name]
        for attr in attrs:
            if not hasattr(mod, attr):
                setattr(mod, attr, value)
    for mod_name in ("aiohttp", "aiohttp.web", "yaml", "paho", "paho.mqtt", "paho.mqtt.client"):
        if mod_name not in sys.modules:
            sys.modules[mod_name] = types.ModuleType(mod_name)
    sys.modules["aiohttp"].web = sys.modules["aiohttp.web"]
    if not hasattr(sys.modules["paho.mqtt.client"], "Client"):
        sys.modules["paho.mqtt.client"].Client = object
    return sys.modules["action_msgs.msg"].GoalStatus
