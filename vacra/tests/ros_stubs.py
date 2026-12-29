# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Idempotent ROS 2 / Nav2 / optional dependency stubs for offline unit tests."""

import importlib.util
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


class _StubDataMsg:
    def __init__(self, data=None):
        self.data = data


class _StubTrigger:
    Request = object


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
    ("sensor_msgs.msg", ("LaserScan", "PointCloud2", "PointField", "Imu"), object),
    ("std_msgs.msg", ("String",), object),
    ("std_msgs.msg", ("Bool", "Float32", "Int32"), _StubDataMsg),
    ("std_srvs.srv", ("Trigger",), _StubTrigger),
    ("tf2_ros", ("Buffer", "TransformBroadcaster", "TransformListener"), object),
)


def _stub_pkg_group(root_pkg: str, mods: tuple):
    if root_pkg not in sys.modules and importlib.util.find_spec(root_pkg) is not None:
        return
    for mod_name in mods:
        sys.modules.setdefault(mod_name, types.ModuleType(mod_name))


def _ensure_aiohttp_attr():
    aiohttp_mod = sys.modules.get("aiohttp")
    if aiohttp_mod is None or "aiohttp.web" not in sys.modules:
        return
    if not hasattr(aiohttp_mod, "web"):
        aiohttp_mod.web = sys.modules["aiohttp.web"]


def _ensure_paho_attr():
    paho_cli = sys.modules.get("paho.mqtt.client")
    if paho_cli is not None and not hasattr(paho_cli, "Client"):
        paho_cli.Client = object


def _install_optional_stubs():
    for root_pkg, mods in (("aiohttp", ("aiohttp", "aiohttp.web")), ("yaml", ("yaml",)), ("paho", ("paho", "paho.mqtt", "paho.mqtt.client"))):
        _stub_pkg_group(root_pkg, mods)
    _ensure_aiohttp_attr()
    _ensure_paho_attr()


def _set_missing_attrs(mod, attrs, value):
    for attr in attrs:
        if not hasattr(mod, attr):
            setattr(mod, attr, value)


def _bind_module_attrs():
    for mod_name, attrs, value in _ATTR_BINDINGS:
        _set_missing_attrs(sys.modules[mod_name], attrs, value)


def install_ros_stubs():
    """Ensure APP_DIR is on sys.path and install minimal ROS 2/Nav2 stubs idempotently."""
    if APP_DIR not in sys.path:
        sys.path.insert(0, APP_DIR)
    for mod_name in _ROS_MODULES:
        sys.modules.setdefault(mod_name, types.ModuleType(mod_name))
    _bind_module_attrs()
    _install_optional_stubs()
    return sys.modules["action_msgs.msg"].GoalStatus
