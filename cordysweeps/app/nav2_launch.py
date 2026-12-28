# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
import os
import sys

_APP_DIR = os.path.dirname(os.path.abspath(__file__))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node

from launch_geom import laser_tf_args, publish_laser_tf_enabled, use_nav2_controller, write_runtime_nav2_params
from web.paths import app_script_path


def build_nav2_launch_description(driver_cmd: list) -> LaunchDescription:
    params = write_runtime_nav2_params(app_script_path("nav2_params.yaml"))
    enable_ctrl = use_nav2_controller()
    managed_nodes = [
        "map_server",
        "lidar_map_server",
        "filter_mask_server",
        "costmap_filter_info_server",
        "amcl",
        "planner_server",
    ]
    nodes = []
    if publish_laser_tf_enabled():
        nodes.append(
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="base_to_laser_tf",
                arguments=laser_tf_args(),
                output="screen",
            )
        )
    nodes.extend([
        Node(package="nav2_map_server", executable="map_server", name="map_server", parameters=[params], output="screen"),
        Node(package="nav2_map_server", executable="map_server", name="lidar_map_server", parameters=[params], output="screen"),
        Node(package="nav2_map_server", executable="map_server", name="filter_mask_server", parameters=[params], output="screen"),
        Node(package="nav2_map_server", executable="costmap_filter_info_server", name="costmap_filter_info_server", parameters=[params], output="screen"),
        Node(package="nav2_amcl", executable="amcl", name="amcl", parameters=[params], output="screen"),
        Node(package="nav2_planner", executable="planner_server", name="planner_server", parameters=[params], output="screen"),
    ])
    if enable_ctrl:
        managed_nodes.append("controller_server")
        nodes.append(Node(package="nav2_controller", executable="controller_server", name="controller_server", parameters=[params], output="screen"))
    nodes.extend([
        Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name="lifecycle_manager",
            parameters=[{"use_sim_time": False, "autostart": True, "node_names": managed_nodes}],
            output="screen",
        ),
        ExecuteProcess(cmd=driver_cmd, output="screen"),
    ])
    return LaunchDescription(nodes)


def generate_launch_description():
    return build_nav2_launch_description([sys.executable, app_script_path("cordysweeps_driver.py")])
