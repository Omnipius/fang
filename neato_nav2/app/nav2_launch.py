# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node


def generate_launch_description():
    params = "/app/nav2_params.yaml"
    loc_nodes = ["map_server", "filter_mask_server", "costmap_filter_info_server", "amcl"]
    nav_nodes = ["controller_server", "planner_server", "behavior_server", "bt_navigator"]

    return LaunchDescription([
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="base_to_laser_tf",
            arguments=["--x", "0", "--y", "0", "--z", "0.08",
                       "--yaw", "0", "--pitch", "0", "--roll", "0",
                       "--frame-id", "base_link", "--child-frame-id", "base_laser"],
            output="screen",
        ),
        Node(package="nav2_map_server", executable="map_server", name="map_server", parameters=[params], output="screen"),
        Node(package="nav2_map_server", executable="map_server", name="filter_mask_server", parameters=[params], output="screen"),
        Node(package="nav2_map_server", executable="costmap_filter_info_server", name="costmap_filter_info_server", parameters=[params], output="screen"),
        Node(package="nav2_amcl", executable="amcl", name="amcl", parameters=[params], output="screen"),
        Node(package="nav2_controller", executable="controller_server", name="controller_server", parameters=[params], output="screen"),
        Node(package="nav2_planner", executable="planner_server", name="planner_server", parameters=[params], output="screen"),
        Node(package="nav2_behaviors", executable="behavior_server", name="behavior_server", parameters=[params], output="screen"),
        Node(package="nav2_bt_navigator", executable="bt_navigator", name="bt_navigator", parameters=[params], output="screen"),
        Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name="lifecycle_manager_localization",
            parameters=[{"use_sim_time": False, "autostart": True, "node_names": loc_nodes}],
            output="screen",
        ),
        Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name="lifecycle_manager_navigation",
            parameters=[{"use_sim_time": False, "autostart": True, "node_names": nav_nodes}],
            output="screen",
        ),
        ExecuteProcess(cmd=["python3", "/app/neato_driver.py"], output="screen"),
        ExecuteProcess(cmd=["python3", "/app/web_status.py"], output="screen"),
    ])
