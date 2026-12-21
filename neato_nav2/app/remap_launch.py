# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node


def generate_launch_description():
    params = "/app/nav2_params.yaml"
    managed_nodes = [
        "map_server",
        "lidar_map_server",
        "filter_mask_server",
        "costmap_filter_info_server",
        "amcl",
        "planner_server",
    ]

    return LaunchDescription([
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="base_to_laser_tf",
            arguments=["--x", "-0.0929", "--y", "-0.0007", "--z", "0.08",
                       "--yaw", "0", "--pitch", "0", "--roll", "0",
                       "--frame-id", "base_link", "--child-frame-id", "base_laser"],
            output="screen",
        ),
        Node(package="nav2_map_server", executable="map_server", name="map_server", parameters=[params], output="screen"),
        Node(package="nav2_map_server", executable="map_server", name="lidar_map_server", parameters=[params], output="screen"),
        Node(package="nav2_map_server", executable="map_server", name="filter_mask_server", parameters=[params], output="screen"),
        Node(package="nav2_map_server", executable="costmap_filter_info_server", name="costmap_filter_info_server", parameters=[params], output="screen"),
        Node(package="nav2_amcl", executable="amcl", name="amcl", parameters=[params], output="screen"),
        Node(package="nav2_planner", executable="planner_server", name="planner_server", parameters=[params], output="screen"),
        Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name="lifecycle_manager",
            parameters=[{"use_sim_time": False, "autostart": True, "node_names": managed_nodes}],
            output="screen",
        ),
        # Isolated SLAM TF/map graph so slam_toolbox builds a fresh 2 cm map without fighting AMCL TF.
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="slam_base_to_laser_tf",
            arguments=["--x", "-0.0929", "--y", "-0.0007", "--z", "0.08",
                       "--yaw", "0", "--pitch", "0", "--roll", "0",
                       "--frame-id", "base_link", "--child-frame-id", "base_laser"],
            remappings=[("/tf_static", "/slam_tf_static")],
            output="screen",
        ),
        Node(
            package="slam_toolbox",
            executable="async_slam_toolbox_node",
            name="slam_toolbox",
            parameters=["/app/slam_params.yaml", {"use_sim_time": False}],
            remappings=[
                ("/map", "/slam_map"),
                ("/map_metadata", "/slam_map_metadata"),
                ("/tf", "/slam_tf"),
                ("/tf_static", "/slam_tf_static"),
            ],
            output="screen",
        ),
        Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name="lifecycle_manager_mapping",
            parameters=[{
                "use_sim_time": False,
                "autostart": True,
                "bond_timeout": 0.0,
                "node_names": ["slam_toolbox"],
            }],
            output="screen",
        ),
        ExecuteProcess(cmd=["python3", "/app/neato_driver.py", "--mode", "nav", "--parallel-slam"], output="screen"),
    ])
