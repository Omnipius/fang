# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node


def generate_launch_description():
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
        ExecuteProcess(cmd=["python3", "/app/neato_driver.py", "--mode", "mapping"], output="screen"),
    ])
