# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node

from launch_geom import laser_tf_args


def generate_launch_description():
    return LaunchDescription([
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="base_to_laser_tf",
            arguments=laser_tf_args(),
            output="screen",
        ),
        ExecuteProcess(cmd=["python3", "/app/neato_driver.py", "--mode", "mapping"], output="screen"),
    ])
