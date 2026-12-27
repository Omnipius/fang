# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
import sys

from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node

from launch_geom import laser_tf_args
from web.paths import app_script_path


def generate_launch_description():
    return LaunchDescription([
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="base_to_laser_tf",
            arguments=laser_tf_args(),
            output="screen",
        ),
        ExecuteProcess(cmd=[sys.executable, app_script_path("neato_driver.py"), "--mode", "mapping"], output="screen"),
    ])
