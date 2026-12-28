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

from launch_geom import laser_tf_args, publish_laser_tf_enabled
from web.paths import app_script_path


def generate_launch_description():
    actions = []
    if publish_laser_tf_enabled():
        actions.append(
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="base_to_laser_tf",
                arguments=laser_tf_args(),
                output="screen",
            )
        )
    actions.append(ExecuteProcess(cmd=[sys.executable, app_script_path("cordysweeps_driver.py"), "--mode", "mapping"], output="screen"))
    return LaunchDescription(actions)
