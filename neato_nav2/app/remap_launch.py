# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""ROS 2 launch description for parallel Chamfer-locked 2 cm remapping."""

from nav2_launch import build_nav2_launch_description


def generate_launch_description():
    # Cardinal-aligned 2 cm mapping runs onboard via Chamfer-locked Remap2cmBuilder (--parallel-slam).
    return build_nav2_launch_description(["python3", "/app/neato_driver.py", "--mode", "nav", "--parallel-slam"])
