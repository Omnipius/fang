# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""ROS 2 launch description for parallel Chamfer-locked 2 cm remapping."""

import os
import sys

_APP_DIR = os.path.dirname(os.path.abspath(__file__))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from nav2_launch import build_nav2_launch_description
from web.paths import app_script_path


def generate_launch_description():
    # Cardinal-aligned 2 cm mapping runs onboard via Chamfer-locked Remap2cmBuilder (--parallel-slam).
    return build_nav2_launch_description([sys.executable, app_script_path("cordysweeps_driver.py"), "--mode", "nav", "--parallel-slam"])
