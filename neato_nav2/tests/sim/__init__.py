# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""High-fidelity Software-in-the-Loop (SITL) simulator for Slugo Nav2 + Neato firmware."""

from .config import DummyLogger, SimConfig, ensure_ros_stubs, load_yaml_meta
from .costmap_sim import Nav2CostmapPlanner
from .esp_sim import VirtualEspController
from .harness import VirtualSlugoHarness, main, simulate_virtual_mission
from .world_model import VirtualRobotPlant, WorldModel

__all__ = [
    "DummyLogger",
    "Nav2CostmapPlanner",
    "SimConfig",
    "VirtualEspController",
    "VirtualRobotPlant",
    "VirtualSlugoHarness",
    "WorldModel",
    "ensure_ros_stubs",
    "load_yaml_meta",
    "main",
    "simulate_virtual_mission",
]
