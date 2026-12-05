# Third-Party Notices & Attributions

This repository builds upon upstream open-source projects and includes runtime dependencies inside the `neato_nav2` Home Assistant OS add-on container.

## Upstream Foundation

- **fang of vacuula** (`https://github.com/vacuula/fang`, formerly `philip2809/neato-brainslug`)
  - License: MIT License
  - Copyright (c) 2025 Philip Magyar
  - Provides the ESPHome Neato UART integration, hardware documentation, and base `config/` packages (`config/comp/gen3.yaml`, `config/boards/*`, `config/comp/ha.yaml`, `config/comp/webserver.yaml`).
- Upstream acknowledgements preserved from `vacuula/fang`:
  - TU Darmstadt Secure Mobile Networking Lab (SEEMOO) Neato security & serial protocol research
  - `jeroenterheerdt/neato-serial`
  - `RobertSundling/neato-botvac`

## Home Assistant Add-on Container Runtime Dependencies (`neato_nav2/Dockerfile`)

The `neato_nav2` Docker image installs unmodified OS/ROS 2 distribution packages from upstream APT repositories (`ros:jazzy-ros-base` / Ubuntu):

- **ROS 2 Jazzy & Nav2 (`ros-jazzy-navigation2`, `ros-jazzy-nav2-bringup`, `ros-jazzy-tf2-ros`)** — Apache-2.0 License
- **Eclipse Cyclone DDS (`ros-jazzy-rmw-cyclonedds-cpp`)** — Eclipse Public License v2.0 / Eclipse Distribution License v1.0
- **aiohttp (`python3-aiohttp`)** — Apache-2.0 License
- **Eclipse Paho MQTT Python client (`python3-paho-mqtt`)** — Eclipse Public License v2.0 / Eclipse Distribution License v1.0
- **NumPy (`python3-numpy`)** — BSD-3-Clause License
- **Pillow (`python3-pil`)** — MIT-CMU License
- **jq** — MIT License
