# Third-Party Notices & Attributions

This repository ships standalone source code and builds a Home Assistant OS add-on container (`neato_nav2/Dockerfile`) using upstream open-source runtime packages.

## Historical Inspiration

- Earlier iterations of this repository were inspired by **`vacuula/fang`** (`https://github.com/vacuula/fang`, formerly `philip2809/neato-brainslug`, MIT License, Copyright (c) 2025 Philip Magyar). No upstream `fang` source files or ESPHome base packages are bundled in this repository; optional `bridge_switch_entity` coexistence remains supported at runtime.

## Home Assistant Add-on Container Runtime Dependencies (`neato_nav2/Dockerfile`)

The `neato_nav2` Docker image installs unmodified OS/ROS 2 distribution packages from upstream APT repositories (`ros:jazzy-ros-base` / Ubuntu):

- **ROS 2 Jazzy & Nav2 (`ros-jazzy-navigation2`, `ros-jazzy-nav2-bringup`, `ros-jazzy-tf2-ros`)** — Apache-2.0 License
- **Eclipse Cyclone DDS (`ros-jazzy-rmw-cyclonedds-cpp`)** — Eclipse Public License v2.0 / Eclipse Distribution License v1.0
- **aiohttp (`python3-aiohttp`)** — Apache-2.0 License
- **Eclipse Paho MQTT Python client (`python3-paho-mqtt`)** — Eclipse Public License v2.0 / Eclipse Distribution License v1.0
- **NumPy (`python3-numpy`)** — BSD-3-Clause License
- **Pillow (`python3-pil`)** — MIT-CMU License
- **jq** — MIT License
