# Vac'Ra Home Assistant Add-on

[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](../LICENSE)

This directory packages **Vac'Ra** — a self-contained **ROS 2 Jazzy + Nav2** Home Assistant OS add-on paired with the standalone ESP32 motion controller in [`../firmware/esp32_bridge/vacra_bridge.h`](../firmware/esp32_bridge/vacra_bridge.h) (and generic ROS 2 `/cmd_vel` robots). The add-on preserves `slug: neato_nav2` for seamless in-place Home Assistant upgrades.

See [`DOCS.md`](./DOCS.md) for architecture details, ESPHome setup, custom map instructions, docking calibration, and configuration reference.
