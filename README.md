# OpenVac Nav2

[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)

Local-first **ROS 2 Jazzy + Nav2** autonomous navigation, room-by-room coverage cleaning, Keep-Out / Brush-Off zones, Quiet Auto-Map, and LIDAR-assisted docking for **Neato vacuums** (via our standalone ESP32 TCP:9100 bridge) and **generic ROS 2 `/cmd_vel` robots**, packaged as a Home Assistant OS add-on.

## Repository Layout

- [`neato_nav2/`](./neato_nav2) — Home Assistant OS add-on (`ROS 2 Jazzy` + `Nav2`), coverage planner, SLAM/AMCL localization, multi-robot profiles, auto-calibration, MQTT Discovery, Web UI, and test suite.
- [`firmware/esp32_bridge/`](./firmware/esp32_bridge) — Modular C++ ESP32 pure-pursuit motion bridge (`parts/*.h`) bundled into the single-file header `nav2_tcp_bridge.h`.
- [`firmware/esphome/`](./firmware/esphome) — Self-contained standalone ESPHome configuration (`neato-standalone.yaml`) and board presets (`esp32`, `esp32c3`, `esp32c6`, `esp32s3`). No upstream base packages required.
- [`scripts/bundle_nav2_bridge.py`](./scripts/bundle_nav2_bridge.py) — Deterministic bundler and byte-for-byte checker for `firmware/esp32_bridge/nav2_tcp_bridge.h`.

## Getting Started

1. **ESP32 Firmware (Neato):** Copy [`firmware/esphome/neato-standalone.yaml`](./firmware/esphome/neato-standalone.yaml) and [`firmware/esp32_bridge/nav2_tcp_bridge.h`](./firmware/esp32_bridge/nav2_tcp_bridge.h) into your ESPHome config directory, set your Wi-Fi / OTA / API secrets and UART pins, and flash your ESP32.
2. **Home Assistant Add-on:** Add this repository URL in **Settings → Add-ons → Add-on Store → Repositories** and install **Neato ROS 2 Nav2** (`slug: neato_nav2`).
3. **Full Documentation:** See [`neato_nav2/DOCS.md`](./neato_nav2/DOCS.md) for architecture details, multi-floor setup, calibration, standalone Docker usage, and generic `ros2_cmd_vel` configuration.

## Backends

- `esp32_bridge` *(default)* — Standalone ESP32 TCP:9100 motion bridge (`firmware/esp32_bridge/nav2_tcp_bridge.h`).
- `ros2_cmd_vel` — Generic ROS 2 `/cmd_vel` + `/odom` + `/scan` robots.
- `fang_esp32` *(legacy alias)* — Retained for backwards compatibility with existing configurations and optional `bridge_switch_entity` coexistence.

## Development & Quality Checks

```bash
python scripts/bundle_nav2_bridge.py --check
PYTHONPATH=neato_nav2/tests:neato_nav2/app python -m unittest discover -s neato_nav2/tests -p "test_*.py"
node --test neato_nav2/tests/test_ui_app.mjs
```

## Historical Credit & License

Released under the [MIT License](./LICENSE). This project began as a fork inspired by `vacuula/fang` (formerly `philip2809/neato-brainslug`), and has since been decoupled into a standalone codebase with zero bundled upstream files. See [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md) for container runtime dependencies.
