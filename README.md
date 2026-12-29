# Vac'Ra

[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)

Local-first **ROS 2 Jazzy + Nav2** autonomous navigation, room-by-room coverage cleaning, Keep-Out / Brush-Off zones, Quiet Auto-Map, and LIDAR-assisted docking for **Neato vacuums** (via our standalone ESP32 TCP:9100 bridge) and **generic ROS 2 `/cmd_vel` robots**, packaged as a Home Assistant OS add-on.

## Repository Layout

- [`vacra/`](./vacra) — Home Assistant OS add-on (`slug: neato_nav2` preserved for seamless upgrades), ROS 2 Jazzy + Nav2 stack, `vacra_driver.py`, coverage planner, SLAM/AMCL localization, multi-robot profiles, auto-calibration, MQTT Discovery, Web UI, and test suite.
- [`firmware/esp32_bridge/`](./firmware/esp32_bridge) — Modular C++ ESP32 pure-pursuit motion bridge (`parts/*.h`) bundled into the single-file header `vacra_bridge.h` (with backwards-compatible `namespace nav2_bridge = vacra_bridge;` alias).
- [`firmware/esphome/`](./firmware/esphome) — Self-contained standalone ESPHome configuration (`vacra-neato.yaml`) and board presets (`esp32`, `esp32c3`, `esp32c6`, `esp32s3`). No upstream base packages required.
- [`firmware/rooted_vacuum_bridge/`](./firmware/rooted_vacuum_bridge) — Standalone, zero-Valetudo Python 3 TCP:9100 bridge daemon for rooted Linux robot vacuums (Roborock, Dreame, Xiaomi, Ecovacs, custom SBC rovers).
- [`scripts/bundle_vacra_bridge.py`](./scripts/bundle_vacra_bridge.py) — Deterministic bundler and byte-for-byte checker for `firmware/esp32_bridge/vacra_bridge.h`.

## Getting Started

1. **ESP32 Firmware (Neato):** Copy [`firmware/esphome/vacra-neato.yaml`](./firmware/esphome/vacra-neato.yaml) and [`firmware/esp32_bridge/vacra_bridge.h`](./firmware/esp32_bridge/vacra_bridge.h) into your ESPHome config directory, set your Wi-Fi / OTA / API secrets and UART pins, and flash your ESP32.
2. **Home Assistant Add-on:** Add this repository URL in **Settings → Add-ons → Add-on Store → Repositories** and install **Vac'Ra** (`slug: neato_nav2`).
3. **Full Documentation:** See [`vacra/DOCS.md`](./vacra/DOCS.md) for architecture details, multi-floor setup, calibration, standalone Docker usage, and generic `ros2_cmd_vel` configuration.

## Backends

Vac'Ra uses a single **common multi-family robot backend** (`CommonRobotBackend`) parameterized by transport:

- `esp32_bridge` *(default)* — Vac'Ra TCP:9100 Bridge Protocol v3 (works with both the ESP32 C++ bridge and the standalone rooted-vacuum Linux bridge in [`firmware/rooted_vacuum_bridge/`](./firmware/rooted_vacuum_bridge/README.md)). Aliases `vacra_bridge`, `tcp_bridge`, `rooted_bridge`, and legacy `cordysweeps_bridge` / `fang_esp32` are accepted.
- `ros2_cmd_vel` — Common ROS 2 transport publishing `/cmd_vel` and optional motor topics (`NEATO_ROS2_VACUUM_TOPIC`, `NEATO_ROS2_BRUSH_TOPIC`, `NEATO_ROS2_SIDE_BRUSH_TOPIC`), consuming `/odom`, `/scan`, `/battery_state`, and optional safety/sensor topics (`NEATO_ROS2_BUMPER_TOPIC`, `NEATO_ROS2_CLIFF_TOPIC`, `NEATO_ROS2_WHEEL_DROP_TOPIC`, `NEATO_ROS2_IMU_TOPIC`, `NEATO_ROS2_BRUSH_RPM_TOPIC`), plus optional dock/undock Trigger services (`NEATO_ROS2_DOCK_SERVICE`, `NEATO_ROS2_UNDOCK_SERVICE`).

## Development & Quality Checks

```bash
python scripts/bundle_vacra_bridge.py --check
PYTHONPATH=vacra/tests:vacra/app python -m unittest discover -s vacra/tests -p "test_*.py"
node --test vacra/tests/test_ui_app.mjs
```

## Historical Credit & License

Released under the [MIT License](./LICENSE). Vac'Ra began as a fork inspired by `vacuula/fang` (formerly `philip2809/neato-brainslug`), and has since been decoupled into a standalone codebase with zero bundled upstream files. See [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md) for container runtime dependencies.
