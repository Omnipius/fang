# CordySweeps

[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)

Local-first **ROS 2 Jazzy + Nav2** autonomous navigation, room-by-room coverage cleaning, Keep-Out / Brush-Off zones, Quiet Auto-Map, and LIDAR-assisted docking for **Neato vacuums** (via our standalone ESP32 TCP:9100 bridge) and **generic ROS 2 `/cmd_vel` robots**, packaged as a Home Assistant OS add-on.

## Repository Layout

- [`cordysweeps/`](./cordysweeps) — Home Assistant OS add-on (`slug: neato_nav2` preserved for seamless upgrades), ROS 2 Jazzy + Nav2 stack, `cordysweeps_driver.py`, coverage planner, SLAM/AMCL localization, multi-robot profiles, auto-calibration, MQTT Discovery, Web UI, and test suite.
- [`firmware/esp32_bridge/`](./firmware/esp32_bridge) — Modular C++ ESP32 pure-pursuit motion bridge (`parts/*.h`) bundled into the single-file header `cordysweeps_bridge.h` (with backwards-compatible `namespace nav2_bridge = cordysweeps_bridge;` alias).
- [`firmware/esphome/`](./firmware/esphome) — Self-contained standalone ESPHome configuration (`cordysweeps-neato.yaml`) and board presets (`esp32`, `esp32c3`, `esp32c6`, `esp32s3`). No upstream base packages required.
- [`scripts/bundle_cordysweeps_bridge.py`](./scripts/bundle_cordysweeps_bridge.py) — Deterministic bundler and byte-for-byte checker for `firmware/esp32_bridge/cordysweeps_bridge.h`.

## Getting Started

1. **ESP32 Firmware (Neato):** Copy [`firmware/esphome/cordysweeps-neato.yaml`](./firmware/esphome/cordysweeps-neato.yaml) and [`firmware/esp32_bridge/cordysweeps_bridge.h`](./firmware/esp32_bridge/cordysweeps_bridge.h) into your ESPHome config directory, set your Wi-Fi / OTA / API secrets and UART pins, and flash your ESP32.
2. **Home Assistant Add-on:** Add this repository URL in **Settings → Add-ons → Add-on Store → Repositories** and install **CordySweeps** (`slug: neato_nav2`).
3. **Full Documentation:** See [`cordysweeps/DOCS.md`](./cordysweeps/DOCS.md) for architecture details, multi-floor setup, calibration, standalone Docker usage, and generic `ros2_cmd_vel` configuration.

## Backends

- `esp32_bridge` *(default)* — Standalone ESP32 TCP:9100 motion bridge (`firmware/esp32_bridge/cordysweeps_bridge.h`).
- `ros2_cmd_vel` — Generic ROS 2 `/cmd_vel` + `/odom` + `/scan` robots.
- `fang_esp32` *(legacy alias)* — Retained for backwards compatibility with existing configurations and optional `bridge_switch_entity` coexistence.

## Development & Quality Checks

```bash
python scripts/bundle_cordysweeps_bridge.py --check
PYTHONPATH=cordysweeps/tests:cordysweeps/app python -m unittest discover -s cordysweeps/tests -p "test_*.py"
node --test cordysweeps/tests/test_ui_app.mjs
```

## Historical Credit & License

Released under the [MIT License](./LICENSE). CordySweeps began as a fork inspired by `vacuula/fang` (formerly `philip2809/neato-brainslug`), and has since been decoupled into a standalone codebase with zero bundled upstream files. See [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md) for container runtime dependencies.
