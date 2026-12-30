# Vac'Ra

[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-0ea5e9.svg)](https://omnipius.github.io/vacra/)
[![CI](https://github.com/Omnipius/vacra/actions/workflows/ci.yml/badge.svg)](https://github.com/Omnipius/vacra/actions/workflows/ci.yml)
[![Home Assistant Add-on](https://img.shields.io/badge/Home%20Assistant-Add--on-41bdf5.svg)](https://omnipius.github.io/vacra/installation/software/)

**Vac'Ra** is a local-first **ROS 2 Jazzy + Nav2** "symbiont" for robot vacuums — giving cloud-abandoned and privacy-conscious vacuums modern autonomous navigation, room-by-room cleaning, Keep-Out / Brush-Off zones, multi-floor maps, and gentle LiDAR docking with zero cloud dependency.

## Highlights

- **Real-time ~5 Hz LiDAR (optional passive FFC tap):** Sniff the Neato LDS turret's native `115200 8N1` serial stream directly from the ribbon cable with zero mainboard UART contention (with automatic fallback to CLI `GetLDSScan` polling).
- **Room-by-room boustrophedon coverage:** Split rooms with wall-to-wall polyline dividers, customize room names and colors, preview planned paths, and run kinematic simulations before driving.
- **Smart zones & safety:** Draw **Keep-Out** zones (door tracks, stairs, pet bowls) and **Brush-Off** zones (tasseled rugs), backed by cliff, wheel-drop, bumper arc back-off, brush-stall, and sustained terrain-hazard recovery.
- **Quiet Auto-Map & live updates:** Map your home or update existing 2 cm maps quietly while tracking furniture outlines, live LiDAR scans, and transient obstacles.
- **Multi-floor & multi-robot profiles:** Isolate maps, zones, dividers, and dock calibration per floor; manage D-shape, round, and rectangular vacuums with model presets, 4-step / auto-calibration, and per-robot tuning.
- **Mobile-first Web UI & Home Assistant MQTT Discovery:** Manage everything from Home Assistant's Ingress sidebar (desktop or phone), plus auto-discovered `vacuum`, `sensor`, `binary_sensor`, `button`, `switch`, and `select` entities.
- **Low idle CPU:** Runs a lightweight Ingress/MQTT entrypoint 24/7 and wakes ROS 2 + Nav2 on demand during active missions or mapping.

## Supported Hardware & Backends

| Robot / Platform | Backend | Status | Notes |
|---|---|---|---|
| **Neato Botvac D3 / D4 / D5 / D6 / D7 / Connected** (Gen3) | `esp32_bridge` | Supported | Primary target via `firmware/esphome/vacra-neato.yaml` (`bridge_gen: "3"`); supports optional passive FFC LDS TX tap |
| **Neato XV / Botvac 70–85 / D80 / D85** (Gen2) | `esp32_bridge` | Experimental | Uses `bridge_gen: "2"`, `#CAPS` probing, and `GetErr clear` / `SetMotor ... 0` handling |
| **Rooted Linux Vacuums** (Roborock, Dreame, Xiaomi, Ecovacs, SBC rovers) | `esp32_bridge` | Supported | Zero-Valetudo Python 3 daemon in [`firmware/rooted_vacuum_bridge/`](./firmware/rooted_vacuum_bridge/README.md) with `--hw-cmd` JSON shim |
| **Generic ROS 2 Robots** | `ros2_cmd_vel` | Supported | Standard `/cmd_vel`, `/odom`, `/scan`, `/battery_state`, plus optional motor/sensor/dock interfaces |
| **Neato D8 / D9 / D10** (Gen4) | `ros2_cmd_vel` only | Preset only | Not supported by the ESP32 UART bridge |

## Architecture

```mermaid
flowchart LR
  HA["Home Assistant Core\n& Ingress Web UI"] <-->|"Ingress :8099\n& MQTT Discovery"| ADDON["Vac'Ra Add-on\nweb_status.py + On-Demand\nROS 2 Jazzy / Nav2"]
  ADDON <-->|"TCP :9100 (Protocol v3)\nor ROS 2 /cmd_vel"| BRIDGE["ESP32 Firmware\n(vacra_bridge.h) /\nLinux Bridge"]
  BRIDGE <-->|"Mainboard UART\n115200 8N1"| VAC["Robot Vacuum\nMotors & Sensors"]
  LDS["LDS Turret\nFFC TX Stream (~5 Hz)"] -.->|"Optional Passive\nRX-Only Tap"| BRIDGE
```

## Quick Start

1. **Connect your vacuum:** Follow the **[Hardware Installation Guide](https://omnipius.github.io/vacra/installation/hardware/)** to wire and flash an ESP32 bridge (including the optional passive FFC LiDAR tap for ~5 Hz real-time scans), or deploy the rooted-vacuum Linux bridge.
2. **Install Vac'Ra:** Add `https://github.com/Omnipius/vacra` in Home Assistant **Settings → Add-ons → Add-on Store → Repositories** and install **Vac'Ra** (`slug: vacra`). See the **[Software Installation Guide](https://omnipius.github.io/vacra/installation/software/)** for HAOS, standalone Docker, rooted Linux, and ROS 2 `/cmd_vel` setups.
3. **Calibrate & map:** Follow the **[First Run & Calibration Guide](https://omnipius.github.io/vacra/user-guide/first-run/)** to run the kinematics wizard, map your home, split rooms, and run a `Quiet Test` dry run.

## Documentation

Full guides are published on GitHub Pages at **[https://omnipius.github.io/vacra/](https://omnipius.github.io/vacra/)**:

| Guide | What It Covers |
|---|---|
| [Hardware Installation](https://omnipius.github.io/vacra/installation/hardware/) | BOM, ESP32 boards (`C6`/`S3`/`C3`/`ESP32`), UART/power wiring, passive FFC LDS TX tap, ESPHome flashing |
| [Software Installation](https://omnipius.github.io/vacra/installation/software/) | HAOS Add-on, standalone Docker, rooted Linux vacuum bridge, generic ROS 2 `/cmd_vel` |
| [Configuration Reference](https://omnipius.github.io/vacra/installation/configuration/) | Add-on options, per-robot tuning schema, battery profiles, environment variables |
| [First Run & Calibration](https://omnipius.github.io/vacra/user-guide/first-run/) | Initial telemetry check, 4-step/auto kinematics wizard, Map Home vs. Quiet Auto-Map, importing maps |
| [Web UI Guide](https://omnipius.github.io/vacra/user-guide/web-ui/) | Desktop & mobile controls, map modes, Set Pose, polyline dividers, layers, fault recovery |
| [Multi-Floor & Multi-Robot](https://omnipius.github.io/vacra/user-guide/multi-floor-and-robots/) | Floor isolation, model presets, chassis shapes, per-robot tuning & default maps |
| [Home Assistant Integration](https://omnipius.github.io/vacra/user-guide/home-assistant/) | MQTT Discovery entities, automation recipes, dashboard card examples |
| [FAQ & Troubleshooting](https://omnipius.github.io/vacra/faq/) | Compatibility, Wi-Fi/roaming, brownouts, FFC tap, terrain hazards, `neato_nav2` → `vacra` migration |
| [Architecture](https://omnipius.github.io/vacra/architecture/) | On-demand Nav2 lifecycle, TCP:9100 Protocol v3, dual-layer maps, safety interlocks |
| [Contributing](./CONTRIBUTING.md) | Dev setup, firmware bundler, `CC <= 5` / `COG <= 5` gates, local SonarQube in CI |

## Repository Layout

- [`vacra/`](./vacra) — Home Assistant OS add-on (`slug: vacra`), ROS 2 Jazzy + Nav2 stack, `vacra_driver.py`, coverage planner, SLAM/AMCL localization, multi-robot profiles, auto-calibration, MQTT Discovery, Web UI, and test suite.
- [`firmware/esp32_bridge/`](./firmware/esp32_bridge) — Modular C++ ESP32 pure-pursuit motion bridge (`parts/*.h`) bundled into `vacra_bridge.h`.
- [`firmware/esphome/`](./firmware/esphome) — Standalone ESPHome configuration (`vacra-neato.yaml`) and board presets (`esp32`, `esp32c3`, `esp32c6`, `esp32s3`).
- [`firmware/rooted_vacuum_bridge/`](./firmware/rooted_vacuum_bridge) — Zero-Valetudo Python 3 TCP:9100 bridge daemon for rooted Linux vacuums.
- [`scripts/bundle_vacra_bridge.py`](./scripts/bundle_vacra_bridge.py) — Deterministic bundler and checker for `vacra_bridge.h`.
- [`docs/`](./docs) — Material for MkDocs source for the GitHub Pages site.

## Development Checks

```bash
python scripts/bundle_vacra_bridge.py --check
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=vacra/tests:vacra/app python -m unittest discover -s vacra/tests -p "test_*.py"
node --test vacra/tests/test_ui_app.mjs
mkdocs build --strict
```

See [`CONTRIBUTING.md`](./CONTRIBUTING.md) for full contributor workflow details and [`SECURITY.md`](./SECURITY.md) for security and physical robotics safety guidelines.

## Historical Credit & License

Released under the [MIT License](./LICENSE). Vac'Ra began as a fork inspired by [`vacuula/fang`](https://github.com/vacuula/fang) (formerly `philip2809/neato-brainslug`), and has since been decoupled into a standalone codebase with zero bundled upstream files. See [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md) for container runtime dependencies.
