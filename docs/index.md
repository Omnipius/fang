# Vac'Ra

**Local-first ROS 2 Jazzy + Nav2 navigation, room-by-room cleaning, Keep-Out / Brush-Off zones, and gentle LiDAR docking for robot vacuums.**

Vac'Ra turns cloud-abandoned or privacy-first robot vacuums into fully local, modern autonomous cleaners managed directly inside Home Assistant — with **zero cloud accounts**, **zero telemetry**, and **low idle CPU**.

## Why Vac'Ra?

- **Real-time ~5 Hz LiDAR (optional passive FFC tap):** Sniff the Neato LDS turret's native serial stream directly from the ribbon cable without contending with mainboard UART commands — or fall back seamlessly to CLI `GetLDSScan` polling.
- **Modern room cleaning:** Boustrophedon stripe coverage, wall-to-wall polyline room dividers, custom room names and colors, path preview, and kinematic simulation before wheels turn.
- **Keep-Out & Brush-Off zones:** Exclude sliding door tracks, stairs, and pet bowls with Keep-Out polygons; silence the main brush on tasseled rugs with Brush-Off polygons while keeping suction and navigation active.
- **Hardware-aware recovery:** Cliff and wheel-drop interlocks, front bumper arc back-off, brush-stall pausing, sustained terrain-hazard recovery (lamp bases, thresholds), and gentle two-stage LiDAR docking.
- **Multi-floor & multi-robot:** Isolate maps, zones, dividers, and dock calibration per floor, and manage multiple D-shape, round, or rectangular vacuums with presets and per-robot tuning.
- **Mobile-first Web UI & Home Assistant MQTT Discovery:** Full Ingress UI designed for desktop and phone, plus auto-discovered `vacuum`, `sensor`, `binary_sensor`, `button`, `switch`, and `select` entities.

## System Architecture

```mermaid
flowchart LR
  HA["Home Assistant Core\n& Ingress Web UI"] <-->|"Ingress :8099\n& MQTT Discovery"| ADDON["Vac'Ra Add-on\nweb_status.py + On-Demand\nROS 2 Jazzy / Nav2"]
  ADDON <-->|"TCP :9100 (Protocol v3)\nor ROS 2 /cmd_vel"| BRIDGE["ESP32 Firmware\n(vacra_bridge.h) /\nLinux Bridge"]
  BRIDGE <-->|"Mainboard UART\n115200 8N1"| VAC["Robot Vacuum\nMotors & Sensors"]
  LDS["LDS Turret\nFFC TX Stream (~5 Hz)"] -.->|"Optional Passive\nRX-Only Tap"| BRIDGE
```

## Supported Platforms

| Robot / Platform | Backend | Status | Summary |
|---|---|---|---|
| **Neato Botvac D3–D7 / Connected** (Gen3) | `esp32_bridge` | Supported | Standalone ESPHome firmware (`bridge_gen: "3"`) with optional passive FFC LDS TX tap |
| **Neato XV / Botvac 70–85 / D80 / D85** (Gen2) | `esp32_bridge` | Experimental | `bridge_gen: "2"`, `#CAPS` probing, `GetErr clear` / `SetMotor ... 0` handling |
| **Rooted Linux Vacuums** (Roborock, Dreame, Xiaomi, Ecovacs, SBC) | `esp32_bridge` | Supported | Zero-Valetudo Python 3 TCP:9100 daemon + `--hw-cmd` JSON shim |
| **Generic ROS 2 Robots** | `ros2_cmd_vel` | Supported | Standard `/cmd_vel`, `/odom`, `/scan`, `/battery_state`, plus optional motor/sensor/dock interfaces |
| **Neato D8 / D9 / D10** (Gen4) | `ros2_cmd_vel` only | Preset only | Not supported by the ESP32 UART bridge |

## Where to Start

1. **[Hardware Installation](installation/hardware.md)** — Choose an ESP32 board, wire power and UART safely, optionally add the passive **FFC LDS TX tap** for real-time ~5 Hz LiDAR, and flash ESPHome.
2. **[Software Installation](installation/software.md)** — Install the Home Assistant OS add-on (`https://github.com/Omnipius/vacra`), standalone Docker container, rooted-vacuum Linux daemon, or ROS 2 `/cmd_vel` backend.
3. **[First Run & Calibration](user-guide/first-run.md)** — Verify docked telemetry, calibrate kinematics, map your home, and run your first `Quiet Test`.
4. **[Web UI Guide](user-guide/web-ui.md)** — Master room splitting, zones, Set Pose, map layers, and mobile controls.
5. **[FAQ & Troubleshooting](faq.md)** — Quick fixes for Wi-Fi roaming, brownouts, dock drift, terrain hazards, and migrating from `neato_nav2`.
