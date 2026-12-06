# Neato ROS 2 Nav2 Add-on Documentation

This add-on pairs Home Assistant OS (`ROS 2 Jazzy` + `Nav2`) with the onboard ESP32 smooth motion controller (`config/comp/nav2_tcp_bridge.h`) for local autonomous navigation, Keep-Out zones, room-by-room boustrophedon cleaning, and gentle LIDAR-assisted docking on Neato Gen3 vacuums running **fang**.

## Architecture

1. **ESP32 Onboard Bridge (`config/comp/nav2_tcp_bridge.h` + `config/comp/gen3-nav2.yaml`)**
   - Listens on TCP port `9100` when the Home Assistant `Nav2 Bridge` diagnostic switch is enabled.
   - Polls Neato UART (`GetMotors`, `GetDigitalSensors`, `GetAnalogSensors`, `GetCharger`, `GetLDSScan`) over `uart_bus` (`8192`-byte RX buffer).
   - Runs onboard differential pure-pursuit path tracking with slew-rate acceleration limits, 4-second deadman watchdog, front bumper arc back-off, forward wheel-snag / rear-collision wheel-drop clearing, proactive LIDAR obstacle braking, and gentle two-stage wiggle docking.

2. **ROS 2 Jazzy + Nav2 Add-on (`neato_nav2/`)**
   - `web_status.py` (Ingress port `8099`): Container entrypoint keeping Ingress UI, zone editor, coverage path preview, and MQTT Discovery available 24/7 with near-zero idle CPU. Launches the ROS 2 Nav2 stack on demand when engaging/cleaning (or via `POST /api/nav2/wake`) and returns to standby on disengage (or after 120 s idle).
   - `nav2_launch.py` / `nav2_params.yaml`: On-demand Nav2 launch starting `map_server`, `filter_mask_server`, `costmap_filter_info_server`, `amcl`, `planner_server`, and `lifecycle_manager` under CycloneDDS (`ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`).
   - `neato_driver.py`: Bridges ESP32 telemetry/scans into `/scan`, `/odom`, `odom -> base_link` TF, executes global `ComputePathToPose` planning with 4-tier automatic recovery (costmap clear, open-sector LIDAR escape, spin relocalization, goal nudge), and orchestrates LIDAR docking.
   - `mqtt_bridge.py`: Auto-publishes Home Assistant MQTT Discovery entities (`sensor`, `clean_all` / `stop` / `dock` buttons, per-zone clean buttons, and per-keepout switches).

## Setup Guide

### 1. Flash ESPHome with the Nav2 Bridge

Use [`../config/local-nav2.yaml`](../config/local-nav2.yaml) as a template (or swap `!include comp/gen3.yaml` in `config/local.yaml` for `!include comp/gen3-nav2.yaml` and add `esphome: includes: [comp/nav2_tcp_bridge.h]`; remove `comp/ros.yaml` if present).

Flash the ESP32 device attached to your Neato vacuum, add it to Home Assistant, and note:
- Its IP address or mDNS hostname (for `robot_host`)
- The created switch entity ID, e.g. `switch.neato_vacuum_nav2_bridge` (for `bridge_switch_entity`)

### 2. Install the Add-on in Home Assistant OS

1. In Home Assistant, go to **Settings → Add-ons → Add-on Store → ⋮ (top right) → Repositories**.
2. Add your GitHub fork URL (`https://github.com/Omnipius/fang` or your own fork).
3. Install **Neato ROS 2 Nav2** (first build compiles the ROS 2 Jazzy container image).

### 3. Supply Your Floorplan Map

A blank `160x160` placeholder map (`0.05 m/px`, origin `[-4.0, -4.0, 0.0]`) is bundled so the stack boots cleanly out of the box. Replace it with your own ROS occupancy grid map (origin `(0, 0, 0)` aligned to the robot's docked pose, facing `+X` away from the dock):

1. Place your `map.pgm` and `map.yaml` inside Home Assistant's config directory at:
   - `/config/neato_nav2/map.pgm`
   - `/config/neato_nav2/map.yaml` (ensure `image: map.pgm` is set inside `map.yaml`)
2. Restart the **Neato ROS 2 Nav2** add-on. On startup, `run.sh` copies `/homeassistant/neato_nav2/map.{pgm,yaml}` into `/data/maps/` automatically.

### 4. Configuration Options

| Option | Default | Description |
|---|---|---|
| `robot_host` | `192.168.1.100` | IP or hostname of the ESPHome Neato device |
| `robot_port` | `9100` | TCP port of `nav2_tcp_bridge.h` |
| `bridge_switch_entity` | `switch.neato_vacuum_nav2_bridge` | HA switch entity toggled automatically on Engage/Disengage (leave blank if unused) |
| `robot_name` | `Neato Nav2` | Display name in Ingress Web UI and MQTT Discovery |
| `mqtt_prefix` | `neato_nav2` | MQTT topic & entity ID prefix |
| `wheel_base_m` | `0.255` | Robot wheelbase in meters |
| `max_linear_vel` | `0.20` | Max linear speed (m/s) |
| `max_angular_vel` | `0.75` | Max angular speed (rad/s) |
| `dock_wall_target_m` | `0.0` | Optional right-hand reference wall distance (m) for corner-wall LIDAR alignment. Leave `0.0` for open-wall docks; set `> 0.0` (e.g. `0.28`) when docked beside a flat right wall |
| `dock_wall_yaw_ref_rad` | `0.0` | Expected angle (rad) of the right reference wall when `dock_wall_target_m > 0` |
| `dock_rear_angle_deg` | `180.0` | LIDAR rear center angle (deg) facing the dock back wall (adjust slightly if LIDAR zero-angle has mechanical offset) |
| `dock_staging_x` | `0.48` | Map X (m) staging pose in front of the dock |
| `dock_staging_y` | `0.0` | Map Y (m) staging pose in front of the dock |
| `dock_staging_yaw` | `0.0` | Map heading (rad) at staging pose facing away from the dock |

## Attribution & License

- MIT License ([`../LICENSE`](../LICENSE)).
- Based on [`vacuula/fang`](https://github.com/vacuula/fang) (formerly `philip2809/neato-brainslug`).
- Third-party dependency notices are listed in [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).
