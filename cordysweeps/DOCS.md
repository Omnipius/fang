# CordySweeps Add-on Documentation

This add-on pairs Home Assistant OS (`ROS 2 Jazzy` + `Nav2`) with the standalone onboard ESP32 motion controller (`firmware/esp32_bridge/cordysweeps_bridge.h`) for local autonomous navigation, Keep-Out zones, Brush-Off zones, room-by-room boustrophedon cleaning, Quiet Auto-Map, and gentle LIDAR-assisted docking on Neato Gen3 (and experimental Gen2) or generic ROS 2 `/cmd_vel` vacuums.

> **Generation support:** Neato Gen3 (D3/D4/D5/D6/D7/Botvac Connected) is supported with `firmware/esphome/cordysweeps-neato.yaml` (`bridge_gen: "3"`). Neato Gen2 (70/75/80/85/D80/D85) is supported experimentally (`bridge_gen: "2"`) with `#CAPS` probing and `GetErr clear` / `SetMotor ... 0` handling. Generic ROS 2 `/cmd_vel` robots are supported via `robot_backend: ros2_cmd_vel`. Neato Gen4 (D8/D9/D10) is not supported by the ESP32 UART bridge (its model preset is for `ros2_cmd_vel` only).

## Architecture

1. **ESP32 Onboard Bridge (`firmware/esp32_bridge/cordysweeps_bridge.h` + `firmware/esphome/cordysweeps-neato.yaml`)**
   - Self-contained ESPHome configuration — no external base packages required.
   - Listens on TCP port `9100` (disabling Wi-Fi power-save only while a client is actively connected so idle dock standby stays cool).
   - Optional passive hardware LDS TX tap is opt-in (`#define NAV2_LDS_TAP_RX_PIN 21` on Seeed XIAO ESP32-C6 in a local header included before `cordysweeps_bridge.h`; default `-1` disabled). Never hijacks `UART_NUM_0`.
   - Probes optional UART commands (`GetAccel`, `GetAnalogSensors`) gracefully — `Unknown Cmd` disables only that capability instead of triggering `UART_DEAD`.
   - Supports `#CAPS` / `#GEOM2` handshake (with automatic fallback to legacy `#GEOM` on older firmware), `#SIDE_BRUSH`, `#CLEAR_ERR`, `#PASSIVE ON` streaming, 15-second deadman watchdog, front bumper arc back-off, wheel-snag / rear-collision clearing, and gentle two-stage wiggle docking.

2. **ROS 2 Jazzy + Nav2 Add-on (`cordysweeps/`)**
   - `web_status.py` (Ingress port `8099`): Container entrypoint keeping Ingress UI, Map Home / Quiet Auto-Map controls, Keep-Out and Brush-Off zone editors, error clearing, coverage preview, and MQTT Discovery available 24/7 with near-zero idle CPU.
   - `nav2_launch.py` / `launch_geom.py`: Dynamically generates `base_link -> base_laser` static TF, Nav2 footprint polygon, and LIDAR range overrides from `/data/kinematics.json` and add-on options.
   - `cordysweeps_driver.py`: Bridges ESP32 telemetry/scans into `/scan`, `/odom`, and TF, executes global `ComputePathToPose` planning with automatic recovery, applies velocity clamps (`max_linear_vel`, `max_angular_vel`), suction presets (`eco`/`normal`/`turbo`), side brush control, and onboard error clearing (`clear_error`).
   - `battery_cal.py`: Supports `neato_d3_liion_degraded`, `liion_standard`, and `nimh_gen2` piecewise-linear curves plus a `custom` linear profile and configurable `battery_charge_done_ma`.

## Setup Guide

### 1. Flash ESPHome with the Nav2 Bridge

Use [`../firmware/esphome/cordysweeps-neato.yaml`](../firmware/esphome/cordysweeps-neato.yaml) as a template (set `bridge_gen: "3"` for Gen3 or `"2"` for experimental Gen2). To enable optional compile-time flags under ESP-IDF, include a small local header (e.g. `nav2_local_config.h`) before `cordysweeps_bridge.h` containing `#define NAV2_LDS_TAP_RX_PIN 21` (only if you have physically wired the LDS TX tap to GPIO21 on a Seeed XIAO ESP32-C6) and/or `#define NAV2_WIFI_ROAM_ENABLED 1` (only if you want proactive AP roaming).

Flash the ESP32 attached to your Neato vacuum, add it to Home Assistant, and note its IP address or mDNS hostname (`cordysweeps-vacuum.local` by default for `cordysweeps-neato.yaml`) for `robot_host`. The add-on's default `robot_host` (`neato-vacuum.local`) is preserved for legacy upgrades.

- **Standalone always-on TCP:9100 template (`cordysweeps-neato.yaml`):** Leave `bridge_switch_entity` blank (`""`). This template exposes only `button: Reboot ESP` and polls charger telemetry directly over TCP:9100.
- **Legacy switch-gated ESPHome configs only:** If your config explicitly defines a bridge switch entity (e.g. `switch.neato_vacuum_nav2_bridge`), set `bridge_switch_entity` to that entity ID; companion entities (`update_status`, `fuel_percent`, `charger_mah`, `charging_active`) are derived automatically from it.

### 2. Install the Add-on in Home Assistant OS

1. Go to **Settings -> Add-ons -> Add-on Store -> Repositories**.
2. Add your GitHub fork URL (`https://github.com/Omnipius/cordysweeps` or your own fork).
3. Install **CordySweeps** (`slug: neato_nav2`, preserved for seamless in-place upgrades).

### 3. Map Your Home (or Supply an Existing Map)

- **Option A — Built-in "Map Home" / "Quiet Auto-Map":** Place the Neato on its dock, open the Ingress UI, and start mapping (`POST /api/mapping/start`). Click **Save Map** (`POST /api/mapping/save`) to store `/config/neato_nav2/map.{pgm,yaml}` (mounted inside the add-on container at `/homeassistant/neato_nav2/`) and compute initial dock calibration.
- **Option B — Existing ROS Floorplan Map:** Copy `map.pgm` and `map.yaml` (`image: map.pgm`) to `/config/neato_nav2/` (`/homeassistant/neato_nav2/` inside the container) and restart the add-on.

### 4. Calibrate Robot Kinematics

Ensure Nav2/cleaning is idle, open the Ingress UI, and run **Calibrate** (4-step sequence: `right_wall`, `front_wall`, `rear_wall`, `spin`). Click **Save Calibration** to persist `/data/kinematics.json` (mirrored to `/config/neato_nav2/kinematics.json`).

- `cordysweeps_driver.py` sends `#GEOM2` on `proto >= 2` bridges (or legacy `#GEOM` on older firmware) after every `#AUTO ON` handshake — no recompile required.
- Reference calibrated Botvac D3 defaults: `wheel_base_m = 0.2555 m`, `d_front_x = 0.1525 m`, `d_half_w = 0.1680 m`, `d_rear_r = 0.1836 m`, `laser_x_offset = -0.0929 m`, `wall_sensor_zero_mm = 0.0 mm` (calibrate step 1 for your unit's right-wall IR zero offset).

### 5. Zones & Error Recovery

- **Keep-Out Zones:** Prevent navigation and cleaning across restricted areas (e.g., door tracks, stairs, pet bowls).
- **Brush-Off Zones:** Pause the main brush while keeping vacuum suction and navigation active (e.g., tasseled runner rugs).
- **Clear Error:** Clearing an error in the Web UI clears the latched add-on fault and sends `#CLEAR_ERR` (or legacy `SetUIError clearall` / Gen2 `GetErr clear`) to the robot when connected.

### 6. Configuration Options

| Option | Default | Description |
|---|---|---|
| `robot_host` | `neato-vacuum.local` | IP or mDNS hostname of the ESPHome Neato device (`cordysweeps-vacuum.local` for the standalone template) |
| `robot_port` | `9100` | TCP port of `cordysweeps_bridge.h` |
| `bridge_switch_entity` | `""` | Optional HA switch toggled on Engage/Disengage; leave blank for standalone always-on TCP:9100 bridge (set `NEATO_ESPHOME_HTTP_SWITCH=1` for legacy port-80 HTTP switch fallback) |
| `robot_name` | `CordySweeps` | Display name in Ingress Web UI and MQTT Discovery |
| `mqtt_prefix` | `neato_nav2` | MQTT topic & entity ID prefix |
| `wheel_base_m` | `0.255` | Robot wheelbase in meters (fallback when no `kinematics.json` exists) |
| `max_linear_vel` | `0.20` | Max linear speed cap (m/s) |
| `max_angular_vel` | `0.75` | Max angular speed cap (rad/s) |
| `dock_wall_target_m` | `0.0` | Optional side reference wall distance (m); `0.0` for open-wall docks |
| `dock_wall_yaw_ref_rad` | `0.0` | Expected angle (rad) of side reference wall when `dock_wall_target_m > 0` |
| `dock_rear_angle_deg` | `180.0` | LIDAR rear center angle (deg) facing the dock back wall |
| `dock_staging_x` | `0.48` | Map X (m) staging pose in front of the dock |
| `dock_staging_y` | `0.0` | Map Y (m) staging pose in front of the dock |
| `dock_staging_yaw` | `0.0` | Map heading (rad) at staging pose facing away from the dock |
| `battery_profile` | `liion_standard` | Battery curve: `liion_standard`, `neato_d3_liion_degraded`, `nimh_gen2`, or `custom` |
| `battery_empty_raw_pct` | `10.0` | Raw `FuelPercent` mapped to `0%` for `custom` or custom-range overrides |
| `battery_full_raw_pct` | `100.0` | Raw `FuelPercent` mapped to `100%` for `custom` or custom-range overrides |
| `battery_charge_done_ma` | `300.0` | Max instantaneous charger current (mA) considered full for auto-resume |
| `suction_preset` | `normal` | Cleaning power preset: `eco` (45%/900 RPM), `normal` (65%/1200 RPM), `turbo` (90%/1500 RPM) |
| `side_brush_enabled` | `false` | Engage side brush alongside main brush when supported by bridge |
| `brush_stall_rpm` | `450` | Sustained brush RPM below this triggers entanglement pause/back-off |
| `lds_min_range_m` | `0.16` | Minimum valid LIDAR range (m) |
| `lds_max_range_m` | `5.05` | Maximum valid LIDAR range (m) |
| `terrain_tilt_thresh_deg` | `3.5` | Minimum sustained tilt (deg) before terrain hazard recovery triggers |
| `cliff_sensor_mm` | `80.0` | Drop-sensor threshold (mm) triggering brake/retract and cliff exclusion |
| `robot_backend` | `esp32_bridge` | Common backend transport: `esp32_bridge` (CordySweeps TCP:9100 Bridge Protocol v3 for ESP32 or rooted Linux vacuums; aliases `cordysweeps_bridge`, `tcp_bridge`, `rooted_bridge`, `fang_esp32`) or `ros2_cmd_vel` (ROS 2 `/cmd_vel` + optional motor/sensor/dock interfaces). Auto-selected as `ros2_cmd_vel` for `neato_d8_d10`. |
| `chassis_shape` | `d_shape` | Footprint shape: `d_shape`, `round`, or `rect` |
| `chassis_radius_m` | `0.168` | Outer chassis radius (m) when `chassis_shape` is `round` |
| `brush_offset_x_m` | `0.105` | Forward offset (m) of main brush bar from `base_link` (`0.0` for center brush) |
| `brush_width_m` | `0.28` | Effective main brush width (m) |
| `wall_sensor` | `right` | Side wall IR sensor location: `right`, `left`, or `none` |
| `timezone` | `UTC` | IANA timezone name used for local timestamps |

### 7. Multi-Floor, Standalone Docker & Advanced Env Vars

- **Multi-floor:** Manage floors directly in the Web UI (**Robot -> Floor -> + Add / Rename / Delete**) or via the Home Assistant MQTT `Floor` `select` entity. Each floor isolates its own map, zones, dividers, and dock calibration under `/data/floors/<floor_id>/`.
- **Standalone / Non-HAOS Docker:** Set `MQTT_HOST`, `MQTT_PORT`, `MQTT_USERNAME`, `MQTT_PASSWORD`, and optional `MQTT_TLS=true` / `MQTT_CA_CERTS`. When `SUPERVISOR_TOKEN` is unset, recharge polling queries `GetCharger` directly over TCP; set `NEATO_ESPHOME_HTTP_SWITCH=1` to enable legacy ESPHome port-80 HTTP switch toggling.
- **Standby TCP Telemetry & Multi-Robot Env Overrides:** Set `NEATO_STANDBY_TCP_POLL=1` to opt into standby TCP `GetCharger` polling on standalone Docker (`0` to disable; auto-enabled on HAOS when `bridge_switch_entity` is empty). Global `NEATO_HA_*_ENTITY` overrides apply only to the `default` profile; non-default robot profiles should configure `bridge_switch_entity` per profile.
- **Rooted Linux Vacuums (zero-Valetudo TCP:9100 Bridge):** Run [`firmware/rooted_vacuum_bridge/cordysweeps_linux_bridge.py`](../firmware/rooted_vacuum_bridge/README.md) on rooted Linux vacuums (Roborock, Dreame, Xiaomi, Ecovacs, custom SBCs) using `--adapter sysfs --hw-cmd <shim>` (or `--adapter sim` for dry-runs), then select **CordySweeps Bridge (TCP:9100 — ESP32 / Rooted Vacuum)** in the Web UI with `bridge_switch_entity: ""`.
- **Generic ROS 2 (`ros2_cmd_vel`):** Optional env vars `NEATO_ROS2_CMD_VEL_TOPIC`, `NEATO_ROS2_ODOM_TOPIC`, `NEATO_ROS2_SCAN_TOPIC`, `NEATO_ROS2_BATTERY_TOPIC`, `NEATO_ROS2_VACUUM_TOPIC`, `NEATO_ROS2_BRUSH_TOPIC`, `NEATO_ROS2_SIDE_BRUSH_TOPIC`, `NEATO_ROS2_BUMPER_TOPIC`, `NEATO_ROS2_CLIFF_TOPIC`, `NEATO_ROS2_WHEEL_DROP_TOPIC`, `NEATO_ROS2_IMU_TOPIC`, `NEATO_ROS2_BRUSH_RPM_TOPIC`, `NEATO_ROS2_DOCK_SERVICE`, `NEATO_ROS2_UNDOCK_SERVICE`, `NEATO_PUBLISH_ODOM_TF=false`, `NEATO_PUBLISH_LASER_TF=false`, and `NEATO_EXPLORE_MAX_S`.

## Attribution & License

- MIT License ([`../LICENSE`](../LICENSE)).
- Originally inspired by [`vacuula/fang`](https://github.com/vacuula/fang) (formerly `philip2809/neato-brainslug`).
- Third-party dependency notices are listed in [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).
