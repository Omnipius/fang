# Vac'Ra Add-on Documentation

This add-on pairs Home Assistant OS (**ROS 2 Jazzy + Nav2**) with the standalone onboard ESP32 motion controller (`firmware/esp32_bridge/vacra_bridge.h`) or rooted-vacuum Linux daemon for local autonomous navigation, Keep-Out zones, Brush-Off zones, room-by-room coverage cleaning, Quiet Auto-Map, and gentle LiDAR-assisted docking.

> **Full Documentation Site:** Detailed hardware wiring (including the optional passive **FFC LDS TX tap** for real-time ~5 Hz LiDAR), software install options, mobile/desktop Web UI walkthrough, Home Assistant automation recipes, and FAQ are published at **[https://omnipius.github.io/vacra/](https://omnipius.github.io/vacra/)**.

> **Generation support:** Neato Gen3 (D3/D4/D5/D6/D7/Botvac Connected) is supported with `firmware/esphome/vacra-neato.yaml` (`bridge_gen: "3"`). Neato Gen2 (70/75/80/85/D80/D85) is supported experimentally (`bridge_gen: "2"`) with `#CAPS` probing and `GetErr clear` / `SetMotor ... 0` handling. Rooted Linux vacuums are supported via `firmware/rooted_vacuum_bridge/`. Generic ROS 2 `/cmd_vel` robots are supported via `robot_backend: ros2_cmd_vel`. Neato Gen4 (D8/D9/D10) is **not** supported by the ESP32 UART bridge (its model preset is for `ros2_cmd_vel` only).

## Architecture

1. **ESP32 Onboard Bridge (`firmware/esp32_bridge/vacra_bridge.h` + `firmware/esphome/vacra-neato.yaml`)**
   - Self-contained ESPHome configuration — no external base packages required.
   - Listens on TCP port `9100` (disabling Wi-Fi power-save only while a client is actively connected so idle dock standby stays cool).
   - **Optional passive FFC LDS TX tap** (`#define NAV2_LDS_TAP_RX_PIN <gpio>` in a local header included before `vacra_bridge.h`; default `-1` disabled): sniffs the Neato LDS turret's `115200 8N1` stream passively in RX-only mode on `UART_NUM_1` / `UART_NUM_2` (never hijacks `UART_NUM_0`) for real-time ~5 Hz scans with zero mainboard UART contention. Falls back gracefully to CLI `GetLDSScan` polling when disabled.
   - Probes optional UART commands (`GetAccel`, `GetAnalogSensors`) gracefully — `Unknown Cmd` disables only that capability instead of triggering `UART_DEAD`.
   - Supports `#CAPS` / `#GEOM2` handshake (with legacy `#GEOM` fallback), `#SIDE_BRUSH`, `#CLEAR_ERR`, `#PASSIVE ON` streaming, 15-second deadman watchdog, front bumper arc back-off, wheel-snag / rear-collision clearing, and gentle two-stage wiggle docking.

2. **ROS 2 Jazzy + Nav2 Add-on (`vacra/`)**
   - `web_status.py` (Ingress port `8099`): Lightweight container entrypoint keeping the Ingress UI, mapping controls, zone editors, calibration, multi-robot profiles, error clearing, coverage preview, and MQTT Discovery available 24/7 with near-zero idle CPU.
   - `nav2_launch.py` / `launch_geom.py`: Dynamically generates `base_link -> base_laser` static TF, Nav2 footprint polygon, and LiDAR range overrides from `/data/kinematics.json` and active robot tuning.
   - `vacra_driver.py`: Bridges telemetry/scans into `/scan`, `/odom`, and TF, executes global planning and recovery, applies velocity clamps, suction presets (`eco`/`normal`/`turbo`), side brush control, and onboard error clearing.
   - `battery_cal.py`: Supports `liion_standard`, `neato_d3_liion_degraded`, `nimh_gen2`, `custom`, and `raw` battery profiles plus configurable `battery_charge_done_ma`.

## Setup Guide

### 1. Flash ESPHome with the Vac'Ra Bridge

Use [`firmware/esphome/vacra-neato.yaml`](https://github.com/Omnipius/vacra/blob/main/firmware/esphome/vacra-neato.yaml) as a template (set `bridge_gen: "3"` for Gen3 or `"2"` for experimental Gen2). To enable optional compile-time flags under ESP-IDF, include a local header (e.g. `vacra_local_config.h`) before `vacra_bridge.h`:

- `#define NAV2_LDS_TAP_RX_PIN <gpio>` — enable the passive FFC LDS TX tap (verify a free UART RX pin for your board; keep `logger: baud_rate: 0` on 2-UART chips like ESP32-C6/C3/S2).
- `#define NAV2_WIFI_ROAM_ENABLED 1` — enable proactive AP roaming on multi-AP mesh networks.

Flash the ESP32 attached to your vacuum, add it to Home Assistant, and note its IP address or mDNS hostname (`vacra-vacuum.local` by default for `vacra-neato.yaml`) for `robot_host`.

- **Standalone always-on TCP:9100 template (`vacra-neato.yaml`):** Leave `bridge_switch_entity` blank (`""`). Charger telemetry is polled directly over TCP:9100.
- **Legacy switch-gated ESPHome configs only:** Set `bridge_switch_entity` to the switch entity ID (e.g. `switch.neato_vacuum_nav2_bridge`); companion entities are derived automatically.

### 2. Install the Add-on in Home Assistant OS

1. Go to **Settings -> Add-ons -> Add-on Store -> Repositories**.
2. Add `https://github.com/Omnipius/vacra`.
3. Install **Vac'Ra** (`slug: vacra`).
4. Set `robot_host` (and adjust `mqtt_prefix` if migrating an existing setup with automations).
5. Enable **Show in sidebar** and start the add-on.

### 3. Map Your Home (or Import an Existing Map)

- **Option A — Built-in "Map Home" / "Quiet Auto-Map":** Place the robot on its dock, open the Ingress UI, open **Mapping**, and start mapping. Click **Save Map** to persist `/config/vacra/map.{pgm,yaml}` (mounted inside the container at `/homeassistant/vacra/`) and compute initial dock calibration.
- **Option B — Existing ROS Floorplan Map:** Copy `map.pgm` and `map.yaml` (`image: map.pgm`) to `/config/vacra/` and restart the add-on.

> **Legacy mirror path fallback:** If `/config/vacra/` does not exist yet and `/config/neato_nav2/` is present, `run.sh` automatically reads from `/homeassistant/neato_nav2/` until you move the folder to `/config/vacra/`.

### 4. Calibrate Robot Kinematics

Ensure Nav2/cleaning is idle, open **Robot -> Calibrate**, and run either **Auto-Calibrate All** or the 4-step sequence (`Side Wall Flush`, `Front Bumper Flush`, `Back Edge Flush`, `360° Clear-Floor Spin`). You can also load a vacuum model preset or enter manual values. Click **Save** to persist `/data/kinematics.json` (mirrored to `/config/vacra/kinematics.json`).

### 5. Web UI Menus & Zones

- **Robot menu:** Add/edit/delete multiple robots, switch active robot, set each robot's default map, open **Calibrate**, and adjust **Tuning & Defaults** (with per-key and full restore-default buttons).
- **Mapping menu:** Add/rename/delete floors (**Mapping -> Floor**), run **Map Home** / **Quiet Auto-Map**, **Save Map**, or **Stop Map**.
- **Settings menu:** Choose **UI Theme** (`Auto` / `Dark` / `Light`) and expand **Diagnostics** for version info, sensor badges, **Connect Bridge**, **Undock**, and **Sleep Bridge**.
- **Map tools:** `Select Rooms`, `Navigate`, `Set Pose` (click/tap-and-drag to place and orient the robot), `+ Keep-Out`, `+ Brush-Off`, and `+ Divider` (wall-to-wall polylines). Map orientation (**Rotate** icon) and zoom (`1:1`, `-`, `+`) sit right beside the map.
- **Map layers:** Toggle **Furniture**, **Outlines**, **Live Scan**, **Obstacles**, and expandable **Sensor Diagnostics** layers under **Map Layers & Legend**.
- **Rooms & zones:** Rename rooms with custom colors, run `Preview Path` or `Simulate`, toggle `Options -> Quiet Test` for dry runs, and manage dividers / keep-out / brush-off zones with trash-can delete buttons.
- **Clear Error:** Clearing an error in the Web UI clears the latched add-on fault and sends `#CLEAR_ERR` (or legacy `SetUIError clearall` / Gen2 `GetErr clear`) to the robot when connected.

### 6. Configuration Options

| Option | Default | Description |
|---|---|---|
| `robot_host` | `neato-vacuum.local` | IP or mDNS hostname of the ESPHome Neato device (`vacra-vacuum.local` for the standalone template) |
| `robot_port` | `9100` | TCP port of `vacra_bridge.h` / rooted-vacuum daemon |
| `bridge_switch_entity` | `""` | Optional HA switch toggled on Engage/Disengage; leave blank for standalone always-on TCP:9100 bridges |
| `robot_name` | `Vac'Ra` | Display name in Ingress Web UI and MQTT Discovery |
| `mqtt_prefix` | `vacra` | MQTT topic & entity ID prefix |
| `wheel_base_m` | `0.255` | Robot wheelbase in meters (fallback when no `kinematics.json` exists) |
| `max_linear_vel` | `0.20` | Max linear speed cap (m/s) |
| `max_angular_vel` | `0.75` | Max angular speed cap (rad/s) |
| `dock_wall_target_m` | `0.0` | Optional side reference wall distance (m); `0.0` for open-wall docks |
| `dock_wall_yaw_ref_rad` | `0.0` | Expected angle (rad) of side reference wall when `dock_wall_target_m > 0` |
| `dock_rear_angle_deg` | `180.0` | LiDAR rear center angle (deg) facing the dock back wall |
| `dock_staging_x` | `0.48` | Map X (m) staging pose in front of the dock |
| `dock_staging_y` | `0.0` | Map Y (m) staging pose in front of the dock |
| `dock_staging_yaw` | `0.0` | Map heading (rad) at staging pose facing away from the dock |
| `battery_profile` | `liion_standard` | Battery curve: `liion_standard`, `neato_d3_liion_degraded`, `nimh_gen2`, `custom`, or `raw` |
| `battery_empty_raw_pct` | `10.0` | Raw `FuelPercent` mapped to `0%` for `custom` or custom-range overrides |
| `battery_full_raw_pct` | `100.0` | Raw `FuelPercent` mapped to `100%` for `custom` or custom-range overrides |
| `battery_charge_done_ma` | `300.0` | Max instantaneous charger current (mA) considered full for auto-resume |
| `suction_preset` | `normal` | Cleaning power preset: `eco` (45%/900 RPM), `normal` (65%/1200 RPM), `turbo` (90%/1500 RPM) |
| `side_brush_enabled` | `false` | Engage side brush alongside main brush when supported by bridge |
| `brush_stall_rpm` | `450` | Sustained brush RPM below this triggers entanglement pause/back-off |
| `lds_min_range_m` | `0.16` | Minimum valid LiDAR range (m) |
| `lds_max_range_m` | `5.05` | Maximum valid LiDAR range (m) |
| `terrain_tilt_thresh_deg` | `3.5` | Minimum sustained tilt (deg) before terrain hazard recovery triggers |
| `cliff_sensor_mm` | `80.0` | Drop-sensor threshold (mm) triggering brake/retract and cliff exclusion |
| `robot_backend` | `esp32_bridge` | Common backend transport: `esp32_bridge` (TCP:9100 Protocol v3; aliases `vacra_bridge`, `tcp_bridge`, `rooted_bridge`, `fang_esp32`, `cordysweeps_bridge`) or `ros2_cmd_vel` (auto-selected for `neato_d8_d10`) |
| `chassis_shape` | `d_shape` | Footprint shape: `d_shape`, `round`, or `rect` |
| `chassis_radius_m` | `0.168` | Outer chassis radius (m) when `chassis_shape` is `round` |
| `brush_offset_x_m` | `0.105` | Forward offset (m) of main brush bar from `base_link` (`0.0` for center brush) |
| `brush_width_m` | `0.28` | Effective main brush width (m) |
| `wall_sensor` | `right` | Side wall IR sensor location: `right`, `left`, or `none` |
| `timezone` | `UTC` | IANA timezone name used for local timestamps |

### 7. Multi-Floor, Standalone Docker & Advanced Env Vars

- **Multi-floor:** Manage floors in **Mapping -> Floor -> + Add / Rename / Delete** or via the Home Assistant MQTT `Floor` `select` entity. Each floor isolates its own map, zones, dividers, and dock calibration under `/data/floors/<floor_id>/`.
- **Standalone / Non-HAOS Docker:** Set `MQTT_HOST`, `MQTT_PORT`, `MQTT_USERNAME`, `MQTT_PASSWORD`, and optional `MQTT_TLS=true` / `MQTT_CA_CERTS`. Set `NEATO_STANDBY_TCP_POLL=1` to opt into standby TCP `GetCharger` polling (`0` to disable; auto-enabled on HAOS when `bridge_switch_entity` is empty).
- **Rooted Linux Vacuums:** Run `firmware/rooted_vacuum_bridge/vacra_linux_bridge.py` using `--adapter sysfs --hw-cmd <shim>` (or `--adapter sim` for dry-runs), then select **Vac'Ra Bridge (TCP:9100)** with `bridge_switch_entity: ""`.
- **Generic ROS 2 (`ros2_cmd_vel`):** Optional env vars `NEATO_ROS2_CMD_VEL_TOPIC`, `NEATO_ROS2_ODOM_TOPIC`, `NEATO_ROS2_SCAN_TOPIC`, `NEATO_ROS2_BATTERY_TOPIC`, `NEATO_ROS2_VACUUM_TOPIC`, `NEATO_ROS2_BRUSH_TOPIC`, `NEATO_ROS2_SIDE_BRUSH_TOPIC`, `NEATO_ROS2_BUMPER_TOPIC`, `NEATO_ROS2_CLIFF_TOPIC`, `NEATO_ROS2_WHEEL_DROP_TOPIC`, `NEATO_ROS2_IMU_TOPIC`, `NEATO_ROS2_BRUSH_RPM_TOPIC`, `NEATO_ROS2_DOCK_SERVICE`, `NEATO_ROS2_UNDOCK_SERVICE`, `NEATO_PUBLISH_ODOM_TF=false`, `NEATO_PUBLISH_LASER_TF=false`, and `NEATO_EXPLORE_MAX_S`.

## Attribution & License

- MIT License ([`LICENSE`](https://github.com/Omnipius/vacra/blob/main/LICENSE)).
- Originally inspired by [`vacuula/fang`](https://github.com/vacuula/fang) (formerly `philip2809/neato-brainslug`).
- Third-party dependency notices are listed in [`THIRD_PARTY_NOTICES.md`](https://github.com/Omnipius/vacra/blob/main/THIRD_PARTY_NOTICES.md).
