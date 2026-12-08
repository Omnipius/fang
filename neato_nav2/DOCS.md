# Neato ROS 2 Nav2 Add-on Documentation

This add-on pairs Home Assistant OS (`ROS 2 Jazzy` + `Nav2`) with the onboard ESP32 smooth motion controller (`config/comp/nav2_tcp_bridge.h`) for local autonomous navigation, Keep-Out zones, room-by-room boustrophedon cleaning, and gentle LIDAR-assisted docking on Neato Gen3 vacuums running **fang**.

## Architecture

1. **ESP32 Onboard Bridge (`config/comp/nav2_tcp_bridge.h` + `config/comp/gen3-nav2.yaml`)**
   - Listens on TCP port `9100` when the Home Assistant `Nav2 Bridge` diagnostic switch is enabled.
   - Polls Neato UART (`GetMotors`, `GetDigitalSensors`, `GetAnalogSensors`, `GetCharger`, `GetLDSScan`) over `uart_bus` (`8192`-byte RX buffer).
   - Supports `#PASSIVE ON` telemetry streaming during native stock `Clean House` mapping runs without taking over motor control.
   - Runs onboard differential pure-pursuit path tracking with slew-rate acceleration limits, 7-arc local LIDAR obstacle swerving, `TRANSIT` vs `CLEAN` clearance profiles, `#EDGE` right-wall-hugging perimeter mode, 4-second deadman watchdog, front bumper arc back-off, wheel-snag / rear-collision clearing, and gentle two-stage wiggle docking.

2. **ROS 2 Jazzy + Nav2 Add-on (`neato_nav2/`)**
   - `web_status.py` (Ingress port `8099`): Container entrypoint keeping Ingress UI, Map Home controls, zone editor, perimeter+stripe coverage path preview, and MQTT Discovery available 24/7 with near-zero idle CPU. Launches ROS 2 (`nav` or `mapping`) on demand and returns to standby on disengage/save (or after 120 s idle).
   - `nav2_launch.py` / `nav2_params.yaml`: On-demand Nav2 launch starting `map_server`, `filter_mask_server`, `costmap_filter_info_server`, `amcl`, `planner_server`, and `lifecycle_manager` under CycloneDDS (`ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`), tuned for tight vacuum wall/corner/gap clearance (`inflation_radius: 0.24`, `cost_scaling_factor: 9.0`).
   - `mapping_launch.py` / `slam_params.yaml`: On-demand `slam_toolbox` mapping launch (`POST /api/mapping/start` -> **Save Map** saves `map.{pgm,yaml}` and auto-estimates dock calibration).
   - `neato_driver.py`: Bridges ESP32 telemetry/scans into `/scan`, `/odom`, `odom -> base_link` TF, exposes standard Nav2 `/navigate_to_pose` action & `/goal_pose` topic compatibility, executes global `ComputePathToPose` planning with 4-tier automatic recovery, and orchestrates LIDAR docking.
   - `coverage_planner.py`: Generates tight perimeter edge loops (`edge`) followed by interior boustrophedon stripes (`stripe`) per room while respecting walls and Keep-Outs.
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

### 3. Map Your Home (or Supply an Existing Map)

A blank `160x160` placeholder map (`0.05 m/px`, origin `[-4.0, -4.0, 0.0]`) is bundled so the stack boots cleanly out of the box.

- **Option A — Built-in "Map Home" (`slam_toolbox` + Stock House Clean):**
  1. Place your Neato on its dock (`odom` origin `(0, 0, 0)` starts on the dock).
  2. Open the add-on Ingress UI and click **Map Home** (`POST /api/mapping/start`). The Neato runs a native `Clean House` cycle while the ESP32 streams LIDAR and odometry passively (`#PASSIVE ON`) into `slam_toolbox`.
  3. Watch the live map fill in, then click **Save Map** (`POST /api/mapping/save`) once complete (or after it returns to dock). This saves `/config/neato_nav2/map.{pgm,yaml}` and computes initial dock wall calibration (`/data/dock_calibration.json`).

- **Option B — Supply an Existing ROS Floorplan Map:**
  1. Place your `map.pgm` and `map.yaml` inside Home Assistant's config directory at:
     - `/config/neato_nav2/map.pgm`
     - `/config/neato_nav2/map.yaml` (ensure `image: map.pgm` is set inside `map.yaml`)
  2. Restart the **Neato ROS 2 Nav2** add-on. On startup, `run.sh` copies `/homeassistant/neato_nav2/map.{pgm,yaml}` into `/data/maps/` automatically.

### 4. Calibrate Robot Kinematics (Recommended for New Models / Units)

Different Neato models (D3, D5, D7, Botvac Connected) and aftermarket casters, bumpers, or LIDAR mounts vary slightly in axle-to-turret offset, wheel track width, front/rear overhang, and right-wall IR sensor zero point. Calibrating once during onboarding eliminates corner clipping on wall approaches, asymmetric wall-hugging drift, and inaccurate arc-clearance predictions.

1. Make sure **Nav2 / cleaning is idle** (`Disengage` first if engaged).
2. Open the add-on Ingress UI and click **Calibrate** (or drive via the REST API `/api/calibration*`) to run the **4-step guided sequence** using raw UART (`TestMode On`, vacuum/brush off):
   - **Step 1 — Right Side Flush** (`POST /api/calibration/step` `{"step": "right_wall"}`): Place the robot's right side flat against a smooth wall (`0 mm` gap) to measure `wall_sensor_zero_mm`.
   - **Step 2 — Front Bumper Flush** (`{"step": "front_wall"}`): Place the flat front bumper flush against a wall to measure `turret_to_front_m` from LIDAR rays within `±20°` of `0°`.
   - **Step 3 — Back Edge Flush** (`{"step": "rear_wall"}`): Place the back edge flush against a wall. Where direct `180°` rays hit the LIDAR minimum-range blind zone (`< 140 mm`), oblique rays (`110°–164°`, `196°–250°`) automatically solve `turret_to_rear_m` via `-dist * cos(deg)`.
   - **Step 4 — 360° Clear-Floor Spin** (`{"step": "spin"}`): Set the robot in clear floor space (`~0.5 m` radius clearance) near room walls. The robot steps through 12 in-place increments (`~360°`, aborting automatically if any bumper or wheel-drop triggers), runs point-to-line ICP against the global scan cloud plus a 4-parameter circle least-squares fit, and solves exact `wheel_base_m`, `laser_x_offset`, `laser_y_offset`, LDS chirality, `d_front_x`, `d_rear_r`, and `d_corner_swing_r`. Verify **Fit RMS `<= 10 mm`** (`~2.5–3.5 mm` typical).
3. Click **Save & Apply (#GEOM)** (`POST /api/calibration/apply`) to persist `/data/kinematics.json` (mirrored to `/config/neato_nav2/kinematics.json` when present).
   - **Zero-recompile live apply:** `neato_driver.py` automatically sends `#GEOM <wheel_base_m> <d_front_x> <d_half_w> <d_rear_r> <laser_x_offset> <wall_sensor_zero_mm>` right after every `#AUTO ON` handshake, so calibrated geometry takes effect immediately without rebuilding ESPHome firmware.
   - **Optional C++ update:** Click **Show C++ Snippet** in the wizard to copy `DEFAULT_*` values back into `config/comp/nav2_tcp_bridge.h` if you want them baked into future builds.
   - **Reference calibrated Botvac D3 (`Slugo`) values:** `wheel_base_m = 0.2555 m`, `d_front_x = 0.1525 m`, `d_half_w = 0.1680 m`, `d_rear_r = 0.1836 m`, `laser_x_offset = -0.0929 m`, `wall_sensor_zero_mm = 50.0 mm` (`turret_to_front_m = 0.2454 m`, `turret_to_rear_m = 0.0907 m`, `fit4 RMS = 2.86 mm`).

### 5. Configuration Options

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
