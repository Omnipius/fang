# Configuration Reference

Vac'Ra splits settings into two layers:

1. **Add-on Options** (`vacra/config.yaml`) — Connection, MQTT, dock defaults, battery profile, and startup fallback defaults.
2. **Per-Robot Tuning & Calibration** (`Robot → Tuning & Defaults` / `Robot → Calibrate`) — Stored independently for each robot profile in `/data/robots.json` and `/data/kinematics.json` (mirrored to `/config/vacra/kinematics.json`).

---

## Add-on Options (`vacra/config.yaml`)

| Option | Default | Schema / Values | Description |
|---|---|---|---|
| `robot_host` | `neato-vacuum.local` | `str` | IP or mDNS hostname of the ESP32 or rooted vacuum (`vacra-vacuum.local` for `vacra-neato.yaml`) |
| `robot_port` | `9100` | `int(1,65535)` | TCP port of `vacra_bridge.h` or `vacra_linux_bridge.py` |
| `bridge_switch_entity` | `""` | `str?` | Optional legacy HA switch toggled on Connect/Sleep; leave blank for standalone always-on TCP:9100 bridges |
| `robot_name` | `Vac'Ra` | `str` | Display name in the Ingress Web UI and MQTT Discovery |
| `mqtt_prefix` | `vacra` | `str` | MQTT topic & Home Assistant entity ID prefix |
| `robot_backend` | `esp32_bridge` | `esp32_bridge`, `ros2_cmd_vel` *(aliases: `vacra_bridge`, `tcp_bridge`, `rooted_bridge`, `fang_esp32`, `cordysweeps_bridge`)* | Transport backend; auto-selected as `ros2_cmd_vel` for `neato_d8_d10` |
| `chassis_shape` | `d_shape` | `d_shape`, `round`, `rect` | Robot footprint geometry |
| `chassis_radius_m` | `0.168` | `float(0.08,0.40)` | Outer chassis radius (m) when `chassis_shape` is `round` |
| `wheel_base_m` | `0.255` | `float(0.15,0.45)` | Fallback wheelbase (m) before calibration is saved |
| `brush_offset_x_m` | `0.105` | `float(-0.20,0.25)` | Forward offset (m) of the main brush bar from `base_link` (`0.0` for center brush) |
| `brush_width_m` | `0.28` | `float(0.08,0.50)` | Effective main brush width (m) |
| `wall_sensor` | `right` | `right`, `left`, `none` | Side wall IR sensor location |
| `max_linear_vel` | `0.20` | `float(0.05,0.50)` | Max linear speed cap (m/s) |
| `max_angular_vel` | `0.75` | `float(0.20,2.00)` | Max angular speed cap (rad/s) |
| `dock_wall_target_m` | `0.0` | `float(0.0,1.5)` | Optional side reference wall distance (m); `0.0` for open-wall docks |
| `dock_wall_yaw_ref_rad` | `0.0` | `float(-3.15,3.15)` | Expected angle (rad) of side reference wall when `dock_wall_target_m > 0` |
| `dock_rear_angle_deg` | `180.0` | `float(0.0,360.0)` | LiDAR rear center angle (deg) facing the dock back wall |
| `dock_staging_x` | `0.48` | `float(-1.5,1.5)` | Map X (m) staging pose in front of the dock |
| `dock_staging_y` | `0.0` | `float(-1.5,1.5)` | Map Y (m) staging pose in front of the dock |
| `dock_staging_yaw` | `0.0` | `float(-3.15,3.15)` | Map heading (rad) at the staging pose facing away from the dock |
| `battery_profile` | `liion_standard` | `liion_standard`, `neato_d3_liion_degraded`, `nimh_gen2`, `custom`, `raw` | Battery percentage calibration curve (see below) |
| `battery_empty_raw_pct` | `10.0` | `float(0.0,90.0)` | Raw `FuelPercent` mapped to `0%` for `custom` / range overrides |
| `battery_full_raw_pct` | `100.0` | `float(10.0,100.0)` | Raw `FuelPercent` mapped to `100%` for `custom` / range overrides |
| `battery_charge_done_ma` | `300.0` | `float(10.0,1500.0)` | Max instantaneous charger current (mA) considered full for auto-resume |
| `suction_preset` | `normal` | `eco`, `normal`, `turbo` | Default cleaning power (`eco` 45%/900 RPM, `normal` 65%/1200 RPM, `turbo` 90%/1500 RPM) |
| `side_brush_enabled` | `false` | `bool` | Engage side brush alongside main brush when supported by bridge |
| `brush_stall_rpm` | `450` | `int(50,1500)` | Sustained brush RPM below this triggers entanglement pause/back-off |
| `lds_min_range_m` | `0.16` | `float(0.05,0.50)` | Minimum valid LiDAR range (m) |
| `lds_max_range_m` | `5.05` | `float(1.5,15.0)` | Maximum valid LiDAR range (m) |
| `terrain_tilt_thresh_deg` | `3.5` | `float(2.0,12.0)` | Sustained tilt (deg) before terrain-hazard recovery triggers |
| `cliff_sensor_mm` | `80.0` | `float(30.0,300.0)` | Drop-sensor threshold (mm) triggering brake/retract and cliff exclusion |
| `timezone` | `UTC` | `str` | IANA timezone name for local timestamps |

---

## Per-Robot Tuning Schema (`Robot → Tuning & Defaults`)

Every robot profile stores its own overrides with per-row **Reset** and **Restore All Defaults** buttons:

| Group | Key | Label | Range / Options | Default |
|---|---|---|---|---|
| **Planning** | `lane_spacing_m` | Lane Spacing | `0.12 – 0.35 m` | `0.19 m` *(preset-dependent)* |
| **Planning** | `wall_clearance_m` | Wall Clearance | `0.01 – 0.12 m` | `0.025 m` |
| **Planning** | `edge_clearance_m` | Edge Pass Clearance | `0.005 – 0.08 m` | `0.020 m` |
| **Planning** | `leg_clearance_m` | Chair-Leg Clearance | `0.005 – 0.08 m` | `0.020 m` |
| **Driving** | `max_linear_vel` | Max Drive Speed | `0.05 – 0.50 m/s` | `0.20 m/s` |
| **Driving** | `max_angular_vel` | Max Turn Speed | `0.20 – 2.00 rad/s` | `0.75 rad/s` |
| **Driving** | `edge_linear_vel` | Edge Follow Speed | `0.04 – 0.30 m/s` | `0.12 m/s` |
| **Driving** | `stop_dist_mm` | Wheel Stop Buffer | `0 – 5 mm` | `1 mm` (`0` for Gen2/XV) |
| **Driving** | `suction_preset` | Suction Preset | `eco`, `normal`, `turbo` | `normal` |
| **Sensors** | `cliff_sensor_mm` | Cliff Threshold | `30.0 – 300.0 mm` | `80.0 mm` |
| **Sensors** | `lds_min_range_m` | LiDAR Min Range | `0.05 – 0.50 m` | `0.16 m` |
| **Sensors** | `lds_max_range_m` | LiDAR Max Range | `1.5 – 15.0 m` | `5.05 m` |
| **Sensors** | `brush_stall_rpm` | Brush Stall RPM | `50 – 1500 rpm` | `450 rpm` |
| **Sensors** | `terrain_tilt_thresh_deg` | Terrain Tilt Limit | `2.0 – 12.0 deg` | `3.5 deg` |
| **Sensors** | `side_brush_enabled` | Side Brush Installed | `bool` | `false` *(preset-dependent)* |

---

## Battery Profiles

| Profile | Best For |
|---|---|
| `liion_standard` | Healthy Li-Ion packs (Neato Gen3 D3–D7, modern vacuums) |
| `neato_d3_liion_degraded` | Aged Neato D3 packs where voltage/fuel drops sharply under load |
| `nimh_gen2` | NiMH packs in Neato Gen2 / XV vacuums |
| `custom` | Linear mapping from `battery_empty_raw_pct` → `0%` and `battery_full_raw_pct` → `100%` |
| `raw` | Reports the vacuum's raw `FuelPercent` unmodified |

---

## Advanced Environment Variables

### Standalone Docker / Telemetry

| Variable | Description |
|---|---|
| `NEATO_DATA_DIR` | Writable persistence root (default `/data`) |
| `NEATO_HA_MIRROR_DIR` | Map & kinematics mirror folder (default `/homeassistant/vacra`, with automatic read fallback to `/homeassistant/neato_nav2` if `/homeassistant/vacra` does not exist yet) |
| `NEATO_STANDBY_TCP_POLL` | Set `1` to enable standby TCP `GetCharger` polling on standalone Docker (`0` to disable; auto-enabled on HAOS when `bridge_switch_entity` is empty) |
| `NEATO_ESPHOME_HTTP_SWITCH` | Set `1` to enable legacy ESPHome port-80 HTTP switch fallback |
| `MQTT_HOST`, `MQTT_PORT`, `MQTT_USERNAME`, `MQTT_PASSWORD` | Broker settings when running outside HAOS Supervisor |
| `MQTT_TLS`, `MQTT_CA_CERTS` | Enable TLS and optional custom CA bundle for MQTT |
| `NEATO_EXPLORE_MAX_S` | Optional maximum duration cap (seconds) for autonomous exploration |

### ROS 2 `/cmd_vel` Environment Variables

Used only when `robot_backend` is `ros2_cmd_vel`:

- **Core:** `NEATO_ROS2_CMD_VEL_TOPIC`, `NEATO_ROS2_ODOM_TOPIC`, `NEATO_ROS2_SCAN_TOPIC`, `NEATO_ROS2_BATTERY_TOPIC`
- **Motors:** `NEATO_ROS2_VACUUM_TOPIC`, `NEATO_ROS2_BRUSH_TOPIC`, `NEATO_ROS2_SIDE_BRUSH_TOPIC`
- **Safety & Sensors:** `NEATO_ROS2_BUMPER_TOPIC`, `NEATO_ROS2_CLIFF_TOPIC`, `NEATO_ROS2_WHEEL_DROP_TOPIC`, `NEATO_ROS2_IMU_TOPIC`, `NEATO_ROS2_BRUSH_RPM_TOPIC`
- **Docking Services:** `NEATO_ROS2_DOCK_SERVICE`, `NEATO_ROS2_UNDOCK_SERVICE`
- **TF Publishing:** `NEATO_PUBLISH_ODOM_TF=false`, `NEATO_PUBLISH_LASER_TF=false`
