# Architecture & Protocol Reference

Vac'Ra separates **always-on lightweight management** from **on-demand ROS 2 Jazzy + Nav2 execution**, allowing it to run comfortably on Home Assistant OS hardware (including Raspberry Pi / x86 mini-PCs) with near-zero idle CPU.

---

## Process Lifecycle

```mermaid
flowchart TB
  subgraph Container["Vac'Ra Container (vacra/Dockerfile)"]
    WEB["web_status.py (24/7, :8099)\nIngress UI • REST API • Zones • Multi-Robot\nMQTT Discovery • Standby Charger Polling"]
    NAV2["On-Demand ROS 2 Jazzy + Nav2 Stack\nvacra_driver.py • AMCL / slam_toolbox\nNav2 Planner & Controller • Coverage Planner"]
    WEB <-->|"Internal HTTP :8098\n& Lifecycle Control"| NAV2
  end
  HA["Home Assistant Core\n(Ingress + MQTT)"] <--> WEB
  NAV2 <-->|"TCP :9100 (Protocol v3)\nor ROS 2 /cmd_vel"| ROBOT["ESP32 / Rooted Vacuum /\nROS 2 Robot"]
```

- **Standby mode:** Only `web_status.py` runs. Nav2 and `slam_toolbox` are stopped. Battery & docked state remain fresh via periodic TCP `GetCharger` polling (or legacy HA switch sensors).
- **Active mode:** Starting a clean, navigate, mapping run, auto-calibration, or **Connect Bridge** launches the ROS 2 Jazzy + Nav2 stack with dynamically generated footprint, TF, and LiDAR range parameters from `/data/kinematics.json` and the active robot's tuning overrides.

---

## Map Layers & Persistence

All persistent state lives under `/data` (with floorplan and kinematics mirrored to `/config/vacra/`):

| File | Purpose |
|---|---|
| `map.pgm` / `map.yaml` | Primary occupancy grid used for Nav2 costmaps and coverage planning |
| `map.raw.pgm` / `map_display.pgm` | Raw SLAM output and cleaned display rendering |
| `map_lidar.pgm` / `map_ir.pgm` / `map_aux.npz` | Separate LiDAR and IR/bump sensor evidence layers |
| `sensor_features.json` | World-meter confirmed overhangs, passthrough/glass features, and IR biases |
| `furniture_outlines.json` | Detected rectangular/tripod furniture footprints |
| `dock_calibration.json` | Calibrated dock pose and approach geometry per floor |
| `zones.json` | Cleaning rooms, wall-to-wall polylines, Keep-Out & Brush-Off polygons |
| `kinematics.json` | Active robot geometry, LiDAR offsets, wall sensor zero, blind sectors |
| `robots.json` | Multi-robot profiles, model presets, default maps, and tuning overrides |
| `floors.json` | Floor index and active floor ID |

External map imports placed in `/config/vacra/` (or `/config/vacra/<floor_id>/`) are detected automatically via SHA-256 hashing of `map.pgm` + `map.yaml` across both `run.sh` and Python (`web/paths.py`).

---

## TCP:9100 Bridge Protocol v3

Both the ESP32 firmware (`firmware/esp32_bridge/vacra_bridge.h`) and the rooted-vacuum Linux daemon (`firmware/rooted_vacuum_bridge/vacra_linux_bridge.py`) speak the same line-oriented ASCII protocol over TCP port `9100`:

| Command | Purpose |
|---|---|
| `#PING` | Keepalive / connectivity probe (`#PONG`) |
| `#CAPS` | Reports bridge capabilities (`gen`, `tap`, `proto`, optional sensors, roaming) |
| `#GEOM2 ...` *(fallback `#GEOM`)* | Sends calibrated kinematics and speed limits after `#AUTO ON` |
| `#AUTO ON` / `#AUTO OFF` | Enters/exits autonomous pure-pursuit control mode |
| `#PASSIVE ON` / `#PASSIVE OFF` | Low-impact streaming mode for mapping and live diagnostics |
| `#SIDE_BRUSH 0\|1` | Toggles side brush when supported |
| `#CLEAR_ERR` | Clears latched hardware/UI error (falls back to `SetUIError clearall` or Gen2 `GetErr clear`) |
| `#ROAM_CHECK` | Cooldown-gated proactive AP scan check (when roaming is enabled) |
| `GetCharger` | Direct charger/battery/external-power telemetry |

---

## Safety Interlocks

- **Hardware deadman watchdog:** `15 s` (`DEADMAN_MS = 15000`) stops wheels and cleaning motors if host commands cease.
- **Wheel-drop & cliff interlocks:** Immediately halt wheels and motors (`#E WHEEL_DROP`, `#E CLIFF_HOLD`, `#E MOTOR_INTERLOCK`) and retract away from drops.
- **Bumper arc back-off & brush-stall detection:** Recovers from obstacles and pauses/backs off when brush RPM stays below `brush_stall_rpm`.
- **Sustained terrain-hazard detection:** Requires persistent odometry-vs-LiDAR mismatch (ignoring transient spikes and a brief post-undock grace window) or sustained tilt above `terrain_tilt_thresh_deg` before triggering recovery.
- **Atomic writes & corrupt-file refusal:** State JSON and map pairs are written atomically (`.tmp` + rename), and corrupt `zones.json` / `robots.json` / `floors.json` fail closed rather than silently overwriting user data.
- **Disconnect handling:** Client disconnect, `SIGINT`, or `SIGTERM` immediately halts motion on both ESP32 and rooted-vacuum bridges.
