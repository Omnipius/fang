# Multi-Floor & Multi-Robot Management

Vac'Ra supports multi-story homes and multiple robots from a single Home Assistant add-on instance.

---

## Multi-Floor Support

Each floor is completely isolated with its own:

- Navigation map (`map.pgm`, `map.yaml`, `map.raw.pgm`, `map_display.pgm`)
- Sensor layers (`map_lidar`, `map_ir`, `map_aux.npz`, `sensor_features.json`)
- Detected furniture outlines (`furniture_outlines.json`)
- Rooms, dividers, Keep-Out zones, and Brush-Off zones (`zones.json`)
- Dock pose & calibration (`dock_calibration.json`)

### Managing Floors in the Web UI

Open **`Mapping`**:

- **Switch active floor:** Select from the **`Floor`** dropdown (unavailable while a mission, mapping run, or calibration is active).
- **Add floor:** Click **`+ Add`**, enter a name (e.g., `Upstairs`, `Basement`), then map or import a floorplan.
- **Rename floor:** Click **`Rename`**.
- **Delete floor:** Click **`Delete`** and choose any inactive floor.

You can also switch floors from Home Assistant using the auto-discovered **`Floor` `select` entity** (`select.<mqtt_prefix>_floor`).

### Storage & Mirror Layout

- **Main floor (`main_floor`):** Mirrored directly at `/config/vacra/` (`/homeassistant/vacra/` inside the container).
- **Additional floors (`<floor_id>`):** Mirrored at `/config/vacra/<floor_id>/`.

To supply an existing ROS map for a secondary floor, copy `map.pgm` and `map.yaml` into `/config/vacra/<floor_id>/` and restart Vac'Ra or switch floors.

---

## Multi-Robot Profiles

Manage one or more vacuums under **`Robot`**:

- **Switch active robot:** Choose from **`Active Robot`**. Switching stops any running stack first, swaps connection target/backend, resets cached standby battery telemetry, updates kinematics & tuning, and switches to that robot's **Default Map** if configured.
- **Add / Edit / Delete:** Use **`+ Add`**, **`Edit`**, and **`Delete`** to configure each robot's:
  - **Name** (displayed in UI and MQTT Discovery)
  - **Model Preset**
  - **Transport Backend** (`Vac'Ra Bridge (TCP:9100)` or `ROS 2 Transport (/cmd_vel)`)
  - **Host / IP** and **Port** (`9100` for TCP bridge)
  - **Bridge Switch Entity** (optional; leave blank for standalone always-on bridges)
  - **Default Map** (floor automatically activated when selecting this robot)

### Supported Vacuum Model Presets

| Preset ID | Label | Shape | Wall Sensor | Side Brush Default | Backend |
|---|---|---|---|---|---|
| `neato_d3_d7` | Neato Botvac D3-D7 | `d_shape` | `right` | Off | `esp32_bridge` |
| `neato_d5_d7_sb` | Neato Botvac D5-D7 w/ Side Brush | `d_shape` | `right` | On | `esp32_bridge` |
| `neato_d8_d10` | Neato Botvac D8-D10 | `d_shape` | `right` | On | `ros2_cmd_vel` *(only)* |
| `neato_xv` | Neato XV Series | `d_shape` | `right` | Off (`stop_dist_mm=0`) | `esp32_bridge` |
| `generic_round` | Generic Round LiDAR Vacuum | `round` | `none` | On | `esp32_bridge` / `ros2_cmd_vel` |
| `generic_rect` | Square / Rectangular Vacuum | `rect` | `right` | On | `esp32_bridge` / `ros2_cmd_vel` |
| `custom` | Custom / Manual | `d_shape` | configurable | Off | configurable |

### Per-Robot Calibration & Tuning

- **Chassis Shapes:** Full support for **D-Shape**, **Round**, and **Square / Rectangle** footprints — Nav2 polygons, preview hulls, and clearance checks adapt automatically.
- **Calibrate:** Run **`Auto-Calibrate All`**, the 4-step guided wizard, **`Load Model Defaults`**, or enter exact **Manual Calibration Values**.
- **Tuning & Defaults:** Open **`Robot → Tuning & Defaults`** to adjust lane spacing, clearances, drive/turn speeds, wheel stop buffer, suction preset, cliff/LiDAR/tilt/brush-stall thresholds, and side-brush toggle — with both per-parameter and **`Restore All Defaults`** buttons.

See [Configuration Reference](../installation/configuration.md#per-robot-tuning-schema-robot-tuning-defaults) for every tunable key and valid range.
