# First Run & Calibration

Once your hardware is wired and the Vac'Ra add-on is running, follow this checklist to get your first accurate map and clean run.

---

## 1. Verify Standby Telemetry

Open **Vac'Ra** from the Home Assistant sidebar with the robot sitting squarely on its charging dock:

- The header badges should show **`Docked`** and **`Battery: ...%`**.
- Vac'Ra stays in low-CPU **Standby** mode and polls charger state directly over TCP:9100 without waking Nav2.
- If you installed the passive **FFC LDS TX tap**, you can check **`Settings → Diagnostics → Connect Bridge`** briefly to confirm `lds_hz` (~4.5–5.0 Hz) and `lds_source: tap`, then click **`Sleep Bridge`** before calibrating.

---

## 2. Calibrate Robot Kinematics

Accurate calibration ensures tight wall-following, reliable door clearance, and true straight-line room stripes.

Open **`Robot → Calibrate`**:

1. Confirm your **Model Preset**, **Chassis Shape** (`D-Shape`, `Round`, or `Square / Rectangle`), and **Wall Sensor** (`Right`, `Left`, or `None`).
2. Either click **`Auto-Calibrate All`** or step through the 4-step wizard:
   1. **Side Wall Flush** — Place the robot's sensor side flat against a smooth wall and click **`Measure Side`**.
   2. **Front Bumper Flush** — Place the front edge flat against a wall and click **`Measure Front`**.
   3. **Back Edge Flush** — Place the back edge flat against a wall and click **`Measure Rear`**.
   4. **360° Clear-Floor Spin** — Ensure ~1 m of clear floor around the robot and click **`Run 360° Spin`** (~36 seconds).
3. Click **`Save Step Measurements`** to persist `/data/kinematics.json` (mirrored to `/config/vacra/kinematics.json`).

Vac'Ra automatically sends `#GEOM2` (or legacy `#GEOM` on older firmware) to the bridge on every `#AUTO ON` handshake — no firmware recompile required.

!!! tip "Manual Calibration"
    Expand **Manual Calibration Values** in the calibration dialog to inspect or enter exact wheelbase, chassis extents, LiDAR X/Y offset, brush width/offset, wall sensor zero offset, or LiDAR spin direction (`CW`).

---

## 3. Map Your Home (or Import an Existing Map)

Place the robot securely on its charging dock with interior doors propped open and loose cables/rugs picked up.

Open **`Mapping`**:

- **`Map Home`** — Standard SLAM mapping run starting from the dock.
- **`Quiet Auto-Map`** — Runs Nav2 + parallel `slam_toolbox` to map quietly (or refine your active floor's 2 cm map).
- When finished (or returned to dock), click **`Save Map`** to persist `map.pgm`, `map.yaml`, `map_lidar`, `map_ir`, `furniture_outlines.json`, `sensor_features.json`, and initial `dock_calibration.json` into `/config/vacra/`.

### Importing an Existing ROS Map

Already have a ROS `map.pgm` and `map.yaml`?

1. Copy `map.pgm` and `map.yaml` (ensure `image: map.pgm` inside `map.yaml`) into `/config/vacra/` (or `/config/vacra/<floor_id>/` for secondary floors).
2. Restart the **Vac'Ra** add-on — it detects the changed SHA-256 hash automatically and imports the map cleanly.

---

## 4. Split Rooms, Add Zones & Verify

1. Select **`+ Divider`** above the map and trace wall-to-wall polylines (2+ points, click **`Save Zone`**) to separate open-plan areas. Endpoints automatically snap to nearby walls.
2. In the **Rooms** list, click **`Rename`** to give each room a clear name and custom color.
3. Add **`+ Keep-Out`** polygons over sliding door tracks, stairs, or delicate areas, and **`+ Brush-Off`** polygons over tasseled runner rugs.
4. Click **`Preview Path`** or **`Simulate`** to inspect the planned route before moving the robot.

---

## 5. Run a Quiet Test Dry Run

Before your first live vacuuming job:

1. Expand **`Rooms → Options`** and check **`Quiet Test (Vacuum & Brush OFF)`**.
2. Select one room (or `Clean All`) and run it while supervising.
3. Watch how the robot undocks, turns around furniture, tracks the live scan overlay, and docks back cleanly.
4. Uncheck **`Quiet Test`** when you're ready for full autonomous cleaning.
