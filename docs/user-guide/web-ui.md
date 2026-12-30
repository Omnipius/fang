# Web UI Guide

Vac'Ra's Web UI runs inside Home Assistant's **Ingress** sidebar (`:8099`) and adapts cleanly between wide desktop screens and mobile phones (with `44px` touch targets, organized button grids, and scalable map labels).

---

## Header Bar & Menus

At the top of the screen:

- **Status badges:** Live robot status (`Docked`, `Standby`, `Cleaning`, `Paused`, `Returning`, `Error`) and **Battery** percentage (plus `(Charging)` or `(Docked)` when external power is present).
- **`Robot` menu:** Switch active robot, **`+ Add` / `Edit` / `Delete`** robot profiles, pick **Default Map**, and open **`Calibrate`** or **`Tuning & Defaults`**.
- **`Mapping` menu:** Manage floors (**`Floor`**, **`+ Add` / `Rename` / `Delete`**), launch **`Map Home`** or **`Quiet Auto-Map`**, **`Save Map`**, or **`Stop Map`**.
- **`Settings` menu:** Choose **UI Theme** (`Auto`, `Dark`, `Light`) and expand **`Diagnostics`** for add-on version, sensor badges, motion status, **`Connect Bridge`**, **`Undock`**, and **`Sleep Bridge`**.

---

## Map Tools & Controls

All map interaction controls sit directly above the map canvas:

| Mode | Action |
|---|---|
| **`Select Rooms`** | Tap/click rooms to toggle cleaning selection; tap/click dividers, Keep-Out, or Brush-Off zones to highlight them in both the map and sidebar list |
| **`Navigate`** | Click or tap any open floor spot to send the robot to that point |
| **`Set Pose`** | Click/tap and hold to place the robot preview on the map, move/drag to rotate its heading arrow, and release to confirm its pose and orientation |
| **`+ Keep-Out`** | Draw a 3+ point polygon the robot must avoid completely (e.g., door tracks, cables, stairs) |
| **`+ Brush-Off`** | Draw a 3+ point polygon where the main brush pauses while suction & driving continue (e.g., tasseled rugs) |
| **`+ Divider`** | Draw a 2+ point wall-to-wall polyline to split a room into separate selectable rooms |

Directly beside/below the mode buttons sit the **orientation & zoom controls**:

- **Rotate icon button:** Rotates the map view 90° clockwise with upright labels (preference saved in your browser).
- **`1:1`:** Resets zoom to fit the map cleanly inside the viewport.
- **`-` / `100%` / `+`:** Zoom out, live zoom percentage, and zoom in.

Desktop mouse-wheel zoom anchors on your cursor position, and mobile pinch-to-zoom anchors on your fingers while keeping zoomed scrolling responsive.

---

## Map Layers & Legend

Expand **`Map Layers & Legend`** below the map to toggle overlays (enabled by default):

| Layer | Purpose |
|---|---|
| **Furniture** | Detected chair/table leg points |
| **Outlines** | Inferred rectangular/tripod furniture footprints |
| **Live Scan** | Real-time LiDAR hits overlaid onto the map (updates continuously at ~5 Hz with the FFC tap) |
| **Obstacles** | Dynamically tracked temporary obstacles detected during cleaning |

Expand **`Sensor Diagnostics`** inside the legend to inspect low-level mapping layers (`LiDAR`, `IR + LiDAR`, `IR Only`, `Glass`, `Low / Bump`, `Recessed`).

---

## Mission Controls, Rooms & Zones

- **Safety & mission bar:** **`Pause` / `Resume`**, **`Stop`**, and **`Return to Dock`** stay prominently positioned above the room list.
- **Rooms:**
  - **`Select All`** header checkbox toggles every room cleanly.
  - Click **`Rename`** on any room to change its name **and** choose from preset color swatches or a custom color picker.
  - **`Preview Path`** computes and overlays the planned boustrophedon stripes.
  - **`Simulate`** runs a kinematic simulation preview of the planned route.
  - **`Clean Selected`** / **`Clean All`** dispatch the mission.
  - **`Options → Quiet Test (Vacuum & Brush OFF)`** runs a silent dry run for testing maps and routes.
- **Room Dividers, Keep-Out Zones & Brush-Off Zones:**
  - Clicking a row highlights the matching divider or polygon on the map (and vice versa).
  - Click **`Edit`** on any room divider to drag points, click a segment or **`+`** handle to add points, click past either end to extend the polyline, or select a point and press **`Remove Point`** / **`Delete`** / right-click to remove it (minimum 2 points), then **`Save Changes`** without deleting the divider.
  - Keep-Out and Brush-Off rows include **`Rename`**, **`ON`/`OFF`** toggle, and a **trash-can delete icon**.

---

## Fault Banner & Error Clearing

If the robot or add-on latches a fault (wheel drop, bumper stall, cliff hold, brush stall, UART error), a red **FAULT** banner appears with a diagnostic hint. Clicking **`Clear Error`** clears the latched add-on fault **and** sends `#CLEAR_ERR` (or legacy `SetUIError clearall` / Gen2 `GetErr clear`) to clear the error on the robot itself when connected.

Your robot's last known position on the map is preserved across stop, pause, and error states so you can diagnose or recover without losing context.
