# FAQ & Troubleshooting

## General & Compatibility

### Does Vac'Ra require any cloud service or vendor app?
No. Everything runs locally on your LAN between Home Assistant (or standalone Docker) and the vacuum's TCP:9100 bridge or ROS 2 topics.

### Which Neato models are supported?
- **Gen3 (Botvac D3 / D4 / D5 / D6 / D7 / Connected):** Fully supported via `firmware/esphome/vacra-neato.yaml` (`bridge_gen: "3"`).
- **Gen2 (XV / Botvac 70–85 / D80 / D85):** Experimental support (`bridge_gen: "2"`) with `#CAPS` probing and Gen2 error/motor commands.
- **Gen4 (D8 / D9 / D10):** **Not** supported by the ESP32 UART bridge — its preset is for `ros2_cmd_vel` only.

### How does Vac'Ra differ from Valetudo?
Valetudo replaces the cloud client on rooted Linux vacuums while keeping the manufacturer's onboard SLAM/navigation engine. Vac'Ra runs its own open **ROS 2 Jazzy + Nav2** stack on Home Assistant / Docker, enabling Neato vacuums (via ESP32) and rooted Linux vacuums (via the zero-Valetudo `vacra_linux_bridge.py` daemon) to share the same planner, zone editor, calibration wizard, and UI.

### Can I manage more than one vacuum or floor?
Yes. Add multiple robots under **`Robot → + Add`** and multiple floors under **`Mapping → + Add`**. Each floor keeps isolated maps, zones, dividers, and dock calibration, and each robot keeps independent kinematics, tuning, and default map.

---

## Hardware, Passive FFC Tap & Wi-Fi

### Do I have to install the passive FFC LDS TX tap?
No — it is optional. Without it, Vac'Ra polls `GetLDSScan` over the mainboard UART (~0.9–1.0 Hz). With it, the ESP32 passively decodes the turret's `115200 8N1` stream at **~5 Hz** with zero mainboard UART contention, giving much smoother localization, faster obstacle reactions, and crisper live scan overlays. See [Hardware Installation → Passive FFC LDS TX Tap](installation/hardware.md#real-time-lidar-via-passive-ffc-lds-tx-tap).

### `#CAPS` shows `tap=0` even though I wired the FFC tap. What should I check?
1. Confirm `#define NAV2_LDS_TAP_RX_PIN <gpio>` is in your local header **included before** `vacra_bridge.h`.
2. On 2-UART chips (`ESP32-C6`, `ESP32-C3`, `ESP32-S2`), verify `logger: baud_rate: 0` is set so `UART1` is free.
3. Verify the GPIO supports RX input and is not used by SPI flash (`GPIO16`/`GPIO17` on ESP32-C3!).
4. Check common `GND`, continuity through your `470 Ω – 1 kΩ` series resistor, and that you tapped **LDS TX** (not motor power or RX).

### My ESP32 drops offline or disconnects mid-clean in a far room.
- Check Wi-Fi RSSI in ESPHome / Home Assistant (`sensor.*_wifi_signal`).
- On multi-AP mesh networks where the vacuum sticks to a distant AP, enable `#define NAV2_WIFI_ROAM_ENABLED 1` in your `vacra_local_config.h`.
- Ensure your buck converter delivers ≥ 1 A continuously and try adding a `470–1000 µF` capacitor near the ESP32 supply pins if resets correlate with Wi-Fi TX bursts.
- Tune `wifi: output_power:` (e.g., `15dB`) on ESP32-C6/C3 boards if self-heating or peak current causes instability.
- Note that Vac'Ra distinguishes **TCP silence** (Wi-Fi handoff/roam) from a true mainboard **`UART_DEAD`** fault and retries reconnecting cleanly before aborting a run.

### Can battery percentage show while the Nav2 stack is in standby?
Yes. On standalone always-on TCP:9100 bridges (blank `bridge_switch_entity`), Vac'Ra polls `GetCharger` periodically over TCP in standby so **`Battery`** and **`Docked`** stay live with minimal CPU. When running standalone Docker, set `NEATO_STANDBY_TCP_POLL=1`.

### Why does my degraded Neato D3 battery report 0% early?
Set `battery_profile: "neato_d3_liion_degraded"` (or use `custom` with `battery_empty_raw_pct` / `battery_full_raw_pct`) in add-on options so the curve matches your pack's usable range.

---

## Mapping, Localization & Navigation

### The robot ran onto a floor lamp base or threshold — how does Vac'Ra handle terrain hazards?
Vac'Ra monitors **sustained** disagreement between wheel odometry and LiDAR (plus sustained chassis tilt above `terrain_tilt_thresh_deg`) rather than reacting to single-frame spikes, avoiding false positives while recovering from genuine hang-ups. For persistent problem spots (like wide flat lamp bases or sliding door tracks), add a small **Keep-Out** zone.

### Seasonal items (like a Christmas tree) or moved chairs appear wrong on the map.
- Enable **`Live Scan`** and **`Obstacles`** in **Map Layers & Legend** to see what the robot currently observes.
- Vac'Ra handles minor bumped furniture shifts ephemerally during cleaning and continuously updates transient obstacles without corrupting your saved base map.
- To permanently refresh the map after rearranging a room, run **`Mapping → Quiet Auto-Map`** and click **`Save Map`**.

### The robot's pose drifted or it thinks it's in the wrong spot.
Use **`Set Pose`** above the map: click/tap and hold at the robot's real location, drag to aim its heading arrow, and release to re-seed localization. When returning to its charger (external power detected), Vac'Ra assumes the robot is back on its calibrated dock pose and performs a gentle relocalization after undocking.

### Why did the add-on show obstacles right next to the dock right after starting?
This typically happens if the robot's seeded dock pose doesn't match the map's saved `dock_calibration.json`. Make sure you completed a **`Map Home`** / **`Quiet Auto-Map`** save from the dock (or keep the dock firmly against the wall in the same spot) so the calibrated dock pose matches reality.

---

## Cleaning & Zones

### How do I protect tasseled runner rugs or low fringe?
Draw a **`+ Brush-Off`** polygon over the rug. Vac'Ra pauses the main brush inside that polygon while keeping suction and navigation active so it still crosses and vacuums without tangling tassels.

### Why did the brush stop with a stall fault?
If sustained brush RPM falls below `brush_stall_rpm` (default `450`), Vac'Ra pauses/backs off to prevent motor damage. Clear hair, socks, or rug fringe, then click **`Clear Error`** in the Web UI (which clears both the add-on fault and the error on the robot).

### How do I test a new map or divider without making noise?
Expand **`Rooms → Options`** and enable **`Quiet Test (Vacuum & Brush OFF)`** before starting a room clean.

---

## Upgrading & Migration

### I previously installed `neato_nav2` from `Omnipius/fang`. How do I migrate to `vacra`?
1. Your GitHub repo redirect keeps `Omnipius/fang` working temporarily, while the canonical store URL is now **`https://github.com/Omnipius/vacra`** (add-on slug: **`vacra`**).
2. **Map mirror folder:** Vac'Ra defaults to `/config/vacra/` (`/homeassistant/vacra/` inside the container). If `/config/vacra/` does not exist yet and `/config/neato_nav2/` is present, `run.sh` automatically falls back to `/homeassistant/neato_nav2/` until you move it (`mv /config/neato_nav2 /config/vacra`).
3. **Preserve your Home Assistant automations:** When switching add-on slugs or repository URLs, set `mqtt_prefix` in the new add-on's **Configuration** tab to your **previous prefix** (e.g., `slugo_nav2` or `neato_nav2`) so all existing `vacuum.*`, `button.*`, and `sensor.*` entity IDs stay identical.
4. **Browser preferences:** UI theme and map rotation `localStorage` keys remain compatible across upgrades.
