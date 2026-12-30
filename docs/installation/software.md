# Software Installation Guide

Vac'Ra runs in four deployment modes using one unified codebase. Most Home Assistant users should choose **Option 1 (Home Assistant OS Add-on)**.

---

## Option 1: Home Assistant OS Add-on *(Recommended)*

### Prerequisites

- **Home Assistant OS** (or Supervised) running on `amd64` or `aarch64`
- **Mosquitto broker** (or any MQTT broker configured in Home Assistant's MQTT integration) for auto-discovered entities
- Your vacuum already flashed and reachable on TCP port `9100` (see [Hardware Installation](hardware.md))

### Step-by-Step

1. In Home Assistant, go to **Settings → Add-ons → Add-on Store → ⋮ → Repositories**.
2. Add the official repository URL:

    ```text
    https://github.com/Omnipius/vacra
    ```

3. Refresh the store, find **Vac'Ra** (`slug: vacra`), and click **Install**.
4. Open the **Configuration** tab and set at least:
   - `robot_host`: IP address or mDNS hostname of your ESP32 / rooted vacuum (e.g., `10.5.20.125` or `vacra-vacuum.local`)
   - `robot_name`: Friendly name shown in the Web UI and MQTT Discovery (e.g., `Vac'Ra` or your robot's name)
   - `mqtt_prefix`: MQTT topic & entity ID prefix (default `vacra`; **preserve your existing value** if migrating automations from an earlier install)
   - `bridge_switch_entity`: Leave blank (`""`) for standalone `vacra-neato.yaml` and rooted Linux bridges
5. Toggle **Show in sidebar** ON, enable **Start on boot**, and click **Start**.
6. Click **Vac'Ra** in the Home Assistant sidebar (Ingress port `8099`) to open the Web UI.

See [Configuration Reference](configuration.md) for every add-on option and per-robot tuning setting.

---

## Option 2: Standalone / Non-HAOS Docker

If you run Home Assistant Container (without Supervisor) or want to host Vac'Ra on a standalone Linux server, build the image directly from `vacra/Dockerfile`:

```bash
git clone https://github.com/Omnipius/vacra.git
cd vacra
docker build -t vacra ./vacra
```

Example `docker-compose.yml`:

```yaml
services:
  vacra:
    image: vacra
    container_name: vacra
    restart: unless-stopped
    ports:
      - "8099:8099"
    environment:
      NEATO_HOST: "192.168.1.50"
      NEATO_PORT: "9100"
      NEATO_ROBOT_NAME: "Vac'Ra"
      NEATO_MQTT_PREFIX: "vacra"
      NEATO_STANDBY_TCP_POLL: "1"
      MQTT_HOST: "192.168.1.10"
      MQTT_PORT: "1883"
      MQTT_USERNAME: "mqtt_user"
      MQTT_PASSWORD: "mqtt_password"
      # Optional TLS:
      # MQTT_TLS: "true"
      # MQTT_CA_CERTS: "/certs/ca.crt"
    volumes:
      - ./data:/data
      - ./ha_config/vacra:/homeassistant/vacra
```

!!! warning "Do Not Expose Port 8099 Publicly"
    When running outside Home Assistant Ingress, place port `8099` behind an authenticated reverse proxy or VPN — Vac'Ra itself relies on the network/proxy layer for authentication. See [`SECURITY.md`](https://github.com/Omnipius/vacra/blob/main/SECURITY.md).

---

## Option 3: Rooted Linux Vacuums (Zero-Valetudo)

For rooted Linux robot vacuums (Roborock, Dreame, Xiaomi, Ecovacs, or custom SBC rovers), Vac'Ra includes a standalone, zero-dependency Python 3 daemon speaking **TCP:9100 Bridge Protocol v3**:

[`firmware/rooted_vacuum_bridge/vacra_linux_bridge.py`](https://github.com/Omnipius/vacra/blob/main/firmware/rooted_vacuum_bridge/README.md)

No Valetudo APIs, pip packages, or ROS 2 runtime are required on the vacuum itself.

### 1. Test Locally with the Simulator Adapter

```bash
python3 -m firmware.rooted_vacuum_bridge.vacra_linux_bridge \
  --host 0.0.0.0 --port 9100 --adapter sim
```

### 2. Deploy on the Vacuum with a Hardware Shim

Implement a small executable speaking newline-delimited JSON on stdin/stdout (`--hw-cmd`), then run:

```bash
python3 -m firmware.rooted_vacuum_bridge.vacra_linux_bridge \
  --host 0.0.0.0 --port 9100 --adapter sysfs \
  --hw-cmd "/usr/local/bin/my_vacuum_shim"
```

Example `systemd` unit (`/etc/systemd/system/vacra-bridge.service`):

```ini
[Unit]
Description=Vac'Ra Rooted-Vacuum Bridge
After=network-online.target

[Service]
Type=simple
ExecStart=/usr/bin/python3 /opt/vacra/vacra_linux_bridge.py --adapter sysfs --hw-cmd /usr/local/bin/my_vacuum_shim
Restart=on-failure
RestartSec=3

[Install]
WantedBy=multi-user.target
```

See the full [stdin/stdout JSON contract](https://github.com/Omnipius/vacra/blob/main/firmware/rooted_vacuum_bridge/README.md) for all commands (`vel`, `vac`, `brush`, `side_brush`, `lidar`, `clear_err`) and telemetry frames (`odom`, `scan`, `sensors`, `battery`).

### 3. Connect in the Vac'Ra Web UI

1. Open **Robot → + Add** (or **Edit**).
2. Select **Transport Backend → Vac'Ra Bridge (TCP:9100)**.
3. Set **Host / IP** to the vacuum's IP and **Port** to `9100`.
4. Leave **Bridge Switch Entity** blank (`""`).

---

## Option 4: Generic ROS 2 `/cmd_vel` Robots

If your robot already exposes standard ROS 2 topics (including **Neato D8–D10** or custom ROS 2 bases):

1. Set `robot_backend: "ros2_cmd_vel"` in the add-on options (or select **ROS 2 Transport (`/cmd_vel`)** in **Robot → Add / Edit**).
2. Configure optional topic/service environment variables (see [Configuration Reference](configuration.md#ros-2-cmd_vel-environment-variables)) to match your robot's graph:
   - Core topics: `NEATO_ROS2_CMD_VEL_TOPIC`, `NEATO_ROS2_ODOM_TOPIC`, `NEATO_ROS2_SCAN_TOPIC`, `NEATO_ROS2_BATTERY_TOPIC`
   - Optional motors & sensors: `NEATO_ROS2_VACUUM_TOPIC`, `NEATO_ROS2_BRUSH_TOPIC`, `NEATO_ROS2_SIDE_BRUSH_TOPIC`, `NEATO_ROS2_BUMPER_TOPIC`, `NEATO_ROS2_CLIFF_TOPIC`, `NEATO_ROS2_WHEEL_DROP_TOPIC`, `NEATO_ROS2_IMU_TOPIC`, `NEATO_ROS2_BRUSH_RPM_TOPIC`
   - Optional docking services: `NEATO_ROS2_DOCK_SERVICE`, `NEATO_ROS2_UNDOCK_SERVICE`
   - TF control: set `NEATO_PUBLISH_ODOM_TF=false` or `NEATO_PUBLISH_LASER_TF=false` if your robot already broadcasts those transforms.

---

## Next Step

Continue to **[First Run & Calibration](../user-guide/first-run.md)** to calibrate your robot's geometry and create your first floorplan map.
