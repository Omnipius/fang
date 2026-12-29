# CordySweeps Rooted-Vacuum Linux Bridge

A standalone, **zero-Valetudo**, **zero-dependency** Python 3 daemon that speaks the **CordySweeps TCP:9100 Bridge Protocol v3** on rooted Linux robot vacuums (Roborock, Dreame, Xiaomi, Ecovacs, or custom SBC rovers).

No external pip packages, ROS 2 runtime, or Valetudo APIs are required on the vacuum.

## Quick Start

Run directly on the rooted vacuum (or test locally with `--adapter sim`):

```bash
python3 -m firmware.rooted_vacuum_bridge.cordysweeps_linux_bridge \
  --host 0.0.0.0 --port 9100 --adapter sim
```

For real hardware backed by Linux `/sys/class/power_supply` plus your vacuum's native MCU/LiDAR shim:

```bash
python3 -m firmware.rooted_vacuum_bridge.cordysweeps_linux_bridge \
  --host 0.0.0.0 --port 9100 --adapter sysfs \
  --hw-cmd "/usr/local/bin/my_vacuum_shim"
```

## Hardware Shim Contract (`--hw-cmd`)

The bridge exchanges **newline-delimited JSON** over stdin/stdout with `--hw-cmd`.

### Commands Sent to Shim (stdin)

- `{"cmd": "vel", "lin": 0.15, "ang": 0.0}` — wheel velocity (m/s, rad/s)
- `{"cmd": "vac", "pct": 65}` — vacuum suction (0–100%)
- `{"cmd": "brush", "rpm": 1200}` — main brush speed (RPM, 0 = off)
- `{"cmd": "side_brush", "pct": 100}` — side brush duty (0–100%)
- `{"cmd": "lidar", "on": true}` — spin LiDAR on/off
- `{"cmd": "clear_err"}` — clear latched robot fault

### Telemetry Read from Shim (stdout)

- `{"type": "odom", "x": 0.1, "y": 0.0, "th": 0.0, "vx": 0.15, "vth": 0.0}`
- `{"type": "scan", "points": [[0, 1200], [1, 1205], ...]}` (`[deg, dist_mm]`)
- `{"type": "sensors", "bmask": 0, "wheel_drops": false, "cliff": false, "wall_mm": -1, "pitch_deg": 0.0, "roll_deg": 0.0, "vac_rpm": 5800, "brush_rpm": 1200}`
- `{"type": "battery", "fuel_pct": 92.0, "ext_pwr": 0, "charging_active": 0, "vext_v": 0.0}`

`bmask` bit layout: `0=LSIDE`, `1=LFRONT`, `2=RFRONT`, `3=RSIDE`, `4=LLDS`, `5=RLDS`.

## Safety Interlocks

- Wheel and cleaning motor commands are refused whenever `wheel_drops` or `cliff` is active (`#E MOTOR_INTERLOCK ...`, `#E WHEEL_DROP`, `#E CLIFF_HOLD`).
- Active motion immediately halts wheels and motors on client disconnect, `SIGINT`/`SIGTERM`, cliff trigger, or wheel-drop trigger.
- Velocities are clamped to the `#GEOM2` limits sent by CordySweeps.

## CordySweeps Web UI Setup

1. Open **Robot -> Edit / Add Robot** in CordySweeps.
2. Choose **CordySweeps Bridge (TCP:9100 — ESP32 / Rooted Vacuum)**.
3. Set **Host** to the vacuum's IP or hostname and **Port** to `9100`.
4. Leave **Bridge Switch Entity** blank (`""`).

## Example systemd Unit

```ini
[Unit]
Description=CordySweeps Rooted-Vacuum Bridge
After=network-online.target

[Service]
Type=simple
ExecStart=/usr/bin/python3 /opt/cordysweeps/cordysweeps_linux_bridge.py --adapter sysfs --hw-cmd /usr/local/bin/my_vacuum_shim
Restart=on-failure
RestartSec=3

[Install]
WantedBy=multi-user.target
```
