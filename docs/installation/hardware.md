# Hardware Installation Guide

This guide covers connecting a supported robot vacuum to **Vac'Ra** using an onboard **ESP32 UART bridge** (Neato Gen3 and experimental Gen2), including the **passive FFC LDS TX tap** that unlocks real-time ~5 Hz LiDAR scanning.

!!! danger "Electrical & Battery Safety"
    - **Disconnect the vacuum battery** before opening the chassis, soldering leads, or inserting ribbon adapters.
    - **Verify every rail and pin with a multimeter** before connecting an ESP32. Neato internal wiring carries raw battery voltage (~12–16.8 V) and 5 V rails that will permanently destroy a 3.3 V microcontroller if miswired.
    - Never tie two outputs together. Confirm ground continuity and 3.3 V logic levels before powering on.
    - Exact internal connector pinouts and ribbon layouts vary across Neato hardware revisions — always verify against your specific unit's PCB markings and service references.

---

## Supported Hardware Matrix

| Platform | Transport | Bridge Setting | Notes |
|---|---|---|---|
| **Neato Botvac D3 / D4 / D5 / D6 / D7 / Connected** (Gen3) | ESP32 UART → TCP:9100 | `bridge_gen: "3"` | Primary supported platform; supports optional passive FFC LDS TX tap |
| **Neato XV / Botvac 70–85 / D80 / D85** (Gen2) | ESP32 UART → TCP:9100 | `bridge_gen: "2"` | Experimental; uses `#CAPS` probing and Gen2 `GetErr clear` / `SetMotor ... 0` handling |
| **Rooted Linux Vacuums** (Roborock, Dreame, Xiaomi, Ecovacs, SBC) | Linux daemon → TCP:9100 | `vacra_linux_bridge.py` | No ESP32 required; see [Software Installation](software.md#option-3-rooted-linux-vacuums-zero-valetudo) |
| **Generic ROS 2 Robots** | ROS 2 topics/services | `ros2_cmd_vel` | Standard `/cmd_vel`, `/odom`, `/scan`, `/battery_state` |
| **Neato D8 / D9 / D10** (Gen4) | `ros2_cmd_vel` only | N/A | Not supported by the ESP32 UART bridge |

---

## Bill of Materials (ESP32 Bridge)

- **ESP32 development board** running ESP-IDF (see board matrix below)
- **Step-down (buck) converter** (regulated 5 V or 3.3 V output matching your ESP32 board's input pin, rated ≥ 1 A for Wi-Fi TX spikes) if powering from the vacuum's internal rail
- **Fine-gauge hookup wire** (e.g., 28–30 AWG silicone wire) and heat-shrink tubing / Kapton tape
- **Micro-USB / USB-C data cable** for initial flashing
- **Optional — Passive FFC LDS TX Tap parts** (for ~5 Hz real-time LiDAR):
  - Inline FFC/FPC breakout adapter board & short matching ribbon cable (same pitch, pin count, and contact side as your vacuum's LDS ribbon) **or** fine magnet wire for a direct pad tap
  - `470 Ω – 1 kΩ` current-limiting series resistor (strongly recommended for electrical isolation)
  - Digital multimeter (continuity & DC voltage check)

---

## Choosing an ESP32 Board

Vac'Ra provides ready-made board presets under [`firmware/esphome/boards/`](https://github.com/Omnipius/vacra/tree/main/firmware/esphome/boards):

| Board Preset | Chip | Hardware UARTs | Notes |
|---|---|---|---|
| `boards/esp32c6.yaml` *(default)* | ESP32-C6 (e.g., Seeed XIAO ESP32-C6) | 2 HP UARTs (`UART0`, `UART1`) | Compact, Wi-Fi 6, enables `CONFIG_ESP_BROWNOUT_DET_LVL_SEL_7`. Keep `logger: baud_rate: 0` so `UART1` stays free for the FFC tap |
| `boards/esp32s3.yaml` | ESP32-S3 | 3 HP UARTs (`UART0`–`UART2`) | Plenty of RAM/flash and an extra UART; verify GPIO assignments for your specific board |
| `boards/esp32c3.yaml` | ESP32-C3 | 2 HP UARTs (`UART0`, `UART1`) | **Important:** Override `uart_tx` / `uart_rx` in `vacra-neato.yaml` — `GPIO16`/`GPIO17` are SPI flash pins on ESP32-C3 (use e.g. `GPIO21`/`GPIO20`) |
| `boards/esp32.yaml` | Classic ESP32 | 3 HP UARTs (`UART0`–`UART2`) | Well-supported and inexpensive; double-check brownout stability with Wi-Fi TX bursts |

!!! tip "2-UART Chips & Console Logging"
    On 2-UART chips (`ESP32-C6`, `ESP32-C3`, `ESP32-S2`), `vacra-neato.yaml` sets `logger: baud_rate: 0` so logs use USB-Serial-JTAG / Wi-Fi instead of claiming a hardware UART. This leaves `UART1` free for the optional passive FFC LDS TX tap.

---

## Mainboard UART & Power Wiring (Generic)

Vac'Ra communicates with the Neato mainboard over its **service/CLI UART (`115200 8N1`)**, using the same text command interface traditionally accessed over USB serial:

| Signal | Vacuum Side | ESP32 Side | Notes |
|---|---|---|---|
| **Power** | Regulated internal rail → buck converter | `5V` (board regulator) or regulated `3.3V` | Rated ≥ 1 A to avoid brownouts during Wi-Fi transmit bursts; verify polarity with a multimeter |
| **Ground** | Common `GND` | `GND` | Must be shared with mainboard (and LDS tap if used) |
| **Mainboard TX → ESP RX** | Mainboard UART `TX` (`3.3 V` TTL) | `uart_rx` (default `GPIO17` on template) | Confirm voltage does not exceed `3.3 V` |
| **Mainboard RX ← ESP TX** | Mainboard UART `RX` (`3.3 V` TTL) | `uart_tx` (default `GPIO16` on template) | Swap TX/RX if `#PING` works but `GetCharger` times out |

!!! warning "Verify Before Closing the Shell"
    - Confirm there is no unintended continuity between power, ground, and UART lines before reconnecting the battery.
    - Insulate the ESP32 and buck converter with Kapton tape or a printed mount so vibrations cannot short exposed pads against metal brackets or motor housings.
    - Avoid placing the Wi-Fi antenna directly against large metal shields, the battery pack, or motor cans — route or orient the board for clear RF egress through the plastic top shell.

---

## Real-Time LiDAR via Passive FFC LDS TX Tap

The **passive FFC LDS TX tap** is one of the highest-impact hardware upgrades you can make on a Neato vacuum running Vac'Ra.

### Why Use the FFC Tap?

| Scan Source | Typical Scan Rate | Mainboard UART Contention | Localization & Obstacle Reaction |
|---|---|---|---|
| **CLI `GetLDSScan` polling** *(default, no tap)* | `~0.9–1.0 Hz` (`LDS_COOLDOWN_MS = 1050 ms`) | High — competes with wheel odometry, bumper, and motor commands on the same serial link | Slower AMCL updates and delayed dynamic obstacle detection while turning or driving |
| **Passive FFC LDS TX tap** *(opt-in)* | **`~5 Hz` real-time** | **Zero** — sniffs the turret's native serial output directly | Smooth SLAM/AMCL tracking, faster obstacle reaction, cleaner live scan overlay, and lower mainboard serial load |

### How the Tap Works

The Neato spinning LDS turret streams distance packets continuously over its ribbon cable (FFC) to the mainboard as **`115200 8N1` binary frames** (`0xFA` sync byte, 22-byte packets, 90 packets per 360° revolution). Vac'Ra's ESP32 bridge listens passively to **only the LDS TX line** and decodes full 360° scans directly in RAM — never transmitting onto the ribbon and never altering how the mainboard drives the turret motor.

```mermaid
flowchart LR
  TURRET["Neato LDS Turret"] -->|"FFC Ribbon\n(Power, Motor, LDS TX 115200 8N1)"| MB["Neato Mainboard"]
  TURRET -.->|"Passive RX-Only Tap\n(Inline FFC Breakout +\n470 Ω–1 kΩ Resistor)"| ESP["ESP32 Free UART\n(UART1 or UART2 RX)"]
  ESP -.->|"Shared GND"| MB
  ESP <-->|"CLI UART\n115200 8N1"| MB
```

### Physical Tap Approaches

1. **Inline FFC breakout / extender adapter *(recommended, non-destructive)*:**
   - Measure your LDS ribbon's pin count, pitch (e.g., 0.5 mm or 1.0 mm), and contact orientation (same-side vs. opposite-side contacts).
   - Insert a matching inline FFC extender/breakout board between the LDS cable and the mainboard connector so all original conductors pass straight through untouched.
   - Identify the **`LDS TX`** conductor on your specific revision using continuity and oscilloscope/logic-analyzer/voltage verification (**never assume pin numbers across revisions**).
   - Solder a fine lead from that breakout pad through a **`470 Ω – 1 kΩ` series resistor** to your ESP32's free UART RX GPIO.
2. **Direct fine-wire tap *(advanced)*:**
   - Carefully tap the `LDS TX` test pad or connector leg on the mainboard/adapter board using fine magnet wire, secured with Kapton tape and strain relief, through the same `470 Ω – 1 kΩ` series resistor.

### Electrical & Firmware Isolation Guarantees

Vac'Ra's tap driver (`firmware/esp32_bridge/parts/10_lds_tap_and_transport.h`) is built to stay strictly non-invasive:

- **RX-only pin mapping:** Calls `uart_set_pin(port, UART_PIN_NO_CHANGE, rx_gpio, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE)` — the ESP32 never configures a TX pin on the tap UART.
- **High-impedance input:** Sets `gpio_set_pull_mode(rx_gpio, GPIO_FLOATING)` so the ESP32 does not pull the LDS TX line up or down.
- **Zero `UART0` hijacking:** Probes for a free high-performance UART (`UART_NUM_1`, or `UART_NUM_2` on chips with >2 UARTs) and refuses to install if none is free.
- **Automatic fallback:** If the tap is disabled (`-1`), disconnected, or stops sending valid checksummed packets, Vac'Ra automatically falls back to CLI `GetLDSScan` polling so your robot keeps working.

### Enabling the Tap in ESPHome

Create a small local header next to your ESPHome config (for example, `vacra_local_config.h`) and include it **before** `vacra_bridge.h`:

```cpp
// vacra_local_config.h
#pragma once

// Replace with the free RX-capable GPIO wired to your passive FFC LDS TX tap.
// Default when unset is -1 (disabled, uses CLI GetLDSScan).
#define NAV2_LDS_TAP_RX_PIN 21
```

Reference it in `vacra-neato.yaml`:

```yaml
esphome:
  name: ${name}
  includes:
    - vacra_local_config.h
    - ../esp32_bridge/vacra_bridge.h
```

!!! note "Optional Compile-Time Flags"
    In the same `vacra_local_config.h`, you can also set:
    - `#define NAV2_WIFI_ROAM_ENABLED 1` — proactive AP roaming on multi-AP mesh networks (off by default).
    - `#define NAV2_SIDE_BRUSH_ENABLED 1` — force side-brush capability if your unit has one and auto-probe misses it.
    - `#define NAV2_BRIDGE_GEN 2` — set experimental Gen2 defaults at compile time (also configurable via `bridge_gen: "2"` in YAML).

---

## Flashing ESPHome

1. Copy [`firmware/esphome/vacra-neato.yaml`](https://github.com/Omnipius/vacra/blob/main/firmware/esphome/vacra-neato.yaml), the matching board file under `firmware/esphome/boards/`, and [`firmware/esp32_bridge/vacra_bridge.h`](https://github.com/Omnipius/vacra/blob/main/firmware/esp32_bridge/vacra_bridge.h) into your ESPHome config directory (adjust the `includes:` path if you place `vacra_bridge.h` in the same folder).
2. Add your secrets to `secrets.yaml` (never commit `secrets.yaml`):

    ```yaml
    wifi_ssid: "YourWiFi"
    wifi_password: "YourWiFiPassword"
    neato_vacuum_ota: "YourOTAPassword"
    neato_vacuum_api: "<base64-encryption-key>"
    ```

3. Select your board package under `packages:` (and override `uart_tx` / `uart_rx` on ESP32-C3 or custom wiring).
4. Set `bridge_gen: "3"` for Gen3 (or `"2"` for experimental Gen2).
5. Flash via USB for the first install (subsequent updates work wirelessly via OTA):

    ```bash
    esphome run vacra-neato.yaml
    ```

6. Add the device in Home Assistant (**Settings → Devices & Services → ESPHome**) and note its IP address or mDNS name (`vacra-vacuum.local` by default).

---

## Smoke-Testing Over TCP:9100

Before starting a cleaning job, verify the ESP32 bridge responds cleanly over TCP port `9100` (example using `nc` / `netcat` from your LAN):

```text
#PING
#CAPS
GetCharger
```

Expected responses:

- `#PING` → `#PONG`
- `#CAPS` → capability line including `gen=3` (or `gen=2`), **`tap=1`** (if the passive FFC tap initialized successfully, otherwise `tap=0`), and `proto=3`
- `GetCharger` → charger telemetry lines including `FuelPercent,...` and `ExtPwrPresent,1` (when docked)

Once Vac'Ra is running, open **Settings → Diagnostics** in the Web UI (with the bridge connected) and confirm:

- With FFC tap enabled: `lds_source` shows `tap` and `lds_hz` sits around **`4.5–5.0 Hz`**.
- Without FFC tap: `lds_source` uses CLI `GetLDSScan` around **`~0.9–1.0 Hz`**.

---

## Wi-Fi Stability & Brownout Tips

- **Power & brownouts:** The `esp32c6.yaml` preset sets `CONFIG_ESP_BROWNOUT_DET_LVL_SEL_7: "y"` to reduce spurious brownout resets during Wi-Fi spikes. If your ESP32 reboots when the vacuum motors or Wi-Fi start up, add a bulk capacitor (`470–1000 µF` low-ESR) near the ESP32's 5 V/3.3 V input and check buck converter current headroom.
- **Mesh Wi-Fi roaming:** If your vacuum roams far across multiple APs and clings to a weak one, enable `#define NAV2_WIFI_ROAM_ENABLED 1` in `vacra_local_config.h`.
- **TX power:** If an ESP32-C6 or ESP32-C3 struggles with power spikes or self-heating near the shell, tune `wifi: output_power:` (e.g., `15dB`) in your ESPHome YAML.
