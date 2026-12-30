# Security & Safety Policy

## Local-First Security Model

Vac'Ra is designed to run entirely on your local network with **zero cloud dependencies** and **zero telemetry**:

- **Home Assistant Ingress (`:8099`):** On Home Assistant OS, access to the Web UI is mediated by Home Assistant's authenticated Ingress proxy. Do not expose container port `8099` directly to the public internet.
- **TCP:9100 Bridge Protocol:** The onboard ESP32 (`vacra_bridge.h`) and rooted-vacuum Linux daemon listen on LAN TCP port `9100` without TLS or user authentication for low-latency control. Keep your vacuum and controller on a trusted local LAN or isolated IoT VLAN (with firewall rules allowing only the Vac'Ra host to reach port `9100`).
- **Secrets Management:** Store Wi-Fi credentials, ESPHome OTA passwords, API encryption keys, and MQTT credentials in `secrets.yaml`, Home Assistant add-on options, or environment variables — never commit them to Git, issue reports, or PR logs.
- **Central Libraries & Backups:** When diagnosing issues, redact tokens, passwords, and public IP addresses before sharing logs.

## Reporting a Vulnerability

If you discover a security vulnerability in Vac'Ra, please report it privately rather than opening a public issue:

- Use **GitHub Private Vulnerability Reporting** (`Security → Advisories → Report a vulnerability`) on [github.com/Omnipius/vacra](https://github.com/Omnipius/vacra/security/advisories).
- Include the affected component (add-on web server, MQTT bridge, ESP32 firmware, rooted-vacuum daemon), version or commit hash, reproduction steps, and potential impact.

We will acknowledge reports promptly and coordinate a fix before public disclosure.

## Physical Robotics & Electrical Safety

Vac'Ra controls physical motorized appliances, high-current Li-Ion/NiMH battery packs, and spinning brushes:

- **Disconnect the battery** before opening a vacuum, soldering wires, or inserting FFC tap adapters.
- **Verify all voltages and pinouts with a multimeter** before connecting an ESP32 — Neato internal rails include battery voltage (`~12–16.8 V`) that will immediately destroy a `3.3 V` microcontroller if miswired.
- **Never rely solely on software Keep-Out zones for stairs or drop-offs.** Verify physical cliff sensors are clean and functional before unattended runs.
- **Supervise first runs** after wiring changes, firmware updates, calibration edits, or major map changes. Keep hands, loose cables, and pets clear of wheels, brushes, and suction intakes.
- **Use a `Quiet Test` dry run** (`Rooms → Options → Quiet Test`) when validating new maps, dividers, or tuning parameters.
