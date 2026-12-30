# Home Assistant Integration

Vac'Ra publishes full **Home Assistant MQTT Discovery** entities using your configured `mqtt_prefix` (default `vacra`; replace `<prefix>` below with your add-on option value).

---

## Discovered Entities

| Domain & Entity ID | Name | Purpose |
|---|---|---|
| `vacuum.<prefix>` | *(Robot Name)* | Start, stop, pause, return to dock, fan speed (`eco` / `normal` / `turbo`) |
| `sensor.<prefix>_state` | State | Detailed runtime state + JSON attributes |
| `sensor.<prefix>_battery` | Battery | Calibrated battery percentage (`%`); updates on dock even in standby |
| `binary_sensor.<prefix>_docked` | Docked | `ON` when external charger power or charging is active |
| `binary_sensor.<prefix>_error` | Fault | Diagnostic `problem` sensor (`ON` when a fault is latched) |
| `button.<prefix>_clean_all` | Clean All Zones | Dispatches a full clean of all rooms on the active floor |
| `button.<prefix>_clean_<room_id>` | Clean `<Room>` | One button per room; auto-refreshes when rooms are split or renamed |
| `button.<prefix>_stop` | Stop | Immediately stops active cleaning, navigation, and motors |
| `button.<prefix>_dock` | Return to Dock | Sends the robot back to its charging dock |
| `button.<prefix>_clear_error` | Clear Error | Diagnostic button clearing both add-on and robot faults |
| `switch.<prefix>_keepout_<id>` | *(Keep-Out Name)* | Enables/disables each Keep-Out zone |
| `switch.<prefix>_brush_off_<id>` | *(Brush-Off Name)* | Enables/disables each Brush-Off zone |
| `select.<prefix>_floor` | Floor | Switches the active floor (when multiple floors exist) |

---

## Dashboard Card Examples

### Vacuum Control Card

```yaml
type: entities
title: Vac'Ra
entities:
  - entity: vacuum.vacra
  - entity: sensor.vacra_battery
  - entity: binary_sensor.vacra_docked
  - entity: binary_sensor.vacra_error
  - entity: button.vacra_clean_all
  - entity: button.vacra_stop
  - entity: button.vacra_dock
  - entity: button.vacra_clear_error
```

### Quick Room Buttons Grid

```yaml
type: grid
columns: 2
square: false
cards:
  - type: button
    entity: button.vacra_clean_kitchen
    name: Clean Kitchen
    icon: mdi:silverware-fork-knife
  - type: button
    entity: button.vacra_clean_living_room
    name: Clean Living Room
    icon: mdi:sofa
```

---

## Automation Recipes

### Scheduled Weekday Kitchen Clean

```yaml
alias: Vac'Ra - Weekday Kitchen Clean
trigger:
  - platform: time
    at: "09:30:00"
condition:
  - condition: time
    weekday: [mon, wed, fri]
  - condition: state
    entity_id: binary_sensor.vacra_docked
    state: "on"
  - condition: numeric_state
    entity_id: sensor.vacra_battery
    above: 60
action:
  - service: button.press
    target:
      entity_id: button.vacra_clean_kitchen
mode: single
```

### Fault Notification Alert

```yaml
alias: Vac'Ra - Fault Alert
trigger:
  - platform: state
    entity_id: binary_sensor.vacra_error
    to: "on"
action:
  - service: notify.notify
    data:
      title: "Vac'Ra Needs Attention"
      message: "Fault detected while {{ states('sensor.vacra_state') }}. Open Vac'Ra to inspect or clear the error."
mode: single
```

### Away-Mode Whole-Home Clean

```yaml
alias: Vac'Ra - Clean While Away
trigger:
  - platform: state
    entity_id: group.household
    to: "not_home"
    for:
      minutes: 15
condition:
  - condition: state
    entity_id: vacuum.vacra
    state: "docked"
  - condition: numeric_state
    entity_id: sensor.vacra_battery
    above: 70
action:
  - service: button.press
    target:
      entity_id: button.vacra_clean_all
mode: single
```
