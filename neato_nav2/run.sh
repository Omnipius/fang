#!/usr/bin/env bash
set -eo pipefail

source /opt/ros/jazzy/setup.bash
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export PYTHONUNBUFFERED=1

mkdir -p /data/maps

# Allow users to supply a custom floorplan map under /config/neato_nav2/ (mounted at /homeassistant/neato_nav2/)
if [ -f /homeassistant/neato_nav2/map.pgm ] && [ -f /homeassistant/neato_nav2/map.yaml ]; then
    HA_MAP_CHANGED=0
    if ! cmp -s /homeassistant/neato_nav2/map.pgm /data/maps/map.pgm || ! cmp -s /homeassistant/neato_nav2/map.yaml /data/maps/map.yaml; then
        HA_MAP_CHANGED=1
    fi
    cp -f /homeassistant/neato_nav2/map.pgm /data/maps/map.pgm
    cp -f /homeassistant/neato_nav2/map.yaml /data/maps/map.yaml
    if [ -f /homeassistant/neato_nav2/map_display.pgm ]; then
        cp -f /homeassistant/neato_nav2/map_display.pgm /data/maps/map_display.pgm
    fi
    for extra in map_lidar.pgm map_lidar.yaml map_ir.pgm map_ir.yaml map_aux.npz sensor_features.json map.posegraph map.data; do
        if [ -f "/homeassistant/neato_nav2/${extra}" ]; then
            cp -f "/homeassistant/neato_nav2/${extra}" "/data/maps/${extra}"
        elif [ "${extra}" = "map_aux.npz" ] && [ "${HA_MAP_CHANGED}" = "1" ]; then
            rm -f "/data/maps/map_aux.npz"
        fi
    done
    if [ -f /homeassistant/neato_nav2/dock_calibration.json ]; then
        if [ ! -f /data/dock_calibration.json ] || [ "${HA_MAP_CHANGED}" = "1" ] || [ /homeassistant/neato_nav2/dock_calibration.json -nt /data/dock_calibration.json ]; then
            cp -f /homeassistant/neato_nav2/dock_calibration.json /data/dock_calibration.json
        fi
    elif [ "${HA_MAP_CHANGED}" = "1" ]; then
        rm -f /data/dock_calibration.json
    fi
    if [ -f /homeassistant/neato_nav2/map.raw.pgm ]; then
        cp -f /homeassistant/neato_nav2/map.raw.pgm /data/maps/map.raw.pgm
    else
        cp -f /homeassistant/neato_nav2/map.pgm /data/maps/map.raw.pgm
    fi
else
    for f in map.pgm map.yaml; do
        if [ ! -f "/data/maps/${f}" ]; then
            cp -f "/app/maps/${f}" "/data/maps/${f}"
        fi
    done
fi

for f in keepout_mask.pgm keepout_mask.yaml; do
    if [ ! -f "/data/maps/${f}" ]; then
        cp -f "/app/maps/${f}" "/data/maps/${f}"
    fi
done

if [ -f /data/options.json ]; then
    export NEATO_HOST="$(jq -r '.robot_host // "192.168.1.100"' /data/options.json)"
    export NEATO_PORT="$(jq -r '.robot_port // 9100' /data/options.json)"
    export NEATO_BRIDGE_SWITCH="$(jq -r '.bridge_switch_entity // ""' /data/options.json)"
    export NEATO_ROBOT_NAME="$(jq -r '.robot_name // "Neato Nav2"' /data/options.json)"
    export NEATO_MQTT_PREFIX="$(jq -r '.mqtt_prefix // "neato_nav2"' /data/options.json)"
    export NEATO_WHEEL_BASE="$(jq -r '.wheel_base_m // 0.255' /data/options.json)"
    export NEATO_MAX_LIN="$(jq -r '.max_linear_vel // 0.20' /data/options.json)"
    export NEATO_MAX_ANG="$(jq -r '.max_angular_vel // 0.75' /data/options.json)"
    export NEATO_DOCK_WALL_TARGET_M="$(jq -r '.dock_wall_target_m // 0.0' /data/options.json)"
    export NEATO_DOCK_WALL_YAW_REF="$(jq -r '.dock_wall_yaw_ref_rad // 0.0' /data/options.json)"
    export NEATO_DOCK_REAR_ANGLE_DEG="$(jq -r '.dock_rear_angle_deg // 180.0' /data/options.json)"
    export NEATO_DOCK_STAGING_X="$(jq -r '.dock_staging_x // 0.48' /data/options.json)"
    export NEATO_DOCK_STAGING_Y="$(jq -r '.dock_staging_y // 0.0' /data/options.json)"
    export NEATO_DOCK_STAGING_YAW="$(jq -r '.dock_staging_yaw // 0.0' /data/options.json)"
    export NEATO_BATT_PROFILE="$(jq -r '.battery_profile // "neato_d3_liion_degraded"' /data/options.json)"
    export NEATO_BATT_EMPTY_RAW_PCT="$(jq -r '.battery_empty_raw_pct // 40.0' /data/options.json)"
    export NEATO_BATT_FULL_RAW_PCT="$(jq -r '.battery_full_raw_pct // 100.0' /data/options.json)"
    export NEATO_BATT_CHARGE_DONE_MA="$(jq -r '.battery_charge_done_ma // 300.0' /data/options.json)"
    export NEATO_SUCTION_PRESET="$(jq -r '.suction_preset // "normal"' /data/options.json)"
    export NEATO_SIDE_BRUSH_ENABLED="$(jq -r '.side_brush_enabled // false' /data/options.json)"
    export NEATO_BRUSH_STALL_RPM="$(jq -r '.brush_stall_rpm // 450' /data/options.json)"
    export NEATO_LDS_MIN_RANGE_M="$(jq -r '.lds_min_range_m // 0.16' /data/options.json)"
    export NEATO_LDS_MAX_RANGE_M="$(jq -r '.lds_max_range_m // 5.05' /data/options.json)"
    export NEATO_TERRAIN_TILT_DEG="$(jq -r '.terrain_tilt_thresh_deg // 3.5' /data/options.json)"
    export NEATO_CLIFF_THRESH_MM="$(jq -r '.cliff_sensor_mm // 80.0' /data/options.json)"
    export NEATO_ROBOT_BACKEND="$(jq -r '.robot_backend // "fang_esp32"' /data/options.json)"
    export NEATO_CHASSIS_SHAPE="$(jq -r '.chassis_shape // "d_shape"' /data/options.json)"
    export NEATO_CHASSIS_RADIUS_M="$(jq -r '.chassis_radius_m // 0.168' /data/options.json)"
    export NEATO_BRUSH_OFFSET_X_M="$(jq -r '.brush_offset_x_m // 0.105' /data/options.json)"
    export NEATO_BRUSH_WIDTH_M="$(jq -r '.brush_width_m // 0.28' /data/options.json)"
    export NEATO_WALL_SENSOR="$(jq -r '.wall_sensor // "right"' /data/options.json)"
    export NEATO_TIMEZONE="$(jq -r '.timezone // "UTC"' /data/options.json)"
fi

export NEATO_DATA_DIR="${NEATO_DATA_DIR:-/data}"
export NEATO_HA_MIRROR_DIR="${NEATO_HA_MIRROR_DIR-/homeassistant/neato_nav2}"
export NEATO_DRIVER_PORT="${NEATO_DRIVER_PORT:-8098}"
export NEATO_WEB_PORT="${NEATO_WEB_PORT:-8099}"

python3 -c "import sys; sys.path.insert(0, '/app'); from web.paths import ensure_floors_migrated; ensure_floors_migrated()"

exec python3 /app/web_status.py
