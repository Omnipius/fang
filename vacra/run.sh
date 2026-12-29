#!/usr/bin/env bash
set -eo pipefail

source /opt/ros/jazzy/setup.bash
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export PYTHONUNBUFFERED=1
export PYTHONPATH="/app${PYTHONPATH:+:$PYTHONPATH}"

export NEATO_DATA_DIR="${NEATO_DATA_DIR:-/data}"
if [ -z "${NEATO_HA_MIRROR_DIR+x}" ]; then
    if [ "${NEATO_DATA_DIR}" = "/data" ]; then
        if [ -d "/homeassistant/vacra" ] || [ ! -d "/homeassistant/neato_nav2" ]; then
            export NEATO_HA_MIRROR_DIR="/homeassistant/vacra"
        else
            export NEATO_HA_MIRROR_DIR="/homeassistant/neato_nav2"
        fi
    else
        export NEATO_HA_MIRROR_DIR=""
    fi
fi
export NEATO_DRIVER_PORT="${NEATO_DRIVER_PORT:-8098}"
export NEATO_WEB_PORT="${NEATO_WEB_PORT:-8099}"

mkdir -p "${NEATO_DATA_DIR}"
python3 -c "import sys; sys.path.insert(0, '/app'); from web.paths import ensure_floors_migrated; ensure_floors_migrated()"
ACTIVE_MAPS_DIR="$(python3 -c "import sys; sys.path.insert(0, '/app'); from web.paths import active_paths; print(active_paths()['maps_dir'])")"
ACTIVE_FLOOR_DIR="$(python3 -c "import sys; sys.path.insert(0, '/app'); from web.paths import active_paths; print(active_paths()['floor_dir'])")"
ACTIVE_MIRROR_DIR="$(python3 -c "import sys; sys.path.insert(0, '/app'); from web.paths import ha_floor_mirror_dir; print(ha_floor_mirror_dir())")"
mkdir -p "${ACTIVE_MAPS_DIR}" "${ACTIVE_FLOOR_DIR}"

# Allow users to supply a custom floorplan map under the HA mirror directory for the active floor
_atomic_cp() {
    cp -f "$1" "$2.tmp.$$" && mv -f "$2.tmp.$$" "$2"
}
_cleanup_sync_tmps() {
    rm -f "${ACTIVE_MAPS_DIR}"/*.tmp."$$" "${ACTIVE_MAPS_DIR}"/*.tmp.*.bak "${ACTIVE_MAPS_DIR}/.ha_mirror.sha256.tmp.$$" "${ACTIVE_FLOOR_DIR}"/*.tmp."$$" 2>/dev/null || true
}
trap _cleanup_sync_tmps EXIT
_CANON_MAPS_DIR="$(realpath -m "${ACTIVE_MAPS_DIR}" 2>/dev/null || readlink -f "${ACTIVE_MAPS_DIR}" 2>/dev/null || echo "${ACTIVE_MAPS_DIR}")"
_CANON_MIRROR_DIR="$(realpath -m "${ACTIVE_MIRROR_DIR}" 2>/dev/null || readlink -f "${ACTIVE_MIRROR_DIR}" 2>/dev/null || echo "${ACTIVE_MIRROR_DIR}")"
if [ -n "${ACTIVE_MIRROR_DIR}" ] && [ "${_CANON_MIRROR_DIR}" != "${_CANON_MAPS_DIR}" ] && ! [ "${ACTIVE_MIRROR_DIR}" -ef "${ACTIVE_MAPS_DIR}" ] && [ -f "${ACTIVE_MIRROR_DIR}/map.pgm" ] && [ -f "${ACTIVE_MIRROR_DIR}/map.yaml" ]; then
    MIRROR_HASH_FILE="${ACTIVE_MAPS_DIR}/.ha_mirror.sha256"
    NEW_MIRROR_HASH="$(python3 -c "import sys; sys.path.insert(0, '/app'); from web.paths import compute_map_pair_sha256; print(compute_map_pair_sha256(sys.argv[1]))" "${ACTIVE_MIRROR_DIR}" || true)"
    if [ -z "${NEW_MIRROR_HASH}" ]; then
        echo "[run.sh] WARNING: unable to hash mirror map pair in ${ACTIVE_MIRROR_DIR}; skipping mirror sync" >&2
    fi
    if [ -n "${NEW_MIRROR_HASH}" ]; then
        OLD_MIRROR_HASH=""
        if [ -f "${MIRROR_HASH_FILE}" ]; then
            OLD_MIRROR_HASH="$(cat "${MIRROR_HASH_FILE}" 2>/dev/null || true)"
        fi
        HA_MAP_CHANGED=0
        if [ "${NEW_MIRROR_HASH}" != "${OLD_MIRROR_HASH}" ]; then
            HA_MAP_CHANGED=1
        fi
        if [ "${HA_MAP_CHANGED}" = "1" ] || [ ! -f "${ACTIVE_MAPS_DIR}/map.pgm" ] || [ ! -f "${ACTIVE_MAPS_DIR}/map.yaml" ]; then
            python3 -c "import sys, os; sys.path.insert(0, '/app'); from web.atomic_io import atomic_copy_pair; m, d = sys.argv[1], sys.argv[2]; atomic_copy_pair(os.path.join(m, 'map.pgm'), os.path.join(m, 'map.yaml'), os.path.join(d, 'map.pgm'), os.path.join(d, 'map.yaml'))" "${ACTIVE_MIRROR_DIR}" "${ACTIVE_MAPS_DIR}"
        fi
        if [ "${HA_MAP_CHANGED}" = "1" ]; then
            if [ -f "${ACTIVE_MIRROR_DIR}/map_display.pgm" ]; then
                _atomic_cp "${ACTIVE_MIRROR_DIR}/map_display.pgm" "${ACTIVE_MAPS_DIR}/map_display.pgm"
            else
                rm -f "${ACTIVE_MAPS_DIR}/map_display.pgm"
            fi
            for extra in map_lidar.pgm map_lidar.yaml map_ir.pgm map_ir.yaml map_aux.npz sensor_features.json map.posegraph map.data; do
                if [ -f "${ACTIVE_MIRROR_DIR}/${extra}" ]; then
                    _atomic_cp "${ACTIVE_MIRROR_DIR}/${extra}" "${ACTIVE_MAPS_DIR}/${extra}"
                else
                    rm -f "${ACTIVE_MAPS_DIR}/${extra}"
                fi
            done
        fi
        if [ -f "${ACTIVE_MIRROR_DIR}/dock_calibration.json" ]; then
            if [ ! -f "${ACTIVE_FLOOR_DIR}/dock_calibration.json" ] || [ "${HA_MAP_CHANGED}" = "1" ] || [ "${ACTIVE_MIRROR_DIR}/dock_calibration.json" -nt "${ACTIVE_FLOOR_DIR}/dock_calibration.json" ]; then
                _atomic_cp "${ACTIVE_MIRROR_DIR}/dock_calibration.json" "${ACTIVE_FLOOR_DIR}/dock_calibration.json"
            fi
        elif [ "${HA_MAP_CHANGED}" = "1" ]; then
            rm -f "${ACTIVE_FLOOR_DIR}/dock_calibration.json"
        fi
        if [ "${HA_MAP_CHANGED}" = "1" ]; then
            rm -f "${ACTIVE_MAPS_DIR}/last_pose.json" "${ACTIVE_MAPS_DIR}/map_live_plan.pgm" "${ACTIVE_MAPS_DIR}/map_live_plan.yaml" "${ACTIVE_MAPS_DIR}/live_env_delta.npy"
            if [ -f "${ACTIVE_MIRROR_DIR}/furniture_outlines.json" ]; then
                _atomic_cp "${ACTIVE_MIRROR_DIR}/furniture_outlines.json" "${ACTIVE_MAPS_DIR}/furniture_outlines.json"
            else
                rm -f "${ACTIVE_MAPS_DIR}/furniture_outlines.json"
            fi
        fi
        if [ "${HA_MAP_CHANGED}" = "1" ] || [ ! -f "${ACTIVE_MAPS_DIR}/map.raw.pgm" ]; then
            if [ -f "${ACTIVE_MIRROR_DIR}/map.raw.pgm" ]; then
                _atomic_cp "${ACTIVE_MIRROR_DIR}/map.raw.pgm" "${ACTIVE_MAPS_DIR}/map.raw.pgm"
            else
                _atomic_cp "${ACTIVE_MIRROR_DIR}/map.pgm" "${ACTIVE_MAPS_DIR}/map.raw.pgm"
            fi
        fi
        if [ "${HA_MAP_CHANGED}" = "1" ] || [ ! -f "${MIRROR_HASH_FILE}" ]; then
            COPIED_HASH="$(python3 -c "import sys; sys.path.insert(0, '/app'); from web.paths import compute_map_pair_sha256; print(compute_map_pair_sha256(sys.argv[1]))" "${ACTIVE_MAPS_DIR}" || true)"
            if [ -n "${COPIED_HASH}" ]; then
                printf '%s\n' "${COPIED_HASH}" > "${MIRROR_HASH_FILE}.tmp.$$"
                mv -f "${MIRROR_HASH_FILE}.tmp.$$" "${MIRROR_HASH_FILE}"
            fi
        fi
    fi
else
    for f in map.pgm map.yaml; do
        if [ ! -f "${ACTIVE_MAPS_DIR}/${f}" ]; then
            cp -f "/app/maps/${f}" "${ACTIVE_MAPS_DIR}/${f}"
        fi
    done
fi

for f in keepout_mask.pgm keepout_mask.yaml; do
    if [ ! -f "${ACTIVE_MAPS_DIR}/${f}" ]; then
        cp -f "/app/maps/${f}" "${ACTIVE_MAPS_DIR}/${f}"
    fi
done

if [ -f "${NEATO_DATA_DIR}/options.json" ]; then
    OPTIONS_FILE="${NEATO_DATA_DIR}/options.json"
    if ! jq -e 'type == "object"' "${OPTIONS_FILE}" >/dev/null 2>&1; then
        echo "[run.sh] WARNING: ${OPTIONS_FILE} is corrupt or invalid JSON object; using environment defaults" >&2
    else
    export NEATO_HOST="$(jq -r '.robot_host // "neato-vacuum.local"' "${OPTIONS_FILE}")"
    export NEATO_PORT="$(jq -r '.robot_port // 9100' "${OPTIONS_FILE}")"
    export NEATO_BRIDGE_SWITCH="$(jq -r '.bridge_switch_entity // ""' "${OPTIONS_FILE}")"
    export NEATO_ROBOT_NAME="$(jq -r --arg def "Vac'Ra" '.robot_name // $def' "${OPTIONS_FILE}")"
    export NEATO_MQTT_PREFIX="$(jq -r '.mqtt_prefix // "vacra"' "${OPTIONS_FILE}")"
    export NEATO_CHASSIS_SHAPE="$(jq -r '.chassis_shape // "d_shape"' "${OPTIONS_FILE}")"
    _CS_NORM="$(printf '%s' "${NEATO_CHASSIS_SHAPE}" | tr '[:upper:]' '[:lower:]' | xargs)"
    if [ -z "${_CS_NORM}" ] || [ "${_CS_NORM}" = "d_shape" ]; then
        export NEATO_WHEEL_BASE="$(jq -r '.wheel_base_m // 0.255' "${OPTIONS_FILE}")"
        export NEATO_CHASSIS_RADIUS_M="$(jq -r '.chassis_radius_m // 0.168' "${OPTIONS_FILE}")"
        export NEATO_BRUSH_OFFSET_X_M="$(jq -r '.brush_offset_x_m // 0.105' "${OPTIONS_FILE}")"
        export NEATO_BRUSH_WIDTH_M="$(jq -r '.brush_width_m // 0.28' "${OPTIONS_FILE}")"
        export NEATO_WALL_SENSOR="$(jq -r '.wall_sensor // "right"' "${OPTIONS_FILE}")"
    else
        _V="$(jq -r '(.wheel_base_m | tonumber?) as $n | if $n != null and $n != 0.255 then $n else empty end' "${OPTIONS_FILE}")"
        [ -n "${_V}" ] && export NEATO_WHEEL_BASE="${_V}"
        _V="$(jq -r '(.chassis_radius_m | tonumber?) as $n | if $n != null and $n != 0.168 then $n else empty end' "${OPTIONS_FILE}")"
        [ -n "${_V}" ] && export NEATO_CHASSIS_RADIUS_M="${_V}"
        _V="$(jq -r '(.brush_offset_x_m | tonumber?) as $n | if $n != null and $n != 0.105 then $n else empty end' "${OPTIONS_FILE}")"
        [ -n "${_V}" ] && export NEATO_BRUSH_OFFSET_X_M="${_V}"
        _V="$(jq -r '(.brush_width_m | tonumber?) as $n | if $n != null and $n != 0.28 then $n else empty end' "${OPTIONS_FILE}")"
        [ -n "${_V}" ] && export NEATO_BRUSH_WIDTH_M="${_V}"
        _V="$(jq -r 'if (.wall_sensor | type) == "string" then (.wall_sensor | gsub("^\\s+|\\s+$"; "") | ascii_downcase) | if . != "" and . != "right" then . else empty end else empty end' "${OPTIONS_FILE}")"
        [ -n "${_V}" ] && export NEATO_WALL_SENSOR="${_V}"
    fi
    export NEATO_MAX_LIN="$(jq -r '.max_linear_vel // 0.20' "${OPTIONS_FILE}")"
    export NEATO_MAX_ANG="$(jq -r '.max_angular_vel // 0.75' "${OPTIONS_FILE}")"
    export NEATO_DOCK_WALL_TARGET_M="$(jq -r '.dock_wall_target_m // 0.0' "${OPTIONS_FILE}")"
    export NEATO_DOCK_WALL_YAW_REF="$(jq -r '.dock_wall_yaw_ref_rad // 0.0' "${OPTIONS_FILE}")"
    export NEATO_DOCK_REAR_ANGLE_DEG="$(jq -r '.dock_rear_angle_deg // 180.0' "${OPTIONS_FILE}")"
    export NEATO_DOCK_STAGING_X="$(jq -r '.dock_staging_x // 0.48' "${OPTIONS_FILE}")"
    export NEATO_DOCK_STAGING_Y="$(jq -r '.dock_staging_y // 0.0' "${OPTIONS_FILE}")"
    export NEATO_DOCK_STAGING_YAW="$(jq -r '.dock_staging_yaw // 0.0' "${OPTIONS_FILE}")"
    export NEATO_BATT_PROFILE="$(jq -r '.battery_profile // "liion_standard"' "${OPTIONS_FILE}")"
    export NEATO_BATT_EMPTY_RAW_PCT="$(jq -r '.battery_empty_raw_pct // 10.0' "${OPTIONS_FILE}")"
    export NEATO_BATT_FULL_RAW_PCT="$(jq -r '.battery_full_raw_pct // 100.0' "${OPTIONS_FILE}")"
    export NEATO_BATT_CHARGE_DONE_MA="$(jq -r '.battery_charge_done_ma // 300.0' "${OPTIONS_FILE}")"
    export NEATO_SUCTION_PRESET="$(jq -r '.suction_preset // "normal"' "${OPTIONS_FILE}")"
    export NEATO_SIDE_BRUSH_ENABLED="$(jq -r '.side_brush_enabled // false' "${OPTIONS_FILE}")"
    export NEATO_BRUSH_STALL_RPM="$(jq -r '.brush_stall_rpm // 450' "${OPTIONS_FILE}")"
    export NEATO_LDS_MIN_RANGE_M="$(jq -r '.lds_min_range_m // 0.16' "${OPTIONS_FILE}")"
    export NEATO_LDS_MAX_RANGE_M="$(jq -r '.lds_max_range_m // 5.05' "${OPTIONS_FILE}")"
    export NEATO_TERRAIN_TILT_DEG="$(jq -r '.terrain_tilt_thresh_deg // 3.5' "${OPTIONS_FILE}")"
    export NEATO_CLIFF_THRESH_MM="$(jq -r '.cliff_sensor_mm // 80.0' "${OPTIONS_FILE}")"
    export NEATO_ROBOT_BACKEND="$(jq -r '.robot_backend // "esp32_bridge"' "${OPTIONS_FILE}")"
    _RB_NORM="$(printf '%s' "${NEATO_ROBOT_BACKEND}" | tr '[:upper:]' '[:lower:]' | xargs)"
    if [ "${_RB_NORM}" = "ros2_cmd_vel" ]; then
        export NEATO_BRIDGE_SWITCH=""
    fi
    if [ -z "${NEATO_BRIDGE_SWITCH}" ] && [ "${_RB_NORM}" != "ros2_cmd_vel" ]; then
        export NEATO_STANDBY_TCP_POLL="${NEATO_STANDBY_TCP_POLL:-1}"
    fi
    export NEATO_TIMEZONE="$(jq -r '.timezone // "UTC"' "${OPTIONS_FILE}")"
    fi
fi

exec python3 /app/web_status.py
