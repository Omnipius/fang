// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Omnipius
// Vac'Ra onboard ESP32 closed-loop pure-pursuit motion controller & TCP:9100 bridge.

#pragma once

#include <math.h>
#include <cmath>
#include <stdio.h>
#include <stdlib.h>
#include <climits>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <lwip/sockets.h>
#include <netinet/tcp.h>
#include <string>
#include "esphome/core/hal.h"
#include "esphome/core/application.h"
#include "esphome/core/log.h"
#include "esphome/components/uart/uart.h"
// Passive hardware UART tap on Neato LDS TX (opt-in via NAV2_LDS_TAP_RX_PIN; default -1 disabled)
#ifndef NAV2_LDS_TAP_RX_PIN
#define NAV2_LDS_TAP_RX_PIN (-1)
#endif
#ifndef NAV2_BRIDGE_GEN
#define NAV2_BRIDGE_GEN 3
#endif
#ifndef NAV2_WIFI_ROAM_ENABLED
#define NAV2_WIFI_ROAM_ENABLED 0
#endif
#ifndef NAV2_SIDE_BRUSH_ENABLED
#define NAV2_SIDE_BRUSH_ENABLED 0
#endif
#ifndef NAV2_STOP_DIST_MM
#define NAV2_STOP_DIST_MM_AUTO 1
#define NAV2_STOP_DIST_MM ((NAV2_BRIDGE_GEN == 2) ? 0 : 1)
#endif

#include <esp_wifi.h>
#if NAV2_LDS_TAP_RX_PIN >= 0
#include <driver/uart.h>
#include <driver/gpio.h>
#endif
#if defined(ESPHOME_VERSION_CODE) && ESPHOME_VERSION_CODE >= VERSION_CODE(2026, 3, 0)
#include <span>
#endif
#include "esphome/components/wifi/wifi_component.h"

namespace vacra_bridge {

static const char *const TAG = "vacra_bridge";

// Physical & slew-rate parameters (Neato Botvac Gen3 / D3-D7; overridable at runtime via #GEOM)
static constexpr float DEFAULT_WHEEL_BASE_M = 0.2555f;
static constexpr float DEFAULT_D_FRONT_X = 0.1525f;
static constexpr float DEFAULT_D_HALF_W = 0.1680f;
static constexpr float DEFAULT_D_REAR_R = 0.1836f;
static constexpr float DEFAULT_LASER_X_OFFSET = -0.0929f;
static constexpr float DEFAULT_LDS_LAT_OFFSET_M = 0.0135f;
static constexpr float DEFAULT_WALL_SENSOR_ZERO_MM = 0.0f;

inline float wheel_base_m = DEFAULT_WHEEL_BASE_M;
inline float d_front_x = DEFAULT_D_FRONT_X;
inline float d_half_w = DEFAULT_D_HALF_W;
inline float d_rear_r = DEFAULT_D_REAR_R;
inline float laser_x_offset = DEFAULT_LASER_X_OFFSET;
inline float lds_lat_offset_m = DEFAULT_LDS_LAT_OFFSET_M;
inline float wall_sensor_zero_mm = DEFAULT_WALL_SENSOR_ZERO_MM;

static constexpr float MAX_LIN_VEL = 0.24f;
static constexpr float CLEAN_MAX_LIN_VEL = 0.22f;
static constexpr float EDGE_MAX_LIN_VEL = 0.09f;
static constexpr float MAX_ANG_VEL = 0.75f;
static constexpr float MAX_LIN_ACCEL = 0.18f;
static constexpr float MAX_ANG_ACCEL = 0.95f;
static constexpr uint32_t DEADMAN_MS = 15000;
static constexpr uint32_t LDS_COOLDOWN_MS = 1050;
static constexpr uint32_t ANALOG_DOCK_INTERVAL_MS = 250;
static constexpr uint32_t ACCEL_MOVING_INTERVAL_MS = 250;
static constexpr uint32_t ANALOG_IDLE_INTERVAL_MS = 1500;
static constexpr float TILT_DEADBAND_DEG = 0.6f;
static constexpr uint32_t CHARGER_IDLE_INTERVAL_MS = 15000;
static constexpr uint32_t FAST_CMD_TIMEOUT_MS = 750;
static constexpr uint32_t LDS_CMD_TIMEOUT_MS = 2200;

struct Waypoint {
  float x;
  float y;
};

static constexpr int MAX_PATH = 96;
static constexpr int AUX_CAP = 8;

enum CtrlMode {
  MODE_IDLE = 0,
  MODE_PATH = 1,
  MODE_VEL = 2,
  MODE_MOVE = 3,
  MODE_ROTATE = 4,
  MODE_DOCK_BACK = 5,
};

enum MotionProfile {
  PROFILE_TRANSIT = 0,
  PROFILE_CLEAN = 1,
  PROFILE_EDGE = 2,
};

enum UartWait {
  WAIT_NONE = 0,
  WAIT_MOTORS = 1,
  WAIT_SENSORS = 2,
  WAIT_SETMOTOR = 3,
  WAIT_LDS = 4,
  WAIT_CHARGER = 5,
  WAIT_AUX = 6,
  WAIT_ANALOG = 7,
  WAIT_ACCEL = 8,
};

inline int listen_fd = -1;
inline int client_fd = -1;
inline uint32_t client_connected_ms = 0;
inline uint32_t last_host_rx_ms = 0;
inline bool motors_active = false;
inline bool wheels_moving = false;
inline uint32_t last_motion_ms = 0;
inline std::string rx_cmd_buf;
inline std::string tx_tcp_buf;

// Autonomous onboard motion controller & passive mapping state
inline bool auto_mode = false;
inline bool passive_mode = false;
inline CtrlMode ctrl_mode = MODE_IDLE;
inline MotionProfile motion_profile = PROFILE_TRANSIT;

inline float max_lin_vel_cfg = MAX_LIN_VEL;
inline float clean_max_lin_vel_cfg = CLEAN_MAX_LIN_VEL;
inline float edge_max_lin_vel_cfg = EDGE_MAX_LIN_VEL;
inline float max_ang_vel_cfg = MAX_ANG_VEL;

inline float profile_max_lin_vel() {
  if (motion_profile == PROFILE_EDGE) return edge_max_lin_vel_cfg;
  if (motion_profile == PROFILE_CLEAN) return clean_max_lin_vel_cfg;
  return max_lin_vel_cfg;
}
inline UartWait wait_state = WAIT_NONE;
inline uint32_t wait_sent_ms = 0;
inline bool need_sensors = false;
inline int fast_cycles_since_lds = 0;
inline int fast_cycles_since_analog = 0;
inline bool pending_motor_update = false;
inline bool pending_stop_wheels = false;
inline bool pending_side_brush_disable = false;
static constexpr uint8_t RAW_CLEAN_VAC = 1;
static constexpr uint8_t RAW_CLEAN_BRUSH = 2;
static constexpr uint8_t RAW_CLEAN_SIDE = 4;
inline uint8_t raw_clean_motor_mask = 0;
inline uint8_t pending_clean_off_mask = 0;
inline bool in_uart_rx_chain = false;
inline void run_auto_scheduler(esphome::uart::UARTComponent *uart);
inline void run_passive_scheduler(esphome::uart::UARTComponent *uart);

inline bool trig_luts_ready = false;
inline float lut_cos_deg[360] = {};
inline float lut_sin_deg[360] = {};
inline float lut_cos_ring[72] = {};
inline float lut_sin_ring[72] = {};

inline void ensure_trig_luts() {
  if (trig_luts_ready) return;
  static constexpr float DEG2RAD_F = 0.0174532925f;
  for (int deg = 0; deg < 360; ++deg) {
    float a = (float) deg * DEG2RAD_F;
    lut_cos_deg[deg] = cosf(a);
    lut_sin_deg[deg] = sinf(a);
  }
  for (int b = 0; b < 72; ++b) {
    float a = ((float) b * 5.0f + 2.5f) * DEG2RAD_F;
    lut_cos_ring[b] = cosf(a);
    lut_sin_ring[b] = sinf(a);
  }
  trig_luts_ready = true;
}
inline uint32_t passive_last_motors_ms = 0;
inline uint32_t passive_last_lds_ms = 0;
inline uint32_t passive_last_chg_ms = 0;
inline uint32_t passive_last_dig_ms = 0;
inline bool auto_digital_polled = false;
inline bool auto_power_polled = false;
inline bool analog_refresh_pending = false;
inline uint32_t analog_refresh_until_ms = 0;
inline bool wait_interrupted_by_stop = false;
inline bool in_uart_rx_body = false;
inline uint32_t retract_hold_until_ms = 0;
inline uint32_t cliff_retract_hold_until_ms = 0;
inline uint8_t standalone_suppress_replies = 0;
inline uint32_t standalone_suppress_until_ms = 0;
inline uint32_t last_uart_rx_ms = 0;
inline uint32_t last_telem_ms = 0;
inline int uart_consec_timeouts = 0;
inline int uart_bad_resp_streak = 0;
inline bool uart_recovering = false;
inline int uart_recover_attempts = 0;
inline int uart_recover_step = 0;
inline uint32_t uart_recover_next_ms = 0;
inline bool uart_dead = false;

// Proactive Wi-Fi AP scanning & anti-flap roaming (no YAML changes required)
static constexpr uint32_t WIFI_ROAM_SCAN_INTERVAL_MS = 12000;
static constexpr uint32_t WIFI_ROAM_URGENT_SCAN_INTERVAL_MS = 6000;
static constexpr uint32_t WIFI_ROAM_COOLDOWN_MS = 60000;
static constexpr uint32_t WIFI_ROAM_SCAN_WAIT_MS = 2800;
static constexpr uint32_t WIFI_ROAM_HANDOFF_DELAY_MS = 400;
static constexpr int8_t WIFI_ROAM_TRIGGER_RSSI = -64;
static constexpr int8_t WIFI_ROAM_MIN_TARGET_RSSI = -62;
static constexpr int8_t WIFI_ROAM_HYSTERESIS_DB = 10;
static constexpr int8_t WIFI_ROAM_URGENT_RSSI = -70;
static constexpr int8_t WIFI_ROAM_URGENT_GAIN_DB = 8;
static constexpr uint32_t WIFI_ROAM_HANDOFF_TIMEOUT_MS = 8000;
static constexpr uint32_t WIFI_DISCONN_RECONNECT_MS = 12000;
static constexpr uint32_t WIFI_DISCONN_REBOOT_MS = 35000;
static constexpr uint32_t WIFI_SILENT_CLIENT_CLOSE_MS = 12000;
static constexpr uint32_t WIFI_ZOMBIE_RECONNECT_MS = 15000;
static constexpr uint32_t WIFI_ZOMBIE_REBOOT_MS = 40000;
static constexpr uint32_t UART_RECONNECT_KEEPALIVE_MS = 20000;
static constexpr uint32_t UART_RECONNECT_WINDOW_MS = 120000;

inline uint32_t last_active_session_ms = 0;
inline uint32_t last_idle_uart_ping_ms = 0;
inline uint32_t wifi_zombie_since_ms = 0;
inline bool wifi_zombie_kicked = false;

inline bool wifi_ps_disabled = false;
inline bool wifi_roam_handoff_active = false;
inline uint32_t wifi_roam_handoff_start_ms = 0;
inline uint32_t wifi_disconnected_since_ms = 0;
inline uint32_t wifi_last_kick_ms = 0;
inline bool wifi_roam_scanning = false;
inline uint32_t wifi_roam_scan_start_ms = 0;
inline uint32_t wifi_roam_last_scan_ms = 0;
inline uint32_t wifi_roam_last_switch_ms = 0;
#if NAV2_WIFI_ROAM_ENABLED
inline esphome::wifi::bssid_t wifi_roam_cand_bssid = {};
#endif
inline uint8_t wifi_roam_cand_streak = 0;
inline uint32_t wifi_roam_switch_count = 0;
inline uint8_t wifi_roam_ssid_buf[33] = {};
inline bool wifi_roam_pending = false;
inline bool wifi_roam_host_hint = false;
inline bool wifi_roam_scan_was_hint = false;
inline uint32_t wifi_roam_exec_ms = 0;
#if NAV2_WIFI_ROAM_ENABLED
inline esphome::wifi::bssid_t wifi_roam_target_bssid = {};
#endif
inline uint8_t wifi_roam_target_channel = 0;

inline std::string aux_queue[AUX_CAP];
inline int aux_head = 0;
inline int aux_tail = 0;

// Path & setpoint state
inline Waypoint path[MAX_PATH];
inline int path_len = 0;
inline int path_idx = 0;
inline bool path_has_yaw = false;
inline bool path_end_is_mid = false;
inline float path_final_yaw = 0.0f;
inline bool rotating_in_place = false;

inline float vel_target_v = 0.0f;
inline float vel_target_w = 0.0f;
inline uint32_t last_vel_ms = 0;

inline float move_start_ox = 0.0f;
inline float move_start_oy = 0.0f;
inline float move_target_m = 0.0f;
inline float move_dir = 1.0f;
inline float move_speed_mps = 0.14f;
inline float move_hold_yaw = 0.0f;
inline bool move_allow_rear_touch = false;

inline float rotate_target_yaw = 0.0f;
inline bool rotate_is_rel = false;

inline float dock_start_ox = 0.0f;
inline float dock_start_oy = 0.0f;
inline float dock_max_m = 0.75f;
inline float dock_init_max_m = 0.75f;
inline float dock_speed_mps = 0.040f;
inline float dock_wiggle_start_m = 0.25f;
inline bool dock_in_wiggle = false;
inline uint32_t dock_wiggle_phase_ms = 0;
inline uint32_t dock_wiggle_start_ms = 0;
inline float dock_hold_yaw = 0.0f;
inline uint32_t dock_stall_ms = 0;
inline float dock_last_progress_m = 0.0f;
inline int dock_pwr_confirm = 0;
inline int dock_seat_stage = 0;
inline uint32_t dock_seat_until_ms = 0;
inline uint32_t dock_rock_start_ms = 0;

// Odometry & map transform state
inline bool odom_init = false;
inline float prev_wl_mm = 0.0f;
inline float prev_wr_mm = 0.0f;
inline uint32_t prev_odom_ms = 0;
inline float odom_x = 0.0f;
inline float odom_y = 0.0f;
inline float odom_th = 0.0f;
inline float vx = 0.0f;
inline float vth = 0.0f;

inline float tf_x = 0.0f;
inline float tf_y = 0.0f;
inline float tf_yaw = 0.0f;

inline float v_cmd = 0.0f;
inline float w_cmd = 0.0f;
inline uint32_t last_ctrl_ms = 0;

// Telemetry cache
inline uint8_t last_bump_mask = 0;
inline uint32_t lfront_onset_ms = 0;
inline uint32_t rfront_onset_ms = 0;
inline uint32_t front_clear_ms = 0;
inline bool wheel_drops = false;
inline bool raw_wheel_drop = false;
inline int wheel_drop_streak = 0;
inline uint32_t wheel_drop_start_ms = 0;
inline uint32_t wheel_drop_clear_ms = 0;
inline uint8_t wheel_drop_settle_tries = 0;
inline bool wheel_drop_ctx_backing = false;
inline bool wheel_drop_ctx_dock_back = false;
inline bool wheel_drop_ctx_fwd = false;
inline bool wheel_drop_ctx_rotate = false;
inline float wheel_drop_ctx_w = 0.0f;
inline bool lds_axis_prev_valid = false;
inline float lds_axis_prev_rad = 0.0f;
inline float lds_axis_prev_oth = 0.0f;
inline uint32_t lds_axis_prev_ms = 0;
inline bool lds_room_axis_valid = false;
inline float lds_room_axis_world_rad = 0.0f;
inline uint32_t lds_heading_fixes = 0;
inline int ext_pwr = 0;
inline float vext_v = 0.0f;
inline float fuel_pct = 0.0f;
inline uint32_t last_lds_ms = 0;
inline uint32_t last_lds_attempt_ms = 0;
inline uint32_t last_lds_rearm_ms = 0;
inline float lds_scan_odom_x = 0.0f;
inline float lds_scan_odom_y = 0.0f;
inline float lds_scan_odom_th = 0.0f;
inline uint32_t last_chg_ms = 0;
inline uint32_t last_analog_ms = 0;
inline bool analog_seen = false;
inline uint32_t bumper_cooldown_ms = 0;
inline bool bumper_rear_tight_latched = false;
inline uint32_t side_graze_until_ms = 0;
inline float side_graze_dir = 0.0f;
inline uint8_t side_graze_count = 0;
inline uint32_t side_graze_window_ms = 0;
inline uint8_t side_graze_last_mask = 0;
inline uint32_t side_graze_emit_ms = 0;
inline uint32_t last_reverse_ms = 0;
inline uint32_t rear_clear_until_ms = 0;
inline std::string rear_clear_recovery_cmd;
inline uint32_t rear_clear_cooldown_ms = 0;
inline uint32_t forward_snag_cooldown_ms = 0;
inline bool drop_clear_is_fwd = true;
inline float lds_front_m = 9.9f;
inline float lds_left_m = 9.9f;
inline float lds_right_m = 9.9f;
inline float lds_left_lat_m = 9.9f;
inline float lds_right_lat_m = 9.9f;
inline float lds_rear_m = 9.9f;
inline float lds_ring[72];
inline float lds_ring_px[72] = {};
inline float lds_ring_py[72] = {};
inline uint16_t lds_dist_mm[360] = {};
inline bool lds_edge_fit_valid = false;
inline float lds_edge_fit_ry_zero = 0.0f;
inline float lds_edge_fit_slope = 0.0f;
inline float lds_edge_fit_wall_odom_yaw = 0.0f;
inline float lds_edge_fit_sin_wy = 0.0f;
inline float lds_edge_fit_cos_wy = 1.0f;
inline float lds_edge_fit_ry_center_proj = 0.0f;
inline float lds_edge_fit_ry_front_proj = 0.0f;
inline float lds_scan_front_box_fit = 9.9f;
inline float lds_scan_front_box_nofit = 9.9f;
inline float lds_scan_front_box_sym = 9.9f;
inline int lds_scan_fr_intrude_fit = 0;
inline int lds_scan_fr_intrude_nofit = 0;
inline bool lds_scan_fr_step_fit = false;
inline bool lds_scan_fr_step_nofit = false;

// Runtime bridge feature/geometry defaults (compile-time macros defined above)
inline int lds_tap_rx_pin = NAV2_LDS_TAP_RX_PIN;
inline int bridge_gen = NAV2_BRIDGE_GEN;
inline int stop_dist_mm = NAV2_STOP_DIST_MM;
inline bool cap_accel = true;
inline bool cap_analog = true;
inline bool cap_wall_sensor = true;
inline bool cap_side_brush = (NAV2_SIDE_BRUSH_ENABLED != 0);
inline float laser_y_offset = -0.0007f;
inline bool lds_is_cw = false;
inline float corner_r = 0.018f;
inline uint16_t lds_min_mm = 160;
inline uint16_t lds_max_mm = 5050;
inline int desired_side_brush_pct = 0;
inline int side_brush_rpm = 0;
inline bool side_brush_rpm_seen = false;
inline bool side_brush_rpm_key_seen = false;
inline bool side_brush_host_disabled = false;
inline int side_brush_ma = 0;
inline bool side_brush_ma_seen = false;
inline int vac_rearm_rpm = 500;
inline int brush_rearm_rpm = 200;
static constexpr int SIDE_BRUSH_STALL_MA = 250;
inline int pillar_blind_lo[4] = {248, 294, -1, -1};
inline int pillar_blind_hi[4] = {258, 302, -1, -1};
inline bool is_pillar_blind_deg(int deg) {
  for (int i = 0; i < 4; ++i) {
    int lo = pillar_blind_lo[i];
    int hi = pillar_blind_hi[i];
    if (lo < 0 || hi < 0) continue;
    bool hit = (lo <= hi) ? (deg >= lo && deg <= hi) : (deg >= lo || deg <= hi);
    if (hit) return true;
  }
  return false;
}
inline float cliff_thresh_mm = 80.0f;
inline uint32_t cliff_cooldown_ms = 0;
inline uint8_t cliff_streak = 0;
inline uint32_t cliff_last_trip_ms = 0;
inline uint8_t cliff_avoid_count = 0;
inline uint32_t cliff_avoid_window_ms = 0;
inline bool cliff_confirm_pending = false;
inline uint32_t cliff_confirm_until_ms = 0;
inline bool cliff_post_retract_verify = false;
inline uint32_t cliff_post_retract_until_ms = 0;
inline char cliff_pending_side = 'L';
inline float cliff_pending_mm = 0.0f;
static constexpr int LDS_TAP_BAUD = 115200;
static constexpr int LDS_TAP_PORT_NONE = -1;
#if NAV2_LDS_TAP_RX_PIN >= 0
inline uart_port_t lds_tap_port = UART_NUM_MAX;
inline bool lds_tap_port_open() { return lds_tap_port != UART_NUM_MAX; }
#else
inline int lds_tap_port = LDS_TAP_PORT_NONE;
inline bool lds_tap_port_open() { return false; }
#endif
inline bool lds_tap_init_tried = false;
inline int lds_tap_init_err = 0;
inline uint32_t lds_tap_rx_bytes = 0;
inline uint32_t lds_tap_pkts_ok = 0;
inline uint32_t lds_tap_pkts_bad_chk = 0;
inline uint32_t lds_tap_scans_ok = 0;
inline uint32_t lds_tap_last_byte_ms = 0;
inline uint32_t lds_tap_last_scan_ms = 0;
inline uint32_t lds_tap_last_good_scan_ms = 0;
inline bool lds_tap_active = false;
static constexpr uint32_t LDS_TAP_FRESH_MS = 1200;
static constexpr uint32_t LDS_CLI_FRESH_MS = 3000;
inline uint32_t lds_fresh_window_ms() { return lds_tap_active ? LDS_TAP_FRESH_MS : LDS_CLI_FRESH_MS; }
inline bool ms_before(uint32_t now_ms, uint32_t deadline_ms) { return (int32_t) (now_ms - deadline_ms) < 0; }
inline bool ms_reached(uint32_t now_ms, uint32_t deadline_ms) { return (int32_t) (now_ms - deadline_ms) >= 0; }
inline bool lds_tap_ever_active = false;
inline bool lds_tap_new_scan_ready = false;
inline bool lds_tap_mid_captured = false;
inline float lds_tap_mid_ox = 0.0f;
inline float lds_tap_mid_oy = 0.0f;
inline float lds_tap_mid_oth = 0.0f;
inline float lds_tap_scan_ox = 0.0f;
inline float lds_tap_scan_oy = 0.0f;
inline float lds_tap_scan_oth = 0.0f;
inline float lds_tap_rpm = 0.0f;
inline uint16_t lds_tap_cur_dist_mm[360] = {};
inline uint16_t lds_tap_scan_dist_mm[360] = {};
inline uint16_t lds_tap_scan_valid_cnt = 0;
inline uint8_t lds_tap_pkt_buf[22] = {};
inline uint8_t lds_tap_pkt_pos = 0;
inline int lds_tap_prev_idx = -1;
inline uint8_t lds_tap_sample[48] = {};
inline uint8_t lds_tap_sample_len = 0;
inline uint32_t auto_mode_start_ms = 0;
inline uint32_t last_lds_tcp_emit_ms = 0;
inline uint8_t lds_post_stop_scans = 0;
inline uint8_t lds_source_reported = 0;
inline uint32_t last_telem_emit_ms = 0;
inline uint8_t prev_emitted_bump_mask = 0;
inline bool prev_emitted_drops = false;
inline int prev_emitted_ext_pwr = -1;
inline int prev_emitted_mode = -1;
inline int prev_emitted_path_idx = -1;
inline uint32_t obstacle_cooldown_ms = 0;
inline float wall_sensor_mm = -1.0f;
inline float last_lds_wall_gap_mm = -1.0f;
inline bool accel_valid = false;
inline float tilt_pitch_deg = 0.0f;
inline float tilt_roll_deg = 0.0f;
inline uint32_t last_accel_ms = 0;
inline int fast_cycles_since_accel = 0;
inline float accel_prev_vx = 0.0f;
inline uint32_t accel_prev_ms = 0;
inline float prev_edge_gap_m = -1.0f;
inline float edge_psi_trim = 0.0f;
inline float edge_graze_cushion_m = 0.0f;
inline float edge_hold_rem_m = 0.0f;
inline float edge_hold_ox = 0.0f;
inline float edge_hold_oy = 0.0f;
inline uint32_t wall_sensor_ms = 0;
inline int desired_vac_pct = 0;
inline int desired_brush_rpm = 0;
inline int vac_rpm = 0;
inline int brush_rpm = 0;
inline uint32_t clean_motor_rearm_ms = 0;
inline uint8_t vac_rearm_cnt = 0;
inline uint8_t brush_rearm_cnt = 0;
inline uint8_t side_brush_rearm_cnt = 0;
static constexpr uint8_t CLEAN_MOTOR_MAX_REARMS = 6;
inline uint32_t move_stall_ms = 0;
inline float move_last_prog_m = 0.0f;
inline uint32_t rot_stall_ms = 0;
inline float rot_last_th = 0.0f;
inline float rot_backed_m = 0.0f;
inline float rot_back_ox = 0.0f;
inline float rot_back_oy = 0.0f;
inline bool chassis_is_round = false;
inline bool chassis_is_rect = false;
inline int wall_sensor_side = -1;  // -1=right, +1=left, 0=none

inline float chassis_eff_front_x() {
  return chassis_is_round ? fmaxf(d_front_x, fmaxf(d_half_w, d_rear_r)) : d_front_x;
}

inline float chassis_eff_rear_r() {
  return chassis_is_round ? fmaxf(d_front_x, fmaxf(d_half_w, d_rear_r)) : d_rear_r;
}

inline float chassis_eff_half_w() {
  return chassis_is_round ? fmaxf(d_front_x, fmaxf(d_half_w, d_rear_r)) : d_half_w;
}

inline float turret_to_front_m() { return fmaxf(0.05f, chassis_eff_front_x() - laser_x_offset); }
inline float turret_to_rear_m() { return fmaxf(0.05f, chassis_eff_rear_r() + laser_x_offset); }
inline float turret_to_fcorner_m() { return hypotf(turret_to_front_m(), chassis_eff_half_w()); }

