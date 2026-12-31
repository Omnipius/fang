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

inline void reset_lds_tap_stats() {
  lds_tap_rx_bytes = 0;
  lds_tap_pkts_ok = 0;
  lds_tap_pkts_bad_chk = 0;
  lds_tap_scans_ok = 0;
  lds_tap_last_byte_ms = 0;
  lds_tap_rpm = 0.0f;
  lds_tap_pkt_pos = 0;
  lds_tap_prev_idx = -1;
  lds_tap_sample_len = 0;
  lds_tap_scan_valid_cnt = 0;
  memset(lds_tap_cur_dist_mm, 0, sizeof(lds_tap_cur_dist_mm));
  memset(lds_tap_scan_dist_mm, 0, sizeof(lds_tap_scan_dist_mm));
}

inline void init_lds_tap_uart() {
  if (lds_tap_init_tried) return;
  lds_tap_init_tried = true;

#if NAV2_LDS_TAP_RX_PIN < 0
  lds_tap_init_err = 0;
  lds_tap_port = LDS_TAP_PORT_NONE;
  ESP_LOGI(TAG, "LDS tap disabled at compile time (NAV2_LDS_TAP_RX_PIN=%d); using CLI GetLDSScan", NAV2_LDS_TAP_RX_PIN);
  return;
#else
  if (lds_tap_rx_pin < 0) {
    lds_tap_init_err = 0;
    lds_tap_port = UART_NUM_MAX;
    ESP_LOGI(TAG, "LDS tap disabled (lds_tap_rx_pin=%d); using CLI GetLDSScan", lds_tap_rx_pin);
    return;
  }

  uart_port_t port = UART_NUM_MAX;
  if (!uart_is_driver_installed(UART_NUM_1)) {
    port = UART_NUM_1;
#if defined(SOC_UART_HP_NUM) && SOC_UART_HP_NUM > 2
  } else if (!uart_is_driver_installed(UART_NUM_2)) {
    port = UART_NUM_2;
#endif
  } else {
    lds_tap_init_err = -1;
    ESP_LOGW(TAG, "No free HP UART for LDS tap (refusing to hijack UART0)");
    return;
  }

  uart_config_t cfg = {};
  cfg.baud_rate = LDS_TAP_BAUD;
  cfg.data_bits = UART_DATA_8_BITS;
  cfg.parity = UART_PARITY_DISABLE;
  cfg.stop_bits = UART_STOP_BITS_1;
  cfg.flow_ctrl = UART_HW_FLOWCTRL_DISABLE;
  cfg.rx_flow_ctrl_thresh = 0;
  cfg.source_clk = UART_SCLK_DEFAULT;

  esp_err_t err = uart_driver_install(port, 4096, 0, 0, nullptr, 0);
  if (err != ESP_OK) {
    lds_tap_init_err = (int) err;
    ESP_LOGW(TAG, "LDS tap uart_driver_install(%d) failed err=%d", (int) port, (int) err);
    return;
  }
  err = uart_param_config(port, &cfg);
  if (err != ESP_OK) {
    lds_tap_init_err = (int) err;
    ESP_LOGW(TAG, "LDS tap uart_param_config(%d) failed err=%d", (int) port, (int) err);
    uart_driver_delete(port);
    return;
  }
  gpio_num_t rx_gpio = (gpio_num_t) lds_tap_rx_pin;
  err = uart_set_pin(port, UART_PIN_NO_CHANGE, rx_gpio, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE);
  if (err != ESP_OK) {
    lds_tap_init_err = (int) err;
    ESP_LOGW(TAG, "LDS tap uart_set_pin(%d) failed err=%d", (int) port, (int) err);
    uart_driver_delete(port);
    return;
  }
  err = gpio_set_pull_mode(rx_gpio, GPIO_FLOATING);
  if (err != ESP_OK) {
    lds_tap_init_err = (int) err;
    ESP_LOGW(TAG, "LDS tap gpio_set_pull_mode(%d) failed err=%d", (int) rx_gpio, (int) err);
    uart_driver_delete(port);
    return;
  }

  lds_tap_port = port;
  lds_tap_init_err = 0;
  ESP_LOGI(TAG, "LDS tap UART%d initialized on GPIO%d @ %d", (int) port, (int) rx_gpio, LDS_TAP_BAUD);
#endif
}

inline float wrap_angle(float a) {
  if (!std::isfinite(a)) return 0.0f;
  float r = std::fmod(a + 3.14159265f, 6.28318530f);
  if (r < 0.0f) r += 6.28318530f;
  return r - 3.14159265f;
}

inline float clampf(float v, float lo, float hi) {
  if (!std::isfinite(v)) return lo;
  return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline float lds_ring_max_m() {
  const float dx = fmaxf(fabsf(d_front_x - laser_x_offset), fabsf(d_rear_r + laser_x_offset));
  return fmaxf(1.25f, hypotf(dx, d_half_w + fabsf(laser_y_offset)) + 0.35f);
}

inline float wrap_quarter_pi(float a) {
  static constexpr float HALF_PI_F = 1.57079633f;
  static constexpr float QTR_PI_F = 0.78539816f;
  if (!std::isfinite(a)) return 0.0f;
  float r = std::fmod(a + QTR_PI_F, HALF_PI_F);
  if (r < 0.0f) r += HALF_PI_F;
  return r - QTR_PI_F;
}

inline bool estimate_lds_wall_axis_rad(
    const uint16_t dist_mm[360],
    float &out_axis_rad,
    float &out_conf,
    int &out_pairs) {
  static constexpr float DEG2RAD_F = 0.0174532925f;
  static constexpr float RAD2DEG_F = 57.2957795f;
  static constexpr float HALF_PI_F = 1.57079633f;
  ensure_trig_luts();
  bool use_deskew = (fabsf(vth) > 0.05f);
  float t_scan = (lds_tap_rpm >= 60.0f) ? (60.0f / lds_tap_rpm) : 0.20f;
  float k_deskew = (lds_is_cw ? -1.0f : 1.0f) * vth * (t_scan / 360.0f);
  float hist[90] = {};
  float total_w = 0.0f;
  int pairs = 0;
  uint16_t min_wall_mm = (lds_min_mm > 350) ? lds_min_mm : 350;
  uint16_t max_wall_mm = (lds_max_mm < 12000) ? lds_max_mm : 12000;
  if (max_wall_mm <= min_wall_mm) {
    out_conf = 0.0f;
    out_pairs = 0;
    return false;
  }
  for (int deg = 0; deg <= 352; deg += 2) {
    int deg2 = deg + 6;
    if (is_pillar_blind_deg(deg) || is_pillar_blind_deg(deg + 3) || is_pillar_blind_deg(deg2)) continue;
    uint16_t r1 = dist_mm[deg];
    uint16_t rm = dist_mm[deg + 3];
    uint16_t r2 = dist_mm[deg2];
    if (r1 < min_wall_mm || r1 > max_wall_mm || rm < min_wall_mm || rm > max_wall_mm || r2 < min_wall_mm || r2 > max_wall_mm) continue;
    int dr = (int) r2 - (int) r1;
    if (dr > 360 || dr < -360) continue;
    int mid_lin = ((int) r1 + (int) r2) >> 1;
    int col_err = (int) rm - mid_lin;
    if (col_err > 35 || col_err < -35) continue;
    float c1 = lut_cos_deg[deg], s1 = lut_sin_deg[deg];
    float c2 = lut_cos_deg[deg2], s2 = lut_sin_deg[deg2];
    if (use_deskew) {
      float da1 = k_deskew * ((float) deg - 180.0f);
      float nc1 = c1 - s1 * da1;
      float ns1 = s1 + c1 * da1;
      c1 = nc1;
      s1 = ns1;
      float da2 = k_deskew * ((float) deg2 - 180.0f);
      float nc2 = c2 - s2 * da2;
      float ns2 = s2 + c2 * da2;
      c2 = nc2;
      s2 = ns2;
    }
    float dx = (r2 * 0.001f) * c2 - (r1 * 0.001f) * c1;
    float dy = (r2 * 0.001f) * s2 - (r1 * 0.001f) * s1;
    float seg2 = dx * dx + dy * dy;
    if (seg2 < 0.001225f || seg2 > 0.3025f) continue;
    float seg = sqrtf(seg2);
    float phi = atan2f(dy, dx);
    while (phi < 0.0f) phi += HALF_PI_F;
    while (phi >= HALF_PI_F) phi -= HALF_PI_F;
    int bin = ((int) floorf(phi * RAD2DEG_F)) % 90;
    if (bin < 0) bin += 90;
    hist[bin] += seg;
    total_w += seg;
    pairs++;
  }
  out_pairs = pairs;
  if (pairs < 20 || total_w <= 1e-4f) {
    out_conf = 0.0f;
    return false;
  }
  float sm[90];
  int pk = 0;
  float best_sm = -1.0f;
  for (int b = 0; b < 90; ++b) {
    sm[b] = hist[(b + 89) % 90] + 2.0f * hist[b] + hist[(b + 1) % 90];
    if (sm[b] > best_sm) {
      best_sm = sm[b];
      pk = b;
    }
  }
  float sm_l = sm[(pk + 89) % 90];
  float sm_c = sm[pk];
  float sm_r = sm[(pk + 1) % 90];
  float denom = (sm_l - 2.0f * sm_c + sm_r);
  float off = (fabsf(denom) > 1e-5f) ? clampf(0.5f * (sm_l - sm_r) / denom, -0.5f, 0.5f) : 0.0f;
  float pk_deg = (float) pk + off;
  while (pk_deg < 0.0f) pk_deg += 90.0f;
  while (pk_deg >= 90.0f) pk_deg -= 90.0f;
  float peak_w = 0.0f;
  for (int k = -3; k <= 3; ++k) {
    peak_w += hist[(pk + k + 90) % 90];
  }
  out_conf = peak_w / total_w;
  out_axis_rad = pk_deg * DEG2RAD_F;
  return (out_conf >= 0.42f);
}

inline void update_lds_heading_lock(const uint16_t dist_mm[360], float &scan_oth, uint32_t now_ms) {
  float cur_axis = 0.0f;
  float conf = 0.0f;
  int pairs = 0;
  if (!estimate_lds_wall_axis_rad(dist_mm, cur_axis, conf, pairs)) {
    if (lds_axis_prev_ms == 0 || (now_ms - lds_axis_prev_ms) > 1200) {
      lds_axis_prev_valid = false;
      lds_room_axis_valid = false;
    }
    return;
  }
  float world_axis = wrap_quarter_pi(scan_oth + cur_axis);
  if (lds_axis_prev_valid && lds_room_axis_valid &&
      (now_ms - lds_axis_prev_ms) <= 1200 && fabsf(vth) <= 0.30f && ctrl_mode != MODE_IDLE) {
    float step_dth_lds = wrap_quarter_pi(-(cur_axis - lds_axis_prev_rad));
    float step_dth_enc = wrap_angle(scan_oth - lds_axis_prev_oth);
    float step_slip = wrap_angle(step_dth_lds - step_dth_enc);
    float anchor_slip = wrap_quarter_pi(lds_room_axis_world_rad - world_axis);
    if (fabsf(step_slip) > 0.18f || fabsf(anchor_slip) > 0.18f) {
      lds_room_axis_world_rad = world_axis;
    } else {
      if (fabsf(anchor_slip) >= 0.007f) {
        float corr = clampf(0.40f * anchor_slip, -0.06f, 0.06f);
        odom_th = wrap_angle(odom_th + corr);
        scan_oth = wrap_angle(scan_oth + corr);
        lds_heading_fixes++;
      }
      if (fabsf(anchor_slip) < 0.08f) {
        lds_room_axis_world_rad = wrap_quarter_pi(lds_room_axis_world_rad - 0.03f * anchor_slip);
      }
    }
  } else {
    lds_room_axis_world_rad = world_axis;
    lds_room_axis_valid = true;
  }
  lds_axis_prev_valid = true;
  lds_axis_prev_rad = cur_axis;
  lds_axis_prev_oth = scan_oth;
  lds_axis_prev_ms = now_ms;
}

inline void poll_lds_tap() {
#if NAV2_LDS_TAP_RX_PIN < 0
  if (!lds_tap_init_tried) init_lds_tap_uart();
  return;
#else
  if (!lds_tap_init_tried) {
    init_lds_tap_uart();
  }
  if (lds_tap_port == UART_NUM_MAX) return;

  uint32_t now_ms = esphome::millis();
  uint8_t buf[256];
  for (int iter = 0; iter < 8; ++iter) {
    int n = uart_read_bytes(lds_tap_port, buf, sizeof(buf), 0);
    if (n <= 0) break;
    for (int i = 0; i < n; ++i) {
      uint8_t b = buf[i];
      lds_tap_rx_bytes++;
      lds_tap_last_byte_ms = now_ms;
      if (lds_tap_sample_len < sizeof(lds_tap_sample)) {
        lds_tap_sample[lds_tap_sample_len++] = b;
      }
      if (lds_tap_pkt_pos == 0) {
        if (b == 0xFA) {
          lds_tap_pkt_buf[0] = b;
          lds_tap_pkt_pos = 1;
        }
      } else if (lds_tap_pkt_pos == 1) {
        if (b >= 0xA0 && b <= 0xF9) {
          lds_tap_pkt_buf[1] = b;
          lds_tap_pkt_pos = 2;
        } else if (b == 0xFA) {
          lds_tap_pkt_buf[0] = 0xFA;
          lds_tap_pkt_pos = 1;
        } else {
          lds_tap_pkt_pos = 0;
        }
      } else {
        lds_tap_pkt_buf[lds_tap_pkt_pos++] = b;
        if (lds_tap_pkt_pos == 22) {
          uint32_t chk32 = 0;
          for (int w_i = 0; w_i < 10; ++w_i) {
            uint16_t w = (uint16_t) lds_tap_pkt_buf[2 * w_i] |
                         ((uint16_t) lds_tap_pkt_buf[2 * w_i + 1] << 8);
            chk32 = (chk32 << 1) + w;
          }
          uint16_t calc = (uint16_t) (((chk32 & 0x7FFF) + (chk32 >> 15)) & 0x7FFF);
          uint16_t got = (uint16_t) lds_tap_pkt_buf[20] |
                         ((uint16_t) lds_tap_pkt_buf[21] << 8);
          if (calc == got) {
            lds_tap_pkts_ok++;
            int idx = (int) (lds_tap_pkt_buf[1] - 0xA0);
            if (lds_tap_prev_idx >= 0 && idx < lds_tap_prev_idx) {
              uint16_t vcnt = 0;
              for (int a = 0; a < 360; ++a) {
                uint16_t d = lds_tap_cur_dist_mm[a];
                lds_tap_scan_dist_mm[a] = d;
                if (d >= lds_min_mm && d <= lds_max_mm) vcnt++;
              }
              lds_tap_scan_valid_cnt = vcnt;
              lds_tap_scans_ok++;
              float dt_now = (odom_init && prev_odom_ms > 0 && (int32_t)(now_ms - prev_odom_ms) > 0)
                  ? clampf((now_ms - prev_odom_ms) * 0.001f, 0.0f, 0.18f)
                  : 0.0f;
              float mid_th_now = wrap_angle(odom_th + 0.5f * vth * dt_now);
              float cur_ox = odom_x + vx * cosf(mid_th_now) * dt_now;
              float cur_oy = odom_y + vx * sinf(mid_th_now) * dt_now;
              float cur_oth = wrap_angle(odom_th + vth * dt_now);
              lds_tap_scan_ox = lds_tap_mid_captured ? lds_tap_mid_ox : cur_ox;
              lds_tap_scan_oy = lds_tap_mid_captured ? lds_tap_mid_oy : cur_oy;
              lds_tap_scan_oth = lds_tap_mid_captured ? lds_tap_mid_oth : cur_oth;
              lds_tap_mid_captured = false;
              lds_tap_last_scan_ms = now_ms;
              lds_tap_new_scan_ready = true;
              memset(lds_tap_cur_dist_mm, 0, sizeof(lds_tap_cur_dist_mm));
            }
            if (idx >= 45 && !lds_tap_mid_captured) {
              float dt_ext = (odom_init && prev_odom_ms > 0 && (int32_t)(now_ms - prev_odom_ms) > 0)
                  ? clampf((now_ms - prev_odom_ms) * 0.001f, 0.0f, 0.18f)
                  : 0.0f;
              float mid_th = wrap_angle(odom_th + 0.5f * vth * dt_ext);
              lds_tap_mid_ox = odom_x + vx * cosf(mid_th) * dt_ext;
              lds_tap_mid_oy = odom_y + vx * sinf(mid_th) * dt_ext;
              lds_tap_mid_oth = wrap_angle(odom_th + vth * dt_ext);
              lds_tap_mid_captured = true;
            }
            lds_tap_prev_idx = idx;
            uint16_t spd_raw = (uint16_t) lds_tap_pkt_buf[2] |
                               ((uint16_t) lds_tap_pkt_buf[3] << 8);
            lds_tap_rpm = spd_raw / 64.0f;
            for (int k = 0; k < 4; ++k) {
              int deg = idx * 4 + k;
              uint8_t d0 = lds_tap_pkt_buf[4 + 4 * k];
              uint8_t d1 = lds_tap_pkt_buf[4 + 4 * k + 1];
              bool invalid = (d1 & 0x80) != 0;
              uint16_t dist = (uint16_t) d0 | ((uint16_t) (d1 & 0x3F) << 8);
              lds_tap_cur_dist_mm[deg] = invalid ? 0 : dist;
            }
            lds_tap_pkt_pos = 0;
          } else {
            lds_tap_pkts_bad_chk++;
            int next_sync = -1;
            for (int j = 1; j < 22; ++j) {
              if (lds_tap_pkt_buf[j] == 0xFA &&
                  (j == 21 || (lds_tap_pkt_buf[j + 1] >= 0xA0 && lds_tap_pkt_buf[j + 1] <= 0xF9))) {
                next_sync = j;
                break;
              }
            }
            if (next_sync > 0) {
              memmove(lds_tap_pkt_buf, lds_tap_pkt_buf + next_sync, (size_t) (22 - next_sync));
              lds_tap_pkt_pos = (uint8_t) (22 - next_sync);
            } else {
              lds_tap_pkt_pos = 0;
            }
          }
        }
      }
    }
  }
#endif
}

inline bool starts_with(const std::string &s, const char *prefix) {
  size_t plen = std::char_traits<char>::length(prefix);
  return s.size() >= plen && s.compare(0, plen, prefix) == 0;
}

inline void write_uart_line(esphome::uart::UARTComponent *uart, const std::string &line) {
  if (!uart) return;
  std::string out = line;
  if (out.empty() || out.back() != '\n') out.push_back('\n');
  uart->write_str(out.c_str());
}

inline bool queue_aux(const std::string &cmd) {
  int next = (aux_tail + 1) % AUX_CAP;
  if (next == aux_head) return false;
  aux_queue[aux_tail] = cmd;
  aux_tail = next;
  return true;
}

inline std::string ascii_lower_str(const std::string &s);
inline bool istarts_with_word(const std::string &cmd, const char *verb_lower);
inline void emit_frame(const std::string &msg);
inline std::string strip_setmotor_tokens(const std::string &cmd, uint8_t drop_clean_mask, bool drop_wheels);

inline uint8_t aux_clean_drop_mask(const char *needle, const char *exclude) {
  if (!needle) return 0;
  std::string n(needle);
  if (n == "Vacuum") return RAW_CLEAN_VAC;
  if (n == "SideBrush") return RAW_CLEAN_SIDE;
  if (n == "Brush" && exclude && std::string(exclude) == "SideBrush") return RAW_CLEAN_BRUSH;
  return 0;
}

inline void clear_aux_matching(const char *needle, const char *exclude = nullptr) {
  uint8_t drop_mask = aux_clean_drop_mask(needle, exclude);
  std::string kept[AUX_CAP];
  int n = 0;
  int idx = aux_head;
  while (idx != aux_tail) {
    const std::string &c = aux_queue[idx];
    if (drop_mask != 0 && istarts_with_word(c, "setmotor")) {
      std::string rem = strip_setmotor_tokens(c, drop_mask, false);
      if (!rem.empty()) kept[n++] = rem;
    } else {
      std::string cl = ascii_lower_str(c);
      std::string nl = ascii_lower_str(needle);
      bool match = (cl.find(nl) != std::string::npos) && (!exclude || cl.find(ascii_lower_str(exclude)) == std::string::npos);
      if (!match) kept[n++] = c;
    }
    idx = (idx + 1) % AUX_CAP;
  }
  aux_head = 0;
  aux_tail = n;
  for (int i = 0; i < n; ++i) aux_queue[i] = kept[i];
}

inline void clear_aux_side_brush_cmds() {
  clear_aux_matching("SideBrush");
}

inline bool side_brush_needs_disable() {
  return cap_side_brush || pending_side_brush_disable ||
         ((raw_clean_motor_mask & RAW_CLEAN_SIDE) != 0) ||
         ((pending_clean_off_mask & RAW_CLEAN_SIDE) != 0);
}

inline void queue_clean_motor_off(uint8_t bit, const char *needle, const char *off_cmd, const char *exclude = nullptr) {
  (void) off_cmd;
  clear_aux_matching(needle, exclude);
  pending_clean_off_mask |= bit;
}

inline uint32_t nonzero_deadline(uint32_t now_ms, uint32_t dur_ms);
inline void note_standalone_injected_stop(uint8_t count = 1) {
  if (auto_mode || passive_mode || count == 0) return;
  uint16_t tot = (uint16_t) standalone_suppress_replies + count;
  standalone_suppress_replies = (tot > 16u) ? 16u : (uint8_t) tot;
  standalone_suppress_until_ms = nonzero_deadline(esphome::millis(), 1200u);
}

inline void stop_clean_motor(esphome::uart::UARTComponent *uart, uint8_t bit, const char *needle, const char *off_cmd, const char *exclude = nullptr) {
  raw_clean_motor_mask &= (uint8_t) ~bit;
  if (auto_mode || passive_mode) {
    queue_clean_motor_off(bit, needle, off_cmd, exclude);
    return;
  }
  clear_aux_matching(needle, exclude);
  pending_clean_off_mask &= (uint8_t) ~bit;
  if (uart) { write_uart_line(uart, off_cmd); note_standalone_injected_stop(1); }
}

inline bool next_ws_token(const std::string &s, size_t &pos, std::string &tok) {
  while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos;
  if (pos >= s.size()) return false;
  size_t start = pos;
  while (pos < s.size() && s[pos] != ' ' && s[pos] != '\t' && s[pos] != '\r' && s[pos] != '\n') ++pos;
  tok = s.substr(start, pos - start);
  return true;
}

inline std::string ascii_lower_str(const std::string &s) {
  std::string out(s);
  for (size_t i = 0; i < out.size(); ++i) {
    char ch = out[i];
    if (ch >= 'A' && ch <= 'Z') out[i] = (char) (ch + ('a' - 'A'));
  }
  return out;
}

inline bool iequals(const std::string &a, const char *b_lower) {
  return ascii_lower_str(a) == b_lower;
}

inline bool istarts_with_word(const std::string &cmd, const char *verb_lower) {
  size_t pos = 0;
  std::string tok;
  if (!next_ws_token(cmd, pos, tok)) return false;
  return ascii_lower_str(tok) == verb_lower;
}

inline bool is_testmode_off_cmd(const std::string &line) {
  size_t pos = 0;
  std::string a, b, c;
  if (!next_ws_token(line, pos, a) || !next_ws_token(line, pos, b)) return false;
  if (next_ws_token(line, pos, c)) return false;
  return ascii_lower_str(a) == "testmode" && ascii_lower_str(b) == "off";
}

inline bool has_any_wheel_cmd(const std::string &cmd) {
  size_t pos = 0;
  std::string tok;
  while (next_ws_token(cmd, pos, tok)) {
    std::string low = ascii_lower_str(tok);
    if (low == "lwheeldist" || low == "rwheeldist") return true;
  }
  return false;
}

inline bool has_wheel_power_cmd(const std::string &cmd) {
  size_t pos = 0;
  std::string tok;
  while (next_ws_token(cmd, pos, tok)) {
    std::string low = ascii_lower_str(tok);
    if (low == "lwheelenable" || low == "rwheelenable" ||
        low == "lwheeldisable" || low == "rwheeldisable") return true;
  }
  return false;
}

inline bool is_any_wheel_setmotor(const std::string &cmd) {
  return istarts_with_word(cmd, "setmotor") && (has_any_wheel_cmd(cmd) || has_wheel_power_cmd(cmd));
}

inline bool peek_int_token(const std::string &cmd, size_t &pos, long &out_val) {
  size_t saved = pos;
  std::string val;
  if (!next_ws_token(cmd, saved, val)) return false;
  char *ep = nullptr;
  long v = strtol(val.c_str(), &ep, 10);
  if (ep == val.c_str()) return false;
  pos = saved;
  out_val = v;
  return true;
}

inline bool peek_nonzero_int(const std::string &cmd, size_t &pos) {
  long v = 0;
  return peek_int_token(cmd, pos, v) && v != 0;
}

inline bool is_nonzero_wheel_cmd(const std::string &cmd) {
  size_t pos = 0;
  std::string tok;
  while (next_ws_token(cmd, pos, tok)) {
    std::string low = ascii_lower_str(tok);
    if ((low == "lwheeldist" || low == "rwheeldist") && peek_nonzero_int(cmd, pos)) {
      return true;
    }
  }
  return false;
}

inline std::string strip_setmotor_tokens(const std::string &cmd, uint8_t drop_clean_mask, bool drop_wheels) {
  size_t pos = 0;
  std::string tok, nxt, out;
  if (!next_ws_token(cmd, pos, tok) || !iequals(tok, "setmotor")) return cmd;
  out = "SetMotor";
  bool kept_any = false;
  while (next_ws_token(cmd, pos, tok)) {
    std::string low = ascii_lower_str(tok);
    long v = 0;
    if ((drop_clean_mask & RAW_CLEAN_VAC) && (low == "vacuumon" || low == "vacuumoff")) continue;
    if ((drop_clean_mask & RAW_CLEAN_VAC) && low == "vacuumspeed") { peek_int_token(cmd, pos, v); continue; }
    if ((drop_clean_mask & RAW_CLEAN_BRUSH) && (low == "brushenable" || low == "brushdisable")) continue;
    if ((drop_clean_mask & RAW_CLEAN_SIDE) && (low == "sidebrushenable" || low == "sidebrushdisable")) continue;
    if ((drop_clean_mask & RAW_CLEAN_SIDE) && low == "sidebrushpower") { peek_int_token(cmd, pos, v); continue; }
    if (((drop_clean_mask & RAW_CLEAN_BRUSH) && low == "brush") ||
        ((drop_clean_mask & RAW_CLEAN_SIDE) && low == "sidebrush")) {
      size_t saved = pos;
      if (next_ws_token(cmd, saved, nxt) && iequals(nxt, "rpm")) {
        pos = saved;
        peek_int_token(cmd, pos, v);
        continue;
      }
      peek_int_token(cmd, pos, v);
      continue;
    }
    if (drop_wheels && (low == "lwheeldist" || low == "rwheeldist" || low == "speed" || low == "accel")) {
      peek_int_token(cmd, pos, v);
      continue;
    }
    if (drop_wheels && (low == "lwheelenable" || low == "rwheelenable" ||
                        low == "lwheeldisable" || low == "rwheeldisable")) {
      continue;
    }
    out.push_back(' ');
    out.append(tok);
    kept_any = true;
  }
  return kept_any ? out : "";
}

inline void reset_auto_motion_for_raw_wheels() {
  ctrl_mode = MODE_IDLE;
  v_cmd = 0.0f;
  w_cmd = 0.0f;
  edge_hold_rem_m = 0.0f;
  side_graze_until_ms = 0;
  rotating_in_place = false;
  move_allow_rear_touch = false;
  pending_motor_update = false;
  last_reverse_ms = 0;
}

inline void clear_wheels_after_stop() {
  wheels_moving = false;
  if (raw_clean_motor_mask == 0 && desired_vac_pct == 0 &&
      desired_brush_rpm == 0 && desired_side_brush_pct == 0) {
    motors_active = false;
  }
}

inline bool aux_has_wheel_activate(const std::string &cmd);

inline void apply_aux_dequeued_wheel_state(const std::string &cmd, uint32_t now_ms) {
  if (!is_any_wheel_setmotor(cmd)) return;
  if (is_nonzero_wheel_cmd(cmd)) {
    wheels_moving = true;
    motors_active = true;
    last_motion_ms = now_ms;
  } else if (!aux_has_wheel_activate(cmd)) {
    clear_wheels_after_stop();
  }
}

inline bool needs_safe_stop(bool include_auto, bool include_passive) {
  return motors_active || wheels_moving || pending_stop_wheels ||
         (include_auto && auto_mode) || (include_passive && passive_mode) ||
         pending_side_brush_disable || pending_clean_off_mask != 0 ||
         raw_clean_motor_mask != 0 ||
         desired_vac_pct != 0 || desired_brush_rpm != 0 || desired_side_brush_pct != 0;
}

inline void set_raw_clean_state(uint8_t bit, bool on, uint8_t &on_mask, uint8_t &off_mask) {
  if (on) {
    on_mask |= bit;
    off_mask &= (uint8_t) ~bit;
  } else {
    off_mask |= bit;
    on_mask &= (uint8_t) ~bit;
  }
}

inline void analyze_raw_clean_motor_cmd(const std::string &cmd, uint8_t &final_on_mask, uint8_t &final_off_mask) {
  final_on_mask = 0;
  final_off_mask = 0;
  size_t pos = 0;
  std::string tok, nxt;
  while (next_ws_token(cmd, pos, tok)) {
    std::string low = ascii_lower_str(tok);
    if (low == "vacuumon") set_raw_clean_state(RAW_CLEAN_VAC, true, final_on_mask, final_off_mask);
    else if (low == "vacuumoff") set_raw_clean_state(RAW_CLEAN_VAC, false, final_on_mask, final_off_mask);
    else if (low == "brushenable") set_raw_clean_state(RAW_CLEAN_BRUSH, true, final_on_mask, final_off_mask);
    else if (low == "brushdisable") set_raw_clean_state(RAW_CLEAN_BRUSH, false, final_on_mask, final_off_mask);
    else if (low == "sidebrushenable") set_raw_clean_state(RAW_CLEAN_SIDE, true, final_on_mask, final_off_mask);
    else if (low == "sidebrushdisable") set_raw_clean_state(RAW_CLEAN_SIDE, false, final_on_mask, final_off_mask);
    else if (low == "vacuumspeed") {
      long v = 0;
      if (peek_int_token(cmd, pos, v)) set_raw_clean_state(RAW_CLEAN_VAC, v != 0, final_on_mask, final_off_mask);
    } else if (low == "sidebrushpower") {
      long v = 0;
      if (peek_int_token(cmd, pos, v)) set_raw_clean_state(RAW_CLEAN_SIDE, v != 0, final_on_mask, final_off_mask);
    } else if (low == "brush" || low == "sidebrush") {
      uint8_t bit = (low == "brush") ? RAW_CLEAN_BRUSH : RAW_CLEAN_SIDE;
      size_t saved = pos;
      long v = 0;
      if (next_ws_token(cmd, saved, nxt) && iequals(nxt, "rpm") && peek_int_token(cmd, saved, v)) {
        pos = saved;
        set_raw_clean_state(bit, v != 0, final_on_mask, final_off_mask);
      } else if (peek_int_token(cmd, pos, v)) {
        set_raw_clean_state(bit, v != 0, final_on_mask, final_off_mask);
      }
    }
  }
}

inline bool update_raw_clean_motor_mask(const std::string &cmd, uint8_t &mask) {
  uint8_t on_m = 0, off_m = 0;
  analyze_raw_clean_motor_cmd(cmd, on_m, off_m);
  mask = (uint8_t) ((mask & (uint8_t) ~off_m) | on_m);
  return on_m != 0;
}

inline int aux_free_slots() {
  return (AUX_CAP - 1) - ((aux_tail - aux_head + AUX_CAP) % AUX_CAP);
}

inline uint8_t raw_clean_off_mask_of(const std::string &cmd) {
  uint8_t on_m = 0, off_m = 0;
  analyze_raw_clean_motor_cmd(cmd, on_m, off_m);
  return off_m;
}

inline uint8_t raw_clean_on_mask_of(const std::string &cmd) {
  uint8_t on_m = 0, off_m = 0;
  analyze_raw_clean_motor_cmd(cmd, on_m, off_m);
  return on_m;
}

inline bool has_active_clean_motor_cmd(const std::string &cmd) {
  return raw_clean_on_mask_of(cmd) != 0;
}

inline bool aux_has_wheel_activate(const std::string &cmd) {
  if (!istarts_with_word(cmd, "setmotor")) return false;
  size_t pos = 0;
  std::string tok;
  while (next_ws_token(cmd, pos, tok)) {
    std::string low = ascii_lower_str(tok);
    if (low == "lwheelenable" || low == "rwheelenable") return true;
  }
  return has_any_wheel_cmd(cmd) && is_nonzero_wheel_cmd(cmd);
}

inline uint8_t aux_clean_activate_mask(const std::string &cmd) {
  if (!istarts_with_word(cmd, "setmotor")) return 0;
  uint8_t on_m = raw_clean_on_mask_of(cmd);
  size_t pos = 0;
  std::string tok;
  while (next_ws_token(cmd, pos, tok)) {
    if (iequals(tok, "vacuumspeed")) {
      long v = 0;
      if (peek_int_token(cmd, pos, v) && v > 0) on_m |= RAW_CLEAN_VAC;
    }
  }
  return on_m;
}

inline const char *aux_cmd_interlock_tag(const std::string &cmd) {
  uint8_t on_m = aux_clean_activate_mask(cmd);
  if (on_m & RAW_CLEAN_VAC) return "vac";
  if (on_m & RAW_CLEAN_BRUSH) return "brush";
  if (on_m & RAW_CLEAN_SIDE) return "side_brush";
  if (aux_has_wheel_activate(cmd)) return "wheels";
  return nullptr;
}

inline bool aux_queue_has_wheel_activate() {
  int idx = aux_head;
  while (idx != aux_tail) {
    if (aux_has_wheel_activate(aux_queue[idx])) return true;
    idx = (idx + 1) % AUX_CAP;
  }
  return false;
}

inline void clear_interlocked_cmd_state(const std::string &cmd) {
  uint8_t on_m = aux_clean_activate_mask(cmd);
  if (on_m & RAW_CLEAN_VAC) {
    if ((raw_clean_motor_mask & RAW_CLEAN_VAC) != 0 || desired_vac_pct > 0) pending_clean_off_mask |= RAW_CLEAN_VAC;
    desired_vac_pct = 0;
    vac_rearm_cnt = 0;
    raw_clean_motor_mask &= (uint8_t) ~RAW_CLEAN_VAC;
    emit_frame("#E MOTOR_INTERLOCK vac\x1A");
  }
  if (on_m & RAW_CLEAN_BRUSH) {
    if ((raw_clean_motor_mask & RAW_CLEAN_BRUSH) != 0 || desired_brush_rpm > 0) pending_clean_off_mask |= RAW_CLEAN_BRUSH;
    desired_brush_rpm = 0;
    brush_rearm_cnt = 0;
    raw_clean_motor_mask &= (uint8_t) ~RAW_CLEAN_BRUSH;
    emit_frame("#E MOTOR_INTERLOCK brush\x1A");
  }
  if (on_m & RAW_CLEAN_SIDE) {
    if ((raw_clean_motor_mask & RAW_CLEAN_SIDE) != 0 || desired_side_brush_pct > 0) pending_clean_off_mask |= RAW_CLEAN_SIDE;
    desired_side_brush_pct = 0;
    side_brush_rearm_cnt = 0;
    raw_clean_motor_mask &= (uint8_t) ~RAW_CLEAN_SIDE;
    emit_frame("#E MOTOR_INTERLOCK side_brush\x1A");
  }
  if (aux_has_wheel_activate(cmd)) {
    rear_clear_until_ms = 0;
    rear_clear_recovery_cmd.clear();
    if (!aux_queue_has_wheel_activate() && ctrl_mode == MODE_IDLE &&
        !wheels_moving && !pending_stop_wheels) {
      clear_wheels_after_stop();
    }
    emit_frame("#E MOTOR_INTERLOCK wheels\x1A");
  }
}

inline void clear_aux() {
  aux_head = 0;
  aux_tail = 0;
}

inline void clear_activating_aux() {
  std::string kept[AUX_CAP];
  std::string dropped[AUX_CAP];
  int n = 0, dn = 0;
  int idx = aux_head;
  while (idx != aux_tail) {
    const std::string &c = aux_queue[idx];
    if (aux_cmd_interlock_tag(c) == nullptr) kept[n++] = c;
    else dropped[dn++] = c;
    idx = (idx + 1) % AUX_CAP;
  }
  aux_head = 0;
  aux_tail = n;
  for (int i = 0; i < n; ++i) aux_queue[i] = kept[i];
  for (int i = 0; i < dn; ++i) clear_interlocked_cmd_state(dropped[i]);
}

inline void clear_aux_wheel_cmds() {
  std::string kept[AUX_CAP];
  int n = 0;
  int idx = aux_head;
  while (idx != aux_tail) {
    const std::string &c = aux_queue[idx];
    if (is_any_wheel_setmotor(c)) {
      std::string rem = strip_setmotor_tokens(c, 0, true);
      if (!rem.empty()) kept[n++] = rem;
    } else {
      kept[n++] = c;
    }
    idx = (idx + 1) % AUX_CAP;
  }
  aux_head = 0;
  aux_tail = n;
  for (int i = 0; i < n; ++i) {
    aux_queue[i] = kept[i];
  }
}

inline bool reject_if_analog_refresh_pending() {
  if (analog_refresh_pending && cap_analog) {
    emit_frame("#E MOTOR_INTERLOCK wheels\x1A");
    return true;
  }
  return false;
}

inline bool drop_queued_wheel_activates() {
  std::string kept[AUX_CAP];
  std::string dropped[AUX_CAP];
  int n = 0, dn = 0;
  int idx = aux_head;
  while (idx != aux_tail) {
    const std::string &c = aux_queue[idx];
    if (aux_has_wheel_activate(c)) dropped[dn++] = c;
    else kept[n++] = c;
    idx = (idx + 1) % AUX_CAP;
  }
  aux_head = 0;
  aux_tail = n;
  for (int i = 0; i < n; ++i) aux_queue[i] = kept[i];
  for (int i = 0; i < dn; ++i) clear_interlocked_cmd_state(dropped[i]);
  return dn > 0;
}

inline void fail_closed_analog_refresh() {
  analog_refresh_pending = false;
  analog_refresh_until_ms = 0;
  bool emitted_wheels = drop_queued_wheel_activates();
  bool had_motion = (ctrl_mode != MODE_IDLE) || wheels_moving;
  if (had_motion) {
    ctrl_mode = MODE_IDLE;
    v_cmd = 0.0f;
    w_cmd = 0.0f;
    if (wheels_moving) {
      pending_stop_wheels = true;
    } else {
      clear_wheels_after_stop();
    }
    if (!emitted_wheels) emit_frame("#E MOTOR_INTERLOCK wheels\x1A");
  }
}

inline void evict_rear_clear_recovery_aux() {
  std::string target = rear_clear_recovery_cmd;
  rear_clear_until_ms = 0;
  rear_clear_recovery_cmd.clear();
  if (target.empty()) return;
  std::string kept[AUX_CAP];
  std::string dropped[AUX_CAP];
  int n = 0, dn = 0;
  int idx = aux_head;
  while (idx != aux_tail) {
    const std::string &c = aux_queue[idx];
    if (c == target) dropped[dn++] = c;
    else kept[n++] = c;
    idx = (idx + 1) % AUX_CAP;
  }
  aux_head = 0;
  aux_tail = n;
  for (int i = 0; i < n; ++i) aux_queue[i] = kept[i];
  for (int i = 0; i < dn; ++i) clear_interlocked_cmd_state(dropped[i]);
}

inline bool tcp_tx_failed = false;

inline void close_client(esphome::uart::UARTComponent *uart, bool mark_abnormal = false);

inline void flush_tx(esphome::uart::UARTComponent *uart = nullptr) {
  if (uart && tcp_tx_failed) {
    tcp_tx_failed = false;
    close_client(uart);
    return;
  }
  if (client_fd < 0 || tx_tcp_buf.empty()) return;
  while (!tx_tcp_buf.empty()) {
    int n = ::send(client_fd, tx_tcp_buf.data(), tx_tcp_buf.size(), MSG_DONTWAIT);
    if (n > 0) {
      tx_tcp_buf.erase(0, static_cast<size_t>(n));
      continue;
    }
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      return;
    }
    ESP_LOGW(TAG, "TCP send failed n=%d errno=%d -> closing client", n, errno);
    if (uart) {
      tcp_tx_failed = false;
      close_client(uart);
    } else {
      tcp_tx_failed = true;
      tx_tcp_buf.clear();
    }
    return;
  }
}

inline void queue_tcp_bytes(const char *data, size_t len) {
  if (client_fd < 0 || !data || len == 0) return;
  if (tx_tcp_buf.size() + len > 16384) {
    ESP_LOGW(TAG, "TCP TX buffer full (%u + %u bytes), dropping stale prefix",
             (unsigned) tx_tcp_buf.size(), (unsigned) len);
    tx_tcp_buf.clear();
  }
  tx_tcp_buf.append(data, len);
  flush_tx();
}

inline void emit_frame(const std::string &msg) {
  if (client_fd < 0 || msg.empty()) return;
  std::string out = msg;
  if (out.back() != '\x1A') out.push_back('\x1A');
  queue_tcp_bytes(out.data(), out.size());
}

inline void write_wheel_stop(esphome::uart::UARTComponent *uart) {
  if (!uart) return;
  if (stop_dist_mm <= 0) {
    uart->write_str("SetMotor LWheelDist 0 RWheelDist 0 Speed 0\n");
    return;
  }
  char cmd[64];
  snprintf(cmd, sizeof(cmd), "SetMotor LWheelDist %d RWheelDist %d Speed 20\n", stop_dist_mm, stop_dist_mm);
  uart->write_str(cmd);
}

inline void reset_cliff_debounce_state() {
  cliff_streak = 0;
  cliff_last_trip_ms = 0;
  cliff_confirm_pending = false;
  cliff_confirm_until_ms = 0;
  cliff_post_retract_verify = false;
  cliff_post_retract_until_ms = 0;
}

inline void reset_cliff_avoid_budget() {
  cliff_avoid_count = 0;
  cliff_avoid_window_ms = 0;
}

inline void send_safe_stop(esphome::uart::UARTComponent *uart) {
  if (uart) {
    write_wheel_stop(uart);
    uart->write_str("SetMotor VacuumOff\n");
    uart->write_str("SetMotor BrushDisable\n");
    if (side_brush_needs_disable()) {
      uart->write_str("SetMotor SideBrushDisable\n");
    }
  }
  pending_side_brush_disable = false;
  pending_clean_off_mask = 0;
  raw_clean_motor_mask = 0;
  clear_aux();
  rear_clear_until_ms = 0;
  rear_clear_recovery_cmd.clear();
  analog_refresh_pending = false;
  analog_refresh_until_ms = 0;
  side_graze_until_ms = 0;
  retract_hold_until_ms = 0;
  cliff_retract_hold_until_ms = 0;
  reset_cliff_debounce_state();
  reset_cliff_avoid_budget();
  standalone_suppress_replies = 0;
  standalone_suppress_until_ms = 0;
  wait_interrupted_by_stop = false;
  last_reverse_ms = 0;
  move_allow_rear_touch = false;
  desired_vac_pct = 0;
  desired_brush_rpm = 0;
  desired_side_brush_pct = 0;
  vac_rearm_cnt = 0;
  brush_rearm_cnt = 0;
  side_brush_rearm_cnt = 0;
  motors_active = false;
  wheels_moving = false;
  v_cmd = 0.0f;
  w_cmd = 0.0f;
  ctrl_mode = MODE_IDLE;
  edge_hold_rem_m = 0.0f;
  side_graze_until_ms = 0;
  rotating_in_place = false;
  pending_motor_update = false;
  pending_stop_wheels = false;
  wait_interrupted_by_stop = false;
  retract_hold_until_ms = 0;
  cliff_retract_hold_until_ms = 0;
  standalone_suppress_replies = 0;
  standalone_suppress_until_ms = 0;
  lds_axis_prev_valid = false;
  lds_room_axis_valid = false;
  lds_room_axis_world_rad = 0.0f;
}

inline uint32_t nonzero_deadline(uint32_t now_ms, uint32_t dur_ms) {
  uint32_t d = now_ms + dur_ms;
  return (d == 0) ? 1u : d;
}

inline bool cliff_hold_active(uint32_t now_ms) {
  return cliff_retract_hold_until_ms != 0 && ms_before(now_ms, cliff_retract_hold_until_ms);
}

inline bool cliff_retracting_now(uint32_t now_ms) {
  return cliff_hold_active(now_ms) && retract_hold_until_ms != 0 && ms_before(now_ms, retract_hold_until_ms);
}

inline void stop_wheels_only(esphome::uart::UARTComponent *uart) {
  retract_hold_until_ms = 0;
  if (!cliff_hold_active(esphome::millis())) cliff_retract_hold_until_ms = 0;
  if (uart && wheels_moving) {
    if (!in_uart_rx_body && wait_state != WAIT_NONE && wait_state != WAIT_SETMOTOR) {
      wait_interrupted_by_stop = true;
    }
    write_wheel_stop(uart);
    wait_state = WAIT_SETMOTOR;
    wait_sent_ms = esphome::millis();
    pending_stop_wheels = false;
  }
  wheels_moving = false;
  v_cmd = 0.0f;
  w_cmd = 0.0f;
}

inline void soft_stop_wheels(esphome::uart::UARTComponent *uart) {
  if (uart && wheels_moving) {
    float vL = v_cmd - 0.5f * w_cmd * wheel_base_m;
    float vR = v_cmd + 0.5f * w_cmd * wheel_base_m;
    float max_w = fmaxf(fabsf(vL), fabsf(vR));
    if (max_w > 0.025f) {
      int dL = (int) lroundf(clampf(0.5f * vL * 0.35f, -0.025f, 0.025f) * 1000.0f);
      int dR = (int) lroundf(clampf(0.5f * vR * 0.35f, -0.025f, 0.025f) * 1000.0f);
      if (dL == 0 && fabsf(vL) > 0.02f) dL = (vL > 0.0f) ? 3 : -3;
      if (dR == 0 && fabsf(vR) > 0.02f) dR = (vR > 0.0f) ? 3 : -3;
      int spd = (int) lroundf(clampf(max_w * 0.55f, 0.018f, 0.060f) * 1000.0f);
      char cmd[72];
      snprintf(cmd, sizeof(cmd), "SetMotor LWheelDist %d RWheelDist %d Speed %d", dL, dR, spd);
      write_uart_line(uart, cmd);
    } else if (stop_dist_mm <= 0) {
      write_wheel_stop(uart);
    } else {
      int d = (v_cmd < -0.002f) ? -stop_dist_mm : stop_dist_mm;
      char cmd[72];
      snprintf(cmd, sizeof(cmd), "SetMotor LWheelDist %d RWheelDist %d Speed 18", d, d);
      write_uart_line(uart, cmd);
    }
    wait_state = WAIT_SETMOTOR;
    wait_sent_ms = esphome::millis();
  }
  wheels_moving = false;
  v_cmd = 0.0f;
  w_cmd = 0.0f;
}

inline void brake_and_retract(esphome::uart::UARTComponent *uart, int dL, int dR, int spd, bool is_cliff_retract = false) {
  clear_aux();
  rear_clear_until_ms = 0;
  rear_clear_recovery_cmd.clear();
  ctrl_mode = MODE_IDLE;
  last_reverse_ms = 0;
  move_allow_rear_touch = false;
  edge_hold_rem_m = 0.0f;
  side_graze_until_ms = 0;
  rotating_in_place = false;
  pending_motor_update = false;
  pending_stop_wheels = false;
  bool is_stop_brake = (dL == 0 && dR == 0) || (dL == stop_dist_mm && dR == stop_dist_mm);
  wheels_moving = !is_stop_brake;
  v_cmd = 0.0f;
  w_cmd = 0.0f;
  last_motion_ms = esphome::millis();
  if (!is_stop_brake && spd > 0) {
    uint32_t dur_ms = (uint32_t) (fmaxf(fabsf((float) dL), fabsf((float) dR)) * 1000.0f / (float) spd) + 150u;
    if (dur_ms > 1200u) dur_ms = 1200u;
    retract_hold_until_ms = nonzero_deadline(last_motion_ms, dur_ms);
    if (is_cliff_retract) cliff_retract_hold_until_ms = retract_hold_until_ms;
    else if (!cliff_hold_active(last_motion_ms)) cliff_retract_hold_until_ms = 0;
  } else {
    retract_hold_until_ms = 0;
    if (is_cliff_retract) {
      cliff_retract_hold_until_ms = nonzero_deadline(last_motion_ms, 700u);
    } else if (!cliff_hold_active(last_motion_ms)) {
      cliff_retract_hold_until_ms = 0;
    }
  }
  motors_active = true;
  if (uart) {
    char cmd[72];
    snprintf(cmd, sizeof(cmd), "SetMotor LWheelDist %d RWheelDist %d Speed %d", dL, dR, spd);
    write_uart_line(uart, cmd);
    wait_state = WAIT_SETMOTOR;
    wait_sent_ms = last_motion_ms;
  }
}

inline void trigger_uart_recovery(esphome::uart::UARTComponent *uart, const char *reason) {
  if (!auto_mode || client_fd < 0 || uart_recovering) return;
  ESP_LOGW(TAG, "UART fault (%s) -> starting graceful recovery", reason ? reason : "unknown");
  if (uart) {
    write_wheel_stop(uart);
    if ((pending_clean_off_mask & RAW_CLEAN_VAC) || (raw_clean_motor_mask & RAW_CLEAN_VAC) || desired_vac_pct > 0) {
      write_uart_line(uart, "SetMotor VacuumOff");
    }
    if ((pending_clean_off_mask & RAW_CLEAN_BRUSH) || (raw_clean_motor_mask & RAW_CLEAN_BRUSH) || desired_brush_rpm > 0) {
      write_uart_line(uart, "SetMotor BrushDisable");
    }
    if (pending_side_brush_disable || (pending_clean_off_mask & RAW_CLEAN_SIDE) ||
        (raw_clean_motor_mask & RAW_CLEAN_SIDE) || desired_side_brush_pct > 0) {
      write_uart_line(uart, "SetMotor SideBrushDisable");
    }
  }
  ctrl_mode = MODE_IDLE;
  last_reverse_ms = 0;
  edge_hold_rem_m = 0.0f;
  side_graze_until_ms = 0;
  rotating_in_place = false;
  move_allow_rear_touch = false;
  pending_motor_update = false;
  pending_stop_wheels = false;
  wait_interrupted_by_stop = false;
  retract_hold_until_ms = 0;
  cliff_retract_hold_until_ms = 0;
  reset_cliff_debounce_state();
  reset_cliff_avoid_budget();
  standalone_suppress_replies = 0;
  standalone_suppress_until_ms = 0;
  pending_side_brush_disable = false;
  pending_clean_off_mask = 0;
  raw_clean_motor_mask = 0;
  desired_vac_pct = 0;
  desired_brush_rpm = 0;
  desired_side_brush_pct = 0;
  vac_rearm_cnt = 0;
  brush_rearm_cnt = 0;
  side_brush_rearm_cnt = 0;
  wheels_moving = false;
  motors_active = false;
  v_cmd = 0.0f;
  w_cmd = 0.0f;
  rear_clear_until_ms = 0;
  rear_clear_recovery_cmd.clear();
  analog_refresh_pending = false;
  analog_refresh_until_ms = 0;
  auto_digital_polled = false;
  auto_power_polled = false;
  wheel_drops = false;
  raw_wheel_drop = false;
  wheel_drop_streak = 0;
  wheel_drop_start_ms = 0;
  wheel_drop_clear_ms = 0;
  ext_pwr = 0;
  vext_v = 0.0f;
  analog_seen = false;
  last_chg_ms = 0;
  clear_aux();
  int prev_ws = (int) wait_state;
  wait_state = WAIT_NONE;
  odom_init = false;
  uart_dead = false;
  uart_recovering = true;
  uart_recover_attempts = 0;
  uart_recover_step = 0;
  uart_recover_next_ms = esphome::millis() + 250;
  uart_consec_timeouts = 0;
  uart_bad_resp_streak = 0;
  char fbuf[64];
  snprintf(fbuf, sizeof(fbuf), "#E UART_FAULT %s w=%d\x1A", reason ? reason : "unknown", prev_ws);
  emit_frame(fbuf);
}

inline void reset_auto_state() {
  ctrl_mode = MODE_IDLE;
  motion_profile = PROFILE_TRANSIT;
  wait_state = WAIT_NONE;
  need_sensors = false;
  fast_cycles_since_lds = 0;
  fast_cycles_since_analog = 0;
  fast_cycles_since_accel = 0;
  pending_motor_update = false;
  pending_stop_wheels = false;
  wait_interrupted_by_stop = false;
  retract_hold_until_ms = 0;
  cliff_retract_hold_until_ms = 0;
  reset_cliff_debounce_state();
  reset_cliff_avoid_budget();
  standalone_suppress_replies = 0;
  standalone_suppress_until_ms = 0;
  pending_side_brush_disable = false;
  pending_clean_off_mask = 0;
  raw_clean_motor_mask = 0;
  move_allow_rear_touch = false;
  in_uart_rx_chain = false;
  ensure_trig_luts();
  lfront_onset_ms = 0;
  rfront_onset_ms = 0;
  front_clear_ms = 0;
  passive_last_motors_ms = 0;
  passive_last_lds_ms = 0;
  passive_last_chg_ms = 0;
  passive_last_dig_ms = 0;
  auto_digital_polled = false;
  auto_power_polled = false;
  wait_interrupted_by_stop = false;
  retract_hold_until_ms = 0;
  cliff_retract_hold_until_ms = 0;
  standalone_suppress_replies = 0;
  standalone_suppress_until_ms = 0;
  last_uart_rx_ms = 0;
  last_telem_ms = 0;
  uart_consec_timeouts = 0;
  uart_bad_resp_streak = 0;
  uart_recovering = false;
  uart_recover_attempts = 0;
  uart_recover_step = 0;
  uart_recover_next_ms = 0;
  uart_dead = false;
  clear_aux();
  path_len = 0;
  path_idx = 0;
  path_has_yaw = false;
  path_end_is_mid = false;
  path_final_yaw = 0.0f;
  rotating_in_place = false;
  vel_target_v = 0.0f;
  vel_target_w = 0.0f;
  odom_init = false;
  prev_wl_mm = 0.0f;
  prev_wr_mm = 0.0f;
  odom_x = 0.0f;
  odom_y = 0.0f;
  odom_th = 0.0f;
  vx = 0.0f;
  vth = 0.0f;
  tf_x = 0.0f;
  tf_y = 0.0f;
  tf_yaw = 0.0f;
  v_cmd = 0.0f;
  w_cmd = 0.0f;
  last_ctrl_ms = esphome::millis();
  last_lds_ms = 0;
  last_lds_attempt_ms = 0;
  last_lds_rearm_ms = 0;
  lds_scan_odom_x = 0.0f;
  lds_scan_odom_y = 0.0f;
  lds_scan_odom_th = 0.0f;
  last_chg_ms = 0;
  last_analog_ms = 0;
  analog_seen = false;
  analog_refresh_pending = false;
  analog_refresh_until_ms = 0;
  wheel_drops = false;
  raw_wheel_drop = false;
  wheel_drop_streak = 0;
  wheel_drop_start_ms = 0;
  wheel_drop_clear_ms = 0;
  wheel_drop_settle_tries = 0;
  wheel_drop_ctx_backing = false;
  wheel_drop_ctx_dock_back = false;
  wheel_drop_ctx_fwd = false;
  wheel_drop_ctx_rotate = false;
  wheel_drop_ctx_w = 0.0f;
  lds_axis_prev_valid = false;
  lds_axis_prev_rad = 0.0f;
  lds_axis_prev_oth = 0.0f;
  lds_axis_prev_ms = 0;
  lds_room_axis_valid = false;
  lds_room_axis_world_rad = 0.0f;
  lds_heading_fixes = 0;
  bumper_cooldown_ms = 0;
  bumper_rear_tight_latched = false;
  side_graze_until_ms = 0;
  side_graze_dir = 0.0f;
  side_graze_count = 0;
  side_graze_window_ms = 0;
  side_graze_last_mask = 0;
  side_graze_emit_ms = 0;
  last_reverse_ms = 0;
  rear_clear_until_ms = 0;
  rear_clear_recovery_cmd.clear();
  rear_clear_cooldown_ms = 0;
  forward_snag_cooldown_ms = 0;
  drop_clear_is_fwd = true;
  lds_front_m = 9.9f;
  lds_left_m = 9.9f;
  lds_right_m = 9.9f;
  lds_rear_m = 9.9f;
  lds_left_lat_m = 9.9f;
  lds_right_lat_m = 9.9f;
  for (int i = 0; i < 72; ++i) {
    lds_ring[i] = 9.9f;
    lds_ring_px[i] = 0.0f;
    lds_ring_py[i] = 0.0f;
  }
  memset(lds_dist_mm, 0, sizeof(lds_dist_mm));
  lds_edge_fit_valid = false;
  lds_edge_fit_ry_zero = 0.0f;
  lds_edge_fit_slope = 0.0f;
  lds_edge_fit_wall_odom_yaw = 0.0f;
  lds_edge_fit_sin_wy = 0.0f;
  lds_edge_fit_cos_wy = 1.0f;
  lds_edge_fit_ry_center_proj = 0.0f;
  lds_edge_fit_ry_front_proj = 0.0f;
  lds_scan_front_box_fit = 9.9f;
  lds_scan_front_box_nofit = 9.9f;
  lds_scan_front_box_sym = 9.9f;
  lds_scan_fr_intrude_fit = 0;
  lds_scan_fr_intrude_nofit = 0;
  lds_scan_fr_step_fit = false;
  lds_scan_fr_step_nofit = false;
  lds_tap_active = false;
  lds_tap_ever_active = false;
  lds_tap_last_scan_ms = 0;
  lds_tap_last_good_scan_ms = 0;
  lds_tap_new_scan_ready = false;
  lds_tap_mid_captured = false;
  lds_tap_mid_ox = 0.0f;
  lds_tap_mid_oy = 0.0f;
  lds_tap_mid_oth = 0.0f;
  lds_tap_scan_ox = 0.0f;
  lds_tap_scan_oy = 0.0f;
  lds_tap_scan_oth = 0.0f;
  auto_mode_start_ms = 0;
  last_lds_tcp_emit_ms = 0;
  lds_post_stop_scans = 0;
  lds_source_reported = 0;
  last_telem_emit_ms = 0;
  prev_emitted_bump_mask = 0;
  prev_emitted_drops = false;
  prev_emitted_ext_pwr = -1;
  prev_emitted_mode = -1;
  prev_emitted_path_idx = -1;
  obstacle_cooldown_ms = 0;
  wall_sensor_mm = -1.0f;
  last_lds_wall_gap_mm = -1.0f;
  accel_valid = false;
  tilt_pitch_deg = 0.0f;
  tilt_roll_deg = 0.0f;
  last_accel_ms = 0;
  fast_cycles_since_accel = 0;
  accel_prev_vx = 0.0f;
  accel_prev_ms = 0;
  dock_init_max_m = 0.75f;
  prev_edge_gap_m = -1.0f;
  edge_psi_trim = 0.0f;
  edge_graze_cushion_m = 0.0f;
  edge_hold_rem_m = 0.0f;
  wall_sensor_ms = 0;
  desired_vac_pct = 0;
  desired_brush_rpm = 0;
  desired_side_brush_pct = 0;
  vac_rpm = 0;
  brush_rpm = 0;
  side_brush_rpm = 0;
  side_brush_rpm_seen = false;
  side_brush_rpm_key_seen = false;
  side_brush_ma = 0;
  side_brush_ma_seen = false;
  clean_motor_rearm_ms = 0;
  vac_rearm_cnt = 0;
  brush_rearm_cnt = 0;
  side_brush_rearm_cnt = 0;
  move_stall_ms = 0;
  move_last_prog_m = 0.0f;
  rot_stall_ms = 0;
  rot_last_th = 0.0f;
  rot_backed_m = 0.0f;
  rot_back_ox = 0.0f;
  rot_back_oy = 0.0f;
  ext_pwr = 0;
  vext_v = 0.0f;
  wheels_moving = false;
  motors_active = false;
  move_hold_yaw = 0.0f;
  rotate_is_rel = false;
  dock_wiggle_start_m = 0.25f;
  dock_in_wiggle = false;
  dock_wiggle_phase_ms = 0;
  dock_wiggle_start_ms = 0;
  dock_hold_yaw = 0.0f;
  dock_stall_ms = 0;
  dock_last_progress_m = 0.0f;
  dock_pwr_confirm = 0;
  dock_seat_stage = 0;
  dock_seat_until_ms = 0;
  dock_rock_start_ms = 0;
}

inline void close_client(esphome::uart::UARTComponent *uart, bool mark_abnormal) {
  tcp_tx_failed = false;
  bool was_active = auto_mode || passive_mode;
  uint32_t now_ms = esphome::millis();
  if (now_ms == 0) now_ms = 1u;
  if (mark_abnormal && was_active) {
    last_active_session_ms = now_ms;
    last_idle_uart_ping_ms = now_ms;
    if (wifi_zombie_since_ms == 0) {
      wifi_zombie_since_ms = now_ms;
      wifi_zombie_kicked = false;
    }
  }
  if (needs_safe_stop(true, true)) {
    send_safe_stop(uart);
  }
  auto_mode = false;
  passive_mode = false;
  reset_auto_state();
  side_brush_host_disabled = false;
  if (client_fd >= 0) {
    char drain_buf[64];
    while (::recv(client_fd, drain_buf, sizeof(drain_buf), MSG_DONTWAIT) > 0) {}
    ::shutdown(client_fd, SHUT_WR);
    ::close(client_fd);
    client_fd = -1;
  }
  client_connected_ms = 0;
  last_host_rx_ms = 0;
  wifi_roam_host_hint = false;
  wifi_roam_scan_was_hint = false;
  rx_cmd_buf.clear();
  tx_tcp_buf.clear();
}

inline void set_wifi_active_ps(bool disable_ps) {
  if (disable_ps && !wifi_ps_disabled) {
    esp_wifi_set_ps(WIFI_PS_NONE);
    wifi_ps_disabled = true;
    ESP_LOGI(TAG, "WiFi power save disabled (WIFI_PS_NONE) while Nav2 bridge active");
  } else if (!disable_ps && wifi_ps_disabled) {
    esp_wifi_set_ps(WIFI_PS_MIN_MODEM);
    wifi_ps_disabled = false;
    ESP_LOGI(TAG, "WiFi power save restored (WIFI_PS_MIN_MODEM)");
  }
}

inline void stop_bridge(esphome::uart::UARTComponent *uart) {
  set_wifi_active_ps(false);
  bool was_active = needs_safe_stop(true, true);
  if (was_active) {
    send_safe_stop(uart);
    if (uart) {
      uart->write_str("SetLDSRotation Off\n");
      uart->write_str("TestMode Off\n");
    }
  }
  auto_mode = false;
  passive_mode = false;
  close_client(uart);
  if (listen_fd >= 0) {
    ::close(listen_fd);
    listen_fd = -1;
  }
  rx_cmd_buf.clear();
  tx_tcp_buf.clear();
}

inline void get_map_pose(float &mx, float &my, float &mth) {
  float c = cosf(tf_yaw);
  float s = sinf(tf_yaw);
  mx = tf_x + c * odom_x - s * odom_y;
  my = tf_y + s * odom_x + c * odom_y;
  mth = wrap_angle(tf_yaw + odom_th);
}

inline void emit_telemetry() {
  uint32_t now_ms = esphome::millis();
  last_telem_ms = now_ms;
  last_telem_emit_ms = now_ms;
  prev_emitted_bump_mask = last_bump_mask;
  prev_emitted_drops = wheel_drops;
  prev_emitted_ext_pwr = ext_pwr;
  prev_emitted_mode = (int) ctrl_mode;
  prev_emitted_path_idx = path_idx;
  char buf[304];
  int len = snprintf(
      buf, sizeof(buf),
      "#T %lu %.4f %.4f %.4f %.3f %.3f %u %d %d %.1f %d %d %.2f %d %d %.1f %.1f %.2f %.2f\x1A",
      (unsigned long) now_ms,
      odom_x, odom_y, odom_th, vx, vth,
      (unsigned) last_bump_mask, wheel_drops ? 1 : 0,
      ext_pwr, fuel_pct, (int) ctrl_mode, path_idx, vext_v,
      vac_rpm, brush_rpm, wall_sensor_mm, last_lds_wall_gap_mm,
      tilt_pitch_deg, tilt_roll_deg);
  if (len > 0) queue_tcp_bytes(buf, (size_t) len);
}

inline bool parse_finite_float(const char *s, float &out) {
  if (!s) return false;
  const char *p = s;
  while (*p == ' ' || *p == '\r' || *p == '\t') p++;
  const char *num = (*p == '+' || *p == '-') ? (p + 1) : p;
  if (!((*num >= '0' && *num <= '9') || *num == '.')) return false;
  if (num[0] == '0' && (num[1] == 'x' || num[1] == 'X')) return false;
  char *end = nullptr;
  float v = strtof(p, &end);
  if (end == p || !std::isfinite(v)) return false;
  while (*end == ' ' || *end == '\r' || *end == '\t') end++;
  if (*end != '\0' && *end != '\n' && *end != ',') return false;
  out = v;
  return true;
}

inline bool parse_strict_int(const char *s, int &out) {
  if (!s) return false;
  const char *p = s;
  while (*p == ' ' || *p == '\r' || *p == '\t') p++;
  const char *num = (*p == '+' || *p == '-') ? (p + 1) : p;
  if (*num < '0' || *num > '9') return false;
  errno = 0;
  char *end = nullptr;
  long v = strtol(p, &end, 10);
  if (end == p || errno == ERANGE || v < INT_MIN || v > INT_MAX) return false;
  while (*end == ' ' || *end == '\r' || *end == '\t') end++;
  if (*end != '\0' && *end != '\n' && *end != ',') return false;
  out = (int) v;
  return true;
}

inline bool is_docked_power() {
  return ext_pwr == 1 || vext_v >= 10.0f;
}

inline bool is_bounded_undock_move() {
  return ctrl_mode == MODE_MOVE && move_dir > 0.0f && move_target_m > 0.0f && move_target_m <= 0.605f;
}

inline void apply_vext_hysteresis(float vext, int raw_ext = -1) {
  vext_v = vext;
  if (vext >= 10.0f) ext_pwr = 1;
  else if (vext < 5.0f) ext_pwr = 0;
  else if (raw_ext == 0 || raw_ext == 1) ext_pwr = raw_ext;
}

inline void lds_ray_body_xy(int deg, float rm, float &bx, float &by) {
  float px_raw = rm * lut_cos_deg[deg];
  float py_raw = rm * lut_sin_deg[deg];
  float u = lds_lat_offset_m / rm;
  float inv_s = 1.0f / (1.0f + 0.5f * u * u);
  bx = laser_x_offset + (px_raw + py_raw * u) * inv_s;
  by = laser_y_offset + (py_raw - px_raw * u) * inv_s;
}

inline bool lds_front_lunge_clear(float lunge_m) {
  if (lds_front_m < (turret_to_front_m() + lunge_m)) return false;
  ensure_trig_luts();
  const float x_lim = chassis_eff_front_x() + lunge_m;
  const float y_lim = chassis_eff_half_w() + 0.02f;
  for (int deg = 0; deg < 360; ++deg) {
    uint16_t dist = lds_dist_mm[deg];
    if (dist < lds_min_mm || dist > lds_max_mm) continue;
    float bx = 0.0f, by = 0.0f;
    lds_ray_body_xy(deg, dist * 0.001f, bx, by);
    if (bx > 0.0f && bx < x_lim && fabsf(by) <= y_lim) return false;
  }
  return true;
}

inline bool lds_rear_retract_clear(float retract_m) {
  if (lds_rear_m < (turret_to_rear_m() + retract_m)) return false;
  ensure_trig_luts();
  const float x_lim = -(chassis_eff_rear_r() + retract_m);
  const float y_lim = chassis_eff_half_w() + 0.02f;
  for (int deg = 0; deg < 360; ++deg) {
    uint16_t dist = lds_dist_mm[deg];
    if (dist < lds_min_mm || dist > lds_max_mm) continue;
    float bx = 0.0f, by = 0.0f;
    lds_ray_body_xy(deg, dist * 0.001f, bx, by);
    if (bx < 0.0f && bx > x_lim && fabsf(by) <= y_lim) return false;
  }
  return true;
}

inline bool lds_rotate_unwind_clear(float margin_m) {
  if (lds_front_m < (turret_to_front_m() + margin_m) || lds_rear_m < (turret_to_rear_m() + margin_m)) return false;
  ensure_trig_luts();
  const float swing_r = chassis_is_round
      ? chassis_eff_half_w()
      : hypotf(fmaxf(chassis_eff_front_x(), chassis_eff_rear_r()), chassis_eff_half_w());
  const float lim2 = (swing_r + margin_m) * (swing_r + margin_m);
  for (int deg = 0; deg < 360; ++deg) {
    uint16_t dist = lds_dist_mm[deg];
    if (dist < lds_min_mm || dist > lds_max_mm) continue;
    float bx = 0.0f, by = 0.0f;
    lds_ray_body_xy(deg, dist * 0.001f, bx, by);
    if ((bx * bx + by * by) < lim2) return false;
  }
  return true;
}

inline void parse_motors(const std::string &payload) {
  float wl = 0.0f, wr = 0.0f;
  bool got_l = false, got_r = false;
  const char *p = payload.c_str();
  while (*p) {
    const char *nl = strchr(p, '\n');
    size_t llen = nl ? (size_t) (nl - p) : strlen(p);
    const char *lp = p;
    size_t ll = llen;
    while (ll > 0 && (*lp == '\r' || *lp == ' ')) { lp++; ll--; }
    if (ll > 23 && strncmp(lp, "LeftWheel_PositionInMM,", 23) == 0) {
      float v = 0.0f;
      if (parse_finite_float(lp + 23, v)) { wl = v; got_l = true; }
    } else if (ll > 24 && strncmp(lp, "RightWheel_PositionInMM,", 24) == 0) {
      float v = 0.0f;
      if (parse_finite_float(lp + 24, v)) { wr = v; got_r = true; }
    } else if (ll > 11 && strncmp(lp, "Vacuum_RPM,", 11) == 0) {
      int iv = 0;
      vac_rpm = parse_strict_int(lp + 11, iv) ? iv : 0;
    } else if (ll > 10 && strncmp(lp, "Brush_RPM,", 10) == 0) {
      int iv = 0;
      brush_rpm = parse_strict_int(lp + 10, iv) ? iv : 0;
    } else if (ll > 14 && strncmp(lp, "SideBrush_RPM,", 14) == 0) {
      int iv = 0;
      if (parse_strict_int(lp + 14, iv)) {
        side_brush_rpm = iv;
        side_brush_rpm_key_seen = true;
        if (side_brush_rpm > 0) {
          side_brush_rpm_seen = true;
          if (!side_brush_host_disabled) cap_side_brush = true;
        }
      } else {
        side_brush_rpm = 0;
      }
    } else if (ll > 13 && strncmp(lp, "SideBrush_mA,", 13) == 0) {
      int iv = 0;
      if (parse_strict_int(lp + 13, iv)) {
        side_brush_ma = iv;
        side_brush_ma_seen = true;
        if (side_brush_ma > 0 && !side_brush_host_disabled) cap_side_brush = true;
      } else {
        side_brush_ma = 0;
      }
    }
    if (!nl) break;
    p = nl + 1;
  }
  if (!got_l || !got_r) {
    vx = 0.0f;
    vth = 0.0f;
    return;
  }

  uint32_t now_ms = esphome::millis();
  if (!odom_init) {
    prev_wl_mm = wl;
    prev_wr_mm = wr;
    prev_odom_ms = now_ms;
    odom_init = true;
    vx = 0.0f;
    vth = 0.0f;
    return;
  }
  float dL = (wl - prev_wl_mm) * 0.001f;
  float dR = (wr - prev_wr_mm) * 0.001f;
  prev_wl_mm = wl;
  prev_wr_mm = wr;
  float dt = ((int32_t)(now_ms - prev_odom_ms) > 0) ? ((now_ms - prev_odom_ms) * 0.001f) : 0.05f;
  if (dt < 0.02f) dt = 0.02f;
  prev_odom_ms = now_ms;

  if (fabsf(dL) < 1.5f && fabsf(dR) < 1.5f) {
    float ds = 0.5f * (dL + dR);
    float dth = (dR - dL) / wheel_base_m;
    float mid = odom_th + 0.5f * dth;
    odom_x += ds * cosf(mid);
    odom_y += ds * sinf(mid);
    odom_th = wrap_angle(odom_th + dth);
    vx = ds / dt;
    vth = dth / dt;
  }
}

inline bool is_bumper_escape_mode(uint8_t bmask) {
  if (ctrl_mode == MODE_PATH && !rotating_in_place && side_graze_until_ms > 0 &&
      ms_before(esphome::millis(), side_graze_until_ms) &&
      (bmask == 1 || bmask == 8) && bmask == side_graze_last_mask) {
    return true;
  }
  if (bmask & 48) return false;
  if (ctrl_mode == MODE_MOVE && move_dir < 0.0f) return true;
  if (ctrl_mode == MODE_VEL && vel_target_v < -0.005f && fabsf(vel_target_w) < 0.10f) return true;
  if ((ctrl_mode == MODE_ROTATE || (ctrl_mode == MODE_PATH && rotating_in_place)) && v_cmd <= 0.005f && !(bmask & 48)) {
    float rot_rem = 0.0f;
    if (ctrl_mode == MODE_ROTATE) {
      float cur_th = odom_th;
      if (!rotate_is_rel) {
        float mx_e = 0.0f, my_e = 0.0f;
        get_map_pose(mx_e, my_e, cur_th);
      }
      rot_rem = wrap_angle(rotate_target_yaw - cur_th);
    }
    bool turning_left = (w_cmd > 0.01f && (ctrl_mode != MODE_ROTATE || rot_rem >= -0.01f)) ||
                        (ctrl_mode == MODE_ROTATE && w_cmd >= -0.01f && rot_rem > 0.01f);
    bool turning_right = (w_cmd < -0.01f && (ctrl_mode != MODE_ROTATE || rot_rem <= 0.01f)) ||
                         (ctrl_mode == MODE_ROTATE && w_cmd <= 0.01f && rot_rem < -0.01f);
    if ((turning_left && (bmask & 12) && !(bmask & 3)) ||
        (turning_right && (bmask & 3) && !(bmask & 12))) {
      return true;
    }
  }
  return false;
}

inline void emit_bumper_event(uint8_t bmask) {
  int lead_bit = 0;
  uint32_t diff_ms = 0;
  uint8_t fbits = bmask & 6;
  if (fbits == 2) {
    lead_bit = 2;
  } else if (fbits == 4) {
    lead_bit = 4;
  } else if (fbits == 6 && lfront_onset_ms > 0 && rfront_onset_ms > 0 &&
             lfront_onset_ms != rfront_onset_ms) {
    if (ms_before(lfront_onset_ms, rfront_onset_ms)) {
      lead_bit = 2;
      diff_ms = rfront_onset_ms - lfront_onset_ms;
    } else {
      lead_bit = 4;
      diff_ms = lfront_onset_ms - rfront_onset_ms;
    }
  }
  char eb[40];
  snprintf(eb, sizeof(eb), "#E BUMPER %u %d %lu\x1A",
           (unsigned) bmask, lead_bit, (unsigned long) diff_ms);
  emit_frame(eb);
}

inline void disable_clean_motors_queue();
inline void disable_clean_motors_with_interlock(bool any_vac, bool any_brush, bool any_side);
inline void parse_digital_sensors(esphome::uart::UARTComponent *uart, const std::string &payload) {
  passive_last_dig_ms = esphome::millis();
  bool seen_left_drop = false, seen_right_drop = false;
  uint8_t bmask = 0;
  bool left_drop = false, right_drop = false;
  const char *p = payload.c_str();
  while (*p) {
    const char *nl = strchr(p, '\n');
    size_t llen = nl ? (size_t) (nl - p) : strlen(p);
    const char *lp = p;
    size_t ll = llen;
    while (ll > 0 && (*lp == '\r' || *lp == ' ')) { lp++; ll--; }
    const char *comma = (const char *) memchr(lp, ',', ll);
    if (comma) {
      size_t klen = (size_t) (comma - lp);
      if (klen == 24 && memcmp(lp, "SNSR_LEFT_WHEEL_EXTENDED", 24) == 0) {
        int iv = -1;
        if (parse_strict_int(comma + 1, iv) && (iv == 0 || iv == 1)) { seen_left_drop = true; left_drop = (iv == 1); }
      } else if (klen == 25 && memcmp(lp, "SNSR_RIGHT_WHEEL_EXTENDED", 25) == 0) {
        int iv = -1;
        if (parse_strict_int(comma + 1, iv) && (iv == 0 || iv == 1)) { seen_right_drop = true; right_drop = (iv == 1); }
      }
      bool is_one = false;
      for (const char *q = comma + 1; q < lp + ll; ++q) {
        if (*q == '1') {
          is_one = true;
          break;
        } else if (*q != ' ' && *q != '\r') {
          break;
        }
      }
      if (is_one) {
        if (klen == 8 && memcmp(lp, "LSIDEBIT", 8) == 0) bmask |= 1;
        else if (klen == 9 && memcmp(lp, "LFRONTBIT", 9) == 0) bmask |= 2;
        else if (klen == 9 && memcmp(lp, "RFRONTBIT", 9) == 0) bmask |= 4;
        else if (klen == 8 && memcmp(lp, "RSIDEBIT", 8) == 0) bmask |= 8;
        else if (klen == 7 && memcmp(lp, "LLDSBIT", 7) == 0) bmask |= 16;
        else if (klen == 7 && memcmp(lp, "RLDSBIT", 7) == 0) bmask |= 32;
      }
    }
    if (!nl) break;
    p = nl + 1;
  }

  last_bump_mask = bmask;
  bool raw_drop = left_drop || right_drop;
  bool both_drops_seen = (seen_left_drop && seen_right_drop);
  uint32_t now_ms = esphome::millis();

  bool lf_on = (bmask & 2) != 0;
  bool rf_on = (bmask & 4) != 0;
  if (lf_on && lfront_onset_ms == 0) lfront_onset_ms = now_ms;
  if (rf_on && rfront_onset_ms == 0) rfront_onset_ms = now_ms;
  if (!lf_on && !rf_on) {
    if (front_clear_ms == 0) {
      front_clear_ms = now_ms;
    } else if ((now_ms - front_clear_ms) >= 350) {
      lfront_onset_ms = 0;
      rfront_onset_ms = 0;
    }
  } else {
    front_clear_ms = 0;
  }

  if (both_drops_seen) {
    auto_digital_polled = true;
    raw_wheel_drop = raw_drop;
  } else if (raw_drop) {
    raw_wheel_drop = true;
  }
  if (rear_clear_until_ms != 0 && ms_before(now_ms, rear_clear_until_ms)) {
    if ((left_drop && right_drop) || (!both_drops_seen && raw_drop)) {
      rear_clear_until_ms = 0;
      rear_clear_recovery_cmd.clear();
      wheel_drops = true;
      ctrl_mode = MODE_IDLE;
      send_safe_stop(uart);
      emit_frame("#E WHEEL_DROP\x1A");
      return;
    }
    if (bmask != 0 && (drop_clear_is_fwd || (bmask & 48) != 0)) {
      rear_clear_until_ms = 0;
      rear_clear_recovery_cmd.clear();
      send_safe_stop(uart);
      emit_bumper_event(bmask);
      return;
    }
    if (both_drops_seen && !raw_drop) {
      wheel_drop_streak = 0;
      wheel_drop_start_ms = 0;
      wheel_drops = false;
      return;
    }
    return;
  }
  if (rear_clear_until_ms != 0 && ms_reached(now_ms, rear_clear_until_ms)) {
    evict_rear_clear_recovery_aux();
  }
  if (analog_refresh_pending && analog_refresh_until_ms != 0 && ms_reached(now_ms, analog_refresh_until_ms)) {
    fail_closed_analog_refresh();
  }

  if (raw_drop) {
    if (wheel_drop_start_ms == 0) {
      wheel_drop_start_ms = now_ms;
      bool vel_fresh = (ctrl_mode == MODE_VEL && last_vel_ms > 0 && (now_ms - last_vel_ms) <= 1000);
      wheel_drop_ctx_dock_back = (ctrl_mode == MODE_DOCK_BACK);
      wheel_drop_ctx_backing = wheel_drop_ctx_dock_back ||
                               (ctrl_mode == MODE_MOVE && move_dir < 0.0f) ||
                               (vel_fresh && vel_target_v < -0.01f) ||
                               (ctrl_mode == MODE_IDLE && last_reverse_ms > 0 && (now_ms - last_reverse_ms < 1500));
      wheel_drop_ctx_fwd = (ctrl_mode == MODE_PATH) ||
                           (ctrl_mode == MODE_MOVE && move_dir > 0.0f) ||
                           (vel_fresh && vel_target_v > 0.01f) ||
                           (v_cmd > 0.01f);
      wheel_drop_ctx_rotate = (ctrl_mode == MODE_ROTATE);
      wheel_drop_ctx_w = w_cmd;
    }
    wheel_drop_clear_ms = 0;
    wheel_drop_streak++;
    bool any_vac = (desired_vac_pct > 0) || ((raw_clean_motor_mask & RAW_CLEAN_VAC) != 0);
    bool any_brush = (desired_brush_rpm > 0) || ((raw_clean_motor_mask & RAW_CLEAN_BRUSH) != 0);
    bool any_side = (desired_side_brush_pct > 0) || ((raw_clean_motor_mask & RAW_CLEAN_SIDE) != 0);
    bool single_drop = both_drops_seen && (left_drop != right_drop);
    if ((!single_drop || wheel_drop_streak >= 2) && (wheels_moving || v_cmd != 0.0f || w_cmd != 0.0f)) {
      stop_wheels_only(uart);
    }
    if (!single_drop || wheel_drop_streak >= 2) {
      clear_activating_aux();
    }
    if (!single_drop) {
      disable_clean_motors_with_interlock(any_vac, any_brush, any_side);
    }
    bool dock_seated_drop = wheel_drop_ctx_dock_back && (ext_pwr == 1 || vext_v >= 10.0f || dock_seat_stage == 2);
    if (wheel_drop_streak == 2 && wheel_drop_settle_tries < 2 && !cliff_hold_active(now_ms)) {
      if (single_drop && wheel_drop_ctx_backing && !dock_seated_drop) {
        if (move_allow_rear_touch) {
          wheel_drop_streak = 0;
          wheel_drops = false;
          ctrl_mode = MODE_IDLE;
          v_cmd = 0.0f;
          w_cmd = 0.0f;
          move_allow_rear_touch = false;
          emit_frame("#E STALLED\x1A");
        } else {
          wheel_drop_settle_tries++;
          rear_clear_cooldown_ms = now_ms;
          last_analog_ms = 0;
          analog_refresh_pending = cap_analog;
          analog_refresh_until_ms = cap_analog ? nonzero_deadline(now_ms, 1800u) : 0;
          wheel_drop_streak = 0;
          wheel_drops = false;
          ctrl_mode = MODE_IDLE;
          v_cmd = 0.0f;
          w_cmd = 0.0f;
          clear_aux();
          uint32_t lds_age_lim = lds_fresh_window_ms();
          bool lds_fresh_fwd = (last_lds_ms > 0 && (now_ms - last_lds_ms) < lds_age_lim);
          if (bmask == 0 && lds_fresh_fwd && lds_front_lunge_clear(0.10f)) {
            rear_clear_until_ms = nonzero_deadline(now_ms, 1400u);
            drop_clear_is_fwd = true;
            last_motion_ms = now_ms;
            motors_active = true;
            rear_clear_recovery_cmd = "SetMotor LWheelDist 70 RWheelDist 70 Speed 60";
            queue_aux(rear_clear_recovery_cmd);
          } else {
            rear_clear_until_ms = 0;
            rear_clear_recovery_cmd.clear();
          }
          emit_frame(wheel_drop_ctx_dock_back ? "#E DOCK_REAR_BUMP\x1A" : "#E REAR_COLLISION\x1A");
        }
      } else if (single_drop && wheel_drop_ctx_rotate) {
        wheel_drop_settle_tries++;
        forward_snag_cooldown_ms = now_ms;
        wheel_drop_streak = 0;
        wheel_drops = false;
        ctrl_mode = MODE_IDLE;
        v_cmd = 0.0f;
        w_cmd = 0.0f;
        clear_aux();
        rear_clear_until_ms = 0;
        rear_clear_recovery_cmd.clear();
        uint32_t lds_age_lim = lds_fresh_window_ms();
        bool lds_fresh_rot = (last_lds_ms > 0 && (now_ms - last_lds_ms) < lds_age_lim);
        bool rot_clear = (bmask == 0) && lds_fresh_rot && lds_rotate_unwind_clear(0.04f);
        if (rot_clear) {
          rear_clear_until_ms = nonzero_deadline(now_ms, 1400u);
          drop_clear_is_fwd = true;
          last_motion_ms = now_ms;
          motors_active = true;
          rear_clear_recovery_cmd = (wheel_drop_ctx_w >= 0.0f)
              ? "SetMotor LWheelDist 30 RWheelDist -30 Speed 55"
              : "SetMotor LWheelDist -30 RWheelDist 30 Speed 55";
          queue_aux(rear_clear_recovery_cmd);
        } else {
          rear_clear_until_ms = 0;
          rear_clear_recovery_cmd.clear();
        }
        emit_frame("#E WHEEL_SNAG\x1A");
      } else if (single_drop && wheel_drop_ctx_fwd) {
        wheel_drop_settle_tries++;
        forward_snag_cooldown_ms = now_ms;
        wheel_drop_streak = 0;
        wheel_drops = false;
        ctrl_mode = MODE_IDLE;
        v_cmd = 0.0f;
        w_cmd = 0.0f;
        clear_aux();
        rear_clear_until_ms = 0;
        rear_clear_recovery_cmd.clear();
        uint32_t lds_age_lim = lds_fresh_window_ms();
        bool lds_fresh = (last_lds_ms > 0 && (now_ms - last_lds_ms < lds_age_lim));
        if ((bmask & 48) == 0 && lds_fresh && lds_rear_retract_clear(0.10f)) {
          rear_clear_until_ms = nonzero_deadline(now_ms, 1400u);
          drop_clear_is_fwd = false;
          last_motion_ms = now_ms;
          motors_active = true;
          rear_clear_recovery_cmd = "SetMotor LWheelDist -60 RWheelDist -60 Speed 65";
          queue_aux(rear_clear_recovery_cmd);
        } else {
          rear_clear_until_ms = 0;
          rear_clear_recovery_cmd.clear();
        }
        emit_frame("#E WHEEL_SNAG\x1A");
      }
    }
    if (wheel_drop_start_ms > 0 && (now_ms - wheel_drop_start_ms) >= 1500) {
      bool was_drop = wheel_drops;
      wheel_drops = true;
      ctrl_mode = MODE_IDLE;
      send_safe_stop(uart);
      if (!was_drop) {
        emit_frame("#E WHEEL_DROP\x1A");
      }
    }
  } else {
    if (both_drops_seen) {
      wheel_drop_streak = 0;
      wheel_drop_start_ms = 0;
      wheel_drops = false;
      if (wheel_drop_clear_ms == 0) {
        wheel_drop_clear_ms = now_ms;
      } else if ((now_ms - wheel_drop_clear_ms) >= 4000) {
        wheel_drop_settle_tries = 0;
      }
    }
    if (bmask != 0) {
      bool pure_side_fwd = ((bmask == 1 || bmask == 8) &&
                            (ctrl_mode == MODE_PATH && !rotating_in_place && v_cmd > 0.01f));
      bool handle_side_graze = false;
      bool side_switched = false;
      if (pure_side_fwd) {
        side_switched = (side_graze_until_ms > 0 && ms_before(now_ms, side_graze_until_ms) &&
                         bmask != side_graze_last_mask);
        if (side_switched) {
          side_graze_until_ms = 0;
          side_graze_count = 3;
        } else {
        if (side_graze_window_ms == 0 || (now_ms - side_graze_window_ms) > 2500) {
          side_graze_count = 0;
          side_graze_window_ms = now_ms;
        }
        side_graze_last_mask = bmask;
        bool new_graze_ep = (side_graze_until_ms == 0 || ms_reached(now_ms, side_graze_until_ms) ||
                             (side_graze_emit_ms > 0 && (now_ms - side_graze_emit_ms) >= 450));
        if (new_graze_ep) {
          if (side_graze_count < 255) side_graze_count++;
        }
        if (side_graze_count <= 2) {
          handle_side_graze = true;
          side_graze_until_ms = nonzero_deadline(now_ms, 550u);
          side_graze_dir = (bmask == 8) ? 1.0f : -1.0f;
          if (wall_sensor_side != 0 && bmask == (wall_sensor_side > 0 ? 1 : 8)) {
            if (edge_psi_trim < 0.0f) edge_psi_trim = 0.0f;
            if (new_graze_ep) {
              edge_graze_cushion_m = fminf(0.012f, edge_graze_cushion_m + 0.004f);
            }
          }
          if (side_graze_emit_ms == 0 || (now_ms - side_graze_emit_ms) >= 450) {
            side_graze_emit_ms = now_ms;
            char eb[32];
            snprintf(eb, sizeof(eb), "#E SIDE_GRAZE %u\x1A", (unsigned) bmask);
            emit_frame(eb);
          }
        } else {
          side_graze_until_ms = 0;
        }
        }
      }
      if (ctrl_mode == MODE_DOCK_BACK) {
        stop_wheels_only(uart);
        ctrl_mode = MODE_IDLE;
        dock_seat_stage = 0;
        dock_rock_start_ms = 0;
        emit_frame("#E DOCK_MISS\x1A");
      } else if (handle_side_graze) {
        // Keep moving forward smoothly while deflecting away from pure side graze
      } else {
        bool escape_ok = is_bumper_escape_mode(bmask);
        if (!escape_ok && !cliff_hold_active(now_ms) &&
            (wheels_moving || v_cmd > 0.01f || fabsf(w_cmd) > 0.05f || ctrl_mode == MODE_PATH ||
             (ctrl_mode == MODE_VEL && (vel_target_v > 0.01f || fabsf(vel_target_w) > 0.05f)) ||
             (ctrl_mode == MODE_MOVE && move_dir > 0.0f) || ctrl_mode == MODE_ROTATE)) {
          uint32_t lds_age_lim = lds_fresh_window_ms();
          bool lds_fresh = (last_lds_ms > 0 && (now_ms - last_lds_ms < lds_age_lim));
          bool live_rear_tight = lds_fresh && !lds_rear_retract_clear(0.10f);
          bool rear_tight = !lds_fresh || live_rear_tight || bumper_rear_tight_latched;
          bool fwd_motion = (v_cmd > 0.01f) ||
                            (ctrl_mode == MODE_VEL && vel_target_v > 0.01f) ||
                            (ctrl_mode == MODE_MOVE && move_dir > 0.0f);
          bool turret_bump = (bmask & 48) != 0;
          bool no_retract = rear_tight || turret_bump || !fwd_motion;
          if (turret_bump || side_switched || bumper_cooldown_ms == 0 || (now_ms - bumper_cooldown_ms > 450)) {
            bumper_cooldown_ms = now_ms;
            if (lds_fresh) bumper_rear_tight_latched = live_rear_tight;
            // Immediate dead stop + rear-checked switch relief; keep live tap scan warm.
            if (no_retract) {
              brake_and_retract(uart, stop_dist_mm, stop_dist_mm, (stop_dist_mm > 0) ? 20 : 0);
            } else {
              brake_and_retract(uart, -6, -6, 40);
            }
            lds_post_stop_scans = 0;
            if (!lds_tap_active) {
              last_lds_ms = 0;
              last_lds_attempt_ms = 0;
            }
            emit_bumper_event(bmask);
          } else if (!(retract_hold_until_ms != 0 && ms_before(now_ms, retract_hold_until_ms)) && (wheels_moving || v_cmd > 0.01f || fabsf(w_cmd) > 0.05f)) {
            if (no_retract) {
              brake_and_retract(uart, stop_dist_mm, stop_dist_mm, (stop_dist_mm > 0) ? 20 : 0);
            } else {
              brake_and_retract(uart, -2, -2, 35);
            }
          }
        }
      }
    } else {
      bumper_rear_tight_latched = false;
    }
  }
}

inline void disable_clean_motors_queue() {
  bool need_side = side_brush_needs_disable();
  desired_vac_pct = 0;
  desired_brush_rpm = 0;
  desired_side_brush_pct = 0;
  vac_rearm_cnt = 0;
  brush_rearm_cnt = 0;
  side_brush_rearm_cnt = 0;
  raw_clean_motor_mask = 0;
  pending_side_brush_disable = false;
  queue_clean_motor_off(RAW_CLEAN_VAC, "Vacuum", "SetMotor VacuumOff");
  queue_clean_motor_off(RAW_CLEAN_BRUSH, "Brush", "SetMotor BrushDisable", "SideBrush");
  if (need_side) {
    queue_clean_motor_off(RAW_CLEAN_SIDE, "SideBrush", "SetMotor SideBrushDisable");
  }
}

inline void disable_clean_motors_with_interlock(bool any_vac, bool any_brush, bool any_side) {
  if (!(any_vac || any_brush || any_side)) return;
  disable_clean_motors_queue();
  if (any_vac) emit_frame("#E MOTOR_INTERLOCK vac\x1A");
  if (any_brush) emit_frame("#E MOTOR_INTERLOCK brush\x1A");
  if (any_side) emit_frame("#E MOTOR_INTERLOCK side_brush\x1A");
}

inline void handle_dock_power_check(esphome::uart::UARTComponent *uart) {
  if (ctrl_mode != MODE_DOCK_BACK) return;
  uint32_t now_ms = esphome::millis();
  bool has_pwr = (ext_pwr == 1 || vext_v >= 10.0f);
  if (dock_seat_stage == 0 || dock_seat_stage == 3) {
    if (has_pwr) {
      stop_wheels_only(uart);
      dock_seat_stage = 2;
      dock_seat_until_ms = now_ms + 600;
      dock_pwr_confirm = 0;
    }
  } else if (dock_seat_stage == 2) {
    if (ms_reached(now_ms, dock_seat_until_ms)) {
      if (has_pwr) {
        dock_pwr_confirm++;
        if (dock_pwr_confirm >= 2) {
          ctrl_mode = MODE_IDLE;
          dock_seat_stage = 0;
          dock_rock_start_ms = 0;
          clear_aux();
          rear_clear_until_ms = 0;
          rear_clear_recovery_cmd.clear();
          analog_refresh_pending = false;
          analog_refresh_until_ms = 0;
          disable_clean_motors_queue();
          motors_active = false;
          emit_telemetry();
          emit_frame("#E DOCKED\x1A");
        } else {
          last_analog_ms = 0;
        }
      } else {
        dock_seat_stage = 3;
        if (dock_rock_start_ms == 0) dock_rock_start_ms = now_ms;
        dock_pwr_confirm = 0;
        dock_stall_ms = now_ms;
      }
    }
  }
}

inline void maybe_stop_clean_motors_on_pwr() {
  if (!(ext_pwr == 1 || vext_v >= 10.0f)) return;
  bool dock_drive = (ctrl_mode == MODE_DOCK_BACK) || is_bounded_undock_move();
  if (!dock_drive && (ctrl_mode != MODE_IDLE || wheels_moving)) {
    ctrl_mode = MODE_IDLE;
    path_len = 0;
    path_idx = 0;
    pending_stop_wheels = true;
    emit_frame("#E BLOCKED docked\x1A");
  }
  if (ctrl_mode != MODE_DOCK_BACK) {
    clear_aux_wheel_cmds();
    rear_clear_until_ms = 0;
    rear_clear_recovery_cmd.clear();
    retract_hold_until_ms = 0;
    if (!cliff_hold_active(esphome::millis())) cliff_retract_hold_until_ms = 0;
  }
  bool any_vac = (desired_vac_pct > 0) || ((raw_clean_motor_mask & RAW_CLEAN_VAC) != 0);
  bool any_brush = (desired_brush_rpm > 0) || ((raw_clean_motor_mask & RAW_CLEAN_BRUSH) != 0);
  bool any_side = (desired_side_brush_pct > 0) || ((raw_clean_motor_mask & RAW_CLEAN_SIDE) != 0);
  if (any_vac || any_brush || any_side) {
    clear_aux();
    disable_clean_motors_queue();
    if (any_vac) emit_frame("#E MOTOR_INTERLOCK vac\x1A");
    if (any_brush) emit_frame("#E MOTOR_INTERLOCK brush\x1A");
    if (any_side) emit_frame("#E MOTOR_INTERLOCK side_brush\x1A");
  }
}

inline void emit_cliff_event(const char *tag, char side_ch, float dm, uint32_t now_ms) {
  if (cliff_cooldown_ms == 0 || (now_ms - cliff_cooldown_ms) > 1500) {
    cliff_cooldown_ms = now_ms;
    char cb[40];
    if (strcmp(tag, "CLIFF_AVOID") == 0) {
      snprintf(cb, sizeof(cb), "#E CLIFF_AVOID %c %.0f\x1A", side_ch, dm);
    } else {
      snprintf(cb, sizeof(cb), "#E CLIFF %c %.0f\x1A", side_ch, dm);
    }
    emit_frame(cb);
  }
}

inline void latch_cliff_stop(esphome::uart::UARTComponent *uart, char side_ch, float dm, uint32_t now_ms) {
  reset_cliff_debounce_state();
  brake_and_retract(uart, stop_dist_mm, stop_dist_mm, (stop_dist_mm > 0) ? 20 : 0, true);
  disable_clean_motors_queue();
  emit_cliff_event("CLIFF", side_ch, dm, now_ms);
}

inline bool handle_cliff_sensor(esphome::uart::UARTComponent *uart, char side_ch, float dm, uint32_t now_ms) {
  bool active_drive = (ctrl_mode != MODE_IDLE) || wheels_moving || aux_queue_has_wheel_activate() || (rear_clear_until_ms != 0 && ms_before(now_ms, rear_clear_until_ms)) || cliff_confirm_pending || cliff_post_retract_verify;
  if (!auto_mode || ctrl_mode == MODE_DOCK_BACK || !active_drive || dm <= cliff_thresh_mm) return false;
  if (ctrl_mode == MODE_IDLE && cliff_retract_hold_until_ms != 0 && ms_before(now_ms, cliff_retract_hold_until_ms)) return false;
  if (cliff_post_retract_verify) {
    latch_cliff_stop(uart, side_ch, dm, now_ms);
    return true;
  }
  if (cliff_streak == 0 && side_ch != 'B' && dm < (cliff_thresh_mm + 40.0f)) {
    cliff_streak = 1;
    cliff_confirm_pending = true;
    cliff_last_trip_ms = now_ms;
    cliff_confirm_until_ms = nonzero_deadline(now_ms, 800u);
    cliff_pending_side = side_ch;
    cliff_pending_mm = dm;
    stop_wheels_only(uart);
    last_analog_ms = 0;
    return true;
  }
  bool was_confirm = cliff_confirm_pending;
  cliff_confirm_pending = false;
  cliff_confirm_until_ms = 0;
  cliff_streak = 0;
  uint32_t lds_age_lim = lds_fresh_window_ms();
  bool lds_fresh = (last_lds_ms > 0 && (now_ms - last_lds_ms < lds_age_lim));
  bool can_retract = ((v_cmd > 0.01f || ctrl_mode == MODE_ROTATE || fabsf(w_cmd) > 0.05f || was_confirm) && lds_fresh && lds_rear_retract_clear(0.10f));
  if (can_retract) {
    brake_and_retract(uart, -35, -35, 60, true);
  } else {
    brake_and_retract(uart, stop_dist_mm, stop_dist_mm, (stop_dist_mm > 0) ? 20 : 0, true);
  }
  rear_clear_until_ms = 0;
  rear_clear_recovery_cmd.clear();
  analog_refresh_pending = false;
  analog_refresh_until_ms = 0;
  last_reverse_ms = 0;
  if (cliff_avoid_window_ms == 0 || (now_ms - cliff_avoid_window_ms) > 25000u) {
    cliff_avoid_window_ms = now_ms;
    cliff_avoid_count = 0;
  }
  cliff_avoid_count++;
  bool can_avoid = can_retract && (cliff_avoid_count <= 2);
  if (can_avoid) {
    cliff_post_retract_verify = true;
    cliff_post_retract_until_ms = nonzero_deadline(now_ms, 2200u);
    cliff_pending_side = side_ch;
    cliff_pending_mm = dm;
    emit_cliff_event("CLIFF_AVOID", side_ch, dm, now_ms);
  } else {
    cliff_post_retract_verify = false;
    cliff_post_retract_until_ms = 0;
    disable_clean_motors_queue();
    emit_cliff_event("CLIFF", side_ch, dm, now_ms);
  }
  return true;
}

inline void parse_passive_digital_sensors(esphome::uart::UARTComponent *uart, const std::string &payload) {
  passive_last_dig_ms = esphome::millis();
  bool left_drop = false, right_drop = false, seen_left_drop = false, seen_right_drop = false;
  const char *p = payload.c_str();
  while (*p) {
    const char *nl = strchr(p, '\n');
    size_t llen = nl ? (size_t) (nl - p) : strlen(p);
    const char *lp = p;
    size_t ll = llen;
    while (ll > 0 && (*lp == '\r' || *lp == ' ')) { lp++; ll--; }
    const char *comma = (const char *) memchr(lp, ',', ll);
    if (comma) {
      size_t klen = (size_t) (comma - lp);
      if (klen == 24 && memcmp(lp, "SNSR_LEFT_WHEEL_EXTENDED", 24) == 0) {
        int iv = -1;
        if (parse_strict_int(comma + 1, iv) && (iv == 0 || iv == 1)) { seen_left_drop = true; left_drop = (iv == 1); }
      } else if (klen == 25 && memcmp(lp, "SNSR_RIGHT_WHEEL_EXTENDED", 25) == 0) {
        int iv = -1;
        if (parse_strict_int(comma + 1, iv) && (iv == 0 || iv == 1)) { seen_right_drop = true; right_drop = (iv == 1); }
      }
    }
    if (!nl) break;
    p = nl + 1;
  }
  bool both_drops_seen = (seen_left_drop && seen_right_drop);
  if (left_drop || right_drop) {
    bool any_vac = (desired_vac_pct > 0) || ((raw_clean_motor_mask & RAW_CLEAN_VAC) != 0);
    bool any_brush = (desired_brush_rpm > 0) || ((raw_clean_motor_mask & RAW_CLEAN_BRUSH) != 0);
    bool any_side = (desired_side_brush_pct > 0) || ((raw_clean_motor_mask & RAW_CLEAN_SIDE) != 0);
    raw_wheel_drop = true;
    wheel_drops = true;
    if (both_drops_seen) auto_digital_polled = true;
    if (wheels_moving || v_cmd != 0.0f || w_cmd != 0.0f) stop_wheels_only(uart);
    clear_activating_aux();
    disable_clean_motors_with_interlock(any_vac, any_brush, any_side);
  } else if (both_drops_seen) {
    auto_digital_polled = true;
    raw_wheel_drop = false;
    wheel_drops = false;
  }
}

inline void parse_charger(esphome::uart::UARTComponent *uart, const std::string &payload) {
  int raw_ext = -1;
  float raw_vext = -1.0f;
  const char *p = payload.c_str();
  while (*p) {
    const char *nl = strchr(p, '\n');
    size_t llen = nl ? (size_t) (nl - p) : strlen(p);
    const char *lp = p;
    size_t ll = llen;
    while (ll > 0 && (*lp == '\r' || *lp == ' ')) { lp++; ll--; }
    if (ll > 14 && strncmp(lp, "ExtPwrPresent,", 14) == 0) {
      int iv = -1;
      if (parse_strict_int(lp + 14, iv) && (iv == 0 || iv == 1)) raw_ext = iv;
    } else if (ll > 6 && strncmp(lp, "VExtV,", 6) == 0) {
      float v = 0.0f;
      if (parse_finite_float(lp + 6, v) && v >= 0.0f && v <= 100.0f) raw_vext = v;
    } else if (ll > 12 && strncmp(lp, "FuelPercent,", 12) == 0) {
      float v = 0.0f;
      if (parse_finite_float(lp + 12, v) && v >= 0.0f && v <= 100.0f) fuel_pct = v;
    }
    if (!nl) break;
    p = nl + 1;
  }
  bool vext_ok = (raw_vext >= 0.0f && raw_vext <= 100.0f);
  bool ext_ok = (raw_ext == 0 || raw_ext == 1);
  if (vext_ok || ext_ok) auto_power_polled = true;
  if (!analog_seen) {
    if (vext_ok) {
      apply_vext_hysteresis(raw_vext, raw_ext);
    } else if (ext_ok) {
      ext_pwr = raw_ext;
      if (ext_pwr == 0) vext_v = 0.0f;
    }
  }
  maybe_stop_clean_motors_on_pwr();
  handle_dock_power_check(uart);
}

inline void parse_accel(const std::string &payload) {
  float raw_pitch = 0.0f, raw_roll = 0.0f, sum_g = 1.0f;
  bool got_p = false, got_r = false, got_sum = false;
  uint32_t now_ms = esphome::millis();
  const char *p = payload.c_str();
  while (*p) {
    const char *nl = strchr(p, '\n');
    size_t llen = nl ? (size_t) (nl - p) : strlen(p);
    const char *lp = p;
    size_t ll = llen;
    while (ll > 0 && (*lp == '\r' || *lp == ' ')) { lp++; ll--; }
    if (ll > 15 && strncmp(lp, "PitchInDegrees,", 15) == 0) {
      float v = 0.0f;
      if (parse_finite_float(lp + 15, v)) { raw_pitch = v; got_p = true; }
    } else if (ll > 14 && strncmp(lp, "RollInDegrees,", 14) == 0) {
      float v = 0.0f;
      if (parse_finite_float(lp + 14, v)) { raw_roll = v; got_r = true; }
    } else if (ll > 7 && strncmp(lp, "SumInG,", 7) == 0) {
      float v = 0.0f;
      if (parse_finite_float(lp + 7, v)) { sum_g = v; got_sum = true; }
    }
    if (!nl) break;
    p = nl + 1;
  }
  if (!got_p || !got_r) return;
  if (got_sum && (sum_g < 0.75f || sum_g > 1.25f)) {
    accel_prev_vx = vx;
    accel_prev_ms = now_ms;
    return;
  }
  // Neato GetAccel PitchInDegrees is nose-down positive; RollInDegrees is left-side-up positive.
  // Export REP-103 convention: tilt_pitch_deg nose-up positive, tilt_roll_deg left-side-up positive.
  float p_deg = -raw_pitch;
  float r_deg = raw_roll;
  bool moving = wheels_moving || fabsf(vx) >= 0.01f;
  if (moving) {
    if (accel_prev_ms > 0 && (int32_t)(now_ms - accel_prev_ms) > 0) {
      float dt = (now_ms - accel_prev_ms) * 0.001f;
      if (dt >= 0.05f && dt <= 1.0f) {
        p_deg -= clampf(atan2f((vx - accel_prev_vx) / dt, 9.80665f) * 57.29578f, -12.0f, 12.0f);
      }
    }
    r_deg -= clampf(atan2f(vx * vth, 9.80665f) * 57.29578f, -12.0f, 12.0f);
  }
  accel_prev_vx = vx;
  accel_prev_ms = now_ms;
  if (!accel_valid) {
    tilt_pitch_deg = p_deg;
    tilt_roll_deg = r_deg;
    accel_valid = true;
  } else {
    tilt_pitch_deg = 0.5f * tilt_pitch_deg + 0.5f * p_deg;
    tilt_roll_deg = 0.5f * tilt_roll_deg + 0.5f * r_deg;
  }
  if (hypotf(tilt_pitch_deg, tilt_roll_deg) < TILT_DEADBAND_DEG) {
    tilt_pitch_deg = 0.0f;
    tilt_roll_deg = 0.0f;
  }
}

inline bool parse_analog_sensors(esphome::uart::UARTComponent *uart, const std::string &payload) {
  uint32_t now_ms = esphome::millis();
  bool seen_left_drop = false;
  bool seen_right_drop = false;
  bool left_trip = false;
  bool right_trip = false;
  float left_drop_mm = 0.0f;
  float right_drop_mm = 0.0f;
  const char *p = payload.c_str();
  while (*p) {
    const char *nl = strchr(p, '\n');
    size_t llen = nl ? (size_t) (nl - p) : strlen(p);
    const char *lp = p;
    size_t ll = llen;
    while (ll > 0 && (*lp == '\r' || *lp == ' ')) { lp++; ll--; }
    if (ll > 19 && strncmp(lp, "ExternalVoltage,mV,", 19) == 0) {
      float mv = 0.0f;
      if (parse_finite_float(lp + 19, mv) && mv >= 0.0f && mv <= 100000.0f) { apply_vext_hysteresis(mv * 0.001f); analog_seen = true; auto_power_polled = true; }
    } else if (ll > 20 && strncmp(lp, "ExternalVoltageInmV,", 20) == 0) {
      float mv = 0.0f;
      if (parse_finite_float(lp + 20, mv) && mv >= 0.0f && mv <= 100000.0f) { apply_vext_hysteresis(mv * 0.001f); analog_seen = true; auto_power_polled = true; }
    } else if (ll > 14 && strncmp(lp, "WallSensor,mm,", 14) == 0) {
      float v = 0.0f;
      if (parse_finite_float(lp + 14, v)) { wall_sensor_mm = v; wall_sensor_ms = now_ms; if (wall_sensor_side != 0) cap_wall_sensor = true; }
    } else if (ll > 15 && strncmp(lp, "WallSensorInMM,", 15) == 0) {
      float v = 0.0f;
      if (parse_finite_float(lp + 15, v)) { wall_sensor_mm = v; wall_sensor_ms = now_ms; if (wall_sensor_side != 0) cap_wall_sensor = true; }
    } else if ((ll > 18 && strncmp(lp, "DropSensorLeft,mm,", 18) == 0) ||
               (ll > 19 && strncmp(lp, "DropSensorLeftInMM,", 19) == 0) ||
               (ll > 13 && strncmp(lp, "LeftDropInMM,", 13) == 0)) {
      size_t off = (strncmp(lp, "LeftDropInMM,", 13) == 0) ? 13 : (strncmp(lp, "DropSensorLeft,mm,", 18) == 0 ? 18 : 19);
      float v = 0.0f;
      if (parse_finite_float(lp + off, v)) {
        seen_left_drop = true;
        left_drop_mm = v;
        if (v > cliff_thresh_mm) left_trip = true;
      }
    } else if ((ll > 19 && strncmp(lp, "DropSensorRight,mm,", 19) == 0) ||
               (ll > 20 && strncmp(lp, "DropSensorRightInMM,", 20) == 0) ||
               (ll > 14 && strncmp(lp, "RightDropInMM,", 14) == 0)) {
      size_t off = (strncmp(lp, "RightDropInMM,", 14) == 0) ? 14 : (strncmp(lp, "DropSensorRight,mm,", 19) == 0 ? 19 : 20);
      float v = 0.0f;
      if (parse_finite_float(lp + off, v)) {
        seen_right_drop = true;
        right_drop_mm = v;
        if (v > cliff_thresh_mm) right_trip = true;
      }
    }
    if (!nl) break;
    p = nl + 1;
  }
  if (left_trip || right_trip) {
    char side_ch = (left_trip && right_trip) ? 'B' : (left_trip ? 'L' : 'R');
    float dm = (left_trip && right_trip) ? fmaxf(left_drop_mm, right_drop_mm) : (left_trip ? left_drop_mm : right_drop_mm);
    handle_cliff_sensor(uart, side_ch, dm, now_ms);
  } else if (seen_left_drop || seen_right_drop) {
    cliff_streak = 0;
    cliff_confirm_pending = false;
    cliff_confirm_until_ms = 0;
    if (cliff_post_retract_verify && !cliff_hold_active(now_ms)) {
      cliff_post_retract_verify = false;
      cliff_post_retract_until_ms = 0;
    }
    if (cliff_avoid_window_ms != 0 && (now_ms - cliff_avoid_window_ms) > 25000u) {
      cliff_avoid_count = 0;
      cliff_avoid_window_ms = 0;
    }
  }
  bool both_drops_seen = seen_left_drop && seen_right_drop;
  if (both_drops_seen) { analog_refresh_pending = false; analog_refresh_until_ms = 0; }
  maybe_stop_clean_motors_on_pwr();
  handle_dock_power_check(uart);
  return both_drops_seen;
}

inline void clear_lds_scan_cache() {
  lds_edge_fit_valid = false;
  lds_scan_front_box_fit = 9.9f;
  lds_scan_front_box_nofit = 9.9f;
  lds_scan_front_box_sym = 9.9f;
  lds_scan_fr_intrude_fit = 0;
  lds_scan_fr_intrude_nofit = 0;
  lds_scan_fr_step_fit = false;
  lds_scan_fr_step_nofit = false;
}

inline void compute_lds_edge_scan_cache(const uint16_t dist_mm[360], float scan_oth) {
  clear_lds_scan_cache();
  float rw_px[64], rw_ry[64];
  const float side_s = (wall_sensor_side > 0) ? -1.0f : 1.0f;
  int n_rw = 0;
  for (int deg = 0; wall_sensor_side != 0 && deg < 360; deg += 2) {
    if (is_pillar_blind_deg(deg)) continue;
    uint16_t dm = dist_mm[deg];
    if (dm < lds_min_mm || dm > lds_max_mm) continue;
    float r = dm * 0.001f;
    float px_raw = r * lut_cos_deg[deg];
    float py_raw = r * lut_sin_deg[deg];
    float u = lds_lat_offset_m / r;
    float inv_s = 1.0f / (1.0f + 0.5f * u * u);
    float px_w = (px_raw + py_raw * u) * inv_s;
    float py_w = (py_raw - px_raw * u) * inv_s;
    float ry_w = -side_s * (py_w + laser_y_offset);
    const float x_lo = -(turret_to_rear_m() + 0.09f);
    const float x_hi = turret_to_front_m() + 0.08f;
    const float eff_hw = chassis_eff_half_w();
    if (px_w >= x_lo && px_w <= x_hi &&
        ry_w >= (eff_hw - 0.02f) && ry_w <= (eff_hw + 0.28f) &&
        n_rw < 64) {
      rw_px[n_rw] = px_w;
      rw_ry[n_rw] = ry_w;
      n_rw++;
    }
  }
  if (n_rw >= 4) {
    float rw_sort[64];
    for (int i = 0; i < n_rw; ++i) rw_sort[i] = rw_ry[i];
    for (int i = 1; i < n_rw; ++i) {
      float v = rw_sort[i];
      int j = i - 1;
      while (j >= 0 && rw_sort[j] > v) {
        rw_sort[j + 1] = rw_sort[j];
        j--;
      }
      rw_sort[j + 1] = v;
    }
    float ry_med = rw_sort[n_rw / 2];
    float in_x[64], in_y[64];
    int n_in = 0;
    float x_min = 9.9f, x_max = -9.9f;
    float sx_sum = 0.0f, sy_sum = 0.0f;
    for (int i = 0; i < n_rw; ++i) {
      if (fabsf(rw_ry[i] - ry_med) <= 0.08f) {
        in_x[n_in] = rw_px[i];
        in_y[n_in] = rw_ry[i];
        if (rw_px[i] < x_min) x_min = rw_px[i];
        if (rw_px[i] > x_max) x_max = rw_px[i];
        sx_sum += rw_px[i];
        sy_sum += rw_ry[i];
        n_in++;
      }
    }
    if (n_in >= 4 && (x_max - x_min) >= 0.14f) {
      float mean_x = sx_sum / (float) n_in;
      float mean_y = sy_sum / (float) n_in;
      float sxx = 0.0f, sxy = 0.0f;
      for (int i = 0; i < n_in; ++i) {
        float dx_w = in_x[i] - mean_x;
        float dy_w = in_y[i] - mean_y;
        sxx += dx_w * dx_w;
        sxy += dx_w * dy_w;
      }
      if (sxx > 0.004f) {
        float slope = sxy / sxx;
        float ry_zero = mean_y - slope * mean_x;
        float err2 = 0.0f;
        for (int i = 0; i < n_in; ++i) {
          float res_w = in_y[i] - (ry_zero + slope * in_x[i]);
          err2 += res_w * res_w;
        }
        float rms_err = sqrtf(err2 / (float) n_in);
        if (rms_err <= 0.028f) {
          float fit_th = atanf(slope);
          float cos_fit = cosf(fit_th);
          lds_edge_fit_valid = true;
          lds_edge_fit_ry_zero = ry_zero;
          lds_edge_fit_slope = slope;
          lds_edge_fit_wall_odom_yaw = wrap_angle(scan_oth - side_s * fit_th);
          lds_edge_fit_sin_wy = sinf(lds_edge_fit_wall_odom_yaw);
          lds_edge_fit_cos_wy = cosf(lds_edge_fit_wall_odom_yaw);
          lds_edge_fit_ry_center_proj = (ry_zero - slope * laser_x_offset) * cos_fit;
          lds_edge_fit_ry_front_proj = (ry_zero + slope * turret_to_front_m()) * cos_fit;
        }
      }
    }
  }
  float t_front = turret_to_front_m();
  float step_x_max = t_front + 0.28f;
  float close_x_max = t_front + 0.14f;
  float intr_x_max = t_front + 0.08f;
  int step_hits_fit = 0;
  int step_hits_nofit = 0;
  const float eff_hw = chassis_eff_half_w();
  const float fb_x_min = fmaxf(0.05f, t_front - 0.02f);
  const float intr_x_min = fmaxf(0.08f, t_front - 0.02f);
  const float step_x_min = fmaxf(0.10f, t_front - 0.01f);
  for (int deg = 0; deg < 360; deg += 2) {
    uint16_t dm = dist_mm[deg];
    if (dm < lds_min_mm || dm > lds_max_mm || is_pillar_blind_deg(deg)) continue;
    float r = dm * 0.001f;
    float px_raw = r * lut_cos_deg[deg];
    float py_raw = r * lut_sin_deg[deg];
    float u = lds_lat_offset_m / r;
    float inv_s = 1.0f / (1.0f + 0.5f * u * u);
    float px = (px_raw + py_raw * u) * inv_s;
    float py = (py_raw - px_raw * u) * inv_s;
    float by_body = py + laser_y_offset;
    bool in_round_w = (!chassis_is_round) || (fabsf(by_body) <= (eff_hw - 0.005f));
    float eff_px = px;
    bool eff_fwd = (px > fb_x_min);
    if (chassis_is_round) {
      float bx_body = px + laser_x_offset;
      float arc_x = in_round_w ? sqrtf(fmaxf(0.0f, eff_hw * eff_hw - by_body * by_body)) : 0.0f;
      eff_px = t_front + (bx_body - arc_x);
      eff_fwd = (in_round_w && bx_body > 0.0f && eff_px > fb_x_min);
    }
    const float x_chk = chassis_is_round ? eff_px : px;
    const bool x_ok = (!chassis_is_round) || eff_fwd;
    if (fabsf(by_body) <= (eff_hw - 0.005f) && eff_fwd && eff_px < lds_scan_front_box_sym) {
      lds_scan_front_box_sym = eff_px;
    }
    float ry_pt = -side_s * (py + laser_y_offset);
    float fb_wall_max = chassis_is_round ? (eff_hw - 0.005f) : (eff_hw - 0.022f);
    if (eff_fwd && ry_pt <= fb_wall_max && ry_pt >= -(eff_hw + 0.010f)) {
      if (eff_px < lds_scan_front_box_nofit) lds_scan_front_box_nofit = eff_px;
    }
    float fit_wall_max = (chassis_is_round && lds_edge_fit_valid) ? (eff_hw - 0.005f) : fb_wall_max;
    if (eff_fwd && ry_pt <= fit_wall_max && ry_pt >= -(eff_hw + 0.010f)) {
      bool on_side_wall = (lds_edge_fit_valid && wall_sensor_side != 0 && ry_pt > 0.05f &&
                           (ry_pt >= (lds_edge_fit_ry_zero + lds_edge_fit_slope * px) - 0.025f));
      if (!on_side_wall && eff_px < lds_scan_front_box_fit) lds_scan_front_box_fit = eff_px;
    }
    if (wall_sensor_side != 0 && x_ok && x_chk >= intr_x_min && x_chk <= intr_x_max &&
        ry_pt >= (eff_hw - 0.045f) && ry_pt <= (eff_hw - 0.002f)) {
      if (ry_pt <= (eff_hw - 0.004f)) lds_scan_fr_intrude_nofit++;
      if (lds_edge_fit_valid && ry_pt < (lds_edge_fit_ry_zero + lds_edge_fit_slope * px) - 0.022f) {
        lds_scan_fr_intrude_fit++;
      }
    }
    if (wall_sensor_side != 0 && x_ok && x_chk >= step_x_min && x_chk <= step_x_max &&
        ry_pt >= (eff_hw - 0.065f) && ry_pt <= (eff_hw + 0.012f)) {
      if (!lds_scan_fr_step_nofit && x_chk <= close_x_max && ry_pt <= (eff_hw - 0.004f)) {
        step_hits_nofit++;
        if (step_hits_nofit >= 2) lds_scan_fr_step_nofit = true;
      }
      if (lds_edge_fit_valid && !lds_scan_fr_step_fit &&
          ry_pt < (lds_edge_fit_ry_zero + lds_edge_fit_slope * px) - 0.022f) {
        step_hits_fit++;
        if (step_hits_fit >= 2) lds_scan_fr_step_fit = true;
      }
    }
  }
}

inline void ingest_lds_scan_360(
    const uint16_t dist_mm[360],
    float scan_ox,
    float scan_oy,
    float scan_oth,
    uint32_t now_ms,
    bool emit_tcp) {
  ensure_trig_luts();
  update_lds_heading_lock(dist_mm, scan_oth, now_ms);
  static char lds_tx_buf[3840];
  size_t out_len = 0;
  if (emit_tcp && client_fd >= 0) {
    int hlen = snprintf(lds_tx_buf, sizeof(lds_tx_buf), "#S %lu %.4f %.4f %.4f %.2f %.2f|",
                        (unsigned long) now_ms, scan_ox, scan_oy, scan_oth,
                        tilt_pitch_deg, tilt_roll_deg);
    if (hlen > 0 && (size_t) hlen < sizeof(lds_tx_buf)) out_len = (size_t) hlen;
  }

  bool first = true;
  float mf = 9.9f, ml = 9.9f, mr = 9.9f, mrear = 9.9f;
  float ml_lat = 9.9f, mr_lat = 9.9f;
  const float lat_x_max = chassis_eff_front_x() + 0.25f;
  for (int i = 0; i < 72; ++i) lds_ring[i] = 9.9f;
  for (int deg = 0; deg < 360; ++deg) {
    if (is_pillar_blind_deg(deg)) { lds_dist_mm[deg] = 0; continue; }
    uint16_t dist = dist_mm[deg];
    lds_dist_mm[deg] = dist;
    if (dist >= lds_min_mm && dist <= lds_max_mm) {
      float rm = dist * 0.001f;
      int bin = deg / 5;
      if (bin >= 0 && bin < 72 && rm < lds_ring[bin]) lds_ring[bin] = rm;
      if (deg <= 22 || deg >= 338) {
        if (rm < mf) mf = rm;
      } else if (deg >= 23 && deg <= 65) {
        if (rm < ml) ml = rm;
      } else if (deg >= 295 && deg <= 337) {
        if (rm < mr) mr = rm;
      }
      if (deg >= 155 && deg <= 205) {
        if (rm < mrear) mrear = rm;
      }
      float bx = 0.0f, by = 0.0f;
      lds_ray_body_xy(deg, rm, bx, by);
      if (bx >= 0.0f && bx <= lat_x_max) {
        if (by > 0.0f && by < ml_lat) ml_lat = by;
        else if (by < 0.0f && (-by) < mr_lat) mr_lat = -by;
      }
      if (emit_tcp && client_fd >= 0 && out_len > 0) {
        char pt[16];
        int plen = snprintf(pt, sizeof(pt), "%s%d:%u", first ? "" : ",", deg, (unsigned) dist);
        if (plen > 0 && (out_len + (size_t) plen + 2) < sizeof(lds_tx_buf)) {
          memcpy(lds_tx_buf + out_len, pt, (size_t) plen);
          out_len += (size_t) plen;
          first = false;
        }
      }
    }
  }
  lds_front_m = mf;
  lds_left_m = ml;
  lds_right_m = mr;
  lds_rear_m = mrear;
  lds_left_lat_m = ml_lat;
  lds_right_lat_m = mr_lat;
  float r_min_m = lds_min_mm * 0.001f;
  float r_ring_max = lds_ring_max_m();
  for (int b = 0; b < 72; ++b) {
    float r = lds_ring[b];
    if (r >= r_min_m && r < r_ring_max) {
      float px_raw = r * lut_cos_ring[b];
      float py_raw = r * lut_sin_ring[b];
      float u = lds_lat_offset_m / r;
      float inv_s = 1.0f / (1.0f + 0.5f * u * u);
      lds_ring_px[b] = laser_x_offset + (px_raw + py_raw * u) * inv_s;
      lds_ring_py[b] = laser_y_offset + (py_raw - px_raw * u) * inv_s;
    } else {
      lds_ring_px[b] = 0.0f;
      lds_ring_py[b] = 0.0f;
    }
  }
  if (auto_mode) {
    compute_lds_edge_scan_cache(dist_mm, scan_oth);
  }
  last_lds_ms = now_ms;
  last_lds_attempt_ms = now_ms;
  bumper_rear_tight_latched = false;
  lds_scan_odom_x = scan_ox;
  lds_scan_odom_y = scan_oy;
  lds_scan_odom_th = scan_oth;
  passive_last_lds_ms = now_ms;
  fast_cycles_since_lds = 0;
  if (emit_tcp && client_fd >= 0 && out_len > 0 && (out_len + 1) < sizeof(lds_tx_buf)) {
    lds_tx_buf[out_len++] = '\x1A';
    queue_tcp_bytes(lds_tx_buf, out_len);
  }
}

inline bool parse_lds_and_emit(esphome::uart::UARTComponent *uart, const std::string &payload) {
  uint16_t tmp_dist[360] = {};
  int valid_cnt = 0;
  float lds_rot_rpm = -1.0f;
  const char *p = payload.c_str();
  while (*p) {
    const char *nl = strchr(p, '\n');
    const char *line_end = nl ? nl : (p + strlen(p));
    const char *lp = p;
    while (lp < line_end && (*lp == '\r' || *lp == ' ')) lp++;
    if ((size_t) (line_end - lp) >= 15 && strncmp(lp, "ROTATION_SPEED,", 15) == 0) {
      float v = 0.0f;
      if (parse_finite_float(lp + 15, v)) lds_rot_rpm = v;
    } else if (lp < line_end && *lp >= '0' && *lp <= '9') {
      char *e1 = nullptr;
      long deg = strtol(lp, &e1, 10);
      if (e1 && *e1 == ',' && deg >= 0 && deg < 360) {
        char *e2 = nullptr;
        long dist = strtol(e1 + 1, &e2, 10);
        if (e2 && *e2 == ',') {
          char *e3 = nullptr;
          (void) strtol(e2 + 1, &e3, 10);
          if (e3 && *e3 == ',') {
            char *e4 = nullptr;
            long err = strtol(e3 + 1, &e4, 10);
            bool err_ok = (e4 != e3 + 1 && (*e4 == '\0' || *e4 == '\r' || *e4 == '\n' || *e4 == ' ' || *e4 == '\t'));
            if (err_ok && err == 0 && dist >= (long) lds_min_mm && dist <= (long) lds_max_mm) {
              tmp_dist[deg] = (uint16_t) dist;
              valid_cnt++;
            }
          }
        }
      }
    }
    if (!nl) break;
    p = nl + 1;
  }
  if ((lds_rot_rpm >= 0.0f && lds_rot_rpm < 1.0f) || valid_cnt == 0) {
    uint32_t now_ms = esphome::millis();
    if (lds_tap_active && (now_ms - lds_tap_last_good_scan_ms < 1500)) {
      return false;
    }
    bool dock_seated = (ctrl_mode == MODE_DOCK_BACK) && (ext_pwr == 1 || vext_v >= 10.0f || dock_seat_stage == 2);
    if (dock_seated) {
      return false;
    }
    for (int i = 0; i < 72; ++i) {
      lds_ring[i] = 9.9f;
      lds_ring_px[i] = 0.0f;
      lds_ring_py[i] = 0.0f;
    }
    memset(lds_dist_mm, 0, sizeof(lds_dist_mm));
    lds_front_m = lds_left_m = lds_right_m = lds_rear_m = 9.9f;
    lds_left_lat_m = lds_right_lat_m = 9.9f;
    if (!lds_tap_active) {
      last_lds_ms = 0;
      last_lds_attempt_ms = now_ms;
      fast_cycles_since_lds = 0;
    }
    clear_lds_scan_cache();
    if (auto_mode && (wheels_moving || ctrl_mode == MODE_PATH || ctrl_mode == MODE_VEL ||
                      ctrl_mode == MODE_MOVE || ctrl_mode == MODE_ROTATE ||
                      ctrl_mode == MODE_DOCK_BACK)) {
      bool was_dock_back = (ctrl_mode == MODE_DOCK_BACK);
      stop_wheels_only(uart);
      ctrl_mode = MODE_IDLE;
      move_allow_rear_touch = false;
      if (was_dock_back) {
        dock_seat_stage = 0;
        dock_rock_start_ms = 0;
        emit_frame("#E DOCK_MISS\x1A");
      }
    }
    if (last_lds_rearm_ms == 0 || (now_ms - last_lds_rearm_ms >= 3000)) {
      last_lds_rearm_ms = now_ms;
      queue_aux("SetLDSRotation On");
      emit_frame("#E LDS_STALLED\x1A");
    }
    return false;
  }
  if (lds_source_reported != 2) {
    lds_source_reported = 2;
    emit_frame("#E LDS_SOURCE cli\x1A");
  }
  ingest_lds_scan_360(tmp_dist, odom_x, odom_y, odom_th, esphome::millis(), true);
  return true;
}

inline void process_lds_tap(esphome::uart::UARTComponent *uart) {
  if (client_fd < 0 || (!auto_mode && !passive_mode)) return;
  uint32_t now_ms = esphome::millis();

  if (lds_tap_new_scan_ready) {
    lds_tap_new_scan_ready = false;
    if (lds_tap_rpm >= 60.0f && lds_tap_scan_valid_cnt > 0) {
      lds_tap_last_good_scan_ms = now_ms;
      lds_tap_active = true;
      lds_tap_ever_active = true;
      if (lds_source_reported != 1) {
        lds_source_reported = 1;
        emit_frame("#E LDS_SOURCE tap\x1A");
      }
      bool moving_or_busy = passive_mode || wheels_moving || (ctrl_mode != MODE_IDLE);
      if (moving_or_busy) {
        lds_post_stop_scans = 0;
      }
      bool emit_tcp = moving_or_busy || (lds_post_stop_scans < 2) || (now_ms - last_lds_tcp_emit_ms >= 950);
      if (!moving_or_busy && emit_tcp && lds_post_stop_scans < 2) {
        lds_post_stop_scans++;
      }
      ingest_lds_scan_360(lds_tap_scan_dist_mm, lds_tap_scan_ox, lds_tap_scan_oy, lds_tap_scan_oth, now_ms, emit_tcp);
      if (emit_tcp) {
        last_lds_tcp_emit_ms = now_ms;
      }
    }
  }

  if (auto_mode && lds_tap_ever_active && !uart_recovering && !uart_dead) {
    if (lds_tap_active && ((now_ms - lds_tap_last_good_scan_ms > 1800) || (lds_tap_rpm < 30.0f))) {
      lds_tap_active = false;
      last_lds_ms = 0;
      bool dock_seated = (ctrl_mode == MODE_DOCK_BACK) && (ext_pwr == 1 || vext_v >= 10.0f || dock_seat_stage == 2);
      if (!dock_seated) {
        for (int i = 0; i < 72; ++i) {
          lds_ring[i] = 9.9f;
          lds_ring_px[i] = 0.0f;
          lds_ring_py[i] = 0.0f;
        }
        memset(lds_dist_mm, 0, sizeof(lds_dist_mm));
        lds_front_m = lds_left_m = lds_right_m = lds_rear_m = 9.9f;
        lds_left_lat_m = lds_right_lat_m = 9.9f;
        last_lds_ms = 0;
        last_lds_attempt_ms = 0;
        fast_cycles_since_lds = 0;
        clear_lds_scan_cache();
        if (wheels_moving || ctrl_mode == MODE_PATH || ctrl_mode == MODE_VEL ||
            ctrl_mode == MODE_MOVE || ctrl_mode == MODE_ROTATE ||
            ctrl_mode == MODE_DOCK_BACK) {
          bool was_dock_back = (ctrl_mode == MODE_DOCK_BACK);
          stop_wheels_only(uart);
          ctrl_mode = MODE_IDLE;
          move_allow_rear_touch = false;
          if (was_dock_back) {
            dock_seat_stage = 0;
            dock_rock_start_ms = 0;
            emit_frame("#E DOCK_MISS\x1A");
          }
        }
        if (last_lds_rearm_ms == 0 || (now_ms - last_lds_rearm_ms >= 3000)) {
          last_lds_rearm_ms = now_ms;
          queue_aux("SetLDSRotation On");
          emit_frame("#E LDS_STALLED\x1A");
        }
      }
    }
  }
}

struct UartRxBodyGuard {
  UartRxBodyGuard() { in_uart_rx_body = true; }
  ~UartRxBodyGuard() { in_uart_rx_body = false; }
};

inline void sniff_standalone_interlocks(esphome::uart::UARTComponent *uart, const std::string &payload) {
  bool seen_left = false, seen_right = false, left_drop = false, right_drop = false;
  int raw_ext = -1;
  float raw_vext = -1.0f;
  const char *p = payload.c_str();
  while (*p) {
    const char *nl = strchr(p, '\n');
    size_t llen = nl ? (size_t) (nl - p) : strlen(p);
    const char *lp = p;
    size_t ll = llen;
    while (ll > 0 && (*lp == '\r' || *lp == ' ')) { lp++; ll--; }
    char lbuf[96];
    size_t cpy = (ll < sizeof(lbuf) - 1) ? ll : (sizeof(lbuf) - 1);
    memcpy(lbuf, lp, cpy);
    lbuf[cpy] = '\0';
    if (cpy > 25 && strncmp(lbuf, "SNSR_LEFT_WHEEL_EXTENDED,", 25) == 0) {
      int iv = -1;
      if (parse_strict_int(lbuf + 25, iv) && (iv == 0 || iv == 1)) { seen_left = true; left_drop = (iv == 1); }
    } else if (cpy > 26 && strncmp(lbuf, "SNSR_RIGHT_WHEEL_EXTENDED,", 26) == 0) {
      int iv = -1;
      if (parse_strict_int(lbuf + 26, iv) && (iv == 0 || iv == 1)) { seen_right = true; right_drop = (iv == 1); }
    } else if (cpy > 14 && strncmp(lbuf, "ExtPwrPresent,", 14) == 0) {
      int iv = -1;
      if (parse_strict_int(lbuf + 14, iv) && (iv == 0 || iv == 1)) raw_ext = iv;
    } else if (cpy > 6 && strncmp(lbuf, "VExtV,", 6) == 0) {
      float v = 0.0f;
      if (parse_finite_float(lbuf + 6, v) && v >= 0.0f && v <= 100.0f) raw_vext = v;
    } else if (cpy > 19 && strncmp(lbuf, "ExternalVoltage,mV,", 19) == 0) {
      float mv = 0.0f;
      if (parse_finite_float(lbuf + 19, mv) && mv >= 0.0f && mv <= 100000.0f) raw_vext = mv * 0.001f;
    } else if (cpy > 20 && strncmp(lbuf, "ExternalVoltageInmV,", 20) == 0) {
      float mv = 0.0f;
      if (parse_finite_float(lbuf + 20, mv) && mv >= 0.0f && mv <= 100000.0f) raw_vext = mv * 0.001f;
    }
    if (!nl) break;
    p = nl + 1;
  }
  if (left_drop || right_drop) {
    raw_wheel_drop = true; wheel_drops = true;
  } else if (seen_left && seen_right) {
    raw_wheel_drop = false; wheel_drops = false;
  }
  bool vext_ok = (raw_vext >= 0.0f && raw_vext <= 100.0f);
  bool ext_ok = (raw_ext == 0 || raw_ext == 1);
  if (vext_ok) {
    apply_vext_hysteresis(raw_vext, raw_ext);
  } else if (ext_ok) {
    ext_pwr = raw_ext;
    if (ext_pwr == 0) vext_v = 0.0f;
  }
  if (uart && (raw_wheel_drop || wheel_drops || is_docked_power())) {
    uint8_t injected = 0;
    if ((raw_wheel_drop || wheel_drops || is_docked_power()) && wheels_moving) {
      stop_wheels_only(uart);
      injected++;
    }
    if (raw_clean_motor_mask != 0) {
      if (raw_clean_motor_mask & RAW_CLEAN_VAC) { write_uart_line(uart, "SetMotor VacuumOff"); injected++; }
      if (raw_clean_motor_mask & RAW_CLEAN_BRUSH) { write_uart_line(uart, "SetMotor BrushDisable"); injected++; }
      if (raw_clean_motor_mask & RAW_CLEAN_SIDE) { write_uart_line(uart, "SetMotor SideBrushDisable"); injected++; }
      raw_clean_motor_mask = 0;
    }
    if (!wheels_moving && raw_clean_motor_mask == 0) motors_active = false;
    if (injected > 0) {
      uint16_t tot = (uint16_t) standalone_suppress_replies + injected;
      standalone_suppress_replies = (tot > 16u) ? 16u : (uint8_t) tot;
      standalone_suppress_until_ms = nonzero_deadline(esphome::millis(), 1200u);
    }
  }
}

inline bool is_standalone_injected_stop_ack(const std::string &payload) {
  size_t s = 0, e = payload.size();
  while (s < e && (payload[s] == ' ' || payload[s] == '\t' || payload[s] == '\r' || payload[s] == '\n')) s++;
  while (e > s && (payload[e - 1] == ' ' || payload[e - 1] == '\t' || payload[e - 1] == '\r' || payload[e - 1] == '\n' || payload[e - 1] == '\x1A')) e--;
  if (s >= e) return false;
  for (size_t i = s; i < e; i++) {
    if (payload[i] == '\r' || payload[i] == '\n') return false;
  }
  std::string low = ascii_lower_str(payload.substr(s, e - s));
  if (low == "setmotor vacuumoff" || low == "setmotor brushdisable" || low == "setmotor sidebrushdisable") return true;
  if (stop_dist_mm <= 0) return low == "setmotor lwheeldist 0 rwheeldist 0 speed 0";
  char exp_stop[64];
  int elen = snprintf(exp_stop, sizeof(exp_stop), "setmotor lwheeldist %d rwheeldist %d speed 20", stop_dist_mm, stop_dist_mm);
  return elen > 0 && low.size() == (size_t) elen && memcmp(low.c_str(), exp_stop, (size_t) elen) == 0;
}

inline void on_uart_rx_body(esphome::uart::UARTComponent *uart, const std::string &payload) {
  UartRxBodyGuard _rx_guard;
  if (client_fd < 0 || payload.empty()) return;
  if (!auto_mode && !passive_mode) {
    sniff_standalone_interlocks(uart, payload);
    if (standalone_suppress_replies > 0) {
      if (!ms_before(esphome::millis(), standalone_suppress_until_ms)) {
        standalone_suppress_replies = 0;
        standalone_suppress_until_ms = 0;
      } else if (is_standalone_injected_stop_ack(payload)) {
        standalone_suppress_replies--;
        return;
      }
    }
    emit_frame(payload);
    return;
  }

  last_uart_rx_ms = esphome::millis();
  uart_consec_timeouts = 0;

  if (auto_mode && !uart_recovering && !uart_dead && wait_state != WAIT_AUX &&
      (payload.find("TestMode must") != std::string::npos ||
       payload.find("test mode") != std::string::npos ||
       payload.find("Not in TestMode") != std::string::npos)) {
    trigger_uart_recovery(uart, "testmode_lost");
    return;
  }

  if (auto_mode && !uart_recovering && !uart_dead &&
      (payload.find("Unknown Cmd") != std::string::npos ||
       payload.find("Unrecognized") != std::string::npos)) {
    if (wait_interrupted_by_stop) {
      wait_interrupted_by_stop = false;
      return;
    }
    if (wait_state == WAIT_ACCEL) {
      cap_accel = false;
      wait_state = WAIT_NONE;
      uart_bad_resp_streak = 0;
      emit_frame("#E CAP_DISABLED accel\x1A");
      return;
    }
    if (wait_state == WAIT_ANALOG) {
      cap_analog = false;
      analog_refresh_pending = false;
      analog_refresh_until_ms = 0;
      cap_wall_sensor = false;
      wait_state = WAIT_NONE;
      uart_bad_resp_streak = 0;
      emit_frame("#E CAP_DISABLED analog\x1A");
      return;
    }
    ESP_LOGW(TAG, "Optional UART cmd unsupported (wait=%d): %.60s", (int) wait_state, payload.c_str());
    wait_state = WAIT_NONE;
    uart_bad_resp_streak = 0;
    return;
  }

  if (wait_interrupted_by_stop) {
    wait_interrupted_by_stop = false;
    return;
  }
  if (wait_state == WAIT_AUX) {
    wait_state = WAIT_NONE;
    return;
  }
  if (payload.find("AngleInDegrees") != std::string::npos) {
    uart_bad_resp_streak = 0;
    parse_lds_and_emit(uart, payload);
    if (wait_state == WAIT_LDS) wait_state = WAIT_NONE;
    return;
  }
  if (payload.find("LeftWheel_PositionInMM") != std::string::npos) {
    uart_bad_resp_streak = 0;
    parse_motors(payload);
    passive_last_motors_ms = esphome::millis();
    if (wait_state == WAIT_MOTORS) wait_state = WAIT_NONE;
    if (auto_mode && (uart_dead || (uart_recovering && uart_recover_step >= 5))) {
      uart_recovering = false;
      uart_dead = false;
      uart_recover_attempts = 0;
      uart_recover_step = 0;
      uart_consec_timeouts = 0;
      last_lds_ms = 0;
      last_lds_attempt_ms = 0;
      last_analog_ms = 0;
      analog_refresh_pending = false;
      analog_refresh_until_ms = 0;
      last_chg_ms = 0;
      auto_digital_polled = false;
      auto_power_polled = false;
      analog_seen = false;
      rear_clear_until_ms = 0;
      rear_clear_recovery_cmd.clear();
      clean_motor_rearm_ms = 0;
      last_motion_ms = esphome::millis();
      last_telem_ms = last_motion_ms;
      ctrl_mode = MODE_IDLE;
      path_len = 0;
      path_idx = 0;
      vel_target_v = 0.0f;
      vel_target_w = 0.0f;
      desired_vac_pct = 0;
      desired_brush_rpm = 0;
      desired_side_brush_pct = 0;
      raw_clean_motor_mask = 0;
      clear_aux();
      motors_active = false;
      wheels_moving = false;
      ESP_LOGI(TAG, "UART link recovered cleanly");
      emit_frame("#E UART_RECOVERED\x1A");
      return;
    }
    if (passive_mode) emit_telemetry();
    return;
  }
  if (payload.find("SNSR_LEFT_WHEEL_EXTENDED") != std::string::npos ||
      payload.find("LFRONTBIT") != std::string::npos) {
    uart_bad_resp_streak = 0;
    if (passive_mode && !uart_recovering && !uart_dead) {
      parse_passive_digital_sensors(uart, payload);
    } else if (!passive_mode && !uart_recovering && !uart_dead) {
      uint32_t now_rx = esphome::millis();
      last_telem_ms = now_rx;
      parse_digital_sensors(uart, payload);
      fast_cycles_since_lds++;
      fast_cycles_since_analog++;
      fast_cycles_since_accel++;
      bool state_changed = (last_bump_mask != prev_emitted_bump_mask) ||
                           (wheel_drops != prev_emitted_drops) ||
                           (ext_pwr != prev_emitted_ext_pwr) ||
                           ((int) ctrl_mode != prev_emitted_mode) ||
                           (path_idx != prev_emitted_path_idx);
      if (state_changed || last_telem_emit_ms == 0 || (now_rx - last_telem_emit_ms >= 85)) {
        emit_telemetry();
      }
      if (auto_digital_polled && !wheel_drops && !raw_wheel_drop &&
          (last_bump_mask == 0 || is_bumper_escape_mode(last_bump_mask))) {
        pending_motor_update = true;
      }
    }
    if (wait_state == WAIT_SENSORS) wait_state = WAIT_NONE;
    return;
  }
  if (payload.find("ExtPwrPresent") != std::string::npos ||
      payload.find("FuelPercent") != std::string::npos) {
    parse_charger(uart, payload);
    passive_last_chg_ms = esphome::millis();
    if (wait_state == WAIT_CHARGER) wait_state = WAIT_NONE;
    return;
  }
  if (payload.find("ExternalVoltage") != std::string::npos ||
      payload.find("BatteryVoltage") != std::string::npos ||
      payload.find("DropSensorLeft") != std::string::npos ||
      payload.find("LeftDropInMM") != std::string::npos ||
      payload.find("DropSensorRight") != std::string::npos ||
      payload.find("RightDropInMM") != std::string::npos ||
      payload.find("WallSensor") != std::string::npos) {
    uart_bad_resp_streak = 0;
    bool both_drops_seen = parse_analog_sensors(uart, payload);
    fast_cycles_since_analog = 0;
    last_analog_ms = (analog_refresh_pending && !both_drops_seen) ? 0 : esphome::millis();
    if (wait_state == WAIT_ANALOG) wait_state = WAIT_NONE;
    return;
  }
  if (payload.find("PitchInDegrees") != std::string::npos) {
    uart_bad_resp_streak = 0;
    last_accel_ms = esphome::millis();
    fast_cycles_since_accel = 0;
    parse_accel(payload);
    if (wait_state == WAIT_ACCEL) wait_state = WAIT_NONE;
    return;
  }
  if (wait_state == WAIT_SETMOTOR || starts_with(payload, "SetMotor")) {
    if (wait_state == WAIT_SETMOTOR) wait_state = WAIT_NONE;
    return;
  }
  if (auto_mode && !uart_recovering && !uart_dead &&
      (wait_state == WAIT_LDS || wait_state == WAIT_MOTORS ||
       wait_state == WAIT_SENSORS || wait_state == WAIT_ANALOG ||
       wait_state == WAIT_ACCEL)) {
    uart_bad_resp_streak++;
    if (wait_state == WAIT_ANALOG && analog_refresh_pending) last_analog_ms = 0;
    ESP_LOGW(TAG, "Unexpected UART reply for wait=%d (streak=%d): %.60s",
             (int) wait_state, uart_bad_resp_streak, payload.c_str());
    if (uart_bad_resp_streak >= 3) {
      trigger_uart_recovery(uart, "bad_resp");
      return;
    }
  }
  if (wait_state != WAIT_NONE) {
    wait_state = WAIT_NONE;
  }
}

inline void on_uart_rx(esphome::uart::UARTComponent *uart, const std::string &payload) {
  on_uart_rx_body(uart, payload);
  if (uart && tcp_tx_failed) {
    tcp_tx_failed = false;
    close_client(uart);
    return;
  }
  if (uart && client_fd >= 0 && !in_uart_rx_chain && wait_state == WAIT_NONE &&
      !uart_recovering && !uart_dead) {
    if (auto_mode) {
      in_uart_rx_chain = true;
      poll_lds_tap();
      process_lds_tap(uart);
      if (tcp_tx_failed) {
        tcp_tx_failed = false;
        close_client(uart);
        in_uart_rx_chain = false;
        return;
      }
      run_auto_scheduler(uart);
      flush_tx(uart);
      in_uart_rx_chain = false;
    } else if (passive_mode) {
      in_uart_rx_chain = true;
      poll_lds_tap();
      process_lds_tap(uart);
      if (tcp_tx_failed) {
        tcp_tx_failed = false;
        close_client(uart);
        in_uart_rx_chain = false;
        return;
      }
      run_passive_scheduler(uart);
      flush_tx(uart);
      in_uart_rx_chain = false;
    }
  }
}

// Legacy 1-arg wrapper
inline void forward_uart_rx(const std::string &payload) {
  on_uart_rx(nullptr, payload);
}

inline bool find_carrot(float mx, float my, float base_lookahead, float &cx, float &cy, float &cte_out) {
  if (path_len <= 0) {
    cte_out = 0.0f;
    return false;
  }
  if (path_len == 1) {
    cx = path[0].x;
    cy = path[0].y;
    cte_out = hypotf(cx - mx, cy - my);
    path_idx = 0;
    return true;
  }
  int lo_i = (path_idx > 2) ? (path_idx - 2) : 0;
  int hi_i = path_idx + 14;
  if (hi_i > path_len - 2) hi_i = path_len - 2;
  if (lo_i > hi_i) lo_i = hi_i;

  int best_seg = lo_i;
  float best_d2 = 1e9f;
  float best_qx = path[lo_i].x;
  float best_qy = path[lo_i].y;
  float best_t = 0.0f;
  float best_seg_len = 0.0f;

  for (int i = lo_i; i <= hi_i; ++i) {
    float ax = path[i].x, ay = path[i].y;
    float bx = path[i + 1].x, by = path[i + 1].y;
    float sx = bx - ax, sy = by - ay;
    float seg2 = sx * sx + sy * sy;
    float t = (seg2 > 1e-6f) ? clampf(((mx - ax) * sx + (my - ay) * sy) / seg2, 0.0f, 1.0f) : 0.0f;
    float qx = ax + t * sx;
    float qy = ay + t * sy;
    float d2 = (mx - qx) * (mx - qx) + (my - qy) * (my - qy);
    if (d2 < best_d2) {
      best_d2 = d2;
      best_seg = i;
      best_qx = qx;
      best_qy = qy;
      best_t = t;
      best_seg_len = sqrtf(seg2);
    }
  }

  path_idx = best_seg;
  float cte = sqrtf(best_d2);
  cte_out = cte;
  float lookahead = clampf(base_lookahead - 0.55f * cte, 0.14f, base_lookahead);

  float rem = lookahead;
  float rem_on_seg = best_seg_len * (1.0f - best_t);
  if (best_seg_len > 1e-4f && rem <= rem_on_seg) {
    float u = best_t + rem / best_seg_len;
    cx = path[best_seg].x + u * (path[best_seg + 1].x - path[best_seg].x);
    cy = path[best_seg].y + u * (path[best_seg + 1].y - path[best_seg].y);
    return true;
  }
  rem -= rem_on_seg;

  for (int i = best_seg + 1; i < path_len - 1; ++i) {
    float ax = path[i].x, ay = path[i].y;
    float bx = path[i + 1].x, by = path[i + 1].y;
    float seg = hypotf(bx - ax, by - ay);
    if (seg <= 1e-4f) continue;
    if (rem <= seg) {
      float t = rem / seg;
      cx = ax + t * (bx - ax);
      cy = ay + t * (by - ay);
      return true;
    }
    rem -= seg;
  }
  (void) best_qx;
  (void) best_qy;
  cx = path[path_len - 1].x;
  cy = path[path_len - 1].y;
  return true;
}

inline float d_shape_clearance(float lx, float ly, float half_w_eff) {
  if (chassis_is_round) {
    float base_r = fmaxf(d_front_x, fmaxf(d_half_w, d_rear_r));
    float r_eff = fmaxf(0.05f, base_r + fmaxf(0.0f, half_w_eff - d_half_w));
    return sqrtf(lx * lx + ly * ly) - r_eff;
  }
  if (chassis_is_rect) {
    float delta = fmaxf(0.0f, half_w_eff - d_half_w);
    float fx = fmaxf(0.080f, d_front_x + delta);
    float rx = fmaxf(0.080f, d_rear_r + delta);
    float cx = 0.5f * (fx - rx);
    float hx = 0.5f * (fx + rx);
    float cr = clampf(corner_r, 0.0f, fminf(hx, half_w_eff) * 0.90f);
    float dx = fabsf(lx - cx) - (hx - cr);
    float dy = fabsf(ly) - (half_w_eff - cr);
    if (dx <= 0.0f && dy <= 0.0f) {
      return fmaxf(dx, dy) - cr;
    }
    float ox = fmaxf(0.0f, dx);
    float oy = fmaxf(0.0f, dy);
    return sqrtf(ox * ox + oy * oy) - cr;
  }
  // Never shrink front bumper reach inward when half_w_eff < d_half_w.
  float fx = d_front_x + fmaxf(0.0f, half_w_eff - d_half_w);
  if (fx < 0.080f) fx = 0.080f;
  float rear_cx = -(d_rear_r - d_half_w);
  if (rear_cx > 0.0f) rear_cx = 0.0f;
  if (lx >= rear_cx) {
    float cr = clampf(corner_r, 0.0f, fminf(fx, half_w_eff) * 0.95f);
    float fx_in = fx - cr;
    float hw_in = half_w_eff - cr;
    float ay = fabsf(ly);
    float dx = lx - fx_in;
    float dy = ay - hw_in;
    if (dx <= 0.0f && dy <= 0.0f) {
      return fmaxf(dx, dy) - cr;
    }
    float ox = fmaxf(0.0f, dx);
    float oy = fmaxf(0.0f, dy);
    return sqrtf(ox * ox + oy * oy) - cr;
  }
  float rx = lx - rear_cx;
  return sqrtf(rx * rx + ly * ly) - half_w_eff;
}

inline float eval_arc_clearance(
    float v,
    float w,
    float half_w,
    float look_s,
    float early_exit_clr = -1e9f) {
  ensure_trig_luts();
  float min_clr = 9.9f;
  bool straight_rev = (v < -0.005f && fabsf(w) < 0.05f);
  bool pure_rot = (fabsf(v) < 0.005f && fabsf(w) > 0.05f);
  float rx[4], ry[4], rc[4], rs[4];
  float dt_s = look_s * 0.25f;
  if (fabsf(w) < 1e-4f) {
    for (int k = 0; k < 4; ++k) {
      rx[k] = v * dt_s * (float) (k + 1);
      ry[k] = 0.0f;
      rc[k] = 1.0f;
      rs[k] = 0.0f;
    }
  } else {
    float x = 0.0f, y = 0.0f, th = 0.0f;
    for (int k = 0; k < 4; ++k) {
      float mid = th + 0.5f * w * dt_s;
      x += v * cosf(mid) * dt_s;
      y += v * sinf(mid) * dt_s;
      th += w * dt_s;
      rx[k] = x;
      ry[k] = y;
      rc[k] = cosf(th);
      rs[k] = sinf(th);
    }
  }
  bool full_ring = (fabsf(w) > 0.05f || v < 0.0f);
  float r_min_m = lds_min_mm * 0.001f;
  float r_ring_max = lds_ring_max_m();
  float body_r = chassis_is_rect
      ? fmaxf(hypotf(d_front_x, d_half_w), hypotf(d_rear_r, d_half_w))
      : fmaxf(d_rear_r, hypotf(d_front_x, d_half_w));
  float max_reach = fabsf(v) * look_s + fmaxf(0.42f, body_r + 0.15f);
  float max_reach2 = max_reach * max_reach;
  float rev_hw = chassis_is_round
      ? fmaxf(0.05f, chassis_eff_half_w() + fmaxf(0.0f, half_w - d_half_w))
      : half_w;
  for (int b = 0; b < 72; ++b) {
    float r = lds_ring[b];
    if (r >= r_ring_max || r < r_min_m) continue;
    float px = lds_ring_px[b];
    if (!full_ring && px < -0.05f) continue;
    float py = lds_ring_py[b];
    if (px * px + py * py > max_reach2) continue;
    if (straight_rev && (px >= 0.0f || fabsf(py) >= (rev_hw - 0.004f))) continue;
    float clr0 = pure_rot ? d_shape_clearance(px, py, half_w) : 9.9f;
    for (int k = 0; k < 4; ++k) {
      float dx = px - rx[k];
      float dy = py - ry[k];
      float lx = rc[k] * dx + rs[k] * dy;
      float ly = -rs[k] * dx + rc[k] * dy;
      float clr = d_shape_clearance(lx, ly, half_w);
      if (pure_rot && clr0 < 0.015f && clr >= (clr0 - 0.002f) && clr > 0.0f) continue;
      if (clr < min_clr) {
        min_clr = clr;
        if (min_clr < early_exit_clr) return min_clr;
      }
    }
  }
  return min_clr;
}

inline void compute_and_send_motor(esphome::uart::UARTComponent *uart) {
  pending_motor_update = false;
  uint32_t now_ms = esphome::millis();
  float dt = (last_ctrl_ms > 0 && (int32_t)(now_ms - last_ctrl_ms) > 0) ? ((now_ms - last_ctrl_ms) * 0.001f) : 0.10f;
  last_ctrl_ms = now_ms;
  if (dt > 0.40f) dt = 0.40f;
  if (dt < 0.02f) dt = 0.02f;

  float mx = 0.0f, my = 0.0f, mth = 0.0f;
  get_map_pose(mx, my, mth);

  float v_t = 0.0f;
  float w_t = 0.0f;
  float horizon_s = 2.4f;
  float rot_rem_yaw = 0.0f;
  bool soft_stop = false;
  bool immediate_stop = false;

  if (!auto_digital_polled || (!auto_power_polled && !is_bounded_undock_move())) {
    if (wheels_moving || v_cmd != 0.0f || w_cmd != 0.0f) stop_wheels_only(uart);
    return;
  }
  if (analog_refresh_pending && cap_analog) {
    if (wheels_moving || v_cmd != 0.0f || w_cmd != 0.0f) stop_wheels_only(uart);
    return;
  }
  if (cliff_confirm_pending) {
    if (wheels_moving || v_cmd != 0.0f || w_cmd != 0.0f) stop_wheels_only(uart);
    return;
  }
  if (wheel_drops) {
    ctrl_mode = MODE_IDLE;
  } else if ((raw_wheel_drop || wheel_drop_start_ms != 0) && rear_clear_until_ms == 0) {
    stop_wheels_only(uart);
    return;
  }
  bool dock_drive_allowed = (ctrl_mode == MODE_DOCK_BACK) || is_bounded_undock_move();
  if (is_docked_power() && !dock_drive_allowed) {
    if (ctrl_mode != MODE_IDLE) {
      ctrl_mode = MODE_IDLE;
      path_len = 0; path_idx = 0;
      emit_frame("#E BLOCKED docked\x1A");
    }
    if (wheels_moving || v_cmd != 0.0f || w_cmd != 0.0f) stop_wheels_only(uart);
    return;
  }

  if (ctrl_mode != MODE_PATH) {
    edge_psi_trim = 0.0f;
    edge_graze_cushion_m = 0.0f;
  }
  last_lds_wall_gap_mm = -1.0f;
  if (ctrl_mode == MODE_IDLE) {
    v_t = 0.0f;
    w_t = 0.0f;
  } else if (ctrl_mode == MODE_VEL) {
    if (now_ms - last_vel_ms > 1000) {
      v_t = 0.0f;
      w_t = 0.0f;
    } else {
      v_t = clampf(vel_target_v, -max_lin_vel_cfg, max_lin_vel_cfg);
      w_t = clampf(vel_target_w, -max_ang_vel_cfg, max_ang_vel_cfg);
    }
  } else if (ctrl_mode == MODE_MOVE) {
    float traveled = hypotf(odom_x - move_start_ox, odom_y - move_start_oy);
    float rem = move_target_m - traveled;
    if (traveled > move_last_prog_m + 0.008f) {
      move_last_prog_m = traveled;
      move_stall_ms = now_ms;
    }
    float move_tol = (move_target_m <= 0.15f) ? 0.006f : 0.015f;
    if (rem <= move_tol) {
      ctrl_mode = MODE_IDLE;
      move_allow_rear_touch = false;
      soft_stop = true;
      last_analog_ms = 0;
      last_chg_ms = 0;
      lds_post_stop_scans = 0;
      if (!lds_tap_active) { last_lds_ms = 0; last_lds_attempt_ms = 0; }
      emit_frame("#E MOVE_DONE\x1A");
    } else if (move_dir < 0.0f && !move_allow_rear_touch && last_lds_ms > 0 && (now_ms - last_lds_ms < lds_fresh_window_ms()) &&
               eval_arc_clearance(-0.07f, 0.0f, d_half_w, 0.35f) < 0.012f) {
      ctrl_mode = MODE_IDLE;
      move_allow_rear_touch = false;
      immediate_stop = true;
      emit_frame("#E REAR_CLEARANCE_STOP\x1A");
    } else if (now_ms - move_stall_ms > ((move_dir < 0.0f) ? 1500 : 3000)) {
      ctrl_mode = MODE_IDLE;
      move_allow_rear_touch = false;
      immediate_stop = true;
      emit_frame("#E STALLED\x1A");
    } else {
      float spd = fminf(move_speed_mps, fmaxf(0.030f, 0.45f * rem + 0.020f));
      if (move_dir < 0.0f && !(last_lds_ms > 0 && (now_ms - last_lds_ms < lds_fresh_window_ms()))) {
        spd = fminf(spd, 0.05f);
      }
      v_t = move_dir * spd;
      w_t = clampf(1.2f * wrap_angle(move_hold_yaw - odom_th), -0.20f, 0.20f);
      horizon_s = fminf(horizon_s, fmaxf(0.22f, rem / fmaxf(0.05f, spd)));
    }
  } else if (ctrl_mode == MODE_ROTATE) {
    float cur_th = rotate_is_rel ? odom_th : mth;
    float tol = rotate_is_rel ? 0.018f : 0.025f;
    float yaw_err = wrap_angle(rotate_target_yaw - cur_th);
    if (fabsf(wrap_angle(odom_th - rot_last_th)) > 0.04f) {
      rot_last_th = odom_th;
      rot_stall_ms = now_ms;
    }
    if (fabsf(yaw_err) < tol) {
      ctrl_mode = MODE_IDLE;
      lds_post_stop_scans = 0;
      if (!lds_tap_active) { last_lds_ms = 0; last_lds_attempt_ms = 0; }
      immediate_stop = true;
      emit_frame("#E ROTATE_DONE\x1A");
    } else if (now_ms - rot_stall_ms > 3000) {
      ctrl_mode = MODE_IDLE;
      immediate_stop = true;
      emit_frame("#E STALLED\x1A");
    } else {
      v_t = 0.0f;
      rot_rem_yaw = fabsf(yaw_err);
      float mag = clampf(1.35f * rot_rem_yaw, 0.13f, 0.72f);
      w_t = (yaw_err >= 0.0f) ? mag : -mag;
      float t_est = rot_rem_yaw / mag;
      horizon_s = fminf(1.2f, fmaxf(0.05f, t_est * 0.85f));
      if (last_lds_ms > 0 && (now_ms - last_lds_ms < lds_fresh_window_ms())) {
        rot_backed_m = hypotf(odom_x - rot_back_ox, odom_y - rot_back_oy);
        if (rot_backed_m < 0.065f &&
            (!rotate_is_rel || fabsf(yaw_err) > 0.30f) &&
            eval_arc_clearance(0.0f, w_t, d_half_w, 0.50f) < 0.006f &&
            eval_arc_clearance(-0.065f, 0.0f, d_half_w, 0.45f) >= 0.020f) {
          v_t = -0.065f;
          w_t = 0.0f;
          rot_rem_yaw = 0.0f;
          horizon_s = 0.45f;
        }
      }
    }
  } else if (ctrl_mode == MODE_DOCK_BACK) {
    if (dock_seat_stage == 2) {
      v_t = 0.0f;
      w_t = 0.0f;
      if (wheels_moving) immediate_stop = true;
      if (ms_reached(now_ms, dock_seat_until_ms + 3000)) {
        dock_seat_stage = 3;
        if (dock_rock_start_ms == 0) dock_rock_start_ms = now_ms;
        dock_pwr_confirm = 0;
      }
    } else if (dock_seat_stage == 3) {
      if (dock_rock_start_ms > 0 && (now_ms - dock_rock_start_ms > 3500)) {
        ctrl_mode = MODE_IDLE;
        dock_seat_stage = 0;
        dock_rock_start_ms = 0;
        immediate_stop = true;
        emit_frame("#E DOCK_MISS\x1A");
      } else {
        v_t = -0.003f;
        int half_cycle = (int) ((now_ms - dock_rock_start_ms) / 700);
        float target_th = wrap_angle(dock_hold_yaw + ((half_cycle % 2 == 0) ? 0.065f : -0.065f));
        w_t = clampf(1.8f * wrap_angle(target_th - odom_th), -0.09f, 0.09f);
        horizon_s = 0.28f;
      }
    } else {
      float backed = hypotf(odom_x - dock_start_ox, odom_y - dock_start_oy);
      if (backed > dock_last_progress_m + 0.004f) {
        dock_last_progress_m = backed;
        dock_stall_ms = now_ms;
      }
      if (!dock_in_wiggle && (backed >= dock_wiggle_start_m || (backed > 0.04f && (now_ms - dock_stall_ms > 700)))) {
        dock_in_wiggle = true;
        dock_wiggle_phase_ms = now_ms;
        dock_wiggle_start_ms = now_ms;
      }
      if (backed >= dock_max_m ||
          (now_ms - dock_stall_ms > 3000) ||
          (dock_in_wiggle && (now_ms - dock_wiggle_start_ms > 20000)) ||
          (dock_in_wiggle && (now_ms - dock_stall_ms > 2200))) {
        ctrl_mode = MODE_IDLE;
        dock_seat_stage = 0;
        immediate_stop = true;
        emit_frame("#E DOCK_MISS\x1A");
      } else if (!dock_in_wiggle) {
        v_t = -dock_speed_mps;
        w_t = clampf(1.8f * wrap_angle(dock_hold_yaw - odom_th), -0.22f, 0.22f);
        horizon_s = 0.45f;
      } else {
        v_t = -0.015f;
        int half_cycle = (int) ((now_ms - dock_wiggle_phase_ms) / 900);
        float target_th = wrap_angle(dock_hold_yaw + ((half_cycle % 2 == 0) ? 0.055f : -0.055f));
        w_t = clampf(1.8f * wrap_angle(target_th - odom_th), -0.10f, 0.10f);
        horizon_s = 0.32f;
      }
    }
  } else if (ctrl_mode == MODE_PATH) {
    if (path_len <= 0) {
      ctrl_mode = MODE_IDLE;
    } else {
      float gx = path[path_len - 1].x;
      float gy = path[path_len - 1].y;
      float d_goal = hypotf(gx - mx, gy - my);
      bool edge_wall_leg = (motion_profile == PROFILE_EDGE && !path_has_yaw);
      float seg_ref_yaw = path_final_yaw;
      if (path_len >= 2 && path_idx + 1 < path_len) {
        float sdx = path[path_idx + 1].x - path[path_idx].x;
        float sdy = path[path_idx + 1].y - path[path_idx].y;
        if (hypotf(sdx, sdy) > 0.05f) {
          seg_ref_yaw = atan2f(sdy, sdx);
        }
      }
      float psi_wall = wrap_angle(mth - seg_ref_yaw);
      bool wall_aligned = (fabsf(psi_wall) < 0.55f);
      float fx_w = cosf(path_final_yaw), fy_w = sinf(path_final_yaw);
      float along_rem = (gx - mx) * fx_w + (gy - my) * fy_w;
      float lat_err = -(gx - mx) * fy_w + (gy - my) * fx_w;
      bool edge_plane_reached = (!path_end_is_mid && edge_wall_leg && wall_aligned && along_rem <= 0.012f &&
                                 fabsf(lat_err) <= 0.07f && d_goal <= 0.12f);
      bool is_clean_mode = (motion_profile == PROFILE_CLEAN || motion_profile == PROFILE_EDGE);
      float arrive_r = (!path_has_yaw && motion_profile == PROFILE_EDGE) ? 0.020f
                     : ((!path_has_yaw && is_clean_mode) ? 0.040f : 0.08f);
      if (d_goal < arrive_r || edge_plane_reached) {
        if (path_has_yaw) {
          float yaw_err = wrap_angle(path_final_yaw - mth);
          if (fabsf(yaw_err) < 0.055f) {
            ctrl_mode = MODE_IDLE;
            lds_post_stop_scans = 0;
            if (!lds_tap_active) { last_lds_ms = 0; last_lds_attempt_ms = 0; }
            immediate_stop = (fabsf(v_cmd) < 0.02f);
            soft_stop = !immediate_stop;
            emit_frame("#E REACHED\x1A");
          } else {
            v_t = 0.0f;
            rot_rem_yaw = fabsf(yaw_err);
            float mag = clampf(1.35f * rot_rem_yaw, 0.13f, 0.68f);
            w_t = (yaw_err >= 0.0f) ? mag : -mag;
            horizon_s = fminf(1.0f, fmaxf(0.18f, (rot_rem_yaw / mag) * 0.90f));
            if (last_lds_ms > 0 && (now_ms - last_lds_ms < lds_fresh_window_ms())) {
              if (eval_arc_clearance(0.0f, w_t, d_half_w, 0.50f) < 0.012f &&
                  eval_arc_clearance(-0.065f, 0.0f, d_half_w, 0.45f) >= 0.020f) {
                v_t = -0.065f;
                w_t = 0.0f;
                rot_rem_yaw = 0.0f;
                horizon_s = 0.45f;
              }
            }
          }
        } else {
          ctrl_mode = MODE_IDLE;
          lds_post_stop_scans = 0;
          if (!lds_tap_active) { last_lds_ms = 0; last_lds_attempt_ms = 0; }
          soft_stop = true;
          emit_frame("#E REACHED\x1A");
        }
      } else {
        float base_la = is_clean_mode
            ? clampf(0.22f + 0.25f * fabsf(v_cmd), 0.22f, 0.30f)
            : clampf(0.36f + 0.45f * fabsf(v_cmd), 0.34f, 0.48f);
        float cx = gx, cy = gy, cte = 0.0f;
        find_carrot(mx, my, base_la, cx, cy, cte);
        float dx = cx - mx, dy = cy - my;
        float c = cosf(mth), s = sinf(mth);
        float lx = c * dx + s * dy;
        float ly = -s * dx + c * dy;
        float herr = atan2f(ly, lx);

        bool near_edge_plane = (edge_wall_leg && wall_aligned && along_rem <= 0.22f &&
                                along_rem > -0.05f && fabsf(lat_err) <= 0.22f);
        if (near_edge_plane && last_bump_mask == 0) {
          rotating_in_place = false;
        } else if (!rotating_in_place && fabsf(herr) > 0.90f) {
          rotating_in_place = true;
        } else if (rotating_in_place && last_bump_mask == 0 && fabsf(herr) < 0.18f) {
          rotating_in_place = false;
        }

        if (rotating_in_place) {
          if (fabsf(v_cmd) > 0.03f) {
            v_t = 0.0f;
            w_t = 0.0f;
            rot_rem_yaw = 0.0f;
            horizon_s = 0.65f;
          } else {
            v_t = 0.0f;
            rot_rem_yaw = fabsf(herr);
            float mag = is_clean_mode
                ? clampf(1.30f * rot_rem_yaw, 0.13f, 0.68f)
                : clampf(1.35f * rot_rem_yaw, 0.13f, 0.75f);
            w_t = (herr >= 0.0f) ? mag : -mag;
            horizon_s = fminf(1.0f, fmaxf(0.18f, (rot_rem_yaw / mag) * 0.90f));
          }
          if (last_bump_mask != 0 &&
              ((last_bump_mask & 48) ||
               (w_t > 0.01f && (last_bump_mask & 3)) ||
               (w_t < -0.01f && (last_bump_mask & 12)) ||
               (fabsf(w_t) <= 0.01f && (last_bump_mask & 15)))) {
            ctrl_mode = MODE_IDLE;
            immediate_stop = true;
          }
          if (!immediate_stop && last_lds_ms > 0 && (now_ms - last_lds_ms < lds_fresh_window_ms())) {
            float rot_clr = eval_arc_clearance(0.0f, w_t, d_half_w - 0.006f, 0.50f);
            if (rot_clr < 0.012f) {
              float arc_w = (herr >= 0.0f) ? 0.35f : -0.35f;
              if ((rear_clear_cooldown_ms == 0 || (now_ms - rear_clear_cooldown_ms) > 3500) &&
                  eval_arc_clearance(-0.045f, 0.0f, d_half_w, 0.45f) >= 0.025f) {
                v_t = -0.045f;
                w_t = 0.0f;
                rot_rem_yaw = 0.0f;
                horizon_s = 0.45f;
              } else if (last_bump_mask == 0 && eval_arc_clearance(0.070f, arc_w, d_half_w - 0.008f, 0.50f) >= 0.015f) {
                v_t = 0.070f;
                w_t = arc_w;
                rot_rem_yaw = 0.0f;
                horizon_s = 0.45f;
              } else if (last_bump_mask == 0 && eval_arc_clearance(0.070f, 0.0f, d_half_w - 0.008f, 0.45f) >= 0.020f) {
                v_t = 0.070f;
                w_t = 0.0f;
                rot_rem_yaw = 0.0f;
                horizon_s = 0.45f;
              } else if (last_bump_mask == 0 && fabsf(herr) > 2.2f && eval_arc_clearance(0.0f, -w_t, d_half_w, 0.50f) >= 0.025f) {
                w_t = -w_t;
              } else {
                ctrl_mode = MODE_IDLE;
                immediate_stop = true;
                if (obstacle_cooldown_ms == 0 || (now_ms - obstacle_cooldown_ms > 2000)) {
                  obstacle_cooldown_ms = now_ms;
                  emit_frame("#E OBSTACLE\x1A");
                }
              }
            }
          }
        } else {
          bool active_side_graze = (side_graze_until_ms > 0 && ms_before(now_ms, side_graze_until_ms) &&
                                    (last_bump_mask == 1 || last_bump_mask == 8) && last_bump_mask == side_graze_last_mask);
          if (last_bump_mask != 0 && !active_side_graze) {
            ctrl_mode = MODE_IDLE;
            immediate_stop = true;
          } else {
          float prof_max_v = profile_max_lin_vel();
          float L_eff = fmaxf(0.16f, hypotf(lx, ly));
          float kappa = (2.0f * ly) / (L_eff * L_eff);
          v_t = prof_max_v / (1.0f + 1.8f * fabsf(kappa) + 1.5f * fmaxf(0.0f, cte - 0.06f));
          float min_v_goal = (d_goal < 0.25f) ? 0.035f : 0.06f;
          if (!path_end_is_mid && d_goal < 0.55f) {
            v_t = fminf(v_t, fmaxf(min_v_goal, 0.34f * d_goal + 0.020f));
          } else if (path_end_is_mid && d_goal < 0.25f) {
            v_t = fminf(v_t, fmaxf(min_v_goal, 0.34f * d_goal + 0.020f));
          }
          v_t = clampf(v_t, fminf(min_v_goal, prof_max_v), prof_max_v);
          float max_fwd_w = is_clean_mode ? 0.55f : 0.65f;
          float w_nom = v_t * kappa;
          w_t = clampf(w_nom - 0.12f * (vth - w_nom), -max_fwd_w, max_fwd_w);
          float front_box_x = 9.9f;
          if (edge_hold_rem_m > 0.0f) {
            float dh = hypotf(odom_x - edge_hold_ox, odom_y - edge_hold_oy);
            edge_hold_ox = odom_x;
            edge_hold_oy = odom_y;
            edge_hold_rem_m = fmaxf(0.0f, edge_hold_rem_m - dh);
          }
          if (motion_profile == PROFILE_EDGE && wall_sensor_side != 0) {
            const float side_s = (wall_sensor_side > 0) ? -1.0f : 1.0f;
            float w_t_away = side_s * w_t;
            bool fr_intrude = false;
            int fr_intrude_hits = 0;
            bool fr_step_ahead = false;
            float theta_wall = psi_wall;
            float lds_right_gap_m = 9.9f;
            float lds_center_gap_m = 9.9f;
            float lds_front_gap_m = 9.9f;
            bool has_lds_wall = false;
            uint32_t lds_max_age_ms = lds_fresh_window_ms();
            if (last_lds_ms > 0 && (now_ms - last_lds_ms < lds_max_age_ms)) {
              if (lds_edge_fit_valid) {
                float prop_th = wrap_angle(odom_th - lds_edge_fit_wall_odom_yaw);
                if (fabsf(wrap_angle(prop_th - psi_wall)) <= 0.35f) {
                  has_lds_wall = true;
                  theta_wall = clampf(prop_th, -0.50f, 0.50f);
                  float dx_o = odom_x - lds_scan_odom_x;
                  float dy_o = odom_y - lds_scan_odom_y;
                  float lat_away = side_s * (-dx_o * lds_edge_fit_sin_wy + dy_o * lds_edge_fit_cos_wy);
                  lds_center_gap_m = fmaxf(0.0f, lds_edge_fit_ry_center_proj - chassis_eff_half_w() + lat_away);
                  lds_front_gap_m = fmaxf(0.0f, lds_edge_fit_ry_front_proj - chassis_eff_half_w() + lat_away);
                  lds_right_gap_m = fminf(lds_center_gap_m, lds_front_gap_m);
                }
              }
              front_box_x = has_lds_wall ? lds_scan_front_box_fit : lds_scan_front_box_nofit;
              fr_intrude_hits = has_lds_wall ? lds_scan_fr_intrude_fit : lds_scan_fr_intrude_nofit;
              fr_step_ahead = has_lds_wall ? lds_scan_fr_step_fit : lds_scan_fr_step_nofit;
              bool near_end_wall = (!path_end_is_mid && (along_rem <= 0.52f || d_goal <= 0.52f)) || (front_box_x <= (turret_to_front_m() + 0.32f));
              fr_intrude = (!near_end_wall && fr_intrude_hits >= 2);
              if (near_end_wall) {
                fr_step_ahead = false;
              }
            }
            last_lds_wall_gap_mm = (has_lds_wall && lds_center_gap_m <= 0.45f)
                ? (lds_center_gap_m * 1000.0f)
                : -1.0f;
            bool right_graze_active = (side_graze_until_ms > 0 && ms_before(now_ms, side_graze_until_ms) && (side_graze_dir * side_s) > 0.0f);
            if (edge_graze_cushion_m > 0.0f && !right_graze_active) {
              edge_graze_cushion_m = fmaxf(0.0f, edge_graze_cushion_m - 0.0005f * dt);
            }
            float eff_psi = side_s * (has_lds_wall ? theta_wall : psi_wall);
            float w_intr = clampf(2.0f * wrap_angle(0.22f - eff_psi), 0.0f, 0.24f);
            float w_step = clampf(1.8f * wrap_angle(0.16f - eff_psi), 0.0f, 0.18f);
            bool approaching_corner = (!path_end_is_mid && (along_rem <= 0.16f || d_goal <= 0.16f)) || (front_box_x <= (turret_to_front_m() + 0.15f));
            bool wall_aligned_edge = (fabsf(psi_wall) < 0.65f);
            if (approaching_corner && wall_aligned && !edge_plane_reached) {
              edge_psi_trim = 0.0f;
              bool ir_valid = (wall_sensor_ms > 0 && (now_ms - wall_sensor_ms < 1000) &&
                               wall_sensor_mm >= fmaxf(0.0f, wall_sensor_zero_mm - 12.0f) &&
                               wall_sensor_mm <= (wall_sensor_zero_mm + 165.0f));
              bool lds_valid = (has_lds_wall && lds_center_gap_m <= 0.22f);
              float v_corner_cap = clampf(0.28f * fmaxf(0.0f, along_rem) + 0.020f, 0.030f, 0.085f);
              v_t = fminf(v_t, v_corner_cap);
              if (ir_valid || lds_valid) {
                float ir_gap_m = fmaxf(0.0f, (wall_sensor_mm - wall_sensor_zero_mm) * 0.001f);
                float gap_m = (lds_valid && ir_valid)
                    ? fminf(lds_center_gap_m, ir_gap_m)
                    : (lds_valid ? lds_center_gap_m : ir_gap_m);
                float psi_des = 0.0f;
                float peel_lim = 0.010f + edge_graze_cushion_m;
                if (gap_m < peel_lim) {
                  psi_des = clampf(5.0f * (peel_lim - gap_m), 0.0f, 0.16f);
                } else if (edge_graze_cushion_m <= 0.001f && along_rem > 0.06f && gap_m > 0.016f) {
                  psi_des = -clampf(1.2f * (gap_m - 0.012f), 0.0f, 0.040f);
                }
                if (has_lds_wall && lds_front_gap_m < 0.008f) {
                  float psi_fc = clampf(4.5f * (0.008f - lds_front_gap_m), 0.0f, 0.16f);
                  if (psi_des < psi_fc) psi_des = psi_fc;
                }
                w_t_away = clampf(2.0f * wrap_angle(psi_des - eff_psi), -0.06f, 0.20f);
                prev_edge_gap_m = gap_m;
              } else {
                w_t_away = clampf(2.0f * wrap_angle(0.0f - eff_psi), -0.06f, 0.16f);
                prev_edge_gap_m = -1.0f;
              }
              if (fr_intrude) {
                w_t_away = fmaxf(w_t_away, w_intr);
                v_t = fminf(v_t, 0.075f);
              }
            } else if (!approaching_corner && d_goal > 0.07f && fabsf(herr) < 0.55f && wall_aligned_edge && front_box_x > (turret_to_front_m() + 0.045f)) {
              constexpr float TARGET_GAP_M = 0.011f;
              float target_gap_m = TARGET_GAP_M + edge_graze_cushion_m;
              bool suppress_wall_pull = (edge_hold_rem_m > 0.0f) || (cte > 0.08f && w_t_away > 0.02f);
              bool ir_valid = (wall_sensor_ms > 0 && (now_ms - wall_sensor_ms < 1000) &&
                               wall_sensor_mm >= fmaxf(0.0f, wall_sensor_zero_mm - 12.0f) &&
                               wall_sensor_mm <= (wall_sensor_zero_mm + 165.0f));
              bool lds_valid = (has_lds_wall && lds_center_gap_m <= 0.22f);
              if (ir_valid || lds_valid) {
                float ir_gap_m = fmaxf(0.0f, (wall_sensor_mm - wall_sensor_zero_mm) * 0.001f);
                float raw_gap_m = (lds_valid && ir_valid)
                    ? fminf(lds_center_gap_m, ir_gap_m)
                    : (lds_valid ? lds_center_gap_m : ir_gap_m);
                float gap_m = (prev_edge_gap_m >= 0.0f)
                    ? (0.55f * raw_gap_m + 0.45f * prev_edge_gap_m)
                    : raw_gap_m;
                prev_edge_gap_m = gap_m;
                float raw_err = gap_m - target_gap_m;
                float gap_err = (fabsf(raw_err) < 0.0010f)
                    ? 0.0f
                    : ((raw_err > 0.0f) ? (raw_err - 0.0010f) : (raw_err + 0.0010f));
                float psi_des;
                float psi_arc_cap = 0.22f;
                if (gap_err >= 0.0f) {
                  float eff_center_gap = has_lds_wall ? fminf(lds_center_gap_m, gap_m) : gap_m;
                  float base_p = clampf(atan2f(7.5f * gap_err, 1.0f), 0.0f, 0.28f);
                  psi_arc_cap = asinf(clampf((eff_center_gap - 0.008f) / (1.15f * chassis_eff_front_x()), 0.0f, 0.22f));
                  float psi_arc = (!fr_step_ahead && !fr_intrude && gap_m > 0.024f && eff_center_gap > 0.022f)
                      ? (0.80f * psi_arc_cap)
                      : 0.0f;
                  psi_des = -fminf(fmaxf(base_p, psi_arc), psi_arc_cap);
                } else {
                  psi_des = clampf(atan2f(-5.0f * gap_err, 1.0f), 0.0f, 0.18f);
                }
                if (has_lds_wall && lds_front_gap_m < 0.008f) {
                  float psi_fc = clampf(4.5f * (0.008f - lds_front_gap_m), 0.0f, 0.16f);
                  if (psi_des < psi_fc) psi_des = psi_fc;
                }
                bool lds_fresh = (last_lds_ms > 0 && (now_ms - last_lds_ms < lds_max_age_ms));
                if (!suppress_wall_pull && !right_graze_active && !(lds_fresh && !has_lds_wall) && !fr_intrude && !fr_step_ahead && gap_m < 0.055f) {
                  float dt_e = clampf(dt, 0.02f, 0.25f);
                  if (gap_err > 0.0f) {
                    edge_psi_trim = clampf(edge_psi_trim - 0.55f * gap_err * dt_e, -0.09f, 0.05f);
                  } else if (gap_err < 0.0f) {
                    edge_psi_trim = clampf(edge_psi_trim - 0.75f * gap_err * dt_e, -0.09f, 0.05f);
                  }
                  if ((gap_m < target_gap_m || (has_lds_wall && lds_front_gap_m < 0.008f)) && edge_psi_trim < 0.0f) {
                    edge_psi_trim *= 0.60f;
                  }
                } else if (suppress_wall_pull || right_graze_active || fr_intrude || fr_step_ahead || (lds_fresh && !has_lds_wall)) {
                  edge_psi_trim = 0.0f;
                } else {
                  edge_psi_trim *= 0.85f;
                }
                float psi_in_max = (gap_m > 0.024f) ? fmaxf(0.04f, psi_arc_cap) : 0.28f;
                float psi_cmd = clampf(psi_des + edge_psi_trim, -psi_in_max, 0.22f);
                float w_in_lim = (!fr_step_ahead && !fr_intrude && gap_m > 0.024f) ? -0.20f : -0.18f;
                float w_wall = clampf(2.0f * wrap_angle(psi_cmd - eff_psi), w_in_lim, 0.28f);
                if (suppress_wall_pull || (lds_fresh && !has_lds_wall)) {
                  if (fr_intrude) {
                    w_t_away = fmaxf(w_t_away, w_intr);
                    v_t = fminf(v_t, 0.075f);
                  } else if (fr_step_ahead) {
                    w_t_away = fmaxf(w_t_away, w_step);
                    v_t = fminf(v_t, 0.080f);
                  } else if (gap_m < 0.007f) {
                    w_t_away = fmaxf(w_t_away, 0.14f);
                    v_t = fminf(v_t, 0.08f);
                  } else if (gap_err < 0.0f && (!suppress_wall_pull || gap_m < 0.010f)) {
                    w_t_away = fmaxf(w_t_away, w_wall);
                    if (gap_m < 0.010f) v_t = fminf(v_t, 0.095f);
                  }
                } else {
                  if (fr_intrude) {
                    w_wall = fmaxf(w_wall, w_intr);
                    v_t = fminf(v_t, 0.075f);
                  } else if (fr_step_ahead) {
                    w_wall = fmaxf(w_wall, w_step);
                    v_t = fminf(v_t, 0.080f);
                  } else if (gap_m < 0.007f) {
                    w_wall = fmaxf(w_wall, 0.14f);
                    v_t = fminf(v_t, 0.08f);
                  } else if (gap_m < 0.010f) {
                    v_t = fminf(v_t, 0.095f);
                  }
                  if (cte <= 0.25f) {
                    w_t_away = w_wall;
                  } else {
                    w_t_away = clampf(0.55f * w_t_away + 0.45f * w_wall, -0.34f, 0.34f);
                  }
                }
                v_t = clampf(v_t, fminf(0.06f, edge_max_lin_vel_cfg), edge_max_lin_vel_cfg);
              } else {
                prev_edge_gap_m = -1.0f;
                edge_psi_trim = 0.0f;
                if (fr_intrude) {
                  w_t_away = fmaxf(w_t_away, w_intr);
                  v_t = fminf(v_t, 0.075f);
                } else if (fr_step_ahead) {
                  w_t_away = fmaxf(w_t_away, w_step);
                  v_t = fminf(v_t, 0.080f);
                }
              }
            } else {
              prev_edge_gap_m = -1.0f;
              edge_psi_trim = 0.0f;
            }
            w_t = side_s * w_t_away;
          }
          if (last_lds_ms > 0 && (now_ms - last_lds_ms < lds_fresh_window_ms())) {
            bool clean_prof = is_clean_mode;
            float t_front = turret_to_front_m();
            float front_stop = (motion_profile == PROFILE_EDGE) ? (t_front + 0.010f)
                             : (clean_prof ? (t_front + 0.013f) : (t_front + 0.035f));
            float slow_start = fmaxf(clean_prof ? 0.50f : 0.44f, front_stop + (clean_prof ? 0.25f : 0.20f));
            float half_w = clean_prof ? fmaxf(0.08f, d_half_w - 0.013f) : (d_half_w + 0.007f);
            float look_s = clean_prof ? 0.45f : 0.75f;
            float box_front = (motion_profile == PROFILE_EDGE && wall_sensor_side != 0) ? front_box_x : lds_scan_front_box_sym;
            float eff_front = (box_front < 9.0f) ? fminf(lds_front_m, box_front) : lds_front_m;

            if (eff_front < slow_start) {
              float cap = clampf(0.06f + 0.65f * (eff_front - front_stop), fminf(0.06f, prof_max_v), prof_max_v);
              if (v_t > cap) v_t = cap;
            }
            if (clean_prof && eff_front < fmaxf(0.54f, t_front + 0.295f)) {
              if (v_t > 0.11f) v_t = 0.11f;
            }
            if (!clean_prof) {
              const float nudge_near = chassis_eff_half_w() + 0.072f;
              const float nudge_far = chassis_eff_half_w() + 0.152f;
              if (lds_left_lat_m < nudge_near && lds_right_lat_m > nudge_far) {
                w_t = clampf(w_t - 0.16f, -max_ang_vel_cfg, max_ang_vel_cfg);
              } else if (lds_right_lat_m < nudge_near && lds_left_lat_m > nudge_far) {
                w_t = clampf(w_t + 0.16f, -max_ang_vel_cfg, max_ang_vel_cfg);
              }
            }

            float nom_clr = eval_arc_clearance(v_t, w_t, half_w, look_s, 0.005f);
            if (nom_clr < 0.005f && eff_front < (front_stop + 0.05f)) {
              static const float dw_cands[7] = {0.0f, 0.18f, -0.18f, 0.35f, -0.35f, 0.52f, -0.52f};
              float v_try = fminf(v_t, 0.12f);
              float best_w = w_t;
              float best_cost = 1e6f;
              bool found_clear = false;
              for (int i = 0; i < 7; ++i) {
                float w_cand = clampf(w_t + dw_cands[i], -max_ang_vel_cfg, max_ang_vel_cfg);
                float clr = eval_arc_clearance(v_try, w_cand, half_w, look_s, 0.005f);
                if (clr >= 0.005f) {
                  float cost = fabsf(w_cand - w_t);
                  if (!found_clear || cost < best_cost) {
                    found_clear = true;
                    best_cost = cost;
                    best_w = w_cand;
                  }
                }
              }
              if (found_clear) {
                v_t = v_try;
                w_t = best_w;
              } else if (eff_front <= front_stop &&
                         !(side_graze_until_ms > 0 && ms_before(now_ms, side_graze_until_ms) && lds_front_m > (t_front + 0.025f))) {
                ctrl_mode = MODE_IDLE;
                immediate_stop = true;
                if (obstacle_cooldown_ms == 0 || (now_ms - obstacle_cooldown_ms > 2000)) {
                  obstacle_cooldown_ms = now_ms;
                  emit_frame("#E OBSTACLE\x1A");
                }
              }
            }
          } else {
            float stale_cap = (lds_front_m < (turret_to_front_m() + 0.235f)) ? 0.06f : 0.08f;
            if (v_t > stale_cap) v_t = stale_cap;
          }
          if (side_graze_until_ms > 0 && ms_before(now_ms, side_graze_until_ms)) {
            v_t = fminf(v_t, 0.068f);
            w_t = (side_graze_dir > 0.0f) ? fmaxf(w_t, 0.28f) : fminf(w_t, -0.28f);
          }
          float max_abs_w = fmaxf(fabsf(w_t), fabsf(w_cmd));
          if (max_abs_w < 0.10f) {
            horizon_s = 1.1f;
          } else if (max_abs_w < 0.25f) {
            horizon_s = 0.70f;
          } else {
            horizon_s = clampf(0.55f / (1.0f + 1.5f * max_abs_w), 0.30f, 0.50f);
          }
          if (!immediate_stop && d_goal < 0.45f) {
            horizon_s = fminf(horizon_s, fmaxf(0.28f, d_goal / fmaxf(0.06f, v_t)));
          }
          if (side_graze_until_ms > 0 && ms_before(now_ms, side_graze_until_ms)) {
            horizon_s = fminf(horizon_s, 0.45f);
          }
          }
        }
      }
    }
  }

  if (soft_stop) {
    soft_stop_wheels(uart);
    return;
  }
  if (immediate_stop) {
    stop_wheels_only(uart);
    return;
  }

  // Apply slew-rate limits (allow responsive peel-away when very close to tracked wall while keeping normal turns/stops silky)
  float dv_max = MAX_LIN_ACCEL * dt;
  float dw_max = MAX_ANG_ACCEL * dt;
  bool peel_away = (wall_sensor_side != 0) && ((wall_sensor_side > 0) ? (w_t < w_cmd) : (w_t > w_cmd));
  if ((side_graze_until_ms > 0 && ms_before(now_ms, side_graze_until_ms)) ||
      (motion_profile == PROFILE_EDGE && peel_away && prev_edge_gap_m >= 0.0f && prev_edge_gap_m < 0.011f)) {
    dw_max = (side_graze_until_ms > 0 && ms_before(now_ms, side_graze_until_ms)) ? (1.25f * dt) : (1.15f * dt);
  }
  v_cmd += clampf(v_t - v_cmd, -dv_max, dv_max);
  w_cmd += clampf(w_t - w_cmd, -dw_max, dw_max);
  if (v_cmd < -0.01f) {
    last_reverse_ms = now_ms;
  }

  if (ctrl_mode == MODE_IDLE && fabsf(v_cmd) < 0.015f && fabsf(w_cmd) < 0.03f) {
    if (cliff_retract_hold_until_ms != 0 && !ms_before(now_ms, cliff_retract_hold_until_ms)) {
      cliff_retract_hold_until_ms = 0;
      if (cliff_post_retract_verify) last_analog_ms = 0;
    }
    if (retract_hold_until_ms != 0) {
      if (ms_before(now_ms, retract_hold_until_ms)) return;
      retract_hold_until_ms = 0;
      if (!cliff_hold_active(now_ms)) cliff_retract_hold_until_ms = 0;
      wheels_moving = false;
      v_cmd = 0.0f;
      w_cmd = 0.0f;
      return;
    }
    if (wheels_moving) {
      stop_wheels_only(uart);
    } else {
      v_cmd = 0.0f;
      w_cmd = 0.0f;
    }
    return;
  }

  if (ctrl_mode == MODE_DOCK_BACK && dock_seat_stage == 2) {
    v_cmd = 0.0f;
    w_cmd = 0.0f;
    return;
  }

  float vL = v_cmd - 0.5f * w_cmd * wheel_base_m;
  float vR = v_cmd + 0.5f * w_cmd * wheel_base_m;
  float max_wheel = fmaxf(fabsf(vL), fabsf(vR));
  int spd = (int) lroundf(max_wheel * 1000.0f);
  if (spd < 1) spd = 1;
  if (ctrl_mode == MODE_ROTATE && spd < 16) spd = 16;
  if (spd < 18 && ctrl_mode != MODE_DOCK_BACK && ctrl_mode != MODE_ROTATE) spd = 18;
  if (ctrl_mode == MODE_DOCK_BACK && spd < 15) spd = 15;
  if (spd > 350) spd = 350;

  int dL = (int) lroundf(vL * horizon_s * 1000.0f);
  int dR = (int) lroundf(vR * horizon_s * 1000.0f);
  if (rot_rem_yaw > 0.0f) {
    int max_arc = (int) lroundf(0.5f * rot_rem_yaw * wheel_base_m * 1000.0f);
    if (max_arc < 2) max_arc = 2;
    if (abs(dL) > max_arc) dL = (dL >= 0) ? max_arc : -max_arc;
    if (abs(dR) > max_arc) dR = (dR >= 0) ? max_arc : -max_arc;
    if (dL == 0 && fabsf(vL) > 0.005f) dL = (vL > 0.0f) ? 2 : -2;
    if (dR == 0 && fabsf(vR) > 0.005f) dR = (vR > 0.0f) ? 2 : -2;
  } else {
    int min_mm = (ctrl_mode == MODE_DOCK_BACK) ? 2 : 4;
    if (dL == 0 && fabsf(vL) > 0.005f) dL = (vL > 0.0f) ? min_mm : -min_mm;
    if (dR == 0 && fabsf(vR) > 0.005f) dR = (vR > 0.0f) ? min_mm : -min_mm;
  }

  if (dL == 0 && dR == 0) {
    if (wheels_moving) stop_wheels_only(uart);
    return;
  }

  char cmd[80];
  snprintf(cmd, sizeof(cmd), "SetMotor LWheelDist %d RWheelDist %d Speed %d", dL, dR, spd);
  write_uart_line(uart, cmd);
  wait_state = WAIT_SETMOTOR;
  wait_sent_ms = now_ms;
  wheels_moving = true;
  motors_active = true;
}

inline bool reject_if_cliff_hold() {
  if (!cliff_hold_active(esphome::millis())) return false;
  emit_frame("#E CLIFF_HOLD\x1A");
  return true;
}

inline bool reject_if_uart_fault() {
  if (!uart_recovering && !uart_dead) return false;
  emit_frame("#E BLOCKED uart_fault\x1A");
  return true;
}

inline bool reject_if_wheel_drop() {
  if (!wheel_drops && !raw_wheel_drop) return false;
  emit_frame(wheel_drops ? "#E BLOCKED wheel_drop\x1A" : "#E BLOCKED wheel_drop_transient\x1A");
  return true;
}

inline void clear_motion_targets_only() {
  vel_target_v = 0.0f; vel_target_w = 0.0f;
  v_cmd = 0.0f; w_cmd = 0.0f;
  ctrl_mode = MODE_IDLE; path_len = 0; path_idx = 0;
  pending_motor_update = false;
}

inline void halt_motion_to_idle(esphome::uart::UARTComponent *uart) {
  clear_motion_targets_only();
  rotating_in_place = false; side_graze_until_ms = 0;
  move_allow_rear_touch = false; last_reverse_ms = 0;
  edge_hold_rem_m = 0.0f;
  dock_seat_stage = 0; dock_rock_start_ms = 0;
  rear_clear_until_ms = 0; rear_clear_recovery_cmd.clear();
  clear_aux_wheel_cmds();
  stop_wheels_only(uart);
}

inline void stop_clean_motors_for_dock(esphome::uart::UARTComponent *uart) {
  bool any_vac = (desired_vac_pct > 0) || ((raw_clean_motor_mask & RAW_CLEAN_VAC) != 0);
  bool any_brush = (desired_brush_rpm > 0) || ((raw_clean_motor_mask & RAW_CLEAN_BRUSH) != 0);
  bool any_side = (desired_side_brush_pct > 0) || ((raw_clean_motor_mask & RAW_CLEAN_SIDE) != 0);
  desired_vac_pct = 0; desired_brush_rpm = 0; desired_side_brush_pct = 0;
  vac_rearm_cnt = 0; brush_rearm_cnt = 0; side_brush_rearm_cnt = 0;
  if (!any_vac && !any_brush && !any_side) return;
  if (auto_mode || passive_mode) {
    clear_aux();
    disable_clean_motors_queue();
  } else {
    if (any_vac) stop_clean_motor(uart, RAW_CLEAN_VAC, "Vacuum", "SetMotor VacuumOff");
    if (any_brush) stop_clean_motor(uart, RAW_CLEAN_BRUSH, "Brush", "SetMotor BrushDisable", "SideBrush");
    if (any_side) stop_clean_motor(uart, RAW_CLEAN_SIDE, "SideBrush", "SetMotor SideBrushDisable");
  }
  if (any_vac) emit_frame("#E MOTOR_INTERLOCK vac\x1A");
  if (any_brush) emit_frame("#E MOTOR_INTERLOCK brush\x1A");
  if (any_side) emit_frame("#E MOTOR_INTERLOCK side_brush\x1A");
}

inline void flush_standalone_rejected_stops(esphome::uart::UARTComponent *uart, uint8_t off_mask, bool stop_wheels) {
  if (!uart) return;
  uint8_t injected = 0;
  if (stop_wheels && wheels_moving) { stop_wheels_only(uart); injected++; }
  if (off_mask & RAW_CLEAN_VAC) { write_uart_line(uart, "SetMotor VacuumOff"); injected++; }
  if (off_mask & RAW_CLEAN_BRUSH) { write_uart_line(uart, "SetMotor BrushDisable"); injected++; }
  if (off_mask & RAW_CLEAN_SIDE) { write_uart_line(uart, "SetMotor SideBrushDisable"); injected++; }
  if (!wheels_moving && raw_clean_motor_mask == 0) motors_active = false;
  if (injected > 0) {
    uint16_t tot = (uint16_t) standalone_suppress_replies + injected;
    standalone_suppress_replies = (tot > 16u) ? 16u : (uint8_t) tot;
    standalone_suppress_until_ms = nonzero_deadline(esphome::millis(), 1200u);
  }
}

inline void handle_client_line(esphome::uart::UARTComponent *uart, const std::string &raw_line) {
  std::string line = raw_line;
  while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) {
    line.pop_back();
  }
  if (line.empty()) return;

  if (line == "#KEEPALIVE") {
    last_motion_ms = esphome::millis();
    return;
  }
  if (line == "#PING") {
    last_motion_ms = esphome::millis();
    emit_frame("#PONG\x1A");
    return;
  }
  if (line == "#CAPS") {
    last_motion_ms = esphome::millis();
    char cb[128];
    int tap_ok = (NAV2_LDS_TAP_RX_PIN >= 0 && lds_tap_rx_pin >= 0) ? 1 : 0;
    snprintf(cb, sizeof(cb),
             "#CAPS gen=%d tap=%d accel=%d analog=%d wall=%d side_brush=%d roam=%d proto=3\x1A",
             bridge_gen, tap_ok, cap_accel ? 1 : 0, cap_analog ? 1 : 0,
             cap_wall_sensor ? 1 : 0, cap_side_brush ? 1 : 0,
             NAV2_WIFI_ROAM_ENABLED ? 1 : 0);
    emit_frame(cb);
    return;
  }
  if (line == "#ROAM_CHECK") {
    last_motion_ms = esphome::millis();
    wifi_roam_host_hint = true;
    wifi_roam_last_scan_ms = 0;
    emit_frame("#ACK ROAM_CHECK\x1A");
    return;
  }
  if (line == "#AUTO ON") {
    last_motion_ms = esphome::millis();
    if (needs_safe_stop(false, true)) {
      send_safe_stop(uart);
    }
    passive_mode = false;
    reset_auto_state();
    reset_cliff_debounce_state();
    reset_cliff_avoid_budget();
    auto_mode_start_ms = last_motion_ms;
    last_telem_ms = last_motion_ms;
    auto_mode = true;
    emit_frame("#ACK AUTO_ON\x1A");
    return;
  }
  if (line == "#AUTO OFF") {
    last_motion_ms = esphome::millis();
    send_safe_stop(uart);
    auto_mode = false;
    last_active_session_ms = 0;
    wifi_zombie_since_ms = 0;
    wifi_zombie_kicked = false;
    reset_auto_state();
    reset_cliff_debounce_state();
    reset_cliff_avoid_budget();
    emit_frame("#ACK AUTO_OFF\x1A");
    return;
  }
  if (line == "#PASSIVE ON") {
    last_motion_ms = esphome::millis();
    if (needs_safe_stop(true, false)) {
      send_safe_stop(uart);
    }
    auto_mode = false;
    motors_active = false;
    wheels_moving = false;
    reset_auto_state();
    auto_mode_start_ms = last_motion_ms;
    passive_mode = true;
    emit_frame("#ACK PASSIVE_ON\x1A");
    return;
  }
  if (line == "#PASSIVE OFF") {
    last_motion_ms = esphome::millis();
    if (needs_safe_stop(false, false)) {
      send_safe_stop(uart);
    }
    passive_mode = false;
    last_active_session_ms = 0;
    wifi_zombie_since_ms = 0;
    wifi_zombie_kicked = false;
    wait_state = WAIT_NONE;
    wait_interrupted_by_stop = false;
    clear_aux();
    if (uart) {
      if (pending_clean_off_mask & RAW_CLEAN_VAC) write_uart_line(uart, "SetMotor VacuumOff");
      if (pending_clean_off_mask & RAW_CLEAN_BRUSH) write_uart_line(uart, "SetMotor BrushDisable");
      if (pending_side_brush_disable || (pending_clean_off_mask & RAW_CLEAN_SIDE)) {
        write_uart_line(uart, "SetMotor SideBrushDisable");
      }
    }
    pending_side_brush_disable = false;
    pending_clean_off_mask = 0;
    pending_stop_wheels = false;
    emit_frame("#ACK PASSIVE_OFF\x1A");
    return;
  }
  if (line == "#LDS_ON") {
    last_motion_ms = esphome::millis();
    if (auto_mode || passive_mode) {
      queue_aux("SetLDSRotation On");
    } else {
      write_uart_line(uart, "SetLDSRotation On");
    }
    emit_frame("#ACK LDS_ON\x1A");
    return;
  }
  if (line == "#PROFILE TRANSIT") {
    motion_profile = PROFILE_TRANSIT;
    edge_hold_rem_m = 0.0f;
    last_motion_ms = esphome::millis();
    emit_frame("#ACK PROFILE TRANSIT\x1A");
    return;
  }
  if (line == "#PROFILE CLEAN") {
    motion_profile = PROFILE_CLEAN;
    edge_hold_rem_m = 0.0f;
    last_motion_ms = esphome::millis();
    emit_frame("#ACK PROFILE CLEAN\x1A");
    return;
  }
  if (line == "#PROFILE EDGE") {
    motion_profile = PROFILE_EDGE;
    prev_edge_gap_m = -1.0f;
    edge_psi_trim = 0.0f;
    edge_graze_cushion_m = 0.0f;
    edge_hold_rem_m = 0.0f;
    last_motion_ms = esphome::millis();
    emit_frame("#ACK PROFILE EDGE\x1A");
    return;
  }
  if (starts_with(line, "#EDGE_HOLD ")) {
    float d = 0.0f;
    if (sscanf(line.c_str() + 11, "%f", &d) == 1 && std::isfinite(d)) {
      edge_hold_rem_m = clampf(d, 0.0f, 2.0f);
      edge_hold_ox = odom_x;
      edge_hold_oy = odom_y;
      last_motion_ms = esphome::millis();
      emit_frame("#ACK EDGE_HOLD\x1A");
    }
    return;
  }
  if (starts_with(line, "#GEOM2 ")) {
    const char *p = line.c_str() + 7;
    while (*p) {
      while (*p == ' ' || *p == '\t') p++;
      if (!*p) break;
      const char *eq = strchr(p, '=');
      if (!eq) break;
      size_t klen = (size_t) (eq - p);
      char *endptr = nullptr;
      float v = strtof(eq + 1, &endptr);
      if (endptr == eq + 1) break;
      if (!std::isfinite(v)) {
        p = endptr;
        continue;
      }
      if (klen == 2 && memcmp(p, "wb", 2) == 0) wheel_base_m = clampf(v, 0.15f, 0.45f);
      else if (klen == 3 && memcmp(p, "dfx", 3) == 0) d_front_x = clampf(v, 0.08f, 0.60f);
      else if (klen == 3 && memcmp(p, "dhw", 3) == 0) d_half_w = clampf(v, 0.08f, 0.60f);
      else if (klen == 3 && memcmp(p, "drr", 3) == 0) d_rear_r = clampf(v, 0.08f, 0.60f);
      else if (klen == 2 && memcmp(p, "lx", 2) == 0) laser_x_offset = clampf(v, -0.50f, 0.50f);
      else if (klen == 2 && memcmp(p, "ly", 2) == 0) laser_y_offset = clampf(v, -0.30f, 0.30f);
      else if (klen == 7 && memcmp(p, "lds_lat", 7) == 0) lds_lat_offset_m = clampf(v, -0.20f, 0.20f);
      else if (klen == 5 && memcmp(p, "wall0", 5) == 0) wall_sensor_zero_mm = clampf(v, -40.0f, 120.0f);
      else if (klen == 2 && memcmp(p, "cw", 2) == 0) lds_is_cw = (v >= 0.5f);
      else if (klen == 8 && memcmp(p, "corner_r", 8) == 0) corner_r = clampf(v, 0.0f, 0.50f);
      else if (klen == 5 && memcmp(p, "shape", 5) == 0) {
        int sh = (int) lroundf(v);
        chassis_is_round = (sh == 1);
        chassis_is_rect = (sh == 2);
      }
      else if (klen == 9 && memcmp(p, "wall_side", 9) == 0) {
        wall_sensor_side = (v > 0.5f) ? 1 : (v < -0.5f ? -1 : 0);
        cap_wall_sensor = (wall_sensor_side != 0) && cap_analog;
      }
      else if (klen == 5 && memcmp(p, "max_v", 5) == 0) max_lin_vel_cfg = clampf(v, 0.05f, 1.00f);
      else if (klen == 7 && memcmp(p, "clean_v", 7) == 0) clean_max_lin_vel_cfg = clampf(v, 0.05f, 1.00f);
      else if (klen == 6 && memcmp(p, "edge_v", 6) == 0) edge_max_lin_vel_cfg = clampf(v, 0.03f, 0.50f);
      else if (klen == 5 && memcmp(p, "max_w", 5) == 0) max_ang_vel_cfg = clampf(v, 0.20f, 3.00f);
      else if (klen == 7 && memcmp(p, "lds_min", 7) == 0) lds_min_mm = (uint16_t) clampf(v, 50.0f, 1000.0f);
      else if (klen == 7 && memcmp(p, "lds_max", 7) == 0) lds_max_mm = (uint16_t) clampf(v, 1000.0f, 30000.0f);
      else if (klen == 7 && memcmp(p, "stop_mm", 7) == 0) stop_dist_mm = (int) clampf(v, 0.0f, 5.0f);
      else if (klen == 9 && memcmp(p, "vac_rearm", 9) == 0) vac_rearm_rpm = (int) clampf(v, 0.0f, 5000.0f);
      else if (klen == 11 && memcmp(p, "brush_rearm", 11) == 0) brush_rearm_rpm = (int) clampf(v, 0.0f, 2000.0f);
      else if (klen == 8 && memcmp(p, "cliff_mm", 8) == 0) cliff_thresh_mm = clampf(v, 30.0f, 300.0f);
      else if (klen == 10 && memcmp(p, "side_brush", 10) == 0) {
        bool sb_en = (v >= 0.5f);
        if (!sb_en) {
          desired_side_brush_pct = 0;
          side_brush_rearm_cnt = 0;
          clear_aux_side_brush_cmds();
          if (side_brush_needs_disable() && uart) {
            if (auto_mode || passive_mode) {
              pending_side_brush_disable = true;
            } else {
              write_uart_line(uart, "SetMotor SideBrushDisable");
              note_standalone_injected_stop(1);
            }
          }
          raw_clean_motor_mask &= (uint8_t) ~RAW_CLEAN_SIDE;
        } else {
          pending_side_brush_disable = false;
        }
        cap_side_brush = sb_en;
        side_brush_host_disabled = !sb_en;
      }
      else if (klen == 5 && p[0] == 'p' && p[1] >= '0' && p[1] <= '3' && p[2] == '_') {
        int slot = p[1] - '0';
        int deg = (v < 0.0f) ? -1 : (int) clampf(v, 0.0f, 359.0f);
        if (memcmp(p + 3, "lo", 2) == 0) pillar_blind_lo[slot] = deg;
        else if (memcmp(p + 3, "hi", 2) == 0) pillar_blind_hi[slot] = deg;
      }
      p = endptr;
    }
    if (lds_max_mm <= lds_min_mm) {
      lds_max_mm = (uint16_t) ((lds_min_mm + 500 <= 30000) ? (lds_min_mm + 500) : 30000);
    }
    emit_frame("#ACK GEOM2\x1A");
    return;
  }
  if (starts_with(line, "#GEOM ")) {
    float wb = 0.0f, dfx = 0.0f, dhw = 0.0f, drr = 0.0f, lx = 0.0f, wall0 = 0.0f;
    if (sscanf(line.c_str() + 6, "%f %f %f %f %f %f", &wb, &dfx, &dhw, &drr, &lx, &wall0) == 6 &&
        std::isfinite(wb) && std::isfinite(dfx) && std::isfinite(dhw) &&
        std::isfinite(drr) && std::isfinite(lx) && std::isfinite(wall0)) {
      wheel_base_m = clampf(wb, 0.15f, 0.45f);
      d_front_x = clampf(dfx, 0.08f, 0.60f);
      d_half_w = clampf(dhw, 0.08f, 0.60f);
      d_rear_r = clampf(drr, 0.08f, 0.60f);
      laser_x_offset = clampf(lx, -0.50f, 0.50f);
      wall_sensor_zero_mm = clampf(wall0, -40.0f, 120.0f);
      emit_frame("#ACK GEOM\x1A");
    } else {
      emit_frame("#ERR GEOM_ARGS\x1A");
    }
    return;
  }
  if (line == "#STOP_WHEELS") {
    last_motion_ms = esphome::millis();
    if (!cliff_retracting_now(last_motion_ms)) {
      stop_wheels_only(uart);
    }
    ctrl_mode = MODE_IDLE;
    side_graze_until_ms = 0;
    last_reverse_ms = 0;
    move_allow_rear_touch = false;
    edge_hold_rem_m = 0.0f;
    rotating_in_place = false;
    pending_motor_update = false;
    rear_clear_until_ms = 0; rear_clear_recovery_cmd.clear();
    clear_aux_wheel_cmds();
    lds_post_stop_scans = 0;
    lds_axis_prev_valid = false;
    lds_room_axis_valid = false;
    if (!lds_tap_active) { last_lds_ms = 0; last_lds_attempt_ms = 0; }
    emit_frame("#ACK STOP_WHEELS\x1A");
    return;
  }
  if (line == "#STOP") {
    last_motion_ms = esphome::millis();
    rear_clear_until_ms = 0; rear_clear_recovery_cmd.clear(); analog_refresh_pending = false; analog_refresh_until_ms = 0;
    reset_cliff_debounce_state();
    reset_cliff_avoid_budget();
    send_safe_stop(uart);
    emit_frame("#ACK STOP\x1A");
    return;
  }
  if (starts_with(line, "#TF ")) {
    float x = 0.0f, y = 0.0f, yaw = 0.0f;
    if (sscanf(line.c_str() + 4, "%f %f %f", &x, &y, &yaw) == 3 &&
        std::isfinite(x) && std::isfinite(y) && std::isfinite(yaw)) {
      tf_x = x;
      tf_y = y;
      tf_yaw = yaw;
      last_motion_ms = esphome::millis();
    }
    return;
  }
  if (starts_with(line, "#PATH ")) {
    if (reject_if_uart_fault()) return;
    if (reject_if_wheel_drop()) return;
    if (reject_if_cliff_hold()) return;
    if (reject_if_analog_refresh_pending()) return;
    if (is_docked_power()) { emit_frame("#E BLOCKED docked\x1A"); return; }
    const char *p = line.c_str() + 6;
    char *endptr = nullptr;
    int hy = (int) strtol(p, &endptr, 10);
    if (endptr == p) { halt_motion_to_idle(uart); emit_frame("#E BAD_PATH\x1A"); return; }
    p = endptr;
    float fy = strtof(p, &endptr);
    if (endptr == p || !std::isfinite(fy)) { halt_motion_to_idle(uart); emit_frame("#E BAD_PATH\x1A"); return; }
    p = endptr;
    int cnt = 0;
    Waypoint tmp[MAX_PATH];
    while (*p && cnt < MAX_PATH) {
      while (*p == ' ' || *p == '\t') p++;
      if (!*p) break;
      float wx = strtof(p, &endptr);
      if (endptr == p || *endptr != ',' || !std::isfinite(wx)) { halt_motion_to_idle(uart); emit_frame("#E BAD_PATH\x1A"); return; }
      p = endptr + 1;
      float wy = strtof(p, &endptr);
      if (endptr == p || !std::isfinite(wy)) { halt_motion_to_idle(uart); emit_frame("#E BAD_PATH\x1A"); return; }
      tmp[cnt].x = wx;
      tmp[cnt].y = wy;
      cnt++;
      p = endptr;
    }
    if (cnt > 0) {
      last_reverse_ms = 0;
      bool was_path = (ctrl_mode == MODE_PATH);
      memcpy(path, tmp, (size_t) cnt * sizeof(Waypoint));
      path_len = cnt;
      path_idx = 0;
      path_has_yaw = ((hy & 1) != 0);
      path_end_is_mid = ((hy & 2) != 0);
      path_final_yaw = fy;
      if (!was_path) {
        rotating_in_place = false;
        prev_edge_gap_m = -1.0f;
        edge_psi_trim = 0.0f;
        edge_graze_cushion_m = 0.0f;
      }
      ctrl_mode = MODE_PATH;
      side_graze_until_ms = 0;
      move_allow_rear_touch = false;
      pending_stop_wheels = false;
      rear_clear_until_ms = 0; rear_clear_recovery_cmd.clear();
      retract_hold_until_ms = 0;
      cliff_retract_hold_until_ms = 0;
      clear_aux_wheel_cmds();
      last_motion_ms = esphome::millis();
      motors_active = true;
      char ack[32];
      snprintf(ack, sizeof(ack), "#ACK PATH %d\x1A", cnt);
      emit_frame(ack);
    } else {
      halt_motion_to_idle(uart);
      emit_frame("#E BAD_PATH\x1A");
      ESP_LOGW(TAG, "Ignored empty #PATH: %s", line.c_str());
    }
    return;
  }
  if (starts_with(line, "#VEL ")) {
    float v = 0.0f, w = 0.0f;
    if (sscanf(line.c_str() + 5, "%f %f", &v, &w) == 2 &&
        std::isfinite(v) && std::isfinite(w)) {
      bool nz = (v != 0.0f || w != 0.0f);
      if (nz && reject_if_cliff_hold()) return;
      if (nz && reject_if_uart_fault()) return;
      if (nz && reject_if_wheel_drop()) return;
      if (nz && reject_if_analog_refresh_pending()) return;
      if (nz && is_docked_power()) { emit_frame("#E BLOCKED docked\x1A"); return; }
      uint32_t vel_now_ms = esphome::millis();
      if (!nz && (is_docked_power() || wheel_drops || raw_wheel_drop || cliff_hold_active(vel_now_ms))) {
        bool active_rec = !is_docked_power() && !wheel_drops && !raw_wheel_drop &&
                          ((rear_clear_until_ms > 0 && ms_before(vel_now_ms, rear_clear_until_ms)) ||
                           cliff_retracting_now(vel_now_ms));
        if (active_rec) clear_motion_targets_only();
        else halt_motion_to_idle(uart);
        return;
      }
      if (v >= 0.0f) last_reverse_ms = 0;
      vel_target_v = v;
      vel_target_w = w;
      last_vel_ms = esphome::millis();
      last_motion_ms = last_vel_ms;
      ctrl_mode = MODE_VEL;
      side_graze_until_ms = 0;
      move_allow_rear_touch = false;
      if (nz) pending_stop_wheels = false;
      rear_clear_until_ms = 0; rear_clear_recovery_cmd.clear();
      retract_hold_until_ms = 0;
      cliff_retract_hold_until_ms = 0;
      clear_aux_wheel_cmds();
      if (fabsf(v) > 0.005f || fabsf(w) > 0.02f) motors_active = true;
    }
    return;
  }
  if (starts_with(line, "#MOVE ")) {
    if (reject_if_uart_fault()) return;
    if (reject_if_wheel_drop()) return;
    if (reject_if_cliff_hold()) return;
    if (reject_if_analog_refresh_pending()) return;
    float dist_mm = 0.0f, spd_mms = 140.0f;
    int touch = 0;
    if (sscanf(line.c_str() + 6, "%f %f %d", &dist_mm, &spd_mms, &touch) >= 1 &&
        std::isfinite(dist_mm) && std::isfinite(spd_mms)) {
      if ((dist_mm <= 0.0f || dist_mm > 600.0f) && is_docked_power()) { emit_frame("#E BLOCKED docked\x1A"); return; }
      uint32_t now = esphome::millis();
      if (dist_mm >= 0.0f) last_reverse_ms = 0;
      move_start_ox = odom_x;
      move_start_oy = odom_y;
      move_hold_yaw = odom_th;
      move_allow_rear_touch = (touch != 0 && dist_mm < 0.0f);
      move_stall_ms = now;
      move_last_prog_m = 0.0f;
      move_target_m = fabsf(dist_mm) * 0.001f;
      move_dir = (dist_mm >= 0.0f) ? 1.0f : -1.0f;
      move_speed_mps = clampf(fabsf(spd_mms) * 0.001f, 0.05f, max_lin_vel_cfg);
      ctrl_mode = MODE_MOVE;
      side_graze_until_ms = 0;
      pending_stop_wheels = false;
      rear_clear_until_ms = 0; rear_clear_recovery_cmd.clear();
      retract_hold_until_ms = 0;
      cliff_retract_hold_until_ms = 0;
      clear_aux_wheel_cmds();
      last_motion_ms = now;
      motors_active = true;
    }
    return;
  }
  if (starts_with(line, "#ROTATE_REL ")) {
    if (reject_if_uart_fault()) return;
    if (reject_if_wheel_drop()) return;
    if (reject_if_cliff_hold()) return;
    if (reject_if_analog_refresh_pending()) return;
    if (is_docked_power()) { emit_frame("#E BLOCKED docked\x1A"); return; }
    float dyaw = 0.0f;
    if (sscanf(line.c_str() + 12, "%f", &dyaw) == 1 && std::isfinite(dyaw)) {
      uint32_t now = esphome::millis();
      last_reverse_ms = 0;
      rotate_is_rel = true;
      rotate_target_yaw = wrap_angle(odom_th + dyaw);
      rot_stall_ms = now;
      rot_last_th = odom_th;
      rot_backed_m = 0.0f;
      rot_back_ox = odom_x;
      rot_back_oy = odom_y;
      ctrl_mode = MODE_ROTATE;
      side_graze_until_ms = 0;
      move_allow_rear_touch = false;
      pending_stop_wheels = false;
      rear_clear_until_ms = 0; rear_clear_recovery_cmd.clear();
      retract_hold_until_ms = 0;
      cliff_retract_hold_until_ms = 0;
      clear_aux_wheel_cmds();
      last_motion_ms = now;
      motors_active = true;
    }
    return;
  }
  if (starts_with(line, "#ROTATE ")) {
    if (reject_if_uart_fault()) return;
    if (reject_if_wheel_drop()) return;
    if (reject_if_cliff_hold()) return;
    if (reject_if_analog_refresh_pending()) return;
    if (is_docked_power()) { emit_frame("#E BLOCKED docked\x1A"); return; }
    float yaw = 0.0f;
    if (sscanf(line.c_str() + 8, "%f", &yaw) == 1 && std::isfinite(yaw)) {
      uint32_t now = esphome::millis();
      last_reverse_ms = 0;
      rotate_is_rel = false;
      rotate_target_yaw = wrap_angle(yaw);
      rot_stall_ms = now;
      rot_last_th = odom_th;
      rot_backed_m = 0.0f;
      rot_back_ox = odom_x;
      rot_back_oy = odom_y;
      ctrl_mode = MODE_ROTATE;
      side_graze_until_ms = 0;
      move_allow_rear_touch = false;
      pending_stop_wheels = false;
      rear_clear_until_ms = 0; rear_clear_recovery_cmd.clear();
      retract_hold_until_ms = 0;
      cliff_retract_hold_until_ms = 0;
      clear_aux_wheel_cmds();
      last_motion_ms = now;
      motors_active = true;
    }
    return;
  }
  if (starts_with(line, "#DOCK_BACK ")) {
    if (reject_if_uart_fault()) return;
    if (reject_if_cliff_hold()) return;
    if (reject_if_analog_refresh_pending()) return;
    stop_clean_motors_for_dock(uart);
    if (reject_if_wheel_drop()) return;
    if (last_bump_mask != 0) {
      halt_motion_to_idle(uart);
      emit_bumper_event(last_bump_mask);
      emit_frame("#E DOCK_MISS\x1A");
      return;
    }
    if (is_docked_power()) {
      ctrl_mode = MODE_IDLE;
      dock_seat_stage = 0;
      dock_rock_start_ms = 0;
      if (auto_mode || passive_mode) {
        pending_stop_wheels = true;
        clear_aux_wheel_cmds();
      } else if (wheels_moving || v_cmd != 0.0f || w_cmd != 0.0f) {
        stop_wheels_only(uart);
      }
      motors_active = false;
      emit_telemetry();
      emit_frame("#E DOCKED\x1A");
      return;
    }
    float max_mm = 650.0f, spd_mms = 25.0f, wig_mm = -1.0f;
    int parsed = sscanf(line.c_str() + 11, "%f %f %f", &max_mm, &spd_mms, &wig_mm);
    if (parsed >= 1 && std::isfinite(max_mm) && std::isfinite(spd_mms) && std::isfinite(wig_mm)) {
      uint32_t now = esphome::millis();
      dock_start_ox = odom_x;
      dock_start_oy = odom_y;
      dock_hold_yaw = odom_th;
      dock_max_m = clampf(fabsf(max_mm) * 0.001f, 0.10f, 1.50f);
      dock_init_max_m = dock_max_m;
      dock_speed_mps = clampf(fabsf(spd_mms) * 0.001f, 0.015f, 0.035f);
      if (parsed < 3 || wig_mm < 0.0f) {
        float def_mm = fabsf(max_mm) - 100.0f;
        wig_mm = (def_mm > 0.0f) ? def_mm : 0.0f;
      }
      dock_wiggle_start_m = clampf(wig_mm * 0.001f, 0.0f, dock_max_m);
      dock_in_wiggle = (dock_wiggle_start_m <= 0.01f);
      dock_wiggle_phase_ms = now;
      dock_wiggle_start_ms = now;
      dock_stall_ms = now;
      dock_last_progress_m = 0.0f;
      dock_pwr_confirm = 0;
      dock_seat_stage = 0;
      dock_seat_until_ms = 0;
      dock_rock_start_ms = 0;
      ctrl_mode = MODE_DOCK_BACK;
      side_graze_until_ms = 0;
      move_allow_rear_touch = false;
      pending_stop_wheels = false;
      rear_clear_until_ms = 0; rear_clear_recovery_cmd.clear();
      retract_hold_until_ms = 0;
      cliff_retract_hold_until_ms = 0;
      clear_aux_wheel_cmds();
      last_analog_ms = 0;
      fast_cycles_since_analog = 0;
      last_chg_ms = 0;
      last_motion_ms = now;
      motors_active = true;
    }
    return;
  }
  if (starts_with(line, "#DOCK_STEER ")) {
    if (reject_if_uart_fault()) return;
    if (reject_if_wheel_drop()) return;
    if (reject_if_cliff_hold()) return;
    if (reject_if_analog_refresh_pending()) return;
    if (last_bump_mask != 0) {
      bool was_dock = (ctrl_mode == MODE_DOCK_BACK);
      if (was_dock) halt_motion_to_idle(uart);
      emit_bumper_event(last_bump_mask);
      if (was_dock) emit_frame("#E DOCK_MISS\x1A");
      return;
    }
    if (ctrl_mode == MODE_DOCK_BACK && dock_seat_stage == 0) {
      float dyaw = 0.0f, spd_mms = -1.0f, rem_mm = -1.0f;
      int parsed = sscanf(line.c_str() + 12, "%f %f %f", &dyaw, &spd_mms, &rem_mm);
      if (parsed >= 1 && std::isfinite(dyaw) && std::isfinite(spd_mms) && std::isfinite(rem_mm)) {
        dock_hold_yaw = wrap_angle(odom_th + clampf(dyaw, -0.45f, 0.45f));
        if (parsed >= 2 && spd_mms >= 10.0f) {
          dock_speed_mps = clampf(spd_mms * 0.001f, 0.015f, 0.035f);
        }
        if (parsed >= 3 && rem_mm >= 20.0f) {
          float backed = hypotf(odom_x - dock_start_ox, odom_y - dock_start_oy);
          float hard_cap = fminf(dock_init_max_m + 0.12f, 1.50f);
          dock_max_m = clampf(backed + rem_mm * 0.001f, fminf(backed + 0.06f, hard_cap), hard_cap);
          if (!dock_in_wiggle && backed < dock_wiggle_start_m) {
            dock_wiggle_start_m = clampf(backed + fmaxf(0.0f, rem_mm * 0.001f - 0.085f), 0.0f, dock_max_m);
          }
        }
        last_motion_ms = esphome::millis();
      }
    }
    return;
  }
  if (starts_with(line, "#VAC ")) {
    int pct = atoi(line.c_str() + 5);
    last_motion_ms = esphome::millis();
    if (pct <= 0) {
      clean_motor_rearm_ms = last_motion_ms;
      vac_rearm_cnt = 0;
      desired_vac_pct = 0;
      stop_clean_motor(uart, RAW_CLEAN_VAC, "Vacuum", "SetMotor VacuumOff");
    } else if (wheel_drops || raw_wheel_drop || is_docked_power() || ctrl_mode == MODE_DOCK_BACK || uart_recovering || uart_dead) {
      bool was_on = (raw_clean_motor_mask & RAW_CLEAN_VAC) || desired_vac_pct > 0;
      desired_vac_pct = 0;
      vac_rearm_cnt = 0;
      if (was_on) stop_clean_motor(uart, RAW_CLEAN_VAC, "Vacuum", "SetMotor VacuumOff");
      emit_frame("#E MOTOR_INTERLOCK vac\x1A");
    } else {
      if (reject_if_cliff_hold()) { emit_frame("#E MOTOR_INTERLOCK vac\x1A"); return; }
      if (pct > 100) pct = 100;
      char cmd[48];
      snprintf(cmd, sizeof(cmd), "SetMotor VacuumOn VacuumSpeed %d", pct);
      if (auto_mode || passive_mode) {
        if (aux_free_slots() < 1) {
          if (!((raw_clean_motor_mask & RAW_CLEAN_VAC) || desired_vac_pct > 0)) emit_frame("#E MOTOR_INTERLOCK vac\x1A");
          emit_frame("#E AUX_FULL\x1A"); return;
        }
        queue_aux(cmd);
        raw_clean_motor_mask |= RAW_CLEAN_VAC;
      } else if (uart) {
        write_uart_line(uart, cmd);
        raw_clean_motor_mask |= RAW_CLEAN_VAC;
      }
      clean_motor_rearm_ms = last_motion_ms;
      vac_rearm_cnt = 0;
      desired_vac_pct = pct;
      pending_clean_off_mask &= (uint8_t) ~RAW_CLEAN_VAC;
      motors_active = true;
    }
    return;
  }
  if (starts_with(line, "#BRUSH ")) {
    int rpm = atoi(line.c_str() + 7);
    last_motion_ms = esphome::millis();
    if (rpm <= 0) {
      clean_motor_rearm_ms = last_motion_ms;
      brush_rearm_cnt = 0;
      desired_brush_rpm = 0;
      stop_clean_motor(uart, RAW_CLEAN_BRUSH, "Brush", "SetMotor BrushDisable", "SideBrush");
    } else if (wheel_drops || raw_wheel_drop || is_docked_power() || ctrl_mode == MODE_DOCK_BACK || uart_recovering || uart_dead) {
      bool was_on = (raw_clean_motor_mask & RAW_CLEAN_BRUSH) || desired_brush_rpm > 0;
      desired_brush_rpm = 0;
      brush_rearm_cnt = 0;
      if (was_on) stop_clean_motor(uart, RAW_CLEAN_BRUSH, "Brush", "SetMotor BrushDisable", "SideBrush");
      emit_frame("#E MOTOR_INTERLOCK brush\x1A");
    } else {
      if (reject_if_cliff_hold()) { emit_frame("#E MOTOR_INTERLOCK brush\x1A"); return; }
      if (rpm < 100) rpm = 100;
      if (rpm > 3000) rpm = 3000;
      char cmd[48];
      snprintf(cmd, sizeof(cmd), "SetMotor Brush RPM %d", rpm);
      if (auto_mode || passive_mode) {
        if (aux_free_slots() < 2) {
          if (!((raw_clean_motor_mask & RAW_CLEAN_BRUSH) || desired_brush_rpm > 0)) emit_frame("#E MOTOR_INTERLOCK brush\x1A");
          emit_frame("#E AUX_FULL\x1A"); return;
        }
        queue_aux("SetMotor BrushEnable");
        queue_aux(cmd);
        raw_clean_motor_mask |= RAW_CLEAN_BRUSH;
      } else if (uart) {
        write_uart_line(uart, "SetMotor BrushEnable");
        write_uart_line(uart, cmd);
        raw_clean_motor_mask |= RAW_CLEAN_BRUSH;
      }
      clean_motor_rearm_ms = last_motion_ms;
      brush_rearm_cnt = 0;
      desired_brush_rpm = rpm;
      pending_clean_off_mask &= (uint8_t) ~RAW_CLEAN_BRUSH;
      motors_active = true;
    }
    return;
  }
  if (starts_with(line, "#SIDE_BRUSH ")) {
    int pct = atoi(line.c_str() + 12);
    last_motion_ms = esphome::millis();
    if (pct <= 0) {
      clean_motor_rearm_ms = last_motion_ms;
      side_brush_rearm_cnt = 0;
      desired_side_brush_pct = 0;
      stop_clean_motor(uart, RAW_CLEAN_SIDE, "SideBrush", "SetMotor SideBrushDisable");
    } else if (wheel_drops || raw_wheel_drop || is_docked_power() || ctrl_mode == MODE_DOCK_BACK || uart_recovering || uart_dead) {
      bool was_on = (raw_clean_motor_mask & RAW_CLEAN_SIDE) || desired_side_brush_pct > 0 || side_brush_needs_disable();
      desired_side_brush_pct = 0;
      side_brush_rearm_cnt = 0;
      if (was_on) stop_clean_motor(uart, RAW_CLEAN_SIDE, "SideBrush", "SetMotor SideBrushDisable");
      emit_frame("#E MOTOR_INTERLOCK side_brush\x1A");
      return;
    } else {
      if (reject_if_cliff_hold()) { emit_frame("#E MOTOR_INTERLOCK side_brush\x1A"); return; }
      if (!cap_side_brush) {
        emit_frame("#E CAP_DISABLED side_brush\x1A");
        return;
      }
      if (pct > 100) pct = 100;
      char cmd[48];
      snprintf(cmd, sizeof(cmd), "SetMotor SideBrushPower %d", pct);
      if (auto_mode || passive_mode) {
        if (aux_free_slots() < 2) {
          if (!((raw_clean_motor_mask & RAW_CLEAN_SIDE) || desired_side_brush_pct > 0)) emit_frame("#E MOTOR_INTERLOCK side_brush\x1A");
          emit_frame("#E AUX_FULL\x1A"); return;
        }
        queue_aux("SetMotor SideBrushEnable");
        queue_aux(cmd);
        raw_clean_motor_mask |= RAW_CLEAN_SIDE;
      } else if (uart) {
        write_uart_line(uart, "SetMotor SideBrushEnable");
        write_uart_line(uart, cmd);
        raw_clean_motor_mask |= RAW_CLEAN_SIDE;
      }
      clean_motor_rearm_ms = last_motion_ms;
      side_brush_rearm_cnt = 0;
      desired_side_brush_pct = pct;
      pending_clean_off_mask &= (uint8_t) ~RAW_CLEAN_SIDE;
      pending_side_brush_disable = false;
      motors_active = true;
    }
    emit_frame("#ACK SIDE_BRUSH\x1A");
    return;
  }
  if (line == "#CLEAR_ERR") {
    last_motion_ms = esphome::millis();
    const char *cmd = (bridge_gen == 2) ? "GetErr clear" : "SetUIError clearall";
    if (auto_mode || passive_mode) {
      if (!queue_aux(cmd)) { emit_frame("#E AUX_FULL\x1A"); return; }
    } else if (uart) {
      write_uart_line(uart, cmd);
    }
    emit_frame("#ACK CLEAR_ERR\x1A");
    return;
  }
  if (line == "#UART_RECOVER") {
    emit_frame("#ACK UART_RECOVER\x1A");
    trigger_uart_recovery(uart, "host_req");
    return;
  }
  if (line == "#LDS_TAP_RESET") {
    reset_lds_tap_stats();
    emit_frame("#ACK LDS_TAP_RESET\x1A");
    return;
  }
  if (line == "#LDS_TAP") {
    char hex_buf[sizeof(lds_tap_sample) * 2 + 1];
    size_t slen = lds_tap_sample_len;
    if (slen > sizeof(lds_tap_sample)) slen = sizeof(lds_tap_sample);
    for (size_t i = 0; i < slen; ++i) {
      snprintf(hex_buf + i * 2, 3, "%02X", (unsigned) lds_tap_sample[i]);
    }
    hex_buf[slen * 2] = '\0';
    uint32_t age_ms = lds_tap_rx_bytes ? (esphome::millis() - lds_tap_last_byte_ms) : 0;
    int port_i = lds_tap_port_open() ? (int) lds_tap_port : -1;
    char msg[280];
    snprintf(msg, sizeof(msg),
             "#E LDS_TAP port=%d err=%d bytes=%lu ok=%lu bad=%lu scans=%lu rpm=%.2f valid=%u age=%lu hex=%s\x1A",
             port_i, lds_tap_init_err,
             (unsigned long) lds_tap_rx_bytes,
             (unsigned long) lds_tap_pkts_ok,
             (unsigned long) lds_tap_pkts_bad_chk,
             (unsigned long) lds_tap_scans_ok,
             lds_tap_rpm,
             (unsigned) lds_tap_scan_valid_cnt,
             (unsigned long) age_ms,
             slen > 0 ? hex_buf : "-");
    emit_frame(msg);
    return;
  }
  if (line == "#LDS_TAP_SCAN") {
    std::string out;
    out.reserve(2048);
    char hdr[32];
    int hlen = snprintf(hdr, sizeof(hdr), "#T %u|", (unsigned) lds_tap_scan_valid_cnt);
    if (hlen > 0) out.append(hdr, (size_t) hlen);
    bool first = true;
    for (int deg = 0; deg < 360; ++deg) {
      uint16_t d = lds_tap_scan_dist_mm[deg];
      if (d >= lds_min_mm && d <= lds_max_mm) {
        char pt[16];
        int plen = snprintf(pt, sizeof(pt), "%s%d:%u", first ? "" : ",", deg, (unsigned) d);
        if (plen > 0) {
          out.append(pt, (size_t) plen);
          first = false;
        }
      }
    }
    out.push_back('\x1A');
    emit_frame(out);
    return;
  }
  if (line[0] == '#') {
    return;
  }

  if (is_testmode_off_cmd(line)) {
    if (needs_safe_stop(false, false)) send_safe_stop(uart);
    auto_mode = false;
    passive_mode = false;
    wait_state = WAIT_NONE;
    wait_interrupted_by_stop = false;
    ctrl_mode = MODE_IDLE;
    v_cmd = 0.0f;
    w_cmd = 0.0f;
    edge_hold_rem_m = 0.0f;
    rotating_in_place = false;
    move_allow_rear_touch = false;
    pending_motor_update = false;
    pending_stop_wheels = false;
    motors_active = false;
    wheels_moving = false;
    pending_side_brush_disable = false;
    pending_clean_off_mask = 0;
    raw_clean_motor_mask = 0;
    desired_vac_pct = 0;
    desired_brush_rpm = 0;
    desired_side_brush_pct = 0;
    vac_rearm_cnt = 0;
    brush_rearm_cnt = 0;
    side_brush_rearm_cnt = 0;
    rear_clear_until_ms = 0; rear_clear_recovery_cmd.clear(); analog_refresh_pending = false; analog_refresh_until_ms = 0;
    clear_aux();
    write_uart_line(uart, line);
    return;
  } else if (istarts_with_word(line, "setmotor")) {
    bool managed_mode = (auto_mode || passive_mode);
    bool has_wheel_cmd = has_any_wheel_cmd(line);
    bool has_wheel_ctrl = has_wheel_cmd || has_wheel_power_cmd(line);
    bool wheel_nz = is_nonzero_wheel_cmd(line);
    bool wheel_act = aux_has_wheel_activate(line);
    uint8_t final_on_mask = 0, final_off_mask = 0;
    analyze_raw_clean_motor_cmd(line, final_on_mask, final_off_mask);
    bool activates = wheel_nz || wheel_act || (final_on_mask != 0);
    if (final_off_mask & RAW_CLEAN_VAC) { desired_vac_pct = 0; vac_rearm_cnt = 0; clear_aux_matching("Vacuum"); }
    if (final_off_mask & RAW_CLEAN_BRUSH) { desired_brush_rpm = 0; brush_rearm_cnt = 0; clear_aux_matching("Brush", "SideBrush"); }
    if (final_off_mask & RAW_CLEAN_SIDE) { desired_side_brush_pct = 0; side_brush_rearm_cnt = 0; clear_aux_matching("SideBrush"); }
    raw_clean_motor_mask &= (uint8_t) ~final_off_mask;
    if (managed_mode && final_off_mask != 0) {
      pending_clean_off_mask |= final_off_mask;
    }
    bool managed_wheel_stop = managed_mode && has_wheel_ctrl && !wheel_nz && !wheel_act;
    uint32_t now_sm = esphome::millis();
    bool cliff_retr = cliff_retracting_now(now_sm);
    if (activates && reject_if_cliff_hold()) {
      if (!managed_mode) flush_standalone_rejected_stops(uart, final_off_mask, has_wheel_ctrl && !wheel_nz && !wheel_act && !cliff_retr);
      if (managed_wheel_stop && !cliff_retr) {
        rear_clear_until_ms = 0; rear_clear_recovery_cmd.clear();
        clear_aux_wheel_cmds();
        if (auto_mode) reset_auto_motion_for_raw_wheels();
        pending_stop_wheels = true;
      }
      return;
    }
    if (((final_on_mask & RAW_CLEAN_SIDE) != 0) && !cap_side_brush) {
      if (!managed_mode) flush_standalone_rejected_stops(uart, final_off_mask, has_wheel_ctrl && !wheel_nz && !wheel_act && !cliff_retr);
      if (managed_wheel_stop && !cliff_retr) {
        rear_clear_until_ms = 0; rear_clear_recovery_cmd.clear();
        clear_aux_wheel_cmds();
        if (auto_mode) reset_auto_motion_for_raw_wheels();
        pending_stop_wheels = true;
      }
      emit_frame("#E CAP_DISABLED side_brush\x1A");
      return;
    }
    if (activates && (wheel_drops || raw_wheel_drop || is_docked_power() || uart_recovering || uart_dead || (managed_mode && final_on_mask != 0 && ctrl_mode == MODE_DOCK_BACK))) {
      if (!managed_mode) flush_standalone_rejected_stops(uart, final_off_mask, has_wheel_ctrl && !wheel_nz && !wheel_act && !cliff_retr);
      if (managed_wheel_stop && !cliff_retr) {
        rear_clear_until_ms = 0; rear_clear_recovery_cmd.clear();
        clear_aux_wheel_cmds();
        if (auto_mode) reset_auto_motion_for_raw_wheels();
        pending_stop_wheels = true;
      }
      emit_frame("#E MOTOR_INTERLOCK raw\x1A");
      return;
    }
    if (managed_mode && wheel_act && reject_if_analog_refresh_pending()) return;
    bool no_desired_clean = (desired_vac_pct == 0 && desired_brush_rpm == 0 && desired_side_brush_pct == 0);
    bool is_wheel_stop = has_wheel_ctrl && !wheel_nz && !activates;
    if (managed_mode) {
      if (wheel_act && aux_free_slots() < 1) {
        emit_frame("#E AUX_FULL\x1A");
        return;
      }
      if (is_wheel_stop && cliff_retr) {
        rear_clear_until_ms = 0; rear_clear_recovery_cmd.clear();
        clear_aux_wheel_cmds();
        if (auto_mode) reset_auto_motion_for_raw_wheels();
        return;
      }
      if (has_wheel_ctrl) {
        rear_clear_until_ms = 0; rear_clear_recovery_cmd.clear();
        retract_hold_until_ms = 0;
        if (!cliff_hold_active(now_sm)) cliff_retract_hold_until_ms = 0;
        clear_aux_wheel_cmds();
        if (auto_mode) reset_auto_motion_for_raw_wheels();
      }
      if (!has_wheel_ctrl && !activates && final_off_mask != 0) {
        if (!wheels_moving && !pending_stop_wheels && raw_clean_motor_mask == 0 && no_desired_clean) motors_active = false;
        return;
      }
      if (is_wheel_stop) {
        if (!queue_aux(line)) pending_stop_wheels = true;
        return;
      }
      if (!queue_aux(line)) {
        if (has_wheel_ctrl && !wheel_nz && !wheel_act) pending_stop_wheels = true;
        emit_frame("#E AUX_FULL\x1A");
        return;
      }
      if (final_on_mask != 0) {
        raw_clean_motor_mask |= final_on_mask;
        pending_clean_off_mask &= (uint8_t) ~final_on_mask;
        if (final_on_mask & RAW_CLEAN_SIDE) pending_side_brush_disable = false;
      }
      if (activates) {
        motors_active = true;
        last_motion_ms = esphome::millis();
      }
      return;
    }
    if (is_wheel_stop && cliff_retr) {
      rear_clear_until_ms = 0; rear_clear_recovery_cmd.clear();
      clear_aux_wheel_cmds();
      return;
    }
    if (has_wheel_ctrl) {
      rear_clear_until_ms = 0; rear_clear_recovery_cmd.clear();
      retract_hold_until_ms = 0;
      if (!cliff_hold_active(now_sm)) cliff_retract_hold_until_ms = 0;
      clear_aux_wheel_cmds();
    }
    if (final_on_mask != 0) {
      raw_clean_motor_mask |= final_on_mask;
      pending_clean_off_mask &= (uint8_t) ~final_on_mask;
      if (final_on_mask & RAW_CLEAN_SIDE) pending_side_brush_disable = false;
    }
    if (has_wheel_ctrl && !wheel_nz && !wheel_act) {
      wheels_moving = false;
      if (!activates && raw_clean_motor_mask == 0 && no_desired_clean) motors_active = false;
    } else if (wheel_nz) {
      wheels_moving = true;
    }
    if (activates) {
      motors_active = true;
      last_motion_ms = esphome::millis();
    } else if (!wheels_moving && raw_clean_motor_mask == 0 && no_desired_clean) {
      motors_active = false;
    }
  }

  if (auto_mode || passive_mode) {
    if (!queue_aux(line)) emit_frame("#E AUX_FULL\x1A");
    return;
  }

  write_uart_line(uart, line);
}

inline bool pop_first_non_activating_aux(std::string &out_cmd) {
  bool wheel_held = false;
  uint8_t clean_held = 0;
  int idx = aux_head;
  while (idx != aux_tail) {
    const std::string &c = aux_queue[idx];
    if (aux_cmd_interlock_tag(c) == nullptr) {
      bool wheel_conflict = wheel_held && is_any_wheel_setmotor(c);
      bool clean_conflict = (raw_clean_off_mask_of(c) & clean_held) != 0;
      if (!wheel_conflict && !clean_conflict) {
        out_cmd = c;
        int cur = idx;
        int next_i = (cur + 1) % AUX_CAP;
        while (next_i != aux_tail) {
          aux_queue[cur] = aux_queue[next_i];
          cur = next_i;
          next_i = (cur + 1) % AUX_CAP;
        }
        aux_tail = (aux_tail - 1 + AUX_CAP) % AUX_CAP;
        return true;
      }
    } else {
      if (aux_has_wheel_activate(c)) wheel_held = true;
      clean_held |= aux_clean_activate_mask(c);
    }
    idx = (idx + 1) % AUX_CAP;
  }
  return false;
}

inline bool drain_aux_if_safe(esphome::uart::UARTComponent *uart, uint32_t now_ms) {
  if (!rear_clear_recovery_cmd.empty() &&
      (rear_clear_until_ms == 0 || !ms_before(now_ms, rear_clear_until_ms))) {
    evict_rear_clear_recovery_aux();
  }
  if (aux_head == aux_tail) return false;
  std::string cmd;
  const std::string &peek_cmd = aux_queue[aux_head];
  const char *tag = aux_cmd_interlock_tag(peek_cmd);
  if (tag != nullptr) {
    if (!(auto_digital_polled && auto_power_polled)) {
      if (!pop_first_non_activating_aux(cmd)) return false;
      apply_aux_dequeued_wheel_state(cmd, now_ms);
      write_uart_line(uart, cmd);
      wait_state = WAIT_AUX;
      wait_sent_ms = now_ms;
      return true;
    }
    bool bump_blocks_recovery =
        (last_bump_mask != 0 && (drop_clear_is_fwd || (last_bump_mask & 48) != 0));
    bool is_single_drop_recovery =
        (strcmp(tag, "wheels") == 0 && !rear_clear_recovery_cmd.empty() &&
         peek_cmd == rear_clear_recovery_cmd &&
         rear_clear_until_ms != 0 && ms_before(now_ms, rear_clear_until_ms) &&
         !wheel_drops && !is_docked_power() && !cliff_hold_active(now_ms) &&
         !bump_blocks_recovery);
    if (aux_has_wheel_activate(peek_cmd) && cap_analog &&
        (analog_refresh_pending || (is_single_drop_recovery && drop_clear_is_fwd && last_analog_ms == 0))) {
      if (!pop_first_non_activating_aux(cmd)) return false;
      apply_aux_dequeued_wheel_state(cmd, now_ms);
      write_uart_line(uart, cmd);
      wait_state = WAIT_AUX;
      wait_sent_ms = now_ms;
      return true;
    }
    if (wheel_drops || is_docked_power() || (raw_wheel_drop && !is_single_drop_recovery)) {
      cmd = aux_queue[aux_head];
      aux_head = (aux_head + 1) % AUX_CAP;
      clear_interlocked_cmd_state(cmd);
      return true;
    }
    if (is_single_drop_recovery) rear_clear_recovery_cmd.clear();
  }
  cmd = aux_queue[aux_head];
  aux_head = (aux_head + 1) % AUX_CAP;
  apply_aux_dequeued_wheel_state(cmd, now_ms);
  write_uart_line(uart, cmd);
  wait_state = WAIT_AUX;
  wait_sent_ms = now_ms;
  return true;
}

inline void run_auto_scheduler(esphome::uart::UARTComponent *uart) {
  if (!auto_mode || client_fd < 0) return;
  uint32_t now_ms = esphome::millis();
  if (analog_refresh_pending && analog_refresh_until_ms != 0 && ms_reached(now_ms, analog_refresh_until_ms)) {
    fail_closed_analog_refresh();
  }
  if (cliff_confirm_pending && cliff_confirm_until_ms != 0 && ms_reached(now_ms, cliff_confirm_until_ms)) {
    char s_ch = cliff_pending_side;
    float s_mm = cliff_pending_mm;
    reset_cliff_debounce_state();
    brake_and_retract(uart, stop_dist_mm, stop_dist_mm, (stop_dist_mm > 0) ? 20 : 0, true);
    disable_clean_motors_queue();
    emit_cliff_event("CLIFF", s_ch, s_mm, now_ms);
  }
  if (cliff_post_retract_verify && cliff_post_retract_until_ms != 0 && ms_reached(now_ms, cliff_post_retract_until_ms)) {
    char s_ch = cliff_pending_side;
    float s_mm = cliff_pending_mm;
    cliff_post_retract_verify = false;
    cliff_post_retract_until_ms = 0;
    disable_clean_motors_queue();
    emit_cliff_event("CLIFF", s_ch, s_mm, now_ms);
  }

  if (uart_dead) {
    if ((int32_t) (now_ms - uart_recover_next_ms) >= 0) {
      write_uart_line(uart, "\r\nGetMotors");
      wait_state = WAIT_MOTORS;
      wait_sent_ms = now_ms;
      uart_recover_next_ms = now_ms + 5000;
    }
    return;
  }

  if (uart_recovering) {
    if ((int32_t) (now_ms - uart_recover_next_ms) < 0) {
      return;
    }
    if (uart_recover_step == 0) {
      uart_recover_attempts++;
      if (uart_recover_attempts > 3) {
        ESP_LOGE(TAG, "UART recovery failed after 3 attempts -> marking UART dead");
        uart_recovering = false;
        uart_dead = true;
        send_safe_stop(uart);
        uart_recover_next_ms = now_ms + 5000;
        emit_frame("#E UART_DEAD\x1A");
        return;
      }
      if (uart) uart->write_str("\r\n");
      emit_frame("#E UART_RETRY\x1A");
      uart_recover_step = 1;
      uart_recover_next_ms = now_ms + 300;
      return;
    }
    if (uart_recover_step == 1) {
      write_uart_line(uart, "TestMode On");
      wait_state = WAIT_AUX;
      wait_sent_ms = now_ms;
      uart_recover_step = 2;
      uart_recover_next_ms = now_ms + 500;
      return;
    }
    if (uart_recover_step == 2) {
      write_uart_line(uart, "SetLDSRotation On");
      wait_state = WAIT_AUX;
      wait_sent_ms = now_ms;
      uart_recover_step = 3;
      uart_recover_next_ms = now_ms + 600;
      return;
    }
    if (uart_recover_step == 3) {
      write_uart_line(uart, "SetMotor LWheelEnable RWheelEnable");
      wait_state = WAIT_AUX;
      wait_sent_ms = now_ms;
      uart_recover_step = 4;
      uart_recover_next_ms = now_ms + 400;
      return;
    }
    if (uart_recover_step == 4) {
      write_uart_line(uart, "GetMotors");
      wait_state = WAIT_MOTORS;
      wait_sent_ms = now_ms;
      uart_recover_step = 5;
      uart_recover_next_ms = now_ms + 1200;
      return;
    }
    ESP_LOGW(TAG, "UART recovery attempt %d/3 timed out", uart_recover_attempts);
    wait_state = WAIT_NONE;
    uart_recover_step = 0;
    uart_recover_next_ms = now_ms + 600;
    return;
  }

  if (last_telem_ms > 0 && (now_ms - last_telem_ms > 4500)) {
    trigger_uart_recovery(uart, "telem_stalled");
    return;
  }

  if (wait_state != WAIT_NONE) {
    uint32_t tout = (wait_state == WAIT_LDS)
        ? LDS_CMD_TIMEOUT_MS
        : ((wait_state == WAIT_SETMOTOR) ? 1000 : FAST_CMD_TIMEOUT_MS);
    if (now_ms - wait_sent_ms > tout) {
      uart_consec_timeouts++;
      ESP_LOGW(TAG, "UART wait %d timed out (%u ms, consec=%d)", (int) wait_state, (unsigned) tout, uart_consec_timeouts);
      if (wait_state == WAIT_LDS) {
        last_lds_attempt_ms = now_ms;
        fast_cycles_since_lds = 0;
      } else if (wait_state == WAIT_ANALOG) {
        last_analog_ms = analog_refresh_pending ? 0 : now_ms;
        fast_cycles_since_analog = 0;
      } else if (wait_state == WAIT_ACCEL) {
        last_accel_ms = now_ms;
        fast_cycles_since_accel = 0;
      } else if (wait_state == WAIT_CHARGER && !auto_power_polled) {
        last_chg_ms = 0;
      }
      wait_state = WAIT_NONE;
      wait_interrupted_by_stop = false;
      if (uart_consec_timeouts >= 4) {
        trigger_uart_recovery(uart, "uart_timeout");
        return;
      }
    } else {
      return;
    }
  }

  if (pending_stop_wheels && !cliff_retracting_now(now_ms)) {
    pending_stop_wheels = false;
    write_wheel_stop(uart);
    clear_wheels_after_stop();
    wait_state = WAIT_SETMOTOR;
    wait_sent_ms = now_ms;
    return;
  }

  if (pending_clean_off_mask & RAW_CLEAN_VAC) {
    pending_clean_off_mask &= (uint8_t) ~RAW_CLEAN_VAC;
    write_uart_line(uart, "SetMotor VacuumOff");
    wait_state = WAIT_AUX;
    wait_sent_ms = now_ms;
    return;
  }
  if (pending_clean_off_mask & RAW_CLEAN_BRUSH) {
    pending_clean_off_mask &= (uint8_t) ~RAW_CLEAN_BRUSH;
    write_uart_line(uart, "SetMotor BrushDisable");
    wait_state = WAIT_AUX;
    wait_sent_ms = now_ms;
    return;
  }
  if (pending_side_brush_disable || (pending_clean_off_mask & RAW_CLEAN_SIDE)) {
    pending_side_brush_disable = false;
    pending_clean_off_mask &= (uint8_t) ~RAW_CLEAN_SIDE;
    write_uart_line(uart, "SetMotor SideBrushDisable");
    wait_state = WAIT_AUX;
    wait_sent_ms = now_ms;
    return;
  }

  if (drain_aux_if_safe(uart, now_ms)) {
    return;
  }

  if (pending_motor_update) {
    compute_and_send_motor(uart);
    if (wait_state != WAIT_NONE) return;
  }

  if (auto_digital_polled && auto_power_polled &&
      !wheel_drops && !raw_wheel_drop && !is_docked_power() && (now_ms - clean_motor_rearm_ms >= 500)) {
    if (desired_vac_pct > 0 && vac_rpm >= vac_rearm_rpm) vac_rearm_cnt = 0;
    if (desired_brush_rpm > 0 && brush_rpm >= brush_rearm_rpm) brush_rearm_cnt = 0;
    bool ma_normal = side_brush_ma_seen && side_brush_ma > 10 && side_brush_ma < SIDE_BRUSH_STALL_MA;
    bool ma_overcurrent = side_brush_ma_seen && side_brush_ma >= SIDE_BRUSH_STALL_MA;
    bool rpm_stalled = (side_brush_rpm_seen && side_brush_rpm < 100) ||
                       (side_brush_rpm_key_seen && side_brush_rpm < 100 && !ma_normal);
    bool side_brush_stalled = rpm_stalled || ma_overcurrent ||
                              (!side_brush_rpm_seen && side_brush_ma_seen && side_brush_ma <= 10);
    if (cap_side_brush && desired_side_brush_pct > 0 && !side_brush_stalled) side_brush_rearm_cnt = 0;

    if (desired_vac_pct > 0 && vac_rpm < vac_rearm_rpm) {
      if (vac_rearm_cnt >= CLEAN_MOTOR_MAX_REARMS) {
        clean_motor_rearm_ms = now_ms;
        desired_vac_pct = 0;
        vac_rearm_cnt = 0;
        raw_clean_motor_mask &= (uint8_t) ~RAW_CLEAN_VAC;
        queue_clean_motor_off(RAW_CLEAN_VAC, "Vacuum", "SetMotor VacuumOff");
        emit_frame("#E VAC_STALLED\x1A");
        return;
      }
      if (aux_free_slots() >= 1) {
        clean_motor_rearm_ms = now_ms;
        vac_rearm_cnt++;
        char vcmd[48];
        snprintf(vcmd, sizeof(vcmd), "SetMotor VacuumOn VacuumSpeed %d", desired_vac_pct);
        queue_aux(vcmd);
        return;
      }
    }
    if (desired_brush_rpm > 0 && brush_rpm < brush_rearm_rpm) {
      if (brush_rearm_cnt >= CLEAN_MOTOR_MAX_REARMS) {
        clean_motor_rearm_ms = now_ms;
        desired_brush_rpm = 0;
        brush_rearm_cnt = 0;
        raw_clean_motor_mask &= (uint8_t) ~RAW_CLEAN_BRUSH;
        queue_clean_motor_off(RAW_CLEAN_BRUSH, "Brush", "SetMotor BrushDisable", "SideBrush");
        emit_frame("#E BRUSH_STALLED\x1A");
        return;
      }
      if (aux_free_slots() >= 2) {
        clean_motor_rearm_ms = now_ms;
        brush_rearm_cnt++;
        char bcmd[48];
        snprintf(bcmd, sizeof(bcmd), "SetMotor Brush RPM %d", desired_brush_rpm);
        queue_aux("SetMotor BrushEnable");
        queue_aux(bcmd);
        return;
      }
    }
    if (cap_side_brush && desired_side_brush_pct > 0 && side_brush_stalled) {
      if (side_brush_rearm_cnt >= CLEAN_MOTOR_MAX_REARMS) {
        clean_motor_rearm_ms = now_ms;
        desired_side_brush_pct = 0;
        side_brush_rearm_cnt = 0;
        raw_clean_motor_mask &= (uint8_t) ~RAW_CLEAN_SIDE;
        queue_clean_motor_off(RAW_CLEAN_SIDE, "SideBrush", "SetMotor SideBrushDisable");
        emit_frame("#E SIDE_BRUSH_STALLED\x1A");
        return;
      }
      if (aux_free_slots() >= 2) {
        clean_motor_rearm_ms = now_ms;
        side_brush_rearm_cnt++;
        char scmd[48];
        snprintf(scmd, sizeof(scmd), "SetMotor SideBrushPower %d", desired_side_brush_pct);
        queue_aux("SetMotor SideBrushEnable");
        queue_aux(scmd);
        return;
      }
    }
  }

  if (pending_clean_off_mask & RAW_CLEAN_VAC) {
    pending_clean_off_mask &= (uint8_t) ~RAW_CLEAN_VAC;
    write_uart_line(uart, "SetMotor VacuumOff");
    wait_state = WAIT_AUX;
    wait_sent_ms = now_ms;
    return;
  }
  if (pending_clean_off_mask & RAW_CLEAN_BRUSH) {
    pending_clean_off_mask &= (uint8_t) ~RAW_CLEAN_BRUSH;
    write_uart_line(uart, "SetMotor BrushDisable");
    wait_state = WAIT_AUX;
    wait_sent_ms = now_ms;
    return;
  }
  if (pending_side_brush_disable || (pending_clean_off_mask & RAW_CLEAN_SIDE)) {
    pending_side_brush_disable = false;
    pending_clean_off_mask &= (uint8_t) ~RAW_CLEAN_SIDE;
    write_uart_line(uart, "SetMotor SideBrushDisable");
    wait_state = WAIT_AUX;
    wait_sent_ms = now_ms;
    return;
  }

  bool tap_healthy = lds_tap_active && (now_ms - lds_tap_last_good_scan_ms < 1500);
  bool tap_grace = (lds_tap_port_open() && lds_tap_rx_bytes > 0 &&
                    (now_ms - auto_mode_start_ms < 2500));

  bool is_moving = ((ctrl_mode != MODE_DOCK_BACK &&
                    (wheels_moving || (ctrl_mode != MODE_IDLE && fabsf(v_cmd) > 0.01f))) ||
                    (rear_clear_until_ms != 0 && ms_before(now_ms, rear_clear_until_ms)));
  bool edge_wall_close = (wall_sensor_side != 0) &&
                         (last_lds_wall_gap_mm < 0.0f || last_lds_wall_gap_mm < 35.0f ||
                          (wall_sensor_mm >= 0.0f && (wall_sensor_mm - wall_sensor_zero_mm) < 35.0f));
  uint32_t edge_analog_ms = tap_healthy ? (edge_wall_close ? 100u : 200u) : 150u;
  uint32_t analog_period = (ctrl_mode == MODE_DOCK_BACK)
      ? (tap_healthy ? 100 : ANALOG_DOCK_INTERVAL_MS)
      : ((motion_profile == PROFILE_EDGE)
             ? edge_analog_ms
             : (is_moving ? 150u : ANALOG_IDLE_INTERVAL_MS));
  int min_analog_cycles = (ctrl_mode == MODE_DOCK_BACK || motion_profile == PROFILE_EDGE || is_moving) ? 1 : 2;
  bool analog_due = cap_analog &&
                    ((last_analog_ms == 0 && (!analog_refresh_pending || fast_cycles_since_analog >= 1)) ||
                     (fast_cycles_since_analog >= min_analog_cycles && (now_ms - last_analog_ms >= analog_period)));
  if (analog_due) {
    last_analog_ms = now_ms;
    fast_cycles_since_analog = 0;
    write_uart_line(uart, "GetAnalogSensors");
    wait_state = WAIT_ANALOG;
    wait_sent_ms = now_ms;
    return;
  }

  bool tilt_nonzero = (fabsf(tilt_pitch_deg) > 0.0f || fabsf(tilt_roll_deg) > 0.0f);
  uint32_t accel_period = is_moving ? ACCEL_MOVING_INTERVAL_MS : 500u;
  bool accel_due = cap_accel && (is_moving || tilt_nonzero) &&
                   (last_accel_ms == 0 ||
                    (fast_cycles_since_accel >= 1 && (now_ms - last_accel_ms >= accel_period)));
  if (accel_due) {
    last_accel_ms = now_ms;
    fast_cycles_since_accel = 0;
    write_uart_line(uart, "GetAccel");
    wait_state = WAIT_ACCEL;
    wait_sent_ms = now_ms;
    return;
  }

  uint32_t chg_period = (ctrl_mode == MODE_DOCK_BACK) ? ANALOG_DOCK_INTERVAL_MS : CHARGER_IDLE_INTERVAL_MS;
  bool chg_due = (ctrl_mode != MODE_DOCK_BACK || !analog_seen) &&
                 (last_chg_ms == 0 || (now_ms - last_chg_ms >= chg_period));
  if (chg_due) {
    last_chg_ms = now_ms;
    write_uart_line(uart, "GetCharger");
    wait_state = WAIT_CHARGER;
    wait_sent_ms = now_ms;
    return;
  }

  // Only poll CLI GetLDSScan as a fallback when the direct GPIO21 UART1 tap is absent or stalled
  if (!tap_healthy && !tap_grace) {
    bool suppress_lds = (ctrl_mode == MODE_DOCK_BACK) || (ctrl_mode == MODE_ROTATE) || (ctrl_mode == MODE_MOVE && move_dir >= 0.0f);
    float d_goal_cur = 9.9f;
    const float t_front = turret_to_front_m();
    if (ctrl_mode == MODE_PATH && path_len > 0) {
      float mx = 0.0f, my = 0.0f, mth = 0.0f;
      get_map_pose(mx, my, mth);
      d_goal_cur = hypotf(path[path_len - 1].x - mx, path[path_len - 1].y - my);
      bool actively_turning = rotating_in_place || (fabsf(w_cmd) > 0.10f) || (fabsf(vth) > 0.14f);
      bool near_stop = (d_goal_cur < 0.35f) || (last_lds_ms > 0 && (now_ms - last_lds_ms < 4000) && lds_front_m < (t_front + 0.235f) && v_cmd <= 0.02f);
      bool starve_override = (last_lds_ms > 0 && (now_ms - last_lds_ms >= 4500) && !rotating_in_place && d_goal_cur > 0.25f);
      if (near_stop || (actively_turning && !starve_override)) {
        suppress_lds = true;
      }
    }
    bool contact_zone = (lds_front_m < (t_front + 0.155f) || (bumper_cooldown_ms > 0 && (now_ms - bumper_cooldown_ms) < 3500));
    uint32_t lds_cd = (motion_profile == PROFILE_EDGE) ? 1800 : ((motion_profile == PROFILE_CLEAN || contact_zone) ? 1700 : 2000);
    bool lds_due = (last_lds_attempt_ms == 0 && fast_cycles_since_lds >= 1) ||
                   (last_lds_attempt_ms != 0 && fast_cycles_since_lds >= 4 && (now_ms - last_lds_attempt_ms >= lds_cd));
    if (!suppress_lds && lds_due) {
      last_lds_attempt_ms = now_ms;
      write_uart_line(uart, "GetLDSScan");
      wait_state = WAIT_LDS;
      wait_sent_ms = now_ms;
      return;
    }
  }

  if (need_sensors) {
    need_sensors = false;
    write_uart_line(uart, "GetDigitalSensors");
    wait_state = WAIT_SENSORS;
    wait_sent_ms = now_ms;
    return;
  }

  need_sensors = true;
  write_uart_line(uart, "GetMotors");
  wait_state = WAIT_MOTORS;
  wait_sent_ms = now_ms;
}

inline void run_passive_scheduler(esphome::uart::UARTComponent *uart) {
  if (!passive_mode || client_fd < 0) return;
  uint32_t now_ms = esphome::millis();

  if (wait_state != WAIT_NONE) {
    uint32_t tout = (wait_state == WAIT_LDS) ? LDS_CMD_TIMEOUT_MS : FAST_CMD_TIMEOUT_MS;
    if (now_ms - wait_sent_ms > tout) {
      if (wait_state == WAIT_LDS) passive_last_lds_ms = now_ms;
      else if (wait_state == WAIT_MOTORS) passive_last_motors_ms = now_ms;
      else if (wait_state == WAIT_CHARGER) passive_last_chg_ms = now_ms;
      else if (wait_state == WAIT_SENSORS) passive_last_dig_ms = now_ms;
      wait_state = WAIT_NONE;
      wait_interrupted_by_stop = false;
    } else {
      return;
    }
  }

  if (pending_stop_wheels && !cliff_retracting_now(now_ms)) {
    pending_stop_wheels = false;
    write_wheel_stop(uart);
    clear_wheels_after_stop();
    wait_state = WAIT_SETMOTOR;
    wait_sent_ms = now_ms;
    return;
  }

  if (pending_clean_off_mask & RAW_CLEAN_VAC) {
    pending_clean_off_mask &= (uint8_t) ~RAW_CLEAN_VAC;
    write_uart_line(uart, "SetMotor VacuumOff");
    wait_state = WAIT_AUX;
    wait_sent_ms = now_ms;
    return;
  }
  if (pending_clean_off_mask & RAW_CLEAN_BRUSH) {
    pending_clean_off_mask &= (uint8_t) ~RAW_CLEAN_BRUSH;
    write_uart_line(uart, "SetMotor BrushDisable");
    wait_state = WAIT_AUX;
    wait_sent_ms = now_ms;
    return;
  }
  if (pending_side_brush_disable || (pending_clean_off_mask & RAW_CLEAN_SIDE)) {
    pending_side_brush_disable = false;
    pending_clean_off_mask &= (uint8_t) ~RAW_CLEAN_SIDE;
    write_uart_line(uart, "SetMotor SideBrushDisable");
    wait_state = WAIT_AUX;
    wait_sent_ms = now_ms;
    return;
  }

  if (drain_aux_if_safe(uart, now_ms)) {
    return;
  }

  if (passive_last_dig_ms == 0 || (now_ms - passive_last_dig_ms >= 200)) {
    passive_last_dig_ms = now_ms;
    write_uart_line(uart, "GetDigitalSensors");
    wait_state = WAIT_SENSORS;
    wait_sent_ms = now_ms;
    return;
  }

  if (passive_last_chg_ms == 0) {
    passive_last_chg_ms = now_ms;
    write_uart_line(uart, "GetCharger");
    wait_state = WAIT_CHARGER;
    wait_sent_ms = now_ms;
    return;
  }

  bool tap_healthy = lds_tap_active && (now_ms - lds_tap_last_good_scan_ms < 1500);
  bool tap_grace = (lds_tap_port_open() && lds_tap_rx_bytes > 0 &&
                    (now_ms - auto_mode_start_ms < 2500));
  if (!tap_healthy && !tap_grace && (passive_last_lds_ms == 0 || (now_ms - passive_last_lds_ms >= 900))) {
    passive_last_lds_ms = now_ms;
    write_uart_line(uart, "GetLDSScan");
    wait_state = WAIT_LDS;
    wait_sent_ms = now_ms;
    return;
  }

  if (passive_last_chg_ms == 0 || (now_ms - passive_last_chg_ms >= 5000)) {
    passive_last_chg_ms = now_ms;
    write_uart_line(uart, "GetCharger");
    wait_state = WAIT_CHARGER;
    wait_sent_ms = now_ms;
    return;
  }

  uint32_t passive_motors_ms = tap_healthy ? 80 : 200;
  if (passive_last_motors_ms == 0 || (now_ms - passive_last_motors_ms >= passive_motors_ms)) {
    passive_last_motors_ms = now_ms;
    write_uart_line(uart, "GetMotors");
    wait_state = WAIT_MOTORS;
    wait_sent_ms = now_ms;
  }
}

inline void clear_pinned_bssid_and_reconnect() {
  esp_err_t d_err = esp_wifi_disconnect();
  if (d_err != ESP_OK) {
    ESP_LOGW(TAG, "esp_wifi_disconnect failed: %d", (int) d_err);
  }
  wifi_config_t conf {};
  esp_err_t g_err = esp_wifi_get_config(WIFI_IF_STA, &conf);
  if (g_err == ESP_OK) {
    conf.sta.bssid_set = false;
    memset(conf.sta.bssid, 0, sizeof(conf.sta.bssid));
    conf.sta.channel = 0;
    esp_err_t s_err = esp_wifi_set_config(WIFI_IF_STA, &conf);
    if (s_err != ESP_OK) {
      ESP_LOGW(TAG, "esp_wifi_set_config clear BSSID failed: %d", (int) s_err);
    }
  } else {
    ESP_LOGW(TAG, "esp_wifi_get_config failed: %d", (int) g_err);
  }
  esp_err_t c_err = esp_wifi_connect();
  if (c_err != ESP_OK) {
    ESP_LOGW(TAG, "esp_wifi_connect failed: %d", (int) c_err);
  }
}

inline void poll_wifi_roam(esphome::uart::UARTComponent *uart) {
#if !NAV2_WIFI_ROAM_ENABLED
  (void) uart;
  uint32_t now_ms = esphome::millis();
  wifi_ap_record_t ap_info {};
  if (esp_wifi_sta_get_ap_info(&ap_info) == ESP_OK) {
    wifi_disconnected_since_ms = 0;
    wifi_last_kick_ms = 0;
    return;
  }
  if (wifi_disconnected_since_ms == 0) {
    wifi_disconnected_since_ms = now_ms;
    return;
  }
  if ((now_ms - wifi_disconnected_since_ms) >= WIFI_DISCONN_REBOOT_MS && !wheels_moving && !motors_active) {
    ESP_LOGE(TAG, "WiFi disconnected >=%us while stationary - triggering safe_reboot()", (unsigned) (WIFI_DISCONN_REBOOT_MS / 1000u));
    esphome::App.safe_reboot();
  } else if ((now_ms - wifi_disconnected_since_ms) >= WIFI_DISCONN_RECONNECT_MS &&
             (wifi_last_kick_ms == 0 || (now_ms - wifi_last_kick_ms) >= WIFI_DISCONN_RECONNECT_MS)) {
    wifi_last_kick_ms = now_ms;
    clear_pinned_bssid_and_reconnect();
  }
  return;
#else
  auto *wf = esphome::wifi::global_wifi_component;
  if (!wf) {
    return;
  }
  uint32_t now_ms = esphome::millis();

  // Phase 0: Two-phase TCP handoff (flush #E WIFI_ROAM + clean TCP FIN before AP switch)
  if (wifi_roam_pending) {
    flush_tx();
    if ((int32_t) (now_ms - wifi_roam_exec_ms) < 0) {
      return;
    }
    if (cliff_hold_active(now_ms)) return;
    wifi_roam_pending = false;
    if (client_fd >= 0) {
      close_client(uart);
    }
    esphome::wifi::WiFiAP target = wf->get_sta();
    target.set_bssid(wifi_roam_target_bssid);
    target.set_channel(wifi_roam_target_channel);
    wifi_roam_handoff_active = true;
    wifi_roam_handoff_start_ms = now_ms;
    wf->start_connecting(target);
    return;
  }

  if (wf->is_connected()) {
    wifi_roam_handoff_active = false;
    wifi_disconnected_since_ms = 0;
    wifi_last_kick_ms = 0;
    if (client_fd < 0 && wifi_zombie_since_ms != 0) {
      if ((now_ms - wifi_zombie_since_ms) >= WIFI_ZOMBIE_REBOOT_MS && !wheels_moving && !motors_active) {
        ESP_LOGW(TAG, "WiFi zombie STA >=%us while stationary - triggering safe_reboot()", (unsigned) (WIFI_ZOMBIE_REBOOT_MS / 1000u));
        esphome::App.safe_reboot();
        return;
      }
      if (!wifi_zombie_kicked && (now_ms - wifi_zombie_since_ms) >= WIFI_ZOMBIE_RECONNECT_MS) {
        wifi_zombie_kicked = true;
        ESP_LOGW(TAG, "WiFi zombie STA >=%us - clearing pinned BSSID and reconnecting", (unsigned) (WIFI_ZOMBIE_RECONNECT_MS / 1000u));
        clear_pinned_bssid_and_reconnect();
        return;
      }
    }
  } else {
    wifi_roam_scanning = false;
    if (wifi_disconnected_since_ms == 0) {
      wifi_disconnected_since_ms = now_ms;
    }
    if (wifi_roam_handoff_active && (now_ms - wifi_roam_handoff_start_ms) >= WIFI_ROAM_HANDOFF_TIMEOUT_MS) {
      wifi_roam_handoff_active = false;
      ESP_LOGW(TAG, "WiFi roam handoff stalled (>%us) - clearing pinned BSSID and reconnecting", (unsigned) (WIFI_ROAM_HANDOFF_TIMEOUT_MS / 1000u));
      clear_pinned_bssid_and_reconnect();
    } else if ((now_ms - wifi_disconnected_since_ms) >= WIFI_DISCONN_REBOOT_MS && !wheels_moving && !motors_active) {
      ESP_LOGE(TAG, "WiFi disconnected >=%us while stationary - triggering safe_reboot()", (unsigned) (WIFI_DISCONN_REBOOT_MS / 1000u));
      esphome::App.safe_reboot();
    } else if ((now_ms - wifi_disconnected_since_ms) >= WIFI_DISCONN_RECONNECT_MS &&
               (wifi_last_kick_ms == 0 || (now_ms - wifi_last_kick_ms) >= WIFI_DISCONN_RECONNECT_MS)) {
      wifi_last_kick_ms = now_ms;
      ESP_LOGW(TAG, "WiFi disconnected >=%us - clearing pinned BSSID and kicking reconnect", (unsigned) (WIFI_DISCONN_RECONNECT_MS / 1000u));
      clear_pinned_bssid_and_reconnect();
    }
    return;
  }

  if (wf->is_roaming()) {
    return;
  }
  if (uart_recovering || ctrl_mode == MODE_DOCK_BACK) {
    return;
  }

  // Phase A: Evaluate completed proactive scan
  if (wifi_roam_scanning) {
    if (now_ms - wifi_roam_scan_start_ms < WIFI_ROAM_SCAN_WAIT_MS) {
      return;
    }
    wifi_roam_scanning = false;
    wifi_roam_last_scan_ms = now_ms;
    bool hint_scan = wifi_roam_scan_was_hint;
    wifi_roam_scan_was_hint = false;

    int8_t cur_rssi = wf->wifi_rssi();
    if (cur_rssi == esphome::wifi::WIFI_RSSI_DISCONNECTED || cur_rssi >= 0) {
      return;
    }

    char cur_ssid_buf[esphome::wifi::SSID_BUFFER_SIZE];
#if defined(ESPHOME_VERSION_CODE) && ESPHOME_VERSION_CODE >= VERSION_CODE(2026, 3, 0)
    const char *cur_ssid = wf->wifi_ssid_to(std::span<char, esphome::wifi::SSID_BUFFER_SIZE>(cur_ssid_buf));
#else
    std::string cur_ssid_str = wf->get_sta().get_ssid();
    strncpy(cur_ssid_buf, cur_ssid_str.c_str(), sizeof(cur_ssid_buf) - 1);
    cur_ssid_buf[sizeof(cur_ssid_buf) - 1] = '\0';
    const char *cur_ssid = cur_ssid_buf;
#endif
    if (!cur_ssid || cur_ssid[0] == '\0') {
      return;
    }
    esphome::wifi::bssid_t cur_bssid = wf->wifi_bssid();

    uint16_t ap_num = 0;
    if (esp_wifi_scan_get_ap_num(&ap_num) != ESP_OK || ap_num == 0) {
      wifi_roam_cand_streak = 0;
      wifi_roam_cand_bssid = {};
      return;
    }
    uint16_t cap = (ap_num > 16) ? 16 : ap_num;
    wifi_ap_record_t recs[16];
    if (esp_wifi_scan_get_ap_records(&cap, recs) != ESP_OK) {
      wifi_roam_cand_streak = 0;
      wifi_roam_cand_bssid = {};
      return;
    }
    const wifi_ap_record_t *best = nullptr;
    for (uint16_t i = 0; i < cap; ++i) {
      if (strncmp(reinterpret_cast<const char *>(recs[i].ssid), cur_ssid, 32) != 0) continue;
      if (memcmp(recs[i].bssid, cur_bssid.data(), 6) == 0) continue;
      if (!best || recs[i].rssi > best->rssi) {
        best = &recs[i];
      }
    }

    if (!best) {
      wifi_roam_cand_streak = 0;
      wifi_roam_cand_bssid = {};
      return;
    }

    int8_t best_rssi = best->rssi;
    uint8_t best_ch = best->primary;
    esphome::wifi::bssid_t cand_bssid {};
    memcpy(cand_bssid.data(), best->bssid, 6);
    int8_t gain = best_rssi - cur_rssi;
    int8_t min_gain = hint_scan ? 10 : WIFI_ROAM_HYSTERESIS_DB;
    if (best_rssi < WIFI_ROAM_MIN_TARGET_RSSI || gain < min_gain) {
      ESP_LOGD(TAG, "WiFi roam scan: cur=%d dBm, best=%d dBm (%+d dB) < threshold", cur_rssi, best_rssi, gain);
      wifi_roam_cand_streak = 0;
      wifi_roam_cand_bssid = {};
      return;
    }

    if (cand_bssid == wifi_roam_cand_bssid) {
      if (wifi_roam_cand_streak < 255) wifi_roam_cand_streak++;
    } else {
      wifi_roam_cand_bssid = cand_bssid;
      wifi_roam_cand_streak = 1;
    }

    bool urgent = (cur_rssi <= WIFI_ROAM_URGENT_RSSI && gain >= WIFI_ROAM_URGENT_GAIN_DB) ||
                  (hint_scan && gain >= 10 && best_rssi >= WIFI_ROAM_MIN_TARGET_RSSI);
    if (!urgent && wifi_roam_cand_streak < 2) {
      ESP_LOGI(TAG, "WiFi roam candidate spotted (1/2 confirm): cur=%d dBm, cand=%d dBm (+%d dB, ch %u)",
               cur_rssi, best_rssi, gain, best_ch);
      return;
    }

    // Confirmed upgrade: pause wheels cleanly (TestMode only), notify driver, schedule two-phase AP switch
    if (cliff_hold_active(now_ms)) return;
    if (!passive_mode && (wheels_moving || motors_active)) {
      stop_wheels_only(uart);
    }
    last_motion_ms = now_ms;
    last_telem_ms = now_ms;
    if (client_fd >= 0) {
      emit_frame("#E WIFI_ROAM\x1A");
      flush_tx();
    }

    wifi_roam_last_switch_ms = now_ms;
    wifi_roam_cand_streak = 0;
    wifi_roam_cand_bssid = {};
    wifi_roam_switch_count++;
    wifi_roam_target_bssid = cand_bssid;
    wifi_roam_target_channel = best_ch;
    wifi_roam_pending = true;
    wifi_roam_exec_ms = now_ms + WIFI_ROAM_HANDOFF_DELAY_MS;

    ESP_LOGI(TAG, "Proactive WiFi roam #%u: cur=%d dBm -> cand=%d dBm (+%d dB, ch %u)",
             (unsigned) wifi_roam_switch_count, cur_rssi, best_rssi, gain, best_ch);
    return;
  }

  // Phase B: Respect switch cooldown and periodic scan interval
  bool hint_cd_ok = wifi_roam_host_hint && (wifi_roam_last_switch_ms == 0 || (now_ms - wifi_roam_last_switch_ms) >= 30000);
  if (wifi_roam_last_switch_ms != 0 && (now_ms - wifi_roam_last_switch_ms) < WIFI_ROAM_COOLDOWN_MS && !hint_cd_ok) {
    return;
  }

  int8_t cur_rssi = wf->wifi_rssi();
  if (cur_rssi == esphome::wifi::WIFI_RSSI_DISCONNECTED) {
    wifi_roam_cand_streak = 0;
    wifi_roam_cand_bssid = {};
    wifi_roam_last_scan_ms = now_ms;
    wifi_roam_host_hint = false;
    return;
  }

  if (client_fd >= 0 && client_connected_ms > 0 && (now_ms - client_connected_ms) < 10000) {
    return;
  }
  bool silent_host = (client_fd >= 0 && last_host_rx_ms > 0 && (now_ms - last_host_rx_ms) >= 15000);
  if (wait_state == WAIT_LDS || (!tx_tcp_buf.empty() && !silent_host && tx_tcp_buf.size() < 8192)) {
    return;
  }

  if (wifi_roam_host_hint) {
    wifi_roam_host_hint = false;
    if (cur_rssi >= -58) {
      return;
    }
    wifi_roam_scan_was_hint = true;
  } else {
    if (cur_rssi >= WIFI_ROAM_TRIGGER_RSSI) {
      wifi_roam_cand_streak = 0;
      wifi_roam_cand_bssid = {};
      wifi_roam_last_scan_ms = now_ms;
      return;
    }
    if (wheels_moving && cur_rssi > WIFI_ROAM_URGENT_RSSI) {
      return;
    }
    uint32_t scan_int = (cur_rssi <= WIFI_ROAM_URGENT_RSSI) ? WIFI_ROAM_URGENT_SCAN_INTERVAL_MS : WIFI_ROAM_SCAN_INTERVAL_MS;
    if (wifi_roam_last_scan_ms != 0 && (now_ms - wifi_roam_last_scan_ms) < scan_int) {
      return;
    }
  }

  char cur_ssid_buf[esphome::wifi::SSID_BUFFER_SIZE];
#if defined(ESPHOME_VERSION_CODE) && ESPHOME_VERSION_CODE >= VERSION_CODE(2026, 3, 0)
  const char *cur_ssid = wf->wifi_ssid_to(std::span<char, esphome::wifi::SSID_BUFFER_SIZE>(cur_ssid_buf));
#else
  std::string cur_ssid_str = wf->get_sta().get_ssid();
  strncpy(cur_ssid_buf, cur_ssid_str.c_str(), sizeof(cur_ssid_buf) - 1);
  cur_ssid_buf[sizeof(cur_ssid_buf) - 1] = '\0';
  const char *cur_ssid = cur_ssid_buf;
#endif
  if (!cur_ssid || cur_ssid[0] == '\0') {
    wifi_roam_last_scan_ms = now_ms;
    return;
  }
  strncpy(reinterpret_cast<char *>(wifi_roam_ssid_buf), cur_ssid, 32);
  wifi_roam_ssid_buf[32] = '\0';

  wifi_scan_config_t cfg {};
  cfg.ssid = wifi_roam_ssid_buf;
  cfg.bssid = nullptr;
  cfg.channel = 0;
  cfg.show_hidden = false;
  cfg.scan_type = WIFI_SCAN_TYPE_ACTIVE;
  cfg.scan_time.active.min = 30;
  cfg.scan_time.active.max = 80;

  esp_err_t err = esp_wifi_scan_start(&cfg, false);
  if (err == ESP_OK) {
    wifi_roam_scanning = true;
    wifi_roam_scan_start_ms = now_ms;
    ESP_LOGD(TAG, "Started proactive WiFi roam scan (cur=%d dBm)", cur_rssi);
  } else {
    wifi_roam_last_scan_ms = now_ms;
  }
#endif
}

inline void ensure_listener() {
  if (listen_fd >= 0) return;
  int fd = ::socket(AF_INET, SOCK_STREAM, IPPROTO_IP);
  if (fd < 0) {
    ESP_LOGE(TAG, "socket() failed errno=%d", errno);
    return;
  }
  int yes = 1;
  ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
  int flags = ::fcntl(fd, F_GETFL, 0);
  if (flags >= 0) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);

  struct sockaddr_in addr {};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(9100);
  addr.sin_addr.s_addr = htonl(INADDR_ANY);
  if (::bind(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0) {
    ESP_LOGE(TAG, "bind(9100) failed errno=%d", errno);
    ::close(fd);
    return;
  }
  if (::listen(fd, 1) != 0) {
    ESP_LOGE(TAG, "listen(9100) failed errno=%d", errno);
    ::close(fd);
    return;
  }
  listen_fd = fd;
  ESP_LOGI(TAG, "Nav2 TCP bridge listening on port 9100");
}

inline void poll(esphome::uart::UARTComponent *uart, bool enabled) {
  poll_wifi_roam(uart);
  poll_lds_tap();
  if (!enabled) {
    set_wifi_active_ps(false);
    if (listen_fd >= 0 || client_fd >= 0 || needs_safe_stop(true, true)) {
      stop_bridge(uart);
    }
    return;
  }

  auto *wf = esphome::wifi::global_wifi_component;
  if (wf && wf->is_connected()) {
    set_wifi_active_ps(client_fd >= 0);
  }

  ensure_listener();
  if (tcp_tx_failed) {
    tcp_tx_failed = false;
    close_client(uart, true);
  }
  flush_tx(uart);

  if (listen_fd >= 0) {
    struct sockaddr_in caddr {};
    socklen_t clen = sizeof(caddr);
    int nfd = ::accept(listen_fd, reinterpret_cast<struct sockaddr *>(&caddr), &clen);
    if (nfd >= 0) {
      if (client_fd >= 0) {
        ESP_LOGW(TAG, "Replacing existing Nav2 TCP client");
        close_client(uart);
      } else if (needs_safe_stop(true, true)) {
        send_safe_stop(uart);
      }
      int flags = ::fcntl(nfd, F_GETFL, 0);
      if (flags >= 0) ::fcntl(nfd, F_SETFL, flags | O_NONBLOCK);
      int nodelay = 1;
      ::setsockopt(nfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
      int ka = 1;
      ::setsockopt(nfd, SOL_SOCKET, SO_KEEPALIVE, &ka, sizeof(ka));
#ifdef TCP_KEEPIDLE
      int ka_idle = 5;
      ::setsockopt(nfd, IPPROTO_TCP, TCP_KEEPIDLE, &ka_idle, sizeof(ka_idle));
#endif
#ifdef TCP_KEEPINTVL
      int ka_intvl = 2;
      ::setsockopt(nfd, IPPROTO_TCP, TCP_KEEPINTVL, &ka_intvl, sizeof(ka_intvl));
#endif
#ifdef TCP_KEEPCNT
      int ka_cnt = 3;
      ::setsockopt(nfd, IPPROTO_TCP, TCP_KEEPCNT, &ka_cnt, sizeof(ka_cnt));
#endif
      client_fd = nfd;
      client_connected_ms = esphome::millis();
      last_host_rx_ms = client_connected_ms;
      last_motion_ms = client_connected_ms;
      wifi_zombie_since_ms = 0;
      wifi_zombie_kicked = false;
      last_active_session_ms = 0;
      auto_mode = false;
      passive_mode = false;
      reset_auto_state();
      side_brush_host_disabled = false;
      rx_cmd_buf.clear();
      tx_tcp_buf.clear();
      ESP_LOGI(TAG, "Nav2 TCP client connected");
    }
  }

  if (client_fd >= 0) {
    char buf[512];
    while (true) {
      int n = ::recv(client_fd, buf, sizeof(buf), MSG_DONTWAIT);
      if (n > 0) {
        last_host_rx_ms = esphome::millis();
        rx_cmd_buf.append(buf, static_cast<size_t>(n));
        if (rx_cmd_buf.size() > 4096) {
          ESP_LOGW(TAG, "RX cmd buffer overflow, resetting");
          rx_cmd_buf.clear();
        }
        size_t pos;
        while ((pos = rx_cmd_buf.find('\n')) != std::string::npos) {
          std::string line = rx_cmd_buf.substr(0, pos);
          rx_cmd_buf.erase(0, pos + 1);
          handle_client_line(uart, line);
          if (tcp_tx_failed) {
            tcp_tx_failed = false;
            close_client(uart, true);
            break;
          }
          if (client_fd < 0) break;
        }
        if (client_fd < 0) break;
        continue;
      }
      if (n == 0) {
        ESP_LOGI(TAG, "Nav2 TCP client disconnected cleanly");
        last_active_session_ms = 0;
        wifi_zombie_since_ms = 0;
        wifi_zombie_kicked = false;
        close_client(uart);
        break;
      }
      if (errno == EAGAIN || errno == EWOULDBLOCK) {
        break;
      }
      ESP_LOGW(TAG, "Nav2 TCP recv error errno=%d", errno);
      close_client(uart, true);
      break;
    }
  }

  if (client_fd >= 0 && (auto_mode || passive_mode) && last_host_rx_ms > 0) {
    uint32_t now_sh = esphome::millis();
    if ((now_sh - last_host_rx_ms) >= WIFI_SILENT_CLIENT_CLOSE_MS) {
      ESP_LOGW(TAG, "Nav2 host silent for %u ms -> closing client for self-heal",
               (unsigned) (now_sh - last_host_rx_ms));
      close_client(uart, true);
    }
  }

  if (tcp_tx_failed) {
    tcp_tx_failed = false;
    close_client(uart, true);
  }
  if (auto_mode && client_fd >= 0) {
    process_lds_tap(uart);
    if (tcp_tx_failed) {
      tcp_tx_failed = false;
      close_client(uart, true);
    } else {
      run_auto_scheduler(uart);
    }
  } else if (passive_mode && client_fd >= 0) {
    process_lds_tap(uart);
    if (tcp_tx_failed) {
      tcp_tx_failed = false;
      close_client(uart, true);
    } else {
      run_passive_scheduler(uart);
    }
  }

  flush_tx(uart);
  if (tcp_tx_failed) {
    tcp_tx_failed = false;
    close_client(uart, true);
  }

  if (client_fd < 0 && !auto_mode && !passive_mode && !is_docked_power() && last_active_session_ms != 0) {
    uint32_t now_ka = esphome::millis();
    if ((now_ka - last_active_session_ms) >= UART_RECONNECT_WINDOW_MS) {
      last_active_session_ms = 0;
    } else if (uart && (now_ka - last_idle_uart_ping_ms) >= UART_RECONNECT_KEEPALIVE_MS) {
      last_idle_uart_ping_ms = now_ka;
      write_uart_line(uart, "GetCharger");
    }
  }

  if (motors_active || wheels_moving || (client_fd < 0 && needs_safe_stop(true, true))) {
    uint32_t now = esphome::millis();
    if (client_fd < 0 || (now - last_motion_ms > DEADMAN_MS)) {
      ESP_LOGW(TAG, "Deadman watchdog triggered (client=%d, age=%u ms) -> stopping motors",
               client_fd, (unsigned) (now - last_motion_ms));
      send_safe_stop(uart);
      if (client_fd >= 0) emit_frame("#E WATCHDOG\x1A");
    }
  }
}

}  // namespace vacra_bridge

namespace nav2_bridge = vacra_bridge;
namespace cordysweeps_bridge = vacra_bridge;
