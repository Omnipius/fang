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

