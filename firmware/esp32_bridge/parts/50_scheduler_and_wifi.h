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
