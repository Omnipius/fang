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

