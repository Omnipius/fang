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
      wl = strtof(lp + 23, nullptr);
      got_l = true;
    } else if (ll > 24 && strncmp(lp, "RightWheel_PositionInMM,", 24) == 0) {
      wr = strtof(lp + 24, nullptr);
      got_r = true;
    } else if (ll > 11 && strncmp(lp, "Vacuum_RPM,", 11) == 0) {
      vac_rpm = atoi(lp + 11);
    } else if (ll > 10 && strncmp(lp, "Brush_RPM,", 10) == 0) {
      brush_rpm = atoi(lp + 10);
    }
    if (!nl) break;
    p = nl + 1;
  }
  if (!got_l || !got_r) return;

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
  float dt = (now_ms > prev_odom_ms) ? ((now_ms - prev_odom_ms) * 0.001f) : 0.05f;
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
  if (side_graze_until_ms > 0 && esphome::millis() < side_graze_until_ms && (bmask == 1 || bmask == 8)) {
    return true;
  }
  if (ctrl_mode == MODE_MOVE && move_dir < 0.0f) return true;
  if (ctrl_mode == MODE_VEL && vel_target_v < -0.005f && fabsf(vel_target_w) < 0.10f) return true;
  if ((ctrl_mode == MODE_ROTATE || (ctrl_mode == MODE_PATH && rotating_in_place)) && !(bmask & 48)) {
    float rot_rem = 0.0f;
    if (ctrl_mode == MODE_ROTATE) {
      float cur_th = odom_th;
      if (!rotate_is_rel) {
        float mx_e = 0.0f, my_e = 0.0f;
        get_map_pose(mx_e, my_e, cur_th);
      }
      rot_rem = wrap_angle(rotate_target_yaw - cur_th);
    }
    bool turning_left = (w_cmd > 0.01f) || (ctrl_mode == MODE_ROTATE && rot_rem > 0.01f);
    bool turning_right = (w_cmd < -0.01f) || (ctrl_mode == MODE_ROTATE && rot_rem < -0.01f);
    if ((turning_left && (bmask & 12) && !(bmask & 3)) ||
        (turning_right && (bmask & 3) && !(bmask & 12))) {
      return true;
    }
  }
  return false;
}

inline void parse_digital_sensors(esphome::uart::UARTComponent *uart, const std::string &payload) {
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
        else if (klen == 24 && memcmp(lp, "SNSR_LEFT_WHEEL_EXTENDED", 24) == 0) left_drop = true;
        else if (klen == 25 && memcmp(lp, "SNSR_RIGHT_WHEEL_EXTENDED", 25) == 0) right_drop = true;
      }
    }
    if (!nl) break;
    p = nl + 1;
  }

  last_bump_mask = bmask;
  bool raw_drop = left_drop || right_drop;
  uint32_t now_ms = esphome::millis();

  if (rear_clear_until_ms != 0 && now_ms < rear_clear_until_ms) {
    if (bmask != 0 && drop_clear_is_fwd) {
      rear_clear_until_ms = 0;
      send_safe_stop(uart);
      emit_frame("#E BUMPER\x1A");
      return;
    }
    if (!raw_drop) {
      wheel_drop_streak = 0;
      wheel_drop_start_ms = 0;
      wheel_drops = false;
      return;
    }
    return;
  }
  if (rear_clear_until_ms != 0 && now_ms >= rear_clear_until_ms) {
    rear_clear_until_ms = 0;
  }

  if (raw_drop) {
    if (wheel_drop_start_ms == 0) {
      wheel_drop_start_ms = now_ms;
      wheel_drop_ctx_dock_back = (ctrl_mode == MODE_DOCK_BACK);
      wheel_drop_ctx_backing = wheel_drop_ctx_dock_back ||
                               (ctrl_mode == MODE_MOVE && move_dir < 0.0f) ||
                               (ctrl_mode == MODE_VEL && vel_target_v < -0.01f) ||
                               (last_reverse_ms > 0 && (now_ms - last_reverse_ms < 3000));
      wheel_drop_ctx_fwd = (ctrl_mode == MODE_PATH) ||
                           (ctrl_mode == MODE_EDGE) ||
                           (ctrl_mode == MODE_MOVE && move_dir > 0.0f) ||
                           (v_cmd > 0.01f);
      wheel_drop_ctx_rotate = (ctrl_mode == MODE_ROTATE);
      wheel_drop_ctx_w = w_cmd;
    }
    wheel_drop_clear_ms = 0;
    wheel_drop_streak++;
    if (wheels_moving || v_cmd != 0.0f || w_cmd != 0.0f) {
      stop_wheels_only(uart);
    }
    bool single_drop = (left_drop != right_drop);
    if (wheel_drop_streak == 2 && wheel_drop_settle_tries < 2) {
      if (wheel_drop_ctx_backing) {
        wheel_drop_settle_tries++;
        rear_clear_cooldown_ms = now_ms;
        rear_clear_until_ms = now_ms + 1400;
        drop_clear_is_fwd = true;
        wheel_drop_streak = 0;
        wheel_drops = false;
        ctrl_mode = MODE_IDLE;
        v_cmd = 0.0f;
        w_cmd = 0.0f;
        last_motion_ms = now_ms;
        motors_active = true;
        clear_aux();
        queue_aux("SetMotor LWheelDist 70 RWheelDist 70 Speed 60");
        emit_frame(wheel_drop_ctx_dock_back ? "#E DOCK_REAR_BUMP\x1A" : "#E REAR_COLLISION\x1A");
      } else if (single_drop && wheel_drop_ctx_rotate) {
        wheel_drop_settle_tries++;
        forward_snag_cooldown_ms = now_ms;
        rear_clear_until_ms = now_ms + 1400;
        drop_clear_is_fwd = false;
        wheel_drop_streak = 0;
        wheel_drops = false;
        ctrl_mode = MODE_IDLE;
        v_cmd = 0.0f;
        w_cmd = 0.0f;
        last_motion_ms = now_ms;
        motors_active = true;
        clear_aux();
        if (wheel_drop_ctx_w >= 0.0f) {
          queue_aux("SetMotor LWheelDist 30 RWheelDist -30 Speed 55");
        } else {
          queue_aux("SetMotor LWheelDist -30 RWheelDist 30 Speed 55");
        }
        emit_frame("#E WHEEL_SNAG\x1A");
      } else if (single_drop && wheel_drop_ctx_fwd) {
        wheel_drop_settle_tries++;
        forward_snag_cooldown_ms = now_ms;
        rear_clear_until_ms = now_ms + 1400;
        drop_clear_is_fwd = false;
        wheel_drop_streak = 0;
        wheel_drops = false;
        ctrl_mode = MODE_IDLE;
        v_cmd = 0.0f;
        w_cmd = 0.0f;
        last_motion_ms = now_ms;
        motors_active = true;
        clear_aux();
        queue_aux("SetMotor LWheelDist -60 RWheelDist -60 Speed 65");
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
    wheel_drop_streak = 0;
    wheel_drop_start_ms = 0;
    wheel_drops = false;
    if (wheel_drop_clear_ms == 0) {
      wheel_drop_clear_ms = now_ms;
    } else if ((now_ms - wheel_drop_clear_ms) >= 4000) {
      wheel_drop_settle_tries = 0;
    }
    if (bmask != 0) {
      bool pure_side_fwd = ((bmask == 1 || bmask == 8) &&
                            ((ctrl_mode == MODE_PATH && !rotating_in_place && v_cmd > 0.01f) ||
                             ctrl_mode == MODE_EDGE));
      bool handle_side_graze = false;
      if (pure_side_fwd) {
        if (side_graze_window_ms == 0 || (now_ms - side_graze_window_ms) > 2500 || bmask != side_graze_last_mask) {
          side_graze_count = 0;
          side_graze_window_ms = now_ms;
          side_graze_last_mask = bmask;
        }
        bool new_graze_ep = (side_graze_until_ms == 0 || now_ms >= side_graze_until_ms ||
                             (side_graze_emit_ms > 0 && (now_ms - side_graze_emit_ms) >= 450));
        if (new_graze_ep) {
          if (side_graze_count < 255) side_graze_count++;
        }
        if (side_graze_count <= 2) {
          handle_side_graze = true;
          side_graze_until_ms = now_ms + 550;
          side_graze_dir = (bmask == 8) ? 1.0f : -1.0f;
          if (bmask == 8) {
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
      if (ctrl_mode == MODE_DOCK_BACK) {
        stop_wheels_only(uart);
        ctrl_mode = MODE_IDLE;
        emit_frame("#E DOCK_MISS\x1A");
      } else if (handle_side_graze) {
        // Keep moving forward smoothly while deflecting away from pure side graze
      } else if (ctrl_mode == MODE_EDGE && !(bmask & 48) &&
                 (bumper_cooldown_ms == 0 || (now_ms - bumper_cooldown_ms > 1200))) {
        bumper_cooldown_ms = now_ms;
        stop_wheels_only(uart);
        last_motion_ms = now_ms;
        motors_active = true;
        if (bmask & 3) {
          edge_backoff_until_ms = now_ms + 800;
          edge_corner_turning = true;
          edge_corner_turn_until_ms = now_ms + 1450;
          queue_aux("SetMotor LWheelDist -65 RWheelDist -65 Speed 75");
        } else {
          edge_backoff_until_ms = now_ms + 650;
          edge_corner_turning = true;
          edge_corner_turn_until_ms = now_ms + 1350;
          queue_aux("SetMotor LWheelDist -45 RWheelDist -45 Speed 75");
        }
        char eb[32];
        snprintf(eb, sizeof(eb), "#E WALL_TOUCH %u\x1A", (unsigned) bmask);
        emit_frame(eb);
      } else {
        bool escape_ok = is_bumper_escape_mode(bmask);
        if (!escape_ok &&
            (v_cmd > 0.01f || fabsf(w_cmd) > 0.05f || ctrl_mode == MODE_PATH || ctrl_mode == MODE_EDGE ||
             (ctrl_mode == MODE_MOVE && move_dir > 0.0f) || ctrl_mode == MODE_ROTATE)) {
          if (bumper_cooldown_ms == 0 || (now_ms - bumper_cooldown_ms > 450)) {
            bumper_cooldown_ms = now_ms;
            // Immediate dead stop + rear-checked switch relief; keep live tap scan warm.
            bool rear_tight = (last_lds_ms > 0 && (now_ms - last_lds_ms < 1200) &&
                               lds_rear_m < (d_rear_r + laser_x_offset + 0.05f));
            if (rear_tight) {
              brake_and_retract(uart, 1, 1, 25);
            } else {
              brake_and_retract(uart, -6, -6, 40);
            }
            lds_post_stop_scans = 0;
            if (!lds_tap_active) last_lds_ms = 0;
            char eb[32];
            snprintf(eb, sizeof(eb), "#E BUMPER %u\x1A", (unsigned) bmask);
            emit_frame(eb);
          } else if (wheels_moving || v_cmd > 0.01f || fabsf(w_cmd) > 0.05f) {
            brake_and_retract(uart, -2, -2, 35);
          }
        }
      }
    }
  }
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
    if (now_ms >= dock_seat_until_ms) {
      if (has_pwr) {
        dock_pwr_confirm++;
        if (dock_pwr_confirm >= 2) {
          ctrl_mode = MODE_IDLE;
          dock_seat_stage = 0;
          dock_rock_start_ms = 0;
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
      raw_ext = atoi(lp + 14);
    } else if (ll > 6 && strncmp(lp, "VExtV,", 6) == 0) {
      raw_vext = strtof(lp + 6, nullptr);
    } else if (ll > 12 && strncmp(lp, "FuelPercent,", 12) == 0) {
      fuel_pct = strtof(lp + 12, nullptr);
    }
    if (!nl) break;
    p = nl + 1;
  }
  if (!analog_seen) {
    if (raw_vext >= 0.0f) {
      vext_v = raw_vext;
      if (raw_vext >= 10.0f) {
        ext_pwr = 1;
      } else if (raw_vext < 5.0f) {
        ext_pwr = 0;
      } else if (raw_ext >= 0) {
        ext_pwr = (raw_ext == 1) ? 1 : 0;
      }
    } else if (raw_ext >= 0) {
      ext_pwr = (raw_ext == 1) ? 1 : 0;
    }
  }
  handle_dock_power_check(uart);
}

inline void parse_analog_sensors(esphome::uart::UARTComponent *uart, const std::string &payload) {
  const char *p = payload.c_str();
  while (*p) {
    const char *nl = strchr(p, '\n');
    size_t llen = nl ? (size_t) (nl - p) : strlen(p);
    const char *lp = p;
    size_t ll = llen;
    while (ll > 0 && (*lp == '\r' || *lp == ' ')) { lp++; ll--; }
    if (ll > 19 && strncmp(lp, "ExternalVoltage,mV,", 19) == 0) {
      float mv = strtof(lp + 19, nullptr);
      vext_v = mv * 0.001f;
      ext_pwr = (vext_v >= 10.0f) ? 1 : 0;
      analog_seen = true;
    } else if (ll > 14 && strncmp(lp, "WallSensor,mm,", 14) == 0) {
      wall_sensor_mm = strtof(lp + 14, nullptr);
      wall_sensor_ms = esphome::millis();
    }
    if (!nl) break;
    p = nl + 1;
  }
  handle_dock_power_check(uart);
}

inline void ingest_lds_scan_360(
    const uint16_t dist_mm[360],
    float scan_ox,
    float scan_oy,
    float scan_oth,
    uint32_t now_ms,
    bool emit_tcp) {
  update_lds_heading_lock(dist_mm, scan_oth, now_ms);
  static char lds_tx_buf[3840];
  size_t out_len = 0;
  if (emit_tcp && client_fd >= 0) {
    int hlen = snprintf(lds_tx_buf, sizeof(lds_tx_buf), "#S %lu %.4f %.4f %.4f|",
                        (unsigned long) now_ms, scan_ox, scan_oy, scan_oth);
    if (hlen > 0 && (size_t) hlen < sizeof(lds_tx_buf)) out_len = (size_t) hlen;
  }

  bool first = true;
  float mf = 9.9f, ml = 9.9f, mr = 9.9f, mrear = 9.9f;
  for (int i = 0; i < 72; ++i) lds_ring[i] = 9.9f;
  for (int deg = 0; deg < 360; ++deg) {
    uint16_t dist = dist_mm[deg];
    lds_dist_mm[deg] = dist;
    if (dist >= 160 && dist <= 5050) {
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
  last_lds_ms = now_ms;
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
  float lds_rot_rpm = -1.0f;
  const char *p = payload.c_str();
  while (*p) {
    const char *nl = strchr(p, '\n');
    const char *line_end = nl ? nl : (p + strlen(p));
    const char *lp = p;
    while (lp < line_end && (*lp == '\r' || *lp == ' ')) lp++;
    if ((size_t) (line_end - lp) >= 15 && strncmp(lp, "ROTATION_SPEED,", 15) == 0) {
      lds_rot_rpm = strtof(lp + 15, nullptr);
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
            if (err == 0 && dist >= 160 && dist <= 5050) {
              tmp_dist[deg] = (uint16_t) dist;
            }
          }
        }
      }
    }
    if (!nl) break;
    p = nl + 1;
  }
  if (lds_rot_rpm >= 0.0f && lds_rot_rpm < 1.0f) {
    for (int i = 0; i < 72; ++i) lds_ring[i] = 9.9f;
    memset(lds_dist_mm, 0, sizeof(lds_dist_mm));
    if (auto_mode && (wheels_moving || ctrl_mode == MODE_PATH || ctrl_mode == MODE_EDGE ||
                      ctrl_mode == MODE_MOVE || ctrl_mode == MODE_ROTATE)) {
      stop_wheels_only(uart);
      ctrl_mode = MODE_IDLE;
    }
    uint32_t now_ms = esphome::millis();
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
    if (lds_tap_rpm >= 60.0f) {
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
    if (lds_tap_active && ((now_ms - lds_tap_last_scan_ms > 1800) || (lds_tap_rpm < 30.0f))) {
      lds_tap_active = false;
      for (int i = 0; i < 72; ++i) lds_ring[i] = 9.9f;
      memset(lds_dist_mm, 0, sizeof(lds_dist_mm));
      if (wheels_moving || ctrl_mode == MODE_PATH || ctrl_mode == MODE_EDGE ||
          ctrl_mode == MODE_MOVE || ctrl_mode == MODE_ROTATE) {
        stop_wheels_only(uart);
        ctrl_mode = MODE_IDLE;
      }
      if (last_lds_rearm_ms == 0 || (now_ms - last_lds_rearm_ms >= 3000)) {
        last_lds_rearm_ms = now_ms;
        queue_aux("SetLDSRotation On");
        emit_frame("#E LDS_STALLED\x1A");
      }
    }
  }
}

inline void on_uart_rx(esphome::uart::UARTComponent *uart, const std::string &payload) {
  if (client_fd < 0 || payload.empty()) return;
  if (!auto_mode && !passive_mode) {
    emit_frame(payload);
    return;
  }

  last_uart_rx_ms = esphome::millis();
  uart_consec_timeouts = 0;

  if (auto_mode && !uart_recovering && !uart_dead && wait_state != WAIT_AUX &&
      (payload.find("TestMode must") != std::string::npos ||
       payload.find("test mode") != std::string::npos ||
       payload.find("Not in TestMode") != std::string::npos ||
       payload.find("Unknown Cmd") != std::string::npos)) {
    trigger_uart_recovery(uart, "testmode_lost");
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
      last_analog_ms = 0;
      clean_motor_rearm_ms = 0;
      last_motion_ms = esphome::millis();
      last_telem_ms = last_motion_ms;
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
    if (!passive_mode && !uart_recovering && !uart_dead) {
      uint32_t now_rx = esphome::millis();
      last_telem_ms = now_rx;
      parse_digital_sensors(uart, payload);
      fast_cycles_since_lds++;
      fast_cycles_since_analog++;
      bool state_changed = (last_bump_mask != prev_emitted_bump_mask) ||
                           (wheel_drops != prev_emitted_drops) ||
                           (ext_pwr != prev_emitted_ext_pwr) ||
                           ((int) ctrl_mode != prev_emitted_mode) ||
                           (path_idx != prev_emitted_path_idx);
      if (state_changed || last_telem_emit_ms == 0 || (now_rx - last_telem_emit_ms >= 85)) {
        emit_telemetry();
      }
      if (!wheel_drops && (last_bump_mask == 0 || is_bumper_escape_mode(last_bump_mask))) {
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
      payload.find("BatteryVoltage") != std::string::npos) {
    uart_bad_resp_streak = 0;
    last_analog_ms = esphome::millis();
    fast_cycles_since_analog = 0;
    parse_analog_sensors(uart, payload);
    if (wait_state == WAIT_ANALOG) wait_state = WAIT_NONE;
    return;
  }
  if (wait_state == WAIT_SETMOTOR || starts_with(payload, "SetMotor")) {
    if (wait_state == WAIT_SETMOTOR) wait_state = WAIT_NONE;
    return;
  }
  if (auto_mode && !uart_recovering && !uart_dead &&
      (wait_state == WAIT_LDS || wait_state == WAIT_MOTORS ||
       wait_state == WAIT_SENSORS || wait_state == WAIT_ANALOG)) {
    uart_bad_resp_streak++;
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

// Legacy 1-arg wrapper
inline void forward_uart_rx(const std::string &payload) {
  on_uart_rx(nullptr, payload);
}

