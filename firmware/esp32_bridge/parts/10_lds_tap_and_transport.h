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

