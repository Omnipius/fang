inline void compute_and_send_motor(esphome::uart::UARTComponent *uart) {
  pending_motor_update = false;
  uint32_t now_ms = esphome::millis();
  float dt = (last_ctrl_ms > 0 && now_ms > last_ctrl_ms) ? ((now_ms - last_ctrl_ms) * 0.001f) : 0.10f;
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

  if (wheel_drops) {
    ctrl_mode = MODE_IDLE;
  }

  if (ctrl_mode != MODE_PATH) {
    edge_psi_trim = 0.0f;
    if (ctrl_mode != MODE_EDGE) {
      edge_graze_cushion_m = 0.0f;
    }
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
      v_t = clampf(vel_target_v, -MAX_LIN_VEL, MAX_LIN_VEL);
      w_t = clampf(vel_target_w, -MAX_ANG_VEL, MAX_ANG_VEL);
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
      soft_stop = true;
      last_analog_ms = 0;
      last_chg_ms = 0;
      lds_post_stop_scans = 0;
      if (!lds_tap_active) last_lds_ms = 0;
      emit_frame("#E MOVE_DONE\x1A");
    } else if (move_dir < 0.0f && last_lds_ms > 0 && (now_ms - last_lds_ms < (lds_tap_active ? 1200u : 2500u)) &&
               eval_arc_clearance(-0.07f, 0.0f, d_half_w, 0.35f) < 0.012f) {
      ctrl_mode = MODE_IDLE;
      immediate_stop = true;
      emit_frame("#E REAR_COLLISION\x1A");
    } else if (now_ms - move_stall_ms > ((move_dir < 0.0f) ? 1500 : 3000)) {
      ctrl_mode = MODE_IDLE;
      immediate_stop = true;
      emit_frame("#E STALLED\x1A");
    } else {
      float spd = fminf(move_speed_mps, fmaxf(0.030f, 0.45f * rem + 0.020f));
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
      if (!lds_tap_active) last_lds_ms = 0;
      soft_stop = true;
      emit_frame("#E ROTATE_DONE\x1A");
    } else if (now_ms - rot_stall_ms > 3000) {
      ctrl_mode = MODE_IDLE;
      immediate_stop = true;
      emit_frame("#E STALLED\x1A");
    } else {
      v_t = 0.0f;
      rot_rem_yaw = fabsf(yaw_err);
      float mag = clampf(1.35f * rot_rem_yaw, 0.08f, 0.72f);
      w_t = (yaw_err >= 0.0f) ? mag : -mag;
      float t_est = rot_rem_yaw / mag;
      horizon_s = fminf(1.2f, fmaxf(0.05f, t_est * 0.85f));
      if (last_lds_ms > 0 && (now_ms - last_lds_ms < (lds_tap_active ? 1200u : 2500u))) {
        rot_backed_m = hypotf(odom_x - rot_back_ox, odom_y - rot_back_oy);
        if (rot_backed_m < 0.065f &&
            (!rotate_is_rel || fabsf(yaw_err) > 0.30f) &&
            eval_arc_clearance(0.0f, w_t, d_half_w, 0.50f) < 0.006f &&
            eval_arc_clearance(-0.065f, 0.0f, d_half_w, 0.45f) >= 0.020f) {
          v_t = -0.065f;
          w_t = 0.0f;
          horizon_s = 0.45f;
        }
      }
    }
  } else if (ctrl_mode == MODE_DOCK_BACK) {
    if (dock_seat_stage == 2) {
      v_t = 0.0f;
      w_t = 0.0f;
      if (wheels_moving) immediate_stop = true;
      if (now_ms > dock_seat_until_ms + 3000) {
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
          (dock_in_wiggle && (now_ms - dock_wiggle_start_ms > 20000)) ||
          (dock_in_wiggle && (now_ms - dock_stall_ms > 2200))) {
        ctrl_mode = MODE_IDLE;
        dock_seat_stage = 0;
        immediate_stop = true;
        emit_frame("#E DOCK_MISS\x1A");
      } else if (!dock_in_wiggle) {
        v_t = -dock_speed_mps;
        w_t = clampf(1.5f * wrap_angle(dock_hold_yaw - odom_th), -0.15f, 0.15f);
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
      float psi_wall = wrap_angle(mth - path_final_yaw);
      bool wall_aligned = (fabsf(psi_wall) < 0.55f);
      float fx_w = cosf(path_final_yaw), fy_w = sinf(path_final_yaw);
      float along_rem = (gx - mx) * fx_w + (gy - my) * fy_w;
      float lat_err = -(gx - mx) * fy_w + (gy - my) * fx_w;
      bool edge_plane_reached = (edge_wall_leg && wall_aligned && along_rem <= 0.012f &&
                                 fabsf(lat_err) <= 0.18f && d_goal <= 0.22f);
      bool is_clean_mode = (motion_profile == PROFILE_CLEAN || motion_profile == PROFILE_EDGE);
      float arrive_r = (!path_has_yaw && motion_profile == PROFILE_EDGE) ? 0.020f
                     : ((!path_has_yaw && is_clean_mode) ? 0.040f : 0.08f);
      if (d_goal < arrive_r || edge_plane_reached) {
        if (path_has_yaw) {
          float yaw_err = wrap_angle(path_final_yaw - mth);
          if (fabsf(yaw_err) < 0.08f) {
            ctrl_mode = MODE_IDLE;
            lds_post_stop_scans = 0;
            if (!lds_tap_active) last_lds_ms = 0;
            soft_stop = true;
            emit_frame("#E REACHED\x1A");
          } else {
            v_t = 0.0f;
            rot_rem_yaw = fabsf(yaw_err);
            float mag = clampf(1.35f * rot_rem_yaw, 0.08f, 0.68f);
            w_t = (yaw_err >= 0.0f) ? mag : -mag;
            horizon_s = fminf(1.0f, fmaxf(0.18f, (rot_rem_yaw / mag) * 0.90f));
            if (last_lds_ms > 0 && (now_ms - last_lds_ms < (lds_tap_active ? 1200u : 2500u))) {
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
          if (!lds_tap_active) last_lds_ms = 0;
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
        if (near_edge_plane) {
          rotating_in_place = false;
        } else if (!rotating_in_place && fabsf(herr) > 0.90f) {
          rotating_in_place = true;
        } else if (rotating_in_place && fabsf(herr) < 0.18f) {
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
                ? clampf(1.30f * rot_rem_yaw, 0.08f, 0.68f)
                : clampf(1.35f * rot_rem_yaw, 0.08f, 0.75f);
            w_t = (herr >= 0.0f) ? mag : -mag;
            horizon_s = fminf(1.0f, fmaxf(0.18f, (rot_rem_yaw / mag) * 0.90f));
          }
          if (last_lds_ms > 0 && (now_ms - last_lds_ms < (lds_tap_active ? 1200u : 2500u))) {
            float rot_clr = eval_arc_clearance(0.0f, w_t, d_half_w - 0.006f, 0.50f);
            if (rot_clr < 0.012f) {
              float arc_w = (herr >= 0.0f) ? 0.35f : -0.35f;
              if ((rear_clear_cooldown_ms == 0 || (now_ms - rear_clear_cooldown_ms) > 3500) &&
                  eval_arc_clearance(-0.065f, 0.0f, d_half_w, 0.45f) >= 0.025f) {
                v_t = -0.065f;
                w_t = 0.0f;
                rot_rem_yaw = 0.0f;
                horizon_s = 0.45f;
              } else if (eval_arc_clearance(0.070f, arc_w, d_half_w - 0.008f, 0.50f) >= 0.015f) {
                v_t = 0.070f;
                w_t = arc_w;
                rot_rem_yaw = 0.0f;
                horizon_s = 0.45f;
              } else if (eval_arc_clearance(0.070f, 0.0f, d_half_w - 0.008f, 0.45f) >= 0.020f) {
                v_t = 0.070f;
                w_t = 0.0f;
                rot_rem_yaw = 0.0f;
                horizon_s = 0.45f;
              } else if (fabsf(herr) > 2.2f && eval_arc_clearance(0.0f, -w_t, d_half_w, 0.50f) >= 0.025f) {
                w_t = -w_t;
              } else if (obstacle_cooldown_ms == 0 || (now_ms - obstacle_cooldown_ms > 2000)) {
                obstacle_cooldown_ms = now_ms;
                ctrl_mode = MODE_IDLE;
                immediate_stop = true;
                emit_frame("#E OBSTACLE\x1A");
              }
            }
          }
        } else {
          float prof_max_v = profile_max_lin_vel();
          float L_eff = fmaxf(0.16f, hypotf(lx, ly));
          float kappa = (2.0f * ly) / (L_eff * L_eff);
          v_t = prof_max_v / (1.0f + 1.8f * fabsf(kappa) + 1.5f * fmaxf(0.0f, cte - 0.06f));
          float min_v_goal = (d_goal < 0.25f) ? 0.035f : 0.06f;
          if (d_goal < 0.55f) {
            v_t = fminf(v_t, fmaxf(min_v_goal, 0.34f * d_goal + 0.020f));
          }
          v_t = clampf(v_t, min_v_goal, prof_max_v);
          float max_fwd_w = is_clean_mode ? 0.55f : 0.65f;
          w_t = clampf(v_t * kappa, -max_fwd_w, max_fwd_w);
          float front_box_x = 9.9f;
          if (edge_hold_rem_m > 0.0f) {
            float dh = hypotf(odom_x - edge_hold_ox, odom_y - edge_hold_oy);
            edge_hold_ox = odom_x;
            edge_hold_oy = odom_y;
            edge_hold_rem_m = fmaxf(0.0f, edge_hold_rem_m - dh);
          }
          if (motion_profile == PROFILE_EDGE) {
            bool fr_intrude = false;
            int fr_intrude_hits = 0;
            bool fr_step_ahead = false;
            float theta_wall = psi_wall;
            float lds_right_gap_m = 9.9f;
            float lds_center_gap_m = 9.9f;
            float lds_front_gap_m = 9.9f;
            float fit_ry_zero = 0.0f;
            float fit_slope = 0.0f;
            bool has_lds_wall = false;
            float rw_px[64], rw_ry[64];
            int n_rw = 0;
            uint32_t lds_max_age_ms = lds_tap_active ? 1200 : 3600;
            if (last_lds_ms > 0 && (now_ms - last_lds_ms < lds_max_age_ms)) {
              for (int deg = 0; deg < 360; deg += 2) {
                uint16_t dm = lds_dist_mm[deg];
                if (dm < 160 || dm > 5050) continue;
                float r = dm * 0.001f;
                float ang = deg * (3.14159265f / 180.0f);
                float px = r * cosf(ang);
                float py = r * sinf(ang);
                if ((deg >= 248 && deg <= 258) || (deg >= 294 && deg <= 302)) continue;
                float ang_w = ang - atan2f(lds_lat_offset_m, r);
                float px_w = r * cosf(ang_w);
                float ry_w = -(r * sinf(ang_w));
                if (px_w >= -0.26f && px_w <= 0.34f &&
                    ry_w >= (d_half_w - 0.02f) && ry_w <= (d_half_w + 0.28f) &&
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
                    float fit_th = atanf(slope);
                    float ry_zero = mean_y - slope * mean_x;
                    float err2 = 0.0f;
                    for (int i = 0; i < n_in; ++i) {
                      float res_w = in_y[i] - (ry_zero + slope * in_x[i]);
                      err2 += res_w * res_w;
                    }
                    float rms_err = sqrtf(err2 / (float) n_in);
                    float wall_odom_yaw = wrap_angle(lds_scan_odom_th - fit_th);
                    float prop_th = wrap_angle(odom_th - wall_odom_yaw);
                    if (rms_err <= 0.028f && fabsf(wrap_angle(prop_th - psi_wall)) <= 0.35f) {
                      has_lds_wall = true;
                      fit_ry_zero = ry_zero;
                      fit_slope = slope;
                      theta_wall = clampf(prop_th, -0.50f, 0.50f);
                      float dx_o = odom_x - lds_scan_odom_x;
                      float dy_o = odom_y - lds_scan_odom_y;
                      float lat_away = -dx_o * sinf(wall_odom_yaw) + dy_o * cosf(wall_odom_yaw);
                      float ry_center = ry_zero - slope * laser_x_offset;
                      float ry_front = ry_zero + slope * (d_front_x - laser_x_offset);
                      float gap_center = fmaxf(0.0f, ry_center * cosf(fit_th) - d_half_w + lat_away);
                      float gap_front = fmaxf(0.0f, ry_front * cosf(fit_th) - d_half_w + lat_away);
                      lds_center_gap_m = gap_center;
                      lds_front_gap_m = gap_front;
                      lds_right_gap_m = fminf(gap_center, gap_front);
                    }
                  }
                }
              }
              float step_x_max = turret_to_front_m() + 0.28f;
              float close_x_max = turret_to_front_m() + 0.14f;
              int fr_step_hits = 0;
              for (int deg = 0; deg < 360; deg += 2) {
                uint16_t dm = lds_dist_mm[deg];
                if (dm < 160 || dm > 5050) continue;
                float r = dm * 0.001f;
                float ang = deg * (3.14159265f / 180.0f);
                float px_raw = r * cosf(ang);
                float py_raw = r * sinf(ang);
                float fb_right_y = (px_raw > 0.14f) ? -(d_half_w - 0.022f) : -(d_half_w - 0.004f);
                if (px_raw > 0.05f && py_raw >= fb_right_y && py_raw <= (d_half_w + 0.010f)) {
                  bool on_right_wall = (has_lds_wall && py_raw < -0.05f && ((-py_raw) >= (fit_ry_zero + fit_slope * px_raw) - 0.025f));
                  if (!on_right_wall && px_raw < front_box_x) front_box_x = px_raw;
                }
                if ((deg >= 248 && deg <= 258) || (deg >= 294 && deg <= 302)) continue;
                float ang_w = ang - atan2f(lds_lat_offset_m, r);
                float px = r * cosf(ang_w);
                float py = r * sinf(ang_w);
                float ry_pt = -py;
                if (px >= 0.08f && px <= (turret_to_front_m() + 0.08f) &&
                    ry_pt >= (d_half_w - 0.045f) && ry_pt <= (d_half_w - 0.002f)) {
                  bool intr_hit = has_lds_wall
                      ? (ry_pt < (fit_ry_zero + fit_slope * px) - 0.022f)
                      : (ry_pt <= (d_half_w - 0.004f));
                  if (intr_hit) {
                    fr_intrude_hits++;
                  }
                }
                if (!fr_step_ahead && px >= 0.10f && px <= step_x_max &&
                    py >= -(d_half_w + 0.012f) && py <= -(d_half_w - 0.065f)) {
                  bool step_hit = has_lds_wall
                      ? (ry_pt < (fit_ry_zero + fit_slope * px) - 0.022f)
                      : (px <= close_x_max && py >= -(d_half_w - 0.004f));
                  if (step_hit) {
                    fr_step_hits++;
                    if (fr_step_hits >= 2) {
                      fr_step_ahead = true;
                    }
                  }
                }
              }
              bool near_end_wall = (along_rem <= 0.52f || d_goal <= 0.52f || front_box_x <= (turret_to_front_m() + 0.32f));
              fr_intrude = (!near_end_wall && fr_intrude_hits >= 2);
              if (near_end_wall) {
                fr_step_ahead = false;
              }
            }
            last_lds_wall_gap_mm = (has_lds_wall && lds_center_gap_m <= 0.45f)
                ? (lds_center_gap_m * 1000.0f)
                : -1.0f;
            bool right_graze_active = (side_graze_until_ms > 0 && now_ms < side_graze_until_ms && side_graze_dir > 0.0f);
            if (edge_graze_cushion_m > 0.0f && !right_graze_active) {
              edge_graze_cushion_m = fmaxf(0.0f, edge_graze_cushion_m - 0.0005f * dt);
            }
            float eff_psi = has_lds_wall ? theta_wall : psi_wall;
            float w_intr = clampf(2.0f * wrap_angle(0.22f - eff_psi), 0.0f, 0.24f);
            float w_step = clampf(1.8f * wrap_angle(0.16f - eff_psi), 0.0f, 0.18f);
            bool approaching_corner = (along_rem <= 0.16f || d_goal <= 0.16f || front_box_x <= (turret_to_front_m() + 0.15f));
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
                } else if (edge_graze_cushion_m <= 0.001f && along_rem > 0.06f && gap_m > 0.016f && gap_m < 0.035f) {
                  psi_des = -clampf(1.8f * (gap_m - 0.012f), 0.0f, 0.035f);
                }
                if (has_lds_wall && lds_front_gap_m < 0.008f) {
                  float psi_fc = clampf(4.5f * (0.008f - lds_front_gap_m), 0.0f, 0.16f);
                  if (psi_des < psi_fc) psi_des = psi_fc;
                }
                w_t = clampf(2.0f * wrap_angle(psi_des - eff_psi), -0.06f, 0.20f);
                prev_edge_gap_m = gap_m;
              } else {
                w_t = clampf(2.0f * wrap_angle(0.0f - eff_psi), -0.06f, 0.16f);
                prev_edge_gap_m = -1.0f;
              }
              if (fr_intrude) {
                w_t = fmaxf(w_t, w_intr);
                v_t = fminf(v_t, 0.075f);
              }
            } else if (!approaching_corner && d_goal > 0.07f && fabsf(herr) < 0.55f && wall_aligned_edge && front_box_x > (turret_to_front_m() + 0.045f)) {
              constexpr float TARGET_GAP_M = 0.011f;
              float target_gap_m = TARGET_GAP_M + edge_graze_cushion_m;
              bool suppress_wall_pull = (edge_hold_rem_m > 0.0f) || (cte > 0.08f && w_t > 0.02f);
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
                  psi_arc_cap = asinf(clampf((eff_center_gap - 0.008f) / (1.15f * d_front_x), 0.0f, 0.22f));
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
                    w_t = fmaxf(w_t, w_intr);
                    v_t = fminf(v_t, 0.075f);
                  } else if (fr_step_ahead) {
                    w_t = fmaxf(w_t, w_step);
                    v_t = fminf(v_t, 0.080f);
                  } else if (gap_m < 0.007f) {
                    w_t = fmaxf(w_t, 0.14f);
                    v_t = fminf(v_t, 0.08f);
                  } else if (gap_err < 0.0f && (!suppress_wall_pull || gap_m < 0.010f)) {
                    w_t = fmaxf(w_t, w_wall);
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
                    w_t = w_wall;
                  } else {
                    w_t = clampf(0.55f * w_t + 0.45f * w_wall, -0.34f, 0.34f);
                  }
                }
                v_t = clampf(v_t, 0.06f, EDGE_MAX_LIN_VEL);
              } else {
                prev_edge_gap_m = -1.0f;
                edge_psi_trim = 0.0f;
                if (fr_intrude) {
                  w_t = fmaxf(w_t, w_intr);
                  v_t = fminf(v_t, 0.075f);
                } else if (fr_step_ahead) {
                  w_t = fmaxf(w_t, w_step);
                  v_t = fminf(v_t, 0.080f);
                }
              }
            } else {
              prev_edge_gap_m = -1.0f;
              edge_psi_trim = 0.0f;
            }
          }
          if (last_lds_ms > 0 && (now_ms - last_lds_ms < (lds_tap_active ? 1200u : 2500u))) {
            bool clean_prof = is_clean_mode;
            float t_front = turret_to_front_m();
            float front_stop = (motion_profile == PROFILE_EDGE) ? (t_front + 0.010f)
                             : (clean_prof ? (t_front + 0.013f) : (t_front + 0.035f));
            float slow_start = clean_prof ? 0.50f : 0.44f;
            float half_w = clean_prof ? 0.155f : 0.175f;
            float look_s = clean_prof ? 0.45f : 0.75f;
            float eff_front = (motion_profile == PROFILE_EDGE && front_box_x < 9.0f)
                ? fminf(lds_front_m, front_box_x)
                : lds_front_m;

            if (eff_front < slow_start) {
              float cap = clampf(0.06f + 0.65f * (eff_front - front_stop), 0.06f, prof_max_v);
              if (v_t > cap) v_t = cap;
            }
            if (clean_prof && eff_front < 0.54f) {
              if (v_t > 0.11f) v_t = 0.11f;
            }
            if (!clean_prof) {
              if (lds_left_m < 0.24f && lds_right_m > 0.32f) {
                w_t = clampf(w_t - 0.16f, -MAX_ANG_VEL, MAX_ANG_VEL);
              } else if (lds_right_m < 0.24f && lds_left_m > 0.32f) {
                w_t = clampf(w_t + 0.16f, -MAX_ANG_VEL, MAX_ANG_VEL);
              }
            }

            float nom_clr = eval_arc_clearance(v_t, w_t, half_w, look_s);
            if (nom_clr < 0.005f && eff_front < (front_stop + 0.05f)) {
              static const float dw_cands[7] = {0.0f, 0.18f, -0.18f, 0.35f, -0.35f, 0.52f, -0.52f};
              float v_try = fminf(v_t, 0.12f);
              float best_w = w_t;
              float best_cost = 1e6f;
              bool found_clear = false;
              for (int i = 0; i < 7; ++i) {
                float w_cand = clampf(w_t + dw_cands[i], -MAX_ANG_VEL, MAX_ANG_VEL);
                float clr = eval_arc_clearance(v_try, w_cand, half_w, look_s);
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
                         !(side_graze_until_ms > 0 && now_ms < side_graze_until_ms && lds_front_m > (t_front + 0.025f)) &&
                         (obstacle_cooldown_ms == 0 || (now_ms - obstacle_cooldown_ms > 2000))) {
                obstacle_cooldown_ms = now_ms;
                ctrl_mode = MODE_IDLE;
                immediate_stop = true;
                emit_frame("#E OBSTACLE\x1A");
              }
            }
          }
          if (side_graze_until_ms > 0 && now_ms < side_graze_until_ms) {
            v_t = fminf(v_t, 0.068f);
            w_t = (side_graze_dir > 0.0f) ? fmaxf(w_t, 0.28f) : fminf(w_t, -0.28f);
          }
          float max_abs_w = fmaxf(fabsf(w_t), fabsf(w_cmd));
          if (max_abs_w < 0.10f) {
            horizon_s = 1.8f;
          } else if (max_abs_w < 0.25f) {
            horizon_s = 1.0f;
          } else {
            horizon_s = clampf(0.75f / (1.0f + 1.5f * max_abs_w), 0.40f, 0.65f);
          }
          if (!immediate_stop && d_goal < 0.45f) {
            horizon_s = fminf(horizon_s, fmaxf(0.28f, d_goal / fmaxf(0.06f, v_t)));
          }
          if (side_graze_until_ms > 0 && now_ms < side_graze_until_ms) {
            horizon_s = fminf(horizon_s, 0.45f);
          }
        }
      }
    }
  } else if (ctrl_mode == MODE_EDGE) {
    float step_d = hypotf(odom_x - edge_prev_ox, odom_y - edge_prev_oy);
    if (step_d < 0.5f) edge_traveled_m += step_d;
    edge_prev_ox = odom_x;
    edge_prev_oy = odom_y;
    bool loop_closed = (edge_traveled_m > 2.0f && hypotf(odom_x - edge_start_ox, odom_y - edge_start_oy) < 0.30f);
    if (edge_traveled_m >= edge_max_m || (edge_deadline_ms > 0 && now_ms >= edge_deadline_ms) || loop_closed) {
      ctrl_mode = MODE_IDLE;
      edge_corner_turning = false;
      edge_backoff_until_ms = 0;
      soft_stop = true;
      emit_frame("#E EDGE_DONE\x1A");
    } else if (now_ms < edge_backoff_until_ms) {
      return;
    } else {
      float d_right = 9.9f;
      float d_fr = 9.9f;
      float d_rr = 9.9f;
      float d_fcorner = 9.9f;
      float d_fl = 9.9f;
      for (int b = 52; b <= 55; ++b) {
        if (lds_ring[b] < d_right) d_right = lds_ring[b];
      }
      for (int b = 59; b <= 62; ++b) {
        if (lds_ring[b] < d_fr) d_fr = lds_ring[b];
      }
      for (int b = 45; b <= 48; ++b) {
        if (lds_ring[b] < d_rr) d_rr = lds_ring[b];
      }
      for (int b = 66; b <= 68; ++b) {
        if (lds_ring[b] < d_fcorner) d_fcorner = lds_ring[b];
      }
      for (int b = 4; b <= 9; ++b) {
        if (lds_ring[b] < d_fl) d_fl = lds_ring[b];
      }
      float front_min = lds_front_m;
      bool ir_ok = (wall_sensor_ms > 0 && (now_ms - wall_sensor_ms < 1500) &&
                    wall_sensor_mm >= fmaxf(0.0f, wall_sensor_zero_mm - 10.0f) &&
                    wall_sensor_mm <= (wall_sensor_zero_mm + 165.0f));
      bool lds_ok = (d_right <= 0.45f);
      float lds_gap = lds_ok ? fmaxf(0.0f, d_right - d_half_w) : -1.0f;
      last_lds_wall_gap_mm = lds_ok ? (lds_gap * 1000.0f) : -1.0f;
      bool has_wall = false;
      float gap_m = 0.010f;
      if (ir_ok && lds_ok) {
        float ir_gap = fmaxf(0.0f, (wall_sensor_mm - wall_sensor_zero_mm) * 0.001f);
        gap_m = fminf(ir_gap, lds_gap);
        has_wall = true;
      } else if (ir_ok) {
        gap_m = fmaxf(0.0f, (wall_sensor_mm - wall_sensor_zero_mm) * 0.001f);
        has_wall = true;
      } else if (lds_ok) {
        gap_m = lds_gap;
        has_wall = true;
      }
      float angle_err = (d_fr <= 0.65f && d_rr <= 0.65f)
          ? clampf(d_rr - d_fr, -0.15f, 0.15f)
          : 0.0f;
      if (!edge_corner_turning &&
          (front_min <= (turret_to_front_m() + 0.060f) ||
           d_fcorner <= (turret_to_fcorner_m() + 0.018f) ||
           (has_wall && gap_m < 0.06f && d_fl <= 0.260f))) {
        edge_corner_turning = true;
        edge_corner_turn_until_ms = now_ms + 450;
      }
      if (edge_corner_turning) {
        if (now_ms >= edge_corner_turn_until_ms && front_min > 0.36f && d_fcorner > 0.34f &&
            d_fl > 0.28f && (d_fr >= d_rr - 0.03f || d_fr > 0.45f)) {
          edge_corner_turning = false;
        } else {
          v_t = 0.0f;
          w_t = 0.60f;
          horizon_s = 0.95f;
          if (last_lds_ms > 0 && (now_ms - last_lds_ms < (lds_tap_active ? 1200u : 2500u))) {
            if (eval_arc_clearance(0.0f, 0.40f, d_half_w, 0.45f) < 0.010f &&
                eval_arc_clearance(-0.060f, 0.0f, d_half_w, 0.40f) >= 0.020f) {
              v_t = -0.060f;
              w_t = 0.12f;
              horizon_s = 0.40f;
            }
          }
        }
      }
      if (!edge_corner_turning) {
        if (edge_graze_cushion_m > 0.0f && (side_graze_until_ms == 0 || now_ms >= side_graze_until_ms || side_graze_dir <= 0.0f)) {
          edge_graze_cushion_m = fmaxf(0.0f, edge_graze_cushion_m - 0.0005f * dt);
        }
        if (has_wall) {
          w_t = clampf(1.8f * ((0.020f + edge_graze_cushion_m) - gap_m) + 1.2f * angle_err, -0.22f, 0.24f);
          v_t = (front_min < 0.46f || d_fcorner < 0.36f) ? 0.09f : EDGE_MAX_LIN_VEL;
          horizon_s = 1.80f;
          if (front_min < 0.60f) {
            horizon_s = fminf(horizon_s, fmaxf(0.65f, (front_min - 0.26f) / fmaxf(0.06f, v_t)));
          }
        } else {
          v_t = 0.09f;
          w_t = -0.26f;
          horizon_s = 1.50f;
        }
        if (side_graze_until_ms > 0 && now_ms < side_graze_until_ms) {
          v_t = fminf(v_t, 0.068f);
          w_t = (side_graze_dir > 0.0f) ? fmaxf(w_t, 0.28f) : fminf(w_t, -0.28f);
          horizon_s = fminf(horizon_s, 0.45f);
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

  // Apply slew-rate limits (allow responsive peel-away when very close to right wall while keeping normal turns/stops silky)
  float dv_max = MAX_LIN_ACCEL * dt;
  float dw_max = MAX_ANG_ACCEL * dt;
  if ((side_graze_until_ms > 0 && now_ms < side_graze_until_ms) ||
      (motion_profile == PROFILE_EDGE && w_t > w_cmd && prev_edge_gap_m >= 0.0f && prev_edge_gap_m < 0.011f)) {
    dw_max = (side_graze_until_ms > 0 && now_ms < side_graze_until_ms) ? (1.25f * dt) : (0.75f * dt);
  }
  v_cmd += clampf(v_t - v_cmd, -dv_max, dv_max);
  w_cmd += clampf(w_t - w_cmd, -dw_max, dw_max);
  if (rot_rem_yaw > 0.0f && rot_rem_yaw < 0.15f && fabsf(v_t) < 0.005f && fabsf(v_cmd) < 0.02f) {
    v_cmd = 0.0f;
    w_cmd = w_t;
  }
  if (v_cmd < -0.01f) {
    last_reverse_ms = now_ms;
  }

  if (ctrl_mode == MODE_IDLE && fabsf(v_cmd) < 0.015f && fabsf(w_cmd) < 0.03f) {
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
  if (ctrl_mode == MODE_ROTATE && spd < 18) spd = 18;
  if (spd < 18 && ctrl_mode != MODE_DOCK_BACK) spd = 18;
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

