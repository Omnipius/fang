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

