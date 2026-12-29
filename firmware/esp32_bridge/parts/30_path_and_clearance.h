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
      ? fmaxf(0.05f, fmaxf(d_front_x, fmaxf(d_half_w, d_rear_r)) + (half_w - d_half_w))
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

