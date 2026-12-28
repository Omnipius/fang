# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Python mirror of ESP32-C6 cordysweeps_bridge.h motion & edge wall controllers for SITL."""

import math

from .config import SimConfig, clamp, ensure_ros_stubs
from .esp_edge_modern import edge_wall_control_modern
from .esp_lds_fit import analyze_lds_wall
from .world_model import VirtualRobotPlant

ensure_ros_stubs()
from coverage_planner import _wrap_angle  # noqa: E402


def _closest_seg_proj(pts: list, mx: float, my: float) -> tuple:
    best_seg, best_d2, best_t, best_l = 0, 1e9, 0.0, 0.0
    for si in range(len(pts) - 1):
        ax, ay = float(pts[si][0]), float(pts[si][1])
        bx, by = float(pts[si + 1][0]), float(pts[si + 1][1])
        vx, vy = bx - ax, by - ay
        s2 = vx * vx + vy * vy
        t = clamp(((mx - ax) * vx + (my - ay) * vy) / s2, 0.0, 1.0) if s2 > 1e-8 else 0.0
        d2 = (mx - (ax + t * vx)) ** 2 + (my - (ay + t * vy)) ** 2
        if d2 < best_d2:
            best_seg, best_d2, best_t, best_l = si, d2, t, math.sqrt(s2)
    return best_seg, best_d2, best_t, best_l


def _walk_carrot_segs(pts: list, start_seg: int, rem: float, gx: float, gy: float) -> tuple:
    for si in range(start_seg, len(pts) - 1):
        ax, ay = float(pts[si][0]), float(pts[si][1])
        bx, by = float(pts[si + 1][0]), float(pts[si + 1][1])
        sl = math.hypot(bx - ax, by - ay)
        if sl > 1e-4 and rem <= sl:
            u = rem / sl
            return ax + u * (bx - ax), ay + u * (by - ay)
        rem -= sl
    return gx, gy


def _find_carrot(pts: list, mx: float, my: float, gx: float, gy: float, d_goal: float, base_la: float) -> tuple:
    if len(pts) == 1:
        return gx, gy, d_goal
    best_seg, best_d2, best_t, best_l = _closest_seg_proj(pts, mx, my)
    cte = math.sqrt(best_d2)
    rem = clamp(base_la - 0.55 * cte, 0.14, base_la)
    rem_seg = best_l * (1.0 - best_t)
    if best_l > 1e-4 and rem <= rem_seg:
        u = best_t + rem / best_l
        ax, ay = float(pts[best_seg][0]), float(pts[best_seg][1])
        bx, by = float(pts[best_seg + 1][0]), float(pts[best_seg + 1][1])
        return ax + u * (bx - ax), ay + u * (by - ay), cte
    cx, cy = _walk_carrot_segs(pts, best_seg + 1, rem - rem_seg, gx, gy)
    return cx, cy, cte


class VirtualEspController:
    """Faithful Python mirror of ESP32-C6 cordysweeps_bridge.h motion & edge wall controllers."""

    def __init__(self, plant: VirtualRobotPlant, cfg: SimConfig):
        self.plant = plant
        self.cfg = cfg
        self.tf_x = 0.0
        self.tf_y = 0.0
        self.tf_yaw = 0.0
        self.lds_ring = [9.9] * 72
        self.lds_ranges = None
        self.has_lds = False
        self.lds_scan_odom_x = 0.0
        self.lds_scan_odom_y = 0.0
        self.lds_scan_odom_th = 0.0
        self.wall_sensor_mm = 255.0
        self.prev_edge_gap_m = -1.0
        self.edge_psi_trim = 0.0
        self.edge_graze_cushion_m = 0.0
        self.side_graze_until_s = 0.0
        self.side_graze_dir = 0.0
        self.side_graze_count = 0
        self.side_graze_window_s = 0.0
        self.side_graze_last_mask = 0
        self.side_graze_emit_s = -1.0
        self.edge_hold_rem_m = 0.0
        self.edge_hold_ox = 0.0
        self.edge_hold_oy = 0.0
        self.motion_profile = "transit"
        self.rotating_in_place = False

    def _is_new_graze_ep(self, t_s: float) -> bool:
        return (
            self.side_graze_until_s == 0.0
            or t_s >= self.side_graze_until_s
            or (self.side_graze_emit_s >= 0.0 and (t_s - self.side_graze_emit_s) >= 0.45)
        )

    def _apply_right_graze(self, new_ep: bool):
        self.edge_psi_trim = max(0.0, self.edge_psi_trim)
        if new_ep:
            self.edge_graze_cushion_m = min(0.012, self.edge_graze_cushion_m + 0.004)

    def _reset_graze_window(self, bmask: int, t_s: float):
        if self.side_graze_window_s == 0.0 or (t_s - self.side_graze_window_s) > 2.5 or bmask != self.side_graze_last_mask:
            self.side_graze_count, self.side_graze_window_s, self.side_graze_last_mask = 0, t_s, bmask

    def _bump_graze_count(self, new_ep: bool):
        if new_ep and self.side_graze_count < 255:
            self.side_graze_count += 1

    def _record_graze_emit(self, t_s: float):
        if self.side_graze_emit_s < 0.0 or (t_s - self.side_graze_emit_s) >= 0.45:
            self.side_graze_emit_s = t_s

    def on_bumper_mask(self, bmask: int, t_s: float) -> bool:
        """Mirror ESP32-C6 parse_bumpers() side-graze handling + adaptive cushion."""
        if bmask not in (1, 8):
            return False
        self._reset_graze_window(bmask, t_s)
        new_ep = self._is_new_graze_ep(t_s)
        self._bump_graze_count(new_ep)
        if self.side_graze_count > 2:
            self.side_graze_until_s = 0.0
            return False
        self.side_graze_until_s = t_s + 0.55
        self.side_graze_dir = 1.0 if bmask == 8 else -1.0
        if bmask == 8:
            self._apply_right_graze(new_ep)
        self._record_graze_emit(t_s)
        return True

    def set_tf(self, tx: float, ty: float, tyaw: float):
        self.tf_x = float(tx)
        self.tf_y = float(ty)
        self.tf_yaw = _wrap_angle(float(tyaw))

    def est_pose(self) -> tuple:
        c, s = math.cos(self.tf_yaw), math.sin(self.tf_yaw)
        ox, oy, oth = self.plant.odom_x, self.plant.odom_y, self.plant.odom_th
        return (
            self.tf_x + c * ox - s * oy,
            self.tf_y + s * ox + c * oy,
            _wrap_angle(self.tf_yaw + oth),
        )

    def _edge_approaching_corner(self, fit: dict, along_rem: float, d_goal: float, mid_goal: bool) -> bool:
        near_goal = (not mid_goal) and (along_rem <= 0.16 or d_goal <= 0.16)
        return near_goal or fit["front_box_x"] <= (self.cfg.turret_to_front_m + 0.15)

    def _edge_in_straight(self, fit: dict, approaching: bool, d_goal: float, herr: float, psi_wall: float) -> bool:
        if approaching or d_goal <= 0.07:
            return False
        return abs(herr) < 0.55 and abs(psi_wall) < 0.65 and fit["front_box_x"] > (self.cfg.turret_to_front_m + 0.045)

    def _edge_wall_control(self, psi_wall: float, wall_aligned: bool, along_rem: float, d_goal: float, herr: float, cte: float, vt: float, wt: float, mid_goal: bool = False) -> tuple:
        fit = analyze_lds_wall(self, psi_wall, along_rem, d_goal)
        approaching = self._edge_approaching_corner(fit, along_rem, d_goal, mid_goal)
        in_straight = self._edge_in_straight(fit, approaching, d_goal, herr, psi_wall)
        ctx = {"psi_wall": psi_wall, "wall_aligned": wall_aligned, "along_rem": along_rem, "cte": cte, "approaching_corner": approaching, "in_straight": in_straight}
        return edge_wall_control_modern(self, fit, ctx, vt, wt)

    def _arrive_radius(self, has_yaw: bool) -> float:
        is_clean = self.motion_profile in ("clean", "edge")
        if has_yaw or not is_clean:
            return 0.08
        return 0.020 if self.motion_profile == "edge" else 0.040

    @staticmethod
    def _edge_goal_aligned_close(along_rem: float, lat_err: float, d_goal: float) -> bool:
        return along_rem <= 0.012 and abs(lat_err) <= 0.07 and d_goal <= 0.12

    def _goal_reached(self, d_goal: float, edge_wall_leg: bool, wall_aligned: bool, along_rem: float, lat_err: float, has_yaw: bool, mid_goal: bool = False) -> bool:
        if (not mid_goal) and edge_wall_leg and wall_aligned and self._edge_goal_aligned_close(along_rem, lat_err, d_goal):
            return True
        return d_goal < self._arrive_radius(has_yaw)

    def _update_rotate_state(self, near_edge_plane: bool, herr: float):
        if near_edge_plane:
            self.rotating_in_place = False
            return
        if not self.rotating_in_place:
            self.rotating_in_place = abs(herr) > 0.90
        elif abs(herr) < 0.18:
            self.rotating_in_place = False

    def _apply_graze_override(self, vt: float, wt: float) -> tuple:
        if 0.0 < self.side_graze_until_s and self.plant.t_s < self.side_graze_until_s:
            return min(vt, 0.068), (max(wt, 0.28) if self.side_graze_dir > 0.0 else min(wt, -0.28))
        return vt, wt

    def update_lds_heading_lock(self, fit: dict, deadband_rad: float = 0.007) -> float:
        """Apply optional onboard LDS wall-axis heading lock adjustment."""
        if not self.cfg.enable_heading_lock or not fit.get("has_lds_wall"):
            return 0.0
        err = _wrap_angle(float(fit.get("theta_wall", 0.0)))
        if abs(err) < deadband_rad:
            return 0.0
        return clamp(-0.25 * err, -0.02, 0.02)

    def _min_scan_clr_at(self, x: float, y: float) -> float:
        min_clr = 9.9
        for deg in range(0, 360, 10):
            r = float(self.lds_ranges[deg])
            if 0.16 <= r <= 1.2:
                a = math.radians(deg)
                min_clr = min(min_clr, math.hypot(r * math.cos(a) - x, r * math.sin(a) - y) - self.cfg.d_half_w)
        return min_clr

    def eval_arc_clearance(self, vt: float, wt: float, horizon_s: float = 0.35) -> float:
        """Estimate minimum forward/side clearance over a short constant-curvature rollout."""
        if not self.cfg.enable_arc_guard or not self.lds_ranges:
            return 9.9
        min_clr = 9.9
        x = y = th = 0.0
        dt = 0.05
        for _ in range(max(1, int(round(horizon_s / dt)))):
            x += vt * math.cos(th) * dt
            y += vt * math.sin(th) * dt
            th += wt * dt
            min_clr = min(min_clr, self._min_scan_clr_at(x, y))
        return min_clr

    @staticmethod
    def _seg_ref_yaw(pts: list, final_yaw: float) -> float:
        if len(pts) >= 2 and math.hypot(float(pts[1][0]) - float(pts[0][0]), float(pts[1][1]) - float(pts[0][1])) > 0.05:
            return math.atan2(float(pts[1][1]) - float(pts[0][1]), float(pts[1][0]) - float(pts[0][0]))
        return final_yaw

    def _path_lookahead(self, is_clean: bool) -> float:
        av = abs(self.plant.vx)
        if is_clean:
            return clamp(0.22 + 0.25 * av, 0.22, 0.30)
        return clamp(0.36 + 0.45 * av, 0.34, 0.48)

    @staticmethod
    def _near_edge_plane(edge_wall_leg: bool, wall_aligned: bool, along_rem: float, lat_err: float) -> bool:
        return edge_wall_leg and wall_aligned and -0.05 < along_rem <= 0.22 and abs(lat_err) <= 0.22

    def _drive_from_carrot(self, lx: float, ly: float, d_goal: float, cte: float, ctx: dict) -> tuple:
        vt, wt = self._compute_drive_cmd(lx, ly, d_goal, cte, ctx["is_clean"], mid_goal=ctx["mid_goal"])
        if self.motion_profile == "edge":
            self._tick_edge_hold()
            vt, wt = self._edge_wall_control(ctx["psi_wall"], ctx["wall_aligned"], ctx["along_rem"], d_goal, ctx["herr"], cte, vt, wt, mid_goal=ctx["mid_goal"])
        return (False, *self._apply_graze_override(vt, wt))

    def compute_path_cmd(self, pts: list, final_yaw: float, has_yaw: bool, mid_goal: bool = False) -> tuple:
        """Compute one ESP32 MODE_PATH tick (reached, vt, wt)."""
        mx, my, mth = self.est_pose()
        gx, gy = float(pts[-1][0]), float(pts[-1][1])
        d_goal = math.hypot(gx - mx, gy - my)
        edge_wall_leg = self.motion_profile == "edge" and not has_yaw
        psi_wall = _wrap_angle(mth - self._seg_ref_yaw(pts, final_yaw))
        wall_aligned = abs(psi_wall) < 0.55
        fx_w, fy_w = math.cos(final_yaw), math.sin(final_yaw)
        along_rem, lat_err = (gx - mx) * fx_w + (gy - my) * fy_w, -(gx - mx) * fy_w + (gy - my) * fx_w
        if self._goal_reached(d_goal, edge_wall_leg, wall_aligned, along_rem, lat_err, has_yaw, mid_goal=mid_goal):
            self.rotating_in_place = False
            return True, 0.0, 0.0
        is_clean = self.motion_profile in ("clean", "edge")
        cx, cy, cte = _find_carrot(pts, mx, my, gx, gy, d_goal, self._path_lookahead(is_clean))
        c, s = math.cos(mth), math.sin(mth)
        lx, ly = c * (cx - mx) + s * (cy - my), -s * (cx - mx) + c * (cy - my)
        herr = math.atan2(ly, lx)
        self._update_rotate_state(self._near_edge_plane(edge_wall_leg, wall_aligned, along_rem, lat_err), herr)
        if self.rotating_in_place:
            return self._rotate_in_place_cmd(herr, is_clean)
        ctx = {"is_clean": is_clean, "mid_goal": mid_goal, "psi_wall": psi_wall, "wall_aligned": wall_aligned, "along_rem": along_rem, "herr": herr}
        return self._drive_from_carrot(lx, ly, d_goal, cte, ctx)

    def _rotate_in_place_cmd(self, herr: float, is_clean: bool) -> tuple:
        if abs(self.plant.vx) > 0.03:
            return False, 0.0, 0.0
        mag = clamp(0.85 * abs(herr), 0.07, 0.34 if is_clean else 0.40)
        return False, 0.0, (mag if herr >= 0.0 else -mag)

    def _profile_max_v(self) -> float:
        if self.motion_profile == "edge":
            return 0.12
        return 0.14 if self.motion_profile == "clean" else 0.22

    @staticmethod
    def _cap_approach_v(vt: float, d_goal: float, min_v: float, mid_goal: bool) -> float:
        slow_r = 0.25 if mid_goal else 0.55
        if d_goal < slow_r:
            return min(vt, max(min_v, 0.34 * d_goal + 0.020))
        return vt

    def _compute_drive_cmd(self, lx: float, ly: float, d_goal: float, cte: float, is_clean: bool, mid_goal: bool = False) -> tuple:
        prof_max_v = self._profile_max_v()
        l_eff = max(0.16, math.hypot(lx, ly))
        kappa = (2.0 * ly) / (l_eff * l_eff)
        vt = prof_max_v / (1.0 + 1.8 * abs(kappa) + 1.5 * max(0.0, cte - 0.06))
        min_v = 0.035 if d_goal < 0.25 else 0.06
        vt = clamp(self._cap_approach_v(vt, d_goal, min_v, mid_goal), min_v, prof_max_v)
        max_w = 0.40 if is_clean else 0.50
        return vt, clamp(vt * kappa, -max_w, max_w)

    def _tick_edge_hold(self):
        if self.edge_hold_rem_m > 0.0:
            dh = math.hypot(self.plant.odom_x - self.edge_hold_ox, self.plant.odom_y - self.edge_hold_oy)
            self.edge_hold_ox = self.plant.odom_x
            self.edge_hold_oy = self.plant.odom_y
            self.edge_hold_rem_m = max(0.0, self.edge_hold_rem_m - dh)
