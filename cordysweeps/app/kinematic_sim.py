# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Deterministic pre-run kinematic simulator for CordySweeps coverage plans."""

import math

import numpy as np

from coverage_planner import (
    DEFAULT_FRONT_X,
    DEFAULT_HALF_W,
    DEFAULT_REAR_R,
    _line_clear_on_mask,
    _wrap_angle,
    d_shape_min_clearance_m,
    has_wall_on_map,
)
from kinematic_sim_helpers import (
    build_sim_report,
    clamp as _clamp,
    find_carrot_point,
    load_sim_maps,
    percentile as _percentile,
    transit_between,
)


def _point_to_seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


class _KinematicRunner:
    """Replicates onboard ESP32 pure-pursuit, gentle slew rates, and #MOVE/#ROTATE primitives."""

    def __init__(
        self,
        obs_dist_m: np.ndarray,
        solid_obs: np.ndarray,
        safe_transit: np.ndarray,
        res: float,
        ox: float,
        oy: float,
        h: int,
        w: int,
        kin: dict,
    ):
        self.obs_dist_m = obs_dist_m
        self.solid_obs = solid_obs
        self.safe_transit = safe_transit
        self.res = res
        self.ox = ox
        self.oy = oy
        self.h = h
        self.w = w
        from chassis_geom import _opt_float, chassis_front_x_m, chassis_half_w_m, chassis_radius_m, chassis_rear_radius_m, normalize_chassis_shape, normalize_wall_sensor
        self.d_front_x = chassis_front_x_m(kin)
        self.d_half_w = chassis_half_w_m(kin)
        self.d_rear_r = chassis_rear_radius_m(kin)
        self.corner_r = _opt_float(kin, "corner_r", 0.018, lo=0.0, hi=0.5)
        self.chassis_shape = normalize_chassis_shape(kin)
        self.chassis_radius_m = chassis_radius_m(kin) if self.chassis_shape == "round" else None
        self.wall_sensor = normalize_wall_sensor(kin)
        self.x = 0.0
        self.y = 0.0
        self.th = 0.0
        self.vx = 0.0
        self.vth = 0.0
        self.t_s = 0.0
        self.dist_m = 0.0
        self.sim_path = []
        self.samples = []
        self.collisions = []
        self._last_col_xy = None
        self._last_col_t = -99.0

    def set_pose(self, x: float, y: float, th: float):
        self.x = float(x)
        self.y = float(y)
        self.th = _wrap_angle(float(th))
        self.sim_path.append([round(self.x, 3), round(self.y, 3), 0])

    def _should_log_collision(self) -> bool:
        if self._last_col_xy is None or (self.t_s - self._last_col_t) > 3.0:
            return True
        return math.hypot(self.x - self._last_col_xy[0], self.y - self._last_col_xy[1]) > 0.20

    def _maybe_record_collision(self, clr: float, phase: str, zid: str):
        if clr >= -0.015 or not self._should_log_collision():
            return
        self.collisions.append({
            "x": round(self.x, 3),
            "y": round(self.y, 3),
            "yaw_deg": round(math.degrees(self.th), 1),
            "clearance_cm": round(clr * 100.0, 1),
            "phase": phase,
            "zone_id": zid,
        })
        self._last_col_xy = (self.x, self.y)
        self._last_col_t = self.t_s

    def _far_from_last_path(self) -> bool:
        return math.hypot(self.x - self.sim_path[-1][0], self.y - self.sim_path[-1][1]) >= 0.05

    def _need_sim_path_pt(self) -> bool:
        return (not self.sim_path) or self._far_from_last_path()

    def _append_sim_path(self, active_clean: bool):
        if self._need_sim_path_pt():
            self.sim_path.append([round(self.x, 3), round(self.y, 3), int(bool(active_clean))])

    def _record_step(self, phase: str, zid: str, planned_seg: tuple, active_clean: bool):
        dev = _point_to_seg_dist(self.x, self.y, planned_seg[0], planned_seg[1], planned_seg[2], planned_seg[3])
        self.samples.append((self.x, self.y, dev * 100.0, phase, zid))
        clr = d_shape_min_clearance_m(
            self.x, self.y, self.th, self.obs_dist_m, self.res, self.ox, self.oy,
            self.h, self.w, self.d_front_x, self.d_half_w, self.d_rear_r,
            chassis_shape=self.chassis_shape, chassis_radius_m=self.chassis_radius_m, corner_r=self.corner_r,
        )
        self._maybe_record_collision(clr, phase, zid)
        self._append_sim_path(active_clean)

    def _step_dynamics(self, vt: float, wt: float, dt: float = 0.10):
        max_dv = 0.14 * dt
        max_dw = 0.42 * dt
        self.vx += _clamp(vt - self.vx, -max_dv, max_dv)
        self.vth += _clamp(wt - self.vth, -max_dw, max_dw)
        mid = self.th + 0.5 * self.vth * dt
        dx = self.vx * math.cos(mid) * dt
        dy = self.vx * math.sin(mid) * dt
        self.x += dx
        self.y += dy
        self.th = _wrap_angle(self.th + self.vth * dt)
        self.dist_m += math.hypot(dx, dy)
        self.t_s += dt

    def _rotate_tick(self, ty: float, phase: str, zid: str, planned_seg: tuple, active_clean: bool) -> bool:
        err = _wrap_angle(ty - self.th)
        if abs(err) < 0.025:
            self.vth = 0.0
            return True
        mag = _clamp(0.95 * abs(err), 0.07, 0.38)
        self._step_dynamics(0.0, mag if err >= 0.0 else -mag, dt=0.10)
        self._record_step(phase, zid, planned_seg, active_clean)
        return False

    def rotate_to(self, target_yaw: float, phase: str, zid: str, planned_seg: tuple, active_clean: bool = True):
        ty, self.vx, step, done = _wrap_angle(float(target_yaw)), 0.0, 0, False
        while (not done) and step < 160:
            done = self._rotate_tick(ty, phase, zid, planned_seg, active_clean)
            step += 1
        self.vx = self.vth = 0.0

    def _ir_wall_lost(self, stop_on_ir_falloff: bool, dist_m: float) -> bool:
        return stop_on_ir_falloff and dist_m < 0.0 and not has_wall_on_map(self.x, self.y, self.th, self.solid_obs, self.res, self.ox, self.oy, self.h, self.w, self.d_half_w, wall_sensor=self.wall_sensor)

    def _move_linear_tick(self, direction: float, target: float, sx: float, sy: float, speed_mps: float, phase: str, zid: str, planned_seg: tuple, stop_on_ir_falloff: bool, dist_m: float, active_clean: bool) -> bool:
        rem = target - math.hypot(self.x - sx, self.y - sy)
        if rem <= 0.015:
            return True
        spd = min(float(speed_mps), max(0.030, 0.45 * rem + 0.020))
        self._step_dynamics(direction * spd, 0.0, dt=0.10)
        self._record_step(phase, zid, planned_seg, active_clean)
        return self._ir_wall_lost(stop_on_ir_falloff, dist_m)

    def _move_linear_loop(self, direction: float, target: float, speed_mps: float, phase: str, zid: str, planned_seg: tuple, stop_on_ir_falloff: bool, dist_m: float, active_clean: bool):
        sx, sy, step, done = self.x, self.y, 0, False
        while (not done) and step < 150:
            done = self._move_linear_tick(direction, target, sx, sy, speed_mps, phase, zid, planned_seg, stop_on_ir_falloff, dist_m, active_clean)
            step += 1

    def move_linear(
        self, dist_m: float, speed_mps: float, phase: str, zid: str, planned_seg: tuple,
        stop_on_ir_falloff: bool = False, active_clean: bool = True,
    ):
        if abs(dist_m) < 0.015 or self._ir_wall_lost(stop_on_ir_falloff, dist_m):
            return
        self.vth = 0.0
        self._move_linear_loop(1.0 if dist_m >= 0.0 else -1.0, abs(float(dist_m)), speed_mps, phase, zid, planned_seg, stop_on_ir_falloff, dist_m, active_clean)
        self.vx = self.vth = 0.0

    def _is_edge_wall_leg(self, profile: str, phase: str, final_yaw) -> bool:
        return profile == "edge" and final_yaw is not None and phase != "edge_reengage"

    def _edge_plane_state(self, gx: float, gy: float, profile: str, phase: str, final_yaw):
        d_goal = math.hypot(gx - self.x, gy - self.y)
        if not self._is_edge_wall_leg(profile, phase, final_yaw):
            return d_goal, False, 0.0, False, d_goal, 0.0, False
        psi_wall = _wrap_angle(self.th - final_yaw)
        wall_aligned = abs(psi_wall) < 0.55
        fx_w, fy_w = math.cos(final_yaw), math.sin(final_yaw)
        along_rem, lat_err = (gx - self.x) * fx_w + (gy - self.y) * fy_w, -(gx - self.x) * fy_w + (gy - self.y) * fx_w
        reached = wall_aligned and along_rem <= 0.035 and abs(lat_err) <= 0.16 and d_goal <= 0.20
        return d_goal, True, psi_wall, wall_aligned, along_rem, lat_err, reached

    def _update_rotate_flag(self, rotating: bool, herr: float, near_edge_plane: bool) -> bool:
        if near_edge_plane:
            return False
        if rotating:
            return abs(herr) >= 0.18
        return abs(herr) > 0.90

    def _rotate_cmd(self, herr: float, profile: str) -> tuple:
        if abs(self.vx) > 0.03:
            return 0.0, 0.0
        max_r = 0.34 if profile in ("edge", "clean") else 0.40
        mag = _clamp(0.85 * abs(herr), 0.07, max_r)
        return 0.0, (mag if herr >= 0.0 else -mag)

    @staticmethod
    def _edge_end_cmd(vt: float, wt: float, d_goal: float, edge_state: tuple) -> tuple:
        edge_wall_leg, psi_wall, wall_aligned, along_rem = edge_state
        if edge_wall_leg and wall_aligned and (along_rem <= 0.18 or d_goal <= 0.18):
            return min(vt, _clamp(0.30 * max(0.0, along_rem) + 0.025, 0.040, 0.09)), _clamp(2.4 * _wrap_angle(0.0 - psi_wall), -0.14, 0.14)
        return vt, wt

    def _compute_polyline_cmd(self, lx, ly, herr, cte, d_goal, profile, rotating, edge_state):
        if rotating:
            return self._rotate_cmd(herr, profile)
        prof_max_v = {"edge": 0.12, "clean": 0.14}.get(profile, 0.22)
        l_eff = max(0.18, math.hypot(lx, ly))
        kappa = (2.0 * ly) / (l_eff * l_eff)
        vt = prof_max_v / (1.0 + 1.8 * abs(kappa) + 1.5 * max(0.0, cte - 0.06))
        min_v = 0.035 if d_goal < 0.25 else 0.06
        if d_goal < 0.55:
            vt = min(vt, max(min_v, 0.34 * d_goal + 0.020))
        vt = _clamp(vt, min_v, prof_max_v)
        max_w = 0.40 if profile in ("edge", "clean") else 0.50
        return self._edge_end_cmd(vt, _clamp(vt * kappa, -max_w, max_w), d_goal, edge_state)

    @staticmethod
    def _near_edge_plane(edge_leg: bool, aligned: bool, along_rem: float, lat_err: float) -> bool:
        return edge_leg and aligned and -0.05 < along_rem <= 0.22 and abs(lat_err) <= 0.22

    def _step_polyline(self, poly: list, gx: float, gy: float, idx_hint: int, base_la: float, arrive_r: float, profile: str, phase: str, zid: str, planned_seg: tuple, final_yaw, rotating: bool, active_clean: bool):
        d_goal, edge_leg, psi_wall, aligned, along_rem, lat_err, reached = self._edge_plane_state(gx, gy, profile, phase, final_yaw)
        if d_goal < arrive_r or reached:
            return None
        cx, cy, cte, idx_hint = find_carrot_point(poly, self.x, self.y, idx_hint, base_la)
        dx, dy, c, s = cx - self.x, cy - self.y, math.cos(self.th), math.sin(self.th)
        lx, ly = c * dx + s * dy, -s * dx + c * dy
        herr = math.atan2(ly, lx)
        rotating = self._update_rotate_flag(rotating, herr, self._near_edge_plane(edge_leg, aligned, along_rem, lat_err))
        vt, wt = self._compute_polyline_cmd(lx, ly, herr, cte, d_goal, profile, rotating, (edge_leg, psi_wall, aligned, along_rem))
        self._step_dynamics(vt, wt, dt=0.10)
        self._record_step(phase, zid, planned_seg, active_clean)
        return rotating, idx_hint

    @staticmethod
    def _polyline_params(profile: str) -> tuple:
        return (0.045, 0.26) if profile in ("edge", "clean") else (0.080, 0.40)

    def follow_polyline(self, poly: list, profile: str, phase: str, zid: str, planned_seg: tuple, active_clean: bool = True, final_yaw: float = None):
        if not poly:
            return
        gx, gy = float(poly[-1][0]), float(poly[-1][1])
        arrive_r, base_la = self._polyline_params(profile)
        nxt, step = (False, 0), 0
        while nxt is not None and step < 1200:
            nxt = self._step_polyline(poly, gx, gy, nxt[1], base_la, arrive_r, profile, phase, zid, planned_seg, final_yaw, nxt[0], active_clean)
            step += 1
        self.vx = self.vth = 0.0


def _step_edge_wp(runner: _KinematicRunner, prev_xy: tuple, wpt: dict, zid: str) -> tuple:
    act, ph = str(wpt.get("action") or "drive"), str(wpt.get("phase") or "edge")
    wx, wy, wyaw = float(wpt["x"]), float(wpt["y"]), float(wpt["yaw"])
    seg = (prev_xy[0], prev_xy[1], wx, wy)
    if act == "rotate":
        runner.rotate_to(wyaw, ph, zid, (prev_xy[0], prev_xy[1], prev_xy[0], prev_xy[1]), active_clean=True)
        return prev_xy
    if act == "reverse":
        runner.move_linear(-abs(float(wpt.get("dist_m", 0.10))), 0.06, ph, zid, seg, stop_on_ir_falloff=bool(wpt.get("stop_on_ir_falloff", False)), active_clean=True)
        return (wx, wy)
    runner.follow_polyline([prev_xy, (wx, wy)], "edge", ph, zid, seg, active_clean=True, final_yaw=wyaw)
    return (wx, wy)


def _run_edge_loop(runner: _KinematicRunner, maps: dict, loop_wps: list, zid: str):
    w0 = loop_wps[0]
    transit_between(runner, maps, float(w0["x"]), float(w0["y"]), zid)
    prev_xy = (float(w0["x"]), float(w0["y"]))
    for wpt in loop_wps[1:]:
        prev_xy = _step_edge_wp(runner, prev_xy, wpt, zid)


def _needs_stripe_transit(runner: _KinematicRunner, maps: dict, wx: float, wy: float) -> bool:
    if math.hypot(wx - runner.x, wy - runner.y) <= 0.45:
        return False
    h, res, ox, oy = maps["h"], maps["res"], maps["ox"], maps["oy"]
    r0, c0 = (h - 1) - (runner.y - oy) / res, (runner.x - ox) / res
    r1, c1 = (h - 1) - (wy - oy) / res, (wx - ox) / res
    return not _line_clear_on_mask(maps["safe_cells"], (r0, c0), (r1, c1))


def _advance_stripe_wp(runner: _KinematicRunner, maps: dict, prev_xy: tuple, sw: dict, zid: str) -> tuple:
    if str(sw.get("action") or "drive") == "rotate":
        runner.rotate_to(
            float(sw["yaw"]), str(sw.get("phase") or "stripe_turn"), zid,
            (prev_xy[0], prev_xy[1], prev_xy[0], prev_xy[1]), active_clean=True,
        )
        return prev_xy
    wx, wy = float(sw["x"]), float(sw["y"])
    if _needs_stripe_transit(runner, maps, wx, wy):
        transit_between(runner, maps, wx, wy, zid)
    else:
        runner.follow_polyline([prev_xy, (wx, wy)], "clean", "stripe", zid, (prev_xy[0], prev_xy[1], wx, wy), active_clean=True)
    return (wx, wy)


def _run_zone_stripes(runner: _KinematicRunner, maps: dict, stripes: list, zid: str):
    if not stripes:
        return
    sw0 = stripes[0]
    transit_between(runner, maps, float(sw0["x"]), float(sw0["y"]), zid)
    prev_xy = (float(sw0["x"]), float(sw0["y"]))
    for sw in stripes[1:]:
        prev_xy = _advance_stripe_wp(runner, maps, prev_xy, sw, zid)


def _zone_edge_loops(zp: dict) -> list:
    base = [zp["edge_waypoints"]] if zp.get("edge_waypoints") else []
    return base + [fl for fl in (zp.get("furniture_edge_waypoints") or []) if fl]


def _simulate_zone(runner: _KinematicRunner, maps: dict, zp: dict):
    zid = str(zp.get("zone_id") or "")
    for loop_wps in _zone_edge_loops(zp):
        _run_edge_loop(runner, maps, loop_wps, zid)
    _run_zone_stripes(runner, maps, zp.get("stripe_waypoints") or [], zid)


def simulate_plan(
    plan: dict, map_pgm: str, meta: dict, keepout_pgm: str = "", start_xy: tuple = (0.0, 0.0), start_yaw: float = 0.0, kinematics: dict = None,
) -> dict:
    """Deterministically simulate a coverage plan with static-map D-shape collision & deviation checks."""
    maps = load_sim_maps(map_pgm, meta, keepout_pgm=keepout_pgm)
    runner = _KinematicRunner(maps["obs_dist_m"], maps["solid_obs"], maps["safe_cells"], maps["res"], maps["ox"], maps["oy"], maps["h"], maps["w"], kinematics or {})
    runner.set_pose(float(start_xy[0]), float(start_xy[1]), float(start_yaw))
    for zp in plan.get("zone_plans") or []:
        _simulate_zone(runner, maps, zp)
    return build_sim_report(runner)
