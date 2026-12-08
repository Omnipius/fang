# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Deterministic pre-run kinematic simulator for Slugo Nav2 coverage plans."""

from collections import deque
import math
import os
import numpy as np
from PIL import Image

from coverage_planner import (
    NEATO_FRONT_X,
    NEATO_HALF_W,
    NEATO_REAR_R,
    _distance_from_obstacles,
    _line_clear_on_mask,
    _route_on_mask,
    _wrap_angle,
    d_shape_min_clearance_m,
    has_right_wall_on_map,
)


def _point_to_seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _percentile(sorted_vals: list, p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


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
        self.d_front_x = float(kin.get("d_front_x", NEATO_FRONT_X))
        self.d_half_w = float(kin.get("d_half_w", NEATO_HALF_W))
        self.d_rear_r = float(kin.get("d_rear_r", NEATO_REAR_R))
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

    def _record_step(self, phase: str, zid: str, planned_seg: tuple, active_clean: bool):
        dev = _point_to_seg_dist(self.x, self.y, planned_seg[0], planned_seg[1], planned_seg[2], planned_seg[3])
        self.samples.append((self.x, self.y, dev * 100.0, phase, zid))
        clr = d_shape_min_clearance_m(
            self.x,
            self.y,
            self.th,
            self.obs_dist_m,
            self.res,
            self.ox,
            self.oy,
            self.h,
            self.w,
            self.d_front_x,
            self.d_half_w,
            self.d_rear_r,
        )
        if clr < -0.015:
            far_enough = self._last_col_xy is None or math.hypot(self.x - self._last_col_xy[0], self.y - self._last_col_xy[1]) > 0.20
            if far_enough or (self.t_s - self._last_col_t) > 3.0:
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
        flag = 1 if active_clean else 0
        if not self.sim_path or math.hypot(self.x - self.sim_path[-1][0], self.y - self.sim_path[-1][1]) >= 0.05:
            self.sim_path.append([round(self.x, 3), round(self.y, 3), flag])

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

    def rotate_to(self, target_yaw: float, phase: str, zid: str, planned_seg: tuple, active_clean: bool = True):
        ty = _wrap_angle(float(target_yaw))
        self.vx = 0.0
        for _ in range(160):
            err = _wrap_angle(ty - self.th)
            if abs(err) < 0.025:
                self.vth = 0.0
                break
            mag = _clamp(0.95 * abs(err), 0.07, 0.38)
            wt = mag if err >= 0.0 else -mag
            self._step_dynamics(0.0, wt, dt=0.10)
            self._record_step(phase, zid, planned_seg, active_clean)
        self.vx = 0.0
        self.vth = 0.0

    def move_linear(
        self,
        dist_m: float,
        speed_mps: float,
        phase: str,
        zid: str,
        planned_seg: tuple,
        stop_on_ir_falloff: bool = False,
        active_clean: bool = True,
    ):
        if abs(dist_m) < 0.015:
            return
        if stop_on_ir_falloff and dist_m < 0.0:
            if not has_right_wall_on_map(self.x, self.y, self.th, self.solid_obs, self.res, self.ox, self.oy, self.h, self.w, self.d_half_w):
                return
        direction = 1.0 if dist_m >= 0.0 else -1.0
        target = abs(float(dist_m))
        traveled = 0.0
        sx, sy = self.x, self.y
        self.vth = 0.0
        for _ in range(150):
            traveled = math.hypot(self.x - sx, self.y - sy)
            rem = target - traveled
            if rem <= 0.015:
                break
            spd = min(float(speed_mps), max(0.030, 0.45 * rem + 0.020))
            self._step_dynamics(direction * spd, 0.0, dt=0.10)
            self._record_step(phase, zid, planned_seg, active_clean)
            if stop_on_ir_falloff and dist_m < 0.0:
                if not has_right_wall_on_map(self.x, self.y, self.th, self.solid_obs, self.res, self.ox, self.oy, self.h, self.w, self.d_half_w):
                    break
        self.vx = 0.0
        self.vth = 0.0

    def follow_polyline(self, poly: list, profile: str, phase: str, zid: str, planned_seg: tuple, active_clean: bool = True, final_yaw: float = None):
        if not poly:
            return
        gx, gy = float(poly[-1][0]), float(poly[-1][1])
        arrive_r = 0.045 if profile in ("edge", "clean") else 0.080
        rotating_in_place = False
        idx_hint = 0
        for _ in range(1200):
            d_goal = math.hypot(gx - self.x, gy - self.y)
            edge_wall_leg = (profile == "edge" and final_yaw is not None and phase != "edge_reengage")
            if edge_wall_leg:
                psi_wall = _wrap_angle(self.th - final_yaw)
                wall_aligned = abs(psi_wall) < 0.55
                fx_w, fy_w = math.cos(final_yaw), math.sin(final_yaw)
                along_rem = (gx - self.x) * fx_w + (gy - self.y) * fy_w
                lat_err = -(gx - self.x) * fy_w + (gy - self.y) * fx_w
                edge_plane_reached = (wall_aligned and along_rem <= 0.035 and abs(lat_err) <= 0.16 and d_goal <= 0.20)
            else:
                psi_wall, wall_aligned, along_rem, lat_err, edge_plane_reached = 0.0, False, d_goal, 0.0, False
            if d_goal < arrive_r or edge_plane_reached:
                break
            base_la = 0.26 if profile in ("edge", "clean") else 0.40
            # Pure pursuit carrot lookup
            if len(poly) == 1:
                cx, cy, cte = gx, gy, d_goal
            else:
                best_seg = min(max(0, idx_hint), len(poly) - 2)
                best_d2 = 1e9
                best_t = 0.0
                best_l = 0.0
                for si in range(max(0, idx_hint - 1), len(poly) - 1):
                    ax, ay = poly[si]
                    bx, by = poly[si + 1]
                    vx, vy = bx - ax, by - ay
                    s2 = vx * vx + vy * vy
                    t = _clamp(((self.x - ax) * vx + (self.y - ay) * vy) / s2, 0.0, 1.0) if s2 > 1e-8 else 0.0
                    qx, qy = ax + t * vx, ay + t * vy
                    d2 = (self.x - qx) ** 2 + (self.y - qy) ** 2
                    if d2 < best_d2:
                        best_d2 = d2
                        best_seg = si
                        best_t = t
                        best_l = math.sqrt(s2)
                idx_hint = best_seg
                cte = math.sqrt(best_d2)
                la = _clamp(base_la - 0.55 * cte, 0.14, base_la)
                rem = la
                cx, cy = gx, gy
                rem_seg = best_l * (1.0 - best_t)
                if best_l > 1e-4 and rem <= rem_seg:
                    u = best_t + rem / best_l
                    cx = poly[best_seg][0] + u * (poly[best_seg + 1][0] - poly[best_seg][0])
                    cy = poly[best_seg][1] + u * (poly[best_seg + 1][1] - poly[best_seg][1])
                else:
                    rem -= rem_seg
                    for si in range(best_seg + 1, len(poly) - 1):
                        ax, ay = poly[si]
                        bx, by = poly[si + 1]
                        sl = math.hypot(bx - ax, by - ay)
                        if sl > 1e-4 and rem <= sl:
                            u = rem / sl
                            cx = ax + u * (bx - ax)
                            cy = ay + u * (by - ay)
                            break
                        rem -= sl

            dx, dy = cx - self.x, cy - self.y
            c, s = math.cos(self.th), math.sin(self.th)
            lx = c * dx + s * dy
            ly = -s * dx + c * dy
            herr = math.atan2(ly, lx)
            near_edge_plane = (edge_wall_leg and wall_aligned and along_rem <= 0.22 and along_rem > -0.05 and abs(lat_err) <= 0.22)
            if near_edge_plane:
                rotating_in_place = False
            elif not rotating_in_place and abs(herr) > 0.90:
                rotating_in_place = True
            elif rotating_in_place and abs(herr) < 0.18:
                rotating_in_place = False

            if rotating_in_place:
                if abs(self.vx) > 0.03:
                    vt, wt = 0.0, 0.0
                else:
                    vt = 0.0
                    mag = _clamp(0.85 * abs(herr), 0.07, 0.34 if profile in ("edge", "clean") else 0.40)
                    wt = mag if herr >= 0.0 else -mag
            else:
                prof_max_v = 0.12 if profile == "edge" else (0.14 if profile == "clean" else 0.22)
                l_eff = max(0.18, math.hypot(lx, ly))
                kappa = (2.0 * ly) / (l_eff * l_eff)
                vt = prof_max_v / (1.0 + 1.8 * abs(kappa) + 1.5 * max(0.0, cte - 0.06))
                min_v = 0.035 if d_goal < 0.25 else 0.06
                if d_goal < 0.55:
                    vt = min(vt, max(min_v, 0.34 * d_goal + 0.020))
                vt = _clamp(vt, min_v, prof_max_v)
                max_w = 0.40 if profile in ("edge", "clean") else 0.50
                wt = _clamp(vt * kappa, -max_w, max_w)
                if edge_wall_leg and wall_aligned and (along_rem <= 0.18 or d_goal <= 0.18):
                    vt = min(vt, _clamp(0.30 * max(0.0, along_rem) + 0.025, 0.040, 0.09))
                    wt = _clamp(2.4 * _wrap_angle(0.0 - psi_wall), -0.14, 0.14)
            self._step_dynamics(vt, wt, dt=0.10)
            self._record_step(phase, zid, planned_seg, active_clean)
        self.vx = 0.0
        self.vth = 0.0


def simulate_plan(
    plan: dict,
    map_pgm: str,
    meta: dict,
    keepout_pgm: str = "",
    start_xy: tuple = (0.0, 0.0),
    start_yaw: float = 0.0,
    kinematics: dict = None,
) -> dict:
    """Deterministically simulate a coverage plan with static-map D-shape collision & deviation checks."""
    res = float(meta["resolution"])
    ox, oy = float(meta["origin"][0]), float(meta["origin"][1])
    with Image.open(map_pgm) as im:
        arr = np.array(im.convert("L"))
    h, w = arr.shape
    free = arr >= 230
    if keepout_pgm and os.path.exists(keepout_pgm):
        with Image.open(keepout_pgm) as kim:
            ko = np.array(kim.convert("L"))
        if ko.shape == arr.shape:
            free = free & (ko >= 230)

    raw_obs = ~free
    # Connected components >= 0.14 m^2 are solid structural walls/furniture for IR wall checks
    obs_vis = np.zeros_like(raw_obs, dtype=bool)
    solid_obs = np.zeros_like(raw_obs, dtype=bool)
    oy_xs = np.where(raw_obs)
    for r0, c0 in zip(oy_xs[0].tolist(), oy_xs[1].tolist()):
        if obs_vis[r0, c0]:
            continue
        comp = [(r0, c0)]
        obs_vis[r0, c0] = True
        q_obs = deque([(r0, c0)])
        while q_obs:
            cr, cc = q_obs.popleft()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and raw_obs[nr, nc] and not obs_vis[nr, nc]:
                        obs_vis[nr, nc] = True
                        comp.append((nr, nc))
                        q_obs.append((nr, nc))
        if len(comp) * res * res >= 0.14:
            for cr, cc in comp:
                solid_obs[cr, cc] = True

    obs_dist_m = np.maximum(0.0, (_distance_from_obstacles(raw_obs, max_dist=12.0) - 0.5) * res)
    safe_cells = obs_dist_m >= 0.175

    def to_rc(wx: float, wy: float) -> tuple:
        return (h - 1) - (wy - oy) / res, (wx - ox) / res

    def to_xy(rr: float, cc: float) -> tuple:
        return (ox + cc * res, oy + (h - 1 - rr) * res)

    def transit_to(runner: _KinematicRunner, gx: float, gy: float, zid: str):
        ax, ay = runner.x, runner.y
        r0, c0 = to_rc(ax, ay)
        r1, c1 = to_rc(gx, gy)
        if _line_clear_on_mask(safe_cells, (r0, c0), (r1, c1)):
            poly = [(ax, ay), (gx, gy)]
        else:
            chain = _route_on_mask(safe_cells, (r0, c0), (r1, c1))
            poly = [to_xy(rr, cc) for rr, cc in chain]
        for p1, p2 in zip(poly[:-1], poly[1:]):
            runner.follow_polyline([p1, p2], "transit", "transit", zid, (p1[0], p1[1], p2[0], p2[1]), active_clean=False)

    runner = _KinematicRunner(obs_dist_m, solid_obs, safe_cells, res, ox, oy, h, w, kinematics or {})
    runner.set_pose(float(start_xy[0]), float(start_xy[1]), float(start_yaw))

    for zp in plan.get("zone_plans") or []:
        zid = str(zp.get("zone_id") or "")
        edge_loops = []
        if zp.get("edge_waypoints"):
            edge_loops.append(zp["edge_waypoints"])
        for fl in zp.get("furniture_edge_waypoints") or []:
            if fl:
                edge_loops.append(fl)

        for loop_wps in edge_loops:
            w0 = loop_wps[0]
            transit_to(runner, float(w0["x"]), float(w0["y"]), zid)
            prev_xy = (float(w0["x"]), float(w0["y"]))
            for wpt in loop_wps[1:]:
                act = str(wpt.get("action") or "drive")
                ph = str(wpt.get("phase") or "edge")
                wx, wy, wyaw = float(wpt["x"]), float(wpt["y"]), float(wpt["yaw"])
                if act == "rotate":
                    runner.rotate_to(wyaw, ph, zid, (prev_xy[0], prev_xy[1], prev_xy[0], prev_xy[1]), active_clean=True)
                elif act == "reverse":
                    d_m = -abs(float(wpt.get("dist_m", 0.10)))
                    seg = (prev_xy[0], prev_xy[1], wx, wy)
                    runner.move_linear(
                        d_m,
                        0.06,
                        ph,
                        zid,
                        seg,
                        stop_on_ir_falloff=bool(wpt.get("stop_on_ir_falloff", False)),
                        active_clean=True,
                    )
                    prev_xy = (wx, wy)
                else:
                    seg = (prev_xy[0], prev_xy[1], wx, wy)
                    runner.follow_polyline([prev_xy, (wx, wy)], "edge", ph, zid, seg, active_clean=True, final_yaw=wyaw)
                    prev_xy = (wx, wy)

        stripes = zp.get("stripe_waypoints") or []
        if stripes:
            sw0 = stripes[0]
            transit_to(runner, float(sw0["x"]), float(sw0["y"]), zid)
            prev_xy = (float(sw0["x"]), float(sw0["y"]))
            for sw in stripes[1:]:
                act = str(sw.get("action") or "drive")
                if act == "rotate":
                    runner.rotate_to(
                        float(sw["yaw"]),
                        str(sw.get("phase") or "stripe_turn"),
                        zid,
                        (prev_xy[0], prev_xy[1], prev_xy[0], prev_xy[1]),
                        active_clean=True,
                    )
                    continue
                wx, wy = float(sw["x"]), float(sw["y"])
                if math.hypot(wx - runner.x, wy - runner.y) > 0.45:
                    # Check if straight line is clear; if crossing obstacle, route cleanly
                    if not _line_clear_on_mask(safe_cells, to_rc(runner.x, runner.y), to_rc(wx, wy)):
                        transit_to(runner, wx, wy, zid)
                        prev_xy = (wx, wy)
                        continue
                seg = (prev_xy[0], prev_xy[1], wx, wy)
                runner.follow_polyline([prev_xy, (wx, wy)], "clean", "stripe", zid, seg, active_clean=True)
                prev_xy = (wx, wy)

    devs = [s[2] for s in runner.samples]
    sorted_devs = sorted(devs)
    n = len(sorted_devs)
    return {
        "summary": {
            "dur_s": round(runner.t_s, 1),
            "dist_m": round(runner.dist_m, 2),
            "sample_count": n,
            "collisions": len(runner.collisions),
            "collision_events": runner.collisions[:20],
            "sim_mean_cm": round(sum(sorted_devs) / n, 1) if n else 0.0,
            "sim_p50_cm": round(_percentile(sorted_devs, 50), 1) if n else 0.0,
            "sim_p90_cm": round(_percentile(sorted_devs, 90), 1) if n else 0.0,
            "sim_p95_cm": round(_percentile(sorted_devs, 95), 1) if n else 0.0,
            "sim_max_cm": round(sorted_devs[-1], 1) if n else 0.0,
            "le5_pct": round(100.0 * sum(1 for v in sorted_devs if v <= 5.0) / n, 1) if n else 0.0,
            "le10_pct": round(100.0 * sum(1 for v in sorted_devs if v <= 10.0) / n, 1) if n else 0.0,
        },
        "sim_path": runner.sim_path,
    }
