# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Physical world occupancy model and differential-drive robot plant for SITL."""

import math
import os

import numpy as np
from PIL import Image

from .config import SimConfig, clamp, ensure_ros_stubs

ensure_ros_stubs()
from coverage_planner import _distance_from_obstacles, _wrap_angle  # noqa: E402


def _bin_lds_ring(ranges_list: list) -> list:
    lds_ring = [9.9] * 72
    for b in range(72):
        vals = [ranges_list[b * 5 + k] for k in range(5) if 0.14 <= ranges_list[b * 5 + k] <= 4.8]
        if vals:
            lds_ring[b] = min(vals)
    return lds_ring


class WorldModel:
    """Separates the 0.05m static planning map from the 0.025m true physical world."""

    def __init__(self, map_pgm: str, meta: dict, keepout_pgm: str = "", cfg: SimConfig = None):
        self.cfg = cfg or SimConfig()
        self.map_pgm = map_pgm
        self.keepout_pgm = keepout_pgm
        self.res = float(meta["resolution"])
        self.ox = float(meta["origin"][0])
        self.oy = float(meta["origin"][1])
        self._load_static_map(map_pgm, keepout_pgm)
        self._build_world_grids()
        self._init_ray_and_bumper_tables()

    def _load_static_map(self, map_pgm: str, keepout_pgm: str):
        with Image.open(map_pgm) as im:
            arr = np.array(im.convert("L"))
        self.arr = arr
        self.h, self.w = arr.shape
        self.occ = arr < 100
        self.free = arr >= 230
        self.smap_dmap = np.minimum(1.5, _distance_from_obstacles(self.occ, max_dist=32.0) * self.res).astype(np.float32)
        self.keepout_occ = self._load_keepout(keepout_pgm, arr.shape)
        self.smap = {
            "arr": self.arr,
            "pgm_path": map_pgm,
            "occ": self.occ,
            "free": self.free,
            "dist_map": self.smap_dmap,
            "res": self.res,
            "ox": self.ox,
            "oy": self.oy,
            "h": self.h,
            "w": self.w,
        }

    def _load_keepout(self, keepout_pgm: str, shape: tuple) -> np.ndarray:
        if not keepout_pgm or not os.path.exists(keepout_pgm):
            return np.zeros(shape, dtype=bool)
        with Image.open(keepout_pgm) as kim:
            ko = np.array(kim.convert("L"))
        return (ko < 230) if ko.shape == shape else np.zeros(shape, dtype=bool)

    def _build_world_grids(self):
        self.w_res = self.res * 0.5
        self.wh = self.h * 2
        self.ww = self.w * 2
        world_occ = np.repeat(np.repeat(self.occ, 2, axis=0), 2, axis=1)
        for item in self.cfg.extra_rects:
            self._stamp_rect(world_occ, float(item[0]), float(item[1]), float(item[2]), float(item[3]))
        for item in self.cfg.extra_circles:
            self._stamp_circle(world_occ, float(item[0]), float(item[1]), float(item[2]))
        world_bumper_occ = world_occ.copy()
        for item in self.cfg.low_obstacles:
            self._stamp_circle(world_bumper_occ, float(item[0]), float(item[1]), float(item[2]))
        self.world_occ = world_occ
        self.world_bumper_occ = world_bumper_occ
        self.world_dist_m = np.maximum(
            0.0, (_distance_from_obstacles(world_occ, max_dist=20.0) - 0.5) * self.w_res
        ).astype(np.float32)
        self.world_bumper_dist_m = np.maximum(
            0.0, (_distance_from_obstacles(world_bumper_occ, max_dist=20.0) - 0.5) * self.w_res
        ).astype(np.float32)

    def _stamp_rect(self, mask: np.ndarray, x0: float, y0: float, x1: float, y1: float):
        c0 = max(0, int(math.floor((min(x0, x1) - self.ox) / self.w_res)))
        c1 = min(self.ww - 1, int(math.ceil((max(x0, x1) - self.ox) / self.w_res)))
        r_hi = min(self.wh - 1, int(math.ceil((self.wh - 1) - (min(y0, y1) - self.oy) / self.w_res)))
        r_lo = max(0, int(math.floor((self.wh - 1) - (max(y0, y1) - self.oy) / self.w_res)))
        if r_lo <= r_hi and c0 <= c1:
            mask[r_lo : r_hi + 1, c0 : c1 + 1] = True

    def _stamp_circle(self, mask: np.ndarray, cx: float, cy: float, rad: float):
        pad = rad + self.w_res
        c0 = max(0, int(math.floor((cx - pad - self.ox) / self.w_res)))
        c1 = min(self.ww - 1, int(math.ceil((cx + pad - self.ox) / self.w_res)))
        r0 = max(0, int(math.floor((self.wh - 1) - (cy + pad - self.oy) / self.w_res)))
        r1 = min(self.wh - 1, int(math.ceil((self.wh - 1) - (cy - pad - self.oy) / self.w_res)))
        if r0 > r1 or c0 > c1:
            return
        rr, cc = np.meshgrid(np.arange(r0, r1 + 1), np.arange(c0, c1 + 1), indexing="ij")
        wx = self.ox + cc * self.w_res
        wy = self.oy + (self.wh - 1 - rr) * self.w_res
        mask[r0 : r1 + 1, c0 : c1 + 1] |= ((wx - cx) ** 2 + (wy - cy) ** 2) <= (rad * rad)

    def _init_ray_and_bumper_tables(self):
        self._ray_steps = np.arange(0.16, 4.62, self.w_res, dtype=np.float32)
        self._ray_rad = np.radians(np.arange(360, dtype=np.float32))
        self._bumper_zones = (
            (1, [(0.02 + 0.022 * k, self.cfg.d_half_w) for k in range(6)]),
            (2, [(self.cfg.d_front_x, 0.02 + 0.025 * k) for k in range(6)]),
            (4, [(self.cfg.d_front_x, -0.02 - 0.025 * k) for k in range(6)]),
            (8, [(0.02 + 0.022 * k, -self.cfg.d_half_w) for k in range(6)]),
        )
        self._perimeter_pts = (
            (self.cfg.d_front_x, 0.0),
            (self.cfg.d_front_x, 0.08),
            (self.cfg.d_front_x, -0.08),
            (self.cfg.d_front_x, self.cfg.d_half_w - 0.015),
            (self.cfg.d_front_x, -(self.cfg.d_half_w - 0.015)),
            (0.0, self.cfg.d_half_w),
            (0.0, -self.cfg.d_half_w),
            (-self.cfg.d_rear_r * 0.7, self.cfg.d_rear_r * 0.7),
            (-self.cfg.d_rear_r * 0.7, -self.cfg.d_rear_r * 0.7),
            (-self.cfg.d_rear_r, 0.0),
        )

    def world_dist_at(self, wx: float, wy: float, bumper: bool = False) -> float:
        cc = int(round((wx - self.ox) / self.w_res))
        rr = int(round((self.wh - 1) - (wy - self.oy) / self.w_res))
        if not (0 <= rr < self.wh and 0 <= cc < self.ww):
            return 0.0
        arr = self.world_bumper_dist_m if bumper else self.world_dist_m
        return float(arr[rr, cc])

    def _apply_lidar_effects(self, ranges: np.ndarray, has_hit: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self.cfg.lidar_noise_m > 0.0:
            noise = rng.normal(0.0, self.cfg.lidar_noise_m, size=360).astype(np.float32)
            ranges[has_hit] = np.clip(ranges[has_hit] + noise[has_hit], 0.14, 5.1)
        if self.cfg.lds_lat_offset_m != 0.0:
            r_safe = np.maximum(0.18, ranges)
            shift_deg = np.degrees(np.arctan2(self.cfg.lds_lat_offset_m, r_safe))
            src_deg = np.rint(np.arange(360, dtype=np.float32) - shift_deg).astype(np.int32) % 360
            ranges = ranges[src_deg]
        if self.cfg.lds_turret_post_bias_m > 0.0:
            ranges[250:259] = np.clip(ranges[250:259] + float(self.cfg.lds_turret_post_bias_m), 0.14, 5.1)
        return ranges

    def raycast_lidar(self, true_x: float, true_y: float, true_th: float, rng: np.random.Generator) -> tuple:
        """Raycast 360 deg LDS scan from true physical turret pose; returns (ranges_360, lds_ring_72)."""
        ca, sa = math.cos(true_th), math.sin(true_th)
        tx = true_x + ca * self.cfg.laser_x_offset - sa * self.cfg.laser_y_offset
        ty = true_y + sa * self.cfg.laser_x_offset + ca * self.cfg.laser_y_offset
        angs = true_th + self._ray_rad
        s = self._ray_steps[None, :]
        px = tx + s * np.cos(angs)[:, None]
        py = ty + s * np.sin(angs)[:, None]
        cc = np.rint((px - self.ox) / self.w_res).astype(np.int32)
        rr = (self.wh - 1) - np.rint((py - self.oy) / self.w_res).astype(np.int32)
        inb = (rr >= 0) & (rr < self.wh) & (cc >= 0) & (cc < self.ww)
        hits = (~inb) | self.world_occ[np.clip(rr, 0, self.wh - 1), np.clip(cc, 0, self.ww - 1)]
        has_hit = np.any(hits, axis=1)
        ranges = np.full(360, 5.2, dtype=np.float32)
        ranges[has_hit] = self._ray_steps[np.argmax(hits, axis=1)[has_hit]]
        ranges = self._apply_lidar_effects(ranges, has_hit, rng)
        ranges_list = [round(float(r), 4) for r in ranges]
        return ranges_list, _bin_lds_ring(ranges_list)

    def _ir_cell_hit(self, px: float, py: float) -> bool:
        cc = int(round((px - self.ox) / self.w_res))
        rr = int(round((self.wh - 1) - (py - self.oy) / self.w_res))
        return not (0 <= rr < self.wh and 0 <= cc < self.ww) or bool(self.world_occ[rr, cc])

    def _ir_reading_at_gap(self, gap_m: float, rng: np.random.Generator) -> float:
        if self.cfg.ir_min_dropout_mm > 0.0 and (gap_m * 1000.0) < self.cfg.ir_min_dropout_mm:
            return 255.0
        noise = float(rng.normal(0.0, self.cfg.ir_noise_mm)) if self.cfg.ir_noise_mm > 0 else 0.0
        return clamp(self.cfg.ir_zero_mm + gap_m * 1000.0 + noise, self.cfg.ir_zero_mm - 10.0, 255.0)

    def read_wall_ir(self, true_x: float, true_y: float, true_th: float, rng: np.random.Generator) -> float:
        """Simulate Sharp right-side IR sensor (mm) relative to right chassis face."""
        c, s = math.cos(true_th), math.sin(true_th)
        sx = true_x + c * self.cfg.ir_mount_x + s * self.cfg.d_half_w
        sy = true_y + s * self.cfg.ir_mount_x - c * self.cfg.d_half_w
        nx, ny = s, -c
        max_g = (self.cfg.ir_max_gap_mm + 20.0) * 0.001
        g = 0.0
        while g <= max_g:
            if self._ir_cell_hit(sx + g * nx, sy + g * ny):
                return self._ir_reading_at_gap(g, rng)
            g += 0.005
        return 255.0

    def _scan_bumper_zone(self, cx: float, cy: float, c: float, s: float, pts: list, min_clr: float) -> tuple:
        hit = False
        for lx, ly in pts:
            d = self.world_dist_at(cx + c * lx - s * ly, cy + s * lx + c * ly, bumper=True)
            if d < min_clr:
                min_clr = d
            if d <= 0.006:
                hit = True
                break
        return hit, min_clr

    def _min_perimeter_clr(self, cx: float, cy: float, c: float, s: float) -> float:
        return min(
            (self.world_dist_at(cx + c * lx - s * ly, cy + s * lx + c * ly, bumper=True) for lx, ly in self._perimeter_pts),
            default=9.9,
        )

    def check_bumper_mask(self, cx: float, cy: float, cth: float) -> tuple:
        """Return (bumper_bitmask, min_clearance_m) for D-shape body at pose (cx, cy, cth)."""
        c, s = math.cos(cth), math.sin(cth)
        bmask = 0
        min_clr = self._min_perimeter_clr(cx, cy, c, s)
        for bit, pts in self._bumper_zones:
            hit, min_clr = self._scan_bumper_zone(cx, cy, c, s, pts, min_clr)
            if hit:
                bmask |= bit
        return bmask, min_clr


class VirtualRobotPlant:
    """Physical chassis kinematics with wheel-scale mismatch, quantization, and bumper clamping."""

    def __init__(self, world: WorldModel, cfg: SimConfig, rng: np.random.Generator):
        self.world = world
        self.cfg = cfg
        self.rng = rng
        self.true_x = 0.0
        self.true_y = 0.0
        self.true_th = 0.0
        self.odom_x = 0.0
        self.odom_y = 0.0
        self.odom_th = 0.0
        self.vx = 0.0
        self.vth = 0.0
        self.t_s = 0.0
        self.dist_m = 0.0

    def reset_pose(self, x: float, y: float, th: float):
        self.true_x = float(x)
        self.true_y = float(y)
        self.true_th = _wrap_angle(float(th))
        self.odom_x = 0.0
        self.odom_y = 0.0
        self.odom_th = 0.0
        self.vx = 0.0
        self.vth = 0.0

    def _compute_wheel_deltas(self, dt: float) -> tuple:
        vL_cmd = self.vx - 0.5 * self.vth * self.cfg.wheel_base_m
        vR_cmd = self.vx + 0.5 * self.vth * self.cfg.wheel_base_m
        dL_enc = round(vL_cmd * dt * 1000.0) * 0.001
        dR_enc = round(vR_cmd * dt * 1000.0) * 0.001
        dL_phys = dL_enc / self.cfg.left_wheel_scale
        dR_phys = dR_enc / self.cfg.right_wheel_scale
        if abs(dR_enc - dL_enc) > 1e-4 and self.cfg.turn_slip_std > 0.0:
            slip = clamp(1.0 + float(self.rng.normal(0.0, self.cfg.turn_slip_std)), 0.85, 1.15)
            d_turn = 0.5 * (dR_phys - dL_phys) * slip
            d_lin = 0.5 * (dL_phys + dR_phys)
            dL_phys, dR_phys = d_lin - d_turn, d_lin + d_turn
        return dL_enc, dR_enc, dL_phys, dR_phys

    def step_physics(self, vt: float, wt: float, dt: float = None) -> tuple:
        """Advance plant by dt seconds. Returns (bmask, min_clr_m)."""
        dt = self.cfg.dt if dt is None else float(dt)
        self.vx += clamp(vt - self.vx, -self.cfg.max_lin_accel * dt, self.cfg.max_lin_accel * dt)
        self.vth += clamp(wt - self.vth, -self.cfg.max_ang_accel * dt, self.cfg.max_ang_accel * dt)
        dL_enc, dR_enc, dL_phys, dR_phys = self._compute_wheel_deltas(dt)

        ds_phys = 0.5 * (dL_phys + dR_phys)
        dth_phys = (dR_phys - dL_phys) / self.cfg.wheel_base_m
        mid_phys = self.true_th + 0.5 * dth_phys
        cand_x = self.true_x + ds_phys * math.cos(mid_phys)
        cand_y = self.true_y + ds_phys * math.sin(mid_phys)
        cand_th = _wrap_angle(self.true_th + dth_phys)

        _, cur_clr = self.world.check_bumper_mask(self.true_x, self.true_y, self.true_th)
        bmask, cand_clr = self.world.check_bumper_mask(cand_x, cand_y, cand_th)
        if bmask != 0 and cand_clr < cur_clr and cand_clr <= 0.006:
            self.vx = 0.0
            self.vth = 0.0
            self.t_s += dt
            return bmask, cand_clr

        self.true_x, self.true_y, self.true_th = cand_x, cand_y, cand_th
        self.dist_m += abs(ds_phys)
        ds_odom = 0.5 * (dL_enc + dR_enc)
        dth_odom = (dR_enc - dL_enc) / self.cfg.wheel_base_m
        mid_odom = self.odom_th + 0.5 * dth_odom
        self.odom_x += ds_odom * math.cos(mid_odom)
        self.odom_y += ds_odom * math.sin(mid_odom)
        self.odom_th = _wrap_angle(self.odom_th + dth_odom)
        self.t_s += dt
        return bmask, cand_clr
