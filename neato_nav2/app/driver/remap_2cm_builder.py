# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Distortion-free cardinal-aligned 2 cm multi-sensor map builder anchored to Chamfer poses."""

import io
import math
import threading

import numpy as np
from PIL import Image

from driver.remap_2cm_builder_helpers import (
    GRID_ATTR_NAMES,
    any_pad,
    apply_close_hits,
    barrier_contra_release,
    cached_meta_matches,
    carve_deskewed_pts,
    eval_yaw_delta,
    expand_single_grid,
    ir_sample_valid,
    is_ir_closer,
    is_ir_recessed,
    needed_pad,
    tilt_arrays_provided,
)


class Remap2cmBuilder:
    """Integrates tilt-filtered LiDAR scans into a 0.02 m/px log-odds grid in the map frame."""

    def __init__(self, resolution: float = 0.02, pad_m: float = 0.50):
        self.res = float(resolution)
        self.inv_res = 1.0 / self.res
        self.pad_m = float(pad_m)
        self.lock = threading.Lock()
        self.initialized = False
        self.ox = 0.0
        self.oy = 0.0
        self.w = 0
        self.h = 0
        self.log_odds = None
        self.obs_mask = None
        self.close_hits = None
        self.barrier_contra = None
        self.visited_mask = None
        self.ir_recessed_hits = None
        self.ir_passthrough_hits = None
        self.ir_closer_hits = None
        self.scan_count = 0

    def _alloc_grids(self, h: int, w: int):
        self.w = int(w)
        self.h = int(h)
        self.log_odds = np.zeros((self.h, self.w), dtype=np.float32)
        self.obs_mask = np.zeros((self.h, self.w), dtype=bool)
        self.close_hits = np.zeros((self.h, self.w), dtype=np.int32)
        self.barrier_contra = np.zeros((self.h, self.w), dtype=np.uint8)
        self.visited_mask = np.zeros((self.h, self.w), dtype=bool)
        self.ir_recessed_hits = np.zeros((self.h, self.w), dtype=np.uint16)
        self.ir_passthrough_hits = np.zeros((self.h, self.w), dtype=np.uint16)
        self.ir_closer_hits = np.zeros((self.h, self.w), dtype=np.uint16)

    def reset(self):
        """Clear all grids and reset dynamic bounds for a fresh post-calibration map."""
        with self.lock:
            self.initialized = False
            self.ox = self.oy = 0.0
            self.w = self.h = self.scan_count = 0
            self._cached_live_meta = None
            for name in ("log_odds", "obs_mask", "close_hits", "barrier_contra", "visited_mask", "ir_recessed_hits", "ir_passthrough_hits", "ir_closer_hits"):
                setattr(self, name, None)

    def ensure_initialized(self, smap: dict) -> bool:
        if self.initialized:
            return True
        if not smap or not all(k in smap for k in ("w", "h", "res", "ox", "oy")):
            return False
        s_res = float(smap["res"])
        s_ox, s_oy = float(smap["ox"]), float(smap["oy"])
        min_x = s_ox - self.pad_m
        min_y = s_oy - self.pad_m
        max_x = s_ox + float(smap["w"]) * s_res + self.pad_m
        max_y = s_oy + float(smap["h"]) * s_res + self.pad_m
        self.ox = round(min_x, 4)
        self.oy = round(min_y, 4)
        w = max(16, int(math.ceil((max_x - self.ox) * self.inv_res)))
        h = max(16, int(math.ceil((max_y - self.oy) * self.inv_res)))
        self._alloc_grids(h, w)
        self.scan_count = 0
        self.initialized = True
        return True

    @staticmethod
    def _clamp_pads(cur: int, p_lo: int, p_hi: int, max_dim: int) -> tuple:
        avail = max(0, max_dim - cur)
        tot = p_lo + p_hi
        if tot <= avail:
            return p_lo, p_hi
        if avail == 0:
            return 0, 0
        c_lo = min(p_lo, (avail * p_lo) // max(1, tot))
        return c_lo, min(p_hi, avail - c_lo)

    def _expand_arrays(self, pad_n: int, pad_s: int, pad_w: int, pad_e: int):
        max_dim = max(1600, int(round(32.0 * self.inv_res)))
        pad_s, pad_n = self._clamp_pads(self.h, pad_s, pad_n, max_dim)
        pad_w, pad_e = self._clamp_pads(self.w, pad_w, pad_e, max_dim)
        if not any_pad((pad_n, pad_s, pad_w, pad_e)):
            return False
        new_h, new_w = self.h + pad_n + pad_s, self.w + pad_w + pad_e
        r_sl, c_sl = slice(pad_n, pad_n + self.h), slice(pad_w, pad_w + self.w)
        for name in GRID_ATTR_NAMES:
            expand_single_grid(self, name, new_h, new_w, r_sl, c_sl)
        self.ox, self.oy = round(self.ox - pad_w * self.res, 4), round(self.oy - pad_s * self.res, 4)
        self.h, self.w = new_h, new_w
        return True

    def _in_world_bounds(self, x: float, y: float) -> bool:
        return (self.ox <= float(x) <= (self.ox + self.w * self.res)) and (self.oy <= float(y) <= (self.oy + self.h * self.res))

    def _alloc_initial_dynamic(self, x: float, y: float):
        half = 5.0 if self.res < 0.015 else 6.0
        self.ox = round(float(x) - half, 4)
        self.oy = round(float(y) - half, 4)
        side = max(16, int(round((2.0 * half) * self.inv_res)))
        self._alloc_grids(side, side)
        self.scan_count = 0
        self.initialized = True

    def _needed_pads(self, x: float, y: float, reach_m: float) -> tuple:
        margin = 0.50
        step_px = max(16, int(round((2.5 if self.res < 0.015 else 4.0) * self.inv_res)))
        fx, fy = float(x), float(y)
        return (
            needed_pad((fy + reach_m) > (self.oy + self.h * self.res - margin), step_px),
            needed_pad((fy - reach_m) < (self.oy + margin), step_px),
            needed_pad((fx - reach_m) < (self.ox + margin), step_px),
            needed_pad((fx + reach_m) > (self.ox + self.w * self.res - margin), step_px),
        )

    def _expand_or_in_bounds(self, x: float, y: float, pads: tuple) -> bool:
        return True if self._expand_arrays(*pads) else self._in_world_bounds(x, y)

    def ensure_dynamic_bounds(self, x: float, y: float, reach_m: float = 4.2) -> bool:
        """Initialize or expand the fine grid dynamically around robot pose (zero prior map)."""
        if not self.initialized:
            self._alloc_initial_dynamic(x, y)
            return True
        pads = self._needed_pads(x, y, reach_m)
        return self._expand_or_in_bounds(x, y, pads) if any(pads) else True

    def _polish_pose_2cm(self, rx: float, ry: float, rth: float, rs: np.ndarray, degs: np.ndarray, laser_x: float, laser_y: float) -> tuple:
        if self.scan_count < 15 or rs.size < 30:
            return rx, ry, rth
        sub = np.arange(0, rs.size, 3)
        rs_s = rs[sub]
        angs_rel = np.radians(degs[sub]).astype(np.float32)
        lx_r = laser_x + rs_s * np.cos(angs_rel)
        ly_r = laser_y + rs_s * np.sin(angs_rel)
        # Require at least 40 existing occupied cells nearby so early sparse rooms stay locked to Chamfer.
        base_cols = np.rint((rx + math.cos(rth) * lx_r - math.sin(rth) * ly_r - self.ox) * self.inv_res).astype(np.int32)
        base_rows = (self.h - 1) - np.rint((ry + math.sin(rth) * lx_r + math.cos(rth) * ly_r - self.oy) * self.inv_res).astype(np.int32)
        inb0 = (base_rows >= 0) & (base_rows < self.h) & (base_cols >= 0) & (base_cols < self.w)
        if int(np.sum(self.log_odds[base_rows[inb0], base_cols[inb0]] >= 1.2)) < 40:
            return rx, ry, rth
        return self._search_bounded_2cm(rx, ry, rth, lx_r, ly_r)

    def _score_pose_2cm(self, rx: float, ry: float, px: np.ndarray, py: np.ndarray) -> float:
        cols = np.rint((rx + px - self.ox) * self.inv_res).astype(np.int32)
        rows = (self.h - 1) - np.rint((ry + py - self.oy) * self.inv_res).astype(np.int32)
        inb = (rows >= 0) & (rows < self.h) & (cols >= 0) & (cols < self.w)
        return float(np.sum(np.clip(self.log_odds[rows[inb], cols[inb]], 0.0, 4.0))) if np.any(inb) else 0.0

    def _search_yaw_slice(self, rx: float, ry: float, ty: float, lx_r: np.ndarray, ly_r: np.ndarray, deltas: list, is_zero_yaw: bool):
        ca, sa = math.cos(ty), math.sin(ty)
        px, py = ca * lx_r - sa * ly_r, sa * lx_r + ca * ly_r
        scored = [eval_yaw_delta(self, rx, ry, ty, px, py, dx, dy, is_zero_yaw) for dx, dy in deltas]
        base_sc = next((sc for sc, _pose, is_org in scored if is_org), 0.0)
        best = max(scored, key=lambda item: item[0])
        return best[0], base_sc, best[1]

    @staticmethod
    def _best_yaw_slice(results: list):
        return max(results, key=lambda r: r[0])

    def _search_bounded_2cm(self, rx: float, ry: float, rth: float, lx_r: np.ndarray, ly_r: np.ndarray) -> tuple:
        step = self.res
        deltas = [(a, b) for a in (-step, 0.0, step) for b in (-step, 0.0, step)]
        results = [self._search_yaw_slice(rx, ry, rth + math.radians(dyaw_d), lx_r, ly_r, deltas, dyaw_d == 0) for dyaw_d in (-1, 0, 1)]
        base_sc, best = results[1][1], self._best_yaw_slice(results)
        return best[2] if (best[0] >= base_sc + 0.5) else (rx, ry, rth)

    def _apply_hits(self, tx: float, ty: float, rs: np.ndarray, cs: np.ndarray, ss: np.ndarray):
        hc = np.rint((tx + rs * cs - self.ox) * self.inv_res).astype(np.int32)
        hr = (self.h - 1) - np.rint((ty + rs * ss - self.oy) * self.inv_res).astype(np.int32)
        inb = (hr >= 0) & (hr < self.h) & (hc >= 0) & (hc < self.w)
        if not np.any(inb):
            return
        hr_i, hc_i, rs_i = hr[inb], hc[inb], rs[inb]
        w_hit = np.where(rs_i <= 2.20, 1.15, 0.65).astype(np.float32)
        np.add.at(self.log_odds, (hr_i, hc_i), w_hit)
        apply_close_hits(self, hr_i, hc_i, rs_i)
        self.obs_mask[hr_i, hc_i] = True

    def _stamp_visited(self, rx: float, ry: float, radius_m: float = 0.14):
        if self.visited_mask is None:
            return
        cr = int(round((rx - self.ox) * self.inv_res))
        rr = (self.h - 1) - int(round((ry - self.oy) * self.inv_res))
        rad = max(1, int(round(radius_m * self.inv_res)))
        r2 = rad * rad
        r0, r1 = max(0, rr - rad), min(self.h, rr + rad + 1)
        c0, c1 = max(0, cr - rad), min(self.w, cr + rad + 1)
        if r0 >= r1 or c0 >= c1:
            return
        yy, xx = np.ogrid[r0 - rr : r1 - rr, c0 - cr : c1 - cr]
        self.visited_mask[r0:r1, c0:c1] |= (yy * yy + xx * xx) <= r2

    def _inc_ir_cell(self, grid: np.ndarray, wx: float, wy: float):
        cc = int(round((wx - self.ox) * self.inv_res))
        rr = (self.h - 1) - int(round((wy - self.oy) * self.inv_res))
        if 0 <= rr < self.h and 0 <= cc < self.w:
            grid[rr, cc] = min(65535, int(grid[rr, cc]) + 1)

    @staticmethod
    def _is_ir_pt(g: float, rr: float) -> bool: return 0.0 <= g <= 40.0 and math.isfinite(rr) and rr >= 0.45

    def _classify_ir_hit(self, ir_gap_mm: float, lds_mm: float, right_range_m: float):
        if self._is_ir_pt(ir_gap_mm, right_range_m):
            return self.ir_passthrough_hits, ir_gap_mm
        if is_ir_recessed(ir_gap_mm, lds_mm):
            return self.ir_recessed_hits, lds_mm
        if is_ir_closer(ir_gap_mm, lds_mm):
            return self.ir_closer_hits, ir_gap_mm
        return None

    def _record_ir_hit(self, rx: float, ry: float, rth: float, ir_gap_mm: float, lds_mm: float, right_range_m: float, d_half_w: float, wall_sensor: str = "right"):
        side = str(wall_sensor or "right").strip().lower()
        if side == "none":
            return
        if (hit := self._classify_ir_hit(ir_gap_mm, lds_mm, right_range_m)) is not None:
            dist = d_half_w + hit[1] * 0.001
            sign = -1.0 if side == "left" else 1.0
            self._inc_ir_cell(hit[0], rx + sign * dist * math.sin(rth), ry - sign * dist * math.cos(rth))

    def record_ir_sample(
        self, rx: float, ry: float, rth: float, ir_mm: float, lds_mm: float,
        right_range_m: float = -1.0, wall_zero_mm: float = 0.0, d_half_w: float = 0.168,
        wall_sensor: str = "right",
    ):
        """Record zero-referenced side IR vs LIDAR discrepancies onto 2 cm grids."""
        if not ir_sample_valid(ir_mm):
            return
        ir_gap_mm = max(0.0, float(ir_mm) - float(wall_zero_mm))
        with self.lock:
            if not self.initialized or self.ir_recessed_hits is None:
                return
            self._record_ir_hit(float(rx), float(ry), float(rth), ir_gap_mm, float(lds_mm), float(right_range_m), float(d_half_w), wall_sensor=wall_sensor)

    def _barrier_stop_mask(self, fr_c: np.ndarray, fc_c: np.ndarray, inb: np.ndarray, steps: np.ndarray, reaches: np.ndarray) -> np.ndarray:
        close_bar = (self.close_hits[fr_c, fc_c] >= 2) & (self.log_odds[fr_c, fc_c] >= 1.8)
        pt_bar = (self.ir_passthrough_hits[fr_c, fc_c] >= 2) if self.ir_passthrough_hits is not None else False
        raw_bar = inb & (close_bar | pt_bar) & ((reaches[:, None] - steps[None, :]) > 0.35)
        if self.barrier_contra is None or not np.any(raw_bar):
            return raw_bar
        return barrier_contra_release(self, raw_bar, fr_c, fc_c)

    def _mask_carve_cells(self, fr: np.ndarray, fc: np.ndarray, inb: np.ndarray, mask: np.ndarray, steps: np.ndarray, stop_at_occ: bool, reaches: np.ndarray = None):
        fr_c = np.clip(fr, 0, self.h - 1)
        fc_c = np.clip(fc, 0, self.w - 1)
        if stop_at_occ:
            hit_occ = inb & (self.log_odds[fr_c, fc_c] >= 0.8)
            mask &= np.cumsum(hit_occ, axis=1) == 0
        elif reaches is not None:
            bar_hit = self._barrier_stop_mask(fr_c, fc_c, inb, steps, reaches)
            mask &= np.cumsum(bar_hit, axis=1) == 0
        sel = mask & inb
        if not np.any(sel):
            return np.empty(0, dtype=np.int32)
        ru, cu = fr[sel], fc[sel]
        far_step = np.broadcast_to(steps[None, :] > 1.50, sel.shape)[sel]
        protected = far_step & (self.close_hits[ru, cu] >= 2) & (self.log_odds[ru, cu] >= 1.2)
        keep = ~protected
        if not np.any(keep):
            return np.empty(0, dtype=np.int32)
        return np.unique(ru[keep] * self.w + cu[keep])

    def _carve_rays(self, tx: float, ty: float, reaches: np.ndarray, cs: np.ndarray, ss: np.ndarray, stop_at_occ: bool = False, min_range: float = 0.16):
        r_lo = max(0.05, float(min_range))
        if reaches.size == 0 or float(np.max(reaches)) < r_lo:
            return
        step_m = max(0.008, min(0.015, self.res * 0.85))
        steps = np.arange(max(0.05, r_lo - 0.02), float(np.max(reaches)), step_m, dtype=np.float32)
        if steps.size == 0:
            return
        mask = steps[None, :] <= reaches[:, None]
        fc = np.rint((tx + steps[None, :] * cs[:, None] - self.ox) * self.inv_res).astype(np.int32)
        fr = (self.h - 1) - np.rint((ty + steps[None, :] * ss[:, None] - self.oy) * self.inv_res).astype(np.int32)
        inb = (fr >= 0) & (fr < self.h) & (fc >= 0) & (fc < self.w)
        flat = self._mask_carve_cells(fr, fc, inb, mask, steps, stop_at_occ, reaches=reaches)
        if flat.size == 0:
            return
        ru, cu = flat // self.w, flat % self.w
        self.log_odds[ru, cu] -= 0.38
        self.obs_mask[ru, cu] = True

    def _integrate_deskewed_unlocked(self, px: float, py: float, pth: float, lx_r: np.ndarray, ly_r: np.ndarray, laser_x: float, laser_y: float, td_reaches, td_cs, td_ss, min_range: float = 0.16):
        self._stamp_visited(px, py)
        ca, sa = math.cos(pth), math.sin(pth)
        tx, ty = px + ca * laser_x - sa * laser_y, py + sa * laser_x + ca * laser_y
        if lx_r.size > 0:
            carve_deskewed_pts(self, px, py, ca, sa, tx, ty, lx_r, ly_r, min_range=min_range)
        if td_reaches.size > 0:
            self._carve_rays(tx, ty, td_reaches, td_cs, td_ss, stop_at_occ=True, min_range=min_range)
        np.clip(self.log_odds, -5.0, 8.0, out=self.log_odds)
        self.scan_count += 1

    def integrate_deskewed_scan(
        self, rx: float, ry: float, rth: float, lx_r: np.ndarray, ly_r: np.ndarray,
        laser_x: float = -0.0929, laser_y: float = -0.0007,
        tilt_dropped=None, clear_reach=None, min_range: float = 0.16,
    ) -> bool:
        """Integrate pre-deskewed base_link scan points into the dynamic 2 cm grid."""
        degs = np.arange(360, dtype=np.int32)
        td_reaches, td_cs, td_ss = self._tilt_clear_arrays(degs, rth, tilt_dropped, clear_reach)
        if lx_r.size < 12 and td_reaches.size < 4:
            return False
        with self.lock:
            if not self.ensure_dynamic_bounds(float(rx), float(ry)):
                return False
            self._integrate_deskewed_unlocked(float(rx), float(ry), float(rth), lx_r, ly_r, laser_x, laser_y, td_reaches, td_cs, td_ss, min_range=min_range)
            return True

    def _integrate_polar_unlocked(self, smap, rx: float, ry: float, rth: float, rs: np.ndarray, degs_v: np.ndarray, laser_x: float, laser_y: float, td_reaches, td_cs, td_ss, min_range: float = 0.16):
        px, py, pth = (rx, ry, rth) if smap is None else self._polish_pose_2cm(rx, ry, rth, rs, degs_v, laser_x, laser_y)
        self._stamp_visited(px, py)
        ca, sa = math.cos(pth), math.sin(pth)
        tx, ty = px + ca * laser_x - sa * laser_y, py + sa * laser_x + ca * laser_y
        angs = pth + np.radians(degs_v).astype(np.float32)
        cs, ss = np.cos(angs), np.sin(angs)
        r_lo = max(0.05, float(min_range))
        if rs.size > 0:
            self._carve_rays(tx, ty, np.maximum(r_lo, rs - 0.03), cs, ss, min_range=r_lo)
            self._apply_hits(tx, ty, rs, cs, ss)
        if td_reaches.size > 0:
            self._carve_rays(tx, ty, td_reaches, td_cs, td_ss, stop_at_occ=True, min_range=r_lo)
        np.clip(self.log_odds, -5.0, 8.0, out=self.log_odds)
        self.scan_count += 1

    def _ensure_bounds_for_smap(self, smap, rx: float, ry: float) -> bool:
        return self.ensure_dynamic_bounds(rx, ry) if smap is None else self.ensure_initialized(smap)

    @staticmethod
    def _polar_valid_enough(valid: np.ndarray, td_reaches: np.ndarray) -> bool:
        return int(np.sum(valid)) >= 12 or td_reaches.size >= 4

    def integrate_scan(self, smap: dict, ranges: list, rx: float, ry: float, rth: float, laser_x: float = -0.0929, laser_y: float = -0.0007, tilt_dropped=None, clear_reach=None, min_range: float = 0.16, max_range: float = 3.80) -> bool:
        if ranges is None or len(ranges) < 360:
            return False
        degs, r_arr = np.arange(360, dtype=np.int32), np.asarray(ranges[:360], dtype=np.float32)
        valid = np.isfinite(r_arr) & (r_arr >= float(min_range)) & (r_arr <= float(max_range))
        td_reaches, td_cs, td_ss = self._tilt_clear_arrays(degs, rth, tilt_dropped, clear_reach)
        if not self._polar_valid_enough(valid, td_reaches):
            return False
        with self.lock:
            if not self._ensure_bounds_for_smap(smap, float(rx), float(ry)):
                return False
            self._integrate_polar_unlocked(smap, float(rx), float(ry), float(rth), r_arr[valid], degs[valid], laser_x, laser_y, td_reaches, td_cs, td_ss, min_range=min_range)
            return True

    @staticmethod
    def _tilt_clear_arrays(degs: np.ndarray, rth: float, tilt_dropped, clear_reach) -> tuple:
        empty = np.empty(0, dtype=np.float32)
        if not tilt_arrays_provided(tilt_dropped, clear_reach):
            return empty, empty, empty
        td, cr = np.asarray(tilt_dropped[:360], dtype=bool), np.asarray(clear_reach[:360], dtype=np.float32)
        sel = td & np.isfinite(cr) & (cr >= 0.18)
        if not np.any(sel):
            return empty, empty, empty
        angs = float(rth) + np.radians(degs[sel]).astype(np.float32)
        return np.minimum(cr[sel], 2.20), np.cos(angs), np.sin(angs)

    def _crop_bounds(self):
        rows, cols = np.nonzero(self.obs_mask)
        return (
            max(0, int(rows.min()) - 12),
            min(self.h, int(rows.max()) + 13),
            max(0, int(cols.min()) - 12),
            min(self.w, int(cols.max()) + 13),
        )

    def _export_close_unlocked(self, bounds: tuple):
        if self.close_hits is None:
            return None
        r0, r1, c0, c1 = bounds
        return (self.close_hits[r0:r1, c0:c1] >= 2) & (self.log_odds[r0:r1, c0:c1] >= 1.0)

    def _export_raw_unlocked(self, bounds: tuple):
        r0, r1, c0, c1 = bounds
        lo = self.log_odds[r0:r1, c0:c1]
        om = self.obs_mask[r0:r1, c0:c1]
        raw = np.full(lo.shape, 205, dtype=np.uint8)
        raw[om & (lo <= -0.5)] = 254
        raw[lo >= 1.2] = 0
        crop_ox = round(self.ox + c0 * self.res, 4)
        crop_oy = round(self.oy + (self.h - r1) * self.res, 4)
        return raw, int(raw.shape[1]), int(raw.shape[0]), round(self.res, 4), crop_ox, crop_oy

    def export_raw_map_and_close_occ(self) -> tuple:
        with self.lock:
            if not self.initialized or not np.any(self.obs_mask):
                return None, None
            bounds = self._crop_bounds()
            return self._export_raw_unlocked(bounds), self._export_close_unlocked(bounds)

    def export_close_occ_mask(self):
        with self.lock:
            if not self.initialized or self.close_hits is None or not np.any(self.obs_mask):
                return None
            return self._export_close_unlocked(self._crop_bounds())

    def _export_aux_unlocked(self, bounds: tuple) -> dict:
        r0, r1, c0, c1 = bounds
        return {
            "close_occ": self._export_close_unlocked(bounds),
            "visited": self.visited_mask[r0:r1, c0:c1].copy() if self.visited_mask is not None else None,
            "ir_recessed": self.ir_recessed_hits[r0:r1, c0:c1].copy() if self.ir_recessed_hits is not None else None,
            "ir_passthrough": self.ir_passthrough_hits[r0:r1, c0:c1].copy() if self.ir_passthrough_hits is not None else None,
            "ir_closer": self.ir_closer_hits[r0:r1, c0:c1].copy() if self.ir_closer_hits is not None else None,
        }

    def export_snapshot(self):
        """Atomically export cropped raw map, close_occ, and aux multi-sensor grids under lock."""
        with self.lock:
            if not self.initialized or not np.any(self.obs_mask):
                return None
            bounds = self._crop_bounds()
            aux = self._export_aux_unlocked(bounds)
            return {"exported": self._export_raw_unlocked(bounds), "close_occ": aux["close_occ"], "aux_layers": aux}

    def export_aux_layers(self):
        with self.lock:
            if not self.initialized or not np.any(self.obs_mask):
                return None
            return self._export_aux_unlocked(self._crop_bounds())

    def _compute_live_meta_unlocked(self):
        if not np.any(self.obs_mask):
            return None
        r0, r1, c0, c1 = self._crop_bounds()
        meta = {
            "width": int(c1 - c0), "height": int(r1 - r0), "resolution": round(self.res, 4),
            "origin": [round(self.ox + c0 * self.res, 4), round(self.oy + (self.h - r1) * self.res, 4), 0.0],
        }
        self._cached_live_meta = (self.scan_count, meta)
        return meta

    def export_live_meta(self):
        """Return cached live cropped map metadata dict matching render_png(), or None if empty."""
        with self.lock:
            if not self.initialized or self.obs_mask is None:
                return None
            hit = cached_meta_matches(self)
            return hit if hit is not None else self._compute_live_meta_unlocked()

    def export_live_grid(self):
        """Return cropped (raw, visited, res, ox, oy) snapshot for frontier exploration."""
        with self.lock:
            if not self.initialized or not np.any(self.obs_mask):
                return None
            bounds = self._crop_bounds()
            raw, _w, _h, res, ox, oy = self._export_raw_unlocked(bounds)
            r0, r1, c0, c1 = bounds
            vis = self.visited_mask[r0:r1, c0:c1].copy() if self.visited_mask is not None else np.zeros_like(raw, dtype=bool)
            return raw, vis, res, ox, oy

    def export_raw_map(self):
        with self.lock:
            if not self.initialized or not np.any(self.obs_mask):
                return None
            return self._export_raw_unlocked(self._crop_bounds())

    def render_png(self):
        exported = self.export_raw_map()
        if exported is None:
            return None
        raw = exported[0]
        rgb = np.full((*raw.shape, 3), (148, 163, 184), dtype=np.uint8)
        rgb[raw >= 230] = (248, 250, 252)
        rgb[raw < 100] = (15, 23, 42)
        buf = io.BytesIO()
        Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
        return buf.getvalue()
