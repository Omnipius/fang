# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Distortion-free cardinal-aligned 2 cm multi-sensor map builder anchored to Chamfer poses."""

import io
import math
import threading

import numpy as np
from PIL import Image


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
        self.ox = round(min_x, 3)
        self.oy = round(min_y, 3)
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
        if not (pad_n or pad_s or pad_w or pad_e):
            return False
        new_h = self.h + pad_n + pad_s
        new_w = self.w + pad_w + pad_e
        r_sl = slice(pad_n, pad_n + self.h)
        c_sl = slice(pad_w, pad_w + self.w)
        for name in ("log_odds", "obs_mask", "close_hits", "barrier_contra", "visited_mask", "ir_recessed_hits", "ir_passthrough_hits", "ir_closer_hits"):
            old = getattr(self, name)
            if old is not None:
                new = np.zeros((new_h, new_w), dtype=old.dtype)
                new[r_sl, c_sl] = old
                setattr(self, name, new)
        self.ox = round(self.ox - pad_w * self.res, 4)
        self.oy = round(self.oy - pad_s * self.res, 4)
        self.h, self.w = new_h, new_w
        return True

    def _in_world_bounds(self, x: float, y: float) -> bool:
        return (self.ox <= float(x) <= (self.ox + self.w * self.res)) and (self.oy <= float(y) <= (self.oy + self.h * self.res))

    def _alloc_initial_dynamic(self, x: float, y: float):
        half = 5.0 if self.res < 0.015 else 6.0
        self.ox = round(float(x) - half, 3)
        self.oy = round(float(y) - half, 3)
        side = max(16, int(round((2.0 * half) * self.inv_res)))
        self._alloc_grids(side, side)
        self.scan_count = 0
        self.initialized = True

    def _needed_pads(self, x: float, y: float, reach_m: float) -> tuple:
        margin = 0.50
        step_px = max(16, int(round((2.5 if self.res < 0.015 else 4.0) * self.inv_res)))
        pad_w = step_px if (float(x) - reach_m) < (self.ox + margin) else 0
        pad_e = step_px if (float(x) + reach_m) > (self.ox + self.w * self.res - margin) else 0
        pad_s = step_px if (float(y) - reach_m) < (self.oy + margin) else 0
        pad_n = step_px if (float(y) + reach_m) > (self.oy + self.h * self.res - margin) else 0
        return pad_n, pad_s, pad_w, pad_e

    def ensure_dynamic_bounds(self, x: float, y: float, reach_m: float = 4.2) -> bool:
        """Initialize or expand the fine grid dynamically around robot pose (zero prior map)."""
        if not self.initialized:
            self._alloc_initial_dynamic(x, y)
            return True
        pads = self._needed_pads(x, y, reach_m)
        if any(pads):
            return True if self._expand_arrays(*pads) else self._in_world_bounds(x, y)
        return True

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
        best_sc, base_sc, best_pose = -1.0, 0.0, (rx, ry, ty)
        for dx, dy in deltas:
            sc = self._score_pose_2cm(rx + dx, ry + dy, px, py)
            if is_zero_yaw and abs(dx) < 1e-9 and abs(dy) < 1e-9:
                base_sc = sc
            if sc > best_sc:
                best_sc, best_pose = sc, (rx + dx, ry + dy, ty)
        return best_sc, base_sc, best_pose

    def _search_bounded_2cm(self, rx: float, ry: float, rth: float, lx_r: np.ndarray, ly_r: np.ndarray) -> tuple:
        step = self.res
        deltas = [(a, b) for a in (-step, 0.0, step) for b in (-step, 0.0, step)]
        best_sc, base_sc, best_pose = -1.0, 0.0, (rx, ry, rth)
        for dyaw_d in (-1.0, 0.0, 1.0):
            is_zero_yaw = abs(dyaw_d) < 1e-9
            sc, bsc, pose = self._search_yaw_slice(rx, ry, rth + math.radians(dyaw_d), lx_r, ly_r, deltas, is_zero_yaw)
            base_sc = bsc if is_zero_yaw else base_sc
            if sc > best_sc:
                best_sc, best_pose = sc, pose
        return best_pose if (best_sc >= base_sc + 0.5) else (rx, ry, rth)

    def _apply_hits(self, tx: float, ty: float, rs: np.ndarray, cs: np.ndarray, ss: np.ndarray):
        hc = np.rint((tx + rs * cs - self.ox) * self.inv_res).astype(np.int32)
        hr = (self.h - 1) - np.rint((ty + rs * ss - self.oy) * self.inv_res).astype(np.int32)
        inb = (hr >= 0) & (hr < self.h) & (hc >= 0) & (hc < self.w)
        if not np.any(inb):
            return
        hr_i, hc_i, rs_i = hr[inb], hc[inb], rs[inb]
        w_hit = np.where(rs_i <= 2.20, 1.15, 0.65).astype(np.float32)
        np.add.at(self.log_odds, (hr_i, hc_i), w_hit)
        close_sel = rs_i <= 1.50
        if np.any(close_sel):
            flat_c = np.unique(hr_i[close_sel] * self.w + hc_i[close_sel])
            c_r, c_c = flat_c // self.w, flat_c % self.w
            np.add.at(self.close_hits, (c_r, c_c), 1)
            if self.barrier_contra is not None:
                self.barrier_contra[c_r, c_c] = 0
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
        if self._is_ir_pt(ir_gap_mm, right_range_m): return self.ir_passthrough_hits, ir_gap_mm
        if 0.0 <= lds_mm < 150.0 and ir_gap_mm > (lds_mm + 25.0): return self.ir_recessed_hits, lds_mm
        if 0.0 <= ir_gap_mm < 150.0 and 0.0 <= lds_mm and ir_gap_mm < (lds_mm - 25.0): return self.ir_closer_hits, ir_gap_mm
        return None

    def _record_ir_hit(self, rx: float, ry: float, rth: float, ir_gap_mm: float, lds_mm: float, right_range_m: float, d_half_w: float):
        if (hit := self._classify_ir_hit(ir_gap_mm, lds_mm, right_range_m)) is not None:
            dist = d_half_w + hit[1] * 0.001
            self._inc_ir_cell(hit[0], rx + dist * math.sin(rth), ry - dist * math.cos(rth))

    def record_ir_sample(
        self, rx: float, ry: float, rth: float, ir_mm: float, lds_mm: float,
        right_range_m: float = -1.0, wall_zero_mm: float = 0.0, d_half_w: float = 0.168,
    ):
        """Record zero-referenced right-side IR vs LIDAR discrepancies onto 2 cm grids."""
        if not math.isfinite(ir_mm) or ir_mm <= 0.0 or ir_mm >= 250.0:
            return
        ir_gap_mm = max(0.0, float(ir_mm) - float(wall_zero_mm))
        with self.lock:
            if not self.initialized or self.ir_recessed_hits is None:
                return
            self._record_ir_hit(float(rx), float(ry), float(rth), ir_gap_mm, float(lds_mm), float(right_range_m), float(d_half_w))

    def _barrier_stop_mask(self, fr_c: np.ndarray, fc_c: np.ndarray, inb: np.ndarray, steps: np.ndarray, reaches: np.ndarray) -> np.ndarray:
        close_bar = (self.close_hits[fr_c, fc_c] >= 2) & (self.log_odds[fr_c, fc_c] >= 1.8)
        pt_bar = (self.ir_passthrough_hits[fr_c, fc_c] >= 2) if self.ir_passthrough_hits is not None else False
        jump_past = (reaches[:, None] - steps[None, :]) > 0.35
        raw_bar = inb & (close_bar | pt_bar) & jump_past
        if self.barrier_contra is None or not np.any(raw_bar):
            return raw_bar
        # Decayable barrier guard: after 6 clear-through contradictions, allow dynamic obstacle clearing.
        br, bc = fr_c[raw_bar], fc_c[raw_bar]
        flat = np.unique(br * self.w + bc)
        ur, uc = flat // self.w, flat % self.w
        self.barrier_contra[ur, uc] = np.minimum(255, self.barrier_contra[ur, uc].astype(np.int32) + 1).astype(np.uint8)
        released = self.barrier_contra[ur, uc] >= 6
        if np.any(released) and self.ir_passthrough_hits is not None:
            self.ir_passthrough_hits[ur[released], uc[released]] = 0
        return raw_bar & (self.barrier_contra[fr_c, fc_c] < 6)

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

    def _carve_rays(self, tx: float, ty: float, reaches: np.ndarray, cs: np.ndarray, ss: np.ndarray, stop_at_occ: bool = False):
        if reaches.size == 0 or float(np.max(reaches)) < 0.16:
            return
        step_m = max(0.008, min(0.015, self.res * 0.85))
        steps = np.arange(0.14, float(np.max(reaches)), step_m, dtype=np.float32)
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

    def _integrate_deskewed_unlocked(self, px: float, py: float, pth: float, lx_r: np.ndarray, ly_r: np.ndarray, laser_x: float, laser_y: float, td_reaches, td_cs, td_ss):
        self._stamp_visited(px, py)
        ca, sa = math.cos(pth), math.sin(pth)
        tx = px + ca * laser_x - sa * laser_y
        ty = py + sa * laser_x + ca * laser_y
        if lx_r.size > 0:
            wx = px + ca * lx_r - sa * ly_r
            wy = py + sa * lx_r + ca * ly_r
            dx_w, dy_w = wx - tx, wy - ty
            rs_eff = np.hypot(dx_w, dy_w).astype(np.float32)
            good = rs_eff >= 0.14
            if np.any(good):
                rs_g = rs_eff[good]
                cs_g, ss_g = (dx_w[good] / rs_g).astype(np.float32), (dy_w[good] / rs_g).astype(np.float32)
                self._carve_rays(tx, ty, np.maximum(0.14, rs_g - 0.03), cs_g, ss_g)
                self._apply_hits(tx, ty, rs_g, cs_g, ss_g)
        if td_reaches.size > 0:
            self._carve_rays(tx, ty, td_reaches, td_cs, td_ss, stop_at_occ=True)
        np.clip(self.log_odds, -5.0, 8.0, out=self.log_odds)
        self.scan_count += 1

    def integrate_deskewed_scan(
        self, rx: float, ry: float, rth: float, lx_r: np.ndarray, ly_r: np.ndarray,
        laser_x: float = -0.0929, laser_y: float = -0.0007,
        tilt_dropped=None, clear_reach=None,
    ) -> bool:
        """Integrate pre-deskewed base_link scan points into the dynamic 2 cm grid."""
        degs = np.arange(360, dtype=np.int32)
        td_reaches, td_cs, td_ss = self._tilt_clear_arrays(degs, rth, tilt_dropped, clear_reach)
        if lx_r.size < 12 and td_reaches.size < 4:
            return False
        with self.lock:
            if not self.ensure_dynamic_bounds(float(rx), float(ry)):
                return False
            self._integrate_deskewed_unlocked(float(rx), float(ry), float(rth), lx_r, ly_r, laser_x, laser_y, td_reaches, td_cs, td_ss)
            return True

    def _integrate_polar_unlocked(self, smap, rx: float, ry: float, rth: float, rs: np.ndarray, degs_v: np.ndarray, laser_x: float, laser_y: float, td_reaches, td_cs, td_ss):
        px, py, pth = (rx, ry, rth) if smap is None else self._polish_pose_2cm(rx, ry, rth, rs, degs_v, laser_x, laser_y)
        self._stamp_visited(px, py)
        ca, sa = math.cos(pth), math.sin(pth)
        tx, ty = px + ca * laser_x - sa * laser_y, py + sa * laser_x + ca * laser_y
        angs = pth + np.radians(degs_v).astype(np.float32)
        cs, ss = np.cos(angs), np.sin(angs)
        if rs.size > 0:
            self._carve_rays(tx, ty, np.maximum(0.14, rs - 0.03), cs, ss)
            self._apply_hits(tx, ty, rs, cs, ss)
        if td_reaches.size > 0:
            self._carve_rays(tx, ty, td_reaches, td_cs, td_ss, stop_at_occ=True)
        np.clip(self.log_odds, -5.0, 8.0, out=self.log_odds)
        self.scan_count += 1

    def integrate_scan(self, smap: dict, ranges: list, rx: float, ry: float, rth: float, laser_x: float = -0.0929, laser_y: float = -0.0007, tilt_dropped=None, clear_reach=None) -> bool:
        if ranges is None or len(ranges) < 360:
            return False
        degs, r_arr = np.arange(360, dtype=np.int32), np.asarray(ranges[:360], dtype=np.float32)
        valid = np.isfinite(r_arr) & (r_arr >= 0.16) & (r_arr <= 3.80)
        td_reaches, td_cs, td_ss = self._tilt_clear_arrays(degs, rth, tilt_dropped, clear_reach)
        if int(np.sum(valid)) < 12 and td_reaches.size < 4:
            return False
        with self.lock:
            if not (self.ensure_dynamic_bounds(float(rx), float(ry)) if smap is None else self.ensure_initialized(smap)):
                return False
            self._integrate_polar_unlocked(smap, float(rx), float(ry), float(rth), r_arr[valid], degs[valid], laser_x, laser_y, td_reaches, td_cs, td_ss)
            return True

    @staticmethod
    def _tilt_clear_arrays(degs: np.ndarray, rth: float, tilt_dropped, clear_reach) -> tuple:
        if tilt_dropped is None or clear_reach is None or len(tilt_dropped) < 360 or len(clear_reach) < 360:
            empty = np.empty(0, dtype=np.float32)
            return empty, empty, empty
        td = np.asarray(tilt_dropped[:360], dtype=bool)
        cr = np.asarray(clear_reach[:360], dtype=np.float32)
        sel = td & np.isfinite(cr) & (cr >= 0.18)
        if not np.any(sel):
            empty = np.empty(0, dtype=np.float32)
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
        crop_ox = round(self.ox + c0 * self.res, 3)
        crop_oy = round(self.oy + (self.h - r1) * self.res, 3)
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

    def export_live_meta(self):
        """Return cached live cropped map metadata dict matching render_png(), or None if empty."""
        with self.lock:
            if not self.initialized or self.obs_mask is None:
                return None
            cached = getattr(self, "_cached_live_meta", None)
            if cached is not None and cached[0] == self.scan_count:
                return cached[1]
            if not np.any(self.obs_mask):
                return None
            r0, r1, c0, c1 = self._crop_bounds()
            meta = {
                "width": int(c1 - c0),
                "height": int(r1 - r0),
                "resolution": round(self.res, 4),
                "origin": [round(self.ox + c0 * self.res, 3), round(self.oy + (self.h - r1) * self.res, 3), 0.0],
            }
            self._cached_live_meta = (self.scan_count, meta)
            return meta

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
