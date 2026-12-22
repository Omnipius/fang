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
        self.scan_count = 0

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
        self.w = max(16, int(math.ceil((max_x - self.ox) * self.inv_res)))
        self.h = max(16, int(math.ceil((max_y - self.oy) * self.inv_res)))
        self.log_odds = np.zeros((self.h, self.w), dtype=np.float32)
        self.obs_mask = np.zeros((self.h, self.w), dtype=bool)
        self.close_hits = np.zeros((self.h, self.w), dtype=np.int32)
        self.scan_count = 0
        self.initialized = True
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

    def _search_bounded_2cm(self, rx: float, ry: float, rth: float, lx_r: np.ndarray, ly_r: np.ndarray) -> tuple:
        best_sc = -1.0
        base_sc = 0.0
        best_pose = (rx, ry, rth)
        for dyaw_d in (-1.0, 0.0, 1.0):
            ty = rth + math.radians(dyaw_d)
            ca, sa = math.cos(ty), math.sin(ty)
            px = ca * lx_r - sa * ly_r
            py = sa * lx_r + ca * ly_r
            for dx in (-0.02, 0.0, 0.02):
                for dy in (-0.02, 0.0, 0.02):
                    cols = np.rint((rx + dx + px - self.ox) * self.inv_res).astype(np.int32)
                    rows = (self.h - 1) - np.rint((ry + dy + py - self.oy) * self.inv_res).astype(np.int32)
                    inb = (rows >= 0) & (rows < self.h) & (cols >= 0) & (cols < self.w)
                    sc = float(np.sum(np.clip(self.log_odds[rows[inb], cols[inb]], 0.0, 4.0))) if np.any(inb) else 0.0
                    if dx == 0.0 and dy == 0.0 and dyaw_d == 0.0:
                        base_sc = sc
                    if sc > best_sc:
                        best_sc, best_pose = sc, (rx + dx, ry + dy, ty)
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
            np.add.at(self.close_hits, (flat_c // self.w, flat_c % self.w), 1)
        self.obs_mask[hr_i, hc_i] = True

    def _mask_carve_cells(self, fr: np.ndarray, fc: np.ndarray, inb: np.ndarray, mask: np.ndarray, steps: np.ndarray, stop_at_occ: bool):
        if stop_at_occ:
            fr_c = np.clip(fr, 0, self.h - 1)
            fc_c = np.clip(fc, 0, self.w - 1)
            hit_occ = inb & (self.log_odds[fr_c, fc_c] >= 0.8)
            mask &= np.cumsum(hit_occ, axis=1) == 0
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
        steps = np.arange(0.14, float(np.max(reaches)), 0.015, dtype=np.float32)
        if steps.size == 0:
            return
        mask = steps[None, :] <= reaches[:, None]
        fc = np.rint((tx + steps[None, :] * cs[:, None] - self.ox) * self.inv_res).astype(np.int32)
        fr = (self.h - 1) - np.rint((ty + steps[None, :] * ss[:, None] - self.oy) * self.inv_res).astype(np.int32)
        inb = (fr >= 0) & (fr < self.h) & (fc >= 0) & (fc < self.w)
        flat = self._mask_carve_cells(fr, fc, inb, mask, steps, stop_at_occ)
        if flat.size == 0:
            return
        ru, cu = flat // self.w, flat % self.w
        self.log_odds[ru, cu] -= 0.38
        self.obs_mask[ru, cu] = True

    def integrate_scan(
        self, smap: dict, ranges: list, rx: float, ry: float, rth: float,
        laser_x: float = -0.0929, laser_y: float = -0.0007,
        tilt_dropped=None, clear_reach=None,
    ) -> bool:
        if ranges is None or len(ranges) < 360:
            return False
        degs = np.arange(360, dtype=np.int32)
        r_arr = np.asarray(ranges[:360], dtype=np.float32)
        valid = np.isfinite(r_arr) & (r_arr >= 0.16) & (r_arr <= 3.80)
        td_reaches, td_cs, td_ss = self._tilt_clear_arrays(degs, rth, tilt_dropped, clear_reach)
        if int(np.sum(valid)) < 12 and td_reaches.size < 4:
            return False
        with self.lock:
            if not self.ensure_initialized(smap):
                return False
            rs = r_arr[valid]
            degs_v = degs[valid]
            px, py, pth = self._polish_pose_2cm(float(rx), float(ry), float(rth), rs, degs_v, laser_x, laser_y)
            ca, sa = math.cos(pth), math.sin(pth)
            tx = px + ca * laser_x - sa * laser_y
            ty = py + sa * laser_x + ca * laser_y
            angs = pth + np.radians(degs_v).astype(np.float32)
            cs, ss = np.cos(angs), np.sin(angs)
            if rs.size > 0:
                self._carve_rays(tx, ty, np.maximum(0.14, rs - 0.03), cs, ss)
                self._apply_hits(tx, ty, rs, cs, ss)
            if td_reaches.size > 0:
                self._carve_rays(tx, ty, td_reaches, td_cs, td_ss, stop_at_occ=True)
            np.clip(self.log_odds, -5.0, 8.0, out=self.log_odds)
            self.scan_count += 1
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
        rows, cols = np.where(self.obs_mask)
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
