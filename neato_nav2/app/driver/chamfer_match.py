# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Vectorized NumPy Chamfer scan-to-map distance matching helpers."""

import math

import numpy as np

from driver.geom_utils import wrap_angle


class ChamferMatchMixin:
    @staticmethod
    def _deskew_ray_xy(r: float, deg: int, laser_x: float, laser_y: float, vx: float, vth: float, lds_hz: float, lds_is_cw: bool) -> tuple:
        if abs(vth) <= 0.03 and abs(vx) <= 0.03:
            a = math.radians(deg)
            return laser_x + r * math.cos(a), laser_y + r * math.sin(a)
        dir_sign = -1.0 if lds_is_cw else 1.0
        dt_ray = dir_sign * ((deg - 180.0) / 360.0) / max(1.0, float(lds_hz))
        dth = vth * dt_ray
        cd, sd = math.cos(dth), math.sin(dth)
        px = laser_x + r * math.cos(math.radians(deg))
        py = laser_y + r * math.sin(math.radians(deg))
        return vx * dt_ray + cd * px - sd * py, sd * px + cd * py

    @staticmethod
    def _pts_pair_arrays(pts: list):
        return np.asarray([p[0] for p in pts], dtype=np.float32), np.asarray([p[1] for p in pts], dtype=np.float32)

    @staticmethod
    def _chamfer_ray_ok(r, deg: int, min_range: float, max_range: float, blind_sectors) -> bool:
        from chassis_geom import safe_scan_range
        fv = safe_scan_range(r)
        if fv is None or not (min_range <= fv <= max_range):
            return False
        if blind_sectors is None:
            return True
        from kinematics_calibrator_helpers import angle_in_blind_sectors
        return not angle_in_blind_sectors(deg, blind_sectors)

    @classmethod
    def _extract_chamfer_pts(
        cls, ranges: list, step: int = 3, laser_x: float = -0.0929, laser_y: float = -0.0007,
        vx: float = 0.0, vth: float = 0.0, lds_hz: float = 5.0, lds_is_cw: bool = False,
        min_range: float = 0.16, max_range: float = 5.05, blind_sectors=None,
    ):
        pts = [cls._deskew_ray_xy(ranges[d], d, laser_x, laser_y, vx, vth, lds_hz, lds_is_cw) for d in range(0, 360, step) if cls._chamfer_ray_ok(ranges[d], d, min_range, max_range, blind_sectors)]
        return None if len(pts) < 30 else cls._pts_pair_arrays(pts)

    @staticmethod
    def _chamfer_eval_single(smap: dict, rel_x: np.ndarray, rel_y: np.ndarray, x: float, y: float, yaw: float) -> float:
        """Mean capped Chamfer distance (m, cap 0.40m) from projected scan points to nearest static map wall."""
        dist_map, h, w, res, ox, oy = smap["dist_map"], smap["h"], smap["w"], smap["res"], smap["ox"], smap["oy"]
        ca, sa = math.cos(yaw), math.sin(yaw)
        cols = np.rint((x + ca * rel_x - sa * rel_y - ox) / res).astype(np.int32)
        rows = (h - 1) - np.rint((y + sa * rel_x + ca * rel_y - oy) / res).astype(np.int32)
        inb = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        errs = np.full(rel_x.shape[0], 0.40, dtype=np.float32)
        if np.any(inb):
            errs[inb] = np.minimum(dist_map[rows[inb], cols[inb]], 0.40)
        return float(np.mean(errs))

    @staticmethod
    def _chamfer_eval_stats(smap: dict, rel_x: np.ndarray, rel_y: np.ndarray, x: float, y: float, yaw: float, keep_frac: float = 0.62) -> tuple:
        """Return (raw_mean, trimmed_err, inlier_frac) against static map walls (cap 0.40m, inlier <= 0.10m)."""
        dist_map, h, w, res, ox, oy = smap["dist_map"], smap["h"], smap["w"], smap["res"], smap["ox"], smap["oy"]
        ca, sa = math.cos(yaw), math.sin(yaw)
        cols = np.rint((x + ca * rel_x - sa * rel_y - ox) / res).astype(np.int32)
        rows = (h - 1) - np.rint((y + sa * rel_x + ca * rel_y - oy) / res).astype(np.int32)
        inb = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        errs = np.full(rel_x.shape[0], 0.40, dtype=np.float32)
        if np.any(inb):
            errs[inb] = np.minimum(dist_map[rows[inb], cols[inb]], 0.40)
        k = max(1, min(int(errs.size), int(round(float(errs.size) * float(keep_frac)))))
        return float(np.mean(errs)), float(np.mean(np.partition(errs, k - 1)[:k])), float(np.mean(errs <= 0.10))

    @staticmethod
    def _eval_aux_cost(aux, cand_x: np.ndarray, cand_y: np.ndarray, ca: float, sa: float):
        """Softly capped (0.25m) weighted Chamfer residual for auxiliary IR/bumper points."""
        if not aux or not aux.get("smap") or len(aux.get("x", ())) == 0:
            return 0.0
        amap = aux["smap"]
        dmap, h, w, res, ox, oy = amap["dist_map"], amap["h"], amap["w"], amap["res"], amap["ox"], amap["oy"]
        ax, ay, aw = np.asarray(aux["x"], dtype=np.float32), np.asarray(aux["y"], dtype=np.float32), np.asarray(aux["w"], dtype=np.float32)
        wx = cand_x[:, None] + (ca * ax - sa * ay)[None, :]
        wy = cand_y[:, None] + (sa * ax + ca * ay)[None, :]
        cols = np.rint((wx - ox) / res).astype(np.int32)
        rows = (h - 1) - np.rint((wy - oy) / res).astype(np.int32)
        inb = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        errs = np.full(wx.shape, 0.25, dtype=np.float32)
        if np.any(inb):
            errs[inb] = np.minimum(dmap[rows[inb], cols[inb]], 0.25)
        return errs @ aw

    @classmethod
    def _eval_yaw_slice(cls, smap: dict, rel_x: np.ndarray, rel_y: np.ndarray, cand_x: np.ndarray, cand_y: np.ndarray, tyaw_f: float, cur_yaw: float, dpos_vec, prior_pos_w: float, prior_yaw_w: float, top_k: int, aux) -> list:
        dist_map, h, w, res, ox, oy = smap["dist_map"], smap["h"], smap["w"], smap["res"], smap["ox"], smap["oy"]
        inv_res, ca, sa = 1.0 / res, math.cos(tyaw_f), math.sin(tyaw_f)
        wx, wy = cand_x[:, None] + (ca * rel_x - sa * rel_y)[None, :], cand_y[:, None] + (sa * rel_x + ca * rel_y)[None, :]
        cols, rows = np.rint((wx - ox) * inv_res).astype(np.int32), (h - 1) - np.rint((wy - oy) * inv_res).astype(np.int32)
        inb = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        errs = np.full(wx.shape, 0.40, dtype=np.float32)
        if np.any(inb):
            errs[inb] = np.minimum(dist_map[rows[inb], cols[inb]], 0.40)
        raw_sc = np.mean(errs, axis=1)
        tot_sc = raw_sc + cls._eval_aux_cost(aux, cand_x, cand_y, ca, sa) + (prior_pos_w * dpos_vec if dpos_vec is not None else 0.0) + (prior_yaw_w * abs(wrap_angle(tyaw_f - cur_yaw)) if prior_yaw_w > 0.0 else 0.0)
        k = min(top_k, int(tot_sc.size))
        return [(float(tot_sc[i]), float(raw_sc[i]), float(cand_x[i]), float(cand_y[i]), tyaw_f) for i in np.argpartition(tot_sc, k - 1)[:k]]

    @classmethod
    def _eval_pose_grid(
        cls, smap: dict, rel_x: np.ndarray, rel_y: np.ndarray,
        cand_x: np.ndarray, cand_y: np.ndarray, yaws: np.ndarray,
        cur_x: float, cur_y: float, cur_yaw: float,
        prior_pos_w: float = 0.0, prior_yaw_w: float = 0.0, top_k: int = 6,
        aux: dict = None,
    ) -> list:
        """Vectorized evaluation over (cand_x/y, yaws), returning top scored tuples."""
        dpos_vec = np.hypot(cand_x - cur_x, cand_y - cur_y) if prior_pos_w > 0.0 else None
        out = []
        for tyaw in yaws:
            out.extend(cls._eval_yaw_slice(smap, rel_x, rel_y, cand_x, cand_y, float(tyaw), cur_yaw, dpos_vec, prior_pos_w, prior_yaw_w, top_k, aux))
        out.sort(key=lambda t: t[0])
        return out

    @staticmethod
    def _pick_better_peak(best: tuple, cand: list) -> tuple:
        if cand and cand[0][0] < best[0]:
            t = cand[0]
            return t[0], t[1], t[2], t[3], wrap_angle(t[4])
        return best

    @classmethod
    def _fine_refine_peaks(
        cls, smap: dict, rel_x: np.ndarray, rel_y: np.ndarray, peaks: list,
        cur_x: float, cur_y: float, cur_yaw: float,
        xy_half_m: float = 0.10, xy_step_m: float = 0.025,
        yaw_half_deg: int = 4, yaw_step_deg: int = 1,
        prior_pos_w: float = 0.0, prior_yaw_w: float = 0.0,
        aux: dict = None,
    ):
        """Refine around distinct coarse peaks, returning (best_tot, best_raw, best_x, best_y, best_yaw)."""
        offs = np.arange(-xy_half_m, xy_half_m + 1e-4, xy_step_m, dtype=np.float32)
        dyaws = np.radians(np.arange(-yaw_half_deg, yaw_half_deg + 1, yaw_step_deg, dtype=np.float32))
        best = (9.9, 9.9, cur_x, cur_y, cur_yaw)
        for _, _, px, py, pyaw in peaks:
            fx, fy = np.meshgrid(px + offs, py + offs, indexing="ij")
            cand = cls._eval_pose_grid(smap, rel_x, rel_y, fx.ravel(), fy.ravel(), pyaw + dyaws, cur_x, cur_y, cur_yaw, prior_pos_w=prior_pos_w, prior_yaw_w=prior_yaw_w, top_k=1, aux=aux)
            best = cls._pick_better_peak(best, cand)
        return best

    @staticmethod
    def _filter_free_cands(smap: dict, cand_x: np.ndarray, cand_y: np.ndarray, require_strict_free: bool = True):
        h, w, res, ox, oy = smap["h"], smap["w"], smap["res"], smap["ox"], smap["oy"]
        mask_arr = smap["free"] if require_strict_free else (~smap["occ"])
        c_idx = np.rint((cand_x - ox) / res).astype(np.int32)
        r_idx = (h - 1) - np.rint((cand_y - oy) / res).astype(np.int32)
        inb = (r_idx >= 0) & (r_idx < h) & (c_idx >= 0) & (c_idx < w)
        ok = np.zeros_like(inb)
        ok[inb] = mask_arr[r_idx[inb], c_idx[inb]]
        return cand_x[ok], cand_y[ok]

    @staticmethod
    def _apply_passthrough_exempt(exempt: np.ndarray, wx: np.ndarray, wy: np.ndarray, f: dict) -> None:
        if f.get("kind") != "lidar_passthrough":
            return
        r2 = float(f.get("radius_m", 0.30)) ** 2
        exempt |= ((wx - float(f["x"])) ** 2 + (wy - float(f["y"])) ** 2) <= r2

    @classmethod
    def _passthrough_exempt_mask(cls, wx: np.ndarray, wy: np.ndarray, features: list) -> np.ndarray:
        exempt = np.zeros(wx.shape, dtype=bool)
        for f in features or []:
            cls._apply_passthrough_exempt(exempt, wx, wy, f)
        return exempt

    @classmethod
    def _ray_blocked_matrix(cls, smap: dict, wx: np.ndarray, wy: np.ndarray, passthrough_features):
        occ, h, w, inv_res, ox, oy = smap["occ"], smap["h"], smap["w"], 1.0 / smap["res"], smap["ox"], smap["oy"]
        cols, rows = np.rint((wx - ox) * inv_res).astype(np.int32), (h - 1) - np.rint((wy - oy) * inv_res).astype(np.int32)
        inb = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        blocked = ~inb
        if np.any(inb):
            blocked[inb] = occ[rows[inb], cols[inb]]
        pt_feats = passthrough_features if passthrough_features is not None else smap.get("passthrough_features")
        if pt_feats and np.any(blocked):
            blocked &= ~cls._passthrough_exempt_mask(wx, wy, pt_feats)
        return blocked

    @classmethod
    def _chamfer_ray_blocked_frac(
        cls, smap: dict, rel_x: np.ndarray, rel_y: np.ndarray,
        x: float, y: float, yaw: float,
        laser_x: float = -0.0929, laser_y: float = -0.0007,
        passthrough_features: list = None,
    ) -> float:
        """Fraction of interior laser rays (>=0.45m) passing through occupied or OOB static-map cells."""
        ca, sa = math.cos(yaw), math.sin(yaw)
        tx, ty = x + ca * laser_x - sa * laser_y, y + sa * laser_x + ca * laser_y
        dx, dy = (x + ca * rel_x - sa * rel_y) - tx, (y + sa * rel_x + ca * rel_y) - ty
        lengths = np.hypot(dx, dy)
        keep = lengths >= 0.45
        if int(np.sum(keep)) < 5:
            return 0.0
        dx, dy, lengths = dx[keep], dy[keep], lengths[keep]
        dists = 0.16 + np.linspace(0.0, 1.0, 16, dtype=np.float32)[None, :] * (lengths[:, None] - 0.34)
        wx, wy = tx + (dx / lengths)[:, None] * dists, ty + (dy / lengths)[:, None] * dists
        return float(np.mean(np.any(cls._ray_blocked_matrix(smap, wx, wy, passthrough_features), axis=1)))

    @staticmethod
    def _peak_distinct_from(item: tuple, peaks: list) -> bool:
        return all(math.hypot(item[2] - p[2], item[3] - p[3]) > 0.40 or abs(wrap_angle(item[4] - p[4])) > math.radians(25.0) for p in peaks)

    @classmethod
    def _append_if_distinct_peak(cls, peaks: list, item: tuple):
        if cls._peak_distinct_from(item, peaks):
            peaks.append(item)

    @classmethod
    def _select_distinct_peaks(cls, cands: list, max_peaks: int) -> list:
        peaks, idx = [], 0
        while idx < len(cands) and len(peaks) < max_peaks:
            cls._append_if_distinct_peak(peaks, cands[idx])
            idx += 1
        return peaks

    @classmethod
    def _chamfer_search_grid(cls, smap: dict, cur_x: float, cur_y: float, cur_yaw: float, force_global: bool):
        h, w, res, ox, oy = smap["h"], smap["w"], smap["res"], smap["ox"], smap["oy"]
        if force_global:
            large = (h * w) > 250000
            step = max(5, int(round(0.20 / max(0.01, res)))) if large else 5
            yaw_step = 20 if large else 15
            r_grid, c_grid = np.meshgrid(np.arange(4, h - 4, step), np.arange(4, w - 4, step), indexing="ij")
            mask = smap["free"][r_grid, c_grid]
            return ox + c_grid[mask].astype(np.float32) * res, oy + ((h - 1) - r_grid[mask]).astype(np.float32) * res, np.radians(np.arange(-180, 180, yaw_step, dtype=np.float32)), 0.0, 7
        offs = np.arange(-1.10, 1.11, 0.10, dtype=np.float32)
        gx, gy = np.meshgrid(cur_x + offs, cur_y + offs, indexing="ij")
        cand_x, cand_y = cls._filter_free_cands(smap, gx.ravel(), gy.ravel(), require_strict_free=True)
        return cand_x, cand_y, cur_yaw + np.radians(np.arange(-68, 69, 4, dtype=np.float32)), 0.012, 4

    @staticmethod
    def _wide_tier_c_bounds_ok(raw_cur_err, best_raw, best_trim, margin, best_blk) -> bool:
        return raw_cur_err >= 0.20 and best_raw < 0.145 and best_trim < 0.055 and best_blk <= 0.22 and margin >= 0.012

    @classmethod
    def _wide_tier_c_ok(cls, raw_cur_err, cur_inlier, best_raw, best_trim, best_inlier, margin, best_blk) -> bool:
        if not cls._wide_tier_c_bounds_ok(raw_cur_err, best_raw, best_trim, margin, best_blk):
            return False
        return best_inlier >= max(0.55, cur_inlier + 0.10) and best_raw <= raw_cur_err - 0.080 and best_raw <= raw_cur_err * 0.62

    @staticmethod
    def _wide_tier_b_ok(raw_cur_err, best_raw, margin) -> bool:
        return best_raw < 0.105 and best_raw <= raw_cur_err - 0.055 and best_raw <= raw_cur_err * 0.65 and margin >= 0.010

    @classmethod
    def _wide_tiers_ok(cls, raw_cur_err, cur_inlier, best_raw, best_trim, best_inlier, second_raw, best_blk) -> bool:
        if best_raw < 0.078 and best_raw <= raw_cur_err - 0.040:
            return True
        margin = second_raw - best_raw
        if cls._wide_tier_b_ok(raw_cur_err, best_raw, margin):
            return True
        return cls._wide_tier_c_ok(raw_cur_err, cur_inlier, best_raw, best_trim, best_inlier, margin, best_blk)

    @staticmethod
    def _wide_inlier_ok(cur_inlier: float, best_inlier: float) -> bool:
        if best_inlier < max(0.50, cur_inlier + 0.08):
            return False
        return cur_inlier < 0.58 or best_inlier >= cur_inlier + 0.15

    @classmethod
    def _wide_jump_allowed(cls, dpos: float, dyaw_deg: float, cur_inlier: float, best_inlier: float, margin: float) -> bool:
        if dpos < 0.30 and abs(dyaw_deg) < 18.0:
            return True
        return margin >= 0.012 and cls._wide_inlier_ok(cur_inlier, best_inlier)

    @staticmethod
    def _wide_needs_ray_check(dpos: float, dyaw_deg: float, best_raw: float, raw_cur_err: float) -> bool:
        return dpos >= 0.30 or abs(dyaw_deg) >= 18.0 or (best_raw >= 0.105 and raw_cur_err >= 0.20)

    @staticmethod
    def _wide_move_small(dpos: float, dyaw_deg: float) -> bool:
        return dpos < 0.06 and abs(dyaw_deg) < 4.0

    @staticmethod
    def _wide_large_blocked(dpos: float, dyaw_deg: float, best_blk: float) -> bool:
        return (dpos >= 0.30 or abs(dyaw_deg) >= 18.0) and best_blk > 0.18

    @classmethod
    def _wide_pre_reject(cls, raw_cur_err: float, dpos: float, dyaw_deg: float, best_blk: float) -> bool:
        if raw_cur_err <= 0.085 or cls._wide_move_small(dpos, dyaw_deg):
            return True
        return cls._wide_large_blocked(dpos, dyaw_deg, best_blk)

    @classmethod
    def _accept_wide_chamfer(cls, smap, rel_x, rel_y, bx, by, byaw, laser_x, laser_y, raw_cur_err, cur_inlier, best_raw, best_trim, best_inlier, second_raw, dpos, dyaw_deg):
        need_blk = cls._wide_needs_ray_check(dpos, dyaw_deg, best_raw, raw_cur_err)
        best_blk = cls._chamfer_ray_blocked_frac(smap, rel_x, rel_y, bx, by, byaw, laser_x=laser_x, laser_y=laser_y) if need_blk else 0.0
        if cls._wide_pre_reject(raw_cur_err, dpos, dyaw_deg, best_blk):
            return False, best_blk
        if not cls._wide_jump_allowed(dpos, dyaw_deg, cur_inlier, best_inlier, second_raw - best_raw):
            return False, best_blk
        return cls._wide_tiers_ok(raw_cur_err, cur_inlier, best_raw, best_trim, best_inlier, second_raw, best_blk), best_blk

    @classmethod
    def _maybe_append_current_peak(cls, smap, peaks, cur_x, cur_y, cur_yaw, raw_cur_err):
        h, w, res, ox, oy = smap["h"], smap["w"], smap["res"], smap["ox"], smap["oy"]
        cur_c, cur_r = int(round((cur_x - ox) / res)), (h - 1) - int(round((cur_y - oy) / res))
        if not (0 <= cur_r < h and 0 <= cur_c < w and bool(smap["free"][cur_r, cur_c])):
            return
        if cls._peak_distinct_from((0.0, raw_cur_err, cur_x, cur_y, cur_yaw), peaks):
            peaks.append((0.0, raw_cur_err, cur_x, cur_y, cur_yaw))

    @classmethod
    def _refine_one_chamfer_peak(cls, smap, rel_x, rel_y, pk, cur_x, cur_y, cur_yaw, yaw_half, force_global, laser_x, laser_y, aux):
        _, r_raw, rx, ry, ryaw = cls._fine_refine_peaks(smap, rel_x, rel_y, [pk], cur_x, cur_y, cur_yaw, yaw_half_deg=yaw_half, aux=aux)
        r_blk = cls._chamfer_ray_blocked_frac(smap, rel_x, rel_y, rx, ry, ryaw, laser_x=laser_x, laser_y=laser_y) if force_global else 0.0
        return r_raw + 0.30 * r_blk, r_raw, r_blk, rx, ry, ryaw

    @classmethod
    def _refine_chamfer_peaks(cls, smap, rel_x, rel_y, peaks, cur_x, cur_y, cur_yaw, yaw_half, force_global, laser_x, laser_y, aux=None):
        refined = [cls._refine_one_chamfer_peak(smap, rel_x, rel_y, pk, cur_x, cur_y, cur_yaw, yaw_half, force_global, laser_x, laser_y, aux) for pk in peaks]
        refined.sort(key=lambda t: t[0])
        return refined

    @staticmethod
    def _global_cur_pose_strong(raw_cur_err, cur_inlier, cur_blk, dpos) -> bool:
        return raw_cur_err < 0.055 and cur_inlier >= 0.70 and cur_blk <= 0.10 and dpos > 0.80

    @classmethod
    def _accept_global_chamfer(cls, best_raw, best_blk, best_eff, cur_eff, raw_cur_err, cur_inlier, cur_blk, dpos) -> bool:
        if best_raw >= 0.12 or best_blk > 0.25:
            return False
        if cls._global_cur_pose_strong(raw_cur_err, cur_inlier, cur_blk, dpos):
            return best_eff <= cur_eff - 0.035 and best_blk <= 0.10
        return True

    @staticmethod
    def _pack_chamfer_result(force_global, accept, raw_cur_err, best_raw, cur_trim, best_trim, cur_inlier, best_inlier, cur_blk, best_blk, second_raw, bx, by, byaw, dpos, dyaw_deg) -> dict:
        return {
            "ok": True, "accept": bool(accept), "tier": 0 if force_global else 2,
            "cur_err": round(raw_cur_err, 4), "best_err": round(best_raw, 4),
            "cur_trim_err": round(cur_trim, 4), "best_trim_err": round(best_trim, 4),
            "cur_inlier": round(cur_inlier, 3), "best_inlier": round(best_inlier, 3),
            "cur_ray_blocked": round(cur_blk, 3), "best_ray_blocked": round(best_blk, 3),
            "second_err": round(second_raw, 4), "best_x": bx, "best_y": by, "best_yaw": byaw,
            "dpos": round(dpos, 3), "dyaw_deg": round(dyaw_deg, 1),
        }

    @classmethod
    def _eval_refined_accept(cls, smap, rel_x, rel_y, cur_x, cur_y, cur_yaw, laser_x, laser_y, force_global, raw_cur_err, cur_trim, cur_inlier, cur_blk, refined):
        best_eff, best_raw, best_blk, bx, by, byaw = refined[0]
        _, best_trim, best_inlier = cls._chamfer_eval_stats(smap, rel_x, rel_y, bx, by, byaw)
        second_raw = refined[1][1] if len(refined) >= 2 else 9.9
        dpos, dyaw_deg = math.hypot(bx - cur_x, by - cur_y), math.degrees(wrap_angle(byaw - cur_yaw))
        if force_global:
            accept = cls._accept_global_chamfer(best_raw, best_blk, best_eff, raw_cur_err + 0.30 * cur_blk, raw_cur_err, cur_inlier, cur_blk, dpos)
        else:
            accept, best_blk = cls._accept_wide_chamfer(smap, rel_x, rel_y, bx, by, byaw, laser_x, laser_y, raw_cur_err, cur_inlier, best_raw, best_trim, best_inlier, second_raw, dpos, dyaw_deg)
        return cls._pack_chamfer_result(force_global, accept, raw_cur_err, best_raw, cur_trim, best_trim, cur_inlier, best_inlier, cur_blk, best_blk, second_raw, bx, by, byaw, dpos, dyaw_deg)

    @classmethod
    def _eval_coarse_cands(cls, smap, rel_x, rel_y, cand_x, cand_y, yaws, cur_x, cur_y, cur_yaw, prior_pos_w, force_global, aux):
        if cand_x.size == 0:
            return []
        return cls._eval_pose_grid(smap, rel_x, rel_y, cand_x, cand_y, yaws, cur_x, cur_y, cur_yaw, prior_pos_w=prior_pos_w, top_k=16 if force_global else 6, aux=aux)

    @classmethod
    def _match_scan_chamfer(
        cls, smap: dict, ranges: list, cur_x: float, cur_y: float, cur_yaw: float,
        force_global: bool = False, laser_x: float = -0.0929, laser_y: float = -0.0007,
        aux: dict = None, min_range: float = 0.16, max_range: float = 5.05, blind_sectors=None,
    ) -> dict:
        """Vectorized NumPy Chamfer scan matcher (wide or full-map global) against the static map distance field."""
        pts = cls._extract_chamfer_pts(ranges, step=3, laser_x=laser_x, laser_y=laser_y, min_range=min_range, max_range=max_range, blind_sectors=blind_sectors)
        if pts is None:
            return {"ok": False, "reason": "insufficient_scan"}
        rel_x, rel_y = pts
        raw_cur_err, cur_trim, cur_inlier = cls._chamfer_eval_stats(smap, rel_x, rel_y, cur_x, cur_y, cur_yaw)
        cand_x, cand_y, yaws, prior_pos_w, yaw_half = cls._chamfer_search_grid(smap, cur_x, cur_y, cur_yaw, force_global)
        cands = cls._eval_coarse_cands(smap, rel_x, rel_y, cand_x, cand_y, yaws, cur_x, cur_y, cur_yaw, prior_pos_w, force_global, aux)
        if not cands:
            return {"ok": False, "cur_err": round(raw_cur_err, 4), "reason": "no_candidates"}
        peaks = cls._select_distinct_peaks(cands, 8 if force_global else 3)
        cls._maybe_append_current_peak(smap, peaks, cur_x, cur_y, cur_yaw, raw_cur_err) if force_global else None
        cur_blk = cls._chamfer_ray_blocked_frac(smap, rel_x, rel_y, cur_x, cur_y, cur_yaw, laser_x=laser_x, laser_y=laser_y)
        refined = cls._refine_chamfer_peaks(smap, rel_x, rel_y, peaks, cur_x, cur_y, cur_yaw, yaw_half, force_global, laser_x, laser_y, aux=aux)
        return cls._eval_refined_accept(smap, rel_x, rel_y, cur_x, cur_y, cur_yaw, laser_x, laser_y, force_global, raw_cur_err, cur_trim, cur_inlier, cur_blk, refined)
