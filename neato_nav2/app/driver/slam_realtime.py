# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Per-ray motion deskew and fast 2-stage correlative 2 cm realtime scan-to-map aligner."""

import itertools
import math
import threading

import numpy as np

from driver.geom_utils import wrap_angle


def _empty_deskew_pts() -> tuple:
    empty = np.empty(0, dtype=np.float32)
    return empty, empty, empty, np.empty(0, dtype=np.int32)


def _apply_ray_deskew(px, py, degs_v, vx: float, vth: float, lds_hz: float, lds_is_cw: bool) -> tuple:
    if abs(float(vth)) <= 0.03 and abs(float(vx)) <= 0.03:
        return px, py
    dir_sign = -1.0 if lds_is_cw else 1.0
    dt_ray = (dir_sign * ((degs_v.astype(np.float32) - 180.0) / 360.0) / max(1.0, float(lds_hz))).astype(np.float32)
    dth = float(vth) * dt_ray
    cd, sd = np.cos(dth), np.sin(dth)
    return (float(vx) * dt_ray + cd * px - sd * py).astype(np.float32), (sd * px + cd * py).astype(np.float32)


def _valid_scan_mask(r_arr: np.ndarray, max_range: float, tilt_dropped, min_range: float = 0.16, blind_sectors=None) -> np.ndarray:
    valid = np.isfinite(r_arr) & (r_arr >= float(min_range)) & (r_arr <= float(max_range))
    if tilt_dropped is not None and len(tilt_dropped) >= 360:
        valid &= ~np.asarray(tilt_dropped[:360], dtype=bool)
    if blind_sectors is not None:
        from kinematics_calibrator_helpers import angle_in_blind_sectors
        valid &= ~np.asarray([angle_in_blind_sectors(d, blind_sectors) for d in range(360)], dtype=bool)
    return valid


def deskew_scan_points(
    ranges: list, vx: float, vth: float, lds_hz: float, lds_is_cw: bool,
    laser_x: float = -0.0929, laser_y: float = -0.0007, tilt_dropped=None,
    max_range: float = 4.20, min_range: float = 0.16, blind_sectors=None,
) -> tuple:
    """Deskew valid LIDAR rays to base_link midpoint pose using constant-velocity kinematics."""
    if ranges is None or len(ranges) < 360:
        return _empty_deskew_pts()
    r_arr, degs = np.asarray(ranges[:360], dtype=np.float32), np.arange(360, dtype=np.int32)
    valid = _valid_scan_mask(r_arr, max_range, tilt_dropped, min_range=min_range, blind_sectors=blind_sectors)
    rs, degs_v = r_arr[valid], degs[valid]
    if rs.size == 0:
        return _empty_deskew_pts()
    angs = np.radians(degs_v).astype(np.float32)
    lx_r, ly_r = _apply_ray_deskew(float(laser_x) + rs * np.cos(angs), float(laser_y) + rs * np.sin(angs), degs_v, vx, vth, lds_hz, lds_is_cw)
    return lx_r, ly_r, rs, degs_v


def _blur_likelihood(occ: np.ndarray) -> np.ndarray:
    f = occ.astype(np.float32)
    p = np.pad(f, ((0, 0), (1, 1)), mode="constant")
    h = 0.25 * p[:, :-2] + 0.50 * p[:, 1:-1] + 0.25 * p[:, 2:]
    p2 = np.pad(h, ((1, 1), (0, 0)), mode="constant")
    v = 0.25 * p2[:-2, :] + 0.50 * p2[1:-1, :] + 0.25 * p2[2:, :]
    return np.maximum(f, np.minimum(v * 1.35, 0.95))


def _blur_likelihood_coarse(occ: np.ndarray) -> np.ndarray:
    """Radius-2 separable 5-tap blur so 0.08 m (4-cell) coarse steps never alias past 2 cm walls."""
    f = occ.astype(np.float32)
    p = np.pad(f, ((0, 0), (2, 2)), mode="constant")
    h = (
        0.12 * p[:, :-4] + 0.22 * p[:, 1:-3] + 0.32 * p[:, 2:-2]
        + 0.22 * p[:, 3:-1] + 0.12 * p[:, 4:]
    )
    p2 = np.pad(h, ((2, 2), (0, 0)), mode="constant")
    v = (
        0.12 * p2[:-4, :] + 0.22 * p2[1:-3, :] + 0.32 * p2[2:-2, :]
        + 0.22 * p2[3:-1, :] + 0.12 * p2[4:, :]
    )
    return np.maximum(f, np.minimum(v * 2.5, 0.95))


def _pool2x2_max_bool(mask: np.ndarray) -> np.ndarray:
    h, w = (mask.shape[0] // 2) * 2, (mask.shape[1] // 2) * 2
    sub = mask[:h, :w].reshape(h // 2, 2, w // 2, 2)
    return sub.any(axis=(1, 3))


def _build_coarse_meta(occ: np.ndarray, bh: int, ox: float, oy: float, r0: int, c0: int, inv_res: float) -> dict:
    occ_c = _pool2x2_max_bool(occ)
    like_coarse = _blur_likelihood_coarse(occ_c)
    res_m = 1.0 / inv_res
    ch = occ_c.shape[0]
    c_ox = ox + (c0 + 0.5) * res_m
    c_oy = oy + (bh - 1 - (r0 + 2 * (ch - 1) + 0.5)) * res_m
    return {
        "like": like_coarse, "lh": ch, "lw": occ_c.shape[1],
        "r0": 0, "c0": 0, "bh": ch,
        "ox": c_ox, "oy": c_oy, "inv_res": inv_res * 0.5,
    }


def _lo_patch_bounds(builder, cx: float, cy: float, half_m: float):
    res_m = float(builder.res) if hasattr(builder, "res") else (1.0 / float(builder.inv_res))
    eff_half = min(half_m, 4.0) if res_m < 0.015 else half_m
    half_px = int(round(eff_half * builder.inv_res))
    cc = int(round((cx - builder.ox) * builder.inv_res))
    cr = (builder.h - 1) - int(round((cy - builder.oy) * builder.inv_res))
    r0, r1 = max(0, cr - half_px), min(builder.h, cr + half_px)
    c0, c1 = max(0, cc - half_px), min(builder.w, cc + half_px)
    return None if (r1 <= r0 or c1 <= c0) else (r0, r1, c0, c1, res_m)


def _snapshot_lo_patch(builder, cx: float, cy: float, half_m: float):
    with builder.lock:
        if not builder.initialized or builder.log_odds is None or builder.obs_mask is None:
            return None
        bounds = _lo_patch_bounds(builder, cx, cy, half_m)
        if bounds is None:
            return None
        r0, r1, c0, c1, res_m = bounds
        return (
            builder.log_odds[r0:r1, c0:c1].copy(),
            builder.obs_mask[r0:r1, c0:c1].copy(),
            r0, c0, builder.h, builder.ox, builder.oy, builder.inv_res, res_m,
        )


def _dilate_occ_tol(occ: np.ndarray, res_m: float) -> np.ndarray:
    dil_r = max(1, int(round(0.02 / max(0.005, res_m))))
    occ_dil = occ.copy()
    for _ in range(dil_r):
        pad_o = np.pad(occ_dil, 1, mode="constant", constant_values=False)
        occ_dil = (
            pad_o[:-2, 1:-1] | pad_o[2:, 1:-1] | pad_o[1:-1, :-2] | pad_o[1:-1, 2:]
            | pad_o[:-2, :-2] | pad_o[:-2, 2:] | pad_o[2:, :-2] | pad_o[2:, 2:] | occ_dil
        )
    return occ_dil


def _coarse_like_pair(occ: np.ndarray, bh: int, ox: float, oy: float, r0: int, c0: int, inv_res: float, res_m: float) -> tuple:
    if res_m < 0.015 and min(occ.shape) >= 8:
        coarse_meta = _build_coarse_meta(occ, bh, ox, oy, r0, c0, inv_res)
        return coarse_meta, coarse_meta["like"]
    return None, _blur_likelihood_coarse(occ)


def _extract_local_likelihood(builder, cx: float, cy: float, half_m: float = 4.5):
    snap = _snapshot_lo_patch(builder, cx, cy, half_m)
    if snap is None:
        return None
    lo_sub, obs_sub, r0, c0, bh, ox, oy, inv_res, res_m = snap
    occ = lo_sub >= 1.2
    if int(np.count_nonzero(occ)) < 40:
        return None
    like = _blur_likelihood(occ)
    coarse_meta, like_coarse = _coarse_like_pair(occ, bh, ox, oy, r0, c0, inv_res, res_m)
    return {
        "like": like, "like_coarse": like_coarse, "coarse_meta": coarse_meta,
        "occ_dil": _dilate_occ_tol(occ, res_m), "obs": obs_sub, "r0": r0, "c0": c0,
        "lh": like.shape[0], "lw": like.shape[1],
        "bh": bh, "ox": ox, "oy": oy, "inv_res": inv_res, "res_m": res_m,
    }


def _eval_single_offset(
    like: np.ndarray, base_c: np.ndarray, base_r: np.ndarray, lh: int, lw: int,
    inv_res: float, px: float, py: float, ty: float, dx: float, dy: float,
    n_pts: int, yaw_pen: float, best_sc: float, best_pose: tuple,
) -> tuple:
    cs = base_c + int(round(dx * inv_res))
    rs = base_r - int(round(dy * inv_res))
    inb = (rs >= 0) & (rs < lh) & (cs >= 0) & (cs < lw)
    if not np.any(inb):
        return best_sc, best_pose
    sc = float(np.sum(like[rs[inb], cs[inb]]))
    sc -= 0.03 * ((dx * dx + dy * dy) / (0.08 * 0.08)) * (n_pts * 0.04) + yaw_pen
    return (sc, (px + dx, py + dy, ty)) if sc > best_sc else (best_sc, best_pose)


def _eval_candidates_for_yaw(
    patch: dict, lx_s: np.ndarray, ly_s: np.ndarray,
    px: float, py: float, pth: float, yaw_deg: float,
    offs_m: tuple, n_pts: int, like_key: str = "like",
) -> tuple:
    ty = pth + math.radians(yaw_deg)
    ca, sa = math.cos(ty), math.sin(ty)
    rx_p = ca * lx_s - sa * ly_s
    ry_p = sa * lx_s + ca * ly_s
    inv_res, bh, ox, oy = patch["inv_res"], patch["bh"], patch["ox"], patch["oy"]
    r0, c0, lh, lw = patch["r0"], patch["c0"], patch["lh"], patch["lw"]
    like = patch.get(like_key, patch["like"])
    base_c = np.rint((px + rx_p - ox) * inv_res).astype(np.int32) - c0
    base_r = (bh - 1) - np.rint((py + ry_p - oy) * inv_res).astype(np.int32) - r0
    best_sc, best_pose = -1e9, (px, py, ty)
    yaw_pen = 0.02 * ((yaw_deg / 6.0) ** 2) * (n_pts * 0.04)
    for dx, dy in itertools.product(offs_m, offs_m):
        best_sc, best_pose = _eval_single_offset(
            like, base_c, base_r, lh, lw, inv_res, px, py, ty, dx, dy, n_pts, yaw_pen, best_sc, best_pose
        )
    return best_sc, best_pose


def _observed_hit_stats(patch: dict, lx_s: np.ndarray, ly_s: np.ndarray, ax: float, ay: float, ath: float) -> tuple:
    """Return (hit_frac_over_observed, n_observed_rays, hit_frac_all)."""
    if lx_s.size == 0:
        return 0.0, 0, 0.0
    ca, sa = math.cos(ath), math.sin(ath)
    cols = np.rint((ax + ca * lx_s - sa * ly_s - patch["ox"]) * patch["inv_res"]).astype(np.int32) - patch["c0"]
    rows = (patch["bh"] - 1) - np.rint((ay + sa * lx_s + ca * ly_s - patch["oy"]) * patch["inv_res"]).astype(np.int32) - patch["r0"]
    inb = (rows >= 0) & (rows < patch["lh"]) & (cols >= 0) & (cols < patch["lw"])
    if not np.any(inb):
        return 0.0, 0, 0.0
    ri, ci = rows[inb], cols[inb]
    hits = float(np.sum(patch["occ_dil"][ri, ci] & patch["obs"][ri, ci]))
    n_obs = int(np.sum(patch["obs"][ri, ci]))
    hf_all = hits / float(lx_s.size)
    hf_obs = (hits / float(n_obs)) if n_obs >= 12 else 1.0
    return hf_obs, n_obs, hf_all


def _subsample(arr_len: int, max_pts: int) -> np.ndarray:
    return np.linspace(0, arr_len - 1, min(arr_len, max_pts), dtype=np.int32)


class RealtimeMappingTracker:
    """Thread-safe incremental SE(2) pose tracker and 2 cm correlative scan-to-map aligner."""

    def __init__(self):
        self._lock = threading.Lock()
        self.last_pose = None
        self.last_eff_odom = None
        self.needs_wide_search = False
        self.reject_streak = 0

    def reset(self):
        with self._lock:
            self.last_pose = None
            self.last_eff_odom = None
            self.needs_wide_search = False
            self.reject_streak = 0

    def mark_wide_search(self):
        with self._lock:
            self.needs_wide_search = True

    def is_wide_search(self) -> bool:
        with self._lock:
            return bool(self.needs_wide_search)

    def bump_reject_streak(self) -> int:
        with self._lock:
            self.reject_streak += 1
            return self.reject_streak

    def set_odom_baseline(self, eff_odom: tuple):
        with self._lock:
            self.last_eff_odom = (float(eff_odom[0]), float(eff_odom[1]), wrap_angle(float(eff_odom[2])))

    def predict_pose(self, eff_odom: tuple) -> tuple:
        ex, ey, eth = float(eff_odom[0]), float(eff_odom[1]), float(eff_odom[2])
        with self._lock:
            lp, lo = self.last_pose, self.last_eff_odom
        if lp is None or lo is None:
            return ex, ey, eth
        lox, loy, loth = lo
        dlx, dly = ex - lox, ey - loy
        c0, s0 = math.cos(-loth), math.sin(-loth)
        bx, by = c0 * dlx - s0 * dly, s0 * dlx + c0 * dly
        dth = wrap_angle(eth - loth)
        px, py, pth = lp
        cp, sp = math.cos(pth), math.sin(pth)
        return px + cp * bx - sp * by, py + sp * bx + cp * by, wrap_angle(pth + dth)

    def commit_pose(self, x: float, y: float, th: float, eff_odom: tuple):
        with self._lock:
            self.last_pose = (float(x), float(y), wrap_angle(float(th)))
            self.last_eff_odom = (float(eff_odom[0]), float(eff_odom[1]), wrap_angle(float(eff_odom[2])))
            self.needs_wide_search = False
            self.reject_streak = 0

    @staticmethod
    def _pick_better_pose(sc: float, pose: tuple, best_sc: float, best_pose: tuple) -> tuple:
        return (sc, pose) if sc > best_sc else (best_sc, best_pose)

    @staticmethod
    def _search_stage(
        patch: dict, lx_s: np.ndarray, ly_s: np.ndarray,
        pred: tuple, yaw_range, offs_m: tuple, like_key: str = "like",
    ) -> tuple:
        best_sc, best_pose = -1e9, pred
        n_pts = int(lx_s.size)
        for yd in yaw_range:
            sc, pose = _eval_candidates_for_yaw(
                patch, lx_s, ly_s, pred[0], pred[1], pred[2], yd, offs_m, n_pts, like_key=like_key
            )
            best_sc, best_pose = RealtimeMappingTracker._pick_better_pose(sc, pose, best_sc, best_pose)
        return best_pose

    @staticmethod
    def _coarse_patch_and_key(patch: dict) -> tuple:
        cm = patch.get("coarse_meta")
        return (cm, "like") if cm else (patch, "like_coarse")

    def _coarse_search(self, patch: dict, lx_s: np.ndarray, ly_s: np.ndarray, pred: tuple, wide: bool) -> tuple:
        c_patch, c_key = self._coarse_patch_and_key(patch)
        c_yaws_w = tuple(float(y) for y in range(-24, 25, 2))
        c_offs_w = (-0.24, -0.16, -0.08, 0.0, 0.08, 0.16, 0.24)
        if wide:
            return self._search_stage(c_patch, lx_s, ly_s, pred, c_yaws_w, c_offs_w, like_key=c_key)
        c_pose = self._search_stage(c_patch, lx_s, ly_s, pred, (-8.0, -4.0, 0.0, 4.0, 8.0), (-0.12, -0.06, 0.0, 0.06, 0.12), like_key=c_key)
        hf_obs, _n_obs, _hf_all = _observed_hit_stats(patch, lx_s, ly_s, *c_pose)
        if hf_obs < 0.45:
            return self._search_stage(c_patch, lx_s, ly_s, pred, c_yaws_w, c_offs_w, like_key=c_key)
        return c_pose

    @staticmethod
    def _novel_or(novel: bool, pred_val: float, aligned_val: float) -> float:
        return pred_val if novel else aligned_val

    def _format_align_result(self, px, py, pth, ax, ay, ath, hf_obs, hf_all, n_obs) -> dict:
        novel = n_obs < 12
        return {
            "x": self._novel_or(novel, px, ax), "y": self._novel_or(novel, py, ay), "th": self._novel_or(novel, pth, ath),
            "hit_frac": round(hf_obs, 3), "hit_frac_all": round(hf_all, 3), "n_obs": n_obs,
            "dpos": round(self._novel_or(novel, 0.0, math.hypot(ax - px, ay - py)), 3),
            "dyaw_deg": round(self._novel_or(novel, 0.0, math.degrees(wrap_angle(ath - pth))), 2),
            "accepted": novel or hf_obs >= 0.30,
        }

    def align_and_score(self, builder, lx_r: np.ndarray, ly_r: np.ndarray, pred_pose: tuple, wide: bool = False) -> dict:
        px, py, pth = float(pred_pose[0]), float(pred_pose[1]), wrap_angle(float(pred_pose[2]))
        if lx_r.size < 20:
            return {"x": px, "y": py, "th": pth, "hit_frac": 0.0, "n_obs": 0, "dpos": 0.0, "dyaw_deg": 0.0, "accepted": False}
        patch = _extract_local_likelihood(builder, px, py, half_m=4.5)
        if patch is None:
            return {"x": px, "y": py, "th": pth, "hit_frac": 1.0, "n_obs": 0, "dpos": 0.0, "dyaw_deg": 0.0, "accepted": True}
        sub, f_sub = _subsample(lx_r.size, 72), _subsample(lx_r.size, 120)
        c_pose = self._coarse_search(patch, lx_r[sub], ly_r[sub], (px, py, pth), wide)
        if patch.get("res_m", 0.02) < 0.015:
            m_pose = self._search_stage(patch.get("coarse_meta") or patch, lx_r[f_sub], ly_r[f_sub], c_pose, (-2.0, -1.0, 0.0, 1.0, 2.0), (-0.04, -0.02, 0.0, 0.02, 0.04))
            ax, ay, ath = self._search_stage(patch, lx_r[f_sub], ly_r[f_sub], m_pose, (-0.5, 0.0, 0.5), (-0.02, -0.01, 0.0, 0.01, 0.02))
        else:
            ax, ay, ath = self._search_stage(patch, lx_r[f_sub], ly_r[f_sub], c_pose, (-2.0, -1.0, 0.0, 1.0, 2.0), (-0.04, -0.02, 0.0, 0.02, 0.04))
        hf_obs, n_obs, hf_all = _observed_hit_stats(patch, lx_r[f_sub], ly_r[f_sub], ax, ay, ath)
        return self._format_align_result(px, py, pth, ax, ay, ath, hf_obs, hf_all, n_obs)
