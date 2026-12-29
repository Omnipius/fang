# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Four-tier continuous Chamfer localizer (tight tracking + wide/full-yaw/global recovery)."""

import math

import numpy as np

from driver.geom_utils import wrap_angle
from driver.loc_guards import tier2_wide_jump_needs_proof, tier2_wide_proof_ok


class ChamferTiersMixin:
    @staticmethod
    def _tier1_trim_eligible(t1_inlier, t1_dpos, t1_trim, at_edge) -> bool:
        return (not at_edge) and t1_dpos <= 0.14 and t1_inlier >= 0.45 and t1_trim < 0.060

    @classmethod
    def _tier1_trim_ok(cls, cur_trim, t1_trim, t1_inlier, t1_dpos, at_edge) -> bool:
        return cls._tier1_trim_eligible(t1_inlier, t1_dpos, t1_trim, at_edge) and (t1_trim <= cur_trim - 0.002 or t1_trim < 0.040)

    @staticmethod
    def _tier1_raw_ok(raw_cur_err, t1_raw) -> bool:
        return t1_raw < 0.085 and (t1_raw <= raw_cur_err - 0.002 or t1_raw < 0.045)

    @staticmethod
    def _tier1_is_well(t1_inlier, t1_trim, at_edge, t1_dpos) -> bool:
        return t1_inlier >= 0.48 and t1_trim < 0.055 and (not at_edge) and t1_dpos <= 0.14

    @classmethod
    def _tier1_accept_flags(cls, raw_cur_err, cur_trim, t1_raw, t1_trim, t1_inlier, t1_dpos, at_edge, allow_wide):
        t1_well = cls._tier1_is_well(t1_inlier, t1_trim, at_edge, t1_dpos)
        need_wide = bool(allow_wide and not t1_well and cls._tier1_needs_wide(raw_cur_err, t1_raw, at_edge))
        acc = cls._tier1_raw_ok(raw_cur_err, t1_raw) or cls._tier1_trim_ok(cur_trim, t1_trim, t1_inlier, t1_dpos, at_edge)
        return acc, t1_well, need_wide

    @staticmethod
    def _tier1_needs_wide(raw_cur_err: float, t1_raw: float, at_edge: bool) -> bool:
        return (raw_cur_err > 0.085 and t1_raw > 0.065) or (raw_cur_err > 0.11 and at_edge) or raw_cur_err > 0.14

    @classmethod
    def _build_tier1_result(cls, smap, rel_x, rel_y, cur_x, cur_y, cur_yaw, t1x, t1y, t1yaw, raw_cur_err, cur_trim, cur_inlier, t1_raw, t1_dpos, t1_dyaw_deg):
        _, o_trim, o_inlier = cls._chamfer_eval_stats(smap, rel_x, rel_y, t1x, t1y, t1yaw)
        return {
            "ok": True, "accept": True, "tier": 1,
            "cur_err": round(raw_cur_err, 4), "best_err": round(t1_raw, 4),
            "cur_trim_err": round(cur_trim, 4), "best_trim_err": round(o_trim, 4),
            "cur_inlier": round(cur_inlier, 3), "best_inlier": round(o_inlier, 3),
            "best_x": t1x, "best_y": t1y, "best_yaw": t1yaw,
            "dpos": round(t1_dpos, 3),
            "dyaw_deg": round(t1_dyaw_deg, 1),
        }

    @staticmethod
    def _tier1_at_edge(t1x, t1y, cur_x, cur_y, t1_dyaw_deg) -> bool:
        return abs(t1x - cur_x) >= 0.175 or abs(t1y - cur_y) >= 0.175 or abs(t1_dyaw_deg) >= 13.5

    @classmethod
    def _tier1_cands(cls, smap, rel_x, rel_y, cur_x, cur_y, cur_yaw, aux):
        offs1 = np.arange(-0.20, 0.201, 0.05, dtype=np.float32)
        gx1, gy1 = np.meshgrid(cur_x + offs1, cur_y + offs1, indexing="ij")
        cx1, cy1 = cls._filter_free_cands(smap, gx1.ravel(), gy1.ravel(), require_strict_free=False)
        if cx1.size == 0:
            return []
        yaws1 = cur_yaw + np.radians(np.arange(-16, 17, 4, dtype=np.float32))
        return cls._eval_pose_grid(smap, rel_x, rel_y, cx1, cy1, yaws1, cur_x, cur_y, cur_yaw, prior_pos_w=0.015, prior_yaw_w=0.008, top_k=3, aux=aux)

    @classmethod
    def _pack_tier1_if_accepted(cls, t1_accept, smap, rel_x, rel_y, cur_x, cur_y, cur_yaw, t1x, t1y, t1yaw, raw_cur_err, cur_trim, cur_inlier, t1_raw, t1_dpos, t1_dyaw_deg):
        if not t1_accept:
            return None
        return cls._build_tier1_result(smap, rel_x, rel_y, cur_x, cur_y, cur_yaw, t1x, t1y, t1yaw, raw_cur_err, cur_trim, cur_inlier, t1_raw, t1_dpos, t1_dyaw_deg)

    @classmethod
    def _eval_tier1_track(cls, smap, rel_x, rel_y, cur_x, cur_y, cur_yaw, raw_cur_err, cur_trim, cur_inlier, allow_wide, aux=None):
        cur_well = cur_inlier >= 0.48 and cur_trim < 0.060
        cands1 = cls._tier1_cands(smap, rel_x, rel_y, cur_x, cur_y, cur_yaw, aux)
        if not cands1:
            return None, False, 9.9, False, cur_well, bool(allow_wide and raw_cur_err > 0.085)
        _, t1_raw, t1x, t1y, t1yaw = cls._fine_refine_peaks(smap, rel_x, rel_y, [cands1[0]], cur_x, cur_y, cur_yaw, xy_half_m=0.05, prior_pos_w=0.015, prior_yaw_w=0.008, aux=aux)
        _, t1_trim, t1_inlier = cls._chamfer_eval_stats(smap, rel_x, rel_y, t1x, t1y, t1yaw)
        t1_dpos, t1_dyaw_deg = math.hypot(t1x - cur_x, t1y - cur_y), math.degrees(wrap_angle(t1yaw - cur_yaw))
        at_edge = cls._tier1_at_edge(t1x, t1y, cur_x, cur_y, t1_dyaw_deg)
        t1_accept, t1_well, need_wide = cls._tier1_accept_flags(raw_cur_err, cur_trim, t1_raw, t1_trim, t1_inlier, t1_dpos, at_edge, allow_wide)
        t1_res = cls._pack_tier1_if_accepted(t1_accept, smap, rel_x, rel_y, cur_x, cur_y, cur_yaw, t1x, t1y, t1yaw, raw_cur_err, cur_trim, cur_inlier, t1_raw, t1_dpos, t1_dyaw_deg)
        return t1_res, t1_accept, t1_raw, t1_well, (cur_well and not at_edge), need_wide

    @staticmethod
    def _tier3_err_ok(best_raw3: float, raw_cur_err: float) -> bool:
        if best_raw3 < 0.072 and best_raw3 <= raw_cur_err - 0.070:
            return True
        return best_raw3 < 0.095 and best_raw3 <= raw_cur_err - 0.085 and best_raw3 <= raw_cur_err * 0.55

    @classmethod
    def _tier3_cand_ok(cls, best_raw3, raw_cur_err, second_raw3, best_inlier3, cur_inlier) -> bool:
        return cls._tier3_err_ok(best_raw3, raw_cur_err) and (second_raw3 - best_raw3 >= 0.012) and best_inlier3 >= max(0.55, cur_inlier + 0.15)

    @classmethod
    def _tier3_refined_peaks(cls, smap, rel_x, rel_y, cur_x, cur_y, cur_yaw, aux):
        offs3 = np.arange(-1.50, 1.51, 0.15, dtype=np.float32)
        gx3, gy3 = np.meshgrid(cur_x + offs3, cur_y + offs3, indexing="ij")
        cx3, cy3 = cls._filter_free_cands(smap, gx3.ravel(), gy3.ravel(), require_strict_free=True)
        if cx3.size == 0:
            return []
        yaws3 = cur_yaw + np.radians(np.arange(-180, 180, 10, dtype=np.float32))
        peaks3 = cls._select_distinct_peaks(cls._eval_pose_grid(smap, rel_x, rel_y, cx3, cy3, yaws3, cur_x, cur_y, cur_yaw, prior_pos_w=0.008, top_k=6, aux=aux), 3)
        return sorted((cls._fine_refine_peaks(smap, rel_x, rel_y, [pk], cur_x, cur_y, cur_yaw, yaw_half_deg=8, aux=aux)[1:] for pk in peaks3), key=lambda t: t[0])

    @classmethod
    def _pack_tier3_res(cls, raw_cur_err, best_raw3, cur_trim, best_trim3, cur_inlier, best_inlier3, blk, second_raw3, bx3, by3, byaw3, cur_x, cur_y, cur_yaw) -> dict:
        return {
            "ok": True, "accept": True, "tier": 3,
            "cur_err": round(raw_cur_err, 4), "best_err": round(best_raw3, 4),
            "cur_trim_err": round(cur_trim, 4), "best_trim_err": round(best_trim3, 4),
            "cur_inlier": round(cur_inlier, 3), "best_inlier": round(best_inlier3, 3),
            "best_ray_blocked": round(blk, 3), "second_err": round(second_raw3, 4),
            "best_x": bx3, "best_y": by3, "best_yaw": byaw3,
            "dpos": round(math.hypot(bx3 - cur_x, by3 - cur_y), 3),
            "dyaw_deg": round(math.degrees(wrap_angle(byaw3 - cur_yaw)), 1),
        }

    @classmethod
    def _eval_tier3_full_yaw(cls, smap, rel_x, rel_y, cur_x, cur_y, cur_yaw, raw_cur_err, cur_trim, cur_inlier, laser_x, laser_y, aux=None):
        refined3 = cls._tier3_refined_peaks(smap, rel_x, rel_y, cur_x, cur_y, cur_yaw, aux)
        if not refined3:
            return None
        best_raw3, bx3, by3, byaw3 = refined3[0]
        _, best_trim3, best_inlier3 = cls._chamfer_eval_stats(smap, rel_x, rel_y, bx3, by3, byaw3)
        second_raw3 = refined3[1][0] if len(refined3) >= 2 else 9.9
        if not cls._tier3_cand_ok(best_raw3, raw_cur_err, second_raw3, best_inlier3, cur_inlier):
            return None
        blk = cls._chamfer_ray_blocked_frac(smap, rel_x, rel_y, bx3, by3, byaw3, laser_x=laser_x, laser_y=laser_y)
        return None if blk > 0.18 else cls._pack_tier3_res(raw_cur_err, best_raw3, cur_trim, best_trim3, cur_inlier, best_inlier3, blk, second_raw3, bx3, by3, byaw3, cur_x, cur_y, cur_yaw)

    @staticmethod
    def _tier4_err_ok(best_err: float, raw_cur_err: float) -> bool:
        return best_err < 0.095 and best_err <= raw_cur_err - 0.080 and best_err <= raw_cur_err * 0.55

    @classmethod
    def _tier4_res_ok(cls, res4: dict, raw_cur_err: float) -> bool:
        best_err = float(res4.get("best_err", 9.9))
        margin_ok = float(res4.get("second_err", 9.9)) - best_err >= 0.015
        return bool(res4.get("ok") and cls._tier4_err_ok(best_err, raw_cur_err) and margin_ok and float(res4.get("best_inlier", 0.0)) >= 0.65)

    @classmethod
    def _eval_tier4_global(cls, smap, ranges, cur_x, cur_y, cur_yaw, raw_cur_err, laser_x, laser_y, aux=None, scan_kw=None):
        res4 = cls._match_scan_chamfer(smap, ranges, cur_x, cur_y, cur_yaw, force_global=True, laser_x=laser_x, laser_y=laser_y, aux=aux, **(scan_kw or {}))
        if not cls._tier4_res_ok(res4, raw_cur_err):
            return None
        res4["tier"], res4["accept"] = 4, True
        return res4

    @staticmethod
    def _tier2_beats_tier1(res2: dict, t1_accept: bool, t1_raw: float) -> bool:
        return bool(res2.get("ok") and res2.get("accept") and ((not t1_accept) or float(res2["best_err"]) <= t1_raw - 0.012 or t1_raw > 0.075))

    @classmethod
    def _tier2_proof_passes(cls, smap, rel_x, rel_y, cur_trim, cur_inlier, res2, laser_x, laser_y) -> bool:
        if not tier2_wide_jump_needs_proof(cur_trim, cur_inlier, res2):
            return True
        blk = cls._chamfer_ray_blocked_frac(smap, rel_x, rel_y, float(res2["best_x"]), float(res2["best_y"]), float(res2["best_yaw"]), laser_x=laser_x, laser_y=laser_y)
        return tier2_wide_proof_ok(cur_trim, cur_inlier, res2, blk)

    @classmethod
    def _try_tier2_wide(cls, smap, ranges, rel_x, rel_y, cur_x, cur_y, cur_yaw, cur_trim, cur_inlier, laser_x, laser_y, t1_accept, t1_raw, aux=None, scan_kw=None):
        res2 = cls._match_scan_chamfer(smap, ranges, cur_x, cur_y, cur_yaw, force_global=False, laser_x=laser_x, laser_y=laser_y, aux=aux, **(scan_kw or {}))
        if not cls._tier2_beats_tier1(res2, t1_accept, t1_raw):
            return None
        return res2 if cls._tier2_proof_passes(smap, rel_x, rel_y, cur_trim, cur_inlier, res2, laser_x, laser_y) else None

    @staticmethod
    def _need_wide_tier(allow_wide: bool, raw_cur_err: float, t1_accept: bool, t1_well: bool, cur_well: bool) -> bool:
        return bool(allow_wide and raw_cur_err > 0.085 and not (t1_accept and (t1_well or cur_well)))

    @classmethod
    def _maybe_tier2_res(cls, smap, ranges, rel_x, rel_y, cur_x, cur_y, cur_yaw, raw_cur_err, cur_trim, cur_inlier, allow_wide, laser_x, laser_y, t1_accept, t1_raw, t1_well, cur_well, aux, scan_kw=None):
        if not cls._need_wide_tier(allow_wide, raw_cur_err, t1_accept, t1_well, cur_well):
            return None
        return cls._try_tier2_wide(smap, ranges, rel_x, rel_y, cur_x, cur_y, cur_yaw, cur_trim, cur_inlier, laser_x, laser_y, t1_accept, t1_raw, aux=aux, scan_kw=scan_kw)

    @classmethod
    def _try_recovery_tiers(cls, smap, ranges, rel_x, rel_y, cur_x, cur_y, cur_yaw, raw_cur_err, cur_trim, cur_inlier, allow_wide, allow_full_yaw, allow_global, laser_x, laser_y, t1_res, t1_accept, t1_raw, t1_well, cur_well, aux=None, scan_kw=None):
        res2 = cls._maybe_tier2_res(smap, ranges, rel_x, rel_y, cur_x, cur_y, cur_yaw, raw_cur_err, cur_trim, cur_inlier, allow_wide, laser_x, laser_y, t1_accept, t1_raw, t1_well, cur_well, aux, scan_kw=scan_kw)
        if res2 is not None:
            return res2
        if t1_res is not None and (t1_raw < 0.075 or t1_well):
            return t1_res
        return cls._try_tiers_3_and_4(smap, ranges, rel_x, rel_y, cur_x, cur_y, cur_yaw, raw_cur_err, cur_trim, cur_inlier, allow_full_yaw, allow_global, cur_well, laser_x, laser_y, aux=aux, scan_kw=scan_kw)

    @staticmethod
    def _tier3_eligible(allow_full_yaw, raw_cur_err, cur_well, cur_inlier) -> bool:
        return bool(allow_full_yaw and raw_cur_err > 0.13 and not cur_well and cur_inlier < 0.50)

    @staticmethod
    def _tier4_eligible(allow_global, raw_cur_err, cur_inlier) -> bool:
        return bool(allow_global and raw_cur_err > 0.16 and cur_inlier < 0.35)

    @classmethod
    def _maybe_tier3_res(cls, smap, rel_x, rel_y, cur_x, cur_y, cur_yaw, raw_cur_err, cur_trim, cur_inlier, allow_full_yaw, cur_well, laser_x, laser_y, aux):
        if not cls._tier3_eligible(allow_full_yaw, raw_cur_err, cur_well, cur_inlier):
            return None
        return cls._eval_tier3_full_yaw(smap, rel_x, rel_y, cur_x, cur_y, cur_yaw, raw_cur_err, cur_trim, cur_inlier, laser_x, laser_y, aux=aux)

    @classmethod
    def _try_tiers_3_and_4(cls, smap, ranges, rel_x, rel_y, cur_x, cur_y, cur_yaw, raw_cur_err, cur_trim, cur_inlier, allow_full_yaw, allow_global, cur_well, laser_x, laser_y, aux=None, scan_kw=None):
        res3 = cls._maybe_tier3_res(smap, rel_x, rel_y, cur_x, cur_y, cur_yaw, raw_cur_err, cur_trim, cur_inlier, allow_full_yaw, cur_well, laser_x, laser_y, aux)
        if res3 is not None:
            return res3
        return cls._eval_tier4_global(smap, ranges, cur_x, cur_y, cur_yaw, raw_cur_err, laser_x, laser_y, aux=aux, scan_kw=scan_kw) if cls._tier4_eligible(allow_global, raw_cur_err, cur_inlier) else None

    @classmethod
    def _chamfer_track_step(
        cls, smap: dict, ranges: list, cur_x: float, cur_y: float, cur_yaw: float,
        allow_wide: bool = True, allow_full_yaw: bool = True,
        laser_x: float = -0.0929, laser_y: float = -0.0007, allow_global: bool = False,
        vx: float = 0.0, vth: float = 0.0, lds_hz: float = 5.0, lds_is_cw: bool = False,
        aux: dict = None, min_range: float = 0.16, max_range: float = 5.05, blind_sectors=None,
    ) -> dict:
        """4-tier continuous Chamfer localizer: tight tracking (Tier 1) + wide/full-yaw/global slip recovery (Tiers 2/3/4)."""
        pts = cls._extract_chamfer_pts(
            ranges, step=3, laser_x=laser_x, laser_y=laser_y,
            vx=vx, vth=vth, lds_hz=lds_hz, lds_is_cw=lds_is_cw,
            min_range=min_range, max_range=max_range, blind_sectors=blind_sectors,
        )
        if pts is None:
            return {"ok": False, "reason": "insufficient_scan"}
        rel_x, rel_y = pts
        raw_cur_err, cur_trim, cur_inlier = cls._chamfer_eval_stats(smap, rel_x, rel_y, cur_x, cur_y, cur_yaw)
        t1_res, t1_accept, t1_raw, t1_well, cur_well, need_wide = cls._eval_tier1_track(
            smap, rel_x, rel_y, cur_x, cur_y, cur_yaw, raw_cur_err, cur_trim, cur_inlier, allow_wide, aux=aux,
        )
        if t1_accept and not need_wide:
            return t1_res
        rec = cls._try_recovery_tiers(smap, ranges, rel_x, rel_y, cur_x, cur_y, cur_yaw, raw_cur_err, cur_trim, cur_inlier, allow_wide, allow_full_yaw, allow_global, laser_x, laser_y, t1_res, t1_accept, t1_raw, t1_well, cur_well, aux=aux, scan_kw={"min_range": min_range, "max_range": max_range, "blind_sectors": blind_sectors})
        if rec is not None:
            return rec
        return {
            "ok": True, "accept": False, "tier": 0,
            "cur_err": round(raw_cur_err, 4), "best_err": round(raw_cur_err, 4),
            "cur_trim_err": round(cur_trim, 4), "best_trim_err": round(cur_trim, 4),
            "cur_inlier": round(cur_inlier, 3), "best_inlier": round(cur_inlier, 3),
            "best_x": cur_x, "best_y": cur_y, "best_yaw": cur_yaw, "dpos": 0.0, "dyaw_deg": 0.0,
        }
