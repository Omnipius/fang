# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure guard predicates for Chamfer localization jump rejection and clutter filtering."""

import math

from driver.geom_utils import wrap_angle


def _tier2_drift_bounds_ok(res: dict) -> bool:
    return (
        abs(float(res.get("dyaw_deg", 0.0))) <= 40.0
        and float(res.get("cur_trim_err", res.get("cur_err", 0.0))) >= 0.10
        and float(res.get("best_trim_err", res.get("best_err", 9.9))) <= 0.065
        and float(res.get("cur_inlier", 0.0)) < 0.50
    )


def _tier2_inlier_gain_ok(res: dict) -> bool:
    return (
        float(res.get("dpos", 0.0)) <= 1.50
        and float(res.get("best_err", 9.9)) <= 0.085
        and float(res.get("best_inlier", 0.0)) >= 0.55
        and (float(res.get("cur_err", 0.0)) - float(res.get("best_err", 9.9))) >= 0.10
    )


def drift_guard_tier2_metrics_ok(res: dict) -> bool:
    """Validate Tier-2/3 metrics for synchronous drift-guard stationary recovery."""
    return _tier2_drift_bounds_ok(res) and _tier2_inlier_gain_ok(res)


def _reject_tier3_jump(best_err: float, res: dict) -> bool:
    return not (best_err <= 0.065 and float(res.get("best_inlier", 0.0)) >= 0.62 and float(res.get("cur_inlier", 1.0)) < 0.35 and float(res.get("cur_trim_err", 0.0)) >= 0.14)


def _tier2_dpos_rejected(raw_dpos: float, best_err: float, is_fine: bool) -> bool:
    return raw_dpos > 0.45 and (best_err > 0.060 or is_fine)


def reject_excessive_recovery_jump(tier: int, raw_dpos: float, raw_dyaw_deg: float, res: dict, motion_profile: str) -> bool:
    """Reject large Tier-2/3 pose teleports that risk locking onto symmetric clutter."""
    best_err, is_fine = float(res.get("best_err", 9.9)), motion_profile in ("edge", "clean")
    if tier == 2:
        return abs(raw_dyaw_deg) > 45.0 or _tier2_dpos_rejected(raw_dpos, best_err, is_fine)
    return _reject_tier3_jump(best_err, res) if (tier == 3 and is_fine) else False


def is_local_clutter_only(res: dict) -> bool:
    """True when slightly elevated mean Chamfer error is driven by local clutter, not pose drift."""
    cur_err = float(res.get("cur_err", 9.9))
    cur_trim = float(res.get("cur_trim_err", cur_err))
    cur_inl = float(res.get("cur_inlier", 0.0))
    return cur_err < 0.20 and cur_trim < 0.065 and cur_inl >= 0.45


def tier2_wide_jump_needs_proof(cur_trim: float, cur_inlier: float, res2: dict) -> bool:
    """True when current pose has a partial lock and a wide Tier-2 candidate is large."""
    if not (cur_inlier >= 0.38 and cur_trim < 0.075):
        return False
    return float(res2.get("dpos", 0.0)) > 0.45 or abs(float(res2.get("dyaw_deg", 0.0))) > 35.0


def tier2_wide_proof_ok(cur_trim: float, cur_inlier: float, res2: dict, best_blk: float) -> bool:
    """Require realistic inlier/trimmed-error gain and low ray blockage for wide jumps under partial lock."""
    best_inl = float(res2.get("best_inlier", 0.0))
    best_trim = float(res2.get("best_trim_err", res2.get("best_err", 9.9)))
    req_inl = min(0.88, cur_inlier + 0.15)
    inl_ok = best_inl >= req_inl and best_inl > cur_inlier + 0.05
    trim_ok = best_trim <= min(0.045, max(0.025, cur_trim - 0.020))
    return inl_ok and trim_ok and best_blk <= 0.12


def _pending_rec_matches(pending_rec, bx: float, by: float, byaw: float, ox: float, oy: float, oth: float, now_c: float) -> bool:
    p_ts, p_tx, p_ty, p_tyaw = pending_rec
    ct_p, st_p = math.cos(p_tyaw), math.sin(p_tyaw)
    exp_x = p_tx + ct_p * ox - st_p * oy
    exp_y = p_ty + st_p * ox + ct_p * oy
    exp_yaw = wrap_angle(p_tyaw + oth)
    return (
        (now_c - p_ts) <= 12.0
        and math.hypot(bx - exp_x, by - exp_y) <= 0.28
        and abs(math.degrees(wrap_angle(byaw - exp_yaw))) <= 10.0
    )


def confirm_pending_recovery(pending_rec, bx, by, byaw, ox, oy, oth, now_c: float) -> tuple:
    """Require two consistent scans within 12s before committing a large recovery jump."""
    c_tyaw = wrap_angle(byaw - oth)
    ct_c, st_c = math.cos(c_tyaw), math.sin(c_tyaw)
    c_tx = bx - (ct_c * ox - st_c * oy)
    c_ty = by - (st_c * ox + ct_c * oy)
    if pending_rec is not None and _pending_rec_matches(pending_rec, bx, by, byaw, ox, oy, oth, now_c):
        return True, None
    return False, (now_c, c_tx, c_ty, c_tyaw)


def _live_env_strict_ok(uerr: float, u_trim: float, u_inlier: float, ray_blocked_frac: float) -> bool:
    return uerr < 0.060 and u_trim < 0.032 and u_inlier >= 0.62 and ray_blocked_frac <= 0.15


def _live_env_err_ok(uerr: float, u_trim: float, u_inlier: float, ray_blocked_frac: float) -> bool:
    if uerr < 0.038 and u_inlier >= 0.58:
        return True
    return _live_env_strict_ok(uerr, u_trim, u_inlier, ray_blocked_frac)


def live_env_scan_trusted(
    uerr: float,
    u_trim: float,
    u_inlier: float,
    abs_vth: float = 0.0,
    drift_streak: int = 0,
    since_bump_s: float = 99.0,
    ray_blocked_frac: float = 0.0,
) -> bool:
    """Gate live_env updates to tightly localized, non-rotating, non-drifted scans."""
    if abs_vth > 0.12 or drift_streak > 0 or since_bump_s < 1.5:
        return False
    return _live_env_err_ok(uerr, u_trim, u_inlier, ray_blocked_frac)


def _close_hits_err_ok(uerr: float, u_trim: float, u_inlier: float) -> bool:
    return u_trim <= 0.038 and u_inlier >= 0.35 and uerr < 0.25


def live_env_close_hits_trusted(
    uerr: float,
    u_trim: float,
    u_inlier: float,
    abs_vth: float = 0.0,
    drift_streak: int = 0,
    since_bump_s: float = 99.0,
) -> bool:
    """Gate hit-only close-range obstacle updates (no free-ray clearing) when occluded by unmapped clutter."""
    if abs_vth > 0.12 or drift_streak > 1 or since_bump_s < 0.8:
        return False
    return _close_hits_err_ok(uerr, u_trim, u_inlier)


def _reloc_small_jump(res: dict) -> bool:
    return float(res.get("dpos", 0.0)) <= 0.45 and abs(float(res.get("dyaw_deg", 0.0))) <= 40.0


def _reloc_proof_ok(res: dict) -> bool:
    return drift_guard_tier2_metrics_ok(res) and float(res.get("best_ray_blocked", 0.0)) <= 0.18


def reloc_jump_rejected(res: dict, force_global: bool) -> bool:
    """Reject large non-global Tier-2/3 relocalization jumps unless strict drift-guard proof holds."""
    if force_global or int(res.get("tier", 1)) < 2 or _reloc_small_jump(res):
        return False
    return not _reloc_proof_ok(res)


def _node_calibrated_tilt_deg(node) -> float:
    kin = getattr(node, "kinematics", None) or {}
    pitch = float(getattr(node, "tilt_pitch_deg", 0.0)) - float(kin.get("imu_pitch_zero_deg", 0.0))
    roll = float(getattr(node, "tilt_roll_deg", 0.0)) - float(kin.get("imu_roll_zero_deg", 0.0))
    return math.hypot(pitch, roll)


def _tilt_info_pair_bad(info, max_tilt_deg: float) -> bool:
    t_deg = float(info[0])
    return (not math.isfinite(t_deg)) or t_deg >= max_tilt_deg or int(info[1]) > 0


def _scan_tilt_info_unlevel(node, scan_seq, max_tilt_deg: float) -> bool:
    if scan_seq is None:
        return False
    info = (getattr(node, "_scan_tilt_info_by_seq", None) or {}).get(int(scan_seq))
    return info is not None and _tilt_info_pair_bad(info, max_tilt_deg)


def _tilt_cooldown_active(node, now_c: float, cooldown_s: float) -> bool:
    last_ts = float(getattr(node, "_last_tilt_ts", 0.0) or 0.0)
    return last_ts > 0.0 and (now_c - last_ts) < cooldown_s


def scan_unlevel_for_live_env(node, now_c: float, scan_seq=None, max_tilt_deg: float = 0.65, cooldown_s: float = 1.2) -> bool:
    """True when robot is tilted, IMU non-finite, scan dropped tilt rays, or in post-tilt cooldown."""
    tilt = _node_calibrated_tilt_deg(node)
    if (not math.isfinite(tilt)) or tilt >= max_tilt_deg:
        return True
    return _tilt_cooldown_active(node, now_c, cooldown_s) or _scan_tilt_info_unlevel(node, scan_seq, max_tilt_deg)


def _dpos_converging(win: list) -> bool:
    step_ok = all(win[i][1] <= win[i - 1][1] - 0.01 for i in range(1, len(win)))
    return step_ok and (win[0][1] - win[-1][1]) >= 0.05


def _all_win_have_err(win: list) -> bool:
    for e in win:
        if len(e) < 4:
            return False
    return True


def _err_pair_ok(prev_e, cur_e) -> bool:
    return cur_e[3] <= prev_e[3] - 0.01 and cur_e[1] <= prev_e[1] + 0.005


def _err_converging(win: list) -> bool:
    if not _all_win_have_err(win) or (win[0][3] - win[-1][3]) < 0.03:
        return False
    return all(_err_pair_ok(win[i - 1], win[i]) for i in range(1, len(win)))


def is_converging_slip_window(win: list) -> bool:
    """True when slip window shows clamped pose convergence (dpos or cur_err trending down)."""
    return len(win) >= 2 and (_dpos_converging(win) or _err_converging(win))
