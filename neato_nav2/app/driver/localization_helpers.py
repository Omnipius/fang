# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure helpers for Chamfer localization and drift guard."""

import math


def can_spin_relocalize(engaged: bool, auto_mode: bool, sock, wheel_drops) -> bool:
    return bool(engaged and auto_mode and sock and not wheel_drops)


def recent_bumper_mask_if_fresh(recent: int, last_ts: float, last_rev: float, now: float, vx: float) -> int:
    if not recent or last_ts <= last_rev:
        return 0
    if (now - last_ts) > 1.2 or abs(vx) >= 0.05:
        return 0
    return recent


def _format_tier2_log(cur_x: float, cur_y: float, cur_yaw: float, res: dict, tier: int, skip: bool) -> tuple:
    bx, by, byaw = res["best_x"], res["best_y"], res["best_yaw"]
    if skip:
        return ("info", f"[LOC_CANDIDATE] tier={tier} awaiting 2nd scan old=({cur_x:.2f},{cur_y:.2f},{cur_yaw:.2f}) err={res['cur_err']:.3f}m -> cand=({bx:.2f},{by:.2f},{byaw:.2f}) err={res['best_err']:.3f}m (dpos={res['dpos']:.2f}m, dyaw={res['dyaw_deg']:+.1f}deg)", False)
    return ("warning", f"[LOC_RECOVER] tier={tier} old=({cur_x:.2f},{cur_y:.2f},{cur_yaw:.2f}) err={res['cur_err']:.3f}m -> new=({bx:.2f},{by:.2f},{byaw:.2f}) err={res['best_err']:.3f}m (dpos={res['dpos']:.2f}m, dyaw={res['dyaw_deg']:+.1f}deg)", True)


def format_guard_accepted_log(cur_x: float, cur_y: float, cur_yaw: float, res: dict, tier: int, skip: bool) -> tuple:
    if tier in (2, 3, 4):
        return _format_tier2_log(cur_x, cur_y, cur_yaw, res, tier, skip)
    if (not skip) and (res["dpos"] >= 0.06 or abs(res["dyaw_deg"]) >= 4.0):
        return ("info", f"[LOC_TRACK] err={res['cur_err']:.3f}->{res['best_err']:.3f}m (dpos={res['dpos']:.2f}m, dyaw={res['dyaw_deg']:+.1f}deg)", False)
    return (None, "", False)


def tier1_gains(is_clean: bool, best_err: float, best_inlier: float) -> tuple:
    if not is_clean:
        return 0.65, 0.06, 0.75, 6.0
    return (0.80, 0.08, 0.90, 8.0) if (best_err < 0.055 and best_inlier >= 0.45) else (0.65, 0.06, 0.80, 7.0)


def chamfer_deskew_kwargs(vx: float, vth: float, lds_hz: float, kin: dict) -> dict:
    return {"vx": vx, "vth": vth, "lds_hz": lds_hz, "lds_is_cw": bool(kin.get("lds_is_cw", False))}


def guard_scan_too_fast(abs_vth: float, live_vth: float, valid: int) -> bool:
    return abs_vth >= 0.25 or abs(live_vth) >= 0.25 or valid < 60


def prune_slip_window(window: list, now_c: float, horizon_s: float = 1.5) -> list:
    return [e for e in (window or ()) if (now_c - float(e[0])) <= horizon_s]


def _spike_reason(dpos: float, dyaw: float, err_drop: float, abs_vth: float) -> str:
    if err_drop < 0.025:
        return ""
    yaw_thr = 18.0 if abs_vth >= 0.08 else 11.0
    if dpos >= 0.075 or dyaw >= yaw_thr:
        return f"spike dpos={dpos:.3f}m dyaw={dyaw:.1f}deg drop={err_drop:.3f}m"
    return ""


def _yaw_slip_hit(cum_dpos: float, cum_dyaw: float, abs_vth: float) -> bool:
    return abs_vth < 0.06 and cum_dyaw >= 20.0 and cum_dpos >= 0.035


def _cum_slip_hit(n_win: int, cum_dpos: float, cum_dyaw: float, abs_vth: float) -> bool:
    return n_win >= 2 and (cum_dpos >= 0.14 or _yaw_slip_hit(cum_dpos, cum_dyaw, abs_vth))


def _slip_or_tilt_reason(dpos: float, dyaw: float, n_win: int, cum_dpos: float, cum_dyaw: float, tilt_deg: float, abs_vth: float = 0.0) -> str:
    if _cum_slip_hit(n_win, cum_dpos, cum_dyaw, abs_vth):
        return f"slip n={n_win} cum_dpos={cum_dpos:.3f}m cum_dyaw={cum_dyaw:.1f}deg"
    if tilt_deg >= 3.5 and (dpos >= 0.045 or dyaw >= 6.0):
        return f"tilt={tilt_deg:.1f}deg dpos={dpos:.3f}m dyaw={dyaw:.1f}deg"
    return ""


def _hazard_reason(dpos: float, dyaw: float, err_drop: float, n_win: int, cum_dpos: float, cum_dyaw: float, tilt_deg: float, abs_vth: float = 0.0) -> str:
    return _spike_reason(dpos, dyaw, err_drop, abs_vth) or _slip_or_tilt_reason(dpos, dyaw, n_win, cum_dpos, cum_dyaw, tilt_deg, abs_vth)


def _hazard_match_eligible(res: dict, vx: float, vth: float) -> bool:
    if int(res.get("tier", 1)) != 1 or float(res.get("best_err", 9.9)) >= 0.095:
        return False
    return vx >= 0.015 or abs(vth) >= 0.08


def _append_slip_if_large(win: list, now_c: float, dpos: float, dyaw: float, err_drop: float) -> None:
    if err_drop >= 0.015 and (dpos >= 0.025 or dyaw >= 3.0):
        win.append((now_c, dpos, dyaw))


def eval_terrain_hazard(res: dict, window: list, now_c: float, vx: float, vth: float, tilt_deg: float) -> tuple:
    """Detect sudden odom-vs-LIDAR slip or tilt-assisted climb during forward/turning motion."""
    if not _hazard_match_eligible(res, vx, vth):
        return False, "", prune_slip_window(window, now_c)
    dpos, dyaw = float(res.get("dpos", 0.0)), abs(float(res.get("dyaw_deg", 0.0)))
    err_drop = float(res.get("cur_err", 0.0)) - float(res.get("best_err", 9.9))
    win = prune_slip_window(window, now_c)
    _append_slip_if_large(win, now_c, dpos, dyaw, err_drop)
    reason = _hazard_reason(dpos, dyaw, err_drop, len(win), sum(e[1] for e in win), sum(e[2] for e in win), tilt_deg, abs(vth))
    return (True, reason, []) if reason else (False, "", win)


def live_env_trust_mode_from(full_ok: bool, close_ok: bool) -> str:
    if full_ok:
        return "full"
    return "close_only" if close_ok else "none"


def _guard_vel_ok(abs_vth: float, live_vth: float, dyaw_deg: float) -> bool:
    return abs_vth < 0.08 and abs(live_vth) < 0.08 and abs(dyaw_deg) < 4.0


def guard_env_ready(res: dict, in_corner: bool, esp_mode: int, abs_vth: float, live_vth: float, dyaw_deg: float, elapsed_s: float) -> bool:
    if not res.get("ok") or in_corner or esp_mode in (3, 4):
        return False
    return _guard_vel_ok(abs_vth, live_vth, dyaw_deg) and elapsed_s >= 0.5


def live_env_mode_for(uerr: float, u_trim: float, u_inlier: float, abs_vth: float, ds: int, sb: float, rbf: float, full_fn, close_fn) -> str:
    full_ok = full_fn(uerr, u_trim, u_inlier, abs_vth=abs_vth, drift_streak=ds, since_bump_s=sb, ray_blocked_frac=rbf)
    close_ok = (not full_ok) and close_fn(uerr, u_trim, u_inlier, abs_vth=abs_vth, drift_streak=ds, since_bump_s=sb)
    return live_env_trust_mode_from(full_ok, close_ok)


def terrain_hazard_eligible(esp_mode: int, busy, in_corner: bool, now_c: float, last_corner_end: float, last_hazard: float) -> bool:
    if esp_mode != 1 or busy is not None or in_corner:
        return False
    return (now_c - last_corner_end) > 2.5 and (now_c - last_hazard) > 3.5


def live_env_err_ok_ray(uerr: float, u_trim: float) -> bool:
    return 0.038 <= uerr < 0.060 and u_trim < 0.032


def guard_env_skip_or_run(res: dict) -> bool:
    return not res.get("accept") and float(res.get("cur_err", 9.9)) >= 0.060


def rear_impact_metrics_ok(res: dict) -> bool:
    err_drop = float(res["cur_err"]) - float(res["best_err"])
    return float(res["best_err"]) < 0.080 and err_drop >= 0.035 and (float(res["dpos"]) >= 0.09 or abs(float(res["dyaw_deg"])) >= 15.0)


def mapping_feed_vel(item) -> tuple:
    if len(item) >= 9:
        return item[7], item[8]
    return None, None


def stop_ev_is_set(stop_ev) -> bool:
    return stop_ev is not None and stop_ev.is_set()


def is_stopped_odom(esp_mode: int, vx: float, vth: float) -> bool:
    return int(esp_mode) == 0 and abs(float(vx)) <= 0.015 and abs(float(vth)) <= 0.02


def reloc_reason_str(force_global: bool, cur_err: float) -> str:
    return "pose_ok" if (not force_global and cur_err <= 0.10) else "no_confident_match"


def is_drift_or_pending(streak: int, pending_rec_active: bool) -> bool:
    return streak >= 6 or (pending_rec_active and streak >= 4)


def guard_can_allow_rec(abs_vth: float, is_stationary: bool, last_reseed_ts: float, now_ts: float, pending_rec: bool) -> bool:
    base_gap = 2.0 if is_stationary else 4.0
    min_gap = 0.0 if pending_rec else base_gap
    vth_lim = 0.12 if is_stationary else 0.06
    return abs_vth < vth_lim and (now_ts - last_reseed_ts) >= min_gap


def guard_active_base(engaged: bool, auto_mode: bool, mode: str, blocked: bool) -> bool:
    return bool(engaged and auto_mode and mode == "nav" and not blocked)


def is_stationary_vel(vx: float, vth: float) -> bool:
    return abs(float(vx)) < 0.015 and abs(float(vth)) < 0.02


def is_tier2_large_step(tier: int, raw_dpos: float, raw_dyaw_deg: float) -> bool:
    return tier in (2, 3, 4) and (raw_dpos >= 0.30 or abs(raw_dyaw_deg) >= 15.0)


def odom_kw_dict(scan_odom) -> dict:
    return {"ox": scan_odom[0], "oy": scan_odom[1], "oth": scan_odom[2]} if scan_odom is not None else {}


def reloc_rejected_payload(res: dict, force_global: bool) -> dict:
    if not res.get("ok"):
        return {"reseeded": False, **res}
    return {"reseeded": False, "cur_err": res["cur_err"], "best_err": res["best_err"], "reason": reloc_reason_str(force_global, res["cur_err"])}


def _skip_state_ready(last_odom, last_err: float, last_ts: float, is_stationary: bool, now_c: float) -> bool:
    return is_stationary and last_odom is not None and last_err < 0.065 and (now_c - last_ts) < 2.0


def stationary_skip_due(last_odom, last_err: float, last_ts: float, ox: float, oy: float, oth: float, is_stationary: bool, now_c: float, wrap_fn) -> bool:
    if not _skip_state_ready(last_odom, last_err, last_ts, is_stationary, now_c):
        return False
    return math.hypot(ox - last_odom[0], oy - last_odom[1]) < 0.015 and abs(wrap_fn(oth - last_odom[2])) < 0.02


def _rear_state_ok(skip_pose_fix: bool, tier: int, vx: float, in_corner: bool) -> bool:
    return (not skip_pose_fix) and tier == 1 and vx < -0.015 and not in_corner


def rear_impact_ok(skip_pose_fix: bool, tier: int, vx: float, in_corner: bool, now: float, corner_end: float, last_bump: float) -> bool:
    if not _rear_state_ok(skip_pose_fix, tier, vx, in_corner):
        return False
    return (now - corner_end) > 4.0 and (now - last_bump) > 4.0


def build_chamfer_aux_dict(nav_smap, ir_mm: float, ir_dropped: bool, bmask: int, pts_fn):
    if nav_smap is None:
        return None
    ax, ay, aw = [], [], []
    if 0.0 < ir_mm < 140.0 and not ir_dropped:
        ax.append(0.0); ay.append(-(0.168 + ir_mm / 1000.0)); aw.append(0.08)
    _append_bmask_aux(ax, ay, aw, bmask, pts_fn)
    return {"x": ax, "y": ay, "w": aw, "smap": nav_smap} if ax else None


def _append_bmask_aux(ax: list, ay: list, aw: list, bmask: int, pts_fn) -> None:
    if not bmask or pts_fn is None:
        return
    pts = pts_fn(bmask)
    w_each = 0.06 / max(1, len(pts))
    for lx, ly in pts:
        ax.append(float(lx)); ay.append(float(ly)); aw.append(w_each)


def scan_odom_valid(scan_odom, cur_ox: float, cur_oy: float, cur_oth: float, wrap_fn) -> bool:
    return math.hypot(float(scan_odom[0]) - cur_ox, float(scan_odom[1]) - cur_oy) <= 0.35 and abs(wrap_fn(float(scan_odom[2]) - cur_oth)) <= 0.50


def clamped_tier1_pose(cur_x: float, cur_y: float, cur_yaw: float, bx: float, by: float, byaw: float, gains: tuple, raw_dpos: float, raw_dyaw_deg: float, wrap_fn) -> tuple:
    alpha_pos, max_dpos, alpha_yaw, max_dyaw_deg = gains
    sx, sy = alpha_pos * (bx - cur_x), alpha_pos * (by - cur_y)
    sd = math.hypot(sx, sy)
    if sd > max_dpos:
        sx, sy = sx * (max_dpos / sd), sy * (max_dpos / sd)
    lim = math.radians(max_dyaw_deg)
    return (cur_x + sx, cur_y + sy, wrap_fn(cur_yaw + max(-lim, min(lim, alpha_yaw * wrap_fn(byaw - cur_yaw)))), raw_dpos < 0.012 and abs(raw_dyaw_deg) < 0.4)


def drift_update_skipped(profile: str, in_corner: bool, cur_err: float) -> bool:
    return profile not in ("clean", "edge") or in_corner or cur_err < 0.22


def reloc_missing_map_reason(stale: bool) -> str:
    return "stale_or_frozen_scan" if stale else "no_static_map"


def env_pose_stats_tuple(res: dict, cur_x: float, cur_y: float, cur_yaw: float) -> tuple:
    if res.get("accept"):
        uerr = float(res.get("best_err", 9.9))
        return float(res["best_x"]), float(res["best_y"]), float(res["best_yaw"]), uerr, float(res.get("best_trim_err", uerr)), float(res.get("best_inlier", 1.0))
    uerr = float(res.get("cur_err", 9.9))
    return cur_x, cur_y, cur_yaw, uerr, float(res.get("cur_trim_err", uerr)), float(res.get("cur_inlier", 1.0))


