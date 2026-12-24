# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure helpers for Chamfer localization and drift guard."""


def can_spin_relocalize(engaged: bool, auto_mode: bool, sock, wheel_drops) -> bool:
    return bool(engaged and auto_mode and sock and not wheel_drops)


def recent_bumper_mask_if_fresh(recent: int, last_ts: float, last_rev: float, now: float, vx: float) -> int:
    if not recent or last_ts <= last_rev:
        return 0
    if (now - last_ts) > 1.2 or abs(vx) >= 0.05:
        return 0
    return recent


def format_guard_accepted_log(cur_x: float, cur_y: float, cur_yaw: float, res: dict, tier: int, skip: bool) -> tuple:
    bx, by, byaw = res["best_x"], res["best_y"], res["best_yaw"]
    if tier in (2, 3, 4):
        if skip:
            return ("info", f"[LOC_CANDIDATE] tier={tier} awaiting 2nd scan old=({cur_x:.2f},{cur_y:.2f},{cur_yaw:.2f}) err={res['cur_err']:.3f}m -> cand=({bx:.2f},{by:.2f},{byaw:.2f}) err={res['best_err']:.3f}m (dpos={res['dpos']:.2f}m, dyaw={res['dyaw_deg']:+.1f}deg)", False)
        return ("warning", f"[LOC_RECOVER] tier={tier} old=({cur_x:.2f},{cur_y:.2f},{cur_yaw:.2f}) err={res['cur_err']:.3f}m -> new=({bx:.2f},{by:.2f},{byaw:.2f}) err={res['best_err']:.3f}m (dpos={res['dpos']:.2f}m, dyaw={res['dyaw_deg']:+.1f}deg)", True)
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


def _cum_slip_hit(n_win: int, cum_dpos: float, cum_dyaw: float, abs_vth: float) -> bool:
    return n_win >= 2 and (cum_dpos >= 0.14 or (abs_vth < 0.08 and cum_dyaw >= 18.0))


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
    return "full" if full_ok else ("close_only" if close_ok else "none")


def guard_env_ready(res: dict, in_corner: bool, esp_mode: int, abs_vth: float, live_vth: float, dyaw_deg: float, elapsed_s: float) -> bool:
    if not res.get("ok") or in_corner or esp_mode in (3, 4):
        return False
    if abs_vth >= 0.08 or abs(live_vth) >= 0.08 or abs(dyaw_deg) >= 4.0:
        return False
    return elapsed_s >= 0.5


def live_env_mode_for(uerr: float, u_trim: float, u_inlier: float, abs_vth: float, ds: int, sb: float, rbf: float, full_fn, close_fn) -> str:
    full_ok = full_fn(uerr, u_trim, u_inlier, abs_vth=abs_vth, drift_streak=ds, since_bump_s=sb, ray_blocked_frac=rbf)
    close_ok = (not full_ok) and close_fn(uerr, u_trim, u_inlier, abs_vth=abs_vth, drift_streak=ds, since_bump_s=sb)
    return live_env_trust_mode_from(full_ok, close_ok)


def terrain_hazard_eligible(esp_mode: int, busy, in_corner: bool, now_c: float, last_corner_end: float, last_hazard: float) -> bool:
    if esp_mode != 1 or busy is not None or in_corner:
        return False
    return (now_c - last_corner_end) > 2.5 and (now_c - last_hazard) > 3.5

