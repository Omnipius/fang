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

