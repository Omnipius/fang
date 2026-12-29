# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure helpers for Chamfer localization and drift guard."""

import math
import threading

from chassis_geom import turret_extent_rear_m  # noqa: F401
from driver.dock_controller_helpers import clear_named_ev, dock_hazard_active
from driver.loc_guards import is_converging_slip_window

_TILT_LOCK_INIT = threading.Lock()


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


def emit_guard_log(logger, lvl, msg: str) -> None:
    """Emit guard log on separate call-site lines for ROS 2 logger severity safety."""
    if lvl == "warning":
        logger.warning(msg)
    elif lvl == "info":
        logger.info(msg)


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


def chamfer_deskew_kwargs(vx: float, vth: float, lds_hz: float, kin: dict, min_range: float = 0.16, max_range: float = 5.05) -> dict:
    return {"vx": vx, "vth": vth, "lds_hz": lds_hz, "lds_is_cw": bool(kin.get("lds_is_cw", False)), "min_range": float(min_range), "max_range": float(max_range), "blind_sectors": kin.get("blind_sectors_deg")}


def guard_scan_too_fast(abs_vth: float, live_vth: float, valid: int) -> bool:
    return abs_vth >= 0.25 or abs(live_vth) >= 0.25 or valid < 60


def prune_slip_window(window: list, now_c: float, horizon_s: float = 2.0) -> list:
    return [e for e in (window or ()) if (now_c - float(e[0])) <= horizon_s]


def _is_slip_sample(dpos: float, dyaw: float, err_drop: float) -> bool:
    return err_drop >= 0.015 and (dpos >= 0.025 or dyaw >= 3.0)


def _is_converging_dpos(win: list) -> bool: return is_converging_slip_window(win)


def _slip_window_stats(win: list) -> tuple:
    n_win = len(win)
    span_s = (win[-1][0] - win[0][0]) if n_win >= 2 else 0.0
    cum_dpos = sum(min(e[1], 0.075) for e in win)
    cum_dyaw = sum(min(e[2], 12.0) for e in win)
    return n_win, span_s, cum_dpos, cum_dyaw


def _sustained_window_ready(n_win: int, span_s: float, min_n: int, min_span: float) -> bool:
    return n_win >= min_n and span_s >= min_span


def _yaw_slip_hit(cum_dpos: float, cum_dyaw: float, abs_vth: float) -> bool:
    return abs_vth < 0.06 and cum_dyaw >= 22.0 and cum_dpos >= 0.045


def _sustained_slip_hit(n_win: int, span_s: float, cum_dpos: float, cum_dyaw: float, abs_vth: float, converging: bool) -> bool:
    if converging or not _sustained_window_ready(n_win, span_s, 3, 0.55):
        return False
    return cum_dpos >= 0.14 or _yaw_slip_hit(cum_dpos, cum_dyaw, abs_vth)


def _tilt_motion_hit(cum_dpos: float, cum_dyaw: float, abs_vth: float) -> bool:
    return cum_dpos >= 0.06 or (abs_vth < 0.06 and cum_dyaw >= 10.0)


def _sustained_tilt_hit(n_win: int, span_s: float, cum_dpos: float, cum_dyaw: float, tilt_deg: float, abs_vth: float, converging: bool, tilt_thresh_deg: float = 3.5) -> bool:
    if not math.isfinite(tilt_deg) or tilt_deg < tilt_thresh_deg or converging:
        return False
    return _sustained_window_ready(n_win, span_s, 2, 0.30) and _tilt_motion_hit(cum_dpos, cum_dyaw, abs_vth)


def _sustained_hazard_reason(win: list, tilt_deg: float, abs_vth: float, tilt_thresh_deg: float = 3.5) -> str:
    n_win, span_s, cum_dpos, cum_dyaw = _slip_window_stats(win)
    conv = _is_converging_dpos(win)
    if _sustained_slip_hit(n_win, span_s, cum_dpos, cum_dyaw, abs_vth, conv):
        return f"sustained_slip n={n_win} span={span_s:.2f}s cum_dpos={cum_dpos:.3f}m cum_dyaw={cum_dyaw:.1f}deg"
    if _sustained_tilt_hit(n_win, span_s, cum_dpos, cum_dyaw, tilt_deg, abs_vth, conv, tilt_thresh_deg=tilt_thresh_deg):
        return f"sustained_tilt={tilt_deg:.1f}deg n={n_win} span={span_s:.2f}s cum_dpos={cum_dpos:.3f}m cum_dyaw={cum_dyaw:.1f}deg"
    return ""


def _hazard_match_eligible(res: dict, vx: float, vth: float) -> bool:
    if int(res.get("tier", 1)) != 1 or float(res.get("best_err", 9.9)) >= 0.095:
        return False
    return abs(vx) >= 0.015 or abs(vth) >= 0.08


def _wild_jump_mag_ok(res: dict) -> bool:
    return float(res.get("dpos", 0.0)) >= 0.18 or abs(float(res.get("dyaw_deg", 0.0))) >= 25.0


def _tier2_metrics_ok(res: dict) -> bool:
    err_drop = float(res.get("cur_err", 0.0)) - float(res.get("best_err", 9.9))
    return int(res.get("tier", 1)) >= 2 and float(res.get("best_err", 9.9)) < 0.095 and float(res.get("best_inlier", 0.0)) >= 0.50 and err_drop >= 0.08


def _tier2_wild_sample(res: dict, vx: float, vth: float) -> bool:
    if abs(vx) < 0.015 and abs(vth) < 0.08:
        return False
    return _tier2_metrics_ok(res) and _wild_jump_mag_ok(res)


def _unaccepted_wild_sample(res: dict, vx: float, vth: float) -> bool:
    if res.get("accept") or (abs(vx) < 0.015 and abs(vth) < 0.08):
        return False
    return float(res.get("cur_err", 0.0)) >= 0.18 and float(res.get("cur_trim_err", res.get("cur_err", 0.0))) >= 0.12


def _eval_tier2_wild_hazard(res: dict, window: list, now_c: float, tilt_deg: float) -> tuple:
    win = prune_slip_window(window, now_c)
    dpos, dyaw = float(res.get("dpos", 0.0)), abs(float(res.get("dyaw_deg", 0.0)))
    win.append((now_c, dpos, dyaw))
    n_win, span_s, _cd, _cy = _slip_window_stats(win)
    if n_win >= 2 and (span_s >= 0.35 or (math.isfinite(tilt_deg) and tilt_deg >= 2.8)):
        return True, f"wild_tier{int(res.get('tier', 2))} n={n_win} span={span_s:.2f}s dpos={dpos:.2f}m dyaw={dyaw:.1f}deg tilt={tilt_deg:.1f}deg", []
    return False, "", win


def _wild_tilt_fast_trip(n_win: int, span_s: float, tilt_deg: float) -> bool:
    return math.isfinite(tilt_deg) and tilt_deg >= 2.8 and n_win >= 2 and span_s >= 0.35


def _wild_unaccepted_tripped(n_win: int, span_s: float, tilt_deg: float) -> bool:
    return (n_win >= 3 and span_s >= 0.80) or _wild_tilt_fast_trip(n_win, span_s, tilt_deg)


def _eval_unaccepted_wild_hazard(res: dict, window: list, now_c: float, tilt_deg: float) -> tuple:
    win = prune_slip_window(window, now_c)
    cur_err = float(res.get("cur_err", 0.0))
    win.append((now_c, min(cur_err, 0.25), 0.0))
    n_win, span_s, _cd, _cy = _slip_window_stats(win)
    if _wild_unaccepted_tripped(n_win, span_s, tilt_deg):
        return True, f"wild_unaccepted n={n_win} span={span_s:.2f}s err={cur_err:.2f}m tilt={tilt_deg:.1f}deg", []
    return False, "", win


def _eval_tier1_hazard(res: dict, window: list, now_c: float, vth: float, tilt_deg: float, tilt_thresh_deg: float) -> tuple:
    dpos, dyaw = float(res.get("dpos", 0.0)), abs(float(res.get("dyaw_deg", 0.0)))
    err_drop = float(res.get("cur_err", 0.0)) - float(res.get("best_err", 9.9))
    if not _is_slip_sample(dpos, dyaw, err_drop):
        return False, "", []
    win = prune_slip_window(window, now_c)
    win.append((now_c, dpos, dyaw, float(res.get("cur_err", 0.0))))
    reason = _sustained_hazard_reason(win, tilt_deg, abs(vth), tilt_thresh_deg=tilt_thresh_deg)
    return (True, reason, []) if reason else (False, "", win)


def _finite_vels(vx: float, vth: float) -> bool:
    return math.isfinite(vx) and math.isfinite(vth)


def eval_terrain_hazard(res: dict, window: list, now_c: float, vx: float, vth: float, tilt_deg: float, tilt_thresh_deg: float = 3.5) -> tuple:
    """Detect sustained multi-scan odom-vs-LIDAR mismatch, wild disagreement, or tilt climb during motion."""
    if not _finite_vels(vx, vth):
        return False, "", prune_slip_window(window, now_c)
    if _tier2_wild_sample(res, vx, vth):
        return _eval_tier2_wild_hazard(res, window, now_c, tilt_deg)
    if _unaccepted_wild_sample(res, vx, vth):
        return _eval_unaccepted_wild_hazard(res, window, now_c, tilt_deg)
    if not _hazard_match_eligible(res, vx, vth):
        return False, "", prune_slip_window(window, now_c)
    return _eval_tier1_hazard(res, window, now_c, vth, tilt_deg, tilt_thresh_deg)


def _tilt_hazard_eligible(esp_mode: int, busy, now_c: float, last_hazard_ts: float, in_corner: bool = False) -> bool:
    return esp_mode in (1, 2) and not in_corner and busy not in ("dock_backup", "undock", "auto_cal") and (now_c - last_hazard_ts) > 3.5


def _extreme_tilt_tripped(tilt_deg: float, dur: float, tilt_thresh_deg: float) -> bool:
    return (tilt_deg >= 6.5 and dur >= 0.25) or (tilt_deg >= max(4.5, tilt_thresh_deg + 1.0) and dur >= 0.55)


def _tilt_reading_out_of_range(tilt_deg: float, tilt_thresh_deg: float) -> bool:
    return (not math.isfinite(tilt_deg)) or tilt_deg < max(4.2, tilt_thresh_deg + 0.7)


def eval_sustained_tilt_hazard(tilt_deg: float, since_ts: float, now_c: float, esp_mode: int, busy, last_hazard_ts: float, tilt_thresh_deg: float = 3.5, in_corner: bool = False) -> tuple:
    """Detect sustained extreme chassis tilt directly from IMU telemetry even with sparse LIDAR."""
    if not _tilt_hazard_eligible(esp_mode, busy, now_c, last_hazard_ts, in_corner=in_corner) or _tilt_reading_out_of_range(tilt_deg, tilt_thresh_deg):
        return False, "", 0.0
    t0 = since_ts if since_ts > 0.0 else now_c
    dur = max(0.0, now_c - t0)
    if _extreme_tilt_tripped(tilt_deg, dur, tilt_thresh_deg):
        return True, f"sustained_extreme_tilt={tilt_deg:.1f}deg dur={dur:.2f}s", 0.0
    return False, "", t0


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


def terrain_hazard_eligible(esp_mode: int, busy, in_corner: bool, now_c: float, last_corner_end: float, last_hazard: float, last_undock: float = 0.0) -> bool:
    if esp_mode != 1 or busy is not None or in_corner:
        return False
    return min(now_c - last_corner_end, now_c - last_undock) > 2.5 and (now_c - last_hazard) > 3.5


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


def _ir_side_sign(wall_sensor: str) -> int:
    ws = str(wall_sensor or "right").strip().lower()
    if ws == "left":
        return 1
    return -1 if ws == "right" else 0


def _ir_aux_valid(side: int, ir_mm: float, ir_dropped: bool) -> bool:
    return side != 0 and 0.0 < ir_mm < 140.0 and not ir_dropped


def build_chamfer_aux_dict(nav_smap, ir_mm: float, ir_dropped: bool, bmask: int, pts_fn, d_half_w: float = 0.168, wall_sensor: str = "right", wall_zero_mm: float = 0.0):
    if nav_smap is None:
        return None
    ax, ay, aw = [], [], []
    side = _ir_side_sign(wall_sensor)
    ir_gap = (ir_mm - float(wall_zero_mm)) if ir_mm >= 0.0 else -1.0
    if _ir_aux_valid(side, ir_gap, ir_dropped):
        ax.append(0.0); ay.append(side * (float(d_half_w) + ir_gap / 1000.0)); aw.append(0.08)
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


def calibrated_tilt_deg(driver) -> float:
    kin = getattr(driver, "kinematics", None) or {}
    pitch = float(getattr(driver, "tilt_pitch_deg", 0.0)) - float(kin.get("imu_pitch_zero_deg", 0.0))
    roll = float(getattr(driver, "tilt_roll_deg", 0.0)) - float(kin.get("imu_roll_zero_deg", 0.0))
    return math.hypot(pitch, roll)


def has_motion_transport(driver) -> bool:
    be = getattr(driver, "backend", None)
    return bool(getattr(driver, "sock", None) is not None or (be is not None and getattr(be, "uses_nav2_controller", False)))


def stop_wheels_for_guard(driver) -> None:
    be = getattr(driver, "backend", None)
    if be is not None and getattr(be, "uses_nav2_controller", False):
        if hasattr(be, "stop_wheels"):
            be.stop_wheels()
        else:
            be.stop()
        return
    driver._send_line("#STOP_WHEELS")


def trip_terrain_hazard(node, now_c: float, reason: str, log_prefix: str = "Odom-vs-LIDAR mismatch") -> None:
    node._last_terrain_hazard_ts = node._last_bump_ts = now_c
    stop_wheels_for_guard(node)
    node.snag_ev.set()
    node.move_done_ev.set()
    if hasattr(node, "_notify_motion"):
        node._notify_motion()
    node.get_logger().warning(f"[TERRAIN_HAZARD] {log_prefix} ({reason}) -> stopped wheels & escaping hazard")


def _direct_tilt_active(node) -> bool:
    ev = getattr(node, "goal_cancel_ev", None)
    return bool(getattr(node, "engaged", False) and getattr(node, "auto_mode", False) and not dock_hazard_active(node) and not (ev is not None and ev.is_set()))


def _check_direct_tilt_locked(node, now_c: float) -> bool:
    if not _direct_tilt_active(node):
        node._sustained_tilt_since = 0.0
        return False
    tripped, reason, new_since = eval_sustained_tilt_hazard(
        calibrated_tilt_deg(node), float(getattr(node, "_sustained_tilt_since", 0.0) or 0.0), now_c,
        int(getattr(node, "esp_mode", 0)), getattr(node, "busy_maneuver", None),
        float(getattr(node, "_last_terrain_hazard_ts", 0.0) or 0.0),
        tilt_thresh_deg=float(getattr(node, "terrain_tilt_thresh_deg", 3.5)),
        in_corner=bool(getattr(node, "_in_corner_maneuver", False)),
    )
    node._sustained_tilt_since = new_since
    if tripped:
        trip_terrain_hazard(node, now_c, reason, log_prefix="Extreme chassis tilt")
    return tripped


def _get_tilt_lock(node):
    with _TILT_LOCK_INIT:
        mu = getattr(node, "_tilt_hazard_lock", None)
        if mu is None:
            mu = threading.Lock()
            node._tilt_hazard_lock = mu
        return mu


def check_direct_tilt_hazard(node, now_c: float) -> bool:
    """Trip terrain hazard directly on sustained extreme IMU tilt regardless of valid LIDAR rays."""
    with _get_tilt_lock(node):
        return _check_direct_tilt_locked(node, now_c)


def spin_alive(drv) -> bool:
    ce = getattr(drv, "goal_cancel_ev", None)
    return can_spin_relocalize(drv.engaged, drv.auto_mode, drv.sock, dock_hazard_active(drv)) and not (ce is not None and ce.is_set())


def clear_spin_ev(drv, ev) -> None:
    ev.clear(); [clear_named_ev(drv, n) for n in ("stalled_ev", "snag_ev", "bumper_ev", "obstacle_ev")]


def wait_spin_ev(drv, ev, timeout_s: float, stop_on_obstacle: bool = False) -> bool:
    if hasattr(drv, "_wait_motion_ev"):
        return drv._wait_motion_ev(ev, timeout_s, stop_on_bumper=True, stop_on_obstacle=stop_on_obstacle) == "done" and spin_alive(drv)
    ok = ev.wait(timeout=timeout_s)
    if not ok:
        drv._send_line("#STOP_WHEELS")
    return bool(ok and spin_alive(drv))


def _one_spin_sweep(drv, ang: float) -> bool:
    if not spin_alive(drv):
        return False
    clear_spin_ev(drv, drv.rotate_done_ev)
    if drv._send_line(f"#ROTATE_REL {ang:.4f}") is False: return False
    if not wait_spin_ev(drv, drv.rotate_done_ev, 5.0):
        return False
    drv._wait_fresh_scan(timeout=2.5)
    return True


def run_spin_sweeps(drv) -> None:
    if _one_spin_sweep(drv, 0.60) and _one_spin_sweep(drv, -0.60) and spin_alive(drv):
        drv._clear_costmaps()


