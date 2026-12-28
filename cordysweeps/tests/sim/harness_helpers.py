# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Driver fixture construction, legacy scan check, and mission summary helpers for SITL."""

import math
import os
import shutil
import threading
import types

from .config import DummyLogger, clamp, ensure_ros_stubs

ensure_ros_stubs()
from coverage_planner import plan_coverage  # noqa: E402


def build_sim_driver(cordysweeps_driver, world, cfg, tmp_dir: str, keepout_fn):
    """Construct a bare CordySweepsDriver instance wired to the virtual world."""
    drv = cordysweeps_driver.CordySweepsDriver.__new__(cordysweeps_driver.CordySweepsDriver)
    drv.mode = "nav"
    drv.engaged = True
    drv.auto_mode = True
    drv.busy_maneuver = None
    drv.motion_profile = "edge"
    drv.amcl_pose = [0.0, 0.0, 0.0]
    drv.odom_x = 0.0
    drv.odom_y = 0.0
    drv.odom_th = 0.0
    drv.vx = 0.0
    drv.vth = 0.0
    drv.last_ranges = [4.0] * 360
    drv.latest_scan_xy = []
    drv.tf_map_odom = [0.0, 0.0, 0.0]
    drv._last_scan_ts = 0.0
    drv._last_scan_seq = 0
    drv._last_localized_scan_seq = -1
    drv._last_scan_odom = None
    drv._stationary_fix_active = False
    drv._last_reseed_ts = -999.0
    drv._high_err_streak = 0
    _init_driver_locks_and_env(drv, world, tmp_dir)
    drv.kinematics = {
        "wheel_base_m": cfg.wheel_base_m,
        "d_front_x": cfg.d_front_x,
        "laser_x_offset": cfg.laser_x_offset,
        "laser_y_offset": cfg.laser_y_offset,
        "turret_to_front_m": cfg.turret_to_front_m,
        "turret_to_rear_m": max(0.05, cfg.d_rear_r + cfg.laser_x_offset),
        "d_half_w": cfg.d_half_w,
        "wall_sensor_zero_mm": cfg.ir_zero_mm,
    }
    drv._logger_obj = DummyLogger()
    drv.get_logger = lambda: drv._logger_obj
    drv._publish_bumper_cloud = lambda: None
    drv._load_static_map = lambda: world.smap
    drv._is_world_keepout = keepout_fn
    drv.get_clock = lambda: types.SimpleNamespace(now=lambda: types.SimpleNamespace(to_msg=lambda: None))
    drv.pub_scan = types.SimpleNamespace(publish=lambda msg: None)
    return drv


def _init_driver_locks_and_env(drv, world, tmp_dir: str):
    drv._bumper_lock = threading.Lock()
    drv._tf_lock = threading.Lock()
    drv._loc_lock = threading.Lock()
    drv._chamfer_lock = threading.Lock()
    drv._bumper_hits = []
    drv._recent_tap_log = []
    drv._confirmed_obstacles = []
    drv._env_lock = threading.Lock()
    drv._env_log_odds = None
    drv._env_structural_mask = None
    drv._env_interior_clearable = None
    drv._env_added_mask = None
    drv._env_cleared_mask = None
    drv._env_last_save_ts = 0.0
    drv._live_env_version = 0
    drv._live_env_added_cells = 0
    drv._live_env_cleared_cells = 0
    drv._init_pose_sent = True
    drv._pose_fix_seq = 0
    drv._static_map_cache = world.smap
    drv.map_pgm_path = os.path.join(tmp_dir, "map.pgm")
    shutil.copy2(world.map_pgm, drv.map_pgm_path)


def _is_near_static_wall(world, hx: float, hy: float, wall_ignore_m: float) -> bool:
    col = int(round((hx - world.ox) / world.res))
    row = int(round((world.h - 1) - (hy - world.oy) / world.res))
    if not (0 <= row < world.h and 0 <= col < world.w):
        return False
    return float(world.smap_dmap[row, col]) < wall_ignore_m


def _nonwall_hit_xy(world, tx_s: float, ty_s: float, rth: float, deg: int, r: float, wall_ignore_m: float):
    if not (0.16 <= r <= 2.20):
        return None
    ang = rth + math.radians(deg)
    hx, hy = tx_s + r * math.cos(ang), ty_s + r * math.sin(ang)
    return None if _is_near_static_wall(world, hx, hy, wall_ignore_m) else (hx, hy)


def _filter_nonwall_hits(harness) -> list:
    rx, ry, rth = harness.drv.amcl_pose
    ca_s, sa_s = math.cos(rth), math.sin(rth)
    tx_s = rx + ca_s * harness.cfg.laser_x_offset - sa_s * harness.cfg.laser_y_offset
    ty_s = ry + sa_s * harness.cfg.laser_x_offset + ca_s * harness.cfg.laser_y_offset
    wall_ignore_m = 0.13 if harness.drv.motion_profile == "edge" else 0.16
    raw = (_nonwall_hit_xy(harness.world, tx_s, ty_s, rth, deg, r, wall_ignore_m) for deg, r in enumerate(harness.drv.last_ranges))
    return [pt for pt in raw if pt is not None]


def _closest_rem_poly(pts: list, rx: float, ry: float) -> list:
    best_i, best_d2, best_proj = 0, 1e9, (pts[0][0], pts[0][1])
    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        vx, vy = bx - ax, by - ay
        l2 = vx * vx + vy * vy
        t = 0.0 if l2 < 1e-9 else clamp(((rx - ax) * vx + (ry - ay) * vy) / l2, 0.0, 1.0)
        px, py = ax + t * vx, ay + t * vy
        d2 = (rx - px) ** 2 + (ry - py) ** 2
        if d2 < best_d2:
            best_d2, best_i, best_proj = d2, i, (px, py)
    return [best_proj] + list(pts[best_i + 1 :])


def _sample_rem_path(pts: list, rx: float, ry: float, lookahead_m: float) -> list:
    rem_poly = _closest_rem_poly(pts, rx, ry)
    cum_s = [0.0]
    for (ax, ay), (bx, by) in zip(rem_poly[:-1], rem_poly[1:]):
        cum_s.append(cum_s[-1] + math.hypot(bx - ax, by - ay))
    s_end = min(lookahead_m, cum_s[-1] - 0.10)
    if s_end < 0.20:
        return []
    return _interpolate_samples(rem_poly, cum_s, s_end)


def _seg_skip(sl: float, sa: float, sb: float, s_end: float) -> bool:
    return sl < 1e-6 or sb < 0.20 or sa > s_end


def _interp_seg_samples(p0: tuple, p1: tuple, sa: float, sb: float, s_end: float) -> list:
    sl = sb - sa
    if _seg_skip(sl, sa, sb, s_end):
        return []
    ax, ay = p0
    bx, by = p1
    nsub = max(1, int(math.ceil(sl / 0.10)))
    out = []
    for k in range(nsub + 1):
        u = k / float(nsub)
        sv = sa + u * sl
        if 0.20 <= sv <= s_end:
            out.append((ax + u * (bx - ax), ay + u * (by - ay), sv))
    return out


def _interpolate_samples(rem_poly: list, cum_s: list, s_end: float) -> list:
    samples = []
    for idx_s, (p0, p1) in enumerate(zip(rem_poly[:-1], rem_poly[1:])):
        samples.extend(_interp_seg_samples(p0, p1, cum_s[idx_s], cum_s[idx_s + 1], s_end))
    return samples


def _closest_sample(hx: float, hy: float, samples: list) -> tuple:
    return min((((hx - sx) ** 2 + (hy - sy) ** 2), sv) for sx, sy, sv in samples)


def _score_hits(hits: list, samples: list, corr2: float) -> tuple:
    hc, ms, dcc = 0, 1e9, False
    for hx, hy in hits:
        d2m, sm = _closest_sample(hx, hy, samples)
        if d2m <= corr2:
            hc += 1
            ms = min(ms, sm)
            dcc = dcc or (d2m <= 0.12 * 0.12 and sm <= 0.85)
    return hc, ms, dcc


def _legacy_corr_r(prof: str) -> float:
    return 0.150 if prof == "edge" else (0.165 if prof == "clean" else 0.180)


def _legacy_block_verdict(hc: int, ms: float, dcc: bool) -> tuple:
    if hc >= 4 or (dcc and hc >= 2):
        return (True, ms, hc)
    return (False, 0.0, 0)


def legacy_path_blocked(harness, pts: list, lookahead_m: float = 1.65) -> tuple:
    """Reproduces legacy _path_blocked_by_scan (wall_ignore_m=0.13, symmetric corridor=0.15)."""
    if not pts or len(pts) < 2:
        return (False, 0.0, 0)
    hits = _filter_nonwall_hits(harness)
    if not hits:
        return (False, 0.0, 0)
    samples = _sample_rem_path(pts, harness.drv.amcl_pose[0], harness.drv.amcl_pose[1], lookahead_m)
    if not samples:
        return (False, 0.0, 0)
    corr = _legacy_corr_r(harness.drv.motion_profile)
    return _legacy_block_verdict(*_score_hits(hits, samples, corr * corr))


def _percentile(devs: list, p: float) -> float:
    if not devs:
        return 0.0
    n = len(devs)
    i = (n - 1) * (p / 100.0)
    lo = int(math.floor(i))
    hi = min(n - 1, lo + 1)
    f = i - lo
    return devs[lo] * (1.0 - f) + devs[hi] * f


def _pct_under(devs: list, limit: float) -> float:
    return round(100.0 * sum(1 for v in devs if v <= limit) / len(devs), 1) if devs else 0.0


def _mean_or_zero(vals: list, scale: float = 1.0) -> float:
    return round(scale * sum(vals) / len(vals), 1) if vals else 0.0


def _max_or_zero(vals: list, scale: float = 1.0) -> float:
    return round(scale * vals[-1], 1) if vals else 0.0


def _dev_stats(devs: list, pose_errs: list) -> dict:
    return {
        "sample_count": len(devs),
        "mean_cm": _mean_or_zero(devs),
        "p50_cm": round(_percentile(devs, 50), 1),
        "p90_cm": round(_percentile(devs, 90), 1),
        "max_cm": _max_or_zero(devs),
        "le5_pct": _pct_under(devs, 5.0),
        "le10_pct": _pct_under(devs, 10.0),
        "pose_err_mean_cm": _mean_or_zero(pose_errs, 100.0),
        "pose_err_max_cm": _max_or_zero(pose_errs, 100.0),
    }


def summarize_mission(harness, initial_plan: dict) -> dict:
    summary = {
        "dur_s": round(harness.plant.t_s, 1),
        "dist_m": round(harness.plant.dist_m, 2),
        "collisions": len(harness.collisions),
        "bumper_count": len(harness.bumper_events),
        "proactive_replan_count": len(harness.proactive_replans),
        "loc_fix_count": len(harness.loc_fixes),
        "live_env_version": harness.drv._live_env_version,
        "live_env_added_cells": harness.drv._live_env_added_cells,
    }
    summary.update(_dev_stats(sorted(s[2] for s in harness.samples), sorted(harness.pose_errors_m)))
    return {
        "version": f"virtual-{harness.cfg.firmware_version}",
        "summary": summary,
        "proactive_replans": harness.proactive_replans,
        "bumper_events": harness.bumper_events,
        "collisions": harness.collisions,
        "loc_fixes": harness.loc_fixes,
        "true_path": harness.true_path,
        "mission": {"state": "completed", "actual_path": harness.true_path, "est_path": harness.actual_path},
        "preview": initial_plan,
    }


def replan_zone_stripes(harness, zdef: list, meta: dict, zp: dict):
    if not (zdef and os.path.exists(harness.live_env_pgm)):
        return
    harness._sync_driver_odom()
    replan = plan_coverage(
        zdef,
        meta,
        map_pgm=harness.world.map_pgm,
        keepout_pgm=harness.world.keepout_pgm,
        start_xy=(harness.drv.amcl_pose[0], harness.drv.amcl_pose[1]),
        live_env_pgm=harness.live_env_pgm,
    )
    if replan.get("zone_plans"):
        zp["stripe_waypoints"] = replan["zone_plans"][0].get("stripe_waypoints") or zp.get("stripe_waypoints")
