# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure helpers for MissionHelpersMixin."""

import math
import os

from battery_cal import BATT_CHARGE_DONE_MA


def pose3_valid(pose) -> bool:
    return bool(pose and len(pose) >= 3)


def status_pose(s: dict):
    return (s or {}).get("amcl") or (s or {}).get("odom")


def fuel_display_tag(raw_fuel: float) -> str:
    return f" (raw {raw_fuel:.0f}%)" if raw_fuel > 0.0 else ""


def charger_ma_over_limit(state: str, ma, limit_ma: float = None) -> bool:
    eff_lim = BATT_CHARGE_DONE_MA if limit_ma is None else float(limit_ma)
    return state != "off" and ma is not None and ma > eff_lim


def recharge_ready_eval(chg_s: str, charger_ma, fuel: float, target_pct: float, elapsed_s: float, norm_fn, parse_fn, wait_fn, done_fn) -> bool:
    if not math.isfinite(fuel):
        return False
    state, ma = norm_fn(chg_s), parse_fn(charger_ma)
    if charger_ma_over_limit(state, ma):
        return False
    if elapsed_s < wait_fn(state, ma):
        return False
    return fuel >= (done_fn(target_pct) if state == "off" else target_pct)


def battery_glitch_hit(last_good: float, fuel: float, streak: int) -> bool:
    return last_good > 0.0 and (last_good - fuel) > 15.0 and streak < 3


def engage_blocked(runner) -> bool:
    from web.config import status_hazard_active
    return bool(runner.cancel_ev.is_set() or status_hazard_active(runner.mgr.latest_status))


def _resolve_dock_xy(dock_xy) -> tuple:
    if dock_xy is not None and len(dock_xy) >= 2:
        return float(dock_xy[0]), float(dock_xy[1])
    from driver.map_persistence import load_dock_calibration
    from web.paths import active_paths
    cal = load_dock_calibration(active_paths()["dock_cal_json"])
    pose = cal.get("dock_pose")
    if isinstance(pose, (list, tuple)) and len(pose) >= 2:
        return float(pose[0]), float(pose[1])
    return 0.0, 0.0


def _grid_cell_inb(tr: int, tc: int, h: int, w: int) -> bool:
    return 0 <= tr < h and 0 <= tc < w


def _dijkstra_grid_dist(pgm_p: str, yaml_p: str, ax: float, ay: float, dx: float, dy: float):
    import numpy as np
    from PIL import Image
    from grid_ops import downsample_dijkstra_grid
    from map_yaml import classify_pgm_occ_free, parse_map_yaml
    meta = parse_map_yaml(yaml_p)
    res, ox, oy = float(meta["resolution"]), float(meta["origin"][0]), float(meta["origin"][1])
    with Image.open(pgm_p) as im:
        arr = np.array(im.convert("L"))
    _occ, free = classify_pgm_occ_free(arr, meta)
    h = arr.shape[0]
    sr, sc = (h - 1) - int(round((ay - oy) / res)), int(round((ax - ox) / res))
    tr, tc = (h - 1) - int(round((dy - oy) / res)), int(round((dx - ox) / res))
    if not _grid_cell_inb(tr, tc, h, arr.shape[1]):
        return None
    dmap = downsample_dijkstra_grid(free, (sr, sc), res, coarse_res=max(0.10, res), targets={(tr, tc)})
    val = float(dmap[tr, tc]) * res
    return val if math.isfinite(val) else None


def _has_map_files(map_pgm: str, map_yaml: str) -> bool:
    return bool(map_pgm and map_yaml and os.path.isfile(map_pgm) and os.path.isfile(map_yaml))


def estimate_dock_return_dist_m(amcl, dock_xy: tuple = None, map_pgm: str = None, map_yaml: str = None) -> float:
    """Estimate wall-aware return distance from amcl to calibrated dock pose."""
    ax, ay = float(amcl[0]), float(amcl[1])
    dx, dy = _resolve_dock_xy(dock_xy)
    fallback = 1.35 * math.hypot(ax - dx, ay - dy)
    if not _has_map_files(map_pgm, map_yaml):
        return fallback
    try:
        d = _dijkstra_grid_dist(map_pgm, map_yaml, ax, ay, dx, dy)
        return d if d is not None else fallback
    except Exception:
        return fallback
