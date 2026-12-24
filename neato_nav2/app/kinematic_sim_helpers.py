# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Map loading, pure-pursuit helpers, and reporting for kinematic_sim."""

from collections import deque
import math
import os

import numpy as np
from PIL import Image

from coverage_planner import _distance_from_obstacles, _line_clear_on_mask, _route_on_mask


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def percentile(sorted_vals: list, pct: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


_OFFS_8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def _neighbors_8(cr: int, cc: int, h: int, w: int):
    return [(cr + dr, cc + dc) for dr, dc in _OFFS_8 if 0 <= cr + dr < h and 0 <= cc + dc < w]


def _push_obs_nbr(raw_obs: np.ndarray, obs_vis: np.ndarray, comp: list, q_obs: deque, nr: int, nc: int):
    if raw_obs[nr, nc] and not obs_vis[nr, nc]:
        obs_vis[nr, nc] = True
        comp.append((nr, nc))
        q_obs.append((nr, nc))


def _push_obs_nbrs(raw_obs: np.ndarray, obs_vis: np.ndarray, comp: list, q_obs: deque, cr: int, cc: int, h: int, w: int):
    for nr, nc in _neighbors_8(cr, cc, h, w):
        _push_obs_nbr(raw_obs, obs_vis, comp, q_obs, nr, nc)


def _bfs_obs_comp(raw_obs: np.ndarray, obs_vis: np.ndarray, r0: int, c0: int) -> list:
    h, w = raw_obs.shape
    comp, q_obs = [(r0, c0)], deque([(r0, c0)])
    obs_vis[r0, c0] = True
    while q_obs:
        cr, cc = q_obs.popleft()
        _push_obs_nbrs(raw_obs, obs_vis, comp, q_obs, cr, cc, h, w)
    return comp


def _mark_obs_comp(raw_obs: np.ndarray, obs_vis: np.ndarray, solid_obs: np.ndarray, r0: int, c0: int, min_cells: float):
    if obs_vis[r0, c0]:
        return
    comp = _bfs_obs_comp(raw_obs, obs_vis, r0, c0)
    if len(comp) >= min_cells:
        rs, cs = zip(*comp)
        solid_obs[list(rs), list(cs)] = True


def compute_solid_obstacles(raw_obs: np.ndarray, res: float) -> np.ndarray:
    """Return mask of connected obstacle components with area >= 0.14 m^2."""
    obs_vis, solid_obs = np.zeros_like(raw_obs, dtype=bool), np.zeros_like(raw_obs, dtype=bool)
    min_cells = 0.14 / (res * res)
    ys, xs = np.nonzero(raw_obs)
    for r0, c0 in zip(ys.tolist(), xs.tolist()):
        _mark_obs_comp(raw_obs, obs_vis, solid_obs, r0, c0, min_cells)
    return solid_obs


def _apply_keepout_mask(free: np.ndarray, keepout_pgm: str) -> np.ndarray:
    if not (keepout_pgm and os.path.exists(keepout_pgm)):
        return free
    with Image.open(keepout_pgm) as kim:
        ko = np.array(kim.convert("L"))
    return (free & (ko >= 230)) if ko.shape == free.shape else free


def load_sim_maps(map_pgm: str, meta: dict, keepout_pgm: str = "") -> dict:
    """Load static occupancy/keepout maps and derived obstacle distance grids."""
    res, ox, oy = float(meta["resolution"]), float(meta["origin"][0]), float(meta["origin"][1])
    with Image.open(map_pgm) as im:
        arr = np.array(im.convert("L"))
    raw_obs = ~_apply_keepout_mask(arr >= 230, keepout_pgm)
    obs_dist_m = np.maximum(0.0, (_distance_from_obstacles(raw_obs, max_dist=12.0) - 0.5) * res)
    return {
        "res": res, "ox": ox, "oy": oy, "h": arr.shape[0], "w": arr.shape[1],
        "solid_obs": compute_solid_obstacles(raw_obs, res), "obs_dist_m": obs_dist_m, "safe_cells": obs_dist_m >= 0.175,
    }


def _seg_proj(ax: float, ay: float, bx: float, by: float, x: float, y: float, si: int) -> tuple:
    vx, vy = bx - ax, by - ay
    s2 = vx * vx + vy * vy
    t = clamp(((x - ax) * vx + (y - ay) * vy) / s2, 0.0, 1.0) if s2 > 1e-8 else 0.0
    return (x - (ax + t * vx)) ** 2 + (y - (ay + t * vy)) ** 2, si, t, math.sqrt(s2)


def _nearest_poly_seg(poly: list, x: float, y: float, idx_hint: int) -> tuple:
    start = max(0, idx_hint - 1)
    cands = [_seg_proj(*poly[si], *poly[si + 1], x, y, si) for si in range(start, len(poly) - 1)]
    if not cands:
        return min(max(0, idx_hint), len(poly) - 2), 0.0, 0.0, math.sqrt(1e9)
    d2, si, t, ln = min(cands, key=lambda item: item[0])
    return si, t, ln, math.sqrt(d2)


def _seg_hit_carrot(poly: list, si: int, rem: float):
    ax, ay = poly[si]
    bx, by = poly[si + 1]
    sl = math.hypot(bx - ax, by - ay)
    if sl > 1e-4 and rem <= sl:
        u = rem / sl
        return (ax + u * (bx - ax), ay + u * (by - ay)), 0.0
    return None, rem - sl


def _advance_carrot_rem(poly: list, seg: int, rem: float) -> tuple:
    si, hit = seg + 1, None
    while hit is None and si < len(poly) - 1:
        hit, rem = _seg_hit_carrot(poly, si, rem)
        si += 1
    return hit if hit is not None else (float(poly[-1][0]), float(poly[-1][1]))


def _advance_carrot(poly: list, seg: int, best_t: float, best_l: float, la: float) -> tuple:
    rem_seg = best_l * (1.0 - best_t)
    if best_l > 1e-4 and la <= rem_seg:
        u = best_t + la / best_l
        return poly[seg][0] + u * (poly[seg + 1][0] - poly[seg][0]), poly[seg][1] + u * (poly[seg + 1][1] - poly[seg][1])
    return _advance_carrot_rem(poly, seg, la - rem_seg)


def find_carrot_point(poly: list, x: float, y: float, idx_hint: int, base_la: float) -> tuple:
    """Return (cx, cy, cte, new_idx_hint) along polyline using pure pursuit."""
    if len(poly) == 1:
        gx, gy = float(poly[-1][0]), float(poly[-1][1])
        return gx, gy, math.hypot(gx - x, gy - y), idx_hint
    seg, best_t, best_l, cte = _nearest_poly_seg(poly, x, y, idx_hint)
    la = clamp(base_la - 0.55 * cte, 0.14, base_la)
    cx, cy = _advance_carrot(poly, seg, best_t, best_l, la)
    return cx, cy, cte, seg


def transit_between(runner, maps: dict, gx: float, gy: float, zid: str):
    """Transit runner cleanly from current pose to (gx, gy) on safe_cells."""
    h, res, ox, oy = maps["h"], maps["res"], maps["ox"], maps["oy"]
    safe_cells = maps["safe_cells"]
    r0, c0 = (h - 1) - (runner.y - oy) / res, (runner.x - ox) / res
    r1, c1 = (h - 1) - (gy - oy) / res, (gx - ox) / res
    if _line_clear_on_mask(safe_cells, (r0, c0), (r1, c1)):
        poly = [(runner.x, runner.y), (gx, gy)]
    else:
        chain = _route_on_mask(safe_cells, (r0, c0), (r1, c1))
        poly = [(ox + cc * res, oy + (h - 1 - rr) * res) for rr, cc in chain]
    for p1, p2 in zip(poly[:-1], poly[1:]):
        runner.follow_polyline([p1, p2], "transit", "transit", zid, (p1[0], p1[1], p2[0], p2[1]), active_clean=False)


def _pct_within(sorted_devs: list, limit: float) -> float:
    return round(100.0 * sum(1 for v in sorted_devs if v <= limit) / len(sorted_devs), 1)


def _deviation_stats(sorted_devs: list) -> dict:
    n = len(sorted_devs)
    if not n:
        return {"sample_count": 0, "sim_mean_cm": 0.0, "sim_p50_cm": 0.0, "sim_p90_cm": 0.0, "sim_p95_cm": 0.0, "sim_max_cm": 0.0, "le5_pct": 0.0, "le10_pct": 0.0}
    return {
        "sample_count": n, "sim_mean_cm": round(sum(sorted_devs) / n, 1),
        "sim_p50_cm": round(percentile(sorted_devs, 50), 1), "sim_p90_cm": round(percentile(sorted_devs, 90), 1),
        "sim_p95_cm": round(percentile(sorted_devs, 95), 1), "sim_max_cm": round(sorted_devs[-1], 1),
        "le5_pct": _pct_within(sorted_devs, 5.0), "le10_pct": _pct_within(sorted_devs, 10.0),
    }


def build_sim_report(runner) -> dict:
    summary = {
        "dur_s": round(runner.t_s, 1),
        "dist_m": round(runner.dist_m, 2),
        "collisions": len(runner.collisions),
        "collision_events": runner.collisions[:20],
    }
    summary.update(_deviation_stats(sorted(s[2] for s in runner.samples)))
    return {"summary": summary, "sim_path": runner.sim_path}
