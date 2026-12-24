# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure coarse-grid frontier detection, Dijkstra reachability, and A* LOS path planning."""

from collections import deque
import heapq
import math

import numpy as np

from grid_ops import disk_dilation


def _pool_coarse(raw_grid: np.ndarray, res: float, coarse_res: float = 0.06) -> tuple:
    h, w = raw_grid.shape
    k = max(1, int(round(float(coarse_res) / max(1e-4, float(res)))))
    hc, wc = (h + k - 1) // k, (w + k - 1) // k
    pad_h, pad_w = hc * k - h, wc * k - w
    pad = np.pad(raw_grid, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=205) if (pad_h or pad_w) else raw_grid
    blk = pad.reshape(hc, k, wc, k)
    occ_c = (blk < 100).any(axis=(1, 3))
    free_c = (blk >= 230).any(axis=(1, 3)) & (~occ_c)
    unk_c = (~occ_c) & (~free_c)
    return free_c, occ_c, unk_c, k, float(k) * float(res)


def _pool_visited_coarse(visited_mask, shape: tuple, k: int, hc: int, wc: int):
    if visited_mask is None or getattr(visited_mask, "shape", None) != shape:
        return None
    h, w = shape
    pad_h, pad_w = hc * k - h, wc * k - w
    vis = np.asarray(visited_mask, dtype=bool)
    pad = np.pad(vis, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=False) if (pad_h or pad_w) else vis
    return pad.reshape(hc, k, wc, k).any(axis=(1, 3))


def _cell_to_world(cr: int, cc: int, h: int, k: int, res: float, ox: float, oy: float) -> tuple:
    r = min(h - 1, cr * k + k // 2)
    c = cc * k + k // 2
    return float(ox) + c * float(res), float(oy) + (h - 1 - r) * float(res)


def _world_to_coarse(xy: tuple, h: int, hc: int, wc: int, k: int, res: float, ox: float, oy: float) -> tuple:
    col = int(round((float(xy[0]) - float(ox)) / float(res)))
    row = (h - 1) - int(round((float(xy[1]) - float(oy)) / float(res)))
    return min(hc - 1, max(0, row // k)), min(wc - 1, max(0, col // k))


def _step_ok(safe_c: np.ndarray, cr: int, cc: int, dr: int, dc: int) -> bool:
    hc, wc = safe_c.shape
    nr, nc = cr + dr, cc + dc
    if not (0 <= nr < hc and 0 <= nc < wc and safe_c[nr, nc]):
        return False
    return (dr == 0 or dc == 0) or bool(safe_c[cr + dr, cc] and safe_c[cr, cc + dc])


_NBRS_8 = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414))


def _relax_dijkstra_cell(safe_c: np.ndarray, dist: np.ndarray, pq: list, d: float, cr: int, cc: int):
    for dr, dc, step in _NBRS_8:
        if _step_ok(safe_c, cr, cc, dr, dc):
            nr, nc, nd = cr + dr, cc + dc, d + step
            if nd < dist[nr, nc] - 1e-9:
                dist[nr, nc] = nd
                heapq.heappush(pq, (nd, nr, nc))


def _dijkstra_coarse(safe_c: np.ndarray, start_rc: tuple) -> np.ndarray:
    hc, wc = safe_c.shape
    rows, cols = np.nonzero(safe_c)
    if rows.size == 0:
        return np.full((hc, wc), np.inf, dtype=np.float64)
    sr, sc = _snap_coarse_rc(safe_c, rows, cols, start_rc)
    dist = np.full((hc, wc), np.inf, dtype=np.float64)
    dist[sr, sc] = 0.0
    pq = [(0.0, sr, sc)]
    while pq:
        d, cr, cc = heapq.heappop(pq)
        if d <= dist[cr, cc] + 1e-9:
            _relax_dijkstra_cell(safe_c, dist, pq, d, cr, cc)
    return dist


def _bfs_frontier_cluster(fmask: np.ndarray, vis: np.ndarray, r0: int, c0: int) -> list:
    hc, wc = fmask.shape
    q = deque([(r0, c0)])
    vis[r0, c0] = True
    pts = []
    while q:
        cr, cc = q.popleft()
        pts.append((cr, cc))
        for dr, dc in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < hc and 0 <= nc < wc and fmask[nr, nc] and not vis[nr, nc]:
                vis[nr, nc] = True
                q.append((nr, nc))
    return pts


def _cluster_frontiers(fmask: np.ndarray) -> list:
    vis = np.zeros(fmask.shape, dtype=bool)
    clusters = []
    rs, cs = np.nonzero(fmask)
    for r0, c0 in zip(rs.tolist(), cs.tolist()):
        if not vis[r0, c0]:
            pts = _bfs_frontier_cluster(fmask, vis, r0, c0)
            if len(pts) >= 3:
                clusters.append(pts)
    return clusters


def _near_failed(gx: float, gy: float, failed_goals: list) -> bool:
    return any(math.hypot(gx - fx, gy - fy) < 0.35 for fx, fy in (failed_goals or ()))


def _frontier_info_gain(n_pts: int, reach: list, gr: int, gc: int, occ_c: np.ndarray, vis_c) -> tuple:
    hc, wc = occ_c.shape
    near_wall = bool(np.any(occ_c[max(0, gr - 6) : min(hc, gr + 7), max(0, gc - 6) : min(wc, gc + 7)]))
    unvisited = vis_c is not None and not bool(any(vis_c[r, c] for r, c, _ in reach))
    return float(n_pts) * (1.25 if near_wall else 1.0) * (1.35 if unvisited else 1.0), near_wall


def _score_frontier(pts: list, dist_c: np.ndarray, occ_c: np.ndarray, vis_c, h: int, k: int, res: float, c_res: float, ox: float, oy: float, failed_goals: list):
    reach = [(r, c, float(dist_c[r, c])) for r, c in pts if math.isfinite(float(dist_c[r, c]))]
    if not reach:
        return None
    mr, mc = sum(r for r, _, _ in reach) / len(reach), sum(c for _, c, _ in reach) / len(reach)
    gr, gc, gd = min(reach, key=lambda item: (item[0] - mr) ** 2 + (item[1] - mc) ** 2)
    gx, gy = _cell_to_world(gr, gc, h, k, res, ox, oy)
    if _near_failed(gx, gy, failed_goals):
        return None
    info_gain, near_wall = _frontier_info_gain(len(pts), reach, gr, gc, occ_c, vis_c)
    dist_m = gd * c_res
    return {"x": round(gx, 3), "y": round(gy, 3), "dist_m": round(dist_m, 3), "cells": len(pts), "score": round(info_gain / (dist_m + 0.6), 4), "near_wall": near_wall}


def detect_frontiers(
    raw_grid: np.ndarray,
    visited_mask: np.ndarray,
    res: float,
    ox: float,
    oy: float,
    robot_xy: tuple,
    robot_radius_m: float = 0.18,
    failed_goals: list = None,
) -> list:
    """Detect reachable frontier clusters on a coarse inflated grid and rank by info_gain/(dist+0.6)."""
    if raw_grid is None or raw_grid.ndim != 2 or raw_grid.size == 0:
        return []
    free_c, occ_c, unk_c, k, c_res = _pool_coarse(raw_grid, res, coarse_res=0.06)
    safe_c = free_c & (~disk_dilation(occ_c, max(1.0, (robot_radius_m + 0.04) / c_res)))
    h = raw_grid.shape[0]
    hc, wc = safe_c.shape
    vis_c = _pool_visited_coarse(visited_mask, raw_grid.shape, k, hc, wc)
    start_rc = _world_to_coarse(robot_xy, h, hc, wc, k, res, ox, oy)
    dist_c = _dijkstra_coarse(safe_c, start_rc)
    up = np.pad(unk_c, 1, mode="constant", constant_values=False)
    fmask = safe_c & (up[:-2, 1:-1] | up[2:, 1:-1] | up[1:-1, :-2] | up[1:-1, 2:])
    out = [
        cand for pts in _cluster_frontiers(fmask)
        if (cand := _score_frontier(pts, dist_c, occ_c, vis_c, h, k, res, c_res, ox, oy, failed_goals)) is not None
    ]
    out.sort(key=lambda item: item["score"], reverse=True)
    return out


def _line_clear(safe_c: np.ndarray, a: tuple, b: tuple) -> bool:
    r0, c0 = a
    r1, c1 = b
    steps = max(abs(r1 - r0), abs(c1 - c0))
    if steps == 0:
        return bool(safe_c[r0, c0])
    for i in range(steps + 1):
        t = i / float(steps)
        if not safe_c[int(round(r0 + t * (r1 - r0))), int(round(c0 + t * (c1 - c0)))]:
            return False
    return True


def _prune_path_los(safe_c: np.ndarray, path_rc: list) -> list:
    if len(path_rc) <= 2:
        return path_rc
    out = [path_rc[0]]
    idx = 0
    while idx < len(path_rc) - 1:
        nxt = len(path_rc) - 1
        while nxt > idx + 1 and not _line_clear(safe_c, path_rc[idx], path_rc[nxt]):
            nxt -= 1
        out.append(path_rc[nxt])
        idx = nxt
    return out


def _reconstruct_path(came: dict, end_rc: tuple) -> list:
    path = [end_rc]
    while path[-1] in came:
        path.append(came[path[-1]])
    return list(reversed(path))


def _relax_astar_cell(safe_c: np.ndarray, g_score: dict, came: dict, pq: list, g: float, cr: int, cc: int, goal_rc: tuple):
    gr, gc = goal_rc
    for dr, dc, step in _NBRS_8:
        if _step_ok(safe_c, cr, cc, dr, dc):
            nr, nc, ng = cr + dr, cc + dc, g + step
            if ng < g_score.get((nr, nc), np.inf) - 1e-9:
                g_score[(nr, nc)] = ng
                came[(nr, nc)] = (cr, cc)
                heapq.heappush(pq, (ng + math.hypot(gr - nr, gc - nc), ng, nr, nc))


def _astar_coarse(safe_c: np.ndarray, start_rc: tuple, goal_rc: tuple) -> list:
    sr, sc = start_rc
    g_score, came = {start_rc: 0.0}, {}
    pq = [(math.hypot(goal_rc[0] - sr, goal_rc[1] - sc), 0.0, sr, sc)]
    while pq:
        _f, g, cr, cc = heapq.heappop(pq)
        if (cr, cc) == goal_rc:
            return _reconstruct_path(came, goal_rc)
        if g <= g_score.get((cr, cc), np.inf) + 1e-9:
            _relax_astar_cell(safe_c, g_score, came, pq, g, cr, cc, goal_rc)
    return []


def _snap_coarse_rc(safe_c: np.ndarray, rows: np.ndarray, cols: np.ndarray, rc: tuple) -> tuple:
    r, c = rc
    if safe_c[r, c]:
        return r, c
    idx = int(np.argmin((rows - r) ** 2 + (cols - c) ** 2))
    return int(rows[idx]), int(cols[idx])


def _valid_raw_grid(raw_grid) -> bool:
    return raw_grid is not None and raw_grid.ndim == 2 and raw_grid.size > 0


def plan_frontier_path(
    raw_grid: np.ndarray, res: float, ox: float, oy: float,
    start_xy: tuple, goal_xy: tuple, robot_radius_m: float = 0.18,
) -> list:
    """Plan an obstacle-safe world waypoint list from start_xy to goal_xy on raw_grid."""
    if not _valid_raw_grid(raw_grid):
        return []
    free_c, occ_c, _unk_c, k, c_res = _pool_coarse(raw_grid, res, coarse_res=0.06)
    safe_c = free_c & (~disk_dilation(occ_c, max(1.0, (robot_radius_m + 0.04) / c_res)))
    rows, cols = np.nonzero(safe_c)
    if rows.size == 0:
        return []
    h, (hc, wc) = raw_grid.shape[0], safe_c.shape
    src = _snap_coarse_rc(safe_c, rows, cols, _world_to_coarse(start_xy, h, hc, wc, k, res, ox, oy))
    dst = _snap_coarse_rc(safe_c, rows, cols, _world_to_coarse(goal_xy, h, hc, wc, k, res, ox, oy))
    raw_path = _astar_coarse(safe_c, src, dst)
    if not raw_path:
        return []
    pruned = _prune_path_los(safe_c, raw_path)
    return [(round(x, 3), round(y, 3)) for x, y in (_cell_to_world(r, c, h, k, res, ox, oy) for r, c in pruned)]


def explore_attempt_aborted(stop_ev, drv, attempt: int) -> bool:
    if stop_ev.is_set() or getattr(drv, "wheel_drops", False):
        return True
    return attempt > 1 and stop_ev.wait(2.0)


def move_step_succeeded(mv) -> bool:
    return bool((mv or {}).get("success", False) and (mv or {}).get("status", "done") == "done")


def driver_has_fault(drv) -> bool:
    return bool(getattr(drv, "wheel_drops", False) or getattr(drv, "last_error", ""))


def driver_sensor_flags(drv, track_telem: bool) -> tuple:
    has_telem = (not track_telem) or (float(getattr(drv, "_last_telem_ts", 0.0)) > 0.0)
    return has_telem, int(getattr(drv, "valid_rays", 0)) >= 50


def update_goal_attempt(attempts: list, failed: list, gx: float, gy: float, moved_m: float) -> int:
    hit = next((e for e in attempts if math.hypot(gx - e[0], gy - e[1]) < 0.35), None)
    if hit is None:
        hit = [gx, gy, 0]
        attempts.append(hit)
    hit[2] += 1
    if moved_m < 0.25 or hit[2] >= 2:
        failed.append((gx, gy))
    return hit[2]


def reset_if_has(obj, method: str):
    if obj is not None and hasattr(obj, method):
        getattr(obj, method)()
