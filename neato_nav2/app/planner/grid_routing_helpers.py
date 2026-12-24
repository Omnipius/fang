# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat, zero-nesting helpers for planner.grid_routing (CC<=5, NEST_PEN=0)."""

import heapq
import math
import numpy as np


def enqueue_4_if_open(mask: np.ndarray, visited: np.ndarray, q, nr: int, nc: int, h: int, w: int) -> None:
    if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and not visited[nr, nc]:
        visited[nr, nc] = True
        q.append((nr, nc))


def enqueue_4_unvisited(vis: np.ndarray, q, nr: int, nc: int, h: int, w: int) -> None:
    if 0 <= nr < h and 0 <= nc < w and not vis[nr, nc]:
        vis[nr, nc] = True
        q.append((nr, nc))


def try_seed_bg_cell(vis: np.ndarray, q, r: int, c: int) -> None:
    if not vis[r, c]:
        vis[r, c] = True
        q.append((r, c))


def seed_bg_row(vis: np.ndarray, q, r: int, w: int) -> None:
    for c in range(w):
        try_seed_bg_cell(vis, q, r, c)


def seed_bg_col(vis: np.ndarray, q, c: int, h: int) -> None:
    for r in range(1, h - 1):
        try_seed_bg_cell(vis, q, r, c)


def obs_relax_nbr(dist: np.ndarray, pq: list, nr: int, nc: int, nd: float, box: tuple) -> None:
    r_lo, r_hi, c_lo, c_hi = box
    if not (r_lo <= nr <= r_hi and c_lo <= nc <= c_hi):
        return
    if nd < dist[nr, nc] - 1e-9:
        dist[nr, nc] = nd
        heapq.heappush(pq, (nd, nr, nc))


def _inb_open(mask: np.ndarray, nr: int, nc: int) -> bool:
    h, w = mask.shape
    return 0 <= nr < h and 0 <= nc < w and bool(mask[nr, nc])


def astar_relax_nbr(mask: np.ndarray, g_score: dict, parent: dict, pq: list, cr: int, cc: int, dr: int, dc: int, ng: float, g: tuple, can_step_fn) -> None:
    nr, nc = cr + dr, cc + dc
    if not _inb_open(mask, nr, nc) or not can_step_fn(mask, cr, cc, dr, dc):
        return
    if ng < g_score.get((nr, nc), 1e18) - 1e-9:
        g_score[(nr, nc)], parent[(nr, nc)] = ng, (cr, cc)
        heapq.heappush(pq, (ng + math.hypot(g[0] - nr, g[1] - nc), ng, nr, nc))


def reconstruct_parent_path(parent: dict, g: tuple) -> list:
    raw, cur = [], g
    while cur is not None:
        raw.append(cur)
        cur = parent[cur]
    raw.reverse()
    return raw


def _check_clear_j(mask: np.ndarray, p_i, p_j, j: int, clear_fn):
    return j if clear_fn(mask, p_i, p_j) else None


def farthest_clear_j(mask: np.ndarray, path: list, i: int, clear_fn) -> int:
    j, res = len(path) - 1, None
    while j > i + 1 and res is None:
        res, j = _check_clear_j(mask, path[i], path[j], j, clear_fn), j - 1
    return (i + 1) if res is None else res


def append_if_far_pt(out: list, p: tuple) -> None:
    fp = (float(p[0]), float(p[1]))
    if math.hypot(fp[0] - out[-1][0], fp[1] - out[-1][1]) > 0.25:
        out.append(fp)


def fill_small_comp(vis: np.ndarray, filled: np.ndarray, r0: int, c0: int, max_hole_cells: int, collect_fn) -> None:
    if vis[r0, c0]:
        return
    comp = collect_fn(vis, r0, c0)
    if len(comp) <= max_hole_cells:
        _mark_comp_true(filled, comp)


def _mark_comp_true(filled: np.ndarray, comp: list) -> None:
    for cr, cc in comp:
        filled[cr, cc] = True


def right_wall_hit_at(solid_obs: np.ndarray, x: float, y: float, ux: float, uy: float, rnx: float, rny: float, d_half_w: float, dl: float, dw: float, ox: float, oy: float, res: float, h: int, w: int) -> int:
    cc = int(round((x + dl * ux + (d_half_w + dw) * rnx - ox) / res))
    rr = int(round((h - 1) - (y + dl * uy + (d_half_w + dw) * rny - oy) / res))
    return int(0 <= rr < h and 0 <= cc < w and bool(solid_obs[rr, cc]))


def shift_target_in_box(tr: int, tc: int, r_lo: int, r_hi: int, c_lo: int, c_hi: int):
    return (tr - r_lo, tc - c_lo) if (r_lo <= tr <= r_hi and c_lo <= tc <= c_hi) else None
