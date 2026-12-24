# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure geometry and BFS helpers for orthogonal perimeter ring cleaning."""

from collections import deque
import math

import numpy as np

from map_cleaner import _trace_boundary_polygons


def pop_step_pair(merged: list, idx: int) -> int:
    i1, i2 = idx, (idx + 1) % len(merged)
    for j in sorted((i1, i2), reverse=True):
        merged.pop(j)
    return max(0, idx - 1) if i2 < i1 else idx


def intersect_line_pair(l1: tuple, l2: tuple, miter_lim: float) -> tuple:
    p1x, p1y, u1x, u1y = l1[:4]
    p2x, p2y, u2x, u2y, st2x, st2y = l2[:6]
    det = u1x * (-u2y) - u1y * (-u2x)
    if abs(det) > 0.35:
        t1 = ((p2x - p1x) * (-u2y) - (p2y - p1y) * (-u2x)) / det
        ix, iy = p1x + t1 * u1x, p1y + t1 * u1y
        if math.hypot(ix - st2x, iy - st2y) <= miter_lim:
            return round(iy - 0.5, 3), round(ix - 0.5, 3)
    return round(p2y - 0.5, 3), round(p2x - 0.5, 3)


def ledge_turns_opposite(p0, p1, p2, p3) -> bool:
    a0 = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    a1 = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    a2 = math.atan2(p3[1] - p2[1], p3[0] - p2[0])
    t1 = math.atan2(math.sin(a1 - a0), math.cos(a1 - a0))
    t2 = math.atan2(math.sin(a2 - a1), math.cos(a2 - a1))
    return abs(t1) >= 0.55 and abs(t2) >= 0.55 and t1 * t2 < 0.0


def ledge_step_in_range(step_l: float, max_step: float, l_in: float, l_out: float, min_l: float) -> bool:
    return 0.4 < step_l <= max_step and min(l_in, l_out) >= min_l


def smooth_ring_open_pts(pts: list, mask: np.ndarray, max_step: float, min_l: float, max_lead: float, try_fn) -> None:
    i = 0
    while i < len(pts) and len(pts) >= 5:
        tgt = try_fn(pts, i, mask, max_step=max_step, min_l=min_l, max_lead=max_lead)
        if tgt is not None:
            pts[(i + 1) % len(pts)] = tgt
            i += 2
        else:
            i += 1


def ring_needs_reverse(a2_out: float, want_ccw: bool) -> bool:
    return (want_ccw and a2_out < 0.0) or ((not want_ccw) and a2_out > 0.0)


def dmap_cell_val(dist_map: np.ndarray, mask, nr: int, nc: int, dw: int) -> float:
    if 0 <= nc < dw and (mask is None or bool(mask[nr, nc])):
        return float(dist_map[nr, nc])
    return float("inf")


def enqueue_hole_nbrs(holes: np.ndarray, vis: np.ndarray, q: deque, r: int, c: int, hh: int, ww: int) -> None:
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < hh and 0 <= nc < ww and holes[nr, nc] and not vis[nr, nc]:
            vis[nr, nc] = True
            q.append((nr, nc))


def build_hole_loop(comp: list, shape: tuple, edge_cleanable: np.ndarray, inside_shift_cells: float, min_area_m2: float, res: float, clean_fn):
    if len(comp) * res * res < min_area_m2:
        return None
    hole_mask = np.zeros(shape, dtype=bool)
    rs, cs = zip(*comp)
    hole_mask[list(rs), list(cs)] = True
    polys = _trace_boundary_polygons(hole_mask)
    if not polys:
        return None
    polys.sort(key=len, reverse=True)
    loop = clean_fn(polys[0], inside_shift_cells=inside_shift_cells, mask=edge_cleanable, is_hole=True, res=res)
    return loop if len(loop) >= 4 else None


def sample_edge_on_mask(a: dict, b: dict, dx: float, dy: float, length: float, off: float, idx: int, yaw: float, edge_safe, res: float, ox: float, oy: float, h: int, w: int, ts_fn) -> list:
    out = []
    for t in ts_fn(length, off):
        mx, my = round(float(a["x"]) + t * dx, 3), round(float(a["y"]) + t * dy, 3)
        cr, cc = int(round((h - 1) - (my - oy) / res)), int(round((mx - ox) / res))
        if 0 <= cr < h and 0 <= cc < w and bool(edge_safe[cr, cc]):
            out.append((idx, mx, my, yaw, length, cr, cc))
    return out
