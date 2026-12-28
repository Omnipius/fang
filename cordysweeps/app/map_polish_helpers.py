# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure zero-nesting geometry and mask helpers for map_polish (CC<=5, NEST_PEN=0)."""

import math
import numpy as np


def shape_matches(arr, shape: tuple) -> bool:
    return arr is not None and getattr(arr, "shape", None) == shape


def strip_thin_keep(cand: np.ndarray, thin_keep) -> None:
    if shape_matches(thin_keep, cand.shape):
        cand &= ~np.asarray(thin_keep, dtype=bool)


def outer_wall_mask(nav_free: np.ndarray, island_mask, cand: np.ndarray) -> np.ndarray:
    if shape_matches(island_mask, cand.shape):
        cand &= ~island_mask
        return (~nav_free) & (~island_mask)
    return ~nav_free


def finite_grid_tuple(res: float, ox: float, oy: float):
    if math.isfinite(res) and res > 0 and math.isfinite(ox) and math.isfinite(oy):
        return (res, ox, oy)
    return None


def world_cell_blocked(nav_arr, wx: float, wy: float, grid: tuple) -> bool:
    res, ox, oy = grid
    h, w = nav_arr.shape
    rr, cc = (h - 1) - int(round((wy - oy) / res)), int(round((wx - ox) / res))
    return 0 <= rr < h and 0 <= cc < w and nav_arr[rr, cc] != 254


def resolve_close_occ_view(close_occ, raw_shape: tuple, horiz: bool):
    masked = close_occ if shape_matches(close_occ, raw_shape) else None
    if masked is None:
        return None
    return masked.T if horiz else masked


def resolve_dock_context(meta: dict, shape: tuple, dock_pose, resolve_pose_fn, axis_fn):
    pose = resolve_pose_fn(meta, dock_pose)
    return axis_fn(meta, shape, pose) if pose is not None else None


def _rear_wall_probe(nav_arr, pose: tuple, ca: float, sa: float, grid: tuple, k: int):
    step_m = 0.14 + 0.01 * k
    return step_m if world_cell_blocked(nav_arr, pose[0] - step_m * ca, pose[1] - step_m * sa, grid) else None


def find_rear_wall_m(nav_arr, pose: tuple, grid: tuple):
    ca, sa, k, res = math.cos(pose[2]), math.sin(pose[2]), 0, None
    while k < 32 and res is None:
        res, k = _rear_wall_probe(nav_arr, pose, ca, sa, grid, k), k + 1
    return res


def enqueue_4_if_new(mask: np.ndarray, vis: np.ndarray, q, ny: int, nx: int, h: int, w: int) -> None:
    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not vis[ny, nx]:
        vis[ny, nx] = True
        q.append((ny, nx))


def cache_get_json(cache: dict, lock, p: str, key: tuple):
    import json
    with lock:
        hit = cache.get(p)
        return json.loads(hit[1]) if (hit is not None and hit[0] == key) else None


def stamp_compact_leg(cand: np.ndarray, vis: np.ndarray, out: np.ndarray, y0: int, x0: int, max_px: int, max_span: int, bfs_fn) -> None:
    if vis[y0, x0]:
        return
    pts = bfs_fn(cand, vis, y0, x0)
    ys, xs = zip(*pts)
    if len(pts) <= max_px and (max(ys) - min(ys) + 1) <= max_span and (max(xs) - min(xs) + 1) <= max_span:
        out[list(ys), list(xs)] = True


def parse_pos_finite_float(val):
    try:
        f = float(val) if val is not None else 0.0
        return f if (math.isfinite(f) and f > 0.0) else None
    except (TypeError, ValueError):
        return None


def raw_occ_close_hit(rv: np.ndarray, c_occ_v, row: int, c: int) -> bool:
    return rv[row, c] < 100 and (c_occ_v is None or bool(c_occ_v[row, c]))


def store_if_some(d: dict, r: int, val) -> None:
    if val is not None:
        d[r] = val


def step_dock_run(runs: list, cur: list, r: int) -> list:
    if r - cur[-1] <= 2:
        cur.append(r)
        return cur
    runs.append(cur)
    return [r]


def paint_flank_cell(nv: np.ndarray, dv: np.ndarray, rv: np.ndarray, r: int, c: int) -> None:
    if 0 <= c < nv.shape[1] and nv[r, c] != 254 and rv[r, c] >= 100:
        nv[r, c] = dv[r, c] = 254


def island_ok_to_union(info: dict, shape: tuple, snapped_only: bool) -> bool:
    nm = info.get("nav_mask")
    return (not snapped_only or bool(info.get("snapped_rect"))) and nm is not None and nm.shape == shape


def dilate_8_steps(mask: np.ndarray, pad: int, dil_fn) -> np.ndarray:
    for _ in range(int(pad)):
        mask = dil_fn(mask)
    return mask


def is_thin_wall_eligible(comp_len: int, min_d: int, span: int, max_thick: float) -> bool:
    return min_d == 1 and comp_len >= 2 and (comp_len / float(max(1, span))) <= max_thick


def chatter_h_count(r0, r1, c0, c1, items: list, lim: int, fn) -> int:
    return sum(map(lambda m: int(fn(r0, r1, c0, c1, m, lim)), items))
