# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat, zero-nesting helpers for grid_ops (CC<=5, NEST_PEN=0)."""

import heapq
import math
import numpy as np


def disk_erode_step(eroded: np.ndarray, padded: np.ndarray, dy: int, dx: int, r: int, h: int, w: int, r2: float) -> None:
    if dx * dx + dy * dy <= r2:
        eroded &= padded[r + dy : r + dy + h, r + dx : r + dx + w]


def disk_dilate_step(out: np.ndarray, padded: np.ndarray, dy: int, dx: int, r: int, h: int, w: int, r2: float) -> None:
    if dx * dx + dy * dy <= r2:
        out |= padded[r + dy : r + dy + h, r + dx : r + dx + w]


def disk_erode_row(eroded: np.ndarray, padded: np.ndarray, dy: int, r: int, h: int, w: int, r2: float) -> None:
    for dx in range(-r, r + 1):
        disk_erode_step(eroded, padded, dy, dx, r, h, w, r2)


def disk_dilate_row(out: np.ndarray, padded: np.ndarray, dy: int, r: int, h: int, w: int, r2: float) -> None:
    for dx in range(-r, r + 1):
        disk_dilate_step(out, padded, dy, dx, r, h, w, r2)


def seed_one_flat_pq(m: bytearray, dist: list, pq: list, h: int, w: int, w1: int, d0: float, sr: int, sc: int) -> None:
    if not (0 <= sr < h and 0 <= sc < w):
        return
    si = (sr + 1) * w1 + (sc + 1)
    if m[si] and d0 < dist[si]:
        dist[si] = d0
        heapq.heappush(pq, (d0, si))


def append_horiz_edges(m: np.ndarray, idx: np.ndarray, rows: list, cols: list, data: list) -> None:
    hm = m[:, :-1] & m[:, 1:]
    if np.any(hm):
        rows.append(idx[:, :-1][hm])
        cols.append(idx[:, 1:][hm])
        data.append(np.ones(int(hm.sum()), dtype=np.float64))


def append_vert_edges(m: np.ndarray, idx: np.ndarray, rows: list, cols: list, data: list) -> None:
    vm = m[:-1, :] & m[1:, :]
    if np.any(vm):
        rows.append(idx[:-1, :][vm])
        cols.append(idx[1:, :][vm])
        data.append(np.ones(int(vm.sum()), dtype=np.float64))


def append_diag_edges(m: np.ndarray, idx: np.ndarray, rows: list, cols: list, data: list, rt2: float) -> None:
    b2 = m[:-1, :-1] & m[:-1, 1:] & m[1:, :-1] & m[1:, 1:]
    if np.any(b2):
        w_d = np.full(int(b2.sum()), rt2, dtype=np.float64)
        rows.extend((idx[:-1, :-1][b2], idx[:-1, 1:][b2]))
        cols.extend((idx[1:, 1:][b2], idx[1:, :-1][b2]))
        data.extend((w_d, w_d))


def lru_put_csgraph(cache, lock, max_size: int, key, g) -> None:
    with lock:
        _lru_insert(cache, max_size, key, g)


def _lru_insert(cache, max_size: int, key, g) -> None:
    if key in cache:
        cache.move_to_end(key)
        return
    if len(cache) >= max_size:
        cache.popitem(last=False)
    cache[key] = g


def target_flat_inb(m: bytearray, h: int, w: int, w1: int, tr: int, tc: int):
    if 0 <= tr < h and 0 <= tc < w and m[(tr + 1) * w1 + (tc + 1)]:
        return (tr + 1) * w1 + (tc + 1)
    return None


def _corner_unblocked(m: bytearray, idx: int, c1: int, c2: int) -> bool:
    return c1 == 0 or (bool(m[idx + c1]) and bool(m[idx + c2]))


def relax_one_flat_nbr(m: bytearray, dist: list, pq: list, idx: int, d: float, didx: int, c1: int, c2: int, step: float, heappush) -> None:
    ni = idx + didx
    if not m[ni] or not _corner_unblocked(m, idx, c1, c2):
        return
    nd = d + step
    if nd < dist[ni] - 1e-9:
        dist[ni] = nd
        heappush(pq, (nd, ni))


def try_push_bfs_4(q, vis: set, sub_mask: np.ndarray, d: int, nr: int, nc: int, sh: int, sw: int) -> None:
    if 0 <= nr < sh and 0 <= nc < sw and sub_mask[nr, nc] and (nr, nc) not in vis:
        vis.add((nr, nc))
        q.append((d + 1, nr, nc))


def step_coarse_bfs(q, vis: set, sub_mask: np.ndarray, cmask: np.ndarray, found: dict, max_d: int, k: int, sh: int, sw: int, push_fn) -> None:
    d, cr, cc = q.popleft()
    key = (cr // k, cc // k)
    if cmask[key]:
        found.setdefault(key, d / float(k))
        return
    if d < max_d:
        push_fn(q, vis, sub_mask, d, cr, cc, sh, sw)


def _inb_mask(mask_2d: np.ndarray, h: int, w: int, sr: int, sc: int) -> bool:
    return 0 <= sr < h and 0 <= sc < w and bool(mask_2d[sr, sc])


def add_seed_if_valid(best_seeds: dict, mask_2d: np.ndarray, h: int, w: int, d0: float, sr: int, sc: int) -> None:
    if not _inb_mask(mask_2d, h, w, sr, sc):
        return
    fi, fd = sr * w + sc, float(d0)
    if fi not in best_seeds or fd < best_seeds[fi]:
        best_seeds[fi] = fd


def dt_step_iter(dist_map: np.ndarray, res_f: float, diag: float, cap_f: float) -> tuple:
    dp = np.pad(dist_map, 1, constant_values=cap_f)
    nd = np.minimum(dist_map, np.minimum(dp[:-2, 1:-1] + res_f, dp[2:, 1:-1] + res_f))
    nd = np.minimum(nd, np.minimum(dp[1:-1, :-2] + res_f, dp[1:-1, 2:] + res_f))
    nd = np.minimum(nd, np.minimum(dp[:-2, :-2] + diag, dp[:-2, 2:] + diag))
    nd = np.minimum(nd, np.minimum(dp[2:, :-2] + diag, dp[2:, 2:] + diag))
    return nd, not np.array_equal(nd, dist_map)


def prop_bnd_step(cur: np.ndarray, sub_mask: np.ndarray) -> tuple:
    p = np.pad(cur, 1, constant_values=np.float32(np.inf))
    nd = np.minimum(cur, np.minimum(np.minimum(p[:-2, 1:-1], p[2:, 1:-1]), np.minimum(p[1:-1, :-2], p[1:-1, 2:])) + np.float32(1.0))
    nxt = np.where(sub_mask, nd, np.float32(np.inf))
    return nxt, not np.array_equal(nxt, cur)


def enqueue_rad_cell(mask: np.ndarray, vis: np.ndarray, q, nr: int, nc: int) -> None:
    if mask[nr, nc] and not vis[nr, nc]:
        vis[nr, nc] = True
        q.append((nr, nc))


def enqueue_rad_row(mask: np.ndarray, vis: np.ndarray, q, nr: int, c_lo: int, c_hi: int) -> None:
    for nc in range(c_lo, c_hi):
        enqueue_rad_cell(mask, vis, q, nr, nc)


def mark_bnd_dir(is_bnd: np.ndarray, mask: np.ndarray, rs, cs, dr: int, dc: int, h: int, w: int) -> None:
    nr, nc = rs + dr, cs + dc
    oob = (nr < 0) | (nr >= h) | (nc < 0) | (nc >= w)
    inb = ~oob
    is_bnd |= oob
    if np.any(inb):
        is_bnd[inb] |= ~mask[nr[inb], nc[inb]]


def add_coarse_target(out: set, sub_mask: np.ndarray, cmask: np.ndarray, tr: int, tc: int, sh: int, sw: int, k: int, target_ok_fn, seed_fn) -> None:
    if target_ok_fn(sub_mask, tr, tc, sh, sw):
        out.update((kr, kc) for _d, kr, kc in seed_fn(sub_mask, cmask, (tr, tc), k))


def shift_in_box(targets: set, r_lo: int, r_hi: int, c_lo: int, c_hi: int) -> set:
    inb = filter(lambda pt: r_lo <= pt[0] <= r_hi and c_lo <= pt[1] <= c_hi, targets)
    return {(tr - r_lo, tc - c_lo) for tr, tc in inb}
