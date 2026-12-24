# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Global minimum-transit room visitation ordering via Held-Karp open-path DP."""

import math

import numpy as np

from planner.grid_routing import _dijkstra_dist_map, _poly_centroid, _rasterize_polygon


def _zone_mask(z: dict, ctx: dict) -> np.ndarray:
    zid = z.get("id")
    cache = ctx["zone_masks"]
    if zid in cache:
        return cache[zid]
    zm = _rasterize_polygon(z["polygon"], ctx["w"], ctx["h"], ctx["res"], ctx["ox"], ctx["oy"]) | ctx["alcove_by_zid"].get(zid, False)
    cache[zid] = zm
    return zm


def _zone_nav_medoid(z: dict, edge_safe: np.ndarray, safe_leg: np.ndarray, ctx: dict) -> tuple:
    h, w, res, ox, oy = ctx["h"], ctx["w"], ctx["res"], ctx["ox"], ctx["oy"]
    z_m = _zone_mask(z, ctx)
    zm = edge_safe & z_m
    if not np.any(zm):
        zm = safe_leg & z_m
    rs, cs = np.nonzero(zm)
    if len(rs) == 0:
        cx, cy = _poly_centroid(z["polygon"])
        rr = min(h - 1, max(0, int(round(h - 1 - (cy - oy) / res))))
        cc = min(w - 1, max(0, int(round((cx - ox) / res))))
        return (rr, cc)
    mr, mc = float(np.mean(rs)), float(np.mean(cs))
    mi = int(np.argmin((rs - mr) ** 2 + (cs - mc) ** 2))
    return (int(rs[mi]), int(cs[mi]))


def _zone_start_cost(z: dict, dm_edge: np.ndarray, dm_leg: np.ndarray, edge_safe: np.ndarray, safe_leg: np.ndarray, ctx: dict, start_rc: tuple, rep_rc: tuple) -> float:
    res = ctx["res"]
    z_m = _zone_mask(z, ctx)
    zm, dm = (edge_safe & z_m, dm_edge) if np.any(edge_safe & z_m) else (safe_leg & z_m, dm_leg)
    rs, cs = np.nonzero(zm)
    if len(rs) > 0 and dm is not None:
        d_min = float(np.min(dm[rs, cs]))
        if math.isfinite(d_min):
            return d_min * res
    return 1e6 + math.hypot(rep_rc[0] - start_rc[0], rep_rc[1] - start_rc[1]) * res


def _pair_dist_m(dm_edge: np.ndarray, dm_leg: np.ndarray, src_rc: tuple, dst_rc: tuple, dst_leg_only: bool, res: float) -> float:
    dm = dm_leg if (dst_leg_only and dm_leg is not None) else dm_edge
    d_val = float(dm[dst_rc]) * res
    if math.isfinite(d_val):
        return d_val
    return 1e6 + math.hypot(dst_rc[0] - src_rc[0], dst_rc[1] - src_rc[1]) * res


def _row_targets(i: int, reps: list, mask: np.ndarray, skip_flags: list = None):
    pts = {
        reps[j] for j in range(len(reps))
        if j != i and (skip_flags is None or not skip_flags[j]) and mask[reps[j]]
    }
    return pts or None


def _zone_dist_row(i: int, reps: list, leg_only: list, edge_safe: np.ndarray, safe_leg: np.ndarray, res: float) -> list:
    dmi_edge = None if leg_only[i] else _dijkstra_dist_map(edge_safe, reps[i], targets=_row_targets(i, reps, edge_safe, leg_only), res=res)
    need_leg = any(leg_only) or leg_only[i]
    dmi_leg = _dijkstra_dist_map(safe_leg, reps[i], targets=_row_targets(i, reps, safe_leg), res=res) if need_leg else None
    return [
        0.0 if i == j else _pair_dist_m(dmi_edge, dmi_leg, reps[i], reps[j], leg_only[i] or leg_only[j], res)
        for j in range(len(reps))
    ]


def _zone_pairwise_costs(selected_zones: list, edge_safe: np.ndarray, safe_leg: np.ndarray, ctx: dict, start_rc: tuple) -> tuple:
    res = ctx["res"]
    leg_only = [not np.any(edge_safe & _zone_mask(z, ctx)) for z in selected_zones]
    reps = [_zone_nav_medoid(z, edge_safe, safe_leg, ctx) for z in selected_zones]
    dm0_edge = _dijkstra_dist_map(edge_safe, start_rc, targets=_row_targets(-1, reps, edge_safe, leg_only), res=res)
    dm0_leg = _dijkstra_dist_map(safe_leg, start_rc, targets=_row_targets(-1, reps, safe_leg), res=res) if any(leg_only) else None
    d_start = [
        _zone_start_cost(z, dm0_edge, dm0_leg, edge_safe, safe_leg, ctx, start_rc, reps[i])
        for i, z in enumerate(selected_zones)
    ]
    dist = [_zone_dist_row(i, reps, leg_only, edge_safe, safe_leg, res) for i in range(len(selected_zones))]
    return reps, d_start, dist


def _hk_relax_mask(dp: list, parent: list, mask: int, n: int, dist: list) -> None:
    for i in range(n):
        if not (mask & (1 << i)):
            continue
        cur = dp[mask][i]
        if cur >= 1e17:
            continue
        for j in range(n):
            if mask & (1 << j):
                continue
            nm = mask | (1 << j)
            nd = cur + dist[i][j]
            if nd < dp[nm][j]:
                dp[nm][j] = nd
                parent[nm][j] = i


def _hk_reconstruct(parent: list, full: int, last: int) -> list:
    order, mask = [], full
    while last != -1:
        order.append(last)
        prev = parent[mask][last]
        mask ^= 1 << last
        last = prev
    order.reverse()
    return order


def _held_karp_open_path(d_start: list, dist: list) -> list:
    n = len(d_start)
    size = 1 << n
    dp = [[1e18] * n for _ in range(size)]
    parent = [[-1] * n for _ in range(size)]
    for i in range(n):
        dp[1 << i][i] = d_start[i]
    for mask in range(1, size):
        _hk_relax_mask(dp, parent, mask, n, dist)
    full = size - 1
    last = min(range(n), key=lambda i: dp[full][i])
    return _hk_reconstruct(parent, full, last)


def _open_tour_cost(order: list, d_start: list, dist: list) -> float:
    return d_start[order[0]] + sum(dist[order[k]][order[k + 1]] for k in range(len(order) - 1))


def _two_opt_pass(order: list, d_start: list, dist: list, best_cost: float) -> tuple:
    n = len(order)
    for i in range(n - 1):
        for j in range(i + 1, n):
            cand = order[:i] + list(reversed(order[i : j + 1])) + order[j + 1 :]
            cc = _open_tour_cost(cand, d_start, dist)
            if cc < best_cost - 1e-6:
                return cand, cc, True
    return order, best_cost, False


def _greedy_2opt_open_path(d_start: list, dist: list) -> list:
    n = len(d_start)
    rem = set(range(n))
    first = min(rem, key=lambda i: d_start[i])
    order = [first]
    rem.remove(first)
    while rem:
        cur = order[-1]
        nxt = min(rem, key=lambda j: dist[cur][j])
        order.append(nxt)
        rem.remove(nxt)
    best_cost = _open_tour_cost(order, d_start, dist)
    improved = True
    while improved:
        order, best_cost, improved = _two_opt_pass(order, d_start, dist, best_cost)
    return order


def find_zone_doorway_rc(z_a: dict, z_b: dict, edge_safe: np.ndarray, safe_leg: np.ndarray, ctx: dict) -> tuple:
    """Return the navigable boundary cell of z_b closest to z_a (the inter-zone doorway)."""
    ma = edge_safe & _zone_mask(z_a, ctx)
    if not np.any(ma):
        ma = safe_leg & _zone_mask(z_a, ctx)
    mb = edge_safe & _zone_mask(z_b, ctx)
    if not np.any(mb):
        mb = safe_leg & _zone_mask(z_b, ctx)
    ra, ca = np.nonzero(ma)
    rb, cb = np.nonzero(mb)
    if len(ra) == 0 or len(rb) == 0:
        return _zone_nav_medoid(z_b, edge_safe, safe_leg, ctx)
    sa = (len(ra) + 399) // 400
    sb = (len(rb) + 399) // 400
    ra_s, ca_s = ra[::sa], ca[::sa]
    rb_s, cb_s = rb[::sb], cb[::sb]
    d2 = (ra_s[:, None] - rb_s[None, :]) ** 2 + (ca_s[:, None] - cb_s[None, :]) ** 2
    ib = int(np.argmin(d2)) % len(rb_s)
    return (int(rb_s[ib]), int(cb_s[ib]))


def order_zones_optimal(selected_zones: list, edge_safe: np.ndarray, safe_leg: np.ndarray, ctx: dict, start_rc: tuple) -> tuple:
    """Return (ordered_zones, ordered_reps) minimizing open-path inter-zone Dijkstra transit."""
    if len(selected_zones) <= 1:
        reps = [_zone_nav_medoid(z, edge_safe, safe_leg, ctx) for z in selected_zones]
        return list(selected_zones), reps
    reps, d_start, dist = _zone_pairwise_costs(selected_zones, edge_safe, safe_leg, ctx, start_rc)
    order = _held_karp_open_path(d_start, dist) if len(selected_zones) <= 12 else _greedy_2opt_open_path(d_start, dist)
    return [selected_zones[i] for i in order], [reps[i] for i in order]
