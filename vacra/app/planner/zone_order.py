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


def _dm_min_finite_m(dm, rs: np.ndarray, cs: np.ndarray, res: float):
    if len(rs) == 0 or dm is None:
        return None
    d_min = float(np.min(dm[rs, cs]))
    return (d_min * res) if math.isfinite(d_min) else None


def _zone_start_cost(z: dict, dm_edge: np.ndarray, dm_leg: np.ndarray, edge_safe: np.ndarray, safe_leg: np.ndarray, ctx: dict, start_rc: tuple, rep_rc: tuple) -> float:
    res, z_m = ctx["res"], _zone_mask(z, ctx)
    zm, dm = (edge_safe & z_m, dm_edge) if np.any(edge_safe & z_m) else (safe_leg & z_m, dm_leg)
    rs, cs = np.nonzero(zm)
    d_m = _dm_min_finite_m(dm, rs, cs, res)
    return d_m if d_m is not None else (1e6 + math.hypot(rep_rc[0] - start_rc[0], rep_rc[1] - start_rc[1]) * res)


def _pair_dist_m(dm_edge: np.ndarray, dm_leg: np.ndarray, src_rc: tuple, dst_rc: tuple, dst_leg_only: bool, res: float) -> float:
    dm = dm_leg if (dst_leg_only and dm_leg is not None) else dm_edge
    d_val = float(dm[dst_rc]) * res
    if math.isfinite(d_val):
        return d_val
    return 1e6 + math.hypot(dst_rc[0] - src_rc[0], dst_rc[1] - src_rc[1]) * res


def _row_target_ok(i: int, j: int, reps: list, mask: np.ndarray, skip_flags) -> bool:
    if j == i or not mask[reps[j]]:
        return False
    return skip_flags is None or not skip_flags[j]


def _row_targets(i: int, reps: list, mask: np.ndarray, skip_flags: list = None):
    pts = {reps[j] for j in range(len(reps)) if _row_target_ok(i, j, reps, mask, skip_flags)}
    return pts or None


def _dmi_if_needed(flag: bool, mask: np.ndarray, src: tuple, targets, res: float):
    return _dijkstra_dist_map(mask, src, targets=targets, res=res) if flag else None


def _zone_dist_row(i: int, reps: list, leg_only: list, edge_safe: np.ndarray, safe_leg: np.ndarray, res: float) -> list:
    dmi_edge = _dmi_if_needed(not leg_only[i], edge_safe, reps[i], _row_targets(i, reps, edge_safe, leg_only), res)
    dmi_leg = _dmi_if_needed(any(leg_only) or leg_only[i], safe_leg, reps[i], _row_targets(i, reps, safe_leg), res)
    return [
        0.0 if i == j else _pair_dist_m(dmi_edge, dmi_leg, reps[i], reps[j], leg_only[i] or leg_only[j], res)
        for j in range(len(reps))
    ]


def _zone_pairwise_costs(selected_zones: list, edge_safe: np.ndarray, safe_leg: np.ndarray, ctx: dict, start_rc: tuple) -> tuple:
    res = ctx["res"]
    leg_only = [not np.any(edge_safe & _zone_mask(z, ctx)) for z in selected_zones]
    reps = [_zone_nav_medoid(z, edge_safe, safe_leg, ctx) for z in selected_zones]
    dm0_edge = _dijkstra_dist_map(edge_safe, start_rc, targets=_row_targets(-1, reps, edge_safe, leg_only), res=res)
    dm0_leg = _dmi_if_needed(any(leg_only), safe_leg, start_rc, _row_targets(-1, reps, safe_leg), res)
    d_start = [_zone_start_cost(z, dm0_edge, dm0_leg, edge_safe, safe_leg, ctx, start_rc, reps[i]) for i, z in enumerate(selected_zones)]
    return reps, d_start, [_zone_dist_row(i, reps, leg_only, edge_safe, safe_leg, res) for i in range(len(selected_zones))]


def _hk_relax_edge(dp: list, parent: list, mask: int, i: int, j: int, cur: float, dist: list) -> None:
    if mask & (1 << j):
        return
    nm, nd = mask | (1 << j), cur + dist[i][j]
    if nd < dp[nm][j]:
        dp[nm][j], parent[nm][j] = nd, i


def _hk_relax_from(dp: list, parent: list, mask: int, i: int, n: int, dist: list) -> None:
    if not (mask & (1 << i)):
        return
    cur = dp[mask][i]
    if cur >= 1e17:
        return
    for j in range(n):
        _hk_relax_edge(dp, parent, mask, i, j, cur, dist)


def _hk_relax_mask(dp: list, parent: list, mask: int, n: int, dist: list) -> None:
    for i in range(n):
        _hk_relax_from(dp, parent, mask, i, n, dist)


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


def _try_two_opt_pair(order: list, i: int, j: int, d_start: list, dist: list, best_cost: float):
    cand = order[:i] + list(reversed(order[i : j + 1])) + order[j + 1 :]
    cc = _open_tour_cost(cand, d_start, dist)
    return (cand, cc) if cc < best_cost - 1e-6 else None


def _two_opt_pairs(n: int):
    return ((i, j) for i in range(n - 1) for j in range(i + 1, n))


def _two_opt_pass(order: list, d_start: list, dist: list, best_cost: float) -> tuple:
    hit = next((r for i, j in _two_opt_pairs(len(order)) if (r := _try_two_opt_pair(order, i, j, d_start, dist, best_cost)) is not None), None)
    return (hit[0], hit[1], True) if hit is not None else (order, best_cost, False)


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


def _boundary_cells_rc(mask: np.ndarray) -> tuple:
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    inner = p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    bmask = mask & (~inner)
    rs, cs = np.nonzero(bmask if np.any(bmask) else mask)
    return rs, cs


def find_zone_doorway_rc(z_a: dict, z_b: dict, edge_safe: np.ndarray, safe_leg: np.ndarray, ctx: dict) -> tuple:
    """Return the navigable boundary cell of z_b closest to z_a (the inter-zone doorway)."""
    ma = edge_safe & _zone_mask(z_a, ctx)
    if not np.any(ma):
        ma = safe_leg & _zone_mask(z_a, ctx)
    mb = edge_safe & _zone_mask(z_b, ctx)
    if not np.any(mb):
        mb = safe_leg & _zone_mask(z_b, ctx)
    ra, ca = _boundary_cells_rc(ma)
    rb, cb = _boundary_cells_rc(mb)
    if len(ra) == 0 or len(rb) == 0:
        return _zone_nav_medoid(z_b, edge_safe, safe_leg, ctx)
    sa = (len(ra) + 399) // 400
    sb = (len(rb) + 399) // 400
    ra_s, ca_s = ra[::sa], ca[::sa]
    rb_s, cb_s = rb[::sb], cb[::sb]
    d2 = (ra_s[:, None] - rb_s[None, :]) ** 2 + (ca_s[:, None] - cb_s[None, :]) ** 2
    ib = int(np.argmin(d2)) % len(rb_s)
    return (int(rb_s[ib]), int(cb_s[ib]))


def _pick_zone_order(n: int, d_start: list, dist: list) -> list:
    return _held_karp_open_path(d_start, dist) if n <= 12 else _greedy_2opt_open_path(d_start, dist)


def order_zones_optimal(selected_zones: list, edge_safe: np.ndarray, safe_leg: np.ndarray, ctx: dict, start_rc: tuple) -> tuple:
    """Return (ordered_zones, ordered_reps) minimizing open-path inter-zone Dijkstra transit."""
    if len(selected_zones) <= 1:
        return list(selected_zones), [_zone_nav_medoid(z, edge_safe, safe_leg, ctx) for z in selected_zones]
    reps, d_start, dist = _zone_pairwise_costs(selected_zones, edge_safe, safe_leg, ctx, start_rc)
    order = _pick_zone_order(len(selected_zones), d_start, dist)
    return [selected_zones[i] for i in order], [reps[i] for i in order]
