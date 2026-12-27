# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Optimal multi-variant Held-Karp ordering for cells, sweep blocks, pockets, and furniture loops."""

from collections import deque
import math

import numpy as np

from grid_ops import cells_for_m, downsample_dijkstra_batch
from planner.cell_order_helpers import (
    block_endpoint_cells, cand_floop_target_pts, cell_variant_add,
    corridor_slice_bounds, corridor_span_ok, eval_pocket_split,
    fill_pair_dists_for_vi, filter_nav_pts, hk_seq_result,
    order_boustro_greedy, order_boustro_hk, pick_greedy_for_block,
    pocket_bridge_cost, pocket_dmap_dist, pocket_endpoints_roi,
    pocket_exit_cost, pocket_nav_targets, prewarm_hk_dmaps,
    raw_floop_target_pts, relax_floop_mask_i, relax_floop_j,
    relax_hk_j, relax_hk_mask_i, add_floop_mid_if_safe,
    room_cached_sub_dmap_meta, room_dmap_cache, seed_floop_dp,
    single_block_best, step_cell_seq_run, store_block_variant,
    store_room_sub_dmap,
)
from planner.grid_routing import _dijkstra_dist_map, _line_clear_on_mask, _route_on_mask


def _run_len_cells(run) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(run[:-1], run[1:]))


def _reverse_runs(runs: list) -> list:
    return [tuple(reversed(run)) for run in reversed(runs)]


def _routed_jump_cells(safe_nav: np.ndarray, a_pt: tuple, b_pt: tuple) -> float:
    if _line_clear_on_mask(safe_nav, a_pt, b_pt):
        return math.hypot(b_pt[0] - a_pt[0], b_pt[1] - a_pt[1])
    chain = _route_on_mask(safe_nav, a_pt, b_pt)
    if len(chain) >= 2:
        return sum(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) for p0, p1 in zip(chain[:-1], chain[1:]))
    return math.hypot(b_pt[0] - a_pt[0], b_pt[1] - a_pt[1]) + 25.0


def _ep_dist_grid(dmap, h: int, w: int, ep: tuple) -> float:
    er, ec = int(round(ep[0])), int(round(ep[1]))
    return float(dmap[er, ec]) if (0 <= er < h and 0 <= ec < w and math.isfinite(dmap[er, ec])) else -1.0


def _ep_dist(dmap, h: int, w: int, ep: tuple, cur_rc: tuple) -> float:
    gd = _ep_dist_grid(dmap, h, w, ep) if dmap is not None else -1.0
    if gd >= 0.0:
        return gd
    return math.hypot(ep[0] - cur_rc[0], ep[1] - cur_rc[1]) + (25.0 if dmap is not None else 0.0)


def _sub_dmap_meta(safe_nav: np.ndarray, cur_rc: tuple, roi: tuple, targets, res: float = 0.05) -> tuple:
    cached = room_cached_sub_dmap_meta(safe_nav, cur_rc, roi, targets, res=res)
    if cached is not None:
        return cached
    dmap, used_full = _dijkstra_dist_map(safe_nav, cur_rc, bound_box=roi, targets=targets, res=res), bool(roi is None)
    if targets and any(not math.isfinite(float(dmap[pt])) for pt in targets):
        dmap, used_full = _dijkstra_dist_map(safe_nav, cur_rc, bound_box=None, targets=targets, res=res), True
    return store_room_sub_dmap(safe_nav, cur_rc, roi, dmap, res=res, is_complete=(targets is None), used_full=used_full), used_full


def _sub_dmap(safe_nav: np.ndarray, cur_rc: tuple, roi: tuple, targets, res: float = 0.05):
    return _sub_dmap_meta(safe_nav, cur_rc, roi, targets, res=res)[0]


def _pick_closest_rev(prev_end: tuple, pts: tuple, cur_rev: bool, hyst_cells: float) -> bool:
    d_f = math.hypot(pts[0][0] - prev_end[0], pts[0][1] - prev_end[1])
    d_r = math.hypot(pts[-1][0] - prev_end[0], pts[-1][1] - prev_end[1])
    alt_rev = not cur_rev
    d_alt = d_r if alt_rev else d_f
    d_same = d_f if alt_rev else d_r
    return alt_rev if d_alt <= d_same + hyst_cells else cur_rev


def build_cell_seq(cell: list, rev_order: bool, init_rev: bool, res: float) -> tuple:
    """Order runs inside one boustrophedon cell using closest-endpoint orientation with hysteresis."""
    seq = list(reversed(cell)) if rev_order else list(cell)
    runs, intra, cur_rev = [], 0.0, init_rev
    hyst = 0.15 / max(0.01, float(res))
    for run in seq:
        cur_rev, gap = step_cell_seq_run(runs, run, cur_rev, hyst, _pick_closest_rev)
        intra += gap
    return runs, intra


def cell_variants(cell: list, res: float) -> list:
    """Return deduplicated (runs, intra_jump_cells) orientations for a boustrophedon cell."""
    seen = {}
    for ro, ir in ((False, False), (False, True), (True, False), (True, True)):
        cell_variant_add(seen, cell, ro, ir, res, build_cell_seq)
    return list(seen.values())


def _dedup_single_block(bv: list, safe_nav: np.ndarray) -> list:
    dedup = {}
    for runs in bv:
        _store_if_nonempty(dedup, runs, safe_nav)
    return list(dedup.values())


def _store_if_nonempty(dedup: dict, runs: list, safe_nav: np.ndarray) -> None:
    if runs:
        store_block_variant(dedup, runs, safe_nav, _routed_jump_cells, _run_len_cells)


def _dedup_block_variants(block_variants: list, safe_nav: np.ndarray) -> list:
    return [vals for bv in block_variants if (vals := _dedup_single_block(bv, safe_nav))]


def _block_targets(clean_bv: list, safe_nav: np.ndarray):
    pts = block_endpoint_cells(clean_bv, safe_nav.shape[0], safe_nav.shape[1])
    return {p for p in pts if safe_nav[p]} or None


def _get_cached_dmap(cache: dict, safe_nav: np.ndarray, pt: tuple, roi: tuple, targets, res: float):
    key = (int(round(pt[0])), int(round(pt[1])))
    if key not in cache:
        cache[key] = _sub_dmap(safe_nav, pt, roi, targets, res=res)
    return cache[key]


def _hk_pair_dists(clean_bv: list, safe_nav: np.ndarray, cache: dict, roi: tuple, targets, res: float) -> dict:
    d_pair = {}
    for i in range(len(clean_bv)):
        _fill_pair_dists_i(d_pair, clean_bv, i, safe_nav, cache, roi, targets, res)
    return d_pair


def _fill_pair_dists_i(d_pair: dict, clean_bv: list, i: int, safe_nav, cache: dict, roi, targets, res: float) -> None:
    for vi, (ri_runs, _, _) in enumerate(clean_bv[i]):
        fill_pair_dists_for_vi(d_pair, clean_bv, i, vi, ri_runs[-1][-1], safe_nav, cache, roi, targets, res, _get_cached_dmap, _ep_dist)


def _hk_exit_table(clean_bv: list, dm_e, h: int, w: int, exit_rc) -> list:
    if dm_e is None:
        return [[0.0] * len(clean_bv[i]) for i in range(len(clean_bv))]
    return [[_ep_dist(dm_e, h, w, v[0][-1][-1], exit_rc) for v in clean_bv[i]] for i in range(len(clean_bv))]


def _hk_start_dists(clean_bv: list, dm_s, h: int, w: int, start_rc: tuple) -> list:
    return [[_ep_dist(dm_s, h, w, v[0][0][0], start_rc) for v in clean_bv[i]] for i in range(len(clean_bv))]


def _hk_multi_tables(clean_bv: list, safe_nav: np.ndarray, start_rc: tuple, exit_rc, roi: tuple, res: float) -> tuple:
    h, w = safe_nav.shape
    raw_t = _block_targets(clean_bv, safe_nav)
    dm_s = _sub_dmap(safe_nav, start_rc, roi, raw_t, res=res)
    targets = filter_nav_pts(raw_t, np.isfinite(dm_s)) if raw_t else None
    dm_e = _sub_dmap(safe_nav, exit_rc, roi, targets, res=res) if exit_rc is not None else None
    d_st = _hk_start_dists(clean_bv, dm_s, h, w, start_rc)
    d_ex = _hk_exit_table(clean_bv, dm_e, h, w, exit_rc)
    cache = {(int(round(start_rc[0])), int(round(start_rc[1]))): dm_s}
    prewarm_hk_dmaps(clean_bv, safe_nav, roi, targets, res, cache, downsample_dijkstra_batch, _dijkstra_dist_map)
    return d_st, d_ex, _hk_pair_dists(clean_bv, safe_nav, cache, roi, targets, res)


def _hk_multi_relax_node(dp: list, par: list, mask: int, i: int, vi: int, m: int, clean_bv: list, d_pair: dict) -> None:
    cur = dp[mask][i][vi]
    if cur >= 1e17:
        return
    for j in range(m):
        relax_hk_j(dp, par, mask, i, vi, j, cur, clean_bv, d_pair)


def _hk_multi_reconstruct(par: list, full: int, best_i: int, best_v: int) -> list:
    seq, mask, ci, cv = [], full, best_i, best_v
    p = (ci, cv)
    while p is not None:
        ci, cv = p
        seq.append((ci, cv))
        p = par[mask][ci][cv]
        mask ^= 1 << ci
    seq.reverse()
    return seq


def _pick_greedy_block(rem: list, dmap, h: int, w: int, cur_rc: tuple) -> tuple:
    best_state = [1e18, None]
    for bi, vl in enumerate(rem):
        pick_greedy_for_block(best_state, bi, vl, dmap, h, w, cur_rc, _ep_dist)
    return best_state[1]


def _greedy_exit_dist(safe_nav: np.ndarray, all_runs: list, cur_rc: tuple, exit_rc, roi: tuple, res: float) -> float:
    if exit_rc is None or not all_runs:
        return 0.0
    dm_e = _sub_dmap(safe_nav, exit_rc, roi, None, res=res)
    return _ep_dist(dm_e, *safe_nav.shape, cur_rc, exit_rc)


def _greedy_multi_blocks(clean_bv: list, safe_nav: np.ndarray, start_rc: tuple, exit_rc, roi: tuple, res: float) -> tuple:
    h, w, rem = safe_nav.shape[0], safe_nav.shape[1], list(clean_bv)
    cur_rc, all_runs, run_cells, jump_cells, d_start_first = (float(start_rc[0]), float(start_rc[1])), [], 0.0, 0.0, 0.0
    while rem:
        dmap = _sub_dmap(safe_nav, cur_rc, roi, _block_targets(rem, safe_nav), res=res)
        bi, runs, intra, rlen, d_step = _pick_greedy_block(rem, dmap, h, w, cur_rc)
        rem.pop(bi)
        jump_cells, d_start_first = _accum_greedy_step(all_runs, jump_cells, d_start_first, d_step, intra)
        run_cells += rlen
        all_runs.extend(runs)
        cur_rc = runs[-1][-1]
    return all_runs, (run_cells + jump_cells) * res, jump_cells, d_start_first, _greedy_exit_dist(safe_nav, all_runs, cur_rc, exit_rc, roi, res)


def _accum_greedy_step(all_runs: list, jump_cells: float, d_start_first: float, d_step: float, intra: float) -> tuple:
    if all_runs:
        return jump_cells + d_step + intra, d_start_first
    return jump_cells + intra, d_step


def _hk_multi_relax_mask(dp: list, par: list, mask: int, m: int, clean_bv: list, d_pair: dict) -> None:
    for i in range(m):
        relax_hk_mask_i(dp, par, mask, i, m, clean_bv, d_pair, _hk_multi_relax_node)


def _all_dp_indices(counts: list) -> list:
    return [(i, vi) for i, cnt in enumerate(counts) for vi in range(cnt)]


def _empty_hk_tables(clean_bv: list, size: int) -> tuple:
    m = len(clean_bv)
    dp = [[[1e18] * len(clean_bv[i]) for i in range(m)] for _ in range(size)]
    par = [[[None] * len(clean_bv[i]) for i in range(m)] for _ in range(size)]
    return dp, par


def _solve_hk_multi_dp(clean_bv: list, d_st: list, d_ex: list, d_pair: dict) -> tuple:
    m, size = len(clean_bv), 1 << len(clean_bv)
    dp, par = _empty_hk_tables(clean_bv, size)
    idxs = _all_dp_indices([len(b) for b in clean_bv])
    for i, vi in idxs:
        dp[1 << i][i][vi] = d_st[i][vi] + clean_bv[i][vi][1]
    for mask in range(1, size):
        _hk_multi_relax_mask(dp, par, mask, m, clean_bv, d_pair)
    full = size - 1
    best_i, best_v = min(idxs, key=lambda iv: dp[full][iv[0]][iv[1]] + d_ex[iv[0]][iv[1]])
    return _hk_multi_reconstruct(par, full, best_i, best_v), dp[full][best_i][best_v]


def order_blocks_hk_multi(block_variants: list, safe_nav: np.ndarray, start_rc: tuple, exit_rc, roi: tuple, res: float) -> tuple:
    """Order blocks and pick each block's orientation variant via exact Held-Karp open-path DP."""
    clean_bv = _dedup_block_variants(block_variants, safe_nav)
    m = len(clean_bv)
    if m == 0:
        return [], 0.0, 0.0, 0.0, 0.0
    if m > 8:
        return _greedy_multi_blocks(clean_bv, safe_nav, start_rc, exit_rc, roi, res)
    d_st, d_ex, d_pair = _hk_multi_tables(clean_bv, safe_nav, start_rc, exit_rc, roi, res)
    if m == 1:
        return single_block_best(clean_bv[0], d_st[0], d_ex[0], res)
    seq, best_dp = _solve_hk_multi_dp(clean_bv, d_st, d_ex, d_pair)
    return hk_seq_result(clean_bv, seq, best_dp, d_st, d_ex, res)


def order_boustrophedon_cells_opt(done_cells: list, safe_nav: np.ndarray, start_rc: tuple, roi: tuple, res: float = 0.05, exit_rc=None) -> tuple:
    """Order boustrophedon cells with 4-variant Held-Karp (<=7 cells) or greedy fallback."""
    if not done_cells:
        return [], 0.0, []
    c_vars = [[v[0] for v in cell_variants(c, res)] for c in done_cells]
    if len(done_cells) <= 7:
        return order_boustro_hk(c_vars, safe_nav, start_rc, exit_rc, roi, res, order_blocks_hk_multi, _reverse_runs)
    return order_boustro_greedy(c_vars, safe_nav, start_rc, exit_rc, roi, res, _dedup_block_variants, _greedy_multi_blocks, _reverse_runs)


def corridor_odd_v_vals(cleanable: np.ndarray, ux: float, uy: float, vx: float, vy: float, v_proj: np.ndarray, u_proj: np.ndarray, res: float):
    """Return 3 evenly spaced lanes for a long narrow corridor (0.22-0.55 m median width) to fix parity."""
    r_f = max(0.01, float(res))
    if not corridor_span_ok(u_proj, v_proj, r_f):
        return None
    lo, hi = corridor_slice_bounds(v_proj, np.rint(u_proj).astype(int))
    if len(lo) < 10:
        return None
    med_lo, med_hi = float(np.median(lo)), float(np.median(hi))
    if not (0.22 <= (med_hi - med_lo) * r_f <= 0.55):
        return None
    inset = min(0.22 * (med_hi - med_lo), 0.06 / r_f)
    va, vb = med_lo + inset, med_hi - inset
    return [va, 0.5 * (va + vb), vb]


def _orient_one_run(run: tuple, prev: tuple, hyst_cells: float) -> tuple:
    d_f = math.hypot(run[0][0] - prev[0], run[0][1] - prev[1])
    d_r = math.hypot(run[-1][0] - prev[0], run[-1][1] - prev[1])
    return tuple(reversed(run)) if d_r + hyst_cells < d_f else run


def _reorient_suffix(suffix: list, start_pt: tuple, hyst_cells: float) -> list:
    out, prev = [], start_pt
    for run in suffix:
        picked = _orient_one_run(run, prev, hyst_cells)
        out.append(picked)
        prev = picked[-1]
    return out


def _tail_jump_cost(prefix_end, cand, tail: list, jdist) -> float:
    cost = jdist(prefix_end, cand[0]) if prefix_end is not None else 0.0
    prev = cand[-1]
    for run in tail:
        cost += jdist(prev, run[0])
        prev = run[-1]
    return cost


def _exit_jump_add(suf: list, cand, exit_rc, jdist) -> float:
    if exit_rc is None:
        return 0.0
    return jdist(suf[-1][-1] if suf else cand[-1], exit_rc)


def _eval_pocket_option(pref_end, cand, suf: list, base_total: float, jdist, exit_rc) -> float:
    return _tail_jump_cost(pref_end, cand, suf, jdist) + _exit_jump_add(suf, cand, exit_rc, jdist) - base_total


def _pocket_base_cost(prefix: list, raw_suffix: list, jdist, exit_rc, start_rc=None) -> tuple:
    pref_end = prefix[-1][-1] if prefix else start_rc
    base_tail = sum(jdist(raw_suffix[k][-1], raw_suffix[k + 1][0]) for k in range(len(raw_suffix) - 1))
    return pref_end, pocket_bridge_cost(pref_end, raw_suffix, jdist) + base_tail + pocket_exit_cost(prefix, raw_suffix, exit_rc, jdist)


def _best_pocket_insertion(out: list, pk: tuple, jdist, hyst: float, exit_rc=None, start_rc=None) -> list:
    best_state = [1e18, None]
    for idx in range(len(out) + 1):
        _try_pocket_idx(best_state, out, idx, pk, jdist, hyst, exit_rc, start_rc)
    return best_state[1] if best_state[1] is not None else (out + [pk])


def _try_pocket_idx(best_state: list, out: list, idx: int, pk: tuple, jdist, hyst: float, exit_rc, start_rc) -> None:
    prefix, raw_suffix = out[:idx], out[idx:]
    pref_end, base_total = _pocket_base_cost(prefix, raw_suffix, jdist, exit_rc, start_rc=start_rc)
    cost, seq = eval_pocket_split(prefix, raw_suffix, pk, pref_end, base_total, jdist, hyst, exit_rc, _reorient_suffix, _eval_pocket_option)
    if cost < best_state[0] - 1e-3:
        best_state[0], best_state[1] = cost, seq


def _insert_one_pocket(out: list, pk: tuple, jdist, hyst: float, exit_rc, start_rc) -> list:
    if not out:
        return [pk]
    return _best_pocket_insertion(out, pk, jdist, hyst, exit_rc=exit_rc, start_rc=start_rc)


def _cached_jdist(jcache: dict, safe_nav: np.ndarray, a, b) -> float:
    key = (round(a[0], 1), round(a[1], 1), round(b[0], 1), round(b[1], 1))
    if key not in jcache:
        jcache[key] = _routed_jump_cells(safe_nav, a, b)
    return jcache[key]


def insert_pockets_min_cost(runs: list, pocket_runs: list, safe_nav: np.ndarray, res: float = 0.05, exit_rc=None, start_rc=None) -> list:
    """Insert each pocket run at its lowest-jump position with optional downstream parity reorientation."""
    out, hyst, jcache, dmaps = list(runs), 0.15 / max(0.01, float(res)), {}, {}
    pad = max(14, int(round(0.70 / max(0.01, float(res)))))
    roi = pocket_endpoints_roi(runs, pocket_runs, start_rc, exit_rc, safe_nav.shape, pad)
    all_targets = pocket_nav_targets(runs, pocket_runs, start_rc, exit_rc, safe_nav) or None

    def jdist(a, b):
        key = (round(a[0], 1), round(a[1], 1), round(b[0], 1), round(b[1], 1))
        if key not in jcache:
            jcache[key] = pocket_dmap_dist(dmaps, safe_nav, a, b, roi, res, _line_clear_on_mask, _sub_dmap_meta, _dijkstra_dist_map, _ep_dist, all_targets=all_targets)
        return jcache[key]

    for pk in pocket_runs:
        out = _insert_one_pocket(out, pk, jdist, hyst, exit_rc, start_rc)
    return out


def _floop_candidate_pts(fl: list, edge_safe: np.ndarray, res: float) -> tuple:
    h, w = edge_safe.shape
    base = fl[:-1] if len(fl) >= 2 and fl[0] == fl[-1] else list(fl)
    pts = []
    for idx in range(len(base)):
        a, b = base[idx], base[(idx + 1) % len(base)]
        pts.append((idx, False, a))
        add_floop_mid_if_safe(pts, idx, a, b, edge_safe, h, w, res)
    return base, pts


def _hk_floop_relax(dp: list, par: list, mask: int, i: int, vi: int, loop_cands: list, dm_i, h: int, w: int, dist_fn) -> None:
    cur_tot, cur_inter = dp[mask][i][vi]
    if cur_tot >= 1e17:
        return
    pt_i = loop_cands[i][1][vi][2]
    for j in range(len(loop_cands)):
        relax_floop_j(dp, par, mask, i, vi, j, pt_i, cur_tot, cur_inter, loop_cands, dm_i, h, w, dist_fn)


def _rotate_floop_to_cand(base: list, cand: tuple) -> list:
    vidx, is_mid, pt = cand
    if is_mid:
        return [pt] + base[vidx + 1 :] + base[: vidx + 1] + [pt]
    return base[vidx:] + base[:vidx] + [base[vidx]]


def _zone_floop_roi(z_mask: np.ndarray, h: int, w: int, res: float) -> tuple:
    pad = cells_for_m(0.60, res, min_cells=12)
    zr, zc = np.nonzero(z_mask)
    return (max(0, int(zr.min()) - pad), min(h - 1, int(zr.max()) + pad), max(0, int(zc.min()) - pad), min(w - 1, int(zc.max()) + pad))


def _greedy_ft_targets(rem: list, h: int, w: int, edge_safe: np.ndarray):
    return filter_nav_pts(raw_floop_target_pts(rem, h, w), edge_safe) or None


def _append_greedy_floop(floops: list, clean_fl: list, cur_rc: tuple) -> tuple:
    if len(clean_fl) < 4:
        return cur_rc
    floops.append(clean_fl)
    return (clean_fl[-1][0], clean_fl[-1][1])


def _greedy_furniture_loops(raw_floops: list, z: dict, z_mask: np.ndarray, cur_rc: tuple, ctx: dict, snap_fn, dist_fn, rot_fn) -> tuple:
    h, w, edge_safe = ctx["h"], ctx["w"], ctx["edge_safe"]
    z_roi = _zone_floop_roi(z_mask, h, w, ctx["res"])
    rem, floops = list(raw_floops), []
    while rem:
        dmap = _dijkstra_dist_map(edge_safe, cur_rc, bound_box=z_roi, targets=_greedy_ft_targets(rem, h, w, edge_safe), res=ctx["res"])
        best_fi = min(range(len(rem)), key=lambda fi: min(dist_fn(dmap, pt, cur_rc, h, w) for pt in rem[fi][:-1]))
        cur_rc = _append_greedy_floop(floops, snap_fn(rot_fn(rem.pop(best_fi), cur_rc, dist_map=dmap), z, ctx), cur_rc)
    return floops, cur_rc


def _floop_targets(loop_cands: list, edge_safe: np.ndarray):
    h, w = edge_safe.shape
    return filter_nav_pts(cand_floop_target_pts(loop_cands, h, w), edge_safe) or None


def _empty_floop_table(loop_cands: list, size: int, fill_val) -> list:
    return [[[fill_val] * len(loop_cands[i][1]) for i in range(len(loop_cands))] for _ in range(size)]


def _init_floop_dp(loop_cands: list, dm_st, cur_rc: tuple, h: int, w: int, dist_fn) -> tuple:
    size = 1 << len(loop_cands)
    dp = _empty_floop_table(loop_cands, size, (1e18, 1e18))
    par = _empty_floop_table(loop_cands, size, None)
    idxs = _all_dp_indices([len(c[1]) for c in loop_cands])
    seed_floop_dp(dp, idxs, loop_cands, dm_st, cur_rc, h, w, dist_fn)
    return dp, par, idxs, size


def _solve_floop_dp(loop_cands: list, dm_st, edge_safe: np.ndarray, z_roi: tuple, targets, cur_rc: tuple, res: float, dist_fn) -> list:
    dp, par, idxs, size = _init_floop_dp(loop_cands, dm_st, cur_rc, edge_safe.shape[0], edge_safe.shape[1], dist_fn)
    dm_cache = {}
    for mask in range(1, size):
        _hk_floop_relax_mask(dp, par, mask, loop_cands, dm_cache, edge_safe, z_roi, targets, res, dist_fn)
    full = size - 1
    best_i, best_v = min(idxs, key=lambda iv: (round(dp[full][iv[0]][iv[1]][0], 6), round(dp[full][iv[0]][iv[1]][1], 6)))
    return _hk_multi_reconstruct(par, full, best_i, best_v)


def _hk_floop_relax_mask(dp: list, par: list, mask: int, loop_cands: list, dm_cache: dict, edge_safe: np.ndarray, z_roi: tuple, targets, res: float, dist_fn) -> None:
    for i in range(len(loop_cands)):
        relax_floop_mask_i(dp, par, mask, i, loop_cands, dm_cache, edge_safe, z_roi, targets, res, _get_cached_dmap, _hk_floop_relax, dist_fn)


def _apply_floop_seq(seq: list, loop_cands: list, z: dict, cur_rc: tuple, ctx: dict, snap_fn) -> tuple:
    floops = []
    for ci, cv in seq:
        base, pts = loop_cands[ci]
        cur_rc = _append_greedy_floop(floops, snap_fn(_rotate_floop_to_cand(base, pts[cv]), z, ctx), cur_rc)
    return floops, cur_rc


def _floop_len_ok(fl: list) -> bool:
    return len(fl) >= 3


def order_furniture_loops_opt(raw_floops: list, z: dict, z_mask: np.ndarray, cur_rc: tuple, ctx: dict, snap_fn, dist_fn, rot_fn=None) -> tuple:
    """Jointly optimize furniture loop visitation order and entry/exit vertex via Held-Karp DP."""
    raw_floops = list(filter(_floop_len_ok, raw_floops))
    if not raw_floops:
        return [], cur_rc
    if len(raw_floops) > 6:
        return _greedy_furniture_loops(raw_floops, z, z_mask, cur_rc, ctx, snap_fn, dist_fn, rot_fn)
    edge_safe, res = ctx["edge_safe"], ctx["res"]
    z_roi = _zone_floop_roi(z_mask, ctx["h"], ctx["w"], res)
    loop_cands = [_floop_candidate_pts(fl, edge_safe, res) for fl in raw_floops]
    targets = _floop_targets(loop_cands, edge_safe)
    dm_st = _dijkstra_dist_map(edge_safe, cur_rc, bound_box=z_roi, targets=targets, res=res)
    return _apply_floop_seq(_solve_floop_dp(loop_cands, dm_st, edge_safe, z_roi, targets, cur_rc, res, dist_fn), loop_cands, z, cur_rc, ctx, snap_fn)
