# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Optimal multi-variant Held-Karp ordering for cells, sweep blocks, pockets, and furniture loops."""

from collections import deque
import math

import numpy as np

from grid_ops import cells_for_m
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


def _ep_dist(dmap, h: int, w: int, ep: tuple, cur_rc: tuple) -> float:
    er, ec = int(round(ep[0])), int(round(ep[1]))
    if dmap is not None and 0 <= er < h and 0 <= ec < w and math.isfinite(dmap[er, ec]):
        return float(dmap[er, ec])
    return math.hypot(ep[0] - cur_rc[0], ep[1] - cur_rc[1]) + (25.0 if dmap is not None else 0.0)


def _sub_dmap(safe_nav: np.ndarray, cur_rc: tuple, roi: tuple, targets, res: float = 0.05):
    dmap = _dijkstra_dist_map(safe_nav, cur_rc, bound_box=roi, targets=targets, res=res)
    if targets and any(not math.isfinite(float(dmap[pt])) for pt in targets):
        return _dijkstra_dist_map(safe_nav, cur_rc, bound_box=None, targets=targets, res=res)
    return dmap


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
    runs, intra = [], 0.0
    hyst = 0.15 / max(0.01, float(res))
    cur_rev = init_rev
    for ri, run in enumerate(seq):
        pts = tuple(run.get("pts") or (run["p0"], run["p1"]))
        if ri > 0:
            cur_rev = _pick_closest_rev(runs[-1][-1], pts, cur_rev, hyst)
        pts_ord = tuple(reversed(pts)) if cur_rev else pts
        if ri > 0:
            intra += math.hypot(pts_ord[0][0] - runs[-1][-1][0], pts_ord[0][1] - runs[-1][-1][1])
        runs.append(pts_ord)
    return runs, intra


def cell_variants(cell: list, res: float) -> list:
    """Return deduplicated (runs, intra_jump_cells) orientations for a boustrophedon cell."""
    seen = {}
    for ro in (False, True):
        for ir in (False, True):
            runs, intra = build_cell_seq(cell, ro, ir, res)
            key = (round(runs[0][0][0], 1), round(runs[0][0][1], 1), round(runs[-1][-1][0], 1), round(runs[-1][-1][1], 1))
            if key not in seen or intra < seen[key][1]:
                seen[key] = (runs, intra)
    return list(seen.values())


def _dedup_single_block(bv: list, safe_nav: np.ndarray) -> list:
    dedup = {}
    for runs in bv:
        if not runs:
            continue
        intra = sum(_routed_jump_cells(safe_nav, runs[k][-1], runs[k + 1][0]) for k in range(len(runs) - 1))
        rlen = sum(_run_len_cells(r) for r in runs)
        key = (round(runs[0][0][0], 1), round(runs[0][0][1], 1), round(runs[-1][-1][0], 1), round(runs[-1][-1][1], 1))
        if key not in dedup or intra < dedup[key][1]:
            dedup[key] = (runs, intra, rlen)
    return list(dedup.values())


def _dedup_block_variants(block_variants: list, safe_nav: np.ndarray) -> list:
    return [vals for bv in block_variants if (vals := _dedup_single_block(bv, safe_nav))]


def _block_targets(clean_bv: list, safe_nav: np.ndarray):
    h, w = safe_nav.shape
    pts = {
        (min(h - 1, max(0, int(round(p[0])))), min(w - 1, max(0, int(round(p[1])))))
        for vl in clean_bv for runs, _, _ in vl for p in (runs[0][0], runs[-1][-1])
    }
    return {p for p in pts if safe_nav[p]} or None


def _get_cached_dmap(cache: dict, safe_nav: np.ndarray, pt: tuple, roi: tuple, targets, res: float):
    key = (int(round(pt[0])), int(round(pt[1])))
    if key not in cache:
        cache[key] = _sub_dmap(safe_nav, pt, roi, targets, res=res)
    return cache[key]


def _hk_pair_dists(clean_bv: list, safe_nav: np.ndarray, cache: dict, roi: tuple, targets, res: float) -> dict:
    h, w, m = safe_nav.shape[0], safe_nav.shape[1], len(clean_bv)
    d_pair = {}
    for i in range(m):
        for vi, (ri_runs, _, _) in enumerate(clean_bv[i]):
            ex_pt = ri_runs[-1][-1]
            dm = _get_cached_dmap(cache, safe_nav, ex_pt, roi, targets, res)
            for j in range(m):
                if i != j:
                    for vj, (rj_runs, rj_intra, _) in enumerate(clean_bv[j]):
                        d_pair[(i, vi, j, vj)] = _ep_dist(dm, h, w, rj_runs[0][0], ex_pt) + rj_intra
    return d_pair


def _hk_exit_table(clean_bv: list, dm_e, h: int, w: int, exit_rc) -> list:
    if dm_e is None:
        return [[0.0] * len(clean_bv[i]) for i in range(len(clean_bv))]
    return [[_ep_dist(dm_e, h, w, v[0][-1][-1], exit_rc) for v in clean_bv[i]] for i in range(len(clean_bv))]


def _hk_multi_tables(clean_bv: list, safe_nav: np.ndarray, start_rc: tuple, exit_rc, roi: tuple, res: float) -> tuple:
    h, w, m = safe_nav.shape[0], safe_nav.shape[1], len(clean_bv)
    raw_t = _block_targets(clean_bv, safe_nav)
    dm_s = _sub_dmap(safe_nav, start_rc, roi, raw_t, res=res)
    targets = {p for p in raw_t if math.isfinite(float(dm_s[p]))} if raw_t else None
    dm_e = _sub_dmap(safe_nav, exit_rc, roi, targets, res=res) if exit_rc is not None else None
    d_st = [[_ep_dist(dm_s, h, w, v[0][0][0], start_rc) for v in clean_bv[i]] for i in range(m)]
    d_ex = _hk_exit_table(clean_bv, dm_e, h, w, exit_rc)
    cache = {(int(round(start_rc[0])), int(round(start_rc[1]))): dm_s}
    return d_st, d_ex, _hk_pair_dists(clean_bv, safe_nav, cache, roi, targets, res)


def _hk_multi_relax_node(dp: list, par: list, mask: int, i: int, vi: int, m: int, clean_bv: list, d_pair: dict) -> None:
    cur = dp[mask][i][vi]
    if cur >= 1e17:
        return
    for j in range(m):
        if mask & (1 << j):
            continue
        nm = mask | (1 << j)
        for vj in range(len(clean_bv[j])):
            nd = cur + d_pair[(i, vi, j, vj)]
            if nd < dp[nm][j][vj]:
                dp[nm][j][vj] = nd
                par[nm][j][vj] = (i, vi)


def _hk_multi_reconstruct(par: list, full: int, best_i: int, best_v: int) -> list:
    seq, mask, ci, cv = [], full, best_i, best_v
    while True:
        seq.append((ci, cv))
        p = par[mask][ci][cv]
        if p is None:
            break
        mask ^= 1 << ci
        ci, cv = p
    seq.reverse()
    return seq


def _pick_greedy_block(rem: list, dmap, h: int, w: int, cur_rc: tuple) -> tuple:
    best_c, best_pick = 1e18, None
    for bi, vl in enumerate(rem):
        for runs, intra, rlen in vl:
            d_step = _ep_dist(dmap, h, w, runs[0][0], cur_rc)
            if d_step + intra < best_c:
                best_c, best_pick = d_step + intra, (bi, runs, intra, rlen, d_step)
    return best_pick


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
        jump_cells += (d_step if all_runs else 0.0) + intra
        d_start_first = d_start_first if all_runs else d_step
        run_cells += rlen
        all_runs.extend(runs)
        cur_rc = runs[-1][-1]
    return all_runs, (run_cells + jump_cells) * res, jump_cells, d_start_first, _greedy_exit_dist(safe_nav, all_runs, cur_rc, exit_rc, roi, res)


def _hk_multi_relax_mask(dp: list, par: list, mask: int, m: int, clean_bv: list, d_pair: dict) -> None:
    for i in range(m):
        if mask & (1 << i):
            for vi in range(len(clean_bv[i])):
                _hk_multi_relax_node(dp, par, mask, i, vi, m, clean_bv, d_pair)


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
        vi = min(range(len(clean_bv[0])), key=lambda k: d_st[0][k] + d_ex[0][k] + clean_bv[0][k][1])
        runs, intra, rlen = clean_bv[0][vi]
        return runs, (rlen + intra) * res, intra, d_st[0][vi], d_ex[0][vi]
    seq, best_dp = _solve_hk_multi_dp(clean_bv, d_st, d_ex, d_pair)
    all_runs = [r for ci, cv in seq for r in clean_bv[ci][cv][0]]
    run_cells = sum(clean_bv[ci][cv][2] for ci, cv in seq)
    fi, fv = seq[0]
    best_i, best_v = seq[-1]
    jump_cells = max(0.0, best_dp - d_st[fi][fv])
    return all_runs, (run_cells + jump_cells) * res, jump_cells, d_st[fi][fv], d_ex[best_i][best_v]


def order_boustrophedon_cells_opt(done_cells: list, safe_nav: np.ndarray, start_rc: tuple, roi: tuple, res: float = 0.05, exit_rc=None) -> tuple:
    """Order boustrophedon cells with 4-variant Held-Karp (<=7 cells) or greedy fallback."""
    if not done_cells:
        return [], 0.0, []
    c_vars = [[v[0] for v in cell_variants(c, res)] for c in done_cells]
    if len(done_cells) <= 7:
        oruns, _dist_m, jlen, _ds, _de = order_blocks_hk_multi(c_vars, safe_nav, start_rc, exit_rc, roi, res)
        variants = c_vars[0] if len(done_cells) == 1 else [oruns, _reverse_runs(oruns)]
        return oruns, jlen, variants
    oruns, _dist_m, jlen, _ds, _de = _greedy_multi_blocks(_dedup_block_variants(c_vars, safe_nav), safe_nav, start_rc, exit_rc, roi, res)
    return oruns, jlen, [oruns, _reverse_runs(oruns)]


def corridor_odd_v_vals(cleanable: np.ndarray, ux: float, uy: float, vx: float, vy: float, v_proj: np.ndarray, u_proj: np.ndarray, res: float):
    """Return 3 evenly spaced lanes for a long narrow corridor (0.22-0.55 m median width) to fix parity."""
    r_f = max(0.01, float(res))
    if (float(u_proj.max()) - float(u_proj.min())) * r_f < 2.0 or (float(v_proj.max()) - float(v_proj.min())) * r_f > 0.72:
        return None
    u_int = np.rint(u_proj).astype(int)
    lo, hi = [], []
    for u_val in np.unique(u_int)[::3]:
        vs = v_proj[u_int == u_val]
        if len(vs) >= 3:
            lo.append(float(vs.min()))
            hi.append(float(vs.max()))
    if len(lo) < 10:
        return None
    med_lo, med_hi = float(np.median(lo)), float(np.median(hi))
    med_w = (med_hi - med_lo) * r_f
    if not (0.22 <= med_w <= 0.55):
        return None
    inset = min(0.22 * (med_hi - med_lo), 0.06 / r_f)
    va, vb = med_lo + inset, med_hi - inset
    return [va, 0.5 * (va + vb), vb]


def _reorient_suffix(suffix: list, start_pt: tuple, hyst_cells: float) -> list:
    out, prev = [], start_pt
    for run in suffix:
        d_f = math.hypot(run[0][0] - prev[0], run[0][1] - prev[1])
        d_r = math.hypot(run[-1][0] - prev[0], run[-1][1] - prev[1])
        picked = tuple(reversed(run)) if d_r + hyst_cells < d_f else run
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


def _eval_pocket_option(pref_end, cand, suf: list, base_total: float, jdist, exit_rc) -> float:
    ex_add = jdist((suf[-1] if suf else cand)[-1], exit_rc) if exit_rc is not None else 0.0
    return _tail_jump_cost(pref_end, cand, suf, jdist) + ex_add - base_total


def _pocket_base_cost(prefix: list, raw_suffix: list, jdist, exit_rc, start_rc=None) -> tuple:
    pref_end = prefix[-1][-1] if prefix else start_rc
    base_tail = sum(jdist(raw_suffix[k][-1], raw_suffix[k + 1][0]) for k in range(len(raw_suffix) - 1))
    base_bridge = jdist(pref_end, raw_suffix[0][0]) if (pref_end is not None and raw_suffix) else 0.0
    base_exit = jdist((raw_suffix[-1] if raw_suffix else prefix[-1])[-1], exit_rc) if exit_rc is not None else 0.0
    return pref_end, base_bridge + base_tail + base_exit


def _best_pocket_insertion(out: list, pk: tuple, jdist, hyst: float, exit_rc=None, start_rc=None) -> list:
    best_cost, best_seq = 1e18, None
    for idx in range(len(out) + 1):
        prefix, raw_suffix = out[:idx], out[idx:]
        pref_end, base_total = _pocket_base_cost(prefix, raw_suffix, jdist, exit_rc, start_rc=start_rc)
        for cand in (pk, tuple(reversed(pk))):
            suf_opts = [raw_suffix, _reorient_suffix(raw_suffix, cand[-1], hyst)] if raw_suffix else [raw_suffix]
            for suf in suf_opts:
                cost = _eval_pocket_option(pref_end, cand, suf, base_total, jdist, exit_rc)
                if cost < best_cost - 1e-3:
                    best_cost, best_seq = cost, prefix + [cand] + suf
    return best_seq if best_seq is not None else (out + [pk])


def insert_pockets_min_cost(runs: list, pocket_runs: list, safe_nav: np.ndarray, res: float = 0.05, exit_rc=None, start_rc=None) -> list:
    """Insert each pocket run at its lowest-jump position with optional downstream parity reorientation."""
    out = list(runs)
    hyst = 0.15 / max(0.01, float(res))
    jcache = {}

    def jdist(a, b) -> float:
        key = (round(a[0], 1), round(a[1], 1), round(b[0], 1), round(b[1], 1))
        if key not in jcache:
            jcache[key] = _routed_jump_cells(safe_nav, a, b)
        return jcache[key]

    for pk in pocket_runs:
        if not out:
            out.append(pk)
            continue
        out = _best_pocket_insertion(out, pk, jdist, hyst, exit_rc=exit_rc, start_rc=start_rc)
    return out


def _floop_candidate_pts(fl: list, edge_safe: np.ndarray, res: float) -> tuple:
    h, w = edge_safe.shape
    base = fl[:-1] if len(fl) >= 2 and fl[0] == fl[-1] else list(fl)
    pts = []
    for idx in range(len(base)):
        a, b = base[idx], base[(idx + 1) % len(base)]
        pts.append((idx, False, a))
        if math.hypot(b[0] - a[0], b[1] - a[1]) * res >= 0.50:
            mid = (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]))
            mr, mc = min(h - 1, max(0, int(round(mid[0])))), min(w - 1, max(0, int(round(mid[1]))))
            if edge_safe[mr, mc]:
                pts.append((idx, True, mid))
    return base, pts


def _hk_floop_relax(dp: list, par: list, mask: int, i: int, vi: int, loop_cands: list, dm_i, h: int, w: int, dist_fn) -> None:
    cur_tot, cur_inter = dp[mask][i][vi]
    if cur_tot >= 1e17:
        return
    pt_i = loop_cands[i][1][vi][2]
    for j in range(len(loop_cands)):
        if mask & (1 << j):
            continue
        nm = mask | (1 << j)
        for vj, (_, _, pt_j) in enumerate(loop_cands[j][1]):
            step_d = dist_fn(dm_i, pt_j, pt_i, h, w)
            cand = (cur_tot + step_d, cur_inter + step_d)
            old = dp[nm][j][vj]
            if (round(cand[0], 6), round(cand[1], 6)) < (round(old[0], 6), round(old[1], 6)):
                dp[nm][j][vj] = cand
                par[nm][j][vj] = (i, vi)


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
    ft = {(min(h - 1, max(0, int(round(pt[0])))), min(w - 1, max(0, int(round(pt[1]))))) for fl in rem for pt in fl[:-1]}
    return {p for p in ft if edge_safe[p]} or None


def _greedy_furniture_loops(raw_floops: list, z: dict, z_mask: np.ndarray, cur_rc: tuple, ctx: dict, snap_fn, dist_fn, rot_fn) -> tuple:
    h, w, edge_safe = ctx["h"], ctx["w"], ctx["edge_safe"]
    z_roi = _zone_floop_roi(z_mask, h, w, ctx["res"])
    rem, floops = list(raw_floops), []
    while rem:
        dmap = _dijkstra_dist_map(edge_safe, cur_rc, bound_box=z_roi, targets=_greedy_ft_targets(rem, h, w, edge_safe), res=ctx["res"])
        best_fi = min(range(len(rem)), key=lambda fi: min(dist_fn(dmap, pt, cur_rc, h, w) for pt in rem[fi][:-1]))
        clean_fl = snap_fn(rot_fn(rem.pop(best_fi), cur_rc, dist_map=dmap), z, ctx)
        if len(clean_fl) >= 4:
            floops.append(clean_fl)
            cur_rc = (clean_fl[-1][0], clean_fl[-1][1])
    return floops, cur_rc


def _floop_targets(loop_cands: list, edge_safe: np.ndarray):
    h, w = edge_safe.shape
    pts = {(min(h - 1, max(0, int(round(p[2][0])))), min(w - 1, max(0, int(round(p[2][1]))))) for _, pl in loop_cands for p in pl}
    return {p for p in pts if edge_safe[p]} or None


def _init_floop_dp(loop_cands: list, dm_st, cur_rc: tuple, h: int, w: int, dist_fn) -> tuple:
    m, size = len(loop_cands), 1 << len(loop_cands)
    dp = [[[(1e18, 1e18)] * len(loop_cands[i][1]) for i in range(m)] for _ in range(size)]
    par = [[[None] * len(loop_cands[i][1]) for i in range(m)] for _ in range(size)]
    idxs = _all_dp_indices([len(c[1]) for c in loop_cands])
    for i, vi in idxs:
        dp[1 << i][i][vi] = (dist_fn(dm_st, loop_cands[i][1][vi][2], cur_rc, h, w), 0.0)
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
    h, w = edge_safe.shape
    for i in range(len(loop_cands)):
        if not (mask & (1 << i)):
            continue
        for vi, (_, _, pt_i) in enumerate(loop_cands[i][1]):
            if dp[mask][i][vi][0] >= 1e17:
                continue
            dm_i = _get_cached_dmap(dm_cache, edge_safe, pt_i, z_roi, targets, res)
            _hk_floop_relax(dp, par, mask, i, vi, loop_cands, dm_i, h, w, dist_fn)


def _apply_floop_seq(seq: list, loop_cands: list, z: dict, cur_rc: tuple, ctx: dict, snap_fn) -> tuple:
    floops = []
    for ci, cv in seq:
        base, pts = loop_cands[ci]
        clean_fl = snap_fn(_rotate_floop_to_cand(base, pts[cv]), z, ctx)
        if len(clean_fl) >= 4:
            floops.append(clean_fl)
            cur_rc = (clean_fl[-1][0], clean_fl[-1][1])
    return floops, cur_rc


def order_furniture_loops_opt(raw_floops: list, z: dict, z_mask: np.ndarray, cur_rc: tuple, ctx: dict, snap_fn, dist_fn, rot_fn=None) -> tuple:
    """Jointly optimize furniture loop visitation order and entry/exit vertex via Held-Karp DP."""
    raw_floops = [fl for fl in raw_floops if len(fl) >= 3]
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
