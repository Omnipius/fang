# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat, zero-nesting helpers for Held-Karp cell, block, pocket, and furniture-loop ordering."""

import contextlib
import contextvars
import math

import numpy as np

_ROOM_DMAP_CACHE = contextvars.ContextVar("_ROOM_DMAP_CACHE", default=None)


@contextlib.contextmanager
def room_dmap_cache():
    """Share Dijkstra distance maps across all HK evaluations of one room mask."""
    tok = _ROOM_DMAP_CACHE.set({})
    try:
        yield
    finally:
        _ROOM_DMAP_CACHE.reset(tok)


def _dmap_covers_targets(dm: np.ndarray, targets) -> bool:
    return not targets or all(math.isfinite(float(dm[pt])) for pt in targets)


def _room_dmap_key(safe_nav: np.ndarray, cur_rc: tuple, roi: tuple, res: float) -> tuple:
    return (id(safe_nav), int(round(cur_rc[0])), int(round(cur_rc[1])), roi, round(float(res), 6))


def _room_hit_usable(hit, safe_nav: np.ndarray, targets) -> bool:
    if hit is None or hit[0] is not safe_nav:
        return False
    if not targets:
        return bool(hit[2])
    return bool(hit[3]) or _dmap_covers_targets(hit[1], targets)


def room_cached_sub_dmap_meta(safe_nav: np.ndarray, cur_rc: tuple, roi: tuple, targets, res: float = 0.05):
    rcache = _ROOM_DMAP_CACHE.get()
    if rcache is None:
        return None
    hit = rcache.get(_room_dmap_key(safe_nav, cur_rc, roi, res))
    return (hit[1], bool(hit[3])) if _room_hit_usable(hit, safe_nav, targets) else None


def room_cached_sub_dmap(safe_nav: np.ndarray, cur_rc: tuple, roi: tuple, targets, res: float = 0.05):
    hit = room_cached_sub_dmap_meta(safe_nav, cur_rc, roi, targets, res=res)
    return hit[0] if hit is not None else None


def store_room_sub_dmap(safe_nav: np.ndarray, cur_rc: tuple, roi: tuple, dmap: np.ndarray, res: float = 0.05, is_complete: bool = True, used_full: bool = False) -> np.ndarray:
    rcache = _ROOM_DMAP_CACHE.get()
    if rcache is not None:
        rcache[_room_dmap_key(safe_nav, cur_rc, roi, res)] = (safe_nav, dmap, bool(is_complete), bool(used_full))
    return dmap


def _maybe_add_hk_exit(seen: set, out: list, ri_runs: list, safe_nav: np.ndarray, roi: tuple, targets, res: float, cache: dict) -> None:
    key = (int(round(ri_runs[-1][-1][0])), int(round(ri_runs[-1][-1][1])))
    if key in seen or key in cache:
        return
    if room_cached_sub_dmap_meta(safe_nav, key, roi, targets, res=res) is None:
        seen.add(key)
        out.append(key)


def _collect_hk_exits(clean_bv: list, safe_nav: np.ndarray, roi: tuple, targets, res: float, cache: dict) -> list:
    seen, out = set(), []
    for bv in clean_bv:
        for ri_runs, _, _ in bv:
            _maybe_add_hk_exit(seen, out, ri_runs, safe_nav, roi, targets, res, cache)
    return out


def _finish_prewarm_one(key: tuple, dm: np.ndarray, safe_nav: np.ndarray, roi: tuple, targets, res: float, cache: dict, full_fn) -> None:
    used_full = bool(roi is None)
    if targets and any(not math.isfinite(float(dm[pt])) for pt in targets):
        dm = full_fn(safe_nav, key, bound_box=None, targets=targets, res=res)
        used_full = True
    cache[key] = store_room_sub_dmap(safe_nav, key, roi, dm, res=res, is_complete=(targets is None), used_full=used_full)


def _can_prewarm_hk(res: float, targets, roi) -> bool:
    return float(res) < 0.04 and bool(targets) and roi is not None


def prewarm_hk_dmaps(clean_bv: list, safe_nav: np.ndarray, roi: tuple, targets, res: float, cache: dict, batch_fn, full_fn) -> None:
    if not _can_prewarm_hk(res, targets, roi):
        return
    missing = _collect_hk_exits(clean_bv, safe_nav, roi, targets, res, cache)
    if len(missing) <= 1:
        return
    dms = batch_fn(safe_nav, missing, res, bound_box=roi, targets=targets)
    for key, dm in zip(missing, dms):
        _finish_prewarm_one(key, dm, safe_nav, roi, targets, res, cache, full_fn)


def run_endpoints_key(runs: list) -> tuple:
    return (round(runs[0][0][0], 1), round(runs[0][0][1], 1), round(runs[-1][-1][0], 1), round(runs[-1][-1][1], 1))


def clamp_rc(p: tuple, h: int, w: int) -> tuple:
    return (min(h - 1, max(0, int(round(p[0])))), min(w - 1, max(0, int(round(p[1])))))


def _add_vl_endpoints(pts: set, vl: list, h: int, w: int) -> None:
    for runs, _, _ in vl:
        pts.add(clamp_rc(runs[0][0], h, w))
        pts.add(clamp_rc(runs[-1][-1], h, w))


def block_endpoint_cells(clean_bv: list, h: int, w: int) -> set:
    pts = set()
    for vl in clean_bv:
        _add_vl_endpoints(pts, vl, h, w)
    return pts


def single_block_best(clean_bv_0: list, d_st_0: list, d_ex_0: list, res: float) -> tuple:
    vi = min(range(len(clean_bv_0)), key=lambda k: d_st_0[k] + d_ex_0[k] + clean_bv_0[k][1])
    runs, intra, rlen = clean_bv_0[vi]
    return runs, (rlen + intra) * res, intra, d_st_0[vi], d_ex_0[vi]


def hk_seq_result(clean_bv: list, seq: list, best_dp: float, d_st: list, d_ex: list, res: float) -> tuple:
    all_runs = [r for ci, cv in seq for r in clean_bv[ci][cv][0]]
    run_cells = sum(clean_bv[ci][cv][2] for ci, cv in seq)
    fi, fv = seq[0]
    best_i, best_v = seq[-1]
    jump_cells = max(0.0, best_dp - d_st[fi][fv])
    return all_runs, (run_cells + jump_cells) * res, jump_cells, d_st[fi][fv], d_ex[best_i][best_v]


def corridor_span_ok(u_proj: np.ndarray, v_proj: np.ndarray, r_f: float) -> bool:
    if (float(u_proj.max()) - float(u_proj.min())) * r_f < 2.0:
        return False
    return (float(v_proj.max()) - float(v_proj.min())) * r_f <= 0.72


def _append_slice_bound(lo: list, hi: list, vs: np.ndarray) -> None:
    if len(vs) >= 3:
        lo.append(float(vs.min()))
        hi.append(float(vs.max()))


def corridor_slice_bounds(v_proj: np.ndarray, u_int: np.ndarray) -> tuple:
    lo, hi = [], []
    for u_val in np.unique(u_int)[::3]:
        _append_slice_bound(lo, hi, v_proj[u_int == u_val])
    return lo, hi


def pocket_bridge_cost(pref_end, raw_suffix: list, jdist) -> float:
    return jdist(pref_end, raw_suffix[0][0]) if (pref_end is not None and raw_suffix) else 0.0


def pocket_exit_cost(prefix: list, raw_suffix: list, exit_rc, jdist) -> float:
    if exit_rc is None:
        return 0.0
    end_run = raw_suffix[-1] if raw_suffix else prefix[-1]
    return jdist(end_run[-1], exit_rc)


def _eval_pocket_suf(prefix: list, cand, suf, pref_end, base_total: float, jdist, exit_rc, eval_fn) -> tuple:
    return eval_fn(pref_end, cand, suf, base_total, jdist, exit_rc), prefix + [cand] + suf


def _best_pocket_cand(prefix: list, raw_suffix: list, cand, pref_end, base_total: float, jdist, hyst: float, exit_rc, reorient_fn, eval_fn) -> tuple:
    c0, s0 = _eval_pocket_suf(prefix, cand, raw_suffix, pref_end, base_total, jdist, exit_rc, eval_fn)
    if not raw_suffix:
        return c0, s0
    c1, s1 = _eval_pocket_suf(prefix, cand, reorient_fn(raw_suffix, cand[-1], hyst), pref_end, base_total, jdist, exit_rc, eval_fn)
    return (c1, s1) if c1 < c0 - 1e-3 else (c0, s0)


def eval_pocket_split(prefix: list, raw_suffix: list, pk: tuple, pref_end, base_total: float, jdist, hyst: float, exit_rc, reorient_fn, eval_fn):
    c0, s0 = _best_pocket_cand(prefix, raw_suffix, pk, pref_end, base_total, jdist, hyst, exit_rc, reorient_fn, eval_fn)
    c1, s1 = _best_pocket_cand(prefix, raw_suffix, tuple(reversed(pk)), pref_end, base_total, jdist, hyst, exit_rc, reorient_fn, eval_fn)
    return (c1, s1) if c1 < c0 - 1e-3 else (c0, s0)


def floop_dp_entry(dist_fn, dm_st, pt, cur_rc: tuple, h: int, w: int) -> tuple:
    return (dist_fn(dm_st, pt, cur_rc, h, w), 0.0)


def seed_floop_dp(dp: list, idxs: list, loop_cands: list, dm_st, cur_rc: tuple, h: int, w: int, dist_fn) -> None:
    for i, vi in idxs:
        dp[1 << i][i][vi] = floop_dp_entry(dist_fn, dm_st, loop_cands[i][1][vi][2], cur_rc, h, w)


def step_cell_seq_run(runs: list, run: dict, cur_rev: bool, hyst: float, pick_fn) -> tuple:
    pts = tuple(run.get("pts") or (run["p0"], run["p1"]))
    if runs:
        cur_rev = pick_fn(runs[-1][-1], pts, cur_rev, hyst)
    pts_ord = tuple(reversed(pts)) if cur_rev else pts
    gap = math.hypot(pts_ord[0][0] - runs[-1][-1][0], pts_ord[0][1] - runs[-1][-1][1]) if runs else 0.0
    runs.append(pts_ord)
    return cur_rev, gap


def store_block_variant(dedup: dict, runs: list, safe_nav: np.ndarray, jump_fn, run_len_fn) -> None:
    intra = sum(jump_fn(safe_nav, runs[k][-1], runs[k + 1][0]) for k in range(len(runs) - 1))
    rlen = sum(run_len_fn(r) for r in runs)
    key = run_endpoints_key(runs)
    if key not in dedup or intra < dedup[key][1]:
        dedup[key] = (runs, intra, rlen)


def cell_variant_add(seen: dict, cell: list, ro: bool, ir: bool, res: float, build_fn) -> None:
    runs, intra = build_fn(cell, ro, ir, res)
    key = run_endpoints_key(runs)
    if key not in seen or intra < seen[key][1]:
        seen[key] = (runs, intra)


def fill_pair_dists_for_vj(d_pair: dict, i: int, vi: int, j: int, vj: int, dm, h: int, w: int, rj_runs, rj_intra: float, ex_pt, ep_dist_fn) -> None:
    d_pair[(i, vi, j, vj)] = ep_dist_fn(dm, h, w, rj_runs[0][0], ex_pt) + rj_intra


def fill_pair_dists_for_j(d_pair: dict, clean_bv: list, i: int, vi: int, j: int, dm, h: int, w: int, ex_pt, ep_dist_fn) -> None:
    if i == j:
        return
    for vj, (rj_runs, rj_intra, _) in enumerate(clean_bv[j]):
        fill_pair_dists_for_vj(d_pair, i, vi, j, vj, dm, h, w, rj_runs, rj_intra, ex_pt, ep_dist_fn)


def fill_pair_dists_for_vi(d_pair: dict, clean_bv: list, i: int, vi: int, ex_pt, safe_nav, cache: dict, roi, targets, res: float, dmap_fn, ep_dist_fn) -> None:
    h, w = safe_nav.shape
    dm = dmap_fn(cache, safe_nav, ex_pt, roi, targets, res)
    for j in range(len(clean_bv)):
        fill_pair_dists_for_j(d_pair, clean_bv, i, vi, j, dm, h, w, ex_pt, ep_dist_fn)


def relax_hk_vj(dp: list, par: list, mask: int, nm: int, i: int, vi: int, j: int, vj: int, cur: float, d_pair: dict) -> None:
    nd = cur + d_pair[(i, vi, j, vj)]
    if nd < dp[nm][j][vj]:
        dp[nm][j][vj] = nd
        par[nm][j][vj] = (i, vi)


def relax_hk_j(dp: list, par: list, mask: int, i: int, vi: int, j: int, cur: float, clean_bv: list, d_pair: dict) -> None:
    if mask & (1 << j):
        return
    nm = mask | (1 << j)
    for vj in range(len(clean_bv[j])):
        relax_hk_vj(dp, par, mask, nm, i, vi, j, vj, cur, d_pair)


def relax_hk_mask_i(dp: list, par: list, mask: int, i: int, m: int, clean_bv: list, d_pair: dict, relax_node_fn) -> None:
    if not (mask & (1 << i)):
        return
    for vi in range(len(clean_bv[i])):
        relax_node_fn(dp, par, mask, i, vi, m, clean_bv, d_pair)


def pick_greedy_for_variant(best_state: list, bi: int, vl_item: tuple, dmap, h: int, w: int, cur_rc: tuple, ep_dist_fn) -> None:
    runs, intra, rlen = vl_item
    d_step = ep_dist_fn(dmap, h, w, runs[0][0], cur_rc)
    if d_step + intra < best_state[0]:
        best_state[0] = d_step + intra
        best_state[1] = (bi, runs, intra, rlen, d_step)


def pick_greedy_for_block(best_state: list, bi: int, vl: list, dmap, h: int, w: int, cur_rc: tuple, ep_dist_fn) -> None:
    for vl_item in vl:
        pick_greedy_for_variant(best_state, bi, vl_item, dmap, h, w, cur_rc, ep_dist_fn)


def add_floop_mid_if_safe(pts: list, idx: int, a: tuple, b: tuple, edge_safe: np.ndarray, h: int, w: int, res: float) -> None:
    if math.hypot(b[0] - a[0], b[1] - a[1]) * res < 0.50:
        return
    mid = (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]))
    mr, mc = clamp_rc(mid, h, w)
    if edge_safe[mr, mc]:
        pts.append((idx, True, mid))


def relax_floop_vj(dp: list, par: list, mask: int, nm: int, i: int, vi: int, j: int, vj: int, pt_i: tuple, pt_j: tuple, cur_tot: float, cur_inter: float, dm_i, h: int, w: int, dist_fn) -> None:
    step_d = dist_fn(dm_i, pt_j, pt_i, h, w)
    cand = (cur_tot + step_d, cur_inter + step_d)
    old = dp[nm][j][vj]
    if (round(cand[0], 6), round(cand[1], 6)) < (round(old[0], 6), round(old[1], 6)):
        dp[nm][j][vj] = cand
        par[nm][j][vj] = (i, vi)


def relax_floop_j(dp: list, par: list, mask: int, i: int, vi: int, j: int, pt_i: tuple, cur_tot: float, cur_inter: float, loop_cands: list, dm_i, h: int, w: int, dist_fn) -> None:
    if mask & (1 << j):
        return
    nm = mask | (1 << j)
    for vj, (_, _, pt_j) in enumerate(loop_cands[j][1]):
        relax_floop_vj(dp, par, mask, nm, i, vi, j, vj, pt_i, pt_j, cur_tot, cur_inter, dm_i, h, w, dist_fn)


def relax_floop_vi(dp: list, par: list, mask: int, i: int, vi: int, pt_i: tuple, loop_cands: list, dm_cache: dict, edge_safe, z_roi, targets, res: float, dmap_fn, relax_fn, dist_fn) -> None:
    if dp[mask][i][vi][0] >= 1e17:
        return
    h, w = edge_safe.shape
    dm_i = dmap_fn(dm_cache, edge_safe, pt_i, z_roi, targets, res)
    relax_fn(dp, par, mask, i, vi, loop_cands, dm_i, h, w, dist_fn)


def relax_floop_mask_i(dp: list, par: list, mask: int, i: int, loop_cands: list, dm_cache: dict, edge_safe, z_roi, targets, res: float, dmap_fn, relax_fn, dist_fn) -> None:
    if not (mask & (1 << i)):
        return
    for vi, (_, _, pt_i) in enumerate(loop_cands[i][1]):
        relax_floop_vi(dp, par, mask, i, vi, pt_i, loop_cands, dm_cache, edge_safe, z_roi, targets, res, dmap_fn, relax_fn, dist_fn)


def filter_nav_pts(pts: set, mask: np.ndarray) -> set:
    return set(filter(mask.__getitem__, pts))


def raw_floop_target_pts(rem: list, h: int, w: int) -> set:
    pts = set()
    for fl in rem:
        _add_floop_pts(pts, fl[:-1], h, w)
    return pts


def _add_floop_pts(pts: set, items: list, h: int, w: int) -> None:
    for pt in items:
        pts.add(clamp_rc(pt, h, w))


def cand_floop_target_pts(loop_cands: list, h: int, w: int) -> set:
    pts = set()
    for _, pl in loop_cands:
        _add_cand_pl_pts(pts, pl, h, w)
    return pts


def _add_cand_pl_pts(pts: set, pl: list, h: int, w: int) -> None:
    for p in pl:
        pts.add(clamp_rc(p[2], h, w))


def order_boustro_hk(c_vars: list, safe_nav, start_rc: tuple, exit_rc, roi: tuple, res: float, hk_fn, rev_fn) -> tuple:
    oruns, _dm, jlen, _ds, _de = hk_fn(c_vars, safe_nav, start_rc, exit_rc, roi, res)
    variants = c_vars[0] if len(c_vars) == 1 else [oruns, rev_fn(oruns)]
    return oruns, jlen, variants


def order_boustro_greedy(c_vars: list, safe_nav, start_rc: tuple, exit_rc, roi: tuple, res: float, dedup_fn, greedy_fn, rev_fn) -> tuple:
    oruns, _dm, jlen, _ds, _de = greedy_fn(dedup_fn(c_vars, safe_nav), safe_nav, start_rc, exit_rc, roi, res)
    return oruns, jlen, [oruns, rev_fn(oruns)]


def _in_nav(safe_nav: np.ndarray, k: tuple) -> bool:
    h, w = safe_nav.shape
    return 0 <= k[0] < h and 0 <= k[1] < w and bool(safe_nav[k])


def _append_opt_pt(pts: list, p) -> None:
    if p is not None:
        pts.append((float(p[0]), float(p[1])))


def pocket_endpoints_roi(runs: list, pocket_runs: list, start_rc, exit_rc, shape: tuple, pad: int):
    pts = []
    for run in list(runs) + list(pocket_runs):
        pts.extend((run[0], run[-1]))
    _append_opt_pt(pts, start_rc)
    _append_opt_pt(pts, exit_rc)
    if not pts:
        return None
    h, w = shape
    rs, cs = [p[0] for p in pts], [p[1] for p in pts]
    return (
        max(0, int(math.floor(min(rs))) - pad),
        min(h - 1, int(math.ceil(max(rs))) + pad),
        max(0, int(math.floor(min(cs))) - pad),
        min(w - 1, int(math.ceil(max(cs))) + pad),
    )


def pocket_nav_targets(runs: list, pocket_runs: list, start_rc, exit_rc, safe_nav: np.ndarray) -> set:
    pts = []
    for run in list(runs) + list(pocket_runs):
        pts.extend((run[0], run[-1]))
    _append_opt_pt(pts, start_rc)
    _append_opt_pt(pts, exit_rc)
    out = {(int(round(p[0])), int(round(p[1]))) for p in pts}
    return {k for k in out if _in_nav(safe_nav, k)}


def _entry_covers_kb(dm: np.ndarray, is_full: bool, kb_ok: bool, kb: tuple) -> bool:
    return is_full or not kb_ok or math.isfinite(float(dm[kb]))


def _upgrade_pocket_dmap(dmaps: dict, entry: tuple, safe_nav: np.ndarray, ka: tuple, kb: tuple, kb_ok: bool, all_targets, res: float, full_dmap_fn):
    dm, is_full = entry
    if _entry_covers_kb(dm, is_full, kb_ok, kb):
        return dm
    dm = full_dmap_fn(safe_nav, ka, bound_box=None, targets=all_targets, res=res)
    dmaps[ka] = (dm, True)
    return dm


def _pocket_is_full_entry(used_full: bool, all_targets, tgts) -> bool:
    return bool(used_full and (all_targets is not None or tgts is None))


def _cached_pocket_dmap(dmaps: dict, safe_nav: np.ndarray, ka: tuple, kb: tuple, roi, all_targets, res: float, sub_dmap_meta_fn, full_dmap_fn):
    kb_ok = _in_nav(safe_nav, kb)
    tgts = all_targets or ({kb} if kb_ok else None)
    entry = dmaps.get(ka)
    if entry is not None:
        return _upgrade_pocket_dmap(dmaps, entry, safe_nav, ka, kb, kb_ok, all_targets, res, full_dmap_fn)
    dm, used_full = sub_dmap_meta_fn(safe_nav, ka, roi, tgts, res=res)
    dmaps[ka] = (dm, _pocket_is_full_entry(used_full, all_targets, tgts))
    return dm


def pocket_dmap_dist(dmaps: dict, safe_nav: np.ndarray, a: tuple, b: tuple, roi, res: float, line_clear_fn, sub_dmap_meta_fn, full_dmap_fn, ep_dist_fn, all_targets=None) -> float:
    if line_clear_fn(safe_nav, a, b):
        return math.hypot(b[0] - a[0], b[1] - a[1])
    h, w = safe_nav.shape
    ka, kb = (int(round(a[0])), int(round(a[1]))), (int(round(b[0])), int(round(b[1])))
    if ka in dmaps:
        return ep_dist_fn(_cached_pocket_dmap(dmaps, safe_nav, ka, kb, roi, all_targets, res, sub_dmap_meta_fn, full_dmap_fn), h, w, b, a)
    if kb in dmaps and _in_nav(safe_nav, ka):
        return ep_dist_fn(_cached_pocket_dmap(dmaps, safe_nav, kb, ka, roi, all_targets, res, sub_dmap_meta_fn, full_dmap_fn), h, w, a, b)
    dm = _cached_pocket_dmap(dmaps, safe_nav, ka, kb, roi, all_targets, res, sub_dmap_meta_fn, full_dmap_fn)
    return ep_dist_fn(dm, h, w, b, a)
