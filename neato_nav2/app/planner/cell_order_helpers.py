# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure helpers for Held-Karp cell, block, pocket, and furniture-loop ordering."""

import math

import numpy as np


def run_endpoints_key(runs: list) -> tuple:
    return (round(runs[0][0][0], 1), round(runs[0][0][1], 1), round(runs[-1][-1][0], 1), round(runs[-1][-1][1], 1))


def clamp_rc(p: tuple, h: int, w: int) -> tuple:
    return (min(h - 1, max(0, int(round(p[0])))), min(w - 1, max(0, int(round(p[1])))))


def block_endpoint_cells(clean_bv: list, h: int, w: int) -> set:
    pts = set()
    for vl in clean_bv:
        for runs, _, _ in vl:
            pts.add(clamp_rc(runs[0][0], h, w))
            pts.add(clamp_rc(runs[-1][-1], h, w))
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


def corridor_slice_bounds(v_proj: np.ndarray, u_int: np.ndarray) -> tuple:
    lo, hi = [], []
    for u_val in np.unique(u_int)[::3]:
        vs = v_proj[u_int == u_val]
        if len(vs) >= 3:
            lo.append(float(vs.min()))
            hi.append(float(vs.max()))
    return lo, hi


def pocket_bridge_cost(pref_end, raw_suffix: list, jdist) -> float:
    return jdist(pref_end, raw_suffix[0][0]) if (pref_end is not None and raw_suffix) else 0.0


def pocket_exit_cost(prefix: list, raw_suffix: list, exit_rc, jdist) -> float:
    if exit_rc is None:
        return 0.0
    end_run = raw_suffix[-1] if raw_suffix else prefix[-1]
    return jdist(end_run[-1], exit_rc)


def eval_pocket_split(prefix: list, raw_suffix: list, pk: tuple, pref_end, base_total: float, jdist, hyst: float, exit_rc, reorient_fn, eval_fn):
    best_cost, best_seq = 1e18, None
    for cand in (pk, tuple(reversed(pk))):
        suf_opts = [raw_suffix, reorient_fn(raw_suffix, cand[-1], hyst)] if raw_suffix else [raw_suffix]
        for suf in suf_opts:
            cost = eval_fn(pref_end, cand, suf, base_total, jdist, exit_rc)
            if cost < best_cost - 1e-3:
                best_cost, best_seq = cost, prefix + [cand] + suf
    return best_cost, best_seq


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
