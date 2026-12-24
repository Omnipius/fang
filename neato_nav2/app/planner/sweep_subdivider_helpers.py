# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat, zero-nesting helpers for planner.sweep_subdivider (CC<=5, NEST_PEN=0)."""

import math
import numpy as np


def try_pick_split_k(chosen: list, k: int, min_sep: int, max_splits: int) -> bool:
    if len(chosen) >= max_splits or not all(abs(k - ck) >= min_sep for ck in chosen):
        return False
    chosen.append(k)
    return True


def hole_nbr_mark(sub_c: np.ndarray, sub_sc: np.ndarray, vis: np.ndarray, q, nr: int, nc: int, sh: int, sw: int) -> bool:
    if not (0 <= nr < sh and 0 <= nc < sw):
        return False
    if sub_c[nr, nc]:
        _enqueue_unvis(vis, q, nr, nc)
        return True
    return bool(sub_sc[nr, nc])


def _enqueue_unvis(vis: np.ndarray, q, nr: int, nc: int) -> None:
    if not vis[nr, nc]:
        vis[nr, nc] = True
        q.append((nr, nc))


def stamp_hole_if_enclosed(out: np.ndarray, sub_c: np.ndarray, sub_sc: np.ndarray, vis: np.ndarray, sr: int, sc: int, r0: int, c0: int, sh: int, sw: int, max_hole: int, collect_fn) -> None:
    if vis[sr, sc]:
        return
    comp, enclosed = collect_fn(sub_c, sub_sc, vis, sr, sc, sh, sw)
    if enclosed and len(comp) <= max_hole:
        _stamp_pts_off(out, comp, r0, c0)


def _stamp_pts_off(out: np.ndarray, comp: list, r0: int, c0: int) -> None:
    for pr, pc in comp:
        out[r0 + pr, c0 + pc] = True


def enqueue_strip_nbr(strip: np.ndarray, labels: np.ndarray, q, lid: int, nr: int, nc: int, h: int, w: int) -> None:
    if 0 <= nr < h and 0 <= nc < w and strip[nr, nc] and labels[nr, nc] == 0:
        labels[nr, nc] = lid
        q.append((nr, nc))


def label_strip_seed(sub_mask: np.ndarray, sub_lbl: np.ndarray, lid: int, r0: int, c0: int, a: int, axis: int, comps: dict, collect_fn) -> int:
    if sub_lbl[r0, c0] != 0:
        return lid
    lid += 1
    pts = collect_fn(sub_mask, sub_lbl, lid, r0, c0)
    comps[lid] = [(r + a, c) for r, c in pts] if axis == 0 else [(r, c + a) for r, c in pts]
    return lid


def bump_nbr_if_diff(labels: np.ndarray, counts: dict, nr: int, nc: int, self_id: int) -> None:
    if not (0 <= nr < labels.shape[0] and 0 <= nc < labels.shape[1]):
        return
    nl = int(labels[nr, nc])
    if nl > 0 and nl != self_id:
        counts[nl] = counts.get(nl, 0) + 1


def merge_sliver_into(labels: np.ndarray, comps: dict, lid: int, nb: int, pts: list) -> None:
    for r, c in pts:
        labels[r, c] = nb
    comps[nb].extend(pts)
    del comps[lid]


def try_pick_next_sz(best_state: list, idx: int, runs: list, dmap, h: int, w: int, cur_rc: tuple, ep_dist_fn, rev_fn) -> None:
    _eval_sz_seq(best_state, idx, runs, dmap, h, w, cur_rc, ep_dist_fn)
    _eval_sz_seq(best_state, idx, rev_fn(runs), dmap, h, w, cur_rc, ep_dist_fn)


def _eval_sz_seq(best_state: list, idx: int, seq: list, dmap, h: int, w: int, cur_rc: tuple, ep_dist_fn) -> None:
    cost = ep_dist_fn(dmap, h, w, seq[0][0], cur_rc)
    if cost < best_state[0]:
        best_state[0], best_state[1] = cost, (idx, seq, cost)


def sz_jump_cost(all_runs: list, ri: int, a_pt: tuple, dmap, safe_nav, cur_rc: tuple, h: int, w: int, ep_fn, route_fn) -> float:
    if not all_runs:
        return 0.0
    return ep_fn(dmap, h, w, a_pt, cur_rc) if ri == 0 else route_fn(safe_nav, all_runs[-1][-1], a_pt)


def append_if_runs(out: list, r: dict) -> None:
    if r["runs"]:
        out.append(r)


def maybe_append_eval(cands: list, ev) -> None:
    if ev is not None:
        cands.append(ev)


def refine_one_sz(sz: np.ndarray, idx: int, n_sz: int, axis: int, refined: list, planner_args: tuple, sz_cache: dict, refine_fn) -> bool:
    parts = refine_fn(sz, axis, 8 - len(refined) - (n_sz - idx - 1), planner_args, sz_cache)
    if parts is None:
        refined.append(sz)
        return False
    refined.extend(parts)
    return True


def finite_all_targets(dmap: np.ndarray, targets) -> bool:
    return not targets or all(math.isfinite(float(dmap[pt])) for pt in targets)


def inb_valid_splits(splits: list, limit: int) -> list:
    return list(filter(lambda s: 0 < s < limit, splits))


def split_score_ok(dn: int, dw: int, w_cur: int, prev_w: int, min_dw: int) -> bool:
    return dn > 0 or dw >= max(min_dw, int(round(0.30 * max(w_cur, prev_w))))


def record_split_if_sc(raw: list, sc) -> None:
    if sc is not None:
        raw.append(sc)
