# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Automatic 2-level critical-line sweep-zone subdivision minimizing turns and distance."""

from collections import deque
import math

import numpy as np

from grid_ops import area_cells_for_m2, cells_for_m
from planner.grid_routing import _dijkstra_dist_map, _line_clear_on_mask, _route_on_mask
from planner.stripe_planner import _brush_covered_cells, _choose_min_turn_stripes, _endpoint_dist, count_diversion_turns

_TURN_WEIGHT = 2.4


def _run_len_cells(run) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(run[:-1], run[1:]))


def _slice_stats_1d(line: np.ndarray, max_gap: int = 2) -> tuple:
    idx = np.where(line)[0]
    if len(idx) == 0:
        return 0, 0
    return int(len(idx)), 1 + int(np.count_nonzero(np.diff(idx) > max_gap + 1))


def _dedup_splits(raw_cands: list, min_sep: int, max_splits: int = 4) -> list:
    raw_cands.sort(key=lambda item: item[0], reverse=True)
    chosen = []
    for _score, k in raw_cands:
        if all(abs(k - ck) >= min_sep for ck in chosen):
            chosen.append(k)
            if len(chosen) >= max_splits:
                break
    return sorted(chosen)


def _hole_neighbor_step(cr: int, cc: int, sub_c: np.ndarray, sub_sc: np.ndarray, vis: np.ndarray, q: deque, sh: int, sw: int) -> bool:
    enclosed = not (cr == 0 or cr == sh - 1 or cc == 0 or cc == sw - 1)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = cr + dr, cc + dc
        if not (0 <= nr < sh and 0 <= nc < sw):
            enclosed = False
        elif sub_c[nr, nc]:
            if not vis[nr, nc]:
                vis[nr, nc] = True
                q.append((nr, nc))
        elif not sub_sc[nr, nc]:
            enclosed = False
    return enclosed


def _collect_enclosed_hole(sub_c: np.ndarray, sub_sc: np.ndarray, vis: np.ndarray, sr: int, sc: int, sh: int, sw: int) -> tuple:
    q, comp, enclosed = deque([(sr, sc)]), [], True
    vis[sr, sc] = True
    while q:
        cr, cc = q.popleft()
        comp.append((cr, cc))
        if not _hole_neighbor_step(cr, cc, sub_c, sub_sc, vis, q, sh, sw):
            enclosed = False
    return comp, enclosed


def _structural_split_mask(stripe_cleanable: np.ndarray, leg_blocked: np.ndarray, safe_walls: np.ndarray, res: float = 0.05) -> np.ndarray:
    """Plug strictly enclosed interior leg-cutout holes inside stripe_cleanable (safe_walls should be zone-masked)."""
    if leg_blocked is None or safe_walls is None:
        return stripe_cleanable
    cand = leg_blocked & safe_walls & (~stripe_cleanable)
    rs, cs = np.where(stripe_cleanable)
    if len(rs) == 0 or not np.any(cand):
        return stripe_cleanable
    r0, r1, c0, c1 = int(rs.min()), int(rs.max()) + 1, int(cs.min()), int(cs.max()) + 1
    out, sub_sc, sub_c = stripe_cleanable.copy(), stripe_cleanable[r0:r1, c0:c1], cand[r0:r1, c0:c1]
    sh, sw, max_hole = sub_c.shape[0], sub_c.shape[1], area_cells_for_m2(0.35, res, min_cells=16)
    vis = np.zeros_like(sub_c, dtype=bool)
    cy, cx = np.where(sub_c)
    for sr, sc in zip(cy.tolist(), cx.tolist()):
        if vis[sr, sc]:
            continue
        comp, enclosed = _collect_enclosed_hole(sub_c, sub_sc, vis, sr, sc, sh, sw)
        if enclosed and len(comp) <= max_hole:
            for pr, pc in comp:
                out[r0 + pr, c0 + pc] = True
    return out


def _find_critical_splits(mask: np.ndarray, axis: int, res: float) -> list:
    """Detect horizontal (axis=0) or vertical (axis=1) critical cut lines in mask."""
    arr = mask if axis == 0 else mask.T
    active = np.where(np.any(arr, axis=1))[0]
    if len(active) < 6:
        return []
    lo, hi = int(active[0]), int(active[-1])
    min_dw = max(cells_for_m(0.35, res, min_cells=4), 4)
    min_sep = cells_for_m(0.35, res, min_cells=4)
    max_gap = cells_for_m(0.04, res, min_cells=1)
    prev_w, prev_n = _slice_stats_1d(arr[lo], max_gap=max_gap)
    raw = []
    for k in range(lo + 1, hi + 1):
        w_cur, n_cur = _slice_stats_1d(arr[k], max_gap=max_gap)
        if w_cur > 0 and prev_w > 0:
            dw, dn = abs(w_cur - prev_w), abs(n_cur - prev_n)
            if dn > 0 or dw >= max(min_dw, int(round(0.30 * max(w_cur, prev_w)))):
                raw.append((1000.0 * dn + dw, k))
        prev_w, prev_n = w_cur, n_cur
    return _dedup_splits(raw, min_sep=min_sep, max_splits=4)


def _collect_strip_comp(strip: np.ndarray, labels: np.ndarray, lid: int, r0: int, c0: int) -> list:
    h, w = strip.shape
    q = deque([(r0, c0)])
    labels[r0, c0] = lid
    pts = []
    while q:
        cr, cc = q.popleft()
        pts.append((cr, cc))
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < h and 0 <= nc < w and strip[nr, nc] and labels[nr, nc] == 0:
                labels[nr, nc] = lid
                q.append((nr, nc))
    return pts


def _label_single_band(sub_mask: np.ndarray, sub_lbl: np.ndarray, lid: int, a: int, axis: int, comps: dict) -> int:
    rs, cs = np.where(sub_mask)
    for r0, c0 in zip(rs.tolist(), cs.tolist()):
        if sub_lbl[r0, c0] != 0:
            continue
        lid += 1
        pts = _collect_strip_comp(sub_mask, sub_lbl, lid, r0, c0)
        comps[lid] = [(r + a, c) for r, c in pts] if axis == 0 else [(r, c + a) for r, c in pts]
    return lid


def _label_sliced_bands(mask: np.ndarray, splits: list, axis: int) -> tuple:
    h, w = mask.shape
    limit = h if axis == 0 else w
    bounds = [0] + [s for s in splits if 0 < s < limit] + [limit]
    labels, comps, lid = np.zeros((h, w), dtype=np.int32), {}, 0
    for a, b in zip(bounds[:-1], bounds[1:]):
        sub_mask = mask[a:b, :] if axis == 0 else mask[:, a:b]
        sub_lbl = labels[a:b, :] if axis == 0 else labels[:, a:b]
        lid = _label_single_band(sub_mask, sub_lbl, lid, a, axis, comps)
    return labels, comps


def _best_neighbor_label(labels: np.ndarray, pts: list, self_id: int) -> int:
    h, w = labels.shape
    counts = {}
    for r, c in pts:
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w:
                nl = int(labels[nr, nc])
                if nl > 0 and nl != self_id:
                    counts[nl] = counts.get(nl, 0) + 1
    return max(counts, key=lambda key: counts[key]) if counts else 0


def _is_sliver_comp(pts: list, min_area_px: int, min_span_px: int) -> bool:
    if len(pts) < min_area_px:
        return True
    rs, cs = [p[0] for p in pts], [p[1] for p in pts]
    return min(max(rs) - min(rs) + 1, max(cs) - min(cs) + 1) < min_span_px


def _merge_slivers(labels: np.ndarray, comps: dict, min_area_px: int, min_span_px: int) -> dict:
    for _ in range(len(comps) + 1):
        merged = False
        for lid in sorted(list(comps.keys()), key=lambda k: len(comps[k])):
            pts = comps[lid]
            if not _is_sliver_comp(pts, min_area_px, min_span_px):
                continue
            nb = _best_neighbor_label(labels, pts, lid)
            if nb == 0:
                continue
            for r, c in pts:
                labels[r, c] = nb
            comps[nb].extend(pts)
            del comps[lid]
            merged = True
            break
        if not merged:
            break
    return {k: v for k, v in comps.items() if len(v) >= min_area_px}


def _partition_by_splits(mask: np.ndarray, splits: list, axis: int, lane_step: int, res: float) -> list:
    if not splits:
        return []
    labels, comps = _label_sliced_bands(mask, splits, axis)
    min_area_px = area_cells_for_m2(0.20, res, min_cells=12)
    min_span_px = max(3, int(round(0.75 * lane_step)))
    comps = _merge_slivers(labels, comps, min_area_px, min_span_px)
    if not (2 <= len(comps) <= 8):
        return []
    subzones = []
    for pts in comps.values():
        sz = np.zeros_like(mask, dtype=bool)
        sz[[p[0] for p in pts], [p[1] for p in pts]] = True
        subzones.append(sz)
    return subzones


def _split_improves_subzone(base: dict, non_e: list) -> bool:
    if len(non_e) < 2:
        return False
    base_eff = base["u_turns"] + 0.35 * base.get("diversion_turns", 0)
    parts_eff = sum(r["u_turns"] + 0.35 * r.get("diversion_turns", 0) for r in non_e) + len(non_e) - 1
    return parts_eff < base_eff and sum(r["covered_cells"] for r in non_e) >= 0.96 * base["covered_cells"]


def _cached_stripes(sz: np.ndarray, sz_cache: dict, planner_args: tuple) -> dict:
    rs, cs = np.where(sz)
    if len(rs) == 0:
        return {"runs": [], "u_turns": 0, "diversion_turns": 0, "covered_cells": 0}
    r0, r1, c0, c1 = int(rs.min()), int(rs.max()) + 1, int(cs.min()), int(cs.max()) + 1
    key = (r0, r1, c0, c1, sz[r0:r1, c0:c1].tobytes())
    if key not in sz_cache:
        safe_nav, safe_walls, poly, lane_step, start_rc, res, ox, oy, h, leg_blocked = planner_args
        sz_cache[key] = _choose_min_turn_stripes(sz, safe_nav, poly, lane_step, start_rc, res, ox, oy, h, leg_blocked=leg_blocked, safe_walls=safe_walls)
    return sz_cache[key]


def _try_refine_subzone(sz: np.ndarray, perp_axis: int, max_parts: int, planner_args: tuple, sz_cache: dict):
    res, lane_step, leg_blocked, safe_walls = planner_args[5], planner_args[3], planner_args[9], planner_args[1]
    if int(np.count_nonzero(sz)) * res * res < 0.70 or max_parts < 2:
        return None
    parts = _partition_by_splits(sz, _find_critical_splits(_structural_split_mask(sz, leg_blocked, safe_walls, res=res), perp_axis, res), perp_axis, lane_step, res)
    if not (2 <= len(parts) <= max_parts):
        return None
    base = _cached_stripes(sz, sz_cache, planner_args)
    non_e = [r for p in parts if (r := _cached_stripes(p, sz_cache, planner_args))["runs"]]
    return parts if _split_improves_subzone(base, non_e) else None


def _refine_subzones_perp(subzones: list, axis: int, planner_args: tuple, sz_cache: dict) -> list:
    refined, changed = [], False
    for idx, sz in enumerate(subzones):
        parts = _try_refine_subzone(sz, 1 - axis, 8 - len(refined) - (len(subzones) - idx - 1), planner_args, sz_cache)
        if parts is not None:
            refined.extend(parts)
            changed = True
        else:
            refined.append(sz)
    return refined if changed else []


def _reverse_runs(runs: list) -> list:
    return [tuple(reversed(run)) for run in reversed(runs)]


def _routed_jump_cells(safe_nav: np.ndarray, a_pt: tuple, b_pt: tuple) -> float:
    if _line_clear_on_mask(safe_nav, a_pt, b_pt):
        return math.hypot(b_pt[0] - a_pt[0], b_pt[1] - a_pt[1])
    chain = _route_on_mask(safe_nav, a_pt, b_pt)
    if len(chain) >= 2:
        return sum(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) for p0, p1 in zip(chain[:-1], chain[1:]))
    return math.hypot(b_pt[0] - a_pt[0], b_pt[1] - a_pt[1]) + 25.0


def _pick_next_subzone(rem: list, dmap, cur_rc: tuple, h: int, w: int) -> tuple:
    best_cost, best_choice = 1e12, None
    for idx, runs in enumerate(rem):
        for seq in (runs, _reverse_runs(runs)):
            cost = _endpoint_dist(dmap, h, w, seq[0][0], cur_rc)
            if cost < best_cost:
                best_cost, best_choice = cost, (idx, seq, cost)
    return best_choice


def _build_subzone_targets(rem: list, safe_nav: np.ndarray, h: int, w: int):
    pts = {
        (min(h - 1, max(0, int(round(pt[0])))), min(w - 1, max(0, int(round(pt[1])))))
        for rl in rem for pt in (rl[0][0], rl[-1][-1])
    }
    return {pt for pt in pts if safe_nav[pt]} or None


def _subzone_dmap(safe_nav: np.ndarray, cur_rc: tuple, roi: tuple, targets, res: float = 0.05):
    dmap = _dijkstra_dist_map(safe_nav, cur_rc, bound_box=roi, targets=targets, res=res)
    if targets and any(not math.isfinite(float(dmap[pt])) for pt in targets):
        return _dijkstra_dist_map(safe_nav, cur_rc, bound_box=None, targets=targets, res=res)
    return dmap


def _append_subzone_runs(all_runs: list, seq: list, dmap, safe_nav: np.ndarray, cur_rc: tuple, h: int, w: int) -> tuple:
    jump_add = run_add = 0.0
    for ri, run in enumerate(seq):
        a_pt, b_pt = run[0], run[-1]
        if all_runs:
            jump_add += _endpoint_dist(dmap, h, w, a_pt, cur_rc) if ri == 0 else _routed_jump_cells(safe_nav, all_runs[-1][-1], a_pt)
        run_add += _run_len_cells(run)
        all_runs.append(run)
        cur_rc = b_pt
    return cur_rc, run_add, jump_add


def _greedy_subzone_order(rem: list, safe_nav: np.ndarray, start_rc: tuple, roi: tuple, res: float) -> tuple:
    h, w = safe_nav.shape
    cur_rc, all_runs, jump_cells, run_cells = (float(start_rc[0]), float(start_rc[1])), [], 0.0, 0.0
    while rem:
        dmap = _subzone_dmap(safe_nav, cur_rc, roi, _build_subzone_targets(rem, safe_nav, h, w), res=res)
        idx, seq, _cost = _pick_next_subzone(rem, dmap, cur_rc, h, w)
        rem.pop(idx)
        cur_rc, r_add, j_add = _append_subzone_runs(all_runs, seq, dmap, safe_nav, cur_rc, h, w)
        run_cells += r_add
        jump_cells += j_add
    return all_runs, (run_cells + jump_cells) * res, jump_cells


def _hk_fill_pairs(d_pair: dict, ep_in: list, i: int, ri: int, dm: np.ndarray, h: int, w: int) -> None:
    ex_pt = ep_in[i][1 - ri]
    for j in range(len(ep_in)):
        if i == j:
            continue
        for rj in (0, 1):
            d_pair[(i, ri, j, rj)] = _endpoint_dist(dm, h, w, ep_in[j][rj], ex_pt)


def _hk_exit_costs(ep_in: list, safe_nav: np.ndarray, exit_rc, roi: tuple, targets, res: float, h: int, w: int) -> list:
    if exit_rc is None:
        return [[0.0, 0.0] for _ in ep_in]
    dm_ex = _subzone_dmap(safe_nav, exit_rc, roi, targets, res=res)
    return [[_endpoint_dist(dm_ex, h, w, ep[1 - rev], exit_rc) for rev in (0, 1)] for ep in ep_in]


def _hk_cached_dmap(dmap_cache: dict, safe_nav: np.ndarray, pt: tuple, roi: tuple, targets, res: float):
    key = (int(round(pt[0])), int(round(pt[1])))
    if key not in dmap_cache:
        dmap_cache[key] = _subzone_dmap(safe_nav, pt, roi, targets, res=res)
    return dmap_cache[key]


def _hk_sub_tables(run_lists: list, safe_nav: np.ndarray, start_rc: tuple, exit_rc, roi: tuple, res: float) -> tuple:
    h, w, m = safe_nav.shape[0], safe_nav.shape[1], len(run_lists)
    raw_targets = _build_subzone_targets(run_lists, safe_nav, h, w)
    d_st_map = _subzone_dmap(safe_nav, start_rc, roi, raw_targets, res=res)
    targets = {pt for pt in raw_targets if math.isfinite(float(d_st_map[pt]))} if raw_targets else None
    dmap_cache = {(int(round(start_rc[0])), int(round(start_rc[1]))): d_st_map}
    ep_in = [(rl[0][0], rl[-1][-1]) for rl in run_lists]
    d_start = [[_endpoint_dist(d_st_map, h, w, ep_in[i][rev], start_rc) for rev in (0, 1)] for i in range(m)]
    d_pair = {}
    for i in range(m):
        for ri in (0, 1):
            _hk_fill_pairs(d_pair, ep_in, i, ri, _hk_cached_dmap(dmap_cache, safe_nav, ep_in[i][1 - ri], roi, targets, res), h, w)
    return d_start, d_pair, _hk_exit_costs(ep_in, safe_nav, exit_rc, roi, targets, res, h, w)


def _hk_sub_relax(dp: list, par: list, mask: int, m: int, d_pair: dict) -> None:
    for i in range(m):
        if not (mask & (1 << i)):
            continue
        for ri in (0, 1):
            cur = dp[mask][i][ri]
            if cur >= 1e17:
                continue
            for j in range(m):
                if mask & (1 << j):
                    continue
                nm = mask | (1 << j)
                for rj in (0, 1):
                    nd = cur + d_pair[(i, ri, j, rj)]
                    if nd < dp[nm][j][rj]:
                        dp[nm][j][rj] = nd
                        par[nm][j][rj] = (i, ri)


def _hk_sub_reconstruct(par: list, full: int, best_i: int, best_r: int) -> list:
    seq_idx, mask, ci, cr = [], full, best_i, best_r
    while True:
        seq_idx.append((ci, cr))
        p = par[mask][ci][cr]
        if p is None:
            break
        mask ^= 1 << ci
        ci, cr = p
    seq_idx.reverse()
    return seq_idx


def _hk_collect_runs(run_lists: list, seq_idx: list, safe_nav: np.ndarray) -> tuple:
    all_runs, run_cells = [], 0.0
    for idx, rev in seq_idx:
        for run in (_reverse_runs(run_lists[idx]) if rev else list(run_lists[idx])):
            run_cells += _run_len_cells(run)
            all_runs.append(run)
    intra = sum(_routed_jump_cells(safe_nav, rl[ri][-1], rl[ri + 1][0]) for rl in run_lists for ri in range(len(rl) - 1))
    return all_runs, run_cells, intra


def _held_karp_subzone_order(run_lists: list, safe_nav: np.ndarray, start_rc: tuple, exit_rc, roi: tuple, res: float) -> tuple:
    m = len(run_lists)
    d_start, d_pair, d_exit = _hk_sub_tables(run_lists, safe_nav, start_rc, exit_rc, roi, res)
    size = 1 << m
    dp = [[[1e18, 1e18] for _ in range(m)] for _ in range(size)]
    par = [[[None, None] for _ in range(m)] for _ in range(size)]
    for i in range(m):
        dp[1 << i][i][0], dp[1 << i][i][1] = d_start[i][0], d_start[i][1]
    for mask in range(1, size):
        _hk_sub_relax(dp, par, mask, m, d_pair)
    full = size - 1
    best_i, best_r = min(((i, r) for i in range(m) for r in (0, 1)), key=lambda ir: dp[full][ir[0]][ir[1]] + 0.5 * d_exit[ir[0]][ir[1]])
    seq_idx = _hk_sub_reconstruct(par, full, best_i, best_r)
    all_runs, run_cells, intra = _hk_collect_runs(run_lists, seq_idx, safe_nav)
    # Exclude d_start[first] from jump_len to match whole-room & greedy ordering cost parity.
    first_i, first_r = seq_idx[0]
    tot_jump = max(0.0, dp[full][best_i][best_r] - d_start[first_i][first_r]) + intra
    return all_runs, (run_cells + tot_jump) * res, tot_jump


def _order_subzone_runs(run_lists: list, safe_nav: np.ndarray, start_rc: tuple, roi: tuple, res: float, exit_rc=None) -> tuple:
    rem = [rl for rl in run_lists if rl]
    if 2 <= len(rem) <= 8:
        return _held_karp_subzone_order(rem, safe_nav, start_rc, exit_rc, roi, res)
    return _greedy_subzone_order(rem, safe_nav, start_rc, roi, res)


def _evaluate_partition(subzones: list, stripe_cleanable, planner_args: tuple, sz_cache: dict, exit_rc=None):
    safe_nav, res, h = planner_args[0], planner_args[5], planner_args[8]
    non_empty = [r for sz in subzones if (r := _cached_stripes(sz, sz_cache, planner_args))["runs"]]
    if len(non_empty) < 2:
        return None
    rows, cols = np.where(stripe_cleanable)
    pad = cells_for_m(0.70, res, min_cells=14)
    roi = (max(0, int(rows.min()) - pad), min(h - 1, int(rows.max()) + pad), max(0, int(cols.min()) - pad), min(stripe_cleanable.shape[1] - 1, int(cols.max()) + pad))
    all_runs, total_dist_m, jump_cells = _order_subzone_runs([r["runs"] for r in non_empty], safe_nav, planner_args[4], roi, res, exit_rc=exit_rc)
    turns, div_turns = max(0, len(all_runs) - 1), count_diversion_turns(all_runs)
    return {
        "runs": all_runs, "pts": [p for run in all_runs for p in run], "num_runs": len(all_runs),
        "u_turns": turns, "diversion_turns": div_turns, "num_cells": sum(int(r.get("num_cells", 1)) for r in non_empty),
        "total_len": total_dist_m / max(1e-6, res), "jump_len": jump_cells, "covered_cells": _brush_covered_cells(stripe_cleanable, all_runs, res),
        "angle_deg": non_empty[0]["angle_deg"], "angles": non_empty[0].get("angles", 0.0),
        "subzone_count": len(non_empty), "_cost": total_dist_m + _TURN_WEIGHT * (turns + 0.35 * div_turns),
    }


def _select_best_partition(cands: list, whole_cand: dict, whole_cost: float) -> dict:
    max_cov = max(c["covered_cells"] for c in cands)
    viable = [c for c in cands if c["covered_cells"] >= 0.96 * max_cov]
    best = min(viable, key=lambda c: c["_cost"])
    if any(c is whole_cand for c in viable) and best is not whole_cand and whole_cost - best["_cost"] < 0.5:
        best = whole_cand
    out = dict(best)
    out.pop("_cost", None)
    return out


def plan_subdivided_stripes(
    stripe_cleanable: np.ndarray, safe_nav: np.ndarray, poly: list, lane_step: int, start_rc: tuple,
    res: float, ox: float, oy: float, h: int, leg_blocked: np.ndarray = None, safe_walls: np.ndarray = None, exit_rc: tuple = None,
) -> dict:
    """Subdivide a room into 1- or 2-level critical-line sweep zones minimizing turns and distance."""
    r_f = max(0.01, float(res))
    planner_args = (safe_nav, safe_walls, poly, lane_step, start_rc, r_f, ox, oy, h, leg_blocked)
    sz_cache = {}
    whole = _cached_stripes(stripe_cleanable, sz_cache, planner_args)
    if not whole["runs"] or int(np.count_nonzero(stripe_cleanable)) * r_f * r_f < 1.2:
        return {**whole, "subzone_count": 1}
    whole_cost = whole["total_len"] * r_f + _TURN_WEIGHT * (whole["u_turns"] + 0.35 * whole.get("diversion_turns", 0))
    whole_cand = {**whole, "subzone_count": 1, "_cost": whole_cost}
    cands, struct_mask = [whole_cand], _structural_split_mask(stripe_cleanable, leg_blocked, safe_walls, res=r_f)
    for axis in (0, 1):
        subzones = _partition_by_splits(stripe_cleanable, _find_critical_splits(struct_mask, axis, r_f), axis, lane_step, r_f)
        if not subzones:
            continue
        ev = _evaluate_partition(subzones, stripe_cleanable, planner_args, sz_cache, exit_rc=exit_rc)
        if ev is not None:
            cands.append(ev)
        refined = _refine_subzones_perp(subzones, axis, planner_args, sz_cache)
        if refined and (ev2 := _evaluate_partition(refined, stripe_cleanable, planner_args, sz_cache, exit_rc=exit_rc)) is not None:
            cands.append(ev2)
    return _select_best_partition(cands, whole_cand, whole_cost)
