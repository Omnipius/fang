# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Automatic 2-level critical-line sweep-zone subdivision minimizing turns and distance."""

from collections import deque
import math

import numpy as np

from grid_ops import area_cells_for_m2, cells_for_m
from planner.cell_order import order_blocks_hk_multi
from planner.grid_routing import _dijkstra_dist_map, _line_clear_on_mask, _route_on_mask
from planner.stripe_planner import _brush_covered_cells, _choose_min_turn_stripes, _endpoint_dist, count_diversion_turns

_TURN_WEIGHT = 1.3
_DIV_WEIGHT = 0.12


def _run_len_cells(run) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(run[:-1], run[1:]))


def _slice_stats_1d(line: np.ndarray, max_gap: int = 2) -> tuple:
    idx = np.nonzero(line)[0]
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


def _visit_hole_nbr(nr: int, nc: int, sub_c: np.ndarray, sub_sc: np.ndarray, vis: np.ndarray, q: deque, sh: int, sw: int) -> bool:
    if not (0 <= nr < sh and 0 <= nc < sw):
        return False
    if sub_c[nr, nc]:
        if not vis[nr, nc]:
            vis[nr, nc] = True
            q.append((nr, nc))
        return True
    return bool(sub_sc[nr, nc])


def _hole_neighbor_step(cr: int, cc: int, sub_c: np.ndarray, sub_sc: np.ndarray, vis: np.ndarray, q: deque, sh: int, sw: int) -> bool:
    enclosed = not (cr == 0 or cr == sh - 1 or cc == 0 or cc == sw - 1)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        enclosed = _visit_hole_nbr(cr + dr, cc + dc, sub_c, sub_sc, vis, q, sh, sw) and enclosed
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


def _fill_enclosed_holes(out: np.ndarray, sub_c: np.ndarray, sub_sc: np.ndarray, r0: int, c0: int, max_hole: int):
    sh, sw = sub_c.shape
    vis = np.zeros_like(sub_c, dtype=bool)
    cy, cx = np.nonzero(sub_c)
    for sr, sc in zip(cy.tolist(), cx.tolist()):
        if vis[sr, sc]:
            continue
        comp, enclosed = _collect_enclosed_hole(sub_c, sub_sc, vis, sr, sc, sh, sw)
        if enclosed and len(comp) <= max_hole:
            for pr, pc in comp:
                out[r0 + pr, c0 + pc] = True


def _structural_split_mask(stripe_cleanable: np.ndarray, leg_blocked: np.ndarray, safe_walls: np.ndarray, res: float = 0.05) -> np.ndarray:
    """Plug strictly enclosed interior leg-cutout holes inside stripe_cleanable (safe_walls should be zone-masked)."""
    cand = (leg_blocked & safe_walls & (~stripe_cleanable)) if (leg_blocked is not None and safe_walls is not None) else None
    rs, cs = np.nonzero(stripe_cleanable) if (cand is not None and np.any(cand)) else ((), ())
    if len(rs) == 0:
        return stripe_cleanable
    r0, r1, c0, c1 = int(rs.min()), int(rs.max()) + 1, int(cs.min()), int(cs.max()) + 1
    out = stripe_cleanable.copy()
    _fill_enclosed_holes(out, cand[r0:r1, c0:c1], stripe_cleanable[r0:r1, c0:c1], r0, c0, area_cells_for_m2(0.35, res, min_cells=16))
    return out


def _slice_split_score(prev_w: int, prev_n: int, w_cur: int, n_cur: int, min_dw: int):
    if not (w_cur > 0 and prev_w > 0):
        return None
    dw, dn = abs(w_cur - prev_w), abs(n_cur - prev_n)
    return (1000.0 * dn + dw) if (dn > 0 or dw >= max(min_dw, int(round(0.30 * max(w_cur, prev_w))))) else None


def _find_critical_splits(mask: np.ndarray, axis: int, res: float) -> list:
    """Detect horizontal (axis=0) or vertical (axis=1) critical cut lines in mask."""
    arr = mask if axis == 0 else mask.T
    active = np.nonzero(np.any(arr, axis=1))[0]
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
        sc = _slice_split_score(prev_w, prev_n, w_cur, n_cur, min_dw)
        if sc is not None:
            raw.append((sc, k))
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
    rs, cs = np.nonzero(sub_mask)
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


def _bump_neighbor_label(labels: np.ndarray, counts: dict, nr: int, nc: int, self_id: int):
    if 0 <= nr < labels.shape[0] and 0 <= nc < labels.shape[1]:
        nl = int(labels[nr, nc])
        if nl > 0 and nl != self_id:
            counts[nl] = counts.get(nl, 0) + 1


def _best_neighbor_label(labels: np.ndarray, pts: list, self_id: int) -> int:
    counts = {}
    for r, c in pts:
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            _bump_neighbor_label(labels, counts, r + dr, c + dc, self_id)
    return max(counts, key=lambda key: counts[key]) if counts else 0


def _is_sliver_comp(pts: list, min_area_px: int, min_span_px: int) -> bool:
    if len(pts) < min_area_px:
        return True
    rs, cs = [p[0] for p in pts], [p[1] for p in pts]
    return min(max(rs) - min(rs) + 1, max(cs) - min(cs) + 1) < min_span_px


def _try_merge_one_sliver(labels: np.ndarray, comps: dict, min_area_px: int, min_span_px: int) -> bool:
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
        return True
    return False


def _merge_slivers(labels: np.ndarray, comps: dict, min_area_px: int, min_span_px: int) -> dict:
    for _ in range(len(comps) + 1):
        if not _try_merge_one_sliver(labels, comps, min_area_px, min_span_px):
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
    base_eff = base["u_turns"] + _DIV_WEIGHT * base.get("diversion_turns", 0)
    parts_eff = sum(r["u_turns"] + _DIV_WEIGHT * r.get("diversion_turns", 0) for r in non_e) + len(non_e) - 1
    return parts_eff < base_eff and sum(r["covered_cells"] for r in non_e) >= 0.96 * base["covered_cells"]


def _cached_stripes(sz: np.ndarray, sz_cache: dict, planner_args: tuple) -> dict:
    rs, cs = np.nonzero(sz)
    if len(rs) == 0:
        return {"runs": [], "variants": [], "u_turns": 0, "diversion_turns": 0, "covered_cells": 0}
    r0, r1, c0, c1 = int(rs.min()), int(rs.max()) + 1, int(cs.min()), int(cs.max()) + 1
    key = (r0, r1, c0, c1, sz[r0:r1, c0:c1].tobytes())
    if key not in sz_cache:
        safe_nav, safe_walls, poly, lane_step, start_rc, res, ox, oy, h, leg_blocked, exit_rc = planner_args
        sz_cache[key] = _choose_min_turn_stripes(sz, safe_nav, poly, lane_step, start_rc, res, ox, oy, h, leg_blocked=leg_blocked, safe_walls=safe_walls, exit_rc=exit_rc)
    return sz_cache[key]


def _eval_axis_refinement(sz: np.ndarray, sm_sz: np.ndarray, base: dict, try_axis: int, max_parts: int, planner_args: tuple, sz_cache: dict):
    res, lane_step = planner_args[5], planner_args[3]
    parts = _partition_by_splits(sz, _find_critical_splits(sm_sz, try_axis, res), try_axis, lane_step, res)
    if not (2 <= len(parts) <= max_parts):
        return None
    non_e = _collect_non_empty_subzones(parts, planner_args, sz_cache)
    return parts if _split_improves_subzone(base, non_e) else None


def _try_refine_subzone(sz: np.ndarray, axis: int, max_parts: int, planner_args: tuple, sz_cache: dict):
    res, leg_blocked, safe_walls = planner_args[5], planner_args[9], planner_args[1]
    if int(np.count_nonzero(sz)) * res * res < 0.70 or max_parts < 2:
        return None
    sm_sz = _structural_split_mask(sz, leg_blocked, safe_walls, res=res)
    base = _cached_stripes(sz, sz_cache, planner_args)
    for try_axis in (1 - axis, axis):
        res_p = _eval_axis_refinement(sz, sm_sz, base, try_axis, max_parts, planner_args, sz_cache)
        if res_p is not None:
            return res_p
    return None


def _refine_subzones_perp(subzones: list, axis: int, planner_args: tuple, sz_cache: dict) -> list:
    refined, changed = [], False
    for idx, sz in enumerate(subzones):
        parts = _try_refine_subzone(sz, axis, 8 - len(refined) - (len(subzones) - idx - 1), planner_args, sz_cache)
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


def _held_karp_subzone_order(run_lists: list, safe_nav: np.ndarray, start_rc: tuple, exit_rc, roi: tuple, res: float) -> tuple:
    bvs = [[rl, _reverse_runs(rl)] for rl in run_lists]
    all_runs, total_dist_m, tot_jump, _ds, _de = order_blocks_hk_multi(bvs, safe_nav, start_rc, exit_rc, roi, res)
    return all_runs, total_dist_m, tot_jump


def _partition_cost(total_dist_m: float, jump_cells: float, d_start_cells: float, d_exit_cells: float, turns: int, div_turns: int, subzone_count: int, res: float) -> float:
    deadhead_m = max(0.0, jump_cells * res - turns * 0.25) + (d_start_cells + d_exit_cells) * res
    return total_dist_m + 3.0 * deadhead_m + _TURN_WEIGHT * (turns + _DIV_WEIGHT * div_turns) + 0.4 * max(0, subzone_count - 1)


def _collect_non_empty_subzones(subzones: list, planner_args: tuple, sz_cache: dict) -> list:
    out = []
    for sz in subzones:
        r = _cached_stripes(sz, sz_cache, planner_args)
        if r["runs"]:
            out.append(r)
    return out


def _evaluate_partition(subzones: list, stripe_cleanable, planner_args: tuple, sz_cache: dict, exit_rc=None):
    safe_nav, res, h = planner_args[0], planner_args[5], planner_args[8]
    non_empty = _collect_non_empty_subzones(subzones, planner_args, sz_cache)
    if len(non_empty) < 2:
        return None
    rows, cols = np.nonzero(stripe_cleanable)
    pad = cells_for_m(0.70, res, min_cells=14)
    roi = (max(0, int(rows.min()) - pad), min(h - 1, int(rows.max()) + pad), max(0, int(cols.min()) - pad), min(stripe_cleanable.shape[1] - 1, int(cols.max()) + pad))
    bvs = [r.get("variants") or [r["runs"], _reverse_runs(r["runs"])] for r in non_empty]
    all_runs, total_dist_m, jump_cells, d_start, d_exit = order_blocks_hk_multi(bvs, safe_nav, planner_args[4], exit_rc, roi, res)
    turns, div_turns = max(0, len(all_runs) - 1), count_diversion_turns(all_runs)
    return {
        "runs": all_runs, "block_variants": bvs, "pts": [p for run in all_runs for p in run], "num_runs": len(all_runs),
        "u_turns": turns, "diversion_turns": div_turns, "num_cells": sum(int(r.get("num_cells", 1)) for r in non_empty),
        "total_len": total_dist_m / max(1e-6, res), "jump_len": jump_cells, "covered_cells": _brush_covered_cells(stripe_cleanable, all_runs, res),
        "angle_deg": non_empty[0]["angle_deg"], "angles": non_empty[0].get("angles", 0.0),
        "subzone_count": len(non_empty), "_cost": _partition_cost(total_dist_m, jump_cells, d_start, d_exit, turns, div_turns, len(non_empty), res),
    }


def _score_whole_candidate(whole: dict, stripe_cleanable, planner_args: tuple, exit_rc):
    safe_nav, res, h = planner_args[0], planner_args[5], planner_args[8]
    rows, cols = np.nonzero(stripe_cleanable)
    pad = cells_for_m(0.70, res, min_cells=14)
    roi = (max(0, int(rows.min()) - pad), min(h - 1, int(rows.max()) + pad), max(0, int(cols.min()) - pad), min(stripe_cleanable.shape[1] - 1, int(cols.max()) + pad))
    bvs = [whole.get("variants") or [whole["runs"], _reverse_runs(whole["runs"])]]
    all_runs, total_dist_m, jump_cells, d_start, d_exit = order_blocks_hk_multi(bvs, safe_nav, planner_args[4], exit_rc, roi, res)
    turns, div_turns = max(0, len(all_runs) - 1), count_diversion_turns(all_runs)
    return {
        **whole, "runs": all_runs, "block_variants": bvs, "pts": [p for run in all_runs for p in run],
        "num_runs": len(all_runs), "u_turns": turns, "diversion_turns": div_turns,
        "total_len": total_dist_m / max(1e-6, res), "jump_len": jump_cells,
        "covered_cells": _brush_covered_cells(stripe_cleanable, all_runs, res),
        "subzone_count": 1, "_cost": _partition_cost(total_dist_m, jump_cells, d_start, d_exit, turns, div_turns, 1, res),
    }


def _whole_beats_best(viable: list, best: dict, whole_cand: dict, whole_cost: float) -> bool:
    return best is not whole_cand and whole_cost - best["_cost"] < 0.5 and any(c is whole_cand for c in viable)


def _select_best_partition(cands: list, whole_cand: dict, whole_cost: float) -> dict:
    max_cov = max(c["covered_cells"] for c in cands)
    viable = [c for c in cands if c["covered_cells"] >= 0.96 * max_cov]
    best = min(viable, key=lambda c: c["_cost"])
    if _whole_beats_best(viable, best, whole_cand, whole_cost):
        best = whole_cand
    out = dict(best)
    out.pop("_cost", None)
    return out


def _eval_axis_partitions(cands: list, stripe_cleanable, struct_mask, planner_args, sz_cache, lane_step, r_f, exit_rc):
    for axis in (0, 1):
        subzones = _partition_by_splits(stripe_cleanable, _find_critical_splits(struct_mask, axis, r_f), axis, lane_step, r_f)
        if not subzones:
            continue
        if (ev := _evaluate_partition(subzones, stripe_cleanable, planner_args, sz_cache, exit_rc=exit_rc)) is not None:
            cands.append(ev)
        refined = _refine_subzones_perp(subzones, axis, planner_args, sz_cache)
        if refined and (ev2 := _evaluate_partition(refined, stripe_cleanable, planner_args, sz_cache, exit_rc=exit_rc)) is not None:
            cands.append(ev2)


def plan_subdivided_stripes(
    stripe_cleanable: np.ndarray, safe_nav: np.ndarray, poly: list, lane_step: int, start_rc: tuple,
    res: float, ox: float, oy: float, h: int, leg_blocked: np.ndarray = None, safe_walls: np.ndarray = None, exit_rc: tuple = None,
) -> dict:
    """Subdivide a room into 1- or 2-level critical-line sweep zones minimizing turns and deadhead."""
    r_f, sz_cache = max(0.01, float(res)), {}
    planner_args = (safe_nav, safe_walls, poly, lane_step, start_rc, r_f, ox, oy, h, leg_blocked, exit_rc)
    whole = _cached_stripes(stripe_cleanable, sz_cache, planner_args)
    if not whole["runs"] or int(np.count_nonzero(stripe_cleanable)) * r_f * r_f < 1.2:
        return {**whole, "subzone_count": 1, "block_variants": ([whole.get("variants") or [whole["runs"]]] if whole["runs"] else [])}
    whole_cand = _score_whole_candidate(whole, stripe_cleanable, planner_args, exit_rc)
    cands = [whole_cand]
    _eval_axis_partitions(cands, stripe_cleanable, _structural_split_mask(stripe_cleanable, leg_blocked, safe_walls, res=r_f), planner_args, sz_cache, lane_step, r_f, exit_rc)
    return _select_best_partition(cands, whole_cand, whole_cand["_cost"])
