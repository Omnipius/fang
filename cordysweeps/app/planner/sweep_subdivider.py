# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Automatic 2-level critical-line sweep-zone subdivision minimizing turns and distance."""

from collections import deque
import math

import numpy as np

from grid_ops import area_cells_for_m2, cells_for_m
from planner.cell_order import order_blocks_hk_multi, room_dmap_cache
from planner.grid_routing import _dijkstra_dist_map, _line_clear_on_mask, _route_on_mask
from planner.stripe_planner import _brush_covered_cells, _choose_min_turn_stripes, _endpoint_dist, count_diversion_turns
from planner.sweep_subdivider_helpers import (
    append_if_runs, bump_nbr_if_diff, enqueue_strip_nbr, finite_all_targets,
    hole_nbr_mark, inb_valid_splits, label_strip_seed, maybe_append_eval,
    merge_sliver_into, record_split_if_sc, refine_one_sz, split_score_ok,
    stamp_hole_if_enclosed, sz_jump_cost, try_pick_next_sz, try_pick_split_k,
)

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
        try_pick_split_k(chosen, k, min_sep, max_splits)
    return sorted(chosen)


def _on_sub_border(cr: int, cc: int, sh: int, sw: int) -> bool:
    return cr == 0 or cr == sh - 1 or cc == 0 or cc == sw - 1


def _hole_neighbor_step(cr: int, cc: int, sub_c: np.ndarray, sub_sc: np.ndarray, vis: np.ndarray, q: deque, sh: int, sw: int) -> bool:
    enclosed = not _on_sub_border(cr, cc, sh, sw)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        enclosed = hole_nbr_mark(sub_c, sub_sc, vis, q, cr + dr, cc + dc, sh, sw) and enclosed
    return enclosed


def _collect_enclosed_hole(sub_c: np.ndarray, sub_sc: np.ndarray, vis: np.ndarray, sr: int, sc: int, sh: int, sw: int) -> tuple:
    q, comp, enclosed = deque([(sr, sc)]), [], True
    vis[sr, sc] = True
    while q:
        cr, cc = q.popleft()
        comp.append((cr, cc))
        enclosed = _hole_neighbor_step(cr, cc, sub_c, sub_sc, vis, q, sh, sw) and enclosed
    return comp, enclosed


def _fill_enclosed_holes(out: np.ndarray, sub_c: np.ndarray, sub_sc: np.ndarray, r0: int, c0: int, max_hole: int):
    sh, sw = sub_c.shape
    vis, (cy, cx) = np.zeros_like(sub_c, dtype=bool), np.nonzero(sub_c)
    for sr, sc in zip(cy.tolist(), cx.tolist()):
        stamp_hole_if_enclosed(out, sub_c, sub_sc, vis, sr, sc, r0, c0, sh, sw, max_hole, _collect_enclosed_hole)


def _hole_cand_mask(stripe_cleanable: np.ndarray, leg_blocked, safe_walls):
    if leg_blocked is None or safe_walls is None:
        return None
    cand = leg_blocked & safe_walls & (~stripe_cleanable)
    return cand if np.any(cand) else None


def _structural_split_mask(stripe_cleanable: np.ndarray, leg_blocked: np.ndarray, safe_walls: np.ndarray, res: float = 0.05) -> np.ndarray:
    """Plug strictly enclosed interior leg-cutout holes inside stripe_cleanable (safe_walls should be zone-masked)."""
    cand = _hole_cand_mask(stripe_cleanable, leg_blocked, safe_walls)
    if cand is None:
        return stripe_cleanable
    rs, cs = np.nonzero(stripe_cleanable)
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
    return (1000.0 * dn + dw) if split_score_ok(dn, dw, w_cur, prev_w, min_dw) else None


def _step_critical_split(raw: list, prev_w: int, prev_n: int, line: np.ndarray, k: int, max_gap: int, min_dw: int) -> tuple:
    w_cur, n_cur = _slice_stats_1d(line, max_gap=max_gap)
    sc = _slice_split_score(prev_w, prev_n, w_cur, n_cur, min_dw)
    record_split_if_sc(raw, (sc, k) if sc is not None else None)
    return w_cur, n_cur


def _find_critical_splits(mask: np.ndarray, axis: int, res: float) -> list:
    """Detect horizontal (axis=0) or vertical (axis=1) critical cut lines in mask."""
    arr = mask if axis == 0 else mask.T
    active = np.nonzero(np.any(arr, axis=1))[0]
    if len(active) < 6:
        return []
    lo, hi = int(active[0]), int(active[-1])
    min_dw, min_sep, max_gap = max(cells_for_m(0.35, res, min_cells=4), 4), cells_for_m(0.35, res, min_cells=4), cells_for_m(0.04, res, min_cells=1)
    prev_w, prev_n = _slice_stats_1d(arr[lo], max_gap=max_gap)
    raw = []
    for k in range(lo + 1, hi + 1):
        prev_w, prev_n = _step_critical_split(raw, prev_w, prev_n, arr[k], k, max_gap, min_dw)
    span_m = (hi - lo + 1) * float(res)
    max_sp = max(4, min(10, int(round(span_m / 2.5))))
    return _dedup_splits(raw, min_sep=min_sep, max_splits=max_sp)


def _enqueue_strip_4(strip: np.ndarray, labels: np.ndarray, q: deque, lid: int, cr: int, cc: int, h: int, w: int) -> None:
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        enqueue_strip_nbr(strip, labels, q, lid, cr + dr, cc + dc, h, w)


def _collect_strip_comp(strip: np.ndarray, labels: np.ndarray, lid: int, r0: int, c0: int) -> list:
    h, w, q, pts = strip.shape[0], strip.shape[1], deque([(r0, c0)]), []
    labels[r0, c0] = lid
    while q:
        cr, cc = q.popleft()
        pts.append((cr, cc))
        _enqueue_strip_4(strip, labels, q, lid, cr, cc, h, w)
    return pts


def _assign_band_label(sub_lbl: np.ndarray, local_lbl: np.ndarray, idx: int, lid: int, a: int, axis: int, comps: dict) -> int:
    rs, cs = np.nonzero(local_lbl == idx)
    if len(rs) == 0:
        return lid
    lid += 1
    sub_lbl[rs, cs] = lid
    r_off, c_off = (a, 0) if axis == 0 else (0, a)
    comps[lid] = list(zip((rs + r_off).tolist(), (cs + c_off).tolist()))
    return lid


def _label_single_band(sub_mask: np.ndarray, sub_lbl: np.ndarray, lid: int, a: int, axis: int, comps: dict) -> int:
    from grid_components import label_components_4
    local_lbl, count = label_components_4(sub_mask)
    for idx in range(1, count + 1):
        lid = _assign_band_label(sub_lbl, local_lbl, idx, lid, a, axis, comps)
    return lid


def _band_slices(mask: np.ndarray, labels: np.ndarray, a: int, b: int, axis: int) -> tuple:
    if axis == 0:
        return mask[a:b, :], labels[a:b, :]
    return mask[:, a:b], labels[:, a:b]


def _label_sliced_bands(mask: np.ndarray, splits: list, axis: int) -> tuple:
    h, w = mask.shape
    dim = h if axis == 0 else w
    bounds = [0] + inb_valid_splits(splits, dim) + [dim]
    labels, comps, lid = np.zeros((h, w), dtype=np.int32), {}, 0
    for a, b in zip(bounds[:-1], bounds[1:]):
        sub_mask, sub_lbl = _band_slices(mask, labels, a, b, axis)
        lid = _label_single_band(sub_mask, sub_lbl, lid, a, axis, comps)
    return labels, comps


def _bump_pt_nbrs(labels: np.ndarray, counts: dict, r: int, c: int, self_id: int) -> None:
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        bump_nbr_if_diff(labels, counts, r + dr, c + dc, self_id)


def _best_neighbor_label(labels: np.ndarray, pts: list, self_id: int) -> int:
    counts = {}
    for r, c in pts:
        _bump_pt_nbrs(labels, counts, r, c, self_id)
    return max(counts, key=lambda key: counts[key]) if counts else 0


def _is_sliver_comp(pts: list, min_area_px: int, min_span_px: int) -> bool:
    if len(pts) < min_area_px:
        return True
    rs, cs = [p[0] for p in pts], [p[1] for p in pts]
    return min(max(rs) - min(rs) + 1, max(cs) - min(cs) + 1) < min_span_px


def _try_merge_lid(labels: np.ndarray, comps: dict, lid: int, min_area_px: int, min_span_px: int) -> bool:
    pts = comps[lid]
    if not _is_sliver_comp(pts, min_area_px, min_span_px):
        return False
    nb = _best_neighbor_label(labels, pts, lid)
    if nb == 0:
        return False
    merge_sliver_into(labels, comps, lid, nb, pts)
    return True


def _try_merge_one_sliver(labels: np.ndarray, comps: dict, min_area_px: int, min_span_px: int) -> bool:
    lids, i, merged = sorted(comps.keys(), key=lambda k: len(comps[k])), 0, False
    while i < len(lids) and not merged:
        merged, i = _try_merge_lid(labels, comps, lids[i], min_area_px, min_span_px), i + 1
    return merged


def _merge_slivers(labels: np.ndarray, comps: dict, min_area_px: int, min_span_px: int) -> dict:
    it, limit, merged = 0, len(comps) + 1, True
    while it < limit and merged:
        merged, it = _try_merge_one_sliver(labels, comps, min_area_px, min_span_px), it + 1
    return dict(filter(lambda kv: len(kv[1]) >= min_area_px, comps.items()))


def _mask_from_pts(shape: tuple, pts: list) -> np.ndarray:
    sz = np.zeros(shape, dtype=bool)
    sz[[p[0] for p in pts], [p[1] for p in pts]] = True
    return sz


def _partition_by_splits(mask: np.ndarray, splits: list, axis: int, lane_step: int, res: float) -> list:
    if not splits:
        return []
    labels, comps = _label_sliced_bands(mask, splits, axis)
    comps = _merge_slivers(labels, comps, area_cells_for_m2(0.20, res, min_cells=12), max(3, int(round(0.75 * lane_step))))
    area_m2 = float(np.count_nonzero(mask)) * float(res) * float(res)
    max_comps = max(8, min(16, int(round(area_m2 / 6.0)) + 6))
    if not (2 <= len(comps) <= max_comps):
        return []
    return [_mask_from_pts(mask.shape, pts) for pts in comps.values()]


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
    return parts if _split_improves_subzone(base, _collect_non_empty_subzones(parts, planner_args, sz_cache)) else None


def _try_refine_subzone(sz: np.ndarray, axis: int, max_parts: int, planner_args: tuple, sz_cache: dict):
    res, leg_blocked, safe_walls = planner_args[5], planner_args[9], planner_args[1]
    if int(np.count_nonzero(sz)) * res * res < 0.70 or max_parts < 2:
        return None
    sm_sz, base = _structural_split_mask(sz, leg_blocked, safe_walls, res=res), _cached_stripes(sz, sz_cache, planner_args)
    return _eval_axis_refinement(sz, sm_sz, base, 1 - axis, max_parts, planner_args, sz_cache) or _eval_axis_refinement(sz, sm_sz, base, axis, max_parts, planner_args, sz_cache)


def _refine_subzones_perp(subzones: list, axis: int, planner_args: tuple, sz_cache: dict) -> list:
    refined, changed, n_sz = [], False, len(subzones)
    for idx, sz in enumerate(subzones):
        changed = refine_one_sz(sz, idx, n_sz, axis, refined, planner_args, sz_cache, _try_refine_subzone) or changed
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
    best_state = [1e12, None]
    for idx, runs in enumerate(rem):
        try_pick_next_sz(best_state, idx, runs, dmap, h, w, cur_rc, _endpoint_dist, _reverse_runs)
    return best_state[1]


def _build_subzone_targets(rem: list, safe_nav: np.ndarray, h: int, w: int):
    pts = {(min(h - 1, max(0, int(round(pt[0])))), min(w - 1, max(0, int(round(pt[1]))))) for rl in rem for pt in (rl[0][0], rl[-1][-1])}
    return set(filter(safe_nav.__getitem__, pts)) or None


def _subzone_dmap(safe_nav: np.ndarray, cur_rc: tuple, roi: tuple, targets, res: float = 0.05):
    dmap = _dijkstra_dist_map(safe_nav, cur_rc, bound_box=roi, targets=targets, res=res)
    return dmap if finite_all_targets(dmap, targets) else _dijkstra_dist_map(safe_nav, cur_rc, bound_box=None, targets=targets, res=res)


def _append_subzone_runs(all_runs: list, seq: list, dmap, safe_nav: np.ndarray, cur_rc: tuple, h: int, w: int) -> tuple:
    jump_add = run_add = 0.0
    for ri, run in enumerate(seq):
        jump_add += sz_jump_cost(all_runs, ri, run[0], dmap, safe_nav, cur_rc, h, w, _endpoint_dist, _routed_jump_cells)
        run_add += _run_len_cells(run)
        all_runs.append(run)
        cur_rc = run[-1]
    return cur_rc, run_add, jump_add


def _greedy_subzone_order(rem: list, safe_nav: np.ndarray, start_rc: tuple, roi: tuple, res: float) -> tuple:
    h, w, cur_rc, all_runs, jump_cells, run_cells = safe_nav.shape[0], safe_nav.shape[1], (float(start_rc[0]), float(start_rc[1])), [], 0.0, 0.0
    while rem:
        dmap = _subzone_dmap(safe_nav, cur_rc, roi, _build_subzone_targets(rem, safe_nav, h, w), res=res)
        idx, seq, _cost = _pick_next_subzone(rem, dmap, cur_rc, h, w)
        rem.pop(idx)
        cur_rc, r_add, j_add = _append_subzone_runs(all_runs, seq, dmap, safe_nav, cur_rc, h, w)
        run_cells, jump_cells = run_cells + r_add, jump_cells + j_add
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
        append_if_runs(out, _cached_stripes(sz, sz_cache, planner_args))
    return out


def _roi_for_mask(stripe_cleanable: np.ndarray, res: float, h: int) -> tuple:
    rows, cols = np.nonzero(stripe_cleanable)
    pad = cells_for_m(0.70, res, min_cells=14)
    return (max(0, int(rows.min()) - pad), min(h - 1, int(rows.max()) + pad), max(0, int(cols.min()) - pad), min(stripe_cleanable.shape[1] - 1, int(cols.max()) + pad))


def _block_variants_of(r: dict) -> list:
    return r.get("variants") or [r["runs"], _reverse_runs(r["runs"])]


def _flatten_pts(all_runs: list) -> list:
    return [p for run in all_runs for p in run]


def _evaluate_partition(subzones: list, stripe_cleanable, planner_args: tuple, sz_cache: dict, exit_rc=None):
    safe_nav, res, h = planner_args[0], planner_args[5], planner_args[8]
    non_empty = _collect_non_empty_subzones(subzones, planner_args, sz_cache)
    if len(non_empty) < 2:
        return None
    bvs = [_block_variants_of(r) for r in non_empty]
    all_runs, total_dist_m, jump_cells, d_start, d_exit = order_blocks_hk_multi(bvs, safe_nav, planner_args[4], exit_rc, _roi_for_mask(stripe_cleanable, res, h), res)
    turns, div_turns = max(0, len(all_runs) - 1), count_diversion_turns(all_runs)
    return {
        "runs": all_runs, "block_variants": bvs, "pts": _flatten_pts(all_runs), "num_runs": len(all_runs),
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
    viable = list(filter(lambda c: c["covered_cells"] >= 0.96 * max_cov, cands))
    best = min(viable, key=lambda c: c["_cost"])
    out = dict(whole_cand if _whole_beats_best(viable, best, whole_cand, whole_cost) else best)
    out.pop("_cost", None)
    return out


def _eval_one_axis_partition(cands: list, axis: int, stripe_cleanable, struct_mask, planner_args, sz_cache, lane_step, r_f, exit_rc):
    subzones = _partition_by_splits(stripe_cleanable, _find_critical_splits(struct_mask, axis, r_f), axis, lane_step, r_f)
    if not subzones:
        return
    maybe_append_eval(cands, _evaluate_partition(subzones, stripe_cleanable, planner_args, sz_cache, exit_rc=exit_rc))
    refined = _refine_subzones_perp(subzones, axis, planner_args, sz_cache)
    maybe_append_eval(cands, _evaluate_partition(refined, stripe_cleanable, planner_args, sz_cache, exit_rc=exit_rc) if refined else None)


def _eval_axis_partitions(cands: list, stripe_cleanable, struct_mask, planner_args, sz_cache, lane_step, r_f, exit_rc):
    _eval_one_axis_partition(cands, 0, stripe_cleanable, struct_mask, planner_args, sz_cache, lane_step, r_f, exit_rc)
    _eval_one_axis_partition(cands, 1, stripe_cleanable, struct_mask, planner_args, sz_cache, lane_step, r_f, exit_rc)


def _small_room_result(whole: dict) -> dict:
    bvs = [whole.get("variants") or [whole["runs"]]] if whole["runs"] else []
    return {**whole, "subzone_count": 1, "block_variants": bvs}


def plan_subdivided_stripes(
    stripe_cleanable: np.ndarray, safe_nav: np.ndarray, poly: list, lane_step: int, start_rc: tuple,
    res: float, ox: float, oy: float, h: int, leg_blocked: np.ndarray = None, safe_walls: np.ndarray = None, exit_rc: tuple = None,
) -> dict:
    """Subdivide a room into 1- or 2-level critical-line sweep zones minimizing turns and deadhead."""
    r_f, sz_cache = max(0.01, float(res)), {}
    planner_args = (safe_nav, safe_walls, poly, lane_step, start_rc, r_f, ox, oy, h, leg_blocked, exit_rc)
    with room_dmap_cache():
        whole = _cached_stripes(stripe_cleanable, sz_cache, planner_args)
        if not whole["runs"] or int(np.count_nonzero(stripe_cleanable)) * r_f * r_f < 1.2:
            return _small_room_result(whole)
        whole_cand = _score_whole_candidate(whole, stripe_cleanable, planner_args, exit_rc)
        cands = [whole_cand]
        _eval_axis_partitions(cands, stripe_cleanable, _structural_split_mask(stripe_cleanable, leg_blocked, safe_walls, res=r_f), planner_args, sz_cache, lane_step, r_f, exit_rc)
        return _select_best_partition(cands, whole_cand, whole_cand["_cost"])
