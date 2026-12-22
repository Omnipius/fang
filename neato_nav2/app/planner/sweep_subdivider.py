# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Automatic critical-line sweep-zone subdivision minimizing turns and distance."""

from collections import deque
import math

import numpy as np

from grid_ops import area_cells_for_m2, cells_for_m
from planner.grid_routing import _dijkstra_dist_map
from planner.stripe_planner import _brush_covered_cells, _choose_min_turn_stripes, _endpoint_dist


def _slice_stats_1d(line: np.ndarray, max_gap: int = 2) -> tuple:
    idx = np.where(line)[0]
    if len(idx) == 0:
        return 0, 0
    gaps = np.diff(idx)
    n_iv = 1 + int(np.count_nonzero(gaps > max_gap + 1))
    return int(len(idx)), n_iv


def _dedup_splits(raw_cands: list, min_sep: int, max_splits: int = 3) -> list:
    raw_cands.sort(key=lambda item: item[0], reverse=True)
    chosen = []
    for _score, k in raw_cands:
        if all(abs(k - ck) >= min_sep for ck in chosen):
            chosen.append(k)
            if len(chosen) >= max_splits:
                break
    return sorted(chosen)


def _find_critical_splits(mask: np.ndarray, axis: int, res: float) -> list:
    """Detect horizontal (axis=0) or vertical (axis=1) critical cut lines in mask."""
    arr = mask if axis == 0 else mask.T
    active = np.where(np.any(arr, axis=1))[0]
    if len(active) < 6:
        return []
    lo, hi = int(active[0]), int(active[-1])
    min_dw = max(cells_for_m(0.45, res, min_cells=4), 4)
    min_sep = cells_for_m(0.35, res, min_cells=4)
    max_gap = cells_for_m(0.04, res, min_cells=1)
    prev_w, prev_n = _slice_stats_1d(arr[lo], max_gap=max_gap)
    raw = []
    for k in range(lo + 1, hi + 1):
        w_cur, n_cur = _slice_stats_1d(arr[k], max_gap=max_gap)
        if w_cur > 0 and prev_w > 0:
            dw = abs(w_cur - prev_w)
            dn = abs(n_cur - prev_n)
            w_thresh = max(min_dw, int(round(0.30 * max(w_cur, prev_w))))
            if dn > 0 or dw >= w_thresh:
                raw.append((1000.0 * dn + dw, k))
        prev_w, prev_n = w_cur, n_cur
    return _dedup_splits(raw, min_sep=min_sep, max_splits=3)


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
    labels = np.zeros((h, w), dtype=np.int32)
    comps = {}
    lid = 0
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
    if not counts:
        return 0
    return max(counts, key=lambda key: counts[key])


def _is_sliver_comp(pts: list, min_area_px: int, min_span_px: int) -> bool:
    if len(pts) < min_area_px:
        return True
    rs = [p[0] for p in pts]
    cs = [p[1] for p in pts]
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
    min_area_px = area_cells_for_m2(0.35, res, min_cells=16)
    min_span_px = max(4, int(lane_step))
    comps = _merge_slivers(labels, comps, min_area_px, min_span_px)
    if not (2 <= len(comps) <= 6):
        return []
    subzones = []
    for pts in comps.values():
        sz = np.zeros_like(mask, dtype=bool)
        rs = [p[0] for p in pts]
        cs = [p[1] for p in pts]
        sz[rs, cs] = True
        subzones.append(sz)
    return subzones


def _reverse_runs(runs: list) -> list:
    return [(b, a) for a, b in reversed(runs)]


def _pick_next_subzone(rem: list, dmap, cur_rc: tuple, h: int, w: int) -> tuple:
    best_cost = 1e12
    best_choice = None
    for idx, runs in enumerate(rem):
        for seq in (runs, _reverse_runs(runs)):
            ep = seq[0][0]
            cost = _endpoint_dist(dmap, h, w, ep, cur_rc)
            if cost < best_cost:
                best_cost = cost
                best_choice = (idx, seq, cost)
    return best_choice


def _build_subzone_targets(rem: list, safe_nav: np.ndarray, h: int, w: int):
    pts = {
        (min(h - 1, max(0, int(round(pt[0])))), min(w - 1, max(0, int(round(pt[1])))))
        for rl in rem for pt in (rl[0][0], rl[-1][1])
    }
    return {pt for pt in pts if safe_nav[pt]} or None


def _subzone_dmap(safe_nav: np.ndarray, cur_rc: tuple, roi: tuple, targets):
    dmap = _dijkstra_dist_map(safe_nav, cur_rc, bound_box=roi, targets=targets)
    if targets and any(not math.isfinite(float(dmap[pt])) for pt in targets):
        dmap = _dijkstra_dist_map(safe_nav, cur_rc, bound_box=None, targets=targets)
    return dmap


def _append_subzone_runs(all_runs: list, seq: list, dmap, cur_rc: tuple, h: int, w: int) -> tuple:
    jump_add = 0.0
    run_add = 0.0
    for ri, (a_pt, b_pt) in enumerate(seq):
        if all_runs:
            if ri == 0:
                jump_add += _endpoint_dist(dmap, h, w, a_pt, cur_rc)
            else:
                jump_add += math.hypot(a_pt[0] - all_runs[-1][1][0], a_pt[1] - all_runs[-1][1][1])
        run_add += math.hypot(b_pt[0] - a_pt[0], b_pt[1] - a_pt[1])
        all_runs.append((a_pt, b_pt))
        cur_rc = b_pt
    return cur_rc, run_add, jump_add


def _order_subzone_runs(run_lists: list, safe_nav: np.ndarray, start_rc: tuple, roi: tuple, res: float) -> tuple:
    h, w = safe_nav.shape
    rem = [rl for rl in run_lists if rl]
    cur_rc = (float(start_rc[0]), float(start_rc[1]))
    all_runs = []
    jump_cells = 0.0
    run_cells = 0.0
    while rem:
        targets = _build_subzone_targets(rem, safe_nav, h, w)
        dmap = _subzone_dmap(safe_nav, cur_rc, roi, targets)
        idx, seq, _cost = _pick_next_subzone(rem, dmap, cur_rc, h, w)
        rem.pop(idx)
        cur_rc, r_add, j_add = _append_subzone_runs(all_runs, seq, dmap, cur_rc, h, w)
        run_cells += r_add
        jump_cells += j_add
    return all_runs, (run_cells + jump_cells) * res, jump_cells


def _evaluate_partition(subzones: list, stripe_cleanable, safe_nav, poly, lane_step, start_rc, res, ox, oy, h, leg_blocked):
    sub_res = [
        _choose_min_turn_stripes(sz, safe_nav, poly, lane_step, start_rc, res, ox, oy, h, leg_blocked=leg_blocked)
        for sz in subzones
    ]
    non_empty = [r for r in sub_res if r["runs"]]
    if len(non_empty) < 2:
        return None
    run_lists = [r["runs"] for r in non_empty]
    rows, cols = np.where(stripe_cleanable)
    pad = cells_for_m(0.70, res, min_cells=14)
    roi = (
        max(0, int(rows.min()) - pad), min(h - 1, int(rows.max()) + pad),
        max(0, int(cols.min()) - pad), min(stripe_cleanable.shape[1] - 1, int(cols.max()) + pad),
    )
    all_runs, total_dist_m, jump_cells = _order_subzone_runs(run_lists, safe_nav, start_rc, roi, res)
    turns = max(0, len(all_runs) - 1)
    cov = _brush_covered_cells(stripe_cleanable, all_runs, res)
    return {
        "runs": all_runs,
        "pts": [p for pair in all_runs for p in pair],
        "num_runs": len(all_runs),
        "u_turns": turns,
        "num_cells": sum(int(r.get("num_cells", 1)) for r in non_empty),
        "total_len": total_dist_m / max(1e-6, res),
        "jump_len": jump_cells,
        "covered_cells": cov,
        "angle_deg": non_empty[0]["angle_deg"],
        "angles": non_empty[0].get("angles", 0.0),
        "subzone_count": len(non_empty),
        "_cost": total_dist_m + 1.8 * turns,
    }


def _select_best_partition(cands: list, whole_cand: dict, whole_cost: float) -> dict:
    max_cov = max(c["covered_cells"] for c in cands)
    viable = [c for c in cands if c["covered_cells"] >= 0.96 * max_cov]
    best = min(viable, key=lambda c: c["_cost"])
    if any(c is whole_cand for c in viable) and best is not whole_cand and whole_cost - best["_cost"] < 1.5:
        best = whole_cand
    out = dict(best)
    out.pop("_cost", None)
    return out


def plan_subdivided_stripes(
    stripe_cleanable: np.ndarray,
    safe_nav: np.ndarray,
    poly: list,
    lane_step: int,
    start_rc: tuple,
    res: float,
    ox: float,
    oy: float,
    h: int,
    leg_blocked: np.ndarray = None,
) -> dict:
    """Subdivide a room into critical-line sweep zones when it cuts turns and distance cleanly."""
    r_f = max(0.01, float(res))
    whole = _choose_min_turn_stripes(stripe_cleanable, safe_nav, poly, lane_step, start_rc, r_f, ox, oy, h, leg_blocked=leg_blocked)
    if not whole["runs"] or int(np.count_nonzero(stripe_cleanable)) * r_f * r_f < 1.2:
        return {**whole, "subzone_count": 1}
    whole_cost = whole["total_len"] * r_f + 1.8 * whole["u_turns"]
    whole_cand = {**whole, "subzone_count": 1, "_cost": whole_cost}
    cands = [whole_cand]
    for axis in (0, 1):
        splits = _find_critical_splits(stripe_cleanable, axis, r_f)
        subzones = _partition_by_splits(stripe_cleanable, splits, axis, lane_step, r_f)
        if subzones:
            ev = _evaluate_partition(subzones, stripe_cleanable, safe_nav, poly, lane_step, start_rc, r_f, ox, oy, h, leg_blocked)
            if ev is not None:
                cands.append(ev)
    return _select_best_partition(cands, whole_cand, whole_cost)
