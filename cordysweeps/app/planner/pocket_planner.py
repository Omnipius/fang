# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pocket/aisle sweep planning, segment stamping, and chair-leg-maze probe corridors."""

from collections import deque
import functools
import math

import numpy as np

from grid_ops import area_cells_for_m2, box_erosion, cells_for_m, disk_dilation
from planner.cell_order import order_blocks_hk_multi
from planner.grid_routing import (
    _dijkstra_dist_map,
    _distance_from_obstacles,
    _line_clear_on_mask,
    _route_on_mask,
)
from planner.pocket_helpers import (
    apply_drift_pick,
    build_corridor_grids,
    collect_leg_run_cands,
    collect_pair_targets,
    enqueue_4nbr_if_obs,
    enqueue_8nbr_if_open,
    eval_corridor_v0,
    eval_drift_v_cand,
    expand_probe_cluster,
    gather_angle_corridors,
    mask_small_obs_deep,
    maybe_add_pca_angles,
    pick_best_pair_for_run,
    pocket_comp_valid,
    probe_gain_worthy,
    stamp_cell_if_inb,
    stamp_corridor_step,
    step_subrun_group,
    subrun_geom_ok,
    trace_drift_step,
    try_add_leg_probe,
)
from planner.stripe_planner import _endpoint_dist, _extract_runs


def _stamp_disk_at(covered: np.ndarray, cr: int, cc: int, h: int, w: int, offsets: list):
    for dy, dx in offsets:
        stamp_cell_if_inb(covered, cr, cc, dy, dx, h, w)


@functools.lru_cache(maxsize=16)
def _cached_disk_mask(brush_r_q: int) -> tuple:
    brush_r = brush_r_q / 100.0
    ri, r2 = int(math.ceil(brush_r)), brush_r * brush_r + 1e-6
    yy, xx = np.ogrid[-ri : ri + 1, -ri : ri + 1]
    return ri, (xx * xx + yy * yy) <= r2


def _stamp_disk_slice(covered: np.ndarray, cr: int, cc: int, ri: int, disk: np.ndarray, h: int, w: int) -> None:
    r0, r1 = max(0, cr - ri), min(h, cr + ri + 1)
    c0, c1 = max(0, cc - ri), min(w, cc + ri + 1)
    if r0 < r1 and c0 < c1:
        covered[r0:r1, c0:c1] |= disk[r0 - cr + ri : r1 - cr + ri, c0 - cc + ri : c1 - cc + ri]


def _stamp_segment(covered: np.ndarray, p0: tuple, p1: tuple, brush_r: float = 2.5):
    h, w, (r0, c0, r1, c1) = covered.shape[0], covered.shape[1], (float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]))
    steps = max(2, int(math.ceil(math.hypot(r1 - r0, c1 - c0) * 2.0)))
    ri, disk = _cached_disk_mask(int(round(float(brush_r) * 100)))
    prev = None
    for k in range(steps + 1):
        t = k / float(steps)
        cur = (int(round(r0 + t * (r1 - r0))), int(round(c0 + t * (c1 - c0))))
        if cur != prev:
            _stamp_disk_slice(covered, cur[0], cur[1], ri, disk, h, w)
            prev = cur


def _enqueue_8nbrs(mask: np.ndarray, vis: np.ndarray, cr: int, cc: int, h: int, w: int, comp: list, q: deque):
    for dr, dc in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
        enqueue_8nbr_if_open(mask, vis, cr, cc, dr, dc, h, w, comp, q)


def _collect_8conn_comp(mask: np.ndarray, vis: np.ndarray, r0: int, c0: int) -> list:
    h, w, comp, q = mask.shape[0], mask.shape[1], [(r0, c0)], deque([(r0, c0)])
    vis[r0, c0] = True
    while q:
        cr, cc = q.popleft()
        _enqueue_8nbrs(mask, vis, cr, cc, h, w, comp, q)
    return comp


def _best_pocket_angle(comp: list, angles: list) -> float:
    cr_arr = np.array([p[0] for p in comp], dtype=float)
    cc_arr = np.array([p[1] for p in comp], dtype=float)
    dc_m, dr_m = cc_arr - float(np.mean(cc_arr)), cr_arr - float(np.mean(cr_arr))
    cand_angles = list(angles)
    maybe_add_pca_angles(cand_angles, float(np.dot(dc_m, dc_m)), float(np.dot(dr_m, dr_m)), float(np.dot(dc_m, dr_m)))
    return max(cand_angles, key=lambda th: float(np.ptp(cc_arr * math.cos(th) + cr_arr * math.sin(th))))


def _clamp_rc(ep: tuple, h: int, w: int) -> tuple:
    return (min(h - 1, max(0, int(round(ep[0])))), min(w - 1, max(0, int(round(ep[1])))))


def _polyline_len(pts: tuple) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:]))


def _stamp_polyline(covered: np.ndarray, pts: tuple, brush_r: float = 2.5):
    for a, b in zip(pts[:-1], pts[1:]):
        _stamp_segment(covered, a, b, brush_r=brush_r)


def _update_best_pair(best_state: list, idx: int, run, dmap, h: int, w: int, cur_rc: tuple) -> None:
    gd, idx_b, chosen = pick_best_pair_for_run(idx, run, dmap, h, w, cur_rc, _endpoint_dist)
    if gd < best_state[0]:
        best_state[0], best_state[1] = gd, (idx_b, chosen)


def _pick_closest_pair(rem: list, dmap, cur_rc: tuple, h: int, w: int) -> tuple:
    best_state = [1e12, None]
    for idx, run in enumerate(rem):
        _update_best_pair(best_state, idx, run, dmap, h, w, cur_rc)
    return best_state[1]


def _order_pairs_dijkstra(picked: list, nav_mask: np.ndarray, start_rc: tuple, roi: tuple, res: float = 0.05) -> list:
    h, w, rem = nav_mask.shape[0], nav_mask.shape[1], list(picked)
    ordered, cur_rc = [], (float(start_rc[0]), float(start_rc[1]))
    while rem:
        dmap = _dijkstra_dist_map(nav_mask, cur_rc, bound_box=roi, targets=collect_pair_targets(rem, nav_mask, h, w, _clamp_rc), res=res)
        idx, run = _pick_closest_pair(rem, dmap, cur_rc, h, w)
        rem.pop(idx)
        ordered.append(run)
        cur_rc = run[-1]
    return ordered


def _pocket_v_vals(v_min: float, v_max: float, step_c: float, res: float = 0.05) -> list:
    span = v_max - v_min
    if span <= max(0.22 / max(0.01, float(res)), 0.75 * step_c):
        return [0.5 * (v_min + v_max)]
    inset = min(0.05 / max(0.01, float(res)), 0.20 * step_c)
    va, vb = v_min + inset, v_max - inset
    if vb <= va + 1e-6:
        return [0.5 * (v_min + v_max)]
    n_l = max(2, int(math.ceil((vb - va) / step_c)) + 1)
    return [va + i * (vb - va) / float(n_l - 1) for i in range(n_l)]


def _bbox_slice(pts, shape: tuple, brush_r: float) -> tuple:
    pad = int(math.ceil(brush_r)) + 1
    rs, cs = [float(p[0]) for p in pts], [float(p[1]) for p in pts]
    r0 = max(0, min(shape[0], int(math.floor(min(rs))) - pad))
    r1 = max(r0, min(shape[0], int(math.ceil(max(rs))) + pad + 1))
    c0 = max(0, min(shape[1], int(math.floor(min(cs))) - pad))
    c1 = max(c0, min(shape[1], int(math.ceil(max(cs))) + pad + 1))
    return (r0, r1, c0, c1)


def _stamp_pocket_gain(p0: tuple, p1: tuple, comp_mask: np.ndarray, cov_extra: np.ndarray, min_gain: int, brush_r: float):
    r0, r1, c0, c1 = _bbox_slice((p0, p1), comp_mask.shape, brush_r)
    if r1 <= r0 or c1 <= c0:
        return None
    tmp = np.zeros((r1 - r0, c1 - c0), dtype=bool)
    _stamp_segment(tmp, (p0[0] - r0, p0[1] - c0), (p1[0] - r0, p1[1] - c0), brush_r=brush_r)
    if int(np.count_nonzero(tmp & comp_mask[r0:r1, c0:c1] & (~cov_extra[r0:r1, c0:c1]))) < min_gain:
        return None
    cov_extra[r0:r1, c0:c1] |= tmp
    return (p0, p1)


def _pocket_run_segment(rs_s, cc_s, comp_mask: np.ndarray, cov_extra: np.ndarray, min_gain: int, brush_r: float = 2.5, min_seg_cells: float = 2.5):
    hits = np.nonzero(comp_mask[rs_s, cc_s] & (~cov_extra[rs_s, cc_s]))[0]
    if len(hits) < 2:
        return None
    pad = max(2, int(round(brush_r * 0.8)))
    i0, i1 = max(0, int(hits[0]) - pad), min(len(rs_s) - 1, int(hits[-1]) + pad)
    p0, p1 = (float(rs_s[i0]), float(cc_s[i0])), (float(rs_s[i1]), float(cc_s[i1]))
    if i1 - i0 < 2 or math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < min_seg_cells:
        return None
    return _stamp_pocket_gain(p0, p1, comp_mask, cov_extra, min_gain, brush_r)


def _pocket_sweeps_for_comp(comp: list, pocket_nav: np.ndarray, comp_mask: np.ndarray, cov_extra: np.ndarray, angles: list, step_c: float, res: float = 0.05) -> list:
    r_f = max(0.01, float(res))
    brush_r, min_run = 0.125 / r_f, max(2, cells_for_m(0.12, r_f))
    cr_arr, cc_arr = np.array([p[0] for p in comp], dtype=float), np.array([p[1] for p in comp], dtype=float)
    best_th = _best_pocket_angle(comp, angles)
    ux, uy = math.cos(best_th), math.sin(best_th)
    vx, vy = -uy, ux
    v_proj, u_proj = cc_arr * vx + cr_arr * vy, cc_arr * ux + cr_arr * uy
    v_vals = _pocket_v_vals(float(v_proj.min()), float(v_proj.max()), step_c, res=r_f)
    u_s = np.arange(int(math.floor(float(u_proj.min()))) - min_run, int(math.ceil(float(u_proj.max()))) + min_run + 1, 1.0)
    min_gain = min(area_cells_for_m2(0.015, r_f, min_cells=6), max(area_cells_for_m2(0.0075, r_f, min_cells=3), len(comp) // 2))
    picked = []
    for v0 in v_vals:
        eval_corridor_v0(v0, u_s, ux, uy, vx, vy, pocket_nav, comp_mask, cov_extra, min_run, min_gain, brush_r, r_f, picked, _extract_runs, _pocket_run_segment)
    return picked


def _pocket_corridor_fallback(comp_mask: np.ndarray, cov_extra: np.ndarray, safe_nav: np.ndarray, res: float = 0.05) -> list:
    r_f = max(0.01, float(res))
    comp_rem = comp_mask & (~cov_extra)
    if int(np.count_nonzero(comp_rem)) < area_cells_for_m2(0.03, r_f, min_cells=12):
        return []
    rr_r, cc_r = np.nonzero(comp_rem)
    pts_rem = list(zip(rr_r.tolist(), cc_r.tolist()))
    p_a = max(pts_rem, key=lambda p: (p[0] - pts_rem[0][0]) ** 2 + (p[1] - pts_rem[0][1]) ** 2)
    p_b = max(pts_rem, key=lambda p: (p[0] - p_a[0]) ** 2 + (p[1] - p_a[1]) ** 2)
    if math.hypot(p_b[0] - p_a[0], p_b[1] - p_a[1]) < max(3.0, 0.15 / r_f):
        return []
    picked, brush_r, min_gain, min_step = [], 0.125 / r_f, area_cells_for_m2(0.015, r_f, min_cells=6), max(2.0, 0.10 / r_f)
    chain = _route_on_mask(safe_nav, p_a, p_b)
    for s0, s1 in zip(chain[:-1], chain[1:]):
        stamp_corridor_step(picked, s0, s1, comp_mask, cov_extra, brush_r, min_gain, min_step, _stamp_segment)
    return picked


def _roi_for_pairs(picked: list, start_rc: tuple, h: int, w: int, pad: int = 14) -> tuple:
    pr = [pt[0] for pair in picked for pt in pair] + [float(start_rc[0])]
    pc = [pt[1] for pair in picked for pt in pair] + [float(start_rc[1])]
    return (
        max(0, int(math.floor(min(pr))) - pad),
        min(h - 1, int(math.ceil(max(pr))) + pad),
        max(0, int(math.floor(min(pc))) - pad),
        min(w - 1, int(math.ceil(max(pc))) + pad),
    )


def _comp_mask_from_pts(comp: list, shape: tuple) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    rs, cs = zip(*comp)
    mask[list(rs), list(cs)] = True
    return mask


def _plan_comp_sweeps(vis, r0: int, c0: int, rem_uncov, pocket_nav, safe_nav, cov_extra, angles, step_c: float, min_comp: int, picked: list, res: float) -> None:
    comp = pocket_comp_valid(vis, r0, c0, rem_uncov, min_comp, _collect_8conn_comp)
    if comp is None:
        return
    comp_mask = _comp_mask_from_pts(comp, rem_uncov.shape)
    picked.extend(_pocket_sweeps_for_comp(comp, pocket_nav, comp_mask, cov_extra, angles, step_c, res=res))
    picked.extend(_pocket_corridor_fallback(comp_mask, cov_extra, safe_nav, res=res))


def _plan_pocket_stripes(
    rem_uncov: np.ndarray, pocket_nav: np.ndarray, safe_nav: np.ndarray,
    angles: list, lane_step: int, start_rc: tuple, res: float = 0.05,
) -> list:
    """Add PCA/orthogonal & curved-corridor sweeps for >=0.06 m^2 pockets and between-furniture aisles."""
    min_comp = area_cells_for_m2(0.06, res, min_cells=12)
    if int(np.count_nonzero(rem_uncov)) < min_comp or not angles:
        return []
    vis, cov_extra, picked, step_c = np.zeros_like(rem_uncov, dtype=bool), np.zeros_like(rem_uncov, dtype=bool), [], max(4.0, float(lane_step))
    ry, rx = np.nonzero(rem_uncov)
    for r0, c0 in zip(ry.tolist(), rx.tolist()):
        _plan_comp_sweeps(vis, r0, c0, rem_uncov, pocket_nav, safe_nav, cov_extra, angles, step_c, min_comp, picked, res)
    if not picked:
        return []
    roi = _roi_for_pairs(picked, start_rc, *rem_uncov.shape, pad=cells_for_m(0.70, res, min_cells=14))
    return _order_pairs_dijkstra(picked, safe_nav, start_rc, roi, res=res)


def _group_uncovered_subruns(unc_idx, max_gap: int) -> list:
    if len(unc_idx) == 0:
        return []
    groups, state = [], [int(unc_idx[0]), int(unc_idx[0])]
    for raw_v in unc_idx[1:]:
        step_subrun_group(groups, state, int(raw_v), max_gap)
    groups.append((state[0], state[1]))
    return groups


def _eval_leg_subrun(rr_seg, cc_seg, i0_raw, i1_raw, uncovered, leg_dist, min_unc, min_leg_d, pad_cells: int = 2):
    rr_raw, cc_raw = rr_seg[i0_raw : i1_raw + 1], cc_seg[i0_raw : i1_raw + 1]
    raw_unc = int(np.count_nonzero(uncovered[rr_raw, cc_raw]))
    if raw_unc < min_unc or (raw_unc / float(max(1, len(rr_raw)))) < 0.30:
        return None
    i0, i1 = max(0, i0_raw - pad_cells), min(len(rr_seg) - 1, i1_raw + pad_cells)
    rr_sub, cc_sub = rr_seg[i0 : i1 + 1], cc_seg[i0 : i1 + 1]
    if not subrun_geom_ok(i0, i1, rr_sub, cc_sub, leg_dist, min_unc, min_leg_d):
        return None
    p0, p1 = (float(rr_sub[0]), float(cc_sub[0])), (float(rr_sub[-1]), float(cc_sub[-1]))
    straight = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    if straight < min_unc:
        return None
    score = raw_unc * (1.0 + 0.30 * min(6.0, float(np.mean(leg_dist[rr_sub, cc_sub])))) + 0.35 * len(rr_sub)
    return {"score": score, "p0": p0, "p1": p1, "rr": rr_sub, "cc": cc_sub, "straight": straight}


def _update_best_drift(best_state: list, vv: int, ui: int, vi0: int, ts_g, ld_g) -> None:
    sc, cand_v = eval_drift_v_cand(vv, ui, vi0, ts_g, ld_g)
    if sc > best_state[0]:
        best_state[0], best_state[1] = sc, cand_v


def _step_drift_v(ts_g, ld_g, ui: int, cur_v: int, vi0: int, v_lo: int, v_hi: int) -> int:
    best_state = [-1.0, -1]
    for vv in range(max(v_lo, cur_v - 1), min(v_hi, cur_v + 1) + 1):
        _update_best_drift(best_state, vv, ui, vi0, ts_g, ld_g)
    return best_state[1]


def _trace_drift_line(ts_g, ld_g, rs_g, cs_g, vi0: int, max_drift: int) -> tuple:
    nv, n_u = ts_g.shape
    v_lo, v_hi = max(0, vi0 - max_drift), min(nv - 1, vi0 + max_drift)
    cur_v, line, r_tr, c_tr = vi0, np.zeros(n_u, dtype=bool), np.zeros(n_u, dtype=int), np.zeros(n_u, dtype=int)
    for ui in range(n_u):
        nv_pick = trace_drift_step(ui, line, ts_g, ld_g, cur_v, vi0, v_lo, v_hi, _step_drift_v)
        cur_v = apply_drift_pick(ui, nv_pick, line, r_tr, c_tr, rs_g, cs_g, cur_v)
    return line, r_tr, c_tr


def _resolve_probe_polyline(safe_leg: np.ndarray, cand: dict):
    if _line_clear_on_mask(safe_leg, cand["p0"], cand["p1"]):
        return (cand["p0"], cand["p1"])
    chain = _route_on_mask(safe_leg, cand["p0"], cand["p1"])
    if len(chain) < 2 or _polyline_len(chain) > 1.12 * cand["straight"] + 2.0:
        return None
    return tuple((float(p[0]), float(p[1])) for p in chain)


def _score_leg_corridors(target_space: np.ndarray, uncovered: np.ndarray, leg_dist: np.ndarray, th: float, res: float = 0.05) -> list:
    if not np.any(target_space):
        return []
    r_f = max(0.01, float(res))
    min_run, min_unc, min_leg_d = max(3, cells_for_m(0.20, r_f)), max(2, cells_for_m(0.15, r_f)), max(2.2, 0.165 / r_f)
    max_gap, pad_cells, max_drift = cells_for_m(0.10, r_f, min_cells=2), cells_for_m(0.06, r_f, min_cells=1), cells_for_m(0.08, r_f, min_cells=2)
    ts_g, ld_g, rs_g, cs_g, n_v = build_corridor_grids(target_space, leg_dist, th)
    cands = []
    for vi0 in range(n_v):
        _score_leg_vi0(cands, ts_g, ld_g, rs_g, cs_g, vi0, max_drift, min_run, uncovered, leg_dist, max_gap, min_unc, min_leg_d, pad_cells)
    return cands


def _score_leg_vi0(cands: list, ts_g, ld_g, rs_g, cs_g, vi0: int, max_drift: int, min_run: int, uncovered, leg_dist, max_gap: int, min_unc: int, min_leg_d: float, pad_cells: int) -> None:
    line, r_tr, c_tr = _trace_drift_line(ts_g, ld_g, rs_g, cs_g, vi0, max_drift)
    for a, b in _extract_runs(line, min_cells=min_run):
        collect_leg_run_cands(cands, r_tr, c_tr, a, b, uncovered, leg_dist, max_gap, min_unc, min_leg_d, pad_cells, _group_uncovered_subruns, _eval_leg_subrun)


def _pick_leg_probes(cands: list, safe_leg: np.ndarray, uncovered: np.ndarray, covered: np.ndarray, r_f: float) -> list:
    cands.sort(key=lambda c: c["score"], reverse=True)
    uncov_m2 = float(np.count_nonzero(uncovered)) * r_f * r_f
    max_probes = max(10, min(28, int(round(uncov_m2 / 2.5)) + 8))
    cur_covered, picked, min_gain, i = covered.copy(), [], cells_for_m(0.24, r_f, min_cells=5), 0
    while i < len(cands) and len(picked) < max_probes:
        try_add_leg_probe(cands[i], picked, cur_covered, safe_leg, uncovered, min_gain, r_f, _resolve_probe_polyline, _stamp_polyline)
        i += 1
    return picked


def _plan_leg_maze_probes(safe_leg: np.ndarray, z_mask: np.ndarray, legs_occ: np.ndarray, covered: np.ndarray, angles: list, start_rc: tuple, res: float = 0.05) -> list:
    """Find clear centerline corridors through dense chair-leg grids reaching uncovered pockets."""
    r_f = max(0.01, float(res))
    if int(np.count_nonzero(legs_occ & z_mask)) < area_cells_for_m2(0.02, r_f, min_cells=8):
        return []
    roi = _zone_pad_roi(z_mask, safe_leg.shape, cells_for_m(0.70, r_f, min_cells=14))
    leg_dist = _distance_from_obstacles(legs_occ, bound_box=roi, max_dist=0.55 / r_f)
    uncovered = safe_leg & z_mask & (leg_dist <= 0.35 / r_f) & (~covered)
    if int(np.count_nonzero(uncovered)) < area_cells_for_m2(0.025, r_f, min_cells=10):
        return []
    cands = gather_angle_corridors(angles, safe_leg & z_mask & (leg_dist < 0.50 / r_f), uncovered, leg_dist, r_f, _score_leg_corridors)
    picked = _pick_leg_probes(cands, safe_leg, uncovered, covered, r_f) if cands else []
    return _order_pairs_dijkstra(picked, safe_leg, start_rc, roi, res=r_f) if picked else []


def _zone_pad_roi(z_mask: np.ndarray, shape: tuple, pad: int) -> tuple:
    h, w = shape
    zr, zc = np.nonzero(z_mask)
    return (max(0, int(zr.min()) - pad), min(h - 1, int(zr.max()) + pad), max(0, int(zc.min()) - pad), min(w - 1, int(zc.max()) + pad))


def _cluster_probe_indices(kept: list, res: float, radius_m: float = 1.10) -> list:
    clusters, used = [], [False] * len(kept)
    for i in range(len(kept)):
        _append_probe_cluster(clusters, i, kept, used, res, radius_m)
    return clusters


def _append_probe_cluster(clusters: list, i: int, kept: list, used: list, res: float, radius_m: float) -> None:
    if not used[i]:
        clusters.append(expand_probe_cluster(i, kept, used, res, radius_m))


def _keep_high_value_probes(raw_probes: list, safe_leg: np.ndarray, z_mask: np.ndarray, covered: np.ndarray, res: float) -> list:
    br, cur_cov, kept = 0.140 / res, covered.copy(), []
    for pr in raw_probes:
        _maybe_keep_probe(kept, cur_cov, pr, safe_leg, z_mask, br, res)
    return kept


def _maybe_keep_probe(kept: list, cur_cov: np.ndarray, pr: tuple, safe_leg, z_mask, br: float, res: float) -> None:
    r0, r1, c0, c1 = _bbox_slice(pr, cur_cov.shape, br)
    if r1 <= r0 or c1 <= c0:
        return
    tmp = np.zeros((r1 - r0, c1 - c0), dtype=bool)
    _stamp_polyline(tmp, [(p[0] - r0, p[1] - c0) for p in pr], brush_r=br)
    gain_m2 = int(np.count_nonzero(tmp & safe_leg[r0:r1, c0:c1] & z_mask[r0:r1, c0:c1] & (~cur_cov[r0:r1, c0:c1]))) * res * res
    plen_m = _polyline_len(pr) * res
    if probe_gain_worthy(gain_m2, plen_m):
        cur_cov[r0:r1, c0:c1] |= tmp
        kept.append((pr, gain_m2, plen_m))


def _order_probe_cluster(cl_runs: list, safe_leg, start_rc: tuple, roi: tuple, r_f: float) -> list:
    if len(cl_runs) <= 8:
        return order_blocks_hk_multi([[[p], [tuple(reversed(p))]] for p in cl_runs], safe_leg, start_rc, None, roi, r_f)[0]
    return _order_pairs_dijkstra(cl_runs, safe_leg, start_rc, roi, res=r_f)


def _probe_cluster_worthy(kept: list, cl: list) -> bool:
    return sum(kept[k][1] for k in cl) >= 0.16 or max(kept[k][2] for k in cl) >= 0.48


def filter_and_cluster_leg_probes(
    raw_probes: list, safe_leg: np.ndarray, z_mask: np.ndarray, covered: np.ndarray, start_rc: tuple, res: float = 0.05
) -> list:
    """Filter micro-sliver leg probes by uncovered area and group survivors into spatial clusters."""
    r_f = max(0.01, float(res))
    kept = _keep_high_value_probes(raw_probes, safe_leg, z_mask, covered, r_f) if raw_probes else []
    if not kept:
        return []
    roi = _zone_pad_roi(z_mask, covered.shape, cells_for_m(0.70, r_f, min_cells=14))
    out = []
    for cl in _cluster_probe_indices(kept, r_f):
        _append_worthy_cluster(out, kept, cl, safe_leg, start_rc, roi, r_f)
    return out


def _append_worthy_cluster(out: list, kept: list, cl: list, safe_leg, start_rc: tuple, roi: tuple, r_f: float) -> None:
    if _probe_cluster_worthy(kept, cl):
        out.append(_order_probe_cluster([kept[k][0] for k in cl], safe_leg, start_rc, roi, r_f))


def _enqueue_ext_nbrs(ec_obs: np.ndarray, ext_obs: np.ndarray, q: deque, cr: int, cc: int, sh: int, sw: int):
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        enqueue_4nbr_if_obs(ec_obs, ext_obs, q, cr, cc, dr, dc, sh, sw)


def _flood_ext_obs(ec_obs: np.ndarray) -> np.ndarray:
    sh, sw = ec_obs.shape
    ext_obs = np.zeros_like(ec_obs, dtype=bool)
    border = (np.arange(sh)[:, None] == 0) | (np.arange(sh)[:, None] == sh - 1) | (np.arange(sw)[None, :] == 0) | (np.arange(sw)[None, :] == sw - 1)
    by, bx = np.nonzero(ec_obs & border)
    if len(by) == 0:
        return ext_obs
    q = deque(zip(by.tolist(), bx.tolist()))
    ext_obs[by, bx] = True
    while q:
        cr, cc = q.popleft()
        _enqueue_ext_nbrs(ec_obs, ext_obs, q, cr, cc, sh, sw)
    return ext_obs


def compute_pocket_nav(
    perimeter_pass: bool,
    edge_cleanable: np.ndarray,
    cleanable: np.ndarray,
    lane_spacing_m: float,
    res: float,
    inset_frac: float = 0.76,
    small_obs: np.ndarray = None,
) -> np.ndarray:
    """Build pocket-sweep mask inset from edging perimeter, excluding deep leg-cluster interiors."""
    if not (perimeter_pass and np.any(edge_cleanable)):
        return cleanable
    inset = max(1, int(round(inset_frac * lane_spacing_m / res)) - 1)
    r0, r1, c0, c1 = _edge_bbox(edge_cleanable, inset + 2)
    ec_obs = ~edge_cleanable[r0:r1, c0:c1]
    ext_obs = _flood_ext_obs(ec_obs)
    deep_int = box_erosion(ec_obs & (~ext_obs), cells_for_m(0.20, res, min_cells=2))
    mask_small_obs_deep(deep_int, small_obs, r0, r1, c0, c1, res, disk_dilation, cells_for_m)
    out = np.zeros_like(cleanable, dtype=bool)
    out[r0:r1, c0:c1] = cleanable[r0:r1, c0:c1] & box_erosion(~ext_obs, inset) & (~deep_int)
    return out


def _edge_bbox(edge_cleanable: np.ndarray, pad: int) -> tuple:
    h, w = edge_cleanable.shape
    er, ec = np.nonzero(edge_cleanable)
    return max(0, int(er.min()) - pad), min(h, int(er.max()) + pad + 1), max(0, int(ec.min()) - pad), min(w, int(ec.max()) + pad + 1)
