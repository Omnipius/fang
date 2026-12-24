# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pocket/aisle sweep planning, segment stamping, and chair-leg-maze probe corridors."""

from collections import deque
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
from planner.stripe_planner import _endpoint_dist, _extract_runs


def _stamp_disk_at(covered: np.ndarray, cr: int, cc: int, h: int, w: int, offsets: list):
    for dy, dx in offsets:
        rr, cc2 = cr + dy, cc + dx
        if 0 <= rr < h and 0 <= cc2 < w:
            covered[rr, cc2] = True


def _stamp_segment(covered: np.ndarray, p0: tuple, p1: tuple, brush_r: float = 2.5):
    h, w, (r0, c0, r1, c1) = covered.shape[0], covered.shape[1], (float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]))
    steps = max(2, int(math.ceil(math.hypot(r1 - r0, c1 - c0) * 2.0)))
    ri, r2 = int(math.ceil(brush_r)), brush_r * brush_r + 1e-6
    offsets = [(dy, dx) for dy in range(-ri, ri + 1) for dx in range(-ri, ri + 1) if dx * dx + dy * dy <= r2]
    for k in range(steps + 1):
        t = k / float(steps)
        _stamp_disk_at(covered, int(round(r0 + t * (r1 - r0))), int(round(c0 + t * (c1 - c0))), h, w, offsets)


def _enqueue_8nbrs(mask: np.ndarray, vis: np.ndarray, cr: int, cc: int, h: int, w: int, comp: list, q: deque):
    for dr, dc in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
        nr, nc = cr + dr, cc + dc
        if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and not vis[nr, nc]:
            vis[nr, nc] = True
            comp.append((nr, nc))
            q.append((nr, nc))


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
    cov_xx, cov_yy, cov_xy = float(np.dot(dc_m, dc_m)), float(np.dot(dr_m, dr_m)), float(np.dot(dc_m, dr_m))
    cand_angles = list(angles)
    trace = cov_xx + cov_yy
    if trace > 1e-3:
        disc = math.sqrt(max(0.0, (cov_xx - cov_yy) ** 2 + 4.0 * cov_xy * cov_xy))
        lam1, lam2 = 0.5 * (trace + disc), 0.5 * (trace - disc)
        if lam1 >= 2.5 * max(1e-6, lam2):
            th_pca = 0.5 * math.atan2(2.0 * cov_xy, cov_xx - cov_yy)
            cand_angles.extend([th_pca, th_pca + 0.5 * math.pi])
    return max(cand_angles, key=lambda th: float(np.ptp(cc_arr * math.cos(th) + cr_arr * math.sin(th))))


def _clamp_rc(ep: tuple, h: int, w: int) -> tuple:
    return (min(h - 1, max(0, int(round(ep[0])))), min(w - 1, max(0, int(round(ep[1])))))


def _polyline_len(pts: tuple) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:]))


def _stamp_polyline(covered: np.ndarray, pts: tuple, brush_r: float = 2.5):
    for a, b in zip(pts[:-1], pts[1:]):
        _stamp_segment(covered, a, b, brush_r=brush_r)


def _pick_closest_pair(rem: list, dmap, cur_rc: tuple, h: int, w: int) -> tuple:
    best, best_d = None, 1e12
    for idx, run in enumerate(rem):
        for rev in (False, True):
            gd = _endpoint_dist(dmap, h, w, run[-1] if rev else run[0], cur_rc)
            if gd < best_d:
                best_d, best = gd, (idx, tuple(reversed(run)) if rev else run)
    return best


def _order_pairs_dijkstra(picked: list, nav_mask: np.ndarray, start_rc: tuple, roi: tuple, res: float = 0.05) -> list:
    h, w = nav_mask.shape
    rem = list(picked)
    ordered, cur_rc = [], (float(start_rc[0]), float(start_rc[1]))
    while rem:
        targets = {pt for run in rem for ep in (run[0], run[-1]) if nav_mask[(pt := _clamp_rc(ep, h, w))]}
        dmap = _dijkstra_dist_map(nav_mask, cur_rc, bound_box=roi, targets=targets or None, res=res)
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


def _pocket_run_segment(rs_s, cc_s, comp_mask: np.ndarray, cov_extra: np.ndarray, min_gain: int, brush_r: float = 2.5, min_seg_cells: float = 2.5):
    hits = np.nonzero(comp_mask[rs_s, cc_s] & (~cov_extra[rs_s, cc_s]))[0]
    if len(hits) < 2:
        return None
    pad = max(2, int(round(brush_r * 0.8)))
    i0, i1 = max(0, int(hits[0]) - pad), min(len(rs_s) - 1, int(hits[-1]) + pad)
    p0, p1 = (float(rs_s[i0]), float(cc_s[i0])), (float(rs_s[i1]), float(cc_s[i1]))
    if i1 - i0 < 2 or math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < min_seg_cells:
        return None
    tmp = np.zeros_like(comp_mask, dtype=bool)
    _stamp_segment(tmp, p0, p1, brush_r=brush_r)
    if int(np.count_nonzero(tmp & comp_mask & (~cov_extra))) < min_gain:
        return None
    cov_extra |= tmp
    return (p0, p1)


def _pocket_sweeps_for_comp(comp: list, pocket_nav: np.ndarray, comp_mask: np.ndarray, cov_extra: np.ndarray, angles: list, step_c: float, res: float = 0.05) -> list:
    h, w = pocket_nav.shape
    r_f = max(0.01, float(res))
    brush_r = 0.125 / r_f
    min_run = max(2, cells_for_m(0.12, r_f))
    cr_arr = np.array([p[0] for p in comp], dtype=float)
    cc_arr = np.array([p[1] for p in comp], dtype=float)
    best_th = _best_pocket_angle(comp, angles)
    ux, uy = math.cos(best_th), math.sin(best_th)
    vx, vy = -uy, ux
    v_proj, u_proj = cc_arr * vx + cr_arr * vy, cc_arr * ux + cr_arr * uy
    v_vals = _pocket_v_vals(float(v_proj.min()), float(v_proj.max()), step_c, res=r_f)
    u_s = np.arange(int(math.floor(float(u_proj.min()))) - min_run, int(math.ceil(float(u_proj.max()))) + min_run + 1, 1.0)
    min_gain = min(area_cells_for_m2(0.015, r_f, min_cells=6), max(area_cells_for_m2(0.0075, r_f, min_cells=3), len(comp) // 2))
    picked = []
    for v0 in v_vals:
        cs, rs = np.rint(u_s * ux + v0 * vx).astype(int), np.rint(u_s * uy + v0 * vy).astype(int)
        inb = (rs >= 0) & (rs < h) & (cs >= 0) & (cs < w)
        line = np.zeros(len(u_s), dtype=bool)
        line[inb] = pocket_nav[rs[inb], cs[inb]]
        for a, b in _extract_runs(line, min_cells=min_run):
            seg = _pocket_run_segment(rs[a : b + 1], cs[a : b + 1], comp_mask, cov_extra, min_gain, brush_r=brush_r, min_seg_cells=max(2.5, 0.125 / r_f))
            if seg is not None:
                picked.append(seg)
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
    picked = []
    brush_r = 0.125 / r_f
    min_gain = area_cells_for_m2(0.015, r_f, min_cells=6)
    chain = _route_on_mask(safe_nav, p_a, p_b)
    for s0, s1 in zip(chain[:-1], chain[1:]):
        if math.hypot(s1[0] - s0[0], s1[1] - s0[1]) < max(2.0, 0.10 / r_f):
            continue
        tmp = np.zeros_like(comp_mask, dtype=bool)
        _stamp_segment(tmp, s0, s1, brush_r=brush_r)
        if int(np.count_nonzero(tmp & comp_mask & (~cov_extra))) >= min_gain:
            cov_extra |= tmp
            picked.append(((float(s0[0]), float(s0[1])), (float(s1[0]), float(s1[1]))))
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
        if vis[r0, c0] or len(comp := _collect_8conn_comp(rem_uncov, vis, r0, c0)) < min_comp:
            continue
        comp_mask = _comp_mask_from_pts(comp, rem_uncov.shape)
        picked.extend(_pocket_sweeps_for_comp(comp, pocket_nav, comp_mask, cov_extra, angles, step_c, res=res))
        picked.extend(_pocket_corridor_fallback(comp_mask, cov_extra, safe_nav, res=res))
    if not picked:
        return []
    roi = _roi_for_pairs(picked, start_rc, *rem_uncov.shape, pad=cells_for_m(0.70, res, min_cells=14))
    return _order_pairs_dijkstra(picked, safe_nav, start_rc, roi, res=res)


def _group_uncovered_subruns(unc_idx, max_gap: int) -> list:
    if len(unc_idx) == 0:
        return []
    groups = []
    s = int(unc_idx[0])
    p = s
    for raw_v in unc_idx[1:]:
        v = int(raw_v)
        if v - p <= max_gap + 1:
            p = v
        else:
            groups.append((s, p))
            s = p = v
    groups.append((s, p))
    return groups


def _eval_leg_subrun(rr_seg, cc_seg, i0_raw, i1_raw, uncovered, leg_dist, min_unc, min_leg_d, pad_cells: int = 2):
    rr_raw, cc_raw = rr_seg[i0_raw : i1_raw + 1], cc_seg[i0_raw : i1_raw + 1]
    raw_unc = int(np.count_nonzero(uncovered[rr_raw, cc_raw]))
    if raw_unc < min_unc or (raw_unc / float(max(1, len(rr_raw)))) < 0.30:
        return None
    i0, i1 = max(0, i0_raw - pad_cells), min(len(rr_seg) - 1, i1_raw + pad_cells)
    rr_sub, cc_sub = rr_seg[i0 : i1 + 1], cc_seg[i0 : i1 + 1]
    if i1 - i0 < min_unc or float(np.min(leg_dist[rr_sub, cc_sub])) < min_leg_d:
        return None
    p0, p1 = (float(rr_sub[0]), float(cc_sub[0])), (float(rr_sub[-1]), float(cc_sub[-1]))
    straight = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    if straight < min_unc:
        return None
    score = raw_unc * (1.0 + 0.30 * min(6.0, float(np.mean(leg_dist[rr_sub, cc_sub])))) + 0.35 * len(rr_sub)
    return {"score": score, "p0": p0, "p1": p1, "rr": rr_sub, "cc": cc_sub, "straight": straight}


def _step_drift_v(ts_g, ld_g, ui: int, cur_v: int, vi0: int, v_lo: int, v_hi: int) -> int:
    best_v, best_sc = -1, -1.0
    for vv in range(max(v_lo, cur_v - 1), min(v_hi, cur_v + 1) + 1):
        if ts_g[vv, ui]:
            sc = float(ld_g[vv, ui]) - 0.08 * abs(vv - vi0)
            if sc > best_sc:
                best_sc, best_v = sc, vv
    return best_v


def _trace_drift_line(ts_g, ld_g, rs_g, cs_g, vi0: int, max_drift: int) -> tuple:
    nv, n_u = ts_g.shape
    v_lo, v_hi = max(0, vi0 - max_drift), min(nv - 1, vi0 + max_drift)
    cur_v = vi0
    line = np.zeros(n_u, dtype=bool)
    r_tr = np.zeros(n_u, dtype=int)
    c_tr = np.zeros(n_u, dtype=int)
    for ui in range(n_u):
        nv_pick = _step_drift_v(ts_g, ld_g, ui, cur_v, vi0, v_lo, v_hi) if (ui > 0 and line[ui - 1]) else (vi0 if ts_g[vi0, ui] else -1)
        if nv_pick >= 0:
            cur_v = nv_pick
            line[ui] = True
            r_tr[ui], c_tr[ui] = int(rs_g[cur_v, ui]), int(cs_g[cur_v, ui])
    return line, r_tr, c_tr


def _resolve_probe_polyline(safe_leg: np.ndarray, cand: dict):
    if _line_clear_on_mask(safe_leg, cand["p0"], cand["p1"]):
        return (cand["p0"], cand["p1"])
    chain = _route_on_mask(safe_leg, cand["p0"], cand["p1"])
    if len(chain) < 2 or _polyline_len(chain) > 1.12 * cand["straight"] + 2.0:
        return None
    return tuple((float(p[0]), float(p[1])) for p in chain)


def _score_leg_corridors(target_space: np.ndarray, uncovered: np.ndarray, leg_dist: np.ndarray, th: float, res: float = 0.05) -> list:
    h, w = target_space.shape
    rows, cols = np.nonzero(target_space)
    if len(rows) == 0:
        return []
    r_f = max(0.01, float(res))
    min_run = max(3, cells_for_m(0.20, r_f))
    min_unc = max(2, cells_for_m(0.15, r_f))
    min_leg_d = max(2.2, 0.165 / r_f)
    max_gap = cells_for_m(0.10, r_f, min_cells=2)
    pad_cells = cells_for_m(0.06, r_f, min_cells=1)
    max_drift = cells_for_m(0.08, r_f, min_cells=2)
    ux, uy = math.cos(th), math.sin(th)
    vx, vy = -uy, ux
    u_proj, v_proj = cols * ux + rows * uy, cols * vx + rows * vy
    u_s = np.arange(int(math.floor(float(u_proj.min()))), int(math.ceil(float(u_proj.max()))) + 1, 1.0)
    v_s = np.arange(int(math.floor(float(v_proj.min()))), int(math.ceil(float(v_proj.max()))) + 1, 1.0)
    cs_g = np.rint(u_s[None, :] * ux + v_s[:, None] * vx).astype(int)
    rs_g = np.rint(u_s[None, :] * uy + v_s[:, None] * vy).astype(int)
    inb_g = (rs_g >= 0) & (rs_g < h) & (cs_g >= 0) & (cs_g < w)
    ts_g = np.zeros_like(inb_g, dtype=bool)
    ts_g[inb_g] = target_space[rs_g[inb_g], cs_g[inb_g]]
    ld_g = np.zeros(inb_g.shape, dtype=np.float32)
    ld_g[inb_g] = leg_dist[rs_g[inb_g], cs_g[inb_g]]
    cands = []
    for vi0 in range(len(v_s)):
        line, r_tr, c_tr = _trace_drift_line(ts_g, ld_g, rs_g, cs_g, vi0, max_drift)
        for a, b in _extract_runs(line, min_cells=min_run):
            rr_seg, cc_seg = r_tr[a : b + 1], c_tr[a : b + 1]
            unc_idx = np.nonzero(uncovered[rr_seg, cc_seg])[0]
            for g0, g1 in _group_uncovered_subruns(unc_idx, max_gap):
                cand = _eval_leg_subrun(rr_seg, cc_seg, g0, g1, uncovered, leg_dist, min_unc, min_leg_d, pad_cells=pad_cells)
                if cand is not None:
                    cands.append(cand)
    return cands


def _pick_leg_probes(cands: list, safe_leg: np.ndarray, uncovered: np.ndarray, covered: np.ndarray, r_f: float) -> list:
    cands.sort(key=lambda c: c["score"], reverse=True)
    cur_covered, picked, min_gain = covered.copy(), [], cells_for_m(0.24, r_f, min_cells=5)
    for c in cands:
        if len(picked) >= 10:
            break
        if int(np.count_nonzero(uncovered[c["rr"], c["cc"]] & (~cur_covered[c["rr"], c["cc"]]))) < min_gain:
            continue
        pr = _resolve_probe_polyline(safe_leg, c)
        if pr is not None:
            _stamp_polyline(cur_covered, pr, brush_r=0.140 / r_f)
            picked.append(pr)
    return picked


def _plan_leg_maze_probes(safe_leg: np.ndarray, z_mask: np.ndarray, legs_occ: np.ndarray, covered: np.ndarray, angles: list, start_rc: tuple, res: float = 0.05) -> list:
    """Find clear centerline corridors through dense chair-leg grids reaching uncovered pockets."""
    r_f = max(0.01, float(res))
    if int(np.count_nonzero(legs_occ & z_mask)) < area_cells_for_m2(0.02, r_f, min_cells=8):
        return []
    h, w, (zr, zc), pad = safe_leg.shape[0], safe_leg.shape[1], np.nonzero(z_mask), cells_for_m(0.70, r_f, min_cells=14)
    roi = (max(0, int(zr.min()) - pad), min(h - 1, int(zr.max()) + pad), max(0, int(zc.min()) - pad), min(w - 1, int(zc.max()) + pad))
    leg_dist = _distance_from_obstacles(legs_occ, bound_box=roi, max_dist=0.55 / r_f)
    uncovered = safe_leg & z_mask & (leg_dist <= 0.35 / r_f) & (~covered)
    if int(np.count_nonzero(uncovered)) < area_cells_for_m2(0.025, r_f, min_cells=10):
        return []
    cands = [c for th in angles for c in _score_leg_corridors(safe_leg & z_mask & (leg_dist < 0.50 / r_f), uncovered, leg_dist, th, res=r_f)]
    picked = _pick_leg_probes(cands, safe_leg, uncovered, covered, r_f) if cands else []
    return _order_pairs_dijkstra(picked, safe_leg, start_rc, roi, res=r_f) if picked else []


def _cluster_probe_indices(kept: list, res: float, radius_m: float = 1.10) -> list:
    clusters, used = [], [False] * len(kept)
    for i in range(len(kept)):
        if used[i]:
            continue
        cl, used[i], queue = [i], True, [i]
        while queue:
            pu = kept[queue.pop()][0]
            mu = (0.5 * (pu[0][0] + pu[-1][0]), 0.5 * (pu[0][1] + pu[-1][1]))
            for v in range(len(kept)):
                if used[v]:
                    continue
                pv = kept[v][0]
                mv = (0.5 * (pv[0][0] + pv[-1][0]), 0.5 * (pv[0][1] + pv[-1][1]))
                if math.hypot(mu[0] - mv[0], mu[1] - mv[1]) * res <= radius_m:
                    used[v] = True
                    cl.append(v)
                    queue.append(v)
        clusters.append(cl)
    return clusters


def _keep_high_value_probes(raw_probes: list, safe_leg: np.ndarray, z_mask: np.ndarray, covered: np.ndarray, res: float) -> list:
    h, w = covered.shape
    br, cur_cov, kept = 0.140 / res, covered.copy(), []
    for pr in raw_probes:
        tmp = np.zeros((h, w), dtype=bool)
        _stamp_polyline(tmp, pr, brush_r=br)
        gain_m2 = int(np.count_nonzero(tmp & safe_leg & z_mask & (~cur_cov))) * res * res
        plen_m = _polyline_len(pr) * res
        if gain_m2 >= 0.055 or (gain_m2 >= 0.038 and plen_m >= 0.35):
            cur_cov |= tmp
            kept.append((pr, gain_m2, plen_m))
    return kept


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
    h, w = covered.shape
    zr, zc = np.nonzero(z_mask)
    pad = cells_for_m(0.70, r_f, min_cells=14)
    roi = (max(0, int(zr.min()) - pad), min(h - 1, int(zr.max()) + pad), max(0, int(zc.min()) - pad), min(w - 1, int(zc.max()) + pad))
    return [_order_probe_cluster([kept[k][0] for k in cl], safe_leg, start_rc, roi, r_f) for cl in _cluster_probe_indices(kept, r_f) if _probe_cluster_worthy(kept, cl)]


def _enqueue_ext_nbrs(ec_obs: np.ndarray, ext_obs: np.ndarray, q: deque, cr: int, cc: int, sh: int, sw: int):
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = cr + dr, cc + dc
        if 0 <= nr < sh and 0 <= nc < sw and ec_obs[nr, nc] and not ext_obs[nr, nc]:
            ext_obs[nr, nc] = True
            q.append((nr, nc))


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
    inset_frac: float = 0.60,
    small_obs: np.ndarray = None,
) -> np.ndarray:
    """Build pocket-sweep mask inset from edging perimeter, excluding deep leg-cluster interiors."""
    if not (perimeter_pass and np.any(edge_cleanable)):
        return cleanable
    inset = max(1, int(round(inset_frac * lane_spacing_m / res)) - 1)
    h, w = edge_cleanable.shape
    er, ec = np.nonzero(edge_cleanable)
    pad = inset + 2
    r0, r1 = max(0, int(er.min()) - pad), min(h, int(er.max()) + pad + 1)
    c0, c1 = max(0, int(ec.min()) - pad), min(w, int(ec.max()) + pad + 1)
    ec_obs = ~edge_cleanable[r0:r1, c0:c1]
    ext_obs = _flood_ext_obs(ec_obs)
    deep_int = box_erosion(ec_obs & (~ext_obs), cells_for_m(0.20, res, min_cells=2))
    if small_obs is not None:
        sub_small = small_obs[r0:r1, c0:c1]
        if np.any(sub_small):
            deep_int &= disk_dilation(sub_small, cells_for_m(0.45, res, min_cells=2))
        else:
            deep_int[:] = False
    out = np.zeros_like(cleanable, dtype=bool)
    out[r0:r1, c0:c1] = cleanable[r0:r1, c0:c1] & box_erosion(~ext_obs, inset) & (~deep_int)
    return out
