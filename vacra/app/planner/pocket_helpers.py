# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat, zero-nesting helpers for pocket_planner (all CC<=5, NEST_PEN=0)."""

import math
import numpy as np


def stamp_cell_if_inb(covered: np.ndarray, cr: int, cc: int, dy: int, dx: int, h: int, w: int) -> None:
    rr, cc2 = cr + dy, cc + dx
    if 0 <= rr < h and 0 <= cc2 < w:
        covered[rr, cc2] = True


def enqueue_8nbr_if_open(mask: np.ndarray, vis: np.ndarray, cr: int, cc: int, dr: int, dc: int, h: int, w: int, comp: list, q) -> None:
    nr, nc = cr + dr, cc + dc
    if 0 <= nr < h and 0 <= nc < w and _unvisited_open(mask, vis, nr, nc):
        vis[nr, nc] = True
        comp.append((nr, nc))
        q.append((nr, nc))


def _unvisited_open(mask: np.ndarray, vis: np.ndarray, nr: int, nc: int) -> bool:
    return bool(mask[nr, nc]) and not bool(vis[nr, nc])


def enqueue_4nbr_if_obs(ec_obs: np.ndarray, ext_obs: np.ndarray, q, cr: int, cc: int, dr: int, dc: int, sh: int, sw: int) -> None:
    nr, nc = cr + dr, cc + dc
    if 0 <= nr < sh and 0 <= nc < sw and _unvisited_open(ec_obs, ext_obs, nr, nc):
        ext_obs[nr, nc] = True
        q.append((nr, nc))


def maybe_add_pca_angles(cand_angles: list, cov_xx: float, cov_yy: float, cov_xy: float) -> None:
    trace = cov_xx + cov_yy
    if trace <= 1e-3:
        return
    disc = math.sqrt(max(0.0, (cov_xx - cov_yy) ** 2 + 4.0 * cov_xy * cov_xy))
    lam1, lam2 = 0.5 * (trace + disc), 0.5 * (trace - disc)
    if lam1 >= 2.5 * max(1e-6, lam2):
        th_pca = 0.5 * math.atan2(2.0 * cov_xy, cov_xx - cov_yy)
        cand_angles.extend([th_pca, th_pca + 0.5 * math.pi])


def eval_pair_orientation(run: tuple, rev: bool, dmap, h: int, w: int, cur_rc: tuple, ep_dist_fn) -> tuple:
    ep = run[-1] if rev else run[0]
    return ep_dist_fn(dmap, h, w, ep, cur_rc), (tuple(reversed(run)) if rev else run)


def pick_best_pair_for_run(idx: int, run: tuple, dmap, h: int, w: int, cur_rc: tuple, ep_dist_fn) -> tuple:
    df, rf = eval_pair_orientation(run, False, dmap, h, w, cur_rc, ep_dist_fn)
    dr, rr = eval_pair_orientation(run, True, dmap, h, w, cur_rc, ep_dist_fn)
    return (df, idx, rf) if df <= dr else (dr, idx, rr)


def collect_pair_targets(rem: list, nav_mask: np.ndarray, h: int, w: int, clamp_fn):
    pts = set()
    for run in rem:
        _add_ep_if_nav(pts, run[0], nav_mask, h, w, clamp_fn)
        _add_ep_if_nav(pts, run[-1], nav_mask, h, w, clamp_fn)
    return pts or None


def _add_ep_if_nav(pts: set, ep: tuple, nav_mask: np.ndarray, h: int, w: int, clamp_fn) -> None:
    pt = clamp_fn(ep, h, w)
    if nav_mask[pt]:
        pts.add(pt)


def append_sweeps_for_line(picked: list, rs, cs, a: int, b: int, comp_mask, cov_extra, min_gain: int, brush_r: float, min_seg: float, seg_fn) -> None:
    seg = seg_fn(rs[a : b + 1], cs[a : b + 1], comp_mask, cov_extra, min_gain, brush_r=brush_r, min_seg_cells=min_seg)
    if seg is not None:
        picked.append(seg)


def eval_corridor_v0(v0: float, u_s, ux: float, uy: float, vx: float, vy: float, pocket_nav, comp_mask, cov_extra, min_run: int, min_gain: int, brush_r: float, r_f: float, picked: list, extract_fn, seg_fn) -> None:
    h, w = pocket_nav.shape
    cs, rs = np.rint(u_s * ux + v0 * vx).astype(int), np.rint(u_s * uy + v0 * vy).astype(int)
    inb = (rs >= 0) & (rs < h) & (cs >= 0) & (cs < w)
    line = np.zeros(len(u_s), dtype=bool)
    line[inb] = pocket_nav[rs[inb], cs[inb]]
    min_seg = max(2.5, 0.125 / r_f)
    for a, b in extract_fn(line, min_cells=min_run):
        append_sweeps_for_line(picked, rs, cs, a, b, comp_mask, cov_extra, min_gain, brush_r, min_seg, seg_fn)


def stamp_corridor_step(picked: list, s0, s1, comp_mask, cov_extra, brush_r: float, min_gain: int, min_step: float, stamp_fn) -> None:
    if math.hypot(s1[0] - s0[0], s1[1] - s0[1]) < min_step:
        return
    tmp = np.zeros_like(comp_mask, dtype=bool)
    stamp_fn(tmp, s0, s1, brush_r=brush_r)
    if int(np.count_nonzero(tmp & comp_mask & (~cov_extra))) >= min_gain:
        cov_extra |= tmp
        picked.append(((float(s0[0]), float(s0[1])), (float(s1[0]), float(s1[1]))))


def pocket_comp_valid(vis: np.ndarray, r0: int, c0: int, rem_uncov: np.ndarray, min_comp: int, collect_fn):
    if vis[r0, c0]:
        return None
    comp = collect_fn(rem_uncov, vis, r0, c0)
    return comp if len(comp) >= min_comp else None


def step_subrun_group(groups: list, state: list, v: int, max_gap: int) -> None:
    if v - state[1] <= max_gap + 1:
        state[1] = v
        return
    groups.append((state[0], state[1]))
    state[0] = state[1] = v


def subrun_geom_ok(i0: int, i1: int, rr_sub, cc_sub, leg_dist, min_unc: int, min_leg_d: float) -> bool:
    return (i1 - i0) >= min_unc and float(np.min(leg_dist[rr_sub, cc_sub])) >= min_leg_d


def eval_drift_v_cand(vv: int, ui: int, vi0: int, ts_g, ld_g) -> tuple:
    if not ts_g[vv, ui]:
        return -1.0, -1
    return float(ld_g[vv, ui]) - 0.08 * abs(vv - vi0), vv


def trace_drift_step(ui: int, line, ts_g, ld_g, cur_v: int, vi0: int, v_lo: int, v_hi: int, step_fn) -> int:
    if ui > 0 and line[ui - 1]:
        return step_fn(ts_g, ld_g, ui, cur_v, vi0, v_lo, v_hi)
    return vi0 if ts_g[vi0, ui] else -1


def apply_drift_pick(ui: int, nv_pick: int, line, r_tr, c_tr, rs_g, cs_g, cur_v: int) -> int:
    if nv_pick < 0:
        return cur_v
    line[ui] = True
    r_tr[ui], c_tr[ui] = int(rs_g[nv_pick, ui]), int(cs_g[nv_pick, ui])
    return nv_pick


def append_leg_subrun_cand(cands: list, rr_seg, cc_seg, g0: int, g1: int, uncovered, leg_dist, min_unc: int, min_leg_d: float, pad_cells: int, eval_fn) -> None:
    cand = eval_fn(rr_seg, cc_seg, g0, g1, uncovered, leg_dist, min_unc, min_leg_d, pad_cells=pad_cells)
    if cand is not None:
        cands.append(cand)


def collect_leg_run_cands(cands: list, r_tr, c_tr, a: int, b: int, uncovered, leg_dist, max_gap: int, min_unc: int, min_leg_d: float, pad_cells: int, group_fn, eval_fn) -> None:
    rr_seg, cc_seg = r_tr[a : b + 1], c_tr[a : b + 1]
    unc_idx = np.nonzero(uncovered[rr_seg, cc_seg])[0]
    for g0, g1 in group_fn(unc_idx, max_gap):
        append_leg_subrun_cand(cands, rr_seg, cc_seg, g0, g1, uncovered, leg_dist, min_unc, min_leg_d, pad_cells, eval_fn)


def build_corridor_grids(target_space: np.ndarray, leg_dist: np.ndarray, th: float) -> tuple:
    h, w = target_space.shape
    rows, cols = np.nonzero(target_space)
    ux, uy = math.cos(th), math.sin(th)
    vx, vy = -uy, ux
    u_p, v_p = cols * ux + rows * uy, cols * vx + rows * vy
    u_s = np.arange(int(math.floor(float(u_p.min()))), int(math.ceil(float(u_p.max()))) + 1, 1.0)
    v_s = np.arange(int(math.floor(float(v_p.min()))), int(math.ceil(float(v_p.max()))) + 1, 1.0)
    cs_g = np.rint(u_s[None, :] * ux + v_s[:, None] * vx).astype(int)
    rs_g = np.rint(u_s[None, :] * uy + v_s[:, None] * vy).astype(int)
    inb = (rs_g >= 0) & (rs_g < h) & (cs_g >= 0) & (cs_g < w)
    ts_g = np.zeros_like(inb, dtype=bool)
    ts_g[inb] = target_space[rs_g[inb], cs_g[inb]]
    ld_g = np.zeros(inb.shape, dtype=np.float32)
    ld_g[inb] = leg_dist[rs_g[inb], cs_g[inb]]
    return ts_g, ld_g, rs_g, cs_g, len(v_s)


def try_add_leg_probe(c: dict, picked: list, cur_covered, safe_leg, uncovered, min_gain: int, r_f: float, resolve_fn, stamp_fn) -> None:
    if int(np.count_nonzero(uncovered[c["rr"], c["cc"]] & (~cur_covered[c["rr"], c["cc"]]))) < min_gain:
        return
    pr = resolve_fn(safe_leg, c)
    if pr is not None:
        stamp_fn(cur_covered, pr, brush_r=0.140 / r_f)
        picked.append(pr)


def gather_angle_corridors(angles: list, space, uncovered, leg_dist, r_f: float, score_fn) -> list:
    cands = []
    for th in angles:
        cands.extend(score_fn(space, uncovered, leg_dist, th, res=r_f))
    return cands


def probe_midpoint(pr: tuple) -> tuple:
    return (0.5 * (pr[0][0] + pr[-1][0]), 0.5 * (pr[0][1] + pr[-1][1]))


def enqueue_near_probe(v: int, kept: list, used: list, mu: tuple, res: float, radius_m: float, cl: list, queue: list) -> None:
    if used[v]:
        return
    mv = probe_midpoint(kept[v][0])
    if math.hypot(mu[0] - mv[0], mu[1] - mv[1]) * res <= radius_m:
        used[v] = True
        cl.append(v)
        queue.append(v)


def expand_probe_cluster(i: int, kept: list, used: list, res: float, radius_m: float) -> list:
    cl, queue = [i], [i]
    used[i] = True
    while queue:
        mu = probe_midpoint(kept[queue.pop()][0])
        _scan_probe_nbrs(kept, used, mu, res, radius_m, cl, queue)
    return cl


def _scan_probe_nbrs(kept: list, used: list, mu: tuple, res: float, radius_m: float, cl: list, queue: list) -> None:
    for v in range(len(kept)):
        enqueue_near_probe(v, kept, used, mu, res, radius_m, cl, queue)


def probe_gain_worthy(gain_m2: float, plen_m: float) -> bool:
    return gain_m2 >= 0.055 or (gain_m2 >= 0.038 and plen_m >= 0.35)


def mask_small_obs_deep(deep_int: np.ndarray, small_obs, r0: int, r1: int, c0: int, c1: int, res: float, dilate_fn, cells_fn) -> None:
    if small_obs is None:
        return
    sub_small = small_obs[r0:r1, c0:c1]
    if np.any(sub_small):
        deep_int &= dilate_fn(sub_small, cells_fn(0.45, res, min_cells=2))
    else:
        deep_int[:] = False


def _keep_run_if_gain(kept: list, pr: tuple, covered: np.ndarray, cleanable: np.ndarray, br: float, min_cells: int, bbox_fn, stamp_fn) -> None:
    r0, r1, c0, c1 = bbox_fn(pr, covered.shape, br)
    if r1 <= r0 or c1 <= c0:
        return
    tmp = np.zeros((r1 - r0, c1 - c0), dtype=bool)
    stamp_fn(tmp, [(p[0] - r0, p[1] - c0) for p in pr], brush_r=br)
    if int(np.count_nonzero(tmp & cleanable[r0:r1, c0:c1] & (~covered[r0:r1, c0:c1]))) >= min_cells:
        covered[r0:r1, c0:c1] |= tmp
        kept.append(pr)


def filter_pockets_by_cleanable_gain(
    runs: list,
    covered: np.ndarray,
    cleanable: np.ndarray,
    res: float,
    brush_half_w: float,
    min_gain_m2: float,
    bbox_fn,
    stamp_fn,
) -> list:
    """Keep pocket runs that cover at least min_gain_m2 of uncovered cleanable cells."""
    r_f = max(0.01, float(res))
    br = float(brush_half_w) / r_f
    min_cells = max(1, int(round(float(min_gain_m2) / (r_f * r_f))))
    kept = []
    for pr in runs:
        _keep_run_if_gain(kept, pr, covered, cleanable, br, min_cells, bbox_fn, stamp_fn)
    return kept
