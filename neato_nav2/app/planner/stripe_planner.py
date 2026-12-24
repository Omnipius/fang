# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Boustrophedon stripe sweeps and Dijkstra-ordered cellular decomposition."""

import math

import numpy as np

from planner.cell_order import corridor_odd_v_vals, order_boustrophedon_cells_opt
from planner.grid_routing import _dijkstra_dist_map, _line_clear_on_mask, _route_on_mask


def _empty_stripes_result() -> dict:
    return {
        "runs": [], "pts": [], "num_runs": 0, "u_turns": 0, "diversion_turns": 0, "num_cells": 0,
        "total_len": 0.0, "jump_len": 0.0, "covered_cells": 0, "angle_deg": 0.0,
    }


def count_diversion_turns(runs: list, min_angle_deg: float = 20.0) -> int:
    """Count interior vertices along polyline runs whose heading changes by more than min_angle_deg."""
    thr, total = math.radians(min_angle_deg), 0
    for run in runs:
        prev_ang = None
        for a, b in zip(run[:-1], run[1:]):
            dr, dc = b[0] - a[0], b[1] - a[1]
            if dr * dr + dc * dc <= 1e-12:
                continue
            ang = math.atan2(dr, dc)
            if prev_ang is not None and abs((ang - prev_ang + math.pi) % (2.0 * math.pi) - math.pi) > thr:
                total += 1
            prev_ang = ang
    return total


def _poly_orientation_sum(poly: list, res: float, ox: float, oy: float, h: int) -> tuple:
    sx = sy = 0.0
    if not poly or len(poly) < 2:
        return sx, sy
    grid_v = [((float(wx) - ox) / res, (h - 1) - (float(wy) - oy) / res) for wx, wy in poly]
    for i in range(len(grid_v)):
        c1, r1 = grid_v[i]
        c2, r2 = grid_v[(i + 1) % len(grid_v)]
        el = math.hypot(c2 - c1, r2 - r1)
        if el >= 2.0:
            ang = math.atan2(r2 - r1, c2 - c1)
            sx += el * math.cos(4.0 * ang)
            sy += el * math.sin(4.0 * ang)
    return sx, sy


def _room_orthogonal_angles(poly: list, res: float, ox: float, oy: float, h: int) -> list:
    sx, sy = _poly_orientation_sum(poly, res, ox, oy, h)
    base_th = (0.25 * math.atan2(sy, sx)) % (0.5 * math.pi) if (sx * sx + sy * sy) > 1e-6 else 0.0
    if base_th > 0.25 * math.pi:
        base_th -= 0.5 * math.pi
    if abs(base_th) <= math.radians(8.0):
        base_th = 0.0
    return [base_th % math.pi, (base_th + 0.5 * math.pi) % math.pi]


def _step_run_state(runs: list, start, idx: int, val: bool, min_cells: int):
    if val:
        return idx if start is None else start
    if start is not None and idx - start >= min_cells:
        runs.append((start, idx - 1))
    return None


def _extract_runs(line: np.ndarray, min_cells: int = 3) -> list:
    runs, start = [], None
    for idx, val in enumerate(line):
        start = _step_run_state(runs, start, idx, bool(val), min_cells)
    if start is not None and len(line) - start >= min_cells:
        runs.append((start, len(line) - 1))
    return runs


def _adj_leg_cell(leg_blocked: np.ndarray, rr: int, cc: int) -> bool:
    h, w = leg_blocked.shape
    return bool(np.any(leg_blocked[max(0, rr - 1) : min(h, rr + 2), max(0, cc - 1) : min(w, cc + 2)]))


def _trim_leg_ends(rs, cs, a: int, b: int, leg_blocked):
    trim_a = trim_b = False
    if leg_blocked is not None and (b - a) >= 5:
        if _adj_leg_cell(leg_blocked, int(rs[a]), int(cs[a])):
            a, trim_a = a + 1, True
        if (b - a) >= 4 and _adj_leg_cell(leg_blocked, int(rs[b]), int(cs[b])):
            b, trim_b = b - 1, True
    return a, b, trim_a, trim_b


def _trim_run_endpoints(rs, cs, a: int, b: int, leg_blocked):
    a, b, leg_trim_a, leg_trim_b = _trim_leg_ends(rs, cs, a, b, leg_blocked)
    p0, p1 = (float(rs[a]), float(cs[a])), (float(rs[b]), float(cs[b]))
    rlen = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    if rlen < 0.5:
        return None
    if rlen >= 4.0:
        t_trim, dr_t, dc_t = 0.3 / rlen, p1[0] - p0[0], p1[1] - p0[1]
        p0 = p0 if leg_trim_a else (p0[0] + t_trim * dr_t, p0[1] + t_trim * dc_t)
        p1 = p1 if leg_trim_b else (p1[0] - t_trim * dr_t, p1[1] - t_trim * dc_t)
        rlen = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    return a, b, p0, p1, rlen


def _compute_lane_v_vals(v_min: float, v_max: float, lane_step: int) -> list:
    span = v_max - v_min
    if span <= 1.0 * float(lane_step):
        return [0.5 * (v_min + v_max)]
    inset = 0.38 * float(lane_step)
    va, vb = v_min + inset, v_max - inset
    if vb - va < 0.25 * float(lane_step):
        return [0.5 * (v_min + v_max)]
    n_lanes = max(2, int(math.ceil((vb - va) / float(lane_step))) + 1)
    step_v = (vb - va) / float(n_lanes - 1)
    return [va + i * step_v for i in range(n_lanes)]


def _line_hits_mask(mask: np.ndarray, p0: tuple, p1: tuple) -> bool:
    h, w = mask.shape
    r0, c0, r1, c1 = float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])
    steps = max(2, int(math.ceil(math.hypot(r1 - r0, c1 - c0) * 2.5)))
    for k in range(steps + 1):
        t = k / float(steps)
        rr = int(round(r0 + t * (r1 - r0)))
        cc = int(round(c0 + t * (c1 - c0)))
        if 0 <= rr < h and 0 <= cc < w and mask[rr, cc]:
            return True
    return False


def _polyline_len(pts: list) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:]))


def _chain_clear_on_mask(mask: np.ndarray, chain: list) -> bool:
    return all(_line_clear_on_mask(mask, a, b) for a, b in zip(chain[:-1], chain[1:]))


def _bridge_chain_valid(chain: list, safe_nav, safe_walls, vx: float, vy: float, v0: float, gap_m: float, r_f: float) -> bool:
    if len(chain) < 3 or not (_chain_clear_on_mask(safe_nav, chain) and _chain_clear_on_mask(safe_walls, chain)):
        return False
    return _polyline_len(chain) * r_f <= gap_m + 0.55 and max(abs(pt[1] * vx + pt[0] * vy - v0) for pt in chain) * r_f <= 0.48


def _try_bridge_leg_gap(run_a: dict, run_b: dict, safe_nav, safe_walls, leg_blocked, vx: float, vy: float, v0: float, res: float):
    r_f = max(0.01, float(res))
    gap_m = (run_b["u_a"] - run_a["u_b"]) * r_f
    if not (0.02 <= gap_m <= 0.70) or (run_a["rlen"] + run_b["rlen"]) * r_f < 0.75:
        return None
    if not (_line_clear_on_mask(safe_walls, run_a["p1"], run_b["p0"]) and _line_hits_mask(leg_blocked, run_a["p1"], run_b["p0"])):
        return None
    chain = _route_on_mask(safe_nav, run_a["p1"], run_b["p0"])
    return chain if _bridge_chain_valid(chain, safe_nav, safe_walls, vx, vy, v0, gap_m, r_f) else None


def _bridge_ready(cur_lane: list, safe_nav, safe_walls, leg_blocked) -> bool:
    return safe_nav is not None and safe_walls is not None and leg_blocked is not None and len(cur_lane) >= 2


def _append_bridged_run(a: dict, nxt: dict, chain: list) -> None:
    a["pts"] = a["pts"] + chain[1:-1] + nxt["pts"]
    a["p1"], a["u_b"] = nxt["p1"], nxt["u_b"]
    a["rlen"] += _polyline_len(chain) + nxt["rlen"]
    a["cells"] += nxt["cells"]


def _bridge_leg_gaps_in_lane(cur_lane: list, safe_nav, safe_walls, leg_blocked, vx: float, vy: float, v0: float, res: float) -> list:
    for r in cur_lane:
        r["pts"] = [r["p0"], r["p1"]]
    if not _bridge_ready(cur_lane, safe_nav, safe_walls, leg_blocked):
        return cur_lane
    merged = [cur_lane[0]]
    for nxt in cur_lane[1:]:
        chain = _try_bridge_leg_gap(merged[-1], nxt, safe_nav, safe_walls, leg_blocked, vx, vy, v0, res)
        if chain is None:
            merged.append(nxt)
        else:
            _append_bridged_run(merged[-1], nxt, chain)
    return merged


def _extract_runs_for_min_cells(cleanable, ux, uy, vx, vy, v_vals, u_samples, min_cells: int, leg_blocked, safe_nav=None, safe_walls=None, res: float = 0.05):
    h, w = cleanable.shape
    lane_runs, covered_cells, run_len_sum = [], 0, 0.0
    for li, v0 in enumerate(v_vals):
        cs = np.rint(u_samples * ux + v0 * vx).astype(int)
        rs = np.rint(u_samples * uy + v0 * vy).astype(int)
        inb = (rs >= 0) & (rs < h) & (cs >= 0) & (cs < w)
        line = np.zeros(len(u_samples), dtype=bool)
        line[inb] = cleanable[rs[inb], cs[inb]]
        cur_lane = []
        for a, b in _extract_runs(line, min_cells=min_cells):
            trimmed = _trim_run_endpoints(rs, cs, a, b, leg_blocked)
            if trimmed is None:
                continue
            ta, tb, p0, p1, rlen = trimmed
            cur_lane.append({"lane_idx": li, "u_a": float(u_samples[ta]), "u_b": float(u_samples[tb]), "p0": p0, "p1": p1, "rlen": rlen, "cells": (tb - ta + 1)})
        cur_lane = _bridge_leg_gaps_in_lane(cur_lane, safe_nav, safe_walls, leg_blocked, vx, vy, v0, res)
        for r in cur_lane:
            covered_cells += r["cells"]
            run_len_sum += r["rlen"]
        lane_runs.append(cur_lane)
    return lane_runs, sum(len(ln) for ln in lane_runs), covered_cells, run_len_sum


def _is_multi_stub(ln: list, tot: float, max_len: float, res: float) -> bool:
    return len(ln) >= 2 and tot < 0.25 * max_len and max(r["rlen"] for r in ln) * res < 0.25


def _is_stub_outer_lane(ln: list, max_len: float, res: float = 0.05) -> bool:
    if not ln:
        return False
    tot = sum(r["rlen"] for r in ln)
    return _is_multi_stub(ln, tot, max_len, res) or (len(ln) == 1 and tot * res <= 0.28 and tot < 0.12 * max_len)


def _active_lane_max_len(lane_runs: list) -> float:
    lens = [sum(r["rlen"] for r in ln) for ln in lane_runs if ln]
    return max(lens) if lens else 0.0


def _summarize_lane_runs(lane_runs: list) -> tuple:
    num_runs = covered = 0
    run_len = 0.0
    for ln in lane_runs:
        num_runs += len(ln)
        for r in ln:
            covered += r["cells"]
            run_len += r["rlen"]
    return lane_runs, num_runs, covered, run_len


def _prune_stub_outer_lanes(lane_runs: list, res: float = 0.05) -> tuple:
    if len(lane_runs) >= 3:
        max_len = _active_lane_max_len(lane_runs)
        for edge_idx in (0, len(lane_runs) - 1):
            if _is_stub_outer_lane(lane_runs[edge_idx], max_len, res=res):
                lane_runs[edge_idx] = []
        lane_runs = [ln for ln in lane_runs if ln]
    return _summarize_lane_runs(lane_runs)


def _mid_los_ok(mid_mask, prev: dict, run: dict) -> bool:
    if mid_mask is None:
        return True
    pm = (0.5 * (prev["p0"][0] + prev["p1"][0]), 0.5 * (prev["p0"][1] + prev["p1"][1]))
    rm = (0.5 * (run["p0"][0] + run["p1"][0]), 0.5 * (run["p0"][1] + run["p1"][1]))
    return _line_clear_on_mask(mid_mask, pm, rm)


def _pair_los_ok(safe_nav: np.ndarray, prev: dict, run: dict, safe_walls: np.ndarray = None) -> bool:
    straight = len(prev.get("pts", ())) <= 2 and len(run.get("pts", ())) <= 2
    if not _mid_los_ok(safe_nav if straight else safe_walls, prev, run):
        return False
    direct = _line_clear_on_mask(safe_nav, prev["p0"], run["p0"]) and _line_clear_on_mask(safe_nav, prev["p1"], run["p1"])
    crossed = _line_clear_on_mask(safe_nav, prev["p0"], run["p1"]) and _line_clear_on_mask(safe_nav, prev["p1"], run["p0"])
    return direct or crossed


def _match_lane_to_cells(open_cells: list, cur_lane: list, safe_nav: np.ndarray, safe_walls: np.ndarray = None) -> tuple:
    cell_matches = {ci: [] for ci in range(len(open_cells))}
    run_matches = {ri: [] for ri in range(len(cur_lane))}
    for ci, cell in enumerate(open_cells):
        prev = cell[-1]
        for ri, run in enumerate(cur_lane):
            if min(prev["u_b"], run["u_b"]) >= max(prev["u_a"], run["u_a"]) - 2.0 and _pair_los_ok(safe_nav, prev, run, safe_walls=safe_walls):
                cell_matches[ci].append(ri)
                run_matches[ri].append(ci)
    return cell_matches, run_matches


def _advance_open_cells(open_cells: list, cur_lane: list, done_cells: list, safe_nav: np.ndarray, safe_walls: np.ndarray = None) -> list:
    cell_matches, run_matches = _match_lane_to_cells(open_cells, cur_lane, safe_nav, safe_walls=safe_walls)
    new_open, extended = [], set()
    for ci, cell in enumerate(open_cells):
        ms = cell_matches[ci]
        if len(ms) == 1 and len(run_matches[ms[0]]) == 1:
            cell.append(cur_lane[ms[0]])
            new_open.append(cell)
            extended.add(ms[0])
        else:
            done_cells.append(cell)
    new_open.extend([run] for ri, run in enumerate(cur_lane) if ri not in extended)
    return new_open


def _decompose_boustrophedon_cells(lane_runs: list, safe_nav: np.ndarray, safe_walls: np.ndarray = None) -> list:
    open_cells, done_cells = [], []
    for cur_lane in lane_runs:
        if not cur_lane:
            done_cells.extend(open_cells)
            open_cells = []
            continue
        open_cells = _advance_open_cells(open_cells, cur_lane, done_cells, safe_nav, safe_walls=safe_walls)
    done_cells.extend(open_cells)
    return done_cells


def _clamp_ep(ep: tuple, h: int, w: int) -> tuple:
    return (min(h - 1, max(0, int(round(ep[0])))), min(w - 1, max(0, int(round(ep[1])))))


def _cell_endpoints(remaining: list) -> list:
    return [ep for cell in remaining for ep in (cell[0]["p0"], cell[0]["p1"], cell[-1]["p0"], cell[-1]["p1"])]


def _single_cell_all_visible(remaining: list, cur_rc: tuple, safe_nav: np.ndarray, endpoints: list) -> bool:
    return len(remaining) <= 1 and all(_line_clear_on_mask(safe_nav, cur_rc, ep) for ep in endpoints)


def _cell_dijkstra_map(remaining: list, cur_rc: tuple, safe_nav: np.ndarray, roi: tuple, res: float = 0.05):
    h, w, endpoints = safe_nav.shape[0], safe_nav.shape[1], _cell_endpoints(remaining)
    if _single_cell_all_visible(remaining, cur_rc, safe_nav, endpoints):
        return None
    ep_targets = {pt for pt in (_clamp_ep(ep, h, w) for ep in endpoints) if safe_nav[pt]}
    return _dijkstra_dist_map(safe_nav, cur_rc, bound_box=roi, targets=ep_targets or None, res=res)


def _endpoint_dist(dmap, h: int, w: int, ep: tuple, cur_rc: tuple) -> float:
    er, ec = int(round(ep[0])), int(round(ep[1]))
    if dmap is not None and 0 <= er < h and 0 <= ec < w and math.isfinite(dmap[er, ec]):
        return float(dmap[er, ec])
    return math.hypot(ep[0] - cur_rc[0], ep[1] - cur_rc[1]) + (25.0 if dmap is not None else 0.0)


def _pick_next_cell(remaining: list, dmap, h: int, w: int, cur_rc: tuple, cur_lane_idx) -> tuple:
    best_choice, best_cost = None, 1e12
    for ci, cell in enumerate(remaining):
        for seq in (cell, list(reversed(cell))):
            first = seq[0]
            lane_pen = 0.0 if cur_lane_idx is None else 2.2 * abs(first["lane_idx"] - cur_lane_idx)
            for init_rev in (False, True):
                ep = first["p1"] if init_rev else first["p0"]
                cost = _endpoint_dist(dmap, h, w, ep, cur_rc) + lane_pen
                if cost < best_cost:
                    best_cost, best_choice = cost, (ci, seq, init_rev)
    return best_choice


def _order_boustrophedon_cells(done_cells: list, safe_nav: np.ndarray, start_rc: tuple, roi: tuple, res: float = 0.05, exit_rc=None) -> tuple:
    ordered_runs, jump_len, _variants = order_boustrophedon_cells_opt(done_cells, safe_nav, start_rc, roi, res=res, exit_rc=exit_rc)
    return ordered_runs, jump_len


def _brush_covered_cells(cleanable: np.ndarray, runs: list, res: float) -> int:
    if not runs:
        return 0
    rows, cols = np.nonzero(cleanable)
    if len(rows) == 0:
        return 0
    from PIL import Image, ImageDraw
    h, w = cleanable.shape
    br = 0.125 / max(0.01, float(res))
    pad = int(math.ceil(br)) + 1
    r0, r1 = max(0, int(rows.min()) - pad), min(h, int(rows.max()) + pad + 1)
    c0, c1 = max(0, int(cols.min()) - pad), min(w, int(cols.max()) + pad + 1)
    im = Image.new("L", (c1 - c0, r1 - r0), 0)
    dr = ImageDraw.Draw(im)
    swath = max(1, int(math.floor(2.0 * br + 0.5)))
    rad = max(0, int(round(br)))
    for run in runs:
        for p0, p1 in zip(run[:-1], run[1:]):
            x0, y0 = float(p0[1]) - c0, float(p0[0]) - r0
            x1, y1 = float(p1[1]) - c0, float(p1[0]) - r0
            dr.line([(x0, y0), (x1, y1)], fill=255, width=swath)
            if rad > 0:
                dr.ellipse([x0 - rad, y0 - rad, x0 + rad, y0 + rad], fill=255)
                dr.ellipse([x1 - rad, y1 - rad, x1 + rad, y1 + rad], fill=255)
    cov = np.array(im, dtype=np.uint8) > 127
    return int(np.count_nonzero(cov & cleanable[r0:r1, c0:c1]))


def _eval_lane_v_vals(
    cleanable: np.ndarray, safe_nav: np.ndarray, theta: float, ux: float, uy: float, vx: float, vy: float,
    v_vals: list, u_samples, min_run: int, roi: tuple, start_rc: tuple, exit_rc, leg_blocked, safe_walls, res: float,
):
    lane_runs, num_runs, covered_cells, run_len_sum = _extract_runs_for_min_cells(
        cleanable, ux, uy, vx, vy, v_vals, u_samples, min_run, leg_blocked,
        safe_nav=safe_nav, safe_walls=safe_walls, res=res,
    )
    if num_runs == 0:
        return None
    lane_runs, num_runs, covered_cells, run_len_sum = _prune_stub_outer_lanes(lane_runs, res=res)
    if num_runs == 0:
        return None
    done_cells = _decompose_boustrophedon_cells(lane_runs, safe_nav, safe_walls=safe_walls)
    ordered_runs, jump_len, variants = order_boustrophedon_cells_opt(done_cells, safe_nav, start_rc, roi, res=res, exit_rc=exit_rc)
    swept_cells = _brush_covered_cells(cleanable, ordered_runs, res)
    return {
        "runs": ordered_runs, "variants": variants, "pts": [p for run in ordered_runs for p in run],
        "num_runs": num_runs, "u_turns": max(0, num_runs - 1), "diversion_turns": count_diversion_turns(ordered_runs),
        "num_cells": len(done_cells), "total_len": run_len_sum + jump_len, "jump_len": jump_len,
        "covered_cells": swept_cells if swept_cells > 0 else covered_cells,
        "angle_deg": round(math.degrees(math.atan2(-uy, ux)) % 180.0, 1),
        "angles": theta,
    }


def _end_deadhead_m(runs: list, start_rc: tuple, exit_rc: tuple, res: float) -> float:
    return (
        math.hypot(runs[0][0][0] - start_rc[0], runs[0][0][1] - start_rc[1])
        + math.hypot(runs[-1][-1][0] - exit_rc[0], runs[-1][-1][1] - exit_rc[1])
    ) * res


def _corridor_deadhead_m(rcand: dict, start_rc: tuple, exit_rc: tuple, res: float) -> float:
    return _end_deadhead_m(rcand["runs"], start_rc, exit_rc, res) + max(0.0, rcand["jump_len"] * res - rcand["u_turns"] * 0.25)


def _odd_corridor_better(res_odd, res_base: dict, d_base: float, start_rc: tuple, exit_rc: tuple, r_f: float) -> bool:
    return (
        res_odd is not None
        and res_odd["covered_cells"] >= 0.90 * res_base["covered_cells"]
        and d_base - _corridor_deadhead_m(res_odd, start_rc, exit_rc, r_f) >= 1.5
    )


def _maybe_odd_corridor(res_base: dict, cleanable, safe_nav, theta, ux, uy, vx, vy, v_proj, u_proj, u_samples, min_run, roi, start_rc, exit_rc, leg_blocked, safe_walls, r_f):
    if res_base["num_runs"] not in (2, 3) or exit_rc is None:
        return res_base
    odd_v = corridor_odd_v_vals(cleanable, ux, uy, vx, vy, v_proj, u_proj, r_f)
    d_base = _corridor_deadhead_m(res_base, start_rc, exit_rc, r_f) if odd_v is not None else 0.0
    if d_base < 1.8:
        return res_base
    res_odd = _eval_lane_v_vals(cleanable, safe_nav, theta, ux, uy, vx, vy, odd_v, u_samples, min_run, roi, start_rc, exit_rc, leg_blocked, safe_walls, r_f)
    return res_odd if _odd_corridor_better(res_odd, res_base, d_base, start_rc, exit_rc, r_f) else res_base


def _plan_stripes_for_angle(
    cleanable: np.ndarray, safe_nav: np.ndarray, theta: float, lane_step: int, start_rc: tuple,
    leg_blocked: np.ndarray = None, res: float = 0.05, safe_walls: np.ndarray = None, exit_rc: tuple = None,
) -> dict:
    """Boustrophedon cellular decomposition & Held-Karp monotonic stripe routing."""
    rows, cols = np.nonzero(cleanable)
    if len(rows) == 0:
        return _empty_stripes_result()
    h, w, r_f = cleanable.shape[0], cleanable.shape[1], max(0.01, float(res))
    min_run, pad = max(3, int(round(0.15 / r_f))), max(14, int(round(0.70 / r_f)))
    ux, uy = math.cos(theta), math.sin(theta)
    vx, vy = -uy, ux
    u_proj, v_proj = cols * ux + rows * uy, cols * vx + rows * vy
    v_vals = _compute_lane_v_vals(float(v_proj.min()), float(v_proj.max()), lane_step)
    u_samples = np.arange(int(math.floor(float(u_proj.min()))), int(math.ceil(float(u_proj.max()))) + 1, 1.0)
    roi = (max(0, int(rows.min()) - pad), min(h - 1, int(rows.max()) + pad), max(0, int(cols.min()) - pad), min(w - 1, int(cols.max()) + pad))
    res_base = _eval_lane_v_vals(cleanable, safe_nav, theta, ux, uy, vx, vy, v_vals, u_samples, min_run, roi, start_rc, exit_rc, leg_blocked, safe_walls, r_f)
    return _empty_stripes_result() if res_base is None else _maybe_odd_corridor(res_base, cleanable, safe_nav, theta, ux, uy, vx, vy, v_proj, u_proj, u_samples, min_run, roi, start_rc, exit_rc, leg_blocked, safe_walls, r_f)


def _cand_turn_key(c: dict) -> tuple:
    return (round(c["u_turns"] + 0.12 * c.get("diversion_turns", 0), 2), c["num_cells"], round(c["jump_len"] + 0.10 * c["total_len"], 2))


def _choose_min_turn_stripes(
    cleanable: np.ndarray,
    safe_nav: np.ndarray,
    poly: list,
    lane_step: int,
    start_rc: tuple,
    res: float,
    ox: float,
    oy: float,
    h: int,
    leg_blocked: np.ndarray = None,
    safe_walls: np.ndarray = None,
    exit_rc: tuple = None,
) -> dict:
    angles = _room_orthogonal_angles(poly, res, ox, oy, h)
    cands = [c for th in angles if (c := _plan_stripes_for_angle(cleanable, safe_nav, th, lane_step, start_rc, leg_blocked=leg_blocked, res=res, safe_walls=safe_walls, exit_rc=exit_rc))["pts"]]
    if not cands:
        return _empty_stripes_result()
    max_cov = max(c["covered_cells"] for c in cands)
    return min((c for c in cands if c["covered_cells"] >= 0.85 * max_cov), key=_cand_turn_key)
