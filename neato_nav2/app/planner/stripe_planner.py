# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Boustrophedon stripe sweeps and Dijkstra-ordered cellular decomposition."""

import math

import numpy as np

from planner.cell_order import corridor_odd_v_vals, order_boustrophedon_cells_opt
from planner.grid_routing import _dijkstra_dist_map, _line_clear_on_mask, _route_on_mask
from planner.stripe_helpers import (
    accum_edge_orient, advance_one_open_cell, append_bridged_step, apply_rlen_trim,
    best_stripe_cand, bridge_endpoints_ok, bridge_geom_ok, clear_if_stub, count_run_turns,
    draw_run_swath, extract_single_lane, grid_ep_dist, is_single_stub, lane_totals,
    match_cell_all_runs, pair_ep_clear, pick_best_cell_seq, run_len_ready,
    trim_end_if_adj, trim_start_if_adj,
)


def _empty_stripes_result() -> dict:
    return {
        "runs": [], "pts": [], "num_runs": 0, "u_turns": 0, "diversion_turns": 0, "num_cells": 0,
        "total_len": 0.0, "jump_len": 0.0, "covered_cells": 0, "angle_deg": 0.0,
    }


def count_diversion_turns(runs: list, min_angle_deg: float = 20.0) -> int:
    """Count interior vertices along polyline runs whose heading changes by more than min_angle_deg."""
    thr = math.radians(min_angle_deg)
    return sum(count_run_turns(run, thr) for run in runs)


def _poly_orientation_sum(poly: list, res: float, ox: float, oy: float, h: int) -> tuple:
    if not poly or len(poly) < 2:
        return 0.0, 0.0
    grid_v = [((float(wx) - ox) / res, (h - 1) - (float(wy) - oy) / res) for wx, wy in poly]
    sx = sy = 0.0
    n = len(grid_v)
    for i in range(n):
        dx, dy = accum_edge_orient(grid_v, i, n)
        sx, sy = sx + dx, sy + dy
    return sx, sy


def _angle_off_ortho(ang: float, base_th: float) -> float:
    diff = (ang - base_th) % (0.5 * math.pi)
    return min(diff, 0.5 * math.pi - diff)


def _update_best_diag(best_w: float, best_ang, elen: float, ang: float, base_th: float) -> tuple:
    if _angle_off_ortho(ang, base_th) >= math.radians(12.0) and elen > best_w:
        return elen, ang
    return best_w, best_ang


def _scan_diag_edge(gv: list, i: int, n: int, base_th: float, state: tuple) -> tuple:
    dx, dy = gv[(i + 1) % n][0] - gv[i][0], gv[(i + 1) % n][1] - gv[i][1]
    elen = math.hypot(dx, dy)
    best_w, best_ang = _update_best_diag(state[1], state[2], elen, math.atan2(dy, dx) % math.pi, base_th)
    return state[0] + elen, best_w, best_ang


def _dominant_diag_state(gv: list, base_th: float) -> tuple:
    state = (0.0, 0.0, None)
    for i in range(len(gv)):
        state = _scan_diag_edge(gv, i, len(gv), base_th, state)
    return state


def _diag_pick(tot: float, best_w: float, best_ang) -> list:
    if best_ang is None or tot <= 0.0 or best_w < 0.25 * tot:
        return []
    return [best_ang]


def _diagonal_candidate_angles(poly: list, base_th: float, res: float, ox: float, oy: float, h: int) -> list:
    if not poly or len(poly) < 3:
        return []
    gv = [((float(wx) - ox) / res, (h - 1) - (float(wy) - oy) / res) for wx, wy in poly]
    return _diag_pick(*_dominant_diag_state(gv, base_th))


def _room_orthogonal_angles(poly: list, res: float, ox: float, oy: float, h: int) -> list:
    sx, sy = _poly_orientation_sum(poly, res, ox, oy, h)
    base_th = (0.25 * math.atan2(sy, sx)) % (0.5 * math.pi) if (sx * sx + sy * sy) > 1e-6 else 0.0
    if base_th > 0.25 * math.pi:
        base_th -= 0.5 * math.pi
    if abs(base_th) <= math.radians(3.5):
        base_th = 0.0
    return [base_th % math.pi, (base_th + 0.5 * math.pi) % math.pi] + _diagonal_candidate_angles(poly, base_th, res, ox, oy, h)


def _start_or_keep(start, idx: int) -> int:
    return idx if start is None else start


def _step_run_state(runs: list, start, idx: int, val: bool, min_cells: int):
    if val:
        return _start_or_keep(start, idx)
    if run_len_ready(start, idx, min_cells):
        runs.append((start, idx - 1))
    return None


def _extract_runs(line: np.ndarray, min_cells: int = 3) -> list:
    runs, start = [], None
    for idx, val in enumerate(line):
        start = _step_run_state(runs, start, idx, bool(val), min_cells)
    if run_len_ready(start, len(line), min_cells):
        runs.append((start, len(line) - 1))
    return runs


def _adj_leg_cell(leg_blocked: np.ndarray, rr: int, cc: int) -> bool:
    h, w = leg_blocked.shape
    return bool(np.any(leg_blocked[max(0, rr - 1) : min(h, rr + 2), max(0, cc - 1) : min(w, cc + 2)]))


def _trim_leg_ends(rs, cs, a: int, b: int, leg_blocked):
    if leg_blocked is None or (b - a) < 5:
        return a, b, False, False
    a, trim_a = trim_start_if_adj(a, b, rs, cs, leg_blocked, _adj_leg_cell)
    b, trim_b = trim_end_if_adj(b, a, rs, cs, leg_blocked, _adj_leg_cell)
    return a, b, trim_a, trim_b


def _trim_run_endpoints(rs, cs, a: int, b: int, leg_blocked):
    a, b, leg_trim_a, leg_trim_b = _trim_leg_ends(rs, cs, a, b, leg_blocked)
    p0, p1 = (float(rs[a]), float(cs[a])), (float(rs[b]), float(cs[b]))
    rlen = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    if rlen < 0.5:
        return None
    p0, p1, rlen = apply_rlen_trim(p0, p1, rlen, leg_trim_a, leg_trim_b)
    return a, b, p0, p1, rlen


def _compute_lane_v_vals(v_min: float, v_max: float, lane_step: int) -> list:
    span = v_max - v_min
    if span <= 1.0 * float(lane_step):
        return [0.5 * (v_min + v_max)]
    inset = 0.18 * float(lane_step)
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
    ts = np.linspace(0.0, 1.0, steps + 1)
    rr = np.rint(r0 + ts * (r1 - r0)).astype(int)
    cc = np.rint(c0 + ts * (c1 - c0)).astype(int)
    inb = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
    return bool(np.any(mask[rr[inb], cc[inb]]))


def _polyline_len(pts: list) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:]))


def _chain_clear_on_mask(mask: np.ndarray, chain: list) -> bool:
    return all(_line_clear_on_mask(mask, a, b) for a, b in zip(chain[:-1], chain[1:]))


def _chain_both_clear(chain: list, safe_nav, safe_walls) -> bool:
    return _chain_clear_on_mask(safe_nav, chain) and _chain_clear_on_mask(safe_walls, chain)


def _bridge_chain_valid(chain: list, safe_nav, safe_walls, vx: float, vy: float, v0: float, gap_m: float, r_f: float) -> bool:
    if len(chain) < 3 or not _chain_both_clear(chain, safe_nav, safe_walls):
        return False
    return _polyline_len(chain) * r_f <= gap_m + 0.55 and max(abs(pt[1] * vx + pt[0] * vy - v0) for pt in chain) * r_f <= 0.48


def _try_bridge_leg_gap(run_a: dict, run_b: dict, safe_nav, safe_walls, leg_blocked, vx: float, vy: float, v0: float, res: float):
    r_f = max(0.01, float(res))
    gap_m = (run_b["u_a"] - run_a["u_b"]) * r_f
    if not bridge_geom_ok(gap_m, (run_a["rlen"] + run_b["rlen"]) * r_f):
        return None
    if not bridge_endpoints_ok(safe_walls, leg_blocked, run_a["p1"], run_b["p0"], _line_clear_on_mask, _line_hits_mask):
        return None
    chain = _route_on_mask(safe_nav, run_a["p1"], run_b["p0"])
    return chain if _bridge_chain_valid(chain, safe_nav, safe_walls, vx, vy, v0, gap_m, r_f) else None


def _bridge_ready(cur_lane: list, safe_nav, safe_walls, leg_blocked) -> bool:
    return safe_nav is not None and safe_walls is not None and leg_blocked is not None and len(cur_lane) >= 2


def _bridge_leg_gaps_in_lane(cur_lane: list, safe_nav, safe_walls, leg_blocked, vx: float, vy: float, v0: float, res: float) -> list:
    for r in cur_lane:
        r["pts"] = [r["p0"], r["p1"]]
    if not _bridge_ready(cur_lane, safe_nav, safe_walls, leg_blocked):
        return cur_lane
    merged = [cur_lane[0]]
    for nxt in cur_lane[1:]:
        append_bridged_step(merged, nxt, _try_bridge_leg_gap(merged[-1], nxt, safe_nav, safe_walls, leg_blocked, vx, vy, v0, res))
    return merged


def _extract_runs_for_min_cells(cleanable, ux, uy, vx, vy, v_vals, u_samples, min_cells: int, leg_blocked, safe_nav=None, safe_walls=None, res: float = 0.05):
    lane_runs = [
        extract_single_lane(cleanable, ux, uy, vx, vy, li, v0, u_samples, min_cells, leg_blocked, safe_nav, safe_walls, res, _extract_runs, _trim_run_endpoints, _bridge_leg_gaps_in_lane)
        for li, v0 in enumerate(v_vals)
    ]
    return _summarize_lane_runs(lane_runs)


def _is_multi_stub(ln: list, tot: float, max_len: float, res: float) -> bool:
    return len(ln) >= 2 and tot < 0.25 * max_len and max(r["rlen"] for r in ln) * res < 0.25


def _is_stub_outer_lane(ln: list, max_len: float, res: float = 0.05) -> bool:
    if not ln:
        return False
    tot = sum(r["rlen"] for r in ln)
    return _is_multi_stub(ln, tot, max_len, res) or is_single_stub(ln, tot, max_len, res)


def _active_lane_max_len(lane_runs: list) -> float:
    lens = [sum(r["rlen"] for r in ln) for ln in lane_runs if ln]
    return max(lens) if lens else 0.0


def _summarize_lane_runs(lane_runs: list) -> tuple:
    num_runs = covered = 0
    run_len = 0.0
    for ln in lane_runs:
        n_l, c_l, r_l = lane_totals(ln)
        num_runs, covered, run_len = num_runs + n_l, covered + c_l, run_len + r_l
    return lane_runs, num_runs, covered, run_len


def _prune_stub_outer_lanes(lane_runs: list, res: float = 0.05) -> tuple:
    if len(lane_runs) >= 3:
        max_len = _active_lane_max_len(lane_runs)
        clear_if_stub(lane_runs, 0, max_len, res, _is_stub_outer_lane)
        clear_if_stub(lane_runs, len(lane_runs) - 1, max_len, res, _is_stub_outer_lane)
        lane_runs = list(filter(None, lane_runs))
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
    return pair_ep_clear(safe_nav, prev, run, _line_clear_on_mask)


def _match_lane_to_cells(open_cells: list, cur_lane: list, safe_nav: np.ndarray, safe_walls: np.ndarray = None) -> tuple:
    cell_matches = {ci: [] for ci in range(len(open_cells))}
    run_matches = {ri: [] for ri in range(len(cur_lane))}
    for ci, cell in enumerate(open_cells):
        match_cell_all_runs(cell_matches, run_matches, ci, cell, cur_lane, safe_nav, safe_walls, _pair_los_ok)
    return cell_matches, run_matches


def _advance_open_cells(open_cells: list, cur_lane: list, done_cells: list, safe_nav: np.ndarray, safe_walls: np.ndarray = None) -> list:
    cell_matches, run_matches = _match_lane_to_cells(open_cells, cur_lane, safe_nav, safe_walls=safe_walls)
    new_open, extended = [], set()
    for ci, cell in enumerate(open_cells):
        advance_one_open_cell(cell, cell_matches[ci], run_matches, cur_lane, new_open, done_cells, extended)
    new_open.extend([run] for ri, run in enumerate(cur_lane) if ri not in extended)
    return new_open


def _step_decomp_lane(open_cells: list, cur_lane: list, done_cells: list, safe_nav: np.ndarray, safe_walls) -> list:
    if not cur_lane:
        done_cells.extend(open_cells)
        return []
    return _advance_open_cells(open_cells, cur_lane, done_cells, safe_nav, safe_walls=safe_walls)


def _decompose_boustrophedon_cells(lane_runs: list, safe_nav: np.ndarray, safe_walls: np.ndarray = None) -> list:
    open_cells, done_cells = [], []
    for cur_lane in lane_runs:
        open_cells = _step_decomp_lane(open_cells, cur_lane, done_cells, safe_nav, safe_walls)
    done_cells.extend(open_cells)
    return done_cells


def _clamp_ep(ep: tuple, h: int, w: int) -> tuple:
    return (min(h - 1, max(0, int(round(ep[0])))), min(w - 1, max(0, int(round(ep[1])))))


def _cell_endpoints(remaining: list) -> list:
    return [ep for cell in remaining for ep in (cell[0]["p0"], cell[0]["p1"], cell[-1]["p0"], cell[-1]["p1"])]


def _single_cell_all_visible(remaining: list, cur_rc: tuple, safe_nav: np.ndarray, endpoints: list) -> bool:
    return len(remaining) <= 1 and all(_line_clear_on_mask(safe_nav, cur_rc, ep) for ep in endpoints)


def _nav_ep_targets(endpoints: list, safe_nav: np.ndarray, h: int, w: int):
    clamped = [_clamp_ep(ep, h, w) for ep in endpoints]
    return set(filter(safe_nav.__getitem__, clamped)) or None


def _cell_dijkstra_map(remaining: list, cur_rc: tuple, safe_nav: np.ndarray, roi: tuple, res: float = 0.05):
    h, w, endpoints = safe_nav.shape[0], safe_nav.shape[1], _cell_endpoints(remaining)
    if _single_cell_all_visible(remaining, cur_rc, safe_nav, endpoints):
        return None
    return _dijkstra_dist_map(safe_nav, cur_rc, bound_box=roi, targets=_nav_ep_targets(endpoints, safe_nav, h, w), res=res)


def _endpoint_dist(dmap, h: int, w: int, ep: tuple, cur_rc: tuple) -> float:
    gd = grid_ep_dist(dmap, h, w, ep) if dmap is not None else -1.0
    if gd >= 0.0:
        return gd
    return math.hypot(ep[0] - cur_rc[0], ep[1] - cur_rc[1]) + (25.0 if dmap is not None else 0.0)


def _pick_next_cell(remaining: list, dmap, h: int, w: int, cur_rc: tuple, cur_lane_idx) -> tuple:
    best_state = [1e12, None]
    for ci, cell in enumerate(remaining):
        pick_best_cell_seq(best_state, ci, cell, dmap, h, w, cur_rc, cur_lane_idx, _endpoint_dist)
    return best_state[1]


def _order_boustrophedon_cells(done_cells: list, safe_nav: np.ndarray, start_rc: tuple, roi: tuple, res: float = 0.05, exit_rc=None) -> tuple:
    ordered_runs, jump_len, _variants = order_boustrophedon_cells_opt(done_cells, safe_nav, start_rc, roi, res=res, exit_rc=exit_rc)
    return ordered_runs, jump_len


def _brush_covered_cells(cleanable: np.ndarray, runs: list, res: float) -> int:
    rows, cols = np.nonzero(cleanable) if runs else ([], [])
    if len(rows) == 0:
        return 0
    from PIL import Image, ImageDraw
    h, w, br = cleanable.shape[0], cleanable.shape[1], 0.125 / max(0.01, float(res))
    pad = int(math.ceil(br)) + 1
    r0, r1 = max(0, int(rows.min()) - pad), min(h, int(rows.max()) + pad + 1)
    c0, c1 = max(0, int(cols.min()) - pad), min(w, int(cols.max()) + pad + 1)
    im = Image.new("L", (c1 - c0, r1 - r0), 0)
    dr, swath, rad = ImageDraw.Draw(im), max(1, int(math.floor(2.0 * br + 0.5))), max(0, int(round(br)))
    for run in runs:
        draw_run_swath(dr, run, c0, r0, swath, rad)
    return int(np.count_nonzero((np.array(im, dtype=np.uint8) > 127) & cleanable[r0:r1, c0:c1]))


def _pack_lane_eval(ordered_runs: list, variants, num_runs: int, num_cells: int, run_len_sum: float, jump_len: float, swept_cells: int, covered_cells: int, uy: float, ux: float, theta: float) -> dict:
    return {
        "runs": ordered_runs, "variants": variants, "pts": [p for run in ordered_runs for p in run],
        "num_runs": num_runs, "u_turns": max(0, num_runs - 1), "diversion_turns": count_diversion_turns(ordered_runs),
        "num_cells": num_cells, "total_len": run_len_sum + jump_len, "jump_len": jump_len,
        "covered_cells": swept_cells if swept_cells > 0 else covered_cells,
        "angle_deg": round(math.degrees(math.atan2(-uy, ux)) % 180.0, 1),
        "angles": theta,
    }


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
    return _pack_lane_eval(ordered_runs, variants, num_runs, len(done_cells), run_len_sum, jump_len, _brush_covered_cells(cleanable, ordered_runs, res), covered_cells, uy, ux, theta)


def _end_deadhead_m(runs: list, start_rc: tuple, exit_rc: tuple, res: float) -> float:
    return (
        math.hypot(runs[0][0][0] - start_rc[0], runs[0][0][1] - start_rc[1])
        + math.hypot(runs[-1][-1][0] - exit_rc[0], runs[-1][-1][1] - exit_rc[1])
    ) * res


def _corridor_deadhead_m(rcand: dict, start_rc: tuple, exit_rc: tuple, res: float) -> float:
    return _end_deadhead_m(rcand["runs"], start_rc, exit_rc, res) + max(0.0, rcand["jump_len"] * res - rcand["u_turns"] * 0.25)


def _odd_corridor_better(res_odd, res_base: dict, d_base: float, start_rc: tuple, exit_rc: tuple, r_f: float) -> bool:
    if res_odd is None or res_odd["covered_cells"] < 0.90 * res_base["covered_cells"]:
        return False
    return d_base - _corridor_deadhead_m(res_odd, start_rc, exit_rc, r_f) >= 1.5


def _eval_odd_if_needed(res_base: dict, odd_v, cleanable, safe_nav, theta, ux, uy, vx, vy, u_samples, min_run, roi, start_rc, exit_rc, leg_blocked, safe_walls, r_f):
    d_base = _corridor_deadhead_m(res_base, start_rc, exit_rc, r_f)
    if d_base < 1.8:
        return res_base
    res_odd = _eval_lane_v_vals(cleanable, safe_nav, theta, ux, uy, vx, vy, odd_v, u_samples, min_run, roi, start_rc, exit_rc, leg_blocked, safe_walls, r_f)
    return res_odd if _odd_corridor_better(res_odd, res_base, d_base, start_rc, exit_rc, r_f) else res_base


def _maybe_odd_corridor(res_base: dict, cleanable, safe_nav, theta, ux, uy, vx, vy, v_proj, u_proj, u_samples, min_run, roi, start_rc, exit_rc, leg_blocked, safe_walls, r_f):
    if res_base["num_runs"] not in (2, 3) or exit_rc is None:
        return res_base
    odd_v = corridor_odd_v_vals(cleanable, ux, uy, vx, vy, v_proj, u_proj, r_f)
    if odd_v is None:
        return res_base
    return _eval_odd_if_needed(res_base, odd_v, cleanable, safe_nav, theta, ux, uy, vx, vy, u_samples, min_run, roi, start_rc, exit_rc, leg_blocked, safe_walls, r_f)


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
    raw = [
        _plan_stripes_for_angle(cleanable, safe_nav, th, lane_step, start_rc, leg_blocked=leg_blocked, res=res, safe_walls=safe_walls, exit_rc=exit_rc)
        for th in _room_orthogonal_angles(poly, res, ox, oy, h)
    ]
    cands = list(filter(lambda c: bool(c["pts"]), raw))
    return best_stripe_cand(cands, _cand_turn_key) if cands else _empty_stripes_result()
