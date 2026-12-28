# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat, zero-nesting helpers for stripe_planner (CC<=5, NEST_PEN=0)."""

import math
import numpy as np


def count_run_turns(run: list, thr: float) -> int:
    prev_ang, turns = None, 0
    for a, b in zip(run[:-1], run[1:]):
        prev_ang, inc = _step_turn_inc(a, b, prev_ang, thr)
        turns += inc
    return turns


def _step_turn_inc(a, b, prev_ang, thr: float) -> tuple:
    dr, dc = b[0] - a[0], b[1] - a[1]
    if dr * dr + dc * dc <= 1e-12:
        return prev_ang, 0
    ang = math.atan2(dr, dc)
    turned = prev_ang is not None and abs((ang - prev_ang + math.pi) % (2.0 * math.pi) - math.pi) > thr
    return ang, int(turned)


def accum_edge_orient(grid_v: list, i: int, n: int) -> tuple:
    c1, r1 = grid_v[i]
    c2, r2 = grid_v[(i + 1) % n]
    el = math.hypot(c2 - c1, r2 - r1)
    if el < 2.0:
        return 0.0, 0.0
    ang = math.atan2(r2 - r1, c2 - c1)
    return el * math.cos(4.0 * ang), el * math.sin(4.0 * ang)


def run_len_ready(start, idx: int, min_cells: int) -> bool:
    return start is not None and (idx - start) >= min_cells


def trim_end_if_adj(b: int, a: int, rs, cs, leg_blocked, adj_fn) -> tuple:
    if (b - a) >= 4 and adj_fn(leg_blocked, int(rs[b]), int(cs[b])):
        return b - 1, True
    return b, False


def trim_start_if_adj(a: int, b: int, rs, cs, leg_blocked, adj_fn) -> tuple:
    if adj_fn(leg_blocked, int(rs[a]), int(cs[a])):
        return a + 1, True
    return a, False


def apply_rlen_trim(p0: tuple, p1: tuple, rlen: float, leg_trim_a: bool, leg_trim_b: bool) -> tuple:
    if rlen < 4.0:
        return p0, p1, rlen
    t_trim, dr_t, dc_t = 0.3 / rlen, p1[0] - p0[0], p1[1] - p0[1]
    p0 = p0 if leg_trim_a else (p0[0] + t_trim * dr_t, p0[1] + t_trim * dc_t)
    p1 = p1 if leg_trim_b else (p1[0] - t_trim * dr_t, p1[1] - t_trim * dc_t)
    return p0, p1, math.hypot(p1[0] - p0[0], p1[1] - p0[1])


def bridge_endpoints_ok(safe_walls, leg_blocked, p1, p0, line_clear_fn, line_hits_fn) -> bool:
    return line_clear_fn(safe_walls, p1, p0) and line_hits_fn(leg_blocked, p1, p0)


def bridge_geom_ok(gap_m: float, len_sum_m: float) -> bool:
    return 0.02 <= gap_m <= 0.70 and len_sum_m >= 0.75


def append_bridged_step(merged: list, nxt: dict, chain) -> None:
    if chain is None:
        merged.append(nxt)
        return
    a = merged[-1]
    a["pts"] = a["pts"] + chain[1:-1] + nxt["pts"]
    a["p1"], a["u_b"] = nxt["p1"], nxt["u_b"]
    a["rlen"] += _poly_len(chain) + nxt["rlen"]
    a["cells"] += nxt["cells"]


def _poly_len(pts: list) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:]))


def build_lane_run_item(cur_lane: list, li: int, rs, cs, u_samples, a: int, b: int, leg_blocked, trim_fn) -> None:
    trimmed = trim_fn(rs, cs, a, b, leg_blocked)
    if trimmed is None:
        return
    ta, tb, p0, p1, rlen = trimmed
    cur_lane.append({"lane_idx": li, "u_a": float(u_samples[ta]), "u_b": float(u_samples[tb]), "p0": p0, "p1": p1, "rlen": rlen, "cells": (tb - ta + 1)})


def extract_single_lane(cleanable, ux, uy, vx, vy, li: int, v0: float, u_samples, min_cells: int, leg_blocked, safe_nav, safe_walls, res: float, extract_fn, trim_fn, bridge_fn) -> list:
    h, w = cleanable.shape
    cs, rs = np.rint(u_samples * ux + v0 * vx).astype(int), np.rint(u_samples * uy + v0 * vy).astype(int)
    inb = (rs >= 0) & (rs < h) & (cs >= 0) & (cs < w)
    line = np.zeros(len(u_samples), dtype=bool)
    line[inb] = cleanable[rs[inb], cs[inb]]
    cur_lane = []
    for a, b in extract_fn(line, min_cells=min_cells):
        build_lane_run_item(cur_lane, li, rs, cs, u_samples, a, b, leg_blocked, trim_fn)
    return bridge_fn(cur_lane, safe_nav, safe_walls, leg_blocked, vx, vy, v0, res)


def lane_totals(ln: list) -> tuple:
    return len(ln), sum(r["cells"] for r in ln), sum(r["rlen"] for r in ln)


def clear_if_stub(lane_runs: list, edge_idx: int, max_len: float, res: float, stub_fn) -> None:
    if stub_fn(lane_runs[edge_idx], max_len, res=res):
        lane_runs[edge_idx] = []


def is_single_stub(ln: list, tot: float, max_len: float, res: float) -> bool:
    return len(ln) == 1 and tot * res <= 0.28 and tot < 0.12 * max_len


def match_cell_to_run(cell_matches: dict, run_matches: dict, ci: int, prev: dict, ri: int, run: dict, safe_nav, safe_walls, los_fn) -> None:
    if min(prev["u_b"], run["u_b"]) < max(prev["u_a"], run["u_a"]) - 2.0:
        return
    if los_fn(safe_nav, prev, run, safe_walls=safe_walls):
        cell_matches[ci].append(ri)
        run_matches[ri].append(ci)


def match_cell_all_runs(cell_matches: dict, run_matches: dict, ci: int, cell: list, cur_lane: list, safe_nav, safe_walls, los_fn) -> None:
    prev = cell[-1]
    for ri, run in enumerate(cur_lane):
        match_cell_to_run(cell_matches, run_matches, ci, prev, ri, run, safe_nav, safe_walls, los_fn)


def advance_one_open_cell(cell: list, ms: list, run_matches: dict, cur_lane: list, new_open: list, done_cells: list, extended: set) -> None:
    if len(ms) == 1 and len(run_matches[ms[0]]) == 1:
        cell.append(cur_lane[ms[0]])
        new_open.append(cell)
        extended.add(ms[0])
    else:
        done_cells.append(cell)


def pick_best_ep_for_seq(best_state: list, ci: int, seq: list, dmap, h: int, w: int, cur_rc: tuple, lane_pen: float, ep_dist_fn) -> None:
    first = seq[0]
    c0 = ep_dist_fn(dmap, h, w, first["p0"], cur_rc) + lane_pen
    c1 = ep_dist_fn(dmap, h, w, first["p1"], cur_rc) + lane_pen
    cost, rev = (c0, False) if c0 <= c1 else (c1, True)
    if cost < best_state[0]:
        best_state[0], best_state[1] = cost, (ci, seq, rev)


def pick_best_cell_seq(best_state: list, ci: int, cell: list, dmap, h: int, w: int, cur_rc: tuple, cur_lane_idx, ep_dist_fn) -> None:
    rev_cell = list(reversed(cell))
    pen0 = 0.0 if cur_lane_idx is None else 2.2 * abs(cell[0]["lane_idx"] - cur_lane_idx)
    pen1 = 0.0 if cur_lane_idx is None else 2.2 * abs(rev_cell[0]["lane_idx"] - cur_lane_idx)
    pick_best_ep_for_seq(best_state, ci, cell, dmap, h, w, cur_rc, pen0, ep_dist_fn)
    pick_best_ep_for_seq(best_state, ci, rev_cell, dmap, h, w, cur_rc, pen1, ep_dist_fn)


def draw_run_swath(dr, run: list, c0: int, r0: int, swath: int, rad: int) -> None:
    for p0, p1 in zip(run[:-1], run[1:]):
        _draw_seg_swath(dr, p0, p1, c0, r0, swath, rad)


def _draw_seg_swath(dr, p0: tuple, p1: tuple, c0: int, r0: int, swath: int, rad: int) -> None:
    x0, y0 = float(p0[1]) - c0, float(p0[0]) - r0
    x1, y1 = float(p1[1]) - c0, float(p1[0]) - r0
    dr.line([(x0, y0), (x1, y1)], fill=255, width=swath)
    if rad > 0:
        dr.ellipse([x0 - rad, y0 - rad, x0 + rad, y0 + rad], fill=255)
        dr.ellipse([x1 - rad, y1 - rad, x1 + rad, y1 + rad], fill=255)


def pair_ep_clear(safe_nav: np.ndarray, prev: dict, run: dict, clear_fn) -> bool:
    direct = clear_fn(safe_nav, prev["p0"], run["p0"]) and clear_fn(safe_nav, prev["p1"], run["p1"])
    crossed = clear_fn(safe_nav, prev["p0"], run["p1"]) and clear_fn(safe_nav, prev["p1"], run["p0"])
    return direct or crossed


def grid_ep_dist(dmap, h: int, w: int, ep: tuple) -> float:
    er, ec = int(round(ep[0])), int(round(ep[1]))
    return float(dmap[er, ec]) if (0 <= er < h and 0 <= ec < w and math.isfinite(dmap[er, ec])) else -1.0


def best_stripe_cand(cands: list, turn_key_fn) -> dict:
    max_cov = max(c["covered_cells"] for c in cands)
    return min((c for c in cands if c["covered_cells"] >= 0.85 * max_cov), key=turn_key_fn)
