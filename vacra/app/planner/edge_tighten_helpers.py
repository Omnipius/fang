# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat zero-nesting helpers for planner.edge_tighten (CC<=5, NEST_PEN=0)."""

import math
import numpy as np


def perp_dist_pt(pt, a, b, dx: float, dy: float, length: float) -> float:
    px, py = pt
    if length > 1e-9:
        return abs((px - a[0]) * dy - (py - a[1]) * dx) / length
    return math.hypot(px - a[0], py - a[1])


def dp_step_stack(pts: list, keep: list, stack: list, eps: float, farthest_fn) -> None:
    lo, hi = stack.pop()
    if hi - lo <= 1:
        return
    best_d, best_i = farthest_fn(pts, lo, hi)
    if best_d > eps:
        keep[best_i] = True
        stack.extend(((lo, best_i), (best_i, hi)))


def ortho_seg_pin(pinned: list, a, b, i: int, n: int, min_ortho_cells: float) -> None:
    if (a[0] == b[0] or a[1] == b[1]) and math.hypot(b[0] - a[0], b[1] - a[1]) >= min_ortho_cells:
        pinned[i] = pinned[(i + 1) % n] = True


def advance_to_pin(pins: list, j: int, n: int) -> int:
    while j < n and not pins[j]:
        j += 1
    return j


def step_pinned_ring(ring: list, pins: list, out: list, i: int, eps: float, dp_open_fn) -> int:
    n = len(ring)
    j = advance_to_pin(pins, i + 1, n)
    if j - i > 1:
        out.extend(dp_open_fn([ring[k % n] for k in range(i, j + 1)], eps)[1:-1])
    if j < n:
        out.append(ring[j % n])
    return j


def closed_ring_trim(s: list) -> list:
    if len(s) >= 2 and s[0] == s[-1]:
        return s[:-1]
    return s


def lollipop_step_update(pts: list, pf: list, i: int, step: int, state: list, edge_mask, res: float, ok_fn) -> bool:
    n = len(pts)
    pk, ck = (i + step - 1) % n, (i + step) % n
    if not pf[pk][0]:
        return False
    state[0] += math.hypot(pts[pk][0] - pts[(pk - 1) % n][0], pts[pk][1] - pts[(pk - 1) % n][1])
    state[1] += int(bool(pf[pk][1]))
    tot_arc = (state[0] + math.hypot(pts[ck][0] - pts[pk][0], pts[ck][1] - pts[pk][1])) * res
    if tot_arc > 2.4:
        return False
    neck = math.hypot(pts[ck][0] - pts[i][0], pts[ck][1] - pts[i][1]) * res
    if ok_fn(step, tot_arc, state[1], neck, state[2], edge_mask, pts[i], pts[ck]):
        state[2], state[3] = tot_arc, (i, step)
    return True


def shortcut_step_update(pts: list, can_skip: list, i: int, step: int, state: list, edge_mask, res: float, gain_fn) -> bool:
    n = len(pts)
    pk, ck = (i + step - 1) % n, (i + step) % n
    if not can_skip[pk]:
        return False
    state[0] += math.hypot(pts[pk][0] - pts[(pk - 1) % n][0], pts[pk][1] - pts[(pk - 1) % n][1])
    sd = state[0] + math.hypot(pts[ck][0] - pts[pk][0], pts[ck][1] - pts[pk][1])
    if sd * res > 3.2:
        return False
    cand_gain = gain_fn(pts[i], pts[ck], sd, res, state[1], edge_mask)
    if cand_gain is not None:
        state[1], state[2] = cand_gain, (i, step)
    return True


def update_best_span(best_pair: list, cand_val: float, cand_span) -> None:
    if cand_span is not None:
        best_pair[0], best_pair[1] = cand_val, cand_span


def drop_indices(pts: list, drop: set) -> list:
    return [p for _idx, p in filter(lambda ip: ip[0] not in drop, enumerate(pts))]


def step_divider_expand(cur: np.ndarray, blocked: np.ndarray, zone_free: np.ndarray, nbr8_fn) -> tuple:
    nxt = nbr8_fn(cur) & zone_free
    blocked |= nxt
    return nxt, bool(np.any(nxt))


def wall_line_for_seg(a, b, inside_shift_cells: float, solid_edge_mask: np.ndarray):
    ax, ay, bx, by = float(a[0]), float(a[1]), float(b[0]), float(b[1])
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return None
    nx, ny = dy / length, -dx / length
    mr = int(math.floor(0.5 * (ay + by) - 0.8 * ny))
    mc = int(math.floor(0.5 * (ax + bx) - 0.8 * nx))
    mh, mw = solid_edge_mask.shape
    is_interior = 0 <= mr < mh and 0 <= mc < mw and bool(solid_edge_mask[mr, mc])
    total_in = 0.5 + (0.0 if is_interior else inside_shift_cells)
    return (ax + total_in * nx, ay + total_in * ny, dx / length, dy / length, ax, ay, bx, by)


def append_if_some(out: list, item) -> None:
    if item is not None:
        out.append(item)


def maybe_append_elbow(out: list, a, b, prev_ref, edge_mask: np.ndarray, res: float, angled_fn, elbow_fn) -> None:
    if not angled_fn(b[0] - a[0], b[1] - a[1], res):
        return
    elbow = elbow_fn(a, b, prev_ref, edge_mask)
    append_if_some(out, elbow)


def elbow_candidates(a, b, p_prev) -> tuple:
    in_horiz = abs(a[1] - p_prev[1]) >= abs(a[0] - p_prev[0])
    return ((a[0], b[1]), (b[0], a[1])) if in_horiz else ((b[0], a[1]), (a[0], b[1]))
