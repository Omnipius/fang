# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat, zero-nesting helpers for polygon regularization (CC<=5, NEST_PEN=0)."""

import math


def axis_ripple_bounds(res: float) -> tuple:
    d_perp_max = 1.05 if res >= 0.035 else 0.65
    along_lo = 0.20 / res
    along_hi = (1.20 if res >= 0.035 else 0.70) / res
    span_max = 3.0 if res >= 0.035 else max(1.0, 0.025 / res)
    return d_perp_max, along_lo, along_hi, span_max


def mids_within_perp(mids: list, perp: int, mid_perp: float, d_perp_max: float) -> bool:
    return all(abs(m[perp] - mid_perp) <= d_perp_max for m in mids)


def drop_span_indices(p: list, i: int, span: int) -> list:
    n = len(p)
    drop = {(i + k) % n for k in range(span)}
    return [pt for idx, pt in enumerate(p) if idx not in drop]


def is_cardinal_pair(ax_prev: str, ax_next: str) -> bool:
    return ax_prev == ax_next and ax_prev in ("H", "V")


def step_1px_aligned(p_b, p_c, along: int, perp: int) -> bool:
    return abs(p_c[perp] - p_b[perp]) <= 1.05 and abs(p_c[along] - p_b[along]) <= 0.5


def maybe_add_loop(edges: dict, used: set, polys: list, start: tuple, n0: tuple, walk_fn) -> None:
    if (start, n0) in used:
        return
    loop = walk_fn(edges, used, start, n0)
    if len(loop) >= 4:
        polys.append(loop)


def trace_start_loops(edges: dict, used: set, polys: list, start: tuple, nxts: list, walk_fn) -> None:
    for n0 in nxts:
        maybe_add_loop(edges, used, polys, start, n0, walk_fn)


def pick_unused_next_edge(edges: dict, used: set, prev: tuple, cur: tuple, sharp_fn):
    cands = [p for p in edges.get(cur, []) if (cur, p) not in used]
    if not cands:
        return None
    return cands[0] if len(cands) == 1 else sharp_fn(prev, cur, cands)


def is_collinear_pt(pp, pc, pn) -> bool:
    v1x, v1y = pc[0] - pp[0], pc[1] - pp[1]
    v2x, v2y = pn[0] - pc[0], pn[1] - pc[1]
    l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
    if l1 <= 0.1 or l2 <= 0.1:
        return False
    return abs(v1x * v2y - v1y * v2x) / (l1 * l2) < 0.05 and (v1x * v2x + v1y * v2y) / (l1 * l2) > 0.9


def close_pt_to_last(out: list, pc) -> bool:
    return bool(out) and math.hypot(pc[0] - out[-1][0], pc[1] - out[-1][1]) < 0.7


def snap_if_not_arc(p: list, arc_flags: list, i: int, tol_deg: float, res: float, snap_fn) -> None:
    if not arc_flags[i]:
        snap_fn(p, i, tol_deg, res)


def arc_turns_ok(turns: list, same_sign_fn) -> bool:
    return all(12.0 <= abs(t) <= 62.0 for t in turns) and same_sign_fn(turns)


def _try_ripple_at_i(p: list, i: int, span: int, res: float, arc_fn, try_fn):
    return None if arc_fn(p, i, res) else try_fn(p, i, span, res)


def ripple_pass_for_span(p: list, span: int, res: float, arc_fn, try_fn):
    i, n, collapsed = 0, len(p), None
    while i < n and collapsed is None:
        collapsed = _try_ripple_at_i(p, i, span, res, arc_fn, try_fn)
        i += 1
    return collapsed


def diag_single_cardinal_ok(ax_prev: str, ax_next: str, seg_len: float, max_diag: float) -> bool:
    return seg_len <= max_diag * 0.85 and (ax_prev in ("H", "V") or ax_next in ("H", "V"))


def _try_blip_at_i(p: list, i: int, n: int, span: int, res: float, arc_fn, try_fn):
    if any(arc_fn(p, (i + d) % n, res) for d in (-1, 0, 1)):
        return None
    return try_fn(p, i, span, res)


def blip_pass_for_span(p: list, span: int, res: float, arc_fn, try_fn):
    n = len(p)
    if n - span < 4:
        return None
    i, nxt = 0, None
    while i < n and nxt is None:
        nxt = _try_blip_at_i(p, i, n, span, res, arc_fn, try_fn)
        i += 1
    return nxt


def apply_1px_step(p_a, p_b, p_c, p_d, perp: int, keep_first: bool) -> None:
    if keep_first:
        p_c[perp] = p_d[perp] = p_b[perp]
    else:
        p_a[perp] = p_b[perp] = p_c[perp]


def step_diag_once(out: list, pts: list, arc_flags: list, i: int, n: int, touched_zero: bool, res: float, act_fn, apply_fn) -> tuple:
    act = act_fn(pts, arc_flags, i, n, touched_zero, res)
    if act is None:
        out.append(pts[i])
        return i + 1, False, touched_zero
    apply_fn(out, act[0], i == n - 1, act[1])
    return i + (2 if act[1] else 1), True, (touched_zero or i == 0)


def regularize_fine_passes(pts: list, res: float, tol_deg: float, snap_fn, ripples_fn, diags_fn, flatten_fn, blips_fn, straight_fn, axis_fn, arc_fn, clean_fn) -> list:
    pts = ripples_fn(snap_fn(pts, tol_deg, res), tol_deg, res)
    pts = diags_fn(flatten_fn(blips_fn(pts, res), res), res, 4)
    pts = straight_fn(pts, res, axis_fn, arc_fn, clean_fn)
    pts = diags_fn(snap_fn(blips_fn(pts, res), tol_deg, res), res, 4)
    pts = straight_fn(pts, res, axis_fn, arc_fn, clean_fn)
    return diags_fn(snap_fn(blips_fn(pts, res), tol_deg, res), res, 4)


def round_poly_pts(pts: list) -> list:
    return [(int(round(x)), int(round(y))) for x, y in pts]
