# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Wall-aware inward offsetting, divider inset, orthogonal preservation, and leg-detour tightening."""

import math

import numpy as np

from map_cleaner import _dp_simplify_closed
from planner.edge_tighten_helpers import (
    append_if_some, closed_ring_trim, dp_step_stack, drop_indices,
    elbow_candidates, lollipop_step_update, maybe_append_elbow,
    ortho_seg_pin, perp_dist_pt, shortcut_step_update, step_divider_expand,
    step_pinned_ring, update_best_span, wall_line_for_seg,
)
from planner.grid_routing import _line_clear_on_mask


def _dilate_4(mask: np.ndarray) -> np.ndarray:
    p = np.pad(mask, 1, constant_values=False)
    return p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] | mask


def _neighbors_8(mask: np.ndarray) -> np.ndarray:
    p = np.pad(mask, 1, constant_values=False)
    return (
        p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
        | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:]
    )


def _expand_divider_blocked(div_seed: np.ndarray, zone_free: np.ndarray, div_r: int) -> np.ndarray:
    cur, blocked = div_seed.copy(), np.zeros_like(zone_free, dtype=bool)
    step, active = 0, True
    while step < div_r and active:
        cur, active = step_divider_expand(cur, blocked, zone_free, _neighbors_8)
        step += 1
    return blocked


def compute_divider_inset_mask(
    z_mask: np.ndarray, edge_safe_walls: np.ndarray, lane_spacing_m: float, res: float,
) -> tuple:
    """Inset open-floor room dividers into each zone so adjacent divider passes match sweep spacing."""
    div_r = max(1, int(round((float(lane_spacing_m) / max(0.01, float(res)) - 1.0) / 2.0)))
    div_seed = (~z_mask) & edge_safe_walls & _dilate_4(z_mask)
    if not np.any(div_seed):
        return z_mask, np.zeros_like(z_mask, dtype=bool)
    blocked = _expand_divider_blocked(div_seed, z_mask & edge_safe_walls, div_r)
    out = z_mask & (~blocked)
    if not np.any(out & edge_safe_walls):
        return z_mask, np.zeros_like(z_mask, dtype=bool)
    return out, out & _dilate_4(_dilate_4(blocked))


def _update_farthest(best: list, i: int, d: float) -> None:
    if d > best[0]:
        best[0], best[1] = d, i


def _farthest_perp_idx(pts: list, lo: int, hi: int) -> tuple:
    a, b = pts[lo], pts[hi]
    dx, dy = b[0] - a[0], b[1] - a[1]
    length, best = math.hypot(dx, dy), [-1.0, lo]
    for i in range(lo + 1, hi):
        _update_farthest(best, i, perp_dist_pt(pts[i], a, b, dx, dy, length))
    return best[0], best[1]


def _dp_open(pts: list, eps: float) -> list:
    n = len(pts)
    if n <= 2:
        return list(pts)
    keep, stack = [False] * n, [(0, n - 1)]
    keep[0] = keep[-1] = True
    while stack:
        dp_step_stack(pts, keep, stack, eps, _farthest_perp_idx)
    return [pts[i] for i in filter(keep.__getitem__, range(n))]


def _ortho_pins(merged: list, min_ortho_cells: float) -> list:
    n, pinned = len(merged), [False] * len(merged)
    for i in range(n):
        ortho_seg_pin(pinned, merged[i], merged[(i + 1) % n], i, n, min_ortho_cells)
    return pinned


def _simplify_pinned_ring(ring: list, pins: list, eps: float) -> list:
    n, out, i = len(ring), [ring[0]], 0
    while i < n:
        i = step_pinned_ring(ring, pins, out, i, eps, _dp_open)
    return out


def simplify_preserving_ortho(merged: list, eps: float, min_ortho_cells: float) -> list:
    """Simplify only unpinned runs between orthogonal segments >= min_ortho_cells."""
    if len(merged) < 5:
        return list(merged)
    pinned = _ortho_pins(merged, min_ortho_cells)
    if all(pinned):
        return list(merged)
    if not any(pinned):
        return closed_ring_trim(_dp_simplify_closed(merged, eps=eps))
    first = pinned.index(True)
    return _simplify_pinned_ring(merged[first:] + merged[:first], pinned[first:] + pinned[:first], eps)


def _in_bounds_on_mask(mask: np.ndarray, pt, h: int, w: int) -> bool:
    cr, cc = int(round(pt[0])), int(round(pt[1]))
    return 0 <= cr < h and 0 <= cc < w and bool(mask[cr, cc])


def _elbow_clear(edge_mask: np.ndarray, a, b, cand, h: int, w: int) -> bool:
    return (
        _in_bounds_on_mask(edge_mask, cand, h, w)
        and _line_clear_on_mask(edge_mask, a, cand)
        and _line_clear_on_mask(edge_mask, cand, b)
    )


def _pick_clear_elbow(a, b, p_prev, edge_mask: np.ndarray):
    h, w = edge_mask.shape
    hit = next(filter(lambda c: _elbow_clear(edge_mask, a, b, c, h, w), elbow_candidates(a, b, p_prev)), None)
    return (round(hit[0], 3), round(hit[1], 3)) if hit is not None else None


def _is_angled_leg_seg(dr: float, dc: float, res: float) -> bool:
    if math.hypot(dr, dc) * res < 0.14 or min(abs(dr), abs(dc)) * res < 0.045:
        return False
    ang = math.degrees(math.atan2(dr, dc)) % 90.0
    return min(ang, 90.0 - ang) >= 14.0


def _prev_elbow_ref(pts: list, i: int, closed: bool):
    return pts[(i - 1) % len(pts)] if (closed or i > 0) else pts[i]


def _append_corner_and_elbow(out: list, pts: list, i: int, n: int, edge_mask: np.ndarray, res: float, closed: bool) -> None:
    a, b = pts[i], pts[(i + 1) % n]
    out.append(a)
    maybe_append_elbow(out, a, b, _prev_elbow_ref(pts, i, closed), edge_mask, res, _is_angled_leg_seg, _pick_clear_elbow)


def _square_angled_leg_segments(pts: list, edge_mask: np.ndarray, res: float, closed: bool = True) -> list:
    """Replace significant angled segments with clean orthogonal L-elbows when clear on edge_mask."""
    out, n = [], len(pts)
    limit = n if closed else max(0, n - 1)
    for i in range(limit):
        _append_corner_and_elbow(out, pts, i, n, edge_mask, res, closed)
    if not closed and n > 0:
        out.append(pts[-1])
    return out


def build_wall_aware_inward_lines(simp: list, inside_shift_cells: float, mask: np.ndarray, solid_edge_mask: np.ndarray) -> list:
    """Apply full inward wall shift only along solid-wall edges; keep leg arcs at exact erosion radius."""
    m, lines = len(simp), []
    for i in range(m):
        append_if_some(lines, wall_line_for_seg(simp[i], simp[(i + 1) % m], inside_shift_cells, solid_edge_mask))
    return lines


def _pt_leg_flags(
    pt: tuple, solid_dist_m: np.ndarray, leg_dist_m: np.ndarray, wall_offset_m: float, tight_leg_m: float, div_band=None,
) -> tuple:
    h, w = solid_dist_m.shape
    pr = min(h - 1, max(0, int(round(pt[0]))))
    pc = min(w - 1, max(0, int(round(pt[1]))))
    on_div = div_band is not None and bool(div_band[pr, pc])
    non_wall = (not on_div) and float(solid_dist_m[pr, pc]) > wall_offset_m + 0.055
    return non_wall, float(leg_dist_m[pr, pc]) <= tight_leg_m + 0.22


def _lollipop_dims_ok(step: int, tot_arc: float, leg_cnt: int) -> bool:
    return step >= 3 and tot_arc >= 0.45 and leg_cnt >= 0.5 * (step - 1)


def _lollipop_candidate_ok(step: int, tot_arc: float, leg_cnt: int, neck: float, best_arc: float, edge_mask, p0, p1) -> bool:
    if not _lollipop_dims_ok(step, tot_arc, leg_cnt):
        return False
    return neck <= 0.20 and tot_arc > best_arc and _line_clear_on_mask(edge_mask, p0, p1)


def _find_best_lollipop_at(pts: list, pf: list, i: int, edge_mask: np.ndarray, res: float, best_arc: float):
    state, step, limit, ok = [0.0, 0, best_arc, None], 2, min(len(pts) - 2, 24), True
    while step < limit and ok:
        ok = lollipop_step_update(pts, pf, i, step, state, edge_mask, res, _lollipop_candidate_ok)
        step += 1
    return state[2], state[3]


def _drop_span(pts: list, span: tuple) -> list:
    n, (i, step) = len(pts), span
    return drop_indices(pts, {(i + k) % n for k in range(1, step)})


def _best_lollipop_span(pts: list, pf: list, edge_mask: np.ndarray, res: float):
    best_pair = [0.0, None]
    for i in range(len(pts)):
        cand_arc, cand_span = _find_best_lollipop_at(pts, pf, i, edge_mask, res, best_pair[0])
        update_best_span(best_pair, cand_arc, cand_span)
    return best_pair[1]


def _snip_one_lollipop(pts: list, edge_mask: np.ndarray, solid_dist_m, leg_dist_m, wall_offset_m: float, tight_leg_m: float, res: float, div_band):
    if len(pts) < 6:
        return pts, False
    pf = [_pt_leg_flags(p, solid_dist_m, leg_dist_m, wall_offset_m, tight_leg_m, div_band=div_band) for p in pts]
    best_span = _best_lollipop_span(pts, pf, edge_mask, res)
    return (_drop_span(pts, best_span), True) if best_span is not None else (pts, False)


def _snip_pinched_leg_loops(
    pts: list, edge_mask: np.ndarray, solid_dist_m, leg_dist_m, wall_offset_m: float, tight_leg_m: float, res: float, div_band=None,
) -> list:
    it, limit, changed = 0, len(pts) + 2, True
    while it < limit and changed:
        pts, changed = _snip_one_lollipop(pts, edge_mask, solid_dist_m, leg_dist_m, wall_offset_m, tight_leg_m, res, div_band)
        it += 1
    return pts


def _shortcut_gain_if_ok(p0, p1, sd: float, res: float, best_gain: float, edge_mask: np.ndarray):
    dr_s, dc_s = abs(p1[0] - p0[0]) * res, abs(p1[1] - p0[1]) * res
    l_sc = math.hypot(dr_s, dc_s)
    if l_sc > 0.14 and min(dr_s, dc_s) > 0.045:
        return None
    gain = sd * res - l_sc
    if gain > best_gain + 0.02 and _line_clear_on_mask(edge_mask, p0, p1):
        return gain
    return None


def _find_best_shortcut_at(pts: list, can_skip: list, i: int, edge_mask: np.ndarray, res: float, best_gain: float):
    state, step, limit, ok = [0.0, best_gain, None], 2, min(len(pts) - 1, 24), True
    while step < limit and ok:
        ok = shortcut_step_update(pts, can_skip, i, step, state, edge_mask, res, _shortcut_gain_if_ok)
        step += 1
    return state[1], state[2]


def _best_shortcut_span(pts: list, can_skip: list, edge_mask: np.ndarray, res: float):
    best_pair = [0.0, None]
    for i in range(len(pts)):
        cand_gain, cand_span = _find_best_shortcut_at(pts, can_skip, i, edge_mask, res, best_pair[0])
        update_best_span(best_pair, cand_gain, cand_span)
    return best_pair[1]


def _both_flags(pf: list) -> list:
    return [a and b for a, b in pf]


def _rubber_band_one(pts: list, edge_mask: np.ndarray, solid_dist_m, leg_dist_m, wall_offset_m: float, tight_leg_m: float, res: float, div_band):
    if len(pts) < 4:
        return pts, False
    pf = [_pt_leg_flags(p, solid_dist_m, leg_dist_m, wall_offset_m, tight_leg_m, div_band=div_band) for p in pts]
    best_span = _best_shortcut_span(pts, _both_flags(pf), edge_mask, res)
    return (_drop_span(pts, best_span), True) if best_span is not None else (pts, False)


def _rubber_band_leg_detours(
    pts: list, edge_mask: np.ndarray, solid_dist_m, leg_dist_m, wall_offset_m: float, tight_leg_m: float, res: float, div_band=None,
) -> list:
    it, limit, changed = 0, len(pts) + 2, True
    while it < limit and changed:
        pts, changed = _rubber_band_one(pts, edge_mask, solid_dist_m, leg_dist_m, wall_offset_m, tight_leg_m, res, div_band)
        it += 1
    return pts


def _tighten_closed_or_open(ring_rc: list, closed: bool) -> list:
    return list(ring_rc[:-1]) if closed else list(ring_rc)


def tighten_edge_ring(ring_rc: list, edge_mask: np.ndarray, tighten_ctx: dict, res: float) -> list:
    """Snip 360-deg leg lollipops, preserve wall/divider corners, and square angled leg segments."""
    if len(ring_rc) < 5 or tighten_ctx is None:
        return ring_rc
    r_f = max(0.01, float(res))
    closed = math.hypot(ring_rc[0][0] - ring_rc[-1][0], ring_rc[0][1] - ring_rc[-1][1]) < 1.0
    pts = _tighten_closed_or_open(ring_rc, closed)
    sd, ld, div_band = tighten_ctx["solid_dist_m"], tighten_ctx["leg_dist_m"], tighten_ctx.get("div_band")
    wo, tl = float(tighten_ctx["wall_offset_m"]), float(tighten_ctx["tight_leg_m"])
    pts = _snip_pinched_leg_loops(pts, edge_mask, sd, ld, wo, tl, r_f, div_band=div_band)
    pts = _rubber_band_leg_detours(pts, edge_mask, sd, ld, wo, tl, r_f, div_band=div_band)
    pts = _square_angled_leg_segments(pts, edge_mask, r_f, closed=closed)
    return pts + [pts[0]] if (closed and len(pts) >= 3) else pts
