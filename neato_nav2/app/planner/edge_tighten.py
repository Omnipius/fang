# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Wall-aware inward offsetting, divider inset, orthogonal preservation, and leg-detour tightening."""

import math

import numpy as np

from map_cleaner import _dp_simplify_closed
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


def compute_divider_inset_mask(
    z_mask: np.ndarray, edge_safe_walls: np.ndarray, lane_spacing_m: float, res: float,
) -> tuple:
    """Inset open-floor room dividers into each zone so adjacent divider passes match sweep spacing."""
    div_r = max(1, int(round((float(lane_spacing_m) / max(0.01, float(res)) - 1.0) / 2.0)))
    div_seed = (~z_mask) & edge_safe_walls & _dilate_4(z_mask)
    if not np.any(div_seed):
        return z_mask, np.zeros_like(z_mask, dtype=bool)
    cur = div_seed.copy()
    blocked = np.zeros_like(z_mask, dtype=bool)
    zone_free = z_mask & edge_safe_walls
    for _ in range(div_r):
        nxt = _neighbors_8(cur) & zone_free
        blocked |= nxt
        cur = nxt
        if not np.any(cur):
            break
    out = z_mask & (~blocked)
    if not np.any(out & edge_safe_walls):
        return z_mask, np.zeros_like(z_mask, dtype=bool)
    div_band = out & _dilate_4(_dilate_4(blocked))
    return out, div_band


def _farthest_perp_idx(pts: list, lo: int, hi: int) -> tuple:
    a, b = pts[lo], pts[hi]
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    best_d, best_i = -1.0, lo
    for i in range(lo + 1, hi):
        px, py = pts[i]
        d = abs((px - a[0]) * dy - (py - a[1]) * dx) / length if length > 1e-9 else math.hypot(px - a[0], py - a[1])
        if d > best_d:
            best_d, best_i = d, i
    return best_d, best_i


def _dp_open(pts: list, eps: float) -> list:
    n = len(pts)
    if n <= 2:
        return list(pts)
    keep, stack = [False] * n, [(0, n - 1)]
    keep[0] = keep[-1] = True
    while stack:
        lo, hi = stack.pop()
        if hi - lo <= 1:
            continue
        best_d, best_i = _farthest_perp_idx(pts, lo, hi)
        if best_d > eps:
            keep[best_i] = True
            stack.extend(((lo, best_i), (best_i, hi)))
    return [pts[i] for i in range(n) if keep[i]]


def _ortho_pins(merged: list, min_ortho_cells: float) -> list:
    n = len(merged)
    pinned = [False] * n
    for i in range(n):
        a, b = merged[i], merged[(i + 1) % n]
        if (a[0] == b[0] or a[1] == b[1]) and math.hypot(b[0] - a[0], b[1] - a[1]) >= min_ortho_cells:
            pinned[i] = pinned[(i + 1) % n] = True
    return pinned


def _simplify_pinned_ring(ring: list, pins: list, eps: float) -> list:
    n = len(ring)
    out = [ring[0]]
    i = 0
    while i < n:
        j = i + 1
        while j < n and not pins[j]:
            j += 1
        if j - i > 1:
            out.extend(_dp_open([ring[k % n] for k in range(i, j + 1)], eps)[1:-1])
        if j < n:
            out.append(ring[j % n])
        i = j
    return out


def simplify_preserving_ortho(merged: list, eps: float, min_ortho_cells: float) -> list:
    """Simplify only unpinned runs between orthogonal segments >= min_ortho_cells."""
    n = len(merged)
    if n < 5:
        return list(merged)
    pinned = _ortho_pins(merged, min_ortho_cells)
    if all(pinned):
        return list(merged)
    if not any(pinned):
        s = _dp_simplify_closed(merged, eps=eps)
        return s[:-1] if (len(s) >= 2 and s[0] == s[-1]) else s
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
    in_horiz = abs(a[1] - p_prev[1]) >= abs(a[0] - p_prev[0])
    cands = ((a[0], b[1]), (b[0], a[1])) if in_horiz else ((b[0], a[1]), (a[0], b[1]))
    h, w = edge_mask.shape
    for cand in cands:
        if _elbow_clear(edge_mask, a, b, cand, h, w):
            return (round(cand[0], 3), round(cand[1], 3))
    return None


def _is_angled_leg_seg(dr: float, dc: float, res: float) -> bool:
    if math.hypot(dr, dc) * res < 0.14 or min(abs(dr), abs(dc)) * res < 0.045:
        return False
    ang = math.degrees(math.atan2(dr, dc)) % 90.0
    return min(ang, 90.0 - ang) >= 14.0


def _prev_elbow_ref(pts: list, i: int, closed: bool):
    return pts[(i - 1) % len(pts)] if (closed or i > 0) else pts[i]


def _square_angled_leg_segments(pts: list, edge_mask: np.ndarray, res: float, closed: bool = True) -> list:
    """Replace significant angled segments with clean orthogonal L-elbows when clear on edge_mask."""
    out, n = [], len(pts)
    for i in range(n if closed else max(0, n - 1)):
        a, b = pts[i], pts[(i + 1) % n]
        out.append(a)
        if not _is_angled_leg_seg(b[0] - a[0], b[1] - a[1], res):
            continue
        elbow = _pick_clear_elbow(a, b, _prev_elbow_ref(pts, i, closed), edge_mask)
        if elbow is not None:
            out.append(elbow)
    if not closed and n > 0:
        out.append(pts[-1])
    return out


def build_wall_aware_inward_lines(simp: list, inside_shift_cells: float, mask: np.ndarray, solid_edge_mask: np.ndarray) -> list:
    """Apply full inward wall shift only along solid-wall edges; keep leg arcs at exact erosion radius."""
    m = len(simp)
    mh, mw = mask.shape
    lines = []
    for i in range(m):
        ax, ay = float(simp[i][0]), float(simp[i][1])
        bx, by = float(simp[(i + 1) % m][0]), float(simp[(i + 1) % m][1])
        dx, dy = bx - ax, by - ay
        length = math.hypot(dx, dy)
        if length < 1e-6:
            continue
        nx, ny = dy / length, -dx / length
        mr = int(math.floor(0.5 * (ay + by) - 0.8 * ny))
        mc = int(math.floor(0.5 * (ax + bx) - 0.8 * nx))
        is_wall = not (0 <= mr < mh and 0 <= mc < mw and bool(solid_edge_mask[mr, mc]))
        total_in = 0.5 + (inside_shift_cells if is_wall else 0.0)
        lines.append((ax + total_in * nx, ay + total_in * ny, dx / length, dy / length, ax, ay, bx, by))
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


def _lollipop_candidate_ok(step: int, tot_arc: float, leg_cnt: int, neck: float, best_arc: float, edge_mask, p0, p1) -> bool:
    return step >= 3 and tot_arc >= 0.45 and leg_cnt >= 0.5 * (step - 1) and neck <= 0.20 and tot_arc > best_arc and _line_clear_on_mask(edge_mask, p0, p1)


def _find_best_lollipop_at(pts: list, pf: list, i: int, edge_mask: np.ndarray, res: float, best_arc: float):
    n, arc, non_wall_leg, best_span = len(pts), 0.0, 0, None
    for step in range(2, min(n - 2, 24)):
        pk, ck = (i + step - 1) % n, (i + step) % n
        if not pf[pk][0]:
            break
        arc += math.hypot(pts[pk][0] - pts[(pk - 1) % n][0], pts[pk][1] - pts[(pk - 1) % n][1])
        non_wall_leg += int(bool(pf[pk][1]))
        tot_arc = (arc + math.hypot(pts[ck][0] - pts[pk][0], pts[ck][1] - pts[pk][1])) * res
        if tot_arc > 2.4:
            break
        if _lollipop_candidate_ok(step, tot_arc, non_wall_leg, math.hypot(pts[ck][0] - pts[i][0], pts[ck][1] - pts[i][1]) * res, best_arc, edge_mask, pts[i], pts[ck]):
            best_arc, best_span = tot_arc, (i, step)
    return best_arc, best_span


def _drop_span(pts: list, span: tuple) -> list:
    n = len(pts)
    i, step = span
    drop = {(i + k) % n for k in range(1, step)}
    return [p for idx, p in enumerate(pts) if idx not in drop]


def _snip_pinched_leg_loops(
    pts: list, edge_mask: np.ndarray, solid_dist_m, leg_dist_m, wall_offset_m: float, tight_leg_m: float, res: float, div_band=None,
) -> list:
    for _ in range(len(pts) + 2):
        n = len(pts)
        if n < 6:
            break
        pf = [_pt_leg_flags(p, solid_dist_m, leg_dist_m, wall_offset_m, tight_leg_m, div_band=div_band) for p in pts]
        best_arc, best_span = 0.0, None
        for i in range(n):
            cand_arc, cand_span = _find_best_lollipop_at(pts, pf, i, edge_mask, res, best_arc)
            if cand_span is not None:
                best_arc, best_span = cand_arc, cand_span
        if best_span is None:
            break
        pts = _drop_span(pts, best_span)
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
    n, det, best_span = len(pts), 0.0, None
    for step in range(2, min(n - 1, 24)):
        pk, ck = (i + step - 1) % n, (i + step) % n
        if not can_skip[pk]:
            break
        det += math.hypot(pts[pk][0] - pts[(pk - 1) % n][0], pts[pk][1] - pts[(pk - 1) % n][1])
        sd = det + math.hypot(pts[ck][0] - pts[pk][0], pts[ck][1] - pts[pk][1])
        if sd * res > 3.2:
            break
        cand_gain = _shortcut_gain_if_ok(pts[i], pts[ck], sd, res, best_gain, edge_mask)
        if cand_gain is not None:
            best_gain, best_span = cand_gain, (i, step)
    return best_gain, best_span


def _best_shortcut_span(pts: list, can_skip: list, edge_mask: np.ndarray, res: float):
    best_gain, best_span = 0.0, None
    for i in range(len(pts)):
        cand_gain, cand_span = _find_best_shortcut_at(pts, can_skip, i, edge_mask, res, best_gain)
        if cand_span is not None:
            best_gain, best_span = cand_gain, cand_span
    return best_span


def _rubber_band_leg_detours(
    pts: list, edge_mask: np.ndarray, solid_dist_m, leg_dist_m, wall_offset_m: float, tight_leg_m: float, res: float, div_band=None,
) -> list:
    for _ in range(len(pts) + 2):
        if len(pts) < 4:
            break
        pf = [_pt_leg_flags(p, solid_dist_m, leg_dist_m, wall_offset_m, tight_leg_m, div_band=div_band) for p in pts]
        best_span = _best_shortcut_span(pts, [a and b for a, b in pf], edge_mask, res)
        if best_span is None:
            break
        pts = _drop_span(pts, best_span)
    return pts


def tighten_edge_ring(ring_rc: list, edge_mask: np.ndarray, tighten_ctx: dict, res: float) -> list:
    """Snip 360-deg leg lollipops, preserve wall/divider corners, and square angled leg segments."""
    if len(ring_rc) < 5 or tighten_ctx is None:
        return ring_rc
    r_f = max(0.01, float(res))
    closed = math.hypot(ring_rc[0][0] - ring_rc[-1][0], ring_rc[0][1] - ring_rc[-1][1]) < 1.0
    pts = list(ring_rc[:-1]) if closed else list(ring_rc)
    sd, ld = tighten_ctx["solid_dist_m"], tighten_ctx["leg_dist_m"]
    wo, tl = float(tighten_ctx["wall_offset_m"]), float(tighten_ctx["tight_leg_m"])
    div_band = tighten_ctx.get("div_band")
    pts = _snip_pinched_leg_loops(pts, edge_mask, sd, ld, wo, tl, r_f, div_band=div_band)
    pts = _rubber_band_leg_detours(pts, edge_mask, sd, ld, wo, tl, r_f, div_band=div_band)
    pts = _square_angled_leg_segments(pts, edge_mask, r_f, closed=closed)
    return pts + [pts[0]] if (closed and len(pts) >= 3) else pts
