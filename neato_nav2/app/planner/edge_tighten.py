# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Wall-aware inward offsetting, pinched leg-lollipop snipping, and leg-detour tightening."""

import math

import numpy as np

from planner.grid_routing import _line_clear_on_mask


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


def _pt_leg_flags(pt: tuple, solid_dist_m: np.ndarray, leg_dist_m: np.ndarray, wall_offset_m: float, tight_leg_m: float) -> tuple:
    h, w = solid_dist_m.shape
    pr = min(h - 1, max(0, int(round(pt[0]))))
    pc = min(w - 1, max(0, int(round(pt[1]))))
    return float(solid_dist_m[pr, pc]) > wall_offset_m + 0.055, float(leg_dist_m[pr, pc]) <= tight_leg_m + 0.22


def _is_leg_pinch_corner(pts: list, k: int, leg_dist_m: np.ndarray, tight_leg_m: float, dot_thr: float = -0.15) -> bool:
    h, w = leg_dist_m.shape
    pr = min(h - 1, max(0, int(round(pts[k][0]))))
    pc = min(w - 1, max(0, int(round(pts[k][1]))))
    if float(leg_dist_m[pr, pc]) > tight_leg_m + 0.14:
        return False
    n = len(pts)
    a, b, c = pts[(k - 1) % n], pts[k], pts[(k + 1) % n]
    v1 = (b[0] - a[0], b[1] - a[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    l1, l2 = math.hypot(*v1), math.hypot(*v2)
    return l1 > 1e-3 and l2 > 1e-3 and (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2) < dot_thr


def _find_best_lollipop_at(pts: list, pf: list, i: int, edge_mask: np.ndarray, res: float, best_arc: float):
    n = len(pts)
    arc = 0.0
    non_wall_leg = 0
    best_span = None
    for step in range(2, min(n - 2, 24)):
        pk, ck = (i + step - 1) % n, (i + step) % n
        arc += math.hypot(pts[pk][0] - pts[(pk - 1) % n][0], pts[pk][1] - pts[(pk - 1) % n][1])
        if pf[pk][0] and pf[pk][1]:
            non_wall_leg += 1
        tot_arc = (arc + math.hypot(pts[ck][0] - pts[pk][0], pts[ck][1] - pts[pk][1])) * res
        if tot_arc > 2.4:
            break
        if step >= 3 and tot_arc >= 0.45 and non_wall_leg >= 0.5 * (step - 1):
            neck = math.hypot(pts[ck][0] - pts[i][0], pts[ck][1] - pts[i][1]) * res
            if neck <= 0.20 and tot_arc > best_arc and _line_clear_on_mask(edge_mask, pts[i], pts[ck]):
                best_arc, best_span = tot_arc, (i, step)
    return best_arc, best_span


def _drop_span(pts: list, span: tuple) -> list:
    n = len(pts)
    i, step = span
    drop = {(i + k) % n for k in range(1, step)}
    return [p for idx, p in enumerate(pts) if idx not in drop]


def _snip_pinched_leg_loops(pts: list, edge_mask: np.ndarray, solid_dist_m, leg_dist_m, wall_offset_m: float, tight_leg_m: float, res: float) -> list:
    for _ in range(len(pts) + 2):
        n = len(pts)
        if n < 6:
            break
        pf = [_pt_leg_flags(p, solid_dist_m, leg_dist_m, wall_offset_m, tight_leg_m) for p in pts]
        best_arc, best_span = 0.0, None
        for i in range(n):
            cand_arc, cand_span = _find_best_lollipop_at(pts, pf, i, edge_mask, res, best_arc)
            if cand_span is not None:
                best_arc, best_span = cand_arc, cand_span
        if best_span is None:
            break
        pts = _drop_span(pts, best_span)
    return pts


def _split_long_edges_near_hairpins(pts: list, leg_dist_m: np.ndarray, tight_leg_m: float, res: float) -> list:
    n = len(pts)
    hp = [_is_leg_pinch_corner(pts, k, leg_dist_m, tight_leg_m) for k in range(n)]
    if not any(hp):
        return pts
    step_c = 0.26 / max(0.01, res)
    out = []
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        out.append(a)
        if length > 1.35 * step_c:
            if hp[i]:
                t = step_c / length
                out.append((round(a[0] + t * (b[0] - a[0]), 3), round(a[1] + t * (b[1] - a[1]), 3)))
            if hp[(i + 1) % n] and (not hp[i] or length > 2.4 * step_c):
                t = 1.0 - step_c / length
                out.append((round(a[0] + t * (b[0] - a[0]), 3), round(a[1] + t * (b[1] - a[1]), 3)))
    return out


def _find_best_shortcut_at(pts: list, can_skip: list, i: int, edge_mask: np.ndarray, res: float, best_gain: float):
    n = len(pts)
    det = 0.0
    best_span = None
    for step in range(2, min(n - 1, 24)):
        pk, ck = (i + step - 1) % n, (i + step) % n
        if not can_skip[pk]:
            break
        det += math.hypot(pts[pk][0] - pts[(pk - 1) % n][0], pts[pk][1] - pts[(pk - 1) % n][1])
        sd = det + math.hypot(pts[ck][0] - pts[pk][0], pts[ck][1] - pts[pk][1])
        if sd * res > 3.2:
            break
        gain = (sd - math.hypot(pts[ck][0] - pts[i][0], pts[ck][1] - pts[i][1])) * res
        if gain > best_gain + 0.02 and _line_clear_on_mask(edge_mask, pts[i], pts[ck]):
            best_gain, best_span = gain, (i, step)
    return best_gain, best_span


def _rubber_band_leg_detours(pts: list, edge_mask: np.ndarray, solid_dist_m, leg_dist_m, wall_offset_m: float, tight_leg_m: float, res: float) -> list:
    for _ in range(len(pts) + 2):
        n = len(pts)
        if n < 4:
            break
        pf = [_pt_leg_flags(p, solid_dist_m, leg_dist_m, wall_offset_m, tight_leg_m) for p in pts]
        can_skip = [
            (pf[k][0] and pf[k][1]) or _is_leg_pinch_corner(pts, k, leg_dist_m, tight_leg_m)
            for k in range(n)
        ]
        best_gain, best_span = 0.0, None
        for i in range(n):
            cand_gain, cand_span = _find_best_shortcut_at(pts, can_skip, i, edge_mask, res, best_gain)
            if cand_span is not None:
                best_gain, best_span = cand_gain, cand_span
        if best_span is None:
            break
        pts = _drop_span(pts, best_span)
    return pts


def tighten_edge_ring(ring_rc: list, edge_mask: np.ndarray, tighten_ctx: dict, res: float) -> list:
    """Snip 360-deg leg lollipops and tighten non-wall leg detours while keeping wall segments flush."""
    if len(ring_rc) < 5 or tighten_ctx is None:
        return ring_rc
    r_f = max(0.01, float(res))
    closed = math.hypot(ring_rc[0][0] - ring_rc[-1][0], ring_rc[0][1] - ring_rc[-1][1]) < 1.0
    pts = list(ring_rc[:-1]) if closed else list(ring_rc)
    sd, ld = tighten_ctx["solid_dist_m"], tighten_ctx["leg_dist_m"]
    wo, tl = float(tighten_ctx["wall_offset_m"]), float(tighten_ctx["tight_leg_m"])
    pts = _snip_pinched_leg_loops(pts, edge_mask, sd, ld, wo, tl, r_f)
    pts = _split_long_edges_near_hairpins(pts, ld, tl, r_f)
    pts = _rubber_band_leg_detours(pts, edge_mask, sd, ld, wo, tl, r_f)
    return pts + [pts[0]] if (closed and len(pts) >= 3) else pts
