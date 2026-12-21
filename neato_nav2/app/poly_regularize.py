# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Polygon boundary tracing, Douglas-Peucker simplification, and orthogonal regularization."""

import math

import numpy as np


def _collect_boundary_edges(mask: np.ndarray) -> dict:
    h, w = mask.shape
    edges = {}
    ys, xs = np.where(mask)
    for y_np, x_np in zip(ys.tolist(), xs.tolist()):
        y, x = int(y_np), int(x_np)
        if y == 0 or not mask[y - 1, x]:
            edges.setdefault((x, y), []).append((x + 1, y))
        if x == w - 1 or not mask[y, x + 1]:
            edges.setdefault((x + 1, y), []).append((x + 1, y + 1))
        if y == h - 1 or not mask[y + 1, x]:
            edges.setdefault((x + 1, y + 1), []).append((x, y + 1))
        if x == 0 or not mask[y, x - 1]:
            edges.setdefault((x, y + 1), []).append((x, y))
    return edges


def _pick_sharpest_right(prev: tuple, cur: tuple, cands: list) -> tuple:
    vx, vy = cur[0] - prev[0], cur[1] - prev[1]
    return max(
        cands,
        key=lambda p: math.atan2(
            vx * (p[1] - cur[1]) - vy * (p[0] - cur[0]),
            vx * (p[0] - cur[0]) + vy * (p[1] - cur[1]),
        ),
    )


def _walk_edge_loop(edges: dict, used: set, start: tuple, n0: tuple) -> list:
    loop = [start]
    prev, cur = start, n0
    used.add((start, n0))
    while cur != start:
        loop.append(cur)
        cands = [p for p in edges.get(cur, []) if (cur, p) not in used]
        if not cands:
            break
        nxt = cands[0] if len(cands) == 1 else _pick_sharpest_right(prev, cur, cands)
        used.add((cur, nxt))
        prev, cur = cur, nxt
    return loop


def _trace_boundary_polygons(mask: np.ndarray) -> list:
    edges = _collect_boundary_edges(mask)
    polys = []
    used = set()
    for start, nxts in list(edges.items()):
        for n0 in nxts:
            if (start, n0) in used:
                continue
            loop = _walk_edge_loop(edges, used, start, n0)
            if len(loop) >= 4:
                polys.append(loop)
    return polys


def _pt_seg_dist(px: float, py: float, ax: float, ay: float, vx: float, vy: float, v2: float) -> float:
    if v2 < 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / v2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _dp_open(seg: list, eps: float) -> list:
    if len(seg) <= 2:
        return seg
    ax, ay = seg[0]
    vx, vy = seg[-1][0] - ax, seg[-1][1] - ay
    v2 = vx * vx + vy * vy
    bi, bd = 0, -1.0
    for i in range(1, len(seg) - 1):
        d = _pt_seg_dist(seg[i][0], seg[i][1], ax, ay, vx, vy, v2)
        if d > bd:
            bd, bi = d, i
    if bd > eps:
        return _dp_open(seg[: bi + 1], eps)[:-1] + _dp_open(seg[bi:], eps)
    return [seg[0], seg[-1]]


def _dp_simplify_closed(pts: list, eps: float) -> list:
    if len(pts) <= 3:
        return list(pts)
    far_i = max(range(1, len(pts)), key=lambda i: (pts[i][0] - pts[0][0]) ** 2 + (pts[i][1] - pts[0][1]) ** 2)
    a = _dp_open(pts[: far_i + 1], eps)
    b = _dp_open(pts[far_i:] + [pts[0]], eps)
    return a[:-1] + b[:-1]


def _clean_collinear(pts: list) -> list:
    cleaned = []
    n = len(pts)
    for k in range(n):
        pp, pc, pn = pts[(k - 1) % n], pts[k], pts[(k + 1) % n]
        if math.hypot(pc[0] - pp[0], pc[1] - pp[1]) < 0.7:
            continue
        v1x, v1y = pc[0] - pp[0], pc[1] - pp[1]
        v2x, v2y = pn[0] - pc[0], pn[1] - pc[1]
        l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
        if l1 > 0.1 and l2 > 0.1:
            cross = abs(v1x * v2y - v1y * v2x) / (l1 * l2)
            dot = (v1x * v2x + v1y * v2y) / (l1 * l2)
            if cross < 0.05 and dot > 0.9:
                continue
        cleaned.append(pc)
    return cleaned


def _signed_turn_deg(pts: list, i: int) -> float:
    n = len(pts)
    p0, p1, p2 = pts[(i - 1) % n], pts[i % n], pts[(i + 1) % n]
    v1x, v1y = p1[0] - p0[0], p1[1] - p0[1]
    v2x, v2y = p2[0] - p1[0], p2[1] - p1[1]
    if math.hypot(v1x, v1y) < 1.5 or math.hypot(v2x, v2y) < 1.5:
        return 0.0
    return math.degrees(math.atan2(v1x * v2y - v1y * v2x, v1x * v2x + v1y * v2y))


def _arc_window_ok(pts: list, start: int, resolution: float = 0.05) -> bool:
    n = len(pts)
    turns = [_signed_turn_deg(pts, start + k) for k in range(3)]
    if not all(12.0 <= abs(t) <= 62.0 for t in turns):
        return False
    if not (all(t > 0 for t in turns) or all(t < 0 for t in turns)):
        return False
    min_len = max(2.2, 0.22 / max(0.01, float(resolution)))
    lens = [
        math.hypot(pts[(start + k + 1) % n][0] - pts[(start + k) % n][0], pts[(start + k + 1) % n][1] - pts[(start + k) % n][1])
        for k in range(-1, 3)
    ]
    return min(lens) >= min_len


def _is_smooth_arc_edge(pts: list, idx: int, resolution: float = 0.05) -> bool:
    """True when edge idx belongs to a genuine smooth curve (3 consecutive same-sign turns)."""
    if len(pts) < 5:
        return False
    return _arc_window_ok(pts, idx - 1, resolution) or _arc_window_ok(pts, idx, resolution)


def _edge_axis(p, q) -> str:
    adx, ady = abs(q[0] - p[0]), abs(q[1] - p[1])
    if ady < 0.5 and adx >= 0.5:
        return "H"
    if adx < 0.5 and ady >= 0.5:
        return "V"
    return "D"


def _snap_edge_hv(p: list, i: int, tol_deg: float, resolution: float = 0.05):
    j = (i + 1) % len(p)
    dx, dy = p[j][0] - p[i][0], p[j][1] - p[i][1]
    if math.hypot(dx, dy) < 1.0:
        return
    adx, ady = abs(dx), abs(dy)
    ang = abs(math.degrees(math.atan2(dy, dx)))
    step_lim = max(0.6, 0.025 / max(0.01, float(resolution)))
    if ang <= tol_deg or abs(ang - 180.0) <= tol_deg or (ady <= step_lim and adx >= 2.2 * ady):
        p[i][1] = p[j][1] = 0.5 * (p[i][1] + p[j][1])
    elif abs(ang - 90.0) <= tol_deg or (adx <= step_lim and ady >= 2.2 * adx):
        p[i][0] = p[j][0] = 0.5 * (p[i][0] + p[j][0])


def _snap_hv(p_in: list, tol_deg: float, resolution: float = 0.05) -> list:
    p = [list(pt) for pt in p_in]
    for _ in range(5):
        n = len(p)
        if n < 4:
            break
        arc_flags = [_is_smooth_arc_edge(p, i, resolution) for i in range(n)]
        for i in range(n):
            if not arc_flags[i]:
                _snap_edge_hv(p, i, tol_deg, resolution)
        p = _clean_collinear(p)
    return p


def _coord_span(mids: list, axis: int) -> float:
    if len(mids) < 2:
        return 0.0
    vals = [m[axis] for m in mids]
    return max(vals) - min(vals)


def _is_axis_ripple(a, b, mids: list, along: int, perp: int, resolution: float = 0.05) -> bool:
    res = max(0.01, float(resolution))
    d_perp_max = min(1.0, max(0.45, 0.020 / res))
    along_lo, along_hi = 0.20 / res, 0.70 / res
    span_max = max(1.5, 0.15 / res)
    d_along = abs(b[along] - a[along])
    d_perp = abs(b[perp] - a[perp])
    mid_perp = 0.5 * (a[perp] + b[perp])
    return (
        d_perp <= d_perp_max
        and along_lo <= d_along <= along_hi
        and _coord_span(mids, along) <= span_max
        and all(abs(m[perp] - mid_perp) <= d_perp_max for m in mids)
    )


def _try_collapse_ripple_at(p: list, i: int, span: int, resolution: float = 0.05):
    n = len(p)
    a, b = p[(i - 1) % n], p[(i + span) % n]
    mids = [p[(i + k) % n] for k in range(span)]
    horiz = _is_axis_ripple(a, b, mids, 0, 1, resolution)
    vert = _is_axis_ripple(a, b, mids, 1, 0, resolution)
    if not (horiz or vert):
        return None
    axis = 1 if horiz else 0
    a[axis] = b[axis] = 0.5 * (a[axis] + b[axis])
    drop = {(i + k) % n for k in range(span)}
    return [pt for idx, pt in enumerate(p) if idx not in drop]


def _collapse_ripples_pass(p: list, resolution: float = 0.05):
    n = len(p)
    for span in (1, 2):
        for i in range(n):
            if _is_smooth_arc_edge(p, i, resolution):
                continue
            collapsed = _try_collapse_ripple_at(p, i, span, resolution)
            if collapsed is not None:
                return collapsed, True
    return p, False


def _collapse_ripples(p_in: list, tol_deg: float, resolution: float = 0.05) -> list:
    p = [list(pt) for pt in p_in]
    for _ in range(4):
        if len(p) < 5:
            break
        p, changed = _collapse_ripples_pass(p, resolution)
        if not changed:
            break
        p = _snap_hv(_clean_collinear(p), tol_deg, resolution)
    return p


def _square_hv_pair(pts: list, i: int, a, b, ax_prev: str):
    n = len(pts)
    corner = [b[0], a[1]] if ax_prev == "H" else [a[0], b[1]]
    return [corner if k == i else pts[k] for k in range(n) if k != (i + 1) % n]


def _square_same_axis(pts: list, i: int, a, b, ax_prev: str):
    n = len(pts)
    mid = [0.5 * (a[0] + b[0]), a[1]] if ax_prev == "H" else [a[0], 0.5 * (a[1] + b[1])]
    mid2 = [mid[0], b[1]] if ax_prev == "H" else [b[0], mid[1]]
    return [mid if k == i else (mid2 if k == (i + 1) % n else pts[k]) for k in range(n)]


def _insert_corner_for_diag(pts: list, i: int, a, b, ax_prev: str, ax_next: str):
    n = len(pts)
    c = [b[0], a[1]] if (ax_prev == "H" or ax_next == "V") else [a[0], b[1]]
    ins = (i + 1) % n
    return (pts + [c]) if ins == 0 else (pts[:ins] + [c] + pts[ins:])


def _square_diagonal_at(pts: list, i: int, resolution: float = 0.05):
    n = len(pts)
    a, b = pts[i], pts[(i + 1) % n]
    seg_len = math.hypot(b[0] - a[0], b[1] - a[1])
    max_diag = max(1.6, 0.08 / max(0.01, float(resolution)))
    if _edge_axis(a, b) != "D" or seg_len > max_diag:
        return None
    ax_prev = _edge_axis(pts[(i - 1) % n], a)
    ax_next = _edge_axis(b, pts[(i + 2) % n])
    if {ax_prev, ax_next} == {"H", "V"}:
        return _square_hv_pair(pts, i, a, b, ax_prev)
    if ax_prev == ax_next and ax_prev in ("H", "V"):
        return _square_same_axis(pts, i, a, b, ax_prev)
    if seg_len <= max_diag * 0.85 and (ax_prev in ("H", "V") or ax_next in ("H", "V")):
        return _insert_corner_for_diag(pts, i, a, b, ax_prev, ax_next)
    return None


def _square_diagonals_pass(pts: list, resolution: float = 0.05):
    n = len(pts)
    arc_flags = [_is_smooth_arc_edge(pts, i, resolution) for i in range(n)]
    for i in range(n):
        if arc_flags[i]:
            continue
        updated = _square_diagonal_at(pts, i, resolution)
        if updated is not None:
            return updated, True
    return pts, False


def _regularize_poly(orig_pts: list, eps: float = None, tol_deg: float = 15.0, resolution: float = 0.05) -> list:
    """Clean wall jitter while preserving real cabinet steps, long diagonals, and curves."""
    res = max(0.01, float(resolution))
    eff_eps = max(0.35, min(0.85, 0.018 / res)) if eps is None else float(eps)
    pts = [[float(x), float(y)] for x, y in _dp_simplify_closed(orig_pts, eps=eff_eps)]
    if len(pts) < 4:
        return [(int(round(x)), int(round(y))) for x, y in pts]
    pts = _collapse_ripples(_snap_hv(pts, tol_deg, res), tol_deg, res)
    for _ in range(12):
        if len(pts) < 4:
            break
        pts, changed = _square_diagonals_pass(pts, res)
        if not changed:
            break
        pts = _collapse_ripples(_snap_hv(_clean_collinear(pts), tol_deg, res), tol_deg, res)
    return [(int(round(x)), int(round(y))) for x, y in pts]
