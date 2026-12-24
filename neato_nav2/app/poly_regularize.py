# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Polygon boundary tracing, Douglas-Peucker simplification, and orthogonal regularization."""

import math

import numpy as np

from poly_straighten import straighten_cardinal_wall_runs


def _add_pixel_edges(edges: dict, mask: np.ndarray, y: int, x: int, h: int, w: int):
    for ny, nx, p0, p1 in (
        (y - 1, x, (x, y), (x + 1, y)),
        (y, x + 1, (x + 1, y), (x + 1, y + 1)),
        (y + 1, x, (x + 1, y + 1), (x, y + 1)),
        (y, x - 1, (x, y + 1), (x, y)),
    ):
        if not (0 <= ny < h and 0 <= nx < w) or not mask[ny, nx]:
            edges.setdefault(p0, []).append(p1)


def _collect_boundary_edges(mask: np.ndarray) -> dict:
    h, w = mask.shape
    edges = {}
    ys, xs = np.nonzero(mask)
    for y_np, x_np in zip(ys.tolist(), xs.tolist()):
        _add_pixel_edges(edges, mask, int(y_np), int(x_np), h, w)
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


def _dedup_close_pts(pts: list) -> list:
    out = []
    for pc in pts:
        if out and math.hypot(pc[0] - out[-1][0], pc[1] - out[-1][1]) < 0.7:
            continue
        out.append(pc)
    while len(out) > 2 and math.hypot(out[-1][0] - out[0][0], out[-1][1] - out[0][1]) < 0.7:
        out.pop()
    return out


def _drop_collinear_once(pts: list) -> list:
    cleaned = []
    n = len(pts)
    for k in range(n):
        pp, pc, pn = pts[(k - 1) % n], pts[k], pts[(k + 1) % n]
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


def _clean_collinear(pts: list) -> list:
    cur = list(pts)
    for _ in range(4):
        prev_len = len(cur)
        cur = _dedup_close_pts(cur)
        if len(cur) >= 3:
            cur = _drop_collinear_once(cur)
        if len(cur) == prev_len or len(cur) < 3:
            break
    return cur


def _signed_turn_deg(pts: list, i: int) -> float:
    n = len(pts)
    p0, p1, p2 = pts[(i - 1) % n], pts[i % n], pts[(i + 1) % n]
    v1x, v1y = p1[0] - p0[0], p1[1] - p0[1]
    v2x, v2y = p2[0] - p1[0], p2[1] - p1[1]
    if math.hypot(v1x, v1y) < 1.5 or math.hypot(v2x, v2y) < 1.5:
        return 0.0
    return math.degrees(math.atan2(v1x * v2y - v1y * v2x, v1x * v2x + v1y * v2y))


def _same_sign_turns(turns: list) -> bool:
    return all(t > 0 for t in turns) or all(t < 0 for t in turns)


def _arc_window_ok(pts: list, start: int, resolution: float = 0.05) -> bool:
    n = len(pts)
    turns = [_signed_turn_deg(pts, start + k) for k in range(3)]
    if not all(12.0 <= abs(t) <= 62.0 for t in turns) or not _same_sign_turns(turns):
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


def _is_near_horiz(ang: float, adx: float, ady: float, tol_deg: float, step_lim: float) -> bool:
    return ang <= tol_deg or abs(ang - 180.0) <= tol_deg or (ady <= step_lim and adx >= 2.2 * ady)


def _is_near_vert(ang: float, adx: float, ady: float, tol_deg: float, step_lim: float) -> bool:
    return abs(ang - 90.0) <= tol_deg or (adx <= step_lim and ady >= 2.2 * adx)


def _snap_edge_hv(p: list, i: int, tol_deg: float, resolution: float = 0.05):
    j = (i + 1) % len(p)
    dx, dy = p[j][0] - p[i][0], p[j][1] - p[i][1]
    if math.hypot(dx, dy) < 1.0:
        return
    adx, ady, ang = abs(dx), abs(dy), abs(math.degrees(math.atan2(dy, dx)))
    step_lim = 1.05 if float(resolution) >= 0.035 else 0.65
    if _is_near_horiz(ang, adx, ady, tol_deg, step_lim):
        p[i][1] = p[j][1] = 0.5 * (p[i][1] + p[j][1])
    elif _is_near_vert(ang, adx, ady, tol_deg, step_lim):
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
    d_perp_max = 1.05 if res >= 0.035 else 0.65
    along_lo, along_hi = 0.20 / res, (1.20 if res >= 0.035 else 0.70) / res
    span_max = 3.0 if res >= 0.035 else max(1.0, 0.025 / res)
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


def _diag_mid_step(a, b, ax_prev: str):
    if ax_prev == "H":
        mid = [0.5 * (a[0] + b[0]), a[1]]
        return [mid, [mid[0], b[1]]], True
    mid = [a[0], 0.5 * (a[1] + b[1])]
    return [mid, [b[0], mid[1]]], True


def _diag_corner_pt(a, b, use_b_x: bool) -> list:
    return [b[0], a[1]] if use_b_x else [a[0], b[1]]


def _diag_replacement(a, b, ax_prev: str, ax_next: str, seg_len: float, max_diag: float):
    axes = (ax_prev, ax_next)
    if {ax_prev, ax_next} == {"H", "V"}:
        return [_diag_corner_pt(a, b, ax_prev == "H")], True
    if ax_prev == ax_next and ax_prev in ("H", "V"):
        return _diag_mid_step(a, b, ax_prev)
    if seg_len <= max_diag * 0.85 and ("H" in axes or "V" in axes):
        return [a, _diag_corner_pt(a, b, ax_prev == "H" or ax_next == "V")], False
    return None


def _batch_diag_action(pts: list, i: int, resolution: float = 0.05):
    n = len(pts)
    a, b = pts[i], pts[(i + 1) % n]
    seg_len = math.hypot(b[0] - a[0], b[1] - a[1])
    max_diag = max(2.4, 0.14 / max(0.01, float(resolution)))
    if _edge_axis(a, b) != "D" or seg_len > max_diag:
        return None
    ax_prev = _edge_axis(pts[(i - 1) % n], a)
    ax_next = _edge_axis(b, pts[(i + 2) % n])
    return _diag_replacement(a, b, ax_prev, ax_next, seg_len, max_diag)


def _apply_wrap_diag(out: list, repl: list, is_last: bool, consume_next: bool):
    if is_last and consume_next and out:
        out.pop(0)
    out.extend(repl)


def _diag_action_at(pts: list, arc_flags: list, i: int, n: int, touched_zero: bool, res: float):
    if arc_flags[i] or (i == n - 1 and touched_zero):
        return None
    return _batch_diag_action(pts, i, res)


def _square_diagonals_pass(pts: list, resolution: float = 0.05):
    n = len(pts)
    arc_flags = [_is_smooth_arc_edge(pts, i, resolution) for i in range(n)]
    out, changed, i, touched_zero = [], False, 0, False
    while i < n:
        act = _diag_action_at(pts, arc_flags, i, n, touched_zero, resolution)
        if act is None:
            out.append(pts[i])
            i += 1
            continue
        _apply_wrap_diag(out, act[0], i == n - 1, act[1])
        changed, touched_zero = True, touched_zero or (i == 0)
        i += 2 if act[1] else 1
    return (out if changed else pts), changed


def _is_short_blip(a, b, mids: list, along: int, perp: int, res: float) -> bool:
    max_span = max(1.0, 0.025 / res)
    max_exc = max(1.0, 0.02 / res)
    if abs(b[perp] - a[perp]) > 0.5:
        return False
    base_p = 0.5 * (a[perp] + b[perp])
    xs = [a[along], b[along]] + [m[along] for m in mids]
    if (max(xs) - min(xs)) > max_span:
        return False
    excs = [abs(m[perp] - base_p) for m in mids]
    return bool(excs) and max(excs) <= max_exc


def _shared_hv_axis(p: list, i: int, span: int):
    n = len(p)
    ax_prev = _edge_axis(p[(i - 2) % n], p[(i - 1) % n])
    ax_next = _edge_axis(p[(i + span) % n], p[(i + span + 1) % n])
    return ax_prev if (ax_prev == ax_next and ax_prev in ("H", "V")) else None


def _try_collapse_blip_at(p: list, i: int, span: int, res: float):
    ax = _shared_hv_axis(p, i, span)
    if ax is None:
        return None
    n = len(p)
    a, b = p[(i - 1) % n], p[(i + span) % n]
    along, perp = (0, 1) if ax == "H" else (1, 0)
    mids = [p[(i + k) % n] for k in range(span)]
    if not _is_short_blip(a, b, mids, along, perp, res):
        return None
    a[perp] = b[perp] = 0.5 * (a[perp] + b[perp])
    drop = {(i + k) % n for k in range(span)}
    return [pt for idx, pt in enumerate(p) if idx not in drop]


def _collapse_blip_pass(p: list, res: float):
    n = len(p)
    for span in (2, 1):
        if n - span < 4:
            continue
        for i in range(n):
            if any(_is_smooth_arc_edge(p, (i + d) % n, res) for d in (-1, 0, 1)):
                continue
            nxt = _try_collapse_blip_at(p, i, span, res)
            if nxt is not None:
                return nxt, True
    return p, False


def _collapse_short_cardinal_blips(p_in: list, resolution: float = 0.05) -> list:
    """Collapse short (<=2.5 cm wide, <=2 cm deep) collinear cardinal jitter blips at fine resolution."""
    res = max(0.01, float(resolution))
    if res >= 0.035 or len(p_in) < 6:
        return p_in
    p = [list(pt) for pt in p_in]
    max_iters = min(512, max(64, len(p)))
    for _ in range(max_iters):
        p, changed = _collapse_blip_pass(p, res)
        if not changed:
            break
    return _clean_collinear(p)


def _step_lens_ok(p_a, p_b, p_c, p_d, along: int, res: float) -> tuple:
    len1, len2 = abs(p_b[along] - p_a[along]), abs(p_d[along] - p_c[along])
    return (min(len1, len2) >= max(8.0, 0.40 / res) and (len1 + len2) >= (0.80 / res)), len1 >= len2


def _try_flatten_1px_step(p: list, i: int, res: float) -> bool:
    n = len(p)
    p_a, p_b, p_c, p_d = p[(i - 1) % n], p[i], p[(i + 1) % n], p[(i + 2) % n]
    ax1, ax2 = _edge_axis(p_a, p_b), _edge_axis(p_c, p_d)
    if ax1 != ax2 or ax1 not in ("H", "V"):
        return False
    along, perp = (0, 1) if ax1 == "H" else (1, 0)
    if abs(p_c[perp] - p_b[perp]) > 1.05 or abs(p_c[along] - p_b[along]) > 0.5:
        return False
    ok, keep_first = _step_lens_ok(p_a, p_b, p_c, p_d, along, res)
    if not ok:
        return False
    if keep_first:
        p_c[perp] = p_d[perp] = p_b[perp]
    else:
        p_a[perp] = p_b[perp] = p_c[perp]
    return True


def _flatten_1px_pass(p: list, res: float) -> bool:
    n, changed = len(p), False
    for i in range(n):
        if not any(_is_smooth_arc_edge(p, (i + d) % n, res) for d in (-1, 0, 1)) and _try_flatten_1px_step(p, i, res):
            changed = True
    return changed


def _flatten_1px_wall_steps(p_in: list, resolution: float = 0.05) -> list:
    """Flatten strictly 1-px cardinal wall wobbles on long walls (>=40 cm each side, >=80 cm combined)."""
    res = max(0.01, float(resolution))
    if res >= 0.035 or len(p_in) < 6:
        return p_in
    p = [list(pt) for pt in p_in]
    for _ in range(2):
        if len(p) < 6:
            break
        changed = _flatten_1px_pass(p, res)
        p = _clean_collinear(p)
        if not changed:
            break
    return p


def _square_diags_repeat(pts: list, res: float, max_iters: int) -> list:
    for _ in range(max_iters):
        if len(pts) < 4:
            break
        pts, changed = _square_diagonals_pass(pts, res)
        if not changed:
            break
        pts = _clean_collinear(pts)
    return pts


def _regularize_poly(orig_pts: list, eps: float = None, tol_deg: float = 15.0, resolution: float = 0.05) -> list:
    """Clean wall jitter while preserving real cabinet steps, long diagonals, and curves."""
    res = max(0.01, float(resolution))
    eff_eps = max(0.45, min(0.65, 0.024 / res)) if eps is None else float(eps)
    pts = [[float(x), float(y)] for x, y in _dp_simplify_closed(orig_pts, eps=eff_eps)]
    if len(pts) < 4:
        return [(int(round(x)), int(round(y))) for x, y in pts]
    pts = _square_diags_repeat(_collapse_ripples(_snap_hv(pts, tol_deg, res), tol_deg, res), res, 24)
    if len(pts) >= 4:
        pts = _collapse_ripples(_snap_hv(pts, tol_deg, res), tol_deg, res)
        pts = _square_diags_repeat(_flatten_1px_wall_steps(_collapse_short_cardinal_blips(pts, res), res), res, 4)
        pts = straighten_cardinal_wall_runs(pts, res, _edge_axis, _is_smooth_arc_edge, _clean_collinear)
        pts = _square_diags_repeat(_snap_hv(_collapse_short_cardinal_blips(pts, res), tol_deg, res), res, 4)
        pts = straighten_cardinal_wall_runs(pts, res, _edge_axis, _is_smooth_arc_edge, _clean_collinear)
        pts = _square_diags_repeat(_snap_hv(_collapse_short_cardinal_blips(pts, res), tol_deg, res), res, 4)
    return [(int(round(x)), int(round(y))) for x, y in pts]
