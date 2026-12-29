# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Polygon boundary tracing, Douglas-Peucker simplification, and orthogonal regularization."""

import math

import numpy as np

from poly_reg_helpers import (
    apply_1px_step,
    arc_turns_ok,
    axis_ripple_bounds,
    blip_pass_for_span,
    close_pt_to_last,
    diag_single_cardinal_ok,
    drop_span_indices,
    is_cardinal_pair,
    is_collinear_pt,
    mids_within_perp,
    pick_unused_next_edge,
    regularize_fine_passes,
    ripple_pass_for_span,
    round_poly_pts,
    snap_if_not_arc,
    step_1px_aligned,
    step_diag_once,
    trace_start_loops,
)
from poly_straighten import straighten_cardinal_wall_runs


def _add_pixel_edges(edges: dict, mask: np.ndarray, y: int, x: int, h: int, w: int):
    for ny, nx, p0, p1 in (
        (y - 1, x, (x, y), (x + 1, y)),
        (y, x + 1, (x + 1, y), (x + 1, y + 1)),
        (y + 1, x, (x + 1, y + 1), (x, y + 1)),
        (y, x - 1, (x, y + 1), (x, y)),
    ):
        _add_edge_if_exposed(edges, mask, ny, nx, h, w, p0, p1)


def _add_edge_if_exposed(edges: dict, mask: np.ndarray, ny: int, nx: int, h: int, w: int, p0: tuple, p1: tuple) -> None:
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


def _step_edge_loop(edges: dict, used: set, loop: list, prev: tuple, cur: tuple):
    loop.append(cur)
    nxt = pick_unused_next_edge(edges, used, prev, cur, _pick_sharpest_right)
    if nxt is None:
        return prev, None
    used.add((cur, nxt))
    return cur, nxt


def _walk_edge_loop(edges: dict, used: set, start: tuple, n0: tuple) -> list:
    loop, prev, cur = [start], start, n0
    used.add((start, n0))
    while cur is not None and cur != start:
        prev, cur = _step_edge_loop(edges, used, loop, prev, cur)
    return loop


def _trace_boundary_polygons(mask: np.ndarray) -> list:
    edges, polys, used = _collect_boundary_edges(mask), [], set()
    for start, nxts in list(edges.items()):
        trace_start_loops(edges, used, polys, start, nxts, _walk_edge_loop)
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
    bi, bd = _dp_farthest_idx(seg, ax, ay, vx, vy, v2)
    return (_dp_open(seg[: bi + 1], eps)[:-1] + _dp_open(seg[bi:], eps)) if bd > eps else [seg[0], seg[-1]]


def _dp_farthest_idx(seg: list, ax: float, ay: float, vx: float, vy: float, v2: float) -> tuple:
    bi = max(range(1, len(seg) - 1), key=lambda i: _pt_seg_dist(seg[i][0], seg[i][1], ax, ay, vx, vy, v2))
    return bi, _pt_seg_dist(seg[bi][0], seg[bi][1], ax, ay, vx, vy, v2)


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
        _append_if_far(out, pc)
    while len(out) > 2 and math.hypot(out[-1][0] - out[0][0], out[-1][1] - out[0][1]) < 0.7:
        out.pop()
    return out


def _append_if_far(out: list, pc) -> None:
    if not close_pt_to_last(out, pc):
        out.append(pc)


def _drop_collinear_once(pts: list) -> list:
    cleaned, n = [], len(pts)
    for k in range(n):
        _append_if_corner(cleaned, pts[(k - 1) % n], pts[k], pts[(k + 1) % n])
    return cleaned


def _append_if_corner(cleaned: list, pp, pc, pn) -> None:
    if not is_collinear_pt(pp, pc, pn):
        cleaned.append(pc)


def _clean_collinear_step(cur: list) -> list:
    cur = _dedup_close_pts(cur)
    return _drop_collinear_once(cur) if len(cur) >= 3 else cur


def _clean_collinear(pts: list) -> list:
    cur, it, keep = list(pts), 0, True
    while keep and it < 4:
        prev_len, cur = len(cur), _clean_collinear_step(cur)
        keep, it = (len(cur) != prev_len and len(cur) >= 3), it + 1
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
    if not arc_turns_ok([_signed_turn_deg(pts, start + k) for k in range(3)], _same_sign_turns):
        return False
    min_len = max(2.2, 0.22 / max(0.01, float(resolution)))
    lens = [math.hypot(pts[(start + k + 1) % n][0] - pts[(start + k) % n][0], pts[(start + k + 1) % n][1] - pts[(start + k) % n][1]) for k in range(-1, 3)]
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


def _is_long_diagonal(edge_len: float, ang: float, resolution: float) -> bool:
    min_len = max(10.0, 0.55 / max(0.01, float(resolution)))
    return edge_len >= min_len and (8.0 < ang < 82.0 or 98.0 < ang < 172.0)


def _apply_hv_snap(p: list, i: int, j: int, ang: float, adx: float, ady: float, tol_deg: float, step_lim: float):
    if _is_near_horiz(ang, adx, ady, tol_deg, step_lim):
        p[i][1] = p[j][1] = 0.5 * (p[i][1] + p[j][1])
    elif _is_near_vert(ang, adx, ady, tol_deg, step_lim):
        p[i][0] = p[j][0] = 0.5 * (p[i][0] + p[j][0])


def _snap_edge_hv(p: list, i: int, tol_deg: float, resolution: float = 0.05):
    j = (i + 1) % len(p)
    dx, dy = p[j][0] - p[i][0], p[j][1] - p[i][1]
    edge_len = math.hypot(dx, dy)
    if edge_len < 1.0:
        return
    ang = abs(math.degrees(math.atan2(dy, dx)))
    if _is_long_diagonal(edge_len, ang, resolution):
        return
    _apply_hv_snap(p, i, j, ang, abs(dx), abs(dy), tol_deg, 1.05 if float(resolution) >= 0.035 else 0.65)


def _snap_hv_pass(p: list, tol_deg: float, resolution: float) -> list:
    n = len(p)
    arc_flags = [_is_smooth_arc_edge(p, i, resolution) for i in range(n)]
    for i in range(n):
        snap_if_not_arc(p, arc_flags, i, tol_deg, resolution, _snap_edge_hv)
    return _clean_collinear(p)


def _snap_hv(p_in: list, tol_deg: float, resolution: float = 0.05) -> list:
    p, it = [list(pt) for pt in p_in], 0
    while it < 5 and len(p) >= 4:
        p, it = _snap_hv_pass(p, tol_deg, resolution), it + 1
    return p


def _coord_span(mids: list, axis: int) -> float:
    if len(mids) < 2:
        return 0.0
    vals = [m[axis] for m in mids]
    return max(vals) - min(vals)


def _is_axis_ripple(a, b, mids: list, along: int, perp: int, resolution: float = 0.05) -> bool:
    d_perp_max, along_lo, along_hi, span_max = axis_ripple_bounds(max(0.01, float(resolution)))
    d_along, d_perp = abs(b[along] - a[along]), abs(b[perp] - a[perp])
    if d_perp > d_perp_max or not (along_lo <= d_along <= along_hi): return False
    return _coord_span(mids, along) <= span_max and mids_within_perp(mids, perp, 0.5 * (a[perp] + b[perp]), d_perp_max)


def _try_collapse_ripple_at(p: list, i: int, span: int, resolution: float = 0.05):
    n = len(p)
    a, b, mids = p[(i - 1) % n], p[(i + span) % n], [p[(i + k) % n] for k in range(span)]
    horiz = _is_axis_ripple(a, b, mids, 0, 1, resolution)
    if not (horiz or _is_axis_ripple(a, b, mids, 1, 0, resolution)): return None
    axis = 1 if horiz else 0
    a[axis] = b[axis] = 0.5 * (a[axis] + b[axis])
    return drop_span_indices(p, i, span)


def _collapse_ripples_pass(p: list, resolution: float = 0.05):
    collapsed = ripple_pass_for_span(p, 1, resolution, _is_smooth_arc_edge, _try_collapse_ripple_at)
    if collapsed is not None:
        return collapsed, True
    collapsed = ripple_pass_for_span(p, 2, resolution, _is_smooth_arc_edge, _try_collapse_ripple_at)
    return (collapsed, True) if collapsed is not None else (p, False)


def _collapse_ripples(p_in: list, tol_deg: float, resolution: float = 0.05) -> list:
    p, it, changed = [list(pt) for pt in p_in], 0, True
    while changed and it < 4:
        p, changed, it = _collapse_ripple_round(p, tol_deg, resolution), True, it + 1
        p, changed = p
    return p


def _collapse_ripple_round(p: list, tol_deg: float, resolution: float) -> tuple:
    p, changed = _collapse_ripple_step(p, resolution)
    return (_snap_hv(_clean_collinear(p), tol_deg, resolution), True) if changed else (p, False)


def _collapse_ripple_step(p: list, resolution: float) -> tuple:
    return (p, False) if len(p) < 5 else _collapse_ripples_pass(p, resolution)


def _diag_mid_step(a, b, ax_prev: str):
    if ax_prev == "H":
        mid = [0.5 * (a[0] + b[0]), a[1]]
        return [mid, [mid[0], b[1]]], True
    mid = [a[0], 0.5 * (a[1] + b[1])]
    return [mid, [b[0], mid[1]]], True


def _diag_corner_pt(a, b, use_b_x: bool) -> list:
    return [b[0], a[1]] if use_b_x else [a[0], b[1]]


def _diag_replacement(a, b, ax_prev: str, ax_next: str, seg_len: float, max_diag: float):
    if {ax_prev, ax_next} == {"H", "V"}: return [_diag_corner_pt(a, b, ax_prev == "H")], True
    if is_cardinal_pair(ax_prev, ax_next): return _diag_mid_step(a, b, ax_prev)
    if diag_single_cardinal_ok(ax_prev, ax_next, seg_len, max_diag):
        return [a, _diag_corner_pt(a, b, "H" in (ax_prev, ax_next))], False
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
        i, did, touched_zero = step_diag_once(out, pts, arc_flags, i, n, touched_zero, resolution, _diag_action_at, _apply_wrap_diag)
        changed = changed or did
    return (out if changed else pts), changed


def _is_short_blip(a, b, mids: list, along: int, perp: int, res: float) -> bool:
    if abs(b[perp] - a[perp]) > 0.5:
        return False
    xs = [a[along], b[along]] + [m[along] for m in mids]
    if (max(xs) - min(xs)) > max(1.0, 0.025 / res):
        return False
    return _blip_exc_ok(mids, perp, 0.5 * (a[perp] + b[perp]), max(1.0, 0.02 / res))


def _blip_exc_ok(mids: list, perp: int, base_p: float, max_exc: float) -> bool:
    excs = [abs(m[perp] - base_p) for m in mids]
    return bool(excs) and max(excs) <= max_exc


def _shared_hv_axis(p: list, i: int, span: int):
    n = len(p)
    ax_prev = _edge_axis(p[(i - 2) % n], p[(i - 1) % n])
    ax_next = _edge_axis(p[(i + span) % n], p[(i + span + 1) % n])
    return ax_prev if (ax_prev == ax_next and ax_prev in ("H", "V")) else None


def _try_collapse_blip_at(p: list, i: int, span: int, res: float):
    ax = _shared_hv_axis(p, i, span)
    if ax is None: return None
    n = len(p)
    a, b, (along, perp) = p[(i - 1) % n], p[(i + span) % n], ((0, 1) if ax == "H" else (1, 0))
    if not _is_short_blip(a, b, [p[(i + k) % n] for k in range(span)], along, perp, res): return None
    a[perp] = b[perp] = 0.5 * (a[perp] + b[perp])
    return drop_span_indices(p, i, span)


def _collapse_blip_pass(p: list, res: float):
    nxt = blip_pass_for_span(p, 2, res, _is_smooth_arc_edge, _try_collapse_blip_at)
    if nxt is not None:
        return nxt, True
    nxt = blip_pass_for_span(p, 1, res, _is_smooth_arc_edge, _try_collapse_blip_at)
    return (nxt, True) if nxt is not None else (p, False)


def _collapse_short_cardinal_blips(p_in: list, resolution: float = 0.05) -> list:
    """Collapse short (<=2.5 cm wide, <=2 cm deep) collinear cardinal jitter blips at fine resolution."""
    res = max(0.01, float(resolution))
    if res >= 0.035 or len(p_in) < 6:
        return p_in
    p = [list(pt) for pt in p_in]
    return _repeat_blip_pass(p, res, min(512, max(64, len(p))))


def _repeat_blip_pass(p: list, res: float, max_iters: int) -> list:
    it, changed = 0, True
    while changed and it < max_iters:
        p, changed = _collapse_blip_pass(p, res)
        it += 1
    return _clean_collinear(p)


def _step_lens_ok(p_a, p_b, p_c, p_d, along: int, res: float) -> tuple:
    len1, len2 = abs(p_b[along] - p_a[along]), abs(p_d[along] - p_c[along])
    return (min(len1, len2) >= max(8.0, 0.40 / res) and (len1 + len2) >= (0.80 / res)), len1 >= len2


def _try_flatten_1px_step(p: list, i: int, res: float) -> bool:
    n = len(p)
    p_a, p_b, p_c, p_d = p[(i - 1) % n], p[i], p[(i + 1) % n], p[(i + 2) % n]
    ax1 = _edge_axis(p_a, p_b)
    if not is_cardinal_pair(ax1, _edge_axis(p_c, p_d)): return False
    along, perp = (0, 1) if ax1 == "H" else (1, 0)
    if not step_1px_aligned(p_b, p_c, along, perp): return False
    ok, keep_first = _step_lens_ok(p_a, p_b, p_c, p_d, along, res)
    if not ok: return False
    apply_1px_step(p_a, p_b, p_c, p_d, perp, keep_first)
    return True


def _flatten_1px_step_at(p: list, i: int, n: int, res: float) -> bool:
    return not any(_is_smooth_arc_edge(p, (i + d) % n, res) for d in (-1, 0, 1)) and _try_flatten_1px_step(p, i, res)


def _flatten_1px_pass(p: list, res: float) -> bool:
    n, changed = len(p), False
    for i in range(n):
        changed = _flatten_1px_step_at(p, i, n, res) or changed
    return changed


def _flatten_1px_round(p: list, res: float) -> tuple:
    if len(p) < 6:
        return p, False
    changed = _flatten_1px_pass(p, res)
    return _clean_collinear(p), changed


def _flatten_1px_wall_steps(p_in: list, resolution: float = 0.05) -> list:
    """Flatten strictly 1-px cardinal wall wobbles on long walls (>=40 cm each side, >=80 cm combined)."""
    res = max(0.01, float(resolution))
    if res >= 0.035 or len(p_in) < 6:
        return p_in
    p, changed = _flatten_1px_round([list(pt) for pt in p_in], res)
    return _flatten_1px_round(p, res)[0] if changed else p


def _square_diags_step(pts: list, res: float) -> tuple:
    if len(pts) < 4:
        return pts, False
    pts, changed = _square_diagonals_pass(pts, res)
    return (_clean_collinear(pts), True) if changed else (pts, False)


def _square_diags_repeat(pts: list, res: float, max_iters: int) -> list:
    it, changed = 0, True
    while changed and it < max_iters:
        pts, changed = _square_diags_step(pts, res)
        it += 1
    return pts


def _regularize_poly(orig_pts: list, eps: float = None, tol_deg: float = 15.0, resolution: float = 0.05) -> list:
    """Clean wall jitter while preserving real cabinet steps, long diagonals, and curves."""
    res = max(0.01, float(resolution))
    eff_eps = max(0.45, min(0.65, 0.024 / res)) if eps is None else float(eps)
    pts = [[float(x), float(y)] for x, y in _dp_simplify_closed(orig_pts, eps=eff_eps)]
    if len(pts) < 4:
        return round_poly_pts(pts)
    pts = _square_diags_repeat(_collapse_ripples(_snap_hv(pts, tol_deg, res), tol_deg, res), res, 24)
    if len(pts) >= 4:
        pts = regularize_fine_passes(pts, res, tol_deg, _snap_hv, _collapse_ripples, _square_diags_repeat, _flatten_1px_wall_steps, _collapse_short_cardinal_blips, straighten_cardinal_wall_runs, _edge_axis, _is_smooth_arc_edge, _clean_collinear)
    return round_poly_pts(pts)
