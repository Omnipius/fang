# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Orthogonal perimeter ring cleaning, rotation, and furniture-hole loop extraction."""

from collections import deque
import math

import numpy as np

from map_cleaner import _trace_boundary_polygons
from planner.edge_tighten import build_wall_aware_inward_lines, simplify_preserving_ortho, tighten_edge_ring
from planner.grid_routing import _dijkstra_dist_map, _line_clear_on_mask, _nearest_true_rc
from planner.ring_cleaner_helpers import (
    area2_term, build_hole_loop, corner_collinear_append, dmap_cell_val,
    enqueue_hole_nbrs, geo_entry_score, grid_side_free, intersect_line_pair,
    ledge_step_in_range, ledge_turns_opposite, pop_step_pair,
    ring_needs_reverse, sample_edge_on_mask, smooth_ring_open_pts,
    snap_clamped_pt, trim_collinear_wrap_step,
)


def _grid_edge_adjacent_free(mask: np.ndarray, p0: tuple, p1: tuple) -> bool:
    """Return True if every 0.5-cell step along grid segment p0->p1 has free mask on >=1 side."""
    h, w, dx, dy = mask.shape[0], mask.shape[1], float(p1[0]) - float(p0[0]), float(p1[1]) - float(p0[1])
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return True
    nx, ny, steps = -dy / dist, dx / dist, max(2, int(math.ceil(dist * 2.0)))
    ts = (k / float(steps) for k in range(1, steps))
    return all(grid_side_free(mask, float(p0[0]) + t * dx, float(p0[1]) + t * dy, nx, ny, -0.5, h, w) or grid_side_free(mask, float(p0[0]) + t * dx, float(p0[1]) + t * dy, nx, ny, 0.5, h, w) for t in ts)


def _is_collinear_3(a, b, c) -> bool:
    return (a[0] == b[0] == c[0]) or (a[1] == b[1] == c[1])


def _merge_collinear_corners(corner_xy_pts: list) -> list:
    merged = []
    for p in corner_xy_pts:
        corner_collinear_append(merged, p, _is_collinear_3)
    trimmed = True
    while len(merged) >= 3 and trimmed:
        trimmed = trim_collinear_wrap_step(merged, _is_collinear_3)
    return merged


def _ubump_collapse_ok(mask: np.ndarray, p0, p3, e_short: float, l1: float, l2: float, dot: float, s: float) -> bool:
    if not (e_short <= 2.4 * s and dot < 0 and min(l1, l2) <= 1.6 * s):
        return False
    return _line_clear_on_mask(mask, (p0[1] - 0.5, p0[0] - 0.5), (p3[1] - 0.5, p3[0] - 0.5)) and _grid_edge_adjacent_free(mask, p0, p3)


def _collapse_step_eval(mode: str, mask: np.ndarray, p0, p3, e_short: float, l1: float, l2: float, dot: float, s: float) -> bool:
    if mode == "ubump":
        return _ubump_collapse_ok(mask, p0, p3, e_short, l1, l2, dot, s)
    return e_short <= 0.65 * s and dot > 0 and _grid_edge_adjacent_free(mask, p0, p3)


def _should_collapse_step(merged: list, idx: int, mask: np.ndarray, mode: str, res: float = 0.05) -> bool:
    m, s = len(merged), 0.05 / max(0.01, float(res))
    p0, p1, p2, p3 = merged[(idx - 1) % m], merged[idx], merged[(idx + 1) % m], merged[(idx + 2) % m]
    d1, d2 = (p1[0] - p0[0], p1[1] - p0[1]), (p3[0] - p2[0], p3[1] - p2[1])
    l1, l2 = math.hypot(*d1), math.hypot(*d2)
    if l1 < s or l2 < s:
        return False
    return _collapse_step_eval(mode, mask, p0, p3, math.hypot(p2[0] - p1[0], p2[1] - p1[1]), l1, l2, d1[0] * d2[0] + d1[1] * d2[1], s)


def _collapse_step_advance(merged: list, idx: int, mask: np.ndarray, mode: str, res: float) -> tuple:
    hit = _should_collapse_step(merged, idx, mask, mode, res=res)
    return (pop_step_pair(merged, idx) if hit else (idx + 1)), hit


def _collapse_pass(merged: list, mask: np.ndarray, mode: str, res: float) -> bool:
    changed, idx = False, 0
    while idx < len(merged) and len(merged) >= 6:
        idx, hit = _collapse_step_advance(merged, idx, mask, mode, res)
        changed = changed or hit
    return changed


def _collapse_stairsteps(merged: list, mask: np.ndarray, mode: str, passes: int, res: float = 0.05):
    it, changed = 0, True
    while it < passes and changed:
        changed, it = _collapse_pass(merged, mask, mode, res), it + 1


def _signed_world_area2(pts: list, is_rc: bool = False) -> float:
    n, (ax_i, ay_i) = len(pts), ((1, 0) if is_rc else (0, 1))
    return sum(area2_term(pts, i, n, ax_i, ay_i) for i in range(n))


def _inward_line_for_seg(a, b, total_in: float):
    ax, ay, bx, by = float(a[0]), float(a[1]), float(b[0]), float(b[1])
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return None
    nx, ny = dy / length, -dx / length
    return (ax + total_in * nx, ay + total_in * ny, dx / length, dy / length, ax, ay, bx, by)


def _build_inward_lines(simp: list, inside_shift_cells: float, mask: np.ndarray) -> list:
    m, total_in = len(simp), 0.5 + inside_shift_cells
    return list(filter(None, (_inward_line_for_seg(simp[i], simp[(i + 1) % m], total_in) for i in range(m))))


def _project_into_mask(cr: float, cc: float, mask: np.ndarray, max_snap: float = 2.0) -> tuple:
    h, w = mask.shape
    ir, ic = min(h - 1, max(0, int(round(cr)))), min(w - 1, max(0, int(round(cc))))
    if mask[ir, ic]:
        return cr, cc
    snap = _nearest_true_rc(mask, (cr, cc))
    return snap_clamped_pt(cr, cc, snap, max_snap) if snap is not None else (cr, cc)


def _append_dedup_rc(out_rc: list, cr: float, cc: float, dedup_d: float) -> None:
    if not out_rc or math.hypot(cr - out_rc[-1][0], cc - out_rc[-1][1]) >= dedup_d:
        out_rc.append((cr, cc))


def _intersect_shifted_lines(lines: list, mask: np.ndarray, total_in: float = 0.76, res: float = 0.05) -> list:
    ln, r_f = len(lines), max(0.01, float(res))
    miter_lim, dedup_d, max_snap, out_rc = min(3.5 * (0.05 / r_f), 2.2 * max(0.5, float(total_in))), max(0.4, 0.02 / r_f), max(2.0, 0.10 / r_f), []
    for i in range(ln):
        _append_dedup_rc(out_rc, *_project_into_mask(*intersect_line_pair(lines[i], lines[(i + 1) % ln], miter_lim), mask, max_snap=max_snap), dedup_d)
    while len(out_rc) >= 3 and math.hypot(out_rc[-1][0] - out_rc[0][0], out_rc[-1][1] - out_rc[0][1]) < dedup_d:
        out_rc.pop()
    return out_rc


def _try_smooth_ledge(pts: list, i: int, mask: np.ndarray, max_step: float = 2.4, min_l: float = 3.0, max_lead: float = 3.2):
    n = len(pts)
    p0, p1, p2, p3 = pts[(i - 1) % n], pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
    step_l, l_in, l_out = math.hypot(p2[0] - p1[0], p2[1] - p1[1]), math.hypot(p1[0] - p0[0], p1[1] - p0[1]), math.hypot(p3[0] - p2[0], p3[1] - p2[1])
    if not ledge_step_in_range(step_l, max_step, l_in, l_out, min_l) or not ledge_turns_opposite(p0, p1, p2, p3):
        return None
    lead = min(max_lead, l_out * 0.45)
    tgt = (round(p2[0] + lead * (p3[0] - p2[0]) / l_out, 3), round(p2[1] + lead * (p3[1] - p2[1]) / l_out, 3))
    return tgt if _line_clear_on_mask(mask, p1, tgt) else None


def _smooth_micro_ledges(ring_rc: list, mask: np.ndarray, max_step: float = 2.4, res: float = 0.05) -> list:
    if len(ring_rc) < 5:
        return ring_rc
    r_f = max(0.01, float(res))
    closed = math.hypot(ring_rc[0][0] - ring_rc[-1][0], ring_rc[0][1] - ring_rc[-1][1]) < max(0.4, 0.02 / r_f)
    pts = list(ring_rc[:-1]) if closed else list(ring_rc)
    smooth_ring_open_pts(pts, mask, max_step, 0.15 / r_f, 0.16 / r_f, _try_smooth_ledge)
    return pts + [pts[0]] if (closed and len(pts) >= 3) else pts


def _enforce_ring_winding(out_rc: list, want_ccw: bool) -> list:
    if len(out_rc) < 3:
        return out_rc
    closed = math.hypot(out_rc[0][0] - out_rc[-1][0], out_rc[0][1] - out_rc[-1][1]) < 0.4
    ring_chk = out_rc[:-1] if closed else out_rc
    res = list(reversed(ring_chk)) if ring_needs_reverse(_signed_world_area2(ring_chk, is_rc=True), want_ccw) else list(ring_chk)
    return res + [res[0]] if len(res) >= 3 else res


def _build_ring_lines(simp: list, inside_shift_cells: float, mask: np.ndarray, is_hole: bool, edge_tighten_ctx: dict) -> list:
    if edge_tighten_ctx is not None and not is_hole:
        return build_wall_aware_inward_lines(simp, inside_shift_cells, mask, edge_tighten_ctx["solid_edge_mask"])
    return _build_inward_lines(simp, inside_shift_cells, mask)


def _simplify_ring_corners(corner_xy_pts: list, mask: np.ndarray, r_f: float) -> list:
    merged = _merge_collinear_corners(corner_xy_pts)
    _collapse_stairsteps(merged, mask, "ubump", passes=3, res=r_f)
    _collapse_stairsteps(merged, mask, "zstep", passes=4, res=r_f)
    simp = simplify_preserving_ortho(merged, eps=max(0.65, 0.025 / r_f), min_ortho_cells=max(2.0, 0.055 / r_f))
    if len(simp) >= 2 and simp[0] == simp[-1]:
        simp = simp[:-1]
    return simp if len(simp) >= 3 else merged


def _want_ccw_ring(is_hole: bool, wall_sensor: str) -> bool:
    return is_hole if str(wall_sensor or "right").strip().lower() == "left" else (not is_hole)


def _finalize_ring_winding(out: list, is_hole: bool, canon_ccw: bool, wall_sensor: str) -> list:
    want_ccw = _want_ccw_ring(is_hole, wall_sensor)
    return _enforce_ring_winding(out, want_ccw) if want_ccw != canon_ccw else out


def _clean_orthogonal_ring_rc(corner_xy_pts: list, inside_shift_cells: float, mask: np.ndarray, is_hole: bool = False, res: float = 0.05, edge_tighten_ctx: dict = None, wall_sensor: str = "right") -> list:
    """Convert an axis-aligned pixel-corner loop into clean intersections at exact inward offset."""
    if len(corner_xy_pts) < 4:
        return []
    r_f, canon_ccw = max(0.01, float(res)), (not is_hole)
    simp = _simplify_ring_corners(corner_xy_pts, mask, r_f)
    if ring_needs_reverse(_signed_world_area2(simp, is_rc=False), canon_ccw):
        simp.reverse()
    lines = _build_ring_lines(simp, inside_shift_cells, mask, is_hole, edge_tighten_ctx)
    if len(lines) < 3:
        return []
    sm = _smooth_micro_ledges(_enforce_ring_winding(_intersect_shifted_lines(lines, mask, total_in=0.5 + inside_shift_cells, res=r_f), canon_ccw), mask, max_step=0.025 / r_f, res=r_f)
    return _finalize_ring_winding(sm if is_hole else tighten_edge_ring(sm, mask, edge_tighten_ctx, r_f), is_hole, canon_ccw, wall_sensor)


def _best_dmap_neighborhood(dist_map: np.ndarray, ri: int, ci: int, mask: np.ndarray = None) -> float:
    dh, dw = dist_map.shape
    rows = filter(lambda r: 0 <= r < dh, (ri - 1, ri, ri + 1))
    vals = [dmap_cell_val(dist_map, mask, r, c, dw) for r in rows for c in (ci - 1, ci, ci + 1)]
    return min(vals) if vals else float("inf")


def _best_loop_rot_idx(ring: list, sr: float, sc: float, dist_map, mask) -> int:
    if dist_map is None:
        return min(range(len(ring)), key=lambda i: (ring[i][0] - sr) ** 2 + (ring[i][1] - sc) ** 2)
    return min(range(len(ring)), key=lambda i: (_best_dmap_neighborhood(dist_map, int(round(ring[i][0])), int(round(ring[i][1])), mask=mask), (ring[i][0] - sr) ** 2 + (ring[i][1] - sc) ** 2))


def _rotate_closed_loop(loop_rc: list, ref_rc: tuple, dist_map: np.ndarray = None, mask: np.ndarray = None) -> list:
    if not loop_rc or len(loop_rc) < 3:
        return list(loop_rc)
    closed = math.hypot(loop_rc[0][0] - loop_rc[-1][0], loop_rc[0][1] - loop_rc[-1][1]) < 1.0
    ring = list(loop_rc[:-1]) if closed else list(loop_rc)
    best_i = _best_loop_rot_idx(ring, float(ref_rc[0]), float(ref_rc[1]), dist_map, mask)
    rot = ring[best_i:] + ring[:best_i]
    if closed:
        rot.append(rot[0])
    return rot


def _loop_target_rc(r: float, c: float, nh: int, nw: int, nav_mask: np.ndarray):
    ir, ic = int(round(r)), int(round(c))
    return (ir, ic) if (0 <= ir < nh and 0 <= ic < nw and nav_mask[ir, ic]) else None


def _loop_dmap(raw_loops: list, nav_mask: np.ndarray, start_rc: tuple, res: float):
    nh, nw = nav_mask.shape
    pts = ((r, c) for loop in raw_loops for r, c in loop)
    targets = set(filter(None, (_loop_target_rc(r, c, nh, nw, nav_mask) for r, c in pts)))
    return _dijkstra_dist_map(nav_mask, start_rc, targets=targets or None, res=res)


def _outer_polys_sorted(polys: list) -> list:
    outers = list(filter(lambda p: _signed_world_area2(p, is_rc=False) < 0.0, polys))
    return sorted(outers or polys, key=len, reverse=True)


def _resolve_edge_dmap(raw_loops: list, dist_map, nav_mask, start_rc: tuple, res: float):
    if dist_map is None and nav_mask is not None and raw_loops:
        return _loop_dmap(raw_loops, nav_mask, start_rc, res)
    return dist_map


def _extract_edge_loops(mask: np.ndarray, start_rc: tuple, inside_shift_cells: float = 0.26, dist_map: np.ndarray = None, res: float = 0.05, nav_mask: np.ndarray = None, edge_tighten_ctx: dict = None, wall_sensor: str = "right") -> list:
    """Trace all crisp orthogonal outer perimeter contours of mask, sorted longest first."""
    polys = _trace_boundary_polygons(mask)
    if not polys:
        return []
    raw_loops = list(filter(None, (_clean_orthogonal_ring_rc(p, inside_shift_cells=inside_shift_cells, mask=mask, is_hole=False, res=res, edge_tighten_ctx=edge_tighten_ctx, wall_sensor=wall_sensor) for p in _outer_polys_sorted(polys))))
    dmap = _resolve_edge_dmap(raw_loops, dist_map, nav_mask, start_rc, res)
    return [_rotate_closed_loop(loop, start_rc, dist_map=dmap, mask=mask) for loop in raw_loops]


def _extract_edge_loop(mask: np.ndarray, start_rc: tuple, inside_shift_cells: float = 0.26, dist_map: np.ndarray = None, res: float = 0.05, nav_mask: np.ndarray = None, wall_sensor: str = "right") -> list:
    """Trace the primary orthogonal perimeter contour of mask."""
    loops = _extract_edge_loops(mask, start_rc, inside_shift_cells=inside_shift_cells, dist_map=dist_map, res=res, nav_mask=nav_mask, wall_sensor=wall_sensor)
    return loops[0] if loops else []


def _flood_holes_from_seeds(holes: np.ndarray, seeds_mask: np.ndarray) -> np.ndarray:
    hh, ww = holes.shape
    er, ec = np.nonzero(seeds_mask)
    vis, q = np.zeros_like(holes, dtype=bool), deque()
    for r, c in zip(er.tolist(), ec.tolist()):
        vis[r, c] = True
        q.append((r, c))
    while q:
        enqueue_hole_nbrs(holes, vis, q, *q.popleft(), hh, ww)
    return vis


def _extract_hole_comp(interior: np.ndarray, comp_vis: np.ndarray, r0: int, c0: int) -> list:
    hh, ww, comp, q = interior.shape[0], interior.shape[1], [], deque([(r0, c0)])
    comp_vis[r0, c0] = True
    while q:
        pt = q.popleft()
        comp.append(pt)
        enqueue_hole_nbrs(interior, comp_vis, q, pt[0], pt[1], hh, ww)
    return comp


def _maybe_add_hole_loop(loops: list, interior, comp_vis, r0: int, c0: int, edge_cleanable, inside_shift_cells: float, min_area_m2: float, res: float, wall_sensor: str = "right") -> None:
    if comp_vis[r0, c0]:
        return
    loop = build_hole_loop(_extract_hole_comp(interior, comp_vis, r0, c0), interior.shape, edge_cleanable, inside_shift_cells, min_area_m2, res, _clean_orthogonal_ring_rc, wall_sensor=wall_sensor)
    if loop is not None:
        loops.append(loop)


def _extract_furniture_loops(
    edge_cleanable: np.ndarray, z_mask: np.ndarray, res: float,
    inside_shift_cells: float = 0.26, min_area_m2: float = 0.18,
    wall_sensor: str = "right",
) -> list:
    """Extract crisp perimeter edging loops around interior furniture obstacles."""
    holes = (~edge_cleanable) & z_mask
    if not np.any(holes):
        return []
    hh, ww, pzm = holes.shape[0], holes.shape[1], np.pad(z_mask, 1, mode="constant", constant_values=False)
    on_edge = holes & ((~pzm[0:hh, 1 : ww + 1]) | (~pzm[2 : hh + 2, 1 : ww + 1]) | (~pzm[1 : hh + 1, 0:ww]) | (~pzm[1 : hh + 1, 2 : ww + 2]))
    interior = holes & (~_flood_holes_from_seeds(holes, on_edge))
    ir, ic = np.nonzero(interior)
    comp_vis, loops = np.zeros_like(interior, dtype=bool), []
    for r0, c0 in zip(ir.tolist(), ic.tolist()):
        _maybe_add_hole_loop(loops, interior, comp_vis, r0, c0, edge_cleanable, inside_shift_cells, min_area_m2, res, wall_sensor=wall_sensor)
    return loops


def _edge_sample_ts(length: float, off: float) -> list:
    span = max(0.0, length - 2.0 * off)
    if length <= 0.56 or span <= 1e-6:
        return [0.5]
    n_s = max(1, int(math.ceil(span / 0.25)))
    return [(off + span * k / float(n_s)) / length for k in range(n_s + 1)]


def _single_edge_midpoint(a: dict, dx: float, dy: float, length: float, off: float, idx: int, yaw: float) -> list:
    t = (off / length) if idx == 0 else (1.0 - off / length)
    return [(idx, round(float(a["x"]) + t * dx, 3), round(float(a["y"]) + t * dy, 3), yaw, length, 0, 0)]


def _sample_single_edge(ring: list, idx: int, n: int, edge_safe, res: float, ox: float, oy: float, h: int, w: int) -> list:
    a, b = ring[idx], ring[(idx + 1) % n]
    dx, dy = float(b["x"]) - float(a["x"]), float(b["y"]) - float(a["y"])
    length = math.hypot(dx, dy)
    if length < 0.12:
        return []
    off, yaw = min(0.5 * length, 0.28), round(math.atan2(dy, dx), 3)
    if edge_safe is None:
        return _single_edge_midpoint(a, dx, dy, length, off, idx, yaw)
    return sample_edge_on_mask(a, b, dx, dy, length, off, idx, yaw, edge_safe, res, ox, oy, h, w, _edge_sample_ts)


def _sample_edge_entry_points(ring: list, n: int, edge_safe, res: float, ox: float, oy: float, h: int, w: int, idxs) -> list:
    out = []
    for idx in idxs:
        out.extend(_sample_single_edge(ring, idx, n, edge_safe, res, ox, oy, h, w))
    return out


def _score_geodesic_entries(samples: list, edge_safe, ref_xy: tuple, res: float, ox: float, oy: float, h: int) -> tuple:
    rx, ry = float(ref_xy[0]), float(ref_xy[1])
    dmap = _dijkstra_dist_map(edge_safe, ((h - 1) - (ry - oy) / res, (rx - ox) / res), targets={(s[5], s[6]) for s in samples} or None, res=res)
    return min(samples, key=lambda s: geo_entry_score(s, dmap, edge_safe, rx, ry, res, _best_dmap_neighborhood))


def _score_legacy_entries(samples: list, ref_xy) -> tuple:
    if ref_xy is None:
        return min(samples, key=lambda s: -s[4])
    rx, ry = float(ref_xy[0]), float(ref_xy[1])
    return min(samples, key=lambda s: math.hypot(s[1] - rx, s[2] - ry) + (0.5 if s[4] < 0.36 else 0.0))


def _can_use_geodesic_entry(edge_safe, ref_xy, h: int, w: int) -> bool:
    return edge_safe is not None and ref_xy is not None and h > 0 and w > 0


def _pick_best_entry(samples: list, edge_safe, ref_xy, res: float, ox: float, oy: float, h: int, use_geo: bool) -> tuple:
    if use_geo:
        return _score_geodesic_entries(samples, edge_safe, ref_xy, res, ox, oy, h)[:4]
    return _score_legacy_entries(samples, ref_xy)[:4]


def _entry_idxs_for_mode(n: int, use_geo: bool):
    return range(n) if use_geo else (n - 1, 0)


def choose_loop_entry_mid_edge(
    work_wps: list, edge_safe=None, ref_xy: tuple = None,
    res: float = 0.05, ox: float = 0.0, oy: float = 0.0, h: int = 0, w: int = 0,
) -> list:
    """Rotate a closed edge ring to start mid-edge at the shortest-path point from ref_xy."""
    if len(work_wps) < 4 or (edge_safe is None and not work_wps[0].get("corner")):
        return work_wps
    ring, n, use_geo = work_wps[:-1], len(work_wps) - 1, _can_use_geodesic_entry(edge_safe, ref_xy, h, w)
    samples = _sample_edge_entry_points(ring, n, edge_safe, res, ox, oy, h, w, _entry_idxs_for_mode(n, use_geo))
    if not samples:
        return work_wps
    best_i, mx, my, yaw_ab = _pick_best_entry(samples, edge_safe, ref_xy, res, ox, oy, h, use_geo)
    a = ring[best_i]
    mid = {"x": mx, "y": my, "yaw": yaw_ab, "zone_id": a["zone_id"], "zone_name": a["zone_name"], "phase": a.get("phase", "edge"), "action": "drive"}
    return [mid] + ring[best_i + 1 :] + ring[: best_i + 1] + [dict(mid)]


def _entry_world_pts(edge_loop: list, res: float, ox: float, oy: float, h: int) -> tuple:
    pts = [(ox + c * res, oy + (h - 1 - r) * res) for r, c in edge_loop]
    perim = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:]))
    return pts, perim


def _find_edge_entry(edge_loop: list, wall_occ: np.ndarray, ref_xy: tuple, res: float, ox: float, oy: float, h: int, w: int):
    if len(edge_loop) < 3:
        return None
    world_pts, perim = _entry_world_pts(edge_loop, res, ox, oy, h)
    if perim < 1.2:
        return None
    mx, my = world_pts[0]
    yaw = round(math.atan2(world_pts[1][1] - my, world_pts[1][0] - mx), 3)
    return {"x": round(mx, 3), "y": round(my, 3), "yaw": yaw, "perimeter_m": round(perim, 2)}
