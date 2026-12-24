# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Orthogonal perimeter ring cleaning, rotation, and furniture-hole loop extraction."""

from collections import deque
import math

import numpy as np

from map_cleaner import _trace_boundary_polygons
from planner.edge_tighten import build_wall_aware_inward_lines, simplify_preserving_ortho, tighten_edge_ring
from planner.grid_routing import _dijkstra_dist_map, _line_clear_on_mask, _nearest_true_rc


def _grid_edge_adjacent_free(mask: np.ndarray, p0: tuple, p1: tuple) -> bool:
    """Return True if every 0.5-cell step along grid segment p0->p1 has free mask on >=1 side."""
    h, w = mask.shape
    x0, y0, x1, y1 = float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return True
    nx, ny = -dy / dist, dx / dist
    steps = max(2, int(math.ceil(dist * 2.0)))
    for k in range(1, steps):
        t = k / float(steps)
        sx, sy = x0 + t * dx, y0 + t * dy
        if not any(
            0 <= int(math.floor(sy + sign * ny)) < h
            and 0 <= int(math.floor(sx + sign * nx)) < w
            and bool(mask[int(math.floor(sy + sign * ny)), int(math.floor(sx + sign * nx))])
            for sign in (-0.5, 0.5)
        ):
            return False
    return True


def _is_collinear_3(a, b, c) -> bool:
    return (a[0] == b[0] == c[0]) or (a[1] == b[1] == c[1])


def _merge_collinear_corners(corner_xy_pts: list) -> list:
    merged = []
    for p in corner_xy_pts:
        if len(merged) >= 2 and _is_collinear_3(merged[-2], merged[-1], p):
            merged[-1] = p
        else:
            merged.append(p)
    while len(merged) >= 3:
        if _is_collinear_3(merged[-2], merged[-1], merged[0]):
            merged.pop()
        elif _is_collinear_3(merged[-1], merged[0], merged[1]):
            merged.pop(0)
        else:
            break
    return merged


def _ubump_collapse_ok(mask: np.ndarray, p0, p3, e_short: float, l1: float, l2: float, dot: float, s: float) -> bool:
    if not (e_short <= 2.4 * s and dot < 0 and min(l1, l2) <= 1.6 * s):
        return False
    return _line_clear_on_mask(mask, (p0[1] - 0.5, p0[0] - 0.5), (p3[1] - 0.5, p3[0] - 0.5)) and _grid_edge_adjacent_free(mask, p0, p3)


def _should_collapse_step(merged: list, idx: int, mask: np.ndarray, mode: str, res: float = 0.05) -> bool:
    m, s = len(merged), 0.05 / max(0.01, float(res))
    p0, p1, p2, p3 = merged[(idx - 1) % m], merged[idx], merged[(idx + 1) % m], merged[(idx + 2) % m]
    d1, d2 = (p1[0] - p0[0], p1[1] - p0[1]), (p3[0] - p2[0], p3[1] - p2[1])
    l1, l2, dot, e_short = math.hypot(*d1), math.hypot(*d2), d1[0] * d2[0] + d1[1] * d2[1], math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    if l1 < s or l2 < s:
        return False
    if mode == "ubump":
        return _ubump_collapse_ok(mask, p0, p3, e_short, l1, l2, dot, s)
    return e_short <= 0.65 * s and dot > 0 and _grid_edge_adjacent_free(mask, p0, p3)


def _collapse_stairsteps(merged: list, mask: np.ndarray, mode: str, passes: int, res: float = 0.05):
    for _ in range(passes):
        changed = False
        idx = 0
        while idx < len(merged) and len(merged) >= 6:
            if _should_collapse_step(merged, idx, mask, mode, res=res):
                i1, i2 = idx, (idx + 1) % len(merged)
                for j in sorted((i1, i2), reverse=True):
                    merged.pop(j)
                if i2 < i1:
                    idx = max(0, idx - 1)
                changed = True
                continue
            idx += 1
        if not changed:
            break


def _signed_world_area2(pts: list, is_rc: bool = False) -> float:
    n = len(pts)
    if is_rc:
        return sum(
            float(pts[i][1]) * (-float(pts[(i + 1) % n][0]))
            - float(pts[(i + 1) % n][1]) * (-float(pts[i][0]))
            for i in range(n)
        )
    return sum(
        float(pts[i][0]) * (-float(pts[(i + 1) % n][1]))
        - float(pts[(i + 1) % n][0]) * (-float(pts[i][1]))
        for i in range(n)
    )


def _build_inward_lines(simp: list, inside_shift_cells: float, mask: np.ndarray) -> list:
    # simp is already oriented to want_ccw, so (dy/L, -dx/L) is deterministically inward.
    m = len(simp)
    total_in = 0.5 + inside_shift_cells
    lines = []
    for i in range(m):
        ax, ay = float(simp[i][0]), float(simp[i][1])
        bx, by = float(simp[(i + 1) % m][0]), float(simp[(i + 1) % m][1])
        dx, dy = bx - ax, by - ay
        L = math.hypot(dx, dy)
        if L < 1e-6:
            continue
        nx, ny = dy / L, -dx / L
        lines.append((ax + total_in * nx, ay + total_in * ny, dx / L, dy / L, ax, ay, bx, by))
    return lines


def _project_into_mask(cr: float, cc: float, mask: np.ndarray, max_snap: float = 2.0) -> tuple:
    h, w = mask.shape
    ir, ic = min(h - 1, max(0, int(round(cr)))), min(w - 1, max(0, int(round(cc))))
    if mask[ir, ic]:
        return cr, cc
    snap = _nearest_true_rc(mask, (cr, cc))
    if snap is not None:
        d = math.hypot(snap[0] - cr, snap[1] - cc)
        if d <= max_snap:
            return float(snap[0]), float(snap[1])
        if d > 1e-6:
            t = min(1.0, max_snap / d)
            return float(cr + t * (snap[0] - cr)), float(cc + t * (snap[1] - cc))
    return cr, cc


def _intersect_shifted_lines(lines: list, mask: np.ndarray, total_in: float = 0.76, res: float = 0.05) -> list:
    ln = len(lines)
    miter_lim = min(3.5 * (0.05 / max(0.01, float(res))), 2.2 * max(0.5, float(total_in)))
    dedup_d = max(0.4, 0.02 / max(0.01, float(res)))
    max_snap = max(2.0, 0.10 / max(0.01, float(res)))
    out_rc = []
    for i in range(ln):
        p1x, p1y, u1x, u1y = lines[i][:4]
        p2x, p2y, u2x, u2y, st2x, st2y = lines[(i + 1) % ln][:6]
        det = u1x * (-u2y) - u1y * (-u2x)
        cr, cc = round(p2y - 0.5, 3), round(p2x - 0.5, 3)
        if abs(det) > 0.35:
            t1 = ((p2x - p1x) * (-u2y) - (p2y - p1y) * (-u2x)) / det
            ix, iy = p1x + t1 * u1x, p1y + t1 * u1y
            if math.hypot(ix - st2x, iy - st2y) <= miter_lim:
                cr, cc = round(iy - 0.5, 3), round(ix - 0.5, 3)
        cr, cc = _project_into_mask(cr, cc, mask, max_snap=max_snap)
        if not out_rc or math.hypot(cr - out_rc[-1][0], cc - out_rc[-1][1]) >= dedup_d:
            out_rc.append((cr, cc))
    while len(out_rc) >= 3 and math.hypot(out_rc[-1][0] - out_rc[0][0], out_rc[-1][1] - out_rc[0][1]) < dedup_d:
        out_rc.pop()
    return out_rc


def _try_smooth_ledge(pts: list, i: int, mask: np.ndarray, max_step: float = 2.4, min_l: float = 3.0, max_lead: float = 3.2):
    n = len(pts)
    p0, p1, p2, p3 = pts[(i - 1) % n], pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
    step_l = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    if step_l <= 0.4 or step_l > max_step:
        return None
    l_in = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    l_out = math.hypot(p3[0] - p2[0], p3[1] - p2[1])
    if min(l_in, l_out) < min_l:
        return None
    a0 = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    a1 = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    a2 = math.atan2(p3[1] - p2[1], p3[0] - p2[0])
    t1 = math.atan2(math.sin(a1 - a0), math.cos(a1 - a0))
    t2 = math.atan2(math.sin(a2 - a1), math.cos(a2 - a1))
    if abs(t1) < 0.55 or abs(t2) < 0.55 or t1 * t2 >= 0.0:
        return None
    lead = min(max_lead, l_out * 0.45)
    dx2, dy2 = (p3[0] - p2[0]) / l_out, (p3[1] - p2[1]) / l_out
    tgt = (round(p2[0] + lead * dx2, 3), round(p2[1] + lead * dy2, 3))
    if _line_clear_on_mask(mask, p1, tgt):
        return tgt
    return None


def _smooth_micro_ledges(ring_rc: list, mask: np.ndarray, max_step: float = 2.4, res: float = 0.05) -> list:
    if len(ring_rc) < 5:
        return ring_rc
    r_f = max(0.01, float(res))
    min_l = 0.15 / r_f
    max_lead = 0.16 / r_f
    closed = math.hypot(ring_rc[0][0] - ring_rc[-1][0], ring_rc[0][1] - ring_rc[-1][1]) < max(0.4, 0.02 / r_f)
    pts = list(ring_rc[:-1]) if closed else list(ring_rc)
    i = 0
    while i < len(pts) and len(pts) >= 5:
        tgt = _try_smooth_ledge(pts, i, mask, max_step=max_step, min_l=min_l, max_lead=max_lead)
        if tgt is not None:
            j = (i + 1) % len(pts)
            pts[j] = tgt
            i += 2
            continue
        i += 1
    if closed and len(pts) >= 3:
        pts.append(pts[0])
    return pts


def _enforce_ring_winding(out_rc: list, want_ccw: bool) -> list:
    if len(out_rc) < 3:
        return out_rc
    closed = math.hypot(out_rc[0][0] - out_rc[-1][0], out_rc[0][1] - out_rc[-1][1]) < 0.4
    ring_chk = out_rc[:-1] if closed else out_rc
    a2_out = _signed_world_area2(ring_chk, is_rc=True)
    if (want_ccw and a2_out < 0.0) or ((not want_ccw) and a2_out > 0.0):
        res = list(reversed(ring_chk))
    else:
        res = list(ring_chk)
    if len(res) >= 3:
        res.append(res[0])
    return res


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


def _clean_orthogonal_ring_rc(corner_xy_pts: list, inside_shift_cells: float, mask: np.ndarray, is_hole: bool = False, res: float = 0.05, edge_tighten_ctx: dict = None) -> list:
    """Convert an axis-aligned pixel-corner loop into clean intersections at exact inward offset."""
    if len(corner_xy_pts) < 4:
        return []
    r_f = max(0.01, float(res))
    simp = _simplify_ring_corners(corner_xy_pts, mask, r_f)
    want_ccw = not is_hole
    a2_w = _signed_world_area2(simp, is_rc=False)
    if (want_ccw and a2_w < 0.0) or ((not want_ccw) and a2_w > 0.0):
        simp.reverse()
    lines = _build_ring_lines(simp, inside_shift_cells, mask, is_hole, edge_tighten_ctx)
    if len(lines) < 3:
        return []
    sm = _smooth_micro_ledges(_enforce_ring_winding(_intersect_shifted_lines(lines, mask, total_in=0.5 + inside_shift_cells, res=r_f), want_ccw), mask, max_step=0.025 / r_f, res=r_f)
    return sm if is_hole else tighten_edge_ring(sm, mask, edge_tighten_ctx, r_f)


def _best_dmap_neighborhood(dist_map: np.ndarray, ri: int, ci: int, mask: np.ndarray = None) -> float:
    dh, dw = dist_map.shape
    best_g = float("inf")
    for dr in (-1, 0, 1):
        nr = ri + dr
        if 0 <= nr < dh:
            for dc in (-1, 0, 1):
                nc = ci + dc
                if 0 <= nc < dw and (mask is None or bool(mask[nr, nc])):
                    val = float(dist_map[nr, nc])
                    if val < best_g:
                        best_g = val
    return best_g


def _rotate_closed_loop(loop_rc: list, ref_rc: tuple, dist_map: np.ndarray = None, mask: np.ndarray = None) -> list:
    if not loop_rc or len(loop_rc) < 3:
        return list(loop_rc)
    closed = math.hypot(loop_rc[0][0] - loop_rc[-1][0], loop_rc[0][1] - loop_rc[-1][1]) < 1.0
    ring = list(loop_rc[:-1]) if closed else list(loop_rc)
    sr, sc = float(ref_rc[0]), float(ref_rc[1])
    if dist_map is not None:
        best_i = min(
            range(len(ring)),
            key=lambda i: (
                _best_dmap_neighborhood(dist_map, int(round(ring[i][0])), int(round(ring[i][1])), mask=mask),
                (ring[i][0] - sr) ** 2 + (ring[i][1] - sc) ** 2,
            ),
        )
    else:
        best_i = min(range(len(ring)), key=lambda i: (ring[i][0] - sr) ** 2 + (ring[i][1] - sc) ** 2)
    rot = ring[best_i:] + ring[:best_i]
    if closed:
        rot.append(rot[0])
    return rot


def _loop_dmap(raw_loops: list, nav_mask: np.ndarray, start_rc: tuple, res: float):
    nh, nw = nav_mask.shape
    targets = {
        (ir, ic) for loop in raw_loops for r, c in loop
        if 0 <= (ir := int(round(r))) < nh and 0 <= (ic := int(round(c))) < nw and nav_mask[ir, ic]
    }
    return _dijkstra_dist_map(nav_mask, start_rc, targets=targets or None, res=res)


def _outer_polys_sorted(polys: list) -> list:
    return sorted([p for p in polys if _signed_world_area2(p, is_rc=False) < 0.0] or polys, key=len, reverse=True)


def _extract_edge_loops(mask: np.ndarray, start_rc: tuple, inside_shift_cells: float = 0.26, dist_map: np.ndarray = None, res: float = 0.05, nav_mask: np.ndarray = None, edge_tighten_ctx: dict = None) -> list:
    """Trace all crisp world-CCW orthogonal outer perimeter contours of mask, sorted longest first."""
    polys = _trace_boundary_polygons(mask)
    if not polys:
        return []
    raw_loops = [lp for poly in _outer_polys_sorted(polys) if (lp := _clean_orthogonal_ring_rc(poly, inside_shift_cells=inside_shift_cells, mask=mask, is_hole=False, res=res, edge_tighten_ctx=edge_tighten_ctx))]
    if dist_map is None and nav_mask is not None and raw_loops:
        dist_map = _loop_dmap(raw_loops, nav_mask, start_rc, res)
    return [_rotate_closed_loop(loop, start_rc, dist_map=dist_map, mask=mask) for loop in raw_loops]


def _extract_edge_loop(mask: np.ndarray, start_rc: tuple, inside_shift_cells: float = 0.26, dist_map: np.ndarray = None, res: float = 0.05, nav_mask: np.ndarray = None) -> list:
    """Trace the primary world-CCW orthogonal perimeter contour of mask."""
    loops = _extract_edge_loops(mask, start_rc, inside_shift_cells=inside_shift_cells, dist_map=dist_map, res=res, nav_mask=nav_mask)
    return loops[0] if loops else []


def _flood_holes_from_seeds(holes: np.ndarray, seeds_mask: np.ndarray) -> np.ndarray:
    hh, ww = holes.shape
    er, ec = np.nonzero(seeds_mask)
    vis = np.zeros_like(holes, dtype=bool)
    q = deque()
    for r, c in zip(er.tolist(), ec.tolist()):
        vis[r, c] = True
        q.append((r, c))
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < hh and 0 <= nc < ww and holes[nr, nc] and not vis[nr, nc]:
                vis[nr, nc] = True
                q.append((nr, nc))
    return vis


def _extract_hole_comp(interior: np.ndarray, comp_vis: np.ndarray, r0: int, c0: int) -> list:
    hh, ww = interior.shape
    comp = []
    q = deque([(r0, c0)])
    comp_vis[r0, c0] = True
    while q:
        r, c = q.popleft()
        comp.append((r, c))
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < hh and 0 <= nc < ww and interior[nr, nc] and not comp_vis[nr, nc]:
                comp_vis[nr, nc] = True
                q.append((nr, nc))
    return comp


def _extract_furniture_loops(
    edge_cleanable: np.ndarray,
    z_mask: np.ndarray,
    res: float,
    inside_shift_cells: float = 0.26,
    min_area_m2: float = 0.18,
) -> list:
    """Extract crisp world-CW perimeter edging loops around interior furniture obstacles."""
    holes = (~edge_cleanable) & z_mask
    if not np.any(holes):
        return []
    hh, ww = holes.shape
    pzm = np.pad(z_mask, 1, mode="constant", constant_values=False)
    on_edge = holes & ((~pzm[0:hh, 1 : ww + 1]) | (~pzm[2 : hh + 2, 1 : ww + 1]) | (~pzm[1 : hh + 1, 0:ww]) | (~pzm[1 : hh + 1, 2 : ww + 2]))
    interior = holes & (~_flood_holes_from_seeds(holes, on_edge))
    ir, ic = np.nonzero(interior)
    comp_vis = np.zeros_like(interior, dtype=bool)
    loops = []
    for r0, c0 in zip(ir.tolist(), ic.tolist()):
        if comp_vis[r0, c0]:
            continue
        comp = _extract_hole_comp(interior, comp_vis, r0, c0)
        if len(comp) * res * res < min_area_m2:
            continue
        hole_mask = np.zeros_like(interior, dtype=bool)
        for r, c in comp:
            hole_mask[r, c] = True
        polys = _trace_boundary_polygons(hole_mask)
        if not polys:
            continue
        polys.sort(key=len, reverse=True)
        loop = _clean_orthogonal_ring_rc(polys[0], inside_shift_cells=inside_shift_cells, mask=edge_cleanable, is_hole=True, res=res)
        if len(loop) >= 4:
            loops.append(loop)
    return loops


def _edge_sample_ts(length: float, off: float) -> list:
    span = max(0.0, length - 2.0 * off)
    if length <= 0.56 or span <= 1e-6:
        return [0.5]
    n_s = max(1, int(math.ceil(span / 0.25)))
    return [(off + span * k / float(n_s)) / length for k in range(n_s + 1)]


def _sample_single_edge(ring: list, idx: int, n: int, edge_safe, res: float, ox: float, oy: float, h: int, w: int) -> list:
    a, b = ring[idx], ring[(idx + 1) % n]
    dx, dy = float(b["x"]) - float(a["x"]), float(b["y"]) - float(a["y"])
    length = math.hypot(dx, dy)
    if length < 0.12:
        return []
    off, yaw = min(0.5 * length, 0.28), round(math.atan2(dy, dx), 3)
    if edge_safe is None:
        t = (off / length) if idx == 0 else (1.0 - off / length)
        return [(idx, round(float(a["x"]) + t * dx, 3), round(float(a["y"]) + t * dy, 3), yaw, length, 0, 0)]
    out = []
    for t in _edge_sample_ts(length, off):
        mx, my = round(float(a["x"]) + t * dx, 3), round(float(a["y"]) + t * dy, 3)
        cr, cc = int(round((h - 1) - (my - oy) / res)), int(round((mx - ox) / res))
        if 0 <= cr < h and 0 <= cc < w and bool(edge_safe[cr, cc]):
            out.append((idx, mx, my, yaw, length, cr, cc))
    return out


def _sample_edge_entry_points(ring: list, n: int, edge_safe, res: float, ox: float, oy: float, h: int, w: int, idxs) -> list:
    out = []
    for idx in idxs:
        out.extend(_sample_single_edge(ring, idx, n, edge_safe, res, ox, oy, h, w))
    return out


def _score_geodesic_entries(samples: list, edge_safe, ref_xy: tuple, res: float, ox: float, oy: float, h: int) -> tuple:
    rx, ry = float(ref_xy[0]), float(ref_xy[1])
    ref_rc = ((h - 1) - (ry - oy) / res, (rx - ox) / res)
    targets = {(s[5], s[6]) for s in samples}
    dmap = _dijkstra_dist_map(edge_safe, ref_rc, targets=targets or None, res=res)
    def _key(s):
        geo_m = _best_dmap_neighborhood(dmap, s[5], s[6], mask=edge_safe) * res
        euc_m = math.hypot(s[1] - rx, s[2] - ry)
        if math.isfinite(geo_m):
            return geo_m + (0.12 if s[4] < 0.36 else 0.0) + 1e-3 * euc_m
        return 1e6 + euc_m + (0.5 if s[4] < 0.36 else 0.0)
    return min(samples, key=_key)


def _score_legacy_entries(samples: list, ref_xy) -> tuple:
    if ref_xy is None:
        return min(samples, key=lambda s: -s[4])
    rx, ry = float(ref_xy[0]), float(ref_xy[1])
    return min(samples, key=lambda s: math.hypot(s[1] - rx, s[2] - ry) + (0.5 if s[4] < 0.36 else 0.0))


def _can_use_geodesic_entry(edge_safe, ref_xy, h: int, w: int) -> bool:
    return edge_safe is not None and ref_xy is not None and h > 0 and w > 0


def choose_loop_entry_mid_edge(
    work_wps: list, edge_safe=None, ref_xy: tuple = None,
    res: float = 0.05, ox: float = 0.0, oy: float = 0.0, h: int = 0, w: int = 0,
) -> list:
    """Rotate a closed edge ring to start mid-edge at the shortest-path point from ref_xy."""
    if len(work_wps) < 4 or (edge_safe is None and not work_wps[0].get("corner")):
        return work_wps
    ring, n, use_geo = work_wps[:-1], len(work_wps) - 1, _can_use_geodesic_entry(edge_safe, ref_xy, h, w)
    samples = _sample_edge_entry_points(ring, n, edge_safe, res, ox, oy, h, w, range(n) if use_geo else (n - 1, 0))
    if not samples:
        return work_wps
    best_i, mx, my, yaw_ab = (_score_geodesic_entries(samples, edge_safe, ref_xy, res, ox, oy, h) if use_geo else _score_legacy_entries(samples, ref_xy))[:4]
    a = ring[best_i]
    mid = {"x": mx, "y": my, "yaw": yaw_ab, "zone_id": a["zone_id"], "zone_name": a["zone_name"], "phase": a.get("phase", "edge"), "action": "drive"}
    return [mid] + ring[best_i + 1 :] + ring[: best_i + 1] + [dict(mid)]


def _find_edge_entry(edge_loop: list, wall_occ: np.ndarray, ref_xy: tuple, res: float, ox: float, oy: float, h: int, w: int):
    if len(edge_loop) < 3:
        return None
    perim = 0.0
    world_pts = []
    for r, c in edge_loop:
        wx, wy = ox + c * res, oy + (h - 1 - r) * res
        if world_pts:
            perim += math.hypot(wx - world_pts[-1][0], wy - world_pts[-1][1])
        world_pts.append((wx, wy))
    if perim < 1.2:
        return None
    mx, my = world_pts[0]
    yaw = round(math.atan2(world_pts[1][1] - my, world_pts[1][0] - mx), 3) if len(world_pts) >= 2 else 0.0
    return {"x": round(mx, 3), "y": round(my, 3), "yaw": yaw, "perimeter_m": round(perim, 2)}
