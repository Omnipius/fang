#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Boustrophedon room/zone coverage path planner with kinematic corners & leg-maze probing."""

from collections import deque
import heapq
import math
import os

import numpy as np
from PIL import Image, ImageDraw

from map_cleaner import _dp_simplify_closed, _trace_boundary_polygons

try:
    from kinematics_calibrator import load_kinematics
except Exception:
    load_kinematics = None

NEATO_FRONT_X = 0.1525
NEATO_HALF_W = 0.1680
NEATO_REAR_R = 0.1836
NEATO_CORNER_SWING_R = 0.2269
NEATO_BRUSH_OFFSET_X = 0.105


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _disk_erosion(mask: np.ndarray, radius_cells: float) -> np.ndarray:
    """Erode a boolean 2D grid by a Euclidean disk structuring element."""
    rf = float(radius_cells)
    if rf <= 0.0:
        return mask.copy()
    r = int(math.ceil(rf))
    h, w = mask.shape
    padded = np.pad(mask, r, mode="constant", constant_values=False)
    eroded = np.ones((h, w), dtype=bool)
    r2 = rf * rf + 1e-6
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r2:
                eroded &= padded[r + dy : r + dy + h, r + dx : r + dx + w]
    return eroded


def _box_erosion(mask: np.ndarray, radius_cells: int) -> np.ndarray:
    """Erode a boolean 2D grid by a Chebyshev square structuring element (preserves crisp 90-deg corners)."""
    r = int(radius_cells)
    if r <= 0:
        return mask.copy()
    h, w = mask.shape
    padded = np.pad(mask, r, mode="constant", constant_values=False)
    eroded = np.ones((h, w), dtype=bool)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            eroded &= padded[r + dy : r + dy + h, r + dx : r + dx + w]
    return eroded


def _disk_dilation(mask: np.ndarray, radius_cells: float) -> np.ndarray:
    """Dilate a boolean 2D grid by a fractional Euclidean disk structuring element."""
    rf = float(radius_cells)
    if rf <= 0.0:
        return mask.copy()
    r = int(math.ceil(rf))
    h, w = mask.shape
    padded = np.pad(mask, r, mode="constant", constant_values=False)
    out = np.zeros((h, w), dtype=bool)
    r2 = rf * rf + 1e-6
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r2:
                out |= padded[r + dy : r + dy + h, r + dx : r + dx + w]
    return out


def _keep_reachable_component(mask: np.ndarray, start_rc: tuple) -> np.ndarray:
    """Keep only the main 4-connected component reachable from start_rc, dropping isolated pockets."""
    rows, cols = np.where(mask)
    if len(rows) == 0:
        return mask.copy()
    sr, sc = int(round(start_rc[0])), int(round(start_rc[1]))
    best_i = int(np.argmin((rows - sr) ** 2 + (cols - sc) ** 2))
    seed_r, seed_c = int(rows[best_i]), int(cols[best_i])
    h, w = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    q = deque([(seed_r, seed_c)])
    visited[seed_r, seed_c] = True
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and not visited[nr, nc]:
                visited[nr, nc] = True
                q.append((nr, nc))
    if int(np.count_nonzero(visited)) >= 0.45 * int(np.count_nonzero(mask)):
        return visited
    return mask.copy()


def _rasterize_polygon(poly: list, w: int, h: int, res: float, ox: float, oy: float) -> np.ndarray:
    img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(img)
    pts = [
        (int(round((float(wx) - ox) / res)), h - 1 - int(round((float(wy) - oy) / res)))
        for wx, wy in poly
    ]
    if len(pts) >= 3:
        draw.polygon(pts, fill=1, outline=1)
    return np.array(img, dtype=bool)


def _poly_centroid(poly: list) -> tuple:
    n = max(1, len(poly))
    return (sum(float(p[0]) for p in poly) / n, sum(float(p[1]) for p in poly) / n)


def _line_clear_on_mask(mask: np.ndarray, p0: tuple, p1: tuple) -> bool:
    """Check whether the straight segment from p0 to p1 in (r, c) stays inside mask."""
    h, w = mask.shape
    r0, c0 = float(p0[0]), float(p0[1])
    r1, c1 = float(p1[0]), float(p1[1])
    dist = math.hypot(r1 - r0, c1 - c0)
    steps = max(2, int(math.ceil(dist * 2.5)))
    for k in range(steps + 1):
        t = k / float(steps)
        rr = int(round(r0 + t * (r1 - r0)))
        cc = int(round(c0 + t * (c1 - c0)))
        if not (0 <= rr < h and 0 <= cc < w and mask[rr, cc]):
            return False
    return True


def _nearest_true_rc(mask: np.ndarray, rc: tuple):
    r, c = int(round(rc[0])), int(round(rc[1]))
    h, w = mask.shape
    if 0 <= r < h and 0 <= c < w and mask[r, c]:
        return (r, c)
    rows, cols = np.where(mask)
    if len(rows) == 0:
        return None
    idx = int(np.argmin((rows - r) ** 2 + (cols - c) ** 2))
    return (int(rows[idx]), int(cols[idx]))


def _dijkstra_dist_map(
    mask: np.ndarray,
    start_rc: tuple,
    bound_box: tuple = None,
    targets: set = None,
) -> np.ndarray:
    """8-connected Euclidean grid distance field from start_rc on mask, optionally clipped to ROI and target set."""
    h, w = mask.shape
    dist = np.full((h, w), np.inf, dtype=np.float64)
    s = _nearest_true_rc(mask, start_rc)
    if s is None:
        return dist
    r_lo, r_hi, c_lo, c_hi = bound_box if bound_box is not None else (0, h - 1, 0, w - 1)
    r_lo = min(r_lo, s[0])
    r_hi = max(r_hi, s[0])
    c_lo = min(c_lo, s[1])
    c_hi = max(c_hi, s[1])
    rem_targets = set(targets) if targets else None
    dist[s] = 0.0
    pq = [(0.0, s[0], s[1])]
    rt2 = math.sqrt(2.0)
    nbrs = (
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, rt2), (-1, 1, rt2), (1, -1, rt2), (1, 1, rt2),
    )
    while pq:
        d, cr, cc = heapq.heappop(pq)
        if d > dist[cr, cc] + 1e-9:
            continue
        if rem_targets is not None and (cr, cc) in rem_targets:
            rem_targets.discard((cr, cc))
            if not rem_targets:
                break
        for dr, dc, cost in nbrs:
            nr, nc = cr + dr, cc + dc
            if r_lo <= nr <= r_hi and c_lo <= nc <= c_hi and mask[nr, nc]:
                if dr != 0 and dc != 0 and not (mask[cr + dr, cc] and mask[cr, cc + dc]):
                    continue
                nd = d + cost
                if nd < dist[nr, nc] - 1e-9:
                    dist[nr, nc] = nd
                    heapq.heappush(pq, (nd, nr, nc))
    return dist


def _distance_from_obstacles(obs_mask: np.ndarray, bound_box: tuple = None, max_dist: float = 12.0) -> np.ndarray:
    """Exact 8-connected Euclidean distance transform (in cells) from occupied obstacle pixels within ROI."""
    h, w = obs_mask.shape
    dist = np.full((h, w), 999.0, dtype=np.float64)
    r_lo, r_hi, c_lo, c_hi = bound_box if bound_box is not None else (0, h - 1, 0, w - 1)
    sub = obs_mask[r_lo : r_hi + 1, c_lo : c_hi + 1]
    if not np.any(sub):
        return dist
    ys, xs = np.where(sub)
    pq = []
    for rr, cc in zip(ys.tolist(), xs.tolist()):
        r, c = int(rr) + r_lo, int(cc) + c_lo
        dist[r, c] = 0.0
        pq.append((0.0, r, c))
    heapq.heapify(pq)
    rt2 = math.sqrt(2.0)
    nbrs = (
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, rt2), (-1, 1, rt2), (1, -1, rt2), (1, 1, rt2),
    )
    while pq:
        d, cr, cc = heapq.heappop(pq)
        if d > dist[cr, cc] + 1e-9 or d >= max_dist:
            continue
        for dr, dc, cost in nbrs:
            nr, nc = cr + dr, cc + dc
            if r_lo <= nr <= r_hi and c_lo <= nc <= c_hi:
                nd = d + cost
                if nd < dist[nr, nc] - 1e-9:
                    dist[nr, nc] = nd
                    heapq.heappush(pq, (nd, nr, nc))
    return dist


def _route_on_mask(mask: np.ndarray, start_rc: tuple, goal_rc: tuple) -> list:
    """Find a shortest Euclidean A* string-pulled polyline in mask connecting start_rc to goal_rc."""
    if _line_clear_on_mask(mask, start_rc, goal_rc):
        return [(float(start_rc[0]), float(start_rc[1])), (float(goal_rc[0]), float(goal_rc[1]))]
    s = _nearest_true_rc(mask, start_rc)
    g = _nearest_true_rc(mask, goal_rc)
    if s is None or g is None:
        return [(float(start_rc[0]), float(start_rc[1])), (float(goal_rc[0]), float(goal_rc[1]))]
    if s == g:
        return [(float(start_rc[0]), float(start_rc[1])), (float(s[0]), float(s[1])), (float(goal_rc[0]), float(goal_rc[1]))]
    if _line_clear_on_mask(mask, s, g):
        raw = [s, g]
    else:
        h, w = mask.shape
        g_score = {s: 0.0}
        parent = {s: None}
        pq = [(math.hypot(g[0] - s[0], g[1] - s[1]), 0.0, s[0], s[1])]
        rt2 = math.sqrt(2.0)
        nbrs = (
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, rt2), (-1, 1, rt2), (1, -1, rt2), (1, 1, rt2),
        )
        found = False
        while pq:
            _, gd, cr, cc = heapq.heappop(pq)
            if (cr, cc) == g:
                found = True
                break
            if gd > g_score.get((cr, cc), 1e18) + 1e-9:
                continue
            for dr, dc, cost in nbrs:
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < h and 0 <= nc < w and mask[nr, nc]:
                    if dr != 0 and dc != 0 and not (mask[cr + dr, cc] and mask[cr, cc + dc]):
                        continue
                    ng = gd + cost
                    if ng < g_score.get((nr, nc), 1e18) - 1e-9:
                        g_score[(nr, nc)] = ng
                        parent[(nr, nc)] = (cr, cc)
                        hf = math.hypot(g[0] - nr, g[1] - nc)
                        heapq.heappush(pq, (ng + hf, ng, nr, nc))
        if not found:
            return [(float(start_rc[0]), float(start_rc[1])), (float(goal_rc[0]), float(goal_rc[1]))]
        raw = []
        cur = g
        while cur is not None:
            raw.append(cur)
            cur = parent[cur]
        raw.reverse()

    def _string_pull(path):
        pulled = [path[0]]
        i = 0
        while i < len(path) - 1:
            best_j = i + 1
            for j in range(len(path) - 1, i + 1, -1):
                if _line_clear_on_mask(mask, path[i], path[j]):
                    best_j = j
                    break
            pulled.append(path[best_j])
            i = best_j
        return pulled

    # Forward + backward visibility string-pulling eliminates residual grid corners
    pulled = _string_pull(raw)
    if len(pulled) >= 3:
        pulled = list(reversed(_string_pull(list(reversed(pulled)))))

    out = [(float(start_rc[0]), float(start_rc[1]))]
    for p in pulled:
        fp = (float(p[0]), float(p[1]))
        if math.hypot(fp[0] - out[-1][0], fp[1] - out[-1][1]) > 0.25:
            out.append(fp)
    fg = (float(goal_rc[0]), float(goal_rc[1]))
    if math.hypot(fg[0] - out[-1][0], fg[1] - out[-1][1]) > 0.25:
        out.append(fg)
    return out


def _grid_edge_adjacent_free(mask: np.ndarray, p0: tuple, p1: tuple) -> bool:
    """Return True if every 0.5-cell step along grid segment p0->p1 has free mask on >=1 side."""
    h, w = mask.shape
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return True
    nx, ny = -dy / dist, dx / dist
    steps = max(2, int(math.ceil(dist * 2.0)))
    for k in range(1, steps):
        t = k / float(steps)
        sx = x0 + t * dx
        sy = y0 + t * dy
        found = False
        for sign in (-0.5, 0.5):
            cc = int(math.floor(sx + sign * nx))
            rr = int(math.floor(sy + sign * ny))
            if 0 <= rr < h and 0 <= cc < w and bool(mask[rr, cc]):
                found = True
                break
        if not found:
            return False
    return True


def _clean_orthogonal_ring_rc(corner_xy_pts: list, inside_shift_cells: float, mask: np.ndarray, is_hole: bool = False) -> list:
    """
    Convert an axis-aligned pixel-corner loop into clean intersections at exact inward offset,
    eliminating 1-2 cell jagged notches and diagonal corner chamfers while keeping sharp 90-deg turns.
    corner_xy_pts entries are pixel-grid corners (cx, cy) where grid cell (r, c) spans [c, c+1] x [r, r+1].
    """
    if len(corner_xy_pts) < 4:
        return []
    merged = []
    n = len(corner_xy_pts)
    for i in range(n):
        p = corner_xy_pts[i]
        if len(merged) >= 2:
            a, b = merged[-2], merged[-1]
            if (a[0] == b[0] == p[0]) or (a[1] == b[1] == p[1]):
                merged[-1] = p
                continue
        merged.append(p)
    while len(merged) >= 3:
        if (merged[-2][0] == merged[-1][0] == merged[0][0]) or (merged[-2][1] == merged[-1][1] == merged[0][1]):
            merged.pop()
        elif (merged[-1][0] == merged[0][0] == merged[1][0]) or (merged[-1][1] == merged[0][1] == merged[1][1]):
            merged.pop(0)
        else:
            break

    # Remove tiny 1-2 cell U-bump/notch stairsteps along straight walls before shifting
    for _ in range(3):
        changed = False
        idx = 0
        while idx < len(merged) and len(merged) >= 6:
            m = len(merged)
            p0 = merged[(idx - 1) % m]
            p1 = merged[idx]
            p2 = merged[(idx + 1) % m]
            p3 = merged[(idx + 2) % m]
            e_short = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            d1 = (p1[0] - p0[0], p1[1] - p0[1])
            d2 = (p3[0] - p2[0], p3[1] - p2[1])
            l1 = math.hypot(*d1)
            l2 = math.hypot(*d2)
            if e_short <= 2.1 and l1 >= 1.0 and l2 >= 1.0 and (d1[0] * d2[0] + d1[1] * d2[1] < 0):
                if (l1 <= 2.1 or l2 <= 2.1) and _grid_edge_adjacent_free(mask, p0, p3):
                    merged.pop((idx + 1) % len(merged))
                    if idx < len(merged):
                        merged.pop(idx)
                    changed = True
                    continue
            idx += 1
        if not changed:
            break

    # Collapse 1-2 cell monotonic staircase Z-steps (e.g. angled walls or chair rows) onto the inner free line
    for _ in range(4):
        changed = False
        idx = 0
        while idx < len(merged) and len(merged) >= 6:
            m = len(merged)
            p0 = merged[(idx - 1) % m]
            p1 = merged[idx]
            p2 = merged[(idx + 1) % m]
            p3 = merged[(idx + 2) % m]
            e_short = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            d1 = (p1[0] - p0[0], p1[1] - p0[1])
            d2 = (p3[0] - p2[0], p3[1] - p2[1])
            l1 = math.hypot(*d1)
            l2 = math.hypot(*d2)
            if e_short <= 1.05 and l1 >= 1.0 and l2 >= 1.0 and (d1[0] * d2[0] + d1[1] * d2[1] > 0):
                if _grid_edge_adjacent_free(mask, p0, p3):
                    merged.pop((idx + 1) % len(merged))
                    if idx < len(merged):
                        merged.pop(idx)
                    changed = True
                    continue
            idx += 1
        if not changed:
            break

    # Lightly remove single-pixel collinear steps only (preserve strict orthogonal corners!)
    simp = _dp_simplify_closed(merged, eps=0.85)
    if len(simp) >= 2 and simp[0] == simp[-1]:
        simp = simp[:-1]
    if len(simp) < 3:
        simp = merged

    # Ensure world-CCW (area2_world > 0) for outer perimeter, world-CW (area2_world < 0) for holes.
    # simp stores image corners (cx, cy) where world (wx = cx, wy = -cy).
    area2_world = sum(
        float(simp[i][0]) * (-float(simp[(i + 1) % len(simp)][1]))
        - float(simp[(i + 1) % len(simp)][0]) * (-float(simp[i][1]))
        for i in range(len(simp))
    )
    want_ccw = not is_hole
    if (want_ccw and area2_world < 0.0) or ((not want_ccw) and area2_world > 0.0):
        simp.reverse()

    # For world-CCW outer loop in image coords (clockwise in image coords, area2_world > 0):
    # traveling p_i -> p_{i+1}: inward (into free space = left of travel in world coords) in image coords:
    # dx = x1 - x0, dy = y1 - y0.
    # In world (x, -y): tx = dx, ty = -dy. Left normal in world = (-ty, tx) = (dy, dx) -> in image coords n = (dy, -dx)??
    # Wait: test on square (0,0)->(0,10)->(10,10)->(10,0) in image coords:
    # Edge 0: (0,0)->(0,10): dx=0, dy=+10 -> world (0,0)->(0,-10) down -> world left = +x (into square): image nx = +1 = dy/L, ny = 0 = -dx/L!
    # Check Edge 1: (0,10)->(10,10): dx=+10, dy=0 -> world right -> world left = +y (up in world = -y in image): image nx = 0, ny = -1 = -dx/L!
    # Verified! Both outer world-CCW (free on world-left) AND hole world-CW (hole on world-right => free STILL on world-left? WAIT!):
    # Test hole in image coords with is_hole=True (world-CW, so image-CCW!):
    # (0,0)->(10,0)->(10,10)->(0,10) in image coords = world (0,0)->(10,0)->(10,-10)->(0,-10) (CW!).
    # Edge 0: (0,0)->(10,0): dx=+10, dy=0. Free space is ABOVE (image y < 0 => ny = -1 = -dx/L)!
    # So ALWAYS image normal pointing into free space when outer=world-CCW and hole=world-CW is (dy/L, -dx/L)!
    m = len(simp)
    h, w = mask.shape
    lines = []
    # Pixel corner (cx, cy) corresponds to pixel center (row = cy - 0.5, col = cx - 0.5)
    # Shifting into `mask` by `(inside_shift_cells)` from boundary edge means:
    # first mask pixel center is already at distance 0.5 inside mask; plus `shift` gives `0.5 + shift` from edge line!
    total_in = 0.5 + inside_shift_cells
    for i in range(m):
        ax, ay = float(simp[i][0]), float(simp[i][1])
        bx, by = float(simp[(i + 1) % m][0]), float(simp[(i + 1) % m][1])
        dx, dy = bx - ax, by - ay
        L = math.hypot(dx, dy)
        if L < 1e-6:
            continue
        nx, ny = dy / L, -dx / L
        ux, uy = dx / L, dy / L
        # Sample midpoint to verify normal points toward mask (free space); flip if local pocket inverted
        mx = ax + 0.5 * dx + nx * 0.75
        my = ay + 0.5 * dy + ny * 0.75
        mr, mc = int(round(my - 0.5)), int(round(mx - 0.5))
        mx2 = ax + 0.5 * dx - nx * 0.75
        my2 = ay + 0.5 * dy - ny * 0.75
        mr2, mc2 = int(round(my2 - 0.5)), int(round(mx2 - 0.5))
        in1 = 0 <= mr < h and 0 <= mc < w and bool(mask[mr, mc])
        in2 = 0 <= mr2 < h and 0 <= mc2 < w and bool(mask[mr2, mc2])
        if (not in1) and in2:
            nx, ny = -nx, -ny
        lines.append((ax + total_in * nx, ay + total_in * ny, ux, uy, ax, ay, bx, by))

    if len(lines) < 3:
        return []

    # Strictly check perpendicular distance & mask containment so intersections NEVER whisker outward
    out_rc = []
    ln = len(lines)
    for i in range(ln):
        p1x, p1y, u1x, u1y, _, _, end1x, end1y = lines[i]
        p2x, p2y, u2x, u2y, st2x, st2y, _, _ = lines[(i + 1) % ln]
        det = u1x * (-u2y) - u1y * (-u2x)
        if abs(det) > 0.35:
            rx, ry = p2x - p1x, p2y - p1y
            t1 = (rx * (-u2y) - ry * (-u2x)) / det
            ix = p1x + t1 * u1x
            iy = p1y + t1 * u1y
            if math.hypot(ix - st2x, iy - st2y) <= 1.35:
                cr, cc = round(iy - 0.5, 3), round(ix - 0.5, 3)
            else:
                cr, cc = round(p2y - 0.5, 3), round(p2x - 0.5, 3)
        else:
            cr, cc = round(p2y - 0.5, 3), round(p2x - 0.5, 3)
        ir = min(h - 1, max(0, int(round(cr))))
        ic = min(w - 1, max(0, int(round(cc))))
        if not mask[ir, ic]:
            snap = _nearest_true_rc(mask, (cr, cc))
            if snap is not None and math.hypot(snap[0] - cr, snap[1] - cc) <= 2.0:
                cr, cc = float(snap[0]), float(snap[1])
        if not out_rc or math.hypot(cr - out_rc[-1][0], cc - out_rc[-1][1]) >= 0.4:
            out_rc.append((cr, cc))

    if len(out_rc) >= 3:
        # Final winding invariant check on (r, c) -> world (wx = c, wy = -r)
        ring_chk = out_rc[:-1] if math.hypot(out_rc[0][0] - out_rc[-1][0], out_rc[0][1] - out_rc[-1][1]) < 0.4 else out_rc
        a2_out = sum(
            float(ring_chk[i][1]) * (-float(ring_chk[(i + 1) % len(ring_chk)][0]))
            - float(ring_chk[(i + 1) % len(ring_chk)][1]) * (-float(ring_chk[i][0]))
            for i in range(len(ring_chk))
        )
        if (want_ccw and a2_out < 0.0) or ((not want_ccw) and a2_out > 0.0):
            out_rc = list(reversed(ring_chk))
        else:
            out_rc = list(ring_chk)
        if len(out_rc) >= 3:
            out_rc.append(out_rc[0])
    return out_rc


def _rotate_closed_loop(loop_rc: list, ref_rc: tuple, dist_map: np.ndarray = None) -> list:
    if not loop_rc or len(loop_rc) < 3:
        return list(loop_rc)
    closed = math.hypot(loop_rc[0][0] - loop_rc[-1][0], loop_rc[0][1] - loop_rc[-1][1]) < 1.0
    ring = list(loop_rc[:-1]) if closed else list(loop_rc)
    sr, sc = float(ref_rc[0]), float(ref_rc[1])
    if dist_map is not None:
        dh, dw = dist_map.shape
        def _entry_key(i: int) -> tuple:
            rr, cc = ring[i]
            ri, ci = int(round(rr)), int(round(cc))
            best_g = float("inf")
            for dr in (-2, -1, 0, 1, 2):
                nr = ri + dr
                if nr < 0 or nr >= dh:
                    continue
                for dc in (-2, -1, 0, 1, 2):
                    nc = ci + dc
                    if 0 <= nc < dw:
                        val = float(dist_map[nr, nc])
                        if val < best_g:
                            best_g = val
            euclid_sq = (rr - sr) ** 2 + (cc - sc) ** 2
            return (best_g, euclid_sq)
        best_i = min(range(len(ring)), key=_entry_key)
    else:
        best_i = min(range(len(ring)), key=lambda i: (ring[i][0] - sr) ** 2 + (ring[i][1] - sc) ** 2)
    rot = ring[best_i:] + ring[:best_i]
    if closed:
        rot.append(rot[0])
    return rot


def _extract_edge_loop(mask: np.ndarray, start_rc: tuple, inside_shift_cells: float = 0.26, dist_map: np.ndarray = None) -> list:
    """Trace a crisp world-CCW orthogonal perimeter contour of mask."""
    polys = _trace_boundary_polygons(mask)
    if not polys:
        return []
    polys.sort(key=len, reverse=True)
    loop = _clean_orthogonal_ring_rc(polys[0], inside_shift_cells=inside_shift_cells, mask=mask, is_hole=False)
    return _rotate_closed_loop(loop, start_rc, dist_map=dist_map) if loop else []


def _solidify_live_obstacles(obs_mask: np.ndarray, max_hole_cells: int = 700) -> np.ndarray:
    """Close small LIDAR ray gaps (<=4 cells) and fill enclosed hollow furniture interiors."""
    if not np.any(obs_mask):
        return obs_mask
    h, w = obs_mask.shape
    shell = obs_mask.copy()
    for _ in range(2):
        p = np.pad(shell, 1, constant_values=False)
        shell = (
            p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
            | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:] | shell
        )
    filled = shell.copy()
    vis = shell.copy()
    q = deque()
    for r in (0, h - 1):
        for c in range(w):
            if not vis[r, c]:
                vis[r, c] = True
                q.append((r, c))
    for c in (0, w - 1):
        for r in range(1, h - 1):
            if not vis[r, c]:
                vis[r, c] = True
                q.append((r, c))
    while q:
        cr, cc = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < h and 0 <= nc < w and not vis[nr, nc]:
                vis[nr, nc] = True
                q.append((nr, nc))
    fy_list, fx_list = np.where(~vis)
    for r0, c0 in zip(fy_list.tolist(), fx_list.tolist()):
        if vis[r0, c0]:
            continue
        comp = []
        qc = deque([(r0, c0)])
        vis[r0, c0] = True
        while qc:
            cr, cc = qc.popleft()
            comp.append((cr, cc))
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < h and 0 <= nc < w and not vis[nr, nc]:
                    vis[nr, nc] = True
                    qc.append((nr, nc))
        if len(comp) <= max_hole_cells:
            for cr, cc in comp:
                filled[cr, cc] = True
    eroded = filled.copy()
    for _ in range(2):
        pe = np.pad(eroded, 1, constant_values=False)
        eroded = (
            pe[:-2, 1:-1] & pe[2:, 1:-1] & pe[1:-1, :-2] & pe[1:-1, 2:]
            & pe[:-2, :-2] & pe[:-2, 2:] & pe[2:, :-2] & pe[2:, 2:] & eroded
        )
    return obs_mask | eroded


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
    padded_zm = np.pad(z_mask, 1, mode="constant", constant_values=False)
    on_zm_edge = holes & (
        (~padded_zm[0:hh, 1 : ww + 1])
        | (~padded_zm[2 : hh + 2, 1 : ww + 1])
        | (~padded_zm[1 : hh + 1, 0:ww])
        | (~padded_zm[1 : hh + 1, 2 : ww + 2])
    )
    er, ec = np.where(on_zm_edge)
    ext_vis = np.zeros_like(holes, dtype=bool)
    q = deque()
    for r, c in zip(er.tolist(), ec.tolist()):
        ext_vis[r, c] = True
        q.append((r, c))
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < hh and 0 <= nc < ww and holes[nr, nc] and not ext_vis[nr, nc]:
                ext_vis[nr, nc] = True
                q.append((nr, nc))

    interior = holes & (~ext_vis)
    ir, ic = np.where(interior)
    if len(ir) == 0:
        return []

    comp_vis = np.zeros_like(interior, dtype=bool)
    loops = []
    for r0, c0 in zip(ir.tolist(), ic.tolist()):
        if comp_vis[r0, c0]:
            continue
        comp = []
        q2 = deque([(r0, c0)])
        comp_vis[r0, c0] = True
        while q2:
            r, c = q2.popleft()
            comp.append((r, c))
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < hh and 0 <= nc < ww and interior[nr, nc] and not comp_vis[nr, nc]:
                    comp_vis[nr, nc] = True
                    q2.append((nr, nc))
        if len(comp) * res * res < min_area_m2:
            continue

        hole_mask = np.zeros_like(interior, dtype=bool)
        for r, c in comp:
            hole_mask[r, c] = True
        polys = _trace_boundary_polygons(hole_mask)
        if not polys:
            continue
        polys.sort(key=len, reverse=True)
        loop = _clean_orthogonal_ring_rc(
            polys[0], inside_shift_cells=inside_shift_cells, mask=edge_cleanable, is_hole=True
        )
        if len(loop) >= 4:
            loops.append(loop)
    return loops


def _find_edge_entry(edge_loop: list, wall_occ: np.ndarray, ref_xy: tuple, res: float, ox: float, oy: float, h: int, w: int):
    if len(edge_loop) < 3:
        return None
    perim = 0.0
    world_pts = []
    for r, c in edge_loop:
        wx = ox + c * res
        wy = oy + (h - 1 - r) * res
        if world_pts:
            perim += math.hypot(wx - world_pts[-1][0], wy - world_pts[-1][1])
        world_pts.append((wx, wy))
    if perim < 1.2:
        return None
    mx, my = world_pts[0]
    if len(world_pts) >= 2:
        ax, ay = world_pts[0]
        bx, by = world_pts[1]
        yaw = round(math.atan2(by - ay, bx - ax), 3)
    else:
        yaw = 0.0
    return {"x": round(mx, 3), "y": round(my, 3), "yaw": yaw, "perimeter_m": round(perim, 2)}


def _sample_obs_dist_m(obs_dist_m: np.ndarray, res: float, ox: float, oy: float, h: int, w: int, wx: float, wy: float) -> float:
    """Bilinear lookup of distance-to-obstacle (meters) in map world coordinates."""
    cf = (float(wx) - ox) / res
    rf = (h - 1) - (float(wy) - oy) / res
    r0 = int(math.floor(rf))
    c0 = int(math.floor(cf))
    if r0 < 0 or r0 >= h - 1 or c0 < 0 or c0 >= w - 1:
        rr = min(h - 1, max(0, int(round(rf))))
        cc = min(w - 1, max(0, int(round(cf))))
        return float(obs_dist_m[rr, cc]) if (0 <= rr < h and 0 <= cc < w) else 0.0
    fr = rf - r0
    fc = cf - c0
    d00 = float(obs_dist_m[r0, c0])
    d01 = float(obs_dist_m[r0, c0 + 1])
    d10 = float(obs_dist_m[r0 + 1, c0])
    d11 = float(obs_dist_m[r0 + 1, c0 + 1])
    return (1.0 - fr) * ((1.0 - fc) * d00 + fc * d01) + fr * ((1.0 - fc) * d10 + fc * d11)


def d_shape_min_clearance_m(
    x: float,
    y: float,
    yaw: float,
    obs_dist_m: np.ndarray,
    res: float,
    ox: float,
    oy: float,
    h: int,
    w: int,
    d_front_x: float = NEATO_FRONT_X,
    d_half_w: float = NEATO_HALF_W,
    d_rear_r: float = NEATO_REAR_R,
) -> float:
    """Return minimum static-map clearance (m) over 10 perimeter points of Neato's D-shape."""
    ca = math.cos(yaw)
    sa = math.sin(yaw)
    rear_cx = -(float(d_rear_r) - float(d_half_w))
    if rear_cx > 0.0:
        rear_cx = 0.0
    pts_local = [
        (d_front_x - 0.0053, d_half_w - 0.0053),
        (d_front_x, 0.5 * d_half_w),
        (d_front_x, 0.0),
        (d_front_x, -0.5 * d_half_w),
        (d_front_x - 0.0053, -(d_half_w - 0.0053)),
        (0.0, d_half_w),
        (0.0, -d_half_w),
    ]
    for deg in (135, 160, 180, 200, 225):
        a = math.radians(deg)
        pts_local.append((rear_cx + d_half_w * math.cos(a), d_half_w * math.sin(a)))
    min_d = 9.9
    for lx, ly in pts_local:
        wx = x + ca * lx - sa * ly
        wy = y + sa * lx + ca * ly
        d = _sample_obs_dist_m(obs_dist_m, res, ox, oy, h, w, wx, wy)
        if d < min_d:
            min_d = d
    return min_d


def has_right_wall_on_map(
    x: float,
    y: float,
    yaw: float,
    solid_obs: np.ndarray,
    res: float,
    ox: float,
    oy: float,
    h: int,
    w: int,
    d_half_w: float = NEATO_HALF_W,
) -> bool:
    """Return True if a solid static wall/furniture exists along the robot's right IR band."""
    ux, uy = math.cos(yaw), math.sin(yaw)
    rnx, rny = uy, -ux
    hits = 0
    for dl in (-0.06, 0.0, 0.06):
        for dw in (0.02, 0.06, 0.10, 0.14):
            wx = x + dl * ux + (d_half_w + dw) * rnx
            wy = y + dl * uy + (d_half_w + dw) * rny
            cc = int(round((wx - ox) / res))
            rr = int(round((h - 1) - (wy - oy) / res))
            if 0 <= rr < h and 0 <= cc < w and bool(solid_obs[rr, cc]):
                hits += 1
    return hits >= 2


def _min_rot_clearance_m(
    x: float,
    y: float,
    yaw_a: float,
    yaw_b: float,
    obs_dist_m: np.ndarray,
    res: float,
    ox: float,
    oy: float,
    h: int,
    w: int,
    d_front_x: float,
    d_half_w: float,
    d_rear_r: float,
) -> float:
    dyaw = _wrap_angle(yaw_b - yaw_a)
    steps = max(2, int(math.ceil(abs(dyaw) / math.radians(15.0))))
    mc = 9.9
    for k in range(steps + 1):
        th = _wrap_angle(yaw_a + (k / float(steps)) * dyaw)
        c = d_shape_min_clearance_m(x, y, th, obs_dist_m, res, ox, oy, h, w, d_front_x, d_half_w, d_rear_r)
        if c < mc:
            mc = c
    return mc


def _expand_kinematic_edge_waypoints(
    raw_wps: list,
    obs_dist_m: np.ndarray,
    solid_obs: np.ndarray,
    edge_safe: np.ndarray,
    res: float,
    ox: float,
    oy: float,
    h: int,
    w: int,
    kin: dict,
) -> list:
    """Expand an edge corner ring into explicit drive/reverse/rotate/reengage kinematic waypoints."""
    if len(raw_wps) < 2:
        return list(raw_wps)
    d_front_x = float(kin.get("d_front_x", NEATO_FRONT_X))
    d_half_w = float(kin.get("d_half_w", NEATO_HALF_W))
    d_rear_r = float(kin.get("d_rear_r", NEATO_REAR_R))
    closed = math.hypot(raw_wps[0]["x"] - raw_wps[-1]["x"], raw_wps[0]["y"] - raw_wps[-1]["y"]) < 0.08
    n_pts = len(raw_wps)

    def mk_wp(base: dict, x: float, y: float, yaw: float, phase: str, action: str, **extra) -> dict:
        out = {
            "x": round(float(x), 3),
            "y": round(float(y), 3),
            "yaw": round(float(_wrap_angle(yaw)), 3),
            "zone_id": base["zone_id"],
            "zone_name": base["zone_name"],
            "phase": phase,
            "action": action,
            "wall_right": bool(has_right_wall_on_map(x, y, yaw, solid_obs, res, ox, oy, h, w, d_half_w)),
        }
        out.update(extra)
        return out

    work_wps = [dict(w) for w in raw_wps]
    expanded = []
    p0 = work_wps[0]
    p1 = work_wps[1]
    yaw0 = math.atan2(p1["y"] - p0["y"], p1["x"] - p0["x"])
    expanded.append(mk_wp(p0, p0["x"], p0["y"], yaw0, "edge", "drive"))

    end_idx = n_pts - 1 if closed else n_pts
    for i in range(1, end_idx):
        p_prev = work_wps[i - 1]
        p_cur = work_wps[i]
        in_start = p_cur.get("_in_start")
        if in_start is not None:
            dx_in = p_cur["x"] - float(in_start[0])
            dy_in = p_cur["y"] - float(in_start[1])
        else:
            dx_in = p_cur["x"] - p_prev["x"]
            dy_in = p_cur["y"] - p_prev["y"]
        l_in = math.hypot(dx_in, dy_in)
        if p_cur.get("_in_yaw") is not None:
            yaw_in = float(p_cur["_in_yaw"])
        else:
            yaw_in = math.atan2(dy_in, dx_in) if l_in > 1e-4 else p_cur["yaw"]
        ux_in = math.cos(yaw_in)
        uy_in = math.sin(yaw_in)

        kind = p_cur.get("corner")
        if i + 1 < n_pts:
            p_next = work_wps[i + 1]
            dx_out = p_next["x"] - p_cur["x"]
            dy_out = p_next["y"] - p_cur["y"]
            l_out = math.hypot(dx_out, dy_out)
            yaw_out = math.atan2(dy_out, dx_out) if l_out > 1e-4 else p_cur.get("next_yaw", yaw_in)
        else:
            l_out = 0.0
            yaw_out = p_cur.get("next_yaw", yaw_in)
        ux_out = math.cos(yaw_out)
        uy_out = math.sin(yaw_out)

        if kind == "inside":
            px, py = float(p_cur["x"]), float(p_cur["y"])
            # Pull back just enough if corner vertex sits too tight on front wall
            for pull in (0.0, 0.02, 0.04, 0.06):
                tx, ty = px - pull * ux_in, py - pull * uy_in
                if d_shape_min_clearance_m(tx, ty, yaw_in, obs_dist_m, res, ox, oy, h, w, d_front_x, d_half_w, d_rear_r) >= 0.008:
                    px, py = tx, ty
                    break
            max_back = max(0.055, min(0.120, l_in - 0.08))
            best_back = min(0.065, max_back)
            for cand_b in (0.065, 0.075, 0.085, 0.100, 0.120):
                if cand_b > max_back + 1e-4:
                    continue
                bx, by = px - cand_b * ux_in, py - cand_b * uy_in
                r_clr = _min_rot_clearance_m(bx, by, yaw_in, yaw_out, obs_dist_m, res, ox, oy, h, w, d_front_x, d_half_w, d_rear_r)
                if r_clr >= 0.006:
                    best_back = cand_b
                    break
            bx, by = px - best_back * ux_in, py - best_back * uy_in
            expanded.append(mk_wp(p_cur, px, py, yaw_in, "edge", "drive", corner="inside", next_yaw=round(yaw_out, 3)))
            expanded.append(mk_wp(p_cur, bx, by, yaw_in, "edge_rev", "reverse", dist_m=round(best_back, 3)))

            dx0 = bx - px
            dy0 = by - py
            s0 = dx0 * ux_out + dy0 * uy_out
            d0 = dx0 * (-uy_out) + dy0 * ux_out
            lat_d = abs(d0)
            sign_d = 1.0 if d0 >= 0.0 else -1.0

            arc_wps = []
            if lat_d >= 0.035 and l_out >= max(0.28, s0 + 0.24 + 0.04):
                r_target = 1.00
                arc_s_full = max(0.24, min(0.40, math.sqrt(max(0.0, 2.0 * r_target * lat_d - lat_d * lat_d))))
                arc_s = min(arc_s_full, max(0.22, l_out - 0.04 - s0))
                r_arc = (arc_s * arc_s + lat_d * lat_d) / (2.0 * lat_d)
                if r_arc >= 0.80:
                    alpha0 = 2.0 * math.atan2(lat_d, arc_s)
                    s_end = s0 + arc_s
                    n_arc = max(4, min(7, int(math.ceil(arc_s / 0.065))))
                    cand_arc = []
                    arc_ok = True
                    for k in range(1, n_arc + 1):
                        theta_k = alpha0 * (1.0 - k / float(n_arc))
                        s_k = s_end - r_arc * math.sin(theta_k)
                        d_k = sign_d * r_arc * (1.0 - math.cos(theta_k))
                        ax = px + s_k * ux_out + d_k * (-uy_out)
                        ay = py + s_k * uy_out + d_k * ux_out
                        ayaw = _wrap_angle(yaw_out - sign_d * theta_k)
                        ar_r = int(round((h - 1) - (ay - oy) / res))
                        ar_c = int(round((ax - ox) / res))
                        if (
                            not (0 <= ar_r < h and 0 <= ar_c < w)
                            or not bool(edge_safe[ar_r, ar_c])
                            or d_shape_min_clearance_m(ax, ay, ayaw, obs_dist_m, res, ox, oy, h, w, d_front_x, d_half_w, d_rear_r) < 0.008
                        ):
                            arc_ok = False
                            break
                        cand_arc.append((ax, ay, ayaw))
                    if arc_ok and cand_arc:
                        arc_wps = cand_arc

            expanded.append(mk_wp(p_cur, bx, by, yaw_out, "edge", "rotate"))
            if arc_wps:
                for ax, ay, ayaw in arc_wps:
                    expanded.append(mk_wp(p_cur, ax, ay, ayaw, "edge_reengage", "drive"))
            elif i + 1 < end_idx:
                lat_x = bx - px
                lat_y = by - py
                par = lat_x * ux_out + lat_y * uy_out
                lat_x -= par * ux_out
                lat_y -= par * uy_out
                lat_d_fb = math.hypot(lat_x, lat_y)
                if lat_d_fb >= 0.04:
                    max_close = max(0.0, (l_out - 0.18) * 0.32)
                    keep_frac = max(0.0, (lat_d_fb - max_close) / lat_d_fb)
                    nx_eff = float(work_wps[i + 1]["x"]) + lat_x * keep_frac
                    ny_eff = float(work_wps[i + 1]["y"]) + lat_y * keep_frac
                    nr_r = int(round((h - 1) - (ny_eff - oy) / res))
                    nr_c = int(round((nx_eff - ox) / res))
                    ok_next = (
                        0 <= nr_r < h
                        and 0 <= nr_c < w
                        and bool(edge_safe[nr_r, nr_c])
                        and d_shape_min_clearance_m(nx_eff, ny_eff, yaw_out, obs_dist_m, res, ox, oy, h, w, d_front_x, d_half_w, d_rear_r) >= 0.008
                        and math.hypot(nx_eff - bx, ny_eff - by) >= 0.04
                    )
                    if ok_next and i + 2 < n_pts:
                        ok_next = math.hypot(float(work_wps[i + 2]["x"]) - nx_eff, float(work_wps[i + 2]["y"]) - ny_eff) >= 0.04
                    if ok_next:
                        work_wps[i + 1]["x"] = round(nx_eff, 3)
                        work_wps[i + 1]["y"] = round(ny_eff, 3)
                        work_wps[i + 1]["_in_start"] = (bx, by)
                        work_wps[i + 1]["_in_yaw"] = yaw_out
        elif kind == "outside":
            px, py = float(p_cur["x"]), float(p_cur["y"])
            # Nudge pivot slightly forward if rotating around the outside corner clips it
            base_r_clr = _min_rot_clearance_m(px, py, yaw_in, yaw_out, obs_dist_m, res, ox, oy, h, w, d_front_x, d_half_w, d_rear_r)
            if base_r_clr < 0.006:
                for fwd in (0.02, 0.04, 0.06):
                    fx, fy = px + fwd * ux_in, py + fwd * uy_in
                    f_clr = d_shape_min_clearance_m(fx, fy, yaw_in, obs_dist_m, res, ox, oy, h, w, d_front_x, d_half_w, d_rear_r)
                    r_clr = _min_rot_clearance_m(fx, fy, yaw_in, yaw_out, obs_dist_m, res, ox, oy, h, w, d_front_x, d_half_w, d_rear_r)
                    if f_clr >= 0.008 and r_clr > base_r_clr:
                        px, py = fx, fy
                        base_r_clr = r_clr
                        if r_clr >= 0.008:
                            break
            expanded.append(mk_wp(p_cur, px, py, yaw_in, "edge", "drive", corner="outside", next_yaw=round(yaw_out, 3)))
            expanded.append(mk_wp(p_cur, px, py, yaw_out, "edge", "rotate"))
            if has_right_wall_on_map(px, py, yaw_out, solid_obs, res, ox, oy, h, w, d_half_w):
                d_reacq = 0.0
                for bk in (0.04, 0.06, 0.08, 0.10):
                    bx, by = px - bk * ux_out, py - bk * uy_out
                    b_clr = d_shape_min_clearance_m(bx, by, yaw_out, obs_dist_m, res, ox, oy, h, w, d_front_x, d_half_w, d_rear_r)
                    if b_clr < 0.012:
                        break
                    d_reacq = bk
                    if not has_right_wall_on_map(bx, by, yaw_out, solid_obs, res, ox, oy, h, w, d_half_w):
                        break
                if d_reacq >= 0.04:
                    bx, by = px - d_reacq * ux_out, py - d_reacq * uy_out
                    expanded.append(
                        mk_wp(
                            p_cur,
                            bx,
                            by,
                            yaw_out,
                            "edge_rev",
                            "reverse",
                            dist_m=round(d_reacq, 3),
                            stop_on_ir_falloff=True,
                        )
                    )
        else:
            expanded.append(mk_wp(p_cur, p_cur["x"], p_cur["y"], yaw_in, "edge", "drive"))

    if closed and expanded:
        p_close = raw_wps[-1]
        last_xy = expanded[-1]
        close_yaw = math.atan2(p_close["y"] - last_xy["y"], p_close["x"] - last_xy["x"]) if math.hypot(p_close["x"] - last_xy["x"], p_close["y"] - last_xy["y"]) > 1e-4 else yaw0
        expanded.append(mk_wp(p_close, p_close["x"], p_close["y"], close_yaw, "edge", "drive"))
    return expanded


def _subdivide_waypoints_max_step(
    wps: list,
    max_step_m: float = 1.0,
    solid_obs: np.ndarray = None,
    nav_mask: np.ndarray = None,
    res: float = 0.05,
    ox: float = 0.0,
    oy: float = 0.0,
    h: int = 0,
    w: int = 0,
    d_half_w: float = NEATO_HALF_W,
) -> list:
    """Enforce maximum spacing between consecutive waypoints (routing around obstacles when nav_mask is given)."""
    if len(wps) < 2 or max_step_m <= 0.05:
        return list(wps)
    out = [dict(wps[0])]
    for raw_cur in wps[1:]:
        cur = dict(raw_cur)
        act = cur.get("action", "drive")
        if act in ("rotate", "reverse"):
            out.append(cur)
            continue
        prev = out[-1]
        px, py = float(prev["x"]), float(prev["y"])
        cx, cy = float(cur["x"]), float(cur["y"])
        d_total = math.hypot(cx - px, cy - py)
        if d_total <= max_step_m + 1e-4:
            out.append(cur)
            continue
        pts_xy = [(px, py), (cx, cy)]
        if nav_mask is not None and h > 0 and w > 0:
            a_rc = ((h - 1) - (py - oy) / res, (px - ox) / res)
            b_rc = ((h - 1) - (cy - oy) / res, (cx - ox) / res)
            if not _line_clear_on_mask(nav_mask, a_rc, b_rc):
                chain = _route_on_mask(nav_mask, a_rc, b_rc)
                if len(chain) >= 2:
                    pts_xy = [(px, py)] + [
                        (ox + p[1] * res, oy + (h - 1 - p[0]) * res) for p in chain[1:-1]
                    ] + [(cx, cy)]
        n_legs = len(pts_xy) - 1
        last_yaw = float(cur.get("yaw", 0.0))
        for li in range(n_legs):
            x0, y0 = pts_xy[li]
            x1, y1 = pts_xy[li + 1]
            leg_d = math.hypot(x1 - x0, y1 - y0)
            if leg_d <= 1e-4:
                continue
            leg_yaw = math.atan2(y1 - y0, x1 - x0)
            last_yaw = leg_yaw
            n_seg = max(1, int(math.ceil(leg_d / max_step_m)))
            for k in range(1, n_seg):
                t = k / float(n_seg)
                mx = x0 + t * (x1 - x0)
                my = y0 + t * (y1 - y0)
                wr = (
                    bool(has_right_wall_on_map(mx, my, leg_yaw, solid_obs, res, ox, oy, h, w, d_half_w))
                    if (solid_obs is not None and h > 0 and w > 0)
                    else bool(cur.get("wall_right", False))
                )
                out.append({
                    "x": round(mx, 3),
                    "y": round(my, 3),
                    "yaw": round(float(_wrap_angle(leg_yaw)), 3),
                    "zone_id": cur["zone_id"],
                    "zone_name": cur["zone_name"],
                    "phase": cur.get("phase", "edge"),
                    "action": "drive",
                    "mid_segment": True,
                    "wall_right": wr,
                })
            if li < n_legs - 1:
                wr = (
                    bool(has_right_wall_on_map(x1, y1, leg_yaw, solid_obs, res, ox, oy, h, w, d_half_w))
                    if (solid_obs is not None and h > 0 and w > 0)
                    else bool(cur.get("wall_right", False))
                )
                out.append({
                    "x": round(x1, 3),
                    "y": round(y1, 3),
                    "yaw": round(float(_wrap_angle(leg_yaw)), 3),
                    "zone_id": cur["zone_id"],
                    "zone_name": cur["zone_name"],
                    "phase": cur.get("phase", "edge"),
                    "action": "drive",
                    "mid_segment": True,
                    "wall_right": wr,
                })
        if n_legs > 1:
            cur["yaw"] = round(float(_wrap_angle(last_yaw)), 3)
        out.append(cur)
    return out


def _expand_kinematic_stripe_waypoints(raw_stripe_wps: list, initial_yaw: float = None) -> list:
    """Insert explicit stop+scan+rotate waypoints before every stripe and >20deg turn/lane-shift."""
    if not raw_stripe_wps:
        return []
    out = [{**raw_stripe_wps[0], "action": "drive"}]
    prev_yaw = initial_yaw
    for idx in range(1, len(raw_stripe_wps)):
        prev = raw_stripe_wps[idx - 1]
        cur = raw_stripe_wps[idx]
        dx = float(cur["x"]) - float(prev["x"])
        dy = float(cur["y"]) - float(prev["y"])
        seg_len = math.hypot(dx, dy)
        if seg_len >= 0.08:
            seg_yaw = round(math.atan2(dy, dx), 3)
            if prev_yaw is None or abs(_wrap_angle(seg_yaw - prev_yaw)) > math.radians(20.0):
                out.append({
                    "x": prev["x"],
                    "y": prev["y"],
                    "yaw": seg_yaw,
                    "zone_id": cur["zone_id"],
                    "zone_name": cur["zone_name"],
                    "phase": "stripe_turn",
                    "action": "rotate",
                })
            out.append({**cur, "yaw": seg_yaw, "action": "drive"})
            prev_yaw = seg_yaw
        else:
            out.append({**cur, "action": "drive"})
    return out


def _annotate_edge_corners(
    wps: list,
    inside_backup_m: float,
    outside_backup_max_m: float,
) -> list:
    """Tag inside (+yaw turn) & outside (-yaw turn) corners on closed or open edge loops for kinematic maneuvers."""
    if len(wps) < 4:
        return wps
    closed = math.hypot(wps[0]["x"] - wps[-1]["x"], wps[0]["y"] - wps[-1]["y"]) < 0.08
    n_ring = (len(wps) - 1) if closed else len(wps)
    if n_ring < 3:
        return wps
    for i in range(0 if closed else 1, n_ring):
        p_prev = wps[(i - 1) % n_ring]
        p_cur = wps[i]
        p_next = wps[(i + 1) % n_ring]
        yaw_in = math.atan2(p_cur["y"] - p_prev["y"], p_cur["x"] - p_prev["x"])
        yaw_out = math.atan2(p_next["y"] - p_cur["y"], p_next["x"] - p_cur["x"])
        d_yaw = _wrap_angle(yaw_out - yaw_in)
        if d_yaw > 0.55:
            p_cur["corner"] = "inside"
            p_cur["next_yaw"] = round(yaw_out, 3)
            p_cur["backup_m"] = float(inside_backup_m)
        elif d_yaw < -0.55:
            p_cur["corner"] = "outside"
            p_cur["next_yaw"] = round(yaw_out, 3)
            p_cur["backup_max_m"] = float(outside_backup_max_m)
    return wps


def _room_orthogonal_angles(poly: list, res: float, ox: float, oy: float, h: int) -> list:
    sx = 0.0
    sy = 0.0
    if poly and len(poly) >= 2:
        grid_v = [((float(wx) - ox) / res, (h - 1) - (float(wy) - oy) / res) for wx, wy in poly]
        for i in range(len(grid_v)):
            c1, r1 = grid_v[i]
            c2, r2 = grid_v[(i + 1) % len(grid_v)]
            el = math.hypot(c2 - c1, r2 - r1)
            if el >= 2.0:
                ang = math.atan2(r2 - r1, c2 - c1)
                sx += el * math.cos(4.0 * ang)
                sy += el * math.sin(4.0 * ang)
    base_th = (0.25 * math.atan2(sy, sx)) % (0.5 * math.pi) if (sx * sx + sy * sy) > 1e-6 else 0.0
    if base_th > 0.25 * math.pi:
        base_th -= 0.5 * math.pi
    if abs(base_th) <= math.radians(8.0):
        base_th = 0.0
    return [base_th % math.pi, (base_th + 0.5 * math.pi) % math.pi]


def _extract_runs(line: np.ndarray, min_cells: int = 3) -> list:
    runs = []
    start = None
    for idx, val in enumerate(line):
        if val and start is None:
            start = idx
        elif not val and start is not None:
            if idx - start >= min_cells:
                runs.append((start, idx - 1))
            start = None
    if start is not None and len(line) - start >= min_cells:
        runs.append((start, len(line) - 1))
    return runs


def _plan_stripes_for_angle(
    cleanable: np.ndarray,
    safe_nav: np.ndarray,
    theta: float,
    lane_step: int,
    start_rc: tuple,
    leg_blocked: np.ndarray = None,
) -> dict:
    """Boustrophedon cellular decomposition & Dijkstra-ordered monotonic stripe routing."""
    rows, cols = np.where(cleanable)
    if len(rows) == 0:
        return {"runs": [], "pts": [], "num_runs": 0, "u_turns": 0, "num_cells": 0, "total_len": 0.0, "jump_len": 0.0, "covered_cells": 0, "angle_deg": 0.0}

    h, w = cleanable.shape
    ux, uy = math.cos(theta), math.sin(theta)
    vx, vy = -uy, ux
    u_proj = cols * ux + rows * uy
    v_proj = cols * vx + rows * vy

    u_min = int(math.floor(float(u_proj.min())))
    u_max = int(math.ceil(float(u_proj.max())))
    v_min = float(v_proj.min())
    v_max = float(v_proj.max())

    span = v_max - v_min
    inset = min(0.8, 0.20 * float(lane_step))
    if span <= 2.0 * inset + 1e-6:
        v_vals = [0.5 * (v_min + v_max)]
    else:
        va = v_min + inset
        vb = v_max - inset
        n_lanes = max(2, int(math.ceil((vb - va) / float(lane_step))) + 1)
        step_v = (vb - va) / float(n_lanes - 1)
        v_vals = [va + i * step_v for i in range(n_lanes)]

    u_samples = np.arange(u_min, u_max + 1, 1.0)
    lane_runs_by_idx = []
    covered_cells = 0
    run_len_sum = 0.0
    num_runs = 0
    for min_cells in (8, 6, 4, 3):
        lane_runs_by_idx = []
        covered_cells = 0
        run_len_sum = 0.0
        for li, v0 in enumerate(v_vals):
            cs = np.rint(u_samples * ux + v0 * vx).astype(int)
            rs = np.rint(u_samples * uy + v0 * vy).astype(int)
            in_bounds = (rs >= 0) & (rs < h) & (cs >= 0) & (cs < w)
            line = np.zeros(len(u_samples), dtype=bool)
            line[in_bounds] = cleanable[rs[in_bounds], cs[in_bounds]]
            cur_lane = []
            for a, b in _extract_runs(line, min_cells=min_cells):
                leg_trim_a = False
                leg_trim_b = False
                if leg_blocked is not None and (b - a) >= 5:
                    def _adj_leg(rr: int, cc: int) -> bool:
                        for dr in (-1, 0, 1):
                            for dc in (-1, 0, 1):
                                nr, nc = rr + dr, cc + dc
                                if 0 <= nr < h and 0 <= nc < w and leg_blocked[nr, nc]:
                                    return True
                        return False
                    if _adj_leg(int(rs[a]), int(cs[a])):
                        a += 1
                        leg_trim_a = True
                    if (b - a) >= 4 and _adj_leg(int(rs[b]), int(cs[b])):
                        b -= 1
                        leg_trim_b = True
                p0 = (float(rs[a]), float(cs[a]))
                p1 = (float(rs[b]), float(cs[b]))
                rlen = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                if rlen < 0.5:
                    continue
                if rlen >= 4.0:
                    # Trim 0.3 cell inward only on non-leg-trimmed ends so perpendicular edge clearance >= 0.20m
                    t_trim = 0.3 / rlen
                    dr_t = p1[0] - p0[0]
                    dc_t = p1[1] - p0[1]
                    if not leg_trim_a:
                        p0 = (p0[0] + t_trim * dr_t, p0[1] + t_trim * dc_t)
                    if not leg_trim_b:
                        p1 = (p1[0] - t_trim * dr_t, p1[1] - t_trim * dc_t)
                    rlen = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                cur_lane.append({
                    "lane_idx": li,
                    "u_a": float(u_samples[a]),
                    "u_b": float(u_samples[b]),
                    "p0": p0,
                    "p1": p1,
                    "rlen": rlen,
                    "cells": (b - a + 1),
                })
                covered_cells += (b - a + 1)
                run_len_sum += rlen
            lane_runs_by_idx.append(cur_lane)
        num_runs = sum(len(ln) for ln in lane_runs_by_idx)
        if num_runs > 0:
            break

    if num_runs == 0:
        return {"runs": [], "pts": [], "num_runs": 0, "u_turns": 0, "num_cells": 0, "total_len": 0.0, "jump_len": 0.0, "covered_cells": 0, "angle_deg": 0.0}

    # Prune only tiny fragmented stub outer lanes already covered by the perimeter pass
    if len(lane_runs_by_idx) >= 3:
        max_single_lane_len = max((sum(r["rlen"] for r in ln) for ln in lane_runs_by_idx if ln), default=0.0)
        for edge_idx in (0, len(lane_runs_by_idx) - 1):
            ln = lane_runs_by_idx[edge_idx]
            if (
                len(ln) >= 2
                and sum(r["rlen"] for r in ln) < 0.25 * max_single_lane_len
                and max(r["rlen"] for r in ln) < 5.0
            ):
                lane_runs_by_idx[edge_idx] = []
        lane_runs_by_idx = [ln for ln in lane_runs_by_idx if ln]
        num_runs = sum(len(ln) for ln in lane_runs_by_idx)
        covered_cells = sum(r["cells"] for ln in lane_runs_by_idx for r in ln)
        run_len_sum = sum(r["rlen"] for ln in lane_runs_by_idx for r in ln)
        if num_runs == 0:
            return {"runs": [], "pts": [], "num_runs": 0, "u_turns": 0, "num_cells": 0, "total_len": 0.0, "jump_len": 0.0, "covered_cells": 0, "angle_deg": 0.0}

    # Cellular decomposition
    open_cells = []
    done_cells = []
    for cur_lane in lane_runs_by_idx:
        if not cur_lane:
            done_cells.extend(open_cells)
            open_cells = []
            continue
        cell_matches = {ci: [] for ci in range(len(open_cells))}
        run_matches = {ri: [] for ri in range(len(cur_lane))}
        for ci, cell in enumerate(open_cells):
            prev = cell[-1]
            pm = (0.5 * (prev["p0"][0] + prev["p1"][0]), 0.5 * (prev["p0"][1] + prev["p1"][1]))
            for ri, run in enumerate(cur_lane):
                if min(prev["u_b"], run["u_b"]) >= max(prev["u_a"], run["u_a"]) - 2.0:
                    rm = (0.5 * (run["p0"][0] + run["p1"][0]), 0.5 * (run["p0"][1] + run["p1"][1]))
                    if _line_clear_on_mask(safe_nav, pm, rm):
                        cell_matches[ci].append(ri)
                        run_matches[ri].append(ci)

        new_open = []
        extended_runs = set()
        for ci, cell in enumerate(open_cells):
            ms = cell_matches[ci]
            if len(ms) == 1 and len(run_matches[ms[0]]) == 1:
                cell.append(cur_lane[ms[0]])
                new_open.append(cell)
                extended_runs.add(ms[0])
            else:
                done_cells.append(cell)
        for ri, run in enumerate(cur_lane):
            if ri not in extended_runs:
                new_open.append([run])
        open_cells = new_open
    done_cells.extend(open_cells)

    # Order cells by shortest walkable Dijkstra distance (ROI-clipped + early-exit) + monotonic lane continuity
    roi = (
        max(0, int(rows.min()) - 14),
        min(h - 1, int(rows.max()) + 14),
        max(0, int(cols.min()) - 14),
        min(w - 1, int(cols.max()) + 14),
    )
    remaining = list(done_cells)
    cur_rc = (float(start_rc[0]), float(start_rc[1]))
    cur_lane_idx = None
    ordered_runs = []
    jump_len = 0.0
    while remaining:
        dmap = None
        if len(remaining) > 1 or any(
            not _line_clear_on_mask(safe_nav, cur_rc, ep)
            for cell in remaining
            for ep in (cell[0]["p0"], cell[0]["p1"], cell[-1]["p0"], cell[-1]["p1"])
        ):
            ep_targets = {
                (min(h - 1, max(0, int(round(ep[0])))), min(w - 1, max(0, int(round(ep[1])))))
                for cell in remaining
                for ep in (cell[0]["p0"], cell[0]["p1"], cell[-1]["p0"], cell[-1]["p1"])
            }
            ep_targets = {pt for pt in ep_targets if safe_nav[pt]}
            dmap = _dijkstra_dist_map(safe_nav, cur_rc, bound_box=roi, targets=ep_targets or None)
        best_choice = None
        best_cost = 1e12
        for ci, cell in enumerate(remaining):
            for top_down in (False, True):
                seq = list(reversed(cell)) if top_down else cell
                first = seq[0]
                for init_rev in (False, True):
                    entry_pt = first["p1"] if init_rev else first["p0"]
                    er, ec = int(round(entry_pt[0])), int(round(entry_pt[1]))
                    if dmap is not None and 0 <= er < h and 0 <= ec < w and math.isfinite(dmap[er, ec]):
                        gd = float(dmap[er, ec])
                    else:
                        gd = math.hypot(entry_pt[0] - cur_rc[0], entry_pt[1] - cur_rc[1])
                        if dmap is not None:
                            gd += 25.0
                    lane_pen = 0.0 if cur_lane_idx is None else 2.2 * abs(first["lane_idx"] - cur_lane_idx)
                    cost = gd + lane_pen
                    if cost < best_cost:
                        best_cost = cost
                        best_choice = (ci, seq, init_rev)
        ci, seq, cur_rev = best_choice
        remaining.pop(ci)
        for run in seq:
            a_pt, b_pt = (run["p1"], run["p0"]) if cur_rev else (run["p0"], run["p1"])
            if ordered_runs:
                prev_end = ordered_runs[-1][1]
                jump_len += math.hypot(a_pt[0] - prev_end[0], a_pt[1] - prev_end[1])
            ordered_runs.append((a_pt, b_pt))
            cur_rc = b_pt
            cur_lane_idx = run["lane_idx"]
            cur_rev = not cur_rev

    pts = [p for pair in ordered_runs for p in pair]
    total_len = run_len_sum + jump_len
    u_turns = max(0, num_runs - 1)
    world_ang = round(math.degrees(math.atan2(-uy, ux)) % 180.0, 1)
    return {
        "runs": ordered_runs,
        "pts": pts,
        "num_runs": num_runs,
        "u_turns": u_turns,
        "num_cells": len(done_cells),
        "total_len": total_len,
        "jump_len": jump_len,
        "covered_cells": covered_cells,
        "angle_deg": world_ang,
        "angles": theta,
    }


def _choose_min_turn_stripes(
    cleanable: np.ndarray,
    safe_nav: np.ndarray,
    poly: list,
    lane_step: int,
    start_rc: tuple,
    res: float,
    ox: float,
    oy: float,
    h: int,
    leg_blocked: np.ndarray = None,
) -> dict:
    angles = _room_orthogonal_angles(poly, res, ox, oy, h)
    cands = [_plan_stripes_for_angle(cleanable, safe_nav, th, lane_step, start_rc, leg_blocked=leg_blocked) for th in angles]
    cands = [c for c in cands if c["pts"]]
    if not cands:
        return {"runs": [], "pts": [], "num_runs": 0, "u_turns": 0, "num_cells": 0, "total_len": 0.0, "jump_len": 0.0, "covered_cells": 0, "angle_deg": 0.0}
    max_cov = max(c["covered_cells"] for c in cands)
    viable = [c for c in cands if c["covered_cells"] >= 0.85 * max_cov]
    return min(viable, key=lambda c: (c["u_turns"], c["num_cells"], round(c["jump_len"] + 0.10 * c["total_len"], 2)))


def _stamp_segment(covered: np.ndarray, p0: tuple, p1: tuple, brush_r: float = 2.5):
    h, w = covered.shape
    r0, c0 = float(p0[0]), float(p0[1])
    r1, c1 = float(p1[0]), float(p1[1])
    steps = max(2, int(math.ceil(math.hypot(r1 - r0, c1 - c0) * 2.0)))
    ri = int(math.ceil(brush_r))
    r2 = brush_r * brush_r + 1e-6
    offsets = [(dy, dx) for dy in range(-ri, ri + 1) for dx in range(-ri, ri + 1) if dx * dx + dy * dy <= r2]
    for k in range(steps + 1):
        t = k / float(steps)
        cr = int(round(r0 + t * (r1 - r0)))
        cc = int(round(c0 + t * (c1 - c0)))
        for dy, dx in offsets:
            rr, cc2 = cr + dy, cc + dx
            if 0 <= rr < h and 0 <= cc2 < w:
                covered[rr, cc2] = True


def _plan_pocket_stripes(
    rem_uncov: np.ndarray,
    pocket_nav: np.ndarray,
    safe_nav: np.ndarray,
    angles: list,
    lane_step: int,
    start_rc: tuple,
) -> list:
    """Add PCA/orthogonal & curved-corridor sweeps for >=8-cell pockets and between-furniture aisles."""
    if int(np.count_nonzero(rem_uncov)) < 8 or not angles:
        return []
    h, w = rem_uncov.shape
    vis = np.zeros_like(rem_uncov, dtype=bool)
    ry, rx = np.where(rem_uncov)
    picked = []
    cov_extra = np.zeros_like(rem_uncov, dtype=bool)
    step_c = max(4.0, float(lane_step))
    for r0, c0 in zip(ry.tolist(), rx.tolist()):
        if vis[r0, c0]:
            continue
        comp = [(r0, c0)]
        vis[r0, c0] = True
        q = deque([(r0, c0)])
        while q:
            cr, cc = q.popleft()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and rem_uncov[nr, nc] and not vis[nr, nc]:
                        vis[nr, nc] = True
                        comp.append((nr, nc))
                        q.append((nr, nc))
        if len(comp) < 8:
            continue
        cr_arr = np.array([p[0] for p in comp], dtype=float)
        cc_arr = np.array([p[1] for p in comp], dtype=float)
        cand_angles = list(angles)
        if len(comp) >= 8:
            dc_m = cc_arr - float(np.mean(cc_arr))
            dr_m = cr_arr - float(np.mean(cr_arr))
            cov_xx = float(np.dot(dc_m, dc_m))
            cov_yy = float(np.dot(dr_m, dr_m))
            cov_xy = float(np.dot(dc_m, dr_m))
            if (cov_xx + cov_yy) > 1e-3:
                th_pca = 0.5 * math.atan2(2.0 * cov_xy, cov_xx - cov_yy)
                cand_angles.extend([th_pca, th_pca + 0.5 * math.pi])
        best_th = max(cand_angles, key=lambda th: float(np.ptp(cc_arr * math.cos(th) + cr_arr * math.sin(th))))
        ux, uy = math.cos(best_th), math.sin(best_th)
        vx, vy = -uy, ux
        v_proj = cc_arr * vx + cr_arr * vy
        u_proj = cc_arr * ux + cr_arr * uy
        v_min, v_max = float(v_proj.min()), float(v_proj.max())
        u_min = int(math.floor(float(u_proj.min()))) - 2
        u_max = int(math.ceil(float(u_proj.max()))) + 2
        span_v = v_max - v_min
        if span_v <= 4.5:
            v_vals = [0.5 * (v_min + v_max)]
        else:
            n_l = max(2, int(math.ceil(span_v / step_c)))
            sv = span_v / float(n_l - 1)
            v_vals = [v_min + i * sv for i in range(n_l)]
        u_s = np.arange(u_min, u_max + 1, 1.0)
        comp_mask = np.zeros_like(rem_uncov, dtype=bool)
        for rr, cc in comp:
            comp_mask[rr, cc] = True
        min_gain = 6 if len(comp) >= 12 else 8
        for v0 in v_vals:
            cs = np.rint(u_s * ux + v0 * vx).astype(int)
            rs = np.rint(u_s * uy + v0 * vy).astype(int)
            inb = (rs >= 0) & (rs < h) & (cs >= 0) & (cs < w)
            line = np.zeros(len(u_s), dtype=bool)
            line[inb] = pocket_nav[rs[inb], cs[inb]]
            for a, b in _extract_runs(line, min_cells=3):
                rr_s, cc_s = rs[a : b + 1], cs[a : b + 1]
                hits = np.where(comp_mask[rr_s, cc_s] & (~cov_extra[rr_s, cc_s]))[0]
                if len(hits) < 2:
                    continue
                i0 = max(0, int(hits[0]) - 2)
                i1 = min(len(rr_s) - 1, int(hits[-1]) + 2)
                if i1 - i0 < 2:
                    continue
                p0 = (float(rr_s[i0]), float(cc_s[i0]))
                p1 = (float(rr_s[i1]), float(cc_s[i1]))
                if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 2.5:
                    continue
                tmp = np.zeros_like(rem_uncov, dtype=bool)
                _stamp_segment(tmp, p0, p1, brush_r=2.5)
                gain = int(np.count_nonzero(tmp & comp_mask & (~cov_extra)))
                if gain >= min_gain:
                    cov_extra |= tmp
                    picked.append((p0, p1))
        # Curved / narrow corridor fallback for remaining uncovered cells between furniture
        comp_rem = comp_mask & (~cov_extra)
        if int(np.count_nonzero(comp_rem)) >= 12:
            rr_r, cc_r = np.where(comp_rem)
            pts_rem = list(zip(rr_r.tolist(), cc_r.tolist()))
            seed = pts_rem[0]
            p_a = max(pts_rem, key=lambda p: (p[0] - seed[0]) ** 2 + (p[1] - seed[1]) ** 2)
            p_b = max(pts_rem, key=lambda p: (p[0] - p_a[0]) ** 2 + (p[1] - p_a[1]) ** 2)
            if math.hypot(p_b[0] - p_a[0], p_b[1] - p_a[1]) >= 3.0:
                chain = _route_on_mask(safe_nav, p_a, p_b)
                for s0, s1 in zip(chain[:-1], chain[1:]):
                    if math.hypot(s1[0] - s0[0], s1[1] - s0[1]) < 2.0:
                        continue
                    tmp = np.zeros_like(rem_uncov, dtype=bool)
                    _stamp_segment(tmp, s0, s1, brush_r=2.5)
                    if int(np.count_nonzero(tmp & comp_mask & (~cov_extra))) >= 6:
                        cov_extra |= tmp
                        picked.append(((float(s0[0]), float(s0[1])), (float(s1[0]), float(s1[1]))))
    if not picked:
        return []

    pr_all = np.array([pt[0] for pair in picked for pt in pair] + [float(start_rc[0])], dtype=float)
    pc_all = np.array([pt[1] for pair in picked for pt in pair] + [float(start_rc[1])], dtype=float)
    roi = (
        max(0, int(math.floor(float(pr_all.min()))) - 14),
        min(h - 1, int(math.ceil(float(pr_all.max()))) + 14),
        max(0, int(math.floor(float(pc_all.min()))) - 14),
        min(w - 1, int(math.ceil(float(pc_all.max()))) + 14),
    )
    ordered = []
    cur_rc = (float(start_rc[0]), float(start_rc[1]))
    while picked:
        ep_targets = {
            (min(h - 1, max(0, int(round(ep[0])))), min(w - 1, max(0, int(round(ep[1])))))
            for pair in picked
            for ep in pair
        }
        ep_targets = {pt for pt in ep_targets if safe_nav[pt]}
        dmap = _dijkstra_dist_map(safe_nav, cur_rc, bound_box=roi, targets=ep_targets or None)
        best = None
        best_d = 1e12
        for idx, (p0, p1) in enumerate(picked):
            for rev in (False, True):
                ep = p1 if rev else p0
                er, ec = int(round(ep[0])), int(round(ep[1]))
                gd = float(dmap[er, ec]) if (0 <= er < h and 0 <= ec < w and math.isfinite(dmap[er, ec])) else (
                    math.hypot(ep[0] - cur_rc[0], ep[1] - cur_rc[1]) + 25.0
                )
                if gd < best_d:
                    best_d = gd
                    best = (idx, (p1, p0) if rev else (p0, p1))
        idx, pair = best
        picked.pop(idx)
        ordered.append(pair)
        cur_rc = pair[1]
    return ordered


def _plan_leg_maze_probes(
    safe_leg: np.ndarray,
    z_mask: np.ndarray,
    legs_occ: np.ndarray,
    covered: np.ndarray,
    angles: list,
    start_rc: tuple,
) -> list:
    """Find clear centerline corridors through dense chair-leg grids (e.g. Dining Room) reaching uncovered pockets."""
    if int(np.count_nonzero(legs_occ & z_mask)) < 8:
        return []
    target_space = safe_leg & z_mask
    near_legs = _disk_dilation(legs_occ, 7.0) & z_mask
    uncovered = target_space & near_legs & (~covered)
    if int(np.count_nonzero(uncovered)) < 10:
        return []

    h, w = safe_leg.shape
    zr, zc = np.where(z_mask)
    roi = (
        max(0, int(zr.min()) - 14),
        min(h - 1, int(zr.max()) + 14),
        max(0, int(zc.min()) - 14),
        min(w - 1, int(zc.max()) + 14),
    )
    leg_dist = _distance_from_obstacles(legs_occ, bound_box=roi, max_dist=10.0)
    cands = []
    for th in angles:
        ux, uy = math.cos(th), math.sin(th)
        vx, vy = -uy, ux
        rows, cols = np.where(target_space)
        if len(rows) == 0:
            continue
        u_proj = cols * ux + rows * uy
        v_proj = cols * vx + rows * vy
        u_min = int(math.floor(float(u_proj.min())))
        u_max = int(math.ceil(float(u_proj.max())))
        v_min = int(math.floor(float(v_proj.min())))
        v_max = int(math.ceil(float(v_proj.max())))
        u_samples = np.arange(u_min, u_max + 1, 1.0)
        for v0 in range(v_min, v_max + 1, 1):
            cs = np.rint(u_samples * ux + float(v0) * vx).astype(int)
            rs = np.rint(u_samples * uy + float(v0) * vy).astype(int)
            inb = (rs >= 0) & (rs < h) & (cs >= 0) & (cs < w)
            line = np.zeros(len(u_samples), dtype=bool)
            line[inb] = target_space[rs[inb], cs[inb]]
            for a, b in _extract_runs(line, min_cells=5):
                rr_seg = rs[a : b + 1]
                cc_seg = cs[a : b + 1]
                # Trim corridor to span the local uncovered leg-maze zone (+2 cells margin)
                unc_mask = uncovered[rr_seg, cc_seg]
                unc_idx = np.where(unc_mask)[0]
                if len(unc_idx) < 4:
                    continue
                i0 = max(0, int(unc_idx[0]) - 2)
                i1 = min(len(rr_seg) - 1, int(unc_idx[-1]) + 2)
                if i1 - i0 < 4:
                    continue
                rr_sub = rr_seg[i0 : i1 + 1]
                cc_sub = cc_seg[i0 : i1 + 1]
                clr_mean = float(np.mean(leg_dist[rr_sub, cc_sub]))
                clr_min = float(np.min(leg_dist[rr_sub, cc_sub]))
                if clr_min < 2.8:
                    continue
                score = len(unc_idx) * (1.0 + 0.30 * min(6.0, clr_mean)) + 0.15 * len(rr_sub)
                cands.append({
                    "score": score,
                    "p0": (float(rr_sub[0]), float(cc_sub[0])),
                    "p1": (float(rr_sub[-1]), float(cc_sub[-1])),
                    "rr": rr_sub,
                    "cc": cc_sub,
                })

    if not cands:
        return []
    cands.sort(key=lambda c: c["score"], reverse=True)

    cur_covered = covered.copy()
    picked = []
    cur_rc = start_rc
    for c in cands:
        if len(picked) >= 12:
            break
        new_unc = int(np.count_nonzero(uncovered[c["rr"], c["cc"]] & (~cur_covered[c["rr"], c["cc"]])))
        if new_unc < 4:
            continue
        _stamp_segment(cur_covered, c["p0"], c["p1"], brush_r=4.2)
        picked.append((c["p0"], c["p1"]))

    # Order picked probe corridors cleanly via ROI-clipped Dijkstra on safe_leg
    ordered = []
    while picked:
        ep_targets = {
            (min(h - 1, max(0, int(round(ep[0])))), min(w - 1, max(0, int(round(ep[1])))))
            for pair in picked
            for ep in pair
        }
        ep_targets = {pt for pt in ep_targets if safe_leg[pt]}
        dmap = _dijkstra_dist_map(safe_leg, cur_rc, bound_box=roi, targets=ep_targets or None)
        best = None
        best_d = 1e12
        for idx, (p0, p1) in enumerate(picked):
            for rev in (False, True):
                ep = p1 if rev else p0
                er, ec = int(round(ep[0])), int(round(ep[1]))
                gd = float(dmap[er, ec]) if (0 <= er < h and 0 <= ec < w and math.isfinite(dmap[er, ec])) else (
                    math.hypot(ep[0] - cur_rc[0], ep[1] - cur_rc[1]) + 25.0
                )
                if gd < best_d:
                    best_d = gd
                    best = (idx, (p1, p0) if rev else (p0, p1))
        idx, pair = best
        picked.pop(idx)
        ordered.append(pair)
        cur_rc = pair[1]
    return ordered


def plan_coverage(
    selected_zones: list,
    meta: dict,
    map_pgm: str = "/data/maps/map.pgm",
    keepout_pgm: str = "/data/maps/keepout_mask.pgm",
    lane_spacing_m: float = 0.25,
    wall_clearance_m: float = 0.20,
    start_xy: tuple = (0.0, 0.0),
    perimeter_pass: bool = True,
    edge_clearance_m: float = 0.165,
    display_pgm: str = None,
    leg_clearance_m: float = 0.175,
    live_env_pgm: str = None,
    all_zones: list = None,
) -> dict:
    """Compute kinematic perimeter, boustrophedon stripes, shortest transits, and leg-maze probes."""
    if not selected_zones:
        return {
            "waypoints": [],
            "zone_plans": [],
            "segments": [],
            "stats": {
                "waypoint_count": 0,
                "edge_waypoint_count": 0,
                "est_length_m": 0.0,
                "cleanable_area_m2": 0.0,
                "zone_count": 0,
            },
        }

    kin = load_kinematics() if load_kinematics else {}
    d_front_x = float(kin.get("d_front_x", NEATO_FRONT_X))
    d_half_w = float(kin.get("d_half_w", NEATO_HALF_W))
    d_rear_r = float(kin.get("d_rear_r", NEATO_REAR_R))
    d_corner_swing_r = math.hypot(d_front_x, d_half_w)
    wall_gap_m = 0.020
    wall_offset_m = d_half_w + wall_gap_m
    inside_backup_m = round(max(0.060, d_corner_swing_r + 0.015 - (d_front_x + 0.015)), 3)
    outside_backup_max_m = round(d_front_x + 0.045, 3)

    res = float(meta["resolution"])
    ox, oy = float(meta["origin"][0]), float(meta["origin"][1])

    with Image.open(map_pgm) as im:
        arr = np.array(im.convert("L"))
    h, w = arr.shape
    free = arr >= 230
    static_free = free.copy()
    wall_occ = arr < 100
    cleared_live = np.zeros_like(free, dtype=bool)

    # Display-only movable chair/table legs from map_display.pgm are UI landmarks only and
    # are avoided dynamically via live 5 Hz LIDAR + Nav2 obstacle_layer, while permanent
    # solid furniture in map.pgm (solid_obs) and solid live obstacles in map_live_plan.pgm
    # remain statically avoided.
    legs_occ = np.zeros_like(free, dtype=bool)

    env_path = live_env_pgm if live_env_pgm is not None else os.path.join(os.path.dirname(map_pgm), "map_live_plan.pgm")
    if env_path and os.path.exists(env_path):
        with open(env_path, "rb") as _efp:
            with Image.open(_efp) as eim:
                larr = np.array(eim.convert("L"))
        if larr.shape == arr.shape:
            added_live = free & (larr < 100)
            cleared_live = ((arr < 230) | legs_occ) & (larr >= 230)
            revealed_wall = (arr >= 100) & (arr < 230) & (larr < 100)
            added_solid = np.zeros_like(free, dtype=bool)
            if np.any(added_live):
                vis_live = np.zeros_like(free, dtype=bool)
                ay_list, ax_list = np.where(added_live)
                for r0, c0 in zip(ay_list.tolist(), ax_list.tolist()):
                    if vis_live[r0, c0]:
                        continue
                    comp = []
                    q = deque([(r0, c0)])
                    vis_live[r0, c0] = True
                    while q:
                        cr, cc = q.popleft()
                        comp.append((cr, cc))
                        for dr in (-2, -1, 0, 1, 2):
                            nr = cr + dr
                            if nr < 0 or nr >= h:
                                continue
                            for dc in (-2, -1, 0, 1, 2):
                                if dr == 0 and dc == 0:
                                    continue
                                nc = cc + dc
                                if 0 <= nc < w and added_live[nr, nc] and not vis_live[nr, nc]:
                                    vis_live[nr, nc] = True
                                    q.append((nr, nc))
                    if len(comp) >= 6:
                        for rr, cc in comp:
                            added_solid[rr, cc] = True
            free = (free & (~added_solid)) | cleared_live
            wall_occ = (wall_occ | added_solid | revealed_wall) & (~cleared_live)
            if np.any(added_solid) or np.any(cleared_live):
                solid_combined = _solidify_live_obstacles(wall_occ, max_hole_cells=700)
                new_holes = solid_combined & (~wall_occ)
                if np.any(new_holes):
                    live_touch = added_solid | cleared_live
                    for _ in range(2):
                        pl = np.pad(live_touch, 1, constant_values=False)
                        live_touch = (
                            pl[:-2, 1:-1] | pl[2:, 1:-1] | pl[1:-1, :-2] | pl[1:-1, 2:]
                            | pl[:-2, :-2] | pl[:-2, 2:] | pl[2:, :-2] | pl[2:, 2:] | live_touch
                        )
                    filled_holes = np.zeros_like(free, dtype=bool)
                    vis_nh = np.zeros_like(free, dtype=bool)
                    hy_list, hx_list = np.where(new_holes)
                    for r0, c0 in zip(hy_list.tolist(), hx_list.tolist()):
                        if vis_nh[r0, c0]:
                            continue
                        comp = []
                        touches_live = False
                        qh = deque([(r0, c0)])
                        vis_nh[r0, c0] = True
                        while qh:
                            cr, cc = qh.popleft()
                            comp.append((cr, cc))
                            if live_touch[cr, cc]:
                                touches_live = True
                            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                                nr, nc = cr + dr, cc + dc
                                if 0 <= nr < h and 0 <= nc < w and new_holes[nr, nc] and not vis_nh[nr, nc]:
                                    vis_nh[nr, nc] = True
                                    qh.append((nr, nc))
                        if touches_live:
                            for rr, cc in comp:
                                filled_holes[rr, cc] = True
                    if np.any(filled_holes):
                        wall_occ |= filled_holes
                        free &= (~filled_holes)
                        cleared_live &= (~filled_holes)
            legs_occ = legs_occ & (~cleared_live)

    if os.path.exists(keepout_pgm):
        with Image.open(keepout_pgm) as kim:
            ko = np.array(kim.convert("L"))
        if ko.shape == arr.shape:
            free = free & (ko >= 230)

    # Expand zone masks into newly cleared wall-adjacent alcoves via nearest-zone multi-source BFS (<= 1.25m)
    expandable_alcove = cleared_live & (~static_free) & free
    alcove_by_zid = {}
    if np.any(expandable_alcove):
        zone_pool = list(all_zones) if all_zones else list(selected_zones)
        owner = np.full((h, w), -1, dtype=np.int32)
        q_alc = deque()
        for zi, zz in enumerate(zone_pool):
            zm_i = _rasterize_polygon(zz["polygon"], w, h, res, ox, oy)
            yr, xc = np.where(zm_i)
            for cr, cc in zip(yr.tolist(), xc.tolist()):
                if expandable_alcove[cr, cc] and owner[cr, cc] < 0:
                    owner[cr, cc] = zi
                    q_alc.append((cr, cc, 0))
                else:
                    adj_alc = False
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < h and 0 <= nc < w and expandable_alcove[nr, nc]:
                            adj_alc = True
                            break
                    if adj_alc and owner[cr, cc] < 0:
                        owner[cr, cc] = zi
                        q_alc.append((cr, cc, 0))
        while q_alc:
            cr, cc, depth = q_alc.popleft()
            if depth >= 25:
                continue
            own_i = owner[cr, cc]
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < h and 0 <= nc < w and expandable_alcove[nr, nc] and owner[nr, nc] < 0:
                    owner[nr, nc] = own_i
                    q_alc.append((nr, nc, depth + 1))
        for zi, zz in enumerate(zone_pool):
            am = expandable_alcove & (owner == zi)
            if np.any(am):
                alcove_by_zid[zz.get("id")] = am

    clearance_cells = max(1, int(round(wall_clearance_m / res)))
    edge_box_r = max(1, int(math.floor((wall_offset_m / res) - 0.5)))
    inside_shift_cells = max(0.0, (wall_offset_m / res) - (edge_box_r + 0.5))
    leg_cells = max(1.0, max(float(leg_clearance_m), d_half_w + 0.052) / res)
    leg_tight_cells = leg_cells
    start_rc = (
        h - 1 - int(round((float(start_xy[1]) - oy) / res)),
        int(round((float(start_xy[0]) - ox) / res)),
    )

    # Separate solid walls/large furniture (>= 0.14 m2) from small chair/table legs so tight leg-maze corridors stay navigable
    raw_obs = ~free
    obs_vis = np.zeros_like(raw_obs, dtype=bool)
    solid_obs = np.zeros_like(raw_obs, dtype=bool)
    small_obs = legs_occ.copy()
    oy_xs = np.where(raw_obs)
    for r0, c0 in zip(oy_xs[0].tolist(), oy_xs[1].tolist()):
        if obs_vis[r0, c0]:
            continue
        comp = [(r0, c0)]
        obs_vis[r0, c0] = True
        q_obs = deque([(r0, c0)])
        while q_obs:
            cr, cc = q_obs.popleft()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and raw_obs[nr, nc] and not obs_vis[nr, nc]:
                        obs_vis[nr, nc] = True
                        comp.append((nr, nc))
                        q_obs.append((nr, nc))
        dst = solid_obs if (len(comp) * res * res >= 0.14) else small_obs
        for cr, cc in comp:
            dst[cr, cc] = True

    free_solid = ~solid_obs
    safe_walls = _keep_reachable_component(_disk_erosion(free_solid, clearance_cells), start_rc)
    edge_safe_walls = _keep_reachable_component(_box_erosion(free_solid, edge_box_r), start_rc)
    leg_blocked = _disk_dilation(small_obs, leg_cells) if np.any(small_obs) else np.zeros_like(free, dtype=bool)
    leg_tight_blocked = _disk_dilation(small_obs, leg_tight_cells) if np.any(small_obs) else np.zeros_like(free, dtype=bool)
    safe = _keep_reachable_component(safe_walls & (~leg_blocked), start_rc)
    edge_safe = _keep_reachable_component(edge_safe_walls & (~leg_blocked), start_rc)
    # Block dense occupied chair-leg clusters (>= 6 real legs, ignoring gray SLAM noise) in edge_cleanable
    real_small_obs = small_obs & (wall_occ | legs_occ)
    leg_edge_r = max(1, int(math.ceil(leg_cells)))
    edge_leg_blocked = np.zeros_like(free, dtype=bool)
    if np.any(real_small_obs):
        _leg_id = np.zeros((h, w), dtype=np.int32)
        _lid = 0
        _sr, _sc = np.where(real_small_obs)
        for _r0, _c0 in zip(_sr.tolist(), _sc.tolist()):
            if _leg_id[_r0, _c0]:
                continue
            _lid += 1
            _leg_id[_r0, _c0] = _lid
            _q = deque([(_r0, _c0)])
            while _q:
                _cr, _cc = _q.popleft()
                for _dr in (-1, 0, 1):
                    for _dc in (-1, 0, 1):
                        _nr, _nc = _cr + _dr, _cc + _dc
                        if 0 <= _nr < h and 0 <= _nc < w and real_small_obs[_nr, _nc] and _leg_id[_nr, _nc] == 0:
                            _leg_id[_nr, _nc] = _lid
                            _q.append((_nr, _nc))
        _lb_raw = ~_box_erosion(~real_small_obs, leg_edge_r)
        _lb_grp = _box_erosion(~_box_erosion(~_lb_raw, 6), 6)
        _vis_g = np.zeros_like(_lb_grp, dtype=bool)
        _gr, _gc = np.where(_lb_grp)
        for _r0, _c0 in zip(_gr.tolist(), _gc.tolist()):
            if _vis_g[_r0, _c0]:
                continue
            _comp = [(_r0, _c0)]
            _vis_g[_r0, _c0] = True
            _q = deque([(_r0, _c0)])
            while _q:
                _cr, _cc = _q.popleft()
                for _dr, _dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    _nr, _nc = _cr + _dr, _cc + _dc
                    if 0 <= _nr < h and 0 <= _nc < w and _lb_grp[_nr, _nc] and not _vis_g[_nr, _nc]:
                        _vis_g[_nr, _nc] = True
                        _comp.append((_nr, _nc))
                        _q.append((_nr, _nc))
            _ids = {_leg_id[_rr, _cc] for _rr, _cc in _comp if _leg_id[_rr, _cc] > 0}
            if len(_ids) >= 6:
                for _rr, _cc in _comp:
                    edge_leg_blocked[_rr, _cc] = True
    edge_safe_rect = _keep_reachable_component(edge_safe_walls & (~edge_leg_blocked), start_rc)
    safe_leg = _keep_reachable_component(safe_walls & (~leg_tight_blocked), start_rc)
    obs_dist_m = np.maximum(0.0, (_distance_from_obstacles(raw_obs, max_dist=12.0) - 0.5) * res)
    lane_step = max(4, int(round(lane_spacing_m / res)))

    # Order zones by actual shortest walkable distance on edge_safe
    remaining_zones = list(selected_zones)
    ordered_zones = []
    order_rc = start_rc
    while remaining_zones:
        dmap = _dijkstra_dist_map(edge_safe, order_rc)
        best_idx = 0
        best_d = 1e18
        best_exit = order_rc
        for zi, z in enumerate(remaining_zones):
            z_m = _rasterize_polygon(z["polygon"], w, h, res, ox, oy)
            if z.get("id") in alcove_by_zid:
                z_m = z_m | alcove_by_zid[z.get("id")]
            zm = edge_safe & z_m
            if not np.any(zm):
                zm = safe_leg & z_m
            zr, zc = np.where(zm)
            if len(zr) == 0:
                cx, cy = _poly_centroid(z["polygon"])
                cand_d = 1e9 + math.hypot((cx - ox) / res - order_rc[1], (h - 1 - (cy - oy) / res) - order_rc[0])
                cand_exit = order_rc
            else:
                dists = dmap[zr, zc]
                mi = int(np.argmin(dists))
                cand_d = float(dists[mi]) if math.isfinite(dists[mi]) else 1e8
                cand_exit = (int(zr[mi]), int(zc[mi]))
            if cand_d < best_d:
                best_d = cand_d
                best_idx = zi
                best_exit = cand_exit
        chosen_z = remaining_zones.pop(best_idx)
        ordered_zones.append(chosen_z)
        order_rc = best_exit

    def _to_world_wps(pts_list: list) -> list:
        out_wps = []
        for idx, (rr, cc, zid, zname, phase) in enumerate(pts_list):
            wx = round(ox + cc * res, 3)
            wy = round(oy + (h - 1 - rr) * res, 3)
            if idx + 1 < len(pts_list):
                nrr, ncc, _, _, _ = pts_list[idx + 1]
                nwx = ox + ncc * res
                nwy = oy + (h - 1 - nrr) * res
                yaw = round(math.atan2(nwy - wy, nwx - wx), 3)
            elif out_wps:
                yaw = out_wps[-1]["yaw"]
            else:
                yaw = 0.0
            out_wps.append({"x": wx, "y": wy, "yaw": yaw, "zone_id": zid, "zone_name": zname, "phase": phase})
        return out_wps

    zone_plans = []
    segments = []
    stripe_wps_all = []
    edge_count_all = 0
    total_runs = 0
    total_turns = 0
    total_furniture_loops = 0
    total_cleanable_cells = 0
    est_len = 0.0
    transit_len = 0.0
    prev_rc = None
    cur_rc = start_rc

    def _emit_segment(a_rc: tuple, b_rc: tuple, nav_mask: np.ndarray, phase: str, zid: str = "", wp_seq: int = -1):
        nonlocal est_len, transit_len, prev_rc
        if math.hypot(b_rc[0] - a_rc[0], b_rc[1] - a_rc[1]) <= 0.25:
            prev_rc = b_rc
            return
        if _line_clear_on_mask(nav_mask, a_rc, b_rc):
            chain = [a_rc, b_rc]
        else:
            chain = _route_on_mask(nav_mask, a_rc, b_rc)
        for p1, p2 in zip(chain[:-1], chain[1:]):
            x1 = round(ox + p1[1] * res, 3)
            y1 = round(oy + (h - 1 - p1[0]) * res, 3)
            x2 = round(ox + p2[1] * res, 3)
            y2 = round(oy + (h - 1 - p2[0]) * res, 3)
            seg_len = math.hypot(x2 - x1, y2 - y1)
            if seg_len > 0.01:
                segments.append([[x1, y1], [x2, y2], phase, zid, wp_seq])
                est_len += seg_len
                if phase.startswith("transit"):
                    transit_len += seg_len
        prev_rc = b_rc

    for z in ordered_zones:
        z_mask = _rasterize_polygon(z["polygon"], w, h, res, ox, oy)
        if z.get("id") in alcove_by_zid:
            z_mask = z_mask | alcove_by_zid[z.get("id")]
        cleanable = safe & z_mask
        _ec_raw = _box_erosion(free_solid & z_mask, edge_box_r) & edge_safe_rect
        edge_cleanable = _keep_reachable_component(_ec_raw, start_rc) if np.any(_ec_raw) else (_box_erosion(free_solid & z_mask, edge_box_r) & edge_safe_walls)
        if not np.any(edge_cleanable):
            edge_cleanable = edge_safe_walls & z_mask
        if perimeter_pass and np.any(edge_cleanable):
            sweep_inset_cells = max(1, int(round(lane_spacing_m / res)) - 1)
            stripe_cleanable = _box_erosion(edge_cleanable, sweep_inset_cells) & cleanable
        else:
            stripe_cleanable = cleanable
        cells = int(np.count_nonzero(cleanable | edge_cleanable | (safe_leg & z_mask)))
        if cells == 0:
            continue
        total_cleanable_cells += cells

        z_edge = []
        edge_entry = None
        floops = []
        covered_zone = np.zeros_like(free, dtype=bool)
        if perimeter_pass and np.any(edge_cleanable):
            entry_dmap = _dijkstra_dist_map(edge_safe, cur_rc)
            edge_loop = _extract_edge_loop(edge_cleanable, cur_rc, inside_shift_cells=inside_shift_cells, dist_map=entry_dmap)
            if edge_loop:
                z_edge = [(float(pr), float(pc), z["id"], z["name"], "edge") for pr, pc in edge_loop]
                cur_xy_for_entry = (ox + cur_rc[1] * res, oy + (h - 1 - cur_rc[0]) * res)
                edge_entry = _find_edge_entry(edge_loop, wall_occ, cur_xy_for_entry, res, ox, oy, h, w)
                cur_rc = (edge_loop[-1][0], edge_loop[-1][1])

            raw_floops = _extract_furniture_loops(
                edge_cleanable,
                z_mask,
                res,
                inside_shift_cells=inside_shift_cells,
                min_area_m2=0.10,
            )
            z_rows, z_cols = np.where(z_mask)
            z_roi = (
                max(0, int(z_rows.min()) - 12),
                min(h - 1, int(z_rows.max()) + 12),
                max(0, int(z_cols.min()) - 12),
                min(w - 1, int(z_cols.max()) + 12),
            )
            rem_fl = list(raw_floops)
            while rem_fl:
                ftargets = {
                    (min(h - 1, max(0, int(round(pt[0])))), min(w - 1, max(0, int(round(pt[1])))))
                    for fl in rem_fl
                    for pt in fl[:-1]
                }
                ftargets = {pt for pt in ftargets if edge_safe[pt]}
                dmap = _dijkstra_dist_map(edge_safe, cur_rc, bound_box=z_roi, targets=ftargets or None)
                best_fi = 0
                best_d = 1e18
                for fi, fl in enumerate(rem_fl):
                    for pt in fl[:-1]:
                        pr, pc = int(round(pt[0])), int(round(pt[1]))
                        gd = float(dmap[pr, pc]) if (0 <= pr < h and 0 <= pc < w and math.isfinite(dmap[pr, pc])) else (
                            math.hypot(pt[0] - cur_rc[0], pt[1] - cur_rc[1]) + 25.0
                        )
                        if gd < best_d:
                            best_d = gd
                            best_fi = fi
                rot = _rotate_closed_loop(rem_fl.pop(best_fi), cur_rc, dist_map=dmap)
                clean_fl = []
                for rr, cc in rot:
                    iri = min(h - 1, max(0, int(round(rr))))
                    ici = min(w - 1, max(0, int(round(cc))))
                    if leg_blocked[iri, ici]:
                        snap = _nearest_true_rc(edge_safe, (rr, cc))
                        if snap is not None:
                            rr, cc = float(snap[0]), float(snap[1])
                    clean_fl.append((float(rr), float(cc), z["id"], z["name"], "edge"))
                if len(clean_fl) >= 4:
                    floops.append(clean_fl)
                    cur_rc = (clean_fl[-1][0], clean_fl[-1][1])

        zone_stripe_pts = []
        ordered_runs = []
        sweep_info = {"angle_deg": 0.0, "num_runs": 0, "u_turns": 0}
        angles = _room_orthogonal_angles(z["polygon"], res, ox, oy, h)
        if np.any(stripe_cleanable):
            chosen = _choose_min_turn_stripes(
                stripe_cleanable, safe, z["polygon"], lane_step, cur_rc, res, ox, oy, h, leg_blocked=leg_blocked
            )
            ordered_runs = list(chosen.get("runs") or [])
            for a_pt, b_pt in ordered_runs:
                _stamp_segment(covered_zone, a_pt, b_pt, brush_r=2.5)
            sweep_info = {
                "angle_deg": chosen["angle_deg"],
                "num_runs": chosen["num_runs"],
                "u_turns": chosen["u_turns"],
            }

        # Stamp edge and furniture passes as covered before probing narrow leg-maze aisles
        for i in range(len(z_edge) - 1):
            _stamp_segment(covered_zone, (z_edge[i][0], z_edge[i][1]), (z_edge[i + 1][0], z_edge[i + 1][1]), brush_r=2.5)
        for fl in floops:
            for i in range(len(fl) - 1):
                _stamp_segment(covered_zone, (fl[i][0], fl[i][1]), (fl[i + 1][0], fl[i + 1][1]), brush_r=2.5)

        probe_start = ordered_runs[-1][1] if ordered_runs else cur_rc
        leg_probes = []
        if leg_probes:
            ordered_runs.extend(leg_probes)
            sweep_info["num_runs"] += len(leg_probes)
            sweep_info["u_turns"] += len(leg_probes)

        if perimeter_pass and np.any(edge_cleanable):
            _ec_obs = ~edge_cleanable
            _ext_obs = np.zeros_like(_ec_obs, dtype=bool)
            _by, _bx = np.where(_ec_obs & (np.arange(h)[:, None] == 0) | _ec_obs & (np.arange(h)[:, None] == h - 1) | _ec_obs & (np.arange(w)[None, :] == 0) | _ec_obs & (np.arange(w)[None, :] == w - 1))
            if len(_by) > 0:
                _q_ext = deque(zip(_by.tolist(), _bx.tolist()))
                _ext_obs[_by, _bx] = True
                while _q_ext:
                    _cr, _cc = _q_ext.popleft()
                    for _dr, _dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        _nr, _nc = _cr + _dr, _cc + _dc
                        if 0 <= _nr < h and 0 <= _nc < w and _ec_obs[_nr, _nc] and not _ext_obs[_nr, _nc]:
                            _ext_obs[_nr, _nc] = True
                            _q_ext.append((_nr, _nc))
            _outer_inset = _box_erosion(~_ext_obs, max(3, int(round(lane_spacing_m / res)) - 1))
            pocket_nav = cleanable & _outer_inset
        else:
            pocket_nav = cleanable
        rem_uncov = pocket_nav & (~covered_zone)
        pocket_runs = _plan_pocket_stripes(rem_uncov, pocket_nav, safe, angles, lane_step, probe_start)
        if pocket_runs:
            had_runs = bool(ordered_runs)
            ordered_runs.extend(pocket_runs)
            for a_pt, b_pt in pocket_runs:
                _stamp_segment(covered_zone, a_pt, b_pt, brush_r=2.5)
            sweep_info["num_runs"] += len(pocket_runs)
            sweep_info["u_turns"] += len(pocket_runs) if had_runs else max(0, len(pocket_runs) - 1)

        for a_pt, b_pt in ordered_runs:
            zone_stripe_pts.append((a_pt[0], a_pt[1], z["id"], z["name"], "stripe"))
            zone_stripe_pts.append((b_pt[0], b_pt[1], z["id"], z["name"], "stripe"))
        if zone_stripe_pts:
            cur_rc = (zone_stripe_pts[-1][0], zone_stripe_pts[-1][1])

        # Emit segments with transit vs active sweep separation; expand edge & furniture loops with exact kinematics
        zone_edge_obs = raw_obs | (~z_mask)
        zone_obs_dist_m = np.maximum(0.0, (_distance_from_obstacles(zone_edge_obs, max_dist=12.0) - 0.5) * res)
        raw_edge_world = _annotate_edge_corners(_to_world_wps(z_edge), inside_backup_m, outside_backup_max_m)
        edge_world = _subdivide_waypoints_max_step(
            _expand_kinematic_edge_waypoints(
                raw_edge_world, zone_obs_dist_m, solid_obs, edge_safe, res, ox, oy, h, w, kin
            ),
            max_step_m=1.0,
            solid_obs=solid_obs,
            nav_mask=None,
            res=res,
            ox=ox,
            oy=oy,
            h=h,
            w=w,
            d_half_w=d_half_w,
        )
        raw_floop_world = [
            _annotate_edge_corners(_to_world_wps(fl), inside_backup_m, outside_backup_max_m) for fl in floops
        ]
        floop_world = [
            _subdivide_waypoints_max_step(
                _expand_kinematic_edge_waypoints(
                    flw, zone_obs_dist_m, solid_obs, edge_safe, res, ox, oy, h, w, kin
                ),
                max_step_m=1.0,
                solid_obs=solid_obs,
                nav_mask=None,
                res=res,
                ox=ox,
                oy=oy,
                h=h,
                w=w,
                d_half_w=d_half_w,
            )
            for flw in raw_floop_world
        ]
        stripe_world = _subdivide_waypoints_max_step(
            _expand_kinematic_stripe_waypoints(_to_world_wps(zone_stripe_pts)),
            max_step_m=1.0,
            solid_obs=solid_obs,
            nav_mask=safe,
            res=res,
            ox=ox,
            oy=oy,
            h=h,
            w=w,
            d_half_w=d_half_w,
        )

        def _emit_kin_loop_segments(loop_wps: list, phase_prefix: str = "edge", seq_offset: int = 0):
            nonlocal prev_rc, est_len
            if not loop_wps:
                return
            first_rc = (
                (h - 1) - (float(loop_wps[0]["y"]) - oy) / res,
                (float(loop_wps[0]["x"]) - ox) / res,
            )
            if prev_rc is not None:
                t_ph = "transit" if phase_prefix == "edge" else "transit_furniture"
                _emit_segment(prev_rc, first_rc, edge_safe, t_ph, z["id"], seq_offset)
            else:
                prev_rc = first_rc
            prev_xy = (float(loop_wps[0]["x"]), float(loop_wps[0]["y"]))
            for wi in range(1, len(loop_wps)):
                wpt = loop_wps[wi]
                nx, ny = float(wpt["x"]), float(wpt["y"])
                seg_l = math.hypot(nx - prev_xy[0], ny - prev_xy[1])
                if seg_l > 0.01:
                    raw_ph = str(wpt.get("phase") or "edge")
                    if phase_prefix == "furniture":
                        if raw_ph == "edge":
                            ph = "furniture"
                        elif raw_ph == "edge_rev":
                            ph = "furniture_rev"
                        elif raw_ph == "edge_reengage":
                            ph = "furniture_reengage"
                        else:
                            ph = raw_ph
                    else:
                        ph = raw_ph
                    segments.append([[round(prev_xy[0], 3), round(prev_xy[1], 3)], [round(nx, 3), round(ny, 3)], ph, z["id"], seq_offset + wi])
                    est_len += seg_l
                    prev_xy = (nx, ny)
                    prev_rc = ((h - 1) - (ny - oy) / res, (nx - ox) / res)

        _emit_kin_loop_segments(edge_world, "edge", 0)
        f_seq_base = 0
        for flw in floop_world:
            _emit_kin_loop_segments(flw, "furniture", f_seq_base)
            f_seq_base += len(flw)

        if stripe_world:
            s0_rc = (
                (h - 1) - (float(stripe_world[0]["y"]) - oy) / res,
                (float(stripe_world[0]["x"]) - ox) / res,
            )
            if prev_rc is not None:
                _emit_segment(prev_rc, s0_rc, safe, "transit_stripe", z["id"], 0)
            else:
                prev_rc = s0_rc
            for wi in range(1, len(stripe_world)):
                wpt = stripe_world[wi]
                if wpt.get("action") == "rotate":
                    continue
                w_rc = (
                    (h - 1) - (float(wpt["y"]) - oy) / res,
                    (float(wpt["x"]) - ox) / res,
                )
                jump_cells = math.hypot(w_rc[0] - prev_rc[0], w_rc[1] - prev_rc[1])
                if jump_cells <= 0.25:
                    prev_rc = w_rc
                    continue
                s_ph = (
                    "transit_stripe"
                    if (jump_cells > max(22.0, 1.85 * lane_step) or not _line_clear_on_mask(safe, prev_rc, w_rc))
                    else "stripe"
                )
                _emit_segment(prev_rc, w_rc, safe, s_ph, z["id"], wi)

        edge_count_all += len(edge_world) + sum(len(fl) for fl in floop_world)
        stripe_wps_all.extend(stripe_world)
        total_runs += int(sweep_info["num_runs"])
        total_turns += int(sweep_info["u_turns"])
        total_furniture_loops += len(floop_world)

        zone_plans.append({
            "zone_id": z["id"],
            "zone_name": z["name"],
            "polygon": z["polygon"],
            "edge_entry": edge_entry,
            "edge_waypoints": edge_world,
            "furniture_edge_waypoints": floop_world,
            "sweep_angle_deg": sweep_info["angle_deg"],
            "run_count": sweep_info["num_runs"],
            "turn_count": sweep_info["u_turns"],
            "leg_probe_count": len(leg_probes),
            "inside_corners": sum(1 for wp in edge_world + [w for fl in floop_world for w in fl] if wp.get("corner") == "inside"),
            "outside_corners": sum(1 for wp in edge_world + [w for fl in floop_world for w in fl] if wp.get("corner") == "outside"),
            "stripe_waypoints": stripe_world,
        })

    return {
        "waypoints": stripe_wps_all,
        "zone_plans": zone_plans,
        "segments": segments,
        "stats": {
            "waypoint_count": len(stripe_wps_all),
            "edge_waypoint_count": edge_count_all,
            "edge_entry_count": sum(1 for zp in zone_plans if zp["edge_entry"] is not None),
            "furniture_loop_count": total_furniture_loops,
            "total_runs": total_runs,
            "total_turns": total_turns,
            "leg_probe_runs": sum(zp.get("leg_probe_count", 0) for zp in zone_plans),
            "est_length_m": round(est_len, 2),
            "transit_length_m": round(transit_len, 2),
            "cleanable_area_m2": round(total_cleanable_cells * res * res, 2),
            "zone_count": len(zone_plans),
        },
    }
