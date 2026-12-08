#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Boustrophedon room/zone coverage path planner for Neato."""

from collections import deque
import math
import os

import numpy as np
from PIL import Image, ImageDraw

from map_cleaner import _dp_simplify_closed, _morph, _trace_boundary_polygons

NEATO_FRONT_X = 0.162
NEATO_HALF_W = 0.168
NEATO_CORNER_SWING_R = 0.233
NEATO_BRUSH_OFFSET_X = 0.105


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
    sr, sc = int(start_rc[0]), int(start_rc[1])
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
    if int(np.count_nonzero(visited)) >= 0.5 * int(np.count_nonzero(mask)):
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


def _order_zones_nearest(zones: list, start_xy: tuple) -> list:
    remaining = list(zones)
    ordered = []
    cur = (float(start_xy[0]), float(start_xy[1]))
    while remaining:
        best_idx = min(
            range(len(remaining)),
            key=lambda i: math.hypot(_poly_centroid(remaining[i]["polygon"])[0] - cur[0],
                                   _poly_centroid(remaining[i]["polygon"])[1] - cur[1]),
        )
        chosen = remaining.pop(best_idx)
        ordered.append(chosen)
        cur = _poly_centroid(chosen["polygon"])
    return ordered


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


def _dp_indices(pts: list, i0: int, i1: int, eps2: float, keep: set):
    if i1 <= i0 + 1:
        return
    ax, ay = pts[i0]
    bx, by = pts[i1]
    vx, vy = bx - ax, by - ay
    vlen2 = vx * vx + vy * vy
    best_i = -1
    best_d2 = -1.0
    for i in range(i0 + 1, i1):
        px, py = pts[i]
        if vlen2 < 1e-9:
            d2 = (px - ax) ** 2 + (py - ay) ** 2
        else:
            t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / vlen2))
            qx, qy = ax + t * vx, ay + t * vy
            d2 = (px - qx) ** 2 + (py - qy) ** 2
        if d2 > best_d2:
            best_d2 = d2
            best_i = i
    if best_i >= 0 and best_d2 > eps2:
        keep.add(best_i)
        _dp_indices(pts, i0, best_i, eps2, keep)
        _dp_indices(pts, best_i, i1, eps2, keep)


def _simplify_polyline(pts: list, epsilon_cells: float = 2.8, min_step_cells: float = 7.0) -> list:
    if len(pts) <= 3:
        return list(pts)
    keep = {0, len(pts) - 1}
    _dp_indices(pts, 0, len(pts) - 1, float(epsilon_cells) ** 2, keep)
    dp = [pts[i] for i in sorted(keep)]
    out = [dp[0]]
    for pt in dp[1:]:
        if math.hypot(pt[0] - out[-1][0], pt[1] - out[-1][1]) >= min_step_cells or pt == dp[-1]:
            out.append(pt)
    return out


def _corner_loop_to_mask_walk(corner_loop: list, mask: np.ndarray) -> list:
    """Map boundary pixel-corner vertices cleanly onto interior border pixels of mask."""
    h, w = mask.shape
    walk = []
    for cx, cy in corner_loop:
        adj = [
            (r, c)
            for r in (cy - 1, cy)
            for c in (cx - 1, cx)
            if 0 <= r < h and 0 <= c < w and mask[r, c]
        ]
        if not adj:
            rr = min(h - 1, max(0, int(round(cy))))
            cc = min(w - 1, max(0, int(round(cx))))
            pt = (rr, cc)
        else:
            rr = int(round(sum(p[0] for p in adj) / float(len(adj))))
            cc = int(round(sum(p[1] for p in adj) / float(len(adj))))
            pt = (rr, cc) if mask[rr, cc] else adj[0]
        if not walk or pt != walk[-1]:
            walk.append(pt)
    if len(walk) >= 2 and walk[0] == walk[-1]:
        walk.pop()
    return walk


def _extract_edge_loop(mask: np.ndarray, start_rc: tuple, stride_cells: int = 7) -> list:
    """Trace an ordered, world-CCW simplified perimeter contour of mask without cross-room jumps."""
    h, w = mask.shape
    polys = _trace_boundary_polygons(mask)
    if not polys:
        return []
    polys.sort(key=len, reverse=True)
    walk = _corner_loop_to_mask_walk(polys[0], mask)
    if len(walk) < 3:
        return walk

    # Enforce counter-clockwise (CCW) winding in world (x=+c, y=-r) coordinates
    n = len(walk)
    area2 = sum(
        walk[(i + 1) % n][1] * walk[i][0] - walk[i][1] * walk[(i + 1) % n][0]
        for i in range(n)
    )
    if area2 < 0:
        walk.reverse()

    sr, sc = int(round(start_rc[0])), int(round(start_rc[1]))
    best_i = min(range(len(walk)), key=lambda i: (walk[i][0] - sr) ** 2 + (walk[i][1] - sc) ** 2)
    walk = walk[best_i:] + walk[:best_i]

    simplified = _dp_simplify_closed(walk, eps=0.55)
    ring_pts = (
        list(simplified[:-1])
        if (len(simplified) >= 2 and math.hypot(simplified[0][0] - simplified[-1][0], simplified[0][1] - simplified[-1][1]) < 0.5)
        else list(simplified)
    )
    for _ in range(3):
        if len(ring_pts) <= 4:
            break
        changed = False
        idx = 0
        while idx < len(ring_pts) and len(ring_pts) > 4:
            m = len(ring_pts)
            a = ring_pts[(idx - 1) % m]
            b = ring_pts[idx]
            c = ring_pts[(idx + 1) % m]
            v1r, v1c = b[0] - a[0], b[1] - a[1]
            v2r, v2c = c[0] - b[0], c[1] - b[1]
            n1 = math.hypot(v1r, v1c)
            n2 = math.hypot(v2r, v2c)
            cos_a = ((v1r * v2r + v1c * v2c) / (n1 * n2)) if (n1 > 1e-6 and n2 > 1e-6) else 1.0
            if cos_a > 0.97:
                ring_pts.pop(idx)
                changed = True
                continue
            dab = min(n1, n2)
            if dab < 2.2:
                vx, vy = c[0] - a[0], c[1] - a[1]
                l2 = vx * vx + vy * vy
                t = 0.0 if l2 < 1e-9 else max(0.0, min(1.0, ((b[0] - a[0]) * vx + (b[1] - a[1]) * vy) / l2))
                perp_d = math.hypot(b[0] - (a[0] + t * vx), b[1] - (a[1] + t * vy))
                if perp_d <= 1.2 and _line_clear_on_mask(mask, a, c):
                    ring_pts.pop(idx)
                    changed = True
                    continue
            idx += 1
        if not changed:
            break

    filtered = list(ring_pts)
    if len(filtered) >= 3:
        if math.hypot(filtered[0][0] - filtered[-1][0], filtered[0][1] - filtered[-1][1]) >= 1.0:
            filtered.append(filtered[0])
        else:
            filtered[-1] = filtered[0]
        return filtered
    return simplified


def _offset_edge_loop_from_walls(
    loop_rc: list,
    wall_occ: np.ndarray,
    edge_safe: np.ndarray,
    z_mask: np.ndarray,
    shift_cells: float = 0.40,
) -> list:
    """Shift wall-adjacent perimeter vertices inward by fractional cells away from right-hand occupied walls."""
    if not loop_rc or len(loop_rc) < 4:
        return loop_rc
    closed = math.hypot(loop_rc[0][0] - loop_rc[-1][0], loop_rc[0][1] - loop_rc[-1][1]) < 1.5
    pts = list(loop_rc[:-1]) if closed else list(loop_rc)
    n = len(pts)
    if n < 3:
        return loop_rc

    h, w = wall_occ.shape
    seg_left_norm = []
    seg_has_wall = []
    for i in range(n):
        j = (i + 1) % n
        ar, ac = float(pts[i][0]), float(pts[i][1])
        br, bc = float(pts[j][0]), float(pts[j][1])
        L = math.hypot(br - ar, bc - ac)
        if L < 1e-6:
            seg_left_norm.append((0.0, 0.0))
            seg_has_wall.append(False)
            continue
        ur, uc = (br - ar) / L, (bc - ac) / L
        lnr, lnc = -uc, ur
        rnr, rnc = uc, -ur
        seg_left_norm.append((lnr, lnc))
        has_wall = False
        if closed or i < n - 1:
            for frac in (0.25, 0.50, 0.75):
                sr = ar + frac * (br - ar)
                sc = ac + frac * (bc - ac)
                for d in (3.2, 3.8, 4.3):
                    pr = int(round(sr + d * rnr))
                    pc = int(round(sc + d * rnc))
                    if 0 <= pr < h and 0 <= pc < w and wall_occ[pr, pc]:
                        has_wall = True
                        break
                if has_wall:
                    break
        seg_has_wall.append(has_wall)

    shifted_pts = []
    for i in range(n):
        cr, cc = float(pts[i][0]), float(pts[i][1])
        norms = []
        in_idx = (i - 1) % n
        if (closed or i > 0) and seg_has_wall[in_idx]:
            norms.append(seg_left_norm[in_idx])
        if (closed or i < n - 1) and seg_has_wall[i]:
            norms.append(seg_left_norm[i])
        if not norms:
            shifted_pts.append((cr, cc))
            continue
        if len(norms) == 1:
            dr = shift_cells * norms[0][0]
            dc = shift_cells * norms[0][1]
        else:
            n1r, n1c = norms[0]
            n2r, n2c = norms[1]
            br, bc = n1r + n2r, n1c + n2c
            blen = math.hypot(br, bc)
            if blen > 0.2:
                denom = max(0.65, (br * n1r + bc * n1c) / blen)
                scale = min(0.60, shift_cells / denom)
                dr = scale * (br / blen)
                dc = scale * (bc / blen)
            else:
                dr = shift_cells * n1r
                dc = shift_cells * n1c
        nr, nc = cr + dr, cc + dc
        ir, ic = int(round(nr)), int(round(nc))
        if 0 <= ir < h and 0 <= ic < w and edge_safe[ir, ic] and z_mask[ir, ic]:
            shifted_pts.append((nr, nc))
        else:
            shifted_pts.append((cr, cc))

    if closed and len(shifted_pts) >= 3:
        shifted_pts.append(shifted_pts[0])
    return shifted_pts


def _relax_tight_edge_corners(
    loop_rc: list,
    corner_safe: np.ndarray,
    edge_safe: np.ndarray,
    z_mask: np.ndarray,
    max_shift: int = 2,
) -> list:
    """Pull concave inside sharp corners slightly inward with shoulder anchors so straight walls stay parallel."""
    if not loop_rc or len(loop_rc) < 4:
        return loop_rc
    closed = math.hypot(loop_rc[0][0] - loop_rc[-1][0], loop_rc[0][1] - loop_rc[-1][1]) < 1.5
    pts = list(loop_rc[:-1]) if closed else list(loop_rc)
    if len(pts) < 3:
        return loop_rc
    h, w = corner_safe.shape
    n = len(pts)
    relaxed = []
    shifted = []
    for i in range(n):
        pr, pc = pts[(i - 1) % n]
        cr, cc = pts[i]
        nr_, nc_ = pts[(i + 1) % n]
        v1r, v1c = cr - pr, cc - pc
        v2r, v2c = nr_ - cr, nc_ - cc
        n1 = math.hypot(v1r, v1c)
        n2 = math.hypot(v2r, v2c)
        concave_sharp = False
        if n1 > 1e-6 and n2 > 1e-6:
            cos_a = (v1r * v2r + v1c * v2c) / (n1 * n2)
            cross = v1r * v2c - v1c * v2r
            concave_sharp = (cross > 0.0) and (cos_a <= 0.35)
        ir = min(h - 1, max(0, int(round(cr))))
        ic = min(w - 1, max(0, int(round(cc))))
        if concave_sharp and not corner_safe[ir, ic]:
            best = None
            best_d2 = 1e9
            for dr in range(-max_shift, max_shift + 1):
                for dc in range(-max_shift, max_shift + 1):
                    rr, cc2 = ir + dr, ic + dc
                    if 0 <= rr < h and 0 <= cc2 < w and corner_safe[rr, cc2] and edge_safe[rr, cc2] and z_mask[rr, cc2]:
                        d2 = dr * dr + dc * dc
                        if d2 < best_d2:
                            best_d2 = d2
                            best = (float(rr), float(cc2))
            if best is not None and math.hypot(best[0] - cr, best[1] - cc) >= 0.5:
                relaxed.append(best)
                shifted.append(True)
            else:
                relaxed.append((float(cr), float(cc)))
                shifted.append(False)
        else:
            relaxed.append((float(cr), float(cc)))
            shifted.append(False)

    out = []
    def _append_pt(p):
        if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) >= 0.5:
            out.append((float(p[0]), float(p[1])))

    seg_count = n if closed else (n - 1)
    for i in range(seg_count):
        j = (i + 1) % n
        _append_pt(relaxed[i])
        ar, ac = float(pts[i][0]), float(pts[i][1])
        br, bc = float(pts[j][0]), float(pts[j][1])
        L = math.hypot(br - ar, bc - ac)
        if L >= 10.0 and (shifted[i] or shifted[j]):
            sh_cells = min(6.0, 0.30 * L)
            ur, uc = (br - ar) / L, (bc - ac) / L
            if shifted[i]:
                pr_post = ar + sh_cells * ur
                pc_post = ac + sh_cells * uc
                rr_p = min(h - 1, max(0, int(round(pr_post))))
                cc_p = min(w - 1, max(0, int(round(pc_post))))
                if edge_safe[rr_p, cc_p] and z_mask[rr_p, cc_p]:
                    _append_pt((pr_post, pc_post))
            if shifted[j]:
                pr_pre = br - sh_cells * ur
                pc_pre = bc - sh_cells * uc
                rr_q = min(h - 1, max(0, int(round(pr_pre))))
                cc_q = min(w - 1, max(0, int(round(pc_pre))))
                if edge_safe[rr_q, cc_q] and z_mask[rr_q, cc_q]:
                    _append_pt((pr_pre, pc_pre))
    if not closed:
        _append_pt(relaxed[-1])
    elif len(out) >= 3:
        if math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) >= 0.5:
            out.append(out[0])
        else:
            out[-1] = out[0]
    return out


def _find_edge_entry(
    edge_loop: list,
    wall_occ: np.ndarray,
    ref_xy: tuple,
    res: float,
    ox: float,
    oy: float,
    h: int,
    w: int,
    z_mask: np.ndarray = None,
):
    """Pick a wall-adjacent entry pose (x, y, yaw, perimeter_m) with an occupied wall on the right."""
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

    clear_best = None
    clear_dist = 1e9
    inside_best = None
    inside_dist = 1e9
    any_best = None
    any_dist = 1e9
    n = len(world_pts)
    for i in range(n - 1):
        ax, ay = world_pts[i]
        bx, by = world_pts[i + 1]
        seg = math.hypot(bx - ax, by - ay)
        if seg < 0.25:
            continue
        tx, ty = (bx - ax) / seg, (by - ay) / seg
        mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)
        for sign in (1.0, -1.0):
            ftx, fty = sign * tx, sign * ty
            rx, ry = fty, -ftx
            wall_hits = 0
            for d_m in (0.18, 0.23, 0.28, 0.34):
                px = mx + rx * d_m
                py = my + ry * d_m
                pc = int(round((px - ox) / res))
                pr = h - 1 - int(round((py - oy) / res))
                if 0 <= pr < h and 0 <= pc < w and wall_occ[pr, pc]:
                    wall_hits += 1
            if wall_hits >= 1:
                left_hits = 0
                for d_m in (0.22, 0.30):
                    px = mx - rx * d_m
                    py = my - ry * d_m
                    pc = int(round((px - ox) / res))
                    pr = h - 1 - int(round((py - oy) / res))
                    if 0 <= pr < h and 0 <= pc < w and wall_occ[pr, pc]:
                        left_hits += 1
                fwd_inside = True
                if z_mask is not None:
                    fx = mx + 0.55 * ftx
                    fy = my + 0.55 * fty
                    fc = int(round((fx - ox) / res))
                    fr = h - 1 - int(round((fy - oy) / res))
                    fwd_inside = 0 <= fr < h and 0 <= fc < w and bool(z_mask[fr, fc])
                d_ref = math.hypot(mx - ref_xy[0], my - ref_xy[1])
                cand = {
                    "x": round(mx, 3),
                    "y": round(my, 3),
                    "yaw": round(math.atan2(fty, ftx), 3),
                    "perimeter_m": round(perim, 2),
                }
                if d_ref < any_dist:
                    any_dist = d_ref
                    any_best = cand
                if fwd_inside and d_ref < inside_dist:
                    inside_dist = d_ref
                    inside_best = cand
                if fwd_inside and left_hits == 0 and d_ref < clear_dist:
                    clear_dist = d_ref
                    clear_best = cand
                break
    return clear_best if clear_best is not None else (inside_best if inside_best is not None else any_best)


def _room_orthogonal_angles(
    poly: list,
    res: float,
    ox: float,
    oy: float,
    h: int,
) -> list:
    """Return the two orthogonal wall-aligned sweep angles [base, base + pi/2] in [0, pi)."""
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


def _line_clear_on_mask(mask: np.ndarray, p0: tuple, p1: tuple) -> bool:
    """Check whether the straight segment from p0 to p1 in (r, c) stays inside mask."""
    h, w = mask.shape
    r0, c0 = float(p0[0]), float(p0[1])
    r1, c1 = float(p1[0]), float(p1[1])
    dist = math.hypot(r1 - r0, c1 - c0)
    steps = max(2, int(math.ceil(dist * 2.0)))
    for k in range(steps + 1):
        t = k / float(steps)
        rr = int(round(r0 + t * (r1 - r0)))
        cc = int(round(c0 + t * (c1 - c0)))
        if not (0 <= rr < h and 0 <= cc < w and mask[rr, cc]):
            return False
    return True


def _nearest_true_rc(mask: np.ndarray, rc: tuple) -> tuple:
    r, c = int(round(rc[0])), int(round(rc[1]))
    h, w = mask.shape
    if 0 <= r < h and 0 <= c < w and mask[r, c]:
        return (r, c)
    rows, cols = np.where(mask)
    if len(rows) == 0:
        return None
    idx = int(np.argmin((rows - r) ** 2 + (cols - c) ** 2))
    return (int(rows[idx]), int(cols[idx]))


def _route_on_mask(mask: np.ndarray, start_rc: tuple, goal_rc: tuple) -> list:
    """Find a collision-free string-pulled polyline in mask connecting start_rc to goal_rc."""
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
        q = deque([s])
        parent = {s: None}
        found = False
        while q:
            cr, cc = q.popleft()
            if (cr, cc) == g:
                found = True
                break
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and (nr, nc) not in parent:
                        parent[(nr, nc)] = (cr, cc)
                        q.append((nr, nc))
        if not found:
            return [(float(start_rc[0]), float(start_rc[1])), (float(goal_rc[0]), float(goal_rc[1]))]
        raw = []
        cur = g
        while cur is not None:
            raw.append(cur)
            cur = parent[cur]
        raw.reverse()

    # Greedy line-of-sight string pulling
    pulled = [raw[0]]
    i = 0
    while i < len(raw) - 1:
        best_j = i + 1
        for j in range(len(raw) - 1, i + 1, -1):
            if _line_clear_on_mask(mask, raw[i], raw[j]):
                best_j = j
                break
        pulled.append(raw[best_j])
        i = best_j

    out = [(float(start_rc[0]), float(start_rc[1]))]
    for p in pulled:
        fp = (float(p[0]), float(p[1]))
        if math.hypot(fp[0] - out[-1][0], fp[1] - out[-1][1]) > 0.25:
            out.append(fp)
    fg = (float(goal_rc[0]), float(goal_rc[1]))
    if math.hypot(fg[0] - out[-1][0], fg[1] - out[-1][1]) > 0.25:
        out.append(fg)
    return out


def _extract_furniture_loops(
    edge_cleanable: np.ndarray,
    z_mask: np.ndarray,
    ox: float,
    oy: float,
    res: float,
    h: int,
    stride_cells: int = 6,
    min_area_m2: float = 0.20,
) -> list:
    """Extract clockwise perimeter edging loops around large interior furniture obstacles."""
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
        # Map hole boundary corners to the adjacent walkable edge_cleanable pixels around the obstacle
        walk = []
        for cx, cy in polys[0]:
            adj = [
                (rr, cc)
                for rr in (cy - 1, cy)
                for cc in (cx - 1, cx)
                if 0 <= rr < hh and 0 <= cc < ww and edge_cleanable[rr, cc]
            ]
            if not adj:
                continue
            rr = int(round(sum(p[0] for p in adj) / float(len(adj))))
            cc = int(round(sum(p[1] for p in adj) / float(len(adj))))
            pt = (rr, cc) if edge_cleanable[rr, cc] else adj[0]
            if not walk or pt != walk[-1]:
                walk.append(pt)
        if len(walk) >= 2 and walk[0] == walk[-1]:
            walk.pop()

        if len(walk) < 4:
            continue
        simp = _dp_simplify_closed(walk, eps=0.45)
        if len(simp) < 3:
            continue

        wpts = [(ox + c * res, oy + (h - 1 - r) * res) for r, c in simp]
        area2 = sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(wpts, wpts[1:] + wpts[:1]))
        if area2 > 0.0:
            simp.reverse()
        if math.hypot(simp[0][0] - simp[-1][0], simp[0][1] - simp[-1][1]) >= 1.5:
            simp.append(simp[0])
        loops.append([(float(r), float(c)) for r, c in simp])
    return loops


def _plan_stripes_for_angle(
    cleanable: np.ndarray,
    safe_nav: np.ndarray,
    theta: float,
    lane_step: int,
    start_rc: tuple,
    leg_blocked: np.ndarray = None,
) -> dict:
    """Boustrophedon cellular decomposition & obstacle-free stripe routing at wall-aligned theta."""
    rows, cols = np.where(cleanable)
    if len(rows) == 0:
        return {"pts": [], "num_runs": 0, "u_turns": 0, "num_cells": 0, "total_len": 0.0, "jump_len": 0.0, "covered_cells": 0, "angle_deg": 0.0}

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
    inset = min(1.5, 0.35 * float(lane_step))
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
    for min_cells in (4, 3):
        lane_runs_by_idx = []
        covered_cells = 0
        run_len_sum = 0.0
        for v0 in v_vals:
            cs = np.rint(u_samples * ux + v0 * vx).astype(int)
            rs = np.rint(u_samples * uy + v0 * vy).astype(int)
            in_bounds = (rs >= 0) & (rs < h) & (cs >= 0) & (cs < w)
            line = np.zeros(len(u_samples), dtype=bool)
            line[in_bounds] = cleanable[rs[in_bounds], cs[in_bounds]]
            cur_lane = []
            for a, b in _extract_runs(line, min_cells=min_cells):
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
                    if (b - a) >= 4 and _adj_leg(int(rs[b]), int(cs[b])):
                        b -= 1
                p0 = (float(rs[a]), float(cs[a]))
                p1 = (float(rs[b]), float(cs[b]))
                rlen = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                if rlen < 0.5:
                    continue
                cur_lane.append({"u_a": float(u_samples[a]), "u_b": float(u_samples[b]), "p0": p0, "p1": p1, "rlen": rlen, "cells": (b - a + 1)})
                covered_cells += (b - a + 1)
                run_len_sum += rlen
            lane_runs_by_idx.append(cur_lane)
        num_runs = sum(len(ln) for ln in lane_runs_by_idx)
        if num_runs > 0:
            break

    if num_runs == 0:
        return {"pts": [], "num_runs": 0, "u_turns": 0, "num_cells": 0, "total_len": 0.0, "jump_len": 0.0, "covered_cells": 0, "angle_deg": 0.0}

    # Prune fragmented outermost wall-skim lanes already covered by the perimeter pass
    if len(lane_runs_by_idx) >= 3:
        max_single_lane_len = max((sum(r["rlen"] for r in ln) for ln in lane_runs_by_idx if ln), default=0.0)
        for edge_idx in (0, len(lane_runs_by_idx) - 1):
            ln = lane_runs_by_idx[edge_idx]
            if len(ln) >= 2 and sum(r["rlen"] for r in ln) < 0.75 * max_single_lane_len:
                lane_runs_by_idx[edge_idx] = []
        lane_runs_by_idx = [ln for ln in lane_runs_by_idx if ln]
        num_runs = sum(len(ln) for ln in lane_runs_by_idx)
        covered_cells = sum(r["cells"] for ln in lane_runs_by_idx for r in ln)
        run_len_sum = sum(r["rlen"] for ln in lane_runs_by_idx for r in ln)
        if num_runs == 0:
            return {"pts": [], "num_runs": 0, "u_turns": 0, "num_cells": 0, "total_len": 0.0, "jump_len": 0.0, "covered_cells": 0, "angle_deg": 0.0}

    # Cellular decomposition: group 1-to-1 overlapping runs across adjacent lanes without obstacle splits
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

    # Order sub-cells greedily from start_rc using alternating boustrophedon passes
    remaining = list(done_cells)
    cur_rc = (float(start_rc[0]), float(start_rc[1]))
    raw_seq = []
    while remaining:
        best_choice = None
        best_d = 1e12
        for ci, cell in enumerate(remaining):
            for top_down in (False, True):
                seq = list(reversed(cell)) if top_down else cell
                for init_rev in (False, True):
                    first = seq[0]
                    entry_pt = first["p1"] if init_rev else first["p0"]
                    d = math.hypot(entry_pt[0] - cur_rc[0], entry_pt[1] - cur_rc[1])
                    if not _line_clear_on_mask(safe_nav, cur_rc, entry_pt):
                        d += 15.0
                    if d < best_d:
                        best_d = d
                        best_choice = (ci, seq, init_rev)
        ci, seq, cur_rev = best_choice
        remaining.pop(ci)
        for run in seq:
            a_pt, b_pt = (run["p1"], run["p0"]) if cur_rev else (run["p0"], run["p1"])
            raw_seq.append(a_pt)
            raw_seq.append(b_pt)
            cur_rc = b_pt
            cur_rev = not cur_rev

    # Route transitions cleanly on safe_nav so zero segments bisect walls or furniture
    pts = [raw_seq[0]]
    for nxt in raw_seq[1:]:
        prev = pts[-1]
        if math.hypot(nxt[0] - prev[0], nxt[1] - prev[1]) <= 0.25:
            continue
        if _line_clear_on_mask(safe_nav, prev, nxt):
            pts.append(nxt)
        else:
            detour = _route_on_mask(safe_nav, prev, nxt)
            for dp in detour[1:]:
                if math.hypot(dp[0] - pts[-1][0], dp[1] - pts[-1][1]) > 0.25:
                    pts.append(dp)

    total_len = sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))
    jump_len = max(0.0, total_len - run_len_sum)
    u_turns = max(0, num_runs - 1)
    world_ang = round(math.degrees(math.atan2(-uy, ux)) % 180.0, 1)
    return {
        "pts": pts,
        "num_runs": num_runs,
        "u_turns": u_turns,
        "num_cells": len(done_cells),
        "total_len": total_len,
        "jump_len": jump_len,
        "covered_cells": covered_cells,
        "angle_deg": world_ang,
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
    """Evaluate the two wall-aligned orthogonal directions and choose the one with fewest U-turns."""
    angles = _room_orthogonal_angles(poly, res, ox, oy, h)
    cands = [_plan_stripes_for_angle(cleanable, safe_nav, th, lane_step, start_rc, leg_blocked=leg_blocked) for th in angles]
    cands = [c for c in cands if c["pts"]]
    if not cands:
        return {"pts": [], "num_runs": 0, "u_turns": 0, "num_cells": 0, "total_len": 0.0, "jump_len": 0.0, "covered_cells": 0, "angle_deg": 0.0}
    max_cov = max(c["covered_cells"] for c in cands)
    viable = [c for c in cands if c["covered_cells"] >= 0.85 * max_cov]
    return min(viable, key=lambda c: (c["u_turns"], c["num_cells"], round(c["jump_len"] + 0.10 * c["total_len"], 2)))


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
) -> dict:
    """Compute perimeter + boustrophedon coverage waypoints avoiding walls, Keep-Outs, and legs."""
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

    res = float(meta["resolution"])
    ox, oy = float(meta["origin"][0]), float(meta["origin"][1])

    with Image.open(map_pgm) as im:
        arr = np.array(im.convert("L"))
    h, w = arr.shape
    free = arr >= 230
    wall_occ = arr < 100

    disp_path = display_pgm or os.path.join(os.path.dirname(map_pgm), "map_display.pgm")
    legs_occ = np.zeros_like(free, dtype=bool)
    if disp_path and os.path.exists(disp_path):
        with Image.open(disp_path) as dim:
            darr = np.array(dim.convert("L"))
        if darr.shape == arr.shape:
            legs_occ = free & (darr < 50)

    if os.path.exists(keepout_pgm):
        with Image.open(keepout_pgm) as kim:
            ko = np.array(kim.convert("L"))
        if ko.shape == arr.shape:
            free = free & (ko >= 230)

    clearance_cells = max(1, int(round(wall_clearance_m / res)))
    edge_cells = max(1.0, float(edge_clearance_m) / res)
    leg_cells = max(1.0, float(leg_clearance_m) / res)
    start_rc = (
        h - 1 - int(round((float(start_xy[1]) - oy) / res)),
        int(round((float(start_xy[0]) - ox) / res)),
    )
    safe_walls = _keep_reachable_component(_disk_erosion(free, clearance_cells), start_rc)
    edge_safe_walls = _keep_reachable_component(_disk_erosion(free, edge_cells), start_rc)
    leg_blocked = _disk_dilation(legs_occ, leg_cells) if np.any(legs_occ) else np.zeros_like(free, dtype=bool)
    safe = _keep_reachable_component(safe_walls & (~leg_blocked), start_rc)
    edge_safe = _keep_reachable_component(edge_safe_walls & (~leg_blocked), start_rc)
    corner_safe = _keep_reachable_component(_disk_erosion(free, 4.5) & (~leg_blocked), start_rc)
    lane_step = max(4, int(round(lane_spacing_m / res)))
    edge_stride = max(4, int(round(0.35 / res)))
    max_seg_cells = max(4, int(round(1.6 / res)))

    raw_points = []
    zone_raw_map = []
    total_cleanable_cells = 0
    cur_xy = (float(start_xy[0]), float(start_xy[1]))

    for z in _order_zones_nearest(selected_zones, start_xy):
        z_mask = _rasterize_polygon(z["polygon"], w, h, res, ox, oy)
        cleanable = safe & z_mask
        edge_cleanable = edge_safe & z_mask
        cells = int(np.count_nonzero(cleanable | edge_cleanable))
        if cells == 0:
            continue
        total_cleanable_cells += cells

        edge_loop = []
        edge_entry = None
        zone_edge_pts = []
        furniture_loops = []
        if perimeter_pass and np.any(edge_cleanable):
            ref_r = h - 1 - int(round((cur_xy[1] - oy) / res))
            ref_c = int(round((cur_xy[0] - ox) / res))
            edge_loop = _extract_edge_loop(edge_cleanable, (ref_r, ref_c), stride_cells=edge_stride)
            edge_loop = _offset_edge_loop_from_walls(edge_loop, wall_occ, edge_safe, z_mask, shift_cells=0.40)
            edge_loop = _relax_tight_edge_corners(edge_loop, corner_safe, edge_safe, z_mask)
            edge_entry = _find_edge_entry(edge_loop, wall_occ, cur_xy, res, ox, oy, h, w, z_mask=z_mask)
            for pr, pc in edge_loop:
                zone_edge_pts.append((float(pr), float(pc), z["id"], z["name"], "edge"))
            raw_floops = _extract_furniture_loops(edge_safe_walls & z_mask, z_mask, ox, oy, res, h, stride_cells=6, min_area_m2=0.18)
            if not raw_floops:
                raw_floops = _extract_furniture_loops(safe_walls & z_mask, z_mask, ox, oy, res, h, stride_cells=6, min_area_m2=0.18)
            if not raw_floops:
                raw_floops = _extract_furniture_loops(edge_safe_walls & z_mask, z_mask, ox, oy, res, h, stride_cells=6, min_area_m2=0.18)
            for fl in raw_floops:
                fl = _offset_edge_loop_from_walls(fl, wall_occ, edge_safe, z_mask, shift_cells=0.35)
                best_k = min(range(max(1, len(fl) - 1)), key=lambda i: (fl[i][0] - ref_r) ** 2 + (fl[i][1] - ref_c) ** 2)
                if len(fl) > 2 and math.hypot(fl[0][0] - fl[-1][0], fl[0][1] - fl[-1][1]) < 1.5:
                    ring_open = fl[:-1]
                    rot = ring_open[best_k:] + ring_open[:best_k] + [ring_open[best_k]]
                else:
                    rot = fl
                clean_fl = []
                for rr, cc in rot:
                    iri = min(h - 1, max(0, int(round(rr))))
                    ici = min(w - 1, max(0, int(round(cc))))
                    if leg_blocked[iri, ici]:
                        snap = _nearest_true_rc(edge_safe, (rr, cc))
                        if snap is not None:
                            rr, cc = float(snap[0]), float(snap[1])
                    clean_fl.append((rr, cc, z["id"], z["name"], "edge"))
                furniture_loops.append(clean_fl)

        zone_stripe_pts = []
        sweep_info = {"angle_deg": 0.0, "num_runs": 0, "u_turns": 0}
        if np.any(cleanable):
            cur_rc = (
                h - 1 - int(round((cur_xy[1] - oy) / res)),
                int(round((cur_xy[0] - ox) / res)),
            )
            chosen = _choose_min_turn_stripes(cleanable, safe, z["polygon"], lane_step, cur_rc, res, ox, oy, h, leg_blocked=leg_blocked)
            for rr, cc in chosen["pts"]:
                zone_stripe_pts.append((rr, cc, z["id"], z["name"], "stripe"))
            sweep_info = {
                "angle_deg": chosen["angle_deg"],
                "num_runs": chosen["num_runs"],
                "u_turns": chosen["u_turns"],
            }

        for pt in zone_edge_pts + [p for fl in furniture_loops for p in fl] + zone_stripe_pts:
            if (
                not raw_points
                or pt[4] != raw_points[-1][4]
                or abs(pt[0] - raw_points[-1][0]) > 0.2
                or abs(pt[1] - raw_points[-1][1]) > 0.2
            ):
                raw_points.append(pt)
        if zone_stripe_pts:
            cur_xy = (ox + zone_stripe_pts[-1][1] * res, oy + (h - 1 - zone_stripe_pts[-1][0]) * res)
        elif edge_entry:
            cur_xy = (edge_entry["x"], edge_entry["y"])
        zone_raw_map.append((z, edge_entry, zone_edge_pts, furniture_loops, zone_stripe_pts, sweep_info))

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

    preview_wps = _to_world_wps(raw_points)
    edge_count = sum(1 for wp in preview_wps if wp["phase"] == "edge")
    stripe_wps = [wp for wp in preview_wps if wp["phase"] == "stripe"]

    zone_plans = []
    total_runs = 0
    total_turns = 0
    total_furniture_loops = 0
    segments = []
    est_len = 0.0
    prev_rc = None

    def _emit_routed_chain(pts_rc: list, nav_mask: np.ndarray, phase: str):
        nonlocal est_len, prev_rc
        for rr, cc in pts_rc:
            cur = (float(rr), float(cc))
            if prev_rc is not None and math.hypot(cur[0] - prev_rc[0], cur[1] - prev_rc[1]) > 0.25:
                if _line_clear_on_mask(nav_mask, prev_rc, cur):
                    chain = [prev_rc, cur]
                else:
                    chain = _route_on_mask(nav_mask, prev_rc, cur)
                for a_rc, b_rc in zip(chain[:-1], chain[1:]):
                    x1 = round(ox + a_rc[1] * res, 3)
                    y1 = round(oy + (h - 1 - a_rc[0]) * res, 3)
                    x2 = round(ox + b_rc[1] * res, 3)
                    y2 = round(oy + (h - 1 - b_rc[0]) * res, 3)
                    seg_len = math.hypot(x2 - x1, y2 - y1)
                    if seg_len > 0.01:
                        segments.append([[x1, y1], [x2, y2], phase])
                        est_len += seg_len
            prev_rc = cur

    for z, edge_entry, z_edge, floops, z_stripes, s_info in zone_raw_map:
        total_runs += int(s_info["num_runs"])
        total_turns += int(s_info["u_turns"])
        total_furniture_loops += len(floops)

        if z_edge:
            ed_rc = [(p[0], p[1]) for p in z_edge]
            if prev_rc is not None and ed_rc:
                tchain = _route_on_mask(edge_safe, prev_rc, ed_rc[0])
                _emit_routed_chain(tchain[1:], edge_safe, "transit")
            _emit_routed_chain(ed_rc, edge_safe, "edge")
        for fl in floops:
            fl_rc = [(p[0], p[1]) for p in fl]
            if prev_rc is not None and fl_rc:
                tchain = _route_on_mask(edge_safe, prev_rc, fl_rc[0])
                _emit_routed_chain(tchain[1:], edge_safe, "transit")
            _emit_routed_chain(fl_rc, edge_safe, "edge")
        if z_stripes:
            st_rc = [(p[0], p[1]) for p in z_stripes]
            if prev_rc is not None:
                tchain = _route_on_mask(edge_safe, prev_rc, st_rc[0])
                _emit_routed_chain(tchain[1:], edge_safe, "transit")
            _emit_routed_chain(st_rc, safe, "stripe")

        zone_plans.append({
            "zone_id": z["id"],
            "zone_name": z["name"],
            "polygon": z["polygon"],
            "edge_entry": edge_entry,
            "edge_waypoints": _to_world_wps(z_edge),
            "furniture_edge_waypoints": [_to_world_wps(fl) for fl in floops],
            "sweep_angle_deg": s_info["angle_deg"],
            "run_count": s_info["num_runs"],
            "turn_count": s_info["u_turns"],
            "stripe_waypoints": _to_world_wps(z_stripes),
        })

    return {
        "waypoints": stripe_wps,
        "zone_plans": zone_plans,
        "segments": segments,
        "stats": {
            "waypoint_count": len(stripe_wps),
            "edge_waypoint_count": edge_count,
            "edge_entry_count": sum(1 for zp in zone_plans if zp["edge_entry"] is not None),
            "furniture_loop_count": total_furniture_loops,
            "total_runs": total_runs,
            "total_turns": total_turns,
            "est_length_m": round(est_len, 2),
            "cleanable_area_m2": round(total_cleanable_cells * res * res, 2),
            "zone_count": len(zone_plans),
        },
    }
