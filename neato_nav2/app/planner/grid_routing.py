# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Grid morphology, Dijkstra/A* routing, D-shape clearance, and live obstacle solidification."""

from collections import deque
import heapq
import math

import numpy as np
from PIL import Image, ImageDraw

NEATO_FRONT_X = 0.1525
NEATO_HALF_W = 0.1680
NEATO_REAR_R = 0.1836
NEATO_CORNER_SWING_R = 0.2269
NEATO_BRUSH_OFFSET_X = 0.105

_RT2 = math.sqrt(2.0)
_NBRS_8 = (
    (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
    (-1, -1, _RT2), (-1, 1, _RT2), (1, -1, _RT2), (1, 1, _RT2),
)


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
    """Erode a boolean 2D grid by a separable Chebyshev square (preserves crisp 90-deg corners)."""
    r = int(radius_cells)
    if r <= 0:
        return mask.copy()
    h, w = mask.shape
    pad_v = np.pad(mask, ((r, r), (0, 0)), mode="constant", constant_values=False)
    vert = np.ones((h, w), dtype=bool)
    for dy in range(-r, r + 1):
        vert &= pad_v[r + dy : r + dy + h, :]
    pad_h = np.pad(vert, ((0, 0), (r, r)), mode="constant", constant_values=False)
    out = np.ones((h, w), dtype=bool)
    for dx in range(-r, r + 1):
        out &= pad_h[:, r + dx : r + dx + w]
    return out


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


def _bfs_4conn_mask(mask: np.ndarray, visited: np.ndarray, seed_r: int, seed_c: int):
    h, w = mask.shape
    q = deque([(seed_r, seed_c)])
    visited[seed_r, seed_c] = True
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and not visited[nr, nc]:
                visited[nr, nc] = True
                q.append((nr, nc))


def _keep_reachable_component(mask: np.ndarray, start_rc: tuple) -> np.ndarray:
    """Keep only the main 4-connected component reachable from start_rc, dropping isolated pockets."""
    rows, cols = np.where(mask)
    if len(rows) == 0:
        return mask.copy()
    sr, sc = int(round(start_rc[0])), int(round(start_rc[1]))
    best_i = int(np.argmin((rows - sr) ** 2 + (cols - sc) ** 2))
    visited = np.zeros_like(mask, dtype=bool)
    _bfs_4conn_mask(mask, visited, int(rows[best_i]), int(cols[best_i]))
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
    r0, c0, r1, c1 = float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])
    steps = max(2, int(math.ceil(math.hypot(r1 - r0, c1 - c0) * 2.5)))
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


def _can_step_8(mask: np.ndarray, cr: int, cc: int, dr: int, dc: int) -> bool:
    if dr == 0 or dc == 0:
        return True
    return bool(mask[cr + dr, cc] and mask[cr, cc + dc])


def _dijkstra_relax(mask: np.ndarray, dist: np.ndarray, pq: list, cr: int, cc: int, d: float, box: tuple):
    r_lo, r_hi, c_lo, c_hi = box
    for dr, dc, cost in _NBRS_8:
        nr, nc = cr + dr, cc + dc
        if r_lo <= nr <= r_hi and c_lo <= nc <= c_hi and mask[nr, nc] and _can_step_8(mask, cr, cc, dr, dc):
            nd = d + cost
            if nd < dist[nr, nc] - 1e-9:
                dist[nr, nc] = nd
                heapq.heappush(pq, (nd, nr, nc))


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
    box = (min(r_lo, s[0]), max(r_hi, s[0]), min(c_lo, s[1]), max(c_hi, s[1]))
    rem_targets = set(targets) if targets else None
    dist[s] = 0.0
    pq = [(0.0, s[0], s[1])]
    while pq:
        d, cr, cc = heapq.heappop(pq)
        if d > dist[cr, cc] + 1e-9:
            continue
        if rem_targets is not None:
            rem_targets.discard((cr, cc))
            if not rem_targets:
                break
        _dijkstra_relax(mask, dist, pq, cr, cc, d, box)
    return dist


def _obs_relax(dist: np.ndarray, pq: list, cr: int, cc: int, d: float, box: tuple):
    r_lo, r_hi, c_lo, c_hi = box
    for dr, dc, cost in _NBRS_8:
        nr, nc = cr + dr, cc + dc
        if r_lo <= nr <= r_hi and c_lo <= nc <= c_hi:
            nd = d + cost
            if nd < dist[nr, nc] - 1e-9:
                dist[nr, nc] = nd
                heapq.heappush(pq, (nd, nr, nc))


def _distance_from_obstacles(obs_mask: np.ndarray, bound_box: tuple = None, max_dist: float = 12.0) -> np.ndarray:
    """Exact 8-connected Euclidean distance transform (in cells) from occupied obstacle pixels within ROI."""
    h, w = obs_mask.shape
    dist = np.full((h, w), 999.0, dtype=np.float64)
    box = bound_box if bound_box is not None else (0, h - 1, 0, w - 1)
    r_lo, r_hi, c_lo, c_hi = box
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
    while pq:
        d, cr, cc = heapq.heappop(pq)
        if d > dist[cr, cc] + 1e-9 or d >= max_dist:
            continue
        _obs_relax(dist, pq, cr, cc, d, box)
    return dist


def _astar_relax(mask: np.ndarray, g_score: dict, parent: dict, pq: list, cr: int, cc: int, gd: float, g: tuple):
    h, w = mask.shape
    for dr, dc, cost in _NBRS_8:
        nr, nc = cr + dr, cc + dc
        if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and _can_step_8(mask, cr, cc, dr, dc):
            ng = gd + cost
            if ng < g_score.get((nr, nc), 1e18) - 1e-9:
                g_score[(nr, nc)] = ng
                parent[(nr, nc)] = (cr, cc)
                heapq.heappush(pq, (ng + math.hypot(g[0] - nr, g[1] - nc), ng, nr, nc))


def _astar_grid_path(mask: np.ndarray, s: tuple, g: tuple):
    g_score = {s: 0.0}
    parent = {s: None}
    pq = [(math.hypot(g[0] - s[0], g[1] - s[1]), 0.0, s[0], s[1])]
    while pq:
        _, gd, cr, cc = heapq.heappop(pq)
        if (cr, cc) == g:
            raw, cur = [], g
            while cur is not None:
                raw.append(cur)
                cur = parent[cur]
            raw.reverse()
            return raw
        if gd > g_score.get((cr, cc), 1e18) + 1e-9:
            continue
        _astar_relax(mask, g_score, parent, pq, cr, cc, gd, g)
    return None


def _string_pull(mask: np.ndarray, path: list) -> list:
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


def _route_on_mask(mask: np.ndarray, start_rc: tuple, goal_rc: tuple) -> list:
    """Find a shortest Euclidean A* string-pulled polyline in mask connecting start_rc to goal_rc."""
    fs = (float(start_rc[0]), float(start_rc[1]))
    fg = (float(goal_rc[0]), float(goal_rc[1]))
    if _line_clear_on_mask(mask, start_rc, goal_rc):
        return [fs, fg]
    s, g = _nearest_true_rc(mask, start_rc), _nearest_true_rc(mask, goal_rc)
    if s is None or g is None:
        return []
    if s == g:
        return [fs, (float(s[0]), float(s[1])), fg]
    raw = [s, g] if _line_clear_on_mask(mask, s, g) else _astar_grid_path(mask, s, g)
    if not raw:
        return []
    pulled = _string_pull(mask, raw)
    if len(pulled) >= 3:
        pulled = list(reversed(_string_pull(mask, list(reversed(pulled)))))
    out = [fs]
    for p in pulled + [fg]:
        fp = (float(p[0]), float(p[1]))
        if math.hypot(fp[0] - out[-1][0], fp[1] - out[-1][1]) > 0.25:
            out.append(fp)
    return out


def _dilate8(mask: np.ndarray, steps: int = 2) -> np.ndarray:
    cur = mask.copy()
    for _ in range(steps):
        p = np.pad(cur, 1, constant_values=False)
        cur = (
            p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
            | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:] | cur
        )
    return cur


def _erode8(mask: np.ndarray, steps: int = 2) -> np.ndarray:
    cur = mask.copy()
    for _ in range(steps):
        p = np.pad(cur, 1, constant_values=False)
        cur = (
            p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
            & p[:-2, :-2] & p[:-2, 2:] & p[2:, :-2] & p[2:, 2:] & cur
        )
    return cur


def _seed_border_bg(vis: np.ndarray) -> deque:
    h, w = vis.shape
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
    return q


def _flood_bg_from_border(vis: np.ndarray):
    h, w = vis.shape
    q = _seed_border_bg(vis)
    while q:
        cr, cc = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < h and 0 <= nc < w and not vis[nr, nc]:
                vis[nr, nc] = True
                q.append((nr, nc))


def _collect_4conn_unvisited(vis: np.ndarray, r0: int, c0: int) -> list:
    h, w = vis.shape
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
    return comp


def _solidify_live_obstacles(obs_mask: np.ndarray, max_hole_cells: int = 700) -> np.ndarray:
    """Close small LIDAR ray gaps (<=4 cells) and fill enclosed hollow furniture interiors."""
    if not np.any(obs_mask):
        return obs_mask
    shell = _dilate8(obs_mask, steps=2)
    filled = shell.copy()
    vis = shell.copy()
    _flood_bg_from_border(vis)
    fy_list, fx_list = np.where(~vis)
    for r0, c0 in zip(fy_list.tolist(), fx_list.tolist()):
        if vis[r0, c0]:
            continue
        comp = _collect_4conn_unvisited(vis, r0, c0)
        if len(comp) <= max_hole_cells:
            for cr, cc in comp:
                filled[cr, cc] = True
    return obs_mask | _erode8(filled, steps=2)


def _sample_obs_dist_m(obs_dist_m: np.ndarray, res: float, ox: float, oy: float, h: int, w: int, wx: float, wy: float) -> float:
    """Bilinear lookup of distance-to-obstacle (meters) in map world coordinates."""
    cf = (float(wx) - ox) / res
    rf = (h - 1) - (float(wy) - oy) / res
    r0, c0 = int(math.floor(rf)), int(math.floor(cf))
    if rf < -0.5 or rf > h - 0.5 or cf < -0.5 or cf > w - 0.5:
        return 0.0
    if r0 < 0 or r0 >= h - 1 or c0 < 0 or c0 >= w - 1:
        rr = min(h - 1, max(0, int(round(rf))))
        cc = min(w - 1, max(0, int(round(cf))))
        return float(obs_dist_m[rr, cc])
    fr, fc = rf - r0, cf - c0
    d00, d01 = float(obs_dist_m[r0, c0]), float(obs_dist_m[r0, c0 + 1])
    d10, d11 = float(obs_dist_m[r0 + 1, c0]), float(obs_dist_m[r0 + 1, c0 + 1])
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
    """Return minimum static-map clearance (m) over 12 perimeter points of Neato's D-shape."""
    ca, sa = math.cos(yaw), math.sin(yaw)
    rear_cx = min(0.0, -(float(d_rear_r) - float(d_half_w)))
    pts_local = [
        (d_front_x - 0.0053, d_half_w - 0.0053),
        (d_front_x, 0.5 * d_half_w),
        (d_front_x, 0.0),
        (d_front_x, -0.5 * d_half_w),
        (d_front_x - 0.0053, -(d_half_w - 0.0053)),
    ]
    # Sample straight sides at <=4 cm spacing so 5 cm grid protrusions never slip between points.
    for lx in (0.11, 0.075, 0.038, 0.0):
        pts_local.append((lx, d_half_w))
        pts_local.append((lx, -d_half_w))
    for deg in (102, 114, 126, 138, 152, 166, 180, 194, 208, 222, 234, 246, 258):
        a = math.radians(deg)
        pts_local.append((rear_cx + d_half_w * math.cos(a), d_half_w * math.sin(a)))
    return min(
        _sample_obs_dist_m(obs_dist_m, res, ox, oy, h, w, x + ca * lx - sa * ly, y + sa * lx + ca * ly)
        for lx, ly in pts_local
    )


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
            cc = int(round((x + dl * ux + (d_half_w + dw) * rnx - ox) / res))
            rr = int(round((h - 1) - (y + dl * uy + (d_half_w + dw) * rny - oy) / res))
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
    return min(
        d_shape_min_clearance_m(
            x, y, _wrap_angle(yaw_a + (k / float(steps)) * dyaw),
            obs_dist_m, res, ox, oy, h, w, d_front_x, d_half_w, d_rear_r,
        )
        for k in range(steps + 1)
    )
