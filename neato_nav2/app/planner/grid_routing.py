# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Grid morphology, Dijkstra/A* routing, D-shape clearance, and live obstacle solidification."""

from collections import deque
import heapq
import math

import numpy as np
from PIL import Image, ImageDraw

try:
    from scipy import ndimage as _ndi
except ImportError:
    _ndi = None

from grid_ops import (
    box_erosion as _box_erosion,
    dilate_8 as _dilate8,
    disk_dilation as _disk_dilation,
    disk_erosion as _disk_erosion,
    distance_transform_m as _distance_transform_m,
    downsample_dijkstra_grid as _downsample_dijkstra_grid,
    erode_8 as _erode8,
    _flat_dijkstra_8,
)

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
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        return mask.copy()
    sr, sc = int(round(start_rc[0])), int(round(start_rc[1]))
    best_i = int(np.argmin((rows - sr) ** 2 + (cols - sc) ** 2))
    r0, c0 = int(rows[best_i]), int(cols[best_i])
    if _ndi is not None:
        labels, _ = _ndi.label(mask)
        visited = labels == int(labels[r0, c0])
    else:
        visited = np.zeros_like(mask, dtype=bool)
        _bfs_4conn_mask(mask, visited, r0, c0)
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
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        return None
    idx = int(np.argmin((rows - r) ** 2 + (cols - c) ** 2))
    return (int(rows[idx]), int(cols[idx]))


def _can_step_8(mask: np.ndarray, cr: int, cc: int, dr: int, dc: int) -> bool:
    if dr == 0 or dc == 0:
        return True
    return bool(mask[cr + dr, cc] and mask[cr, cc + dc])


def _try_coarse_dist(mask: np.ndarray, start_rc: tuple, bound_box, targets, r_f: float):
    if bound_box is not None and not targets:
        return None
    dist = _downsample_dijkstra_grid(mask, start_rc, r_f, bound_box=bound_box, targets=targets)
    if not targets or all(math.isfinite(float(dist[pt])) for pt in targets):
        return dist
    return None


def _shift_box_targets(targets, r_lo: int, r_hi: int, c_lo: int, c_hi: int):
    if not targets:
        return None
    return {(tr - r_lo, tc - c_lo) for tr, tc in targets if r_lo <= tr <= r_hi and c_lo <= tc <= c_hi}


def _dijkstra_dist_map(
    mask: np.ndarray,
    start_rc: tuple,
    bound_box: tuple = None,
    targets: set = None,
    res: float = 0.05,
) -> np.ndarray:
    """8-connected Euclidean grid distance field from start_rc on mask, using barrier-safe coarse accel."""
    if float(res) < 0.04:
        coarse = _try_coarse_dist(mask, start_rc, bound_box, targets, float(res))
        if coarse is not None:
            return coarse
    h, w = mask.shape
    dist = np.full((h, w), np.inf, dtype=np.float64)
    s = _nearest_true_rc(mask, start_rc)
    if s is None:
        return dist
    r_lo, r_hi, c_lo, c_hi = bound_box if bound_box is not None else (0, h - 1, 0, w - 1)
    r_lo, r_hi, c_lo, c_hi = max(0, min(r_lo, s[0])), min(h - 1, max(r_hi, s[0])), max(0, min(c_lo, s[1])), min(w - 1, max(c_hi, s[1]))
    loc_t = _shift_box_targets(targets, r_lo, r_hi, c_lo, c_hi)
    dist[r_lo : r_hi + 1, c_lo : c_hi + 1] = _flat_dijkstra_8(mask[r_lo : r_hi + 1, c_lo : c_hi + 1], [(0.0, s[0] - r_lo, s[1] - c_lo)], targets=loc_t)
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
    """Euclidean distance transform (in cells) from occupied obstacle pixels within ROI."""
    h, w = obs_mask.shape
    dist = np.full((h, w), 999.0, dtype=np.float64)
    box = bound_box if bound_box is not None else (0, h - 1, 0, w - 1)
    r_lo, r_hi, c_lo, c_hi = box
    sub = obs_mask[r_lo : r_hi + 1, c_lo : c_hi + 1]
    if not np.any(sub):
        return dist
    dist[r_lo : r_hi + 1, c_lo : c_hi + 1] = _distance_transform_m(sub, 1.0, d_cap=max_dist)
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


def _dedup_pulled_pts(fs: tuple, pulled: list, fg: tuple) -> list:
    out = [fs]
    for p in pulled + [fg]:
        fp = (float(p[0]), float(p[1]))
        if math.hypot(fp[0] - out[-1][0], fp[1] - out[-1][1]) > 0.25:
            out.append(fp)
    return out


def _raw_route_or_line(mask: np.ndarray, s: tuple, g: tuple):
    return [s, g] if _line_clear_on_mask(mask, s, g) else _astar_grid_path(mask, s, g)


def _pull_twice(mask: np.ndarray, raw: list) -> list:
    pulled = _string_pull(mask, raw)
    return list(reversed(_string_pull(mask, list(reversed(pulled))))) if len(pulled) >= 3 else pulled


def _route_on_mask(mask: np.ndarray, start_rc: tuple, goal_rc: tuple) -> list:
    """Find a shortest Euclidean A* string-pulled polyline in mask connecting start_rc to goal_rc."""
    fs, fg = (float(start_rc[0]), float(start_rc[1])), (float(goal_rc[0]), float(goal_rc[1]))
    if _line_clear_on_mask(mask, start_rc, goal_rc):
        return [fs, fg]
    s, g = _nearest_true_rc(mask, start_rc), _nearest_true_rc(mask, goal_rc)
    if s is None or g is None:
        return []
    if s == g:
        return [fs, (float(s[0]), float(s[1])), fg]
    raw = _raw_route_or_line(mask, s, g)
    return _dedup_pulled_pts(fs, _pull_twice(mask, raw), fg) if raw else []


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


def _solidify_live_obstacles(obs_mask: np.ndarray, max_hole_cells: int = 700, close_steps: int = 2) -> np.ndarray:
    """Close small LIDAR ray gaps and fill enclosed hollow furniture interiors."""
    if not np.any(obs_mask):
        return obs_mask
    steps = max(1, int(close_steps))
    shell = _dilate8(obs_mask, steps=steps)
    if _ndi is not None:
        labels, _ = _ndi.label(~shell)
        border = np.unique(np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]))
        counts = np.bincount(labels.ravel())
        fill_mask = counts <= max_hole_cells
        fill_mask[0] = False
        fill_mask[border] = False
        filled = shell | fill_mask[labels]
        return obs_mask | _erode8(filled, steps=steps)
    filled = shell.copy()
    vis = shell.copy()
    _flood_bg_from_border(vis)
    fy_list, fx_list = np.nonzero(~vis)
    for r0, c0 in zip(fy_list.tolist(), fx_list.tolist()):
        if vis[r0, c0]:
            continue
        comp = _collect_4conn_unvisited(vis, r0, c0)
        if len(comp) <= max_hole_cells:
            for cr, cc in comp:
                filled[cr, cc] = True
    return obs_mask | _erode8(filled, steps=steps)


def _clamp_rc_sample(obs_dist_m: np.ndarray, rf: float, cf: float, h: int, w: int) -> float:
    return float(obs_dist_m[min(h - 1, max(0, int(round(rf)))), min(w - 1, max(0, int(round(cf))))])


def _sample_obs_dist_m(obs_dist_m: np.ndarray, res: float, ox: float, oy: float, h: int, w: int, wx: float, wy: float) -> float:
    """Bilinear lookup of distance-to-obstacle (meters) in map world coordinates."""
    cf, rf = (float(wx) - ox) / res, (h - 1) - (float(wy) - oy) / res
    r0, c0 = int(math.floor(rf)), int(math.floor(cf))
    if not (-0.5 <= rf <= h - 0.5 and -0.5 <= cf <= w - 0.5):
        return 0.0
    if not (0 <= r0 < h - 1 and 0 <= c0 < w - 1):
        return _clamp_rc_sample(obs_dist_m, rf, cf, h, w)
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
    # Sample straight sides at <=2.5 cm spacing so 2 cm grid protrusions never slip between points.
    for lx in (0.13, 0.105, 0.08, 0.055, 0.03, 0.0):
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
