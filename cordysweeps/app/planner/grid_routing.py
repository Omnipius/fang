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

from chassis_geom import chassis_perimeter_points, wall_side_sign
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
from planner.grid_routing_helpers import (
    append_if_far_pt, astar_relax_nbr, enqueue_4_if_open, enqueue_4_unvisited,
    farthest_clear_j, fill_small_comp, obs_relax_nbr, reconstruct_parent_path,
    right_wall_hit_at, seed_bg_col, seed_bg_row,
)

DEFAULT_FRONT_X = 0.1525
DEFAULT_HALF_W = 0.1680
DEFAULT_REAR_R = 0.1836
NEATO_CORNER_SWING_R = 0.2269
NEATO_BRUSH_OFFSET_X = 0.105

_RT2 = math.sqrt(2.0)
_NBRS_8 = (
    (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
    (-1, -1, _RT2), (-1, 1, _RT2), (1, -1, _RT2), (1, 1, _RT2),
)


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _enqueue_4_open_nbrs(mask: np.ndarray, visited: np.ndarray, q, r: int, c: int, h: int, w: int) -> None:
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        enqueue_4_if_open(mask, visited, q, r + dr, c + dc, h, w)


def _bfs_4conn_mask(mask: np.ndarray, visited: np.ndarray, seed_r: int, seed_c: int):
    h, w, q = mask.shape[0], mask.shape[1], deque([(seed_r, seed_c)])
    visited[seed_r, seed_c] = True
    while q:
        r, c = q.popleft()
        _enqueue_4_open_nbrs(mask, visited, q, r, c, h, w)


def _label_reachable(mask: np.ndarray, r0: int, c0: int) -> np.ndarray:
    if _ndi is not None:
        labels, _ = _ndi.label(mask)
        return labels == int(labels[r0, c0])
    visited = np.zeros_like(mask, dtype=bool)
    _bfs_4conn_mask(mask, visited, r0, c0)
    return visited


def _keep_reachable_component(mask: np.ndarray, start_rc: tuple) -> np.ndarray:
    """Keep only the main 4-connected component reachable from start_rc, dropping isolated pockets."""
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        return mask.copy()
    sr, sc = int(round(start_rc[0])), int(round(start_rc[1]))
    best_i = int(np.argmin((rows - sr) ** 2 + (cols - sc) ** 2))
    visited = _label_reachable(mask, int(rows[best_i]), int(cols[best_i]))
    return visited if int(np.count_nonzero(visited)) >= 0.45 * int(np.count_nonzero(mask)) else mask.copy()


def _rasterize_polygon(poly: list, w: int, h: int, res: float, ox: float, oy: float) -> np.ndarray:
    img = Image.new("L", (w, h), 0)
    pts = [(int(round((float(wx) - ox) / res)), h - 1 - int(round((float(wy) - oy) / res))) for wx, wy in poly]
    if len(pts) >= 3:
        ImageDraw.Draw(img).polygon(pts, fill=1, outline=1)
    return np.array(img, dtype=bool)


def _poly_centroid(poly: list) -> tuple:
    n = max(1, len(poly))
    return (sum(float(p[0]) for p in poly) / n, sum(float(p[1]) for p in poly) / n)


def _line_clear_on_mask(mask: np.ndarray, p0: tuple, p1: tuple) -> bool:
    """Check whether the straight segment from p0 to p1 in (r, c) stays inside mask."""
    h, w = mask.shape
    r0, c0, r1, c1 = float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])
    steps = max(2, int(math.ceil(math.hypot(r1 - r0, c1 - c0) * 2.5)))
    ts = np.linspace(0.0, 1.0, steps + 1)
    rr, cc = np.rint(r0 + ts * (r1 - r0)).astype(int), np.rint(c0 + ts * (c1 - c0)).astype(int)
    if bool(np.any((rr < 0) | (rr >= h) | (cc < 0) | (cc >= w))):
        return False
    return bool(np.all(mask[rr, cc]))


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
    return True if (dr == 0 or dc == 0) else bool(mask[cr + dr, cc] and mask[cr, cc + dc])


def _all_targets_finite(dist: np.ndarray, targets) -> bool:
    return not targets or all(math.isfinite(float(dist[pt])) for pt in targets)


def _try_coarse_dist(mask: np.ndarray, start_rc: tuple, bound_box, targets, r_f: float):
    if not targets:
        return None
    dist = _downsample_dijkstra_grid(mask, start_rc, r_f, bound_box=bound_box, targets=targets)
    return dist if _all_targets_finite(dist, targets) else None


def _shift_box_targets(targets, r_lo: int, r_hi: int, c_lo: int, c_hi: int):
    if not targets:
        return None
    inb = filter(lambda pt: r_lo <= pt[0] <= r_hi and c_lo <= pt[1] <= c_hi, targets)
    return {(tr - r_lo, tc - c_lo) for tr, tc in inb}


def _fill_dijkstra_box(dist: np.ndarray, mask: np.ndarray, s: tuple, bound_box, targets) -> np.ndarray:
    h, w = mask.shape
    r_lo, r_hi, c_lo, c_hi = bound_box if bound_box is not None else (0, h - 1, 0, w - 1)
    r_lo, r_hi = max(0, min(r_lo, s[0])), min(h - 1, max(r_hi, s[0]))
    c_lo, c_hi = max(0, min(c_lo, s[1])), min(w - 1, max(c_hi, s[1]))
    loc_t = _shift_box_targets(targets, r_lo, r_hi, c_lo, c_hi)
    dist[r_lo : r_hi + 1, c_lo : c_hi + 1] = _flat_dijkstra_8(mask[r_lo : r_hi + 1, c_lo : c_hi + 1], [(0.0, s[0] - r_lo, s[1] - c_lo)], targets=loc_t)
    return dist


def _dijkstra_dist_map(mask: np.ndarray, start_rc: tuple, bound_box: tuple = None, targets: set = None, res: float = 0.05) -> np.ndarray:
    """8-connected Euclidean grid distance field from start_rc on mask, using barrier-safe coarse accel."""
    coarse = _try_coarse_dist(mask, start_rc, bound_box, targets, float(res)) if float(res) < 0.04 else None
    if coarse is not None:
        return coarse
    dist, s = np.full(mask.shape, np.inf, dtype=np.float64), _nearest_true_rc(mask, start_rc)
    return dist if s is None else _fill_dijkstra_box(dist, mask, s, bound_box, targets)


def _obs_relax(dist: np.ndarray, pq: list, cr: int, cc: int, d: float, box: tuple):
    for dr, dc, cost in _NBRS_8:
        obs_relax_nbr(dist, pq, cr + dr, cc + dc, d + cost, box)


def _distance_from_obstacles(obs_mask: np.ndarray, bound_box: tuple = None, max_dist: float = 12.0) -> np.ndarray:
    """Euclidean distance transform (in cells) from occupied obstacle pixels within ROI."""
    h, w = obs_mask.shape
    dist = np.full((h, w), 999.0, dtype=np.float64)
    r_lo, r_hi, c_lo, c_hi = bound_box if bound_box is not None else (0, h - 1, 0, w - 1)
    sub = obs_mask[r_lo : r_hi + 1, c_lo : c_hi + 1]
    if np.any(sub):
        dist[r_lo : r_hi + 1, c_lo : c_hi + 1] = _distance_transform_m(sub, 1.0, d_cap=max_dist)
    return dist


def _astar_relax(mask: np.ndarray, g_score: dict, parent: dict, pq: list, cr: int, cc: int, gd: float, g: tuple):
    for dr, dc, cost in _NBRS_8:
        astar_relax_nbr(mask, g_score, parent, pq, cr, cc, dr, dc, gd + cost, g, _can_step_8)


def _astar_pop_step(mask: np.ndarray, g_score: dict, parent: dict, pq: list, g: tuple):
    _, gd, cr, cc = heapq.heappop(pq)
    if (cr, cc) == g:
        return reconstruct_parent_path(parent, g)
    if gd <= g_score.get((cr, cc), 1e18) + 1e-9:
        _astar_relax(mask, g_score, parent, pq, cr, cc, gd, g)
    return None


def _astar_grid_path(mask: np.ndarray, s: tuple, g: tuple):
    g_score, parent, pq, path = {s: 0.0}, {s: None}, [(math.hypot(g[0] - s[0], g[1] - s[1]), 0.0, s[0], s[1])], None
    while pq and path is None:
        path = _astar_pop_step(mask, g_score, parent, pq, g)
    return path


def _string_pull(mask: np.ndarray, path: list) -> list:
    pulled, i = [path[0]], 0
    while i < len(path) - 1:
        best_j = farthest_clear_j(mask, path, i, _line_clear_on_mask)
        pulled.append(path[best_j])
        i = best_j
    return pulled


def _dedup_pulled_pts(fs: tuple, pulled: list, fg: tuple) -> list:
    out = [fs]
    for p in pulled + [fg]:
        append_if_far_pt(out, p)
    return out


def _raw_route_or_line(mask: np.ndarray, s: tuple, g: tuple):
    return [s, g] if _line_clear_on_mask(mask, s, g) else _astar_grid_path(mask, s, g)


def _pull_twice(mask: np.ndarray, raw: list) -> list:
    pulled = _string_pull(mask, raw)
    return list(reversed(_string_pull(mask, list(reversed(pulled))))) if len(pulled) >= 3 else pulled


def _route_pulled(mask: np.ndarray, fs: tuple, fg: tuple, s: tuple, g: tuple) -> list:
    if s == g:
        return [fs, (float(s[0]), float(s[1])), fg]
    raw = _raw_route_or_line(mask, s, g)
    return _dedup_pulled_pts(fs, _pull_twice(mask, raw), fg) if raw else []


def _route_on_mask(mask: np.ndarray, start_rc: tuple, goal_rc: tuple) -> list:
    """Find a shortest Euclidean A* string-pulled polyline in mask connecting start_rc to goal_rc."""
    fs, fg = (float(start_rc[0]), float(start_rc[1])), (float(goal_rc[0]), float(goal_rc[1]))
    if _line_clear_on_mask(mask, start_rc, goal_rc):
        return [fs, fg]
    s, g = _nearest_true_rc(mask, start_rc), _nearest_true_rc(mask, goal_rc)
    return [] if (s is None or g is None) else _route_pulled(mask, fs, fg, s, g)


def _seed_border_bg(vis: np.ndarray) -> deque:
    h, w, q = vis.shape[0], vis.shape[1], deque()
    seed_bg_row(vis, q, 0, w)
    seed_bg_row(vis, q, h - 1, w)
    seed_bg_col(vis, q, 0, h)
    seed_bg_col(vis, q, w - 1, h)
    return q


def _enqueue_4_unvis_nbrs(vis: np.ndarray, q, cr: int, cc: int, h: int, w: int) -> None:
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        enqueue_4_unvisited(vis, q, cr + dr, cc + dc, h, w)


def _flood_bg_from_border(vis: np.ndarray):
    h, w, q = vis.shape[0], vis.shape[1], _seed_border_bg(vis)
    while q:
        cr, cc = q.popleft()
        _enqueue_4_unvis_nbrs(vis, q, cr, cc, h, w)


def _collect_4conn_unvisited(vis: np.ndarray, r0: int, c0: int) -> list:
    h, w, comp, qc = vis.shape[0], vis.shape[1], [], deque([(r0, c0)])
    vis[r0, c0] = True
    while qc:
        cr, cc = qc.popleft()
        comp.append((cr, cc))
        _enqueue_4_unvis_nbrs(vis, qc, cr, cc, h, w)
    return comp


def _solidify_with_ndi(shell: np.ndarray, max_hole_cells: int) -> np.ndarray:
    labels, _ = _ndi.label(~shell)
    border = np.unique(np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]))
    fill_mask = np.bincount(labels.ravel()) <= max_hole_cells
    fill_mask[0] = False
    fill_mask[border] = False
    return shell | fill_mask[labels]


def _solidify_with_bfs(shell: np.ndarray, max_hole_cells: int) -> np.ndarray:
    filled, vis = shell.copy(), shell.copy()
    _flood_bg_from_border(vis)
    fy_list, fx_list = np.nonzero(~vis)
    for r0, c0 in zip(fy_list.tolist(), fx_list.tolist()):
        fill_small_comp(vis, filled, r0, c0, max_hole_cells, _collect_4conn_unvisited)
    return filled


def _solidify_live_obstacles(obs_mask: np.ndarray, max_hole_cells: int = 700, close_steps: int = 2) -> np.ndarray:
    """Close small LIDAR ray gaps and fill enclosed hollow furniture interiors."""
    if not np.any(obs_mask):
        return obs_mask
    steps = max(1, int(close_steps))
    shell = _dilate8(obs_mask, steps=steps)
    filled = _solidify_with_ndi(shell, max_hole_cells) if _ndi is not None else _solidify_with_bfs(shell, max_hole_cells)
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
    x: float, y: float, yaw: float, obs_dist_m: np.ndarray, res: float, ox: float, oy: float, h: int, w: int,
    d_front_x: float = DEFAULT_FRONT_X, d_half_w: float = DEFAULT_HALF_W, d_rear_r: float = DEFAULT_REAR_R,
    chassis_shape: str = "d_shape", chassis_radius_m: float = None, corner_r: float = 0.018,
) -> float:
    """Return minimum static-map clearance (m) over sampled perimeter points of D-shape or round chassis."""
    ca, sa = math.cos(yaw), math.sin(yaw)
    pts_local = chassis_perimeter_points(d_front_x, d_half_w, d_rear_r, shape=chassis_shape, radius_m=chassis_radius_m, corner_r=corner_r)
    return min(_sample_obs_dist_m(obs_dist_m, res, ox, oy, h, w, x + ca * lx - sa * ly, y + sa * lx + ca * ly) for lx, ly in pts_local)


def has_wall_on_map(
    x: float, y: float, yaw: float, solid_obs: np.ndarray, res: float, ox: float, oy: float, h: int, w: int,
    d_half_w: float = DEFAULT_HALF_W, wall_sensor: str = "right",
) -> bool:
    """Return True if a solid static wall/furniture exists along the robot's active IR wall band."""
    side = wall_side_sign(wall_sensor)
    if side == 0:
        return False
    ux, uy = math.cos(yaw), math.sin(yaw)
    rnx, rny = (-side) * uy, side * ux
    dls, dws = (-0.06, 0.0, 0.06), (0.02, 0.06, 0.10, 0.14)
    hits = sum(right_wall_hit_at(solid_obs, x, y, ux, uy, rnx, rny, d_half_w, dl, dw, ox, oy, res, h, w) for dl in dls for dw in dws)
    return hits >= 2


def has_right_wall_on_map(
    x: float, y: float, yaw: float, solid_obs: np.ndarray, res: float, ox: float, oy: float, h: int, w: int,
    d_half_w: float = DEFAULT_HALF_W,
) -> bool:
    """Return True if a solid static wall/furniture exists along the robot's right IR band."""
    return has_wall_on_map(x, y, yaw, solid_obs, res, ox, oy, h, w, d_half_w=d_half_w, wall_sensor="right")


def _min_rot_clearance_m(
    x: float, y: float, yaw_a: float, yaw_b: float, obs_dist_m: np.ndarray, res: float, ox: float, oy: float, h: int, w: int,
    d_front_x: float, d_half_w: float, d_rear_r: float,
    chassis_shape: str = "d_shape", chassis_radius_m: float = None, corner_r: float = 0.018,
) -> float:
    if str(chassis_shape).strip().lower() == "round":
        return d_shape_min_clearance_m(x, y, yaw_a, obs_dist_m, res, ox, oy, h, w, d_front_x, d_half_w, d_rear_r, chassis_shape="round", chassis_radius_m=chassis_radius_m, corner_r=corner_r)
    dyaw = _wrap_angle(yaw_b - yaw_a)
    steps = max(2, int(math.ceil(abs(dyaw) / math.radians(15.0))))
    return min(
        d_shape_min_clearance_m(x, y, _wrap_angle(yaw_a + (k / float(steps)) * dyaw), obs_dist_m, res, ox, oy, h, w, d_front_x, d_half_w, d_rear_r, chassis_shape=chassis_shape, corner_r=corner_r)
        for k in range(steps + 1)
    )
