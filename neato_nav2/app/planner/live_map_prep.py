# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Live map overlay merging, alcove expansion, obstacle splitting, and dense leg clustering."""

from collections import deque
import os

import numpy as np
from PIL import Image

try:
    from scipy import ndimage as _ndi
except ImportError:
    _ndi = None

from grid_ops import area_cells_for_m2, cells_for_m
from planner.grid_routing import (
    _box_erosion,
    _dilate8,
    _rasterize_polygon,
    _solidify_live_obstacles,
)
from planner.pocket_planner import _collect_8conn_comp


def _rad_nbr_valid(mask: np.ndarray, vis: np.ndarray, cr: int, cc: int, nr: int, nc: int) -> bool:
    return (nr != cr or nc != cc) and bool(mask[nr, nc]) and not bool(vis[nr, nc])


def _enqueue_rad_nbrs(mask: np.ndarray, vis: np.ndarray, q: deque, cr: int, cc: int, rad: int, h: int, w: int):
    for nr in range(max(0, cr - rad), min(h, cr + rad + 1)):
        for nc in range(max(0, cc - rad), min(w, cc + rad + 1)):
            if _rad_nbr_valid(mask, vis, cr, cc, nr, nc):
                vis[nr, nc] = True
                q.append((nr, nc))


def _collect_comp_radius(mask: np.ndarray, vis: np.ndarray, r0: int, c0: int, rad: int = 2) -> list:
    h, w = mask.shape
    comp, q = [], deque([(r0, c0)])
    vis[r0, c0] = True
    while q:
        cr, cc = q.popleft()
        comp.append((cr, cc))
        _enqueue_rad_nbrs(mask, vis, q, cr, cc, rad, h, w)
    return comp


def _fill_solid_or_small(added_live: np.ndarray, added_solid: np.ndarray, added_small: np.ndarray, res: float) -> None:
    vis = np.zeros_like(added_live, dtype=bool)
    rad = cells_for_m(0.10, res, min_cells=2)
    min_solid = area_cells_for_m2(0.015, res, min_cells=6)
    ay, ax = np.nonzero(added_live)
    for r0, c0 in zip(ay.tolist(), ax.tolist()):
        if vis[r0, c0]:
            continue
        comp = _collect_comp_radius(added_live, vis, r0, c0, rad=rad)
        dst = added_solid if len(comp) >= min_solid else added_small
        for rr, cc in comp:
            dst[rr, cc] = True


def _solid_added_live(added_live: np.ndarray, res: float = 0.05) -> tuple:
    added_solid = np.zeros_like(added_live, dtype=bool)
    added_small = np.zeros_like(added_live, dtype=bool)
    if np.any(added_live):
        _fill_solid_or_small(added_live, added_solid, added_small, res)
    return added_solid, added_small


def _hole_nbr_flags(nr: int, nc: int, static_wall, open_floor) -> tuple:
    hw = bool(static_wall is not None and static_wall[nr, nc])
    of = int(bool(open_floor is not None and open_floor[nr, nc]))
    return hw, of


def _visit_hole_nbrs(cr: int, cc: int, new_holes, vis, q, static_wall, open_floor) -> tuple:
    h, w = new_holes.shape
    dp, df, hw = 0, 0, False
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = cr + dr, cc + dc
        if not (0 <= nr < h and 0 <= nc < w):
            continue
        if new_holes[nr, nc]:
            if not vis[nr, nc]:
                vis[nr, nc] = True
                q.append((nr, nc))
        else:
            f_hw, f_of = _hole_nbr_flags(nr, nc, static_wall, open_floor)
            dp, df, hw = dp + 1, df + f_of, (hw or f_hw)
    return dp, df, hw


def _hole_fill_ok(touches: bool, has_cleared: bool, hits_wall: bool, perim: int, floor_perim: int) -> bool:
    floor_ok = (perim == 0) or (floor_perim / float(perim) <= 0.35)
    return touches and (not has_cleared) and (not hits_wall) and floor_ok


def _collect_hole_touch(new_holes: np.ndarray, touch_dil: np.ndarray, cleared_live: np.ndarray, vis: np.ndarray, r0: int, c0: int, static_wall: np.ndarray = None, open_floor: np.ndarray = None):
    comp, touches, has_cleared, hits_wall, perim, floor_perim = [], False, False, False, 0, 0
    q = deque([(r0, c0)])
    vis[r0, c0] = True
    while q:
        cr, cc = q.popleft()
        comp.append((cr, cc))
        touches = touches or bool(touch_dil[cr, cc])
        has_cleared = has_cleared or bool(cleared_live[cr, cc])
        dp, df, hw = _visit_hole_nbrs(cr, cc, new_holes, vis, q, static_wall, open_floor)
        perim, floor_perim, hits_wall = perim + dp, floor_perim + df, (hits_wall or hw)
    return comp, _hole_fill_ok(touches, has_cleared, hits_wall, perim, floor_perim)


def _fill_holes_touching_live(wall_occ: np.ndarray, live_touch: np.ndarray, cleared_live: np.ndarray = None, static_wall: np.ndarray = None, open_floor: np.ndarray = None, res: float = 0.05) -> np.ndarray:
    max_hole = area_cells_for_m2(0.30, res, min_cells=120)
    close_s = cells_for_m(0.08, res, min_cells=2)
    new_holes = _solidify_live_obstacles(wall_occ, max_hole_cells=max_hole, close_steps=close_s) & (~wall_occ)
    filled = np.zeros_like(wall_occ, dtype=bool)
    if not np.any(new_holes):
        return filled
    touch_dil = _dilate8(live_touch, steps=cells_for_m(0.10, res, min_cells=2))
    clr = cleared_live if cleared_live is not None else np.zeros_like(wall_occ, dtype=bool)
    vis = np.zeros_like(wall_occ, dtype=bool)
    hy, hx = np.nonzero(new_holes)
    for r0, c0 in zip(hy.tolist(), hx.tolist()):
        if vis[r0, c0]:
            continue
        comp, should_fill = _collect_hole_touch(new_holes, touch_dil, clr, vis, r0, c0, static_wall=static_wall, open_floor=open_floor)
        if should_fill:
            for rr, cc in comp:
                filled[rr, cc] = True
    return filled


def _merge_live_env(arr: np.ndarray, free: np.ndarray, wall_occ: np.ndarray, legs_occ: np.ndarray, env_path: str, res: float = 0.05):
    cleared_live = np.zeros_like(free, dtype=bool)
    if not env_path or not os.path.exists(env_path):
        return free, wall_occ, legs_occ, cleared_live
    with open(env_path, "rb") as efp:
        with Image.open(efp) as eim:
            larr = np.array(eim.convert("L"))
    if larr.shape != arr.shape:
        return free, wall_occ, legs_occ, cleared_live
    added_solid, added_small = _solid_added_live(free & (larr < 100), res=res)
    # Untouched static free cells remain 254; explicitly ray-cleared cells are 255.
    cleared_live = ((arr < 230) & (larr >= 230)) | (legs_occ & (larr == 255))
    revealed_wall = (arr >= 100) & (arr < 230) & (larr < 100)
    static_wall = arr < 100
    open_floor = free & (larr >= 230) & (~added_solid) & (~added_small)
    free = (free & (~added_solid) & (~added_small)) | cleared_live
    wall_occ = (wall_occ | added_solid | revealed_wall) & (~cleared_live)
    legs_occ = (legs_occ | added_small) & (~cleared_live)
    if np.any(added_solid):
        filled = _fill_holes_touching_live(wall_occ, added_solid, cleared_live, static_wall=static_wall, open_floor=open_floor, res=res)
        if np.any(filled):
            wall_occ |= filled
            free &= (~filled)
            cleared_live &= (~filled)
    return free, wall_occ, legs_occ, cleared_live


def _adj_to_mask(mask: np.ndarray, cr: int, cc: int) -> bool:
    h, w = mask.shape
    return any(0 <= cr + dr < h and 0 <= cc + dc < w and mask[cr + dr, cc + dc] for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)))


def _seed_zone_alcoves(expandable: np.ndarray, zone_pool: list, owner: np.ndarray, w: int, h: int, res: float, ox: float, oy: float) -> deque:
    q_alc = deque()
    for zi, zz in enumerate(zone_pool):
        yr, xc = np.nonzero(_rasterize_polygon(zz["polygon"], w, h, res, ox, oy))
        for cr, cc in zip(yr.tolist(), xc.tolist()):
            if owner[cr, cc] < 0 and (expandable[cr, cc] or _adj_to_mask(expandable, cr, cc)):
                owner[cr, cc] = zi
                q_alc.append((cr, cc, 0))
    return q_alc


def _can_claim_alcove(expandable: np.ndarray, owner: np.ndarray, nr: int, nc: int, h: int, w: int) -> bool:
    return 0 <= nr < h and 0 <= nc < w and bool(expandable[nr, nc]) and owner[nr, nc] < 0


def _enqueue_alcove_nbrs(expandable: np.ndarray, owner: np.ndarray, q_alc: deque, cr: int, cc: int, depth: int, h: int, w: int):
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = cr + dr, cc + dc
        if _can_claim_alcove(expandable, owner, nr, nc, h, w):
            owner[nr, nc] = owner[cr, cc]
            q_alc.append((nr, nc, depth + 1))


def _propagate_alcoves(expandable: np.ndarray, owner: np.ndarray, q_alc: deque, max_depth: int = 60):
    h, w = expandable.shape
    while q_alc:
        cr, cc, depth = q_alc.popleft()
        if depth >= max_depth:
            continue
        _enqueue_alcove_nbrs(expandable, owner, q_alc, cr, cc, depth, h, w)


def _expand_alcoves_by_zone(expandable: np.ndarray, zone_pool: list, w: int, h: int, res: float, ox: float, oy: float) -> dict:
    if not np.any(expandable):
        return {}
    owner = np.full((h, w), -1, dtype=np.int32)
    q_alc = _seed_zone_alcoves(expandable, zone_pool, owner, w, h, res, ox, oy)
    _propagate_alcoves(expandable, owner, q_alc, max_depth=cells_for_m(3.0, res, min_cells=60))
    out = {}
    for zi, zz in enumerate(zone_pool):
        am = expandable & (owner == zi)
        if np.any(am):
            out[zz.get("id")] = am
    return out


def _split_solid_and_small_obs(raw_obs: np.ndarray, legs_occ: np.ndarray, res: float) -> tuple:
    if _ndi is not None:
        labels, _ = _ndi.label(raw_obs, structure=np.ones((3, 3), dtype=int))
        counts = np.bincount(labels.ravel())
        is_solid = (counts * (res * res)) >= 0.14
        is_solid[0] = False
        solid_obs = is_solid[labels]
        return solid_obs, legs_occ | (raw_obs & (~solid_obs))
    vis = np.zeros_like(raw_obs, dtype=bool)
    solid_obs = np.zeros_like(raw_obs, dtype=bool)
    small_obs = legs_occ.copy()
    oy, ox = np.nonzero(raw_obs)
    for r0, c0 in zip(oy.tolist(), ox.tolist()):
        if vis[r0, c0]:
            continue
        comp = _collect_8conn_comp(raw_obs, vis, r0, c0)
        dst = solid_obs if (len(comp) * res * res >= 0.14) else small_obs
        for cr, cc in comp:
            dst[cr, cc] = True
    return solid_obs, small_obs


def _label_leg_ids(real_small_obs: np.ndarray) -> np.ndarray:
    if _ndi is not None:
        return _ndi.label(real_small_obs, structure=np.ones((3, 3), dtype=int))[0].astype(np.int32)
    leg_id = np.zeros(real_small_obs.shape, dtype=np.int32)
    vis = np.zeros_like(real_small_obs, dtype=bool)
    lid = 0
    sr, sc = np.nonzero(real_small_obs)
    for r0, c0 in zip(sr.tolist(), sc.tolist()):
        if vis[r0, c0]:
            continue
        lid += 1
        for cr, cc in _collect_8conn_comp(real_small_obs, vis, r0, c0):
            leg_id[cr, cc] = lid
    return leg_id


def _collect_4conn_mask(mask: np.ndarray, vis: np.ndarray, r0: int, c0: int) -> list:
    h, w = mask.shape
    comp, q = [(r0, c0)], deque([(r0, c0)])
    vis[r0, c0] = True
    while q:
        cr, cc = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and not vis[nr, nc]:
                vis[nr, nc] = True
                comp.append((nr, nc))
                q.append((nr, nc))
    return comp


def _stamp_smoothed_cluster(dst: np.ndarray, comp: list, smooth_r: int) -> None:
    h, w = dst.shape
    ys = [p[0] for p in comp]
    xs = [p[1] for p in comp]
    r0, r1 = max(0, min(ys) - smooth_r), min(h, max(ys) + smooth_r + 1)
    c0, c1 = max(0, min(xs) - smooth_r), min(w, max(xs) + smooth_r + 1)
    sub = np.zeros((r1 - r0, c1 - c0), dtype=bool)
    for rr, cc in comp:
        sub[rr - r0, cc - c0] = True
    padded = np.pad(sub, smooth_r, mode="constant", constant_values=False)
    closed = _box_erosion(~_box_erosion(~padded, smooth_r), smooth_r)
    dst[r0:r1, c0:c1] |= closed[smooth_r : smooth_r + (r1 - r0), smooth_r : smooth_r + (c1 - c0)]


def _cluster_dense_legs(real_small_obs: np.ndarray, leg_edge_r: int, res: float = 0.05) -> np.ndarray:
    edge_leg_blocked = np.zeros_like(real_small_obs, dtype=bool)
    if not np.any(real_small_obs):
        return edge_leg_blocked
    leg_id = _label_leg_ids(real_small_obs)
    close_r = cells_for_m(0.14, res, min_cells=2)
    smooth_r = cells_for_m(0.16, res, min_cells=3)
    lb_grp = _box_erosion(~_box_erosion(~(~_box_erosion(~real_small_obs, leg_edge_r)), close_r), close_r)
    vis_g = np.zeros_like(lb_grp, dtype=bool)
    gr, gc = np.nonzero(lb_grp)
    for r0, c0 in zip(gr.tolist(), gc.tolist()):
        if vis_g[r0, c0]:
            continue
        comp = _collect_4conn_mask(lb_grp, vis_g, r0, c0)
        if len({leg_id[rr, cc] for rr, cc in comp if leg_id[rr, cc] > 0}) >= 6:
            _stamp_smoothed_cluster(edge_leg_blocked, comp, smooth_r)
    return edge_leg_blocked
