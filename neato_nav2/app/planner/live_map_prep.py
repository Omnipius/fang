# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Live map overlay merging, alcove expansion, obstacle splitting, and dense leg clustering."""

from collections import deque
import os

import numpy as np
from PIL import Image

from planner.grid_routing import (
    _box_erosion,
    _dilate8,
    _rasterize_polygon,
    _solidify_live_obstacles,
)
from planner.pocket_planner import _collect_8conn_comp


def _collect_comp_radius2(mask: np.ndarray, vis: np.ndarray, r0: int, c0: int) -> list:
    h, w = mask.shape
    comp, q = [], deque([(r0, c0)])
    vis[r0, c0] = True
    while q:
        cr, cc = q.popleft()
        comp.append((cr, cc))
        for nr in range(max(0, cr - 2), min(h, cr + 3)):
            for nc in range(max(0, cc - 2), min(w, cc + 3)):
                if (nr != cr or nc != cc) and mask[nr, nc] and not vis[nr, nc]:
                    vis[nr, nc] = True
                    q.append((nr, nc))
    return comp


def _solid_added_live(added_live: np.ndarray) -> tuple:
    added_solid = np.zeros_like(added_live, dtype=bool)
    added_small = np.zeros_like(added_live, dtype=bool)
    if not np.any(added_live):
        return added_solid, added_small
    vis = np.zeros_like(added_live, dtype=bool)
    ay, ax = np.where(added_live)
    for r0, c0 in zip(ay.tolist(), ax.tolist()):
        if vis[r0, c0]:
            continue
        comp = _collect_comp_radius2(added_live, vis, r0, c0)
        dst = added_solid if len(comp) >= 6 else added_small
        for rr, cc in comp:
            dst[rr, cc] = True
    return added_solid, added_small


def _collect_hole_touch(new_holes: np.ndarray, touch_dil: np.ndarray, cleared_live: np.ndarray, vis: np.ndarray, r0: int, c0: int):
    h, w = new_holes.shape
    comp, touches, has_cleared, q = [], False, False, deque([(r0, c0)])
    vis[r0, c0] = True
    while q:
        cr, cc = q.popleft()
        comp.append((cr, cc))
        touches = touches or bool(touch_dil[cr, cc])
        has_cleared = has_cleared or bool(cleared_live[cr, cc])
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < h and 0 <= nc < w and new_holes[nr, nc] and not vis[nr, nc]:
                vis[nr, nc] = True
                q.append((nr, nc))
    return comp, touches and not has_cleared


def _fill_holes_touching_live(wall_occ: np.ndarray, live_touch: np.ndarray, cleared_live: np.ndarray = None) -> np.ndarray:
    new_holes = _solidify_live_obstacles(wall_occ, max_hole_cells=700) & (~wall_occ)
    filled = np.zeros_like(wall_occ, dtype=bool)
    if not np.any(new_holes):
        return filled
    touch_dil = _dilate8(live_touch, steps=2)
    clr = cleared_live if cleared_live is not None else np.zeros_like(wall_occ, dtype=bool)
    vis = np.zeros_like(wall_occ, dtype=bool)
    hy, hx = np.where(new_holes)
    for r0, c0 in zip(hy.tolist(), hx.tolist()):
        if vis[r0, c0]:
            continue
        comp, should_fill = _collect_hole_touch(new_holes, touch_dil, clr, vis, r0, c0)
        if should_fill:
            for rr, cc in comp:
                filled[rr, cc] = True
    return filled


def _merge_live_env(arr: np.ndarray, free: np.ndarray, wall_occ: np.ndarray, legs_occ: np.ndarray, env_path: str):
    cleared_live = np.zeros_like(free, dtype=bool)
    if not env_path or not os.path.exists(env_path):
        return free, wall_occ, legs_occ, cleared_live
    with open(env_path, "rb") as efp:
        with Image.open(efp) as eim:
            larr = np.array(eim.convert("L"))
    if larr.shape != arr.shape:
        return free, wall_occ, legs_occ, cleared_live
    added_solid, added_small = _solid_added_live(free & (larr < 100))
    cleared_live = ((arr < 230) | legs_occ) & (larr >= 230)
    revealed_wall = (arr >= 100) & (arr < 230) & (larr < 100)
    free = (free & (~added_solid) & (~added_small)) | cleared_live
    wall_occ = (wall_occ | added_solid | revealed_wall) & (~cleared_live)
    legs_occ = (legs_occ | added_small) & (~cleared_live)
    if np.any(added_solid):
        filled = _fill_holes_touching_live(wall_occ, added_solid, cleared_live)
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
        yr, xc = np.where(_rasterize_polygon(zz["polygon"], w, h, res, ox, oy))
        for cr, cc in zip(yr.tolist(), xc.tolist()):
            if owner[cr, cc] < 0 and (expandable[cr, cc] or _adj_to_mask(expandable, cr, cc)):
                owner[cr, cc] = zi
                q_alc.append((cr, cc, 0))
    return q_alc


def _propagate_alcoves(expandable: np.ndarray, owner: np.ndarray, q_alc: deque):
    h, w = expandable.shape
    while q_alc:
        cr, cc, depth = q_alc.popleft()
        if depth >= 60:
            continue
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < h and 0 <= nc < w and expandable[nr, nc] and owner[nr, nc] < 0:
                owner[nr, nc] = owner[cr, cc]
                q_alc.append((nr, nc, depth + 1))


def _expand_alcoves_by_zone(expandable: np.ndarray, zone_pool: list, w: int, h: int, res: float, ox: float, oy: float) -> dict:
    if not np.any(expandable):
        return {}
    owner = np.full((h, w), -1, dtype=np.int32)
    q_alc = _seed_zone_alcoves(expandable, zone_pool, owner, w, h, res, ox, oy)
    _propagate_alcoves(expandable, owner, q_alc)
    out = {}
    for zi, zz in enumerate(zone_pool):
        am = expandable & (owner == zi)
        if np.any(am):
            out[zz.get("id")] = am
    return out


def _split_solid_and_small_obs(raw_obs: np.ndarray, legs_occ: np.ndarray, res: float) -> tuple:
    vis = np.zeros_like(raw_obs, dtype=bool)
    solid_obs = np.zeros_like(raw_obs, dtype=bool)
    small_obs = legs_occ.copy()
    oy, ox = np.where(raw_obs)
    for r0, c0 in zip(oy.tolist(), ox.tolist()):
        if vis[r0, c0]:
            continue
        comp = _collect_8conn_comp(raw_obs, vis, r0, c0)
        dst = solid_obs if (len(comp) * res * res >= 0.14) else small_obs
        for cr, cc in comp:
            dst[cr, cc] = True
    return solid_obs, small_obs


def _label_leg_ids(real_small_obs: np.ndarray) -> np.ndarray:
    leg_id = np.zeros(real_small_obs.shape, dtype=np.int32)
    vis = np.zeros_like(real_small_obs, dtype=bool)
    lid = 0
    sr, sc = np.where(real_small_obs)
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


def _cluster_dense_legs(real_small_obs: np.ndarray, leg_edge_r: int) -> np.ndarray:
    edge_leg_blocked = np.zeros_like(real_small_obs, dtype=bool)
    if not np.any(real_small_obs):
        return edge_leg_blocked
    leg_id = _label_leg_ids(real_small_obs)
    lb_grp = _box_erosion(~_box_erosion(~(~_box_erosion(~real_small_obs, leg_edge_r)), 6), 6)
    vis_g = np.zeros_like(lb_grp, dtype=bool)
    gr, gc = np.where(lb_grp)
    for r0, c0 in zip(gr.tolist(), gc.tolist()):
        if vis_g[r0, c0]:
            continue
        comp = _collect_4conn_mask(lb_grp, vis_g, r0, c0)
        if len({leg_id[rr, cc] for rr, cc in comp if leg_id[rr, cc] > 0}) >= 6:
            for rr, cc in comp:
                edge_leg_blocked[rr, cc] = True
    return edge_leg_blocked
