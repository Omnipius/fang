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
from planner.grid_routing import _box_erosion, _dilate8, _disk_dilation, _rasterize_polygon, _solidify_live_obstacles
from planner.live_map_prep_helpers import (
    apply_filled_holes, enqueue_4_if_vis_new, mark_rad_row, save_alcove_owner,
    seed_one_alcove_pt, stamp_dense_comp, stamp_hole_if_ok, stamp_leg_id_comp,
    stamp_solid_or_small, stamp_split_comp, step_hole_dir,
)
from planner.pocket_planner import _collect_8conn_comp


def _enqueue_rad_nbrs(mask: np.ndarray, vis: np.ndarray, q: deque, cr: int, cc: int, rad: int, h: int, w: int):
    c0, c1 = max(0, cc - rad), min(w, cc + rad + 1)
    for nr in range(max(0, cr - rad), min(h, cr + rad + 1)):
        mark_rad_row(mask, vis, q, cr, cc, nr, c0, c1)


def _collect_comp_radius(mask: np.ndarray, vis: np.ndarray, r0: int, c0: int, rad: int = 2) -> list:
    h, w, comp, q = mask.shape[0], mask.shape[1], [], deque([(r0, c0)])
    vis[r0, c0] = True
    while q:
        cr, cc = q.popleft()
        comp.append((cr, cc))
        _enqueue_rad_nbrs(mask, vis, q, cr, cc, rad, h, w)
    return comp


def _fill_solid_or_small(added_live: np.ndarray, added_solid: np.ndarray, added_small: np.ndarray, res: float) -> None:
    vis, rad, min_solid = np.zeros_like(added_live, dtype=bool), cells_for_m(0.10, res, min_cells=2), area_cells_for_m2(0.015, res, min_cells=6)
    ay, ax = np.nonzero(added_live)
    for r0, c0 in zip(ay.tolist(), ax.tolist()):
        stamp_solid_or_small(added_live, vis, added_solid, added_small, r0, c0, rad, min_solid, _collect_comp_radius)


def _solid_added_live(added_live: np.ndarray, res: float = 0.05) -> tuple:
    added_solid, added_small = np.zeros_like(added_live, dtype=bool), np.zeros_like(added_live, dtype=bool)
    if np.any(added_live):
        _fill_solid_or_small(added_live, added_solid, added_small, res)
    return added_solid, added_small


def _hole_nbr_flags(nr: int, nc: int, static_wall, open_floor) -> tuple:
    return bool(static_wall is not None and static_wall[nr, nc]), int(bool(open_floor is not None and open_floor[nr, nc]))


def _visit_hole_nbrs(cr: int, cc: int, new_holes, vis, q, static_wall, open_floor) -> tuple:
    h, w, dp, df, hw = new_holes.shape[0], new_holes.shape[1], 0, 0, False
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ddp, ddf, dhw = step_hole_dir(cr, cc, dr, dc, h, w, new_holes, vis, q, static_wall, open_floor, _hole_nbr_flags)
        dp, df, hw = dp + ddp, df + ddf, (hw or dhw)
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
        touches, has_cleared = touches or bool(touch_dil[cr, cc]), has_cleared or bool(cleared_live[cr, cc])
        dp, df, hw = _visit_hole_nbrs(cr, cc, new_holes, vis, q, static_wall, open_floor)
        perim, floor_perim, hits_wall = perim + dp, floor_perim + df, (hits_wall or hw)
    return comp, _hole_fill_ok(touches, has_cleared, hits_wall, perim, floor_perim)


def _fill_holes_touching_live(wall_occ: np.ndarray, live_touch: np.ndarray, cleared_live: np.ndarray = None, static_wall: np.ndarray = None, open_floor: np.ndarray = None, res: float = 0.05) -> np.ndarray:
    new_holes = _solidify_live_obstacles(wall_occ, max_hole_cells=area_cells_for_m2(0.30, res, min_cells=120), close_steps=cells_for_m(0.08, res, min_cells=2)) & (~wall_occ)
    filled = np.zeros_like(wall_occ, dtype=bool)
    if not np.any(new_holes):
        return filled
    touch_dil = _dilate8(live_touch, steps=cells_for_m(0.10, res, min_cells=2))
    clr = cleared_live if cleared_live is not None else np.zeros_like(wall_occ, dtype=bool)
    vis, (hy, hx) = np.zeros_like(wall_occ, dtype=bool), np.nonzero(new_holes)
    for r0, c0 in zip(hy.tolist(), hx.tolist()):
        stamp_hole_if_ok(new_holes, touch_dil, clr, vis, filled, r0, c0, static_wall, open_floor, _collect_hole_touch)
    return filled


def _load_live_env_arr(env_path: str, ref_shape: tuple):
    if not env_path or not os.path.exists(env_path):
        return None
    with open(env_path, "rb") as efp, Image.open(efp) as eim:
        larr = np.array(eim.convert("L"))
    return larr if larr.shape == ref_shape else None


def _drop_stale_shifted_legs(legs_occ: np.ndarray, larr: np.ndarray, added_small: np.ndarray, res: float) -> np.ndarray:
    """Drop static leg cells now reported free on live map when a shifted leg sits within 10 cm."""
    if not np.any(added_small) or not np.any(legs_occ):
        return legs_occ
    stale = legs_occ & (larr >= 230) & _disk_dilation(added_small, max(1.0, 0.10 / max(0.01, float(res))))
    return legs_occ & (~stale)


def _merge_live_env(arr: np.ndarray, free: np.ndarray, wall_occ: np.ndarray, legs_occ: np.ndarray, env_path: str, res: float = 0.05):
    larr = _load_live_env_arr(env_path, arr.shape)
    if larr is None:
        return free, wall_occ, legs_occ, np.zeros_like(free, dtype=bool)
    added_solid, added_small = _solid_added_live(free & (larr < 100), res=res)
    cleared_live = ((arr < 230) & (larr >= 230)) | (legs_occ & (larr == 255))
    revealed_wall, static_wall = (arr >= 100) & (arr < 230) & (larr < 100), arr < 100
    open_floor = free & (larr >= 230) & (~added_solid) & (~added_small)
    free = (free & (~added_solid) & (~added_small)) | cleared_live
    dedup_legs = _drop_stale_shifted_legs(legs_occ, larr, added_small, res)
    wall_occ, legs_occ = (wall_occ | added_solid | revealed_wall) & (~cleared_live), (dedup_legs | added_small) & (~cleared_live)
    if np.any(added_solid):
        apply_filled_holes(free, wall_occ, cleared_live, _fill_holes_touching_live(wall_occ, added_solid, cleared_live, static_wall=static_wall, open_floor=open_floor, res=res))
    return free, wall_occ, legs_occ, cleared_live


def _adj_to_mask(mask: np.ndarray, cr: int, cc: int) -> bool:
    h, w = mask.shape
    return any(0 <= cr + dr < h and 0 <= cc + dc < w and mask[cr + dr, cc + dc] for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)))


def _seed_one_zone_alcove(expandable: np.ndarray, owner: np.ndarray, q_alc: deque, poly: list, zi: int, w: int, h: int, res: float, ox: float, oy: float) -> None:
    yr, xc = np.nonzero(_rasterize_polygon(poly, w, h, res, ox, oy))
    for cr, cc in zip(yr.tolist(), xc.tolist()):
        seed_one_alcove_pt(expandable, owner, q_alc, cr, cc, zi, _adj_to_mask)


def _seed_zone_alcoves(expandable: np.ndarray, zone_pool: list, owner: np.ndarray, w: int, h: int, res: float, ox: float, oy: float) -> deque:
    q_alc = deque()
    for zi, zz in enumerate(zone_pool):
        _seed_one_zone_alcove(expandable, owner, q_alc, zz["polygon"], zi, w, h, res, ox, oy)
    return q_alc


def _can_claim_alcove(expandable: np.ndarray, owner: np.ndarray, nr: int, nc: int, h: int, w: int) -> bool:
    return 0 <= nr < h and 0 <= nc < w and bool(expandable[nr, nc]) and owner[nr, nc] < 0


def _claim_alcove_nbr(expandable: np.ndarray, owner: np.ndarray, q_alc: deque, cr: int, cc: int, nr: int, nc: int, depth: int, h: int, w: int) -> None:
    if _can_claim_alcove(expandable, owner, nr, nc, h, w):
        owner[nr, nc] = owner[cr, cc]
        q_alc.append((nr, nc, depth + 1))


def _enqueue_alcove_nbrs(expandable: np.ndarray, owner: np.ndarray, q_alc: deque, cr: int, cc: int, depth: int, h: int, w: int):
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        _claim_alcove_nbr(expandable, owner, q_alc, cr, cc, cr + dr, cc + dc, depth, h, w)


def _propagate_one_alcove(expandable: np.ndarray, owner: np.ndarray, q_alc: deque, max_depth: int, h: int, w: int) -> None:
    cr, cc, depth = q_alc.popleft()
    if depth < max_depth:
        _enqueue_alcove_nbrs(expandable, owner, q_alc, cr, cc, depth, h, w)


def _propagate_alcoves(expandable: np.ndarray, owner: np.ndarray, q_alc: deque, max_depth: int = 60):
    h, w = expandable.shape
    while q_alc:
        _propagate_one_alcove(expandable, owner, q_alc, max_depth, h, w)


def _expand_alcoves_by_zone(expandable: np.ndarray, zone_pool: list, w: int, h: int, res: float, ox: float, oy: float) -> dict:
    if not np.any(expandable):
        return {}
    owner = np.full((h, w), -1, dtype=np.int32)
    _propagate_alcoves(expandable, owner, _seed_zone_alcoves(expandable, zone_pool, owner, w, h, res, ox, oy), max_depth=cells_for_m(3.0, res, min_cells=60))
    out = {}
    for zi, zz in enumerate(zone_pool):
        save_alcove_owner(out, zz.get("id"), expandable, owner, zi)
    return out


def _split_solid_and_small_obs(raw_obs: np.ndarray, legs_occ: np.ndarray, res: float) -> tuple:
    if _ndi is not None:
        labels, _ = _ndi.label(raw_obs, structure=np.ones((3, 3), dtype=int))
        is_solid = (np.bincount(labels.ravel()) * (res * res)) >= 0.14
        is_solid[0] = False
        solid_obs = is_solid[labels]
        return solid_obs, legs_occ | (raw_obs & (~solid_obs))
    vis, solid_obs, small_obs = np.zeros_like(raw_obs, dtype=bool), np.zeros_like(raw_obs, dtype=bool), legs_occ.copy()
    oy, ox = np.nonzero(raw_obs)
    for r0, c0 in zip(oy.tolist(), ox.tolist()):
        stamp_split_comp(raw_obs, vis, solid_obs, small_obs, r0, c0, res, _collect_8conn_comp)
    return solid_obs, small_obs


def _label_leg_ids(real_small_obs: np.ndarray) -> np.ndarray:
    if _ndi is not None:
        return _ndi.label(real_small_obs, structure=np.ones((3, 3), dtype=int))[0].astype(np.int32)
    leg_id, vis, lid = np.zeros(real_small_obs.shape, dtype=np.int32), np.zeros_like(real_small_obs, dtype=bool), 0
    sr, sc = np.nonzero(real_small_obs)
    for r0, c0 in zip(sr.tolist(), sc.tolist()):
        lid = stamp_leg_id_comp(real_small_obs, vis, leg_id, lid, r0, c0, _collect_8conn_comp)
    return leg_id


def _enqueue_4_mask_nbrs(mask: np.ndarray, vis: np.ndarray, comp: list, q: deque, cr: int, cc: int, h: int, w: int) -> None:
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        enqueue_4_if_vis_new(mask, vis, comp, q, cr + dr, cc + dc, h, w)


def _collect_4conn_mask(mask: np.ndarray, vis: np.ndarray, r0: int, c0: int) -> list:
    h, w, comp, q = mask.shape[0], mask.shape[1], [(r0, c0)], deque([(r0, c0)])
    vis[r0, c0] = True
    while q:
        _enqueue_4_mask_nbrs(mask, vis, comp, q, *q.popleft(), h, w)
    return comp


def _stamp_smoothed_cluster(dst: np.ndarray, comp: list, smooth_r: int) -> None:
    h, w = dst.shape
    ys, xs = [p[0] for p in comp], [p[1] for p in comp]
    r0, r1 = max(0, min(ys) - smooth_r), min(h, max(ys) + smooth_r + 1)
    c0, c1 = max(0, min(xs) - smooth_r), min(w, max(xs) + smooth_r + 1)
    sub = np.zeros((r1 - r0, c1 - c0), dtype=bool)
    sub[[p[0] - r0 for p in comp], [p[1] - c0 for p in comp]] = True
    padded = np.pad(sub, smooth_r, mode="constant", constant_values=False)
    closed = _box_erosion(~_box_erosion(~padded, smooth_r), smooth_r)
    dst[r0:r1, c0:c1] |= closed[smooth_r : smooth_r + (r1 - r0), smooth_r : smooth_r + (c1 - c0)]


def _cluster_dense_legs(real_small_obs: np.ndarray, leg_edge_r: int, res: float = 0.05) -> np.ndarray:
    edge_leg_blocked = np.zeros_like(real_small_obs, dtype=bool)
    if not np.any(real_small_obs):
        return edge_leg_blocked
    leg_id = _label_leg_ids(real_small_obs)
    close_r, smooth_r = cells_for_m(0.14, res, min_cells=2), cells_for_m(0.16, res, min_cells=3)
    lb_grp = _box_erosion(~_box_erosion(~(~_box_erosion(~real_small_obs, leg_edge_r)), close_r), close_r)
    vis_g, (gr, gc) = np.zeros_like(lb_grp, dtype=bool), np.nonzero(lb_grp)
    for r0, c0 in zip(gr.tolist(), gc.tolist()):
        stamp_dense_comp(lb_grp, vis_g, leg_id, edge_leg_blocked, r0, c0, smooth_r, _collect_4conn_mask, _stamp_smoothed_cluster)
    return edge_leg_blocked
