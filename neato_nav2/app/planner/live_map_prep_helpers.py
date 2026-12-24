# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat zero-nesting helpers for planner.live_map_prep (CC<=5, NEST_PEN=0)."""

import numpy as np


def mark_rad_nbr(mask: np.ndarray, vis: np.ndarray, q, cr: int, cc: int, nr: int, nc: int) -> None:
    if (nr != cr or nc != cc) and bool(mask[nr, nc]) and not bool(vis[nr, nc]):
        vis[nr, nc] = True
        q.append((nr, nc))


def mark_rad_row(mask: np.ndarray, vis: np.ndarray, q, cr: int, cc: int, nr: int, c0: int, c1: int) -> None:
    for nc in range(c0, c1):
        mark_rad_nbr(mask, vis, q, cr, cc, nr, nc)


def paint_cells(dst: np.ndarray, comp: list) -> None:
    for rr, cc in comp:
        dst[rr, cc] = True


def stamp_solid_or_small(added_live: np.ndarray, vis: np.ndarray, added_solid: np.ndarray, added_small: np.ndarray, r0: int, c0: int, rad: int, min_solid: int, comp_fn) -> None:
    if vis[r0, c0]:
        return
    comp = comp_fn(added_live, vis, r0, c0, rad=rad)
    paint_cells(added_solid if len(comp) >= min_solid else added_small, comp)


def _enqueue_hole_if_unseen(vis: np.ndarray, q, nr: int, nc: int) -> None:
    if not vis[nr, nc]:
        vis[nr, nc] = True
        q.append((nr, nc))


def visit_hole_cell(nr: int, nc: int, new_holes: np.ndarray, vis: np.ndarray, q, static_wall, open_floor, flags_fn) -> tuple:
    if new_holes[nr, nc]:
        _enqueue_hole_if_unseen(vis, q, nr, nc)
        return 0, 0, False
    f_hw, f_of = flags_fn(nr, nc, static_wall, open_floor)
    return 1, f_of, f_hw


def step_hole_dir(cr: int, cc: int, dr: int, dc: int, h: int, w: int, new_holes, vis, q, static_wall, open_floor, flags_fn) -> tuple:
    nr, nc = cr + dr, cc + dc
    if not (0 <= nr < h and 0 <= nc < w):
        return 0, 0, False
    return visit_hole_cell(nr, nc, new_holes, vis, q, static_wall, open_floor, flags_fn)


def stamp_hole_if_ok(new_holes, touch_dil, clr, vis, filled, r0: int, c0: int, static_wall, open_floor, collect_fn) -> None:
    if vis[r0, c0]:
        return
    comp, should_fill = collect_fn(new_holes, touch_dil, clr, vis, r0, c0, static_wall=static_wall, open_floor=open_floor)
    if should_fill:
        paint_cells(filled, comp)


def seed_one_alcove_pt(expandable: np.ndarray, owner: np.ndarray, q_alc, cr: int, cc: int, zi: int, adj_fn) -> None:
    if owner[cr, cc] >= 0:
        return
    if expandable[cr, cc] or adj_fn(expandable, cr, cc):
        owner[cr, cc] = zi
        q_alc.append((cr, cc, 0))


def stamp_split_comp(raw_obs: np.ndarray, vis: np.ndarray, solid_obs: np.ndarray, small_obs: np.ndarray, r0: int, c0: int, res: float, comp_fn) -> None:
    if vis[r0, c0]:
        return
    comp = comp_fn(raw_obs, vis, r0, c0)
    paint_cells(solid_obs if (len(comp) * res * res >= 0.14) else small_obs, comp)


def stamp_leg_id_comp(real_small_obs: np.ndarray, vis: np.ndarray, leg_id: np.ndarray, lid: int, r0: int, c0: int, comp_fn) -> int:
    if vis[r0, c0]:
        return lid
    lid += 1
    for cr, cc in comp_fn(real_small_obs, vis, r0, c0):
        leg_id[cr, cc] = lid
    return lid


def enqueue_4_if_vis_new(mask: np.ndarray, vis: np.ndarray, comp: list, q, nr: int, nc: int, h: int, w: int) -> None:
    if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and not vis[nr, nc]:
        vis[nr, nc] = True
        comp.append((nr, nc))
        q.append((nr, nc))


def stamp_dense_comp(lb_grp: np.ndarray, vis_g: np.ndarray, leg_id: np.ndarray, edge_leg_blocked: np.ndarray, r0: int, c0: int, smooth_r: int, collect_fn, stamp_fn) -> None:
    if vis_g[r0, c0]:
        return
    comp = collect_fn(lb_grp, vis_g, r0, c0)
    ids = {leg_id[rr, cc] for rr, cc in comp}
    ids.discard(0)
    if len(ids) >= 6:
        stamp_fn(edge_leg_blocked, comp, smooth_r)


def apply_filled_holes(free: np.ndarray, wall_occ: np.ndarray, cleared_live: np.ndarray, filled: np.ndarray) -> None:
    if np.any(filled):
        wall_occ |= filled
        free &= ~filled
        cleared_live &= ~filled


def save_alcove_owner(out: dict, zid, expandable: np.ndarray, owner: np.ndarray, zi: int) -> None:
    am = expandable & (owner == zi)
    if np.any(am):
        out[zid] = am
