# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Rigid furniture island extraction, live reconciliation, and static map commits."""

from collections import deque
import os

import numpy as np
from PIL import Image


from furniture_island_match import (  # noqa: F401
    _accept_shift,
    _collect_shifted_islands,
    _eval_island_pose,
    _has_local_evidence,
    _match_island_pose,
    _rotate_rc_cells,
    _scan_shift_window,
    _search_island_angle,
    _shift_bounds,
)
from grid_ops import area_cells_for_m2, cells_for_m, dilate_8


def _flood_exterior_unknown(unknown: np.ndarray) -> np.ndarray:
    """Flood-fill unknown cells connected to the map border."""
    h, w = unknown.shape
    border = np.zeros((h, w), dtype=bool)
    border[0, :] = True
    border[-1, :] = True
    border[:, 0] = True
    border[:, -1] = True
    ext_unk = np.zeros((h, w), dtype=bool)
    sy, sx = np.where(unknown & border)
    if sy.size == 0:
        return ext_unk
    q = deque(zip(sy.tolist(), sx.tolist()))
    ext_unk[sy, sx] = True
    while q:
        cr, cc = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < h and 0 <= nc < w and unknown[nr, nc] and not ext_unk[nr, nc]:
                ext_unk[nr, nc] = True
                q.append((nr, nc))
    return ext_unk


def _extract_boundary_cells(cells: np.ndarray, h: int, w: int) -> np.ndarray:
    """Return subset of `cells` that have at least one 4-neighbor outside the island."""
    mask = np.zeros((h, w), dtype=bool)
    rs, cs = cells[:, 0], cells[:, 1]
    mask[rs, cs] = True
    is_bnd = np.zeros(len(cells), dtype=bool)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = rs + dr, cs + dc
        oob = (nr < 0) | (nr >= h) | (nc < 0) | (nc >= w)
        inb = ~oob
        is_bnd |= oob
        if np.any(inb):
            is_bnd[inb] |= ~mask[nr[inb], nc[inb]]
    return cells[is_bnd]


def _neighbors_8(cr: int, cc: int, h: int, w: int):
    for dr in (-1, 0, 1):
        nr = cr + dr
        if 0 <= nr < h:
            for dc in (-1, 0, 1):
                nc = cc + dc
                if (dr != 0 or dc != 0) and 0 <= nc < w:
                    yield nr, nc


def _collect_component(
    solid: np.ndarray, vis: np.ndarray, near_ext: np.ndarray, r0: int, c0: int
) -> tuple:
    """8-connected BFS component collector returning (cells, touches_ext)."""
    h, w = solid.shape
    comp = []
    touches_ext = False
    q = deque([(r0, c0)])
    vis[r0, c0] = True
    while q:
        cr, cc = q.popleft()
        comp.append((cr, cc))
        touches_ext = touches_ext or bool(near_ext[cr, cc])
        for nr, nc in _neighbors_8(cr, cc, h, w):
            if solid[nr, nc] and not vis[nr, nc]:
                vis[nr, nc] = True
                q.append((nr, nc))
    return comp, touches_ext


def extract_furniture_islands(smap: dict, min_cells: int = None, max_cells: int = None) -> list:
    """Extract interior movable furniture islands from a static map dictionary."""
    occ = smap.get("occ")
    free = smap.get("free")
    if occ is None or free is None:
        return []
    h, w = int(smap["h"]), int(smap["w"])
    res = float(smap.get("res", 0.05))
    lo_c = area_cells_for_m2(0.05, res, min_cells=20) if min_cells is None else int(min_cells)
    hi_c = area_cells_for_m2(1.75, res, min_cells=700) if max_cells is None else int(max_cells)
    unknown = (~occ) & (~free)
    ext_unk = _flood_exterior_unknown(unknown)
    border = np.zeros((h, w), dtype=bool)
    border[0, :] = True
    border[-1, :] = True
    border[:, 0] = True
    border[:, -1] = True
    near_ext = dilate_8(ext_unk | border, cells_for_m(0.15, res, min_cells=3))
    solid = occ | (unknown & (~ext_unk))
    vis = np.zeros((h, w), dtype=bool)
    islands = []
    ys, xs = np.where(solid)
    for r0, c0 in zip(ys.tolist(), xs.tolist()):
        if vis[r0, c0]:
            continue
        comp, touches_ext = _collect_component(solid, vis, near_ext, int(r0), int(c0))
        if (not touches_ext) and lo_c <= len(comp) <= hi_c:
            cells = np.asarray(comp, dtype=np.int32)
            islands.append({
                "id": len(islands),
                "cells": cells,
                "boundary": _extract_boundary_cells(cells, h, w),
                "area": int(len(comp)),
            })
    return islands


def _paint_canonical_island(arr: np.ndarray, cells: np.ndarray, boundary: np.ndarray):
    """Paint a furniture island in canonical map format: 205 interior + 1-cell 0 border."""
    arr[cells[:, 0], cells[:, 1]] = 205
    if boundary is not None and len(boundary) > 0:
        arr[boundary[:, 0], boundary[:, 1]] = 0


def match_island_shift(
    island: dict,
    hit_mask: np.ndarray,
    hit_near: np.ndarray,
    free_mask: np.ndarray,
    structural_mask: np.ndarray,
    max_shift: int = 9,
    min_gain: float = 6.0,
    static_hit_counts: np.ndarray = None,
    res: float = 0.05,
) -> tuple:
    """Find best rigid integer translation (dr, dc) explaining live observations."""
    bdr, bdc, _bang, gain, bnh, bfc, _bc, _bb = _match_island_pose(
        island, hit_mask, hit_near, free_mask, structural_mask,
        max_shift=max_shift, min_gain=min_gain, static_hit_counts=static_hit_counts, res=res,
    )
    return (int(bdr), int(bdc), float(gain), int(bnh), int(bfc))


def is_island_removed(island: dict, hit_near: np.ndarray, free_mask: np.ndarray) -> bool:
    """Disabled by policy: static furniture islands are shifted, never deleted."""
    return False


def _base_array(smap: dict) -> np.ndarray:
    arr = smap.get("arr")
    if arr is not None:
        return np.array(arr, dtype=np.uint8, copy=True)
    return np.where(smap["occ"], 0, np.where(smap["free"], 254, 205)).astype(np.uint8)


def mask_clearable_by_lidar_layer(interior_clearable: np.ndarray, maps_dir: str) -> np.ndarray:
    """Exclude static passthrough furniture (free in map_lidar.pgm) from LIDAR clearing/shifts."""
    if not maps_dir:
        return interior_clearable
    lidar_pgm = os.path.join(maps_dir, "map_lidar.pgm")
    if not os.path.exists(lidar_pgm):
        return interior_clearable
    try:
        with open(lidar_pgm, "rb") as lfp:
            with Image.open(lfp) as lim:
                larr = np.array(lim.convert("L"))
        if larr.shape == interior_clearable.shape:
            return interior_clearable & (larr < 230)
    except Exception:
        pass
    return interior_clearable


def _wall_add_guard(structural_mask: np.ndarray, occ_structural, free_wall: np.ndarray) -> np.ndarray:
    if occ_structural is not None and np.any(free_wall & occ_structural):
        return dilate_8(occ_structural & (~free_wall), 2)
    return structural_mask


def locked_shift_sig(locked_islands: dict) -> tuple:
    """Return a hashable signature of confirmed shifted furniture landmarks."""
    if not locked_islands:
        return ()
    return tuple(sorted(
        (int(e["id"]), int(e["dr"]), int(e["dc"]), round(float(e["deg"]), 1))
        for e in locked_islands.values()
        if e.get("shifted")
    ))


def _clear_lidar_old_cells(occ, free, arr, shifted_entries: list, pm):
    h, w = occ.shape
    for e in shifted_entries:
        ro, co = e["old_cells"][:, 0], e["old_cells"][:, 1]
        inb = (ro >= 0) & (ro < h) & (co >= 0) & (co < w)
        ro, co = ro[inb], co[inb]
        keep = (~pm[ro, co]) if pm is not None else slice(None)
        occ[ro[keep], co[keep]], free[ro[keep], co[keep]] = False, True
        if arr is not None:
            arr[ro[keep], co[keep]] = 254


def _paint_lidar_new_bnds(occ, free, arr, shifted_entries: list):
    h, w = occ.shape
    for e in shifted_entries:
        br, bc = e["boundary"][:, 0], e["boundary"][:, 1]
        inb = (br >= 0) & (br < h) & (bc >= 0) & (bc < w)
        occ[br[inb], bc[inb]], free[br[inb], bc[inb]] = True, False
        if arr is not None:
            arr[br[inb], bc[inb]] = 0


def apply_locked_islands_to_lidar_smap(base_lidar_smap: dict, locked_islands: dict, dist_fn, protect_mask: np.ndarray = None) -> tuple:
    """Overlay confirmed shifted furniture landmarks onto a copy of the LIDAR localization map."""
    lsig = locked_shift_sig(locked_islands)
    if not lsig:
        return base_lidar_smap, ()
    occ, free = base_lidar_smap["occ"].copy(), base_lidar_smap["free"].copy()
    arr = base_lidar_smap["arr"].copy() if base_lidar_smap.get("arr") is not None else None
    pm = protect_mask if (protect_mask is not None and protect_mask.shape == occ.shape) else None
    shifted_entries = [e for e in locked_islands.values() if e.get("shifted")]
    _clear_lidar_old_cells(occ, free, arr, shifted_entries, pm)
    _paint_lidar_new_bnds(occ, free, arr, shifted_entries)
    out = dict(base_lidar_smap)
    out["occ"], out["free"] = occ, free
    if arr is not None:
        out["arr"] = arr
    out["dist_map"] = dist_fn(occ, float(base_lidar_smap["res"]))
    return out, lsig


def reconcile_furniture_map(
    smap: dict,
    islands: list,
    log_odds: np.ndarray,
    structural_mask: np.ndarray,
    occ_structural,
    interior_clearable: np.ndarray,
    wall_clearable=None,
    wall_unk=None,
    max_shift: int = None,
    min_gain: float = 6.0,
    static_hit_counts: np.ndarray = None,
    live_clear_unmatched: bool = False,
    open_floor_free: np.ndarray = None,
    locked_islands: dict = None,
    lock_candidates: dict = None,
) -> dict:
    """Reconcile static furniture islands against live log-odds without deleting or bloating."""
    h, w = int(smap["h"]), int(smap["w"])
    res = float(smap.get("res", 0.05))
    eff_shift = cells_for_m(0.45, res, min_cells=9) if max_shift is None else int(max_shift)
    hit_mask = log_odds >= 2.2
    hit_near = dilate_8(hit_mask, cells_for_m(0.05, res, min_cells=1))
    free_int = interior_clearable & (log_odds <= -1.8)
    # Never punch holes through static structural walls via LIDAR penetration.
    free_wall = np.zeros((h, w), dtype=bool)
    free_mask = free_int
    open_floor_unhit = (open_floor_free & smap["free"] & (~hit_near)) if (open_floor_free is not None and open_floor_free.shape == (h, w)) else None

    out_arr = _base_array(smap)
    shifted, protected, shifted_occ, absorbed_hits = _collect_shifted_islands(
        islands, hit_mask, hit_near, free_mask, structural_mask, h, w,
        max_shift=eff_shift, min_gain=min_gain, static_hit_counts=static_hit_counts, res=res,
        open_floor_unhit=open_floor_unhit, locked_islands=locked_islands, lock_candidates=lock_candidates,
    )

    # Two-pass canonical update: clear all vacated footprints first, then paint shifted islands
    clr_val = 255 if live_clear_unmatched else 254
    for sh in shifted:
        ro, co = sh["old_cells"][:, 0], sh["old_cells"][:, 1]
        out_arr[ro, co] = clr_val
    for sh in shifted:
        _paint_canonical_island(out_arr, sh["new_cells"], sh["new_boundary"])

    out_arr[free_int & (~protected)] = clr_val
    # Protected static furniture islands are moved rigidly, never eroded cell-by-cell by LIDAR rays.
    guard = _wall_add_guard(structural_mask, occ_structural, free_wall)
    # Quantizes to 2 cells (10 cm) on 5 cm maps and 4 cells (8 cm) on 2 cm maps; close/bumper hits still bypass.
    protected_halo = dilate_8(protected, cells_for_m(0.08, res, min_cells=2)) if np.any(protected) else protected
    extra_added = (~guard) & (~protected_halo) & smap["free"] & hit_mask & (~absorbed_hits)
    out_arr[extra_added] = 0
    if wall_unk is not None and np.any(free_wall):
        rev_hits = wall_unk & dilate_8(free_wall, 2) & hit_mask
        out_arr[rev_hits] = 0

    added_mask = (~smap["occ"]) & (out_arr < 100)
    cleared_mask = (~smap["free"]) & (out_arr >= 230)
    return {
        "arr": out_arr,
        "added_mask": added_mask,
        "cleared_mask": cleared_mask,
        "shifted_occ": shifted_occ,
        "shifted_islands": shifted,
        "removed_islands": [],
        "absorbed_hits": absorbed_hits,
    }


def _atomic_save_pgm(path: str, arr: np.ndarray):
    tmp = f"{path}.tmp.{os.getpid()}.pgm"
    Image.fromarray(arr, mode="L").save(tmp, format="PPM")
    os.replace(tmp, path)


def _apply_commit_edits(arr: np.ndarray, shifted: list) -> bool:
    if not shifted:
        return False
    for sh in shifted:
        ro, co = sh["old_cells"][:, 0], sh["old_cells"][:, 1]
        arr[ro, co] = 254
    for sh in shifted:
        _paint_canonical_island(arr, sh["new_cells"], sh["new_boundary"])
    return True


def _commit_target_paths(map_pgm: str, display_pgm: str, lidar_pgm: str = None) -> list:
    targets = [p for p in (map_pgm, display_pgm) if p]
    if lidar_pgm and os.path.exists(lidar_pgm):
        targets.append(lidar_pgm)
    dedup = list(dict.fromkeys(targets))
    if map_pgm == "/data/maps/map.pgm" and os.path.isdir("/homeassistant/neato_nav2"):
        names = ["map.pgm", "map_display.pgm"]
        if lidar_pgm and os.path.exists(lidar_pgm):
            names.append("map_lidar.pgm")
        for name in names:
            mirror = os.path.join("/homeassistant/neato_nav2", name)
            if mirror not in dedup:
                dedup.append(mirror)
    return dedup


def _commit_single_target(path: str, map_pgm: str, expected_shape: tuple, shifted: list) -> bool:
    src = path if os.path.exists(path) else (map_pgm if os.path.exists(map_pgm) else None)
    if not src:
        return False
    with open(src, "rb") as _fp:
        with Image.open(_fp) as im:
            cur_arr = np.array(im.convert("L"), dtype=np.uint8, copy=True)
    if cur_arr.shape != expected_shape or not _apply_commit_edits(cur_arr, shifted):
        return False
    _atomic_save_pgm(path, cur_arr)
    return True


def commit_furniture_updates_to_static(
    map_pgm: str,
    display_pgm: str,
    smap: dict,
    islands: list,
    log_odds: np.ndarray,
    structural_mask: np.ndarray,
    occ_structural,
    interior_clearable: np.ndarray,
    wall_clearable=None,
    wall_unk=None,
    static_hit_counts: np.ndarray = None,
    lidar_pgm: str = None,
    open_floor_free: np.ndarray = None,
    locked_islands: dict = None,
) -> dict:
    """Commit verified rigid shifts of existing furniture islands to canonical static maps."""
    rec = reconcile_furniture_map(
        smap, islands, log_odds, structural_mask, occ_structural,
        interior_clearable, wall_clearable=wall_clearable, wall_unk=wall_unk,
        max_shift=None, min_gain=8.0, static_hit_counts=static_hit_counts,
        live_clear_unmatched=False, open_floor_free=open_floor_free, locked_islands=locked_islands,
    )
    shifted = rec["shifted_islands"]
    if not shifted:
        return {"committed": False, "shifted": 0, "removed": 0, "added_clusters": 0, "cleared_alcove_cells": 0}

    expected_shape = (int(smap["h"]), int(smap["w"]))
    changed_any = False
    for path in _commit_target_paths(map_pgm, display_pgm, lidar_pgm=lidar_pgm):
        if _commit_single_target(path, map_pgm, expected_shape, shifted):
            changed_any = True

    return {
        "committed": changed_any,
        "shifted": len(shifted),
        "removed": 0,
        "added_clusters": 0,
        "cleared_alcove_cells": 0,
    }
