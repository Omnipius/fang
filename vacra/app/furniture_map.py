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
from grid_ops import area_cells_for_m2, cells_for_m, dilate_8, extract_boundary_cells


def _unk_nbr_valid(unknown: np.ndarray, ext_unk: np.ndarray, nr: int, nc: int, h: int, w: int) -> bool:
    return 0 <= nr < h and 0 <= nc < w and bool(unknown[nr, nc]) and not bool(ext_unk[nr, nc])


def _maybe_enqueue_unk(unknown: np.ndarray, ext_unk: np.ndarray, q: deque, nr: int, nc: int, h: int, w: int):
    if _unk_nbr_valid(unknown, ext_unk, nr, nc, h, w):
        ext_unk[nr, nc] = True
        q.append((nr, nc))


def _enqueue_unk_nbrs(unknown: np.ndarray, ext_unk: np.ndarray, q: deque, cr: int, cc: int, h: int, w: int):
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        _maybe_enqueue_unk(unknown, ext_unk, q, cr + dr, cc + dc, h, w)


def _flood_exterior_unknown(unknown: np.ndarray) -> np.ndarray:
    """Flood-fill unknown cells connected to the map border."""
    h, w = unknown.shape
    border = np.zeros((h, w), dtype=bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    ext_unk = np.zeros((h, w), dtype=bool)
    sy, sx = np.nonzero(unknown & border)
    if sy.size == 0:
        return ext_unk
    q = deque(zip(sy.tolist(), sx.tolist()))
    ext_unk[sy, sx] = True
    while q:
        cr, cc = q.popleft()
        _enqueue_unk_nbrs(unknown, ext_unk, q, cr, cc, h, w)
    return ext_unk


def _extract_boundary_cells(cells: np.ndarray, h: int, w: int) -> np.ndarray:
    """Return subset of `cells` that have at least one 4-neighbor outside the island."""
    return extract_boundary_cells(cells, h, w)


_OFFS_8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def _neighbors_8(cr: int, cc: int, h: int, w: int):
    return [(cr + dr, cc + dc) for dr, dc in _OFFS_8 if 0 <= cr + dr < h and 0 <= cc + dc < w]


def _maybe_enqueue_solid(solid: np.ndarray, vis: np.ndarray, q: deque, nr: int, nc: int):
    if solid[nr, nc] and not vis[nr, nc]:
        vis[nr, nc] = True
        q.append((nr, nc))


def _enqueue_solid_nbrs(solid: np.ndarray, vis: np.ndarray, q: deque, cr: int, cc: int, h: int, w: int):
    for nr, nc in _neighbors_8(cr, cc, h, w):
        _maybe_enqueue_solid(solid, vis, q, nr, nc)


def _collect_component(
    solid: np.ndarray, vis: np.ndarray, near_ext: np.ndarray, r0: int, c0: int
) -> tuple:
    """8-connected BFS component collector returning (cells, touches_ext)."""
    h, w = solid.shape
    comp, touches_ext, q = [], False, deque([(r0, c0)])
    vis[r0, c0] = True
    while q:
        cr, cc = q.popleft()
        comp.append((cr, cc))
        touches_ext = touches_ext or bool(near_ext[cr, cc])
        _enqueue_solid_nbrs(solid, vis, q, cr, cc, h, w)
    return comp, touches_ext


def _border_ext_halo(ext_unk: np.ndarray, h: int, w: int, res: float) -> np.ndarray:
    border = np.zeros((h, w), dtype=bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    return dilate_8(ext_unk | border, cells_for_m(0.15, res, min_cells=3))


def _island_area_bounds(res: float, min_cells, max_cells) -> tuple:
    return (
        area_cells_for_m2(0.05, res, min_cells=20) if min_cells is None else int(min_cells),
        area_cells_for_m2(1.75, res, min_cells=700) if max_cells is None else int(max_cells),
    )


def _maybe_append_island(islands: list, solid: np.ndarray, vis: np.ndarray, near_ext: np.ndarray, r0: int, c0: int, h: int, w: int, lo_c: int, hi_c: int):
    if vis[r0, c0]:
        return
    comp, touches_ext = _collect_component(solid, vis, near_ext, int(r0), int(c0))
    if (not touches_ext) and lo_c <= len(comp) <= hi_c:
        cells = np.asarray(comp, dtype=np.int32)
        islands.append({"id": len(islands), "cells": cells, "boundary": _extract_boundary_cells(cells, h, w), "area": int(len(comp))})


def extract_furniture_islands(smap: dict, min_cells: int = None, max_cells: int = None) -> list:
    """Extract interior movable furniture islands from a static map dictionary."""
    occ, free = smap.get("occ"), smap.get("free")
    if occ is None or free is None:
        return []
    h, w, res = int(smap["h"]), int(smap["w"]), float(smap.get("res", 0.05))
    lo_c, hi_c = _island_area_bounds(res, min_cells, max_cells)
    ext_unk = _flood_exterior_unknown((~occ) & (~free))
    near_ext, solid = _border_ext_halo(ext_unk, h, w, res), occ | (((~occ) & (~free)) & (~ext_unk))
    vis, islands = np.zeros((h, w), dtype=bool), []
    ys, xs = np.nonzero(solid)
    for r0, c0 in zip(ys.tolist(), xs.tolist()):
        _maybe_append_island(islands, solid, vis, near_ext, r0, c0, h, w, lo_c, hi_c)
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


def _clear_one_lidar_old(occ, free, arr, e: dict, pm, h: int, w: int):
    ro, co = e["old_cells"][:, 0], e["old_cells"][:, 1]
    inb = (ro >= 0) & (ro < h) & (co >= 0) & (co < w)
    ro, co = ro[inb], co[inb]
    keep = (~pm[ro, co]) if pm is not None else slice(None)
    occ[ro[keep], co[keep]], free[ro[keep], co[keep]] = False, True
    if arr is not None:
        arr[ro[keep], co[keep]] = 254


def _clear_lidar_old_cells(occ, free, arr, shifted_entries: list, pm):
    h, w = occ.shape
    for e in shifted_entries:
        _clear_one_lidar_old(occ, free, arr, e, pm, h, w)


def _paint_one_lidar_bnd(occ, free, arr, e: dict, h: int, w: int):
    br, bc = e["boundary"][:, 0], e["boundary"][:, 1]
    inb = (br >= 0) & (br < h) & (bc >= 0) & (bc < w)
    occ[br[inb], bc[inb]], free[br[inb], bc[inb]] = True, False
    if arr is not None:
        arr[br[inb], bc[inb]] = 0


def _paint_lidar_new_bnds(occ, free, arr, shifted_entries: list):
    h, w = occ.shape
    for e in shifted_entries:
        _paint_one_lidar_bnd(occ, free, arr, e, h, w)


def _copy_lidar_smap_arrays(base_lidar_smap: dict, protect_mask: np.ndarray) -> tuple:
    occ, free = base_lidar_smap["occ"].copy(), base_lidar_smap["free"].copy()
    arr = base_lidar_smap["arr"].copy() if base_lidar_smap.get("arr") is not None else None
    pm = protect_mask if (protect_mask is not None and protect_mask.shape == occ.shape) else None
    return occ, free, arr, pm


def _assemble_lidar_smap(base_lidar_smap: dict, occ, free, arr, dist_fn) -> dict:
    out = dict(base_lidar_smap)
    out["occ"], out["free"] = occ, free
    if arr is not None:
        out["arr"] = arr
    out["dist_map"] = dist_fn(occ, float(base_lidar_smap["res"]))
    return out


def apply_locked_islands_to_lidar_smap(base_lidar_smap: dict, locked_islands: dict, dist_fn, protect_mask: np.ndarray = None) -> tuple:
    """Overlay confirmed shifted furniture landmarks onto a copy of the LIDAR localization map."""
    lsig = locked_shift_sig(locked_islands)
    if not lsig:
        return base_lidar_smap, ()
    occ, free, arr, pm = _copy_lidar_smap_arrays(base_lidar_smap, protect_mask)
    shifted_entries = [e for e in locked_islands.values() if e.get("shifted")]
    _clear_lidar_old_cells(occ, free, arr, shifted_entries, pm)
    _paint_lidar_new_bnds(occ, free, arr, shifted_entries)
    return _assemble_lidar_smap(base_lidar_smap, occ, free, arr, dist_fn), lsig


def _apply_shifted_and_free(out_arr, shifted, clr_val, free_int, protected):
    for sh in shifted:
        out_arr[sh["old_cells"][:, 0], sh["old_cells"][:, 1]] = clr_val
    for sh in shifted:
        _paint_canonical_island(out_arr, sh["new_cells"], sh["new_boundary"])
    out_arr[free_int & (~protected)] = clr_val


def _apply_extra_hits(out_arr, smap, structural_mask, occ_structural, free_wall, protected, hit_mask, absorbed_hits, wall_unk, res):
    guard = _wall_add_guard(structural_mask, occ_structural, free_wall)
    protected_halo = dilate_8(protected, cells_for_m(0.08, res, min_cells=2)) if np.any(protected) else protected
    out_arr[(~guard) & (~protected_halo) & smap["free"] & hit_mask & (~absorbed_hits)] = 0
    if wall_unk is not None and np.any(free_wall):
        out_arr[wall_unk & dilate_8(free_wall, 2) & hit_mask] = 0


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
    h, w, res = int(smap["h"]), int(smap["w"]), float(smap.get("res", 0.05))
    eff_shift = cells_for_m(0.45, res, min_cells=9) if max_shift is None else int(max_shift)
    hit_mask = log_odds >= 2.2
    hit_near = dilate_8(hit_mask, cells_for_m(0.05, res, min_cells=1))
    free_int, free_wall = (interior_clearable & (log_odds <= -1.8)), np.zeros((h, w), dtype=bool)
    open_floor_unhit = (open_floor_free & smap["free"] & (~hit_near)) if (open_floor_free is not None and open_floor_free.shape == (h, w)) else None
    out_arr = _base_array(smap)
    shifted, protected, shifted_occ, absorbed_hits = _collect_shifted_islands(
        islands, hit_mask, hit_near, free_int, structural_mask, h, w,
        max_shift=eff_shift, min_gain=min_gain, static_hit_counts=static_hit_counts, res=res,
        open_floor_unhit=open_floor_unhit, locked_islands=locked_islands, lock_candidates=lock_candidates,
    )
    _apply_shifted_and_free(out_arr, shifted, 255 if live_clear_unmatched else 254, free_int, protected)
    _apply_extra_hits(out_arr, smap, structural_mask, occ_structural, free_wall, protected, hit_mask, absorbed_hits, wall_unk, res)
    return {
        "arr": out_arr, "added_mask": (~smap["occ"]) & (out_arr < 100),
        "cleared_mask": (~smap["free"]) & (out_arr >= 230),
        "shifted_occ": shifted_occ, "shifted_islands": shifted, "removed_islands": [],
        "absorbed_hits": absorbed_hits,
    }


def _rm_tmp_quiet(path: str) -> None:
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


def _atomic_save_pgm(path: str, arr: np.ndarray):
    from web.atomic_io import atomic_save_pgm
    atomic_save_pgm(path, arr)


def _apply_commit_edits(arr: np.ndarray, shifted: list) -> bool:
    if not shifted:
        return False
    for sh in shifted:
        ro, co = sh["old_cells"][:, 0], sh["old_cells"][:, 1]
        arr[ro, co] = 254
    for sh in shifted:
        _paint_canonical_island(arr, sh["new_cells"], sh["new_boundary"])
    return True


def _same_file_path(a: str, b: str) -> bool:
    from web.atomic_io import same_dir
    return same_dir(os.path.dirname(a) or ".", os.path.dirname(b) or ".") and os.path.normcase(os.path.basename(a)) == os.path.normcase(os.path.basename(b))


def _is_mirror_target_valid(map_pgm: str, ha_dir: str) -> bool:
    from web.atomic_io import same_dir
    from web.paths import active_paths, ha_mirror_root_available
    ok_root, _base = ha_mirror_root_available()
    if not (ha_dir and ok_root) or same_dir(ha_dir, os.path.dirname(map_pgm) or "."):
        return False
    return _same_file_path(map_pgm, active_paths()["map_pgm"])


def _ha_mirror_matches(map_pgm: str, ha_dir: str) -> bool:
    if not _is_mirror_target_valid(map_pgm, ha_dir):
        return False
    try:
        os.makedirs(ha_dir, exist_ok=True)
        return True
    except OSError:
        return False


def _sync_mirror_hash_after_commit(changed_any: bool, map_pgm: str) -> None:
    if not changed_any:
        return
    from web.paths import ha_floor_mirror_dir, write_mirror_hash
    ha_dir = ha_floor_mirror_dir()
    if _ha_mirror_matches(map_pgm, ha_dir):
        try:
            write_mirror_hash(os.path.dirname(map_pgm), ha_dir)
        except OSError:
            pass


def _ha_mirror_targets(map_pgm: str, has_lidar: bool) -> list:
    from web.paths import ha_floor_mirror_dir
    ha_dir = ha_floor_mirror_dir()
    if not _ha_mirror_matches(map_pgm, ha_dir):
        return []
    names = ("map.pgm", "map_display.pgm", "map_lidar.pgm") if has_lidar else ("map.pgm", "map_display.pgm")
    return [os.path.join(ha_dir, name) for name in names]


def _dedupe_abs_paths(paths: list) -> list:
    out, seen = [], set()
    for p in paths:
        ap = os.path.abspath(p)
        if ap not in seen:
            seen.add(ap)
            out.append(p)
    return out


def _local_commit_paths(map_pgm: str, display_pgm: str, lidar_pgm: str, has_lidar: bool) -> list:
    return [p for p in (map_pgm, display_pgm, lidar_pgm if has_lidar else None) if p]


def _mirror_only_set(paths: list, local_abs: set) -> set:
    return {p for p in paths if os.path.abspath(p) not in local_abs}


def _commit_target_paths(map_pgm: str, display_pgm: str, lidar_pgm: str = None) -> tuple:
    has_lidar = bool(lidar_pgm and os.path.exists(lidar_pgm))
    local = _local_commit_paths(map_pgm, display_pgm, lidar_pgm, has_lidar)
    local_abs = set(map(os.path.abspath, local))
    dedup = _dedupe_abs_paths(local + _ha_mirror_targets(map_pgm, has_lidar))
    return dedup, _mirror_only_set(dedup, local_abs)


def _try_commit_target(path: str, map_pgm: str, expected_shape: tuple, shifted: list, mirror_set: set) -> bool:
    if path not in mirror_set:
        return _commit_single_target(path, map_pgm, expected_shape, shifted)
    try:
        return _commit_single_target(path, map_pgm, expected_shape, shifted)
    except OSError:
        return False


def _pick_existing_src(path: str, map_pgm: str):
    if os.path.exists(path):
        return path
    return map_pgm if os.path.exists(map_pgm) else None


def _commit_single_target(path: str, map_pgm: str, expected_shape: tuple, shifted: list) -> bool:
    src = _pick_existing_src(path, map_pgm)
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
    targets, mirror_set = _commit_target_paths(map_pgm, display_pgm, lidar_pgm=lidar_pgm)
    changed_any = any([_try_commit_target(path, map_pgm, expected_shape, shifted, mirror_set) for path in targets])
    _sync_mirror_hash_after_commit(changed_any, map_pgm)
    return {"committed": changed_any, "shifted": len(shifted), "removed": 0, "added_clusters": 0, "cleared_alcove_cells": 0}
