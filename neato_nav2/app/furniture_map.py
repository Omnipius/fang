# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Rigid furniture island extraction, live reconciliation, and static map commits."""

from collections import deque
import os

import numpy as np
from PIL import Image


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


def _has_local_evidence(
    cells: np.ndarray, hit_mask: np.ndarray, free_mask: np.ndarray, max_shift: int
) -> bool:
    h, w = hit_mask.shape
    r0 = max(0, int(np.min(cells[:, 0])) - max_shift)
    r1 = min(h, int(np.max(cells[:, 0])) + max_shift + 1)
    c0 = max(0, int(np.min(cells[:, 1])) - max_shift)
    c1 = min(w, int(np.max(cells[:, 1])) + max_shift + 1)
    return bool(np.any(hit_mask[r0:r1, c0:c1]) or np.any(free_mask[r0:r1, c0:c1]))


def _paint_canonical_island(arr: np.ndarray, cells: np.ndarray, boundary: np.ndarray):
    """Paint a furniture island in canonical map format: 205 interior + 1-cell 0 border."""
    arr[cells[:, 0], cells[:, 1]] = 205
    if boundary is not None and len(boundary) > 0:
        arr[boundary[:, 0], boundary[:, 1]] = 0


def _shift_bounds(rs: np.ndarray, cs: np.ndarray, h: int, w: int, max_shift: int) -> tuple:
    r_lo = max(-max_shift, -int(np.min(rs)))
    r_hi = min(max_shift, (h - 1) - int(np.max(rs)))
    c_lo = max(-max_shift, -int(np.min(cs)))
    c_hi = min(max_shift, (w - 1) - int(np.max(cs)))
    return r_lo, r_hi, c_lo, c_hi


def _accept_shift(bdr: int, bdc: int, bangle: float, gain: float, min_gain: float, fc_0: int, n_bnd: int, bnh: int, near_0: int) -> bool:
    if (bdr, bdc) == (0, 0) and abs(bangle) < 1e-3:
        return False
    if gain < float(min_gain):
        return False
    min_fc = max(3, int(0.08 * n_bnd))
    if fc_0 < min_fc:
        return False
    return not (fc_0 < 2 and bnh < near_0 + 5)


def _rotate_rc_cells(cells: np.ndarray, cr: float, cc: float, deg: float, h: int, w: int) -> np.ndarray:
    if abs(deg) < 1e-3:
        return cells
    rad = np.deg2rad(deg)
    ca, sa = float(np.cos(rad)), float(np.sin(rad))
    dr = cells[:, 0].astype(np.float32) - cr
    dc = cells[:, 1].astype(np.float32) - cc
    nr = np.rint(cr + dr * ca - dc * sa).astype(np.int32)
    nc = np.rint(cc + dr * sa + dc * ca).astype(np.int32)
    ok = (nr >= 0) & (nr < h) & (nc >= 0) & (nc < w)
    pts = np.column_stack([nr[ok], nc[ok]])
    return np.unique(pts, axis=0) if len(pts) else cells[:0]


def _eval_island_pose(dr: int, dc: int, deg: float, r_cells: np.ndarray, r_bnd: np.ndarray, hit_mask, hit_near, free_mask, structural_mask, min_nh: int, max_fc: int, orig_bnd_n: int = 0):
    h, w = hit_mask.shape
    srs, scs = r_cells[:, 0] + dr, r_cells[:, 1] + dc
    sbr, sbc = r_bnd[:, 0] + dr, r_bnd[:, 1] + dc
    if np.any(srs < 0) or np.any(srs >= h) or np.any(scs < 0) or np.any(scs >= w) or np.any(structural_mask[srs, scs]):
        return None
    fc = int(np.sum(free_mask[srs, scs]))
    if fc > max_fc:
        return None
    # Normalize boundary hits by orig_bnd_n so rotated stairstep boundaries don't get free points.
    scale = (float(orig_bnd_n) / max(1, len(r_bnd))) if orig_bnd_n > 0 else 1.0
    nh = int(np.sum(hit_near[sbr, sbc]))
    if nh * scale < min_nh:
        return None
    eh = int(np.sum(hit_mask[sbr, sbc]))
    rot_pen = 4.0 if abs(deg) > 1e-3 else 0.0
    score = (1.5 * nh + 0.5 * eh) * scale - 2.5 * fc - 0.15 * (abs(dr) + abs(dc)) - rot_pen
    return (dr, dc, deg, score, nh, fc, np.column_stack([srs, scs]), np.column_stack([sbr, sbc]))


def _scan_shift_window(r_lo, r_hi, c_lo, c_hi, step, deg, r_cells, r_bnd, hit_mask, hit_near, free_mask, structural_mask, min_nh, max_fc, orig_bnd_n, best=None):
    for dr in range(r_lo, r_hi + 1, step):
        for dc in range(c_lo, c_hi + 1, step):
            if dr == 0 and dc == 0 and abs(deg) < 1e-3:
                continue
            cand = _eval_island_pose(dr, dc, deg, r_cells, r_bnd, hit_mask, hit_near, free_mask, structural_mask, min_nh, max_fc, orig_bnd_n=orig_bnd_n)
            if cand is not None and (best is None or cand[3] > best[3]):
                best = cand
    return best


def _search_island_angle(deg: float, cells: np.ndarray, orig_bnd: np.ndarray, cr: float, cc: float, hit_mask, hit_near, free_mask, structural_mask, max_shift: int, min_nh: int, max_fc: int):
    h, w = hit_mask.shape
    r_cells = _rotate_rc_cells(cells, cr, cc, deg, h, w)
    if len(r_cells) == 0:
        return None
    r_bnd = _extract_boundary_cells(r_cells, h, w) if abs(deg) > 1e-3 else orig_bnd
    r_lo, r_hi, c_lo, c_hi = _shift_bounds(r_cells[:, 0], r_cells[:, 1], h, w, max_shift)
    step = 2 if max_shift > 10 else 1
    best = _scan_shift_window(r_lo, r_hi, c_lo, c_hi, step, deg, r_cells, r_bnd, hit_mask, hit_near, free_mask, structural_mask, min_nh, max_fc, len(orig_bnd))
    if step == 2 and best is not None:
        br0, bc0 = best[0], best[1]
        best = _scan_shift_window(max(r_lo, br0 - 2), min(r_hi, br0 + 2), max(c_lo, bc0 - 2), min(c_hi, bc0 + 2), 1, deg, r_cells, r_bnd, hit_mask, hit_near, free_mask, structural_mask, min_nh, max_fc, len(orig_bnd), best=best)
    return best


def _match_island_pose(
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
    """Find best rigid translation + small rotation; returns (dr, dc, deg, gain, nh, fc, new_cells, new_bnd)."""
    cells = island["cells"]
    orig_bnd = island["boundary"]
    if not _has_local_evidence(cells, hit_mask, free_mask, max_shift):
        return (0, 0, 0.0, 0.0, 0, 0, cells, orig_bnd)
    h, w = hit_mask.shape
    scale = float(res) / 0.05
    rs, cs, br, bc = cells[:, 0], cells[:, 1], orig_bnd[:, 0], orig_bnd[:, 1]
    static_ok = (static_hit_counts[br, bc] >= 2) if (static_hit_counts is not None and static_hit_counts.shape == (h, w)) else False
    exact_0, near_0 = int(np.sum(hit_mask[br, bc] | static_ok)), int(np.sum(hit_near[br, bc] | static_ok))
    fc_0 = int(np.sum(free_mask[rs, cs]))
    score_0 = 1.5 * near_0 + 0.5 * exact_0 - 2.5 * fc_0
    min_nh, max_fc = max(6, int(0.18 * len(br))), max(2, int(0.08 * int(island["area"])))
    best = (0, 0, 0.0, score_0, near_0, fc_0, cells, orig_bnd)
    rot_cap = area_cells_for_m2(0.625, res, min_cells=250)
    angles = (0.0, -15.0, -7.5, 7.5, 15.0) if int(island["area"]) <= rot_cap else (0.0,)
    cr, cc = float(np.mean(rs)), float(np.mean(cs))
    for deg in angles:
        cand = _search_island_angle(deg, cells, orig_bnd, cr, cc, hit_mask, hit_near, free_mask, structural_mask, max_shift, min_nh, max_fc)
        if cand is not None and cand[3] > best[3]:
            best = cand
    bdr, bdc, bang, bscore, bnh, bfc, bcells, bbnd = best
    gain = float(bscore - score_0) * scale
    if not _accept_shift(bdr, bdc, bang, gain, min_gain, fc_0, len(br), bnh, near_0):
        return (0, 0, 0.0, 0.0, near_0, fc_0, cells, orig_bnd)
    return (int(bdr), int(bdc), float(bang), gain, int(bnh), int(bfc), bcells, bbnd)


def match_island_shift(
    island: dict,
    hit_mask: np.ndarray,
    hit_near: np.ndarray,
    free_mask: np.ndarray,
    structural_mask: np.ndarray,
    max_shift: int = 9,
    min_gain: float = 6.0,
    static_hit_counts: np.ndarray = None,
) -> tuple:
    """Find best rigid integer translation (dr, dc) explaining live observations."""
    bdr, bdc, _bang, gain, bnh, bfc, _bc, _bb = _match_island_pose(
        island, hit_mask, hit_near, free_mask, structural_mask,
        max_shift=max_shift, min_gain=min_gain, static_hit_counts=static_hit_counts,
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


def _wall_add_guard(structural_mask: np.ndarray, occ_structural, free_wall: np.ndarray) -> np.ndarray:
    if occ_structural is not None and np.any(free_wall & occ_structural):
        return dilate_8(occ_structural & (~free_wall), 2)
    return structural_mask


def _collect_shifted_islands(
    islands: list,
    hit_mask: np.ndarray,
    hit_near: np.ndarray,
    free_mask: np.ndarray,
    structural_mask: np.ndarray,
    h: int,
    w: int,
    max_shift: int = 9,
    min_gain: float = 6.0,
    static_hit_counts: np.ndarray = None,
    res: float = 0.05,
) -> tuple:
    """Match non-overlapping rigid island shifts; returns (shifted, protected, shifted_occ, absorbed)."""
    shifted = []
    protected = np.zeros((h, w), dtype=bool)
    shifted_occ = np.zeros((h, w), dtype=bool)
    absorbed = np.zeros((h, w), dtype=bool)
    occupied_by_shifted = np.zeros((h, w), dtype=bool)

    for island in islands:
        r0, c0 = island["cells"][:, 0], island["cells"][:, 1]
        dr, dc, deg, gain, _, _, new_cells, new_bnd = _match_island_pose(
            island, hit_mask, hit_near, free_mask, structural_mask,
            max_shift=max_shift, min_gain=min_gain, static_hit_counts=static_hit_counts, res=res,
        )
        r1, c1 = new_cells[:, 0], new_cells[:, 1]
        moved = (dr, dc) != (0, 0) or abs(deg) > 1e-3
        if moved and len(r1) > 0 and not np.any(occupied_by_shifted[r1, c1]):
            occupied_by_shifted[r1, c1] = True
            protected[r1, c1] = True
            shifted_occ[r1, c1] = True
            halo = np.zeros((h, w), dtype=bool)
            halo[r1, c1] = True
            absorbed |= dilate_8(halo, 1)
            shifted.append({
                "id": island["id"],
                "dr": int(dr),
                "dc": int(dc),
                "deg": float(deg),
                "gain": float(gain),
                "old_cells": island["cells"],
                "new_cells": new_cells,
                "new_boundary": new_bnd,
            })
        else:
            protected[r0, c0] = True
    return shifted, protected, shifted_occ, absorbed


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
) -> dict:
    """Reconcile static furniture islands against live log-odds without deleting or bloating."""
    h, w = int(smap["h"]), int(smap["w"])
    res = float(smap.get("res", 0.05))
    eff_shift = cells_for_m(0.45, res, min_cells=9) if max_shift is None else int(max_shift)
    hit_mask = log_odds >= 2.2
    hit_near = dilate_8(hit_mask, cells_for_m(0.05, res, min_cells=1))
    free_int = interior_clearable & (log_odds <= -1.8)
    free_wall = (wall_clearable & (log_odds <= -2.6)) if wall_clearable is not None else np.zeros((h, w), dtype=bool)
    free_mask = free_int | free_wall

    out_arr = _base_array(smap)
    shifted, protected, shifted_occ, absorbed_hits = _collect_shifted_islands(
        islands, hit_mask, hit_near, free_mask, structural_mask, h, w,
        max_shift=eff_shift, min_gain=min_gain, static_hit_counts=static_hit_counts, res=res,
    )

    # Two-pass canonical update: clear all vacated footprints first, then paint shifted islands
    clr_val = 255 if live_clear_unmatched else 254
    for sh in shifted:
        ro, co = sh["old_cells"][:, 0], sh["old_cells"][:, 1]
        out_arr[ro, co] = clr_val
    for sh in shifted:
        _paint_canonical_island(out_arr, sh["new_cells"], sh["new_boundary"])

    out_arr[free_int & (~protected)] = clr_val
    out_arr[free_wall & (~protected)] = clr_val
    if live_clear_unmatched:
        # Live-only clearing of strongly ray-pierced unmatched furniture avoids double-wide ghosts.
        pierced = interior_clearable & (~structural_mask) & (log_odds <= -2.5) & (~shifted_occ)
        out_arr[pierced] = 255

    guard = _wall_add_guard(structural_mask, occ_structural, free_wall)
    extra_added = (~guard) & smap["free"] & hit_mask & (~absorbed_hits)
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
) -> dict:
    """Commit verified rigid shifts of existing furniture islands to canonical static maps."""
    rec = reconcile_furniture_map(
        smap, islands, log_odds, structural_mask, occ_structural,
        interior_clearable, wall_clearable=wall_clearable, wall_unk=wall_unk,
        max_shift=None, min_gain=8.0, static_hit_counts=static_hit_counts,
        live_clear_unmatched=False,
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
