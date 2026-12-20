# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Rigid furniture island extraction, live reconciliation, and static map commits."""

from collections import deque
import os

import numpy as np
from PIL import Image


def dilate_8(mask: np.ndarray, steps: int = 1) -> np.ndarray:
    """8-connected binary dilation for `steps` cells."""
    out = mask.copy()
    for _ in range(steps):
        p = np.pad(out, 1, constant_values=False)
        out = (
            p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
            | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:] | out
        )
    return out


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
        if near_ext[cr, cc]:
            touches_ext = True
        for dr in (-1, 0, 1):
            nr = cr + dr
            if nr < 0 or nr >= h:
                continue
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nc = cc + dc
                if 0 <= nc < w and solid[nr, nc] and not vis[nr, nc]:
                    vis[nr, nc] = True
                    q.append((nr, nc))
    return comp, touches_ext


def extract_furniture_islands(smap: dict, min_cells: int = 12, max_cells: int = 700) -> list:
    """Extract interior movable furniture islands from a static map dictionary."""
    occ = smap.get("occ")
    free = smap.get("free")
    if occ is None or free is None:
        return []
    h, w = int(smap["h"]), int(smap["w"])
    unknown = (~occ) & (~free)
    ext_unk = _flood_exterior_unknown(unknown)
    border = np.zeros((h, w), dtype=bool)
    border[0, :] = True
    border[-1, :] = True
    border[:, 0] = True
    border[:, -1] = True
    near_ext = dilate_8(ext_unk | border, 3)
    solid = occ | (unknown & (~ext_unk))
    vis = np.zeros((h, w), dtype=bool)
    islands = []
    ys, xs = np.where(solid)
    for r0, c0 in zip(ys.tolist(), xs.tolist()):
        if vis[r0, c0]:
            continue
        comp, touches_ext = _collect_component(solid, vis, near_ext, int(r0), int(c0))
        if (not touches_ext) and min_cells <= len(comp) <= max_cells:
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


def match_island_shift(
    island: dict,
    hit_mask: np.ndarray,
    hit_near: np.ndarray,
    free_mask: np.ndarray,
    structural_mask: np.ndarray,
    max_shift: int = 8,
) -> tuple:
    """Find best rigid integer translation (dr, dc) explaining live observations."""
    cells = island["cells"]
    if not _has_local_evidence(cells, hit_mask, free_mask, max_shift):
        return (0, 0, 0.0, 0, 0)
    h, w = hit_mask.shape
    rs, cs = cells[:, 0], cells[:, 1]
    br, bc = island["boundary"][:, 0], island["boundary"][:, 1]
    area = int(island["area"])
    min_r, max_r = int(np.min(rs)), int(np.max(rs))
    min_c, max_c = int(np.min(cs)), int(np.max(cs))

    exact_0 = int(np.sum(hit_mask[br, bc]))
    near_0 = int(np.sum(hit_near[br, bc]))
    fc_0 = int(np.sum(free_mask[rs, cs]))
    score_0 = 1.5 * near_0 + 0.5 * exact_0 - 2.5 * fc_0

    min_nh = max(4, int(0.12 * len(br)))
    max_fc = max(2, int(0.08 * area))
    best = (0, 0, score_0, near_0, fc_0)

    for dr in range(-max_shift, max_shift + 1):
        if min_r + dr < 0 or max_r + dr >= h:
            continue
        srs = rs + dr
        sbr = br + dr
        for dc in range(-max_shift, max_shift + 1):
            if (dr == 0 and dc == 0) or min_c + dc < 0 or max_c + dc >= w:
                continue
            scs = cs + dc
            if np.any(structural_mask[srs, scs]):
                continue
            fc = int(np.sum(free_mask[srs, scs]))
            if fc > max_fc:
                continue
            sbc = bc + dc
            nh = int(np.sum(hit_near[sbr, sbc]))
            if nh < min_nh:
                continue
            eh = int(np.sum(hit_mask[sbr, sbc]))
            score = 1.5 * nh + 0.5 * eh - 2.5 * fc - 0.15 * (abs(dr) + abs(dc))
            if score > best[2]:
                best = (dr, dc, score, nh, fc)

    bdr, bdc, bscore, bnh, bfc = best
    gain = float(bscore - score_0)
    if (bdr, bdc) == (0, 0):
        return (0, 0, 0.0, near_0, fc_0)
    if gain < 4.0 or (fc_0 < 2 and bnh < near_0 + 4):
        return (0, 0, 0.0, near_0, fc_0)
    return (int(bdr), int(bdc), gain, int(bnh), int(bfc))


def is_island_removed(island: dict, hit_near: np.ndarray, free_mask: np.ndarray) -> bool:
    """True if through-rays prove the static island is gone with almost no live hits."""
    rs, cs = island["cells"][:, 0], island["cells"][:, 1]
    if int(np.sum(hit_near[rs, cs])) > 1:
        return False
    return int(np.sum(free_mask[rs, cs])) >= max(4, int(0.45 * int(island["area"])))


def _base_array(smap: dict) -> np.ndarray:
    arr = smap.get("arr")
    if arr is not None:
        return np.array(arr, dtype=np.uint8, copy=True)
    return np.where(smap["occ"], 0, np.where(smap["free"], 254, 205)).astype(np.uint8)


def _wall_add_guard(structural_mask: np.ndarray, occ_structural, free_wall: np.ndarray) -> np.ndarray:
    if occ_structural is not None and np.any(free_wall & occ_structural):
        return dilate_8(occ_structural & (~free_wall), 2)
    return structural_mask


def reconcile_furniture_map(
    smap: dict,
    islands: list,
    log_odds: np.ndarray,
    structural_mask: np.ndarray,
    occ_structural,
    interior_clearable: np.ndarray,
    wall_clearable=None,
    wall_unk=None,
) -> dict:
    """Reconcile static furniture islands against live log-odds without bloating."""
    h, w = int(smap["h"]), int(smap["w"])
    hit_mask = log_odds >= 2.2
    hit_near = dilate_8(hit_mask, 1)
    free_int = interior_clearable & (log_odds <= -1.8)
    free_wall = (wall_clearable & (log_odds <= -2.6)) if wall_clearable is not None else np.zeros((h, w), dtype=bool)
    free_mask = free_int | free_wall

    out_arr = _base_array(smap)
    absorbed_hits = np.zeros((h, w), dtype=bool)
    shifted_occ = np.zeros((h, w), dtype=bool)
    shifted_islands = []
    removed_islands = []

    for island in islands:
        r0, c0 = island["cells"][:, 0], island["cells"][:, 1]
        dr, dc, _, _, _ = match_island_shift(island, hit_mask, hit_near, free_mask, structural_mask)
        if (dr, dc) != (0, 0):
            r1, c1 = r0 + dr, c0 + dc
            out_arr[r0, c0] = 254
            out_arr[r1, c1] = 0
            shifted_occ[r1, c1] = True
            halo = np.zeros((h, w), dtype=bool)
            halo[r1, c1] = True
            absorbed_hits |= dilate_8(halo, 1)
            shifted_islands.append({
                "id": island["id"],
                "dr": int(dr),
                "dc": int(dc),
                "old_cells": island["cells"],
                "new_cells": np.column_stack([r1, c1]),
            })
        elif is_island_removed(island, hit_near, free_mask):
            out_arr[r0, c0] = 254
            removed_islands.append({"id": island["id"], "cells": island["cells"]})
        else:
            clr_i = free_int[r0, c0]
            if np.any(clr_i):
                out_arr[r0[clr_i], c0[clr_i]] = 254

    out_arr[free_int & (~shifted_occ)] = 254
    out_arr[free_wall] = 254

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
        "shifted_islands": shifted_islands,
        "removed_islands": removed_islands,
        "absorbed_hits": absorbed_hits,
    }


def _find_persistent_new_clusters(
    cand_mask: np.ndarray, log_odds: np.ndarray, min_cells: int = 20, min_mean_lo: float = 3.8
) -> list:
    """Find 5x5-connected high-confidence new furniture clusters eligible for static commit."""
    if not np.any(cand_mask):
        return []
    h, w = cand_mask.shape
    vis = np.zeros((h, w), dtype=bool)
    clusters = []
    ys, xs = np.where(cand_mask)
    for r0, c0 in zip(ys.tolist(), xs.tolist()):
        if vis[r0, c0]:
            continue
        comp = []
        q = deque([(int(r0), int(c0))])
        vis[r0, c0] = True
        while q:
            cr, cc = q.popleft()
            comp.append((cr, cc))
            for dr in (-2, -1, 0, 1, 2):
                nr = cr + dr
                if nr < 0 or nr >= h:
                    continue
                for dc in (-2, -1, 0, 1, 2):
                    if dr == 0 and dc == 0:
                        continue
                    nc = cc + dc
                    if 0 <= nc < w and cand_mask[nr, nc] and not vis[nr, nc]:
                        vis[nr, nc] = True
                        q.append((nr, nc))
        if len(comp) >= min_cells:
            arr_c = np.asarray(comp, dtype=np.int32)
            if float(np.mean(log_odds[arr_c[:, 0], arr_c[:, 1]])) >= min_mean_lo:
                clusters.append(arr_c)
    return clusters


def _atomic_save_pgm(path: str, arr: np.ndarray):
    tmp = f"{path}.tmp.{os.getpid()}.pgm"
    Image.fromarray(arr, mode="L").save(tmp, format="PPM")
    os.replace(tmp, path)


def _apply_commit_edits(arr: np.ndarray, shifted: list, removed: list, clusters: list, alc_clr, rev_hits):
    changed = False
    for sh in shifted:
        ro, co = sh["old_cells"][:, 0], sh["old_cells"][:, 1]
        rn, cn = sh["new_cells"][:, 0], sh["new_cells"][:, 1]
        arr[ro, co] = 254
        arr[rn, cn] = 0
        changed = True
    for rm in removed:
        rr, cc = rm["cells"][:, 0], rm["cells"][:, 1]
        arr[rr, cc] = 254
        changed = True
    for cl in clusters:
        arr[cl[:, 0], cl[:, 1]] = 0
        changed = True
    if alc_clr is not None and np.any(alc_clr):
        arr[alc_clr] = 254
        changed = True
    if rev_hits is not None and np.any(rev_hits):
        arr[rev_hits] = 0
        changed = True
    return changed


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
) -> dict:
    """Commit verified shifted, removed, and persistent new furniture updates to static maps."""
    rec = reconcile_furniture_map(
        smap, islands, log_odds, structural_mask, occ_structural,
        interior_clearable, wall_clearable=wall_clearable, wall_unk=wall_unk,
    )
    shifted = rec["shifted_islands"]
    removed = rec["removed_islands"]
    absorbed = rec["absorbed_hits"]
    free_wall = (wall_clearable & (log_odds <= -2.6)) if wall_clearable is not None else np.zeros_like(interior_clearable)
    guard = _wall_add_guard(structural_mask, occ_structural, free_wall)

    new_cand = smap["free"] & (~guard) & (~absorbed) & (log_odds >= 3.2)
    clusters = _find_persistent_new_clusters(new_cand, log_odds, min_cells=20, min_mean_lo=3.8)

    alc_clr = None
    rev_hits = None
    n_alc = 0
    if wall_clearable is not None:
        raw_alc = wall_clearable & (log_odds <= -3.2)
        n_alc = int(np.sum(raw_alc))
        if n_alc >= 6:
            alc_clr = raw_alc
            if wall_unk is not None:
                rev_hits = wall_unk & dilate_8(alc_clr, 2) & (log_odds >= 3.2)
        else:
            n_alc = 0

    if not (shifted or removed or clusters or n_alc):
        return {"committed": False, "shifted": 0, "removed": 0, "added_clusters": 0, "cleared_alcove_cells": 0}

    targets = [map_pgm]
    if display_pgm and os.path.exists(display_pgm):
        targets.append(display_pgm)
    if map_pgm == "/data/maps/map.pgm" and os.path.isdir("/homeassistant/neato_nav2"):
        for name in ("map.pgm", "map_display.pgm"):
            mirror = os.path.join("/homeassistant/neato_nav2", name)
            if os.path.exists(mirror):
                targets.append(mirror)

    changed_any = False
    for path in targets:
        if not path or not os.path.exists(path):
            continue
        with open(path, "rb") as _fp:
            with Image.open(_fp) as im:
                cur_arr = np.array(im.convert("L"), dtype=np.uint8, copy=True)
        if cur_arr.shape != (int(smap["h"]), int(smap["w"])):
            continue
        if _apply_commit_edits(cur_arr, shifted, removed, clusters, alc_clr, rev_hits):
            _atomic_save_pgm(path, cur_arr)
            changed_any = True

    return {
        "committed": changed_any,
        "shifted": len(shifted),
        "removed": len(removed),
        "added_clusters": len(clusters),
        "cleared_alcove_cells": n_alc,
    }
