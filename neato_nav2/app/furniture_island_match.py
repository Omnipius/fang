# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Rigid furniture island pose matching with overlap blocking and hit-stealing guards."""

import itertools
import math

import numpy as np

from grid_ops import area_cells_for_m2, cells_for_m, dilate_8, extract_boundary_cells


def _has_local_evidence(
    cells: np.ndarray, hit_mask: np.ndarray, free_mask: np.ndarray, max_shift: int
) -> bool:
    h, w = hit_mask.shape
    r0 = max(0, int(np.min(cells[:, 0])) - max_shift)
    r1 = min(h, int(np.max(cells[:, 0])) + max_shift + 1)
    c0 = max(0, int(np.min(cells[:, 1])) - max_shift)
    c1 = min(w, int(np.max(cells[:, 1])) + max_shift + 1)
    return bool(np.any(hit_mask[r0:r1, c0:c1]) or np.any(free_mask[r0:r1, c0:c1]))


def _shift_bounds(rs: np.ndarray, cs: np.ndarray, h: int, w: int, max_shift: int) -> tuple:
    r_lo = max(-max_shift, -int(np.min(rs)))
    r_hi = min(max_shift, (h - 1) - int(np.max(rs)))
    c_lo = max(-max_shift, -int(np.min(cs)))
    c_hi = min(max_shift, (w - 1) - int(np.max(cs)))
    return r_lo, r_hi, c_lo, c_hi


def _min_cleared_for_shift(island: dict) -> int:
    n_bnd = len(island["boundary"])
    area = int(island["area"])
    return max(3, int(0.08 * n_bnd), int(0.06 * area))


def _is_nonzero_shift(bdr: int, bdc: int, bangle: float) -> bool:
    return (bdr, bdc) != (0, 0) or abs(bangle) >= 1e-3


def _req_fc_for_shift(n_bnd: int, min_fc) -> int:
    return max(3, int(0.08 * n_bnd)) if min_fc is None else int(min_fc)


def _static_boundary_hit_bool(orig_bnd: np.ndarray, shape: tuple, static_hit_counts, free_mask=None) -> np.ndarray:
    if static_hit_counts is None or static_hit_counts.shape != shape:
        return np.zeros(len(orig_bnd), dtype=bool)
    br, bc = orig_bnd[:, 0], orig_bnd[:, 1]
    base = static_hit_counts[br, bc] >= 2
    return (base & (~free_mask[br, bc])) if (free_mask is not None and free_mask.shape == shape) else base


def _orig_boundary_hit_bool(orig_bnd: np.ndarray, hit_near: np.ndarray, static_hit_counts, free_mask=None) -> np.ndarray:
    return hit_near[orig_bnd[:, 0], orig_bnd[:, 1]] | _static_boundary_hit_bool(orig_bnd, hit_near.shape, static_hit_counts, free_mask=free_mask)


def _orig_pose_confirmed_multi(orig_bnd: np.ndarray, hit_near: np.ndarray, static_hit_counts, res: float, min_hits: int = 8, min_frac: float = 0.22, static_only: bool = False, free_mask=None) -> bool:
    hit_b = _static_boundary_hit_bool(orig_bnd, hit_near.shape, static_hit_counts, free_mask=free_mask) if static_only else _orig_boundary_hit_bool(orig_bnd, hit_near, static_hit_counts, free_mask=free_mask)
    return _boundary_hits_multi_side(orig_bnd, hit_b, res, min_hits=min_hits, min_frac=min_frac)


def _confirmed_orig_shift_blocked(static_near_0: int, n_bnd: int, bnh: int, near_0: int, fc_0: int, min_area_fc: int) -> bool:
    return static_near_0 >= max(6, int(0.15 * n_bnd)) and (bnh < static_near_0 or fc_0 < min_area_fc)


def _shift_core_rejected(bdr: int, bdc: int, bangle: float, gain: float, min_gain: float) -> bool:
    return not _is_nonzero_shift(bdr, bdc, bangle) or gain < float(min_gain)


def _accept_shift(
    bdr: int, bdc: int, bangle: float, gain: float, min_gain: float,
    fc_0: int, n_bnd: int, bnh: int, near_0: int, min_fc: int = None, min_area_fc: int = 0, static_near_0: int = 0,
) -> bool:
    if _shift_core_rejected(bdr, bdc, bangle, gain, min_gain) or _confirmed_orig_shift_blocked(static_near_0, n_bnd, bnh, near_0, fc_0, min_area_fc):
        return False
    return fc_0 >= _req_fc_for_shift(n_bnd, min_fc) and not (fc_0 < 2 and bnh < near_0 + 5)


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


def _open_floor_bnd_blocked(sbr, sbc, open_floor_unhit, len_rbnd: int) -> bool:
    if open_floor_unhit is None:
        return False
    of_bnd = int(np.sum(open_floor_unhit[sbr, sbc]))
    return of_bnd > max(3, int(0.18 * len_rbnd))


def _shifted_in_bounds(srs, scs, h: int, w: int, blocked_mask) -> bool:
    if np.any((srs < 0) | (srs >= h) | (scs < 0) | (scs >= w)):
        return False
    return not np.any(blocked_mask[srs, scs])


def _pose_score(nh: int, eh: int, fc: int, scale: float, dr: int, dc: int, deg: float) -> float:
    rot_pen = 4.0 if abs(deg) > 1e-3 else 0.0
    return (1.5 * nh + 0.5 * eh) * scale - 2.5 * fc - 0.15 * (abs(dr) + abs(dc)) - rot_pen


def _bnd_scale(orig_bnd_n: int, cur_bnd_n: int) -> float:
    return (float(orig_bnd_n) / max(1, cur_bnd_n)) if orig_bnd_n > 0 else 1.0


def _eval_island_pose(
    dr: int, dc: int, deg: float, r_cells: np.ndarray, r_bnd: np.ndarray,
    hit_mask, hit_near, free_mask, blocked_mask, min_nh: int, max_fc: int,
    orig_bnd_n: int = 0, open_floor_unhit=None,
):
    srs, scs = r_cells[:, 0] + dr, r_cells[:, 1] + dc
    sbr, sbc = r_bnd[:, 0] + dr, r_bnd[:, 1] + dc
    if not _shifted_in_bounds(srs, scs, *hit_mask.shape, blocked_mask) or _open_floor_bnd_blocked(sbr, sbc, open_floor_unhit, len(r_bnd)):
        return None
    fc = int(np.sum(free_mask[srs, scs]))
    scale = _bnd_scale(orig_bnd_n, len(r_bnd))
    nh = int(np.sum(hit_near[sbr, sbc]))
    if fc > max_fc or nh * scale < min_nh:
        return None
    score = _pose_score(nh, int(np.sum(hit_mask[sbr, sbc])), fc, scale, dr, dc, deg)
    return (dr, dc, deg, score, nh, fc, np.column_stack([srs, scs]), np.column_stack([sbr, sbc]))


def _pick_better_cand(cand, best):
    return cand if (cand is not None and (best is None or cand[3] > best[3])) else best


def _eval_shift_if_valid(
    skip_origin: bool, dr: int, dc: int, deg: float, r_cells, r_bnd,
    hit_mask, hit_near, free_mask, blocked_mask, min_nh: int, max_fc: int, orig_bnd_n: int, open_floor_unhit, best,
):
    if skip_origin and dr == 0 and dc == 0:
        return best
    cand = _eval_island_pose(
        dr, dc, deg, r_cells, r_bnd, hit_mask, hit_near, free_mask,
        blocked_mask, min_nh, max_fc, orig_bnd_n=orig_bnd_n, open_floor_unhit=open_floor_unhit,
    )
    return _pick_better_cand(cand, best)


def _scan_shift_window(
    r_lo, r_hi, c_lo, c_hi, step, deg, r_cells, r_bnd,
    hit_mask, hit_near, free_mask, blocked_mask, min_nh, max_fc, orig_bnd_n, best=None, open_floor_unhit=None,
):
    skip_origin = abs(deg) < 1e-3
    for dr, dc in itertools.product(range(r_lo, r_hi + 1, step), range(c_lo, c_hi + 1, step)):
        best = _eval_shift_if_valid(
            skip_origin, dr, dc, deg, r_cells, r_bnd, hit_mask, hit_near, free_mask,
            blocked_mask, min_nh, max_fc, orig_bnd_n, open_floor_unhit, best,
        )
    return best


def _extract_boundary_cells_local(cells: np.ndarray, h: int, w: int) -> np.ndarray:
    return extract_boundary_cells(cells, h, w)


def _search_island_angle(
    deg: float, cells: np.ndarray, orig_bnd: np.ndarray, cr: float, cc: float,
    hit_mask, hit_near, free_mask, blocked_mask, max_shift: int, min_nh: int, max_fc: int,
    res: float = 0.05, open_floor_unhit=None,
):
    h, w = hit_mask.shape
    r_cells = _rotate_rc_cells(cells, cr, cc, deg, h, w)
    if len(r_cells) == 0:
        return None
    r_bnd = _extract_boundary_cells_local(r_cells, h, w) if abs(deg) > 1e-3 else orig_bnd
    r_lo, r_hi, c_lo, c_hi = _shift_bounds(r_cells[:, 0], r_cells[:, 1], h, w, max_shift)
    step = max(1, int(round(0.06 / max(float(res), 1e-3))))
    best = _scan_shift_window(
        r_lo, r_hi, c_lo, c_hi, step, deg, r_cells, r_bnd,
        hit_mask, hit_near, free_mask, blocked_mask, min_nh, max_fc, len(orig_bnd),
        open_floor_unhit=open_floor_unhit,
    )
    if step > 1 and best is not None:
        br0, bc0 = best[0], best[1]
        best = _scan_shift_window(
            max(r_lo, br0 - step), min(r_hi, br0 + step),
            max(c_lo, bc0 - step), min(c_hi, bc0 + step),
            1, deg, r_cells, r_bnd, hit_mask, hit_near, free_mask, blocked_mask,
            min_nh, max_fc, len(orig_bnd), best=best, open_floor_unhit=open_floor_unhit,
        )
    return best


def _island_baseline_scores(cells, orig_bnd, hit_mask, hit_near, free_mask, static_hit_counts):
    rs, cs, br, bc = cells[:, 0], cells[:, 1], orig_bnd[:, 0], orig_bnd[:, 1]
    h, w = hit_mask.shape
    static_ok = (static_hit_counts[br, bc] >= 2) if (static_hit_counts is not None and static_hit_counts.shape == (h, w)) else False
    near_0, exact_0 = int(np.sum(hit_near[br, bc] | static_ok)), int(np.sum(hit_mask[br, bc] | static_ok))
    fc_0 = int(np.sum(free_mask[rs, cs]))
    return near_0, fc_0, 1.5 * near_0 + 0.5 * exact_0 - 2.5 * fc_0, float(np.mean(rs)), float(np.mean(cs))


def _pick_best_island_cand(angles, cells, orig_bnd, cr, cc, hit_mask, hit_near, free_mask, structural_mask, max_shift, min_nh, max_fc, res, open_floor_unhit, best):
    for deg in angles:
        cand = _search_island_angle(
            deg, cells, orig_bnd, cr, cc, hit_mask, hit_near, free_mask,
            structural_mask, max_shift, min_nh, max_fc, res=res, open_floor_unhit=open_floor_unhit,
        )
        best = _pick_better_cand(cand, best)
    return best


def _island_shift_blocked(island: dict, orig_bnd, hit_mask, hit_near, free_mask, max_shift: int, fc_0: int, static_hit_counts, res: float) -> bool:
    if fc_0 < _min_cleared_for_shift(island) or not _has_local_evidence(island["cells"], hit_mask, free_mask, max_shift):
        return True
    return _orig_pose_confirmed_multi(orig_bnd, hit_near, static_hit_counts, res, min_hits=8, min_frac=0.22, static_only=True, free_mask=free_mask) and fc_0 < int(0.30 * int(island["area"]))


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
    open_floor_unhit: np.ndarray = None,
) -> tuple:
    """Find best rigid translation + small rotation; returns (dr, dc, deg, gain, nh, fc, new_cells, new_bnd)."""
    cells, orig_bnd, area = island["cells"], island["boundary"], int(island["area"])
    near_0, fc_0, score_0, cr, cc = _island_baseline_scores(cells, orig_bnd, hit_mask, hit_near, free_mask, static_hit_counts)
    if _island_shift_blocked(island, orig_bnd, hit_mask, hit_near, free_mask, max_shift, fc_0, static_hit_counts, res):
        return (0, 0, 0.0, 0.0, near_0, fc_0, cells, orig_bnd)
    min_nh, max_fc = max(6, int(0.18 * len(orig_bnd))), max(2, int(0.08 * area))
    angles = (0.0, -15.0, -7.5, 7.5, 15.0) if area <= area_cells_for_m2(0.625, res, min_cells=250) else (0.0,)
    best = _pick_best_island_cand(
        angles, cells, orig_bnd, cr, cc, hit_mask, hit_near, free_mask, structural_mask,
        max_shift, min_nh, max_fc, res, open_floor_unhit, (0, 0, 0.0, score_0, near_0, fc_0, cells, orig_bnd),
    )
    bdr, bdc, bang, bscore, bnh, bfc, bcells, bbnd = best
    gain = float(bscore - score_0) * (float(res) / 0.05)
    static_near_0 = int(np.sum(_static_boundary_hit_bool(orig_bnd, hit_near.shape, static_hit_counts, free_mask=free_mask)))
    if not _accept_shift(bdr, bdc, bang, gain, min_gain, fc_0, len(orig_bnd), bnh, near_0, min_fc=_min_cleared_for_shift(island), min_area_fc=int(0.12 * area), static_near_0=static_near_0):
        return (0, 0, 0.0, 0.0, near_0, fc_0, cells, orig_bnd)
    return (int(bdr), int(bdc), float(bang), gain, int(bnh), int(bfc), bcells, bbnd)


def _match_single_island_isolated(
    island: dict, cur_islands_occ: np.ndarray, hit_mask: np.ndarray, hit_near: np.ndarray,
    free_mask: np.ndarray, structural_mask: np.ndarray, max_shift: int, min_gain: float,
    static_hit_counts, res: float, open_floor_unhit=None,
) -> tuple:
    cells = island["cells"]
    rs, cs = cells[:, 0], cells[:, 1]
    if int(np.sum(free_mask[rs, cs])) < _min_cleared_for_shift(island):
        return (0, 0, 0.0, 0.0, 0, 0, cells, island["boundary"])
    h, w = hit_mask.shape
    span = max(int(np.max(rs)) - int(np.min(rs)), int(np.max(cs)) - int(np.min(cs)))
    pad = max_shift + 4 + cells_for_m(0.05, res, min_cells=1) + int(math.ceil(0.30 * span))
    r0_b, r1_b = max(0, int(np.min(rs)) - pad), min(h, int(np.max(rs)) + pad + 1)
    c0_b, c1_b = max(0, int(np.min(cs)) - pad), min(w, int(np.max(cs)) + pad + 1)
    local_other = cur_islands_occ[r0_b:r1_b, c0_b:c1_b].copy()
    local_other[rs - r0_b, cs - c0_b] = False
    if np.any(local_other):
        blocked = structural_mask.copy()
        blocked[r0_b:r1_b, c0_b:c1_b] |= local_other
        eff_hit = hit_mask.copy()
        local_halo = dilate_8(local_other, 1)
        eff_hit[r0_b:r1_b, c0_b:c1_b] &= ~local_halo
        eff_near = hit_near.copy()
        # Re-dilate eff_hit locally instead of masking hit_near so neighbor hits cannot leak.
        eff_near[r0_b:r1_b, c0_b:c1_b] = dilate_8(eff_hit[r0_b:r1_b, c0_b:c1_b], cells_for_m(0.05, res, min_cells=1))
    else:
        blocked, eff_hit, eff_near = structural_mask, hit_mask, hit_near
    return _match_island_pose(
        island, eff_hit, eff_near, free_mask, blocked,
        max_shift=max_shift, min_gain=min_gain, static_hit_counts=static_hit_counts, res=res,
        open_floor_unhit=open_floor_unhit,
    )


def _boundary_hits_multi_side(bnd: np.ndarray, hit_bool: np.ndarray, res: float, min_hits: int, min_frac: float) -> bool:
    if len(bnd) == 0:
        return False
    hits = bnd[hit_bool]
    if len(hits) < max(int(min_hits), int(min_frac * len(bnd))):
        return False
    r_span = (int(np.max(hits[:, 0])) - int(np.min(hits[:, 0]))) * float(res)
    c_span = (int(np.max(hits[:, 1])) - int(np.min(hits[:, 1]))) * float(res)
    return r_span >= 0.22 and c_span >= 0.22


def _apply_shifted_to_state(entry: dict, cur_islands_occ, protected, shifted_occ, absorbed, shifted: list):
    r0, c0 = entry["old_cells"][:, 0], entry["old_cells"][:, 1]
    r1, c1 = entry["cells"][:, 0], entry["cells"][:, 1]
    h, w = protected.shape
    cur_islands_occ[r0, c0] = False
    cur_islands_occ[r1, c1] = True
    protected[r1, c1] = True
    shifted_occ[r1, c1] = True
    halo = np.zeros((h, w), dtype=bool)
    halo[r1, c1] = True
    absorbed |= dilate_8(halo, 1)
    shifted.append({
        "id": entry["id"], "dr": int(entry["dr"]), "dc": int(entry["dc"]),
        "deg": float(entry["deg"]), "gain": float(entry.get("gain", 0.0)),
        "old_cells": entry["old_cells"], "new_cells": entry["cells"], "new_boundary": entry["boundary"],
    })


def _candidate_matches_prev(prev, entry: dict, shifted: bool) -> bool:
    if prev is None or bool(prev.get("shifted")) != shifted:
        return False
    return abs(prev["dr"] - entry["dr"]) <= 1 and abs(prev["dc"] - entry["dc"]) <= 1 and abs(prev["deg"] - entry["deg"]) <= 5.0


def _bump_lock_candidate(lock_candidates, locked_islands: dict, entry: dict, min_confirm: int = 3):
    if lock_candidates is None:
        return
    iid, prev, shifted = entry["id"], lock_candidates.get(entry["id"]), bool(entry.get("shifted"))
    cnt = (int(prev.get("count", 1)) + 1) if _candidate_matches_prev(prev, entry, shifted) else 1
    if cnt >= min_confirm:
        lock_candidates.pop(iid, None)
        locked_islands[iid] = entry
    else:
        lock_candidates[iid] = {"dr": entry["dr"], "dc": entry["dc"], "deg": entry["deg"], "shifted": shifted, "count": cnt}


def _clear_lock_candidate(lock_candidates, iid):
    if lock_candidates is not None:
        lock_candidates.pop(iid, None)


def _maybe_lock_unmoved(island: dict, locked_islands: dict, lock_candidates, hit_near, free_mask, res: float, static_hit_counts=None):
    cells, orig_bnd = island["cells"], island["boundary"]
    rs, cs = cells[:, 0], cells[:, 1]
    if int(np.sum(free_mask[rs, cs])) >= _min_cleared_for_shift(island):
        _clear_lock_candidate(lock_candidates, island["id"])
        return
    if _orig_pose_confirmed_multi(orig_bnd, hit_near, static_hit_counts, res, min_hits=8, min_frac=0.25, free_mask=free_mask):
        entry = {
            "id": island["id"], "dr": 0, "dc": 0, "deg": 0.0, "shifted": False,
            "old_cells": cells, "cells": cells, "boundary": orig_bnd,
        }
        _bump_lock_candidate(lock_candidates, locked_islands, entry, min_confirm=3)


def _seed_one_island(island: dict, lk, cur_islands_occ, protected, shifted_occ, absorbed, shifted: list, unlocked: list):
    if lk is None:
        unlocked.append(island)
    elif lk.get("shifted"):
        _apply_shifted_to_state(lk, cur_islands_occ, protected, shifted_occ, absorbed, shifted)
    else:
        protected[lk["cells"][:, 0], lk["cells"][:, 1]] = True


def _lookup_locked(locked_islands, iid):
    return locked_islands.get(iid) if locked_islands is not None else None


def _seed_locked_islands(islands: list, locked_islands, cur_islands_occ, protected, shifted_occ, absorbed, shifted: list) -> list:
    unlocked = []
    for island in islands:
        _seed_one_island(island, _lookup_locked(locked_islands, island["id"]), cur_islands_occ, protected, shifted_occ, absorbed, shifted, unlocked)
    return unlocked


def _is_valid_shift_match(dr: int, dc: int, deg: float, new_cells) -> bool:
    return ((dr, dc) != (0, 0) or abs(deg) > 1e-3) and len(new_cells) > 0


def _maybe_lock_shifted(locked_islands, lock_candidates, entry: dict, new_bnd, hit_near, res: float):
    if locked_islands is not None and _boundary_hits_multi_side(new_bnd, hit_near[new_bnd[:, 0], new_bnd[:, 1]], res, min_hits=10, min_frac=0.28):
        _bump_lock_candidate(lock_candidates, locked_islands, entry, min_confirm=3)


def _record_island_outcome(
    island: dict, match_res: tuple, cur_islands_occ, protected, shifted_occ, absorbed,
    shifted: list, locked_islands, lock_candidates, hit_near, free_mask, res: float, static_hit_counts=None,
):
    dr, dc, deg, gain, _, _, new_cells, new_bnd = match_res
    if _is_valid_shift_match(dr, dc, deg, new_cells):
        entry = {
            "id": island["id"], "dr": int(dr), "dc": int(dc), "deg": float(deg),
            "gain": float(gain), "shifted": True, "old_cells": island["cells"],
            "cells": new_cells, "boundary": new_bnd,
        }
        _apply_shifted_to_state(entry, cur_islands_occ, protected, shifted_occ, absorbed, shifted)
        _maybe_lock_shifted(locked_islands, lock_candidates, entry, new_bnd, hit_near, res)
        return
    protected[island["cells"][:, 0], island["cells"][:, 1]] = True
    if locked_islands is not None:
        _maybe_lock_unmoved(island, locked_islands, lock_candidates, hit_near, free_mask, res, static_hit_counts=static_hit_counts)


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
    open_floor_unhit: np.ndarray = None,
    locked_islands: dict = None,
    lock_candidates: dict = None,
) -> tuple:
    """Match non-overlapping rigid island shifts; returns (shifted, protected, shifted_occ, absorbed)."""
    shifted = []
    protected = np.zeros((h, w), dtype=bool)
    shifted_occ = np.zeros((h, w), dtype=bool)
    absorbed = np.zeros((h, w), dtype=bool)
    cur_islands_occ = np.zeros((h, w), dtype=bool)
    for island in islands:
        cur_islands_occ[island["cells"][:, 0], island["cells"][:, 1]] = True

    for island in _seed_locked_islands(islands, locked_islands, cur_islands_occ, protected, shifted_occ, absorbed, shifted):
        match_res = _match_single_island_isolated(
            island, cur_islands_occ, hit_mask, hit_near, free_mask, structural_mask,
            max_shift, min_gain, static_hit_counts, res, open_floor_unhit=open_floor_unhit,
        )
        _record_island_outcome(island, match_res, cur_islands_occ, protected, shifted_occ, absorbed, shifted, locked_islands, lock_candidates, hit_near, free_mask, res, static_hit_counts=static_hit_counts)
    return shifted, protected, shifted_occ, absorbed
