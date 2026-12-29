# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure zero-nesting grid and array helpers for LiveEnvStoreMixin."""

from collections import deque
from contextlib import nullcontext
import math

import numpy as np
from PIL import Image

from grid_ops import cells_for_m, distance_transform_m


def copy_comp_cells(out: np.ndarray, comp: list) -> None:
    for rr, cc in comp:
        out[rr, cc] = True


def _base_non_free_mask(base_arr, smap: dict, shape: tuple) -> np.ndarray:
    if base_arr is not None and base_arr.shape == shape:
        return base_arr < 230
    return ~smap["free"]


def _src_arr_or_fallback(base_arr, smap: dict) -> np.ndarray:
    if base_arr is not None:
        return base_arr
    return np.where(smap["occ"], 0, np.where(smap["free"], 254, 205))


def build_disk_delta_tuple(smap: dict, arr_live: np.ndarray):
    base_arr = smap.get("arr")
    added_solid = (smap["free"] | ((~smap["free"]) & (~smap["occ"]))) & (arr_live < 100)
    cleared_d = _base_non_free_mask(base_arr, smap, arr_live.shape) & (arr_live >= 230)
    if not (np.any(added_solid) or np.any(cleared_d)):
        return None
    out_arr = np.array(_src_arr_or_fallback(base_arr, smap), dtype=np.uint8, copy=True)
    out_arr[added_solid], out_arr[cleared_d] = 0, 254
    return (smap["occ"] | added_solid) & (~cleared_d), (smap["free"] & (~added_solid)) | cleared_d, out_arr


def load_disk_live_tuple(smap: dict, pgm_p: str, h: int, w: int):
    try:
        with open(pgm_p, "rb") as lfp, Image.open(lfp) as lim:
            arr_live = np.array(lim.convert("L"))
        return build_disk_delta_tuple(smap, arr_live) if arr_live.shape == (h, w) else None
    except Exception:
        return None


def assemble_live_smap(smap: dict, built: tuple, pgm_p: str, has_disk: bool, dist_fn, h: int, w: int) -> dict:
    from web.paths import active_paths
    res = float(smap["res"])
    return {
        "arr": built[2],
        "pgm_path": pgm_p if has_disk else smap.get("pgm_path", active_paths()["map_pgm"]),
        "occ": built[0], "free": built[1], "dist_map": dist_fn(built[0], res),
        "res": res, "ox": float(smap["ox"]), "oy": float(smap["oy"]), "h": h, "w": w,
    }


def _enqueue_unk_cell(unknown: np.ndarray, ext_unk: np.ndarray, q_ext: deque, nr: int, nc: int, h: int, w: int) -> None:
    if 0 <= nr < h and 0 <= nc < w and unknown[nr, nc] and not ext_unk[nr, nc]:
        ext_unk[nr, nc] = True
        q_ext.append((nr, nc))


def enqueue_env_unk_nbrs(unknown: np.ndarray, ext_unk: np.ndarray, q_ext: deque, cr: int, cc: int, h: int, w: int) -> None:
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        _enqueue_unk_cell(unknown, ext_unk, q_ext, cr + dr, cc + dc, h, w)


def _mark_solid_cell(occ_structural: np.ndarray, occ_clearable: np.ndarray, occ: np.ndarray, cr: int, cc: int, is_struct: bool) -> None:
    if is_struct and occ[cr, cc]:
        occ_structural[cr, cc] = True
    elif not is_struct:
        occ_clearable[cr, cc] = True


def mark_solid_comp(occ_structural: np.ndarray, occ_clearable: np.ndarray, occ: np.ndarray, comp: list, is_struct: bool) -> None:
    for cr, cc in comp:
        _mark_solid_cell(occ_structural, occ_clearable, occ, cr, cc, is_struct)


def build_border_and_free_halo(free: np.ndarray, h: int, w: int, res: float) -> tuple:
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[0, :] = border_mask[-1, :] = border_mask[:, 0] = border_mask[:, -1] = True
    border2, b_n = np.zeros((h, w), dtype=bool), cells_for_m(0.10, res, min_cells=2)
    border2[: min(b_n, h), :] = border2[max(0, h - b_n) :, :] = border2[:, : min(b_n, w)] = border2[:, max(0, w - b_n) :] = True
    halo_m = max(1.25, cells_for_m(1.25, res, min_cells=25) * float(res))
    near_static_free = (distance_transform_m(free, res, d_cap=halo_m + 0.05) <= halo_m) if np.any(free) else np.zeros((h, w), dtype=bool)
    return border_mask, border2, near_static_free


def env_delta_ready(store, smap: dict) -> bool:
    if hasattr(store, "_ensure_live_env_grid") and not store._ensure_live_env_grid(smap):
        return False
    return getattr(store, "_env_log_odds", None) is not None


def project_scan_hits(ranges: list, rx: float, ry: float, rth: float, lx_off: float, ly_off: float, smap: dict, max_r: float, degs: np.ndarray, min_r: float = 0.16):
    h, w, res, ox, oy = int(smap["h"]), int(smap["w"]), float(smap["res"]), float(smap["ox"]), float(smap["oy"])
    r_sub = np.asarray(ranges, dtype=np.float32)[degs]
    valid = np.isfinite(r_sub) & (r_sub >= float(min_r)) & (r_sub <= max_r)
    ca_s, sa_s, rs = math.cos(rth), math.sin(rth), r_sub[valid]
    angs = float(rth) + np.radians(degs[valid]).astype(np.float32)
    tx_s, ty_s = float(rx) + ca_s * lx_off - sa_s * ly_off, float(ry) + sa_s * lx_off + ca_s * ly_off
    cs, ss = np.cos(angs), np.sin(angs)
    hc, hr = np.rint((tx_s + rs * cs - ox) / res).astype(np.int32), (h - 1) - np.rint((ty_s + rs * ss - oy) / res).astype(np.int32)
    return rs, cs, ss, tx_s, ty_s, hr, hc, (hr >= 0) & (hr < h) & (hc >= 0) & (hc < w)


def lookup_tilt_meta(tmap, lock, scan_seq) -> tuple:
    if scan_seq is None or not tmap:
        return None, None
    with (lock if lock is not None else nullcontext()):
        entry = tmap.get(int(scan_seq))
    return _pair_or_none(entry)


def _pair_or_none(entry) -> tuple:
    return entry if (entry is not None and len(entry) == 2) else (None, None)


def _mark_close_flags(flags: np.ndarray, inv_idx: np.ndarray, rs, inb_h: np.ndarray) -> None:
    cm = rs[inb_h] <= 1.50
    if np.any(cm):
        flags[inv_idx[cm]] = True


def close_hit_flags(n_u: int, inv_idx: np.ndarray, rs, inb_h: np.ndarray) -> np.ndarray:
    flags = np.zeros(n_u, dtype=bool)
    if rs is not None:
        _mark_close_flags(flags, inv_idx, rs, inb_h)
    return flags


def mark_bfs_8_cell(grid: np.ndarray, vis: np.ndarray, q: deque, nr: int, nc: int) -> None:
    if grid[nr, nc] and not vis[nr, nc]:
        vis[nr, nc] = True
        q.append((nr, nc))


def mark_bfs_8_row(grid: np.ndarray, vis: np.ndarray, q: deque, nr: int, c0: int, c1: int) -> None:
    for nc in range(c0, c1):
        mark_bfs_8_cell(grid, vis, q, nr, nc)


def classify_solid_seed(solid_or_int, occ, occ_structural, occ_clearable, near_ext, vis, r0: int, c0: int, h: int, w: int, max_struct: int, bfs_fn) -> None:
    if vis[r0, c0]:
        return
    comp, touches_ext = bfs_fn(solid_or_int, near_ext, vis, r0, c0, h, w)
    mark_solid_comp(occ_structural, occ_clearable, occ, comp, touches_ext or len(comp) > max_struct)


def filter_cluster_seed(added_mask, vis, out, r0: int, c0: int, h: int, w: int, min_cells: int, rad: int, bfs_fn) -> None:
    if vis[r0, c0]:
        return
    comp = bfs_fn(added_mask, vis, r0, c0, h, w, rad=rad)
    if len(comp) >= min_cells:
        copy_comp_cells(out, comp)


def lock_ready_pending(pending):
    import os
    if pending and os.path.exists(pending[0]):
        return pending
    return None
