# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure grid and array helpers for LiveEnvStoreMixin."""

from collections import deque

import numpy as np
from PIL import Image

from grid_ops import cells_for_m


def copy_comp_cells(out: np.ndarray, comp: list) -> None:
    for rr, cc in comp:
        out[rr, cc] = True


def build_disk_delta_tuple(smap: dict, arr_live: np.ndarray):
    base_arr = smap.get("arr")
    added_solid = (smap["free"] | ((~smap["free"]) & (~smap["occ"]))) & (arr_live < 100)
    base_non_free = (base_arr < 230) if (base_arr is not None and base_arr.shape == arr_live.shape) else (~smap["free"])
    cleared_d = base_non_free & (arr_live >= 230)
    if not (np.any(added_solid) or np.any(cleared_d)):
        return None
    src_arr = base_arr if base_arr is not None else np.where(smap["occ"], 0, np.where(smap["free"], 254, 205))
    out_arr = np.array(src_arr, dtype=np.uint8, copy=True)
    out_arr[added_solid], out_arr[cleared_d] = 0, 254
    return (smap["occ"] | added_solid) & (~cleared_d), (smap["free"] & (~added_solid)) | cleared_d, out_arr


def load_disk_live_tuple(smap: dict, pgm_p: str, h: int, w: int):
    try:
        with open(pgm_p, "rb") as lfp:
            with Image.open(lfp) as lim:
                arr_live = np.array(lim.convert("L"))
        return build_disk_delta_tuple(smap, arr_live) if arr_live.shape == (h, w) else None
    except Exception:
        return None


def assemble_live_smap(smap: dict, built: tuple, pgm_p: str, has_disk: bool, dist_fn, h: int, w: int) -> dict:
    res = float(smap["res"])
    return {
        "arr": built[2],
        "pgm_path": pgm_p if has_disk else smap.get("pgm_path", "/data/maps/map.pgm"),
        "occ": built[0], "free": built[1], "dist_map": dist_fn(built[0], res),
        "res": res, "ox": float(smap["ox"]), "oy": float(smap["oy"]), "h": h, "w": w,
    }


def enqueue_env_unk_nbrs(unknown: np.ndarray, ext_unk: np.ndarray, q_ext: deque, cr: int, cc: int, h: int, w: int) -> None:
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = cr + dr, cc + dc
        if 0 <= nr < h and 0 <= nc < w and unknown[nr, nc] and not ext_unk[nr, nc]:
            ext_unk[nr, nc] = True
            q_ext.append((nr, nc))


def mark_solid_comp(occ_structural: np.ndarray, occ_clearable: np.ndarray, occ: np.ndarray, comp: list, is_struct: bool) -> None:
    for cr, cc in comp:
        if is_struct and occ[cr, cc]:
            occ_structural[cr, cc] = True
        elif not is_struct:
            occ_clearable[cr, cc] = True


def build_border_and_free_halo(free: np.ndarray, h: int, w: int, res: float) -> tuple:
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[0, :] = border_mask[-1, :] = border_mask[:, 0] = border_mask[:, -1] = True
    border2 = np.zeros((h, w), dtype=bool)
    b_n = cells_for_m(0.10, res, min_cells=2)
    border2[:min(b_n, h), :] = border2[max(0, h - b_n):, :] = border2[:, :min(b_n, w)] = border2[:, max(0, w - b_n):] = True
    near_static_free = free.copy()
    for _ in range(cells_for_m(1.25, res, min_cells=25)):
        pf = np.pad(near_static_free, 1, constant_values=False)
        near_static_free = pf[:-2, 1:-1] | pf[2:, 1:-1] | pf[1:-1, :-2] | pf[1:-1, 2:] | near_static_free
    return border_mask, border2, near_static_free


def env_delta_ready(store, smap: dict) -> bool:
    if hasattr(store, "_ensure_live_env_grid") and not store._ensure_live_env_grid(smap):
        return False
    return getattr(store, "_env_log_odds", None) is not None
