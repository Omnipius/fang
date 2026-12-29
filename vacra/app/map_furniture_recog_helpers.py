# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat, zero-nesting helpers for map_furniture_recognition (CC<=5, NEST_PEN=0)."""

import math
import numpy as np


def is_weak_wall_pt(p: dict) -> bool:
    return p["d"] == 1 and p["n"] < 2


def is_strong_or_interior_pt(p: dict) -> bool:
    return p["d"] >= 3 or p["n"] >= 4


def is_interior_cand(p: dict, excl_ids: set) -> bool:
    return p["i"] not in excl_ids and p["d"] > 1 and p["n"] >= 2


def is_seg_pt_unknown(nav_arr: np.ndarray, a: dict, b: dict, t: float, h: int, w: int) -> bool:
    ry = max(0, min(h - 1, int(round(a["y"] + t * (b["y"] - a["y"])))))
    rx = max(0, min(w - 1, int(round(a["x"] + t * (b["x"] - a["x"])))))
    return int(nav_arr[ry, rx]) == 205


def quad_side_clear(pts: list, k: int, nav_arr: np.ndarray, excl: set, active_nodes: list, res: float, seg_fn, interior_fn) -> bool:
    a, b = pts[k], pts[(k + 1) % 4]
    return seg_fn(nav_arr, a, b) and not interior_fn(a, b, excl, active_nodes, res)


def is_quad_nbr(b: dict, a: dict, res: float) -> bool:
    return b["i"] > a["i"] and 0.22 <= math.hypot(b["y"] - a["y"], b["x"] - a["x"]) * res <= 1.85


def is_rect3_nbr(p: dict, b: dict, res: float) -> bool:
    return p["i"] != b["i"] and 0.22 <= math.hypot(p["y"] - b["y"], p["x"] - b["x"]) * res <= 1.35


def append_if_some(out: list, item) -> None:
    if item is not None:
        out.append(item)


def claim_one_item(item: tuple, used: set, out: list) -> int:
    ids = {p["i"] for p in item[2]}
    if ids & used:
        return 0
    used |= ids
    out.append(item)
    return 1


def is_wall_band_pt(p: dict) -> bool:
    return p["d"] == 1 and p["n"] < 4


def rect3_dims_ang_ok(l1: float, l2: float, ang_err: float) -> bool:
    return (max(l1, l2) / min(l1, l2)) <= 2.6 and ang_err <= 8.0


def inferred_d_rc(a: dict, b: dict, c: dict) -> tuple:
    return int(round(a["y"] + c["y"] - b["y"])), int(round(a["x"] + c["x"] - b["x"]))


def free_shift_ok(shifted: list, nav_free: np.ndarray, h: int, w: int) -> bool:
    return all(0 <= y < h and 0 <= x < w and bool(nav_free[y, x]) for y, x in shifted)


def is_near_matched_leg(n: dict) -> bool:
    return n["n"] <= 3 or (n["n"] <= 4 and not n["close"])


def is_unmatched_keep_stats(n: dict) -> bool:
    return n["n"] >= 8 or (n["d"] >= 3 and n["n"] >= 4) or (n["d"] >= 4 and n["close"])


def node_comp_close(pts: list, close_occ, has_close: bool) -> bool:
    return has_close and any(bool(close_occ[y, x]) for y, x in pts)


def split_thin_comp(thin_keep: np.ndarray, vis: np.ndarray, deep: np.ndarray, tabs: np.ndarray, dist: np.ndarray, y0: int, x0: int, min_proj: int, bfs_fn) -> None:
    if vis[y0, x0]:
        return
    pts = bfs_fn(thin_keep, vis, y0, x0)
    ys, xs = zip(*pts)
    target = deep if max(int(dist[y, x]) for y, x in pts) >= min_proj else tabs
    target[list(ys), list(xs)] = True


def stamp_tab_if_unvis(nav_arr, display_arr, tab_keep, vis, leg_near, corners: list, y0: int, x0: int, bfs_fn, stamp_fn) -> None:
    if not vis[y0, x0]:
        stamp_fn(nav_arr, display_arr, bfs_fn(tab_keep, vis, y0, x0), leg_near, corners)


def pt_tab_claimed(y: int, x: int, leg_near: np.ndarray, corners: list) -> bool:
    return bool(leg_near[y, x]) or any(math.hypot(y - cy, x - cx) <= 2.5 for cy, cx in corners)


def collect_rect3_for_b(b: dict, rem: list, nav_arr, nav_free, res: float, cands: list, comb_fn, nbrs_fn, check_fn) -> None:
    for a, c in comb_fn(nbrs_fn(rem, b, res), 2):
        append_if_some(cands, check_fn(a, b, c, nav_arr, nav_free, rem, res))


def stamp_outline_meta(out: dict, ordered: list, inf_pt, shape: tuple, meta, px_to_world_fn) -> None:
    if not meta:
        return
    res, origin = float(meta.get("resolution", 0.02)), meta.get("origin") or [0.0, 0.0]
    ox, oy = float(origin[0]), float(origin[1])
    out["corners"] = [px_to_world_fn(ry, cx, shape[0], res, ox, oy) for ry, cx in ordered]
    if inf_pt is not None:
        out["inferred_corner"] = px_to_world_fn(inf_pt[0], inf_pt[1], shape[0], res, ox, oy)


def persist_outline_dir(d: str, outlines: list, os_mod, save_fn) -> None:
    if d and os_mod.path.isdir(d):
        save_fn(outlines, os_mod.path.join(d, "furniture_outlines.json"))


def remove_tmp_if_exists(tmp: str, os_mod) -> None:
    if os_mod.path.exists(tmp):
        os_mod.remove(tmp)


def node_has_target(n: dict, pts: list, out: np.ndarray, targets: dict, nav_free: np.ndarray, shift_fn, stamp_fn) -> bool:
    if n["i"] not in targets:
        return False
    ty, tx = targets[n["i"]]
    stamp_fn(out, shift_fn(pts, int(round(ty - n["y"])), int(round(tx - n["x"])), nav_free))
    return True
