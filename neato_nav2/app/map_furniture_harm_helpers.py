# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat, zero-nesting helpers for map_furniture_harmonize (CC<=5, NEST_PEN=0)."""

import math
import numpy as np


def is_jitter_hit(n: dict, iy: float, ix: float, excl: set, tol: float) -> bool:
    if n["i"] in excl or (n["d"] == 1 and n["n"] < 2):
        return False
    return math.hypot(n["y"] - iy, n["x"] - ix) <= tol


def is_strong_node(p: dict) -> bool:
    return p["d"] >= 2


def is_weak_leaf(p: dict) -> bool:
    return p["d"] == 1 and p["n"] < 2


def is_valid_nbr(p: dict, b: dict, eff_res: float) -> bool:
    if p["i"] == b["i"]:
        return False
    d = math.hypot(p["y"] - b["y"], p["x"] - b["x"]) * eff_res
    return 0.22 <= d <= 1.35


def has_min_support_pts(pts: tuple) -> bool:
    return sum(map(lambda p: 1 if p["n"] >= 4 else 0, pts)) >= 2


def eval_solo_or_merged(solo, merged):
    if merged is None:
        return solo
    if solo is None or merged[0] < solo[0] - 0.1:
        return merged
    return solo


def jitter_pair_mergeable(hits: list, res: float) -> bool:
    if len(hits) < 2 or hits[1]["n"] > 4:
        return False
    return math.hypot(hits[0]["y"] - hits[1]["y"], hits[0]["x"] - hits[1]["x"]) <= max(2.5, 0.05 / res)


def step_claim_cand(cand: tuple, used: set, out: list, absorbed: set) -> None:
    _sc, item, ids, drops = cand
    if ids & used:
        return
    used |= ids
    absorbed |= drops
    out.append(item)


def _diag_wall_blocked(mask: np.ndarray, py: int, px: int, ry: int, rx: int) -> bool:
    return ry != py and rx != px and not (mask[py, rx] or mask[ry, px])


def line_free_step(mask: np.ndarray, ca: tuple, cb: tuple, t: float, prev: list) -> bool:
    h, w = mask.shape
    ry = max(0, min(h - 1, int(round(ca[0] + t * (cb[0] - ca[0])))))
    rx = max(0, min(w - 1, int(round(ca[1] + t * (cb[1] - ca[1])))))
    if not mask[ry, rx] or _diag_wall_blocked(mask, prev[0], prev[1], ry, rx):
        return False
    prev[0], prev[1] = ry, rx
    return True


def is_other_rect_peer(j: int, idx: int, other: tuple) -> bool:
    return j != idx and bool(other[8]) and other[1] in ("rect4", "rect3")


def update_best_peer(best_state: list, dims: tuple, other: tuple, ci: tuple, room_free: np.ndarray, res: float, in_room_fn, dims_fn) -> None:
    if not in_room_fn(ci, _center_of(other), room_free, res):
        return
    od = dims_fn(other)
    d = math.hypot(dims[0] - od[0], dims[1] - od[1])
    if d < best_state[0]:
        best_state[0], best_state[1] = d, od


def _center_of(item: tuple) -> tuple:
    pts = item[7]
    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)


def is_free_sat_node(n: dict, used: set) -> bool:
    return n["i"] not in used and not n["bar"] and not is_weak_leaf(n)


def try_swap_pair(out: list, pts: list, k: int, pk: dict, u: dict, is_r4: bool, nav_free, res: float, merge_fn, build_fn, on_wall_fn) -> None:
    for repl, drops in ((merge_fn(pk, u), {u["i"]}), (u, {pk["i"]})):
        _append_swap_variant(out, pts, k, repl, drops, u["i"], is_r4, nav_free, res, build_fn, on_wall_fn)


def _append_swap_variant(out: list, pts: list, k: int, repl: dict, drops: set, u_id: int, is_r4: bool, nav_free, res: float, build_fn, on_wall_fn) -> None:
    nxt = list(pts)
    nxt[k] = repl
    cand = build_fn(is_r4, nxt, drops, u_id, nav_free, res, on_wall_fn)
    if cand is not None:
        out.append(cand)


def swap_node_for_corner(out: list, pts: list, k: int, pk: dict, u: dict, is_r4: bool, nav_free, tol: float, res: float, ok_fn, merge_fn, build_fn, on_wall_fn) -> None:
    if ok_fn(pk, u, tol):
        try_swap_pair(out, pts, k, pk, u, is_r4, nav_free, res, merge_fn, build_fn, on_wall_fn)


def swap_all_for_corner(out: list, pts: list, k: int, pk: dict, free_nodes: list, is_r4: bool, nav_free, tol: float, res: float, ok_fn, merge_fn, build_fn, on_wall_fn) -> None:
    for u in free_nodes:
        swap_node_for_corner(out, pts, k, pk, u, is_r4, nav_free, tol, res, ok_fn, merge_fn, build_fn, on_wall_fn)


def try_rect3_upgrade(out: list, item: tuple, v: dict, iy: float, ix: float, nav_free, tol: float, res: float, build_r4_fn) -> None:
    if math.hypot(v["y"] - iy, v["x"] - ix) > tol:
        return
    cand = build_r4_fn(list(item[2]) + [v], set(), {v["i"]}, nav_free, res)
    if cand is not None:
        out.append(cand)


def score_sat_rank(is_up: bool, nd: float) -> tuple:
    return (1 if is_up else 0, -(nd if nd < 900.0 else 9.0))


def is_splinter_stats_ok(n: dict) -> bool:
    return n["n"] <= 3 or (n["n"] <= 4 and not n["close"])


def is_splinter_near_pt(n: dict, pt: tuple, debris_tol: float, nav_free, line_free_fn) -> bool:
    return math.hypot(n["y"] - pt[0], n["x"] - pt[1]) <= debris_tol and line_free_fn(nav_free, (n["y"], n["x"]), pt)


def apply_sat_upgrade(matched: list, idx: int, best, used: set, absorbed: set) -> None:
    if best is None:
        return
    _rank, cand, drops, adds = best
    matched[idx] = cand
    used |= adds
    absorbed |= drops


def member_compatible(matched: list, m: int, ci: tuple, di: tuple, room_free: np.ndarray, res: float, dims_fn, center_fn, sim_fn, in_room_fn) -> bool:
    return sim_fn(di, dims_fn(matched[m])) and in_room_fn(ci, center_fn(matched[m]), room_free, res)


def try_cluster_item(groups: list, matched: list, idx: int, item: tuple, room_free: np.ndarray, res: float, try_place_fn) -> None:
    if not item[8]:
        return
    fam = "tripod" if item[1] == "tripod" else "rect"
    if not try_place_fn(groups, matched, idx, fam, room_free, res):
        groups.append((fam, [idx]))


def rc_in_free(ry: float, cx: float, nav_free: np.ndarray) -> bool:
    h, w = nav_free.shape
    iy, ix = int(round(ry)), int(round(cx))
    return 0 <= iy < h and 0 <= ix < w and bool(nav_free[iy, ix])


def scaled_rect4_pt(qy: float, qx: float, cy: float, cx: float, ux: float, uy: float, vx: float, vy: float, ha: float, hb: float) -> tuple:
    su = 1.0 if ((qx - cx) * ux + (qy - cy) * uy) >= 0 else -1.0
    sv = 1.0 if ((qx - cx) * vx + (qy - cy) * vy) >= 0 else -1.0
    return (cy + su * ha * uy + sv * hb * vy, cx + su * ha * ux + sv * hb * vx)


def resize_fn_for_kind(kind: str, r4_fn, r3_fn, tri_fn):
    if kind == "rect4":
        return r4_fn
    return r3_fn if kind == "rect3" else tri_fn


def max_corner_shift_m(corners: list, new_c: list, res: float) -> float:
    return max(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(corners, new_c)) * res


def harmonize_member(matched: list, m: int, w_c: float, l_c: float, nav_free: np.ndarray, eff_res: float, resize_fn) -> int:
    nxt = resize_fn(matched[m], w_c, l_c, nav_free, eff_res)
    if nxt is None:
        return 0
    matched[m] = nxt
    return 1


def harmonize_group(fam: str, members: list, matched: list, nav_free: np.ndarray, eff_res: float, dims_fn, resize_fn) -> int:
    if len(members) < 2:
        return 0
    w_c, l_c = dims_fn(fam, matched, members)
    return sum(harmonize_member(matched, m, w_c, l_c, nav_free, eff_res, resize_fn) for m in members)


def collect_jitter_for_b(b: dict, rem: list, nav_arr: np.ndarray, tol: float, eff_res: float, cands: list, nbrs_fn, triple_fn, edge_fn, ang_fn) -> None:
    for a, c in __import__("itertools").combinations(nbrs_fn(b, rem, eff_res), 2):
        _append_jitter_cand(cands, triple_fn(a, b, c, rem, nav_arr, tol, eff_res, edge_fn, ang_fn))


def _append_jitter_cand(cands: list, cand) -> None:
    if cand is not None:
        cands.append(cand)
