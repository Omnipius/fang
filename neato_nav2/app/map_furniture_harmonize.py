# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Satellite corner-leg merging, jittered rect4 recovery, and same-room furniture harmonization."""

import math

import numpy as np

from map_furniture_fit import _max_disp, _unit, fit_exact_rect3, fit_exact_rect4
from map_furniture_harm_helpers import (
    apply_sat_upgrade, collect_jitter_for_b, eval_solo_or_merged, harmonize_group,
    has_min_support_pts, is_free_sat_node, is_jitter_hit, is_other_rect_peer,
    is_splinter_near_pt, is_splinter_stats_ok, is_strong_node, is_valid_nbr,
    is_weak_leaf, jitter_pair_mergeable, line_free_step, max_corner_shift_m,
    member_compatible, rc_in_free, scaled_rect4_pt, score_sat_rank,
    step_claim_cand, swap_all_for_corner, try_cluster_item, try_rect3_upgrade,
    update_best_peer,
)


def _merged_node(p: dict, u: dict) -> dict:
    wp, wu = max(1, p["n"]), max(1, u["n"])
    wt = wp + wu
    return {
        "i": p["i"], "y": (p["y"] * wp + u["y"] * wu) / wt, "x": (p["x"] * wp + u["x"] * wu) / wt,
        "n": p["n"] + u["n"], "d": max(p["d"], u["d"]), "bar": False, "close": p["close"] or u["close"],
    }


def _jitter_corner_hits(inf_d: tuple, excl: set, rem: list, tol: float) -> list:
    iy, ix = inf_d
    return list(filter(lambda n: is_jitter_hit(n, iy, ix, excl, tol), rem))


def _jitter_dims_ok(w_len: float, l_len: float, ordered: list, angles_ok_fn) -> bool:
    lo, hi = min(w_len, l_len), max(w_len, l_len)
    return lo >= 0.22 and hi <= 1.55 and (hi / lo) <= 3.0 and angles_ok_fn(ordered, 12.0) is not None


def _eval_jitter_pts4(pts4: list, drop_ids: set, merged_ids: set, res: float, angles_ok_fn):
    my, mx = sum(p["y"] for p in pts4) / 4.0, sum(p["x"] for p in pts4) / 4.0
    ordered = sorted(pts4, key=lambda p: math.atan2(p["y"] - my, p["x"] - mx))
    corners, w_len, l_len, ang = fit_exact_rect4(ordered, res)
    if not _jitter_dims_ok(w_len, l_len, ordered, angles_ok_fn):
        return None
    disp_px = _max_disp(ordered, corners)
    if disp_px * res > 0.07:
        return None
    return disp_px, (disp_px * res, "rect4", ordered, None, w_len, l_len, ang, corners, list(corners)), merged_ids, drop_ids


def _pick_jitter_best(a: dict, b: dict, c: dict, hits: list, res: float, angles_ok_fn):
    solo = _eval_jitter_pts4([a, b, c, hits[0]], set(), {hits[0]["i"]}, res, angles_ok_fn)
    if not jitter_pair_mergeable(hits, res):
        return solo
    merged = _eval_jitter_pts4([a, b, c, _merged_node(hits[0], hits[1])], {hits[1]["i"]}, {hits[0]["i"], hits[1]["i"]}, res, angles_ok_fn)
    return eval_solo_or_merged(solo, merged)


def _triple_nodes_valid(pts: tuple) -> bool:
    return not any(map(is_weak_leaf, pts)) and sum(map(is_strong_node, pts)) >= 2


def _triple_lens_ok(l1: float, l2: float) -> bool:
    lo, hi = min(l1, l2), max(l1, l2)
    return lo >= 0.22 and hi <= 1.35 and (hi / lo) <= 2.6


def _jitter_triple_ok(a: dict, b: dict, c: dict, res: float):
    if not _triple_nodes_valid((a, b, c)):
        return None
    l1, l2 = math.hypot(a["y"] - b["y"], a["x"] - b["x"]) * res, math.hypot(c["y"] - b["y"], c["x"] - b["x"]) * res
    if not _triple_lens_ok(l1, l2):
        return None
    v1x, v1y, v2x, v2y = a["x"] - b["x"], a["y"] - b["y"], c["x"] - b["x"], c["y"] - b["y"]
    den = max(1e-9, math.hypot(v1x, v1y) * math.hypot(v2x, v2y))
    ang_err = abs(math.degrees(math.acos(max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / den)))) - 90.0)
    return (a["y"] + c["y"] - b["y"], a["x"] + c["x"] - b["x"], ang_err) if ang_err <= 6.0 else None


def _sorted_jitter_hits(a, b, c, iy: float, ix: float, rem: list, tol: float) -> list:
    hits = _jitter_corner_hits((iy, ix), {a["i"], b["i"], c["i"]}, rem, tol)
    hits.sort(key=lambda h: math.hypot(h["y"] - iy, h["x"] - ix))
    if not hits or not has_min_support_pts((a, b, c, hits[0])):
        return []
    return hits


def _jitter_cand_for_triple(a, b, c, rem: list, nav_arr: np.ndarray, tol: float, res: float, edge_clear_fn, angles_ok_fn):
    chk = _jitter_triple_ok(a, b, c, res)
    if chk is None:
        return None
    iy, ix, ang_err = chk
    hits = _sorted_jitter_hits(a, b, c, iy, ix, rem, tol)
    if not hits:
        return None
    picked = _pick_jitter_best(a, b, c, hits, res, angles_ok_fn)
    if picked is None or not edge_clear_fn(picked[1][2], nav_arr, rem, res):
        return None
    disp_px, item, merged_ids, drop_ids = picked
    return (ang_err + disp_px * res * 100.0, item, {a["i"], b["i"], c["i"]} | merged_ids, drop_ids)


def _claim_jitter_cands(cands: list, used: set) -> tuple:
    out, absorbed = [], set()
    for cand in cands:
        step_claim_cand(cand, used, out, absorbed)
    return out, absorbed


def _jitter_nbrs(b: dict, rem: list, eff_res: float) -> list:
    return list(filter(lambda p: is_valid_nbr(p, b, eff_res), rem))


def detect_jittered_rect4(cand_nodes: list, nav_arr: np.ndarray, res: float, used: set, edge_clear_fn, angles_ok_fn) -> tuple:
    """Recover 4-leg rectangles where one corner split/jittered slightly past strict rect4 angle tolerance."""
    eff_res = max(0.01, float(res))
    rem = list(filter(lambda n: n["i"] not in used, cand_nodes))
    tol, cands = max(4.5, 0.09 / eff_res), []
    for b in rem:
        collect_jitter_for_b(b, rem, nav_arr, tol, eff_res, cands, _jitter_nbrs, _jitter_cand_for_triple, edge_clear_fn, angles_ok_fn)
    cands.sort(key=lambda t: t[0])
    return _claim_jitter_cands(cands, used)


def _item_center(item: tuple) -> tuple:
    pts = item[7]
    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)


def _item_dims(item: tuple) -> tuple:
    return min(item[4], item[5]), max(item[4], item[5])


def _line_free(mask: np.ndarray, ca: tuple, cb: tuple) -> bool:
    h, w = mask.shape
    prev = [max(0, min(h - 1, int(round(ca[0])))), max(0, min(w - 1, int(round(ca[1]))))]
    steps = max(4, int(math.ceil(math.hypot(cb[0] - ca[0], cb[1] - ca[1]) * 2.0)))
    return all(line_free_step(mask, ca, cb, k / float(steps), prev) for k in range(1, steps))


def _in_same_room(ca: tuple, cb: tuple, room_free: np.ndarray, res: float) -> bool:
    return math.hypot(cb[0] - ca[0], cb[1] - ca[1]) * res <= 4.5 and _line_free(room_free, ca, cb)


def _dims_similar(d1: tuple, d2: tuple) -> bool:
    w1, l1 = d1
    w2, l2 = d2
    if abs(w1 - w2) > max(0.05, 0.14 * max(w1, w2)):
        return False
    if abs(l1 - l2) > max(0.05, 0.14 * max(l1, l2)):
        return False
    return abs((l1 / max(1e-6, w1)) - (l2 / max(1e-6, w2))) <= 0.25


def _peer_step(best_state: list, dims: tuple, j: int, idx: int, other: tuple, ci: tuple, room_free: np.ndarray, res: float) -> None:
    if is_other_rect_peer(j, idx, other):
        update_best_peer(best_state, dims, other, ci, room_free, res, _in_same_room, _item_dims)


def _best_peer_dist(dims: tuple, idx: int, matched: list, room_free: np.ndarray, res: float):
    ci, best_state = _item_center(matched[idx]), [999.0, None]
    for j, other in enumerate(matched):
        _peer_step(best_state, dims, j, idx, other, ci, room_free, res)
    return best_state[0], best_state[1]


def _pts_edges_clear(pts: list, nav_free: np.ndarray) -> bool:
    n = len(pts)
    return all(_line_free(nav_free, (pts[k]["y"], pts[k]["x"]), (pts[(k + 1) % n]["y"], pts[(k + 1) % n]["x"])) for k in range(n))


def _rect_dims_disp_ok(w_len: float, l_len: float, max_ratio: float, pts: list, corners: list, res: float) -> bool:
    lo, hi = min(w_len, l_len), max(w_len, l_len)
    return lo >= 0.22 and hi <= 1.55 and (hi / lo) <= max_ratio and _max_disp(pts, corners) * res <= 0.06


def _rect3_edges_ok(pts3: list, inf_d: tuple, nav_free: np.ndarray, res: float, on_wall_fn) -> bool:
    if not on_wall_fn(nav_free, int(round(inf_d[0])), int(round(inf_d[1])), res):
        return False
    p0, p1, p2 = (pts3[0]["y"], pts3[0]["x"]), (pts3[1]["y"], pts3[1]["x"]), (pts3[2]["y"], pts3[2]["x"])
    return _line_free(nav_free, p0, p1) and _line_free(nav_free, p1, p2)


def _sort_pts_ccw(pts4: list) -> list:
    my, mx = sum(p["y"] for p in pts4) / 4.0, sum(p["x"] for p in pts4) / 4.0
    return sorted(pts4, key=lambda p: math.atan2(p["y"] - my, p["x"] - mx))


def _build_rect4_cand(pts4: list, drop_ids: set, add_ids: set, nav_free: np.ndarray, res: float):
    if any(map(is_weak_leaf, pts4)):
        return None
    ordered = _sort_pts_ccw(pts4)
    corners, w_len, l_len, ang = fit_exact_rect4(ordered, res)
    if not _rect_dims_disp_ok(w_len, l_len, 3.0, ordered, corners, res) or not _pts_edges_clear(ordered, nav_free):
        return None
    return (0.0, "rect4", ordered, None, w_len, l_len, ang, corners, list(corners)), True, drop_ids, add_ids


def _build_rect3_cand(pts3: list, drop_ids: set, add_ids: set, nav_free: np.ndarray, res: float, on_wall_fn):
    if any(map(is_weak_leaf, pts3)):
        return None
    corners, inf_d, lu, lv, ang = fit_exact_rect3(pts3[0], pts3[1], pts3[2], res)
    if not _rect_dims_disp_ok(lu, lv, 2.6, pts3, corners, res) or not _rect3_edges_ok(pts3, inf_d, nav_free, res, on_wall_fn):
        return None
    return (0.0, "rect3", pts3, inf_d, lu, lv, ang, list(corners) + [inf_d], corners), False, drop_ids, add_ids


def _build_swap_cand(is_r4: bool, nxt: list, drops: set, u_id: int, nav_free, res: float, on_wall_fn):
    return _build_rect4_cand(nxt, drops, {u_id}, nav_free, res) if is_r4 else _build_rect3_cand(nxt, drops, {u_id}, nav_free, res, on_wall_fn)


def _swap_node_ok(pk: dict, u: dict, tol: float) -> bool:
    return math.hypot(u["y"] - pk["y"], u["x"] - pk["x"]) <= tol and not (pk["n"] >= 4 and u["n"] < 2)


def _corner_swap_cands(item: tuple, free_nodes: list, nav_free, tol: float, res: float, on_wall_fn) -> list:
    pts, is_r4, out = item[2], item[1] == "rect4", []
    for k, pk in enumerate(pts):
        swap_all_for_corner(out, pts, k, pk, free_nodes, is_r4, nav_free, tol, res, _swap_node_ok, _merged_node, _build_swap_cand, on_wall_fn)
    return out


def _rect3_upgrade_cands(item: tuple, free_nodes: list, nav_free, tol: float, res: float) -> list:
    if item[1] != "rect3" or item[3] is None:
        return []
    iy, ix = item[3]
    out = []
    for v in free_nodes:
        try_rect3_upgrade(out, item, v, iy, ix, nav_free, tol, res, _build_rect4_cand)
    return out


def _sat_up_ok(is_up: bool, cur_peer: float, nd: float) -> bool:
    return is_up and (cur_peer >= 900.0 or nd <= cur_peer + 0.04)


def _sat_peer_ok(is_up: bool, cd: tuple, cur_peer: float, nd: float, peer_d) -> bool:
    if _sat_up_ok(is_up, cur_peer, nd):
        return True
    return peer_d is not None and _dims_similar(cd, peer_d) and (cur_peer - nd) >= 0.025


def _score_satellite_cand(entry: tuple, idx: int, cur_peer: float, matched: list, room_free: np.ndarray, res: float):
    cand, is_up, drops, adds = entry
    cd = _item_dims(cand)
    nd, peer_d = _best_peer_dist(cd, idx, matched, room_free, res)
    if not _sat_peer_ok(is_up, cd, cur_peer, nd, peer_d):
        return None
    return (score_sat_rank(is_up, nd), cand, drops, adds)


def _free_sat_nodes(nodes: list, used: set) -> list:
    return list(filter(lambda n: is_free_sat_node(n, used), nodes))


def _pick_satellite_upgrade(idx: int, matched: list, nodes: list, used: set, nav_free, room_free, res: float, on_wall_fn):
    item = matched[idx]
    if item[1] not in ("rect4", "rect3") or not item[8]:
        return None
    tol, free_nodes = max(5.0, 0.12 / res), _free_sat_nodes(nodes, used)
    cands = _corner_swap_cands(item, free_nodes, nav_free, tol, res, on_wall_fn)
    cands.extend(_rect3_upgrade_cands(item, free_nodes, nav_free, tol, res))
    cur_peer, _ = _best_peer_dist(_item_dims(item), idx, matched, room_free, res)
    scored = [_score_satellite_cand(e, idx, cur_peer, matched, room_free, res) for e in cands]
    valid = list(filter(None, scored))
    return max(valid, key=lambda t: t[0]) if valid else None


def _is_corner_splinter(n: dict, corner_pts: list, debris_tol: float, nav_free) -> bool:
    if not is_splinter_stats_ok(n):
        return False
    return any(is_splinter_near_pt(n, pt, debris_tol, nav_free, _line_free) for pt in corner_pts)


def _node_unused_nonbar(n: dict, used: set) -> bool:
    return n["i"] not in used and not n["bar"]


def _drop_corner_splinters(matched: list, nodes: list, used: set, nav_free, res: float) -> set:
    corner_pts = [pt for item in matched if item[8] for pt in item[8]]
    debris_tol = max(4.0, 0.09 / res)
    unused = filter(lambda n: _node_unused_nonbar(n, used), nodes)
    return {n["i"] for n in filter(lambda n: _is_corner_splinter(n, corner_pts, debris_tol, nav_free), unused)}


def refine_satellite_legs(matched: list, nodes: list, used: set, _nav_arr, nav_free, room_free, res: float, _seg_clear_fn, on_wall_fn) -> set:
    """Merge split satellite legs near matched corners, upgrade rect3->rect4, and drop splinters."""
    eff_res, absorbed = max(0.01, float(res)), set()
    for idx in range(len(matched)):
        apply_sat_upgrade(matched, idx, _pick_satellite_upgrade(idx, matched, nodes, used, nav_free, room_free, eff_res, on_wall_fn), used, absorbed)
    return absorbed | _drop_corner_splinters(matched, nodes, used, nav_free, eff_res)


def _group_accepts(matched: list, members: list, idx: int, room_free: np.ndarray, res: float) -> bool:
    ci, di = _item_center(matched[idx]), _item_dims(matched[idx])
    return all(member_compatible(matched, m, ci, di, room_free, res, _item_dims, _item_center, _dims_similar, _in_same_room) for m in members)


def _group_matches(g: tuple, matched: list, idx: int, fam: str, room_free: np.ndarray, res: float) -> bool:
    return g[0] == fam and _group_accepts(matched, g[1], idx, room_free, res)


def _try_place_in_group(groups: list, matched: list, idx: int, fam: str, room_free: np.ndarray, res: float) -> bool:
    hit = next(filter(lambda g: _group_matches(g, matched, idx, fam, room_free, res), groups), None)
    if hit is None:
        return False
    hit[1].append(idx)
    return True


def _cluster_similar_items(matched: list, room_free: np.ndarray, res: float) -> list:
    groups = []
    for idx, item in enumerate(matched):
        try_cluster_item(groups, matched, idx, item, room_free, res, _try_place_in_group)
    return groups


def _corners_in_free(corners: list, nav_free: np.ndarray) -> bool:
    return all(rc_in_free(ry, cx, nav_free) for ry, cx in corners)


def _rect4_scaled_corners(corners: list, cy: float, cx: float, ux: float, uy: float, ha: float, hb: float) -> list:
    vx, vy = -uy, ux
    return [scaled_rect4_pt(qy, qx, cy, cx, ux, uy, vx, vy, ha, hb) for qy, qx in corners]


def _rect4_half_axes(corners: list, w_c: float, l_c: float, res: float) -> tuple:
    l0 = math.hypot(corners[1][1] - corners[0][1], corners[1][0] - corners[0][0])
    l1 = math.hypot(corners[3][1] - corners[0][1], corners[3][0] - corners[0][0])
    return (0.5 * w_c / res, 0.5 * l_c / res) if l0 <= l1 else (0.5 * l_c / res, 0.5 * w_c / res)


def _resize_rect4(item: tuple, w_c: float, l_c: float, nav_free: np.ndarray, res: float):
    corners = item[7]
    cy, cx = sum(p[0] for p in corners) / 4.0, sum(p[1] for p in corners) / 4.0
    ux, uy = _unit(corners[1][1] - corners[0][1], corners[1][0] - corners[0][0])
    ha, hb = _rect4_half_axes(corners, w_c, l_c, res)
    new_c = _rect4_scaled_corners(corners, cy, cx, ux, uy, ha, hb)
    if max_corner_shift_m(corners, new_c, res) > 0.08 or not _corners_in_free(new_c, nav_free):
        return None
    return (item[0], "rect4", item[2], None, w_c, l_c, item[6], new_c, list(new_c))


def _resize_rect3(item: tuple, w_c: float, l_c: float, nav_free: np.ndarray, res: float):
    qa, qb, qc = item[8][0], item[8][1], item[8][2]
    ux, uy = _unit(qa[1] - qb[1], qa[0] - qb[0])
    vx, vy = _unit(qc[1] - qb[1], qc[0] - qb[0])
    lu_px, lv_px = math.hypot(qa[1] - qb[1], qa[0] - qb[0]), math.hypot(qc[1] - qb[1], qc[0] - qb[0])
    lu_t, lv_t = (w_c / res, l_c / res) if lu_px <= lv_px else (l_c / res, w_c / res)
    du, dv = 0.5 * (lu_t - lu_px), 0.5 * (lv_t - lv_px)
    if math.hypot(du, dv) * res > 0.08:
        return None
    qbn = (qb[0] - du * uy - dv * vy, qb[1] - du * ux - dv * vx)
    qan, qcn = (qbn[0] + lu_t * uy, qbn[1] + lu_t * ux), (qbn[0] + lv_t * vy, qbn[1] + lv_t * vx)
    qdn = (qan[0] + qcn[0] - qbn[0], qan[1] + qcn[1] - qbn[1])
    new3 = [qan, qbn, qcn]
    if not _corners_in_free(new3, nav_free):
        return None
    return (item[0], "rect3", item[2], qdn, w_c, l_c, item[6], new3 + [qdn], new3)


def _tripod_resize_ok(corners: list, new_c: list, nav_free: np.ndarray, res: float) -> bool:
    return max_corner_shift_m(corners, new_c, res) <= 0.08 and _corners_in_free(new_c, nav_free)


def _scale_tripod_corners(corners: list, cy: float, cx: float, s_c: float, cur_r: float, res: float) -> list:
    scale = (s_c / (math.sqrt(3.0) * res)) / cur_r
    return [(cy + (p[0] - cy) * scale, cx + (p[1] - cx) * scale) for p in corners]


def _tripod_center_and_r(corners: list) -> tuple:
    cy = sum(p[0] for p in corners) / 3.0
    cx = sum(p[1] for p in corners) / 3.0
    cur_r = sum(math.hypot(p[0] - cy, p[1] - cx) for p in corners) / 3.0
    return cy, cx, cur_r


def _resize_tripod(item: tuple, s_c: float, nav_free: np.ndarray, res: float):
    corners = item[7]
    cy, cx, cur_r = _tripod_center_and_r(corners)
    if cur_r < 1e-6:
        return None
    new_c = _scale_tripod_corners(corners, cy, cx, s_c, cur_r, res)
    if not _tripod_resize_ok(corners, new_c, nav_free, res):
        return None
    return (item[0], "tripod", item[2], None, s_c, s_c, item[6], new_c, list(new_c))


def _canonical_ref_members(fam: str, matched: list, members: list) -> list:
    if fam != "rect":
        return members
    return list(filter(lambda m: matched[m][1] == "rect4", members)) or members


def _canonical_group_dims(fam: str, matched: list, members: list) -> tuple:
    dims = [_item_dims(matched[m]) for m in _canonical_ref_members(fam, matched, members)]
    return float(np.median([d[0] for d in dims])), float(np.median([d[1] for d in dims]))


def _resize_member(item: tuple, w_c: float, l_c: float, nav_free: np.ndarray, eff_res: float):
    w_old, l_old = _item_dims(item)
    if abs(w_c - w_old) <= 1e-4 and abs(l_c - l_old) <= 1e-4:
        return None
    if item[1] == "rect4":
        return _resize_rect4(item, w_c, l_c, nav_free, eff_res)
    if item[1] == "rect3":
        return _resize_rect3(item, w_c, l_c, nav_free, eff_res)
    return _resize_tripod(item, w_c, nav_free, eff_res)


def harmonize_similar_furniture(matched: list, nav_free: np.ndarray, room_free: np.ndarray, res: float) -> int:
    """Resize clusters of very similar furniture in the same room to identical canonical dimensions."""
    eff_res = max(0.01, float(res))
    groups = _cluster_similar_items(matched, room_free, eff_res)
    return sum(harmonize_group(fam, members, matched, nav_free, eff_res, _canonical_group_dims, _resize_member) for fam, members in groups)
