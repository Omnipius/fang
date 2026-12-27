# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Geometric recognition of legged furniture (rect4, wall-occluded rect3, tripod) and ghost outlines."""

from itertools import combinations
import json
import math
import os

import numpy as np

from map_clean_helpers import quad_diag_err, quad_opp_err, quad_side_lengths, tripod_ratio_ok, tripod_score, tripod_sides
from map_furniture_fit import detect_l_corner_sections, fit_exact_rect3, fit_exact_rect4, fit_exact_tripod, wall_dist_8
from map_furniture_harmonize import detect_jittered_rect4, harmonize_similar_furniture, refine_satellite_legs
from map_furniture_radial import detect_radial_clusters, near_tripod_nbrs
from map_furniture_recog_helpers import (
    append_if_some, claim_one_item, collect_rect3_for_b, free_shift_ok,
    inferred_d_rc, is_interior_cand, is_near_matched_leg, is_quad_nbr,
    is_rect3_nbr, is_seg_pt_unknown, is_strong_or_interior_pt,
    is_unmatched_keep_stats, is_wall_band_pt, is_weak_wall_pt,
    node_comp_close, node_has_target, persist_outline_dir, pt_tab_claimed,
    quad_side_clear, rect3_dims_ang_ok, remove_tmp_if_exists, split_thin_comp,
    stamp_outline_meta, stamp_tab_if_unvis,
)
from map_leg_cleanup import _comp_centroid, _extract_components_8conn, _is_preserved_bar
from map_polish import _bfs_4_pts, _dilate_4, _load_json_cached

from web.paths import active_paths as _active_paths, ha_floor_mirror_dir as _ha_floor_mirror_dir

FURNITURE_OUTLINES_JSON = _active_paths()["furniture_outlines_json"]


def _outline_cache_paths() -> tuple:
    ap = _active_paths()["furniture_outlines_json"]
    hd = _ha_floor_mirror_dir()
    return (ap, os.path.join(hd, "furniture_outlines.json")) if hd else (ap,)


def _extract_leg_nodes(legs_mask: np.ndarray, nav_free: np.ndarray, res: float, close_occ=None) -> tuple:
    wall = ~nav_free
    w1, w2, w3 = _dilate_4(wall, 1), _dilate_4(wall, 2), _dilate_4(wall, 3)
    has_close = close_occ is not None and getattr(close_occ, "shape", None) == legs_mask.shape
    nodes, comp_pts = [], {}
    for idx, pts in enumerate(_extract_components_8conn(legs_mask)):
        cy, cx = _comp_centroid(pts)
        ys, xs = zip(*pts)
        bh, bw = max(ys) - min(ys) + 1, max(xs) - min(xs) + 1
        nodes.append({"i": idx, "y": cy, "x": cx, "n": len(pts), "d": _wall_dist_bucket(pts, w1, w2, w3), "bar": _is_preserved_bar(len(pts) * res * res, bh, bw, res), "close": node_comp_close(pts, close_occ, has_close)})
        comp_pts[idx] = pts
    return nodes, comp_pts


def _any_mask_at(pts: list, mask: np.ndarray) -> bool:
    return any(mask[y, x] for y, x in pts)


def _wall_dist_bucket(pts: list, w1: np.ndarray, w2: np.ndarray, w3: np.ndarray) -> int:
    if _any_mask_at(pts, w1):
        return 1
    if _any_mask_at(pts, w2):
        return 2
    return 3 if _any_mask_at(pts, w3) else 4


def _seg_clear(nav_arr: np.ndarray, a: dict, b: dict) -> bool:
    steps, (h, w), bad, k = max(4, int(math.hypot(b["y"] - a["y"], b["x"] - a["x"]))), nav_arr.shape, 0, 2
    while k < steps - 1 and bad <= 1:
        bad, k = bad + int(is_seg_pt_unknown(nav_arr, a, b, k / float(steps), h, w)), k + 1
    return bad <= 1


def _point_on_seg(p: dict, a: dict, b: dict, vx: float, vy: float, length: float, margin: float, perp_tol: float) -> bool:
    px, py = p["x"] - a["x"], p["y"] - a["y"]
    proj = (px * vx + py * vy) / length
    return margin <= proj <= length - margin and (abs(px * vy - py * vx) / length) <= perp_tol


def _edge_has_interior_node(a: dict, b: dict, excl_ids: set, active_nodes: list, res: float) -> bool:
    vx, vy = b["x"] - a["x"], b["y"] - a["y"]
    length = math.hypot(vx, vy)
    if length < 1e-3:
        return False
    margin, perp_tol = max(3.5, 0.08 / res), max(2.2, 0.05 / res)
    cands = filter(lambda p: is_interior_cand(p, excl_ids), active_nodes)
    return any(_point_on_seg(p, a, b, vx, vy, length, margin, perp_tol) for p in cands)


def _corner_angle_deg(p0: dict, p1: dict, p2: dict) -> float:
    v1x, v1y, v2x, v2y = p0["x"] - p1["x"], p0["y"] - p1["y"], p2["x"] - p1["x"], p2["y"] - p1["y"]
    den = max(1e-9, math.hypot(v1x, v1y) * math.hypot(v2x, v2y))
    return math.degrees(math.acos(max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / den))))


def _quad_angles_ok(pts: list, max_err: float = 9.0):
    errs = [abs(_corner_angle_deg(pts[(k - 1) % 4], pts[k], pts[(k + 1) % 4]) - 90.0) for k in range(4)]
    return None if max(errs) > max_err else sum(errs)


def _quad_edges_valid(pts: list, nav_arr: np.ndarray, active_nodes: list, res: float) -> bool:
    excl = {p["i"] for p in pts}
    return all(quad_side_clear(pts, k, nav_arr, excl, active_nodes, res, _seg_clear, _edge_has_interior_node) for k in range(4))


def _quad_dimensions_ok(pts: list, res: float):
    sides = quad_side_lengths(pts, res)
    opp_err = quad_opp_err(sides)
    diag_err = quad_diag_err(pts, res) if opp_err is not None else None
    return (sides, opp_err, diag_err) if diag_err is not None else None


def _quad_score(pts: list, dims: tuple, ang_err: float) -> float:
    sides, opp_err, diag_err = dims
    ns = [p["n"] for p in pts]
    area = 0.5 * (sides[0] + sides[2]) * 0.5 * (sides[1] + sides[3])
    ang_mod = math.degrees(math.atan2(pts[1]["y"] - pts[0]["y"], pts[1]["x"] - pts[0]["x"])) % 90.0
    oblique_pen = 0.25 * min(ang_mod, 90.0 - ang_mod) if area > 0.40 else 0.0
    wall_pen = 2.0 * sum(map(is_wall_band_pt, pts))
    return ang_err + 30.0 * opp_err + 25.0 * diag_err + 0.4 * (max(ns) - min(ns)) + 3.0 * ns.count(1) + 1.5 * area + oblique_pen + wall_pen


def _quad_legs_valid(pts: list) -> bool:
    return sum(map(lambda p: p["d"] >= 2, pts)) >= 2 and not any(map(is_weak_wall_pt, pts))


def _sort_quad_ccw(quad: list) -> list:
    my, mx = sum(p["y"] for p in quad) / 4.0, sum(p["x"] for p in quad) / 4.0
    return sorted(quad, key=lambda p: math.atan2(p["y"] - my, p["x"] - mx))


def _rect4_fit_checked(pts: list, dims: tuple, ang_err: float, res: float):
    score = _quad_score(pts, dims, ang_err)
    if score > 24.0:
        return None
    corners, w_len, l_len, ang = fit_exact_rect4(pts, res)
    return (score, "rect4", pts, None, w_len, l_len, ang, corners, list(corners))


def _check_rect4(quad: list, nav_arr: np.ndarray, active_nodes: list, res: float):
    pts = _sort_quad_ccw(quad)
    dims = _quad_dimensions_ok(pts, res) if _quad_legs_valid(pts) else None
    ang_err = _quad_angles_ok(pts, 9.0) if dims is not None else None
    if ang_err is None or not _quad_edges_valid(pts, nav_arr, active_nodes, res):
        return None
    return _rect4_fit_checked(pts, dims, ang_err, res)


def _quad_nbrs(quad_pool: list, a: dict, res: float) -> list:
    nbrs = list(filter(lambda b: is_quad_nbr(b, a, res), quad_pool))
    nbrs.sort(key=lambda b: math.hypot(b["y"] - a["y"], b["x"] - a["x"]))
    return nbrs[:16]


def _cands_for_quad_anchor(a: dict, quad_pool: list, active: list, nav_arr: np.ndarray, res: float) -> list:
    items = (_check_rect4([a, b, c, d], nav_arr, active, res) for b, c, d in combinations(_quad_nbrs(quad_pool, a, res), 3))
    return list(filter(lambda it: it is not None, items))


def _collect_rect4_cands(active: list, nav_arr: np.ndarray, res: float) -> list:
    quad_pool = list(filter(lambda n: not is_weak_wall_pt(n), active))
    cands = []
    for a in quad_pool:
        cands.extend(_cands_for_quad_anchor(a, quad_pool, active, nav_arr, res))
    return cands


def _rect4_pass_step(cand_nodes: list, nav_arr: np.ndarray, res: float, used: set, found: list) -> bool:
    active = list(filter(lambda n: n["i"] not in used, cand_nodes))
    cands = _collect_rect4_cands(active, nav_arr, res)
    cands.sort(key=lambda t: t[0])
    return _claim_greedy(cands, used, found) > 0


def _detect_rect4_passes(cand_nodes: list, nav_arr: np.ndarray, res: float, used: set) -> list:
    found, it, added = [], 0, True
    while it < 2 and added:
        added, it = _rect4_pass_step(cand_nodes, nav_arr, res, used, found), it + 1
    return found


def _claim_greedy(cands: list, used: set, out: list) -> int:
    return sum(claim_one_item(item, used, out) for item in cands)


def _on_wall_boundary(nav_free: np.ndarray, iy: int, ix: int, res: float) -> bool:
    h, w = nav_free.shape
    if not (0 <= iy < h and 0 <= ix < w):
        return False
    rad = max(2, int(round(0.08 / res)))
    patch = nav_free[max(0, iy - rad) : min(h, iy + rad + 1), max(0, ix - rad) : min(w, ix + rad + 1)]
    return bool(np.any(patch) and np.any(~patch))


def _triple_support_ok(pts: tuple) -> bool:
    no_weak = not any(map(is_weak_wall_pt, pts))
    mid_ok = sum(map(lambda p: p["d"] >= 2, pts)) >= 2
    return no_weak and mid_ok and sum(map(is_strong_or_interior_pt, pts)) >= 2


def _triple_edges_clear(edges: tuple, excl: set, nav_arr: np.ndarray, rem: list, res: float) -> bool:
    return all(_seg_clear(nav_arr, u, v) and not _edge_has_interior_node(u, v, excl, rem, res) for u, v in edges)


def _rect3_score(pts: tuple, l1: float, l2: float, ang_err: float) -> float:
    return ang_err + 3.5 * sum(map(lambda p: p["n"] == 1, pts)) + 1.5 * (l1 * l2) + 4.0 * sum(map(lambda p: p["d"] == 1, pts))


def _check_rect3(a: dict, b: dict, c: dict, nav_arr: np.ndarray, nav_free: np.ndarray, rem: list, res: float):
    if not _triple_support_ok((a, b, c)):
        return None
    l1, l2 = math.hypot(a["y"] - b["y"], a["x"] - b["x"]) * res, math.hypot(c["y"] - b["y"], c["x"] - b["x"]) * res
    ang_err = abs(_corner_angle_deg(a, b, c) - 90.0)
    if not rect3_dims_ang_ok(l1, l2, ang_err) or not _on_wall_boundary(nav_free, *inferred_d_rc(a, b, c), res):
        return None
    if not _triple_edges_clear(((a, b), (b, c)), {a["i"], b["i"], c["i"]}, nav_arr, rem, res):
        return None
    corners, inf_d, lu, lv, ang = fit_exact_rect3(a, b, c, res)
    return (_rect3_score((a, b, c), l1, l2, ang_err), "rect3", [a, b, c], inf_d, lu, lv, ang, list(corners) + [inf_d], corners)


def _rect3_nbrs(rem: list, b: dict, res: float) -> list:
    return list(filter(lambda p: is_rect3_nbr(p, b, res), rem))


def _detect_rect3(cand_nodes: list, nav_arr: np.ndarray, nav_free: np.ndarray, res: float, used: set) -> list:
    rem, cands, out = list(filter(lambda n: n["i"] not in used, cand_nodes)), [], []
    for b in rem:
        collect_rect3_for_b(b, rem, nav_arr, nav_free, res, cands, combinations, _rect3_nbrs, _check_rect3)
    cands.sort(key=lambda t: t[0])
    _claim_greedy(cands, used, out)
    return out


def _check_tripod(a: dict, b: dict, c: dict, nav_arr: np.ndarray, rem: list, res: float):
    if not _triple_support_ok((a, b, c)):
        return None
    s1, s2, s3 = tripod_sides(a, b, c, res)
    lo, hi = min(s1, s2, s3), max(s1, s2, s3)
    if not tripod_ratio_ok(lo, hi) or not _triple_edges_clear(((a, b), (b, c), (c, a)), {a["i"], b["i"], c["i"]}, nav_arr, rem, res):
        return None
    ordered, corners, side_m, ang = fit_exact_tripod([a, b, c], res)
    return (tripod_score(lo, hi, s1, s2, s3, (a, b, c)), "tripod", ordered, None, side_m, side_m, ang, corners, list(corners))


def _detect_tripods(cand_nodes: list, nav_arr: np.ndarray, res: float, used: set) -> list:
    rem, cands, out = list(filter(lambda n: n["i"] not in used, cand_nodes)), [], []
    for a in rem:
        for b, c in combinations(near_tripod_nbrs(rem, a, res), 2):
            append_if_some(cands, _check_tripod(a, b, c, nav_arr, rem, res))
    cands.sort(key=lambda t: t[0])
    _claim_greedy(cands, used, out)
    return out


def _px_to_world(ry: float, cx: float, h: int, res: float, ox: float, oy: float) -> list:
    return [round(ox + cx * res, 4), round(oy + ((h - 1) - ry) * res, 4)]


def _format_outline(item: tuple, shape: tuple, meta) -> dict:
    _score, kind, pts, inf_pt, w_len, l_len, ang, ordered, _leg_targets = item
    out = {
        "kind": kind, "corners_px": [[round(cx, 2), round(ry, 2)] for ry, cx in ordered],
        "matched_legs": len(pts), "width_m": round(min(w_len, l_len), 3),
        "length_m": round(max(w_len, l_len), 3), "angle_deg": round(ang, 1),
        "inferred_corner": None, "corners": None,
    }
    stamp_outline_meta(out, ordered, inf_pt, shape, meta, _px_to_world)
    return out


def _nearest_free_shift(pts: list, dy: int, dx: int, nav_free: np.ndarray) -> list:
    h, w = nav_free.shape
    offs = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    cands = ([(y + dy + ro, x + dx + co) for y, x in pts] for ro, co in offs)
    return next(filter(lambda sh: free_shift_ok(sh, nav_free, h, w), cands), pts)


def _build_leg_targets(matched: list) -> dict:
    return {p["i"]: tgt for item in matched for p, tgt in zip(item[2], item[8])}


def _near_any_point(n: dict, ref_pts: list, max_dist: float) -> bool:
    return any(math.hypot(n["y"] - ry, n["x"] - rx) <= max_dist for ry, rx in ref_pts)


def _stamp_pts(out: np.ndarray, pts: list):
    ys, xs = zip(*pts)
    out[list(ys), list(xs)] = True


def _node_near_matched(n: dict, matched_pts: list, bar_pts: list, near_leg_px: float, near_bar_px: float) -> bool:
    if is_near_matched_leg(n) and _near_any_point(n, matched_pts, near_leg_px):
        return True
    return n["n"] <= 2 and _near_any_point(n, bar_pts, near_bar_px)


def _keep_unmatched_node(n: dict, matched_pts: list, bar_pts: list, near_leg_px: float, near_bar_px: float) -> bool:
    return False if _node_near_matched(n, matched_pts, bar_pts, near_leg_px, near_bar_px) else is_unmatched_keep_stats(n)


def _item_leg_targets(matched: list) -> list:
    return [(p["y"], p["x"]) for item in matched for p in item[2]]


def _collect_leg_ref_pts(nodes: list, matched: list) -> tuple:
    matched_pts = _item_leg_targets(matched) + [t for item in matched for t in item[8]]
    return matched_pts, [(n["y"], n["x"]) for n in filter(lambda x: x["bar"], nodes)]


def _node_keep_flag(n: dict, used: set, matched_pts: list, bar_pts: list, near_leg_px: float, near_bar_px: float) -> bool:
    return n["i"] in used or n["bar"] or _keep_unmatched_node(n, matched_pts, bar_pts, near_leg_px, near_bar_px)


def _stamp_one_node(n: dict, pts: list, out: np.ndarray, dropped: np.ndarray, skip: set, targets: dict, used: set, matched_pts: list, bar_pts: list, nav_free: np.ndarray, near_leg_px: float, near_bar_px: float):
    if n["i"] in skip:
        _stamp_pts(dropped, pts)
        return
    if node_has_target(n, pts, out, targets, nav_free, _nearest_free_shift, _stamp_pts):
        return
    _stamp_pts(out if _node_keep_flag(n, used, matched_pts, bar_pts, near_leg_px, near_bar_px) else dropped, pts)


def _stamp_adjusted_legs(nodes: list, comp_pts: dict, used: set, matched: list, nav_free: np.ndarray, res: float, absorbed=None) -> tuple:
    out, dropped = np.zeros(nav_free.shape, dtype=bool), np.zeros(nav_free.shape, dtype=bool)
    targets, (matched_pts, bar_pts) = _build_leg_targets(matched), _collect_leg_ref_pts(nodes, matched)
    near_leg_px, near_bar_px, skip = max(7.0, 0.18 / res), max(4.0, 0.12 / res), absorbed or set()
    for n in nodes:
        _stamp_one_node(n, comp_pts[n["i"]], out, dropped, skip, targets, used, matched_pts, bar_pts, nav_free, near_leg_px, near_bar_px)
    return out, dropped


def _pack_recog_out(kept: np.ndarray, outlines: list, dropped: np.ndarray, return_dropped: bool) -> tuple:
    return (kept, outlines, dropped) if return_dropped else (kept, outlines)


def split_thin_wall_keep(thin_keep: np.ndarray, nav_free: np.ndarray, resolution: float) -> tuple:
    """Split thin wall mask into deep partition stubs and compact close-range tabs."""
    if thin_keep is None or not np.any(thin_keep):
        z = np.zeros_like(nav_free, dtype=bool)
        return z, z.copy()
    min_proj = max(2, int(round(0.08 / max(0.01, float(resolution)))))
    dist, deep, tabs, vis = wall_dist_8(nav_free, min_proj), np.zeros_like(thin_keep, dtype=bool), np.zeros_like(thin_keep, dtype=bool), np.zeros_like(thin_keep, dtype=bool)
    rs, cs = np.nonzero(thin_keep)
    for y0, x0 in zip(rs.tolist(), cs.tolist()):
        split_thin_comp(thin_keep, vis, deep, tabs, dist, y0, x0, min_proj, _bfs_4_pts)
    return deep, tabs


def _tab_claimed(pts: list, leg_near: np.ndarray, corners: list) -> bool:
    return any(pt_tab_claimed(y, x, leg_near, corners) for y, x in pts)


def _stamp_unclaimed_tab_comp(nav_arr, display_arr, pts: list, leg_near, corners: list) -> None:
    if _tab_claimed(pts, leg_near, corners):
        return
    ys, xs = zip(*pts)
    nav_arr[list(ys), list(xs)] = 0
    display_arr[list(ys), list(xs)] = 0


def _outline_corners_rc(outlines: list) -> list:
    return [(p[1], p[0]) for o in (outlines or ()) for p in (o.get("corners_px") or ())]


def _legs_near_mask(kept_legs, tab_keep: np.ndarray) -> np.ndarray:
    has_legs = kept_legs is not None and bool(np.any(kept_legs))
    return _dilate_4(kept_legs, 2) if has_legs else np.zeros_like(tab_keep, dtype=bool)


def apply_unclaimed_wall_tabs(nav_arr: np.ndarray, display_arr: np.ndarray, tab_keep: np.ndarray, kept_legs: np.ndarray, outlines: list) -> None:
    """Stamp compact protruding wall tabs onto nav/display only when unclaimed by furniture legs/outlines."""
    if tab_keep is None or not np.any(tab_keep):
        return
    leg_near, corners, vis = _legs_near_mask(kept_legs, tab_keep), _outline_corners_rc(outlines), np.zeros_like(tab_keep, dtype=bool)
    rs, cs = np.nonzero(tab_keep)
    for y0, x0 in zip(rs.tolist(), cs.tolist()):
        stamp_tab_if_unvis(nav_arr, display_arr, tab_keep, vis, leg_near, corners, y0, x0, _bfs_4_pts, _stamp_unclaimed_tab_comp)


def _inputs_empty(legs_mask, nav_arr, res: float) -> bool:
    if legs_mask is None or nav_arr is None or res >= 0.035:
        return True
    return getattr(legs_mask, "shape", None) != getattr(nav_arr, "shape", None) or not np.any(legs_mask)


def _room_free_mask(nav_free: np.ndarray, island_mask) -> np.ndarray:
    has_isl = island_mask is not None and getattr(island_mask, "shape", None) == nav_free.shape
    return (nav_free | np.asarray(island_mask, dtype=bool)) if has_isl else nav_free


def _recog_empty_out(legs_mask, return_dropped: bool) -> tuple:
    kept_e = legs_mask.copy() if legs_mask is not None else np.zeros((0, 0), dtype=bool)
    return _pack_recog_out(kept_e, [], np.zeros_like(kept_e, dtype=bool), return_dropped)


def recognize_legged_furniture(
    legs_mask: np.ndarray, nav_arr: np.ndarray, resolution: float, meta=None, close_occ=None, return_dropped: bool = False, island_mask=None,
) -> tuple:
    """Group real furniture legs into exact rect4/rect3/tripod/L-corner outlines and drop noise."""
    res = max(0.01, float(resolution))
    if _inputs_empty(legs_mask, nav_arr, res):
        return _recog_empty_out(legs_mask, return_dropped)
    nav_free = nav_arr == 254
    active_legs = np.asarray(legs_mask, dtype=bool) & nav_free
    if not np.any(active_legs):
        return _pack_recog_out(np.zeros_like(active_legs), [], np.zeros_like(active_legs), return_dropped)
    room_free = _room_free_mask(nav_free, island_mask)
    nodes, comp_pts = _extract_leg_nodes(active_legs, nav_free, res, close_occ=close_occ)
    cand_nodes, used = list(filter(lambda n: not n["bar"], nodes)), set()
    matched = _detect_rect4_passes(cand_nodes, nav_arr, res, used) + _detect_rect3(cand_nodes, nav_arr, nav_free, res, used)
    jit_out, jit_absorbed = detect_jittered_rect4(cand_nodes, nav_arr, res, used, _quad_edges_valid, _quad_angles_ok)
    matched.extend(jit_out + _detect_tripods(cand_nodes, nav_arr, res, used) + detect_radial_clusters(cand_nodes, res, used) + detect_l_corner_sections(matched, nodes, used, nav_free, res))
    absorbed = jit_absorbed | refine_satellite_legs(matched, nodes, used, nav_arr, nav_free, room_free, res, _seg_clear, _on_wall_boundary)
    harmonize_similar_furniture(matched, nav_free, room_free, res)
    kept, dropped = _stamp_adjusted_legs(nodes, comp_pts, used, matched, nav_free, res, absorbed=absorbed)
    return _pack_recog_out(kept, [_format_outline(item, active_legs.shape, meta) for item in matched], dropped, return_dropped)


def _default_furniture_outlines_path() -> str:
    return _active_paths()["furniture_outlines_json"]


def _write_outlines_atomic(target: str, data: list) -> None:
    tmp = f"{target}.tmp.{os.getpid()}.json"
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    try:
        with open(tmp, "w", encoding="utf-8") as fp:
            json.dump(data, fp)
        os.replace(tmp, target)
    except Exception:
        remove_tmp_if_exists(tmp, os)
        raise


def _mirror_outlines_if_available(data: list) -> None:
    from web.paths import ha_mirror_root_available
    if not ha_mirror_root_available()[0]:
        return
    hd = _ha_floor_mirror_dir()
    if hd:
        _persist_mirror_outline_dir(hd, data)


def _persist_mirror_outline_dir(d: str, outlines: list) -> None:
    try:
        os.makedirs(d, exist_ok=True)
        persist_outline_dir(d, outlines, os, save_furniture_outlines)
    except OSError:
        pass


def save_furniture_outlines(outlines: list, path: str = None) -> None:
    data = outlines if isinstance(outlines, list) else []
    target = path or _default_furniture_outlines_path()
    _write_outlines_atomic(target, data)
    if path is None:
        _mirror_outlines_if_available(data)


def persist_furniture_outlines(outlines: list, dirs) -> None:
    dir_list = list(dirs)
    if not dir_list:
        return
    persist_outline_dir(dir_list[0], outlines, os, save_furniture_outlines)
    for d in dir_list[1:]:
        _persist_mirror_outline_dir(d, outlines)


def load_furniture_outlines(paths=None) -> list:
    data = _load_json_cached(tuple(paths) if paths else _outline_cache_paths())
    return data if isinstance(data, list) else []
