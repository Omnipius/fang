# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Geometric recognition of legged furniture (rect4, wall-occluded rect3, tripod) and ghost outlines."""

from itertools import combinations
import json
import math
import os

import numpy as np

from map_furniture_fit import (
    detect_l_corner_sections,
    fit_exact_rect3,
    fit_exact_rect4,
    fit_exact_tripod,
    wall_dist_8,
)
from map_furniture_harmonize import detect_jittered_rect4, harmonize_similar_furniture, refine_satellite_legs
from map_leg_cleanup import _comp_centroid, _extract_components_8conn, _is_preserved_bar
from map_polish import _bfs_4_pts, _dilate_4, _load_json_cached

FURNITURE_OUTLINES_JSON = "/homeassistant/neato_nav2/furniture_outlines.json"
_OUTLINE_CACHE_PATHS = (
    "/data/maps/furniture_outlines.json",
    FURNITURE_OUTLINES_JSON,
)


def _extract_leg_nodes(legs_mask: np.ndarray, nav_free: np.ndarray, res: float, close_occ=None) -> tuple:
    wall = ~nav_free
    w1, w2, w3 = _dilate_4(wall, 1), _dilate_4(wall, 2), _dilate_4(wall, 3)
    has_close = close_occ is not None and getattr(close_occ, "shape", None) == legs_mask.shape
    nodes = []
    comp_pts = {}
    for idx, pts in enumerate(_extract_components_8conn(legs_mask)):
        cy, cx = _comp_centroid(pts)
        ys, xs = zip(*pts)
        bh, bw = max(ys) - min(ys) + 1, max(xs) - min(xs) + 1
        d = _wall_dist_bucket(pts, w1, w2, w3)
        is_bar = _is_preserved_bar(len(pts) * res * res, bh, bw, res)
        is_close = has_close and any(bool(close_occ[y, x]) for y, x in pts)
        nodes.append({"i": idx, "y": cy, "x": cx, "n": len(pts), "d": d, "bar": is_bar, "close": is_close})
        comp_pts[idx] = pts
    return nodes, comp_pts


def _wall_dist_bucket(pts: list, w1: np.ndarray, w2: np.ndarray, w3: np.ndarray) -> int:
    if any(w1[y, x] for y, x in pts):
        return 1
    if any(w2[y, x] for y, x in pts):
        return 2
    return 3 if any(w3[y, x] for y, x in pts) else 4


def _seg_clear(nav_arr: np.ndarray, a: dict, b: dict) -> bool:
    steps = max(4, int(math.hypot(b["y"] - a["y"], b["x"] - a["x"])))
    bad = 0
    h, w = nav_arr.shape
    for k in range(2, steps - 1):
        t = k / float(steps)
        ry = max(0, min(h - 1, int(round(a["y"] + t * (b["y"] - a["y"])))))
        rx = max(0, min(w - 1, int(round(a["x"] + t * (b["x"] - a["x"])))))
        if nav_arr[ry, rx] == 205:
            bad += 1
            if bad > 1:
                return False
    return True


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
    for p in active_nodes:
        if p["i"] in excl_ids or p["d"] <= 1 or p["n"] < 2:
            continue
        if _point_on_seg(p, a, b, vx, vy, length, margin, perp_tol):
            return True
    return False


def _corner_angle_deg(p0: dict, p1: dict, p2: dict) -> float:
    v1x, v1y = p0["x"] - p1["x"], p0["y"] - p1["y"]
    v2x, v2y = p2["x"] - p1["x"], p2["y"] - p1["y"]
    den = max(1e-9, math.hypot(v1x, v1y) * math.hypot(v2x, v2y))
    return math.degrees(math.acos(max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / den))))


def _quad_angles_ok(pts: list, max_err: float = 9.0):
    err = 0.0
    for k in range(4):
        d = abs(_corner_angle_deg(pts[(k - 1) % 4], pts[k], pts[(k + 1) % 4]) - 90.0)
        if d > max_err:
            return None
        err += d
    return err


def _quad_edges_valid(pts: list, nav_arr: np.ndarray, active_nodes: list, res: float) -> bool:
    excl = {p["i"] for p in pts}
    for k in range(4):
        a, b = pts[k], pts[(k + 1) % 4]
        if not _seg_clear(nav_arr, a, b) or _edge_has_interior_node(a, b, excl, active_nodes, res):
            return False
    return True


def _quad_dimensions_ok(pts: list, res: float):
    sides = [math.hypot(pts[(k + 1) % 4]["y"] - pts[k]["y"], pts[(k + 1) % 4]["x"] - pts[k]["x"]) * res for k in range(4)]
    if min(sides) < 0.22 or max(sides) > 1.55 or max(sides) / min(sides) > 3.0:
        return None
    e02 = abs(sides[0] - sides[2]) / max(sides[0], sides[2])
    e13 = abs(sides[1] - sides[3]) / max(sides[1], sides[3])
    if max(e02, e13) > 0.14 and max(abs(sides[0] - sides[2]), abs(sides[1] - sides[3])) > 0.06:
        return None
    d0 = math.hypot(pts[2]["y"] - pts[0]["y"], pts[2]["x"] - pts[0]["x"]) * res
    d1 = math.hypot(pts[3]["y"] - pts[1]["y"], pts[3]["x"] - pts[1]["x"]) * res
    if abs(d0 - d1) > max(0.06, 0.09 * max(d0, d1)):
        return None
    return sides, e02 + e13, abs(d0 - d1) / max(d0, d1)


def _quad_score(pts: list, dims: tuple, ang_err: float) -> float:
    sides, opp_err, diag_err = dims
    ns = [p["n"] for p in pts]
    area = 0.5 * (sides[0] + sides[2]) * 0.5 * (sides[1] + sides[3])
    ang_mod = math.degrees(math.atan2(pts[1]["y"] - pts[0]["y"], pts[1]["x"] - pts[0]["x"])) % 90.0
    oblique_pen = 0.25 * min(ang_mod, 90.0 - ang_mod) if area > 0.40 else 0.0
    wall_pen = 2.0 * sum(1 for p in pts if p["d"] == 1 and p["n"] < 4)
    return ang_err + 30.0 * opp_err + 25.0 * diag_err + 0.4 * (max(ns) - min(ns)) + 3.0 * ns.count(1) + 1.5 * area + oblique_pen + wall_pen


def _quad_legs_valid(pts: list) -> bool:
    return sum(1 for p in pts if p["d"] >= 2) >= 2 and not any(p["d"] == 1 and p["n"] < 2 for p in pts)


def _check_rect4(quad: list, nav_arr: np.ndarray, active_nodes: list, res: float):
    my, mx = sum(p["y"] for p in quad) / 4.0, sum(p["x"] for p in quad) / 4.0
    pts = sorted(quad, key=lambda p: math.atan2(p["y"] - my, p["x"] - mx))
    dims = _quad_dimensions_ok(pts, res) if _quad_legs_valid(pts) else None
    if dims is None:
        return None
    ang_err = _quad_angles_ok(pts, 9.0)
    if ang_err is None or not _quad_edges_valid(pts, nav_arr, active_nodes, res):
        return None
    score = _quad_score(pts, dims, ang_err)
    if score > 24.0:
        return None
    corners, w_len, l_len, ang = fit_exact_rect4(pts, res)
    return (score, "rect4", pts, None, w_len, l_len, ang, corners, list(corners))


def _quad_nbrs(quad_pool: list, a: dict, res: float) -> list:
    return [b for b in quad_pool if b["i"] > a["i"] and 0.22 <= math.hypot(b["y"] - a["y"], b["x"] - a["x"]) * res <= 1.85]


def _collect_rect4_cands(active: list, nav_arr: np.ndarray, res: float) -> list:
    quad_pool = [n for n in active if not (n["d"] == 1 and n["n"] < 2)]
    cands = []
    for a in quad_pool:
        items = (_check_rect4([a, b, c, d], nav_arr, active, res) for b, c, d in combinations(_quad_nbrs(quad_pool, a, res), 3))
        cands.extend(it for it in items if it is not None)
    return cands


def _detect_rect4_passes(cand_nodes: list, nav_arr: np.ndarray, res: float, used: set) -> list:
    found = []
    for _pass in range(2):
        active = [n for n in cand_nodes if n["i"] not in used]
        cands = _collect_rect4_cands(active, nav_arr, res)
        cands.sort(key=lambda t: t[0])
        if _claim_greedy(cands, used, found) == 0:
            break
    return found


def _claim_greedy(cands: list, used: set, out: list) -> int:
    added = 0
    for item in cands:
        ids = {p["i"] for p in item[2]}
        if ids & used:
            continue
        used |= ids
        out.append(item)
        added += 1
    return added


def _on_wall_boundary(nav_free: np.ndarray, iy: int, ix: int, res: float) -> bool:
    h, w = nav_free.shape
    if not (0 <= iy < h and 0 <= ix < w):
        return False
    rad = max(2, int(round(0.08 / res)))
    patch = nav_free[max(0, iy - rad) : min(h, iy + rad + 1), max(0, ix - rad) : min(w, ix + rad + 1)]
    return bool(np.any(patch) and np.any(~patch))


def _is_weak_wall_pt(p: dict) -> bool:
    return p["d"] == 1 and p["n"] < 2


def _triple_support_ok(pts: tuple) -> bool:
    return (
        not any(_is_weak_wall_pt(p) for p in pts)
        and sum(p["d"] >= 2 for p in pts) >= 2
        and sum((p["d"] >= 3 or p["n"] >= 4) for p in pts) >= 2
    )


def _triple_edges_clear(edges: tuple, excl: set, nav_arr: np.ndarray, rem: list, res: float) -> bool:
    return all(_seg_clear(nav_arr, u, v) and not _edge_has_interior_node(u, v, excl, rem, res) for u, v in edges)


def _rect3_score(pts: tuple, l1: float, l2: float, ang_err: float) -> float:
    return ang_err + 3.5 * sum(1 for p in pts if p["n"] == 1) + 1.5 * (l1 * l2) + 4.0 * sum(1 for p in pts if p["d"] == 1)


def _check_rect3(a: dict, b: dict, c: dict, nav_arr: np.ndarray, nav_free: np.ndarray, rem: list, res: float):
    if not _triple_support_ok((a, b, c)):
        return None
    l1, l2 = math.hypot(a["y"] - b["y"], a["x"] - b["x"]) * res, math.hypot(c["y"] - b["y"], c["x"] - b["x"]) * res
    ang_err = abs(_corner_angle_deg(a, b, c) - 90.0)
    if max(l1, l2) / min(l1, l2) > 2.6 or ang_err > 8.0 or not _on_wall_boundary(nav_free, int(round(a["y"] + c["y"] - b["y"])), int(round(a["x"] + c["x"] - b["x"])), res):
        return None
    if not _triple_edges_clear(((a, b), (b, c)), {a["i"], b["i"], c["i"]}, nav_arr, rem, res):
        return None
    corners, inf_d, lu, lv, ang = fit_exact_rect3(a, b, c, res)
    return (_rect3_score((a, b, c), l1, l2, ang_err), "rect3", [a, b, c], inf_d, lu, lv, ang, list(corners) + [inf_d], corners)


def _rect3_nbrs(rem: list, b: dict, res: float) -> list:
    return [p for p in rem if p["i"] != b["i"] and 0.22 <= math.hypot(p["y"] - b["y"], p["x"] - b["x"]) * res <= 1.35]


def _detect_rect3(cand_nodes: list, nav_arr: np.ndarray, nav_free: np.ndarray, res: float, used: set) -> list:
    rem, cands, out = [n for n in cand_nodes if n["i"] not in used], [], []
    for b in rem:
        for a, c in combinations(_rect3_nbrs(rem, b, res), 2):
            item = _check_rect3(a, b, c, nav_arr, nav_free, rem, res)
            if item is not None:
                cands.append(item)
    cands.sort(key=lambda t: t[0])
    _claim_greedy(cands, used, out)
    return out


def _check_tripod(a: dict, b: dict, c: dict, nav_arr: np.ndarray, rem: list, res: float):
    if not _triple_support_ok((a, b, c)):
        return None
    s1 = math.hypot(a["y"] - b["y"], a["x"] - b["x"]) * res
    s2 = math.hypot(b["y"] - c["y"], b["x"] - c["x"]) * res
    s3 = math.hypot(c["y"] - a["y"], c["x"] - a["x"]) * res
    lo, hi = min(s1, s2, s3), max(s1, s2, s3)
    if lo < 0.22 or hi > 0.85 or (hi / lo) > 1.25:
        return None
    if not _triple_edges_clear(((a, b), (b, c), (c, a)), {a["i"], b["i"], c["i"]}, nav_arr, rem, res):
        return None
    ordered, corners, side_m, ang = fit_exact_tripod([a, b, c], res)
    mean_s = (s1 + s2 + s3) / 3.0
    n_weak = sum(1 for p in (a, b, c) if p["n"] == 1)
    return ((hi / lo - 1.0) * 20.0 + 3.5 * n_weak + 1.5 * mean_s, "tripod", ordered, None, side_m, side_m, ang, corners, list(corners))


def _detect_tripods(cand_nodes: list, nav_arr: np.ndarray, res: float, used: set) -> list:
    rem = [n for n in cand_nodes if n["i"] not in used]
    cands = []
    for a, b, c in combinations(rem, 3):
        item = _check_tripod(a, b, c, nav_arr, rem, res)
        if item is not None:
            cands.append(item)
    cands.sort(key=lambda t: t[0])
    out = []
    _claim_greedy(cands, used, out)
    return out


def _px_to_world(ry: float, cx: float, h: int, res: float, ox: float, oy: float) -> list:
    return [round(ox + cx * res, 4), round(oy + ((h - 1) - ry) * res, 4)]


def _format_outline(item: tuple, shape: tuple, meta) -> dict:
    _score, kind, pts, inf_pt, w_len, l_len, ang, ordered, _leg_targets = item
    corners_px = [[round(cx, 2), round(ry, 2)] for ry, cx in ordered]
    out = {
        "kind": kind,
        "corners_px": corners_px,
        "matched_legs": len(pts),
        "width_m": round(min(w_len, l_len), 3),
        "length_m": round(max(w_len, l_len), 3),
        "angle_deg": round(ang, 1),
        "inferred_corner": None,
        "corners": None,
    }
    if meta:
        res = float(meta.get("resolution", 0.02))
        origin = meta.get("origin") or [0.0, 0.0]
        ox, oy = float(origin[0]), float(origin[1])
        out["corners"] = [_px_to_world(ry, cx, shape[0], res, ox, oy) for ry, cx in ordered]
        if inf_pt is not None:
            out["inferred_corner"] = _px_to_world(inf_pt[0], inf_pt[1], shape[0], res, ox, oy)
    return out


def _nearest_free_shift(pts: list, dy: int, dx: int, nav_free: np.ndarray) -> list:
    h, w = nav_free.shape
    for r_off, c_off in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
        shifted = [(y + dy + r_off, x + dx + c_off) for y, x in pts]
        if all(0 <= y < h and 0 <= x < w and nav_free[y, x] for y, x in shifted):
            return shifted
    return pts


def _build_leg_targets(matched: list) -> dict:
    targets = {}
    for item in matched:
        for p, tgt in zip(item[2], item[8]):
            targets[p["i"]] = tgt
    return targets


def _near_any_point(n: dict, ref_pts: list, max_dist: float) -> bool:
    return any(math.hypot(n["y"] - ry, n["x"] - rx) <= max_dist for ry, rx in ref_pts)


def _stamp_pts(out: np.ndarray, pts: list):
    ys, xs = zip(*pts)
    out[list(ys), list(xs)] = True


def _node_near_matched(n: dict, matched_pts: list, bar_pts: list, near_leg_px: float, near_bar_px: float) -> bool:
    if (n["n"] <= 3 or (n["n"] <= 4 and not n["close"])) and _near_any_point(n, matched_pts, near_leg_px):
        return True
    return n["n"] <= 2 and _near_any_point(n, bar_pts, near_bar_px)


def _keep_unmatched_node(n: dict, matched_pts: list, bar_pts: list, near_leg_px: float, near_bar_px: float) -> bool:
    if _node_near_matched(n, matched_pts, bar_pts, near_leg_px, near_bar_px):
        return False
    return n["n"] >= 8 or (n["d"] >= 3 and n["n"] >= 4) or (n["d"] >= 4 and n["close"])


def _collect_leg_ref_pts(nodes: list, matched: list) -> tuple:
    matched_pts = [(p["y"], p["x"]) for item in matched for p in item[2]] + [t for item in matched for t in item[8]]
    bar_pts = [(n["y"], n["x"]) for n in nodes if n["bar"]]
    return matched_pts, bar_pts


def _stamp_adjusted_legs(nodes: list, comp_pts: dict, used: set, matched: list, nav_free: np.ndarray, res: float, absorbed=None) -> tuple:
    out = np.zeros(nav_free.shape, dtype=bool)
    dropped = np.zeros(nav_free.shape, dtype=bool)
    targets = _build_leg_targets(matched)
    matched_pts, bar_pts = _collect_leg_ref_pts(nodes, matched)
    near_leg_px, near_bar_px = max(7.0, 0.18 / res), max(4.0, 0.12 / res)
    skip = absorbed or set()
    for n in nodes:
        pts = comp_pts[n["i"]]
        if n["i"] in skip:
            _stamp_pts(dropped, pts)
        elif n["i"] in targets:
            ty, tx = targets[n["i"]]
            _stamp_pts(out, _nearest_free_shift(pts, int(round(ty - n["y"])), int(round(tx - n["x"])), nav_free))
        elif n["i"] in used or n["bar"] or _keep_unmatched_node(n, matched_pts, bar_pts, near_leg_px, near_bar_px):
            _stamp_pts(out, pts)
        else:
            _stamp_pts(dropped, pts)
    return out, dropped


def _pack_recog_out(kept: np.ndarray, outlines: list, dropped: np.ndarray, return_dropped: bool) -> tuple:
    return (kept, outlines, dropped) if return_dropped else (kept, outlines)


def split_thin_wall_keep(thin_keep: np.ndarray, nav_free: np.ndarray, resolution: float) -> tuple:
    """Split thin wall mask into deep partition stubs and compact close-range tabs."""
    if thin_keep is None or not np.any(thin_keep):
        z = np.zeros_like(nav_free, dtype=bool)
        return z, z.copy()
    min_proj = max(2, int(round(0.08 / max(0.01, float(resolution)))))
    dist = wall_dist_8(nav_free, min_proj)
    deep = np.zeros_like(thin_keep, dtype=bool)
    tabs = np.zeros_like(thin_keep, dtype=bool)
    vis = np.zeros_like(thin_keep, dtype=bool)
    rs, cs = np.nonzero(thin_keep)
    for y0, x0 in zip(rs.tolist(), cs.tolist()):
        if vis[y0, x0]:
            continue
        pts = _bfs_4_pts(thin_keep, vis, y0, x0)
        ys, xs = zip(*pts)
        target = deep if max(int(dist[y, x]) for y, x in pts) >= min_proj else tabs
        target[list(ys), list(xs)] = True
    return deep, tabs


def _tab_claimed(pts: list, leg_near: np.ndarray, corners: list) -> bool:
    for y, x in pts:
        if leg_near[y, x] or any(math.hypot(y - cy, x - cx) <= 2.5 for cy, cx in corners):
            return True
    return False


def _stamp_unclaimed_tab_comp(nav_arr, display_arr, pts: list, leg_near, corners: list) -> None:
    if _tab_claimed(pts, leg_near, corners):
        return
    ys, xs = zip(*pts)
    nav_arr[list(ys), list(xs)] = 0
    display_arr[list(ys), list(xs)] = 0


def _outline_corners_rc(outlines: list) -> list:
    return [(p[1], p[0]) for o in (outlines or ()) for p in (o.get("corners_px") or ())]


def apply_unclaimed_wall_tabs(nav_arr: np.ndarray, display_arr: np.ndarray, tab_keep: np.ndarray, kept_legs: np.ndarray, outlines: list) -> None:
    """Stamp compact protruding wall tabs onto nav/display only when unclaimed by furniture legs/outlines."""
    if tab_keep is None or not np.any(tab_keep):
        return
    leg_near = _dilate_4(kept_legs, 2) if (kept_legs is not None and np.any(kept_legs)) else np.zeros_like(tab_keep, dtype=bool)
    corners, vis = _outline_corners_rc(outlines), np.zeros_like(tab_keep, dtype=bool)
    rs, cs = np.nonzero(tab_keep)
    for y0, x0 in zip(rs.tolist(), cs.tolist()):
        if not vis[y0, x0]:
            _stamp_unclaimed_tab_comp(nav_arr, display_arr, _bfs_4_pts(tab_keep, vis, y0, x0), leg_near, corners)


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
    cand_nodes, used = [n for n in nodes if not n["bar"]], set()
    matched = _detect_rect4_passes(cand_nodes, nav_arr, res, used)
    matched.extend(_detect_rect3(cand_nodes, nav_arr, nav_free, res, used))
    jit_out, jit_absorbed = detect_jittered_rect4(cand_nodes, nav_arr, res, used, _quad_edges_valid, _quad_angles_ok)
    matched.extend(jit_out + _detect_tripods(cand_nodes, nav_arr, res, used) + detect_l_corner_sections(matched, nodes, used, nav_free, res))
    absorbed = jit_absorbed | refine_satellite_legs(matched, nodes, used, nav_arr, nav_free, room_free, res, _seg_clear, _on_wall_boundary)
    harmonize_similar_furniture(matched, nav_free, room_free, res)
    kept, dropped = _stamp_adjusted_legs(nodes, comp_pts, used, matched, nav_free, res, absorbed=absorbed)
    return _pack_recog_out(kept, [_format_outline(item, active_legs.shape, meta) for item in matched], dropped, return_dropped)


def save_furniture_outlines(outlines: list, path: str = None) -> None:
    target = path or FURNITURE_OUTLINES_JSON
    tmp = f"{target}.tmp.{os.getpid()}.json"
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    try:
        with open(tmp, "w", encoding="utf-8") as fp:
            json.dump(outlines if isinstance(outlines, list) else [], fp)
        os.replace(tmp, target)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def persist_furniture_outlines(outlines: list, dirs) -> None:
    for d in dirs:
        if d and os.path.isdir(d):
            save_furniture_outlines(outlines, os.path.join(d, "furniture_outlines.json"))


def load_furniture_outlines(paths=None) -> list:
    data = _load_json_cached(tuple(paths) if paths else _OUTLINE_CACHE_PATHS)
    return data if isinstance(data, list) else []
