# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Exact rectangle/equilateral-triangle fitting and L-corner modular furniture completion."""

import math

import numpy as np


def _unit(vx: float, vy: float):
    mag = math.hypot(vx, vy)
    return (vx / mag, vy / mag) if mag > 1e-9 else (1.0, 0.0)


def _snap_cardinal_frame(ux: float, uy: float, max_snap_deg: float = 4.5):
    ang = math.degrees(math.atan2(uy, ux))
    snapped_deg = round(ang / 90.0) * 90.0
    if abs(ang - snapped_deg) > max_snap_deg:
        return None
    rad = math.radians(snapped_deg)
    return math.cos(rad), math.sin(rad)


def _quad_corner_from_uv(cx: float, cy: float, a: float, b: float, ux: float, uy: float, vx: float, vy: float, u: float, v: float) -> tuple:
    su = 1.0 if u >= 0.0 else -1.0
    sv = 1.0 if v >= 0.0 else -1.0
    return (cy + su * a * uy + sv * b * vy, cx + su * a * ux + sv * b * vx)


def _project_rect_uv(pts: list, ux: float, uy: float) -> tuple:
    vx, vy = -uy, ux
    cy, cx = sum(p["y"] for p in pts) / 4.0, sum(p["x"] for p in pts) / 4.0
    us = [(p["x"] - cx) * ux + (p["y"] - cy) * uy for p in pts]
    vs = [(p["x"] - cx) * vx + (p["y"] - cy) * vy for p in pts]
    return cx, cy, vx, vy, us, vs


def _build_rect4_corners(pts: list, ux: float, uy: float):
    cx, cy, vx, vy, us, vs = _project_rect_uv(pts, ux, uy)
    a, b = sum(abs(u) for u in us) / 4.0, sum(abs(v) for v in vs) / 4.0
    corners = [_quad_corner_from_uv(cx, cy, a, b, ux, uy, vx, vy, u, v) for u, v in zip(us, vs)]
    return corners, a, b


def _max_disp(pts: list, corners: list) -> float:
    return max(math.hypot(p["y"] - q[0], p["x"] - q[1]) for p, q in zip(pts, corners))


def fit_exact_rect4(pts: list, res: float) -> tuple:
    """Least-squares exact rectangle (90.0 deg corners, equal opposite sides) for 4 ordered legs."""
    # Opposite-side averages aligned to same frame direction
    eux = (pts[1]["x"] - pts[0]["x"]) + (pts[2]["x"] - pts[3]["x"])
    euy = (pts[1]["y"] - pts[0]["y"]) + (pts[2]["y"] - pts[3]["y"])
    evx = (pts[3]["x"] - pts[0]["x"]) + (pts[2]["x"] - pts[1]["x"])
    evy = (pts[3]["y"] - pts[0]["y"]) + (pts[2]["y"] - pts[1]["y"])
    # Rotate e_v by +-90 deg so it aligns with e_u
    rx, ry = (-evy, evx) if (eux * (-evy) + euy * evx) >= 0 else (evy, -evx)
    ux, uy = _unit(eux + rx, euy + ry)
    corners, a, b = _build_rect4_corners(pts, ux, uy)
    card = _snap_cardinal_frame(ux, uy, 4.5)
    if card is not None:
        c_corners, ca, cb = _build_rect4_corners(pts, card[0], card[1])
        if _max_disp(pts, c_corners) <= 2.5:
            ux, uy = card
            corners, a, b = c_corners, ca, cb
    ang = math.degrees(math.atan2(uy, ux))
    return corners, 2.0 * a * res, 2.0 * b * res, ang


def _build_rect3_corners(a: dict, b: dict, c: dict, ux: float, uy: float):
    vx, vy = -uy, ux
    # Ensure (a-b) aligns with +u and (c-b) aligns with +v (or flip v sign)
    if (c["x"] - b["x"]) * vx + (c["y"] - b["y"]) * vy < 0:
        vx, vy = -vx, -vy
    ua = (a["x"] - b["x"]) * ux + (a["y"] - b["y"]) * uy
    va = (a["x"] - b["x"]) * vx + (a["y"] - b["y"]) * vy
    uc = (c["x"] - b["x"]) * ux + (c["y"] - b["y"]) * uy
    vc = (c["x"] - b["x"]) * vx + (c["y"] - b["y"]) * vy
    # Split residual evenly across the 3 measured legs
    dbx = 0.5 * (uc * ux + va * vx)
    dby = 0.5 * (uc * uy + va * vy)
    qbx, qby = b["x"] + dbx, b["y"] + dby
    lu = ua - 0.5 * uc
    lv = vc - 0.5 * va
    qax, qay = qbx + lu * ux, qby + lu * uy
    qcx, qcy = qbx + lv * vx, qby + lv * vy
    qdx, qdy = qax + qcx - qbx, qay + qcy - qby
    return [(qay, qax), (qby, qbx), (qcy, qcx)], (qdy, qdx), abs(lu), abs(lv)


def fit_exact_rect3(a: dict, b: dict, c: dict, res: float) -> tuple:
    """Least-squares exact right-angle rectangle from 3 legs (a, corner b, c) plus inferred 4th d."""
    u0x, u0y = _unit(a["x"] - b["x"], a["y"] - b["y"])
    v0x, v0y = _unit(c["x"] - b["x"], c["y"] - b["y"])
    rx, ry = (-v0y, v0x) if (u0x * (-v0y) + u0y * v0x) >= 0 else (v0y, -v0x)
    ux, uy = _unit(u0x + rx, u0y + ry)
    corners, inf_d, lu, lv = _build_rect3_corners(a, b, c, ux, uy)
    card = _snap_cardinal_frame(ux, uy, 4.5)
    if card is not None:
        cc, cd, clu, clv = _build_rect3_corners(a, b, c, card[0], card[1])
        if _max_disp([a, b, c], cc) <= 2.5:
            ux, uy = card
            corners, inf_d, lu, lv = cc, cd, clu, clv
    ang = math.degrees(math.atan2(uy, ux))
    return corners, inf_d, lu * res, lv * res, ang


def fit_exact_tripod(pts: list, res: float) -> tuple:
    """Procrustes best-fit exact equilateral triangle (60.0 deg corners, equal sides) for 3 legs."""
    cy = sum(p["y"] for p in pts) / 3.0
    cx = sum(p["x"] for p in pts) / 3.0
    ordered = sorted(pts, key=lambda p: math.atan2(p["y"] - cy, p["x"] - cx))
    # Average vectors rotated back by 0, -120, -240 deg
    rx = ry = 0.0
    for k, p in enumerate(ordered):
        rad = -math.radians(120.0 * k)
        ca, sa = math.cos(rad), math.sin(rad)
        dx, dy = p["x"] - cx, p["y"] - cy
        rx += dx * ca - dy * sa
        ry += dx * sa + dy * ca
    rx /= 3.0
    ry /= 3.0
    corners = []
    for k in range(3):
        rad = math.radians(120.0 * k)
        ca, sa = math.cos(rad), math.sin(rad)
        corners.append((cy + rx * sa + ry * ca, cx + rx * ca - ry * sa))
    side_m = math.sqrt(3.0) * math.hypot(rx, ry) * res
    ang = math.degrees(math.atan2(corners[1][0] - corners[0][0], corners[1][1] - corners[0][1]))
    return ordered, corners, side_m, ang


def _bbox_from_corners(corners: list) -> tuple:
    ys = [p[0] for p in corners]
    xs = [p[1] for p in corners]
    return min(ys), max(ys), min(xs), max(xs)


def _is_large_cardinal_rect(item: tuple) -> bool:
    if item[1] != "rect4":
        return False
    w_len, l_len, ang = item[4], item[5], item[6]
    card_off = min(ang % 90.0, 90.0 - (ang % 90.0))
    return min(w_len, l_len) >= 0.55 and card_off <= 6.0


def _boxes_overlap_ratio(a: tuple, b: tuple) -> float:
    iy0, iy1 = max(a[0], b[0]), min(a[1], b[1])
    ix0, ix1 = max(a[2], b[2]), min(a[3], b[3])
    if iy1 <= iy0 or ix1 <= ix0:
        return 0.0
    inter = (iy1 - iy0) * (ix1 - ix0)
    min_area = max(1e-6, min((a[1] - a[0]) * (a[3] - a[2]), (b[1] - b[0]) * (b[3] - b[2])))
    return inter / min_area


def _box_gap_m(a: tuple, b: tuple, res: float) -> float:
    return max(0.0, max(a[0] - b[1], b[0] - a[1], a[2] - b[3], b[2] - a[3])) * res


def _junction_box_ok(box: tuple, ba: tuple, bb: tuple, res: float) -> bool:
    bh_m, bw_m = (box[1] - box[0]) * res, (box[3] - box[2]) * res
    if not (0.55 <= min(bh_m, bw_m) and max(bh_m, bw_m) <= 1.40 and max(bh_m, bw_m) / min(bh_m, bw_m) <= 1.65):
        return False
    return _box_gap_m(ba, box, res) <= 0.55 and _box_gap_m(bb, box, res) <= 0.55


def _l_junction_boxes(ba: tuple, bb: tuple, res: float) -> list:
    """Return all valid orthogonal L-corner intersection boxes between disjoint rects ba and bb."""
    ay0, ay1, ax0, ax1 = ba
    by0, by1, bx0, bx1 = bb
    if (min(ay1, by1) - max(ay0, by0)) > -0.02 / res or (min(ax1, bx1) - max(ax0, bx0)) > -0.02 / res:
        return []
    return [box for box in ((ay0, ay1, bx0, bx1), (by0, by1, ax0, ax1)) if _junction_box_ok(box, ba, bb, res)]


def _match_box_corners(box: tuple, nodes: list, used: set, res: float) -> tuple:
    y0, y1, x0, x1 = box
    tol = max(4.0, 0.18 / res)
    corners = [(y0, x0), (y0, x1), (y1, x1), (y1, x0)]
    hits, corner_ids = [], set()
    for n in nodes:
        if n["i"] in used:
            continue
        matched_c = [k for k, (cy, cx) in enumerate(corners) if math.hypot(n["y"] - cy, n["x"] - cx) <= tol]
        if matched_c:
            hits.append(n)
            corner_ids.update(matched_c)
    return hits, corner_ids


def _box_hits_and_free(box: tuple, nodes: list, used: set, nav_free: np.ndarray, res: float):
    y0, y1, x0, x1 = box
    h, w = nav_free.shape
    iy0, iy1 = max(0, int(round(y0))), min(h, int(round(y1)) + 1)
    ix0, ix1 = max(0, int(round(x0))), min(w, int(round(x1)) + 1)
    if iy1 <= iy0 or ix1 <= ix0:
        return False, [], 0
    if float(np.count_nonzero(nav_free[iy0:iy1, ix0:ix1])) / float((iy1 - iy0) * (ix1 - ix0)) < 0.85:
        return False, [], 0
    hits, corner_ids = _match_box_corners(box, nodes, used, res)
    has_int_leg = any(not n["bar"] and n["d"] >= 2 for n in hits)
    return (len(corner_ids) >= 2 and has_int_leg), hits, len(corner_ids)


def _l_box_available(box: tuple, matched: list, added: list) -> bool:
    for item in matched + added:
        if _boxes_overlap_ratio(box, _bbox_from_corners(item[7])) > 0.15:
            return False
    return True


def _snap_node_to_box(n: dict, y0: float, y1: float, x0: float, x1: float, tol: float) -> tuple:
    if abs(n["y"] - y0) <= tol:
        y0 = n["y"]
    elif abs(n["y"] - y1) <= tol:
        y1 = n["y"]
    if abs(n["x"] - x0) <= tol:
        x0 = n["x"]
    elif abs(n["x"] - x1) <= tol:
        x1 = n["x"]
    return y0, y1, x0, x1


def _snap_l_box_to_hits(box: tuple, hits: list, res: float) -> tuple:
    y0, y1, x0, x1 = box
    tol = max(3.0, 0.16 / res)
    for n in hits:
        if not n["bar"] and n["d"] >= 2:
            y0, y1, x0, x1 = _snap_node_to_box(n, y0, y1, x0, x1, tol)
    return y0, y1, x0, x1


def _eval_l_box_cand(box: tuple, matched: list, added: list, nodes: list, used: set, nav_free: np.ndarray, res: float):
    if not _l_box_available(box, matched, added):
        return None
    ok, hits, n_corners = _box_hits_and_free(box, nodes, used, nav_free, res)
    snapped = _snap_l_box_to_hits(box, hits, res) if ok else None
    if snapped is None or not _l_box_available(snapped, matched, added):
        return None
    return (n_corners, len(hits)), snapped, hits


def _best_l_box_cand(ba: tuple, bb: tuple, matched: list, added: list, nodes: list, used: set, nav_free: np.ndarray, res: float):
    best = None
    for box in _l_junction_boxes(ba, bb, res):
        cand = _eval_l_box_cand(box, matched, added, nodes, used, nav_free, res)
        if cand is not None and (best is None or cand[0] > best[0]):
            best = cand
    return best


def _try_make_l_corner(ba: tuple, bb: tuple, matched: list, added: list, nodes: list, used: set, nav_free: np.ndarray, res: float):
    best = _best_l_box_cand(ba, bb, matched, added, nodes, used, nav_free, res)
    if best is None:
        return None
    (sy0, sy1, sx0, sx1), hits = best[1], best[2]
    leg_hits = [n for n in hits if not n["bar"]]
    used.update(n["i"] for n in leg_hits)
    return (0.0, "rect4", leg_hits, None, (sx1 - sx0) * res, (sy1 - sy0) * res, 0.0, [(sy0, sx0), (sy0, sx1), (sy1, sx1), (sy1, sx0)], [])


def dilate_8(mask: np.ndarray) -> np.ndarray:
    """Single-step 8-connected (Chebyshev) binary dilation with False border."""
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    return (
        p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
        | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:]
    )


def wall_dist_8(nav_free: np.ndarray, min_proj: int) -> np.ndarray:
    """8-connected Chebyshev distance (in cells) from ~nav_free, clamped at min_proj + 3."""
    dist = np.zeros(nav_free.shape, dtype=np.int32)
    cur = ~nav_free
    for step in range(1, min_proj + 3):
        nxt = dilate_8(cur)
        dist[(~cur) & nxt] = step
        cur = nxt
    dist[nav_free & (~cur)] = min_proj + 3
    return dist


def _append_l_corners_for(ba: tuple, rest: list, matched: list, added: list, nodes: list, used: set, nav_free: np.ndarray, res: float):
    for other in rest:
        item = _try_make_l_corner(ba, _bbox_from_corners(other[7]), matched, added, nodes, used, nav_free, res)
        if item is not None:
            added.append(item)


def detect_l_corner_sections(matched: list, nodes: list, used: set, nav_free: np.ndarray, res: float) -> list:
    """Complete modular L-corner sections (e.g., corner couch unit) backed by sensor hits."""
    eff_res = max(0.01, float(res))
    large = [m for m in matched if _is_large_cardinal_rect(m) and m[7]]
    if len(large) < 2:
        return []
    added = []
    for i in range(len(large)):
        _append_l_corners_for(_bbox_from_corners(large[i][7]), large[i + 1 :], matched, added, nodes, used, nav_free, eff_res)
    return added
