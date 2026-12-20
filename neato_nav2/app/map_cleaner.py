#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Clean noisy SLAM occupancy grids into crisp enclosed floor envelopes."""

from collections import deque
import math
import os
import shutil

import numpy as np
from PIL import Image, ImageDraw


def _morph(mask: np.ndarray, radius: int, cross: bool, dilate_op: bool) -> np.ndarray:
    r = int(radius)
    if r <= 0:
        return mask.copy()
    h, w = mask.shape
    pad_val = False if dilate_op else True
    padded = np.pad(mask, r, mode="constant", constant_values=pad_val)
    out = np.zeros((h, w), dtype=bool) if dilate_op else np.ones((h, w), dtype=bool)
    r2 = r * r
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if cross and (abs(dx) + abs(dy) > r):
                continue
            if (not cross) and (dx * dx + dy * dy > r2):
                continue
            sl = padded[r + dy : r + dy + h, r + dx : r + dx + w]
            if dilate_op:
                out |= sl
            else:
                out &= sl
    return out


def _trace_boundary_polygons(mask: np.ndarray) -> list:
    h, w = mask.shape
    edges = {}
    ys, xs = np.where(mask)
    for y_np, x_np in zip(ys.tolist(), xs.tolist()):
        y, x = int(y_np), int(x_np)
        if y == 0 or not mask[y - 1, x]:
            edges.setdefault((x, y), []).append((x + 1, y))
        if x == w - 1 or not mask[y, x + 1]:
            edges.setdefault((x + 1, y), []).append((x + 1, y + 1))
        if y == h - 1 or not mask[y + 1, x]:
            edges.setdefault((x + 1, y + 1), []).append((x, y + 1))
        if x == 0 or not mask[y, x - 1]:
            edges.setdefault((x, y + 1), []).append((x, y))

    polys = []
    used = set()
    for start, nxts in list(edges.items()):
        for n0 in nxts:
            if (start, n0) in used:
                continue
            loop = [start]
            cur = n0
            used.add((start, n0))
            while cur != start:
                loop.append(cur)
                cands = [p for p in edges.get(cur, []) if (cur, p) not in used]
                if not cands:
                    break
                nxt = cands[0]
                used.add((cur, nxt))
                cur = nxt
            if len(loop) >= 4:
                polys.append(loop)
    return polys


def _dp_simplify_closed(pts: list, eps: float) -> list:
    if len(pts) <= 3:
        return list(pts)

    def _dp(seg: list) -> list:
        if len(seg) <= 2:
            return seg
        ax, ay = seg[0]
        bx, by = seg[-1]
        vx, vy = bx - ax, by - ay
        v2 = vx * vx + vy * vy
        bi, bd = 0, -1.0
        for i in range(1, len(seg) - 1):
            px, py = seg[i]
            if v2 < 1e-9:
                d = math.hypot(px - ax, py - ay)
            else:
                t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / v2))
                d = math.hypot(px - (ax + t * vx), py - (ay + t * vy))
            if d > bd:
                bd, bi = d, i
        if bd > eps:
            return _dp(seg[: bi + 1])[:-1] + _dp(seg[bi:])
        return [seg[0], seg[-1]]

    far_i = max(range(1, len(pts)), key=lambda i: (pts[i][0] - pts[0][0]) ** 2 + (pts[i][1] - pts[0][1]) ** 2)
    a = _dp(pts[: far_i + 1])
    b = _dp(pts[far_i:] + [pts[0]])
    return a[:-1] + b[:-1]


def _find_ajar_door_wedges(poly: list, resolution: float = 0.05) -> list:
    """Detect acute angled partial door wedges protruding into free floor so they can be opened."""
    pts = [tuple(map(float, p)) for p in poly]
    if len(pts) < 5:
        return []
    area2 = sum(
        pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1]
        for i in range(len(pts))
    )
    if area2 < 0:
        pts.reverse()

    def is_diagonal(ax: float, ay: float, bx: float, by: float) -> bool:
        ang = abs(math.degrees(math.atan2(by - ay, bx - ax))) % 90.0
        return min(ang, 90.0 - ang) >= 14.0

    wedges = []
    removed_any = True
    while removed_any and len(pts) >= 5:
        removed_any = False
        n = len(pts)
        for tip_span in (1, 2):
            for i in range(n):
                p_prev = pts[(i - 1) % n]
                t1 = pts[i]
                t2 = pts[(i + tip_span - 1) % n]
                p_next = pts[(i + tip_span) % n]
                if tip_span == 2 and math.hypot(t2[0] - t1[0], t2[1] - t1[1]) * resolution > 0.30:
                    continue
                v1x, v1y = p_prev[0] - t1[0], p_prev[1] - t1[1]
                v2x, v2y = p_next[0] - t2[0], p_next[1] - t2[1]
                l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
                if l1 * resolution < 0.35 or l2 * resolution < 0.35 or max(l1, l2) * resolution > 1.35:
                    continue
                if (-v1x) * v2y - (-v1y) * v2x >= 0:
                    continue
                cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
                tip_ang = math.degrees(math.acos(cos_a))
                base_w = math.hypot(p_next[0] - p_prev[0], p_next[1] - p_prev[1]) * resolution
                diag = is_diagonal(p_prev[0], p_prev[1], t1[0], t1[1]) or is_diagonal(
                    t2[0], t2[1], p_next[0], p_next[1]
                )
                if diag and tip_ang <= 62.0 and base_w <= 0.65:
                    wedges.append([p_prev, t1, t2, p_next] if tip_span == 2 else [p_prev, t1, p_next])
                    drop = {(i + k) % n for k in range(tip_span)}
                    pts = [p for idx, p in enumerate(pts) if idx not in drop]
                    removed_any = True
                    break
            if removed_any:
                break
    return wedges


def _clean_collinear(pts: list) -> list:
    cleaned = []
    n = len(pts)
    for k in range(n):
        pp = pts[(k - 1) % n]
        pc = pts[k]
        pn = pts[(k + 1) % n]
        if math.hypot(pc[0] - pp[0], pc[1] - pp[1]) < 0.7:
            continue
        v1x, v1y = pc[0] - pp[0], pc[1] - pp[1]
        v2x, v2y = pn[0] - pc[0], pn[1] - pc[1]
        l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
        if l1 > 0.1 and l2 > 0.1:
            cross = abs(v1x * v2y - v1y * v2x) / (l1 * l2)
            dot = (v1x * v2x + v1y * v2y) / (l1 * l2)
            if cross < 0.05 and dot > 0.9:
                continue
        cleaned.append(pc)
    return cleaned


def _is_smooth_arc_edge(pts: list, idx: int) -> bool:
    """True when edge idx belongs to a genuine smooth curve (3 consecutive same-sign turns)."""
    n = len(pts)
    if n < 5:
        return False

    def signed_turn(i: int) -> float:
        p0, p1, p2 = pts[(i - 1) % n], pts[i % n], pts[(i + 1) % n]
        v1x, v1y = p1[0] - p0[0], p1[1] - p0[1]
        v2x, v2y = p2[0] - p1[0], p2[1] - p1[1]
        l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
        if l1 < 1.5 or l2 < 1.5:
            return 0.0
        return math.degrees(math.atan2(v1x * v2y - v1y * v2x, v1x * v2x + v1y * v2y))

    for start in (idx - 1, idx):
        turns = [signed_turn(start + k) for k in range(3)]
        if all(12.0 <= abs(t) <= 62.0 for t in turns):
            if all(t > 0 for t in turns) or all(t < 0 for t in turns):
                lens = [
                    math.hypot(
                        pts[(start + k + 1) % n][0] - pts[(start + k) % n][0],
                        pts[(start + k + 1) % n][1] - pts[(start + k) % n][1],
                    )
                    for k in range(-1, 3)
                ]
                if min(lens) >= 4.5:
                    return True
    return False


def _regularize_poly(orig_pts: list, eps: float = 1.15, tol_deg: float = 20.0) -> list:
    """Clean wall jitter while preserving valid long diagonals and curved/round shapes."""
    pts = [[float(x), float(y)] for x, y in _dp_simplify_closed(orig_pts, eps=eps)]
    if len(pts) < 4:
        return [(int(round(x)), int(round(y))) for x, y in pts]

    def snap_hv(p_in: list) -> list:
        p = [list(pt) for pt in p_in]
        for _ in range(5):
            n = len(p)
            if n < 4:
                break
            arc_flags = [_is_smooth_arc_edge(p, i) for i in range(n)]
            for i in range(n):
                if arc_flags[i]:
                    continue
                j = (i + 1) % n
                dx = p[j][0] - p[i][0]
                dy = p[j][1] - p[i][1]
                if math.hypot(dx, dy) < 1.0:
                    continue
                adx, ady = abs(dx), abs(dy)
                ang = abs(math.degrees(math.atan2(dy, dx)))
                if ang <= tol_deg or abs(ang - 180.0) <= tol_deg or (ady <= 2.3 and adx >= 2.2 * ady):
                    my = 0.5 * (p[i][1] + p[j][1])
                    p[i][1] = my
                    p[j][1] = my
                elif abs(ang - 90.0) <= tol_deg or (adx <= 2.3 and ady >= 2.2 * adx):
                    mx = 0.5 * (p[i][0] + p[j][0])
                    p[i][0] = mx
                    p[j][0] = mx
            p = _clean_collinear(p)
        return p

    def collapse_ripples(p_in: list) -> list:
        p = [list(pt) for pt in p_in]
        for _ in range(4):
            changed = False
            n = len(p)
            if n < 5:
                break
            for span in (1, 2):
                for i in range(n):
                    if _is_smooth_arc_edge(p, i):
                        continue
                    a = p[(i - 1) % n]
                    b = p[(i + span) % n]
                    mids = [p[(i + k) % n] for k in range(span)]
                    adx, ady = abs(b[0] - a[0]), abs(b[1] - a[1])
                    mid_span_x = (max(m[0] for m in mids) - min(m[0] for m in mids)) if len(mids) >= 2 else 0.0
                    mid_span_y = (max(m[1] for m in mids) - min(m[1] for m in mids)) if len(mids) >= 2 else 0.0
                    if ady <= 2.5 and 4.0 <= adx <= 14.0 and mid_span_x <= 6.0:
                        if all(abs(m[1] - 0.5 * (a[1] + b[1])) <= 2.5 for m in mids):
                            y_avg = 0.5 * (a[1] + b[1])
                            a[1] = y_avg
                            b[1] = y_avg
                            drop = {(i + k) % n for k in range(span)}
                            p = [pt for idx, pt in enumerate(p) if idx not in drop]
                            changed = True
                            break
                    elif adx <= 2.5 and 4.0 <= ady <= 14.0 and mid_span_y <= 6.0:
                        if all(abs(m[0] - 0.5 * (a[0] + b[0])) <= 2.5 for m in mids):
                            x_avg = 0.5 * (a[0] + b[0])
                            a[0] = x_avg
                            b[0] = x_avg
                            drop = {(i + k) % n for k in range(span)}
                            p = [pt for idx, pt in enumerate(p) if idx not in drop]
                            changed = True
                            break
                if changed:
                    break
            if not changed:
                break
            p = snap_hv(_clean_collinear(p))
        return p

    def edge_axis(p, q) -> str:
        adx, ady = abs(q[0] - p[0]), abs(q[1] - p[1])
        if ady < 0.5 and adx >= 0.5:
            return "H"
        if adx < 0.5 and ady >= 0.5:
            return "V"
        return "D"

    pts = collapse_ripples(snap_hv(pts))

    for _ in range(12):
        changed = False
        n = len(pts)
        if n < 4:
            break
        arc_flags = [_is_smooth_arc_edge(pts, i) for i in range(n)]
        for i in range(n):
            if arc_flags[i]:
                continue
            a = pts[i]
            b = pts[(i + 1) % n]
            if edge_axis(a, b) != "D":
                continue
            seg_len = math.hypot(b[0] - a[0], b[1] - a[1])
            if seg_len > 9.0:
                continue  # Preserve genuine long diagonal walls (>45cm)
            p_prev = pts[(i - 1) % n]
            p_next = pts[(i + 2) % n]
            ax_prev = edge_axis(p_prev, a)
            ax_next = edge_axis(b, p_next)
            if (ax_prev == "H" and ax_next == "V") or (ax_prev == "V" and ax_next == "H"):
                corner = [b[0], a[1]] if ax_prev == "H" else [a[0], b[1]]
                pts = [corner if k == i else pts[k] for k in range(n) if k != (i + 1) % n]
                changed = True
                break
            elif (ax_prev == "H" and ax_next == "H") or (ax_prev == "V" and ax_next == "V"):
                mid = [0.5 * (a[0] + b[0]), a[1]] if ax_prev == "H" else [a[0], 0.5 * (a[1] + b[1])]
                mid2 = [mid[0], b[1]] if ax_prev == "H" else [b[0], mid[1]]
                pts = [mid if k == i else (mid2 if k == (i + 1) % n else pts[k]) for k in range(n)]
                changed = True
                break
            elif seg_len <= 6.5 and (ax_prev in ("H", "V") or ax_next in ("H", "V")):
                c = [b[0], a[1]] if (ax_prev == "H" or ax_next == "V") else [a[0], b[1]]
                ins_idx = (i + 1) % n
                if ins_idx == 0:
                    pts.append(c)
                else:
                    pts.insert(ins_idx, c)
                changed = True
                break
        if not changed:
            break
        pts = collapse_ripples(snap_hv(_clean_collinear(pts)))

    return [(int(round(x)), int(round(y))) for x, y in pts]


def clean_occupancy_map_layers(arr: np.ndarray, resolution: float = 0.05) -> tuple:
    """Reconstruct crisp enclosed navigation map plus visual display map with furniture legs."""
    h, w = arr.shape
    free = arr >= 230
    occ = arr < 50
    unk = (arr >= 100) & (arr < 230)
    free_before = int(np.count_nonzero(free))
    if free_before == 0:
        empty_stats = {
            "nested_furniture_count": 0,
            "leg_clusters": 0,
            "ajar_doors_opened": 0,
            "outer_verts": 0,
            "diag_edges": 0,
            "free_cells_before": 0,
            "free_cells_after": 0,
        }
        return arr.copy(), arr.copy(), empty_stats

    # 1. Largest 4-connected free floor component
    vis = np.zeros((h, w), dtype=bool)
    best_comp = []
    f_rs, f_cs = np.where(free)
    for y0, x0 in zip(f_rs.tolist(), f_cs.tolist()):
        if vis[y0, x0]:
            continue
        q = deque([(y0, x0)])
        vis[y0, x0] = True
        comp = []
        while q:
            cy, cx = q.popleft()
            comp.append((cy, cx))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and free[ny, nx] and not vis[ny, nx]:
                    vis[ny, nx] = True
                    q.append((ny, nx))
        if len(comp) > len(best_comp):
            best_comp = comp

    main_free = np.zeros((h, w), dtype=bool)
    if best_comp:
        by, bx = zip(*best_comp)
        main_free[list(by), list(bx)] = True

    # 2. Flood-fill exterior on ~main_free from image borders
    ext = np.zeros((h, w), dtype=bool)
    q = deque()
    for x in range(w):
        for y in (0, h - 1):
            if not main_free[y, x] and not ext[y, x]:
                ext[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if not main_free[y, x] and not ext[y, x]:
                ext[y, x] = True
                q.append((y, x))
    while q:
        cy, cx = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and not main_free[ny, nx] and not ext[ny, nx]:
                ext[ny, nx] = True
                q.append((ny, nx))

    floor_env = ~ext
    floor_env_clean = _morph(_morph(floor_env, 1, False, True), 1, False, False)
    floor_env_clean = _morph(_morph(floor_env_clean, 1, True, False), 1, True, True)

    # 3. Detect & open ajar door wedges before fine contour regularization
    env_polys0 = _trace_boundary_polygons(floor_env_clean)
    if not env_polys0:
        unchanged_stats = {
            "nested_furniture_count": 0,
            "leg_clusters": 0,
            "ajar_doors_opened": 0,
            "outer_verts": 0,
            "diag_edges": 0,
            "free_cells_before": free_before,
            "free_cells_after": free_before,
        }
        return arr.copy(), arr.copy(), unchanged_stats

    env_polys0.sort(key=len, reverse=True)
    wedges = _find_ajar_door_wedges(_dp_simplify_closed(env_polys0[0], eps=1.95), resolution=resolution)
    if wedges:
        w_im = Image.fromarray((floor_env_clean.astype(np.uint8) * 255), mode="L")
        w_draw = ImageDraw.Draw(w_im)
        for wg in wedges:
            w_draw.polygon([(int(round(px)), int(round(py))) for px, py in wg], fill=255)
        floor_env_clean = np.array(w_im, dtype=np.uint8) > 127
        floor_env_clean = _morph(_morph(floor_env_clean, 1, False, True), 1, False, False)

    env_polys = _trace_boundary_polygons(floor_env_clean)
    env_polys.sort(key=len, reverse=True)
    outer_poly = _regularize_poly(env_polys[0], eps=1.15, tol_deg=20.0)
    diag_edges = sum(
        1
        for i in range(len(outer_poly))
        if outer_poly[i][0] != outer_poly[(i + 1) % len(outer_poly)][0]
        and outer_poly[i][1] != outer_poly[(i + 1) % len(outer_poly)][1]
    )

    # 4. Extract nested enclosed furniture areas (unk >= 20) & interior furniture leg clusters (occ >= 2)
    near_ext = _morph(ext, 4, False, True)
    interior_obs = (~main_free) & (~ext)
    vis2 = np.zeros((h, w), dtype=bool)
    nested_mask = np.zeros((h, w), dtype=bool)
    legs_mask = np.zeros((h, w), dtype=bool)
    nested_count = 0
    leg_clusters = 0

    irs, ics = np.where(interior_obs)
    for y0, x0 in zip(irs.tolist(), ics.tolist()):
        if vis2[y0, x0]:
            continue
        q = deque([(y0, x0)])
        vis2[y0, x0] = True
        unk_pts = []
        occ_pts = []
        while q:
            cy, cx = q.popleft()
            if unk[cy, cx]:
                unk_pts.append((cy, cx))
            if occ[cy, cx]:
                occ_pts.append((cy, cx))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and interior_obs[ny, nx] and not vis2[ny, nx]:
                        vis2[ny, nx] = True
                        q.append((ny, nx))
        is_solid_furniture = (
            (len(unk_pts) + len(occ_pts) >= 60)
            and not any(near_ext[y, x] for y, x in occ_pts)
        )
        if len(unk_pts) >= 20 or is_solid_furniture:
            core = np.zeros((h, w), dtype=bool)
            src_pts = unk_pts if len(unk_pts) >= 20 else occ_pts
            uy, ux = zip(*src_pts)
            core[list(uy), list(ux)] = True
            core = _morph(_morph(core, 1, True, False), 1, True, True)
            core = _morph(_morph(core, 1, True, True), 1, True, False)
            cys, cxs = np.where(core)
            if len(cys) == 0:
                continue
            nested_count += 1
            by0, by1 = int(cys.min()), int(cys.max())
            bx0, bx1 = int(cxs.min()), int(cxs.max())
            fill = len(cys) / float(max(1, (by1 - by0 + 1) * (bx1 - bx0 + 1)))
            if fill >= 0.80:
                nested_mask[by0 : by1 + 1, bx0 : bx1 + 1] = True
            else:
                nested_mask |= core
        elif len(occ_pts) >= 2:
            inner_occ = [(cy, cx) for cy, cx in occ_pts if not near_ext[cy, cx]]
            if len(inner_occ) >= 2:
                leg_clusters += 1
                oys, oxs = zip(*inner_occ)
                by0, by1, bx0, bx1 = int(min(oys)), int(max(oys)), int(min(oxs)), int(max(oxs))
                if (by1 - by0 + 1) * (bx1 - bx0 + 1) <= 9:
                    legs_mask[by0 : by1 + 1, bx0 : bx1 + 1] = True
                else:
                    legs_mask[list(oys), list(oxs)] = True

    clean_im = Image.new("L", (w, h), 205)
    draw = ImageDraw.Draw(clean_im)
    if len(outer_poly) >= 3:
        draw.polygon(outer_poly, fill=254)
    for fp in _trace_boundary_polygons(nested_mask):
        sfp = _regularize_poly(fp, eps=1.2, tol_deg=20.0)
        if len(sfp) >= 3:
            draw.polygon(sfp, fill=205)

    nav_arr = np.array(clean_im, dtype=np.uint8)
    nav_free = nav_arr == 254
    adj_free = _morph(nav_free, 1, False, True)
    nav_arr[(~nav_free) & adj_free] = 0

    display_arr = nav_arr.copy()
    display_arr[legs_mask & nav_free] = 0

    return nav_arr, display_arr, {
        "nested_furniture_count": nested_count,
        "leg_clusters": leg_clusters,
        "ajar_doors_opened": len(wedges),
        "outer_verts": len(outer_poly),
        "diag_edges": diag_edges,
        "free_cells_before": free_before,
        "free_cells_after": int(np.count_nonzero(nav_free)),
    }


def clean_occupancy_map(arr: np.ndarray, resolution: float = 0.05) -> tuple:
    """Backward-compatible wrapper returning (nav_arr, stats)."""
    nav_arr, _display_arr, stats = clean_occupancy_map_layers(arr, resolution=resolution)
    return nav_arr, stats


def clean_map_file(
    map_pgm: str,
    raw_backup_pgm: str,
    resolution: float = 0.05,
    display_pgm: str = None,
) -> dict:
    """Clean map_pgm (and display_pgm) idempotently from raw_backup_pgm."""
    if not os.path.exists(map_pgm) and not os.path.exists(raw_backup_pgm):
        return {"success": False, "message": "No map file found"}
    if not os.path.exists(raw_backup_pgm) and os.path.exists(map_pgm):
        tmp_raw = f"{raw_backup_pgm}.tmp.{os.getpid()}.pgm"
        shutil.copy2(map_pgm, tmp_raw)
        os.replace(tmp_raw, raw_backup_pgm)

    src_path = raw_backup_pgm if os.path.exists(raw_backup_pgm) else map_pgm
    with Image.open(src_path) as im:
        arr = np.array(im.convert("L"), dtype=np.uint8)

    nav_arr, display_arr, stats = clean_occupancy_map_layers(arr, resolution=float(resolution))
    tmp_out = f"{map_pgm}.tmp.{os.getpid()}.pgm"
    Image.fromarray(nav_arr, mode="L").save(tmp_out, format="PPM")
    os.replace(tmp_out, map_pgm)

    disp_target = display_pgm or os.path.join(os.path.dirname(map_pgm), "map_display.pgm")
    tmp_disp = f"{disp_target}.tmp.{os.getpid()}.pgm"
    Image.fromarray(display_arr, mode="L").save(tmp_disp, format="PPM")
    os.replace(tmp_disp, disp_target)

    return {"success": True, **stats}
