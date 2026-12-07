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


def _remove_ajar_doors(poly: list, resolution: float = 0.05) -> tuple:
    """Detect acute angled partial door wedges protruding into free floor and assume open."""
    pts = [tuple(map(float, p)) for p in poly]
    if len(pts) < 5:
        return pts, 0
    area2 = sum(
        pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1]
        for i in range(len(pts))
    )
    if area2 < 0:
        pts.reverse()

    def is_diagonal(ax: float, ay: float, bx: float, by: float) -> bool:
        ang = abs(math.degrees(math.atan2(by - ay, bx - ax))) % 90.0
        return min(ang, 90.0 - ang) >= 14.0

    doors_removed = 0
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
                    drop = {(i + k) % n for k in range(tip_span)}
                    pts = [p for idx, p in enumerate(pts) if idx not in drop]
                    removed_any = True
                    doors_removed += 1
                    break
            if removed_any:
                break
    return pts, doors_removed


def _ortho_clean_poly(poly: list, tol_deg: float = 15.0) -> list:
    pts = [[float(x), float(y)] for x, y in poly]
    for _ in range(4):
        n = len(pts)
        if n < 4:
            break
        for i in range(n):
            j = (i + 1) % n
            dx = pts[j][0] - pts[i][0]
            dy = pts[j][1] - pts[i][1]
            if math.hypot(dx, dy) < 1.5:
                continue
            ang = abs(math.degrees(math.atan2(dy, dx)))
            if ang <= tol_deg or abs(ang - 180.0) <= tol_deg:
                my = 0.5 * (pts[i][1] + pts[j][1])
                pts[i][1] = my
                pts[j][1] = my
            elif abs(ang - 90.0) <= tol_deg:
                mx = 0.5 * (pts[i][0] + pts[j][0])
                pts[i][0] = mx
                pts[j][0] = mx
        cleaned = []
        for i in range(len(pts)):
            p_prev = pts[(i - 1) % len(pts)]
            p_cur = pts[i]
            p_next = pts[(i + 1) % len(pts)]
            if math.hypot(p_cur[0] - p_prev[0], p_cur[1] - p_prev[1]) < 1.0:
                continue
            v1x, v1y = p_cur[0] - p_prev[0], p_cur[1] - p_prev[1]
            v2x, v2y = p_next[0] - p_cur[0], p_next[1] - p_cur[1]
            l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            if l1 > 0.1 and l2 > 0.1:
                cross = abs(v1x * v2y - v1y * v2x) / (l1 * l2)
                dot = (v1x * v2x + v1y * v2y) / (l1 * l2)
                if cross < 0.05 and dot > 0.9:
                    continue
            cleaned.append(p_cur)
        pts = cleaned
    return [(int(round(x)), int(round(y))) for x, y in pts]


def clean_occupancy_map(arr: np.ndarray, resolution: float = 0.05) -> tuple:
    """Reconstruct crisp enclosed floor envelope minus true nested furniture areas."""
    h, w = arr.shape
    free = arr >= 230
    unk = (arr >= 100) & (arr < 230)
    free_before = int(np.count_nonzero(free))
    if free_before == 0:
        return arr.copy(), {
            "nested_furniture_count": 0,
            "ajar_doors_opened": 0,
            "outer_verts": 0,
            "free_cells_before": 0,
            "free_cells_after": 0,
        }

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

    # 3. Extract true nested enclosed furniture areas (unk_cells >= 20), stripped of LIDAR halos
    interior_obs = (~main_free) & (~ext)
    vis2 = np.zeros((h, w), dtype=bool)
    nested_mask = np.zeros((h, w), dtype=bool)
    nested_count = 0
    irs, ics = np.where(interior_obs)
    for y0, x0 in zip(irs.tolist(), ics.tolist()):
        if vis2[y0, x0]:
            continue
        q = deque([(y0, x0)])
        vis2[y0, x0] = True
        unk_pts = []
        while q:
            cy, cx = q.popleft()
            if unk[cy, cx]:
                unk_pts.append((cy, cx))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and interior_obs[ny, nx] and not vis2[ny, nx]:
                        vis2[ny, nx] = True
                        q.append((ny, nx))
        if len(unk_pts) < 20:
            continue
        core = np.zeros((h, w), dtype=bool)
        uy, ux = zip(*unk_pts)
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
        if fill >= 0.62:
            nested_mask[by0 : by1 + 1, bx0 : bx1 + 1] = True
        else:
            nested_mask |= core

    env_polys = _trace_boundary_polygons(floor_env_clean)
    if not env_polys:
        return arr.copy(), {
            "nested_furniture_count": nested_count,
            "ajar_doors_opened": 0,
            "outer_verts": 0,
            "free_cells_before": free_before,
            "free_cells_after": free_before,
        }
    env_polys.sort(key=len, reverse=True)
    simp_env = _dp_simplify_closed(env_polys[0], eps=1.95)
    opened_env, doors_opened = _remove_ajar_doors(simp_env, resolution=resolution)
    outer_poly = _ortho_clean_poly(opened_env, tol_deg=15.0)

    clean_im = Image.new("L", (w, h), 205)
    draw = ImageDraw.Draw(clean_im)
    if len(outer_poly) >= 3:
        draw.polygon(outer_poly, fill=254)
    for fp in _trace_boundary_polygons(nested_mask):
        sfp = _ortho_clean_poly(_dp_simplify_closed(fp, eps=1.2), tol_deg=15.0)
        if len(sfp) >= 3:
            draw.polygon(sfp, fill=205)

    clean_arr = np.array(clean_im, dtype=np.uint8)
    clean_free = clean_arr == 254
    adj_free = _morph(clean_free, 1, False, True)
    clean_arr[(~clean_free) & adj_free] = 0
    return clean_arr, {
        "nested_furniture_count": nested_count,
        "ajar_doors_opened": doors_opened,
        "outer_verts": len(outer_poly),
        "free_cells_before": free_before,
        "free_cells_after": int(np.count_nonzero(clean_free)),
    }


def clean_map_file(map_pgm: str, raw_backup_pgm: str, resolution: float = 0.05) -> dict:
    """Clean map_pgm idempotently from raw_backup_pgm (creating raw backup on first run)."""
    if not os.path.exists(map_pgm) and not os.path.exists(raw_backup_pgm):
        return {"success": False, "message": "No map file found"}
    if not os.path.exists(raw_backup_pgm) and os.path.exists(map_pgm):
        tmp_raw = f"{raw_backup_pgm}.tmp.{os.getpid()}.pgm"
        shutil.copy2(map_pgm, tmp_raw)
        os.replace(tmp_raw, raw_backup_pgm)

    src_path = raw_backup_pgm if os.path.exists(raw_backup_pgm) else map_pgm
    with Image.open(src_path) as im:
        arr = np.array(im.convert("L"), dtype=np.uint8)

    cleaned_arr, stats = clean_occupancy_map(arr, resolution=float(resolution))
    tmp_out = f"{map_pgm}.tmp.{os.getpid()}.pgm"
    Image.fromarray(cleaned_arr, mode="L").save(tmp_out, format="PPM")
    os.replace(tmp_out, map_pgm)
    return {"success": True, **stats}
