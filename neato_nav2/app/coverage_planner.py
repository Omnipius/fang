#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Boustrophedon room/zone coverage path planner for Neato."""

from collections import deque
import math
import os

import numpy as np
from PIL import Image, ImageDraw


def _disk_erosion(mask: np.ndarray, radius_cells: int) -> np.ndarray:
    """Erode a boolean 2D grid by a Euclidean disk structuring element."""
    r = int(radius_cells)
    if r <= 0:
        return mask.copy()
    h, w = mask.shape
    padded = np.pad(mask, r, mode="constant", constant_values=False)
    eroded = np.ones((h, w), dtype=bool)
    r2 = r * r
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r2:
                eroded &= padded[r + dy : r + dy + h, r + dx : r + dx + w]
    return eroded


def _keep_reachable_component(mask: np.ndarray, start_rc: tuple) -> np.ndarray:
    """Keep only the main 4-connected component reachable from start_rc, dropping isolated pockets."""
    rows, cols = np.where(mask)
    if len(rows) == 0:
        return mask.copy()
    sr, sc = int(start_rc[0]), int(start_rc[1])
    best_i = int(np.argmin((rows - sr) ** 2 + (cols - sc) ** 2))
    seed_r, seed_c = int(rows[best_i]), int(cols[best_i])
    h, w = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    q = deque([(seed_r, seed_c)])
    visited[seed_r, seed_c] = True
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and not visited[nr, nc]:
                visited[nr, nc] = True
                q.append((nr, nc))
    if int(np.count_nonzero(visited)) >= 0.5 * int(np.count_nonzero(mask)):
        return visited
    return mask.copy()


def _rasterize_polygon(poly: list, w: int, h: int, res: float, ox: float, oy: float) -> np.ndarray:
    img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(img)
    pts = [
        (int(round((float(wx) - ox) / res)), h - 1 - int(round((float(wy) - oy) / res)))
        for wx, wy in poly
    ]
    if len(pts) >= 3:
        draw.polygon(pts, fill=1, outline=1)
    return np.array(img, dtype=bool)


def _poly_centroid(poly: list) -> tuple:
    n = max(1, len(poly))
    return (sum(float(p[0]) for p in poly) / n, sum(float(p[1]) for p in poly) / n)


def _order_zones_nearest(zones: list, start_xy: tuple) -> list:
    remaining = list(zones)
    ordered = []
    cur = (float(start_xy[0]), float(start_xy[1]))
    while remaining:
        best_idx = min(
            range(len(remaining)),
            key=lambda i: math.hypot(_poly_centroid(remaining[i]["polygon"])[0] - cur[0],
                                   _poly_centroid(remaining[i]["polygon"])[1] - cur[1]),
        )
        chosen = remaining.pop(best_idx)
        ordered.append(chosen)
        cur = _poly_centroid(chosen["polygon"])
    return ordered


def _extract_runs(line: np.ndarray, min_cells: int = 3) -> list:
    runs = []
    start = None
    for idx, val in enumerate(line):
        if val and start is None:
            start = idx
        elif not val and start is not None:
            if idx - start >= min_cells:
                runs.append((start, idx - 1))
            start = None
    if start is not None and len(line) - start >= min_cells:
        runs.append((start, len(line) - 1))
    return runs


def _dp_indices(pts: list, i0: int, i1: int, eps2: float, keep: set):
    if i1 <= i0 + 1:
        return
    ax, ay = pts[i0]
    bx, by = pts[i1]
    vx, vy = bx - ax, by - ay
    vlen2 = vx * vx + vy * vy
    best_i = -1
    best_d2 = -1.0
    for i in range(i0 + 1, i1):
        px, py = pts[i]
        if vlen2 < 1e-9:
            d2 = (px - ax) ** 2 + (py - ay) ** 2
        else:
            t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / vlen2))
            qx, qy = ax + t * vx, ay + t * vy
            d2 = (px - qx) ** 2 + (py - qy) ** 2
        if d2 > best_d2:
            best_d2 = d2
            best_i = i
    if best_i >= 0 and best_d2 > eps2:
        keep.add(best_i)
        _dp_indices(pts, i0, best_i, eps2, keep)
        _dp_indices(pts, best_i, i1, eps2, keep)


def _simplify_polyline(pts: list, epsilon_cells: float = 2.8, min_step_cells: float = 7.0) -> list:
    if len(pts) <= 3:
        return list(pts)
    keep = {0, len(pts) - 1}
    _dp_indices(pts, 0, len(pts) - 1, float(epsilon_cells) ** 2, keep)
    dp = [pts[i] for i in sorted(keep)]
    out = [dp[0]]
    for pt in dp[1:]:
        if math.hypot(pt[0] - out[-1][0], pt[1] - out[-1][1]) >= min_step_cells or pt == dp[-1]:
            out.append(pt)
    return out


def _extract_edge_loop(mask: np.ndarray, start_rc: tuple, stride_cells: int = 7) -> list:
    """Trace an ordered, simplified perimeter contour of mask."""
    h, w = mask.shape
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    border = mask & (
        (~padded[0:h, 1 : w + 1])
        | (~padded[2 : h + 2, 1 : w + 1])
        | (~padded[1 : h + 1, 0:w])
        | (~padded[1 : h + 1, 2 : w + 2])
    )
    br, bc = np.where(border)
    if len(br) == 0:
        return []

    remaining = set(zip(br.tolist(), bc.tolist()))
    sr, sc = start_rc
    cur = min(remaining, key=lambda p: (p[0] - sr) ** 2 + (p[1] - sc) ** 2)
    walk = [cur]
    remaining.remove(cur)

    while remaining:
        cr, cc = cur
        best_n = None
        best_d2 = 999999
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nb = (cr + dr, cc + dc)
                if nb in remaining:
                    d2 = dr * dr + dc * dc
                    if d2 < best_d2:
                        best_d2 = d2
                        best_n = nb
        if best_n is None:
            cand = min(remaining, key=lambda p: (p[0] - cr) ** 2 + (p[1] - cc) ** 2)
            if (cand[0] - cr) ** 2 + (cand[1] - cc) ** 2 > 16:
                break
            best_n = cand
        walk.append(best_n)
        remaining.remove(best_n)
        cur = best_n

    if len(walk) < 3:
        return walk

    simplified = _simplify_polyline(walk, epsilon_cells=2.8, min_step_cells=float(stride_cells))
    if len(simplified) >= 3 and math.hypot(simplified[0][0] - simplified[-1][0], simplified[0][1] - simplified[-1][1]) >= 2.0:
        simplified.append(simplified[0])
    return simplified


def _find_edge_entry(
    edge_loop: list,
    wall_occ: np.ndarray,
    ref_xy: tuple,
    res: float,
    ox: float,
    oy: float,
    h: int,
    w: int,
):
    """Pick a wall-adjacent entry pose (x, y, yaw, perimeter_m) with an occupied wall on the right."""
    if len(edge_loop) < 3:
        return None
    perim = 0.0
    world_pts = []
    for r, c in edge_loop:
        wx = ox + c * res
        wy = oy + (h - 1 - r) * res
        if world_pts:
            perim += math.hypot(wx - world_pts[-1][0], wy - world_pts[-1][1])
        world_pts.append((wx, wy))
    if perim < 1.2:
        return None

    best_entry = None
    best_dist = 1e9
    n = len(world_pts)
    for i in range(n - 1):
        ax, ay = world_pts[i]
        bx, by = world_pts[i + 1]
        seg = math.hypot(bx - ax, by - ay)
        if seg < 0.25:
            continue
        tx, ty = (bx - ax) / seg, (by - ay) / seg
        mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)
        for sign in (1.0, -1.0):
            ftx, fty = sign * tx, sign * ty
            rx, ry = fty, -ftx
            wall_hits = 0
            for d_m in (0.18, 0.23, 0.28, 0.34):
                px = mx + rx * d_m
                py = my + ry * d_m
                pc = int(round((px - ox) / res))
                pr = h - 1 - int(round((py - oy) / res))
                if 0 <= pr < h and 0 <= pc < w and wall_occ[pr, pc]:
                    wall_hits += 1
            if wall_hits >= 1:
                d_ref = math.hypot(mx - ref_xy[0], my - ref_xy[1])
                if d_ref < best_dist:
                    best_dist = d_ref
                    best_entry = {
                        "x": round(mx, 3),
                        "y": round(my, 3),
                        "yaw": round(math.atan2(fty, ftx), 3),
                        "perimeter_m": round(perim, 2),
                    }
                break
    return best_entry


def plan_coverage(
    selected_zones: list,
    meta: dict,
    map_pgm: str = "/data/maps/map.pgm",
    keepout_pgm: str = "/data/maps/keepout_mask.pgm",
    lane_spacing_m: float = 0.25,
    wall_clearance_m: float = 0.21,
    start_xy: tuple = (0.0, 0.0),
    perimeter_pass: bool = True,
    edge_clearance_m: float = 0.21,
) -> dict:
    """Compute perimeter + boustrophedon coverage waypoints avoiding walls and Keep-Outs."""
    if not selected_zones:
        return {
            "waypoints": [],
            "zone_plans": [],
            "segments": [],
            "stats": {
                "waypoint_count": 0,
                "edge_waypoint_count": 0,
                "est_length_m": 0.0,
                "cleanable_area_m2": 0.0,
                "zone_count": 0,
            },
        }

    res = float(meta["resolution"])
    ox, oy = float(meta["origin"][0]), float(meta["origin"][1])

    with Image.open(map_pgm) as im:
        arr = np.array(im.convert("L"))
    h, w = arr.shape
    free = arr >= 230
    wall_occ = arr < 100

    if os.path.exists(keepout_pgm):
        with Image.open(keepout_pgm) as kim:
            ko = np.array(kim.convert("L"))
        if ko.shape == arr.shape:
            free = free & (ko >= 230)

    clearance_cells = max(1, int(round(wall_clearance_m / res)))
    edge_cells = max(1, int(round(edge_clearance_m / res)))
    start_rc = (
        h - 1 - int(round((float(start_xy[1]) - oy) / res)),
        int(round((float(start_xy[0]) - ox) / res)),
    )
    safe = _keep_reachable_component(_disk_erosion(free, clearance_cells), start_rc)
    edge_safe = _keep_reachable_component(_disk_erosion(free, edge_cells), start_rc)
    lane_step = max(4, int(round(lane_spacing_m / res)))
    edge_stride = max(4, int(round(0.35 / res)))
    max_seg_cells = max(4, int(round(1.6 / res)))

    raw_points = []
    zone_raw_map = []
    total_cleanable_cells = 0
    cur_xy = (float(start_xy[0]), float(start_xy[1]))

    for z in _order_zones_nearest(selected_zones, start_xy):
        z_mask = _rasterize_polygon(z["polygon"], w, h, res, ox, oy)
        cleanable = safe & z_mask
        edge_cleanable = edge_safe & z_mask
        cells = int(np.count_nonzero(cleanable | edge_cleanable))
        if cells == 0:
            continue
        total_cleanable_cells += cells

        edge_loop = []
        edge_entry = None
        zone_edge_pts = []
        if perimeter_pass and np.any(edge_cleanable):
            ref_r = h - 1 - int(round((cur_xy[1] - oy) / res))
            ref_c = int(round((cur_xy[0] - ox) / res))
            edge_loop = _extract_edge_loop(edge_cleanable, (ref_r, ref_c), stride_cells=edge_stride)
            edge_entry = _find_edge_entry(edge_loop, wall_occ, cur_xy, res, ox, oy, h, w)
            for pr, pc in edge_loop:
                zone_edge_pts.append((float(pr), float(pc), z["id"], z["name"], "edge"))

        zone_stripe_pts = []
        if np.any(cleanable):
            rows, cols = np.where(cleanable)
            r_min, r_max = int(rows.min()), int(rows.max())
            c_min, c_max = int(cols.min()), int(cols.max())
            height_cells = r_max - r_min + 1
            width_cells = c_max - c_min + 1
            reverse_dir = False

            if height_cells >= width_cells:
                stripe_cols = list(range(c_min, c_max + 1, lane_step))
                if stripe_cols and c_max - stripe_cols[-1] >= max(2, lane_step // 2):
                    stripe_cols.append(c_max)
                for c in stripe_cols:
                    runs = _extract_runs(cleanable[r_min : r_max + 1, c], min_cells=3)
                    if not runs:
                        continue
                    if reverse_dir:
                        runs = [(b, a) for (a, b) in reversed(runs)]
                    for a, b in runs:
                        ra, rb = r_min + a, r_min + b
                        n_sub = max(1, int(math.ceil(abs(rb - ra) / float(max_seg_cells))))
                        for k in range(n_sub + 1):
                            rr = ra + (rb - ra) * (k / float(n_sub))
                            zone_stripe_pts.append((rr, float(c), z["id"], z["name"], "stripe"))
                    reverse_dir = not reverse_dir
            else:
                stripe_rows = list(range(r_min, r_max + 1, lane_step))
                if stripe_rows and r_max - stripe_rows[-1] >= max(2, lane_step // 2):
                    stripe_rows.append(r_max)
                for r in stripe_rows:
                    runs = _extract_runs(cleanable[r, c_min : c_max + 1], min_cells=3)
                    if not runs:
                        continue
                    if reverse_dir:
                        runs = [(b, a) for (a, b) in reversed(runs)]
                    for a, b in runs:
                        ca, cb = c_min + a, c_min + b
                        n_sub = max(1, int(math.ceil(abs(cb - ca) / float(max_seg_cells))))
                        for k in range(n_sub + 1):
                            cc = ca + (cb - ca) * (k / float(n_sub))
                            zone_stripe_pts.append((float(r), cc, z["id"], z["name"], "stripe"))
                    reverse_dir = not reverse_dir

        for pt in zone_edge_pts + zone_stripe_pts:
            if (
                not raw_points
                or pt[4] != raw_points[-1][4]
                or abs(pt[0] - raw_points[-1][0]) > 0.2
                or abs(pt[1] - raw_points[-1][1]) > 0.2
            ):
                raw_points.append(pt)
        if zone_stripe_pts:
            cur_xy = (ox + zone_stripe_pts[-1][1] * res, oy + (h - 1 - zone_stripe_pts[-1][0]) * res)
        elif edge_entry:
            cur_xy = (edge_entry["x"], edge_entry["y"])
        zone_raw_map.append((z, edge_entry, zone_stripe_pts))

    def _to_world_wps(pts_list: list) -> list:
        out_wps = []
        for idx, (rr, cc, zid, zname, phase) in enumerate(pts_list):
            wx = round(ox + cc * res, 3)
            wy = round(oy + (h - 1 - rr) * res, 3)
            if idx + 1 < len(pts_list):
                nrr, ncc, _, _, _ = pts_list[idx + 1]
                nwx = ox + ncc * res
                nwy = oy + (h - 1 - nrr) * res
                yaw = round(math.atan2(nwy - wy, nwx - wx), 3)
            elif out_wps:
                yaw = out_wps[-1]["yaw"]
            else:
                yaw = 0.0
            out_wps.append({"x": wx, "y": wy, "yaw": yaw, "zone_id": zid, "zone_name": zname, "phase": phase})
        return out_wps

    preview_wps = _to_world_wps(raw_points)
    edge_count = sum(1 for wp in preview_wps if wp["phase"] == "edge")
    stripe_wps = [wp for wp in preview_wps if wp["phase"] == "stripe"]

    zone_plans = []
    for z, edge_entry, z_stripes in zone_raw_map:
        zone_plans.append({
            "zone_id": z["id"],
            "zone_name": z["name"],
            "polygon": z["polygon"],
            "edge_entry": edge_entry,
            "stripe_waypoints": _to_world_wps(z_stripes),
        })

    segments = []
    est_len = 0.0
    for i in range(len(preview_wps) - 1):
        p1, p2 = preview_wps[i], preview_wps[i + 1]
        segments.append([[p1["x"], p1["y"]], [p2["x"], p2["y"]], p1["phase"]])
        est_len += math.hypot(p2["x"] - p1["x"], p2["y"] - p1["y"])

    return {
        "waypoints": stripe_wps,
        "zone_plans": zone_plans,
        "segments": segments,
        "stats": {
            "waypoint_count": len(stripe_wps),
            "edge_waypoint_count": edge_count,
            "edge_entry_count": sum(1 for zp in zone_plans if zp["edge_entry"] is not None),
            "est_length_m": round(est_len, 2),
            "cleanable_area_m2": round(total_cleanable_cells * res * res, 2),
            "zone_count": len(zone_plans),
        },
    }
