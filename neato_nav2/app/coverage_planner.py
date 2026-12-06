#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Boustrophedon room/zone coverage path planner for Neato."""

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


def _extract_edge_loop(mask: np.ndarray, start_rc: tuple, stride_cells: int = 7) -> list:
    """Trace an ordered perimeter contour of mask (4-connected boundary) with corner preservation."""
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

    sampled = [walk[0]]
    last_i = 0
    for i in range(1, len(walk) - 1):
        d_prev = math.hypot(walk[i][0] - walk[last_i][0], walk[i][1] - walk[last_i][1])
        v1r = walk[i][0] - walk[i - 1][0]
        v1c = walk[i][1] - walk[i - 1][1]
        v2r = walk[i + 1][0] - walk[i][0]
        v2c = walk[i + 1][1] - walk[i][1]
        dot = v1r * v2r + v1c * v2c
        n1 = math.hypot(v1r, v1c)
        n2 = math.hypot(v2r, v2c)
        sharp_turn = (n1 > 0 and n2 > 0 and (dot / (n1 * n2)) < 0.75)
        if d_prev >= stride_cells or (sharp_turn and d_prev >= 2.0):
            sampled.append(walk[i])
            last_i = i
    if math.hypot(walk[-1][0] - sampled[-1][0], walk[-1][1] - sampled[-1][1]) >= 2.0:
        sampled.append(walk[-1])
    if len(sampled) >= 3 and math.hypot(sampled[0][0] - sampled[-1][0], sampled[0][1] - sampled[-1][1]) >= 2.0:
        sampled.append(sampled[0])
    return sampled


def plan_coverage(
    selected_zones: list,
    meta: dict,
    map_pgm: str = "/data/maps/map.pgm",
    keepout_pgm: str = "/data/maps/keepout_mask.pgm",
    lane_spacing_m: float = 0.25,
    wall_clearance_m: float = 0.185,
    start_xy: tuple = (0.0, 0.0),
    perimeter_pass: bool = True,
    edge_clearance_m: float = 0.175,
) -> dict:
    """Compute perimeter + boustrophedon coverage waypoints avoiding walls and Keep-Outs."""
    if not selected_zones:
        return {
            "waypoints": [],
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

    if os.path.exists(keepout_pgm):
        with Image.open(keepout_pgm) as kim:
            ko = np.array(kim.convert("L"))
        if ko.shape == arr.shape:
            free = free & (ko >= 230)

    clearance_cells = max(1, int(round(wall_clearance_m / res)))
    edge_cells = max(1, int(round(edge_clearance_m / res)))
    safe = _disk_erosion(free, clearance_cells)
    edge_safe = _disk_erosion(free, edge_cells)
    lane_step = max(4, int(round(lane_spacing_m / res)))
    edge_stride = max(3, int(round(0.35 / res)))
    max_seg_cells = max(4, int(round(1.6 / res)))

    raw_points = []
    total_cleanable_cells = 0

    for z in _order_zones_nearest(selected_zones, start_xy):
        z_mask = _rasterize_polygon(z["polygon"], w, h, res, ox, oy)
        cleanable = safe & z_mask
        edge_cleanable = edge_safe & z_mask
        cells = int(np.count_nonzero(cleanable | edge_cleanable))
        if cells == 0:
            continue
        total_cleanable_cells += cells

        zone_pts = []
        if perimeter_pass and np.any(edge_cleanable):
            ref_r = h - 1 - int(round((float(start_xy[1]) - oy) / res))
            ref_c = int(round((float(start_xy[0]) - ox) / res))
            if raw_points:
                ref_r = int(round(raw_points[-1][0]))
                ref_c = int(round(raw_points[-1][1]))
            for pr, pc in _extract_edge_loop(edge_cleanable, (ref_r, ref_c), stride_cells=edge_stride):
                zone_pts.append((float(pr), float(pc), z["id"], z["name"], "edge"))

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
                            zone_pts.append((rr, float(c), z["id"], z["name"], "stripe"))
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
                            zone_pts.append((float(r), cc, z["id"], z["name"], "stripe"))
                    reverse_dir = not reverse_dir

        for pt in zone_pts:
            if (
                not raw_points
                or pt[4] != raw_points[-1][4]
                or abs(pt[0] - raw_points[-1][0]) > 0.2
                or abs(pt[1] - raw_points[-1][1]) > 0.2
            ):
                raw_points.append(pt)

    waypoints = []
    edge_count = 0
    for idx, (rr, cc, zid, zname, phase) in enumerate(raw_points):
        if phase == "edge":
            edge_count += 1
        wx = round(ox + cc * res, 3)
        wy = round(oy + (h - 1 - rr) * res, 3)
        if idx + 1 < len(raw_points):
            nrr, ncc, _, _, _ = raw_points[idx + 1]
            nwx = ox + ncc * res
            nwy = oy + (h - 1 - nrr) * res
            yaw = round(math.atan2(nwy - wy, nwx - wx), 3)
        elif waypoints:
            yaw = waypoints[-1]["yaw"]
        else:
            yaw = 0.0
        waypoints.append({"x": wx, "y": wy, "yaw": yaw, "zone_id": zid, "zone_name": zname, "phase": phase})

    segments = []
    est_len = 0.0
    for i in range(len(waypoints) - 1):
        p1, p2 = waypoints[i], waypoints[i + 1]
        segments.append([[p1["x"], p1["y"]], [p2["x"], p2["y"]], p1["phase"]])
        est_len += math.hypot(p2["x"] - p1["x"], p2["y"] - p1["y"])

    return {
        "waypoints": waypoints,
        "segments": segments,
        "stats": {
            "waypoint_count": len(waypoints),
            "edge_waypoint_count": edge_count,
            "est_length_m": round(est_len, 2),
            "cleanable_area_m2": round(total_cleanable_cells * res * res, 2),
            "zone_count": len(selected_zones),
        },
    }
