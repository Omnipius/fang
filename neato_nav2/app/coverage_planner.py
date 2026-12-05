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


def plan_coverage(
    selected_zones: list,
    meta: dict,
    map_pgm: str = "/data/maps/map.pgm",
    keepout_pgm: str = "/data/maps/keepout_mask.pgm",
    lane_spacing_m: float = 0.26,
    wall_clearance_m: float = 0.20,
    start_xy: tuple = (0.0, 0.0),
) -> dict:
    """Compute boustrophedon coverage waypoints & preview segments avoiding walls and Keep-Outs."""
    if not selected_zones:
        return {
            "waypoints": [],
            "segments": [],
            "stats": {"waypoint_count": 0, "est_length_m": 0.0, "cleanable_area_m2": 0.0, "zone_count": 0},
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
    safe = _disk_erosion(free, clearance_cells)
    lane_step = max(4, int(round(lane_spacing_m / res)))
    max_seg_cells = max(4, int(round(1.6 / res)))

    raw_points = []
    total_cleanable_cells = 0

    for z in _order_zones_nearest(selected_zones, start_xy):
        z_mask = _rasterize_polygon(z["polygon"], w, h, res, ox, oy)
        cleanable = safe & z_mask
        cells = int(np.count_nonzero(cleanable))
        if cells == 0:
            continue
        total_cleanable_cells += cells

        rows, cols = np.where(cleanable)
        r_min, r_max = int(rows.min()), int(rows.max())
        c_min, c_max = int(cols.min()), int(cols.max())
        height_cells = r_max - r_min + 1
        width_cells = c_max - c_min + 1

        zone_pts = []
        reverse_dir = False

        if height_cells >= width_cells:
            # Longer along map Y (rows): vertical stripes stepping across columns (X)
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
                        zone_pts.append((rr, float(c), z["id"], z["name"]))
                reverse_dir = not reverse_dir
        else:
            # Longer along map X (cols): horizontal stripes stepping across rows (Y)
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
                        zone_pts.append((float(r), cc, z["id"], z["name"]))
                reverse_dir = not reverse_dir

        # Deduplicate consecutive identical points
        for pt in zone_pts:
            if not raw_points or abs(pt[0] - raw_points[-1][0]) > 0.2 or abs(pt[1] - raw_points[-1][1]) > 0.2:
                raw_points.append(pt)

    waypoints = []
    for idx, (rr, cc, zid, zname) in enumerate(raw_points):
        wx = round(ox + cc * res, 3)
        wy = round(oy + (h - 1 - rr) * res, 3)
        if idx + 1 < len(raw_points):
            nrr, ncc, _, _ = raw_points[idx + 1]
            nwx = ox + ncc * res
            nwy = oy + (h - 1 - nrr) * res
            yaw = round(math.atan2(nwy - wy, nwx - wx), 3)
        elif waypoints:
            yaw = waypoints[-1]["yaw"]
        else:
            yaw = 0.0
        waypoints.append({"x": wx, "y": wy, "yaw": yaw, "zone_id": zid, "zone_name": zname})

    segments = []
    est_len = 0.0
    for i in range(len(waypoints) - 1):
        p1, p2 = waypoints[i], waypoints[i + 1]
        segments.append([[p1["x"], p1["y"]], [p2["x"], p2["y"]]])
        est_len += math.hypot(p2["x"] - p1["x"], p2["y"] - p1["y"])

    return {
        "waypoints": waypoints,
        "segments": segments,
        "stats": {
            "waypoint_count": len(waypoints),
            "est_length_m": round(est_len, 2),
            "cleanable_area_m2": round(total_cleanable_cells * res * res, 2),
            "zone_count": len(selected_zones),
        },
    }
