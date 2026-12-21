# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Greedy live replanning helpers for uncleaned furniture loops and sweep runs."""

import math
import os

import numpy as np
from PIL import Image


def _point_is_cleaned(tracker, bx: float, by: float, radius_cells: int) -> bool:
    r, c = tracker._w2rc(bx, by)
    h, w = tracker.h, tracker.w
    r0, r1 = max(0, r - radius_cells), min(h, r + radius_cells + 1)
    c0, c1 = max(0, c - radius_cells), min(w, c + radius_cells + 1)
    if r0 >= r1 or c0 >= c1:
        return False
    return bool(np.any(tracker.grid[r0:r1, c0:c1]))


def segment_cleaned_fraction(pts: list, tracker, radius_cells: int = 1) -> float:
    """Fraction of polyline sampled every 0.10 m covered in tracker.grid."""
    if tracker is None or not pts:
        return 0.0
    total = 0
    cleaned = 0
    for i in range(len(pts)):
        x0, y0 = float(pts[i]["x"]), float(pts[i]["y"])
        if i == 0:
            total += 1
            cleaned += int(_point_is_cleaned(tracker, x0, y0, radius_cells))
            continue
        px, py = float(pts[i - 1]["x"]), float(pts[i - 1]["y"])
        dist = math.hypot(x0 - px, y0 - py)
        steps = max(1, int(math.ceil(dist / 0.10)))
        for k in range(1, steps + 1):
            t = k / float(steps)
            bx = px + t * (x0 - px)
            by = py + t * (y0 - py)
            total += 1
            cleaned += int(_point_is_cleaned(tracker, bx, by, radius_cells))
    return (cleaned / float(total)) if total > 0 else 0.0


def _rotate_loop_to_nearest_uncleaned(fl: list, tracker, cur_xy: tuple) -> list:
    closed = (
        len(fl) >= 2
        and math.hypot(float(fl[0]["x"]) - float(fl[-1]["x"]), float(fl[0]["y"]) - float(fl[-1]["y"])) < 0.20
    )
    if not closed or len(fl) <= 3:
        return list(fl)
    open_fl = list(fl[:-1])
    uncleaned_idxs = [
        i for i, w in enumerate(open_fl)
        if w.get("action", "drive") == "drive"
        and not _point_is_cleaned(tracker, float(w["x"]), float(w["y"]), 1)
    ]
    if not uncleaned_idxs:
        return list(fl)
    k0 = min(
        uncleaned_idxs,
        key=lambda i: math.hypot(float(open_fl[i]["x"]) - cur_xy[0], float(open_fl[i]["y"]) - cur_xy[1]),
    )
    return open_fl[k0:] + open_fl[:k0] + [open_fl[k0]]


def _greedy_order_sequences(seqs: list, cur_xy: tuple) -> list:
    remaining = list(seqs)
    ordered = []
    cx, cy = float(cur_xy[0]), float(cur_xy[1])
    while remaining:
        best_i = min(
            range(len(remaining)),
            key=lambda i: math.hypot(float(remaining[i][0]["x"]) - cx, float(remaining[i][0]["y"]) - cy),
        )
        chosen = remaining.pop(best_i)
        ordered.append(chosen)
        cx, cy = float(chosen[-1]["x"]), float(chosen[-1]["y"])
    return ordered


def filter_uncleaned_furniture_loops(
    floops: list, tracker, cur_xy: tuple, cleaned_thresh: float = 0.70
) -> list:
    """Keep uncleaned furniture loops, rotate partially cleaned closed loops, order nearest-first."""
    if not floops:
        return []
    kept = []
    for fl in floops:
        drives = [w for w in fl if w.get("action", "drive") == "drive"]
        if not drives:
            continue
        frac = segment_cleaned_fraction(drives, tracker)
        if frac >= cleaned_thresh:
            continue
        if tracker is not None and frac > 0.10:
            fl = _rotate_loop_to_nearest_uncleaned(fl, tracker, cur_xy)
        kept.append(fl)
    return _greedy_order_sequences(kept, cur_xy)


def _flush_on_jump(runs: list, cur: list) -> list:
    if cur and cur[-1].get("action") == "rotate":
        lead = cur.pop()
        if cur:
            runs.append(cur)
        return [lead]
    if cur:
        runs.append(cur)
    return []


def _should_break_run(wp: dict, last_drive, last_run_id, jump_m: float) -> bool:
    wp_rid = wp.get("run_id")
    if wp_rid is not None and last_run_id is not None and wp_rid != last_run_id:
        return True
    if wp.get("action") == "rotate" or last_drive is None:
        return False
    return math.hypot(float(wp["x"]) - float(last_drive["x"]), float(wp["y"]) - float(last_drive["y"])) > jump_m


def _split_stripe_runs(stripes: list, jump_m: float = 1.20) -> list:
    runs, cur = [], []
    last_drive = last_run_id = None
    for wp in stripes:
        if wp.get("phase") == "transit_stripe":
            if cur:
                runs.append(cur)
                cur = []
            runs.append([wp])
            last_drive = last_run_id = None
            continue
        if _should_break_run(wp, last_drive, last_run_id, jump_m):
            cur = _flush_on_jump(runs, cur)
            last_drive = None
        cur.append(wp)
        if wp.get("action") != "rotate":
            last_drive = wp
        if wp.get("run_id") is not None:
            last_run_id = wp["run_id"]
    if cur:
        runs.append(cur)
    return runs


def _group_uncleaned_arcs(edge_wps: list, tracker, radius_cells: int) -> list:
    arcs, cur = [], []
    for wp in edge_wps:
        is_clean = wp.get("action", "drive") == "drive" and _point_is_cleaned(tracker, float(wp["x"]), float(wp["y"]), radius_cells)
        if is_clean:
            if cur:
                arcs.append(cur)
                cur = []
        else:
            cur.append(wp)
    if cur:
        arcs.append(cur)
    return arcs


def _trim_arc_actions(arc: list) -> list:
    while arc and arc[0].get("action", "drive") in ("rotate", "reverse"):
        arc = arc[1:]
    while arc and arc[-1].get("action", "drive") in ("rotate", "reverse"):
        arc = arc[:-1]
    return arc


def _arc_keepable(arc: list, tracker, cleaned_thresh: float, radius_cells: int) -> bool:
    drives = [w for w in arc if w.get("action", "drive") == "drive"]
    min_pts = 1 if any(w.get("corner") in ("inside", "outside") for w in drives) else 2
    return len(drives) >= min_pts and segment_cleaned_fraction(drives, tracker, radius_cells=radius_cells) < cleaned_thresh


def filter_uncleaned_edge_arcs(
    edge_wps: list, tracker, cur_xy: tuple, cleaned_thresh: float = 0.70, radius_cells: int = 1
) -> list:
    """Extract contiguous uncleaned drive arcs from a room edge loop, ordered nearest-first."""
    if not edge_wps or tracker is None:
        return []
    kept = [
        arc for raw_arc in _group_uncleaned_arcs(edge_wps, tracker, radius_cells)
        for arc in (_trim_arc_actions(raw_arc),)
        if _arc_keepable(arc, tracker, cleaned_thresh, radius_cells)
    ]
    return _greedy_order_sequences(kept, cur_xy)


def _orient_stripe_run(run: list, cur_xy: tuple) -> list:
    """Strip stale leading stripe_turn rotate and orient run from its nearest endpoint."""
    while run and run[0].get("action") == "rotate":
        run = run[1:]
    drives = [w for w in run if w.get("action", "drive") == "drive"]
    if len(drives) < 2:
        return run
    d_start = math.hypot(float(drives[0]["x"]) - cur_xy[0], float(drives[0]["y"]) - cur_xy[1])
    d_end = math.hypot(float(drives[-1]["x"]) - cur_xy[0], float(drives[-1]["y"]) - cur_xy[1])
    if d_end + 0.15 < d_start:
        rev = list(reversed(drives))
        out = []
        for i, wp in enumerate(rev):
            nw = dict(wp)
            if i + 1 < len(rev):
                nw["yaw"] = round(math.atan2(float(rev[i + 1]["y"]) - float(wp["y"]), float(rev[i + 1]["x"]) - float(wp["x"])), 3)
            elif i > 0:
                nw["yaw"] = out[-1]["yaw"]
            out.append(nw)
        return out
    return drives


def filter_uncleaned_stripes(
    stripes: list, tracker, cur_xy: tuple, cleaned_thresh: float = 0.75
) -> list:
    """Drop already-cleaned stripe runs and greedily order remaining runs nearest-first."""
    if not stripes:
        return []
    runs = _split_stripe_runs(stripes)
    kept = []
    for run in runs:
        drives = [w for w in run if w.get("action", "drive") == "drive"]
        if not drives:
            continue
        if any(w.get("phase") == "transit_stripe" for w in run):
            continue
        if segment_cleaned_fraction(drives, tracker) < cleaned_thresh:
            kept.append(run)
    ordered = _greedy_order_sequences(kept, cur_xy)
    out = []
    cx, cy = float(cur_xy[0]), float(cur_xy[1])
    for run in ordered:
        oriented = _orient_stripe_run(run, (cx, cy))
        if oriented:
            out.extend(oriented)
            cx, cy = float(oriented[-1]["x"]), float(oriented[-1]["y"])
    return out


def _point_in_poly_mask(xs: np.ndarray, ys: np.ndarray, poly: list) -> np.ndarray:
    inside = np.zeros(xs.shape, dtype=bool)
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i][0]), float(poly[i][1])
        xj, yj = float(poly[j][0]), float(poly[j][1])
        cond = ((yi > ys) != (yj > ys)) & (xs < (xj - xi) * (ys - yi) / max(1e-9, abs(yj - yi)) * (1.0 if yj > yi else -1.0) + xi)
        inside ^= cond
        j = i
    return inside


def _cleared_in_expanded_zone(
    cleared: np.ndarray, poly: list, meta: dict, pad_cells: int = 8, tracker=None
) -> int:
    h, w = cleared.shape
    res = float(meta["resolution"])
    ox, oy = float(meta["origin"][0]), float(meta["origin"][1])
    xs_p = [float(p[0]) for p in poly]
    ys_p = [float(p[1]) for p in poly]
    c0 = max(0, int(math.floor((min(xs_p) - ox) / res)) - pad_cells)
    c1 = min(w, int(math.ceil((max(xs_p) - ox) / res)) + pad_cells + 1)
    r0 = max(0, (h - 1) - int(math.ceil((max(ys_p) - oy) / res)) - pad_cells)
    r1 = min(h, (h - 1) - int(math.floor((min(ys_p) - oy) / res)) + pad_cells + 1)
    if r0 >= r1 or c0 >= c1:
        return 0
    sub = cleared[r0:r1, c0:c1]
    if not np.any(sub):
        return 0
    if tracker is not None and getattr(tracker, "grid", None) is not None and tracker.grid.shape == cleared.shape:
        sub = sub & (~tracker.grid[r0:r1, c0:c1])
        if not np.any(sub):
            return 0
    rs_g, cs_g = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
    in_poly = _point_in_poly_mask(ox + cs_g * res, oy + (h - 1 - rs_g) * res, poly)
    # Include wall alcoves immediately adjacent (<=2 cells) to the polygon boundary.
    near_poly = in_poly
    for _ in range(2):
        p = np.pad(near_poly, 1, constant_values=False)
        near_poly = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] | near_poly
    return int(np.sum(sub & near_poly))


def zone_has_newly_opened_floor(
    map_pgm: str, live_env_pgm: str, zone_poly: list, meta: dict, min_cells: int = 4, tracker=None
) -> bool:
    """True if live_env_pgm has >= min_cells uncleaned newly cleared cells inside zone_poly."""
    if not zone_poly or not meta or not os.path.exists(map_pgm) or not os.path.exists(live_env_pgm):
        return False
    try:
        with open(map_pgm, "rb") as _bfp:
            with Image.open(_bfp) as bim:
                base_arr = np.array(bim.convert("L"))
        with open(live_env_pgm, "rb") as _lfp:
            with Image.open(_lfp) as lim:
                live_arr = np.array(lim.convert("L"))
        if base_arr.shape != live_arr.shape:
            return False
        cleared = (base_arr < 230) & (live_arr >= 230)
        if not np.any(cleared):
            return False
        return _cleared_in_expanded_zone(cleared, zone_poly, meta, pad_cells=8, tracker=tracker) >= min_cells
    except Exception:
        return False
