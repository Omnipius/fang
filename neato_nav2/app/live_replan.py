# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Greedy live replanning helpers for uncleaned furniture loops and sweep runs."""

import hashlib
import math
import os

import numpy as np
from PIL import Image

from grid_ops import area_cells_for_m2, cells_for_m

ENV_SIG_UNAVAILABLE = "__UNAVAILABLE__"


def _tracker_radius_cells(tracker, radius_cells) -> int:
    if radius_cells is not None:
        return int(radius_cells)
    res = float(getattr(tracker, "res", 0.05)) if tracker is not None else 0.05
    return cells_for_m(0.05, res, min_cells=1)


def _point_is_cleaned(tracker, bx: float, by: float, radius_cells: int) -> bool:
    r, c = tracker._w2rc(bx, by)
    h, w = tracker.h, tracker.w
    r0, r1 = max(0, r - radius_cells), min(h, r + radius_cells + 1)
    c0, c1 = max(0, c - radius_cells), min(w, c + radius_cells + 1)
    if r0 >= r1 or c0 >= c1:
        return False
    return bool(np.any(tracker.grid[r0:r1, c0:c1]))


def segment_cleaned_fraction(pts: list, tracker, radius_cells: int = None) -> float:
    """Fraction of polyline sampled every 0.10 m covered in tracker.grid."""
    if tracker is None or not pts:
        return 0.0
    rad = _tracker_radius_cells(tracker, radius_cells)
    total = 0
    cleaned = 0
    for i in range(len(pts)):
        x0, y0 = float(pts[i]["x"]), float(pts[i]["y"])
        if i == 0:
            total += 1
            cleaned += int(_point_is_cleaned(tracker, x0, y0, rad))
            continue
        px, py = float(pts[i - 1]["x"]), float(pts[i - 1]["y"])
        dist = math.hypot(x0 - px, y0 - py)
        steps = max(1, int(math.ceil(dist / 0.10)))
        for k in range(1, steps + 1):
            t = k / float(steps)
            bx = px + t * (x0 - px)
            by = py + t * (y0 - py)
            total += 1
            cleaned += int(_point_is_cleaned(tracker, bx, by, rad))
    return (cleaned / float(total)) if total > 0 else 0.0


def _is_closed_loop(fl: list) -> bool:
    return len(fl) >= 2 and math.hypot(float(fl[0]["x"]) - float(fl[-1]["x"]), float(fl[0]["y"]) - float(fl[-1]["y"])) < 0.20


def _uncleaned_drive_idxs(open_fl: list, tracker, rad: int) -> list:
    return [i for i, w in enumerate(open_fl) if w.get("action", "drive") == "drive" and not _point_is_cleaned(tracker, float(w["x"]), float(w["y"]), rad)]


def _rotate_loop_to_nearest_uncleaned(fl: list, tracker, cur_xy: tuple) -> list:
    if not _is_closed_loop(fl) or len(fl) <= 3:
        return list(fl)
    open_fl = list(fl[:-1])
    uncleaned_idxs = _uncleaned_drive_idxs(open_fl, tracker, _tracker_radius_cells(tracker, None))
    if not uncleaned_idxs:
        return list(fl)
    k0 = min(uncleaned_idxs, key=lambda i: math.hypot(float(open_fl[i]["x"]) - cur_xy[0], float(open_fl[i]["y"]) - cur_xy[1]))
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


def _keep_uncleaned_floop(fl: list, tracker, cur_xy: tuple, cleaned_thresh: float):
    drives = [w for w in fl if w.get("action", "drive") == "drive"]
    if not drives:
        return None
    frac = segment_cleaned_fraction(drives, tracker)
    if frac >= cleaned_thresh:
        return None
    if tracker is not None and frac > 0.10:
        return _rotate_loop_to_nearest_uncleaned(fl, tracker, cur_xy)
    return fl


def filter_uncleaned_furniture_loops(
    floops: list, tracker, cur_xy: tuple, cleaned_thresh: float = 0.70
) -> list:
    """Keep uncleaned furniture loops, rotate partially cleaned closed loops, order nearest-first."""
    if not floops:
        return []
    kept = [out for fl in floops for out in (_keep_uncleaned_floop(fl, tracker, cur_xy, cleaned_thresh),) if out is not None]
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


def _swath_sample_counts(tracker, x0: float, y0: float, x1: float, y1: float, half_w: float) -> tuple:
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 1e-4:
        return 0, 0
    tx, ty = (x1 - x0) / dist, (y1 - y0) / dist
    nx, ny = -ty, tx
    steps = max(2, int(math.ceil(dist / 0.08)))
    total = cleaned = 0
    offsets = (-half_w, -0.5 * half_w, 0.0, 0.5 * half_w, half_w)
    for k in range(steps + 1):
        t = k / float(steps)
        bx, by = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
        for lat in offsets:
            r, c = tracker._w2rc(bx + lat * nx, by + lat * ny)
            if 0 <= r < tracker.h and 0 <= c < tracker.w:
                total += 1
                cleaned += int(bool(tracker.grid[r, c]))
    return cleaned, total


def stripe_swath_cleaned_fraction(pts: list, tracker, half_w: float = 0.11) -> float:
    """Exact fraction of a polyline's brush swath (-half_w..+half_w) already cleaned in tracker.grid."""
    if tracker is None or not pts:
        return 0.0
    if len(pts) == 1:
        return 1.0 if _point_is_cleaned(tracker, float(pts[0]["x"]), float(pts[0]["y"]), 0) else 0.0
    total = cleaned = 0
    for i in range(1, len(pts)):
        c_seg, t_seg = _swath_sample_counts(
            tracker,
            float(pts[i - 1]["x"]), float(pts[i - 1]["y"]),
            float(pts[i]["x"]), float(pts[i]["y"]),
            half_w,
        )
        cleaned += c_seg
        total += t_seg
    return (cleaned / float(total)) if total > 0 else 0.0


def _handle_transit_wp(runs: list, cur: list, wp: dict) -> tuple:
    if cur:
        runs.append(cur)
    if wp.get("run_id") is not None:
        start_wp = {**wp, "phase": "stripe"}
        return [start_wp], start_wp, wp["run_id"]
    runs.append([wp])
    return [], None, None


def _split_stripe_runs(stripes: list, jump_m: float = 1.20) -> list:
    runs, cur = [], []
    last_drive = last_run_id = None
    for wp in stripes:
        if wp.get("phase") == "transit_stripe":
            cur, last_drive, last_run_id = _handle_transit_wp(runs, cur, wp)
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
    edge_wps: list, tracker, cur_xy: tuple, cleaned_thresh: float = 0.70, radius_cells: int = None
) -> list:
    """Extract contiguous uncleaned drive arcs from a room edge loop, ordered nearest-first."""
    if not edge_wps or tracker is None:
        return []
    rad = _tracker_radius_cells(tracker, radius_cells)
    kept = [
        arc for raw_arc in _group_uncleaned_arcs(edge_wps, tracker, rad)
        for arc in (_trim_arc_actions(raw_arc),)
        if _arc_keepable(arc, tracker, cleaned_thresh, rad)
    ]
    return _greedy_order_sequences(kept, cur_xy)


def _reinsert_mid_rotates(drives: list) -> list:
    out, prev_yaw = [dict(drives[0])], None
    for idx in range(1, len(drives)):
        prev, cur = drives[idx - 1], drives[idx]
        dx, dy = float(cur["x"]) - float(prev["x"]), float(cur["y"]) - float(prev["y"])
        if math.hypot(dx, dy) < 0.08:
            out.append({**cur, "yaw": prev_yaw if prev_yaw is not None else cur.get("yaw", 0.0)})
            continue
        seg_yaw = round(math.atan2(dy, dx), 3)
        if prev_yaw is None:
            for w in out:
                w["yaw"] = seg_yaw
        elif abs((seg_yaw - prev_yaw + math.pi) % (2.0 * math.pi) - math.pi) > math.radians(20.0):
            out.append({
                "x": prev["x"], "y": prev["y"], "yaw": seg_yaw,
                "zone_id": cur.get("zone_id"), "zone_name": cur.get("zone_name"),
                "phase": "stripe_turn", "action": "rotate",
            })
        out.append({**cur, "yaw": seg_yaw})
        prev_yaw = seg_yaw
    return out


def _strip_edge_rotates(run: list) -> list:
    while run and run[0].get("action") == "rotate":
        run = run[1:]
    while run and run[-1].get("action") == "rotate":
        run = run[:-1]
    return run


def _orient_stripe_run(run: list, cur_xy: tuple) -> list:
    """Strip stale leading/trailing rotates, preserve mid-run rotates, and orient from nearest end."""
    run = _strip_edge_rotates(run)
    drives = [w for w in run if w.get("action", "drive") == "drive"]
    if len(drives) < 2:
        return list(run)
    d_start = math.hypot(float(drives[0]["x"]) - cur_xy[0], float(drives[0]["y"]) - cur_xy[1])
    d_end = math.hypot(float(drives[-1]["x"]) - cur_xy[0], float(drives[-1]["y"]) - cur_xy[1])
    if d_end + 0.15 < d_start:
        return _reinsert_mid_rotates(list(reversed(drives)))
    return list(run)


def _stripe_run_needs_clean(run: list, tracker, cleaned_thresh: float) -> bool:
    drives = [w for w in run if w.get("action", "drive") == "drive"]
    if not drives or any(w.get("phase") == "transit_stripe" for w in run):
        return False
    swath_clean = stripe_swath_cleaned_fraction(drives, tracker) >= cleaned_thresh
    center_clean = segment_cleaned_fraction(drives, tracker, radius_cells=0) >= cleaned_thresh
    return not (swath_clean and center_clean)


def filter_uncleaned_stripes(
    stripes: list, tracker, cur_xy: tuple, cleaned_thresh: float = 0.85
) -> list:
    """Drop already-cleaned stripe runs (exact center & brush swath) and order remaining nearest-first."""
    if not stripes:
        return []
    kept = [run for run in _split_stripe_runs(stripes) if _stripe_run_needs_clean(run, tracker, cleaned_thresh)]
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


def _dilate_4_steps(mask: np.ndarray, steps: int) -> np.ndarray:
    near = mask
    for _ in range(steps):
        p = np.pad(near, 1, constant_values=False)
        near = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] | near
    return near


def _poly_bbox_rc(poly: list, h: int, w: int, ox: float, oy: float, res: float, pad: int) -> tuple:
    xs_p = [float(p[0]) for p in poly]
    ys_p = [float(p[1]) for p in poly]
    c0, c1 = max(0, int(math.floor((min(xs_p) - ox) / res)) - pad), min(w, int(math.ceil((max(xs_p) - ox) / res)) + pad + 1)
    r0, r1 = max(0, (h - 1) - int(math.ceil((max(ys_p) - oy) / res)) - pad), min(h, (h - 1) - int(math.floor((min(ys_p) - oy) / res)) + pad + 1)
    return r0, r1, c0, c1


def _mask_out_tracker_grid(sub: np.ndarray, tracker, r0: int, r1: int, c0: int, c1: int, full_shape: tuple) -> np.ndarray:
    tgrid = getattr(tracker, "grid", None) if tracker is not None else None
    return (sub & (~tgrid[r0:r1, c0:c1])) if (tgrid is not None and tgrid.shape == full_shape) else sub


def _cleared_in_expanded_zone(
    cleared: np.ndarray, poly: list, meta: dict, pad_cells: int = None, tracker=None
) -> int:
    h, w, res = cleared.shape[0], cleared.shape[1], float(meta["resolution"])
    pad = cells_for_m(0.40, res, min_cells=8) if pad_cells is None else int(pad_cells)
    ox, oy = float(meta["origin"][0]), float(meta["origin"][1])
    r0, r1, c0, c1 = _poly_bbox_rc(poly, h, w, ox, oy, res, pad)
    if r0 >= r1 or c0 >= c1:
        return 0
    sub = _mask_out_tracker_grid(cleared[r0:r1, c0:c1], tracker, r0, r1, c0, c1, cleared.shape)
    if not np.any(sub):
        return 0
    rs_g, cs_g = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
    in_poly = _point_in_poly_mask(ox + cs_g * res, oy + (h - 1 - rs_g) * res, poly)
    return int(np.sum(sub & _dilate_4_steps(in_poly, cells_for_m(0.10, res, min_cells=2))))


def _valid_opened_paths(map_pgm: str, live_env_pgm: str, zone_poly: list, meta: dict) -> bool:
    return bool(zone_poly and meta and os.path.exists(map_pgm) and os.path.exists(live_env_pgm))


def zone_has_newly_opened_floor(
    map_pgm: str, live_env_pgm: str, zone_poly: list, meta: dict, min_cells: int = None, tracker=None
) -> bool:
    """True if live_env_pgm has >= min_cells uncleaned newly cleared cells inside zone_poly."""
    if not _valid_opened_paths(map_pgm, live_env_pgm, zone_poly, meta):
        return False
    try:
        res = float(meta.get("resolution", 0.05))
        eff_min = area_cells_for_m2(0.06, res, min_cells=12) if min_cells is None else int(min_cells)
        base_arr, live_arr = _load_pgm_pair_gray(map_pgm, live_env_pgm)
        cleared = (base_arr < 230) & (live_arr >= 230) if base_arr.shape == live_arr.shape else None
        if cleared is None or not np.any(cleared):
            return False
        return _cleared_in_expanded_zone(cleared, zone_poly, meta, tracker=tracker) >= eff_min
    except Exception:
        return False


def _zone_bbox_rc(zone_poly: list, h: int, w: int, ox: float, oy: float, res: float, pad: int) -> tuple:
    xs_p = [float(p[0]) for p in zone_poly]
    ys_p = [float(p[1]) for p in zone_poly]
    c0 = max(0, int(math.floor((min(xs_p) - ox) / res)) - pad)
    c1 = min(w, int(math.ceil((max(xs_p) - ox) / res)) + pad + 1)
    r0 = max(0, (h - 1) - int(math.ceil((max(ys_p) - oy) / res)) - pad)
    r1 = min(h, (h - 1) - int(math.floor((min(ys_p) - oy) / res)) + pad + 1)
    return r0, r1, c0, c1


def _load_pgm_pair_gray(map_pgm: str, live_env_pgm: str):
    with open(map_pgm, "rb") as _bfp:
        with Image.open(_bfp) as bim:
            base_arr = np.array(bim.convert("L"))
    with open(live_env_pgm, "rb") as _lfp:
        with Image.open(_lfp) as lim:
            live_arr = np.array(lim.convert("L"))
    return (base_arr, live_arr) if base_arr.shape == live_arr.shape else (None, None)


def _zone_diff_digest(added: np.ndarray, cleared: np.ndarray):
    if not (np.any(added) or np.any(cleared)):
        return None
    digest = hashlib.blake2b(
        np.packbits(added).tobytes() + b"|" + np.packbits(cleared).tobytes(), digest_size=8
    ).digest()
    return (int(np.count_nonzero(added)), int(np.count_nonzero(cleared)), digest)


def _zone_diff_masks(base_arr: np.ndarray, live_arr: np.ndarray, zone_poly: list, meta: dict, pad_m: float):
    res, ox, oy = float(meta.get("resolution", 0.05)), float(meta["origin"][0]), float(meta["origin"][1])
    h, w = base_arr.shape
    pad = cells_for_m(pad_m, res, min_cells=4)
    r0, r1, c0, c1 = _zone_bbox_rc(zone_poly, h, w, ox, oy, res, pad)
    if r0 >= r1 or c0 >= c1:
        return None
    bsub, lsub = base_arr[r0:r1, c0:c1], live_arr[r0:r1, c0:c1]
    added_raw = ((bsub >= 230) | ((bsub >= 100) & (bsub < 230))) & (lsub < 100)
    cleared_raw = ((bsub < 230) & (lsub >= 230)) | (lsub == 255)
    if not (np.any(added_raw) or np.any(cleared_raw)):
        return None
    rs_g, cs_g = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
    near_poly = _dilate_4_steps(_point_in_poly_mask(ox + cs_g * res, oy + (h - 1 - rs_g) * res, zone_poly), pad)
    return added_raw & near_poly, cleared_raw & near_poly


def zone_live_env_sig(
    map_pgm: str, live_env_pgm: str, zone_poly: list, meta: dict, pad_m: float = 0.25
):
    """Return a compact content signature of live_env diffs inside zone_poly (+pad_m), or None if unchanged."""
    if not _valid_opened_paths(map_pgm, live_env_pgm, zone_poly, meta):
        return ENV_SIG_UNAVAILABLE
    try:
        base_arr, live_arr = _load_pgm_pair_gray(map_pgm, live_env_pgm)
        if base_arr is None:
            return ENV_SIG_UNAVAILABLE
        masks = _zone_diff_masks(base_arr, live_arr, zone_poly, meta, pad_m)
        return None if masks is None else _zone_diff_digest(*masks)
    except Exception:
        return ENV_SIG_UNAVAILABLE
