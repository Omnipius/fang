# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Greedy live replanning helpers for uncleaned furniture loops and sweep runs."""

import hashlib
import math
import os

import numpy as np
from PIL import Image

from grid_ops import area_cells_for_m2, cells_for_m
from live_replan_helpers import (
    append_oriented_run, diff_masks_present, flush_cur_if_any,
    maybe_add_mid_rotate, sample_seg_cleaned, step_arc_group,
    stripe_step_track, swath_step_counts, uncleaned_drive_idx_ok,
)

ENV_SIG_UNAVAILABLE = "__UNAVAILABLE__"


def _tracker_radius_cells(tracker, radius_cells) -> int:
    if radius_cells is not None:
        return int(radius_cells)
    res = float(getattr(tracker, "res", 0.05)) if tracker is not None else 0.05
    return cells_for_m(0.05, res, min_cells=1)


def _point_is_cleaned(tracker, bx: float, by: float, radius_cells: int) -> bool:
    r, c = tracker._w2rc(bx, by)
    r0, r1 = max(0, r - radius_cells), min(tracker.h, r + radius_cells + 1)
    c0, c1 = max(0, c - radius_cells), min(tracker.w, c + radius_cells + 1)
    return bool(np.any(tracker.grid[r0:r1, c0:c1])) if (r0 < r1 and c0 < c1) else False


def segment_cleaned_fraction(pts: list, tracker, radius_cells: int = None) -> float:
    """Fraction of polyline sampled every 0.10 m covered in tracker.grid."""
    if tracker is None or not pts:
        return 0.0
    rad = _tracker_radius_cells(tracker, radius_cells)
    total, cleaned = 1, int(_point_is_cleaned(tracker, float(pts[0]["x"]), float(pts[0]["y"]), rad))
    for i in range(1, len(pts)):
        c_s, t_s = sample_seg_cleaned(tracker, float(pts[i - 1]["x"]), float(pts[i - 1]["y"]), float(pts[i]["x"]), float(pts[i]["y"]), rad, _point_is_cleaned)
        cleaned, total = cleaned + c_s, total + t_s
    return (cleaned / float(total)) if total > 0 else 0.0


def _is_closed_loop(fl: list) -> bool:
    return len(fl) >= 2 and math.hypot(float(fl[0]["x"]) - float(fl[-1]["x"]), float(fl[0]["y"]) - float(fl[-1]["y"])) < 0.20


def _uncleaned_drive_idxs(open_fl: list, tracker, rad: int) -> list:
    return [i for i, w in filter(lambda iw: uncleaned_drive_idx_ok(tracker, iw[1], rad, _point_is_cleaned), enumerate(open_fl))]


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
    remaining, ordered, cx, cy = list(seqs), [], float(cur_xy[0]), float(cur_xy[1])
    while remaining:
        best_i = min(range(len(remaining)), key=lambda i: math.hypot(float(remaining[i][0]["x"]) - cx, float(remaining[i][0]["y"]) - cy))
        chosen = remaining.pop(best_i)
        ordered.append(chosen)
        cx, cy = float(chosen[-1]["x"]), float(chosen[-1]["y"])
    return ordered


def _keep_uncleaned_floop(fl: list, tracker, cur_xy: tuple, cleaned_thresh: float):
    drives = list(filter(lambda w: w.get("action", "drive") == "drive", fl))
    if not drives:
        return None
    frac = segment_cleaned_fraction(drives, tracker)
    if frac >= cleaned_thresh:
        return None
    return _rotate_loop_to_nearest_uncleaned(fl, tracker, cur_xy) if (tracker is not None and frac > 0.10) else fl


def filter_uncleaned_furniture_loops(floops: list, tracker, cur_xy: tuple, cleaned_thresh: float = 0.70) -> list:
    """Keep uncleaned furniture loops, rotate partially cleaned closed loops, order nearest-first."""
    if not floops:
        return []
    kept = list(filter(None, (_keep_uncleaned_floop(fl, tracker, cur_xy, cleaned_thresh) for fl in floops)))
    return _greedy_order_sequences(kept, cur_xy)


def _flush_on_jump(runs: list, cur: list) -> list:
    if cur and cur[-1].get("action") == "rotate":
        lead = cur.pop()
        flush_cur_if_any(runs, cur)
        return [lead]
    flush_cur_if_any(runs, cur)
    return []


def _run_id_changed(wp_rid, last_run_id) -> bool:
    return wp_rid is not None and last_run_id is not None and wp_rid != last_run_id


def _should_break_run(wp: dict, last_drive, last_run_id, jump_m: float) -> bool:
    if _run_id_changed(wp.get("run_id"), last_run_id):
        return True
    if wp.get("action") == "rotate" or last_drive is None:
        return False
    return math.hypot(float(wp["x"]) - float(last_drive["x"]), float(wp["y"]) - float(last_drive["y"])) > jump_m


def _swath_sample_counts(tracker, x0: float, y0: float, x1: float, y1: float, half_w: float) -> tuple:
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 1e-4:
        return 0, 0
    nx, ny, steps = -(y1 - y0) / dist, (x1 - x0) / dist, max(2, int(math.ceil(dist / 0.08)))
    offsets, total, cleaned = (-half_w, -0.5 * half_w, 0.0, 0.5 * half_w, half_w), 0, 0
    for k in range(steps + 1):
        t = k / float(steps)
        c_v, t_v = swath_step_counts(tracker, x0 + t * (x1 - x0), y0 + t * (y1 - y0), nx, ny, offsets)
        cleaned, total = cleaned + c_v, total + t_v
    return cleaned, total


def _sum_swath_counts(pts: list, tracker, half_w: float) -> float:
    total = cleaned = 0
    for i in range(1, len(pts)):
        c_seg, t_seg = _swath_sample_counts(tracker, float(pts[i - 1]["x"]), float(pts[i - 1]["y"]), float(pts[i]["x"]), float(pts[i]["y"]), half_w)
        cleaned, total = cleaned + c_seg, total + t_seg
    return (cleaned / float(total)) if total > 0 else 0.0


def stripe_swath_cleaned_fraction(pts: list, tracker, half_w: float = 0.11) -> float:
    """Exact fraction of a polyline's brush swath (-half_w..+half_w) already cleaned in tracker.grid."""
    if tracker is None or not pts:
        return 0.0
    if len(pts) == 1:
        return float(_point_is_cleaned(tracker, float(pts[0]["x"]), float(pts[0]["y"]), 0))
    return _sum_swath_counts(pts, tracker, half_w)


def _handle_transit_wp(runs: list, cur: list, wp: dict) -> tuple:
    flush_cur_if_any(runs, cur)
    if wp.get("run_id") is not None:
        start_wp = {**wp, "phase": "stripe"}
        return [start_wp], start_wp, wp["run_id"]
    runs.append([wp])
    return [], None, None


def _step_split_stripe(runs: list, cur: list, wp: dict, last_drive, last_run_id, jump_m: float) -> tuple:
    if wp.get("phase") == "transit_stripe":
        return _handle_transit_wp(runs, cur, wp)
    if _should_break_run(wp, last_drive, last_run_id, jump_m):
        cur, last_drive = _flush_on_jump(runs, cur), None
    last_drive, last_run_id = stripe_step_track(cur, wp, last_drive, last_run_id)
    return cur, last_drive, last_run_id


def _split_stripe_runs(stripes: list, jump_m: float = 1.20) -> list:
    runs, cur, last_drive, last_run_id = [], [], None, None
    for wp in stripes:
        cur, last_drive, last_run_id = _step_split_stripe(runs, cur, wp, last_drive, last_run_id, jump_m)
    flush_cur_if_any(runs, cur)
    return runs


def _group_uncleaned_arcs(edge_wps: list, tracker, radius_cells: int) -> list:
    arcs, cur = [], []
    for wp in edge_wps:
        is_clean = wp.get("action", "drive") == "drive" and _point_is_cleaned(tracker, float(wp["x"]), float(wp["y"]), radius_cells)
        cur = step_arc_group(arcs, cur, wp, is_clean)
    flush_cur_if_any(arcs, cur)
    return arcs


def _trim_arc_actions(arc: list) -> list:
    while arc and arc[0].get("action", "drive") in ("rotate", "reverse"):
        arc = arc[1:]
    while arc and arc[-1].get("action", "drive") in ("rotate", "reverse"):
        arc = arc[:-1]
    return arc


def _arc_keepable(arc: list, tracker, cleaned_thresh: float, radius_cells: int) -> bool:
    drives = list(filter(lambda w: w.get("action", "drive") == "drive", arc))
    min_pts = 1 if any(w.get("corner") in ("inside", "outside") for w in drives) else 2
    return len(drives) >= min_pts and segment_cleaned_fraction(drives, tracker, radius_cells=radius_cells) < cleaned_thresh


def filter_uncleaned_edge_arcs(edge_wps: list, tracker, cur_xy: tuple, cleaned_thresh: float = 0.70, radius_cells: int = None) -> list:
    """Extract contiguous uncleaned drive arcs from a room edge loop, ordered nearest-first."""
    if not edge_wps or tracker is None:
        return []
    rad = _tracker_radius_cells(tracker, radius_cells)
    arcs = (_trim_arc_actions(raw_arc) for raw_arc in _group_uncleaned_arcs(edge_wps, tracker, rad))
    return _greedy_order_sequences(list(filter(lambda a: _arc_keepable(a, tracker, cleaned_thresh, rad), arcs)), cur_xy)


def _hold_prev_yaw(out: list, cur: dict, prev_yaw):
    out.append({**cur, "yaw": prev_yaw if prev_yaw is not None else cur.get("yaw", 0.0)})
    return prev_yaw


def _step_mid_rotate(out: list, prev: dict, cur: dict, prev_yaw):
    dx, dy = float(cur["x"]) - float(prev["x"]), float(cur["y"]) - float(prev["y"])
    if math.hypot(dx, dy) < 0.08:
        return _hold_prev_yaw(out, cur, prev_yaw)
    seg_yaw = round(math.atan2(dy, dx), 3)
    maybe_add_mid_rotate(out, prev, cur, prev_yaw, seg_yaw)
    out.append({**cur, "yaw": seg_yaw})
    return seg_yaw


def _reinsert_mid_rotates(drives: list) -> list:
    out, prev_yaw = [dict(drives[0])], None
    for idx in range(1, len(drives)):
        prev_yaw = _step_mid_rotate(out, drives[idx - 1], drives[idx], prev_yaw)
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
    drives = list(filter(lambda w: w.get("action", "drive") == "drive", run))
    if len(drives) < 2:
        return list(run)
    d_start = math.hypot(float(drives[0]["x"]) - cur_xy[0], float(drives[0]["y"]) - cur_xy[1])
    d_end = math.hypot(float(drives[-1]["x"]) - cur_xy[0], float(drives[-1]["y"]) - cur_xy[1])
    return _reinsert_mid_rotates(list(reversed(drives))) if d_end + 0.15 < d_start else list(run)


def _stripe_run_needs_clean(run: list, tracker, cleaned_thresh: float) -> bool:
    drives = list(filter(lambda w: w.get("action", "drive") == "drive", run))
    if not drives or any(w.get("phase") == "transit_stripe" for w in run):
        return False
    return not (stripe_swath_cleaned_fraction(drives, tracker) >= cleaned_thresh and segment_cleaned_fraction(drives, tracker, radius_cells=0) >= cleaned_thresh)


def filter_uncleaned_stripes(stripes: list, tracker, cur_xy: tuple, cleaned_thresh: float = 0.85) -> list:
    """Drop already-cleaned stripe runs (exact center & brush swath) and order remaining nearest-first."""
    if not stripes:
        return []
    kept = list(filter(lambda run: _stripe_run_needs_clean(run, tracker, cleaned_thresh), _split_stripe_runs(stripes)))
    out, (cx, cy) = [], (float(cur_xy[0]), float(cur_xy[1]))
    for run in _greedy_order_sequences(kept, cur_xy):
        cx, cy = append_oriented_run(out, _orient_stripe_run(run, (cx, cy)), cx, cy)
    return out


def _toggle_poly_edge(inside: np.ndarray, xs: np.ndarray, ys: np.ndarray, pi, pj) -> None:
    xi, yi, xj, yj = float(pi[0]), float(pi[1]), float(pj[0]), float(pj[1])
    sgn = 1.0 if yj > yi else -1.0
    inside ^= ((yi > ys) != (yj > ys)) & (xs < (xj - xi) * (ys - yi) / max(1e-9, abs(yj - yi)) * sgn + xi)


def _point_in_poly_mask(xs: np.ndarray, ys: np.ndarray, poly: list) -> np.ndarray:
    inside, n, j = np.zeros(xs.shape, dtype=bool), len(poly), len(poly) - 1
    for i in range(n):
        _toggle_poly_edge(inside, xs, ys, poly[i], poly[j])
        j = i
    return inside


def _dilate_4_steps(mask: np.ndarray, steps: int) -> np.ndarray:
    near = mask
    for _ in range(steps):
        p = np.pad(near, 1, constant_values=False)
        near = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] | near
    return near


def _poly_bbox_rc(poly: list, h: int, w: int, ox: float, oy: float, res: float, pad: int) -> tuple:
    xs_p, ys_p = [float(p[0]) for p in poly], [float(p[1]) for p in poly]
    c0, c1 = max(0, int(math.floor((min(xs_p) - ox) / res)) - pad), min(w, int(math.ceil((max(xs_p) - ox) / res)) + pad + 1)
    r0, r1 = max(0, (h - 1) - int(math.ceil((max(ys_p) - oy) / res)) - pad), min(h, (h - 1) - int(math.floor((min(ys_p) - oy) / res)) + pad + 1)
    return r0, r1, c0, c1


def _mask_out_tracker_grid(sub: np.ndarray, tracker, r0: int, r1: int, c0: int, c1: int, full_shape: tuple) -> np.ndarray:
    tgrid = getattr(tracker, "grid", None) if tracker is not None else None
    return (sub & (~tgrid[r0:r1, c0:c1])) if (tgrid is not None and tgrid.shape == full_shape) else sub


def _sub_in_bounds(cleared: np.ndarray, tracker, r0: int, r1: int, c0: int, c1: int):
    if r0 >= r1 or c0 >= c1:
        return None
    return _mask_out_tracker_grid(cleared[r0:r1, c0:c1], tracker, r0, r1, c0, c1, cleared.shape)


def _cleared_in_expanded_zone(cleared: np.ndarray, poly: list, meta: dict, pad_cells: int = None, tracker=None) -> int:
    h, w, res = cleared.shape[0], cleared.shape[1], float(meta["resolution"])
    pad = cells_for_m(0.40, res, min_cells=8) if pad_cells is None else int(pad_cells)
    ox, oy = float(meta["origin"][0]), float(meta["origin"][1])
    r0, r1, c0, c1 = _poly_bbox_rc(poly, h, w, ox, oy, res, pad)
    sub = _sub_in_bounds(cleared, tracker, r0, r1, c0, c1)
    if sub is None or not np.any(sub):
        return 0
    rs_g, cs_g = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
    return int(np.sum(sub & _dilate_4_steps(_point_in_poly_mask(ox + cs_g * res, oy + (h - 1 - rs_g) * res, poly), cells_for_m(0.10, res, min_cells=2))))


def _valid_opened_paths(map_pgm: str, live_env_pgm: str, zone_poly: list, meta: dict) -> bool:
    return bool(zone_poly and meta and os.path.exists(map_pgm) and os.path.exists(live_env_pgm))


def _check_opened_floor(map_pgm: str, live_env_pgm: str, zone_poly: list, meta: dict, min_cells, tracker) -> bool:
    res = float(meta.get("resolution", 0.05))
    eff_min = area_cells_for_m2(0.06, res, min_cells=12) if min_cells is None else int(min_cells)
    base_arr, live_arr = _load_pgm_pair_gray(map_pgm, live_env_pgm)
    if base_arr is None:
        return False
    cleared = ((base_arr < 230) & (live_arr >= 230)) | (live_arr == 255)
    return bool(np.any(cleared)) and _cleared_in_expanded_zone(cleared, zone_poly, meta, tracker=tracker) >= eff_min


def zone_has_newly_opened_floor(map_pgm: str, live_env_pgm: str, zone_poly: list, meta: dict, min_cells: int = None, tracker=None) -> bool:
    """True if live_env_pgm has >= min_cells uncleaned newly cleared cells inside zone_poly."""
    if not _valid_opened_paths(map_pgm, live_env_pgm, zone_poly, meta):
        return False
    try:
        return _check_opened_floor(map_pgm, live_env_pgm, zone_poly, meta, min_cells, tracker)
    except Exception:
        return False


def _zone_bbox_rc(zone_poly: list, h: int, w: int, ox: float, oy: float, res: float, pad: int) -> tuple:
    return _poly_bbox_rc(zone_poly, h, w, ox, oy, res, pad)


def _load_pgm_pair_gray(map_pgm: str, live_env_pgm: str):
    with open(map_pgm, "rb") as _bfp, Image.open(_bfp) as bim:
        base_arr = np.array(bim.convert("L"))
    with open(live_env_pgm, "rb") as _lfp, Image.open(_lfp) as lim:
        live_arr = np.array(lim.convert("L"))
    return (base_arr, live_arr) if base_arr.shape == live_arr.shape else (None, None)


def _zone_diff_digest(added: np.ndarray, cleared: np.ndarray):
    if not diff_masks_present(added, cleared):
        return None
    digest = hashlib.blake2b(np.packbits(added).tobytes() + b"|" + np.packbits(cleared).tobytes(), digest_size=8).hexdigest()
    return (int(np.count_nonzero(added)), int(np.count_nonzero(cleared)), digest)


def _zone_diff_masks(base_arr: np.ndarray, live_arr: np.ndarray, zone_poly: list, meta: dict, pad_m: float):
    res, ox, oy = float(meta.get("resolution", 0.05)), float(meta["origin"][0]), float(meta["origin"][1])
    h, w, pad = base_arr.shape[0], base_arr.shape[1], cells_for_m(pad_m, res, min_cells=4)
    r0, r1, c0, c1 = _poly_bbox_rc(zone_poly, h, w, ox, oy, res, pad)
    if r0 >= r1 or c0 >= c1:
        return None
    bsub, lsub = base_arr[r0:r1, c0:c1], live_arr[r0:r1, c0:c1]
    added_raw = ((bsub >= 230) | ((bsub >= 100) & (bsub < 230))) & (lsub < 100)
    cleared_raw = ((bsub < 230) & (lsub >= 230)) | (lsub == 255)
    if not diff_masks_present(added_raw, cleared_raw):
        return None
    rs_g, cs_g = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
    near_poly = _dilate_4_steps(_point_in_poly_mask(ox + cs_g * res, oy + (h - 1 - rs_g) * res, zone_poly), pad)
    return added_raw & near_poly, cleared_raw & near_poly


def _compute_zone_sig(map_pgm: str, live_env_pgm: str, zone_poly: list, meta: dict, pad_m: float):
    base_arr, live_arr = _load_pgm_pair_gray(map_pgm, live_env_pgm)
    if base_arr is None:
        return ENV_SIG_UNAVAILABLE
    masks = _zone_diff_masks(base_arr, live_arr, zone_poly, meta, pad_m)
    return _zone_diff_digest(*masks) if masks is not None else None


def zone_live_env_sig(map_pgm: str, live_env_pgm: str, zone_poly: list, meta: dict, pad_m: float = 0.25):
    """Return a compact content signature of live_env diffs inside zone_poly (+pad_m), or None if unchanged."""
    if not _valid_opened_paths(map_pgm, live_env_pgm, zone_poly, meta):
        return ENV_SIG_UNAVAILABLE
    try:
        return _compute_zone_sig(map_pgm, live_env_pgm, zone_poly, meta, pad_m)
    except Exception:
        return ENV_SIG_UNAVAILABLE
