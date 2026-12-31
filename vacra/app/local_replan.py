# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Local ROI mask construction and surgical edge/furniture-loop patch replanning."""

import math
import os

import numpy as np
from PIL import Image

from grid_ops import area_cells_for_m2, cells_for_m
from local_replan_helpers import (
    append_rotate_if_needed,
    append_wps_segs,
    drive_yaw_for_step,
    format_ring_patch_result,
    is_drive_blocked,
    rc_in_zone,
    ring_patch_ready,
    roi_bounds_empty,
    trim_chain_pts,
    wrap_angle,
    zone_reachable_from_pose,
    zone_with_door_margin,
)
from planner.edge_planner import _subdivide_waypoints_max_step
from planner.grid_routing import (
    DEFAULT_FRONT_X,
    DEFAULT_HALF_W,
    _box_erosion,
    _disk_dilation,
    _disk_erosion,
    _line_clear_on_mask,
    _nearest_true_rc,
    _rasterize_polygon,
    _route_on_mask,
)
from planner.live_map_prep import _split_solid_and_small_obs


def _wrap_angle(a: float) -> float:
    return wrap_angle(a)


def _read_pgm_cached(path: str, mtime: float):
    from collections import OrderedDict
    cache = globals().setdefault("_PGM_GRAY_CACHE", OrderedDict())
    hit = cache.get(path)
    if hit is not None and hit[0] == mtime:
        cache.move_to_end(path)
        return hit[1].copy()
    with open(path, "rb") as fp:
        with Image.open(fp) as im:
            arr = np.array(im.convert("L"))
    cache[path] = (mtime, arr)
    if len(cache) > 4:
        cache.popitem(last=False)
    return arr.copy()


def load_pgm_gray(path: str):
    """Windows-safe PGM/image loader with 4-entry mtime cache returning a uint8 numpy copy or None."""
    if not path or not os.path.exists(path):
        return None
    try:
        return _read_pgm_cached(path, os.path.getmtime(path))
    except Exception:
        return None


def compute_roi_bounds(pts_xy: list, h: int, w: int, ox: float, oy: float, res: float, pad_m: float = 1.25) -> tuple:
    """Return clamped (r0, r1, c0, c1, roi_ox, roi_oy) around world pts_xy with pad_m margin."""
    pad = cells_for_m(pad_m, res, min_cells=16)
    xs = [float(p[0]) for p in pts_xy]
    ys = [float(p[1]) for p in pts_xy]
    c0 = max(0, int(math.floor((min(xs) - ox) / res)) - pad)
    c1 = min(w, int(math.ceil((max(xs) - ox) / res)) + pad + 1)
    r0 = max(0, (h - 1) - int(math.ceil((max(ys) - oy) / res)) - pad)
    r1 = min(h, (h - 1) - int(math.floor((min(ys) - oy) / res)) + pad + 1)
    return r0, r1, c0, c1, ox + c0 * res, oy + (h - r1) * res


def w2roi(roi: dict, x: float, y: float) -> tuple:
    """Convert world (x, y) into integer local ROI (row, col)."""
    res = roi["res"]
    lr = int(round((roi["h"] - 1) - (float(y) - roi["oy"]) / res))
    lc = int(round((float(x) - roi["ox"]) / res))
    return lr, lc


def roi2w(roi: dict, lr: float, lc: float) -> tuple:
    """Convert local ROI (row, col) into rounded world (x, y)."""
    res = roi["res"]
    return round(roi["ox"] + float(lc) * res, 3), round(roi["oy"] + (roi["h"] - 1 - float(lr)) * res, 3)


def _load_opt_crop(path: str, shape: tuple, r0: int, r1: int, c0: int, c1: int, thresh: int) -> np.ndarray:
    arr = load_pgm_gray(path)
    if arr is None or arr.shape != shape:
        return np.zeros((r1 - r0, c1 - c0), dtype=bool)
    return arr[r0:r1, c0:c1] < thresh


def _compute_zone_sub(zone_poly, roi_w: int, roi_h: int, res: float, roi_ox: float, roi_oy: float) -> np.ndarray:
    if not zone_poly or len(zone_poly) < 3:
        return np.ones((roi_h, roi_w), dtype=bool)
    return _rasterize_polygon(zone_poly, roi_w, roi_h, res, roi_ox, roi_oy)


def _meta_has_geom(meta) -> bool:
    return bool(meta and "resolution" in meta and "origin" in meta)


def _pair_compatible(base_arr, live_arr) -> bool:
    return base_arr is not None and live_arr is not None and base_arr.shape == live_arr.shape


def _load_map_meta(map_pgm: str, live_env_pgm: str, meta: dict):
    if not _meta_has_geom(meta):
        return None
    base_arr, live_arr = load_pgm_gray(map_pgm), load_pgm_gray(live_env_pgm)
    res = float(meta["resolution"])
    if not _pair_compatible(base_arr, live_arr) or res <= 0.0:
        return None
    return base_arr, live_arr, res, float(meta["origin"][0]), float(meta["origin"][1])


def _build_roi_mask_dict(bsub, lsub, keepout_sub, disp_occ, res, wall_clearance_m, edge_clearance_m, leg_clearance_m, d_half_w, chassis_shape="d_shape", pre_split=None):
    from local_replan_helpers import resolve_roi_split
    static_free = bsub >= 230
    live_added = ((bsub >= 230) | ((bsub >= 100) & (bsub < 230))) & (lsub < 100)
    live_cleared = ((bsub < 230) & (lsub >= 230)) | (lsub == 255)
    free = (static_free | live_cleared) & (~live_added)
    solid_obs, small_obs = resolve_roi_split(pre_split, free, static_free, disp_occ, live_cleared, res, _split_solid_and_small_obs)
    free_solid = (~solid_obs) & (~keepout_sub)
    eff_wall = max(float(wall_clearance_m), float(d_half_w) + 0.010)
    safe_walls = _disk_erosion(free_solid, max(1, int(round(eff_wall / res))))
    wall_offset_m = max(d_half_w + 0.005, float(edge_clearance_m or 0.0))
    edge_erode = _disk_erosion if chassis_shape == "round" else _box_erosion
    edge_safe_walls = edge_erode(free_solid, max(1, int(math.floor((wall_offset_m / res) - 0.5))))
    has_small = bool(np.any(small_obs))
    leg_blocked = _disk_dilation(small_obs, max(1.0, max(float(leg_clearance_m), d_half_w + 0.005) / res)) if has_small else np.zeros_like(free, dtype=bool)
    tight_blocked = _disk_dilation(small_obs, max(1.0, (d_half_w + 0.015) / res)) if has_small else np.zeros_like(free, dtype=bool)
    return {
        "free": free, "live_added": live_added, "live_cleared": live_cleared,
        "solid_obs": solid_obs, "small_obs": small_obs, "leg_blocked": leg_blocked,
        "safe_walls": safe_walls, "safe": safe_walls & (~leg_blocked),
        "edge_safe_walls": edge_safe_walls, "edge_safe_tight": edge_safe_walls & (~tight_blocked),
    }


def _roi_kin_fields(kin: dict, d_half_w: float) -> dict:
    from chassis_geom import _opt_float, chassis_front_x_m, chassis_radius_m, chassis_rear_radius_m, normalize_chassis_shape, normalize_wall_sensor
    shape = normalize_chassis_shape(kin)
    return {
        "d_half_w": d_half_w, "d_front_x": chassis_front_x_m(kin), "d_rear_r": chassis_rear_radius_m(kin),
        "chassis_shape": shape, "chassis_radius_m": chassis_radius_m(kin) if shape == "round" else None,
        "corner_r": _opt_float(kin, "corner_r", 0.018, lo=0.0, hi=0.5), "wall_sensor": normalize_wall_sensor(kin),
    }


def build_local_roi_masks(
    map_pgm: str,
    live_env_pgm: str,
    meta: dict,
    roi_pts_xy: list,
    keepout_pgm: str = None,
    display_pgm: str = None,
    zone_poly: list = None,
    pad_m: float = 1.25,
    wall_clearance_m: float = None,
    edge_clearance_m: float = None,
    leg_clearance_m: float = None,
    kin: dict = None,
):
    """Build eroded navigation/edge clearance masks strictly on a cropped ROI around roi_pts_xy."""
    loaded = _load_map_meta(map_pgm, live_env_pgm, meta) if roi_pts_xy else None
    if loaded is None:
        return None
    base_arr, live_arr, res, ox, oy = loaded
    h, w = base_arr.shape
    r0, r1, c0, c1, roi_ox, roi_oy = compute_roi_bounds(roi_pts_xy, h, w, ox, oy, res, pad_m=pad_m)
    if roi_bounds_empty(r0, r1, c0, c1):
        return None
    kin = kin or {}
    from chassis_geom import chassis_half_w_m, normalize_chassis_shape
    from local_replan_helpers import crop_disp_occ, resolve_roi_clearances, split_solid_small_full_cached
    d_half_w = chassis_half_w_m(kin)
    wc, ec, lc = resolve_roi_clearances(d_half_w, wall_clearance_m, edge_clearance_m, leg_clearance_m)
    disp_arr = load_pgm_gray(display_pgm)
    s_full, sm_full = split_solid_small_full_cached(map_pgm, live_env_pgm, display_pgm, base_arr, live_arr, disp_arr, res)
    disp_sub = crop_disp_occ(disp_arr, (h, w), r0, r1, c0, c1)
    masks = _build_roi_mask_dict(base_arr[r0:r1, c0:c1], live_arr[r0:r1, c0:c1], _load_opt_crop(keepout_pgm, (h, w), r0, r1, c0, c1, 230), disp_sub, res, wc, ec, lc, d_half_w, normalize_chassis_shape(kin), pre_split=(s_full[r0:r1, c0:c1], sm_full[r0:r1, c0:c1]))
    roi_h, roi_w = r1 - r0, c1 - c0
    return {
        "h": roi_h, "w": roi_w, "res": res, "ox": roi_ox, "oy": roi_oy,
        "r0": r0, "r1": r1, "c0": c0, "c1": c1,
        **_roi_kin_fields(kin, d_half_w),
        **masks,
        "zone_sub": _compute_zone_sub(zone_poly, roi_w, roi_h, res, roi_ox, roi_oy),
    }


def _wp_free_in_roi(roi: dict, wp: dict, nav_mask: np.ndarray, added_dil: np.ndarray) -> bool:
    lr, lc = w2roi(roi, wp["x"], wp["y"])
    if not (0 <= lr < roi["h"] and 0 <= lc < roi["w"]):
        return False
    return bool(nav_mask[lr, lc]) and not bool(added_dil[lr, lc])


def _find_first_blocked(ring: list, ei: int, roi: dict, nav_mask: np.ndarray, added_dil: np.ndarray):
    hi = min(len(ring), ei + 10)
    return next((k for k in range(ei, hi) if is_drive_blocked(ring[k], roi, nav_mask, added_dil, _wp_free_in_roi)), None)


def _next_wp_free(ring: list, k: int, roi: dict, nav_mask: np.ndarray, added_dil: np.ndarray) -> bool:
    nxt = ring[k + 1] if k < len(ring) - 1 else None
    return nxt is None or nxt.get("action", "drive") != "drive" or _wp_free_in_roi(roi, nxt, nav_mask, added_dil)


def _rejoin_candidate_ok(ring: list, k: int, roi: dict, nav_mask: np.ndarray, added_dil: np.ndarray, allowed: tuple) -> bool:
    wk = ring[k]
    if wk.get("action", "drive") != "drive" or str(wk.get("phase") or allowed[2]) not in allowed:
        return False
    return _wp_free_in_roi(roi, wk, nav_mask, added_dil) and _next_wp_free(ring, k, roi, nav_mask, added_dil)


def _rejoin_in_radius(ring: list, k: int, bx: float, by: float) -> bool:
    return math.hypot(float(ring[k]["x"]) - bx, float(ring[k]["y"]) - by) <= 3.8


def _check_rejoin_at(ring: list, k: int, roi: dict, nav_mask: np.ndarray, added_dil: np.ndarray, allowed: tuple):
    return k if _rejoin_candidate_ok(ring, k, roi, nav_mask, added_dil, allowed) else None


def _pick_rejoin_idx(ring: list, first_blk: int, roi: dict, nav_mask: np.ndarray, added_dil: np.ndarray, phase: str, scan_ahead: int):
    allowed = ("edge", "furniture", phase)
    hi = min(len(ring) - 1, first_blk + scan_ahead)
    bx, by = float(ring[first_blk]["x"]), float(ring[first_blk]["y"])
    k, found = first_blk + 1, None
    while found is None and k <= hi and _rejoin_in_radius(ring, k, bx, by):
        found = _check_rejoin_at(ring, k, roi, nav_mask, added_dil, allowed)
        k += 1
    return found


def _snap_within(nav_mask: np.ndarray, rc: tuple, res: float, max_m: float = 0.25):
    snap = _nearest_true_rc(nav_mask, rc)
    if snap is None or math.hypot(snap[0] - rc[0], snap[1] - rc[1]) * res > max_m:
        return None
    return snap


def _chain_length_ok(chain: list, nav_mask: np.ndarray, res: float, start_xy: tuple, goal_xy: tuple) -> bool:
    pairs = list(zip(chain[:-1], chain[1:]))
    if not all(_line_clear_on_mask(nav_mask, a, b) for a, b in pairs):
        return False
    plen_m = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in pairs) * res
    direct_m = math.hypot(goal_xy[0] - start_xy[0], goal_xy[1] - start_xy[1])
    return plen_m <= max(3.5, 2.8 * direct_m + 1.5)


def _route_local_validated(nav_mask: np.ndarray, start_rc: tuple, goal_rc: tuple, res: float, start_xy: tuple, goal_xy: tuple):
    s_snap = _snap_within(nav_mask, start_rc, res)
    g_snap = _snap_within(nav_mask, goal_rc, res)
    if s_snap is None or g_snap is None:
        return None
    chain = _route_on_mask(nav_mask, s_snap, g_snap)
    return chain if (len(chain) >= 2 and _chain_length_ok(chain, nav_mask, res, start_xy, goal_xy)) else None


def _insert_patch_rotates(drives: list, pts: list, start_xy: tuple, zid: str, zname: str, phase: str) -> list:
    out = []
    dx0, dy0 = pts[0][0] - start_xy[0], pts[0][1] - start_xy[1]
    prev_yaw = math.atan2(dy0, dx0) if math.hypot(dx0, dy0) >= 0.05 else None
    for idx in range(len(drives)):
        prev_yaw = append_rotate_if_needed(out, drives, idx, prev_yaw, start_xy, zid, zname, phase)
    return out


def _pts_to_drives(pts: list, goal_xy: tuple, zid: str, zname: str, phase: str) -> list:
    drives = []
    for i, (wx, wy) in enumerate(pts):
        yaw = drive_yaw_for_step(pts, i, goal_xy, drives)
        drives.append({"x": wx, "y": wy, "yaw": yaw, "zone_id": zid, "zone_name": zname, "phase": phase, "action": "drive"})
    return drives


def _chain_to_patch_wps(chain: list, roi: dict, start_xy: tuple, goal_xy: tuple, zid: str, zname: str, phase: str) -> list:
    pts = trim_chain_pts([roi2w(roi, p[0], p[1]) for p in chain], start_xy, goal_xy)
    if not pts:
        return []
    drives = _subdivide_waypoints_max_step(
        _pts_to_drives(pts, goal_xy, zid, zname, phase), max_step_m=1.0,
        solid_obs=roi["solid_obs"], nav_mask=roi["edge_safe_tight"] & zone_with_door_margin(roi),
        res=roi["res"], ox=roi["ox"], oy=roi["oy"], h=roi["h"], w=roi["w"], d_half_w=roi["d_half_w"], wall_sensor=roi.get("wall_sensor", "right"),
    )
    return _insert_patch_rotates(drives, pts, start_xy, zid, zname, phase)


def _pick_route_mask(roi: dict, s_rc: tuple, g_rc: tuple) -> np.ndarray:
    both_in = rc_in_zone(roi, s_rc) and rc_in_zone(roi, g_rc)
    return roi["edge_safe_tight"] & (roi["zone_sub"] if both_in else zone_with_door_margin(roi))


def _pick_arc_anchor(ring: list, ei: int, first_blk: int, pose_xy: tuple) -> tuple:
    a_idx = first_blk
    while a_idx > ei and ring[a_idx - 1].get("action") in ("rotate", "reverse"):
        a_idx -= 1
    prev_ok = a_idx > ei and ring[a_idx - 1].get("action", "drive") == "drive"
    start_xy = (float(ring[a_idx - 1]["x"]), float(ring[a_idx - 1]["y"])) if prev_ok else (float(pose_xy[0]), float(pose_xy[1]))
    return a_idx, start_xy


def _ring_lookahead_pts(ring: list, ei: int, scan_ahead: int, pose_xy: tuple) -> list:
    look = ring[ei : min(len(ring), ei + scan_ahead + 1)]
    return [(float(pose_xy[0]), float(pose_xy[1]))] + [(float(w["x"]), float(w["y"])) for w in look if "x" in w and "y" in w]


def _ring_len_ok(new_ring: list, ei: int, max_ring_len) -> bool:
    return len(new_ring) > ei and (max_ring_len is None or len(new_ring) <= max_ring_len)


def _build_local_patch_wps(ring: list, ei: int, pose_xy: tuple, roi: dict, added_dil: np.ndarray, first_blk: int, b_idx: int, zid: str, zname: str, phase: str):
    a_idx, start_xy = _pick_arc_anchor(ring, ei, first_blk, pose_xy)
    goal_xy = (float(ring[b_idx]["x"]), float(ring[b_idx]["y"]))
    s_rc, g_rc = w2roi(roi, start_xy[0], start_xy[1]), w2roi(roi, goal_xy[0], goal_xy[1])
    chain = _route_local_validated(_pick_route_mask(roi, s_rc, g_rc), s_rc, g_rc, roi["res"], start_xy, goal_xy)
    if chain is None:
        return None
    return a_idx, _chain_to_patch_wps(chain, roi, start_xy, goal_xy, zid, zname, phase)


def _build_ring_patch_from_roi(ring: list, ei: int, pose_xy: tuple, roi: dict, zid: str, zname: str, phase: str, scan_ahead: int):
    added_dil = _disk_dilation(roi["live_added"], max(1.0, 0.14 / roi["res"]))
    first_blk = _find_first_blocked(ring, ei, roi, roi["edge_safe_tight"], added_dil)
    if first_blk is None:
        return None
    b_idx = _pick_rejoin_idx(ring, first_blk, roi, roi["edge_safe_tight"], added_dil, phase, scan_ahead)
    if b_idx is None:
        return None
    built = _build_local_patch_wps(ring, ei, pose_xy, roi, added_dil, first_blk, b_idx, zid, zname, phase)
    return None if built is None else (built[0], b_idx, built[1])


def patch_edge_ring_local(
    ring: list, ei: int, pose_xy: tuple, zone_poly: list, meta: dict, map_pgm: str, live_env_pgm: str,
    keepout_pgm: str = None, display_pgm: str = None, zid: str = "", zname: str = "", phase: str = "edge",
    kin: dict = None, scan_ahead: int = 35, max_ring_len: int = None,
    wall_clearance_m: float = None, edge_clearance_m: float = None, leg_clearance_m: float = None,
):
    """Patch only the blocked arc [a_idx..b_idx] of an edge or furniture loop inside a local ROI."""
    if not ring_patch_ready(ring, ei): return None
    roi = build_local_roi_masks(map_pgm, live_env_pgm, meta, _ring_lookahead_pts(ring, ei, scan_ahead, pose_xy), keepout_pgm=keepout_pgm, display_pgm=display_pgm, zone_poly=zone_poly, pad_m=1.25, wall_clearance_m=wall_clearance_m, edge_clearance_m=edge_clearance_m, leg_clearance_m=leg_clearance_m, kin=kin)
    if roi is None or not np.any(roi["live_added"]): return None
    res_p = _build_ring_patch_from_roi(ring, ei, pose_xy, roi, zid, zname, phase, scan_ahead)
    return None if res_p is None else format_ring_patch_result(ring, ei, res_p, max_ring_len, _ring_len_ok)


def _zone_diff_counts(map_pgm: str, live_env_pgm: str, zone_poly: list, meta: dict):
    loaded = _load_map_meta(map_pgm, live_env_pgm, meta) if zone_poly else None
    if loaded is None:
        return None
    base_arr, live_arr, res, ox, oy = loaded
    h, w = base_arr.shape
    r0, r1, c0, c1, roi_ox, roi_oy = compute_roi_bounds(zone_poly, h, w, ox, oy, res, pad_m=0.25)
    if r0 >= r1 or c0 >= c1:
        return None
    bsub, lsub = base_arr[r0:r1, c0:c1], live_arr[r0:r1, c0:c1]
    zmask = _compute_zone_sub(zone_poly, c1 - c0, r1 - r0, res, roi_ox, roi_oy)
    added = int(np.count_nonzero((((bsub >= 230) | ((bsub >= 100) & (bsub < 230))) & (lsub < 100)) & zmask))
    cleared = int(np.count_nonzero((((bsub < 230) & (lsub >= 230)) | (lsub == 255)) & zmask))
    return added, cleared, int(np.count_nonzero(zmask)), res


def _segs_from_wps(wps_list: list, default_phase: str, zid: str) -> list:
    out, seq = [], 0
    for wps in wps_list:
        seq = append_wps_segs(out, wps, default_phase, zid, seq)
    return out


def _first_blocked_in_ring(cur: list, min_i: int, roi_all: dict, added_dil: np.ndarray):
    return next((i for i in range(min_i, len(cur)) if is_drive_blocked(cur[i], roi_all, roi_all["edge_safe_tight"], added_dil, _wp_free_in_roi)), None)


def _wp_has_xy(wp: dict) -> bool:
    return "x" in wp and "y" in wp


def _ring_anchor_xy(cur: list, start_ei: int, pose_xy: tuple) -> tuple:
    if start_ei > 0 and _wp_has_xy(cur[start_ei]):
        return float(cur[start_ei]["x"]), float(cur[start_ei]["y"])
    return pose_xy


def _ring_xy_pts(cur: list) -> list:
    return [(float(w["x"]), float(w["y"])) for w in cur if _wp_has_xy(w)]


def _patch_span_step(cur: list, min_i: int, roi_all: dict, added_dil: np.ndarray, patch_fn):
    blk = _first_blocked_in_ring(cur, min_i, roi_all, added_dil)
    if blk is None:
        return True, cur, min_i
    patched = patch_fn(cur, max(min_i, blk - 2))
    if patched is None:
        return True, None, min_i
    nxt_cur, info = patched
    return False, nxt_cur, min(len(nxt_cur), info["a_idx"] + info["patch_len"] + 1)


def _patch_ring_spans(cur: list, roi_all: dict, added_dil: np.ndarray, patch_fn):
    min_i, done, step = 0, False, 0
    while (not done) and step < 4:
        done, cur, min_i = _patch_span_step(cur, min_i, roi_all, added_dil, patch_fn)
        step += 1
    if cur is None:
        return None
    return None if _first_blocked_in_ring(cur, min_i, roi_all, added_dil) is not None else cur


def _patch_one_ring_multi_span(ring: list, pose_xy: tuple, zone_poly, meta, map_pgm, live_env_pgm, keepout_pgm, display_pgm, zid, zname, phase, kin, clrs: tuple = (None, None, None)):
    if not ring: return list(ring)
    cur = list(ring)
    wc, ec, lc = clrs
    roi_all = build_local_roi_masks(map_pgm, live_env_pgm, meta, _ring_xy_pts(cur), keepout_pgm=keepout_pgm, display_pgm=display_pgm, zone_poly=zone_poly, pad_m=0.5, wall_clearance_m=wc, edge_clearance_m=ec, leg_clearance_m=lc, kin=kin)
    if roi_all is None or not np.any(roi_all["live_added"]): return cur
    added_dil = _disk_dilation(roi_all["live_added"], max(1.0, 0.14 / roi_all["res"]))
    patch_fn = lambda c, ei: patch_edge_ring_local(c, ei, _ring_anchor_xy(c, ei, pose_xy), zone_poly, meta, map_pgm, live_env_pgm, keepout_pgm=keepout_pgm, display_pgm=display_pgm, zid=zid, zname=zname, phase=phase, kin=kin, wall_clearance_m=wc, edge_clearance_m=ec, leg_clearance_m=lc)
    return _patch_ring_spans(cur, roi_all, added_dil, patch_fn)


def _append_patched_floop(out: list, fl, args: tuple) -> bool:
    pfl = _patch_one_ring_multi_span(fl, *args)
    if pfl is None:
        return False
    out.append(pfl)
    return True


def _patch_floops_list(floops: list, args: tuple):
    out, items, idx, ok = [], list(floops or []), 0, True
    while ok and idx < len(items):
        ok = _append_patched_floop(out, items[idx], args)
        idx += 1
    return out if ok else None


def _zone_diff_eligible(counts) -> bool:
    if counts is None:
        return False
    n_added, n_cleared, n_zone, res = counts
    return n_added > 0 and n_cleared < area_cells_for_m2(0.06, res, min_cells=12) and (n_added + n_cleared) <= 0.20 * max(1, n_zone)


def _patch_zone_stripes(zp: dict, pose_xy, poly, lane_spacing_m, meta, map_pgm, live_env_pgm, keepout_pgm, display_pgm, zid, zname, kin, clrs: tuple = (None, None, None)):
    stripes = zp.get("stripe_waypoints") or []
    if not stripes: return []
    from local_stripe_replan import patch_stripes_local
    st_res = patch_stripes_local(stripes, 0, pose_xy, poly, float(zp.get("sweep_angle_deg", 0.0)), lane_spacing_m, meta, map_pgm, live_env_pgm, keepout_pgm=keepout_pgm, display_pgm=display_pgm, zid=zid, zname=zname, blocked=True, kin=kin, wall_clearance_m=clrs[0], edge_clearance_m=clrs[1], leg_clearance_m=clrs[2])
    return None if st_res is None else st_res[0]


def _assemble_patched_zp(zp: dict, new_edge, new_floops, new_stripes, zid: str) -> dict:
    new_zp = dict(zp)
    new_zp.update({"edge_waypoints": new_edge, "furniture_edge_waypoints": new_floops, "stripe_waypoints": new_stripes})
    new_zp["_segments"] = _segs_from_wps([new_edge], "edge", zid) + _segs_from_wps(new_floops, "furniture", zid) + _segs_from_wps([new_stripes], "stripe", zid)
    return new_zp


def _zone_patch_eligible(zp: dict, map_pgm: str, live_env_pgm: str, meta: dict) -> bool:
    has_wps = isinstance(zp, dict) and bool(zp.get("edge_waypoints") or zp.get("stripe_waypoints"))
    return has_wps and _zone_diff_eligible(_zone_diff_counts(map_pgm, live_env_pgm, zp.get("polygon") or [], meta))


def _patch_zone_parts(zp: dict, pose_xy, poly, lane_spacing_m, meta, map_pgm, live_env_pgm, keepout_pgm, display_pgm, zid, zname, kin, clrs: tuple = (None, None, None)):
    base_args = (pose_xy, poly, meta, map_pgm, live_env_pgm, keepout_pgm, display_pgm, zid, zname)
    new_edge = _patch_one_ring_multi_span(zp.get("edge_waypoints") or [], *base_args, "edge", kin, clrs)
    if new_edge is None: return None
    new_floops = _patch_floops_list(zp.get("furniture_edge_waypoints"), (*base_args, "furniture", kin, clrs))
    if new_floops is None: return None
    new_stripes = _patch_zone_stripes(zp, pose_xy, poly, lane_spacing_m, meta, map_pgm, live_env_pgm, keepout_pgm, display_pgm, zid, zname, kin, clrs)
    return None if new_stripes is None else (new_edge, new_floops, new_stripes)


def patch_zone_plan_local(
    zp: dict, pose_xy: tuple, meta: dict, map_pgm: str, live_env_pgm: str,
    keepout_pgm: str = None, display_pgm: str = None, lane_spacing_m: float = 0.25, kin: dict = None,
    wall_clearance_m: float = None, edge_clearance_m: float = None, leg_clearance_m: float = None,
):
    """Surgically patch an existing zone plan for localized added obstacles without full plan_coverage."""
    if not _zone_patch_eligible(zp, map_pgm, live_env_pgm, meta): return None
    poly, zid, zname, clrs = zp.get("polygon") or [], zp.get("zone_id", ""), zp.get("zone_name", ""), (wall_clearance_m, edge_clearance_m, leg_clearance_m)
    if not zone_reachable_from_pose(pose_xy, poly, meta, map_pgm, live_env_pgm, keepout_pgm, display_pgm, kin, clrs, build_local_roi_masks): return None
    parts = _patch_zone_parts(zp, pose_xy, poly, lane_spacing_m, meta, map_pgm, live_env_pgm, keepout_pgm, display_pgm, zid, zname, kin, clrs)
    return None if parts is None else _assemble_patched_zp(zp, parts[0], parts[1], parts[2], zid)
