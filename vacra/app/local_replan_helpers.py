# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat CC<=5 zero-nesting helpers for local_replan."""

import math


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def roi_bounds_empty(r0: int, r1: int, c0: int, c1: int) -> bool:
    return r0 >= r1 or c0 >= c1


def rc_in_zone(roi: dict, rc: tuple) -> bool:
    return 0 <= rc[0] < roi["h"] and 0 <= rc[1] < roi["w"] and bool(roi["zone_sub"][rc[0], rc[1]])


def trim_chain_pts(pts: list, start_xy: tuple, goal_xy: tuple) -> list:
    if len(pts) >= 2 and math.hypot(pts[0][0] - start_xy[0], pts[0][1] - start_xy[1]) < 0.08:
        pts = pts[1:]
    if pts and math.hypot(pts[-1][0] - goal_xy[0], pts[-1][1] - goal_xy[1]) < 0.08:
        pts = pts[:-1]
    return pts


def drive_yaw_for_step(pts: list, i: int, goal_xy: tuple, drives: list) -> float:
    wx, wy = pts[i]
    nx, ny = pts[i + 1] if i + 1 < len(pts) else goal_xy
    if math.hypot(nx - wx, ny - wy) > 1e-4:
        return round(math.atan2(ny - wy, nx - wx), 3)
    return drives[-1]["yaw"] if drives else 0.0


def rotate_needed(prev_yaw, nyaw: float) -> bool:
    return prev_yaw is not None and abs(wrap_angle(nyaw - prev_yaw)) > math.radians(25.0)


def rotate_wp_ref(drives: list, idx: int, start_xy: tuple) -> dict:
    if idx > 0:
        return drives[idx - 1]
    return {"x": round(start_xy[0], 3), "y": round(start_xy[1], 3)}


def append_rotate_if_needed(out: list, drives: list, idx: int, prev_yaw, start_xy: tuple, zid: str, zname: str, phase: str) -> float:
    wp = drives[idx]
    nyaw = float(wp.get("yaw", 0.0))
    if rotate_needed(prev_yaw, nyaw):
        ref = rotate_wp_ref(drives, idx, start_xy)
        out.append({"x": ref["x"], "y": ref["y"], "yaw": round(nyaw, 3), "zone_id": zid, "zone_name": zname, "phase": phase, "action": "rotate"})
    out.append(wp)
    return nyaw


def seg_from_step(out: list, px: float, py: float, wpt: dict, default_phase: str, zid: str, seq: int, wi: int) -> tuple:
    if wpt.get("action") == "rotate":
        return px, py
    nx, ny = float(wpt["x"]), float(wpt["y"])
    if math.hypot(nx - px, ny - py) <= 0.01:
        return px, py
    out.append([[round(px, 3), round(py, 3)], [round(nx, 3), round(ny, 3)], str(wpt.get("phase") or default_phase), zid, seq + wi])
    return nx, ny


def append_wps_segs(out: list, wps: list, default_phase: str, zid: str, seq: int) -> int:
    if not wps:
        return seq
    px, py = float(wps[0]["x"]), float(wps[0]["y"])
    for wi in range(1, len(wps)):
        px, py = seg_from_step(out, px, py, wps[wi], default_phase, zid, seq, wi)
    return seq + len(wps)


def is_drive_blocked(wp: dict, roi: dict, nav_mask, added_dil, free_fn) -> bool:
    return wp.get("action", "drive") == "drive" and not free_fn(roi, wp, nav_mask, added_dil)


def ring_patch_ready(ring: list, ei: int) -> bool:
    return bool(ring) and 0 <= ei < len(ring)


def format_ring_patch_result(ring: list, ei: int, res_p, max_ring_len, len_ok_fn):
    a_idx, b_idx, patch_wps = res_p
    new_ring = list(ring[:a_idx]) + patch_wps + list(ring[b_idx:])
    return (new_ring, {"a_idx": a_idx, "b_idx": b_idx, "patch_len": len(patch_wps)}) if len_ok_fn(new_ring, ei, max_ring_len) else None


def resolve_roi_clearances(d_half_w: float, wall_clearance_m, edge_clearance_m, leg_clearance_m) -> tuple:
    """Scale default ROI clearances from chassis half-width instead of D3 constants."""
    wc = (d_half_w + 0.032) if wall_clearance_m is None else max(float(wall_clearance_m), d_half_w + 0.010)
    ec = (d_half_w + 0.020) if edge_clearance_m is None else max(float(edge_clearance_m), d_half_w + 0.005)
    lc = (d_half_w + 0.025) if leg_clearance_m is None else max(float(leg_clearance_m), d_half_w + 0.005)
    return wc, ec, lc


def _safe_mtime(path: str):
    import os
    try:
        return os.path.getmtime(path) if path else None
    except OSError:
        return None


def _compute_full_split(base_arr, live_arr, disp_arr, res: float) -> tuple:
    import numpy as np
    from planner.live_map_prep import _drop_stale_shifted_legs, _solid_added_live, _split_solid_and_small_obs
    static_free = base_arr >= 230
    live_added = ((base_arr >= 230) | ((base_arr >= 100) & (base_arr < 230))) & (live_arr < 100)
    live_cleared = ((base_arr < 230) & (live_arr >= 230)) | (live_arr == 255)
    free = (static_free | live_cleared) & (~live_added)
    disp_occ = (disp_arr < 100) if (disp_arr is not None and disp_arr.shape == base_arr.shape) else np.zeros_like(free, dtype=bool)
    _, added_small = _solid_added_live(static_free & (live_arr < 100), res=res)
    static_legs = _drop_stale_shifted_legs((static_free & disp_occ) & (~live_cleared), live_arr, added_small, res)
    return _split_solid_and_small_obs(~free, static_legs, res)


def dilate_leg_masks(small_obs, free, leg_clearance_m, d_half_w: float, res: float) -> tuple:
    """Return (leg_blocked, tight_blocked, probe_blocked) dilation masks for small obstacles."""
    import numpy as np
    from planner.grid_routing import _disk_dilation
    if not np.any(small_obs):
        empty = np.zeros_like(free, dtype=bool)
        return empty, empty, empty
    leg_b = _disk_dilation(small_obs, max(1.0, max(float(leg_clearance_m), d_half_w + 0.005) / res))
    tight_b = _disk_dilation(small_obs, max(1.0, (d_half_w + 0.015) / res))
    probe_b = _disk_dilation(small_obs, max(1.0, (d_half_w + 0.008) / res))
    return leg_b, tight_b, probe_b


def split_solid_small_full_cached(map_pgm: str, live_env_pgm: str, display_pgm: str, base_arr, live_arr, disp_arr, res: float) -> tuple:
    """Classify solid walls vs small furniture legs on the full map before ROI cropping."""
    from collections import OrderedDict
    cache = globals().setdefault("_FULL_SPLIT_CACHE", OrderedDict())
    key = (map_pgm, live_env_pgm, display_pgm or "", _safe_mtime(map_pgm), _safe_mtime(live_env_pgm), _safe_mtime(display_pgm), round(float(res), 6), base_arr.shape)
    hit = cache.get(key)
    if hit is not None:
        cache.move_to_end(key)
        return hit
    pair = _compute_full_split(base_arr, live_arr, disp_arr, res)
    cache[key] = pair
    if len(cache) > 4:
        cache.popitem(last=False)
    return pair


def crop_disp_occ(disp_arr, shape: tuple, r0: int, r1: int, c0: int, c1: int):
    import numpy as np
    if disp_arr is not None and disp_arr.shape == shape:
        return disp_arr[r0:r1, c0:c1] < 100
    return np.zeros((r1 - r0, c1 - c0), dtype=bool)


def resolve_roi_split(pre_split, free, static_free, disp_occ, live_cleared, res: float, fallback_fn) -> tuple:
    if pre_split is not None:
        return pre_split
    return fallback_fn(~free, (static_free & disp_occ) & (~live_cleared), res)


def zone_with_door_margin(roi: dict, margin_m: float = 0.25):
    """Return zone_sub dilated by doorway margin so edge patches never route through adjacent rooms."""
    from planner.grid_routing import _disk_dilation
    return _disk_dilation(roi["zone_sub"], max(1.0, float(margin_m) / max(0.01, float(roi["res"]))))


def _min_zone_reach_cells(zmask, res: float) -> int:
    import numpy as np
    from grid_ops import area_cells_for_m2
    return min(max(1, int(np.count_nonzero(zmask)) // 4), area_cells_for_m2(0.15, res, min_cells=12))


def _snap_start_in_roi(roi: dict, pose_xy: tuple, max_snap_m: float = 0.35):
    from planner.grid_routing import _nearest_true_rc
    res = float(roi["res"])
    rc = (int(round((roi["h"] - 1) - (float(pose_xy[1]) - roi["oy"]) / res)), int(round((float(pose_xy[0]) - roi["ox"]) / res)))
    snap = _nearest_true_rc(roi["edge_safe_tight"], rc)
    if snap is None or math.hypot(snap[0] - rc[0], snap[1] - rc[1]) * res > max_snap_m:
        return None
    return snap


def zone_reachable_from_pose(pose_xy: tuple, zone_poly: list, meta: dict, map_pgm: str, live_env_pgm: str, keepout_pgm, display_pgm, kin, clrs: tuple, build_roi_fn) -> bool:
    """Return True when pose_xy can reach meaningful floor inside zone_poly on the live edge mask."""
    import numpy as np
    from planner.grid_routing import _keep_reachable_component
    pts = list(zone_poly) + [(float(pose_xy[0]), float(pose_xy[1]))]
    roi = build_roi_fn(map_pgm, live_env_pgm, meta, pts, keepout_pgm=keepout_pgm, display_pgm=display_pgm, zone_poly=zone_poly, pad_m=0.50, wall_clearance_m=clrs[0], edge_clearance_m=clrs[1], leg_clearance_m=clrs[2], kin=kin)
    if roi is None or not np.any(roi["zone_sub"]):
        return False
    s_snap = _snap_start_in_roi(roi, pose_xy)
    if s_snap is None:
        return False
    reach = _keep_reachable_component(roi["edge_safe_tight"], s_snap)
    return int(np.count_nonzero(reach & roi["zone_sub"])) >= _min_zone_reach_cells(roi["zone_sub"], float(roi["res"]))
