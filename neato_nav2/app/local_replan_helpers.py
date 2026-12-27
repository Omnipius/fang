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
