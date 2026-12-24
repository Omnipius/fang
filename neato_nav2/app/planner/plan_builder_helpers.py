# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat zero-nesting helpers for planner.plan_builder (CC<=5, NEST_PEN=0)."""

import math
import os
import numpy as np
from PIL import Image


def world_wp_yaw(pts_list: list, idx: int, out_wps: list, wx: float, wy: float, h: int, res: float, ox: float, oy: float) -> float:
    if idx + 1 < len(pts_list):
        nrr, ncc = pts_list[idx + 1][0], pts_list[idx + 1][1]
        return round(math.atan2(oy + (h - 1 - nrr) * res - wy, ox + ncc * res - wx), 3)
    return out_wps[-1]["yaw"] if out_wps else 0.0


def build_world_wp(pts_list: list, idx: int, out_wps: list, h: int, res: float, ox: float, oy: float) -> dict:
    item = pts_list[idx]
    rr, cc, zid, zname, phase = item[:5]
    wx, wy = round(ox + cc * res, 3), round(oy + (h - 1 - rr) * res, 3)
    yaw = world_wp_yaw(pts_list, idx, out_wps, wx, wy, h, res, ox, oy)
    wp = {"x": wx, "y": wy, "yaw": yaw, "zone_id": zid, "zone_name": zname, "phase": phase}
    if len(item) >= 6 and item[5] is not None:
        wp["run_id"] = item[5]
    return wp


def record_seg_if_long(state: dict, p1, p2, phase: str, zid: str, wp_seq: int, ctx: dict) -> None:
    h, res, ox, oy = ctx["h"], ctx["res"], ctx["ox"], ctx["oy"]
    x1, y1 = round(ox + p1[1] * res, 3), round(oy + (h - 1 - p1[0]) * res, 3)
    x2, y2 = round(ox + p2[1] * res, 3), round(oy + (h - 1 - p2[0]) * res, 3)
    seg_len = math.hypot(x2 - x1, y2 - y1)
    if seg_len <= 0.01:
        return
    state["segments"].append([[x1, y1], [x2, y2], phase, zid, wp_seq])
    state["est_len"] += seg_len
    if phase.startswith("transit"):
        state["transit_len"] += seg_len


def emit_kin_step(state: dict, prev_xy: tuple, wpt: dict, phase_prefix: str, seq_i: int, zid: str, ctx: dict, map_fn) -> tuple:
    h, res, ox, oy = ctx["h"], ctx["res"], ctx["ox"], ctx["oy"]
    nx, ny = float(wpt["x"]), float(wpt["y"])
    seg_l = math.hypot(nx - prev_xy[0], ny - prev_xy[1])
    if seg_l <= 0.01:
        return prev_xy
    ph = map_fn(str(wpt.get("phase") or "edge"), phase_prefix)
    state["segments"].append([[round(prev_xy[0], 3), round(prev_xy[1], 3)], [round(nx, 3), round(ny, 3)], ph, zid, seq_i])
    state["est_len"] += seg_l
    state["prev_rc"] = ((h - 1) - (ny - oy) / res, (nx - ox) / res)
    return (nx, ny)


def stripe_step_emit(state: dict, wpt: dict, wi: int, safe_m, zid: str, ctx: dict, phase_fn, emit_fn) -> None:
    if wpt.get("action") == "rotate":
        return
    h, res, ox, oy, lane_step = ctx["h"], ctx["res"], ctx["ox"], ctx["oy"], ctx["lane_step"]
    w_rc = ((h - 1) - (float(wpt["y"]) - oy) / res, (float(wpt["x"]) - ox) / res)
    if math.hypot(w_rc[0] - state["prev_rc"][0], w_rc[1] - state["prev_rc"][1]) <= 0.25:
        state["prev_rc"] = w_rc
        return
    emit_fn(state, state["prev_rc"], w_rc, safe_m, phase_fn(wpt, state["prev_rc"], w_rc, safe_m, res, lane_step), zid, wi, ctx)


def _snap_rc_or_keep(rr: float, cc: float, edge_safe, nearest_fn) -> tuple:
    snap = nearest_fn(edge_safe, (rr, cc))
    return (float(snap[0]), float(snap[1])) if snap is not None else (float(rr), float(cc))


def snap_one_floop_pt(rr: float, cc: float, z: dict, h: int, w: int, edge_safe, leg_blocked, nearest_fn) -> tuple:
    if leg_blocked[min(h - 1, max(0, int(round(rr)))), min(w - 1, max(0, int(round(cc))))]:
        rr, cc = _snap_rc_or_keep(rr, cc, edge_safe, nearest_fn)
    return (float(rr), float(cc), z["id"], z["name"], "edge")


def stamp_polyline_pts(covered: np.ndarray, pts: list, br: float, stamp_fn) -> None:
    for a_pt, b_pt in zip(pts[:-1], pts[1:]):
        stamp_fn(covered, a_pt, b_pt, brush_r=br)


def stamp_loop_pts(covered: np.ndarray, loop: list, br: float, stamp_fn) -> None:
    for i in range(len(loop) - 1):
        stamp_fn(covered, (loop[i][0], loop[i][1]), (loop[i + 1][0], loop[i + 1][1]), brush_r=br)


def append_stripe_run_pts(out: list, run: list, ri: int, prev_end, z: dict, safe_m, jump_lim: float, line_clear_fn):
    a_pt, b_pt = run[0], run[-1]
    need_tr = prev_end is not None and (math.hypot(a_pt[0] - prev_end[0], a_pt[1] - prev_end[1]) > jump_lim or not line_clear_fn(safe_m, prev_end, a_pt))
    out.append((a_pt[0], a_pt[1], z["id"], z["name"], "transit_stripe" if need_tr else "stripe", ri))
    out.extend((mid_pt[0], mid_pt[1], z["id"], z["name"], "stripe", ri) for mid_pt in run[1:])
    return b_pt


def load_pgm_mask(path: str, ref_shape: tuple, pred_fn) -> np.ndarray:
    if not path or not os.path.exists(path):
        return np.zeros(ref_shape, dtype=bool)
    with Image.open(path) as im:
        arr = np.array(im.convert("L"))
    return pred_fn(arr) if arr.shape == ref_shape else np.zeros(ref_shape, dtype=bool)


def empty_stripe_choice() -> dict:
    return {"runs": [], "block_variants": [], "angle_deg": 0.0, "num_runs": 0, "u_turns": 0, "subzone_count": 0}


def loop_ref_xy(fl: list, ox: float, oy: float, h: int, res: float):
    if not fl:
        return None
    return (ox + fl[0][1] * res, oy + (h - 1 - fl[0][0]) * res)


def zone_mask_roi(z_mask: np.ndarray, h: int, w: int, pad: int):
    zr, zc = np.nonzero(z_mask)
    if not len(zr):
        return None
    return (max(0, int(zr.min()) - pad), min(h - 1, int(zr.max()) + pad), max(0, int(zc.min()) - pad), min(w - 1, int(zc.max()) + pad))


def update_edge_entry_xy(edge_entry, edge_world: list):
    if edge_entry is not None and edge_world:
        return {**edge_entry, "x": edge_world[0]["x"], "y": edge_world[0]["y"], "yaw": edge_world[0]["yaw"]}
    return edge_entry


def is_long_extra_loop(sec: list, res: float, perim_fn) -> bool:
    return len(sec) >= 4 and perim_fn(sec, res) >= 0.8


def resolve_edge_stripe_mask(ec_stripe: np.ndarray, fallback_mask: np.ndarray) -> np.ndarray:
    return ec_stripe if np.any(ec_stripe) else fallback_mask


def resolve_stripe_cleanable(ec_stripe: np.ndarray, cleanable: np.ndarray, perimeter_pass: bool, inset: int, erode_fn) -> np.ndarray:
    if perimeter_pass and np.any(ec_stripe):
        return erode_fn(ec_stripe, inset) & cleanable
    return cleanable
