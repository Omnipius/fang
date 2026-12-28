# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat, zero-nesting helpers for live_replan (CC<=5, NEST_PEN=0)."""

import math
import numpy as np


def sample_seg_cleaned(tracker, px: float, py: float, x0: float, y0: float, rad: int, pt_fn) -> tuple:
    steps = max(1, int(math.ceil(math.hypot(x0 - px, y0 - py) / 0.10)))
    cleaned = sum(int(pt_fn(tracker, px + (k / float(steps)) * (x0 - px), py + (k / float(steps)) * (y0 - py), rad)) for k in range(1, steps + 1))
    return cleaned, steps


def uncleaned_drive_idx_ok(tracker, w: dict, rad: int, pt_fn) -> bool:
    return w.get("action", "drive") == "drive" and not pt_fn(tracker, float(w["x"]), float(w["y"]), rad)


def flush_cur_if_any(runs: list, cur: list) -> None:
    if cur:
        runs.append(cur)


def swath_pt_cleaned(tracker, x: float, y: float) -> tuple:
    r, c = tracker._w2rc(x, y)
    if 0 <= r < tracker.h and 0 <= c < tracker.w:
        return int(bool(tracker.grid[r, c])), 1
    return 0, 0


def swath_step_counts(tracker, bx: float, by: float, nx: float, ny: float, offsets: tuple) -> tuple:
    c_tot = t_tot = 0
    for lat in offsets:
        c_v, t_v = swath_pt_cleaned(tracker, bx + lat * nx, by + lat * ny)
        c_tot, t_tot = c_tot + c_v, t_tot + t_v
    return c_tot, t_tot


def step_arc_group(arcs: list, cur: list, wp: dict, is_clean: bool) -> list:
    if not is_clean:
        cur.append(wp)
        return cur
    flush_cur_if_any(arcs, cur)
    return []


def mid_rotate_wp(prev: dict, cur: dict, seg_yaw: float) -> dict:
    return {"x": prev["x"], "y": prev["y"], "yaw": seg_yaw, "zone_id": cur.get("zone_id"), "zone_name": cur.get("zone_name"), "phase": "stripe_turn", "action": "rotate"}


def backfill_yaw(out: list, seg_yaw: float) -> None:
    for w in out:
        w["yaw"] = seg_yaw


def angle_diff_gt(seg_yaw: float, prev_yaw: float, thr_rad: float) -> bool:
    return abs((seg_yaw - prev_yaw + math.pi) % (2.0 * math.pi) - math.pi) > thr_rad


def maybe_add_mid_rotate(out: list, prev: dict, cur: dict, prev_yaw, seg_yaw: float) -> None:
    if prev_yaw is None:
        backfill_yaw(out, seg_yaw)
    elif angle_diff_gt(seg_yaw, prev_yaw, math.radians(20.0)):
        out.append(mid_rotate_wp(prev, cur, seg_yaw))


def stripe_step_track(cur: list, wp: dict, last_drive, last_run_id) -> tuple:
    cur.append(wp)
    nd = wp if wp.get("action") != "rotate" else last_drive
    nr = wp["run_id"] if wp.get("run_id") is not None else last_run_id
    return nd, nr


def append_oriented_run(out: list, oriented: list, cx: float, cy: float) -> tuple:
    if not oriented:
        return cx, cy
    out.extend(oriented)
    return float(oriented[-1]["x"]), float(oriented[-1]["y"])


def diff_masks_present(added: np.ndarray, cleared: np.ndarray) -> bool:
    return bool(np.any(added) or np.any(cleared))
