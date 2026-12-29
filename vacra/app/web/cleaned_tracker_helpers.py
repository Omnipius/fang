# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat zero-nesting helpers for web.cleaned_tracker (CC<=5, NEST_PEN=0)."""

import math
import numpy as np


def paint_cell_if_new(grid: np.ndarray, r: int, c: int, h: int, w: int) -> bool:
    if 0 <= r < h and 0 <= c < w and not grid[r, c]:
        grid[r, c] = True
        return True
    return False


def tail_step_paint(tracker, grid: np.ndarray, j: int) -> bool:
    if tracker.actual_path[j][2] != 1:
        return False
    th_j, px_j, py_j = tracker._meta_yaw(j, 0.0), tracker.actual_path[j][0], tracker.actual_path[j][1]
    if j > 0 and tracker.actual_path[j - 1][2] == 1:
        return tracker._paint_brush_segment(grid, tracker.actual_path[j - 1][0], tracker.actual_path[j - 1][1], tracker._meta_yaw(j - 1, th_j), px_j, py_j, th_j)
    return tracker._paint_brush_at(grid, px_j, py_j, th_j)


def tail_warp_u(arc_s: float, s0_arc: float, total_s: float, j: int, i0: int, n: int) -> float:
    raw = ((arc_s - s0_arc) / total_s) if total_s > 1e-4 else ((j - i0) / float(n - i0))
    return max(0.0, min(1.0, raw))


def regular_pt_due(step_d: float, lc: int, c_flag: int, cleaning: bool, dyaw: float) -> bool:
    return step_d >= 0.05 or lc != c_flag or (cleaning and abs(dyaw) >= 0.25)


def pose_within_jump(prev, px_f: float, py_f: float) -> bool:
    return prev is not None and math.hypot(px_f - prev[0], py_f - prev[1]) <= 0.80


def unpack_tf_tuple(tf_map_odom):
    if tf_map_odom and len(tf_map_odom) >= 3:
        return tuple(float(v) for v in tf_map_odom[:3])
    return None


def unpack_odom_xy(odom) -> tuple:
    if odom and len(odom) >= 2:
        return float(odom[0]), float(odom[1])
    return None, None


def init_brush_offsets(
    res: float,
    brush_offset_x_m: float = 0.105,
    brush_width_m: float = 0.280,
    brush_depth_m: float = 0.105,
) -> tuple:
    sp = min(0.04, max(0.015, res * 0.85))
    x0, x1 = brush_offset_x_m - 0.5 * brush_depth_m, brush_offset_x_m + 0.5 * brush_depth_m
    hw = 0.5 * brush_width_m
    nx = max(2, int(round(brush_depth_m / sp)) + 1)
    ny = max(2, int(round(brush_width_m / sp)) + 1)
    xs_s = [x0 + i * (x1 - x0) / float(nx - 1) for i in range(nx)]
    ys_s = [-hw + j * brush_width_m / float(ny - 1) for j in range(ny)]
    return sp, [(lx, ly) for lx in xs_s for ly in ys_s]


def disk_offsets_for_half_w(half_w: float) -> list:
    vals = (-half_w, -0.5 * half_w, 0.0, 0.5 * half_w, half_w)
    r2_lim = half_w * half_w + 1e-6
    return list(filter(lambda p: p[0] * p[0] + p[1] * p[1] <= r2_lim, ((ox, oy) for ox in vals for oy in vals)))


def seg_sample_tally(tracker, wx: float, wy: float) -> tuple:
    r, c = tracker._w2rc(wx, wy)
    if 0 <= r < tracker.h and 0 <= c < tracker.w:
        return 1, int(bool(tracker.grid[r, c]))
    return 0, 0


def add_brush_cells_at(tracker, cells: set, x: float, y: float, ct: float, st: float) -> None:
    for lx, ly in tracker._stamp_offsets:
        r, c = tracker._w2rc(x + lx * ct - ly * st, y + lx * st + ly * ct)
        if 0 <= r < tracker.h and 0 <= c < tracker.w:
            cells.add((r, c))


def sweep_brush_cells(tracker, x0: float, y0: float, x1: float, y1: float, th: float) -> set:
    steps = max(1, int(math.ceil(math.hypot(x1 - x0, y1 - y0) / max(0.03, tracker._stamp_step))))
    ct, st, cells = math.cos(th), math.sin(th), set()
    for k in range(steps + 1):
        t = k / float(steps)
        add_brush_cells_at(tracker, cells, x0 + t * (x1 - x0), y0 + t * (y1 - y0), ct, st)
    return cells
