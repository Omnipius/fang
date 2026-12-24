# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure geometry and mask helpers for map_polish."""

import math

import numpy as np


def shape_matches(arr, shape: tuple) -> bool:
    return arr is not None and getattr(arr, "shape", None) == shape


def strip_thin_keep(cand: np.ndarray, thin_keep) -> None:
    if shape_matches(thin_keep, cand.shape):
        cand &= ~np.asarray(thin_keep, dtype=bool)


def outer_wall_mask(nav_free: np.ndarray, island_mask, cand: np.ndarray) -> np.ndarray:
    if shape_matches(island_mask, cand.shape):
        cand &= ~island_mask
        return (~nav_free) & (~island_mask)
    return ~nav_free


def finite_grid_tuple(res: float, ox: float, oy: float):
    if math.isfinite(res) and res > 0 and math.isfinite(ox) and math.isfinite(oy):
        return (res, ox, oy)
    return None


def world_cell_blocked(nav_arr, wx: float, wy: float, grid: tuple) -> bool:
    res, ox, oy = grid
    h, w = nav_arr.shape
    rr = (h - 1) - int(round((wy - oy) / res))
    cc = int(round((wx - ox) / res))
    return 0 <= rr < h and 0 <= cc < w and nav_arr[rr, cc] != 254


def resolve_close_occ_view(close_occ, raw_shape: tuple, horiz: bool):
    masked = close_occ if shape_matches(close_occ, raw_shape) else None
    if masked is None:
        return None
    return masked.T if horiz else masked


def resolve_dock_context(meta: dict, shape: tuple, dock_pose, resolve_pose_fn, axis_fn):
    pose = resolve_pose_fn(meta, dock_pose)
    return axis_fn(meta, shape, pose) if pose is not None else None


def find_rear_wall_m(nav_arr, pose: tuple, grid: tuple):
    ca, sa = math.cos(pose[2]), math.sin(pose[2])
    for k in range(32):
        step_m = 0.14 + 0.01 * k
        if world_cell_blocked(nav_arr, pose[0] - step_m * ca, pose[1] - step_m * sa, grid):
            return step_m
    return None
