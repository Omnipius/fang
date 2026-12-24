# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Auto-cardinal alignment for zero-prior-map occupancy grids and multi-sensor aux layers."""

import math

import numpy as np

from driver.geom_utils import wrap_angle


def _box_smooth_3x3(arr: np.ndarray) -> np.ndarray:
    p = np.pad(arr.astype(np.float32), 1, mode="edge")
    return (
        p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
        + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
        + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
    ) / 9.0


def _extract_wall_occ(raw_arr, resolution: float):
    if raw_arr is None or raw_arr.ndim != 2 or min(raw_arr.shape) < 8:
        return None
    occ = (raw_arr < 100).astype(np.float32)
    min_cells = max(16, int(round(0.30 / max(0.01, float(resolution)))))
    return occ if int(np.count_nonzero(occ)) >= min_cells else None


def _wall_grad_sel(occ: np.ndarray):
    sm = _box_smooth_3x3(_box_smooth_3x3(_box_smooth_3x3(occ)))
    gx, gy = np.zeros_like(sm), np.zeros_like(sm)
    gx[:, 1:-1] = 0.5 * (sm[:, 2:] - sm[:, :-2])
    gy[1:-1, :] = 0.5 * (sm[2:, :] - sm[:-2, :])
    sel = np.hypot(gx, gy) >= 0.08
    return (gx, gy, sel, np.hypot(gx, gy)) if int(np.count_nonzero(sel)) >= 16 else None


def estimate_dominant_wall_angle(raw_arr: np.ndarray, resolution: float = 0.02) -> tuple:
    """Estimate dominant wall orientation in [-pi/4, pi/4) using 4-fold circular gradient resultant."""
    occ = _extract_wall_occ(raw_arr, resolution)
    if occ is None:
        return 0.0, 0.0
    grad = _wall_grad_sel(occ)
    if grad is None:
        return 0.0, 0.0
    gx, gy, sel, mag = grad
    w = mag[sel].astype(np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-9:
        return 0.0, 0.0
    # Image row increases downward, so negate gy for world CCW orientation; 4-fold is invariant to 90-deg shifts.
    theta = np.arctan2(-gy[sel], gx[sel]).astype(np.float64)
    re = float(np.sum(w * np.cos(4.0 * theta))) / w_sum
    im = float(np.sum(w * np.sin(4.0 * theta))) / w_sum
    return float(0.25 * math.atan2(im, re)), float(math.hypot(re, im))


def _rotated_grid_geometry(h: int, w: int, angle_rad: float) -> tuple:
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    w_new = max(1, int(math.ceil(abs(w * ca) + abs(h * sa))))
    h_new = max(1, int(math.ceil(abs(w * sa) + abs(h * ca))))
    return h_new, w_new, ca, sa


def rotate_grid_nearest(arr: np.ndarray, angle_rad: float, fill_val) -> tuple:
    """Rotate 2D array CCW around its center via nearest-neighbor inverse mapping without clipping."""
    h, w = arr.shape
    h_new, w_new, ca, sa = _rotated_grid_geometry(h, w, float(angle_rad))
    cx_old, cy_old = 0.5 * (w - 1), 0.5 * (h - 1)
    cx_new, cy_new = 0.5 * (w_new - 1), 0.5 * (h_new - 1)
    yy, xx = np.ogrid[:h_new, :w_new]
    # Row y increases downward in image coordinates, so CCW world rotation maps (dx, -dy).
    dx_n = xx.astype(np.float32) - cx_new
    dy_n = cy_new - yy.astype(np.float32)
    src_x = np.rint(cx_old + ca * dx_n + sa * dy_n).astype(np.int32)
    src_y = np.rint(cy_old - (-sa * dx_n + ca * dy_n)).astype(np.int32)
    inb = (src_x >= 0) & (src_x < w) & (src_y >= 0) & (src_y < h)
    out = np.full((h_new, w_new), fill_val, dtype=arr.dtype)
    out[inb] = arr[src_y[inb], src_x[inb]]
    return out, (cx_old, cy_old), (cx_new, cy_new)


def _rotate_world_pt(wx: float, wy: float, cw_x: float, cw_y: float, angle_rad: float) -> tuple:
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    dx, dy = float(wx) - cw_x, float(wy) - cw_y
    return cw_x + ca * dx - sa * dy, cw_y + sa * dx + ca * dy


def _rotate_aux_if_match(out: dict, k: str, v, src_shape: tuple, rot_rad: float):
    if v is None or getattr(v, "shape", None) != src_shape:
        return
    fill = False if v.dtype == np.bool_ else 0
    out[k], _, _ = rotate_grid_nearest(np.asarray(v), rot_rad, fill)


def _rotate_aux_layers(aux_layers: dict, src_shape: tuple, rot_rad: float) -> dict:
    if not aux_layers:
        return None
    out = {}
    for k, v in aux_layers.items():
        _rotate_aux_if_match(out, k, v, src_shape, rot_rad)
    return out or None


def align_raw_map_cardinal(
    raw_arr: np.ndarray,
    res: float,
    ox: float,
    oy: float,
    aux_layers: dict = None,
    dock_pose: tuple = (0.0, 0.0, 0.0),
    min_angle_deg: float = 1.2,
    min_conf: float = 0.25,
) -> dict:
    """Rotate raw occupancy grid and aux layers so dominant walls align cleanly to H/V axes."""
    h, w = raw_arr.shape
    ang, conf = estimate_dominant_wall_angle(raw_arr, resolution=res)
    deg = math.degrees(ang)
    if abs(deg) < float(min_angle_deg) or conf < float(min_conf):
        return {
            "raw": raw_arr, "aux_layers": aux_layers,
            "ox": float(ox), "oy": float(oy), "w": int(w), "h": int(h),
            "angle_deg": 0.0, "confidence": round(conf, 3), "rotated": False,
            "dock_pose": tuple(float(v) for v in dock_pose),
        }
    rot_rad = -ang
    rot_raw, (cx_old, cy_old), (cx_new, cy_new) = rotate_grid_nearest(raw_arr, rot_rad, np.uint8(205))
    rot_aux = _rotate_aux_layers(aux_layers, raw_arr.shape, rot_rad)
    # World coordinates of the rotation center remain fixed in world space.
    cw_x = float(ox) + cx_old * float(res)
    cw_y = float(oy) + (h - 1 - cy_old) * float(res)
    h_new, w_new = rot_raw.shape
    ox_new = cw_x - cx_new * float(res)
    oy_new = cw_y - (h_new - 1 - cy_new) * float(res)
    dx_n, dy_n = _rotate_world_pt(dock_pose[0], dock_pose[1], cw_x, cw_y, rot_rad)
    # Anchor the dock world XY at dock_pose[:2] (default (0, 0)) so Nav2's dock frame stays fixed.
    ox_new = round(ox_new + (float(dock_pose[0]) - dx_n), 4)
    oy_new = round(oy_new + (float(dock_pose[1]) - dy_n), 4)
    dth_n = wrap_angle(float(dock_pose[2]) + rot_rad)
    return {
        "raw": rot_raw, "aux_layers": rot_aux,
        "ox": ox_new, "oy": oy_new, "w": int(w_new), "h": int(h_new),
        "angle_deg": round(math.degrees(rot_rad), 2), "confidence": round(conf, 3),
        "rotated": True, "dock_pose": (round(float(dock_pose[0]), 4), round(float(dock_pose[1]), 4), round(dth_n, 4)),
    }
