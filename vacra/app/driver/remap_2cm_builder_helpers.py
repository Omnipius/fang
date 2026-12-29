# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat CC<=5 zero-nesting helpers for Remap2cmBuilder."""

import math

import numpy as np

GRID_ATTR_NAMES = (
    "log_odds", "obs_mask", "close_hits", "barrier_contra",
    "visited_mask", "ir_recessed_hits", "ir_passthrough_hits", "ir_closer_hits",
)


def expand_single_grid(builder, name: str, new_h: int, new_w: int, r_sl: slice, c_sl: slice) -> None:
    old = getattr(builder, name)
    if old is None:
        return
    new = np.zeros((new_h, new_w), dtype=old.dtype)
    new[r_sl, c_sl] = old
    setattr(builder, name, new)


def needed_pad(cond: bool, step_px: int) -> int:
    return step_px if cond else 0


def any_pad(pads: tuple) -> bool:
    return bool(pads[0] or pads[1] or pads[2] or pads[3])


def eval_yaw_delta(builder, rx: float, ry: float, ty: float, px: np.ndarray, py: np.ndarray, dx: float, dy: float, is_zero_yaw: bool) -> tuple:
    sc = builder._score_pose_2cm(rx + dx, ry + dy, px, py)
    is_origin = is_zero_yaw and abs(dx) < 1e-9 and abs(dy) < 1e-9
    return sc, (rx + dx, ry + dy, ty), is_origin


def apply_close_hits(builder, hr_i: np.ndarray, hc_i: np.ndarray, rs_i: np.ndarray) -> None:
    close_sel = rs_i <= 1.50
    if not np.any(close_sel):
        return
    flat_c = np.unique(hr_i[close_sel] * builder.w + hc_i[close_sel])
    c_r, c_c = flat_c // builder.w, flat_c % builder.w
    np.add.at(builder.close_hits, (c_r, c_c), 1)
    if builder.barrier_contra is not None:
        builder.barrier_contra[c_r, c_c] = 0


def is_ir_recessed(ir_gap_mm: float, lds_mm: float) -> bool:
    return 0.0 <= lds_mm < 150.0 and ir_gap_mm > (lds_mm + 25.0)


def is_ir_closer(ir_gap_mm: float, lds_mm: float) -> bool:
    return 0.0 <= ir_gap_mm < 150.0 and 0.0 <= lds_mm and ir_gap_mm < (lds_mm - 25.0)


def ir_sample_valid(ir_mm: float) -> bool:
    return math.isfinite(ir_mm) and 0.0 < ir_mm < 250.0


def barrier_contra_release(builder, raw_bar: np.ndarray, fr_c: np.ndarray, fc_c: np.ndarray) -> np.ndarray:
    br, bc = fr_c[raw_bar], fc_c[raw_bar]
    flat = np.unique(br * builder.w + bc)
    ur, uc = flat // builder.w, flat % builder.w
    builder.barrier_contra[ur, uc] = np.minimum(255, builder.barrier_contra[ur, uc].astype(np.int32) + 1).astype(np.uint8)
    released = builder.barrier_contra[ur, uc] >= 6
    if np.any(released) and builder.ir_passthrough_hits is not None:
        builder.ir_passthrough_hits[ur[released], uc[released]] = 0
    return raw_bar & (builder.barrier_contra[fr_c, fc_c] < 6)


def carve_deskewed_pts(builder, px: float, py: float, ca: float, sa: float, tx: float, ty: float, lx_r: np.ndarray, ly_r: np.ndarray, min_range: float = 0.16) -> None:
    r_lo = max(0.05, float(min_range))
    wx = px + ca * lx_r - sa * ly_r
    wy = py + sa * lx_r + ca * ly_r
    dx_w, dy_w = wx - tx, wy - ty
    rs_eff = np.hypot(dx_w, dy_w).astype(np.float32)
    good = rs_eff >= r_lo
    if not np.any(good):
        return
    rs_g = rs_eff[good]
    cs_g, ss_g = (dx_w[good] / rs_g).astype(np.float32), (dy_w[good] / rs_g).astype(np.float32)
    builder._carve_rays(tx, ty, np.maximum(r_lo, rs_g - 0.03), cs_g, ss_g, min_range=r_lo)
    builder._apply_hits(tx, ty, rs_g, cs_g, ss_g)


def tilt_arrays_provided(tilt_dropped, clear_reach) -> bool:
    return tilt_dropped is not None and clear_reach is not None and len(tilt_dropped) >= 360 and len(clear_reach) >= 360


def cached_meta_matches(builder):
    cached = getattr(builder, "_cached_live_meta", None)
    return cached[1] if (cached is not None and cached[0] == builder.scan_count) else None
