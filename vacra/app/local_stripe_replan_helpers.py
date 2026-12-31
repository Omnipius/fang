# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat CC<=5 helpers for leg-corridor nav selection and lateral stripe re-centering."""

import math
import numpy as np

from planner.grid_routing import _disk_dilation, _line_clear_on_mask


def _seg_unit_perp(a: dict, b: dict) -> tuple:
    dx, dy = float(b["x"]) - float(a["x"]), float(b["y"]) - float(a["y"])
    ln = math.hypot(dx, dy)
    return (-dy / ln, dx / ln) if ln >= 1e-4 else (0.0, 0.0)


def _sample_seg_with_perp(pts: list, a: dict, b: dict, step_m: float) -> None:
    nx, ny = _seg_unit_perp(a, b)
    x0, y0, x1, y1 = float(a["x"]), float(a["y"]), float(b["x"]), float(b["y"])
    steps = max(1, int(math.ceil(math.hypot(x1 - x0, y1 - y0) / max(1e-3, step_m))))
    pts.extend((x0 + (k / float(steps)) * (x1 - x0), y0 + (k / float(steps)) * (y1 - y0), nx, ny) for k in range(1, steps + 1))


def sample_run_pts_with_perp(drives: list, step_m: float = 0.04) -> list:
    """Sample drive segments returning (wx, wy, nx, ny) with unit segment normals."""
    if not drives:
        return []
    nx0, ny0 = _seg_unit_perp(drives[0], drives[1]) if len(drives) >= 2 else (0.0, 0.0)
    pts = [(float(drives[0]["x"]), float(drives[0]["y"]), nx0, ny0)]
    for a, b in zip(drives[:-1], drives[1:]):
        _sample_seg_with_perp(pts, a, b, step_m)
    return pts


def _rc_free(mask: np.ndarray, lr: int, lc: int) -> bool:
    return 0 <= lr < mask.shape[0] and 0 <= lc < mask.shape[1] and bool(mask[lr, lc])


def _near_small_obs(roi: dict, small_dil, wx: float, wy: float, w2roi_fn) -> bool:
    lr, lc = w2roi_fn(roi, wx, wy)
    return _rc_free(small_dil, lr, lc)


def _in_leg_corridor(roi: dict, safe_leg: np.ndarray, safe_strict: np.ndarray, wx: float, wy: float, w2roi_fn) -> bool:
    lr, lc = w2roi_fn(roi, wx, wy)
    return _rc_free(safe_leg, lr, lc) and not _rc_free(safe_strict, lr, lc)


def _small_obs_dil(roi: dict):
    small = roi.get("small_obs")
    if small is None or not np.any(small):
        return None
    return _disk_dilation(small, max(1.0, 0.30 / max(0.01, float(roi["res"]))))


def _run_uses_leg_corridor(pts: list, roi: dict, safe_leg: np.ndarray, safe_strict: np.ndarray, w2roi_fn) -> bool:
    if any(_in_leg_corridor(roi, safe_leg, safe_strict, wx, wy, w2roi_fn) for wx, wy in pts):
        return True
    small_dil = _small_obs_dil(roi)
    return small_dil is not None and any(_near_small_obs(roi, small_dil, wx, wy, w2roi_fn) for wx, wy in pts)


def select_run_patch_nav(drives: list, roi: dict, sample_pts_fn, w2roi_fn) -> np.ndarray:
    """Use safe_leg for runs traversing chair-leg corridors; keep strict safe elsewhere."""
    safe_strict, safe_leg = roi["safe"], roi.get("safe_leg")
    if safe_leg is None or not drives:
        return safe_strict
    pts = sample_pts_fn(drives, step_m=0.08)
    return safe_leg if _run_uses_leg_corridor(pts, roi, safe_leg, safe_strict, w2roi_fn) else safe_strict


def _nudge_offsets(step_m: float, max_nudge_m: float) -> list:
    steps = max(1, int(math.floor(max_nudge_m / max(1e-3, step_m))))
    return [sign * k * step_m for k in range(1, steps + 1) for sign in (-1.0, 1.0)]


def _cand_clear_from_prev(roi: dict, nav: np.ndarray, cur: list, cx: float, cy: float, w2roi_fn) -> bool:
    cr, cc = w2roi_fn(roi, cx, cy)
    if not _rc_free(nav, cr, cc):
        return False
    return True if not cur else _line_clear_on_mask(nav, w2roi_fn(roi, cur[-1][0], cur[-1][1]), (cr, cc))


def _search_perp_pt(roi: dict, nav: np.ndarray, cur: list, wx: float, wy: float, nx: float, ny: float, w2roi_fn, max_nudge_m: float):
    if abs(nx) < 1e-6 and abs(ny) < 1e-6:
        return None
    for off in _nudge_offsets(float(roi["res"]), max_nudge_m):
        cx, cy = wx + off * nx, wy + off * ny
        if _cand_clear_from_prev(roi, nav, cur, cx, cy, w2roi_fn):
            return (cx, cy)
    return None


def _find_lateral_pt(roi: dict, nav: np.ndarray, cur: list, wx: float, wy: float, nx: float, ny: float, w2roi_fn, max_nudge_m: float):
    if _cand_clear_from_prev(roi, nav, cur, wx, wy, w2roi_fn):
        return (wx, wy)
    return _search_perp_pt(roi, nav, cur, wx, wy, nx, ny, w2roi_fn, max_nudge_m)


def step_recentered_subrun(subs: list, cur: list, roi: dict, nav: np.ndarray, sample: tuple, flush_fn, w2roi_fn, max_nudge_m: float = 0.14) -> list:
    """Append sample (or nearest lateral line-clear point <= max_nudge_m) to cur, else flush."""
    wx, wy, nx, ny = sample
    pt = _find_lateral_pt(roi, nav, cur, wx, wy, nx, ny, w2roi_fn, max_nudge_m)
    if pt is not None:
        cur.append(pt)
        return cur
    if cur:
        flush_fn(subs, cur)
    return []
