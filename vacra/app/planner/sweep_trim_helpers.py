# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Robot-scaled edge sweep inset and progressive brush-front endpoint trimming."""

import math
import numpy as np

from chassis_geom import brush_geometry

_LAT_FRACS = (-0.85, -0.5, -0.2, 0.0, 0.2, 0.5, 0.85)


def compute_edge_sweep_inset_m(kin: dict, d_half_w: float, lane_spacing_m: float) -> float:
    """Target ~75% robot width (~25% overlap) from perimeter edge, capped by 88% brush width."""
    _bx, bw, _bd = brush_geometry(kin or {})
    robot_w = 2.0 * float(d_half_w)
    floor_m = 0.76 * float(lane_spacing_m)
    target = min(0.75 * robot_w, max(floor_m, 0.88 * float(bw)))
    return max(floor_m, target)


def _in_cov_bounds(cov: np.ndarray, rr: int, cc: int) -> bool:
    return 0 <= rr < cov.shape[0] and 0 <= cc < cov.shape[1]


def _sample_lat_pts(cr: float, cc: float, ur: float, uc: float, br_r: float) -> list:
    return [(int(round(cr + f * br_r * (-uc))), int(round(cc + f * br_r * ur))) for f in _LAT_FRACS]


def _inb_hits(cov: np.ndarray, inb: list) -> int:
    return sum(map(lambda rc: int(cov[rc[0], rc[1]]), inb))


def _brush_line_covered(cov: np.ndarray, cr: float, cc: float, ur: float, uc: float, br_r: float) -> bool:
    inb = list(filter(lambda rc: _in_cov_bounds(cov, rc[0], rc[1]), _sample_lat_pts(cr, cc, ur, uc, br_r)))
    return bool(inb) and _inb_hits(cov, inb) >= 0.92 * len(inb)


def _walk_back_covered(cov: np.ndarray, p0: tuple, ur: float, uc: float, seg_c: float, br_r: float, front_c: float, max_back: int) -> int:
    best_back = 0
    for back in range(1, max_back + 1):
        s = seg_c - back + front_c
        if not _brush_line_covered(cov, p0[0] + s * ur, p0[1] + s * uc, ur, uc, br_r):
            break
        best_back = back
    return best_back


def _trim_single_run_end(run: list, cov: np.ndarray, res: float, br_r: float, front_c: float, overlap_c: int) -> list:
    if len(run) < 2:
        return run
    p0, p1 = run[-2], run[-1]
    dr, dc = p1[0] - p0[0], p1[1] - p0[1]
    seg_c = math.hypot(dr, dc)
    if seg_c <= 0.22 / res:
        return run
    ur, uc = dr / seg_c, dc / seg_c
    max_back = min(int(round(0.32 / res)), int(seg_c - 0.14 / res))
    eff_back = max(0, _walk_back_covered(cov, p0, ur, uc, seg_c, br_r, front_c, max_back) - overlap_c)
    return run if eff_back <= 0 else (list(run[:-1]) + [(p1[0] - eff_back * ur, p1[1] - eff_back * uc)])


def trim_ordered_runs_against_covered(ordered_runs: list, edge_cov: np.ndarray, res: float, kin: dict, stamp_polyline_fn) -> list:
    """Trim sweep run tails back to ~0.03m positive brush overlap with already-covered floor."""
    if not ordered_runs:
        return ordered_runs
    bx, bw, bd = brush_geometry(kin or {})
    r_f = max(0.01, float(res))
    br_r, front_c, overlap_c = (0.5 * float(bw)) / r_f, (float(bx) + 0.5 * float(bd)) / r_f, int(round(0.03 / r_f))
    cov, out = edge_cov.copy(), []
    for run in ordered_runs:
        trimmed = _trim_single_run_end(run, cov, r_f, br_r, front_c, overlap_c)
        out.append(trimmed)
        stamp_polyline_fn(cov, tuple(trimmed), brush_r=br_r)
    return out
