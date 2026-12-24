# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure helpers for map cleaning, furniture recognition, wall features, and layers."""

import itertools
import math
import numpy as np


def _morph_cross_step(out: np.ndarray, cval: bool, dilate_op: bool) -> np.ndarray:
    p = np.pad(out, 1, mode="constant", constant_values=cval)
    nb = (out, p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:])
    return np.logical_or.reduce(nb) if dilate_op else np.logical_and.reduce(nb)


def morph_cross_np(mask: np.ndarray, r: int, cval: bool, dilate_op: bool) -> np.ndarray:
    out = mask.copy()
    for _ in range(r):
        out = _morph_cross_step(out, cval, dilate_op)
    return out


def morph_disk_np(mask: np.ndarray, r: int, cval: bool, dilate_op: bool) -> np.ndarray:
    h, w = mask.shape[0], mask.shape[1]
    padded, r2 = np.pad(mask, r, mode="constant", constant_values=cval), r * r
    sls = [
        padded[r + dy : r + dy + h, r + dx : r + dx + w]
        for dy in range(-r, r + 1)
        for dx in range(-r, r + 1)
        if dx * dx + dy * dy <= r2
    ]
    return np.logical_or.reduce(sls) if dilate_op else np.logical_and.reduce(sls)


def wedge_lens_ok(l1: float, l2: float, resolution: float) -> bool:
    if l1 * resolution < 0.35 or l2 * resolution < 0.35:
        return False
    return max(l1, l2) * resolution <= 1.35


def border_coords(h: int, w: int) -> list:
    top_bot = [(y, x) for y in (0, h - 1) for x in range(w)]
    sides = [(y, x) for y in range(1, h - 1) for x in (0, w - 1)]
    return top_bot + sides


def quad_side_lengths(pts: list, res: float) -> list:
    return [math.hypot(pts[(k + 1) % 4]["y"] - pts[k]["y"], pts[(k + 1) % 4]["x"] - pts[k]["x"]) * res for k in range(4)]


def quad_diag_err(pts: list, res: float):
    d0 = math.hypot(pts[2]["y"] - pts[0]["y"], pts[2]["x"] - pts[0]["x"]) * res
    d1 = math.hypot(pts[3]["y"] - pts[1]["y"], pts[3]["x"] - pts[1]["x"]) * res
    hi = max(d0, d1)
    if abs(d0 - d1) > max(0.06, 0.09 * hi):
        return None
    return abs(d0 - d1) / hi


def _opp_err_bad(e02: float, e13: float, sides: list) -> bool:
    return max(e02, e13) > 0.14 and max(abs(sides[0] - sides[2]), abs(sides[1] - sides[3])) > 0.06


def quad_opp_err(sides: list):
    lo, hi = min(sides), max(sides)
    if lo < 0.22 or hi > 1.55 or hi / lo > 3.0:
        return None
    e02 = abs(sides[0] - sides[2]) / max(sides[0], sides[2])
    e13 = abs(sides[1] - sides[3]) / max(sides[1], sides[3])
    return None if _opp_err_bad(e02, e13, sides) else (e02 + e13)


def tripod_sides(a: dict, b: dict, c: dict, res: float) -> tuple:
    s1 = math.hypot(a["y"] - b["y"], a["x"] - b["x"]) * res
    s2 = math.hypot(b["y"] - c["y"], b["x"] - c["x"]) * res
    s3 = math.hypot(c["y"] - a["y"], c["x"] - a["x"]) * res
    return s1, s2, s3


def tripod_ratio_ok(lo: float, hi: float) -> bool:
    return lo >= 0.22 and hi <= 0.85 and (hi / lo) <= 1.25


def tripod_score(lo: float, hi: float, s1: float, s2: float, s3: float, pts: tuple) -> float:
    n_weak = sum(1 for p in pts if p["n"] == 1)
    return (hi / lo - 1.0) * 20.0 + 3.5 * n_weak + 1.5 * ((s1 + s2 + s3) / 3.0)


def _append_face_hit(out: list, close_v, r: int, bc: int, wdir: int, d: int, w: int) -> None:
    c = bc + wdir * d
    if 0 <= c < w and close_v[r, c]:
        out.append(c)


def bumpout_face_hits(close_v, s0: int, s1: int, br: int, bc: int, wdir: int) -> list:
    w, out = close_v.shape[1], []
    for r, d in itertools.product(range(max(s0, br - 2), min(s1, br + 2) + 1), range(0, 4)):
        _append_face_hit(out, close_v, r, bc, wdir, d, w)
    return out


def _col_in_ext(ext_v, r: int, c: int, w_v: int) -> bool:
    return (0 <= c < w_v) and bool(ext_v[r, c])


def is_overhang_cell_isolated(ext_v, s0: int, s1: int, r: int, c: int, h_v: int, w_v: int) -> bool:
    if not _col_in_ext(ext_v, r, c, w_v):
        return False
    cont_lo = s0 > 0 and bool(ext_v[s0 - 1, c])
    cont_hi = s1 + 1 < h_v and bool(ext_v[s1 + 1, c])
    return not (cont_lo or cont_hi)


def should_decay_overhang(f: dict, clear_pts: list, touched_ids: set) -> bool:
    if f.get("kind") != "bumper_overhang" or f.get("id") in touched_ids:
        return False
    fx, fy = float(f["x"]), float(f["y"])
    return any(math.hypot(float(cx) - fx, float(cy) - fy) < 0.09 for cx, cy in clear_pts)


def apply_aux_ir_grid(ir_arr: np.ndarray, grid, val: int) -> None:
    if grid is not None and grid.shape == ir_arr.shape:
        ir_arr[grid >= 2] = val


def _cell_unvisited(mask: np.ndarray, vis: np.ndarray, ny: int, nx: int, h: int, w: int) -> bool:
    return 0 <= ny < h and 0 <= nx < w and bool(mask[ny, nx]) and not bool(vis[ny, nx])


def _enqueue_if_unvisited(mask: np.ndarray, vis: np.ndarray, q, ny: int, nx: int, h: int, w: int) -> None:
    if _cell_unvisited(mask, vis, ny, nx, h, w):
        vis[ny, nx] = True
        q.append((ny, nx))


def enqueue_4_nbrs(mask: np.ndarray, vis: np.ndarray, q, cy: int, cx: int, h: int, w: int) -> None:
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        _enqueue_if_unvisited(mask, vis, q, cy + dy, cx + dx, h, w)


def _nbr8_col_ok(dy: int, dx: int, nx: int, w: int) -> bool:
    return (dy != 0 or dx != 0) and 0 <= nx < w


def neighbors_8_row(ny: int, cx: int, dy: int, w: int):
    return map(lambda dx: (ny, cx + dx), filter(lambda dx: _nbr8_col_ok(dy, dx, cx + dx, w), (-1, 0, 1)))


def blob_meets_nested(unk_pts: list, occ_pts: list, min_nested: int) -> bool:
    return len(unk_pts) >= min_nested or (len(unk_pts) + len(occ_pts)) >= min_nested


def drop_wedge_pts(pts: list, i: int, tip_span: int) -> list:
    n = len(pts)
    drop = {(i + k) % n for k in range(tip_span)}
    return [p for idx, p in enumerate(pts) if idx not in drop]


def poly_signed_area2(pts: list) -> float:
    n = len(pts)
    return sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n))


def draw_poly_if_valid(draw, poly: list, fill: int, scale_fn) -> None:
    if len(poly) >= 3:
        draw.polygon(scale_fn(poly), fill=fill)


def atomic_write_gray(path: str, arr: np.ndarray) -> None:
    import os
    from PIL import Image
    tmp_p = f"{path}.tmp.{os.getpid()}.pgm"
    Image.fromarray(arr, mode="L").save(tmp_p, format="PPM")
    os.replace(tmp_p, path)


def copy_raw_backup_if_missing(map_pgm: str, raw_backup_pgm: str) -> None:
    import os
    import shutil
    if not os.path.exists(raw_backup_pgm) and os.path.exists(map_pgm):
        tmp_raw = f"{raw_backup_pgm}.tmp.{os.getpid()}.pgm"
        shutil.copy2(map_pgm, tmp_raw)
        os.replace(tmp_raw, raw_backup_pgm)

