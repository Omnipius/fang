# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Wall-adjacent leg preservation, charging-dock bump-out restoration, and dock metadata."""

from collections import deque
import json
import math
import os
import threading

import numpy as np

from grid_ops import _ndi
from map_furniture_fit import dilate_8


def _dilate_4(mask: np.ndarray, steps: int) -> np.ndarray:
    r = int(steps)
    if r <= 0 or not np.any(mask):
        return mask.copy()
    if _ndi is not None:
        yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
        return _ndi.binary_dilation(mask, structure=(np.abs(xx) + np.abs(yy) <= r), border_value=0)
    out = mask.copy()
    for _ in range(r):
        p = np.pad(out, 1, mode="constant", constant_values=False)
        out = out | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return out


def _bfs_4_pts(mask: np.ndarray, vis: np.ndarray, y0: int, x0: int) -> list:
    h, w = mask.shape
    q = deque([(y0, x0)])
    vis[y0, x0] = True
    pts = []
    while q:
        cy, cx = q.popleft()
        pts.append((cy, cx))
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not vis[ny, nx]:
                vis[ny, nx] = True
                q.append((ny, nx))
    return pts


_JSON_CACHE = {}
_JSON_CACHE_LOCK = threading.Lock()


def _load_json_cached(paths: tuple):
    for p in paths:
        if not p or not os.path.exists(p):
            continue
        try:
            st = os.stat(p)
            key = (st.st_mtime_ns, st.st_size)
            with _JSON_CACHE_LOCK:
                hit = _JSON_CACHE.get(p)
                if hit is not None and hit[0] == key:
                    return json.loads(hit[1])
            with open(p, "r", encoding="utf-8") as fp:
                raw = fp.read()
            data = json.loads(raw)
            with _JSON_CACHE_LOCK:
                _JSON_CACHE[p] = (key, raw)
            return data
        except Exception:
            pass
    return None


def _wall_leg_candidates(raw_occ, nav_free, close_occ, island_mask, thin_keep, res: float):
    cand = np.asarray(raw_occ, dtype=bool) & np.asarray(nav_free, dtype=bool)
    if thin_keep is not None and getattr(thin_keep, "shape", None) == cand.shape:
        cand &= ~np.asarray(thin_keep, dtype=bool)
    if close_occ is None or getattr(close_occ, "shape", None) != cand.shape:
        return np.zeros_like(cand)
    cand &= np.asarray(close_occ, dtype=bool)
    has_isl = island_mask is not None and getattr(island_mask, "shape", None) == cand.shape
    outer_wall = (~nav_free) & (~island_mask) if has_isl else (~nav_free)
    if has_isl:
        cand &= ~island_mask
    return cand & _dilate_4(outer_wall, max(1, int(round(0.04 / res))))


def _filter_compact_wall_legs(cand: np.ndarray, max_px: int, max_span: int) -> np.ndarray:
    vis = np.zeros(cand.shape, dtype=bool)
    out = np.zeros(cand.shape, dtype=bool)
    rs, cs = np.nonzero(cand)
    for y0, x0 in zip(rs.tolist(), cs.tolist()):
        if vis[y0, x0]:
            continue
        pts = _bfs_4_pts(cand, vis, y0, x0)
        ys, xs = zip(*pts)
        if len(pts) <= max_px and (max(ys) - min(ys) + 1) <= max_span and (max(xs) - min(xs) + 1) <= max_span:
            out[list(ys), list(xs)] = True
    return out


def extract_wall_adjacent_legs(
    raw_occ: np.ndarray,
    nav_free: np.ndarray,
    close_occ=None,
    island_mask=None,
    thin_keep=None,
    resolution: float = 0.02,
) -> np.ndarray:
    """Keep compact close-range furniture legs clipped next to straight outer walls."""
    if raw_occ is None:
        return np.zeros((0, 0), dtype=bool)
    if nav_free is None or getattr(raw_occ, "shape", None) != getattr(nav_free, "shape", None):
        return np.zeros(raw_occ.shape, dtype=bool)
    if not np.any(np.asarray(raw_occ, dtype=bool) & np.asarray(nav_free, dtype=bool)):
        return np.zeros(raw_occ.shape, dtype=bool)
    res = max(0.01, float(resolution))
    cand = _wall_leg_candidates(raw_occ, nav_free, close_occ, island_mask, thin_keep, res)
    if not np.any(cand):
        return np.zeros(cand.shape, dtype=bool)
    return _filter_compact_wall_legs(cand, max(4, int(round(0.0028 / (res * res)))), max(3, int(round(0.08 / res))))


def _load_dock_cal_file() -> dict:
    data = _load_json_cached(("/data/dock_calibration.json", "/homeassistant/neato_nav2/dock_calibration.json"))
    return data if isinstance(data, dict) else {}


def _valid_pose3(raw_pose):
    if not isinstance(raw_pose, (list, tuple)) or len(raw_pose) < 3:
        return None
    try:
        vals = (float(raw_pose[0]), float(raw_pose[1]), float(raw_pose[2]))
    except (TypeError, ValueError):
        return None
    return vals if all(math.isfinite(v) for v in vals) else None


def _pose_in_meta_bounds(pose: tuple, meta) -> bool:
    grid = _parse_meta_grid(meta)
    if grid is None:
        return False
    try:
        w, h = int(meta.get("width")), int(meta.get("height"))
    except (TypeError, ValueError):
        return False
    if w <= 0 or h <= 0:
        return False
    res, ox, oy = grid
    r = (h - 1) - int(round((pose[1] - oy) / res))
    c = int(round((pose[0] - ox) / res))
    return 0 <= r < h and 0 <= c < w


def _parse_meta_grid(meta):
    if not isinstance(meta, dict):
        return None
    try:
        res = float(meta.get("resolution"))
        orig = meta.get("origin") or [0.0, 0.0]
        ox, oy = float(orig[0]), float(orig[1])
    except (TypeError, ValueError, IndexError):
        return None
    return (res, ox, oy) if (math.isfinite(res) and res > 0 and math.isfinite(ox) and math.isfinite(oy)) else None


def _measure_rear_wall_m(nav_arr, meta: dict, pose: tuple):
    grid = _parse_meta_grid(meta) if nav_arr is not None else None
    if grid is None:
        return None
    res, ox, oy = grid
    h, w = nav_arr.shape
    for step_m in (0.14 + 0.01 * k for k in range(32)):
        rr = (h - 1) - int(round((pose[1] - step_m * math.sin(pose[2]) - oy) / res))
        cc = int(round((pose[0] - step_m * math.cos(pose[2]) - ox) / res))
        if 0 <= rr < h and 0 <= cc < w and nav_arr[rr, cc] != 254:
            return step_m
    return None


def _resolve_rear_m(cal: dict, nav_arr, meta, pose: tuple, rear_wall_m):
    for val in (rear_wall_m, cal.get("dock_rear_wall_m")):
        try:
            f = float(val) if val is not None else 0.0
            if math.isfinite(f) and f > 0.0:
                return f
        except (TypeError, ValueError):
            pass
    measured = _measure_rear_wall_m(nav_arr, meta, pose)
    return measured if measured is not None else 0.28


def compute_dock_meta(meta: dict = None, nav_arr=None, dock_pose=None, rear_wall_m: float = None):
    """Return dock world pose, rear-wall anchor, and tower footprint when calibrated/in-bounds."""
    cal = _load_dock_cal_file()
    pose = _valid_pose3(dock_pose) or _valid_pose3(cal.get("dock_pose"))
    if pose is None:
        pose = (0.0, 0.0, 0.0) if _pose_in_meta_bounds((0.0, 0.0, 0.0), meta) else None
    elif meta is not None and not _pose_in_meta_bounds(pose, meta):
        return None
    if pose is None:
        return None
    rear_m = _resolve_rear_m(cal, nav_arr, meta, pose, rear_wall_m)
    dx, dy, dth = pose
    wx, wy = dx - rear_m * math.cos(dth), dy - rear_m * math.sin(dth)
    return {
        "x": round(dx, 4),
        "y": round(dy, 4),
        "yaw": round(dth, 4),
        "wall_x": round(wx, 4),
        "wall_y": round(wy, 4),
        "width_m": 0.25,
        "depth_m": 0.065,
    }


def _dock_axis_params(meta: dict, shape: tuple, dock_pose: tuple):
    grid = _parse_meta_grid(meta)
    if grid is None:
        return None
    h, _w = shape
    res, ox, oy = grid
    dx, dy, dth = float(dock_pose[0]), float(dock_pose[1]), float(dock_pose[2])
    dr = (h - 1) - int(round((dy - oy) / res))
    dc = int(round((dx - ox) / res))
    vr, vc = math.sin(dth), -math.cos(dth)
    if abs(vc) >= abs(vr):
        return False, (1 if vc > 0 else -1), dr, dc, max(0.01, res)
    return True, (1 if vr > 0 else -1), dc, dr, max(0.01, res)


def _scan_raw_wall_c(rv: np.ndarray, c_occ_v, row: int, c0: int, c1: int, wdir: int):
    rng = range(c0, c1 + 1) if wdir > 0 else range(c1, c0 - 1, -1)
    for c in rng:
        if rv[row, c] < 100 and (c_occ_v is None or bool(c_occ_v[row, c])):
            return c
    return None


def _row_has_proud_raw(rv: np.ndarray, c_occ_v, row: int, wall_c: int, wdir: int, d_lo: int, d_hi: int):
    for d in range(d_hi, d_lo - 1, -1):
        c = wall_c - wdir * d
        if 0 <= c < rv.shape[1] and rv[row, c] < 100 and (c_occ_v is None or bool(c_occ_v[row, c])):
            return c
    return None


def _find_dock_tower_span(rv: np.ndarray, c_occ_v, r_d: int, c_d: int, wdir: int, res: float):
    h_v, w_v = rv.shape
    lat = max(8, int(round(0.45 / res)))
    d_min, d_max = max(3, int(round(0.14 / res))), max(12, int(round(0.44 / res)))
    c_lo = max(0, c_d + min(wdir * d_min, wdir * d_max))
    c_hi = min(w_v - 1, c_d + max(wdir * d_min, wdir * d_max))
    hits = {}
    for r in range(max(0, r_d - lat), min(h_v, r_d + lat + 1)):
        wc = _scan_raw_wall_c(rv, c_occ_v, r, c_lo, c_hi, wdir)
        if wc is not None:
            hits[r] = wc
    if len(hits) < 6:
        return None
    # True rear wall sits deepest along wdir (largest c when wdir>0, smallest c when wdir<0).
    vals = sorted(hits.values(), reverse=(wdir > 0))
    wall_c = int(np.median(vals[: max(3, len(vals) // 2)]))
    min_p, max_p = max(2, int(round(0.04 / res))), max(5, int(round(0.12 / res)))
    # Collect contiguous runs proud of wall_c and pick the tower centered near r_d.
    proud = {}
    for r in range(max(0, r_d - lat), min(h_v, r_d + lat + 1)):
        fc = _row_has_proud_raw(rv, c_occ_v, r, wall_c, wdir, min_p, max_p)
        if fc is not None:
            proud[r] = fc
    return _pick_best_dock_run(proud, wall_c, r_d, res)


def _group_dock_runs(proud: dict) -> list:
    rs = sorted(proud.keys())
    runs, cur = [], [rs[0]]
    for r in rs[1:]:
        if r - cur[-1] <= 2:
            cur.append(r)
        else:
            runs.append(cur)
            cur = [r]
    runs.append(cur)
    return runs


def _eval_dock_run_cand(grp: list, proud: dict, wall_c: int, r_d: int, w_lo: int, w_hi: int, max_off: int, res: float):
    s0, s1 = grp[0], grp[-1]
    if not (w_lo <= (s1 - s0 + 1) <= w_hi and abs(0.5 * (s0 + s1) - r_d) <= max_off):
        return None
    face_c = int(round(np.median([proud[r] for r in grp])))
    score = abs(0.5 * (s0 + s1) - r_d) + abs((s1 - s0 + 1) - round(0.25 / res))
    return (score, s0, s1, wall_c, face_c)


def _pick_best_dock_run(proud: dict, wall_c: int, r_d: int, res: float):
    if not proud:
        return None
    w_lo, w_hi = max(5, int(round(0.16 / res))), max(10, int(round(0.36 / res)))
    max_off = max(4, int(round(0.18 / res)))
    cands = [c for grp in _group_dock_runs(proud) if (c := _eval_dock_run_cand(grp, proud, wall_c, r_d, w_lo, w_hi, max_off, res)) is not None]
    if not cands:
        return None
    _, s0, s1, wc, fc = min(cands, key=lambda t: t[0])
    return s0, s1, wc, fc


def _flank_row_blocked(rv: np.ndarray, r: int, wall_c: int, wdir: int, depth: int) -> bool:
    w_v = rv.shape[1]
    return any(0 <= wall_c - wdir * d < w_v and rv[r, wall_c - wdir * d] < 100 for d in range(2, depth + 2))


def _wall_col_needs_paint(nv: np.ndarray, rv: np.ndarray, r: int, wall_c: int) -> bool:
    if not (0 <= wall_c < nv.shape[1]):
        return False
    return rv[r, wall_c] < 100 or (nv[r, wall_c] != 254 and rv[r, wall_c] < 230)


def _paint_dock_flank_row(nv: np.ndarray, dv: np.ndarray, rv: np.ndarray, r: int, wall_c: int, wdir: int, depth: int):
    w_v = nv.shape[1]
    for d in range(1, depth + 2):
        c = wall_c - wdir * d
        if 0 <= c < w_v and nv[r, c] != 254 and rv[r, c] >= 100:
            nv[r, c] = dv[r, c] = 254
    if _wall_col_needs_paint(nv, rv, r, wall_c):
        nv[r, wall_c] = dv[r, wall_c] = 0


def _reopen_dock_flank_side(nv, dv, rv, start_r: int, step: int, wall_c: int, face_c: int, wdir: int, flank: int):
    h_v = nv.shape[0]
    depth = abs(face_c - wall_c)
    for k in range(1, flank + 1):
        r = start_r + step * k
        if not (0 <= r < h_v) or _flank_row_blocked(rv, r, wall_c, wdir, depth):
            break
        _paint_dock_flank_row(nv, dv, rv, r, wall_c, wdir, depth)


def _refresh_local_wall_border(nv: np.ndarray, dv: np.ndarray, r0: int, r1: int, c0: int, c1: int):
    h_v, w_v = nv.shape
    a0, a1 = max(0, r0), min(h_v, r1)
    b0, b1 = max(0, c0), min(w_v, c1)
    free = nv[a0:a1, b0:b1] == 254
    p8 = np.pad(free, 1, mode="constant", constant_values=False)
    dil8 = (
        p8[:-2, 1:-1] | p8[2:, 1:-1] | p8[1:-1, :-2] | p8[1:-1, 2:]
        | p8[:-2, :-2] | p8[:-2, 2:] | p8[2:, :-2] | p8[2:, 2:]
    )
    border = (~free) & dil8
    nv[a0:a1, b0:b1][border] = 0
    dv[a0:a1, b0:b1][border] = 0


def _apply_dock_tower_view(nv: np.ndarray, dv: np.ndarray, rv: np.ndarray, c_occ_v, span: tuple, wdir: int, res: float):
    s0, s1, wall_c, face_c = span
    a_t, b_t = min(wall_c, face_c), max(wall_c, face_c)
    for arr_v in (nv, dv):
        arr_v[s0 : s1 + 1, a_t : b_t + 1] = 205
        arr_v[s0, a_t : b_t + 1] = 0
        arr_v[s1, a_t : b_t + 1] = 0
        arr_v[s0 : s1 + 1, face_c] = 0
        arr_v[s0 : s1 + 1, wall_c] = 0
    flank = max(4, int(round(0.22 / res)))
    _reopen_dock_flank_side(nv, dv, rv, s0, -1, wall_c, face_c, wdir, flank)
    _reopen_dock_flank_side(nv, dv, rv, s1, 1, wall_c, face_c, wdir, flank)
    _refresh_local_wall_border(nv, dv, s0 - flank - 2, s1 + flank + 3, a_t - 2, b_t + 3)


def _resolve_dock_pose(meta: dict, dock_pose):
    dm = compute_dock_meta(meta, dock_pose=dock_pose)
    if dm is None:
        return None
    return dm["x"], dm["y"], dm["yaw"]


def _dock_axis_views(arr, horiz: bool):
    if arr is None:
        return None
    return arr.T if horiz else arr


def _dock_arrays_valid(nav_arr, display_arr, raw_arr, meta) -> bool:
    if nav_arr is None or raw_arr is None or not isinstance(meta, dict):
        return False
    if nav_arr.shape != raw_arr.shape:
        return False
    return display_arr is None or display_arr.shape == nav_arr.shape


def preserve_dock_bumpout(
    nav_arr: np.ndarray,
    display_arr: np.ndarray,
    raw_arr: np.ndarray,
    close_occ,
    meta: dict,
    dock_pose=None,
) -> bool:
    """Restore the charging-dock bump-out and re-open flanking unvisited shadow pockets."""
    if not _dock_arrays_valid(nav_arr, display_arr, raw_arr, meta):
        return False
    pose = _resolve_dock_pose(meta, dock_pose)
    if pose is None:
        return False
    axis_p = _dock_axis_params(meta, nav_arr.shape, pose)
    if axis_p is None:
        return False
    horiz, wdir, r_d, c_d, res = axis_p
    nv = _dock_axis_views(nav_arr, horiz)
    dv = _dock_axis_views(display_arr if display_arr is not None else nav_arr, horiz)
    rv = _dock_axis_views(raw_arr, horiz)
    cv = _dock_axis_views(close_occ if (close_occ is not None and getattr(close_occ, "shape", None) == raw_arr.shape) else None, horiz)
    span = _find_dock_tower_span(rv, cv, r_d, c_d, wdir, res)
    if span is None:
        return False
    _apply_dock_tower_view(nv, dv, rv, cv, span, wdir, res)
    return True


def _island_nav_mask_ok(info: dict, shape: tuple, snapped_only: bool) -> bool:
    nm = info.get("nav_mask")
    return (not snapped_only or bool(info.get("snapped_rect"))) and nm is not None and nm.shape == shape


def build_island_mask(islands: list, shape: tuple, pad: int = 1, snapped_only: bool = True) -> np.ndarray:
    """Union of interior furniture island nav masks, optionally restricted to snapped rects."""
    mask = np.zeros(shape, dtype=bool)
    for info in (islands or []):
        if _island_nav_mask_ok(info, shape, snapped_only):
            mask |= info["nav_mask"]
    if pad > 0 and np.any(mask):
        for _ in range(int(pad)):
            mask = dilate_8(mask)
    return mask


def _thin_wall_tab_ok(comp_len: int, max_d: int, span: int, has_close: bool, res: float) -> bool:
    eff_res = max(0.01, float(res))
    tab_ok = bool(has_close) and span <= max(4, int(round(0.06 / eff_res)))
    return tab_ok if eff_res < 0.015 else (tab_ok and max_d >= 2 and (comp_len / float(max_d)) <= 2.2)


def keep_thin_wall_comp(comp: list, ds: list, span: int, min_proj: int, max_thick: float, has_close: bool, res: float) -> bool:
    """Keep compact close-range cabinet end tabs and deep narrow partition stubs; drop shallow smears."""
    if min(ds) != 1 or len(comp) < 2 or (len(comp) / float(max(1, span))) > max_thick:
        return False
    max_d = max(ds)
    return (span / float(max(1, max_d))) <= 3.5 if max_d >= min_proj else _thin_wall_tab_ok(len(comp), max_d, span, has_close, res)


def _same_chatter_h(r0: int, r1: int, c0: int, c1: int, m: tuple, lim: int) -> bool:
    return m[4] == 1 and abs(m[0] - r0) <= 1 and abs(m[1] - r1) <= 1 and max(0, max(c0, m[2]) - min(c1, m[3])) <= lim


def _same_chatter_v(r0: int, r1: int, c0: int, c1: int, m: tuple, lim: int) -> bool:
    return m[4] == 1 and abs(m[2] - c0) <= 1 and abs(m[3] - c1) <= 1 and max(0, max(r0, m[0]) - min(r1, m[1])) <= lim


def _is_collinear_chatter(meta_i: tuple, items: list, along_lim: int) -> bool:
    r0, r1, c0, c1, max_d = meta_i
    if max_d != 1:
        return False
    return (
        sum(1 for m in items if _same_chatter_h(r0, r1, c0, c1, m, along_lim)) >= 3
        or sum(1 for m in items if _same_chatter_v(r0, r1, c0, c1, m, along_lim)) >= 3
    )


def filter_thin_wall_smears(kept_comps: list, res: float) -> list:
    """Drop runs of >=3 collinear 1-px wall-chatter stubs while preserving isolated cabinet end tabs."""
    if len(kept_comps) < 3:
        return kept_comps
    along_lim = max(12, int(round(0.28 / max(0.01, float(res)))))
    metas = []
    for ys, xs, max_d in kept_comps:
        metas.append((min(ys), max(ys), min(xs), max(xs), max_d))
    return [kept_comps[i] for i, m in enumerate(metas) if not _is_collinear_chatter(m, metas, along_lim)]


def _fill_1px_pinholes(mask: np.ndarray) -> np.ndarray:
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    n4 = (
        p[:-2, 1:-1].astype(np.uint8)
        + p[2:, 1:-1].astype(np.uint8)
        + p[1:-1, :-2].astype(np.uint8)
        + p[1:-1, 2:].astype(np.uint8)
    )
    return mask | (n4 >= 4)


def _denoise_preserve_corners(mask: np.ndarray) -> np.ndarray:
    """Remove isolated 1-pixel protrusions (<=1 cardinal neighbor) without beveling 90-deg corners."""
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    n4 = (
        p[:-2, 1:-1].astype(np.uint8)
        + p[2:, 1:-1].astype(np.uint8)
        + p[1:-1, :-2].astype(np.uint8)
        + p[1:-1, 2:].astype(np.uint8)
    )
    return mask & (n4 >= 2)
