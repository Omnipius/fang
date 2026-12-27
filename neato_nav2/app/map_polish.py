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
from map_polish_helpers import (
    cache_get_json, chatter_h_count, dilate_8_steps, enqueue_4_if_new,
    find_rear_wall_m, finite_grid_tuple, is_thin_wall_eligible,
    island_ok_to_union, outer_wall_mask, paint_flank_cell,
    parse_pos_finite_float, raw_occ_close_hit, resolve_close_occ_view,
    resolve_dock_context, shape_matches, stamp_compact_leg, step_dock_run,
    store_if_some, strip_thin_keep,
)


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


def _enqueue_4_nbrs(mask: np.ndarray, vis: np.ndarray, q: deque, cy: int, cx: int, h: int, w: int) -> None:
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        enqueue_4_if_new(mask, vis, q, cy + dy, cx + dx, h, w)


def _bfs_4_pts(mask: np.ndarray, vis: np.ndarray, y0: int, x0: int) -> list:
    h, w, q, pts = mask.shape[0], mask.shape[1], deque([(y0, x0)]), []
    vis[y0, x0] = True
    while q:
        cy, cx = q.popleft()
        pts.append((cy, cx))
        _enqueue_4_nbrs(mask, vis, q, cy, cx, h, w)
    return pts


_JSON_CACHE = {}
_JSON_CACHE_LOCK = threading.Lock()


def _try_load_json_path(p: str):
    if not p or not os.path.exists(p):
        return None
    try:
        st = os.stat(p)
        key = (st.st_mtime_ns, st.st_size)
        hit = cache_get_json(_JSON_CACHE, _JSON_CACHE_LOCK, p, key)
        if hit is not None:
            return hit
        with open(p, "r", encoding="utf-8") as fp:
            raw = fp.read()
        data = json.loads(raw)
        with _JSON_CACHE_LOCK:
            _JSON_CACHE[p] = (key, raw)
        return data
    except Exception:
        return None


def _load_json_cached(paths: tuple):
    i, res = 0, None
    while i < len(paths) and res is None:
        res, i = _try_load_json_path(paths[i]), i + 1
    return res


def _wall_leg_candidates(raw_occ, nav_free, close_occ, island_mask, thin_keep, res: float):
    cand = np.asarray(raw_occ, dtype=bool) & np.asarray(nav_free, dtype=bool)
    strip_thin_keep(cand, thin_keep)
    if not shape_matches(close_occ, cand.shape):
        return np.zeros_like(cand)
    cand &= np.asarray(close_occ, dtype=bool)
    outer_wall = outer_wall_mask(nav_free, island_mask, cand)
    return cand & _dilate_4(outer_wall, max(1, int(round(0.04 / res))))


def _filter_compact_wall_legs(cand: np.ndarray, max_px: int, max_span: int) -> np.ndarray:
    vis, out = np.zeros(cand.shape, dtype=bool), np.zeros(cand.shape, dtype=bool)
    rs, cs = np.nonzero(cand)
    for y0, x0 in zip(rs.tolist(), cs.tolist()):
        stamp_compact_leg(cand, vis, out, y0, x0, max_px, max_span, _bfs_4_pts)
    return out


def _wall_leg_inputs_invalid(raw_occ, nav_free) -> bool:
    return nav_free is None or getattr(raw_occ, "shape", None) != getattr(nav_free, "shape", None)


def extract_wall_adjacent_legs(raw_occ: np.ndarray, nav_free: np.ndarray, close_occ=None, island_mask=None, thin_keep=None, resolution: float = 0.02) -> np.ndarray:
    """Keep compact close-range furniture legs clipped next to straight outer walls."""
    if raw_occ is None:
        return np.zeros((0, 0), dtype=bool)
    if _wall_leg_inputs_invalid(raw_occ, nav_free) or not np.any(np.asarray(raw_occ, dtype=bool) & np.asarray(nav_free, dtype=bool)):
        return np.zeros(raw_occ.shape, dtype=bool)
    res = max(0.01, float(resolution))
    cand = _wall_leg_candidates(raw_occ, nav_free, close_occ, island_mask, thin_keep, res)
    return _filter_compact_wall_legs(cand, max(4, int(round(0.0028 / (res * res)))), max(3, int(round(0.08 / res)))) if np.any(cand) else np.zeros(cand.shape, dtype=bool)


def _load_dock_cal_file() -> dict:
    from web.paths import active_paths, ha_floor_mirror_dir
    ap = active_paths()
    ha_dir = ha_floor_mirror_dir()
    cands = (ap["dock_cal_json"], os.path.join(ha_dir, "dock_calibration.json")) if ha_dir else (ap["dock_cal_json"],)
    data = _load_json_cached(cands)
    return data if isinstance(data, dict) else {}


def _parse_finite_pose3(raw_pose):
    vals = (float(raw_pose[0]), float(raw_pose[1]), float(raw_pose[2]))
    return vals if all(math.isfinite(v) for v in vals) else None


def _valid_pose3(raw_pose):
    if not isinstance(raw_pose, (list, tuple)) or len(raw_pose) < 3:
        return None
    try:
        return _parse_finite_pose3(raw_pose)
    except (TypeError, ValueError):
        return None


def _meta_wh(meta):
    try:
        w, h = int(meta.get("width")), int(meta.get("height"))
        return (w, h) if (w > 0 and h > 0) else None
    except (TypeError, ValueError):
        return None


def _pose_in_meta_bounds(pose: tuple, meta) -> bool:
    grid, wh = _parse_meta_grid(meta), _meta_wh(meta)
    if grid is None or wh is None:
        return False
    res, ox, oy = grid
    r, c = (wh[1] - 1) - int(round((pose[1] - oy) / res)), int(round((pose[0] - ox) / res))
    return 0 <= r < wh[1] and 0 <= c < wh[0]


def _parse_meta_grid(meta):
    if not isinstance(meta, dict):
        return None
    try:
        orig = meta.get("origin") or [0.0, 0.0]
        return finite_grid_tuple(float(meta.get("resolution")), float(orig[0]), float(orig[1]))
    except (TypeError, ValueError, IndexError):
        return None


def _measure_rear_wall_m(nav_arr, meta: dict, pose: tuple):
    grid = _parse_meta_grid(meta) if nav_arr is not None else None
    return find_rear_wall_m(nav_arr, pose, grid) if grid is not None else None


def _resolve_rear_m(cal: dict, nav_arr, meta, pose: tuple, rear_wall_m):
    f = parse_pos_finite_float(rear_wall_m) or parse_pos_finite_float(cal.get("dock_rear_wall_m"))
    if f is not None:
        return f
    measured = _measure_rear_wall_m(nav_arr, meta, pose)
    return measured if measured is not None else 0.28


def _non_default_floor_active() -> bool:
    from web.paths import DEFAULT_FLOOR_ID, get_active_floor_id, has_floors_index
    return has_floors_index() and get_active_floor_id() != DEFAULT_FLOOR_ID


def _default_origin_pose(meta):
    if (isinstance(meta, dict) and meta.get("has_real_map") is False) or _non_default_floor_active():
        return None
    return (0.0, 0.0, 0.0) if _pose_in_meta_bounds((0.0, 0.0, 0.0), meta) else None


def _checked_meta_pose(pose: tuple, meta):
    if meta is not None and not _pose_in_meta_bounds(pose, meta):
        return None
    return pose


def _resolve_dock_meta_pose(cal: dict, meta, dock_pose):
    pose = _valid_pose3(dock_pose) or _valid_pose3(cal.get("dock_pose"))
    return _default_origin_pose(meta) if pose is None else _checked_meta_pose(pose, meta)


def compute_dock_meta(meta: dict = None, nav_arr=None, dock_pose=None, rear_wall_m: float = None):
    """Return dock world pose, rear-wall anchor, and tower footprint when calibrated/in-bounds."""
    cal = _load_dock_cal_file()
    pose = _resolve_dock_meta_pose(cal, meta, dock_pose)
    if pose is None:
        return None
    rear_m = _resolve_rear_m(cal, nav_arr, meta, pose, rear_wall_m)
    dx, dy, dth = pose
    return {
        "x": round(dx, 4), "y": round(dy, 4), "yaw": round(dth, 4),
        "wall_x": round(dx - rear_m * math.cos(dth), 4), "wall_y": round(dy - rear_m * math.sin(dth), 4),
        "width_m": 0.25, "depth_m": 0.065,
    }


def _axis_dir_tuple(dr: int, dc: int, vr: float, vc: float, res: float) -> tuple:
    sgn_c = 1 if vc > 0 else -1
    sgn_r = 1 if vr > 0 else -1
    if abs(vc) >= abs(vr):
        return False, sgn_c, dr, dc, max(0.01, res)
    return True, sgn_r, dc, dr, max(0.01, res)


def _dock_axis_params(meta: dict, shape: tuple, dock_pose: tuple):
    grid = _parse_meta_grid(meta)
    if grid is None:
        return None
    res, ox, oy = grid
    dx, dy, dth = float(dock_pose[0]), float(dock_pose[1]), float(dock_pose[2])
    dr, dc = (shape[0] - 1) - int(round((dy - oy) / res)), int(round((dx - ox) / res))
    return _axis_dir_tuple(dr, dc, math.sin(dth), -math.cos(dth), res)


def _scan_raw_wall_c(rv: np.ndarray, c_occ_v, row: int, c0: int, c1: int, wdir: int):
    rng = range(c0, c1 + 1) if wdir > 0 else range(c1, c0 - 1, -1)
    return next(filter(lambda c: raw_occ_close_hit(rv, c_occ_v, row, c), rng), None)


def _row_has_proud_raw(rv: np.ndarray, c_occ_v, row: int, wall_c: int, wdir: int, d_lo: int, d_hi: int):
    cs = (wall_c - wdir * d for d in range(d_hi, d_lo - 1, -1))
    return next(filter(lambda c: 0 <= c < rv.shape[1] and raw_occ_close_hit(rv, c_occ_v, row, c), cs), None)


def _collect_wall_hits(rv: np.ndarray, c_occ_v, r_lo: int, r_hi: int, c_lo: int, c_hi: int, wdir: int) -> dict:
    hits = {}
    for r in range(r_lo, r_hi):
        store_if_some(hits, r, _scan_raw_wall_c(rv, c_occ_v, r, c_lo, c_hi, wdir))
    return hits


def _collect_proud_hits(rv: np.ndarray, c_occ_v, r_lo: int, r_hi: int, wall_c: int, wdir: int, res: float) -> dict:
    min_p, max_p, proud = max(2, int(round(0.04 / res))), max(5, int(round(0.12 / res))), {}
    for r in range(r_lo, r_hi):
        store_if_some(proud, r, _row_has_proud_raw(rv, c_occ_v, r, wall_c, wdir, min_p, max_p))
    return proud


def _find_dock_tower_span(rv: np.ndarray, c_occ_v, r_d: int, c_d: int, wdir: int, res: float):
    h_v, w_v, lat = rv.shape[0], rv.shape[1], max(8, int(round(0.45 / res)))
    d_min, d_max = max(3, int(round(0.14 / res))), max(12, int(round(0.44 / res)))
    r_lo, r_hi = max(0, r_d - lat), min(h_v, r_d + lat + 1)
    c_lo, c_hi = max(0, c_d + min(wdir * d_min, wdir * d_max)), min(w_v - 1, c_d + max(wdir * d_min, wdir * d_max))
    hits = _collect_wall_hits(rv, c_occ_v, r_lo, r_hi, c_lo, c_hi, wdir)
    if len(hits) < 6:
        return None
    vals = sorted(hits.values(), reverse=(wdir > 0))
    wall_c = int(np.median(vals[: max(3, len(vals) // 2)]))
    return _pick_best_dock_run(_collect_proud_hits(rv, c_occ_v, r_lo, r_hi, wall_c, wdir, res), wall_c, r_d, res)


def _group_dock_runs(proud: dict) -> list:
    rs = sorted(proud.keys())
    runs, cur = [], [rs[0]]
    for r in rs[1:]:
        cur = step_dock_run(runs, cur, r)
    runs.append(cur)
    return runs


def _eval_dock_run_cand(grp: list, proud: dict, wall_c: int, r_d: int, w_lo: int, w_hi: int, max_off: int, res: float):
    s0, s1 = grp[0], grp[-1]
    if not (w_lo <= (s1 - s0 + 1) <= w_hi and abs(0.5 * (s0 + s1) - r_d) <= max_off):
        return None
    face_c = int(round(np.median([proud[r] for r in grp])))
    return (abs(0.5 * (s0 + s1) - r_d) + abs((s1 - s0 + 1) - round(0.25 / res)), s0, s1, wall_c, face_c)


def _pick_best_dock_run(proud: dict, wall_c: int, r_d: int, res: float):
    if not proud:
        return None
    w_lo, w_hi, max_off = max(5, int(round(0.16 / res))), max(10, int(round(0.36 / res))), max(4, int(round(0.18 / res)))
    raw = [_eval_dock_run_cand(grp, proud, wall_c, r_d, w_lo, w_hi, max_off, res) for grp in _group_dock_runs(proud)]
    cands = list(filter(None, raw))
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
    for d in range(1, depth + 2):
        paint_flank_cell(nv, dv, rv, r, wall_c - wdir * d)
    if _wall_col_needs_paint(nv, rv, r, wall_c):
        nv[r, wall_c] = dv[r, wall_c] = 0


def _reopen_flank_step(nv, dv, rv, r: int, wall_c: int, wdir: int, depth: int) -> bool:
    if not (0 <= r < nv.shape[0]) or _flank_row_blocked(rv, r, wall_c, wdir, depth):
        return False
    _paint_dock_flank_row(nv, dv, rv, r, wall_c, wdir, depth)
    return True


def _reopen_dock_flank_side(nv, dv, rv, start_r: int, step: int, wall_c: int, face_c: int, wdir: int, flank: int):
    depth, k, ok = abs(face_c - wall_c), 1, True
    while k <= flank and ok:
        ok, k = _reopen_flank_step(nv, dv, rv, start_r + step * k, wall_c, wdir, depth), k + 1


def _refresh_local_wall_border(nv: np.ndarray, dv: np.ndarray, r0: int, r1: int, c0: int, c1: int):
    a0, a1, b0, b1 = max(0, r0), min(nv.shape[0], r1), max(0, c0), min(nv.shape[1], c1)
    free = nv[a0:a1, b0:b1] == 254
    p8 = np.pad(free, 1, mode="constant", constant_values=False)
    dil8 = p8[:-2, 1:-1] | p8[2:, 1:-1] | p8[1:-1, :-2] | p8[1:-1, 2:] | p8[:-2, :-2] | p8[:-2, 2:] | p8[2:, :-2] | p8[2:, 2:]
    border = (~free) & dil8
    nv[a0:a1, b0:b1][border] = dv[a0:a1, b0:b1][border] = 0


def _apply_dock_tower_view(nv: np.ndarray, dv: np.ndarray, rv: np.ndarray, c_occ_v, span: tuple, wdir: int, res: float):
    s0, s1, wall_c, face_c = span
    a_t, b_t = min(wall_c, face_c), max(wall_c, face_c)
    for arr_v in (nv, dv):
        arr_v[s0 : s1 + 1, a_t : b_t + 1] = 205
        arr_v[s0, a_t : b_t + 1] = arr_v[s1, a_t : b_t + 1] = arr_v[s0 : s1 + 1, face_c] = arr_v[s0 : s1 + 1, wall_c] = 0
    flank = max(4, int(round(0.22 / res)))
    _reopen_dock_flank_side(nv, dv, rv, s0, -1, wall_c, face_c, wdir, flank)
    _reopen_dock_flank_side(nv, dv, rv, s1, 1, wall_c, face_c, wdir, flank)
    _refresh_local_wall_border(nv, dv, s0 - flank - 2, s1 + flank + 3, a_t - 2, b_t + 3)


def _resolve_dock_pose(meta: dict, dock_pose):
    dm = compute_dock_meta(meta, dock_pose=dock_pose)
    return None if dm is None else (dm["x"], dm["y"], dm["yaw"])


def _dock_axis_views(arr, horiz: bool):
    if arr is None:
        return None
    return arr.T if horiz else arr


def _disp_shape_ok(display_arr, nav_shape: tuple) -> bool:
    return display_arr is None or display_arr.shape == nav_shape


def _dock_arrays_valid(nav_arr, display_arr, raw_arr, meta) -> bool:
    if nav_arr is None or raw_arr is None or not isinstance(meta, dict):
        return False
    return nav_arr.shape == raw_arr.shape and _disp_shape_ok(display_arr, nav_arr.shape)


def preserve_dock_bumpout(nav_arr: np.ndarray, display_arr: np.ndarray, raw_arr: np.ndarray, close_occ, meta: dict, dock_pose=None) -> bool:
    """Restore the charging-dock bump-out and re-open flanking unvisited shadow pockets."""
    if not _dock_arrays_valid(nav_arr, display_arr, raw_arr, meta):
        return False
    axis_p = resolve_dock_context(meta, nav_arr.shape, dock_pose, _resolve_dock_pose, _dock_axis_params)
    if axis_p is None:
        return False
    horiz, wdir, r_d, c_d, res = axis_p
    rv, cv = _dock_axis_views(raw_arr, horiz), resolve_close_occ_view(close_occ, raw_arr.shape, horiz)
    span = _find_dock_tower_span(rv, cv, r_d, c_d, wdir, res)
    if span is None:
        return False
    _apply_dock_tower_view(_dock_axis_views(nav_arr, horiz), _dock_axis_views(display_arr if display_arr is not None else nav_arr, horiz), rv, cv, span, wdir, res)
    return True


def build_island_mask(islands: list, shape: tuple, pad: int = 1, snapped_only: bool = True) -> np.ndarray:
    """Union of interior furniture island nav masks, optionally restricted to snapped rects."""
    mask = np.zeros(shape, dtype=bool)
    for info in filter(lambda i: island_ok_to_union(i, shape, snapped_only), islands or []):
        mask |= info["nav_mask"]
    return dilate_8_steps(mask, pad, dilate_8) if (pad > 0 and np.any(mask)) else mask


def _thin_wall_tab_ok(comp_len: int, max_d: int, span: int, has_close: bool, res: float) -> bool:
    eff_res = max(0.01, float(res))
    tab_ok = bool(has_close) and span <= max(4, int(round(0.06 / eff_res)))
    return tab_ok if eff_res < 0.015 else (tab_ok and max_d >= 2 and (comp_len / float(max_d)) <= 2.2)


def keep_thin_wall_comp(comp: list, ds: list, span: int, min_proj: int, max_thick: float, has_close: bool, res: float) -> bool:
    """Keep compact close-range cabinet end tabs and deep narrow partition stubs; drop shallow smears."""
    if not is_thin_wall_eligible(len(comp), min(ds), span, max_thick):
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
    return chatter_h_count(r0, r1, c0, c1, items, along_lim, _same_chatter_h) >= 3 or chatter_h_count(r0, r1, c0, c1, items, along_lim, _same_chatter_v) >= 3


def filter_thin_wall_smears(kept_comps: list, res: float) -> list:
    """Drop runs of >=3 collinear 1-px wall-chatter stubs while preserving isolated cabinet end tabs."""
    if len(kept_comps) < 3:
        return kept_comps
    along_lim = max(12, int(round(0.28 / max(0.01, float(res)))))
    metas = [(min(ys), max(ys), min(xs), max(xs), max_d) for ys, xs, max_d in kept_comps]
    return [kept_comps[i] for i, m in filter(lambda im: not _is_collinear_chatter(im[1], metas, along_lim), enumerate(metas))]


def _fill_1px_pinholes(mask: np.ndarray) -> np.ndarray:
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    n4 = p[:-2, 1:-1].astype(np.uint8) + p[2:, 1:-1].astype(np.uint8) + p[1:-1, :-2].astype(np.uint8) + p[1:-1, 2:].astype(np.uint8)
    return mask | (n4 >= 4)


def _denoise_preserve_corners(mask: np.ndarray) -> np.ndarray:
    """Remove isolated 1-pixel protrusions (<=1 cardinal neighbor) without beveling 90-deg corners."""
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    n4 = p[:-2, 1:-1].astype(np.uint8) + p[2:, 1:-1].astype(np.uint8) + p[1:-1, :-2].astype(np.uint8) + p[1:-1, 2:].astype(np.uint8)
    return mask & (n4 >= 2)
