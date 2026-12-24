#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Clean noisy SLAM occupancy grids into crisp enclosed floor envelopes."""

from collections import deque
import math
import os
import shutil

import numpy as np
from PIL import Image, ImageDraw

from grid_ops import _ndi, area_cells_for_m2
from map_furniture_layers import harmonize_twin_solid_islands, regularize_interior_island
from map_furniture_fit import wall_dist_8
from map_furniture_recognition import apply_unclaimed_wall_tabs, recognize_legged_furniture, split_thin_wall_keep
from map_glass_panels import align_glass_door_panels
from map_leg_cleanup import _extract_components_8conn, clean_leg_clusters
from map_polish import (
    _denoise_preserve_corners,
    _fill_1px_pinholes,
    build_island_mask,
    extract_wall_adjacent_legs,
    filter_thin_wall_smears,
    keep_thin_wall_comp,
    preserve_dock_bumpout,
)
from map_ray_prune import prune_ray_bleed_lobes
from map_wall_features import close_unvisited_wall_recesses, prune_wall_ghost_lines
from poly_regularize import (  # noqa: F401
    _dp_simplify_closed,
    _regularize_poly,
    _trace_boundary_polygons,
)


def _morph_np(mask: np.ndarray, r: int, cross: bool, dilate_op: bool) -> np.ndarray:
    h, w, cval = mask.shape[0], mask.shape[1], (not dilate_op)
    if cross:
        out = mask.copy()
        for _ in range(r):
            p = np.pad(out, 1, mode="constant", constant_values=cval)
            nb = (out, p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:])
            out = np.logical_or.reduce(nb) if dilate_op else np.logical_and.reduce(nb)
        return out
    padded, r2 = np.pad(mask, r, mode="constant", constant_values=cval), r * r
    sls = [padded[r + dy : r + dy + h, r + dx : r + dx + w] for dy in range(-r, r + 1) for dx in range(-r, r + 1) if dx * dx + dy * dy <= r2]
    return np.logical_or.reduce(sls) if dilate_op else np.logical_and.reduce(sls)


def _morph(mask: np.ndarray, radius: int, cross: bool, dilate_op: bool) -> np.ndarray:
    r = int(radius)
    if r <= 0:
        return mask.copy()
    if _ndi is not None:
        yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
        st = (np.abs(xx) + np.abs(yy) <= r) if cross else (xx * xx + yy * yy <= r * r)
        return _ndi.binary_dilation(mask, structure=st, border_value=0) if dilate_op else _ndi.binary_erosion(mask, structure=st, border_value=1)
    return _morph_np(mask, r, cross, dilate_op)


def _is_diagonal_edge(ax: float, ay: float, bx: float, by: float) -> bool:
    ang = abs(math.degrees(math.atan2(by - ay, bx - ax))) % 90.0
    return min(ang, 90.0 - ang) >= 14.0


def _wedge_geometry_ok(p_prev, t1, t2, p_next, resolution: float) -> bool:
    v1x, v1y = p_prev[0] - t1[0], p_prev[1] - t1[1]
    v2x, v2y = p_next[0] - t2[0], p_next[1] - t2[1]
    l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
    if l1 * resolution < 0.35 or l2 * resolution < 0.35 or max(l1, l2) * resolution > 1.35:
        return False
    if (-v1x) * v2y - (-v1y) * v2x >= 0:
        return False
    cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
    base_w = math.hypot(p_next[0] - p_prev[0], p_next[1] - p_prev[1]) * resolution
    diag = _is_diagonal_edge(p_prev[0], p_prev[1], t1[0], t1[1]) or _is_diagonal_edge(t2[0], t2[1], p_next[0], p_next[1])
    return diag and math.degrees(math.acos(cos_a)) <= 62.0 and base_w <= 0.65


def _check_door_wedge(pts: list, i: int, tip_span: int, resolution: float):
    n = len(pts)
    p_prev, t1, t2, p_next = pts[(i - 1) % n], pts[i], pts[(i + tip_span - 1) % n], pts[(i + tip_span) % n]
    if tip_span == 2 and math.hypot(t2[0] - t1[0], t2[1] - t1[1]) * resolution > 0.30:
        return None
    if _wedge_geometry_ok(p_prev, t1, t2, p_next, resolution):
        return [p_prev, t1, t2, p_next] if tip_span == 2 else [p_prev, t1, p_next]
    return None


def _find_wedge_pass(pts: list, resolution: float):
    n = len(pts)
    for tip_span in (1, 2):
        for i in range(n):
            wg = _check_door_wedge(pts, i, tip_span, resolution)
            if wg is not None:
                drop = {(i + k) % n for k in range(tip_span)}
                return wg, [p for idx, p in enumerate(pts) if idx not in drop]
    return None, pts


def _find_ajar_door_wedges(poly: list, resolution: float = 0.05) -> list:
    """Detect acute angled partial door wedges protruding into free floor so they can be opened."""
    pts = [tuple(map(float, p)) for p in poly]
    if len(pts) < 5:
        return []
    area2 = sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts)))
    if area2 < 0:
        pts.reverse()
    wedges = []
    while len(pts) >= 5:
        wg, pts = _find_wedge_pass(pts, resolution)
        if wg is None:
            break
        wedges.append(wg)
    return wedges


def _bfs_4conn(mask: np.ndarray, vis: np.ndarray, y0: int, x0: int) -> list:
    h, w = mask.shape
    q = deque([(y0, x0)])
    vis[y0, x0] = True
    comp = []
    while q:
        cy, cx = q.popleft()
        comp.append((cy, cx))
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not vis[ny, nx]:
                vis[ny, nx] = True
                q.append((ny, nx))
    return comp


def _largest_free_component(free: np.ndarray) -> np.ndarray:
    h, w = free.shape
    vis = np.zeros((h, w), dtype=bool)
    best_comp = []
    rs, cs = np.nonzero(free)
    for y0, x0 in zip(rs.tolist(), cs.tolist()):
        if not vis[y0, x0]:
            comp = _bfs_4conn(free, vis, y0, x0)
            if len(comp) > len(best_comp):
                best_comp = comp
    main_free = np.zeros((h, w), dtype=bool)
    if best_comp:
        by, bx = zip(*best_comp)
        main_free[list(by), list(bx)] = True
    return main_free


def _flood_exterior(main_free: np.ndarray) -> np.ndarray:
    h, w = main_free.shape
    ext = np.zeros((h, w), dtype=bool)
    not_free = ~main_free
    for y in (0, h - 1):
        for x in range(w):
            if not_free[y, x] and not ext[y, x]:
                _bfs_4conn(not_free, ext, y, x)
    for y in range(h):
        for x in (0, w - 1):
            if not_free[y, x] and not ext[y, x]:
                _bfs_4conn(not_free, ext, y, x)
    return ext


def _neighbors_8(cy: int, cx: int, h: int, w: int):
    for dy in (-1, 0, 1):
        ny = cy + dy
        if 0 <= ny < h:
            for dx in (-1, 0, 1):
                nx = cx + dx
                if (dy != 0 or dx != 0) and 0 <= nx < w:
                    yield ny, nx


def _collect_interior_blob(group_obs: np.ndarray, interior_obs: np.ndarray, unk: np.ndarray, occ: np.ndarray, vis: np.ndarray, y0: int, x0: int):
    h, w = group_obs.shape
    q = deque([(y0, x0)])
    vis[y0, x0] = True
    unk_pts, occ_pts = [], []
    while q:
        cy, cx = q.popleft()
        if interior_obs[cy, cx]:
            if unk[cy, cx]:
                unk_pts.append((cy, cx))
            if occ[cy, cx]:
                occ_pts.append((cy, cx))
        for ny, nx in _neighbors_8(cy, cx, h, w):
            if group_obs[ny, nx] and not vis[ny, nx]:
                vis[ny, nx] = True
                q.append((ny, nx))
    return unk_pts, occ_pts


def _stamp_leg_cluster(legs_mask: np.ndarray, inner_occ: list, resolution: float = 0.05):
    oys, oxs = zip(*inner_occ)
    if len(inner_occ) == 1 or float(resolution) < 0.035:
        legs_mask[list(oys), list(oxs)] = True
        return
    by0, by1, bx0, bx1 = int(min(oys)), int(max(oys)), int(min(oxs)), int(max(oxs))
    max_bbox = area_cells_for_m2(0.025, resolution, min_cells=4)
    if (by1 - by0 + 1) * (bx1 - bx0 + 1) <= max_bbox:
        legs_mask[by0 : by1 + 1, bx0 : bx1 + 1] = True
    else:
        legs_mask[list(oys), list(oxs)] = True


def _blob_has_close_occ(occ_pts: list, close_occ) -> bool:
    return close_occ is not None and any(bool(close_occ[cy, cx]) for cy, cx in occ_pts)


def _keep_inner_leg_occ(occ_pts: list, near_ext: np.ndarray, has_close: bool) -> list:
    if len(occ_pts) == 1 and not has_close:
        return [(cy, cx) for cy, cx in occ_pts if not near_ext[cy, cx]]
    return occ_pts


def _classify_single_blob(raw_arr: np.ndarray, unk_pts: list, occ_pts: list, near_ext: np.ndarray, nested_mask: np.ndarray, legs_mask: np.ndarray, islands_out: list, resolution: float = 0.05, close_occ=None, visited_mask=None) -> tuple:
    min_nested = area_cells_for_m2(0.04, resolution, min_cells=16)
    if len(unk_pts) >= min_nested or len(unk_pts) + len(occ_pts) >= min_nested:
        info = regularize_interior_island(raw_arr, unk_pts, occ_pts, resolution=resolution, visited_mask=visited_mask)
        nested_mask |= info["nav_mask"]
        islands_out.append(info)
        return 1, 0
    has_close = _blob_has_close_occ(occ_pts, close_occ)
    min_leg_occ = 1 if (float(resolution) >= 0.035 or has_close) else 2
    inner_occ = _keep_inner_leg_occ(occ_pts, near_ext, has_close) if len(occ_pts) >= min_leg_occ else []
    if len(inner_occ) >= min_leg_occ:
        _stamp_leg_cluster(legs_mask, inner_occ, resolution=resolution)
        return 0, 1
    return 0, 0


def _classify_interior_components(raw_arr: np.ndarray, main_free: np.ndarray, ext: np.ndarray, unk: np.ndarray, occ: np.ndarray, resolution: float = 0.05, close_occ=None, visited_mask=None):
    h, w = main_free.shape
    near_ext = _morph(ext, 2, True, True)
    interior_obs = (~main_free) & (~ext)
    # Close 1-px dropout gaps at 1 cm/px without fusing detached features at >=2 cm/px.
    group_obs = _morph(_morph(interior_obs, 1, True, True), 1, True, False) if resolution < 0.015 else interior_obs
    vis = np.zeros((h, w), dtype=bool)
    nested_mask = np.zeros((h, w), dtype=bool)
    legs_mask = np.zeros((h, w), dtype=bool)
    islands_out = []
    nested_count = leg_clusters = 0
    irs, ics = np.nonzero(interior_obs)
    for y0, x0 in zip(irs.tolist(), ics.tolist()):
        if vis[y0, x0]:
            continue
        unk_pts, occ_pts = _collect_interior_blob(group_obs, interior_obs, unk, occ, vis, y0, x0)
        dn, dl = _classify_single_blob(raw_arr, unk_pts, occ_pts, near_ext, nested_mask, legs_mask, islands_out, resolution=resolution, close_occ=close_occ, visited_mask=visited_mask)
        nested_count += dn
        leg_clusters += dl
    return nested_mask, legs_mask, nested_count, leg_clusters, islands_out


def _open_ajar_doors(floor_env_clean: np.ndarray, env_poly0: list, resolution: float) -> tuple:
    eps_door = max(1.5, 0.095 / max(0.01, float(resolution)))
    wedges = _find_ajar_door_wedges(_dp_simplify_closed(env_poly0, eps=eps_door), resolution=resolution)
    if not wedges:
        return floor_env_clean, 0, np.zeros_like(floor_env_clean, dtype=bool)
    w_im = Image.fromarray((floor_env_clean.astype(np.uint8) * 255), mode="L")
    m_im = Image.new("L", (floor_env_clean.shape[1], floor_env_clean.shape[0]), 0)
    w_draw, m_draw = ImageDraw.Draw(w_im), ImageDraw.Draw(m_im)
    for wg in wedges:
        pts_i = [(int(round(px)), int(round(py))) for px, py in wg]
        w_draw.polygon(pts_i, fill=255)
        m_draw.polygon(pts_i, fill=255)
    opened = np.array(w_im, dtype=np.uint8) > 127
    wedge_mask = np.array(m_im, dtype=np.uint8) > 127
    return _morph(_morph(opened, 1, False, True), 1, False, False), len(wedges), wedge_mask


def _scale_poly_2x(poly: list) -> list:
    return [(int(round(px * 2)), int(round(py * 2))) for px, py in poly]


def _keep_thin_wall_comp(comp: list, ds: list, span: int, min_proj: int, max_thick: float, has_close: bool, res: float) -> bool:
    return keep_thin_wall_comp(comp, ds, span, min_proj, max_thick, has_close, res)


def _eval_thin_wall_comp(comp: list, dist: np.ndarray, close_occ, min_proj: int, max_thick: float, res: float):
    ys, xs = zip(*comp)
    ds = [int(dist[y, x]) for y, x in comp]
    span = max(max(ys) - min(ys) + 1, max(xs) - min(xs) + 1)
    has_close = _blob_has_close_occ(comp, close_occ)
    return (ys, xs, max(ds)) if keep_thin_wall_comp(comp, ds, span, min_proj, max_thick, has_close, res) else None


def _preserve_thin_wall_features(raw_occ: np.ndarray, nav_free: np.ndarray, resolution: float = 0.05, close_occ=None, exclude_mask=None) -> np.ndarray:
    """Restore wall-attached thin raw occupied protrusions (incl. 4x1 cm cabinet ends)."""
    clipped = raw_occ & nav_free & (~exclude_mask) if (exclude_mask is not None and exclude_mask.shape == raw_occ.shape) else (raw_occ & nav_free)
    if not np.any(clipped):
        return np.zeros_like(raw_occ, dtype=bool)
    res = max(0.01, float(resolution))
    min_proj, max_thick = max(2, int(round(0.08 / res))), max(2.2, 0.08 / res)
    dist, vis, keep = wall_dist_8(nav_free, min_proj), np.zeros(raw_occ.shape, dtype=bool), np.zeros(raw_occ.shape, dtype=bool)
    kept_comps = []
    rs, cs = np.nonzero(clipped)
    for y0, x0 in zip(rs.tolist(), cs.tolist()):
        if not vis[y0, x0] and (ev := _eval_thin_wall_comp(_bfs_4conn(clipped, vis, y0, x0), dist, close_occ, min_proj, max_thick, res)) is not None:
            kept_comps.append(ev)
    for ys, xs, _md in filter_thin_wall_smears(kept_comps, res):
        keep[list(ys), list(xs)] = True
    return keep


def _suppress_open_floor_noise(keep_occ: np.ndarray, nav_free: np.ndarray, removed_leg_noise, res: float) -> np.ndarray:
    if removed_leg_noise is None or not np.any(removed_leg_noise):
        return keep_occ
    rs, cs = np.nonzero(removed_leg_noise)
    pad = max(1, int(round(0.04 / res)))
    h, w = nav_free.shape
    r0, r1 = max(0, int(rs.min()) - pad), min(h, int(rs.max()) + pad + 1)
    c0, c1 = max(0, int(cs.min()) - pad), min(w, int(cs.max()) + pad + 1)
    near_wall = _morph(~nav_free[r0:r1, c0:c1], pad, True, True)
    keep_occ[r0:r1, c0:c1] &= ~(removed_leg_noise[r0:r1, c0:c1] & (~near_wall))
    return keep_occ


def _build_denoised_lidar_layer(arr: np.ndarray, nav_arr: np.ndarray, legs_mask: np.ndarray, raw_occ_clean: np.ndarray, close_occ, resolution: float, removed_leg_noise=None) -> np.ndarray:
    """Build true denoised LiDAR layer keeping real legs, shelf hits, and near-wall reflections."""
    res = max(0.01, float(resolution))
    lidar = np.full(arr.shape, 205, dtype=np.uint8)
    nav_free = nav_arr == 254
    lidar[nav_free] = 254
    near_r = max(1, int(round(0.06 / res)))
    near_nav = _morph(nav_free, near_r, True, True)
    occ = raw_occ_clean & near_nav
    p = np.pad(occ.astype(np.uint8), 1, mode="constant", constant_values=0)
    n8 = p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] + p[1:-1, :-2] + p[1:-1, 2:] + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
    keep_occ = _suppress_open_floor_noise(occ & (n8 > 0), nav_free, removed_leg_noise, res)
    if close_occ is not None:
        keep_occ |= occ & close_occ
    raw_kept_legs = legs_mask & near_nav
    if removed_leg_noise is not None and np.any(removed_leg_noise):
        raw_kept_legs &= ~removed_leg_noise
    lidar[keep_occ | raw_kept_legs] = 0
    return lidar


def _dilate_8_bool(mask: np.ndarray) -> np.ndarray:
    p8 = np.pad(mask, 1, mode="constant", constant_values=False)
    return p8[:-2, 1:-1] | p8[2:, 1:-1] | p8[1:-1, :-2] | p8[1:-1, 2:] | p8[:-2, :-2] | p8[:-2, 2:] | p8[2:, :-2] | p8[2:, 2:]


def _draw_nav_base(h: int, w: int, outer_poly: list, ext_holes, nested_mask: np.ndarray, res: float) -> np.ndarray:
    clean_im = Image.new("L", (w * 2, h * 2), 205)
    draw = ImageDraw.Draw(clean_im)
    if len(outer_poly) >= 3:
        draw.polygon(_scale_poly_2x(outer_poly), fill=254)
    for hp in (ext_holes or ()):
        if len(hp) >= 3:
            draw.polygon(_scale_poly_2x(hp), fill=205)
    for fp in _trace_boundary_polygons(nested_mask):
        sfp = _regularize_poly(fp, tol_deg=15.0, resolution=res)
        if len(sfp) >= 3:
            draw.polygon(_scale_poly_2x(sfp), fill=205)
    nav_arr = np.array(clean_im, dtype=np.uint8)[1::2, 1::2].copy()
    nav_free = nav_arr == 254
    nav_arr[(~nav_free) & _dilate_8_bool(nav_free)] = 0
    return nav_arr


def _rasterize_clean_layers(h: int, w: int, outer_poly: list, nested_mask: np.ndarray, legs_mask: np.ndarray, resolution: float = 0.05, raw_occ: np.ndarray = None, close_occ=None, island_mask=None, ext_holes=None, meta=None) -> tuple:
    nav_arr = _draw_nav_base(h, w, outer_poly, ext_holes, nested_mask, resolution)
    nav_free, tab_keep = (nav_arr == 254), np.zeros((h, w), dtype=bool)
    if raw_occ is not None:
        deep_keep, tab_keep = split_thin_wall_keep(_preserve_thin_wall_features(raw_occ, nav_free, resolution=resolution, close_occ=close_occ, exclude_mask=island_mask), nav_free, resolution)
        nav_arr[deep_keep] = 0
        nav_free = nav_arr == 254
        legs_mask = legs_mask | extract_wall_adjacent_legs(raw_occ, nav_free, close_occ, island_mask, deep_keep, resolution)
    display_arr = nav_arr.copy()
    clean_legs, removed_leg_noise, _lc = clean_leg_clusters(legs_mask, nav_free, resolution, close_occ=close_occ)
    kept_legs, outlines, dropped_recog = recognize_legged_furniture(clean_legs, nav_arr, resolution, meta=meta, close_occ=close_occ, return_dropped=True, island_mask=island_mask)
    apply_unclaimed_wall_tabs(nav_arr, display_arr, tab_keep, kept_legs | (legs_mask & (~dropped_recog)), outlines)
    removed_leg_noise |= dropped_recog
    display_arr[kept_legs] = 0
    leg_count = int(sum(o["matched_legs"] for o in outlines)) if outlines else len(_extract_components_8conn(kept_legs))
    return nav_arr, display_arr, int(np.count_nonzero(nav_arr == 254)), legs_mask & (~dropped_recog), removed_leg_noise, leg_count, outlines


def _diag_or_base(outer_poly: list) -> int:
    return sum(
        1 for i in range(len(outer_poly))
        if outer_poly[i][0] != outer_poly[(i + 1) % len(outer_poly)][0]
        and outer_poly[i][1] != outer_poly[(i + 1) % len(outer_poly)][1]
    )


def _mask_raw_occ_clean(occ, wedge_mask, pruned_out, main_free, valid_close, res: float) -> np.ndarray:
    if not (np.any(wedge_mask) or np.any(pruned_out)):
        return occ
    pruned_blk = _morph(pruned_out, max(1, int(round(0.04 / max(0.01, res)))), True, True)
    if valid_close is not None:
        pruned_blk = pruned_blk & (~(valid_close & _morph(main_free, 1, True, True)))
    return occ & (~wedge_mask) & (~pruned_blk)


def _prep_floor_envelope(main_free, ext, occ, res, valid_close, valid_vis, valid_bumper, pruned_out):
    ghost = prune_wall_ghost_lines(occ, main_free, ext, res, valid_vis)
    ext, main_free, occ = (ext & (~ghost), main_free | ghost, occ & (~ghost)) if np.any(ghost) else (ext, main_free, occ)
    main_free, ext2, _closed = close_unvisited_wall_recesses(main_free, ext, occ, valid_close, valid_vis, res, bumper_mask=valid_bumper)
    occ_for_lidar = occ
    trimmed = ext & (~ext2)
    occ = (occ & (~trimmed)) if np.any(trimmed) else occ.copy()
    floor_env = _denoise_preserve_corners(_fill_1px_pinholes(~ext2))
    align_glass_door_panels(floor_env, pruned_out, valid_close, valid_vis, occ, res)
    return main_free, ext2, occ, occ_for_lidar, floor_env


def _finalize_reconstruct(arr, res, free, occ, unk, free_before, prune_stats, spec_bar, pruned_out, main_free, ext, valid_close, valid_vis, valid_bumper=None, meta=None, dock_pose=None):
    h, w, orig_mf = arr.shape[0], arr.shape[1], main_free
    main_free, ext, occ, occ_for_lidar, floor_env = _prep_floor_envelope(main_free, ext, occ, res, valid_close, valid_vis, valid_bumper, pruned_out)
    env_polys0 = _trace_boundary_polygons(floor_env)
    if not env_polys0:
        return {"nav": arr.copy(), "display": arr.copy(), "lidar": arr.copy(), "islands": [], "furniture_outlines": [], "specular_mask": spec_bar, "stats": {"nested_furniture_count": 0, "leg_clusters": 0, "ajar_doors_opened": 0, "outer_verts": 0, "diag_edges": 0, "free_cells_before": free_before, "free_cells_after": free_before, **prune_stats}}
    env_polys0.sort(key=len, reverse=True)
    floor_env, doors_opened, wedge_mask = _open_ajar_doors(floor_env, env_polys0[0], res)
    env_polys = sorted(_trace_boundary_polygons(floor_env), key=len, reverse=True)
    outer_poly = _regularize_poly(env_polys[0], tol_deg=15.0, resolution=res)
    ext_holes = [_regularize_poly(hp, tol_deg=15.0, resolution=res) for hp in env_polys[1:] if len(hp) >= 4]
    nested_mask, legs_mask, nested_count, _leg_clusters, islands = _classify_interior_components(arr, main_free, ext, unk, occ, resolution=res, close_occ=valid_close, visited_mask=valid_vis)
    nested_mask = build_island_mask(islands, arr.shape, pad=0, snapped_only=False) if harmonize_twin_solid_islands(islands, arr, res, visited_mask=valid_vis) else nested_mask
    island_mask = build_island_mask(islands, arr.shape, pad=1, snapped_only=False)
    raw_occ_clean = _mask_raw_occ_clean(occ, wedge_mask, pruned_out, orig_mf & main_free, valid_close, res)
    raw_lidar_clean = _mask_raw_occ_clean(occ_for_lidar, wedge_mask, pruned_out, orig_mf & main_free, valid_close, res)
    nav_arr, display_arr, free_after, kept_legs, removed_leg_noise, clean_leg_count, outlines = _rasterize_clean_layers(h, w, outer_poly, nested_mask, legs_mask, resolution=res, raw_occ=raw_occ_clean, close_occ=valid_close, island_mask=island_mask, ext_holes=ext_holes, meta=meta)
    free_after = int(np.count_nonzero(nav_arr == 254)) if (meta is not None and preserve_dock_bumpout(nav_arr, display_arr, arr, valid_close, meta, dock_pose=dock_pose)) else free_after
    lidar_arr = _build_denoised_lidar_layer(arr, nav_arr, kept_legs, raw_lidar_clean, valid_close, res, removed_leg_noise=removed_leg_noise)
    return {"nav": nav_arr, "display": display_arr, "lidar": lidar_arr, "islands": islands, "furniture_outlines": outlines, "specular_mask": spec_bar, "stats": {"nested_furniture_count": nested_count, "leg_clusters": clean_leg_count, "furniture_outlines": len(outlines), "ajar_doors_opened": doors_opened, "outer_verts": len(outer_poly), "diag_edges": _diag_or_base(outer_poly), "free_cells_before": free_before, "free_cells_after": free_after, **prune_stats}}


def _run_reconstruct(arr: np.ndarray, resolution: float = 0.05, close_occ=None, visited_mask=None, bumper_mask=None, meta=None, dock_pose=None) -> dict:
    res = max(0.01, float(resolution))
    free, occ, unk = arr >= 230, arr < 100, (arr >= 100) & (arr < 230)
    free_before = int(np.count_nonzero(free))
    if free_before == 0:
        return {"nav": arr.copy(), "display": arr.copy(), "lidar": arr.copy(), "islands": [], "furniture_outlines": [], "specular_mask": np.zeros_like(free), "stats": {"nested_furniture_count": 0, "leg_clusters": 0, "ajar_doors_opened": 0, "outer_verts": 0, "diag_edges": 0, "free_cells_before": 0, "free_cells_after": 0, "pruned_bleed_cells": 0, "pruned_lobes": 0}}
    valid_vis = visited_mask if (visited_mask is not None and visited_mask.shape == arr.shape) else None
    valid_close = close_occ if (close_occ is not None and close_occ.shape == arr.shape) else None
    valid_bumper = bumper_mask if (bumper_mask is not None and bumper_mask.shape == arr.shape) else None
    pruned_free, spec_bar, prune_stats = prune_ray_bleed_lobes(arr, resolution=res, visited_mask=valid_vis)
    main_free = pruned_free if np.any(pruned_free) else _largest_free_component(free)
    return _finalize_reconstruct(arr, res, free, occ, unk, free_before, prune_stats, spec_bar, free & (~main_free), main_free, _flood_exterior(main_free), valid_close, valid_vis, valid_bumper, meta=meta, dock_pose=dock_pose)


def reconstruct_multilayer_maps(raw_arr: np.ndarray, resolution: float = 0.05, close_occ=None, visited_mask=None, aux_layers=None, bumper_mask=None, meta=None, dock_pose=None) -> dict:
    """Reconstruct nav, display, lidar, furniture islands, and specular barrier masks from raw SLAM."""
    aux = aux_layers or {}
    eff_bumper = bumper_mask if bumper_mask is not None else aux.get("bumper_mask")
    return _run_reconstruct(raw_arr, resolution=resolution, close_occ=(close_occ if close_occ is not None else aux.get("close_occ")), visited_mask=(visited_mask if visited_mask is not None else aux.get("visited")), bumper_mask=eff_bumper, meta=meta, dock_pose=dock_pose)


def clean_occupancy_map_layers(arr: np.ndarray, resolution: float = 0.05, close_occ=None, visited_mask=None) -> tuple:
    """Reconstruct crisp enclosed navigation map plus visual display map with furniture legs."""
    out = _run_reconstruct(arr, resolution=resolution, close_occ=close_occ, visited_mask=visited_mask)
    return out["nav"], out["display"], out["stats"]


def clean_occupancy_map(arr: np.ndarray, resolution: float = 0.05) -> tuple:
    """Backward-compatible wrapper returning (nav_arr, stats)."""
    nav_arr, _display_arr, stats = clean_occupancy_map_layers(arr, resolution=resolution)
    return nav_arr, stats


def clean_map_file(map_pgm: str, raw_backup_pgm: str, resolution: float = 0.05, display_pgm: str = None) -> dict:
    """Clean map_pgm (and display_pgm) idempotently from raw_backup_pgm."""
    if not os.path.exists(map_pgm) and not os.path.exists(raw_backup_pgm):
        return {"success": False, "message": "No map file found"}
    if not os.path.exists(raw_backup_pgm) and os.path.exists(map_pgm):
        tmp_raw = f"{raw_backup_pgm}.tmp.{os.getpid()}.pgm"
        shutil.copy2(map_pgm, tmp_raw)
        os.replace(tmp_raw, raw_backup_pgm)
    src_path = raw_backup_pgm if os.path.exists(raw_backup_pgm) else map_pgm
    with Image.open(src_path) as im:
        arr = np.array(im.convert("L"), dtype=np.uint8)
    nav_arr, display_arr, stats = clean_occupancy_map_layers(arr, resolution=float(resolution))
    tmp_out = f"{map_pgm}.tmp.{os.getpid()}.pgm"
    Image.fromarray(nav_arr, mode="L").save(tmp_out, format="PPM")
    os.replace(tmp_out, map_pgm)
    disp_target = display_pgm or os.path.join(os.path.dirname(map_pgm), "map_display.pgm")
    tmp_disp = f"{disp_target}.tmp.{os.getpid()}.pgm"
    Image.fromarray(display_arr, mode="L").save(tmp_disp, format="PPM")
    os.replace(tmp_disp, disp_target)
    return {"success": True, **stats}
