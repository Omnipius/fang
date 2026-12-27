# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat zero-nesting helpers for room_partition (CC<=5, NEST_PEN=0)."""

import math
import numpy as np


def enqueue_4_if_open(mask: np.ndarray, vis: np.ndarray, q, ny: int, nx: int, h: int, w: int, val: bool) -> None:
    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not vis[ny, nx]:
        vis[ny, nx] = val
        q.append((ny, nx))


def maybe_pick_larger_comp(best: list, free: np.ndarray, vis: np.ndarray, y0: int, x0: int, bfs_fn) -> list:
    if vis[y0, x0]:
        return best
    comp = bfs_fn(free, vis, y0, x0)
    return comp if len(comp) > len(best) else best


def seg_ang_diff_ok(ang: float, q0, q1) -> bool:
    q_ang = math.atan2(q1[1] - q0[1], q1[0] - q0[0]) % math.pi
    d_ang = abs(ang - q_ang)
    return min(d_ang, math.pi - d_ang) < math.radians(18.0)


def seg_dup_of(mx: float, my: float, ang: float, q0, q1) -> bool:
    return seg_ang_diff_ok(ang, q0, q1) and math.hypot(mx - 0.5 * (q0[0] + q1[0]), my - 0.5 * (q0[1] + q1[1])) < 0.45


def is_seg_dedup_new(p0, p1, dedup: list) -> bool:
    mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
    ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0]) % math.pi
    return not any(seg_dup_of(mx, my, ang, q0, q1) for q0, q1 in dedup)


def anchor_xy_from_mask(mask: np.ndarray, h: int, ox: float, oy: float, res: float, rc2w_fn):
    rys, rxs = np.nonzero(mask)
    if len(rys) == 0:
        return None
    cen_r, cen_c = float(rys.mean()), float(rxs.mean())
    best_i = int(np.argmin((rys - cen_r) ** 2 + (rxs - cen_c) ** 2))
    return (cen_r, cen_c, rc2w_fn(cen_r, cen_c, h, ox, oy, res), rc2w_fn(int(rys[best_i]), int(rxs[best_i]), h, ox, oy, res), len(rys))


def build_one_room_obj(mask: np.ndarray, h: int, ox: float, oy: float, res: float, rc2w_fn, trace_fn, dp_fn):
    anc = anchor_xy_from_mask(mask, h, ox, oy, res, rc2w_fn)
    if anc is None:
        return None
    polys = trace_fn(mask)
    if not polys:
        return None
    polys.sort(key=len, reverse=True)
    world_poly = [rc2w_fn(py - 0.5, px - 0.5, h, ox, oy, res) for px, py in dp_fn(polys[0], eps=max(0.5, 0.025 / max(0.01, res)))]
    if len(world_poly) < 3:
        return None
    return {"mask": mask, "sort_key": (anc[2][1], anc[2][0]), "label_xy": anc[3], "area_m2": round(anc[4] * res * res, 2), "polygon": world_poly}


def append_if_some_obj(objs: list, obj) -> None:
    if obj is not None:
        objs.append(obj)


def expand_lbl_nbr(label_grid: np.ndarray, main_free: np.ndarray, seeds, cid: int, ny: int, nx: int, h: int, w: int) -> None:
    if 0 <= ny < h and 0 <= nx < w and main_free[ny, nx] and label_grid[ny, nx] == -1:
        label_grid[ny, nx] = cid
        seeds.append((ny, nx))


def is_open_unlabeled(main_free: np.ndarray, label_grid: np.ndarray, ny: int, nx: int, h: int, w: int) -> bool:
    return 0 <= ny < h and 0 <= nx < w and bool(main_free[ny, nx]) and int(label_grid[ny, nx]) == -1


def paint_comp_label(label_grid: np.ndarray, cid: int, comp: list) -> None:
    for cy, cx in comp:
        label_grid[cy, cx] = cid


def div_step_free(main_free: np.ndarray, rr: int, cc: int, h: int, w: int) -> bool:
    return 0 <= rr < h and 0 <= cc < w and bool(main_free[rr, cc])


def _is_finite_xy(pt) -> bool:
    from zones_meta_helpers import valid_centroid_pt
    return valid_centroid_pt(pt) is not None


def _valid_pts_list(obj, key: str, min_len: int) -> list:
    raw = obj.get(key) if isinstance(obj, dict) else None
    if not isinstance(raw, list):
        return []
    valid = list(filter(_is_finite_xy, raw))
    return valid if len(valid) >= min_len else []


def _divider_pts_if_valid(d) -> list:
    return _valid_pts_list(d, "points", 2)


def _divider_rcs_if_valid(d, h: int, w: int, ox: float, oy: float, res: float, w2rc_fn) -> list:
    pts = _divider_pts_if_valid(d)
    if not pts:
        return []
    rcs = [w2rc_fn(p[0], p[1], h, ox, oy, res) for p in pts]
    return [] if any(rc is None for rc in rcs) else rcs


def base_mask_for_divider(d: dict, h: int, w: int, ox: float, oy: float, res: float, div_w: int, w2rc_fn, draw_fn):
    rcs = _divider_rcs_if_valid(d, h, w, ox, oy, res, w2rc_fn)
    return draw_fn(w, h, [(c, r) for r, c in rcs], div_w) if rcs else None


def raster_one_divider(idx: int, d: dict, main_free: np.ndarray, div_bases: list, draw, h: int, w: int, ox: float, oy: float, res: float, div_w: int, max_ext: int, w2rc_fn, ext_fn, draw_fn) -> None:
    px_pts = _divider_rcs_if_valid(d, h, w, ox, oy, res, w2rc_fn)
    if not px_pts:
        return
    px_pts[0] = ext_fn(px_pts[0], px_pts[1], main_free, div_bases, idx, max_steps=max_ext)
    px_pts[-1] = ext_fn(px_pts[-1], px_pts[-2], main_free, div_bases, idx, max_steps=max_ext)
    ext_pts = [(c, r) for r, c in px_pts]
    draw.line(ext_pts, fill=255, width=div_w)
    div_bases[idx] = draw_fn(w, h, ext_pts, div_w)


def migrate_one_zone(z: dict, labels: list, raw_segs: list, f_rs, f_cs, main_free: np.ndarray, meta: dict, slugify_fn, mk_lbl_fn, col_runs_fn) -> None:
    poly = _valid_pts_list(z, "polygon", 3)
    if not poly:
        return
    labels.append(mk_lbl_fn({**z, "polygon": poly}, len(labels), f_rs, f_cs, main_free, meta, slugify_fn))
    raw_segs.extend(col_runs_fn(poly, main_free, meta))


def sample_edge_step(k: int, steps: int, ax: float, ay: float, bx: float, by: float, h: int, w: int, ox: float, oy: float, res: float, main_free: np.ndarray, run_start, runs: list, w2rc_fn, step_fn):
    t = k / float(steps)
    wx, wy = ax + t * (bx - ax), ay + t * (by - ay)
    rc = w2rc_fn(wx, wy, h, ox, oy, res)
    inside = rc is not None and 0 <= rc[0] < h and 0 <= rc[1] < w and bool(main_free[rc[0], rc[1]])
    prev_xy = (ax + (k - 1) / float(steps) * (bx - ax), ay + (k - 1) / float(steps) * (by - ay))
    return step_fn(inside, run_start, wx, wy, prev_xy, runs)


def room_comp_seed(part_floor: np.ndarray, vis: np.ndarray, y0: int, x0: int, bfs_fn):
    if vis[y0, x0]:
        return None
    return bfs_fn(part_floor, vis, y0, x0)
