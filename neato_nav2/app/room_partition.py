# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Floor partitioning helpers for ZonesManager room decomposition and legacy migration."""

from collections import deque
import math
import os

import numpy as np
from PIL import Image, ImageDraw

from grid_ops import area_cells_for_m2, cells_for_m
from map_cleaner import _dp_simplify_closed, _trace_boundary_polygons

ROOM_PALETTE = ["#38bdf8", "#818cf8", "#34d399", "#fbbf24", "#f472b6", "#22d3ee", "#fb923c"]


def _w2rc(wx: float, wy: float, h: int, ox: float, oy: float, res: float) -> tuple:
    return (h - 1 - int(round((float(wy) - oy) / res)), int(round((float(wx) - ox) / res)))


def _rc2w(r: float, c: float, h: int, ox: float, oy: float, res: float) -> list:
    return [round(ox + float(c) * res, 3), round(oy + (h - 1 - float(r)) * res, 3)]


def _bfs_4conn(mask: np.ndarray, vis: np.ndarray, y0: int, x0: int, val: bool = True) -> list:
    h, w = mask.shape
    q = deque([(y0, x0)])
    vis[y0, x0] = val
    comp = []
    while q:
        cy, cx = q.popleft()
        comp.append((cy, cx))
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not vis[ny, nx]:
                vis[ny, nx] = val
                q.append((ny, nx))
    return comp


def _largest_free_component(free: np.ndarray) -> np.ndarray:
    h, w = free.shape
    vis = np.zeros((h, w), dtype=bool)
    best = []
    rs, cs = np.nonzero(free)
    for y0, x0 in zip(rs.tolist(), cs.tolist()):
        if not vis[y0, x0]:
            comp = _bfs_4conn(free, vis, y0, x0)
            if len(comp) > len(best):
                best = comp
    out = np.zeros((h, w), dtype=bool)
    if best:
        by, bx = zip(*best)
        out[list(by), list(bx)] = True
    return out


def _append_run_if_long(runs: list, p0: tuple, p1: tuple):
    if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) >= 0.40:
        runs.append(([round(p0[0], 3), round(p0[1], 3)], [round(p1[0], 3), round(p1[1], 3)]))


def _step_inside_state(inside: bool, run_start, wx: float, wy: float, prev_xy: tuple, runs: list):
    if inside and run_start is None:
        return (wx, wy)
    if (not inside) and run_start is not None:
        _append_run_if_long(runs, run_start, prev_xy)
        return None
    return run_start


def _sample_edge_inside_runs(ax: float, ay: float, bx: float, by: float, main_free: np.ndarray, meta: dict) -> list:
    h, w = main_free.shape
    res, ox, oy = float(meta["resolution"]), float(meta["origin"][0]), float(meta["origin"][1])
    seg_len = math.hypot(bx - ax, by - ay)
    if seg_len < 0.35:
        return []
    steps = max(4, int(math.ceil(seg_len / (res * 0.5))))
    runs, run_start = [], None
    for k in range(steps + 1):
        t = k / float(steps)
        wx, wy = ax + t * (bx - ax), ay + t * (by - ay)
        r, c = _w2rc(wx, wy, h, ox, oy, res)
        inside = 0 <= r < h and 0 <= c < w and bool(main_free[r, c])
        prev_xy = (ax + (k - 1) / float(steps) * (bx - ax), ay + (k - 1) / float(steps) * (by - ay))
        run_start = _step_inside_state(inside, run_start, wx, wy, prev_xy, runs)
    if run_start is not None:
        _append_run_if_long(runs, run_start, (bx, by))
    return runs


def _dedup_segments(raw_segs: list) -> list:
    dedup = []
    for p0, p1 in raw_segs:
        mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
        ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0]) % math.pi
        if not any(
            min(abs(ang - (math.atan2(q1[1] - q0[1], q1[0] - q0[0]) % math.pi)),
                math.pi - abs(ang - (math.atan2(q1[1] - q0[1], q1[0] - q0[0]) % math.pi))) < math.radians(18.0)
            and math.hypot(mx - 0.5 * (q0[0] + q1[0]), my - 0.5 * (q0[1] + q1[1])) < 0.45
            for q0, q1 in dedup
        ):
            dedup.append([p0, p1])
    return dedup


def _make_legacy_label(z: dict, idx: int, f_rs, f_cs, main_free: np.ndarray, meta: dict, slugify_fn) -> dict:
    h = main_free.shape[0]
    res, ox, oy = float(meta["resolution"]), float(meta["origin"][0]), float(meta["origin"][1])
    poly = z["polygon"]
    cx = sum(float(p[0]) for p in poly) / len(poly)
    cy = sum(float(p[1]) for p in poly) / len(poly)
    best_i = int(np.argmin((f_rs - (h - 1 - (cy - oy) / res)) ** 2 + (f_cs - ((cx - ox) / res)) ** 2))
    return {
        "id": z.get("id") or slugify_fn(z.get("name", "room"), "room"),
        "name": z.get("name") or "Room",
        "color": z.get("color") or ROOM_PALETTE[idx % len(ROOM_PALETTE)],
        "anchor": _rc2w(int(f_rs[best_i]), int(f_cs[best_i]), h, ox, oy, res),
    }


def _collect_poly_divider_runs(poly: list, main_free: np.ndarray, meta: dict) -> list:
    runs = []
    for i in range(len(poly)):
        p0, p1 = poly[i], poly[(i + 1) % len(poly)]
        runs.extend(_sample_edge_inside_runs(float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]), main_free, meta))
    return runs


def migrate_legacy_dividers(data: dict, main_free: np.ndarray, meta: dict, slugify_fn):
    """Convert legacy rectangle zones into initial room labels and wall-to-wall dividers once."""
    f_rs, f_cs = np.nonzero(main_free)
    if len(f_rs) == 0:
        return
    labels, raw_segs = [], []
    for z in data.get("cleaning_zones") or []:
        poly = z.get("polygon") or []
        if len(poly) < 3:
            continue
        labels.append(_make_legacy_label(z, len(labels), f_rs, f_cs, main_free, meta, slugify_fn))
        raw_segs.extend(_collect_poly_divider_runs(poly, main_free, meta))
    data["room_labels"] = labels
    data["room_dividers"] = [{"id": f"div_{idx + 1}", "points": seg} for idx, seg in enumerate(_dedup_segments(raw_segs))]


def _hits_other_divider(rr: int, cc: int, div_bases: list, skip_idx: int) -> bool:
    return any(j != skip_idx and b is not None and b[rr, cc] for j, b in enumerate(div_bases))


def _extend_endpoint(pt: tuple, prev_pt: tuple, main_free: np.ndarray, div_bases: list, skip_idx: int, max_steps: int = 30) -> tuple:
    h, w = main_free.shape
    dr, dc = pt[0] - prev_pt[0], pt[1] - prev_pt[1]
    ll = math.hypot(dr, dc)
    if ll <= 1e-6:
        return pt
    ur, uc, sr, sc = dr / ll, dc / ll, float(pt[0]), float(pt[1])
    for _ in range(max_steps):
        rr, cc = int(round(sr)), int(round(sc))
        if not (0 <= rr < h and 0 <= cc < w and main_free[rr, cc]) or _hits_other_divider(rr, cc, div_bases, skip_idx):
            break
        sr += ur
        sc += uc
    return (int(round(sr)), int(round(sc)))


def _draw_line_mask(w: int, h: int, pts: list, width: int) -> np.ndarray:
    img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(img).line(pts, fill=255, width=width)
    return np.array(img, dtype=np.uint8) > 0


def _divider_base_masks(dividers: list, h: int, w: int, ox: float, oy: float, res: float, div_w: int) -> list:
    bases = []
    for d in dividers:
        pts = d.get("points") or []
        if len(pts) < 2:
            bases.append(None)
            continue
        rcs = [_w2rc(p[0], p[1], h, ox, oy, res) for p in pts]
        bases.append(_draw_line_mask(w, h, [(c, r) for r, c in rcs], div_w))
    return bases


def _rasterize_divider_mask(main_free: np.ndarray, dividers: list, meta: dict) -> np.ndarray:
    h, w = main_free.shape
    res, ox, oy = float(meta["resolution"]), float(meta["origin"][0]), float(meta["origin"][1])
    div_w, max_ext = max(2, cells_for_m(0.06, res)), cells_for_m(1.5, res, min_cells=30)
    div_bases = _divider_base_masks(dividers, h, w, ox, oy, res, div_w)
    div_img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(div_img)
    for idx, d in enumerate(dividers):
        pts = d.get("points") or []
        if len(pts) < 2:
            continue
        px_pts = [_w2rc(p[0], p[1], h, ox, oy, res) for p in pts]
        px_pts[0] = _extend_endpoint(px_pts[0], px_pts[1], main_free, div_bases, idx, max_steps=max_ext)
        px_pts[-1] = _extend_endpoint(px_pts[-1], px_pts[-2], main_free, div_bases, idx, max_steps=max_ext)
        ext_pts = [(c, r) for r, c in px_pts]
        draw.line(ext_pts, fill=255, width=div_w)
        div_bases[idx] = _draw_line_mask(w, h, ext_pts, div_w)
    return np.array(div_img, dtype=np.uint8) > 0


def _expand_room_labels(label_grid: np.ndarray, seeds: deque, main_free: np.ndarray):
    h, w = main_free.shape
    while seeds:
        cy, cx = seeds.popleft()
        cid = int(label_grid[cy, cx])
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and main_free[ny, nx] and label_grid[ny, nx] == -1:
                label_grid[ny, nx] = cid
                seeds.append((ny, nx))


def _is_boundary_cell(cy: int, cx: int, main_free: np.ndarray, label_grid: np.ndarray) -> bool:
    h, w = main_free.shape
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ny, nx = cy + dy, cx + dx
        if 0 <= ny < h and 0 <= nx < w and main_free[ny, nx] and label_grid[ny, nx] == -1:
            return True
    return False


def _collect_room_components(part_floor: np.ndarray, min_comp: int) -> list:
    vis = np.zeros(part_floor.shape, dtype=bool)
    rs, cs = np.nonzero(part_floor)
    raw = [_bfs_4conn(part_floor, vis, y0, x0) for y0, x0 in zip(rs.tolist(), cs.tolist()) if not vis[y0, x0]]
    return [c for c in raw if len(c) >= min_comp]


def _label_and_expand_rooms(main_free: np.ndarray, part_floor: np.ndarray, res: float = 0.05) -> tuple:
    label_grid = np.full(main_free.shape, -1, dtype=np.int32)
    large_comps = _collect_room_components(part_floor, area_cells_for_m2(0.25, res, min_cells=100))
    if not large_comps:
        label_grid[main_free] = 0
        return label_grid, 1
    for cid, comp in enumerate(large_comps):
        for cy, cx in comp:
            label_grid[cy, cx] = cid
    seeds = deque((cy, cx) for comp in large_comps for cy, cx in comp if _is_boundary_cell(cy, cx, main_free, label_grid))
    _expand_room_labels(label_grid, seeds, main_free)
    return label_grid, len(large_comps)


def _build_room_objects(label_grid: np.ndarray, large_count: int, meta: dict) -> list:
    h, _w = label_grid.shape
    res, ox, oy = float(meta["resolution"]), float(meta["origin"][0]), float(meta["origin"][1])
    objs = []
    for cid in range(large_count):
        mask = label_grid == cid
        rys, rxs = np.nonzero(mask)
        if len(rys) == 0:
            continue
        cen_r, cen_c = float(rys.mean()), float(rxs.mean())
        center_w = _rc2w(cen_r, cen_c, h, ox, oy, res)
        best_i = int(np.argmin((rys - cen_r) ** 2 + (rxs - cen_c) ** 2))
        polys = _trace_boundary_polygons(mask)
        if not polys:
            continue
        polys.sort(key=len, reverse=True)
        world_poly = [_rc2w(py - 0.5, px - 0.5, h, ox, oy, res) for px, py in _dp_simplify_closed(polys[0], eps=max(0.5, 0.025 / max(0.01, res)))]
        if len(world_poly) >= 3:
            objs.append({
                "mask": mask,
                "sort_key": (center_w[1], center_w[0]),
                "label_xy": _rc2w(int(rys[best_i]), int(rxs[best_i]), h, ox, oy, res),
                "area_m2": round(len(rys) * res * res, 2),
                "polygon": world_poly,
            })
    objs.sort(key=lambda r: r["sort_key"])
    return objs


def _label_anchor_eligible(li: int, lbl: dict, used_idx: set):
    anc = lbl.get("anchor")
    if li in used_idx or not anc or len(anc) < 2:
        return None
    return anc


def _anchor_in_mask(anc, mask: np.ndarray, h: int, w: int, ox: float, oy: float, res: float) -> bool:
    ar, ac = _w2rc(anc[0], anc[1], h, ox, oy, res)
    return 0 <= ar < h and 0 <= ac < w and bool(mask[ar, ac])


def _match_room_label(mask: np.ndarray, existing: list, used_idx: set, meta: dict):
    h, w = mask.shape
    res, ox, oy = float(meta["resolution"]), float(meta["origin"][0]), float(meta["origin"][1])
    for li, lbl in enumerate(existing):
        anc = _label_anchor_eligible(li, lbl, used_idx)
        if anc is not None and _anchor_in_mask(anc, mask, h, w, ox, oy, res):
            used_idx.add(li)
            return lbl
    return None


def _next_default_room_name(used_names: set, single_undivided: bool) -> str:
    if single_undivided:
        return "Whole Floor"
    n_num = 1
    while f"Room {n_num}" in used_names:
        n_num += 1
    return f"Room {n_num}"


def _assign_room_identity(ro: dict, r_idx: int, existing_labels: list, used_idx: set, used_ids: set, used_names: set, single_undivided: bool, meta: dict, slugify_fn, unique_id_fn) -> tuple:
    matched = _match_room_label(ro["mask"], existing_labels, used_idx, meta)
    if matched:
        rname = (matched.get("name") or f"Room {r_idx + 1}").strip()
        rcolor = matched.get("color") or ROOM_PALETTE[r_idx % len(ROOM_PALETTE)]
        rid = unique_id_fn(matched.get("id") or slugify_fn(rname, "room"), used_ids)
    else:
        rname = _next_default_room_name(used_names, single_undivided)
        rcolor = ROOM_PALETTE[r_idx % len(ROOM_PALETTE)]
        rid = unique_id_fn(slugify_fn(rname, "room"), used_ids)
    used_ids.add(rid)
    used_names.add(rname)
    return rid, rname, rcolor


def partition_rooms_data(data: dict, meta: dict, map_pgm: str, slugify_fn, unique_id_fn) -> list:
    """Compute wall-hugging rooms from map_pgm and update data['cleaning_zones'] / ['room_labels']."""
    if not os.path.exists(map_pgm):
        return []
    with Image.open(map_pgm) as im:
        free = np.array(im.convert("L"), dtype=np.uint8) >= 230
    if not np.any(free):
        return []
    main_free = _largest_free_component(free)
    if "room_dividers" not in data:
        migrate_legacy_dividers(data, main_free, meta, slugify_fn)
    dividers, existing_labels = list(data.setdefault("room_dividers", [])), list(data.setdefault("room_labels", []))
    part_floor = main_free & (~_rasterize_divider_mask(main_free, dividers, meta))
    label_grid, large_count = _label_and_expand_rooms(main_free, part_floor, res=float(meta["resolution"]))
    room_objs = _build_room_objects(label_grid, large_count, meta)
    used_idx, used_ids, used_names, new_zones, new_labels = set(), set(), set(), [], []
    for r_idx, ro in enumerate(room_objs):
        rid, rname, rcolor = _assign_room_identity(ro, r_idx, existing_labels, used_idx, used_ids, used_names, len(room_objs) == 1 and not dividers, meta, slugify_fn, unique_id_fn)
        new_zones.append({"id": rid, "name": rname, "color": rcolor, "polygon": ro["polygon"], "label_xy": ro["label_xy"], "area_m2": ro["area_m2"]})
        new_labels.append({"id": rid, "name": rname, "color": rcolor, "anchor": ro["label_xy"]})
    data["cleaning_zones"], data["room_labels"] = new_zones, new_labels
    return new_zones
