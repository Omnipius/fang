# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Floor partitioning helpers for ZonesManager room decomposition and legacy migration."""

from collections import deque
import math
import os
import re

import numpy as np
from PIL import Image, ImageDraw

from grid_ops import area_cells_for_m2, cells_for_m
from map_cleaner import _dp_simplify_closed, _trace_boundary_polygons
from room_partition_helpers import (
    append_if_some_obj, base_mask_for_divider, build_one_room_obj,
    div_step_free, enqueue_4_if_open, expand_lbl_nbr, is_open_unlabeled,
    is_seg_dedup_new, maybe_pick_larger_comp, migrate_one_zone,
    paint_comp_label, raster_one_divider, room_comp_seed, sample_edge_step,
)

ROOM_PALETTE = ["#38bdf8", "#a855f7", "#22c55e", "#f59e0b", "#ef4444", "#14b8a6", "#f472b6", "#eab308"]


def _rc_in_bounds(rf: float, cf: float) -> bool:
    return math.isfinite(rf) and math.isfinite(cf) and abs(rf) <= 1e7 and abs(cf) <= 1e7


def _w2rc(wx: float, wy: float, h: int, ox: float, oy: float, res: float):
    try:
        rf, cf = (float(wy) - oy) / res, (float(wx) - ox) / res
    except (OverflowError, ValueError, ZeroDivisionError):
        return None
    return (h - 1 - int(round(rf)), int(round(cf))) if _rc_in_bounds(rf, cf) else None


def _rc2w(r: float, c: float, h: int, ox: float, oy: float, res: float) -> list:
    return [round(ox + float(c) * res, 3), round(oy + (h - 1 - float(r)) * res, 3)]


def _enqueue_4_nbrs(mask: np.ndarray, vis: np.ndarray, q: deque, cy: int, cx: int, h: int, w: int, val: bool) -> None:
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        enqueue_4_if_open(mask, vis, q, cy + dy, cx + dx, h, w, val)


def _bfs_4conn(mask: np.ndarray, vis: np.ndarray, y0: int, x0: int, val: bool = True) -> list:
    h, w, q, comp = mask.shape[0], mask.shape[1], deque([(y0, x0)]), []
    vis[y0, x0] = val
    while q:
        cy, cx = q.popleft()
        comp.append((cy, cx))
        _enqueue_4_nbrs(mask, vis, q, cy, cx, h, w, val)
    return comp


def _largest_free_component(free: np.ndarray) -> np.ndarray:
    from grid_components import largest_component_4
    return largest_component_4(free)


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


def _safe_edge_steps(seg_len: float, res: float) -> int:
    step_m = max(1e-4, res) * 0.5
    raw = (seg_len / step_m) if math.isfinite(seg_len) else math.inf
    return 200_000 if not math.isfinite(raw) else max(4, min(200_000, int(math.ceil(raw))))


def _sample_edge_inside_runs(ax: float, ay: float, bx: float, by: float, main_free: np.ndarray, meta: dict) -> list:
    h, w = main_free.shape
    res, ox, oy = float(meta["resolution"]), float(meta["origin"][0]), float(meta["origin"][1])
    seg_len = math.hypot(bx - ax, by - ay)
    if seg_len < 0.35:
        return []
    steps = _safe_edge_steps(seg_len, res)
    runs, run_start = [], None
    for k in range(steps + 1):
        run_start = sample_edge_step(k, steps, ax, ay, bx, by, h, w, ox, oy, res, main_free, run_start, runs, _w2rc, _step_inside_state)
    if run_start is not None:
        _append_run_if_long(runs, run_start, (bx, by))
    return runs


def _dedup_segments(raw_segs: list) -> list:
    dedup = []
    for p0, p1 in filter(lambda seg: is_seg_dedup_new(seg[0], seg[1], dedup), raw_segs):
        dedup.append([p0, p1])
    return dedup


def _poly_centroid(poly: list) -> tuple:
    n = len(poly)
    return sum(float(p[0]) for p in poly) / n, sum(float(p[1]) for p in poly) / n


_SAFE_ROOM_ID_RE = re.compile(r"\A[A-Za-z0-9._-]+\Z")
_RESERVED_ROOM_IDS = frozenset(("", "all", "_all", "zone_all"))


def _valid_legacy_room_id(raw_id: str) -> bool:
    return bool(raw_id) and raw_id not in (".", "..") and raw_id.lower() not in _RESERVED_ROOM_IDS and bool(_SAFE_ROOM_ID_RE.match(raw_id))


def _skip_legacy_slug(raw_id: str) -> bool:
    return raw_id in ("", ".", "..") or raw_id.lower() == "all"


def _sanitize_legacy_room_id(raw_id: str, rname: str, slugify_fn) -> str:
    if _valid_legacy_room_id(raw_id):
        return raw_id
    slug = "" if _skip_legacy_slug(raw_id) else slugify_fn(raw_id, "")
    out = slugify_fn(rname, "room") if str(slug).lower() in _RESERVED_ROOM_IDS else slug
    return "room_all" if str(out).lower() in _RESERVED_ROOM_IDS else out


def _clean_item_name_id(item: dict, fallback_name: str, slugify_fn) -> tuple:
    rname = str(item.get("name") or "").strip() or fallback_name
    raw_id = item.get("id").strip() if isinstance(item.get("id"), str) else ""
    return _sanitize_legacy_room_id(raw_id, rname, slugify_fn), rname


def _make_legacy_label(z: dict, idx: int, f_rs, f_cs, main_free: np.ndarray, meta: dict, slugify_fn) -> dict:
    h = main_free.shape[0]
    res, ox, oy = float(meta["resolution"]), float(meta["origin"][0]), float(meta["origin"][1])
    cx, cy = _poly_centroid(z["polygon"])
    best_i = int(np.argmin((f_rs - (h - 1 - (cy - oy) / res)) ** 2 + (f_cs - ((cx - ox) / res)) ** 2))
    rid, rname = _clean_item_name_id(z, "Room", slugify_fn)
    return {
        "id": rid, "name": rname,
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
    for z in _as_list(data.get("cleaning_zones")):
        migrate_one_zone(z, labels, raw_segs, f_rs, f_cs, main_free, meta, slugify_fn, _make_legacy_label, _collect_poly_divider_runs)
    data["room_labels"] = labels
    data["room_dividers"] = [{"id": f"div_{idx + 1}", "points": seg} for idx, seg in enumerate(_dedup_segments(raw_segs))]


def _hits_other_divider(rr: int, cc: int, div_bases: list, skip_idx: int) -> bool:
    return any(j != skip_idx and b is not None and b[rr, cc] for j, b in enumerate(div_bases))


def _can_extend_step(rr: int, cc: int, main_free: np.ndarray, div_bases: list, skip_idx: int) -> bool:
    return div_step_free(main_free, rr, cc, main_free.shape[0], main_free.shape[1]) and not _hits_other_divider(rr, cc, div_bases, skip_idx)


def _extend_endpoint(pt: tuple, prev_pt: tuple, main_free: np.ndarray, div_bases: list, skip_idx: int, max_steps: int = 30) -> tuple:
    dr, dc = pt[0] - prev_pt[0], pt[1] - prev_pt[1]
    ll = math.hypot(dr, dc)
    if ll <= 1e-6:
        return pt
    ur, uc, sr, sc, step = 0.5 * dr / ll, 0.5 * dc / ll, float(pt[0]), float(pt[1]), 0
    sub_limit = max_steps * 2
    while step < sub_limit and _can_extend_step(int(round(sr)), int(round(sc)), main_free, div_bases, skip_idx):
        sr, sc, step = sr + ur, sc + uc, step + 1
    return (int(round(sr)), int(round(sc)))


def _draw_line_mask(w: int, h: int, pts: list, width: int) -> np.ndarray:
    img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(img).line(pts, fill=255, width=width)
    return np.array(img, dtype=np.uint8) > 0


def _divider_base_masks(dividers: list, h: int, w: int, ox: float, oy: float, res: float, div_w: int) -> list:
    return [base_mask_for_divider(d, h, w, ox, oy, res, div_w, _w2rc, _draw_line_mask) for d in dividers]


def _snap_max_ext(h: int, w: int, res: float) -> int:
    return min(max(h, w), cells_for_m(4.0, res, min_cells=80))


def _origin_valid(origin) -> bool:
    from zones_meta_helpers import valid_centroid_pt
    pt = valid_centroid_pt(origin)
    return pt is not None and abs(pt[0]) <= 1e6 and abs(pt[1]) <= 1e6


def _resolution_valid(raw_res) -> bool:
    from zones_meta_helpers import pos_nonbool_float
    try:
        res = pos_nonbool_float(raw_res, "resolution")
        return 1e-4 <= res <= 10.0
    except ValueError:
        return False


def _has_valid_meta(meta: dict) -> bool:
    return isinstance(meta, dict) and _resolution_valid(meta.get("resolution")) and _origin_valid(meta.get("origin"))


def _clamp_rc(rc: tuple, h: int, w: int) -> tuple:
    return (max(0, min(h - 1, rc[0])), max(0, min(w - 1, rc[1])))


def _load_free_mask(map_pgm: str, meta: dict) -> np.ndarray:
    from map_yaml import classify_pgm_occ_free
    with Image.open(map_pgm) as im:
        arr = np.array(im.convert("L"), dtype=np.uint8)
    return classify_pgm_occ_free(arr, meta)[1]


def _load_main_free_for_snap(map_pgm: str, meta: dict = None):
    if not map_pgm or not os.path.exists(map_pgm):
        return None
    free = _load_free_mask(map_pgm, meta or {})
    return _largest_free_component(free) if np.any(free) else None


def _copy_pts(pts: list) -> list:
    return [list(p) for p in pts]


def _is_valid_rc(rc) -> bool:
    return rc is not None


def _snap_px_endpoints(px_pts: list, main_free: np.ndarray, div_bases: list, max_ext: int, h: int, w: int) -> tuple:
    p0 = _clamp_rc(_extend_endpoint(px_pts[0], px_pts[1], main_free, div_bases, -1, max_steps=max_ext), h, w) if _is_valid_rc(px_pts[0]) and _is_valid_rc(px_pts[1]) else None
    p1 = _clamp_rc(_extend_endpoint(px_pts[-1], px_pts[-2], main_free, div_bases, -1, max_steps=max_ext), h, w) if _is_valid_rc(px_pts[-1]) and _is_valid_rc(px_pts[-2]) else None
    return p0, p1


def _world_pts_to_rc(pts: list, h: int, ox: float, oy: float, res: float) -> list:
    return [_w2rc(p[0], p[1], h, ox, oy, res) for p in pts]


def _apply_snapped_ends(pts: list, s0, s1, h: int, ox: float, oy: float, res: float) -> list:
    out = _copy_pts(pts)
    if s0 is not None:
        out[0] = _rc2w(s0[0], s0[1], h, ox, oy, res)
    if s1 is not None:
        out[-1] = _rc2w(s1[0], s1[1], h, ox, oy, res)
    return out


def snap_divider_endpoints_to_walls(pts: list, existing_dividers: list, meta: dict, map_pgm: str) -> list:
    """Extend first and last polyline vertices outward to the nearest wall or existing divider."""
    if len(pts) < 2 or not _has_valid_meta(meta):
        return _copy_pts(pts)
    main_free = _load_main_free_for_snap(map_pgm, meta)
    if main_free is None:
        return _copy_pts(pts)
    h, w = main_free.shape
    res, ox, oy = float(meta["resolution"]), float(meta["origin"][0]), float(meta["origin"][1])
    div_bases = _divider_base_masks(existing_dividers or [], h, w, ox, oy, res, max(2, cells_for_m(0.06, res)))
    s0, s1 = _snap_px_endpoints(_world_pts_to_rc(pts, h, ox, oy, res), main_free, div_bases, _snap_max_ext(h, w, res), h, w)
    return _apply_snapped_ends(pts, s0, s1, h, ox, oy, res)


def _rasterize_divider_mask(main_free: np.ndarray, dividers: list, meta: dict) -> np.ndarray:
    h, w = main_free.shape
    res, ox, oy = float(meta["resolution"]), float(meta["origin"][0]), float(meta["origin"][1])
    div_w, max_ext = max(2, cells_for_m(0.06, res)), cells_for_m(1.5, res, min_cells=30)
    div_bases, div_img = _divider_base_masks(dividers, h, w, ox, oy, res, div_w), Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(div_img)
    for idx, d in enumerate(dividers):
        raster_one_divider(idx, d, main_free, div_bases, draw, h, w, ox, oy, res, div_w, max_ext, _w2rc, _extend_endpoint, _draw_line_mask)
    return np.array(div_img, dtype=np.uint8) > 0


def _expand_seed_nbrs(label_grid: np.ndarray, main_free: np.ndarray, seeds: deque, cy: int, cx: int, cid: int, h: int, w: int) -> None:
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        expand_lbl_nbr(label_grid, main_free, seeds, cid, cy + dy, cx + dx, h, w)


def _expand_room_labels(label_grid: np.ndarray, seeds: deque, main_free: np.ndarray):
    h, w = main_free.shape
    while seeds:
        cy, cx = seeds.popleft()
        _expand_seed_nbrs(label_grid, main_free, seeds, cy, cx, int(label_grid[cy, cx]), h, w)


def _is_boundary_cell(cy: int, cx: int, main_free: np.ndarray, label_grid: np.ndarray) -> bool:
    h, w = main_free.shape
    return any(is_open_unlabeled(main_free, label_grid, cy + dy, cx + dx, h, w) for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)))


def _collect_room_components(part_floor: np.ndarray, min_comp: int) -> list:
    vis = np.zeros(part_floor.shape, dtype=bool)
    rs, cs = np.nonzero(part_floor)
    raw = filter(None, (room_comp_seed(part_floor, vis, y0, x0, _bfs_4conn) for y0, x0 in zip(rs.tolist(), cs.tolist())))
    return list(filter(lambda c: len(c) >= min_comp, raw))


def _seed_boundary_deque(large_comps: list, main_free: np.ndarray, label_grid: np.ndarray) -> deque:
    pts = ((cy, cx) for comp in large_comps for cy, cx in comp)
    return deque(filter(lambda pt: _is_boundary_cell(pt[0], pt[1], main_free, label_grid), pts))


def _label_and_expand_rooms(main_free: np.ndarray, part_floor: np.ndarray, res: float = 0.05) -> tuple:
    label_grid = np.full(main_free.shape, -1, dtype=np.int32)
    large_comps = _collect_room_components(part_floor, area_cells_for_m2(0.25, res, min_cells=4))
    if not large_comps:
        label_grid[main_free] = 0
        return label_grid, 1
    for cid, comp in enumerate(large_comps):
        paint_comp_label(label_grid, cid, comp)
    _expand_room_labels(label_grid, _seed_boundary_deque(large_comps, main_free, label_grid), main_free)
    return label_grid, len(large_comps)


def _build_room_objects(label_grid: np.ndarray, large_count: int, meta: dict) -> list:
    h, res, ox, oy = label_grid.shape[0], float(meta["resolution"]), float(meta["origin"][0]), float(meta["origin"][1])
    objs = []
    for cid in range(large_count):
        append_if_some_obj(objs, build_one_room_obj(label_grid == cid, h, ox, oy, res, _rc2w, _trace_boundary_polygons, _dp_simplify_closed))
    objs.sort(key=lambda r: r["sort_key"])
    return objs


def _label_anchor_eligible(li: int, lbl: dict, used_idx: set):
    from room_partition_helpers import _is_finite_xy
    anc = lbl.get("anchor") if isinstance(lbl, dict) else None
    return anc if (li not in used_idx and _is_finite_xy(anc)) else None


def _anchor_in_mask(anc, mask: np.ndarray, h: int, w: int, ox: float, oy: float, res: float) -> bool:
    rc = _w2rc(anc[0], anc[1], h, ox, oy, res)
    return rc is not None and 0 <= rc[0] < h and 0 <= rc[1] < w and bool(mask[rc[0], rc[1]])


def _label_matches_mask(li: int, lbl: dict, mask: np.ndarray, used_idx: set, h: int, w: int, ox: float, oy: float, res: float) -> bool:
    anc = _label_anchor_eligible(li, lbl, used_idx)
    return anc is not None and _anchor_in_mask(anc, mask, h, w, ox, oy, res)


_AUTO_ROOM_NAME_RE = re.compile(r"^(?:Room \d+|Whole Floor)$", re.IGNORECASE)


def _is_custom_room_name(lbl: dict) -> bool:
    name = str(lbl.get("name") or "").strip() if isinstance(lbl, dict) else ""
    return bool(name) and _AUTO_ROOM_NAME_RE.match(name) is None


def _is_custom_color_label(lbl) -> bool:
    return isinstance(lbl, dict) and bool(lbl.get("color_custom"))


def _first_label_hit(hits: list, pred):
    return next((p for p in hits if pred(p[1])), None)


def _pick_preferred_label_hit(hits: list):
    named = _first_label_hit(hits, _is_custom_room_name)
    return named if named is not None else (_first_label_hit(hits, _is_custom_color_label) or hits[0])


def _match_room_label(mask: np.ndarray, existing: list, used_idx: set, meta: dict):
    h, w = mask.shape
    res, ox, oy = float(meta["resolution"]), float(meta["origin"][0]), float(meta["origin"][1])
    hits = [pair for pair in enumerate(existing) if _label_matches_mask(pair[0], pair[1], mask, used_idx, h, w, ox, oy, res)]
    if not hits:
        return None
    hit = _pick_preferred_label_hit(hits)
    used_idx.add(hit[0])
    return hit[1]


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
        base_id, rname = _clean_item_name_id(matched, f"Room {r_idx + 1}", slugify_fn)
        rcolor = matched.get("color") or ROOM_PALETTE[r_idx % len(ROOM_PALETTE)]
        rcustom = bool(matched.get("color_custom"))
        rid = unique_id_fn(base_id, used_ids)
    else:
        rname = _next_default_room_name(used_names, single_undivided)
        rcolor = ROOM_PALETTE[r_idx % len(ROOM_PALETTE)]
        rcustom = False
        rid = unique_id_fn(slugify_fn(rname, "room"), used_ids)
    used_ids.add(rid)
    used_names.add(rname)
    return rid, rname, rcolor, rcustom


def _build_zones_and_labels(room_objs: list, existing_labels: list, dividers: list, meta: dict, slugify_fn, unique_id_fn) -> tuple:
    used_idx, used_ids, used_names, new_zones, new_labels = set(), set(), set(), [], []
    single_undiv = len(room_objs) == 1 and not dividers
    for r_idx, ro in enumerate(room_objs):
        rid, rname, rcolor, rcustom = _assign_room_identity(ro, r_idx, existing_labels, used_idx, used_ids, used_names, single_undiv, meta, slugify_fn, unique_id_fn)
        extra = {"color_custom": True} if rcustom else {}
        new_zones.append({"id": rid, "name": rname, "color": rcolor, "polygon": ro["polygon"], "label_xy": ro["label_xy"], "area_m2": ro["area_m2"], **extra})
        new_labels.append({"id": rid, "name": rname, "color": rcolor, "anchor": ro["label_xy"], **extra})
    return new_zones, new_labels


def _can_partition_map(meta: dict, map_pgm: str) -> bool:
    return bool(_has_valid_meta(meta) and map_pgm and os.path.exists(map_pgm))


def _as_list(val) -> list:
    return list(val) if isinstance(val, list) else []


def partition_rooms_data(data: dict, meta: dict, map_pgm: str, slugify_fn, unique_id_fn) -> list:
    """Compute wall-hugging rooms from map_pgm and update data['cleaning_zones'] / ['room_labels']."""
    if not _can_partition_map(meta, map_pgm):
        return []
    free = _load_free_mask(map_pgm, meta)
    if not np.any(free):
        data["cleaning_zones"], data["room_labels"] = [], []
        return []
    main_free = _largest_free_component(free)
    if "room_dividers" not in data:
        migrate_legacy_dividers(data, main_free, meta, slugify_fn)
    dividers, existing_labels = _as_list(data.get("room_dividers")), _as_list(data.get("room_labels"))
    part_floor = main_free & (~_rasterize_divider_mask(main_free, dividers, meta))
    label_grid, large_count = _label_and_expand_rooms(main_free, part_floor, res=float(meta["resolution"]))
    new_zones, new_labels = _build_zones_and_labels(_build_room_objects(label_grid, large_count, meta), existing_labels, dividers, meta, slugify_fn, unique_id_fn)
    data["cleaning_zones"], data["room_labels"] = new_zones, new_labels
    return new_zones


def _merge_room_color_fields(old: dict, entry: dict, zone: dict) -> None:
    from zones_meta_helpers import normalize_room_color
    req_color = normalize_room_color(zone.get("color"))
    if req_color:
        entry["color"] = req_color
        entry["color_custom"] = zone.get("color_custom") is not False
        return
    if old.get("color"):
        entry["color"] = old["color"]
    if old.get("color_custom"):
        entry["color_custom"] = True


def merge_cleaning_zone_fields(old: dict, entry: dict, zone: dict) -> None:
    """Preserve existing label_xy, area_m2, color, and color_custom when updating a room by id."""
    import copy
    for k in ("label_xy", "area_m2"):
        if k in old and k not in zone:
            entry[k] = copy.deepcopy(old[k])
    _merge_room_color_fields(old, entry, zone)
