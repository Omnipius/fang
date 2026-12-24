# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""General rectangular/square furniture reconstruction and solid vs open-shelf layer separation."""

import numpy as np

from map_layers import IR_AGREES, IR_CLOSER_LOW, IR_UNOBSERVED


def _robust_bbox(pts: list, shape: tuple) -> tuple:
    ys, xs = zip(*pts)
    ya, xa = np.asarray(ys, dtype=np.int32), np.asarray(xs, dtype=np.int32)
    if ya.size >= 100:
        by0 = int(np.floor(np.percentile(ya, 1)))
        by1 = int(np.ceil(np.percentile(ya, 99)))
        bx0 = int(np.floor(np.percentile(xa, 1)))
        bx1 = int(np.ceil(np.percentile(xa, 99)))
    else:
        by0, by1, bx0, bx1 = int(ya.min()), int(ya.max()), int(xa.min()), int(xa.max())
    h, w = shape
    return max(0, by0), min(h - 1, by1), max(0, bx0), min(w - 1, bx1)


def _fill_core(pts: list, shape: tuple, res: float) -> np.ndarray:
    core = np.zeros(shape, dtype=bool)
    ys, xs = zip(*pts)
    core[list(ys), list(xs)] = True
    p = np.pad(core, 1, mode="constant", constant_values=False)
    n4 = p[:-2, 1:-1].astype(np.uint8) + p[2:, 1:-1].astype(np.uint8) + p[1:-1, :-2].astype(np.uint8) + p[1:-1, 2:].astype(np.uint8)
    out = core | (n4 >= 4)
    if res < 0.035:
        out |= core
    return out


def _edge_coverage(support: np.ndarray, bbox: tuple, band: int) -> dict:
    by0, by1, bx0, bx1 = bbox
    h, w = support.shape
    return {
        "N": float(np.mean(np.any(support[by0 : min(h, by0 + band + 1), bx0 : bx1 + 1], axis=0))),
        "S": float(np.mean(np.any(support[max(0, by1 - band) : by1 + 1, bx0 : bx1 + 1], axis=0))),
        "W": float(np.mean(np.any(support[by0 : by1 + 1, bx0 : min(w, bx0 + band + 1)], axis=1))),
        "E": float(np.mean(np.any(support[by0 : by1 + 1, max(0, bx1 - band) : bx1 + 1], axis=1))),
    }


def _corner_hits(raw_occ: np.ndarray, bbox: tuple, qpx: int) -> int:
    by0, by1, bx0, bx1 = bbox
    quads = (
        raw_occ[by0 : min(by1 + 1, by0 + qpx), bx0 : min(bx1 + 1, bx0 + qpx)],
        raw_occ[by0 : min(by1 + 1, by0 + qpx), max(bx0, bx1 - qpx + 1) : bx1 + 1],
        raw_occ[max(by0, by1 - qpx + 1) : by1 + 1, bx0 : min(bx1 + 1, bx0 + qpx)],
        raw_occ[max(by0, by1 - qpx + 1) : by1 + 1, max(bx0, bx1 - qpx + 1) : bx1 + 1],
    )
    return sum(1 for q in quads if np.any(q))


def _slice_any(mask, r0: int, r1: int, c0: int, c1: int, shape: tuple) -> bool:
    return mask is not None and getattr(mask, "shape", None) == shape and bool(np.any(np.asarray(mask, dtype=bool)[r0:r1, c0:c1]))


def _step_side(bbox: tuple, side: str, shape: tuple, raw_occ: np.ndarray, visited_mask):
    by0, by1, bx0, bx1 = bbox
    h, w = shape
    deltas = {
        "N": (by0 > 0, (by0 - 1, by0, bx0, bx1 + 1), (by0 - 1, by1, bx0, bx1)),
        "S": (by1 + 1 < h, (by1 + 1, by1 + 2, bx0, bx1 + 1), (by0, by1 + 1, bx0, bx1)),
        "W": (bx0 > 0, (by0, by1 + 1, bx0 - 1, bx0), (by0, by1, bx0 - 1, bx1)),
        "E": (bx1 + 1 < w, (by0, by1 + 1, bx1 + 1, bx1 + 2), (by0, by1, bx0, bx1 + 1)),
    }
    in_b, sl, nxt = deltas[side]
    if in_b and not _slice_any(visited_mask, *sl, shape) and not _slice_any(raw_occ, *sl, shape):
        return nxt
    return None


def _grazed_ratio_ok(h_px: int, w_px: int) -> bool:
    return 0.68 <= (float(min(h_px, w_px)) / float(max(1, max(h_px, w_px)))) <= 0.98


def _strong_65_count(edge_cov: dict) -> int:
    return sum(1 for v in edge_cov.values() if v >= 0.65)


def _grazed_side_from_cov(edge_cov: dict):
    weak = [k for k, v in edge_cov.items() if v < 0.50]
    return weak[0] if (_strong_65_count(edge_cov) == 3 and len(weak) == 1) else None


def _find_grazed_side(bbox: tuple, edge_cov: dict):
    h_px, w_px = bbox[1] - bbox[0] + 1, bbox[3] - bbox[2] + 1
    side = _grazed_side_from_cov(edge_cov) if _grazed_ratio_ok(h_px, w_px) else None
    if side is None:
        return None
    return None if ((h_px >= w_px) if side in ("N", "S") else (w_px >= h_px)) else side


def _step_grazed_once(cur: tuple, side: str, raw_occ: np.ndarray, visited_mask):
    return _step_side(cur, side, raw_occ.shape, raw_occ, visited_mask)


def _vis_matches_shape(visited_mask, shape: tuple) -> bool:
    return visited_mask is not None and getattr(visited_mask, "shape", None) == shape


def _extend_grazed_side(bbox: tuple, edge_cov: dict, raw_occ: np.ndarray, res: float, visited_mask) -> tuple:
    side = _find_grazed_side(bbox, edge_cov) if _vis_matches_shape(visited_mask, raw_occ.shape) else None
    if side is None:
        return bbox
    max_ext = min(abs((bbox[1] - bbox[0]) - (bbox[3] - bbox[2])), max(1, int(round(0.22 / res))))
    cur, step, nxt = bbox, 0, bbox
    while nxt is not None and step < max_ext:
        cur = nxt
        nxt = _step_grazed_once(cur, side, raw_occ, visited_mask)
        step += 1
    return cur


def _inner_metrics(raw_arr: np.ndarray, bbox: tuple, res: float, visited_mask) -> tuple:
    by0, by1, bx0, bx1 = bbox
    inset = max(2, int(round(0.08 / res)))
    if (by1 - by0) <= 2 * inset or (bx1 - bx0) <= 2 * inset:
        return 0.0, 0, False
    sub = raw_arr[by0 + inset : by1 - inset + 1, bx0 + inset : bx1 - inset + 1]
    free_frac = float(np.count_nonzero(sub >= 230)) / float(max(1, sub.size))
    rec_occ = int(np.count_nonzero(sub < 100))
    vis_in = _slice_any(visited_mask, by0 + inset, by1 - inset + 1, bx0 + inset, bx1 - inset + 1, raw_arr.shape)
    return free_frac, rec_occ, vis_in


def _strong_edge_count(edge_cov: dict) -> int:
    return sum(1 for v in edge_cov.values() if v >= 0.50)


def _partial_rect_support(fill: float, corners: int, strong2: int) -> bool:
    return (corners == 4 and strong2 >= 2) or (fill >= 0.72 and corners >= 3 and strong2 >= 3)


def _has_rect_support(fill: float, corners: int, edge_cov: dict) -> bool:
    return fill >= 0.85 or _partial_rect_support(fill, corners, _strong_edge_count(edge_cov))


def _is_snapped_rect(area_m2: float, aspect: float, fill: float, vis_in: bool, corners: int, edge_cov: dict) -> bool:
    if not (area_m2 >= 0.05 and aspect <= 3.5 and fill >= 0.52 and not vis_in):
        return False
    return _has_rect_support(fill, corners, edge_cov)


def _core50_metrics(raw_arr: np.ndarray, bbox: tuple) -> tuple:
    """Return (connected_occ_count, free_frac) strictly inside the central 50% core."""
    by0, by1, bx0, bx1 = bbox
    dy = max(2, (by1 - by0 + 1) // 4)
    dx = max(2, (bx1 - bx0 + 1) // 4)
    if (by1 - by0) <= 2 * dy or (bx1 - bx0) <= 2 * dx:
        return 0, 0.0
    sub = raw_arr[by0 + dy : by1 - dy + 1, bx0 + dx : bx1 - dx + 1]
    sub_occ = sub < 100
    free_frac = float(np.count_nonzero(sub >= 230)) / float(max(1, sub.size))
    if not np.any(sub_occ):
        return 0, free_frac
    p = np.pad(sub_occ.astype(np.uint8), 1, mode="constant", constant_values=0)
    n8 = p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] + p[1:-1, :-2] + p[1:-1, 2:] + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
    return int(np.count_nonzero(sub_occ & (n8 > 0))), free_frac


def _is_open_shelf(snapped: bool, core_occ: int, core_free: float, res: float) -> bool:
    if not snapped:
        return False
    min_core_occ = max(4, int(round(0.0015 / (res * res))))
    return core_occ >= min_core_occ or core_free >= 0.05


def regularize_interior_island(
    raw_arr: np.ndarray,
    unk_pts: list,
    occ_pts: list,
    resolution: float,
    visited_mask: np.ndarray = None,
) -> dict:
    """Snap qualifying rectangular/square islands cleanly and classify solid vs open-shelf overhangs."""
    res = max(0.01, float(resolution))
    all_pts = unk_pts + occ_pts
    core = _fill_core(all_pts, raw_arr.shape, res)
    bbox = _robust_bbox(all_pts, raw_arr.shape)
    by0, by1, bx0, bx1 = bbox
    h_m, w_m = (by1 - by0 + 1) * res, (bx1 - bx0 + 1) * res
    aspect = max(h_m, w_m) / max(1e-3, min(h_m, w_m))
    fill = float(np.count_nonzero(core[by0 : by1 + 1, bx0 : bx1 + 1])) / float(max(1, (by1 - by0 + 1) * (bx1 - bx0 + 1)))
    raw_occ = raw_arr < 100
    band = max(1, int(round(0.04 / res)))
    edge_cov = _edge_coverage(raw_occ | core, bbox, band)
    occ_edge_cov = _edge_coverage(raw_occ, bbox, band)
    q_max = max(1, min(by1 - by0 + 1, bx1 - bx0 + 1) // 3)
    corners = _corner_hits(raw_occ, bbox, max(1, min(q_max, int(round(0.14 / res)))))
    _inner_free_frac, _rec_occ, vis_in = _inner_metrics(raw_arr, bbox, res, visited_mask)
    snapped = _is_snapped_rect(h_m * w_m, aspect, fill, vis_in, corners, edge_cov)
    if snapped:
        bbox = _extend_grazed_side(bbox, occ_edge_cov, raw_occ & (~core), res, visited_mask)
        by0, by1, bx0, bx1 = bbox
        nav_mask = np.zeros_like(core)
        nav_mask[by0 : by1 + 1, bx0 : bx1 + 1] = True
    else:
        nav_mask = core
    core_occ, core_free = _core50_metrics(raw_arr, bbox)
    is_shelf = _is_open_shelf(snapped, core_occ, core_free, res)
    return {"nav_mask": nav_mask, "raw_core": core, "bbox": bbox, "snapped_rect": snapped, "is_overhang_shelf": is_shelf}


def _denoise_isolated_occ(sub: np.ndarray) -> np.ndarray:
    occ = sub < 100
    p = np.pad(occ.astype(np.uint8), 1, mode="constant", constant_values=0)
    n8 = p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] + p[1:-1, :-2] + p[1:-1, 2:] + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
    out = sub.copy()
    out[occ & (n8 == 0)] = 254
    return out


def _stamp_rect_perim(arr: np.ndarray, bbox: tuple, val: int):
    by0, by1, bx0, bx1 = bbox
    arr[by0, bx0 : bx1 + 1] = val
    arr[by1, bx0 : bx1 + 1] = val
    arr[by0 : by1 + 1, bx0] = val
    arr[by0 : by1 + 1, bx1] = val


def _bbox_perim(bbox: tuple) -> list:
    by0, by1, bx0, bx1 = bbox
    return (
        [(by0, c) for c in range(bx0, bx1 + 1)]
        + [(by1, c) for c in range(bx0, bx1 + 1)]
        + [(r, bx0) for r in range(by0 + 1, by1)]
        + [(r, bx1) for r in range(by0 + 1, by1)]
    )


def _clear_ir_agrees(ir_arr: np.ndarray, bbox: tuple):
    by0, by1, bx0, bx1 = bbox
    ir_sub = ir_arr[by0 : by1 + 1, bx0 : bx1 + 1]
    ir_sub[ir_sub == IR_AGREES] = IR_UNOBSERVED


def _update_shelf_ir_px(ir_arr: np.ndarray, lidar_arr: np.ndarray, rr: int, cc: int, h: int, w: int, tol: int):
    if ir_arr[rr, cc] not in (IR_UNOBSERVED, IR_AGREES):
        return
    patch = lidar_arr[max(0, rr - tol) : min(h, rr + tol + 1), max(0, cc - tol) : min(w, cc + tol + 1)]
    ir_arr[rr, cc] = IR_AGREES if np.any(patch < 100) else IR_CLOSER_LOW


def _update_shelf_layers(raw_arr: np.ndarray, lidar_arr: np.ndarray, ir_arr: np.ndarray, bbox: tuple, res: float):
    by0, by1, bx0, bx1 = bbox
    h, w = lidar_arr.shape
    r0, r1, c0, c1 = max(0, by0 - 1), min(h, by1 + 2), max(0, bx0 - 1), min(w, bx1 + 2)
    sub_ctx = raw_arr[r0:r1, c0:c1]
    tri_ctx = np.full(sub_ctx.shape, 205, dtype=np.uint8)
    tri_ctx[sub_ctx >= 230], tri_ctx[sub_ctx < 100] = 254, 0
    den = _denoise_isolated_occ(tri_ctx)
    lidar_arr[by0 : by1 + 1, bx0 : bx1 + 1] = den[by0 - r0 : by1 - r0 + 1, bx0 - c0 : bx1 - c0 + 1]
    _clear_ir_agrees(ir_arr, bbox)
    tol = max(1, int(round(0.02 / res)))
    for rr, cc in _bbox_perim(bbox):
        _update_shelf_ir_px(ir_arr, lidar_arr, rr, cc, h, w, tol)


def _stamp_solid_ir_px(ir_arr: np.ndarray, rr: int, cc: int):
    if ir_arr[rr, cc] in (IR_UNOBSERVED, IR_CLOSER_LOW):
        ir_arr[rr, cc] = IR_AGREES


def _stamp_solid_rect_layers(lidar_arr: np.ndarray, ir_arr: np.ndarray, bbox: tuple):
    by0, by1, bx0, bx1 = bbox
    lidar_arr[by0 : by1 + 1, bx0 : bx1 + 1] = 205
    _stamp_rect_perim(lidar_arr, bbox, 0)
    _clear_ir_agrees(ir_arr, bbox)
    for rr, cc in _bbox_perim(bbox):
        _stamp_solid_ir_px(ir_arr, rr, cc)


def _layers_valid(raw_arr, nav_arr, lidar_arr, ir_arr) -> bool:
    if any(a is None for a in (raw_arr, nav_arr, lidar_arr, ir_arr)):
        return False
    sh = lidar_arr.shape
    return raw_arr.shape == sh and nav_arr.shape == sh and ir_arr.shape == sh


def _has_interior_raw_occ(raw_arr: np.ndarray, bbox: tuple, res: float) -> bool:
    core_occ, _core_free = _core50_metrics(raw_arr, bbox)
    min_occ = max(4, int(round(0.0015 / (res * res))))
    return core_occ >= min_occ


def _apply_single_island(info: dict, raw_arr: np.ndarray, nav_arr: np.ndarray, lidar_arr: np.ndarray, ir_arr: np.ndarray, disp, res: float):
    bbox = info["bbox"]
    by0, by1, bx0, bx1 = bbox
    if info.get("is_overhang_shelf") or _has_interior_raw_occ(raw_arr, bbox, res):
        _update_shelf_layers(raw_arr, lidar_arr, ir_arr, bbox, res)
    else:
        _stamp_solid_rect_layers(lidar_arr, ir_arr, bbox)
    nav_arr[by0 : by1 + 1, bx0 : bx1 + 1] = 205
    _stamp_rect_perim(nav_arr, bbox, 0)
    if disp is not None:
        disp[by0 : by1 + 1, bx0 : bx1 + 1] = 205
        _stamp_rect_perim(disp, bbox, 0)


def _twin_perim_score(raw_occ: np.ndarray, bbox: tuple, band: int) -> float:
    cov = _edge_coverage(raw_occ, bbox, band)
    return sum(cov.values())


def _side_free_expand(bbox: tuple, side: str, raw_occ: np.ndarray, vis, min_block_px: int = 4):
    by0, by1, bx0, bx1 = bbox
    h, w = raw_occ.shape
    deltas = {
        "N": (by0 > 0, (by0 - 1, by0, bx0, bx1 + 1), (by0 - 1, by1, bx0, bx1)),
        "S": (by1 + 1 < h, (by1 + 1, by1 + 2, bx0, bx1 + 1), (by0, by1 + 1, bx0, bx1)),
        "W": (bx0 > 0, (by0, by1 + 1, bx0 - 1, bx0), (by0, by1, bx0 - 1, bx1)),
        "E": (bx1 + 1 < w, (by0, by1 + 1, bx1 + 1, bx1 + 2), (by0, by1, bx0, bx1 + 1)),
    }
    in_b, sl, nxt = deltas[side]
    if not in_b or _slice_any(vis, *sl, raw_occ.shape):
        return None
    if int(np.count_nonzero(raw_occ[sl[0] : sl[1], sl[2] : sl[3]])) >= min_block_px:
        return None
    return nxt


def _try_expand_axis_once(cur: tuple, target_len: int, pref: list, raw_occ: np.ndarray, vis, is_height: bool, min_block: int):
    cur_len = (cur[1] - cur[0] + 1) if is_height else (cur[3] - cur[2] + 1)
    if cur_len >= target_len:
        return None
    return _side_free_expand(cur, pref[0], raw_occ, vis, min_block) or _side_free_expand(cur, pref[1], raw_occ, vis, min_block)


def _harmonize_axis(bbox: tuple, target_len: int, sides: tuple, occ_cov: dict, raw_occ: np.ndarray, vis, is_height: bool, res: float = 0.02) -> tuple:
    cur, step, nxt = bbox, 0, bbox
    min_block = max(4, int(round(0.08 / max(0.01, float(res)))))
    pref = sorted(sides, key=lambda s: occ_cov[s])
    while nxt is not None and step < target_len:
        cur = nxt
        nxt = _try_expand_axis_once(cur, target_len, pref, raw_occ, vis, is_height, min_block)
        step += 1
    return cur


def _fit_island_to_twin(isl: dict, ref_h: int, ref_w: int, raw_occ: np.ndarray, band: int, vis, res: float = 0.02) -> bool:
    bbox = isl["bbox"]
    by0, by1, bx0, bx1 = bbox
    occ_cov = _edge_coverage(raw_occ, bbox, band)
    cur = _harmonize_axis(bbox, ref_h, ("N", "S"), occ_cov, raw_occ, vis, True, res)
    cur = _harmonize_axis(cur, ref_w, ("W", "E"), occ_cov, raw_occ, vis, False, res)
    if cur == bbox:
        return False
    isl["bbox"] = cur
    mask = np.zeros_like(isl["nav_mask"], dtype=bool)
    mask[cur[0] : cur[1] + 1, cur[2] : cur[3] + 1] = True
    isl["nav_mask"] = mask
    return True


def _twins_match(a: dict, b: dict, res: float) -> bool:
    ay0, ay1, ax0, ax1 = a["bbox"]
    by0, by1, bx0, bx1 = b["bbox"]
    ah, aw = (ay1 - ay0 + 1) * res, (ax1 - ax0 + 1) * res
    bh, bw = (by1 - by0 + 1) * res, (bx1 - bx0 + 1) * res
    dist = np.hypot(0.5 * (ay0 + ay1) - 0.5 * (by0 + by1), 0.5 * (ax0 + ax1) - 0.5 * (bx0 + bx1)) * res
    dh, dw = abs(ah - bh), abs(aw - bw)
    return dist <= 2.0 and max(dh, dw) <= 0.16 and min(dh, dw) <= 0.06


def _harmonize_twin_pair(a: dict, b: dict, raw_occ: np.ndarray, band: int, res: float, vis) -> bool:
    if not _twins_match(a, b, res):
        return False
    sa = (_twin_perim_score(raw_occ, a["bbox"], band), (a["bbox"][1] - a["bbox"][0] + 1) * (a["bbox"][3] - a["bbox"][2] + 1))
    sb = (_twin_perim_score(raw_occ, b["bbox"], band), (b["bbox"][1] - b["bbox"][0] + 1) * (b["bbox"][3] - b["bbox"][2] + 1))
    ref, tgt = (a, b) if sa >= sb else (b, a)
    ry0, ry1, rx0, rx1 = ref["bbox"]
    return _fit_island_to_twin(tgt, ry1 - ry0 + 1, rx1 - rx0 + 1, raw_occ, band, vis, res)


def _harmonize_all_twins(solids: list, raw_occ: np.ndarray, band: int, res: float, vis) -> bool:
    n = len(solids)
    pairs = ((solids[i], solids[j]) for i in range(n) for j in range(i + 1, n))
    return any([_harmonize_twin_pair(a, b, raw_occ, band, res, vis) for a, b in pairs])


def _match_vis_mask(visited_mask, shape: tuple):
    return visited_mask if (visited_mask is not None and getattr(visited_mask, "shape", None) == shape) else None


def _is_solid_snapped_island(info: dict) -> bool:
    return bool(info.get("snapped_rect")) and not info.get("is_overhang_shelf")


def harmonize_twin_solid_islands(islands: list, raw_arr: np.ndarray, resolution: float, visited_mask=None) -> bool:
    """Equalize matching nearby solid furniture twins (e.g., identical ottomans) along grazed sides."""
    if raw_arr is None:
        return False
    solids = list(filter(_is_solid_snapped_island, islands or ()))
    if len(solids) < 2:
        return False
    res = max(0.01, float(resolution))
    return _harmonize_all_twins(solids, raw_arr < 100, max(1, int(round(0.04 / res))), res, _match_vis_mask(visited_mask, raw_arr.shape))


def _maybe_apply_island(info: dict, raw_arr, nav_arr, lidar_arr, ir_arr, disp, res: float):
    if info.get("snapped_rect"):
        _apply_single_island(info, raw_arr, nav_arr, lidar_arr, ir_arr, disp, res)


def _matching_display_arr(display_arr, shape: tuple):
    return display_arr if (display_arr is not None and display_arr.shape == shape) else None


def apply_furniture_sensor_layers(
    raw_arr: np.ndarray,
    nav_arr: np.ndarray,
    lidar_arr: np.ndarray,
    ir_arr: np.ndarray,
    islands: list,
    resolution: float,
    display_arr: np.ndarray = None,
):
    """Apply clean solid-vs-overhang furniture geometry across Nav, LIDAR, IR, and display layers."""
    if not islands or not _layers_valid(raw_arr, nav_arr, lidar_arr, ir_arr):
        return
    disp = _matching_display_arr(display_arr, lidar_arr.shape)
    res = max(0.01, float(resolution))
    for info in islands:
        _maybe_apply_island(info, raw_arr, nav_arr, lidar_arr, ir_arr, disp, res)
