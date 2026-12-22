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


def _find_grazed_side(bbox: tuple, edge_cov: dict):
    by0, by1, bx0, bx1 = bbox
    h_px, w_px = by1 - by0 + 1, bx1 - bx0 + 1
    if not (0.68 <= (float(min(h_px, w_px)) / float(max(1, max(h_px, w_px)))) <= 0.98):
        return None
    strong = [k for k, v in edge_cov.items() if v >= 0.65]
    weak = [k for k, v in edge_cov.items() if v < 0.50]
    if len(strong) != 3 or len(weak) != 1:
        return None
    side = weak[0]
    too_long = (h_px >= w_px) if side in ("N", "S") else (w_px >= h_px)
    return None if too_long else side


def _extend_grazed_side(bbox: tuple, edge_cov: dict, raw_occ: np.ndarray, res: float, visited_mask) -> tuple:
    if visited_mask is None or getattr(visited_mask, "shape", None) != raw_occ.shape:
        return bbox
    side = _find_grazed_side(bbox, edge_cov)
    if side is None:
        return bbox
    by0, by1, bx0, bx1 = bbox
    max_ext = min(abs((by1 - by0) - (bx1 - bx0)), max(1, int(round(0.22 / res))))
    cur = bbox
    for _ in range(max_ext):
        nxt = _step_side(cur, side, raw_occ.shape, raw_occ, visited_mask)
        if nxt is None:
            break
        cur = nxt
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


def _has_rect_support(fill: float, corners: int, edge_cov: dict) -> bool:
    strong2 = sum(1 for v in edge_cov.values() if v >= 0.50)
    if fill >= 0.85:
        return True
    if corners == 4 and strong2 >= 2:
        return True
    return fill >= 0.72 and corners >= 3 and strong2 >= 3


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
    edge_cov = _edge_coverage(raw_occ | core, bbox, max(1, int(round(0.04 / res))))
    q_max = max(1, min(by1 - by0 + 1, bx1 - bx0 + 1) // 3)
    corners = _corner_hits(raw_occ, bbox, max(1, min(q_max, int(round(0.14 / res)))))
    _inner_free_frac, _rec_occ, vis_in = _inner_metrics(raw_arr, bbox, res, visited_mask)
    snapped = _is_snapped_rect(h_m * w_m, aspect, fill, vis_in, corners, edge_cov)
    if snapped:
        bbox = _extend_grazed_side(bbox, edge_cov, raw_occ & (~core), res, visited_mask)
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


def _update_shelf_layers(raw_arr: np.ndarray, lidar_arr: np.ndarray, ir_arr: np.ndarray, bbox: tuple, res: float):
    by0, by1, bx0, bx1 = bbox
    h, w = lidar_arr.shape
    r0, r1 = max(0, by0 - 1), min(h, by1 + 2)
    c0, c1 = max(0, bx0 - 1), min(w, bx1 + 2)
    sub_ctx = raw_arr[r0:r1, c0:c1]
    tri_ctx = np.full(sub_ctx.shape, 205, dtype=np.uint8)
    tri_ctx[sub_ctx >= 230] = 254
    tri_ctx[sub_ctx < 100] = 0
    den = _denoise_isolated_occ(tri_ctx)
    lidar_arr[by0 : by1 + 1, bx0 : bx1 + 1] = den[by0 - r0 : by1 - r0 + 1, bx0 - c0 : bx1 - c0 + 1]
    _clear_ir_agrees(ir_arr, bbox)
    tol = max(1, int(round(0.02 / res)))
    for rr, cc in _bbox_perim(bbox):
        if ir_arr[rr, cc] not in (IR_UNOBSERVED, IR_AGREES):
            continue
        patch = lidar_arr[max(0, rr - tol) : min(h, rr + tol + 1), max(0, cc - tol) : min(w, cc + tol + 1)]
        ir_arr[rr, cc] = IR_AGREES if np.any(patch < 100) else IR_CLOSER_LOW


def _stamp_solid_rect_layers(lidar_arr: np.ndarray, ir_arr: np.ndarray, bbox: tuple):
    by0, by1, bx0, bx1 = bbox
    lidar_arr[by0 : by1 + 1, bx0 : bx1 + 1] = 205
    _stamp_rect_perim(lidar_arr, bbox, 0)
    _clear_ir_agrees(ir_arr, bbox)
    for rr, cc in _bbox_perim(bbox):
        if ir_arr[rr, cc] in (IR_UNOBSERVED, IR_CLOSER_LOW):
            ir_arr[rr, cc] = IR_AGREES


def _layers_valid(raw_arr, nav_arr, lidar_arr, ir_arr) -> bool:
    if raw_arr is None or nav_arr is None or lidar_arr is None or ir_arr is None:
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
    disp = display_arr if (display_arr is not None and display_arr.shape == lidar_arr.shape) else None
    res = max(0.01, float(resolution))
    for info in islands:
        if info.get("snapped_rect"):
            _apply_single_island(info, raw_arr, nav_arr, lidar_arr, ir_arr, disp, res)
