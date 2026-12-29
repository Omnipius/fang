# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Recover flat stepped panels on specular/glass multi-pane doors from ray-bleed and close hits."""

import math

import numpy as np

from map_ray_prune import _iter_components


def _stamp_big_bleed(big: np.ndarray, cm: np.ndarray, sl: tuple, min_px: int):
    if int(np.count_nonzero(cm)) >= min_px:
        big[sl] |= cm


def _large_bleed_mask(pruned_out: np.ndarray, res: float) -> np.ndarray:
    min_px = max(20, int(round(0.025 / (res * res))))
    big = np.zeros_like(pruned_out, dtype=bool)
    for cm, sl in _iter_components(pruned_out):
        _stamp_big_bleed(big, cm, sl, min_px)
    return big


def _filter_wide_spans(spans: list, res: float) -> list:
    min_w = max(20, int(round(1.10 / res)))
    return [sp for sp in spans if sp["c1"] - sp["c0"] + 1 >= min_w]


def _bleed_backed_spans(fe: np.ndarray, big_bleed: np.ndarray, res: float) -> list:
    top_edge = np.zeros_like(fe, dtype=bool)
    top_edge[1:, :] = fe[1:, :] & (~fe[:-1, :])
    near = np.zeros_like(big_bleed, dtype=bool)
    for d in range(1, max(5, int(round(0.14 / res))) + 1):
        near[d:, :] |= big_bleed[:-d, :]
    rs, cs = np.nonzero(top_edge & near)
    if len(cs) == 0:
        return []
    gap_lim, row_tol, spans = max(18, int(round(1.30 / res))), max(4, int(round(0.16 / res))), []
    for c, r in sorted(zip(cs.tolist(), rs.tolist())):
        _append_span_pt(spans, c, r, gap_lim, row_tol)
    return _filter_wide_spans(spans, res)


def _try_merge_span(sp: dict, c: int, r: int, gap_lim: int, row_tol: int) -> bool:
    if c - sp["c1"] > gap_lim or abs(r - sp["r_med"]) > row_tol:
        return False
    sp["c1"] = c
    sp["rs"].append(r)
    sp["r_med"] = float(np.median(sp["rs"]))
    return True


def _append_span_pt(spans: list, c: int, r: int, gap_lim: int, row_tol: int):
    if not any(_try_merge_span(sp, c, r, gap_lim, row_tol) for sp in spans):
        spans.append({"c0": c, "c1": c, "rs": [r], "r_med": float(r)})


def _col_top_row(fe: np.ndarray, r_lo: int, r_hi: int, col: int) -> int:
    ys = np.nonzero(fe[r_lo : r_hi + 1, col])[0]
    return int(r_lo + ys[0]) if len(ys) else -1


def _is_jamb_step(fe: np.ndarray, r_lo: int, r_hi: int, r_ref: int, start_c: int, step: int) -> bool:
    w = fe.shape[1]
    y0 = _col_top_row(fe, r_lo, r_hi, start_c)
    if y0 < 0:
        return True
    if y0 < r_ref + 3:
        return False
    return all(_col_top_row(fe, r_lo, r_hi, min(w - 1, max(0, start_c + step * k))) >= r_ref + 2 for k in range(3))


def _expand_jamb_left(fe: np.ndarray, c0: int, anchor: int, max_ext: int, r_lo: int, r_hi: int, r_ref: int) -> int:
    while c0 > 1 and (anchor - c0) < max_ext and not _is_jamb_step(fe, r_lo, r_hi, r_ref, c0 - 1, -1):
        c0 -= 1
    return c0


def _expand_jamb_right(fe: np.ndarray, c1: int, anchor: int, max_ext: int, r_lo: int, r_hi: int, r_ref: int) -> int:
    lim = fe.shape[1] - 2
    while c1 < lim and (c1 - anchor) < max_ext and not _is_jamb_step(fe, r_lo, r_hi, r_ref, c1 + 1, 1):
        c1 += 1
    return c1


def _expand_to_jambs(fe: np.ndarray, sp: dict, r_lo: int, r_hi: int, r_ref: int, res: float) -> tuple:
    max_ext = max(15, int(round(0.80 / res)))
    return (
        _expand_jamb_left(fe, sp["c0"], sp["c0"], max_ext, r_lo, r_hi, r_ref),
        _expand_jamb_right(fe, sp["c1"], sp["c1"], max_ext, r_lo, r_hi, r_ref),
    )


def _group_mullion_col(groups: list, c: int):
    if groups and c - groups[-1][1] <= 5:
        groups[-1][1] = c
    else:
        groups.append([c, c])


def _group_mullion_cols(cols: list, max_mw: int) -> list:
    groups = []
    for c in cols:
        _group_mullion_col(groups, c)
    return [g for g in groups if (g[1] - g[0] + 1) <= max_mw]


def _mullion_co_step(co_val: int, loc_fe: float) -> bool:
    return co_val > 0 and co_val >= loc_fe + 0.5


def _is_mullion_col(fe_y: list, co_max: list, idx: int) -> bool:
    loc = [y for y in fe_y[max(0, idx - 12) : min(len(fe_y), idx + 13)] if y > 0]
    if not loc:
        return False
    loc_fe = float(np.median(loc))
    return fe_y[idx] >= loc_fe + 1.5 or _mullion_co_step(co_max[idx], loc_fe)


def _detect_mullions(fe_y: list, co_max: list, c0: int, c1: int, res: float) -> list:
    margin = max(10, int(round(0.45 / res)))
    cols = [c0 + idx for idx in range(margin, (c1 - c0) - margin + 1) if _is_mullion_col(fe_y, co_max, idx)]
    return _group_mullion_cols(cols, max(5, int(round(0.18 / res))))


def _panel_sample_bounds(k: int, a: int, b: int, mullions: list, pad: int) -> tuple:
    s_a = mullions[k - 1][1] + pad if k > 0 else a + pad
    s_b = mullions[k][0] - pad + 1 if k < len(mullions) else b - pad
    return s_a, s_b


def _clamp_panel_floor_vis(fy: int, vis_v, r_lo: int, r_hi: int, a: int, b: int) -> int:
    if vis_v is None:
        return fy
    vys = np.nonzero(vis_v[r_lo : r_hi + 1, a:b])[0]
    return min(fy, int(r_lo + vys.min())) if len(vys) else fy


def _col_co_vals(co_max: list, c0: int, s_a: int, s_b: int) -> list:
    return [co_max[c - c0] for c in range(s_a, s_b) if 0 <= c - c0 < len(co_max) and co_max[c - c0] > 0]


def _panel_floor_row(co_max: list, c0: int, s_a: int, s_b: int, a: int, b: int, vis_v, r_lo: int, r_hi: int, r_ref: int, res: float):
    vals = _col_co_vals(co_max, c0, s_a, s_b)
    if len(vals) < max(5, int(round(0.10 / res))):
        return None
    fy = _clamp_panel_floor_vis(int(math.floor(float(np.median(vals)))) + 1, vis_v, r_lo, r_hi, a, b)
    return None if abs(fy - r_ref) > max(4, int(round(0.08 / res))) else fy


def _panel_spans_ok(p_ranges: list, res: float) -> bool:
    widths = [b - a for a, b in p_ranges]
    return min(widths) >= max(8, int(round(0.45 / res))) and (max(widths) / float(min(widths))) <= 2.2


def _diffs_monotone(diffs: list) -> bool:
    return all(d <= 0 for d in diffs) or all(d >= 0 for d in diffs)


def is_flush_coplanar_glass(panel_ys: list, res: float) -> bool:
    """Return True when two or more detected glass panels lie flush on one plane."""
    return len(panel_ys) >= 2 and (max(panel_ys) - min(panel_ys)) <= max(1, int(round(0.03 / res)))


def _panels_monotone_stepped(panel_ys: list, res: float) -> bool:
    diffs = [panel_ys[k + 1] - panel_ys[k] for k in range(len(panel_ys) - 1)]
    return _diffs_monotone(diffs) and (max(panel_ys) - min(panel_ys)) >= max(2, int(round(0.04 / res)))


def _build_panel_ranges(mullions: list, c0: int, c1: int) -> list:
    mids = [int(round(0.5 * (m[0] + m[1]))) for m in mullions]
    pts = [c0] + mids + [c1 + 1]
    return list(zip(pts[:-1], pts[1:]))


def _has_none(vals: list) -> bool:
    return any(v is None for v in vals)


def _solve_panel_rows(mullions: list, co_max: list, c0: int, c1: int, vis_v, r_lo: int, r_hi: int, r_ref: int, res: float):
    p_ranges = _build_panel_ranges(mullions, c0, c1)
    if not _panel_spans_ok(p_ranges, res):
        return None
    pad = max(2, int(round(0.04 / res)))
    fys = [_panel_floor_row(co_max, c0, *_panel_sample_bounds(k, a, b, mullions, pad), a, b, vis_v, r_lo, r_hi, r_ref, res) for k, (a, b) in enumerate(p_ranges)]
    if _has_none(fys):
        return None
    return (p_ranges, fys) if _panels_monotone_stepped(fys, res) else None


def _col_co_max(co_v: np.ndarray, r_lo: int, co_hi: int, c: int) -> int:
    nz = np.nonzero(co_v[r_lo : co_hi + 1, c])[0]
    return int(r_lo + nz[-1]) if len(nz) else -1


def _paint_aligned_panels(fe: np.ndarray, occ_v: np.ndarray, r_lo: int, h: int, r_ref: int, res: float, p_ranges: list, panel_ys: list):
    band_hi = min(h, max(max(panel_ys), r_ref) + max(2, int(round(0.04 / res))))
    for (a, b), fy in zip(p_ranges, panel_ys):
        fe[r_lo:fy, a:b], fe[fy:band_hi, a:b], occ_v[fy:band_hi, a:b] = False, True, False


def _align_span_view(fe: np.ndarray, co_v: np.ndarray, vis_v, occ_v: np.ndarray, sp: dict, res: float) -> bool:
    h, r_ref = fe.shape[0], int(round(sp["r_med"]))
    r_lo, r_hi = max(1, r_ref - max(5, int(round(0.14 / res)))), min(h - 2, r_ref + max(6, int(round(0.16 / res))))
    c0, c1 = _expand_to_jambs(fe, sp, r_lo, r_hi, r_ref, res)
    fe_y = [_col_top_row(fe, r_lo, r_hi, c) for c in range(c0, c1 + 1)]
    co_hi = min(r_hi, r_ref + max(3, int(round(0.08 / res))))
    co_max = [_col_co_max(co_v, r_lo, co_hi, c) for c in range(c0, c1 + 1)]
    mullions = _detect_mullions(fe_y, co_max, c0, c1, res)
    solved = _solve_panel_rows(mullions, co_max, c0, c1, vis_v, r_lo, r_hi, r_ref, res) if mullions else None
    if solved is None:
        return False
    _paint_aligned_panels(fe, occ_v, r_lo, h, r_ref, res, solved[0], solved[1])
    return True


def _align_glass_rotation(floor_env, pruned_out, close_occ, visited_mask, occ, rot: int, res: float) -> bool:
    po_r = np.rot90(pruned_out, rot)
    big = _large_bleed_mask(po_r, res)
    if not np.any(big):
        return False
    fe_r, co_r, occ_r = np.rot90(floor_env, rot), np.rot90(close_occ, rot), np.rot90(occ, rot)
    vis_r = np.rot90(visited_mask, rot) if visited_mask is not None else None
    changed = False
    for sp in _bleed_backed_spans(fe_r, big, res):
        changed |= _align_span_view(fe_r, co_r, vis_r, occ_r, sp, res)
    return changed


def align_glass_door_panels(
    floor_env: np.ndarray,
    pruned_out: np.ndarray,
    close_occ,
    visited_mask,
    occ: np.ndarray,
    resolution: float,
) -> bool:
    """Align stepped multi-pane glass doors across all 4 cardinal sides using ray-bleed and close hits."""
    if close_occ is None or not np.any(pruned_out) or not np.any(close_occ):
        return False
    res, changed = max(0.01, float(resolution)), False
    for rot in range(4):
        changed |= _align_glass_rotation(floor_env, pruned_out, close_occ, visited_mask, occ, rot, res)
    return changed
