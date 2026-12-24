# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure helpers for poly_straighten wall-run flattening and hook collapsing."""


def run_interior_skip(p: list, je: int, pe: int, ax: str, arc_flags: list, prev_ok_fn, edge_axis_fn) -> bool:
    jog_ax = "V" if ax == "H" else "H"
    return bool(arc_flags[je] or arc_flags[pe] or not prev_ok_fn(p, pe, je, ax, jog_ax, edge_axis_fn))


def wall_run_step_axes(ax: str) -> tuple:
    along, perp = (0, 1) if ax == "H" else (1, 0)
    return along, perp, ("V" if ax == "H" else "H")


def init_wall_run_seg(p: list, start: int, along: int, perp: int) -> tuple:
    n = len(p)
    a0, b0 = p[start % n], p[(start + 1) % n]
    dir0 = 1 if b0[along] >= a0[along] else -1
    return (start % n, (start + 1) % n, abs(b0[along] - a0[along]), 0.5 * (a0[perp] + b0[perp]), 0.0), dir0


def jogs_all_same_sign(jogs: list) -> bool:
    return all(j > 0 for j in jogs) or all(j < 0 for j in jogs)


def weighted_inlier_ratio(segs: list, med: float, tol: float, total_len: float) -> float:
    return sum(s[2] for s in segs if abs(s[3] - med) <= tol) / max(1e-6, total_len)


def notch_flanks_same_side(pv: float, p_prev: float, p_next: float) -> bool:
    return (pv - p_prev) * (pv - p_next) > 0


def flatten_notch_at(p: list, segs: list, k: int, perp: int, max_len: float, max_step: float) -> bool:
    ia, ib, seg_len, pv, _ = segs[k]
    if seg_len > max_len:
        return False
    p_prev, p_next = segs[k - 1][3], segs[k + 1][3]
    if not notch_flanks_same_side(pv, p_prev, p_next):
        return False
    d_prev, d_next = abs(pv - p_prev), abs(pv - p_next)
    if min(d_prev, d_next) > max_step:
        return False
    p[ia][perp] = p[ib][perp] = p_prev if d_prev <= d_next else p_next
    return True


def flatten_pane_group(p: list, grp: list, perp: int, target: float) -> bool:
    changed = False
    for ia, ib, _, pv, _ in grp:
        if abs(pv - target) > 0.05:
            p[ia][perp] = p[ib][perp] = target
            changed = True
    return changed


def hook_hit_at(out: list, j: int, steps: int, ax: str, along: int, perp: int, base_p: float, dir0: int, edge_axis_fn, aligned_fn) -> bool:
    return steps >= 2 and aligned_fn(out[j], out[(j + 1) % len(out)], ax, along, perp, base_p, dir0, edge_axis_fn)


def clean_if_shorter(p: list, cand: list, clean_fn) -> tuple:
    if len(cand) < len(p):
        return clean_fn(cand), True
    return p, False


def filter_dropped(orig: list, out: list, drop: set) -> list:
    return [pt for idx, pt in enumerate(out) if idx not in drop] if drop else orig
