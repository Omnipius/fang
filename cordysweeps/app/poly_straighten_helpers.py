# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure zero-nesting helpers for poly_straighten wall-run flattening and hook collapsing."""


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


def _flatten_one_pane(p: list, ia: int, ib: int, pv: float, perp: int, target: float) -> bool:
    if abs(pv - target) <= 0.05:
        return False
    p[ia][perp] = p[ib][perp] = target
    return True


def flatten_pane_group(p: list, grp: list, perp: int, target: float) -> bool:
    changed = False
    for ia, ib, _, pv, _ in grp:
        changed = _flatten_one_pane(p, ia, ib, pv, perp, target) or changed
    return changed


def hook_hit_at(out: list, j: int, steps: int, ax: str, along: int, perp: int, base_p: float, dir0: int, edge_axis_fn, aligned_fn) -> bool:
    return steps >= 2 and aligned_fn(out[j], out[(j + 1) % len(out)], ax, along, perp, base_p, dir0, edge_axis_fn)


def clean_if_shorter(p: list, cand: list, clean_fn) -> tuple:
    if len(cand) < len(p):
        return clean_fn(cand), True
    return p, False


def filter_dropped(orig: list, out: list, drop: set) -> list:
    if not drop:
        return orig
    return [pt for _idx, pt in filter(lambda ip: ip[0] not in drop, enumerate(out))]


def step_distinct_level(state: list, pv: float, pane_step: float) -> None:
    if abs(pv - state[1]) >= pane_step:
        state[0], state[1] = state[0] + 1, pv


def step_pane_group(groups: list, cur: list, seg, pane_step: float, med_fn) -> list:
    if abs(seg[3] - med_fn(cur)) < pane_step:
        cur.append(seg)
        return cur
    groups.append(cur)
    return [seg]


def step_discrete_pane(segs: list, state: list, st_i: int, en_i: int, pv: float, pane_step: float) -> None:
    max_jog = max((abs(segs[k][4]) for k in range(state[1] + 1, st_i + 1)), default=0.0)
    if abs(pv - state[2]) >= pane_step and max_jog >= pane_step:
        state[0], state[1], state[2] = state[0] + 1, en_i, pv


def maybe_add_long_pane(longs: list, idx: int, grp: list, pane_len: float, med_fn) -> int:
    clen = sum(s[2] for s in grp)
    if clen >= pane_len:
        longs.append((idx, idx + len(grp) - 1, clen, med_fn(grp)))
    return idx + len(grp)


def hook_step_check(out: list, j: int, b, steps: int, ax: str, along: int, perp: int, base_p: float, dir0: int, max_hook: float, max_dep: float, edge_axis_fn, oob_fn, aligned_fn):
    if oob_fn(out[j], b, along, perp, base_p, max_hook, max_dep):
        return False
    return (steps, j, base_p) if hook_hit_at(out, j, steps, ax, along, perp, base_p, dir0, edge_axis_fn, aligned_fn) else None


def bevel_cand_at(cur: list, i: int, n: int, arc_flags: list, max_step: float, min_wall: float, edge_axis_fn, match_fn):
    if any(arc_flags[(i + d) % n] for d in range(-1, 3)):
        return None
    return match_fn(cur[(i - 1) % n], cur[i], cur[(i + 1) % n], cur[(i + 2) % n], cur[(i + 3) % n], max_step, min_wall, edge_axis_fn)


def bumpout_cross_at(p: list, k: int, n: int, skip: set, new_a, new_b, cross_fn) -> bool:
    return k not in skip and cross_fn(new_a, new_b, p[k], p[(k + 1) % n])
