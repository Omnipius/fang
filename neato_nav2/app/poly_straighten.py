# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Cardinal wall-bow and monotone corner-staircase straightening with multi-pane door protection."""


def _step_axes_ok(ja, jb, pb, ax: str, jog_ax: str, edge_axis_fn) -> bool:
    return edge_axis_fn(ja, jb) == jog_ax and edge_axis_fn(jb, pb) == ax


def _jog_step_ok(ja, jb, pb, along: int, perp: int, dir0: int, max_step: float) -> bool:
    return abs(jb[perp] - ja[perp]) <= max_step and (1 if pb[along] >= jb[along] else -1) == dir0


def _step_wall_seg(p: list, idx: int, ax: str, jog_ax: str, dir0: int, max_step: float, arc_flags: list, edge_axis_fn):
    n, (along, perp) = len(p), (0, 1) if ax == "H" else (1, 0)
    je, pe = idx % n, (idx + 1) % n
    ja, jb, pb = p[je], p[(je + 1) % n], p[(pe + 1) % n]
    if arc_flags[je] or arc_flags[pe] or not _step_axes_ok(ja, jb, pb, ax, jog_ax, edge_axis_fn) or not _jog_step_ok(ja, jb, pb, along, perp, dir0, max_step):
        return None
    return (pe, (pe + 1) % n, abs(pb[along] - jb[along]), 0.5 * (jb[perp] + pb[perp]), jb[perp] - ja[perp])


def _run_prev_axes_ok(p: list, pe: int, je: int, ax: str, jog_ax: str, edge_axis_fn) -> bool:
    return edge_axis_fn(p[pe], p[(pe + 1) % len(p)]) == ax and edge_axis_fn(p[je], p[(je + 1) % len(p)]) == jog_ax


def _edge_dir(p: list, idx: int, along: int) -> int:
    return 1 if p[(idx + 1) % len(p)][along] >= p[idx][along] else -1

def _is_run_interior(p: list, i: int, ax: str, max_step: float, arc_flags: list, edge_axis_fn) -> bool:
    """True when edge i is preceded by a compatible jog+parallel edge in the same wall run."""
    n, (along, perp) = len(p), (0, 1) if ax == "H" else (1, 0)
    je, pe = (i - 1) % n, (i - 2) % n
    if arc_flags[je] or arc_flags[pe] or not _run_prev_axes_ok(p, pe, je, ax, "V" if ax == "H" else "H", edge_axis_fn):
        return False
    return _edge_dir(p, i, along) == _edge_dir(p, pe, along) and abs(p[(je + 1) % n][perp] - p[je][perp]) <= max_step


def _is_reversing_tab_dims(seg_len: float, jog: float, res: float) -> bool:
    if seg_len > max(5.0, 0.12 / res):
        return False
    return seg_len <= max(4.0, 0.085 / res) or abs(jog) >= 1.5


def _is_reversing_end_tab(p: list, pe: int, ax: str, jog_ax: str, jog: float, seg_len: float, res: float, edge_axis_fn) -> bool:
    if not _is_reversing_tab_dims(seg_len, jog, res):
        return False
    n = len(p)
    perp = 1 if ax == "H" else 0
    pb, p_nxt = p[(pe + 1) % n], p[(pe + 2) % n]
    if edge_axis_fn(pb, p_nxt) != jog_ax:
        return False
    next_jog = p_nxt[perp] - pb[perp]
    return (next_jog * jog) < 0 and abs(next_jog) >= max(3.0, 0.06 / res)


def _is_reversing_start_tab(p: list, start: int, ax: str, jog_ax: str, segs: list, res: float, edge_axis_fn) -> bool:
    if len(segs) < 2 or not _is_reversing_tab_dims(segs[0][2], segs[1][4], res):
        return False
    n = len(p)
    perp = 1 if ax == "H" else 0
    prev_pt, cur_pt = p[(start - 1) % n], p[start % n]
    if edge_axis_fn(prev_pt, cur_pt) != jog_ax:
        return False
    prev_jog = cur_pt[perp] - prev_pt[perp]
    return (prev_jog * segs[1][4]) < 0 and abs(prev_jog) >= max(3.0, 0.06 / res)


def _next_wall_seg(p, idx, ax, jog_ax, dir0, max_step, arc_flags, res, edge_axis_fn):
    nxt = _step_wall_seg(p, idx, ax, jog_ax, dir0, max_step, arc_flags, edge_axis_fn)
    return None if (nxt is None or _is_reversing_end_tab(p, nxt[0], ax, jog_ax, nxt[4], nxt[2], res, edge_axis_fn)) else nxt


def _collect_wall_run(p: list, start: int, ax: str, res: float, arc_flags: list, edge_axis_fn) -> list:
    n, (along, perp), jog_ax = len(p), (0, 1) if ax == "H" else (1, 0), "V" if ax == "H" else "H"
    a0, b0, max_step = p[start % n], p[(start + 1) % n], max(2.0, 0.045 / res)
    dir0, idx = (1 if b0[along] >= a0[along] else -1), start + 1
    segs = [(start % n, (start + 1) % n, abs(b0[along] - a0[along]), 0.5 * (a0[perp] + b0[perp]), 0.0)]
    while len(segs) * 2 < n and (nxt := _next_wall_seg(p, idx, ax, jog_ax, dir0, max_step, arc_flags, res, edge_axis_fn)) is not None:
        segs.append(nxt)
        idx += 2
    return segs[1:] if _is_reversing_start_tab(p, start, ax, jog_ax, segs, res, edge_axis_fn) else segs


def _weighted_median_perp(segs: list):
    items = sorted((s[3], s[2]) for s in segs)
    half = 0.5 * sum(w for _, w in items)
    acc = 0.0
    for val, w in items:
        acc += w
        if acc >= half:
            return val
    return items[-1][0]


def _is_strict_monotone(segs: list) -> bool:
    jogs = [s[4] for s in segs[1:] if abs(s[4]) > 0.1]
    return bool(jogs) and (all(j > 0 for j in jogs) or all(j < 0 for j in jogs))


def _mono_long_ok(segs: list, longest, res: float, total_len: float) -> bool:
    return longest[2] >= 0.35 * total_len or (longest in (segs[0], segs[-1]) and longest[2] >= max(6.0, 0.30 / res))

def _pick_straight_target(segs: list, res: float):
    total_len, longest = sum(s[2] for s in segs), max(segs, key=lambda s: s[2])
    if _is_strict_monotone(segs) and _mono_long_ok(segs, longest, res, total_len): return longest[3]
    med, tol = _weighted_median_perp(segs), max(2.5, 0.05 / res)
    return med if (sum(s[2] for s in segs if abs(s[3] - med) <= tol) / max(1e-6, total_len)) >= 0.80 else None


def _count_distinct_levels(levels: list, pane_step: float) -> int:
    distinct = 1
    prev = levels[0]
    for pv in levels[1:]:
        if abs(pv - prev) >= pane_step:
            distinct += 1
            prev = pv
    return distinct


def _group_pane_clusters(segs: list, pane_step: float) -> list:
    groups = []
    cur = [segs[0]]
    for seg in segs[1:]:
        # Never absorb a real narrow pane whose step is >= pane_step.
        if abs(seg[3] - _weighted_median_perp(cur)) < pane_step:
            cur.append(seg)
        else:
            groups.append(cur)
            cur = [seg]
    groups.append(cur)
    return groups


def _pane_step(res: float) -> float:
    return max(1.6, 0.035 / res)


def _count_discrete_pane_levels(segs: list, longs: list, pane_step: float) -> int:
    distinct = 1
    prev_end, prev_pv = longs[0][1], longs[0][3]
    for st_i, en_i, _ln, pv in longs[1:]:
        max_jog = max((abs(segs[k][4]) for k in range(prev_end + 1, st_i + 1)), default=0.0)
        if abs(pv - prev_pv) >= pane_step and max_jog >= pane_step:
            distinct += 1
            prev_end, prev_pv = en_i, pv
    return distinct


def _cluster_long_panes(segs: list, res: float) -> list:
    pane_len, pane_step = max(10.0, 0.55 / res), _pane_step(res)
    longs = []
    idx = 0
    for grp in _group_pane_clusters(segs, pane_step):
        clen = sum(s[2] for s in grp)
        if clen >= pane_len:
            longs.append((idx, idx + len(grp) - 1, clen, _weighted_median_perp(grp)))
        idx += len(grp)
    return longs


def _two_big_panes_ok(segs: list, longs: list, res: float) -> bool:
    big = sum(1 for _st, _en, ln, _pv in longs if ln >= max(16.0, 0.70 / res))
    return big >= 2 and sum(s[2] for s in segs) >= max(30.0, 1.50 / res)


def _is_stepped_multi_pane(segs: list, res: float) -> bool:
    longs = _cluster_long_panes(segs, res)
    if len(longs) < 2:
        return False
    distinct = _count_discrete_pane_levels(segs, longs, _pane_step(res))
    return distinct >= 3 or (distinct >= 2 and _two_big_panes_ok(segs, longs, res))


def _span_in_bounds(perp_span: float, total_along: float, res: float) -> bool:
    min_along = max(4.5, 0.11 / res) if perp_span <= max(1.2, 0.025 / res) else max(10.0, 0.55 / res)
    return 0.5 <= perp_span <= max(5.0, 0.105 / res) and total_along >= min_along and (perp_span / max(1e-6, total_along)) <= 0.14

def _run_dims_straightenable(segs: list, res: float) -> float:
    if _is_stepped_multi_pane(segs, res): return -2.0
    perps = [s[3] for s in segs]
    perp_span = max(perps) - min(perps)
    return perp_span if _span_in_bounds(perp_span, sum(s[2] for s in segs), res) else -1.0


def _flatten_short_notches(p: list, segs: list, ax: str, res: float) -> bool:
    """Flatten <= 20 cm flanked 1-2 px dips/bumps or spikes inside cardinal walls/doors."""
    max_len = max(10.0, 0.20 / res)
    max_step = max(2.2, 0.045 / res)
    perp = 1 if ax == "H" else 0
    for k in range(1, len(segs) - 1):
        ia, ib, seg_len, pv, _ = segs[k]
        if seg_len > max_len:
            continue
        p_prev, p_next = segs[k - 1][3], segs[k + 1][3]
        if (pv - p_prev) * (pv - p_next) <= 0:
            continue
        d_prev, d_next = abs(pv - p_prev), abs(pv - p_next)
        if min(d_prev, d_next) <= max_step:
            p[ia][perp] = p[ib][perp] = p_prev if d_prev <= d_next else p_next
            return True
    return False


def _flatten_stepped_panes(p: list, segs: list, ax: str, res: float) -> bool:
    """Flatten 1-2 px micro-notches inside each panel of a stepped multi-pane door."""
    pane_step = _pane_step(res)
    min_pane_len = max(10.0, 0.48 / res)
    groups = _group_pane_clusters(segs, pane_step)
    perp = 1 if ax == "H" else 0
    changed = False
    for grp in groups:
        if sum(s[2] for s in grp) < min_pane_len:
            continue
        target = _weighted_median_perp(grp)
        for ia, ib, _, pv, _ in grp:
            if abs(pv - target) > 0.05:
                p[ia][perp] = p[ib][perp] = target
                changed = True
    return changed


def _hook_aligned_next(cand: list, nxt: list, ax: str, along: int, perp: int, base_p: float, dir0: int, edge_axis_fn) -> bool:
    return abs(cand[perp] - base_p) <= 1.2 and edge_axis_fn(cand, nxt) == ax and (nxt[along] - cand[along]) * dir0 >= 2.0


def _hook_step_oob(pt, b, along: int, perp: int, base_p: float, max_hook: float, max_dep: float) -> bool:
    return abs(pt[along] - b[along]) > max_hook or abs(pt[perp] - base_p) > max_dep

def _find_hook_end(out: list, i: int, ax: str, max_hook: float, max_dep: float, edge_axis_fn):
    n, (along, perp) = len(out), (0, 1) if ax == "H" else (1, 0)
    b, dir0, j = out[(i + 1) % n], _edge_dir(out, i, along), (i + 2) % n
    base_p = b[perp]
    for steps in range(12):
        if j == i or _hook_step_oob(out[j], b, along, perp, base_p, max_hook, max_dep): return None
        if steps >= 2 and _hook_aligned_next(out[j], out[(j + 1) % n], ax, along, perp, base_p, dir0, edge_axis_fn): return steps, j, base_p
        j = (j + 1) % n
    return None


def _hook_snap_ok(out: list, i: int, hit: tuple, ax: str, perp: int, drop: set, edge_axis_fn) -> bool:
    n = len(out)
    steps, j, base_p = hit
    j_next = (j + 1) % n
    if any((i + k) % n in drop for k in range(1, steps + 3)) or j_next in drop:
        return False
    return (
        abs(out[j][perp] - base_p) <= 0.25
        and abs(out[j_next][perp] - base_p) <= 0.25
        and edge_axis_fn(out[j_next], out[(j + 2) % n]) != ax
    )


def _hook_lead_ax(out: list, i: int, min_lead: float, edge_axis_fn):
    a, b = out[i], out[(i + 1) % len(out)]
    ax = edge_axis_fn(a, b)
    if ax not in ("H", "V"):
        return None, 0
    along, perp = (0, 1) if ax == "H" else (1, 0)
    return (ax, perp) if abs(b[along] - a[along]) >= min_lead else (None, 0)


def _maybe_collapse_hook_at(out: list, i: int, drop: set, min_lead: float, max_hook: float, max_dep: float, edge_axis_fn):
    if i in drop:
        return
    ax, perp = _hook_lead_ax(out, i, min_lead, edge_axis_fn)
    hit = _find_hook_end(out, i, ax, max_hook, max_dep, edge_axis_fn) if ax is not None else None
    if hit is None or not _hook_snap_ok(out, i, hit, ax, perp, drop, edge_axis_fn):
        return
    steps, j, base_p = hit
    n = len(out)
    drop.update((i + k) % n for k in range(1, steps + 2))
    out[j][perp] = out[(j + 1) % n][perp] = base_p


def _collapse_micro_hooks(p: list, res: float, edge_axis_fn) -> list:
    """Remove tiny <= 8 cm back-and-forth glass-reflection hooks on long cardinal walls."""
    max_hook = max(3.0, 0.085 / res)
    max_dep = max(3.0, 0.065 / res)
    min_lead = max(10.0, 0.40 / res)
    if len(p) < 8:
        return p
    out = [list(pt) for pt in p]
    drop = set()
    for i in range(len(out)):
        _maybe_collapse_hook_at(out, i, drop, min_lead, max_hook, max_dep, edge_axis_fn)
    return [pt for idx, pt in enumerate(out) if idx not in drop] if drop else p


def _bevel_axes_ok(a, b, c, d, e, edge_axis_fn):
    ax1, ax2 = edge_axis_fn(a, b), edge_axis_fn(d, e)
    if {ax1, ax2} == {"H", "V"} and edge_axis_fn(b, c) == ax2 and edge_axis_fn(c, d) == ax1:
        return ax1
    return None


def _bevel_dims_ok(a, b, c, d, e, al1: int, al2: int, max_step: float, min_wall: float) -> bool:
    return min(abs(b[al1] - a[al1]), abs(e[al2] - d[al2])) >= min_wall and max(abs(c[al2] - b[al2]), abs(d[al1] - c[al1])) <= max_step


def _bevel_dirs_ok(a, b, c, d, e, al1: int, al2: int) -> bool:
    return (c[al2] - b[al2]) * (e[al2] - d[al2]) > 0 and (d[al1] - c[al1]) * (b[al1] - a[al1]) > 0


def _bevel_match(a, b, c, d, e, max_step: float, min_wall: float, edge_axis_fn):
    ax1 = _bevel_axes_ok(a, b, c, d, e, edge_axis_fn)
    if ax1 is None:
        return None
    al1, al2 = (0, 1) if ax1 == "H" else (1, 0)
    if not (_bevel_dims_ok(a, b, c, d, e, al1, al2, max_step, min_wall) and _bevel_dirs_ok(a, b, c, d, e, al1, al2)):
        return None
    return [d[0], b[1]] if ax1 == "H" else [b[0], d[1]]


def _bevel_pass(cur: list, res: float, arc_flags: list, max_step: float, min_wall: float, edge_axis_fn, clean_collinear_fn):
    n = len(cur)
    for i in range(n):
        if any(arc_flags[(i + d) % n] for d in range(-1, 3)):
            continue
        pt = _bevel_match(cur[(i - 1) % n], cur[i], cur[(i + 1) % n], cur[(i + 2) % n], cur[(i + 3) % n], max_step, min_wall, edge_axis_fn)
        if pt is None:
            continue
        cur[i] = pt
        drop = {(i + 1) % n, (i + 2) % n}
        return clean_collinear_fn([q for idx, q in enumerate(cur) if idx not in drop]), True
    return cur, False


def _square_corner_bevels(p: list, res: float, arc_edge_fn, edge_axis_fn, clean_collinear_fn) -> list:
    """Square tiny monotone 90-deg corner bevels without touching reversing cabinet end tabs."""
    max_step = max(2.0, min(3.1, 0.062 / res))
    min_wall = max(8.0, 0.20 / res)
    cur = [list(pt) for pt in p]
    for _ in range(12):
        if len(cur) < 6:
            break
        arc_flags = [arc_edge_fn(cur, k, res) for k in range(len(cur))]
        cur, replaced = _bevel_pass(cur, res, arc_flags, max_step, min_wall, edge_axis_fn, clean_collinear_fn)
        if not replaced:
            break
    return cur


def _bumpout_devs_ok(p: list, i: int, gap: int, perp: int, b_p: float, c_p: float, res: float) -> bool:
    n = len(p)
    lo_p, hi_p = min(b_p, c_p), max(b_p, c_p)
    devs = [p[(i + k) % n][perp] for k in range(2, gap)]
    if not devs or (min(devs) < lo_p - 0.5 and max(devs) > hi_p + 0.5):
        return False
    return 1.5 <= max(abs(v - b_p) for v in devs) <= max(12.0, 0.50 / res)


def _bumpout_arms_ok(a, b, c, d, along: int, perp: int, res: float) -> bool:
    span = (c[along] - b[along]) * (1 if b[along] >= a[along] else -1)
    return 0 < span <= max(20.0, 1.15 / res) and min(abs(b[along] - a[along]), abs(d[along] - c[along])) >= max(12.0, 0.30 / res) and 0.5 <= abs(b[perp] - c[perp]) <= max(2.1, 0.042 / res)

def _bumpout_valid(p: list, i: int, gap: int, ax: str, res: float, edge_axis_fn) -> bool:
    n, (along, perp) = len(p), (0, 1) if ax == "H" else (1, 0)
    a, b, c, d = p[i], p[(i + 1) % n], p[(i + gap) % n], p[(i + gap + 1) % n]
    if edge_axis_fn(c, d) != ax or (b[along] - a[along]) * (d[along] - c[along]) <= 0 or not _bumpout_arms_ok(a, b, c, d, along, perp, res):
        return False
    return _bumpout_devs_ok(p, i, gap, perp, b[perp], c[perp], res)


def _seg_cross_hv(a, b, c, d) -> bool:
    x0, x1 = min(a[0], b[0]), max(a[0], b[0])
    y0, y1 = min(a[1], b[1]), max(a[1], b[1])
    u0, u1 = min(c[0], d[0]), max(c[0], d[0])
    v0, v1 = min(c[1], d[1]), max(c[1], d[1])
    return x0 < u1 and u0 < x1 and y0 < v1 and v0 < y1


def _align_would_cross(p: list, move_i: int, perp: int, ref_p: float) -> bool:
    n = len(p)
    pm, m2, m3 = (move_i - 1) % n, (move_i + 1) % n, (move_i + 2) % n
    new_a, new_b = list(p[move_i]), list(p[m2])
    new_a[perp] = new_b[perp] = ref_p
    # Reject if either adjacent perp edge collapses/inverts or any moved segment crosses another edge.
    if (p[move_i][perp] - p[pm][perp]) * (new_a[perp] - p[pm][perp]) <= 0:
        return True
    if (p[m3][perp] - p[m2][perp]) * (p[m3][perp] - new_b[perp]) <= 0:
        return True
    skip = {pm, move_i, m2}
    for k in range(n):
        if k not in skip and _seg_cross_hv(new_a, new_b, p[k], p[(k + 1) % n]):
            return True
    return False


def _bumpout_arms_perp(p: list, move_i: int, perp_ax: str, edge_axis_fn) -> bool:
    n = len(p)
    return edge_axis_fn(p[(move_i - 1) % n], p[move_i]) == perp_ax and edge_axis_fn(p[(move_i + 1) % n], p[(move_i + 2) % n]) == perp_ax


def _pick_bumpout_move(p: list, i: int, gap: int, along: int, perp: int) -> tuple:
    n = len(p)
    l1 = abs(p[(i + 1) % n][along] - p[i][along])
    l2 = abs(p[(i + gap + 1) % n][along] - p[(i + gap) % n][along])
    return ((i + gap) % n, p[i][perp]) if l1 >= l2 else (i, p[(i + gap) % n][perp])


def _bumpout_has_arc(arc_flags: list, i: int, gap: int, n: int) -> bool:
    return any(arc_flags[(i + k) % n] for k in range(-1, gap + 2))

def _bumpout_ready(p: list, i: int, gap: int, ax: str, res: float, arc_flags: list, edge_axis_fn) -> bool:
    return ax in ("H", "V") and not _bumpout_has_arc(arc_flags, i, gap, len(p)) and _bumpout_valid(p, i, gap, ax, res, edge_axis_fn)


def _try_align_bumpout_at(p: list, i: int, gap: int, res: float, arc_flags: list, edge_axis_fn) -> bool:
    n, ax = len(p), edge_axis_fn(p[i], p[(i + 1) % len(p)])
    if not _bumpout_ready(p, i, gap, ax, res, arc_flags, edge_axis_fn):
        return False
    along, perp = (0, 1) if ax == "H" else (1, 0)
    move_i, ref_p = _pick_bumpout_move(p, i, gap, along, perp)
    if not _bumpout_arms_perp(p, move_i, "V" if ax == "H" else "H", edge_axis_fn) or _align_would_cross(p, move_i, perp, ref_p):
        return False
    p[move_i][perp] = p[(move_i + 1) % n][perp] = ref_p
    return True

def _align_bumpouts_step(cur: list, res: float, arc_flags: list, edge_axis_fn) -> bool:
    n = len(cur)
    return any(_try_align_bumpout_at(cur, i, gap, res, arc_flags, edge_axis_fn) for gap in (4, 5, 6) if gap + 2 < n for i in range(n))

def _align_walls_across_bumpouts(p: list, res: float, arc_edge_fn, edge_axis_fn, clean_collinear_fn) -> list:
    """Align collinear cardinal wall segments separated by a single compact bump-out."""
    cur = [list(pt) for pt in p]
    for _ in range(12):
        if len(cur) < 8 or not _align_bumpouts_step(cur, res, [arc_edge_fn(cur, k, res) for k in range(len(cur))], edge_axis_fn):
            break
        cur = clean_collinear_fn(cur)
    return cur


def _apply_straight_run(p: list, segs: list, ax: str, res: float) -> bool:
    dims = _run_dims_straightenable(segs, res)
    if dims == -2.0:
        return _flatten_stepped_panes(p, segs, ax, res)
    target = None if dims < 0.0 else _pick_straight_target(segs, res)
    if target is None:
        return False
    perp = 1 if ax == "H" else 0
    for ia, ib, _, _, _ in segs:
        p[ia][perp] = p[ib][perp] = target
    return True


def _try_straighten_at(p: list, i: int, res: float, arc_flags: list, edge_axis_fn) -> bool:
    ax = edge_axis_fn(p[i], p[(i + 1) % len(p)])
    if ax not in ("H", "V") or arc_flags[i] or _is_run_interior(p, i, ax, max(2.0, 0.045 / res), arc_flags, edge_axis_fn):
        return False
    segs = _collect_wall_run(p, i, ax, res, arc_flags, edge_axis_fn)
    if len(segs) < 2:
        return False
    return True if _flatten_short_notches(p, segs, ax, res) else _apply_straight_run(p, segs, ax, res)


def _run_straighten_loop(p: list, res: float, edge_axis_fn, arc_edge_fn, clean_collinear_fn) -> list:
    for _ in range(120):
        if len(p) < 6:
            break
        arc_flags = [arc_edge_fn(p, i, res) for i in range(len(p))]
        if not any(_try_straighten_at(p, i, res, arc_flags, edge_axis_fn) for i in range(len(p))):
            break
        p = clean_collinear_fn(p)
    return p


def straighten_cardinal_wall_runs(p_in: list, resolution: float, edge_axis_fn, arc_edge_fn, clean_collinear_fn) -> list:
    """Flatten shallow multi-step cardinal wall bows and monotone corner staircases."""
    res = max(0.01, float(resolution))
    if res >= 0.035 or len(p_in) < 6:
        return p_in
    p = clean_collinear_fn([list(pt) for pt in p_in])
    for _hook_round in range(6):
        hooked = _collapse_micro_hooks(p, res, edge_axis_fn)
        if len(hooked) < len(p):
            p = clean_collinear_fn(hooked)
        p = _run_straighten_loop(p, res, edge_axis_fn, arc_edge_fn, clean_collinear_fn)
        hooked2 = _collapse_micro_hooks(p, res, edge_axis_fn)
        if len(hooked2) >= len(p):
            break
        p = clean_collinear_fn(hooked2)
    p = _square_corner_bevels(p, res, arc_edge_fn, edge_axis_fn, clean_collinear_fn)
    p = _align_walls_across_bumpouts(p, res, arc_edge_fn, edge_axis_fn, clean_collinear_fn)
    return _run_straighten_loop(p, res, edge_axis_fn, arc_edge_fn, clean_collinear_fn)
