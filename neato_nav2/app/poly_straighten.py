# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Cardinal wall-bow and monotone corner-staircase straightening with multi-pane door protection."""


def _step_axes_ok(ja, jb, pb, ax: str, jog_ax: str, edge_axis_fn) -> bool:
    return edge_axis_fn(ja, jb) == jog_ax and edge_axis_fn(jb, pb) == ax


def _step_wall_seg(p: list, idx: int, ax: str, jog_ax: str, dir0: int, max_step: float, arc_flags: list, edge_axis_fn):
    n = len(p)
    along, perp = (0, 1) if ax == "H" else (1, 0)
    je, pe = idx % n, (idx + 1) % n
    ja, jb, pb = p[je], p[(je + 1) % n], p[(pe + 1) % n]
    if arc_flags[je] or arc_flags[pe] or not _step_axes_ok(ja, jb, pb, ax, jog_ax, edge_axis_fn):
        return None
    jog = jb[perp] - ja[perp]
    if abs(jog) > max_step or (1 if pb[along] >= jb[along] else -1) != dir0:
        return None
    return (pe, (pe + 1) % n, abs(pb[along] - jb[along]), 0.5 * (jb[perp] + pb[perp]), jog)


def _is_run_interior(p: list, i: int, ax: str, max_step: float, arc_flags: list, edge_axis_fn) -> bool:
    """True when edge i is preceded by a compatible jog+parallel edge in the same wall run."""
    n = len(p)
    along, perp = (0, 1) if ax == "H" else (1, 0)
    jog_ax = "V" if ax == "H" else "H"
    je, pe = (i - 1) % n, (i - 2) % n
    if arc_flags[je] or arc_flags[pe]:
        return False
    pa, pb, ja, jb = p[pe], p[(pe + 1) % n], p[je], p[(je + 1) % n]
    if edge_axis_fn(pa, pb) != ax or edge_axis_fn(ja, jb) != jog_ax:
        return False
    d_cur = 1 if p[(i + 1) % n][along] >= p[i][along] else -1
    d_prv = 1 if pb[along] >= pa[along] else -1
    return d_cur == d_prv and abs(jb[perp] - ja[perp]) <= max_step


def _collect_wall_run(p: list, start: int, ax: str, res: float, arc_flags: list, edge_axis_fn) -> list:
    n = len(p)
    along, perp = (0, 1) if ax == "H" else (1, 0)
    jog_ax = "V" if ax == "H" else "H"
    max_step = max(2.0, 0.045 / res)
    a0, b0 = p[start % n], p[(start + 1) % n]
    dir0 = 1 if b0[along] >= a0[along] else -1
    segs = [(start % n, (start + 1) % n, abs(b0[along] - a0[along]), 0.5 * (a0[perp] + b0[perp]), 0.0)]
    idx = start + 1
    while len(segs) * 2 < n:
        nxt = _step_wall_seg(p, idx, ax, jog_ax, dir0, max_step, arc_flags, edge_axis_fn)
        if nxt is None:
            break
        segs.append(nxt)
        idx += 2
    return segs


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


def _pick_straight_target(segs: list, res: float):
    total_len = sum(s[2] for s in segs)
    longest = max(segs, key=lambda s: s[2])
    end_long = longest in (segs[0], segs[-1]) and longest[2] >= max(6.0, 0.30 / res)
    if _is_strict_monotone(segs) and (longest[2] >= 0.35 * total_len or end_long):
        return longest[3]
    med = _weighted_median_perp(segs)
    tol = max(2.5, 0.05 / res)
    in_band = sum(s[2] for s in segs if abs(s[3] - med) <= tol)
    return med if (in_band / max(1e-6, total_len)) >= 0.80 else None


def _count_distinct_levels(levels: list, pane_step: float) -> int:
    distinct = 1
    prev = levels[0]
    for pv in levels[1:]:
        if abs(pv - prev) >= pane_step:
            distinct += 1
            prev = pv
    return distinct


def _is_stepped_multi_pane(segs: list, res: float) -> bool:
    pane_len, pane_step = max(10.0, 0.55 / res), max(2.0, 0.035 / res)
    longs = [(s[2], s[3]) for s in segs if s[2] >= pane_len]
    if len(longs) < 2:
        return False
    distinct = _count_distinct_levels([pv for _, pv in longs], pane_step)
    if distinct >= 3:
        return True
    big_panes = sum(1 for ln, _ in longs if ln >= max(20.0, 0.90 / res))
    return distinct >= 2 and sum(s[2] for s in segs) >= max(30.0, 1.50 / res) and big_panes >= 2


def _run_dims_straightenable(segs: list, res: float) -> float:
    if _is_stepped_multi_pane(segs, res):
        return -2.0
    total_along = sum(s[2] for s in segs)
    perps = [s[3] for s in segs]
    perp_span = max(perps) - min(perps)
    is_tiny_step = perp_span <= max(1.2, 0.025 / res)
    min_along = max(6.0, 0.18 / res) if is_tiny_step else max(10.0, 0.55 / res)
    if perp_span < 0.5 or total_along < min_along:
        return -1.0
    if perp_span > max(5.0, 0.105 / res) or (perp_span / max(1e-6, total_along)) > 0.14:
        return -1.0
    return perp_span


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
    pane_step = max(1.8, 0.036 / res)
    min_pane_len = max(10.0, 0.48 / res)
    groups = []
    cur = [segs[0]]
    for seg in segs[1:]:
        cur_med = _weighted_median_perp(cur)
        # Never absorb a real narrow pane whose step is >= pane_step.
        if abs(seg[3] - cur_med) < pane_step:
            cur.append(seg)
        else:
            groups.append(cur)
            cur = [seg]
    groups.append(cur)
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


def _find_hook_end(out: list, i: int, ax: str, max_hook: float, max_dep: float, edge_axis_fn):
    n = len(out)
    along, perp = (0, 1) if ax == "H" else (1, 0)
    a, b = out[i], out[(i + 1) % n]
    dir0 = 1 if b[along] >= a[along] else -1
    base_p = b[perp]
    j = (i + 2) % n
    for steps in range(12):
        if j == i:
            return None
        cand = out[j]
        if abs(cand[along] - b[along]) > max_hook or abs(cand[perp] - base_p) > max_dep:
            return None
        nxt = out[(j + 1) % n]
        if steps >= 2 and abs(cand[perp] - base_p) <= 1.2 and edge_axis_fn(cand, nxt) == ax:
            if (nxt[along] - cand[along]) * dir0 >= 2.0:
                return steps, j, base_p
        j = (j + 1) % n
    return None


def _maybe_collapse_hook_at(out: list, i: int, drop: set, min_lead: float, max_hook: float, max_dep: float, edge_axis_fn):
    if i in drop:
        return
    n = len(out)
    a, b = out[i], out[(i + 1) % n]
    ax = edge_axis_fn(a, b)
    if ax not in ("H", "V"):
        return
    along, perp = (0, 1) if ax == "H" else (1, 0)
    if abs(b[along] - a[along]) < min_lead:
        return
    hit = _find_hook_end(out, i, ax, max_hook, max_dep, edge_axis_fn)
    if hit is None:
        return
    steps, j, base_p = hit
    if any((i + k) % n in drop for k in range(1, steps + 3)):
        return
    if abs(out[j][perp] - base_p) > 0.05:
        return
    drop.update((i + k) % n for k in range(1, steps + 2))
    out[j][perp] = base_p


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


def _try_straighten_at(p: list, i: int, res: float, arc_flags: list, edge_axis_fn) -> bool:
    ax = edge_axis_fn(p[i], p[(i + 1) % len(p)])
    if ax not in ("H", "V") or arc_flags[i]:
        return False
    if _is_run_interior(p, i, ax, max(2.0, 0.045 / res), arc_flags, edge_axis_fn):
        return False
    segs = _collect_wall_run(p, i, ax, res, arc_flags, edge_axis_fn)
    if len(segs) < 2:
        return False
    if _flatten_short_notches(p, segs, ax, res):
        return True
    dims = _run_dims_straightenable(segs, res)
    if dims == -2.0:
        return _flatten_stepped_panes(p, segs, ax, res)
    if dims < 0.0:
        return False
    target = _pick_straight_target(segs, res)
    if target is None:
        return False
    perp = 1 if ax == "H" else 0
    for ia, ib, _, _, _ in segs:
        p[ia][perp] = p[ib][perp] = target
    return True


def straighten_cardinal_wall_runs(p_in: list, resolution: float, edge_axis_fn, arc_edge_fn, clean_collinear_fn) -> list:
    """Flatten shallow multi-step cardinal wall bows and monotone corner staircases."""
    res = max(0.01, float(resolution))
    if res >= 0.035 or len(p_in) < 6:
        return p_in
    p = clean_collinear_fn(_collapse_micro_hooks([list(pt) for pt in p_in], res, edge_axis_fn))
    for _ in range(120):
        if len(p) < 6:
            break
        arc_flags = [arc_edge_fn(p, i, res) for i in range(len(p))]
        if not any(_try_straighten_at(p, i, res, arc_flags, edge_axis_fn) for i in range(len(p))):
            break
        p = clean_collinear_fn(p)
    return p
