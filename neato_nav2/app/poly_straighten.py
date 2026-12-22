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


def _is_stepped_multi_pane(segs: list, res: float) -> bool:
    pane_len, pane_step = max(10.0, 0.55 / res), max(2.0, 0.035 / res)
    longs = [s[3] for s in segs if s[2] >= pane_len]
    if len(longs) < 3:
        return False
    distinct = 1
    prev = longs[0]
    for pv in longs[1:]:
        if abs(pv - prev) >= pane_step:
            distinct += 1
            prev = pv
    return distinct >= 3


def _run_dims_straightenable(segs: list, res: float) -> float:
    if _is_stepped_multi_pane(segs, res):
        return -1.0
    total_along = sum(s[2] for s in segs)
    perps = [s[3] for s in segs]
    perp_span = max(perps) - min(perps)
    if perp_span < 0.5 or total_along < max(10.0, 0.55 / res):
        return -1.0
    if perp_span > max(5.0, 0.105 / res) or (perp_span / max(1e-6, total_along)) > 0.14:
        return -1.0
    return perp_span


def _try_straighten_at(p: list, i: int, res: float, arc_flags: list, edge_axis_fn) -> bool:
    ax = edge_axis_fn(p[i], p[(i + 1) % len(p)])
    if ax not in ("H", "V") or arc_flags[i]:
        return False
    if _is_run_interior(p, i, ax, max(2.0, 0.045 / res), arc_flags, edge_axis_fn):
        return False
    segs = _collect_wall_run(p, i, ax, res, arc_flags, edge_axis_fn)
    if len(segs) < 2 or _run_dims_straightenable(segs, res) < 0.0:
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
    p = [list(pt) for pt in p_in]
    for _ in range(120):
        if len(p) < 6:
            break
        arc_flags = [arc_edge_fn(p, i, res) for i in range(len(p))]
        if not any(_try_straighten_at(p, i, res, arc_flags, edge_axis_fn) for i in range(len(p))):
            break
        p = clean_collinear_fn(p)
    return p
