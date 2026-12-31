# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Kinematic edge-corner expansion, tangent re-engage arcs, and waypoint subdivision."""

import math

import numpy as np

from planner.edge_planner_helpers import (
    add_mid_if_corner, cand_rot_back_ok, closed_ring_flag, expand_arc_or_nudge,
    in_start_xy, in_yaw_from_delta, maybe_set_mid_wp_yaw, needs_stripe_rotate,
    out_yaw_from_next, reacq_step_check, ring_edge_d_yaw, safe_mid_reengage,
    sample_arc_pt, subdiv_chain_valid, subdiv_leg_yaw_update, subdiv_straight_skip,
    try_nudge_out_step, update_best_pull,
)
from planner.grid_routing import (
    DEFAULT_FRONT_X, DEFAULT_HALF_W, DEFAULT_REAR_R, _line_clear_on_mask,
    _min_rot_clearance_m, _route_on_mask, _wrap_angle,
    d_shape_min_clearance_m, has_wall_on_map,
)
from planner.ring_cleaner import choose_loop_entry_mid_edge


def _mk_edge_wp(base: dict, x: float, y: float, yaw: float, phase: str, action: str, ctx: dict, **extra) -> dict:
    ws = ctx.get("wall_sensor", "right")
    out = {
        "x": round(float(x), 3), "y": round(float(y), 3), "yaw": round(float(_wrap_angle(yaw)), 3),
        "zone_id": base["zone_id"], "zone_name": base["zone_name"], "phase": phase, "action": action,
        "wall_right": bool(has_wall_on_map(x, y, yaw, ctx["solid_obs"], ctx["res"], ctx["ox"], ctx["oy"], ctx["h"], ctx["w"], ctx["d_half_w"], wall_sensor=ws)),
    }
    out.update(extra)
    return out


def _pose_clr(x: float, y: float, yaw: float, ctx: dict) -> float:
    return d_shape_min_clearance_m(
        x, y, yaw, ctx["obs_dist_m"], ctx["res"], ctx["ox"], ctx["oy"], ctx["h"], ctx["w"],
        ctx["d_front_x"], ctx["d_half_w"], ctx["d_rear_r"],
        chassis_shape=ctx.get("chassis_shape", "d_shape"), chassis_radius_m=ctx.get("chassis_radius_m"),
        corner_r=float(ctx.get("corner_r", 0.018)),
    )


def _rot_clr(x: float, y: float, ya: float, yb: float, ctx: dict) -> float:
    return _min_rot_clearance_m(
        x, y, ya, yb, ctx["obs_dist_m"], ctx["res"], ctx["ox"], ctx["oy"], ctx["h"], ctx["w"],
        ctx["d_front_x"], ctx["d_half_w"], ctx["d_rear_r"],
        chassis_shape=ctx.get("chassis_shape", "d_shape"), chassis_radius_m=ctx.get("chassis_radius_m"),
        corner_r=float(ctx.get("corner_r", 0.018)),
    )


def _in_edge_safe(x: float, y: float, ctx: dict) -> bool:
    r = int(round((ctx["h"] - 1) - (y - ctx["oy"]) / ctx["res"]))
    c = int(round((x - ctx["ox"]) / ctx["res"]))
    return 0 <= r < ctx["h"] and 0 <= c < ctx["w"] and bool(ctx["edge_safe"][r, c])


def _arc_pose_safe(ax: float, ay: float, ayaw: float, ctx: dict) -> bool:
    return _in_edge_safe(ax, ay, ctx) and _pose_clr(ax, ay, ayaw, ctx) >= 0.008


def _collect_arc_pts(px, py, ux_out, uy_out, s_end, r_arc, sign_d, alpha0, yaw_out, n_arc: int, ctx: dict) -> list:
    out, k, ok = [], 1, True
    while k <= n_arc and ok:
        pt = sample_arc_pt(px, py, ux_out, uy_out, s_end, r_arc, sign_d, alpha0, yaw_out, k, n_arc, _wrap_angle)
        ok = _arc_pose_safe(pt[0], pt[1], pt[2], ctx)
        out.append(pt)
        k += 1
    return out if ok else []


def _sample_inside_arc(px, py, bx, by, yaw_out, l_out, ctx: dict) -> list:
    ux_out, uy_out = math.cos(yaw_out), math.sin(yaw_out)
    s0, d0 = (bx - px) * ux_out + (by - py) * uy_out, (bx - px) * (-uy_out) + (by - py) * ux_out
    lat_d = abs(d0)
    if lat_d < 0.035 or l_out < max(0.28, s0 + 0.28):
        return []
    sign_d = 1.0 if d0 >= 0.0 else -1.0
    arc_s = min(max(0.24, min(0.40, math.sqrt(max(0.0, 2.0 * lat_d - lat_d * lat_d)))), max(0.22, l_out - 0.08 - s0))
    r_arc = (arc_s * arc_s + lat_d * lat_d) / (2.0 * lat_d)
    if r_arc < 0.80:
        return []
    return _collect_arc_pts(px, py, ux_out, uy_out, s0 + arc_s, r_arc, sign_d, 2.0 * math.atan2(lat_d, arc_s), yaw_out, max(4, min(7, int(math.ceil(arc_s / 0.065)))), ctx)


def _nudge_pos_valid(nx_eff: float, ny_eff: float, bx: float, by: float, yaw_out: float, work_wps: list, i: int, ctx: dict) -> bool:
    if not _in_edge_safe(nx_eff, ny_eff, ctx) or _pose_clr(nx_eff, ny_eff, yaw_out, ctx) < 0.008:
        return False
    if math.hypot(nx_eff - bx, ny_eff - by) < 0.04:
        return False
    return i + 2 >= len(work_wps) or math.hypot(float(work_wps[i + 2]["x"]) - nx_eff, float(work_wps[i + 2]["y"]) - ny_eff) >= 0.04


def _apply_nudge_or_mid(expanded: list, work_wps: list, i: int, bx: float, by: float, nx_eff: float, ny_eff: float, yaw_out: float, ctx: dict) -> None:
    if not work_wps[i + 1].get("corner"):
        work_wps[i + 1]["x"], work_wps[i + 1]["y"] = round(nx_eff, 3), round(ny_eff, 3)
        work_wps[i + 1]["_in_start"], work_wps[i + 1]["_in_yaw"] = (bx, by), yaw_out
        return
    mx, my = 0.5 * (bx + nx_eff), 0.5 * (by + ny_eff)
    if safe_mid_reengage(mx, my, yaw_out, ctx, _in_edge_safe, _pose_clr):
        expanded.append(_mk_edge_wp(work_wps[i], mx, my, yaw_out, "edge_reengage", "drive", ctx))


def _nudge_next_wp_fallback(expanded: list, work_wps: list, i: int, px, py, bx, by, yaw_out, l_out, ctx: dict):
    ux_out, uy_out = math.cos(yaw_out), math.sin(yaw_out)
    par = (bx - px) * ux_out + (by - py) * uy_out
    lat_x, lat_y = (bx - px) - par * ux_out, (by - py) - par * uy_out
    lat_d = math.hypot(lat_x, lat_y)
    if lat_d < 0.04:
        return
    keep = max(0.0, (lat_d - max(0.0, (l_out - 0.18) * 0.32)) / lat_d)
    nx_eff, ny_eff = float(work_wps[i + 1]["x"]) + lat_x * keep, float(work_wps[i + 1]["y"]) + lat_y * keep
    if _nudge_pos_valid(nx_eff, ny_eff, bx, by, yaw_out, work_wps, i, ctx):
        _apply_nudge_or_mid(expanded, work_wps, i, bx, by, nx_eff, ny_eff, yaw_out, ctx)


def _pull_inside_corner(px: float, py: float, ux_in: float, uy_in: float, yaw_in: float, ctx: dict) -> tuple:
    best, pulls, idx, done = [px, py, -1e9], (0.0, 0.02, 0.04, 0.06), 0, False
    while idx < len(pulls) and not done:
        tx, ty = px - pulls[idx] * ux_in, py - pulls[idx] * uy_in
        done, idx = update_best_pull(best, tx, ty, _pose_clr(tx, ty, yaw_in, ctx)), idx + 1
    return best[0], best[1]


def _pick_inside_corner_pose(px: float, py: float, ux_in: float, uy_in: float, yaw_in: float, yaw_out: float, l_in: float, ctx: dict, pref_back: float = 0.065):
    px, py = _pull_inside_corner(px, py, ux_in, uy_in, yaw_in, ctx)
    max_back, pref = max(0.0, min(0.120, l_in - 0.04)), max(0.035, min(0.120, float(pref_back)))
    cands = sorted({round(pref, 3), 0.065, 0.075, 0.085, 0.100, 0.120})
    hit = next(filter(lambda b: cand_rot_back_ok(b, max_back, px, py, ux_in, uy_in, yaw_in, yaw_out, ctx, _rot_clr), cands), None)
    return px, py, (hit if hit is not None else min(pref, max_back))


def _expand_inside_corner(expanded: list, work_wps: list, i: int, end_idx: int, yaw_in, yaw_out, l_in, l_out, ctx: dict):
    p_cur, ux_in, uy_in = work_wps[i], math.cos(yaw_in), math.sin(yaw_in)
    px, py, best_back = _pick_inside_corner_pose(float(p_cur["x"]), float(p_cur["y"]), ux_in, uy_in, yaw_in, yaw_out, l_in, ctx, pref_back=float(p_cur.get("backup_m") or 0.065))
    bx, by = px - best_back * ux_in, py - best_back * uy_in
    expanded.append(_mk_edge_wp(p_cur, px, py, yaw_in, "edge", "drive", ctx, corner="inside", next_yaw=round(yaw_out, 3)))
    if best_back >= 0.015:
        expanded.append(_mk_edge_wp(p_cur, bx, by, yaw_in, "edge_rev", "reverse", ctx, dist_m=round(best_back, 3)))
    arc_wps = _sample_inside_arc(px, py, bx, by, yaw_out, l_out, ctx)
    expanded.append(_mk_edge_wp(p_cur, bx, by, yaw_out, "edge", "rotate", ctx))
    expand_arc_or_nudge(expanded, work_wps, i, end_idx, px, py, bx, by, yaw_out, l_out, arc_wps, ctx, _mk_edge_wp, _nudge_next_wp_fallback)


def _nudge_outside_corner_pivot(px: float, py: float, yaw_in: float, yaw_out: float, ctx: dict):
    base_r_clr = _rot_clr(px, py, yaw_in, yaw_out, ctx)
    if base_r_clr >= 0.006:
        return px, py
    ux_in, uy_in, state, fwds, i, done = math.cos(yaw_in), math.sin(yaw_in), [px, py, base_r_clr], (0.02, 0.04, 0.06), 0, False
    while i < len(fwds) and not done:
        done, i = try_nudge_out_step(state, fwds[i], ux_in, uy_in, yaw_in, yaw_out, ctx, _pose_clr, _rot_clr), i + 1
    return state[0], state[1]


def _reacq_step_val(ok: bool, d_reacq: float, step_v: float) -> float:
    return step_v if ok else d_reacq


def _reacq_steps(max_bk: float) -> list:
    raw = (round(x, 3) for x in (0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, max_bk))
    return sorted(set(filter(lambda v: v <= max_bk + 1e-4, raw)))


def _find_reacq_backup_m(px: float, py: float, yaw_out: float, max_bk: float, ctx: dict) -> float:
    ux_out, uy_out, steps = math.cos(yaw_out), math.sin(yaw_out), _reacq_steps(max_bk)
    d_reacq, i, cont = 0.0, 0, True
    while i < len(steps) and cont:
        ok, has_wall = reacq_step_check(px, py, ux_out, uy_out, yaw_out, steps[i], ctx, _pose_clr, lambda *a: has_wall_on_map(*a, wall_sensor=ctx.get("wall_sensor", "right")))
        d_reacq, cont, i = _reacq_step_val(ok, d_reacq, steps[i]), (ok and has_wall), i + 1
    return d_reacq


def _expand_outside_corner(expanded: list, p_cur: dict, yaw_in: float, yaw_out: float, ctx: dict):
    px, py = _nudge_outside_corner_pivot(float(p_cur["x"]), float(p_cur["y"]), yaw_in, yaw_out, ctx)
    expanded.append(_mk_edge_wp(p_cur, px, py, yaw_in, "edge", "drive", ctx, corner="outside", next_yaw=round(yaw_out, 3)))
    expanded.append(_mk_edge_wp(p_cur, px, py, yaw_out, "edge", "rotate", ctx))
    if not has_wall_on_map(px, py, yaw_out, ctx["solid_obs"], ctx["res"], ctx["ox"], ctx["oy"], ctx["h"], ctx["w"], ctx["d_half_w"], wall_sensor=ctx.get("wall_sensor", "right")):
        return
    d_reacq = _find_reacq_backup_m(px, py, yaw_out, float(p_cur.get("backup_max_m") or 0.198), ctx)
    if d_reacq >= 0.04:
        ux_out, uy_out = math.cos(yaw_out), math.sin(yaw_out)
        expanded.append(_mk_edge_wp(p_cur, px - d_reacq * ux_out, py - d_reacq * uy_out, yaw_out, "edge_rev", "reverse", ctx, dist_m=round(d_reacq, 3), stop_on_ir_falloff=True))


def _corner_yaws(work_wps: list, i: int) -> tuple:
    p_prev, p_cur = work_wps[i - 1], work_wps[i]
    sx, sy = in_start_xy(p_cur, p_prev)
    dx_in, dy_in = p_cur["x"] - sx, p_cur["y"] - sy
    l_in = math.hypot(dx_in, dy_in)
    yaw_in = in_yaw_from_delta(p_cur, dx_in, dy_in, l_in)
    l_out, yaw_out = out_yaw_from_next(work_wps, i, p_cur, yaw_in)
    return yaw_in, yaw_out, l_in, l_out


def _start_closed_loop_mid_edge(work_wps: list, ctx: dict = None, ref_xy: tuple = None) -> list:
    if ctx is None:
        return choose_loop_entry_mid_edge(work_wps, edge_safe=None, ref_xy=ref_xy)
    return choose_loop_entry_mid_edge(work_wps, edge_safe=ctx["edge_safe"], ref_xy=ref_xy, res=ctx["res"], ox=ctx["ox"], oy=ctx["oy"], h=ctx["h"], w=ctx["w"])


def _close_expanded_loop(expanded: list, p_close: dict, yaw0: float, ctx: dict):
    last_xy = expanded[-1]
    d_cl = math.hypot(p_close["x"] - last_xy["x"], p_close["y"] - last_xy["y"])
    close_yaw = math.atan2(p_close["y"] - last_xy["y"], p_close["x"] - last_xy["x"]) if d_cl > 1e-4 else yaw0
    expanded.append(_mk_edge_wp(p_close, p_close["x"], p_close["y"], close_yaw, "edge", "drive", ctx))


def _expand_corner_wp(expanded: list, work_wps: list, i: int, end_idx: int, ctx: dict) -> None:
    p_cur = work_wps[i]
    yaw_in, yaw_out, l_in, l_out = _corner_yaws(work_wps, i)
    kind = p_cur.get("corner") if abs(_wrap_angle(yaw_out - yaw_in)) >= 1.05 else None
    if kind == "inside":
        _expand_inside_corner(expanded, work_wps, i, end_idx, yaw_in, yaw_out, l_in, l_out, ctx)
    elif kind == "outside":
        _expand_outside_corner(expanded, p_cur, yaw_in, yaw_out, ctx)
    else:
        expanded.append(_mk_edge_wp(p_cur, p_cur["x"], p_cur["y"], yaw_in, "edge", "drive", ctx))


def _prepare_edge_work_wps(raw_wps: list, closed: bool, ctx: dict, ref_xy) -> list:
    copied = [dict(wp) for wp in raw_wps]
    return _start_closed_loop_mid_edge(copied, ctx=ctx, ref_xy=ref_xy) if closed else copied


def _edge_work_end_idx(work_wps: list, closed: bool) -> int:
    return len(work_wps) - 1 if closed else len(work_wps)


def _edge_kin_ctx(obs_dist_m, solid_obs, edge_safe, res, ox, oy, h, w, kin: dict) -> dict:
    from chassis_geom import (
        _opt_float, chassis_front_x_m, chassis_half_w_m, chassis_radius_m,
        chassis_rear_radius_m, normalize_chassis_shape, normalize_wall_sensor,
    )
    shape = normalize_chassis_shape(kin)
    return {
        "obs_dist_m": obs_dist_m, "solid_obs": solid_obs, "edge_safe": edge_safe,
        "res": res, "ox": ox, "oy": oy, "h": h, "w": w,
        "d_front_x": chassis_front_x_m(kin), "d_half_w": chassis_half_w_m(kin), "d_rear_r": chassis_rear_radius_m(kin),
        "chassis_shape": shape, "chassis_radius_m": chassis_radius_m(kin) if shape == "round" else None,
        "corner_r": _opt_float(kin, "corner_r", 0.018, lo=0.0, hi=0.5),
        "wall_sensor": normalize_wall_sensor(kin),
    }


def _expand_kinematic_edge_waypoints(
    raw_wps: list, obs_dist_m: np.ndarray, solid_obs: np.ndarray, edge_safe: np.ndarray,
    res: float, ox: float, oy: float, h: int, w: int, kin: dict, ref_xy: tuple = None,
) -> list:
    """Expand an edge corner ring into explicit drive/reverse/rotate/reengage kinematic waypoints."""
    if len(raw_wps) < 2:
        return list(raw_wps)
    ctx = _edge_kin_ctx(obs_dist_m, solid_obs, edge_safe, res, ox, oy, h, w, kin)
    closed = closed_ring_flag(raw_wps)
    work_wps = _prepare_edge_work_wps(raw_wps, closed, ctx, ref_xy)
    yaw0 = math.atan2(work_wps[1]["y"] - work_wps[0]["y"], work_wps[1]["x"] - work_wps[0]["x"])
    expanded = [_mk_edge_wp(work_wps[0], work_wps[0]["x"], work_wps[0]["y"], yaw0, "edge", "drive", ctx)]
    end_idx = _edge_work_end_idx(work_wps, closed)
    for i in range(1, end_idx):
        _expand_corner_wp(expanded, work_wps, i, end_idx, ctx)
    if closed and expanded:
        _close_expanded_loop(expanded, work_wps[-1], yaw0, ctx)
    return expanded


def _subdiv_right_wall(x: float, y: float, yaw: float, cur: dict, solid_obs, res, ox, oy, h, w, d_half_w, wall_sensor: str = "right") -> bool:
    if solid_obs is not None and h > 0 and w > 0:
        return bool(has_wall_on_map(x, y, yaw, solid_obs, res, ox, oy, h, w, d_half_w, wall_sensor=wall_sensor))
    return bool(cur.get("wall_right", False))


def _nav_grid_ready(nav_mask, h: int, w: int) -> bool:
    return nav_mask is not None and h > 0 and w > 0


def _route_subdiv_points(px, py, cx, cy, nav_mask, res, ox, oy, h, w) -> list:
    if not _nav_grid_ready(nav_mask, h, w):
        return [(px, py), (cx, cy)]
    a_rc, b_rc = ((h - 1) - (py - oy) / res, (px - ox) / res), ((h - 1) - (cy - oy) / res, (cx - ox) / res)
    if _line_clear_on_mask(nav_mask, a_rc, b_rc):
        return [(px, py), (cx, cy)]
    chain = _route_on_mask(nav_mask, a_rc, b_rc)
    if not subdiv_chain_valid(nav_mask, chain, res, px, py, cx, cy, _line_clear_on_mask):
        return [(px, py), (cx, cy)]
    return [(px, py)] + [(ox + p[1] * res, oy + (h - 1 - p[0]) * res) for p in chain[1:-1]] + [(cx, cy)]


def _make_mid_wp(mx, my, yaw, cur: dict, wr: bool) -> dict:
    out = {
        "x": round(mx, 3), "y": round(my, 3), "yaw": round(float(_wrap_angle(yaw)), 3),
        "zone_id": cur["zone_id"], "zone_name": cur["zone_name"],
        "phase": cur.get("phase", "edge"), "action": "drive", "mid_segment": True, "wall_right": wr,
    }
    if "run_id" in cur:
        out["run_id"] = cur["run_id"]
    return out


def _emit_subdiv_leg(out: list, p0, p1, cur: dict, max_step_m: float, add_end: bool, grid_args: tuple):
    x0, y0, x1, y1 = p0[0], p0[1], p1[0], p1[1]
    leg_d = math.hypot(x1 - x0, y1 - y0)
    if leg_d <= 1e-4:
        return None
    leg_yaw, n_seg = math.atan2(y1 - y0, x1 - x0), max(1, int(math.ceil(leg_d / max_step_m)))
    for k in range(1, n_seg):
        t = k / float(n_seg)
        mx, my = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
        out.append(_make_mid_wp(mx, my, leg_yaw, cur, _subdiv_right_wall(mx, my, leg_yaw, cur, *grid_args)))
    if add_end:
        out.append(_make_mid_wp(x1, y1, leg_yaw, cur, _subdiv_right_wall(x1, y1, leg_yaw, cur, *grid_args)))
    return leg_yaw


def _subdivide_drive_step(out: list, cur: dict, max_step_m: float, nav_mask, res, ox, oy, h, w, grid_args: tuple):
    px, py, cx, cy = float(out[-1]["x"]), float(out[-1]["y"]), float(cur["x"]), float(cur["y"])
    pts_xy = _route_subdiv_points(px, py, cx, cy, nav_mask, res, ox, oy, h, w)
    if subdiv_straight_skip(len(pts_xy), cx, cy, px, py, max_step_m):
        out.append(cur)
        return
    last_yaw = float(cur.get("yaw", 0.0))
    for li in range(len(pts_xy) - 1):
        last_yaw = subdiv_leg_yaw_update(last_yaw, _emit_subdiv_leg(out, pts_xy[li], pts_xy[li + 1], cur, max_step_m, li < len(pts_xy) - 2, grid_args))
    maybe_set_mid_wp_yaw(cur, len(pts_xy), last_yaw, _wrap_angle)
    out.append(cur)


def _subdivide_waypoints_max_step(
    wps: list, max_step_m: float = 1.0, solid_obs: np.ndarray = None, nav_mask: np.ndarray = None,
    res: float = 0.05, ox: float = 0.0, oy: float = 0.0, h: int = 0, w: int = 0, d_half_w: float = DEFAULT_HALF_W,
    wall_sensor: str = "right",
) -> list:
    """Enforce maximum spacing between consecutive waypoints (routing around obstacles when nav_mask is given)."""
    if len(wps) < 2 or max_step_m <= 0.05:
        return list(wps)
    grid_args, out = (solid_obs, res, ox, oy, h, w, d_half_w, wall_sensor), [dict(wps[0])]
    for i in range(1, len(wps)):
        add_mid_if_corner(out, wps, i, max_step_m, nav_mask, res, ox, oy, h, w, grid_args, _subdivide_drive_step)
    return out


def _append_short_stripe_wp(out: list, cur: dict):
    if not out or math.hypot(float(cur["x"]) - float(out[-1]["x"]), float(cur["y"]) - float(out[-1]["y"])) >= 0.04:
        out.append({**cur, "action": "drive"})


def _step_stripe_wp(out: list, prev: dict, cur: dict, prev_yaw):
    dx, dy = float(cur["x"]) - float(prev["x"]), float(cur["y"]) - float(prev["y"])
    if math.hypot(dx, dy) < 0.08:
        _append_short_stripe_wp(out, cur)
        return prev_yaw
    seg_yaw = round(math.atan2(dy, dx), 3)
    if needs_stripe_rotate(prev_yaw, seg_yaw, _wrap_angle):
        out.append({"x": prev["x"], "y": prev["y"], "yaw": seg_yaw, "zone_id": cur["zone_id"], "zone_name": cur["zone_name"], "phase": "stripe_turn", "action": "rotate"})
    out.append({**cur, "yaw": seg_yaw, "action": "drive"})
    return seg_yaw


def _expand_kinematic_stripe_waypoints(raw_stripe_wps: list, initial_yaw: float = None) -> list:
    """Insert explicit stop+scan+rotate waypoints before every stripe and >20deg turn/lane-shift."""
    if not raw_stripe_wps:
        return []
    out, prev_yaw = [{**raw_stripe_wps[0], "action": "drive"}], initial_yaw
    for prev, cur in zip(raw_stripe_wps[:-1], raw_stripe_wps[1:]):
        prev_yaw = _step_stripe_wp(out, prev, cur, prev_yaw)
    return out


def _opposite_turn_short_leg(d_yaws: list, adj_i: int, d_cur: float, leg_len: float) -> bool:
    d_adj = d_yaws[adj_i][0]
    return leg_len <= 0.10 and d_adj * d_cur < 0 and abs(d_adj) > 0.55 and abs(d_adj + d_cur) < 0.45


def _far_side_alternates(wps: list, d_yaws: list, adj_i: int, step_dir: int, n_ring: int, closed: bool) -> bool:
    if not closed and not (1 <= adj_i + step_dir <= n_ring - 2):
        return False
    far_i = (adj_i + step_dir) % n_ring
    leg_len = math.hypot(wps[far_i]["x"] - wps[adj_i]["x"], wps[far_i]["y"] - wps[adj_i]["y"])
    return _opposite_turn_short_leg(d_yaws, far_i, d_yaws[adj_i][0], leg_len)


def _opp_turn_pair_ok(in_range: bool, d_yaws: list, adj_i: int, d_cur: float, leg_len: float) -> bool:
    return in_range and _opposite_turn_short_leg(d_yaws, adj_i, d_cur, leg_len)


def _z_jog_adj_step(prev_ok: bool, i: int, n_ring: int) -> tuple:
    return ((i - 1) % n_ring, -1) if prev_ok else ((i + 1) % n_ring, 1)


def _is_micro_z_jog(wps: list, d_yaws: list, i: int, n_ring: int, closed: bool) -> bool:
    p_prev, p_cur, p_next = wps[(i - 1) % n_ring], wps[i], wps[(i + 1) % n_ring]
    l_in, l_out = math.hypot(p_cur["x"] - p_prev["x"], p_cur["y"] - p_prev["y"]), math.hypot(p_next["x"] - p_cur["x"], p_next["y"] - p_cur["y"])
    if min(l_in, l_out) > 0.08:
        return False
    prev_ok = _opp_turn_pair_ok(closed or i >= 2, d_yaws, (i - 1) % n_ring, d_yaws[i][0], l_in)
    next_ok = _opp_turn_pair_ok(closed or i + 1 < n_ring - 1, d_yaws, (i + 1) % n_ring, d_yaws[i][0], l_out)
    if prev_ok == next_ok:
        return False
    return not _far_side_alternates(wps, d_yaws, *_z_jog_adj_step(prev_ok, i, n_ring), n_ring, closed)


def _effective_d_yaw(d_yaw: float, wall_sensor: str) -> float:
    return -d_yaw if str(wall_sensor or "right").strip().lower() == "left" else d_yaw


def _tag_corner_entry(wps: list, d_yaws: list, i: int, n_ring: int, closed: bool, inside_backup_m: float, outside_backup_max_m: float, wall_sensor: str = "right"):
    eff_d = _effective_d_yaw(d_yaws[i][0], wall_sensor)
    yaw_out = d_yaws[i][1]
    if abs(eff_d) > 0.55 and _is_micro_z_jog(wps, d_yaws, i, n_ring, closed):
        return
    if eff_d > 0.55:
        wps[i].update({"corner": "inside", "next_yaw": round(yaw_out, 3), "backup_m": float(inside_backup_m)})
    elif eff_d < -0.55:
        wps[i].update({"corner": "outside", "next_yaw": round(yaw_out, 3), "backup_max_m": float(outside_backup_max_m)})
    else:
        _maybe_tag_bevel_corner(wps, d_yaws, i, n_ring, closed, inside_backup_m, outside_backup_max_m, wall_sensor=wall_sensor)


def _annotate_ring_corners(wps: list, n_ring: int, closed: bool, inside_backup_m: float, outside_backup_max_m: float, wall_sensor: str = "right") -> list:
    d_yaws = [ring_edge_d_yaw(wps, i, n_ring, _wrap_angle) for i in range(n_ring)]
    for i in range(0 if closed else 1, n_ring):
        _tag_corner_entry(wps, d_yaws, i, n_ring, closed, inside_backup_m, outside_backup_max_m, wall_sensor=wall_sensor)
    return wps


def _annotate_edge_corners(wps: list, inside_backup_m: float, outside_backup_max_m: float, wall_sensor: str = "right") -> list:
    """Tag inside/outside corners on closed or open edge loops respecting wall_sensor side."""
    if len(wps) < 4:
        return wps
    closed = closed_ring_flag(wps)
    n_ring = (len(wps) - 1) if closed else len(wps)
    return wps if n_ring < 3 else _annotate_ring_corners(wps, n_ring, closed, inside_backup_m, outside_backup_max_m, wall_sensor=wall_sensor)


def _bevel_pair_ok(d_prev: float, d_cur: float) -> bool:
    return 0.35 <= abs(d_prev) < 0.55 and 0.35 <= abs(d_cur) < 0.55 and d_prev * d_cur > 0 and abs(d_prev + d_cur) >= 0.70


def _bevel_tag_payload(d_cur: float, yaw_out: float, inside_backup_m: float, outside_backup_max_m: float) -> dict:
    if d_cur > 0:
        return {"corner": "inside", "next_yaw": round(yaw_out, 3), "backup_m": float(inside_backup_m)}
    return {"corner": "outside", "next_yaw": round(yaw_out, 3), "backup_max_m": float(outside_backup_max_m)}


def _maybe_tag_bevel_corner(wps: list, d_yaws: list, i: int, n_ring: int, closed: bool, inside_backup_m: float, outside_backup_max_m: float, wall_sensor: str = "right"):
    if not closed and i < 2:
        return
    prev_i = (i - 1) % n_ring
    d_prev, (d_cur, yaw_out) = d_yaws[prev_i][0], d_yaws[i]
    if _bevel_pair_ok(d_prev, d_cur) and math.hypot(wps[i]["x"] - wps[prev_i]["x"], wps[i]["y"] - wps[prev_i]["y"]) <= 0.18:
        wps[i].update(_bevel_tag_payload(_effective_d_yaw(d_cur, wall_sensor), yaw_out, inside_backup_m, outside_backup_max_m))
