# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Kinematic edge-corner expansion, tangent re-engage arcs, and waypoint subdivision."""

import math

import numpy as np

from planner.grid_routing import (
    NEATO_FRONT_X,
    NEATO_HALF_W,
    NEATO_REAR_R,
    _line_clear_on_mask,
    _min_rot_clearance_m,
    _route_on_mask,
    _wrap_angle,
    d_shape_min_clearance_m,
    has_right_wall_on_map,
)
from planner.ring_cleaner import choose_loop_entry_mid_edge


def _mk_edge_wp(base: dict, x: float, y: float, yaw: float, phase: str, action: str, ctx: dict, **extra) -> dict:
    out = {
        "x": round(float(x), 3),
        "y": round(float(y), 3),
        "yaw": round(float(_wrap_angle(yaw)), 3),
        "zone_id": base["zone_id"],
        "zone_name": base["zone_name"],
        "phase": phase,
        "action": action,
        "wall_right": bool(
            has_right_wall_on_map(
                x, y, yaw, ctx["solid_obs"], ctx["res"], ctx["ox"], ctx["oy"], ctx["h"], ctx["w"], ctx["d_half_w"]
            )
        ),
    }
    out.update(extra)
    return out


def _pose_clr(x: float, y: float, yaw: float, ctx: dict) -> float:
    return d_shape_min_clearance_m(
        x, y, yaw, ctx["obs_dist_m"], ctx["res"], ctx["ox"], ctx["oy"], ctx["h"], ctx["w"],
        ctx["d_front_x"], ctx["d_half_w"], ctx["d_rear_r"],
    )


def _rot_clr(x: float, y: float, ya: float, yb: float, ctx: dict) -> float:
    return _min_rot_clearance_m(
        x, y, ya, yb, ctx["obs_dist_m"], ctx["res"], ctx["ox"], ctx["oy"], ctx["h"], ctx["w"],
        ctx["d_front_x"], ctx["d_half_w"], ctx["d_rear_r"],
    )


def _in_edge_safe(x: float, y: float, ctx: dict) -> bool:
    r = int(round((ctx["h"] - 1) - (y - ctx["oy"]) / ctx["res"]))
    c = int(round((x - ctx["ox"]) / ctx["res"]))
    return 0 <= r < ctx["h"] and 0 <= c < ctx["w"] and bool(ctx["edge_safe"][r, c])


def _arc_pose_safe(ax: float, ay: float, ayaw: float, ctx: dict) -> bool:
    return _in_edge_safe(ax, ay, ctx) and _pose_clr(ax, ay, ayaw, ctx) >= 0.008


def _sample_inside_arc(px, py, bx, by, yaw_out, l_out, ctx: dict) -> list:
    ux_out, uy_out = math.cos(yaw_out), math.sin(yaw_out)
    s0 = (bx - px) * ux_out + (by - py) * uy_out
    d0 = (bx - px) * (-uy_out) + (by - py) * ux_out
    lat_d = abs(d0)
    if lat_d < 0.035 or l_out < max(0.28, s0 + 0.28):
        return []
    sign_d = 1.0 if d0 >= 0.0 else -1.0
    arc_s = min(max(0.24, min(0.40, math.sqrt(max(0.0, 2.0 * lat_d - lat_d * lat_d)))), max(0.22, l_out - 0.08 - s0))
    r_arc = (arc_s * arc_s + lat_d * lat_d) / (2.0 * lat_d)
    if r_arc < 0.80:
        return []
    alpha0, s_end, n_arc, cand_arc = 2.0 * math.atan2(lat_d, arc_s), s0 + arc_s, max(4, min(7, int(math.ceil(arc_s / 0.065)))), []
    for k in range(1, n_arc + 1):
        th_k = alpha0 * (1.0 - k / float(n_arc))
        s_k, d_k = s_end - r_arc * math.sin(th_k), sign_d * r_arc * (1.0 - math.cos(th_k))
        ax, ay, ayaw = px + s_k * ux_out + d_k * (-uy_out), py + s_k * uy_out + d_k * ux_out, _wrap_angle(yaw_out - sign_d * th_k)
        if not _arc_pose_safe(ax, ay, ayaw, ctx):
            return []
        cand_arc.append((ax, ay, ayaw))
    return cand_arc


def _nudge_pos_valid(nx_eff: float, ny_eff: float, bx: float, by: float, yaw_out: float, work_wps: list, i: int, ctx: dict) -> bool:
    if not _in_edge_safe(nx_eff, ny_eff, ctx) or _pose_clr(nx_eff, ny_eff, yaw_out, ctx) < 0.008:
        return False
    if math.hypot(nx_eff - bx, ny_eff - by) < 0.04:
        return False
    return i + 2 >= len(work_wps) or math.hypot(float(work_wps[i + 2]["x"]) - nx_eff, float(work_wps[i + 2]["y"]) - ny_eff) >= 0.04


def _nudge_next_wp_fallback(expanded: list, work_wps: list, i: int, px, py, bx, by, yaw_out, l_out, ctx: dict):
    ux_out, uy_out = math.cos(yaw_out), math.sin(yaw_out)
    par = (bx - px) * ux_out + (by - py) * uy_out
    lat_x, lat_y = (bx - px) - par * ux_out, (by - py) - par * uy_out
    lat_d = math.hypot(lat_x, lat_y)
    if lat_d < 0.04:
        return
    keep = max(0.0, (lat_d - max(0.0, (l_out - 0.18) * 0.32)) / lat_d)
    nx_eff, ny_eff = float(work_wps[i + 1]["x"]) + lat_x * keep, float(work_wps[i + 1]["y"]) + lat_y * keep
    if not _nudge_pos_valid(nx_eff, ny_eff, bx, by, yaw_out, work_wps, i, ctx):
        return
    if work_wps[i + 1].get("corner"):
        mx, my = 0.5 * (bx + nx_eff), 0.5 * (by + ny_eff)
        if _in_edge_safe(mx, my, ctx) and _pose_clr(mx, my, yaw_out, ctx) >= 0.008:
            expanded.append(_mk_edge_wp(work_wps[i], mx, my, yaw_out, "edge_reengage", "drive", ctx))
        return
    work_wps[i + 1]["x"], work_wps[i + 1]["y"] = round(nx_eff, 3), round(ny_eff, 3)
    work_wps[i + 1]["_in_start"], work_wps[i + 1]["_in_yaw"] = (bx, by), yaw_out


def _pick_inside_corner_pose(px: float, py: float, ux_in: float, uy_in: float, yaw_in: float, yaw_out: float, l_in: float, ctx: dict, pref_back: float = 0.065):
    best_px, best_py, best_clr = px, py, -1e9
    for pull in (0.0, 0.02, 0.04, 0.06):
        tx, ty = px - pull * ux_in, py - pull * uy_in
        clr = _pose_clr(tx, ty, yaw_in, ctx)
        if clr >= 0.008:
            best_px, best_py = tx, ty
            break
        if clr > best_clr:
            best_px, best_py, best_clr = tx, ty, clr
    px, py = best_px, best_py
    max_back = max(0.0, min(0.120, l_in - 0.04))
    pref = max(0.035, min(0.120, float(pref_back)))
    best_back = min(pref, max_back)
    cands = sorted({round(pref, 3), 0.065, 0.075, 0.085, 0.100, 0.120})
    for cand_b in cands:
        if cand_b <= max_back + 1e-4 and _rot_clr(px - cand_b * ux_in, py - cand_b * uy_in, yaw_in, yaw_out, ctx) >= 0.006:
            best_back = cand_b
            break
    return px, py, best_back


def _expand_inside_corner(expanded: list, work_wps: list, i: int, end_idx: int, yaw_in, yaw_out, l_in, l_out, ctx: dict):
    p_cur = work_wps[i]
    ux_in, uy_in = math.cos(yaw_in), math.sin(yaw_in)
    pref_back = float(p_cur.get("backup_m") or 0.065)
    px, py, best_back = _pick_inside_corner_pose(float(p_cur["x"]), float(p_cur["y"]), ux_in, uy_in, yaw_in, yaw_out, l_in, ctx, pref_back=pref_back)
    bx, by = px - best_back * ux_in, py - best_back * uy_in
    expanded.append(_mk_edge_wp(p_cur, px, py, yaw_in, "edge", "drive", ctx, corner="inside", next_yaw=round(yaw_out, 3)))
    if best_back >= 0.015:
        expanded.append(_mk_edge_wp(p_cur, bx, by, yaw_in, "edge_rev", "reverse", ctx, dist_m=round(best_back, 3)))
    arc_wps = _sample_inside_arc(px, py, bx, by, yaw_out, l_out, ctx)
    expanded.append(_mk_edge_wp(p_cur, bx, by, yaw_out, "edge", "rotate", ctx))
    if arc_wps:
        for ax, ay, ayaw in arc_wps:
            expanded.append(_mk_edge_wp(p_cur, ax, ay, ayaw, "edge_reengage", "drive", ctx))
    elif i + 1 < end_idx:
        _nudge_next_wp_fallback(expanded, work_wps, i, px, py, bx, by, yaw_out, l_out, ctx)


def _nudge_outside_corner_pivot(px: float, py: float, yaw_in: float, yaw_out: float, ctx: dict):
    ux_in, uy_in = math.cos(yaw_in), math.sin(yaw_in)
    base_r_clr = _rot_clr(px, py, yaw_in, yaw_out, ctx)
    if base_r_clr >= 0.006:
        return px, py
    for fwd in (0.02, 0.04, 0.06):
        fx, fy = px + fwd * ux_in, py + fwd * uy_in
        r_clr = _rot_clr(fx, fy, yaw_in, yaw_out, ctx)
        if _pose_clr(fx, fy, yaw_in, ctx) >= 0.008 and r_clr > base_r_clr:
            px, py, base_r_clr = fx, fy, r_clr
            if r_clr >= 0.008:
                break
    return px, py


def _find_reacq_backup_m(px: float, py: float, yaw_out: float, max_bk: float, ctx: dict) -> float:
    ux_out, uy_out = math.cos(yaw_out), math.sin(yaw_out)
    d_reacq = 0.0
    bk_steps = [round(v, 3) for v in (0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, max_bk) if v <= max_bk + 1e-4]
    for bk in sorted(set(bk_steps)):
        bx, by = px - bk * ux_out, py - bk * uy_out
        if _pose_clr(bx, by, yaw_out, ctx) < 0.012:
            break
        d_reacq = bk
        if not has_right_wall_on_map(bx, by, yaw_out, ctx["solid_obs"], ctx["res"], ctx["ox"], ctx["oy"], ctx["h"], ctx["w"], ctx["d_half_w"]):
            break
    return d_reacq


def _expand_outside_corner(expanded: list, p_cur: dict, yaw_in: float, yaw_out: float, ctx: dict):
    px, py = _nudge_outside_corner_pivot(float(p_cur["x"]), float(p_cur["y"]), yaw_in, yaw_out, ctx)
    expanded.append(_mk_edge_wp(p_cur, px, py, yaw_in, "edge", "drive", ctx, corner="outside", next_yaw=round(yaw_out, 3)))
    expanded.append(_mk_edge_wp(p_cur, px, py, yaw_out, "edge", "rotate", ctx))
    if not has_right_wall_on_map(px, py, yaw_out, ctx["solid_obs"], ctx["res"], ctx["ox"], ctx["oy"], ctx["h"], ctx["w"], ctx["d_half_w"]):
        return
    d_reacq = _find_reacq_backup_m(px, py, yaw_out, float(p_cur.get("backup_max_m") or 0.198), ctx)
    if d_reacq >= 0.04:
        ux_out, uy_out = math.cos(yaw_out), math.sin(yaw_out)
        expanded.append(_mk_edge_wp(
            p_cur, px - d_reacq * ux_out, py - d_reacq * uy_out, yaw_out, "edge_rev", "reverse", ctx,
            dist_m=round(d_reacq, 3), stop_on_ir_falloff=True,
        ))


def _corner_yaws(work_wps: list, i: int) -> tuple:
    p_prev, p_cur = work_wps[i - 1], work_wps[i]
    in_start = p_cur.get("_in_start")
    dx_in = p_cur["x"] - (float(in_start[0]) if in_start is not None else p_prev["x"])
    dy_in = p_cur["y"] - (float(in_start[1]) if in_start is not None else p_prev["y"])
    l_in = math.hypot(dx_in, dy_in)
    if p_cur.get("_in_yaw") is not None:
        yaw_in = float(p_cur["_in_yaw"])
    else:
        yaw_in = math.atan2(dy_in, dx_in) if l_in > 1e-4 else p_cur["yaw"]
    if i + 1 < len(work_wps):
        p_next = work_wps[i + 1]
        dx_out, dy_out = p_next["x"] - p_cur["x"], p_next["y"] - p_cur["y"]
        l_out = math.hypot(dx_out, dy_out)
        yaw_out = math.atan2(dy_out, dx_out) if l_out > 1e-4 else p_cur.get("next_yaw", yaw_in)
    else:
        l_out, yaw_out = 0.0, p_cur.get("next_yaw", yaw_in)
    return yaw_in, yaw_out, l_in, l_out


def _start_closed_loop_mid_edge(work_wps: list, ctx: dict = None, ref_xy: tuple = None) -> list:
    if ctx is None:
        return choose_loop_entry_mid_edge(work_wps, edge_safe=None, ref_xy=ref_xy)
    return choose_loop_entry_mid_edge(
        work_wps, edge_safe=ctx["edge_safe"], ref_xy=ref_xy,
        res=ctx["res"], ox=ctx["ox"], oy=ctx["oy"], h=ctx["h"], w=ctx["w"],
    )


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


def _expand_kinematic_edge_waypoints(
    raw_wps: list, obs_dist_m: np.ndarray, solid_obs: np.ndarray, edge_safe: np.ndarray,
    res: float, ox: float, oy: float, h: int, w: int, kin: dict, ref_xy: tuple = None,
) -> list:
    """Expand an edge corner ring into explicit drive/reverse/rotate/reengage kinematic waypoints."""
    if len(raw_wps) < 2:
        return list(raw_wps)
    ctx = {
        "obs_dist_m": obs_dist_m, "solid_obs": solid_obs, "edge_safe": edge_safe,
        "res": res, "ox": ox, "oy": oy, "h": h, "w": w,
        "d_front_x": float(kin.get("d_front_x", NEATO_FRONT_X)),
        "d_half_w": float(kin.get("d_half_w", NEATO_HALF_W)),
        "d_rear_r": float(kin.get("d_rear_r", NEATO_REAR_R)),
    }
    closed = math.hypot(raw_wps[0]["x"] - raw_wps[-1]["x"], raw_wps[0]["y"] - raw_wps[-1]["y"]) < 0.08
    work_wps = _prepare_edge_work_wps(raw_wps, closed, ctx, ref_xy)
    yaw0 = math.atan2(work_wps[1]["y"] - work_wps[0]["y"], work_wps[1]["x"] - work_wps[0]["x"])
    expanded = [_mk_edge_wp(work_wps[0], work_wps[0]["x"], work_wps[0]["y"], yaw0, "edge", "drive", ctx)]
    end_idx = len(work_wps) - 1 if closed else len(work_wps)
    for i in range(1, end_idx):
        _expand_corner_wp(expanded, work_wps, i, end_idx, ctx)
    if closed and expanded:
        _close_expanded_loop(expanded, work_wps[-1], yaw0, ctx)
    return expanded


def _subdiv_right_wall(x: float, y: float, yaw: float, cur: dict, solid_obs, res, ox, oy, h, w, d_half_w) -> bool:
    if solid_obs is not None and h > 0 and w > 0:
        return bool(has_right_wall_on_map(x, y, yaw, solid_obs, res, ox, oy, h, w, d_half_w))
    return bool(cur.get("wall_right", False))


def _route_subdiv_points(px, py, cx, cy, nav_mask, res, ox, oy, h, w) -> list:
    if nav_mask is None or h <= 0 or w <= 0:
        return [(px, py), (cx, cy)]
    a_rc = ((h - 1) - (py - oy) / res, (px - ox) / res)
    b_rc = ((h - 1) - (cy - oy) / res, (cx - ox) / res)
    if _line_clear_on_mask(nav_mask, a_rc, b_rc):
        return [(px, py), (cx, cy)]
    chain = _route_on_mask(nav_mask, a_rc, b_rc)
    if len(chain) < 2:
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
    solid_obs, res, ox, oy, h, w, d_half_w = grid_args
    x0, y0 = p0
    x1, y1 = p1
    leg_d = math.hypot(x1 - x0, y1 - y0)
    if leg_d <= 1e-4:
        return None
    leg_yaw = math.atan2(y1 - y0, x1 - x0)
    n_seg = max(1, int(math.ceil(leg_d / max_step_m)))
    for k in range(1, n_seg):
        t = k / float(n_seg)
        mx, my = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
        wr = _subdiv_right_wall(mx, my, leg_yaw, cur, *grid_args)
        out.append(_make_mid_wp(mx, my, leg_yaw, cur, wr))
    if add_end:
        wr = _subdiv_right_wall(x1, y1, leg_yaw, cur, *grid_args)
        out.append(_make_mid_wp(x1, y1, leg_yaw, cur, wr))
    return leg_yaw


def _subdivide_drive_step(out: list, cur: dict, max_step_m: float, nav_mask, res, ox, oy, h, w, grid_args: tuple):
    px, py, cx, cy = float(out[-1]["x"]), float(out[-1]["y"]), float(cur["x"]), float(cur["y"])
    pts_xy = _route_subdiv_points(px, py, cx, cy, nav_mask, res, ox, oy, h, w)
    if len(pts_xy) <= 2 and math.hypot(cx - px, cy - py) <= max_step_m + 1e-4:
        out.append(cur)
        return
    last_yaw = float(cur.get("yaw", 0.0))
    for li in range(len(pts_xy) - 1):
        leg_yaw = _emit_subdiv_leg(out, pts_xy[li], pts_xy[li + 1], cur, max_step_m, li < len(pts_xy) - 2, grid_args)
        if leg_yaw is not None:
            last_yaw = leg_yaw
    if len(pts_xy) > 2 and cur.get("corner") not in ("inside", "outside"):
        cur["yaw"] = round(float(_wrap_angle(last_yaw)), 3)
    out.append(cur)


def _subdivide_waypoints_max_step(
    wps: list, max_step_m: float = 1.0, solid_obs: np.ndarray = None, nav_mask: np.ndarray = None,
    res: float = 0.05, ox: float = 0.0, oy: float = 0.0, h: int = 0, w: int = 0, d_half_w: float = NEATO_HALF_W,
) -> list:
    """Enforce maximum spacing between consecutive waypoints (routing around obstacles when nav_mask is given)."""
    if len(wps) < 2 or max_step_m <= 0.05:
        return list(wps)
    grid_args, out = (solid_obs, res, ox, oy, h, w, d_half_w), [dict(wps[0])]
    for raw_cur in wps[1:]:
        cur = dict(raw_cur)
        if cur.get("action", "drive") in ("rotate", "reverse"):
            out.append(cur)
        else:
            _subdivide_drive_step(out, cur, max_step_m, nav_mask, res, ox, oy, h, w, grid_args)
    return out


def _append_short_stripe_wp(out: list, cur: dict):
    if not out or math.hypot(float(cur["x"]) - float(out[-1]["x"]), float(cur["y"]) - float(out[-1]["y"])) >= 0.04:
        out.append({**cur, "action": "drive"})


def _expand_kinematic_stripe_waypoints(raw_stripe_wps: list, initial_yaw: float = None) -> list:
    """Insert explicit stop+scan+rotate waypoints before every stripe and >20deg turn/lane-shift."""
    if not raw_stripe_wps:
        return []
    out, prev_yaw = [{**raw_stripe_wps[0], "action": "drive"}], initial_yaw
    for prev, cur in zip(raw_stripe_wps[:-1], raw_stripe_wps[1:]):
        dx, dy = float(cur["x"]) - float(prev["x"]), float(cur["y"]) - float(prev["y"])
        if math.hypot(dx, dy) < 0.08:
            _append_short_stripe_wp(out, cur)
            continue
        seg_yaw = round(math.atan2(dy, dx), 3)
        if prev_yaw is None or abs(_wrap_angle(seg_yaw - prev_yaw)) > math.radians(20.0):
            out.append({"x": prev["x"], "y": prev["y"], "yaw": seg_yaw, "zone_id": cur["zone_id"], "zone_name": cur["zone_name"], "phase": "stripe_turn", "action": "rotate"})
        out.append({**cur, "yaw": seg_yaw, "action": "drive"})
        prev_yaw = seg_yaw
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


def _is_micro_z_jog(wps: list, d_yaws: list, i: int, n_ring: int, closed: bool) -> bool:
    p_prev, p_cur, p_next = wps[(i - 1) % n_ring], wps[i], wps[(i + 1) % n_ring]
    l_in, l_out = math.hypot(p_cur["x"] - p_prev["x"], p_cur["y"] - p_prev["y"]), math.hypot(p_next["x"] - p_cur["x"], p_next["y"] - p_cur["y"])
    if min(l_in, l_out) > 0.08:
        return False
    prev_ok = _opp_turn_pair_ok(closed or i >= 2, d_yaws, (i - 1) % n_ring, d_yaws[i][0], l_in)
    next_ok = _opp_turn_pair_ok(closed or i + 1 < n_ring - 1, d_yaws, (i + 1) % n_ring, d_yaws[i][0], l_out)
    # Require an isolated opposite-turn pair on BOTH sides; never suppress alternating staircase corners.
    if prev_ok == next_ok:
        return False
    adj_i, step_dir = ((i - 1) % n_ring, -1) if prev_ok else ((i + 1) % n_ring, 1)
    return not _far_side_alternates(wps, d_yaws, adj_i, step_dir, n_ring, closed)


def _tag_corner_entry(wps: list, d_yaws: list, i: int, n_ring: int, closed: bool, inside_backup_m: float, outside_backup_max_m: float):
    d_yaw, yaw_out = d_yaws[i]
    if abs(d_yaw) > 0.55 and _is_micro_z_jog(wps, d_yaws, i, n_ring, closed):
        return
    if d_yaw > 0.55:
        wps[i].update({"corner": "inside", "next_yaw": round(yaw_out, 3), "backup_m": float(inside_backup_m)})
    elif d_yaw < -0.55:
        wps[i].update({"corner": "outside", "next_yaw": round(yaw_out, 3), "backup_max_m": float(outside_backup_max_m)})
    else:
        _maybe_tag_bevel_corner(wps, d_yaws, i, n_ring, closed, inside_backup_m, outside_backup_max_m)


def _annotate_edge_corners(wps: list, inside_backup_m: float, outside_backup_max_m: float) -> list:
    """Tag inside (+yaw turn) & outside (-yaw turn) corners on closed or open edge loops."""
    if len(wps) < 4:
        return wps
    closed = math.hypot(wps[0]["x"] - wps[-1]["x"], wps[0]["y"] - wps[-1]["y"]) < 0.08
    n_ring = (len(wps) - 1) if closed else len(wps)
    if n_ring < 3:
        return wps
    d_yaws = [
        (_wrap_angle(math.atan2(wps[(i + 1) % n_ring]["y"] - wps[i]["y"], wps[(i + 1) % n_ring]["x"] - wps[i]["x"]) - math.atan2(wps[i]["y"] - wps[(i - 1) % n_ring]["y"], wps[i]["x"] - wps[(i - 1) % n_ring]["x"])), math.atan2(wps[(i + 1) % n_ring]["y"] - wps[i]["y"], wps[(i + 1) % n_ring]["x"] - wps[i]["x"]))
        for i in range(n_ring)
    ]
    for i in range(0 if closed else 1, n_ring):
        _tag_corner_entry(wps, d_yaws, i, n_ring, closed, inside_backup_m, outside_backup_max_m)
    return wps


def _bevel_pair_ok(d_prev: float, d_cur: float) -> bool:
    return 0.35 <= abs(d_prev) < 0.55 and 0.35 <= abs(d_cur) < 0.55 and d_prev * d_cur > 0 and abs(d_prev + d_cur) >= 0.70


def _bevel_tag_payload(d_cur: float, yaw_out: float, inside_backup_m: float, outside_backup_max_m: float) -> dict:
    if d_cur > 0:
        return {"corner": "inside", "next_yaw": round(yaw_out, 3), "backup_m": float(inside_backup_m)}
    return {"corner": "outside", "next_yaw": round(yaw_out, 3), "backup_max_m": float(outside_backup_max_m)}


def _maybe_tag_bevel_corner(wps: list, d_yaws: list, i: int, n_ring: int, closed: bool, inside_backup_m: float, outside_backup_max_m: float):
    if not closed and i < 2:
        return
    prev_i = (i - 1) % n_ring
    d_prev, (d_cur, yaw_out) = d_yaws[prev_i][0], d_yaws[i]
    if _bevel_pair_ok(d_prev, d_cur) and math.hypot(wps[i]["x"] - wps[prev_i]["x"], wps[i]["y"] - wps[prev_i]["y"]) <= 0.18:
        wps[i].update(_bevel_tag_payload(d_cur, yaw_out, inside_backup_m, outside_backup_max_m))
