# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat zero-nesting helpers for planner.edge_planner (CC<=5, NEST_PEN=0)."""

import math


def sample_arc_pt(px: float, py: float, ux_out: float, uy_out: float, s_end: float, r_arc: float, sign_d: float, alpha0: float, yaw_out: float, k: int, n_arc: int, wrap_fn) -> tuple:
    th_k = alpha0 * (1.0 - k / float(n_arc))
    s_k = s_end - r_arc * math.sin(th_k)
    d_k = sign_d * r_arc * (1.0 - math.cos(th_k))
    ax = px + s_k * ux_out + d_k * (-uy_out)
    ay = py + s_k * uy_out + d_k * ux_out
    return ax, ay, wrap_fn(yaw_out - sign_d * th_k)


def update_best_pull(best: list, tx: float, ty: float, clr: float) -> bool:
    if clr >= 0.008:
        best[0], best[1], best[2] = tx, ty, clr
        return True
    if clr > best[2]:
        best[0], best[1], best[2] = tx, ty, clr
    return False


def cand_rot_back_ok(cand_b: float, max_back: float, px: float, py: float, ux_in: float, uy_in: float, yaw_in: float, yaw_out: float, ctx: dict, rot_clr_fn) -> bool:
    return cand_b <= max_back + 1e-4 and rot_clr_fn(px - cand_b * ux_in, py - cand_b * uy_in, yaw_in, yaw_out, ctx) >= 0.006


def try_nudge_out_step(state: list, fwd: float, ux_in: float, uy_in: float, yaw_in: float, yaw_out: float, ctx: dict, pose_fn, rot_fn) -> bool:
    fx, fy = state[0] + fwd * ux_in, state[1] + fwd * uy_in
    r_clr = rot_fn(fx, fy, yaw_in, yaw_out, ctx)
    if pose_fn(fx, fy, yaw_in, ctx) >= 0.008 and r_clr > state[2]:
        state[0], state[1], state[2] = fx, fy, r_clr
        return r_clr >= 0.008
    return False


def reacq_step_check(px: float, py: float, ux_out: float, uy_out: float, yaw_out: float, bk: float, ctx: dict, pose_fn, wall_fn) -> tuple:
    bx, by = px - bk * ux_out, py - bk * uy_out
    if pose_fn(bx, by, yaw_out, ctx) < 0.012:
        return False, False
    has_wall = wall_fn(bx, by, yaw_out, ctx["solid_obs"], ctx["res"], ctx["ox"], ctx["oy"], ctx["h"], ctx["w"], ctx["d_half_w"])
    return True, has_wall


def in_yaw_from_delta(p_cur: dict, dx_in: float, dy_in: float, l_in: float) -> float:
    if p_cur.get("_in_yaw") is not None:
        return float(p_cur["_in_yaw"])
    return math.atan2(dy_in, dx_in) if l_in > 1e-4 else p_cur["yaw"]


def out_yaw_from_next(work_wps: list, i: int, p_cur: dict, yaw_in: float) -> tuple:
    if i + 1 >= len(work_wps):
        return 0.0, p_cur.get("next_yaw", yaw_in)
    p_next = work_wps[i + 1]
    dx_out, dy_out = p_next["x"] - p_cur["x"], p_next["y"] - p_cur["y"]
    l_out = math.hypot(dx_out, dy_out)
    yaw_out = math.atan2(dy_out, dx_out) if l_out > 1e-4 else p_cur.get("next_yaw", yaw_in)
    return l_out, yaw_out


def maybe_set_mid_wp_yaw(cur: dict, pts_len: int, last_yaw: float, wrap_fn) -> None:
    if pts_len > 2 and cur.get("corner") not in ("inside", "outside"):
        cur["yaw"] = round(float(wrap_fn(last_yaw)), 3)


def subdiv_leg_yaw_update(last_yaw: float, new_yaw) -> float:
    return new_yaw if new_yaw is not None else last_yaw


def needs_stripe_rotate(prev_yaw, seg_yaw: float, wrap_fn) -> bool:
    if prev_yaw is None:
        return True
    return abs(wrap_fn(seg_yaw - prev_yaw)) > math.radians(20.0)


def ring_edge_d_yaw(wps: list, i: int, n_ring: int, wrap_fn) -> tuple:
    p0, p1, p2 = wps[(i - 1) % n_ring], wps[i], wps[(i + 1) % n_ring]
    y_in = math.atan2(p1["y"] - p0["y"], p1["x"] - p0["x"])
    y_out = math.atan2(p2["y"] - p1["y"], p2["x"] - p1["x"])
    return (wrap_fn(y_out - y_in), y_out)


def closed_ring_flag(wps: list) -> bool:
    return math.hypot(wps[0]["x"] - wps[-1]["x"], wps[0]["y"] - wps[-1]["y"]) < 0.08


def in_start_xy(p_cur: dict, p_prev: dict) -> tuple:
    in_start = p_cur.get("_in_start")
    if in_start is not None:
        return float(in_start[0]), float(in_start[1])
    return p_prev["x"], p_prev["y"]


def safe_mid_reengage(mx: float, my: float, yaw_out: float, ctx: dict, in_safe_fn, clr_fn) -> bool:
    return in_safe_fn(mx, my, ctx) and clr_fn(mx, my, yaw_out, ctx) >= 0.008


def subdiv_straight_skip(pts_len: int, cx: float, cy: float, px: float, py: float, max_step_m: float) -> bool:
    return pts_len <= 2 and math.hypot(cx - px, cy - py) <= max_step_m + 1e-4


def add_mid_if_corner(out: list, wps: list, i: int, max_step_m: float, nav_mask, res, ox, oy, h, w, grid_args: tuple, drive_fn) -> None:
    cur = dict(wps[i])
    if cur.get("action", "drive") in ("rotate", "reverse"):
        out.append(cur)
        return
    drive_fn(out, cur, max_step_m, nav_mask, res, ox, oy, h, w, grid_args)


def expand_arc_or_nudge(expanded: list, work_wps: list, i: int, end_idx: int, px, py, bx, by, yaw_out, l_out, arc_wps: list, ctx: dict, mk_fn, nudge_fn) -> None:
    if arc_wps:
        expanded.extend(mk_fn(work_wps[i], ax, ay, ayaw, "edge_reengage", "drive", ctx) for ax, ay, ayaw in arc_wps)
        return
    if i + 1 < end_idx:
        nudge_fn(expanded, work_wps, i, px, py, bx, by, yaw_out, l_out, ctx)


def subdiv_chain_valid(nav_mask, chain: list, res: float, px: float, py: float, cx: float, cy: float, line_clear_fn) -> bool:
    """Reject subdivision routes that cross walls or detour excessively around closed rooms."""
    if len(chain) < 2:
        return False
    pairs = list(zip(chain[:-1], chain[1:]))
    if not all(line_clear_fn(nav_mask, a, b) for a, b in pairs):
        return False
    plen_m = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in pairs) * max(0.01, float(res))
    return plen_m <= max(3.5, 2.8 * math.hypot(cx - px, cy - py) + 1.5)
