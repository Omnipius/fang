# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat zero-nesting helpers for driver.stripe_path (CC<=5, NEST_PEN=0)."""

import json
import math


def parse_yaml_grid_line(ln: str, state: list) -> None:
    if ln.startswith("resolution:"):
        state[0] = float(ln.split(":", 1)[1])
    elif ln.startswith("origin:"):
        orig = json.loads(ln.split(":", 1)[1])
        state[1], state[2] = float(orig[0]), float(orig[1])


def row_has_mask_rad(mask, row: int, col: int, rr: int, c0: int, c1: int, rad2: int) -> bool:
    dr2 = (rr - row) * (rr - row)
    return any(dr2 + (cc - col) * (cc - col) <= rad2 and mask[rr, cc] for cc in range(c0, c1 + 1))


def append_if_spaced(sampled: list, px: float, py: float, min_d: float = 0.15) -> None:
    if math.hypot(px - sampled[-1][0], py - sampled[-1][1]) >= min_d:
        sampled.append((px, py))


def seg_min_dist2(rx: float, ry: float, a, b) -> float:
    ax, ay, bx, by = float(a[0]), float(a[1]), float(b[0]), float(b[1])
    sx, sy = bx - ax, by - ay
    seg2 = sx * sx + sy * sy
    t = 0.0 if seg2 <= 1e-9 else max(0.0, min(1.0, ((rx - ax) * sx + (ry - ay) * sy) / seg2))
    qx, qy = ax + t * sx, ay + t * sy
    return (rx - qx) ** 2 + (ry - qy) ** 2


def proj_dist2_to_seg(rx: float, ry: float, a, b) -> tuple:
    ax, ay, bx, by = float(a[0]), float(a[1]), float(b[0]), float(b[1])
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    t = 0.0 if l2 < 1e-9 else max(0.0, min(1.0, ((rx - ax) * vx + (ry - ay) * vy) / l2))
    px, py = ax + t * vx, ay + t * vy
    return (rx - px) ** 2 + (ry - py) ** 2, (px, py)


def maybe_add_corridor_smp(out: list, ax: float, ay: float, bx: float, by: float, sa: float, seg_l: float, frac: float, s_end: float, ux: float, uy: float) -> None:
    s_val = sa + frac * seg_l
    if 0.20 <= s_val <= s_end:
        out.append((ax + frac * (bx - ax), ay + frac * (by - ay), s_val, ux, uy))


def scan_range_valid(r: float, lds_min_m: float = 0.16) -> bool:
    return float(lds_min_m) <= r <= 2.20 and math.isfinite(r)


def scan_hit_world(tx_s: float, ty_s: float, rth: float, deg: int, r: float) -> tuple:
    ang = rth + math.radians(deg)
    return tx_s + r * math.cos(ang), ty_s + r * math.sin(ang)


def _lat_in_edge_corridor(lat: float, wall_side_sign: int, d_half_w: float = 0.168) -> bool:
    hw = float(d_half_w)
    room_lim = max(0.08, hw - 0.018)
    wall_lim = max(0.06, hw - 0.058)
    if wall_side_sign == 0:
        return abs(lat) <= room_lim
    s_lat = -lat if wall_side_sign > 0 else lat
    return -wall_lim <= s_lat <= room_lim


def edge_hit_corridor(along: float, lat: float, s_val: float, wall_side_sign: int = -1, d_half_w: float = 0.168):
    center_lim = max(0.06, float(d_half_w) - 0.063)
    if abs(along) <= 0.11 and _lat_in_edge_corridor(lat, wall_side_sign, d_half_w):
        return (s_val, abs(lat) <= center_lim and s_val <= 0.85)
    return None


def clear_or_hit_msg(hit_count: int, min_s: float, dead_center: bool) -> tuple:
    if hit_count >= 4 or (dead_center and hit_count >= 2):
        return (True, min_s, hit_count)
    return (False, 0.0, 0)


def tallies_step(hit_count: int, min_s: float, dead_center: bool, res) -> tuple:
    if res is None:
        return hit_count, min_s, dead_center
    return hit_count + 1, min(min_s, res[0]), dead_center or res[1]


def nudge_step_try(owner, nx: float, ny: float, yaw: float):
    if owner._plan_aborted():
        return (True, [])
    if hasattr(owner, "_is_world_keepout") and owner._is_world_keepout(nx, ny):
        return (False, [])
    p = owner._compute_global_path(nx, ny, yaw)
    if p:
        owner.get_logger().info(f"Plan recovery tier 4: nudged goal to ({nx:.2f}, {ny:.2f})")
        return (True, p)
    return (False, [])


def recovery_step_run(owner, enabled: bool, fn):
    if not enabled or owner._plan_aborted():
        return (False, [])
    pts = fn()
    return (True, pts) if (pts or owner._plan_aborted()) else (False, [])


def added_mask_present(added, h: int, w: int) -> bool:
    return added is not None and added.shape == (h, w) and bool(added.any())


def build_keepout_occ_mask(arr, meta: dict):
    from map_yaml import _is_standard_trinary, classify_pgm_occ_free
    if _is_standard_trinary(meta):
        return arr < 200
    return classify_pgm_occ_free(arr, meta)[0]


def world_to_keepout_rc(x: float, y: float, ox: float, oy: float, oyaw: float, res: float, h: int) -> tuple:
    dx, dy = float(x) - ox, float(y) - oy
    if abs(oyaw) > 1e-6:
        ct, st = math.cos(-oyaw), math.sin(-oyaw)
        dx, dy = dx * ct - dy * st, dx * st + dy * ct
    return int(round((h - 1) - dy / res)), int(round(dx / res))


def keepout_cell_blocked(arr, row: int, col: int, h: int, w: int) -> bool:
    if not (0 <= row < h and 0 <= col < w):
        return True
    val = arr[row, col]
    if str(getattr(arr, "dtype", "")) == "bool":
        return bool(val)
    return int(val) < 200


def _start_trapped(rob_clr: float, goal_clr: float, goal_live_obs: bool) -> bool:
    return (not goal_live_obs) and goal_clr >= 0.22 and rob_clr < 0.35


def start_tight_flags(rob_clr: float, goal_clr: float, goal_live_obs: bool, fwd_min: float, bumped_front: bool) -> bool:
    if rob_clr < 0.26 or fwd_min < 0.28:
        return True
    return bumped_front or _start_trapped(rob_clr, goal_clr, goal_live_obs)


def in_static_wall_cell(dmap, row: int, col: int, h: int, w: int, wall_ignore_m: float) -> bool:
    return 0 <= row < h and 0 <= col < w and float(dmap[row, col]) < wall_ignore_m


def on_global_goal_cb(f, holder: dict, ev) -> None:
    gh = f.result()
    if not gh or not gh.accepted:
        ev.set()
        return
    gh.get_result_async().add_done_callback(lambda rf: (holder.update({"res": rf.result().result}), ev.set()))
