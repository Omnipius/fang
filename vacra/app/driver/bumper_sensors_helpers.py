# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat, zero-nesting helpers for driver.bumper_sensors (CC<=5, NEST_PEN=0)."""

import math
import time


def _side_from_flags(ls: bool, rs: bool) -> float:
    if ls and not rs:
        return 1.0
    return -1.0 if (rs and not ls) else 0.0


def front_side_from_flags(ls: bool, rs: bool, lead_bit: int) -> float:
    if lead_bit == 2:
        return 1.0
    if lead_bit == 4:
        return -1.0
    return _side_from_flags(ls, rs)


def clamped_diff_ratio(ls: bool, rs: bool, diff_ms, side_nonzero: bool) -> float:
    base = min(0.70, max(0.0, float(diff_ms) / 120.0)) if (diff_ms is not None and side_nonzero) else 0.0
    return 0.55 if (ls != rs and base < 0.55) else base


def both_front_dict(side_sign: float, ratio: float) -> dict:
    if abs(side_sign) > 1e-9 and ratio >= 0.15:
        return {"kind": "lead_lag_front", "side_sign": side_sign, "diff_ratio": ratio, "is_center_frontal": False}
    return {"kind": "center_frontal", "side_sign": 0.0, "diff_ratio": 0.0, "is_center_frontal": True}


def _left_outer_corner(lf: bool, rf: bool, ls: bool) -> bool:
    return lf and ls and not rf


def is_outer_corner_flags(lf: bool, rf: bool, ls: bool, rs: bool) -> bool:
    return _left_outer_corner(lf, rf, ls) or (rf and rs and not lf)


def _signed_unit(pos: bool) -> float:
    return 1.0 if pos else -1.0


def side_mask_dict(mask: int) -> dict:
    if mask in (1, 8):
        return {"kind": "side", "side_sign": _signed_unit(mask == 1), "diff_ratio": 1.0, "is_center_frontal": False}
    return {"kind": "other", "side_sign": 0.0, "diff_ratio": 0.0, "is_center_frontal": False}


def corner_or_single_dict(lf: bool, rf: bool, ls: bool, rs: bool):
    if is_outer_corner_flags(lf, rf, ls, rs):
        return {"kind": "outer_corner", "side_sign": _signed_unit(lf), "diff_ratio": 1.0, "is_center_frontal": False}
    if lf != rf:
        return {"kind": "single_front", "side_sign": _signed_unit(lf), "diff_ratio": 0.75, "is_center_frontal": False}
    return None


def _side_y_offset(profile: str, mask: int, d_half_w: float, edge_mask: int, edge_ws: str, wall_sensor: str) -> float:
    standoff = 0.052 if (profile == "edge" and mask == edge_mask and wall_sensor == edge_ws) else 0.012
    return round(d_half_w + standoff, 3)


def side_bumper_pts(mask: int, profile: str, d_front_x: float = 0.162, d_half_w: float = 0.168, wall_sensor: str = "right") -> list:
    sx = round(d_front_x * 0.50, 3)
    pts = [(sx, _side_y_offset(profile, mask, d_half_w, 1, "left", wall_sensor))] if (mask & 1) else []
    if mask & 8:
        pts.append((sx, -_side_y_offset(profile, mask, d_half_w, 8, "right", wall_sensor)))
    return pts or [(round(d_front_x + 0.018, 3), 0.0)]


def dshape_bumper_pts(fb: dict, d_front_x: float, d_half_w: float) -> list | None:
    s = fb["side_sign"]
    fx, hw = float(d_front_x), float(d_half_w)
    pts_map = {
        "outer_corner": [(round(fx - 0.007, 3), round(s * (hw - 0.013), 3))],
        "single_front": [(round(fx + 0.013, 3), round(s * (hw - 0.043), 3))],
        "lead_lag_front": [(round(fx + 0.018, 3), round(s * (0.03 + (hw - 0.058) * fb["diff_ratio"]), 3))],
        "center_frontal": [(round(fx + 0.018, 3), round(-0.42 * hw, 3)), (round(fx + 0.018, 3), 0.0), (round(fx + 0.018, 3), round(0.42 * hw, 3))],
    }
    return pts_map.get(fb["kind"])


def maybe_append_confirmed(confirmed_list: list, now: float, mx: float, my: float) -> None:
    if not any(math.hypot(mx - ex, my - ey) < 0.06 for _, ex, ey in confirmed_list):
        confirmed_list.append((now, mx, my))


def chassis_clr_box(px: float, py: float, d_front_x: float, d_half_w: float) -> float:
    r_fil = 0.018
    dx, dy = px - (d_front_x - r_fil), abs(py) - (d_half_w - r_fil)
    base = max(dx, dy) if (dx <= 0.0 and dy <= 0.0) else math.hypot(max(0.0, dx), max(0.0, dy))
    return base - r_fil


def _valid_ray_in(val, lo: float, hi: float):
    from chassis_geom import safe_scan_range
    v = safe_scan_range(val)
    return v if (v is not None and lo <= v <= hi) else None


def _sector_valid_list(ranges: list, center: int, lds_min_m: float, lds_max_m: float) -> list:
    return sorted(v for d in range(-20, 21) if (v := _valid_ray_in(ranges[(center + d) % 360], lds_min_m, lds_max_m)) is not None)


def scan_sector_vals(ranges: list, center: int, lds_min_m: float = 0.16, lds_max_m: float = 5.05) -> tuple:
    if not ranges or len(ranges) < 360:
        return 0.0, 0.0
    vals = _sector_valid_list(ranges, center, lds_min_m, lds_max_m)
    if len(vals) < 4:
        return 0.0, 0.0
    return vals[0], vals[max(0, int(0.20 * (len(vals) - 1)))]


def recent_bump_fresh(rec: int, rec_ts: float) -> bool:
    return bool(rec) and (time.monotonic() - float(rec_ts)) < 20.0


def bump_pose_close(amcl_pose, bp, wrap_fn) -> bool:
    if bp is None:
        return True
    if math.hypot(float(amcl_pose[0]) - bp[0], float(amcl_pose[1]) - bp[1]) > 0.25:
        return False
    return abs(wrap_fn(float(amcl_pose[2]) - bp[2])) <= 0.45


def confirmed_near_angle(ts: float, mx: float, my: float, now_o: float, rx_o: float, ry_o: float):
    if (now_o - ts) <= 900.0 and 0.05 <= math.hypot(mx - rx_o, my - ry_o) <= 0.60:
        return math.atan2(my - ry_o, mx - rx_o)
    return None


def apply_mask_penalty(scores: dict, eff_bump: int, bit: int, sec: int, pen: float) -> None:
    if eff_bump & bit:
        scores[sec] -= pen


def apply_conf_penalty(scores: dict, c: int, rth_o: float, near_conf: list, wrap_fn) -> None:
    if any(abs(wrap_fn(wrap_fn(rth_o + math.radians(c)) - ca)) <= math.radians(45.0) for ca in near_conf):
        scores[c] -= 1.5


def escape_front_penalty(bumped_front: bool, prefer_back: bool, eff_bump: int) -> float:
    return 2.0 if (bumped_front or prefer_back or bool(eff_bump & 6)) else 0.0


def _edge_move_mm(wide: bool) -> int:
    return 110 if wide else 80


def escape_move_mm(wide: bool, motion_profile: str) -> int:
    if motion_profile == "edge":
        return _edge_move_mm(wide)
    return 220 if wide else 120


def escape_back_cmd(tight_profile: bool) -> tuple:
    return (55, 60) if tight_profile else (120, 70)


def should_reverse_escape_rear(best_sec: int, recent_rear: bool, rear_min: float, min_rear: float) -> bool:
    return best_sec == 180 and (not recent_rear) and rear_min > min_rear


def filter_confirmed_far(confirmed_list: list, rx: float, ry: float, d_lim: float) -> list:
    return list(filter(lambda it: math.hypot(it[1] - rx, it[2] - ry) >= d_lim, confirmed_list))


def filter_recent_ts(items: list, now: float, max_age: float, cap: int) -> list:
    return list(filter(lambda it: (now - it[0]) <= max_age, items))[-cap:]


def build_bumper_pc2_data(pts: list, pack_fn) -> bytes:
    buf = bytearray()
    for _, mx, my in pts:
        buf.extend(pack_fn("<fff", float(mx), float(my), 0.05))
    return bytes(buf)
