# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure helper functions for MissionReplanMixin."""

import math


def nearest_drive_idx(open_new: list, idxs: list, anchor: tuple) -> int:
    return min(idxs, key=lambda k: math.hypot(open_new[k]["x"] - anchor[0], open_new[k]["y"] - anchor[1]))


def drive_xy_points(wps: list) -> list:
    return [(float(w["x"]), float(w["y"])) for w in wps if w.get("action", "drive") == "drive"]


def zone_wp_total(z2: dict) -> int:
    return (
        len(z2.get("stripe_waypoints", []))
        + sum(len(fl2) for fl2 in (z2.get("furniture_edge_waypoints") or []))
        + len(z2.get("edge_waypoints") or [])
    )


def is_furniture_seg(seg) -> bool:
    return len(seg) >= 3 and "furniture" in str(seg[2])


def sync_preview_zone_entry(lp: dict, zone_plans: list, z_idx: int, new_zp: dict) -> None:
    if isinstance(lp.get("zone_plans"), list) and len(lp["zone_plans"]) == len(zone_plans):
        lp["zone_plans"][z_idx] = new_zp


def reengage_target_and_via(ring: list, idx: int, j: int, is_edge_fn) -> tuple:
    target_idx = j if (j < len(ring) and is_edge_fn(ring[j], "edge")) else (j - 1)
    return target_idx, ([(float(w["x"]), float(w["y"])) for w in ring[idx:target_idx]] or None)


def tail_dist_ok(d_old: float, d_new: float) -> bool:
    if d_old < 0.35:
        return d_new <= 1.20
    return d_new <= max(d_old * 1.8 + 1.0, d_old + 2.5)


def tail_frac_too_large(tail_len: int, open_len: int, rem_frac: float) -> bool:
    return rem_frac <= 0.65 and (tail_len / max(1, open_len)) > min(0.92, rem_frac + 0.35)


def append_wps_segs(out: list, wps: list, seq: int, default_phase: str, zid: str) -> None:
    px, py = float(wps[0]["x"]), float(wps[0]["y"])
    for wi in range(1, len(wps)):
        wpt = wps[wi]
        if wpt.get("action") == "rotate":
            continue
        nx, ny = float(wpt["x"]), float(wpt["y"])
        if math.hypot(nx - px, ny - py) > 0.01:
            out.append([[round(px, 3), round(py, 3)], [round(nx, 3), round(ny, 3)], str(wpt.get("phase") or default_phase), zid, seq + wi])
            px, py = nx, ny


def zone_segs_for_merge(old_segs: list, new_segs: list, zid: str, ring_override, active_phase: str, ring_fn, kept_fn, non_edge_fn) -> list:
    rest = [s for s in new_segs if non_edge_fn(s)]
    if ring_override is not None:
        return ring_fn(ring_override, zid) + rest
    if active_phase in ("furniture", "stripe", "done"):
        return kept_fn(old_segs, zid) + rest
    return new_segs


def edge_retry_status_ok(target_wp, nav_status: str) -> bool:
    return bool(target_wp) and nav_status not in ("done:4", "cancelled", "fault", "brush_snag")


def finalize_splice_tail(tail: list, ring_rem: list, open_len: int, rem_frac: float, max_tail: int, closed: bool, valid_fn) -> list:
    if not closed:
        return tail[:max_tail]
    return tail if valid_fn(tail, ring_rem, open_len, rem_frac, max_tail) else []


def _drop_zone_segs(segs: list, zid: str, is_zone_fn) -> list:
    return [s for s in segs if not is_zone_fn(s, zid)]


def _first_zone_seg_idx(old_segs: list, zid: str, is_zone_fn) -> int:
    for i, s in enumerate(old_segs):
        if is_zone_fn(s, zid):
            return i
    return len(old_segs)


def _only_zone_segs(segs: list, zid: str, is_zone_fn) -> list:
    return [s for s in segs if is_zone_fn(s, zid)]


def filter_plan_zone_segs(segs_raw: list, zid: str, skip_furn: bool, is_zone_fn) -> list:
    segs = _only_zone_segs(segs_raw, zid, is_zone_fn)
    if not skip_furn:
        return segs
    return [s for s in segs if not is_furniture_seg(s)]


def splice_zone_segs(old_segs: list, z_segs: list, zid: str, is_zone_fn) -> list:
    insert_at = _first_zone_seg_idx(old_segs, zid, is_zone_fn)
    return _drop_zone_segs(old_segs[:insert_at], zid, is_zone_fn) + z_segs + _drop_zone_segs(old_segs[insert_at:], zid, is_zone_fn)

