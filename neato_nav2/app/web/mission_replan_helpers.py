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
