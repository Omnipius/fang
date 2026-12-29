# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Detect 4-6 spoke radial furniture clusters (office chairs, round pedestal tables)."""

from itertools import combinations
import math

import numpy as np


def _radial_mean_and_std(radii: list) -> tuple:
    r_mean = sum(radii) / float(len(radii))
    r_std = math.sqrt(sum((r - r_mean) ** 2 for r in radii) / float(len(radii)))
    return r_mean, r_std


def _radial_spread_deg(pts: list, cy: float, cx: float) -> float:
    angs = sorted(math.atan2(p["y"] - cy, p["x"] - cx) for p in pts)
    gaps = [angs[i + 1] - angs[i] for i in range(len(angs) - 1)] + [(angs[0] + 2.0 * math.pi) - angs[-1]]
    return math.degrees(2.0 * math.pi - max(gaps))


def _radial_cluster_metrics(pts: list, res: float):
    inv_n = 1.0 / float(len(pts))
    cy = sum(p["y"] for p in pts) * inv_n
    cx = sum(p["x"] for p in pts) * inv_n
    r_mean, r_std = _radial_mean_and_std([math.hypot(p["y"] - cy, p["x"] - cx) * res for p in pts])
    return cy, cx, r_mean, r_std, _radial_spread_deg(pts, cy, cx)


def _radial_metrics_ok(r_mean: float, r_std: float, spread_deg: float) -> bool:
    return (0.18 <= r_mean <= 0.42) and r_std <= 0.055 and spread_deg >= 220.0


def _node_near_center(n: dict, cy: float, cx: float, max_px: float) -> bool:
    return math.hypot(n["y"] - cy, n["x"] - cx) <= max_px


def _radial_candidates_around(anchor: dict, rem: list, res: float) -> list:
    lim_px = 0.88 / max(0.01, res)
    nbrs = [n for n in rem if n["i"] != anchor["i"] and _node_near_center(n, anchor["y"], anchor["x"], lim_px)]
    nbrs.sort(key=lambda n: math.hypot(n["y"] - anchor["y"], n["x"] - anchor["x"]))
    return [anchor] + nbrs[:5]


def _order_ccw(pts: list, cy: float, cx: float) -> list:
    return sorted(pts, key=lambda p: math.atan2(p["y"] - cy, p["x"] - cx))


def _eval_radial_subset(sub: list, res: float):
    if len(sub) < 4:
        return None
    cy, cx, r_mean, r_std, spread_deg = _radial_cluster_metrics(sub, res)
    if not _radial_metrics_ok(r_mean, r_std, spread_deg):
        return None
    ordered = _order_ccw(sub, cy, cx)
    corners = [(p["y"], p["x"]) for p in ordered]
    diam = 2.0 * r_mean
    score = r_std * 20.0 - 0.1 * len(sub)
    return (score, "radial", ordered, None, diam, diam, 0.0, corners, list(corners))


def _radial_hits_for_size(pool: list, k: int, res: float) -> list:
    if len(pool) < k:
        return []
    return list(filter(None, (_eval_radial_subset(list(sub), res) for sub in combinations(pool, k))))


def _best_radial_for_anchor(anchor: dict, rem: list, res: float):
    pool = _radial_candidates_around(anchor, rem, res)
    if len(pool) < 4:
        return None
    cands = _radial_hits_for_size(pool, 6, res) + _radial_hits_for_size(pool, 5, res) + _radial_hits_for_size(pool, 4, res)
    return min(cands, key=lambda item: item[0]) if cands else None


def _claim_radial(item: tuple, used: set, out: list) -> None:
    ids = {p["i"] for p in item[2]}
    if ids & used:
        return
    used.update(ids)
    out.append(item)


def _eligible_radial_nodes(cand_nodes: list, used: set) -> list:
    return [n for n in cand_nodes if n["i"] not in used and n.get("d", 0) >= 2]


def detect_radial_clusters(cand_nodes: list, res: float, used: set) -> list:
    """Detect unclaimed 4-6 spoke radial clusters (e.g. office chairs, round pedestal tables)."""
    rem = _eligible_radial_nodes(cand_nodes, used)
    if len(rem) < 4:
        return []
    cands = sorted(filter(None, (_best_radial_for_anchor(a, rem, res) for a in rem)), key=lambda item: item[0])
    out = []
    for item in cands:
        _claim_radial(item, used, out)
    return out


def near_tripod_nbrs(rem: list, anchor: dict, res: float) -> list:
    """Return unclaimed tripod neighbor candidates after anchor within 0.90 m, capped to 12."""
    lim_px = 0.90 / max(0.01, res)
    aid = anchor["i"]
    nbrs = [b for b in rem if b["i"] > aid and math.hypot(b["y"] - anchor["y"], b["x"] - anchor["x"]) <= lim_px]
    nbrs.sort(key=lambda b: math.hypot(b["y"] - anchor["y"], b["x"] - anchor["x"]))
    return nbrs[:12]
