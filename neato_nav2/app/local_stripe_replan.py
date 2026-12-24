# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Local-ROI stripe clipping, small-obstacle bridging, and opened-floor stripe patching."""

import math

import numpy as np

from grid_ops import area_cells_for_m2
from live_replan import _reinsert_mid_rotates, _split_stripe_runs, filter_uncleaned_stripes
from local_replan import (
    _compute_zone_sub,
    _load_map_meta,
    build_local_roi_masks,
    compute_roi_bounds,
    roi2w,
    w2roi,
)
from planner.edge_planner import _expand_kinematic_stripe_waypoints, _subdivide_waypoints_max_step
from planner.grid_routing import _disk_dilation, _line_clear_on_mask, _route_on_mask
from planner.stripe_planner import _plan_stripes_for_angle


def _sample_run_pts(drives: list, step_m: float = 0.08) -> list:
    if not drives:
        return []
    pts = [(float(drives[0]["x"]), float(drives[0]["y"]))]
    for a, b in zip(drives[:-1], drives[1:]):
        x0, y0, x1, y1 = float(a["x"]), float(a["y"]), float(b["x"]), float(b["y"])
        d = math.hypot(x1 - x0, y1 - y0)
        steps = max(1, int(math.ceil(d / max(1e-3, step_m))))
        for k in range(1, steps + 1):
            t = k / float(steps)
            pts.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    return pts


def _run_hits_mask(run: list, roi: dict, mask: np.ndarray) -> bool:
    drives = [w for w in run if w.get("action", "drive") == "drive"]
    for wx, wy in _sample_run_pts(drives, step_m=0.08):
        lr, lc = w2roi(roi, wx, wy)
        if 0 <= lr < roi["h"] and 0 <= lc < roi["w"] and mask[lr, lc]:
            return True
    return False


def _pts_len_m(pts: list) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:]))


def _flush_subrun(subs: list, cur: list):
    if cur and _pts_len_m(cur) >= 0.20:
        subs.append(cur)


def _split_safe_subruns(drives: list, roi: dict) -> list:
    nav, h, w = roi["safe"], roi["h"], roi["w"]
    subs, cur = [], []
    for wx, wy in _sample_run_pts(drives, step_m=0.04):
        lr, lc = w2roi(roi, wx, wy)
        if 0 <= lr < h and 0 <= lc < w and bool(nav[lr, lc]):
            cur.append((wx, wy))
        elif cur:
            _flush_subrun(subs, cur)
            cur = []
    _flush_subrun(subs, cur)
    return subs


def _perp_dev_m(pt_xy: tuple, a_xy: tuple, b_xy: tuple) -> float:
    dx, dy = b_xy[0] - a_xy[0], b_xy[1] - a_xy[1]
    ln = math.hypot(dx, dy)
    if ln < 1e-6:
        return math.hypot(pt_xy[0] - a_xy[0], pt_xy[1] - a_xy[1])
    return abs((pt_xy[0] - a_xy[0]) * dy - (pt_xy[1] - a_xy[1]) * dx) / ln


def _rc_in_mask(mask: np.ndarray, rc: tuple) -> bool:
    return 0 <= rc[0] < mask.shape[0] and 0 <= rc[1] < mask.shape[1] and bool(mask[rc[0], rc[1]])


def _bridge_nav_mask(roi: dict, ra: tuple, rb: tuple) -> np.ndarray:
    both_in = _rc_in_mask(roi["zone_sub"], ra) and _rc_in_mask(roi["zone_sub"], rb)
    return (roi["safe"] & roi["zone_sub"]) if both_in else roi["safe"]


def _bridge_chain_ok(nav: np.ndarray, chain: list) -> bool:
    return len(chain) >= 2 and all(_line_clear_on_mask(nav, a, b) for a, b in zip(chain[:-1], chain[1:]))


def _bridge_detour_valid(wchain: list, pa: tuple, pb: tuple, gap_m: float) -> bool:
    return _pts_len_m(wchain) <= gap_m + 0.55 and max(_perp_dev_m(wp, pa, pb) for wp in wchain) <= 0.48


def _bridge_chain_from_roi(pa: tuple, pb: tuple, roi: dict):
    ra, rb = w2roi(roi, pa[0], pa[1]), w2roi(roi, pb[0], pb[1])
    nav = _bridge_nav_mask(roi, ra, rb)
    if not (_rc_in_mask(nav, ra) and _rc_in_mask(nav, rb)):
        return None
    chain = _route_on_mask(nav, ra, rb)
    return [roi2w(roi, p[0], p[1]) for p in chain] if _bridge_chain_ok(nav, chain) else None


def _try_bridge_gap_roi(pts_a: list, pts_b: list, roi: dict):
    pa, pb = pts_a[-1], pts_b[0]
    gap_m = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
    if not (0.02 <= gap_m <= 0.70):
        return None
    wchain = _bridge_chain_from_roi(pa, pb, roi)
    if wchain is None or not _bridge_detour_valid(wchain, pa, pb, gap_m):
        return None
    return wchain[1:-1] if len(wchain) > 2 else []


def _bridge_safe_subruns(subs: list, roi: dict) -> list:
    if len(subs) < 2:
        return subs
    merged = [list(subs[0])]
    for nxt in subs[1:]:
        detour = _try_bridge_gap_roi(merged[-1], nxt, roi)
        if detour is None:
            merged.append(list(nxt))
        else:
            merged[-1].extend(detour)
            merged[-1].extend(nxt)
    return merged


def _simplify_collinear(pts: list, eps_m: float = 0.025) -> list:
    if len(pts) <= 2:
        return pts
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        if _perp_dev_m(pts[i], out[-1], pts[i + 1]) > eps_m or math.hypot(pts[i][0] - out[-1][0], pts[i][1] - out[-1][1]) > 0.85:
            out.append(pts[i])
    out.append(pts[-1])
    return out


def _subrun_to_wps(pts: list, zid: str, zname: str, rid: int) -> list:
    simp = _simplify_collinear(pts)
    drives = [
        {"x": round(x, 3), "y": round(y, 3), "yaw": 0.0, "zone_id": zid, "zone_name": zname, "phase": "stripe", "action": "drive", "run_id": rid}
        for x, y in simp
    ]
    return _reinsert_mid_rotates(drives) if len(drives) >= 2 else drives


def _last_drive_xy(cur: list, fallback):
    drives = [w for w in cur if w.get("action", "drive") == "drive"]
    return (float(drives[-1]["x"]), float(drives[-1]["y"])) if drives else fallback


def _apply_transit_phase(wp: dict, prev_end):
    if prev_end is not None:
        if math.hypot(float(wp["x"]) - prev_end[0], float(wp["y"]) - prev_end[1]) > 1.10:
            wp["phase"] = "transit_stripe"
    elif wp.get("phase") == "transit_stripe":
        wp["phase"] = "stripe"


def _tag_run_transit(cur: list, prev_end):
    d_idx = next((i for i, w in enumerate(cur) if w.get("action", "drive") == "drive"), None)
    if d_idx is None:
        return prev_end
    _apply_transit_phase(cur[d_idx], prev_end)
    return _last_drive_xy(cur, prev_end)


def _flatten_with_transits(runs: list) -> list:
    out, prev_end = [], None
    for run in runs:
        if not run:
            continue
        cur = [dict(w) for w in run]
        prev_end = _tag_run_transit(cur, prev_end)
        out.extend(cur)
    return out


def _next_run_id(runs: list) -> int:
    rids = [int(w["run_id"]) for r in runs for w in r if w.get("run_id") is not None]
    return (max(rids) + 1) if rids else 1


def _zone_added_roi(map_pgm: str, live_env_pgm: str, zone_poly: list, meta: dict, wall_clearance_m: float):
    loaded = _load_map_meta(map_pgm, live_env_pgm, meta) if zone_poly else None
    if loaded is None:
        return None, None
    base_arr, live_arr, res, ox, oy = loaded
    h, w = base_arr.shape
    r0, r1, c0, c1, roi_ox, roi_oy = compute_roi_bounds(zone_poly, h, w, ox, oy, res, pad_m=0.40)
    if r0 >= r1 or c0 >= c1:
        return None, None
    bsub, lsub = base_arr[r0:r1, c0:c1], live_arr[r0:r1, c0:c1]
    zmask = _compute_zone_sub(zone_poly, c1 - c0, r1 - r0, res, roi_ox, roi_oy)
    added = (((bsub >= 230) | ((bsub >= 100) & (bsub < 230))) & (lsub < 100)) & zmask
    if not np.any(added):
        return None, None
    added_dil = _disk_dilation(added, max(1.0, (float(wall_clearance_m) + 0.12) / res))
    return {"h": r1 - r0, "w": c1 - c0, "res": res, "ox": roi_ox, "oy": roi_oy}, added_dil


def _patch_affected_run(run: list, roi: dict, zid: str, zname: str, next_rid: int, tracker, pose_xy: tuple) -> tuple:
    drives = [w for w in run if w.get("action", "drive") == "drive"]
    subs = _bridge_safe_subruns(_split_safe_subruns(drives, roi), roi)
    out, cur_xy = [], pose_xy
    for sub in subs:
        wps = _subrun_to_wps(sub, zid, zname, next_rid)
        next_rid += 1
        if tracker is not None:
            wps = filter_uncleaned_stripes(wps, tracker, cur_xy)
        if wps:
            out.append(wps)
            cur_xy = (float(wps[-1]["x"]), float(wps[-1]["y"]))
    return out, next_rid


def _collect_aff_pts(rem_runs: list, affected_idxs: list) -> list:
    return [(float(w["x"]), float(w["y"])) for i in affected_idxs for w in rem_runs[i] if w.get("action", "drive") == "drive"]


def _apply_blocked_patches(rem_runs: list, aff_set: set, roi: dict, zid: str, zname: str, tracker, pose_xy: tuple) -> list:
    next_rid, out_runs = _next_run_id(rem_runs), []
    for i, run in enumerate(rem_runs):
        if i not in aff_set:
            out_runs.append(run)
            continue
        patched_list, next_rid = _patch_affected_run(run, roi, zid, zname, next_rid, tracker, pose_xy)
        out_runs.extend(patched_list)
    return out_runs


def _patch_stripes_blocked(rem_runs: list, pose_xy: tuple, zone_poly: list, meta: dict, map_pgm: str, live_env_pgm: str, keepout_pgm, display_pgm, zid: str, zname: str, tracker, kin, wall_clearance_m: float):
    zroi, added_dil = _zone_added_roi(map_pgm, live_env_pgm, zone_poly, meta, wall_clearance_m)
    affected_idxs = [] if zroi is None else [i for i, run in enumerate(rem_runs) if _run_hits_mask(run, zroi, added_dil)]
    if not affected_idxs:
        return _flatten_with_transits(rem_runs), {"mode": "blocked", "affected_runs": 0, "kept_runs": len(rem_runs)}
    aff_pts = _collect_aff_pts(rem_runs, affected_idxs)
    roi = build_local_roi_masks(map_pgm, live_env_pgm, meta, aff_pts, keepout_pgm=keepout_pgm, display_pgm=display_pgm, zone_poly=zone_poly, pad_m=1.25, wall_clearance_m=wall_clearance_m, kin=kin) if aff_pts else None
    if roi is None:
        return None
    out_runs = _apply_blocked_patches(rem_runs, set(affected_idxs), roi, zid, zname, tracker, pose_xy)
    return _flatten_with_transits(out_runs), {"mode": "blocked", "affected_runs": len(affected_idxs), "kept_runs": len(rem_runs) - len(affected_idxs)}


def _cleared_world_pts(cleared: np.ndarray, tracker, h: int, w: int, r0: int, c0: int, ox: float, oy: float, res: float):
    if tracker is not None and getattr(tracker, "grid", None) is not None and tracker.grid.shape == (h, w):
        cleared = cleared & (~tracker.grid[r0 : r0 + cleared.shape[0], c0 : c0 + cleared.shape[1]])
    rs, cs = np.nonzero(cleared)
    if len(rs) == 0:
        return cleared, []
    pts = [
        (ox + int(cs.min() + c0) * res, oy + (h - 1 - int(rs.max() + r0)) * res),
        (ox + int(cs.max() + c0) * res, oy + (h - 1 - int(rs.min() + r0)) * res),
    ]
    return cleared, pts


def _pts_to_drive_wps(pts: list, zid: str, zname: str, rid: int) -> list:
    drives = []
    for idx, (wx, wy) in enumerate(pts):
        nx, ny = pts[idx + 1] if idx + 1 < len(pts) else (wx, wy)
        fallback = drives[-1]["yaw"] if drives else 0.0
        yaw = round(math.atan2(ny - wy, nx - wx), 3) if math.hypot(nx - wx, ny - wy) > 1e-4 else fallback
        drives.append({"x": wx, "y": wy, "yaw": yaw, "zone_id": zid, "zone_name": zname, "phase": "stripe", "action": "drive", "run_id": rid})
    return drives


def _local_runs_to_wps(runs: list, roi: dict, zid: str, zname: str, next_rid: int) -> list:
    out_runs = []
    for r_i, run in enumerate(runs):
        exp = _expand_kinematic_stripe_waypoints(_pts_to_drive_wps([roi2w(roi, p[0], p[1]) for p in run], zid, zname, next_rid + r_i))
        sub = _subdivide_waypoints_max_step(exp, max_step_m=1.0, solid_obs=roi["solid_obs"], nav_mask=roi["safe"], res=roi["res"], ox=roi["ox"], oy=roi["oy"], h=roi["h"], w=roi["w"], d_half_w=roi["d_half_w"])
        if sub:
            out_runs.append(sub)
    return out_runs


def _insert_local_runs(existing: list, new_runs: list, pose_xy: tuple) -> list:
    if not existing:
        return _flatten_with_transits(new_runs)
    n0 = new_runs[0][0]
    nx0, ny0 = float(n0["x"]), float(n0["y"])
    if math.hypot(nx0 - pose_xy[0], ny0 - pose_xy[1]) <= 1.5:
        return _flatten_with_transits(new_runs + existing)
    best_i = min(range(len(existing)), key=lambda i: math.hypot(float(existing[i][-1]["x"]) - nx0, float(existing[i][-1]["y"]) - ny0))
    return _flatten_with_transits(existing[: best_i + 1] + new_runs + existing[best_i + 1 :])


def _opened_area_valid(bbox_pts: list, n_clr: int, n_zone: int, res: float) -> bool:
    return bool(bbox_pts) and area_cells_for_m2(0.06, res, min_cells=12) <= n_clr <= 0.35 * max(1, n_zone)


def _find_opened_bbox(map_pgm: str, live_env_pgm: str, zone_poly: list, meta: dict, tracker):
    loaded = _load_map_meta(map_pgm, live_env_pgm, meta) if zone_poly else None
    if loaded is None:
        return None, None
    base_arr, live_arr, res, ox, oy = loaded
    h, w = base_arr.shape
    r0, r1, c0, c1, roi_ox, roi_oy = compute_roi_bounds(zone_poly, h, w, ox, oy, res, pad_m=0.25)
    if r0 >= r1 or c0 >= c1:
        return None, None
    zmask = _compute_zone_sub(zone_poly, c1 - c0, r1 - r0, res, roi_ox, roi_oy)
    cleared_full, bbox_pts = _cleared_world_pts((base_arr[r0:r1, c0:c1] < 230) & (live_arr[r0:r1, c0:c1] >= 230) & zmask, tracker, h, w, r0, c0, ox, oy, res)
    if not _opened_area_valid(bbox_pts, int(np.count_nonzero(cleared_full)), int(np.count_nonzero(zmask)), res):
        return None, None
    return bbox_pts, (h, w)


def _filter_local_runs_tracker(local_runs: list, tracker, pose_xy: tuple) -> list:
    if tracker is None:
        return local_runs
    return [fr for r in local_runs for fr in _split_stripe_runs(filter_uncleaned_stripes(r, tracker, pose_xy)) if fr]


def _uncleaned_opened_mask(roi: dict, full_shape: tuple, tracker) -> np.ndarray:
    clr_local = roi["live_cleared"] & roi["zone_sub"]
    if tracker is not None and getattr(tracker, "grid", None) is not None and tracker.grid.shape == full_shape:
        clr_local = clr_local & (~tracker.grid[roi["r0"] : roi["r1"], roi["c0"] : roi["c1"]])
    return _disk_dilation(clr_local, max(1.0, 0.20 / roi["res"])) & roi["safe"] & roi["zone_sub"]


def _plan_local_opened_runs(roi: dict, full_shape: tuple, sweep_angle_deg: float, lane_spacing_m: float, pose_xy: tuple, tracker, zid: str, zname: str, next_rid: int) -> list:
    opened_clean = _uncleaned_opened_mask(roi, full_shape, tracker)
    if not np.any(opened_clean):
        return []
    theta0 = (-math.radians(float(sweep_angle_deg))) % math.pi
    lane_step = max(4, int(round(float(lane_spacing_m) / roi["res"])))
    s_rc = w2roi(roi, pose_xy[0], pose_xy[1])
    cands = [c for th in (theta0, (theta0 + 0.5 * math.pi) % math.pi) if (c := _plan_stripes_for_angle(opened_clean, roi["safe"], th, lane_step, s_rc, res=roi["res"])).get("runs")]
    if not cands:
        return []
    local_runs = _local_runs_to_wps(max(cands, key=lambda c: (c["covered_cells"], -c["u_turns"]))["runs"], roi, zid, zname, next_rid)
    return _filter_local_runs_tracker(local_runs, tracker, pose_xy)


def _patch_stripes_opened(rem_runs: list, pose_xy: tuple, zone_poly: list, sweep_angle_deg: float, lane_spacing_m: float, meta: dict, map_pgm: str, live_env_pgm: str, keepout_pgm, display_pgm, zid: str, zname: str, tracker, kin, wall_clearance_m: float):
    bbox_pts, full_shape = _find_opened_bbox(map_pgm, live_env_pgm, zone_poly, meta, tracker)
    roi = build_local_roi_masks(map_pgm, live_env_pgm, meta, bbox_pts, keepout_pgm=keepout_pgm, display_pgm=display_pgm, zone_poly=zone_poly, pad_m=1.25, wall_clearance_m=wall_clearance_m, kin=kin) if bbox_pts else None
    local_runs = _plan_local_opened_runs(roi, full_shape, sweep_angle_deg, lane_spacing_m, pose_xy, tracker, zid, zname, _next_run_id(rem_runs)) if roi is not None else []
    if not local_runs:
        return None
    return _insert_local_runs(rem_runs, local_runs, pose_xy), {"mode": "opened", "added_runs": len(local_runs), "kept_runs": len(rem_runs)}


def patch_stripes_local(
    stripes: list,
    idx: int,
    pose_xy: tuple,
    zone_poly: list,
    sweep_angle_deg: float,
    lane_spacing_m: float,
    meta: dict,
    map_pgm: str,
    live_env_pgm: str,
    keepout_pgm: str = None,
    display_pgm: str = None,
    zid: str = "",
    zname: str = "",
    tracker=None,
    blocked: bool = True,
    kin: dict = None,
    wall_clearance_m: float = 0.20,
):
    """Patch only affected stripe runs (blocked) or insert short local stripes (opened)."""
    rem = list(stripes[idx:]) if stripes else []
    rem_runs = _split_stripe_runs(rem) if rem else []
    if blocked:
        if not rem_runs:
            return None
        return _patch_stripes_blocked(rem_runs, pose_xy, zone_poly, meta, map_pgm, live_env_pgm, keepout_pgm, display_pgm, zid, zname, tracker, kin, wall_clearance_m)
    return _patch_stripes_opened(rem_runs, pose_xy, zone_poly, sweep_angle_deg, lane_spacing_m, meta, map_pgm, live_env_pgm, keepout_pgm, display_pgm, zid, zname, tracker, kin, wall_clearance_m)
