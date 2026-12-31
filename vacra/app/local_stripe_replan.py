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
from local_stripe_replan_helpers import (
    filter_patched_subruns, reachable_subrun_mask, sample_run_pts_with_perp,
    select_run_patch_nav, step_recentered_subrun,
)
from planner.edge_planner import _expand_kinematic_stripe_waypoints, _subdivide_waypoints_max_step
from planner.grid_routing import _disk_dilation, _line_clear_on_mask, _route_on_mask
from planner.stripe_planner import _plan_stripes_for_angle


def _append_seg_samples(pts: list, a: dict, b: dict, step_m: float):
    x0, y0, x1, y1 = float(a["x"]), float(a["y"]), float(b["x"]), float(b["y"])
    steps = max(1, int(math.ceil(math.hypot(x1 - x0, y1 - y0) / max(1e-3, step_m))))
    pts.extend((x0 + (k / float(steps)) * (x1 - x0), y0 + (k / float(steps)) * (y1 - y0)) for k in range(1, steps + 1))


def _sample_run_pts(drives: list, step_m: float = 0.08) -> list:
    if not drives:
        return []
    pts = [(float(drives[0]["x"]), float(drives[0]["y"]))]
    for a, b in zip(drives[:-1], drives[1:]):
        _append_seg_samples(pts, a, b, step_m)
    return pts


def _pt_hits_mask(roi: dict, mask: np.ndarray, wx: float, wy: float) -> bool:
    lr, lc = w2roi(roi, wx, wy)
    return 0 <= lr < roi["h"] and 0 <= lc < roi["w"] and bool(mask[lr, lc])


def _run_hits_mask(run: list, roi: dict, mask: np.ndarray) -> bool:
    drives = [w for w in run if w.get("action", "drive") == "drive"]
    return any(_pt_hits_mask(roi, mask, wx, wy) for wx, wy in _sample_run_pts(drives, step_m=0.08))


def _pts_len_m(pts: list) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:]))


def _flush_subrun(subs: list, cur: list):
    if cur and _pts_len_m(cur) >= 0.20:
        subs.append(cur)


def _split_safe_subruns(drives: list, roi: dict, nav: np.ndarray = None) -> list:
    eff_nav = roi["safe"] if nav is None else nav
    subs, cur = [], []
    for sample in sample_run_pts_with_perp(drives, step_m=0.04):
        cur = step_recentered_subrun(subs, cur, roi, eff_nav, sample, _flush_subrun, w2roi)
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


def _bridge_nav_mask(roi: dict, ra: tuple, rb: tuple, base_nav: np.ndarray = None) -> np.ndarray:
    nav = roi["safe"] if base_nav is None else base_nav
    both_in = _rc_in_mask(roi["zone_sub"], ra) and _rc_in_mask(roi["zone_sub"], rb)
    return (nav & roi["zone_sub"]) if both_in else nav


def _bridge_chain_ok(nav: np.ndarray, chain: list) -> bool:
    return len(chain) >= 2 and all(_line_clear_on_mask(nav, a, b) for a, b in zip(chain[:-1], chain[1:]))


def _bridge_detour_valid(wchain: list, pa: tuple, pb: tuple, gap_m: float) -> bool:
    return _pts_len_m(wchain) <= gap_m + 0.55 and max(_perp_dev_m(wp, pa, pb) for wp in wchain) <= 0.48


def _bridge_chain_from_roi(pa: tuple, pb: tuple, roi: dict, base_nav: np.ndarray = None):
    ra, rb = w2roi(roi, pa[0], pa[1]), w2roi(roi, pb[0], pb[1])
    nav = _bridge_nav_mask(roi, ra, rb, base_nav=base_nav)
    if not (_rc_in_mask(nav, ra) and _rc_in_mask(nav, rb)):
        return None
    chain = _route_on_mask(nav, ra, rb)
    return [roi2w(roi, p[0], p[1]) for p in chain] if _bridge_chain_ok(nav, chain) else None


def _try_bridge_gap_roi(pts_a: list, pts_b: list, roi: dict, base_nav: np.ndarray = None):
    pa, pb = pts_a[-1], pts_b[0]
    gap_m = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
    if not (0.02 <= gap_m <= 0.70):
        return None
    wchain = _bridge_chain_from_roi(pa, pb, roi, base_nav=base_nav)
    if wchain is None or not _bridge_detour_valid(wchain, pa, pb, gap_m):
        return None
    return wchain[1:-1] if len(wchain) > 2 else []


def _merge_or_append_sub(merged: list, nxt: list, roi: dict, base_nav: np.ndarray = None):
    detour = _try_bridge_gap_roi(merged[-1], nxt, roi, base_nav=base_nav)
    if detour is None:
        merged.append(list(nxt))
        return
    merged[-1].extend(detour)
    merged[-1].extend(nxt)


def _bridge_safe_subruns(subs: list, roi: dict, base_nav: np.ndarray = None) -> list:
    if len(subs) < 2:
        return subs
    merged = [list(subs[0])]
    for nxt in subs[1:]:
        _merge_or_append_sub(merged, nxt, roi, base_nav=base_nav)
    return merged


def _collinear_keep(pt: tuple, prev: tuple, nxt: tuple, eps_m: float) -> bool:
    return _perp_dev_m(pt, prev, nxt) > eps_m or math.hypot(pt[0] - prev[0], pt[1] - prev[1]) > 0.85


def _simplify_collinear(pts: list, eps_m: float = 0.025) -> list:
    if len(pts) <= 2:
        return pts
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        _collinear_keep(pts[i], out[-1], pts[i + 1], eps_m) and out.append(pts[i])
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


def _clear_transit_if_first(wp: dict):
    if wp.get("phase") == "transit_stripe":
        wp["phase"] = "stripe"


def _apply_transit_phase(wp: dict, prev_end):
    if prev_end is None:
        _clear_transit_if_first(wp)
        return
    if math.hypot(float(wp["x"]) - prev_end[0], float(wp["y"]) - prev_end[1]) > 1.10:
        wp["phase"] = "transit_stripe"


def _tag_run_transit(cur: list, prev_end):
    d_idx = next((i for i, w in enumerate(cur) if w.get("action", "drive") == "drive"), None)
    if d_idx is None:
        return prev_end
    _apply_transit_phase(cur[d_idx], prev_end)
    return _last_drive_xy(cur, prev_end)


def _append_tagged_run(out: list, run: list, prev_end):
    if not run:
        return prev_end
    cur = [dict(w) for w in run]
    prev_end = _tag_run_transit(cur, prev_end)
    out.extend(cur)
    return prev_end


def _flatten_with_transits(runs: list) -> list:
    out, prev_end = [], None
    for run in runs:
        prev_end = _append_tagged_run(out, run, prev_end)
    return out


def _next_run_id(runs: list) -> int:
    rids = [int(w["run_id"]) for r in runs for w in r if w.get("run_id") is not None]
    return (max(rids) + 1) if rids else 1


def _added_roi_mask(base_arr: np.ndarray, live_arr: np.ndarray, zone_poly: list, bounds: tuple, res: float):
    r0, r1, c0, c1, roi_ox, roi_oy = bounds
    bsub, lsub = base_arr[r0:r1, c0:c1], live_arr[r0:r1, c0:c1]
    zmask = _compute_zone_sub(zone_poly, c1 - c0, r1 - r0, res, roi_ox, roi_oy)
    return (((bsub >= 230) | ((bsub >= 100) & (bsub < 230))) & (lsub < 100)) & zmask


def _zone_added_roi_from_loaded(loaded: tuple, zone_poly: list, wall_clearance_m: float):
    base_arr, live_arr, res, ox, oy = loaded
    bounds = compute_roi_bounds(zone_poly, base_arr.shape[0], base_arr.shape[1], ox, oy, res, pad_m=0.40)
    r0, r1, c0, c1, roi_ox, roi_oy = bounds
    if r0 >= r1 or c0 >= c1:
        return None, None
    added = _added_roi_mask(base_arr, live_arr, zone_poly, bounds, res)
    if not np.any(added):
        return None, None
    added_dil = _disk_dilation(added, max(1.0, (float(wall_clearance_m) + 0.02) / res))
    return {"h": r1 - r0, "w": c1 - c0, "res": res, "ox": roi_ox, "oy": roi_oy}, added_dil


def _zone_added_roi(map_pgm: str, live_env_pgm: str, zone_poly: list, meta: dict, wall_clearance_m: float):
    loaded = _load_map_meta(map_pgm, live_env_pgm, meta) if zone_poly else None
    return (None, None) if loaded is None else _zone_added_roi_from_loaded(loaded, zone_poly, wall_clearance_m)


def _filter_subrun_wps(wps: list, tracker, cur_xy: tuple) -> list:
    return filter_uncleaned_stripes(wps, tracker, cur_xy) if tracker is not None else wps


def _append_subrun_wps(out: list, sub: list, zid: str, zname: str, rid: int, tracker, cur_xy: tuple) -> tuple:
    wps = _filter_subrun_wps(_subrun_to_wps(sub, zid, zname, rid), tracker, cur_xy)
    if not wps:
        return cur_xy
    out.append(wps)
    return float(wps[-1]["x"]), float(wps[-1]["y"])


def _patch_affected_run(run: list, roi: dict, zid: str, zname: str, next_rid: int, tracker, pose_xy: tuple) -> tuple:
    drives = [w for w in run if w.get("action", "drive") == "drive"]
    nav = select_run_patch_nav(drives, roi, _sample_run_pts, w2roi)
    subs = _bridge_safe_subruns(_split_safe_subruns(drives, roi, nav=nav), roi, base_nav=nav)
    reach = reachable_subrun_mask(nav, roi, pose_xy, w2roi)
    subs = filter_patched_subruns(subs, roi, reach, w2roi, _pts_len_m)
    out, cur_xy = [], pose_xy
    for sub in subs:
        cur_xy = _append_subrun_wps(out, sub, zid, zname, next_rid, tracker, cur_xy)
        next_rid += 1
    return out, next_rid


def _collect_aff_pts(rem_runs: list, affected_idxs: list) -> list:
    return [(float(w["x"]), float(w["y"])) for i in affected_idxs for w in rem_runs[i] if w.get("action", "drive") == "drive"]


def _apply_one_blocked_run(out_runs: list, i: int, run: list, aff_set: set, roi: dict, zid: str, zname: str, next_rid: int, tracker, pose_xy: tuple) -> int:
    if i not in aff_set:
        out_runs.append(run)
        return next_rid
    patched_list, next_rid = _patch_affected_run(run, roi, zid, zname, next_rid, tracker, pose_xy)
    out_runs.extend(patched_list)
    return next_rid


def _apply_blocked_patches(rem_runs: list, aff_set: set, roi: dict, zid: str, zname: str, tracker, pose_xy: tuple) -> list:
    next_rid, out_runs = _next_run_id(rem_runs), []
    for i, run in enumerate(rem_runs):
        next_rid = _apply_one_blocked_run(out_runs, i, run, aff_set, roi, zid, zname, next_rid, tracker, pose_xy)
    return out_runs


def _affected_run_idxs(rem_runs: list, zroi, added_dil) -> list:
    if zroi is None:
        return []
    return [i for i, run in enumerate(rem_runs) if _run_hits_mask(run, zroi, added_dil)]


def _build_blocked_roi(map_pgm: str, live_env_pgm: str, meta: dict, aff_pts: list, keepout_pgm, display_pgm, zone_poly: list, wall_clearance_m: float, kin, clrs: tuple = (None, None, None)):
    if not aff_pts:
        return None
    return build_local_roi_masks(map_pgm, live_env_pgm, meta, aff_pts, keepout_pgm=keepout_pgm, display_pgm=display_pgm, zone_poly=zone_poly, pad_m=1.25, wall_clearance_m=wall_clearance_m, edge_clearance_m=clrs[1], leg_clearance_m=clrs[2], kin=kin)


def _patch_stripes_blocked(rem_runs: list, pose_xy: tuple, zone_poly: list, meta: dict, map_pgm: str, live_env_pgm: str, keepout_pgm, display_pgm, zid: str, zname: str, tracker, kin, wall_clearance_m, clrs: tuple = (None, None, None)):
    from chassis_geom import chassis_half_w_m
    hw = chassis_half_w_m(kin or {})
    eff_wall = (hw + 0.032) if wall_clearance_m is None else max(float(wall_clearance_m), hw + 0.010)
    zroi, added_dil = _zone_added_roi(map_pgm, live_env_pgm, zone_poly, meta, eff_wall)
    affected_idxs = _affected_run_idxs(rem_runs, zroi, added_dil)
    if not affected_idxs:
        return _flatten_with_transits(rem_runs), {"mode": "blocked", "affected_runs": 0, "kept_runs": len(rem_runs)}
    roi = _build_blocked_roi(map_pgm, live_env_pgm, meta, _collect_aff_pts(rem_runs, affected_idxs), keepout_pgm, display_pgm, zone_poly, eff_wall, kin, clrs)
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


def _drive_yaw_at(pts: list, idx: int, drives: list) -> float:
    wx, wy = pts[idx]
    nx, ny = pts[idx + 1] if idx + 1 < len(pts) else (wx, wy)
    if math.hypot(nx - wx, ny - wy) > 1e-4:
        return round(math.atan2(ny - wy, nx - wx), 3)
    return drives[-1]["yaw"] if drives else 0.0


def _pts_to_drive_wps(pts: list, zid: str, zname: str, rid: int) -> list:
    drives = []
    for idx, (wx, wy) in enumerate(pts):
        yaw = _drive_yaw_at(pts, idx, drives)
        drives.append({"x": wx, "y": wy, "yaw": yaw, "zone_id": zid, "zone_name": zname, "phase": "stripe", "action": "drive", "run_id": rid})
    return drives


def _one_local_run_wps(run: list, roi: dict, zid: str, zname: str, rid: int):
    exp = _expand_kinematic_stripe_waypoints(_pts_to_drive_wps([roi2w(roi, p[0], p[1]) for p in run], zid, zname, rid))
    return _subdivide_waypoints_max_step(exp, max_step_m=1.0, solid_obs=roi["solid_obs"], nav_mask=roi["safe"], res=roi["res"], ox=roi["ox"], oy=roi["oy"], h=roi["h"], w=roi["w"], d_half_w=roi["d_half_w"], wall_sensor=roi.get("wall_sensor", "right"))


def _local_runs_to_wps(runs: list, roi: dict, zid: str, zname: str, next_rid: int) -> list:
    subs = (_one_local_run_wps(run, roi, zid, zname, next_rid + r_i) for r_i, run in enumerate(runs))
    return [sub for sub in subs if sub]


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


def _opened_cells_mask(base_sub: np.ndarray, live_sub: np.ndarray, zmask: np.ndarray) -> np.ndarray:
    return (((base_sub < 230) & (live_sub >= 230)) | (live_sub == 255)) & zmask


def _opened_bbox_from_loaded(loaded: tuple, zone_poly: list, tracker):
    base_arr, live_arr, res, ox, oy = loaded
    h, w = base_arr.shape
    r0, r1, c0, c1, roi_ox, roi_oy = compute_roi_bounds(zone_poly, h, w, ox, oy, res, pad_m=0.25)
    if r0 >= r1 or c0 >= c1:
        return None, None
    zmask = _compute_zone_sub(zone_poly, c1 - c0, r1 - r0, res, roi_ox, roi_oy)
    cleared_full, bbox_pts = _cleared_world_pts(_opened_cells_mask(base_arr[r0:r1, c0:c1], live_arr[r0:r1, c0:c1], zmask), tracker, h, w, r0, c0, ox, oy, res)
    if not _opened_area_valid(bbox_pts, int(np.count_nonzero(cleared_full)), int(np.count_nonzero(zmask)), res):
        return None, None
    return bbox_pts, (h, w)


def _find_opened_bbox(map_pgm: str, live_env_pgm: str, zone_poly: list, meta: dict, tracker):
    loaded = _load_map_meta(map_pgm, live_env_pgm, meta) if zone_poly else None
    return (None, None) if loaded is None else _opened_bbox_from_loaded(loaded, zone_poly, tracker)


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


def _patch_stripes_opened(rem_runs: list, pose_xy: tuple, zone_poly: list, sweep_angle_deg: float, lane_spacing_m: float, meta: dict, map_pgm: str, live_env_pgm: str, keepout_pgm, display_pgm, zid: str, zname: str, tracker, kin, wall_clearance_m: float, clrs: tuple = (None, None, None)):
    bbox_pts, full_shape = _find_opened_bbox(map_pgm, live_env_pgm, zone_poly, meta, tracker)
    roi = build_local_roi_masks(map_pgm, live_env_pgm, meta, bbox_pts, keepout_pgm=keepout_pgm, display_pgm=display_pgm, zone_poly=zone_poly, pad_m=1.25, wall_clearance_m=wall_clearance_m, edge_clearance_m=clrs[1], leg_clearance_m=clrs[2], kin=kin) if bbox_pts else None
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
    wall_clearance_m: float = None,
    edge_clearance_m: float = None,
    leg_clearance_m: float = None,
):
    """Patch only affected stripe runs (blocked) or insert short local stripes (opened)."""
    rem = list(stripes[idx:]) if stripes else []
    rem_runs = _split_stripe_runs(rem) if rem else []
    clrs = (wall_clearance_m, edge_clearance_m, leg_clearance_m)
    if not blocked:
        return _patch_stripes_opened(rem_runs, pose_xy, zone_poly, sweep_angle_deg, lane_spacing_m, meta, map_pgm, live_env_pgm, keepout_pgm, display_pgm, zid, zname, tracker, kin, wall_clearance_m, clrs)
    if not rem_runs:
        return None
    return _patch_stripes_blocked(rem_runs, pose_xy, zone_poly, meta, map_pgm, live_env_pgm, keepout_pgm, display_pgm, zid, zname, tracker, kin, wall_clearance_m, clrs)
