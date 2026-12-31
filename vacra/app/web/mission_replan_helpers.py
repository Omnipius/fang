# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure zero-nesting helper functions for MissionReplanMixin."""

import math


def nearest_drive_idx(open_new: list, idxs: list, anchor: tuple) -> int:
    return min(idxs, key=lambda k: math.hypot(open_new[k]["x"] - anchor[0], open_new[k]["y"] - anchor[1]))


def drive_xy_points(wps: list) -> list:
    return [(float(w["x"]), float(w["y"])) for w in filter(lambda w: w.get("action", "drive") == "drive", wps)]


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


def _append_one_wp_seg(out: list, prev_xy: tuple, wpt: dict, seq_i: int, default_phase: str, zid: str) -> tuple:
    if wpt.get("action") == "rotate":
        return prev_xy
    nx, ny = float(wpt["x"]), float(wpt["y"])
    if math.hypot(nx - prev_xy[0], ny - prev_xy[1]) <= 0.01:
        return prev_xy
    out.append([[round(prev_xy[0], 3), round(prev_xy[1], 3)], [round(nx, 3), round(ny, 3)], str(wpt.get("phase") or default_phase), zid, seq_i])
    return (nx, ny)


def append_wps_segs(out: list, wps: list, seq: int, default_phase: str, zid: str) -> None:
    prev_xy = (float(wps[0]["x"]), float(wps[0]["y"]))
    for wi, wpt in enumerate(wps[1:], 1):
        prev_xy = _append_one_wp_seg(out, prev_xy, wpt, seq + wi, default_phase, zid)


def zone_segs_for_merge(old_segs: list, new_segs: list, zid: str, ring_override, active_phase: str, ring_fn, kept_fn, non_edge_fn) -> list:
    rest = list(filter(non_edge_fn, new_segs))
    if ring_override is not None:
        return ring_fn(ring_override, zid) + rest
    if active_phase in ("furniture", "stripe", "done"):
        return kept_fn(old_segs, zid) + rest
    return new_segs


def edge_retry_status_ok(target_wp, nav_status: str) -> bool:
    return bool(target_wp) and nav_status not in ("done:4", "cancelled", "fault", "brush_snag", "paused")


def finalize_splice_tail(tail: list, ring_rem: list, open_len: int, rem_frac: float, max_tail: int, closed: bool, valid_fn) -> list:
    if not closed:
        return tail[:max_tail]
    return tail if valid_fn(tail, ring_rem, open_len, rem_frac, max_tail) else []


def _drop_zone_segs(segs: list, zid: str, is_zone_fn) -> list:
    return list(filter(lambda s: not is_zone_fn(s, zid), segs))


def _first_zone_seg_idx(old_segs: list, zid: str, is_zone_fn) -> int:
    hit = next(filter(lambda pair: is_zone_fn(pair[1], zid), enumerate(old_segs)), None)
    return hit[0] if hit is not None else len(old_segs)


def _only_zone_segs(segs: list, zid: str, is_zone_fn) -> list:
    return list(filter(lambda s: is_zone_fn(s, zid), segs))


def filter_plan_zone_segs(segs_raw: list, zid: str, skip_furn: bool, is_zone_fn) -> list:
    segs = _only_zone_segs(segs_raw, zid, is_zone_fn)
    if not skip_furn:
        return segs
    return list(filter(lambda s: not is_furniture_seg(s), segs))


def splice_zone_segs(old_segs: list, z_segs: list, zid: str, is_zone_fn) -> list:
    insert_at = _first_zone_seg_idx(old_segs, zid, is_zone_fn)
    return _drop_zone_segs(old_segs[:insert_at], zid, is_zone_fn) + z_segs + _drop_zone_segs(old_segs[insert_at:], zid, is_zone_fn)


def stamp_cluster_if_new(mask, vis, out, r0: int, c0: int, rad: int, min_cells: int, bfs_fn) -> None:
    if vis[r0, c0]:
        return
    comp = bfs_fn(mask, vis, r0, c0, rad)
    if len(comp) < min_cells:
        return
    for rr, cc in comp:
        out[rr, cc] = True


def _mid_seg_straight(wps: list, k: int, idx: int, seg_yaw_fn, wrap_fn) -> bool:
    return k > idx and bool(wps[k].get("mid_segment")) and abs(wrap_fn(seg_yaw_fn(wps[k], wps[k + 1]), seg_yaw_fn(wps[k - 1], wps[k]))) <= math.radians(2.0)


def append_chain_via_pt(via: list, wps: list, k: int, idx: int, seg_yaw_fn, wrap_fn) -> None:
    wk = wps[k]
    if _mid_seg_straight(wps, k, idx, seg_yaw_fn, wrap_fn):
        return
    via.append((float(wk["x"]), float(wk["y"])))


def diff_hit_at_wp(wp: dict, diff, h: int, ox: float, oy: float, res: float, rad: int, min_hits: int, disk_fn) -> bool:
    col = int(round((float(wp["x"]) - ox) / res))
    row = (h - 1) - int(round((float(wp["y"]) - oy) / res))
    return disk_fn(diff, row, col, rad, limit=min_hits) >= min_hits


def live_diff_raw(base_arr, live_arr, mode: str):
    if mode == "added":
        return (base_arr >= 100) & (live_arr < 100)
    return ((base_arr < 230) & (live_arr >= 230)) | (live_arr == 255)


def store_diff_cache(cache: dict, lock, key: tuple, diff) -> None:
    with lock:
        if len(cache) > 8:
            cache.clear()
        cache[key] = diff


def get_diff_cache(cache: dict, lock, key: tuple):
    with lock:
        return (True, cache[key]) if key in cache else (False, None)


def _drive_wps(wps: list) -> list:
    return [w for w in (wps or ()) if w.get("action", "drive") == "drive"]


def _count_unblocked_drive(wps: list, blocked_fn) -> int:
    if blocked_fn is None:
        return len(wps)
    return sum(1 for w in wps if not blocked_fn(w))


def _is_stripe_seg(s) -> bool:
    return len(s) >= 3 and s[2] in ("stripe", "transit_stripe")


def _old_stripes_of(old_zp) -> list:
    return list(old_zp.get("stripe_waypoints") or []) if isinstance(old_zp, dict) else []


def _restore_zp_stripe_segs(new_zp: dict, old_zp: dict) -> None:
    old_st_segs = list(filter(_is_stripe_seg, old_zp.get("_segments") or ()))
    if old_st_segs:
        base_segs = list(filter(lambda s: not _is_stripe_seg(s), new_zp.get("_segments") or ()))
        new_zp["_segments"] = base_segs + old_st_segs


def preserve_stripes_on_collapse(
    old_stripes: list, new_stripes: list, blocked_fn=None, min_old: int = 8, min_keep_ratio: float = 0.45,
) -> tuple:
    """Keep existing stripes when a replan collapses them while most original drives are unblocked."""
    old_l, new_l = list(old_stripes), list(new_stripes)
    if len(old_l) < min_old or len(new_l) >= int(len(old_l) * min_keep_ratio):
        return new_l, False
    unblocked_old = _count_unblocked_drive(_drive_wps(old_l), blocked_fn)
    if unblocked_old >= max(min_old, int(len(_drive_wps(new_l)) * 1.8)):
        return old_l, True
    return new_l, False


def restore_collapsed_zp_stripes(runner, new_zp: dict, old_zp: dict, zname: str) -> None:
    """Preserve prior room stripes and preview segments if a mid-edge replan collapses sweeps."""
    if isinstance(new_zp, dict) and new_zp.get("_unreachable"):
        return
    old_st, new_st = _old_stripes_of(old_zp), list(new_zp.get("stripe_waypoints") or [])
    kept, collapsed = preserve_stripes_on_collapse(old_st, new_st, blocked_fn=runner._edge_waypoints_blocked_by_live_env_single)
    if not collapsed:
        return
    new_zp["stripe_waypoints"] = list(kept)
    _restore_zp_stripe_segs(new_zp, old_zp)
    runner.mgr.get_logger().info(f"[LIVE_REMAP_REPLAN] Preserved existing sweeps after mid-edge replan collapse for {zname} ({len(new_st)} < {len(old_st)})")


def commit_unreachable_mid_edge(runner, rs: dict, new_zp: dict, z_idx: int, cur_env) -> tuple:
    """Clear remaining ring/stripe preview for a room sealed off on the live map."""
    new_zp["_planned_env_ver"] = int(cur_env if cur_env is not None else rs["zone_plans"][z_idx].get("_planned_env_ver", rs.get("planned_env_ver", 0)))
    runner._update_zone_preview_and_total(rs["zone_plans"], z_idx, new_zp, ring_override=[])
    with runner.lock:
        rs["total_steps"] = runner.wp_total = runner._recompute_total_steps(rs["step_done"], rs["zone_plans"], z_idx, rem_edge=0, floops=[], stripes=[])
    runner.mgr.get_logger().warning(f"Skipping unreachable room {new_zp.get('zone_name', '')} (closed door / blocked on live map)")
    return [], new_zp


def edge_zone_unusable(zp: dict, edge_wps: list, entry_idx) -> bool:
    return bool(zp.get("_unreachable") or not edge_wps or entry_idx is None)


def is_unreachable_zp(zp) -> bool:
    return isinstance(zp, dict) and bool(zp.get("_unreachable"))


def _majority_blocked(rem_orig: list, blocked_fn) -> bool:
    drv = _drive_wps(rem_orig)
    return bool(drv) and _count_unblocked_drive(drv, blocked_fn) * 2 <= len(drv)


def _collapsed_proactive_stripe(runner, blocked: bool, rem_orig: list, new_l: list, zname: str, clr_m: float) -> bool:
    bfn = lambda w: runner._waypoint_blocked_by_live_env(w, clearance_m=clr_m)
    if blocked and new_l and _majority_blocked(rem_orig, bfn):
        return False
    _, collapsed = preserve_stripes_on_collapse(rem_orig, new_l, blocked_fn=bfn)
    if collapsed:
        runner.mgr.get_logger().info(f"[LIVE_REMAP_REPLAN] Ignoring collapsed stripe replan for {zname} ({len(new_l)} < {len(rem_orig)})")
    return collapsed


def reject_collapsed_stripe_replan(runner, blocked: bool, rem_st, new_fl, stripes: list, idx: int, tracker, pose_xy: tuple, zname: str, empty_fn, filter_fn, clr_m: float) -> bool:
    rem_orig, new_l = filter_fn(stripes[idx:], tracker, pose_xy), list(rem_st or ())
    if empty_fn(blocked, new_l, new_fl) and rem_orig:
        runner.mgr.get_logger().info(f"[LIVE_REMAP_REPLAN] Ignoring empty proactive stripe replan for {zname}; keeping remaining uncleaned stripes")
        return True
    return _collapsed_proactive_stripe(runner, blocked, rem_orig, new_l, zname, clr_m)
