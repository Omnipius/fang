# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Live-map obstacle queries, zone replanning, preview segment updates, and mid-edge splicing."""

import math
import os
import threading

import numpy as np
from PIL import Image

from coverage_planner import plan_coverage
from grid_ops import area_cells_for_m2, bfs_radius_component
from live_replan import filter_uncleaned_edge_arcs, filter_uncleaned_furniture_loops, filter_uncleaned_stripes
from web.paths import active_paths as _ap
from web.mission_phase_helpers import pick_splice_start_idx
from web.mission_phases_helpers import scaled_wp_clr
from web.mission_replan_helpers import (
    append_chain_via_pt, append_wps_segs, diff_hit_at_wp, drive_xy_points,
    edge_retry_status_ok, filter_plan_zone_segs, finalize_splice_tail,
    get_diff_cache, live_diff_raw, nearest_drive_idx, preserve_stripes_on_collapse, reengage_target_and_via,
    splice_zone_segs, stamp_cluster_if_new, store_diff_cache,
    sync_preview_zone_entry, tail_dist_ok, tail_frac_too_large,
    zone_segs_for_merge, zone_wp_total,
)

_EDGE_PHS = ("edge", "edge_rev", "edge_reengage", "transit")
_UNREACHABLE_MARKERS = ("found no path", "no recovery path", "no bypass path", "no path", "unable to recover", "occupied on live map", "localization drift")
_DIFF_CACHE_LOCK = threading.Lock()
_DIFF_CACHE = {}


def _bfs_cluster(mask: np.ndarray, vis: np.ndarray, r0: int, c0: int, rad: int) -> list:
    return bfs_radius_component(mask, vis, r0, c0, rad=rad)


def _filter_added_clusters(mask: np.ndarray, min_cells: int = 6, rad: int = 2) -> np.ndarray:
    """Drop isolated <min_cells speckles using neighborhood BFS, matching live_env_store."""
    if not np.any(mask):
        return mask
    out, vis = np.zeros(mask.shape, dtype=bool), np.zeros(mask.shape, dtype=bool)
    ys, xs = np.nonzero(mask)
    for r0, c0 in zip(ys.tolist(), xs.tolist()):
        stamp_cluster_if_new(mask, vis, out, r0, c0, rad, min_cells, _bfs_cluster)
    return out


def _wrap_diff(a: float, b: float) -> float:
    return math.atan2(math.sin(a - b), math.cos(a - b))


def _seg_yaw(a: dict, b: dict) -> float:
    return math.atan2(float(b["y"]) - float(a["y"]), float(b["x"]) - float(a["x"]))


def _read_gray(path: str) -> np.ndarray:
    with open(path, "rb") as fp, Image.open(fp) as im:
        return np.array(im.convert("L"))


def _compute_live_diff(mode: str):
    from web.paths import active_paths
    ap = active_paths()
    base_arr, live_arr = _read_gray(ap["map_pgm"]), _read_gray(ap["live_env_pgm"])
    if base_arr.shape != live_arr.shape:
        return None
    raw = live_diff_raw(base_arr, live_arr, mode)
    return raw if np.any(raw) else None


def _diff_cache_key(mode: str, res: float):
    from web.paths import active_paths
    ap = active_paths()
    if not (os.path.exists(ap["live_env_pgm"]) and os.path.exists(ap["map_pgm"])):
        return None
    try:
        return (mode, round(float(res), 4), ap["map_pgm"], os.path.getmtime(ap["map_pgm"]), os.path.getmtime(ap["live_env_pgm"]))
    except OSError:
        return None


def _load_live_diff(mode: str = "added", res: float = 0.05):
    key = _diff_cache_key(mode, res)
    if key is None:
        return None
    hit, val = get_diff_cache(_DIFF_CACHE, _DIFF_CACHE_LOCK, key)
    if hit:
        return val
    diff = _compute_live_diff(mode)
    store_diff_cache(_DIFF_CACHE, _DIFF_CACHE_LOCK, key, diff)
    return diff


def _count_disk_hits(mask: np.ndarray, row: int, col: int, rad: int, limit: int = 1) -> int:
    h, w = mask.shape
    r0, r1, c0, c1 = max(0, row - rad), min(h, row + rad + 1), max(0, col - rad), min(w, col + rad + 1)
    if r0 >= r1 or c0 >= c1:
        return 0
    yy, xx = np.ogrid[r0 - row : r1 - row, c0 - col : c1 - col]
    return min(int(np.count_nonzero(mask[r0:r1, c0:c1] & (yy * yy + xx * xx <= rad * rad))), limit)


def _pick_splice_start(open_new: list, anchor: tuple) -> int:
    return pick_splice_start_idx(open_new, anchor, nearest_drive_idx)


def _polyline_len(pts: list) -> float:
    return sum(math.hypot(pts[k]["x"] - pts[k - 1]["x"], pts[k]["y"] - pts[k - 1]["y"]) for k in range(1, len(pts)))


def _slice_closed_tail(cyc: list, open_new: list, ring_end_xy: tuple):
    end_k = min(range(0, max(1, len(open_new))), key=lambda k: math.hypot(cyc[k]["x"] - ring_end_xy[0], cyc[k]["y"] - ring_end_xy[1]))
    if end_k == 0 or math.hypot(cyc[end_k]["x"] - ring_end_xy[0], cyc[end_k]["y"] - ring_end_xy[1]) > 0.60:
        return None
    return list(cyc[: end_k + 1])


def _slice_splice_tail(cyc: list, open_new: list, rem_frac: float, closed: bool, ring_end_xy: tuple):
    if rem_frac > 0.85 or len(cyc) <= 2:
        return list(cyc)
    if closed:
        return _slice_closed_tail(cyc, open_new, ring_end_xy)
    min_end_k = min(len(cyc) - 1, max(1, int(len(cyc) * min(0.25, rem_frac * 0.50))))
    end_k = min(range(min_end_k, len(cyc)), key=lambda k: math.hypot(cyc[k]["x"] - ring_end_xy[0], cyc[k]["y"] - ring_end_xy[1]))
    return list(cyc[: end_k + 1])


def _axis_extent_preserved(rem_xy: list, tail_xy: list, axis: int, max_shrink_m: float) -> bool:
    rem_vals = [p[axis] for p in rem_xy]
    rmin, rmax = min(rem_vals), max(rem_vals)
    if rmax - rmin < 2.0:
        return True
    tail_vals = [p[axis] for p in tail_xy]
    return min(tail_vals) <= rmin + max_shrink_m and max(tail_vals) >= rmax - max_shrink_m


def _tail_preserves_remaining_extent(tail: list, ring_rem: list, max_shrink_m: float = 0.85) -> bool:
    rem_xy, tail_xy = drive_xy_points(ring_rem), drive_xy_points(tail)
    if len(rem_xy) < 4 or not tail_xy:
        return True
    return _axis_extent_preserved(rem_xy, tail_xy, 0, max_shrink_m) and _axis_extent_preserved(rem_xy, tail_xy, 1, max_shrink_m)


def _closed_tail_valid(tail: list, ring_rem: list, open_len: int, rem_frac: float, max_tail: int) -> bool:
    rem_old = max(1, len(ring_rem))
    if len(tail) > min(max_tail, max(rem_old + 8, int(rem_old * 1.6) + 4)):
        return False
    if tail_frac_too_large(len(tail), open_len, rem_frac) or not _tail_preserves_remaining_extent(tail, ring_rem):
        return False
    return True if rem_frac > 0.85 else tail_dist_ok(_polyline_len(ring_rem), _polyline_len(tail))


def _ring_override_segments(ring_override: list, zid: str) -> list:
    if not ring_override:
        return []
    out = []
    append_wps_segs(out, ring_override, 0, "edge", zid)
    return out


def _append_wps_if_any(out: list, wps: list, seq: int, default_phase: str, zid: str) -> None:
    if wps:
        append_wps_segs(out, wps, seq, default_phase, zid)


def _segments_from_wps(seqs: list, default_phase: str, zid: str) -> list:
    out, seq = [], 0
    for wps in seqs:
        _append_wps_if_any(out, wps, seq, default_phase, zid)
        seq += len(wps)
    return out


class MissionReplanMixin:
    """Live-map obstacle checks, greedy replanning, and preview segment splicing."""

    def _recompute_total_steps(self, step_done: int, zone_plans: list, z_idx: int, rem_edge: int = 0, floops: list = None, stripes: list = None) -> int:
        later_cnt = sum(zone_wp_total(z2) for z2 in zone_plans[z_idx + 1 :])
        return max(1, step_done + rem_edge + sum(len(fl_i) for fl_i in (floops or [])) + len(stripes or []) + later_cnt)

    def _maybe_filter_floops(self, floops: list, filter_floops_fn) -> list:
        if filter_floops_fn is not None and floops:
            return filter_floops_fn(floops)
        return floops

    def _collect_replan_floops(self, new_zp: dict, tracker, c_xy: tuple, cleaned_thresh: float = 0.70, filter_floops_fn=None) -> list:
        if getattr(self, "_active_skip_furniture_loops", False):
            return []
        floops = filter_uncleaned_edge_arcs(new_zp.get("edge_waypoints") or [], tracker, c_xy) + filter_uncleaned_furniture_loops(new_zp.get("furniture_edge_waypoints") or [], tracker, c_xy, cleaned_thresh=cleaned_thresh)
        return self._maybe_filter_floops(floops, filter_floops_fn)

    def _apply_replan_segments(self, new_zp: dict, zid: str, cur_env_ver: int, floops: list, stripes: list, zone_plans: list, z_idx: int, step_done: int) -> None:
        kept_edge_segs = list(filter(lambda s: not self._is_non_edge_seg(s), new_zp.get("_segments") or []))
        new_zp["_segments"] = kept_edge_segs + _segments_from_wps(floops, "furniture", zid) + _segments_from_wps([stripes], "stripe", zid)
        new_zp["_planned_env_ver"] = int(cur_env_ver)
        self._update_zone_preview_and_total(zone_plans, z_idx, new_zp)
        with self.lock:
            self.wp_total = self._recompute_total_steps(step_done, zone_plans, z_idx, floops=floops, stripes=stripes)

    def _maybe_replan_furniture_live(self, zid: str, zname: str, cur_env_ver: int, planned_env_ver: int, c_xy: tuple, tracker, zone_plans: list, z_idx: int, step_done: int):
        new_zp = self._replan_single_zone(zid, c_xy)
        if not new_zp:
            return None, None, cur_env_ver
        new_floops = self._collect_replan_floops(new_zp, tracker, c_xy, cleaned_thresh=0.70)
        new_stripes, kept_old = preserve_stripes_on_collapse(zone_plans[z_idx].get("stripe_waypoints") or [], new_zp.get("stripe_waypoints") or [], blocked_fn=lambda w: self._waypoint_blocked_by_live_env(w, clearance_m=scaled_wp_clr(self, -0.068, 0.05, 0.10)))
        if kept_old:
            self.mgr.get_logger().info(f"[LIVE_REMAP_REPLAN] Preserved existing sweeps after mid-furniture replan collapse for {zname}")
        self._apply_replan_segments(new_zp, zid, cur_env_ver, new_floops, new_stripes, zone_plans, z_idx, step_done)
        self.mgr.get_logger().info(f"[LIVE_REMAP_REPLAN] Mid-furniture greedy replan for {zname} (env_v={cur_env_ver}, prev_v={planned_env_ver}, floops={len(new_floops)}, stripes={len(new_stripes)})")
        return new_floops, new_stripes, cur_env_ver

    def _commit_stripe_replan(self, new_zp: dict, zid: str, zname: str, cur_env_ver: int, planned_env_ver: int, rem_stripes: list, new_floops: list, zone_plans: list, z_idx: int, step_done: int):
        self._apply_replan_segments(new_zp, zid, cur_env_ver, new_floops, rem_stripes, zone_plans, z_idx, step_done)
        self.mgr.get_logger().info(f"[LIVE_REMAP_REPLAN] Mid-sweep greedy replan for {zname} (env_v={cur_env_ver}, prev_v={planned_env_ver}, rem_stripes={len(rem_stripes)}, new_floops={len(new_floops)})")

    def _maybe_replan_stripes_live(self, zid: str, zname: str, cur_env_ver: int, planned_env_ver: int, c_xy: tuple, tracker, zone_plans: list, z_idx: int, step_done: int, filter_floops_fn=None, reject_fn=None):
        new_zp = self._replan_single_zone(zid, c_xy)
        if not new_zp:
            return None, [], cur_env_ver
        rem_stripes = filter_uncleaned_stripes(new_zp.get("stripe_waypoints") or [], tracker, c_xy)
        new_floops = self._collect_replan_floops(new_zp, tracker, c_xy, cleaned_thresh=0.55, filter_floops_fn=filter_floops_fn)
        if reject_fn is not None and reject_fn(rem_stripes, new_floops):
            return None, [], cur_env_ver
        self._commit_stripe_replan(new_zp, zid, zname, cur_env_ver, planned_env_ver, rem_stripes, new_floops, zone_plans, z_idx, step_done)
        return rem_stripes, new_floops, cur_env_ver

    def _filter_replan_zone_segs(self, plan: dict, zid: str) -> list:
        return filter_plan_zone_segs(plan.get("segments") or [], zid, bool(getattr(self, "_active_skip_furniture_loops", False)), self._is_zone_seg)

    def _replan_kwargs(self) -> dict:
        cached = getattr(self, "_active_plan_kwargs", None)
        if isinstance(cached, dict):
            return cached
        from robot_profiles import active_plan_kwargs
        return active_plan_kwargs(lane_override=getattr(self, "_active_lane_spacing_m", None))

    def _build_single_zone_plan(self, target: list, all_z: list, zid: str, cur_xy: tuple):
        from web.plan_worker import run_plan_coverage
        ap = _ap()
        plan = run_plan_coverage(plan_coverage, target, self.mgr.meta, map_pgm=ap["map_pgm"], keepout_pgm=ap["keepout_pgm"], start_xy=(float(cur_xy[0]), float(cur_xy[1])), display_pgm=ap["map_display_pgm"], live_env_pgm=ap["live_env_pgm"], all_zones=all_z, **self._replan_kwargs())
        zps = plan.get("zone_plans") or []
        if not zps:
            return {"zone_id": zid, "zone_name": target[0].get("name", zid), "polygon": target[0].get("polygon") or [], "edge_waypoints": [], "furniture_edge_waypoints": [], "stripe_waypoints": [], "_segments": [], "_unreachable": True}
        if getattr(self, "_active_skip_furniture_loops", False):
            zps[0]["furniture_edge_waypoints"] = []
        zps[0]["_segments"] = self._filter_replan_zone_segs(plan, zid)
        return zps[0]

    def _valid_cleaning_zones(self) -> list:
        raw_z = (self.mgr.zones_mgr.get_all() or {}).get("cleaning_zones")
        return [z for z in raw_z if isinstance(z, dict)] if isinstance(raw_z, list) else []

    def _replan_single_zone(self, zid: str, cur_xy: tuple):
        try:
            all_z = self._valid_cleaning_zones()
            target = list(filter(lambda z: z.get("id") == zid, all_z))
            return self._build_single_zone_plan(target, all_z, zid, cur_xy) if target else None
        except Exception as exc:
            self.mgr.get_logger().warning(f"Live zone replan failed ({zid}): {exc}")
            return None

    @staticmethod
    def _is_zone_seg(seg, zid: str) -> bool:
        return len(seg) >= 4 and seg[3] == zid

    @staticmethod
    def _is_non_edge_seg(seg) -> bool:
        return len(seg) >= 3 and seg[2] not in _EDGE_PHS

    def _replace_zone_segs(self, old_segs: list, z_segs: list, zid: str) -> list:
        return splice_zone_segs(old_segs, z_segs, zid, self._is_zone_seg)

    def _kept_edge_segs(self, old_segs: list, zid: str) -> list:
        return list(filter(lambda s: self._is_zone_seg(s, zid) and s[2] in _EDGE_PHS, old_segs))

    def _merge_zone_segments(self, old_segs: list, new_segs: list, zid: str, ring_override):
        z_segs = zone_segs_for_merge(old_segs, new_segs, zid, ring_override, self.active_phase, _ring_override_segments, self._kept_edge_segs, self._is_non_edge_seg)
        return self._replace_zone_segs(old_segs, z_segs, zid) if (z_segs or new_segs) else old_segs

    def _sync_preview_segs(self, lp: dict, new_zp: dict, ring_override) -> None:
        zid = new_zp.get("zone_id")
        if zid and isinstance(lp.get("segments"), list):
            lp["segments"] = self._merge_zone_segments(lp["segments"], list(new_zp.get("_segments") or []), zid, ring_override)

    def _update_zone_preview_and_total(self, zone_plans: list, z_idx: int, new_zp: dict, ring_override: list = None):
        if ring_override is not None:
            new_zp["edge_waypoints"] = list(ring_override)
        zone_plans[z_idx] = new_zp
        lp = self.mgr.last_preview
        if not isinstance(lp, dict):
            return
        sync_preview_zone_entry(lp, zone_plans, z_idx, new_zp)
        self._sync_preview_segs(lp, new_zp, ring_override)

    @staticmethod
    def _skip_trailing_corner_actions(ring: list, nxt: int) -> int:
        while nxt < len(ring) and ring[nxt].get("action") in ("reverse", "rotate"):
            nxt += 1
        return nxt

    @staticmethod
    def _advance_after_skipped_corner(ring: list, target_idx: int) -> int:
        nxt = target_idx + 1
        if target_idx < len(ring) and ring[target_idx].get("corner") in ("inside", "outside"):
            return MissionReplanMixin._skip_trailing_corner_actions(ring, nxt)
        return nxt

    @staticmethod
    def _is_phase_drive(wp: dict, phase: str) -> bool:
        return wp.get("phase") == phase and wp.get("action", "drive") == "drive"

    @staticmethod
    def _merge_reengage_goal(ring: list, idx: int) -> tuple:
        if not MissionReplanMixin._is_phase_drive(ring[idx], "edge_reengage"):
            return idx, None
        j = idx
        while j < len(ring) and MissionReplanMixin._is_phase_drive(ring[j], "edge_reengage"):
            j += 1
        return reengage_target_and_via(ring, idx, j, MissionReplanMixin._is_phase_drive)

    @staticmethod
    def _compatible_chain_phase(start_ph: str, next_ph: str) -> bool:
        if start_ph == "edge_reengage":
            return next_ph in ("edge_reengage", "edge")
        return next_ph == start_ph

    @staticmethod
    def _wp_phase(wp: dict) -> str:
        return str(wp.get("phase") or "edge")

    @staticmethod
    def _is_chainable_drive(nxt: dict, start_ph: str, blocked_fn) -> bool:
        if nxt.get("action", "drive") != "drive":
            return False
        return MissionReplanMixin._compatible_chain_phase(start_ph, MissionReplanMixin._wp_phase(nxt)) and not (blocked_fn is not None and blocked_fn(nxt))

    @staticmethod
    def _is_micro_chain_step(prev: dict, nxt: dict) -> bool:
        step_d = math.hypot(float(nxt["x"]) - float(prev["x"]), float(nxt["y"]) - float(prev["y"]))
        return step_d < 0.02 or (step_d < 0.08 and not MissionReplanMixin._is_corner_wp(nxt))

    @staticmethod
    def _chain_step_yaw_ok(prev: dict, nxt: dict, cur_yaw, max_rad: float) -> tuple:
        if MissionReplanMixin._is_micro_chain_step(prev, nxt):
            return True, cur_yaw
        nyaw = _seg_yaw(prev, nxt)
        return (False, cur_yaw) if (cur_yaw is not None and abs(_wrap_diff(nyaw, cur_yaw)) > max_rad) else (True, nyaw)

    @staticmethod
    def _chain_step_ok(wps: list, j: int, start_ph: str, cur_yaw, max_rad: float, blocked_fn) -> tuple:
        if j >= len(wps) or not MissionReplanMixin._is_chainable_drive(wps[j], start_ph, blocked_fn):
            return False, cur_yaw
        return MissionReplanMixin._chain_step_yaw_ok(wps[j - 1], wps[j], cur_yaw, max_rad)

    @staticmethod
    def _build_chain_via(wps: list, idx: int, target_idx: int) -> list:
        via = []
        for k in range(idx, target_idx):
            append_chain_via_pt(via, wps, k, idx, _seg_yaw, _wrap_diff)
        return via

    @staticmethod
    def _is_corner_wp(wp: dict) -> bool:
        return wp.get("corner") in ("inside", "outside")

    @staticmethod
    def _can_extend_chain(wps: list, idx: int, t_idx: int, max_pts: int, total_len: float) -> bool:
        return (not MissionReplanMixin._is_corner_wp(wps[t_idx])) and (t_idx - idx) < max_pts and total_len < 6.0

    @staticmethod
    def _chain_drive_start_invalid(wps: list, idx: int) -> bool:
        return idx >= len(wps) or wps[idx].get("action", "drive") != "drive"

    @staticmethod
    def _chain_extend_step(wps: list, t_idx: int, start_ph: str, cur_yaw, max_rad: float, blocked_fn, total_len: float) -> tuple:
        ok, nyaw = MissionReplanMixin._chain_step_ok(wps, t_idx + 1, start_ph, cur_yaw, max_rad, blocked_fn)
        if not ok:
            return False, t_idx, cur_yaw, total_len
        step = math.hypot(float(wps[t_idx + 1]["x"]) - float(wps[t_idx]["x"]), float(wps[t_idx + 1]["y"]) - float(wps[t_idx]["y"]))
        return True, t_idx + 1, nyaw, total_len + step

    @staticmethod
    def _chain_via_or_none(wps: list, idx: int, t_idx: int):
        if t_idx == idx:
            return None
        return MissionReplanMixin._build_chain_via(wps, idx, t_idx) or None

    @staticmethod
    def _chain_straight_drive_run(wps: list, idx: int, blocked_fn=None, max_angle_deg: float = 12.0, max_pts: int = 14) -> tuple:
        """Chain consecutive collinear/near-straight (<=12 deg) drive waypoints without mid-wall stops."""
        if MissionReplanMixin._chain_drive_start_invalid(wps, idx):
            return idx, None, False
        start_ph, max_rad, t_idx, cur_yaw, total_len, cont = MissionReplanMixin._wp_phase(wps[idx]), math.radians(float(max_angle_deg)), idx, None, 0.0, True
        while cont and MissionReplanMixin._can_extend_chain(wps, idx, t_idx, max_pts, total_len):
            cont, t_idx, cur_yaw, total_len = MissionReplanMixin._chain_extend_step(wps, t_idx, start_ph, cur_yaw, max_rad, blocked_fn, total_len)
        return t_idx, MissionReplanMixin._chain_via_or_none(wps, idx, t_idx), MissionReplanMixin._is_corner_wp(wps[t_idx])

    def _wp_hits_diff(self, wps: list, mode: str, rad_m: float, min_hits: int) -> bool:
        try:
            res = float(self.mgr.meta["resolution"])
            diff = _load_live_diff(mode, res=res)
            if diff is None:
                return False
            ox, oy, rad = float(self.mgr.meta["origin"][0]), float(self.mgr.meta["origin"][1]), max(2, int(round(rad_m / max(1e-6, res))))
            return any(diff_hit_at_wp(wp, diff, diff.shape[0], ox, oy, res, rad, min_hits, _count_disk_hits) for wp in wps)
        except Exception:
            return False

    def _scaled_wp_clearance(self, clearance_m, extra_m: float, floor_m: float) -> float:
        if clearance_m is not None:
            return float(clearance_m)
        from chassis_geom import chassis_half_w_m
        from web.transit_replan import _runner_kin
        return max(floor_m, chassis_half_w_m(_runner_kin(self)) + extra_m)

    def _waypoint_blocked_by_live_env(self, wp: dict, clearance_m: float = None) -> bool:
        return bool(wp) and self._wp_hits_diff([wp], "added", self._scaled_wp_clearance(clearance_m, 0.012, 0.09), 1)

    def _first_blocked_wp(self, wps: list, clearance_m: float = None):
        clr = self._scaled_wp_clearance(clearance_m, 0.012, 0.09)
        return next(filter(lambda wp: wp.get("action", "drive") == "drive" and self._wp_hits_diff([wp], "added", clr, 1), wps or []), None)

    def _target_wp_live_blocked(self, target_wp: dict) -> bool:
        return self._edge_waypoints_blocked_by_live_env([target_wp]) or self._waypoint_blocked_by_live_env(target_wp, clearance_m=self._scaled_wp_clearance(None, -0.018, 0.07))

    def _should_retry_edge_waypoint_via_live_map(self, target_wp: dict, nav_status: str, driver_last_error: str) -> bool:
        if not edge_retry_status_ok(target_wp, nav_status) or self._target_wp_live_blocked(target_wp):
            return False
        err_l = str(driver_last_error or "").lower()
        return not any(m in err_l for m in _UNREACHABLE_MARKERS)

    def _edge_waypoints_blocked_by_live_env(self, wps: list) -> bool:
        return bool(wps) and self._wp_hits_diff(wps, "added", self._scaled_wp_clearance(None, -0.068, 0.05), 1)

    def _edge_waypoints_opened_by_live_env(self, wps: list) -> bool:
        res = float(self.mgr.meta.get("resolution", 0.05))
        return bool(wps) and self._wp_hits_diff(wps, "cleared", 0.35, area_cells_for_m2(0.04, res, min_cells=12))

    @staticmethod
    def _is_closed_ring(wps: list) -> bool:
        return len(wps) >= 2 and math.hypot(wps[0]["x"] - wps[-1]["x"], wps[0]["y"] - wps[-1]["y"]) < 0.20

    @staticmethod
    def _tail_too_short(tail: list, rem_old: int) -> bool:
        return (not tail) or (rem_old >= 8 and len(tail) < max(6, int(rem_old * 0.35)))

    @staticmethod
    def _open_splice_slice(new_edge: list, closed: bool) -> list:
        return list(new_edge[:-1]) if (closed and len(new_edge) > 2) else list(new_edge)

    @staticmethod
    def _rotate_splice_candidate(new_edge: list, closed: bool, anchor: tuple):
        open_new = MissionReplanMixin._open_splice_slice(new_edge, closed)
        start_k = _pick_splice_start(open_new, anchor)
        cyc = (open_new[start_k:] + open_new[:start_k] + [open_new[start_k]]) if closed else list(open_new[start_k:])
        if closed and math.hypot(cyc[0]["x"] - anchor[0], cyc[0]["y"] - anchor[1]) > 0.80:
            return None, None
        return open_new, cyc

    @staticmethod
    def _splice_mid_edge_replan(ring: list, ei: int, new_edge: list, anchor: tuple, ring_end_xy: tuple, max_extra_wps: int = 35) -> list:
        """Slice a mid-edge replanned loop from anchor to the original loop end without restarting or truncating."""
        if not new_edge or ei >= len(ring):
            return []
        closed = MissionReplanMixin._is_closed_ring(new_edge)
        open_new, cyc = MissionReplanMixin._rotate_splice_candidate(new_edge, closed, anchor)
        if cyc is None:
            return []
        rem_old, rem_frac = max(1, len(ring) - ei), max(1, len(ring) - ei) / max(1, len(ring))
        tail = _slice_splice_tail(cyc, open_new, rem_frac, closed, ring_end_xy)
        if MissionReplanMixin._tail_too_short(tail, rem_old):
            return []
        return finalize_splice_tail(tail, ring[ei:], len(open_new), rem_frac, rem_old + max(0, int(max_extra_wps)), closed, _closed_tail_valid)
