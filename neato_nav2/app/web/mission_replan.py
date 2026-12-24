# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Live-map obstacle queries, zone replanning, preview segment updates, and mid-edge splicing."""

from collections import deque
import math
import os
import threading

import numpy as np
from PIL import Image

from coverage_planner import plan_coverage
from grid_ops import area_cells_for_m2, cells_for_m
from live_replan import (
    filter_uncleaned_edge_arcs,
    filter_uncleaned_furniture_loops,
    filter_uncleaned_stripes,
)
from web.config import KEEPOUT_PGM, LIVE_ENV_PGM, MAP_DISPLAY_PGM, MAP_PGM

_EDGE_PHS = ("edge", "edge_rev", "edge_reengage", "transit")
_UNREACHABLE_MARKERS = (
    "found no path", "no recovery path", "no bypass path",
    "no path", "unable to recover", "occupied on live map", "localization drift",
)
_DIFF_CACHE_LOCK = threading.Lock()
_DIFF_CACHE = {}


def _bfs_cluster(mask: np.ndarray, vis: np.ndarray, r0: int, c0: int, rad: int) -> list:
    h, w = mask.shape
    comp, q = [], deque([(r0, c0)])
    vis[r0, c0] = True
    while q:
        cr, cc = q.popleft()
        comp.append((cr, cc))
        for nr in range(max(0, cr - rad), min(h, cr + rad + 1)):
            for nc in range(max(0, cc - rad), min(w, cc + rad + 1)):
                if mask[nr, nc] and not vis[nr, nc]:
                    vis[nr, nc] = True
                    q.append((nr, nc))
    return comp


def _filter_added_clusters(mask: np.ndarray, min_cells: int = 6, rad: int = 2) -> np.ndarray:
    """Drop isolated <min_cells speckles using neighborhood BFS, matching live_env_store."""
    if not np.any(mask):
        return mask
    out, vis = np.zeros(mask.shape, dtype=bool), np.zeros(mask.shape, dtype=bool)
    ys, xs = np.nonzero(mask)
    for r0, c0 in zip(ys.tolist(), xs.tolist()):
        if not vis[r0, c0]:
            comp = _bfs_cluster(mask, vis, r0, c0, rad)
            if len(comp) >= min_cells:
                for rr, cc in comp:
                    out[rr, cc] = True
    return out


def _wrap_diff(a: float, b: float) -> float:
    return math.atan2(math.sin(a - b), math.cos(a - b))


def _seg_yaw(a: dict, b: dict) -> float:
    return math.atan2(float(b["y"]) - float(a["y"]), float(b["x"]) - float(a["x"]))


def _load_live_diff(mode: str = "added", res: float = 0.05):
    if not os.path.exists(LIVE_ENV_PGM) or not os.path.exists(MAP_PGM):
        return None
    try:
        key = (mode, round(float(res), 4), os.path.getmtime(MAP_PGM), os.path.getmtime(LIVE_ENV_PGM))
    except OSError:
        return None
    with _DIFF_CACHE_LOCK:
        if key in _DIFF_CACHE:
            return _DIFF_CACHE[key]
    with open(MAP_PGM, "rb") as bfp:
        with Image.open(bfp) as bim:
            base_arr = np.array(bim.convert("L"))
    with open(LIVE_ENV_PGM, "rb") as lfp:
        with Image.open(lfp) as lim:
            live_arr = np.array(lim.convert("L"))
    if base_arr.shape != live_arr.shape:
        diff = None
    else:
        raw = ((base_arr >= 230) & (live_arr < 100)) if mode == "added" else (((base_arr < 230) & (live_arr >= 230)) | (live_arr == 255))
        # Preserve validated 1-cell bumper hits and close-range legs emitted by live_env_store.
        diff = raw if np.any(raw) else None
    with _DIFF_CACHE_LOCK:
        if len(_DIFF_CACHE) > 8:
            _DIFF_CACHE.clear()
        _DIFF_CACHE[key] = diff
    return diff


def _count_disk_hits(mask: np.ndarray, row: int, col: int, rad: int, limit: int = 1) -> int:
    h, w = mask.shape
    rad2 = rad * rad
    cnt = 0
    for dr in range(-rad, rad + 1):
        rr = row + dr
        if rr < 0 or rr >= h:
            continue
        for dc in range(-rad, rad + 1):
            cc = col + dc
            if dr * dr + dc * dc <= rad2 and 0 <= cc < w and mask[rr, cc]:
                cnt += 1
                if cnt >= limit:
                    return cnt
    return cnt


def _pick_splice_start(open_new: list, anchor: tuple) -> int:
    drive_idxs = [k for k, w in enumerate(open_new) if w.get("action", "drive") == "drive"]
    edge_drive = [k for k in drive_idxs if open_new[k].get("phase") == "edge"]
    dist_fn = lambda k: math.hypot(open_new[k]["x"] - anchor[0], open_new[k]["y"] - anchor[1])
    if edge_drive:
        best_e = min(edge_drive, key=dist_fn)
        if dist_fn(best_e) <= 0.35:
            return best_e
    return min(drive_idxs or list(range(len(open_new))), key=dist_fn)


def _polyline_len(pts: list) -> float:
    return sum(math.hypot(pts[k]["x"] - pts[k - 1]["x"], pts[k]["y"] - pts[k - 1]["y"]) for k in range(1, len(pts)))


def _slice_splice_tail(cyc: list, open_new: list, rem_frac: float, closed: bool, ring_end_xy: tuple):
    if rem_frac > 0.85 or len(cyc) <= 2:
        return list(cyc)
    if closed:
        end_k = min(range(0, max(1, len(open_new))), key=lambda k: math.hypot(cyc[k]["x"] - ring_end_xy[0], cyc[k]["y"] - ring_end_xy[1]))
        if end_k == 0 or math.hypot(cyc[end_k]["x"] - ring_end_xy[0], cyc[end_k]["y"] - ring_end_xy[1]) > 0.60:
            return None
        return list(cyc[: end_k + 1])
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
    rem_xy = [(float(w["x"]), float(w["y"])) for w in ring_rem if w.get("action", "drive") == "drive"]
    tail_xy = [(float(w["x"]), float(w["y"])) for w in tail if w.get("action", "drive") == "drive"]
    if len(rem_xy) < 4 or not tail_xy:
        return True
    return _axis_extent_preserved(rem_xy, tail_xy, 0, max_shrink_m) and _axis_extent_preserved(rem_xy, tail_xy, 1, max_shrink_m)


def _closed_tail_valid(tail: list, ring_rem: list, open_len: int, rem_frac: float, max_tail: int) -> bool:
    rem_old = max(1, len(ring_rem))
    if len(tail) > min(max_tail, max(rem_old + 8, int(rem_old * 1.6) + 4)):
        return False
    tail_frac = len(tail) / max(1, open_len)
    if rem_frac <= 0.65 and tail_frac > min(0.92, rem_frac + 0.35):
        return False
    if not _tail_preserves_remaining_extent(tail, ring_rem):
        return False
    if rem_frac > 0.85:
        return True
    d_old, d_new = _polyline_len(ring_rem), _polyline_len(tail)
    if d_old < 0.35:
        return d_new <= 1.20
    return d_new <= max(d_old * 1.8 + 1.0, d_old + 2.5)


def _ring_override_segments(ring_override: list, zid: str) -> list:
    if not ring_override:
        return []
    out = []
    px, py = float(ring_override[0]["x"]), float(ring_override[0]["y"])
    for wi in range(1, len(ring_override)):
        wpt = ring_override[wi]
        nx, ny = float(wpt["x"]), float(wpt["y"])
        if math.hypot(nx - px, ny - py) > 0.01:
            out.append([[round(px, 3), round(py, 3)], [round(nx, 3), round(ny, 3)], str(wpt.get("phase") or "edge"), zid, wi])
            px, py = nx, ny
    return out


def _segments_from_wps(seqs: list, default_phase: str, zid: str) -> list:
    out, seq = [], 0
    for wps in seqs:
        if not wps:
            continue
        px, py = float(wps[0]["x"]), float(wps[0]["y"])
        for wi in range(1, len(wps)):
            wpt = wps[wi]
            if wpt.get("action") == "rotate":
                continue
            nx, ny = float(wpt["x"]), float(wpt["y"])
            if math.hypot(nx - px, ny - py) > 0.01:
                ph = str(wpt.get("phase") or default_phase)
                out.append([[round(px, 3), round(py, 3)], [round(nx, 3), round(ny, 3)], ph, zid, seq + wi])
                px, py = nx, ny
        seq += len(wps)
    return out


class MissionReplanMixin:
    """Live-map obstacle checks, greedy replanning, and preview segment splicing."""

    def _recompute_total_steps(
        self, step_done: int, zone_plans: list, z_idx: int,
        rem_edge: int = 0, floops: list = None, stripes: list = None,
    ) -> int:
        fl_cnt = sum(len(fl_i) for fl_i in (floops or []))
        st_cnt = len(stripes or [])
        later_cnt = sum(
            len(z2.get("stripe_waypoints", []))
            + sum(len(fl2) for fl2 in (z2.get("furniture_edge_waypoints") or []))
            + len(z2.get("edge_waypoints") or [])
            for z2 in zone_plans[z_idx + 1 :]
        )
        return max(1, step_done + rem_edge + fl_cnt + st_cnt + later_cnt)

    def _collect_replan_floops(self, new_zp: dict, tracker, c_xy: tuple, cleaned_thresh: float = 0.70, filter_floops_fn=None) -> list:
        if getattr(self, "_active_skip_furniture_loops", False):
            return []
        edge_arcs = filter_uncleaned_edge_arcs(new_zp.get("edge_waypoints") or [], tracker, c_xy)
        floops = edge_arcs + filter_uncleaned_furniture_loops(new_zp.get("furniture_edge_waypoints") or [], tracker, c_xy, cleaned_thresh=cleaned_thresh)
        return filter_floops_fn(floops) if (filter_floops_fn is not None and floops) else floops

    def _maybe_replan_furniture_live(
        self, zid: str, zname: str, cur_env_ver: int, planned_env_ver: int,
        c_xy: tuple, tracker, zone_plans: list, z_idx: int, step_done: int,
    ):
        new_zp = self._replan_single_zone(zid, c_xy)
        if not new_zp:
            return None, None, cur_env_ver
        new_floops = self._collect_replan_floops(new_zp, tracker, c_xy, cleaned_thresh=0.70)
        new_stripes = new_zp.get("stripe_waypoints") or []
        kept_edge_segs = [s for s in (new_zp.get("_segments") or []) if not self._is_non_edge_seg(s)]
        new_zp["_segments"] = kept_edge_segs + _segments_from_wps(new_floops, "furniture", zid) + _segments_from_wps([new_stripes], "stripe", zid)
        new_zp["_planned_env_ver"] = int(cur_env_ver)
        self._update_zone_preview_and_total(zone_plans, z_idx, new_zp)
        with self.lock:
            self.wp_total = self._recompute_total_steps(step_done, zone_plans, z_idx, floops=new_floops, stripes=new_stripes)
        self.mgr.get_logger().info(f"[LIVE_REMAP_REPLAN] Mid-furniture greedy replan for {zname} (env_v={cur_env_ver}, prev_v={planned_env_ver}, floops={len(new_floops)}, stripes={len(new_stripes)})")
        return new_floops, new_stripes, cur_env_ver

    def _maybe_replan_stripes_live(
        self, zid: str, zname: str, cur_env_ver: int, planned_env_ver: int,
        c_xy: tuple, tracker, zone_plans: list, z_idx: int, step_done: int,
        filter_floops_fn=None, reject_fn=None,
    ):
        new_zp = self._replan_single_zone(zid, c_xy)
        if not new_zp:
            return None, [], cur_env_ver
        rem_stripes = filter_uncleaned_stripes(new_zp.get("stripe_waypoints") or [], tracker, c_xy)
        new_floops = self._collect_replan_floops(new_zp, tracker, c_xy, cleaned_thresh=0.55, filter_floops_fn=filter_floops_fn)
        if reject_fn is not None and reject_fn(rem_stripes, new_floops):
            return None, [], cur_env_ver
        kept_edge_segs = [s for s in (new_zp.get("_segments") or []) if not self._is_non_edge_seg(s)]
        new_zp["_segments"] = kept_edge_segs + _segments_from_wps(new_floops, "furniture", zid) + _segments_from_wps([rem_stripes], "stripe", zid)
        new_zp["_planned_env_ver"] = int(cur_env_ver)
        self._update_zone_preview_and_total(zone_plans, z_idx, new_zp)
        with self.lock:
            self.wp_total = self._recompute_total_steps(step_done, zone_plans, z_idx, floops=new_floops, stripes=rem_stripes)
        self.mgr.get_logger().info(f"[LIVE_REMAP_REPLAN] Mid-sweep greedy replan for {zname} (env_v={cur_env_ver}, prev_v={planned_env_ver}, rem_stripes={len(rem_stripes)}, new_floops={len(new_floops)})")
        return rem_stripes, new_floops, cur_env_ver

    def _filter_replan_zone_segs(self, plan: dict, zid: str) -> list:
        segs = [s for s in (plan.get("segments") or []) if self._is_zone_seg(s, zid)]
        if getattr(self, "_active_skip_furniture_loops", False):
            return [s for s in segs if not (len(s) >= 3 and "furniture" in str(s[2]))]
        return segs

    def _replan_single_zone(self, zid: str, cur_xy: tuple):
        try:
            all_z = self.mgr.zones_mgr.get_all().get("cleaning_zones") or []
            target = [z for z in all_z if z.get("id") == zid]
            if not target:
                return None
            lane_sp = float(getattr(self, "_active_lane_spacing_m", 0.25))
            plan = plan_coverage(target, self.mgr.meta, map_pgm=MAP_PGM, keepout_pgm=KEEPOUT_PGM, lane_spacing_m=lane_sp, start_xy=(float(cur_xy[0]), float(cur_xy[1])), display_pgm=MAP_DISPLAY_PGM, live_env_pgm=LIVE_ENV_PGM, all_zones=all_z)
            zps = plan.get("zone_plans") or []
            if not zps:
                return None
            if getattr(self, "_active_skip_furniture_loops", False):
                zps[0]["furniture_edge_waypoints"] = []
            zps[0]["_segments"] = self._filter_replan_zone_segs(plan, zid)
            return zps[0]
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
        insert_at = next((i for i, s in enumerate(old_segs) if self._is_zone_seg(s, zid)), len(old_segs))
        before = [s for s in old_segs[:insert_at] if not self._is_zone_seg(s, zid)]
        after = [s for s in old_segs[insert_at:] if not self._is_zone_seg(s, zid)]
        return before + z_segs + after

    def _kept_edge_segs(self, old_segs: list, zid: str) -> list:
        return [s for s in old_segs if self._is_zone_seg(s, zid) and s[2] in _EDGE_PHS]

    def _merge_zone_segments(self, old_segs: list, new_segs: list, zid: str, ring_override):
        rest = [s for s in new_segs if self._is_non_edge_seg(s)]
        if ring_override is not None:
            z_segs = _ring_override_segments(ring_override, zid) + rest
        else:
            z_segs = (self._kept_edge_segs(old_segs, zid) + rest) if self.active_phase in ("furniture", "stripe", "done") else new_segs
        return self._replace_zone_segs(old_segs, z_segs, zid) if (z_segs or new_segs) else old_segs

    def _update_zone_preview_and_total(self, zone_plans: list, z_idx: int, new_zp: dict, ring_override: list = None):
        if ring_override is not None:
            new_zp["edge_waypoints"] = list(ring_override)
        zone_plans[z_idx] = new_zp
        lp = self.mgr.last_preview
        if not isinstance(lp, dict):
            return
        if isinstance(lp.get("zone_plans"), list) and len(lp["zone_plans"]) == len(zone_plans):
            lp["zone_plans"][z_idx] = new_zp
        zid = new_zp.get("zone_id")
        if zid and isinstance(lp.get("segments"), list):
            lp["segments"] = self._merge_zone_segments(lp["segments"], list(new_zp.get("_segments") or []), zid, ring_override)

    @staticmethod
    def _advance_after_skipped_corner(ring: list, target_idx: int) -> int:
        nxt = target_idx + 1
        if target_idx < len(ring) and ring[target_idx].get("corner") in ("inside", "outside"):
            while nxt < len(ring) and (ring[nxt].get("action") in ("reverse", "rotate") or ring[nxt].get("phase") == "edge_reengage"):
                nxt += 1
        return nxt

    @staticmethod
    def _is_reengage_drive(wp: dict) -> bool:
        return wp.get("phase") == "edge_reengage" and wp.get("action", "drive") == "drive"

    @staticmethod
    def _merge_reengage_goal(ring: list, idx: int) -> tuple:
        if not MissionReplanMixin._is_reengage_drive(ring[idx]):
            return idx, None
        j = idx
        while j < len(ring) and MissionReplanMixin._is_reengage_drive(ring[j]):
            j += 1
        end_ok = j < len(ring) and ring[j].get("phase") == "edge" and ring[j].get("action", "drive") == "drive"
        target_idx = j if end_ok else (j - 1)
        return target_idx, ([(float(w["x"]), float(w["y"])) for w in ring[idx:target_idx]] or None)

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
    def _chain_step_ok(wps: list, j: int, start_ph: str, cur_yaw, max_rad: float, blocked_fn) -> tuple:
        if j >= len(wps) or not MissionReplanMixin._is_chainable_drive(wps[j], start_ph, blocked_fn):
            return False, cur_yaw
        nxt, prev = wps[j], wps[j - 1]
        if math.hypot(float(nxt["x"]) - float(prev["x"]), float(nxt["y"]) - float(prev["y"])) < 0.02:
            return True, cur_yaw
        nyaw = _seg_yaw(prev, nxt)
        return (False, cur_yaw) if (cur_yaw is not None and abs(_wrap_diff(nyaw, cur_yaw)) > max_rad) else (True, nyaw)

    @staticmethod
    def _build_chain_via(wps: list, idx: int, target_idx: int) -> list:
        via = []
        for k in range(idx, target_idx):
            wk = wps[k]
            if wk.get("phase") == "edge_reengage":
                via.append((float(wk["x"]), float(wk["y"])))
                continue
            if k > idx and wk.get("mid_segment"):
                y_in = _seg_yaw(wps[k - 1], wk)
                y_out = _seg_yaw(wk, wps[k + 1])
                if abs(_wrap_diff(y_out, y_in)) <= math.radians(2.0):
                    continue
            via.append((float(wk["x"]), float(wk["y"])))
        return via

    @staticmethod
    def _is_corner_wp(wp: dict) -> bool:
        return wp.get("corner") in ("inside", "outside")

    @staticmethod
    def _can_extend_chain(wps: list, idx: int, t_idx: int, max_pts: int, total_len: float) -> bool:
        return (not MissionReplanMixin._is_corner_wp(wps[t_idx])) and (t_idx - idx) < max_pts and total_len < 6.0

    @staticmethod
    def _chain_straight_drive_run(wps: list, idx: int, blocked_fn=None, max_angle_deg: float = 12.0, max_pts: int = 14) -> tuple:
        """Chain consecutive collinear/near-straight (<=12 deg) drive waypoints without mid-wall stops."""
        if idx >= len(wps) or wps[idx].get("action", "drive") != "drive":
            return idx, None, False
        start_ph, max_rad, t_idx, cur_yaw, total_len = MissionReplanMixin._wp_phase(wps[idx]), math.radians(float(max_angle_deg)), idx, None, 0.0
        while MissionReplanMixin._can_extend_chain(wps, idx, t_idx, max_pts, total_len):
            ok, nyaw = MissionReplanMixin._chain_step_ok(wps, t_idx + 1, start_ph, cur_yaw, max_rad, blocked_fn)
            if not ok:
                break
            total_len += math.hypot(float(wps[t_idx + 1]["x"]) - float(wps[t_idx]["x"]), float(wps[t_idx + 1]["y"]) - float(wps[t_idx]["y"]))
            cur_yaw, t_idx = nyaw, t_idx + 1
        via = None if t_idx == idx else (MissionReplanMixin._build_chain_via(wps, idx, t_idx) or None)
        return t_idx, via, MissionReplanMixin._is_corner_wp(wps[t_idx])

    def _wp_hits_diff(self, wps: list, mode: str, rad_m: float, min_hits: int) -> bool:
        try:
            res = float(self.mgr.meta["resolution"])
            diff = _load_live_diff(mode, res=res)
            if diff is None:
                return False
            h = diff.shape[0]
            ox, oy = float(self.mgr.meta["origin"][0]), float(self.mgr.meta["origin"][1])
            rad = max(2, int(round(rad_m / max(1e-6, res))))
            for wp in wps:
                col = int(round((float(wp["x"]) - ox) / res))
                row = (h - 1) - int(round((float(wp["y"]) - oy) / res))
                if _count_disk_hits(diff, row, col, rad, limit=min_hits) >= min_hits:
                    return True
        except Exception:
            pass
        return False

    def _waypoint_blocked_by_live_env(self, wp: dict, clearance_m: float = 0.18) -> bool:
        return bool(wp) and self._wp_hits_diff([wp], "added", float(clearance_m), 1)

    def _first_blocked_wp(self, wps: list, clearance_m: float = 0.18):
        for wp in (wps or []):
            if wp.get("action", "drive") == "drive" and self._wp_hits_diff([wp], "added", float(clearance_m), 1):
                return wp
        return None

    def _should_retry_edge_waypoint_via_live_map(self, target_wp: dict, nav_status: str, driver_last_error: str) -> bool:
        if not target_wp or nav_status in ("done:4", "cancelled", "fault", "brush_snag"):
            return False
        if self._edge_waypoints_blocked_by_live_env([target_wp]) or self._waypoint_blocked_by_live_env(target_wp, clearance_m=0.15):
            return False
        err_l = str(driver_last_error or "").lower()
        return not any(m in err_l for m in _UNREACHABLE_MARKERS)

    def _edge_waypoints_blocked_by_live_env(self, wps: list) -> bool:
        return bool(wps) and self._wp_hits_diff(wps, "added", 0.10, 1)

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
    def _rotate_splice_candidate(new_edge: list, closed: bool, anchor: tuple):
        open_new = list(new_edge[:-1] if (closed and len(new_edge) > 2) else new_edge)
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
        max_tail = rem_old + max(0, int(max_extra_wps))
        if MissionReplanMixin._tail_too_short(tail, rem_old):
            return []
        return (tail if _closed_tail_valid(tail, ring[ei:], len(open_new), rem_frac, max_tail) else []) if closed else tail[:max_tail]
