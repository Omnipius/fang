# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Waypoint achievability checks and forward lookahead using live obstacles, LIDAR scans, and reachability."""

from collections import OrderedDict
import math
import os
import threading

import numpy as np
from PIL import Image

from chassis_geom import chassis_half_w_m
from grid_ops import dilate_8, disk_erosion
from planner.grid_routing import _keep_reachable_component, _nearest_true_rc
from web.mission_phases_helpers import (
    _cand_step_inc, _cand_terminal_res, count_step_once, scaled_wp_clr, step_enter_cand,
)
from web.paths import active_paths as _ap
from web.transit_replan import _runner_kin

_CACHE_LOCK = threading.Lock()
_BASE_CACHE = OrderedDict()
_LIVE_CACHE = OrderedDict()
_REACH_CACHE = OrderedDict()
_REACH_CACHE_MAX = 8
_SCAN_HIT_MAX_DIST_M = 0.14
_DEFAULT_MIN_SCAN_HITS = 2
_MAX_SNAP_M = 0.25


def _lru_get(cache: OrderedDict, key):
    with _CACHE_LOCK:
        val = cache.get(key)
        if val is not None:
            cache.move_to_end(key)
        return val


def _lru_put(cache: OrderedDict, key, val, limit: int = 4):
    with _CACHE_LOCK:
        cache[key] = val
        while len(cache) > limit:
            cache.popitem(last=False)
    return val


def _file_sig(path: str):
    if not path or not os.path.exists(path):
        return None
    try:
        st = os.stat(path)
        return (path, st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _read_gray_arr(path: str) -> np.ndarray:
    with open(path, "rb") as fp, Image.open(fp) as im:
        return np.array(im.convert("L"))


def _load_base_map(map_pgm: str):
    sig = _file_sig(map_pgm)
    if sig is None:
        return None, None, None
    hit = _lru_get(_BASE_CACHE, sig)
    if hit is not None:
        return hit[0], hit[1], sig
    try:
        arr = _read_gray_arr(map_pgm)
    except OSError:
        return None, None, None
    wall_dil = dilate_8(arr < 100, steps=1)
    _lru_put(_BASE_CACHE, sig, (arr, wall_dil), limit=4)
    return arr, wall_dil, sig


def _match_shape(arr, expected_shape: tuple):
    return arr if arr.shape == expected_shape else None


def _read_live_cached(live_pgm: str, sig):
    try:
        arr = _read_gray_arr(live_pgm)
    except OSError:
        return None
    return _lru_put(_LIVE_CACHE, sig, arr, limit=4)


def _load_live_arr(live_pgm: str, expected_shape: tuple):
    sig = _file_sig(live_pgm)
    if sig is None:
        return None, None
    arr = _lru_get(_LIVE_CACHE, sig)
    if arr is None:
        arr = _read_live_cached(live_pgm, sig)
    return (_match_shape(arr, expected_shape), sig) if arr is not None else (None, None)


def _origin_valid(origin) -> bool:
    return isinstance(origin, (list, tuple)) and len(origin) >= 2


def _parse_meta_tuple(meta: dict):
    res = float(meta.get("resolution", 0.0))
    origin = meta.get("origin") or [0.0, 0.0]
    if res <= 0.0 or not math.isfinite(res):
        return None
    return (res, float(origin[0]), float(origin[1])) if _origin_valid(origin) else None


def _valid_meta(runner):
    meta = getattr(getattr(runner, "mgr", None), "meta", None)
    if not isinstance(meta, dict):
        return None
    try:
        return _parse_meta_tuple(meta)
    except (TypeError, ValueError):
        return None


def _finite_xy(pt):
    wx, wy = float(pt[0]), float(pt[1])
    return (wx, wy) if (math.isfinite(wx) and math.isfinite(wy)) else None


def _parse_xy_pair(pt):
    if not isinstance(pt, (list, tuple)) or len(pt) < 2:
        return None
    try:
        return _finite_xy(pt)
    except (TypeError, ValueError):
        return None


def _scan_from_live(live: dict):
    if live.get("stale"):
        return []
    return (live.get("scan") or []) if "scan" in live else None


def _extract_raw_scan(runner):
    mgr = getattr(runner, "mgr", None)
    fn = getattr(mgr, "get_live_state", None)
    live = fn() if callable(fn) else None
    found = _scan_from_live(live) if isinstance(live, dict) else None
    return found if found is not None else (getattr(mgr, "latest_scan", None) or [])


def _live_scan_pts(runner) -> list:
    raw = _extract_raw_scan(runner)
    if not isinstance(raw, (list, tuple)):
        return []
    parsed = (_parse_xy_pair(pt) for pt in raw)
    return [p for p in parsed if p is not None]


def _world_to_rc(wx: float, wy: float, res: float, ox: float, oy: float, h: int) -> tuple:
    col = int(round((wx - ox) / res))
    row = (h - 1) - int(round((wy - oy) / res))
    return row, col


def _in_bounds(r: int, c: int, h: int, w: int) -> bool:
    return 0 <= r < h and 0 <= c < w


def _is_novel_pt(pt: tuple, wall_dil: np.ndarray, meta_t: tuple) -> bool:
    h, w = wall_dil.shape
    r, c = _world_to_rc(pt[0], pt[1], meta_t[0], meta_t[1], meta_t[2], h)
    return _in_bounds(r, c, h, w) and not bool(wall_dil[r, c])


def _filter_novel_scan_pts(scan_pts: list, wall_dil, meta_t) -> list:
    if wall_dil is None or meta_t is None:
        return list(scan_pts)
    return [pt for pt in scan_pts if _is_novel_pt(pt, wall_dil, meta_t)]


def _box_sum_5x5(cnt: np.ndarray) -> np.ndarray:
    h, w = cnt.shape
    pad = np.pad(cnt, 2, mode="constant", constant_values=0)
    total = np.zeros((h, w), dtype=np.int32)
    for dr in range(5):
        total += sum(pad[dr : dr + h, dc : dc + w] for dc in range(5))
    return total


def _build_scan_occ_mask(novel_pts: list, shape: tuple, meta_t: tuple, min_hits: int) -> np.ndarray:
    h, w = shape
    cnt = np.zeros((h, w), dtype=np.int32)
    for wx, wy in novel_pts:
        r, c = _world_to_rc(wx, wy, meta_t[0], meta_t[1], meta_t[2], h)
        if _in_bounds(r, c, h, w):
            cnt[r, c] += 1
    if not np.any(cnt):
        return np.zeros((h, w), dtype=bool)
    return (cnt > 0) & (_box_sum_5x5(cnt) >= max(1, int(min_hits)))


def _live_diff_masks(base_arr: np.ndarray, live_arr):
    if live_arr is None:
        empty = np.zeros(base_arr.shape, dtype=bool)
        return empty, empty
    live_added = (base_arr >= 100) & (live_arr < 100)
    live_cleared = ((base_arr < 230) & (live_arr >= 230)) | (live_arr == 255)
    return live_added, live_cleared


def _snap_pose_rc(nav_mask: np.ndarray, pose_xy: tuple, meta_t: tuple):
    res, ox, oy = meta_t
    rc = _world_to_rc(float(pose_xy[0]), float(pose_xy[1]), res, ox, oy, nav_mask.shape[0])
    snap = _nearest_true_rc(nav_mask, rc)
    if snap is None or math.hypot(snap[0] - rc[0], snap[1] - rc[1]) * res > _MAX_SNAP_M:
        return None
    return snap


def _compute_reach_mask(base_arr, live_added, live_cleared, scan_occ, meta_t, pose_xy, erode_m: float, base_sig, live_sig):
    free = ((base_arr >= 230) | live_cleared) & (~live_added) & (~scan_occ)
    nav_mask = disk_erosion(free, erode_m / meta_t[0])
    snap_rc = _snap_pose_rc(nav_mask, pose_xy, meta_t)
    if snap_rc is None:
        return None
    digest = np.argwhere(scan_occ).tobytes() if np.any(scan_occ) else b""
    key = (base_sig, live_sig, snap_rc, round(erode_m, 3), digest)
    hit = _lru_get(_REACH_CACHE, key)
    if hit is not None:
        return hit
    reach = _keep_reachable_component(nav_mask, snap_rc)
    return _lru_put(_REACH_CACHE, key, reach, limit=_REACH_CACHE_MAX)


def _safe_paths() -> dict:
    try:
        ap = _ap()
        return ap if isinstance(ap, dict) else {}
    except Exception:
        return {}


def _reach_if_barrier(runner, base_arr, live_added, live_cleared, scan_occ, meta_t, pose_xy, base_sig, live_sig):
    if pose_xy is None or not (np.any(live_added) or np.any(scan_occ)):
        return None
    erode_m = max(0.08, min(0.14, chassis_half_w_m(_runner_kin(runner)) - 0.028))
    return _compute_reach_mask(base_arr, live_added, live_cleared, scan_occ, meta_t, pose_xy, erode_m, base_sig, live_sig)


def _get_reach_ctx(runner, pose_xy, scan_pts: list, min_scan_hits: int):
    meta_t = _valid_meta(runner)
    ap = _safe_paths()
    base_arr, wall_dil, base_sig = _load_base_map(ap.get("map_pgm", ""))
    if base_arr is None or meta_t is None:
        return list(scan_pts), None, meta_t
    novel_pts = _filter_novel_scan_pts(scan_pts, wall_dil, meta_t)
    live_arr, live_sig = _load_live_arr(ap.get("live_env_pgm", ""), base_arr.shape)
    live_added, live_cleared = _live_diff_masks(base_arr, live_arr)
    scan_occ = _build_scan_occ_mask(novel_pts, base_arr.shape, meta_t, min_scan_hits)
    reach = _reach_if_barrier(runner, base_arr, live_added, live_cleared, scan_occ, meta_t, pose_xy, base_sig, live_sig)
    return novel_pts, reach, meta_t


def _hits_scan_proximity(novel_pts: list, wx: float, wy: float, scan_clr_m: float, min_hits: int) -> bool:
    if not novel_pts:
        return False
    r2 = float(scan_clr_m) * float(scan_clr_m)
    hits = sum(1 for px, py in novel_pts if (px - wx) ** 2 + (py - wy) ** 2 <= r2)
    return hits >= min_hits


def _cell_or_4nbr_true(mask: np.ndarray, r: int, c: int) -> bool:
    h, w = mask.shape
    return any(_in_bounds(rr, cc, h, w) and bool(mask[rr, cc]) for rr, cc in ((r, c), (r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)))


def _wp_live_blocked(runner, wp: dict, clearance_m: float) -> bool:
    fn = getattr(runner, "_waypoint_blocked_by_live_env", None)
    return bool(callable(fn) and fn(wp, clearance_m=clearance_m))


def _pose_xy_from_arg(pose_xy):
    parsed = _parse_xy_pair(pose_xy)
    return parsed if parsed is not None else None


class AchievabilityChecker:
    """Evaluates whether waypoints are clear of live obstacles, live LIDAR scans, and sealed barriers."""

    def __init__(self, runner, pose_xy, clearance_m: float, scan_clr_m: float = _SCAN_HIT_MAX_DIST_M, min_scan_hits: int = _DEFAULT_MIN_SCAN_HITS):
        self.runner = runner
        self.clearance_m = float(clearance_m)
        self.scan_clr_m = float(scan_clr_m)
        self.min_scan_hits = max(1, int(min_scan_hits))
        self.novel_scan_pts, self.reach_mask, self.meta_t = _get_reach_ctx(
            runner, _pose_xy_from_arg(pose_xy), _live_scan_pts(runner), self.min_scan_hits
        )

    def _reachable(self, wx: float, wy: float) -> bool:
        if self.reach_mask is None or self.meta_t is None:
            return True
        r, c = _world_to_rc(wx, wy, self.meta_t[0], self.meta_t[1], self.meta_t[2], self.reach_mask.shape[0])
        if not _in_bounds(r, c, self.reach_mask.shape[0], self.reach_mask.shape[1]):
            return True
        return _cell_or_4nbr_true(self.reach_mask, r, c)

    def _wp_xy_achievable(self, wp: dict) -> bool:
        if "x" not in wp or "y" not in wp:
            return True
        wx, wy = float(wp["x"]), float(wp["y"])
        return (not _hits_scan_proximity(self.novel_scan_pts, wx, wy, self.scan_clr_m, self.min_scan_hits)) and self._reachable(wx, wy)

    def is_achievable(self, wp: dict) -> bool:
        if not wp or _wp_live_blocked(self.runner, wp, self.clearance_m):
            return False
        return self._wp_xy_achievable(wp)

    def is_blocked(self, wp: dict) -> bool:
        return not self.is_achievable(wp)


def _skip_trailing_non_drive(wps: list, idx: int) -> int:
    nxt = idx + 1
    while nxt < len(wps) and wps[nxt].get("action", "drive") in ("reverse", "rotate"):
        nxt += 1
    return nxt


def _next_drive_index(wps: list, start_idx: int):
    j = start_idx
    while j < len(wps):
        if wps[j].get("action", "drive") == "drive":
            return j
        j += 1
    return None


def _rotate_step_idx(wps: list, i: int, start_idx: int, is_achievable_fn):
    j = _next_drive_index(wps, i + 1)
    if j is None:
        return (i, True) if i == start_idx else (i + 1, False)
    return (i, True) if is_achievable_fn(wps[j]) else (i + 1, False)


def _non_drive_step_idx(wps: list, i: int, start_idx: int, act: str, is_achievable_fn):
    if act == "reverse": return (i, True) if i == start_idx else (i + 1, False)
    return _rotate_step_idx(wps, i, start_idx, is_achievable_fn) if act == "rotate" else (i + 1, False)


def _step_scan_idx(wps: list, i: int, start_idx: int, is_achievable_fn):
    act = wps[i].get("action", "drive")
    if act != "drive": return _non_drive_step_idx(wps, i, start_idx, act, is_achievable_fn)
    return (i, True) if is_achievable_fn(wps[i]) else (_skip_trailing_non_drive(wps, i), False)


def find_next_achievable_wp_idx(wps: list, start_idx: int, is_achievable_fn) -> int:
    """Scan forward from start_idx skipping unachievable drives and orphan rotations until an achievable wp is found."""
    i = max(0, int(start_idx))
    while i < len(wps):
        nxt, found = _step_scan_idx(wps, i, start_idx, is_achievable_fn)
        if found:
            return nxt
        i = nxt
    return len(wps)


def _edge_clrs(runner) -> tuple:
    return scaled_wp_clr(runner, -0.028, 0.06, 0.14), scaled_wp_clr(runner, -0.048, 0.07, 0.12)


def _furn_clrs(runner) -> tuple:
    return scaled_wp_clr(runner, -0.018, 0.07, 0.15), scaled_wp_clr(runner, -0.048, 0.07, 0.12)


def _stripe_clrs(runner) -> tuple:
    return scaled_wp_clr(runner, 0.012, 0.09, 0.18), scaled_wp_clr(runner, -0.018, 0.10, 0.15)


def achievable_chain_blocked_fn(runner, c_pose, clearance_m: float, scan_clr_m: float):
    """Return a blocked_fn callback checking live obstacles, live LIDAR scans, and reachability."""
    checker = AchievabilityChecker(runner, c_pose, clearance_m=clearance_m, scan_clr_m=scan_clr_m)
    return checker.is_blocked


def _log_skip(runner, phase: str, zname: str, i0: int, i1: int, wps: list) -> None:
    tgt = f"({wps[i1]['x']:.2f},{wps[i1]['y']:.2f})" if i1 < len(wps) else "end"
    runner.mgr.get_logger().info(f"[WP_ACHIEVABILITY] Skipping unachievable {zname} {phase} wps {i0}..{i1 - 1} -> {tgt}")


def _pose_from_live(live):
    st = (live.get("status") if isinstance(live, dict) else None) or {}
    return st.get("amcl") or st.get("odom")


def _runner_pose_xy(runner, fallback_wp=None):
    fn = getattr(getattr(runner, "mgr", None), "get_live_state", None)
    pose = _pose_from_live(fn() if callable(fn) else {})
    if pose is not None:
        return _pose_xy_from_arg(pose)
    return (float(fallback_wp["x"]), float(fallback_wp["y"])) if (fallback_wp and "y" in fallback_wp) else None


def run_achievable_edge_step(runner, rs: dict, ectx: dict, ring: list, ei: int, cur: dict, did_rc: bool, c_pose, zname: str, floops: list, stripes: list, ok: bool):
    if not ok or ei >= len(ring):
        return ring, ei, floops, stripes, ok
    clr, s_clr = _edge_clrs(runner)
    checker = AchievabilityChecker(runner, c_pose, clearance_m=clr, scan_clr_m=s_clr)
    nxt_ei = find_next_achievable_wp_idx(ring, ei, checker.is_achievable)
    if nxt_ei > ei:
        ectx["consec_skips"] = int(ectx.get("consec_skips", 0)) + 1
        count_step_once(rs, (zname, "edge_skip", id(ring), ei, nxt_ei), nxt_ei - ei)
        did_rc = True
        _log_skip(runner, "edge", zname, ei, nxt_ei, ring)
    if nxt_ei >= len(ring):
        return ring, len(ring), floops, stripes, True
    runner._active_edge_skips = int(ectx.get("consec_skips", 0))
    st, target_idx, target_wp, ok = runner._step_edge_waypoint(rs, ring, nxt_ei, cur, did_rc, c_pose, zname)
    return runner._finish_edge_ring_step(rs, ectx, ring, nxt_ei, st, target_idx, target_wp, zname, floops, stripes, ok)


def run_achievable_furn_step(runner, rs: dict, fctx: dict, fl: list, w_idx: int, cur: dict, did_rc: bool, zname: str):
    c_pose = cur.get("amcl") or cur.get("odom") or [fl[w_idx]["x"], fl[w_idx]["y"], 0.0]
    clr, s_clr = _furn_clrs(runner)
    checker = AchievabilityChecker(runner, c_pose, clearance_m=clr, scan_clr_m=s_clr)
    nxt_idx = find_next_achievable_wp_idx(fl, w_idx, checker.is_achievable)
    if nxt_idx > w_idx:
        count_step_once(rs, (zname, "furn_skip", id(fl), w_idx, nxt_idx), nxt_idx - w_idx)
        did_rc = True
        _log_skip(runner, "furniture", zname, w_idx, nxt_idx, fl)
    if nxt_idx >= len(fl):
        return None, None, len(fl), True
    nxt_out, ok = runner._exec_furniture_wp(rs, fl, nxt_idx, fctx["f_base"], cur, did_rc, zname)
    return None, None, nxt_out, ok


def advance_stripe_to_achievable(runner, rs: dict, ctx: dict, stripes: list, cur: dict, did_rc: bool, zname: str) -> tuple:
    idx = ctx["idx"]
    c_pose = cur.get("amcl") or cur.get("odom") or [stripes[idx]["x"], stripes[idx]["y"], 0.0]
    clr, s_clr = _stripe_clrs(runner)
    checker = AchievabilityChecker(runner, c_pose, clearance_m=clr, scan_clr_m=s_clr)
    nxt_idx = find_next_achievable_wp_idx(stripes, idx, checker.is_achievable)
    if nxt_idx > idx:
        count_step_once(rs, (zname, "stripe_skip", id(stripes), idx, nxt_idx), nxt_idx - idx)
        ctx["rec_tries"], ctx["snag_tries"], ctx["idx"] = 0, 0, nxt_idx
        did_rc = True
        _log_skip(runner, "stripe", zname, idx, nxt_idx, stripes)
    return nxt_idx, did_rc


def next_achievable_quick_idx(runner, fl: list, wi: int, zname: str) -> int:
    c_pose = _runner_pose_xy(runner, fl[wi] if wi < len(fl) else None)
    clr, s_clr = _furn_clrs(runner)
    checker = AchievabilityChecker(runner, c_pose, clearance_m=clr, scan_clr_m=s_clr)
    nxt_wi = find_next_achievable_wp_idx(fl, wi, checker.is_achievable)
    if nxt_wi > wi:
        _log_skip(runner, "quick", zname, wi, nxt_wi, fl)
    return nxt_wi


def _cand_achievable(runner, wp: dict, pose_xy) -> bool:
    clr, s_clr = _stripe_clrs(runner)
    return AchievabilityChecker(runner, pose_xy, clearance_m=clr, scan_clr_m=s_clr).is_achievable(wp)


def _find_fallback_entry_cand(runner, wps: list, tried: set):
    pose_xy = _runner_pose_xy(runner)
    clr, s_clr = _stripe_clrs(runner)
    checker = AchievabilityChecker(runner, pose_xy, clearance_m=clr, scan_clr_m=s_clr)
    return next((k for k, w in enumerate(wps) if k not in tried and w.get("action", "drive") == "drive" and checker.is_achievable(w)), None)


def _try_one_entry_cand(runner, rs: dict, wps: list, cand: int, zname: str, label: str, max_tries: int, on_poll):
    if not _cand_achievable(runner, wps[cand], _runner_pose_xy(runner)):
        return None, None, 1
    st, ok = step_enter_cand(runner, rs, wps, cand, zname, label, max_tries, on_poll)
    return _cand_terminal_res(st, ok, cand), (st, ok), _cand_step_inc(st, ok)


def _fallback_entry_result(runner, rs: dict, wps: list, cands: list, zname: str, label: str, max_tries: int, on_poll):
    fb = _find_fallback_entry_cand(runner, wps, set(cands))
    if fb is None:
        runner.mgr.get_logger().warning(f"[WP_ACHIEVABILITY] No achievable {label} waypoint for {zname} — skipping")
        return (None, True)
    r, _, _ = _try_one_entry_cand(runner, rs, wps, fb, zname, label, max_tries, on_poll)
    return r if r is not None else (None, True)


def _entry_after_loop(runner, rs, wps, cands, zname, label, max_tries, on_poll, res, attempted: bool):
    if res is not None:
        return res
    return _fallback_entry_result(runner, rs, wps, cands, zname, label, max_tries, on_poll) if not attempted else (None, True)


def enter_first_achievable_candidate(runner, rs: dict, wps: list, cands: list, zname: str, label: str, max_tries: int, on_poll=None):
    i, res, attempted = 0, None, False
    while i < len(cands) and res is None:
        r, ran, inc = _try_one_entry_cand(runner, rs, wps, cands[i], zname, label, max_tries, on_poll)
        attempted, res, i = (attempted or ran is not None), r, i + inc
    return _entry_after_loop(runner, rs, wps, cands, zname, label, max_tries, on_poll, res, attempted)
