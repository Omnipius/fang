# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Zone-scoped live-env change checks and async background transit pre-replanning."""

import math
import threading
import time

from live_replan import ENV_SIG_UNAVAILABLE, zone_live_env_sig
from local_replan import _segs_from_wps, patch_edge_ring_local, patch_zone_plan_local
from local_stripe_replan import patch_stripes_local
from web.paths import active_paths as _ap

_SIG_CACHE_LOCK = threading.Lock()
_SIG_CACHE = {}


def _zone_sig_key(map_pgm: str, live_env_pgm: str, poly: list, meta: dict):
    import os
    ms, ls = os.stat(map_pgm), os.stat(live_env_pgm)
    pkey = tuple((round(float(p[0]), 3), round(float(p[1]), 3)) for p in poly)
    mkey = (float(meta.get("resolution", 0.0)), tuple(float(v) for v in (meta.get("origin") or (0.0, 0.0))[:2])) if isinstance(meta, dict) else ()
    return (map_pgm, live_env_pgm, ms.st_mtime_ns, ms.st_size, ls.st_mtime_ns, ls.st_size, pkey, mkey)


def _cache_lookup_sig(key):
    with _SIG_CACHE_LOCK:
        return _SIG_CACHE.get(key)


def _cache_store_sig(key, sig):
    if sig == ENV_SIG_UNAVAILABLE:
        return
    with _SIG_CACHE_LOCK:
        if len(_SIG_CACHE) >= 16:
            _SIG_CACHE.clear()
        _SIG_CACHE[key] = sig


def _cached_zone_sig(map_pgm: str, live_env_pgm: str, poly: list, meta: dict):
    try:
        key = _zone_sig_key(map_pgm, live_env_pgm, poly, meta)
    except OSError:
        return zone_live_env_sig(map_pgm, live_env_pgm, poly, meta)
    cached = _cache_lookup_sig(key)
    if cached is not None:
        return cached
    sig = zone_live_env_sig(map_pgm, live_env_pgm, poly, meta)
    _cache_store_sig(key, sig)
    return sig


def _sig_matches_prev(sig, prev_sig) -> bool:
    return sig != ENV_SIG_UNAVAILABLE and sig == prev_sig


def _zp_field(zp, key: str, default):
    return zp.get(key) if isinstance(zp, dict) else default


def zone_needs_live_replan(
    zp: dict, cur_env_ver: int, zone_env_ver: int, map_pgm: str, live_env_pgm: str, meta: dict
) -> tuple:
    """Return (needs_replan, sig). Skips replanning when live_env changed only outside this zone."""
    prev_sig = _zp_field(zp, "_planned_env_sig", None)
    if int(cur_env_ver) <= int(zone_env_ver):
        return False, prev_sig
    poly = _zp_field(zp, "polygon", None) or []
    sig = _cached_zone_sig(map_pgm, live_env_pgm, poly, meta)
    return (False, sig) if _sig_matches_prev(sig, prev_sig) else (True, sig)


def _runner_lane_spacing(runner) -> float:
    return float(getattr(runner, "_active_lane_spacing_m", 0.25))


def _runner_meta(runner):
    return getattr(runner.mgr, "meta", None)


def _is_non_furniture_seg(s) -> bool:
    return not (len(s) >= 3 and "furniture" in str(s[2]))


def _strip_furniture_loops_if_active(runner, patched: dict):
    if not getattr(runner, "_active_skip_furniture_loops", False):
        return
    patched["furniture_edge_waypoints"] = []
    patched["_segments"] = list(filter(_is_non_furniture_seg, patched.get("_segments") or []))


def _nonempty_dict(obj):
    return obj if (isinstance(obj, dict) and obj) else None


def _runner_kin(runner) -> dict:
    found = _nonempty_dict(getattr(runner, "kinematics", None)) or _nonempty_dict(getattr(getattr(runner, "_brush_guard", None), "kin", None))
    if found is not None:
        return found
    from kinematics_calibrator import load_kinematics
    return load_kinematics() or {}


def _runner_wall_clearance_m(kin: dict, runner=None) -> float:
    kw = getattr(runner, "_active_plan_kwargs", None) if runner is not None else None
    if isinstance(kw, dict) and kw.get("wall_clearance_m") is not None:
        return max(0.10, float(kw["wall_clearance_m"]))
    from chassis_geom import chassis_half_w_m
    return max(0.10, chassis_half_w_m(kin) + 0.032)


def _runner_clearance_kwargs(runner) -> dict:
    kw = getattr(runner, "_active_plan_kwargs", None)
    if isinstance(kw, dict):
        return {k: kw[k] for k in ("wall_clearance_m", "edge_clearance_m", "leg_clearance_m") if k in kw}
    return {}


def replan_or_patch_zone(runner, zp: dict, cur_xy: tuple):
    """Try surgical local-patch replan on an existing zone plan before falling back to full plan_coverage."""
    meta, ap, kin = _runner_meta(runner), _ap(), _runner_kin(runner)
    patched = patch_zone_plan_local(
        zp, cur_xy, meta, ap["map_pgm"], ap["live_env_pgm"],
        keepout_pgm=ap["keepout_pgm"], display_pgm=ap["map_display_pgm"],
        lane_spacing_m=_runner_lane_spacing(runner), kin=kin,
        **_runner_clearance_kwargs(runner),
    )
    if patched is None:
        return runner._replan_single_zone(zp["zone_id"], cur_xy)
    _strip_furniture_loops_if_active(runner, patched)
    runner.mgr.get_logger().info(f"[LIVE_REMAP_REPLAN] Local pre-zone patch for {zp.get('zone_name', zp.get('zone_id'))}")
    return patched


def try_local_edge_replan(runner, rs: dict, ring: list, ei: int, z_idx: int, zone_poly, pose_xy: tuple, max_ring_len: int = None):
    """Patch only the blocked arc of the active edge ring; returns new_ring or None."""
    zp, ap, kin = rs["zone_plans"][z_idx], _ap(), _runner_kin(runner)
    res = patch_edge_ring_local(
        ring, ei, pose_xy, zone_poly, _runner_meta(runner), ap["map_pgm"], ap["live_env_pgm"],
        keepout_pgm=ap["keepout_pgm"], display_pgm=ap["map_display_pgm"],
        zid=zp.get("zone_id", ""), zname=zp.get("zone_name", ""), phase="edge", kin=kin, max_ring_len=max_ring_len,
        **_runner_clearance_kwargs(runner),
    )
    if res is None:
        return None
    new_ring, info = res
    runner._update_zone_preview_and_total(rs["zone_plans"], z_idx, zp, ring_override=new_ring)
    with runner.lock:
        rs["total_steps"] = runner._recompute_total_steps(
            rs["step_done"], rs["zone_plans"], z_idx,
            rem_edge=(len(new_ring) - ei),
            floops=zp.get("furniture_edge_waypoints"),
            stripes=zp.get("stripe_waypoints"),
        )
        runner.wp_total = rs["total_steps"]
    runner.mgr.get_logger().info(
        f"[LIVE_REMAP_REPLAN] Local edge patch for {zp.get('zone_name', '')} "
        f"(arc {info['a_idx']}->{info['b_idx']}, +{info['patch_len']} wps)"
    )
    return new_ring


def _resolve_updated_floops(zp: dict, fl: list, fl_idx: int, active_floops) -> list:
    floops = active_floops if isinstance(active_floops, list) else list(zp.get("furniture_edge_waypoints") or [])
    if 0 <= fl_idx < len(floops):
        floops[fl_idx] = list(fl)
    return floops


def _set_local_fl_total(runner, rs: dict, z_idx: int, rem_floops: list, stripes: list):
    with runner.lock:
        rs["total_steps"] = runner.wp_total = runner._recompute_total_steps(
            rs["step_done"], rs["zone_plans"], z_idx, floops=rem_floops, stripes=stripes
        )


def _apply_local_fl_patch(runner, rs: dict, zp: dict, fl: list, w_idx: int, fl_idx: int, z_idx: int, new_fl: list, active_floops):
    fl[w_idx:] = new_fl[w_idx:]
    floops = _resolve_updated_floops(zp, fl, fl_idx, active_floops)
    zp["furniture_edge_waypoints"] = list(floops)
    zid, stripes = zp.get("zone_id", ""), zp.get("stripe_waypoints") or []
    kept_edge = [s for s in (zp.get("_segments") or []) if not runner._is_non_edge_seg(s)]
    zp["_segments"] = kept_edge + _segs_from_wps(floops, "furniture", zid) + _segs_from_wps([stripes], "stripe", zid)
    runner._update_zone_preview_and_total(rs["zone_plans"], z_idx, zp)
    _set_local_fl_total(runner, rs, z_idx, [fl[w_idx:]] + list(floops[fl_idx + 1 :]), stripes)


def try_local_fl_replan(runner, rs: dict, fl: list, w_idx: int, fl_idx: int, z_idx: int, zone_poly, pose_xy: tuple, blocked: bool = True, cur_env: int = 0, guard=None, target_xy=None, active_floops: list = None) -> bool:
    """Patch only the blocked arc of the active furniture loop in place; returns True if patched."""
    if not blocked:
        return False
    zp = rs["zone_plans"][z_idx]
    ap, kin = _ap(), _runner_kin(runner)
    res = patch_edge_ring_local(fl, w_idx, pose_xy, zone_poly, _runner_meta(runner), ap["map_pgm"], ap["live_env_pgm"], keepout_pgm=ap["keepout_pgm"], display_pgm=ap["map_display_pgm"], zid=zp.get("zone_id", ""), zname=zp.get("zone_name", ""), phase="furniture", kin=kin, **_runner_clearance_kwargs(runner))
    if res is None:
        return False
    _apply_local_fl_patch(runner, rs, zp, fl, w_idx, fl_idx, z_idx, res[0], active_floops)
    if guard is not None:
        guard.record_result(cur_env, pose_xy, target_xy, accepted=True, blocked=True, local_only=True)
    runner.mgr.get_logger().info(f"[LIVE_REMAP_REPLAN] Local furniture patch for {zp.get('zone_name', '')} (loop {fl_idx}, arc {res[1]['a_idx']}->{res[1]['b_idx']}, +{res[1]['patch_len']} wps)")
    return True


def _should_mark_opened(guard, blocked: bool, local_only: bool) -> bool:
    return (not blocked) and local_only and hasattr(guard, "mark_opened_handled")


def _record_local_stripe_result(guard, zp: dict, cur_env: int, pose_xy: tuple, target_xy: tuple, blocked: bool, sig, local_only: bool):
    if not local_only and sig != ENV_SIG_UNAVAILABLE:
        zp["_planned_env_sig"] = sig
    guard.record_result(cur_env, pose_xy, target_xy, accepted=True, blocked=blocked, local_only=local_only)
    if _should_mark_opened(guard, blocked, local_only):
        ap = _ap(); guard.mark_opened_handled(ap["map_pgm"], ap["live_env_pgm"])


def _apply_local_stripe_patch(runner, rs: dict, ctx: dict, zp: dict, z_idx: int, new_rem: list):
    zid = zp.get("zone_id", "")
    zp["stripe_waypoints"] = list(new_rem)
    kept_edge = [s for s in (zp.get("_segments") or []) if not runner._is_non_edge_seg(s)]
    zp["_segments"] = kept_edge + _segs_from_wps(zp.get("furniture_edge_waypoints") or [], "furniture", zid) + _segs_from_wps([new_rem], "stripe", zid)
    runner._update_zone_preview_and_total(rs["zone_plans"], z_idx, zp)
    with runner.lock:
        rs["total_steps"] = runner._recompute_total_steps(rs["step_done"], rs["zone_plans"], z_idx, stripes=new_rem)
        runner.wp_total = rs["total_steps"]
    ctx["idx"] = 0


def try_local_stripe_replan(runner, rs: dict, ctx: dict, stripes: list, z_idx: int, zone_poly, pose_xy: tuple, cur_env: int, blocked: bool, sig, guard, target_xy: tuple):
    """Locally clip/bridge blocked stripe runs or insert short opened-floor stripes; returns new_rem or None."""
    zp, ap, kin = rs["zone_plans"][z_idx], _ap(), _runner_kin(runner)
    zid, zname = zp.get("zone_id", ""), zp.get("zone_name", "")
    wc = _runner_wall_clearance_m(kin, runner)
    ckw = _runner_clearance_kwargs(runner)
    res = patch_stripes_local(
        stripes, ctx["idx"], pose_xy, zone_poly,
        float(zp.get("sweep_angle_deg", 0.0)), _runner_lane_spacing(runner),
        _runner_meta(runner), ap["map_pgm"], ap["live_env_pgm"],
        keepout_pgm=ap["keepout_pgm"], display_pgm=ap["map_display_pgm"],
        zid=zid, zname=zname, tracker=rs.get("tracker"), blocked=blocked, kin=kin,
        wall_clearance_m=wc, edge_clearance_m=ckw.get("edge_clearance_m"), leg_clearance_m=ckw.get("leg_clearance_m"),
    )
    if res is None or (blocked and int(res[1].get("affected_runs", 0)) == 0):
        return None
    new_rem, info = res
    _apply_local_stripe_patch(runner, rs, ctx, zp, z_idx, new_rem)
    from chassis_geom import chassis_half_w_m
    blk_clr = max(0.09, chassis_half_w_m(kin) + 0.012)
    local_only = blocked or (runner._first_blocked_wp(new_rem, clearance_m=blk_clr) is not None)
    _record_local_stripe_result(guard, zp, cur_env, pose_xy, target_xy, blocked, sig, local_only)
    runner.mgr.get_logger().info(f"[LIVE_REMAP_REPLAN] Local stripe patch for {zname} ({info})")
    return new_rem


def _is_straight_edge_wp(w: dict) -> bool:
    return w.get("action", "drive") == "drive" and w.get("phase") == "edge" and w.get("corner") not in ("inside", "outside")


def _is_drive_wp(w: dict) -> bool:
    return w.get("action", "drive") == "drive"


def _wp_indices_matching(wps: list, pred) -> list:
    return [i for i in range(len(wps)) if pred(wps[i])]


def _drive_entry_cands(edge_wps: list) -> list:
    prefix = edge_wps[:-1]
    cands = _wp_indices_matching(prefix, _is_straight_edge_wp)
    if cands:
        return cands
    return _wp_indices_matching(prefix, _is_drive_wp) or [0]


def _nearest_drive_entry(edge_wps: list, cur_xy: tuple) -> int:
    cx, cy = float(cur_xy[0]), float(cur_xy[1])
    cands = _drive_entry_cands(edge_wps)
    return min(cands, key=lambda i: math.hypot(float(edge_wps[i]["x"]) - cx, float(edge_wps[i]["y"]) - cy))


class TransitPreReplanner:
    """Runs a single read-only background zone replan during transit to eliminate doorway stalls."""

    def __init__(self, runner, zp: dict, entry_xy: tuple, poll_interval_s: float = 1.0):
        self._runner = runner
        self._zp = zp
        self._zid = zp["zone_id"]
        self._zname = zp["zone_name"]
        self._entry_xy = (float(entry_xy[0]), float(entry_xy[1]))
        self._poll_interval_s = float(poll_interval_s)
        self._planned_ver = int(zp.get("_planned_env_ver", 0))
        self._lock = threading.Lock()
        self._thread = None
        self._last_check_ts = 0.0
        self._started_ver = self._planned_ver
        self._ready = None

    def _env_version_ready(self, cur_env: int) -> bool:
        return cur_env > self._planned_ver and cur_env != self._started_ver and not (self._thread is not None and self._thread.is_alive())

    def _record_unchanged_env(self, cur_env: int, sig) -> tuple:
        self._planned_ver = cur_env
        if sig != ENV_SIG_UNAVAILABLE:
            self._zp["_planned_env_ver"], self._zp["_planned_env_sig"] = cur_env, sig
        return False, 0, None

    def _cur_env_from_status(self, cur_status) -> int:
        return int((cur_status or {}).get("live_env_version") or 0)

    def _should_start_unlocked(self, cur_status: dict, now: float) -> tuple:
        if (now - self._last_check_ts) < self._poll_interval_s:
            return False, 0, None
        self._last_check_ts = now
        cur_env = self._cur_env_from_status(cur_status)
        if not self._env_version_ready(cur_env):
            return False, 0, None
        ap = _ap()
        needed, sig = zone_needs_live_replan(self._zp, cur_env, self._planned_ver, ap["map_pgm"], ap["live_env_pgm"], self._runner.mgr.meta)
        if not needed:
            return self._record_unchanged_env(cur_env, sig)
        self._started_ver = cur_env
        return True, cur_env, sig

    def maybe_start(self, cur_status: dict):
        """Kick off a background replan if live_env changed inside this zone while transiting."""
        if getattr(self._runner, "cancel_ev", None) is not None and self._runner.cancel_ev.is_set():
            return
        with self._lock:
            go, cur_env, sig = self._should_start_unlocked(cur_status, time.monotonic())
            if not go:
                return
            t = threading.Thread(target=self._worker, args=(cur_env, sig), daemon=True, name=f"pre-replan-{self._zid}")
            self._thread = t
        t.start()

    def _worker(self, env_ver: int, sig):
        try:
            cur_xy = self._current_xy_for_adopt(self._runner)
            new_zp = replan_or_patch_zone(self._runner, self._zp, cur_xy)
        except Exception:
            new_zp = None
        if new_zp:
            with self._lock:
                self._ready = (int(env_ver), sig, new_zp)

    def collect(self, join_s: float = 0.5) -> tuple:
        with self._lock:
            t = self._thread
        if t is not None and t.is_alive() and join_s > 0.0:
            t.join(timeout=join_s)
        with self._lock:
            if self._ready is None:
                return None, None, None
            res = self._ready
            self._ready = None
            return res

    def _stamp_adopted_zp(self, new_zp: dict, env_ver: int, sig):
        new_zp["_planned_env_ver"] = env_ver
        if sig != ENV_SIG_UNAVAILABLE:
            new_zp["_planned_env_sig"] = sig

    def _current_xy_for_adopt(self, runner) -> tuple:
        cur_st = runner.mgr.get_live_state().get("status") or {}
        cp = cur_st.get("amcl") or cur_st.get("odom") or list(self._entry_xy)
        return (float(cp[0]), float(cp[1]))

    def _commit_adopted_zp(self, runner, rs: dict, z_idx: int, new_zp: dict, new_edge: list, env_ver: int):
        runner._update_zone_preview_and_total(rs["zone_plans"], z_idx, new_zp)
        with runner.lock:
            rs["total_steps"] = runner.wp_total = runner._recompute_total_steps(
                rs["step_done"], rs["zone_plans"], z_idx, rem_edge=len(new_edge),
                floops=new_zp.get("furniture_edge_waypoints"), stripes=new_zp.get("stripe_waypoints"),
            )
        runner.mgr.get_logger().info(f"[LIVE_REMAP_REPLAN] Adopted transit pre-replan for {self._zname} (env_v={env_ver})")

    def _adopt_reachable_zp(self, runner, rs: dict, zp: dict, z_idx: int, entry_idx: int, edge_wps: list, new_zp: dict, env_ver: int, sig) -> tuple:
        new_edge = list(new_zp.get("edge_waypoints") or [])
        if not new_edge:
            return zp, edge_wps, entry_idx
        self._stamp_adopted_zp(new_zp, env_ver, sig)
        cp = self._current_xy_for_adopt(runner)
        new_entry_idx = _nearest_drive_entry(new_edge, cp)
        ent = new_edge[new_entry_idx]
        if math.hypot(float(ent["x"]) - cp[0], float(ent["y"]) - cp[1]) > 0.50:
            return zp, edge_wps, entry_idx
        self._commit_adopted_zp(runner, rs, z_idx, new_zp, new_edge, env_ver)
        return new_zp, new_edge, new_entry_idx

    def adopt_if_ready(self, runner, rs: dict, zp: dict, z_idx: int, entry_idx: int, edge_wps: list) -> tuple:
        """On the mission thread, swap in a completed transit pre-replan without blocking the doorway."""
        env_ver, sig, new_zp = self.collect(join_s=0.5)
        if not isinstance(new_zp, dict):
            return zp, edge_wps, entry_idx
        if new_zp.get("_unreachable"):
            self._stamp_adopted_zp(new_zp, env_ver, sig)
            self._commit_adopted_zp(runner, rs, z_idx, new_zp, [], env_ver)
            return new_zp, [], None
        return self._adopt_reachable_zp(runner, rs, zp, z_idx, entry_idx, edge_wps, new_zp, env_ver, sig)
