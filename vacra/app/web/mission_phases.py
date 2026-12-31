# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Per-phase edge & furniture execution loops for CleanMissionRunner."""

import math

from live_replan import ENV_SIG_UNAVAILABLE, zone_has_newly_opened_floor
from web.paths import active_paths as _ap
from web.mission_eco import pause_motors_for_replan, wp_already_passed_or_covered
from web.mission_phase_helpers import (
    edge_goal_yaw, edge_replan_max_len, is_near_any as _is_near_any, is_safe_splice_anchor,
    line_start_for_wp as _line_start_for_wp, next_drive_wp, post_recover_fresh_status, recent_corner_xys as _recent_corner_xys,
    recharge_abort_info, rotate_ring_to_entry as _rotate_ring_to_entry, runner_fresh_status,
    tail_repeats_recent_corner as _tail_repeats_recent_corner, uses_nav2_turn_primitives,
)
from web.mission_phases_helpers import (
    abort_or_pause_recovery_fail, adjust_reverse_wp, build_edge_replan_ctx, build_edge_retry_ctx, cancel_or_ok, count_step_once,
    corner_action_req, corner_abort_msg, drive_edge_indices,
    edge_fault_reason, edge_replan_base_ok, edge_retry_abort_msg, edge_retry_status_needed, edge_timeout_s,
    end_segment_record, ensure_edge_engaged_impl, enter_first_candidate, entry_abort_msg, entry_fault_terminal_status, fallback_anchor,
    finish_edge_goal_status_impl, handle_quick_loop_result, is_edge_drive_skip, maybe_set_replan_sig, non_fault_outcome,
    plain_edge_indices, pre_zone_hazard_reason, pre_zone_replan_apply, prepare_edge_step_impl, prev_wp_allows_replan, paused_edge_goal_res,
    quick_edge_precheck_impl, quick_wp_live_status, record_local_edge_patch, recover_corner_action_impl, recover_fail_or_verify_resumed, restore_clean_profile, resume_fault_msg, reverse_payload, ring_entry_terminal,
    run_corner_action_impl, run_quick_edge_loop_body, run_quick_loops_iter, scaled_wp_clr, set_wp_index_msg, spliced_tail_ok,
    stamp_env_ver, stripe_entry_cands, verify_resumed_engaged, zone_needs_replan_msg,
)
from web.replan_guard import ReplanGuard
from web.transit_replan import replan_or_patch_zone, try_local_edge_replan, zone_needs_live_replan
from web.waypoint_achievability import achievable_chain_blocked_fn, next_achievable_quick_idx, run_achievable_edge_step


class MissionPhasesMixin:
    """Modular edge and furniture phase execution mixed into CleanMissionRunner."""

    def _quick_drive_once(self, tw: dict, line_s, via, end_corner: bool, fl_slice: list, tracker, vacuum: bool, brush: bool) -> str:
        if self._waypoint_blocked_by_live_env(tw, clearance_m=scaled_wp_clr(self, -0.018, 0.07, 0.15)):
            return "blocked"
        self.mgr.send_nav_goal(tw["x"], tw["y"], tw["yaw"], has_yaw=False, line_start=line_s, via_points=via, mid_goal=(not end_corner))
        return self._wait_nav_done(timeout_s=90.0, tracker=tracker, allow_eco=True, vacuum=vacuum, brush=brush, goal_xy=(tw["x"], tw["y"]), chain_wps=fl_slice, early_clean_ok=True, goal_yaw=edge_goal_yaw(tw, line_s), is_corner=end_corner)

    def _exec_quick_edge_drive(self, fl: list, wi: int, zname: str, tracker, vacuum: bool, brush: bool):
        t_idx, via, end_corner = self._chain_straight_drive_run(fl, wi, blocked_fn=self._edge_wp_blocked_15)
        tw, line_s = fl[t_idx], _line_start_for_wp(fl, wi, fl[t_idx], False)
        st = self._quick_drive_once(tw, line_s, via, end_corner, fl[wi : t_idx + 1], tracker, vacuum, brush)
        if st == "brush_snag":
            st = self._quick_drive_once(tw, line_s, via, end_corner, fl[wi : t_idx + 1], tracker, vacuum, brush)
        if self._driver_drift_aborted(st):
            return "fault", t_idx + 1
        st = "ok" if st == "blocked" else st
        handle_quick_loop_result(self, fl, t_idx, tw, st, zname)
        return st, t_idx + 1

    def _edge_wp_blocked_15(self, w: dict) -> bool:
        return self._waypoint_blocked_by_live_env(w, clearance_m=scaled_wp_clr(self, -0.018, 0.07, 0.15))

    def _quick_edge_precheck(self, rs, fl: list, zname: str):
        return quick_edge_precheck_impl(self, rs, fl, zname)

    def _step_quick_edge_item(self, fl: list, wi: int, zname: str, tracker, vacuum: bool, brush: bool) -> tuple:
        wi = next_achievable_quick_idx(self, fl, wi, zname)
        if wi >= len(fl): return "ok", wi
        if fl[wi].get("action") in ("rotate", "reverse"):
            return self._exec_quick_edge_wp(fl[wi], tracker, vacuum, brush), wi + 1
        return self._exec_quick_edge_drive(fl, wi, zname, tracker, vacuum, brush)

    def _run_one_quick_edge_loop(self, fl: list, zname: str, tracker, vacuum: bool, brush: bool, rs: dict = None) -> str:
        return run_quick_edge_loop_body(self, fl, zname, tracker, vacuum, brush, rs)

    def _run_quick_loops_body(self, floops: list, zname: str, tracker, vacuum: bool, brush: bool, rs, on_loop_done) -> str:
        return run_quick_loops_iter(self, floops, zname, tracker, vacuum, brush, rs, on_loop_done)

    def _run_quick_edge_loops(self, floops: list, zname: str, tracker, vacuum: bool, brush: bool, rs: dict = None, on_loop_done=None) -> str:
        with self.lock:
            prev_phase, self.active_phase = self.active_phase, "furniture"
        if hasattr(self, "_set_clean_motors") and not getattr(self, "_motors_desired_on", True):
            self._set_clean_motors(True, vacuum, brush, reason=f"reopened loop {zname}")
        self.mgr.call_driver("POST", "/internal/profile", {"profile": "edge"}, timeout=5.0)
        try:
            return self._run_quick_loops_body(floops, zname, tracker, vacuum, brush, rs, on_loop_done)
        finally:
            with self.lock:
                self.active_phase = prev_phase
            restore_clean_profile(self.mgr)

    def _exec_quick_edge_drive_wp(self, wpt: dict, tracker, vacuum: bool, brush: bool) -> str:
        if self._waypoint_blocked_by_live_env(wpt, clearance_m=scaled_wp_clr(self, -0.018, 0.07, 0.15)):
            return "ok"
        self.mgr.send_nav_goal(wpt["x"], wpt["y"], wpt["yaw"], has_yaw=False)
        return self._wait_nav_done(timeout_s=90.0, tracker=tracker, allow_eco=True, vacuum=vacuum, brush=brush, goal_xy=(wpt["x"], wpt["y"]))

    def _exec_quick_edge_wp(self, wpt: dict, tracker, vacuum: bool, brush: bool) -> str:
        act = wpt.get("action")
        if act in ("rotate", "reverse") and uses_nav2_turn_primitives(self.mgr): return "ok"
        if act == "rotate":
            return quick_wp_live_status(self, self.mgr.call_driver("POST", "/internal/rotate", {"yaw": wpt["yaw"], "wait_scan": True}, timeout=28.0))
        if act == "reverse":
            return quick_wp_live_status(self, self.mgr.call_driver("POST", "/internal/move", reverse_payload(wpt), timeout=15.0))
        return self._exec_quick_edge_drive_wp(wpt, tracker, vacuum, brush)

    def _abort(self, rs: dict, state: str, msg: str, capture_snap: bool = False) -> bool:
        if capture_snap: rs["fault_snapshot"] = self.mgr.capture_snapshot()
        rs["final_state"], rs["final_msg"] = state, msg; return False

    def _resume_after_recharge(self, rs: dict, wp, zname: str, restore_profile: str) -> bool:
        if wp is None:
            return True
        res_st = self._resume_to_waypoint(wp["x"], wp["y"], wp["yaw"], zname, rs["tracker"], rs["vacuum"], rs["brush"], restore_profile=restore_profile)
        if res_st == "ok":
            return True
        msg = f"Cancelled resuming {zname}" if res_st == "cancelled" else resume_fault_msg(zname, self.mgr)
        return self._abort(rs, res_st, msg, capture_snap=(res_st == "fault"))

    def _check_recharge_and_resume(self, rs: dict, cur: dict, wp: dict, zname: str, seg_kind: str, seg_label: str, restore_profile: str):
        rc_st, rc_val, did_rc = self._maybe_recharge(cur, rs["leg_start_ts"], rs["dock_after"], rs["room_metrics"], rs["vacuum"], rs["brush"], seg_kind=seg_kind, seg_label=seg_label, remap_mode=bool(rs.get("remap_mode")))
        abort = recharge_abort_info(rc_st, rc_val, zname)
        if abort is not None: return False, False, self._abort(rs, abort[0], abort[1], capture_snap=abort[2])
        if not did_rc: return True, False, cur
        rs["recharge_cycles"], rs["leg_start_ts"] = rs["recharge_cycles"] + 1, rc_val
        if not self._resume_after_recharge(rs, wp, zname, restore_profile): return False, True, False
        cur, ok = post_recover_fresh_status(self, rs, f"resuming {zname}"); return (True, True, cur) if ok else (False, True, False)

    def _stamp_zone_env(self, zp: dict, cur_env_ver: int, sig: str):
        stamp_env_ver(zp, cur_env_ver, sig, ENV_SIG_UNAVAILABLE)

    def _apply_pre_zone_replan(self, rs: dict, z_idx: int, new_zp: dict, cur_env_ver: int, sig: str, zname: str) -> dict:
        self._stamp_zone_env(new_zp, cur_env_ver, sig)
        self._update_zone_preview_and_total(rs["zone_plans"], z_idx, new_zp)
        with self.lock:
            rs["total_steps"] = self.wp_total = self._recompute_total_steps(rs["step_done"], rs["zone_plans"], z_idx, rem_edge=len(new_zp.get("edge_waypoints") or []), floops=new_zp.get("furniture_edge_waypoints"), stripes=new_zp.get("stripe_waypoints"))
        self.mgr.get_logger().info(f"[LIVE_REMAP_REPLAN] Pre-zone replan for {zname} (env_v={cur_env_ver})")
        return new_zp

    def _maybe_pre_zone_replan(self, rs: dict, zp: dict, z_idx: int, cur: dict) -> dict:
        zname, cur_env_ver = zp["zone_name"], int(cur.get("live_env_version") or 0)
        zone_env_ver = int(zp.get("_planned_env_ver", rs["planned_env_ver"]))
        ap = _ap(); needed, sig = zone_needs_live_replan(zp, cur_env_ver, zone_env_ver, ap["map_pgm"], ap["live_env_pgm"], self.mgr.meta)
        if not needed:
            zone_needs_replan_msg(self, zp, cur_env_ver, zone_env_ver, sig, zname)
            return zp
        c_p = cur.get("amcl") or cur.get("odom") or [0.0, 0.0, 0.0]
        return pre_zone_replan_apply(self, rs, z_idx, replan_or_patch_zone(self, zp, (float(c_p[0]), float(c_p[1]))), cur_env_ver, sig, zname, zp)

    def _ensure_pre_zone_engaged(self, rs: dict, cur: dict, zname: str, is_stale: bool = False) -> bool:
        if (haz := pre_zone_hazard_reason(cur)):
            rs["fault_snapshot"] = self.mgr.capture_snapshot()
            return self._abort(rs, "fault", f"Stopped before {zname} ({haz})")
        if not is_stale and cur.get("engaged"): return True
        pre_snap = self.mgr.capture_snapshot()
        if self._ensure_engaged(max_tries=2): return True
        return recover_fail_or_verify_resumed(self, rs, "transit", f"Cancelled before {zname}", f"Stopped before {zname} ({edge_fault_reason(self.mgr)})", f"before {zname}", pre_snap=pre_snap)[1]

    def _resolve_pre_zone_cur(self, rs: dict, cur: dict, zname: str, is_stale: bool):
        if not self._ensure_pre_zone_engaged(rs, cur, zname, is_stale=is_stale): return None
        if not is_stale and cur.get("engaged"): return cur
        from web.mission_phase_helpers import fresh_pre_zone_err
        from web.mission_phases_helpers import _runner_live_snapshot
        cur, still_stale = _runner_live_snapshot(self)
        if (err := fresh_pre_zone_err(cur, still_stale, zname)):
            rs["fault_snapshot"] = self.mgr.capture_snapshot(); self._abort(rs, "fault", err); return None
        return cur

    def _pre_zone_prepare(self, rs: dict, zp: dict, z_idx: int) -> tuple:
        from web.mission_phases_helpers import _runner_live_snapshot
        zname = zp["zone_name"]
        with self.lock: self.active_zone_id, self.active_phase, self.phase_wp_seq = zp["zone_id"], "edge", 0
        if self.cancel_ev.is_set(): return None, self._abort(rs, "cancelled", f"Cancelled before {zname}")
        cur, is_stale = _runner_live_snapshot(self)
        cur = self._resolve_pre_zone_cur(rs, cur, zname, is_stale)
        if cur is None: return None, False
        ok, _, cur = self._check_recharge_and_resume(rs, cur, None, zname, None, None, "transit")
        if not ok:
            return None, False
        self.mgr.call_driver("POST", "/internal/profile", {"profile": "transit"}, timeout=5.0)
        self._set_clean_motors(False, rs["vacuum"], rs["brush"], reason=f"transit to {zname}", force=True, count_eco=False)
        return self._maybe_pre_zone_replan(rs, zp, z_idx, cur), True

    def _retry_entry_fault(self, rs: dict, attempt: int, max_tries: int, zname: str, label: str) -> bool:
        pre_snap = self.mgr.capture_snapshot()
        if edge_fault_reason(self.mgr) not in ("wheel_drop", "cliff") and attempt < max_tries - 1 and self._recover_disconnect(f"entering {zname} {label}", profile="transit"):
            return True
        rs["fault_snapshot"] = pre_snap
        return False

    def _enter_cand_once(self, rs: dict, wp0: dict, zname: str, label: str, on_poll=None) -> str:
        if self.cancel_ev.is_set():
            return "cancelled"
        self._set_msg(f"Transiting to {zname} {label}...")
        self.mgr.send_nav_goal(wp0["x"], wp0["y"], wp0["yaw"], has_yaw=False)
        st = self._wait_nav_done(timeout_s=self._transit_timeout_for(wp0["x"], wp0["y"]), tracker=rs["tracker"], allow_eco=False, on_poll=on_poll)
        return "cancelled" if self.cancel_ev.is_set() else st

    def _try_enter_candidate(self, rs: dict, wp0: dict, zname: str, label: str, max_tries: int, on_poll=None) -> str:
        attempt, st, keep = 0, "fault", True
        while attempt < max_tries and st == "fault" and keep:
            st = self._enter_cand_once(rs, wp0, zname, label, on_poll=on_poll)
            keep = st == "fault" and self._retry_entry_fault(rs, attempt, max_tries, zname, label)
            attempt += 1
        return entry_fault_terminal_status(self, st)

    @staticmethod
    def _is_plain_edge_drive(w: dict) -> bool:
        return w.get("action", "drive") == "drive" and w.get("phase") == "edge" and w.get("corner") not in ("inside", "outside")

    @staticmethod
    def _edge_entry_candidates(edge_wps: list) -> list:
        di = plain_edge_indices(edge_wps) or drive_edge_indices(edge_wps) or [0]
        return list(dict.fromkeys([di[0], di[len(di) // 4], di[(3 * len(di)) // 4], di[len(di) // 2]]))

    def _enter_cand_outcome(self, rs: dict, st: str, zname: str):
        if st == "paused":
            if not self.resume_from_pause(rs, profile="transit"):
                return self._abort(rs, "cancelled", entry_abort_msg("cancelled", zname))
            return verify_resumed_engaged(self, rs, f"entering {zname}")[1]
        if ring_entry_terminal(st):
            self._abort(rs, st, entry_abort_msg(st, zname, self.mgr))
            return False
        return st == "done:4"

    def _enter_zone_edge(self, rs: dict, edge_wps: list, zname: str, on_poll=None):
        return enter_first_candidate(self, rs, edge_wps, self._edge_entry_candidates(edge_wps), zname, "wall edge", 3, on_poll=on_poll)

    def _enter_zone_stripes_fallback(self, rs: dict, stripes: list, zname: str):
        cands = stripe_entry_cands(stripes, self.mgr.get_live_state().get("status", {}))
        idx, cont = enter_first_candidate(self, rs, stripes, cands, zname, "stripes", 2)
        return (idx is not None), cont

    def _exec_corner_action(self, rs: dict, act: str, wp: dict, label: str):
        path, payload, timeout = corner_action_req(act, wp)
        res = self.mgr.call_driver("POST", path, payload, timeout=timeout)
        cur_after, stale_after = runner_fresh_status(self, force=True)
        if not stale_after: self._record_tracker_from_status(rs["tracker"], cur_after, self._motors_desired_on or not (rs["vacuum"] or rs["brush"]))
        if not res.get("success"): self.mgr.get_logger().warning(f"{label} {act} note: {res}")
        return res

    def _edge_wp_retry_covered(self, live_st: dict, target_wp: dict, rs: dict, mid_goal: bool) -> bool:
        return wp_already_passed_or_covered(live_st.get("amcl") or live_st.get("odom"), target_wp, None, rs.get("tracker"), is_corner=(not mid_goal))

    def _retry_edge_goal_live_map_checked(self, rs: dict, target_wp: dict, st: str, timeout_s: float, label: str, mid_goal: bool):
        live_st, is_stale = runner_fresh_status(self, force=False)
        if is_stale: return "fault", self._abort(rs, "fault", f"Stopped {label} (stale live state)", capture_snap=True)
        if self._edge_wp_retry_covered(live_st, target_wp, rs, mid_goal):
            self.mgr.get_logger().info(f"[EDGE_ALREADY_COVERED] Skipping retry for {label} ({target_wp['x']:.2f},{target_wp['y']:.2f}) (already close/covered)")
            return "done:4", True
        if not self._should_retry_edge_waypoint_via_live_map(target_wp, st, str(live_st.get("last_error") or "")): return st, True
        return self._exec_edge_goal_retry_nav(rs, target_wp, timeout_s, label, mid_goal)

    def _retry_edge_goal_live_map(self, rs: dict, target_wp: dict, st: str, timeout_s: float, label: str, mid_goal: bool = False):
        if ring_entry_terminal(st):
            return st, self._abort(rs, st, edge_retry_abort_msg(label, st, self.mgr), capture_snap=(st == "fault"))
        return self._retry_edge_goal_live_map_checked(rs, target_wp, st, timeout_s, label, mid_goal)

    def _exec_edge_goal_retry_nav(self, rs: dict, target_wp: dict, timeout_s: float, label: str, mid_goal: bool):
        self.mgr.get_logger().info(f"[EDGE_REPLAN_ORIGINAL] Replanning route back to original {label} waypoint ({target_wp['x']:.2f},{target_wp['y']:.2f}) via live map")
        self.mgr.send_nav_goal(target_wp["x"], target_wp["y"], target_wp["yaw"], has_yaw=False, line_start=None, via_points=None, mid_goal=mid_goal)
        st = self._wait_nav_done(timeout_s=timeout_s, tracker=rs["tracker"], allow_eco=True, vacuum=rs["vacuum"], brush=rs["brush"], goal_xy=(target_wp["x"], target_wp["y"]), early_clean_ok=True, goal_yaw=target_wp.get("yaw"), is_corner=(not mid_goal))
        if st == "paused": return paused_edge_goal_res(self, rs, label)
        return (st, self._abort(rs, st, edge_retry_abort_msg(label, st, self.mgr), capture_snap=(st == "fault"))) if ring_entry_terminal(st) else (st, True)

    def _retry_edge_fault(self, rs: dict, e_try: int, label: str, context: str) -> bool:
        if e_try == 0 and self._recover_disconnect(context, rearm_clean=True, vacuum=rs["vacuum"], brush=rs["brush"], profile="edge"):
            return True
        return recover_fail_or_verify_resumed(self, rs, "edge", f"Cancelled {context}", f"Stopped during {label} ({edge_fault_reason(self.mgr)})", f"during {label}")[1]

    def _finish_edge_goal_status(self, rs: dict, target_wp: dict, st: str, timeout_s: float, label: str, line_s, mid_goal: bool):
        return finish_edge_goal_status_impl(self, rs, target_wp, st, timeout_s, label, line_s, mid_goal)

    def _send_edge_goal_once(self, rs: dict, target_wp: dict, line_s, via_pts, timeout_s: float, mid_goal: bool, chain_wps) -> str:
        self.mgr.send_nav_goal(target_wp["x"], target_wp["y"], target_wp["yaw"], has_yaw=False, line_start=line_s, via_points=via_pts, mid_goal=mid_goal)
        return self._wait_nav_done(timeout_s=timeout_s, tracker=rs["tracker"], allow_eco=True, vacuum=rs["vacuum"], brush=rs["brush"], goal_xy=(target_wp["x"], target_wp["y"]), chain_wps=chain_wps, early_clean_ok=True, goal_yaw=edge_goal_yaw(target_wp, line_s), is_corner=(not mid_goal))

    def _edge_goal_attempt_outcome(self, rs: dict, st: str, e_try: int, label: str, context: str) -> tuple:
        early = non_fault_outcome(self, rs, st, e_try, context)
        if early is not None:
            return early
        if st != "fault":
            return False, True
        return (True, True) if self._retry_edge_fault(rs, e_try, label, context) else (False, False)

    def _send_edge_goal_with_retry(self, rs: dict, target_wp: dict, line_s, via_pts, edge_d: float, label: str, context: str, mid_goal: bool = False, chain_wps: list = None):
        timeout_s = edge_timeout_s(edge_d)
        st = self._send_edge_goal_once(rs, target_wp, line_s, via_pts, timeout_s, mid_goal, chain_wps)
        cont, ok = self._edge_goal_attempt_outcome(rs, st, 0, label, context)
        if not ok: return st, False
        if cont: st = self._send_edge_goal_once(rs, target_wp, line_s, via_pts, timeout_s, mid_goal, chain_wps)
        return self._finish_edge_goal_status(rs, target_wp, st, timeout_s, label, line_s, mid_goal)

    def _finish_corner_after_drive(self, ring: list, target_idx: int, target_wp: dict, label: str):
        if uses_nav2_turn_primitives(self.mgr): return
        if target_wp.get("corner") == "inside" and target_idx + 1 < len(ring) and ring[target_idx + 1].get("action") == "reverse":
            cr = self.mgr.call_driver("POST", "/internal/corner_creep", {"target_gap_m": 0.012, "max_creep_m": 0.095}, timeout=8.0)
            ring[target_idx + 1] = adjust_reverse_wp(cr, ring[target_idx + 1])

    def _should_prepend_ring_start(self, wp: dict, tail0: dict) -> bool:
        return wp.get("corner") not in ("inside", "outside") and not self._edge_waypoints_blocked_by_live_env([wp]) and math.hypot(tail0["x"] - wp["x"], tail0["y"] - wp["y"]) > 0.35

    def _splice_anchor_xy(self, ring: list, ei: int, recent_corners: list, c_xy: tuple):
        cands = [w for w in ring[ei : min(len(ring) - 1, ei + 10)] if is_safe_splice_anchor(w, self._edge_waypoints_blocked_by_live_env, _is_near_any, recent_corners)]
        return (cands[0]["x"], cands[0]["y"]) if cands else fallback_anchor(recent_corners, c_xy)

    def _assemble_spliced_ring(self, ring: list, ei: int, tail: list, max_ring_len):
        new_ring = ring[:ei] + (([ring[ei]] + tail) if self._should_prepend_ring_start(ring[ei], tail[0]) else tail)
        return None if (max_ring_len is not None and len(new_ring) > max_ring_len) else new_ring

    def _build_spliced_ring(self, ring: list, ei: int, new_zp, recent_corners: list, c_xy: tuple, ring_end_xy: tuple, max_extra_wps: int, max_ring_len):
        ewps = new_zp.get("edge_waypoints") if new_zp else None
        anchor = self._splice_anchor_xy(ring, ei, recent_corners, c_xy) if ewps else None
        if anchor is None:
            return None
        tail = self._splice_mid_edge_replan(ring, ei, ewps, anchor, ring_end_xy, max_extra_wps=max_extra_wps)
        return self._assemble_spliced_ring(ring, ei, tail, max_ring_len) if spliced_tail_ok(tail, recent_corners, _tail_repeats_recent_corner) else None

    def _try_mid_edge_splice(self, rs: dict, ring: list, ei: int, zid: str, z_idx: int, ring_end_xy: tuple, c_xy: tuple, max_extra_wps: int = 65, cur_env: int = None, max_ring_len: int = None):
        from web.mission_replan_helpers import commit_unreachable_mid_edge, restore_collapsed_zp_stripes
        new_zp = self._replan_single_zone(zid, c_xy)
        if isinstance(new_zp, dict) and new_zp.get("_unreachable"): return commit_unreachable_mid_edge(self, rs, new_zp, z_idx, cur_env)
        new_ring = self._build_spliced_ring(ring, ei, new_zp, _recent_corner_xys(ring, ei, lookback=5), c_xy, ring_end_xy, max_extra_wps, max_ring_len)
        if new_ring is None: return None, None
        new_zp["_planned_env_ver"] = int(cur_env if cur_env is not None else rs["zone_plans"][z_idx].get("_planned_env_ver", rs.get("planned_env_ver", 0)))
        restore_collapsed_zp_stripes(self, new_zp, rs["zone_plans"][z_idx], zid)
        self._update_zone_preview_and_total(rs["zone_plans"], z_idx, new_zp, ring_override=new_ring)
        with self.lock: rs["total_steps"] = self.wp_total = self._recompute_total_steps(rs["step_done"], rs["zone_plans"], z_idx, rem_edge=(len(new_ring) - ei), floops=new_zp.get("furniture_edge_waypoints"), stripes=new_zp.get("stripe_waypoints"))
        return new_ring, new_zp

    def _end_segment_record(self, room_metrics: list):
        end_segment_record(self.mgr, room_metrics)

    def _edge_replan_eligible(self, wp: dict, cur_env: int, planned_env: int, rem_len: int, prev_wp: dict = None) -> bool:
        if not edge_replan_base_ok(wp, cur_env, planned_env, rem_len): return False
        return prev_wp_allows_replan(prev_wp) or self._waypoint_blocked_by_live_env(wp, clearance_m=scaled_wp_clr(self, -0.028, 0.06, 0.14))

    def _check_zone_opened(self, guard: ReplanGuard, cur_env: int, pose_xy: tuple, ring: list, ei: int, zone_poly, tracker) -> bool:
        ap = _ap(); return self._edge_waypoints_opened_by_live_env(ring[ei : ei + 16]) or guard.eval_zone_opened(
            cur_env, pose_xy, ap["map_pgm"], ap["live_env_pgm"],
            lambda: zone_has_newly_opened_floor(ap["map_pgm"], ap["live_env_pgm"], zone_poly, self.mgr.meta, tracker=tracker),
        )

    def _blocked_replan_trigger(self, guard: ReplanGuard, cur_env: int, pose_xy: tuple, blk_wp: dict):
        txy = (float(blk_wp["x"]), float(blk_wp["y"]))
        return (True, txy) if guard.can_replan_blocked(cur_env, pose_xy, txy) else (None, None)

    def _eval_edge_replan_trigger(self, guard: ReplanGuard, cur_env: int, pose_xy: tuple, ring: list, ei: int, zone_poly, tracker, prev_wp: dict = None):
        blk_wp = self._first_blocked_wp(ring[ei : ei + 8], clearance_m=scaled_wp_clr(self, -0.028, 0.06, 0.14))
        if blk_wp is not None: return self._blocked_replan_trigger(guard, cur_env, pose_xy, blk_wp)
        if not (prev_wp_allows_replan(prev_wp) and guard.can_replan_proactive(cur_env, pose_xy)): return None, None
        return (False, (float(ring[ei]["x"]), float(ring[ei]["y"]))) if self._check_zone_opened(guard, cur_env, pose_xy, ring, ei, zone_poly, tracker) else (None, None)

    def _try_local_edge_and_record(self, rs, ring, ei, z_idx, zone_poly, pose_xy, max_len, guard, cur_env, target_xy):
        patched = try_local_edge_replan(self, rs, ring, ei, z_idx, zone_poly, pose_xy, max_ring_len=max_len)
        record_local_edge_patch(guard, cur_env, pose_xy, target_xy, patched)
        return patched

    def _full_edge_replan_step(self, rs, ectx, ring, ei, zid, z_idx, pose_xy, cur_env, max_len, sig, guard, blocked, target_xy):
        pause_motors_for_replan(self, rs)
        new_ring, new_zp = self._try_mid_edge_splice(rs, ring, ei, zid, z_idx, ectx["ring_end_xy"], pose_xy, cur_env=cur_env, max_ring_len=max_len)
        maybe_set_replan_sig(new_zp, sig, ENV_SIG_UNAVAILABLE)
        guard.record_result(cur_env, pose_xy, target_xy, accepted=(new_ring is not None), blocked=blocked)
        return (ring, None) if new_ring is None else (new_ring, new_zp)

    def _dispatch_edge_replan(self, rs, ectx, ring, ei, zid, z_idx, zone_poly, pose_xy, cur_env, sig, guard, blocked, target_xy):
        max_len = edge_replan_max_len(ectx, len(ring))
        patched = self._try_local_edge_and_record(rs, ring, ei, z_idx, zone_poly, pose_xy, max_len, guard, cur_env, target_xy) if blocked else None
        return (patched, None) if patched is not None else self._full_edge_replan_step(rs, ectx, ring, ei, zid, z_idx, pose_xy, cur_env, max_len, sig, guard, blocked, target_xy)

    def _do_edge_replan_step(self, rs, ectx, ring, ei, zid, z_idx, zone_poly, c_pose, cur_env, sig, guard):
        pose_xy, prev_wp = (float(c_pose[0]), float(c_pose[1])), (ring[ei - 1] if ei > 0 else None)
        blocked, target_xy = self._eval_edge_replan_trigger(guard, cur_env, pose_xy, ring, ei, zone_poly, rs.get("tracker"), prev_wp=prev_wp)
        return (ring, None) if blocked is None else self._dispatch_edge_replan(rs, ectx, ring, ei, zid, z_idx, zone_poly, pose_xy, cur_env, sig, guard, blocked, target_xy)

    def _maybe_replan_edge_step(self, rs: dict, ectx: dict, ring: list, ei: int, cur: dict, zid: str, z_idx: int, zone_poly, c_pose):
        cur_env, guard = int(cur.get("live_env_version") or 0), ectx["guard"]
        if not self._edge_replan_eligible(ring[ei], cur_env, guard.plan_env_ver, len(ring) - ei, prev_wp=ring[ei - 1] if ei > 0 else None):
            return ring, None
        ap = _ap(); needed, sig = zone_needs_live_replan(rs["zone_plans"][z_idx], cur_env, guard.plan_env_ver, ap["map_pgm"], ap["live_env_pgm"], getattr(self.mgr, "meta", None))
        if not needed:
            guard.plan_env_ver = cur_env
            return ring, None
        return self._do_edge_replan_step(rs, ectx, ring, ei, zid, z_idx, zone_poly, c_pose, cur_env, sig, guard)

    def _recover_corner_action(self, rs: dict, act: str, wp: dict, label: str, profile: str) -> str:
        return recover_corner_action_impl(self, rs, act, wp, label, profile)

    def _run_corner_action_with_recovery(self, rs: dict, act: str, wp: dict, label: str, zname: str, profile: str = "edge") -> str:
        return run_corner_action_impl(self, rs, act, wp, label, profile)

    def _pick_edge_drive_target(self, ring: list, ei: int, c_pose, consec_skips: int):
        if consec_skips > 0 or math.hypot(float(ring[ei]["x"]) - float(c_pose[0]), float(ring[ei]["y"]) - float(c_pose[1])) > 0.45:
            return ei, None, ring[ei].get("corner") in ("inside", "outside")
        bfn = achievable_chain_blocked_fn(self, c_pose, scaled_wp_clr(self, -0.068, 0.05, 0.10), scaled_wp_clr(self, -0.048, 0.07, 0.12))
        return self._chain_straight_drive_run(ring, ei, blocked_fn=bfn)

    def _advance_chain_step_count(self, rs: dict, target_idx: int, ei: int, zname: str, ring_id: int = 0) -> None:
        if target_idx > ei and count_step_once(rs, (zname, "edge_chain", ring_id, ei, target_idx), target_idx - ei):
            set_wp_index_msg(self, rs, zname)

    def _step_edge_drive(self, rs: dict, ring: list, ei: int, did_rc: bool, c_pose, zname: str, consec_skips: int = None):
        skips = int(getattr(self, "_active_edge_skips", 0)) if consec_skips is None else consec_skips
        target_idx, via_pts, end_corner = self._pick_edge_drive_target(ring, ei, c_pose, skips)
        target_wp = ring[target_idx]
        self._advance_chain_step_count(rs, target_idx, ei, zname, ring_id=id(ring))
        if is_edge_drive_skip(end_corner, c_pose, target_wp, ring, target_idx, rs["tracker"], wp_already_passed_or_covered, next_drive_wp):
            self.mgr.get_logger().info(f"[EDGE_WP_SKIP_PASSED] Skipping passed/covered {zname} edge wp ({target_wp['x']:.2f},{target_wp['y']:.2f})")
            return "done:4", target_idx, target_wp, True
        line_s, edge_d = build_edge_retry_ctx(ring, ei, target_idx, target_wp, did_rc, c_pose, _line_start_for_wp)
        st, ok = self._send_edge_goal_with_retry(rs, target_wp, line_s, via_pts, edge_d, f"{zname} edge", f"edging {zname}", mid_goal=(not end_corner), chain_wps=ring[ei : target_idx + 1])
        return st, target_idx, target_wp, ok

    def _step_edge_corner_wp(self, rs: dict, act: str, ewp: dict, ei: int, ring_len: int, zname: str):
        if uses_nav2_turn_primitives(self.mgr): return "next", ei + 1, None, True
        rc_st = self._run_corner_action_with_recovery(rs, act, ewp, f"Edge {ei}/{ring_len - 1}", zname, profile="edge")
        if rc_st == "paused":
            return "paused", ei, None, True
        if ring_entry_terminal(rc_st):
            return rc_st, ei + 1, None, self._abort(rs, rc_st, corner_abort_msg(rc_st, zname, act, self.mgr), capture_snap=(rc_st == "fault"))
        return "next", ei + 1, None, True

    def _step_edge_waypoint(self, rs: dict, ring: list, ei: int, cur: dict, did_rc: bool, c_pose, zname: str):
        ewp = ring[ei]
        if not self._motors_desired_on and not rs["tracker"].is_segment_cleaned(float(c_pose[0]), float(c_pose[1]), ewp["x"], ewp["y"]):
            self._set_clean_motors(True, rs["vacuum"], rs["brush"], reason=f"edge {zname}")
        self._check_rearm_clean_motors(cur, rs["vacuum"], rs["brush"], at_wp_start=True)
        count_step_once(rs, (zname, "edge", id(ring), ei), 1)
        with self.lock: self.wp_index, self.active_phase, self.phase_wp_seq, self.message = rs["step_done"], "edge", ei, f"Edging {zname} ({rs['step_done']}/{rs['total_steps']})"
        if (act := ewp.get("action")) in ("rotate", "reverse"):
            return self._step_edge_corner_wp(rs, act, ewp, ei, len(ring), zname)
        return ("blocked", ei, ewp, True) if self._waypoint_blocked_by_live_env(ewp, clearance_m=scaled_wp_clr(self, -0.028, 0.06, 0.14)) else self._step_edge_drive(rs, ring, ei, did_rc, c_pose, zname)

    def _edge_waypoints_blocked_by_live_env_single(self, wp: dict) -> bool:
        return self._edge_waypoints_blocked_by_live_env([wp])

    def _ensure_edge_engaged(self, rs: dict, cur: dict, zname: str):
        return ensure_edge_engaged_impl(self, rs, cur, zname)

    def _prepare_edge_step(self, rs: dict, ring: list, ei: int, zname: str):
        return prepare_edge_step_impl(self, rs, ring, ei, zname)

    def _refresh_after_edge_replan(self, rs: dict, zname: str, c_pose):
        cur, is_stale = runner_fresh_status(self, force=True)
        if is_stale: return None, c_pose, self._abort(rs, "fault", f"Stopped edging {zname} (stale live state)", capture_snap=True)
        cur, ok = self._ensure_edge_engaged(rs, cur, zname); return (None, c_pose, False) if not ok else (cur, (cur.get("amcl") or cur.get("odom") or c_pose), True)

    def _apply_edge_replan_if_any(self, rs: dict, ectx: dict, ring: list, ei: int, cur: dict, zid: str, z_idx: int, zname: str, zone_poly: list, c_pose, floops: list, stripes: list):
        ring, new_zp = self._maybe_replan_edge_step(rs, ectx, ring, ei, cur, zid, z_idx, zone_poly, c_pose)
        if new_zp is None: return ring, cur, c_pose, floops, stripes, True
        if new_zp.get("_unreachable"): return [], cur, c_pose, [], [], True
        floops, stripes = new_zp.get("furniture_edge_waypoints") or [], new_zp.get("stripe_waypoints") or []
        cur, c_pose, ok = self._refresh_after_edge_replan(rs, zname, c_pose)
        return ring, cur, c_pose, floops, stripes, ok

    def _finish_edge_ring_step(self, rs, ectx, ring, ei, st, target_idx, target_wp, zname, floops, stripes, ok):
        if ok and self._driver_drift_aborted(st):
            return ring, ei, floops, stripes, self._abort(rs, "fault", f"Localization lost during {zname} edge — stopped safely", capture_snap=True)
        next_ei = self._advance_edge_index(ectx, ring, ei, st, target_idx, target_wp, zname) if ok else ei
        return ring, next_ei, floops, stripes, ok

    def _edge_ring_step(self, rs: dict, ectx: dict, ring: list, ei: int, zid: str, z_idx: int, zname: str, zone_poly: list, floops: list, stripes: list):
        cur, did_rc, ok = self._prepare_edge_step(rs, ring, ei, zname)
        if not ok: return ring, ei, floops, stripes, False
        c_pose = cur.get("amcl") or cur.get("odom") or [ring[ei]["x"], ring[ei]["y"], 0.0]
        ring, cur, c_pose, floops, stripes, ok = self._apply_edge_replan_if_any(rs, ectx, ring, ei, cur, zid, z_idx, zname, zone_poly, c_pose, floops, stripes)
        return run_achievable_edge_step(self, rs, ectx, ring, ei, cur, did_rc, c_pose, zname, floops, stripes, ok)

    def _edge_ring_step_or_cancel(self, rs, ectx, ring, ei, zid, z_idx, zname, zone_poly, floops, stripes):
        if self.cancel_ev.is_set():
            return ring, ei, floops, stripes, self._abort(rs, "cancelled", f"Cancelled edging {zname}")
        return self._edge_ring_step(rs, ectx, ring, ei, zid, z_idx, zname, zone_poly, floops, stripes)

    def _edge_ring_loop(self, rs: dict, ectx: dict, ring: list, zid: str, z_idx: int, zname: str, zone_poly: list, floops: list, stripes: list) -> tuple:
        ei, ok = 1, True
        while ei < len(ring) and ok:
            ring, ei, floops, stripes, ok = self._edge_ring_step_or_cancel(rs, ectx, ring, ei, zid, z_idx, zname, zone_poly, floops, stripes)
        return floops, stripes, ok

    def _run_edge_ring(self, rs: dict, zp: dict, z_idx: int, edge_wps: list, entry_idx: int) -> tuple:
        zid, zname, zone_poly = zp["zone_id"], zp["zone_name"], zp.get("polygon") or []
        floops, stripes = zp.get("furniture_edge_waypoints") or [], zp.get("stripe_waypoints") or []
        rs["entered_any_zone"], rs["step_done"] = True, rs["step_done"] + 1
        with self.lock:
            self.wp_index = rs["step_done"]
        self.mgr.call_driver("POST", "/internal/profile", {"profile": "edge"}, timeout=5.0)
        self._set_clean_motors(True, rs["vacuum"], rs["brush"], reason=f"edge {zname}", force=True)
        ring = _rotate_ring_to_entry(edge_wps, entry_idx)
        if entry_idx != 0:
            self._update_zone_preview_and_total(rs["zone_plans"], z_idx, zp, ring_override=ring)
        self.mgr.call_driver("POST", "/internal/diagnostics/segment_start", {"kind": "edge", "label": zname}, timeout=4.0)
        try:
            ectx = build_edge_replan_ctx(ring, zp, rs, z_idx, ReplanGuard)
            return self._edge_ring_loop(rs, ectx, ring, zid, z_idx, zname, zone_poly, floops, stripes)
        finally:
            self._end_segment_record(rs["room_metrics"])

    def _advance_edge_index(self, ectx: dict, ring: list, ei: int, st: str, target_idx: int, target_wp, zname: str) -> int:
        if st in ("next", "paused"):
            return ei if st == "paused" else target_idx
        if st != "done:4":
            ectx["consec_skips"] += 1
            self.mgr.get_logger().warning(f"Skipping {zname} edge corner {target_idx}/{len(ring) - 1} ({st}, consec_skips={ectx['consec_skips']})")
            return self._advance_after_skipped_corner(ring, target_idx)
        ectx["consec_skips"] = 0
        self._finish_corner_after_drive(ring, target_idx, target_wp, zname)
        return target_idx + 1
