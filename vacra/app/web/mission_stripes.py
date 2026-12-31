# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Furniture-loop, stripe sweep, and mission finalization mixins for CleanMissionRunner."""

import math
import time

from diagnostics import summarize_run_motion
from live_replan import ENV_SIG_UNAVAILABLE, filter_uncleaned_stripes, zone_has_newly_opened_floor
from web.config import ADDON_VERSION
from web.paths import active_paths as _ap
from web.mission_eco import pause_motors_for_replan, wp_already_passed_or_covered
from web.mission_phase_helpers import can_final_dock, next_drive_wp
from web.mission_phases import _line_start_for_wp
from web.mission_phases_helpers import count_step_once, scaled_wp_clr
from web.mission_stripes_helpers import (
    build_mission_run_record, check_stripe_pre_hazard, classify_mission_fault_code, empty_replan_candidates, ensure_dock_engaged_impl,
    ensure_stripe_engaged_impl, finalize_remap_auto_save, finalize_remap_no_save,
    finalize_remap_save_impl, finish_furn_drive_impl, furn_drive_dist, handle_stripe_fault_impl,
    handle_stripe_non_ok_impl, handle_stripe_pause_impl, handle_stripe_rotate_fault_impl, is_brush_snag_retry, is_clean_stripe_done,
    is_lane_stepover, is_remap_stack, live_pose_xy_from_status, prepare_furn_step_impl,
    publish_outcome, q_loop_failed, record_dock_failure, record_dock_success,
    run_furn_corner_impl, save_sig_if_avail, segment_brush_cleaned, should_commit_furniture,
    should_resume_motors, stripe_lookahead_step, stripe_rotate_hard_fault, stripe_rotate_needs_fault, stripe_yaw_for, try_checkpoint_mapping,
    try_commit_furniture_impl,
)
from web.replan_guard import ReplanGuard
from web.transit_replan import try_local_fl_replan, try_local_stripe_replan, zone_needs_live_replan
from web.waypoint_achievability import achievable_chain_blocked_fn, advance_stripe_to_achievable, run_achievable_furn_step


def _is_first_try(ctx: dict) -> bool:
    return ctx["rec_tries"] == 0 and not ctx.get("snag_tries")


def _cur_xy(cur: dict, wp: dict) -> tuple:
    cp = cur.get("amcl") or cur.get("odom") or [wp["x"], wp["y"], 0.0]
    return float(cp[0]), float(cp[1])


def _zone_plan_env_ver(rs: dict, z_idx: int) -> int:
    return int(rs["zone_plans"][z_idx].get("_planned_env_ver", rs.get("planned_env_ver", 0)))


def _same_stripe_run(wp: dict, run_id) -> bool:
    return wp.get("phase") != "transit_stripe" and (run_id is None or wp.get("run_id") is None or wp.get("run_id") == run_id)


def _stripe_lookahead_wps(stripes: list, idx: int, max_wps: int = 6) -> list:
    out, run_id = [], (stripes[idx].get("run_id") if idx < len(stripes) else None)
    i, cont = idx, True
    while i < len(stripes) and cont:
        cont, i = stripe_lookahead_step(out, stripes[i], run_id, max_wps, _same_stripe_run), i + 1
    return out


def _classify_fault_code(final_state: str, final_msg: str, wheel_drops: bool, cliff_active: bool = False):
    return classify_mission_fault_code(final_state, final_msg, wheel_drops, cliff_active)


class MissionStripesMixin:
    """Furniture edging, stripe sweep execution, and mission finalization."""

    def _eval_opened_trigger(self, guard: ReplanGuard, cur_env: int, pose_xy: tuple, wps: list, zone_poly, tracker):
        ap = _ap(); opened = guard.eval_zone_opened(cur_env, pose_xy, ap["map_pgm"], ap["live_env_pgm"], lambda: zone_has_newly_opened_floor(ap["map_pgm"], ap["live_env_pgm"], zone_poly, self.mgr.meta, tracker=tracker))
        return (False, (float(wps[0]["x"]), float(wps[0]["y"]))) if opened else (None, None)

    def _eval_replan_trigger(self, guard: ReplanGuard, cur_env: int, pose_xy: tuple, wps: list, clearance_m: float, zone_poly, tracker):
        if not wps:
            return None, None
        blk_wp = self._first_blocked_wp(wps, clearance_m=clearance_m)
        if blk_wp is None:
            return self._eval_opened_trigger(guard, cur_env, pose_xy, wps, zone_poly, tracker)
        txy = (float(blk_wp["x"]), float(blk_wp["y"]))
        return (True, txy) if guard.can_replan_blocked(cur_env, pose_xy, txy) else (None, None)

    def _full_fl_replan(self, rs: dict, fctx: dict, zid: str, zname: str, z_idx: int, cur_env: int, sig, guard, pose_xy: tuple, blocked: bool, target_xy: tuple):
        pause_motors_for_replan(self, rs)
        new_fl, new_st, _ = self._maybe_replan_furniture_live(zid, zname, cur_env, guard.plan_env_ver, pose_xy, rs["tracker"], rs["zone_plans"], z_idx, rs["step_done"])
        guard.record_result(cur_env, pose_xy, target_xy, accepted=(new_fl is not None), blocked=blocked)
        if new_fl is None:
            return None, None
        save_sig_if_avail(rs, z_idx, sig, ENV_SIG_UNAVAILABLE)
        with self.lock:
            rs["total_steps"] = self.wp_total
        fctx.update({"fl_idx": 0, "f_base": 0})
        return new_fl, new_st

    def _fl_replan_needed(self, rs: dict, guard: ReplanGuard, cur_env: int, z_idx: int):
        ap = _ap(); needed, sig = zone_needs_live_replan(rs["zone_plans"][z_idx], cur_env, guard.plan_env_ver, ap["map_pgm"], ap["live_env_pgm"], getattr(self.mgr, "meta", None))
        if not needed:
            guard.plan_env_ver = cur_env
            return None
        return sig

    def _fl_replan_blocked_xy(self, rs: dict, fctx: dict, fl: list, w_idx: int, cur: dict, z_idx: int, zone_poly):
        cur_env, guard = int(cur.get("live_env_version") or 0), fctx["guard"]
        if not self._stripe_replan_due(fl[w_idx], cur_env, guard):
            return None
        sig = self._fl_replan_needed(rs, guard, cur_env, z_idx)
        if sig is None:
            return None
        pose_xy = _cur_xy(cur, fl[w_idx])
        blocked, target_xy = self._eval_replan_trigger(guard, cur_env, pose_xy, fl[w_idx : w_idx + 8], scaled_wp_clr(self, -0.068, 0.05, 0.10), zone_poly, rs.get("tracker"))
        return (cur_env, sig, guard, pose_xy, blocked, target_xy) if blocked is not None else None

    def _maybe_replan_fl_step(self, rs: dict, fctx: dict, fl: list, w_idx: int, cur: dict, zid: str, zname: str, z_idx: int, zone_poly):
        info = self._fl_replan_blocked_xy(rs, fctx, fl, w_idx, cur, z_idx, zone_poly)
        if info is None:
            return None, None
        cur_env, sig, guard, pose_xy, blocked, target_xy = info
        if try_local_fl_replan(self, rs, fl, w_idx, fctx["fl_idx"], z_idx, zone_poly, pose_xy, blocked=blocked, cur_env=cur_env, guard=guard, target_xy=target_xy, active_floops=fctx.get("floops")):
            return None, None
        return self._full_fl_replan(rs, fctx, zid, zname, z_idx, cur_env, sig, guard, pose_xy, blocked, target_xy)

    def _run_fl_loops_inner(self, rs: dict, fctx: dict, floops: list, stripes: list, zid: str, zname: str, z_idx: int, zone_poly) -> tuple:
        ok = True
        while ok and fctx["fl_idx"] < len(floops):
            floops, stripes, ok = self._run_one_furniture_loop(rs, fctx, floops, stripes, zid, zname, z_idx, zone_poly)
        return stripes, ok

    def _run_furniture_loops(self, rs: dict, zp: dict, z_idx: int, floops: list, stripes: list) -> tuple:
        if not floops:
            return stripes, True
        zid, zname, zone_poly = zp["zone_id"], zp["zone_name"], zp.get("polygon") or []
        self.mgr.call_driver("POST", "/internal/profile", {"profile": "edge"}, timeout=5.0)
        self.mgr.call_driver("POST", "/internal/diagnostics/segment_start", {"kind": "edge", "label": f"{zname}_furniture"}, timeout=4.0)
        try:
            fctx = {"f_base": 0, "fl_idx": 0, "guard": ReplanGuard("furniture", plan_env_ver=_zone_plan_env_ver(rs, z_idx))}
            return self._run_fl_loops_inner(rs, fctx, floops, stripes, zid, zname, z_idx, zone_poly)
        finally:
            self._end_segment_record(rs["room_metrics"])

    def _prepare_furniture_step(self, rs: dict, wp: dict, zname: str):
        return prepare_furn_step_impl(self, rs, wp, zname)

    def _step_one_fl_wp(self, rs: dict, fctx: dict, fl: list, w_idx: int, zid: str, zname: str, z_idx: int, zone_poly):
        if self.cancel_ev.is_set():
            return None, None, w_idx, self._abort(rs, "cancelled", f"Cancelled edging furniture in {zname}")
        cur, did_rc, ok = self._prepare_furniture_step(rs, fl[w_idx], zname)
        if not ok:
            return None, None, w_idx, False
        new_fl, new_st = self._maybe_replan_fl_step(rs, fctx, fl, w_idx, cur, zid, zname, z_idx, zone_poly)
        if new_fl is not None:
            return new_fl, new_st, w_idx, True
        return run_achievable_furn_step(self, rs, fctx, fl, w_idx, cur, did_rc, zname)

    def _run_one_fl_finish(self, fctx: dict, fl: list, floops: list, stripes: list, new_fl, new_st, ok: bool) -> tuple:
        if not ok:
            return floops, stripes, False
        if new_fl is not None:
            return new_fl, new_st, True
        fctx["f_base"], fctx["fl_idx"] = fctx["f_base"] + len(fl), fctx["fl_idx"] + 1
        return floops, stripes, True

    def _run_one_furniture_loop(self, rs: dict, fctx: dict, floops: list, stripes: list, zid: str, zname: str, z_idx: int, zone_poly):
        fl, fctx["floops"], w_idx, new_fl, new_st, ok = floops[fctx["fl_idx"]], floops, 0, None, None, True
        while w_idx < len(fl) and ok and new_fl is None:
            new_fl, new_st, w_idx, ok = self._step_one_fl_wp(rs, fctx, fl, w_idx, zid, zname, z_idx, zone_poly)
        return self._run_one_fl_finish(fctx, fl, floops, stripes, new_fl, new_st, ok)

    def _exec_furniture_corner(self, rs: dict, wpt: dict, w_idx: int, zname: str):
        return run_furn_corner_impl(self, rs, wpt, w_idx, zname)

    def _exec_furniture_wp(self, rs: dict, fl: list, w_idx: int, f_base: int, cur: dict, did_rc: bool, zname: str):
        wpt, c_pose = fl[w_idx], (cur.get("amcl") or cur.get("odom") or [fl[w_idx]["x"], fl[w_idx]["y"], 0.0])
        if should_resume_motors(self, rs["tracker"], c_pose, wpt):
            self._set_clean_motors(True, rs["vacuum"], rs["brush"], reason=f"furniture {zname}")
        self._check_rearm_clean_motors(cur, rs["vacuum"], rs["brush"], at_wp_start=True)
        count_step_once(rs, (zname, "furn", id(fl), w_idx), 1)
        with self.lock:
            self.wp_index, self.active_phase, self.phase_wp_seq, self.message = rs["step_done"], "furniture", f_base + w_idx, f"Edging {zname} furniture ({rs['step_done']}/{rs['total_steps']})"
        return self._exec_furniture_corner(rs, wpt, w_idx, zname) if wpt.get("action") in ("rotate", "reverse") else self._exec_furniture_drive(rs, fl, w_idx, c_pose, did_rc, zname)

    def _furn_drive_pre_skip(self, fl: list, t_idx: int, tw: dict, end_corner: bool, c_pose, tracker, zname: str):
        if self._waypoint_blocked_by_live_env(tw, clearance_m=scaled_wp_clr(self, -0.018, 0.07, 0.15)):
            return self._advance_after_skipped_corner(fl, t_idx)
        if (not end_corner) and wp_already_passed_or_covered(c_pose, tw, next_drive_wp(fl, t_idx + 1), tracker, is_corner=False):
            self.mgr.get_logger().info(f"[EDGE_WP_SKIP_PASSED] Skipping passed/covered {zname} furniture wp ({tw['x']:.2f},{tw['y']:.2f})")
            return t_idx + 1
        return None

    def _finish_furn_drive(self, rs: dict, fl: list, w_idx: int, t_idx: int, tw: dict, st: str, ok: bool, zname: str):
        return finish_furn_drive_impl(self, rs, fl, w_idx, t_idx, tw, st, ok, zname)

    def _exec_furniture_drive(self, rs: dict, fl: list, w_idx: int, c_pose, did_rc: bool, zname: str):
        bfn = achievable_chain_blocked_fn(self, c_pose, scaled_wp_clr(self, -0.018, 0.07, 0.15), scaled_wp_clr(self, -0.048, 0.07, 0.12))
        t_idx, via, end_corner = self._chain_straight_drive_run(fl, w_idx, blocked_fn=bfn)
        tw = fl[t_idx]
        if t_idx > w_idx and count_step_once(rs, (zname, "furn_chain", id(fl), w_idx, t_idx), t_idx - w_idx):
            with self.lock:
                self.wp_index, self.message = rs["step_done"], f"Edging {zname} furniture ({rs['step_done']}/{rs['total_steps']})"
        skip_to = self._furn_drive_pre_skip(fl, t_idx, tw, end_corner, c_pose, rs["tracker"], zname)
        if skip_to is not None:
            return skip_to, True
        fl_line = _line_start_for_wp(fl, w_idx, tw, did_rc)
        st, ok = self._send_edge_goal_with_retry(rs, tw, fl_line, via, furn_drive_dist(tw, fl_line, c_pose), f"{zname} furniture", f"edging {zname} furniture", mid_goal=(not end_corner), chain_wps=fl[w_idx : t_idx + 1])
        return self._finish_furn_drive(rs, fl, w_idx, t_idx, tw, st, ok, zname)

    def _stripe_iter_after_recharge(self, rs, ctx, stripes, zid, zname, z_idx, zone_poly, cur, did_rc):
        new_st = self._maybe_stripe_replan(rs, ctx, stripes, zid, zname, z_idx, zone_poly, cur)
        if ctx.get("abort_state"):
            return None, False
        return (new_st, True) if new_st is not None else (stripes, self._exec_stripe_step(rs, ctx, stripes, z_idx, zname, cur, did_rc))

    def _step_stripe_loop_iter(self, rs: dict, ctx: dict, stripes: list, zid: str, zname: str, z_idx: int, zone_poly):
        from web.mission_phase_helpers import runner_fresh_status
        if self.cancel_ev.is_set():
            return None, self._abort(rs, "cancelled", f"Cancelled in {zname} ({rs['step_done']}/{rs['total_steps']})")
        cur, is_stale = runner_fresh_status(self, force=False)
        if is_stale:
            return None, self._abort(rs, "fault", f"Stopped during {zname} (stale live state)", capture_snap=True)
        if not check_stripe_pre_hazard(self, rs, cur, zname):
            return None, False
        ok, did_rc, cur = self._check_recharge_and_resume(rs, cur, stripes[ctx["idx"]], zname, "stripes", zname, "clean")
        if not ok:
            return None, False
        return self._stripe_iter_after_recharge(rs, ctx, stripes, zid, zname, z_idx, zone_poly, cur, did_rc)

    def _run_zone_stripes_loop(self, rs: dict, ctx: dict, stripes: list, zid: str, zname: str, z_idx: int, zone_poly) -> bool:
        ok = True
        while ok and ctx["idx"] < len(stripes):
            stripes, ok = self._step_stripe_loop_iter(rs, ctx, stripes, zid, zname, z_idx, zone_poly)
        return ok

    def _run_zone_stripes(self, rs: dict, zp: dict, z_idx: int, stripes: list) -> bool:
        if not stripes:
            return True
        zid, zname, zone_poly = zp["zone_id"], zp["zone_name"], zp.get("polygon") or []
        self.mgr.call_driver("POST", "/internal/profile", {"profile": "clean"}, timeout=5.0)
        self.mgr.call_driver("POST", "/internal/diagnostics/segment_start", {"kind": "stripes", "label": zname}, timeout=4.0)
        try:
            ctx = {"consec_fail": 0, "rec_tries": 0, "idx": 0, "guard": ReplanGuard("stripe", plan_env_ver=_zone_plan_env_ver(rs, z_idx))}
            return self._run_zone_stripes_loop(rs, ctx, stripes, zid, zname, z_idx, zone_poly)
        finally:
            self._end_segment_record(rs["room_metrics"])

    def _stripe_replan_due(self, wp: dict, cur_env: int, guard: ReplanGuard) -> bool:
        return wp.get("action", "drive") == "drive" and guard.has_new_env(cur_env)

    def _abort_reopened_loop(self, rs: dict, ctx: dict, q_st: str, zname: str) -> bool:
        ctx["abort_state"] = q_st
        if not rs.get("final_state") or rs["final_state"] == "done":
            self._abort(rs, q_st, f"Stopped during reopened edge loop in {zname} ({q_st})", capture_snap=(q_st == "fault"))
        return False

    def _run_reopened_loops(self, rs: dict, ctx: dict, guard: ReplanGuard, new_fl: list, zname: str) -> bool:
        if not new_fl:
            return True
        q_st = self._run_quick_edge_loops(new_fl, zname, rs["tracker"], rs["vacuum"], rs["brush"], rs=rs, on_loop_done=guard.mark_extra_loop_done)
        return self._abort_reopened_loop(rs, ctx, q_st, zname) if q_loop_failed(q_st) else True

    def _reject_empty_proactive_replan(self, blocked: bool, rem_st, new_fl, stripes: list, idx: int, tracker, pose_xy: tuple, zname: str) -> bool:
        from web.mission_replan_helpers import reject_collapsed_stripe_replan
        return reject_collapsed_stripe_replan(self, blocked, rem_st, new_fl, stripes, idx, tracker, pose_xy, zname, empty_replan_candidates, filter_uncleaned_stripes, scaled_wp_clr(self, 0.012, 0.09, 0.18))

    def _stripe_replan_info(self, rs: dict, ctx: dict, stripes: list, z_idx: int, zone_poly, cur: dict):
        wp, cur_env, guard = stripes[ctx["idx"]], int(cur.get("live_env_version") or 0), ctx["guard"]
        if not self._stripe_replan_due(wp, cur_env, guard):
            return None
        sig = self._fl_replan_needed(rs, guard, cur_env, z_idx)
        if sig is None:
            return None
        pose_xy = _cur_xy(cur, wp)
        blocked, target_xy = self._eval_replan_trigger(guard, cur_env, pose_xy, _stripe_lookahead_wps(stripes, ctx["idx"], max_wps=6), scaled_wp_clr(self, 0.012, 0.09, 0.18), zone_poly, rs.get("tracker"))
        return (cur_env, sig, guard, pose_xy, blocked, target_xy) if blocked is not None else None

    def _maybe_stripe_replan(self, rs: dict, ctx: dict, stripes: list, zid: str, zname: str, z_idx: int, zone_poly, cur: dict):
        info = self._stripe_replan_info(rs, ctx, stripes, z_idx, zone_poly, cur)
        if info is None:
            return None
        cur_env, sig, guard, pose_xy, blocked, target_xy = info
        patched = try_local_stripe_replan(self, rs, ctx, stripes, z_idx, zone_poly, pose_xy, cur_env, blocked, sig, guard, target_xy)
        return patched if patched is not None else self._full_stripe_replan(rs, ctx, stripes, zid, zname, z_idx, pose_xy, cur_env, blocked, sig, guard, target_xy)

    def _full_stripe_replan(self, rs: dict, ctx: dict, stripes: list, zid: str, zname: str, z_idx: int, pose_xy: tuple, cur_env: int, blocked: bool, sig, guard, target_xy: tuple):
        pause_motors_for_replan(self, rs)
        rem_st, new_fl, _ = self._maybe_replan_stripes_live(
            zid, zname, cur_env, guard.plan_env_ver, pose_xy, rs["tracker"], rs["zone_plans"], z_idx, rs["step_done"],
            filter_floops_fn=guard.filter_new_extra_loops,
            reject_fn=lambda rs_l, nf_l: self._reject_empty_proactive_replan(blocked, rs_l, nf_l, stripes, ctx["idx"], rs["tracker"], pose_xy, zname),
        )
        if rem_st is not None:
            save_sig_if_avail(rs, z_idx, sig, ENV_SIG_UNAVAILABLE)
        guard.record_result(cur_env, pose_xy, target_xy, accepted=(rem_st is not None), blocked=blocked)
        if rem_st is None:
            return None
        ctx["idx"] = 0
        with self.lock:
            rs["total_steps"] = self.wp_total
        return rem_st if self._run_reopened_loops(rs, ctx, guard, new_fl, zname) else None

    def _set_stripe_msg(self, rs: dict, ctx: dict, zname: str) -> None:
        with self.lock:
            self.wp_index, self.active_phase, self.phase_wp_seq = rs["step_done"], "stripe", ctx["idx"]
            self.message = f"Cleaning {zname} ({rs['step_done']}/{rs['total_steps']})"

    def _prep_stripe_motors_and_idx(self, rs: dict, ctx: dict, wp: dict, z_idx: int, zname: str, cur: dict, seq_id: int = 0):
        cp = _cur_xy(cur, wp)
        if should_resume_motors(self, rs["tracker"], cp, wp):
            self._set_clean_motors(True, rs["vacuum"], rs["brush"], reason=f"clean {zname}", force=(z_idx == 0 and ctx["idx"] == 0))
        self._check_rearm_clean_motors(cur, rs["vacuum"], rs["brush"], at_wp_start=True)
        if _is_first_try(ctx):
            count_step_once(rs, (zname, "stripe", seq_id, ctx["idx"]), 1)
        self._set_stripe_msg(rs, ctx, zname)

    def _live_pose_xy(self):
        live = self.mgr.get_live_state()
        return None if (isinstance(live, dict) and live.get("stale")) else live_pose_xy_from_status(live.get("status") if isinstance(live, dict) else {})

    def _stripe_wp_cleaned_ok(self, tracker, wp: dict, max_dist_m: float, min_ratio: float) -> bool:
        xy = self._live_pose_xy()
        return xy is not None and math.hypot(float(wp["x"]) - xy[0], float(wp["y"]) - xy[1]) <= max_dist_m and segment_brush_cleaned(tracker, xy[0], xy[1], float(wp["x"]), float(wp["y"]), yaw=wp.get("yaw"), min_ratio=min_ratio)

    def _stripe_wp_cleaned_near(self, tracker, wp: dict, max_dist_m: float, min_ratio: float) -> bool:
        if tracker is None or wp.get("phase") != "stripe":
            return False
        return self._stripe_wp_cleaned_ok(tracker, wp, max_dist_m, min_ratio)

    @staticmethod
    def _stripe_seg_yaw(wp: dict, line_s):
        if wp.get("phase") != "stripe" or line_s is None:
            return None
        dx, dy = float(wp["x"]) - float(line_s[0]), float(wp["y"]) - float(line_s[1])
        return math.atan2(dy, dx) if math.hypot(dx, dy) >= 0.05 else None

    def _stripe_retry_cleaned_ok(self, tracker, wp: dict, is_stepover: bool) -> bool: return (not is_stepover) and self._stripe_wp_cleaned_near(tracker, wp, 0.22, 0.95)

    def _retry_stripe_via_live_map(self, rs: dict, wp: dict, st: str, timeout_s: float, zname: str, idx: int, mid_goal: bool, is_stepover: bool = False) -> str:
        from web.mission_phase_helpers import runner_fresh_status
        live_st, is_stale = runner_fresh_status(self, force=False)
        if is_stale: return "fault"
        if self._stripe_retry_cleaned_ok(rs["tracker"], wp, is_stepover):
            self.mgr.get_logger().info(f"[STRIPE_ALREADY_CLEANED] Skipping retry for {zname} stripe {idx + 1} (area already covered)")
            return "done:4"
        if not self._should_retry_edge_waypoint_via_live_map(wp, st, str(live_st.get("last_error") or "")): return st
        self.mgr.get_logger().info(f"[STRIPE_REPLAN_ORIGINAL] Retrying {zname} stripe {idx + 1} via live map")
        self.mgr.send_nav_goal(wp["x"], wp["y"], wp["yaw"], has_yaw=False, line_start=None, mid_goal=mid_goal)
        return self._wait_nav_done(timeout_s=timeout_s, tracker=rs["tracker"], allow_eco=True, vacuum=rs["vacuum"], brush=rs["brush"], goal_xy=(wp["x"], wp["y"]), early_clean_ok=False)

    def _send_stripe_goal_with_live_retry(self, rs: dict, wp: dict, line_s, via, timeout_s: float, zname: str, idx: int, mid_goal: bool = False, chain_wps: list = None, is_stepover: bool = False) -> str:
        self.mgr.send_nav_goal(wp["x"], wp["y"], wp["yaw"], has_yaw=False, line_start=line_s, via_points=via, mid_goal=mid_goal)
        st = self._wait_nav_done(timeout_s=timeout_s, tracker=rs["tracker"], allow_eco=True, vacuum=rs["vacuum"], brush=rs["brush"], goal_xy=(wp["x"], wp["y"]), chain_wps=chain_wps, early_clean_ok=(wp.get("phase") == "stripe" and line_s is not None), goal_yaw=self._stripe_seg_yaw(wp, line_s), is_corner=is_stepover)
        return st if (is_clean_stripe_done(st) or line_s is None) else self._retry_stripe_via_live_map(rs, wp, st, timeout_s, zname, idx, mid_goal, is_stepover=is_stepover)

    def _stripe_stepover_flag(self, stripes: list, t_idx: int, line_s, tracker) -> bool:
        ls = line_s if line_s is not None else self._live_pose_xy()
        return is_lane_stepover(stripes, t_idx, ls, stripe_yaw_for(stripes[t_idx], ls, self._stripe_seg_yaw), tracker=tracker)

    def _skip_orphan_stripe_rotate(self, stripes: list, idx: int, cur: dict, tracker) -> bool:
        if idx + 1 >= len(stripes) or stripes[idx + 1].get("action", "drive") != "drive":
            return False
        t_idx, _, _ = self._chain_straight_drive_run(stripes, idx + 1, blocked_fn=lambda w: self._waypoint_blocked_by_live_env(w, clearance_m=scaled_wp_clr(self, 0.012, 0.09, 0.18)))
        return (not self._stripe_stepover_flag(stripes, t_idx, (stripes[idx]["x"], stripes[idx]["y"]), tracker)) and self._short_stripe_stub_cleaned(cur, stripes[t_idx], tracker)

    def _short_stripe_stub_cleaned(self, cur: dict, tw: dict, tracker, is_stepover: bool = False) -> bool: return (not is_stepover) and self._stripe_wp_cleaned_near(tracker, tw, 0.45, 0.96)

    def _advance_stripe_skip(self, ctx: dict, next_i: int, log_msg: str = "") -> bool:
        if log_msg:
            self.mgr.get_logger().info(log_msg)
        ctx["rec_tries"], ctx["snag_tries"], ctx["idx"] = 0, 0, next_i
        return True

    def _bump_stripe_chain_step(self, rs: dict, ctx: dict, idx: int, t_idx: int, zname: str, seq_id: int = 0):
        if t_idx > idx and _is_first_try(ctx) and count_step_once(rs, (zname, "stripe_chain", seq_id, idx, t_idx), t_idx - idx):
            with self.lock:
                self.wp_index, self.message = rs["step_done"], f"Cleaning {zname} ({rs['step_done']}/{rs['total_steps']})"

    def _exec_stripe_drive_chain(self, rs: dict, ctx: dict, stripes: list, idx: int, zname: str, cur: dict, did_rc: bool) -> bool:
        bfn = achievable_chain_blocked_fn(self, _cur_xy(cur, stripes[idx]), scaled_wp_clr(self, 0.012, 0.09, 0.18), scaled_wp_clr(self, -0.018, 0.10, 0.15))
        t_idx, via, _ = self._chain_straight_drive_run(stripes, idx, blocked_fn=bfn)
        tw = stripes[t_idx]
        self._bump_stripe_chain_step(rs, ctx, idx, t_idx, zname, seq_id=id(stripes))
        line_s = None if (did_rc or idx == 0) else (stripes[idx - 1]["x"], stripes[idx - 1]["y"])
        stepover = self._stripe_stepover_flag(stripes, t_idx, line_s, rs["tracker"])
        if self._short_stripe_stub_cleaned(cur, tw, rs["tracker"], is_stepover=stepover):
            return self._advance_stripe_skip(ctx, t_idx + 1, f"[STRIPE_SKIP_CLEANED] Skipping short already-cleaned stub in {zname} ({idx + 1}..{t_idx + 1})")
        sd = math.hypot(tw["x"] - line_s[0], tw["y"] - line_s[1]) if line_s else 2.0
        st = self._send_stripe_goal_with_live_retry(rs, tw, line_s, via, max(75.0, min(240.0, sd * 18.0 + 35.0)), zname, t_idx, mid_goal=False, chain_wps=stripes[idx : t_idx + 1], is_stepover=stepover)
        return self._handle_stripe_result(rs, ctx, st, len(stripes), zname, next_idx=t_idx + 1)

    def _exec_stripe_step(self, rs: dict, ctx: dict, stripes: list, z_idx: int, zname: str, cur: dict, did_rc: bool) -> bool:
        if not ensure_stripe_engaged_impl(self, rs, cur, ctx["idx"], zname): return False
        idx, did_rc = advance_stripe_to_achievable(self, rs, ctx, stripes, cur, did_rc, zname)
        if idx >= len(stripes): return True
        wp = stripes[idx]
        self._prep_stripe_motors_and_idx(rs, ctx, wp, z_idx, zname, cur, seq_id=id(stripes))
        return self._exec_stripe_rotate(rs, ctx, stripes, wp, cur, zname) if wp.get("action") == "rotate" else self._exec_stripe_drive_chain(rs, ctx, stripes, idx, zname, cur, did_rc)

    def _handle_stripe_rotate_fault(self, rs: dict, ctx: dict, zname: str) -> bool: return handle_stripe_rotate_fault_impl(self, rs, ctx, zname)
    def _keep_motors_after_rotate(self, rs: dict) -> bool: return self._motors_desired_on or not (rs["vacuum"] or rs["brush"])

    def _post_rotate_stop_check(self, rs: dict, zname: str, rr=None, cur_after=None, is_stale: bool = False):
        if self.cancel_ev.is_set():
            return self._abort(rs, "cancelled", f"Stopped during {zname} (cancelled)")
        if stripe_rotate_hard_fault(rr, cur_after, is_stale=is_stale):
            return None
        return handle_stripe_pause_impl(self, rs, zname) if self.pause_ev.is_set() else None

    def _exec_stripe_rotate(self, rs: dict, ctx: dict, stripes: list, wp: dict, cur: dict, zname: str) -> bool:
        from web.mission_phase_helpers import should_skip_stripe_rotate
        if should_skip_stripe_rotate(self, stripes, ctx["idx"], cur, rs["tracker"]):
            return self._advance_stripe_skip(ctx, ctx["idx"] + 1)
        rr = self.mgr.call_driver("POST", "/internal/rotate", {"yaw": wp["yaw"], "wait_scan": True}, timeout=28.0)
        live_after = self.mgr.get_live_state(force=True)
        cur_after, stale_after = live_after["status"], bool(live_after.get("stale"))
        if not stale_after: self._record_tracker_from_status(rs["tracker"], cur_after, self._keep_motors_after_rotate(rs))
        stopped = self._post_rotate_stop_check(rs, zname, rr, cur_after, is_stale=stale_after)
        if stopped is not None:
            return stopped
        if stripe_rotate_needs_fault(rr, cur_after, is_stale=stale_after):
            return self._handle_stripe_rotate_fault(rs, ctx, zname)
        ctx["rec_tries"], ctx["snag_tries"], ctx["idx"] = 0, 0, ctx["idx"] + 1
        return True

    def _handle_stripe_fault(self, rs: dict, ctx: dict, zname: str) -> bool:
        return handle_stripe_fault_impl(self, rs, ctx, zname)

    def _handle_stripe_non_ok(self, rs: dict, ctx: dict, st: str, adv: int, zname: str) -> bool:
        return handle_stripe_non_ok_impl(self, rs, ctx, st, adv, zname)

    def _handle_stripe_result(self, rs: dict, ctx: dict, st: str, total_len: int, zname: str, next_idx: int = None) -> bool:
        adv = min(next_idx if next_idx is not None else (ctx["idx"] + 1), total_len)
        if st == "done:4":
            ctx.update({"consec_fail": 0, "rec_tries": 0, "snag_tries": 0, "idx": adv})
            return True
        if is_brush_snag_retry(st, ctx):
            ctx["snag_tries"] = int(ctx.get("snag_tries", 0)) + 1
            self.mgr.get_logger().warning(f"[BRUSH_STALL] Retrying {zname} stripe {ctx['idx'] + 1} with brush suppressed (vacuum ON)")
            return True
        return self._handle_stripe_non_ok(rs, ctx, st, adv, zname)

    def _checkpoint_and_handle_fault(self, rs: dict, fault_code, mission_info: dict):
        did_ckpt = is_remap_stack(rs, self.mgr) and self.mgr.is_running() and hasattr(self.mgr, "checkpoint_mapping") and try_checkpoint_mapping(self.mgr)
        if rs.get("preserve_remap_stack"):
            self.mgr.get_logger().error(f"[REMAP_PRESERVED] {rs['final_msg']}")
            return
        self.mgr.latch_error(fault_code, rs["final_msg"], mission_info=mission_info, room_metrics=rs["room_metrics"], snapshot=rs["fault_snapshot"], already_checkpointed=did_ckpt)

    def _save_run_and_publish(self, rs: dict, battery_end_pct: float, overall: dict, fault_code):
        if self._eco_off_since is not None:
            self._eco_off_s += max(0.0, time.monotonic() - self._eco_off_since)
            self._eco_off_since = None
        self.mgr.diag.save_run(build_mission_run_record(self, rs, battery_end_pct, overall, fault_code, ADDON_VERSION))
        self.mgr.get_logger().info(f"[MOTION_MISSION] run_id={rs['run_id']} outcome={rs['final_state']} dist={overall['distance_m']}m stops={overall['stop_count']} ({overall['stops_per_min']}/min) stopped={overall['stopped_pct']}% grade={overall['smoothness_grade']}")
        with self.lock:
            self.state, self.message = rs["final_state"], rs["final_msg"]
        publish_outcome(self, rs, fault_code, self._checkpoint_and_handle_fault)

    def _finalize_mission_run(self, rs: dict):
        self._send_motors_off_cmds()
        time.sleep(0.3)
        battery_end_pct = float(self.mgr.latest_status.get("fuel_pct") or 0.0)
        self._commit_or_clear_live_env(rs)
        self._maybe_final_dock(rs)
        if battery_end_pct <= 0.0:
            battery_end_pct = float(self.mgr.latest_status.get("fuel_pct") or 0.0)
        overall = summarize_run_motion(rs["room_metrics"])
        self.mgr.last_motion_summary = overall
        self._save_run_and_publish(rs, battery_end_pct, overall, _classify_fault_code(rs["final_state"], rs["final_msg"], bool(self.mgr.latest_status.get("wheel_drops")), bool(self.mgr.latest_status.get("cliff_active"))))

    def _try_commit_furniture(self) -> bool:
        return try_commit_furniture_impl(self.mgr)

    def _commit_or_clear_live_env(self, rs: dict):
        if rs.get("remap_mode"):
            return
        if should_commit_furniture(rs, self.mgr) and self._try_commit_furniture():
            return
        self._clear_ephemeral_live_env()

    def _finalize_remap_docked(self, rs: dict, auto_save: bool):
        finalize_remap_auto_save(self.mgr, rs) if auto_save else finalize_remap_no_save(self.mgr, rs)

    def _finalize_remap_save(self, rs: dict, docked_ok: bool, dock_msg: str = ""):
        finalize_remap_save_impl(self.mgr, rs, docked_ok, dock_msg, self._finalize_remap_docked)

    def _finish_dock_outcome(self, rs: dict, dr: dict):
        from web.mission_stripes_helpers import dock_cancelled_without_hazard, record_dock_cancelled
        if dr.get("success"):
            return record_dock_success(self.mgr, rs, self._finalize_remap_save)
        if dock_cancelled_without_hazard(self, dr):
            return record_dock_cancelled(self.mgr, rs)
        return record_dock_failure(self.mgr, rs, dr, self._finalize_remap_save)

    def _ensure_dock_engaged(self, rs: dict) -> bool:
        return ensure_dock_engaged_impl(self, rs, self._finalize_remap_save)

    def _maybe_final_dock(self, rs: dict):
        from web.config import status_hazard_active; wheel_drops = status_hazard_active(self.mgr.latest_status)
        if not can_final_dock(rs, self.cancel_ev.is_set(), wheel_drops, mgr=self.mgr):
            from web.mission_stripes_helpers import finalize_skipped_dock_impl; finalize_skipped_dock_impl(self, rs, bool(self.mgr.latest_status.get("wheel_drops")), bool(self.mgr.latest_status.get("cliff_active")))
            return
        if not self._ensure_dock_engaged(rs):
            return
        self.mgr.call_driver("POST", "/internal/profile", {"profile": "transit"}, timeout=5.0)
        self._set_msg("Returning to dock...")
        self._finish_dock_outcome(rs, self.mgr.dock_with_reconnect(context="final dock", cancel_ev=self.cancel_ev))
