# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Furniture-loop, stripe sweep, and mission finalization mixins for CleanMissionRunner."""

from datetime import datetime, timezone
import math
import time

from diagnostics import summarize_run_motion
from live_replan import ENV_SIG_UNAVAILABLE, filter_uncleaned_stripes, zone_has_newly_opened_floor
from web.config import ADDON_VERSION, LIVE_ENV_PGM, MAP_PGM
from web.mission_eco import pause_motors_for_replan, wp_already_passed_or_covered
from web.mission_phase_helpers import can_final_dock, next_drive_wp
from web.mission_phases import _line_start_for_wp
from web.replan_guard import ReplanGuard
from web.transit_replan import try_local_fl_replan, try_local_stripe_replan, zone_needs_live_replan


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
    for wp in stripes[idx:]:
        if not _same_stripe_run(wp, run_id): break
        if wp.get("action", "drive") == "drive": out.append(wp)
        if len(out) >= max_wps: break
    return out


def _classify_fault_code(final_state: str, final_msg: str, wheel_drops: bool):
    if final_state not in ("fault", "error"):
        return None
    low = final_msg.lower()
    if "wheel_drop" in low or wheel_drops:
        return "WHEEL_DROP"
    for key, code in (("uart", "UART_OFFLINE"), ("offline", "ROBOT_OFFLINE"), ("disconnected", "ROBOT_OFFLINE"), ("dock", "DOCK_FAILED")):
        if key in low:
            return code
    return "MISSION_ERROR" if final_state == "error" else "ROBOT_FAULT"


class MissionStripesMixin:
    """Furniture edging, stripe sweep execution, and mission finalization."""

    def _eval_replan_trigger(self, guard: ReplanGuard, cur_env: int, pose_xy: tuple, wps: list, clearance_m: float, zone_poly, tracker):
        if not wps:
            return None, None
        blk_wp = self._first_blocked_wp(wps, clearance_m=clearance_m)
        if blk_wp is not None:
            txy = (float(blk_wp["x"]), float(blk_wp["y"]))
            return (True, txy) if guard.can_replan_blocked(cur_env, pose_xy, txy) else (None, None)
        opened = guard.eval_zone_opened(
            cur_env, pose_xy, MAP_PGM, LIVE_ENV_PGM,
            lambda: zone_has_newly_opened_floor(MAP_PGM, LIVE_ENV_PGM, zone_poly, self.mgr.meta, tracker=tracker),
        )
        return (False, (float(wps[0]["x"]), float(wps[0]["y"]))) if opened else (None, None)

    def _full_fl_replan(self, rs: dict, fctx: dict, zid: str, zname: str, z_idx: int, cur_env: int, sig, guard, pose_xy: tuple, blocked: bool, target_xy: tuple):
        pause_motors_for_replan(self, rs)
        new_fl, new_st, _ = self._maybe_replan_furniture_live(zid, zname, cur_env, guard.plan_env_ver, pose_xy, rs["tracker"], rs["zone_plans"], z_idx, rs["step_done"])
        guard.record_result(cur_env, pose_xy, target_xy, accepted=(new_fl is not None), blocked=blocked)
        if new_fl is None: return None, None
        if sig != ENV_SIG_UNAVAILABLE: rs["zone_plans"][z_idx]["_planned_env_sig"] = sig
        with self.lock: rs["total_steps"] = self.wp_total
        fctx.update({"fl_idx": 0, "f_base": 0})
        return new_fl, new_st

    def _maybe_replan_fl_step(self, rs: dict, fctx: dict, fl: list, w_idx: int, cur: dict, zid: str, zname: str, z_idx: int, zone_poly):
        cur_env, guard = int(cur.get("live_env_version") or 0), fctx["guard"]
        if fl[w_idx].get("action", "drive") != "drive" or not guard.has_new_env(cur_env): return None, None
        needed, sig = zone_needs_live_replan(rs["zone_plans"][z_idx], cur_env, guard.plan_env_ver, MAP_PGM, LIVE_ENV_PGM, getattr(self.mgr, "meta", None))
        if not needed:
            guard.plan_env_ver = cur_env
            return None, None
        pose_xy = _cur_xy(cur, fl[w_idx])
        blocked, target_xy = self._eval_replan_trigger(guard, cur_env, pose_xy, fl[w_idx : w_idx + 8], 0.10, zone_poly, rs.get("tracker"))
        if blocked is None or try_local_fl_replan(self, rs, fl, w_idx, fctx["fl_idx"], z_idx, zone_poly, pose_xy, blocked=blocked, cur_env=cur_env, guard=guard, target_xy=target_xy, active_floops=fctx.get("floops")): return None, None
        return self._full_fl_replan(rs, fctx, zid, zname, z_idx, cur_env, sig, guard, pose_xy, blocked, target_xy)

    def _run_furniture_loops(self, rs: dict, zp: dict, z_idx: int, floops: list, stripes: list) -> tuple:
        if not floops:
            return stripes, True
        zid, zname, zone_poly = zp["zone_id"], zp["zone_name"], zp.get("polygon") or []
        self.mgr.call_driver("POST", "/internal/profile", {"profile": "edge"}, timeout=5.0)
        self.mgr.call_driver("POST", "/internal/diagnostics/segment_start", {"kind": "edge", "label": f"{zname}_furniture"}, timeout=4.0)
        try:
            fctx = {"f_base": 0, "fl_idx": 0, "guard": ReplanGuard("furniture", plan_env_ver=_zone_plan_env_ver(rs, z_idx))}
            while fctx["fl_idx"] < len(floops):
                floops, stripes, ok = self._run_one_furniture_loop(rs, fctx, floops, stripes, zid, zname, z_idx, zone_poly)
                if not ok:
                    return stripes, False
            return stripes, True
        finally:
            self._end_segment_record(rs["room_metrics"])

    def _prepare_furniture_step(self, rs: dict, wp: dict, zname: str):
        cur = self.mgr.get_live_state()["status"]
        ok, did_rc, cur = self._check_recharge_and_resume(rs, cur, wp, zname, "edge", f"{zname}_furniture", "edge")
        if not ok: return None, False, False
        if cur.get("engaged"): return cur, did_rc, True
        if not self._recover_disconnect(f"edging {zname} furniture", rearm_clean=True, vacuum=rs["vacuum"], brush=rs["brush"], profile="edge"):
            return None, False, self._abort(rs, "fault", f"Robot offline / disconnected edging {zname} furniture", capture_snap=True)
        return self.mgr.get_live_state(force=True)["status"], did_rc, True

    def _run_one_furniture_loop(self, rs: dict, fctx: dict, floops: list, stripes: list, zid: str, zname: str, z_idx: int, zone_poly):
        fl, fctx["floops"], w_idx = floops[fctx["fl_idx"]], floops, 0
        while w_idx < len(fl):
            if self.cancel_ev.is_set(): return floops, stripes, self._abort(rs, "cancelled", f"Cancelled edging furniture in {zname}")
            cur, did_rc, ok = self._prepare_furniture_step(rs, fl[w_idx], zname)
            if not ok: return floops, stripes, False
            new_fl, new_st = self._maybe_replan_fl_step(rs, fctx, fl, w_idx, cur, zid, zname, z_idx, zone_poly)
            if new_fl is not None: return new_fl, new_st, True
            w_idx, ok = self._exec_furniture_wp(rs, fl, w_idx, fctx["f_base"], cur, did_rc, zname)
            if not ok: return floops, stripes, False
        fctx["f_base"], fctx["fl_idx"] = fctx["f_base"] + len(fl), fctx["fl_idx"] + 1
        return floops, stripes, True

    def _exec_furniture_corner(self, rs: dict, wpt: dict, w_idx: int, zname: str):
        rc_st = self._run_corner_action_with_recovery(rs, wpt["action"], wpt, f"{zname} furniture", zname, profile="edge")
        if rc_st == "cancelled": return w_idx + 1, self._abort(rs, "cancelled", f"Cancelled edging furniture in {zname}")
        if rc_st == "fault": return w_idx + 1, self._abort(rs, "fault", f"Fault during {zname} furniture {wpt['action']}", capture_snap=True)
        return w_idx + 1, True

    def _exec_furniture_wp(self, rs: dict, fl: list, w_idx: int, f_base: int, cur: dict, did_rc: bool, zname: str):
        wpt = fl[w_idx]
        c_pose = cur.get("amcl") or cur.get("odom") or [wpt["x"], wpt["y"], 0.0]
        if not self._motors_desired_on and not rs["tracker"].is_segment_cleaned(float(c_pose[0]), float(c_pose[1]), wpt["x"], wpt["y"]):
            self._set_clean_motors(True, rs["vacuum"], rs["brush"], reason=f"furniture {zname}")
        self._check_rearm_clean_motors(cur, rs["vacuum"], rs["brush"], at_wp_start=True)
        rs["step_done"] += 1
        with self.lock: self.wp_index, self.active_phase, self.phase_wp_seq, self.message = rs["step_done"], "furniture", f_base + w_idx, f"Edging {zname} furniture ({rs['step_done']}/{rs['total_steps']})"
        return self._exec_furniture_corner(rs, wpt, w_idx, zname) if wpt.get("action") in ("rotate", "reverse") else self._exec_furniture_drive(rs, fl, w_idx, c_pose, did_rc, zname)

    def _furn_drive_pre_skip(self, fl: list, t_idx: int, tw: dict, end_corner: bool, c_pose, tracker, zname: str):
        if self._waypoint_blocked_by_live_env(tw, clearance_m=0.15):
            return self._advance_after_skipped_corner(fl, t_idx)
        if (not end_corner) and wp_already_passed_or_covered(c_pose, tw, next_drive_wp(fl, t_idx + 1), tracker, is_corner=False):
            self.mgr.get_logger().info(f"[EDGE_WP_SKIP_PASSED] Skipping passed/covered {zname} furniture wp ({tw['x']:.2f},{tw['y']:.2f})")
            return t_idx + 1
        return None

    def _finish_furn_drive(self, rs: dict, fl: list, t_idx: int, tw: dict, st: str, ok: bool, zname: str):
        if not ok: return t_idx + 1, False
        if self._driver_drift_aborted(st): return t_idx + 1, self._abort(rs, "fault", f"Localization lost during {zname} furniture — stopped safely", capture_snap=True)
        if st != "done:4":
            self.mgr.get_logger().warning(f"Skipping {zname} furniture corner ({st})")
            return self._advance_after_skipped_corner(fl, t_idx), True
        self._finish_corner_after_drive(fl, t_idx, tw, f"{zname} furniture")
        return t_idx + 1, True

    def _exec_furniture_drive(self, rs: dict, fl: list, w_idx: int, c_pose, did_rc: bool, zname: str):
        t_idx, via, end_corner = self._chain_straight_drive_run(fl, w_idx, blocked_fn=lambda w: self._waypoint_blocked_by_live_env(w, clearance_m=0.15))
        tw = fl[t_idx]
        if t_idx > w_idx:
            rs["step_done"] += t_idx - w_idx
            with self.lock: self.wp_index, self.message = rs["step_done"], f"Edging {zname} furniture ({rs['step_done']}/{rs['total_steps']})"
        skip_to = self._furn_drive_pre_skip(fl, t_idx, tw, end_corner, c_pose, rs["tracker"], zname)
        if skip_to is not None: return skip_to, True
        fl_line = _line_start_for_wp(fl, w_idx, tw, did_rc)
        fl_d = max(math.hypot(tw["x"] - fl_line[0], tw["y"] - fl_line[1]) if fl_line else 1.5, math.hypot(tw["x"] - float(c_pose[0]), tw["y"] - float(c_pose[1])))
        st, ok = self._send_edge_goal_with_retry(rs, tw, fl_line, via, fl_d, f"{zname} furniture", f"edging {zname} furniture", mid_goal=(not end_corner), chain_wps=fl[w_idx : t_idx + 1])
        return self._finish_furn_drive(rs, fl, t_idx, tw, st, ok, zname)

    def _step_stripe_loop_iter(self, rs: dict, ctx: dict, stripes: list, zid: str, zname: str, z_idx: int, zone_poly):
        if self.cancel_ev.is_set(): return None, self._abort(rs, "cancelled", f"Cancelled in {zname} ({rs['step_done']}/{rs['total_steps']})")
        ok, did_rc, cur = self._check_recharge_and_resume(rs, self.mgr.get_live_state()["status"], stripes[ctx["idx"]], zname, "stripes", zname, "clean")
        if not ok: return None, False
        new_st = self._maybe_stripe_replan(rs, ctx, stripes, zid, zname, z_idx, zone_poly, cur)
        if ctx.get("abort_state"): return None, False
        if new_st is not None: return new_st, True
        return stripes, self._exec_stripe_step(rs, ctx, stripes, z_idx, zname, cur, did_rc)

    def _run_zone_stripes(self, rs: dict, zp: dict, z_idx: int, stripes: list) -> bool:
        if not stripes: return True
        zid, zname, zone_poly = zp["zone_id"], zp["zone_name"], zp.get("polygon") or []
        self.mgr.call_driver("POST", "/internal/profile", {"profile": "clean"}, timeout=5.0)
        self.mgr.call_driver("POST", "/internal/diagnostics/segment_start", {"kind": "stripes", "label": zname}, timeout=4.0)
        try:
            ctx = {"consec_fail": 0, "rec_tries": 0, "idx": 0, "guard": ReplanGuard("stripe", plan_env_ver=_zone_plan_env_ver(rs, z_idx))}
            while ctx["idx"] < len(stripes):
                stripes, ok = self._step_stripe_loop_iter(rs, ctx, stripes, zid, zname, z_idx, zone_poly)
                if not ok: return False
            return True
        finally:
            self._end_segment_record(rs["room_metrics"])

    def _stripe_replan_due(self, wp: dict, cur_env: int, guard: ReplanGuard) -> bool:
        return wp.get("action", "drive") == "drive" and guard.has_new_env(cur_env)

    def _run_reopened_loops(self, rs: dict, ctx: dict, guard: ReplanGuard, new_fl: list, zname: str) -> bool:
        if not new_fl:
            return True
        q_st = self._run_quick_edge_loops(
            new_fl, zname, rs["tracker"], rs["vacuum"], rs["brush"],
            rs=rs, on_loop_done=guard.mark_extra_loop_done,
        )
        if q_st in ("cancelled", "fault", "partial_low_batt", "error"):
            ctx["abort_state"] = q_st
            if not rs.get("final_state") or rs["final_state"] == "done":
                self._abort(rs, q_st, f"Stopped during reopened edge loop in {zname} ({q_st})", capture_snap=(q_st == "fault"))
            return False
        return True

    def _reject_empty_proactive_replan(self, blocked: bool, rem_st, new_fl, stripes: list, idx: int, tracker, pose_xy: tuple, zname: str) -> bool:
        if blocked or rem_st is None or len(rem_st) > 0 or new_fl:
            return False
        if not filter_uncleaned_stripes(stripes[idx:], tracker, pose_xy):
            return False
        self.mgr.get_logger().info(f"[LIVE_REMAP_REPLAN] Ignoring empty proactive stripe replan for {zname}; keeping remaining uncleaned stripes")
        return True

    def _maybe_stripe_replan(self, rs: dict, ctx: dict, stripes: list, zid: str, zname: str, z_idx: int, zone_poly, cur: dict):
        wp, cur_env, guard = stripes[ctx["idx"]], int(cur.get("live_env_version") or 0), ctx["guard"]
        if not self._stripe_replan_due(wp, cur_env, guard):
            return None
        needed, sig = zone_needs_live_replan(rs["zone_plans"][z_idx], cur_env, guard.plan_env_ver, MAP_PGM, LIVE_ENV_PGM, getattr(self.mgr, "meta", None))
        if not needed:
            guard.plan_env_ver = cur_env
            return None
        pose_xy = _cur_xy(cur, wp)
        blocked, target_xy = self._eval_replan_trigger(guard, cur_env, pose_xy, _stripe_lookahead_wps(stripes, ctx["idx"], max_wps=6), 0.18, zone_poly, rs.get("tracker"))
        if blocked is None:
            return None
        patched = try_local_stripe_replan(self, rs, ctx, stripes, z_idx, zone_poly, pose_xy, cur_env, blocked, sig, guard, target_xy)
        return patched if patched is not None else self._full_stripe_replan(rs, ctx, stripes, zid, zname, z_idx, pose_xy, cur_env, blocked, sig, guard, target_xy)

    def _full_stripe_replan(self, rs: dict, ctx: dict, stripes: list, zid: str, zname: str, z_idx: int, pose_xy: tuple, cur_env: int, blocked: bool, sig, guard, target_xy: tuple):
        pause_motors_for_replan(self, rs)
        rem_st, new_fl, _ = self._maybe_replan_stripes_live(
            zid, zname, cur_env, guard.plan_env_ver, pose_xy, rs["tracker"], rs["zone_plans"], z_idx, rs["step_done"],
            filter_floops_fn=guard.filter_new_extra_loops,
            reject_fn=lambda rs_l, nf_l: self._reject_empty_proactive_replan(blocked, rs_l, nf_l, stripes, ctx["idx"], rs["tracker"], pose_xy, zname),
        )
        if rem_st is not None and sig != ENV_SIG_UNAVAILABLE:
            rs["zone_plans"][z_idx]["_planned_env_sig"] = sig
        guard.record_result(cur_env, pose_xy, target_xy, accepted=(rem_st is not None), blocked=blocked)
        if rem_st is None:
            return None
        ctx["idx"] = 0
        with self.lock:
            rs["total_steps"] = self.wp_total
        return rem_st if self._run_reopened_loops(rs, ctx, guard, new_fl, zname) else None

    def _prep_stripe_motors_and_idx(self, rs: dict, ctx: dict, wp: dict, z_idx: int, zname: str, cur: dict):
        cp = cur.get("amcl") or cur.get("odom") or [wp["x"], wp["y"], 0.0]
        if not self._motors_desired_on and not rs["tracker"].is_segment_cleaned(float(cp[0]), float(cp[1]), wp["x"], wp["y"]):
            self._set_clean_motors(True, rs["vacuum"], rs["brush"], reason=f"clean {zname}", force=(z_idx == 0 and ctx["idx"] == 0))
        self._check_rearm_clean_motors(cur, rs["vacuum"], rs["brush"], at_wp_start=True)
        if _is_first_try(ctx):
            rs["step_done"] += 1
        with self.lock:
            self.wp_index, self.active_phase, self.phase_wp_seq = rs["step_done"], "stripe", ctx["idx"]
            self.message = f"Cleaning {zname} ({rs['step_done']}/{rs['total_steps']})"

    def _live_pose_xy(self):
        st_d = self.mgr.get_live_state()["status"] or {}
        c_pose = st_d.get("amcl") or st_d.get("odom")
        return (float(c_pose[0]), float(c_pose[1])) if (c_pose and len(c_pose) >= 2) else None

    def _stripe_wp_cleaned_near(self, tracker, wp: dict, max_dist_m: float, min_ratio: float) -> bool:
        if tracker is None or wp.get("phase") != "stripe" or not hasattr(tracker, "is_short_segment_cleaned"): return False
        xy = self._live_pose_xy()
        if xy is None: return False
        return math.hypot(float(wp["x"]) - xy[0], float(wp["y"]) - xy[1]) <= max_dist_m and tracker.is_short_segment_cleaned(xy[0], xy[1], float(wp["x"]), float(wp["y"]), min_ratio=min_ratio)

    @staticmethod
    def _stripe_seg_yaw(wp: dict, line_s):
        if wp.get("phase") != "stripe" or line_s is None:
            return None
        dx, dy = float(wp["x"]) - float(line_s[0]), float(wp["y"]) - float(line_s[1])
        return math.atan2(dy, dx) if math.hypot(dx, dy) >= 0.05 else None

    def _retry_stripe_via_live_map(self, rs: dict, wp: dict, st: str, timeout_s: float, zname: str, idx: int, mid_goal: bool) -> str:
        if self._stripe_wp_cleaned_near(rs["tracker"], wp, 0.22, 0.88):
            self.mgr.get_logger().info(f"[STRIPE_ALREADY_CLEANED] Skipping retry for {zname} stripe {idx + 1} (area already covered)")
            return "done:4"
        if not self._should_retry_edge_waypoint_via_live_map(wp, st, str((self.mgr.get_live_state()["status"] or {}).get("last_error") or "")):
            return st
        self.mgr.get_logger().info(f"[STRIPE_REPLAN_ORIGINAL] Retrying {zname} stripe {idx + 1} via live map")
        self.mgr.send_nav_goal(wp["x"], wp["y"], wp["yaw"], has_yaw=False, line_start=None, mid_goal=mid_goal)
        return self._wait_nav_done(timeout_s=timeout_s, tracker=rs["tracker"], allow_eco=True, vacuum=rs["vacuum"], brush=rs["brush"], goal_xy=(wp["x"], wp["y"]), early_clean_ok=False)

    def _send_stripe_goal_with_live_retry(self, rs: dict, wp: dict, line_s, via, timeout_s: float, zname: str, idx: int, mid_goal: bool = False, chain_wps: list = None) -> str:
        self.mgr.send_nav_goal(wp["x"], wp["y"], wp["yaw"], has_yaw=False, line_start=line_s, via_points=via, mid_goal=mid_goal)
        st = self._wait_nav_done(timeout_s=timeout_s, tracker=rs["tracker"], allow_eco=True, vacuum=rs["vacuum"], brush=rs["brush"], goal_xy=(wp["x"], wp["y"]), chain_wps=chain_wps, early_clean_ok=(wp.get("phase") == "stripe" and line_s is not None), goal_yaw=self._stripe_seg_yaw(wp, line_s))
        return st if (st in ("done:4", "cancelled", "fault", "brush_snag") or line_s is None) else self._retry_stripe_via_live_map(rs, wp, st, timeout_s, zname, idx, mid_goal)

    def _short_stripe_stub_cleaned(self, cur: dict, tw: dict, tracker) -> bool:
        return self._stripe_wp_cleaned_near(tracker, tw, 0.45, 0.92)

    def _advance_stripe_skip(self, ctx: dict, next_i: int, log_msg: str = "") -> bool:
        if log_msg:
            self.mgr.get_logger().info(log_msg)
        ctx["rec_tries"], ctx["snag_tries"], ctx["idx"] = 0, 0, next_i
        return True

    def _bump_stripe_chain_step(self, rs: dict, ctx: dict, idx: int, t_idx: int, zname: str):
        if t_idx > idx and _is_first_try(ctx):
            rs["step_done"] += t_idx - idx
            with self.lock:
                self.wp_index, self.message = rs["step_done"], f"Cleaning {zname} ({rs['step_done']}/{rs['total_steps']})"

    def _exec_stripe_drive_chain(self, rs: dict, ctx: dict, stripes: list, idx: int, zname: str, cur: dict, did_rc: bool) -> bool:
        t_idx, via, _ = self._chain_straight_drive_run(stripes, idx, blocked_fn=lambda w: self._waypoint_blocked_by_live_env(w, clearance_m=0.18))
        tw = stripes[t_idx]
        self._bump_stripe_chain_step(rs, ctx, idx, t_idx, zname)
        if self._short_stripe_stub_cleaned(cur, tw, rs["tracker"]):
            return self._advance_stripe_skip(ctx, t_idx + 1, f"[STRIPE_SKIP_CLEANED] Skipping short already-cleaned stub in {zname} ({idx + 1}..{t_idx + 1})")
        line_s = None if (did_rc or idx == 0) else (stripes[idx - 1]["x"], stripes[idx - 1]["y"])
        sd = math.hypot(tw["x"] - line_s[0], tw["y"] - line_s[1]) if line_s else 2.0
        st = self._send_stripe_goal_with_live_retry(rs, tw, line_s, via, max(75.0, min(240.0, sd * 18.0 + 35.0)), zname, t_idx, mid_goal=False, chain_wps=stripes[idx : t_idx + 1])
        return self._handle_stripe_result(rs, ctx, st, len(stripes), zname, next_idx=t_idx + 1)

    def _exec_stripe_step(self, rs: dict, ctx: dict, stripes: list, z_idx: int, zname: str, cur: dict, did_rc: bool) -> bool:
        idx, wp = ctx["idx"], stripes[ctx["idx"]]
        if not cur.get("engaged") and not self._recover_disconnect(f"cleaning {zname} stripe {idx + 1}", rearm_clean=True, vacuum=rs["vacuum"], brush=rs["brush"], profile="clean"):
            return self._abort(rs, "fault", f"Stopped during {zname} (fault)", capture_snap=True)
        self._prep_stripe_motors_and_idx(rs, ctx, wp, z_idx, zname, cur)
        if wp.get("action") == "rotate": return self._exec_stripe_rotate(rs, ctx, wp, zname)
        if self._waypoint_blocked_by_live_env(wp, clearance_m=0.18): return self._advance_stripe_skip(ctx, idx + 1)
        return self._exec_stripe_drive_chain(rs, ctx, stripes, idx, zname, cur, did_rc)

    def _handle_stripe_rotate_fault(self, rs: dict, ctx: dict, zname: str) -> bool:
        pre_snap = self.mgr.capture_snapshot()
        if ctx["rec_tries"] < 2 and self._recover_disconnect(f"aligning {zname} stripe {ctx['idx'] + 1}", rearm_clean=True, vacuum=rs["vacuum"], brush=rs["brush"], profile="clean"):
            ctx["rec_tries"] += 1
            return True
        rs["fault_snapshot"] = pre_snap
        return self._abort(rs, "fault", f"Robot offline / disconnected during {zname}")

    def _exec_stripe_rotate(self, rs: dict, ctx: dict, wp: dict, zname: str) -> bool:
        rr = self.mgr.call_driver("POST", "/internal/rotate", {"yaw": wp["yaw"], "wait_scan": True}, timeout=28.0)
        self._record_tracker_from_status(rs["tracker"], self.mgr.get_live_state(force=True)["status"], self._motors_desired_on or not (rs["vacuum"] or rs["brush"]))
        if self.cancel_ev.is_set(): return self._abort(rs, "cancelled", f"Stopped during {zname} (cancelled)")
        if not rr.get("success") and rr.get("status") == "fault": return self._handle_stripe_rotate_fault(rs, ctx, zname)
        ctx["rec_tries"], ctx["snag_tries"], ctx["idx"] = 0, 0, ctx["idx"] + 1
        return True

    def _handle_stripe_fault(self, rs: dict, ctx: dict, zname: str) -> bool:
        if self.mgr.latest_status.get("wheel_drops"):
            return self._abort(rs, "fault", f"Stopped during {zname} (wheel_drop)", capture_snap=True)
        pre_snap = self.mgr.capture_snapshot()
        if ctx["rec_tries"] < 2 and self._recover_disconnect(f"cleaning {zname} stripe {ctx['idx'] + 1}", rearm_clean=True, vacuum=rs["vacuum"], brush=rs["brush"], profile="clean"):
            ctx["rec_tries"] += 1
            return True
        rs["fault_snapshot"] = pre_snap
        return self._abort(rs, "fault", f"Robot offline / disconnected during {zname}")

    def _handle_stripe_non_ok(self, rs: dict, ctx: dict, st: str, adv: int, zname: str) -> bool:
        if st == "cancelled": return self._abort(rs, "cancelled", f"Stopped during {zname} (cancelled)")
        if st == "fault": return self._handle_stripe_fault(rs, ctx, zname)
        if self._driver_drift_aborted(st): return self._abort(rs, "fault", f"Localization lost during {zname} stripes — stopped safely", capture_snap=True)
        ctx["rec_tries"], ctx["snag_tries"], ctx["consec_fail"], ctx["idx"] = 0, 0, ctx["consec_fail"] + 1, adv
        self.mgr.get_logger().warning(f"Skipping {zname} stripe {ctx['idx'] + 1} ({st}, consec={ctx['consec_fail']})")
        return True

    def _handle_stripe_result(self, rs: dict, ctx: dict, st: str, total_len: int, zname: str, next_idx: int = None) -> bool:
        adv = min(next_idx if next_idx is not None else (ctx["idx"] + 1), total_len)
        if st == "done:4":
            ctx.update({"consec_fail": 0, "rec_tries": 0, "snag_tries": 0, "idx": adv})
            return True
        if st == "brush_snag" and int(ctx.get("snag_tries", 0)) < 1:
            ctx["snag_tries"] = int(ctx.get("snag_tries", 0)) + 1
            self.mgr.get_logger().warning(f"[BRUSH_STALL] Retrying {zname} stripe {ctx['idx'] + 1} with brush suppressed (vacuum ON)")
            return True
        return self._handle_stripe_non_ok(rs, ctx, st, adv, zname)

    def _checkpoint_and_handle_fault(self, rs: dict, fault_code, mission_info: dict):
        did_ckpt = False
        if (rs.get("remap_mode") or getattr(self.mgr, "stack_mode", "") == "remap") and self.mgr.is_running() and hasattr(self.mgr, "checkpoint_mapping"):
            did_ckpt = True
            try:
                self.mgr.checkpoint_mapping(tag="pre_fault")
            except Exception as exc:
                self.mgr.get_logger().warning(f"[SLAM_CHECKPOINT] Pre-fault checkpoint failed: {exc}")
        if rs.get("preserve_remap_stack"):
            self.mgr.get_logger().error(f"[REMAP_PRESERVED] {rs['final_msg']}")
        else:
            self.mgr.latch_error(fault_code, rs["final_msg"], mission_info=mission_info, room_metrics=rs["room_metrics"], snapshot=rs["fault_snapshot"], already_checkpointed=did_ckpt)

    def _save_run_and_publish(self, rs: dict, battery_end_pct: float, overall: dict, fault_code):
        if self._eco_off_since is not None:
            self._eco_off_s += max(0.0, time.monotonic() - self._eco_off_since)
            self._eco_off_since = None
        self.mgr.diag.save_run({
            "run_id": rs["run_id"], "started_at": rs["started_at"], "ended_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "version": ADDON_VERSION, "outcome": rs["final_state"],
            "fault_code": fault_code, "message": rs["final_msg"], "zones": list(self.active_zones), "wp_done": rs["step_done"], "wp_total": rs["total_steps"],
            "battery_start_pct": rs["battery_start_pct"], "battery_end_pct": battery_end_pct, "recharge_cycles": rs["recharge_cycles"], "cleaned_area_m2": rs["tracker"].cleaned_area_m2(), "eco_motor_off_s": round(self._eco_off_s, 1),
            "room_metrics": rs["room_metrics"], "overall_motion": overall,
        })
        self.mgr.get_logger().info(f"[MOTION_MISSION] run_id={rs['run_id']} outcome={rs['final_state']} dist={overall['distance_m']}m stops={overall['stop_count']} ({overall['stops_per_min']}/min) stopped={overall['stopped_pct']}% grade={overall['smoothness_grade']}")
        with self.lock: self.state, self.message = rs["final_state"], rs["final_msg"]
        if rs["final_state"] in ("fault", "error"): self._checkpoint_and_handle_fault(rs, fault_code, self.get_status())
        elif self.mgr.mqtt_bridge: self.mgr.mqtt_bridge.publish_state()

    def _finalize_mission_run(self, rs: dict):
        self._send_motors_off_cmds()
        time.sleep(0.3)
        # Snapshot battery BEFORE _maybe_final_dock() calls disengage() and clears latest_status.
        battery_end_pct = float(self.mgr.latest_status.get("fuel_pct") or 0.0)
        self._commit_or_clear_live_env(rs)
        self._maybe_final_dock(rs)
        if battery_end_pct <= 0.0: battery_end_pct = float(self.mgr.latest_status.get("fuel_pct") or 0.0)
        overall = summarize_run_motion(rs["room_metrics"])
        self.mgr.last_motion_summary = overall
        self._save_run_and_publish(rs, battery_end_pct, overall, _classify_fault_code(rs["final_state"], rs["final_msg"], bool(self.mgr.latest_status.get("wheel_drops"))))

    def _commit_or_clear_live_env(self, rs: dict):
        # Preserve live obstacles for docking and _session_*_obs for remap save_mapping().
        if rs.get("remap_mode"):
            return
        # Commit rigid furniture shifts only after a cleanly completed mission.
        if rs["entered_any_zone"] and rs["final_state"] == "done" and self.mgr.is_running():
            try:
                self.mgr.call_driver("POST", "/internal/live_env/commit_furniture", {}, timeout=8.0)
                return
            except Exception as exc:
                self.mgr.get_logger().warning(f"Static furniture commit call failed: {exc}")
        self._clear_ephemeral_live_env()

    def _finalize_remap_docked(self, rs: dict, auto_save: bool):
        if not auto_save:
            dis_res = self.mgr.call_driver("POST", "/internal/disengage", timeout=15.0)
            note = "ready to save" if dis_res.get("success") else f"disengage warning: {dis_res.get('message')}"
            rs["final_msg"] = f"{rs['final_msg']} & docked ({note})"
            return
        if not rs.get("entered_any_zone"):
            self.mgr.disengage()
            rs["final_msg"] = f"{rs['final_msg']} — existing map kept"
            return
        sr = self.mgr.save_mapping()
        if sr.get("success"):
            rs["final_msg"] = f"{rs['final_msg']} & docked (2cm map saved)"
            return
        rs["final_state"], rs["preserve_remap_stack"] = "error", True
        rs["final_msg"] = f"Remap docked but auto-save failed: {sr.get('message')} (SLAM map still in memory — click Save Map)"

    def _finalize_remap_save(self, rs: dict, docked_ok: bool, dock_msg: str = ""):
        auto_save = bool(rs.get("remap_auto_save"))
        if docked_ok: return self._finalize_remap_docked(rs, auto_save)
        if auto_save and rs.get("entered_any_zone"):
            sr = self.mgr.save_mapping()
            if sr.get("success"):
                rs["final_msg"] = f"Remap finished (2cm map saved) but dock failed: {dock_msg}"
                return
            rs["preserve_remap_stack"] = True
            rs["final_msg"] = f"Remap finished but dock & auto-save failed ({dock_msg}; {sr.get('message')}) — SLAM map still in memory"
            return
        rs["preserve_remap_stack"] = True
        rs["final_msg"] = f"Remap finished (not saved) and dock failed: {dock_msg}"
    def _finish_dock_outcome(self, rs: dict, dr: dict):
        if dr.get("success"):
            if rs.get("remap_mode"):
                self._finalize_remap_save(rs, docked_ok=True)
            else:
                self.mgr.disengage()
                rs["final_msg"] = f"{rs['final_msg']} & docked"
            return
        rs["fault_snapshot"] = self.mgr.capture_snapshot()
        rs["final_state"] = "error"
        if rs.get("remap_mode"):
            self._finalize_remap_save(rs, docked_ok=False, dock_msg=str(dr.get("message") or ""))
        else:
            rs["final_msg"] = f"Clean finished but dock failed: {dr.get('message')}"
            self.mgr.disengage()

    def _ensure_dock_engaged(self, rs: dict) -> bool:
        if not self.mgr.get_live_state(force=True)["status"].get("engaged"): self._ensure_engaged(max_tries=2)
        if self.mgr.latest_status.get("engaged"): return True
        if rs.get("remap_mode"):
            rs["final_state"] = "error"
            self._finalize_remap_save(rs, docked_ok=False, dock_msg="unable to re-engage robot")
        return False

    def _maybe_final_dock(self, rs: dict):
        if not can_final_dock(rs, self.cancel_ev.is_set(), bool(self.mgr.latest_status.get("wheel_drops"))):
            return
        if not self._ensure_dock_engaged(rs):
            return
        self.mgr.call_driver("POST", "/internal/profile", {"profile": "transit"}, timeout=5.0)
        self._set_msg("Returning to dock...")
        self._finish_dock_outcome(rs, self.mgr.dock_with_reconnect(context="final dock", cancel_ev=self.cancel_ev))
