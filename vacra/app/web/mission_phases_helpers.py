# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat, zero-nesting helpers for MissionPhasesMixin (CC<=5, NEST_PEN=0)."""

import math


def edge_replan_base_ok(wp: dict, cur_env: int, planned_env: int, rem_len: int) -> bool:
    return wp.get("action", "drive") == "drive" and wp.get("phase") == "edge" and cur_env > planned_env and rem_len >= 2


def prev_wp_allows_replan(prev_wp) -> bool:
    return prev_wp is None or prev_wp.get("action") not in ("rotate", "reverse")


def plain_edge_indices(edge_wps: list) -> list:
    return [i for i, w in enumerate(edge_wps[:-1]) if _is_plain_drive(w)]


def _is_plain_drive(w: dict) -> bool:
    return w.get("action", "drive") == "drive" and w.get("phase") == "edge" and w.get("corner") not in ("inside", "outside")


def drive_edge_indices(edge_wps: list) -> list:
    return [i for i, w in enumerate(edge_wps[:-1]) if w.get("action", "drive") == "drive"]


def entry_abort_msg(st: str, zname: str, mgr=None) -> str:
    if st == "cancelled":
        return f"Cancelled entering {zname}"
    haz = edge_fault_reason(mgr) if mgr is not None else "offline"
    return f"Stopped entering {zname} ({haz})" if haz in ("wheel_drop", "cliff") else f"Robot offline / disconnected entering {zname}"


def corner_abort_msg(rc_st: str, zname: str, act: str, mgr=None) -> str:
    if rc_st == "cancelled":
        return f"Cancelled edging {zname}"
    haz = edge_fault_reason(mgr) if mgr is not None else "offline"
    return f"Fault during {zname} edge {act} ({haz})" if haz in ("wheel_drop", "cliff") else f"Fault during {zname} edge {act}"


def resume_fault_msg(zname: str, mgr) -> str:
    haz = edge_fault_reason(mgr)
    return f"Stopped resuming {zname} ({haz})" if haz in ("wheel_drop", "cliff") else f"Robot offline / disconnected resuming {zname}"


def edge_retry_abort_msg(label: str, st: str, mgr) -> str:
    return f"Stopped during {label} ({edge_fault_reason(mgr) if st == 'fault' else st})"


def edge_retry_status_needed(st: str, line_s) -> bool:
    return st not in ("done:4", "brush_snag", "paused", "fault", "cancelled") and line_s is not None


def zone_needs_replan_msg(runner, zp: dict, cur_env_ver: int, zone_env_ver: int, sig: str, zname: str) -> None:
    if cur_env_ver > zone_env_ver:
        runner._stamp_zone_env(zp, cur_env_ver, sig)
        runner.mgr.get_logger().info(f"[LIVE_REMAP_REPLAN] Skipped pre-zone replan for {zname} (no live diff in zone, env_v={cur_env_ver})")


def scaled_wp_clr(runner, extra_m: float, floor_m: float, default_m: float) -> float:
    return runner._scaled_wp_clearance(None, extra_m, floor_m) if hasattr(runner, "_scaled_wp_clearance") else default_m


def maybe_call_loop_done(on_loop_done, fl: list) -> None:
    if on_loop_done is not None:
        on_loop_done(fl)


def restore_clean_profile(mgr) -> None:
    if mgr.is_running():
        mgr.call_driver("POST", "/internal/profile", {"profile": "clean"}, timeout=5.0)


def handle_quick_loop_result(runner, fl: list, t_idx: int, tw: dict, st: str, zname: str) -> None:
    if st == "done:4":
        runner._finish_corner_after_drive(fl, t_idx, tw, zname)


def build_edge_retry_ctx(ring: list, ei: int, target_idx: int, target_wp: dict, did_rc: bool, c_pose, line_s_fn) -> tuple:
    line_s = line_s_fn(ring, ei, target_wp, did_rc)
    d_goal = math.hypot(target_wp["x"] - float(c_pose[0]), target_wp["y"] - float(c_pose[1]))
    d_line = math.hypot(target_wp["x"] - line_s[0], target_wp["y"] - line_s[1]) if line_s else 1.5
    return line_s, max(d_line, d_goal)


def is_edge_drive_skip(end_corner: bool, c_pose, target_wp: dict, ring: list, target_idx: int, tracker, passed_fn, next_wp_fn) -> bool:
    if end_corner:
        return False
    return passed_fn(c_pose, target_wp, next_wp_fn(ring, target_idx + 1), tracker, is_corner=False)


def edge_fault_reason(mgr) -> str:
    if mgr.latest_status.get("wheel_drops"):
        return "wheel_drop"
    return "cliff" if mgr.latest_status.get("cliff_active") else "offline"


def pre_zone_hazard_reason(cur: dict) -> str:
    if cur.get("wheel_drops"):
        return "wheel_drop"
    return "cliff" if cur.get("cliff_active") else ""


def cancel_or_ok(cancel_ev) -> str:
    return "cancelled" if cancel_ev.is_set() else "ok"


def res_is_hard_fault(res) -> bool:
    if not isinstance(res, dict):
        return False
    return res.get("status") == "fault" or (res.get("success") is False and "status" not in res)


def _is_paused(pause_ev) -> bool:
    return pause_ev is not None and pause_ev.is_set()


def res_is_fault(res) -> bool:
    return res_is_hard_fault(res) or (isinstance(res, dict) and res.get("status") == "cancelled")


def quick_wp_call_status(cancel_ev, res, pause_ev=None) -> str:
    if cancel_ev.is_set():
        return "cancelled"
    if res_is_hard_fault(res):
        return "fault"
    if not res_is_fault(res):
        return "ok"
    return "paused" if _is_paused(pause_ev) else "fault"


def _call_live_state_raw(fn):
    try:
        return fn(force=True)
    except TypeError:
        return fn()


def _runner_live_snapshot(runner) -> tuple:
    fn = getattr(getattr(runner, "mgr", None), "get_live_state", None)
    raw = _call_live_state_raw(fn) if callable(fn) else {}
    if not isinstance(raw, dict):
        return {}, False
    st = raw.get("status", {})
    return (st if isinstance(st, dict) else {}), bool(raw.get("stale"))


def _runner_live_status(runner) -> dict:
    return _runner_live_snapshot(runner)[0]


def count_step_once(rs: dict, key: tuple, delta: int = 1) -> bool:
    seen = rs.setdefault("_counted_steps", set())
    if key in seen:
        return False
    seen.add(key)
    rs["step_done"] = int(rs.get("step_done", 0)) + delta
    return True


def _quick_live_hard_fault(runner) -> bool:
    cur, is_stale = _runner_live_snapshot(runner)
    return is_stale or (not cur.get("engaged")) or bool(pre_zone_hazard_reason(cur))


def quick_wp_live_status(runner, res) -> str:
    if runner.cancel_ev.is_set():
        return "cancelled"
    if _quick_live_hard_fault(runner):
        return "fault"
    return quick_wp_call_status(runner.cancel_ev, res, getattr(runner, "pause_ev", None))


def _quick_loop_stop(st: str) -> bool:
    return st in ("cancelled", "fault", "paused", "partial_low_batt", "error")


def _recharge_precheck_status(rs: dict, ok: bool) -> str:
    return "ok" if ok else (rs.get("final_state") or "cancelled")


def quick_edge_precheck_impl(runner, rs, fl: list, zname: str) -> str:
    if rs is None: return "ok"
    from web.mission_phase_helpers import runner_fresh_status
    cur, is_stale = runner_fresh_status(runner, force=False)
    haz = "stale live state" if is_stale else pre_zone_hazard_reason(cur)
    if haz:
        runner._abort(rs, "fault", f"Stopped during {zname} ({haz})", capture_snap=True)
        return "fault"
    ok, _, _ = runner._check_recharge_and_resume(rs, cur, fl[0] if fl else None, zname, "stripes", zname, "edge")
    return _recharge_precheck_status(rs, ok)


def prepare_edge_step_impl(runner, rs: dict, ring: list, ei: int, zname: str):
    from web.mission_phase_helpers import runner_fresh_status
    cur, is_stale = runner_fresh_status(runner, force=False)
    haz = "stale live state" if is_stale else pre_zone_hazard_reason(cur)
    if haz:
        return None, False, runner._abort(rs, "fault", f"Stopped edging {zname} ({haz})", capture_snap=True)
    ok, did_rc, cur = runner._check_recharge_and_resume(rs, cur, ring[ei], zname, "edge", zname, "edge")
    if not ok: return None, False, False
    cur, ok = runner._ensure_edge_engaged(rs, cur, zname)
    return cur, did_rc, ok


def ensure_edge_engaged_impl(runner, rs: dict, cur: dict, zname: str):
    from web.mission_phase_helpers import post_recover_fresh_status
    if (haz := pre_zone_hazard_reason(cur)):
        return None, runner._abort(rs, "fault", f"Stopped edging {zname} ({haz})", capture_snap=True)
    if cur.get("engaged"): return cur, True
    if runner._recover_disconnect(f"edging {zname}", rearm_clean=True, vacuum=rs["vacuum"], brush=rs["brush"], profile="edge"):
        return post_recover_fresh_status(runner, rs, f"edging {zname}")
    return recover_fail_or_verify_resumed(runner, rs, "edge", f"Cancelled edging {zname}", f"Stopped edging {zname} ({edge_fault_reason(runner.mgr)})", f"edging {zname}")


def reverse_payload(wpt: dict) -> dict:
    return {"dist_m": -abs(float(wpt.get("dist_m", 0.10))), "speed_mps": 0.06, "stop_on_ir_falloff": bool(wpt.get("stop_on_ir_falloff", False))}


def adjust_reverse_wp(cr: dict, next_wp: dict) -> dict:
    if not cr.get("success"):
        return next_wp
    if cr.get("recommended_back_m") is not None:
        return {**next_wp, "dist_m": round(max(0.035, min(0.090, float(cr["recommended_back_m"]))), 3)}
    crept_m = float(cr.get("crept_m") or 0.0)
    return {**next_wp, "dist_m": round(min(0.095, max(0.060, abs(float(next_wp.get("dist_m", 0.065))) + crept_m * 0.5)), 3)} if crept_m > 0.0 else next_wp


def stripe_entry_cands(stripes: list, status: dict) -> list:
    cx, cy = (float(v) for v in (status.get("amcl") or [0.0, 0.0, 0.0])[:2])
    return sorted({0, len(stripes) // 3, (2 * len(stripes)) // 3, len(stripes) - 1}, key=lambda i: math.hypot(stripes[i]["x"] - cx, stripes[i]["y"] - cy))


def _paused_non_fault(runner, rs: dict, context: str):
    if not runner.resume_from_pause(rs, profile="edge"):
        return False, runner._abort(rs, "cancelled", f"Cancelled {context}")
    return (True, True) if verify_resumed_engaged(runner, rs, context)[1] else (False, False)


def non_fault_outcome(runner, rs: dict, st: str, e_try: int, context: str):
    if st == "paused":
        return _paused_non_fault(runner, rs, context)
    if st == "cancelled":
        return False, runner._abort(rs, "cancelled", f"Cancelled {context}")
    return (True, True) if (st == "brush_snag" and e_try == 0) else None


def need_replan_engagement(cur: dict) -> bool:
    return not cur.get("engaged")


def maybe_set_replan_sig(new_zp, sig: str, unavail: str) -> None:
    if new_zp is not None and sig != unavail:
        new_zp["_planned_env_sig"] = sig


def end_segment_record(mgr, room_metrics: list) -> None:
    if not mgr.is_running():
        return
    er = mgr.call_driver("POST", "/internal/diagnostics/segment_end", {}, timeout=5.0)
    if er.get("motion"):
        room_metrics.append(er["motion"])


def record_local_edge_patch(guard, cur_env: int, pose_xy: tuple, target_xy: tuple, patched) -> None:
    if patched is not None:
        guard.record_result(cur_env, pose_xy, target_xy, accepted=True, blocked=True, local_only=True)


def set_wp_index_msg(runner, rs: dict, zname: str) -> None:
    with runner.lock:
        runner.wp_index, runner.message = rs["step_done"], f"Edging {zname} ({rs['step_done']}/{rs['total_steps']})"


def ring_entry_terminal(st: str) -> bool:
    return st in ("cancelled", "fault")


def edge_timeout_s(edge_d: float) -> float:
    return max(90.0, min(240.0, edge_d * 25.0 + 50.0))


def stamp_env_ver(zp: dict, cur_env_ver: int, sig: str, unavail: str) -> None:
    zp["_planned_env_ver"] = cur_env_ver
    if sig != unavail:
        zp["_planned_env_sig"] = sig


def pre_zone_replan_apply(runner, rs: dict, z_idx: int, new_zp, cur_env_ver: int, sig: str, zname: str, zp: dict) -> dict:
    return runner._apply_pre_zone_replan(rs, z_idx, new_zp, cur_env_ver, sig, zname) if new_zp else zp


def corner_action_req(act: str, wp: dict) -> tuple:
    if act == "rotate":
        return "/internal/rotate", {"yaw": wp["yaw"], "wait_scan": True}, 28.0
    return "/internal/move", reverse_payload(wp), 15.0


def corner_recovery_status(cancel_ev, res: dict, pause_ev=None) -> str:
    if cancel_ev.is_set():
        return "cancelled"
    if res_is_hard_fault(res):
        return "fault"
    if not res_is_fault(res):
        return "ok"
    return "paused" if _is_paused(pause_ev) else "fault"


def fallback_anchor(recent_corners: list, c_xy: tuple):
    return None if recent_corners else c_xy


def spliced_tail_ok(tail, recent_corners: list, repeats_fn) -> bool:
    return bool(tail) and not repeats_fn(tail, recent_corners)


def call_loop_done_if_ok(st: str, on_loop_done, fl: list) -> None:
    if st == "ok":
        maybe_call_loop_done(on_loop_done, fl)


def step_quick_wp_checked(runner, fl: list, wi: int, zname: str, tracker, vacuum: bool, brush: bool) -> tuple:
    if runner.cancel_ev.is_set():
        return "cancelled", wi
    if (pe := getattr(runner, "pause_ev", None)) is not None and pe.is_set():
        return "paused", wi
    return runner._step_quick_edge_item(fl, wi, zname, tracker, vacuum, brush)


def step_enter_cand(runner, rs: dict, wps: list, cand: int, zname: str, label: str, max_tries: int, on_poll):
    st = runner._try_enter_candidate(rs, wps[cand], zname, label, max_tries=max_tries, on_poll=on_poll)
    ok = runner._enter_cand_outcome(rs, st, zname)
    return st, ok


def _cand_terminal_res(st: str, ok: bool, cand: int):
    if ok:
        return None if st == "paused" else (cand, True)
    return (None, False) if st in ("paused", "cancelled", "fault") else None


def _cand_step_inc(st: str, ok: bool) -> int:
    return 0 if (st == "paused" and ok) else 1


def enter_first_candidate(runner, rs: dict, wps: list, cands: list, zname: str, label: str, max_tries: int, on_poll=None):
    i, res = 0, None
    while i < len(cands) and res is None:
        st, ok = step_enter_cand(runner, rs, wps, cands[i], zname, label, max_tries, on_poll)
        res = _cand_terminal_res(st, ok, cands[i])
        i += _cand_step_inc(st, ok)
    return (None, True) if res is None else res


def _corner_hard_fault(res, cur: dict, is_stale: bool = False) -> bool:
    return res_is_hard_fault(res) or is_stale or (not cur.get("engaged")) or bool(pre_zone_hazard_reason(cur))

def _corner_pause_outcome(runner, rs: dict, profile: str, retry_on_resume: bool) -> str:
    if not runner.resume_from_pause(rs, profile=profile): return "cancelled"
    if _resumed_fault_reason(*_runner_live_snapshot(runner)): return "fault"
    return "paused" if retry_on_resume else "ok"

def _corner_post_exec_outcome(runner, rs: dict, act: str, wp: dict, label: str, profile: str, res, pause_ev) -> str:
    if runner.cancel_ev.is_set(): return "cancelled"
    cur, is_stale = _runner_live_snapshot(runner)
    if _corner_hard_fault(res, cur, is_stale): return runner._recover_corner_action(rs, act, wp, label, profile)
    if _is_paused(pause_ev): return _corner_pause_outcome(runner, rs, profile, retry_on_resume=res_is_fault(res))
    return runner._recover_corner_action(rs, act, wp, label, profile) if res_is_fault(res) else "ok"


def run_corner_action_impl(runner, rs: dict, act: str, wp: dict, label: str, profile: str) -> str:
    pause_ev = getattr(runner, "pause_ev", None)
    if _is_paused(pause_ev):
        return _corner_pause_outcome(runner, rs, profile, retry_on_resume=True)
    res = runner._exec_corner_action(rs, act, wp, label)
    return _corner_post_exec_outcome(runner, rs, act, wp, label, profile, res, pause_ev)


def _status_has_hazard(st) -> bool:
    return isinstance(st, dict) and bool(pre_zone_hazard_reason(st))

def _recovery_hazard_active(runner) -> bool:
    if _status_has_hazard(getattr(getattr(runner, "mgr", None), "latest_status", None)): return True
    cur, is_stale = _runner_live_snapshot(runner)
    return is_stale or _status_has_hazard(cur)

def _resumed_fault_reason(cur: dict, is_stale: bool) -> str:
    return "offline" if is_stale else (pre_zone_hazard_reason(cur) or ("" if cur.get("engaged") else "offline"))

def can_restore_after_pause(runner) -> bool:
    if not runner.mgr.is_running(): return False
    cur, is_stale = _runner_live_snapshot(runner)
    return (not is_stale) and bool(cur.get("engaged")) and not pre_zone_hazard_reason(cur)

def verify_resumed_engaged(runner, rs: dict, ctx_label: str):
    cur, is_stale = _runner_live_snapshot(runner)
    if (reason := _resumed_fault_reason(cur, is_stale)):
        return None, runner._abort(rs, "fault", f"Stopped {ctx_label} ({reason})", capture_snap=True)
    return cur, True

def recover_fail_or_verify_resumed(runner, rs: dict, profile: str, cancel_msg: str, fault_msg: str, ctx_label: str, pre_snap=None) -> tuple:
    if abort_or_pause_recovery_fail(runner, rs, profile, cancel_msg, fault_msg, pre_snap=pre_snap) != "paused":
        return None, False
    return verify_resumed_engaged(runner, rs, ctx_label)

def _abort_recovery_fault(runner, rs: dict, fault_msg: str, pre_snap) -> str:
    if pre_snap is not None: rs["fault_snapshot"] = pre_snap
    runner._abort(rs, "fault", fault_msg, capture_snap=(pre_snap is None)); return "fault"

def _resume_or_cancel_recovery(runner, rs: dict, profile: str, cancel_msg: str) -> str:
    if runner.resume_from_pause(rs, profile=profile): return "paused"
    runner._abort(rs, "cancelled", cancel_msg); return "cancelled"

def abort_or_pause_recovery_fail(runner, rs: dict, profile: str, cancel_msg: str, fault_msg: str, pre_snap=None) -> str:
    if _recovery_hazard_active(runner): return _abort_recovery_fault(runner, rs, fault_msg, pre_snap)
    if _corner_pause_only_blocked(runner): return _resume_or_cancel_recovery(runner, rs, profile, cancel_msg)
    if runner.cancel_ev.is_set():
        runner._abort(rs, "cancelled", cancel_msg); return "cancelled"
    return _abort_recovery_fault(runner, rs, fault_msg, pre_snap)

def entry_fault_terminal_status(runner, st: str) -> str:
    if st != "fault" or _recovery_hazard_active(runner): return st
    if runner.cancel_ev.is_set(): return "cancelled"
    return "paused" if _corner_pause_only_blocked(runner) else st

def paused_edge_goal_res(runner, rs: dict, label: str):
    if not runner.resume_from_pause(rs, profile="edge"): return "cancelled", runner._abort(rs, "cancelled", f"Cancelled during {label}")
    return ("paused", True) if verify_resumed_engaged(runner, rs, f"during {label}")[1] else ("fault", False)

def finish_edge_goal_status_impl(runner, rs: dict, target_wp: dict, st: str, timeout_s: float, label: str, line_s, mid_goal: bool):
    if st == "paused": return paused_edge_goal_res(runner, rs, label)
    if ring_entry_terminal(st): return st, runner._abort(rs, st, edge_retry_abort_msg(label, st, runner.mgr), capture_snap=(st == "fault"))
    return runner._retry_edge_goal_live_map(rs, target_wp, st, timeout_s, label, mid_goal=mid_goal) if edge_retry_status_needed(st, line_s) else (st, True)

def _corner_pause_only_blocked(runner) -> bool:
    if runner.cancel_ev.is_set() or not _is_paused(getattr(runner, "pause_ev", None)): return False
    cur, is_stale = _runner_live_snapshot(runner)
    return (not is_stale) and bool(cur.get("engaged")) and not pre_zone_hazard_reason(cur)

def _corner_recover_fail_outcome(runner, rs: dict, profile: str) -> str:
    if _recovery_hazard_active(runner): return "fault"
    if _corner_pause_only_blocked(runner): return _corner_pause_outcome(runner, rs, profile, retry_on_resume=True)
    return "cancelled" if runner.cancel_ev.is_set() else "fault"


def _corner_retry_outcome(runner, rs: dict, profile: str, res, pause_ev) -> str:
    cur, is_stale = _runner_live_snapshot(runner)
    if _corner_hard_fault(res, cur, is_stale): return "cancelled" if runner.cancel_ev.is_set() else "fault"
    st = corner_recovery_status(runner.cancel_ev, res, pause_ev)
    return _corner_pause_outcome(runner, rs, profile, retry_on_resume=True) if st == "paused" else st

def recover_corner_action_impl(runner, rs: dict, act: str, wp: dict, label: str, profile: str) -> str:
    pause_ev = getattr(runner, "pause_ev", None)
    if not runner._recover_disconnect(f"{label} {act}", rearm_clean=True, vacuum=rs["vacuum"], brush=rs["brush"], profile=profile):
        return _corner_recover_fail_outcome(runner, rs, profile)
    return _corner_retry_outcome(runner, rs, profile, runner._exec_corner_action(rs, act, wp, label), pause_ev)

def _resume_paused_quick_step(runner, rs, fl: list, zname: str, wi: int) -> tuple:
    if rs is None or not callable(getattr(runner, "resume_from_pause", None)): return "paused", wi
    if not runner.resume_from_pause(rs, profile="edge"): return "cancelled", wi
    if not verify_resumed_engaged(runner, rs, f"during {zname}")[1]: return "fault", wi
    return runner._quick_edge_precheck(rs, fl[wi:], zname), wi


def _step_quick_loop_or_pause(runner, fl: list, wi: int, zname: str, tracker, vacuum: bool, brush: bool, rs) -> tuple:
    st, nxt = step_quick_wp_checked(runner, fl, wi, zname, tracker, vacuum, brush)
    return _resume_paused_quick_step(runner, rs, fl, zname, wi) if st == "paused" else (st, nxt)


def run_quick_edge_loop_body(runner, fl: list, zname: str, tracker, vacuum: bool, brush: bool, rs) -> str:
    pre = runner._quick_edge_precheck(rs, fl, zname)
    if pre != "ok":
        return pre
    st, wi = "ok", 0
    while wi < len(fl) and not _quick_loop_stop(st):
        st, wi = _step_quick_loop_or_pause(runner, fl, wi, zname, tracker, vacuum, brush, rs)
    return st if _quick_loop_stop(st) else "ok"


def run_quick_loops_iter(runner, floops: list, zname: str, tracker, vacuum: bool, brush: bool, rs, on_loop_done) -> str:
    i, st = 0, "ok"
    while i < len(floops) and st == "ok":
        st = runner._run_one_quick_edge_loop(floops[i], zname, tracker, vacuum, brush, rs=rs)
        call_loop_done_if_ok(st, on_loop_done, floops[i])
        i += 1
    return st


def build_edge_replan_ctx(ring: list, zp: dict, rs: dict, z_idx: int, guard_cls) -> dict:
    plan_ver = int(rs["zone_plans"][z_idx].get("_planned_env_ver", rs.get("planned_env_ver", 0)))
    return {
        "ring_end_xy": (float(ring[-1]["x"]), float(ring[-1]["y"])),
        "orig_ring_len": len(ring),
        "consec_skips": 0,
        "guard": guard_cls("edge", plan_env_ver=plan_ver),
    }
