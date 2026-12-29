# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat zero-nesting helpers for web.mission_stripes (CC<=5, NEST_PEN=0)."""

from datetime import datetime, timezone
import math


def fault_code_from_msg(low: str):
    pairs = (("cliff", "CLIFF"), ("uart", "UART_OFFLINE"), ("offline", "ROBOT_OFFLINE"), ("disconnected", "ROBOT_OFFLINE"), ("dock", "DOCK_FAILED"))
    return next(filter(lambda p: p[0] in low, pairs), (None, None))[1]


def _hazard_fault_code(low: str, wheel_drops: bool, cliff_active: bool) -> str:
    if "wheel_drop" in low or wheel_drops:
        return "WHEEL_DROP"
    return "CLIFF" if ("cliff" in low or cliff_active) else ""


def classify_mission_fault_code(final_state: str, final_msg: str, wheel_drops: bool, cliff_active: bool = False):
    if final_state not in ("fault", "error"):
        return None
    low = final_msg.lower()
    return _hazard_fault_code(low, wheel_drops, cliff_active) or fault_code_from_msg(low) or ("MISSION_ERROR" if final_state == "error" else "ROBOT_FAULT")


def stripe_lookahead_step(out: list, wp: dict, run_id, max_wps: int, same_fn) -> bool:
    if not same_fn(wp, run_id):
        return False
    if wp.get("action", "drive") == "drive":
        out.append(wp)
    return len(out) < max_wps


def is_remap_stack(rs: dict, mgr) -> bool:
    return bool(rs.get("remap_mode") or getattr(mgr, "stack_mode", "") == "remap")


def try_checkpoint_mapping(mgr) -> bool:
    try:
        mgr.checkpoint_mapping(tag="pre_fault")
        return True
    except Exception as exc:
        mgr.get_logger().warning(f"[SLAM_CHECKPOINT] Pre-fault checkpoint failed: {exc}")
        return False


def build_mission_run_record(runner, rs: dict, battery_end_pct: float, overall: dict, fault_code, version: str) -> dict:
    return {
        "run_id": rs["run_id"], "started_at": rs["started_at"],
        "ended_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "version": version, "outcome": rs["final_state"], "fault_code": fault_code,
        "message": rs["final_msg"], "zones": list(runner.active_zones),
        "wp_done": rs["step_done"], "wp_total": rs["total_steps"],
        "battery_start_pct": rs["battery_start_pct"], "battery_end_pct": battery_end_pct,
        "recharge_cycles": rs["recharge_cycles"], "cleaned_area_m2": rs["tracker"].cleaned_area_m2(),
        "eco_motor_off_s": round(runner._eco_off_s, 1), "room_metrics": rs["room_metrics"],
        "overall_motion": overall,
    }


def publish_outcome(runner, rs: dict, fault_code, checkpoint_fn) -> None:
    if rs["final_state"] in ("fault", "error"):
        checkpoint_fn(rs, fault_code, runner.get_status())
    elif runner.mgr.mqtt_bridge:
        runner.mgr.mqtt_bridge.publish_state()


def should_commit_furniture(rs: dict, mgr) -> bool:
    return bool(rs["entered_any_zone"] and rs["final_state"] == "done" and mgr.is_running())


def should_resume_motors(runner, tracker, c_pose, wpt: dict) -> bool:
    return (not runner._motors_desired_on) and (not tracker.is_segment_cleaned(float(c_pose[0]), float(c_pose[1]), wpt["x"], wpt["y"]))


def furn_drive_dist(tw: dict, fl_line, c_pose) -> float:
    d_line = math.hypot(tw["x"] - fl_line[0], tw["y"] - fl_line[1]) if fl_line else 1.5
    return max(d_line, math.hypot(tw["x"] - float(c_pose[0]), tw["y"] - float(c_pose[1])))


def q_loop_failed(q_st: str) -> bool:
    return q_st in ("cancelled", "fault", "partial_low_batt", "error", "paused")


def empty_replan_candidates(blocked: bool, rem_st, new_fl) -> bool:
    return (not blocked) and rem_st is not None and len(rem_st) == 0 and (not new_fl)


def is_clean_stripe_done(st: str) -> bool:
    return st in ("done:4", "cancelled", "fault", "brush_snag", "paused")


def is_brush_snag_retry(st: str, ctx: dict) -> bool:
    return st == "brush_snag" and int(ctx.get("snag_tries", 0)) < 1


def save_sig_if_avail(rs: dict, z_idx: int, sig, unavail) -> None:
    if sig != unavail:
        rs["zone_plans"][z_idx]["_planned_env_sig"] = sig


def live_pose_xy_from_status(st_d: dict):
    d = st_d or {}
    c_pose = d.get("amcl") or d.get("odom")
    if c_pose and len(c_pose) >= 2:
        return (float(c_pose[0]), float(c_pose[1]))
    return None


def finalize_remap_no_save(mgr, rs: dict) -> None:
    dis_res = mgr.call_driver("POST", "/internal/disengage", timeout=15.0)
    note = "ready to save" if dis_res.get("success") else f"disengage warning: {dis_res.get('message')}"
    rs["final_msg"] = f"{rs['final_msg']} & docked ({note})"


def finalize_remap_auto_save(mgr, rs: dict) -> None:
    if not rs.get("entered_any_zone"):
        mgr.disengage()
        rs["final_msg"] = f"{rs['final_msg']} — existing map kept"
        return
    sr = mgr.save_mapping()
    if sr.get("success"):
        rs["final_msg"] = f"{rs['final_msg']} & docked (2cm map saved)"
        return
    rs["final_state"], rs["preserve_remap_stack"] = "error", True
    rs["final_msg"] = f"Remap docked but auto-save failed: {sr.get('message')} (SLAM map still in memory — click Save Map)"


def finalize_remap_undocked_save(mgr, rs: dict, dock_msg: str) -> None:
    sr = mgr.save_mapping()
    if sr.get("success"):
        rs["final_msg"] = f"Remap finished (2cm map saved) but dock failed: {dock_msg}"
        return
    rs["final_state"], rs["preserve_remap_stack"] = "error", True
    rs["final_msg"] = f"Remap finished but dock & auto-save failed ({dock_msg}; {sr.get('message')}) — SLAM map still in memory"


def record_dock_success(mgr, rs: dict, remap_save_fn) -> None:
    if rs.get("remap_mode"):
        remap_save_fn(rs, docked_ok=True)
        return
    mgr.disengage()
    rs["final_msg"] = f"{rs['final_msg']} & docked"


def record_dock_failure(mgr, rs: dict, dr: dict, remap_save_fn) -> None:
    rs["fault_snapshot"], rs["final_state"] = mgr.capture_snapshot(), "error"
    if rs.get("remap_mode"):
        remap_save_fn(rs, docked_ok=False, dock_msg=str(dr.get("message") or ""))
        return
    rs["final_msg"] = f"Clean finished but dock failed: {dr.get('message')}"
    mgr.disengage()


def finalize_remap_save_impl(mgr, rs: dict, docked_ok: bool, dock_msg: str, docked_fn) -> None:
    auto_save = bool(rs.get("remap_auto_save"))
    if docked_ok:
        docked_fn(rs, auto_save)
        return
    if auto_save and rs.get("entered_any_zone"):
        finalize_remap_undocked_save(mgr, rs, dock_msg)
        return
    rs["preserve_remap_stack"] = True
    rs["final_msg"] = f"Remap finished (not saved) and dock failed: {dock_msg}"


def _record_dock_reengage_failed(mgr, rs: dict, remap_save_fn) -> None:
    rs["fault_snapshot"], rs["final_state"] = mgr.capture_snapshot(), "error"
    if rs.get("remap_mode"):
        remap_save_fn(rs, docked_ok=False, dock_msg="unable to re-engage robot")
    else:
        rs["final_msg"] = "Clean finished but dock failed: unable to re-engage robot"


def _dock_result_has_hazard(dr) -> bool:
    low = str((dr or {}).get("message") or "").lower()
    return any(k in low for k in ("cliff", "wheel_drop", "wheel drop", "wheel extended", "pickup/drop", "hazard", "motor_interlock", "watchdog"))


def _dock_live_hazard_or_stale(runner) -> bool:
    from web.config import status_hazard_active
    from web.mission_phases_helpers import _runner_live_snapshot
    cur, is_stale = _runner_live_snapshot(runner)
    return is_stale or status_hazard_active(cur) or status_hazard_active(getattr(runner.mgr, "latest_status", None))


def dock_cancelled_without_hazard(runner, dr=None) -> bool:
    ce = getattr(runner, "cancel_ev", None)
    if ce is None or not ce.is_set() or _dock_result_has_hazard(dr):
        return False
    return not _dock_live_hazard_or_stale(runner)


def record_dock_cancelled(mgr, rs: dict) -> None:
    rs["final_state"], rs["final_msg"] = "cancelled", "Cancelled during return to dock"
    if rs.get("remap_mode"):
        _checkpoint_remap_safe(mgr)
        rs["preserve_remap_stack"] = True
        _disengage_remap_safe(mgr)
        return
    mgr.disengage()


def _dock_live_engaged_fresh(runner) -> bool:
    from web.mission_phases_helpers import _runner_live_snapshot
    cur, is_stale = _runner_live_snapshot(runner)
    return (not is_stale) and bool(cur.get("engaged"))

def ensure_dock_engaged_impl(runner, rs: dict, remap_save_fn) -> bool:
    if _dock_live_engaged_fresh(runner): return True
    runner._ensure_engaged(max_tries=2)
    if _dock_live_engaged_fresh(runner): return True
    if dock_cancelled_without_hazard(runner): record_dock_cancelled(runner.mgr, rs); return False
    _record_dock_reengage_failed(runner.mgr, rs, remap_save_fn); return False


def _checkpoint_remap_safe(mgr) -> None:
    if not hasattr(mgr, "checkpoint_mapping"):
        return
    try:
        mgr.checkpoint_mapping(tag="skipped_dock")
    except Exception:
        pass


def _disengage_remap_safe(mgr) -> None:
    if not mgr.is_running():
        return
    try:
        mgr.call_driver("POST", "/internal/disengage", timeout=15.0)
    except Exception:
        pass


def _skip_dock_hazard_msg(wheel_drops: bool, cliff_active: bool) -> str:
    if wheel_drops:
        return "wheel drop prevented docking"
    return "cliff hazard prevented docking" if cliff_active else ""


def finalize_remap_skipped_dock(runner, rs: dict, wheel_drops: bool, cliff_active: bool = False) -> None:
    if (hmsg := _skip_dock_hazard_msg(wheel_drops, cliff_active)):
        rs["final_state"] = "fault"
        rs["final_msg"] = f"{rs['final_msg']} — {hmsg}"
        _checkpoint_remap_safe(runner.mgr)
        return
    if rs.get("remap_auto_save") and rs.get("entered_any_zone") and not runner.cancel_ev.is_set():
        finalize_remap_undocked_save(runner.mgr, rs, "dock skipped")
        return
    _checkpoint_remap_safe(runner.mgr)
    rs["preserve_remap_stack"] = True
    _disengage_remap_safe(runner.mgr)
    rs["final_msg"] = f"{rs['final_msg']} (dock skipped; remap checkpointed)"


def _non_remap_dock_hazard_msg(runner, rs: dict, wd: bool, cliff: bool) -> str:
    if not rs.get("dock_after") or runner.cancel_ev.is_set():
        return ""
    return _skip_dock_hazard_msg(wd, cliff)


def finalize_skipped_dock_impl(runner, rs: dict, wd: bool, cliff: bool) -> None:
    if rs.get("final_state") not in ("done", "partial_low_batt"):
        return
    if rs.get("remap_mode"):
        finalize_remap_skipped_dock(runner, rs, wd, cliff)
        return
    if (hmsg := _non_remap_dock_hazard_msg(runner, rs, wd, cliff)):
        rs["fault_snapshot"] = runner.mgr.capture_snapshot()
        rs["final_state"] = "fault"
        rs["final_msg"] = f"{rs['final_msg']} — {hmsg}"


def try_commit_furniture_impl(mgr) -> bool:
    try:
        res = mgr.call_driver("POST", "/internal/live_env/commit_furniture", {}, timeout=8.0)
    except Exception as exc:
        mgr.get_logger().warning(f"Static furniture commit call failed: {exc}")
        return False
    if isinstance(res, dict) and not res.get("success", True):
        mgr.get_logger().warning(f"Static furniture commit rejected: {res}")
        return False
    return True


def _furn_drive_early_outcome(w_idx: int, t_idx: int, st: str, ok: bool):
    if not ok:
        return t_idx + 1, False
    return (w_idx, True) if st == "paused" else None


def finish_furn_drive_impl(runner, rs: dict, fl: list, w_idx: int, t_idx: int, tw: dict, st: str, ok: bool, zname: str):
    if (early := _furn_drive_early_outcome(w_idx, t_idx, st, ok)) is not None:
        return early
    if runner._driver_drift_aborted(st):
        return t_idx + 1, runner._abort(rs, "fault", f"Localization lost during {zname} furniture — stopped safely", capture_snap=True)
    if st != "done:4":
        runner.mgr.get_logger().warning(f"Skipping {zname} furniture corner ({st})")
        return runner._advance_after_skipped_corner(fl, t_idx), True
    runner._finish_corner_after_drive(fl, t_idx, tw, f"{zname} furniture")
    return t_idx + 1, True


def handle_stripe_pause_impl(runner, rs: dict, zname: str) -> bool:
    from web.mission_phases_helpers import verify_resumed_engaged
    if not runner.resume_from_pause(rs, profile="clean"): return runner._abort(rs, "cancelled", f"Stopped during {zname} (cancelled)")
    return verify_resumed_engaged(runner, rs, f"during {zname}")[1]


def handle_stripe_non_ok_impl(runner, rs: dict, ctx: dict, st: str, adv: int, zname: str) -> bool:
    if st == "paused":
        return handle_stripe_pause_impl(runner, rs, zname)
    if st == "cancelled":
        return runner._abort(rs, "cancelled", f"Stopped during {zname} (cancelled)")
    if st == "fault":
        return runner._handle_stripe_fault(rs, ctx, zname)
    if runner._driver_drift_aborted(st):
        return runner._abort(rs, "fault", f"Localization lost during {zname} stripes — stopped safely", capture_snap=True)
    ctx["rec_tries"], ctx["snag_tries"], ctx["consec_fail"], ctx["idx"] = 0, 0, ctx["consec_fail"] + 1, adv
    runner.mgr.get_logger().warning(f"Skipping {zname} stripe {ctx['idx'] + 1} ({st}, consec={ctx['consec_fail']})")
    return True


def _stripe_post_recover_abort_msg(mgr, zname: str) -> str:
    haz = _stripe_hazard_reason(mgr.latest_status)
    return f"Stopped during {zname} ({haz})" if haz else f"Robot offline / disconnected during {zname}"


def check_stripe_pre_hazard(runner, rs: dict, cur: dict, zname: str) -> bool:
    if (haz := _stripe_hazard_reason(cur)):
        return runner._abort(rs, "fault", f"Stopped during {zname} ({haz})", capture_snap=True)
    return True


def handle_stripe_rotate_fault_impl(runner, rs: dict, ctx: dict, zname: str) -> bool:
    from web.mission_phases_helpers import recover_fail_or_verify_resumed
    if (haz := _stripe_hazard_reason(runner.mgr.latest_status)):
        return runner._abort(rs, "fault", f"Stopped during {zname} ({haz})", capture_snap=True)
    pre_snap = runner.mgr.capture_snapshot()
    if ctx["rec_tries"] < 2 and runner._recover_disconnect(f"aligning {zname} stripe {ctx['idx'] + 1}", rearm_clean=True, vacuum=rs["vacuum"], brush=rs["brush"], profile="clean"):
        ctx["rec_tries"] += 1
        return True
    return recover_fail_or_verify_resumed(runner, rs, "clean", f"Stopped during {zname} (cancelled)", _stripe_post_recover_abort_msg(runner.mgr, zname), f"during {zname}", pre_snap=pre_snap)[1]


def _stripe_hazard_reason(status: dict) -> str:
    if status.get("wheel_drops"):
        return "wheel_drop"
    return "cliff" if status.get("cliff_active") else ""


def handle_stripe_fault_impl(runner, rs: dict, ctx: dict, zname: str) -> bool:
    from web.mission_phases_helpers import recover_fail_or_verify_resumed
    if (haz := _stripe_hazard_reason(runner.mgr.latest_status)):
        return runner._abort(rs, "fault", f"Stopped during {zname} ({haz})", capture_snap=True)
    pre_snap = runner.mgr.capture_snapshot()
    if ctx["rec_tries"] < 2 and runner._recover_disconnect(f"cleaning {zname} stripe {ctx['idx'] + 1}", rearm_clean=True, vacuum=rs["vacuum"], brush=rs["brush"], profile="clean"):
        ctx["rec_tries"] += 1
        return True
    return recover_fail_or_verify_resumed(runner, rs, "clean", f"Stopped during {zname} (cancelled)", _stripe_post_recover_abort_msg(runner.mgr, zname), f"during {zname}", pre_snap=pre_snap)[1]


def _furn_corner_fault_msg(mgr, zname: str, act: str) -> str:
    haz = _stripe_hazard_reason(mgr.latest_status)
    return f"Fault during {zname} furniture {act} ({haz})" if haz else f"Fault during {zname} furniture {act}"


def stripe_rotate_hard_fault(rr, cur_after, is_stale: bool = False) -> bool:
    from web.mission_phases_helpers import res_is_hard_fault
    if res_is_hard_fault(rr) or is_stale:
        return True
    return isinstance(cur_after, dict) and (not cur_after.get("engaged") or bool(_stripe_hazard_reason(cur_after)))


def stripe_rotate_needs_fault(rr, cur_after, is_stale: bool = False) -> bool:
    from web.mission_phases_helpers import res_is_fault
    return res_is_fault(rr) or stripe_rotate_hard_fault(rr, cur_after, is_stale=is_stale)


def run_furn_corner_impl(runner, rs: dict, wpt: dict, w_idx: int, zname: str) -> tuple:
    from web.mission_phase_helpers import uses_nav2_turn_primitives
    if uses_nav2_turn_primitives(runner.mgr): return w_idx + 1, True
    rc_st = runner._run_corner_action_with_recovery(rs, wpt["action"], wpt, f"{zname} furniture", zname, profile="edge")
    if rc_st == "paused": return w_idx, True
    if rc_st == "cancelled": return w_idx + 1, runner._abort(rs, "cancelled", f"Cancelled edging furniture in {zname}")
    if rc_st == "fault": return w_idx + 1, runner._abort(rs, "fault", _furn_corner_fault_msg(runner.mgr, zname, wpt["action"]), capture_snap=True)
    return w_idx + 1, True


def _furn_offline_msg(mgr, zname: str) -> str:
    from web.mission_phases_helpers import edge_fault_reason
    haz = edge_fault_reason(mgr)
    return f"Stopped edging {zname} furniture ({haz})" if haz in ("wheel_drop", "cliff") else f"Robot offline / disconnected edging {zname} furniture"


def _furn_hazard_abort(runner, rs: dict, cur: dict, zname: str) -> bool:
    from web.mission_phases_helpers import pre_zone_hazard_reason
    haz = pre_zone_hazard_reason(cur)
    return runner._abort(rs, "fault", f"Stopped edging {zname} furniture ({haz})", capture_snap=True) if haz else True


def _ensure_furn_engaged(runner, rs: dict, cur: dict, did_rc: bool, zname: str) -> tuple:
    from web.mission_phase_helpers import post_recover_fresh_status
    from web.mission_phases_helpers import recover_fail_or_verify_resumed
    if not _furn_hazard_abort(runner, rs, cur, zname): return None, False, False
    if cur.get("engaged"): return cur, did_rc, True
    if runner._recover_disconnect(f"edging {zname} furniture", rearm_clean=True, vacuum=rs["vacuum"], brush=rs["brush"], profile="edge"):
        fresh, ok = post_recover_fresh_status(runner, rs, f"edging {zname} furniture")
    else:
        fresh, ok = recover_fail_or_verify_resumed(runner, rs, "edge", f"Cancelled edging {zname} furniture", _furn_offline_msg(runner.mgr, zname), f"edging {zname} furniture")
    return (fresh, did_rc, True) if ok else (None, False, False)


def prepare_furn_step_impl(runner, rs: dict, wp: dict, zname: str) -> tuple:
    from web.mission_phase_helpers import runner_fresh_status
    cur, is_stale = runner_fresh_status(runner, force=False)
    if is_stale: return None, False, runner._abort(rs, "fault", f"Stopped edging {zname} furniture (stale live state)", capture_snap=True)
    if not _furn_hazard_abort(runner, rs, cur, zname): return None, False, False
    ok, did_rc, cur = runner._check_recharge_and_resume(rs, cur, wp, zname, "edge", f"{zname}_furniture", "edge")
    return (None, False, False) if not ok else _ensure_furn_engaged(runner, rs, cur, did_rc, zname)


def ensure_stripe_engaged_impl(runner, rs: dict, cur: dict, idx: int, zname: str) -> bool:
    from web.mission_phase_helpers import post_recover_fresh_status
    from web.mission_phases_helpers import edge_fault_reason, pre_zone_hazard_reason, recover_fail_or_verify_resumed
    if (haz := pre_zone_hazard_reason(cur)): return runner._abort(rs, "fault", f"Stopped during {zname} ({haz})", capture_snap=True)
    if cur.get("engaged"): return True
    if runner._recover_disconnect(f"cleaning {zname} stripe {idx + 1}", rearm_clean=True, vacuum=rs["vacuum"], brush=rs["brush"], profile="clean"):
        return post_recover_fresh_status(runner, rs, f"during {zname}")[1]
    return recover_fail_or_verify_resumed(runner, rs, "clean", f"Stopped during {zname} (cancelled)", f"Stopped during {zname} ({edge_fault_reason(runner.mgr)})", f"during {zname}")[1]


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _skip_optional_rotate(stripes: list, idx: int) -> int:
    return idx + 2 if (idx + 1 < len(stripes) and stripes[idx + 1].get("action") == "rotate") else idx + 1


def _next_stripe_drive_after(stripes: list, idx: int):
    nxt_i = _skip_optional_rotate(stripes, idx)
    if nxt_i >= len(stripes):
        return None
    wp = stripes[nxt_i]
    return wp if (wp.get("action", "drive") == "drive" and wp.get("phase") == "stripe") else None


def _segment_yaw_or_wp(a_wp: dict, b_wp: dict):
    dx, dy = float(b_wp["x"]) - float(a_wp["x"]), float(b_wp["y"]) - float(a_wp["y"])
    if math.hypot(dx, dy) >= 0.05:
        return math.atan2(dy, dx)
    return float(b_wp["yaw"]) if "yaw" in b_wp else None


def segment_brush_cleaned(tracker, x0: float, y0: float, x1: float, y1: float, yaw=None, min_ratio: float = 0.96) -> bool:
    if tracker is None:
        return False
    if hasattr(tracker, "brush_sweep_already_cleaned"):
        return bool(tracker.brush_sweep_already_cleaned(x0, y0, x1, y1, yaw=yaw, min_ratio=min_ratio))
    if hasattr(tracker, "is_short_segment_cleaned"):
        return bool(tracker.is_short_segment_cleaned(x0, y0, x1, y1, min_ratio=min_ratio))
    return False


def _next_leg_needs_alignment(tw: dict, nxt_wp: dict, tracker) -> bool:
    tx, ty, nx, ny = float(tw["x"]), float(tw["y"]), float(nxt_wp["x"]), float(nxt_wp["y"])
    if math.hypot(nx - tx, ny - ty) > 0.45 or tracker is None:
        return True
    return not segment_brush_cleaned(tracker, tx, ty, nx, ny, yaw=_segment_yaw_or_wp(tw, nxt_wp), min_ratio=0.95)


def _stepover_base_ok(tw: dict, line_s, cur_yaw) -> bool:
    if tw.get("phase") != "stripe" or cur_yaw is None:
        return False
    return line_s is None or math.hypot(float(tw["x"]) - float(line_s[0]), float(tw["y"]) - float(line_s[1])) <= 0.65


def _stepover_turn_large(tw: dict, nxt_wp: dict, cur_yaw: float) -> bool:
    nxt_yaw = _segment_yaw_or_wp(tw, nxt_wp)
    return nxt_yaw is not None and abs(_wrap_angle(nxt_yaw - cur_yaw)) >= 0.70


def stripe_yaw_for(tw: dict, ls, seg_yaw_fn):
    sy = seg_yaw_fn(tw, ls)
    return tw.get("yaw") if sy is None else sy


def is_lane_stepover(stripes: list, t_idx: int, line_s, cur_yaw, tracker=None) -> bool:
    """True when stripes[t_idx] is a short lane-change connector into an uncleaned turned lane."""
    tw = stripes[t_idx]
    if not _stepover_base_ok(tw, line_s, cur_yaw):
        return False
    nxt_wp = _next_stripe_drive_after(stripes, t_idx)
    if nxt_wp is None:
        return False
    return _stepover_turn_large(tw, nxt_wp, float(cur_yaw)) and _next_leg_needs_alignment(tw, nxt_wp, tracker)
