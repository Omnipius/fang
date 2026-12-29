# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure helpers for mission phase/stripe/replan control flow."""

import math
from typing import Optional


def dist_xy(wp: dict, xy: tuple) -> float:
    return math.hypot(float(wp["x"]) - float(xy[0]), float(wp["y"]) - float(xy[1]))


def drive_phase_indices(wps: list, phase: str) -> list:
    return [k for k, w in enumerate(wps) if w.get("action", "drive") == "drive" and w.get("phase") == phase]


def _is_drive_wp(w: dict) -> bool:
    return w.get("action", "drive") == "drive"


def _nearest_edge_splice(open_new: list, anchor: tuple, nearest_fn):
    edge_drive = drive_phase_indices(open_new, "edge")
    if not edge_drive:
        return None
    best_e = nearest_fn(open_new, edge_drive, anchor)
    return best_e if dist_xy(open_new[best_e], anchor) <= 0.35 else None


def pick_splice_start_idx(open_new: list, anchor: tuple, nearest_fn) -> int:
    best_e = _nearest_edge_splice(open_new, anchor, nearest_fn)
    if best_e is not None:
        return best_e
    drive_idxs = [k for k in range(len(open_new)) if _is_drive_wp(open_new[k])]
    return nearest_fn(open_new, drive_idxs or list(range(len(open_new))), anchor)


def recharge_abort_info(rc_st: str, rc_val, zname: str) -> Optional[tuple]:
    if rc_st == "remap_stop_save":
        return ("partial_low_batt", f"Remap paused on low battery ({rc_val})", False)
    if rc_st == "cancelled":
        return ("cancelled", f"Cancelled during recharge in {zname}", False)
    if rc_st == "error":
        return ("error", f"Recharge-and-resume failed ({rc_val})", True)
    return None


def is_safe_splice_anchor(wp: dict, blocked_fn, is_near_fn, recent_corners: list) -> bool:
    if wp.get("action", "drive") != "drive" or wp.get("phase") != "edge":
        return False
    return (not blocked_fn([wp])) and (not is_near_fn(wp, recent_corners, tol_m=0.15))


def edge_replan_max_len(ectx: dict, ring_len: int) -> int:
    base = int(ectx.get("orig_ring_len", ring_len))
    return max(int(base * 2.5), base + 100)


def can_final_dock(rs: dict, cancelled: bool, wheel_drops: bool, mgr=None) -> bool:
    from web.standby_helpers import dock_backend_blocked_err
    if rs["final_state"] not in ("done", "partial_low_batt") or dock_backend_blocked_err(mgr) is not None:
        return False
    return bool(rs["dock_after"]) and (not cancelled) and (not wheel_drops)


def _pose_jump_m(pre_xy, live_st: dict) -> float:
    new_amcl = live_st.get("amcl")
    if pre_xy is None or not isinstance(new_amcl, (list, tuple)) or len(new_amcl) < 2:
        return 0.0
    return math.hypot(float(new_amcl[0]) - pre_xy[0], float(new_amcl[1]) - pre_xy[1])


def _disconnect_hazard_reason(live_st: dict) -> Optional[tuple]:
    from web.brush_guard import _ext_power_active
    from web.config import status_hazard_active
    if live_st.get("engaged") is False:
        return ("[RECOVER_DISCONNECT] Robot disengaged after reconnect — aborting mission cleanly", "disengaged")
    if _ext_power_active(live_st) or status_hazard_active(live_st):
        return ("[RECOVER_DISCONNECT] Robot is back on dock / wheel drop after disconnect — aborting mission cleanly", "on dock")
    return None


def disconnect_abort_reason(pre_xy, live_st: dict, stale: bool = False) -> Optional[tuple]:
    if stale or not isinstance(live_st, dict):
        return ("[RECOVER_DISCONNECT] Live state stale after reconnect — aborting mission cleanly", "stale state")
    if (haz := _disconnect_hazard_reason(live_st)) is not None:
        return haz
    jump_m = _pose_jump_m(pre_xy, live_st)
    if jump_m > 1.0:
        return (f"[RECOVER_DISCONNECT] Robot pose jumped {jump_m:.2f}m after disconnect — aborting mission cleanly", "moved")
    return None


def should_skip_motor_off(force: bool, desired_on: bool, last_ts: float, now: float) -> bool:
    if force:
        return False
    if not desired_on:
        return True
    return 0.0 < last_ts and (now - last_ts) < 15.0


def valid_fuel_percent(raw_fuel: Optional[float]) -> Optional[float]:
    if raw_fuel is None or raw_fuel <= 0.0 or raw_fuel > 100.0:
        return None
    return raw_fuel


def resume_goal_outcome(st: str, cancelled: bool) -> Optional[str]:
    if st == "cancelled" or cancelled:
        return "cancelled"
    return "ok" if st == "done:4" else None


def rotate_ring_to_entry(edge_wps: list, entry_idx: int) -> list:
    closed = len(edge_wps) >= 2 and math.hypot(edge_wps[0]["x"] - edge_wps[-1]["x"], edge_wps[0]["y"] - edge_wps[-1]["y"]) < 0.20
    if not closed:
        return edge_wps[entry_idx:] + edge_wps[:entry_idx]
    if entry_idx == 0:
        return list(edge_wps)
    open_ring = edge_wps[:-1]
    k0 = entry_idx % len(open_ring)
    return open_ring[k0:] + open_ring[:k0] + [open_ring[k0]]


def recent_corner_xys(ring: list, ei: int, lookback: int = 5) -> list:
    return [
        (float(w["x"]), float(w["y"]))
        for w in ring[max(0, ei - lookback) : ei]
        if w.get("corner") in ("inside", "outside")
    ]


def is_near_any(wp: dict, pts: list, tol_m: float = 0.15) -> bool:
    wx, wy = float(wp["x"]), float(wp["y"])
    return any(math.hypot(wx - px, wy - py) <= tol_m for px, py in pts)


def _tail_starts_corner(tail: list) -> bool:
    return tail[0].get("corner") in ("inside", "outside") or (len(tail) > 1 and tail[1].get("action") == "reverse")


def tail_repeats_recent_corner(tail: list, recent_corners: list, tol_m: float = 0.15) -> bool:
    if not tail or not recent_corners:
        return False
    return _tail_starts_corner(tail) and is_near_any(tail[0], recent_corners, tol_m=tol_m)


def line_start_for_wp(ring: list, idx: int, target_wp: dict, did_rc: bool):
    if did_rc or idx <= 0:
        return None
    prev_wp = ring[idx - 1]
    if prev_wp.get("action") in ("rotate", "reverse"):
        seg_d = max(0.35, math.hypot(target_wp["x"] - prev_wp["x"], target_wp["y"] - prev_wp["y"]))
        return (target_wp["x"] - seg_d * math.cos(target_wp["yaw"]), target_wp["y"] - seg_d * math.sin(target_wp["yaw"]))
    return (prev_wp["x"], prev_wp["y"])


def next_drive_wp(wps: list, start_idx: int):
    return next(filter(_is_drive_wp, wps[start_idx:]), None)


def _line_yaw_if_far(target_wp: dict, line_s):
    dx, dy = float(target_wp["x"]) - float(line_s[0]), float(target_wp["y"]) - float(line_s[1])
    return math.atan2(dy, dx) if math.hypot(dx, dy) >= 0.05 else None


def edge_goal_yaw(target_wp: dict, line_s):
    lyaw = _line_yaw_if_far(target_wp, line_s) if line_s is not None else None
    return target_wp.get("yaw") if lyaw is None else lyaw


def live_engaged_fresh(mgr) -> bool:
    raw = mgr.get_live_state(force=True)
    if not isinstance(raw, dict) or raw.get("stale"):
        return False
    st = raw.get("status")
    return bool(st.get("engaged")) if isinstance(st, dict) else False


def live_disengaged_fresh(mgr) -> bool:
    raw = mgr.get_live_state(force=True)
    if not isinstance(raw, dict) or raw.get("stale"):
        return False
    st = raw.get("status")
    return isinstance(st, dict) and not st.get("engaged")


def sleep_stack_block_msg(mgr) -> str:
    raw = mgr.get_live_state(force=True)
    if not isinstance(raw, dict) or raw.get("stale"):
        return "Unable to verify robot standby state; try again"
    return "Sleep bridge before putting stack to standby" if (raw.get("status") or {}).get("engaged") else ""


def _live_status_fault(s) -> bool:
    from web.config import status_hazard_active
    return (not isinstance(s, dict)) or (not s.get("engaged")) or status_hazard_active(s)


def live_nav_fault(live: dict) -> bool:
    if not isinstance(live, dict) or live.get("stale"):
        return True
    return _live_status_fault(live.get("status"))


def _fresh_status_or_none(raw):
    if not isinstance(raw, dict) or raw.get("stale"):
        return None
    st = raw.get("status")
    return st if isinstance(st, dict) else {}


def dock_disconnect_allowed(raw, msg: str) -> bool:
    from web.config import status_hazard_active
    from web.nav2_manager_helpers import dock_msg_indicates_disconnect
    live = _fresh_status_or_none(raw)
    if live is None or status_hazard_active(live):
        return False
    return (not live.get("engaged")) or dock_msg_indicates_disconnect(msg)


def fetch_fresh_pre_status(mgr) -> dict:
    raw = mgr.get_live_state(force=True)
    if not isinstance(raw, dict) or raw.get("stale") or not isinstance(raw.get("status"), dict):
        raise RuntimeError("Live robot state stale before mission start")
    return raw["status"]


def undock_live_status(mgr) -> tuple:
    fn = getattr(mgr, "get_live_state", None)
    if not callable(fn):
        return getattr(mgr, "latest_status", None) or {}, ""
    st = _fresh_status_or_none(fn(force=True))
    return (None, "Live robot state stale; cannot verify dock status") if st is None else (st, "")


def undock_skip_for_status(mgr, st: dict) -> bool:
    from driver.robot_backend_ros2 import ros2_undock_service_configured
    from web.brush_guard import _ext_power_active
    from web.standby_helpers import _is_ros2_cmd_vel_backend
    return (not _ext_power_active(st)) or (_is_ros2_cmd_vel_backend(mgr) and not ros2_undock_service_configured())


def fresh_pre_zone_err(cur: dict, still_stale: bool, zname: str) -> str:
    from web.mission_phases_helpers import pre_zone_hazard_reason
    if still_stale:
        return f"Stopped before {zname} (stale live state)"
    if (haz := pre_zone_hazard_reason(cur)):
        return f"Stopped before {zname} ({haz})"
    return "" if cur.get("engaged") else f"Stopped before {zname} (disengaged)"


def uses_nav2_turn_primitives(mgr) -> bool:
    from web.standby_helpers import _is_ros2_cmd_vel_backend
    return _is_ros2_cmd_vel_backend(mgr)


def should_skip_stripe_rotate(runner, stripes: list, idx: int, cur: dict, tracker) -> bool:
    return uses_nav2_turn_primitives(runner.mgr) or runner._skip_orphan_stripe_rotate(stripes, idx, cur, tracker)


def _call_get_live(fn, force: bool):
    if not force:
        return fn()
    try:
        return fn(force=True)
    except TypeError:
        return fn()


def runner_fresh_status(runner, force: bool = False) -> tuple:
    fn = getattr(getattr(runner, "mgr", None), "get_live_state", None)
    raw = _call_get_live(fn, force) if callable(fn) else {}
    if not isinstance(raw, dict):
        return {}, True
    st = raw.get("status")
    return (st if isinstance(st, dict) else {}), bool(raw.get("stale"))


def post_recover_fresh_status(runner, rs: dict, context: str) -> tuple:
    from web.mission_phases_helpers import pre_zone_hazard_reason
    cur, is_stale = runner_fresh_status(runner, force=True)
    if is_stale:
        return None, runner._abort(rs, "fault", f"Stopped {context} (stale live state)", capture_snap=True)
    if (haz := pre_zone_hazard_reason(cur)):
        return None, runner._abort(rs, "fault", f"Stopped {context} ({haz})", capture_snap=True)
    if not cur.get("engaged"):
        return None, runner._abort(rs, "fault", f"Stopped {context} (disengaged)", capture_snap=True)
    return cur, True


def _ros2_recharge_pollable(mgr) -> bool:
    import os
    from driver.robot_backend_ros2 import ros2_dock_service_configured, ros2_undock_service_configured
    from robot_tuning_env import active_robot_backend_state
    from web.mission_helpers_ops import _has_ha_fuel_target, _has_sup_token
    if active_robot_backend_state()[1]:
        return False
    if not (ros2_dock_service_configured() and ros2_undock_service_configured()):
        return False
    return _has_sup_token(os) and _has_ha_fuel_target(mgr, os)


def can_mid_mission_recharge(mgr, dock_after: bool) -> bool:
    from web.standby_helpers import _is_ros2_cmd_vel_backend
    if not dock_after:
        return False
    if not _is_ros2_cmd_vel_backend(mgr):
        return True
    return _ros2_recharge_pollable(mgr)

