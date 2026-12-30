# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat zero-nesting helpers for driver.dock_controller (CC<=5, NEST_PEN=0)."""

import math
import time


def cancel_ev_set(cancel_ev) -> bool:
    return cancel_ev is not None and cancel_ev.is_set()


def wait_scan_step(scan_ev, deadline: float, cancel_ev) -> tuple:
    if cancel_ev_set(cancel_ev):
        return False, True
    rem = min(0.2, max(0.01, deadline - time.monotonic()))
    if scan_ev.wait(timeout=rem):
        return True, True
    return False, False


def clear_named_ev(owner, name: str) -> None:
    if hasattr(owner, name):
        getattr(owner, name).clear()


def steer_speed_mms(d_c: float) -> int:
    if d_c > 0.22:
        return 32
    return 24 if d_c > 0.10 else 18


def dock_yaw_err_from_m(owner, m: dict, wrap_fn) -> float:
    if m.get("fit_ok"):
        return wrap_fn(float(m["wall_yaw"]) - float(m.get("wall_yaw_ref", owner.dock_wall_yaw_ref)))
    return wrap_fn(float(owner.amcl_pose[2]) - float(owner.dock_staging_yaw))


def bump_or_notch_missing(m: dict) -> bool:
    return not (m.get("dock_bumpout") or m.get("dock_notch"))


def dock_bump_err_val(m: dict, lat_off: float):
    if m.get("dock_bumpout") and m.get("bump_y_err") is not None:
        return True, float(m["bump_y_err"]) - lat_off
    return False, None


def dock_close_back_ok(m: dict) -> bool:
    return (not m.get("dock_bumpout")) and bool(m.get("back_fit_ok")) and float(m.get("dist_to_contacts", 1.0)) <= 0.14


def fmt_opt_m(val, signed: bool = False) -> str:
    if val is None:
        return "None"
    return f"{val:+.3f}m" if signed else f"{val:.3f}m"


def fmt_wall_err(m: dict, eff_target: float, use_side_wall: bool) -> str:
    if use_side_wall and m.get("d_wall") is not None:
        return f"{m['d_wall'] - eff_target:+.3f}m"
    return "disabled"


def valid_fwd_range(r, lds_min_m: float = 0.14, lds_max_m: float = 5.0) -> bool:
    from chassis_geom import safe_scan_range
    rf = safe_scan_range(r)
    return rf is not None and lds_min_m <= rf <= lds_max_m


def steer_loop_step(owner, scan_ev, lat_off: float, use_side_wall: bool, eff_target: float, last_steer_ts: float) -> tuple:
    scan_ev.clear()
    got_scan = bool(scan_ev.wait(timeout=0.20))
    if owner._dock_backup_finished():
        return last_steer_ts, True
    if got_scan:
        return owner._try_send_dock_steer(lat_off, use_side_wall, eff_target, last_steer_ts), False
    return last_steer_ts, False


def dock_staging_xy(owner, offsets: tuple, i: int) -> tuple:
    dx_l, dy_l = offsets[i % len(offsets)]
    yaw = float(getattr(owner, "dock_staging_yaw", 0.0) or 0.0)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return owner.dock_staging_x + dx_l * cy - dy_l * sy, owner.dock_staging_y + dx_l * sy + dy_l * cy


def _triple_all_finite(x: float, y: float, yaw: float) -> bool:
    return math.isfinite(x) and math.isfinite(y) and math.isfinite(yaw)


def _seed_triple_finite_non_origin(x: float, y: float, yaw: float) -> bool:
    return _triple_all_finite(x, y, yaw) and (abs(x) >= 1e-4 or abs(y) >= 1e-4 or abs(yaw) >= 1e-4)


def _seed_within_map(owner, x: float, y: float) -> bool:
    if not hasattr(owner, "_pose_in_static_bounds") or getattr(owner, "_static_map", None) is None:
        return True
    return bool(owner._pose_in_static_bounds(x, y))


def valid_undocked_seed(owner, saved) -> bool:
    if not saved or len(saved) < 3:
        return False
    x, y, yaw = float(saved[0]), float(saved[1]), float(saved[2])
    return _seed_triple_finite_non_origin(x, y, yaw) and _seed_within_map(owner, x, y)


def _dock_frame_delta(owner) -> tuple:
    dx = float(owner.amcl_pose[0]) - float(owner.dock_staging_x)
    dy = float(owner.amcl_pose[1]) - float(owner.dock_staging_y)
    yaw = float(getattr(owner, "dock_staging_yaw", 0.0) or 0.0)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return dx * cy + dy * sy, -dx * sy + dy * cy


def staging_step_eval(owner, sx: float, sy: float, i: int, d_before: float, st, no_progress: int, stop_fn) -> tuple:
    if stop_fn(st):
        return st, no_progress, True
    d_after = math.hypot(owner.amcl_pose[0] - sx, owner.amcl_pose[1] - sy)
    if d_after < d_before - 1.5:
        owner.get_logger().warning(f"Staging ({sx:.2f}, {sy:.2f}) attempt {i+1}/6 made {d_before-d_after:.1f}m progress ({owner.last_error}); continuing")
        return st, 0, False
    no_progress += 1
    owner.get_logger().warning(f"Staging ({sx:.2f}, {sy:.2f}) attempt {i+1}/6 failed (st={st}, no_progress={no_progress}/3): {owner.last_error}")
    if no_progress >= 3:
        return st, no_progress, True
    owner._recover_dock_staging_failure(no_progress)
    return st, no_progress, False


def dock_abort_reason(owner) -> bool:
    return bool(owner.goal_cancel_ev.is_set() or not owner._dock_alive())


def in_staging_pose_err(owner, wrap_fn) -> bool:
    lon, lat = _dock_frame_delta(owner)
    return (
        abs(lon) > 0.25
        or abs(lat) > 0.12
        or abs(wrap_fn(owner.amcl_pose[2] - owner.dock_staging_yaw)) > 0.35
    )


def in_staging_box_ok(owner, pre_m, wrap_fn) -> bool:
    lon, lat = _dock_frame_delta(owner)
    near_xy = abs(lon) < 0.45 and abs(lat) < 0.25
    return pre_m is not None and pre_m["d_back"] < 1.15 and near_xy and abs(wrap_fn(owner.amcl_pose[2] - owner.dock_staging_yaw)) < 0.55


def update_dock_odom_target(owner, m: dict, wrap_fn) -> None:
    if not m.get("fit_ok"):
        return
    yaw_err = wrap_fn(float(m["wall_yaw"]) - float(m.get("wall_yaw_ref", owner.dock_wall_yaw_ref)))
    owner._dock_target_odom_th = wrap_fn(float(getattr(owner, "odom_th", 0.0)) - yaw_err)


def _engaged_ready_err(owner) -> str:
    need_sock = not getattr(getattr(owner, "backend", None), "uses_nav2_controller", False)
    if not (owner.engaged and owner.auto_mode):
        return "Engage robot first"
    return "Engage robot first" if (need_sock and not owner.sock) else ""


def _undock_ready_err(owner) -> str:
    return _engaged_ready_err(owner)


def maybe_ros2_undock(owner, res) -> bool:
    from driver.robot_backend_ros2 import ros2_undock_service_configured
    be = getattr(owner, "backend", None)
    if not (be and getattr(be, "uses_nav2_controller", False) and ros2_undock_service_configured()):
        return False
    res.success, res.message = be.call_undock()
    return True


def maybe_ros2_dock(owner, res) -> bool:
    from driver.follow_path_helpers import ros2_dock_already_powered
    from driver.robot_backend_ros2 import publish_ros2_motors_off, ros2_dock_service_configured
    be = getattr(owner, "backend", None)
    if not (be and getattr(be, "uses_nav2_controller", False) and ros2_dock_service_configured()): return False
    publish_ros2_motors_off(owner); owner.vacuum_on = owner.brush_on = owner.side_brush_on = False
    if ros2_dock_already_powered(owner, res): return True
    res.success, res.message = be.call_dock(); return True


def _dock_hazard_err(owner) -> str:
    if getattr(owner, "wheel_drops", False):
        return "Wheel extended (pickup/drop) active"
    return "Cliff sensor hazard active" if getattr(owner, "cliff_active", False) else ""


def undock_abort_reason(owner) -> str:
    from driver.robot_backend_ros2 import ros2_undock_service_configured
    if getattr(getattr(owner, "backend", None), "uses_nav2_controller", False) and not ros2_undock_service_configured():
        return "Undock not supported on ros2_cmd_vel backend"
    return _dock_hazard_err(owner) or _undock_ready_err(owner)


def _dock_unengaged_msg(owner) -> str:
    return _dock_hazard_err(owner) or _engaged_ready_err(owner)


def dock_abort_if_unengaged(owner, res) -> bool:
    from driver.robot_backend_ros2 import ros2_dock_service_configured
    if getattr(getattr(owner, "backend", None), "uses_nav2_controller", False) and not ros2_dock_service_configured():
        res.success, res.message = False, "Dock not supported on ros2_cmd_vel backend"
        return True
    if (msg := _dock_unengaged_msg(owner)):
        res.success, res.message = False, msg
        return True
    return False


def _dock_snap_goal_busy(node) -> bool:
    fn = getattr(node, "_goal_thread_alive", None)
    return bool(callable(fn) and fn())


def _dock_snap_mode_ok(node, mode: int) -> bool:
    from driver.follow_path_helpers import maneuver_busy_name
    if getattr(node, "mode", "") in ("mapping", "remap") or getattr(node, "parallel_slam", False):
        return False
    return int(mode) == 0 and not maneuver_busy_name(node) and not _dock_snap_goal_busy(node)


def _dock_engaged_still(node, vx_s: float) -> bool:
    return bool(getattr(node, "engaged", False)) and not bool(getattr(node, "wheel_drops", False)) and not getattr(node, "_engage_handshake_active", False) and abs(float(vx_s)) < 0.01
def _dock_snap_safe(node, vx_s: float) -> bool:
    return _dock_engaged_still(node, vx_s) and not getattr(node, "cliff_active", False)
def _dock_seated_idle(node, ep: int, mode: int, vx_s: float) -> bool:
    return ep == 1 and _dock_snap_mode_ok(node, mode) and _dock_engaged_still(node, vx_s)
def _clear_wheel_drop_last_err(node) -> None:
    if "wheel" in str(getattr(node, "last_error", "")).lower(): node.last_error = ""
def _clear_dock_seated_latches(node) -> None:
    node.cliff_active = False
    if hasattr(node, "last_error"): node.last_error = ""
def maybe_snap_docked_pose_on_ext_pwr(node, streak: int, mode: int = 0, vx_s: float = 0.0) -> None:
    """Snap live map pose to the dock after 2 consecutive idle ext_pwr=1 frames."""
    if streak != 2 or not (_dock_snap_mode_ok(node, mode) and _dock_engaged_still(node, vx_s)): return
    _clear_dock_seated_latches(node)
    if callable(snap_fn := getattr(node, "_set_docked_seed_pose", None)): snap_fn()
def apply_telem_power_and_drops(node, wd: bool, ep: int, mode: int = 0, vx_s: float = 0.0) -> None:
    node.wheel_drops, node.ext_pwr = wd, ep
    if not wd: node._confirmed_wheel_drop_ev = False; _clear_wheel_drop_last_err(node)
    if ep == 0: node.charging_active = False
    if not _dock_seated_idle(node, ep, mode, vx_s): node._ext_pwr_on_streak = 0; return
    streak = int(getattr(node, "_ext_pwr_on_streak", 0) or 0) + 1; node._ext_pwr_on_streak = streak
    maybe_snap_docked_pose_on_ext_pwr(node, streak, mode, vx_s)

def dock_hazard_active(owner) -> bool:
    return bool(getattr(owner, "wheel_drops", False) or getattr(owner, "cliff_active", False))


def _tier2_power_active(drv) -> bool:
    return int(getattr(drv, "ext_pwr", 0) or 0) != 0 or float(getattr(drv, "vext_v", 0.0) or 0.0) >= 10.0


def _tier2_base_uart_seq(drv) -> int:
    return int(getattr(drv, "_tier2_uart_seq", getattr(drv, "_uart_fault_seq", 0)))


def tier2_restore_blocked(drv) -> bool:
    return (not getattr(drv, "_tier2_sensors_verified", True)) or uart_recover_aborted(drv) or _tier2_power_active(drv) or _tier2_uart_faulted_fresh(drv, _tier2_base_uart_seq(drv))


def _tier2_uart_faulted_fresh(drv, base_seq: int) -> bool:
    return int(getattr(drv, "_uart_fault_seq", 0)) != base_seq


def tier2_restore_still_live(drv, base_seq=None) -> bool:
    fresh_fault = base_seq is not None and _tier2_uart_faulted_fresh(drv, base_seq)
    return bool(getattr(drv, "engaged", False) and getattr(drv, "sock", object()) is not None and not uart_recover_aborted(drv) and not fresh_fault)


def uart_recover_blocked_msg(drv) -> str:
    if getattr(getattr(drv, "backend", None), "uses_nav2_controller", False):
        return "UART recovery is not supported on ros2_cmd_vel backend"
    return "UART recovery blocked by safety hazard" if dock_hazard_active(drv) else ""


def uart_recover_aborted(drv) -> bool:
    ev = getattr(drv, "goal_cancel_ev", None)
    return bool((ev is not None and ev.is_set()) or dock_hazard_active(drv))


def tier1_wait_done(drv) -> bool:
    return bool(drv.uart_recovered_ev.is_set() or drv.uart_dead_ev.is_set() or uart_recover_aborted(drv) or not drv.sock)


def clean_motor_ready_err(drv) -> str:
    if not (getattr(drv, "engaged", False) and getattr(drv, "auto_mode", False)):
        return "Not engaged"
    if (haz := _dock_hazard_err(drv)):
        return haz
    return "External power (dock) active" if _tier2_power_active(drv) else ""


def raise_if_uart_aborted(drv) -> None:
    if uart_recover_aborted(drv):
        raise RuntimeError("Tier-2 handshake blocked by safety hazard or cancel")


def verify_tier2_sensors_and_enable_wheels(drv) -> None:
    chg_ok, dig_ok = drv._verify_tier2_charger(), drv._verify_tier2_digital()
    drv._tier2_sensors_verified = bool(chg_ok and dig_ok)
    raise_if_uart_aborted(drv)
    if not drv._tier2_sensors_verified:
        raise RuntimeError("Tier-2 handshake blocked: sensors unreadable")
    drv._handshake_cmd("SetMotor LWheelEnable RWheelEnable", wait_s=2.5)
    time.sleep(3.0)
    drv._send_geom_config()


def abort_tier2_restore(drv) -> bool:
    from driver.mapping_lifecycle_helpers import _teardown_failed_engage_cmds, teardown_failed_engage
    drv.vacuum_on = drv.brush_on = drv.side_brush_on = False
    if callable(getattr(drv, "_handle_disconnect", None)):
        teardown_failed_engage(drv)
    else:
        _teardown_failed_engage_cmds(drv)
    return False


def _commit_tier2_recovered(drv) -> None:
    drv.uart_fault_active = False
    drv.uart_fault_ev.clear()
    drv.uart_dead_ev.clear()
    drv.stalled_ev.clear()
    drv.uart_recoveries += 1


def _tier2_motors_active(drv) -> bool:
    return bool(getattr(drv, "vacuum_on", False) or getattr(drv, "brush_on", False) or getattr(drv, "side_brush_on", False))


def _enforce_tier2_power_off(drv) -> bool:
    if not (_tier2_power_active(drv) and _tier2_motors_active(drv)):
        return True
    send = getattr(drv, "_send_line", None)
    ok = bool(send("#STOP")) if callable(send) else True
    drv.vacuum_on = drv.brush_on = drv.side_brush_on = False
    return ok


def _tier2_pre_restore_aborted(drv, base_seq: int) -> bool:
    return uart_recover_aborted(drv) or _tier2_uart_faulted_fresh(drv, base_seq)


def _tier2_post_scan_ok(drv, base_seq: int) -> bool:
    return tier2_restore_still_live(drv, base_seq) and _enforce_tier2_power_off(drv) and tier2_restore_still_live(drv, base_seq)


def finish_tier2_restore_impl(drv, saved_vac: bool, saved_brush: bool, saved_profile: str, saved_amcl: list, saved_side_brush: bool = False) -> bool:
    base_seq = _tier2_base_uart_seq(drv)
    if _tier2_pre_restore_aborted(drv, base_seq):
        return abort_tier2_restore(drv)
    drv.auto_mode = drv.engaged = True
    if not drv._tier2_restore_blocked():
        drv.set_motion_profile(saved_profile)
    drv._restore_tier2_motors(saved_vac, saved_brush, saved_side_brush)
    if not _tier2_post_scan_ok(drv, base_seq):
        return abort_tier2_restore(drv)
    drv._wait_fresh_scan(timeout=4.0)
    if not _tier2_post_scan_ok(drv, base_seq):
        return abort_tier2_restore(drv)
    _commit_tier2_recovered(drv)
    drv.publish_initial_pose(saved_amcl[0], saved_amcl[1], saved_amcl[2])
    drv._auto_relocalize_if_drifted(force_global=False)
    drv._clear_costmaps()
    return True


def _dock_hazard_abort_code(owner) -> str:
    if getattr(owner, "wheel_drops", False):
        return "WHEEL_DROP"
    return "CLIFF" if getattr(owner, "cliff_active", False) else ""


def path_send_blocked_impl(drv) -> bool:
    ce = getattr(drv, "goal_cancel_ev", None)
    return bool((ce is not None and ce.is_set()) or not getattr(drv, "engaged", True) or dock_hazard_active(drv) or _tier2_power_active(drv))


def ev_abort_hard_fault(drv) -> bool:
    return bool(dock_hazard_active(drv) or _tier2_power_active(drv))


def _undock_interlock_tripped(drv) -> bool:
    from driver.follow_path_helpers import _dock_cancel_or_seq
    return bool(dock_hazard_active(drv) or _dock_cancel_or_seq(drv, getattr(drv, "_active_maneuver_seq", None)) or getattr(drv, "dock_result", None) in ("WHEEL_DROP", "MOTOR_INTERLOCK", "WATCHDOG"))


def _undock_link_lost(drv) -> bool:
    return (not getattr(drv, "engaged", True)) or getattr(drv, "sock", object()) is None


def undock_move_aborted(drv) -> str:
    if _undock_interlock_tripped(drv) or _undock_link_lost(drv):
        return f"Undock aborted: {getattr(drv, 'last_error', '') or 'safety interlock'}"
    return ""


def prepare_undock_wait(drv) -> bool:
    from driver.follow_path_helpers import prepare_undock_move_locked
    if not prepare_undock_move_locked(drv):
        return False
    drv.move_done_ev.clear()
    for name in ("stalled_ev", "snag_ev", "bumper_ev"):
        clear_named_ev(drv, name)
    return True


def _undock_status_err(st: str) -> str:
    if st == "done":
        return ""
    return "Undock move timed out" if st == "timeout" else f"Undock aborted: {st}"


def _wait_undock_motion(drv) -> str:
    if hasattr(drv, "_wait_motion_ev"):
        return _undock_status_err(drv._wait_motion_ev(drv.move_done_ev, 10.0, allow_dock_power=True))
    if not drv.move_done_ev.wait(timeout=10.0):
        drv._send_line("#STOP")
        return "Undock move timed out"
    return ""


def send_and_wait_undock_move(drv) -> str:
    if not prepare_undock_wait(drv):
        return f"Undock aborted: {getattr(drv, 'last_error', '') or 'safety interlock'}"
    if drv._send_line("#MOVE 340 120") is False:
        return "Undock aborted: robot disconnected"
    return _wait_undock_motion(drv)


def _on_dock_pwr(drv) -> bool:
    return drv.ext_pwr != 0 or float(getattr(drv, "vext_v", 0.0) or 0.0) >= 10.0


def _undock_ext_pwr_still_on(drv) -> bool:
    return _on_dock_pwr(drv) and not undock_move_aborted(drv)


def wait_undock_ext_pwr_clear(drv, timeout_s: float = 4.5) -> str:
    deadline = time.monotonic() + float(timeout_s)
    while time.monotonic() < deadline and _undock_ext_pwr_still_on(drv):
        time.sleep(0.20)
    if (abort_msg := undock_move_aborted(drv)):
        return abort_msg
    return f"Undock failed: robot still on external power (ext_pwr={drv.ext_pwr}, vext={drv.vext_v:.2f}V)" if _on_dock_pwr(drv) else ""


def _clear_rot_events(drv) -> None:
    for name in ("rotate_done_ev", "stalled_ev", "bumper_ev", "snag_ev"):
        if (ev := getattr(drv, name, None)) is not None:
            ev.clear()


def _fallback_dock_rotate(drv, cmd: str) -> bool:
    _clear_rot_events(drv)
    if drv._send_line(cmd) is False:
        return False
    ok = drv._wait_dock_step_ev(drv.rotate_done_ev, 6.0) if hasattr(drv, "_wait_dock_step_ev") else drv.rotate_done_ev.wait(timeout=6.0)
    if not ok:
        drv._send_line("#STOP_WHEELS")
    return bool(ok)


def _dock_link_abort_reason(drv) -> str:
    from driver.follow_path_helpers import _dock_cancel_or_seq
    if _dock_cancel_or_seq(drv, getattr(drv, "_active_maneuver_seq", None)):
        return "CANCELLED"
    return "DISCONNECTED" if _undock_link_lost(drv) else ""


def dock_backup_abort_reason(drv) -> str:
    if drv.dock_result in ("WHEEL_DROP", "MOTOR_INTERLOCK", "WATCHDOG"):
        return drv.dock_result
    return _dock_hazard_abort_code(drv) or _dock_link_abort_reason(drv)


def cancel_and_clear_goal(drv) -> None:
    if hasattr(drv, "cancel_active_goal"): drv.cancel_active_goal()
    if (ev := getattr(drv, "goal_cancel_ev", None)) is not None: ev.clear()


def dock_recover_rotate(drv, dyaw: float) -> None:
    if abs(dyaw) <= 0.15:
        return
    cmd = f"#ROTATE_REL {dyaw:.4f}"
    ok = drv._send_wait_dock_step(cmd, drv.rotate_done_ev, 6.0) if hasattr(drv, "_send_wait_dock_step") else _fallback_dock_rotate(drv, cmd)
    if ok and drv._dock_alive():
        time.sleep(0.2)
