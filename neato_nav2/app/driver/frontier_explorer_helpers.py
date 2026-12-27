# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure helpers for FrontierExplorer to keep cyclomatic complexity <= 5."""

import math
import time
from types import SimpleNamespace


def _arc_val_gt(ranges: list, d: int, lds_min_m: float = 0.16, lds_max_m: float = 5.05):
    if not ranges or len(ranges) < 360:
        return None
    from chassis_geom import safe_scan_range
    fv = safe_scan_range(ranges[d % 360])
    return fv if (fv is not None and float(lds_min_m) <= fv <= float(lds_max_m)) else None


def valid_arc_min(ranges: list, lo_deg: int, hi_deg: int, lds_min_m: float = 0.16, lds_max_m: float = 5.05) -> float:
    if not ranges or len(ranges) < 360:
        return 0.0
    vals = list(filter(lambda v: v is not None, map(lambda d: _arc_val_gt(ranges, d, lds_min_m, lds_max_m), range(lo_deg, hi_deg + 1))))
    return min(vals) if vals else 0.0


def _send_stop_wheels_quiet(driver) -> None:
    try:
        driver._send_line("#STOP_WHEELS")
    except Exception:
        pass


def _stop_nav2_wheels_quiet(driver) -> None:
    try:
        driver.backend.stop_wheels()
    except Exception:
        pass


def stop_wheels_quiet(driver) -> None:
    if getattr(getattr(driver, "backend", None), "uses_nav2_controller", False):
        _stop_nav2_wheels_quiet(driver)
    elif getattr(driver, "sock", None) is not None and hasattr(driver, "_send_line"):
        _send_stop_wheels_quiet(driver)


def join_thread_if_other(th, timeout_s: float) -> None:
    import threading
    if th is not None and th.is_alive() and th is not threading.current_thread():
        th.join(timeout=timeout_s)


def timed_out_or_fault(t0: float, max_dur_s: float, driver, fault_fn, low_batt_fn) -> str:
    if (time.monotonic() - t0) >= max_dur_s:
        return "timeout"
    if fault_fn(driver):
        return "fault"
    return "low_battery" if low_batt_fn() else ""


def return_link_lost(driver) -> bool:
    return not getattr(driver, "engaged", False) or getattr(driver, "sock", None) is None


def return_status_terminal(status: str) -> bool:
    return status in ("reached", "abort")


def wait_scan_or_sleep(driver, has_scan: bool, deadline: float) -> None:
    if not has_scan and hasattr(driver, "_wait_fresh_scan"):
        driver._wait_fresh_scan(timeout=min(2.5, max(0.2, deadline - time.monotonic())))
    else:
        time.sleep(0.1)


def driver_on_ext_power(driver) -> bool:
    return getattr(driver, "ext_pwr", 0) == 1 or float(getattr(driver, "vext_v", 0.0)) >= 10.0


def run_srv_undock(driver, log_fn) -> None:
    if not hasattr(driver, "srv_undock"):
        return
    log_fn(driver, "Undocking from charging dock")
    res = driver.srv_undock(None, SimpleNamespace(success=False, message=""))
    if res is not None and not getattr(res, "success", True):
        raise RuntimeError(getattr(res, "message", "Undock failed"))


def handle_unreachable_frontier(exp, gx: float, gy: float, log_fn) -> int:
    with exp._lock:
        exp.failed_goals.append((gx, gy))
    log_fn(exp.driver, f"Frontier ({gx}, {gy}) unreachable")
    return 0


def rotate_near_wall_goal(driver, goal: dict, pose_fn) -> None:
    if goal.get("near_wall") and hasattr(driver, "execute_rotate_primitive"):
        driver.execute_rotate_primitive(pose_fn()[2] + math.pi * 0.5, wait_scan=True)


def run_return_step(exp, reason: str, attempt: int, max_attempts: int, stalls: int):
    if exp._at_start_dock_area():
        return True, stalls
    if not exp._return_leg_ready(reason):
        return False, stalls
    status, progressed = exp._run_return_attempt(attempt, max_attempts)
    if return_status_terminal(status):
        return (status == "reached"), stalls
    stalls = exp._next_return_stalls(status, progressed, stalls)
    return (False if exp._return_step_stop(status, stalls) else None), stalls


def safe_explore_log(driver, msg: str) -> None:
    try:
        driver.get_logger().info(f"[FRONTIER_EXPLORE] {msg}")
    except Exception:
        pass


def set_attr_event(obj, attr: str) -> None:
    ev = getattr(obj, attr, None)
    if ev is not None:
        ev.set()


def ha_switch_off_quiet(drv) -> None:
    try:
        drv.ha_switch(False)
    except Exception:
        pass


def return_nav_ready(exp, reason: str) -> bool:
    return exp._navigate_to_start_dock(reason) and exp._at_start_dock_area() and exp._can_return_drive(reason)


def driver_slam_raw(driver):
    return driver._extract_active_slam_raw()[0] if hasattr(driver, "_extract_active_slam_raw") else None
