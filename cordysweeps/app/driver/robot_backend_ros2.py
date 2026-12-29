# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Optional ROS 2 topic/service adapters for the common multi-family robot backend."""

import math
import os
import time


_BUMPER_KEYS = ("LSIDE", "LFRONT", "RFRONT", "RSIDE", "LLDS", "RLDS")


def _topic_env(name: str) -> str:
    return os.environ.get(name, "").strip()


def ros2_dock_service_name() -> str:
    """Return configured ROS 2 Trigger service name for docking, or empty string."""
    return _topic_env("NEATO_ROS2_DOCK_SERVICE")


def ros2_undock_service_name() -> str:
    """Return configured ROS 2 Trigger service name for undocking, or empty string."""
    return _topic_env("NEATO_ROS2_UNDOCK_SERVICE")


def ros2_dock_service_configured() -> bool:
    """Return True when an optional ROS 2 dock Trigger service is configured."""
    return bool(ros2_dock_service_name())


def ros2_undock_service_configured() -> bool:
    """Return True when an optional ROS 2 undock Trigger service is configured."""
    return bool(ros2_undock_service_name())


def live_bridge_caps(driver) -> dict:
    """Return bridge capability snapshot with live-refreshed ROS 2 brush RPM freshness."""
    caps = dict(getattr(driver, "bridge_caps", {}) or {})
    if caps.get("proto") == 0 and "brush_rpm" in caps:
        caps["brush_rpm_live"] = _ros2_brush_rpm_live(driver)
    return caps


def bump_stop_cancel_seq(drv) -> None:
    drv._stop_cancel_seq = int(getattr(drv, "_stop_cancel_seq", 0)) + 1


def snapshot_and_cancel_goal(drv) -> int:
    seq = int(getattr(drv, "_stop_cancel_seq", 0))
    if hasattr(drv, "cancel_active_goal"):
        drv.cancel_active_goal()
    return seq


def activate_locked_maneuver(drv, maneuver: str, pre_stop_seq: int) -> str:
    if int(getattr(drv, "_stop_cancel_seq", 0)) != pre_stop_seq:
        return "Cancelled by stop"
    drv.busy_maneuver = maneuver
    if (ev := getattr(drv, "goal_cancel_ev", None)) is not None:
        ev.clear()
    return ""


def ros2_calibrated_fuel_pct(val: float) -> float:
    prof = os.environ.get("NEATO_BATT_PROFILE", "").strip().lower()
    if prof and prof not in ("raw", "direct"):
        from battery_cal import calibrate_battery_pct
        return float(calibrate_battery_pct(val, profile=prof))
    return round(val, 1)


def _ros2_brush_rpm_live(driver) -> bool:
    ts = float(getattr(driver, "_ros2_brush_rpm_ts", 0.0) or 0.0)
    return ts > 0.0 and (time.monotonic() - ts) <= 10.0


def ros2_aux_capabilities(driver) -> dict:
    """Derive capability flags reflecting actual created ROS 2 topics and services."""
    return {
        "accel": getattr(driver, "sub_ros2_imu", None) is not None,
        "side_brush": bool(getattr(driver, "side_brush_enabled", False)),
        "brush_rpm": getattr(driver, "sub_ros2_brush_rpm", None) is not None,
        "brush_rpm_live": _ros2_brush_rpm_live(driver),
        "dock_service": getattr(driver, "cli_ros2_dock", None) is not None,
        "undock_service": getattr(driver, "cli_ros2_undock", None) is not None,
    }


def _safe_float(val) -> float:
    if val is None or isinstance(val, bool):
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError, OverflowError):
        return float("nan")


def quat_to_pitch_roll_deg(ori) -> tuple:
    """Convert a ROS geometry_msgs Quaternion into (pitch_deg, roll_deg), or (nan, nan)."""
    try:
        x, y, z, w = float(ori.x), float(ori.y), float(ori.z), float(ori.w)
    except (TypeError, ValueError, AttributeError):
        return float("nan"), float("nan")
    if not all(math.isfinite(c) for c in (x, y, z, w)):
        return float("nan"), float("nan")
    norm2 = x * x + y * y + z * z + w * w
    if norm2 <= 1e-12:
        return float("nan"), float("nan")
    inv = 1.0 / math.sqrt(norm2)
    x, y, z, w = x * inv, y * inv, z * inv, w * inv
    sin_p = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.degrees(math.asin(sin_p))
    roll = math.degrees(math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
    return pitch, roll


def _stop_and_notify(backend, driver, ev_name: str = "") -> None:
    if hasattr(backend, "stop_wheels"):
        backend.stop_wheels()
    ev = getattr(driver, ev_name, None) if ev_name else None
    if ev is not None:
        ev.set()
    if hasattr(driver, "_notify_motion"):
        driver._notify_motion()


def _parse_bumper_mask(msg) -> int:
    raw = getattr(msg, "data", 0)
    if isinstance(raw, bool):
        return 0
    try:
        return max(0, min(63, int(raw)))
    except (TypeError, ValueError):
        return 0


def _bumper_state_from_mask(bmask: int) -> dict:
    return {k: bool(bmask & (1 << idx)) for idx, k in enumerate(_BUMPER_KEYS)}


def _bumpers_to_mask(bumpers: dict) -> int:
    return sum((1 << idx) for idx, k in enumerate(_BUMPER_KEYS) if bool(bumpers.get(k)))


def _set_hazard_events(driver) -> None:
    for ev_name in ("obstacle_ev", "goal_cancel_ev", "move_done_ev", "rotate_done_ev", "dock_ev"):
        ev = getattr(driver, ev_name, None)
        if ev is not None:
            ev.set()


def _halt_ros2_hazard(backend, driver, err_msg: str) -> None:
    if hasattr(backend, "stop_wheels"):
        backend.stop_wheels()
    publish_ros2_motors_off(driver)
    driver.vacuum_on = driver.brush_on = driver.side_brush_on = False
    if not getattr(driver, "last_error", ""):
        driver.last_error = err_msg
    _set_hazard_events(driver)
    if hasattr(driver, "_notify_motion"):
        driver._notify_motion()


def ingest_ros2_bumper(backend, driver, msg) -> None:
    """Ingest std_msgs/Int32 bumper bitmask (bits 0..5) and halt on newly pressed contact."""
    bmask = _parse_bumper_mask(msg)
    prev_mask = _bumpers_to_mask(getattr(driver, "bumpers", None) or {})
    if hasattr(driver, "_update_front_bumper_onsets"):
        driver._update_front_bumper_onsets(bmask, time.monotonic())
    driver.bumpers = _bumper_state_from_mask(bmask)
    if bmask & ~prev_mask:
        _stop_and_notify(backend, driver, "bumper_ev")


def ingest_ros2_cliff(backend, driver, msg) -> None:
    """Ingest std_msgs/Bool cliff trigger, latching cliff_active and halting motion/motors."""
    if bool(getattr(msg, "data", False)):
        driver.cliff_active = True
        _halt_ros2_hazard(backend, driver, "Cliff hazard detected")


def ingest_ros2_wheel_drop(backend, driver, msg) -> None:
    """Ingest std_msgs/Bool wheel-drop state, halting and latching an error when active."""
    active = bool(getattr(msg, "data", False))
    driver.wheel_drops = active
    if active:
        _halt_ros2_hazard(backend, driver, "Wheel extended (pickup/drop) triggered safe stop")


def ingest_ros2_imu(driver, msg) -> None:
    """Ingest sensor_msgs/Imu orientation into pitch/roll tilt tracking."""
    ori = getattr(msg, "orientation", None)
    if ori is None:
        return
    pitch, roll = quat_to_pitch_roll_deg(ori)
    if not (math.isfinite(pitch) and math.isfinite(roll)):
        return
    if hasattr(driver, "_record_telem_tilt"):
        driver._record_telem_tilt(pitch, roll)
    else:
        driver.tilt_pitch_deg, driver.tilt_roll_deg = pitch, roll
    _check_imu_tilt_hazard(driver)


def abort_active_goal_on_dock(driver) -> None:
    ev = getattr(driver, "goal_cancel_ev", None)
    if ev is not None:
        ev.set()
    notify = getattr(driver, "_notify_motion", None)
    if callable(notify):
        notify()


def _ros2_tilt_eligible(driver) -> bool:
    from driver.dock_controller_helpers import dock_hazard_active
    ev = getattr(driver, "goal_cancel_ev", None)
    return bool(getattr(driver, "engaged", False) and not dock_hazard_active(driver) and not (ev is not None and ev.is_set()))


def _ros2_motion_active(driver) -> bool:
    if not _ros2_tilt_eligible(driver):
        return False
    moving = abs(float(getattr(driver, "vx", 0.0))) > 0.015 or abs(float(getattr(driver, "vth", 0.0))) > 0.05
    return moving or getattr(driver, "nav_state", "") == "navigating"


def _eval_and_trip_ros2_tilt(driver) -> None:
    from driver.localization_helpers import calibrated_tilt_deg, eval_sustained_tilt_hazard, trip_terrain_hazard
    now_c = time.monotonic()
    tripped, reason, since = eval_sustained_tilt_hazard(
        calibrated_tilt_deg(driver), float(getattr(driver, "_tilt_hazard_since_ts", 0.0)), now_c,
        1, getattr(driver, "busy_maneuver", None), float(getattr(driver, "_last_terrain_hazard_ts", 0.0)),
        float(getattr(driver, "terrain_tilt_thresh_deg", 3.5)), bool(getattr(driver, "_in_corner_maneuver", False)),
    )
    driver._tilt_hazard_since_ts = since
    if tripped:
        publish_ros2_motors_off(driver)
        driver.vacuum_on = driver.brush_on = driver.side_brush_on = False
        trip_terrain_hazard(driver, now_c, reason, log_prefix="ROS 2 IMU tilt")


def _check_imu_tilt_hazard(driver) -> None:
    from driver.localization_helpers import _get_tilt_lock
    with _get_tilt_lock(driver):
        if not (hasattr(driver, "snag_ev") and hasattr(driver, "move_done_ev") and _ros2_motion_active(driver)):
            driver._tilt_hazard_since_ts = 0.0
            return
        _eval_and_trip_ros2_tilt(driver)


def ingest_ros2_brush_rpm(driver, msg) -> None:
    """Ingest std_msgs/Float32 brush RPM telemetry when finite and non-negative."""
    val = _safe_float(getattr(msg, "data", float("nan")))
    if math.isfinite(val) and val >= 0.0:
        driver.brush_rpm = int(round(val))
        driver._ros2_brush_rpm_ts = time.monotonic()
        caps = getattr(driver, "bridge_caps", None)
        if isinstance(caps, dict) and "brush_rpm" in caps:
            caps["brush_rpm_live"] = True


def publish_ros2_float(driver, attr: str, value: float) -> bool:
    """Publish a std_msgs/Float32 command on ``driver.<attr>`` if configured."""
    pub = getattr(driver, attr, None)
    if pub is None:
        return False
    from std_msgs.msg import Float32
    msg = Float32()
    msg.data = float(value)
    pub.publish(msg)
    return True


def publish_ros2_bool(driver, attr: str, value: bool) -> bool:
    """Publish a std_msgs/Bool command on ``driver.<attr>`` if configured."""
    pub = getattr(driver, attr, None)
    if pub is None:
        return False
    from std_msgs.msg import Bool
    msg = Bool()
    msg.data = bool(value)
    pub.publish(msg)
    return True


def publish_ros2_motors_off(driver) -> None:
    """Zero any configured optional ROS 2 vacuum, brush, and side-brush command topics."""
    publish_ros2_float(driver, "pub_ros2_vacuum", 0.0)
    publish_ros2_float(driver, "pub_ros2_brush", 0.0)
    publish_ros2_bool(driver, "pub_ros2_side_brush", False)


def _ros2_service_timeout_s(env_name: str, default_s: float, lo: float, hi: float) -> float:
    raw = _topic_env(env_name)
    val = _safe_float(raw) if raw else float("nan")
    return max(lo, min(hi, val)) if math.isfinite(val) else default_s


def ros2_dock_timeout_s() -> float:
    """Return timeout in seconds for optional ROS 2 dock Trigger service."""
    return _ros2_service_timeout_s("NEATO_ROS2_DOCK_TIMEOUT_S", 120.0, 5.0, 600.0)


def ros2_undock_timeout_s() -> float:
    """Return timeout in seconds for optional ROS 2 undock Trigger service."""
    return _ros2_service_timeout_s("NEATO_ROS2_UNDOCK_TIMEOUT_S", 30.0, 5.0, 120.0)


def _future_abort_state(deadline: float, cancel_ev) -> str:
    if cancel_ev is not None and cancel_ev.is_set():
        return "cancelled"
    return "timeout" if time.monotonic() >= deadline else ""


def _wait_future(future, timeout_s: float, cancel_ev=None) -> str:
    deadline = time.monotonic() + max(0.5, float(timeout_s))
    while not future.done():
        if (st := _future_abort_state(deadline, cancel_ev)):
            return st
        time.sleep(0.05)
    return "done"


def _is_ev_set(cancel_ev) -> bool:
    return cancel_ev is not None and cancel_ev.is_set()


def _rclpy_ctx_down() -> bool:
    import sys
    mod = sys.modules.get("rclpy")
    ok_fn = getattr(mod, "ok", None) if mod is not None else None
    return bool(callable(ok_fn) and not ok_fn())


def _sleep_fast_miss(t0: float, deadline: float) -> None:
    if (time.monotonic() - t0) < 0.02:
        time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))


def _service_ready_step(client, deadline: float, cancel_ev) -> str:
    if _is_ev_set(cancel_ev):
        return "cancelled"
    rem = deadline - time.monotonic()
    if rem <= 0.0 or _rclpy_ctx_down():
        return "unavailable"
    t0 = time.monotonic()
    if client.wait_for_service(timeout_sec=min(0.25, rem)):
        return "ready"
    _sleep_fast_miss(t0, deadline)
    return ""


def _wait_service_ready(client, timeout_s: float, cancel_ev) -> str:
    deadline = time.monotonic() + max(0.05, min(3.0, float(timeout_s)))
    while not (st := _service_ready_step(client, deadline, cancel_ev)):
        pass
    return st


def _trigger_client_ready(client, label: str, timeout_s: float, cancel_ev=None) -> str:
    if _is_ev_set(cancel_ev):
        return f"{label} ROS 2 service cancelled"
    if client is None:
        return f"{label} ROS 2 service not configured"
    st = _wait_service_ready(client, timeout_s, cancel_ev)
    return "" if st == "ready" else f"{label} ROS 2 service {st}"


def _cleanup_timed_out_future(client, future) -> None:
    if hasattr(future, "cancel"):
        future.cancel()
    if hasattr(client, "remove_pending_request"):
        try:
            client.remove_pending_request(future)
        except Exception:
            pass


def _read_trigger_result(future, label: str) -> tuple:
    try:
        res = future.result()
    except Exception as exc:
        return False, f"{label} ROS 2 service error: {exc}"
    return (bool(res.success), str(res.message or "")) if res is not None else (False, f"{label} ROS 2 service returned no result")


def call_ros2_trigger_service(client, label: str, timeout_s: float = 15.0, cancel_ev=None) -> tuple:
    """Call an optional ROS 2 std_srvs/Trigger client and return ``(success, message)``."""
    if (err := _trigger_client_ready(client, label, timeout_s, cancel_ev=cancel_ev)):
        return False, err
    if _is_ev_set(cancel_ev):
        return False, f"{label} ROS 2 service cancelled"
    from std_srvs.srv import Trigger
    future = client.call_async(Trigger.Request())
    st = _wait_future(future, timeout_s, cancel_ev=cancel_ev)
    if st != "done":
        _cleanup_timed_out_future(client, future)
        return False, f"{label} ROS 2 service {'cancelled' if st == 'cancelled' else 'timed out'}"
    return _read_trigger_result(future, label)


def _import_msg_cls(module: str, attr: str, driver):
    try:
        return getattr(__import__(module, fromlist=[attr]), attr)
    except Exception as exc:
        log = driver.get_logger() if hasattr(driver, "get_logger") else None
        if log is not None:
            log.warning(f"[ROS2_AUX] Skipping {module}.{attr}: {exc}")
        return None


def _try_make_pub(driver, msg_cls, env_name: str, attr: str) -> None:
    topic = _topic_env(env_name)
    setattr(driver, attr, driver.create_publisher(msg_cls, topic, 10) if (topic and msg_cls) else None)


def _try_make_sub(driver, msg_cls, env_name: str, attr: str, cb) -> None:
    topic = _topic_env(env_name)
    setattr(driver, attr, driver.create_subscription(msg_cls, topic, cb, 10, callback_group=driver.cb_group) if (topic and msg_cls) else None)


def _try_make_cli(driver, srv_cls, env_name: str, attr: str) -> None:
    name = _topic_env(env_name)
    setattr(driver, attr, driver.create_client(srv_cls, name, callback_group=driver.cb_group) if (name and srv_cls) else None)


def init_ros2_aux_interfaces(driver, backend) -> None:
    """Create optional ROS 2 motor publishers, sensor subscriptions, and dock/undock clients."""
    f32 = _import_msg_cls("std_msgs.msg", "Float32", driver)
    bmsg = _import_msg_cls("std_msgs.msg", "Bool", driver)
    i32 = _import_msg_cls("std_msgs.msg", "Int32", driver)
    imu = _import_msg_cls("sensor_msgs.msg", "Imu", driver)
    trig = _import_msg_cls("std_srvs.srv", "Trigger", driver)
    _try_make_pub(driver, f32, "NEATO_ROS2_VACUUM_TOPIC", "pub_ros2_vacuum")
    _try_make_pub(driver, f32, "NEATO_ROS2_BRUSH_TOPIC", "pub_ros2_brush")
    _try_make_pub(driver, bmsg, "NEATO_ROS2_SIDE_BRUSH_TOPIC", "pub_ros2_side_brush")
    _try_make_sub(driver, i32, "NEATO_ROS2_BUMPER_TOPIC", "sub_ros2_bumper", lambda m: ingest_ros2_bumper(backend, driver, m))
    _try_make_sub(driver, bmsg, "NEATO_ROS2_CLIFF_TOPIC", "sub_ros2_cliff", lambda m: ingest_ros2_cliff(backend, driver, m))
    _try_make_sub(driver, bmsg, "NEATO_ROS2_WHEEL_DROP_TOPIC", "sub_ros2_wheel_drop", lambda m: ingest_ros2_wheel_drop(backend, driver, m))
    _try_make_sub(driver, imu, "NEATO_ROS2_IMU_TOPIC", "sub_ros2_imu", lambda m: ingest_ros2_imu(driver, m))
    _try_make_sub(driver, f32, "NEATO_ROS2_BRUSH_RPM_TOPIC", "sub_ros2_brush_rpm", lambda m: ingest_ros2_brush_rpm(driver, m))
    _try_make_cli(driver, trig, "NEATO_ROS2_DOCK_SERVICE", "cli_ros2_dock")
    _try_make_cli(driver, trig, "NEATO_ROS2_UNDOCK_SERVICE", "cli_ros2_undock")


def _wrapped_angle_diff(angle_min: float, angle_inc: float, deg: int) -> float:
    ang = math.radians(deg)
    return ((ang - angle_min) if angle_inc > 0 else (angle_min - ang)) % (2.0 * math.pi)


def _scan_ray_index(n_rays: int, angle_min: float, angle_inc: float, deg: int) -> int:
    step = abs(angle_inc)
    diff = _wrapped_angle_diff(angle_min, angle_inc, deg)
    idx = int(round(diff / step))
    if idx == n_rays and abs(2.0 * math.pi - diff) <= 0.51 * step:
        return 0
    return idx if (0 <= idx < n_rays and abs(diff - idx * step) <= step) else -1


def _resample_scan_ray(ranges_in: list, angle_min: float, angle_inc: float, deg: int, r_min: float, r_max: float) -> float:
    idx = _scan_ray_index(len(ranges_in), angle_min, angle_inc, deg)
    if idx < 0:
        return float("inf")
    val = _safe_float(ranges_in[idx])
    return val if (math.isfinite(val) and r_min <= val <= r_max) else float("inf")


def _scan_msg_params(msg) -> tuple:
    raw = getattr(msg, "ranges", None)
    inc = getattr(msg, "angle_increment", 0.0)
    amin = getattr(msg, "angle_min", 0.0)
    return ([] if raw is None else list(raw)), _safe_float(inc), _safe_float(amin)


def _scan_inc_invalid(raw: list, inc: float, amin: float) -> bool:
    return not raw or not math.isfinite(inc) or not math.isfinite(amin) or abs(inc) < 1e-9


def resample_laser_scan(msg, r_min: float, r_max: float) -> tuple:
    """Resample an arbitrary LaserScan message into a 360-degree array and valid ray count."""
    raw, inc, amin = _scan_msg_params(msg)
    if _scan_inc_invalid(raw, inc, amin):
        return [float("inf")] * 360, 0
    out = [_resample_scan_ray(raw, amin, inc, deg, r_min, r_max) for deg in range(360)]
    return out, sum(map(math.isfinite, out))

