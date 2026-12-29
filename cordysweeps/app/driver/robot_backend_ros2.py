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


def ros2_aux_capabilities(driver) -> dict:
    """Derive capability flags reflecting configured optional ROS 2 topics/services."""
    return {
        "accel": bool(_topic_env("NEATO_ROS2_IMU_TOPIC")),
        "side_brush": bool(getattr(driver, "side_brush_enabled", False) or _topic_env("NEATO_ROS2_SIDE_BRUSH_TOPIC")),
        "dock_service": ros2_dock_service_configured(),
        "undock_service": ros2_undock_service_configured(),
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


def _any_bumper_active(bumpers: dict) -> bool:
    return any(bool(bumpers.get(k)) for k in _BUMPER_KEYS)


def ingest_ros2_bumper(backend, driver, msg) -> None:
    """Ingest std_msgs/Int32 bumper bitmask (bits 0..5) and halt on new contact."""
    bmask = _parse_bumper_mask(msg)
    was_any = _any_bumper_active(getattr(driver, "bumpers", None) or {})
    if hasattr(driver, "_update_front_bumper_onsets"):
        driver._update_front_bumper_onsets(bmask, time.monotonic())
    driver.bumpers = _bumper_state_from_mask(bmask)
    if bmask and not was_any:
        _stop_and_notify(backend, driver, "bumper_ev")


def ingest_ros2_cliff(backend, driver, msg) -> None:
    """Ingest std_msgs/Bool cliff trigger and halt wheels on hazard."""
    if not bool(getattr(msg, "data", False)):
        return
    _stop_and_notify(backend, driver, "obstacle_ev")


def ingest_ros2_wheel_drop(backend, driver, msg) -> None:
    """Ingest std_msgs/Bool wheel-drop state, halting and latching an error when active."""
    active = bool(getattr(msg, "data", False))
    driver.wheel_drops = active
    if not active:
        return
    if not getattr(driver, "last_error", ""):
        driver.last_error = "Wheel extended (pickup/drop) triggered safe stop"
    _stop_and_notify(backend, driver, "obstacle_ev")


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


def _check_imu_tilt_hazard(driver) -> None:
    if hasattr(driver, "snag_ev") and hasattr(driver, "move_done_ev") and hasattr(driver, "_send_line"):
        from driver.localization_helpers import check_direct_tilt_hazard
        check_direct_tilt_hazard(driver, time.monotonic())


def ingest_ros2_brush_rpm(driver, msg) -> None:
    """Ingest std_msgs/Float32 brush RPM telemetry when finite and non-negative."""
    val = _safe_float(getattr(msg, "data", float("nan")))
    if math.isfinite(val) and val >= 0.0:
        driver.brush_rpm = int(round(val))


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


def _wait_future(future, timeout_s: float) -> bool:
    deadline = time.monotonic() + max(0.5, float(timeout_s))
    while not future.done():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)
    return True


def _trigger_client_ready(client, label: str, timeout_s: float) -> str:
    if client is None:
        return f"{label} ROS 2 service not configured"
    return "" if client.wait_for_service(timeout_sec=min(3.0, timeout_s)) else f"{label} ROS 2 service unavailable"


def call_ros2_trigger_service(client, label: str, timeout_s: float = 15.0) -> tuple:
    """Call an optional ROS 2 std_srvs/Trigger client and return ``(success, message)``."""
    if (err := _trigger_client_ready(client, label, timeout_s)):
        return False, err
    from std_srvs.srv import Trigger
    future = client.call_async(Trigger.Request())
    if not _wait_future(future, timeout_s):
        return False, f"{label} ROS 2 service timed out"
    res = future.result()
    return (bool(res.success), str(res.message or "")) if res is not None else (False, f"{label} ROS 2 service returned no result")


def _try_make_pub(driver, msg_cls, env_name: str, attr: str) -> None:
    topic = _topic_env(env_name)
    setattr(driver, attr, driver.create_publisher(msg_cls, topic, 10) if topic else None)


def _try_make_sub(driver, msg_cls, env_name: str, attr: str, cb) -> None:
    topic = _topic_env(env_name)
    setattr(driver, attr, driver.create_subscription(msg_cls, topic, cb, 10, callback_group=driver.cb_group) if topic else None)


def _try_make_cli(driver, srv_cls, env_name: str, attr: str) -> None:
    name = _topic_env(env_name)
    setattr(driver, attr, driver.create_client(srv_cls, name, callback_group=driver.cb_group) if name else None)


def init_ros2_aux_interfaces(driver, backend) -> None:
    """Create optional ROS 2 motor publishers, sensor subscriptions, and dock/undock clients."""
    try:
        from sensor_msgs.msg import Imu
        from std_msgs.msg import Bool, Float32, Int32
        from std_srvs.srv import Trigger
    except Exception:
        return
    _try_make_pub(driver, Float32, "NEATO_ROS2_VACUUM_TOPIC", "pub_ros2_vacuum")
    _try_make_pub(driver, Float32, "NEATO_ROS2_BRUSH_TOPIC", "pub_ros2_brush")
    _try_make_pub(driver, Bool, "NEATO_ROS2_SIDE_BRUSH_TOPIC", "pub_ros2_side_brush")
    _try_make_sub(driver, Int32, "NEATO_ROS2_BUMPER_TOPIC", "sub_ros2_bumper", lambda m: ingest_ros2_bumper(backend, driver, m))
    _try_make_sub(driver, Bool, "NEATO_ROS2_CLIFF_TOPIC", "sub_ros2_cliff", lambda m: ingest_ros2_cliff(backend, driver, m))
    _try_make_sub(driver, Bool, "NEATO_ROS2_WHEEL_DROP_TOPIC", "sub_ros2_wheel_drop", lambda m: ingest_ros2_wheel_drop(backend, driver, m))
    _try_make_sub(driver, Imu, "NEATO_ROS2_IMU_TOPIC", "sub_ros2_imu", lambda m: ingest_ros2_imu(driver, m))
    _try_make_sub(driver, Float32, "NEATO_ROS2_BRUSH_RPM_TOPIC", "sub_ros2_brush_rpm", lambda m: ingest_ros2_brush_rpm(driver, m))
    _try_make_cli(driver, Trigger, "NEATO_ROS2_DOCK_SERVICE", "cli_ros2_dock")
    _try_make_cli(driver, Trigger, "NEATO_ROS2_UNDOCK_SERVICE", "cli_ros2_undock")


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

