# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pluggable common robot hardware backend across TCP:9100 bridges and ROS 2 transports."""

import math
import os
import time

from geometry_msgs.msg import Twist

from driver.geom_utils import quat_to_yaw
from driver.robot_backend_ros2 import (
    _resample_scan_ray,  # noqa: F401
    _safe_float as _safe_scan_float,
    _scan_ray_index,  # noqa: F401
    call_ros2_trigger_service,
    publish_ros2_bool,
    publish_ros2_float,
    publish_ros2_motors_off,
    resample_laser_scan as _resample_laser_scan,
    ros2_aux_capabilities,
    ros2_dock_timeout_s,
    ros2_undock_timeout_s,
)
from launch_geom import publish_laser_tf_enabled


_DEFAULT_ESP_CAPS = {
    "gen": 3, "proto": 1, "tap": False, "accel": True,
    "analog": True, "wall": True, "side_brush": False, "roam": False,
}

_ROS2_CAPS = {
    "gen": 0, "proto": 0, "tap": False, "accel": False,
    "analog": False, "wall": False, "side_brush": False, "roam": False,
}


class RobotBackend:
    """Abstract interface separating CordySweepsDriver navigation from robot transport."""

    name = "base"
    uses_nav2_controller = False

    def __init__(self, driver):
        self.driver = driver

    def is_connected(self) -> bool:
        raise NotImplementedError

    def engage(self) -> tuple[bool, str]:
        raise NotImplementedError

    def disengage(self) -> tuple[bool, str]:
        raise NotImplementedError

    def stop(self) -> tuple[bool, str]:
        raise NotImplementedError

    def stop_wheels(self) -> bool:
        return bool(self.stop()[0])

    def send_velocity(self, lin_x: float, ang_z: float) -> bool:
        raise NotImplementedError

    def set_vacuum(self, on: bool, pct: int = 0) -> tuple[bool, str]:
        raise NotImplementedError

    def set_brush(self, on: bool, rpm: int = 0) -> tuple[bool, str]:
        raise NotImplementedError

    def set_side_brush(self, on: bool) -> tuple[bool, str]:
        raise NotImplementedError

    def capabilities(self) -> dict:
        return dict(_DEFAULT_ESP_CAPS)


class CommonRobotBackend(RobotBackend):
    """Unified multi-family robot backend base shared across TCP:9100 bridge and ROS 2 transports."""

    transport = "bridge"


class Esp32BridgeBackend(CommonRobotBackend):
    """Default TCP:9100 bridge transport (ESP32 and standalone rooted Linux vacuum bridges)."""

    name = "esp32_bridge"
    transport = "bridge"
    uses_nav2_controller = False

    def is_connected(self) -> bool:
        d = self.driver
        return bool(getattr(d, "engaged", False) and getattr(d, "auto_mode", False) and getattr(d, "sock", None))

    def engage(self) -> tuple[bool, str]:
        return True, "Handled by ESP32 bridge handshake"

    def disengage(self) -> tuple[bool, str]:
        return True, "Handled by ESP32 bridge disengage"

    def stop(self) -> tuple[bool, str]:
        d = self.driver
        sent = bool(d._send_line("#STOP")) if getattr(d, "sock", None) else False
        return sent, ("Sent #STOP" if sent else "Bridge disconnected")

    def stop_wheels(self) -> bool:
        d = self.driver
        return bool(d._send_line("#STOP_WHEELS")) if getattr(d, "sock", None) else False

    def send_velocity(self, lin_x: float, ang_z: float) -> bool:
        d = self.driver
        if not self.is_connected():
            return False
        lx, az = float(lin_x), float(ang_z)
        if not (math.isfinite(lx) and math.isfinite(az)):
            return bool(d._send_line("#VEL 0.000 0.000"))
        max_v = float(getattr(d, "max_linear_vel", 0.22))
        max_w = float(getattr(d, "max_angular_vel", 0.75))
        return bool(d._send_line(f"#VEL {max(-max_v, min(max_v, lx)):.3f} {max(-max_w, min(max_w, az)):.3f}"))

    def _send_esp_line_if_active(self, line: str) -> bool:
        d = self.driver
        if getattr(d, "sock", None) and getattr(d, "auto_mode", False):
            return bool(d._send_line(line))
        return True

    def _set_esp_tool(self, attr: str, line: str, on: bool, msg_on: str, msg_off: str) -> tuple[bool, str]:
        if on and not self.is_connected():
            return False, "Not engaged"
        if not self._send_esp_line_if_active(line):
            return False, "Failed to send command to bridge"
        setattr(self.driver, attr, bool(on))
        return True, (msg_on if on else msg_off)

    def set_vacuum(self, on: bool, pct: int = 0) -> tuple[bool, str]:
        p = int(pct)
        return self._set_esp_tool("vacuum_on", f"#VAC {p if on else 0}", on, f"Vacuum ON ({p}%)", "Vacuum OFF")

    def set_brush(self, on: bool, rpm: int = 0) -> tuple[bool, str]:
        r = int(rpm)
        return self._set_esp_tool("brush_on", f"#BRUSH {r if on else 0}", on, f"Brush ON ({r} RPM)", "Brush OFF")

    def _side_brush_skip(self, on: bool) -> str:
        if not self.capabilities().get("side_brush"):
            return "Side brush not supported by bridge"
        return "Side brush disabled in config" if (on and not getattr(self.driver, "side_brush_enabled", False)) else ""

    def set_side_brush(self, on: bool) -> tuple[bool, str]:
        if (skip := self._side_brush_skip(on)):
            if not on:
                self.driver.side_brush_on = False
            return True, skip
        return self._set_esp_tool("side_brush_on", "#SIDE_BRUSH 100" if on else "#SIDE_BRUSH 0", on, "Side brush ON", "Side brush OFF")

    def capabilities(self) -> dict:
        return dict(getattr(self.driver, "bridge_caps", None) or _DEFAULT_ESP_CAPS)


def _ros2_motor_default(driver, attr: str, fallback: int) -> int:
    fn = getattr(driver, attr, None)
    return int(fn()) if callable(fn) else int(fallback)


class StandardRos2Backend(CommonRobotBackend):
    """Generic ROS 2 transport publishing /cmd_vel and optional motor/sensor/dock interfaces."""

    name = "ros2_cmd_vel"
    transport = "ros2_cmd_vel"
    uses_nav2_controller = True

    def is_connected(self) -> bool:
        d = self.driver
        return bool(getattr(d, "engaged", False) and getattr(d, "auto_mode", False))

    def _publish_twist(self, lin_x: float, ang_z: float) -> bool:
        pub = getattr(self.driver, "pub_cmd_vel", None)
        if pub is None:
            return False
        msg = Twist()
        msg.linear.x = float(lin_x)
        msg.angular.z = float(ang_z)
        pub.publish(msg)
        return True

    def engage(self) -> tuple[bool, str]:
        d = self.driver
        d.engaged = True
        d.auto_mode = True
        d.bridge_caps = self.capabilities()
        return True, "Engaged standard ROS 2 /cmd_vel backend"

    @staticmethod
    def _cancel_driver_goal(d) -> None:
        if hasattr(d, "cancel_active_goal"):
            d.cancel_active_goal()
            return
        from driver.follow_path_helpers import cancel_follow_path_handle
        cancel_follow_path_handle(d)

    def disengage(self) -> tuple[bool, str]:
        from driver.follow_path_helpers import bump_stop_cancel_seq
        d = self.driver; bump_stop_cancel_seq(d); self._cancel_driver_goal(d)
        self._publish_twist(0.0, 0.0); publish_ros2_motors_off(d)
        d.engaged = d.auto_mode = d.vacuum_on = d.brush_on = d.side_brush_on = False
        return True, "Disengaged ROS 2 backend"

    def stop(self) -> tuple[bool, str]:
        from driver.robot_backend_ros2 import bump_stop_cancel_seq
        d = self.driver; bump_stop_cancel_seq(d); self._cancel_driver_goal(d)
        self._publish_twist(0.0, 0.0); publish_ros2_motors_off(d)
        d.vacuum_on = d.brush_on = d.side_brush_on = False
        return True, "Stopped ROS 2 /cmd_vel robot"

    def stop_wheels(self) -> bool:
        from driver.follow_path_helpers import cancel_follow_path_handle
        cancel_follow_path_handle(self.driver)
        return self._publish_twist(0.0, 0.0)

    def _velocity_blocked_wheel_drop(self) -> bool:
        if not (getattr(self.driver, "wheel_drops", False) or getattr(self.driver, "cliff_active", False) or self._docked_power_interlock()):
            return False
        self._publish_twist(0.0, 0.0)
        return True

    def _docked_power_interlock(self) -> bool:
        d = self.driver
        return int(getattr(d, "ext_pwr", 0) or 0) == 1 or float(getattr(d, "vext_v", 0.0) or 0.0) >= 10.0

    def _hazard_tool_err(self) -> str:
        if getattr(self.driver, "wheel_drops", False):
            return "Wheel extended (pickup/drop) active"
        if getattr(self.driver, "cliff_active", False):
            return "Cliff hazard active"
        return "Docked power interlock active" if self._docked_power_interlock() else ""

    def send_velocity(self, lin_x: float, ang_z: float) -> bool:
        if self._velocity_blocked_wheel_drop() or not self.is_connected():
            return False
        lx, az = float(lin_x), float(ang_z)
        if not (math.isfinite(lx) and math.isfinite(az)):
            return self._publish_twist(0.0, 0.0)
        d = self.driver
        max_v = float(getattr(d, "max_linear_vel", 0.22))
        max_w = float(getattr(d, "max_angular_vel", 0.75))
        return self._publish_twist(max(-max_v, min(max_v, lx)), max(-max_w, min(max_w, az)))

    def _tool_enable_err(self, on: bool) -> str:
        if not on:
            return ""
        return self._hazard_tool_err() or ("" if self.is_connected() else "Not engaged")

    def _set_flag_tool(self, attr: str, on: bool, label: str) -> tuple[bool, str]:
        if (err := self._tool_enable_err(on)):
            return False, err
        setattr(self.driver, attr, bool(on))
        return True, (f"{label} ON" if on else f"{label} OFF")

    def _ros2_motor_val(self, on: bool, raw: int, attr: str, fallback: int) -> float:
        if not on:
            return 0.0
        return float(raw if int(raw) > 0 else _ros2_motor_default(self.driver, attr, fallback))

    def set_vacuum(self, on: bool, pct: int = 0) -> tuple[bool, str]:
        ok, msg = self._set_flag_tool("vacuum_on", on, "Vacuum")
        if ok:
            publish_ros2_float(self.driver, "pub_ros2_vacuum", self._ros2_motor_val(on, pct, "_vac_cmd_pct", 65))
        return ok, msg

    def set_brush(self, on: bool, rpm: int = 0) -> tuple[bool, str]:
        ok, msg = self._set_flag_tool("brush_on", on, "Brush")
        if ok:
            publish_ros2_float(self.driver, "pub_ros2_brush", self._ros2_motor_val(on, rpm, "_brush_cmd_rpm", 1200))
        return ok, msg

    def set_side_brush(self, on: bool) -> tuple[bool, str]:
        if on and not getattr(self.driver, "side_brush_enabled", False):
            return True, "Side brush disabled in config"
        ok, msg = self._set_flag_tool("side_brush_on", on, "Side brush")
        if ok:
            publish_ros2_bool(self.driver, "pub_ros2_side_brush", bool(on))
        return ok, msg

    def call_dock(self) -> tuple[bool, str]:
        return call_ros2_trigger_service(getattr(self.driver, "cli_ros2_dock", None), "Dock", timeout_s=ros2_dock_timeout_s(), cancel_ev=getattr(self.driver, "goal_cancel_ev", None))

    def call_undock(self) -> tuple[bool, str]:
        return call_ros2_trigger_service(getattr(self.driver, "cli_ros2_undock", None), "Undock", timeout_s=ros2_undock_timeout_s(), cancel_ev=getattr(self.driver, "goal_cancel_ev", None))

    def capabilities(self) -> dict:
        return {**_ROS2_CAPS, **ros2_aux_capabilities(self.driver)}

    @staticmethod
    def _valid_quat(ori) -> bool:
        try:
            q = (float(ori.x), float(ori.y), float(ori.z), float(ori.w))
        except (TypeError, ValueError, AttributeError):
            return False
        return all(math.isfinite(c) for c in q) and (q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]) > 1e-12

    def ingest_external_odom(self, msg) -> None:
        """Unpack external ROS 2 Odometry message into driver telemetry state."""
        d = self.driver
        pos, ori = msg.pose.pose.position, msg.pose.pose.orientation
        lin, ang = msg.twist.twist.linear, msg.twist.twist.angular
        if not self._valid_quat(ori):
            return
        vals = (_safe_scan_float(pos.x), _safe_scan_float(pos.y), quat_to_yaw(ori), _safe_scan_float(lin.x), _safe_scan_float(ang.z))
        if not all(math.isfinite(v) for v in vals):
            return
        d._apply_telem_pose(*vals)
        d._last_telem_ts = time.monotonic()
        if hasattr(d, "_update_amcl_from_tf"):
            d._update_amcl_from_tf()

    @staticmethod
    def _apply_battery_status(d, status: int) -> None:
        if status in (1, 4): d.ext_pwr, d.charging_active = 1, (status == 1)
        elif status == 2: d.ext_pwr, d.charging_active = 0, False
        elif status == 3: d.charging_active = False

    @staticmethod
    def _has_active_clean_motors(d) -> bool:
        return bool(getattr(d, "vacuum_on", False) or getattr(d, "brush_on", False) or getattr(d, "side_brush_on", False))

    @staticmethod
    def _can_abort_dock_power(d, maneuver) -> bool:
        return maneuver != "dock_nav" and (getattr(d, "engaged", False) or getattr(d, "_follow_path_handle", None) is not None)

    @staticmethod
    def _dock_power_maneuver_name(d):
        from driver.follow_path_helpers import active_or_pending_maneuver_is
        return "dock_nav" if active_or_pending_maneuver_is(d, "dock_nav") else getattr(d, "busy_maneuver", None)

    def _maybe_shutoff_clean_motors(self, d) -> None:
        from driver.robot_backend_ros2 import publish_ros2_motors_off
        if self._has_active_clean_motors(d): publish_ros2_motors_off(d); d.vacuum_on = d.brush_on = d.side_brush_on = False

    def _halt_on_dock_power(self, d, rising_pwr: bool = True) -> None:
        from driver.follow_path_helpers import active_or_pending_maneuver_is
        from driver.robot_backend_ros2 import abort_active_goal_on_dock, has_active_nav_goal
        if getattr(d, "busy_maneuver", None) == "undock": return
        self._maybe_shutoff_clean_motors(d)
        if active_or_pending_maneuver_is(d, "undock"): return
        if self._can_abort_dock_power(d, self._dock_power_maneuver_name(d)):
            abort_active_goal_on_dock(d, bump_seq=bool(rising_pwr or has_active_nav_goal(d))); self.stop_wheels()

    def ingest_external_battery(self, msg) -> None:
        """Populate battery telemetry from external ROS 2 sensor_msgs/BatteryState."""
        d = self.driver
        pct = _safe_scan_float(getattr(msg, "percentage", float("nan")))
        if math.isfinite(pct):
            scaled = pct * 100.0 if 0.0 <= pct <= 1.05 else pct
            val = max(0.0, min(100.0, scaled))
            from driver.robot_backend_ros2 import ros2_calibrated_fuel_pct
            d.raw_fuel_pct = round(val, 1); d.fuel_pct = ros2_calibrated_fuel_pct(val); d.fuel_valid = True
        status, prev_ext = getattr(msg, "power_supply_status", 0), int(getattr(d, "ext_pwr", 0) or 0)
        self._apply_battery_status(d, status)
        if status in (1, 4): self._halt_on_dock_power(d, rising_pwr=(prev_ext == 0))

    @staticmethod
    def _scan_frame_id(hdr) -> str:
        return "base_laser" if publish_laser_tf_enabled() else getattr(hdr, "frame_id", "")

    @staticmethod
    def _stamp_is_ros_nonzero(st) -> bool:
        return int(getattr(st, "sec", 0) or 0) > 0 or int(getattr(st, "nanosec", 0) or 0) > 0

    @classmethod
    def _has_nonzero_stamp(cls, hdr) -> bool:
        st = getattr(hdr, "stamp", None)
        if st is None:
            return False
        if hasattr(st, "sec") or hasattr(st, "nanosec"):
            return cls._stamp_is_ros_nonzero(st)
        return True

    def _copy_scan_header(self, out, src_msg) -> None:
        out_hdr = getattr(out, "header", None)
        if out_hdr is None:
            return
        hdr = getattr(src_msg, "header", None)
        if self._has_nonzero_stamp(hdr):
            out_hdr.stamp = hdr.stamp
        elif hasattr(self.driver, "get_clock"):
            out_hdr.stamp = self.driver.get_clock().now().to_msg()
        out_hdr.frame_id = self._scan_frame_id(hdr)

    def _publish_resampled_scan(self, src_msg, ranges: list, r_min: float, r_max: float) -> None:
        pub = getattr(self.driver, "pub_scan", None)
        if pub is None:
            return
        from sensor_msgs.msg import LaserScan
        out = LaserScan()
        self._copy_scan_header(out, src_msg)
        out.angle_min = 0.0
        out.angle_increment = math.radians(1.0)
        out.angle_max = out.angle_increment * 359.0
        out.range_min = float(r_min)
        out.range_max = float(r_max)
        out.ranges = list(ranges)
        pub.publish(out)

    @staticmethod
    def _apply_external_blind_mask(d, ranges: list, valid: int) -> int:
        kin = getattr(d, "kinematics", None)
        blind = kin.get("blind_sectors_deg") if isinstance(kin, dict) else None
        if blind is not None and hasattr(d, "_mask_blind_sectors"):
            return d._mask_blind_sectors(ranges, blind, valid)
        return valid

    def _stop_on_frozen_scan(self, d) -> None:
        if not (getattr(d, "engaged", False) or getattr(d, "nav_state", "") == "navigating"):
            return
        self.stop_wheels()
        ev = getattr(d, "stalled_ev", None)
        if ev is not None: ev.set()
        if hasattr(d, "_notify_motion"): d._notify_motion()

    def _external_scan_frozen(self, d, ranges: list, valid: int, odom: tuple, now_m: float) -> bool:
        if not (hasattr(d, "_scan_signature") and hasattr(d, "_is_frozen_scan")):
            return False
        sig = d._scan_signature(ranges)
        if d._is_frozen_scan(sig, valid, odom, now_m):
            self._stop_on_frozen_scan(d)
            return True
        if hasattr(d, "_reset_frozen_scan"):
            d._reset_frozen_scan(sig, odom)
        return False

    def _handle_empty_external_scan(self, d) -> None:
        d.valid_rays = 0
        d.last_ranges = []
        d.latest_scan_xy = []
        ev = getattr(d, "lds_stalled_ev", None)
        if ev is not None:
            ev.set()
        self._stop_on_frozen_scan(d)
        if hasattr(d, "_notify_motion"):
            d._notify_motion()

    def ingest_external_scan(self, msg) -> None:
        """Resample external ROS 2 LaserScan into 360-degree array, republish /scan, and localize."""
        d = self.driver
        r_min = float(getattr(d, "lds_min_range_m", 0.16))
        r_max = float(getattr(d, "lds_max_range_m", 5.05))
        ranges, valid = _resample_laser_scan(msg, r_min, r_max)
        valid = self._apply_external_blind_mask(d, ranges, valid)
        if valid == 0:
            self._handle_empty_external_scan(d)
            return
        odom = (float(getattr(d, "odom_x", 0.0)), float(getattr(d, "odom_y", 0.0)), float(getattr(d, "odom_th", 0.0)))
        now_m = time.monotonic()
        if self._external_scan_frozen(d, ranges, valid, odom, now_m):
            return
        d.last_ranges, d.valid_rays = ranges, valid
        self._publish_resampled_scan(msg, ranges, r_min, r_max)
        if hasattr(d, "_record_scan_rate"):
            d._record_scan_rate(now_m)
        d.latest_scan_xy = d._project_scan_xy(ranges, *odom)
        d._queue_chamfer_scan(ranges, odom, None, None)


FangEsp32Backend = Esp32BridgeBackend


def create_robot_backend(driver, backend_name: str = None) -> CommonRobotBackend:
    """Instantiate CommonRobotBackend configured for TCP:9100 bridge or ROS 2 transport."""
    raw = os.environ.get("NEATO_ROBOT_BACKEND", "esp32_bridge") if backend_name is None else backend_name
    norm = str(raw).strip().lower()
    return StandardRos2Backend(driver) if norm == "ros2_cmd_vel" else Esp32BridgeBackend(driver)


def dispatch_backend_trigger(driver, action: str) -> tuple[bool, str]:
    """Dispatch trigger actions to a StandardRos2Backend."""
    be = driver.backend
    table = {
        "engage": be.engage,
        "disengage": be.disengage,
        "stop": be.stop,
        "vacuum_on": lambda: be.set_vacuum(True),
        "vacuum_off": lambda: be.set_vacuum(False),
        "brush_on": lambda: be.set_brush(True),
        "brush_off": lambda: be.set_brush(False),
        "side_brush_on": lambda: be.set_side_brush(True),
        "side_brush_off": lambda: be.set_side_brush(False),
    }
    return table[action]()


def maybe_backend_trigger(driver, action: str, res) -> bool:
    """Delegate a Trigger service call to driver.backend when using nav2_controller."""
    be = getattr(driver, "backend", None)
    if not (be and getattr(be, "uses_nav2_controller", False)):
        return False
    res.success, res.message = dispatch_backend_trigger(driver, action)
    return True
