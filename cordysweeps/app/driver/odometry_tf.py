# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Odometry, TF broadcasting, status publishing, keepout reload, and pose setters."""

import json
import math
import os
import threading
import time

from geometry_msgs.msg import TransformStamped, Twist
from lifecycle_msgs.srv import GetState
from nav2_msgs.srv import LoadMap
from nav_msgs.msg import OccupancyGrid, Odometry
import rclpy
from std_msgs.msg import String

from driver.geom_utils import dist_to_poly_edges, point_in_poly, quat_to_yaw, wrap_angle, yaw_to_quat


def _map_origin_pair(smap: dict) -> tuple:
    return smap.get("ox", smap.get("origin_x")), smap.get("oy", smap.get("origin_y"))


def _has_map_dims(smap: dict) -> bool:
    return all(k in smap for k in ("w", "h", "res"))


def _ray_xy_if_valid(ranges: list, deg: int, tx_s: float, ty_s: float, ath: float, lo: float = 0.16, hi: float = 5.05):
    r = ranges[deg]
    if not (lo <= r <= hi):
        return None
    ang = ath + math.radians(deg)
    return [round(tx_s + r * math.cos(ang), 3), round(ty_s + r * math.sin(ang), 3)]


def _extract_state_id(fut) -> int:
    try:
        r = fut.result()
        return int(r.current_state.id) if r is not None else 0
    except Exception:
        return 0


def _interpret_load_mask_result(ev, fut) -> tuple:
    if not (ev.wait(timeout=6.0) and fut.result() is not None):
        return False, -1, "filter_mask_server/load_map timed out"
    code = int(fut.result().result)
    ok = code == 0
    return ok, code, ("KeepoutFilter synced" if ok else f"load_map returned result={code}")


def _pick_axis(val, fallback: float) -> float:
    return float(fallback if val is None else val)


def _get_tf_message_cls():
    global _TF_MSG_CLS
    if _TF_MSG_CLS is None:
        from tf2_msgs.msg import TFMessage
        _TF_MSG_CLS = TFMessage
    return _TF_MSG_CLS


_TF_MSG_CLS = None


class OdometryTfMixin:
    def _get_odom_snapshot(self) -> tuple:
        lock = getattr(self, "_tf_lock", None)
        if lock is not None:
            with lock:
                return float(self.odom_x), float(self.odom_y), float(self.odom_th), float(getattr(self, "vx", 0.0)), float(getattr(self, "vth", 0.0))
        return float(self.odom_x), float(self.odom_y), float(self.odom_th), float(getattr(self, "vx", 0.0)), float(getattr(self, "vth", 0.0))

    def _get_odom_and_slam_offset(self) -> tuple:
        lock = getattr(self, "_tf_lock", None)
        if lock is not None:
            with lock:
                off = tuple(getattr(self, "_slam_odom_offset", (0.0, 0.0, 0.0)))
                return float(self.odom_x), float(self.odom_y), float(self.odom_th), off
        off = tuple(getattr(self, "_slam_odom_offset", (0.0, 0.0, 0.0)))
        return float(self.odom_x), float(self.odom_y), float(self.odom_th), off

    def _set_odom_snapshot(self, ox: float, oy: float, oth: float, vx: float, vth: float):
        lock = getattr(self, "_tf_lock", None)
        if lock is not None:
            with lock:
                self.odom_x, self.odom_y, self.odom_th, self.vx, self.vth = ox, oy, oth, vx, vth
        else:
            self.odom_x, self.odom_y, self.odom_th, self.vx, self.vth = ox, oy, oth, vx, vth

    @staticmethod
    def _compose_slam_odom(ox: float, oy: float, oth: float, slam_off: tuple) -> tuple:
        bx, by, bth = slam_off
        cb, sb = math.cos(bth), math.sin(bth)
        return bx + cb * ox - sb * oy, by + sb * ox + cb * oy, wrap_angle(bth + oth)

    def _effective_tf_odom(self, ox: float, oy: float, oth: float, slam_off: tuple) -> tuple:
        return self._compose_slam_odom(ox, oy, oth, slam_off) if self.mode == "mapping" else (ox, oy, oth)

    def _publish_odom_tf_enabled(self) -> bool:
        raw = os.environ.get("NEATO_PUBLISH_ODOM_TF", "").strip().lower()
        return (not raw) or (raw not in ("0", "false", "no", "off"))

    def _broadcast_odom_tf(self, stamp=None):
        now = stamp if stamp is not None else self.get_clock().now().to_msg()
        if self.mode in ("nav", "mapping"):
            with self._tf_lock:
                tx, ty, tyaw = self.tf_map_odom
            tf_map = TransformStamped()
            tf_map.header.stamp = now
            tf_map.header.frame_id = "map"
            tf_map.child_frame_id = "odom"
            tf_map.transform.translation.x = float(tx)
            tf_map.transform.translation.y = float(ty)
            tf_map.transform.translation.z = 0.0
            tf_map.transform.rotation = yaw_to_quat(float(tyaw))
            self.tf_broadcaster.sendTransform(tf_map)
        ox, oy, oth, slam_off = self._get_odom_and_slam_offset()
        if self._publish_odom_tf_enabled():
            tf_ox, tf_oy, tf_oth = self._effective_tf_odom(ox, oy, oth, slam_off)
            tf = TransformStamped()
            tf.header.stamp = now
            tf.header.frame_id = "odom"
            tf.child_frame_id = "base_link"
            tf.transform.translation.x = float(tf_ox)
            tf.transform.translation.y = float(tf_oy)
            tf.transform.translation.z = 0.0
            tf.transform.rotation = yaw_to_quat(tf_oth)
            self.tf_broadcaster.sendTransform(tf)
        self._publish_slam_odom_tf(now, ox, oy, oth, slam_off=slam_off)
        return now

    def _publish_slam_odom_tf(self, now, ox: float, oy: float, oth: float, slam_off: tuple = None):
        pub = getattr(self, "pub_slam_tf", None)
        if pub is None:
            return
        off = slam_off if slam_off is not None else self._get_odom_and_slam_offset()[3]
        sx, sy, sth = self._compose_slam_odom(ox, oy, oth, off)
        tf_slam = TransformStamped()
        tf_slam.header.stamp = now
        tf_slam.header.frame_id = "odom"
        tf_slam.child_frame_id = "base_link"
        tf_slam.transform.translation.x = float(sx)
        tf_slam.transform.translation.y = float(sy)
        tf_slam.transform.translation.z = 0.0
        tf_slam.transform.rotation = yaw_to_quat(sth)
        pub.publish(_get_tf_message_cls()(transforms=[tf_slam]))

    @staticmethod
    def _static_map_bounds(smap):
        if not isinstance(smap, dict) or not _has_map_dims(smap):
            return None
        ox, oy = _map_origin_pair(smap)
        if ox is None or oy is None:
            return None
        ox_f, oy_f, res = float(ox), float(oy), float(smap["res"])
        return (ox_f - 1.0, ox_f + float(smap["w"]) * res + 1.0, oy_f - 1.0, oy_f + float(smap["h"]) * res + 1.0)

    def _pose_in_static_bounds(self, mx: float, my: float) -> bool:
        bounds = self._static_map_bounds(getattr(self, "_static_map_cache", None) or getattr(self, "_static_map", None))
        if bounds is None:
            return True
        return bounds[0] <= mx <= bounds[1] and bounds[2] <= my <= bounds[3]

    def _update_amcl_from_tf(self):
        with self._tf_lock:
            tx, ty, tyaw = self.tf_map_odom
            ox, oy, oth = float(self.odom_x), float(self.odom_y), float(self.odom_th)
            slam_off = tuple(getattr(self, "_slam_odom_offset", (0.0, 0.0, 0.0)))
        ox, oy, oth = self._effective_tf_odom(ox, oy, oth, slam_off)
        c, s = math.cos(tyaw), math.sin(tyaw)
        mx = tx + c * ox - s * oy
        my = ty + s * ox + c * oy
        mth = wrap_angle(tyaw + oth)
        self.amcl_pose = [round(mx, 3), round(my, 3), round(mth, 3)]
        if (self.engaged or self.passive_mapping) and self._pose_in_static_bounds(mx, my):
            self.last_known_amcl = list(self.amcl_pose)

    def _idle_odom_skip(self) -> bool:
        if self.engaged or self.passive_mapping:
            return False
        self._odom_idle_div += 1
        return self._odom_idle_div < 20

    def publish_odom(self):
        if self._idle_odom_skip():
            return
        self._odom_idle_div = 0
        now = self._broadcast_odom_tf()
        ox, oy, oth, vx_s, vth_s = self._get_odom_snapshot()
        slam_off = self._get_odom_and_slam_offset()[3]
        ox, oy, oth = self._effective_tf_odom(ox, oy, oth, slam_off)
        od = Odometry()
        od.header.stamp = now
        od.header.frame_id = "odom"
        od.child_frame_id = "base_link"
        od.pose.pose.position.x = ox
        od.pose.pose.position.y = oy
        od.pose.pose.orientation = yaw_to_quat(oth)
        od.twist.twist.linear.x = vx_s
        od.twist.twist.angular.z = vth_s
        self.pub_odom.publish(od)

    def _sync_tf_from_buffer(self) -> tuple:
        t = self.tf_buffer.lookup_transform("map", "odom", rclpy.time.Time())
        tx, ty, tyaw = t.transform.translation.x, t.transform.translation.y, quat_to_yaw(t.transform.rotation)
        with self._tf_lock:
            self.tf_map_odom = [tx, ty, tyaw]
        self._update_amcl_from_tf()
        return tx, ty, tyaw

    def _effective_map_odom_tf(self, tx: float, ty: float, tyaw: float, slam_off: tuple = None) -> tuple:
        if getattr(self, "mode", "") != "mapping":
            return float(tx), float(ty), float(tyaw)
        off = slam_off if slam_off is not None else tuple(getattr(self, "_slam_odom_offset", (0.0, 0.0, 0.0)))
        bx, by, bth = float(off[0]), float(off[1]), float(off[2])
        c, s = math.cos(float(tyaw)), math.sin(float(tyaw))
        return float(tx) + c * bx - s * by, float(ty) + s * bx + c * by, wrap_angle(float(tyaw) + bth)

    def _send_tf_if_auto(self, tx: float, ty: float, tyaw: float):
        if self.auto_mode and self.sock:
            etx, ety, etyaw = self._effective_map_odom_tf(tx, ty, tyaw)
            self._send_line(f"#TF {etx:.4f} {ety:.4f} {etyaw:.4f}")

    def _sync_idle_tick(self):
        do_sync = (self._idle_tick % 4 == 0)
        self._idle_tick += 1
        if not do_sync:
            return
        try:
            self._sync_tf_from_buffer()
        except Exception:
            pass
        self.publish_status()

    def _is_tf_nav_or_2cm_mapping(self) -> bool:
        return self.mode == "nav" or (self.mode == "mapping" and getattr(self, "_remap_2cm", None) is not None)

    def _publish_nav_tf_tick(self, active_conn: bool):
        self._init_pose_sent = True
        self._update_amcl_from_tf()
        with self._tf_lock:
            tf = tuple(self.tf_map_odom)
        if active_conn:
            self._send_tf_if_auto(*tf)
        self.publish_status()

    def _keepalive_if_auto(self):
        if self.auto_mode and self.sock:
            self._send_line("#KEEPALIVE")

    def _sync_active_tf_tick(self):
        try:
            self._send_tf_if_auto(*self._sync_tf_from_buffer())
        except Exception:
            self._keepalive_if_auto()
        self.publish_status()

    def tf_sync_and_idle_tick(self):
        active_conn = self.engaged or self.passive_mapping
        if self._is_tf_nav_or_2cm_mapping():
            self._publish_nav_tf_tick(active_conn)
            return
        if not active_conn:
            self._sync_idle_tick()
            return
        self._sync_active_tf_tick()

    def _scan_age_s(self) -> float:
        return round(time.monotonic() - self._last_scan_ts, 1) if self._last_scan_ts > 0 else -1.0

    def _live_map_meta_dict(self):
        remap = getattr(self, "_remap_2cm", None)
        if self.mode == "mapping" and remap is not None and hasattr(remap, "export_live_meta"):
            return remap.export_live_meta()
        return None

    def get_status_dict(self) -> dict:
        return {
            "engaged": self.engaged, "auto_mode": self.auto_mode, "busy": self.busy_maneuver,
            "passive_mapping": bool(getattr(self, "passive_mapping", False)),
            "nav_state": self.nav_state,
            "odom": [round(self.odom_x, 3), round(self.odom_y, 3), round(self.odom_th, 3)],
            "vx": round(float(getattr(self, "vx", 0.0)), 3),
            "vth": round(float(getattr(self, "vth", 0.0)), 3),
            "amcl": self.amcl_pose,
            "tf_map_odom": [round(float(v), 4) for v in self.tf_map_odom],
            "pose_fix_seq": int(getattr(self, "_pose_fix_seq", 0)),
            "fuel_pct": self.fuel_pct,
            "raw_fuel_pct": round(float(getattr(self, "raw_fuel_pct", 0.0)), 1),
            "fuel_valid": bool(getattr(self, "fuel_valid", False)),
            "ext_pwr": self.ext_pwr, "vext_v": round(self.vext_v, 2),
            "charging_active": bool(getattr(self, "charging_active", False)),
            "valid_rays": self.valid_rays, "lds_hz": self.lds_hz,
            "lds_source": getattr(self, "lds_source", "unknown"),
            "scan_age_s": self._scan_age_s(),
            "vacuum_on": self.vacuum_on, "brush_on": self.brush_on,
            "side_brush_on": bool(getattr(self, "side_brush_on", False)),
            "bridge_caps": __import__("driver.robot_backend_ros2", fromlist=["live_bridge_caps"]).live_bridge_caps(self),
            "vac_rpm": self.vac_rpm, "brush_rpm": self.brush_rpm,
            "wall_sensor_mm": round(self.wall_sensor_mm, 1),
            "lds_wall_gap_mm": round(float(getattr(self, "lds_wall_gap_mm", -1.0)), 1),
            "tilt_pitch_deg": round(float(getattr(self, "tilt_pitch_deg", 0.0)), 2),
            "tilt_roll_deg": round(float(getattr(self, "tilt_roll_deg", 0.0)), 2),
            "tilt_filtered_rays_total": int(getattr(self, "_tilt_filtered_rays_total", 0)),
            "wheel_drops": self.wheel_drops, "cliff_active": bool(getattr(self, "cliff_active", False)), "bumpers": self.bumpers,
            "esp_mode": self.esp_mode, "esp_wp_idx": self.esp_wp_idx,
            "uart_fault": self.uart_fault_active, "uart_recoveries": self.uart_recoveries,
            "last_event": self.last_event, "last_error": self.last_error,
            "live_env_version": int(getattr(self, "_live_env_version", 0)),
            "live_env_added_cells": int(getattr(self, "_live_env_added_cells", 0)),
            "live_env_cleared_cells": int(getattr(self, "_live_env_cleared_cells", 0)),
            "active_nav_path": list(getattr(self, "active_nav_path", [])),
            "live_map_meta": self._live_map_meta_dict(),
        }

    def publish_status(self):
        msg = String()
        msg.data = json.dumps(self.get_status_dict())
        self.pub_status.publish(msg)

    def _laser_offset(self) -> tuple:
        """Return calibrated (laser_x_offset, laser_y_offset) of LDS turret in base_link frame."""
        from chassis_geom import laser_x_offset_m, laser_y_offset_m
        kin = getattr(self, "kinematics", None)
        return (laser_x_offset_m(kin), laser_y_offset_m(kin))

    def _effective_scan_odom(self, scan_odom) -> tuple:
        sox, soy, soth = float(scan_odom[0]), float(scan_odom[1]), float(scan_odom[2])
        if self.mode != "mapping":
            return sox, soy, soth
        return self._compose_slam_odom(sox, soy, soth, self._get_odom_and_slam_offset()[3])

    def _reproject_last_scan(self, x: float, y: float, yaw: float, new_tx: float, new_ty: float, new_tyaw: float):
        scan_odom = getattr(self, "_last_scan_odom", None)
        if scan_odom is None:
            self.latest_scan_xy = []
            return
        ct, st = math.cos(new_tyaw), math.sin(new_tyaw)
        sox, soy, soth = self._effective_scan_odom(scan_odom)
        ax, ay = new_tx + ct * sox - st * soy, new_ty + st * sox + ct * soy
        ath = wrap_angle(new_tyaw + soth)
        lx_off, ly_off = self._laser_offset()
        ca_s, sa_s = math.cos(ath), math.sin(ath)
        tx_s, ty_s = ax + ca_s * lx_off - sa_s * ly_off, ay + sa_s * lx_off + ca_s * ly_off
        ranges = list(self.last_ranges)
        if len(ranges) < 360:
            self.latest_scan_xy = []
            return
        lo_r, hi_r = float(getattr(self, "lds_min_range_m", 0.16)), float(getattr(self, "lds_max_range_m", 5.05))
        pts = map(lambda deg: _ray_xy_if_valid(ranges, deg, tx_s, ty_s, ath, lo_r, hi_r), range(0, 360, 3))
        self.latest_scan_xy = list(filter(None, pts))

    def _default_odom_triple(self) -> tuple:
        with self._tf_lock:
            raw_ox, raw_oy, raw_oth = float(self.odom_x), float(self.odom_y), float(self.odom_th)
            slam_off = tuple(getattr(self, "_slam_odom_offset", (0.0, 0.0, 0.0)))
        return self._effective_tf_odom(raw_ox, raw_oy, raw_oth, slam_off)

    def _resolve_tf_odom_triple(self, ox, oy, oth) -> tuple:
        if ox is not None and oy is not None and oth is not None:
            return float(ox), float(oy), float(oth)
        eff_ox, eff_oy, eff_oth = self._default_odom_triple()
        return (_pick_axis(ox, eff_ox), _pick_axis(oy, eff_oy), _pick_axis(oth, eff_oth))

    def _set_map_pose(
        self, x: float, y: float, yaw: float,
        ox: float = None, oy: float = None, oth: float = None,
        reproject_scan: bool = True, is_pose_fix: bool = False,
    ):
        """Authoritatively set map->odom TF from (x, y, yaw) and broadcast TF + #TF + scan overlay."""
        x, y, yaw = float(x), float(y), wrap_angle(float(yaw))
        use_ox, use_oy, use_oth = self._resolve_tf_odom_triple(ox, oy, oth)
        new_tyaw = wrap_angle(yaw - use_oth)
        ct, st = math.cos(new_tyaw), math.sin(new_tyaw)
        new_tx, new_ty = x - (ct * use_ox - st * use_oy), y - (st * use_ox + ct * use_oy)
        with self._tf_lock:
            self.tf_map_odom = [new_tx, new_ty, new_tyaw]
            if is_pose_fix:
                self._pose_fix_seq = int(getattr(self, "_pose_fix_seq", 0)) + 1
        self._init_pose_sent = True
        self._update_amcl_from_tf()
        self._broadcast_odom_tf()
        if self.auto_mode and self.sock:
            etx, ety, etyaw = self._effective_map_odom_tf(new_tx, new_ty, new_tyaw)
            self._send_line(f"#TF {etx:.4f} {ety:.4f} {etyaw:.4f}")
        if reproject_scan:
            self._reproject_last_scan(x, y, yaw, new_tx, new_ty, new_tyaw)

    def publish_initial_pose(self, x: float, y: float, yaw: float) -> dict:
        tr = getattr(self, "_realtime_tracker", None)
        if tr is not None and hasattr(tr, "reset"):
            tr.reset()
        self._set_map_pose(x, y, yaw)
        return {"success": True, "message": f"Pose set to ({float(x):.2f}, {float(y):.2f}, {float(yaw):.2f})"}

    def _call_load_mask_sync(self, yaml_path: str) -> tuple:
        req = LoadMap.Request()
        req.map_url = str(yaml_path)
        fut = self.cli_load_mask.call_async(req)
        ev = threading.Event()
        fut.add_done_callback(lambda _: ev.set())
        return _interpret_load_mask_result(ev, fut)

    def reload_keepout_mask(self, yaml_path: str = None) -> dict:
        from web.paths import active_paths
        yaml_path = yaml_path or active_paths()["keepout_yaml"]
        ok, result_code, msg_txt = (
            self._call_load_mask_sync(yaml_path)
            if self.cli_load_mask.wait_for_service(timeout_sec=3.0)
            else (False, -1, "filter_mask_server unavailable")
        )
        self.keepout_sync_ok = ok
        self.keepout_sync_msg = msg_txt
        return {"nav2_reload_ok": ok, "result": result_code, "message": msg_txt}

    def _query_slam_state_id(self) -> int:
        if not self.cli_slam_state.service_is_ready():
            return 0
        ev, holder = threading.Event(), {"id": 0}
        fut = self.cli_slam_state.call_async(GetState.Request())
        fut.add_done_callback(lambda f: (holder.__setitem__("id", _extract_state_id(f)), ev.set()))
        ev.wait(timeout=2.0)
        return holder["id"]

    def is_slam_active(self) -> bool:
        if getattr(self, "_remap_2cm", None) is not None:
            return True
        try:
            return self._query_slam_state_id() == 3
        except Exception:
            return False

    def _nav2_base_ready(self) -> bool:
        return bool(self.plan_client.server_is_ready() and self.cli_load_mask.service_is_ready() and self._init_pose_sent)

    def is_nav2_ready(self) -> bool:
        if self.mode == "mapping":
            return self.is_slam_active()
        base_ok = self._nav2_base_ready()
        return (base_ok and self.is_slam_active()) if getattr(self, "parallel_slam", False) else base_ok

    def on_map(self, msg: OccupancyGrid):
        with self.map_lock:
            self.latest_map = msg
            self.latest_map_ts = time.monotonic()

    def _cmd_vel_conn_ok(self) -> bool:
        return bool(self.engaged and self.auto_mode and self.sock)

    def _goal_thread_alive(self) -> bool:
        return bool(self.goal_thread and self.goal_thread.is_alive())

    def _cmd_vel_suppressed(self) -> bool:
        from driver.follow_path_helpers import maneuver_busy_name
        be = getattr(self, "backend", None)
        if be is not None and getattr(be, "uses_nav2_controller", False):
            return True
        return not self._cmd_vel_conn_ok() or bool(maneuver_busy_name(self)) or self._goal_thread_alive()

    def _cmd_vel_blocked_or_nonfinite(self, v_raw: float, w_raw: float) -> bool:
        return (not (math.isfinite(v_raw) and math.isfinite(w_raw))) or bool(getattr(self, "wheel_drops", False) or getattr(self, "cliff_active", False))

    def on_cmd_vel(self, msg: Twist):
        if self._cmd_vel_suppressed():
            return
        v_raw, w_raw = float(msg.linear.x), float(msg.angular.z)
        if self._cmd_vel_blocked_or_nonfinite(v_raw, w_raw):
            self._send_line("#VEL 0.000 0.000")
            return
        max_v = float(getattr(self, "max_linear_vel", 0.22))
        max_w = float(getattr(self, "max_angular_vel", 0.75))
        v = max(-max_v, min(max_v, v_raw))
        w = max(-max_w, min(max_w, w_raw))
        self._send_line(f"#VEL {v:.3f} {w:.3f}")

    def set_motion_profile(self, profile: str) -> dict:
        p = str(profile).strip().lower()
        prof = p if p in ("clean", "edge") else "transit"
        self.motion_profile = prof
        if self.sock and self.auto_mode:
            ack = self._handshake_cmd(f"#PROFILE {prof.upper()}", wait_s=1.5, expect="#ACK PROFILE")
            return {"success": "PROFILE" in ack, "profile": prof, "message": ack or f"Profile {prof} set"}
        return {"success": True, "profile": prof, "message": f"Profile {prof} queued"}

    @staticmethod
    def _point_in_poly(x: float, y: float, poly: list) -> bool:
        return point_in_poly(x, y, poly)

    @staticmethod
    def _dist_to_poly_edges(x: float, y: float, poly: list) -> float:
        return dist_to_poly_edges(x, y, poly)
