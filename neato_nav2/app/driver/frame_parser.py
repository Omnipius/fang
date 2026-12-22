# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""ESP32 frame parser dispatching telemetry (#T), LIDAR scans (#S), and events (#E)."""

import math
import queue
import time

from sensor_msgs.msg import LaserScan

from driver.geom_utils import calibrate_battery_pct, filter_scan_by_tilt, wrap_angle


class FrameParserMixin:
    def _dispatch_frame(self, frame: str):
        if not frame:
            return
        if frame.startswith("#T "):
            self._dispatch_telem_frame(frame)
            return
        if frame.startswith("#S "):
            self._dispatch_scan_frame(frame)
            return
        if frame.startswith("#E "):
            self._dispatch_event_frame(frame[3:].strip())
            return
        self._enqueue_handshake_frame(frame)

    def _enqueue_handshake_frame(self, frame: str):
        try:
            self.handshake_q.put_nowait(frame)
        except queue.Full:
            try:
                self.handshake_q.get_nowait()
                self.handshake_q.put_nowait(frame)
            except queue.Empty:
                pass

    def _update_front_bumper_onsets(self, bmask: int, now_b: float):
        lf_on, rf_on = bool(bmask & 2), bool(bmask & 4)
        if lf_on and getattr(self, "_lfront_onset_ts", 0.0) <= 0.0:
            self._lfront_onset_ts = now_b
        if rf_on and getattr(self, "_rfront_onset_ts", 0.0) <= 0.0:
            self._rfront_onset_ts = now_b
        if not lf_on and not rf_on:
            if getattr(self, "_front_clear_ts", 0.0) <= 0.0:
                self._front_clear_ts = now_b
            if (now_b - getattr(self, "_front_clear_ts", 0.0)) >= 0.35:
                self._lfront_onset_ts = 0.0
                self._rfront_onset_ts = 0.0
        else:
            self._front_clear_ts = 0.0

    def _apply_optional_telem_fields(self, parts: list):
        if len(parts) >= 13:
            self.vext_v = float(parts[12])
        if len(parts) >= 14:
            self.vac_rpm = int(parts[13])
        if len(parts) >= 15:
            self.brush_rpm = int(parts[14])
        if len(parts) >= 16:
            self.wall_sensor_mm = float(parts[15])
        self.lds_wall_gap_mm = float(parts[16]) if len(parts) >= 17 else -1.0
        if len(parts) >= 19:
            self.tilt_pitch_deg = float(parts[17])
            self.tilt_roll_deg = float(parts[18])

    def _notify_motion(self):
        cond = getattr(self, "_motion_cond", None)
        if cond is not None:
            with cond:
                cond.notify_all()

    def _dispatch_telem_frame(self, frame: str):
        if getattr(self, "_engage_handshake_active", False):
            return
        parts = frame[3:].split()
        if len(parts) < 12:
            return
        try:
            ox, oy, oth = float(parts[1]), float(parts[2]), float(parts[3])
            vx_s, vth_s = float(parts[4]), float(parts[5])
            if hasattr(self, "_set_odom_snapshot"):
                self._set_odom_snapshot(ox, oy, oth, vx_s, vth_s)
            else:
                self.odom_x, self.odom_y, self.odom_th, self.vx, self.vth = ox, oy, oth, vx_s, vth_s
            self._last_telem_ts = time.monotonic()
            if vx_s < -0.015:
                self._last_reverse_ts = self._last_telem_ts
            bmask = int(parts[6])
            self._update_front_bumper_onsets(bmask, self._last_telem_ts)
            self.bumpers = {
                "LSIDE": bool(bmask & 1), "LFRONT": bool(bmask & 2), "RFRONT": bool(bmask & 4),
                "RSIDE": bool(bmask & 8), "LLDS": bool(bmask & 16), "RLDS": bool(bmask & 32),
            }
            self.wheel_drops, self.ext_pwr = bool(int(parts[7])), int(parts[8])
            raw_fuel = float(parts[9])
            if hasattr(self, "_record_raw_fuel"):
                self._record_raw_fuel(raw_fuel)
            elif raw_fuel > 0.0:
                self.raw_fuel_pct, self.fuel_valid = raw_fuel, True
                self.fuel_pct = calibrate_battery_pct(raw_fuel)
            self.esp_mode, self.esp_wp_idx = int(parts[10]), int(parts[11])
            self._apply_optional_telem_fields(parts)
            recent_rev = (self._last_telem_ts - float(getattr(self, "_last_reverse_ts", 0.0))) < 3.0
            if self.wheel_drops and not self.last_error and not recent_rev:
                self.last_error = "Wheel extended (pickup/drop) triggered safe stop"
            self._update_amcl_from_tf()
            self.motion_tracker.record_telemetry(
                ox, oy, oth, self.amcl_pose,
                vx_s, vth_s, bmask, self.wheel_drops, self.esp_mode,
                self.vac_rpm, self.brush_rpm, self.wall_sensor_mm, self.lds_hz,
                lds_wall_gap_mm=self.lds_wall_gap_mm,
            )
        except ValueError:
            pass

    @staticmethod
    def _parse_scan_ranges(pts_str: str) -> tuple:
        ranges = [float("inf")] * 360
        valid = 0
        if not pts_str:
            return ranges, valid
        for tok in pts_str.split(","):
            if ":" not in tok:
                continue
            try:
                d_s, mm_s = tok.split(":", 1)
                deg, dist_mm = int(d_s), int(mm_s)
                if 0 <= deg < 360 and 160 <= dist_mm <= 5050:
                    ranges[deg] = dist_mm / 1000.0
                    valid += 1
            except ValueError:
                continue
        return ranges, valid

    def _scan_hdr_odom(self, hp: list) -> tuple:
        ox = float(getattr(self, "odom_x", 0.0))
        oy = float(getattr(self, "odom_y", 0.0))
        oth = float(getattr(self, "odom_th", 0.0))
        if len(hp) >= 4:
            try:
                return float(hp[1]), float(hp[2]), float(hp[3])
            except ValueError:
                pass
        return ox, oy, oth

    def _frozen_motion_detected(self, scan_odom: tuple, prev_odom) -> bool:
        if prev_odom is not None and (math.hypot(scan_odom[0] - prev_odom[0], scan_odom[1] - prev_odom[1]) >= 0.04 or abs(wrap_angle(scan_odom[2] - prev_odom[2])) >= 0.12):
            return True
        if int(getattr(self, "_frozen_scan_streak", 0)) < 2 or not getattr(self, "auto_mode", False):
            return False
        return abs(float(getattr(self, "vx", 0.0))) > 0.015 or abs(float(getattr(self, "vth", 0.0))) > 0.05

    def _is_frozen_scan(self, sig: list, valid: int, scan_odom: tuple, now_m: float) -> bool:
        prev_sig = getattr(self, "_prev_scan_sig", None)
        if valid < 30 or prev_sig is None or len(sig) != len(prev_sig):
            return False
        same = sum(1 for a, b in zip(sig, prev_sig) if a == b)
        if same < int(0.98 * len(sig)):
            return False
        if not self._frozen_motion_detected(scan_odom, getattr(self, "_prev_scan_odom", None)):
            return False
        self._handle_frozen_scan(same, len(sig), now_m)
        return True

    def _handle_frozen_scan(self, same: int, total: int, now_m: float):
        self._frozen_scan_streak = int(getattr(self, "_frozen_scan_streak", 0)) + 1
        if hasattr(self, "lds_stalled_ev"):
            self.lds_stalled_ev.set()
        self.get_logger().warning(
            f"[LDS_FROZEN] Scan unchanged across robot motion ({same}/{total} rays, streak={self._frozen_scan_streak}) -> halting localization & re-enabling LDS"
        )
        if (now_m - float(getattr(self, "_last_lds_rearm_ts", 0.0))) >= 5.0:
            self._last_lds_rearm_ts = now_m
            if getattr(self, "sock", None) is not None and getattr(self, "auto_mode", False):
                if getattr(self, "nav_state", "") == "navigating":
                    self._send_line("#STOP_WHEELS")
                self._send_line("SetLDSRotation On")

    def _project_scan_xy(self, ranges: list, scan_ox: float, scan_oy: float, scan_oth: float) -> list:
        with self._tf_lock:
            tx, ty, tyaw = self.tf_map_odom
        ct_tf, st_tf = math.cos(tyaw), math.sin(tyaw)
        ax = tx + ct_tf * scan_ox - st_tf * scan_oy
        ay = ty + st_tf * scan_ox + ct_tf * scan_oy
        ath = wrap_angle(tyaw + scan_oth)
        lx_off, ly_off = self._laser_offset()
        vth_s = float(getattr(self, "vth", 0.0))
        hz_s = max(2.0, float(getattr(self, "lds_hz", 5.0)))
        dir_sign = -1.0 if bool((getattr(self, "kinematics", None) or {}).get("lds_is_cw", False)) else 1.0
        do_deskew = abs(vth_s) > 0.03
        scan_xy = []
        for deg in range(0, 360, 3):
            r = ranges[deg]
            if not (0.16 <= r <= 5.05):
                continue
            ath_d = ath + (dir_sign * vth_s * ((deg - 180.0) / 360.0) / hz_s if do_deskew else 0.0)
            cd, sd = math.cos(ath_d), math.sin(ath_d)
            tx_d, ty_d = ax + cd * lx_off - sd * ly_off, ay + sd * lx_off + cd * ly_off
            ang = ath_d + math.radians(deg)
            scan_xy.append([round(tx_d + r * math.cos(ang), 3), round(ty_d + r * math.sin(ang), 3)])
        return scan_xy

    def _record_scan_rate(self, now_m: float) -> float:
        dt = (now_m - self._last_scan_ts) if self._last_scan_ts > 0 else 1.1
        self._last_scan_ts = now_m
        if 0.05 < dt < 5.0:
            inst = 1.0 / dt
            self.lds_hz = round(0.35 * inst + 0.65 * self.lds_hz, 2) if self.lds_hz > 0.0 else round(inst, 2)
        return dt

    def _scan_hdr_tilt(self, hp: list) -> tuple:
        kin = getattr(self, "kinematics", None) or {}
        pz, rz = float(kin.get("imu_pitch_zero_deg", 0.0)), float(kin.get("imu_roll_zero_deg", 0.0))
        if len(hp) >= 6:
            try:
                return float(hp[4]) - pz, float(hp[5]) - rz
            except ValueError:
                pass
        return float(getattr(self, "tilt_pitch_deg", 0.0)) - pz, float(getattr(self, "tilt_roll_deg", 0.0)) - rz

    def _log_tilt_filtered(self, pitch_deg: float, roll_deg: float, dropped_cnt: int, valid: int, now_m: float):
        if dropped_cnt <= 0:
            return
        self._tilt_filtered_rays_total = int(getattr(self, "_tilt_filtered_rays_total", 0)) + dropped_cnt
        if (now_m - float(getattr(self, "_last_tilt_log_ts", 0.0))) >= 5.0:
            self._last_tilt_log_ts = now_m
            self.get_logger().info(
                f"[TILT_FILTER] pitch={pitch_deg:+.2f}deg roll={roll_deg:+.2f}deg "
                f"dropped {dropped_cnt}/{valid} rays (clearing to z-band)"
            )

    def _store_scan_tilt_by_seq(self, seq: int, tilt_dropped, clear_reach):
        tmap = getattr(self, "_scan_tilt_by_seq", None)
        if tmap is None:
            tmap = {}
            self._scan_tilt_by_seq = tmap
        tmap[seq] = (tilt_dropped, clear_reach)
        while len(tmap) > 8:
            tmap.pop(min(tmap.keys()), None)

    @staticmethod
    def _count_finite_ranges(ranges: list) -> int:
        return sum(1 for r in ranges if math.isfinite(r))

    def _dispatch_scan_frame(self, frame: str):
        if getattr(self, "_engage_handshake_active", False) or "|" not in frame:
            return
        hdr, pts_str = frame[3:].split("|", 1)
        hp = hdr.split()
        scan_odom = self._scan_hdr_odom(hp)
        scan_pitch, scan_roll = self._scan_hdr_tilt(hp)
        now_m = time.monotonic()
        raw_ranges, valid = self._parse_scan_ranges(pts_str)
        sig = [(d, int(round(raw_ranges[d] * 1000.0))) for d in range(360) if math.isfinite(raw_ranges[d])]
        if self._is_frozen_scan(sig, valid, scan_odom, now_m):
            return
        self._frozen_scan_streak = 0
        if hasattr(self, "lds_stalled_ev"):
            self.lds_stalled_ev.clear()
        self._prev_scan_sig, self._prev_scan_odom = sig, scan_odom
        dt = self._record_scan_rate(now_m)
        lx_off, ly_off = self._laser_offset()
        ranges, tilt_dropped, clear_reach, dropped_cnt = filter_scan_by_tilt(
            raw_ranges, scan_pitch, scan_roll, lx_off=lx_off, ly_off=ly_off,
        )
        self._log_tilt_filtered(scan_pitch, scan_roll, dropped_cnt, valid, now_m)
        self.valid_rays, self.last_ranges = self._count_finite_ranges(ranges), ranges
        if not (getattr(self, "init_pose_sent", False) or getattr(self, "_init_pose_sent", False)):
            self._update_amcl_from_tf()
        self.latest_scan_xy = self._project_scan_xy(ranges, *scan_odom)
        if dropped_cnt > 0:
            self._publish_scan_msg(ranges, dt, tilt_dropped=tilt_dropped, clear_reach=clear_reach)
        else:
            self._publish_scan_msg(ranges, dt)
        with self._chamfer_lock:
            next_seq = int(getattr(self, "_last_scan_seq", 0)) + 1
            self._last_scan_seq = next_seq
            self._last_scan_odom = scan_odom
            self._store_scan_tilt_by_seq(next_seq, tilt_dropped, clear_reach)
            self._chamfer_scan = (list(ranges), scan_odom[0], scan_odom[1], scan_odom[2], abs(self.vth), self.valid_rays, next_seq)
        self._chamfer_ev.set()
        self.scan_ev.set()

    def _build_scan_msg(self, ranges: list, dt: float, stamp) -> LaserScan:
        msg = LaserScan()
        msg.header.stamp = stamp
        msg.header.frame_id = "base_laser"
        msg.angle_min = 0.0
        msg.angle_increment = math.pi / 180.0
        msg.angle_max = 359.0 * msg.angle_increment
        msg.scan_time = min(2.0, max(0.2, dt))
        msg.range_min = 0.16
        msg.range_max = 5.05
        msg.ranges = ranges
        return msg

    def _publish_tilt_clear_msg(self, tilt_dropped, clear_reach, dt: float, stamp):
        pub_clear = getattr(self, "pub_scan_tilt_clear", None)
        if clear_reach is None or pub_clear is None:
            return
        clr = [
            min(float(clear_reach[i]), 4.5) if (tilt_dropped[i] and math.isfinite(clear_reach[i]) and clear_reach[i] >= 0.16) else float("nan")
            for i in range(len(tilt_dropped))
        ]
        pub_clear.publish(self._build_scan_msg(clr, dt, stamp))

    def _publish_scan_msg(self, ranges: list, dt: float, tilt_dropped=None, clear_reach=None):
        stamp = self.get_clock().now().to_msg()
        has_drop = bool(tilt_dropped and any(tilt_dropped))
        pub_ranges = [float("nan") if tilt_dropped[i] else ranges[i] for i in range(len(ranges))] if has_drop else ranges
        self.pub_scan.publish(self._build_scan_msg(pub_ranges, dt, stamp))
        if has_drop:
            self._publish_tilt_clear_msg(tilt_dropped, clear_reach, dt, stamp)

    def _compute_bump_diff_from_onsets(self):
        lf_ts = float(getattr(self, "_lfront_onset_ts", 0.0) or 0.0)
        rf_ts = float(getattr(self, "_rfront_onset_ts", 0.0) or 0.0)
        if lf_ts <= 0.0 or rf_ts <= 0.0:
            return 0, 0.0
        dt_ms = abs(lf_ts - rf_ts) * 1000.0
        return (2 if lf_ts < rf_ts else 4, dt_ms) if dt_ms >= 5.0 else (0, 0.0)

    def _record_recent_bump(self, bmask_ev: int):
        self._last_bump_ts = time.monotonic()
        low_mask = bmask_ev & 15
        if low_mask and getattr(self, "busy_maneuver", None) != "dock_backup":
            self._recent_bump_mask = low_mask
            self._recent_bump_ts = self._last_bump_ts
            pose = getattr(self, "amcl_pose", None)
            self._recent_bump_pose = (float(pose[0]), float(pose[1]), float(pose[2])) if pose and len(pose) >= 3 else None

    def _handle_bumper_event(self, ev: str):
        parts = ev.split()
        if len(parts) >= 2 and parts[1].lstrip("-").isdigit():
            self.last_bump_event_mask = int(parts[1])
        else:
            b = getattr(self, "bumpers", None) or {}
            bits = (("LSIDE", 1), ("LFRONT", 2), ("RFRONT", 4), ("RSIDE", 8), ("LLDS", 16), ("RLDS", 32))
            self.last_bump_event_mask = sum(bit for name, bit in bits if b.get(name))
        bmask_ev = int(getattr(self, "last_bump_event_mask", 0) or 0)
        if len(parts) >= 4:
            try:
                self.last_bump_lead_bit, self.last_bump_diff_ms = int(parts[2]), float(parts[3])
            except ValueError:
                self.last_bump_lead_bit, self.last_bump_diff_ms = 0, None
        elif (bmask_ev & 6) == 6:
            self.last_bump_lead_bit, self.last_bump_diff_ms = self._compute_bump_diff_from_onsets()
        elif (bmask_ev & 6) in (2, 4):
            self.last_bump_lead_bit, self.last_bump_diff_ms = bmask_ev & 6, None
        else:
            self.last_bump_lead_bit, self.last_bump_diff_ms = 0, None
        self._record_recent_bump(bmask_ev)
        self.bumper_ev.set()
        self.move_done_ev.set()
        self._notify_motion()

    def _handle_simple_event(self, ev: str) -> bool:
        if ev in ("DOCKED", "DOCK_MISS", "DOCK_REAR_BUMP"):
            self.dock_result = ev
            self.dock_ev.set()
            self._notify_motion()
            return True
        if ev == "REACHED":
            self.active_nav_path = []
            self.reached_ev.set()
            self._notify_motion()
            return True
        if ev == "MOVE_DONE":
            self.move_done_ev.set()
            self._notify_motion()
            return True
        if ev == "ROTATE_DONE":
            self.rotate_done_ev.set()
            self._notify_motion()
            return True
        if ev == "EDGE_DONE":
            self.edge_done_ev.set()
            self._notify_motion()
            return True
        if ev == "OBSTACLE":
            self.obstacle_ev.set()
            self._notify_motion()
            return True
        return self._handle_fault_or_misc_event(ev)

    def _handle_fault_or_misc_event(self, ev: str) -> bool:
        if ev == "WHEEL_SNAG":
            self._last_bump_ts = time.monotonic()
            self.snag_ev.set()
            self._notify_motion()
            return True
        if ev == "STALLED":
            self.stalled_ev.set()
            self.move_done_ev.set()
            self.rotate_done_ev.set()
            self._notify_motion()
            return True
        handlers = {
            "REAR_COLLISION": self._on_rear_collision_ev,
            "WHEEL_DROP": self._on_wheel_drop_ev,
            "WATCHDOG": self._on_watchdog_ev,
            "WIFI_ROAM": self._on_wifi_roam_ev,
            "LDS_STALLED": self._on_lds_stalled_ev,
        }
        fn = handlers.get(ev)
        if fn is None:
            return False
        fn()
        return True

    def _on_rear_collision_ev(self):
        now_m = time.monotonic()
        self._last_rear_collision_ts = now_m
        self._rear_clear_until_ts = now_m + 1.5
        if hasattr(self, "_record_rear_obstacle"):
            try:
                self._record_rear_obstacle()
            except Exception:
                pass
        self.get_logger().warning("Rear wheel-drop while backing cleared by driving forward")
        self.move_done_ev.set()
        self._notify_motion()

    def _on_wheel_drop_ev(self):
        self.wheel_drops = True
        self.dock_result = "WHEEL_DROP"
        self.dock_ev.set()
        self.last_error = "Wheel extended (pickup/drop) triggered safe stop"
        self.goal_cancel_ev.set()
        self._notify_motion()

    def _on_watchdog_ev(self):
        self.vacuum_on = False
        self.brush_on = False
        self.dock_result = "WATCHDOG"
        self.last_error = "ESP32 deadman watchdog triggered"
        for flag in (self.dock_ev, self.move_done_ev, self.rotate_done_ev, self.goal_cancel_ev):
            flag.set()
        self._notify_motion()

    def _on_wifi_roam_ev(self):
        self._last_wifi_roam_ts = time.monotonic()
        self.get_logger().info("[WIFI_ROAM] ESP32 initiating proactive AP roam")

    def _on_lds_stalled_ev(self):
        if hasattr(self, "lds_stalled_ev"):
            self.lds_stalled_ev.set()
        self.get_logger().warning("[LDS_STALLED] ESP32 reported LDS rotation stalled -> awaiting LDS restart")

    def _handle_uart_event(self, ev: str) -> bool:
        if ev == "UART_FAULT" or ev.startswith("UART_FAULT "):
            self.uart_fault_active = True
            self.uart_recovered_ev.clear()
            self.uart_fault_ev.set()
            self.get_logger().warning(f"[UART_FAULT] ESP32 bridge reported mainboard UART fault ({ev})")
            return True
        if ev == "UART_RETRY":
            self.uart_fault_active = True
            self.get_logger().info("[UART_RETRY] ESP32 bridge attempting in-band UART resync")
            return True
        if ev == "UART_RECOVERED":
            self.uart_fault_active = False
            self.uart_dead_ev.clear()
            self.uart_fault_ev.clear()
            self.uart_recovered_ev.set()
            self.uart_recoveries += 1
            self.get_logger().info(f"[UART_RECOVERED] ESP32 bridge resynced mainboard UART (total={self.uart_recoveries})")
            return True
        if ev == "UART_DEAD":
            self.uart_fault_active = True
            self.uart_dead_ev.set()
            self.uart_fault_ev.set()
            self.get_logger().error("[UART_DEAD] ESP32 bridge exhausted in-band UART retries")
            return True
        return False

    def _dispatch_event_frame(self, ev: str):
        self.last_event = ev
        self.motion_tracker.record_event(ev, kind="esp")
        self.get_logger().info(f"ESP32 event: {ev}")
        if self._handle_simple_event(ev) or self._handle_uart_event(ev):
            return
        if ev.startswith("BUMPER"):
            self._handle_bumper_event(ev)
        elif ev.startswith("SIDE_GRAZE"):
            parts = ev.split()
            gmask = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
            self.get_logger().info(f"[SIDE_GRAZE] Smooth onboard side deflection (mask={gmask})")
        elif ev.startswith("LDS_SOURCE "):
            src = ev.split(None, 1)[1].strip()
            if src:
                self.lds_source = src
                self.get_logger().info(f"[LDS_SOURCE] Active LIDAR source: {self.lds_source}")
