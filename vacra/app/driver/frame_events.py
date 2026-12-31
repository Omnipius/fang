# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""ESP32 bumper, safety, motion, and UART event frame handlers for FrameParserMixin."""

import time


def _pose_triple(pose):
    if pose and len(pose) >= 3:
        return (float(pose[0]), float(pose[1]), float(pose[2]))
    return None


def _bump_lead_from_times(lf_ts: float, rf_ts: float) -> tuple:
    dt_ms = abs(lf_ts - rf_ts) * 1000.0
    if dt_ms < 5.0:
        return 0, 0.0
    return (2 if lf_ts < rf_ts else 4), dt_ms


def _try_parse_lead_pair(parts: list) -> tuple:
    try:
        return int(parts[2]), float(parts[3])
    except ValueError:
        return 0, None


def _is_int_token(tok: str) -> bool:
    return tok.lstrip("-").isdigit()


class FrameEventsMixin:
    def _compute_bump_diff_from_onsets(self):
        lf_ts = float(getattr(self, "_lfront_onset_ts", 0.0) or 0.0)
        rf_ts = float(getattr(self, "_rfront_onset_ts", 0.0) or 0.0)
        return (0, 0.0) if (lf_ts <= 0.0 or rf_ts <= 0.0) else _bump_lead_from_times(lf_ts, rf_ts)

    def _record_recent_bump(self, bmask_ev: int):
        self._last_bump_ts = time.monotonic()
        low_mask = bmask_ev & 15
        if not low_mask or getattr(self, "busy_maneuver", None) == "dock_backup":
            return
        self._recent_bump_mask = low_mask
        self._recent_bump_ts = self._last_bump_ts
        self._recent_bump_pose = _pose_triple(getattr(self, "amcl_pose", None))

    def _parse_bump_lead(self, parts: list, bmask_ev: int) -> tuple:
        if len(parts) >= 4:
            return _try_parse_lead_pair(parts)
        front_bits = bmask_ev & 6
        if front_bits == 6:
            return self._compute_bump_diff_from_onsets()
        return (front_bits, None) if front_bits in (2, 4) else (0, None)

    def _bumper_mask_from_state(self) -> int:
        b = getattr(self, "bumpers", None) or {}
        bits = (("LSIDE", 1), ("LFRONT", 2), ("RFRONT", 4), ("RSIDE", 8), ("LLDS", 16), ("RLDS", 32))
        return sum(bit for name, bit in bits if b.get(name))

    def _handle_bumper_event(self, ev: str):
        parts = ev.split()
        has_mask = len(parts) >= 2 and _is_int_token(parts[1])
        self.last_bump_event_mask = int(parts[1]) if has_mask else self._bumper_mask_from_state()
        bmask_ev = int(getattr(self, "last_bump_event_mask", 0) or 0)
        self.last_bump_lead_bit, self.last_bump_diff_ms = self._parse_bump_lead(parts, bmask_ev)
        self._record_recent_bump(bmask_ev)
        self.bumper_ev.set()
        self.move_done_ev.set()
        self._notify_motion()

    def _on_dock_ev(self, ev: str):
        if ev == "DOCKED":
            self.ext_pwr = 1
            self.vacuum_on = False
            self.brush_on = False
            self.side_brush_on = False
        self.dock_result = ev
        self.dock_ev.set()
        self._notify_motion()

    def _on_reached_ev(self, _ev: str):
        self.active_nav_path = []
        self.reached_ev.set()
        self._notify_motion()

    def _signal_event_attr(self, attr: str):
        getattr(self, attr).set()
        self._notify_motion()

    def _handle_simple_event(self, ev: str) -> bool:
        simple = {
            "DOCKED": lambda: self._on_dock_ev(ev),
            "DOCK_MISS": lambda: self._on_dock_ev(ev),
            "DOCK_REAR_BUMP": lambda: self._on_dock_ev(ev),
            "REACHED": lambda: self._on_reached_ev(ev),
            "MOVE_DONE": lambda: self._signal_event_attr("move_done_ev"),
            "ROTATE_DONE": lambda: self._signal_event_attr("rotate_done_ev"),
            "EDGE_DONE": lambda: self._signal_event_attr("edge_done_ev"),
            "OBSTACLE": lambda: self._signal_event_attr("obstacle_ev"),
        }
        fn = simple.get(ev)
        if fn is None:
            return self._handle_fault_or_misc_event(ev)
        fn()
        return True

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
            "REAR_CLEARANCE_STOP": self._on_rear_clearance_stop_ev,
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

    def _safe_record_rear_obstacle(self):
        if not hasattr(self, "_record_rear_obstacle"):
            return
        try:
            self._record_rear_obstacle()
        except Exception:
            pass

    def _on_rear_collision_ev(self):
        now_m = time.monotonic()
        self._last_rear_collision_ts = now_m
        self._rear_clear_until_ts = now_m + 1.5
        self._safe_record_rear_obstacle()
        self.get_logger().warning("Rear wheel-drop while backing cleared by driving forward")
        self.move_done_ev.set()
        self._notify_motion()

    def _on_rear_clearance_stop_ev(self):
        now_m = time.monotonic()
        self._last_rear_collision_ts = now_m
        self._rear_clear_until_ts = now_m + 1.5
        self._safe_record_rear_obstacle()
        self.get_logger().warning("Reverse move stopped by LDS rear-clearance guard")
        self.obstacle_ev.set()
        self.move_done_ev.set()
        self._notify_motion()

    def _on_wheel_drop_ev(self):
        self._confirmed_wheel_drop_ev = True
        self.vacuum_on = False
        self.brush_on = False
        self.side_brush_on = False
        self.wheel_drops = True
        self.dock_result = "WHEEL_DROP"
        self.last_error = "Wheel extended (pickup/drop) triggered safe stop"
        FrameEventsMixin._wake_motion_interlock(self)

    def _on_watchdog_ev(self):
        from driver.follow_path_helpers import bump_stop_cancel_seq
        self.vacuum_on = False
        self.brush_on = False
        self.side_brush_on = False
        self.dock_result = "WATCHDOG"
        self.last_error = "ESP32 deadman watchdog triggered"
        bump_stop_cancel_seq(self)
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

    def _on_uart_fault_ev(self, ev: str):
        self.uart_fault_active = True
        self._uart_fault_seq = int(getattr(self, "_uart_fault_seq", 0)) + 1
        self.uart_recovered_ev.clear()
        self.uart_fault_ev.set()
        self.get_logger().warning(f"[UART_FAULT] ESP32 bridge reported mainboard UART fault ({ev})")

    def _on_uart_retry_ev(self):
        self.uart_fault_active = True
        self.get_logger().info("[UART_RETRY] ESP32 bridge attempting in-band UART resync")

    def _on_uart_recovered_ev(self):
        self.uart_fault_active = False
        self.vacuum_on = self.brush_on = self.side_brush_on = False
        self.uart_dead_ev.clear()
        self.uart_fault_ev.clear()
        self.uart_recovered_ev.set()
        self.uart_recoveries += 1
        self.get_logger().info(f"[UART_RECOVERED] ESP32 bridge resynced mainboard UART (total={self.uart_recoveries})")

    def _on_uart_dead_ev(self):
        self.uart_fault_active = True
        self._uart_fault_seq = int(getattr(self, "_uart_fault_seq", 0)) + 1
        self.uart_dead_ev.set()
        self.uart_fault_ev.set()
        self.get_logger().error("[UART_DEAD] ESP32 bridge exhausted in-band UART retries")

    def _handle_uart_event(self, ev: str) -> bool:
        key = "UART_FAULT" if ev.startswith("UART_FAULT ") else ev
        handlers = {
            "UART_FAULT": lambda: self._on_uart_fault_ev(ev),
            "UART_RETRY": self._on_uart_retry_ev,
            "UART_RECOVERED": self._on_uart_recovered_ev,
            "UART_DEAD": self._on_uart_dead_ev,
        }
        fn = handlers.get(key)
        if fn is None:
            return False
        fn()
        return True

    def _handle_side_graze_ev(self, ev: str):
        parts = ev.split()
        gmask = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
        self.get_logger().info(f"[SIDE_GRAZE] Smooth onboard side deflection (mask={gmask})")

    def _handle_lds_source_ev(self, ev: str):
        src = ev.split(None, 1)[1].strip()
        if not src:
            return
        self.lds_source = src
        self.get_logger().info(f"[LDS_SOURCE] Active LIDAR source: {self.lds_source}")

    def _call_if_present(self, name: str, *args):
        fn = getattr(self, name, None)
        if fn is not None:
            fn(*args)

    def _append_hazard_locked(self, pts: list):
        fn = getattr(self, "_append_hazard_pts", None)
        if fn is None:
            return
        now_h = time.monotonic()
        lock = getattr(self, "_bumper_lock", None)
        if lock is not None:
            with lock:
                fn(now_h, pts)
        else:
            fn(now_h, pts)

    def _stamp_cliff_hazard(self, ev: str, set_error: bool = True):
        pose = _pose_triple(getattr(self, "amcl_pose", None))
        if pose is None:
            return
        from chassis_geom import chassis_front_x_m
        from driver.bumper_context import terrain_hazard_points
        ahead_m = chassis_front_x_m(getattr(self, "kinematics", None)) + 0.025
        pts = terrain_hazard_points(pose[0], pose[1], pose[2], ahead_m=ahead_m)
        self._append_hazard_locked(pts)
        self._call_if_present("_stamp_confirmed_obstacle_to_live_env", pts)
        self._call_if_present("_publish_bumper_cloud")
        if set_error:
            self.last_error = f"Cliff hazard ({ev})"
        self.get_logger().warning(f"[CLIFF_GUARD] {ev} -> stamped {len(pts)} cliff exclusion points ahead of ({pose[0]:.2f},{pose[1]:.2f})")

    def _handle_cap_disabled_ev(self, ev: str):
        parts = ev.split()
        cap = parts[1].strip().lower() if len(parts) >= 2 else ""
        if cap not in ("accel", "analog", "wall", "side_brush"):
            return
        caps = getattr(self, "bridge_caps", None)
        if isinstance(caps, dict):
            caps[cap] = False
        if cap == "side_brush":
            self.side_brush_on = False
        self.get_logger().warning(f"[CAP_DISABLED] Bridge disabled unsupported capability: {cap}")

    _MOTOR_CUTOFF_ATTRS = {
        "VAC_STALLED": "vacuum_on",
        "BRUSH_STALLED": "brush_on",
        "SIDE_BRUSH_STALLED": "side_brush_on",
    }
    _INTERLOCK_ATTRS = {"vac": "vacuum_on", "brush": "brush_on", "side_brush": "side_brush_on"}

    def _motor_cutoff_attr(self, ev: str):
        if ev in self._MOTOR_CUTOFF_ATTRS:
            return self._MOTOR_CUTOFF_ATTRS[ev]
        if ev.startswith("MOTOR_INTERLOCK "):
            return self._INTERLOCK_ATTRS.get(ev.split(None, 1)[1].strip().lower())
        return None

    def _wake_motion_interlock(self):
        from driver.follow_path_helpers import bump_stop_cancel_seq
        bump_stop_cancel_seq(self)
        for attr in ("goal_cancel_ev", "move_done_ev", "rotate_done_ev", "dock_ev"):
            ev_obj = getattr(self, attr, None)
            if ev_obj is not None:
                ev_obj.set()
        notify = getattr(self, "_notify_motion", None)
        if callable(notify):
            notify()

    def _handle_motor_cutoff_ev(self, ev: str) -> bool:
        if ev == "MOTOR_INTERLOCK wheels":
            self._rear_clear_until_ts = 0.0
            self.dock_result = "MOTOR_INTERLOCK"
            self.last_error = f"Motor cutoff ({ev})"
            self._wake_motion_interlock()
            self.get_logger().warning(f"[MOTOR_CUTOFF] {ev} -> cleared rear clear window and woke motion waiters")
            return True
        if ev == "MOTOR_INTERLOCK raw":
            self.last_error = f"Motor cutoff ({ev})"
            self.get_logger().warning(f"[MOTOR_CUTOFF] {ev} -> raw motor command interlocked")
            return True
        attr = self._motor_cutoff_attr(ev)
        if not attr:
            return False
        setattr(self, attr, False)
        self.last_error = f"Motor cutoff ({ev})"
        self.get_logger().warning(f"[MOTOR_CUTOFF] {ev} -> cleared driver motor state")
        return True

    def _handle_meta_event(self, ev: str):
        if self._handle_motor_cutoff_ev(ev):
            return
        if ev.startswith("SIDE_GRAZE"):
            self._handle_side_graze_ev(ev)
        elif ev.startswith("LDS_SOURCE "):
            self._handle_lds_source_ev(ev)
        elif ev.startswith("CAP_DISABLED "):
            self._handle_cap_disabled_ev(ev)
        else:
            self._handle_cliff_meta_ev(ev)

    def _warn_bridge_meta(self, ev: str):
        log_fn = getattr(self, "get_logger", None)
        if callable(log_fn):
            log_fn().warning(f"[{ev}] Bridge reported {ev}")

    def _handle_transient_wheel_drop_ev(self):
        self._transient_wheel_drop_ts = time.monotonic()
        log_fn = getattr(self, "get_logger", None)
        if callable(log_fn):
            log_fn().warning("[WHEEL_DROP_TRANSIENT] Bridge blocked command on transient wheel drop")
        notify = getattr(self, "_notify_motion", None)
        if callable(notify):
            notify()

    def _apply_blocked_reason(self, reason: str):
        if reason == "docked":
            self.ext_pwr = 1
        elif reason == "wheel_drop":
            self.wheel_drops = True
            self.dock_result = "WHEEL_DROP"
            self._blocked_wheel_drop_ts = time.monotonic()

    def _handle_blocked_ev(self, ev: str) -> bool:
        if not ev.startswith("BLOCKED "):
            return False
        reason = ev[8:].strip() or "interlock"
        if reason == "wheel_drop_transient":
            FrameEventsMixin._handle_transient_wheel_drop_ev(self)
            return True
        self.vacuum_on = self.brush_on = self.side_brush_on = False
        FrameEventsMixin._apply_blocked_reason(self, reason)
        self.last_error = f"Motion blocked ({reason})"
        self._wake_motion_interlock()
        if reason == "wheel_drop":
            self._blocked_wd_cancel_seq = int(getattr(self, "_stop_cancel_seq", 0))
        return True

    def _latch_cliff_fault(self, ev: str):
        self.cliff_active = True
        self.vacuum_on = False
        self.brush_on = False
        self.side_brush_on = False
        self.last_error = f"Cliff hazard ({ev})"
        self._stamp_cliff_hazard(ev)
        self._wake_motion_interlock()

    def _dispatch_cliff_ev(self, ev: str):
        if ev.startswith("CLIFF_AVOID "):
            from driver.cliff_avoid import handle_cliff_avoid_frame
            handle_cliff_avoid_frame(self, ev)
        elif ev.startswith("CLIFF "):
            FrameEventsMixin._latch_cliff_fault(self, ev)

    def _handle_cliff_meta_ev(self, ev: str):
        if FrameEventsMixin._handle_blocked_ev(self, ev):
            return
        if ev in ("CLIFF_HOLD", "AUX_FULL"):
            FrameEventsMixin._warn_bridge_meta(self, ev)
            return
        if ev == "HW_DISCONNECTED":
            self.vacuum_on = self.brush_on = self.side_brush_on = False
            self.last_error = "Hardware shim disconnected"
            self._wake_motion_interlock(); return
        FrameEventsMixin._dispatch_cliff_ev(self, ev)

    def _dispatch_event_frame(self, ev: str):
        self.last_event = ev
        self.motion_tracker.record_event(ev, kind="esp")
        self.get_logger().info(f"ESP32 event: {ev}")
        if self._handle_simple_event(ev) or self._handle_uart_event(ev):
            return
        if ev.startswith("BUMPER"):
            self._handle_bumper_event(ev)
        else:
            self._handle_meta_event(ev)
