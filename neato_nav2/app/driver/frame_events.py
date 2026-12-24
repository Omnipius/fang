# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""ESP32 bumper, safety, motion, and UART event frame handlers for FrameParserMixin."""

import time


class FrameEventsMixin:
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

    def _parse_bump_lead(self, parts: list, bmask_ev: int) -> tuple:
        if len(parts) >= 4:
            try:
                return int(parts[2]), float(parts[3])
            except ValueError:
                return 0, None
        if (bmask_ev & 6) == 6:
            return self._compute_bump_diff_from_onsets()
        return (bmask_ev & 6, None) if (bmask_ev & 6) in (2, 4) else (0, None)

    def _handle_bumper_event(self, ev: str):
        parts = ev.split()
        if len(parts) >= 2 and parts[1].lstrip("-").isdigit():
            self.last_bump_event_mask = int(parts[1])
        else:
            b = getattr(self, "bumpers", None) or {}
            bits = (("LSIDE", 1), ("LFRONT", 2), ("RFRONT", 4), ("RSIDE", 8), ("LLDS", 16), ("RLDS", 32))
            self.last_bump_event_mask = sum(bit for name, bit in bits if b.get(name))
        bmask_ev = int(getattr(self, "last_bump_event_mask", 0) or 0)
        self.last_bump_lead_bit, self.last_bump_diff_ms = self._parse_bump_lead(parts, bmask_ev)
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

    def _handle_meta_event(self, ev: str):
        if ev.startswith("SIDE_GRAZE"):
            parts = ev.split()
            gmask = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
            self.get_logger().info(f"[SIDE_GRAZE] Smooth onboard side deflection (mask={gmask})")
        elif ev.startswith("LDS_SOURCE "):
            src = ev.split(None, 1)[1].strip()
            if src:
                self.lds_source = src
                self.get_logger().info(f"[LDS_SOURCE] Active LIDAR source: {self.lds_source}")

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
