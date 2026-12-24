# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""TCP socket transport, handshake, keepalive, and UART recovery for NeatoDriver."""

import json
import queue
import select
import socket
import threading
import time
import urllib.request

from kinematics_calibrator import format_geom_command, load_kinematics


class EspTransportMixin:
    def ha_switch(self, turn_on: bool):
        if not self.sup_token or not self.bridge_switch_entity:
            return
        svc = "turn_on" if turn_on else "turn_off"
        req = urllib.request.Request(
            f"http://supervisor/core/api/services/switch/{svc}",
            data=json.dumps({"entity_id": self.bridge_switch_entity}).encode(),
            headers={"Authorization": f"Bearer {self.sup_token}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8) as r:
            r.read()

    def _send_geom_config(self):
        try:
            self.kinematics = load_kinematics()
            self.motion_tracker.wall_sensor_zero_mm = float(self.kinematics.get("wall_sensor_zero_mm", 0.0))
            ack = self._handshake_cmd(format_geom_command(self.kinematics), wait_s=1.0, expect="#ACK GEOM")
            if "#ACK GEOM" not in ack:
                self.get_logger().warning(f"Bridge #GEOM skipped/unsupported: {ack!r}")
        except Exception as exc:
            self.get_logger().warning(f"Bridge #GEOM send failed: {exc}")

    def _send_line(self, line: str) -> bool:
        with self.tx_lock:
            if not self.sock:
                return False
            try:
                if line.startswith("#MOVE -"):
                    self._last_reverse_ts = time.monotonic()
                if not line.endswith("\n"):
                    line += "\n"
                self.sock.sendall(line.encode())
                return True
            except OSError as exc:
                self.last_error = f"TCP send error: {exc}"
                self.get_logger().error(self.last_error)
                self._handle_disconnect()
                return False

    def _handle_disconnect(self):
        was_passive = bool(getattr(self, "passive_mapping", False))
        self._last_disconnect_ts = time.monotonic()
        self.engaged = False
        self.auto_mode = False
        self.passive_mapping = False
        self.goal_cancel_ev.set()
        self.edge_done_ev.set()
        if self.sock:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None
        if was_passive and not self.rx_stop_ev.is_set() and not getattr(self, "_passive_reconnecting", False):
            self._spawn_passive_reconnect()

    def _spawn_passive_reconnect(self):
        self._passive_reconnecting = True
        def _loop():
            try:
                for attempt in range(1, 6):
                    if self.rx_stop_ev.is_set():
                        return
                    time.sleep(1.5 if attempt == 1 else 2.5)
                    if self.rx_stop_ev.is_set():
                        return
                    if hasattr(self, "_reconnect_passive_mapping_once") and self._reconnect_passive_mapping_once():
                        self.get_logger().info(f"[PASSIVE_RECONNECT] Resumed passive mapping stream on attempt {attempt}/5")
                        return
            finally:
                self._passive_reconnecting = False
        threading.Thread(target=_loop, daemon=True).start()

    def _clear_handshake_q(self):
        while not self.handshake_q.empty():
            try:
                self.handshake_q.get_nowait()
            except queue.Empty:
                break

    def _await_handshake_reply(self, exp: str, wait_s: float) -> str:
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            rem = max(0.05, deadline - time.monotonic())
            try:
                txt = self.handshake_q.get(timeout=rem)
            except queue.Empty:
                break
            if exp in txt:
                return txt
        return ""

    def _handshake_cmd(self, cmd_str: str, wait_s: float = 2.5, expect: str = None) -> str:
        from contextlib import nullcontext
        lock = getattr(self, "_handshake_lock", None)
        with (lock if lock is not None else nullcontext()):
            self._clear_handshake_q()
            if not self._send_line(cmd_str):
                raise RuntimeError("TCP bridge not connected")
            exp = expect or ("#PONG" if cmd_str.strip() == "#PING" else cmd_str.strip().split()[0])
            return self._await_handshake_reply(exp, wait_s)

    def _rx_active(self) -> bool:
        return bool(not self.rx_stop_ev.is_set() and (self.engaged or self.passive_mapping))

    def _rx_fail(self, msg: str):
        if self._rx_active():
            self.last_error = msg
            self.get_logger().error(self.last_error)
            self._handle_disconnect()

    def _drain_rx_frames(self, buf: bytes) -> bytes:
        while b"\x1a" in buf:
            idx = buf.index(b"\x1a")
            frame = buf[:idx].decode(errors="replace")
            buf = buf[idx + 1 :]
            self._dispatch_frame(frame)
        return buf

    def _rx_timeout_exceeded(self, last_rx_ts: float) -> bool:
        lim_s = 22.0 if (self.uart_fault_active or (time.monotonic() - self._last_wifi_roam_ts) < 25.0) else 15.0
        if (self.engaged or self.passive_mapping) and (time.monotonic() - last_rx_ts) > lim_s:
            self.last_error = f"TCP bridge telemetry timeout (>{lim_s:.0f}s — robot offline or powered down)"
            self.get_logger().error(self.last_error)
            self._handle_disconnect()
            return True
        return False

    def _recv_rx_chunk(self, sock):
        ready, _, _ = select.select([sock], [], [], 0.5)
        if not ready:
            raise socket.timeout("rx poll")
        chunk = sock.recv(8192)
        if not chunk:
            self._rx_fail("TCP bridge closed by ESP32")
            return None
        return chunk

    def _rx_loop(self, sock):
        buf = b""
        sock.settimeout(4.0)
        last_rx_ts = time.monotonic()
        while not self.rx_stop_ev.is_set() and self.sock is sock:
            try:
                chunk = self._recv_rx_chunk(sock)
                if chunk is None:
                    break
                last_rx_ts = time.monotonic()
                buf = self._drain_rx_frames(buf + chunk)
            except socket.timeout:
                if self._rx_timeout_exceeded(last_rx_ts):
                    break
            except OSError as exc:
                self._rx_fail(f"TCP recv error: {exc}")
                break

    def _roam_hint_eligible(self) -> bool:
        active = bool((self.engaged and self.auto_mode) or getattr(self, "passive_mapping", False))
        return active and bool(self.sock) and not self.uart_fault_ev.is_set()

    @staticmethod
    def _roam_hint_due(now: float, last_t: float, last_h: float) -> bool:
        return last_t > 0.0 and (now - last_t) > 6.5 and (last_h <= 0.0 or (now - last_h) >= 30.0)

    def _maybe_keepalive_roam_hint(self):
        if not self._roam_hint_eligible():
            return
        now = time.monotonic()
        last_t = float(getattr(self, "_last_telem_ts", 0.0) or 0.0)
        last_h = float(getattr(self, "_last_keepalive_roam_hint_ts", 0.0) or 0.0)
        if self._roam_hint_due(now, last_t, last_h):
            self._last_keepalive_roam_hint_ts = now
            self._send_line("#ROAM_CHECK")
            self.get_logger().info(f"[WIFI_HINT] Telemetry silent for {now - last_t:.1f}s -> sent #ROAM_CHECK")

    def _keepalive_loop(self):
        """Dedicated heartbeat so synchronous ROS/Nav2 waits never trip ESP32 deadman watchdog."""
        while True:
            time.sleep(1.5)
            try:
                if self.engaged and self.auto_mode and self.sock:
                    self._send_line("#KEEPALIVE")
                self._maybe_keepalive_roam_hint()
            except Exception:
                pass

    def _parse_kv(self, resp: str) -> dict:
        out = {}
        for ln in resp.splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 2:
                out[p[0]] = p[1]
        return out

    def _uart_tier1_done(self) -> bool:
        return bool(self.uart_recovered_ev.is_set() or self.uart_dead_ev.is_set() or self.goal_cancel_ev.is_set() or not self.sock)

    def _wait_uart_tier1(self, request_esp: bool) -> bool:
        if request_esp:
            self.uart_recovered_ev.clear()
            self.uart_dead_ev.clear()
            if self.sock and self.auto_mode:
                self._send_line("#UART_RECOVER")
        wait_until = time.monotonic() + 12.0
        while time.monotonic() < wait_until and not self._uart_tier1_done():
            time.sleep(0.25)
        return self.uart_recovered_ev.is_set()

    def _close_sock_quiet(self):
        old_sock = self.sock
        self.sock = None
        if old_sock:
            try:
                old_sock.close()
            except OSError:
                pass

    def _reconnect_bridge_tier2(self, saved_vac: bool, saved_brush: bool, saved_profile: str, saved_amcl: list):
        self.auto_mode = False
        self.rx_stop_ev.set()
        self._close_sock_quiet()
        self.ha_switch(False)
        time.sleep(2.0)
        self.ha_switch(True)
        time.sleep(1.5)
        s = socket.create_connection((self.robot_host, self.robot_port), timeout=5.0)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if hasattr(self, "_apply_tcp_keepalive"):
            self._apply_tcp_keepalive(s)
        self.rx_stop_ev.clear()
        self._engage_handshake_active = True
        self.sock = s
        self.rx_thread = threading.Thread(target=self._rx_loop, args=(s,), daemon=True)
        self.rx_thread.start()
        pong = self._handshake_cmd("#PING", wait_s=2.0, expect="#PONG")
        if "#PONG" not in pong:
            self._engage_handshake_active = False
            raise RuntimeError(f"Unexpected PING after bridge bounce: {pong!r}")
        self._handshake_cmd("TestMode On", wait_s=3.0)
        self._handshake_cmd("SetLDSRotation On", wait_s=2.5)
        self._handshake_cmd("SetMotor LWheelEnable RWheelEnable", wait_s=2.5)
        time.sleep(3.0)
        ack = self._handshake_cmd("#AUTO ON", wait_s=2.0, expect="#ACK AUTO_ON")
        if "AUTO_ON" not in ack:
            self._engage_handshake_active = False
            raise RuntimeError(f"Failed to re-enter #AUTO ON: {ack!r}")
        if hasattr(self, "_accumulate_slam_odom_before_reset"):
            self._accumulate_slam_odom_before_reset(zero_odom=True)
        elif hasattr(self, "_set_odom_snapshot"):
            self._set_odom_snapshot(0.0, 0.0, 0.0, 0.0, 0.0)
        else:
            self.odom_x = self.odom_y = self.odom_th = self.vx = self.vth = 0.0
        if hasattr(self, "_reset_post_auto_scan_state"):
            self._reset_post_auto_scan_state()
        self._engage_handshake_active = False
        self._send_geom_config()
        self._finish_tier2_restore(saved_vac, saved_brush, saved_profile, saved_amcl)

    def _finish_tier2_restore(self, saved_vac: bool, saved_brush: bool, saved_profile: str, saved_amcl: list):
        self.auto_mode = True
        self.engaged = True
        self.uart_fault_active = False
        self.uart_fault_ev.clear()
        self.uart_dead_ev.clear()
        self.stalled_ev.clear()
        self.uart_recoveries += 1
        self.set_motion_profile(saved_profile)
        if saved_vac:
            self._send_line("#VAC 65")
            self.vacuum_on = True
        if saved_brush:
            self._send_line("#BRUSH 1200")
            self.brush_on = True
        self._wait_fresh_scan(timeout=4.0)
        self.publish_initial_pose(saved_amcl[0], saved_amcl[1], saved_amcl[2])
        self._auto_relocalize_if_drifted(force_global=False)
        self._clear_costmaps()

    def _recover_uart_link(self, request_esp: bool = False) -> bool:
        """Gracefully recover mainboard UART sync via Tier-1 ESP resync or Tier-2 bridge reconnect."""
        self.get_logger().warning("[UART_RECOVER] Starting Tier-1 in-bridge UART recovery")
        self.uart_fault_active = True
        if self._wait_uart_tier1(request_esp):
            self.uart_fault_active = False
            self.uart_fault_ev.clear()
            self.stalled_ev.clear()
            self._wait_fresh_scan(timeout=4.0)
            self._auto_relocalize_if_drifted(force_global=False)
            self._clear_costmaps()
            self.get_logger().info("[UART_RECOVER] Tier-1 recovery succeeded")
            return True
        if self.goal_cancel_ev.is_set():
            self.uart_fault_active = False
            self.uart_fault_ev.clear()
            return False
        self.get_logger().warning("[UART_RECOVER] Tier-1 failed; starting Tier-2 bridge reconnect")
        saved = (bool(self.vacuum_on), bool(self.brush_on), str(self.motion_profile or "transit"), list(self.amcl_pose))
        with self.ctrl_lock:
            try:
                self._reconnect_bridge_tier2(*saved)
                self.get_logger().info("[UART_RECOVER] Tier-2 reconnect succeeded")
                return True
            except Exception as exc:
                self.last_error = f"UART link unrecoverable: {exc}"
                self.get_logger().error(self.last_error)
                self._handle_disconnect()
                return False
