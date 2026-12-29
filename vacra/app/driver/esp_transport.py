# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""TCP socket transport, handshake, keepalive, and UART recovery for VacRaDriver."""

import json
import os
import queue
import select
import socket
import threading
import time

from ha_supervisor import supervisor_request
from kinematics_calibrator import format_geom2_command, format_geom_command, load_kinematics


_LEGACY_CAPS = {
    "gen": 3, "proto": 1, "tap": False, "accel": True,
    "analog": True, "wall": True, "side_brush": False, "roam": False,
}


def _apply_cap_token(caps: dict, tok: str):
    if "=" not in tok:
        return
    k, v = tok.split("=", 1)
    if k in ("gen", "proto"):
        caps[k] = int(v)
    elif k in ("tap", "accel", "analog", "wall", "side_brush", "roam"):
        caps[k] = (v == "1")


def _parse_caps_reply(reply: str):
    if not reply or "#CAPS " not in reply:
        return None
    tail = reply.split("#CAPS ", 1)[1].strip()
    caps = dict(_LEGACY_CAPS)
    for tok in tail.split():
        try:
            _apply_cap_token(caps, tok)
        except ValueError:
            pass
    return caps


class EspTransportMixin:
    def _esphome_http_switch(self, svc: str) -> None:
        host = str(getattr(self, "robot_host", "") or "").strip()
        if not host:
            return
        import http.client
        conn = None
        try:
            conn = http.client.HTTPConnection(host, 80, timeout=2.0)
            conn.request("POST", f"/switch/nav2_bridge/{svc}")
            conn.getresponse().read()
        except Exception:
            pass
        finally:
            if conn is not None:
                conn.close()

    def _tcp_bridge_reachable(self) -> bool:
        host = str(getattr(self, "robot_host", "") or "").strip()
        port = int(getattr(self, "robot_port", 9100) or 9100)
        if not host: return False
        try:
            with socket.create_connection((host, port), timeout=0.25): return True
        except OSError: return False
    def _direct_tcp_ready(self, turn_on: bool) -> bool:
        return bool(not self.bridge_switch_entity and turn_on and self._tcp_bridge_reachable())
    def _skip_ha_switch(self, turn_on: bool) -> bool:
        if getattr(getattr(self, "backend", None), "uses_nav2_controller", False):
            return True
        from kinematics_calibrator_helpers import esphome_http_switch_enabled
        if self.sup_token and self.bridge_switch_entity:
            return False
        return (not esphome_http_switch_enabled()) or self._direct_tcp_ready(turn_on)
    def ha_switch(self, turn_on: bool):
        if self._skip_ha_switch(turn_on): return
        svc = "turn_on" if turn_on else "turn_off"
        if not self.sup_token or not self.bridge_switch_entity:
            self._esphome_http_switch(svc); return
        supervisor_request("POST", f"/core/api/services/switch/{svc}", self.sup_token, {"entity_id": self.bridge_switch_entity}, timeout=8.0)

    def _probe_bridge_caps(self) -> dict:
        try:
            reply = self._handshake_cmd("#CAPS", wait_s=0.6, expect="#CAPS")
        except Exception:
            reply = ""
        parsed = _parse_caps_reply(reply)
        self.bridge_caps = parsed if parsed is not None else dict(_LEGACY_CAPS)
        if parsed is not None:
            self.get_logger().info(f"Bridge #CAPS detected: {self.bridge_caps}")
        else:
            self.get_logger().info("Bridge #CAPS unsupported (legacy firmware); using Gen3 #GEOM defaults")
        return self.bridge_caps

    def _opt_geom_int(self, attr: str, env_name: str):
        val = getattr(self, attr, None)
        if val is not None:
            return int(val)
        raw = os.environ.get(env_name, "").strip()
        return int(raw) if raw.isdigit() else None

    def _geom2_side_brush_arg(self):
        if bool(getattr(self, "side_brush_enabled", False)):
            return True
        return False if os.environ.get("NEATO_SIDE_BRUSH_ENABLED", "").strip() else None

    def _effective_stop_mm(self):
        if int((getattr(self, "bridge_caps", None) or {}).get("gen", 3)) == 2:
            return 0
        return self._opt_geom_int("stop_dist_mm", "NEATO_STOP_DIST_MM")

    def _try_send_geom2(self) -> bool:
        sb_arg = self._geom2_side_brush_arg()
        cmd2 = format_geom2_command(
            self.kinematics,
            max_lin=float(getattr(self, "max_linear_vel", 0.24)),
            edge_lin=float(getattr(self, "edge_linear_vel", 0.12)),
            max_ang=float(getattr(self, "max_angular_vel", 0.75)),
            lds_min_m=float(getattr(self, "lds_min_range_m", 0.16)),
            lds_max_m=float(getattr(self, "lds_max_range_m", 5.05)),
            cliff_mm=float(getattr(self, "cliff_sensor_mm", 80.0)),
            stop_mm=self._effective_stop_mm(),
            vac_rearm=self._opt_geom_int("vac_rearm_rpm", "NEATO_VAC_REARM_RPM"),
            brush_rearm=self._opt_geom_int("brush_rearm_rpm", "NEATO_BRUSH_REARM_RPM"),
            side_brush=sb_arg,
        )
        ok = "#ACK GEOM2" in self._handshake_cmd(cmd2, wait_s=1.0, expect="#ACK GEOM2")
        if ok and sb_arg is not None:
            self.bridge_caps["side_brush"] = bool(sb_arg)
        return ok

    def _send_geom2_or_legacy(self, caps: dict):
        if caps.get("proto", 1) >= 2 and self._try_send_geom2():
            return
        ack = self._handshake_cmd(format_geom_command(self.kinematics), wait_s=1.0, expect="#ACK GEOM")
        if "#ACK GEOM" not in ack:
            self.get_logger().warning(f"Bridge #GEOM skipped/unsupported: {ack!r}")

    def _send_geom_config(self):
        try:
            from chassis_geom import _opt_float
            self.kinematics = load_kinematics()
            self.motion_tracker.wall_sensor_zero_mm = _opt_float(self.kinematics, "wall_sensor_zero_mm", 0.0, lo=-40.0, hi=120.0)
            self._send_geom2_or_legacy(self._probe_bridge_caps())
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

    def _should_spawn_passive_reconnect(self, was_passive: bool) -> bool:
        return was_passive and not self.rx_stop_ev.is_set() and not getattr(self, "_disengaging", False) and not getattr(self, "_passive_reconnecting", False)

    def _wake_waiters_disconnect(self):
        for attr in ("goal_cancel_ev", "edge_done_ev", "move_done_ev", "rotate_done_ev", "dock_ev"):
            ev = getattr(self, attr, None)
            if ev is not None:
                ev.set()
        notify = getattr(self, "_notify_motion", None)
        if callable(notify):
            notify()

    def _handle_disconnect(self):
        was_passive = bool(getattr(self, "passive_mapping", False))
        self._last_disconnect_ts, self._last_tcp_rx_ts = time.monotonic(), 0.0
        self._engage_handshake_active = False
        self.engaged = self.vacuum_on = self.brush_on = self.side_brush_on = False
        self.auto_mode = False
        self.passive_mapping = False
        EspTransportMixin._wake_waiters_disconnect(self)
        self._close_sock_quiet()
        if self._should_spawn_passive_reconnect(was_passive):
            self._spawn_passive_reconnect()

    def _passive_reconnect_stale(self, gen: int) -> bool:
        return self.rx_stop_ev.is_set() or int(getattr(self, "_passive_reconnect_gen", 0)) != gen or getattr(self, "sock", None) is not None

    def _passive_reconnect_hit(self, attempt: int, gen: int = 0) -> bool:
        if self._passive_reconnect_stale(gen): return True
        if hasattr(self, "_reconnect_passive_mapping_once") and self._reconnect_passive_mapping_once(gen):
            self.get_logger().info(f"[PASSIVE_RECONNECT] Resumed passive mapping stream on attempt {attempt}/5")
            return True
        return False

    def _try_passive_reconnect_once(self, attempt: int, gen: int = 0) -> bool:
        if self._passive_reconnect_stale(gen): return True
        self.rx_stop_ev.wait(timeout=1.5 if attempt == 1 else 2.5)
        return self._passive_reconnect_stale(gen) or self._passive_reconnect_hit(attempt, gen)

    def _passive_reconnect_loop(self, gen: int = 0):
        try:
            attempt = 1
            while attempt <= 5 and not self._try_passive_reconnect_once(attempt, gen): attempt += 1
        finally:
            if int(getattr(self, "_passive_reconnect_gen", 0)) == gen: self._passive_reconnecting = False

    def _spawn_passive_reconnect(self):
        gen = int(getattr(self, "_passive_reconnect_gen", 0)) + 1
        self._passive_reconnect_gen, self._passive_reconnecting = gen, True
        threading.Thread(target=self._passive_reconnect_loop, args=(gen,), daemon=True).start()

    def _pop_handshake_one(self) -> bool:
        try:
            self.handshake_q.get_nowait()
            return True
        except queue.Empty:
            return False

    def _clear_handshake_q(self):
        while not self.handshake_q.empty() and self._pop_handshake_one():
            pass

    def _poll_handshake_reply(self, exp: str, deadline: float):
        rem = max(0.05, deadline - time.monotonic())
        try:
            txt = self.handshake_q.get(timeout=rem)
        except queue.Empty:
            return None
        return txt if exp in txt else ""

    def _await_handshake_reply(self, exp: str, wait_s: float) -> str:
        deadline = time.monotonic() + wait_s
        res = ""
        while res == "" and time.monotonic() < deadline:
            res = self._poll_handshake_reply(exp, deadline)
        return res or ""

    def _handshake_cmd(self, cmd_str: str, wait_s: float = 2.5, expect: str = None) -> str:
        from contextlib import nullcontext
        lock = getattr(self, "_handshake_lock", None)
        with (lock if lock is not None else nullcontext()):
            self._clear_handshake_q()
            if not self._send_line(cmd_str):
                raise RuntimeError("TCP bridge not connected")
            exp = expect or ("#PONG" if cmd_str.strip() == "#PING" else cmd_str.strip().split()[0])
            return self._await_handshake_reply(exp, wait_s)

    def _rx_active(self, sock=None) -> bool:
        same = (sock is None) or (getattr(self, "sock", None) is sock)
        return bool(same and not self.rx_stop_ev.is_set() and (self.engaged or self.passive_mapping))

    def _rx_fail(self, msg: str, sock=None):
        if self._rx_active(sock):
            self.last_error = msg; self.get_logger().error(self.last_error); self._handle_disconnect()
    def _dispatch_frame_safe(self, frame: str):
        try: self._dispatch_frame(frame)
        except ValueError as exc: self.get_logger().warning(f"Dropping malformed RX frame: {exc}")
    def _rx_frame_fenced(self, sock) -> bool:
        return self.rx_stop_ev.is_set() or (sock is not None and getattr(self, "sock", None) is not sock)

    def _drain_rx_frames(self, buf: bytes, sock=None) -> bytes:
        while b"\x1a" in buf:
            if self._rx_frame_fenced(sock): return b""
            idx = buf.index(b"\x1a")
            frame, buf = buf[:idx].decode(errors="replace"), buf[idx + 1 :]
            self._dispatch_frame_safe(frame)
        return buf

    def _rx_timeout_limit_s(self) -> float:
        roam_recent = (time.monotonic() - self._last_wifi_roam_ts) < 25.0
        return 22.0 if (self.uart_fault_active or roam_recent) else 15.0

    def _rx_timeout_exceeded(self, last_rx_ts: float, sock=None) -> bool:
        lim_s = self._rx_timeout_limit_s()
        timed_out = self._rx_active(sock) and (time.monotonic() - last_rx_ts) > lim_s
        if not timed_out:
            return False
        self.last_error = f"TCP bridge telemetry timeout (>{lim_s:.0f}s — robot offline or powered down)"
        self.get_logger().error(self.last_error)
        self._handle_disconnect()
        return True

    def _recv_rx_chunk(self, sock):
        ready, _, _ = select.select([sock], [], [], 0.5)
        if not ready:
            raise socket.timeout("rx poll")
        chunk = sock.recv(8192)
        if not chunk:
            self._rx_fail("TCP bridge closed by ESP32", sock)
            return None
        return chunk

    def _rx_step(self, sock, buf: bytes, last_rx_ts: float) -> tuple:
        try:
            chunk = self._recv_rx_chunk(sock)
            if chunk is None: return False, buf, last_rx_ts
            now_rx = self._last_tcp_rx_ts = time.monotonic()
            return True, self._drain_rx_frames(buf + chunk, sock), now_rx
        except socket.timeout:
            return (not self._rx_timeout_exceeded(last_rx_ts, sock)), buf, last_rx_ts
        except (OSError, ValueError) as exc:
            self._rx_fail(f"TCP recv error: {exc}", sock)
            return False, buf, last_rx_ts

    def _rx_loop(self, sock):
        buf = b""
        sock.settimeout(4.0)
        last_rx_ts = time.monotonic()
        self._last_tcp_rx_ts = last_rx_ts
        ok = True
        while ok and not self.rx_stop_ev.is_set() and self.sock is sock:
            ok, buf, last_rx_ts = self._rx_step(sock, buf, last_rx_ts)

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

    def _keepalive_send_if_ready(self):
        if self.engaged and self.auto_mode and self.sock:
            self._send_line("#KEEPALIVE")

    def _keepalive_tick(self):
        try:
            if not self.rx_stop_ev.is_set():
                self._keepalive_send_if_ready()
                self._maybe_keepalive_roam_hint()
        except Exception:
            pass

    def _keepalive_loop(self):
        """Dedicated heartbeat so synchronous ROS/Nav2 waits never trip ESP32 deadman watchdog."""
        while True:
            time.sleep(1.5)
            self._keepalive_tick()

    @staticmethod
    def _parse_kv_line(out: dict, ln: str):
        p = [x.strip() for x in ln.split(",")]
        if len(p) >= 2:
            out[p[0]] = p[1]

    def _parse_kv(self, resp: str) -> dict:
        out = {}
        for ln in resp.splitlines():
            self._parse_kv_line(out, ln)
        return out

    def _uart_tier1_done(self) -> bool:
        from driver.dock_controller_helpers import tier1_wait_done; return tier1_wait_done(self)

    def _kick_uart_tier1(self):
        self.uart_recovered_ev.clear()
        self.uart_dead_ev.clear()
        if self.sock and self.auto_mode:
            self._send_line("#UART_RECOVER")

    def _wait_uart_tier1(self, request_esp: bool) -> bool:
        if request_esp:
            self._kick_uart_tier1()
        wait_until = time.monotonic() + 12.0
        while time.monotonic() < wait_until and not self._uart_tier1_done():
            time.sleep(0.25)
        return self.uart_recovered_ev.is_set()

    @staticmethod
    def _safe_close_sock(sock):
        try:
            sock.close()
        except OSError:
            pass

    def _close_sock_quiet(self):
        old_sock = self.sock
        self.sock = None
        if old_sock:
            self._safe_close_sock(old_sock)

    def _reset_odom_after_tier2(self):
        if hasattr(self, "_accumulate_slam_odom_before_reset"):
            self._accumulate_slam_odom_before_reset(zero_odom=True)
        elif hasattr(self, "_set_odom_snapshot"):
            self._set_odom_snapshot(0.0, 0.0, 0.0, 0.0, 0.0)
        else:
            self.odom_x = self.odom_y = self.odom_th = self.vx = self.vth = 0.0
        if hasattr(self, "_reset_post_auto_scan_state"):
            self._reset_post_auto_scan_state()

    def _open_tier2_socket(self):
        from driver.mapping_lifecycle_helpers import _join_rx_thread_quiet
        _join_rx_thread_quiet(self)
        s = socket.create_connection((self.robot_host, self.robot_port), timeout=5.0)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if hasattr(self, "_apply_tcp_keepalive"):
            self._apply_tcp_keepalive(s)
        self.rx_stop_ev.clear()
        self._engage_handshake_active = True
        self.sock = s
        self.rx_thread = threading.Thread(target=self._rx_loop, args=(s,), daemon=True)
        self.rx_thread.start()

    def _verify_tier2_charger(self) -> bool:
        from battery_cal import has_valid_power_kv
        return has_valid_power_kv(self._read_charger_kv(require_power=True)) if hasattr(self, "_read_charger_kv") else False
    def _verify_tier2_digital(self) -> bool:
        from battery_cal import parse_wheel_drop_kv
        ok, dropped = parse_wheel_drop_kv(self._parse_kv(self._handshake_cmd("GetDigitalSensors", wait_s=2.0, expect="SNSR_LEFT_WHEEL_EXTENDED")))
        if not ok: return False
        self.wheel_drops = dropped; return True
    def _run_tier2_handshake(self):
        from driver.dock_controller_helpers import raise_if_uart_aborted, verify_tier2_sensors_and_enable_wheels
        self._tier2_sensors_verified = False
        if "#PONG" not in (pong := self._handshake_cmd("#PING", wait_s=2.0, expect="#PONG")): raise RuntimeError(f"Unexpected PING after bridge bounce: {pong!r}")
        raise_if_uart_aborted(self)
        for cmd, wt in (("TestMode On", 3.0), ("SetLDSRotation On", 2.5)): self._handshake_cmd(cmd, wait_s=wt)
        verify_tier2_sensors_and_enable_wheels(self); self._assert_tier2_auto_on()
    def _assert_tier2_auto_on(self):
        from driver.dock_controller_helpers import raise_if_uart_aborted; raise_if_uart_aborted(self)
        if not getattr(self, "_tier2_sensors_verified", True): raise RuntimeError("Tier-2 handshake blocked: sensors unreadable")
        if "AUTO_ON" not in (ack := self._handshake_cmd("#AUTO ON", wait_s=2.0, expect="#ACK AUTO_ON")): raise RuntimeError(f"Failed to re-enter #AUTO ON: {ack!r}")
    def _reconnect_bridge_tier2(self, saved_vac: bool, saved_brush: bool, saved_profile: str, saved_amcl: list, saved_side_brush: bool = False):
        from driver.dock_controller_helpers import raise_if_uart_aborted; raise_if_uart_aborted(self)
        self.auto_mode = False; self.rx_stop_ev.set(); self._close_sock_quiet()
        self.ha_switch(False); time.sleep(2.0); self.ha_switch(True); time.sleep(1.5)
        self._tier2_uart_seq = int(getattr(self, "_uart_fault_seq", 0))
        self._open_tier2_socket()
        try: self._run_tier2_handshake()
        finally: self._engage_handshake_active = False
        self._reset_odom_after_tier2()
        return self._finish_tier2_restore(saved_vac, saved_brush, saved_profile, saved_amcl, saved_side_brush)

    def _restore_tier2_vac(self):
        self.vacuum_on = False if self._tier2_restore_blocked() else bool(self._send_line(f"#VAC {self._vac_cmd_pct() if hasattr(self, '_vac_cmd_pct') else 65}"))
    def _restore_tier2_brush(self):
        self.brush_on = False if self._tier2_restore_blocked() else bool(self._send_line(f"#BRUSH {self._brush_cmd_rpm() if hasattr(self, '_brush_cmd_rpm') else 1200}"))
    def _can_restore_side_brush(self, saved_side_brush: bool) -> bool:
        caps = getattr(self, "bridge_caps", None) or getattr(self, "caps", None) or {}
        return bool(saved_side_brush and caps.get("side_brush") and getattr(self, "side_brush_enabled", False))
    def _restore_tier2_side_brush(self, saved_side_brush: bool):
        self.side_brush_on = False if self._tier2_restore_blocked() else (bool(self._send_line("#SIDE_BRUSH 100")) if self._can_restore_side_brush(saved_side_brush) else False)

    def _tier2_restore_blocked(self) -> bool:
        from driver.dock_controller_helpers import tier2_restore_blocked; return tier2_restore_blocked(self)

    def _restore_tier2_motors(self, saved_vac: bool, saved_brush: bool, saved_side_brush: bool = False):
        if self._tier2_restore_blocked(): self.vacuum_on = self.brush_on = self.side_brush_on = False; return
        if saved_vac: self._restore_tier2_vac()
        if saved_brush: self._restore_tier2_brush()
        self._restore_tier2_side_brush(saved_side_brush)

    def _finish_tier2_restore(self, saved_vac: bool, saved_brush: bool, saved_profile: str, saved_amcl: list, saved_side_brush: bool = False) -> bool:
        from driver.dock_controller_helpers import finish_tier2_restore_impl
        return finish_tier2_restore_impl(self, saved_vac, saved_brush, saved_profile, saved_amcl, saved_side_brush)

    def _recover_uart_tier2(self) -> bool:
        self.get_logger().warning("[UART_RECOVER] Tier-1 failed; starting Tier-2 bridge reconnect")
        saved = (bool(self.vacuum_on), bool(self.brush_on), str(self.motion_profile or "transit"), list(self.amcl_pose), bool(getattr(self, "side_brush_on", False)))
        with self.ctrl_lock:
            try:
                ok = bool(self._reconnect_bridge_tier2(*saved))
                if ok: self.get_logger().info("[UART_RECOVER] Tier-2 reconnect succeeded")
                return ok
            except Exception as exc:
                from driver.mapping_lifecycle_helpers import teardown_failed_engage
                self.last_error = f"UART link unrecoverable: {exc}"; self.get_logger().error(self.last_error); teardown_failed_engage(self); return False
    def _recover_uart_link(self, request_esp: bool = False) -> bool:
        """Gracefully recover mainboard UART sync via Tier-1 ESP resync or Tier-2 bridge reconnect."""
        from driver.dock_controller_helpers import uart_recover_aborted, uart_recover_blocked_msg
        if (blk := uart_recover_blocked_msg(self)): self.last_error = blk; self.vacuum_on = self.brush_on = self.side_brush_on = False; return False
        self.get_logger().warning("[UART_RECOVER] Starting Tier-1 in-bridge UART recovery"); self.uart_fault_active = True
        t1_ok = self._wait_uart_tier1(request_esp)
        if uart_recover_aborted(self): self.vacuum_on = self.brush_on = self.side_brush_on = False; return False
        if t1_ok:
            self.uart_fault_active = False; self.uart_fault_ev.clear(); self.stalled_ev.clear()
            self._wait_fresh_scan(timeout=4.0); self._auto_relocalize_if_drifted(force_global=False); self._clear_costmaps()
            self.get_logger().info("[UART_RECOVER] Tier-1 recovery succeeded"); return True
        return self._recover_uart_tier2()
