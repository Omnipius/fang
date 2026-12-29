# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Standalone TCP:9100 CordySweeps bridge daemon for rooted Linux robot vacuums."""

import argparse
import select
import signal
import socket
import threading
import time

try:
    from .hardware_adapter import LoopbackSimAdapter, SysfsLinuxAdapter
    from .protocol import BridgeProtocolSession, FRAME_DELIM
except ImportError:
    from hardware_adapter import LoopbackSimAdapter, SysfsLinuxAdapter
    from protocol import BridgeProtocolSession, FRAME_DELIM

_MAX_TX_BUF_BYTES = 262144
_MAX_RX_BUF_BYTES = 65536


def _encode_frames(frames: list) -> bytes:
    return "".join(f"{f}{FRAME_DELIM}" for f in frames).encode("utf-8")


def _next_delim_idx(buf: str) -> int:
    cuts = [idx for idx in (buf.find("\n"), buf.find("\r"), buf.find(FRAME_DELIM)) if idx >= 0]
    return min(cuts) if cuts else -1


def _drain_lines(buf: str) -> tuple:
    lines = []
    while (cut := _next_delim_idx(buf)) >= 0:
        line = buf[:cut].strip()
        buf = buf[cut + 1:]
        if line:
            lines.append(line)
    return lines, buf


def _close_quiet(sock) -> None:
    if sock is None:
        return
    try:
        sock.close()
    except OSError:
        pass


def _enable_keepalive(conn) -> None:
    try:
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    except OSError:
        pass


def _flush_tx_bytes(conn, tx_buf: bytes):
    if not tx_buf:
        return b"", True
    try:
        sent = conn.send(tx_buf)
        return tx_buf[sent:], True
    except (BlockingIOError, InterruptedError):
        return tx_buf, True
    except OSError:
        return b"", False


class CordySweepsBridgeServer:
    """Single-client TCP:9100 server exposing any VacuumHardwareAdapter to CordySweeps."""

    def __init__(self, adapter, host: str = "0.0.0.0", port: int = 9100, telem_hz: float = 20.0, scan_hz: float = 5.0, deadman_timeout_s: float = 15.0):
        self.adapter = adapter
        self.host = host
        self.port = int(port)
        self.telem_interval = 1.0 / max(1.0, float(telem_hz))
        self.scan_interval = 1.0 / max(0.5, float(scan_hz))
        self.deadman_timeout_s = max(0.5, float(deadman_timeout_s))
        self.session = BridgeProtocolSession(adapter)
        self._stop_ev = threading.Event()
        self._server_sock = None
        self._client_sock = None
        self._tx_buf = b""
        self._last_rx_ts = 0.0
        self._thread = None
        self.bound_port = self.port

    def start(self) -> int:
        """Bind TCP socket and start serving in a background daemon thread."""
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.host, self.port))
        srv.listen(2)
        srv.setblocking(False)
        self._server_sock = srv
        self.bound_port = int(srv.getsockname()[1])
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._serve_loop, daemon=True)
        self._thread.start()
        return self.bound_port

    def stop(self) -> None:
        """Stop server loop, close sockets, and halt hardware motors safely."""
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        _close_quiet(self._client_sock)
        _close_quiet(self._server_sock)
        self._client_sock = None
        self._server_sock = None
        self._tx_buf = b""
        self._stop_all_quiet()

    def _stop_all_quiet(self) -> None:
        try:
            self.adapter.stop_all()
        except Exception:
            pass

    def _on_disconnect_quiet(self) -> None:
        try:
            self.session.on_disconnect()
        except Exception:
            self._stop_all_quiet()

    def _accept_new_client(self) -> None:
        try:
            conn, _addr = self._server_sock.accept()
        except OSError:
            return
        conn.setblocking(False)
        _enable_keepalive(conn)
        if self._client_sock is not None:
            _close_quiet(self._client_sock)
            self._on_disconnect_quiet()
        self._client_sock = conn
        self._tx_buf = b""
        self._last_rx_ts = time.monotonic()
        self.session.on_client_connected()

    def _drop_client(self) -> None:
        _close_quiet(self._client_sock)
        self._client_sock = None
        self._tx_buf = b""
        self._on_disconnect_quiet()

    def _queue_frames(self, frames: list) -> bool:
        if not frames or self._client_sock is None:
            return True
        self._tx_buf += _encode_frames(frames)
        if len(self._tx_buf) > _MAX_TX_BUF_BYTES:
            return False
        self._tx_buf, ok = _flush_tx_bytes(self._client_sock, self._tx_buf)
        return ok

    @staticmethod
    def _is_err_or_stub(line: str, out: list) -> bool:
        if line == "#EDGE_HOLD" or line.startswith(("#EDGE_HOLD ", "SetMotor ")):
            return True
        return len(out) == 1 and str(out[0]).startswith(("#E UNKNOWN_CMD", "#E BAD_"))

    def _is_keepalive_cmd(self, line: str, out: list) -> bool:
        if self._is_err_or_stub(line, out):
            return False
        if line.startswith("#DOCK_STEER ") and not out and not self.session._in_dock_back_mode():
            return False
        return True

    def _process_rx_chunk(self, chunk: bytes, buf: str) -> tuple:
        if len(buf) + len(chunk) > _MAX_RX_BUF_BYTES:
            return "", False
        lines, rest = _drain_lines(buf + chunk.decode("utf-8", errors="ignore"))
        replies, any_known = [], False
        for line in lines:
            out = self.session.handle_line(line)
            any_known = any_known or self._is_keepalive_cmd(line, out)
            replies.extend(out)
        if any_known:
            self._last_rx_ts = time.monotonic()
        return rest, self._queue_frames(replies)

    def _read_client(self, buf: str) -> tuple:
        try:
            chunk = self._client_sock.recv(4096)
        except (BlockingIOError, InterruptedError):
            return buf, True
        except OSError:
            return "", False
        return self._process_rx_chunk(chunk, buf) if chunk else ("", False)

    def _can_stream_now(self) -> bool:
        return bool(self._client_sock and self.session.streaming_enabled() and self.adapter.is_healthy())

    def _maybe_stream(self, now: float, state: dict) -> bool:
        if not self._can_stream_now():
            return True
        frames = []
        if now - state["telem"] >= self.telem_interval:
            frames.append(self.session.build_telem_frame())
            state["telem"] = now
        if now - state["scan"] >= self.scan_interval:
            frames.append(self.session.build_scan_frame())
            state["scan"] = now
        return self._queue_frames(frames)

    def _deadman_expired(self, now: float) -> bool:
        active = self.session.auto_mode or self.session.is_motion_or_motor_active()
        return bool(self._client_sock and active and (now - self._last_rx_ts) > self.deadman_timeout_s)

    def _client_unhealthy(self) -> bool:
        return bool(self._client_sock and not self.adapter.is_healthy())

    def _tick_step(self, now: float, state: dict) -> None:
        if self._deadman_expired(now):
            self._queue_frames(["#E WATCHDOG"])
            self._drop_client()
            return
        dt = max(0.0, min(0.2, now - state["tick"]))
        state["tick"] = now
        events = self.session.tick_motion(dt)
        if not self._queue_frames(events) or self._client_unhealthy() or not self._maybe_stream(now, state):
            self._drop_client()

    def _flush_if_writable(self, writable: list) -> bool:
        if self._client_sock not in writable:
            return True
        self._tx_buf, ok = _flush_tx_bytes(self._client_sock, self._tx_buf)
        return ok

    def _poll_client_rw(self, readable: list, writable: list, buf: str) -> tuple:
        if self._client_sock in readable:
            buf, ok = self._read_client(buf)
            if not ok:
                return "", False
        return (buf, True) if self._flush_if_writable(writable) else ("", False)

    def _poll_client_io(self, readable: list, writable: list, buf: str) -> str:
        if self._server_sock in readable:
            self._accept_new_client()
            buf = ""
        if self._client_sock is None:
            return buf
        buf, ok = self._poll_client_rw(readable, writable, buf)
        if not ok:
            self._drop_client()
            return ""
        return buf

    def _select_sets(self) -> tuple:
        cli = self._client_sock
        rs = [self._server_sock, cli] if cli else [self._server_sock]
        ws = [cli] if (cli and self._tx_buf) else []
        return rs, ws

    def _serve_iteration(self, buf: str, state: dict) -> str:
        try:
            rs, ws = self._select_sets()
            readable, writable, _ = select.select(rs, ws, [], 0.02)
            buf = self._poll_client_io(readable, writable, buf)
            self._tick_step(time.monotonic(), state)
            return buf
        except Exception:
            self._drop_client()
            self._stop_all_quiet()
            return ""

    def _serve_loop(self) -> None:
        buf = ""
        state = {"tick": time.monotonic(), "telem": 0.0, "scan": 0.0}
        try:
            while not self._stop_ev.is_set():
                buf = self._serve_iteration(buf, state)
        finally:
            self._stop_all_quiet()


def _build_adapter(args):
    if args.adapter == "sysfs":
        return SysfsLinuxAdapter(sysfs_root=args.sysfs_root, hw_cmd=args.hw_cmd or None)
    return LoopbackSimAdapter()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="CordySweeps standalone rooted-vacuum TCP:9100 bridge")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument("--adapter", choices=["sim", "sysfs"], default="sysfs")
    parser.add_argument("--sysfs-root", default="/sys/class")
    parser.add_argument("--hw-cmd", default="", help="Optional JSON-lines hardware shim command")
    parser.add_argument("--deadman-timeout", type=float, default=15.0, help="Seconds without client RX before halting")
    args = parser.parse_args(argv)
    adapter = _build_adapter(args)
    server = CordySweepsBridgeServer(adapter, host=args.host, port=args.port, deadman_timeout_s=args.deadman_timeout)
    stop_ev = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda _s, _f: stop_ev.set())
    try:
        bound = server.start()
        print(f"CordySweeps rooted-vacuum bridge listening on {args.host}:{bound} (adapter={args.adapter})", flush=True)
        while not stop_ev.is_set():
            stop_ev.wait(0.5)
    finally:
        server.stop()
        adapter.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
