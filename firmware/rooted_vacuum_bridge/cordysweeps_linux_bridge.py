# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Standalone TCP:9100 CordySweeps bridge daemon for rooted Linux robot vacuums."""

import argparse
import select
import signal
import socket
import threading
import time

from .hardware_adapter import LoopbackSimAdapter, SysfsLinuxAdapter
from .protocol import BridgeProtocolSession, FRAME_DELIM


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


def _send_frames_quiet(conn, frames: list) -> bool:
    if not frames:
        return True
    try:
        conn.sendall(_encode_frames(frames))
        return True
    except OSError:
        return False


def _close_quiet(sock) -> None:
    if sock is None:
        return
    try:
        sock.close()
    except OSError:
        pass


class CordySweepsBridgeServer:
    """Single-client TCP:9100 server exposing any VacuumHardwareAdapter to CordySweeps."""

    def __init__(self, adapter, host: str = "0.0.0.0", port: int = 9100, telem_hz: float = 20.0, scan_hz: float = 5.0):
        self.adapter = adapter
        self.host = host
        self.port = int(port)
        self.telem_interval = 1.0 / max(1.0, float(telem_hz))
        self.scan_interval = 1.0 / max(0.5, float(scan_hz))
        self.session = BridgeProtocolSession(adapter)
        self._stop_ev = threading.Event()
        self._server_sock = None
        self._client_sock = None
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
        self.adapter.stop_all()

    def _accept_new_client(self) -> None:
        try:
            conn, _addr = self._server_sock.accept()
        except OSError:
            return
        conn.setblocking(False)
        if self._client_sock is not None:
            _close_quiet(self._client_sock)
            self.session.on_disconnect()
        self._client_sock = conn

    def _drop_client(self) -> None:
        _close_quiet(self._client_sock)
        self._client_sock = None
        self.session.on_disconnect()

    def _read_client(self, buf: str) -> tuple:
        try:
            chunk = self._client_sock.recv(4096)
        except OSError:
            return "", False
        if not chunk:
            return "", False
        lines, rest = _drain_lines(buf + chunk.decode("utf-8", errors="ignore"))
        replies = []
        for line in lines:
            replies.extend(self.session.handle_line(line))
        return rest, _send_frames_quiet(self._client_sock, replies)

    def _maybe_stream(self, now: float, state: dict) -> bool:
        if not (self._client_sock and self.session.auto_mode):
            return True
        frames = []
        if now - state["telem"] >= self.telem_interval:
            frames.append(self.session.build_telem_frame())
            state["telem"] = now
        if now - state["scan"] >= self.scan_interval:
            frames.append(self.session.build_scan_frame())
            state["scan"] = now
        return _send_frames_quiet(self._client_sock, frames)

    def _tick_step(self, now: float, state: dict) -> None:
        dt = max(0.0, min(0.2, now - state["tick"]))
        state["tick"] = now
        events = self.session.tick_motion(dt)
        if self._client_sock and events and not _send_frames_quiet(self._client_sock, events):
            self._drop_client()
            return
        if not self._maybe_stream(now, state):
            self._drop_client()

    def _poll_client_io(self, readable: list, buf: str) -> str:
        if self._server_sock in readable:
            self._accept_new_client()
            buf = ""
        if self._client_sock and self._client_sock in readable:
            buf, ok = self._read_client(buf)
            if not ok:
                self._drop_client()
                return ""
        return buf

    def _serve_loop(self) -> None:
        buf = ""
        state = {"tick": time.monotonic(), "telem": 0.0, "scan": 0.0}
        while not self._stop_ev.is_set():
            socks = [self._server_sock] + ([self._client_sock] if self._client_sock else [])
            readable, _, _ = select.select(socks, [], [], 0.02)
            buf = self._poll_client_io(readable, buf)
            self._tick_step(time.monotonic(), state)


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
    args = parser.parse_args(argv)
    adapter = _build_adapter(args)
    server = CordySweepsBridgeServer(adapter, host=args.host, port=args.port)
    stop_ev = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda _s, _f: stop_ev.set())
    bound = server.start()
    print(f"CordySweeps rooted-vacuum bridge listening on {args.host}:{bound} (adapter={args.adapter})", flush=True)
    try:
        while not stop_ev.is_set():
            stop_ev.wait(0.5)
    finally:
        server.stop()
        adapter.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
