# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Lifecycle helpers for MappingControllerMixin."""

import threading
import time


def open_and_ping_mapping(ctrl, hot_reconnect: bool) -> None:
    s = ctrl._open_bridge_socket(hot_reconnect)
    ctrl.rx_stop_ev.clear()
    ctrl.auto_mode = ctrl.passive_mapping = ctrl.engaged = False
    ctrl.sock = s
    ctrl.rx_thread = threading.Thread(target=ctrl._rx_loop, args=(s,), daemon=True)
    ctrl.rx_thread.start()
    pong = ctrl._handshake_cmd("#PING", wait_s=2.0, expect="#PONG")
    if "#PONG" not in pong:
        raise RuntimeError(f"Unexpected PING response: {pong!r}")


def dispatch_mapping_mode(ctrl, mode: str, auto_save: bool, auto_calibrate: bool) -> dict:
    if mode == "frontier_explore":
        return ctrl._start_frontier_mapping(auto_save, auto_calibrate)
    return ctrl._start_manual_mapping() if mode == "manual" else ctrl._start_stock_mapping()


def send_passive_teardown(ctrl) -> None:
    if ctrl.ext_pwr == 0 and ctrl.vext_v < 5.0:
        ctrl._send_line("Clean Stop")
        time.sleep(0.3)
    ctrl._handshake_cmd("#PASSIVE OFF", wait_s=1.5, expect="#ACK PASSIVE_OFF")


def send_auto_teardown(ctrl) -> None:
    ctrl._send_line("#STOP")
    ctrl._handshake_cmd("SetLDSRotation Off", wait_s=1.5)
    ctrl._handshake_cmd("#AUTO OFF", wait_s=1.5, expect="#ACK AUTO_OFF")
    ctrl._handshake_cmd("TestMode Off", wait_s=1.5)


def send_mapping_teardown(ctrl) -> None:
    if not ctrl.sock:
        return
    if ctrl.passive_mapping:
        send_passive_teardown(ctrl)
    elif ctrl.auto_mode:
        send_auto_teardown(ctrl)
