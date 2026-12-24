# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure helpers for Nav2Manager HTTP, startup, and dock reconnect logic."""

import json


def encode_json_req(body):
    if body is None:
        return None, {"Connection": "keep-alive"}
    return json.dumps(body).encode("utf-8"), {"Content-Type": "application/json", "Connection": "keep-alive"}


def nav2_startup_error_msg(timeout_s: float, reason: str) -> str:
    if reason == "timeout":
        return f"Nav2 stack timed out becoming active ({timeout_s:.0f}s)"
    return "Nav2 stack exited during startup"


def is_dock_retry_stop(dr: dict, cancelled: bool, attempt: int, max_retries: int, is_disc_fn) -> bool:
    if dr.get("success") or cancelled or attempt >= max_retries:
        return True
    return not is_disc_fn(dr)


def do_http_once(conn, method: str, path: str, data, headers: dict) -> dict:
    conn.request(method, path, body=data, headers=headers)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8")
    if resp.status >= 400:
        raise RuntimeError(f"HTTP {resp.status}: {raw[:160]}")
    return json.loads(raw)


def stop_if_mapping(mgr) -> None:
    running = mgr.is_running()
    with mgr._state_lock:
        was_mapping = running and mgr.stack_mode == "mapping"
    if was_mapping:
        mgr.stop_stack()


def mark_nav_idle(mgr, now_ts: float) -> None:
    with mgr._state_lock:
        mgr.last_activity_ts = now_ts
        if mgr.nav_state == "standby":
            mgr.nav_state = "idle"
