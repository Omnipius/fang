# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Internal Home Assistant Supervisor REST client over the add-on Docker network."""

import http.client
import json
import os

def _parse_port(raw: str, default: int = 80) -> int:
    try:
        val = int(str(raw or "").strip() or str(default))
        return val if 1 <= val <= 65535 else default
    except (TypeError, ValueError):
        return default


_SUPERVISOR_HOST = os.environ.get("SUPERVISOR_HOST", "supervisor").strip() or "supervisor"
_SUPERVISOR_PORT = _parse_port(os.environ.get("SUPERVISOR_PORT", "80"), 80)


def has_supervisor(token: str = None) -> bool:
    """Return True when a Supervisor API token is available for HAOS calls."""
    tok = os.environ.get("SUPERVISOR_TOKEN", "") if token is None else token
    return bool(str(tok or "").strip())


def _build_headers(token: str, payload) -> tuple:
    headers = {"Authorization": f"Bearer {token}"}
    if payload is None:
        return headers, None
    headers["Content-Type"] = "application/json"
    return headers, json.dumps(payload).encode("utf-8")


def supervisor_request(method: str, path: str, token: str, payload: dict = None, timeout: float = 5.0) -> tuple:
    """Send an authenticated request to the internal Supervisor API and return (status, body)."""
    headers, body = _build_headers(token, payload)
    conn = http.client.HTTPConnection(_SUPERVISOR_HOST, _SUPERVISOR_PORT, timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        if resp.status >= 400:
            raise RuntimeError(f"Supervisor HTTP {resp.status}: {raw[:160]}")
        return resp.status, raw
    finally:
        conn.close()


def supervisor_json(method: str, path: str, token: str, payload: dict = None, timeout: float = 5.0) -> dict:
    """Send an authenticated request to Supervisor and decode its JSON response body."""
    _status, raw = supervisor_request(method, path, token, payload=payload, timeout=timeout)
    return json.loads(raw) if raw else {}
