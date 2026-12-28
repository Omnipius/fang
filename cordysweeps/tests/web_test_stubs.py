# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Shared lightweight HTTP/aiohttp and repository-file test helpers."""

import json
import os
import sys
import types

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(TESTS_DIR, "..", ".."))
APP_DIR = os.path.abspath(os.path.join(TESTS_DIR, "..", "app"))
BRIDGE_PARTS_DIR = os.path.join(REPO_ROOT, "firmware", "esp32_bridge", "parts")
BRIDGE_BUNDLE_PATH = os.path.join(REPO_ROOT, "firmware", "esp32_bridge", "cordysweeps_bridge.h")


def read_repo_text(*parts: str) -> str:
    """Read a UTF-8 file relative to the repository root."""
    with open(os.path.join(REPO_ROOT, *parts), "r", encoding="utf-8") as fp:
        return fp.read()


def read_fw_header(name: str) -> str:
    """Read a firmware bridge header part by filename."""
    return read_repo_text("firmware", "esp32_bridge", "parts", name)


def read_fw_bundle() -> str:
    """Read the bundled single-file firmware bridge header."""
    return read_repo_text("firmware", "esp32_bridge", "cordysweeps_bridge.h")


class FakeWebResp:
    """Minimal aiohttp.web.Response / json_response substitute for offline tests."""

    def __init__(self, body=None, status: int = 200, text: str = None, content_type: str = None, headers=None, **kwargs):
        self.body = body
        self.status = int(status)
        self.text = text
        self.content_type = content_type
        self.headers = dict(headers or {})
        self.extra = kwargs
        if body is not None and text is None:
            self.text = json.dumps(body)


def _json_response(data=None, status: int = 200, headers=None, **kwargs):
    return FakeWebResp(body=data, status=status, content_type="application/json", headers=headers, **kwargs)


def ensure_web_stubs():
    """Install lightweight aiohttp.web stubs when aiohttp is absent in the offline test venv."""
    if "aiohttp" in sys.modules:
        return sys.modules["aiohttp"]
    aio = types.ModuleType("aiohttp")
    web = types.ModuleType("aiohttp.web")
    web.Response = FakeWebResp
    web.json_response = _json_response
    web.HTTPFound = lambda location: FakeWebResp(status=302, headers={"Location": location})
    web.FileResponse = lambda path: FakeWebResp(body={"file": path}, status=200)
    aio.web = web
    sys.modules["aiohttp"] = aio
    sys.modules["aiohttp.web"] = web
    return aio


class FakeReq:
    """Flexible offline aiohttp request supporting JSON, raw bytes, match_info, query, and app."""

    def __init__(self, body=None, match_info=None, query=None, app=None, path: str = "/", raw: bytes = None, raise_json: bool = False, decode_err: Exception = None):
        self._body = body
        self._raw = raw
        self._raise_json = raise_json
        self._decode_err = decode_err
        self.match_info = dict(match_info or {})
        self.query = dict(query or {})
        self.app = {} if app is None else app
        self.path = path

    async def read(self) -> bytes:
        if self._raw is not None:
            return self._raw
        if self._body is None:
            return b""
        if isinstance(self._body, (bytes, bytearray)):
            return bytes(self._body)
        return json.dumps(self._body).encode("utf-8")

    async def json(self):
        if self._raise_json:
            raise ValueError("invalid json")
        if self._decode_err is not None:
            raise self._decode_err
        if self._raw is not None:
            return json.loads(self._raw.decode("utf-8"))
        return self._body


class FakeRouter:
    """Minimal aiohttp router capturing registered (METHOD, PATH) handlers."""

    def __init__(self):
        self.routes = {}

    def add_get(self, path: str, handler):
        self.routes[("GET", path)] = handler

    def add_post(self, path: str, handler):
        self.routes[("POST", path)] = handler

    def add_patch(self, path: str, handler):
        self.routes[("PATCH", path)] = handler

    def add_delete(self, path: str, handler):
        self.routes[("DELETE", path)] = handler

    def add_put(self, path: str, handler):
        self.routes[("PUT", path)] = handler

    def add_static(self, prefix: str, path: str, **_kw):
        self.routes[("STATIC", prefix)] = path


class FakeApp(dict):
    """Minimal aiohttp Application substitute wrapping FakeRouter."""

    def __init__(self):
        super().__init__()
        self.router = FakeRouter()
        self.middlewares = []
