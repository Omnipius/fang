# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Internal localhost HTTP API for communication between web_status and CordySweepsDriver."""

import json
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from std_srvs.srv import Trigger


def _cancel_nav_resp(node) -> dict:
    from driver.follow_path_helpers import bump_stop_cancel_seq
    bump_stop_cancel_seq(node)
    node.cancel_active_goal()
    return {"success": True, "message": "Cancelled"}


def _state_payload(node) -> dict:
    return {
        "status": node.get_status_dict(), "scan": node.latest_scan_xy,
        "nav_state": node.nav_state, "mode": node.mode,
        "keepout_sync": {"ok": node.keepout_sync_ok, "message": node.keepout_sync_msg},
    }


def _parse_wait_timeout(query: str) -> float:
    qs = urllib.parse.parse_qs(query or "")
    try:
        return max(0.05, min(2.0, float((qs.get("timeout") or ["0.25"])[0])))
    except ValueError:
        return 0.25


def _wait_nav_step(node, cond, deadline: float) -> bool:
    rem = deadline - time.monotonic()
    if rem <= 0.0:
        return False
    cond.wait(timeout=rem)
    return True


def _wait_nav_cond(node, cond, timeout_s: float):
    deadline, ok = time.monotonic() + timeout_s, True
    with cond:
        while ok and node.nav_state == "navigating":
            ok = _wait_nav_step(node, cond, deadline)


def _wait_nav_and_state(node, query: str) -> dict:
    timeout_s = _parse_wait_timeout(query)
    cond = getattr(node, "_motion_cond", None)
    if cond is not None and node.nav_state == "navigating":
        _wait_nav_cond(node, cond, timeout_s)
    return _state_payload(node)


_GET_SIMPLE_PATHS = {
    "/internal/ready": lambda node, _q: ({"ready": True, "nav2_active": node.is_nav2_ready(), "mode": node.mode}, 200, None),
    "/internal/state": lambda node, _q: (_state_payload(node), 200, None),
    "/internal/nav_wait": lambda node, q: (_wait_nav_and_state(node, q), 200, None),
    "/internal/diagnostics/snapshot": lambda node, _q: (node.motion_tracker.get_snapshot(node.get_status_dict(), node.last_ranges), 200, None),
    "/internal/mapping/explore_status": lambda node, _q: (getattr(node, "_frontier_explorer", None).get_status() if getattr(node, "_frontier_explorer", None) is not None else {"state": "idle", "running": False}, 200, None),
    "/internal/calibration/auto_status": lambda node, _q: (getattr(node, "_auto_calibrator", None).get_status() if getattr(node, "_auto_calibrator", None) is not None else {"active": False, "phase": "idle"}, 200, None),
}


def _live_map_png_resp(node):
    png = node.render_live_map_png()
    return ({"error": "No map yet"}, 404, None) if png is None else (None, 200, png)


def _handle_get(node, path: str, query: str = ""):
    if path == "/internal/live_map.png":
        return _live_map_png_resp(node)
    fn = _GET_SIMPLE_PATHS.get(path)
    return fn(node, query) if fn is not None else ({"error": "Not found"}, 404, None)


def _uart_recover_resp(node) -> dict:
    if getattr(getattr(node, "backend", None), "uses_nav2_controller", False):
        return {"success": False, "message": "UART recovery is not supported on ros2_cmd_vel backend"}
    ok = node._recover_uart_link(request_esp=True)
    return {
        "success": bool(ok), "uart_recoveries": node.uart_recoveries,
        "valid_rays": node.valid_rays, "ext_pwr": node.ext_pwr, "fuel_pct": node.fuel_pct,
        "raw_fuel_pct": round(float(getattr(node, "raw_fuel_pct", 0.0)), 1),
        "fuel_valid": bool(getattr(node, "fuel_valid", False)),
        "message": "UART recovery succeeded" if ok else (node.last_error or "UART recovery failed"),
    }


def _segment_end_resp(node) -> dict:
    metrics = node.motion_tracker.finish_segment()
    if metrics:
        node.get_logger().info(node.motion_tracker.format_segment_log(metrics))
    return {"success": True, "motion": metrics}


def _all_finite_3(x: float, y: float, yaw: float) -> bool:
    import math
    return math.isfinite(x) and math.isfinite(y) and math.isfinite(yaw)


def _is_finite_non_origin_pose(x: float, y: float, yaw: float) -> bool:
    return _all_finite_3(x, y, yaw) and (abs(x) >= 1e-4 or abs(y) >= 1e-4 or abs(yaw) >= 1e-4)


def _parse_pose_3(raw):
    try:
        return float(raw[0]), float(raw[1]), float(raw[2])
    except (TypeError, ValueError):
        return None


def _valid_raw_pose(raw) -> bool:
    return isinstance(raw, (list, tuple)) and len(raw) >= 3


def _extract_seed_pose(body: dict):
    raw = body.get("last_known_amcl") if isinstance(body, dict) else None
    parsed = _parse_pose_3(raw) if _valid_raw_pose(raw) else None
    return list(parsed) if (parsed is not None and _is_finite_non_origin_pose(*parsed)) else None


def _seed_node_last_known_amcl(node, body: dict) -> None:
    if getattr(node, "engaged", False):
        return
    pose = _extract_seed_pose(body)
    if pose is not None:
        node.last_known_amcl = pose


def _handle_post(node, path: str, body: dict):
    trig_map = {
        "/internal/engage": node.srv_engage, "/internal/disengage": node.srv_disengage,
        "/internal/undock": node.srv_undock, "/internal/dock": node.srv_dock,
        "/internal/stop": node.srv_stop, "/internal/vacuum_on": node.srv_vacuum_on,
        "/internal/vacuum_off": node.srv_vacuum_off, "/internal/brush_on": node.srv_brush_on,
        "/internal/brush_off": node.srv_brush_off,
        "/internal/side_brush_on": node.srv_side_brush_on,
        "/internal/side_brush_off": node.srv_side_brush_off,
    }
    if path in trig_map:
        if path == "/internal/engage":
            _seed_node_last_known_amcl(node, body)
        res = trig_map[path](Trigger.Request(), Trigger.Response())
        return {"success": bool(res.success), "message": res.message}, 200
    routes = {
        "/internal/navigate": lambda: node.start_goal(
            float(body["x"]), float(body["y"]), float(body.get("yaw", 0.0)),
            bool(body.get("has_yaw", "yaw" in body)), body.get("id"),
            line_start=body.get("line_start"), via_points=body.get("via_points"),
            mid_goal=bool(body.get("mid_goal", False)),
        ),
        "/internal/cancel_nav": lambda: _cancel_nav_resp(node),
        "/internal/initialpose": lambda: node.publish_initial_pose(float(body.get("x", 0.0)), float(body.get("y", 0.0)), float(body.get("yaw", 0.0))),
        "/internal/relocalize": lambda: node._auto_relocalize_if_drifted(force_global=bool(body.get("force_global", False))),
        "/internal/uart_recover": lambda: _uart_recover_resp(node),
        "/internal/reload_keepout": lambda: node.reload_keepout_mask(body.get("yaml_path")),
        "/internal/profile": lambda: node.set_motion_profile(body.get("profile", "transit")),
        "/internal/corner_creep": lambda: node.execute_corner_creep(target_gap_m=float(body.get("target_gap_m", 0.012)), max_creep_m=float(body.get("max_creep_m", 0.095))),
        "/internal/move": lambda: node.execute_move_primitive(float(body.get("dist_m", 0.0)), float(body.get("speed_mps", 0.06)), stop_on_ir_falloff=bool(body.get("stop_on_ir_falloff", False)), stop_on_obstacle=bool(body.get("stop_on_obstacle", False))),
        "/internal/rotate": lambda: node.execute_rotate_primitive(float(body.get("yaw", 0.0)), wait_scan=bool(body.get("wait_scan", True))),
        "/internal/diagnostics/segment_start": lambda: (node.motion_tracker.start_segment(str(body.get("kind", "stripes")), str(body.get("label", ""))), {"success": True})[1],
        "/internal/diagnostics/segment_end": lambda: _segment_end_resp(node),
        "/internal/mapping/start": lambda: node.start_mapping(
            str(body.get("mode", "stock_clean")), bool(body.get("dry_run", False)),
            auto_save=bool(body.get("auto_save", True)), auto_calibrate=bool(body.get("auto_calibrate", False)),
        ),
        "/internal/calibration/auto_start": lambda: node.start_auto_calibration(),
        "/internal/calibration/auto_stop": lambda: node.stop_auto_calibration(),
        "/internal/mapping/checkpoint": lambda: node.checkpoint_mapping(str(body.get("tag", ""))),
        "/internal/mapping/save": lambda: node.save_mapping(),
        "/internal/mapping/stop": lambda: node.stop_mapping(),
        "/internal/live_env/reset": lambda: node._reset_live_env(),
        "/internal/live_env/commit_furniture": lambda: node.commit_furniture_updates(),
        "/internal/suction_preset": lambda: node.set_suction_preset(body.get("preset", "normal")),
        "/internal/clear_error": lambda: node.clear_robot_error(),
    }
    fn = routes.get(path)
    return (fn(), 200) if fn is not None else ({"error": "Not found"}, 404)


class _BaseInternalHandler(BaseHTTPRequestHandler):
    node = None

    def log_message(self, format, *args):
        return

    def _send_json(self, obj: dict, status: int = 200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_png(self, png: bytes):
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(png)))
        self.end_headers()
        self.wfile.write(png)

    def _read_json(self) -> dict:
        try:
            n = int(self.headers.get("Content-Length", "0") or "0")
        except ValueError:
            n = 0
        raw = self.rfile.read(n).decode("utf-8", errors="replace") if n > 0 else ""
        return json.loads(raw) if raw.strip() else {}

    def _dispatch_get(self):
        parts = self.path.split("?", 1)
        obj, status, png = _handle_get(self.node, parts[0], parts[1] if len(parts) > 1 else "")
        if png is not None:
            self._send_png(png)
        else:
            self._send_json(obj, status=status)

    def do_GET(self):
        try:
            self._dispatch_get()
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    def _dispatch_post(self, path: str, body: dict):
        try:
            obj, status = _handle_post(self.node, path, body)
            self._send_json(obj, status=status)
        except KeyError as exc:
            self._send_json({"error": f"Missing field: {exc}"}, status=400)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    def do_POST(self):
        try:
            path, body = self.path.split("?", 1)[0], self._read_json()
        except (json.JSONDecodeError, ValueError) as exc:
            self._send_json({"error": f"Bad JSON: {exc}"}, status=400)
            return
        self._dispatch_post(path, body)


def _make_handler_cls(node):
    return type("Handler", (_BaseInternalHandler,), {"node": node})


class _ReusableHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class InternalHttpMixin:
    def start_internal_http(self, port: int = 8098):
        srv = _ReusableHTTPServer(("127.0.0.1", port), _make_handler_cls(self))
        self._internal_http = srv
        threading.Thread(target=srv.serve_forever, daemon=True).start()
