# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Brush-Off zone suppression (vacuum & navigation stay ON) and brush entanglement guard."""

import math
import os
import time

from chassis_geom import brush_geometry


def _ray_crosses_edge(x: float, y: float, xi: float, yi: float, xj: float, yj: float) -> bool:
    if (yi > y) == (yj > y):
        return False
    return x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi


def _count_poly_crossings(x: float, y: float, poly: list) -> int:
    n = len(poly)
    pairs = ((poly[i], poly[(i - 1) % n]) for i in range(n))
    return sum(1 for a, b in pairs if _ray_crosses_edge(x, y, float(a[0]), float(a[1]), float(b[0]), float(b[1])))


def _point_in_poly(x: float, y: float, poly: list) -> bool:
    if not poly or len(poly) < 3:
        return False
    return bool(_count_poly_crossings(x, y, poly) % 2)


def _dist_point_to_seg(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 <= 1e-12:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _poly_edge_near(x: float, y: float, poly: list, pad_m: float) -> bool:
    n = len(poly)
    return any(_dist_point_to_seg(x, y, float(poly[i][0]), float(poly[i][1]), float(poly[(i + 1) % n][0]), float(poly[(i + 1) % n][1])) <= pad_m for i in range(n))


def _point_near_poly(x: float, y: float, poly: list, pad_m: float) -> bool:
    if _point_in_poly(x, y, poly):
        return True
    if pad_m <= 0.0 or not poly or len(poly) < 3:
        return False
    return _poly_edge_near(x, y, poly, pad_m)


def _brush_sample_points(pose, brush_offset_x_m: float = 0.105, brush_half_w: float = 0.13) -> list:
    px, py = float(pose[0]), float(pose[1])
    pth = float(pose[2]) if len(pose) >= 3 else 0.0
    c, s = math.cos(pth), math.sin(pth)
    fx, fy = px + float(brush_offset_x_m) * c, py + float(brush_offset_x_m) * s
    hw = float(brush_half_w)
    return [
        (px, py),
        (fx, fy),
        (fx - hw * s, fy + hw * c),
        (fx + hw * s, fy - hw * c),
    ]


def _valid_poly_pts(poly):
    from zones_meta_helpers import valid_centroid_pt
    if not isinstance(poly, list):
        return None
    pts = list(map(valid_centroid_pt, poly))
    return None if (len(pts) < 3 or None in pts) else pts


def _enabled_poly(z):
    from zones_meta_helpers import zone_is_enabled
    return _valid_poly_pts(z.get("polygon")) if zone_is_enabled(z) else None


def _zone_matches_pts(z: dict, pts: list, pad_m: float) -> bool:
    poly = _enabled_poly(z)
    return bool(poly) and any(_point_near_poly(x, y, poly, pad_m) for x, y in pts)


def brush_in_brush_off_zones(
    pose, zones: list, pad_m: float = 0.08,
    brush_offset_x_m: float = 0.105, brush_half_w: float = 0.13,
) -> bool:
    """True if robot center or front brush bar lies inside or within pad_m of an enabled Brush-Off zone."""
    if not pose or len(pose) < 2 or not zones:
        return False
    pts = _brush_sample_points(pose, brush_offset_x_m=brush_offset_x_m, brush_half_w=brush_half_w)
    return any(_zone_matches_pts(z, pts, pad_m) for z in zones)


def _read_zones_dict(zm) -> list:
    try:
        return list((zm.get_all() or {}).get("brush_off_zones") or [])
    except Exception:
        return []


def _get_brush_off_zones(runner) -> list:
    zm = getattr(getattr(runner, "mgr", None), "zones_mgr", None)
    return _read_zones_dict(zm) if (zm is not None and hasattr(zm, "get_all")) else []


def _brush_call_ok(res) -> bool:
    if res is None:
        return True
    return bool(res.get("success", True)) if isinstance(res, dict) else bool(res)


def _call_brush(runner, path: str) -> bool:
    try:
        return _brush_call_ok(runner.mgr.call_driver("POST", path, timeout=6.0))
    except Exception:
        return False


def _poll_live_state_safe(runner):
    try:
        return runner.mgr.get_live_state(force=True)
    except TypeError:
        return runner.mgr.get_live_state()


def _nav_settled_once(runner) -> bool:
    try:
        return str((_poll_live_state_safe(runner) or {}).get("nav_state") or "") != "navigating"
    except Exception:
        return True


def _wait_nav_settled_step(runner) -> bool:
    if _nav_settled_once(runner):
        return True
    time.sleep(0.10)
    return False


def _wait_nav_settled(runner, max_s: float = 0.6):
    deadline = time.monotonic() + max_s
    settled = False
    while (not settled) and time.monotonic() < deadline:
        settled = _wait_nav_settled_step(runner)


def _profile_stall_rpm():
    from robot_profiles_helpers import has_robots_file
    if not has_robots_file():
        return None
    from robot_profiles import get_active_robot
    val = (get_active_robot().get("tuning") or {}).get("brush_stall_rpm")
    return None if val is None else int(val)


def _resolve_stall_rpm(stall_rpm, fallback: int) -> int:
    if stall_rpm is not None:
        return int(stall_rpm)
    prof = _profile_stall_rpm()
    return prof if prof is not None else int(os.environ.get("NEATO_BRUSH_STALL_RPM", str(fallback)))


def _ext_power_active(s: dict) -> bool:
    return int(s.get("ext_pwr") or 0) != 0 or float(s.get("vext_v") or 0.0) >= 10.0


def _status_allows_brush_rearm(s: dict) -> bool:
    from web.config import status_hazard_active
    if not s or not s.get("engaged"):
        return False
    return not status_hazard_active(s) and not _ext_power_active(s)


def _zone_exit_status_ok(runner, status) -> bool:
    s = status if isinstance(status, dict) else getattr(getattr(runner, "mgr", None), "latest_status", None)
    return _status_allows_brush_rearm(s) if isinstance(s, dict) else True


def _cap_rpm_available(s: dict, cap_key: str) -> bool:
    caps = s.get("bridge_caps")
    if isinstance(caps, dict) and caps.get("proto") == 0:
        return bool(caps.get(cap_key))
    return True


def _has_brush_rpm_telemetry(s: dict) -> bool:
    caps = s.get("bridge_caps")
    if isinstance(caps, dict) and caps.get("proto") == 0:
        return bool(caps.get("brush_rpm")) and bool(caps.get("brush_rpm_live", True))
    return True


def _has_vac_rpm_telemetry(s: dict) -> bool:
    return _cap_rpm_available(s, "vac_rpm")


def _maybe_entanglement_backoff(runner) -> None:
    from web.mission_phase_helpers import uses_nav2_turn_primitives
    if uses_nav2_turn_primitives(runner.mgr):
        return
    try:
        runner.mgr.call_driver("POST", "/internal/move", {"dist_m": -0.12, "speed_mps": 0.06, "stop_on_obstacle": True}, timeout=10.0)
    except Exception:
        pass


class BrushGuard:
    """Per-mission brush-off zone controller and autonomous brush entanglement guard."""

    ENTER_PAD_M = 0.08
    EXIT_PAD_M = 0.10
    SPINUP_GRACE_S = 4.0
    STALL_RPM = 450
    STALL_HOLD_S = 2.0
    COOLDOWN_S = 15.0
    COOLDOWN_DIST_M = 0.45
    LATCH_WINDOW_S = 90.0

    def __init__(self, stall_rpm: int = None, kin: dict = None):
        self.stall_rpm_limit = _resolve_stall_rpm(stall_rpm, self.STALL_RPM)
        if kin is None:
            self.brush_offset_x_m, self.brush_half_w = 0.105, 0.13
        else:
            bx, bw, _bd = brush_geometry(kin)
            self.brush_offset_x_m, self.brush_half_w = bx, round(0.5 * bw, 4)
        self.reset()

    def reset(self):
        self.suppressed_zone = False
        self.suppressed_stall = False
        self.latched_off = False
        self.spinup_until = 0.0
        self.low_rpm_since = 0.0
        self.stall_xy = None
        self.stall_ts = 0.0
        self.recent_stall_ts = []
        self.total_stalls = 0

    def brush_allowed(self, brush_enabled: bool) -> bool:
        return bool(brush_enabled) and not (self.suppressed_zone or self.suppressed_stall or self.latched_off)

    def note_brush_on(self, now: float = None):
        t = time.monotonic() if now is None else float(now)
        self.spinup_until = t + self.SPINUP_GRACE_S
        self.low_rpm_since = 0.0

    def _enter_brush_off_zone(self, runner, brush_enabled: bool):
        if not (getattr(runner, "_motors_desired_on", False) and brush_enabled):
            self.suppressed_zone, self.low_rpm_since = True, 0.0
        elif _call_brush(runner, "/internal/brush_off"):
            self.suppressed_zone, self.low_rpm_since = True, 0.0
            runner.mgr.get_logger().info("[BRUSH_ZONE] Brush OFF (entered Brush-Off zone; vacuum stays ON)")

    def _can_rearm_brush(self, runner, brush_enabled: bool) -> bool:
        return bool(getattr(runner, "_motors_desired_on", False) and brush_enabled) and not (self.suppressed_stall or self.latched_off)

    def _exit_brush_off_zone(self, runner, brush_enabled: bool, status=None):
        if not self._can_rearm_brush(runner, brush_enabled):
            self.suppressed_zone = False
        elif _zone_exit_status_ok(runner, status) and _call_brush(runner, "/internal/brush_on"):
            self.suppressed_zone = False
            self.note_brush_on()
            runner.mgr.get_logger().info("[BRUSH_ZONE] Brush ON (exited Brush-Off zone)")

    def _apply_zone_transition(self, runner, in_zone: bool, brush_enabled: bool, status=None):
        if in_zone and not self.suppressed_zone:
            self._enter_brush_off_zone(runner, brush_enabled)
        elif not in_zone and self.suppressed_zone:
            self._exit_brush_off_zone(runner, brush_enabled, status=status)

    def sync_zone(self, runner, pose, brush_enabled: bool, status: dict = None) -> bool:
        """Toggle brush off inside Brush-Off zones (with hysteresis) while leaving vacuum ON."""
        zones = _get_brush_off_zones(runner)
        pad = self.EXIT_PAD_M if self.suppressed_zone else self.ENTER_PAD_M
        in_zone = (
            brush_in_brush_off_zones(
                pose, zones, pad_m=pad,
                brush_offset_x_m=self.brush_offset_x_m,
                brush_half_w=self.brush_half_w,
            ) if zones else False
        )
        self._apply_zone_transition(runner, in_zone, brush_enabled, status=status)
        return self.suppressed_zone

    def _cooldown_elapsed(self, now: float) -> bool:
        return self.suppressed_stall and not self.latched_off and (now - self.stall_ts) >= self.COOLDOWN_S

    def _stall_cooldown_ready(self, pose, now: float) -> bool:
        if not self._cooldown_elapsed(now):
            return False
        if self.stall_xy is None:
            return True
        if not pose or len(pose) < 2:
            return False
        return math.hypot(float(pose[0]) - self.stall_xy[0], float(pose[1]) - self.stall_xy[1]) >= self.COOLDOWN_DIST_M

    def _rearm_brush_after_stall(self, runner, brush_enabled: bool, now: float) -> bool:
        if self.suppressed_zone or not (getattr(runner, "_motors_desired_on", False) and brush_enabled):
            return True
        if not _call_brush(runner, "/internal/brush_on"):
            return False
        self.note_brush_on(now)
        runner.mgr.get_logger().info("[BRUSH_STALL] Cooldown cleared — re-enabling brush")
        return True

    def _maybe_clear_stall_cooldown(self, runner, s: dict, pose, brush_enabled: bool, now: float):
        if not self._stall_cooldown_ready(pose, now) or not _status_allows_brush_rearm(s):
            return
        if self._rearm_brush_after_stall(runner, brush_enabled, now):
            self.suppressed_stall = False

    def _record_entanglement_state(self, pose, now: float):
        self.total_stalls += 1
        self.recent_stall_ts = [t for t in self.recent_stall_ts if (now - t) <= self.LATCH_WINDOW_S] + [now]
        self.suppressed_stall = True
        self.stall_ts = now
        self.stall_xy = (float(pose[0]), float(pose[1])) if (pose and len(pose) >= 2) else None
        self.low_rpm_since = 0.0

    def _trigger_entanglement(self, runner, pose, b_rpm: int, now: float) -> bool:
        _call_brush(runner, "/internal/brush_off")
        if hasattr(runner.mgr, "cancel_nav"):
            runner.mgr.cancel_nav()
        _wait_nav_settled(runner, max_s=0.6)
        _maybe_entanglement_backoff(runner)
        self._record_entanglement_state(pose, now)
        if len(self.recent_stall_ts) >= 2 or self.total_stalls >= 3:
            self.latched_off = True
            runner.mgr.get_logger().warning(
                f"[BRUSH_STALL] Persistent entanglement (rpm={b_rpm}, count={self.total_stalls}) — brush latched OFF for remainder of clean; vacuum continues"
            )
        else:
            runner.mgr.get_logger().warning(
                f"[BRUSH_STALL] Brush entanglement detected (rpm={b_rpm}) — stopped brush, backed off 12 cm, brush paused for 15s / 0.45m"
            )
        return True

    def _brush_active_and_engaged(self, runner, s: dict, brush_enabled: bool) -> bool:
        return bool(getattr(runner, "_motors_desired_on", False)) and self.brush_allowed(brush_enabled) and bool(s.get("engaged"))

    @staticmethod
    def _sensor_allows_stall_check(s: dict) -> bool:
        from web.config import status_hazard_active
        return not status_hazard_active(s) and s.get("brush_on") is not False and not _ext_power_active(s)

    def _stall_check_eligible(self, runner, s: dict, brush_enabled: bool, now: float) -> bool:
        if not self._brush_active_and_engaged(runner, s, brush_enabled):
            return False
        return self._sensor_allows_stall_check(s) and now >= self.spinup_until

    @staticmethod
    def _motors_both_off(vacuum_enabled: bool, v_rpm: int, b_rpm: int) -> bool:
        return vacuum_enabled and v_rpm < 300 and b_rpm < 100

    @staticmethod
    def _skip_vac_rpm_check(s: dict, vacuum_enabled: bool, b_rpm: int) -> bool:
        return _has_vac_rpm_telemetry(s) and BrushGuard._motors_both_off(vacuum_enabled, int(s.get("vac_rpm") or 0), b_rpm)

    @staticmethod
    def _rpm_indicates_stall(s: dict, vacuum_enabled: bool, stall_rpm: int) -> tuple:
        raw_b = s.get("brush_rpm")
        if raw_b is None or not _has_brush_rpm_telemetry(s):
            return False, 0
        b_rpm = int(raw_b)
        return (False, b_rpm) if BrushGuard._skip_vac_rpm_check(s, vacuum_enabled, b_rpm) else (b_rpm < stall_rpm, b_rpm)

    def _eval_low_rpm_hold(self, runner, pose, b_rpm: int, t: float) -> bool:
        if self.low_rpm_since <= 0.0:
            self.low_rpm_since = t
            return False
        return self._trigger_entanglement(runner, pose, b_rpm, t) if (t - self.low_rpm_since) >= self.STALL_HOLD_S else False

    def check_entanglement(self, runner, s: dict, pose, vacuum_enabled: bool, brush_enabled: bool, now: float = None) -> bool:
        """Detect sustained brush RPM drop while vacuum runs; stop brush, cancel nav, back off 12 cm."""
        t = time.monotonic() if now is None else float(now)
        self._maybe_clear_stall_cooldown(runner, s, pose, brush_enabled, t)
        if not self._stall_check_eligible(runner, s, brush_enabled, t):
            self.low_rpm_since = 0.0
            return False
        low, b_rpm = self._rpm_indicates_stall(s, vacuum_enabled, self.stall_rpm_limit)
        if not low:
            self.low_rpm_since = 0.0
            return False
        return self._eval_low_rpm_hold(runner, pose, b_rpm, t)
