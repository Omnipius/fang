# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Shared mock logger, map, and stub driver fixtures for neato_nav2 tests."""

import threading
import time

import numpy as np

from ros_stubs import install_ros_stubs

install_ros_stubs()
import cordysweeps_driver  # noqa: E402


class FakeClock:
    """Deterministic virtual clock patching time.monotonic and time.sleep for fast offline tests."""

    def __init__(self, start: float = 100.0):
        self.now = float(start)
        self._orig_mono = None
        self._orig_sleep = None

    def monotonic(self) -> float:
        return self.now

    def sleep(self, dt: float):
        if dt and dt > 0.0:
            self.now += float(dt)

    def advance(self, dt: float):
        self.now += float(dt)

    def make_wait(self, ev):
        def _wait(timeout=None):
            if ev.is_set():
                return True
            if timeout is not None and timeout > 0.0:
                self.now += float(timeout)
            return ev.is_set()
        return _wait

    def __enter__(self):
        self._orig_mono = time.monotonic
        self._orig_sleep = time.sleep
        time.monotonic = self.monotonic
        time.sleep = self.sleep
        return self

    def __exit__(self, *_exc):
        time.monotonic = self._orig_mono
        time.sleep = self._orig_sleep


class DummyLogger:
    """In-memory logger capturing (level, message) tuples."""

    def __init__(self):
        self.msgs = []

    def info(self, msg):
        self.msgs.append(("info", msg))

    def warning(self, msg):
        self.msgs.append(("warn", msg))

    def error(self, msg):
        self.msgs.append(("err", msg))


def make_room_map(h=80, w=80, res=0.05, ox=0.0, oy=0.0, obstacles=()):
    """Create a walled room map dict with optional (r0, r1, c0, c1, val) rectangles."""
    arr = np.full((h, w), 254, dtype=np.uint8)
    arr[0:2, :] = 0
    arr[-2:, :] = 0
    arr[:, 0:2] = 0
    arr[:, -2:] = 0
    for r0, r1, c0, c1, val in obstacles:
        arr[r0:r1, c0:c1] = val
    occ = arr < 100
    free = arr >= 230
    dmap = cordysweeps_driver.CordySweepsDriver._compute_dist_map(occ, res)
    return {
        "arr": arr,
        "occ": occ,
        "free": free,
        "dist_map": dmap,
        "res": float(res),
        "ox": float(ox),
        "oy": float(oy),
        "h": h,
        "w": w,
    }


def make_stub_driver(motion_profile="clean"):
    """Construct a bare CordySweepsDriver instance initialized for offline unit tests."""
    drv = cordysweeps_driver.CordySweepsDriver.__new__(cordysweeps_driver.CordySweepsDriver)
    drv.engaged = True
    drv.auto_mode = True
    drv.sock = object()
    drv.mode = "nav"
    drv.busy_maneuver = None
    drv.wheel_drops = False
    drv.motion_profile = motion_profile
    drv.amcl_pose = [0.0, 0.0, 0.0]
    drv.odom_x = 0.0
    drv.odom_y = 0.0
    drv.odom_th = 0.0
    drv.vx = 0.0
    drv.vth = 0.0
    drv.tf_map_odom = [0.0, 0.0, 0.0]
    drv.lds_hz = 5.0
    drv.esp_mode = 1
    drv.last_ranges = [2.0] * 360
    drv.kinematics = {}
    drv.goal_cancel_ev = threading.Event()
    drv.rotate_done_ev = threading.Event()
    drv.move_done_ev = threading.Event()
    drv.stalled_ev = threading.Event()
    drv.bumper_ev = threading.Event()
    drv.snag_ev = threading.Event()
    drv.lds_stalled_ev = threading.Event()
    drv.uart_fault_ev = threading.Event()
    drv.dock_ev = threading.Event()
    drv.reached_ev = threading.Event()
    drv._motion_cond = threading.Condition()
    drv._shutdown_ev = threading.Event()
    drv._handshake_lock = threading.Lock()
    drv._engage_handshake_active = False
    drv.last_bump_event_mask = 0
    drv.last_bump_lead_bit = 0
    drv.last_bump_diff_ms = None
    drv.bumpers = {}
    drv._chamfer_ev = threading.Event()
    drv._chamfer_lock = threading.Lock()
    drv._tf_lock = threading.Lock()
    drv._loc_lock = threading.Lock()
    drv._bumper_lock = threading.Lock()
    drv._env_lock = threading.Lock()
    drv._chamfer_scan = None
    drv._stationary_fix_active = False
    drv._in_corner_maneuver = False
    drv._last_chamfer_run_ts = 0.0
    drv._last_chamfer_odom = None
    drv._last_chamfer_err = 9.9
    drv._last_reseed_ts = 0.0
    drv._last_localized_scan_seq = 0
    drv._high_err_streak = 0
    drv._pending_yaw_sign = 0
    drv._pending_yaw_ts = 0.0
    drv._pending_rec_tf = None
    drv._drift_fix_needed = False
    drv._last_reverse_ts = 0.0
    drv._last_corner_maneuver_end_ts = 0.0
    drv._last_bump_ts = 0.0
    drv._last_live_env_ts = time.monotonic() + 999.0
    drv._load_static_map = lambda: {"ok": True}
    drv._laser_offset = lambda: (-0.0929, -0.0007)
    drv._stationary_pose_fix = lambda *a, **kw: {"ok": True}
    drv.get_logger = DummyLogger
    return drv


def make_behavior_driver():
    """Construct a CordySweepsDriver configured for edge/bumper/replan behavioral tests."""
    d = cordysweeps_driver.CordySweepsDriver.__new__(cordysweeps_driver.CordySweepsDriver)
    d.motion_profile = "edge"
    d.amcl_pose = [0.50, 0.50, 0.0]
    d.odom_x = 0.0
    d.odom_y = 0.0
    d.odom_th = 0.0
    d.tf_map_odom = [0.0, 0.0, 0.0]
    d._bumper_lock = threading.Lock()
    d._tf_lock = threading.Lock()
    d._loc_lock = threading.Lock()
    d._chamfer_lock = threading.Lock()
    d._env_lock = threading.Lock()
    d._handshake_lock = threading.Lock()
    d._motion_cond = None
    d._shutdown_ev = threading.Event()
    d._last_scan_ts = time.monotonic()
    d._last_scan_odom = None
    d.last_ranges = [2.0] * 360
    d.latest_scan_xy = []
    d.active_nav_path = []
    d.kinematics = {"turret_to_front_m": 0.2454, "laser_x_offset": -0.0929, "laser_y_offset": -0.0007}
    for name in ("rotate_done_ev", "move_done_ev", "stalled_ev", "obstacle_ev", "bumper_ev", "snag_ev", "uart_fault_ev", "reached_ev", "goal_cancel_ev"):
        setattr(d, name, threading.Event())
    d.engaged = True
    d.auto_mode = True
    d.sock = object()
    d.wheel_drops = False
    d.mode = "nav"
    d.esp_mode = 1
    d._last_telem_ts = time.monotonic()
    d._last_rear_collision_ts = 0.0
    d._high_err_streak = 0
    d._drift_fix_needed = False
    d._bumper_hits = []
    d._recent_tap_log = []
    d._confirmed_obstacles = []
    d._edge_hold_next_m = 0.0
    d.last_error = ""
    d._sent_lines = []
    d._logger = DummyLogger()
    d.get_logger = lambda: d._logger

    def _send_line(s):
        d._sent_lines.append(s)
        if s.startswith("#ROTATE_REL"):
            d.rotate_done_ev.set()
        elif s.startswith("#MOVE"):
            d.move_done_ev.set()
        return True

    d._send_line = _send_line
    d._wait_fresh_scan = lambda timeout=2.5: True
    d._load_static_map = lambda: None
    d._is_world_keepout = lambda x, y: False
    d._record_bumper_obstacle = lambda m, confirmed=False: None
    d._clear_costmaps = lambda keep_bumpers=False: None
    d._auto_relocalize_if_drifted = lambda force_global=False, **kw: None
    d._escape_open_space = lambda prefer_back=True: None
    d._build_stripe_line_path = lambda *a, **k: [(0.5, 0.5), (1.0, 0.5)]
    d._plan_with_recovery = lambda *a, **k: [(0.5, 0.5), (1.0, 0.5)]
    return d
