# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Shared mock logger, map, and stub driver fixtures for neato_nav2 tests."""

import threading
import time

import numpy as np

from ros_stubs import install_ros_stubs

install_ros_stubs()
import neato_driver  # noqa: E402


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
    dmap = neato_driver.NeatoDriver._compute_dist_map(occ, res)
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
    """Construct a bare NeatoDriver instance initialized for offline unit tests."""
    drv = neato_driver.NeatoDriver.__new__(neato_driver.NeatoDriver)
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
