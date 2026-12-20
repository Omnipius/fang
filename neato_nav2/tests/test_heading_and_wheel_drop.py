"""Behavior tests for every-scan LiDAR heading relock and wheel-drop snag guards."""

import hashlib
import math
import os
import sys
import threading
import time
import unittest

import numpy as np

TESTS_DIR = os.path.abspath(os.path.dirname(__file__))
APP_DIR = os.path.abspath(os.path.join(TESTS_DIR, "..", "app"))
for _p in (TESTS_DIR, APP_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if "action_msgs" not in sys.modules:
    import test_edge_and_ui_behaviors as _stubs  # noqa: F401

import neato_driver  # noqa: E402

REPO_HEADER = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "config", "comp", "nav2_tcp_bridge.h")
)
HA_HEADER = r"\\homeassistant.local\config\esphome\nav2_tcp_bridge.h"


def _make_stub_driver():
    drv = neato_driver.NeatoDriver.__new__(neato_driver.NeatoDriver)
    drv.engaged = True
    drv.auto_mode = True
    drv.sock = object()
    drv.mode = "nav"
    drv.busy_maneuver = None
    drv.wheel_drops = False
    drv.lds_stalled_ev = threading.Event()
    drv._stationary_fix_active = False
    drv._in_corner_maneuver = False
    drv.esp_mode = 1
    drv._chamfer_ev = threading.Event()
    drv._chamfer_lock = threading.Lock()
    drv._tf_lock = threading.Lock()
    drv._loc_lock = threading.Lock()
    drv._chamfer_scan = None
    drv.tf_map_odom = [0.0, 0.0, 0.0]
    drv.amcl_pose = [0.0, 0.0, 0.0]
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
    drv.lds_hz = 5.0
    drv.motion_profile = "clean"
    drv.vx = 0.08
    drv.vth = 0.0
    drv.goal_cancel_ev = threading.Event()
    drv.rotate_done_ev = threading.Event()
    drv.move_done_ev = threading.Event()
    drv.stalled_ev = threading.Event()
    drv.bumper_ev = threading.Event()
    drv.snag_ev = threading.Event()
    drv.last_ranges = [2.0] * 360
    drv.kinematics = {}
    drv._load_static_map = lambda: {"ok": True}
    drv._laser_offset = lambda: (-0.0929, -0.0007)
    drv._stationary_pose_fix = lambda *a, **kw: {"ok": True}
    drv.get_logger = lambda: type(
        "_L", (), {"info": lambda *a: None, "warning": lambda *a: None}
    )()
    return drv


class HeadingAndWheelDropTests(unittest.TestCase):
    def test_clean_mode_relocks_heading_on_every_5hz_scan(self):
        drv = _make_stub_driver()
        drv.motion_profile = "clean"
        drv.vth = 0.12
        fixes = []
        drv._set_map_pose = lambda nx, ny, nyaw, **kw: fixes.append(math.degrees(nyaw))
        drv._chamfer_track_step = lambda *a, **kw: {
            "ok": True,
            "accept": True,
            "tier": 1,
            "cur_err": 0.090,
            "best_err": 0.032,
            "best_inlier": 0.65,
            "best_x": 0.02,
            "best_y": 0.0,
            "best_yaw": math.radians(-12.0),
            "dpos": 0.02,
            "dyaw_deg": -12.0,
        }
        worker = threading.Thread(target=drv._chamfer_guard_loop, daemon=True)
        worker.start()

        for seq in (1, 2, 3):
            with drv._chamfer_lock:
                drv._chamfer_scan = ([1.0] * 360, 0.0, 0.0, 0.0, 0.12, 300, seq)
            drv._chamfer_ev.set()
            time.sleep(0.08)

        drv.engaged = False
        drv._chamfer_ev.set()
        worker.join(timeout=1.0)

        self.assertEqual(len(fixes), 3)
        self.assertLessEqual(fixes[0], -7.9)
        self.assertGreaterEqual(fixes[0], -8.1)

    def test_rotate_primitive_stops_without_turn_trim_on_snag(self):
        drv = _make_stub_driver()
        sent = []
        drv._send_line = lambda line: sent.append(line)
        drv._send_move_m = lambda d, s: sent.append(f"MOVE {d:.3f}")
        drv._wait_motion_ev = lambda ev, t=5.0, stop_on_bumper=False: "snag"

        res = drv.execute_rotate_primitive(math.radians(-51.3), wait_scan=True)

        self.assertFalse(res["success"])
        self.assertEqual(res["status"], "snag")
        self.assertEqual(sum(1 for cmd in sent if cmd.startswith("#ROTATE ")), 1)

    def test_esp32_header_synced_with_heading_lock_and_transient_drop_guard(self):
        self.assertTrue(os.path.exists(REPO_HEADER))
        with open(REPO_HEADER, "rb") as rf:
            repo_bytes = rf.read()
        repo_text = repo_bytes.decode("utf-8")
        self.assertIn("estimate_lds_wall_axis_rad", repo_text)
        self.assertIn("update_lds_heading_lock", repo_text)
        self.assertIn("wheel_drop_settle_tries", repo_text)
        self.assertIn(">= 1500", repo_text)
        self.assertIn("rot_backed_m < 0.065f", repo_text)

        if os.path.exists(HA_HEADER):
            with open(HA_HEADER, "rb") as hf:
                ha_bytes = hf.read()
            self.assertEqual(
                hashlib.sha256(repo_bytes).hexdigest(),
                hashlib.sha256(ha_bytes).hexdigest(),
            )

    def test_edge_rejoin_never_shifts_endpoint_off_planned_wall(self):
        drv = _make_stub_driver()
        drv.motion_profile = "edge"
        drv._last_scan_ts = 0.0
        drv._bumper_lock = threading.Lock()
        drv._bumper_hits = []
        drv._confirmed_obstacles = []
        drv._is_world_keepout = lambda x, y: False
        smap = {
            "h": 40,
            "w": 40,
            "res": 0.05,
            "ox": 0.0,
            "oy": 13.5,
            "free": np.ones((40, 40), dtype=bool),
            "dist_map": np.full((40, 40), 0.50, dtype=np.float32),
        }
        drv._load_static_map = lambda: smap
        drv._get_live_plan_map = lambda s=None: smap
        drv._path_blocked_by_scan = lambda pts, lookahead_m=1.25: (False, 0.0, 0)

        drv.amcl_pose = [0.513, 14.80, -math.pi / 2.0]  # rem_s=0.80, cte=0.35
        pts = drv._build_stripe_line_path((0.163, 15.0), (0.163, 14.0))
        self.assertTrue(pts)
        self.assertAlmostEqual(pts[-1][0], 0.163, places=3)
        self.assertAlmostEqual(pts[-1][1], 14.0, places=3)

        drv.amcl_pose = [0.543, 14.30, -math.pi / 2.0]  # rem_s=0.30, cte=0.38
        short_pts = drv._build_stripe_line_path((0.163, 15.0), (0.163, 14.0))
        self.assertEqual(short_pts, [])

    def test_rotate_primitive_stops_without_turn_trim_on_stalled(self):
        drv = _make_stub_driver()
        sent = []
        pose_fixes = []
        drv._send_line = lambda line: sent.append(line)
        drv._send_move_m = lambda d, s: sent.append(f"MOVE {d:.3f}")
        drv._wait_motion_ev = lambda ev, t=5.0, stop_on_bumper=False: "stalled"
        drv._stationary_pose_fix = lambda label="", **kw: pose_fixes.append(label) or {"ok": True}

        res = drv.execute_rotate_primitive(math.radians(90.0), wait_scan=True)

        self.assertFalse(res["success"])
        self.assertEqual(res["status"], "stalled")
        self.assertLessEqual(sum(1 for cmd in sent if cmd.startswith("#ROTATE ")), 2)
        self.assertNotIn("post_turn", pose_fixes)

    def test_chamfer_guard_rejects_large_moving_tier2_yaw_jump(self):
        drv = _make_stub_driver()
        drv.motion_profile = "edge"
        fixes = []
        drv._set_map_pose = lambda nx, ny, nyaw, **kw: fixes.append((nx, ny, nyaw))
        drv._chamfer_track_step = lambda *a, **kw: {
            "ok": True,
            "accept": True,
            "tier": 2,
            "cur_err": 0.31,
            "best_err": 0.10,
            "best_inlier": 0.50,
            "best_x": 2.34,
            "best_y": 19.35,
            "best_yaw": math.radians(-55.0),
            "dpos": 0.18,
            "dyaw_deg": -55.0,
        }
        worker = threading.Thread(target=drv._chamfer_guard_loop, daemon=True)
        worker.start()

        for seq in (1, 2):
            with drv._chamfer_lock:
                drv._chamfer_scan = ([1.0] * 360, 0.0, 0.0, 0.0, 0.0, 300, seq)
            drv._chamfer_ev.set()
            time.sleep(0.08)

        drv.engaged = False
        drv._chamfer_ev.set()
        worker.join(timeout=1.0)

        self.assertEqual(fixes, [])

    def test_chamfer_guard_rejects_moving_tier2_ottoman_teleport_in_edge_mode(self):
        drv = _make_stub_driver()
        drv.engaged = True
        drv.motion_profile = "edge"
        drv.vx = 0.08
        drv.vth = 0.0
        fixes = []
        drv._set_map_pose = lambda *a, **kw: fixes.append((a, kw))
        drv._chamfer_track_step = lambda *a, **kw: {
            "ok": True,
            "accept": True,
            "tier": 2,
            "cur_err": 0.257,
            "best_err": 0.102,
            "best_inlier": 0.52,
            "best_x": 2.42,
            "best_y": 16.09,
            "best_yaw": math.radians(-80.0),
            "dpos": 1.15,
            "dyaw_deg": 14.0,
        }
        drv.amcl_pose = [3.44, 16.62, math.radians(-94.0)]
        worker = threading.Thread(target=drv._chamfer_guard_loop, daemon=True)
        worker.start()

        for seq in (1, 2):
            with drv._chamfer_lock:
                drv._chamfer_scan = ([1.0] * 360, 0.0, 0.0, 0.0, 0.0, 300, seq)
            drv._chamfer_ev.set()
            time.sleep(0.08)

        drv.engaged = False
        drv._chamfer_ev.set()
        worker.join(timeout=1.0)

        self.assertEqual(fixes, [])

    def test_dock_servo_backs_straight_in_without_micro_sidesteps(self):
        drv = _make_stub_driver()
        drv.dock_wall_target = 0.282
        drv.dock_wall_yaw_ref = -0.117
        drv.dock_staging_yaw = 0.0
        drv.amcl_pose = [0.231, -0.035, -0.10]
        drv.odom_x = 0.0
        drv.odom_y = 0.0
        drv.odom_th = 0.0
        drv.ext_pwr = 0
        drv.vext_v = 0.0
        drv.dock_ev = threading.Event()
        drv.dock_result = None
        drv._wait_fresh_scan = lambda timeout=5.0: [1.0] * 360
        drv._measure_dock_walls = lambda r: {
            "d_wall": 0.335,
            "wall_yaw": -0.160,
            "d_back": 0.398,
            "d_dock": 0.395,
            "d_rear": 0.443,
            "dock_notch": True,
            "notch_deg": 189.0,
            "notch_y_err": -0.003,
            "dist_to_contacts": 0.327,
            "fit_ok": True,
            "right_n": 83,
            "back_n": 20,
        }
        sent = []

        def _send_ok(line):
            sent.append(line)
            if line.startswith("#DOCK_BACK"):
                drv.dock_result = "DOCKED"
                drv.ext_pwr = 1
                drv.vext_v = 16.0
                drv.dock_ev.set()
            return True

        drv._send_line = _send_ok
        ok, attempts = drv._lidar_dock_servo()
        self.assertTrue(ok)
        self.assertEqual(attempts, 1)
        self.assertEqual(len(sent), 1)
        self.assertTrue(sent[0].startswith("#DOCK_BACK "))

        # Half-open TCP fast-fail: #DOCK_BACK times out with zero odom movement
        drv2 = _make_stub_driver()
        drv2.dock_wall_target = 0.282
        drv2.dock_wall_yaw_ref = -0.117
        drv2.dock_staging_yaw = 0.0
        drv2.amcl_pose = [0.231, -0.035, -0.10]
        drv2.odom_x = 0.0
        drv2.odom_y = 0.0
        drv2.odom_th = 0.0
        drv2.ext_pwr = 0
        drv2.vext_v = 0.0
        drv2.dock_ev = threading.Event()
        drv2.dock_ev.wait = lambda timeout=35.0: False
        drv2.dock_result = None
        drv2._wait_fresh_scan = lambda timeout=5.0: [1.0] * 360
        drv2._measure_dock_walls = drv._measure_dock_walls
        sent2 = []
        drv2._send_line = lambda line: (sent2.append(line), True)[1]
        ok2, attempts2 = drv2._lidar_dock_servo()
        self.assertFalse(ok2)
        self.assertEqual(attempts2, 1)
        self.assertEqual(len(sent2), 1)
        self.assertTrue(sent2[0].startswith("#DOCK_BACK "))


if __name__ == "__main__":
    unittest.main()
