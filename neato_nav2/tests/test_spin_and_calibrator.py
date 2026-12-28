# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for spin_solver, kinematics_calibrator, and kinematics_calibrator_helpers."""

import json
import math
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ros_stubs import install_ros_stubs

install_ros_stubs()
import kinematics_calibrator as kc  # noqa: E402
import kinematics_calibrator_helpers as kch  # noqa: E402
import spin_solver as ss  # noqa: E402


def _axis_box_t(d: float, t0: float, half_mm: float) -> float:
    if abs(d) <= 1e-5:
        return math.inf
    return ((half_mm if d > 0 else -half_mm) - t0) / d


def _ray_box_t(dx: float, dy: float, tx: float, ty: float, w_mm: float, h_mm: float) -> float:
    return min(_axis_box_t(dx, tx, w_mm), _axis_box_t(dy, ty, h_mm))


def _rect_ray_pt(deg: int, rth: float, tx: float, ty: float, w_mm: float, h_mm: float):
    a = rth + math.radians(deg)
    r = _ray_box_t(math.cos(a), math.sin(a), tx, ty, w_mm, h_mm)
    return [deg, r, 100] if 140.0 <= r <= 5000.0 else None


def _rect_scan_pts(rx: float, ry: float, rth: float, w_mm: float = 1600.0, h_mm: float = 1300.0, lx_mm: float = -90.0, ly_mm: float = 0.0, step: int = 4) -> list:
    tx = rx + math.cos(rth) * lx_mm - math.sin(rth) * ly_mm
    ty = ry + math.sin(rth) * lx_mm + math.cos(rth) * ly_mm
    raw = [_rect_ray_pt(deg, rth, tx, ty, w_mm, h_mm) for deg in range(0, 360, step)]
    return [p for p in raw if p is not None]


def _make_spin_steps(n: int = 13, wb_mm: float = 255.0, lx_mm: float = -90.0, ly_mm: float = 0.0, cw: bool = False) -> list:
    steps = []
    sign = -1.0 if cw else 1.0
    for k in range(n):
        th = sign * math.radians(30.0 * k)
        arc = 0.5 * wb_mm * th
        steps.append({
            "step": k,
            "left_mm": int(round(-arc)),
            "right_mm": int(round(arc)),
            "scan": _rect_scan_pts(0.0, 0.0, th, lx_mm=lx_mm, ly_mm=ly_mm, step=2),
        })
    return steps


class SpinSolverTests(unittest.TestCase):
    def test_scan_to_xy_rot2d_and_icp_point_to_point_and_plane(self):
        self.assertEqual(ss._scan_to_xy([]).shape, (0, 2))
        xy = ss._scan_to_xy([[90, 1000, 10]], flip_y=True)
        self.assertAlmostEqual(xy[0, 0], 0.0, places=4)
        self.assertAlmostEqual(xy[0, 1], -1000.0, places=4)
        src = _rect_scan_pts(0.0, 0.0, 0.0, lx_mm=0.0, step=4)
        dst = _rect_scan_pts(0.0, 0.0, math.radians(-15.0), lx_mm=0.0, step=4)
        p_src, p_dst = ss._scan_to_xy(src), ss._scan_to_xy(dst)
        th, _t, rms, inl = ss._icp_2d(p_src, p_dst, init_theta=math.radians(10.0))
        self.assertAlmostEqual(th, math.radians(15.0), delta=0.06)
        self.assertLess(rms, 30.0)
        self.assertGreater(inl, 20)
        norms, valids = ss._estimate_normals_per_scan([p_dst])
        self.assertGreater(int(np.sum(valids[0])), 15)
        th2, _t2, rms2, _inl2 = ss._icp_point_to_line_2d(p_src, p_dst, norms[0], valids[0], init_theta=th, init_t=np.zeros(2))
        self.assertAlmostEqual(th2, math.radians(15.0), delta=0.05)
        self.assertLess(rms2, 35.0)
        # Degenerate reflection branch in _best_fit_transform_2d
        R_ref, _ = ss._best_fit_transform_2d(np.array([[0, 0], [1, 0], [0, 1]], dtype=float), np.array([[0, 0], [1, 0], [0, -1]], dtype=float))
        self.assertGreater(float(np.linalg.det(R_ref)), 0.0)

    def test_analyze_right_front_and_rear_walls(self):
        scan_r = [[d, 170.0 / max(0.2, -math.sin(math.radians(d))), 50] for d in range(250, 290, 2)]
        rw = ss.analyze_right_wall([None, 10.0, 50.0, 52.0, 54.0, 250.0], scan_pts=scan_r)
        self.assertAlmostEqual(rw["wall_sensor_zero_mm"], 52.0, places=1)
        self.assertIn("d_half_w_est_m", rw)
        with self.assertRaises(ValueError):
            ss.analyze_right_wall([None, 5.0, 300.0])

        scan_f = [[d % 360, 245.0 / math.cos(math.radians(d)), 50] for d in range(-18, 19, 2)]
        fw = ss.analyze_front_wall(scan_f, sensors={"LFRONTBIT": 1, "RFRONTBIT": 0})
        self.assertAlmostEqual(fw["turret_to_front_mm"], 245.0, delta=1.0)
        self.assertTrue(fw["lfront_hit"])
        self.assertFalse(fw["rfront_hit"])
        with self.assertRaises(ValueError):
            ss.analyze_front_wall([[0, 245.0, 50]])

        scan_b = [[d, 160.0 / max(0.2, -math.cos(math.radians(d))), 50] for d in range(165, 196, 2)]
        bw = ss.analyze_rear_wall(scan_b)
        self.assertEqual(bw["method"], "direct")
        self.assertAlmostEqual(bw["turret_to_rear_mm"], 160.0, delta=1.5)
        scan_ob = [[d, 180.0 / max(0.2, -math.cos(math.radians(d))), 50] for d in list(range(120, 160, 4)) + list(range(200, 240, 4))]
        bw_ob = ss.analyze_rear_wall(scan_ob)
        self.assertEqual(bw_ob["method"], "oblique")
        with self.assertRaises(ValueError):
            ss.analyze_rear_wall([[0, 200.0, 50]])

    def test_solve_spin_kinematics_recovers_wheelbase_and_offset(self):
        with self.assertRaises(ValueError):
            ss.solve_spin_kinematics([{"step": 0}] * 5)
        steps = _make_spin_steps(n=13, wb_mm=255.0, lx_mm=-90.0, ly_mm=0.0, cw=False)
        res = ss.solve_spin_kinematics(steps)
        self.assertEqual(res["n_steps"], 13)
        self.assertFalse(res["lds_is_cw"])
        self.assertAlmostEqual(res["wheel_base_m"], 0.255, delta=0.015)
        self.assertAlmostEqual(res["laser_x_offset"], -0.090, delta=0.025)
        self.assertLess(res["rms_residual_mm"], 25.0)


class KinematicsCalibratorTests(unittest.TestCase):
    def test_helpers_coercion_kv_lds_and_persistence(self):
        self.assertIs(kch.coerce_value(1, False), True)
        self.assertIs(kch.coerce_value(0, True), False)
        self.assertIs(kch.coerce_value("", True), False)
        self.assertEqual(kch.coerce_value("1.5", 0.0), 1.5)
        self.assertEqual(kch.coerce_value("bad", 2.0), 2.0)
        self.assertEqual(kc._parse_kv("A,123\nB,456\nno_comma\n"), {"A": "123", "B": "456"})
        pts = kc._parse_lds("0,500,90,0\n1,0,0,1\n2,bad,0,0\nshort\n")
        self.assertEqual(pts, [[0, 500, 90]])
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "kin.json")
            mp = os.path.join(td, "mirror", "kin.json")
            os.makedirs(os.path.dirname(mp), exist_ok=True)
            saved = kc.save_kinematics({"wheel_base_m": 0.26, "lds_is_cw": True}, path=p, mirror_path=mp)
            self.assertEqual(saved["wheel_base_m"], 0.26)
            self.assertTrue(os.path.exists(mp))
            loaded = kc.load_kinematics(path=p)
            self.assertEqual(loaded["lds_is_cw"], True)
            reset = kc.reset_kinematics(path=p, mirror_path=mp)
            self.assertEqual(reset["wheel_base_m"], kc.DEFAULT_KINEMATICS["wheel_base_m"])
            self.assertIn("#GEOM ", kc.format_geom_command(reset))
            self.assertIn("DEFAULT_WHEEL_BASE_M", kc.format_cpp_snippet(reset))
            self.assertIsNone(kch.try_load_json_file(os.path.join(td, "missing.json")))
            self.assertEqual(kc._normalize_kinematics(None)["wheel_base_m"], kc.DEFAULT_KINEMATICS["wheel_base_m"])

    @staticmethod
    def _lds_lines(angles, fn) -> str:
        return "\n".join(f"{d % 360},{int(fn(d))},50,0" for d in angles)

    @staticmethod
    def _fake_lds_payload(scan_mode: str) -> str:
        if scan_mode == "rear":
            return KinematicsCalibratorTests._lds_lines(range(165, 196, 2), lambda d: 160 / max(0.2, -math.cos(math.radians(d))))
        if scan_mode == "right":
            return KinematicsCalibratorTests._lds_lines(range(250, 290, 2), lambda d: 170 / max(0.2, -math.sin(math.radians(d))))
        return KinematicsCalibratorTests._lds_lines(range(-18, 19, 2), lambda d: 245 / math.cos(math.radians(d)))

    def _fake_cal_send(self, cmd: str, scan_mode: str = "front") -> str:
        replies = {
            "GetDigitalSensors": "LFRONTBIT,1\nRFRONTBIT,0\n",
            "GetAnalogSensors": "WallSensorInMM,52\n",
            "GetMotors": "LeftWheel_PositionInMM,0\nRightWheel_PositionInMM,0\n",
        }
        if cmd == "GetLDSScan":
            return self._fake_lds_payload(scan_mode)
        return replies.get(cmd, "ok")

    def test_calibrator_captures_walls_preview_apply_and_reset(self):
        logs = []
        logger = type("_L", (), {"info": lambda _s, m: logs.append(m)})()
        cal = kc.KinematicsCalibrator("127.0.0.1", 9999, "switch.bridge", "tok", logger=logger)
        with self.assertRaises(ValueError):
            cal.start_step("bogus")
        with self.assertRaises(ValueError):
            cal.apply_draft()
        with patch.object(cal, "_send_cmd", side_effect=lambda _s, _b, c, timeout=4.0: self._fake_cal_send(c, "right")), \
             patch("kinematics_calibrator.time.sleep", return_value=None):
            rw, msg_r = cal._capture_right_wall(None, bytearray())
            cal.draft["right_wall"] = rw
        self.assertIn("Right wall zero", msg_r)
        with patch.object(cal, "_send_cmd", side_effect=lambda _s, _b, c, timeout=4.0: self._fake_cal_send(c, "front")):
            fw, msg_f = cal._capture_front_wall(None, bytearray())
            cal.draft["front_wall"] = fw
        self.assertIn("front bumper", msg_f)
        with patch.object(cal, "_send_cmd", side_effect=lambda _s, _b, c, timeout=4.0: self._fake_cal_send(c, "rear")):
            bw, msg_b = cal._capture_rear_wall(None, bytearray())
            cal.draft["rear_wall"] = bw
        self.assertIn("rear edge", msg_b)
        orig_load, orig_save, orig_reset = kc.load_kinematics, kc.save_kinematics, kc.reset_kinematics
        with tempfile.TemporaryDirectory() as td:
            kp = os.path.join(td, "kin.json")
            with patch("kinematics_calibrator.load_kinematics", side_effect=lambda _p=None: orig_load(kp)), \
                 patch("kinematics_calibrator.save_kinematics", side_effect=lambda d, **_kw: orig_save(d, path=kp, mirror_path="")), \
                 patch("kinematics_calibrator.reset_kinematics", side_effect=lambda **_kw: orig_reset(path=kp, mirror_path="")):
                st = cal.get_status()
                self.assertIsNotNone(st["preview"])
                saved = cal.apply_draft()
                self.assertEqual(saved["wall_sensor_zero_mm"], 52.0)
                reset = cal.reset_defaults()
                self.assertEqual(reset["wall_sensor_zero_mm"], 0.0)

    def test_calibrator_recv_eom_and_worker_error_path(self):
        class _FakeSock:
            def __init__(self, chunks):
                self.chunks = list(chunks)
                self.closed = False

            def settimeout(self, _t):
                pass

            def sendall(self, _b):
                pass

            def recv(self, _n):
                return self.chunks.pop(0) if self.chunks else b""

            def close(self):
                self.closed = True

        cal = kc.KinematicsCalibrator("127.0.0.1", 9999, "", "")
        sock = _FakeSock([b"hello ", b"world\x1a"])
        buf = bytearray()
        self.assertEqual(cal._send_cmd(sock, buf, "GetVersion"), "hello world")
        self.assertEqual(cal._close_raw_cmds(True, True), ["SetMotor LWheelDist 1 RWheelDist 1 Speed 20", "SetLDSRotation Off", "TestMode Off"])
        cal._close_raw(sock, buf, with_lds=False, with_motors=False)
        self.assertTrue(sock.closed)
        with patch.object(cal, "_connect_raw", side_effect=RuntimeError("no robot")):
            cal._run_worker("front_wall")
        self.assertIn("no robot", cal.error)
        self.assertFalse(cal.active)
        # Spin capture tripped bumper aborts cleanly
        with patch.object(cal, "_send_cmd", return_value="LFRONTBIT,1\n"):
            with self.assertRaises(RuntimeError):
                cal._capture_one_spin_step(None, bytearray(), 0)
        # Helper direct check
        self.assertEqual(kch.read_wall_sensor_sample(type("_C", (), {"_send_cmd": lambda *a: "a", "_parse_kv_fn": lambda _s, _t: {"WallSensorInMM": "60"}})(), None, bytearray()), 60.0)
        self.assertFalse(json.dumps(cal.get_status()) == "")

    def test_auto_calibrator_start_no_deadlock_and_restart_after_cancel(self):
        import threading
        from driver.auto_calibrator import AutoCalibrator
        ac = AutoCalibrator()
        drv = type("_D", (), {
            "ctrl_lock": threading.Lock(), "engaged": True, "wheel_drops": False,
            "busy_maneuver": None, "goal_cancel_ev": threading.Event(),
            "last_ranges": [2.0] * 360, "valid_rays": 360, "nav_state": "ready",
        })()
        started = threading.Event()
        with patch.object(ac, "run_sync", side_effect=lambda *_a, **_k: started.set()), \
             patch("driver.auto_calibrator.driver_ready_for_cal", return_value=(True, "")):
            ac.stop()  # sets _stop_ev from a previous cancelled run
            self.assertTrue(ac.start(drv))
            self.assertTrue(started.wait(timeout=2.0))
        with patch("driver.auto_calibrator.driver_ready_for_cal", return_value=(False, "not ready")):
            ac.active = False
            drv.busy_maneuver = None
            self.assertFalse(ac.start(drv))
            self.assertEqual(ac.phase, "error")
            self.assertEqual(ac.error, "not ready")

    def test_stop_dist_clamp_missing_wheels_and_zero_dtheta_guard(self):
        import spin_solver
        import kinematics_calibrator_helpers as kch
        self.assertEqual(kc.KinematicsCalibrator._resolve_stop_dist(3, -5), 0)
        cal = kc.KinematicsCalibrator("127.0.0.1", 9999, "", "")
        with patch.object(cal, "_send_cmd", side_effect=["", ""]):
            with self.assertRaises(RuntimeError):
                cal._capture_one_spin_step(None, bytearray(), 0)
        with self.assertRaises(ValueError):
            spin_solver._estimate_wheelbase([0.0, 0.0], [0.0, 0.0], [0.0, 0.0])
        nk = kch.sync_derived_turret_dims({"chassis_shape": "round", "d_half_w": 0.21, "chassis_radius_m": 0.16, "d_front_x": 0.21, "d_rear_r": 0.21, "laser_x_offset": 0.0, "laser_y_offset": 0.0}, {"chassis_shape": "round", "d_half_w": 0.21})
        self.assertAlmostEqual(nk["chassis_radius_m"], 0.16)
        self.assertAlmostEqual(nk["d_half_w"], 0.21)
        self.assertEqual(kch._clamp_lds_mm_from_tuning({"lds_min_range_m": float("nan"), "lds_max_range_m": float("nan")}), (140, 5000))


if __name__ == "__main__":
    unittest.main()
