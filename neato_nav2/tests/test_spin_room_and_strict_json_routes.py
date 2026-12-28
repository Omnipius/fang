# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for spin-room calibration and strict JSON route parsing."""

import asyncio
import os
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import MagicMock, patch

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import chassis_geom as cg
from driver import auto_calibrator as ac
from driver.auto_calibrator_helpers import back_off_rear_wall, spin_room_min_m
from driver.bumper_context import bumper_kin_params
from driver.bumper_sensors import BumperSensorsMixin
from driver.corner_rotate import CornerRotateMixin
from driver.frontier_explorer import FrontierExplorer
from driver.localization import LocalizationMixin
import kinematics_calibrator as kc
import map_yaml
import spin_solver as ss
from web import mission_runner as mr
from web import nav2_manager as nm
from web import routes_control_helpers as rch
from web import routes_floors as rf
from web import routes_map as rm
from web import routes_zones as rz

class _RawReqStub:
    def __init__(self, raw_bytes: bytes, payload=None, decode_err: Exception = None):
        self._raw = raw_bytes
        self._payload = payload
        self._err = decode_err
        self.app = {}

    async def read(self):
        return self._raw

    async def json(self):
        if self._err is not None:
            raise self._err
        return self._payload

class _BumperStub(BumperSensorsMixin):
    def __init__(self, kin: dict):
        self.kinematics = kin
        self.mode = "nav"
        self.engaged = True
        self.busy_maneuver = None
        self.amcl_pose = [0.0, 0.0, 0.0]
        self._bumper_lock = threading.Lock()
        self._bumper_hits = []

    def _publish_bumper_cloud(self):
        pass

class _CornerStub(CornerRotateMixin):
    def __init__(self, kin: dict):
        self.kinematics = kin
        self.last_ranges = [0.40] * 360
        self.lds_min_range_m = 0.16
        self.lds_max_range_m = 5.0
        self._last_rear_collision_ts = 0.0

class _LocStub(LocalizationMixin):
    def __init__(self, kin: dict):
        self.kinematics = kin
        self.lds_min_range_m = 0.16
        self.lds_max_range_m = 5.0
        self.seen_rear = None

    def _rear_spin_clear(self, lo, hi, t_rear):
        self.seen_rear = t_rear
        return False

    def get_logger(self):
        return MagicMock()

    def _clear_costmaps(self):
        pass

class TestSpinRoomAndStrictJsonRoutesVacuum(unittest.TestCase):
    def test_back_off_rear_wall_requires_travel_plus_margin(self):
        d3 = types.SimpleNamespace(kinematics={"d_front_x": 0.1525, "d_rear_r": 0.1836, "laser_x_offset": -0.0929}, last_ranges=[0.50] * 360)
        calls = []
        d3.execute_move_primitive = lambda *a, **kw: calls.append(a)
        back_off_rear_wall(d3, lambda *_a: 0.305)
        self.assertEqual(calls, [])
        back_off_rear_wall(d3, lambda *_a: 0.47)
        self.assertEqual(len(calls), 1)
        self.assertAlmostEqual(calls[0][0], 0.18)

    def test_spin_room_min_m_covers_d_shape_corner_swing(self):
        wide = {"chassis_shape": "d_shape", "d_front_x": 0.16, "d_half_w": 0.28, "d_rear_r": 0.18, "corner_r": 0.018, "laser_x_offset": -0.10, "laser_y_offset": 0.0}
        r_d3 = spin_room_min_m(types.SimpleNamespace(kinematics={"chassis_shape": "d_shape", "d_front_x": 0.1525, "d_half_w": 0.1680, "d_rear_r": 0.1836, "corner_r": 0.018, "laser_x_offset": -0.0929, "laser_y_offset": -0.0007}))
        r_wide = spin_room_min_m(types.SimpleNamespace(kinematics=wide))
        r_rnd = spin_room_min_m(types.SimpleNamespace(kinematics={"chassis_shape": "round", "chassis_radius_m": 0.20, "laser_x_offset": 0.0, "laser_y_offset": 0.0}))
        self.assertGreater(r_d3, 0.36)
        self.assertGreater(r_wide, 0.46)
        self.assertAlmostEqual(r_rnd, 0.30)

    def test_manual_calibrator_threads_env_min_mm_and_active_guards(self):
        cal = kc.KinematicsCalibrator("127.0.0.1", 9100, "", "")
        cal._send_cmd = lambda _s, _b, cmd: "0,100,50,0\n1,100,50,0\n2,100,50,0\n359,100,50,0\n90,100,50,0\n270,100,50,0\n269,100,50,0\n271,100,50,0\n180,100,50,0\n179,100,50,0\n181,100,50,0\n" if cmd == "GetLDSScan" else "LFRONTBIT,1\n"
        cal._sample_right_wall_once = lambda _s, _b: 40.0
        with patch.dict(os.environ, {"NEATO_LDS_MIN_RANGE_M": "0.08"}):
            with patch("kinematics_calibrator.load_kinematics", return_value={"wall_sensor": "right"}):
                rw, _ = cal._capture_right_wall(None, bytearray())
                self.assertIn("d_half_w_est_m", rw)
                fw, _ = cal._capture_front_wall(None, bytearray())
                self.assertAlmostEqual(fw["turret_to_front_mm"], 100.0, delta=1.0)
                bw, _ = cal._capture_rear_wall(None, bytearray())
                self.assertAlmostEqual(bw["turret_to_rear_mm"], 100.0, delta=1.0)
        cal.active = True
        with self.assertRaises(RuntimeError):
            cal.apply_draft()
        with self.assertRaises(RuntimeError):
            cal.reset_defaults()

    def test_oblique_rear_max_mm_and_mini_round_bounds(self):
        pts_ob = [(150, 660.0, 50), (155, 650.0, 50), (160, 640.0, 50)]
        bw = ss.analyze_rear_wall(pts_ob, min_mm=100.0, max_mm=700.0)
        self.assertEqual(bw["method"], "oblique")
        self.assertGreater(bw["turret_to_rear_mm"], 550.0)
        base = {"chassis_shape": "round", "chassis_radius_m": 0.12, "d_front_x": 0.12, "d_half_w": 0.12, "d_rear_r": 0.12}
        cand = {**base, "d_front_x": 0.09, "d_half_w": 0.09, "d_rear_r": 0.09}
        out = ac.validate_calibrated_kinematics(cand, base)
        self.assertAlmostEqual(out["d_front_x"], 0.09)
        self.assertAlmostEqual(out["d_half_w"], 0.09)
        self.assertAlmostEqual(out["d_rear_r"], 0.09)

    def test_partial_round_dict_helpers(self):
        rnd = {"chassis_shape": "round", "chassis_radius_m": 0.22, "laser_x_offset": 0.0}
        self.assertAlmostEqual(cg.chassis_swing_radius_m(rnd), 0.22)
        bs = _BumperStub(rnd)
        bs._record_rear_obstacle()
        self.assertAlmostEqual(bs._bumper_hits[0][1], -0.22)
        cr = _CornerStub(rnd)
        self.assertAlmostEqual(cr._rear_backup_for_bump(0.20, 0.20), 0.14)
        self.assertTrue(cr._rear_clear_for_turn_back())
        drv = types.SimpleNamespace(kinematics=rnd, last_ranges=[0.30] * 360, lds_min_range_m=0.16, lds_max_range_m=5.0)
        moves = []
        drv.execute_move_primitive = lambda *a, **kw: moves.append(a)
        fe = FrontierExplorer.__new__(FrontierExplorer)
        fe.driver = drv
        fe._safe_backoff()
        self.assertEqual(moves, [])
        loc = _LocStub(rnd)
        self.assertFalse(loc._try_back_for_spin())
        self.assertAlmostEqual(loc.seen_rear, 0.315)
        self.assertEqual(bumper_kin_params(rnd)[:4], (0.22, 0.22, 0.22, 0.22))

class TestSpinRoomAndStrictJsonRoutesHomePortability(unittest.TestCase):
    def test_map_yaml_flow_tags_dups_and_multidoc(self):
        with tempfile.TemporaryDirectory() as td:
            yp = os.path.join(td, "map.yaml")
            pp = os.path.join(td, "map.pgm")
            with open(pp, "wb") as fp:
                fp.write(b"P5\n2 2\n255\n\xfe\xfe\xfe\xfe")
            for txt in (
                '%YAML 1.2\n---\n{image: "floor1.pgm", resolution: 0.02, origin: [-1.0, -2.0, 0.0], negate: 0} # cmt\n',
                "%YAML 1.2\n--- {image: floor1.pgm, resolution: 0.02, origin: [-1.0, -2.0, 0.0]}\n",
            ):
                with open(yp, "w", encoding="utf-8", newline="\n") as fp:
                    fp.write(txt)
                meta = map_yaml.parse_map_yaml(yp)
                self.assertEqual(meta["image"], "floor1.pgm")
                self.assertAlmostEqual(meta["resolution"], 0.02)
                self.assertEqual(meta["origin"], [-1.0, -2.0, 0.0])
                self.assertTrue(map_yaml.normalize_ros_map(pp, yp))
                self.assertEqual(map_yaml.parse_map_yaml(yp)["image"], "map.pgm")
            for txt in (
                "%YAML 1.2\n--- !!map\n  image: upstairs.pgm\n  resolution: 0.03\n  origin: [-8.0, -4.0, 0.0]\n",
                "--- &m\n  image: upstairs.pgm\n  resolution: 0.03\n  origin: [-8.0, -4.0, 0.0]\n",
            ):
                with open(yp, "w", encoding="utf-8", newline="\n") as fp:
                    fp.write(txt)
                m = map_yaml.parse_map_yaml(yp)
                self.assertAlmostEqual(m["resolution"], 0.03)
                idx_img = 2 if txt.startswith("%YAML") else 1
                self.assertEqual(map_yaml._replace_image_lines(txt.splitlines(), "map.pgm")[idx_img], "  image: map.pgm")
            dup = map_yaml._replace_image_lines(["image: first.pgm", "image: second.pgm", "resolution: 0.02"], "map.pgm")
            self.assertEqual(dup, ["image: map.pgm", "resolution: 0.02"])
            with open(yp, "w", encoding="utf-8", newline="\n") as fp:
                fp.write("image: floor1.pgm\nresolution: 0.02\norigin: [-1.0, -2.0, 0.0]\n...\nimage: other.pgm\nresolution: 0.10\n")
            m_multi = map_yaml.parse_map_yaml(yp)
            self.assertEqual(m_multi["image"], "floor1.pgm")
            self.assertAlmostEqual(m_multi["resolution"], 0.02)

class TestSpinRoomAndStrictJsonRoutes(unittest.TestCase):
    def test_mission_start_calibrator_guard_and_busy_helper(self):
        mgr = MagicMock()
        mgr.calibrator.active = True
        mission = mr.CleanMissionRunner(mgr)
        res = mission.start(None, True, True, True)
        self.assertFalse(res["success"])
        self.assertEqual(res.get("_status"), 409)
        self.assertFalse(mr.mission_is_busy(mission))
        mission._starting = True
        self.assertTrue(mission.get_status()["starting"])
        self.assertTrue(mission.is_busy())
        self.assertTrue(mr.mission_is_busy(mission))
        m_race = MagicMock()
        m_race._starting = False
        m_race.get_status.return_value = {"state": "idle", "starting": True}
        self.assertTrue(mr.mission_is_busy(m_race))
        self.assertTrue(rch.calib_busy(types.SimpleNamespace(is_running=lambda: False, docking_active=False), m_race, check_lock=False))
        self.assertTrue(rf._floor_switch_busy(types.SimpleNamespace(stack_mode="standby", docking_active=False, calib_active=False, calibrator=None, is_running=lambda: False), m_race))
        self.assertTrue(rz._mission_is_active(m_race))

    def test_ensure_started_returns_409_and_mapping_guards_mission(self):
        mgr = nm.Nav2Manager.__new__(nm.Nav2Manager)
        mgr.calibrator = types.SimpleNamespace(active=True)
        res = mgr.ensure_started()
        self.assertEqual(res.get("_status"), 409)
        self.assertTrue(rm._invalid_zone_ids([{}]))
        self.assertTrue(rm._invalid_zone_ids(["   "]))
        self.assertFalse(rm._invalid_zone_ids(["r1"]))
        m_busy = MagicMock()
        m_busy._starting = True
        m_busy.get_status.return_value = {"state": "idle", "starting": True}
        mgr_idle = types.SimpleNamespace(calibrator=types.SimpleNamespace(active=False))
        r_map = rm._start_mapping_mode_sync(mgr_idle, m_busy, {"mode": "stock_clean"})
        self.assertEqual(r_map.get("_status"), 409)

    def test_strict_json_and_calib_http_status_codes(self):
        mgr = MagicMock()
        mgr.calibrator.active = False
        mission = MagicMock()

        async def _run_zones():
            r_bad = await rz._h_clean(mgr, mission, _RawReqStub(b"{bad", decode_err=ValueError("bad json")))
            r_arr = await rz._h_clean(mgr, mission, _RawReqStub(b'["r1"]', payload=["r1"]))
            r_blk = await rz._h_clean(mgr, mission, _RawReqStub(b'{"zone_ids":["  "]}', payload={"zone_ids": ["  "]}))
            r_prev = await rz._h_preview(mgr, mission, _RawReqStub(b"null", payload=None))
            r_sim = await rz._h_simulate(mgr, mission, _RawReqStub(b"[]", payload=[]))
            return r_bad.status, r_arr.status, r_blk.status, r_prev.status, r_sim.status

        self.assertEqual(asyncio.run(_run_zones()), (400, 400, 400, 400, 400))

        cal = kc.KinematicsCalibrator("127.0.0.1", 9100, "", "")
        req_bad = _RawReqStub(b'{"step":"nope"}', payload={"step": "nope"})
        req_bad.app = {"_rc_ctx": {"mgr": types.SimpleNamespace(is_running=lambda: False, docking_active=False), "mission": types.SimpleNamespace(_starting=False, get_status=lambda: {"state": "idle", "starting": False}), "calibrator": cal}}
        self.assertEqual(asyncio.run(rch.h_calib_step(req_bad)).status, 400)
        cal.active = True
        req_act = _RawReqStub(b"{}", payload={})
        req_act.app = req_bad.app
        self.assertEqual(asyncio.run(rch.h_calib_apply(req_act)).status, 409)
        self.assertEqual(asyncio.run(rch.h_calib_reset(req_act)).status, 409)

if __name__ == "__main__":
    unittest.main()
