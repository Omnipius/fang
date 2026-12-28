# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for partial round chassis defaults and remap wake behavior."""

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
from driver.auto_calibrator_helpers import (
    apply_right_wall_ir, back_off_for_spin, back_off_front_wall, ensure_spin_room,
    solve_spin_safe, spin_room_min_m, sync_round_radius,
)
from driver.bumper_context import bumper_kin_params
from driver.bumper_sensors import BumperSensorsMixin
from driver.corner_rotate import CornerRotateMixin
from driver.frontier_explorer import FrontierExplorer
from driver.localization import LocalizationMixin
import kinematics_calibrator as kc
from kinematics_calibrator_helpers import apply_env_kinematics_defaults, wall_lds_mm_window
import map_yaml
import spin_solver as ss
from web import mission_runner as mr
from web import nav2_manager as nm
from web import nav2_manager_helpers as nmh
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
    def __init__(self, kin):
        self.kinematics = kin
        self.motion_profile = "edge"
        self.last_ranges = [0.50] * 360
        self.lds_min_range_m = 0.16

    def _laser_offset(self):
        return 0.0, 0.0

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

    def _rear_spin_clear(self, _lo, _hi, t_rear):
        self.seen_rear = t_rear
        return False

    def get_logger(self):
        return MagicMock()

    def _clear_costmaps(self):
        pass

class TestPartialRoundDefaultsAndRemapWakeVacuum(unittest.TestCase):
    def test_partial_round_defaults_zero_laser_offset(self):
        rnd = {"chassis_shape": "round", "chassis_radius_m": 0.20}
        self.assertAlmostEqual(cg.laser_x_offset_m(rnd), 0.0)
        self.assertAlmostEqual(cg.laser_y_offset_m(rnd), 0.0)
        self.assertAlmostEqual(cg.turret_extent_front_m(rnd), 0.20)
        self.assertAlmostEqual(cg.turret_extent_rear_m(rnd), 0.20)
        self.assertEqual(bumper_kin_params(rnd), (0.20, 0.20, 0.20, 0.20, 0.0))
        bs = _BumperStub(rnd)
        self.assertAlmostEqual(bs._turret_rear_m(), 0.20)
        self.assertAlmostEqual(bs._turret_front_m(), 0.20)
        self.assertAlmostEqual(_CornerStub(rnd)._rear_backup_for_bump(0.20, 0.20), 0.16)
        loc = _LocStub(rnd)
        loc._try_back_for_spin()
        self.assertAlmostEqual(loc.seen_rear, 0.295)
        drv = types.SimpleNamespace(kinematics=rnd, last_ranges=[0.29] * 360, lds_min_range_m=0.16, lds_max_range_m=5.0)
        moves = []
        drv.execute_move_primitive = lambda *a, **kw: moves.append(a)
        back_off_front_wall(drv, False, lambda *_a: 0.29)
        self.assertFalse(back_off_for_spin(drv, [0.35] * 360, lambda *_a: 0.35))
        fe = FrontierExplorer.__new__(FrontierExplorer)
        fe.driver = drv
        fe._safe_backoff()
        self.assertEqual(moves, [])

    def test_none_fields_and_negative_d_dims_safe(self):
        bad = {"chassis_shape": "d_shape", "d_front_x": None, "d_half_w": -0.1, "d_rear_r": None, "corner_r": None, "laser_x_offset": None, "turret_to_front_m": None, "turret_to_rear_m": None}
        self.assertAlmostEqual(cg.chassis_front_x_m(bad), cg.DEFAULT_D_FRONT_X)
        self.assertAlmostEqual(cg.chassis_half_w_m(bad), 0.08)
        self.assertAlmostEqual(cg.chassis_rear_radius_m(bad), cg.DEFAULT_D_REAR_R)
        self.assertGreater(spin_room_min_m(types.SimpleNamespace(kinematics=bad)), 0.30)
        bs = _BumperStub(None)
        self.assertFalse(bs._front_corner_tight())
        self.assertAlmostEqual(cg.chassis_front_x_m({"chassis_shape": "d_shape", "d_front_x": -0.2}), 0.08)

    def test_auto_cal_ir_cw_spin_room_and_bounds(self):
        drv = types.SimpleNamespace(last_ranges=[0.25] * 360, kinematics={"chassis_shape": "d_shape"})
        logs = []
        cand = {"wall_sensor": "right", "d_half_w": 0.168}
        apply_right_wall_ir(drv, 0.25, 10.0, {"RSIDE": True}, cand, ss.analyze_right_wall, lambda pairs, hw: {"wall_sensor_zero_mm": pairs[0][1]}, lambda r: [], lambda _d, m: logs.append(m))
        self.assertTrue(any("skipped" in m.lower() for m in logs))
        self.assertEqual(solve_spin_safe(drv, [], {"turret_to_front_m": 0.2, "turret_to_rear_m": 0.2, "d_half_w": 0.2}, lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("CW")), lambda _d, m: logs.append(m)), {})
        self.assertTrue(any("cw" in m.lower() for m in logs))
        drv.last_ranges = [0.20] * 360
        drv.execute_move_primitive = lambda *a, **kw: {"success": True}
        self.assertFalse(ensure_spin_room(drv, {"chassis_shape": "round", "chassis_radius_m": 0.20}, lambda rng, *a: min(rng)))
        c_rnd = {"chassis_shape": "round", "d_front_x": 0.195, "d_rear_r": 0.175}
        sync_round_radius(c_rnd, {"chassis_shape": "round", "chassis_radius_m": 0.168, "d_front_x": 0.168, "d_rear_r": 0.168})
        self.assertAlmostEqual(c_rnd["chassis_radius_m"], 0.195)
        v = ac.validate_calibrated_kinematics({"turret_to_front_m": 0.57, "turret_to_rear_m": 0.05}, {"turret_to_front_m": 0.24, "turret_to_rear_m": 0.09})
        self.assertAlmostEqual(v["turret_to_front_m"], 0.57)
        self.assertAlmostEqual(v["turret_to_rear_m"], 0.05)

    def test_laser_y_offset_side_wall_and_env_window(self):
        pts = [(270, 200.0, 50), (269, 200.0, 50), (271, 200.0, 50)]
        rw = ss.analyze_right_wall([40.0], scan_pts=pts, wall_sensor="right", laser_y_offset_mm=40.0)
        self.assertAlmostEqual(rw["d_half_w_est_m"], 0.160, places=3)
        with patch.dict(os.environ, {"NEATO_LDS_MIN_RANGE_M": "0.50", "NEATO_LDS_MAX_RANGE_M": "5.0"}):
            lo, hi = wall_lds_mm_window(550.0)
            self.assertAlmostEqual(lo, 500.0)
            self.assertGreater(hi, 800.0)
        out = dict(kc.DEFAULT_KINEMATICS)
        with patch.dict(os.environ, {"NEATO_CHASSIS_SHAPE": "round"}):
            apply_env_kinematics_defaults(out)
        self.assertAlmostEqual(out["laser_x_offset"], 0.0)
        self.assertAlmostEqual(out["laser_y_offset"], 0.0)
        with patch.dict(os.environ, {"NEATO_LASER_X_OFFSET": "-0.05", "NEATO_LASER_Y_OFFSET": "0.02"}):
            apply_env_kinematics_defaults(out)
        self.assertAlmostEqual(out["laser_x_offset"], -0.05)
        self.assertAlmostEqual(out["laser_y_offset"], 0.02)

class TestPartialRoundDefaultsAndRemapWakeHomePortability(unittest.TestCase):
    def test_map_yaml_plain_quotes_inline_docs_indent_sep_and_malformed(self):
        with tempfile.TemporaryDirectory() as td:
            yp = os.path.join(td, "map.yaml")
            pp = os.path.join(td, "map.pgm")
            with open(pp, "wb") as fp:
                fp.write(b"P5\n2 2\n255\n\xfe\xfe\xfe\xfe")
            for txt, exp_img in (
                ("{image: Bob's_map.pgm, resolution: 0.02, origin: [-1.0, -2.0, 0.0]}\n", "Bob's_map.pgm"),
                ('{image: 12"floor.pgm, resolution: 0.02, origin: [-1.0, -2.0, 0.0]}\n', '12"floor.pgm'),
            ):
                with open(yp, "w", encoding="utf-8", newline="\n") as fp:
                    fp.write(txt)
                meta = map_yaml.parse_map_yaml(yp)
                self.assertEqual(meta["image"], exp_img)
                self.assertAlmostEqual(meta["resolution"], 0.02)
            for txt in (
                "--- image: floor1.pgm\nresolution: 0.02\norigin: [-1.0, -2.0, 0.0]\n",
                "--- !!map image: floor1.pgm\nresolution: 0.02\norigin: [-1.0, -2.0, 0.0]\n",
                "--- &m image: floor1.pgm\nresolution: 0.02\norigin: [-1.0, -2.0, 0.0]\n",
            ):
                with open(yp, "w", encoding="utf-8", newline="\n") as fp:
                    fp.write(txt)
                self.assertEqual(map_yaml.parse_map_yaml(yp)["image"], "floor1.pgm")
                rep = map_yaml._replace_image_lines(txt.splitlines(), "map.pgm")
                self.assertTrue(rep[0].startswith("---") and rep[0].endswith("image: map.pgm"))
            for txt in (
                "notes: |\n  line 1\n  ---\n  line 2\nimage: real.pgm\nresolution: 0.02\norigin: [-1.0, -2.0, 0.0]\n",
                "notes: |\n  line 1\n  ...\n  line 2\nimage: real.pgm\nresolution: 0.02\n",
                '{\n  note: "a\n  ...\n  b",\n  image: "real.pgm",\n  resolution: 0.02\n}\n',
            ):
                with open(yp, "w", encoding="utf-8", newline="\n") as fp:
                    fp.write(txt)
                self.assertEqual(map_yaml.parse_map_yaml(yp)["image"], "real.pgm")
            with open(yp, "w", encoding="utf-8", newline="\n") as fp:
                fp.write("{image: broken.pgm, resolution: 0.02\n")
            with self.assertLogs("map_yaml", level="WARNING"):
                self.assertEqual(map_yaml.parse_map_yaml(yp)["image"], "map.pgm")
                self.assertFalse(map_yaml._sync_yaml_image_if_needed(pp, yp, None))

class TestPartialRoundDefaultsAndRemapWakeRoutes(unittest.TestCase):
    def test_mapping_start_validation_status_codes_and_bool_lane_spacing(self):
        mgr = MagicMock()
        mgr.calibrator.active = False
        mission_idle = types.SimpleNamespace(_starting=False, get_status=lambda: {"state": "idle", "starting": False})
        mission_run = types.SimpleNamespace(_starting=False, get_status=lambda: {"state": "running", "starting": False})
        async def _bad_json():
            return await rm._handle_map_start_req(_RawReqStub(b"{bad", decode_err=ValueError("bad")), mgr, mission_idle)
        self.assertEqual(asyncio.run(_bad_json()).status, 400)
        self.assertEqual(rm._start_quiet_remap_locked(mgr, mission_run, {"mode": "quiet_remap"}).get("_status"), 409)
        self.assertEqual(rm._start_quiet_remap_locked(mgr, mission_idle, {"mode": "quiet_remap", "zone_ids": []}).get("_status"), 400)
        self.assertEqual(rm._parse_lane_spacing_opt({"lane_spacing_m": True})[1] is not None, True)
        self.assertEqual(rz._parse_remap_clean_opts({"lane_spacing_m": True})[1] is not None, True)
        mgr.start_mapping = MagicMock()
        r_ci = rm._start_mapping_mode_sync(mgr, mission_run, {"mode": " QUIET_REMAP "})
        self.assertEqual(r_ci.get("_status"), 409)
        mgr.start_mapping.assert_not_called()

    def test_remap_wake_guard_mission_conflicts_and_map_write_guard(self):
        mgr_rem = nm.Nav2Manager.__new__(nm.Nav2Manager)
        mgr_rem.calibrator = types.SimpleNamespace(active=False)
        mgr_rem.stack_mode = "remap"
        mgr_rem.is_running = lambda: True
        mgr_rem.keepout_sync_ok = True
        mgr_rem._state_lock = threading.RLock()
        st_ext, err_ext = nmh.prepare_nav_start_locked(mgr_rem, allow_remap=False)
        self.assertEqual((st_ext, err_ext.get("_status")), ("err", 409))
        st_int, err_int = nmh.prepare_nav_start_locked(mgr_rem, allow_remap=True)
        self.assertEqual((st_int, err_int), ("warm", None))
        self.assertTrue(mgr_rem._nav_stack_warm_and_synced(allow_remap=True))
        self.assertFalse(mgr_rem._nav_stack_warm_and_synced(allow_remap=False))

        mgr_map = MagicMock()
        mgr_map.calibrator.active = False
        mgr_map.stack_mode = "mapping"
        ms = mr.CleanMissionRunner(mgr_map)
        self.assertEqual(ms.start(None, True, True, True).get("_status"), 409)
        mgr_map.stack_mode = "standby"
        ms._starting = True
        self.assertEqual(ms.start(None, True, True, True).get("_status"), 409)
        ms._starting = False
        r_sw = rz._start_clean_in_remap(mgr_map, ms, ["r1"], {}, 0.5)
        self.assertEqual(r_sw.get("_status"), 409)
        m_busy = types.SimpleNamespace(_starting=False, get_status=lambda: {"state": "running", "starting": False})
        self.assertEqual(rm._do_map_clean(mgr_map, m_busy).get("_status"), 409)
        self.assertEqual(rm._do_map_restore_raw(mgr_map, m_busy).get("_status"), 409)
        self.assertEqual(rm._do_map_patch_cells(mgr_map, [], False, m_busy).get("_status"), 409)
        self.assertEqual(rm._delete_sensor_feature_sync(mgr_map, "f1", m_busy).get("_status"), 409)

if __name__ == "__main__":
    unittest.main()
