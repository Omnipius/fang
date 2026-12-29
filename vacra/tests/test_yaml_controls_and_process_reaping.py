# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for YAML control characters and subprocess reaping."""

import asyncio
import json
import os
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import test_bumper_and_obstacle_stamping  # noqa: F401
from driver import auto_calibrator as ac
from driver import bumper_recovery as br
from driver import bumper_sensors as bs
from driver import dock_controller as dc
from driver import dock_controller_helpers as dch
from driver import dock_geometry as dg
from driver import dock_geometry_helpers as dgh
from driver import robot_backend as rb
import kinematics_calibrator as kc
import kinematics_calibrator_helpers as kch
import launch_geom as lg
import local_replan as lr
from map_yaml_helpers import _format_yaml_image, _replace_image_lines, _split_yaml_kv, _unescape_double
import mqtt_bridge as mb
from web import nav2_manager as nm
from web import nav2_manager_helpers as nmh
from web import paths as wp
from web import routes_control as rc
from web import routes_control_helpers as rch
from web import routes_map_helpers as rmh
from web import transit_replan as tr
from zones_manager import ZonesManager

class _FakeReq:
    def __init__(self, raw: bytes, app=None, match_info=None):
        self._raw = raw
        self.app = app or {}
        self.match_info = match_info or {}

    async def read(self):
        return self._raw

    async def json(self):
        return json.loads(self._raw.decode("utf-8"))

class TestYamlControlsAndProcessReaping(unittest.TestCase):
    def test_inline_block_header_quoted_colon_and_block_scalar_drop(self):
        self.assertEqual(_split_yaml_kv('"a:b": |'), ('"a:b"', "|"))
        lines = ["--- note: |", "      hello", "    resolution: 0.02"]
        self.assertEqual(
            _replace_image_lines(lines, "map.pgm"),
            ["--- note: |", "      hello", "    image: map.pgm", "    resolution: 0.02"],
        )
        blk = ["image: |", "  old.pgm", "  extra.pgm", "resolution: 0.02"]
        self.assertEqual(_replace_image_lines(blk, "map.pgm"), ["image: map.pgm", "resolution: 0.02"])
        inl_blk = ["--- image: |", "      old.pgm", "    resolution: 0.02"]
        self.assertEqual(_replace_image_lines(inl_blk, "map.pgm"), ["--- image: map.pgm", "    resolution: 0.02"])
        seq_zero = ["--- origin:", "    - 1.0", "    - 2.0", "    resolution: 0.02"]
        self.assertEqual(
            _replace_image_lines(seq_zero, "map.pgm"),
            ["--- origin:", "    - 1.0", "    - 2.0", "    image: map.pgm", "    resolution: 0.02"],
        )

    def test_yaml_scalar_controls_and_escapes(self):
        q = _format_yaml_image("a\x7f\x80\x9f\u2028\u2029.pgm")
        self.assertIn("\\u007f", q)
        self.assertIn("\\u0080", q)
        self.assertIn("\\u009f", q)
        self.assertIn("\\u2028", q)
        self.assertIn("\\u2029", q)
        self.assertEqual(_unescape_double(r"a\vb\Lc\_d\U000000e9\ e"), "a\vb\u2028c\u00a0d\u00e9 e")
        with tempfile.TemporaryDirectory() as td:
            zm = ZonesManager(path=os.path.join(td, "zones.json"))
            out = zm.compile_keepout_mask(
                {"width": 10, "height": 10, "resolution": 0.05, "origin": [0.0, 0.0, 0.0]},
                pgm_path=os.path.join(td, "mask #1.pgm"),
                yaml_path=os.path.join(td, "mask.yaml"),
            )
            with open(out["yaml_path"], "r", encoding="utf-8") as fp:
                self.assertIn('image: "mask #1.pgm"', fp.read())

    def test_launch_geom_preserves_unicode_separators(self):
        txt = "map_server:\n  ros__parameters:\n    yaml_filename: old.yaml\u2028    use_sim_time: false\n"
        res = lg._replace_section_yaml_filename(txt, "map_server", "/new.yaml")
        self.assertIn('yaml_filename: "/new.yaml"\u2028    use_sim_time: false\n', res)

    def test_strict_bool_overflow_zones_floors_mqtt_and_control_routes(self):
        huge = json.loads("1" + "0" * 400)
        self.assertIsNone(rmh.parse_lane_spacing_opt({"lane_spacing_m": huge})[0])
        for bad in (huge, "", "maybe", "flase", float("nan"), {}, []):
            with self.assertRaises(ValueError):
                rmh.parse_bool_opt({"k": bad}, "k", False)
        self.assertTrue(rmh.parse_bool_opt({"k": "1.0"}, "k", False))
        self.assertFalse(rmh.parse_bool_opt({"k": "-0.0"}, "k", True))
        self.assertFalse(rmh.parse_bool_opt({"k": "0.00"}, "k", True))
        with tempfile.TemporaryDirectory() as td:
            zm = ZonesManager(path=os.path.join(td, "zones.json"))
            for bad_pt in ([True, 0.0], [huge, 0.0]):
                with self.assertRaises(ValueError):
                    zm.upsert_keepout({"name": "Bad", "polygon": [bad_pt, [1, 0], [1, 1]]})
            with self.assertRaises(ValueError):
                wp.create_floor(123, data_dir=td)
            with self.assertRaises(ValueError):
                wp.create_floor("Ok", floor_id=999, data_dir=td)
        zids, vac, br_on, dock = mb.MqttBridge._parse_clean_zones_payload(
            '{"zone_ids":["k1", 123, true], "vacuum":"false", "brush":"0.0", "dock_after":null}'
        )
        self.assertEqual((zids, vac, br_on, dock), (["k1"], False, False, True))
        app = {"_rc_ctx": {"mgr": MagicMock(is_running=lambda: False, mqtt_bridge=None), "mission": MagicMock(), "calibrator": MagicMock()}}
        self.assertEqual(asyncio.run(rch.h_stop(_FakeReq(b"{bad", app=app))).status, 400)
        self.assertEqual(asyncio.run(rch.h_relocalize(_FakeReq(b'{"force_global":"maybe"}', app=app))).status, 400)
        self.assertEqual(asyncio.run(rch.h_calib_step(_FakeReq(b'{"step":123}', app=app))).status, 400)
        self.assertEqual(asyncio.run(rc._h_suction_preset(_FakeReq(b'{"preset":123}', app=app))).status, 400)

class TestYamlControlsAndProcessReapingVacuum(unittest.TestCase):
    def test_dead_proc_reaping_and_exited_cleanup(self):
        mgr = nm.Nav2Manager.__new__(nm.Nav2Manager)
        mgr._proc_lock = MagicMock()
        mgr._proc_lock.__enter__ = lambda s: s
        mgr._proc_lock.__exit__ = lambda s, *a: False
        mgr._state_lock = mgr._proc_lock
        mgr.proc = types.SimpleNamespace(poll=lambda: 1, pid=4321)
        mgr._reset_http_conn = MagicMock()
        mgr._terminate_proc_group = MagicMock()
        mgr.zones_mgr = MagicMock(get_all=lambda: {"keepout_zones": []})
        mgr.stack_mode = "mapping"
        with patch.object(nmh, "apply_idle_mode") as mock_idle:
            self.assertFalse(mgr.is_running())
            mgr._terminate_proc_group.assert_called_once()
            mock_idle.assert_called_once()
        mgr.stop_stack = MagicMock()
        mgr._fail_ensure_started_proc(10.0, "exited", keep_stack_on_fail=True, expected_proc=None)
        mgr.stop_stack.assert_called_once()

    def test_short_scans_dock_bounds_and_kin_env(self):
        short = [1.0] * 5
        self.assertIsNone(dg.measure_dock_from_scan(short))
        self.assertEqual(dg.estimate_rear_dock_angle(short), 180.0)
        self.assertIsNone(dg.estimate_side_dock_wall(short))
        self.assertEqual(dg._fallback_right_wall_d(short, 0.4), (None, False))
        self.assertIsNone(dg._measure_rear_fallback(short, 180.0))
        self.assertIsNone(dgh.dock_side_pt_for_deg(short, 90))
        self.assertIsNone(dgh.rear_dock_pt_for_deg(short, 180))
        self.assertEqual(br.BumperRecoveryMixin._min_lidar_sector(short, -18, 18), 0.0)
        self.assertIsNone(br.BumperRecoveryMixin._valid_side_ray(short, 270))
        env = {
            "NEATO_CHASSIS_SHAPE": "round", "NEATO_CHASSIS_RADIUS_M": "0.45",
            "NEATO_LASER_X_OFFSET": "0.30", "NEATO_LASER_Y_OFFSET": "0.12",
            "NEATO_BRUSH_OFFSET_X_M": "0.30", "NEATO_BRUSH_WIDTH_M": "0.60",
        }
        out = dict(kc.DEFAULT_KINEMATICS)
        with patch.dict(os.environ, env, clear=False):
            kch.apply_env_kinematics_defaults(out)
        self.assertEqual(out["chassis_radius_m"], 0.45)
        self.assertEqual(out["laser_x_offset"], 0.30)
        self.assertEqual(out["laser_y_offset"], 0.12)
        self.assertEqual(out["brush_offset_x_m"], 0.30)
        self.assertEqual(out["brush_width_m"], 0.60)
        self.assertFalse(kch.coerce_value("0.0", False))
        self.assertFalse(kch.coerce_value(float("nan"), False))
        with patch.dict(os.environ, {"NEATO_CHASSIS_SHAPE": "round"}, clear=False):
            norm = kc._normalize_kinematics({"chassis_shape": ""})
            self.assertEqual(norm["chassis_shape"], "d_shape")
            kch.apply_env_kinematics_defaults(out)
            kch.sync_derived_turret_dims(out, {"chassis_shape": ""})
            self.assertEqual(out["chassis_shape"], "round")

    def test_dock_lidar_max_t_rear_backend_none_imu_and_bumper_hi_m(self):
        ctrl = dc.DockControllerMixin.__new__(dc.DockControllerMixin)
        ctrl.last_ranges = [0.28 if 155 <= d <= 205 else 6.0 for d in range(360)]
        ctrl.lds_min_range_m = 0.14
        ctrl.lds_max_range_m = 12.0
        ctrl.kinematics = {"chassis_shape": "round", "chassis_radius_m": 0.25}
        ctrl.dock_rear_angle_deg = 180.0
        self.assertTrue(ctrl._rear_tight_fwd_open())
        self.assertTrue(dch.valid_fwd_range(6.0, lds_min_m=0.14, lds_max_m=12.0))
        self.assertGreaterEqual(ctrl._dock_need_dist({"dock_bumpout": True, "d_back": 0.50}, 0.05, t_rear=0.45), 0.64)
        self.assertEqual(rb._resample_scan_ray([None] * 10, 0.0, 0.628, 0, 0.1, 5.0), float("inf"))
        drv = types.SimpleNamespace(raw_fuel_pct=None, fuel_pct=None, fuel_valid=False, ext_pwr=0, charging_active=False)
        rb.StandardRos2Backend(drv).ingest_external_battery(types.SimpleNamespace(percentage=None, power_supply_status=0))
        self.assertFalse(drv.fuel_valid)
        self.assertEqual(ac.compute_imu_zero_bias([(12.5, -12.5)]), (12.5, -12.5))
        self.assertTrue(bs.BumperSensorsMixin._ray_tight_front_corner(1.35, 0, -0.5, 0.3, 0.6, 1.0, lo_m=0.16, hi_m=1.6))

    def test_transit_replan_passes_kin_and_local_replan_wall_sensor(self):
        kin = {"chassis_shape": "round", "chassis_radius_m": 0.45, "wall_sensor": "left"}
        runner = types.SimpleNamespace(kinematics=kin, _brush_guard=None)
        self.assertAlmostEqual(tr._runner_wall_clearance_m(tr._runner_kin(runner)), 0.482)
        self.assertEqual(lr._roi_kin_fields(kin, 0.45)["wall_sensor"], "left")
        b = np.full((20, 20), 254, dtype=np.uint8)
        b[0, :] = 0
        b[-1, :] = 0
        b[:, 0] = 0
        b[:, -1] = 0
        m = lr._build_roi_mask_dict(b, b, np.zeros((20, 20), bool), np.zeros((20, 20), bool), 0.05, 0.20, 0.165, 0.175, 0.45, "round")
        self.assertFalse(np.any(m["safe_walls"]))
