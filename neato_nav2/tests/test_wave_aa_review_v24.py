# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Wave AA regression tests covering v24 Home, Vacuum, and UI/UX findings."""

import asyncio
import json
import os
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

import test_bumper_and_obstacle_stamping  # noqa: F401
import chassis_geom as cg
from driver import auto_calibrator as ac
from driver import bumper_context as bc
from driver import bumper_recovery as br
from driver import bumper_sensors as bs
from driver import bumper_sensors_helpers as bsh
from driver import dock_controller as dc
from driver import dock_controller_helpers as dch
from driver import dock_geometry as dg
from driver import dock_geometry_helpers as dgh
from driver import furniture_pose_fit as fpf
from driver import robot_backend as rb
import kinematics_calibrator as kc
import kinematics_calibrator_helpers as kch
import launch_geom as lg
import local_replan_helpers as lrh
import map_yaml as my
import map_yaml_helpers as myh
import map_yaml_scalars as mys
import mqtt_bridge as mb
from web import mapping_mixin as mm
from web import nav2_manager as nm
from web import nav2_manager_helpers as nmh
from web import routes_control as rc
from web import routes_map_helpers as rmh
from web import transit_replan as tr
from zones_manager import ZonesManager


class _FakeReq:
    def __init__(self, raw: bytes, app=None):
        self._raw = raw
        self.app = app or {}

    async def read(self):
        return self._raw

    async def json(self):
        return json.loads(self._raw.decode("utf-8"))


class WaveAAHomeAndApiTests(unittest.TestCase):
    def test_yaml_negate_typed_literals_multiline_quotes_and_launch_geom(self):
        self.assertEqual(mys._format_yaml_image("true"), '"true"')
        self.assertEqual(mys._format_yaml_image("123"), '"123"')
        self.assertEqual(mys._format_yaml_image("null"), '"null"')
        self.assertEqual(mys._unescape_double("a\\\tb"), "a\tb")
        self.assertEqual(mys._unescape_double("a\\\nb"), "ab")
        self.assertEqual(mys._unescape_double("a\\\r\nb"), "ab")
        with tempfile.TemporaryDirectory() as td:
            yp = os.path.join(td, "map.yaml")
            for bad in ("inf", "-inf", "1e400", "0.5"):
                with open(yp, "w", encoding="utf-8") as fp:
                    fp.write(f"image: map.pgm\nnegate: {bad}\n")
                self.assertEqual(my.parse_map_yaml(yp)["negate"], 0)
            with open(yp, "w", encoding="utf-8") as fp:
                fp.write('image:other.pgm\nresolution:0.02\norigin: [1, 2, 0]\n')
            parsed = my.parse_map_yaml(yp)
            self.assertEqual(parsed["image"], "map.pgm")
            self.assertEqual(parsed["resolution"], 0.05)
        ml = ['note: "hello', 'image: fake.pgm"', 'resolution: 0.02']
        self.assertEqual(myh._replace_image_lines(ml, "map.pgm"), ["image: map.pgm", *ml])
        ctrl = lg._replace_section_yaml_filename(
            'map_server:\n  ros__parameters:\n    yaml_filename: "a\u2028b.yaml"\n    use_sim_time: false\n',
            "map_server",
            "/tmp/\x7f\u0085\u2028map.yaml",
        )
        self.assertIn('\\u007f', ctrl)
        self.assertIn('\\u0085', ctrl)
        self.assertIn('\\u2028', ctrl)
        self.assertNotIn('b.yaml"', ctrl)

    def test_lifecycle_race_orphan_reap_and_mapping_error_lock(self):
        mgr = nm.Nav2Manager.__new__(nm.Nav2Manager)
        mgr._proc_lock = MagicMock()
        mgr._proc_lock.__enter__ = lambda s: s
        mgr._proc_lock.__exit__ = lambda s, *a: False
        mgr._state_lock = mgr._proc_lock
        mgr.proc = types.SimpleNamespace(poll=lambda: None, pid=9999)
        mgr.stack_mode = "nav"
        mgr.nav_state = "navigating"
        mgr.latest_scan = [2.5]
        mgr.error_state = {"code": "E1"}
        self.assertFalse(nmh.apply_idle_if_stopped(mgr, 0))
        self.assertEqual(mgr.stack_mode, "nav")
        mgr.proc = types.SimpleNamespace(poll=lambda: 1, pid=4444)
        mgr._reset_http_conn = MagicMock()
        mgr._terminate_proc_group = MagicMock()
        mgr._spawn_nav_proc = MagicMock()
        mgr._launch_nav_stack_locked()
        mgr._reset_http_conn.assert_called_once()
        mgr._terminate_proc_group.assert_called_once()
        mgr._spawn_nav_proc.assert_called_once()
        mixin = mm.MappingManagerMixin()
        mixin._proc_lock = mgr._proc_lock
        mixin._state_lock = mgr._state_lock
        mixin.proc = None
        mixin.last_amcl = [0.0, 0.0, 0.0]
        mixin._default_status_fn = lambda: {}
        mixin.error_state = {"code": "E1"}
        mixin.stack_mode = "mapping"
        mixin._handle_mapping_not_ready("exited", 35.0)
        self.assertEqual(mixin.stack_mode, "error")

    def test_zones_mqtt_routes_map_helpers_and_suction_preset(self):
        huge = json.loads("1" + "0" * 400)
        self.assertFalse(rmh.is_int_like("9" * 5000))
        self.assertFalse(rmh.flag_on({"lidar": "off"}, "lidar", True))
        self.assertFalse(rmh.flag_on({"lidar": "0.0"}, "lidar", True))
        with tempfile.TemporaryDirectory() as td:
            zm = ZonesManager(path=os.path.join(td, "zones.json"))
            with self.assertRaises(ValueError):
                zm.upsert_keepout({"name": "Huge", "polygon": [[1e308, 0.0], [1.0, 0.0], [1.0, 1.0]]})
            for bad_id in ("a/b", "foo#bar", "x+y", "bad id"):
                with self.assertRaises(ValueError):
                    zm.upsert_keepout({"id": bad_id, "name": "Bad", "polygon": [[0, 0], [1, 0], [1, 1]]})
            zm.data["keepout_zones"].append({"name": "NoId", "polygon": [[0, 0], [1, 0], [1, 1]]})
            self.assertIsNotNone(zm.upsert_keepout({"name": "Ok", "polygon": [[0, 0], [1, 0], [1, 1]]}))
            self.assertEqual(zm._draw_keepout_poly(MagicMock(), {"enabled": True, "polygon": [[huge, 0], [1, 0], [1, 1]]}, 10, 0.05, 0, 0), 0)
        for bad_payload in ('[]', '{"zone_ids":[]}', '{"zone_ids":[123,true]}', '{"zone_ids":" , "}', '{"zone_ids":42}', '{"zone_ids":["k"],"vacuum":"flase"}', '{"zone_ids":["k"],"vacuum":"1e400"}'):
            with self.assertRaises(ValueError):
                mb.MqttBridge._parse_clean_zones_payload(bad_payload)
        self.assertFalse(mb.MqttBridge._tls_enabled({"ssl": "false"}))
        self.assertFalse(mb.MqttBridge._tls_enabled({"tls": "0"}))
        self.assertFalse(mb.MqttBridge._tls_enabled({"ssl": "off"}))
        self.assertEqual(mb.MqttBridge._parse_port("  "), 1883)
        self.assertEqual(mb.MqttBridge._parse_toggle_payload("flase"), (False, None))
        self.assertEqual(mb.MqttBridge._parse_toggle_payload("YES"), (True, True))
        self.assertEqual(mb.MqttBridge._parse_toggle_payload("NO"), (True, False))
        mgr = MagicMock(is_running=lambda: True, suction_preset="normal", mqtt_bridge=None)
        mgr.call_driver.return_value = {"success": False, "message": "driver err"}
        app = {"_rc_ctx": {"mgr": mgr}}
        self.assertEqual(asyncio.run(rc._h_suction_preset(_FakeReq(b'{"preset":"turbo"}', app=app))).status, 502)
        self.assertEqual(mgr.suction_preset, "normal")


class WaveAAVacuumTests(unittest.TestCase):
    def test_firmware_bounds_synced_with_python(self):
        hdr_path = os.path.join(os.path.dirname(__file__), "..", "..", "config", "comp", "nav2_tcp_bridge.h")
        with open(hdr_path, "r", encoding="utf-8") as fp:
            hdr = fp.read()
        for tok in (
            "clampf(v, 0.08f, 0.60f)",
            "clampf(v, -0.50f, 0.50f)",
            "clampf(v, -0.30f, 0.30f)",
            "clampf(v, -0.20f, 0.20f)",
            "clampf(v, 0.0f, 0.50f)",
            "clampf(v, 50.0f, 1000.0f)",
            "clampf(v, 1000.0f, 30000.0f)",
            "clampf(v, 0.20f, 3.00f)",
        ):
            self.assertIn(tok, hdr)

    def test_scan_sanitization_short_scans_and_small_wide_robots(self):
        huge = json.loads("1" + "0" * 400)
        self.assertIsNone(cg.safe_scan_range(None))
        self.assertIsNone(cg.safe_scan_range(True))
        self.assertIsNone(cg.safe_scan_range(huge))
        self.assertEqual(cg._parse_finite_or_default(huge, 1.5), 1.5)
        self.assertEqual(lg._finite_bound(huge, 0.16, 0.05, 1.0), 0.16)
        self.assertIsNone(ac._validated_bound_value("d_half_w", huge))
        self.assertIsNone(bc.side_ray_to_pt([1.0] * 5, 270, -1, -0.09, 0.168))
        self.assertIsNone(dgh.valid_rear_ray([1.0] * 5, 180))
        none_scan, bool_scan = [None] * 360, [True] * 360
        for bad in (none_scan, bool_scan):
            self.assertEqual(br.BumperRecoveryMixin._min_lidar_sector(bad, -18, 18), 0.0)
            self.assertIsNone(br.BumperRecoveryMixin._valid_side_ray(bad, 270))
            self.assertFalse(bs.BumperSensorsMixin._ray_tight_front_corner(bad[0], 0, 0.0, 0.0, 0.17, 0.25))
            self.assertEqual(bsh.scan_sector_vals(bad, 0), (0.0, 0.0))
            self.assertFalse(dch.valid_fwd_range(bad[0]))
            self.assertIsNone(dg.measure_dock_from_scan(bad))
            self.assertEqual(ac._ranges_to_lds_pts(bad), [])
            self.assertEqual(ac._segment_runs(bad, 0.14, 5.0), [])
            self.assertIsNone(fpf._valid_range(bad[0], 0.14, 5.0))
        ctrl = dc.DockControllerMixin.__new__(dc.DockControllerMixin)
        ctrl.last_ranges = bool_scan
        self.assertEqual(ctrl._sector_ranges(-10, 10), [])
        self.assertIsNotNone(dgh.dock_side_pt_for_deg([0.70] * 360, 270))
        for bad_s in ("maybe", "flase", "disabled", "nope", "none", "invalid"):
            self.assertFalse(kch.coerce_kin_field("lds_is_cw", bad_s, False))
        with patch.dict(os.environ, {"NEATO_WALL_SENSOR": "left"}, clear=False):
            nk = kc._normalize_kinematics({"wall_sensor": "BOTH"})
            self.assertEqual(nk["wall_sensor"], "right")
            self.assertEqual(kc._normalize_kinematics({"wall_sensor": "LEFT"})["wall_sensor"], "left")
        self.assertLess(tr._runner_wall_clearance_m({"chassis_shape": "round", "chassis_radius_m": 0.08}), 0.15)
        self.assertLess(lrh.resolve_roi_clearances(0.08, None, None, None)[0], 0.15)
        self.assertTrue(rb._safe_scan_float(huge) != rb._safe_scan_float(huge))
