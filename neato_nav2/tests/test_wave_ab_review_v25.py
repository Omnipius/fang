# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Regression tests for Wave AB (v25 adversarial review fixes)."""

import asyncio
import math
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

_APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

import chassis_geom as cg
import driver.auto_calibrator_helpers as ach
import driver.bumper_context as bc
import driver.bumper_recovery as br
import driver.bumper_tap_actions_helpers as btah
import driver.chamfer_match as cm
import driver.corner_rotate as cr
import driver.dock_geometry as dg
import driver.dock_geometry_helpers as dgh
import driver.esp_transport as et
import driver.frontier_explorer_helpers as feh
import driver.remap_2cm_builder as r2b
import driver.robot_backend as rb
import kinematics_calibrator_helpers as kch
import launch_geom as lg
import map_yaml as my
import map_yaml_helpers as myh
import map_yaml_scalars as mys
import mqtt_bridge as mb
import mqtt_discovery as md
import neato_driver as nd
import web.mapping_mixin as mm
import web.mission_phases_helpers as mph
import web.routes_control as rc
import web.routes_map_helpers as rmh
import web.routes_zones as rz
import zones_manager as zm


class _StubMapMgr(mm.MappingManagerMixin):
    def __init__(self):
        self._proc_lock = MagicMock()
        self._proc_lock.__enter__ = lambda s: s
        self._proc_lock.__exit__ = lambda s, *a: False
        self._state_lock = MagicMock()
        self._state_lock.__enter__ = lambda s: s
        self._state_lock.__exit__ = lambda s, *a: False
        self.proc = object()
        self.stack_mode = "nav2"
        self.error_state = None
        self.logger = MagicMock()

    def stop_stack(self):
        pass


class TestWaveABFirmwareAndYaml(unittest.TestCase):
    def test_firmware_headers_safety_and_scaling(self):
        base = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "config", "comp", "nav2_bridge"))
        def _rd(name):
            with open(os.path.join(base, name), encoding="utf-8") as f:
                return f.read()
        h10, h20, h30, h35, h40 = (_rd("10_lds_tap_and_transport.h"), _rd("20_uart_and_sensors.h"), _rd("30_path_and_clearance.h"), _rd("35_motion_control.h"), _rd("40_tcp_protocol.h"))
        self.assertIn("!std::isfinite(v)", h10)
        self.assertIn("lds_ring_max_m()", h20)
        self.assertIn("lds_ring_max_m()", h30)
        self.assertIn("if (fx < 0.080f) fx = 0.080f;", h30)
        self.assertIn("d_half_w + 0.072f", h35)
        self.assertIn("turret_to_rear_m() + 0.09f", h20)
        self.assertIn("if (!std::isfinite(v))", h40)
        self.assertIn("std::isfinite(wb)", h40)
        self.assertIn("max_wall_mm", h10)

    def test_yaml_scalars_multiline_quote_and_negate(self):
        self.assertTrue(mys._needs_yaml_quote("0b101"))
        self.assertTrue(mys._needs_yaml_quote("12:34"))
        self.assertEqual(mys._expand_yaml_escapes("a\\\u2028b\\\u2029c"), "abc")
        lines_bs = ['foo: "abc\\', '\\"still open', 'closed"', 'image: real.pgm']
        self.assertEqual(myh._find_image_line_idxs(lines_bs, "", 0, len(lines_bs)), [3])
        lines_img = ['image: "part1', 'part2.pgm"', "resolution: 0.05"]
        out = myh._replace_image_lines(lines_img, "fixed.pgm")
        self.assertEqual(out, ["image: fixed.pgm", "resolution: 0.05"])
        self.assertEqual(my._parse_negate_val("y"), 1)
        self.assertEqual(my._parse_negate_val("n"), 0)
        with self.assertRaises(ValueError):
            my._parse_negate_num("2", "2")
        with self.assertRaises(ValueError):
            my._parse_negate_num("1e308", "1e308")

    def test_launch_geom_sci_notation_multiline_and_short_lds(self):
        txt = "obstacle_min_range: 0.25e1 # keep\nraytrace_max_range: 1e1 # rt\n"
        self.assertIn("0.16 # keep", lg._replace_yaml_scalar_gt(txt, "obstacle_min_range", "0.16", 0.0))
        self.assertIn("4.00 # rt", lg._replace_yaml_scalar_lt(txt, "raytrace_max_range", "4.00", 20.0))
        sec = 'map_server:\n  yaml_filename: "p1\np2.yaml" # c\nother: 1\n'
        replaced = lg._replace_section_yaml_filename(sec, "map_server", "/tmp/m.yaml")
        self.assertNotIn("p2.yaml", replaced)
        self.assertIn('"/tmp/m.yaml" # c', replaced)
        nav = "footprint: \"[]\"\nlaser_min_range: 0.1\nlaser_max_range: 5.0\nraytrace_min_range: 0.1\nobstacle_min_range: 0.1\nraytrace_max_range: 4.5\nobstacle_max_range: 4.0\ninflation_radius: 0.2\n"
        out = lg._apply_nav2_overrides(nav, {"d_half_w": 0.16}, 0.16, 1.50)
        self.assertIn("raytrace_max_range: 1.00", out)
        self.assertIn("obstacle_max_range: 0.50", out)


class TestWaveABPortabilityAndControl(unittest.TestCase):
    def test_mapping_mixin_mqtt_zones_and_helpers(self):
        mgr = _StubMapMgr()
        mgr._handle_mapping_not_ready("exited", 10.0)
        self.assertEqual(mgr.stack_mode, "nav2")
        with patch.dict(os.environ, {"MQTT_HOST": "   ", "NEATO_MQTT_HOST": "broker.local"}, clear=False):
            self.assertEqual(mb.MqttBridge._env_pair("MQTT_HOST", "NEATO_MQTT_HOST"), "broker.local")
        with self.assertRaises(ValueError):
            mb.MqttBridge._parse_clean_zones_payload("null")
        with self.assertRaises(ValueError):
            mb.MqttBridge._parse_clean_zones_payload('"z1"')
        with self.assertRaises(ValueError):
            mb.MqttBridge._parse_clean_zones_payload("a{b}")
        disc = {}
        md._add_buttons(disc, "p", [], {}, {"cleaning_zones": [{"id": ""}, {"id": "k1"}]})
        self.assertIn("homeassistant/button/p/clean_k1/config", disc)
        md._add_zone_switches(disc, "p", [], {}, [{"bad": 1}], "keepout", "KO", "mdi:stop")
        with self.assertRaises(ValueError):
            zm._validate_zone_id("..")
        with self.assertRaises(ValueError):
            zm._validate_zone_id(".")
        self.assertEqual(rz._select_zones([{"no": 1}, {"id": "a"}], ["a"]), [{"id": "a"}])
        self.assertFalse(rmh.flag_on({"k": "bogus"}, "k", False))
        self.assertFalse(rmh.flag_on({"k": "0x0"}, "k", True))
        self.assertFalse(rmh.is_int_like(10**20))
        with tempfile.TemporaryDirectory() as td:
            z = zm.ZonesManager(os.path.join(td, "zones.json"))
            z.data["room_dividers"] = [{"no_id": True}, {"id": "d1", "points": [[0, 0], [1, 0]]}]
            z.data["keepout_zones"] = [{"id": "ko1"}]
            with self.assertRaises(ValueError):
                z.compile_keepout_mask({"width": 10, "height": 10, "resolution": 0.0, "origin": [0, 0, 0]}, os.path.join(td, "k.pgm"), os.path.join(td, "k.yaml"))
            res = z.compile_keepout_mask({"width": 10, "height": 10, "resolution": 0.05, "origin": [0, 0, 0]}, os.path.join(td, "k.pgm"), os.path.join(td, "k.yaml"))
            self.assertEqual(res["enabled_keepouts"], 0)

    def test_suction_preset_strips_internal_status(self):
        mgr = MagicMock()
        mgr.is_running.return_value = True
        mgr.call_driver.return_value = {"success": True, "preset": "eco", "_status": 200}
        with patch.object(rc.web, "json_response", create=True, side_effect=lambda payload, status=200: types.SimpleNamespace(body=str(payload).encode("utf-8"), status=status)):
            resp, err = asyncio.run(rc._apply_suction_preset_driver(mgr, "eco"))
        self.assertIsNone(err)
        self.assertNotIn(b"_status", resp.body)


class TestWaveABVacuumAndDriver(unittest.TestCase):
    def test_scans_calibration_driver_and_backend(self):
        self.assertEqual(br.BumperRecoveryMixin._min_lidar_sector([float("inf")] * 360, -5, 5), 0.0)
        self.assertEqual(br.BumperRecoveryMixin._min_lidar_sector([6.0] * 360, -5, 5), 9.9)
        self.assertEqual(br.BumperRecoveryMixin._min_lidar_sector([float("nan")] * 360, -5, 5), 0.0)
        owner = types.SimpleNamespace(lds_min_range_m=0.10, lds_max_range_m=8.0, _min_lidar_sector=MagicMock(return_value=1.0))
        self.assertEqual(btah.hazard_turn_sign(owner, [1.0] * 360), 1.0)
        owner._min_lidar_sector.assert_any_call([1.0] * 360, 20, 75, 0.10, 8.0)
        self.assertFalse(cr.CornerRotateMixin._rear_arc_valid(True, 0.1, 5.0))
        self.assertEqual(cr.CornerRotateMixin._rear_vals_min([None] * 360, 0.1, 5.0), 0.0)
        self.assertEqual(feh.valid_arc_min(None, 0, 10), 0.0)
        self.assertEqual(feh.valid_arc_min([True] * 360, 0, 10), 0.0)
        self.assertFalse(cm.ChamferMatchMixin._chamfer_ray_ok(None, 0, 0.1, 5.0, None))
        self.assertAlmostEqual(bc.side_ray_to_pt([0.25] * 360, 270, -1, 0.0, 0.168, ly_off=0.05)[1], 0.20, places=4)
        self.assertTrue(ach.right_ir_in_range(0.50, 100.0, d_half_w=0.30))
        self.assertIsNone(kch._coerce_blind_pair([float("inf"), 10]))
        self.assertEqual(kch._KIN_FLOAT_BOUNDS["turret_to_front_m"][0], 0.05)
        with patch.dict(os.environ, {"NEATO_MAX_LIN": "nan"}, clear=False):
            self.assertEqual(nd.NeatoDriver._env_clamped_float("NEATO_MAX_LIN", 0.22, 0.05, 1.0), 0.22)
        self.assertEqual(dg._rear_window(float("nan")), (115, 245))
        self.assertIsNotNone(dg._measure_rear_fallback([1.0] * 360, float("nan")))
        self.assertIsNotNone(dgh.right_wall_pt_for_deg([1.30] * 360, 315, 0.0))
        bld = r2b.Remap2cmBuilder()
        bld._classify_ir_hit = MagicMock()
        bld._record_ir_hit(0.0, 0.0, 0.0, 10.0, 100.0, 1.0, 0.168, wall_sensor="none")
        bld._classify_ir_hit.assert_not_called()
        esp = types.SimpleNamespace(side_brush_enabled=False)
        with patch.dict(os.environ, {"NEATO_SIDE_BRUSH_ENABLED": "false"}, clear=False):
            self.assertIs(et.EspTransportMixin._geom2_side_brush_arg(esp), False)
        drv = types.SimpleNamespace(sock=True, auto_mode=True, vacuum_on=False, _send_line=lambda line: False)
        be = rb.FangEsp32Backend(drv)
        ok, _ = be._set_esp_tool("vacuum_on", "#VAC 50", True, "on", "off")
        self.assertFalse(ok)
        self.assertFalse(drv.vacuum_on)
        self.assertEqual(mph.scaled_wp_clr(types.SimpleNamespace(), -0.018, 0.07, 0.15), 0.15)


if __name__ == "__main__":
    unittest.main()
