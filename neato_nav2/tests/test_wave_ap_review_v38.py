# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Wave AP tests covering all v38 adversarial critic backend and firmware fixes."""

import asyncio
import json
import pathlib
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
APP_DIR = REPO / "neato_nav2" / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import robot_profiles as rp
import robot_profiles_helpers as rph
import launch_geom as lg
import map_yaml as my
import launch_yaml_edit as lye
import kinematics_calibrator_helpers as kch
from planner import grid_routing as gr
from driver.bumper_sensors import BumperSensorsMixin
from driver.esp_transport import EspTransportMixin
from web import brush_guard as bg
from web import paths as wp
from web import routes_robots as rr
from web import routes_zones as rz
from web import standby_helpers as sh


class _FakeReq:
    def __init__(self, body=None, match_info=None, raw_error=False):
        self._body = body
        self.match_info = match_info or {}
        self._raw_error = raw_error

    async def json(self):
        if self._raw_error:
            raise ValueError("bad json")
        return {} if self._body is None else self._body


class TestWaveApFirmwareBundle(unittest.TestCase):
    def test_rect_shape_and_v4_v7_v8_v9_in_bundle(self):
        bundle = (REPO / "config" / "comp" / "nav2_tcp_bridge.h").read_text(encoding="utf-8")
        self.assertIn("inline bool chassis_is_rect = false;", bundle)
        self.assertIn("chassis_is_rect = (sh == 2);", bundle)
        self.assertIn("if (chassis_is_rect) {", bundle)
        self.assertIn("clear_aux_side_brush_cmds()", bundle)
        self.assertIn("pending_side_brush_disable", bundle)
        self.assertIn("if (auto_mode || passive_mode)", bundle)
        self.assertIn("} else if (stop_dist_mm <= 0) {", bundle)
        self.assertIn("has_active_clean_motor_cmd", bundle)
        self.assertIn("is_nonzero_wheel_cmd(cmd)", bundle)


class TestWaveApBackendFixes(unittest.TestCase):
    def test_s1_env_overrides_standby_target_and_brush_stall(self):
        robot = {
            "name": "Upstairs", "host": "10.1.2.3", "port": 9105,
            "bridge_switch_entity": "switch.up_nav2_bridge",
            "kinematics": {"chassis_shape": "rect"},
            "tuning": {"max_linear_vel": 0.25, "edge_linear_vel": 0.08, "stop_dist_mm": 0, "brush_stall_rpm": 320, "side_brush_enabled": True, "suction_preset": "turbo"},
        }
        env = rph.build_robot_env(robot)
        self.assertEqual(env["NEATO_HOST"], "10.1.2.3")
        self.assertEqual(env["NEATO_EDGE_LIN"], "0.08")
        self.assertEqual(env["NEATO_STOP_DIST_MM"], "0")
        self.assertEqual(env["NEATO_BRUSH_STALL_RPM"], "320")
        self.assertEqual(env["NEATO_SIDE_BRUSH_ENABLED"], "true")
        self.assertEqual(env["NEATO_CHASSIS_SHAPE"], "rect")

        mgr = SimpleNamespace(_robot_target_synced=True, robot_host="10.2.3.4", robot_port=9111, bridge_switch_entity="switch.alt_nav2_bridge")
        self.assertEqual(sh._effective_standby_target(mgr), ("10.2.3.4", 9111, "switch.alt_nav2_bridge"))
        with tempfile.TemporaryDirectory() as td, patch.dict("os.environ", {"NEATO_DATA_DIR": td}):
            rp.create_robot({"name": "StallBot", "model": "generic_round", "host": "10.0.0.2"}, data_dir=td)
            r2 = rp.list_robots(data_dir=td)["robots"][0]
            rp.update_robot_tuning(r2["id"], {"brush_stall_rpm": 275}, data_dir=td)
            self.assertEqual(bg._resolve_stall_rpm(None, 450), 275)
            self.assertEqual(bg._resolve_stall_rpm(600, 450), 600)

        # EspTransportMixin passes edge_linear_vel into format_geom2_command
        seen = {}
        tx = EspTransportMixin()
        tx.kinematics = dict(rp.DEFAULT_KINEMATICS)
        tx.max_linear_vel, tx.edge_linear_vel, tx.max_angular_vel = 0.22, 0.075, 0.75
        tx.lds_min_range_m, tx.lds_max_range_m, tx.cliff_sensor_mm = 0.16, 5.05, 80.0
        tx.bridge_caps = {"proto": 2}
        tx._handshake_cmd = lambda cmd, wait_s=1.0, expect="": (seen.setdefault("cmd", cmd), "#ACK GEOM2")[1]
        self.assertTrue(tx._try_send_geom2())
        self.assertIn("edge_v=0.075", seen["cmd"])

    def test_s3_plan_kwargs_converts_margins_to_radii(self):
        kin = {"chassis_shape": "d_shape", "d_half_w": 0.168}
        pk = rph.build_plan_kwargs({"lane_spacing_m": 0.19, "wall_clearance_m": 0.025, "edge_clearance_m": 0.020, "leg_clearance_m": 0.015}, kin)
        self.assertAlmostEqual(pk["lane_spacing_m"], 0.19)
        self.assertAlmostEqual(pk["wall_clearance_m"], 0.193, places=4)
        self.assertAlmostEqual(pk["edge_clearance_m"], 0.188, places=4)
        self.assertAlmostEqual(pk["leg_clearance_m"], 0.183, places=4)
        pk_ov = rph.build_plan_kwargs({"lane_spacing_m": 0.19}, kin, lane_override=0.22)
        self.assertAlmostEqual(pk_ov["lane_spacing_m"], 0.22)

    def test_s4_rect_geom2_footprint_routing_and_bumper(self):
        nk = {"wheel_base_m": 0.25, "d_front_x": 0.165, "d_half_w": 0.165, "d_rear_r": 0.165, "laser_x_offset": -0.05, "laser_y_offset": 0.0, "wall_sensor_zero_mm": 0.0, "chassis_shape": "rect", "corner_r": 0.025}
        f = kch.format_geom2_fields(nk, 0.20, 0.75, 0.16, 5.05)
        self.assertIn("shape=2", f)
        poly = lg.build_footprint_polygon(nk)
        self.assertEqual(len(poly), 12)
        poly_sharp = lg.build_footprint_polygon({**nk, "corner_r": 0.0})
        self.assertEqual(len(poly_sharp), 4)

        obs_dist = np.full((100, 100), 1.0, dtype=np.float32)
        calls = []
        with patch.object(gr, "d_shape_min_clearance_m", side_effect=lambda *a, **kw: (calls.append(kw.get("chassis_shape")), 0.5)[1]):
            gr._min_rot_clearance_m(0.0, 0.0, 0.0, 0.5, obs_dist, 0.05, -2.5, -2.5, 100, 100, 0.165, 0.165, 0.165, chassis_shape="rect", corner_r=0.025)
        self.assertTrue(calls and all(c == "rect" for c in calls))

        bm = BumperSensorsMixin()
        bm.kinematics = dict(nk)
        bm.last_ranges = [1.0] * 360
        bm._laser_offset = lambda: (-0.05, 0.0)
        bm.lds_min_range_m = 0.16
        with patch.object(bm, "_rotation_arc_hits", return_value=True) as mock_rot:
            self.assertTrue(bm._front_corner_tight(turn_rad=0.5))
            self.assertEqual(mock_rot.call_args.kwargs["shape"], "rect")
            self.assertAlmostEqual(mock_rot.call_args.kwargs["d_rear_r"], 0.165)

    def test_s6_h7_h8_h12_profiles_and_corrupt_guards(self):
        with tempfile.TemporaryDirectory() as td:
            # S6: preserve laser offsets on partial update and clear stale round corner_r
            base_d = dict(rp.DEFAULT_KINEMATICS, chassis_shape="d_shape", laser_x_offset=-0.081, laser_y_offset=0.005)
            upd = rp.normalize_kin_updates(base_d, {"wheel_base_m": 0.258})
            self.assertAlmostEqual(upd["laser_x_offset"], -0.081)
            self.assertAlmostEqual(upd["laser_y_offset"], 0.005)
            base_round = dict(rp.DEFAULT_KINEMATICS, chassis_shape="round", chassis_radius_m=0.175, corner_r=0.175)
            to_rect = rp.normalize_kin_updates(base_round, {"chassis_shape": "rect"})
            self.assertAlmostEqual(to_rect["corner_r"], 0.025)

            # H12: strict host and floor validation
            for bad_host in ("", "http://10.0.0.1", "bad host", "10.0.0.1\r\nX", "user@host", 123):
                with self.assertRaises(ValueError):
                    rph.validate_robot_host(bad_host)
            with self.assertRaises(ValueError):
                rph.validate_default_floor("bad floor/id", data_dir=td)

            # H8: model update syncs preset & _check_deletable checks resolved active entry
            r_x = rp.create_robot({"name": "BotX", "model": "neato_d3_d7", "host": "10.0.0.3"}, data_dir=td)
            upd_x = rp.update_robot(r_x["id"], {"model": "generic_round"}, data_dir=td)
            self.assertEqual(upd_x["kinematics"]["chassis_shape"], "round")
            with self.assertRaises(RuntimeError):
                rp._check_deletable({"active_robot": "missing", "robots": [{"id": "a"}, {"id": "b"}]}, "a")

            # H7: corrupt robots.json is backed up and NOT overwritten
            rp_file = pathlib.Path(td) / "robots.json"
            rp_file.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                rp.list_robots(data_dir=td)
            self.assertEqual(rp_file.read_text(encoding="utf-8"), "{not valid json")
            self.assertTrue(list(pathlib.Path(td).glob("robots.json.corrupt.*")))

            # H7: corrupt floors.json refuses mutation
            fl_file = pathlib.Path(td) / "floors.json"
            fl_file.write_text("{corrupt", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                wp.ensure_floors_migrated(td)
            self.assertEqual(fl_file.read_text(encoding="utf-8"), "{corrupt")

    def test_h13_map_yaml_multiline_flow_origin_and_launch_yaml_scan(self):
        with tempfile.TemporaryDirectory() as td:
            yp = pathlib.Path(td) / "map.yaml"
            yp.write_text("image: map.pgm\nresolution: 0.02\norigin: [\n  -2.5, # x\n  -3.5,\n  0.25\n]\n", encoding="utf-8")
            meta = my.parse_map_yaml(str(yp))
            self.assertEqual(meta["origin"], [-2.5, -3.5, 0.25])
            self.assertAlmostEqual(meta["origin_yaw"], 0.25)

        self.assertFalse(lye._body_has_hdr_params_flow('"ros__parameters: {"'))
        self.assertFalse(lye._body_has_hdr_params_flow("foo: bar # ros__parameters: {"))
        self.assertFalse(lye._body_has_hdr_params_flow("my_ros__parameters: {"))
        self.assertTrue(lye._body_has_hdr_params_flow("node: { ros__parameters: { a: 1 } }"))

    def test_s2_s5_s7_h10_u14_routes(self):
        driver_calls = []
        mqtt = SimpleNamespace(published=0)
        mqtt.publish_state = lambda: setattr(mqtt, "published", mqtt.published + 1)
        mgr = SimpleNamespace(
            suction_preset="normal", stack_mode="nav", docking_active=False, calib_active=False,
            mqtt_bridge=mqtt, is_running=lambda: True, stop_stack=MagicMock(),
            call_driver=lambda m, p, d=None, t=5.0: (driver_calls.append((m, p, d)), {"success": True})[1],
        )
        cal = SimpleNamespace(
            active=False, lock=threading.Lock(), draft={"x": 1},
            robot_host="old", robot_port=9100, bridge_switch_entity="",
            apply_draft=lambda: dict(rp.DEFAULT_KINEMATICS),
            get_status=lambda: {"active": False},
        )
        with tempfile.TemporaryDirectory() as td, \
             patch.dict("os.environ", {"NEATO_DATA_DIR": td}), \
             patch.object(rr.web, "json_response", create=True, side_effect=lambda payload, status=200: SimpleNamespace(status=status, payload=payload)), \
             patch.object(rp, "save_kinematics", side_effect=lambda d: dict(d)), \
             patch.object(rp, "load_kinematics", return_value=dict(rp.DEFAULT_KINEMATICS)):
            async def _run():
                await rr._h_robots_create(mgr, _FakeReq({"name": "R2", "model": "generic_round", "host": "10.0.0.8"}))
                # U14: GET tuning returns model_defaults
                tget = await rr._h_tuning_get(mgr, _FakeReq(match_info={"id": "r2"}))
                self.assertEqual(tget.payload["model_defaults"]["lane_spacing_m"], 0.14)
                # H10: explicit empty key rejected
                trst_bad = await rr._h_tuning_reset(mgr, _FakeReq({"key": ""}, {"id": "default"}))
                self.assertEqual(trst_bad.status, 400)
                # S7: suction_preset forwards to running driver + MQTT
                tupd = await rr._h_tuning_update(mgr, _FakeReq({"suction_preset": "turbo"}, {"id": "default"}))
                self.assertEqual(tupd.status, 200)
                self.assertIn(("POST", "/internal/suction_preset", {"preset": "turbo"}), driver_calls)
                self.assertGreaterEqual(mqtt.published, 1)
                # S5: calib manual blocked while stack running
                cman_busy = await rr._h_calib_manual(mgr, None, cal, _FakeReq({"wheel_base_m": 0.25}))
                self.assertEqual(cman_busy.status, 409)
                # S2: bad JSON and non-bool switch_floor rejected
                ract_badj = await rr._h_robots_activate(mgr, None, cal, _FakeReq(match_info={"id": "r2"}, raw_error=True))
                self.assertEqual(ract_badj.status, 400)
                ract_badb = await rr._h_robots_activate(mgr, None, cal, _FakeReq({"switch_floor": "yes"}, {"id": "r2"}))
                self.assertEqual(ract_badb.status, 400)
                # S2: valid activate stops running stack
                ract_ok = await rr._h_robots_activate(mgr, None, cal, _FakeReq({"switch_floor": False}, {"id": "r2"}))
                self.assertEqual(ract_ok.status, 200)
                mgr.stop_stack.assert_called_once()
                # S5: calib reset resets to active robot's model preset (generic_round)
                mgr.is_running = lambda: False
                saved_rst = rr.calib_reset_locked(mgr, None, cal)
                self.assertEqual(saved_rst["chassis_shape"], "round")
                self.assertEqual(cal.draft, {})

            asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
