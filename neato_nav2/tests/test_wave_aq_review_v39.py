# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Wave AQ tests covering all v39 adversarial critic firmware and backend fixes."""

import asyncio
import pathlib
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

REPO = pathlib.Path(__file__).resolve().parents[2]
APP_DIR = REPO / "neato_nav2" / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import robot_profiles as rp
import local_replan_helpers as lrh
import map_yaml as my
import launch_yaml_edit as lye
import web_status as ws
from driver.bumper_sensors import BumperSensorsMixin
from web import config as wcfg
from web import routes_robots as rr
from web import standby_helpers as sh
from web import transit_replan as tr


class _FakeReq:
    def __init__(self, body=None, match_info=None):
        self._body = body
        self.match_info = match_info or {}

    async def json(self):
        return {} if self._body is None else self._body


class TestWaveAqFirmwareBundle(unittest.TestCase):
    def test_v2_v4_v5_v6_v12_v13_in_bundle(self):
        bundle = (REPO / "config" / "comp" / "nav2_tcp_bridge.h").read_text(encoding="utf-8")
        self.assertIn("inline bool pending_side_brush_disable = false;", bundle)
        self.assertIn("clear_aux_side_brush_cmds()", bundle)
        self.assertNotIn("replace_or_queue_aux_side_brush", bundle)
        self.assertIn("bool is_nonzero_wheel_cmd(", bundle)
        self.assertIn("bool has_active_clean_motor_cmd(", bundle)
        self.assertIn("fminf(0.06f, edge_max_lin_vel_cfg)", bundle)
        self.assertIn("fminf(min_v_goal, prof_max_v)", bundle)
        self.assertIn("fminf(0.06f, prof_max_v)", bundle)
        self.assertIn("fminf(hx, half_w_eff) * 0.90f", bundle)
        self.assertIn("fmaxf(hypotf(d_front_x, d_half_w), hypotf(d_rear_r, d_half_w))", bundle)


class TestWaveAqBackendFixes(unittest.TestCase):
    def test_v10_blind_sectors_and_h7_preset_tuning(self):
        self.assertEqual(rp.get_model_preset("generic_round")["kinematics"]["blind_sectors_deg"], [])
        self.assertEqual(rp.get_model_preset("generic_rect")["kinematics"]["blind_sectors_deg"], [])
        self.assertEqual(rp.get_model_preset("custom")["kinematics"]["blind_sectors_deg"], [])
        with tempfile.TemporaryDirectory() as td, \
             patch.object(rp, "save_kinematics", side_effect=lambda d, **_kw: dict(d)):
            rp.apply_preset_kinematics("generic_round", data_dir=td)
            act = rp.get_active_robot(data_dir=td)
            self.assertEqual(act["tuning"]["lane_spacing_m"], 0.14)
            self.assertTrue(act["tuning"]["side_brush_enabled"])

    def test_h1_v1_floor_switch_tuple_failure_detection(self):
        self.assertEqual(rr._floor_switch_result(({"error": "Corrupt map"}, 500)), (True, "Corrupt map"))
        self.assertEqual(rr._floor_switch_result(({"success": True}, 200)), (False, ""))
        self.assertEqual(rr._floor_switch_result({"success": False, "message": "Nope"}), (True, "Nope"))
        self.assertEqual(rr._floor_switch_result(None), (False, ""))

    def test_h3_v8_ha_entity_and_standby_robot_switch_isolation(self):
        with patch.object(wcfg, "BRIDGE_SWITCH", "switch.bot1_nav2_bridge"), \
             patch.object(wcfg, "SUPERVISOR_TOKEN", ""), \
             patch.dict("os.environ", {"NEATO_HA_FUEL_ENTITY": "sensor.bot1_fuel"}):
            self.assertEqual(wcfg._ha_entity_for("sensor", "fuel_percent", "", bridge_switch="switch.bot2_nav2_bridge"), "sensor.bot2_fuel_percent")
            self.assertEqual(wcfg._ha_button_for("clear_errors", bridge_switch="switch.bot2_nav2_bridge"), "button.bot2_clear_errors")
            mgr2 = SimpleNamespace(_robot_target_synced=True, robot_host="10.0.0.2", robot_port=9100, bridge_switch_entity="")
            self.assertFalse(sh._has_ha_standby_target("", sw_overridden=True))
            self.assertEqual(sh._standby_sw_overridden(mgr2), ("", True))

    def test_h9_h10_h11_clearances_and_yaml(self):
        wc, ec, lc = lrh.resolve_roi_clearances(0.168, 0.180, 0.175, 0.174)
        self.assertAlmostEqual(wc, 0.180, places=4)
        self.assertAlmostEqual(ec, 0.175, places=4)
        self.assertAlmostEqual(lc, 0.174, places=4)
        runner = SimpleNamespace(_active_plan_kwargs={"wall_clearance_m": 0.18, "edge_clearance_m": 0.175, "leg_clearance_m": 0.174})
        self.assertEqual(tr._runner_clearance_kwargs(runner), runner._active_plan_kwargs)

        self.assertTrue(lye._body_has_hdr_params_flow("node: { tag: foo#bar, ros__parameters: { a: 1 } }"))
        self.assertTrue(lye._body_has_hdr_params_flow("node: { note: 'it''s', ros__parameters: { a: 1 } }"))
        with tempfile.TemporaryDirectory() as td:
            yp = pathlib.Path(td) / "map.yaml"
            yp.write_text("image: map.pgm\nresolution: 0.02\norigin: !!seq [\n  -1.5,\n  -2.5,\n  0.5\n]\n", encoding="utf-8")
            meta = my.parse_map_yaml(str(yp))
            self.assertEqual(meta["origin"], [-1.5, -2.5, 0.5])

    def test_v12_rect_rear_corner_reach_in_bumper(self):
        bm = BumperSensorsMixin()
        bm.kinematics = {"chassis_shape": "rect", "d_front_x": 0.15, "d_half_w": 0.25, "d_rear_r": 0.40}
        bm.last_ranges = [1.0] * 360
        bm._laser_offset = lambda: (0.0, 0.0)
        seen = {}
        bm._front_sector_tight_hits = lambda _r, _lx, _ly, _hw, eff: (seen.setdefault("front", eff), False)[1]
        bm._rear_sector_tight_hits = lambda _r, _lx, _ly, _hw, eff: (seen.setdefault("rear", eff), False)[1]
        bm._front_corner_tight(thresh_m=None, turn_rad=0.0)
        self.assertLess(seen["front"], 0.35)
        self.assertGreater(seen["rear"], 0.47)

    def test_h2_v7_mqtt_suction_validation_and_persist(self):
        logger = MagicMock()
        mgr = SimpleNamespace(suction_preset="normal", is_running=lambda: False, mqtt_bridge=None, get_logger=lambda: logger)
        with tempfile.TemporaryDirectory() as td, patch.dict("os.environ", {"NEATO_DATA_DIR": td}):
            rp.list_robots(data_dir=td)
            ws._set_suction_preset_mqtt(mgr, "invalid_mode")
            self.assertEqual(mgr.suction_preset, "normal")
            ws._set_suction_preset_mqtt(mgr, "Turbo")
            self.assertEqual(mgr.suction_preset, "turbo")
            self.assertEqual(rp.get_active_robot(data_dir=td)["tuning"]["suction_preset"], "turbo")

    def test_h5_h6_v3_v9_v14_route_guards_and_rollback(self):
        mgr = SimpleNamespace(
            suction_preset="normal", stack_mode="nav", docking_active=False, calib_active=False,
            last_known_fuel_pct=88.0, last_known_raw_fuel_pct=88.0, last_known_ext_pwr=1, last_known_charging=1,
            standby_fuel_live=True, _ha_standby_ts=123.0, _tcp_standby_ts=123.0,
            is_running=lambda: True, stop_stack=MagicMock(),
        )
        cal = SimpleNamespace(active=False, lock=threading.Lock(), draft={"fw": 0.1}, robot_host="old", robot_port=9100, bridge_switch_entity="", get_status=lambda: {"active": False})
        with tempfile.TemporaryDirectory() as td, \
             patch.dict("os.environ", {"NEATO_DATA_DIR": td}), \
             patch.object(rr.web, "json_response", create=True, side_effect=lambda payload, status=200: SimpleNamespace(status=status, payload=payload)), \
             patch.object(rp, "save_kinematics", side_effect=lambda d, **_kw: dict(d)):
            async def _run():
                await rr._h_robots_create(mgr, _FakeReq({"name": "R2", "model": "generic_round", "host": "10.0.0.8", "default_floor": "upstairs"}))
                # H5: activating nonexistent robot returns 404 WITHOUT stopping stack
                r404 = await rr._h_robots_activate(mgr, None, cal, _FakeReq({"switch_floor": False}, {"id": "missing"}))
                self.assertEqual(r404.status, 404)
                mgr.stop_stack.assert_not_called()
                # H6/V3: PATCH active robot target while running returns 409
                rupd_busy = await rr._h_robots_update(mgr, None, cal, _FakeReq({"host": "10.0.0.9"}, {"id": "default"}))
                self.assertEqual(rupd_busy.status, 409)
                # V14: calibrator.active blocks activate even if mgr.calib_active is False
                cal.active = True
                ract_cal = await rr._h_robots_activate(mgr, None, cal, _FakeReq({"switch_floor": False}, {"id": "r2"}))
                self.assertEqual(ract_cal.status, 409)
                cal.active = False
                # H1/V1 + V9 + H5: valid activate clears draft & standby cache; tuple floor failure rolls back
                mgr._robot_target_synced = True
                mgr.robot_host, mgr.robot_port, mgr.bridge_switch_entity = "old", 9100, ""
                with patch("web.paths.get_active_floor_id", return_value="main_floor"), \
                     patch("web.routes_robots._floor_exists", return_value=True), \
                     patch("web.routes_floors._activate_floor_locked", return_value=({"error": "bad floor"}, 500)):
                    r_fail = await rr._h_robots_activate(mgr, None, cal, _FakeReq({"switch_floor": True}, {"id": "r2"}))
                self.assertEqual(r_fail.status, 409)
                self.assertEqual(rp.get_active_robot(data_dir=td)["id"], "default")
                self.assertEqual(cal.draft, {"fw": 0.1})
                self.assertFalse(mgr.standby_fuel_live)
                self.assertIsNone(mgr.last_known_fuel_pct)

            asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
