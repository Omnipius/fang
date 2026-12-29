# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""tests: rect chassis, multi-robot profiles, presets, tuning, manual calibration."""

import asyncio
import math
import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

REPO = pathlib.Path(__file__).resolve().parents[2]
APP_DIR = REPO / "cordysweeps" / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from aiohttp import web
import chassis_geom as cg
import robot_profiles as rp
from web import routes_robots as rr

class _FakeReq:
    def __init__(self, body=None, match_info=None):
        self._body = body
        self.match_info = match_info or {}

    async def json(self):
        return {} if self._body is None else self._body

class TestRobotProfilesAndRectChassis(unittest.TestCase):
    def test_rect_shape_aliases_and_clearance(self):
        for alias in ("rect", "square", "rectangle", "RECT"):
            self.assertEqual(cg.normalize_chassis_shape({"chassis_shape": alias}), "rect")
 # Inside center, on front face, outside rear corner
        self.assertLess(cg.chassis_point_clearance(0.0, 0.0, 0.165, 0.165, 0.0, shape="rect", corner_r=0.02, d_rear_r=0.165), -0.1)
        self.assertAlmostEqual(cg.chassis_point_clearance(0.165, 0.0, 0.165, 0.165, 0.0, shape="rect", corner_r=0.02, d_rear_r=0.165), 0.0, places=4)
        self.assertGreater(cg.chassis_point_clearance(-0.20, 0.0, 0.165, 0.165, 0.0, shape="rect", corner_r=0.02, d_rear_r=0.165), 0.03)
        pts = cg.chassis_perimeter_points(0.165, 0.165, 0.165, shape="rect", corner_r=0.025)
        self.assertGreaterEqual(len(pts), 12)
        kin = {"chassis_shape": "rect", "d_front_x": 0.165, "d_half_w": 0.165, "d_rear_r": 0.185, "corner_r": 0.02}
        self.assertGreater(cg.chassis_swing_radius_m(kin), 0.22)
        self.assertGreater(cg.chassis_corner_radius_m(kin), 0.20)

class TestRobotProfilesAndRectChassis(unittest.TestCase):
    def test_seed_crud_activate_and_guards(self):
        with tempfile.TemporaryDirectory() as td:
            listing = rp.list_robots(data_dir=td)
            self.assertEqual(listing["active_robot"], "default")
            self.assertEqual(len(listing["robots"]), 1)
            self.assertGreaterEqual(len(listing["models"]), 6)
            self.assertGreaterEqual(len(listing["tuning_schema"]), 10)
            with self.assertRaises(RuntimeError):
                rp.delete_robot("default", data_dir=td)

            r2 = rp.create_robot({"name": "Upstairs Bot", "model": "generic_round", "host": "10.0.0.5", "port": 9101, "default_floor": "upstairs"}, data_dir=td)
            self.assertEqual(r2["model"], "generic_round")
            self.assertEqual(r2["default_floor"], "upstairs")
            upd = rp.update_robot(r2["id"], {"name": "Upstairs Round", "port": 9102}, data_dir=td)
            self.assertEqual(upd["name"], "Upstairs Round")
            self.assertEqual(upd["port"], 9102)
            with self.assertRaises(ValueError):
                rp.create_robot({"name": "", "host": "x"}, data_dir=td)
            with self.assertRaises(ValueError):
                rp.create_robot({"name": "Bad Port", "host": "x", "port": 70000}, data_dir=td)

            act = rp.activate_robot(r2["id"], data_dir=td, persist_kin=False)
            self.assertEqual(act["id"], r2["id"])
            with self.assertRaises(RuntimeError):
                rp.delete_robot(r2["id"], data_dir=td)
            rp.activate_robot("default", data_dir=td, persist_kin=False)
            rp.delete_robot(r2["id"], data_dir=td)
            self.assertEqual(len(rp.list_robots(data_dir=td)["robots"]), 1)

    def test_tuning_clamp_single_reset_and_full_reset(self):
        with tempfile.TemporaryDirectory() as td:
            r = rp.create_robot({"name": "Rect Bot", "model": "generic_rect", "host": "10.0.0.9"}, data_dir=td)
            t = rp.update_robot_tuning(r["id"], {"lane_spacing_m": 0.99, "max_linear_vel": 0.31, "suction_preset": "turbo", "side_brush_enabled": False}, data_dir=td)
            self.assertEqual(t["lane_spacing_m"], 0.35)
            self.assertEqual(t["max_linear_vel"], 0.31)
            self.assertEqual(t["suction_preset"], "turbo")
            self.assertFalse(t["side_brush_enabled"])
            t2 = rp.reset_robot_tuning(r["id"], key="lane_spacing_m", data_dir=td)
            self.assertEqual(t2["lane_spacing_m"], 0.18)
            self.assertEqual(t2["max_linear_vel"], 0.31)
            t3 = rp.reset_robot_tuning(r["id"], data_dir=td)
            self.assertEqual(t3["max_linear_vel"], 0.20)
            self.assertTrue(t3["side_brush_enabled"])
            with self.assertRaises(ValueError):
                rp.reset_robot_tuning(r["id"], key="no_such_key", data_dir=td)

    def test_manual_and_preset_kinematics(self):
        with tempfile.TemporaryDirectory() as td:
            kp = str(pathlib.Path(td) / "kinematics.json")
            with patch.object(rp, "load_kinematics", return_value=dict(rp.DEFAULT_KINEMATICS)), \
                 patch.object(rp, "save_kinematics", side_effect=lambda d, **_kw: dict(d)):
                saved = rp.apply_manual_kinematics({"chassis_shape": "rect", "wheel_base_m": 0.26, "d_front_x": 0.17, "d_rear_r": 0.19, "laser_x_offset": -0.05}, data_dir=td)
                self.assertEqual(saved["chassis_shape"], "rect")
                self.assertAlmostEqual(saved["wheel_base_m"], 0.26)
                self.assertAlmostEqual(saved["turret_to_front_m"], 0.22, places=3)
                mid, preset_kin = rp.apply_preset_kinematics("generic_round", data_dir=td)
                self.assertEqual(mid, "generic_round")
                self.assertEqual(preset_kin["chassis_shape"], "round")
            self.assertTrue(kp)

class TestRobotProfilesAndRectChassisRoutes(unittest.TestCase):
    def test_robot_routes_end_to_end(self):
        mgr = SimpleNamespace(suction_preset="normal", stack_mode="standby", docking_active=False, calib_active=False, is_running=lambda: False)
        cal = SimpleNamespace(active=False, robot_host="old", robot_port=9100, bridge_switch_entity="", get_status=lambda: {"active": False})
        routes = []
        fake_router = SimpleNamespace(
            add_get=lambda p, h: routes.append(("GET", p)),
            add_post=lambda p, h: routes.append(("POST", p)),
            add_patch=lambda p, h: routes.append(("PATCH", p)),
            add_delete=lambda p, h: routes.append(("DELETE", p)),
        )
        rr.register_robot_routes(SimpleNamespace(router=fake_router), mgr, None, cal)
        self.assertEqual(len(routes), 10)

        with tempfile.TemporaryDirectory() as td, \
             patch.dict("os.environ", {"NEATO_DATA_DIR": td}), \
             patch.object(rr.web, "json_response", create=True, side_effect=lambda payload, status=200: SimpleNamespace(status=status, payload=payload)), \
             patch.object(rp, "save_kinematics", side_effect=lambda d, **_kw: dict(d)), \
             patch.object(rp, "load_kinematics", side_effect=lambda **_kw: dict(rp.DEFAULT_KINEMATICS)):
            async def _run():
                r_list = await rr._h_robots_list(mgr, _FakeReq())
                self.assertEqual(r_list.status, 200)
                r_add = await rr._h_robots_create(mgr, _FakeReq({"name": "Downstairs", "model": "generic_round", "host": "10.0.0.8"}))
                self.assertEqual(r_add.status, 200)
                r_upd = await rr._h_robots_update(mgr, None, cal, _FakeReq({"port": 9105}, {"id": "downstairs"}))
                self.assertEqual(r_upd.status, 200)
                r_tun = await rr._h_tuning_update(mgr, _FakeReq({"suction_preset": "eco"}, {"id": "default"}))
                self.assertEqual(r_tun.status, 200)
                self.assertEqual(mgr.suction_preset, "eco")
                r_rst = await rr._h_tuning_reset(mgr, _FakeReq({"key": "suction_preset"}, {"id": "default"}))
                self.assertEqual(r_rst.status, 200)
                self.assertEqual(mgr.suction_preset, "normal")
                r_man = await rr._h_calib_manual(mgr, None, cal, _FakeReq({"chassis_shape": "rect", "wheel_base_m": 0.255}))
                self.assertEqual(r_man.status, 200)
                r_pre = await rr._h_calib_preset(mgr, None, cal, _FakeReq({"model": "generic_round"}))
                self.assertEqual(r_pre.status, 200)
                r_act = await rr._h_robots_activate(mgr, None, cal, _FakeReq({"switch_floor": False}, {"id": "downstairs"}))
                self.assertEqual(r_act.status, 200)
                self.assertEqual(cal.robot_host, "10.0.0.8")
                r_del_act = await rr._h_robots_delete(mgr, None, _FakeReq(match_info={"id": "downstairs"}))
                self.assertEqual(r_del_act.status, 409)
                r_del = await rr._h_robots_delete(mgr, None, _FakeReq(match_info={"id": "default"}))
                self.assertEqual(r_del.status, 200)
                cal.active = True
                r_busy = await rr._h_calib_manual(mgr, None, cal, _FakeReq({"wheel_base_m": 0.25}))
                self.assertEqual(r_busy.status, 409)

            asyncio.run(_run())


class TestProfileHelpersAndStandbyCache(unittest.TestCase):
    def test_active_target_override_and_sync_kinematics(self):
        import robot_profiles_helpers as rph
        with tempfile.TemporaryDirectory() as td, patch.dict("os.environ", {"NEATO_DATA_DIR": td}):
            self.assertEqual(rph.active_target_override(None, data_dir=td), (None, None, None))
            self.assertFalse(rph.is_non_default_active_robot(data_dir=td))
            synced = SimpleNamespace(_robot_target_synced=True, robot_host="10.9.9.9", robot_port=9200, bridge_switch_entity="switch.x")
            self.assertEqual(rph.active_target_override(synced, data_dir=td), ("10.9.9.9", 9200, "switch.x"))
            r2 = rp.create_robot({"name": "Upstairs", "model": "generic_round", "host": "10.0.0.4", "port": 9104}, data_dir=td)
            rp.activate_robot(r2["id"], data_dir=td, persist_kin=False)
            self.assertTrue(rph.is_non_default_active_robot(data_dir=td))
            self.assertEqual(rph.active_target_override(None, data_dir=td), ("10.0.0.4", 9104, ""))
            synced_r = rp.sync_active_robot_kinematics({"wheel_base_m": 0.26, "chassis_shape": "round"}, model="generic_rect", data_dir=td)
            self.assertEqual(synced_r["model"], "generic_rect")
            (pathlib.Path(td) / "robots.json").write_text("{bad", encoding="utf-8")
            self.assertEqual(rph.active_target_override(None, data_dir=td), (None, None, None))
            self.assertFalse(rph.is_non_default_active_robot(data_dir=td))

    def test_standby_tcp_poll_due_and_refresh_cache(self):
        from web import standby_helpers as sh
        mgr = SimpleNamespace(_robot_target_synced=True, robot_host="10.0.0.5", robot_port=9100, bridge_switch_entity="", _ha_standby_ts=None, _tcp_standby_ts=None)
        with tempfile.TemporaryDirectory() as td, \
             patch.dict("os.environ", {"NEATO_DATA_DIR": td, "NEATO_STANDBY_TCP_POLL": "1"}), \
             patch("web.config.SUPERVISOR_TOKEN", ""):
            self.assertEqual(sh._standby_env_keys(True), ("", "", ""))
            self.assertTrue(sh._tcp_standby_poll_due(mgr, 100.0))
            mgr._tcp_standby_ts = 50.0
            self.assertFalse(sh._tcp_standby_poll_due(mgr, 100.0))
            mgr.robot_host = ""
            with patch("web.config.ROBOT_HOST", ""):
                self.assertFalse(sh._tcp_standby_poll_due(mgr, 500.0))
            mgr.robot_host, mgr._tcp_standby_ts = "10.0.0.5", None
            with patch.object(sh, "_ha_poll_ready", return_value=False), \
                 patch.object(sh, "_refresh_tcp_standby") as mock_tcp:
                sh.refresh_standby_cache(mgr)
                mock_tcp.assert_called_once()
            with patch.object(sh, "_ha_poll_ready", return_value=True), \
                 patch.object(sh, "_refresh_ha_locked") as mock_ha:
                sh.refresh_standby_cache(mgr)
                mock_ha.assert_called_once()
            sh._STANDBY_LOCK.acquire()
            try:
                with patch.object(sh, "_ha_poll_ready") as mock_ready:
                    sh.refresh_standby_cache(mgr)
                    mock_ready.assert_not_called()
            finally:
                sh._STANDBY_LOCK.release()

    def test_profile_coercion_and_validation_edge_cases(self):
        import robot_profiles_helpers as rph
        self.assertTrue(rph.coerce_bool_val("yes", False))
        self.assertFalse(rph.coerce_bool_val(123, False))
        int_spec = {"type": "int", "min": 10, "max": 50, "default": 20}
        self.assertEqual(rph.coerce_num_spec(int_spec, True), 20)
        self.assertEqual(rph.coerce_num_spec(int_spec, "oops"), 20)
        self.assertEqual(rph.coerce_num_spec(int_spec, float("inf")), 20)
        self.assertEqual(rph.coerce_num_spec(int_spec, 99), 50)
        for bad_port in (True, "abc", 0, 70000):
            with self.assertRaises(ValueError):
                rph.validate_robot_port(bad_port)
        self.assertEqual(rph.validate_default_floor(None), "")
        self.assertEqual(rph.validate_default_floor("  "), "")
        with self.assertRaises(ValueError):
            rph.validate_default_floor(42)
        with tempfile.TemporaryDirectory() as td:
            (pathlib.Path(td) / "floors.json").write_text('{"active_floor":"main_floor","floors":[{"id":"main_floor"}]}', encoding="utf-8")
            with self.assertRaises(ValueError):
                rph.validate_default_floor("missing_floor", data_dir=td)
            corrupt = pathlib.Path(td) / "robots.json"
            corrupt.write_text("{x", encoding="utf-8")
            bak = rph.backup_corrupt_file(str(corrupt))
            self.assertTrue(pathlib.Path(bak).is_file())
            bak2 = rph.backup_corrupt_file(str(corrupt))
            self.assertEqual(bak2, bak)
            self.assertEqual(len(list(pathlib.Path(td).glob("robots.json.corrupt.*"))), 1)
        self.assertFalse(rp._valid_raw_robots({"robots": [{"name": "MissingId"}]}))
        self.assertTrue(rp._valid_raw_robots({"robots": [{"id": "bot1"}]}))

    def test_battery_cal_inverted_bounds_and_floor_monotonic_restore(self):
        import battery_cal
        from web import routes_floors
        pct = battery_cal.calibrate_battery_pct(55.0, empty_raw=90.0, full_raw=50.0, profile="custom")
        self.assertEqual(pct, 50.0)
        mgr = SimpleNamespace(zones_version=9, meta={}, zones_mgr=None, last_amcl=[0, 0, 0], has_known_pose=False, last_preview={}, _last_pose_save_ts=0.0, _last_saved_pose=None, error_state=None, latest_status={})
        snap = ({}, None, [0, 0, 0], False, {}, 0.0, None, 3, None, True, "", False, None, None)
        routes_floors._restore_mgr_floor(mgr, snap)
        self.assertEqual(mgr.zones_version, 10)


if __name__ == "__main__":
    unittest.main()
