# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Regression tests for Wave I (all v6 adversarial review findings)."""

import json
import os
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from ros_stubs import install_ros_stubs

install_ros_stubs()

import map_layers
import room_partition as rp
from driver import auto_calibrator as ac
from driver import dock_controller as dc
from driver import dock_geometry as dg
from driver import driver_services as ds
from driver import internal_http as ih
from driver import slam_2cm_feed as s2f
from web import config as wcfg
from web import nav2_manager_helpers as nmh
from web import paths as wp
from web import routes_control_helpers as rch
from web import routes_floors as rf
from web import standby_helpers as sh
from zones_manager import ZonesManager


class WaveIFirmwareTests(unittest.TestCase):
    def test_firmware_wall_side_side_graze_peel_away_geom2_and_side_brush_rearm(self):
        hdr = os.path.join(REPO_ROOT, "config", "comp", "nav2_tcp_bridge.h")
        with open(hdr, "r", encoding="utf-8") as fp:
            src = fp.read()
        self.assertIn("if (wall_sensor_side != 0 && bmask == (wall_sensor_side > 0 ? 1 : 8))", src)
        self.assertIn("bool peel_away = (wall_sensor_side != 0) && ((wall_sensor_side > 0) ? (w_t < w_cmd) : (w_t > w_cmd));", src)
        self.assertIn("d_half_w = clampf(v, 0.08f, 0.60f);", src)
        self.assertIn("corner_r = clampf(v, 0.0f, 0.50f);", src)
        self.assertIn("if (side_brush_rpm > 0) {\n          side_brush_rpm_seen = true;\n          if (!side_brush_host_disabled) cap_side_brush = true;\n        }", src)
        self.assertIn("if (cap_side_brush && desired_side_brush_pct > 0 && side_brush_stalled)", src)


class WaveIPortabilityTests(unittest.TestCase):
    def test_floor_switch_saves_old_pose_before_activating_new_floor(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            with patch.dict(os.environ, {"NEATO_DATA_DIR": td, "NEATO_HA_MIRROR_DIR": ""}):
                wp.ensure_floors_migrated(td)
                fl2 = wp.create_floor("Upstairs", data_dir=td)
                fp1 = wp.floor_paths("main_floor", td)
                fp2 = wp.floor_paths(fl2["id"], td)
                nmh.save_persisted_pose(fp2["last_pose_json"], [1.2, 2.3, 0.4])
                mgr = MagicMock(
                    stack_mode="standby", docking_active=False, calib_active=False,
                    last_amcl=[4.5, 6.7, 0.8], has_known_pose=True, error_state=None,
                    latest_status={"amcl": [4.5, 6.7, 0.8]}, _state_lock=threading.RLock(),
                )
                mgr.is_running.return_value = True
                mgr._default_status_fn = wcfg._default_status
                mgr.stop_stack.side_effect = lambda: nmh.apply_idle_mode(mgr, 0)
                mission = MagicMock()
                mission.get_status.return_value = {"state": "idle"}
                _body, code = rf.activate_floor_sync(mgr, mission, fl2["id"])
                self.assertEqual(code, 200)
                self.assertEqual(nmh.load_persisted_pose(fp1["last_pose_json"]), ([4.5, 6.7, 0.8], True))
                self.assertEqual(nmh.load_persisted_pose(fp2["last_pose_json"]), ([1.2, 2.3, 0.4], True))
                self.assertEqual(mgr.last_amcl, [1.2, 2.3, 0.4])
                self.assertIsNone(mgr._last_saved_pose)

    def test_divider_meta_validation_and_bounded_raster(self):
        self.assertFalse(rp._has_valid_meta({"resolution": 0.0, "origin": [0, 0]}))
        self.assertFalse(rp._has_valid_meta({"resolution": 0.05, "origin": [0]}))
        with tempfile.TemporaryDirectory() as td:
            zm = ZonesManager(os.path.join(td, "zones.json"))
            out = zm.add_divider([[0.0, 0.0], [1.0, 0.0]], {}, os.path.join(td, "missing.pgm"))
            self.assertEqual(len(out["cleaning_zones"]), 0)
            zm2 = ZonesManager(os.path.join(td, "zones.json"))
            self.assertEqual(len(zm2.get_all()["room_dividers"]), 1)

    def test_ha_mirror_hash_and_yaml_comments(self):
        with tempfile.TemporaryDirectory() as td:
            yml = os.path.join(td, "map.yaml")
            pgm = os.path.join(td, "map.pgm")
            Image.new("L", (10, 10), 254).save(pgm)
            with open(yml, "w", encoding="utf-8") as fp:
                fp.write("image: map.pgm\nresolution: 0.04 # meters\norigin: [-1.0, -2.0, 0.0] # m\n")
            self.assertEqual(map_layers._read_yaml_meta(yml), (0.04, -1.0, -2.0))
            d_hash = wp.compute_map_pair_sha256(td)
            self.assertEqual(len(d_hash), 64)
            wp.write_mirror_hash(td, td)
            self.assertEqual(wp._read_text_quiet(os.path.join(td, ".ha_mirror.sha256")), d_hash)

    def test_standby_negative_cache_zero_fuel_and_unavailable_reset(self):
        mgr = SimpleNamespace(_ha_standby_ts=None, standby_fuel_live=True, last_known_charging=1)
        with patch.object(wcfg, "SUPERVISOR_TOKEN", "tok"), \
             patch.object(wcfg, "BRIDGE_SWITCH", "switch.entryway_neato_vacuum_nav2_bridge"), \
             patch.object(wcfg, "_ha_entity_for", side_effect=lambda d, s, _e="": f"{d}.neato_vacuum_{s}"), \
             patch.object(wcfg, "_ha_get_state", side_effect=lambda eid: "unavailable"), \
             patch.object(wcfg, "calibrate_battery_pct", return_value=0.0):
            sh.refresh_standby_cache(mgr)
        self.assertFalse(mgr.standby_fuel_live)
        self.assertIsNone(mgr.last_known_charging)
        self.assertEqual(sh.parse_ha_float("0.0"), 0.0)

        with patch.object(wcfg, "SUPERVISOR_TOKEN", "tok"), \
             patch.dict(wcfg._HA_DEV_ENTITIES_CACHE, {"anchor": "", "ts": 0.0, "entities": []}, clear=True), \
             patch.object(wcfg, "supervisor_request", side_effect=RuntimeError("down")) as mr:
            self.assertEqual(wcfg._ha_device_entities("switch.custom_bridge"), [])
            self.assertEqual(wcfg._ha_device_entities("switch.custom_bridge"), [])
            self.assertEqual(mr.call_count, 1)

    def test_h_stop_failsafe_disengages_on_rpc_failure(self):
        mgr = MagicMock()
        mgr.is_running.return_value = True
        mgr.call_driver.return_value = {"success": False, "message": "timeout"}
        mission = MagicMock()
        res = rch._stop_with_failsafe(mgr, mission, lambda *_a: None, False)
        mission.cancel.assert_called_once()
        mgr.disengage.assert_called_once()
        self.assertTrue(res["disengaged"])


class WaveIVacuumTests(unittest.TestCase):
    def test_slam_2cm_feed_respects_left_and_none_wall_sensor(self):
        calls = []
        builder = SimpleNamespace(record_ir_sample=lambda *a, **kw: calls.append((a, kw)))
        ranges = [0.5] * 360
        ranges[90] = 0.85
        drv = SimpleNamespace(kinematics={"wall_sensor": "left", "d_half_w": 0.168}, wall_sensor_mm=120.0, lds_wall_gap_mm=40.0)
        s2f._forward_ir_sample(drv, builder, ranges, 1.0, 2.0, 0.0, None)
        self.assertEqual(calls[0][0][5], 0.85)
        self.assertEqual(calls[0][1]["wall_sensor"], "left")
        calls.clear()
        drv.kinematics = {"wall_sensor": "none"}
        s2f._forward_ir_sample(drv, builder, ranges, 1.0, 2.0, 0.0, None)
        self.assertEqual(calls, [])

    def test_dock_side_wall_err_rejects_opposite_wall_and_lds_min_m(self):
        ctrl = dc.DockControllerMixin.__new__(dc.DockControllerMixin)
        ctrl.dock_wall_side = "right"
        self.assertIsNone(ctrl._side_wall_err({"d_wall": 0.85, "wall_side": "left"}, True, 0.25))
        self.assertAlmostEqual(ctrl._side_wall_err({"d_wall": 0.35, "wall_side": "right"}, True, 0.25), 0.10)
        ranges = [0.18] * 360
        self.assertEqual(dg._collect_rear_pts(ranges, 175, 185, lds_min_m=0.22), [])

    def test_internal_http_rejects_origin_and_nan_and_accepts_disengaged_update(self):
        node = SimpleNamespace(engaged=False, last_known_amcl=[1.0, 1.0, 0.0])
        ih._seed_node_last_known_amcl(node, {"last_known_amcl": [0.0, 0.0, 0.0]})
        self.assertEqual(node.last_known_amcl, [1.0, 1.0, 0.0])
        ih._seed_node_last_known_amcl(node, {"last_known_amcl": [float("nan"), 1.0, 0.0]})
        self.assertEqual(node.last_known_amcl, [1.0, 1.0, 0.0])
        ih._seed_node_last_known_amcl(node, {"last_known_amcl": [2.0, 3.0, 0.5]})
        self.assertEqual(node.last_known_amcl, [2.0, 3.0, 0.5])

    def test_round_auto_cal_validates_before_radius_sync_and_on_dock_power(self):
        base = {"chassis_shape": "round", "chassis_radius_m": 0.168, "d_front_x": 0.168, "d_half_w": 0.168, "d_rear_r": 0.168, "corner_r": 0.168}
        cand = {**base, "d_front_x": 0.99}
        cal = ac.AutoCalibrator.__new__(ac.AutoCalibrator)
        cal._lock = threading.Lock()
        cal.result = cal.odom_scale_check = None
        cal.error = ""
        cal._set_state = lambda *_a, **_kw: None
        drv = SimpleNamespace(kinematics=base, motion_tracker=None)
        with patch.object(ac, "save_kinematics", side_effect=lambda d: d):
            res = cal._apply_and_persist_cal(drv, cand, base, None)
        self.assertAlmostEqual(res["saved"]["chassis_radius_m"], 0.168, places=3)

        seeded = []
        d2 = ds.DriverServicesMixin.__new__(ds.DriverServicesMixin)
        d2.ext_pwr, d2.vext_v = 0, 14.0
        d2._set_docked_seed_pose = lambda: seeded.append("dock")
        d2._set_undocked_seed_pose = lambda _s: seeded.append("undock")
        d2._seed_engage_pose([2.0, 2.0, 0.0])
        self.assertEqual(seeded, ["dock"])


if __name__ == "__main__":
    unittest.main()
