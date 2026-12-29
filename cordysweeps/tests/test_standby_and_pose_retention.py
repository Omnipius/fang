# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for HA device-sibling standby telemetry and persistent pose retention."""

import json
import os
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from ros_stubs import install_ros_stubs

install_ros_stubs()

from driver import driver_services as ds
from driver import internal_http as ih
from web import config as wcfg
from web import nav2_manager_helpers as nmh
from web import routes_control_helpers as rch
from web import routes_floors as rf


def _make_pose_mgr():
    return SimpleNamespace(
        _state_lock=threading.RLock(),
        error_state=None,
        last_amcl=[0.0, 0.0, 0.0],
        has_known_pose=False,
        latest_status={"amcl": [0.0, 0.0, 0.0]},
        latest_scan=[],
        stack_mode="standby",
        nav_state="standby",
        last_activity_ts=0.0,
        _state_cache_val=None,
        _state_cache_ts=0.0,
        _default_status_fn=wcfg._default_status,
    )


class StandbySiblingLookupTests(unittest.TestCase):
    def test_device_sibling_resolution_and_cache(self):
        siblings = json.dumps([
            "switch.entryway_neato_vacuum_nav2_bridge",
            "sensor.neato_vacuum_fuel_percent",
            "binary_sensor.neato_vacuum_ext_power_present",
            "binary_sensor.neato_vacuum_charging_active",
            "button.neato_vacuum_clear_errors",
        ])
        with patch.object(wcfg, "SUPERVISOR_TOKEN", "tok"), \
             patch.object(wcfg, "BRIDGE_SWITCH", "switch.entryway_neato_vacuum_nav2_bridge"), \
             patch.dict(wcfg._HA_DEV_ENTITIES_CACHE, {"anchor": "", "ts": 0.0, "entities": []}, clear=True), \
             patch.object(wcfg, "supervisor_request", return_value=(200, siblings)) as mock_req, \
             patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NEATO_HA_FUEL_ENTITY", None)
            os.environ.pop("NEATO_ENTITY_FUEL_SENSOR", None)
            self.assertEqual(wcfg._ha_entity_for("sensor", "fuel_percent"), "sensor.neato_vacuum_fuel_percent")
            self.assertEqual(wcfg._ha_entity_for("binary_sensor", "charging_active"), "binary_sensor.neato_vacuum_charging_active")
            self.assertEqual(wcfg._ha_entity_for("button", "clear_errors"), "button.neato_vacuum_clear_errors")
            self.assertEqual(mock_req.call_count, 1)

    def test_standby_cache_calibrates_fuel_and_records_charging(self):
        mgr = SimpleNamespace(_ha_standby_ts=0.0)
        states = {
            "sensor.neato_vacuum_fuel_percent": "80.0",
            "binary_sensor.neato_vacuum_ext_power_present": "on",
            "binary_sensor.neato_vacuum_charging_active": "on",
        }
        with patch.object(wcfg, "SUPERVISOR_TOKEN", "tok"), \
             patch.object(wcfg, "BRIDGE_SWITCH", "switch.entryway_neato_vacuum_nav2_bridge"), \
             patch.object(wcfg, "_ha_entity_for", side_effect=lambda d, s, _e="": f"{d}.neato_vacuum_{s}"), \
             patch.object(wcfg, "_ha_get_state", side_effect=lambda eid: states.get(eid, "")), \
             patch.object(wcfg, "calibrate_battery_pct", return_value=74.5):
            rch._refresh_ha_standby_cache(mgr)
        self.assertEqual(mgr.last_known_raw_fuel_pct, 80.0)
        self.assertEqual(mgr.last_known_fuel_pct, 74.5)
        self.assertEqual(mgr.last_known_ext_pwr, 1)
        self.assertEqual(mgr.last_known_charging, 1)
        self.assertTrue(mgr.standby_fuel_live)


class PoseRetentionTests(unittest.TestCase):
    def test_persist_and_load_pose_with_error_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "last_pose.json")
            self.assertEqual(nmh.load_persisted_pose(p, {"pose": [1.5, -2.0, 0.4]}), ([1.5, -2.0, 0.4], True))
            self.assertEqual(nmh.load_persisted_pose(p, None), ([0.0, 0.0, 0.0], False))
            nmh.save_persisted_pose(p, [2.25, 3.5, 1.2])
            self.assertEqual(nmh.load_persisted_pose(p, {"pose": [9.0, 9.0, 0.0]}), ([2.25, 3.5, 1.2], True))

    def test_preserve_or_update_amcl_blocks_unengaged_origin(self):
        with tempfile.TemporaryDirectory() as td:
            with patch.dict(os.environ, {"NEATO_DATA_DIR": td}):
                mgr = _make_pose_mgr()
                nmh.preserve_or_update_amcl(mgr, {"engaged": True, "amcl": [3.2, 4.1, 0.5]}, 10.0)
                self.assertTrue(mgr.has_known_pose)
                self.assertEqual(mgr.last_amcl, [3.2, 4.1, 0.5])
                st = {"engaged": False, "amcl": [0.0, 0.0, 0.0]}
                nmh.preserve_or_update_amcl(mgr, st, 12.0)
                self.assertEqual(mgr.last_amcl, [3.2, 4.1, 0.5])
                self.assertEqual(st["amcl"], [3.2, 4.1, 0.5])
                nmh.apply_idle_mode(mgr, 1)
                self.assertEqual(mgr.latest_status["amcl"], [3.2, 4.1, 0.5])
                p = os.path.join(td, "maps", "last_pose.json")
                self.assertEqual(nmh.load_persisted_pose(p), ([3.2, 4.1, 0.5], True))

    def test_capture_fault_pose_and_floor_reset_restore(self):
        with tempfile.TemporaryDirectory() as td:
            with patch.dict(os.environ, {"NEATO_DATA_DIR": td}):
                mgr = _make_pose_mgr()
                nmh.capture_fault_pose(mgr, {"status": {"amcl": [1.1, 2.2, 0.3]}}, {"pose": [1.4, 2.5, 0.6]})
                self.assertEqual(mgr.last_amcl, [1.4, 2.5, 0.6])
                self.assertTrue(mgr.has_known_pose)
                p = os.path.join(td, "maps", "last_pose.json")
                rf._reset_floor_overlays(mgr, pose_path=p)
                self.assertEqual(mgr.last_amcl, [1.4, 2.5, 0.6])
                self.assertEqual(mgr.latest_status["amcl"], [1.4, 2.5, 0.6])

    def test_engage_seed_pose_preserves_near_origin_pose(self):
        node = MagicMock(engaged=False, last_known_amcl=None)
        node.srv_engage.return_value = SimpleNamespace(success=True, message="ok")
        fake_trig = SimpleNamespace(Request=lambda: SimpleNamespace(), Response=lambda: SimpleNamespace())
        with patch.object(ih, "Trigger", fake_trig):
            ih._handle_post(node, "/internal/engage", {"last_known_amcl": [0.25, 0.15, 0.3]})
        self.assertEqual(node.last_known_amcl, [0.25, 0.15, 0.3])

        calls = []
        drv = SimpleNamespace(
            dock_staging_x=0.48, dock_staging_y=0.0, dock_staging_yaw=0.0,
            _set_map_pose=lambda x, y, yaw: calls.append((x, y, yaw)),
        )
        ds.DriverServicesMixin._set_undocked_seed_pose(drv, [0.25, 0.15, 0.3])
        self.assertEqual(calls, [(0.25, 0.15, 0.3)])

    def test_external_power_snaps_standby_pose_to_dock_and_persists(self):
        with tempfile.TemporaryDirectory() as td:
            with patch.dict(os.environ, {"NEATO_DATA_DIR": td}):
                mgr = _make_pose_mgr()
                mgr.meta = {"has_real_map": True, "resolution": 0.05, "origin": [-5.0, -5.0, 0.0], "width": 200, "height": 200}
                mgr.last_amcl, mgr.has_known_pose = [2.4, -1.3, 1.1], True
                mgr.last_known_ext_pwr, mgr._ha_standby_ts = 1, 1e9
                st = {"engaged": False, "fuel_valid": False, "amcl": [2.4, -1.3, 1.1]}
                with patch("map_polish.compute_dock_meta", return_value={"x": 0.2, "y": -0.1, "yaw": 0.5}):
                    rch.resolve_standby_telemetry(mgr, st)
                    self.assertEqual(mgr.last_amcl, [0.2, -0.1, 0.5])
                    self.assertEqual(st["amcl"], [0.2, -0.1, 0.5])
                    # Subsequent polls at ext_pwr=1 do NOT clobber a manual Set Pose
                    mgr.last_amcl = [1.8, 0.7, 0.2]
                    rch.resolve_standby_telemetry(mgr, st)
                    self.assertEqual(mgr.last_amcl, [1.8, 0.7, 0.2])
                p = os.path.join(td, "maps", "last_pose.json")
                self.assertEqual(nmh.load_persisted_pose(p), ([0.2, -0.1, 0.5], True))

    def test_external_power_skips_dock_snap_without_dock_or_in_mapping_or_error(self):
        mgr = _make_pose_mgr()
        mgr.meta = {"has_real_map": True}
        mgr.last_amcl, mgr.has_known_pose = [2.4, -1.3, 1.1], True
        mgr.last_known_ext_pwr, mgr._ha_standby_ts = 1, 1e9
        with patch("map_polish.compute_dock_meta", return_value=None):
            rch.resolve_standby_telemetry(mgr, {"engaged": False, "fuel_valid": False, "amcl": [2.4, -1.3, 1.1]})
        self.assertEqual(mgr.last_amcl, [2.4, -1.3, 1.1])
        mgr._dock_snap_ext_pwr, mgr.error_state = None, {"code": "E_STUCK"}
        with patch("map_polish.compute_dock_meta", return_value={"x": 0.0, "y": 0.0, "yaw": 0.0}):
            rch.resolve_standby_telemetry(mgr, {"engaged": False, "fuel_valid": False, "amcl": [2.4, -1.3, 1.1]})
        self.assertEqual(mgr.last_amcl, [2.4, -1.3, 1.1])
        mgr.error_state, mgr._dock_snap_ext_pwr, mgr.stack_mode = None, 0, "mapping"
        with patch("map_polish.compute_dock_meta", return_value={"x": 0.0, "y": 0.0, "yaw": 0.0}):
            rch.resolve_standby_telemetry(mgr, {"engaged": False, "fuel_valid": False, "amcl": [2.4, -1.3, 1.1]})
        self.assertEqual(mgr.last_amcl, [2.4, -1.3, 1.1])
        mgr.stack_mode, mgr.last_known_ext_pwr = "standby", 0
        with patch("map_polish.compute_dock_meta", return_value={"x": 0.0, "y": 0.0, "yaw": 0.0}):
            rch.resolve_standby_telemetry(mgr, {"engaged": False, "fuel_valid": False, "amcl": [2.4, -1.3, 1.1]})
        self.assertEqual(mgr.last_amcl, [2.4, -1.3, 1.1])

    def test_driver_ext_pwr_edge_debounces_and_checks_busy_maneuver(self):
        from driver.dock_controller_helpers import apply_telem_power_and_drops
        snaps = []
        node = SimpleNamespace(engaged=True, mode="auto", parallel_slam=False, busy_maneuver=None, wheel_drops=False, _engage_handshake_active=False, _goal_thread_alive=lambda: False, _set_docked_seed_pose=lambda: snaps.append(1))
        apply_telem_power_and_drops(node, False, 1, 0, 0.0)
        self.assertEqual(snaps, [])
        apply_telem_power_and_drops(node, False, 1, 0, 0.0)
        self.assertEqual(snaps, [1])
        apply_telem_power_and_drops(node, False, 0, 0, 0.0)
        node.busy_maneuver = "dock_backup"
        apply_telem_power_and_drops(node, False, 1, 0, 0.0)
        apply_telem_power_and_drops(node, False, 1, 0, 0.0)
        node.busy_maneuver = None
        apply_telem_power_and_drops(node, False, 0, 0, 0.0)
        apply_telem_power_and_drops(node, False, 1, 2, 0.0)
        apply_telem_power_and_drops(node, False, 1, 2, 0.0)
        self.assertEqual(snaps, [1])
        # Transient wheel drop or settling velocity while idle does not burn the snap
        apply_telem_power_and_drops(node, False, 0, 0, 0.0)
        apply_telem_power_and_drops(node, True, 1, 0, 0.0)
        apply_telem_power_and_drops(node, False, 1, 0, 0.05)
        self.assertEqual(snaps, [1])
        apply_telem_power_and_drops(node, False, 1, 0, 0.0)
        apply_telem_power_and_drops(node, False, 1, 0, 0.0)
        self.assertEqual(snaps, [1, 1])

    def test_unengaged_running_driver_ignores_default_ext_pwr_and_recharge_switch_guard(self):
        from web import mission_helpers_ops
        mgr = _make_pose_mgr()
        mgr.is_running = lambda: True
        mgr.last_known_ext_pwr, mgr._dock_snap_ext_pwr, mgr._ha_standby_ts = 1, 1, 1e9
        _fv, _lf, ep = rch.resolve_standby_telemetry(mgr, {"engaged": False, "passive_mapping": False, "ext_pwr": 0, "fuel_valid": False})
        self.assertEqual((ep, mgr.last_known_ext_pwr, mgr._dock_snap_ext_pwr), (1, 1, 1))
        runner = SimpleNamespace(cancel_ev=threading.Event(), mgr=SimpleNamespace(docking_active=False, calib_active=False, calibrator=None, _engage_handshake_active=False, stack_mode="standby", latest_status={"engaged": False}))
        self.assertTrue(mission_helpers_ops._recharge_can_turn_off_switch(runner))
        runner.cancel_ev.set()
        self.assertFalse(mission_helpers_ops._recharge_can_turn_off_switch(runner))
        runner.cancel_ev.clear()
        runner.mgr.latest_status["engaged"] = True
        self.assertFalse(mission_helpers_ops._recharge_can_turn_off_switch(runner))
        runner.mgr.latest_status["engaged"] = False
        runner.mgr.is_running = lambda: True
        self.assertFalse(mission_helpers_ops._recharge_mgr_idle_for_off(runner.mgr))
        with patch.object(mission_helpers_ops, "poll_charger_via_tcp") as poll_spy:
            self.assertIsNone(mission_helpers_ops._tcp_recharge_reading(runner, float, lambda x: x))
        poll_spy.assert_not_called()
        mgr._dock_snap_ext_pwr = 1
        rch.resolve_standby_telemetry(mgr, {"engaged": True, "ext_pwr": 0, "charging_active": True, "fuel_valid": False})
        self.assertEqual((mgr._dock_snap_ext_pwr, mgr.last_known_charging), (0, 1))
        rch.resolve_standby_telemetry(mgr, {"engaged": True, "ext_pwr": 0, "fuel_valid": False})
        self.assertEqual(mgr.last_known_charging, 0)
        from driver.odometry_tf import OdometryTfMixin
        st_obj = SimpleNamespace(engaged=False, auto_mode=False, busy_maneuver=None, passive_mapping=True, nav_state="mapping", odom_x=0.0, odom_y=0.0, odom_th=0.0, amcl_pose=[0.0, 0.0, 0.0], tf_map_odom=[0.0, 0.0, 0.0], fuel_pct=80.0, ext_pwr=0, vext_v=0.0, valid_rays=0, lds_hz=0.0, _scan_age_s=lambda: 0.0, vacuum_on=False, brush_on=False, vac_rpm=0, brush_rpm=0, wall_sensor_mm=0.0, wheel_drops=False, bumpers={}, esp_mode=0, esp_wp_idx=-1, uart_fault_active=False, uart_recoveries=0, last_event="", last_error="", _live_map_meta_dict=lambda: None)
        self.assertTrue(OdometryTfMixin.get_status_dict(st_obj)["passive_mapping"])

    def test_keepout_local_err_preserved_across_idle_and_mqtt_toggle(self):
        from web.nav2_manager import Nav2Manager
        nm = SimpleNamespace(keepout_sync_ok=True, keepout_sync_msg="", _keepout_sync_local_err=False)
        Nav2Manager._apply_standby_keepout_status(nm, {"skipped_corrupt": True})
        self.assertTrue(nm._keepout_sync_local_err)
        self.assertFalse(nm.keepout_sync_ok)
        mgr = SimpleNamespace(_state_lock=threading.Lock(), error_state=None, last_amcl=[0.0, 0.0, 0.0], has_known_pose=False, keepout_sync_ok=False, keepout_sync_msg="err", _keepout_sync_local_err=True, zones_mgr=SimpleNamespace(_corrupt_on_disk=False), _default_status_fn=lambda: {}, get_logger=lambda: MagicMock(), sync_keepout_mask=MagicMock(side_effect=OSError("disk full")))
        with patch.object(nmh, "maybe_persist_pose"):
            nmh.apply_idle_mode(mgr, 0)
        self.assertFalse(mgr.keepout_sync_ok)
        self.assertTrue(mgr._keepout_sync_local_err)
        rch._mqtt_sync_keepout_safe(mgr)
        self.assertFalse(mgr.keepout_sync_ok)
        self.assertTrue(mgr._keepout_sync_local_err)

    def test_tcp_standby_docking_guard_switch_off_callback_and_bridge_switch_fallback(self):
        from web import standby_helpers, mission_helpers_ops
        from web.nav2_manager import Nav2Manager
        mgr = SimpleNamespace(_engage_handshake_active=False, calib_active=False, calibrator=None, docking_active=True, stack_mode="standby", is_running=lambda: False)
        self.assertTrue(standby_helpers._tcp_session_busy(mgr))
        nm = SimpleNamespace(_engage_handshake_active=False, calib_active=False, calibrator=None, docking_active=False, stack_mode="standby", is_running=lambda: False)
        with patch.object(wcfg, "BRIDGE_SWITCH", "switch.default_nav2_bridge"):
            self.assertFalse(Nav2Manager._clear_via_tcp_standby(nm, None))
        sw_calls = []
        with patch.object(mission_helpers_ops, "_tcp_query_charger", side_effect=OSError("closed")), \
             patch("kinematics_calibrator_helpers.esphome_http_switch", side_effect=lambda _h, act: (sw_calls.append(act), True)[1]), \
             patch.object(mission_helpers_ops, "_tcp_query_with_retry", return_value={}):
            mission_helpers_ops.poll_charger_via_tcp("10.0.0.2", 9100, should_turn_off_fn=lambda: False)
        self.assertEqual(sw_calls, ["turn_on"])

    def test_floor_create_cleans_dir_on_seed_oserror(self):
        from web import paths
        with tempfile.TemporaryDirectory() as td:
            with patch.object(paths, "_seed_new_floor", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    paths.create_floor("Basement", data_dir=td)
            self.assertFalse(os.path.exists(os.path.join(td, "floors", "basement")))


if __name__ == "__main__":
    unittest.main()
