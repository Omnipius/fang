# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Regression tests for firmware interlocks, persistence atomicity, isolation, and UI API locks."""

import json
import os
import tempfile
import threading
import types
import unittest
from unittest.mock import MagicMock, patch

from driver import map_persistence
from robot_profiles_helpers import backup_corrupt_file, restore_kin_bytes, snapshot_kin_bytes, write_robots_and_kinematics
from web import nav2_manager_helpers, paths, routes_control_helpers, routes_floors, routes_map, routes_map_helpers, routes_robots, routes_zones, standby_helpers
from zones_manager import ZonesManager

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _read_fw(name: str) -> str:
    with open(os.path.join(REPO, "firmware", "esp32_bridge", "parts", name), encoding="utf-8") as fp:
        return fp.read()


class SafetyAndPersistenceContractTests(unittest.TestCase):
    def test_firmware_turret_bumper_aux_interlock_and_immediate_stop(self):
        t00 = _read_fw("00_header_and_types.h")
        t10 = _read_fw("10_lds_tap_and_transport.h")
        t20 = _read_fw("20_uart_and_sensors.h")
        t50 = _read_fw("50_scheduler_and_wifi.h")
        self.assertIn("inline bool auto_digital_polled = false;", t00)
        self.assertIn("inline bool auto_power_polled = false;", t00)
        self.assertIn("inline const char *aux_cmd_interlock_tag(", t10)
        self.assertIn("inline void clear_activating_aux()", t10)
        stop_fn = t10[t10.index("inline void stop_wheels_only("):t10.index("inline void soft_stop_wheels(")]
        self.assertNotIn("pending_stop_wheels = true;", stop_fn)
        self.assertIn("if (bmask & 48) return false;", t20)
        self.assertIn("clear_activating_aux();", t20)
        self.assertIn("clear_aux_wheel_cmds();", t20)
        self.assertIn("drain_aux_if_safe(uart, now_ms)", t50)
        self.assertIn("GetDigitalSensors", t50[t50.index("inline void run_passive_scheduler("):])

    def test_ros2_ext_scan_qos_fallback(self):
        import cordysweeps_driver as cd
        self.assertIsNotNone(cd.CordySweepsDriver._ext_scan_qos())

    def test_tier2_restore_blocked_on_dock_or_drop(self):
        from driver.esp_transport import EspTransportMixin
        obj = types.SimpleNamespace(ext_pwr=1, wheel_drops=False)
        self.assertTrue(EspTransportMixin._tier2_restore_blocked(obj))
        obj.ext_pwr, obj.wheel_drops = 0, True
        self.assertTrue(EspTransportMixin._tier2_restore_blocked(obj))
        obj.wheel_drops = False
        self.assertFalse(EspTransportMixin._tier2_restore_blocked(obj))

    def test_corrupt_floors_index_fails_closed_and_data_dir_isolated(self):
        with tempfile.TemporaryDirectory() as td:
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("NEATO_HA_MIRROR_DIR", None)
                self.assertEqual(paths.get_ha_mirror_dir(td), "")
                self.assertEqual(paths.get_ha_mirror_dir("/data"), "/homeassistant/neato_nav2")
            fp = os.path.join(td, "floors.json")
            with open(fp, "w", encoding="utf-8") as fh:
                fh.write("{bad json")
            with self.assertRaises(RuntimeError):
                paths.load_floors_index(td)

    def test_floor_switch_returns_409_on_corrupt_floors_index(self):
        with patch.object(routes_floors, "_floor_exists", side_effect=RuntimeError("floors.json is corrupt")):
            prev, err = routes_floors._resolve_floor_switch_prev("upstairs")
        self.assertIsNone(prev)
        self.assertEqual(err[1], 409)

    def test_corrupt_zones_skips_recompute_on_floor_and_map_refresh(self):
        with tempfile.TemporaryDirectory() as td:
            zp = os.path.join(td, "zones.json")
            with open(zp, "w", encoding="utf-8") as fh:
                fh.write("{corrupt")
            zm = ZonesManager(zp)
            self.assertTrue(zm._corrupt_on_disk)
            mgr = types.SimpleNamespace(zones_mgr=zm, meta={}, keepout_sync_ok=True, keepout_sync_msg="")
            routes_floors._maybe_recompute_floor_rooms(zm, {"map_pgm": ""}, {"has_real_map": True}, True)
            self.assertEqual(routes_map_helpers.safe_recompute_rooms(mgr, ""), [])
            self.assertFalse(mgr.keepout_sync_ok)

    def test_sync_keepout_aborts_if_floor_changes_mid_sync(self):
        zm = MagicMock()
        zm.compile_keepout_mask.return_value = {"enabled_keepouts": 1}
        mgr = types.SimpleNamespace(sync_lock=threading.Lock(), zones_mgr=zm, meta={}, keepout_sync_ok=True, keepout_sync_msg="", is_running=lambda: True, call_driver=MagicMock(), logger=MagicMock())
        seq = iter([{"floor_id": "a", "keepout_pgm": "a.pgm", "keepout_yaml": "a.yaml"}, {"floor_id": "b", "keepout_pgm": "b.pgm", "keepout_yaml": "b.yaml"}])
        res = nav2_manager_helpers.sync_keepout_mask_locked(mgr, lambda: next(seq))
        self.assertFalse(res["nav2_reload_ok"])
        mgr.call_driver.assert_not_called()

    def test_write_map_dir_rolls_back_all_four_on_failure(self):
        from PIL import Image
        import numpy as np
        with tempfile.TemporaryDirectory() as td:
            for name, val in (("map.pgm", 10), ("map_display.pgm", 20), ("map.raw.pgm", 30)):
                Image.fromarray(np.full((4, 4), val, dtype=np.uint8)).save(os.path.join(td, name))
            with open(os.path.join(td, "map.yaml"), "w", encoding="utf-8") as fh:
                fh.write("old_yaml\n")
            new_im = Image.fromarray(np.full((4, 4), 200, dtype=np.uint8))
            calls = []
            real_rep = os.replace
            def _fail_third(a, b):
                calls.append(b)
                if len(calls) == 3:
                    raise OSError("disk full")
                return real_rep(a, b)
            with patch.object(map_persistence.os, "replace", side_effect=_fail_third):
                with self.assertRaises(OSError):
                    map_persistence.write_map_dir(td, new_im, new_im, new_im, "new_yaml\n")
            with open(os.path.join(td, "map.yaml"), encoding="utf-8") as fh:
                self.assertEqual(fh.read(), "old_yaml\n")

    def test_restore_raw_copies_before_clearing_aux(self):
        order = []
        with tempfile.TemporaryDirectory() as td:
            rp = os.path.join(td, "map.raw.pgm")
            with open(rp, "wb") as fh:
                fh.write(b"raw")
            ap = {"maps_dir": td, "map_raw_pgm": rp, "map_pgm": os.path.join(td, "map.pgm"), "map_display_pgm": os.path.join(td, "map_display.pgm")}
            mgr = types.SimpleNamespace(meta={}, zones_mgr=MagicMock(), mqtt_bridge=None, is_running=lambda: False)
            with patch.object(routes_map, "_active_map_paths", return_value=ap), \
                 patch.object(routes_map, "_copy_map_atomic", side_effect=lambda *_a: order.append("copy")), \
                 patch.object(routes_map, "_clear_restored_aux", side_effect=lambda *_a: order.append("clear")), \
                 patch("map_layers.ensure_map_layers"), \
                 patch.object(routes_map, "_mirror_restored_layers"), \
                 patch.object(routes_map, "_remove_live_env_files"), \
                 patch.object(routes_map, "_refresh_after_map_change"):
                routes_map._do_map_restore_raw_impl(mgr)
        self.assertEqual(order, ["copy", "copy", "clear"])

    def test_paired_robots_and_kin_rollback_and_corrupt_backup_disambiguation(self):
        with tempfile.TemporaryDirectory() as td:
            rp = os.path.join(td, "robots.json")
            with open(rp, "w", encoding="utf-8") as fh:
                fh.write("{v1")
            b1 = backup_corrupt_file(rp)
            with open(rp, "w", encoding="utf-8") as fh:
                fh.write("{v2")
            b2 = backup_corrupt_file(rp)
            self.assertTrue(b1 and b2 and b1 != b2)
            with patch("robot_profiles_helpers.shutil.copy2", side_effect=OSError("ro")):
                with open(rp, "w", encoding="utf-8") as fh:
                    fh.write("{v3")
                self.assertEqual(backup_corrupt_file(rp), "")
            self.assertEqual(backup_corrupt_file(os.path.join(td, "missing.json")), "")
            kp = os.path.join(td, "kinematics.json")
            with open(kp, "wb") as fh:
                fh.write(b"old-kin")
            def _write_new_kin(k, path, mirror_path):
                with open(path, "wb") as kf:
                    kf.write(b"new-kin")
                return k
            with self.assertRaises(OSError):
                write_robots_and_kinematics(lambda *_a: (_ for _ in ()).throw(OSError("ro")), _write_new_kin, rp, {}, {}, td)
            with open(kp, "rb") as fh:
                self.assertEqual(fh.read(), b"old-kin")
            snap = snapshot_kin_bytes(td)
            restore_kin_bytes((os.path.join(td, "nonexist.json"), None))
            self.assertEqual(snap[1], b"old-kin")

    def test_corrupt_dock_cal_and_sensor_features_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            dp = os.path.join(td, "dock_calibration.json")
            with open(dp, "w", encoding="utf-8") as fh:
                fh.write("{bad")
            with self.assertRaises(RuntimeError):
                map_persistence.persist_dock_calibration(None, lambda _r: {}, cal_path=dp, dock_pose=(1.0, 2.0, 0.0))
            sf = os.path.join(td, "sensor_features.json")
            with open(sf, "w", encoding="utf-8") as fh:
                fh.write("{bad")
            node = types.SimpleNamespace(_session_overhang_obs=[(1.0, 2.0)], _session_ir_bias_obs=[], _session_passthrough_obs=[], _session_clean_poses=[])
            self.assertEqual(map_persistence.persist_remap_sensor_features(node, maps_dir=td), {})
            with open(sf, encoding="utf-8") as fh:
                self.assertEqual(fh.read(), "{bad")

    def test_standby_poll_discards_stale_generation(self):
        mgr = types.SimpleNamespace(_standby_gen=1, robot_host="10.0.0.2", robot_port=9100, bridge_switch_entity="", _robot_target_synced=True, last_known_fuel_pct=None, _tcp_standby_ts=None)
        def _fake_poll(*_a):
            routes_robots._reset_standby_cache(mgr)
            return {"FuelPercent": "88", "ExtPwrPresent": "1", "ChargingActive": "1"}
        with patch("web.mission_helpers_ops.poll_charger_via_tcp", side_effect=_fake_poll):
            standby_helpers._refresh_tcp_standby(mgr, 100.0)
        self.assertIsNone(mgr.last_known_fuel_pct)
        self.assertIsNone(mgr._tcp_standby_ts)

    def test_zones_snapshot_and_partial_poly_rename_preserve_toggle(self):
        with tempfile.TemporaryDirectory() as td:
            zm = ZonesManager(os.path.join(td, "zones.json"))
            added = zm.upsert_keepout({"name": "Rug", "enabled": False, "polygon": [[0, 0], [1, 0], [1, 1]]})
            zm.upsert_keepout({"id": added["id"], "name": "Rug Renamed"}, update_only=True)
            ko = zm.get_all()["keepout_zones"][0]
            self.assertEqual(ko["name"], "Rug Renamed")
            self.assertFalse(ko["enabled"])
            self.assertEqual(ko["polygon"], [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
            mgr = types.SimpleNamespace(zones_mgr=zm, zones_version=4)
            self.assertEqual(routes_zones.bump_zones_version(mgr), 5)
            snap = routes_zones.snapshot_zones_response(mgr)
            self.assertEqual(snap["zones_version"], 5)

    def test_auto_cal_start_busy_guards_and_calib_error_clear(self):
        mgr = types.SimpleNamespace(docking_active=False, stack_mode="mapping", is_running=lambda: False)
        cal = types.SimpleNamespace(active=False, draft={"wheel_base_m": 0.25}, error="old err", message="old msg")
        res = routes_control_helpers.do_auto_cal_start(mgr, None, cal)
        self.assertEqual(res["_status"], 409)
        cal.active = True
        self.assertEqual(routes_control_helpers.do_auto_cal_start(mgr, None, cal)["_status"], 409)
        routes_robots._clear_calib_draft(cal, "Reset ok")
        self.assertEqual(cal.draft, {})
        self.assertEqual(cal.error, "")
        self.assertEqual(cal.message, "Reset ok")


if __name__ == "__main__":
    unittest.main()
