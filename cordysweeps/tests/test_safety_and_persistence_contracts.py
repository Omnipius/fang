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
from robot_profiles_helpers import backup_corrupt_file, restore_kin_files, snapshot_kin_files, write_robots_and_kinematics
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
        self.assertIn("inline bool wait_interrupted_by_stop = false;", t00)
        self.assertIn("inline bool in_uart_rx_body = false;", t00)
        self.assertIn("inline uint32_t retract_hold_until_ms = 0;", t00)
        self.assertIn("inline const char *aux_cmd_interlock_tag(", t10)
        self.assertIn("inline void clear_activating_aux()", t10)
        self.assertIn("inline void clear_interlocked_cmd_state(", t10)
        self.assertIn("pending_clean_off_mask |= RAW_CLEAN_VAC;", t10)
        self.assertIn("bool is_stop_brake = (dL == 0 && dR == 0) || (dL == stop_dist_mm && dR == stop_dist_mm);", t10)
        self.assertIn("istarts_with_word", t10)
        self.assertIn('out = "SetMotor";', t10)
        stop_fn = t10[t10.index("inline void stop_wheels_only("):t10.index("inline void soft_stop_wheels(")]
        self.assertNotIn("pending_stop_wheels = true;", stop_fn)
        self.assertIn("!in_uart_rx_body && wait_state != WAIT_NONE", stop_fn)
        self.assertIn("UartRxBodyGuard _rx_guard;", t20)
        self.assertIn("bool seen_left_drop = false, seen_right_drop = false;", t20)
        self.assertIn("inline std::string ascii_lower_str(const std::string &s);", t10)
        self.assertIn("inline bool istarts_with_word(const std::string &cmd, const char *verb_lower);", t10)
        self.assertIn("inline void emit_frame(const std::string &msg);", t10)
        self.assertIn("if (both_drops_seen && !raw_drop)", t20)
        self.assertIn("if (ctrl_mode == MODE_IDLE && cliff_retract_hold_until_ms != 0 && ms_before(now_ms, cliff_retract_hold_until_ms)) return false;", t20)
        self.assertIn("if (bmask & 48) return false;", t20)
        self.assertIn("parse_passive_digital_sensors", t20)
        self.assertIn("if (vext_ok || ext_ok) auto_power_polled = true;", t20)
        self.assertIn("clear_activating_aux();", t20)
        self.assertIn("clear_aux_wheel_cmds();", t20)
        self.assertIn("drain_aux_if_safe(uart, now_ms)", t50)
        self.assertIn("pop_first_non_activating_aux", t50)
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
            snaps = snapshot_kin_files(td)
            self.assertTrue(snaps[0][1])
            self.assertEqual(snaps[0][2], b"old-kin")
            restore_kin_files([(os.path.join(td, "nonexist.json"), False, None)])
            with patch("builtins.open", side_effect=OSError("perm denied")):
                with self.assertRaises(OSError):
                    snapshot_kin_files(td)
            self.assertTrue(os.path.isfile(kp))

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
        def _fake_poll(*_a, **_kw):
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

    def test_auto_cal_start_lock_held_and_calib_apply_rlock_no_deadlock(self):
        from kinematics_calibrator import KinematicsCalibrator
        mgr = types.SimpleNamespace(docking_active=False, stack_mode="standby", is_running=lambda: False, _hot_nav_ready=lambda *_a, **_k: False)
        mgr.zones_mgr = MagicMock()
        mgr.meta = {}
        mgr._launch_nav_stack_locked = MagicMock()
        with patch("web.paths.active_paths", return_value={"keepout_pgm": "k.pgm", "keepout_yaml": "k.yaml"}):
            st, err = nav2_manager_helpers.prepare_nav_start_locked(mgr, _lock_held=True)
        self.assertEqual(st, "launched")
        self.assertIsNone(err)
        cal = KinematicsCalibrator("127.0.0.1", 9100, "", "")
        cal.message = "prev"
        cal.draft = {"wheel_base_m": 0.256}
        with patch.object(cal, "apply_draft", side_effect=lambda: (cal.lock.acquire(), cal.lock.release(), {"wheel_base_m": 0.256})[-1]), \
             patch.object(routes_robots, "get_active_robot", return_value={"id": "default"}), \
             patch.object(routes_robots, "sync_active_robot_kinematics", side_effect=RuntimeError("robots corrupt")), \
             patch("robot_profiles_helpers.snapshot_kin_files", return_value=[]), \
             patch("robot_profiles_helpers.restore_kin_files"):
            with self.assertRaises(RuntimeError):
                routes_robots.calib_apply_locked(None, None, cal)
        self.assertEqual(cal.error, "robots corrupt")
        self.assertEqual(cal.message, "prev")

    def test_poly_zone_rename_missing_raises_key_error_and_floor_precheck_blocks_switch(self):
        with tempfile.TemporaryDirectory() as td:
            zm = ZonesManager(os.path.join(td, "zones.json"))
            with self.assertRaises(KeyError):
                zm.upsert_keepout({"id": "gone", "name": "Ghost"}, update_only=True)
        mgr = types.SimpleNamespace(docking_active=False, stack_mode="standby", is_running=lambda: False)
        with patch.object(routes_robots, "robot_exists", return_value=True), \
             patch.object(routes_robots, "list_robots", return_value={"robots": [{"id": "r2", "default_floor": "upstairs"}]}), \
             patch.object(routes_robots, "_needs_floor_switch", side_effect=RuntimeError("floors.json is corrupt")), \
             patch.object(routes_robots, "activate_robot") as act_spy:
            with self.assertRaises(RuntimeError):
                routes_robots._activate_robot_locked(mgr, None, None, "r2", True)
        act_spy.assert_not_called()

    def test_tier2_handshake_clears_active_flag_and_blocks_unverified_restore(self):
        from driver.esp_transport import EspTransportMixin
        obj = types.SimpleNamespace(_engage_handshake_active=True, _tier2_sensors_verified=False, ext_pwr=0, wheel_drops=False, _last_disconnect_ts=0.0, engaged=True, auto_mode=True, passive_mapping=False, goal_cancel_ev=threading.Event(), edge_done_ev=threading.Event(), _close_sock_quiet=lambda: None, rx_stop_ev=threading.Event(), _should_spawn_passive_reconnect=lambda _w: False)
        EspTransportMixin._handle_disconnect(obj)
        self.assertFalse(obj._engage_handshake_active)
        self.assertTrue(EspTransportMixin._tier2_restore_blocked(obj))
        obj._tier2_sensors_verified = True; obj.goal_cancel_ev.clear()
        self.assertFalse(EspTransportMixin._tier2_restore_blocked(obj))

    def test_web_status_safe_floor_list_and_reset_overlays_no_double_bump(self):
        import web_status
        log = MagicMock()
        with patch("web.paths.list_floors", side_effect=RuntimeError("corrupt")):
            self.assertEqual(web_status._list_floors_safe(log), [])
        mgr = types.SimpleNamespace(zones_version=10, preview_gen=0, last_preview=None, error_state=None, last_amcl=[0.0, 0.0, 0.0], has_known_pose=False, _last_pose_save_ts=0.0, _last_saved_pose=None, latest_status={})
        routes_floors._reset_floor_overlays(mgr, mission=None, pose_path=None, bump_zones=False)
        self.assertEqual(mgr.zones_version, 10)
        routes_floors._reset_floor_overlays(mgr, mission=None, pose_path=None, bump_zones=True)
        self.assertEqual(mgr.zones_version, 11)
        with patch("web.paths.list_floors", side_effect=RuntimeError("corrupt")):
            web_status._select_floor_mqtt(types.SimpleNamespace(get_logger=lambda: log), None, "upstairs")

    def test_floor_rollback_restores_keepout_and_handles_mqtt_error(self):
        zm_old = MagicMock()
        mgr = types.SimpleNamespace(meta={}, zones_mgr=zm_old, last_amcl=[0.0, 0.0, 0.0], has_known_pose=False, last_preview=None, _last_pose_save_ts=0.0, _last_saved_pose=None, zones_version=1, error_state=None, keepout_sync_ok=False, keepout_sync_msg="old ko", latest_status={}, mqtt_bridge=MagicMock(), get_logger=lambda: MagicMock())
        snap = routes_floors._snapshot_mgr_floor(mgr, None)
        mgr.keepout_sync_ok, mgr.keepout_sync_msg = True, "new ko"
        mgr.mqtt_bridge.publish_discovery.side_effect = RuntimeError("mqtt down")
        routes_floors._restore_mgr_floor(mgr, snap, None)
        self.assertFalse(mgr.keepout_sync_ok)
        self.assertEqual(mgr.keepout_sync_msg, "old ko")

    def test_json_bg_map_helpers_and_calib_apply_http_statuses(self):
        import asyncio
        def _boom(exc): raise exc
        async def _run():
            r409 = await routes_control_helpers.json_bg(_boom, RuntimeError("corrupt"))
            r500 = await routes_control_helpers.json_bg(_boom, OSError("ro"))
            self.assertEqual((r409.status, r500.status), (409, 500))
            async def _bg(fn, *a): return fn(*a)
            m409 = await routes_map_helpers.map_json_call(_bg, _boom, RuntimeError("corrupt"))
            p500 = await routes_map_helpers.map_png_call(_bg, _boom, OSError("io"))
            self.assertEqual((m409.status, p500.status), (409, 500))
            req = types.SimpleNamespace(app={"_rc_ctx": {"mgr": None, "mission": None, "calibrator": None}})
            with patch.object(routes_robots, "calib_apply_locked", side_effect=OSError("disk full")):
                ca = await routes_control_helpers.h_calib_apply(req)
            self.assertEqual(ca.status, 500)
            cz = await routes_zones._run_clean_bg(_boom, RuntimeError("floors corrupt"))
            self.assertEqual(cz.status, 409)
        asyncio.run(_run())

    def test_firmware_cliff_hold_and_raw_motor_interlock_contracts(self):
        from pathlib import Path
        parts = Path(__file__).resolve().parents[2] / "firmware" / "esp32_bridge" / "parts"
        hdr = (parts / "00_header_and_types.h").read_text(encoding="utf-8")
        lds = (parts / "10_lds_tap_and_transport.h").read_text(encoding="utf-8")
        uart = (parts / "20_uart_and_sensors.h").read_text(encoding="utf-8")
        tcp = (parts / "40_tcp_protocol.h").read_text(encoding="utf-8")
        sched = (parts / "50_scheduler_and_wifi.h").read_text(encoding="utf-8")
        self.assertIn("#include <climits>", hdr)
        self.assertIn("cliff_retract_hold_until_ms", hdr)
        self.assertIn('low == "vacuumspeed"', lds)
        self.assertIn("bool is_cliff_retract = false", lds)
        self.assertIn("ctrl_mode == MODE_IDLE && cliff_retract_hold_until_ms != 0", uart)
        self.assertIn("brake_and_retract(uart, -35, -35, 60, true);", uart)
        self.assertIn("bool wheel_act = aux_has_wheel_activate(line);", tcp)
        self.assertIn("bool activates = wheel_nz || wheel_act || (final_on_mask != 0);", tcp)
        self.assertGreaterEqual(tcp.count("cliff_retract_hold_until_ms = 0;"), 7)
        self.assertIn("!is_docked_power()", sched)
        self.assertIn("reject_if_cliff_hold()", tcp)
        self.assertIn('#E CLIFF_HOLD', tcp)
        self.assertGreaterEqual(tcp.count("if (reject_if_cliff_hold())"), 9)
        self.assertIn("if (activates && reject_if_cliff_hold())", tcp)
        self.assertLess(tcp.index("raw_clean_motor_mask &= (uint8_t) ~final_off_mask;"), tcp.index("if (activates && reject_if_cliff_hold())"))
        self.assertIn("if (!cliff_hold_active(esphome::millis())) cliff_retract_hold_until_ms = 0;", lds)
        self.assertIn("else if (!cliff_hold_active(last_motion_ms)) cliff_retract_hold_until_ms = 0;", lds)
        self.assertEqual(tcp.count("if (!cliff_hold_active(now_sm)) cliff_retract_hold_until_ms = 0;"), 2)
        sb = tcp[tcp.index('if (starts_with(line, "#SIDE_BRUSH "))'):]
        self.assertIn('emit_frame("#E MOTOR_INTERLOCK side_brush\\x1A");\n      return;', sb)

    def test_cliff_hold_event_ignored_without_stamping_or_cancelling(self):
        from driver.frame_events import FrameEventsMixin
        drv = types.SimpleNamespace(vacuum_on=True, brush_on=True, side_brush_on=True, last_error="Cliff hazard (CLIFF L 90)", _stamp_cliff_hazard=MagicMock(), _signal_event_attr=MagicMock())
        FrameEventsMixin._handle_cliff_meta_ev(drv, "CLIFF_HOLD")
        drv._stamp_cliff_hazard.assert_not_called()
        drv._signal_event_attr.assert_not_called()
        self.assertEqual(drv.last_error, "Cliff hazard (CLIFF L 90)")
        self.assertTrue(drv.vacuum_on)

    def test_floor_mqtt_refresh_map_helpers_logging_robots_mqtt_and_port_overflow(self):
        from web import routes_map_helpers
        from robot_profiles_helpers import safe_robot_port, validate_robot_port
        mgr = types.SimpleNamespace(zones_mgr=MagicMock(), mqtt_bridge=MagicMock(), get_logger=lambda: MagicMock())
        routes_floors._refresh_mqtt_quiet(mgr)
        self.assertIs(mgr.mqtt_bridge.zones_mgr, mgr.zones_mgr)
        mgr.mqtt_bridge.publish_discovery.assert_called_once()
        mgr.mqtt_bridge.publish_state.assert_called_once()
        routes_map_helpers.notify_mqtt_discovery(mgr)
        mgr.mqtt_bridge.publish_discovery.side_effect = RuntimeError("broker down")
        routes_map_helpers.notify_mqtt_discovery(mgr)
        mgr.mqtt_bridge.publish_state.side_effect = RuntimeError("broker down")
        routes_robots._publish_mqtt_state(mgr)
        self.assertEqual(safe_robot_port(float("inf")), 9100)
        with self.assertRaises(ValueError):
            validate_robot_port(float("inf"))
        zm = MagicMock(); zm.delete_cleaning_zone.return_value = False
        zm_mgr = types.SimpleNamespace(zones_mgr=zm)
        self.assertEqual(routes_zones._run_with_zones_lock(routes_zones._cleaning_del_locked, zm_mgr, "c1")[1], 404)

    def test_floor_mqtt_quiet_duplicate_rename_and_oserror_guards(self):
        mgr = types.SimpleNamespace(meta={}, zones_mgr=MagicMock(), last_amcl=[0.0, 0.0, 0.0], has_known_pose=False, last_preview=None, _last_pose_save_ts=0.0, _last_saved_pose=None, zones_version=0, error_state=None, keepout_sync_ok=True, keepout_sync_msg="", latest_status={}, mqtt_bridge=MagicMock(), get_logger=lambda: MagicMock(), sync_lock=threading.Lock())
        mgr.mqtt_bridge.publish_discovery.side_effect = RuntimeError("mqtt down")
        with patch.object(routes_floors, "_load_floor_meta", return_value=({"resolution": 0.05}, False)), \
             patch.object(routes_floors, "ZonesManager", return_value=MagicMock()), \
             patch.object(routes_floors, "_maybe_recompute_floor_rooms"), \
             patch.object(routes_floors, "_commit_reloaded_floor"):
            meta = routes_floors._reload_mgr_for_floor(mgr, {"zones_json": "z", "last_pose_json": "p"}, floor_id="f1")
        self.assertEqual(meta["resolution"], 0.05)
        with patch.object(routes_floors, "_floor_exists", side_effect=OSError("io")):
            _prev, err = routes_floors._resolve_floor_switch_prev("f1")
        self.assertEqual(err[1], 500)
        with patch.object(routes_floors, "rename_floor", side_effect=ValueError("Floor name 'X' already exists")):
            _res, code = routes_floors._rename_floor_locked(mgr, "f1", "X")
        self.assertEqual(code, 409)

    def test_sensor_feature_write_fail_and_zone_delete_not_found_and_keepout_sync_err(self):
        from web import routes_map
        ap = {"sensor_features_json": "sf.json", "maps_dir": "md", "map_pgm": "m.pgm"}
        with patch.object(routes_map, "_active_map_paths", return_value=ap), \
             patch.object(routes_map, "load_sensor_features", return_value=[{"id": "f1"}]), \
             patch.object(routes_map, "save_sensor_features", return_value=False), \
             patch.object(routes_map, "_mirror_to_ha") as mirror_spy:
            res = routes_map._delete_sensor_feature_impl(MagicMock(), "f1")
        self.assertEqual(res.get("_status"), 500)
        mirror_spy.assert_not_called()
        zm = MagicMock()
        zm.delete_brush_off.return_value = False
        zm.delete_keepout.return_value = False
        zm.delete_divider.return_value = (False, [])
        mgr = types.SimpleNamespace(zones_mgr=zm, meta={}, zones_version=0, mqtt_bridge=MagicMock(), keepout_sync_ok=True, keepout_sync_msg="")
        mgr.mqtt_bridge.publish_discovery.side_effect = RuntimeError("mqtt down")
        mgr.sync_keepout_mask = MagicMock(side_effect=OSError("disk full"))
        self.assertEqual(routes_zones._run_with_zones_lock(routes_zones._brush_off_del_locked, mgr, "b1")[1], 404)
        self.assertEqual(routes_zones._run_with_zones_lock(routes_zones._keepout_del_locked, mgr, "k1")[1], 404)
        self.assertEqual(routes_zones._run_with_zones_lock(routes_zones._dividers_del_locked, mgr, "d1")[1], 404)
        ko = routes_zones._sync_keepout_and_publish(mgr)
        self.assertFalse(ko["keepout_sync_ok"])
        self.assertFalse(ko["nav2_reload_ok"])
        self.assertEqual(ko["message"], "disk full")
        self.assertFalse(mgr.keepout_sync_ok)
        self.assertTrue(mgr._keepout_sync_local_err)
        from web import nav2_manager_helpers as nmh
        nmh.store_keepout_sync(mgr, {"ok": True, "message": "stale ok"})
        self.assertFalse(mgr.keepout_sync_ok)
        nmh._apply_keepout_result(mgr, True, "synced", 0, 1)
        self.assertTrue(mgr.keepout_sync_ok)
        self.assertFalse(mgr._keepout_sync_local_err)
        mgr.sync_keepout_mask = MagicMock(side_effect=ValueError("bad meta"))
        self.assertFalse(routes_zones._sync_keepout_and_publish(mgr)["nav2_reload_ok"])

    def test_tcp_session_busy_skips_standby_poll_and_clear_err(self):
        from web import standby_helpers
        from web.nav2_manager import Nav2Manager
        mgr = types.SimpleNamespace(_engage_handshake_active=False, calib_active=False, calibrator=types.SimpleNamespace(active=True), stack_mode="standby", is_running=lambda: False, robot_host="10.0.0.5", robot_port=9100, bridge_switch_entity="")
        self.assertTrue(standby_helpers._tcp_session_busy(mgr))
        self.assertFalse(standby_helpers._tcp_standby_poll_due(mgr, 999.0))
        mgr.calibrator.active = False
        mgr.stack_mode = "mapping"
        self.assertTrue(standby_helpers._tcp_session_busy(mgr))
        nm = types.SimpleNamespace(_engage_handshake_active=True, calib_active=False, calibrator=None, stack_mode="standby", is_running=lambda: False)
        self.assertFalse(Nav2Manager._clear_via_tcp_standby(nm, ""))

    def test_robot_target_value_diff_safe_port_and_activate_rollback(self):
        from robot_profiles_helpers import robot_target_changes, safe_robot_port
        self.assertEqual(safe_robot_port(None), 9100)
        self.assertEqual(safe_robot_port("bad"), 9100)
        self.assertEqual(safe_robot_port(True), 9100)
        self.assertEqual(safe_robot_port("9101"), 9101)
        ex = {"host": "10.0.0.1", "port": 9100, "bridge_switch_entity": "", "model": "neato_d3_d7"}
        self.assertEqual(robot_target_changes(ex, {"name": "New", "model": "neato_d3_d7", "port": "9100"}), (False, False))
        self.assertEqual(robot_target_changes(ex, {"model": "neato_xv"}), (True, True))
        mgr = types.SimpleNamespace(docking_active=False, stack_mode="standby", is_running=lambda: False)
        with patch.object(routes_robots, "robot_exists", return_value=True), \
             patch.object(routes_robots, "get_active_robot", return_value={"id": "default"}), \
             patch.object(routes_robots, "activate_robot", return_value={"id": "r2"}), \
             patch.object(routes_robots, "_sync_active_mgr_fields", side_effect=RuntimeError("boom")), \
             patch.object(routes_robots, "_rollback_robot") as rb_spy:
            with self.assertRaises(RuntimeError):
                routes_robots._activate_robot_locked(mgr, None, None, "r2", False)
        rb_spy.assert_called_once()

    def test_floor_create_cleanup_clear_refs_oserror_and_initialpose_lock(self):
        from web import paths
        import robot_profiles
        with tempfile.TemporaryDirectory() as td:
            with patch.object(paths, "save_floors_index", side_effect=OSError("ro")):
                with self.assertRaises(OSError):
                    paths.create_floor("Attic", data_dir=td)
            self.assertFalse(os.path.exists(os.path.join(td, "floors", "attic")))
            rp = os.path.join(td, "robots.json")
            with open(rp, "w", encoding="utf-8") as fp:
                fp.write('{"robots": [{"id": "r1", "default_floor": "up"}]}')
            with patch.object(robot_profiles, "_atomic_write", side_effect=OSError("ro")):
                self.assertEqual(robot_profiles.clear_deleted_floor_refs("up", "main_floor", td), 0)
        from web import routes_map
        mgr = MagicMock()
        routes_map._MAPPING_OP_LOCK.acquire()
        try:
            with self.assertRaises(RuntimeError):
                routes_control_helpers._initialpose_locked(mgr, 1.0, 2.0, 0.0)
        finally:
            routes_map._MAPPING_OP_LOCK.release()
        mgr.publish_initial_pose.assert_not_called()

    def test_maybe_persist_pose_skips_mismatched_floor(self):
        from web import nav2_manager_helpers
        mgr = types.SimpleNamespace(has_known_pose=True, last_amcl=[1.0, 2.0, 0.5], _last_pose_save_ts=0.0, _last_saved_pose=None)
        with patch("web.paths.active_paths", return_value={"floor_id": "floor_b", "last_pose_json": "p"}), \
             patch.object(nav2_manager_helpers, "save_persisted_pose") as save_spy:
            nav2_manager_helpers.maybe_persist_pose(mgr, force=True, expected_floor_id="floor_a")
        save_spy.assert_not_called()
if __name__ == "__main__": unittest.main()
