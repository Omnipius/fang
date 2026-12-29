# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for firmware protocol safety, Gen2 stop buffer, YAML origin parsing, and replan clearances."""

import json
import pathlib
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

REPO = pathlib.Path(__file__).resolve().parents[2]
APP_DIR = REPO / "cordysweeps" / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import local_replan as lr
import local_stripe_replan as lsr
import map_yaml as my
import robot_profiles as rp
from driver.auto_calibrator import AutoCalibrator
from driver.bumper_sensors import BumperSensorsMixin
from driver.esp_transport import EspTransportMixin
from driver.frame_events import FrameEventsMixin
from driver.frame_parser import FrameParserMixin
from driver.motion_primitives import MotionPrimitivesMixin
from web import routes_robots as rr
from web import transit_replan as tr


class FirmwareProtocolSafetyTests(unittest.TestCase):
    def test_bundle_contains_per_motor_mask_lds_queue_rear_touch_and_side_brush_flush(self):
        bundle = (REPO / "firmware" / "esp32_bridge" / "cordysweeps_bridge.h").read_text(encoding="utf-8")
        self.assertIn("inline uint8_t raw_clean_motor_mask = 0;", bundle)
        self.assertIn("inline uint8_t pending_clean_off_mask = 0;", bundle)
        self.assertIn("side_brush_needs_disable()", bundle)
        self.assertIn("queue_clean_motor_off(", bundle)
        self.assertIn("proto=3", bundle)
        self.assertIn("analyze_raw_clean_motor_cmd(line, final_on_mask, final_off_mask);", bundle)
        self.assertIn("raw_clean_motor_mask &= (uint8_t) ~final_off_mask;", bundle)
        self.assertIn("raw_clean_motor_mask |= final_on_mask;", bundle)
        self.assertIn("raw_clean_motor_mask &= (uint8_t) ~RAW_CLEAN_VAC;", bundle)
        self.assertIn("raw_clean_motor_mask &= (uint8_t) ~RAW_CLEAN_BRUSH;", bundle)
        self.assertIn("raw_clean_motor_mask &= (uint8_t) ~RAW_CLEAN_SIDE;", bundle)
        self.assertIn('if (line == "#LDS_ON")', bundle)
        self.assertIn("if (auto_mode || passive_mode) {\n    if (!queue_aux(line)) emit_frame(\"#E AUX_FULL\\x1A\");\n    return;\n  }", bundle)
        self.assertIn("move_allow_rear_touch = (touch != 0 && dist_mm < 0.0f);", bundle)
        self.assertIn('#E REAR_CLEARANCE_STOP', bundle)
        self.assertIn("if (move_allow_rear_touch)", bundle)
        self.assertIn("motors_active || wheels_moving || pending_stop_wheels ||", bundle)


class HardwareAndReplanSafetyTests(unittest.TestCase):
    def test_gen2_stop_distance_defaults_to_zero(self):
        self.assertEqual(rp.get_model_preset("neato_d3_d7")["tuning"]["stop_dist_mm"], 1)
        self.assertEqual(rp.get_model_preset("neato_xv")["tuning"]["stop_dist_mm"], 0)
        et = EspTransportMixin()
        et.bridge_caps = {"gen": 2, "proto": 2}
        et.stop_dist_mm = 2
        self.assertEqual(et._effective_stop_mm(), 0)
        et.bridge_caps = {"gen": 3, "proto": 2}
        self.assertEqual(et._effective_stop_mm(), 2)

    def test_frozen_lds_rearm_queues_via_protocol_command(self):
        sent = []
        fp = FrameParserMixin()
        fp.sock, fp.auto_mode, fp.nav_state = object(), True, "idle"
        fp.bridge_caps = {"proto": 3}
        fp._send_line = sent.append
        fp._rearm_lds_after_freeze()
        self.assertEqual(sent, ["#LDS_ON"])
        sent.clear()
        fp.bridge_caps = {"proto": 2}
        fp._rearm_lds_after_freeze()
        self.assertEqual(sent, ["SetLDSRotation On"])

    def test_rear_touch_move_and_clearance_stop_event(self):
        sent = []
        mp = MotionPrimitivesMixin()
        mp._send_line = sent.append
        mp.bridge_caps = {"proto": 3}
        mp._send_move_m(-0.30, 0.05, allow_rear_touch=True)
        mp._send_move_m(-0.30, 0.05, allow_rear_touch=False)
        mp.bridge_caps = {"proto": 2}
        mp._send_move_m(-0.30, 0.05, allow_rear_touch=True)
        self.assertEqual(sent, ["#MOVE -300 50 1", "#MOVE -300 50", "#MOVE -300 50"])

        fe = FrameEventsMixin()
        fe.obstacle_ev = threading.Event()
        fe.move_done_ev = threading.Event()
        fe._notify_motion = lambda: None
        fe.get_logger = lambda: MagicMock()
        self.assertTrue(fe._handle_simple_event("REAR_CLEARANCE_STOP"))
        self.assertTrue(fe.obstacle_ev.is_set())
        self.assertTrue(fe.move_done_ev.is_set())

        cal = AutoCalibrator()
        drv = SimpleNamespace(engaged=True, last_ranges=[0.30] * 360, execute_rotate_primitive=lambda *_a, **_k: {"success": True}, execute_move_primitive=MagicMock(return_value={"status": "done"}))
        with patch.object(cal, "_lds_bounds", return_value=(0.14, 5.0)):
            cal._cal_rear_wall(drv, 0.0, dict(rp.DEFAULT_KINEMATICS))
        self.assertTrue(drv.execute_move_primitive.call_args.kwargs.get("allow_rear_touch"))

    def test_rect_turn_room_checks_rear_corner_sectors(self):
        bm = BumperSensorsMixin()
        bm.kinematics = {"chassis_shape": "rect", "d_half_w": 0.165, "d_rear_r": 0.165, "laser_x_offset": -0.06}
        sec = {0: 0.60, 180: 0.80, 135: 0.22, 225: 0.80}
        self.assertFalse(bm._rear_turn_room_clear(sec))
        sec[135] = 0.80
        self.assertTrue(bm._rear_turn_room_clear(sec))

    def test_map_yaml_origin_props_comments_and_malformed_values(self):
        cases = [
            ("origin: !!seq\n[-1.5, -2.5, 0.25] # comment\n", [-1.5, -2.5, 0.25]),
            ("origin:\n  &orig [-1.0, -2.0, 0.5]\n", [-1.0, -2.0, 0.5]),
            ("origin: !!seq\n[-1.5, # x\n -2.5, # y\n 0.25]\n", [-1.5, -2.5, 0.25]),
            ("origin:\n  &orig\n  - -1.5\n  - -2.5\n  - 0.25\n", [-1.5, -2.5, 0.25]),
            ("origin:\n  !!seq\n  [-1.5, -2.5, 0.25]\n", [-1.5, -2.5, 0.25]),
            ("origin: [!!float -1.5, -2.5, 0.25]\n", [-1.5, -2.5, 0.25]),
            ("origin: !!seq\n[foo, bar]\n", [-4.0, -4.0, 0.0]),
            ("origin: [\n -1.5, foo]\n", [-4.0, -4.0, 0.0]),
        ]
        with tempfile.TemporaryDirectory() as td:
            for idx, (body, exp) in enumerate(cases):
                yp = pathlib.Path(td) / f"m{idx}.yaml"
                yp.write_text(f"image: map.pgm\nresolution: 0.02\n{body}", encoding="utf-8")
                self.assertEqual(my.parse_map_yaml(str(yp))["origin"], exp, body)

    def test_stripe_replan_forwards_edge_and_leg_clearances(self):
        seen = {}
        def _fake_patch(*_a, **kw):
            seen.update(kw)
            return ([], {"affected_runs": 1})
        runner = SimpleNamespace(
            _active_plan_kwargs={"wall_clearance_m": 0.18, "edge_clearance_m": 0.175, "leg_clearance_m": 0.172},
            _active_lane_spacing_m=0.19,
            kinematics={"chassis_shape": "d_shape", "d_half_w": 0.168},
            mgr=SimpleNamespace(meta={}, get_logger=lambda: MagicMock()),
            lock=threading.Lock(),
            _update_zone_preview_and_total=lambda *_a, **_k: None,
            _recompute_total_steps=lambda *_a, **_k: 0,
            _first_blocked_wp=lambda *_a, **_k: None,
            _is_non_edge_seg=lambda _s: False,
        )
        zp = {"zone_id": "z1", "zone_name": "Living", "sweep_angle_deg": 0.0, "stripe_waypoints": []}
        with patch.object(tr, "patch_stripes_local", side_effect=_fake_patch):
            tr.try_local_stripe_replan(runner, {"zone_plans": [zp], "step_done": 0}, {"idx": 0}, [], 0, [], (0.0, 0.0), 1, True, "s", MagicMock(), (0.0, 0.0))
        self.assertEqual(seen["leg_clearance_m"], 0.172)
        self.assertEqual(seen["edge_clearance_m"], 0.175)
        with patch.object(lsr, "build_local_roi_masks", return_value=None) as spy:
            lsr._build_blocked_roi("a", "b", {}, [(0.0, 0.0)], None, None, [], 0.18, {}, (0.18, 0.175, 0.172))
        self.assertEqual(spy.call_args.kwargs["leg_clearance_m"], 0.172)
        self.assertEqual(spy.call_args.kwargs["edge_clearance_m"], 0.175)
        with patch("local_stripe_replan.patch_stripes_local", return_value=([], {})) as spy2:
            lr._patch_zone_stripes({"stripe_waypoints": [{"x": 0, "y": 0}]}, (0, 0), [], 0.19, {}, "a", "b", None, None, "z", "Z", {}, (0.18, 0.175, 0.172))
        self.assertEqual(spy2.call_args.kwargs["leg_clearance_m"], 0.172)

    def test_default_robot_seed_reads_data_dir_kinematics(self):
        with tempfile.TemporaryDirectory() as td:
            kp = pathlib.Path(td) / "kinematics.json"
            kp.write_text(json.dumps({**rp.DEFAULT_KINEMATICS, "chassis_shape": "round", "chassis_radius_m": 0.19, "wheel_base_m": 0.28}), encoding="utf-8")
            r0 = rp._default_robot_from_env(data_dir=td)
            self.assertEqual(r0["model"], "generic_round")
            self.assertEqual(r0["kinematics"]["chassis_shape"], "round")
            self.assertAlmostEqual(r0["kinematics"]["wheel_base_m"], 0.28, places=3)

    def test_calibration_status_includes_active_auto_calibration(self):
        cal = SimpleNamespace(get_status=lambda: {"active": False, "draft": {}})
        mgr = SimpleNamespace(is_running=lambda: True, call_driver=lambda *_a, **_k: {"active": True, "phase": "walls", "message": "Measuring"})
        st = rr.calibration_status_with_auto(mgr, cal)
        self.assertTrue(st["auto_cal_active"])
        self.assertEqual(st["auto_cal"]["message"], "Measuring")
        mgr_idle = SimpleNamespace(is_running=lambda: False)
        self.assertNotIn("auto_cal_active", rr.calibration_status_with_auto(mgr_idle, cal))

    def test_auto_teardown_exits_auto_mode_before_stopping_lds(self):
        from driver.mapping_lifecycle_helpers import send_auto_teardown
        seq = []
        ctrl = SimpleNamespace(_send_line=lambda c: seq.append(c), _handshake_cmd=lambda c, **_k: seq.append(c))
        send_auto_teardown(ctrl)
        self.assertEqual(seq, ["#STOP", "#AUTO OFF", "SetLDSRotation Off", "TestMode Off"])

    def test_calibrator_resets_bridge_gen_and_uses_robot_lds_bounds(self):
        cal = SimpleNamespace(bridge_gen=2, robot_host="old", robot_port=9100, bridge_switch_entity="")
        rr._apply_cal_target_fields(cal, {"model": "neato_d3_d7", "host": "10.0.0.5", "port": 9100, "bridge_switch_entity": ""})
        self.assertEqual(cal.bridge_gen, 3)
        rr._apply_cal_target_fields(cal, {"model": "neato_xv", "host": "10.0.0.6", "port": 9100, "bridge_switch_entity": ""})
        self.assertEqual(cal.bridge_gen, 2)
        import kinematics_calibrator_helpers as kch
        with tempfile.TemporaryDirectory() as td, patch.dict("os.environ", {"NEATO_DATA_DIR": td}):
            r = rp.create_robot({"name": "Long", "model": "generic_round", "host": "10.0.0.7"}, data_dir=td)
            rp.activate_robot(r["id"], data_dir=td, persist_kin=False)
            rp.update_robot_tuning(r["id"], {"lds_min_range_m": 0.25, "lds_max_range_m": 8.0}, data_dir=td)
            self.assertEqual(kch._env_lds_mm_bounds(), (250, 8000))

    def test_launch_inflation_radius_honors_wall_clearance_env(self):
        import launch_geom as lg
        base_yaml = "global_costmap:\n  inflation_radius: 0.20\n  footprint: \"[]\"\n  laser_min_range: 0.16\n  laser_max_range: 5.0\n"
        with patch.dict("os.environ", {"NEATO_WALL_CLEARANCE_M": "0.08"}):
            out = lg._apply_nav2_overrides(base_yaml, {"chassis_shape": "d_shape", "d_half_w": 0.168}, 0.16, 5.0)
        self.assertIn("inflation_radius: 0.248", out)

    def test_full_map_obstacle_split_preserves_clipped_walls(self):
        import numpy as np
        from local_replan_helpers import split_solid_small_full_cached
        base = np.full((120, 120), 254, dtype=np.uint8)
        base[0:20, 0:40] = 0
        live = base.copy()
        solid_full, small_full = split_solid_small_full_cached("m1", "l1", "", base, live, None, 0.02)
        self.assertTrue(np.any(solid_full[0:10, 0:10]))
        self.assertFalse(np.any(small_full[0:10, 0:10]))

    def test_firmware_clean_off_order_brush_exclusion_and_rear_touch_reset(self):
        bundle = (REPO / "firmware" / "esp32_bridge" / "cordysweeps_bridge.h").read_text(encoding="utf-8")
        def_pos = bundle.index("inline void disable_clean_motors_queue()")
        use_pos = bundle.index("handle_dock_power_check(")
        self.assertLess(def_pos, use_pos)
        self.assertIn('clear_aux_matching(const char *needle, const char *exclude = nullptr)', bundle)
        self.assertIn('queue_clean_motor_off(RAW_CLEAN_BRUSH, "Brush", "SetMotor BrushDisable", "SideBrush");', bundle)
        self.assertIn('stop_clean_motor(uart, RAW_CLEAN_BRUSH, "Brush", "SetMotor BrushDisable", "SideBrush");', bundle)
        self.assertGreaterEqual(bundle.count("move_allow_rear_touch = false;"), 10)
        p_sched = bundle[bundle.index("inline void run_passive_scheduler(esphome::uart::UARTComponent *uart) {"):]
        self.assertLess(p_sched.index("pending_clean_off_mask & RAW_CLEAN_VAC"), p_sched.index("if (drain_aux_if_safe(uart, now_ms))"))
        tm_off = bundle[bundle.index('if (is_testmode_off_cmd(line))'):bundle.index('} else if (istarts_with_word(line, "setmotor"))')]
        self.assertIn("pending_clean_off_mask = 0;", tm_off)
        self.assertIn("desired_vac_pct = 0;", tm_off)

    def test_frontier_teardown_and_auto_cal_profile_sync(self):
        from driver.frontier_explorer import _send_explore_teardown_cmds, FrontierExplorer
        seq = []
        drv = SimpleNamespace(_send_line=lambda c: seq.append(c), _handshake_cmd=lambda c, **_k: seq.append(c), side_brush_on=True)
        _send_explore_teardown_cmds(drv)
        self.assertEqual(seq, ["#STOP", "#AUTO OFF", "SetLDSRotation Off", "TestMode Off"])
        exp = FrontierExplorer(drv)
        exp._disengage_after_explore()
        self.assertFalse(drv.side_brush_on)
        from driver.auto_calibrator_helpers import sync_saved_kinematics_to_profiles
        with patch("robot_profiles.has_robots_file", return_value=True), patch("robot_profiles.sync_active_robot_kinematics") as spy:
            sync_saved_kinematics_to_profiles({"wheel_base_m": 0.26})
        spy.assert_called_once_with({"wheel_base_m": 0.26})

    def test_motion_proto_default_and_calibrator_bridge_gen(self):
        from driver.motion_primitives import MotionPrimitivesMixin
        sent = []

        class _M(MotionPrimitivesMixin):
            def _send_line(self, line):
                sent.append(line)

        _M()._send_move_m(-0.1, 0.06, allow_rear_touch=True)
        self.assertEqual(sent, ["#MOVE -100 60"])
        from kinematics_calibrator import KinematicsCalibrator
        cal = KinematicsCalibrator("10.0.0.2", 9100, "", "", bridge_gen=2)
        self.assertEqual(cal.default_bridge_gen, 2)

    def test_map_yaml_quoted_flow_origin_and_rotated_companion_prune(self):
        import map_yaml as my
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)
            yp = p / "map.yaml"
            yp.write_text('image: map.pgm\nresolution: 0.02\norigin: ["-1.5", "-2.5", "0.0"]\n', encoding="utf-8")
            meta = my.parse_map_yaml(str(yp))
            self.assertEqual(meta["origin"], [-1.5, -2.5, 0.0])
            (p / "sensor_features.json").write_text("[]", encoding="utf-8")
            (p / "last_pose.json").write_text("{}", encoding="utf-8")
            (p / "map.pgm").write_bytes(b"P5\n2 2\n255\n\xfe\xfe\xfe\xfe")
            my._refresh_normalized_companions(str(p / "map.pgm"), rotated=True)
            self.assertFalse((p / "sensor_features.json").exists())
            self.assertFalse((p / "last_pose.json").exists())

    def test_standalone_placeholder_seed_and_blank_map_render(self):
        import web.paths as wp
        import web.map_render as mr
        with tempfile.TemporaryDirectory() as td:
            wp.ensure_floors_migrated(td)
            mp = pathlib.Path(wp.floor_paths(wp.DEFAULT_FLOOR_ID, td)["map_pgm"])
            self.assertTrue(mp.is_file())
        with tempfile.TemporaryDirectory() as td:
            missing = {"MAP_PGM": str(pathlib.Path(td) / "map.pgm"), "MAP_IR_PGM": str(pathlib.Path(td) / "map_ir.pgm"), "MAP_DISPLAY_PGM": str(pathlib.Path(td) / "map_display.pgm"), "MAP_LIDAR_PGM": str(pathlib.Path(td) / "map_lidar.pgm")}
            for layer in ("composite", "nav", "ir", "lidar"):
                png = mr._render_static_map_png(layer=layer, paths=missing)
                self.assertTrue(png.startswith(b"\x89PNG"))

    def test_floor_switch_resets_and_restores_error_and_mission_overlays(self):
        import web.routes_floors as rf
        mgr = SimpleNamespace(error_state={"code": "E1"}, latest_status={"amcl": [1.0, 2.0, 0.0]}, meta={}, zones_mgr=None, last_amcl=[1.0, 2.0, 0.0], has_known_pose=True, last_preview={}, _last_pose_save_ts=1.0, _last_saved_pose=None, zones_version=3)
        mission = SimpleNamespace(active_tracker="trk", completed_zones={"z1"}, active_zones=["z1"], active_zone_id="z1", active_phase="sweep", wp_index=4, wp_total=10)
        snap = rf._snapshot_mgr_floor(mgr, mission)
        rf._reset_floor_overlays(mgr, mission=mission)
        self.assertIsNone(mgr.error_state)
        self.assertEqual((mission.active_zones, mission.active_zone_id, mission.active_phase, mission.wp_index, mission.wp_total), ([], None, "", 0, 0))
        rf._restore_mgr_floor(mgr, snap, mission=mission)
        self.assertEqual(mgr.error_state, {"code": "E1"})
        self.assertEqual((mission.active_zones, mission.wp_index, mission.wp_total), (["z1"], 4, 10))

    def test_map_patch_mirror_raw_discovery_and_empty_map_room_clear(self):
        import web.routes_map_helpers as rmh
        import room_partition as rpart
        import numpy as np
        self.assertIn("map.raw.pgm", rmh.restored_mirror_files(True, ("map_lidar.pgm",)))
        self.assertNotIn("map.raw.pgm", rmh.restored_mirror_files(False, ("map_lidar.pgm",)))
        mgr = SimpleNamespace(mqtt_bridge=MagicMock())
        rmh.notify_mqtt_discovery(mgr)
        mgr.mqtt_bridge.publish_discovery.assert_called_once()
        with tempfile.TemporaryDirectory() as td:
            mp = pathlib.Path(td) / "map.pgm"
            mp.write_bytes(b"P5\n4 4\n255\n" + b"\x00" * 16)
            data = {"cleaning_zones": [{"id": "old"}], "room_labels": [{"id": "old"}]}
            out = rpart.partition_rooms_data(data, {"resolution": 0.05, "origin": [0, 0, 0]}, str(mp), lambda s: s, lambda p, _s: p)
            self.assertEqual(out, [])
            self.assertEqual(data["cleaning_zones"], [])
            self.assertEqual(data["room_labels"], [])

    def test_opened_cells_mask_includes_cleared_255_cells(self):
        import numpy as np
        import local_stripe_replan as lsr
        base = np.array([[254, 254], [0, 254]], dtype=np.uint8)
        live = np.array([[255, 254], [254, 254]], dtype=np.uint8)
        mask = lsr._opened_cells_mask(base, live, np.ones((2, 2), dtype=bool))
        self.assertTrue(bool(mask[0, 0]))
        self.assertTrue(bool(mask[1, 0]))
        self.assertFalse(bool(mask[0, 1]))

    def test_supervisor_port_dynamic_index_title_and_per_anchor_cache(self):
        import ha_supervisor as hs
        import web.config as wcfg
        import web.routes_control as rc
        self.assertEqual(hs._parse_port("bad", 80), 80)
        self.assertEqual(hs._parse_port("99999", 80), 80)
        self.assertEqual(hs._parse_port("8080", 80), 8080)
        rc._INDEX_HTML_CACHE[0] = None
        with patch("builtins.open", unittest.mock.mock_open(read_data="<title>__ROBOT_NAME__</title>")), \
             patch("web.routes_control._compute_asset_ver", return_value="1"), \
             patch("web.routes_control._active_robot_display_name", side_effect=["BotA", "BotB"]):
            self.assertEqual(rc._read_index_html(), "<title>BotA</title>")
            self.assertEqual(rc._read_index_html(), "<title>BotB</title>")
        rc._INDEX_HTML_CACHE[0] = None
        with patch.object(wcfg, "SUPERVISOR_TOKEN", "tok"), \
             patch.dict(wcfg._HA_DEV_ENTITIES_CACHE, {}, clear=True), \
             patch.object(wcfg, "supervisor_request", side_effect=[(200, '["sensor.a_fuel_percent"]'), (200, '["sensor.b_fuel_percent"]')]) as mr:
            self.assertEqual(wcfg._ha_device_entities("switch.a_nav2_bridge"), ["sensor.a_fuel_percent"])
            self.assertEqual(wcfg._ha_device_entities("switch.b_nav2_bridge"), ["sensor.b_fuel_percent"])
            self.assertEqual(wcfg._ha_device_entities("switch.a_nav2_bridge"), ["sensor.a_fuel_percent"])
            self.assertEqual(mr.call_count, 2)

    def test_firmware_pending_clean_off_mode_switches_and_raw_setmotor_safety(self):
        bundle = (REPO / "firmware" / "esp32_bridge" / "cordysweeps_bridge.h").read_text(encoding="utf-8")
        q_fn = bundle[bundle.index("inline void queue_clean_motor_off("):bundle.index("inline void stop_clean_motor(")]
        self.assertIn("pending_clean_off_mask |= bit;", q_fn)
        self.assertNotIn("pending_clean_off_mask &= (uint8_t) ~bit;", q_fn)
        auto_on = bundle[bundle.index('if (line == "#AUTO ON")'):bundle.index('if (line == "#AUTO OFF")')]
        pass_on = bundle[bundle.index('if (line == "#PASSIVE ON")'):bundle.index('if (line == "#PASSIVE OFF")')]
        self.assertIn("send_safe_stop(uart);", auto_on)
        self.assertIn("send_safe_stop(uart);", pass_on)
        self.assertGreaterEqual(bundle.count("move_allow_rear_touch = false;"), 13)
        self.assertIn('#E MOTOR_INTERLOCK raw\\x1A', bundle)
        self.assertIn("if (managed_mode) {\n      if (wheel_act && aux_free_slots() < 1)", bundle)
        self.assertIn("if (!has_wheel_ctrl && !activates && final_off_mask != 0)", bundle)
        self.assertIn("if (!queue_aux(line)) {\n        if (has_wheel_ctrl && !wheel_nz && !wheel_act) pending_stop_wheels = true;", bundle)
        self.assertIn("pending_clean_off_mask &= (uint8_t) ~RAW_CLEAN_VAC;", bundle)
        self.assertIn("pending_clean_off_mask &= (uint8_t) ~RAW_CLEAN_BRUSH;", bundle)
        self.assertIn("pending_side_brush_disable = false;", bundle)

    def test_side_brush_clears_on_cap_disabled_and_disabled_off(self):
        from driver.frame_events import FrameEventsMixin
        from driver.driver_services import DriverServicesMixin
        from driver.robot_backend import FangEsp32Backend

        class _Drv(FrameEventsMixin, DriverServicesMixin):
            bridge_caps = {"side_brush": True}
            side_brush_on = True
            logger = MagicMock()

            def get_logger(self):
                return self.logger

        d = _Drv()
        d._handle_cap_disabled_ev("CAP_DISABLED side_brush")
        self.assertFalse(d.side_brush_on)
        d.side_brush_on = True
        self.assertTrue(d._set_side_brush(False)[0])
        self.assertFalse(d.side_brush_on)
        d.side_brush_on = True
        ok, _msg = FangEsp32Backend(d).set_side_brush(False)
        self.assertTrue(ok)
        self.assertFalse(d.side_brush_on)

    def test_multiline_quoted_flow_origin_mirror_raw_opened_255_and_patch_meta(self):
        import map_yaml as my
        import live_replan as lr
        import web.map_render as mr
        import web.routes_map_helpers as rmh
        import numpy as np
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)
            yp = p / "map.yaml"
            yp.write_text('image: map.pgm\nresolution: 0.02\norigin: [\n  "-1.25",\n  "-3.50",\n  "0.5"\n]\n', encoding="utf-8")
            self.assertEqual(my.parse_map_yaml(str(yp))["origin"], [-1.25, -3.5, 0.5])
            yp.write_text('image: map.pgm\nresolution: 0.02\norigin:\n  [\n  "-2.0",\n  "1.5",\n  "0.0"]\n', encoding="utf-8")
            self.assertEqual(my.parse_map_yaml(str(yp))["origin"], [-2.0, 1.5, 0.0])
            md, mir = p / "maps", p / "mir"
            md.mkdir(); mir.mkdir()
            pgm = md / "map.pgm"
            pgm.write_bytes(b"P5\n2 2\n255\n\xfe\xfe\xfe\xfe")
            (md / "map.raw.pgm").write_bytes(b"P5\n2 2\n255\n\xfe\xfe\xfe\xfe")
            (mir / "map.raw.pgm").write_bytes(b"P5\n2 2\n255\n\x00\x00\x00\x00")
            my._copy_raw_backup_to_mirror(str(md), str(mir), str(pgm))
            self.assertEqual((mir / "map.raw.pgm").read_bytes(), (md / "map.raw.pgm").read_bytes())
        base = np.full((10, 10), 254, dtype=np.uint8)
        live = base.copy()
        live[2:7, 2:7] = 255
        with tempfile.TemporaryDirectory() as td:
            from PIL import Image
            bp, lp = str(pathlib.Path(td) / "b.pgm"), str(pathlib.Path(td) / "l.pgm")
            Image.fromarray(base, mode="L").save(bp, format="PPM")
            Image.fromarray(live, mode="L").save(lp, format="PPM")
            self.assertTrue(lr.zone_has_newly_opened_floor(bp, lp, [[0, 0], [1, 0], [1, 1], [0, 1]], {"resolution": 0.05, "origin": [0, 0, 0]}, min_cells=5))
            rgb = np.full((10, 10, 3), (248, 250, 252), dtype=np.uint8)
            mr._tint_live_diff(rgb, base, live)
            self.assertEqual(tuple(rgb[4, 4]), (246, 250, 252))
            mgr = SimpleNamespace(meta={"has_real_map": False}, mqtt_bridge=MagicMock())
            rmh.refresh_patched_map_meta(mgr, {"map_pgm": bp, "map_yaml": str(pathlib.Path(td) / "m.yaml")})
            self.assertTrue(mgr.meta["has_real_map"])
            mgr.mqtt_bridge.publish_discovery.assert_called_once()

    def test_firmware_managed_raw_setmotor_and_wheels_moving_guards(self):
        bundle = (REPO / "firmware" / "esp32_bridge" / "cordysweeps_bridge.h").read_text(encoding="utf-8")
        for needle in (
            "inline int aux_free_slots()",
            "inline uint8_t raw_clean_off_mask_of(",
            "inline uint8_t raw_clean_on_mask_of(",
            'emit_frame("#E CAP_DISABLED side_brush\\x1A");',
            "if (!queue_aux(line)) pending_stop_wheels = true;",
            "bool active_drive = (ctrl_mode != MODE_IDLE) || wheels_moving ||",
            "if (!escape_ok && !cliff_hold_active(now_ms) &&\n            (wheels_moving ||",
            "if (aux_free_slots() < 2) {",
            'emit_frame("#E AUX_FULL\\x1A"); return;',
            "if (needs_safe_stop(false, false)) {\n      send_safe_stop(uart);",
        ):
            self.assertIn(needle, bundle)
        p_sched = bundle[bundle.index("inline void run_passive_scheduler(esphome::uart::UARTComponent *uart) {"):]
        self.assertLess(p_sched.index("if (pending_stop_wheels && !cliff_retracting_now(now_ms))"), p_sched.index("pending_clean_off_mask & RAW_CLEAN_VAC"))
        tm_off = bundle[bundle.index('if (is_testmode_off_cmd(line))'):bundle.index('} else if (istarts_with_word(line, "setmotor"))')]
        self.assertIn("clear_aux();", tm_off)
        self.assertIn("write_uart_line(uart, line);", tm_off)
        self.assertIn("auto_mode = false;", tm_off)
        self.assertIn("passive_mode = false;", tm_off)

    def test_tier2_side_brush_restore_checks_enabled_flag(self):
        from driver.esp_transport import EspTransportMixin

        class _Tr(EspTransportMixin):
            bridge_caps = {"side_brush": True}
            side_brush_enabled = False
            side_brush_on = True

            def _send_line(self, _line):
                raise AssertionError("should not send #SIDE_BRUSH 100 when disabled in config")

        t = _Tr()
        t._restore_tier2_side_brush(True)
        self.assertFalse(t.side_brush_on)

    def test_shipped_placeholder_detection_unknown_added_diff_and_verbatim_tag_origin(self):
        import map_yaml as my
        from map_cleaner import clean_map_file
        from web.mission_replan_helpers import live_diff_raw
        import numpy as np
        shipped = REPO / "cordysweeps" / "maps" / "map.pgm"
        self.assertTrue(my.is_placeholder_map(str(shipped)))
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)
            cp = p / "map.pgm"
            cp.write_bytes(shipped.read_bytes())
            clean_map_file(str(cp), str(p / "map.raw.pgm"), resolution=0.05, display_pgm=str(p / "map_disp.pgm"))
            self.assertTrue(my.is_placeholder_map(str(cp)))
            yp = p / "map.yaml"
            yp.write_text("image: f.pgm\nresolution: 0.05\norigin: [\n  !<tag:yaml.org,2002:float> -4.0,\n  !<tag:yaml.org,2002:float> -3.0,\n  0.5\n]\n", encoding="utf-8")
            self.assertEqual(my.parse_map_yaml(str(yp))["origin"], [-4.0, -3.0, 0.5])
        diff = live_diff_raw(np.array([[205, 254, 0]], dtype=np.uint8), np.array([[0, 0, 255]], dtype=np.uint8), "added")
        self.assertEqual(diff.tolist(), [[True, True, False]])


if __name__ == "__main__":
    unittest.main()
