# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Regression tests for Wave AL (v35 adversarial review fixes)."""

import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FW_DIR = os.path.join(REPO_ROOT, "config", "comp", "nav2_bridge")


def _read_fw(name: str) -> str:
    with open(os.path.join(FW_DIR, name), "r", encoding="utf-8") as f:
        return f.read()


class TestWaveAlFirmwareV35(unittest.TestCase):
    def test_side_brush_key_wheel_drop_snag_and_motor_interlock(self):
        h00 = _read_fw("00_header_and_types.h")
        self.assertIn("inline bool side_brush_rpm_key_seen = false;", h00)
        t10 = _read_fw("10_lds_tap_and_transport.h")
        self.assertIn("side_brush_rpm_key_seen = false;", t10)
        t20 = _read_fw("20_uart_and_sensors.h")
        self.assertIn("side_brush_rpm_key_seen = true;", t20)
        self.assertIn("if (left_drop && right_drop) {", t20)
        self.assertIn("bool dock_seated_drop = wheel_drop_ctx_dock_back && (ext_pwr == 1 || vext_v >= 10.0f || dock_seat_stage == 2);", t20)
        self.assertIn("if (single_drop && wheel_drop_ctx_backing && !dock_seated_drop)", t20)
        self.assertIn("last_analog_ms = 0;", t20)
        self.assertIn('#E MOTOR_INTERLOCK vac\\x1A', t20)
        self.assertIn('#E MOTOR_INTERLOCK brush\\x1A', t20)
        self.assertIn('#E MOTOR_INTERLOCK side_brush\\x1A', t20)
        t50 = _read_fw("50_scheduler_and_wifi.h")
        self.assertIn("bool ma_normal = side_brush_ma_seen && side_brush_ma > 10 && side_brush_ma < SIDE_BRUSH_STALL_MA;", t50)
        self.assertIn("bool rpm_stalled = (side_brush_rpm_seen && side_brush_rpm < 100) ||", t50)
        self.assertIn("(rear_clear_until_ms != 0 && ms_before(now_ms, rear_clear_until_ms))", t50)


class TestWaveAlDriverAndBrushV35(unittest.TestCase):
    def test_cliff_ev_cancels_goal_and_clears_motors(self):
        from driver.frame_events import FrameEventsMixin

        class _Drv(FrameEventsMixin):
            vacuum_on = True
            brush_on = True
            side_brush_on = True
            last_error = ""
            obstacle_ev = MagicMock()
            goal_cancel_ev = MagicMock()
            logger = MagicMock()

            def _stamp_cliff_hazard(self, ev):
                self.stamped_err = self.last_error

            def _notify_motion(self):
                return None

        d = _Drv()
        d._handle_cliff_meta_ev("CLIFF L 100")
        self.assertFalse(d.vacuum_on or d.brush_on or d.side_brush_on)
        self.assertIn("CLIFF L 100", d.stamped_err)
        d.goal_cancel_ev.set.assert_called_once()
        d.obstacle_ev.set.assert_not_called()

    def test_terrain_hazard_uses_dynamic_front_x_and_brush_guard_eligibility(self):
        from driver.bumper_tap_actions import BumperTapActionsMixin
        from web.brush_guard import BrushGuard

        class _Bt(BumperTapActionsMixin):
            amcl_pose = (0.0, 0.0, 0.0)
            kinematics = {"d_front_x": 0.30, "chassis_shape": "d_shape"}
            _bumper_lock = None
            _terrain_hazards = []

        bt = _Bt()
        with patch("driver.bumper_tap_actions.terrain_hazard_points", return_value=[(0.325, 0.0)]) as thp:
            bt._record_terrain_hazard_obs()
            self.assertAlmostEqual(thp.call_args.kwargs["ahead_m"], 0.325, places=3)

        runner = MagicMock(_motors_desired_on=True)
        bg = BrushGuard()
        bg.spinup_until = 0.0
        base = {"engaged": True, "ext_pwr": 0, "wheel_drops": False, "brush_on": True}
        self.assertTrue(bg._stall_check_eligible(runner, base, True, 1.0))
        self.assertFalse(bg._stall_check_eligible(runner, {**base, "wheel_drops": True}, True, 1.0))
        self.assertFalse(bg._stall_check_eligible(runner, {**base, "brush_on": False}, True, 1.0))


class TestWaveAlYamlAndPortabilityV35(unittest.TestCase):
    def test_yaml_scan_edit_bom_and_block_header_props(self):
        import launch_geom as lg
        import launch_yaml_edit as lye
        import launch_yaml_scan as lys
        import map_yaml_helpers as myh

        self.assertEqual(lys._yaml_fn_tail("/map.yaml # note\u2028rest"), " # note\u2028rest")
        self.assertEqual(lys._unquote_scalar_head('"abc"  \t'), "abc")
        self.assertTrue(lye._sec_header_match("map_server: &ms # ok", "map_server"))
        nl_out = lye._replace_section_yaml_filename(
            "map_server:\n  yaml_filename: !!str\n    /old.yaml\n  use_sim_time: false\n",
            "map_server",
            "/new.yaml",
        )
        self.assertIn('yaml_filename: "/new.yaml"', nl_out)
        self.assertNotIn("/old.yaml", nl_out)
        flow_out = lye._replace_section_yaml_filename(
            "map_server:\n  ros__parameters: { use_sim_time: false, yaml_filename: '/old.yaml' }\n",
            "map_server",
            "/new.yaml",
        )
        self.assertIn('yaml_filename: "/new.yaml"', flow_out)
        self.assertNotIn("/old.yaml", flow_out)
        self.assertEqual(myh._block_header_kind("k: !!str |"), "scalar")
        self.assertEqual(myh._block_header_kind("k: &anc"), "empty")
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "base.yaml")
            dst = os.path.join(td, "out.yaml")
            with open(src, "w", encoding="utf-8-sig") as f:
                f.write("amcl:\n  ros__parameters:\n    use_sim_time: false\n")
            lg.write_runtime_nav2_params(base_path=src, out_path=dst, kin={})
            with open(dst, "r", encoding="utf-8") as f:
                self.assertFalse(f.read().startswith("\ufeff"))

    def test_mqtt_switch_dedup_floor_slug_mirror_and_web_status(self):
        from mqtt_bridge import MqttBridge
        from web import paths as wp
        import web_status as ws

        mb = object.__new__(MqttBridge)
        mb.prefix = "p"
        mb.client = MagicMock()
        mb._valid_zone_id = lambda z: z.get("id")
        mb._ko_state_payload = lambda z: "ON"
        mb._publish_switch_states([{"id": "ko1"}, {"id": "ko1"}, {"id": "ko2"}], "keepout")
        self.assertEqual(mb.client.publish.call_count, 2)

        self.assertEqual(wp._resolve_new_floor_id("Upstairs", "", {"UPSTAIRS"}), "upstairs_2")
        with tempfile.TemporaryDirectory() as td:
            ckpt = os.path.join(td, "checkpoint")
            os.makedirs(ckpt)
            with patch("web.paths.get_ha_mirror_dir", return_value=td):
                wp._remove_floor_mirror_dir("MAIN_FLOOR", td, remaining_ids={"CHECKPOINT"})
            self.assertTrue(os.path.isdir(ckpt))
        self.assertFalse(ws._floor_matches_want({"id": 123, "name": "Main"}, "main"))
        self.assertFalse(ws._floor_matches_want({"id": "   ", "name": "Main"}, "main"))
        self.assertTrue(ws._floor_matches_want({"id": "main", "name": "Main"}, "main"))


class TestRoomColorPicker(unittest.TestCase):
    def test_normalize_room_color_and_rename_persistence(self):
        import room_partition as rp
        from zones_manager import ZonesManager
        from zones_meta_helpers import normalize_room_color

        self.assertEqual(normalize_room_color(" #38BDF8 "), "#38bdf8")
        self.assertIsNone(normalize_room_color(None))
        self.assertIsNone(normalize_room_color("   "))
        with self.assertRaises(TypeError):
            normalize_room_color(123)
        with self.assertRaises(ValueError):
            normalize_room_color("blue")

        with tempfile.TemporaryDirectory() as td:
            zm = ZonesManager(os.path.join(td, "zones.json"))
            zm.data["cleaning_zones"] = [{"id": "r1", "name": "Hall", "color": "#38bdf8", "polygon": [[0, 0], [1, 0], [1, 1]]}]
            zm.data["room_labels"] = []
            out = zm.rename_room("r1", "Entry", "#F472B6")
            self.assertEqual(out["color"], "#f472b6")
            self.assertTrue(out["color_custom"])
            self.assertTrue(zm.data["room_labels"][0]["color_custom"])
            with self.assertRaises(ValueError):
                zm.rename_room("r1", "Entry", "#xyz")

            import numpy as np
            room_objs = [{"mask": np.array([[True]], dtype=bool), "polygon": [[0, 0], [0.1, 0], [0.1, 0.1]], "label_xy": [0.05, 0.05], "area_m2": 0.01}]
            existing = [{"id": "r1", "name": "Entry", "color": "#f472b6", "color_custom": True, "anchor": [0.05, 0.05]}]
            meta = {"width": 1, "height": 1, "resolution": 0.1, "origin": [0.0, 0.0]}
            nz, nl = rp._build_zones_and_labels(room_objs, existing, [], meta, lambda s, fb: s.lower() or fb, lambda b, _u: b)
            self.assertEqual(nz[0]["color"], "#f472b6")
            self.assertTrue(nz[0]["color_custom"])
            self.assertTrue(nl[0]["color_custom"])


class TestLiveObsLayerAndPreviewSpeed(unittest.TestCase):
    def test_live_obs_layer_flag_and_render(self):
        import io
        import numpy as np
        from PIL import Image
        from web.map_render import _render_composite_map_png
        from web.routes_map_helpers import parse_layer_flags

        _sl, _si, flags_off = parse_layer_flags({"legs": "1", "live_obs": "0"})
        self.assertFalse(flags_off["live_obs"])
        _sl, _si, flags_def = parse_layer_flags({"legs": "1"})
        self.assertTrue(flags_def["live_obs"])

        with tempfile.TemporaryDirectory() as td:
            base_pgm = os.path.join(td, "map.pgm")
            live_pgm = os.path.join(td, "live.pgm")
            Image.fromarray(np.full((10, 10), 254, dtype=np.uint8)).save(base_pgm)
            live_arr = np.full((10, 10), 254, dtype=np.uint8)
            live_arr[5, 5] = 0
            Image.fromarray(live_arr).save(live_pgm)
            paths = {"MAP_PGM": base_pgm, "MAP_LIDAR_PGM": os.path.join(td, "l.pgm"), "MAP_IR_PGM": os.path.join(td, "i.pgm"), "MAP_DISPLAY_PGM": base_pgm, "LIVE_ENV_PGM": live_pgm, "SENSOR_FEATURES_JSON": os.path.join(td, "f.json")}
            with Image.open(io.BytesIO(_render_composite_map_png(paths=paths, layer_flags={"live_obs": False, "legs": False, "lidar": False, "ir_both": False, "ir_only": False, "glass": False, "low": False, "recessed": False}))) as im_off:
                px_off = np.array(im_off)[5, 5].tolist()
            with Image.open(io.BytesIO(_render_composite_map_png(paths=paths, layer_flags={"live_obs": True, "legs": False, "lidar": False, "ir_both": False, "ir_only": False, "glass": False, "low": False, "recessed": False}))) as im_on:
                px_on = np.array(im_on)[5, 5].tolist()
            self.assertEqual(px_off, [248, 250, 252])
            self.assertNotEqual(px_on, px_off)

    def test_pocket_dmap_insertion_stamp_slice_and_coarse_dijkstra(self):
        import numpy as np
        from grid_ops import _solve_coarse_dijkstra
        from planner.cell_order import insert_pockets_min_cost
        from planner.pocket_planner import _stamp_segment

        nav = np.ones((40, 40), dtype=bool)
        nav[15:25, 10:30] = False
        runs = [((5.0, 5.0), (5.0, 35.0)), ((35.0, 5.0), (35.0, 35.0))]
        pockets = [((30.0, 6.0), (30.0, 12.0))]
        out = insert_pockets_min_cost(runs, pockets, nav, res=0.05, start_rc=(5.0, 5.0))
        self.assertEqual(len(out), 3)
        self.assertEqual(set(out[1]), set(pockets[0]))

        cov = np.zeros((20, 20), dtype=bool)
        _stamp_segment(cov, (10.0, 2.0), (10.0, 17.0), brush_r=2.0)
        self.assertTrue(cov[10, 2] and cov[10, 17] and cov[8, 10] and not cov[7, 10])

        dist = _solve_coarse_dijkstra(np.ones((24, 24), dtype=bool), (2, 2), {(20, 20)}, k=2)
        self.assertTrue(np.isfinite(dist[20, 20]))
        self.assertGreater(dist[20, 20], 0.0)


if __name__ == "__main__":
    unittest.main()
