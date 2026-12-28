# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for YAML node properties, fresh mapping artifact cleanup, firmware guards, and scan frame normalization."""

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

import map_yaml as my
import map_yaml_helpers as myh
from driver.mapping_controller import MappingControllerMixin
from driver.robot_backend import StandardRos2Backend


class YamlPropsAndFirmwareSafetyTests(unittest.TestCase):
    def test_flow_mapping_verbatim_tags_and_key_node_properties(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)
            pgm = p / "map.pgm"
            pgm.write_bytes(b"P5\n2 2\n255\n\xfe\xfe\xfe\xfe")
            yp = p / "map.yaml"
            yp.write_text(
                "{!<tag:yaml.org,2002:str> image: !<tag:yaml.org,2002:str> old.pgm, "
                "&rk resolution: !<tag:yaml.org,2002:float> 0.02, "
                "!<tag:yaml.org,2002:str> origin: [!<tag:yaml.org,2002:float> -1.5, -2.5, 0.0]}\n",
                encoding="utf-8",
            )
            meta = my.parse_map_yaml(str(yp))
            self.assertEqual((meta["image"], meta["origin"]), ("old.pgm", [-1.5, -2.5, 0.0]))
            self.assertAlmostEqual(meta["resolution"], 0.02)
            self.assertTrue(my.normalize_ros_map(str(pgm), str(yp)))
            self.assertAlmostEqual(my.parse_map_yaml(str(yp))["resolution"], 0.02)
            self.assertEqual(my.parse_map_yaml(str(yp))["image"], "map.pgm")

            yp.write_text(
                "!key image: old.pgm\n&rk resolution: 0.03\n!<tag:yaml.org,2002:str> origin:\n  - -2.0\n  - 1.0\n  - 0.0\n",
                encoding="utf-8",
            )
            bmeta = my.parse_map_yaml(str(yp))
            self.assertEqual((bmeta["image"], bmeta["resolution"], bmeta["origin"]), ("old.pgm", 0.03, [-2.0, 1.0, 0.0]))
            self.assertTrue(myh._is_image_line("!key image: old.pgm"))
            self.assertEqual(myh._replace_image_lines(["!key image: old.pgm"], "map.pgm"), ["image: map.pgm"])

    def test_fresh_mapping_save_clears_stale_artifacts_and_aux_layers(self):
        with tempfile.TemporaryDirectory() as td:
            md, mir = pathlib.Path(td) / "maps", pathlib.Path(td) / "mir"
            md.mkdir()
            mir.mkdir()
            stale_names = (
                "last_pose.json", "live_env_delta.npy",
                "map_live_plan.pgm", "map_live_plan.yaml", "sensor_features.json",
            )
            for name in stale_names:
                (md / name).write_text("stale", encoding="utf-8")
                (mir / name).write_text("stale", encoding="utf-8")
            ctrl = MappingControllerMixin()
            ctrl.mode = "mapping"
            ctrl._remap_2cm = object()
            ctrl._persist_remap_sensor_features = lambda _md: {}
            ctrl._persist_or_clear_posegraph = lambda _t, _s: False
            with patch("web.paths.active_paths", return_value={"maps_dir": str(md)}), \
                 patch("driver.mapping_controller.clear_aux_layers") as mock_aux, \
                 patch("driver.mapping_controller.rebuild_layers_from_clean"):
                ctrl._finalize_save_layers(
                    None, None, None,
                    {"lidar": None, "islands": [], "specular_mask": None},
                    0.05, 0.0, 0.0, None, [str(md), str(mir)], False,
                )
            mock_aux.assert_called_once_with(str(md))
            for name in stale_names:
                self.assertFalse((md / name).exists())
                self.assertFalse((mir / name).exists())

    def test_firmware_raw_clean_analyzer_queue_guards_and_recovery_stops(self):
        bundle = (REPO / "firmware" / "esp32_bridge" / "cordysweeps_bridge.h").read_text(encoding="utf-8")
        self.assertIn("inline void set_raw_clean_state(", bundle)
        self.assertIn("inline void analyze_raw_clean_motor_cmd(", bundle)
        vac_blk = bundle[bundle.index('if (starts_with(line, "#VAC "))'):bundle.index('if (starts_with(line, "#BRUSH "))')]
        brush_blk = bundle[bundle.index('if (starts_with(line, "#BRUSH "))'):bundle.index('if (starts_with(line, "#SIDE_BRUSH "))')]
        side_blk = bundle[bundle.index('if (starts_with(line, "#SIDE_BRUSH "))'):bundle.index('if (line == "#CLEAR_ERR")')]
        for blk, needed in ((vac_blk, 1), (brush_blk, 2), (side_blk, 2)):
            on_blk = blk[blk.rindex("} else {"):]
            self.assertLess(on_blk.index(f"if (aux_free_slots() < {needed})"), on_blk.index("desired_"))
            self.assertIn('emit_frame("#E AUX_FULL\\x1A"); return;', on_blk)
        clr_blk = bundle[bundle.index('if (line == "#CLEAR_ERR")'):bundle.index('if (line == "#UART_RECOVER")')]
        self.assertIn("if (auto_mode || passive_mode)", clr_blk)
        self.assertIn("write_uart_line(uart, cmd);", clr_blk)
        tm_off = bundle[bundle.index('if (is_testmode_off_cmd(line))'):bundle.index('} else if (istarts_with_word(line, "setmotor"))')]
        for field_reset in ("ctrl_mode = MODE_IDLE;", "v_cmd = 0.0f;", "w_cmd = 0.0f;", "move_allow_rear_touch = false;", "pending_stop_wheels = false;"):
            self.assertIn(field_reset, tm_off)
        rec_blk = bundle[bundle.index("inline void trigger_uart_recovery("):bundle.index("inline void reset_auto_state()")]
        self.assertIn("(raw_clean_motor_mask & RAW_CLEAN_VAC) || desired_vac_pct > 0", rec_blk)
        self.assertIn("(raw_clean_motor_mask & RAW_CLEAN_BRUSH) || desired_brush_rpm > 0", rec_blk)
        self.assertIn("(raw_clean_motor_mask & RAW_CLEAN_SIDE) || desired_side_brush_pct > 0", rec_blk)
        self.assertIn("desired_vac_pct = 0;", rec_blk)

    def test_standard_ros2_scan_republish_sets_base_laser_frame_id(self):
        published = []
        drv = SimpleNamespace(
            lds_min_range_m=0.16, lds_max_range_m=5.0, odom_x=0.0, odom_y=0.0, odom_th=0.0,
            pub_scan=SimpleNamespace(publish=published.append),
            _project_scan_xy=lambda *_a: [], _queue_chamfer_scan=lambda *_a: None,
        )
        src_hdr = SimpleNamespace(stamp="t1", frame_id="foreign_lidar")
        src = SimpleNamespace(header=src_hdr, angle_min=0.0, angle_increment=0.01745, ranges=[1.0] * 360)
        fake_msg = SimpleNamespace(LaserScan=lambda: SimpleNamespace(header=SimpleNamespace(stamp=None, frame_id="")))
        with patch.dict("sys.modules", {"sensor_msgs": SimpleNamespace(msg=fake_msg), "sensor_msgs.msg": fake_msg}):
            with patch.dict("os.environ", {"NEATO_PUBLISH_LASER_TF": "1"}):
                StandardRos2Backend(drv).ingest_external_scan(src)
            self.assertEqual((published[-1].header.frame_id, published[-1].header.stamp), ("base_laser", "t1"))
            self.assertEqual(src_hdr.frame_id, "foreign_lidar")
            with patch.dict("os.environ", {"NEATO_PUBLISH_LASER_TF": "0"}):
                StandardRos2Backend(drv).ingest_external_scan(src)
            self.assertEqual(published[-1].header.frame_id, "foreign_lidar")

    def test_multiline_flow_origin_verbatim_tags_and_multiline_quoted_image(self):
        with tempfile.TemporaryDirectory() as td:
            yp = pathlib.Path(td) / "map.yaml"
            for txt in (
                "image: map.pgm\nresolution: 0.05\norigin: [\n  1.0, !<tag:yaml.org,2002:float> 2.0,\n  0.5\n]\n",
                "image: map.pgm\nresolution: 0.05\norigin: [1.0,\n  2.0, !<tag:yaml.org,2002:float> 0.5]\n",
                "image: map.pgm\norigin: [\n  !<tag:yaml.org,2002:float> 1.0, !<tag:yaml.org,2002:float> 2.0,\n  0.5\n]\n",
                "image: map.pgm\norigin:\n  [\n    1.0, !<tag:yaml.org,2002:float> 2.0,\n    0.5\n  ]\n",
            ):
                yp.write_text(txt, encoding="utf-8")
                self.assertEqual(my.parse_map_yaml(str(yp))["origin"], [1.0, 2.0, 0.5])
            yp.write_text('image: "first\\\n  second.pgm"\norigin: [1.0, 2.0, 0.5]\n', encoding="utf-8")
            self.assertEqual(my.parse_map_yaml(str(yp))["image"], "firstsecond.pgm")
            yp.write_text("image: 'a''\n  b.pgm'\norigin: [1.0, 2.0, 0.5]\n", encoding="utf-8")
            self.assertEqual(my.parse_map_yaml(str(yp))["image"], "a' b.pgm")

    def test_readonly_mirror_guards_and_empty_aux_layer_cleanup(self):
        import map_layers as ml
        from driver import map_persistence as mp
        with tempfile.TemporaryDirectory() as td:
            md, mir = pathlib.Path(td) / "maps", pathlib.Path(td) / "mir"
            md.mkdir(); mir.mkdir()
            src = md / "map.pgm"
            src.write_bytes(b"P5\n2 2\n255\n\xfe\xfe\xfe\xfe")
            cal = md / "dock_calibration.json"
            cal.write_text("{}", encoding="utf-8")
            with patch("web.paths.ha_mirror_root_available", return_value=(True, str(mir))), \
                 patch("web.paths.ha_floor_mirror_dir", return_value=str(mir)), \
                 patch("web.paths.active_paths", return_value={"maps_dir": str(md), "dock_cal_json": str(cal)}):
                with patch("os.makedirs", side_effect=PermissionError("ro")):
                    self.assertFalse(ml._ensure_mirror_subdir(str(mir)))
                    mp._mirror_dock_cal_to_ha(str(cal))
                with patch("shutil.copy2", side_effect=PermissionError("ro")):
                    ml._mirror_to_ha(str(src), str(md), update_hash=False)
                with patch("map_layers.write_mirror_hash_lazy", side_effect=PermissionError("ro")):
                    ml._mirror_layer_extras(str(md), [str(src)], str(md / "map_aux.npz"), False)
            aux_p = md / "map_aux.npz"
            aux_p.write_bytes(b"stale")
            with patch("map_layers.ha_aux_path_if_default", return_value=""):
                self.assertFalse(ml._save_aux_layers(str(aux_p), {}, (2, 2)))
            self.assertFalse(aux_p.exists())

    def test_quiet_remap_clears_live_env_only_and_fresh_map_resets_dock_cal(self):
        from driver.mapping_lifecycle_helpers import maybe_clear_fresh_map_artifacts
        from driver.map_persistence import persist_dock_calibration
        with tempfile.TemporaryDirectory() as td:
            md, mir = pathlib.Path(td) / "maps", pathlib.Path(td) / "mir"
            md.mkdir(); mir.mkdir()
            for name in ("live_env_delta.npy", "map_live_plan.pgm", "map_live_plan.yaml", "last_pose.json", "sensor_features.json"):
                (md / name).write_text("x", encoding="utf-8")
                (mir / name).write_text("x", encoding="utf-8")
            maybe_clear_fresh_map_artifacts(str(md), [str(md), str(mir)], is_fresh=False)
            for name in ("live_env_delta.npy", "map_live_plan.pgm", "map_live_plan.yaml"):
                self.assertFalse((md / name).exists())
                self.assertFalse((mir / name).exists())
            for name in ("last_pose.json", "sensor_features.json"):
                self.assertTrue((md / name).exists())
                self.assertTrue((mir / name).exists())
            cal_p = md / "dock_calibration.json"
            cal_p.write_text('{"dock_wall_side":"left","dock_wall_target_m":0.9}', encoding="utf-8")
            with patch("driver.map_persistence._mirror_dock_cal_to_ha"):
                out = persist_dock_calibration(None, lambda _r: {"dock_wall_side": "none", "dock_wall_target_m": 0.0}, str(cal_p), fresh_map=True)
            self.assertEqual(out["dock_wall_side"], "none")

    def test_firmware_safe_stop_token_strip_dequeue_and_ros2_disengage_cancel(self):
        bundle = (REPO / "firmware" / "esp32_bridge" / "cordysweeps_bridge.h").read_text(encoding="utf-8")
        for needle in (
            "inline std::string strip_setmotor_tokens(",
            "inline void clear_wheels_after_stop()",
            "inline void apply_aux_dequeued_wheel_state(",
            "inline bool needs_safe_stop(bool include_auto, bool include_passive)",
            "if (needs_safe_stop(true, true))",
            "if (needs_safe_stop(false, true))",
            "if (needs_safe_stop(true, false))",
            "if (needs_safe_stop(false, false))",
        ):
            self.assertIn(needle, bundle)
        sm_blk = bundle[bundle.index('} else if (istarts_with_word(line, "setmotor"))'):bundle.index("if (auto_mode || passive_mode) {\n    if (!queue_aux(line))")]
        self.assertLess(sm_blk.index("pending_clean_off_mask |= final_off_mask;"), sm_blk.index('#E MOTOR_INTERLOCK raw'))
        self.assertLess(sm_blk.index("pending_clean_off_mask |= final_off_mask;"), sm_blk.index('#E CAP_DISABLED side_brush'))

        cancelled = []
        drv = SimpleNamespace(engaged=True, auto_mode=True, vacuum_on=True, brush_on=True, side_brush_on=True, cancel_active_goal=lambda: cancelled.append("goal"))
        be = StandardRos2Backend(drv)
        be._publish_twist = lambda *_a: True
        self.assertTrue(be.disengage()[0])
        self.assertEqual(cancelled, ["goal"])
        self.assertFalse(drv.engaged)


if __name__ == "__main__":
    unittest.main()
