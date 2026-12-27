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
APP_DIR = REPO / "neato_nav2" / "app"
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
        bundle = (REPO / "config" / "comp" / "nav2_tcp_bridge.h").read_text(encoding="utf-8")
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
        tm_off = bundle[bundle.index('if (line == "TestMode Off")'):bundle.index('} else if (starts_with(line, "SetMotor"))')]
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


if __name__ == "__main__":
    unittest.main()
