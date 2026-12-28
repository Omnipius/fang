# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for mirror writability resilience, YAML flow/quote edge cases, bridge disconnect safety, and explorer stop."""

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

import furniture_map as fm
import map_yaml as my
import map_yaml_scalars as mys
from driver import map_persistence as mp
from driver.driver_services import DriverServicesMixin
from driver.frontier_explorer import FrontierExplorer
from web import paths as wp
from web import routes_map_helpers as rmh


class MirrorResilienceTests(unittest.TestCase):
    def test_readonly_mirror_resilience_across_restore_furniture_and_posegraph(self):
        with tempfile.TemporaryDirectory() as td:
            md, mir = pathlib.Path(td) / "maps", pathlib.Path(td) / "mir"
            md.mkdir()
            (md / "map.pgm").write_bytes(b"P5\n2 2\n255\n\xfe\xfe\xfe\xfe")
            (md / "map.posegraph").write_bytes(b"pg")
            with patch("web.paths.ha_mirror_root_available", return_value=(True, str(mir))), \
                 patch("web.paths.active_paths", return_value={"map_pgm": str(md / "map.pgm")}):
                with patch("os.makedirs", side_effect=PermissionError("ro")):
                    self.assertFalse(rmh.ensure_mirror_target_dir(str(mir)))
                    rmh.safe_mirror_restored_layers(str(md), str(mir), False, (), lambda *_a: None)
                    self.assertFalse(fm._ha_mirror_matches(str(md / "map.pgm"), str(mir)))
                    mp._copy_pg_ext(str(md), str(mir), "map", ".posegraph", "tok")
                with patch("web.paths.ha_floor_mirror_dir", return_value=str(mir)), \
                     patch("web.paths.write_mirror_hash", side_effect=PermissionError("ro")):
                    fm._sync_mirror_hash_after_commit(True, str(md / "map.pgm"))
                with patch.object(fm, "_commit_single_target", side_effect=PermissionError("ro")):
                    self.assertFalse(fm._try_commit_target(str(mir / "map.pgm"), str(md / "map.pgm"), (2, 2), [], {str(mir / "map.pgm")}))

    def test_relative_mirror_dir_without_slash_uses_cwd_parent(self):
        with tempfile.TemporaryDirectory() as td, \
             patch.dict("os.environ", {"NEATO_HA_MIRROR_DIR": "ha_mirror_rel"}), \
             patch("os.path.isdir", side_effect=lambda p: p == "."), \
             patch("web.paths.os.path.abspath", return_value=str(pathlib.Path(td) / "ha_mirror_rel")):
            ok, base = wp.ha_mirror_root_available()
            self.assertTrue(ok)
            self.assertEqual(base, "ha_mirror_rel")


class YamlFlowAndQuoteTests(unittest.TestCase):
    def test_flow_mapping_leading_properties_without_doc_marker(self):
        samples = (
            "!<tag:yaml.org,2002:map> {image: custom.pgm, resolution: 0.02, origin: [-1.0, -2.0, 0.5]}\n",
            "&root {image: custom.pgm, resolution: 0.02, origin: [-1.0, -2.0, 0.5]}\n",
            "&root !<tag:yaml.org,2002:map> {image: custom.pgm, resolution: 0.02, origin: [-1.0, -2.0, 0.5]}\n",
            "!<tag:yaml.org,2002:map>\n{image: custom.pgm, resolution: 0.02, origin: [-1.0, -2.0, 0.5]}\n",
        )
        with tempfile.TemporaryDirectory() as td:
            yp = pathlib.Path(td) / "map.yaml"
            for txt in samples:
                yp.write_text(txt, encoding="utf-8")
                meta = my.parse_map_yaml(str(yp))
                self.assertEqual((meta["image"], meta["origin"]), ("custom.pgm", [-1.0, -2.0, 0.5]))
                self.assertAlmostEqual(meta["resolution"], 0.02)

    def test_multiline_quoted_blank_lines_and_flow_escape_state(self):
        cases = (
            ('image: "foo\n\nbar.pgm"\n', "foo\nbar.pgm"),
            ("image: 'foo\n\nbar.pgm'\n", "foo\nbar.pgm"),
            ('image: "a\n  \n  b.pgm"\n', "a\nb.pgm"),
            ('image: "a\\\n\nb.pgm"\n', "a\nb.pgm"),
            ('image: "a\\\n\n\nb.pgm"\n', "a\n\nb.pgm"),
            ("image: 'foo\n\n'\n", "foo\n"),
        )
        with tempfile.TemporaryDirectory() as td:
            yp = pathlib.Path(td) / "map.yaml"
            for txt, expected in cases:
                yp.write_text(txt, encoding="utf-8")
                self.assertEqual(my.parse_map_yaml(str(yp))["image"], expected)
            yp.write_text('origin: [\n  !<tag:example.com/a]b> 1.5,\n  2.5,\n  0.25\n]\n', encoding="utf-8")
            self.assertEqual(my.parse_map_yaml(str(yp))["origin"], [1.5, 2.5, 0.25])
            self.assertEqual(mys.step_origin_flow({}, "[", '  "1.5]0",', lambda s: s, lambda *_a: None), ('[ "1.5]0",', True))
            self.assertEqual(mys.step_origin_flow({}, "[", "  !<tag:example.com/a]b> 1.5,", lambda s: s, lambda *_a: None), ("[ !<tag:example.com/a]b> 1.5,", True))
        self.assertEqual(mys.split_flow_list_items('"a\\", b", 2.0, 0.5'), ['"a\\", b"', " 2.0", " 0.5"])
        self.assertFalse(mys._has_unquoted_key_colon('"a\\": b"'))
        self.assertEqual(mys.split_flow_list_items('!<tag:x"y> 1.0, 2.0, 0.5'), ['!<tag:x"y> 1.0', " 2.0", " 0.5"])


class BridgeSafetyAndExplorerStopTests(unittest.TestCase):
    def test_firmware_tx_failure_interlock_clear_move_guard_and_raw_clean_off(self):
        bundle = (REPO / "config" / "comp" / "nav2_tcp_bridge.h").read_text(encoding="utf-8")
        for needle in (
            "inline bool tcp_tx_failed = false;",
            "inline void flush_tx(esphome::uart::UARTComponent *uart = nullptr)",
            "if (listen_fd >= 0 || client_fd >= 0 || needs_safe_stop(true, true))",
            "else if (needs_safe_stop(true, true)) {\n        send_safe_stop(uart);",
            "if (motors_active || wheels_moving || (client_fd < 0 && needs_safe_stop(true, true)))",
            "move_allow_rear_touch = (touch != 0 && dist_mm < 0.0f);",
            "} else if (!wheels_moving && raw_clean_motor_mask == 0 && no_desired_clean) {",
        ):
            self.assertIn(needle, bundle)
        sm_blk = bundle[bundle.index('} else if (starts_with(line, "SetMotor"))'):bundle.index("if (auto_mode || passive_mode) {\n    if (!queue_aux(line))")]
        self.assertLess(sm_blk.index("clear_aux_wheel_cmds();"), sm_blk.index('#E CAP_DISABLED side_brush'))
        self.assertLess(sm_blk.index("clear_aux_wheel_cmds();"), sm_blk.index('#E MOTOR_INTERLOCK raw'))
        self.assertIn("if (auto_mode) {\n        ctrl_mode = MODE_IDLE;", sm_blk)
        strip_blk = bundle[bundle.index("inline std::string strip_setmotor_tokens("):bundle.index("inline void clear_wheels_after_stop()")]
        self.assertIn('if (next_ws_token(cmd, saved, nxt) && nxt == "RPM") {\n        pos = saved;', strip_blk)

    def test_srv_stop_does_not_set_rx_stop_ev_on_frontier_explorer(self):
        drv = SimpleNamespace(
            rx_stop_ev=threading.Event(),
            goal_cancel_ev=threading.Event(),
            _auto_calibrator=None,
            sock=None,
            engaged=True,
            auto_mode=True,
            cancel_active_goal=lambda: None,
            _send_line=lambda _s: None,
        )
        exp = FrontierExplorer(drv)
        drv._frontier_explorer = exp
        res = SimpleNamespace(success=False, message="")
        with patch("driver.driver_services.maybe_backend_trigger", return_value=False):
            DriverServicesMixin.srv_stop(drv, SimpleNamespace(), res)
        self.assertTrue(res.success)
        self.assertFalse(drv.rx_stop_ev.is_set())
        self.assertTrue(drv.goal_cancel_ev.is_set())


if __name__ == "__main__":
    unittest.main()
