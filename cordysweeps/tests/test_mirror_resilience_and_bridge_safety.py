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
APP_DIR = REPO / "cordysweeps" / "app"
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
        bundle = (REPO / "firmware" / "esp32_bridge" / "cordysweeps_bridge.h").read_text(encoding="utf-8")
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
        sm_blk = bundle[bundle.index('} else if (istarts_with_word(line, "setmotor"))'):bundle.index("if (auto_mode || passive_mode) {\n    if (!queue_aux(line))")]
        managed_blk = sm_blk[sm_blk.index("if (managed_mode) {"):]
        self.assertIn("clear_aux_wheel_cmds();", managed_blk)
        self.assertIn("if (auto_mode) reset_auto_motion_for_raw_wheels();", managed_blk)
        self.assertIn("pending_stop_wheels = true;", sm_blk[:sm_blk.index("if (managed_mode) {")])
        strip_blk = bundle[bundle.index("inline std::string strip_setmotor_tokens("):bundle.index("inline void clear_wheels_after_stop()")]
        self.assertIn('if (next_ws_token(cmd, saved, nxt) && iequals(nxt, "rpm")) {\n        pos = saved;', strip_blk)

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

    def test_mirror_map_pair_atomic_rolls_back_and_short_circuits_self_mirror(self):
        with tempfile.TemporaryDirectory() as td:
            md, mir = pathlib.Path(td) / "maps", pathlib.Path(td) / "mir"
            md.mkdir()
            mir.mkdir()
            (md / "map.pgm").write_bytes(b"NEW_PGM")
            (md / "map.yaml").write_text("image: map.pgm\n", encoding="utf-8")
            (mir / "map.pgm").write_bytes(b"OLD_PGM")
            (mir / "map.yaml").write_text("image: old.pgm\n", encoding="utf-8")
            real_replace = rmh.os.replace
            def fail_yaml(src, dst):
                if str(dst).endswith("map.yaml"):
                    raise OSError("disk full")
                return real_replace(src, dst)
            with patch("web.routes_map_helpers.os.replace", side_effect=fail_yaml):
                self.assertFalse(rmh.mirror_map_pair_atomic(str(md / "map.pgm"), str(md / "map.yaml"), str(mir)))
            self.assertEqual((mir / "map.pgm").read_bytes(), b"OLD_PGM")
            self.assertEqual((mir / "map.yaml").read_text(encoding="utf-8"), "image: old.pgm\n")
            self.assertEqual([p.name for p in mir.glob("*.tmp.*")], [])
            calls = []
            rmh.safe_mirror_restored_layers(str(md), str(md), True, ("map_lidar.pgm",), lambda *a: calls.append(a))
            self.assertEqual(calls, [])
            self.assertEqual(wp._mirror_needs_sync(str(md), str(md)), "")
            with patch("web.paths.ha_mirror_root_available", return_value=(True, str(md))), \
                 patch("web.paths.active_paths", return_value={"map_pgm": str(md / "map.pgm")}):
                self.assertFalse(fm._ha_mirror_matches(str(md / "map.pgm"), str(md)))
            self.assertEqual(fm._dedupe_abs_paths([str(md / "map.pgm"), str(md / "." / "map.pgm")]), [str(md / "map.pgm")])

    def test_atomic_writers_clean_temp_files_on_failure(self):
        import kinematics_calibrator_helpers as kch
        import map_yaml_helpers as myh
        import numpy as np
        with tempfile.TemporaryDirectory() as td:
            src, dst = pathlib.Path(td) / "src.pgm", pathlib.Path(td) / "dst.pgm"
            src.write_bytes(b"P5\n2 2\n255\n\xfe\xfe\xfe\xfe")
            with patch("web.routes_map_helpers.os.replace", side_effect=OSError("fail")):
                with self.assertRaises(OSError):
                    rmh.copy_map_atomic(str(src), str(dst))
            with patch("furniture_map.os.replace", side_effect=OSError("fail")):
                with self.assertRaises(OSError):
                    fm._atomic_save_pgm(str(dst), np.zeros((2, 2), dtype=np.uint8))
            raw_dir = pathlib.Path(td) / "mir"
            raw_dir.mkdir()
            (pathlib.Path(td) / "map.raw.pgm").write_bytes(b"raw")
            with patch("os.replace", side_effect=OSError("fail")):
                with self.assertRaises(OSError):
                    myh._copy_raw_backup_to_mirror(td, str(raw_dir), str(src))
                kch.mirror_json_atomic(str(raw_dir / "kin.json"), {"wheel_base_m": 0.25})
            self.assertEqual(list(pathlib.Path(td).rglob("*.tmp.*")), [])

    def test_paths_reject_file_mirror_root_and_posix_root_on_windows(self):
        with tempfile.TemporaryDirectory() as td:
            f = pathlib.Path(td) / "not_a_dir"
            f.write_text("x", encoding="utf-8")
            with patch.dict("os.environ", {"NEATO_HA_MIRROR_DIR": str(f)}):
                ok, _ = wp.ha_mirror_root_available()
                self.assertFalse(ok)
        with patch("web.paths.os.name", "nt"):
            self.assertFalse(wp._mirror_parent_ok("/homeassistant/neato_nav2"))

    def test_yaml_consecutive_props_folded_flow_scalar_and_origin_atom_state(self):
        with tempfile.TemporaryDirectory() as td:
            yp = pathlib.Path(td) / "map.yaml"
            yp.write_text('&root\n!<tag:yaml.org,2002:map>\n{image: "my\n  map.pgm", resolution: 0.05, origin: [1.0, 2.0, 0.0]}\n', encoding="utf-8")
            meta = my.parse_map_yaml(str(yp))
            self.assertEqual(meta["image"], "my map.pgm")
            self.assertEqual(meta["origin"], [1.0, 2.0, 0.0])
            self.assertFalse(mys._opens_flow_tag("a < b", 2))
            self.assertTrue(mys._opens_flow_tag("!<tag>", 1))
            applied = []
            buf, kept = mys.step_origin_flow({}, '[1.0, "2.0', ' # not comment"] # tail', my._strip_flow_comments, lambda _m, txt: applied.append(txt))
            self.assertIsNone(buf)
            self.assertTrue(kept)
            self.assertEqual(applied, ['[1.0, "2.0\n # not comment"]'])

    def test_explorer_backoff_cal_rear_abort_and_srv_stop_calibrator(self):
        moves = []
        drv = SimpleNamespace(
            rx_stop_ev=threading.Event(),
            goal_cancel_ev=threading.Event(),
            kinematics={},
            last_ranges=[2.0] * 360,
            sock=None,
            engaged=True,
            auto_mode=True,
            cancel_active_goal=lambda: None,
            _send_line=lambda _s: None,
            execute_move_primitive=lambda *a, **kw: moves.append((a, kw)),
        )
        exp = FrontierExplorer(drv)
        exp._stop_ev.set()
        exp._safe_backoff()
        self.assertEqual(moves, [])
        from driver.auto_calibrator_helpers import back_off_rear_wall
        back_off_rear_wall(drv, lambda *_a: 2.0, {}, aborted=True)
        self.assertEqual(moves, [])
        cal = MagicMock()
        drv._auto_calibrator = cal
        drv._frontier_explorer = None
        res = SimpleNamespace(success=False, message="")
        with patch("driver.driver_services.maybe_backend_trigger", return_value=False):
            DriverServicesMixin.srv_stop(drv, SimpleNamespace(), res)
        cal.stop.assert_called_once()

    def test_firmware_safe_stop_managed_aux_full_and_tx_fail_close(self):
        bundle = (REPO / "firmware" / "esp32_bridge" / "cordysweeps_bridge.h").read_text(encoding="utf-8")
        for needle in (
            "inline void reset_auto_motion_for_raw_wheels()",
            "if (needs_safe_stop(false, false)) send_safe_stop(uart);",
            "if (wheel_act && aux_free_slots() < 1) {",
            "if (client_fd < 0) break;",
            "if (uart && tcp_tx_failed) {",
        ):
            self.assertIn(needle, bundle)
        sm_blk = bundle[bundle.index('} else if (istarts_with_word(line, "setmotor"))'):bundle.index("if (auto_mode || passive_mode) {\n    if (!queue_aux(line))")]
        managed_blk = sm_blk[sm_blk.index("if (managed_mode) {"):]
        self.assertLess(managed_blk.index("if (wheel_act && aux_free_slots() < 1)"), managed_blk.index("reset_auto_motion_for_raw_wheels();"))
        rx_blk = bundle[bundle.index("inline void on_uart_rx("):bundle.index("// Legacy 1-arg wrapper")]
        self.assertEqual(rx_blk.count("flush_tx(uart);"), 2)
        self.assertNotIn("flush_tx();", rx_blk)


if __name__ == "__main__":
    unittest.main()
