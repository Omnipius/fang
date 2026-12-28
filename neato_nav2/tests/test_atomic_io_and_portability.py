# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for atomic file helpers, mirror alias guards, and map YAML edge cases."""

import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from map_yaml import _parse_negate_num, normalize_ros_map
from map_yaml_scalars import _expand_simple_or_raw_esc, _join_quoted_cont
from web.atomic_io import atomic_copy_file, atomic_write_bytes, atomic_write_text, same_dir
from web.paths import _mirror_parent_ok, _remove_floor_mirror_dir


class AtomicIoAndPortabilityTests(unittest.TestCase):
    def test_atomic_io_writes_and_same_dir(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "sample.txt")
            atomic_write_text(p, "hello\n")
            with open(p, encoding="utf-8") as fp:
                self.assertEqual(fp.read(), "hello\n")
            atomic_write_bytes(p, b"abc")
            with open(p, "rb") as fp:
                self.assertEqual(fp.read(), b"abc")
            dst = os.path.join(td, "copy.txt")
            atomic_copy_file(p, dst)
            with open(dst, "rb") as fp:
                self.assertEqual(fp.read(), b"abc")
            self.assertTrue(same_dir(td, td))
            self.assertFalse(same_dir(td, os.path.join(td, "other")))

    def test_normalize_ros_map_rolls_back_pgm_on_yaml_error(self):
        with tempfile.TemporaryDirectory() as td:
            pgm, yml = os.path.join(td, "map.pgm"), os.path.join(td, "map.yaml")
            Image.fromarray(np.full((10, 10), 254, dtype=np.uint8), mode="L").save(pgm, format="PPM")
            with open(pgm, "rb") as fp:
                orig = fp.read()
            with open(yml, "w", encoding="utf-8") as fp:
                fp.write("image: map.pgm\nresolution: 0.05\norigin: [0, 0, 0]\nnegate: 1\n")
            real_replace = os.replace
            def _fail_yaml_replace(src, dst):
                if dst == yml:
                    raise OSError("disk full")
                return real_replace(src, dst)
            with patch("web.atomic_io.os.replace", side_effect=_fail_yaml_replace):
                with self.assertRaises(OSError):
                    normalize_ros_map(pgm, yml)
            with open(pgm, "rb") as fp:
                self.assertEqual(fp.read(), orig)

    def test_parse_negate_hex_and_scalars(self):
        self.assertEqual(_parse_negate_num("0x1", "0x1"), 1)
        self.assertEqual(_parse_negate_num("0x0", "0x0"), 0)
        with self.assertRaises(ValueError):
            _parse_negate_num("0x2", "0x2")
        self.assertEqual(_expand_simple_or_raw_esc("\\\n   x", 0, []), 5)
        self.assertEqual(_join_quoted_cont("map.pgm", '"', '"'), 'map.pgm"')
        self.assertEqual(_join_quoted_cont("map.pgm", '"   # note', '"'), 'map.pgm"   # note')

    def test_delete_main_floor_skips_clearing_aliased_active_floor_mirror(self):
        with tempfile.TemporaryDirectory() as td:
            maps_dir = os.path.join(td, "floors", "upper", "maps")
            os.makedirs(maps_dir)
            sentinel = os.path.join(maps_dir, "map.pgm")
            with open(sentinel, "wb") as fp:
                fp.write(b"keep")
            with patch.dict(os.environ, {"NEATO_HA_MIRROR_DIR": maps_dir}):
                _remove_floor_mirror_dir("main_floor", td, remaining_ids={"upper"})
            self.assertTrue(os.path.isfile(sentinel))

    def test_mirror_parent_ok_accepts_unc_style_path(self):
        with patch("web.paths.os.path.isdir", return_value=True), \
             patch("web.paths.os.path.splitdrive", return_value=(r"\\server\share", r"\neato_nav2")), \
             patch("web.paths.os.name", "nt"):
            self.assertTrue(_mirror_parent_ok(r"\\server\share\neato_nav2"))

    def test_mirror_root_normalizes_trailing_slash_before_invalid_check(self):
        from web.paths import ha_mirror_root_available
        with tempfile.TemporaryDirectory() as td:
            f = os.path.join(td, "not_a_dir")
            with open(f, "wb") as fp:
                fp.write(b"x")
            with patch.dict(os.environ, {"NEATO_HA_MIRROR_DIR": f + os.sep}):
                ok, base = ha_mirror_root_available()
            self.assertFalse(ok)
            self.assertEqual(base, os.path.normpath(f))

    def test_flow_yaml_missing_image_key_is_repaired(self):
        from map_yaml import _sync_yaml_image_if_needed
        with tempfile.TemporaryDirectory() as td:
            pgm = os.path.join(td, "map.pgm")
            yml = os.path.join(td, "map.yaml")
            with open(pgm, "wb") as fp:
                fp.write(b"P5\n1 1\n255\n\xfe")
            with open(yml, "w", encoding="utf-8") as fp:
                fp.write("{resolution: 0.05, origin: [-1.0, -2.0, 0.0]}\n")
            changed = _sync_yaml_image_if_needed(pgm, yml, {"image": "map.pgm", "resolution": 0.05, "origin": [-1.0, -2.0, 0.0]})
            self.assertTrue(changed)
            with open(yml, "r", encoding="utf-8") as fp:
                self.assertIn("image: map.pgm", fp.read())

    def test_flow_yaml_padded_image_is_repaired_and_dock_self_alias_skipped(self):
        from map_yaml import _sync_yaml_image_if_needed
        from driver.map_persistence import _dock_mirror_needed
        with tempfile.TemporaryDirectory() as td:
            pgm = os.path.join(td, "map.pgm")
            yml = os.path.join(td, "map.yaml")
            with open(pgm, "wb") as fp:
                fp.write(b"P5\n1 1\n255\n\xfe")
            with open(yml, "w", encoding="utf-8") as fp:
                fp.write('{image: "  map.pgm  ", resolution: 0.05, origin: [-1.0, -2.0, 0.0]}\n')
            self.assertTrue(_sync_yaml_image_if_needed(pgm, yml, {"image": "  map.pgm  ", "resolution": 0.05, "origin": [-1.0, -2.0, 0.0]}))
            with open(yml, "r", encoding="utf-8") as fp:
                self.assertIn("image: map.pgm", fp.read())
            cal = os.path.join(td, "dock_calibration.json")
            with patch.dict(os.environ, {"NEATO_HA_MIRROR_DIR": td}), \
                 patch("web.paths.active_paths", return_value={"dock_cal_json": cal}), \
                 patch("web.paths.ha_floor_mirror_dir", return_value=td):
                self.assertFalse(_dock_mirror_needed(cal))

    def test_tagged_single_line_flow_yaml_is_not_rewritten(self):
        from map_yaml import _sync_yaml_image_if_needed
        with tempfile.TemporaryDirectory() as td:
            pgm = os.path.join(td, "map.pgm")
            yml = os.path.join(td, "map.yaml")
            with open(pgm, "wb") as fp:
                fp.write(b"P5\n1 1\n255\n\xfe")
            raw = '{image: !!str "map.pgm", resolution: 0.05, origin: [-1.23456, -2.34567, 0.0]}\n'
            with open(yml, "w", encoding="utf-8") as fp:
                fp.write(raw)
            self.assertFalse(_sync_yaml_image_if_needed(pgm, yml, {"image": "map.pgm", "resolution": 0.05, "origin": [-1.23456, -2.34567, 0.0]}))
            with open(yml, "r", encoding="utf-8") as fp:
                self.assertEqual(fp.read(), raw)

    def test_pair_rollback_uses_backup_rename_and_mirror_slug_validation(self):
        from web.atomic_io import atomic_copy_pair
        from web.paths_cleanup import valid_floors_list_strict, mirror_needs_sync
        with tempfile.TemporaryDirectory() as td:
            sa, sb = os.path.join(td, "sa"), os.path.join(td, "sb")
            da, db = os.path.join(td, "da"), os.path.join(td, "db")
            for p, b in ((sa, b"newA"), (sb, b"newB"), (da, b"oldA"), (db, b"oldB")):
                with open(p, "wb") as fp:
                    fp.write(b)
            real_replace = os.replace
            def _fail_second(src, dst):
                if dst == db:
                    raise OSError("ENOSPC")
                return real_replace(src, dst)
            with patch("web.atomic_io.os.replace", side_effect=_fail_second):
                with self.assertRaises(OSError):
                    atomic_copy_pair(sa, sb, da, db)
            with open(da, "rb") as fa, open(db, "rb") as fb:
                self.assertEqual((fa.read(), fb.read()), (b"oldA", b"oldB"))
        colliding = {"floors": [{"id": "floor-1"}, {"id": "floor_1"}]}
        self.assertEqual(valid_floors_list_strict(colliding, lambda fl: fl["id"].replace("-", "_")), [])
        def _boom(_d):
            raise OSError("stale mount")
        self.assertEqual(mirror_needs_sync("a", "b", _boom, lambda _p: ""), "")

    def test_diagnostics_non_dict_fault_and_rotated_dock_cleanup(self):
        from diagnostics import DiagnosticsStore
        from map_yaml import _refresh_normalized_companions
        with tempfile.TemporaryDirectory() as td:
            ds = DiagnosticsStore(td)
            with open(ds.fault_path, "w", encoding="utf-8") as fp:
                fp.write("[1, 2, 3]")
            self.assertIsNone(ds.load_last_fault_full())
            self.assertIsNone(ds.load_active_error())
            maps_d = os.path.join(td, "maps")
            os.makedirs(maps_d, exist_ok=True)
            dock_parent = os.path.join(td, "dock_calibration.json")
            with open(dock_parent, "w", encoding="utf-8") as fp:
                fp.write("{}")
            _refresh_normalized_companions(os.path.join(maps_d, "map.pgm"), rotated=True)
            self.assertFalse(os.path.exists(dock_parent))

    def test_corrupt_zones_skips_keepout_overwrite_and_env_float_defaults(self):
        import importlib
        import battery_cal
        from zones_manager import ZonesManager
        with tempfile.TemporaryDirectory() as td:
            zp = os.path.join(td, "zones.json")
            ko_pgm, ko_yml = os.path.join(td, "ko.pgm"), os.path.join(td, "ko.yaml")
            with open(zp, "w", encoding="utf-8") as fp:
                fp.write("{bad")
            with open(ko_pgm, "wb") as fp:
                fp.write(b"EXISTING_MASK")
            zm = ZonesManager(zp)
            res = zm.compile_keepout_mask({"width": 10, "height": 10, "resolution": 0.05, "origin": [0, 0, 0]}, ko_pgm, ko_yml)
            self.assertTrue(res.get("skipped_corrupt"))
            with open(ko_pgm, "rb") as fp:
                self.assertEqual(fp.read(), b"EXISTING_MASK")
        with patch.dict(os.environ, {"NEATO_BATT_EMPTY_RAW_PCT": "", "NEATO_BATT_FULL_RAW_PCT": "bad"}):
            val_e, exp_e = battery_cal._env_float("NEATO_BATT_EMPTY_RAW_PCT", 10.0)
            val_f, exp_f = battery_cal._env_float("NEATO_BATT_FULL_RAW_PCT", 100.0)
            self.assertEqual((val_e, exp_e, val_f, exp_f), (10.0, False, 100.0, False))
            self.assertIsNotNone(importlib.reload(battery_cal))

    def test_hardlink_backup_keeps_original_live_and_clears_corrupt_robots_silently(self):
        from web.atomic_io import _backup_existing
        from robot_profiles import clear_deleted_floor_refs
        with tempfile.TemporaryDirectory() as td:
            dst = os.path.join(td, "map.pgm")
            with open(dst, "wb") as fp:
                fp.write(b"LIVE_DATA")
            bak = _backup_existing(dst)
            self.assertTrue(os.path.isfile(dst))
            self.assertTrue(bak and os.path.isfile(bak))
            rp = os.path.join(td, "robots.json")
            with open(rp, "w", encoding="utf-8") as fp:
                fp.write("{corrupt")
            self.assertEqual(clear_deleted_floor_refs("f2", "main_floor", td), 0)
            self.assertEqual([n for n in os.listdir(td) if ".corrupt." in n], [])
