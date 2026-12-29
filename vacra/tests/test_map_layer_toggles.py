#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for granular Web UI map layer toggles and query parsing."""

import io
import json
import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from map_layers import (
    IR_AGREES,
    IR_CLOSER_LOW,
    IR_PASSTHROUGH_BARRIER,
    IR_RECESSED,
    IR_UNOBSERVED,
    rebuild_layers_from_clean,
)
from web.map_render import _render_composite_map_png
from web.routes_map import _map_png_response_sync, _parse_layer_flags

OFF_WHITE = (248, 250, 252)
DARK_SLATE = (71, 85, 105)
ROYAL_BLUE = (29, 78, 216)
SKY_BLUE = (14, 165, 233)
PURPLE = (109, 40, 217)
MAGENTA = (219, 39, 119)
TEAL = (20, 184, 166)
ORANGE = (234, 88, 12)
AMBER = (202, 138, 4)


def _all_off(**overrides) -> dict:
    flags = {k: False for k in ("lidar", "legs", "ir_both", "ir_only", "glass", "low", "recessed")}
    flags.update(overrides)
    return flags


class MapLayerTogglesTests(unittest.TestCase):
    def _build_fixture(self, td: str):
        h, w = 40, 40
        nav = np.full((h, w), 254, dtype=np.uint8)
        nav[0:10, :] = 205
        nav[10, :] = 0  # north wall
        disp = nav.copy()
        disp[20:22, 20:22] = 0  # sky-blue furniture leg in free floor
        lidar = np.full((h, w), 254, dtype=np.uint8)
        lidar[0:10, :] = 205
        lidar[10, 5:15] = 0  # LiDAR hit on wall (coincides with IR_AGREES -> purple)
        lidar[10, 25:30] = 0  # LiDAR hit on wall without IR_AGREES -> royal blue
        lidar[28, 28] = 0  # LiDAR-only hit inside free floor
        ir = np.full((h, w), IR_UNOBSERVED, dtype=np.uint8)
        ir[10, 5:20] = IR_AGREES  # 5..14 both, 15..19 IR-only
        ir[12, 6] = IR_PASSTHROUGH_BARRIER
        ir[14, 6] = IR_CLOSER_LOW
        ir[16, 6] = IR_RECESSED

        p_nav = os.path.join(td, "map.pgm")
        p_disp = os.path.join(td, "map_display.pgm")
        p_lidar = os.path.join(td, "map_lidar.pgm")
        p_ir = os.path.join(td, "map_ir.pgm")
        p_sf = os.path.join(td, "sensor_features.json")
        for path, arr in ((p_nav, nav), (p_disp, disp), (p_lidar, lidar), (p_ir, ir)):
            Image.fromarray(arr, mode="L").save(path, format="PPM")
        # World coords for res=0.1, origin=(0,0), h=40: rr = 39 - y*10, cc = x*10
        feats = [
            {"id": "ovh_1", "kind": "bumper_overhang", "x": 1.2, "y": 1.9, "hits": 3},       # (20, 12)
            {"id": "pt_1", "kind": "lidar_passthrough", "x": 1.8, "y": 1.9, "hits": 2},     # (20, 18)
            {"id": "ir_1", "kind": "ir_bias", "x": 2.4, "y": 1.9, "samples": 8, "mode": "lds_closer"},  # (20, 24)
        ]
        with open(p_sf, "w", encoding="utf-8") as fh:
            json.dump(feats, fh)
        paths = {
            "MAP_PGM": p_nav,
            "MAP_DISPLAY_PGM": p_disp,
            "MAP_LIDAR_PGM": p_lidar,
            "MAP_IR_PGM": p_ir,
            "LIVE_ENV_PGM": os.path.join(td, "missing_live.pgm"),
            "SENSOR_FEATURES_JSON": p_sf,
        }
        meta = {"resolution": 0.1, "origin": [0.0, 0.0, 0.0]}
        return meta, paths

    def _px(self, meta, paths, flags, r, c):
        png = _render_composite_map_png(meta=meta, paths=paths, layer_flags=flags)
        return tuple(int(v) for v in np.array(Image.open(io.BytesIO(png)))[r, c])

    def test_default_legs_only_shows_nav_and_sky_blue_legs(self):
        with tempfile.TemporaryDirectory() as td:
            meta, paths = self._build_fixture(td)
            png = _render_composite_map_png(meta=meta, paths=paths, layer_flags=_all_off(legs=True))
            rgb = np.array(Image.open(io.BytesIO(png)))
            expected = {
                (20, 20): SKY_BLUE,
                (10, 10): DARK_SLATE,
                (10, 27): DARK_SLATE,
                (28, 28): OFF_WHITE,
                (12, 6): OFF_WHITE,
                (14, 6): OFF_WHITE,
                (16, 6): OFF_WHITE,
                (20, 12): OFF_WHITE,
                (20, 18): OFF_WHITE,
                (20, 24): OFF_WHITE,
            }
            for (r, c), color in expected.items():
                self.assertEqual(tuple(int(v) for v in rgb[r, c]), color, f"Mismatch at {(r, c)}")

    def test_rebuilt_map_still_renders_sky_blue_furniture_legs(self):
        with tempfile.TemporaryDirectory() as td:
            h, w = 40, 40
            lidar = np.full((h, w), 254, dtype=np.uint8)
            lidar[0:10, :] = 205
            lidar[10, :] = 0
            disp = lidar.copy()
            disp[20:22, 20:22] = 0
            lidar[20:22, 20:22] = 0
            rebuild_layers_from_clean(lidar, disp, td, 0.05, 0.0, 0.0)
            paths = {
                "MAP_PGM": os.path.join(td, "map.pgm"),
                "MAP_DISPLAY_PGM": os.path.join(td, "map_display.pgm"),
                "MAP_LIDAR_PGM": os.path.join(td, "map_lidar.pgm"),
                "MAP_IR_PGM": os.path.join(td, "map_ir.pgm"),
                "LIVE_ENV_PGM": os.path.join(td, "missing_live.pgm"),
                "SENSOR_FEATURES_JSON": os.path.join(td, "sensor_features.json"),
            }
            meta = {"resolution": 0.05, "origin": [0.0, 0.0, 0.0]}
            self.assertEqual(self._px(meta, paths, _all_off(legs=True), 20, 20), SKY_BLUE)
            self.assertEqual(self._px(meta, paths, _all_off(legs=True), 10, 10), DARK_SLATE)
            self.assertEqual(self._px(meta, paths, _all_off(legs=True, lidar=True), 20, 20), SKY_BLUE)
            self.assertEqual(self._px(meta, paths, _all_off(legs=True, lidar=True), 10, 10), ROYAL_BLUE)

    def test_each_individual_layer_toggles_independently(self):
        with tempfile.TemporaryDirectory() as td:
            meta, paths = self._build_fixture(td)
            self.assertEqual(self._px(meta, paths, _all_off(lidar=True), 10, 27), ROYAL_BLUE)
            self.assertEqual(self._px(meta, paths, _all_off(lidar=True), 28, 28), ROYAL_BLUE)
            self.assertEqual(self._px(meta, paths, _all_off(lidar=True), 20, 20), OFF_WHITE)
            self.assertEqual(self._px(meta, paths, _all_off(lidar=True, legs=True), 28, 28), SKY_BLUE)
            self.assertEqual(self._px(meta, paths, _all_off(ir_both=True), 10, 10), PURPLE)
            self.assertEqual(self._px(meta, paths, _all_off(ir_both=True), 10, 17), DARK_SLATE)
            # Granular IR Only must NOT paint IR+LiDAR wall cells (10, 10) magenta.
            self.assertEqual(self._px(meta, paths, _all_off(ir_only=True), 10, 17), MAGENTA)
            self.assertEqual(self._px(meta, paths, _all_off(ir_only=True), 10, 10), DARK_SLATE)
            self.assertEqual(self._px(meta, paths, _all_off(ir_only=True, lidar=True), 10, 10), ROYAL_BLUE)
            # Glass, Low/Bump, Recessed each gate both IR raster and discrete point markers.
            self.assertEqual(self._px(meta, paths, _all_off(glass=True), 12, 6), TEAL)
            self.assertEqual(self._px(meta, paths, _all_off(glass=True), 20, 18), TEAL)
            self.assertEqual(self._px(meta, paths, _all_off(glass=True), 20, 12), OFF_WHITE)
            self.assertEqual(self._px(meta, paths, _all_off(low=True), 14, 6), ORANGE)
            self.assertEqual(self._px(meta, paths, _all_off(low=True), 20, 12), ORANGE)
            self.assertEqual(self._px(meta, paths, _all_off(low=True), 20, 18), OFF_WHITE)
            self.assertEqual(self._px(meta, paths, _all_off(recessed=True), 16, 6), AMBER)
            self.assertEqual(self._px(meta, paths, _all_off(recessed=True), 20, 24), AMBER)
            self.assertEqual(self._px(meta, paths, _all_off(recessed=True), 20, 12), OFF_WHITE)

    def test_parse_layer_flags_legacy_and_granular(self):
        self.assertEqual(_parse_layer_flags({}), (True, True, None))
        self.assertEqual(_parse_layer_flags({"lidar": "1", "ir": "0"}), (True, False, None))
        self.assertEqual(_parse_layer_flags({"lidar": "0", "ir": "1"}), (False, True, None))
        self.assertEqual(_parse_layer_flags({"lidar": "FALSE", "ir": "No"}), (False, False, None))
        _sl, _si, lf_empty = _parse_layer_flags({"legs": ""})
        self.assertTrue(lf_empty["legs"])
        _sl, _si, lf = _parse_layer_flags({"legs": "1", "lidar": "0", "ir_both": "0", "ir_only": "0", "glass": "0", "low": "1", "recessed": "0"})
        self.assertEqual(lf, {"lidar": False, "legs": True, "live_obs": True, "ir_both": False, "ir_only": False, "glass": False, "low": True, "recessed": False})

    def test_map_png_response_sync_live_streaming_paths(self):
        class FakeMgr:
            def __init__(self, mode, live_png):
                self.stack_mode = mode
                self._live = live_png
                self.meta = {"resolution": 0.02, "origin": [0.0, 0.0, 0.0]}

            def get_live_map_png(self):
                return self._live

        body, status = _map_png_response_sync(FakeMgr("mapping", b"LIVE"), "composite", False, False, _all_off(legs=True))
        self.assertEqual((body, status), (b"LIVE", 200))
        body, status = _map_png_response_sync(FakeMgr("remap", b"REMAP"), "slam", False, False, None)
        self.assertEqual((body, status), (b"REMAP", 200))
        body, status = _map_png_response_sync(FakeMgr("standby", None), "slam", False, False, None)
        self.assertEqual((body, status), (None, 404))


if __name__ == "__main__":
    unittest.main()
