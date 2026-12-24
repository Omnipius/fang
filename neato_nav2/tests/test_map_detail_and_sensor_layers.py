# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for detail-preserving map cleaning, 2 cm resolution independence, and separate sensor map layers."""

import math
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from ros_stubs import install_ros_stubs  # noqa: E402

install_ros_stubs()
from coverage_planner import plan_coverage  # noqa: E402
from driver_fixtures import make_behavior_driver  # noqa: E402
import furniture_map  # noqa: E402
import map_cleaner  # noqa: E402
import map_layers  # noqa: E402
import room_partition  # noqa: E402
from web.cleaned_tracker import CleanedAreaTracker  # noqa: E402


def _make_raw_with_step_and_legs(res: float):
    # 4.0 m x 4.0 m room with a 10 cm wall step-in, a near-wall leg, and a 1-cell leg.
    n = int(round(4.0 / res))
    arr = np.full((n, n), 205, dtype=np.uint8)
    m = max(2, int(round(0.20 / res)))
    arr[m : n - m, m : n - m] = 254
    # Wall borders
    arr[m - 1, m : n - m] = 0
    arr[n - m, m : n - m] = 0
    arr[m : n - m, m - 1] = 0
    arr[m : n - m, n - m] = 0
    # 0.15 m cabinet step protruding inward from the right wall along 1.0 m span
    st_r0, st_r1 = int(round(1.5 / res)), int(round(2.5 / res))
    st_c = (n - m) - int(round(0.15 / res))
    arr[st_r0:st_r1, st_c : n - m] = 205
    arr[st_r0:st_r1, st_c] = 0
    arr[st_r0, st_c : n - m] = 0
    arr[st_r1 - 1, st_c : n - m] = 0
    # Near-wall leg ~0.10 m from the left wall
    lr, lc = int(round(1.0 / res)), m + max(2, int(round(0.10 / res)))
    leg_span = 1 if res >= 0.035 else 2
    arr[lr : lr + leg_span, lc : lc + leg_span] = 0
    # Isolated interior single-cell leg at 5 cm (2x2 at 2 cm)
    ir, ic = int(round(2.8 / res)), int(round(1.8 / res))
    arr[ir : ir + leg_span, ic : ic + leg_span] = 0
    return arr, (lr, lc), (ir, ic), (st_r0 + 2, st_c)


class MapDetailAndSensorLayersTests(unittest.TestCase):
    def test_cleaner_preserves_cabinet_steps_and_legs_5cm_and_2cm(self):
        for res in (0.05, 0.02):
            raw, (lr, lc), (ir, ic), (sr, sc) = _make_raw_with_step_and_legs(res)
            nav, disp, stats = map_cleaner.clean_occupancy_map_layers(raw, resolution=res)
            self.assertEqual(nav.shape, raw.shape)
            # Cabinet step preserved as non-free in nav and display
            self.assertLess(int(nav[sr, sc]), 100, f"step lost at res={res}")
            # Near-wall and interior legs preserved in map_display.pgm, kept clean in map.pgm
            self.assertLess(int(disp[lr, lc]), 100, f"near-wall leg lost at res={res}")
            self.assertLess(int(disp[ir, ic]), 100, f"interior leg lost at res={res}")
            self.assertGreaterEqual(int(nav[ir, ic]), 230, f"interior leg polluted AMCL nav layer at res={res}")
            self.assertGreaterEqual(stats["leg_clusters"], 2, f"expected >=2 leg clusters at res={res}")

    def test_2cm_resolution_planning_furniture_rooms_and_tracker(self):
        tmp = tempfile.mkdtemp(prefix="map2cm_")
        try:
            res = 0.02
            h, w = 150, 150  # 3.0 m x 3.0 m
            arr = np.full((h, w), 254, dtype=np.uint8)
            arr[:4, :] = arr[-4:, :] = arr[:, :4] = arr[:, -4:] = 0
            # Interior ottoman 0.40 m x 0.40 m (20 x 20 cells at 2 cm)
            arr[60:80, 60:80] = 205
            arr[60, 60:80] = arr[79, 60:80] = arr[60:80, 60] = arr[60:80, 79] = 0
            map_p = os.path.join(tmp, "map.pgm")
            Image.fromarray(arr, mode="L").save(map_p, format="PPM")
            meta = {"resolution": res, "origin": [0.0, 0.0, 0.0], "width": w, "height": h}
            zones = [{"id": "room", "name": "Room", "polygon": [[0.0, 0.0], [3.0, 0.0], [3.0, 3.0], [0.0, 3.0]]}]
            plan = plan_coverage(zones, meta, map_pgm=map_p, keepout_pgm=os.path.join(tmp, "ko.pgm"), start_xy=(0.4, 0.4))
            self.assertGreater(len(plan["zone_plans"][0]["edge_waypoints"]), 4)
            self.assertGreater(len(plan["zone_plans"][0]["stripe_waypoints"]), 2)

            # Furniture island extraction scales by area at 2 cm
            smap = {"arr": arr, "occ": arr < 100, "free": arr >= 230, "res": res, "ox": 0.0, "oy": 0.0, "h": h, "w": w}
            islands = furniture_map.extract_furniture_islands(smap)
            self.assertEqual(len(islands), 1)
            self.assertEqual(islands[0]["area"], 400)

            # Room partitioning scales divider/comp sizes at 2 cm
            zdata = {"room_dividers": [{"id": "d1", "points": [[1.5, 0.1], [1.5, 2.9]]}], "room_labels": []}
            rooms = room_partition.partition_rooms_data(zdata, meta, map_p, lambda s, f="r": s.lower(), lambda b, u: b)
            self.assertEqual(len(rooms), 2)

            # CleanedAreaTracker brush fill has zero checkerboard gaps at 2 cm
            tr = CleanedAreaTracker(meta)
            tr.stamp_pose(1.0, 1.0, 0.0)
            r0 = (h - 1) - int(round(1.0 / res))
            c_a = int(round((1.0 + 0.06) / res))
            c_b = int(round((1.0 + 0.15) / res))
            self.assertTrue(bool(np.all(tr.grid[r0 - 5 : r0 + 6, c_a : c_b + 1])))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_separate_nav_lidar_ir_layers_and_sensor_feature_decay(self):
        tmp = tempfile.mkdtemp(prefix="layers_")
        try:
            res, h, w = 0.05, 60, 60
            lidar_arr = np.full((h, w), 254, dtype=np.uint8)
            lidar_arr[:2, :] = lidar_arr[-2:, :] = lidar_arr[:, :2] = lidar_arr[:, -2:] = 0
            disp_arr = lidar_arr.copy()
            # Chair leg in display_arr must block nav layer (map.pgm) while staying free in pure LIDAR layer
            leg_r, leg_c = (h - 1) - 25, 25
            disp_arr[leg_r, leg_c] = 0
            feats = []
            obs = {
                "bumper_overhang": [(1.50, 1.50), (1.51, 1.50)],
                "ir_bias": [{"x": 1.0, "y": 2.0, "yaw": 0.0, "ir_minus_lds_mm": -25.0}] * 6
                + [{"x": 2.0, "y": 2.0, "yaw": 0.0, "ir_minus_lds_mm": 30.0}] * 6,
                "lidar_passthrough": [{"x": 0.5, "y": 0.5, "yaw": 0.0}, {"x": 0.52, "y": 0.5, "yaw": 0.0}],
            }
            feats, stats = map_layers.merge_session_observations(feats, obs)
            self.assertEqual(stats["overhang_updates"], 2)
            self.assertTrue(map_layers.save_sensor_features(feats, os.path.join(tmp, "sensor_features.json")))
            map_layers.rebuild_layers_from_clean(lidar_arr, disp_arr, tmp, res, 0.0, 0.0)

            nav_out = np.array(Image.open(os.path.join(tmp, "map.pgm")).convert("L"))
            lid_out = np.array(Image.open(os.path.join(tmp, "map_lidar.pgm")).convert("L"))
            ir_out = np.array(Image.open(os.path.join(tmp, "map_ir.pgm")).convert("L"))

            # Pure LIDAR layer stays free at chair leg, bumper overhang, and glass passthrough; nav layer blocks all three.
            ovh_r, ovh_c = (h - 1) - 30, 30
            pt_r, pt_c = (h - 1) - 10, 10
            self.assertGreaterEqual(int(lid_out[leg_r, leg_c]), 230)
            self.assertLess(int(nav_out[leg_r, leg_c]), 100)
            self.assertGreaterEqual(int(lid_out[ovh_r, ovh_c]), 230)
            self.assertLess(int(nav_out[ovh_r, ovh_c]), 100)
            self.assertGreaterEqual(int(lid_out[pt_r, pt_c]), 230)
            self.assertLess(int(nav_out[pt_r, pt_c]), 100)
            # IR layer encodes glass(10), IR-closer(40), IR-recessed(160)
            self.assertEqual(int(ir_out[pt_r, pt_c]), map_layers.IR_PASSTHROUGH_BARRIER)
            self.assertEqual(int(ir_out[(h - 1) - 40, 20]), map_layers.IR_CLOSER_LOW)
            self.assertEqual(int(ir_out[(h - 1) - 40, 40]), map_layers.IR_RECESSED)

            # Chamfer ignores ray blocks inside known lidar_passthrough zone.
            drv = make_behavior_driver()
            smap = {"occ": nav_out < 100, "free": nav_out >= 230, "h": h, "w": w, "res": res, "ox": 0.0, "oy": 0.0}
            rel_x = np.full(12, 0.80, dtype=np.float32)
            rel_y = np.linspace(-0.05, 0.05, 12, dtype=np.float32)
            blk_without = drv._chamfer_ray_blocked_frac(smap, rel_x, rel_y, 0.10, 0.50, 0.0, laser_x=0.0, laser_y=0.0, passthrough_features=[])
            blk_with = drv._chamfer_ray_blocked_frac(smap, rel_x, rel_y, 0.10, 0.50, 0.0, laser_x=0.0, laser_y=0.0, passthrough_features=[f for f in feats if f["kind"] == "lidar_passthrough"])
            self.assertGreater(blk_without, 0.5)
            self.assertEqual(blk_with, 0.0)

            # Historical sensor_features.json bumper overhangs must NOT drop the mapped-wall threshold to 1.
            drv._sensor_features = feats
            drv.amcl_pose = [1.33, 1.625, 0.0]
            ctx = {"bmask": 4, "on_mapped_wall": True, "bl": {"has_wall": True, "protrusion": False}, "lidar_overshot": False}
            self.assertEqual(drv._tap_recurring_threshold(ctx), 5)

            # Two clean pass-throughs decay moved bumper_overhang automatically.
            feats, s1 = map_layers.merge_session_observations(feats, {}, clear_pts=[(1.50, 1.50)])
            self.assertEqual(s1["removed"], 0)
            feats, s2 = map_layers.merge_session_observations(feats, {}, clear_pts=[(1.50, 1.50)])
            self.assertEqual(s2["removed"], 1)
            self.assertIsNone(map_layers.nearest_feature(feats, 1.50, 1.50, "bumper_overhang", 0.20))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
