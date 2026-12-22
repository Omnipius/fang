# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for physics-based ray-bleed pruning, furniture multi-layer classification, and 2cm builder guards."""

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
from driver.remap_2cm_builder import Remap2cmBuilder  # noqa: E402
import map_cleaner  # noqa: E402
import map_furniture_layers  # noqa: E402
import map_layers  # noqa: E402
from map_ray_prune import prune_ray_bleed_lobes  # noqa: E402
from poly_regularize import _collapse_short_cardinal_blips, _regularize_poly  # noqa: E402


class MultilayerMapReconstructionTests(unittest.TestCase):
    def test_specular_fan_pruned_behind_perforated_range_barrier(self):
        res = 0.02
        h, w = 160, 180  # 3.2m x 3.6m
        raw = np.full((h, w), 205, dtype=np.uint8)
        # Main kitchen room free area x in [1.4, 3.2] -> cols [70..160], y in [0.4, 2.8] -> rows [20..140]
        raw[20:140, 70:160] = 254
        raw[19, 70:160] = raw[140, 70:160] = 0
        raw[20:140, 160] = 0
        # West wall with perforated specular range gap (8 cm gaps bridged by 6 cm closing)
        raw[20:140, 69] = 0
        for gap_r in (68, 76, 84, 92):
            raw[gap_r : gap_r + 3, 69] = 254
        # Unwalled specular reflection cone bleeding west to col 15
        for rr in range(55, 110):
            span = max(2, 50 - abs(rr - 82))
            raw[rr, max(10, 68 - span) : 68] = 254
        pruned, spec_bar, stats = prune_ray_bleed_lobes(raw, resolution=res)
        self.assertGreater(stats["pruned_bleed_cells"], 400)
        self.assertFalse(bool(np.any(pruned[60:105, 15:60])))
        self.assertTrue(bool(np.any(spec_bar[60:105, 66:73])))
        # Main room stays intact
        self.assertTrue(bool(np.all(pruned[40:120, 90:140])))

    def test_window_ray_horns_pruned_while_stepped_wall_kept(self):
        res = 0.02
        h, w = 160, 220
        raw = np.full((h, w), 205, dtype=np.uint8)
        # Room with 3 flat stepped north panes: rows 55 (west), 52 (mid), 49 (east)
        raw[55:130, 20:80] = 254
        raw[52:130, 80:140] = 254
        raw[49:130, 140:200] = 254
        raw[55, 20:80] = raw[52, 80:140] = raw[49, 140:200] = 0
        raw[130, 20:200] = 0
        raw[55:130, 19] = raw[49:130, 200] = 0
        # Two outward unwalled glass ray horns shooting north past panes
        raw[12:55, 55:64] = 254
        raw[55, 56:63] = 254
        raw[10:49, 162:171] = 254
        raw[49, 163:170] = 254
        pruned, _spec, stats = prune_ray_bleed_lobes(raw, resolution=res)
        self.assertGreater(stats["pruned_bleed_cells"], 300)
        self.assertFalse(bool(np.any(pruned[10:40, 50:70])))
        self.assertFalse(bool(np.any(pruned[10:40, 158:176])))
        # All 3 stepped interior floor bands stay preserved
        self.assertTrue(bool(pruned[57, 50]))
        self.assertTrue(bool(pruned[54, 110]))
        self.assertTrue(bool(pruned[51, 170]))

    def test_solid_ottoman_and_overhang_coffee_table_multilayer(self):
        tmp = tempfile.mkdtemp(prefix="ml_furn_")
        try:
            res, h, w = 0.02, 200, 240
            raw = np.full((h, w), 205, dtype=np.uint8)
            raw[20:180, 20:220] = 254
            raw[19, 20:220] = raw[180, 20:220] = raw[20:180, 19] = raw[20:180, 220] = 0
            # Solid ottoman 38x38 cells (76x76 cm) with grazed top rows missing
            raw[65:98, 150:188] = 205
            raw[97, 150:188] = raw[65:98, 150] = raw[65:98, 187] = 0
            raw[65:70, 155:180] = 254  # grazed partial top edge
            # Open-shelf coffee table 36x76 cells (72x152 cm): 4 corner legs + irregular shelf object
            raw[60:136, 55:91] = 205
            raw[60:64, 55:59] = raw[60:64, 87:91] = raw[132:136, 55:59] = raw[132:136, 87:91] = 0
            raw[60, 59:87] = raw[135, 59:87] = 0
            raw[75:120, 57:89] = 254  # open under-table cavity seen by LIDAR
            raw[90:102, 66:78] = 0    # irregular object sitting on internal shelf

            rec = map_cleaner.reconstruct_multilayer_maps(raw, resolution=res)
            map_layers.save_sensor_features([], os.path.join(tmp, "sensor_features.json"))
            map_layers.rebuild_layers_from_clean(
                rec["nav"], rec["display"], tmp, res, 0.0, 0.0,
                raw_arr=raw, islands=rec["islands"], specular_mask=rec["specular_mask"],
            )
            nav = np.array(Image.open(os.path.join(tmp, "map.pgm")).convert("L"))
            lid = np.array(Image.open(os.path.join(tmp, "map_lidar.pgm")).convert("L"))
            ir = np.array(Image.open(os.path.join(tmp, "map_ir.pgm")).convert("L"))

            shelf_islands = [i for i in rec["islands"] if i["is_overhang_shelf"]]
            solid_islands = [i for i in rec["islands"] if i["snapped_rect"] and not i["is_overhang_shelf"]]
            self.assertEqual(len(shelf_islands), 1)
            self.assertEqual(len(solid_islands), 1)
            # Coffee table: solid rectangle in Nav, irregular shelf object + free cavity in LIDAR, IR_CLOSER_LOW overhang
            self.assertNotEqual(int(nav[95, 72]), 254)
            self.assertEqual(int(lid[80, 72]), 254)
            self.assertEqual(int(lid[95, 72]), 0)
            self.assertTrue(bool(np.any(ir[60:136, 55:91] == map_layers.IR_CLOSER_LOW)))
            # Solid ottoman stays solid on Nav, LIDAR, and IR_AGREES
            ob0, ob1, oc0, oc1 = solid_islands[0]["bbox"]
            self.assertEqual(int(lid[ob0, (oc0 + oc1) // 2]), 0)
            self.assertEqual(int(ir[ob0, (oc0 + oc1) // 2]), map_layers.IR_AGREES)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_single_run_far_overhang_not_stamped_when_multi_run_enabled(self):
        lid = np.full((100, 100), 254, dtype=np.uint8)
        lid[:2, :] = lid[-2:, :] = lid[:, :2] = lid[:, -2:] = 0
        feats = [
            {"id": "ovh_single", "kind": "bumper_overhang", "x": 1.0, "y": 1.0, "radius_m": 0.04, "hits": 3, "runs_seen": 1},
            {"id": "ovh_multi", "kind": "bumper_overhang", "x": 1.4, "y": 1.0, "radius_m": 0.04, "hits": 2, "runs_seen": 2},
        ]
        nav = map_layers.apply_features_to_nav_map(lid, feats, 0.02, 0.0, 0.0, require_multi_run_far=True)
        # Single-run far overhang ignored; multi-run overhang stamped.
        self.assertGreaterEqual(int(nav[99 - 50, 50]), 230)
        self.assertLess(int(nav[99 - 50, 70]), 100)

    def test_remap_2cm_builder_tracks_visited_ir_and_barrier_carve_guard(self):
        b = Remap2cmBuilder(resolution=0.02, pad_m=0.2)
        smap = {"w": 80, "h": 80, "res": 0.05, "ox": -0.5, "oy": -0.5}
        self.assertTrue(b.ensure_initialized(smap))
        # Seed a strong close-range stainless/glass barrier line at x=0.80m
        bc = int(round((0.80 - b.ox) * b.inv_res))
        br0 = (b.h - 1) - int(round((0.60 - b.oy) * b.inv_res))
        br1 = (b.h - 1) - int(round((-0.60 - b.oy) * b.inv_res))
        b.log_odds[br0 : br1 + 1, bc] = 3.0
        b.close_hits[br0 : br1 + 1, bc] = 3
        b.obs_mask[br0 : br1 + 1, bc] = True

        # Record IR passthrough & recessed observations
        for _ in range(3):
            b.record_ir_sample(0.60, 0.0, 1.5708, ir_mm=30.0, lds_mm=100.0, right_range_m=1.2)
            b.record_ir_sample(0.60, 0.2, 1.5708, ir_mm=95.0, lds_mm=45.0, right_range_m=0.2)

        # Integrate a scan whose east rays shoot 2.0m straight through the strong barrier line
        ranges = [1.5] * 360
        for d in range(350, 360):
            ranges[d] = 2.0
        for d in range(0, 11):
            ranges[d] = 2.0
        self.assertTrue(b.integrate_scan(smap, ranges, 0.30, 0.0, 0.0, laser_x=0.0, laser_y=0.0))
        aux = b.export_aux_layers()
        self.assertTrue(bool(np.any(aux["visited"])))
        self.assertGreaterEqual(int(np.max(aux["ir_passthrough"])), 2)
        self.assertGreaterEqual(int(np.max(aux["ir_recessed"])), 2)
        # Cells behind the strong barrier (x=1.40m) must NOT have been carved free
        fc_behind = int(round((1.40 - b.ox) * b.inv_res))
        fr_mid = (b.h - 1) - int(round((0.0 - b.oy) * b.inv_res))
        self.assertGreaterEqual(float(b.log_odds[fr_mid, fc_behind]), -0.01)

    def test_ir_world_coords_and_zero_offset(self):
        import math

        b = Remap2cmBuilder(resolution=0.02, pad_m=0.2)
        smap = {"w": 80, "h": 80, "res": 0.05, "ox": -0.5, "oy": -0.5}
        self.assertTrue(b.ensure_initialized(smap))
        d_half = 0.168
        w_zero = 50.0
        # Heading north (pi/2): right-side IR points east (+x)
        # 1) Recessed: lds=40mm, raw ir=130mm -> ir_gap=80mm (> 40+25), hits at x = 0.60 + d_half + 0.040
        b.record_ir_sample(0.60, 0.0, math.pi / 2.0, ir_mm=130.0, lds_mm=40.0, right_range_m=0.2, wall_zero_mm=w_zero, d_half_w=d_half)
        exp_rec_c = int(round((0.60 + d_half + 0.040 - b.ox) * b.inv_res))
        exp_rec_r = (b.h - 1) - int(round((0.0 - b.oy) * b.inv_res))
        self.assertEqual(int(b.ir_recessed_hits[exp_rec_r, exp_rec_c]), 1)
        # 2) Closer: lds=90mm, raw ir=85mm -> ir_gap=35mm (< 90-25), hits at x = 0.60 + d_half + 0.035
        b.record_ir_sample(0.60, 0.2, math.pi / 2.0, ir_mm=85.0, lds_mm=90.0, right_range_m=0.25, wall_zero_mm=w_zero, d_half_w=d_half)
        exp_cls_c = int(round((0.60 + d_half + 0.035 - b.ox) * b.inv_res))
        exp_cls_r = (b.h - 1) - int(round((0.2 - b.oy) * b.inv_res))
        self.assertEqual(int(b.ir_closer_hits[exp_cls_r, exp_cls_c]), 1)
        # 3) Passthrough: raw ir=75mm -> ir_gap=25mm (<=40), right_range_m=1.2, hits at x = 0.60 + d_half + 0.025
        b.record_ir_sample(0.60, 0.4, math.pi / 2.0, ir_mm=75.0, lds_mm=120.0, right_range_m=1.2, wall_zero_mm=w_zero, d_half_w=d_half)
        exp_pt_c = int(round((0.60 + d_half + 0.025 - b.ox) * b.inv_res))
        exp_pt_r = (b.h - 1) - int(round((0.4 - b.oy) * b.inv_res))
        self.assertEqual(int(b.ir_passthrough_hits[exp_pt_r, exp_pt_c]), 1)

    def test_decayable_barrier_releases_after_six_contradictions_and_resets_on_close_hit(self):
        b = Remap2cmBuilder(resolution=0.02, pad_m=0.2)
        smap = {"w": 80, "h": 80, "res": 0.05, "ox": -0.5, "oy": -0.5}
        self.assertTrue(b.ensure_initialized(smap))
        bc = int(round((0.80 - b.ox) * b.inv_res))
        br_mid = (b.h - 1) - int(round((0.0 - b.oy) * b.inv_res))
        b.log_odds[br_mid - 5 : br_mid + 6, bc] = 3.0
        b.close_hits[br_mid - 5 : br_mid + 6, bc] = 3
        b.ir_passthrough_hits[br_mid, bc] = 3
        b.obs_mask[br_mid - 5 : br_mid + 6, bc] = True
        fc_behind = int(round((1.40 - b.ox) * b.inv_res))
        ranges = [1.5] * 360
        for d in list(range(350, 360)) + list(range(0, 11)):
            ranges[d] = 2.0
        # First 5 contradictions keep cells behind barrier protected
        for _ in range(5):
            b.integrate_scan(smap, ranges, 0.30, 0.0, 0.0, laser_x=0.0, laser_y=0.0)
        self.assertGreaterEqual(float(b.log_odds[br_mid, fc_behind]), -0.01)
        # Close hit resets barrier_contra back to 0
        close_ranges = [1.5] * 360
        for d in list(range(355, 360)) + list(range(0, 6)):
            close_ranges[d] = 0.50
        b.integrate_scan(smap, close_ranges, 0.30, 0.0, 0.0, laser_x=0.0, laser_y=0.0)
        self.assertEqual(int(b.barrier_contra[br_mid, bc]), 0)
        # Now 6 clear-through scans release the barrier and carve behind it
        for _ in range(6):
            b.integrate_scan(smap, ranges, 0.30, 0.0, 0.0, laser_x=0.0, laser_y=0.0)
        self.assertEqual(int(b.ir_passthrough_hits[br_mid, bc]), 0)
        self.assertLess(float(b.log_odds[br_mid, fc_behind]), 0.0)
        # export_snapshot returns consistent cropped dimensions across all layers
        snap = b.export_snapshot()
        self.assertIsNotNone(snap)
        raw, rw, rh, _res, _ox, _oy = snap["exported"]
        self.assertEqual(raw.shape, (rh, rw))
        self.assertEqual(snap["close_occ"].shape, (rh, rw))
        self.assertEqual(snap["aux_layers"]["visited"].shape, (rh, rw))

    def test_walled_closet_with_shadow_gap_not_pruned_in_stage_a(self):
        res = 0.02
        raw = np.full((180, 220), 205, dtype=np.uint8)
        # Main room: rows [30..150], cols [20..120]
        raw[30:150, 20:120] = 254
        raw[29, 20:120] = raw[150, 20:120] = raw[30:150, 19] = raw[30:150, 120] = 0
        # Secondary fully-walled closet separated by an 8 cm closing-bridged shadow gap
        raw[55:115, 126:186] = 254
        raw[54, 126:186] = raw[115, 126:186] = raw[55:115, 125] = raw[55:115, 186] = 0
        # 8 cm gap (4 px at 2 cm) between main east wall and closet west wall, partially free
        raw[80:84, 120:126] = 254
        pruned, _spec, _stats = prune_ray_bleed_lobes(raw, resolution=res)
        self.assertTrue(bool(np.all(pruned[65:105, 136:176])))

    def test_collapse_short_cardinal_blips_preserves_straight_walls_and_corners(self):
        # 20 cm wide x 4 cm deep cardinal protrusion (cabinet end / wall jog) must be preserved,
        # while a 1-px (2 cm) x 1-px (2 cm) speckle collapses.
        poly_keep = [[0, 0], [40, 0], [40, 2], [50, 2], [50, 0], [100, 0], [100, 80], [0, 80]]
        self.assertEqual(len(_collapse_short_cardinal_blips(poly_keep, resolution=0.02)), 8)
        poly_noise = [[0, 0], [40, 0], [40, 1], [41, 1], [41, 0], [100, 0], [100, 80], [0, 80]]
        out = _collapse_short_cardinal_blips(poly_noise, resolution=0.02)
        ys = [pt[1] for pt in out]
        self.assertEqual(len(out), 4)
        self.assertEqual(sorted(set(ys)), [0, 80])
        self.assertEqual(sorted({pt[0] for pt in out}), [0, 100])

    def test_map_aux_npz_persists_across_rebuild_without_aux_arg(self):
        tmp = tempfile.mkdtemp(prefix="aux_persist_")
        try:
            res, h, w = 0.02, 60, 60
            lid = np.full((h, w), 254, dtype=np.uint8)
            lid[:2, :] = lid[-2:, :] = lid[:, :2] = lid[:, -2:] = 0
            rec_grid = np.zeros((h, w), dtype=np.uint16)
            rec_grid[20, 20] = 3
            map_layers.save_sensor_features([], os.path.join(tmp, "sensor_features.json"))
            map_layers.rebuild_layers_from_clean(lid, lid, tmp, res, 0.0, 0.0, aux_layers={"ir_recessed": rec_grid})
            self.assertTrue(os.path.exists(os.path.join(tmp, "map_aux.npz")))
            # Second rebuild with aux_layers=None reloads map_aux.npz automatically
            map_layers.rebuild_layers_from_clean(lid, lid, tmp, res, 0.0, 0.0, aux_layers=None)
            ir = np.array(Image.open(os.path.join(tmp, "map_ir.pgm")).convert("L"))
            self.assertEqual(int(ir[20, 20]), map_layers.IR_RECESSED)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_grazed_side_requires_visited_mask_and_stops_at_raw_occ(self):
        res, h, w = 0.02, 120, 120
        raw = np.full((h, w), 254, dtype=np.uint8)
        raw[40:73, 40:78] = 205
        raw[72, 40:78] = raw[40:73, 40] = raw[40:73, 77] = 0
        raw[40:45, 45:72] = 254
        unk_pts = list(zip(*np.where(raw == 205)))
        occ_pts = list(zip(*np.where(raw < 100)))
        # Without visited_mask: no blind extension beyond initial robust bbox
        info_no_vis = map_furniture_layers.regularize_interior_island(raw, unk_pts, occ_pts, res, visited_mask=None)
        self.assertGreaterEqual(info_no_vis["bbox"][0], 40)
        self.assertEqual(info_no_vis["bbox"][1:], (72, 40, 77))
        # With empty visited_mask: extends north toward square
        vis_empty = np.zeros((h, w), dtype=bool)
        info_ext = map_furniture_layers.regularize_interior_island(raw, unk_pts, occ_pts, res, visited_mask=vis_empty)
        self.assertLess(info_ext["bbox"][0], info_no_vis["bbox"][0])
        # With raw_occ blocking row 38: stops before row 38 (at row 39)
        raw_blk = raw.copy()
        raw_blk[38, 40:78] = 0
        info_blk = map_furniture_layers.regularize_interior_island(raw_blk, unk_pts, occ_pts, res, visited_mask=vis_empty)
        self.assertEqual(info_blk["bbox"][0], 39)

    def test_stage_b_hole_filled_envelope_preserves_corridor_near_interior_obstacle(self):
        res = 0.02
        raw = np.full((220, 220), 205, dtype=np.uint8)
        raw[60:190, 20:200] = 254
        raw[59, 20:200] = raw[190, 20:200] = raw[60:190, 19] = raw[60:190, 200] = 0
        # Large interior obstacle 50 cm south of north glass wall (rows 85..130, cols 80..130)
        raw[85:130, 80:130] = 205
        raw[85, 80:130] = raw[129, 80:130] = raw[85:130, 80] = raw[85:130, 129] = 0
        # Unwalled outward glass ray horn shooting north past the wall
        raw[20:60, 95:108] = 254
        raw[59, 96:107] = 254
        pruned, _spec, _stats = prune_ray_bleed_lobes(raw, resolution=res)
        # Horn outside wall is pruned flat
        self.assertFalse(bool(np.any(pruned[20:55, 92:112])))
        # Corridor between north wall and interior obstacle stays intact
        self.assertTrue(bool(np.all(pruned[62:83, 82:128])))

    def test_regularize_poly_2cm_flattens_1px_wobble_keeps_steps_and_handles_many_blips(self):
        # 1 px (2 cm) wobble along a long wall is flattened while 3 px (6 cm) stepped panes stay intact
        poly_step = [
            [0, 100], [0, 30], [20, 30], [20, 29], [40, 29], [40, 30], [60, 30],  # 1-px wobble
            [60, 27], [110, 27], [110, 24], [160, 24], [160, 30], [200, 30], [200, 100],
        ]
        out_step = _regularize_poly(poly_step, tol_deg=15.0, resolution=0.02)
        ys_top = sorted({pt[1] for pt in out_step if pt[1] < 50})
        self.assertNotIn(29, ys_top)
        self.assertEqual(ys_top, [24, 27, 30])
        # 12 cm x 4 cm cardinal steps must be preserved; 2 cm x 2 cm speckles collapse completely
        many = [[0, 120], [0, 0]]
        for k in range(70):
            x = 20 + k * 20
            many.extend([[x, 0], [x, 1], [x + 1, 1], [x + 1, 0]])
        many.extend([[1450, 0], [1450, 120]])
        out_many = _regularize_poly(many, tol_deg=15.0, resolution=0.02)
        self.assertEqual(len(out_many), 4)
        self.assertEqual(sorted({pt[1] for pt in out_many}), [0, 120])

    def test_grazing_ray_across_ottoman_corner_keeps_single_island_without_tab(self):
        res, h, w = 0.02, 160, 160
        raw = np.full((h, w), 254, dtype=np.uint8)
        raw[10:150, 10:150] = 205
        raw[10:150, 10:150] = 254
        raw[9, 10:150] = raw[150, 10:150] = raw[10:150, 9] = raw[10:150, 150] = 0
        # Solid ottoman 38x38 with a 1-px grazing ray slicing off its NE corner (2x4 block)
        raw[55:93, 55:93] = 205
        raw[55, 55:93] = raw[92, 55:93] = raw[55:93, 55] = raw[55:93, 92] = 0
        raw[51:54, 89:93] = 0  # detached corner cap separated by 1-px free row 54
        rec = map_cleaner.reconstruct_multilayer_maps(raw, resolution=res)
        self.assertEqual(len([i for i in rec["islands"] if i["snapped_rect"]]), 1)
        # Without morphological leg-fusion, the detached 6x8 cm corner cap is kept as its own
        # non-fused feature instead of becoming a tab on the ottoman island.
        self.assertEqual(rec["stats"]["leg_clusters"], 1)

    def test_flush_ir_contact_and_clear_aux_layers(self):
        import math

        b = Remap2cmBuilder(resolution=0.02, pad_m=0.2)
        smap = {"w": 80, "h": 80, "res": 0.05, "ox": -0.5, "oy": -0.5}
        self.assertTrue(b.ensure_initialized(smap))
        # Exact contact: ir_mm == wall_zero_mm -> ir_gap_mm == 0.0
        b.record_ir_sample(0.60, 0.0, math.pi / 2.0, ir_mm=50.0, lds_mm=100.0, right_range_m=1.2, wall_zero_mm=50.0, d_half_w=0.168)
        b.record_ir_sample(0.60, 0.2, math.pi / 2.0, ir_mm=50.0, lds_mm=80.0, right_range_m=0.25, wall_zero_mm=50.0, d_half_w=0.168)
        self.assertEqual(int(np.sum(b.ir_passthrough_hits)), 1)
        self.assertEqual(int(np.sum(b.ir_closer_hits)), 1)

        tmp = tempfile.mkdtemp(prefix="clear_aux_")
        try:
            lid = np.full((40, 40), 254, dtype=np.uint8)
            g = np.zeros((40, 40), dtype=np.uint16)
            g[10, 10] = 3
            map_layers.save_sensor_features([], os.path.join(tmp, "sensor_features.json"))
            map_layers.rebuild_layers_from_clean(lid, lid, tmp, 0.02, 0.0, 0.0, aux_layers={"ir_recessed": g})
            self.assertIsNotNone(map_layers.load_aux_layers(tmp, (40, 40)))
            map_layers.clear_aux_layers(tmp)
            self.assertIsNone(map_layers.load_aux_layers(tmp, (40, 40)))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
