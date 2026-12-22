# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Tests for multi-sensor Chamfer aux fusion, Remap2cmBuilder, and edge-splice extent guard."""

import io
import math
import os
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

import numpy as np
from PIL import Image

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from ros_stubs import install_ros_stubs  # noqa: E402

install_ros_stubs()

from driver.bumper_sensors import BumperSensorsMixin  # noqa: E402
from driver.chamfer_match import ChamferMatchMixin  # noqa: E402
from driver.localization import LocalizationMixin  # noqa: E402
from driver.mapping_controller import MappingControllerMixin  # noqa: E402
from driver.remap_2cm_builder import Remap2cmBuilder  # noqa: E402
from web.mission_phases import MissionPhasesMixin  # noqa: E402
from web.mission_replan import MissionReplanMixin, _closed_tail_valid  # noqa: E402


def _make_box_smap(w: int = 80, h: int = 80, res: float = 0.05) -> dict:
    arr = np.full((h, w), 254, dtype=np.uint8)
    arr[0, :] = 0
    arr[-1, :] = 0
    arr[:, 0] = 0
    arr[:, -1] = 0
    return {"arr": arr, "occ": arr < 100, "free": arr >= 230, "w": w, "h": h, "res": res, "ox": 0.0, "oy": 0.0}


class _AuxLocalizer(LocalizationMixin, BumperSensorsMixin, ChamferMatchMixin):
    def __init__(self, smap):
        self._smap = smap
        self.wall_sensor_mm = 50.0
        self.bumpers = {"LSIDE": False, "LFRONT": False, "RFRONT": False, "RSIDE": False}
        self._recent_bump_mask = 0
        self._last_bump_ts = 0.0
        self.last_bump_lead_bit = 0
        self.last_bump_diff_ms = None
        self.vx = 0.0
        self.motion_profile = "edge"

    def _load_static_map(self):
        return self._smap


class MultiSensorRemapTests(unittest.TestCase):
    def test_chamfer_aux_uses_ir_and_bumper_without_overriding_clean_lidar(self):
        # Corridor with a single mapped right wall at y=0.0; IR sees it 5 cm away (robot center y=0.218).
        h, w, res = 80, 120, 0.05
        occ = np.zeros((h, w), dtype=bool)
        occ[h - 1, :] = True  # y = 0.0 wall
        dist_map = (np.arange(h - 1, -1, -1)[:, None] * res).repeat(w, axis=1).astype(np.float32)
        smap = {"occ": occ, "free": ~occ, "dist_map": dist_map, "w": w, "h": h, "res": res, "ox": 0.0, "oy": 0.0}
        loc = _AuxLocalizer(smap)
        aux = loc._build_chamfer_aux()
        self.assertIsNotNone(aux)
        # Candidate A sits at exact IR wall distance y=0.218; Candidate B is shifted 0.15 m north (y=0.368).
        cx = np.array([2.0, 2.0], dtype=np.float32)
        cy = np.array([0.218, 0.368], dtype=np.float32)
        costs = ChamferMatchMixin._eval_aux_cost(aux, cx, cy, 1.0, 0.0)
        self.assertLess(float(costs[0]), float(costs[1]))

        # Unmapped bumper tap cost stays softly capped at 0.25 * 0.06 = 0.015 (cannot hijack a clean LiDAR lock).
        loc.wall_sensor_mm = -1.0
        loc.bumpers["LFRONT"] = True
        aux_b = loc._build_chamfer_aux()
        self.assertIsNotNone(aux_b)
        b_cost = float(ChamferMatchMixin._eval_aux_cost(aux_b, np.array([2.0], dtype=np.float32), np.array([2.0], dtype=np.float32), 1.0, 0.0)[0])
        self.assertAlmostEqual(b_cost, 0.015, places=4)

    def test_remap_2cm_builder_integrates_cardinal_scans_and_persists_ir_features(self):
        smap = _make_box_smap(w=80, h=80, res=0.05)
        builder = Remap2cmBuilder(resolution=0.02, pad_m=0.50)

        def _ray_to_box(rx, ry, rth):
            out = []
            for d in range(360):
                a = rth + math.radians(d)
                ca, sa = math.cos(a), math.sin(a)
                ts = []
                if ca > 1e-4:
                    ts.append((3.95 - rx) / ca)
                elif ca < -1e-4:
                    ts.append((0.0 - rx) / ca)
                if sa > 1e-4:
                    ts.append((3.95 - ry) / sa)
                elif sa < -1e-4:
                    ts.append((0.0 - ry) / sa)
                r = min(t for t in ts if t > 0.0)
                out.append(min(3.5, r))
            return out

        for rx, ry, rth in ((1.0, 1.0, 0.0), (1.0, 2.0, math.pi / 2), (2.0, 2.0, 0.0), (2.0, 1.0, -math.pi / 2)):
            for _ in range(3):
                self.assertTrue(builder.integrate_scan(smap, _ray_to_box(rx, ry, rth), rx, ry, rth, laser_x=0.0, laser_y=0.0))

        exp = builder.export_raw_map()
        self.assertIsNotNone(exp)
        raw, w, h, res, ox, oy = exp
        self.assertAlmostEqual(res, 0.02, places=4)
        self.assertGreater(int(np.sum(raw == 0)), 100)
        self.assertGreater(int(np.sum(raw == 254)), 500)
        png = builder.render_png()
        self.assertTrue(png and png.startswith(b"\x89PNG"))
        img = Image.open(io.BytesIO(png))
        self.assertEqual(img.size, (w, h))

        # Verify save_mapping skips posegraph serialization and writes sensor_features.json -> map_ir.pgm.
        class _SaveNode(MappingControllerMixin):
            def __init__(self, b):
                self._remap_2cm = b
                self._save_lock = threading.Lock()
                self.map_lock = threading.Lock()
                self.latest_map = None
                self.dock_calib_ranges = None
                self._session_overhang_obs = [(1.2, 1.2), (1.2, 1.2)]
                self._session_ir_bias_obs = []
                self._session_passthrough_obs = [{"x": 2.5, "y": 0.02, "yaw": 0.0}, {"x": 2.5, "y": 0.02, "yaw": 0.0}]
                self._session_clean_poses = []

            def get_logger(self):
                return types.SimpleNamespace(info=lambda *_: None, warning=lambda *_: None)

            def _serialize_slam_posegraph(self, _targets):
                raise AssertionError("Chamfer 2 cm remap must skip posegraph serialization")

            def _persist_dock_calibration(self):
                return {}

        with tempfile.TemporaryDirectory() as td:
            node = _SaveNode(builder)
            with (
                mock.patch("driver.mapping_controller.os.path.isdir", return_value=False),
                mock.patch("driver.mapping_controller.MappingControllerMixin._write_map_dir"),
                mock.patch("driver.mapping_controller.rebuild_layers_from_clean") as m_reb,
                mock.patch("driver.mapping_controller.save_sensor_features", return_value=True) as m_save_sf,
                mock.patch("driver.mapping_controller.load_sensor_features", return_value=[]),
            ):
                node_res = node._save_mapping_locked()
            self.assertTrue(node_res["success"])
            self.assertFalse(node_res["posegraph_saved"])
            m_save_sf.assert_called_once()
            m_reb.assert_called_once()
            self.assertEqual(node._session_overhang_obs, [])
            self.assertEqual(node._session_passthrough_obs, [])
            self.assertAlmostEqual(node_res["meta"]["resolution"], 0.02, places=4)

        # Verify remap_mode skips _clear_ephemeral_live_env() before _maybe_final_dock() / save_mapping().
        from web.mission_stripes import MissionStripesMixin

        class _FinalizeStub(MissionStripesMixin):
            def _clear_ephemeral_live_env(self):
                raise AssertionError("remap_mode must preserve _session_*_obs until save_mapping()")

        _FinalizeStub()._commit_or_clear_live_env({"remap_mode": True})

    def test_mid_edge_splice_rejects_shrunken_living_room_extent(self):
        ring_rem = [
            {"x": 0.25, "y": 15.0 + i * 0.5, "action": "drive"} for i in range(9)
        ] + [{"x": 4.4, "y": 19.2, "action": "drive"}, {"x": 4.4, "y": 15.0, "action": "drive"}]
        # Bad tail truncates the entire north Living Room (y=17.4..19.2 missing).
        shrunken = [{"x": 0.25, "y": 15.0 + i * 0.4, "action": "drive"} for i in range(7)] + [{"x": 4.4, "y": 15.0, "action": "drive"}]
        self.assertFalse(_closed_tail_valid(shrunken, ring_rem, open_len=20, rem_frac=0.55, max_tail=40))
        # Good detour keeps the full north extent (y=19.1 within 0.85m of 19.2).
        detour = list(ring_rem)
        detour[2] = {"x": 0.85, "y": 16.0, "action": "drive"}
        self.assertTrue(_closed_tail_valid(detour, ring_rem, open_len=20, rem_frac=0.55, max_tail=40))

    def test_step_edge_waypoint_skips_directly_blocked_center(self):
        class _Runner(MissionPhasesMixin, MissionReplanMixin):
            def __init__(self):
                self._motors_desired_on = True
                self.lock = threading.Lock()
                self.wp_index = 0
                self.active_phase = "edge"
                self.phase_wp_seq = 0
                self.message = ""

            def _check_rearm_clean_motors(self, *_a, **_k):
                pass

            def _waypoint_blocked_by_live_env(self, wp, clearance_m=0.18):
                return wp["x"] == 0.25 and wp["y"] == 16.0

            def _send_edge_goal_with_retry(self, *_a, **_k):
                raise AssertionError("Should skip blocked waypoint center without 120s Nav2 retry")

        r = _Runner()
        ring = [{"x": 0.25, "y": 15.5, "yaw": 1.57}, {"x": 0.25, "y": 16.0, "yaw": 1.57}, {"x": 0.25, "y": 16.5, "yaw": 1.57}]
        rs = {"step_done": 0, "total_steps": 3, "vacuum": False, "brush": False}
        st, idx, wp, ok = r._step_edge_waypoint(rs, ring, 1, {}, False, [0.25, 15.5, 1.57], "Living Room")
        self.assertEqual((st, idx, ok), ("blocked", 1, True))
        self.assertEqual(wp["y"], 16.0)

    def test_close_range_isolated_hits_survive_cleaning_and_live_filter(self):
        from driver.live_env_store import LiveEnvStoreMixin
        from map_cleaner import clean_occupancy_map_layers

        # 2 cm map with 1-px close-range leg (kept) and 1-px distant speckle (dropped).
        arr = np.full((120, 120), 205, dtype=np.uint8)
        arr[10:110, 10:110] = 254
        arr[50, 50] = 0
        arr[80, 80] = 0
        close_occ = np.zeros_like(arr, dtype=bool)
        close_occ[50, 50] = True
        _nav, disp, _stats = clean_occupancy_map_layers(arr, resolution=0.02, close_occ=close_occ)
        self.assertEqual(int(disp[50, 50]), 0)
        self.assertEqual(int(disp[80, 80]), 254)

        class _Store(LiveEnvStoreMixin):
            pass

        st = _Store()
        h, w = 40, 40
        base = np.full((h, w), 254, dtype=np.uint8)
        smap = {"arr": base, "occ": np.zeros((h, w), dtype=bool), "free": np.ones((h, w), dtype=bool), "res": 0.05, "ox": 0.0, "oy": 0.0, "h": h, "w": w}
        added = np.zeros((h, w), dtype=bool)
        added[10, 10] = True
        added[30, 30] = True
        st._env_close_hit_counts = np.zeros((h, w), dtype=np.int32)
        st._env_close_hit_counts[10, 10] = 2
        st._env_log_odds = np.zeros((h, w), dtype=np.float32)
        st._env_log_odds[10, 10] = 2.5
        st._env_log_odds[30, 30] = 2.5
        occ_live, _free_live, _arr_live = st._build_live_from_mem(smap, added, np.zeros((h, w), dtype=bool), h, w)
        self.assertTrue(bool(occ_live[10, 10]))
        self.assertFalse(bool(occ_live[30, 30]))

    def test_dining_room_chair_leg_grid_not_abandoned(self):
        from coverage_planner import plan_coverage

        # 3.5m x 3.5m room at 5cm/px with 4x3 grid of thin chair legs spaced 0.45m apart.
        arr = np.full((80, 80), 205, dtype=np.uint8)
        arr[5:75, 5:75] = 254
        for rr in (24, 33, 42, 51):
            for cc in (24, 33, 42):
                arr[rr, cc] = 0
        with tempfile.TemporaryDirectory() as td:
            pgm = os.path.join(td, "map.pgm")
            Image.fromarray(arr, mode="L").save(pgm, format="PPM")
            meta = {"resolution": 0.05, "origin": [0.0, 0.0, 0.0], "width": 80, "height": 80}
            zone = [{"id": "dining", "name": "Dining", "polygon": [[0.25, 0.25], [3.75, 0.25], [3.75, 3.75], [0.25, 3.75]]}]
            plan = plan_coverage(zone, meta, map_pgm=pgm, lane_spacing_m=0.25, start_xy=(0.6, 0.6))
        zp = plan["zone_plans"][0]
        self.assertGreater(plan["stats"]["cleanable_area_m2"], 8.0)
        self.assertGreater(len(zp["stripe_waypoints"]), 20)
        # Ensure at least one stripe or leg probe actually enters the chair-leg interior [1.2..2.1, 1.2..2.55].
        entered = [
            w for w in zp["stripe_waypoints"]
            if w.get("action", "drive") == "drive" and 1.15 <= w["x"] <= 2.15 and 1.25 <= w["y"] <= 2.80
        ]
        self.assertTrue(len(entered) > 0, "Planner abandoned interior between chair legs")


if __name__ == "__main__":
    unittest.main()
