#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Regression tests for closed-door unreachable room skipping and in-zone routing guards."""

import os
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from coverage_planner import plan_coverage
import local_replan as lr
from planner.edge_planner import _route_subdiv_points
from planner.edge_planner_helpers import subdiv_chain_valid
from planner.grid_routing import _line_clear_on_mask
from web.mission_phases import MissionPhasesMixin
from web.mission_replan import MissionReplanMixin
from web.mission_replan_helpers import commit_unreachable_mid_edge, restore_collapsed_zp_stripes
from web.mission_runner import CleanMissionRunner
from web.transit_replan import TransitPreReplanner


def _build_house_with_closed_powder_door(td: str, close_door: bool = True):
    """3-room synthetic house: Hallway (west), Powder Room (north, doorway sealed if close_door), Kitchen (east)."""
    res = 0.05
    h, w = 120, 120
    base = np.full((h, w), 0, dtype=np.uint8)
    # Hallway: x=[0.5, 2.0], y=[0.5, 5.5]
    base[10:110, 10:40] = 254
    # Powder Room: x=[0.5, 2.0], y=[3.5, 5.5] separated from Hallway at y=3.5 (row 49) with doorway at cols 20..30
    base[48:52, 10:40] = 0
    base[48:52, 20:32] = 254
    # Kitchen: x=[2.2, 5.0], y=[0.5, 5.5], connected to Hallway south of closed door (row 80..95)
    base[10:110, 44:100] = 254
    base[78:96, 39:45] = 254

    live = base.copy()
    if close_door:
        live[48:52, 20:32] = 0

    map_pgm = os.path.join(td, "map.pgm")
    live_pgm = os.path.join(td, "map_live_plan.pgm")
    ko_pgm = os.path.join(td, "keepout.pgm")
    Image.fromarray(base, "L").save(map_pgm, format="PPM")
    Image.fromarray(live, "L").save(live_pgm, format="PPM")
    meta = {"resolution": res, "origin": [0.0, 0.0, 0.0], "width": w, "height": h}
    powder_poly = [[0.5, 3.55], [2.0, 3.55], [2.0, 5.5], [0.5, 5.5]]
    hall_poly = [[0.5, 0.5], [2.0, 0.5], [2.0, 3.55], [0.5, 3.55]]
    kitchen_poly = [[2.2, 0.5], [5.0, 0.5], [5.0, 5.5], [2.2, 5.5]]
    zones = [
        {"id": "hall", "name": "Hallway", "polygon": hall_poly},
        {"id": "powder", "name": "Powder Room", "polygon": powder_poly},
        {"id": "kitchen", "name": "Kitchen", "polygon": kitchen_poly},
    ]
    return map_pgm, live_pgm, ko_pgm, meta, zones


class ClosedDoorUnreachableRoomTests(unittest.TestCase):
    def test_plan_coverage_skips_closed_door_room_even_with_doorway_sliver(self):
        with tempfile.TemporaryDirectory() as td:
            map_pgm, live_pgm, ko_pgm, meta, zones = _build_house_with_closed_powder_door(td, close_door=True)
            # Extend Powder Room polygon slightly onto Hallway side of closed door so a sliver overlaps Hallway.
            zones[1]["polygon"] = [[0.5, 3.45], [2.0, 3.45], [2.0, 5.5], [0.5, 5.5]]
            plan = plan_coverage([zones[1]], meta, map_pgm=map_pgm, keepout_pgm=ko_pgm, start_xy=(1.2, 1.5), live_env_pgm=live_pgm, all_zones=zones)
            self.assertEqual(plan["zone_plans"], [])

    def test_replan_single_zone_marks_closed_room_unreachable_instead_of_none(self):
        with tempfile.TemporaryDirectory() as td:
            map_pgm, live_pgm, ko_pgm, meta, zones = _build_house_with_closed_powder_door(td, close_door=True)
            ap = {"map_pgm": map_pgm, "live_env_pgm": live_pgm, "keepout_pgm": ko_pgm, "map_display_pgm": ""}
            runner = MissionReplanMixin()
            runner.mgr = SimpleNamespace(meta=meta, zones_mgr=SimpleNamespace(get_all=lambda: {"cleaning_zones": zones}), get_logger=lambda: MagicMock())
            runner._active_plan_kwargs = {}
            with patch("web.mission_replan._ap", return_value=ap):
                zp = runner._replan_single_zone("powder", (1.2, 1.5))
            self.assertIsInstance(zp, dict)
            self.assertTrue(zp.get("_unreachable"))
            self.assertEqual((zp["edge_waypoints"], zp["stripe_waypoints"]), ([], []))

    def test_patch_zone_plan_local_rejects_closed_door_room(self):
        with tempfile.TemporaryDirectory() as td:
            map_pgm, live_pgm, ko_pgm, meta, zones = _build_house_with_closed_powder_door(td, close_door=True)
            zp = {
                "zone_id": "powder", "zone_name": "Powder Room", "polygon": zones[1]["polygon"],
                "edge_waypoints": [{"x": 1.2, "y": 3.4, "yaw": 1.57, "phase": "edge", "action": "drive"}, {"x": 1.2, "y": 4.5, "yaw": 1.57, "phase": "edge", "action": "drive"}],
                "furniture_edge_waypoints": [], "stripe_waypoints": [],
            }
            patched = lr.patch_zone_plan_local(zp, (1.2, 1.5), meta, map_pgm, live_pgm, keepout_pgm=ko_pgm)
            self.assertIsNone(patched)

    def test_route_subdiv_points_rejects_cross_wall_snap_and_detour(self):
        h, w = 80, 80
        nav = np.zeros((h, w), dtype=bool)
        # Two rooms separated by solid wall at col 39..41, connected only via bottom gap.
        nav[10:70, 10:39] = True
        nav[10:70, 41:70] = True
        nav[66:70, 38:42] = True
        # Target (40, 20) sits INSIDE the solid wall -> _nearest_true_rc snaps across wall.
        pts = _route_subdiv_points(1.5, 3.0, 2.0, 3.0, nav, 0.05, 0.0, 0.0, h, w)
        self.assertEqual(pts, [(1.5, 3.0), (2.0, 3.0)])
        # Valid open-room segment still returns valid chain check.
        self.assertTrue(subdiv_chain_valid(nav, [(20.0, 15.0), (20.0, 30.0)], 0.05, 0.75, 3.0, 1.5, 3.0, _line_clear_on_mask))
        # Single-point chain rejected.
        self.assertFalse(subdiv_chain_valid(nav, [(20.0, 15.0)], 0.05, 0.75, 3.0, 1.5, 3.0, _line_clear_on_mask))
        # Excessive detour rejected even when all segments are clear.
        self.assertFalse(subdiv_chain_valid(nav, [(20.0, 15.0), (68.0, 15.0), (68.0, 65.0), (20.0, 65.0)], 0.05, 0.75, 3.0, 1.0, 3.0, _line_clear_on_mask))

    def test_pick_route_mask_keeps_zone_constraint_with_door_margin(self):
        z_sub = np.zeros((40, 40), dtype=bool)
        z_sub[10:30, 10:30] = True
        edge_safe = np.ones((40, 40), dtype=bool)
        roi = {"h": 40, "w": 40, "res": 0.05, "zone_sub": z_sub, "edge_safe_tight": edge_safe}
        # One endpoint outside zone_sub still forbids routing far away into adjacent rooms.
        m = lr._pick_route_mask(roi, (2, 2), (20, 20))
        self.assertFalse(bool(m[0, 0]))
        self.assertFalse(bool(m[39, 39]))
        self.assertTrue(bool(m[20, 20]))
        self.assertTrue(bool(m[7, 20]))  # within 25 cm doorway margin

    def test_run_single_zone_skips_unreachable_pre_zone_replan(self):
        runner = CleanMissionRunner.__new__(CleanMissionRunner)
        runner.lock = threading.Lock()
        runner.mgr = SimpleNamespace(get_logger=lambda: MagicMock())
        runner.wp_index = 0
        unreach = {"zone_id": "powder", "zone_name": "Powder Room", "edge_waypoints": [], "furniture_edge_waypoints": [], "stripe_waypoints": [], "_unreachable": True}
        runner._prepare_single_zone = lambda rs, zp, z_idx: (unreach, True)
        entered = []
        runner._try_enter_zone = lambda *a, **k: entered.append(1)
        rs = {"step_done": 0, "skip_furniture_loops": False}
        self.assertTrue(runner._run_single_zone(rs, unreach, 0))
        self.assertEqual(entered, [])

    def test_transit_pre_replanner_uses_current_pose_and_propagates_unreachable(self):
        seen_xy = []
        unreach = {"zone_id": "powder", "zone_name": "Powder Room", "edge_waypoints": [], "furniture_edge_waypoints": [], "stripe_waypoints": [], "_unreachable": True}
        runner = SimpleNamespace(
            lock=threading.Lock(), wp_total=10,
            mgr=SimpleNamespace(get_live_state=lambda force=False: {"status": {"amcl": [1.2, 1.5, 0.0]}}, get_logger=lambda: MagicMock()),
            _update_zone_preview_and_total=MagicMock(),
            _recompute_total_steps=lambda *_a, **_k: 5,
        )
        zp = {"zone_id": "powder", "zone_name": "Powder Room", "edge_waypoints": [{"x": 1.2, "y": 4.2, "action": "drive"}]}
        pre = TransitPreReplanner(runner, zp, (1.2, 4.2))
        with patch("web.transit_replan.replan_or_patch_zone", side_effect=lambda _r, _zp, xy: (seen_xy.append(xy), unreach)[1]):
            pre._worker(7, "sig7")
        self.assertEqual(seen_xy, [(1.2, 1.5)])
        rs = {"zone_plans": [zp], "step_done": 0, "total_steps": 10}
        new_zp, new_edge, new_idx = pre.adopt_if_ready(runner, rs, zp, 0, 0, zp["edge_waypoints"])
        self.assertTrue(new_zp.get("_unreachable"))
        self.assertEqual((new_edge, new_idx), ([], None))

        # _try_enter_edge_zone skips immediately without running edge ring.
        mr = CleanMissionRunner.__new__(CleanMissionRunner)
        mr._enter_zone_edge = lambda *_a, **_k: (0, True)
        ring_ran = []
        mr._run_edge_ring = lambda *_a, **_k: ring_ran.append(1)
        with patch("web.mission_runner.TransitPreReplanner") as pre_cls:
            pre_cls.return_value.adopt_if_ready.return_value = (unreach, [], None)
            res = mr._try_enter_edge_zone(rs, zp["edge_waypoints"], "Powder Room", zp, 0)
        self.assertEqual(res, (False, [], [], True))
        self.assertEqual(ring_ran, [])

    def test_mid_edge_unreachable_clears_room_and_does_not_restore_stale_stripes(self):
        runner = MissionPhasesMixin()
        runner.lock = threading.Lock()
        runner.wp_total = 20
        runner.mgr = SimpleNamespace(get_logger=lambda: MagicMock())
        runner._update_zone_preview_and_total = MagicMock()
        runner._recompute_total_steps = lambda *_a, **_k: 5
        old_zp = {"zone_id": "powder", "zone_name": "Powder Room", "stripe_waypoints": [{"x": 1.0, "y": 4.0, "action": "drive"}] * 12, "_planned_env_ver": 1}
        unreach = {"zone_id": "powder", "zone_name": "Powder Room", "edge_waypoints": [], "furniture_edge_waypoints": [], "stripe_waypoints": [], "_unreachable": True}
        runner._edge_waypoints_blocked_by_live_env_single = lambda _w: False
        restore_collapsed_zp_stripes(runner, unreach, old_zp, "Powder Room")
        self.assertEqual(unreach["stripe_waypoints"], [])
        rs = {"zone_plans": [old_zp], "step_done": 2, "total_steps": 20, "planned_env_ver": 1}
        ring, zp_out = commit_unreachable_mid_edge(runner, rs, unreach, 0, cur_env=9)
        self.assertEqual(ring, [])
        self.assertEqual(zp_out["_planned_env_ver"], 9)
        runner._replan_single_zone = lambda _z, _xy: unreach
        self.assertEqual(runner._try_mid_edge_splice(rs, [{"x": 0.0, "y": 0.0}], 0, "powder", 0, (0.0, 0.0), (1.0, 1.0), cur_env=9)[0], [])
        runner._maybe_replan_edge_step = lambda *_a, **_k: ([], unreach)
        r_out, _c, _p, fl_out, st_out, ok = runner._apply_edge_replan_if_any(rs, {}, [{"x": 0.0, "y": 0.0}], 0, {}, "powder", 0, "Powder Room", [], [1.0, 1.0, 0.0], [[{"x": 1.0}]], [{"x": 1.0}])
        self.assertEqual((r_out, fl_out, st_out, ok), ([], [], [], True))


if __name__ == "__main__":
    unittest.main()
