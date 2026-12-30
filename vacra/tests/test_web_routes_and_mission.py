# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for mission finalization/recharge/TOCTOU, live_replan, zones, and routes_control."""

import os
import shutil
import tempfile
import threading
import time
import types
import unittest

import numpy as np
from PIL import Image

from driver_fixtures import DummyLogger, FakeClock
from ros_stubs import install_ros_stubs

install_ros_stubs()
import live_replan  # noqa: E402
from web import cleaned_tracker, mission_runner, routes_control  # noqa: E402
import zones_manager  # noqa: E402


class _FakeTracker:
    def __init__(self, h=40, w=40, res=0.05, ox=0.0, oy=0.0):
        self.h, self.w, self.res, self.ox, self.oy = h, w, res, ox, oy
        self.grid = np.zeros((h, w), dtype=bool)

    def _w2rc(self, wx, wy):
        return (self.h - 1 - int(round((wy - self.oy) / self.res)), int(round((wx - self.ox) / self.res)))

    def cleaned_area_m2(self):
        return round(int(np.count_nonzero(self.grid)) * self.res * self.res, 2)


class WebRoutesAndMissionTests(unittest.TestCase):
    def test_finalize_commits_furniture_before_disengage(self):
        order = []
        runner = object.__new__(mission_runner.CleanMissionRunner)
        runner.lock = threading.Lock()
        runner.cancel_ev = threading.Event()
        runner.active_zones = ["Living Room"]
        runner.state, runner.message = "running", ""
        runner._eco_off_since = None
        runner._eco_off_s = 0.0
        runner.mgr = types.SimpleNamespace(
            is_running=lambda: True,
            latest_status={"engaged": True, "wheel_drops": False, "fuel_pct": 80.0},
            last_motion_summary=None,
            mqtt_bridge=None,
            get_logger=lambda: DummyLogger(),
            get_live_state=lambda force=False: {"status": {"engaged": True, "wheel_drops": False}},
            call_driver=lambda m, p, *a, **kw: (order.append(p), {})[1],
            dock_with_reconnect=lambda **kw: (order.append("dock"), {"success": True})[1],
            disengage=lambda: order.append("disengage"),
            diag=types.SimpleNamespace(save_run=lambda rec: None),
            capture_snapshot=lambda: {},
        )
        rs = {
            "run_id": "r1", "started_at": "2026-12-20T00:00:00Z", "final_state": "done",
            "final_msg": "Clean completed", "dock_after": True, "entered_any_zone": True,
            "room_metrics": [], "step_done": 1, "total_steps": 1, "battery_start_pct": 90.0,
            "recharge_cycles": 0, "tracker": _FakeTracker(), "fault_snapshot": None,
        }
        with FakeClock():
            runner._finalize_mission_run(rs)
        commit_i = order.index("/internal/live_env/commit_furniture")
        disengage_i = order.index("disengage")
        self.assertLess(commit_i, disengage_i)

    def test_wait_until_recharged_returns_false_on_timeout(self):
        runner = object.__new__(mission_runner.CleanMissionRunner)
        runner.cancel_ev = threading.Event()
        with FakeClock() as clk:
            runner.cancel_ev.wait = clk.make_wait(runner.cancel_ev)
            runner._poll_recharge_done = lambda target, elapsed: False
            self.assertFalse(runner._wait_until_recharged(80.0, max_wait_s=5.0))

    def test_resume_to_waypoint_checks_done_4(self):
        runner = object.__new__(mission_runner.CleanMissionRunner)
        runner.cancel_ev = threading.Event()
        runner._set_clean_motors = lambda *a, **kw: None
        runner._set_msg = lambda m: None
        runner._transit_timeout_for = lambda *a, **kw: 10.0
        runner.mgr = types.SimpleNamespace(
            is_running=lambda: True,
            call_driver=lambda *a, **kw: {},
            send_nav_goal=lambda *a, **kw: {},
        )
        for bad_st in ("timeout", "done:6"):
            runner._wait_nav_done = lambda **kw: bad_st
            self.assertEqual(runner._resume_to_waypoint(1.0, 1.0, 0.0, "Kitchen", None, True, True), "fault")
        runner._wait_nav_done = lambda **kw: "done:4"
        self.assertEqual(runner._resume_to_waypoint(1.0, 1.0, 0.0, "Kitchen", None, True, True), "ok")

    def test_mission_start_rejects_empty_selection_and_blocks_toctou(self):
        runner = mission_runner.CleanMissionRunner.__new__(mission_runner.CleanMissionRunner)
        runner.lock = threading.Lock()
        runner.thread = None
        runner._starting = False
        runner.mgr = types.SimpleNamespace(
            sync_keepout_mask=lambda: {},
            zones_mgr=types.SimpleNamespace(get_all=lambda: {"cleaning_zones": [{"id": "lr", "name": "LR"}]}),
        )
        res_empty = runner.start(zone_ids=[])
        self.assertFalse(res_empty["success"])
        runner._starting = True
        res_busy = runner.start(zone_ids=None)
        self.assertFalse(res_busy["success"])
        self.assertIn("already running", res_busy["message"].lower())

    def test_cleaned_tracker_resets_epoch_when_pose_fix_seq_decreases(self):
        tr = cleaned_tracker.CleanedAreaTracker({"width": 40, "height": 40, "resolution": 0.05, "origin": [0.0, 0.0, 0.0]})
        tr.record_pose(0.5, 0.5, True, odom=[0.5, 0.5, 0.0], tf_map_odom=[0.0, 0.0, 0.0], pose_fix_seq=10, th=0.0)
        tr.record_pose(0.8, 0.5, True, odom=[0.8, 0.5, 0.0], tf_map_odom=[0.0, 0.0, 0.0], pose_fix_seq=1, th=0.0)
        self.assertEqual(tr._last_fix_seq, 1)
        tr.record_pose(1.0, 0.5, True, odom=[1.0, 0.5, 0.0], tf_map_odom=[0.0, 0.0, 0.0], pose_fix_seq=2, th=0.0)
        self.assertEqual(tr._last_fix_seq, 2)

    def test_estop_and_wait_idle_use_busy_and_stopping_keys(self):
        calls = []
        mgr = types.SimpleNamespace(
            is_running=lambda: True,
            mqtt_bridge=None,
            call_driver=lambda m, p, *a, **kw: (calls.append(p), {})[1],
            disengage=lambda: (calls.append("disengage"), {"success": True})[1],
            get_live_state=lambda force=False: {"nav_state": "idle", "status": {"busy": None}},
        )
        mission = types.SimpleNamespace(
            cancel=lambda: calls.append("cancel"),
            thread=None,
            get_status=lambda: {"state": "idle"},
        )
        res = routes_control._do_estop(mgr, mission)
        self.assertTrue(res["success"])
        self.assertEqual(calls, ["cancel", "/internal/stop", "/internal/vacuum_off", "/internal/brush_off", "disengage"])

        self.assertFalse(routes_control._is_idle_for_dock(
            types.SimpleNamespace(get_live_state=lambda force=False: {"nav_state": "idle", "status": {"busy": "dock"}}),
            types.SimpleNamespace(get_status=lambda: {"state": "idle"}),
        ))
        self.assertFalse(routes_control._is_idle_for_dock(
            types.SimpleNamespace(get_live_state=lambda force=False: {"nav_state": "idle", "status": {"busy": None}}),
            types.SimpleNamespace(get_status=lambda: {"state": "stopping"}),
        ))

    def test_live_replan_run_id_split_edge_arcs_and_tracker_cleared_gate(self):
        wps = [
            {"x": 0.0, "y": 0.0, "action": "drive", "phase": "stripe", "run_id": 0},
            {"x": 0.5, "y": 0.0, "action": "drive", "phase": "stripe", "run_id": 0},
            {"x": 0.5, "y": 0.3, "action": "drive", "phase": "stripe", "run_id": 1},
            {"x": 0.0, "y": 0.3, "action": "drive", "phase": "stripe", "run_id": 1},
        ]
        runs = live_replan._split_stripe_runs(wps, jump_m=2.0)
        self.assertEqual(len(runs), 2)

        tr = _FakeTracker(h=40, w=40, res=0.05, ox=0.0, oy=0.0)
        edge_loop = [{"x": 0.2 + 0.1 * i, "y": 0.2, "action": "drive", "phase": "edge"} for i in range(6)]
        for i in range(3):
            r, c = tr._w2rc(edge_loop[i]["x"], edge_loop[i]["y"])
            tr.grid[r, c] = True
        arcs = live_replan.filter_uncleaned_edge_arcs(edge_loop, tr, (0.5, 0.2))
        self.assertEqual(len(arcs), 1)
        self.assertEqual(len(arcs[0]), 3)

        tmp = tempfile.mkdtemp(prefix="lr_open_")
        try:
            base = np.full((40, 40), 254, dtype=np.uint8)
            live = base.copy()
            base[15:20, 15:20] = 0
            bp, lp = os.path.join(tmp, "b.pgm"), os.path.join(tmp, "l.pgm")
            Image.fromarray(base).save(bp)
            Image.fromarray(live).save(lp)
            meta = {"resolution": 0.05, "origin": [0.0, 0.0, 0.0]}
            poly = [[0.5, 0.5], [1.5, 0.5], [1.5, 1.5], [0.5, 1.5]]
            self.assertTrue(live_replan.zone_has_newly_opened_floor(bp, lp, poly, meta, min_cells=6, tracker=tr))
            tr.grid[15:20, 15:20] = True
            self.assertFalse(live_replan.zone_has_newly_opened_floor(bp, lp, poly, meta, min_cells=6, tracker=tr))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_zones_rename_room_persists_missing_label(self):
        tmp = tempfile.mkdtemp(prefix="zm_ren_")
        try:
            zp = os.path.join(tmp, "zones.json")
            zm = zones_manager.ZonesManager(zp)
            zm.data["cleaning_zones"] = [{"id": "room_1", "name": "Room 1", "color": "#38bdf8", "polygon": [[0, 0], [1, 0], [1, 1]], "label_xy": [0.5, 0.5]}]
            zm.data["room_labels"] = []
            zm.rename_room("room_1", "Kitchen")
            labels = zm.get_all()["room_labels"]
            self.assertEqual(len(labels), 1)
            self.assertEqual(labels[0]["name"], "Kitchen")
            self.assertEqual(labels[0]["id"], "room_1")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_index_html_cache_busts_static_assets(self):
        import re
        routes_control._INDEX_HTML_CACHE[0] = None
        rendered = routes_control._read_index_html()
        self.assertNotIn("__ASSET_VER__", rendered)
        self.assertIsNotNone(re.search(r'static/app\.js\?v=[^"&]+-[0-9a-f]{8}"', rendered))
        self.assertIsNotNone(re.search(r'static/styles\.css\?v=[^"&]+-[0-9a-f]{8}"', rendered))

    def test_register_all_web_routes_smoke(self):
        from web import routes_map, routes_zones
        routes = []
        router = types.SimpleNamespace(
            add_get=lambda p, h: routes.append(("GET", p, h)),
            add_post=lambda p, h: routes.append(("POST", p, h)),
            add_patch=lambda p, h: routes.append(("PATCH", p, h)),
            add_delete=lambda p, h: routes.append(("DELETE", p, h)),
            add_static=lambda p, d: routes.append(("STATIC", p, d)),
        )
        app = types.SimpleNamespace(router=router, on_response_prepare=[])
        mgr, mission, cal = types.SimpleNamespace(), types.SimpleNamespace(), types.SimpleNamespace(get_status=lambda: {})
        routes_control.register_control_routes(app, mgr, mission, cal)
        routes_map.register_map_routes(app, mgr, mission)
        routes_zones.register_zone_routes(app, mgr, mission)
        self.assertGreaterEqual(len(routes), 20)
        for _m, _p, h in routes:
            self.assertIsNotNone(h)


if __name__ == "__main__":
    unittest.main()
