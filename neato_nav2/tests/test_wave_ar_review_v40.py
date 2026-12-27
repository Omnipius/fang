# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Wave AR tests covering P0 launch PYTHONPATH fix and all v40 critic findings."""

import asyncio
import json
import os
import pathlib
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
APP_DIR = REPO / "neato_nav2" / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import local_replan as lr
import local_stripe_replan as lsr
import map_yaml as my
import robot_profiles as rp
from driver.bumper_sensors import BumperSensorsMixin
from web import config as wcfg
from web import mission_helpers_ops as mho
from web import nav2_manager_helpers as nmh
from web import routes_robots as rr
from web import standby_helpers as sh
from web import transit_replan as tr


class _FakeReq:
    def __init__(self, body=None, match_info=None):
        self._body = body
        self.match_info = match_info or {}

    async def json(self):
        return {} if self._body is None else self._body


class TestWaveArLaunchAndFirmware(unittest.TestCase):
    def test_p0_launch_pythonpath_fixes(self):
        run_sh = (REPO / "neato_nav2" / "run.sh").read_text(encoding="utf-8")
        self.assertIn('export PYTHONPATH="/app${PYTHONPATH:+:$PYTHONPATH}"', run_sh)
        for name in ("nav2_launch.py", "mapping_launch.py", "remap_launch.py"):
            txt = (APP_DIR / name).read_text(encoding="utf-8")
            self.assertIn("_APP_DIR = os.path.dirname(os.path.abspath(__file__))", txt)
            self.assertIn("sys.path.insert(0, _APP_DIR)", txt)
        env = nmh.build_launch_env()
        self.assertIn(str(APP_DIR), env["PYTHONPATH"].split(os.pathsep))

    def test_v1_v3_v4_v5_firmware_fixes_in_bundle(self):
        bundle = (REPO / "config" / "comp" / "nav2_tcp_bridge.h").read_text(encoding="utf-8")
        self.assertIn("inline uint8_t raw_clean_motor_mask = 0;", bundle)
        self.assertIn("inline bool peek_nonzero_int(", bundle)
        self.assertIn("inline bool update_raw_clean_motor_mask(", bundle)
        self.assertIn("inline bool side_brush_needs_disable()", bundle)
        self.assertIn("if (pending_side_brush_disable || (pending_clean_off_mask & RAW_CLEAN_SIDE))", bundle)
        self.assertIn("pending_side_brush_disable = false;", bundle)
        self.assertIn("if (!wheels_moving && !pending_stop_wheels && raw_clean_motor_mask == 0 && no_desired_clean)", bundle)


class TestWaveArBackendFixes(unittest.TestCase):
    def test_h1_h2_replan_clearances_no_typeerror(self):
        bsub = np.full((60, 60), 254, dtype=np.uint8)
        bsub[0:2, :] = 0
        lsub = bsub.copy()
        ko = np.zeros_like(bsub, dtype=bool)
        disp = np.zeros_like(bsub, dtype=bool)
        masks = lr._build_roi_mask_dict(bsub, lsub, ko, disp, 0.02, 0.175, 0.170, 0.170, 0.168)
        self.assertTrue(np.any(masks["safe_walls"]))
        runner = SimpleNamespace(
            _active_plan_kwargs={"wall_clearance_m": 0.180, "edge_clearance_m": 0.174, "leg_clearance_m": 0.172},
            _active_lane_spacing_m=0.19,
            _active_skip_furniture_loops=False,
            kinematics={"chassis_shape": "d_shape", "d_half_w": 0.168},
            mgr=SimpleNamespace(meta={"resolution": 0.02, "origin": [0.0, 0.0, 0.0]}, get_logger=lambda: MagicMock()),
            _replan_single_zone=lambda _zid, _xy: {"zone_id": "z1", "patched": False},
        )
        self.assertAlmostEqual(tr._runner_wall_clearance_m(runner.kinematics, runner), 0.180, places=4)
        self.assertAlmostEqual(tr._runner_wall_clearance_m(runner.kinematics), 0.200, places=4)
        with patch.object(tr, "patch_zone_plan_local", wraps=lr.patch_zone_plan_local) as spy, \
             patch.object(lr, "_zone_patch_eligible", return_value=False):
            out = tr.replan_or_patch_zone(runner, {"zone_id": "z1", "zone_name": "Living"}, (0.5, 0.5))
        self.assertEqual(out["zone_id"], "z1")
        self.assertEqual(spy.call_args.kwargs["wall_clearance_m"], 0.180)
        # H2: _patch_stripes_blocked accepts None wall_clearance_m cleanly
        self.assertIsNotNone(lsr._patch_stripes_blocked([], (0.0, 0.0), [[0, 0], [1, 0], [1, 1]], {}, "", "", None, None, "z1", "Z", None, {}, None))

    def test_h3_v2_h4_switch_isolation_in_recharge_and_standby(self):
        with tempfile.TemporaryDirectory() as td, \
             patch.dict("os.environ", {"NEATO_DATA_DIR": td, "NEATO_HA_FUEL_ENTITY": "sensor.bot1_fuel"}), \
             patch.object(wcfg, "BRIDGE_SWITCH", ""):
            rp.create_robot({"name": "Bot2", "model": "generic_round", "host": "10.0.0.2"}, data_dir=td)
            rp.activate_robot("bot2", data_dir=td, persist_kin=False)
            mgr2 = SimpleNamespace(_robot_target_synced=True, robot_host="10.0.0.2", robot_port=9100, bridge_switch_entity="")
            self.assertEqual(sh._standby_sw_overridden(mgr2), ("", True))
            self.assertFalse(mho._has_ha_fuel_target(mgr2, os))
            # Secondary robot with explicit bridge switch calls ha_entity_for with bridge_switch= kwarg
            mgr3 = SimpleNamespace(_robot_target_synced=True, robot_host="10.0.0.3", robot_port=9100, bridge_switch_entity="switch.bot3_bridge")
            seen = []
            def _fake_ent(dom, suf, key, bridge_switch=None):
                seen.append((dom, suf, key, bridge_switch))
                return f"{dom}.bot3_{suf}"
            runner = SimpleNamespace(mgr=mgr3, cancel_ev=threading.Event())
            res = mho._ha_recharge_reading(runner, float, str, lambda x: x, _fake_ent, lambda _e: "50", lambda _e: None)
            self.assertEqual(res[0], 50.0)
            self.assertTrue(all(item[3] == "switch.bot3_bridge" and item[2] == "" for item in seen))

    def test_h5_h6_h7_h8_h11_profiles_and_routes(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                rp.create_robot({"name": "Bad", "model": "no_such_model", "host": "10.0.0.2"}, data_dir=td)
            with self.assertRaises(ValueError):
                rp.apply_preset_kinematics("no_such_model", data_dir=td)
            p = pathlib.Path(td) / "robots.json"
            p.write_text(json.dumps({"active_robot": "default", "robots": [None]}), encoding="utf-8")
            self.assertFalse(rp._valid_raw_robots({"robots": [None]}))
            p.unlink()
            # H11: data_dir isolates kinematics.json
            rp.apply_manual_kinematics({"wheel_base_m": 0.271}, data_dir=td)
            kp = pathlib.Path(td) / "kinematics.json"
            self.assertTrue(kp.is_file())
            self.assertAlmostEqual(json.loads(kp.read_text(encoding="utf-8"))["wheel_base_m"], 0.271, places=3)

        # H5: tuning update/reset respect _MAPPING_OP_LOCK
        from web.routes_map import _MAPPING_OP_LOCK
        with tempfile.TemporaryDirectory() as td, patch.dict("os.environ", {"NEATO_DATA_DIR": td}):
            mgr = SimpleNamespace(suction_preset="normal", is_running=lambda: False)
            self.assertTrue(_MAPPING_OP_LOCK.acquire(blocking=False))
            try:
                with self.assertRaises(RuntimeError):
                    rr._update_tuning_and_sync(mgr, "default", {"max_linear_vel": 0.22})
                with self.assertRaises(RuntimeError):
                    rr._reset_tuning_and_sync(mgr, "default", "max_linear_vel")
            finally:
                _MAPPING_OP_LOCK.release()

        # H8: failed floor switch rollback preserves calibrator.draft
        mgr = SimpleNamespace(suction_preset="normal", stack_mode="standby", docking_active=False, calib_active=False, is_running=lambda: False)
        cal = SimpleNamespace(active=False, lock=threading.Lock(), draft={"fw": 0.1}, robot_host="old", robot_port=9100, bridge_switch_entity="", get_status=lambda: {"active": False})
        with tempfile.TemporaryDirectory() as td, \
             patch.dict("os.environ", {"NEATO_DATA_DIR": td}), \
             patch.object(rr.web, "json_response", create=True, side_effect=lambda payload, status=200: SimpleNamespace(status=status, payload=payload)), \
             patch.object(rp, "save_kinematics", side_effect=lambda d, **_kw: dict(d)):
            async def _run():
                await rr._h_robots_create(mgr, _FakeReq({"name": "R2", "model": "generic_round", "host": "10.0.0.8", "default_floor": "upstairs"}))
                with patch("web.paths.get_active_floor_id", return_value="main_floor"), \
                     patch("web.routes_robots._floor_exists", return_value=True), \
                     patch("web.routes_floors._activate_floor_locked", return_value=({"error": "bad floor"}, 500)):
                    r_fail = await rr._h_robots_activate(mgr, None, cal, _FakeReq({"switch_floor": True}, {"id": "r2"}))
                self.assertEqual(r_fail.status, 409)
                self.assertEqual(cal.draft, {"fw": 0.1})
            asyncio.run(_run())

    def test_h9_rect_rear_sector_separate_from_front(self):
        bm = BumperSensorsMixin()
        bm.kinematics = {"chassis_shape": "rect", "d_front_x": 0.15, "d_half_w": 0.25, "d_rear_r": 0.40}
        bm.last_ranges = [1.0] * 360
        bm.last_ranges[179] = 0.30
        bm.last_ranges[181] = 0.30
        bm._laser_offset = lambda: (0.0, 0.0)
        self.assertTrue(bm._front_corner_tight(thresh_m=None, turn_rad=0.0))

    def test_h10_origin_prop_header_with_standalone_flow(self):
        with tempfile.TemporaryDirectory() as td:
            yp = pathlib.Path(td) / "map.yaml"
            yp.write_text("image: map.pgm\nresolution: 0.02\norigin: !!seq\n[-1.5, -2.5, 0.25]\n", encoding="utf-8")
            meta = my.parse_map_yaml(str(yp))
            self.assertEqual(meta["origin"], [-1.5, -2.5, 0.25])


if __name__ == "__main__":
    unittest.main()
