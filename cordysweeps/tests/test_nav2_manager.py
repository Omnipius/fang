# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests for web.nav2_manager, web.nav2_manager_helpers, and web.mapping_mixin."""

import io
import json
import os
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

from ros_stubs import install_ros_stubs

install_ros_stubs()
from web import nav2_manager as nm  # noqa: E402
from web import nav2_manager_helpers as nmh  # noqa: E402


class _FakeProc:
    def __init__(self, pid=1234, poll_val=None):
        self.pid = pid
        self._poll = poll_val

    def poll(self):
        return self._poll

    def wait(self, timeout=None):
        self._poll = 0
        return 0


class _FakeResp:
    def __init__(self, status=200, body=None):
        self.status = status
        self._raw = json.dumps(body or {}).encode("utf-8")

    def read(self):
        return self._raw


class _FakeConn:
    def __init__(self, status=200, body=None):
        self.status = status
        self.body = body or {"ok": True}
        self.timeout = 5.0
        self.closed = False

    def request(self, method, path, body=None, headers=None):
        pass

    def getresponse(self):
        return _FakeResp(self.status, self.body)

    def close(self):
        self.closed = True


def _make_mgr(tmp_dir: str) -> nm.Nav2Manager:
    meta = {"width": 20, "height": 20, "resolution": 0.05, "origin": [0.0, 0.0, 0.0]}
    with patch("web.nav2_manager.ZonesManager") as zm_cls, \
         patch("web.nav2_manager.DiagnosticsStore") as ds_cls, \
         patch("web.nav2_manager.ensure_map_layers"), \
         patch("web.nav2_manager.os.path.exists", return_value=False):
        zm = zm_cls.return_value
        zm.get_all.return_value = {"keepout_zones": [{"enabled": True}]}
        zm.compile_keepout_mask.return_value = {"enabled_keepouts": 1}
        ds = ds_cls.return_value
        ds.load_active_error.return_value = None
        ds.latch_fault.return_value = {"code": "F1"}
        ds.compact_error_summary.return_value = {"code": "F1", "pose": [0, 0, 0], "clearances": {}}
        return nm.Nav2Manager(meta)


class Nav2ManagerHelperTests(unittest.TestCase):
    def test_pure_helpers(self):
        snap = nmh.empty_diag_snapshot({"fuel_pct": 80})
        self.assertEqual(snap["status"]["fuel_pct"], 80)
        self.assertTrue(nmh.dock_msg_indicates_disconnect("tcp closed"))
        self.assertFalse(nmh.dock_msg_indicates_disconnect("bumper hit"))
        p = nmh.build_nav_goal_payload(1, 2, 0.5, True, False, "g1", (0, 0), [(0.5, 0.5)])
        self.assertEqual(p["id"], "g1")
        self.assertEqual(p["line_start"], [0.0, 0.0])
        self.assertEqual(p["via_points"], [[0.5, 0.5]])
        self.assertIn("timed out", nmh.nav2_startup_error_msg(10.0, "timeout"))
        self.assertIn("exited", nmh.nav2_startup_error_msg(10.0, "exited"))
        self.assertEqual(nmh.encode_json_req(None)[0], None)
        self.assertIn(b"x", nmh.encode_json_req({"x": 1})[0])
        self.assertTrue(nmh.is_dock_retry_stop({"success": True}, False, 0, 2, lambda _d: True))
        self.assertFalse(nmh.is_dock_retry_stop({"success": False}, False, 0, 2, lambda _d: True))

        conn = _FakeConn(200, {"a": 1})
        self.assertEqual(nmh.do_http_once(conn, "GET", "/x", None, {}), {"a": 1})
        with self.assertRaises(RuntimeError):
            nmh.do_http_once(_FakeConn(500, {"err": "x"}), "GET", "/x", None, {})
        nmh.close_quiet(conn)
        self.assertTrue(conn.closed)

        proc = _FakeProc()
        with patch("web.nav2_manager_helpers.os.getpgid", return_value=1234, create=True), \
             patch("web.nav2_manager_helpers.os.killpg", create=True), \
             patch("web.nav2_manager_helpers.signal.SIGKILL", 9, create=True):
            nmh.terminate_proc_group(proc)
        self.assertEqual(proc.poll(), 0)
        with patch("web.nav2_manager_helpers.os.killpg", create=True), \
             patch.object(proc, "wait", side_effect=subprocess.TimeoutExpired("x", 1)):
            self.assertFalse(nmh.wait_proc_sig(proc, 1234, 15, 0.1))


class Nav2ManagerAndMappingTests(unittest.TestCase):
    def test_http_ensure_started_engage_disengage_and_sync(self):
        with tempfile.TemporaryDirectory() as td:
            mgr = _make_mgr(td)
            mgr.mqtt_bridge = MagicMock()
            self.assertFalse(mgr.is_running())
            self.assertFalse(mgr.call_driver("GET", "/x")["success"])
            self.assertEqual(mgr.sync_keepout_mask()["enabled_keepouts"], 1)
            self.assertTrue(mgr.publish_initial_pose(1, 2, 0.3)["success"])
            self.assertFalse(mgr.send_nav_goal(1, 2)["success"])

            with patch("web.nav2_manager.http.client.HTTPConnection", return_value=_FakeConn(200, {"nav2_active": True, "nav2_reload_ok": True, "result": 0})):
                self.assertEqual(mgr._http_json("GET", "/internal/ready")["nav2_active"], True)
            with patch("web.nav2_manager.subprocess.Popen", return_value=_FakeProc()), \
                 patch.object(mgr, "_wait_driver_ready", return_value=(True, "")), \
                 patch.object(mgr, "_http_json", return_value={"success": True, "nav2_reload_ok": True, "result": 0, "status": {"engaged": True, "amcl": [1, 2, 0.5]}}):
                self.assertTrue(mgr.ensure_started(timeout_s=5.0)["success"])
                self.assertTrue(mgr.is_running())
                self.assertTrue(mgr.ensure_started(timeout_s=5.0)["success"])
                self.assertTrue(mgr.engage()["success"])
                self.assertTrue(mgr.send_nav_goal(1, 2, 0.4, True, "g1")["success"])
                self.assertTrue(mgr.publish_initial_pose(1, 2, 0.3)["success"])
                mgr.cancel_nav()
                self.assertEqual(mgr.nav_state, "cancelled")
                self.assertTrue(mgr.wait_nav_state(0.1)["keepout_sync"]["ok"])
                self.assertTrue(mgr.sync_keepout_mask()["nav2_reload_ok"])
                with patch.object(mgr, "_terminate_proc_group"):
                    self.assertTrue(mgr.disengage()["success"])
            self.assertFalse(mgr.is_running())

    def test_dock_reconnect_fault_latch_and_clear_error(self):
        with tempfile.TemporaryDirectory() as td:
            mgr = _make_mgr(td)
            mgr.mqtt_bridge = MagicMock()
            mgr.proc = _FakeProc()
            calls = [{"success": False, "message": "TCP disconnected"}, {"success": True, "message": "docked"}]
            with patch.object(mgr, "_try_dock_once", side_effect=calls), \
                 patch.object(mgr, "get_live_state", return_value={"status": {"engaged": False}}), \
                 patch.object(mgr, "_reengage_for_dock", return_value=True):
                res = mgr.dock_with_reconnect("test", max_disconnect_retries=2)
                self.assertTrue(res["success"])

            ev = threading.Event()
            ev.set()
            self.assertFalse(mgr.dock_with_reconnect("test", cancel_ev=ev)["success"])
            with patch("web.nav2_manager.time.sleep", return_value=None), \
                 patch.object(mgr, "engage", return_value={"success": True}):
                self.assertTrue(mgr._reengage_for_dock(None))

            with patch.object(mgr, "disengage"), \
                 patch.object(mgr, "checkpoint_mapping"):
                mgr.stack_mode = "mapping"
                rec = mgr.latch_error("E_STUCK", "stuck on rug")
                self.assertEqual(rec["code"], "F1")
                self.assertEqual(mgr.stack_mode, "error")

            with patch("web.nav2_manager._ha_press_button", return_value=True):
                mgr.proc = None
                clr = mgr.clear_error()
                self.assertTrue(clr["robot_cleared"])
                self.assertEqual(clr["robot_clear_via"], "ha_button")

    def test_mapping_mixin_lifecycle(self):
        with tempfile.TemporaryDirectory() as td:
            mgr = _make_mgr(td)
            mgr.mqtt_bridge = MagicMock()
            self.assertFalse(mgr.checkpoint_mapping()["success"])
            self.assertFalse(mgr.save_mapping()["success"])
            self.assertIsNone(mgr.get_live_map_png())
            self.assertTrue(mgr._explore_terminal_saved({"state": "completed"}))
            self.assertTrue(mgr._explore_terminal_saved({"state": "disconnected", "frontiers_visited": 1}))
            self.assertFalse(mgr._explore_terminal_saved({"state": "running"}))

            with patch("web.mapping_mixin.subprocess.Popen", return_value=_FakeProc()), \
                 patch.object(mgr, "_wait_driver_ready", return_value=(False, "timeout")), \
                 patch.object(mgr, "stop_stack", return_value={"success": True}):
                self.assertFalse(mgr.start_mapping(timeout_s=1.0)["success"])
                self.assertFalse(mgr.start_quiet_remap(timeout_s=1.0)["success"])

            with patch("web.mapping_mixin.subprocess.Popen", return_value=_FakeProc()), \
                 patch.object(mgr, "_wait_driver_ready", return_value=(True, "")), \
                 patch.object(mgr, "call_driver", return_value={"success": True, "state": "completed", "nav2_reload_ok": True}), \
                 patch.object(mgr, "_http_json", return_value={"success": True}), \
                 patch("web.mapping_mixin.load_map_meta", return_value=mgr.meta), \
                 patch("web.mapping_mixin.urllib.request.urlopen", return_value=io.BytesIO(b"LIVEPNG")), \
                 patch.object(mgr, "_terminate_proc_group"):
                self.assertTrue(mgr.start_mapping(mode="stock_clean")["success"])
                self.assertEqual(mgr.get_live_map_png(), b"LIVEPNG")
                self.assertTrue(mgr.checkpoint_mapping("tag")["success"])
                self.assertTrue(mgr.save_mapping()["success"])
                self.assertTrue(mgr.start_quiet_remap()["success"])
                self.assertTrue(mgr.stop_mapping()["success"])


if __name__ == "__main__":
    unittest.main()
