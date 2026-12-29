# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Unit tests verifying latched cliff hazards and ROS 2 bridge-switch isolation across driver and web layers."""

import os
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

_APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from ros_stubs import install_ros_stubs  # noqa: E402

install_ros_stubs()


def _cliff_driver(**kw):
    base = dict(
        engaged=True, auto_mode=True, sock=object(), backend=None,
        wheel_drops=False, cliff_active=True, ext_pwr=0, vext_v=0.0,
        goal_cancel_ev=threading.Event(), uart_recovered_ev=threading.Event(),
        stalled_ev=threading.Event(), snag_ev=threading.Event(),
        obstacle_ev=threading.Event(), bumper_ev=threading.Event(),
        move_done_ev=threading.Event(), rotate_done_ev=threading.Event(),
        _tier2_sensors_verified=True, _engage_handshake_active=False,
        _stop_ev=threading.Event(), last_error="", motion_profile="clean",
        bumpers={}, wall_sensor_mm=-1.0, amcl_pose=[0.0, 0.0, 0.0],
        _send_line=lambda _s: True, set_motion_profile=MagicMock(),
    )
    base.update(kw)
    return SimpleNamespace(**base)


class CliffHazardGuardsTests(unittest.TestCase):
    def test_status_dict_and_web_guards_surface_cliff_active(self):
        from driver.odometry_tf import OdometryTfMixin
        import web.config as wcfg
        from web.mission_phase_helpers import disconnect_abort_reason
        from web.nav2_manager import Nav2Manager
        from web.routes_control_helpers import is_error_top_state
        self.assertIn("cliff_active", wcfg._default_status())
        self.assertFalse(wcfg._default_status()["cliff_active"])
        self.assertTrue(wcfg.status_hazard_active({"cliff_active": True}))
        self.assertFalse(wcfg.status_hazard_active({"cliff_active": False, "wheel_drops": False}))
        self.assertIsNotNone(disconnect_abort_reason((0.0, 0.0), {"ext_pwr": 0, "cliff_active": True}))
        mgr_err = SimpleNamespace(error_state=None)
        self.assertTrue(is_error_top_state(mgr_err, {"cliff_active": True}, "idle"))
        nm = Nav2Manager.__new__(Nav2Manager)
        nm.get_live_state = lambda force=True: {"status": {"engaged": False, "cliff_active": True}}
        self.assertFalse(nm._is_dock_disconnect({"message": "TCP disconnected"}))
        drv = _cliff_driver(
            odom_x=0.0, odom_y=0.0, odom_th=0.0, vx=0.0, vth=0.0,
            busy_maneuver=None, nav_state="idle", tf_map_odom=[0.0, 0.0, 0.0],
            vac_rpm=0, brush_rpm=0,
            fuel_pct=80.0, valid_rays=100, lds_hz=5.0,
            vacuum_on=False, brush_on=False, esp_mode=0, esp_wp_idx=0,
            uart_fault_active=False, uart_recoveries=0, last_event="",
            _scan_age_s=lambda: 0.1, _live_map_meta_dict=lambda: {},
        )
        self.assertTrue(OdometryTfMixin.get_status_dict(drv)["cliff_active"])

    def test_motion_primitives_corner_rotate_and_tier2_block_on_cliff(self):
        from driver.corner_rotate import CornerRotateMixin
        from driver.dock_controller_helpers import _dock_snap_safe, tier2_restore_blocked
        from driver.esp_transport import EspTransportMixin
        from driver.motion_primitives import MotionPrimitivesMixin
        drv = _cliff_driver()
        drv.goal_cancel_ev.set()
        mp = MotionPrimitivesMixin()
        for k, v in vars(drv).items():
            setattr(mp, k, v)
        self.assertEqual(mp._post_uart_wait_status(), "fault")
        self.assertEqual(mp._uart_abort_check(), "fault")
        self.assertEqual(mp._check_abort_flags(), "fault")
        self.assertEqual(mp._ir_falloff_poll(50.0), "fault")
        self.assertIn("Cliff", mp._motion_abort_reason())
        self.assertFalse(mp._ready_for_motion())
        self.assertFalse(mp.execute_move_primitive(0.1)["success"])
        self.assertFalse(mp.execute_corner_creep()["success"])
        self.assertTrue(drv.goal_cancel_ev.is_set())
        cr = CornerRotateMixin()
        for k, v in vars(drv).items():
            setattr(cr, k, v)
        self.assertEqual(cr._abort_status()["status"], "fault")
        self.assertIn("Cliff", cr._rotate_ready_err())
        self.assertFalse(cr.execute_rotate_primitive(0.5)["success"])
        self.assertTrue(tier2_restore_blocked(drv))
        drv_vext = _cliff_driver(cliff_active=False, vext_v=19.0)
        self.assertTrue(tier2_restore_blocked(drv_vext))
        self.assertFalse(_dock_snap_safe(drv, 0.0))
        drv.uart_fault_ev = threading.Event()
        drv.uart_dead_ev = threading.Event()
        drv.uart_recoveries = 0
        drv._wait_fresh_scan = lambda timeout=4.0: []
        drv.publish_initial_pose = lambda *_a: None
        drv._auto_relocalize_if_drifted = lambda **_kw: None
        drv._clear_costmaps = lambda: None
        drv._restore_tier2_motors = lambda *_a: None
        EspTransportMixin._finish_tier2_restore(drv, True, True, "clean", [0, 0, 0], False)
        drv.set_motion_profile.assert_not_called()

    def test_bumper_calibrator_frontier_mapping_and_loc_block_on_cliff(self):
        from driver.auto_calibrator import AutoCalibrator
        from driver.auto_calibrator_helpers import driver_ready_for_cal
        from driver.bumper_recovery import BumperRecoveryMixin
        from driver.bumper_sensors import BumperSensorsMixin
        from driver.bumper_tap_actions import BumperTapActionsMixin
        from driver.frontier_grid import driver_has_fault, explore_attempt_aborted
        from driver.localization import LocalizationMixin
        from driver.localization_helpers import _direct_tilt_active, spin_alive
        from driver.mapping_controller import MappingControllerMixin
        from driver.stripe_path import StripePathMixin
        drv = _cliff_driver()
        with patch("driver.bumper_recovery.GoalStatus", SimpleNamespace(STATUS_ABORTED=6, STATUS_CANCELED=5)):
            self.assertEqual(BumperRecoveryMixin._abort_bumper_tap(drv)[0], 6)
        self.assertTrue(BumperTapActionsMixin._recovery_aborted(drv))
        self.assertFalse(BumperSensorsMixin._escape_ready(drv))
        self.assertTrue(StripePathMixin._plan_aborted(drv))
        self.assertFalse(driver_ready_for_cal(drv)[0])
        self.assertIn("Cliff", driver_ready_for_cal(drv)[1])
        ac = AutoCalibrator.__new__(AutoCalibrator)
        ac._stop_ev = threading.Event()
        self.assertTrue(ac._aborted(drv))
        self.assertTrue(explore_attempt_aborted(threading.Event(), drv, 1))
        self.assertTrue(driver_has_fault(drv))
        self.assertFalse(_direct_tilt_active(drv))
        self.assertFalse(spin_alive(drv))
        self.assertTrue(LocalizationMixin._fix_aborted(drv))
        self.assertEqual(LocalizationMixin._apply_accepted_stationary_fix(drv, "t", {}, None, [], None, 0, 0.0, 0.0)["reason"], "wheel_drop_or_snag")
        mc = MappingControllerMixin()
        mc.rx_stop_ev = threading.Event()
        mc.last_error = "Cliff hazard (CLIFF front 0)"
        mc.wheel_drops, mc.cliff_active = False, True
        self.assertTrue(mc._last_error_blocks_reconnect())
        self.assertFalse(mc._reconnect_safe_to_engage())

    def test_path_events_toctou_and_bridge_switch_blanked_at_source(self):
        import driver.path_events as pe_mod
        from robot_profiles import create_robot
        from robot_profiles_helpers import active_target_override
        from web.routes_robots import _resolved_robot_target
        sent = []
        pe = pe_mod.PathEventsMixin()
        pe.engaged, pe.wheel_drops, pe.cliff_active = True, False, True
        pe.goal_cancel_ev = threading.Event()
        pe._send_path_to_esp = lambda *a, **kw: sent.append(a)
        pe._stop_all_motion = lambda: None
        pe._send_path_ps([(1.0, 0.0)], {"yaw": 0.0, "has_yaw": False})
        self.assertEqual(sent, [])
        with patch.object(pe_mod, "GoalStatus", SimpleNamespace(STATUS_ABORTED=6, STATUS_CANCELED=5)):
            self.assertEqual(pe._send_or_abort_replan({}, [(1.0, 0.0)], False, False, 1.0, 8.5), 6)
        mgr_r2 = SimpleNamespace(_robot_target_synced=True, robot_host="r2", robot_port=9100, bridge_switch_entity="switch.old", robot_backend="ros2_cmd_vel")
        self.assertEqual(active_target_override(mgr_r2)[2], "")
        self.assertEqual(_resolved_robot_target(mgr_r2, {"robot_backend": "ros2_cmd_vel", "bridge_switch_entity": "switch.old"})[2], "")
        with tempfile.TemporaryDirectory() as td:
            create_robot({"name": "R2", "model": "neato_d8_d10", "robot_backend": "ros2_cmd_vel", "bridge_switch_entity": "switch.old"}, data_dir=td)
            self.assertEqual(active_target_override(None, data_dir=td)[2], "")
        with open(os.path.join(_APP_DIR, "..", "run.sh"), encoding="utf-8") as fh:
            run_sh = fh.read()
        self.assertIn('export NEATO_BRIDGE_SWITCH=""', run_sh)
