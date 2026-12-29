# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""ROS 2 Trigger services for engage, disengage, stop, motors, and undock."""

from collections import deque
from contextlib import nullcontext
import math
import time

from driver.dock_controller_helpers import clean_motor_ready_err
from driver.geom_utils import calibrate_battery_pct, wrap_angle
from driver.robot_backend import maybe_backend_trigger


SUCTION_PRESETS = {
    "eco": (45, 900),
    "normal": (65, 1200),
    "turbo": (90, 1500),
}


class DriverServicesMixin:
    def _preset_pair(self) -> tuple:
        key = str(getattr(self, "suction_preset", "normal") or "normal").strip().lower()
        return SUCTION_PRESETS.get(key, SUCTION_PRESETS["normal"])

    def _vac_cmd_pct(self) -> int:
        return int(self._preset_pair()[0])

    def _brush_cmd_rpm(self) -> int:
        return int(self._preset_pair()[1])

    def _apply_live_tool(self, attr: str, cmd: str, be_fn, val: int):
        if not getattr(self, attr, False): return
        if be_fn is not None: be_fn(True, val)
        else: self._send_line(cmd)

    def _apply_live_preset(self, vac_pct: int, brush_rpm: int):
        if not (getattr(self, "engaged", False) and getattr(self, "auto_mode", False)): return
        be = getattr(self, "backend", None)
        if getattr(be, "uses_nav2_controller", False):
            self._apply_live_tool("vacuum_on", "", be.set_vacuum, vac_pct)
            self._apply_live_tool("brush_on", "", be.set_brush, brush_rpm)
            return
        from driver.dock_controller_helpers import clean_motor_ready_err
        if clean_motor_ready_err(self): return
        self._apply_live_tool("vacuum_on", f"#VAC {vac_pct}", None, vac_pct)
        self._apply_live_tool("brush_on", f"#BRUSH {brush_rpm}", None, brush_rpm)

    def set_suction_preset(self, preset: str) -> dict:
        key = str(preset or "normal").strip().lower()
        if key not in SUCTION_PRESETS:
            return {"success": False, "message": f"Unknown suction preset: {preset}"}
        self.suction_preset = key
        vac_pct, brush_rpm = SUCTION_PRESETS[key]
        self._apply_live_preset(vac_pct, brush_rpm)
        return {"success": True, "preset": key, "vac_pct": vac_pct, "brush_rpm": brush_rpm}
    def _try_read_charger_once(self, require_power: bool = False):
        from battery_cal import has_valid_charger_kv, has_valid_power_kv
        kv = self._parse_kv(self._handshake_cmd("GetCharger", wait_s=2.0, expect="FuelPercent"))
        if not (has_valid_power_kv(kv) if require_power else has_valid_charger_kv(kv)): time.sleep(0.25); return None
        self._apply_charger_kv(kv); return kv
    def _read_charger_kv(self, require_power: bool = False):
        for _ in range(3):
            if (kv := self._try_read_charger_once(require_power=require_power)) is not None: return kv
        return None

    def _get_fuel_samples(self):
        buf = getattr(self, "_fuel_samples", None)
        if buf is None:
            buf = deque(maxlen=5)
            self._fuel_samples = buf
        return buf

    def _set_fuel_value(self, raw_fuel: float):
        self.raw_fuel_pct, self.fuel_valid = raw_fuel, True
        self.fuel_pct = calibrate_battery_pct(raw_fuel)

    @staticmethod
    def _fuel_value_valid(raw_fuel: float) -> bool:
        return math.isfinite(raw_fuel) and 0.0 < raw_fuel <= 100.0

    def _handle_fuel_drop(self, buf: deque, raw_fuel: float) -> bool:
        if raw_fuel >= float(getattr(self, "raw_fuel_pct", raw_fuel)) - 12.0:
            self._fuel_drop_streak = 0
            return False
        self._fuel_drop_streak = int(getattr(self, "_fuel_drop_streak", 0)) + 1
        if self._fuel_drop_streak < 3:
            return True
        buf.clear()
        self._fuel_drop_streak = 0
        return False

    def _record_raw_fuel(self, raw_fuel: float):
        if not self._fuel_value_valid(raw_fuel):
            return
        buf = self._get_fuel_samples()
        if not getattr(self, "fuel_valid", False):
            buf.clear()
            buf.append(raw_fuel)
            self._fuel_drop_streak = 0
            self._set_fuel_value(raw_fuel)
            return
        if self._handle_fuel_drop(buf, raw_fuel):
            return
        buf.append(raw_fuel)
        ordered = sorted(buf)
        self._set_fuel_value(ordered[len(ordered) // 2] if len(ordered) >= 3 else raw_fuel)

    def _ext_pwr_from_vext(self, vext_v: float, kv: dict):
        from battery_cal import parse_ext_pwr_flag
        if vext_v >= 10.0: return 1
        if vext_v < 5.0: return 0
        flag = parse_ext_pwr_flag(kv.get("ExtPwrPresent"))
        return getattr(self, "ext_pwr", 0) if flag is None else flag

    def _apply_power_kv(self, kv: dict):
        from battery_cal import parse_ext_pwr_flag, parse_vext_volts
        vext = parse_vext_volts(kv.get("VExtV"))
        if vext is not None: self.vext_v, self.ext_pwr = vext, self._ext_pwr_from_vext(vext, kv)
        elif (flag := parse_ext_pwr_flag(kv.get("ExtPwrPresent"))) is not None:
            self.ext_pwr = flag; self.vext_v = 0.0 if flag == 0 else self.vext_v

    def _apply_charging_kv(self, kv: dict):
        from battery_cal import parse_ext_pwr_flag
        if self.ext_pwr == 0: self.charging_active = False
        elif (chg := parse_ext_pwr_flag(kv.get("ChargingActive"))) is not None: self.charging_active = bool(chg)
    def _apply_charger_kv(self, kv: dict):
        from battery_cal import parse_finite_float
        if (fp := parse_finite_float(kv.get("FuelPercent"))) is not None: self._record_raw_fuel(fp)
        self._apply_power_kv(kv); self._apply_charging_kv(kv)

    def _compose_slam_offset_fields(self):
        if not getattr(self, "_slam_odom_started", False):
            return
        bx, by, bth = getattr(self, "_slam_odom_offset", (0.0, 0.0, 0.0))
        cb, sb = math.cos(bth), math.sin(bth)
        ox, oy, oth = float(self.odom_x), float(self.odom_y), float(self.odom_th)
        self._slam_odom_offset = [bx + cb * ox - sb * oy, by + sb * ox + cb * oy, wrap_angle(bth + oth)]

    def _zero_odom_fields(self, zero_odom: bool):
        if zero_odom:
            self.odom_x = self.odom_y = self.odom_th = self.vx = self.vth = 0.0

    def _is_slam_odom_mode(self) -> bool:
        return bool(getattr(self, "parallel_slam", False) or getattr(self, "mode", "") == "mapping")

    def _accumulate_slam_odom_before_reset(self, zero_odom: bool = False):
        if not self._is_slam_odom_mode():
            self._zero_odom_if_needed(zero_odom)
            return
        with (getattr(self, "_tf_lock", None) or nullcontext()):
            self._compose_slam_offset_fields()
            self._slam_odom_started = True
            self._zero_odom_fields(zero_odom)

    def _zero_odom_if_needed(self, zero_odom: bool):
        if zero_odom:
            self._zero_odom_locked()

    def _zero_odom_locked(self):
        lock = getattr(self, "_tf_lock", None) or nullcontext()
        with lock:
            self.odom_x = self.odom_y = self.odom_th = self.vx = self.vth = 0.0

    def _reset_engage_state(self):
        from driver.dock_controller_helpers import dock_hazard_active
        self._accumulate_slam_odom_before_reset(zero_odom=True)
        self._last_telem_ts = 0.0
        self.passive_mapping = self.vacuum_on = self.brush_on = self.side_brush_on = self.uart_fault_active = False
        for ev in (self.uart_fault_ev, self.uart_dead_ev, self.uart_recovered_ev): ev.clear()
        if not dock_hazard_active(self): self.last_error = ""
        self.nav_state = "idle"
        with self._bumper_lock: self._bumper_hits.clear()

    def _reset_post_auto_scan_state(self) -> int:
        self.odom_x = self.odom_y = self.odom_th = self.vx = self.vth = 0.0
        self.valid_rays = 0
        self._last_scan_ts = 0.0
        self._prev_scan_sig = self._prev_scan_odom = None
        self._frozen_scan_streak = 0
        if getattr(self, "lds_stalled_ev", None) is not None:
            self.lds_stalled_ev.clear()
        with (getattr(self, "_chamfer_lock", None) or nullcontext()):
            self._last_scan_odom = self._chamfer_scan = None
            return int(getattr(self, "_last_scan_seq", 0))

    def _wait_auto_scan_once(self, pre_auto_scan_seq: int) -> bool:
        if self._fresh_auto_scan_ready(pre_auto_scan_seq):
            return True
        self.scan_ev.clear()
        self.scan_ev.wait(timeout=4.0)
        return self._fresh_auto_scan_ready(pre_auto_scan_seq)

    def _wait_engage_initial_scan(self, pre_auto_scan_seq: int) -> bool:
        ready, idx = False, 0
        while (not ready) and idx < 3:
            ready = self._wait_auto_scan_once(pre_auto_scan_seq)
            idx += 1
        return ready

    def _fresh_auto_scan_ready(self, pre_auto_scan_seq: int) -> bool:
        from driver.mapping_lifecycle_helpers import assert_hazard_clear
        assert_hazard_clear(self, "Engage")
        if not self.engaged or not self.sock:
            raise RuntimeError(self.last_error or "TCP bridge disconnected waiting for initial scan")
        return int(getattr(self, "_last_scan_seq", 0)) > pre_auto_scan_seq and self.valid_rays >= 50

    def _set_docked_seed_pose(self):
        lx_off, ly_off = self._laser_offset()
        dth = float(getattr(self, "dock_staging_yaw", 0.0))
        ca, sa = math.cos(dth), math.sin(dth)
        self._set_map_pose(-(ca * lx_off - sa * ly_off), -(sa * lx_off + ca * ly_off), dth)

    def _set_undocked_seed_pose(self, saved_last_amcl):
        from driver.dock_controller_helpers import valid_undocked_seed
        if valid_undocked_seed(self, saved_last_amcl):
            self._set_map_pose(float(saved_last_amcl[0]), float(saved_last_amcl[1]), float(saved_last_amcl[2]))
        else:
            self._set_map_pose(self.dock_staging_x, self.dock_staging_y, self.dock_staging_yaw)

    def _relocalize_engage_pose(self, got_fresh_scan: bool):
        if not got_fresh_scan:
            self.get_logger().warning("[ENGAGE] No fresh post-#AUTO ON scan received; skipping initial relocalization")
            return
        r_loc = self._auto_relocalize_if_drifted(force_global=False)
        loc_err = float(r_loc.get("new_err", r_loc.get("cur_err", 9.9))) if isinstance(r_loc, dict) else 9.9
        if loc_err > 0.065:
            self._auto_relocalize_if_drifted(force_global=True)

    def _seed_engage_pose(self, saved_last_amcl, got_fresh_scan: bool = False, relocalize: bool = False):
        if self._on_dock_power():
            self._set_docked_seed_pose()
            return
        self._set_undocked_seed_pose(saved_last_amcl)
        if relocalize:
            self._relocalize_engage_pose(got_fresh_scan)

    def _on_dock_power(self) -> bool:
        return self.ext_pwr == 1 or self.vext_v >= 10.0

    def _capture_dock_calib_if_docked(self, got_fresh: bool):
        if getattr(self, "parallel_slam", False) and got_fresh and self._on_dock_power() and getattr(self, "dock_calib_ranges", None) is None:
            self.dock_calib_ranges = list(self.last_ranges)

    def _engage_settle_delay(self) -> float:
        return 0.6 if (self._last_disconnect_ts > 0.0 and (time.monotonic() - self._last_disconnect_ts) < 30.0) else 2.5

    def _open_and_spawn_rx(self):
        import threading
        from driver.mapping_lifecycle_helpers import _join_rx_thread_quiet
        _join_rx_thread_quiet(self)
        hot = self._last_disconnect_ts > 0.0 and (time.monotonic() - self._last_disconnect_ts) < 60.0
        s = self._open_bridge_socket(hot)
        self.rx_stop_ev.clear()
        self.auto_mode, self._engage_handshake_active, self.sock = False, True, s
        self.rx_thread = threading.Thread(target=self._rx_loop, args=(s,), daemon=True)
        self.rx_thread.start()

    def _run_engaged_initial_fix(self, saved_last_amcl, pre_seq: int):
        from driver.mapping_lifecycle_helpers import assert_hazard_clear
        self._stationary_fix_active = True
        try:
            self.auto_mode = self.engaged = True
            self._push_initial_tf_line()
            got_fresh = self._wait_engage_initial_scan(pre_seq)
            assert_hazard_clear(self, "Engage")
            self._capture_dock_calib_if_docked(got_fresh)
            self._seed_engage_pose(saved_last_amcl, got_fresh_scan=got_fresh, relocalize=True)
            assert_hazard_clear(self, "Engage")
        finally:
            self._stationary_fix_active = False

    def _start_engage_handshake(self, saved_last_amcl):
        from driver.mapping_lifecycle_helpers import run_engage_auto_handshake
        self._open_and_spawn_rx()
        pong = self._handshake_cmd("#PING", wait_s=2.0, expect="#PONG")
        if "#PONG" not in pong: raise RuntimeError(f"Unexpected PING response: {pong!r}")
        run_engage_auto_handshake(self)
        pre_seq = self._reset_post_auto_scan_state()
        self._seed_engage_pose(saved_last_amcl)
        self._run_engaged_initial_fix(saved_last_amcl, pre_seq)

    def _apply_eff_map_odom_tf(self, tx0, ty0, tyaw0, slam_off):
        if hasattr(self, "_effective_map_odom_tf"):
            return self._effective_map_odom_tf(tx0, ty0, tyaw0, slam_off=slam_off)
        return tx0, ty0, tyaw0

    def _push_initial_tf_line(self):
        if not (hasattr(self, "tf_map_odom") and hasattr(self, "_send_line")):
            return
        with (getattr(self, "_tf_lock", None) or nullcontext()):
            tx0, ty0, tyaw0 = self.tf_map_odom
            slam_off = tuple(getattr(self, "_slam_odom_offset", (0.0, 0.0, 0.0)))
        tx0, ty0, tyaw0 = self._apply_eff_map_odom_tf(tx0, ty0, tyaw0, slam_off)
        self._send_line(f"#TF {tx0:.4f} {ty0:.4f} {tyaw0:.4f}")

    def _engage_already_active(self) -> bool:
        return bool(self.engaged and self.sock and self.auto_mode)

    def srv_engage(self, req, res):
        if maybe_backend_trigger(self, "engage", res):
            return res
        with self.ctrl_lock:
            if self._engage_already_active():
                self._last_engage_ok_ts = time.monotonic()
                res.success, res.message = True, "Already engaged"
                return res
            try:
                from driver.mapping_lifecycle_helpers import invalidate_passive_reconnect, teardown_stale_passive_for_engage
                invalidate_passive_reconnect(self); teardown_stale_passive_for_engage(self)
                saved = list(self.last_known_amcl) if self.last_known_amcl else None
                self._start_engage_handshake(saved)
                self._last_engage_ok_ts = time.monotonic()
                res.success = True
                res.message = (
                    f"Engaged onboard controller (ext_pwr={self.ext_pwr}, "
                    f"vext={self.vext_v:.2f}V, fuel={self.fuel_pct:.1f}% "
                    f"(raw={getattr(self, 'raw_fuel_pct', 0.0):.0f}%), rays={self.valid_rays})"
                )
            except Exception as exc:
                self.last_error = str(exc)
                from driver.mapping_lifecycle_helpers import teardown_failed_engage; teardown_failed_engage(self)
                res.success, res.message = False, f"Engage failed: {exc}"
            finally:
                self._engage_handshake_active = False
        return res

    def srv_disengage(self, req, res):
        from driver.follow_path_helpers import bump_stop_cancel_seq; bump_stop_cancel_seq(self)
        if maybe_backend_trigger(self, "disengage", res): return res
        from driver.mapping_lifecycle_helpers import invalidate_passive_reconnect, send_disengage_teardown, stop_active_background_tasks
        self._disengaging, self.engaged = True, False
        invalidate_passive_reconnect(self)
        self.cancel_active_goal(); stop_active_background_tasks(self)
        with self.ctrl_lock:
            self.engaged = False
            self.busy_maneuver = None
            try:
                send_disengage_teardown(self)
                res.success, res.message = True, "Disengaged cleanly"
            except Exception as exc:
                self.last_error = str(exc)
                res.success, res.message = False, f"Disengage error: {exc}"
            finally:
                from driver.mapping_lifecycle_helpers import _join_rx_thread_quiet
                self._disengaging = False
                self.auto_mode = self.passive_mapping = self.vacuum_on = self.brush_on = self.side_brush_on = False
                self._last_disconnect_ts = time.monotonic()
                self.rx_stop_ev.set()
                self._close_sock_quiet()
                _join_rx_thread_quiet(self)
                try:
                    self.ha_switch(False)
                except Exception:
                    pass
        return res

    def srv_stop(self, req, res):
        from driver.robot_backend_ros2 import bump_stop_cancel_seq
        bump_stop_cancel_seq(self)
        if maybe_backend_trigger(self, "stop", res): return res
        from driver.mapping_lifecycle_helpers import stop_active_background_tasks
        self.cancel_active_goal(); stop_active_background_tasks(self)
        self.busy_maneuver = None
        if self.sock:
            self._send_line("#STOP")
            if getattr(self, "passive_mapping", False): self._send_line("Clean Stop")
        self.vacuum_on = self.brush_on = self.side_brush_on = False
        res.success, res.message = True, "Stopped motors, vacuum, and brush"
        return res

    def srv_vacuum_on(self, req, res):
        if maybe_backend_trigger(self, "vacuum_on", res):
            return res
        if (err := clean_motor_ready_err(self)): res.success, res.message = False, err; return res
        pct = self._vac_cmd_pct()
        if not self._send_line(f"#VAC {pct}"): res.success, res.message = False, (self.last_error or "Robot disconnected"); return res
        self.vacuum_on = True; res.success, res.message = True, f"Vacuum ON ({pct}%)"
        return res

    def srv_vacuum_off(self, req, res):
        if maybe_backend_trigger(self, "vacuum_off", res):
            return res
        if self.sock and self.auto_mode:
            self._send_line("#VAC 0")
        self.vacuum_on = False
        res.success, res.message = True, "Vacuum OFF"
        return res

    def _side_brush_sync_enabled(self) -> bool:
        return bool(getattr(self, "side_brush_enabled", False) and (getattr(self, "bridge_caps", None) or {}).get("side_brush"))
    def _maybe_sync_side_brush(self, turn_on: bool) -> bool:
        if not self._side_brush_sync_enabled(): return True
        ok = bool(self._send_line("#SIDE_BRUSH 100" if turn_on else "#SIDE_BRUSH 0"))
        self.side_brush_on = bool(turn_on and ok); return ok
    def _send_brush_on_cmds(self, rpm: int) -> bool:
        if not self._send_line(f"#BRUSH {rpm}"): return False
        self.brush_on = True
        if not self._maybe_sync_side_brush(True): self.brush_on = False; return False
        return True
    def srv_brush_on(self, req, res):
        if maybe_backend_trigger(self, "brush_on", res): return res
        if (err := clean_motor_ready_err(self)): res.success, res.message = False, err; return res
        rpm = self._brush_cmd_rpm()
        if not self._send_brush_on_cmds(rpm): res.success, res.message = False, (self.last_error or "Robot disconnected"); return res
        res.success, res.message = True, f"Brush ON ({rpm} RPM)"; return res

    def srv_brush_off(self, req, res):
        if maybe_backend_trigger(self, "brush_off", res):
            return res
        if self.sock and self.auto_mode:
            self._send_line("#BRUSH 0")
            self._maybe_sync_side_brush(False)
        self.brush_on = False
        res.success, res.message = True, "Brush OFF"
        return res

    def _send_side_brush_if_active(self, turn_on: bool) -> bool:
        if self.sock and self.auto_mode: return bool(self._send_line("#SIDE_BRUSH 100" if turn_on else "#SIDE_BRUSH 0"))
        return not turn_on
    def _side_brush_supported(self) -> bool: return bool((getattr(self, "bridge_caps", None) or {}).get("side_brush"))
    def _side_brush_ready_err(self, turn_on: bool) -> str: return clean_motor_ready_err(self) if turn_on else ""
    def _side_brush_skip_msg(self, turn_on: bool) -> str:
        if not self._side_brush_supported(): return "Side brush not supported by bridge"
        return "Side brush disabled in config" if (turn_on and not getattr(self, "side_brush_enabled", False)) else ""

    def _side_brush_apply(self, turn_on: bool) -> tuple:
        if not turn_on: self._send_side_brush_if_active(False); self.side_brush_on = False; return True, "Side brush OFF"
        if not self._send_side_brush_if_active(True): return False, (self.last_error or "Robot disconnected")
        self.side_brush_on = True; return True, "Side brush ON"
    def _set_side_brush(self, turn_on: bool) -> tuple:
        if (skip_msg := self._side_brush_skip_msg(turn_on)):
            if not turn_on: self.side_brush_on = False
            return True, skip_msg
        if (err := self._side_brush_ready_err(turn_on)): return False, err
        return self._side_brush_apply(turn_on)

    def srv_side_brush_on(self, req, res):
        if maybe_backend_trigger(self, "side_brush_on", res):
            return res
        res.success, res.message = self._set_side_brush(True)
        return res

    def srv_side_brush_off(self, req, res):
        if maybe_backend_trigger(self, "side_brush_off", res):
            return res
        res.success, res.message = self._set_side_brush(False)
        return res

    def _clear_err_cmd(self) -> str:
        caps = getattr(self, "bridge_caps", None) or {}
        if caps.get("proto", 1) >= 2:
            return "#CLEAR_ERR"
        return "GetErr clear" if caps.get("gen", 3) == 2 else "SetUIError clearall"

    def clear_robot_error(self) -> dict:
        """Clear driver error text and send the generation-appropriate clear command if connected."""
        self.last_error = ""; self.cliff_active = False
        sent = bool(self._send_line(self._clear_err_cmd())) if getattr(self, "sock", None) else False
        return {
            "success": True,
            "robot_cleared": sent,
            "message": "Robot error cleared via bridge" if sent else "Driver error cleared (bridge not connected)",
        }

    def _already_off_dock(self):
        if not (self.ext_pwr == 0 and self.vext_v < 5.0):
            return None
        wpre = self._measure_dock_walls(self._wait_fresh_scan(timeout=2.0))
        if wpre is not None and wpre["d_back"] >= 0.45:
            return wpre["d_back"]
        return None

    def _run_undock_move(self) -> tuple:
        from driver.dock_controller_helpers import send_and_wait_undock_move, undock_move_aborted, wait_undock_ext_pwr_clear
        if (d_back := self._already_off_dock()) is not None:
            return True, f"Already off dock (d_back={d_back:.2f}m, ext_pwr=0, vext={self.vext_v:.2f}V)"
        if (err := send_and_wait_undock_move(self) or undock_move_aborted(self) or wait_undock_ext_pwr_clear(self, 4.5)): return False, err
        wcheck = self._measure_dock_walls(self._wait_fresh_scan(timeout=3.0))
        self.get_logger().info(f"Post-undock wall check: {wcheck}")
        return True, f"Undocked to odom=({self.odom_x:.2f}, {self.odom_y:.2f}), ext_pwr={self.ext_pwr}, vext={self.vext_v:.2f}V"

    def _run_undock_guarded(self, res):
        from driver.dock_controller_helpers import maybe_ros2_undock, undock_abort_reason
        from driver.robot_backend_ros2 import activate_locked_maneuver, snapshot_and_cancel_goal
        pre_seq = snapshot_and_cancel_goal(self)
        with self.ctrl_lock:
            if (reason := undock_abort_reason(self) or activate_locked_maneuver(self, "undock", pre_seq)):
                res.success, res.message = False, reason; return res
            try:
                if not maybe_ros2_undock(self, res): res.success, res.message = self._run_undock_move()
            except Exception as exc: self.last_error = str(exc); res.success, res.message = False, f"Undock error: {exc}"
            finally: self.busy_maneuver = None
        return res

    def srv_undock(self, req, res):
        from driver.dock_controller_helpers import undock_abort_reason
        if (reason := undock_abort_reason(self)): res.success, res.message = False, reason; return res
        return self._run_undock_guarded(res)
