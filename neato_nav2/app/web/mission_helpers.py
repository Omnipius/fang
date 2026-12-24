# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Mission runner helpers: motor/eco control, battery recharge, disconnect recovery, and nav polling."""

import math
import os
import time
from typing import Optional

from web.mission_eco import (
    reset_stationary_pause_state,
    stripe_goal_already_covered,
    update_eco_motors,
    update_stationary_pause_eco,
)
from web.config import (
    LIVE_ENV_DELTA,
    LIVE_ENV_PGM,
    LIVE_ENV_YAML,
    _ha_get_state,
    _ha_press_button,
    calibrate_battery_pct,
)


def _norm_state(val) -> str:
    return ("" if val is None else str(val)).strip().lower()


def _parse_nonneg_float(raw_val) -> Optional[float]:
    try:
        val = float(raw_val)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) and val >= 0.0 else None


def _recharge_min_done(target_pct: float) -> float:
    return max(70.0, target_pct - 5.0) if target_pct >= 75.0 else target_pct


def _recharge_min_wait_s(state: str, ma: Optional[float]) -> float:
    if state == "off":
        return 120.0
    if state == "on":
        return 0.0 if ma is not None else 1800.0
    return 600.0


class MissionHelpersMixin:
    """Reusable operational helpers mixed into CleanMissionRunner."""

    def _record_tracker_from_status(self, tracker, s: dict, cleaning_now: bool):
        pose = (s or {}).get("amcl") or (s or {}).get("odom")
        if tracker is not None and pose and len(pose) >= 3:
            tracker.record_pose(
                float(pose[0]), float(pose[1]), cleaning_now,
                odom=s.get("odom"), tf_map_odom=s.get("tf_map_odom"),
                pose_fix_seq=s.get("pose_fix_seq"), th=float(pose[2]),
            )

    def _update_progress_xy(self, pose, last_prog_xy, last_prog_ts: float):
        if not pose or len(pose) < 2:
            return last_prog_xy, last_prog_ts
        px, py = float(pose[0]), float(pose[1])
        if last_prog_xy is None or math.hypot(px - last_prog_xy[0], py - last_prog_xy[1]) >= 0.20:
            return (px, py), time.monotonic()
        return last_prog_xy, last_prog_ts

    def _reset_cleaned_streak(self):
        self._cleaned_streak_ts = 0.0
        self._cleaned_streak_xy = None

    def _update_eco_motors(self, tracker, px: float, py: float, pth: float, goal_xy, vacuum: bool, brush: bool, chain_wps: list = None):
        update_eco_motors(self, tracker, px, py, pth, goal_xy, vacuum, brush, chain_wps=chain_wps)

    @staticmethod
    def _is_cleaning_active(s: dict, allow_eco: bool, vacuum: bool, brush: bool) -> bool:
        if not (vacuum or brush):
            return bool(allow_eco)
        return int(s.get("vac_rpm") or 0) >= 300 or int(s.get("brush_rpm") or 0) >= 100

    def _track_nav_pose(self, tracker, s: dict, pose, allow_eco: bool, vacuum: bool, brush: bool, goal_xy, chain_wps: list = None):
        if tracker is None or not pose or len(pose) < 3:
            return
        self._record_tracker_from_status(tracker, s, self._is_cleaning_active(s, allow_eco, vacuum, brush))
        if allow_eco and (vacuum or brush):
            self._update_eco_motors(tracker, float(pose[0]), float(pose[1]), float(pose[2]), goal_xy, vacuum, brush, chain_wps=chain_wps)

    def _early_clean_done(self, tracker, pose, goal_xy, early_clean_ok: bool, goal_yaw) -> bool:
        if not (early_clean_ok and stripe_goal_already_covered(tracker, pose, goal_xy, goal_yaw=goal_yaw)):
            return False
        self.mgr.get_logger().info(f"[STRIPE_EARLY_DONE] Goal ({goal_xy[0]:.2f},{goal_xy[1]:.2f}) already covered/crossed -> advancing")
        if hasattr(self.mgr, "cancel_nav"):
            self.mgr.cancel_nav()
        return True

    def _poll_done_reason(self, live: dict, s: dict, pose, allow_eco: bool, vacuum: bool, brush: bool):
        return "brush_snag" if self._brush_step_snagged(s, pose, allow_eco, vacuum, brush) else self._done_nav_state(live["nav_state"])

    def _poll_pre_track(self, s: dict, vacuum: bool, brush: bool, on_poll):
        if on_poll is not None: on_poll(s)
        if self._motors_desired_on and (vacuum or brush): self._check_rearm_clean_motors(s, vacuum, brush, at_wp_start=False)
        return s.get("amcl") or s.get("odom")

    def _poll_nav_step(self, tracker, allow_eco: bool, vacuum: bool, brush: bool, goal_xy, last_xy, last_ts: float, chain_wps: list = None, early_clean_ok: bool = False, goal_yaw: float = None, on_poll=None):
        if self.cancel_ev.is_set(): return "cancelled", last_xy, last_ts
        live = self.mgr.get_live_state(force=True)
        s = live["status"]
        if not s.get("engaged") or s.get("wheel_drops"): return "fault", last_xy, last_ts
        pose = self._poll_pre_track(s, vacuum, brush, on_poll)
        last_xy, last_ts = self._update_progress_xy(pose, last_xy, last_ts)
        self._track_nav_pose(tracker, s, pose, allow_eco, vacuum, brush, goal_xy, chain_wps=chain_wps)
        update_stationary_pause_eco(self, s, pose, tracker, allow_eco, vacuum, brush, goal_xy)
        return ("done:4" if self._early_clean_done(tracker, pose, goal_xy, early_clean_ok, goal_yaw) else self._poll_done_reason(live, s, pose, allow_eco, vacuum, brush)), last_xy, last_ts

    @staticmethod
    def _done_nav_state(nav_state):
        st = str(nav_state)
        return st if (st.startswith("done:") or st == "cancelled") else None

    def _extend_deadline(self, now_loop: float, deadline: float, hard_deadline: float, goal_xy, last_ts: float):
        if goal_xy is not None and deadline < hard_deadline and (now_loop - last_ts) < 15.0:
            return min(hard_deadline, now_loop + 15.0)
        if hasattr(self.mgr, "cancel_nav"): self.mgr.cancel_nav()
        return None

    def _wait_nav_done(self, timeout_s: float = 65.0, tracker=None, allow_eco: bool = False, vacuum: bool = True, brush: bool = True, goal_xy: tuple = None, max_progress_ext_s: float = 180.0, chain_wps: list = None, early_clean_ok: bool = False, goal_yaw: float = None, on_poll=None) -> str:
        start_ts = time.monotonic()
        deadline, hard_deadline = start_ts + timeout_s, start_ts + timeout_s + max(0.0, float(max_progress_ext_s))
        last_xy, last_ts, wait_fn = None, start_ts, getattr(self.mgr, "wait_nav_state", None)
        while True:
            now_loop = time.monotonic()
            if now_loop >= deadline:
                deadline = self._extend_deadline(now_loop, deadline, hard_deadline, goal_xy, last_ts)
                if deadline is None: return "timeout"
            done, last_xy, last_ts = self._poll_nav_step(tracker, allow_eco, vacuum, brush, goal_xy, last_xy, last_ts, chain_wps=chain_wps, early_clean_ok=early_clean_ok, goal_yaw=goal_yaw, on_poll=on_poll)
            if done is not None: return done
            wait_fn(0.25) if wait_fn is not None else time.sleep(0.25)

    def _ensure_engaged(self, max_tries: int = 3, keep_stack_on_fail: bool = False) -> bool:
        if self.mgr.get_live_state(force=True)["status"].get("engaged"):
            return True
        for attempt in range(1, max_tries + 1):
            if self.cancel_ev.is_set() or self.mgr.latest_status.get("wheel_drops"):
                return False
            self._set_msg(f"Starting Nav2 & engaging robot (attempt {attempt}/{max_tries})...")
            r = self.mgr.engage(keep_stack_on_fail=keep_stack_on_fail)
            if r.get("success") and self.mgr.get_live_state(force=True)["status"].get("engaged"):
                return True
            if self.cancel_ev.wait(timeout=2.0):
                return False
        return bool(self.mgr.get_live_state(force=True)["status"].get("engaged"))

    def _post_disconnect_safe(self, context: str, pre_xy, live_st: dict, vacuum: bool, brush: bool) -> bool:
        if int(live_st.get("ext_pwr") or 0) == 1 or bool(live_st.get("wheel_drops")):
            self.mgr.get_logger().warning("[RECOVER_DISCONNECT] Robot is back on dock / wheel drop after disconnect — aborting mission cleanly")
            self._set_clean_motors(False, vacuum, brush, reason=f"abort {context} on dock", force=True)
            self.mgr.disengage()
            return False
        new_amcl = live_st.get("amcl")
        if pre_xy is not None and isinstance(new_amcl, (list, tuple)) and len(new_amcl) >= 2:
            jump_m = math.hypot(float(new_amcl[0]) - pre_xy[0], float(new_amcl[1]) - pre_xy[1])
            if jump_m > 1.0:
                self.mgr.get_logger().warning(f"[RECOVER_DISCONNECT] Robot pose jumped {jump_m:.2f}m after disconnect — aborting mission cleanly")
                self._set_clean_motors(False, vacuum, brush, reason=f"abort {context} moved", force=True)
                self.mgr.disengage()
                return False
        return True

    def _restore_after_disconnect(self, context: str, rearm_clean: bool, vacuum: bool, brush: bool, profile: str):
        for path, body, tout in ((("/internal/profile", {"profile": profile}, 5.0),) if profile else ()) + (("/internal/relocalize", {"force_global": False}, 10.0),):
            try:
                self.mgr.call_driver("POST", path, body, timeout=tout)
            except Exception:
                pass
        if rearm_clean:
            self._set_clean_motors(True, vacuum, brush, reason=f"resume {context}", force=True)

    def _amcl_xy(self):
        p = self.mgr.latest_status.get("amcl") or self.mgr.last_amcl
        return (float(p[0]), float(p[1])) if isinstance(p, (list, tuple)) and len(p) >= 2 else None

    def _recover_disconnect(self, context: str, rearm_clean: bool = False, vacuum: bool = True, brush: bool = True, profile: str = None) -> bool:
        """Re-engage and restore motion profile / cleaning motors after a transient TCP disconnect."""
        if self.cancel_ev.is_set() or self.mgr.latest_status.get("wheel_drops"): return False
        pre_xy = self._amcl_xy()
        self.mgr.get_logger().warning(f"[RECOVER_DISCONNECT] Transient bridge disconnect during {context} — re-engaging...")
        if self.cancel_ev.wait(timeout=1.0) or not self._ensure_engaged(max_tries=5, keep_stack_on_fail=True): return False
        if not self._post_disconnect_safe(context, pre_xy, self.mgr.get_live_state(force=True)["status"], vacuum, brush): return False
        self._restore_after_disconnect(context, rearm_clean, vacuum, brush, profile)
        return True

    def _brush_wanted(self, brush: bool) -> bool:
        bg = getattr(self, "_brush_guard", None)
        return bool(brush) and (bg.brush_allowed(brush) if bg is not None else True)

    def _brush_step_snagged(self, s: dict, pose, allow_eco: bool, vacuum: bool, brush: bool) -> bool:
        bg = getattr(self, "_brush_guard", None)
        if not (allow_eco and brush and bg is not None):
            return False
        bg.sync_zone(self, pose, brush)
        return bg.check_entanglement(self, s, pose, vacuum, brush)

    def _brush_need_on(self, cur: dict, brush: bool, force: bool) -> bool:
        return self._brush_wanted(brush) and (force or int(cur.get("brush_rpm") or 0) < 100)

    def _ensure_brush_motor(self, cur: dict, brush: bool, force: bool, is_rearm: bool = False):
        bg = getattr(self, "_brush_guard", None)
        if bg is not None and brush: bg.sync_zone(self, cur.get("amcl") or cur.get("odom"), brush)
        if self._brush_need_on(cur, brush, force):
            self.mgr.call_driver("POST", "/internal/brush_on", timeout=8.0)
            if bg is not None and not is_rearm: bg.note_brush_on()

    def _ensure_clean_motors(self, vacuum: bool, brush: bool, force: bool = False, is_rearm: bool = False):
        cur = self.mgr.get_live_state()["status"]
        if vacuum and (force or int(cur.get("vac_rpm", 0) or 0) < 300):
            self.mgr.call_driver("POST", "/internal/vacuum_on", timeout=8.0)
        self._ensure_brush_motor(cur, brush, force, is_rearm=is_rearm)

    def _motors_reading_low(self, cur: dict, vacuum: bool, brush: bool) -> bool:
        return (vacuum and int(cur.get("vac_rpm") or 0) < 300) or (self._brush_wanted(brush) and int(cur.get("brush_rpm") or 0) < 100)

    def _rearm_due(self, at_wp_start: bool, now_r: float) -> bool:
        return at_wp_start or (self._motor_zero_since > 0.0 and (now_r - self._motor_zero_since) >= 4.0)

    def _rearm_needed(self, cur: dict, vacuum: bool, brush: bool) -> bool:
        return bool(self._motors_desired_on and (vacuum or brush) and self._motors_reading_low(cur, vacuum, brush))

    def _check_rearm_clean_motors(self, cur: dict, vacuum: bool, brush: bool, at_wp_start: bool = False):
        """Ensure vacuum/brush stay running whenever desired ON (recover after WATCHDOG or transient stops)."""
        if not self._rearm_needed(cur, vacuum, brush):
            self._motor_zero_since = 0.0
            return
        now_r = time.monotonic()
        if (now_r - self._motors_last_change_ts) < 4.0: return
        if self._rearm_due(at_wp_start, now_r):
            self._ensure_clean_motors(vacuum, brush, force=True, is_rearm=True)
            self._motor_zero_since = now_r
            why = "at waypoint start" if at_wp_start else "while desired ON"
            self.mgr.get_logger().warning(f"[CLEAN_ECO] Re-arming motors ({why}: vac={cur.get('vac_rpm')} brush={cur.get('brush_rpm')})")
        elif self._motor_zero_since <= 0.0:
            self._motor_zero_since = now_r

    def _motors_turn_on(self, vacuum: bool, brush: bool, reason: str, force: bool, now: float):
        was_on = self._motors_desired_on
        self._ensure_clean_motors(vacuum, brush, force=(force or not was_on))
        reset_stationary_pause_state(self)
        if was_on:
            return
        if self._eco_off_since is not None:
            self._eco_off_s += max(0.0, now - self._eco_off_since)
            self._eco_off_since = None
        self._motors_desired_on, self._motors_last_change_ts = True, now
        self._reset_cleaned_streak()
        self.mgr.get_logger().info(f"[CLEAN_ECO] Motors ON ({reason})")

    def _update_eco_timer_off(self, now: float, count_eco: bool):
        if count_eco:
            self._eco_off_since = now if self._eco_off_since is None else self._eco_off_since
        elif self._eco_off_since is not None:
            self._eco_off_s += max(0.0, now - self._eco_off_since)
            self._eco_off_since = None

    def _send_motors_off_cmds(self):
        try:
            if self.mgr.is_running():
                self.mgr.call_driver("POST", "/internal/vacuum_off", timeout=6.0)
                self.mgr.call_driver("POST", "/internal/brush_off", timeout=6.0)
        except Exception:
            pass

    def _motors_turn_off(self, reason: str, force: bool, now: float, count_eco: bool = True):
        if not force and (not self._motors_desired_on or (0.0 < self._motors_last_change_ts and (now - self._motors_last_change_ts) < 15.0)):
            return
        was_on = self._motors_desired_on
        self._send_motors_off_cmds()
        if not (was_on or force):
            return
        self._update_eco_timer_off(now, count_eco)
        self._motors_desired_on, self._motors_last_change_ts = False, now
        self._reset_cleaned_streak()
        if was_on:
            self.mgr.get_logger().info(f"[CLEAN_ECO] Motors OFF ({reason})")

    def _set_clean_motors(self, want_on: bool, vacuum: bool, brush: bool, reason: str = "", force: bool = False, count_eco: bool = True):
        if not vacuum and not brush:
            return
        self._motor_zero_since = 0.0
        now = time.monotonic()
        if want_on:
            self._motors_turn_on(vacuum, brush, reason, force, now)
        else:
            self._motors_turn_off(reason, force, now, count_eco=count_eco)

    @staticmethod
    def _fuel_is_valid(cur: dict, raw_fuel: float) -> bool:
        return bool(cur["fuel_valid"]) if "fuel_valid" in cur else (raw_fuel > 0.0 or float(cur.get("fuel_pct") or 0.0) > 0.0)

    def _needs_recharge(self, cur: dict, leg_start_ts: float) -> tuple:
        raw_fuel = float(cur.get("raw_fuel_pct") or 0.0)
        if not self._fuel_is_valid(cur, raw_fuel):
            return (False, "")
        fuel = float(cur["fuel_pct"]) if cur.get("fuel_pct") is not None else calibrate_battery_pct(raw_fuel)
        amcl = cur.get("amcl") or [0.0, 0.0, 0.0]
        est_m = 1.35 * math.hypot(float(amcl[0]), float(amcl[1]))
        ret_pct = min(12.0, max(3.0, 3.0 + 0.25 * est_m))
        thr = 20.0 + ret_pct
        return (True, f"fuel={fuel:.0f}%{f' (raw {raw_fuel:.0f}%)' if raw_fuel > 0.0 else ''} <= {thr:.0f}% (20%+{ret_pct:.0f}% return est for ~{est_m:.0f}m)") if fuel <= thr else (False, "")

    @staticmethod
    def _recharge_ready(chg_s: str, charger_ma: Optional[float], fuel: float, target_pct: float, elapsed_s: float = 0.0) -> bool:
        """Return True when dock charging is ready to resume (Charger_mAH reports instantaneous mA)."""
        if not math.isfinite(fuel):
            return False
        state = _norm_state(chg_s)
        ma = _parse_nonneg_float(charger_ma)
        if state != "off" and ma is not None and ma > 300.0:
            return False
        if elapsed_s < _recharge_min_wait_s(state, ma):
            return False
        req = _recharge_min_done(target_pct) if state == "off" else target_pct
        return fuel >= req

    def _poll_recharge_done(self, target_pct: float, elapsed_s: float) -> bool:
        _ha_press_button("button.neato_vacuum_update_status")
        if any(self.cancel_ev.wait(timeout=1.0) for _ in range(3)):
            return False
        raw_fuel = _parse_nonneg_float(_ha_get_state("sensor.neato_vacuum_fuel_percent"))
        if raw_fuel is None or raw_fuel <= 0.0 or raw_fuel > 100.0:
            return False
        charger_ma = _parse_nonneg_float(_ha_get_state("sensor.neato_vacuum_charger_mah"))
        fuel = calibrate_battery_pct(raw_fuel)
        chg_s = _norm_state(_ha_get_state("binary_sensor.neato_vacuum_charging_active"))
        chg_txt = f"{charger_ma:.0f}mA" if charger_ma is not None else (chg_s or "unknown")
        self._set_msg(f"Recharging on dock ({fuel:.0f}% / {target_pct:.0f}%, raw {raw_fuel:.0f}%, {chg_txt})...")
        return self._recharge_ready(chg_s, charger_ma, fuel, target_pct, elapsed_s)

    def _wait_until_recharged(self, target_pct: float, max_wait_s: float) -> bool:
        start_wait, last_poll_ts = time.monotonic(), 0.0
        while not self.cancel_ev.is_set() and (time.monotonic() - start_wait) < max_wait_s:
            now_m = time.monotonic()
            if (now_m - last_poll_ts) >= 60.0 or last_poll_ts <= 0.0:
                last_poll_ts = now_m
                if self._poll_recharge_done(target_pct, now_m - start_wait):
                    return True
            if self.cancel_ev.wait(timeout=1.0):
                return False
        return False

    def _prep_dock_for_recharge(self, reason: str, target_pct: float) -> bool:
        try:
            if self.mgr.is_running():
                for path, body in (("/internal/vacuum_off", None), ("/internal/brush_off", None), ("/internal/profile", {"profile": "transit"})):
                    self.mgr.call_driver("POST", path, body, timeout=6.0)
        except Exception:
            pass
        self._set_msg(f"Recharging ({reason}) — returning to dock...")
        dr = self.mgr.dock_with_reconnect(context="recharge dock", cancel_ev=self.cancel_ev)
        if not dr.get("success"):
            self.mgr.get_logger().error(f"Recharge dock failed: {dr.get('message')}")
            return False
        self.mgr.disengage()
        with self.lock:
            self.state, self.message = "recharging", f"Recharging on dock (resuming at {target_pct:.0f}%)..."
        self.mgr.mqtt_bridge.publish_state() if self.mgr.mqtt_bridge else None
        return True

    def _recharge_and_resume(self, reason: str, target_pct: float = 80.0, max_wait_s: float = 9000.0) -> bool:
        """Dock, fast-charge in standby until target_pct (or complete), then undock to resume mission."""
        self.mgr.get_logger().warning(f"Starting automatic Recharge & Resume ({reason})")
        if not self._prep_dock_for_recharge(reason, target_pct) or not self._wait_until_recharged(target_pct, max_wait_s):
            return False
        with self.lock:
            self.state, self.message = "running", "Recharged — undocking to resume clean..."
        if not self._ensure_engaged(max_tries=3):
            return False
        if self.mgr.get_live_state(force=True)["status"].get("ext_pwr", 0) == 1:
            ur = self.mgr.call_driver("POST", "/internal/undock", timeout=35.0)
            if not ur.get("success"):
                self.mgr.get_logger().error(f"Resume undock failed: {ur.get('message')}")
                return False
        self._last_good_fuel_pct, self._low_batt_streak = 0.0, 0
        return True

    @staticmethod
    def _fuel_reading(cur: dict) -> tuple:
        raw_fuel = float(cur.get("raw_fuel_pct") or 0.0)
        fuel_valid = bool(cur.get("fuel_valid")) if "fuel_valid" in cur else (raw_fuel > 0.0 or float(cur.get("fuel_pct") or 0.0) > 0.0)
        fuel = float(cur.get("fuel_pct")) if cur.get("fuel_pct") is not None else calibrate_battery_pct(raw_fuel)
        return fuel_valid, fuel

    def _is_battery_drop_glitch(self, cur: dict, need: bool) -> bool:
        fuel_valid, fuel = self._fuel_reading(cur)
        if not need:
            if fuel_valid and fuel > 0.0:
                self._last_good_fuel_pct = fuel
                self._low_batt_streak = 0
            return False
        streak = int(getattr(self, "_low_batt_streak", 0)) + 1
        self._low_batt_streak = streak
        last_good = float(getattr(self, "_last_good_fuel_pct", 0.0))
        if last_good > 0.0 and (last_good - fuel) > 15.0 and streak < 3:
            self.mgr.get_logger().warning(f"Ignoring sudden battery drop glitch ({last_good:.1f}% -> {fuel:.1f}%, streak={streak}/3)")
            return True
        return False

    def _check_recharge_needed(self, cur: dict, leg_start_ts: float) -> tuple:
        need, reason = self._needs_recharge(cur, leg_start_ts)
        if not need:
            self._is_battery_drop_glitch(cur, False)
            return False, ""
        if self._is_battery_drop_glitch(cur, True):
            return False, ""
        return True, reason

    def _close_seg_for_recharge(self, seg_kind, room_metrics: list):
        if seg_kind is not None and self.mgr.is_running():
            sr = self.mgr.call_driver("POST", "/internal/diagnostics/segment_end", {}, timeout=5.0)
            if sr.get("motion"):
                room_metrics.append(sr["motion"])

    def _rearm_after_recharge(self, seg_kind: str, seg_label: str):
        self.mgr.call_driver("POST", "/internal/profile", {"profile": "transit"}, timeout=5.0)
        self._motors_desired_on, self._eco_off_since = False, None
        if seg_kind is not None:
            self.mgr.call_driver("POST", "/internal/diagnostics/segment_start", {"kind": seg_kind, "label": seg_label or ""}, timeout=4.0)

    def _maybe_recharge(self, cur: dict, leg_start_ts: float, dock_after: bool, room_metrics: list, vacuum: bool, brush: bool, seg_kind: str = None, seg_label: str = None, remap_mode: bool = False) -> tuple:
        """If recharge is needed and dock_after is enabled, cleanly close segment, recharge, and resume."""
        need, reason = self._check_recharge_needed(cur, leg_start_ts) if dock_after else (False, "")
        if not need: return ("ok", leg_start_ts, False)
        if remap_mode:
            self.mgr.get_logger().warning(f"Low battery during quiet remap ({reason}); docking & saving partial 2cm map instead of killing SLAM")
            return ("remap_stop_save", reason, False)
        self._close_seg_for_recharge(seg_kind, room_metrics)
        ok = self._recharge_and_resume(reason)
        if self.cancel_ev.is_set(): return ("cancelled", leg_start_ts, False)
        if not ok: return ("error", reason, False)
        self._rearm_after_recharge(seg_kind, seg_label)
        return ("ok", time.monotonic(), True)

    def _transit_timeout_for(self, tx: float, ty: float, floor_s: float = 120.0) -> float:
        try:
            cp = (self.mgr.get_live_state().get("status") or {}).get("amcl") or (self.mgr.get_live_state().get("status") or {}).get("odom") or [0.0, 0.0]
            dist = math.hypot(float(tx) - float(cp[0]), float(ty) - float(cp[1]))
        except Exception:
            dist = 0.0
        return max(float(floor_s), min(420.0, dist * 20.0 + 90.0))

    def _try_resume_goal(self, tx: float, ty: float, tyaw: float, zname: str, tracker, attempt: int) -> str:
        if self.cancel_ev.is_set():
            return "cancelled"
        self.mgr.send_nav_goal(tx, ty, tyaw, has_yaw=False, line_start=None)
        st = self._wait_nav_done(timeout_s=self._transit_timeout_for(tx, ty, floor_s=120.0), tracker=tracker, allow_eco=False)
        return "cancelled" if (st == "cancelled" or self.cancel_ev.is_set()) else ("ok" if st == "done:4" else ("retry" if (attempt == 0 and (st != "fault" or self._recover_disconnect(f"resuming {zname}", profile="transit"))) else "fault"))

    def _resume_to_waypoint(self, tx: float, ty: float, tyaw: float, zname: str, tracker, vacuum: bool, brush: bool, restore_profile: str = "clean") -> str:
        """Transit in motors-off transit profile back to the paused zone waypoint after recharging."""
        self.mgr.call_driver("POST", "/internal/profile", {"profile": "transit"}, timeout=5.0)
        self._set_clean_motors(False, vacuum, brush, reason=f"resume transit to {zname}", force=True, count_eco=False)
        self._set_msg(f"Resuming — transiting back to {zname}...")
        res = "fault"
        for attempt in range(2):
            res = self._try_resume_goal(tx, ty, tyaw, zname, tracker, attempt)
            if res != "retry":
                break
        if res != "ok":
            return "cancelled" if res == "cancelled" else "fault"
        if self.mgr.is_running():
            self.mgr.call_driver("POST", "/internal/profile", {"profile": restore_profile}, timeout=5.0)
        return "ok"

    def _clear_ephemeral_live_env(self):
        """Clear any ephemeral live map state so runs never inherit prior-run overlays."""
        try:
            self.mgr.call_driver("POST", "/internal/live_env/reset", {}, timeout=5.0) if self.mgr.is_running() else None
        except Exception:
            pass
        for p in (LIVE_ENV_DELTA, LIVE_ENV_PGM, LIVE_ENV_YAML):
            try:
                os.remove(p) if os.path.exists(p) else None
            except Exception:
                pass

    def _driver_drift_aborted(self, st: str) -> bool:
        if st in ("done:4", "cancelled", "fault", "brush_snag"):
            return False
        err = str((self.mgr.get_live_state()["status"] or {}).get("last_error") or "").lower()
        return "localization drift unrecoverable" in err
