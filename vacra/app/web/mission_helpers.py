# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Mission runner helpers: motor/eco control, battery recharge, disconnect recovery, and nav polling."""

import math
import os
import time
from typing import Optional

from web.paths import active_paths as _active_paths
from web.config import _ha_entity_for, _ha_get_state, _ha_press_button, calibrate_battery_pct, status_hazard_active
from web.mission_eco import ensure_clean_motors_ok, reset_stationary_pause_state, rpc_call_ok, stripe_goal_already_covered, update_eco_motors, update_stationary_pause_eco
from web.mission_helpers_ops import (
    close_eco_off_timer, calibrate_recharge_fuel, engage_deadline_ts, engage_loop_active, engage_step_outcome, fuel_valid_flag, is_cleaning_active_status,
    log_motors_off_if_was_on, maybe_append_seg_motion, maybe_call_on_poll,
    maybe_cancel_nav, maybe_note_brush_on, maybe_publish_mqtt, maybe_sync_brush_zone,
    motors_low_flag, poll_recharge_reading, recharge_chg_txt, recharge_dock_blocked_msg, record_good_fuel,
    restore_profile_if_running, safe_call_driver, safe_remove_path, send_stop_paths,
    should_track_eco, step_wait_nav_deadline, transit_dist_or_zero, undock_if_on_dock, wait_nav_pause,
)
from web.mission_ops_helpers import battery_glitch_hit, engage_blocked, estimate_dock_return_dist_m, fuel_display_tag, pose3_valid, recharge_ready_eval, status_pose
from web.mission_phase_helpers import disconnect_abort_reason, live_engaged_fresh, live_nav_fault, resume_goal_outcome, should_skip_motor_off, valid_fuel_percent


def _norm_state(val) -> str:
    return ("" if val is None else str(val)).strip().lower()


def _parse_nonneg_float(raw_val) -> Optional[float]:
    try:
        val = float(raw_val)
    except (TypeError, ValueError):
        return None
    return val if (math.isfinite(val) and val >= 0.0) else None


def _recharge_min_done(target_pct: float) -> float:
    return max(70.0, target_pct - 5.0) if target_pct >= 75.0 else target_pct


def _recharge_min_wait_s(state: str, ma: Optional[float]) -> float:
    if state == "off":
        return 120.0
    if state != "on":
        return 600.0
    return 0.0 if ma is not None else 1800.0


class MissionHelpersMixin:
    """Reusable operational helpers mixed into CleanMissionRunner."""

    def _record_tracker_from_status(self, tracker, s: dict, cleaning_now: bool):
        pose = status_pose(s)
        if tracker is not None and pose3_valid(pose):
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
        self._cleaned_streak_ts, self._cleaned_streak_xy = 0.0, None

    def _update_eco_motors(self, tracker, px: float, py: float, pth: float, goal_xy, vacuum: bool, brush: bool, chain_wps: list = None):
        update_eco_motors(self, tracker, px, py, pth, goal_xy, vacuum, brush, chain_wps=chain_wps)

    @staticmethod
    def _is_cleaning_active(s: dict, allow_eco: bool, vacuum: bool, brush: bool) -> bool:
        return is_cleaning_active_status(s, allow_eco, vacuum, brush)

    def _track_nav_pose(self, tracker, s: dict, pose, allow_eco: bool, vacuum: bool, brush: bool, goal_xy, chain_wps: list = None):
        if tracker is None or not pose3_valid(pose):
            return
        self._record_tracker_from_status(tracker, s, self._is_cleaning_active(s, allow_eco, vacuum, brush))
        if should_track_eco(allow_eco, vacuum, brush):
            self._update_eco_motors(tracker, float(pose[0]), float(pose[1]), float(pose[2]), goal_xy, vacuum, brush, chain_wps=chain_wps)

    def _early_clean_done(self, tracker, pose, goal_xy, early_clean_ok: bool, goal_yaw, is_corner: bool = False) -> bool:
        if not (early_clean_ok and stripe_goal_already_covered(tracker, pose, goal_xy, goal_yaw=goal_yaw, is_corner=is_corner)):
            return False
        self.mgr.get_logger().info(f"[STRIPE_EARLY_DONE] Goal ({goal_xy[0]:.2f},{goal_xy[1]:.2f}) already covered/crossed -> advancing")
        maybe_cancel_nav(self.mgr)
        return True

    def _is_paused(self) -> bool:
        pe = getattr(self, "pause_ev", None)
        return pe is not None and pe.is_set()

    def _poll_done_reason(self, live: dict, s: dict, pose, allow_eco: bool, vacuum: bool, brush: bool):
        if self._brush_step_snagged(s, pose, allow_eco, vacuum, brush):
            return "brush_snag"
        st = self._done_nav_state(live["nav_state"])
        return "paused" if (st == "cancelled" and self._is_paused()) else st

    def _poll_pre_track(self, s: dict, vacuum: bool, brush: bool, on_poll):
        maybe_call_on_poll(on_poll, s)
        if self._motors_desired_on and (vacuum or brush):
            self._check_rearm_clean_motors(s, vacuum, brush, at_wp_start=False)
        return s.get("amcl") or s.get("odom")

    def _stop_flag_status(self):
        if self.cancel_ev.is_set():
            return "cancelled"
        return "paused" if self._is_paused() else None

    def _poll_nav_step(self, tracker, allow_eco: bool, vacuum: bool, brush: bool, goal_xy, last_xy, last_ts: float, chain_wps: list = None, early_clean_ok: bool = False, goal_yaw: float = None, on_poll=None, is_corner: bool = False):
        flag = self._stop_flag_status()
        if flag is not None:
            return flag, last_xy, last_ts
        live = self.mgr.get_live_state(force=True)
        s = live["status"]
        if live_nav_fault(live):
            return "fault", last_xy, last_ts
        pose = self._poll_pre_track(s, vacuum, brush, on_poll)
        last_xy, last_ts = self._update_progress_xy(pose, last_xy, last_ts)
        self._track_nav_pose(tracker, s, pose, allow_eco, vacuum, brush, goal_xy, chain_wps=chain_wps)
        update_stationary_pause_eco(self, s, pose, tracker, allow_eco, vacuum, brush, goal_xy)
        done = "done:4" if self._early_clean_done(tracker, pose, goal_xy, early_clean_ok, goal_yaw, is_corner=is_corner) else self._poll_done_reason(live, s, pose, allow_eco, vacuum, brush)
        return done, last_xy, last_ts

    @staticmethod
    def _done_nav_state(nav_state):
        st = str(nav_state)
        return st if (st.startswith("done:") or st == "cancelled") else None

    def _extend_deadline(self, now_loop: float, deadline: float, hard_deadline: float, goal_xy, last_ts: float):
        if goal_xy is not None and deadline < hard_deadline and (now_loop - last_ts) < 15.0:
            return min(hard_deadline, now_loop + 15.0)
        maybe_cancel_nav(self.mgr)
        return None

    def _wait_nav_iter(self, deadline, hard_deadline, goal_xy, last_xy, last_ts, kw: dict, wait_fn):
        deadline = step_wait_nav_deadline(time.monotonic(), deadline, hard_deadline, goal_xy, last_ts, self._extend_deadline)
        if deadline is None:
            return "timeout", None, last_xy, last_ts
        done, last_xy, last_ts = self._poll_nav_step(goal_xy=goal_xy, last_xy=last_xy, last_ts=last_ts, **kw)
        if done is None:
            wait_nav_pause(wait_fn, time)
        return done, deadline, last_xy, last_ts

    def _wait_nav_done(self, timeout_s: float = 65.0, tracker=None, allow_eco: bool = False, vacuum: bool = True, brush: bool = True, goal_xy: tuple = None, max_progress_ext_s: float = 180.0, chain_wps: list = None, early_clean_ok: bool = False, goal_yaw: float = None, on_poll=None, is_corner: bool = False) -> str:
        start_ts = time.monotonic()
        deadline, hard_deadline = start_ts + timeout_s, start_ts + timeout_s + max(0.0, float(max_progress_ext_s))
        last_xy, last_ts, wait_fn, done = None, start_ts, getattr(self.mgr, "wait_nav_state", None), None
        kw = {"tracker": tracker, "allow_eco": allow_eco, "vacuum": vacuum, "brush": brush, "chain_wps": chain_wps, "early_clean_ok": early_clean_ok, "goal_yaw": goal_yaw, "on_poll": on_poll, "is_corner": is_corner}
        while done is None:
            done, deadline, last_xy, last_ts = self._wait_nav_iter(deadline, hard_deadline, goal_xy, last_xy, last_ts, kw, wait_fn)
        return done

    def _try_engage_once(self, attempt: int, max_tries: int, keep_stack_on_fail: bool) -> bool:
        self._set_msg(f"Starting Nav2 & engaging robot (attempt {attempt}/{max_tries})...")
        r = self.mgr.engage(keep_stack_on_fail=keep_stack_on_fail, allow_remap=True)
        return bool(r.get("success") and live_engaged_fresh(self.mgr))

    def _ensure_engaged(self, max_tries: int = 3, keep_stack_on_fail: bool = False, max_wait_s: float = 0.0, retry_wait_s: float = 2.0) -> bool:
        if live_engaged_fresh(self.mgr): return True
        deadline, attempt, res = engage_deadline_ts(time.monotonic(), max_wait_s), 1, None
        while engage_loop_active(attempt, max_tries, res, deadline, time.monotonic()):
            res, attempt = engage_step_outcome(self, attempt, max_tries, keep_stack_on_fail, engage_blocked, retry_wait_s), attempt + 1
        return live_engaged_fresh(self.mgr) if res is None else res

    def _post_disconnect_safe(self, context: str, pre_xy, live_st: dict, vacuum: bool, brush: bool, stale: bool = False) -> bool:
        reason = disconnect_abort_reason(pre_xy, live_st, stale=stale)
        if reason is None:
            return True
        self.mgr.get_logger().warning(reason[0])
        self._set_clean_motors(False, vacuum, brush, reason=f"abort {context} {reason[1]}", force=True)
        self.mgr.disengage()
        return False

    def _restore_after_disconnect(self, context: str, rearm_clean: bool, vacuum: bool, brush: bool, profile: str):
        steps = ((("/internal/profile", {"profile": profile}, 5.0),) if profile else ()) + (("/internal/relocalize", {"force_global": False}, 10.0),)
        for path, body, tout in steps:
            safe_call_driver(self.mgr, path, body, timeout=tout)
        if rearm_clean:
            self._set_clean_motors(True, vacuum, brush, reason=f"resume {context}", force=True)

    def _amcl_xy(self):
        p = self.mgr.latest_status.get("amcl") or self.mgr.last_amcl
        return (float(p[0]), float(p[1])) if isinstance(p, (list, tuple)) and len(p) >= 2 else None

    def _disconnect_blocked(self) -> bool:
        return self.cancel_ev.is_set() or bool(getattr(self, "pause_ev", None) and self.pause_ev.is_set()) or status_hazard_active(self.mgr.latest_status)

    def _recover_disconnect(self, context: str, rearm_clean: bool = False, vacuum: bool = True, brush: bool = True, profile: str = None) -> bool:
        """Re-engage and restore motion profile / cleaning motors after a transient TCP disconnect."""
        if self._disconnect_blocked():
            return False
        pre_xy = self._amcl_xy()
        self.mgr.get_logger().warning(f"[RECOVER_DISCONNECT] Transient bridge disconnect during {context} — re-engaging...")
        if self.cancel_ev.wait(timeout=1.0) or not self._ensure_engaged(max_tries=10, keep_stack_on_fail=True, max_wait_s=75.0, retry_wait_s=3.0):
            return False
        live = self.mgr.get_live_state(force=True)
        if not self._post_disconnect_safe(context, pre_xy, live.get("status"), vacuum, brush, stale=bool(live.get("stale"))):
            return False
        self._restore_after_disconnect(context, rearm_clean, vacuum, brush, profile)
        return True

    def _brush_wanted(self, brush: bool) -> bool:
        bg = getattr(self, "_brush_guard", None)
        return bool(brush) and (bg.brush_allowed(brush) if bg is not None else True)

    def _brush_step_snagged(self, s: dict, pose, allow_eco: bool, vacuum: bool, brush: bool) -> bool:
        bg = getattr(self, "_brush_guard", None)
        if not (allow_eco and brush and bg is not None):
            return False
        bg.sync_zone(self, pose, brush, status=s)
        return bg.check_entanglement(self, s, pose, vacuum, brush)

    def _brush_need_on(self, cur: dict, brush: bool, force: bool) -> bool:
        return self._brush_wanted(brush) and (force or int(cur.get("brush_rpm") or 0) < 100)

    def _ensure_brush_motor(self, cur: dict, brush: bool, force: bool, is_rearm: bool = False) -> bool:
        bg = getattr(self, "_brush_guard", None)
        maybe_sync_brush_zone(bg, brush, status_pose, cur, self)
        if not self._brush_need_on(cur, brush, force): return True
        ok = rpc_call_ok(self.mgr.call_driver("POST", "/internal/brush_on", timeout=8.0))
        if ok: maybe_note_brush_on(bg, is_rearm)
        return ok
    def _ensure_clean_motors(self, vacuum: bool, brush: bool, force: bool = False, is_rearm: bool = False) -> bool:
        return ensure_clean_motors_ok(self, vacuum, brush, force=force, is_rearm=is_rearm)

    def _motors_reading_low(self, cur: dict, vacuum: bool, brush: bool) -> bool:
        return motors_low_flag(cur, vacuum, brush, self._brush_wanted)

    def _rearm_due(self, at_wp_start: bool, now_r: float) -> bool:
        return at_wp_start or (self._motor_zero_since > 0.0 and (now_r - self._motor_zero_since) >= 4.0)

    def _rearm_allowed(self, cur: dict) -> bool:
        return not (self._disconnect_blocked() or status_hazard_active(cur))
    def _rearm_needed(self, cur: dict, vacuum: bool, brush: bool) -> bool:
        return bool(self._motors_desired_on and (vacuum or brush) and self._rearm_allowed(cur) and self._motors_reading_low(cur, vacuum, brush))

    def _do_rearm_motors(self, cur: dict, vacuum: bool, brush: bool, at_wp_start: bool, now_r: float) -> None:
        self._ensure_clean_motors(vacuum, brush, force=True, is_rearm=True)
        self._motor_zero_since = now_r
        why = "at waypoint start" if at_wp_start else "while desired ON"
        self.mgr.get_logger().warning(f"[CLEAN_ECO] Re-arming motors ({why}: vac={cur.get('vac_rpm')} brush={cur.get('brush_rpm')})")

    def _check_rearm_clean_motors(self, cur: dict, vacuum: bool, brush: bool, at_wp_start: bool = False):
        """Ensure vacuum/brush stay running whenever desired ON (recover after WATCHDOG or transient stops)."""
        if not self._rearm_needed(cur, vacuum, brush):
            self._motor_zero_since = 0.0
            return
        now_r = time.monotonic()
        if (now_r - self._motors_last_change_ts) < 4.0:
            return
        if self._rearm_due(at_wp_start, now_r):
            self._do_rearm_motors(cur, vacuum, brush, at_wp_start, now_r)
        elif self._motor_zero_since <= 0.0:
            self._motor_zero_since = now_r

    def _motors_turn_on(self, vacuum: bool, brush: bool, reason: str, force: bool, now: float):
        if self._disconnect_blocked(): return
        was_on = self._motors_desired_on
        if not self._ensure_clean_motors(vacuum, brush, force=(force or not was_on)): return
        reset_stationary_pause_state(self)
        if was_on:
            return
        close_eco_off_timer(self, now)
        self._motors_desired_on, self._motors_last_change_ts = True, now
        self._reset_cleaned_streak()
        self.mgr.get_logger().info(f"[CLEAN_ECO] Motors ON ({reason})")

    @staticmethod
    def _eco_off_since_val(runner, now: float):
        return now if runner._eco_off_since is None else runner._eco_off_since

    def _update_eco_timer_off(self, now: float, count_eco: bool):
        if count_eco:
            self._eco_off_since = self._eco_off_since_val(self, now)
        else:
            close_eco_off_timer(self, now)

    def _send_motors_off_cmds(self):
        send_stop_paths(self.mgr, (("/internal/vacuum_off", None), ("/internal/brush_off", None)))

    def _motors_turn_off(self, reason: str, force: bool, now: float, count_eco: bool = True):
        if should_skip_motor_off(force, self._motors_desired_on, self._motors_last_change_ts, now):
            return
        was_on = self._motors_desired_on
        self._send_motors_off_cmds()
        if not (was_on or force):
            return
        self._update_eco_timer_off(now, count_eco)
        self._motors_desired_on, self._motors_last_change_ts = False, now
        self._reset_cleaned_streak()
        log_motors_off_if_was_on(self, was_on, reason)

    def _set_clean_motors(self, want_on: bool, vacuum: bool, brush: bool, reason: str = "", force: bool = False, count_eco: bool = True):
        if not vacuum and not brush:
            return
        self._motor_zero_since, now = 0.0, time.monotonic()
        if want_on:
            self._motors_turn_on(vacuum, brush, reason, force, now)
        else:
            self._motors_turn_off(reason, force, now, count_eco=count_eco)

    @staticmethod
    def _fuel_is_valid(cur: dict, raw_fuel: float) -> bool:
        return fuel_valid_flag(cur, raw_fuel)

    def _recharge_msg(self, raw_fuel: float, fuel: float, amcl) -> str:
        from web.paths import active_paths
        ap = active_paths()
        est_m = estimate_dock_return_dist_m(amcl, map_pgm=ap["map_pgm"], map_yaml=ap["map_yaml"])
        ret_pct = min(12.0, max(3.0, 3.0 + 0.25 * est_m))
        thr = 20.0 + ret_pct
        return f"fuel={fuel:.0f}%{fuel_display_tag(raw_fuel)} <= {thr:.0f}% (20%+{ret_pct:.0f}% return est for ~{est_m:.0f}m)" if fuel <= thr else ""

    def _fuel_val_for(self, cur: dict, raw_fuel: float) -> float:
        return float(cur["fuel_pct"]) if cur.get("fuel_pct") is not None else calibrate_battery_pct(raw_fuel)

    def _needs_recharge(self, cur: dict, leg_start_ts: float) -> tuple:
        raw_fuel = float(cur.get("raw_fuel_pct") or 0.0)
        if not self._fuel_is_valid(cur, raw_fuel):
            return (False, "")
        msg = self._recharge_msg(raw_fuel, self._fuel_val_for(cur, raw_fuel), cur.get("amcl") or [0.0, 0.0, 0.0])
        return (True, msg) if msg else (False, "")

    @staticmethod
    def _recharge_ready(chg_s: str, charger_ma: Optional[float], fuel: float, target_pct: float, elapsed_s: float = 0.0) -> bool:
        """Return True when dock charging is ready to resume (Charger_mAH reports instantaneous mA)."""
        return recharge_ready_eval(chg_s, charger_ma, fuel, target_pct, elapsed_s, _norm_state, _parse_nonneg_float, _recharge_min_wait_s, _recharge_min_done)

    def _poll_recharge_done(self, target_pct: float, elapsed_s: float) -> bool:
        reading = poll_recharge_reading(
            self, os, _parse_nonneg_float, _norm_state, valid_fuel_percent,
            _ha_entity_for, _ha_get_state, _ha_press_button,
        )
        if reading is None:
            return False
        raw_fuel, charger_ma, chg_s = reading
        fuel = calibrate_recharge_fuel(getattr(self, "mgr", None), raw_fuel, calibrate_battery_pct)
        self._set_msg(f"Recharging on dock ({fuel:.0f}% / {target_pct:.0f}%, raw {raw_fuel:.0f}%, {recharge_chg_txt(charger_ma, chg_s)})...")
        return self._recharge_ready(chg_s, charger_ma, fuel, target_pct, elapsed_s)

    def _recharge_poll_due(self, now_m: float, last_poll_ts: float) -> bool:
        return (now_m - last_poll_ts) >= 60.0 or last_poll_ts <= 0.0

    def _recharge_tick(self, now_m: float, last_poll_ts: float, target_pct: float, start_wait: float) -> tuple:
        if not self._recharge_poll_due(now_m, last_poll_ts):
            return False, last_poll_ts
        return self._poll_recharge_done(target_pct, now_m - start_wait), now_m

    def _wait_recharge_step(self, last_poll_ts: float, target_pct: float, start_wait: float) -> tuple:
        done, last_poll_ts = self._recharge_tick(time.monotonic(), last_poll_ts, target_pct, start_wait)
        return done, (False if done else self.cancel_ev.wait(timeout=1.0)), last_poll_ts

    def _wait_until_recharged(self, target_pct: float, max_wait_s: float) -> bool:
        start_wait, last_poll_ts, done, cancelled = time.monotonic(), 0.0, False, False
        while not (done or cancelled) and (time.monotonic() - start_wait) < max_wait_s:
            done, cancelled, last_poll_ts = self._wait_recharge_step(last_poll_ts, target_pct, start_wait)
        return done

    def _prep_dock_for_recharge(self, reason: str, target_pct: float) -> bool:
        send_stop_paths(self.mgr, (("/internal/vacuum_off", None), ("/internal/brush_off", None), ("/internal/profile", {"profile": "transit"})))
        self._set_msg(f"Recharging ({reason}) — returning to dock...")
        dr = self.mgr.dock_with_reconnect(context="recharge dock", cancel_ev=self.cancel_ev)
        if not dr.get("success"):
            self.mgr.get_logger().error(f"Recharge dock failed: {dr.get('message')}")
            return False
        self.mgr.disengage()
        with self.lock:
            self.state, self.message = "recharging", f"Recharging on dock (resuming at {target_pct:.0f}%)..."
        maybe_publish_mqtt(self.mgr)
        return True

    def _undock_if_on_dock(self) -> bool:
        return undock_if_on_dock(self.mgr)

    def _recharge_and_resume(self, reason: str, target_pct: float = 80.0, max_wait_s: float = 9000.0) -> bool:
        """Dock, fast-charge in standby until target_pct (or complete), then undock to resume mission."""
        self.mgr.get_logger().warning(f"Starting automatic Recharge & Resume ({reason})")
        if not self._prep_dock_for_recharge(reason, target_pct) or not self._wait_until_recharged(target_pct, max_wait_s):
            return False
        with self.lock:
            self.state, self.message = "running", "Recharged — undocking to resume clean..."
        if not self._ensure_engaged(max_tries=3) or not self._undock_if_on_dock():
            return False
        self._last_good_fuel_pct, self._low_batt_streak = 0.0, 0
        return True

    @staticmethod
    def _fuel_reading(cur: dict) -> tuple:
        raw_fuel = float(cur.get("raw_fuel_pct") or 0.0)
        fuel = float(cur["fuel_pct"]) if cur.get("fuel_pct") is not None else calibrate_battery_pct(raw_fuel)
        return fuel_valid_flag(cur, raw_fuel), fuel

    def _is_battery_drop_glitch(self, cur: dict, need: bool) -> bool:
        fuel_valid, fuel = self._fuel_reading(cur)
        if not need:
            record_good_fuel(self, fuel_valid, fuel)
            return False
        streak = int(getattr(self, "_low_batt_streak", 0)) + 1
        self._low_batt_streak = streak
        last_good = float(getattr(self, "_last_good_fuel_pct", 0.0))
        if battery_glitch_hit(last_good, fuel, streak):
            self.mgr.get_logger().warning(f"Ignoring sudden battery drop glitch ({last_good:.1f}% -> {fuel:.1f}%, streak={streak}/3)")
            return True
        return False

    def _check_recharge_needed(self, cur: dict, leg_start_ts: float) -> tuple:
        need, reason = self._needs_recharge(cur, leg_start_ts)
        if not need:
            self._is_battery_drop_glitch(cur, False)
            return False, ""
        return (False, "") if self._is_battery_drop_glitch(cur, True) else (True, reason)

    def _close_seg_for_recharge(self, seg_kind, room_metrics: list):
        if seg_kind is not None and self.mgr.is_running():
            maybe_append_seg_motion(room_metrics, self.mgr.call_driver("POST", "/internal/diagnostics/segment_end", {}, timeout=5.0))

    def _rearm_after_recharge(self, seg_kind: str, seg_label: str):
        self.mgr.call_driver("POST", "/internal/profile", {"profile": "transit"}, timeout=5.0)
        self._motors_desired_on, self._eco_off_since = False, None
        if seg_kind is not None:
            self.mgr.call_driver("POST", "/internal/diagnostics/segment_start", {"kind": seg_kind, "label": seg_label or ""}, timeout=4.0)

    def _remap_low_batt_res(self, reason: str, mgr) -> tuple:
        if (blk_msg := recharge_dock_blocked_msg(mgr)):
            self.mgr.get_logger().error(f"Low battery during quiet remap ({reason}) and dock blocked: {blk_msg}")
            return ("error", f"{reason} ({blk_msg})", False)
        self.mgr.get_logger().warning(f"Low battery during quiet remap ({reason}); docking & saving partial 2cm map instead of killing SLAM")
        return ("remap_stop_save", reason, False)

    def _maybe_recharge(self, cur: dict, leg_start_ts: float, dock_after: bool, room_metrics: list, vacuum: bool, brush: bool, seg_kind: str = None, seg_label: str = None, remap_mode: bool = False) -> tuple:
        """If recharge is needed and dock_after is enabled, cleanly close segment, recharge, and resume."""
        from web.mission_phase_helpers import can_mid_mission_recharge
        mgr = getattr(self, "mgr", None)
        need, reason = self._check_recharge_needed(cur, leg_start_ts) if can_mid_mission_recharge(mgr, dock_after) else (False, "")
        if not need: return ("ok", leg_start_ts, False)
        return self._remap_low_batt_res(reason, mgr) if remap_mode else self._exec_recharge_cycle(leg_start_ts, reason, room_metrics, seg_kind, seg_label)

    def _exec_recharge_cycle(self, leg_start_ts: float, reason: str, room_metrics: list, seg_kind, seg_label) -> tuple:
        if (blk_msg := recharge_dock_blocked_msg(getattr(self, "mgr", None))):
            self.mgr.get_logger().error(f"Low battery ({reason}) and dock blocked: {blk_msg}")
            return ("error", f"{reason} ({blk_msg})", False)
        self._close_seg_for_recharge(seg_kind, room_metrics)
        ok = self._recharge_and_resume(reason)
        if self.cancel_ev.is_set(): return ("cancelled", leg_start_ts, False)
        if not ok: return ("error", reason, False)
        self._rearm_after_recharge(seg_kind, seg_label)
        return ("ok", time.monotonic(), True)

    def _transit_timeout_for(self, tx: float, ty: float, floor_s: float = 120.0) -> float:
        return max(float(floor_s), min(420.0, transit_dist_or_zero(self.mgr, tx, ty, math) * 20.0 + 90.0))

    def _can_retry_resume(self, attempt: int, st: str, zname: str) -> bool:
        return attempt == 0 and (st != "fault" or self._recover_disconnect(f"resuming {zname}", profile="transit"))

    def _try_resume_goal(self, tx: float, ty: float, tyaw: float, zname: str, tracker, attempt: int) -> str:
        if self.cancel_ev.is_set():
            return "cancelled"
        self.mgr.send_nav_goal(tx, ty, tyaw, has_yaw=False, line_start=None)
        st = self._wait_nav_done(timeout_s=self._transit_timeout_for(tx, ty, floor_s=120.0), tracker=tracker, allow_eco=False)
        out = resume_goal_outcome(st, self.cancel_ev.is_set())
        if out is not None:
            return out
        return "retry" if self._can_retry_resume(attempt, st, zname) else "fault"

    def _finish_resume_wp(self, res: str, restore_profile: str) -> str:
        if res == "ok":
            restore_profile_if_running(self.mgr, restore_profile)
            return "ok"
        return "cancelled" if res == "cancelled" else "fault"

    def _resume_to_waypoint(self, tx: float, ty: float, tyaw: float, zname: str, tracker, vacuum: bool, brush: bool, restore_profile: str = "clean") -> str:
        """Transit in motors-off transit profile back to the paused zone waypoint after recharging."""
        self.mgr.call_driver("POST", "/internal/profile", {"profile": "transit"}, timeout=5.0)
        self._set_clean_motors(False, vacuum, brush, reason=f"resume transit to {zname}", force=True, count_eco=False)
        self._set_msg(f"Resuming — transiting back to {zname}...")
        res, attempt = "retry", 0
        while attempt < 2 and res == "retry":
            res, attempt = self._try_resume_goal(tx, ty, tyaw, zname, tracker, attempt), attempt + 1
        return self._finish_resume_wp(res, restore_profile)

    def _clear_ephemeral_live_env(self):
        """Clear any ephemeral live map state so runs never inherit prior-run overlays."""
        if self.mgr.is_running():
            safe_call_driver(self.mgr, "/internal/live_env/reset", {}, timeout=5.0)
        ap = _active_paths()
        for p in (ap["live_env_delta"], ap["live_env_pgm"], ap["live_env_yaml"]):
            safe_remove_path(os, p)

    def _driver_drift_aborted(self, st: str) -> bool:
        from web.mission_phase_helpers import runner_fresh_status
        if st in ("done:4", "cancelled", "fault", "brush_snag"): return False
        cur, is_stale = runner_fresh_status(self, force=False)
        return is_stale or ("localization drift unrecoverable" in str(cur.get("last_error") or "").lower())
