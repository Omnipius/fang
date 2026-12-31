# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""ROS 2 NavigateToPose callbacks, goal execution loop, and goal lifecycle control."""

import json
import math
import threading
import time

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import CancelResponse, GoalResponse
from std_msgs.msg import String

from driver.follow_path_helpers import (
    apply_follow_path_goal, apply_follow_path_result, build_follow_path_msg,
    bump_stop_cancel_seq, cancel_follow_path_handle, maneuver_busy_name, seq_cancelled,
)
from driver.geom_utils import quat_to_yaw, wrap_angle
from driver.wheel_drop_guard import resolve_path_wait_tick, transient_wd_pending


class PathFollowerMixin:
    def goal_nav_cb(self, _goal_request):
        return GoalResponse.ACCEPT if (self._goal_conn_ready() and not maneuver_busy_name(self)) else GoalResponse.REJECT

    def cancel_nav_cb(self, _goal_handle):
        bump_stop_cancel_seq(self)
        if hasattr(self, "_notify_motion"): self._notify_motion()
        return CancelResponse.ACCEPT

    def on_ros_goal_pose(self, msg: PoseStamped):
        self.start_goal(float(msg.pose.position.x), float(msg.pose.position.y), yaw=quat_to_yaw(msg.pose.orientation), has_yaw=True)

    def _finish_goal_handle(self, goal_handle, st: int):
        if goal_handle.is_cancel_requested or st == GoalStatus.STATUS_CANCELED:
            goal_handle.canceled()
        elif st == GoalStatus.STATUS_SUCCEEDED:
            goal_handle.succeed()
        else:
            goal_handle.abort()

    def _poll_wait_goal_tick(self, goal_handle, x: float, y: float) -> bool:
        if goal_handle.is_cancel_requested:
            self.goal_cancel_ev.set()
            return False
        fb = NavigateToPose.Feedback()
        fb.distance_remaining = float(math.hypot(x - self.amcl_pose[0], y - self.amcl_pose[1]))
        goal_handle.publish_feedback(fb)
        return True

    def _wait_nav_goal_thread(self, goal_handle, x: float, y: float, done_ev: threading.Event):
        active = True
        while active and not done_ev.wait(timeout=0.5):
            active = self._poll_wait_goal_tick(goal_handle, x, y)

    def _stop_wheels_quiet(self):
        try:
            self._stop_motion_for_cancel()
        except Exception:
            pass

    def _run_goal_safe(self, fn) -> int:
        try:
            return fn()
        except Exception as exc:
            self.last_error = f"Path goal error: {exc}"
            self.get_logger().error(f"[PATH_GOAL_ERROR] Unhandled exception in goal runner: {exc}", exc_info=True)
            self._stop_wheels_quiet()
            return GoalStatus.STATUS_ABORTED

    def _nav_goal_worker(self, x: float, y: float, yaw: float, st_holder: dict, done_ev: threading.Event, pre_stop_seq: int = None):
        try: st_holder["st"] = self._run_goal_safe(lambda: self.execute_path_goal(x, y, yaw=yaw, has_yaw=True, timeout_s=180.0, pre_stop_seq=pre_stop_seq))
        finally: done_ev.set()

    def _run_nav_pose_locked(self, goal_handle, x: float, y: float, yaw: float):
        from driver.follow_path_helpers import cancel_prev_goal_for_nav, claim_goal_start, goal_reject_status, read_stop_cancel_seq
        if maneuver_busy_name(self): self._finish_goal_handle(goal_handle, GoalStatus.STATUS_ABORTED); return
        pre_seq = read_stop_cancel_seq(self)
        if (kind := cancel_prev_goal_for_nav(self, pre_seq)[0]):
            self._finish_goal_handle(goal_handle, goal_reject_status(kind, GoalStatus.STATUS_ABORTED, GoalStatus.STATUS_CANCELED)); return
        with self.goal_lock:
            kind, _ = claim_goal_start(self, pre_seq)
            st = goal_reject_status(kind, GoalStatus.STATUS_ABORTED, GoalStatus.STATUS_CANCELED) if kind else self._exec_nav_goal_locked(goal_handle, x, y, yaw, pre_seq)
        self._finish_goal_handle(goal_handle, st)

    def _exec_nav_goal_locked(self, goal_handle, x: float, y: float, yaw: float, pre_seq: int) -> int:
        self.nav_state = "navigating"
        done_ev, st_holder = threading.Event(), {"st": GoalStatus.STATUS_ABORTED}
        t = threading.Thread(target=self._nav_goal_worker, args=(x, y, yaw, st_holder, done_ev, pre_seq), daemon=True)
        self.goal_thread = t; t.start()
        self._wait_nav_goal_thread(goal_handle, x, y, done_ev); t.join(timeout=3.0)
        st = st_holder["st"]; self.nav_state = f"done:{st}"
        if hasattr(self, "_notify_motion"): self._notify_motion()
        return st

    def execute_navigate_to_pose(self, goal_handle):
        p = goal_handle.request.pose.pose
        x, y, yaw = float(p.position.x), float(p.position.y), quat_to_yaw(p.orientation)
        if not self._goal_conn_ready():
            goal_handle.abort()
        else:
            self._run_nav_pose_locked(goal_handle, x, y, yaw)
        return NavigateToPose.Result()

    def _path_eff_timeout(self, dist_start: float, pts, timeout_s: float) -> float:
        path_len = sum(math.hypot(float(b[0]) - float(a[0]), float(b[1]) - float(a[1])) for a, b in zip(pts[:-1], pts[1:])) if (pts and len(pts) >= 2) else dist_start
        if self.motion_profile in ("clean", "edge"):
            return max(float(timeout_s), min(300.0, max(45.0, path_len / 0.05 + 30.0)))
        return max(float(timeout_s), min(420.0, dist_start * 20.0 + 90.0))

    def _rejoin_guard_ts(self, now: float, ls_xy, pts_is_ideal: bool) -> float:
        if not (ls_xy and not pts_is_ideal):
            return 0.0
        return now + (0.0 if self.motion_profile == "edge" else 5.0)

    def _init_path_state(self, x, y, yaw, has_yaw, timeout_s, allow_goal_nudge, ls_xy, pts, pts_is_ideal, mid_goal: bool = False):
        now = time.monotonic()
        dist_start = math.hypot(x - self.amcl_pose[0], y - self.amcl_pose[1])
        eff_timeout = self._path_eff_timeout(dist_start, pts, timeout_s)
        return {
            "x": x, "y": y, "yaw": yaw, "has_yaw": has_yaw, "mid_goal": bool(mid_goal), "allow_goal_nudge": allow_goal_nudge, "ls_xy": ls_xy,
            "pts": pts, "pts_is_ideal_line": pts_is_ideal, "eff_timeout": eff_timeout,
            "deadline": now + eff_timeout, "last_ka_ts": now, "last_roam_hint_ts": 0.0,
            "recoveries": 0, "max_recoveries": 12 if self.motion_profile in ("edge", "clean") else 10,
            "last_rec_dist_goal": dist_start, "min_dist_goal": dist_start, "consec_obstacles": 0, "consec_collisions": 0, "stall_count": 0,
            "last_evt_xy": (self.amcl_pose[0], self.amcl_pose[1]), "last_replan_ts": now,
            "last_evt_rejoin_guard": self._rejoin_guard_ts(now, ls_xy, pts_is_ideal),
            "detour_anchor_xy": (float(self.amcl_pose[0]), float(self.amcl_pose[1])),
            "rejoin_suppress_xy": None, "last_path_was_rejoin": False,
            "last_scan_check_ts": self._last_scan_ts, "proactive_blk_streak": 0,
            "progress_anchor": (self.amcl_pose[0], self.amcl_pose[1], self.amcl_pose[2], now),
            "uart_rec_count": 0, "drift_fixes": 0, "last_drift_fix_ts": 0.0,
        }

    def _progress_moved(self, pa: tuple, dist_goal: float) -> bool:
        return math.hypot(self.amcl_pose[0] - pa[0], self.amcl_pose[1] - pa[1]) > 0.10 or abs(wrap_angle(self.amcl_pose[2] - pa[2])) > 0.15 or dist_goal < 0.20

    def _maybe_reset_recoveries(self, ps: dict, dist_goal: float):
        drop = 2.0 if self.motion_profile not in ("clean", "edge") else 0.40
        if not (ps["recoveries"] > 0 and dist_goal <= (ps["last_rec_dist_goal"] - drop)):
            return
        if drop > 1.0:
            self.get_logger().info(f"Transit progress ({ps['last_rec_dist_goal'] - dist_goal:.1f}m closer to goal); resetting recoveries ({ps['recoveries']}->0)")
        ps["recoveries"] = ps["stall_count"] = 0
        ps["last_rec_dist_goal"] = dist_goal

    def _update_progress_reset(self, ps: dict, dist_goal: float, now: float):
        self._maybe_reset_recoveries(ps, dist_goal)
        pa = ps["progress_anchor"]
        if self._progress_moved(pa, dist_goal):
            ps["progress_anchor"] = (self.amcl_pose[0], self.amcl_pose[1], self.amcl_pose[2], now)
            ps["consec_obstacles"] = ps["consec_collisions"] = 0
            return False
        return bool(self.stalled_ev.is_set() or (now - pa[3] > 15.0))

    def _plan_fallback_goal_pts(self, x: float, y: float, yaw: float, allow_goal_nudge: bool, ls_xy):
        pts = self._plan_with_recovery(x, y, yaw, allow_goal_nudge=allow_goal_nudge)
        # Never skip a reachable original waypoint just because the detour is wide.
        self._edge_detour_ok_or_reject(pts, x, y, ls_xy, "Initial Nav2 plan exceeds ideal corridor for edge wp")
        return pts

    def _build_line_pts_if_any(self, ls_xy, x: float, y: float, via_points):
        if not ls_xy:
            return []
        return self._build_stripe_line_path(ls_xy, (x, y), **({"via_points": via_points} if via_points else {}))

    def _plan_initial_goal_pts(self, x: float, y: float, yaw: float, allow_goal_nudge: bool, ls_xy, via_points):
        pts = self._build_line_pts_if_any(ls_xy, x, y, via_points)
        if pts:
            return pts, True
        return self._plan_fallback_goal_pts(x, y, yaw, allow_goal_nudge, ls_xy), False

    @staticmethod
    def _tcp_rx_stale(obj, now_m: float) -> bool:
        last_rx = float(getattr(obj, "_last_tcp_rx_ts", 0.0) or 0.0)
        return last_rx > 0.0 and (now_m - last_rx) > 10.0

    def _uart_fault_due(self, now_m: float) -> bool:
        if self.uart_fault_ev.is_set(): return True
        if PathFollowerMixin._tcp_rx_stale(self, now_m): return False
        last_t = getattr(self, "_last_telem_ts", 0.0)
        return last_t > 0 and (now_m - last_t) > 15.0 and self.esp_mode == 1

    def _drift_pause_due(self, ps: dict, now: float) -> bool:
        if ps["drift_fixes"] >= 3 or (now - ps["last_drift_fix_ts"]) < 10.0:
            return False
        return bool(getattr(self, "_drift_fix_needed", False)) or (self.motion_profile in ("clean", "edge") and int(getattr(self, "_high_err_streak", 0)) >= 6)

    def _drift_abort_due(self, ps: dict) -> bool:
        return (
            ps["drift_fixes"] >= 3 and self.motion_profile in ("clean", "edge")
            and int(getattr(self, "_high_err_streak", 0)) >= 30
            and float(getattr(self, "_last_chamfer_err", 0.0)) >= 0.25
        )

    def _proactive_scan_fresh(self, ps: dict, now: float) -> bool:
        return self._last_scan_ts > ps["last_scan_check_ts"] and (now - ps["last_scan_check_ts"]) >= 0.45

    def _proactive_check_due(self, ps: dict, dist_goal: float, now: float) -> bool:
        ready = bool(ps["pts"]) and int(getattr(self, "_high_err_streak", 0)) < 4
        return ready and self._proactive_scan_fresh(ps, now) and (now - ps["last_replan_ts"] > 2.5) and dist_goal > 0.28

    def _step_path_events(self, ps: dict, now_m: float, abort_check):
        from driver.cliff_avoid import bump_or_snag_event_pending, cliff_avoid_event_pending, handle_goal_cliff_avoid
        if self._uart_fault_due(now_m): return self._handle_goal_uart_fault(ps), True
        if cliff_avoid_event_pending(self): return handle_goal_cliff_avoid(self, ps, abort_check), True
        if self.obstacle_ev.is_set(): return self._handle_goal_obstacle_ev(ps, abort_check), True
        if bump_or_snag_event_pending(self): return self._handle_goal_bumper_ev(ps, abort_check), True
        return None, False

    def _abort_unrecoverable_drift(self, ps: dict):
        self._stop_motion_for_cancel()
        self.last_error = "Localization drift unrecoverable"
        self.get_logger().warning(f"[LOC_DRIFT_ABORT] Unrecoverable drift (streak={int(getattr(self, '_high_err_streak', 0))}, err={float(getattr(self, '_last_chamfer_err', 0.0)):.3f}m, pauses={ps['drift_fixes']}) -> aborting safely")
        return GoalStatus.STATUS_ABORTED, True

    def _step_post_event_rejoin(self, ps: dict, dist_goal: float, now: float):
        if ps["pts"] and (now - ps["last_replan_ts"] > 2.0) and dist_goal > 0.25:
            self._maybe_rejoin_ideal_line(ps, now)

    def _early_arrive_eligible(self, ps: dict) -> bool:
        return self.motion_profile in ("clean", "edge") and not ps["has_yaw"]
    @staticmethod
    def _early_dist_match(min_d: float, dist_goal: float, mid_goal: bool) -> bool:
        if mid_goal and dist_goal <= 0.11: return True
        return min_d <= (0.20 if mid_goal else 0.11) and dist_goal >= (min_d + 0.045)

    def _goal_overshot_or_close(self, ps: dict, dist_goal: float) -> bool:
        if not self._early_arrive_eligible(ps):
            return False
        min_d = min(float(ps.get("min_dist_goal", dist_goal)), dist_goal)
        ps["min_dist_goal"] = min_d
        return self._early_dist_match(min_d, dist_goal, ps["mid_goal"])

    def _finish_early_arrive(self, ps: dict, dist_goal: float):
        self._stop_motion_for_cancel()
        self.get_logger().info(f"[PATH_EARLY_ARRIVE] Accepting ({ps['x']:.2f},{ps['y']:.2f}) at d={dist_goal:.3f}m (min={ps['min_dist_goal']:.3f}m, mid={ps['mid_goal']})")
        return GoalStatus.STATUS_SUCCEEDED, True

    def _step_path_checks(self, ps: dict, now: float, dist_goal: float, abort_check):
        if self._goal_overshot_or_close(ps, dist_goal):
            return self._finish_early_arrive(ps, dist_goal)
        if self._update_progress_reset(ps, dist_goal, now):
            return self._handle_goal_stall(ps, dist_goal, abort_check), True
        if self._drift_pause_due(ps, now):
            return self._handle_goal_drift_pause(ps, now, abort_check), True
        if self._drift_abort_due(ps):
            return self._abort_unrecoverable_drift(ps)
        return None, False

    def _step_proactive_or_rejoin(self, ps: dict, dist_goal: float, now: float, abort_check):
        if not self._proactive_check_due(ps, dist_goal, now):
            self._step_post_event_rejoin(ps, dist_goal, now)
            return None, False
        st, cont = self._proactive_replan_if_blocked(ps, now, abort_check)
        return (st, True) if (st is not None or cont) else (None, False)

    def _step_path_loop(self, ps: dict, abort_check):
        now_m = time.monotonic()
        self._maybe_send_roam_check(ps, now_m)
        st, handled = self._step_path_events(ps, now_m, abort_check)
        if handled:
            return st, True
        now, dist_goal = time.monotonic(), math.hypot(ps["x"] - self.amcl_pose[0], ps["y"] - self.amcl_pose[1])
        st, handled = self._step_path_checks(ps, now, dist_goal, abort_check)
        return (st, True) if handled else self._step_proactive_or_rejoin(ps, dist_goal, now, abort_check)

    def _goal_dock_power_blocked(self) -> bool:
        if getattr(self, "busy_maneuver", None) == "undock":
            return False
        return int(getattr(self, "ext_pwr", 0) or 0) != 0 or float(getattr(self, "vext_v", 0.0) or 0.0) >= 10.0

    def _goal_hazard_blocked(self) -> bool:
        return bool(getattr(self, "wheel_drops", False) or getattr(self, "cliff_active", False) or self._goal_dock_power_blocked())

    def _path_abort_ready(self) -> bool:
        return bool(self.reached_ev.is_set() or self.goal_cancel_ev.is_set() or not self.engaged or self._goal_hazard_blocked())

    def _path_event_ready(self) -> bool:
        return any((self.bumper_ev.is_set(), self.obstacle_ev.is_set(), self.snag_ev.is_set(), self.stalled_ev.is_set(), self.uart_fault_ev.is_set(), transient_wd_pending(self)))

    def _path_wake_ready(self) -> bool:
        return self._path_abort_ready() or self._path_event_ready()

    def _wait_on_cond(self, cond):
        with cond:
            if not self._path_wake_ready():
                cond.wait(timeout=0.35)

    def _wait_path_wake(self, cond):
        if self._path_wake_ready():
            return
        self._wait_on_cond(cond) if cond is not None else self.reached_ev.wait(timeout=0.35)

    def _poll_wait_exit(self, abort_check):
        if abort_check():
            return self._ev_abort_status()
        return GoalStatus.STATUS_SUCCEEDED if self.reached_ev.is_set() else None

    def _maybe_send_path_keepalive(self, ps: dict):
        if time.monotonic() - ps["last_ka_ts"] >= 1.5:
            self._send_line("#KEEPALIVE")
            ps["last_ka_ts"] = time.monotonic()

    def _path_wait_tick(self, ps: dict, cond, abort_check):
        self._maybe_send_path_keepalive(ps)
        done = self._poll_wait_exit(abort_check)
        if done is not None:
            return done
        self._wait_path_wake(cond)
        done = self._poll_wait_exit(abort_check)
        return resolve_path_wait_tick(self, ps, done, GoalStatus.STATUS_SUCCEEDED, abort_check)

    def _run_path_wait_loop(self, ps: dict, abort_check) -> int:
        cond = getattr(self, "_motion_cond", None)
        st = None
        while st is None and time.monotonic() < ps["deadline"]:
            st = self._path_wait_tick(ps, cond, abort_check)
        if st is not None:
            return st
        self.last_error = f"Timed out ({ps['eff_timeout']:.0f}s) navigating to ({ps['x']:.2f}, {ps['y']:.2f})"
        self.get_logger().warning(self.last_error)
        self._stop_motion_for_cancel()
        return GoalStatus.STATUS_ABORTED

    def _clear_goal_events(self, evs):
        for ev in evs:
            ev.clear()

    def _on_follow_path_result(self, gen: int, fut):
        apply_follow_path_result(self, gen, fut, GoalStatus.STATUS_SUCCEEDED)

    def _send_follow_path(self, pts: list, yaw: float, has_yaw: bool) -> bool:
        cli = getattr(self, "follow_path_client", None)
        if cli is None or self._goal_hazard_blocked():
            return False
        from nav2_msgs.action import FollowPath
        goal = FollowPath.Goal()
        goal.path = build_follow_path_msg(PoseStamped, pts, yaw, has_yaw)
        self._fp_gen = int(getattr(self, "_fp_gen", 0)) + 1
        gen = self._fp_gen
        self.active_nav_path = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in pts]
        gfut = cli.send_goal_async(goal)
        if hasattr(gfut, "add_done_callback"):
            gfut.add_done_callback(lambda f, g=gen: apply_follow_path_goal(self, g, f, self._on_follow_path_result))
        return True

    def _send_goal_path(self, pts: list, yaw: float, has_yaw: bool, mid_goal: bool) -> bool:
        be = getattr(self, "backend", None)
        if be is not None and getattr(be, "uses_nav2_controller", False):
            return self._send_follow_path(pts, yaw, has_yaw) is not False
        if mid_goal:
            return self._send_path_to_esp(pts, yaw, has_yaw, mid_goal=True) is not False
        return self._send_path_to_esp(pts, yaw, has_yaw) is not False

    def _goal_aborted_or_stale(self, goal_gen) -> bool:
        return goal_gen is not None and int(getattr(self, "_goal_gen", 0)) != goal_gen

    @staticmethod
    def _to_line_start_xy(line_start):
        return (float(line_start[0]), float(line_start[1])) if (line_start and len(line_start) >= 2) else None

    def _goal_conn_ready(self) -> bool:
        if self._goal_hazard_blocked():
            return False
        be = getattr(self, "backend", None)
        if be is not None:
            return bool(be.is_connected())
        return bool(self.engaged and self.auto_mode and self.sock)

    def _prepare_goal_path(self, x: float, y: float, yaw: float, allow_goal_nudge: bool, line_start, via_points, goal_gen):
        ls_xy = self._to_line_start_xy(line_start)
        pts, pts_is_ideal = self._plan_initial_goal_pts(x, y, yaw, allow_goal_nudge, ls_xy, via_points)
        if self._goal_aborted_or_stale(goal_gen):
            return ls_xy, [], pts_is_ideal, GoalStatus.STATUS_CANCELED
        if not pts:
            self.last_error = f"ComputePathToPose found no path to ({x:.2f}, {y:.2f}) after recovery"
            self.get_logger().warning(self.last_error)
            return ls_xy, [], pts_is_ideal, GoalStatus.STATUS_ABORTED
        return ls_xy, pts, pts_is_ideal, None

    def _pre_send_goal_abort(self, pre_stop_seq=None):
        if self._goal_hazard_blocked() or not self._goal_conn_ready(): return GoalStatus.STATUS_ABORTED
        return GoalStatus.STATUS_CANCELED if (self.goal_cancel_ev.is_set() or seq_cancelled(self, pre_stop_seq)) else None

    def _prepare_or_abort_goal(self, x, y, yaw, allow_goal_nudge, line_start, via_points, goal_gen, pre_stop_seq=None):
        ls_xy, pts, pts_is_ideal, early_st = self._prepare_goal_path(x, y, yaw, allow_goal_nudge, line_start, via_points, goal_gen)
        return ls_xy, pts, pts_is_ideal, (early_st if early_st is not None else self._pre_send_goal_abort(pre_stop_seq))

    def _goal_wait_aborted(self, pre_stop_seq=None) -> bool:
        return bool(self.goal_cancel_ev.is_set() or seq_cancelled(self, pre_stop_seq) or not self.engaged or self._goal_hazard_blocked())

    def execute_path_goal(self, x: float, y: float, yaw: float = 0.0, has_yaw: bool = False, timeout_s: float = 120.0, allow_goal_nudge: bool = True, line_start: list = None, via_points: list = None, mid_goal: bool = False, goal_gen: int = None, pre_stop_seq: int = None) -> int:
        from driver.follow_path_helpers import clear_goal_cancel_for_seq
        if not self._goal_conn_ready(): return GoalStatus.STATUS_ABORTED
        if not clear_goal_cancel_for_seq(self, pre_stop_seq): return GoalStatus.STATUS_CANCELED
        self.last_error, self._edge_hold_next_m = "", 0.0
        self._clear_goal_events((self.reached_ev, self.bumper_ev, self.obstacle_ev, self.snag_ev, self.stalled_ev))
        ls_xy, pts, pts_is_ideal, early_st = self._prepare_or_abort_goal(x, y, yaw, allow_goal_nudge, line_start, via_points, goal_gen, pre_stop_seq)
        if early_st is not None: return early_st
        self._clear_goal_events((self.stalled_ev, self.bumper_ev, self.obstacle_ev))
        if not self._send_goal_path(pts, yaw, has_yaw, mid_goal): return GoalStatus.STATUS_ABORTED
        ps = self._init_path_state(x, y, yaw, has_yaw, timeout_s, allow_goal_nudge, ls_xy, pts, pts_is_ideal, mid_goal=mid_goal)
        return self._run_path_wait_loop(ps, lambda: self._goal_wait_aborted(pre_stop_seq))

    def _goal_thread_runner(self, gid: str, gen: int, x: float, y: float, yaw: float, has_yaw: bool, line_start, via_points, mid_goal: bool, pre_stop_seq: int = None):
        st = self._run_goal_safe(lambda: self.execute_path_goal(float(x), float(y), yaw=float(yaw), has_yaw=bool(has_yaw), timeout_s=120.0, line_start=line_start, via_points=via_points, mid_goal=bool(mid_goal), goal_gen=gen, pre_stop_seq=pre_stop_seq))
        if int(getattr(self, "_goal_gen", 0)) != gen:
            return
        self.active_nav_path = []
        self._mark_goal_done(gid, st)

    def _mark_goal_done(self, gid: str, st: int):
        if self.active_goal_id != gid:
            return
        self.nav_state = f"done:{st}"
        if hasattr(self, "_notify_motion"):
            self._notify_motion()

    def _launch_goal_thread(self, gid: str, gen: int, x: float, y: float, yaw: float, has_yaw: bool, line_start, via_points, mid_goal: bool, pre_stop_seq: int = None):
        args = (gid, gen, x, y, yaw, has_yaw, line_start, via_points, mid_goal, pre_stop_seq)
        self.goal_thread = threading.Thread(target=self._goal_thread_runner, args=args, daemon=True)
        self.goal_thread.start()

    def _goal_blocked_msg(self) -> str:
        if getattr(self, "wheel_drops", False) or getattr(self, "cliff_active", False):
            return "Robot hazard active (cliff or wheel drop)"
        if self._goal_dock_power_blocked():
            return "Robot is docked on external power — undock first"
        return "Engage robot first"

    def _start_goal_reject_msg(self) -> str:
        if not self._goal_conn_ready(): return self._goal_blocked_msg()
        return f"Robot busy ({bm})" if (bm := maneuver_busy_name(self)) else ""

    def start_goal(self, x: float, y: float, yaw: float = 0.0, has_yaw: bool = False, goal_id: str = None, line_start: list = None, via_points: list = None, mid_goal: bool = False) -> dict:
        from driver.follow_path_helpers import cancel_prev_goal_for_nav, claim_goal_start, read_stop_cancel_seq
        if (err := self._start_goal_reject_msg()): return {"success": False, "message": err}
        gid, pre_seq = goal_id or f"g_{int(time.monotonic() * 1000)}", read_stop_cancel_seq(self)
        if (err := cancel_prev_goal_for_nav(self, pre_seq)[1]): return {"success": False, "message": err}
        with self.goal_lock:
            if (err := claim_goal_start(self, pre_seq)[1]): return {"success": False, "message": err}
            gen = int(getattr(self, "_goal_gen", 0)) + 1
            self._goal_gen, self.active_goal_id, self.nav_state = gen, gid, "navigating"
            self._launch_goal_thread(gid, gen, x, y, yaw, has_yaw, line_start, via_points, mid_goal, pre_stop_seq=pre_seq)
        return {"success": True, "message": f"Goal ({x:.2f}, {y:.2f}) accepted"}

    def on_goal_cmd(self, msg: String):
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        if data.get("cancel"):
            from driver.follow_path_helpers import bump_stop_cancel_seq
            bump_stop_cancel_seq(self); self.cancel_active_goal()
            return
        self.start_goal(
            float(data["x"]), float(data["y"]), float(data.get("yaw", 0.0)),
            bool(data.get("has_yaw", False)), data.get("id"),
            line_start=data.get("line_start"), via_points=data.get("via_points"),
        )

    def _join_other_goal_thread(self):
        t = self.goal_thread
        if t and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=4.0)

    def _stop_all_motion(self):
        be = getattr(self, "backend", None)
        if be is not None and getattr(be, "uses_nav2_controller", False):
            cancel_follow_path_handle(self)
            be.send_velocity(0.0, 0.0)
            be.set_vacuum(False)
            be.set_brush(False)
            be.set_side_brush(False)
        elif getattr(self, "sock", None):
            self._send_line("#STOP")

    def _stop_motion_for_cancel(self):
        be = getattr(self, "backend", None)
        if be is not None and getattr(be, "uses_nav2_controller", False):
            cancel_follow_path_handle(self)
            be.send_velocity(0.0, 0.0)
        elif getattr(self, "sock", None) and getattr(self, "auto_mode", False):
            self._send_line("#STOP_WHEELS")

    def cancel_active_goal(self):
        self.goal_cancel_ev.set()
        if hasattr(self, "_notify_motion"): self._notify_motion()
        self.active_nav_path = []
        self._stop_motion_for_cancel()
        self._join_other_goal_thread()
        with self.goal_lock: self.nav_state = "cancelled"
        self._join_other_goal_thread()
