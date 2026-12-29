# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Path-goal event handlers (UART recovery, obstacle brake, bumper, stall, drift, proactive replan)."""

import math
import os
import time

from action_msgs.msg import GoalStatus

from driver.dock_controller_helpers import dock_hazard_active
from driver.geom_utils import wrap_angle
from driver.loc_guards import live_env_close_hits_trusted, live_env_scan_trusted
from driver.localization_helpers import live_env_mode_for


class PathEventsMixin:
    def _reset_after_replan(self, ps: dict, pts: list, is_ideal: bool, last_was_rejoin: bool, guard_edge_s: float, guard_other_s: float):
        now = time.monotonic()
        ps["pts"], ps["pts_is_ideal_line"] = pts, is_ideal
        ps["last_replan_ts"] = now
        ps["last_evt_rejoin_guard"] = now + (guard_edge_s if self.motion_profile == "edge" else guard_other_s)
        ps["detour_anchor_xy"] = (float(self.amcl_pose[0]), float(self.amcl_pose[1]))
        ps["last_path_was_rejoin"] = last_was_rejoin
        ps["proactive_blk_streak"] = 0
        ps["progress_anchor"] = (self.amcl_pose[0], self.amcl_pose[1], self.amcl_pose[2], now)

    def _edge_detour_ok_or_reject(self, pts2: list, x: float, y: float, ls_xy, tag: str) -> bool:
        if pts2 and self.motion_profile == "edge" and ls_xy is not None and not self._edge_detour_acceptable(pts2, (self.amcl_pose[0], self.amcl_pose[1]), (x, y), ls_xy):
            self.get_logger().info(f"[EDGE_DETOUR_WIDE] {tag} ({x:.2f},{y:.2f}); keeping original wp")
        return True

    def _path_send_blocked(self) -> bool:
        from driver.dock_controller_helpers import path_send_blocked_impl
        return path_send_blocked_impl(self)

    def _send_path_ps(self, pts2: list, ps: dict) -> bool:
        if self._path_send_blocked():
            return False
        if hasattr(self, "_send_goal_path"):
            res = self._send_goal_path(pts2, ps["yaw"], ps["has_yaw"], bool(ps.get("mid_goal")))
        elif ps.get("mid_goal"):
            res = self._send_path_to_esp(pts2, ps["yaw"], ps["has_yaw"], mid_goal=True)
        else:
            res = self._send_path_to_esp(pts2, ps["yaw"], ps["has_yaw"])
        return res is not False

    def _send_fail_status(self):
        return self._ev_abort_status() if self._path_send_blocked() else GoalStatus.STATUS_ABORTED

    def _send_or_abort_replan(self, ps: dict, pts2: list, is_ideal: bool, last_was_rejoin: bool, guard_edge_s: float, guard_other_s: float, abort_check=None):
        if self._path_send_blocked() or (abort_check is not None and abort_check()):
            return self._ev_abort_status()
        if not self._send_path_ps(pts2, ps):
            return self._send_fail_status()
        self._reset_after_replan(ps, pts2, is_ideal, last_was_rejoin, guard_edge_s, guard_other_s)
        return None

    def _ev_abort_status(self):
        from driver.dock_controller_helpers import ev_abort_hard_fault
        if ev_abort_hard_fault(self):
            self._stop_all_motion(); return GoalStatus.STATUS_ABORTED
        if not getattr(self, "engaged", True): return GoalStatus.STATUS_ABORTED
        self._stop_motion_for_cancel(); return GoalStatus.STATUS_CANCELED

    def _roam_check_due(self, ps: dict, now_m: float, last_t: float) -> bool:
        silent = (not self.uart_fault_ev.is_set()) and last_t > 0 and (now_m - last_t) > 7.5
        last_h = max(ps["last_roam_hint_ts"], float(getattr(self, "_last_keepalive_roam_hint_ts", 0.0)))
        return silent and self.esp_mode == 1 and (now_m - last_h) >= 30.0

    def _maybe_send_roam_check(self, ps: dict, now_m: float):
        last_t = getattr(self, "_last_telem_ts", 0.0)
        if not self._roam_check_due(ps, now_m, last_t): return
        ps["last_roam_hint_ts"] = self._last_keepalive_roam_hint_ts = now_m
        self._send_line("#ROAM_CHECK")
        self.get_logger().info(f"[WIFI_HINT] Telemetry silent for {now_m - last_t:.1f}s -> sent #ROAM_CHECK")

    def _handle_goal_uart_fault(self, ps: dict):
        if ps["uart_rec_count"] >= 2:
            self._stop_motion_for_cancel()
            self.last_error = "Repeated UART faults during path"
            return GoalStatus.STATUS_ABORTED
        ps["uart_rec_count"] += 1
        t0 = time.monotonic()
        if not self._recover_uart_link(request_esp=not self.uart_fault_ev.is_set()):
            return GoalStatus.STATUS_ABORTED
        ps["deadline"] += time.monotonic() - t0
        pts2 = self._plan_with_recovery(ps["x"], ps["y"], ps["yaw"], allow_goal_nudge=ps["allow_goal_nudge"])
        if not self._edge_detour_ok_or_reject(pts2, ps["x"], ps["y"], ps["ls_xy"], "Post-UART edge detour exceeds ideal corridor for"):
            self.last_error = "Edge detour too wide; replanning"
            return GoalStatus.STATUS_ABORTED
        if not pts2:
            self.last_error = "No path after UART recovery"
            return GoalStatus.STATUS_ABORTED
        return self._send_or_abort_replan(ps, pts2, False, False, 1.0, 8.5)

    def _suppress_rejoin_if_needed(self, ps: dict):
        if ps["last_path_was_rejoin"]:
            ps["rejoin_suppress_xy"] = (float(self.amcl_pose[0]), float(self.amcl_pose[1]))
            ps["last_path_was_rejoin"] = False
            self.get_logger().info(f"[EDGE_REJOIN_SUPPRESS] Rejoin hit obstacle -> letting Nav2 clear area around ({ps['rejoin_suppress_xy'][0]:.2f},{ps['rejoin_suppress_xy'][1]:.2f})")

    def _bump_event_counter(self, ps: dict, key: str):
        here = (self.amcl_pose[0], self.amcl_pose[1])
        ps[key] = (ps[key] + 1) if math.hypot(here[0] - ps["last_evt_xy"][0], here[1] - ps["last_evt_xy"][1]) < 0.35 else 1
        ps["last_evt_xy"] = here

    def _sidestep_turn_sign(self) -> float:
        r_min, r_max = float(getattr(self, "lds_min_range_m", 0.16)), float(getattr(self, "lds_max_range_m", 5.05))
        return 1.0 if self._min_lidar_sector(self.last_ranges, 20, 75, r_min, r_max) >= self._min_lidar_sector(self.last_ranges, 285, 340, r_min, r_max) else -1.0

    def _run_sidestep_rot(self, turn_sign: float) -> bool:
        self.rotate_done_ev.clear(); self.stalled_ev.clear(); self.snag_ev.clear(); self.bumper_ev.clear()
        self._send_line(f"#ROTATE_REL {0.1047 * turn_sign:.4f}")
        return self._wait_motion_ev(self.rotate_done_ev, 4.0, stop_on_bumper=True) not in ("cancelled", "fault", "snag")

    def _sidestep_backup_and_rot(self, rear_ok_back: float, turn_sign: float) -> bool:
        return bool(self._send_back_wait(min(0.035, rear_ok_back), 3.0) and not self._recovery_aborted() and self._run_sidestep_rot(turn_sign))

    def _edge_obstacle_sidestep(self, ps: dict, rear_ok_back: float) -> tuple:
        turn_sign = self._sidestep_turn_sign()
        obs_hold, obs_lat = (0.35, 0.045 * turn_sign) if ps["consec_obstacles"] == 1 else (0.55, 0.080 * turn_sign)
        if not self._sidestep_backup_and_rot(rear_ok_back, turn_sign):
            return ([], False)
        self._wait_fresh_scan(timeout=1.5)
        pts2 = self._build_stripe_line_path(ps["ls_xy"], (ps["x"], ps["y"]), hold_offset_m=obs_hold, lateral_shift_m=obs_lat)
        self._edge_hold_next_m = obs_hold
        return (pts2, True) if pts2 else (self._plan_with_recovery(ps["x"], ps["y"], ps["yaw"], allow_goal_nudge=ps["allow_goal_nudge"]), False)

    def _edge_sidestep_ready(self, ps: dict, front_min: float, t_front: float) -> bool:
        return bool(self.motion_profile == "edge" and (not ps["has_yaw"]) and front_min > (t_front + 0.12) and ps["consec_obstacles"] <= 2 and ps["ls_xy"])

    def _bypass_step_ok(self, consec: int, rear_ok_back: float) -> bool:
        ok = self._send_back_wait(min(0.060, rear_ok_back), 3.0) if consec == 2 else self._escape_open_space(prefer_back=True)
        return bool(ok) or not self._bypass_halted()

    def _run_bypass_maneuver(self, consec: int, rear_ok_back: float) -> bool:
        if consec == 1:
            return bool(self._send_back_wait(min(0.045, rear_ok_back), 3.0)) or not self._bypass_halted()
        if not self._bypass_step_ok(consec, rear_ok_back):
            return False
        self._clear_costmaps()
        return True

    def _obstacle_bypass_path(self, ps: dict, front_min: float, t_front: float, rear_ok_back: float) -> tuple:
        if self._edge_sidestep_ready(ps, front_min, t_front):
            return self._edge_obstacle_sidestep(ps, rear_ok_back)
        if not self._run_bypass_maneuver(ps["consec_obstacles"], rear_ok_back):
            return ([], False)
        self._wait_fresh_scan(timeout=2.0)
        return self._plan_with_recovery(ps["x"], ps["y"], ps["yaw"], allow_goal_nudge=ps["allow_goal_nudge"]), False

    def _clean_wall_stop(self, ps: dict, dist_goal: float, front_min: float, t_front: float) -> bool:
        return self.motion_profile == "clean" and ps.get("ls_xy") is not None and dist_goal < 0.18 and 0.0 < front_min <= (t_front + 0.12)

    def _edge_wall_stop(self, dist_goal: float, front_min: float, t_front: float) -> bool:
        return self.motion_profile == "edge" and dist_goal < 0.15 and 0.0 < front_min <= (t_front + 0.08)

    def _obstacle_wall_stop_reached(self, ps: dict, dist_goal: float, front_min: float, t_front: float) -> bool:
        if ps["has_yaw"]:
            return False
        if self._clean_wall_stop(ps, dist_goal, front_min, t_front):
            self.get_logger().info("Clean stripe waypoint LIDAR wall-stop reached")
            time.sleep(0.15)
            return True
        if self._edge_wall_stop(dist_goal, front_min, t_front):
            self.get_logger().info("Edge waypoint LIDAR wall-stop reached")
            time.sleep(0.25)
            return True
        return False

    def _obstacle_rear_ok(self) -> float:
        if (time.monotonic() - float(getattr(self, "_last_rear_collision_ts", 0.0))) < 8.0:
            return 0.0
        return self._analyze_bumper_lidar(list(self.last_ranges), 0)["max_safe_back_m"]

    def _validate_bypass_pts(self, ps: dict, pts2: list, pts2_ideal: bool):
        if (not pts2_ideal) and (not self._edge_detour_ok_or_reject(pts2, ps["x"], ps["y"], ps["ls_xy"], "Obstacle detour exceeds ideal corridor for edge wp")):
            self._stop_motion_for_cancel()
            self.last_error = "Edge detour too wide; replanning"
            return GoalStatus.STATUS_ABORTED
        if not pts2:
            self._stop_motion_for_cancel()
            self.last_error = "No bypass path around obstacle"
            return GoalStatus.STATUS_ABORTED
        return None

    def _handle_goal_obstacle_ev(self, ps: dict, abort_check):
        self.obstacle_ev.clear()
        self._suppress_rejoin_if_needed(ps)
        r_min, r_max = float(getattr(self, "lds_min_range_m", 0.16)), float(getattr(self, "lds_max_range_m", 5.05))
        front_min = self._min_lidar_sector(self.last_ranges, -18, 18, r_min, r_max)
        from chassis_geom import turret_extent_front_m
        t_front = turret_extent_front_m(getattr(self, "kinematics", None))
        dist_goal = math.hypot(ps["x"] - self.amcl_pose[0], ps["y"] - self.amcl_pose[1])
        if self._obstacle_wall_stop_reached(ps, dist_goal, front_min, t_front):
            return GoalStatus.STATUS_SUCCEEDED
        ps["recoveries"] += 1
        ps["last_rec_dist_goal"] = min(ps["last_rec_dist_goal"], dist_goal)
        if ps["recoveries"] > ps["max_recoveries"]:
            self._stop_motion_for_cancel()
            self.last_error = "Too many recoveries during path"
            return GoalStatus.STATUS_ABORTED
        self._bump_event_counter(ps, "consec_obstacles")
        self.get_logger().info(f"Proactive obstacle brake (count={ps['consec_obstacles']}, rec={ps['recoveries']}/{ps['max_recoveries']})")
        time.sleep(0.25)
        if abort_check():
            return self._ev_abort_status()
        self._wait_fresh_scan(timeout=2.5)
        pts2, pts2_ideal = self._obstacle_bypass_path(ps, front_min, t_front, self._obstacle_rear_ok())
        bad = self._validate_bypass_pts(ps, pts2, pts2_ideal)
        if bad is not None:
            return bad
        return self._flush_edge_hold_and_send(ps, pts2, abort_check, is_ideal=pts2_ideal)

    def _bypass_halted(self) -> bool:
        ab_fn = getattr(self, "_recovery_aborted", None)
        return bool((callable(ab_fn) and ab_fn()) or getattr(self, "_last_recovery_snag", False))

    def _send_edge_hold_if_due(self) -> bool:
        if self._path_send_blocked(): return False
        if self.motion_profile != "edge" or getattr(self, "_edge_hold_next_m", 0.0) <= 0.0: return True
        ok = bool(self._send_line(f"#EDGE_HOLD {self._edge_hold_next_m:.2f}"))
        if ok: self._edge_hold_next_m = 0.0
        return ok

    def _flush_edge_hold_and_send(self, ps: dict, pts2: list, abort_check, is_ideal: bool = False):
        if self._path_send_blocked() or abort_check():
            return self._ev_abort_status()
        if not self._send_edge_hold_if_due() or not self._send_path_ps(pts2, ps):
            return self._send_fail_status()
        self._reset_after_replan(ps, pts2, is_ideal, False, 1.0, 8.5)
        return None

    def _handle_goal_bumper_ev(self, ps: dict, abort_check):
        is_snag = self.snag_ev.is_set()
        self.bumper_ev.clear()
        self.snag_ev.clear()
        self._suppress_rejoin_if_needed(ps)
        ps["recoveries"] += 1
        ps["last_rec_dist_goal"] = min(ps["last_rec_dist_goal"], math.hypot(ps["x"] - self.amcl_pose[0], ps["y"] - self.amcl_pose[1]))
        if ps["recoveries"] > ps["max_recoveries"]:
            self._stop_motion_for_cancel()
            self.last_error = "Too many collisions/snags during path"
            return GoalStatus.STATUS_ABORTED
        self._bump_event_counter(ps, "consec_collisions")
        self.get_logger().info(f"Collision recovery ({'WHEEL_SNAG' if is_snag else 'BUMPER'}, consec={ps['consec_collisions']}, rec={ps['recoveries']}/{ps['max_recoveries']})")
        if abort_check():
            return self._ev_abort_status()
        st_rec, pts2, pts2_ideal = self._handle_bumper_tap(
            ps["x"], ps["y"], ps["yaw"], ps["ls_xy"], ps["allow_goal_nudge"],
            ps["consec_collisions"], is_snag, abort_check, has_yaw=ps["has_yaw"],
        )
        if st_rec is not None:
            return st_rec
        return self._flush_edge_hold_and_send(ps, pts2, abort_check, is_ideal=pts2_ideal)

    def _should_spin_reloc_on_stall(self, ps: dict) -> bool:
        return ps["stall_count"] >= 2 and self.motion_profile not in ("clean", "edge")

    def _handle_goal_stall(self, ps: dict, dist_goal: float, abort_check):
        self.stalled_ev.clear()
        ps["recoveries"] += 1
        ps["last_rec_dist_goal"] = min(ps["last_rec_dist_goal"], dist_goal)
        ps["stall_count"] += 1
        if ps["recoveries"] > ps["max_recoveries"]:
            self._stop_motion_for_cancel()
            self.last_error = "Stalled waiting for progress toward goal"
            return GoalStatus.STATUS_ABORTED
        self.get_logger().warning(f"Progress stall detected (stall={ps['stall_count']}, rec={ps['recoveries']}/{ps['max_recoveries']})")
        self._stop_motion_for_cancel()
        if self._should_spin_reloc_on_stall(ps):
            self._spin_relocalize()
        self._escape_open_space(prefer_back=True)
        self._clear_costmaps()
        if abort_check():
            return self._ev_abort_status()
        pts2 = self._plan_with_recovery(ps["x"], ps["y"], ps["yaw"], allow_goal_nudge=ps["allow_goal_nudge"])
        if not pts2:
            self.last_error = "Unable to recover from stall"
            return GoalStatus.STATUS_ABORTED
        return self._send_or_abort_replan(ps, pts2, False, ps["last_path_was_rejoin"], 1.0, 8.5, abort_check)

    def _drift_pause_plan_pts(self, ps: dict):
        pts2 = self._build_stripe_line_path(ps["ls_xy"], (ps["x"], ps["y"])) if ps["ls_xy"] else []
        if pts2:
            return pts2, True, None
        pts2 = self._plan_with_recovery(ps["x"], ps["y"], ps["yaw"], allow_goal_nudge=ps["allow_goal_nudge"])
        if not self._edge_detour_ok_or_reject(pts2, ps["x"], ps["y"], ps["ls_xy"], "Drift-pause detour exceeds ideal corridor for edge wp"):
            return None, False, "Edge detour too wide; replanning"
        return (pts2, False, None) if pts2 else (None, False, "No path after drift pose fix")

    def _abort_drift_pause(self, err_msg: str):
        if err_msg == "No path after drift pose fix":
            self._stop_motion_for_cancel()
        self.last_error = err_msg
        return GoalStatus.STATUS_ABORTED

    def _handle_goal_drift_pause(self, ps: dict, now: float, abort_check):
        self._drift_fix_needed = False
        ps["drift_fixes"] += 1
        self._run_drift_pauses = int(getattr(self, "_run_drift_pauses", 0)) + 1
        ps["last_drift_fix_ts"] = now
        self.get_logger().warning(f"[LOC_DRIFT_PAUSE] Persistent drift (streak={int(getattr(self, '_high_err_streak', 0))}, err={float(getattr(self, '_last_chamfer_err', 0.0)):.3f}m) -> pausing wheels ({ps['drift_fixes']}/3)")
        self._stop_motion_for_cancel()
        time.sleep(0.25)
        self._stationary_pose_fix(label="drift_guard", wait_timeout=3.5)
        if abort_check():
            return self._ev_abort_status()
        pts2, pts2_ideal, err_msg = self._drift_pause_plan_pts(ps)
        if err_msg is not None:
            return self._abort_drift_pause(err_msg)
        return self._send_or_abort_replan(ps, pts2, pts2_ideal, False, 1.0, 8.5, abort_check)

    def _chamfer_snapshot_metrics(self) -> tuple:
        snap = getattr(self, "_last_chamfer_snapshot", None)
        if isinstance(snap, tuple) and len(snap) >= 5:
            return snap[:5]
        err = float(getattr(self, "_last_chamfer_err", 9.9))
        return (
            float(getattr(self, "_last_chamfer_run_ts", 0.0) or 0.0),
            err,
            float(getattr(self, "_last_chamfer_trim_err", err)),
            float(getattr(self, "_last_chamfer_inlier", 0.0)),
            0.0,
        )

    def _proactive_scan_trust_mode(self, now: float) -> str:
        ts, err, trim, inl, rbf = self._chamfer_snapshot_metrics()
        if (now - float(ts)) > 3.0: return "none"
        av, ds, sb = abs(float(getattr(self, "vth", 0.0) or 0.0)), int(getattr(self, "_high_err_streak", 0) or 0), now - float(getattr(self, "_last_bump_ts", 0.0) or 0.0)
        return live_env_mode_for(float(err), float(trim), float(inl), av, ds, sb, float(rbf), live_env_scan_trusted, live_env_close_hits_trusted)

    def _proactive_scan_trusted(self, now: float) -> bool:
        return self._proactive_scan_trust_mode(now) == "full"

    def _wait_nav2_live_map_sync(self, now: float):
        if int(getattr(self, "_live_env_version", 0)) <= int(getattr(self, "_nav2_live_map_ver", -1)) or not os.path.exists(self._env_yaml_path()): return
        self._env_last_nav2_sync_ts = now
        self._sync_nav2_live_map_async(self._env_yaml_path())
        wait_end = time.monotonic() + 1.5
        while getattr(self, "_nav2_live_map_syncing", False) and time.monotonic() < wait_end: time.sleep(0.05)

    def _sync_live_env_on_proactive(self, now: float):
        smap_pr = self._load_static_map()
        mode = self._proactive_scan_trust_mode(now) if smap_pr is not None else "none"
        if mode != "none":
            self._update_live_env_from_scan(smap_pr, list(self.last_ranges), float(self.amcl_pose[0]), float(self.amcl_pose[1]), float(self.amcl_pose[2]), force_save=True, scan_seq=int(getattr(self, "_last_scan_seq", 0)), close_hits_only=(mode == "close_only"))
        self._wait_nav2_live_map_sync(now)

    def _should_proactive_replan(self, ps: dict, blocked: bool, blk_d: float, n_hits: int) -> bool:
        if not blocked:
            return False
        if ps["proactive_blk_streak"] >= 2:
            return True
        return blk_d <= 0.65 and n_hits >= 5

    @staticmethod
    def _should_resume_proactive(ps: dict, st, cont: bool, was_moving: bool) -> bool:
        return st is None and not cont and was_moving and bool(ps.get("pts"))

    def _proactive_resume_if_needed(self, ps: dict, st, cont: bool, was_moving: bool):
        if self._should_resume_proactive(ps, st, cont, was_moving) and not self._send_path_ps(ps["pts"], ps):
            return self._send_fail_status(), True
        return st, cont

    def _proactive_goal_occupied(self, ps: dict) -> bool:
        if self.motion_profile not in ("edge", "clean") or not self._point_live_clearance(ps["x"], ps["y"])[1]:
            return False
        self.get_logger().warning(f"[PROACTIVE_GOAL_OCCUPIED] Target ({ps['x']:.2f},{ps['y']:.2f}) is occupied on live map -> aborting unreachable wp")
        self._stop_motion_for_cancel()
        self.last_error = f"ComputePathToPose found no path: target ({ps['x']:.2f}, {ps['y']:.2f}) occupied on live map"
        return True

    def _stop_if_moving(self) -> bool:
        was_moving = abs(float(getattr(self, "vx", 0.0) or 0.0)) > 0.02
        if was_moving:
            self._stop_motion_for_cancel()
        return was_moving

    def _proactive_replan_if_blocked(self, ps: dict, now: float, abort_check):
        ps["last_scan_check_ts"] = now
        lookahead = 0.90 if self.motion_profile == "edge" else 1.65
        blocked, blk_d, n_hits = self._path_blocked_by_scan(ps["pts"], lookahead_m=lookahead)
        ps["proactive_blk_streak"] = (ps["proactive_blk_streak"] + 1) if blocked else 0
        if not self._should_proactive_replan(ps, blocked, blk_d, n_hits):
            return None, False
        # Decelerate moving wheels while running synchronous live-env sync & replan.
        was_moving = self._stop_if_moving()
        self._sync_live_env_on_proactive(now)
        if self._proactive_goal_occupied(ps):
            return GoalStatus.STATUS_ABORTED, True
        st, cont = self._apply_proactive_replan_result(ps, blk_d, n_hits, abort_check)
        return self._proactive_resume_if_needed(ps, st, cont, was_moving)

    def _proactive_recovery_route(self, ps: dict, blk_d: float, n_hits: int, abort_check):
        x, y, yaw = ps["x"], ps["y"], ps["yaw"]
        pts2 = self._plan_with_recovery(x, y, yaw, allow_goal_nudge=ps["allow_goal_nudge"])
        if pts2:
            self._suppress_rejoin_if_needed(ps)
            self.get_logger().info(f"[PROACTIVE_REPLAN] Recovery route around live LIDAR obstacle to ({x:.2f},{y:.2f}) ({len(pts2)} pts)")
            return self._send_proactive_pts(ps, pts2, abort_check)
        self.get_logger().warning(f"[PROACTIVE_UNREACHABLE] No live-map route to ({x:.2f},{y:.2f}) ({blk_d:.2f}m ahead, {n_hits} hits)")
        self._stop_motion_for_cancel()
        self.last_error = "ComputePathToPose found no path around live LIDAR obstacle"
        return GoalStatus.STATUS_ABORTED, True

    def _proactive_path_clear_or_detour(self, ps: dict, pts2: list) -> bool:
        if not self._path_blocked_by_scan(pts2, lookahead_m=1.1)[0]:
            return True
        return any(self._point_to_polyline_dist(px, py, ps["pts"]) >= 0.08 for px, py in pts2[:14])

    def _apply_proactive_replan_result(self, ps: dict, blk_d: float, n_hits: int, abort_check):
        pts2 = self._compute_global_path(ps["x"], ps["y"], ps["yaw"])
        if not self._edge_detour_ok_or_reject(pts2, ps["x"], ps["y"], ps["ls_xy"], "Proactive detour exceeds ideal corridor for"):
            self._stop_motion_for_cancel()
            self.last_error = "Edge detour too wide; replanning"
            return GoalStatus.STATUS_ABORTED, True
        if not pts2:
            return self._proactive_recovery_route(ps, blk_d, n_hits, abort_check)
        if not self._proactive_path_clear_or_detour(ps, pts2):
            return None, False
        self._suppress_rejoin_if_needed(ps)
        self.get_logger().info(f"[PROACTIVE_REPLAN] Live LIDAR obstacle ({blk_d:.2f}m ahead, {n_hits} hits) -> curving around ({len(pts2)} pts)")
        return self._send_proactive_pts(ps, pts2, abort_check)

    def _send_proactive_pts(self, ps: dict, pts2: list, abort_check):
        if self._path_send_blocked() or abort_check(): return self._ev_abort_status(), True
        if not self._send_path_ps(pts2, ps): return self._send_fail_status(), True
        old_anchor = ps["progress_anchor"]
        self._reset_after_replan(ps, pts2, False, False, 1.0, 4.5); ps["progress_anchor"] = old_anchor
        return None, True

    def _rejoin_recovery_pts(self, x: float, y: float, yaw: float, ls_xy, allow_nudge: bool):
        pts2 = self._plan_with_recovery(x, y, yaw, allow_goal_nudge=allow_nudge)
        return pts2 if self._edge_detour_ok_or_reject(pts2, x, y, ls_xy, "Rejoin detour exceeds ideal corridor for edge wp") else None

    def _apply_rejoin_if_open(self, ps: dict, pts2: list, now: float, is_ideal: bool = False):
        if pts2 and not self._path_send_blocked() and self._send_path_ps(pts2, ps):
            ps["pts"], ps["pts_is_ideal_line"], ps["last_path_was_rejoin"], ps["last_replan_ts"] = pts2, is_ideal, False, now

    def _rejoin_after_off_path_drift(self, ps: dict, now: float):
        if self._path_send_blocked():
            return
        x, y, yaw, ls_xy = ps["x"], ps["y"], ps["yaw"], ps["ls_xy"]
        pts2 = self._build_stripe_line_path(ls_xy, (x, y)) if (ls_xy and ps["pts_is_ideal_line"]) else []
        is_ideal = bool(pts2)
        if not pts2:
            pts2 = self._rejoin_recovery_pts(x, y, yaw, ls_xy, ps["allow_goal_nudge"])
        self._apply_rejoin_if_open(ps, pts2, now, is_ideal=is_ideal)

    def _ideal_rejoin_kw(self) -> dict:
        return {"live_obs_clearance_m": 0.18} if self.motion_profile == "edge" else {}

    def _apply_ideal_line_rejoin(self, ps: dict, now: float):
        pts2 = self._build_stripe_line_path(ps["ls_xy"], (ps["x"], ps["y"]), **self._ideal_rejoin_kw())
        if not pts2 or self._path_send_blocked():
            ps["last_evt_rejoin_guard"] = now
            return
        if self._send_path_ps(pts2, ps):
            self.get_logger().info("Rejoining ideal edge wall line" if self.motion_profile == "edge" else "Rejoining ideal stripe line")
            ps["pts"], ps["pts_is_ideal_line"], ps["last_path_was_rejoin"], ps["last_replan_ts"] = pts2, True, True, now

    def _maybe_rejoin_ideal_line(self, ps: dict, now: float):
        rx, ry = self.amcl_pose[0], self.amcl_pose[1]
        dist_goal = math.hypot(ps["x"] - rx, ps["y"] - ry)
        dist_pts = self._point_to_polyline_dist(rx, ry, ps["pts"])
        thresh = 0.16 if (self.motion_profile in ("clean", "edge") and ps["pts_is_ideal_line"]) else 0.28
        if dist_pts > thresh:
            self.get_logger().info(f"Off-path drift ({dist_pts:.2f}m > {thresh:.2f}m); proactive rejoin")
            self._rejoin_after_off_path_drift(ps, now)
        elif self._eligible_for_line_rejoin(ps, rx, ry, dist_goal, thresh, now):
            self._apply_ideal_line_rejoin(ps, now)

    @staticmethod
    def _near_detour_anchor(rx: float, ry: float, anchor, now: float, last_ts: float) -> bool:
        return math.hypot(rx - anchor[0], ry - anchor[1]) < 0.20 and (now - last_ts) < 3.0

    def _edge_line_rejoin_due(self, ps: dict, rx: float, ry: float, dist_goal: float, now: float) -> bool:
        if dist_goal <= 0.35 or (now - ps["last_evt_rejoin_guard"]) <= 1.5:
            return False
        if self._near_detour_anchor(rx, ry, ps["detour_anchor_xy"], now, ps["last_replan_ts"]):
            return False
        goal_xy = (ps["x"], ps["y"])
        return self._point_to_polyline_dist(rx, ry, [ps["ls_xy"], goal_xy]) > 0.08 and not self._detour_still_widening(ps["pts"], rx, ry, ps["ls_xy"], goal_xy)

    def _rejoin_suppressed(self, sup, rx: float, ry: float) -> bool:
        return sup is not None and math.hypot(rx - sup[0], ry - sup[1]) < 0.35

    def _clean_line_rejoin_due(self, ps: dict, rx: float, ry: float, dist_goal: float, thresh: float, now: float) -> bool:
        if self.motion_profile != "clean" or ps["recoveries"] != 0 or dist_goal <= 0.65:
            return False
        return (now - ps["last_evt_rejoin_guard"]) > 12.0 and self._point_to_polyline_dist(rx, ry, [ps["ls_xy"], (ps["x"], ps["y"])]) > thresh

    def _eligible_for_line_rejoin(self, ps: dict, rx: float, ry: float, dist_goal: float, thresh: float, now: float) -> bool:
        if not ps["ls_xy"] or ps["pts_is_ideal_line"] or self._rejoin_suppressed(ps["rejoin_suppress_xy"], rx, ry):
            return False
        if self.motion_profile == "edge":
            return self._edge_line_rejoin_due(ps, rx, ry, dist_goal, now)
        return self._clean_line_rejoin_due(ps, rx, ry, dist_goal, thresh, now)
