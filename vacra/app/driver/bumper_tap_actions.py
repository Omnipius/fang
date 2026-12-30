# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Grazing trim, head-on/turret/confirmed-obstacle recovery, and post-bump replanning."""

import math
import time

from action_msgs.msg import GoalStatus

from driver.bumper_context import terrain_hazard_points
from driver.bumper_tap_actions_helpers import (
    append_hazard_entries, clean_wall_front_hit, conf_detour_needed,
    conf_obs_in_pts, default_sf_hold, edge_wall_stop_ok, flat_wall_hold,
    goal_occupied_by_confirmed_obs, grazing_abort_status, grazing_backup_txt, halt_bumper_wheels,
    hazard_turn_sign, is_wall_or_prot, minor_corner_blocked,
    minor_corner_hold_lat, minor_edge_seg_yaw, minor_edge_yaw_hit,
    no_recovery_msg, outer_corner_prot_hold, outer_corner_std_hold,
    pts_hit_conf_eligible, rotate_away_delta, should_build_edge_rejoin,
    side_bump_smin, single_front_free_back, single_front_free_trim,
    single_front_wall_back, single_front_wall_trim, stop_wheels_if_sock,
    wall_prot_hold,
)
from driver.dock_controller_helpers import dock_hazard_active
from driver.geom_utils import wrap_angle


class BumperTapActionsMixin:
    @staticmethod
    def _grazing_front_ok(ctx: dict) -> bool:
        if ctx["front_min"] > (ctx["t_front"] + 0.07):
            return True
        return bool(ctx["is_diff"] and ctx["consec"] <= 2 and ctx["dist_goal"] >= ctx["edge_corner_stop_d"])

    @classmethod
    def _grazing_eligible(cls, ctx: dict) -> bool:
        if ctx["is_snag"] or ctx["is_confirmed_obs"] or (ctx["bmask"] & 48) != 0 or ctx["consec"] > 3:
            return False
        return cls._grazing_front_ok(ctx)

    def _grazing_rel_yaw(self, ctx: dict) -> float:
        bl, ls_xy = ctx["bl"], ctx["ls_xy"]
        if bl["has_wall"]:
            return bl["wall_angle_rad"]
        if ls_xy and math.hypot(ctx["x"] - ls_xy[0], ctx["y"] - ls_xy[1]) > 0.05:
            return wrap_angle(float(self.amcl_pose[2]) - math.atan2(ctx["y"] - ls_xy[1], ctx["x"] - ls_xy[0]))
        return 0.0

    @staticmethod
    def _side_bumper_trim(bmask: int, bl: dict, ctx: dict, eff_rel: float) -> tuple:
        if bmask not in (1, 8):
            return 0.0, 0.0
        s_min = side_bump_smin(bl, ctx["lidar_overshot"])
        into = max(0.0, -eff_rel if bmask == 8 else eff_rel)
        sgn = 1.0 if bmask == 8 else -1.0
        return (max(s_min, min(math.radians(12.0), into + s_min)) * sgn), into

    def _compute_grazing_trim(self, ctx: dict) -> tuple:
        if not self._grazing_eligible(ctx):
            return 0.0, 0.0
        eff_rel = self._grazing_rel_yaw(ctx)
        if ctx["is_diff"] and abs(ctx["fb_side_sign"]) > 1e-9:
            c_min, c_max = self._diff_trim_bounds(ctx)
            into = max(0.0, ctx["fb_side_sign"] * eff_rel)
            return -ctx["fb_side_sign"] * max(c_min, min(c_max, into + c_min)), into
        return self._side_bumper_trim(ctx["bmask"], ctx["bl"], ctx, eff_rel)

    @staticmethod
    def _single_front_trim_bounds(ctx: dict) -> tuple:
        if is_wall_or_prot(ctx):
            return single_front_wall_trim(bool(ctx["on_mapped_wall"]))
        return single_front_free_trim(int(ctx["consec"]))

    @staticmethod
    def _diff_trim_bounds(ctx: dict) -> tuple:
        kind = ctx["fb"]["kind"]
        if kind == "outer_corner":
            return math.radians(6.0), math.radians(10.0)
        if kind == "single_front":
            return BumperTapActionsMixin._single_front_trim_bounds(ctx)
        inv = 1.0 - min(1.0, ctx["diff_ratio"])
        return math.radians(6.0 + 10.0 * inv), math.radians(10.0 + 12.0 * inv)

    @staticmethod
    def _single_front_back_m(ctx: dict, into_wall: float) -> float:
        if is_wall_or_prot(ctx):
            return single_front_wall_back(into_wall)
        return single_front_free_back(int(ctx["consec"]))

    def _grazing_backup_dist(self, ctx: dict, into_wall: float) -> tuple:
        if not ctx["is_diff"]:
            back_m = -min(0.025, ctx["max_back"])
            return back_m, (ctx["consec"] >= 2) and (abs(back_m) >= 0.010)
        kind = ctx["fb"]["kind"]
        if kind == "outer_corner":
            raw_back = 0.022
        elif kind == "single_front":
            raw_back = self._single_front_back_m(ctx, into_wall)
        else:
            raw_back = round(0.022 + 0.038 * (1.0 - min(1.0, ctx["diff_ratio"])), 3)
        back_m = -min(raw_back, ctx["max_back"])
        return back_m, abs(back_m) >= 0.010

    def _outer_corner_hold(self, ctx: dict) -> tuple:
        consec = int(ctx["consec"])
        hold_m, lat_mag = outer_corner_prot_hold(consec, ctx["bl"]) if ctx["wall_low_protrusion"] else outer_corner_std_hold(consec)
        self._maybe_set_edge_hold(hold_m, ctx["wall_low_protrusion"] or ctx["lidar_overshot"])
        return hold_m, lat_mag

    def _lead_lag_hold(self, ctx: dict) -> tuple:
        inv = 1.0 - min(1.0, ctx["diff_ratio"])
        consec = ctx["consec"]
        hold_m = round((0.18 + 0.18 * inv) * (1.0 if consec == 1 else 1.35), 3)
        lat_mag = round((0.025 + 0.045 * inv) * (1.0 if consec == 1 else 1.45), 3)
        if self.motion_profile == "edge" and ctx["lidar_overshot"]:
            self._edge_hold_next_m = hold_m
        return hold_m, lat_mag

    def _grazing_hold_params(self, ctx: dict, dyaw: float) -> tuple:
        if not ctx["is_diff"]:
            return 0.0, 0.0
        kind = ctx["fb"]["kind"]
        if kind == "outer_corner":
            hold_m, lat_mag = self._outer_corner_hold(ctx)
        elif kind == "single_front":
            hold_m, lat_mag = self._single_front_hold(ctx)
        else:
            hold_m, lat_mag = self._lead_lag_hold(ctx)
        return hold_m, (lat_mag if dyaw > 0.0 else -lat_mag)

    def _single_front_low_prot_hold(self, consec: int, bl: dict) -> tuple:
        gap_lat = (bl["wall_gap_m"] + 0.020) if bl["has_wall"] else 0.045
        hold_m, lat_mag = (0.32 if consec == 1 else 0.45), min(0.075, max(0.035, gap_lat))
        self._maybe_set_edge_hold(hold_m, True)
        return hold_m, lat_mag

    def _single_front_hold(self, ctx: dict) -> tuple:
        consec = int(ctx["consec"])
        if ctx["wall_low_protrusion"]:
            return self._single_front_low_prot_hold(consec, ctx["bl"])
        if ctx["is_flat_wall"]:
            return flat_wall_hold(consec)
        if ctx["is_wall_prot"]:
            return wall_prot_hold(consec)
        hold_m, lat_mag = default_sf_hold(consec)
        self._maybe_set_edge_hold(hold_m, ctx["lidar_overshot"])
        return hold_m, lat_mag

    def _maybe_set_edge_hold(self, hold_m: float, active: bool):
        if active and self.motion_profile == "edge":
            self._edge_hold_next_m = hold_m

    def _recovery_aborted(self) -> bool:
        ce = getattr(self, "goal_cancel_ev", None)
        return (not getattr(self, "engaged", True)) or dock_hazard_active(self) or bool(ce is not None and ce.is_set())

    def _wait_raw_backup(self, back_m: float) -> bool:
        self.move_done_ev.clear()
        self.stalled_ev.clear()
        self.snag_ev.clear()
        self._send_move_m(back_m, 0.06)
        res = self._wait_motion_ev(self.move_done_ev, 3.5)
        if res == "snag":
            self._last_recovery_snag = True
        return res not in ("cancelled", "fault", "snag") and not self._recovery_aborted()

    def _back_and_rotate(self, back_m: float, do_backup: bool, dyaw: float, rot_timeout: float = 4.5):
        if self._recovery_aborted():
            return
        if do_backup and not self._wait_raw_backup(back_m):
            return
        self.rotate_done_ev.clear()
        self.stalled_ev.clear()
        self.snag_ev.clear()
        self.bumper_ev.clear()
        self._send_line(f"#ROTATE_REL {dyaw:.4f}")
        if self._wait_motion_ev(self.rotate_done_ev, rot_timeout, stop_on_bumper=True) == "snag":
            self._last_recovery_snag = True

    def _check_edge_detour(self, pts2: list, ctx: dict, tag: str):
        if self.motion_profile == "edge" and not self._edge_detour_acceptable(pts2, (self.amcl_pose[0], self.amcl_pose[1]), (ctx["x"], ctx["y"]), ctx["ls_xy"]):
            self.get_logger().info(f"[EDGE_DETOUR_WIDE] {tag} ({ctx['x']:.2f},{ctx['y']:.2f}); keeping original wp")

    @staticmethod
    def _replan_ideal_flag(pts2: list, pts2_ideal) -> bool:
        if pts2_ideal is None:
            return bool(pts2)
        return bool(pts2_ideal and pts2)

    def _replan_after_bump(self, ctx: dict, pts2: list, tag: str, pts2_ideal: bool = None) -> tuple:
        ideal = self._replan_ideal_flag(pts2, pts2_ideal)
        pts2 = pts2 or self._plan_with_recovery(ctx["x"], ctx["y"], ctx["yaw"], allow_goal_nudge=ctx["allow_goal_nudge"])
        if not pts2:
            halt_bumper_wheels(self, False)
            self.last_error = no_recovery_msg(tag)
            return (GoalStatus.STATUS_ABORTED, None, False)
        if not ideal:
            self._check_edge_detour(pts2, ctx, tag)
        return (None, pts2, ideal)

    def _grazing_tag(self, ctx: dict) -> str:
        if not ctx["is_diff"]:
            return "[BUMPER_SIDE]"
        return "[BUMPER_LOW_OBS]" if ctx["lidar_overshot"] else "[BUMPER_CORNER]"

    def _grazing_rejoin_pts(self, ctx: dict, dyaw: float) -> list:
        if ctx["ls_xy"]:
            return self._build_stripe_line_path(ctx["ls_xy"], (ctx["x"], ctx["y"]), *self._grazing_hold_params(ctx, dyaw))
        return []

    def _exec_grazing_nudge(self, ctx: dict, dyaw: float, into_wall: float, abort_check) -> tuple:
        back_m, do_backup = self._grazing_backup_dist(ctx, into_wall)
        self.get_logger().info(f"{self._grazing_tag(ctx)} mask={ctx['bmask']} consec={ctx['consec']} front={ctx['front_min']:.2f}m {ctx['lds_summary']} -> {grazing_backup_txt(do_backup, back_m)}trim {math.degrees(dyaw):+.1f}deg")
        self._back_and_rotate(back_m, do_backup, dyaw)
        if abort_check():
            haz = dock_hazard_active(self)
            halt_bumper_wheels(self, haz)
            return (grazing_abort_status(haz or not getattr(self, "engaged", True)), None, False)
        self._wait_fresh_scan(timeout=1.5)
        if ctx["lidar_overshot"]:
            time.sleep(0.35)
        return self._replan_after_bump(ctx, self._grazing_rejoin_pts(ctx, dyaw), "Bumper grazing detour exceeds ideal corridor for edge wp")

    @staticmethod
    def _clean_wall_stop_reached(ctx: dict) -> bool:
        if ctx.get("ls_xy") is None or ctx.get("lidar_overshot") or not clean_wall_front_hit(int(ctx.get("bmask", 0))):
            return False
        return bool(ctx["dist_goal"] < 0.18 and 0.0 < ctx["front_min"] <= (ctx["t_front"] + 0.12))

    def _bumper_wall_stop_reached(self, ctx: dict) -> bool:
        if ctx["is_snag"] or ctx["has_yaw"]:
            return False
        if self.motion_profile == "clean":
            return self._clean_wall_stop_reached(ctx)
        return self.motion_profile == "edge" and edge_wall_stop_ok(ctx)

    def _send_back_wait(self, dist_m: float, timeout_s: float = 3.5) -> bool:
        if self._recovery_aborted():
            return False
        if dist_m >= 0.010:
            self.move_done_ev.clear()
            self.stalled_ev.clear()
            self.snag_ev.clear()
            self._send_move_m(-dist_m, 0.06)
            res = self._wait_motion_ev(self.move_done_ev, timeout_s)
            if res == "snag":
                self._last_recovery_snag = True
            return res not in ("cancelled", "fault", "snag") and not self._recovery_aborted()
        return True

    def _exec_turret_action(self, ctx: dict) -> tuple:
        bmask, consec = ctx["bmask"], ctx["consec"]
        b_dist = min(0.080, ctx["max_back"])
        self.get_logger().info(f"[BUMPER_TURRET] Overhang bump (mask={bmask}, consec={consec}, {ctx['lds_summary']}) -> backing {int(round(b_dist*1000))}mm")
        if not ctx["is_confirmed_obs"]:
            self._record_bumper_obstacle(bmask, confirmed=False)
        self._send_back_wait(b_dist)
        self._clear_costmaps(keep_bumpers=True)
        return True, False, 0.0, 0.0

    def _exec_headon_action(self, ctx: dict) -> tuple:
        bmask, consec = ctx["bmask"], ctx["consec"]
        b_dist = min(0.060, ctx["max_back"])
        self.get_logger().info(f"[BUMPER_HEADON] Head-on bump (mask={bmask}, consec={consec}, front={ctx['front_min']:.2f}m, {ctx['lds_summary']}) -> backing {int(round(b_dist*1000))}mm")
        if not ctx["lidar_overshot"]:
            self._record_bumper_obstacle(bmask, confirmed=False)
        if self.motion_profile == "edge":
            self._edge_hold_next_m = 0.30
        self._escape_open_space(prefer_back=True) if consec >= 3 else self._send_back_wait(b_dist, 3.0)
        self._clear_costmaps(keep_bumpers=True)
        return True, False, 0.0, 0.0

    def _non_grazing_kinds(self, ctx: dict) -> tuple:
        is_turret = (not ctx["is_snag"]) and bool(ctx["bmask"] & 48)
        is_headon = (not ctx["is_snag"]) and ctx["is_center"] and (not ctx["is_confirmed_obs"]) and (not is_turret)
        return is_turret, is_headon

    def _maybe_record_non_grazing(self, ctx: dict, force_nav2: bool):
        if ctx["is_snag"] or force_nav2 or self.motion_profile == "edge":
            return
        if ctx["front_min"] > (ctx["t_front"] + 0.06):
            self._record_bumper_obstacle(ctx["bmask"])

    def _fallback_non_grazing_escape(self, ctx: dict) -> tuple:
        if (not ctx["is_snag"]) and self.motion_profile == "edge":
            self._record_bumper_obstacle(ctx["bmask"])
        self._escape_open_space(prefer_back=True)
        self._clear_costmaps(keep_bumpers=True)
        return True, False, 0.0, 0.0

    def _record_terrain_hazard_obs(self):
        from chassis_geom import chassis_front_x_m
        ahead_m = chassis_front_x_m(getattr(self, "kinematics", None)) + 0.025
        pts = terrain_hazard_points(float(self.amcl_pose[0]), float(self.amcl_pose[1]), float(self.amcl_pose[2]), ahead_m=ahead_m)
        now_h = time.monotonic()
        lock = getattr(self, "_bumper_lock", None)
        if lock is not None:
            with lock:
                self._append_hazard_pts(now_h, pts)
        else:
            self._append_hazard_pts(now_h, pts)
        if hasattr(self, "_stamp_confirmed_obstacle_to_live_env"):
            self._stamp_confirmed_obstacle_to_live_env(pts)
        if hasattr(self, "_publish_bumper_cloud"):
            self._publish_bumper_cloud()

    def _append_hazard_pts(self, now_h: float, pts: list):
        conf, hits = list(getattr(self, "_confirmed_obstacles", [])), list(getattr(self, "_bumper_hits", []))
        append_hazard_entries(conf, hits, now_h, pts)
        self._confirmed_obstacles, self._bumper_hits = conf, hits

    def _hazard_single_step(self, max_back: float):
        b_dist = min(0.16, max_back)
        if b_dist >= 0.02 and not self._send_back_wait(b_dist, 4.0):
            return
        if self._recovery_aborted():
            return
        turn_sign = hazard_turn_sign(self, self.last_ranges)
        self.rotate_done_ev.clear()
        self.stalled_ev.clear()
        self.snag_ev.clear()
        self.bumper_ev.clear()
        self._send_line(f"#ROTATE_REL {math.radians(25.0 * turn_sign):.4f}")
        if self._wait_motion_ev(self.rotate_done_ev, 4.5, stop_on_bumper=True) == "snag":
            self._last_recovery_snag = True

    def _exec_terrain_hazard_action(self, ctx: dict) -> tuple:
        self.get_logger().info(f"[TERRAIN_HAZARD_ESCAPE] Backing off terrain hazard/snag (consec={ctx['consec']}) & marking obstacle")
        self._record_terrain_hazard_obs()
        self._maybe_set_edge_hold(0.40, True)
        self._escape_open_space(prefer_back=True) if ctx["consec"] >= 2 else self._hazard_single_step(ctx["max_back"])
        self._clear_costmaps(keep_bumpers=True)
        return True, False, 0.0, 0.0

    def _dispatch_non_grazing(self, ctx: dict, is_turret: bool, is_headon: bool) -> tuple:
        if is_turret:
            return self._exec_turret_action(ctx)
        if is_headon:
            return self._exec_headon_action(ctx)
        if ctx["is_confirmed_obs"]:
            return self._exec_confirmed_obs_action(ctx)
        return self._exec_minor_corner_or_back(ctx) if ctx["consec"] <= 2 else self._fallback_non_grazing_escape(ctx)

    def _exec_non_grazing_action(self, ctx: dict) -> tuple:
        if ctx["is_snag"]:
            return self._exec_terrain_hazard_action(ctx)
        is_turret, is_headon = self._non_grazing_kinds(ctx)
        self._maybe_record_non_grazing(ctx, ctx["is_confirmed_obs"] or is_turret or is_headon)
        return self._dispatch_non_grazing(ctx, is_turret, is_headon)

    def _rotate_away_front_bump(self, bmask: int):
        if (bmask & 6) not in (2, 4) or self._recovery_aborted():
            return
        self.rotate_done_ev.clear()
        self.stalled_ev.clear()
        self.snag_ev.clear()
        self.bumper_ev.clear()
        self._send_line(f"#ROTATE_REL {rotate_away_delta(bmask):.4f}")
        if self._wait_motion_ev(self.rotate_done_ev, 4.5, stop_on_bumper=True) == "snag":
            self._last_recovery_snag = True

    def _exec_confirmed_obs_action(self, ctx: dict) -> tuple:
        bmask, consec = ctx["bmask"], ctx["consec"]
        b_dist = min(0.065 if consec == 1 else 0.095, ctx["max_back"])
        self._maybe_set_edge_hold(0.38, True)
        if conf_detour_needed(ctx, self.motion_profile):
            self.get_logger().info(f"[CONFIRMED_OBSTACLE_DETOUR] Persistent confirmed obstacle (consec={consec}) -> escaping & replanning to ({ctx['x']:.2f},{ctx['y']:.2f})")
            self._escape_open_space(prefer_back=True)
        elif self._send_back_wait(b_dist):
            self._rotate_away_front_bump(bmask)
        self._clear_costmaps(keep_bumpers=True)
        return True, False, 0.0, 0.0

    def _edge_minor_angled(self, ctx: dict) -> bool:
        rel_yaw = minor_edge_seg_yaw(ctx["ls_xy"], ctx, float(self.amcl_pose[2]), wrap_angle)
        return minor_edge_yaw_hit(int(ctx["bmask"]), rel_yaw)

    def _is_edge_minor_corner(self, ctx: dict) -> bool:
        if minor_corner_blocked(ctx, self.motion_profile) or (ctx["bmask"] & 6) not in (2, 4):
            return False
        return ctx["consec"] >= 2 or self._edge_minor_angled(ctx)

    def _exec_edge_minor_corner(self, ctx: dict) -> tuple:
        bmask, consec = ctx["bmask"], int(ctx["consec"])
        b_dist = min(0.045, ctx["max_back"])
        dyaw_c = math.radians(16.0 if (bmask & 12) else -16.0)
        self.get_logger().info(f"[BUMPER_EDGE_CORNER] mask={bmask} consec={consec} -> back {int(round(b_dist*1000))}mm & trim {math.degrees(dyaw_c):+.1f}deg")
        self._back_and_rotate(-b_dist, b_dist >= 0.010, dyaw_c, rot_timeout=4.0)
        hold_m, lat_m = minor_corner_hold_lat(consec, dyaw_c)
        self._edge_hold_next_m = hold_m
        return False, True, hold_m, lat_m

    def _exec_minor_corner_or_back(self, ctx: dict) -> tuple:
        if self._is_edge_minor_corner(ctx):
            return self._exec_edge_minor_corner(ctx)
        self._send_back_wait(min(0.030, ctx["max_back"]), 3.0)
        return False, False, 0.0, 0.0

    def _pts_hit_confirmed_obs(self, ctx: dict, pts2: list) -> bool:
        if not pts_hit_conf_eligible(ctx, self.motion_profile, pts2) or ctx["conf_cx"] is None:
            return False
        return conf_obs_in_pts(pts2, float(ctx["conf_cx"]), float(ctx["conf_cy"]))

    def _post_bump_rejoin_pts(self, ctx: dict, force_nav2: bool, ec_handled: bool, ec_hold: float, ec_lat: float) -> list:
        x, y, ls_xy = ctx["x"], ctx["y"], ctx["ls_xy"]
        if ec_handled and ls_xy:
            return self._build_stripe_line_path(ls_xy, (x, y), hold_offset_m=ec_hold, lateral_shift_m=ec_lat)
        return self._build_stripe_line_path(ls_xy, (x, y)) if should_build_edge_rejoin(ls_xy, self.motion_profile, force_nav2) else []

    def _resolve_post_bump_pts(self, ctx: dict, pts2: list, pts2_ideal: bool) -> tuple:
        if not pts2:
            pts2 = self._plan_with_recovery(ctx["x"], ctx["y"], ctx["yaw"], allow_goal_nudge=ctx["allow_goal_nudge"])
        if not self._pts_hit_confirmed_obs(ctx, pts2):
            return pts2, pts2_ideal
        if pts2_ideal:
            return self._plan_with_recovery(ctx["x"], ctx["y"], ctx["yaw"], allow_goal_nudge=ctx["allow_goal_nudge"]), False
        self.get_logger().info(f"[CONFIRMED_OBSTACLE_RETRY] Nav2 path passes near confirmed obstacle ({ctx['conf_cx']:.2f},{ctx['conf_cy']:.2f}); keeping original wp ({ctx['x']:.2f},{ctx['y']:.2f})")
        return pts2, False

    def _abort_confirmed_obs_goal(self, ctx: dict) -> tuple:
        halt_bumper_wheels(self, False)
        gx, gy = float(ctx["x"]), float(ctx["y"])
        self.last_error = f"Target ({gx:.2f}, {gy:.2f}) occupied on live map by confirmed obstacle"
        self.get_logger().info(f"[CONFIRMED_OBSTACLE_GOAL_BLOCKED] Edge goal ({gx:.2f},{gy:.2f}) occupied by confirmed obstacle ({ctx['conf_cx']:.2f},{ctx['conf_cy']:.2f}) -> handing back to live edge replanner")
        return (GoalStatus.STATUS_ABORTED, None, False)

    def _post_non_grazing_replan(self, ctx: dict, force_nav2: bool, ec_handled: bool, ec_hold: float, ec_lat: float) -> tuple:
        if goal_occupied_by_confirmed_obs(ctx, self.motion_profile):
            return self._abort_confirmed_obs_goal(ctx)
        rejoin_pts = self._post_bump_rejoin_pts(ctx, force_nav2, ec_handled, ec_hold, ec_lat)
        pts2, pts2_ideal = self._resolve_post_bump_pts(ctx, rejoin_pts, bool(rejoin_pts))
        return self._replan_after_bump(ctx, pts2, "Collision detour exceeds ideal corridor for edge wp", pts2_ideal=pts2_ideal)

    def _exec_non_grazing_recovery(self, ctx: dict, abort_check) -> tuple:
        self._last_recovery_snag = False
        force_nav2, ec_handled, ec_hold, ec_lat = self._exec_non_grazing_action(ctx)
        if abort_check():
            haz = dock_hazard_active(self)
            halt_bumper_wheels(self, haz)
            return (grazing_abort_status(haz or not getattr(self, "engaged", True)), None, False)
        if not (ctx.get("is_snag") or self._last_recovery_snag):
            stop_wheels_if_sock(self)
        self._wait_fresh_scan(timeout=3.5)
        self._auto_relocalize_if_drifted(force_global=False, allow_wide=False, allow_full_yaw=False)
        return self._post_non_grazing_replan(ctx, force_nav2, ec_handled, ec_hold, ec_lat)
