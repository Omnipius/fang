# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""LIDAR-validated bumper contact analysis, detour acceptance, and bumper tap handler."""

import math
import os
import time

from action_msgs.msg import GoalStatus

from driver.bumper_context import (
    clear_leg_patch,
    compute_wall_nudge_candidate,
    expand_leg_stamp_points,
    filter_clearable_old_corners,
    fit_rigid_furniture_pose,
    lidar_hits_near_point,
    load_known_leg_points,
    nearest_known_leg_info,
    nearest_wall_info,
    ray_clears_point,
    update_session_legs_cache,
)
from driver.geom_utils import wrap_angle
from map_layers import nearest_feature


class BumperRecoveryMixin:
    @staticmethod
    def _min_lidar_sector(ranges: list, deg_lo: int, deg_hi: int) -> float:
        vals = [ranges[d % 360] for d in range(deg_lo, deg_hi + 1) if math.isfinite(ranges[d % 360]) and 0.14 < ranges[d % 360] <= 5.05]
        return min(vals) if vals else 9.9

    @staticmethod
    def _collect_side_pts(ranges: list, deg_range, side_sign: int, lx_off: float, d_half_w: float) -> list:
        pts = []
        for d in deg_range:
            dd = d % 360
            if (248 <= dd <= 258) or (294 <= dd <= 302):
                continue
            r = ranges[dd]
            if not (math.isfinite(r) and 0.14 < r <= 5.05):
                continue
            px, s_py = r * math.cos(math.radians(d)) + lx_off, side_sign * r * math.sin(math.radians(d))
            if -0.20 <= px <= 0.26 and (d_half_w - 0.02) <= s_py <= (d_half_w + 0.28):
                pts.append((px, s_py))
        return pts

    @staticmethod
    def _ols_inliers(pts_side: list):
        if len(pts_side) < 4:
            return []
        med_y = sorted(p[1] for p in pts_side)[len(pts_side) // 2]
        inliers = [p for p in pts_side if abs(p[1] - med_y) <= 0.05]
        return inliers if (len(inliers) >= 4 and (max(p[0] for p in inliers) - min(p[0] for p in inliers)) >= 0.14) else []

    @classmethod
    def _ols_side_wall(cls, pts_side: list):
        inliers = cls._ols_inliers(pts_side)
        if not inliers:
            return None
        mean_x = sum(p[0] for p in inliers) / len(inliers)
        mean_y = sum(p[1] for p in inliers) / len(inliers)
        sxx = sum((p[0] - mean_x) ** 2 for p in inliers)
        if sxx <= 0.004:
            return None
        slope = sum((p[0] - mean_x) * (p[1] - mean_y) for p in inliers) / sxx
        ry0 = mean_y - slope * mean_x
        rms = math.sqrt(sum((p[1] - (ry0 + slope * p[0])) ** 2 for p in inliers) / len(inliers))
        return None if rms > 0.028 else (slope, ry0)

    @staticmethod
    def _fit_side_wall_line(ranges: list, side_sign: int, lx_off: float, d_half_w: float, d_front_x: float, t_front: float):
        deg_range = range(245, 336) if side_sign < 0 else range(25, 116)
        fit = BumperRecoveryMixin._ols_side_wall(BumperRecoveryMixin._collect_side_pts(ranges, deg_range, side_sign, lx_off, d_half_w))
        if fit is None:
            return False, 0.0, 9.9, False
        slope, ry0 = fit
        fit_th = math.atan(slope)
        wall_gap = max(0.0, min(ry0, ry0 + slope * d_front_x) * math.cos(fit_th) - d_half_w)
        protrusion = BumperRecoveryMixin._has_side_protrusion(ranges, deg_range, side_sign, lx_off, d_half_w, d_front_x, ry0, slope)
        return True, (fit_th if side_sign < 0 else -fit_th), wall_gap, protrusion

    @staticmethod
    def _has_side_protrusion(ranges: list, deg_range, side_sign: int, lx_off: float, d_half_w: float, d_front_x: float, ry0: float, slope: float) -> bool:
        for d in deg_range:
            dd = d % 360
            if (248 <= dd <= 258) or (294 <= dd <= 302):
                continue
            r = ranges[dd]
            if not (math.isfinite(r) and 0.14 < r <= 5.05):
                continue
            px, s_py = r * math.cos(math.radians(d)) + lx_off, side_sign * r * math.sin(math.radians(d))
            if 0.08 <= px <= (d_front_x + 0.14) and (d_half_w - 0.055) <= s_py <= (d_half_w + 0.030) and s_py < (ry0 + slope * px) - 0.018:
                return True
        return False

    @classmethod
    def _bump_sector_min(cls, ranges: list, bmask: int, side_sign: int) -> float:
        is_fc = bool(bmask & 6) and ((bmask & 6) != 6)
        if side_sign < 0:
            return cls._min_lidar_sector(ranges, -55, -15) if is_fc else cls._min_lidar_sector(ranges, -115, -55)
        if side_sign > 0:
            return cls._min_lidar_sector(ranges, 15, 55) if is_fc else cls._min_lidar_sector(ranges, 55, 115)
        return 9.9

    def _analyze_bumper_lidar(self, ranges: list, bmask: int) -> dict:
        """Validate bumper contact geometry against the live 360-deg LIDAR scan."""
        t_front = float(self.kinematics.get("turret_to_front_m", 0.2454))
        t_rear = float(self.kinematics.get("turret_to_rear_m", 0.0907))
        d_half_w = float(self.kinematics.get("d_half_w", 0.1680))
        d_front_x = float(self.kinematics.get("d_front_x", 0.1525))
        lx_off = float(self.kinematics.get("laser_x_offset", -0.0929))
        front_min, rear_min = self._min_lidar_sector(ranges, -18, 18), self._min_lidar_sector(ranges, 155, 205)
        side_sign = -1 if (bool(bmask & 12) and not (bmask & 3)) else (1 if (bool(bmask & 3) and not (bmask & 12)) else 0)
        bump_sec = self._bump_sector_min(ranges, bmask, side_sign)
        has_wall, wall_ang, wall_gap, protrusion = (
            self._fit_side_wall_line(ranges, side_sign, lx_off, d_half_w, d_front_x, t_front)
            if side_sign != 0 else (False, 0.0, 9.9, False)
        )
        protrusion = protrusion or (not has_wall and bump_sec <= (t_front + 0.06))
        return {
            "front_min": front_min, "rear_min": rear_min,
            "max_safe_back_m": max(0.0, rear_min - t_rear - 0.030),
            "side_sign": side_sign, "bump_sector_min": bump_sec,
            "has_wall": has_wall, "wall_angle_rad": wall_ang,
            "wall_gap_m": wall_gap, "protrusion": protrusion,
        }

    def _edge_detour_acceptable(self, pts2: list, cur_xy: tuple, goal_xy: tuple, ls_xy: tuple = None, max_dev_m: float = 1.15, max_len_floor: float = 2.60) -> bool:
        """Keep edge-mode Nav2 detours tightly bounded near the wall line; skip single <=1m wp instead of wandering."""
        if not pts2:
            return False
        straight_d = math.hypot(goal_xy[0] - cur_xy[0], goal_xy[1] - cur_xy[1])
        detour_len = sum(math.hypot(float(b[0]) - float(a[0]), float(b[1]) - float(a[1])) for a, b in zip(pts2[:-1], pts2[1:]))
        max_chord_dev = max((self._point_to_polyline_dist(float(px), float(py), [cur_xy, goal_xy]) for px, py in pts2), default=0.0)
        dev_ok = max_chord_dev <= float(max_dev_m)
        if ls_xy is not None:
            seg_dx, seg_dy = float(goal_xy[0]) - float(ls_xy[0]), float(goal_xy[1]) - float(ls_xy[1])
            seg_l = math.hypot(seg_dx, seg_dy)
            if seg_l > 0.05:
                ux, uy = seg_dx / seg_l, seg_dy / seg_l
                perp = lambda pt: abs((float(pt[0]) - float(ls_xy[0])) * (-uy) + (float(pt[1]) - float(ls_xy[1])) * ux)
                cur_perp, end_perp = perp(cur_xy), perp(pts2[-1])
                extra = 0.45 if (cur_perp > 0.25 and end_perp <= 0.15) else 0.25
                dev_ok = dev_ok and (max((perp(p) for p in pts2), default=0.0) <= max(float(max_dev_m), cur_perp + extra))
        return detour_len <= max(float(max_len_floor), 1.65 * straight_d + 0.45) and dev_ok

    def _resolve_struct_dmap(self, smap: dict):
        dm = getattr(self, "_env_struct_dist_map", None)
        if dm is not None and dm.shape == (int(smap["h"]), int(smap["w"])):
            return dm
        return smap.get("dist_map")

    def _bumper_on_mapped_wall(self, bmask: int, is_snag: bool, is_center_frontal: bool) -> bool:
        if is_snag or bmask == 0 or is_center_frontal or self.motion_profile != "edge":
            return False
        smap = self._load_static_map()
        dm = self._resolve_struct_dmap(smap) if smap is not None else None
        if dm is None:
            return False
        hb, wb = int(smap["h"]), int(smap["w"])
        res, ox, oy = float(smap["res"]), float(smap["ox"]), float(smap["oy"])
        for cpx, cpy in self._bumper_contact_points(bmask):
            rr, cc = (hb - 1) - int(round((cpy - oy) / res)), int(round((cpx - ox) / res))
            if 0 <= rr < hb and 0 <= cc < wb and float(dm[rr, cc]) <= 0.15:
                return True
        return False

    def _tap_qualifies_for_confirm(self, ctx: dict) -> bool:
        bmask = ctx["bmask"]
        if ctx["is_snag"] or bmask == 0:
            return False
        if ctx["front_min"] > (ctx["t_front"] + 0.07) or ctx["consec"] >= 3:
            return True
        return (not ctx["on_mapped_wall"]) and bool(bmask & 6) and math.hypot(ctx["x"] - self.amcl_pose[0], ctx["y"] - self.amcl_pose[1]) >= 0.28

    def _known_overhang_near_tap(self, bmask: int) -> bool:
        feats = getattr(self, "_sensor_features", None)
        cpts = self._bumper_contact_points(bmask) if feats else []
        if not cpts:
            return False
        cx, cy = sum(p[0] for p in cpts) / len(cpts), sum(p[1] for p in cpts) / len(cpts)
        return nearest_feature(feats, cx, cy, "bumper_overhang", 0.15) is not None

    def _tap_recurring_threshold(self, ctx: dict) -> int:
        if self._known_overhang_near_tap(ctx["bmask"]):
            return 1
        if ctx["on_mapped_wall"]:
            return 5
        bl, lidar_over = ctx["bl"], ctx["lidar_overshot"]
        wall_like = bl["has_wall"] and not bl["protrusion"]
        if (not lidar_over) and self.motion_profile == "edge" and wall_like and (ctx["bmask"] & 6) != 6:
            return 4
        return 2 if (lidar_over or (ctx["bmask"] & 6)) else 3

    def _count_local_taps(self, cx: float, cy: float, bmask: int, ctx: dict) -> int:
        now_tap = time.monotonic()
        log = [(ts, tx, ty, ifr) for ts, tx, ty, ifr in getattr(self, "_recent_tap_log", []) if (now_tap - ts) <= 180.0]
        log.append((now_tap, cx, cy, bool(bmask & 6)))
        self._recent_tap_log = log
        prox_r = 0.55 if ctx["lidar_overshot"] else 0.28
        force_count = ctx["front_min"] > (ctx["t_front"] + 0.07) or ctx["consec"] >= 3
        return sum(1 for _, tx, ty, ifr in log if math.hypot(tx - cx, ty - cy) <= prox_r and (force_count or ifr))

    def _get_known_legs_and_outlines(self, smap: dict) -> tuple:
        if smap is None:
            return None, []
        map_pgm = smap.get("pgm_path") or getattr(self, "map_pgm_path", None) or "/data/maps/map.pgm"
        disp_pgm = os.path.join(os.path.dirname(map_pgm), "map_display.pgm")
        try:
            mt_m = os.path.getmtime(map_pgm) if os.path.exists(map_pgm) else 0.0
            mt_d = os.path.getmtime(disp_pgm) if os.path.exists(disp_pgm) else 0.0
        except OSError:
            mt_m = mt_d = 0.0
        key = (map_pgm, mt_m, mt_d)
        if getattr(self, "_known_legs_cache_key", None) == key:
            return self._known_legs_cache
        data = load_known_leg_points(map_pgm, disp_pgm, smap)
        self._known_legs_cache_key = key
        self._known_legs_cache = data
        return data

    def _contact_centroid(self, bmask: int):
        cpts = self._bumper_contact_points(bmask)
        if not cpts:
            return None
        return (sum(p[0] for p in cpts) / len(cpts), sum(p[1] for p in cpts) / len(cpts))

    def _contact_wall_info(self, bmask: int, smap: dict) -> tuple:
        if smap is None or bmask == 0:
            return 9.9, None
        cxy = self._contact_centroid(bmask)
        if cxy is None:
            return 9.9, None
        return nearest_wall_info(cxy[0], cxy[1], self._resolve_struct_dmap(smap), smap)

    def _nudge_pose_free_and_valid(self, smap: dict, lidar_smap: dict, rel_x, rel_y, cur_x, cur_y, cur_yaw, nx, ny) -> tuple:
        hb, wb = int(smap["h"]), int(smap["w"])
        res, ox, oy = float(smap["res"]), float(smap["ox"]), float(smap["oy"])
        rr, cc = (hb - 1) - int(round((ny - oy) / res)), int(round((nx - ox) / res))
        if not (0 <= rr < hb and 0 <= cc < wb and bool(smap["free"][rr, cc]) and float(smap["dist_map"][rr, cc]) >= 0.14):
            return False, 0.0, 0.0
        cur_err, _, cur_inl = self._chamfer_eval_stats(lidar_smap, rel_x, rel_y, cur_x, cur_y, cur_yaw)
        new_err, _, new_inl = self._chamfer_eval_stats(lidar_smap, rel_x, rel_y, nx, ny, cur_yaw)
        err_ok = (new_err <= cur_err) if cur_err <= 0.04 else (new_err <= cur_err + 0.002)
        ok = err_ok and new_err <= 0.065 and new_inl >= max(0.45, cur_inl - 0.02)
        return ok, cur_err, new_err

    def _snapshot_nudge_scan(self):
        from contextlib import nullcontext
        with (getattr(self, "_loc_lock", None) or nullcontext()):
            with (getattr(self, "_chamfer_lock", None) or nullcontext()):
                ranges = list(getattr(self, "last_ranges", []) or [])
                raw_odom = getattr(self, "_last_scan_odom", None)
        if raw_odom is not None and hasattr(self, "_validated_scan_odom"):
            valid_odom = self._validated_scan_odom(raw_odom)
            if valid_odom is None:
                return None, None
            return ranges, valid_odom
        return ranges, raw_odom

    def _nudge_ready(self, smap: dict) -> bool:
        if smap is None or not (hasattr(self, "_extract_chamfer_pts") and hasattr(self, "_chamfer_eval_stats")):
            return False
        return not (hasattr(self, "_scan_too_stale_for_reloc") and self._scan_too_stale_for_reloc(False))

    def _apply_wall_nudge_pose(self, cur_x, cur_y, cur_yaw, nx, ny, scan_odom, wall_dist_m, cur_err, new_err):
        kw = {"ox": scan_odom[0], "oy": scan_odom[1], "oth": scan_odom[2]} if (scan_odom is not None and len(scan_odom) >= 3) else {}
        self._set_map_pose(nx, ny, cur_yaw, is_pose_fix=True, **kw)
        if hasattr(self, "_clear_costmaps"):
            self._clear_costmaps()
        self.get_logger().info(f"[BUMPER_LOC_FIX] Wall tap nudge ({cur_x:.3f},{cur_y:.3f})->({nx:.3f},{ny:.3f}) wall_d={wall_dist_m*100:.1f}cm err={cur_err:.3f}->{new_err:.3f}m")

    def _try_wall_bumper_pose_nudge(self, smap: dict, wall_vec, wall_dist_m: float) -> bool:
        if not self._nudge_ready(smap):
            return False
        cur_x, cur_y, cur_yaw = float(self.amcl_pose[0]), float(self.amcl_pose[1]), float(self.amcl_pose[2])
        cand = compute_wall_nudge_candidate(cur_x, cur_y, cur_yaw, wall_vec, wall_dist_m)
        if cand is None:
            return False
        ranges, scan_odom = self._snapshot_nudge_scan()
        if not ranges:
            return False
        lx_off, ly_off = self._laser_offset()
        rel_x, rel_y = self._extract_chamfer_pts(ranges, laser_x=lx_off, laser_y=ly_off)
        if len(rel_x) < 15:
            return False
        lidar_smap = self._load_lidar_map() if hasattr(self, "_load_lidar_map") else smap
        ok, cur_err, new_err = self._nudge_pose_free_and_valid(smap, lidar_smap, rel_x, rel_y, cur_x, cur_y, cur_yaw, cand[0], cand[1])
        if not ok:
            return False
        self._apply_wall_nudge_pose(cur_x, cur_y, cur_yaw, cand[0], cand[1], scan_odom, wall_dist_m, cur_err, new_err)
        return True

    def _ensure_leg_cleared_mask(self, h: int, w: int):
        import numpy as np
        leg_clr = getattr(self, "_env_leg_cleared_mask", None)
        if leg_clr is None or leg_clr.shape != (h, w):
            leg_clr = np.zeros((h, w), dtype=bool)
            self._env_leg_cleared_mask = leg_clr
        return leg_clr

    def _sync_live_env_now(self):
        yml_p = self._env_yaml_path() if hasattr(self, "_env_yaml_path") else None
        if yml_p and os.path.exists(yml_p) and hasattr(self, "_sync_nav2_live_map_async"):
            self._sync_nav2_live_map_async(yml_p, force=True)

    def _clear_ephemeral_moved_legs(self, leg_xys: list):
        smap = self._load_static_map()
        lo = getattr(self, "_env_log_odds", None)
        if smap is None or lo is None or not leg_xys:
            return
        from contextlib import nullcontext
        with (getattr(self, "_env_lock", None) or nullcontext()):
            leg_clr = self._ensure_leg_cleared_mask(int(smap["h"]), int(smap["w"]))
            for lxy in leg_xys:
                clear_leg_patch(lo, leg_clr, getattr(self, "_env_bumper_pinned", None), getattr(self, "_env_structural_mask", None), smap, lxy)
            if hasattr(self, "_compute_live_env_masks"):
                self._env_added_mask, self._env_cleared_mask = self._compute_live_env_masks(smap["free"])
            if hasattr(self, "_persist_live_env_unlocked"):
                self._persist_live_env_unlocked(smap)
            self._live_env_version = int(getattr(self, "_live_env_version", 0)) + 1
        self._sync_live_env_now()

    def _update_session_outline_pose(self, outline_idx: int, old_corners: list, new_corners: list):
        self._known_legs_cache = update_session_legs_cache(getattr(self, "_known_legs_cache", None), outline_idx, old_corners, new_corners)

    def _eval_single_leg_shift(self, cx, cy, leg_info, rx, ry, rth, lx_off, ly_off, ranges) -> tuple:
        lxy = leg_info["leg_xy"]
        old_cleared = lxy is not None and ray_clears_point(rx, ry, rth, lx_off, ly_off, ranges, lxy[0], lxy[1])
        hit_near = lidar_hits_near_point(rx, ry, rth, lx_off, ly_off, ranges, cx, cy, radius_m=0.12)
        old_leg_hit = lxy is not None and lidar_hits_near_point(rx, ry, rth, lx_off, ly_off, ranges, lxy[0], lxy[1], radius_m=0.06)
        return old_cleared, bool(hit_near and leg_info["leg_dist_m"] >= 0.06 and not old_leg_hit)

    def _classify_leg_context(self, cx: float, cy: float, smap: dict, loc_fixed: bool, near_wall: bool, is_snag: bool = False) -> tuple:
        empty = {"near_leg": False, "leg_dist_m": 9.9, "leg_xy": None, "outline_kind": None}
        if loc_fixed or near_wall or is_snag or smap is None or (hasattr(self, "_scan_too_stale_for_reloc") and self._scan_too_stale_for_reloc(False)):
            return empty, False, False
        legs_arr, outlines = self._get_known_legs_and_outlines(smap)
        leg_info = nearest_known_leg_info(cx, cy, legs_arr, outlines, max_leg_dist_m=0.22)
        ranges, _ = self._snapshot_nudge_scan()
        if not leg_info["near_leg"] or not ranges:
            return leg_info, False, False
        rx, ry, rth = float(self.amcl_pose[0]), float(self.amcl_pose[1]), float(self.amcl_pose[2])
        lx_off, ly_off = self._laser_offset()
        rigid_fit = fit_rigid_furniture_pose(cx, cy, outlines, rx, ry, rth, lx_off, ly_off, ranges, self._resolve_struct_dmap(smap), smap, max_leg_dist_m=0.25)
        leg_info["rigid_fit"] = rigid_fit
        old_cleared, moved_hit = self._eval_single_leg_shift(cx, cy, leg_info, rx, ry, rth, lx_off, ly_off, ranges)
        return leg_info, bool(rigid_fit is not None or old_cleared or moved_hit), old_cleared

    def _stamp_shifted_pts(self, pts: list):
        if hasattr(self, "_stamp_confirmed_obstacle_to_live_env"):
            self._stamp_confirmed_obstacle_to_live_env(pts)
        elif hasattr(self, "_stamp_live_env_obstacle"):
            self._stamp_live_env_obstacle(pts)

    def _apply_furniture_shift(self, cx: float, cy: float, leg_info: dict, old_cleared: bool):
        rf = leg_info.get("rigid_fit")
        if rf is not None:
            smap = self._load_static_map()
            _, outlines = self._get_known_legs_and_outlines(smap)
            clear_pts = filter_clearable_old_corners(rf["old_corners"], rf["new_corners"], outlines, rf["outline_idx"], self._resolve_struct_dmap(smap), smap)
            stamp_pts = expand_leg_stamp_points(rf["new_corners"], float(smap["res"]), float(self.amcl_pose[0]), float(self.amcl_pose[1]))
            self._clear_ephemeral_moved_legs(clear_pts)
            self._stamp_shifted_pts(stamp_pts)
            self._update_session_outline_pose(rf["outline_idx"], rf["old_corners"], rf["new_corners"])
            self.get_logger().info(
                f"[BUMPER_FURNITURE_SHIFT] Rigid {rf['kind']} moved d={rf['dpos_m']:.2f}m yaw={rf['dyaw_deg']:+.1f}deg "
                f"other_legs={rf['other_hits']}/{rf['total_other']} -> updated all {len(rf['new_corners'])} legs ephemerally"
            )
            return
        self.get_logger().info(
            f"[BUMPER_FURNITURE_SHIFT] Tap at ({cx:.2f},{cy:.2f}) near leg {leg_info['leg_xy']} "
            f"(d={leg_info['leg_dist_m']:.2f}m, old_cleared={old_cleared}) -> ephemeral live update"
        )
        if old_cleared and leg_info["leg_xy"] is not None:
            self._clear_ephemeral_moved_legs([leg_info["leg_xy"]])
        self._stamp_shifted_pts([(cx, cy)])

    def _maybe_record_overhang_obs(self, ctx: dict, cx: float, cy: float):
        if ctx.get("loc_fixed_on_tap") or ctx.get("near_wall") or ctx.get("furniture_shifted"):
            return
        is_overhang = ctx["lidar_overshot"] or (ctx["on_mapped_wall"] and ctx["front_min"] > (ctx["t_front"] + 0.12))
        ovh_buf = getattr(self, "_session_overhang_obs", None)
        if is_overhang and ovh_buf is not None and float(getattr(self, "_last_chamfer_inlier", 1.0)) >= 0.45:
            ovh_buf.append((cx, cy))

    def _update_tap_confirmation(self, ctx: dict):
        bmask = ctx["bmask"]
        cxy = self._contact_centroid(bmask)
        if ctx.get("furniture_shifted") and cxy is not None:
            self._apply_furniture_shift(cxy[0], cxy[1], ctx["leg_info"], ctx["old_leg_cleared"])
        if not self._tap_qualifies_for_confirm(ctx):
            if ctx["lidar_overshot"]:
                self._record_bumper_obstacle(bmask, confirmed=False)
            return False, 0, None, None
        if cxy is None:
            return False, 0, None, None
        cx, cy = cxy
        self._maybe_record_overhang_obs(ctx, cx, cy)
        local_n = self._count_local_taps(cx, cy, bmask, ctx)
        if local_n >= self._tap_recurring_threshold(ctx):
            if not ctx["on_mapped_wall"]:
                self._record_bumper_obstacle(bmask, confirmed=True)
            self.get_logger().warning(f"[CONFIRMED_OBSTACLE] Recurring bumper tap (#{local_n}) at ({cx:.2f},{cy:.2f}) mask={bmask} {ctx['lds_summary']} -> marked obstacle & routing around via Nav2")
            return True, local_n, cx, cy
        if ctx["lidar_overshot"]:
            self._record_bumper_obstacle(bmask, confirmed=False)
        return False, local_n, cx, cy

    @staticmethod
    def _format_lds_summary(bl: dict, fb: dict) -> str:
        head = (
            f"lds_wall={math.degrees(bl['wall_angle_rad']):+.1f}deg(gap={int(round(bl['wall_gap_m']*1000))}mm,prot={int(bl['protrusion'])})"
            if bl["has_wall"] else f"lds_wall=none(sec={bl['bump_sector_min']:.2f}m,prot={int(bl['protrusion'])})"
        )
        return f"{head} rear={bl['rear_min']:.2f}m diff={float(fb['diff_ratio']):.2f}({fb['kind']})"

    @staticmethod
    def _is_lidar_overshot(is_snag: bool, on_wall: bool, bmask: int, bl: dict, t_front: float, is_center: bool) -> bool:
        if is_snag or on_wall or not (bmask & 6) or bl["front_min"] <= (t_front + 0.08):
            return False
        return is_center or (not bl["has_wall"]) or bl["wall_gap_m"] > 0.032

    @staticmethod
    def _has_wall_low_prot(on_wall: bool, is_diff: bool, bl: dict) -> bool:
        return bool(on_wall and is_diff and bl["has_wall"] and (bl["wall_gap_m"] > 0.028 or bl["protrusion"]))

    @classmethod
    def _wall_contact_flags(cls, on_wall: bool, is_diff: bool, bl: dict, lidar_over: bool) -> dict:
        wall_low_prot = cls._has_wall_low_prot(on_wall, is_diff, bl)
        clean_wall = bl["has_wall"] and not bl["protrusion"] and bl["wall_gap_m"] <= 0.028
        flat_wall = (not lidar_over) and ((on_wall and not wall_low_prot) or clean_wall)
        wall_prot = (not lidar_over) and (not on_wall) and bl["has_wall"] and bl["protrusion"]
        return {"wall_low_protrusion": wall_low_prot, "is_flat_wall": bool(flat_wall), "is_wall_prot": bool(wall_prot)}

    def _build_bumper_ctx(self, x, y, yaw, ls_xy, allow_goal_nudge, consec_collisions, is_snag, has_yaw, loc_fixed_on_tap: bool = False) -> dict:
        t_front = float(self.kinematics.get("turret_to_front_m", 0.2454))
        bmask = int(self.last_bump_event_mask)
        bl = self._analyze_bumper_lidar(list(self.last_ranges), bmask)
        fb = self._classify_front_bumper_differential(bmask)
        is_diff = fb["kind"] in ("outer_corner", "single_front", "lead_lag_front")
        is_center = bool(fb["is_center_frontal"])
        on_wall = self._bumper_on_mapped_wall(bmask, is_snag, is_center)
        lidar_over = self._is_lidar_overshot(is_snag, on_wall, bmask, bl, t_front, is_center)
        smap = self._load_static_map()
        wall_d, _ = self._contact_wall_info(bmask, smap)
        near_wall = wall_d <= 0.14
        cxy = self._contact_centroid(bmask)
        leg_info, furn_shift, old_cleared = self._classify_leg_context(cxy[0], cxy[1], smap, loc_fixed_on_tap, near_wall, is_snag=is_snag) if cxy else ({"near_leg": False, "leg_dist_m": 9.9, "leg_xy": None, "outline_kind": None}, False, False)
        ctx = {
            "x": x, "y": y, "yaw": yaw, "ls_xy": ls_xy, "allow_goal_nudge": allow_goal_nudge,
            "consec": consec_collisions, "is_snag": is_snag, "has_yaw": has_yaw,
            "t_front": t_front, "bmask": bmask, "bl": bl, "fb": fb,
            "is_diff": is_diff, "is_center": is_center, "diff_ratio": float(fb["diff_ratio"]),
            "fb_side_sign": float(fb["side_sign"]), "front_min": bl["front_min"],
            "max_back": bl["max_safe_back_m"], "lds_summary": self._format_lds_summary(bl, fb),
            "dist_goal": math.hypot(x - self.amcl_pose[0], y - self.amcl_pose[1]),
            "edge_corner_stop_d": 0.28 if (self.motion_profile == "edge" and is_diff) else 0.35,
            "on_mapped_wall": on_wall, "lidar_overshot": lidar_over,
            "loc_fixed_on_tap": bool(loc_fixed_on_tap), "near_wall": near_wall,
            "leg_info": leg_info, "furniture_shifted": furn_shift, "old_leg_cleared": old_cleared,
        }
        conf, local_n, conf_cx, conf_cy = self._update_tap_confirmation(ctx)
        ctx.update({"is_confirmed_obs": conf, "local_tap_count": local_n, "conf_cx": conf_cx, "conf_cy": conf_cy})
        ctx.update(self._wall_contact_flags(on_wall, is_diff, bl, lidar_over))
        return ctx

    def _handle_bumper_tap(
        self, x: float, y: float, yaw: float, ls_xy: tuple, allow_goal_nudge: bool,
        consec_collisions: int, is_snag: bool, abort_check, has_yaw: bool = False,
    ) -> tuple:
        """Stop -> fresh LIDAR scan -> LIDAR-validated minimal trim + proportionate backup -> replan."""
        time.sleep(0.12)
        if abort_check():
            self._send_line("#STOP" if self.wheel_drops else "#STOP_WHEELS")
            return (GoalStatus.STATUS_CANCELED if not self.wheel_drops else GoalStatus.STATUS_ABORTED, None, False)
        self._wait_fresh_scan(timeout=2.5)
        reloc = self._auto_relocalize_if_drifted(force_global=False) or {}
        loc_fixed = bool(reloc.get("reseeded"))
        if not loc_fixed:
            smap = self._load_static_map()
            wall_d, wall_vec = self._contact_wall_info(int(self.last_bump_event_mask), smap)
            if 0.015 <= wall_d <= 0.12:
                loc_fixed = self._try_wall_bumper_pose_nudge(smap, wall_vec, wall_d)
        ctx = self._build_bumper_ctx(x, y, yaw, ls_xy, allow_goal_nudge, consec_collisions, is_snag, has_yaw, loc_fixed_on_tap=loc_fixed)
        dyaw, into_wall = self._compute_grazing_trim(ctx)
        if dyaw != 0.0:
            return self._exec_grazing_nudge(ctx, dyaw, into_wall, abort_check)
        if self._bumper_wall_stop_reached(ctx):
            self.get_logger().info("Clean/edge bumper wall-stop reached")
            time.sleep(0.25)
            return (GoalStatus.STATUS_SUCCEEDED, None, False)
        return self._exec_non_grazing_recovery(ctx, abort_check)
