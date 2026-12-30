# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""LIDAR-validated bumper contact analysis, detour acceptance, and bumper tap handler."""

import math
import os
import time

from action_msgs.msg import GoalStatus

from driver.bumper_context import (
    bumper_kin_params,
    bumper_side_sign,
    compute_wall_nudge_candidate,
    expand_leg_stamp_points,
    filter_clearable_old_corners,
    fit_rigid_furniture_pose,
    front_tap_far_from_pose,
    known_legs_cache_key,
    lidar_hits_near_point,
    load_known_leg_points,
    mapped_wall_eligible,
    nearest_known_leg_info,
    nearest_wall_info,
    nudge_cell_free,
    nudge_err_ok,
    ols_line_fit,
    ray_clears_point,
    side_ray_to_pt,
    update_session_legs_cache,
)
from driver.bumper_recovery_helpers import (
    bump_sector_bounds,
    clear_moved_legs_if_supported,
    detour_len_ok,
    edge_dev_ok,
    leg_scan_blocked,
    lock_ctx,
    nudge_pts_from_ranges,
    ols_inliers_near_median,
    overhang_obs_eligible,
    overshot_geom_ok,
    polyline_len,
    prune_tap_log,
    scan_stale_flag,
    stamp_moved_legs_if_supported,
    tap_force_count,
    validate_scan_odom,
    wall_prot_flag,
)
from driver.geom_utils import wrap_angle


class BumperRecoveryMixin:
    @staticmethod
    def _scan_full(ranges: list) -> bool: return bool(ranges) and len(ranges) >= 360
    @staticmethod
    def _sector_val_ok(r, lo: float, hi: float) -> bool:
        from chassis_geom import safe_scan_range; fv = safe_scan_range(r); return fv is not None and lo < fv <= hi
    @staticmethod
    def _is_open_ray(r, lds_max_m: float) -> bool:
        return (not isinstance(r, bool)) and isinstance(r, (int, float)) and math.isfinite(r) and r > lds_max_m
    @classmethod
    def _empty_sector_fallback(cls, sector: list, lds_max_m: float) -> float: return 9.9 if any(cls._is_open_ray(r, lds_max_m) for r in sector) else 0.0
    @classmethod
    def _sector_vals(cls, sector: list, lo: float, hi: float) -> list: return list(map(float, filter(lambda r: cls._sector_val_ok(r, lo, hi), sector)))
    @classmethod
    def _min_lidar_sector(cls, ranges: list, deg_lo: int, deg_hi: int, lds_min_m: float = 0.14, lds_max_m: float = 5.05) -> float:
        if not cls._scan_full(ranges): return 0.0
        sector = [ranges[d % 360] for d in range(deg_lo, deg_hi + 1)]
        vals = cls._sector_vals(sector, lds_min_m, lds_max_m)
        return min(vals) if vals else cls._empty_sector_fallback(sector, lds_max_m)
    @staticmethod
    def _collect_side_pts(ranges: list, deg_range, side_sign: int, lx_off: float, d_half_w: float, blind_sectors=None, lds_min_m: float = 0.14, lds_max_m: float = 5.05, ly_off: float = 0.0, d_front_x: float = 0.17, d_rear_r: float = 0.172, lat_off: float = 0.0) -> list:
        return [pt for d in deg_range if (pt := side_ray_to_pt(ranges, d, side_sign, lx_off, d_half_w, blind_sectors=blind_sectors, lds_min_m=lds_min_m, lds_max_m=lds_max_m, ly_off=ly_off, d_front_x=d_front_x, d_rear_r=d_rear_r, lat_off=lat_off)) is not None]

    @staticmethod
    def _has_inlier_span(inliers: list) -> bool:
        return len(inliers) >= 4 and (max(p[0] for p in inliers) - min(p[0] for p in inliers)) >= 0.14
    @classmethod
    def _ols_inliers(cls, pts_side: list):
        inliers = ols_inliers_near_median(pts_side, tol=0.05) if len(pts_side) >= 4 else []
        return inliers if cls._has_inlier_span(inliers) else []
    @staticmethod
    def _fit_line_slope_rms(inliers: list):
        fit = ols_line_fit(inliers)
        return None if (fit is None or fit[2] > 0.028) else (fit[0], fit[1])

    @classmethod
    def _ols_side_wall(cls, pts_side: list):
        inliers = cls._ols_inliers(pts_side)
        return cls._fit_line_slope_rms(inliers) if inliers else None

    @staticmethod
    def _fit_side_wall_line(ranges: list, side_sign: int, lx_off: float, d_half_w: float, d_front_x: float, t_front: float, blind_sectors=None, lds_min_m: float = 0.14, lds_max_m: float = 5.05, ly_off: float = 0.0, d_rear_r: float = 0.172, lat_off: float = 0.0):
        deg_range = range(245, 336) if side_sign < 0 else range(25, 116)
        fit = BumperRecoveryMixin._ols_side_wall(BumperRecoveryMixin._collect_side_pts(ranges, deg_range, side_sign, lx_off, d_half_w, blind_sectors=blind_sectors, lds_min_m=lds_min_m, lds_max_m=lds_max_m, ly_off=ly_off, d_front_x=d_front_x, d_rear_r=d_rear_r, lat_off=lat_off))
        if fit is None:
            return False, 0.0, 9.9, False
        slope, ry0 = fit
        fit_th = math.atan(slope)
        wall_gap = max(0.0, min(ry0, ry0 + slope * d_front_x) * math.cos(fit_th) - d_half_w)
        protrusion = BumperRecoveryMixin._has_side_protrusion(ranges, deg_range, side_sign, lx_off, d_half_w, d_front_x, ry0, slope, blind_sectors=blind_sectors, lds_min_m=lds_min_m, lds_max_m=lds_max_m, ly_off=ly_off, lat_off=lat_off)
        return True, (fit_th if side_sign < 0 else -fit_th), wall_gap, protrusion

    @classmethod
    def _valid_side_ray(cls, ranges: list, d: int, blind_sectors=None, lds_min_m: float = 0.14, lds_max_m: float = 5.05):
        from chassis_geom import safe_scan_range
        from kinematics_calibrator_helpers import angle_in_blind_sectors
        if not cls._scan_full(ranges) or angle_in_blind_sectors(d, blind_sectors): return None
        r = safe_scan_range(ranges[d % 360])
        return r if (r is not None and lds_min_m < r <= lds_max_m) else None

    @staticmethod
    def _ray_is_protrusion(r: float, d: int, side_sign: int, lx_off: float, d_half_w: float, d_front_x: float, ry0: float, slope: float, ly_off: float = 0.0, lat_off: float = 0.0) -> bool:
        from driver.bumper_context import lds_ray_body_xy
        px, py = lds_ray_body_xy(r, d, lx_off, ly_off, lat_off); s_py = side_sign * py
        return 0.08 <= px <= (d_front_x + 0.14) and (d_half_w - 0.055) <= s_py <= (d_half_w + 0.030) and s_py < (ry0 + slope * px) - 0.018
    @staticmethod
    def _side_ray_protrudes(ranges: list, d: int, side_sign: int, lx_off: float, d_half_w: float, d_front_x: float, ry0: float, slope: float, blind_sectors=None, lds_min_m: float = 0.14, lds_max_m: float = 5.05, ly_off: float = 0.0, lat_off: float = 0.0) -> bool:
        r = BumperRecoveryMixin._valid_side_ray(ranges, d, blind_sectors=blind_sectors, lds_min_m=lds_min_m, lds_max_m=lds_max_m)
        return r is not None and BumperRecoveryMixin._ray_is_protrusion(r, d, side_sign, lx_off, d_half_w, d_front_x, ry0, slope, ly_off=ly_off, lat_off=lat_off)
    @staticmethod
    def _has_side_protrusion(ranges: list, deg_range, side_sign: int, lx_off: float, d_half_w: float, d_front_x: float, ry0: float, slope: float, blind_sectors=None, lds_min_m: float = 0.14, lds_max_m: float = 5.05, ly_off: float = 0.0, lat_off: float = 0.0) -> bool:
        return any(BumperRecoveryMixin._side_ray_protrudes(ranges, d, side_sign, lx_off, d_half_w, d_front_x, ry0, slope, blind_sectors=blind_sectors, lds_min_m=lds_min_m, lds_max_m=lds_max_m, ly_off=ly_off, lat_off=lat_off) for d in deg_range)

    @classmethod
    def _bump_sector_min(cls, ranges: list, bmask: int, side_sign: int, lds_min_m: float = 0.14, lds_max_m: float = 5.05) -> float:
        bounds = bump_sector_bounds(bmask, side_sign)
        return cls._min_lidar_sector(ranges, bounds[0], bounds[1], lds_min_m=lds_min_m, lds_max_m=lds_max_m) if bounds is not None else 9.9

    def _analyze_bumper_lidar(self, ranges: list, bmask: int) -> dict:
        """Validate bumper contact geometry against the live 360-deg LIDAR scan."""
        t_front, t_rear, d_half_w, d_front_x, lx_off = bumper_kin_params(self.kinematics)
        r_min, r_max = float(getattr(self, "lds_min_range_m", 0.16)), float(getattr(self, "lds_max_range_m", 5.05))
        front_min, rear_min = self._min_lidar_sector(ranges, -18, 18, r_min, r_max), self._min_lidar_sector(ranges, 155, 205, r_min, r_max)
        side_sign = bumper_side_sign(bmask); bump_sec = self._bump_sector_min(ranges, bmask, side_sign, r_min, r_max)
        blind_sectors = self.kinematics.get("blind_sectors_deg") if isinstance(self.kinematics, dict) else None
        from driver.bumper_context import kin_lat_offset_m; lat_off = kin_lat_offset_m(self.kinematics)
        from chassis_geom import chassis_rear_radius_m, laser_y_offset_m; ly_off, d_rear_r = laser_y_offset_m(self.kinematics), chassis_rear_radius_m(self.kinematics)
        has_wall, wall_ang, wall_gap, protrusion = (self._fit_side_wall_line(ranges, side_sign, lx_off, d_half_w, d_front_x, t_front, blind_sectors=blind_sectors, lds_min_m=r_min, lds_max_m=r_max, ly_off=ly_off, d_rear_r=d_rear_r, lat_off=lat_off) if side_sign != 0 else (False, 0.0, 9.9, False))
        return {
            "front_min": front_min, "rear_min": rear_min, "max_safe_back_m": max(0.0, rear_min - t_rear - 0.030),
            "side_sign": side_sign, "bump_sector_min": bump_sec, "has_wall": has_wall, "wall_angle_rad": wall_ang,
            "wall_gap_m": wall_gap, "protrusion": protrusion or (not has_wall and bump_sec <= (t_front + 0.06)),
        }

    def _edge_ls_perp_ok(self, pts2: list, cur_xy: tuple, goal_xy: tuple, ls_xy: tuple, max_dev_m: float) -> bool:
        seg_dx, seg_dy = float(goal_xy[0]) - float(ls_xy[0]), float(goal_xy[1]) - float(ls_xy[1])
        seg_l = math.hypot(seg_dx, seg_dy)
        if seg_l <= 0.05:
            return True
        ux, uy = seg_dx / seg_l, seg_dy / seg_l
        perp = lambda pt: abs((float(pt[0]) - float(ls_xy[0])) * (-uy) + (float(pt[1]) - float(ls_xy[1])) * ux)
        cur_perp = perp(cur_xy)
        extra = 0.45 if (cur_perp > 0.25 and perp(pts2[-1]) <= 0.15) else 0.25
        return max(perp(p) for p in pts2) <= max(float(max_dev_m), cur_perp + extra)

    def _edge_detour_acceptable(self, pts2: list, cur_xy: tuple, goal_xy: tuple, ls_xy: tuple = None, max_dev_m: float = 1.15, max_len_floor: float = 2.60) -> bool:
        """Keep edge-mode Nav2 detours tightly bounded near the wall line; skip single <=1m wp instead of wandering."""
        if not pts2:
            return False
        straight_d = math.hypot(goal_xy[0] - cur_xy[0], goal_xy[1] - cur_xy[1])
        dev_ok = edge_dev_ok(self, pts2, cur_xy, goal_xy, max_dev_m)
        if dev_ok and ls_xy is not None:
            dev_ok = self._edge_ls_perp_ok(pts2, cur_xy, goal_xy, ls_xy, max_dev_m)
        return detour_len_ok(polyline_len(pts2), straight_d, max_len_floor) and dev_ok

    def _resolve_struct_dmap(self, smap: dict):
        dm = getattr(self, "_env_struct_dist_map", None)
        if dm is not None and dm.shape == (int(smap["h"]), int(smap["w"])):
            return dm
        return smap.get("dist_map")

    @staticmethod
    def _pt_near_wall_dm(cpx: float, cpy: float, dm, hb: int, wb: int, res: float, ox: float, oy: float) -> bool:
        rr, cc = (hb - 1) - int(round((cpy - oy) / res)), int(round((cpx - ox) / res))
        return 0 <= rr < hb and 0 <= cc < wb and float(dm[rr, cc]) <= 0.15

    def _bumper_on_mapped_wall(self, bmask: int, is_snag: bool, is_center_frontal: bool) -> bool:
        if not mapped_wall_eligible(self.motion_profile, bmask, is_snag, is_center_frontal):
            return False
        smap = self._load_static_map()
        dm = None if smap is None else self._resolve_struct_dmap(smap)
        if dm is None:
            return False
        args = (dm, int(smap["h"]), int(smap["w"]), float(smap["res"]), float(smap["ox"]), float(smap["oy"]))
        return any(self._pt_near_wall_dm(cpx, cpy, *args) for cpx, cpy in self._bumper_contact_points(bmask))

    def _is_localization_drifted(self) -> bool:
        return int(getattr(self, "_high_err_streak", 0) or 0) >= 4

    def _tap_qualifies_for_confirm(self, ctx: dict) -> bool:
        if ctx["is_snag"] or ctx["bmask"] == 0 or self._is_localization_drifted():
            return False
        if tap_force_count(ctx):
            return True
        return front_tap_far_from_pose(ctx["on_mapped_wall"], ctx["bmask"], ctx["x"], ctx["y"], self.amcl_pose)

    def _is_flat_edge_wall_tap(self, ctx: dict) -> bool:
        bl = ctx["bl"]
        return (not ctx["lidar_overshot"]) and self.motion_profile == "edge" and bl["has_wall"] and (not bl["protrusion"]) and (ctx["bmask"] & 6) != 6
    def _tap_recurring_threshold(self, ctx: dict) -> int:
        from driver.bumper_recovery_helpers import is_flat_mapped_wall
        if is_flat_mapped_wall(ctx): return 5
        if self._is_flat_edge_wall_tap(ctx): return 4
        return 2 if (ctx["lidar_overshot"] or (ctx["bmask"] & 6)) else 3

    @staticmethod
    def _tap_matches(tx: float, ty: float, ifr: bool, cx: float, cy: float, prox_r: float, force_count: bool) -> bool:
        return math.hypot(tx - cx, ty - cy) <= prox_r and (force_count or ifr)

    def _count_local_taps(self, cx: float, cy: float, bmask: int, ctx: dict) -> int:
        now_tap = time.monotonic()
        log = prune_tap_log(getattr(self, "_recent_tap_log", []), now_tap)
        log.append((now_tap, cx, cy, bool(bmask & 6)))
        self._recent_tap_log = log
        prox_r = 0.55 if ctx["lidar_overshot"] else 0.28
        force_count = tap_force_count(ctx)
        return sum(1 for _, tx, ty, ifr in log if self._tap_matches(tx, ty, ifr, cx, cy, prox_r, force_count))

    def _get_known_legs_and_outlines(self, smap: dict) -> tuple:
        if smap is None:
            return None, []
        from web.paths import active_paths
        map_pgm = smap.get("pgm_path") or getattr(self, "map_pgm_path", None) or active_paths()["map_pgm"]
        disp_pgm = os.path.join(os.path.dirname(map_pgm), "map_display.pgm")
        key = known_legs_cache_key(map_pgm, disp_pgm)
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
        if not nudge_cell_free(smap, nx, ny):
            return False, 0.0, 0.0
        cur_err, _, cur_inl = self._chamfer_eval_stats(lidar_smap, rel_x, rel_y, cur_x, cur_y, cur_yaw)
        new_err, _, new_inl = self._chamfer_eval_stats(lidar_smap, rel_x, rel_y, nx, ny, cur_yaw)
        return nudge_err_ok(cur_err, new_err, cur_inl, new_inl), cur_err, new_err

    def _snapshot_nudge_scan(self):
        with lock_ctx(self, "_loc_lock"):
            with lock_ctx(self, "_chamfer_lock"):
                ranges = list(getattr(self, "last_ranges", []) or [])
                raw_odom = getattr(self, "_last_scan_odom", None)
        valid_odom = validate_scan_odom(self, raw_odom)
        return (None, None) if (raw_odom is not None and valid_odom is None) else (ranges, valid_odom)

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

    def _extract_nudge_pts(self, ranges: list):
        lx_off, ly_off = self._laser_offset()
        r_min = float(getattr(self, "lds_min_range_m", 0.16))
        r_max = float(getattr(self, "lds_max_range_m", 5.05))
        blind = (getattr(self, "kinematics", None) or {}).get("blind_sectors_deg")
        pts = self._extract_chamfer_pts(ranges, laser_x=lx_off, laser_y=ly_off, min_range=r_min, max_range=r_max, blind_sectors=blind)
        return pts if (pts is not None and len(pts[0]) >= 15) else None

    def _lidar_map_or_fallback(self, smap: dict):
        return self._load_lidar_map() if hasattr(self, "_load_lidar_map") else smap

    def _try_wall_bumper_pose_nudge(self, smap: dict, wall_vec, wall_dist_m: float) -> bool:
        if not self._nudge_ready(smap):
            return False
        cur_x, cur_y, cur_yaw = float(self.amcl_pose[0]), float(self.amcl_pose[1]), float(self.amcl_pose[2])
        cand = compute_wall_nudge_candidate(cur_x, cur_y, cur_yaw, wall_vec, wall_dist_m)
        if cand is None:
            return False
        ranges, scan_odom = self._snapshot_nudge_scan()
        pts = nudge_pts_from_ranges(self, ranges)
        if pts is None:
            return False
        ok, cur_err, new_err = self._nudge_pose_free_and_valid(smap, self._lidar_map_or_fallback(smap), pts[0], pts[1], cur_x, cur_y, cur_yaw, cand[0], cand[1])
        if ok:
            self._apply_wall_nudge_pose(cur_x, cur_y, cur_yaw, cand[0], cand[1], scan_odom, wall_dist_m, cur_err, new_err)
        return ok

    def _commit_ephemeral_leg_shift(self, clear_pts: list, stamp_pts: list) -> bool:
        if hasattr(self, "_apply_ephemeral_leg_delta"):
            return bool(self._apply_ephemeral_leg_delta(clear_pts, stamp_pts))
        cleared = clear_moved_legs_if_supported(self, clear_pts)
        stamped = stamp_moved_legs_if_supported(self, stamp_pts)
        return cleared or stamped

    def _update_session_outline_pose(self, outline_idx: int, old_corners: list, new_corners: list):
        self._known_legs_cache = update_session_legs_cache(getattr(self, "_known_legs_cache", None), outline_idx, old_corners, new_corners)

    def _kin_blind_sectors(self):
        kin = getattr(self, "kinematics", None)
        return kin.get("blind_sectors_deg") if isinstance(kin, dict) else None

    def _eval_single_leg_shift(self, cx, cy, leg_info, rx, ry, rth, lx_off, ly_off, ranges) -> tuple:
        r_min, r_max = float(getattr(self, "lds_min_range_m", 0.16)), float(getattr(self, "lds_max_range_m", 5.05))
        blind, hit_max, lxy = self._kin_blind_sectors(), min(3.5, r_max), leg_info["leg_xy"]
        old_cleared = lxy is not None and ray_clears_point(rx, ry, rth, lx_off, ly_off, ranges, lxy[0], lxy[1], lds_min_m=r_min, lds_max_m=r_max, blind_sectors=blind)
        hit_near = lidar_hits_near_point(rx, ry, rth, lx_off, ly_off, ranges, cx, cy, radius_m=0.12, lds_min_m=r_min, lds_max_m=hit_max, blind_sectors=blind)
        old_leg_hit = lxy is not None and lidar_hits_near_point(rx, ry, rth, lx_off, ly_off, ranges, lxy[0], lxy[1], radius_m=0.06, lds_min_m=r_min, lds_max_m=hit_max, blind_sectors=blind)
        return old_cleared, bool(hit_near and leg_info["leg_dist_m"] >= 0.06 and not old_leg_hit)

    def _leg_scan_unavailable(self, loc_fixed: bool, near_wall: bool, is_snag: bool, smap) -> bool:
        return leg_scan_blocked(loc_fixed, near_wall, is_snag) or self._is_localization_drifted() or smap is None or scan_stale_flag(self)

    def _fit_and_eval_leg_shift(self, cx: float, cy: float, leg_info: dict, smap: dict, outlines: list, ranges: list) -> tuple:
        rx, ry, rth = float(self.amcl_pose[0]), float(self.amcl_pose[1]), float(self.amcl_pose[2])
        lx_off, ly_off = self._laser_offset()
        r_min = float(getattr(self, "lds_min_range_m", 0.16))
        r_max = float(getattr(self, "lds_max_range_m", 5.05))
        blind = (getattr(self, "kinematics", None) or {}).get("blind_sectors_deg")
        rigid_fit = fit_rigid_furniture_pose(cx, cy, outlines, rx, ry, rth, lx_off, ly_off, ranges, self._resolve_struct_dmap(smap), smap, max_leg_dist_m=0.25, lds_min_m=r_min, lds_max_m=r_max, blind_sectors=blind)
        leg_info["rigid_fit"] = rigid_fit
        old_cleared, moved_hit = self._eval_single_leg_shift(cx, cy, leg_info, rx, ry, rth, lx_off, ly_off, ranges)
        return leg_info, bool(rigid_fit is not None or old_cleared or moved_hit), old_cleared

    def _classify_leg_context(self, cx: float, cy: float, smap: dict, loc_fixed: bool, near_wall: bool, is_snag: bool = False) -> tuple:
        if self._leg_scan_unavailable(loc_fixed, near_wall, is_snag, smap):
            return {"near_leg": False, "leg_dist_m": 9.9, "leg_xy": None, "outline_kind": None}, False, False
        legs_arr, outlines = self._get_known_legs_and_outlines(smap)
        leg_info = nearest_known_leg_info(cx, cy, legs_arr, outlines, max_leg_dist_m=0.22)
        ranges, _ = self._snapshot_nudge_scan()
        if not leg_info["near_leg"] or not ranges:
            return leg_info, False, False
        return self._fit_and_eval_leg_shift(cx, cy, leg_info, smap, outlines, ranges)

    def _apply_rigid_furniture_shift(self, rf: dict):
        smap = self._load_static_map()
        _, outlines = self._get_known_legs_and_outlines(smap)
        clear_pts = filter_clearable_old_corners(rf["old_corners"], rf["new_corners"], outlines, rf["outline_idx"], self._resolve_struct_dmap(smap), smap)
        stamp_pts = expand_leg_stamp_points(rf["new_corners"], float(smap["res"]), float(self.amcl_pose[0]), float(self.amcl_pose[1]))
        if self._commit_ephemeral_leg_shift(clear_pts, stamp_pts):
            self._update_session_outline_pose(rf["outline_idx"], rf["old_corners"], rf["new_corners"])
        self.get_logger().info(
            f"[BUMPER_FURNITURE_SHIFT] Rigid {rf['kind']} moved d={rf['dpos_m']:.2f}m yaw={rf['dyaw_deg']:+.1f}deg "
            f"other_legs={rf['other_hits']}/{rf['total_other']} -> updated all {len(rf['new_corners'])} legs ephemerally"
        )

    def _apply_furniture_shift(self, cx: float, cy: float, leg_info: dict, old_cleared: bool):
        rf = leg_info.get("rigid_fit")
        if rf is not None:
            self._apply_rigid_furniture_shift(rf)
            return
        self.get_logger().info(
            f"[BUMPER_FURNITURE_SHIFT] Tap at ({cx:.2f},{cy:.2f}) near leg {leg_info['leg_xy']} "
            f"(d={leg_info['leg_dist_m']:.2f}m, old_cleared={old_cleared}) -> ephemeral live update"
        )
        clear_pts = [leg_info["leg_xy"]] if (old_cleared and leg_info["leg_xy"] is not None) else []
        self._commit_ephemeral_leg_shift(clear_pts, [(cx, cy)])

    @staticmethod
    def _is_overhang_tap(ctx: dict) -> bool:
        return bool(ctx["lidar_overshot"] or (ctx["on_mapped_wall"] and ctx["front_min"] > (ctx["t_front"] + 0.12)))

    def _maybe_record_overhang_obs(self, ctx: dict, cx: float, cy: float):
        if not overhang_obs_eligible(ctx): return
        ovh_buf = getattr(self, "_session_overhang_obs", None)
        if ovh_buf is not None and self._is_overhang_tap(ctx) and float(getattr(self, "_last_chamfer_inlier", 1.0)) >= 0.45:
            ovh_buf.append((cx, cy))

    def _note_unconfirmed_tap(self, ctx: dict, bmask: int):
        if ctx["lidar_overshot"]: self._record_bumper_obstacle(bmask, confirmed=False)

    def _record_confirmed_obs(self, bmask: int, local_n: int, cx: float, cy: float, ctx: dict):
        if not ctx["on_mapped_wall"]:
            self._record_bumper_obstacle(bmask, confirmed=True)
        self.get_logger().warning(f"[CONFIRMED_OBSTACLE] Recurring bumper tap (#{local_n}) at ({cx:.2f},{cy:.2f}) mask={bmask} {ctx['lds_summary']} -> marked obstacle & routing around via Nav2")

    def _maybe_apply_furn_shift(self, ctx: dict, cxy):
        if ctx.get("furniture_shifted") and cxy is not None:
            self._apply_furniture_shift(cxy[0], cxy[1], ctx["leg_info"], ctx["old_leg_cleared"])

    def _update_tap_confirmation(self, ctx: dict):
        bmask, cxy = ctx["bmask"], self._contact_centroid(ctx["bmask"])
        self._maybe_apply_furn_shift(ctx, cxy)
        if cxy is None or not self._tap_qualifies_for_confirm(ctx):
            self._note_unconfirmed_tap(ctx, bmask)
            return False, 0, None, None
        cx, cy = cxy
        self._maybe_record_overhang_obs(ctx, cx, cy)
        local_n = self._count_local_taps(cx, cy, bmask, ctx)
        if local_n >= self._tap_recurring_threshold(ctx):
            self._record_confirmed_obs(bmask, local_n, cx, cy, ctx)
            return True, local_n, cx, cy
        self._note_unconfirmed_tap(ctx, bmask)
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
        return overshot_geom_ok(bl, is_center)

    @staticmethod
    def _has_wall_low_prot(on_wall: bool, is_diff: bool, bl: dict) -> bool:
        return bool(on_wall and is_diff and bl["has_wall"] and (bl["wall_gap_m"] > 0.028 or bl["protrusion"]))

    @staticmethod
    def _is_clean_wall_bl(bl: dict) -> bool:
        return bool(bl["has_wall"] and not bl["protrusion"] and bl["wall_gap_m"] <= 0.028)

    @classmethod
    def _wall_contact_flags(cls, on_wall: bool, is_diff: bool, bl: dict, lidar_over: bool) -> dict:
        wall_low_prot = cls._has_wall_low_prot(on_wall, is_diff, bl)
        flat_wall = (not lidar_over) and ((on_wall and not wall_low_prot) or cls._is_clean_wall_bl(bl))
        return {"wall_low_protrusion": wall_low_prot, "is_flat_wall": bool(flat_wall), "is_wall_prot": wall_prot_flag(on_wall, bl, lidar_over)}

    def _build_bumper_ctx(self, x, y, yaw, ls_xy, allow_goal_nudge, consec_collisions, is_snag, has_yaw, loc_fixed_on_tap: bool = False) -> dict:
        from chassis_geom import turret_extent_front_m
        t_front = turret_extent_front_m(getattr(self, "kinematics", None))
        bmask = int(self.last_bump_event_mask)
        bl = self._analyze_bumper_lidar(list(self.last_ranges), bmask)
        fb = self._classify_front_bumper_differential(bmask)
        is_diff = fb["kind"] in ("outer_corner", "single_front", "lead_lag_front")
        is_center = bool(fb["is_center_frontal"])
        on_wall = self._bumper_on_mapped_wall(bmask, is_snag, is_center)
        lidar_over = self._is_lidar_overshot(is_snag, on_wall, bmask, bl, t_front, is_center)
        smap = self._load_static_map()
        wall_d, _ = self._contact_wall_info(bmask, smap)
        near_wall = wall_d <= 0.15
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

    def _reloc_or_wall_nudge_on_tap(self) -> bool:
        if bool((self._auto_relocalize_if_drifted(force_global=False, allow_wide=False, allow_full_yaw=False) or {}).get("reseeded")): return True
        smap = self._load_static_map()
        wall_d, wall_vec = self._contact_wall_info(int(self.last_bump_event_mask), smap)
        return self._try_wall_bumper_pose_nudge(smap, wall_vec, wall_d) if (0.015 <= wall_d <= 0.12) else False

    def _abort_bumper_tap(self) -> tuple:
        from driver.bumper_tap_actions_helpers import halt_bumper_wheels
        haz = bool(self.wheel_drops or getattr(self, "cliff_active", False))
        halt_bumper_wheels(self, haz)
        return (GoalStatus.STATUS_ABORTED if (haz or not getattr(self, "engaged", True)) else GoalStatus.STATUS_CANCELED, None, False)

    def _handle_bumper_tap(self, x: float, y: float, yaw: float, ls_xy: tuple, allow_goal_nudge: bool, consec_collisions: int, is_snag: bool, abort_check, has_yaw: bool = False) -> tuple:
        """Stop -> fresh LIDAR scan -> LIDAR-validated minimal trim + proportionate backup -> replan."""
        time.sleep(0.12)
        if abort_check():
            return self._abort_bumper_tap()
        self._wait_fresh_scan(timeout=2.5)
        ctx = self._build_bumper_ctx(x, y, yaw, ls_xy, allow_goal_nudge, consec_collisions, is_snag, has_yaw, loc_fixed_on_tap=self._reloc_or_wall_nudge_on_tap())
        if abort_check():
            return self._abort_bumper_tap()
        dyaw, into_wall = self._compute_grazing_trim(ctx)
        if abs(dyaw) > 1e-9: return self._exec_grazing_nudge(ctx, dyaw, into_wall, abort_check)
        if self._bumper_wall_stop_reached(ctx):
            self.get_logger().info("Clean/edge bumper wall-stop reached")
            time.sleep(0.25)
            return (GoalStatus.STATUS_SUCCEEDED, None, False)
        return self._exec_non_grazing_recovery(ctx, abort_check)
