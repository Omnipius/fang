# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Stationary/continuous Chamfer localization loop, drift guard, and spin relocalization."""

from contextlib import nullcontext
import math
import time

from driver.geom_utils import wrap_angle
from driver.loc_guards import (
    confirm_pending_recovery, drift_guard_tier2_metrics_ok, is_local_clutter_only,
    live_env_close_hits_trusted, live_env_scan_trusted, reject_excessive_recovery_jump, reloc_jump_rejected,
)
from driver.localization_helpers import (
    build_chamfer_aux_dict, can_spin_relocalize, chamfer_deskew_kwargs, clamped_tier1_pose,
    drift_update_skipped, env_pose_stats_tuple, eval_terrain_hazard, format_guard_accepted_log,
    guard_active_base, guard_can_allow_rec, guard_env_ready, guard_env_skip_or_run,
    guard_scan_too_fast, is_drift_or_pending, is_stationary_vel, is_stopped_odom,
    is_tier2_large_step, live_env_mode_for, mapping_feed_vel, odom_kw_dict,
    rear_impact_metrics_ok, rear_impact_ok, recent_bumper_mask_if_fresh,
    reloc_missing_map_reason, reloc_rejected_payload, scan_odom_valid, stationary_skip_due,
    stop_ev_is_set, terrain_hazard_eligible, tier1_gains,
)


class LocalizationMixin:
    def _try_back_for_spin(self) -> bool:
        lo, hi = float(getattr(self, "lds_min_range_m", 0.16)), float(getattr(self, "lds_max_range_m", 5.05))
        t_rear = max(0.02, float((getattr(self, "kinematics", None) or {}).get("d_rear_r", 0.1836)) + float((getattr(self, "kinematics", None) or {}).get("laser_x_offset", -0.0929))) + 0.095
        if not self._rear_spin_clear(lo, hi, t_rear):
            self.get_logger().info("Skipping spin relocalize: boxed in around D-corners")
            self._clear_costmaps()
            return False
        self.get_logger().info("D-corner tight before spin relocalize -> backing 90mm first")
        self.move_done_ev.clear()
        self._send_line("#MOVE -90 70")
        self.move_done_ev.wait(timeout=4.0)
        self._wait_fresh_scan(timeout=2.0)
        return True

    def _spin_relocalize(self):
        """Perform small +/-0.60 rad sweeps with fresh scans to refresh AMCL and clear costmaps."""
        if not can_spin_relocalize(self.engaged, self.auto_mode, self.sock, self.wheel_drops):
            return
        if self._front_corner_tight(0.245) and not self._try_back_for_spin():
            return
        self.get_logger().info("Recovery spin relocalization (+/-0.60 rad)")
        for ang in (0.60, -0.60):
            self.rotate_done_ev.clear()
            self._send_line(f"#ROTATE_REL {ang:.4f}")
            self.rotate_done_ev.wait(timeout=5.0)
            self._wait_fresh_scan(timeout=2.5)
        self._clear_costmaps()

    def _pose_from_scan_odom(self, scan_odom) -> tuple:
        if scan_odom is None:
            return float(self.amcl_pose[0]), float(self.amcl_pose[1]), float(self.amcl_pose[2])
        with (getattr(self, "_tf_lock", None) or nullcontext()):
            tx, ty, tyaw = self.tf_map_odom
        c, s = math.cos(tyaw), math.sin(tyaw)
        return tx + c * scan_odom[0] - s * scan_odom[1], ty + s * scan_odom[0] + c * scan_odom[1], wrap_angle(tyaw + scan_odom[2])

    def _allow_drift_guard_tier2_jump(self, label: str, res: dict, smap: dict, ranges: list, lx_off: float, ly_off: float) -> bool:
        if label != "drift_guard" or int(getattr(self, "_high_err_streak", 0)) < 6 or not drift_guard_tier2_metrics_ok(res):
            return False
        pts_dg = self._extract_chamfer_pts(ranges, step=3, laser_x=lx_off, laser_y=ly_off, **self._chamfer_deskew_kwargs())
        if pts_dg is None:
            return False
        return self._chamfer_ray_blocked_frac(smap, pts_dg[0], pts_dg[1], float(res["best_x"]), float(res["best_y"]), float(res["best_yaw"]), laser_x=lx_off, laser_y=ly_off) <= 0.18

    def _log_turn_fix(self, label: str, res: dict, bx: float, by: float, byaw: float):
        if float(res.get("dpos", 0.0)) >= 0.015 or abs(float(res.get("dyaw_deg", 0.0))) >= 1.0:
            self.get_logger().info(f"[TURN_FIX:{label}] tier={res.get('tier', 1)} err={res['cur_err']:.3f}->{res['best_err']:.3f}m dpos={res['dpos']:.3f}m dyaw={res['dyaw_deg']:+.1f}deg pose=({bx:.2f},{by:.2f},{math.degrees(byaw):+.1f}deg)")

    def _tier2_jump_rejected(self, label: str, res: dict, smap: dict, ranges: list, lx_off: float, ly_off: float) -> bool:
        tier = int(res.get("tier", 1))
        big_jump = tier >= 2 and (float(res.get("dpos", 0.0)) > 0.45 or abs(float(res.get("dyaw_deg", 0.0))) > 45.0)
        return big_jump and not self._allow_drift_guard_tier2_jump(label, res, smap, ranges, lx_off, ly_off)

    def _apply_accepted_stationary_fix(self, label: str, res: dict, smap: dict, ranges: list, scan_odom, scan_seq: int, lx_off: float, ly_off: float):
        if self.wheel_drops or self.snag_ev.is_set():
            return {"ok": False, "reason": "wheel_drop_or_snag"}
        tier = int(res.get("tier", 1))
        if self._tier2_jump_rejected(label, res, smap, ranges, lx_off, ly_off):
            self.get_logger().warning(f"[TURN_FIX:{label}] Rejected excessive tier={tier} jump (dpos={float(res.get('dpos', 0.0)):.3f}m, dyaw={float(res.get('dyaw_deg', 0.0)):+.1f}deg)")
            return {"ok": False, "reason": "excessive_tier2_jump"}
        bx, by, byaw = float(res["best_x"]), float(res["best_y"]), float(res["best_yaw"])
        self._set_map_pose(bx, by, byaw, reproject_scan=True, is_pose_fix=True, **self._odom_kw(scan_odom))
        self._last_localized_scan_seq, self._high_err_streak, self._drift_fix_needed = scan_seq, 0, False
        if tier >= 2:
            self._clear_costmaps()
        self._log_turn_fix(label, res, bx, by, byaw)
        return None

    def _apply_stationary_fix_result(self, label: str, res: dict, smap: dict, ranges: list, scan_odom, scan_seq: int, cur_pose: tuple, lx_off: float, ly_off: float):
        rej = self._apply_accepted_stationary_fix(label, res, smap, ranges, scan_odom, scan_seq, lx_off, ly_off) if res.get("accept") else None
        if rej is not None:
            return rej
        self._maybe_update_env_after_fix(res, smap, ranges, cur_pose, scan_seq=scan_seq)
        return res

    def _maybe_ray_blocked_frac(self, smap, ranges, ux: float, uy: float, uyaw: float, uerr: float, lx_off: float, ly_off: float) -> float:
        if not (0.038 <= uerr < 0.060 and hasattr(self, "_extract_chamfer_pts")):
            return 0.0
        pts_le = self._extract_chamfer_pts(ranges, step=3, laser_x=lx_off, laser_y=ly_off, **self._chamfer_deskew_kwargs())
        return 0.0 if pts_le is None else self._chamfer_ray_blocked_frac(smap, pts_le[0], pts_le[1], ux, uy, uyaw, laser_x=lx_off, laser_y=ly_off)

    def _live_env_trust_mode(self, smap, ranges, ux: float, uy: float, uyaw: float, uerr: float, u_trim: float, u_inlier: float, abs_vth: float, now_c: float, lx_off: float, ly_off: float) -> str:
        rbf = self._maybe_ray_blocked_frac(smap, ranges, ux, uy, uyaw, uerr, lx_off, ly_off)
        self._last_chamfer_trim_err, self._last_chamfer_snapshot = u_trim, (now_c, uerr, u_trim, u_inlier, rbf)
        ds, sb = int(getattr(self, "_high_err_streak", 0) or 0), now_c - float(getattr(self, "_last_bump_ts", 0.0) or 0.0)
        return live_env_mode_for(uerr, u_trim, u_inlier, abs_vth, ds, sb, rbf, live_env_scan_trusted, live_env_close_hits_trusted)

    def _live_env_gate_ok(self, *args) -> bool:
        return self._live_env_trust_mode(*args) == "full"

    def _commit_env_by_mode(self, mode: str, smap, ranges, ux, uy, uyaw, scan_seq, allow_persist: bool):
        nav_smap = (self._load_static_map() if hasattr(self, "_load_static_map") else None) or smap
        self._update_live_env_from_scan(nav_smap, ranges, ux, uy, uyaw, scan_seq=scan_seq, allow_persist=allow_persist, close_hits_only=(mode == "close_only"))
        if mode == "full":
            self._maybe_integrate_remap_2cm(nav_smap, ranges, ux, uy, uyaw, scan_seq=scan_seq)

    def _maybe_update_env_after_fix(self, res: dict, smap: dict, ranges: list, cur_pose: tuple, scan_seq=None):
        ux, uy, uyaw, uerr, u_trim, u_inlier = self._extract_env_pose_stats(res, *cur_pose)
        self._last_chamfer_inlier = u_inlier
        mode = self._live_env_trust_mode(smap, ranges, ux, uy, uyaw, uerr, u_trim, u_inlier, abs(float(getattr(self, "vth", 0.0) or 0.0)), time.monotonic(), *self._laser_offset())
        if mode != "none":
            self._commit_env_by_mode(mode, smap, ranges, ux, uy, uyaw, scan_seq, allow_persist=False)

    def _maybe_integrate_remap_2cm(self, smap: dict, ranges: list, ux: float, uy: float, uyaw: float, scan_seq=None):
        builder = getattr(self, "_remap_2cm", None)
        if builder is None:
            return
        td, cr = self._extract_scan_tilt_meta(None, None, scan_seq=scan_seq) if hasattr(self, "_extract_scan_tilt_meta") else (None, None)
        lx_off, ly_off = self._laser_offset()
        builder.integrate_scan(smap, ranges, ux, uy, uyaw, laser_x=lx_off, laser_y=ly_off, tilt_dropped=td, clear_reach=cr, min_range=float(getattr(self, "lds_min_range_m", 0.16)), max_range=min(12.0, float(getattr(self, "lds_max_range_m", 3.80))))

    def _recent_bumper_mask_ok(self) -> int:
        return recent_bumper_mask_if_fresh(int(getattr(self, "_recent_bump_mask", 0) or 0), float(getattr(self, "_last_bump_ts", 0.0) or 0.0), float(getattr(self, "_last_reverse_ts", 0.0) or 0.0), time.monotonic(), float(getattr(self, "vx", 0.0)))

    def _active_bumper_mask_for_aux(self) -> int:
        bm = getattr(self, "bumpers", None) or {}
        mask = sum(map(lambda nb: nb[1] if bm.get(nb[0]) else 0, (("LSIDE", 1), ("LFRONT", 2), ("RFRONT", 4), ("RSIDE", 8))))
        return mask if mask else self._recent_bumper_mask_ok()

    def _rear_spin_clear(self, lo: float, hi: float, t_rear: float) -> bool:
        rv = [self.last_ranges[d] for d in range(155, 206) if lo <= self.last_ranges[d] <= hi]
        return bool(rv) and min(rv) > t_rear

    def _ir_tilt_dropped(self, scan_seq) -> bool:
        from driver.live_env_scan_helpers import tilt_dropped_270, wall_sensor_ray_idx
        ray = wall_sensor_ray_idx(getattr(self, "kinematics", None))
        if ray is None: return True
        td, _ = self._extract_scan_tilt_meta(None, None, scan_seq=scan_seq) if hasattr(self, "_extract_scan_tilt_meta") else (None, None)
        return tilt_dropped_270(td, ray)

    def _build_chamfer_aux(self, scan_seq=None):
        kin = getattr(self, "kinematics", None) or {}
        nav_smap = self._load_static_map() if hasattr(self, "_load_static_map") else None
        return build_chamfer_aux_dict(nav_smap, float(getattr(self, "wall_sensor_mm", -1.0)), self._ir_tilt_dropped(scan_seq), self._active_bumper_mask_for_aux(), getattr(self, "_bumper_local_points", None), d_half_w=float(kin.get("d_half_w", 0.168)), wall_sensor=str(kin.get("wall_sensor", "right")), wall_zero_mm=float(kin.get("wall_sensor_zero_mm", 0.0)))

    def _fix_aborted(self, include_snag: bool = False) -> bool:
        base = self.goal_cancel_ev.is_set() or not self.engaged or self.wheel_drops
        return bool(base or (include_snag and self.snag_ev.is_set()))

    def _wait_wheels_settled(self, timeout_s: float = 0.45):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline and not is_stopped_odom(0, getattr(self, "vx", 0.0), getattr(self, "vth", 0.0)):
            time.sleep(0.03)

    def _need_stop_before_scan(self, force_rescan: bool, is_tap: bool) -> bool:
        stopped = is_stopped_odom(getattr(self, "esp_mode", 0), getattr(self, "vx", 0.0), getattr(self, "vth", 0.0))
        return getattr(self, "sock", None) is not None and (not stopped or (force_rescan and not is_tap))

    def _prepare_stationary_scan(self, label: str, wait_timeout: float, force_rescan: bool):
        is_tap = getattr(self, "lds_source", "") == "tap"
        if self._need_stop_before_scan(force_rescan, is_tap):
            self._send_line("#STOP_WHEELS")
            self._wait_wheels_settled()
        eff_wait, self._last_wait_scan_fresh = (min(float(wait_timeout), 1.8) if is_tap else float(wait_timeout)), True
        self._wait_fresh_scan(timeout=eff_wait)
        if not getattr(self, "_last_wait_scan_fresh", True):
            self.get_logger().warning(f"[TURN_FIX:{label}] no fresh scan within {eff_wait:.1f}s -> skipping stale match")
            return False
        return True

    def _snapshot_scan_and_map(self):
        with (getattr(self, "_chamfer_lock", None) or nullcontext()):
            return list(self.last_ranges), getattr(self, "_last_scan_odom", None), int(getattr(self, "_last_scan_seq", 0))

    def _run_stationary_match_locked(self, label: str, smap: dict) -> dict:
        with (getattr(self, "_loc_lock", None) or nullcontext()):
            ranges, scan_odom, scan_seq = self._snapshot_scan_and_map()
            cur_pose, (lx_off, ly_off) = self._pose_from_scan_odom(scan_odom), self._laser_offset()
            res = self._chamfer_track_step(smap, ranges, *cur_pose, allow_wide=True, allow_full_yaw=True, laser_x=lx_off, laser_y=ly_off, aux=self._build_chamfer_aux(scan_seq=scan_seq), **self._chamfer_deskew_kwargs())
            return self._apply_stationary_fix_result(label, res, smap, ranges, scan_odom, scan_seq, cur_pose, lx_off, ly_off) if res.get("ok") else res

    def _stationary_mapping_return(self, label: str, wait_timeout: float, force_rescan: bool) -> dict:
        if force_rescan:
            self._prepare_stationary_scan(label, wait_timeout, force_rescan)
        return {"ok": False, "reason": "mapping_mode"}

    def _exec_stationary_fix(self, label: str, wait_timeout: float, force_rescan: bool) -> dict:
        if not self._prepare_stationary_scan(label, wait_timeout, force_rescan):
            return {"ok": False, "reason": "stale_scan_timeout"}
        if self._fix_aborted(include_snag=True):
            return {"ok": False, "reason": "aborted"}
        smap = self._guard_load_map()
        return {"ok": False, "reason": "no_static_map"} if smap is None else self._run_stationary_match_locked(label, smap)

    def _stationary_pose_fix(self, label: str = "turn", wait_timeout: float = 3.8, force_rescan: bool = True) -> dict:
        """Wait for a fresh stationary LIDAR scan and run synchronous Chamfer pose fix."""
        if self._fix_aborted():
            return {"ok": False, "reason": "aborted"}
        if getattr(self, "mode", "nav") == "mapping":
            return self._stationary_mapping_return(label, wait_timeout, force_rescan)
        self._stationary_fix_active = True
        try:
            return self._exec_stationary_fix(label, wait_timeout, force_rescan)
        finally:
            self._stationary_fix_active = False

    def _validated_scan_odom(self, scan_odom):
        if scan_odom is None:
            return None
        cx, cy, cth = float(getattr(self, "odom_x", 0.0)), float(getattr(self, "odom_y", 0.0)), float(getattr(self, "odom_th", 0.0))
        if scan_odom_valid(scan_odom, cx, cy, cth, wrap_angle):
            return scan_odom
        self.get_logger().warning(f"[LOC_RECOVER] Ignoring stale scan_odom=({float(scan_odom[0]):.2f},{float(scan_odom[1]):.2f},{float(scan_odom[2]):.2f}) vs live odom=({cx:.2f},{cy:.2f},{cth:.2f})")
        return None

    def _scan_too_stale_for_reloc(self, force_global: bool) -> bool:
        if stop_ev_is_set(getattr(self, "lds_stalled_ev", None)):
            return True
        return (not force_global) and float(getattr(self, "_last_scan_ts", 0.0)) > 0.0 and (time.monotonic() - float(self._last_scan_ts)) > 8.0

    def _run_reloc_match(self, smap, ranges, cur_x, cur_y, cur_yaw, force_global, lx_off, ly_off, aux=None, allow_wide: bool = True, allow_full_yaw: bool = True) -> dict:
        if force_global:
            return self._match_scan_chamfer(smap, ranges, cur_x, cur_y, cur_yaw, force_global=True, laser_x=lx_off, laser_y=ly_off, aux=aux, min_range=float(getattr(self, "lds_min_range_m", 0.16)), max_range=float(getattr(self, "lds_max_range_m", 5.05)), blind_sectors=(getattr(self, "kinematics", None) or {}).get("blind_sectors_deg"))
        return self._chamfer_track_step(smap, ranges, cur_x, cur_y, cur_yaw, allow_wide=allow_wide, allow_full_yaw=allow_full_yaw, laser_x=lx_off, laser_y=ly_off, allow_global=False, aux=aux, **self._chamfer_deskew_kwargs())

    def _reloc_apply_accepted(self, res: dict, scan_odom, scan_seq, cur_x: float, cur_y: float, cur_yaw: float) -> dict:
        bx, by, byaw = res["best_x"], res["best_y"], res["best_yaw"]
        self._set_map_pose(bx, by, byaw, is_pose_fix=True, **self._odom_kw(scan_odom))
        self._last_localized_scan_seq, self._high_err_streak, self._drift_fix_needed = scan_seq, 0, False
        self.get_logger().warning(f"[LOC_RECOVER] tier={res.get('tier', 0)} old=({cur_x:.2f},{cur_y:.2f},{cur_yaw:.2f}) err={res['cur_err']:.3f}m -> new=({bx:.2f},{by:.2f},{byaw:.2f}) err={res['best_err']:.3f}m (dpos={res['dpos']:.2f}m, dyaw={res['dyaw_deg']:+.1f}deg)")
        return {"reseeded": True, "old_amcl": [round(cur_x, 3), round(cur_y, 3), round(cur_yaw, 3)], "old_err": res["cur_err"], "new_amcl": list(self.amcl_pose), "new_err": res["best_err"]}

    def _reloc_locked(self, smap, force_global: bool, allow_wide: bool, allow_full_yaw: bool):
        ranges, scan_odom, scan_seq = self._snapshot_scan_and_map()
        scan_odom = self._validated_scan_odom(scan_odom)
        cur_x, cur_y, cur_yaw = self._pose_from_scan_odom(scan_odom)
        res = self._run_reloc_match(smap, ranges, cur_x, cur_y, cur_yaw, force_global, *self._laser_offset(), aux=self._build_chamfer_aux(scan_seq=scan_seq), allow_wide=allow_wide, allow_full_yaw=allow_full_yaw)
        if not (res.get("ok") and res.get("accept")):
            return self._reloc_rejected_dict(res, force_global), False
        if reloc_jump_rejected(res, force_global):
            self.get_logger().warning(f"[LOC_RECOVER] Rejected excessive tier={res.get('tier', 0)} jump (dpos={float(res.get('dpos', 0.0)):.3f}m, dyaw={float(res.get('dyaw_deg', 0.0)):+.1f}deg, err={res.get('best_err', 9.9):.3f}m)")
            return {"reseeded": False, "cur_err": res.get("cur_err"), "best_err": res.get("best_err"), "reason": "excessive_jump"}, False
        return self._reloc_apply_accepted(res, scan_odom, scan_seq, cur_x, cur_y, cur_yaw), True

    def _auto_relocalize_if_drifted(self, force_global: bool = False, allow_wide: bool = True, allow_full_yaw: bool = True) -> dict:
        """Detect pose drift via Chamfer scan-to-map matcher and update map->odom TF directly."""
        stale = self._scan_too_stale_for_reloc(force_global)
        smap = None if stale else self._guard_load_map()
        if smap is None:
            return {"reseeded": False, "reason": reloc_missing_map_reason(stale)}
        with (getattr(self, "_loc_lock", None) or nullcontext()):
            out, applied = self._reloc_locked(smap, force_global, allow_wide, allow_full_yaw)
        if applied:
            self._clear_costmaps()
            self._wait_fresh_scan(timeout=2.5)
        return out

    def _check_pending_yaw_sign(self, sgn: int, now_c: float) -> bool:
        same = int(getattr(self, "_pending_yaw_sign", 0)) == sgn
        ok = same and (now_c - float(getattr(self, "_pending_yaw_ts", 0.0))) <= 1.8
        self._pending_yaw_sign, self._pending_yaw_ts = sgn, now_c
        return ok

    def _confirm_large_yaw_step(self, raw_dyaw_deg: float, best_err: float, is_clean: bool, now_c: float) -> bool:
        if abs(raw_dyaw_deg) < 8.0 or (best_err < 0.050 and is_clean):
            self._pending_yaw_sign = 0
            return True
        return self._check_pending_yaw_sign(1 if raw_dyaw_deg > 0.0 else -1, now_c)

    def _compute_moving_tier1_step(self, cur_x: float, cur_y: float, cur_yaw: float, res: dict, now_c: float) -> tuple:
        """Compute per-scan moving Tier-1 pose step with crisp heading relock and outlier guard."""
        bx, by, byaw = float(res["best_x"]), float(res["best_y"]), float(res["best_yaw"])
        raw_dpos, raw_dyaw_deg = math.hypot(bx - cur_x, by - cur_y), math.degrees(wrap_angle(byaw - cur_yaw))
        best_err, is_clean = float(res.get("best_err", 9.9)), self.motion_profile in ("clean", "edge")
        if not self._confirm_large_yaw_step(raw_dyaw_deg, best_err, is_clean, now_c):
            return (cur_x, cur_y, cur_yaw, True)
        gains = self._tier1_gains(is_clean, best_err, float(res.get("best_inlier", 0.0)))
        return clamped_tier1_pose(cur_x, cur_y, cur_yaw, bx, by, byaw, gains, raw_dpos, raw_dyaw_deg, wrap_angle)

    def _guard_blocked(self) -> bool:
        stalled = stop_ev_is_set(getattr(self, "lds_stalled_ev", None))
        return bool(self.busy_maneuver in ("dock_backup", "undock") or self.wheel_drops or stalled)

    def _guard_mode_paused(self) -> bool:
        return bool(getattr(self, "_stationary_fix_active", False) or getattr(self, "_in_corner_maneuver", False) or int(getattr(self, "esp_mode", 0)) in (3, 4))

    def _guard_should_run(self) -> bool:
        return guard_active_base(self.engaged, self.auto_mode, self.mode, self._guard_blocked()) and not self._guard_mode_paused()

    def _resolve_guard_step(self, cur_x: float, cur_y: float, cur_yaw: float, ox: float, oy: float, oth: float, res: dict, is_stationary: bool, now_c: float):
        bx, by, byaw = res["best_x"], res["best_y"], res["best_yaw"]
        tier, raw_dpos, raw_dyaw_deg = int(res.get("tier", 1)), math.hypot(bx - cur_x, by - cur_y), math.degrees(wrap_angle(byaw - cur_yaw))
        if tier == 1 and not is_stationary:
            self._pending_rec_tf = None
            return self._compute_moving_tier1_step(cur_x, cur_y, cur_yaw, res, now_c)
        if is_tier2_large_step(tier, raw_dpos, raw_dyaw_deg):
            return self._confirm_moving_recovery_step(bx, by, byaw, ox, oy, oth, cur_x, cur_y, cur_yaw, res, tier, raw_dpos, raw_dyaw_deg, now_c)
        self._pending_yaw_sign, self._pending_rec_tf = 0, None
        return (bx, by, byaw, False)

    def _confirm_moving_recovery_step(self, bx, by, byaw, ox, oy, oth, cur_x, cur_y, cur_yaw, res, tier, raw_dpos, raw_dyaw_deg, now_c):
        if reject_excessive_recovery_jump(tier, raw_dpos, raw_dyaw_deg, res, getattr(self, "motion_profile", "")):
            self._pending_rec_tf = None
            return (cur_x, cur_y, cur_yaw, True)
        self._pending_yaw_sign = 0
        confirmed, self._pending_rec_tf = confirm_pending_recovery(getattr(self, "_pending_rec_tf", None), bx, by, byaw, ox, oy, oth, now_c)
        return (bx, by, byaw, False) if confirmed else (cur_x, cur_y, cur_yaw, True)

    def _check_rear_impact_from_guard(self, res: dict, skip_pose_fix: bool, tier: int):
        now = time.monotonic()
        if not self._rear_impact_eligible(skip_pose_fix, tier, now) or not rear_impact_metrics_ok(res):
            return
        self._send_line("#STOP_WHEELS")
        self._record_rear_obstacle()
        self._last_rear_collision_ts = now
        self.move_done_ev.set(); self.bumper_ev.set()
        self.get_logger().warning(f"[REAR_IMPACT] Sudden odom-vs-LIDAR mismatch while backing (dpos={float(res['dpos']):.2f}m, dyaw={abs(float(res['dyaw_deg'])):.1f}deg, err={res['cur_err']:.3f}->{res['best_err']:.3f}m) -> stopped wheels & marked rear obstacle")

    def _hazard_cancel_set(self) -> bool:
        ev = getattr(self, "goal_cancel_ev", None)
        return ev is not None and ev.is_set()

    def _check_terrain_hazard_from_guard(self, res: dict, now_c: float, abs_vth: float = 0.0):
        if self._hazard_cancel_set() or not terrain_hazard_eligible(int(getattr(self, "esp_mode", 0)), getattr(self, "busy_maneuver", None), bool(getattr(self, "_in_corner_maneuver", False)), now_c, float(getattr(self, "_last_corner_maneuver_end_ts", 0.0)), float(getattr(self, "_last_terrain_hazard_ts", 0.0))):
            self._terrain_slip_win = []
            return
        tilt = max(abs(float(getattr(self, "tilt_pitch_deg", 0.0))), abs(float(getattr(self, "tilt_roll_deg", 0.0))))
        eff_vth = max(abs(float(getattr(self, "vth", 0.0))), abs(float(abs_vth)))
        tripped, reason, self._terrain_slip_win = eval_terrain_hazard(
            res, list(getattr(self, "_terrain_slip_win", [])), now_c, float(getattr(self, "vx", 0.0)), eff_vth, tilt,
            tilt_thresh_deg=float(getattr(self, "terrain_tilt_thresh_deg", 3.5)),
        )
        if not tripped:
            return
        self._last_terrain_hazard_ts = self._last_bump_ts = now_c
        self._send_line("#STOP_WHEELS"); self.snag_ev.set(); self.move_done_ev.set()
        if hasattr(self, "_notify_motion"):
            self._notify_motion()
        self.get_logger().warning(f"[TERRAIN_HAZARD] Odom-vs-LIDAR mismatch ({reason}) -> stopped wheels & escaping hazard")

    def _handle_guard_accepted(self, cur_x, cur_y, cur_yaw, ox, oy, oth, res, is_stationary, now_c, abs_vth: float = 0.0):
        tier = int(res.get("tier", 1))
        nx, ny, nyaw, skip = self._resolve_guard_step(cur_x, cur_y, cur_yaw, ox, oy, oth, res, is_stationary, now_c)
        if not skip:
            self._high_err_streak, self._drift_fix_needed = 0, False
            self._set_map_pose(nx, ny, nyaw, ox=ox, oy=oy, oth=oth, reproject_scan=True, is_pose_fix=True)
        elif float(res.get("cur_err", 0.0)) < 0.22:
            self._drift_fix_needed = False
        self._check_rear_impact_from_guard(res, skip, tier)
        self._check_terrain_hazard_from_guard(res, now_c, abs_vth=abs_vth)
        lvl, msg, set_reseed = format_guard_accepted_log(cur_x, cur_y, cur_yaw, res, tier, skip)
        if set_reseed:
            self._last_reseed_ts = time.monotonic()
        if lvl is not None:
            getattr(self.get_logger(), lvl)(msg)
        return skip

    def _log_drift_guard_state(self, streak: int, cur_err: float, cur_trim: float, pending_rec_active: bool):
        if is_drift_or_pending(streak, pending_rec_active) and cur_trim >= 0.12:
            self._drift_fix_needed = True
        if streak >= 4 and cur_trim >= 0.14:
            self.get_logger().warning(f"[LOC_DRIFT_GUARD] Persistent drift (streak={streak}, err={cur_err:.3f}m)")

    def _update_drift_streak(self, res: dict, pending_rec_active: bool):
        cur_err = float(res.get("cur_err", 0.0))
        if cur_err <= 0.065:
            self._terrain_slip_win = []
        if cur_err <= 0.16:
            self._high_err_streak, self._drift_fix_needed = 0, False
            return
        if is_local_clutter_only(res):
            self._drift_fix_needed = False
            return
        streak = int(getattr(self, "_high_err_streak", 0)) + 1
        self._high_err_streak = streak
        self._run_max_drift_streak = max(int(getattr(self, "_run_max_drift_streak", 0)), streak)
        if not self._drift_update_skipped(cur_err):
            self._log_drift_guard_state(streak, cur_err, float(res.get("cur_trim_err", cur_err)), pending_rec_active)

    def _guard_env_update_ready(self, res: dict, abs_vth: float, now_c: float) -> bool:
        return guard_env_ready(res, bool(getattr(self, "_in_corner_maneuver", False)), int(getattr(self, "esp_mode", 0)), abs_vth, float(getattr(self, "vth", 0.0)), float(res.get("dyaw_deg", 0.0)), now_c - float(getattr(self, "_last_live_env_ts", 0.0)))

    def _extract_env_pose_stats(self, res: dict, cur_x: float, cur_y: float, cur_yaw: float): return env_pose_stats_tuple(res, cur_x, cur_y, cur_yaw)
    def _guard_skip_stationary(self, ox: float, oy: float, oth: float, is_stationary: bool, now_c: float) -> bool: return stationary_skip_due(getattr(self, "_last_chamfer_odom", None), float(getattr(self, "_last_chamfer_err", 9.9)), float(getattr(self, "_last_chamfer_run_ts", 0.0)), ox, oy, oth, is_stationary, now_c, wrap_angle)
    def _global_reloc_allowed(self, allow_rec: bool) -> bool: return allow_rec and self.busy_maneuver is not None and self.motion_profile not in ("clean", "edge") and int(getattr(self, "_high_err_streak", 0)) >= 8
    def _guard_scan_too_fast(self, abs_vth: float, valid: int) -> bool: return guard_scan_too_fast(abs_vth, float(getattr(self, "vth", 0.0)), valid)
    def _chamfer_deskew_kwargs(self) -> dict: return chamfer_deskew_kwargs(float(getattr(self, "vx", 0.0)), float(getattr(self, "vth", 0.0)), float(getattr(self, "lds_hz", 5.0)), getattr(self, "kinematics", None) or {}, float(getattr(self, "lds_min_range_m", 0.16)), float(getattr(self, "lds_max_range_m", 5.05)))
    def _guard_load_map(self): return self._load_lidar_map() if hasattr(self, "_load_lidar_map") else self._load_static_map()
    def _odom_kw(self, scan_odom) -> dict: return odom_kw_dict(scan_odom)
    @staticmethod
    def _reloc_rejected_dict(res: dict, force_global: bool) -> dict: return reloc_rejected_payload(res, force_global)
    def _tier1_gains(self, is_clean: bool, best_err: float, best_inlier: float) -> tuple: return tier1_gains(is_clean, best_err, best_inlier)
    def _rear_impact_eligible(self, skip_pose_fix: bool, tier: int, now: float) -> bool: return rear_impact_ok(skip_pose_fix, tier, self.vx, self._in_corner_maneuver, now, self._last_corner_maneuver_end_ts, self._last_bump_ts)
    def _drift_update_skipped(self, cur_err: float) -> bool: return drift_update_skipped(self.motion_profile, bool(getattr(self, "_in_corner_maneuver", False)), cur_err)

    def _maybe_guard_update_live_env(self, smap, ranges, cur_x, cur_y, cur_yaw, res, abs_vth, lx_off, ly_off, now_c, scan_seq=None):
        if not self._guard_env_update_ready(res, abs_vth, now_c):
            return
        ux, uy, uyaw, uerr, u_trim, u_inlier = self._extract_env_pose_stats(res, cur_x, cur_y, cur_yaw)
        self._last_chamfer_inlier = u_inlier
        mode = self._live_env_trust_mode(smap, ranges, ux, uy, uyaw, uerr, u_trim, u_inlier, max(abs_vth, abs(float(getattr(self, "vth", 0.0) or 0.0))), now_c, lx_off, ly_off)
        if mode != "none":
            self._last_live_env_ts = now_c
            self._commit_env_by_mode(mode, smap, ranges, ux, uy, uyaw, scan_seq, allow_persist=True)

    def _guard_recovery_flags(self, abs_vth: float, is_stationary: bool, now_c: float) -> tuple:
        p_rec = getattr(self, "_pending_rec_tf", None)
        pending_rec = p_rec is not None and (now_c - float(p_rec[0])) <= 12.0
        allow_rec = guard_can_allow_rec(abs_vth, is_stationary, self._last_reseed_ts, time.monotonic(), pending_rec)
        return pending_rec, allow_rec, self._global_reloc_allowed(allow_rec)

    def _apply_guard_result(self, smap, ranges, cur_x, cur_y, cur_yaw, ox, oy, oth, res, is_stationary, pending_rec, abs_vth, lx_off, ly_off, now_c, scan_seq):
        self._last_chamfer_err = float(res["best_err"]) if res.get("accept") else float(res.get("cur_err", 9.9))
        if guard_env_skip_or_run(res):
            self._last_chamfer_snapshot = None
        skip_env = bool(self._handle_guard_accepted(cur_x, cur_y, cur_yaw, ox, oy, oth, res, is_stationary, now_c, abs_vth=abs_vth)) if res.get("accept") else bool(self._update_drift_streak(res, pending_rec))
        if not skip_env:
            self._maybe_guard_update_live_env(smap, ranges, cur_x, cur_y, cur_yaw, res, abs_vth, lx_off, ly_off, now_c, scan_seq=scan_seq)

    def _run_chamfer_guard_locked(self, smap, ranges, ox, oy, oth, abs_vth, scan_seq, is_stationary: bool, now_c: float):
        if getattr(self, "_stationary_fix_active", False) or scan_seq <= int(getattr(self, "_last_localized_scan_seq", -1)):
            return
        cur_x, cur_y, cur_yaw = self._pose_from_scan_odom((ox, oy, oth))
        pending_rec, allow_rec, allow_global = self._guard_recovery_flags(abs_vth, is_stationary, now_c)
        lx_off, ly_off = self._laser_offset()
        res = self._chamfer_track_step(smap, ranges, cur_x, cur_y, cur_yaw, allow_wide=allow_rec, allow_full_yaw=is_stationary, laser_x=lx_off, laser_y=ly_off, allow_global=allow_global, aux=self._build_chamfer_aux(scan_seq=scan_seq), **self._chamfer_deskew_kwargs())
        self._last_localized_scan_seq, self._last_chamfer_run_ts, self._last_chamfer_odom = scan_seq, time.monotonic(), (ox, oy, oth)
        if res.get("ok"):
            self._apply_guard_result(smap, ranges, cur_x, cur_y, cur_yaw, ox, oy, oth, res, is_stationary, pending_rec, abs_vth, lx_off, ly_off, now_c, scan_seq)

    def _run_chamfer_guard_once(self, item, now_c: float):
        ranges, ox, oy, oth, abs_vth, valid, scan_seq = item[:7]
        if self._guard_scan_too_fast(abs_vth, valid):
            return
        is_stationary = is_stationary_vel(getattr(self, "vx", 0.0), getattr(self, "vth", 0.0))
        smap = None if self._guard_skip_stationary(ox, oy, oth, is_stationary, now_c) else self._guard_load_map()
        if smap is None:
            return
        with (getattr(self, "_loc_lock", None) or nullcontext()):
            self._run_chamfer_guard_locked(smap, ranges, ox, oy, oth, abs_vth, scan_seq, is_stationary, now_c)

    def _mapping_feed_eligible(self, item) -> bool:
        return bool(item) and getattr(self, "mode", "") == "mapping" and getattr(self, "_remap_2cm", None) is not None

    def _maybe_feed_mapping_scan(self, item):
        if not self._mapping_feed_eligible(item):
            return
        from driver.slam_2cm_feed import feed_zero_prior_2cm_scan
        svx, svth = mapping_feed_vel(item)
        try:
            feed_zero_prior_2cm_scan(self, item[0], (item[1], item[2], item[3]), scan_seq=item[6], scan_vx=svx, scan_vth=svth)
        except Exception as exc:
            self.get_logger().warning(f"Mapping 2cm scan feed failed: {exc}")

    def _pop_chamfer_item(self):
        with self._chamfer_lock:
            item, self._chamfer_scan = self._chamfer_scan, None
            return item

    def _run_chamfer_item_safe(self, item):
        if not item:
            return
        try:
            self._run_chamfer_guard_once(item, time.monotonic())
        except Exception as exc:
            self.get_logger().warning(f"Chamfer guard check failed: {exc}")

    def _dispatch_chamfer_item(self, item) -> None:
        if self._guard_should_run():
            self._run_chamfer_item_safe(item)
        else:
            self._maybe_feed_mapping_scan(item)

    def _chamfer_guard_step(self, stop_ev) -> None:
        self._chamfer_ev.wait(timeout=2.0)
        self._chamfer_ev.clear()
        if not stop_ev_is_set(stop_ev):
            self._dispatch_chamfer_item(self._pop_chamfer_item())

    def _chamfer_guard_loop(self):
        """Continuous Chamfer scan-to-map tracker woken on each incoming #S scan."""
        stop_ev = getattr(self, "_shutdown_ev", None)
        while not stop_ev_is_set(stop_ev):
            self._chamfer_guard_step(stop_ev)
