# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Passive live-environment LIDAR log-odds updates, obstacle stamping, and static commit."""

from contextlib import nullcontext
import math
import os
import time

import numpy as np
from PIL import Image

from driver.live_env_helpers import close_hit_flags, lookup_tilt_meta, project_scan_hits
from driver.live_env_scan_helpers import (
    build_session_obs_dict, clean_pose_far, clear_leg_mask_on, close_hits_ready, decay_static_hits_on_clear,
    env_reconcile_sig, ir_bias_significant, ir_wall_xy_for_kin, live_env_scan_blocked, log_if_committed, mask_diff_changed,
    maybe_assign_mask, nav2_sync_due, open_floor_free_mask, open_floor_ready,
    passthrough_eligible, pinned_hit_mask, rec_arr_or_base, remove_if_exists_safe,
    right_range_val, scan_has_free_rays, should_skip_commit, stamp_pt_side_effects,
    stamp_pt_too_close, sync_yml_if_ready, tilt_dropped_270, wall_sensor_ray_idx,
)
from furniture_map import commit_furniture_updates_to_static
from grid_ops import area_cells_for_m2
from map_layers import (
    _atomic_save_pgm, _mark_nav_lidar_discrepancies, _mirror_to_ha,
    _overlay_aux_ir_layers, build_ir_layer_array, load_aux_layers,
    load_sensor_features, merge_session_observations, save_sensor_features,
)


class LiveEnvScanMixin:
    def _persist_live_env_unlocked(self, smap: dict):
        _, pgm_p = self._env_paths()
        os.makedirs(os.path.dirname(pgm_p), exist_ok=True)
        out_arr = rec_arr_or_base(getattr(self, "_env_reconciled_arr", None), smap)
        out_arr[self._env_added_mask], out_arr[self._env_cleared_mask] = 0, 255
        clear_leg_mask_on(out_arr, getattr(self, "_env_leg_cleared_mask", None), self._env_added_mask)
        tmp_pgm, yaml_p = f"{pgm_p}.tmp.{os.getpid()}.pgm", self._env_yaml_path()
        Image.fromarray(out_arr, mode="L").save(tmp_pgm, format="PPM")
        os.replace(tmp_pgm, pgm_p)
        res, ox, oy = float(smap.get("res", 0.05)), float(smap.get("ox", 0.0)), float(smap.get("oy", 0.0))
        yaml_txt = f"image: {os.path.basename(pgm_p)}\nresolution: {res:.6f}\norigin: [{ox:.6f}, {oy:.6f}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n"
        tmp_yml = f"{yaml_p}.tmp.{os.getpid()}.yaml"
        with open(tmp_yml, "w", encoding="utf-8") as yf:
            yf.write(yaml_txt)
        os.replace(tmp_yml, yaml_p)
        self._live_plan_map_cache, self._live_plan_map_ver = None, -1

    def _record_close_hits(self, hr: np.ndarray, hc: np.ndarray, inb_h: np.ndarray, rs, free: np.ndarray, h: int, w: int):
        chc = getattr(self, "_env_close_hit_counts", None)
        if not close_hits_ready(rs, chc, h, w):
            return
        cmask = inb_h & (rs <= 1.50)
        if not np.any(cmask):
            return
        c_flat = np.unique(hr[cmask] * w + hc[cmask])
        cr, cc = c_flat // w, c_flat % w
        ok = free[cr, cc] & (~self._env_structural_mask[cr, cc])
        if np.any(ok):
            chc[cr[ok], cc[ok]] += 1

    def _wall_add_guard_mask(self, occ_st, cur_cleared):
        if occ_st is not None and np.any(cur_cleared & occ_st):
            return self._dilate_8(occ_st & (~cur_cleared), 2)
        return self._env_structural_mask

    def _wall_restore_mask(self, wall_clr, occ_st, hr_u, hc_u, free_ok):
        if wall_clr is None or occ_st is None:
            return np.zeros_like(free_ok)
        return wall_clr[hr_u, hc_u] & occ_st[hr_u, hc_u] & (self._env_log_odds[hr_u, hc_u] < 0.0)

    def _apply_scan_hit_log_odds(self, hr: np.ndarray, hc: np.ndarray, inb_h: np.ndarray, free: np.ndarray, h: int, w: int, rs=None):
        if not np.any(inb_h):
            return
        self._record_close_hits(hr, hc, inb_h, rs, free, h, w)
        occ_st, rev_unk, wall_clr, cur_cleared = getattr(self, "_env_occ_structural", None), getattr(self, "_env_wall_unk", None), getattr(self, "_env_wall_clearable", None), self._env_cleared_mask
        near_cleared_2 = self._dilate_8(cur_cleared, 2) if np.any(cur_cleared) else np.zeros((h, w), dtype=bool)
        h_flat, inv_idx = np.unique(hr[inb_h] * w + hc[inb_h], return_inverse=True)
        is_close_u, hr_u, hc_u = close_hit_flags(h_flat.size, inv_idx, rs, inb_h), h_flat // w, h_flat % w
        free_ok = free[hr_u, hc_u] & (~self._wall_add_guard_mask(occ_st, cur_cleared)[hr_u, hc_u])
        ic_ok = self._env_interior_clearable[hr_u, hc_u] & (~self._env_structural_mask[hr_u, hc_u])
        wall_restore_ok = self._wall_restore_mask(wall_clr, occ_st, hr_u, hc_u, free_ok)
        revealed_wall_ok = (rev_unk[hr_u, hc_u] & near_cleared_2[hr_u, hc_u]) if rev_unk is not None else np.zeros_like(free_ok)
        keep_h = free_ok | ic_ok | wall_restore_ok | revealed_wall_ok
        if np.any(keep_h):
            static_ic = (ic_ok[keep_h] & (~free[hr_u[keep_h], hc_u[keep_h]])) | wall_restore_ok[keep_h]
            self._commit_scan_hit_cells(hr_u[keep_h], hc_u[keep_h], static_ic, h, w, is_close=is_close_u[keep_h])

    def _commit_scan_hit_cells(self, hr_k: np.ndarray, hc_k: np.ndarray, static_ic: np.ndarray, h: int, w: int, is_close=None):
        nv = self._env_log_odds[hr_k, hc_k] + (np.where(is_close, 1.15, 0.85) if is_close is not None else 0.85)
        self._env_log_odds[hr_k, hc_k] = np.where(static_ic, np.minimum(0.0, nv), nv)
        self._bump_static_and_clear_free(hr_k, hc_k, static_ic, h, w)

    def _bump_static_and_clear_free(self, hr_k, hc_k, static_ic, h: int, w: int):
        shc = getattr(self, "_env_static_hit_counts", None)
        if shc is not None and np.any(static_ic):
            shc[hr_k[static_ic], hc_k[static_ic]] += 1
        frc = getattr(self, "_env_free_ray_counts", None)
        if frc is not None and frc.shape == (h, w):
            frc[hr_k, hc_k] = 0

    def _ray_cells_inb(self, tx_s: float, ty_s: float, steps: np.ndarray, cs: np.ndarray, ss: np.ndarray, mask: np.ndarray, ox: float, oy: float, inv_res: float, h: int, w: int):
        if not np.any(mask):
            return None, None
        fx, fy = (tx_s + steps[None, :] * cs[:, None])[mask], (ty_s + steps[None, :] * ss[:, None])[mask]
        fc, fr = np.rint((fx - ox) * inv_res).astype(np.int32), (h - 1) - np.rint((fy - oy) * inv_res).astype(np.int32)
        inb = (fr >= 0) & (fr < h) & (fc >= 0) & (fc < w)
        if not np.any(inb):
            return None, None
        flat = np.unique(fr[inb] * w + fc[inb])
        return flat // w, flat % w

    def _apply_free_clear_rays(self, tx_s: float, ty_s: float, rs_clear: np.ndarray, cs: np.ndarray, ss: np.ndarray, ox: float, oy: float, inv_res: float, h: int, w: int):
        if rs_clear.size == 0:
            return
        step_m = min(0.05, max(0.015, (1.0 / max(1e-3, float(inv_res))) * 0.9))
        steps = np.arange(0.22, float(np.max(rs_clear)), step_m, dtype=np.float32)
        fr_u, fc_u = self._ray_cells_inb(tx_s, ty_s, steps, cs, ss, steps[None, :] <= rs_clear[:, None], ox, oy, inv_res, h, w) if steps.size > 0 else (None, None)
        if fr_u is None:
            return
        pin_hit = pinned_hit_mask(getattr(self, "_env_bumper_pinned", None), fr_u, fc_u, h, w)
        decay = np.where(pin_hit, 0.0, np.where(self._env_log_odds[fr_u, fc_u] > 0.0, 0.55, np.where(self._env_interior_clearable[fr_u, fc_u], 0.45, 0.0)))
        nz = decay > 0.0
        if np.any(nz): self._env_log_odds[fr_u[nz], fc_u[nz]] -= decay[nz]
        decay_static_hits_on_clear(getattr(self, "_env_static_hit_counts", None), self._env_log_odds, self._env_interior_clearable, fr_u, fc_u, h, w)
        self._record_open_floor_rays(fr_u, fc_u, pin_hit, h, w)

    def _record_open_floor_rays(self, fr_u, fc_u, pin_hit, h: int, w: int):
        frc, bf = getattr(self, "_env_free_ray_counts", None), (getattr(self, "_env_base_smap", None) or {}).get("free")
        if not open_floor_ready(frc, bf, h, w):
            return
        of = bf[fr_u, fc_u] & (self._env_log_odds[fr_u, fc_u] <= 0.0) & (~pin_hit)
        if np.any(of):
            frc[fr_u[of], fc_u[of]] = np.minimum(10, frc[fr_u[of], fc_u[of]] + 1)

    def _decay_interior_tip(self, tx_s: float, ty_s: float, steps: np.ndarray, rs: np.ndarray, rs_valid_clear: np.ndarray, cs: np.ndarray, ss: np.ndarray, ox: float, oy: float, inv_res: float, h: int, w: int):
        mask_ic = (steps[None, :] > rs_valid_clear[:, None]) & (steps[None, :] <= np.maximum(0.22, rs[:, None] - 0.05))
        fri_u, fci_u = self._ray_cells_inb(tx_s, ty_s, steps, cs, ss, mask_ic, ox, oy, inv_res, h, w)
        if fri_u is None:
            return
        ic_hit = self._env_interior_clearable[fri_u, fci_u]
        if np.any(ic_hit):
            self._env_log_odds[fri_u[ic_hit], fci_u[ic_hit]] -= 0.45

    def _apply_scan_primary_rays(self, tx_s: float, ty_s: float, rs: np.ndarray, cs: np.ndarray, ss: np.ndarray, step_m: float, ox: float, oy: float, inv_res: float, h: int, w: int):
        rs_vc = np.maximum(0.22, rs - 0.12)
        self._apply_free_clear_rays(tx_s, ty_s, rs_vc, cs, ss, ox, oy, inv_res, h, w)
        steps = np.arange(0.22, float(np.max(rs)), step_m, dtype=np.float32)
        if steps.size > 0:
            self._decay_interior_tip(tx_s, ty_s, steps, rs, rs_vc, cs, ss, ox, oy, inv_res, h, w)

    def _apply_scan_free_rays(self, tx_s: float, ty_s: float, rs: np.ndarray, cs: np.ndarray, ss: np.ndarray, hit_backs_alcove: np.ndarray, ox: float, oy: float, inv_res: float, h: int, w: int, extra_clear: tuple = None):
        step_m = min(0.05, max(0.015, (1.0 / max(1e-3, float(inv_res))) * 0.9))
        if scan_has_free_rays(rs):
            self._apply_scan_primary_rays(tx_s, ty_s, rs, cs, ss, step_m, ox, oy, inv_res, h, w)
        if extra_clear is not None and extra_clear[0].size > 0:
            self._apply_free_clear_rays(tx_s, ty_s, extra_clear[0], extra_clear[1], extra_clear[2], ox, oy, inv_res, h, w)

    def _apply_wall_alcove_decay(self, *args, **kwargs):
        return

    def _nav2_live_sync_due(self, now_m: float, last_sync: float) -> bool:
        return nav2_sync_due(int(getattr(self, "_live_env_version", 0)), int(getattr(self, "_nav2_live_map_ver", -1)), now_m - last_sync, os.path.exists(self._env_yaml_path()))

    def _reconcile_sig_unchanged(self, now_m: float) -> bool:
        sig = env_reconcile_sig(getattr(self, "_env_log_odds", None))
        if sig == getattr(self, "_env_last_reconcile_sig", None) and (now_m - float(getattr(self, "_env_last_reconcile_ts", 0.0))) < 3.5:
            return True
        self._env_last_reconcile_ts, self._env_last_reconcile_sig = now_m, sig
        return False

    def _reconcile_throttle_skip(self, now_m: float, force_save: bool) -> bool:
        if force_save:
            return False
        return True if (now_m - float(getattr(self, "_env_last_save_ts", 0.0))) < 3.5 else self._reconcile_sig_unchanged(now_m)

    def _save_live_env_masks(self, smap, new_added, new_cleared, now_m, force_save, last_sync) -> bool:
        prev_add, prev_clr = self._env_added_mask, getattr(self, "_env_cleared_mask", None)
        self._env_added_mask, self._env_cleared_mask = new_added, new_cleared
        try:
            self._persist_live_env_unlocked(smap)
        except Exception as exc:
            self._env_added_mask, self._env_cleared_mask = prev_add, prev_clr
            self.get_logger().warning(f"Live env save failed: {exc}")
            return False
        self._live_env_added_cells, self._live_env_cleared_cells = int(np.sum(new_added)), int(np.sum(new_cleared))
        self._live_env_version, self._env_last_save_ts = int(getattr(self, "_live_env_version", 0)) + 1, now_m
        if force_save or (now_m - last_sync) >= 3.5:
            self._env_last_nav2_sync_ts = now_m
            self._sync_nav2_live_map_async(self._env_yaml_path())
        self.get_logger().info(f"[LIVE_ENV] Updated live furniture map v{self._live_env_version}: +{self._live_env_added_cells} occ / -{self._live_env_cleared_cells} cleared cells")
        return True

    def _try_persist_diff(self, smap: dict, free: np.ndarray, force_save: bool, now_m: float, last_sync: float) -> bool:
        new_added, new_cleared = self._compute_live_env_masks(free)
        diff_n = int(np.sum(new_added != self._env_added_mask) + np.sum(new_cleared != self._env_cleared_mask))
        min_diff = 1 if force_save else area_cells_for_m2(0.015, float(smap.get("res", 0.05)), min_cells=6)
        return self._save_live_env_masks(smap, new_added, new_cleared, now_m, force_save, last_sync) if diff_n >= min_diff else False

    def _maybe_persist_live_env(self, smap: dict, free: np.ndarray, force_save: bool) -> bool:
        now_m, last_sync = time.monotonic(), float(getattr(self, "_env_last_nav2_sync_ts", 0.0))
        if not self._reconcile_throttle_skip(now_m, force_save) and self._try_persist_diff(smap, free, force_save, now_m, last_sync):
            return True
        if self._nav2_live_sync_due(now_m, last_sync):
            self._env_last_nav2_sync_ts = now_m
            self._sync_nav2_live_map_async(self._env_yaml_path())
        return False

    @staticmethod
    def _near_struct_dist_cell(smap: dict, sdm, wx: float, wy: float, max_d: float = 0.15) -> bool:
        h, w, res, ox, oy = int(smap["h"]), int(smap["w"]), float(smap["res"]), float(smap["ox"]), float(smap["oy"])
        rr, cc = (h - 1) - int(round((wy - oy) / res)), int(round((wx - ox) / res))
        return 0 <= rr < h and 0 <= cc < w and float(sdm[rr, cc]) <= max_d

    @staticmethod
    def _ray_far_enough(ranges: list, ray) -> bool:
        return ray is not None and math.isfinite(float(ranges[ray])) and float(ranges[ray]) >= 0.45

    def _check_lidar_passthrough_obs(self, smap: dict, ranges: list, ir_mm: float, wx: float, wy: float, rth: float):
        sdm = getattr(self, "_env_struct_dist_map", None)
        ray = wall_sensor_ray_idx(getattr(self, "kinematics", None))
        if passthrough_eligible(ir_mm, ranges, sdm) and self._ray_far_enough(ranges, ray) and self._near_struct_dist_cell(smap, sdm, wx, wy):
            self._session_passthrough_obs.append({"x": wx, "y": wy, "yaw": rth})

    def _record_clean_pose(self, rx: float, ry: float):
        clean_poses = getattr(self, "_session_clean_poses", None)
        if clean_poses is None or (time.monotonic() - float(getattr(self, "_last_bump_ts", 0.0))) <= 2.5:
            return
        if clean_pose_far(clean_poses, rx, ry):
            clean_poses.append((float(rx), float(ry)))

    def _forward_ir_to_2cm(self, ranges: list, rx: float, ry: float, rth: float, ir_mm: float, lds_mm: float):
        builder = getattr(self, "_remap_2cm", None)
        if builder is None or not hasattr(builder, "record_ir_sample"):
            return
        from chassis_geom import _opt_float, chassis_half_w_m, normalize_wall_sensor
        kin = getattr(self, "kinematics", None)
        builder.record_ir_sample(rx, ry, rth, ir_mm, lds_mm, right_range_val(ranges, wall_sensor_ray_idx(kin)), wall_zero_mm=_opt_float(kin, "wall_sensor_zero_mm", 0.0), d_half_w=chassis_half_w_m(kin), wall_sensor=normalize_wall_sensor(kin))

    def _record_ir_bias_and_forward(self, smap: dict, ranges: list, rx: float, ry: float, rth: float, ir_mm: float, lds_mm: float, wx: float, wy: float):
        if ir_bias_significant(ir_mm, lds_mm):
            self._session_ir_bias_obs.append({"x": wx, "y": wy, "yaw": rth, "ir_minus_lds_mm": ir_mm - lds_mm})
        self._check_lidar_passthrough_obs(smap, ranges, ir_mm, wx, wy, rth)
        self._forward_ir_to_2cm(ranges, rx, ry, rth, ir_mm, lds_mm)

    def _record_ir_discrepancies(self, smap: dict, ranges: list, rx: float, ry: float, rth: float, tilt_dropped=None):
        if getattr(self, "motion_profile", "") != "edge" and not getattr(self, "parallel_slam", False):
            return
        ir_mm, lds_mm = float(getattr(self, "wall_sensor_mm", 255.0)), float(getattr(self, "lds_wall_gap_mm", -1.0))
        kin = getattr(self, "kinematics", None)
        ray = wall_sensor_ray_idx(kin)
        wxy = None if tilt_dropped_270(tilt_dropped, ray) else ir_wall_xy_for_kin(kin, rx, ry, rth)
        if wxy is not None:
            self._record_ir_bias_and_forward(smap, ranges, rx, ry, rth, ir_mm, lds_mm, wxy[0], wxy[1])
        self._record_clean_pose(rx, ry)

    def _resolve_tilt_clear_rays(self, degs: np.ndarray, rth: float, tilt_dropped, clear_reach):
        if tilt_dropped is None or clear_reach is None:
            return None
        td, cr = np.asarray(tilt_dropped, dtype=bool)[degs], np.asarray(clear_reach, dtype=np.float32)[degs]
        sel = td & np.isfinite(cr) & (cr >= 0.22)
        if not np.any(sel):
            return None
        angs = float(rth) + np.radians(degs[sel]).astype(np.float32)
        return np.minimum(cr[sel], 3.80), np.cos(angs), np.sin(angs)

    def _extract_scan_tilt_meta(self, tilt_dropped, clear_reach, scan_seq=None) -> tuple:
        if tilt_dropped is not None and clear_reach is not None:
            return tilt_dropped, clear_reach
        return lookup_tilt_meta(getattr(self, "_scan_tilt_by_seq", None), getattr(self, "_chamfer_lock", None), scan_seq)

    def _project_scan_hits(self, ranges: list, rx: float, ry: float, rth: float, smap: dict, max_r: float, degs: np.ndarray):
        return project_scan_hits(ranges, rx, ry, rth, *self._laser_offset(), smap, max_r, degs, min_r=float(getattr(self, "lds_min_range_m", 0.16)))

    def _integrate_close_hits_only(self, smap: dict, ranges: list, rx: float, ry: float, rth: float, force_save: bool, allow_persist: bool) -> bool:
        rs, _cs, _ss, _tx, _ty, hr, hc, inb_h = self._project_scan_hits(ranges, rx, ry, rth, smap, 1.50, np.arange(0, min(360, len(ranges))))
        if rs.size < 4:
            return False
        self._apply_scan_hit_log_odds(hr, hc, inb_h, smap["free"], int(smap["h"]), int(smap["w"]), rs=rs)
        np.clip(self._env_log_odds, -4.0, 6.0, out=self._env_log_odds)
        return self._maybe_persist_live_env(smap, smap["free"], force_save) if allow_persist else False

    def _full_scan_hit_backs(self, hr, hc, inb_h, h: int, w: int):
        near_sf = getattr(self, "_env_near_static_free", None)
        return (inb_h & near_sf[np.clip(hr, 0, h - 1), np.clip(hc, 0, w - 1)]) if near_sf is not None else inb_h

    def _integrate_full_scan(self, smap: dict, ranges: list, rx: float, ry: float, rth: float, force_save: bool, tilt_dropped, clear_reach, allow_persist: bool) -> bool:
        h, w, res, ox, oy, degs = int(smap["h"]), int(smap["w"]), float(smap["res"]), float(smap["ox"]), float(smap["oy"]), np.arange(0, min(360, len(ranges)))
        rs, cs, ss, tx_s, ty_s, hr, hc, inb_h = self._project_scan_hits(ranges, rx, ry, rth, smap, 3.80, degs)
        extra_clear = self._resolve_tilt_clear_rays(degs[::2], rth, tilt_dropped, clear_reach)
        if rs.size < 10 and (extra_clear is None or extra_clear[0].size < 4):
            return False
        self._apply_scan_hit_log_odds(hr, hc, inb_h, smap["free"], h, w, rs=rs)
        self._apply_scan_free_rays(tx_s, ty_s, rs, cs, ss, self._full_scan_hit_backs(hr, hc, inb_h, h, w), ox, oy, 1.0 / res, h, w, extra_clear=extra_clear)
        np.clip(self._env_log_odds, -4.0, 6.0, out=self._env_log_odds)
        self._record_ir_discrepancies(smap, ranges, rx, ry, rth, tilt_dropped=tilt_dropped)
        return self._maybe_persist_live_env(smap, smap["free"], force_save) if allow_persist else False

    def _integrate_scan_locked(self, smap: dict, ranges: list, rx: float, ry: float, rth: float, force_save: bool, tilt_dropped, clear_reach, scan_seq, allow_persist: bool, close_hits_only: bool = False) -> bool:
        if not self._ensure_live_env_grid(smap):
            return False
        if close_hits_only:
            return self._integrate_close_hits_only(smap, ranges, rx, ry, rth, force_save, allow_persist)
        td, cr = self._extract_scan_tilt_meta(tilt_dropped, clear_reach, scan_seq=scan_seq)
        return self._integrate_full_scan(smap, ranges, rx, ry, rth, force_save, td, cr, allow_persist)

    def _update_live_env_from_scan(self, smap: dict, ranges: list, rx: float, ry: float, rth: float, force_save: bool = False, tilt_dropped=None, clear_reach=None, scan_seq=None, allow_persist: bool = True, close_hits_only: bool = False) -> bool:
        """Passively accumulate localized LIDAR hits (& free rays unless close_hits_only) into live overlay."""
        if smap is None or ranges is None or live_env_scan_blocked(self, scan_seq=scan_seq):
            return False
        with (getattr(self, "_env_lock", None) or nullcontext()):
            return self._integrate_scan_locked(smap, ranges, rx, ry, rth, force_save, tilt_dropped, clear_reach, scan_seq, allow_persist, close_hits_only=close_hits_only)

    def _stamp_single_pt(self, row: int, col: int, delta: float, pin_bumper: bool, pinned, h: int, w: int):
        self._env_log_odds[row, col] = min(6.0, max(0.0, float(self._env_log_odds[row, col])) + delta)
        stamp_pt_side_effects(row, col, getattr(self, "_env_leg_cleared_mask", None), pin_bumper, pinned, h, w)

    @staticmethod
    def _stamp_cell_ok(row: int, col: int, h: int, w: int, free, struct_mask) -> bool:
        return 0 <= row < h and 0 <= col < w and bool(free[row, col]) and not bool(struct_mask[row, col])

    def _stamp_one_world_pt(self, mx, my, smap: dict, free, struct_mask, pinned, delta: float, min_d: float, rx: float, ry: float, pin_bumper: bool) -> int:
        if stamp_pt_too_close(min_d, mx, my, rx, ry):
            return 0
        h, w, res, ox, oy = int(smap["h"]), int(smap["w"]), float(smap["res"]), float(smap["ox"]), float(smap["oy"])
        col, row = int(round((float(mx) - ox) / res)), (h - 1) - int(round((float(my) - oy) / res))
        if not self._stamp_cell_ok(row, col, h, w, free, struct_mask):
            return 0
        self._stamp_single_pt(row, col, delta, pin_bumper, pinned, h, w)
        return 1

    def _stamp_pts_unlocked(self, smap: dict, pts: list, delta: float, min_dist_robot: float = 0.0, pin_bumper: bool = False) -> int:
        free = smap["free"]
        struct_mask = getattr(self, "_env_structural_mask", np.zeros((int(smap["h"]), int(smap["w"])), dtype=bool))
        pinned = getattr(self, "_env_bumper_pinned", None)
        rx, ry = (float(self.amcl_pose[0]), float(self.amcl_pose[1])) if min_dist_robot > 0.0 else (0.0, 0.0)
        return sum(self._stamp_one_world_pt(mx, my, smap, free, struct_mask, pinned, delta, min_dist_robot, rx, ry, pin_bumper) for mx, my in pts)

    def _stamp_confirmed_pts_locked(self, smap: dict, pts: list) -> int:
        if not self._ensure_live_env_grid(smap):
            return 0
        stamped = self._stamp_pts_unlocked(smap, pts, 2.5, pin_bumper=True)
        if stamped > 0:
            sm = getattr(self, "_env_structural_mask", np.zeros((int(smap["h"]), int(smap["w"])), dtype=bool))
            self._commit_bumper_stamp_unlocked(smap, smap["free"], sm, "[LIVE_ENV] Stamped confirmed bumper obstacle")
        return stamped

    def _stamp_confirmed_obstacle_to_live_env(self, pts: list):
        """Stamp confirmed low/soft bumper obstacles into live_env log-odds so Nav2 persists them."""
        smap = self._load_static_map() if pts else None
        if smap is None:
            return
        with (getattr(self, "_env_lock", None) or nullcontext()):
            stamped = self._stamp_confirmed_pts_locked(smap, pts)
        sync_yml_if_ready(self, stamped, os)

    def _save_bumper_stamp_masks(self, smap, new_added, new_cleared, log_prefix: str) -> bool:
        prev_add, prev_clr = self._env_added_mask, getattr(self, "_env_cleared_mask", None)
        self._env_added_mask = new_added
        maybe_assign_mask(self, "_env_cleared_mask", new_cleared)
        try:
            self._persist_live_env_unlocked(smap)
        except Exception as exc:
            self._env_added_mask, self._env_cleared_mask = prev_add, prev_clr
            self.get_logger().warning(f"Live env bumper save failed: {exc}")
            return False
        self._live_env_added_cells = int(np.sum(new_added))
        maybe_assign_mask(self, "_live_env_cleared_cells", int(np.sum(new_cleared)) if new_cleared is not None else None)
        self._live_env_version, self._env_last_save_ts = int(getattr(self, "_live_env_version", 0)) + 1, time.monotonic()
        self.get_logger().info(f"{log_prefix} v{self._live_env_version}: +{self._live_env_added_cells} occ cells")
        return True

    def _commit_bumper_stamp_unlocked(self, smap: dict, free: np.ndarray, struct_mask: np.ndarray, log_prefix: str) -> bool:
        self._env_dirty, self._live_plan_map_ver = True, -1
        has_ic = getattr(self, "_env_interior_clearable", None) is not None
        new_added, new_cleared = self._compute_live_env_masks(free) if has_ic else ((~struct_mask) & free & (self._env_log_odds >= 2.2), getattr(self, "_env_cleared_mask", None))
        changed = mask_diff_changed(new_added, self._env_added_mask) or mask_diff_changed(new_cleared, self._env_cleared_mask)
        return self._save_bumper_stamp_masks(smap, new_added, new_cleared, log_prefix) if changed else False

    def _stamp_live_env_obstacle(self, pts: list) -> bool:
        """Stamp confirmed recurring bumper obstacle points into the live furniture overlay."""
        smap = self._load_static_map() if pts else None
        if smap is None:
            return False
        with (getattr(self, "_env_lock", None) or nullcontext()):
            ok = self._stamp_live_env_locked(smap, pts)
        return ok

    def _stamp_live_env_locked(self, smap: dict, pts: list) -> bool:
        if not self._ensure_live_env_grid(smap):
            return False
        self._stamp_pts_unlocked(smap, pts, 3.5, min_dist_robot=0.16, pin_bumper=True)
        ok = self._commit_bumper_stamp_unlocked(smap, smap["free"], self._env_structural_mask, "[LIVE_ENV] Stamped bumper obstacle in live map")
        if ok:
            self._env_last_nav2_sync_ts = time.monotonic()
            self._sync_nav2_live_map_async(self._env_yaml_path())
        return ok

    def _rebuild_ir_from_features(self, maps_dir: str, map_pgm: str, feats: dict, base_smap: dict):
        lidar_pgm = os.path.join(maps_dir, "map_lidar.pgm")
        src_lidar = lidar_pgm if os.path.exists(lidar_pgm) else map_pgm
        if not os.path.exists(src_lidar):
            return
        with Image.open(src_lidar) as im:
            lidar_arr = np.array(im.convert("L"), dtype=np.uint8)
        with Image.open(map_pgm if os.path.exists(map_pgm) else src_lidar) as nim:
            nav_arr = np.array(nim.convert("L"), dtype=np.uint8)
        ir_arr = build_ir_layer_array(feats, lidar_arr.shape[0], lidar_arr.shape[1], float(base_smap["res"]), float(base_smap["ox"]), float(base_smap["oy"]), lidar_arr=lidar_arr)
        _overlay_aux_ir_layers(ir_arr, load_aux_layers(maps_dir, lidar_arr.shape) or {}, None)
        _mark_nav_lidar_discrepancies(ir_arr, nav_arr, lidar_arr, float(base_smap["res"]))
        ir_p = os.path.join(maps_dir, "map_ir.pgm")
        _atomic_save_pgm(ir_p, ir_arr)
        _mirror_to_ha(ir_p, maps_dir)

    def _commit_sensor_features_unlocked(self, map_pgm: str, base_smap: dict) -> dict:
        obs, clear_pts = build_session_obs_dict(self), list(getattr(self, "_session_clean_poses", []) or [])
        if not any(obs.values()) and not clear_pts:
            return {}
        maps_dir = os.path.dirname(map_pgm)
        sf_path = os.path.join(maps_dir, "sensor_features.json")
        feats, stats = merge_session_observations(load_sensor_features(sf_path), obs, clear_pts=clear_pts)
        save_sensor_features(feats, sf_path)
        _mirror_to_ha(sf_path, maps_dir)
        self._rebuild_ir_from_features(maps_dir, map_pgm, feats, base_smap)
        return stats

    def _run_furniture_commit_unlocked(self, base_smap: dict, islands: list, log_odds) -> dict:
        from web.paths import active_paths
        map_pgm = getattr(self, "map_pgm_path", None) or (os.path.join(self._maps_base_dir(), "map.pgm") if hasattr(self, "_maps_base_dir") else active_paths()["map_pgm"])
        maps_dir = os.path.dirname(map_pgm)
        disp_pgm, lidar_pgm = os.path.join(maps_dir, "map_display.pgm"), os.path.join(maps_dir, "map_lidar.pgm")
        res = commit_furniture_updates_to_static(
            map_pgm, disp_pgm, base_smap, islands, log_odds, self._env_structural_mask,
            getattr(self, "_env_occ_structural", None), self._env_interior_clearable,
            wall_clearable=getattr(self, "_env_wall_clearable", None),
            wall_unk=getattr(self, "_env_wall_unk", None),
            static_hit_counts=getattr(self, "_env_static_hit_counts", None),
            lidar_pgm=(lidar_pgm if os.path.exists(lidar_pgm) else None),
            open_floor_free=open_floor_free_mask(getattr(self, "_env_free_ray_counts", None), base_smap),
            locked_islands=getattr(self, "_env_locked_islands", None),
        )
        res["sensor_features"] = self._commit_sensor_features_unlocked(map_pgm, base_smap)
        return res

    def _clear_commit_caches(self):
        self._static_map_cache = self._lidar_map_cache = self._env_base_smap = self._env_furniture_islands = self._env_reconciled_arr = None

    def _try_commit_inner(self, base_smap, islands, log_odds, res: dict) -> dict:
        try:
            res = self._run_furniture_commit_unlocked(base_smap, islands, log_odds)
            log_if_committed(self.get_logger(), res)
        except Exception as exc:
            self.get_logger().warning(f"Static furniture commit failed: {exc}")
        return res

    def _try_run_commit_unlocked(self, res: dict) -> dict:
        base_smap, islands, log_odds = getattr(self, "_env_base_smap", None), getattr(self, "_env_furniture_islands", None), getattr(self, "_env_log_odds", None)
        if log_odds is not None and base_smap is not None and islands is not None:
            res = self._try_commit_inner(base_smap, islands, log_odds, res)
        self._clear_commit_caches()
        return res

    def commit_furniture_updates(self) -> dict:
        """Commit verified session furniture updates and sensor discrepancies to static map layers."""
        res = {"committed": False, "shifted": 0, "removed": 0, "added_clusters": 0, "cleared_alcove_cells": 0}
        max_streak, drift_pauses = int(getattr(self, "_run_max_drift_streak", 0)), int(getattr(self, "_run_drift_pauses", 0))
        if should_skip_commit(max_streak, drift_pauses):
            self.get_logger().warning(f"[STATIC_FURNITURE_COMMIT] Skipped due to localization drift (max_streak={max_streak}, drift_pauses={drift_pauses})")
            self._clear_commit_caches()
            self._reset_live_env()
            return {**res, "skipped_reason": "localization_drift"}
        with (getattr(self, "_env_lock", None) or nullcontext()):
            res = self._try_run_commit_unlocked(res)
        self._reset_live_env()
        return res

    def _remove_live_env_files(self):
        for p in (*self._env_paths(), self._env_yaml_path()):
            remove_if_exists_safe(os, p)

    def _reset_live_env(self) -> dict:
        """Clear ephemeral live furniture deltas and delete map_live_plan.pgm/yaml."""
        with (getattr(self, "_env_lock", None) or nullcontext()):
            self._env_log_odds = self._env_added_mask = self._env_cleared_mask = self._env_reconciled_arr = self._env_shifted_occ = None
            self._env_bumper_pinned = self._env_leg_cleared_mask = self._env_static_hit_counts = self._env_close_hit_counts = self._env_free_ray_counts = self._env_struct_dist_map = None
            self._known_legs_cache_key = self._env_base_smap = self._env_furniture_islands = None
            with (self._get_lidar_locks_mu() if hasattr(self, "_get_lidar_locks_mu") else nullcontext()):
                self._env_locked_islands, self._env_lock_candidates, self._lidar_locked_cache = {}, {}, (None, None)
            self._env_shifted_islands, self._env_removed_islands, self._confirmed_obstacles, self._recent_tap_log = [], [], [], []
            self._session_overhang_obs, self._session_ir_bias_obs, self._session_passthrough_obs, self._session_clean_poses = [], [], [], []
            self._env_last_reconcile_sig, self._env_last_reconcile_ts = None, 0.0
            self._live_env_added_cells = self._live_env_cleared_cells = self._run_max_drift_streak = self._run_drift_pauses = 0
            self._live_env_version = int(getattr(self, "_live_env_version", 0)) + 1
            self._live_plan_map_cache, self._live_plan_map_ver = None, -1
            self._remove_live_env_files()
        from web.paths import active_paths
        static_yml = os.path.join(self._maps_base_dir(), "map.yaml") if hasattr(self, "_maps_base_dir") else active_paths()["map_yaml"]
        if os.path.exists(static_yml):
            self._sync_nav2_live_map_async(static_yml, force=True)
        return {"success": True, "live_env_version": self._live_env_version}
