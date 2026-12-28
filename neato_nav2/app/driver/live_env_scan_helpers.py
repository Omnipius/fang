# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat, zero-nesting helpers for driver.live_env_scan (CC<=5, NEST_PEN=0)."""

import math
import numpy as np


def rec_arr_or_base(rec_arr, smap: dict) -> np.ndarray:
    if rec_arr is not None and rec_arr.shape == (int(smap["h"]), int(smap["w"])):
        return np.array(rec_arr, dtype=np.uint8, copy=True)
    arr = smap.get("arr")
    fallback = np.where(smap["occ"], 0, np.where(smap["free"], 254, 205))
    return np.array(arr if arr is not None else fallback, dtype=np.uint8, copy=True)


def clear_leg_mask_on(out_arr: np.ndarray, leg_clr, added_mask) -> None:
    if leg_clr is not None and leg_clr.shape == out_arr.shape:
        out_arr[leg_clr & (~added_mask)] = 255


def close_hits_ready(rs, chc, h: int, w: int) -> bool:
    return rs is not None and chc is not None and chc.shape == (h, w)


def pinned_hit_mask(pinned, fr_u, fc_u, h: int, w: int) -> np.ndarray:
    if pinned is not None and pinned.shape == (h, w):
        return pinned[fr_u, fc_u]
    return np.zeros(fr_u.shape, dtype=bool)


def open_floor_ready(frc, bf, h: int, w: int) -> bool:
    return frc is not None and bf is not None and frc.shape == (h, w) and bf.shape == (h, w)


def mask_diff_changed(new_m, old_m) -> bool:
    if new_m is None:
        return False
    return old_m is None or int(np.sum(new_m != old_m)) >= 1


def ir_bias_significant(ir_mm: float, lds_mm: float) -> bool:
    return 0.0 < ir_mm < 150.0 and lds_mm >= 0.0 and abs(ir_mm - lds_mm) >= 18.0


def ir_wall_xy_for_kin(kin, rx: float, ry: float, rth: float):
    import math
    from chassis_geom import chassis_half_w_m, normalize_wall_sensor
    d = kin if isinstance(kin, dict) else {}
    ws = normalize_wall_sensor(d)
    if ws == "none":
        return None
    hw = chassis_half_w_m(d)
    sign = 1.0 if ws == "left" else -1.0
    return float(rx) - sign * hw * math.sin(rth), float(ry) + sign * hw * math.cos(rth)


def wall_sensor_ray_idx(kin):
    from chassis_geom import normalize_wall_sensor
    ws = normalize_wall_sensor(kin if isinstance(kin, dict) else None)
    if ws == "left":
        return 90
    return 270 if ws == "right" else None


def tilt_dropped_270(tilt_dropped, ray_idx=270) -> bool:
    return bool(ray_idx is not None and tilt_dropped and len(tilt_dropped) > ray_idx and tilt_dropped[ray_idx])


def clean_pose_far(clean_poses: list, rx: float, ry: float) -> bool:
    return not clean_poses or math.hypot(rx - clean_poses[-1][0], ry - clean_poses[-1][1]) >= 0.15


def stamp_pt_side_effects(row: int, col: int, leg_clr, pin_bumper: bool, pinned, h: int, w: int) -> None:
    if leg_clr is not None and leg_clr.shape == (h, w):
        leg_clr[row, col] = False
    if pin_bumper:
        pin_bumper_cell(row, col, pinned, h, w)


def pin_bumper_cell(row: int, col: int, pinned, h: int, w: int) -> None:
    if pinned is not None and pinned.shape == (h, w):
        pinned[row, col] = True


def right_range_val(ranges, ray_idx=270) -> float:
    if ray_idx is not None and ranges is not None and len(ranges) >= 360:
        return float(ranges[ray_idx])
    return -1.0


def scan_has_free_rays(rs) -> bool:
    return rs.size > 0


def sync_yml_if_ready(owner, stamped: int, os_mod) -> None:
    if stamped <= 0:
        return
    yml_p = owner._env_yaml_path()
    if yml_p and os_mod.path.exists(yml_p):
        owner._sync_nav2_live_map_async(yml_p, force=True)


def maybe_assign_mask(obj, attr: str, val) -> None:
    if val is not None:
        setattr(obj, attr, val)


def remove_if_exists_safe(os_mod, p: str) -> None:
    if not os_mod.path.exists(p):
        return
    try:
        os_mod.remove(p)
    except Exception:
        pass


def env_reconcile_sig(lo):
    if lo is None:
        return None
    return (int(np.count_nonzero(lo >= 2.2)), int(np.count_nonzero(lo <= -1.8)))


def nav2_sync_due(env_ver: int, nav2_ver: int, elapsed: float, yaml_exists: bool) -> bool:
    return env_ver > nav2_ver and elapsed >= 3.5 and yaml_exists


def passthrough_eligible(ir_mm: float, ranges: list, sdm) -> bool:
    return 0.0 < ir_mm <= 65.0 and len(ranges) >= 360 and sdm is not None


def stamp_pt_too_close(min_d: float, mx: float, my: float, rx: float, ry: float) -> bool:
    return min_d > 0.0 and math.hypot(float(mx) - rx, float(my) - ry) < min_d


def build_session_obs_dict(owner) -> dict:
    return {
        "bumper_overhang": list(getattr(owner, "_session_overhang_obs", []) or []),
        "ir_bias": list(getattr(owner, "_session_ir_bias_obs", []) or []),
        "lidar_passthrough": list(getattr(owner, "_session_passthrough_obs", []) or []),
    }


def open_floor_free_mask(frc, smap: dict):
    if frc is None or frc.shape != (int(smap["h"]), int(smap["w"])):
        return None
    return frc >= 3


def should_skip_commit(max_streak: int, drift_pauses: int) -> bool:
    return max_streak >= 20 or drift_pauses >= 2


def log_if_committed(logger, res: dict) -> None:
    if res.get("committed"):
        logger.info(f"[STATIC_FURNITURE_COMMIT] {res}")


def live_env_scan_blocked(owner, scan_seq=None) -> bool:
    import time
    from driver.loc_guards import scan_unlevel_for_live_env
    return scan_unlevel_for_live_env(owner, time.monotonic(), scan_seq=scan_seq)


def decay_static_hits_on_clear(shc, lo, ic, fr_u, fc_u, h: int, w: int) -> None:
    if shc is None or shc.shape != (h, w):
        return
    cleared = ic[fr_u, fc_u] & (lo[fr_u, fc_u] <= -1.2) & (shc[fr_u, fc_u] > 0)
    if np.any(cleared):
        shc[fr_u[cleared], fc_u[cleared]] = 0
