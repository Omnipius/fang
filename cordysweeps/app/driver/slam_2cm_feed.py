# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Zero-prior-map feed with per-ray motion deskew and realtime 2 cm scan-to-map realignment."""

import math

from driver.geom_utils import wrap_angle
from driver.slam_realtime import RealtimeMappingTracker, deskew_scan_points


def _get_tracker(driver) -> RealtimeMappingTracker:
    tr = getattr(driver, "_realtime_tracker", None)
    if tr is None:
        tr = RealtimeMappingTracker()
        driver._realtime_tracker = tr
    return tr


def _effective_odom(driver, scan_odom: tuple) -> tuple:
    sox, soy, soth = float(scan_odom[0]), float(scan_odom[1]), float(scan_odom[2])
    if getattr(driver, "mode", "") != "mapping":
        return sox, soy, soth
    tf_lock = getattr(driver, "_tf_lock", None)
    if tf_lock is not None:
        with tf_lock:
            bx, by, bth = tuple(getattr(driver, "_slam_odom_offset", (0.0, 0.0, 0.0)))
    else:
        bx, by, bth = tuple(getattr(driver, "_slam_odom_offset", (0.0, 0.0, 0.0)))
    cb, sb = math.cos(bth), math.sin(bth)
    return bx + cb * sox - sb * soy, by + sb * sox + cb * soy, wrap_angle(bth + soth)


def _scan_pose_in_map(driver, scan_odom: tuple) -> tuple:
    tf_lock = getattr(driver, "_tf_lock", None)
    if tf_lock is not None:
        with tf_lock:
            tx, ty, tyaw = driver.tf_map_odom
    else:
        tx, ty, tyaw = driver.tf_map_odom
    sox, soy, soth = _effective_odom(driver, scan_odom)
    ct, st = math.cos(tyaw), math.sin(tyaw)
    return float(tx) + ct * sox - st * soy, float(ty) + st * sox + ct * soy, wrap_angle(float(tyaw) + soth)


def _lookup_tilt_entry(driver, tmap: dict, scan_seq):
    lock = getattr(driver, "_chamfer_lock", None)
    if lock is not None:
        with lock:
            return tmap.get(int(scan_seq))
    return tmap.get(int(scan_seq))


def _valid_tilt_pair(entry) -> tuple:
    return entry if (entry is not None and len(entry) == 2) else (None, None)


def _extract_tilt_pair(driver, scan_seq):
    tmap = getattr(driver, "_scan_tilt_by_seq", None) if scan_seq is not None else None
    return _valid_tilt_pair(_lookup_tilt_entry(driver, tmap, scan_seq)) if tmap else (None, None)


def _side_ray_info(kin: dict):
    from chassis_geom import normalize_wall_sensor
    from driver.live_env_scan import wall_sensor_ray_idx
    return normalize_wall_sensor(kin), wall_sensor_ray_idx(kin)


def _side_ray_dropped(tilt_dropped, ray: int) -> bool:
    return bool(tilt_dropped and len(tilt_dropped) > ray and tilt_dropped[ray])


def _ir_sample_side_range(ranges, ray: int) -> float:
    return float(ranges[ray]) if (ranges is not None and len(ranges) >= 360) else -1.0


def _forward_ir_sample(driver, builder, ranges: list, rx: float, ry: float, rth: float, tilt_dropped):
    if not hasattr(builder, "record_ir_sample"):
        return
    kin = getattr(driver, "kinematics", None) or {}
    ws, ray = _side_ray_info(kin)
    if ray is None or _side_ray_dropped(tilt_dropped, ray):
        return
    ir_mm = float(getattr(driver, "wall_sensor_mm", 255.0))
    lds_mm = float(getattr(driver, "lds_wall_gap_mm", -1.0))
    from chassis_geom import _opt_float, chassis_half_w_m
    builder.record_ir_sample(
        rx, ry, rth, ir_mm, lds_mm, _ir_sample_side_range(ranges, ray),
        wall_zero_mm=_opt_float(kin, "wall_sensor_zero_mm", 0.0),
        d_half_w=chassis_half_w_m(kin),
        wall_sensor=ws,
    )


def _emit_warn(driver, msg: str):
    try:
        driver.get_logger().warning(msg)
    except Exception:
        pass


def _log_warn(driver, msg: str):
    if hasattr(driver, "get_logger"):
        _emit_warn(driver, msg)


def _handle_rejected_align(driver, tracker, res: dict, pred_pose: tuple, vth: float):
    streak = tracker.bump_reject_streak()
    if streak >= 3 and abs(vth) <= 0.15:
        _log_warn(driver, f"[MAP_ALIGN_FALLBACK] streak={streak} -> integrating on odom pred")
        return pred_pose
    tracker.mark_wide_search()
    _log_warn(driver, f"[MAP_ALIGN_REJECT] hit_frac={res['hit_frac']:.2f} n_obs={res.get('n_obs', 0)} streak={streak}")
    return None


def _resolve_aligned_pose(driver, builder, tracker, lx_r, ly_r, pred_pose: tuple, vth: float):
    if builder.scan_count < 15:
        return pred_pose
    res = tracker.align_and_score(builder, lx_r, ly_r, pred_pose, wide=tracker.is_wide_search())
    if not res["accepted"]:
        return _handle_rejected_align(driver, tracker, res, pred_pose, vth)
    return float(res["x"]), float(res["y"]), float(res["th"])


def _align_and_commit_pose(driver, builder, tracker, lx_r, ly_r, pred_pose: tuple, eff_odom: tuple, vth: float):
    aligned = _resolve_aligned_pose(driver, builder, tracker, lx_r, ly_r, pred_pose, vth)
    if aligned is None:
        return None
    ax, ay, ath = aligned
    tracker.commit_pose(ax, ay, ath, eff_odom)
    if hasattr(driver, "_set_map_pose"):
        driver._set_map_pose(ax, ay, ath, ox=eff_odom[0], oy=eff_odom[1], oth=eff_odom[2], reproject_scan=False, is_pose_fix=True)
    return ax, ay, ath


def _scan_vel_pair(driver, scan_vx, scan_vth) -> tuple:
    vx = float(getattr(driver, "vx", 0.0)) if scan_vx is None else float(scan_vx)
    vth = float(getattr(driver, "vth", 0.0)) if scan_vth is None else float(scan_vth)
    return vx, vth


def _deskew_for_driver(driver, ranges: list, vx: float, vth: float, scan_seq):
    lx_off, ly_off = driver._laser_offset() if hasattr(driver, "_laser_offset") else (-0.0929, -0.0007)
    td, cr = _extract_tilt_pair(driver, scan_seq)
    kin = getattr(driver, "kinematics", None) or {}
    r_min = float(getattr(driver, "lds_min_range_m", 0.16))
    raw_max = getattr(driver, "lds_max_range_m", None)
    r_max = min(12.0, float(raw_max)) if raw_max is not None else 4.20
    lx_r, ly_r, _rs, _degs = deskew_scan_points(
        ranges, vx, vth, float(getattr(driver, "lds_hz", 5.0)), bool(kin.get("lds_is_cw", False)),
        laser_x=lx_off, laser_y=ly_off, tilt_dropped=td, min_range=r_min, max_range=r_max, blind_sectors=kin.get("blind_sectors_deg"),
    )
    return lx_r, ly_r, lx_off, ly_off, td, cr


def _pred_pose_for_feed(driver, tracker, scan_odom, eff_odom) -> tuple:
    return tracker.predict_pose(eff_odom) if tracker.last_pose is not None else _scan_pose_in_map(driver, scan_odom)


def _align_if_enough_pts(driver, builder, tracker, lx_r, ly_r, pred_pose, eff_odom, vth):
    return _align_and_commit_pose(driver, builder, tracker, lx_r, ly_r, pred_pose, eff_odom, vth) if lx_r.size >= 16 else None


def _feed_2cm_active(driver, builder, tracker, ranges, scan_odom, eff_odom, scan_seq, scan_vx, scan_vth) -> bool:
    pred_pose = _pred_pose_for_feed(driver, tracker, scan_odom, eff_odom)
    vx, vth = _scan_vel_pair(driver, scan_vx, scan_vth)
    if abs(vth) > 0.35:
        tracker.commit_pose(*pred_pose, eff_odom)
        tracker.mark_wide_search()
        return False
    lx_r, ly_r, lx_off, ly_off, td, cr = _deskew_for_driver(driver, ranges, vx, vth, scan_seq)
    aligned = _align_if_enough_pts(driver, builder, tracker, lx_r, ly_r, pred_pose, eff_odom, vth)
    if aligned is None:
        return False
    ok = builder.integrate_deskewed_scan(*aligned, lx_r, ly_r, laser_x=lx_off, laser_y=ly_off, tilt_dropped=td, clear_reach=cr)
    if ok:
        _forward_ir_sample(driver, builder, ranges, *aligned, td)
    return bool(ok)


def feed_zero_prior_2cm_scan(driver, ranges: list, scan_odom: tuple, scan_seq=None, scan_vx=None, scan_vth=None) -> bool:
    """Deskew, correlatively align onto live 2 cm map, update TF, and integrate scan + IR."""
    builder = getattr(driver, "_remap_2cm", None)
    if builder is None or ranges is None or len(ranges) < 360:
        return False
    tracker, eff_odom = _get_tracker(driver), _effective_odom(driver, scan_odom)
    if getattr(driver, "busy_maneuver", None) == "auto_cal":
        tracker.set_odom_baseline(eff_odom)
        return False
    return _feed_2cm_active(driver, builder, tracker, ranges, scan_odom, eff_odom, scan_seq, scan_vx, scan_vth)
