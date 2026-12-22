# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Zero-prior-map feed pushing slam_toolbox-localized scans and IR into Remap2cmBuilder."""

import math

from driver.geom_utils import wrap_angle


def _scan_pose_in_map(driver, scan_odom: tuple) -> tuple:
    tf_lock = getattr(driver, "_tf_lock", None)
    if tf_lock is not None:
        with tf_lock:
            tx, ty, tyaw = driver.tf_map_odom
            slam_off = tuple(getattr(driver, "_slam_odom_offset", (0.0, 0.0, 0.0)))
    else:
        tx, ty, tyaw = driver.tf_map_odom
        slam_off = tuple(getattr(driver, "_slam_odom_offset", (0.0, 0.0, 0.0)))
    sox, soy, soth = float(scan_odom[0]), float(scan_odom[1]), float(scan_odom[2])
    if getattr(driver, "mode", "") == "mapping":
        bx, by, bth = slam_off
        cb, sb = math.cos(bth), math.sin(bth)
        sox, soy, soth = bx + cb * sox - sb * soy, by + sb * sox + cb * soy, wrap_angle(bth + soth)
    ct, st = math.cos(tyaw), math.sin(tyaw)
    rx = float(tx) + ct * sox - st * soy
    ry = float(ty) + st * sox + ct * soy
    rth = wrap_angle(float(tyaw) + soth)
    return rx, ry, rth


def _extract_tilt_pair(driver, scan_seq):
    if scan_seq is None:
        return None, None
    tmap = getattr(driver, "_scan_tilt_by_seq", None)
    if not tmap:
        return None, None
    lock = getattr(driver, "_chamfer_lock", None)
    if lock is not None:
        with lock:
            entry = tmap.get(int(scan_seq))
    else:
        entry = tmap.get(int(scan_seq))
    return entry if (entry is not None and len(entry) == 2) else (None, None)


def _forward_ir_sample(driver, builder, ranges: list, rx: float, ry: float, rth: float, tilt_dropped):
    if tilt_dropped and len(tilt_dropped) > 270 and tilt_dropped[270]:
        return
    if not hasattr(builder, "record_ir_sample"):
        return
    ir_mm = float(getattr(driver, "wall_sensor_mm", 255.0))
    lds_mm = float(getattr(driver, "lds_wall_gap_mm", -1.0))
    r_right = float(ranges[270]) if (ranges is not None and len(ranges) >= 360) else -1.0
    kin = getattr(driver, "kinematics", None) or {}
    zero_mm = float(kin.get("wall_sensor_zero_mm", 0.0))
    d_half_w = float(kin.get("d_half_w", 0.168))
    builder.record_ir_sample(rx, ry, rth, ir_mm, lds_mm, r_right, wall_zero_mm=zero_mm, d_half_w=d_half_w)


def feed_zero_prior_2cm_scan(driver, ranges: list, scan_odom: tuple, scan_seq=None) -> bool:
    """Integrate a scan into Remap2cmBuilder using live slam_toolbox map->odom TF (no prior map)."""
    builder = getattr(driver, "_remap_2cm", None)
    if builder is None or ranges is None or len(ranges) < 360:
        return False
    rx, ry, rth = _scan_pose_in_map(driver, scan_odom)
    lx_off, ly_off = driver._laser_offset() if hasattr(driver, "_laser_offset") else (-0.0929, -0.0007)
    td, cr = _extract_tilt_pair(driver, scan_seq)
    ok = builder.integrate_scan(
        None, ranges, rx, ry, rth,
        laser_x=lx_off, laser_y=ly_off,
        tilt_dropped=td, clear_reach=cr,
    )
    if ok:
        _forward_ir_sample(driver, builder, ranges, rx, ry, rth, td)
    return bool(ok)
