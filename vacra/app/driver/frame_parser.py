# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""ESP32 frame parser dispatching telemetry (#T), LIDAR scans (#S), and events (#E)."""

import math
import queue
import time

from sensor_msgs.msg import LaserScan

from driver.frame_events import FrameEventsMixin
from driver.geom_utils import calibrate_battery_pct, filter_scan_by_tilt, wrap_angle


class FrameParserMixin(FrameEventsMixin):
    def _dispatch_frame(self, frame: str):
        if not frame:
            return
        if frame.startswith("#T "):
            self._dispatch_telem_frame(frame)
            return
        if frame.startswith("#S "):
            self._dispatch_scan_frame(frame)
            return
        if frame.startswith("#E "):
            self._dispatch_event_frame(frame[3:].strip())
            return
        self._enqueue_handshake_frame(frame)

    def _requeue_handshake_frame(self, frame: str):
        try:
            self.handshake_q.get_nowait()
            self.handshake_q.put_nowait(frame)
        except queue.Empty:
            pass

    def _enqueue_handshake_frame(self, frame: str):
        try:
            self.handshake_q.put_nowait(frame)
        except queue.Full:
            self._requeue_handshake_frame(frame)

    def _clear_front_onsets_if_idle(self, now_b: float):
        if getattr(self, "_front_clear_ts", 0.0) <= 0.0:
            self._front_clear_ts = now_b
        if (now_b - getattr(self, "_front_clear_ts", 0.0)) >= 0.35:
            self._lfront_onset_ts = self._rfront_onset_ts = 0.0

    def _note_front_onset(self, attr: str, active: bool, now_b: float):
        if active and getattr(self, attr, 0.0) <= 0.0:
            setattr(self, attr, now_b)

    def _update_front_bumper_onsets(self, bmask: int, now_b: float):
        lf_on, rf_on = bool(bmask & 2), bool(bmask & 4)
        self._note_front_onset("_lfront_onset_ts", lf_on, now_b)
        self._note_front_onset("_rfront_onset_ts", rf_on, now_b)
        if lf_on or rf_on:
            self._front_clear_ts = 0.0
        else:
            self._clear_front_onsets_if_idle(now_b)

    @staticmethod
    def _finite_float(raw: str) -> float:
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError(f"non-finite telemetry value: {raw}")
        return val

    def _set_opt_finite(self, attr: str, raw: str, fallback: float = 0.0):
        try: val = float(raw)
        except ValueError: setattr(self, attr, fallback); return
        setattr(self, attr, val if math.isfinite(val) else fallback)
    def _set_opt_int(self, attr: str, raw: str, fallback: int = 0):
        try: setattr(self, attr, int(raw))
        except ValueError: setattr(self, attr, fallback)
    def _set_opt_gap_mm(self, parts: list):
        if len(parts) < 17:
            self.lds_wall_gap_mm = -1.0
            return
        self._set_opt_finite("lds_wall_gap_mm", parts[16], -1.0)

    def _apply_telem_rpms_and_wall(self, parts: list):
        self._set_opt_finite("vext_v", parts[12], 0.0) if len(parts) >= 13 else setattr(self, "vext_v", 0.0)
        self._set_opt_int("vac_rpm", parts[13], 0) if len(parts) >= 14 else setattr(self, "vac_rpm", 0)
        self._set_opt_int("brush_rpm", parts[14], 0) if len(parts) >= 15 else setattr(self, "brush_rpm", 0)
        self._set_opt_finite("wall_sensor_mm", parts[15], -1.0) if len(parts) >= 16 else setattr(self, "wall_sensor_mm", -1.0)

    def _mark_tilt_event(self):
        self._last_tilt_ts = float(getattr(self, "_last_telem_ts", 0.0) or time.monotonic())

    def _record_telem_tilt(self, pitch_raw: float, roll_raw: float):
        if not (math.isfinite(pitch_raw) and math.isfinite(roll_raw)):
            self._mark_tilt_event()
            return
        self.tilt_pitch_deg, self.tilt_roll_deg = pitch_raw, roll_raw
        kin = getattr(self, "kinematics", None) or {}
        if math.hypot(pitch_raw - float(kin.get("imu_pitch_zero_deg", 0.0)), roll_raw - float(kin.get("imu_roll_zero_deg", 0.0))) >= 0.65:
            self._mark_tilt_event()

    def _apply_optional_telem_fields(self, parts: list):
        self._apply_telem_rpms_and_wall(parts)
        self._set_opt_gap_mm(parts)
        if len(parts) >= 19:
            self._record_telem_tilt_raw(parts[17], parts[18])
        else:
            self.tilt_pitch_deg, self.tilt_roll_deg = 0.0, 0.0

    def _record_telem_tilt_raw(self, raw_p: str, raw_r: str):
        try:
            self._record_telem_tilt(float(raw_p), float(raw_r))
        except ValueError:
            self._mark_tilt_event()

    def _notify_motion(self):
        cond = getattr(self, "_motion_cond", None)
        if cond is not None:
            with cond:
                cond.notify_all()

    def _apply_fuel_sample(self, raw_fuel: float):
        if hasattr(self, "_record_raw_fuel"):
            self._record_raw_fuel(raw_fuel)
        elif raw_fuel > 0.0:
            self.raw_fuel_pct, self.fuel_valid, self.fuel_pct = raw_fuel, True, calibrate_battery_pct(raw_fuel)

    def _apply_telem_pose(self, ox: float, oy: float, oth: float, vx_s: float, vth_s: float):
        if hasattr(self, "_set_odom_snapshot"):
            self._set_odom_snapshot(ox, oy, oth, vx_s, vth_s)
        else:
            self.odom_x, self.odom_y, self.odom_th, self.vx, self.vth = ox, oy, oth, vx_s, vth_s

    def _maybe_latch_wheel_drop_err(self):
        if self.wheel_drops and not self.last_error and (self._last_telem_ts - float(getattr(self, "_last_reverse_ts", 0.0))) >= 3.0:
            self.last_error = "Wheel extended (pickup/drop) triggered safe stop"

    def _parse_telem_pose(self, parts: list) -> tuple:
        return self._finite_float(parts[1]), self._finite_float(parts[2]), self._finite_float(parts[3]), self._finite_float(parts[4]), self._finite_float(parts[5])

    def _parse_required_telem(self, parts: list) -> tuple:
        ox, oy, oth, vx_s, vth_s = self._parse_telem_pose(parts)
        bmask, wd_raw, ep = int(parts[6]), int(parts[7]), int(parts[8])
        if not (0 <= bmask <= 63) or wd_raw not in (0, 1) or ep not in (0, 1):
            raise ValueError(f"out-of-range telemetry flags: bmask={bmask} wd={wd_raw} ep={ep}")
        raw_fuel = self._parse_telem_fuel(parts[9])
        mode, wp_idx = self._parse_telem_mode_wp(parts[10], parts[11])
        return ox, oy, oth, vx_s, vth_s, bmask, bool(wd_raw), ep, raw_fuel, mode, wp_idx

    def _parse_telem_fuel(self, raw: str) -> float:
        val = self._finite_float(raw)
        if not (0.0 <= val <= 100.0): raise ValueError(f"out-of-range raw_fuel: {val}")
        return val

    @staticmethod
    def _parse_telem_mode_wp(raw_mode: str, raw_wp: str) -> tuple:
        mode, wp_idx = int(raw_mode), int(raw_wp)
        if not (0 <= mode <= 20) or wp_idx < -1: raise ValueError(f"out-of-range mode/wp: mode={mode} wp={wp_idx}")
        return mode, wp_idx

    def _apply_telem_parts(self, parts: list):
        ox, oy, oth, vx_s, vth_s, bmask, wd, ep, raw_fuel, mode, wp_idx = self._parse_required_telem(parts)
        self._apply_telem_pose(ox, oy, oth, vx_s, vth_s)
        self._last_telem_ts = time.monotonic()
        if vx_s < -0.015:
            self._last_reverse_ts = self._last_telem_ts
        self._update_front_bumper_onsets(bmask, self._last_telem_ts)
        self.bumpers = {"LSIDE": bool(bmask & 1), "LFRONT": bool(bmask & 2), "RFRONT": bool(bmask & 4), "RSIDE": bool(bmask & 8), "LLDS": bool(bmask & 16), "RLDS": bool(bmask & 32)}
        self._apply_fuel_sample(raw_fuel)
        self.esp_mode, self.esp_wp_idx = mode, wp_idx
        from driver.dock_controller_helpers import apply_telem_power_and_drops
        apply_telem_power_and_drops(self, wd, ep, mode, vx_s)
        self._apply_optional_telem_fields(parts)
        from driver.localization_helpers import check_direct_tilt_hazard
        if hasattr(self, "snag_ev") and hasattr(self, "move_done_ev") and hasattr(self, "_send_line"):
            check_direct_tilt_hazard(self, self._last_telem_ts)
        self._maybe_latch_wheel_drop_err()
        self._update_amcl_from_tf()
        self.motion_tracker.record_telemetry(ox, oy, oth, self.amcl_pose, vx_s, vth_s, bmask, self.wheel_drops, self.esp_mode, self.vac_rpm, self.brush_rpm, self.wall_sensor_mm, self.lds_hz, lds_wall_gap_mm=self.lds_wall_gap_mm)

    def _dispatch_telem_frame(self, frame: str):
        if getattr(self, "_engage_handshake_active", False):
            return
        parts = frame[3:].split()
        if len(parts) < 12:
            return
        try:
            self._apply_telem_parts(parts)
        except ValueError:
            pass

    def _lds_range_bounds_m(self) -> tuple:
        return (
            float(getattr(self, "lds_min_range_m", 0.16)),
            float(getattr(self, "lds_max_range_m", 5.05)),
        )

    @staticmethod
    def _scan_tok_valid(deg: int, dist_mm: int, min_mm: int = 160, max_mm: int = 5050) -> bool:
        return 0 <= deg < 360 and min_mm <= dist_mm <= max_mm

    @classmethod
    def _parse_scan_tok(cls, ranges: list, tok: str, min_mm: int = 160, max_mm: int = 5050) -> int:
        if ":" not in tok:
            return 0
        try:
            deg, dist_mm = (int(x) for x in tok.split(":", 1))
        except ValueError:
            return 0
        if not cls._scan_tok_valid(deg, dist_mm, min_mm=min_mm, max_mm=max_mm):
            return 0
        ranges[deg] = dist_mm / 1000.0
        return 1

    @staticmethod
    def _mask_blind_sectors(ranges: list, blind_sectors, valid: int) -> int:
        if blind_sectors is None:
            return valid
        from kinematics_calibrator_helpers import angle_in_blind_sectors
        masked = 0
        for d in range(360):
            if math.isfinite(ranges[d]) and angle_in_blind_sectors(d, blind_sectors):
                ranges[d] = float("inf")
                masked += 1
        return max(0, valid - masked)

    @classmethod
    def _parse_scan_ranges(cls, pts_str: str, min_mm: int = 160, max_mm: int = 5050) -> tuple:
        ranges = [float("inf")] * 360
        if not pts_str:
            return ranges, 0
        return ranges, sum(cls._parse_scan_tok(ranges, tok, min_mm=min_mm, max_mm=max_mm) for tok in pts_str.split(","))

    @staticmethod
    def _try_parse_odom_hdr(hp: list):
        if len(hp) < 4:
            return None
        try:
            vals = (float(hp[1]), float(hp[2]), float(hp[3]))
            return vals if all(math.isfinite(v) for v in vals) else None
        except ValueError:
            return None

    def _scan_hdr_odom(self, hp: list):
        if len(hp) < 2:
            return float(getattr(self, "odom_x", 0.0)), float(getattr(self, "odom_y", 0.0)), float(getattr(self, "odom_th", 0.0))
        return self._try_parse_odom_hdr(hp)

    @staticmethod
    def _odom_delta_big(scan_odom: tuple, prev_odom) -> bool:
        if prev_odom is None:
            return False
        return math.hypot(scan_odom[0] - prev_odom[0], scan_odom[1] - prev_odom[1]) >= 0.04 or abs(wrap_angle(scan_odom[2] - prev_odom[2])) >= 0.12

    def _cmd_vel_nonzero(self) -> bool:
        return abs(float(getattr(self, "vx", 0.0))) > 0.015 or abs(float(getattr(self, "vth", 0.0))) > 0.05

    def _frozen_motion_detected(self, scan_odom: tuple, prev_odom) -> bool:
        if self._odom_delta_big(scan_odom, prev_odom):
            return True
        if int(getattr(self, "_frozen_scan_streak", 0)) < 2 or not getattr(self, "auto_mode", False):
            return False
        return self._cmd_vel_nonzero()

    @staticmethod
    def _scan_sig_comparable(sig: list, prev_sig, valid: int) -> bool:
        return valid >= 30 and prev_sig is not None and len(sig) == len(prev_sig)

    def _scan_matches_prev(self, sig: list, prev_sig) -> int:
        same = sum(1 for a, b in zip(sig, prev_sig) if a == b)
        return same if same >= int(0.98 * len(sig)) else -1

    def _is_frozen_scan(self, sig: list, valid: int, scan_odom: tuple, now_m: float) -> bool:
        prev_sig = getattr(self, "_prev_scan_sig", None)
        if not self._scan_sig_comparable(sig, prev_sig, valid):
            return False
        same = self._scan_matches_prev(sig, prev_sig)
        if same < 0 or not self._frozen_motion_detected(scan_odom, getattr(self, "_prev_scan_odom", None)):
            return False
        self._handle_frozen_scan(same, len(sig), now_m)
        return True

    def _lds_on_cmd(self) -> str:
        proto = int((getattr(self, "bridge_caps", None) or {}).get("proto", 1))
        return "#LDS_ON" if proto >= 3 else "SetLDSRotation On"

    def _rearm_lds_after_freeze(self):
        if getattr(self, "sock", None) is None or not getattr(self, "auto_mode", False):
            return
        if getattr(self, "nav_state", "") == "navigating":
            self._send_line("#STOP_WHEELS")
        self._send_line(self._lds_on_cmd())

    def _handle_frozen_scan(self, same: int, total: int, now_m: float):
        self._frozen_scan_streak = int(getattr(self, "_frozen_scan_streak", 0)) + 1
        if hasattr(self, "lds_stalled_ev"):
            self.lds_stalled_ev.set()
        self.get_logger().warning(
            f"[LDS_FROZEN] Scan unchanged across robot motion ({same}/{total} rays, streak={self._frozen_scan_streak}) -> halting localization & re-enabling LDS"
        )
        if (now_m - float(getattr(self, "_last_lds_rearm_ts", 0.0))) >= 5.0:
            self._last_lds_rearm_ts = now_m
            self._rearm_lds_after_freeze()

    def _scan_deskew_params(self) -> tuple:
        vth_s = float(getattr(self, "vth", 0.0))
        hz_s = max(2.0, float(getattr(self, "lds_hz", 5.0)))
        dir_sign = -1.0 if bool((getattr(self, "kinematics", None) or {}).get("lds_is_cw", False)) else 1.0
        return (dir_sign * vth_s / hz_s) if abs(vth_s) > 0.03 else 0.0

    @staticmethod
    def _project_one_ray(ax: float, ay: float, ath: float, lx_off: float, ly_off: float, deskew_k: float, deg: int, r: float):
        ath_d = ath + deskew_k * ((deg - 180.0) / 360.0)
        cd, sd = math.cos(ath_d), math.sin(ath_d)
        tx_d, ty_d, ang = ax + cd * lx_off - sd * ly_off, ay + sd * lx_off + cd * ly_off, ath_d + math.radians(deg)
        return [round(tx_d + r * math.cos(ang), 3), round(ty_d + r * math.sin(ang), 3)]

    def _project_scan_xy(self, ranges: list, scan_ox: float, scan_oy: float, scan_oth: float) -> list:
        with self._tf_lock:
            tx, ty, tyaw = self.tf_map_odom
            slam_off = tuple(getattr(self, "_slam_odom_offset", (0.0, 0.0, 0.0)))
        if getattr(self, "mode", "") == "mapping" and hasattr(self, "_compose_slam_odom"):
            scan_ox, scan_oy, scan_oth = self._compose_slam_odom(scan_ox, scan_oy, scan_oth, slam_off)
        ct_tf, st_tf = math.cos(tyaw), math.sin(tyaw)
        ax, ay, ath = tx + ct_tf * scan_ox - st_tf * scan_oy, ty + st_tf * scan_ox + ct_tf * scan_oy, wrap_angle(tyaw + scan_oth)
        lx_off, ly_off = self._laser_offset()
        deskew_k = self._scan_deskew_params()
        r_min, r_max = self._lds_range_bounds_m()
        return [self._project_one_ray(ax, ay, ath, lx_off, ly_off, deskew_k, deg, ranges[deg]) for deg in range(0, 360, 3) if r_min <= ranges[deg] <= r_max]

    def _update_lds_hz(self, dt: float):
        inst = 1.0 / dt
        self.lds_hz = round(0.35 * inst + 0.65 * self.lds_hz, 2) if self.lds_hz > 0.0 else round(inst, 2)

    def _record_scan_rate(self, now_m: float) -> float:
        dt = (now_m - self._last_scan_ts) if self._last_scan_ts > 0 else 1.1
        self._last_scan_ts = now_m
        if 0.05 < dt < 5.0:
            self._update_lds_hz(dt)
        return dt

    @staticmethod
    def _try_parse_tilt_hdr(hp: list, pz: float, rz: float):
        if len(hp) < 6:
            return None
        try:
            pv, rv = float(hp[4]) - pz, float(hp[5]) - rz
            return (pv, rv) if (math.isfinite(pv) and math.isfinite(rv)) else None
        except ValueError:
            return None

    def _scan_hdr_tilt(self, hp: list) -> tuple:
        kin = getattr(self, "kinematics", None) or {}
        pz, rz = float(kin.get("imu_pitch_zero_deg", 0.0)), float(kin.get("imu_roll_zero_deg", 0.0))
        if len(hp) < 6:
            return float(getattr(self, "tilt_pitch_deg", 0.0)) - pz, float(getattr(self, "tilt_roll_deg", 0.0)) - rz
        parsed = self._try_parse_tilt_hdr(hp, pz, rz)
        return parsed if parsed is not None else (float("nan"), float("nan"))

    def _log_tilt_filtered(self, pitch_deg: float, roll_deg: float, dropped_cnt: int, valid: int, now_m: float):
        if dropped_cnt <= 0:
            return
        self._tilt_filtered_rays_total = int(getattr(self, "_tilt_filtered_rays_total", 0)) + dropped_cnt
        if (now_m - float(getattr(self, "_last_tilt_log_ts", 0.0))) >= 5.0:
            self._last_tilt_log_ts = now_m
            self.get_logger().info(
                f"[TILT_FILTER] pitch={pitch_deg:+.2f}deg roll={roll_deg:+.2f}deg "
                f"dropped {dropped_cnt}/{valid} rays (clearing to z-band)"
            )

    def _store_scan_tilt_by_seq(self, seq: int, tilt_dropped, clear_reach, scan_tilt_deg: float = 0.0, dropped_cnt: int = 0):
        tmap = getattr(self, "_scan_tilt_by_seq", None)
        if tmap is None:
            tmap = {}
            self._scan_tilt_by_seq = tmap
        tmap[seq] = (tilt_dropped, clear_reach)
        while len(tmap) > 8:
            tmap.pop(min(tmap.keys()), None)
        imap = getattr(self, "_scan_tilt_info_by_seq", None)
        if imap is None:
            imap = {}
            self._scan_tilt_info_by_seq = imap
        imap[seq] = (float(scan_tilt_deg), int(dropped_cnt))
        while len(imap) > 8:
            imap.pop(min(imap.keys()), None)

    @staticmethod
    def _count_finite_ranges(ranges: list) -> int:
        return sum(1 for r in ranges if math.isfinite(r))

    def _queue_chamfer_scan(self, ranges: list, scan_odom: tuple, tilt_dropped, clear_reach, scan_tilt_deg: float = 0.0, dropped_cnt: int = 0):
        with self._chamfer_lock:
            next_seq = int(getattr(self, "_last_scan_seq", 0)) + 1
            self._last_scan_seq, self._last_scan_odom = next_seq, scan_odom
            self._store_scan_tilt_by_seq(next_seq, tilt_dropped, clear_reach, scan_tilt_deg=scan_tilt_deg, dropped_cnt=dropped_cnt)
            self._chamfer_scan = (
                list(ranges), scan_odom[0], scan_odom[1], scan_odom[2],
                abs(self.vth), self.valid_rays, next_seq,
                float(getattr(self, "vx", 0.0)), float(getattr(self, "vth", 0.0)),
            )
        self._chamfer_ev.set()
        self.scan_ev.set()

    def _reset_frozen_scan(self, sig, scan_odom):
        self._frozen_scan_streak = 0
        if hasattr(self, "lds_stalled_ev"):
            self.lds_stalled_ev.clear()
        self._prev_scan_sig, self._prev_scan_odom = sig, scan_odom

    @staticmethod
    def _scan_signature(raw_ranges: list) -> list:
        return [(d, int(round(raw_ranges[d] * 1000.0))) for d in range(360) if math.isfinite(raw_ranges[d])]

    def _sync_init_amcl_if_needed(self):
        if not (getattr(self, "init_pose_sent", False) or getattr(self, "_init_pose_sent", False)):
            self._update_amcl_from_tf()

    def _parse_and_mask_scan(self, pts_str: str, r_min: float, r_max: float) -> tuple:
        raw_ranges, valid = self._parse_scan_ranges(pts_str, min_mm=int(round(r_min * 1000.0)), max_mm=int(round(r_max * 1000.0)))
        blind = (getattr(self, "kinematics", None) or {}).get("blind_sectors_deg")
        return raw_ranges, self._mask_blind_sectors(raw_ranges, blind, valid)

    def _record_scan_tilt_ts(self, scan_tilt_deg: float, dropped_cnt: int, now_m: float):
        if scan_tilt_deg >= 0.65 or dropped_cnt > 0:
            self._last_tilt_ts = now_m

    def _scan_tilt_finite(self, scan_pitch: float, scan_roll: float, now_m: float) -> bool:
        if math.isfinite(scan_pitch) and math.isfinite(scan_roll):
            return True
        self._last_tilt_ts = now_m
        return False

    def _scan_frame_ready(self, frame: str) -> bool:
        return not getattr(self, "_engage_handshake_active", False) and "|" in frame

    def _parse_scan_frame_header(self, frame: str):
        if not self._scan_frame_ready(frame): return None
        hdr, pts_str = frame[3:].split("|", 1)
        hp = hdr.split()
        scan_odom = self._scan_hdr_odom(hp)
        return None if scan_odom is None else (pts_str, scan_odom, self._scan_hdr_tilt(hp))

    def _dispatch_scan_frame(self, frame: str):
        parsed = self._parse_scan_frame_header(frame)
        if parsed is None: return
        pts_str, scan_odom, (scan_pitch, scan_roll) = parsed
        now_m = time.monotonic()
        if not self._scan_tilt_finite(scan_pitch, scan_roll, now_m): return
        r_min, r_max = self._lds_range_bounds_m()
        raw_ranges, valid = self._parse_and_mask_scan(pts_str, r_min, r_max)
        sig = self._scan_signature(raw_ranges)
        if self._is_frozen_scan(sig, valid, scan_odom, now_m):
            return
        self._reset_frozen_scan(sig, scan_odom)
        dt = self._record_scan_rate(now_m)
        lx_off, ly_off = self._laser_offset()
        ranges, tilt_dropped, clear_reach, dropped_cnt = filter_scan_by_tilt(raw_ranges, scan_pitch, scan_roll, lx_off=lx_off, ly_off=ly_off, r_min=r_min, r_max=r_max)
        scan_tilt_deg = math.hypot(float(scan_pitch), float(scan_roll))
        self._record_scan_tilt_ts(scan_tilt_deg, dropped_cnt, now_m)
        self._log_tilt_filtered(scan_pitch, scan_roll, dropped_cnt, valid, now_m)
        self.valid_rays, self.last_ranges = self._count_finite_ranges(ranges), ranges
        self._sync_init_amcl_if_needed()
        self.latest_scan_xy = self._project_scan_xy(ranges, *scan_odom)
        kw = {"tilt_dropped": tilt_dropped, "clear_reach": clear_reach} if dropped_cnt > 0 else {}
        self._publish_scan_msg(ranges, dt, **kw)
        self._queue_chamfer_scan(ranges, scan_odom, tilt_dropped, clear_reach, scan_tilt_deg=scan_tilt_deg, dropped_cnt=dropped_cnt)

    def _build_scan_msg(self, ranges: list, dt: float, stamp) -> LaserScan:
        msg = LaserScan()
        msg.header.stamp = stamp
        msg.header.frame_id = "base_laser"
        msg.angle_min = 0.0
        msg.angle_increment = math.pi / 180.0
        msg.angle_max = 359.0 * msg.angle_increment
        msg.scan_time = min(2.0, max(0.2, dt))
        r_min, r_max = self._lds_range_bounds_m()
        msg.range_min, msg.range_max, msg.ranges = r_min, r_max, ranges
        return msg

    @staticmethod
    def _tilt_clear_val(dropped: bool, reach, lo_m: float = 0.16, hi_m: float = 4.5) -> float:
        return min(float(reach), hi_m) if (dropped and math.isfinite(reach) and reach >= lo_m) else float("nan")

    def _publish_tilt_clear_msg(self, tilt_dropped, clear_reach, dt: float, stamp):
        pub_clear = getattr(self, "pub_scan_tilt_clear", None)
        if clear_reach is None or pub_clear is None:
            return
        r_min, r_max = self._lds_range_bounds_m()
        clr = [self._tilt_clear_val(tilt_dropped[i], clear_reach[i], r_min, min(r_max, 4.5)) for i in range(len(tilt_dropped))]
        pub_clear.publish(self._build_scan_msg(clr, dt, stamp))

    @staticmethod
    def _mask_dropped_ranges(ranges: list, tilt_dropped) -> list:
        return [float("nan") if tilt_dropped[i] else ranges[i] for i in range(len(ranges))]

    def _publish_scan_msg(self, ranges: list, dt: float, tilt_dropped=None, clear_reach=None):
        stamp = self.get_clock().now().to_msg()
        has_drop = bool(tilt_dropped and any(tilt_dropped))
        pub_ranges = self._mask_dropped_ranges(ranges, tilt_dropped) if has_drop else ranges
        self.pub_scan.publish(self._build_scan_msg(pub_ranges, dt, stamp))
        if has_drop:
            self._publish_tilt_clear_msg(tilt_dropped, clear_reach, dt, stamp)
