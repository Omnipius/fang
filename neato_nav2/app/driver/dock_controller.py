# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""LIDAR dock wall measurement, staging navigation, and straight-line dock backup servo."""

import math
import os
import time

from action_msgs.msg import GoalStatus

from driver.geom_utils import wrap_angle


class DockControllerMixin:
    def _wait_fresh_scan(self, timeout: float = 3.0) -> list:
        self.scan_ev.clear()
        self._last_wait_scan_fresh = bool(self.scan_ev.wait(timeout=timeout))
        return list(self.last_ranges)

    @staticmethod
    def _ols_line(pts: list):
        n = len(pts)
        sx, sy = sum(p[0] for p in pts), sum(p[1] for p in pts)
        sxx, sxy = sum(p[0] * p[0] for p in pts), sum(p[0] * p[1] for p in pts)
        den = n * sxx - sx * sx
        if abs(den) < 1e-6:
            return None
        m = (n * sxy - sx * sy) / den
        return m, (sy - m * sx) / n

    @staticmethod
    def _longest_ray_cluster(rays: list) -> list:
        best, cur = [], []
        for d in rays:
            if not cur or (d - cur[-1]) <= 3:
                cur.append(d)
            else:
                best = cur if len(cur) > len(best) else best
                cur = [d]
        return cur if len(cur) > len(best) else best

    @staticmethod
    def _fallback_dock_face(proj: dict):
        vals = sorted(proj[d] for d in range(180, 196) if d in proj)
        return False, (vals[len(vals) // 2] if len(vals) >= 3 else None), None

    @classmethod
    def _find_dock_notch(cls, proj: dict, d_rear):
        if d_rear is None:
            return cls._fallback_dock_face(proj)
        notch_rays = [d for d in range(166, 211) if d in proj and proj[d] <= d_rear - 0.040]
        best = cls._longest_ray_cluster(notch_rays)
        if len(best) >= 5:
            c_vals = sorted(proj[d] for d in best)
            return True, c_vals[len(c_vals) // 2], 0.5 * (best[0] + best[-1])
        return cls._fallback_dock_face(proj)

    @staticmethod
    def _collect_right_wall_pts(ranges: list, dist_to_contacts: float) -> list:
        pts = []
        for d in range(225, 330):
            r = ranges[d]
            if not (0.16 <= r <= 1.05):
                continue
            px, py = r * math.cos(math.radians(d)), r * math.sin(math.radians(d))
            if -0.95 <= py <= -0.14 and 0.02 <= (px + dist_to_contacts) <= 1.05:
                pts.append((px, py))
        return pts

    def _fit_dock_right_wall(self, ranges: list, dist_to_contacts: float):
        pts = self._collect_right_wall_pts(ranges, dist_to_contacts)
        default_yaw = self.dock_wall_yaw_ref + wrap_angle(self.amcl_pose[2] - self.dock_staging_yaw)
        fit1 = self._ols_line(pts) if len(pts) >= 12 else None
        inliers = [p for p in pts if abs(p[1] - (fit1[0] * p[0] + fit1[1])) <= 0.015] if fit1 is not None else []
        fit2 = self._ols_line(inliers) if len(inliers) >= 10 else None
        if fit2 is None:
            return False, None, default_yaw, pts
        m, b = fit2
        rms = math.sqrt(sum((p[1] - (m * p[0] + b)) ** 2 for p in inliers) / len(inliers))
        if rms <= 0.015 and abs(m) < 0.6:
            return True, abs(b) / math.hypot(1.0, m), -math.atan(m), inliers
        return False, None, default_yaw, pts

    def _fallback_right_wall_d(self, ranges: list):
        vals = sorted(-ranges[d] * math.sin(math.radians(d)) for d in range(268, 286) if 0.16 <= ranges[d] <= 1.10)
        if len(vals) >= 5:
            return vals[len(vals) // 2], True
        return (None, True) if self.dock_wall_target <= 0.0 else (None, False)

    @staticmethod
    def _estimate_rear_dist(proj: dict):
        rear_vals = sorted(proj[d] for d in list(range(158, 173)) + list(range(204, 219)) if d in proj)
        if len(rear_vals) >= 3:
            return rear_vals[len(rear_vals) // 2]
        all_sorted = sorted(proj.values())
        return all_sorted[int(0.75 * (len(all_sorted) - 1))] if all_sorted else None

    def _compute_notch_y_err(self, dock_notch: bool, notch_deg, d_dock, wall_yaw: float):
        if not (dock_notch and notch_deg is not None and d_dock is not None):
            return None
        ref_deg = float(self.dock_rear_angle_deg) - math.degrees(wall_yaw - float(self.dock_wall_yaw_ref))
        return d_dock * math.tan(math.radians(notch_deg - ref_deg))

    def _measure_dock_walls(self, ranges: list):
        """Measure dock tower face, rear wall, and optional 2-pass side-wall right-wall fit."""
        proj = {d: ranges[d] * math.cos(math.radians(d - self.dock_rear_angle_deg)) for d in range(158, 219) if 0.16 <= ranges[d] <= 1.80}
        back_vals = sorted(proj[d] for d in range(160, 215) if d in proj)
        if len(back_vals) < 5:
            self.get_logger().warning(f"Dock measure_walls fail: back_n={len(back_vals)} (proj_n={len(proj)})")
            return None
        d_back, d_rear = back_vals[len(back_vals) // 2], self._estimate_rear_dist(proj)
        dock_notch, d_dock, notch_deg = self._find_dock_notch(proj, d_rear)
        ref_rear = d_rear if d_rear is not None else d_back
        dist_to_contacts = max(0.05, (d_dock - 0.068) if dock_notch else (ref_rear - 0.160))
        fit_ok, d_wall, wall_yaw, right_pts = self._fit_dock_right_wall(ranges, dist_to_contacts)
        if not fit_ok:
            d_wall, ok = self._fallback_right_wall_d(ranges)
            if not ok:
                self.get_logger().warning(f"Dock measure_walls fail: back_n={len(back_vals)} right_pts={len(right_pts)} d_back={d_back:.3f} contacts~={dist_to_contacts:.3f}")
                return None
        return {
            "d_wall": d_wall, "wall_yaw": wall_yaw, "d_back": d_back,
            "d_dock": d_back if d_dock is None else d_dock, "d_rear": ref_rear,
            "dock_notch": dock_notch, "notch_deg": notch_deg,
            "notch_y_err": self._compute_notch_y_err(dock_notch, notch_deg, d_dock, wall_yaw),
            "dist_to_contacts": dist_to_contacts, "fit_ok": fit_ok, "right_n": len(right_pts), "back_n": len(back_vals),
        }

    def _dock_alive(self) -> bool:
        return bool(self.engaged and self.sock and not self.wheel_drops)

    def _dock_recover_lost(self, label: str):
        """Re-localize via Chamfer and square up to dock_staging_yaw when dock walls are lost."""
        if not self._dock_alive():
            return
        self._stationary_pose_fix(label=label, wait_timeout=5.5)
        if not self._dock_alive():
            return
        dyaw = wrap_angle(self.dock_staging_yaw - float(self.amcl_pose[2]))
        if abs(dyaw) > 0.15:
            self.rotate_done_ev.clear()
            self._send_line(f"#ROTATE_REL {dyaw:.4f}")
            self.rotate_done_ev.wait(timeout=6.0)
            time.sleep(0.2)

    def _send_wait_dock_step(self, cmd: str, ev, timeout_s: float) -> bool:
        ev.clear()
        if hasattr(self, "stalled_ev"):
            self.stalled_ev.clear()
        if hasattr(self, "bumper_ev"):
            self.bumper_ev.clear()
        if not self._send_line(cmd):
            return False
        if hasattr(self, "_wait_motion_ev"):
            st = self._wait_motion_ev(ev, timeout_s, stop_on_bumper=True)
            return st == "done" and self._dock_alive()
        ok = bool(ev.wait(timeout=timeout_s))
        if not ok:
            self._send_line("#STOP_WHEELS")
        return ok and self._dock_alive()

    def _compute_dock_steer_cmd(self, m: dict, lat_off: float, use_side_wall: bool, eff_target: float) -> tuple:
        """Compute continuous reverse steering (delta_yaw_rad, speed_mms, rem_mm) from live LIDAR."""
        d_c = float(m["dist_to_contacts"])
        if m.get("fit_ok"):
            yaw_err = wrap_angle(float(m["wall_yaw"]) - float(self.dock_wall_yaw_ref))
        else:
            yaw_err = wrap_angle(float(self.amcl_pose[2]) - float(self.dock_staging_yaw))
        y_err = float(self._select_dock_lateral_err(m, lat_off, use_side_wall, eff_target) or 0.0)
        taper = min(1.0, max(0.0, (d_c - 0.04) / 0.14))
        lookahead = max(0.26, d_c)
        yaw_target_rel = max(-0.32, min(0.32, math.atan2(y_err, lookahead) * taper))
        delta_yaw = max(-0.40, min(0.40, wrap_angle(yaw_target_rel - yaw_err)))
        spd_mms = 32 if d_c > 0.22 else (24 if d_c > 0.10 else 18)
        rem_mm = int(max(65, min(700, (d_c + 0.070) * 1000)))
        return delta_yaw, spd_mms, rem_mm

    def _dock_backup_finished(self) -> bool:
        return bool(self.dock_ev.is_set() or self._dock_aborted())

    def _try_send_dock_steer(self, lat_off: float, use_side_wall: bool, eff_target: float, last_steer_ts: float) -> float:
        now = time.monotonic()
        if (now - last_steer_ts) < 0.18:
            return last_steer_ts
        m = self._measure_dock_walls(list(self.last_ranges))
        if m is None:
            return last_steer_ts
        delta_yaw, spd_mms, rem_mm = self._compute_dock_steer_cmd(m, lat_off, use_side_wall, eff_target)
        self._send_line(f"#DOCK_STEER {delta_yaw:.4f} {spd_mms} {rem_mm}")
        return now

    def _steer_dock_backup_loop(self, lat_off: float, use_side_wall: bool, eff_target: float, timeout_s: float = 35.0):
        """Continuously steer reverse docking heading & speed using live LIDAR until dock_ev sets."""
        scan_ev = getattr(self, "scan_ev", None)
        if scan_ev is None:
            self.dock_ev.wait(timeout=timeout_s)
            return
        deadline = time.monotonic() + timeout_s
        last_steer_ts = 0.0
        while time.monotonic() < deadline and not self._dock_backup_finished():
            scan_ev.clear()
            got_scan = bool(scan_ev.wait(timeout=0.20))
            if self._dock_backup_finished():
                return
            if got_scan:
                last_steer_ts = self._try_send_dock_steer(lat_off, use_side_wall, eff_target, last_steer_ts)
        if not self.dock_ev.is_set() and getattr(self, "sock", None) is not None:
            self._send_line("#STOP_WHEELS")

    def _dock_aborted(self) -> bool:
        if self.goal_cancel_ev.is_set() or not self._dock_alive():
            self.get_logger().warning(f"Dock servo aborted (cancel={self.goal_cancel_ev.is_set()}, engaged={self.engaged}, sock={bool(self.sock)}, wheel_drops={self.wheel_drops})")
            return True
        return False

    def _rear_tight_fwd_open(self) -> bool:
        rear_vals = [self.last_ranges[d % 360] for d in range(155, 206) if 0.14 <= self.last_ranges[d % 360] <= 5.0]
        fwd_vals = [self.last_ranges[d % 360] for d in range(-25, 26) if 0.14 <= self.last_ranges[d % 360] <= 5.0]
        return bool(rear_vals and min(rear_vals) < 0.24 and fwd_vals and min(fwd_vals) > 0.42)

    def _dock_align_staging_yaw(self) -> bool:
        if abs(wrap_angle(self.amcl_pose[2] - self.dock_staging_yaw)) <= 0.15:
            return True
        if self._rear_tight_fwd_open():
            self.get_logger().info("Dock pre-rotate: rear tight (<0.24m) -> pulling forward 220mm into open space")
            if not self._send_wait_dock_step("#MOVE 220 75", self.move_done_ev, 6.0) or self._dock_aborted():
                return False
            time.sleep(0.2)
        if not self._send_wait_dock_step(f"#ROTATE {self.dock_staging_yaw:.4f}", self.rotate_done_ev, 6.0) or self._dock_aborted():
            return False
        time.sleep(0.2)
        return True

    def _dock_step_and_remeasure(self, cmd: str, ev, timeout_s: float):
        if not self._send_wait_dock_step(cmd, ev, timeout_s) or self._dock_aborted():
            return None, True
        time.sleep(0.2)
        return self._measure_dock_walls(self._wait_fresh_scan(timeout=5.0)), False

    def _dock_pull_forward_if_tight(self, m: dict, y_err):
        if y_err is None or abs(y_err) <= 0.04:
            return m, False
        need_d = max(0.28, 0.16 + 2.8 * abs(y_err))
        if m["d_back"] >= need_d:
            return m, False
        pull_mm = int((min(0.60, need_d + 0.16) - m["d_back"]) * 1000)
        if pull_mm <= 25:
            return m, False
        return self._dock_step_and_remeasure(f"#MOVE {pull_mm} 90", self.move_done_ev, 7.0)

    def _dock_align_to_walls(self, m: dict, attempt_num: int, lat_off: float, use_side_wall: bool, eff_target: float):
        y_err = self._select_dock_lateral_err(m, lat_off, use_side_wall, eff_target)
        m, fatal = self._dock_pull_forward_if_tight(m, y_err)
        if fatal or m is None:
            return None, fatal
        yaw_err = wrap_angle(m["wall_yaw"] - self.dock_wall_yaw_ref)
        if use_side_wall and m["fit_ok"] and 0.35 < abs(yaw_err) < 0.90:
            self.get_logger().info(f"Dock coarse square-up: wall_yaw={m['wall_yaw']:+.3f} ref={self.dock_wall_yaw_ref:+.3f} err={yaw_err:+.3f}rad")
            return self._dock_step_and_remeasure(f"#ROTATE_REL {-yaw_err:.4f}", self.rotate_done_ev, 6.0)
        return m, False

    def _select_dock_lateral_err(self, m: dict, lat_off: float, use_side_wall: bool, eff_target: float):
        has_wall = use_side_wall and m["d_wall"] is not None and 0.16 <= m["d_wall"] <= 1.00
        wall_err = (float(m["d_wall"]) - eff_target) if has_wall else None
        has_notch = bool(m.get("dock_notch") and m.get("notch_y_err") is not None)
        notch_err = (float(m["notch_y_err"]) - lat_off) if has_notch else None
        if wall_err is not None:
            if notch_err is not None and abs(notch_err - wall_err) <= 0.08:
                return notch_err
            if notch_err is not None:
                self.get_logger().warning(
                    f"Dock notch_y={notch_err:+.3f}m disagrees with wall_err={wall_err:+.3f}m "
                    f"(d_wall={m['d_wall']:.3f}m, target={eff_target:.3f}m); trusting side wall"
                )
            return wall_err
        return notch_err

    def _dock_maybe_sidestep(self, m: dict, lat_off: float, use_side_wall: bool, eff_target: float):
        """Retained no-op shim; lateral offset is corrected continuously via #DOCK_STEER while backing."""
        return m

    def _log_dock_walls(self, tag: str, m: dict, eff_target: float, use_side_wall: bool):
        dw = f"{m['d_wall']:.3f}m" if m["d_wall"] is not None else "None"
        err = f"{m['d_wall'] - eff_target:+.3f}m" if (use_side_wall and m["d_wall"] is not None) else "disabled"
        nd = f"{m['notch_deg']:.1f}" if m["notch_deg"] is not None else "None"
        nye = f"{m['notch_y_err']:+.3f}m" if m["notch_y_err"] is not None else "None"
        self.get_logger().info(f"{tag}: d_wall={dw} (target={eff_target:.3f}m, err={err}, wall_yaw={m['wall_yaw']:+.3f}, ref={self.dock_wall_yaw_ref:+.3f}, fit={m['fit_ok']}) d_back={m['d_back']:.3f}m d_dock={m['d_dock']:.3f}m notch={m['dock_notch']} notch_deg={nd} notch_y={nye} contacts~={m['dist_to_contacts']:.3f}m amcl={self.amcl_pose}")

    def _dock_no_motion_detected(self, odom_before: tuple) -> bool:
        if self.dock_result is not None or self.ext_pwr != 0 or self.vext_v >= 10.0:
            return False
        moved = math.hypot(float(self.odom_x) - odom_before[0], float(self.odom_y) - odom_before[1]) + 0.2 * abs(wrap_angle(float(self.odom_th) - odom_before[2]))
        return moved < 0.01

    def _eval_dock_backup_result(self, attempt_num: int, has_more: bool, odom_before: tuple) -> str:
        if self._dock_no_motion_detected(odom_before):
            self.get_logger().warning("[DOCK_NO_MOTION] ESP32 unresponsive during dock backup -> aborting for reconnect")
            return "fail"
        time.sleep(0.75)
        if self.dock_result == "DOCK_REAR_BUMP":
            return self._recover_dock_rear_bump(attempt_num, has_more)
        if self.dock_result == "WHEEL_DROP" or self.wheel_drops:
            self.get_logger().error(f"Dock attempt {attempt_num} hit WHEEL_DROP; aborting dock")
            return "fail"
        if self.dock_result == "DOCKED" or self.ext_pwr == 1 or self.vext_v >= 10.0:
            self.get_logger().info(f"Docked cleanly via LIDAR + wiggle servo on attempt {attempt_num} (ext_pwr={self.ext_pwr}, vext={self.vext_v:.2f}V)")
            return "docked"
        if has_more and not self.wheel_drops:
            self.get_logger().warning(f"Dock attempt {attempt_num} missed contacts; pulling forward 220mm")
            if not self._send_wait_dock_step("#MOVE 220 75", self.move_done_ev, 7.0):
                return "fail"
            self._dock_recover_lost(f"dock_miss_fix_{attempt_num}")
            return "retry"
        return "retry"

    def _recover_dock_rear_bump(self, attempt_num: int, has_more: bool) -> str:
        self.get_logger().warning(f"Dock attempt {attempt_num} hit rear wheel-drop; waiting for +80mm forward clear")
        time.sleep(1.3)
        if self.wheel_drops:
            self.get_logger().error(f"Dock attempt {attempt_num}: wheel drop persisted after forward clear; aborting dock")
            return "fail"
        if has_more:
            if not self._send_wait_dock_step("#MOVE 240 75", self.move_done_ev, 7.0):
                return "fail"
            self._dock_recover_lost(f"dock_bump_{attempt_num}")
            return "retry"
        return "fail"

    def _run_dock_servo_attempt(self, attempt_num: int, lat_off: float, use_side_wall: bool, has_more: bool) -> str:
        if not self._dock_align_staging_yaw():
            return "fail"
        m = self._measure_dock_walls(self._wait_fresh_scan(timeout=5.0))
        if m is None:
            self.get_logger().warning(f"Dock attempt {attempt_num}: dock walls LIDAR unavailable (amcl={self.amcl_pose})")
            self._dock_recover_lost(f"dock_miss_{attempt_num}")
            return "fail" if self._dock_aborted() else "retry"
        eff_target = self.dock_wall_target + lat_off
        self._log_dock_walls(f"Dock attempt {attempt_num} walls", m, eff_target, use_side_wall)
        m, fatal = self._dock_align_to_walls(m, attempt_num, lat_off, use_side_wall, eff_target)
        if fatal or self._dock_aborted():
            return "fail"
        if m is None or (not m["fit_ok"] and abs(wrap_angle(m["wall_yaw"] - self.dock_wall_yaw_ref)) > 0.30):
            self._dock_recover_lost(f"dock_lost_{attempt_num}")
            return "fail" if self._dock_aborted() else "retry"
        d_c = m["dist_to_contacts"]
        wiggle_mm, max_mm = max(0, int((d_c - 0.020) * 1000)), min(650, max(180, int((d_c + 0.080) * 1000)))
        self._log_dock_walls(f"Dock attempt {attempt_num} backup (wiggle={wiggle_mm} max={max_mm})", m, eff_target, use_side_wall)
        odom_before = (float(self.odom_x), float(self.odom_y), float(self.odom_th))
        self.dock_result = None
        self.dock_ev.clear()
        if not self._send_line(f"#DOCK_BACK {max_mm} 25 {wiggle_mm}"):
            return "fail"
        self._steer_dock_backup_loop(lat_off, use_side_wall, eff_target, timeout_s=35.0)
        return self._eval_dock_backup_result(attempt_num, has_more, odom_before)

    def _lidar_dock_servo(self) -> tuple:
        use_side_wall = self.dock_wall_target > 0.0
        lateral_offsets = (0.0, -0.04, 0.04)
        attempts_used = 0
        if self._dock_aborted():
            return False, attempts_used
        self._stationary_pose_fix(label="dock_pre", wait_timeout=5.5)
        if self._dock_aborted():
            return False, attempts_used
        for attempt, lat_off in enumerate(lateral_offsets):
            if self._dock_aborted():
                return False, attempts_used
            attempts_used = attempt + 1
            out = self._run_dock_servo_attempt(attempts_used, lat_off, use_side_wall, attempt < len(lateral_offsets) - 1)
            if out == "docked":
                return True, attempts_used
            if out == "fail":
                return False, attempts_used
        docked = bool(self.ext_pwr == 1 or self.dock_result == "DOCKED")
        if not docked and getattr(self, "sock", None) is not None:
            self._send_line("#STOP_WHEELS")
        return docked, attempts_used

    def _in_dock_staging(self, pre_m) -> bool:
        return (
            pre_m is not None and pre_m["d_back"] < 1.15
            and abs(self.amcl_pose[0] - self.dock_staging_x) < 0.45
            and abs(self.amcl_pose[1] - self.dock_staging_y) < 0.25
            and abs(wrap_angle(self.amcl_pose[2] - self.dock_staging_yaw)) < 0.55
        )

    def _navigate_to_dock_staging(self):
        offsets = ((0.0, 0.0), (0.10, 0.05), (0.17, 0.0), (0.07, -0.05))
        st, no_progress = GoalStatus.STATUS_ABORTED, 0
        for i in range(6):
            dx, dy = offsets[i % len(offsets)]
            sx, sy = self.dock_staging_x + dx, self.dock_staging_y + dy
            d_before = math.hypot(self.amcl_pose[0] - sx, self.amcl_pose[1] - sy)
            st = self.execute_path_goal(sx, sy, yaw=self.dock_staging_yaw, has_yaw=True, timeout_s=max(150.0, min(420.0, d_before * 20.0 + 90.0)), allow_goal_nudge=True)
            if st == GoalStatus.STATUS_SUCCEEDED or not self.engaged or self.wheel_drops or self.goal_cancel_ev.is_set():
                break
            d_after = math.hypot(self.amcl_pose[0] - sx, self.amcl_pose[1] - sy)
            if d_after < d_before - 1.5:
                no_progress = 0
                self.get_logger().warning(f"Staging ({sx:.2f}, {sy:.2f}) attempt {i+1}/6 made {d_before-d_after:.1f}m progress ({self.last_error}); continuing")
                continue
            no_progress += 1
            self.get_logger().warning(f"Staging ({sx:.2f}, {sy:.2f}) attempt {i+1}/6 failed (st={st}, no_progress={no_progress}/3): {self.last_error}")
            if no_progress >= 3:
                break
            self._recover_dock_staging_failure(no_progress)
        return st

    def _recover_dock_staging_failure(self, no_progress: int):
        if no_progress == 1 and (int(getattr(self, "_live_env_added_cells", 0)) > 0 or os.path.exists(self._env_paths()[1])):
            self.get_logger().warning("[DOCK_LIVE_ENV_RESET] Dock staging failed with live_env active -> resetting to static map")
            self._reset_live_env()
            time.sleep(0.5)
            self._clear_costmaps()
            self._stationary_pose_fix("dock_stage_fix", wait_timeout=3.5)
        else:
            self._escape_open_space(prefer_back=True)
            self._clear_costmaps()

    def _maybe_restage_after_drift(self):
        self._stationary_pose_fix("post_stage", wait_timeout=4.5)
        drifted = math.hypot(self.amcl_pose[0] - self.dock_staging_x, self.amcl_pose[1] - self.dock_staging_y) > 0.35 or abs(wrap_angle(self.amcl_pose[2] - self.dock_staging_yaw)) > 0.45
        if not drifted:
            return
        self.get_logger().warning(f"Post-staging Chamfer drift detected (amcl={[round(v, 2) for v in self.amcl_pose]}); re-staging")
        if self._rear_tight_fwd_open():
            self.get_logger().info("Pre-restage: rear tight (<0.24m) -> pulling forward 220mm into open space")
            self._send_wait_dock_step("#MOVE 220 75", self.move_done_ev, 6.0)
            time.sleep(0.2)
        st = self.execute_path_goal(self.dock_staging_x, self.dock_staging_y, yaw=self.dock_staging_yaw, has_yaw=True, timeout_s=60.0, allow_goal_nudge=True)
        if st != GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().warning(f"Dock re-staging returned status={st}: {self.last_error}")

    def srv_dock(self, req, res):
        if not self.engaged or not self.auto_mode or not self.sock:
            res.success, res.message = False, "Engage robot first"
            return res
        self.cancel_active_goal()
        self.goal_cancel_ev.clear()
        with self.ctrl_lock:
            self.busy_maneuver = "dock_nav"
            try:
                self._send_line("#VAC 0")
                self._send_line("#BRUSH 0")
                self.vacuum_on = self.brush_on = False
                if self.ext_pwr == 1 or self.vext_v >= 10.0:
                    self.dock_result = "DOCKED"
                    res.success, res.message = True, f"Already docked (ext_pwr={self.ext_pwr}, vext={self.vext_v:.2f}V)"
                    return res
                pre_m = self._measure_dock_walls(self._wait_fresh_scan(timeout=3.0))
                if not self._in_dock_staging(pre_m):
                    st = self._navigate_to_dock_staging()
                    if st != GoalStatus.STATUS_SUCCEEDED or not self.engaged or self.goal_cancel_ev.is_set():
                        res.success, res.message = False, f"Failed to reach dock staging pose (status={st}): {self.last_error}"
                        return res
                self._maybe_restage_after_drift()
                self.busy_maneuver = "dock_backup"
                docked, attempts_used = self._lidar_dock_servo()
                res.success = docked
                res.message = f"Dock contact ext_pwr={self.ext_pwr} vext={self.vext_v:.2f}V ({self.dock_result}), attempts={attempts_used}, amcl={self.amcl_pose}, odom=({self.odom_x:.2f},{self.odom_y:.2f})"
            except Exception as exc:
                self.last_error = str(exc)
                res.success, res.message = False, f"Dock error: {exc}"
            finally:
                self.busy_maneuver = None
        return res
