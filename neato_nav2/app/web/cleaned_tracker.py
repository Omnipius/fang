# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Cleaned floor area mask tracker with pose-fix tail warping and PNG rendering."""

import io
import math
import threading

import numpy as np
from PIL import Image


class CleanedAreaTracker:
    """Tracks cleaned world floor cells, actual path trajectory, and brush swatch overlay."""

    def __init__(self, meta: dict):
        self.lock = threading.Lock()
        self.w = int(meta.get("width", 160))
        self.h = int(meta.get("height", 160))
        self.res = float(meta.get("resolution", 0.05))
        origin = meta.get("origin") or [0.0, 0.0, 0.0]
        self.ox, self.oy = float(origin[0]), float(origin[1])
        self.grid = np.zeros((self.h, self.w), dtype=bool)
        self._committed_grid = np.zeros((self.h, self.w), dtype=bool)
        self.version = 0
        self.actual_path = []
        self._path_meta = []
        self._last_fix_seq = None
        self._last_fix_idx = 0
        self._last_fix_tf = None
        self._last_stamp_pose = None
        sp = min(0.04, max(0.015, self.res * 0.85))
        self._stamp_step = sp
        nx = max(2, int(round((0.160 - 0.055) / sp)) + 1)
        ny = max(2, int(round(0.280 / sp)) + 1)
        xs_s = [0.055 + i * (0.160 - 0.055) / float(nx - 1) for i in range(nx)]
        ys_s = [-0.140 + j * 0.280 / float(ny - 1) for j in range(ny)]
        self._stamp_offsets = [(lx, ly) for lx in xs_s for ly in ys_s]

    @staticmethod
    def _wrap_angle(a: float) -> float:
        return (a + math.pi) % (2.0 * math.pi) - math.pi

    def _w2rc(self, wx: float, wy: float) -> tuple:
        return (self.h - 1 - int(round((wy - self.oy) / self.res)), int(round((wx - self.ox) / self.res)))

    def _paint_brush_at(self, grid: np.ndarray, x: float, y: float, th: float) -> bool:
        ct, st = math.cos(th), math.sin(th)
        changed = False
        for lx, ly in self._stamp_offsets:
            r, c = self._w2rc(x + lx * ct - ly * st, y + lx * st + ly * ct)
            if 0 <= r < self.h and 0 <= c < self.w and not grid[r, c]:
                grid[r, c] = True
                changed = True
        return changed

    def _paint_brush_segment(self, grid: np.ndarray, x0, y0, th0, x1, y1, th1) -> bool:
        dth = self._wrap_angle(th1 - th0)
        steps = max(1, int(math.ceil(math.hypot(x1 - x0, y1 - y0) / self._stamp_step)), int(math.ceil(abs(dth) / 0.20)))
        changed = False
        for k in range(steps + 1):
            t = k / float(steps)
            if self._paint_brush_at(grid, x0 + t * (x1 - x0), y0 + t * (y1 - y0), self._wrap_angle(th0 + t * dth)):
                changed = True
        return changed

    def _meta_yaw(self, idx: int, default: float) -> float:
        return float(self._path_meta[idx][3]) if len(self._path_meta[idx]) >= 4 else default

    def _paint_tail_onto(self, grid: np.ndarray, start_idx: int) -> bool:
        changed = False
        for j in range(max(0, start_idx), len(self.actual_path)):
            if self.actual_path[j][2] != 1:
                continue
            th_j, px_j, py_j = self._meta_yaw(j, 0.0), self.actual_path[j][0], self.actual_path[j][1]
            if j > 0 and self.actual_path[j - 1][2] == 1:
                changed = self._paint_brush_segment(grid, self.actual_path[j - 1][0], self.actual_path[j - 1][1], self._meta_yaw(j - 1, th_j), px_j, py_j, th_j) or changed
            else:
                changed = self._paint_brush_at(grid, px_j, py_j, th_j) or changed
        return changed

    def stamp_pose(self, x: float, y: float, th: float):
        x_f, y_f, th_f = float(x), float(y), float(th)
        with self.lock:
            prev = self._last_stamp_pose
            if prev is not None and math.hypot(x_f - prev[0], y_f - prev[1]) <= 0.80:
                changed = self._paint_brush_segment(self.grid, prev[0], prev[1], prev[2], x_f, y_f, th_f)
            else:
                changed = self._paint_brush_at(self.grid, x_f, y_f, th_f)
            self._last_stamp_pose = (x_f, y_f, th_f)
            if changed:
                self.version += 1

    def _resolve_heading(self, px: float, py: float, th) -> float:
        if th is not None:
            return self._wrap_angle(float(th))
        if self.actual_path and math.hypot(px - self.actual_path[-1][0], py - self.actual_path[-1][1]) >= 0.01:
            return math.atan2(py - self.actual_path[-1][1], px - self.actual_path[-1][0])
        return float(self._path_meta[-1][3]) if self._path_meta else 0.0

    def _init_first_fix(self, px, py, px_f, py_f, c_flag, ox, oy, cur_th, cleaning, seq, tf_t):
        if not self.actual_path:
            self.actual_path.append([px, py, c_flag])
            self._path_meta.append([ox, oy, 0.0, cur_th])
            if cleaning:
                changed = self._paint_brush_at(self.grid, px_f, py_f, cur_th)
                self._committed_grid = self.grid.copy()
                self._last_stamp_pose = (px_f, py_f, cur_th)
                if changed:
                    self.version += 1
        self._last_fix_seq = seq
        self._last_fix_idx = max(0, len(self.actual_path) - 1)
        self._last_fix_tf = tf_t

    def _apply_tail_warp(self, i0: int, n: int, dx: float, dy: float, dyaw: float, raw_x: float, raw_y: float):
        s0_arc = self._path_meta[i0][2]
        total_s = (self._path_meta[-1][2] - s0_arc) + math.hypot(raw_x - self.actual_path[-1][0], raw_y - self.actual_path[-1][1])
        for j in range(i0 + 1, n):
            u = max(0.0, min(1.0, ((self._path_meta[j][2] - s0_arc) / total_s) if total_s > 1e-4 else ((j - i0) / float(n - i0))))
            self.actual_path[j][0], self.actual_path[j][1] = round(self.actual_path[j][0] + u * dx, 3), round(self.actual_path[j][1] + u * dy, 3)
            self._path_meta[j][3] = self._wrap_angle(self._path_meta[j][3] + u * dyaw)

    def _can_warp_tail(self, ox, oy) -> bool:
        return self._last_fix_tf is not None and ox is not None and oy is not None and bool(self.actual_path)

    def _warp_path_tail(self, i0: int, px_f: float, py_f: float, ox, oy, tf_t):
        if not self._can_warp_tail(ox, oy):
            return
        tx0, ty0, tyaw0 = self._last_fix_tf
        c0, s0 = math.cos(tyaw0), math.sin(tyaw0)
        raw_x, raw_y = tx0 + c0 * ox - s0 * oy, ty0 + s0 * ox + c0 * oy
        dx, dy = px_f - raw_x, py_f - raw_y
        dyaw = self._wrap_angle(tf_t[2] - tyaw0) if tf_t is not None else 0.0
        n = len(self.actual_path)
        if n > i0 + 1 and (math.hypot(dx, dy) >= 0.004 or abs(dyaw) >= 0.01):
            self._apply_tail_warp(i0, n, dx, dy, dyaw, raw_x, raw_y)

    def _append_or_update_fix_pt(self, px, py, c_flag, ox, oy, cur_th):
        if not self.actual_path:
            self.actual_path.append([px, py, c_flag])
            self._path_meta.append([ox, oy, 0.0, cur_th])
            return
        lx, ly, lc = self.actual_path[-1]
        step_d = math.hypot(px - lx, py - ly)
        if step_d >= 0.02 or lc != c_flag:
            self.actual_path.append([px, py, c_flag])
            self._path_meta.append([ox, oy, self._path_meta[-1][2] + step_d, cur_th])
        else:
            self.actual_path[-1][0], self.actual_path[-1][1] = px, py
            self._path_meta[-1][0], self._path_meta[-1][1], self._path_meta[-1][3] = ox, oy, cur_th

    def _apply_pose_fix(self, seq, px, py, px_f, py_f, c_flag, ox, oy, cur_th, cleaning, tf_t):
        i0 = min(self._last_fix_idx, len(self.actual_path) - 1) if self.actual_path else 0
        self._warp_path_tail(i0, px_f, py_f, ox, oy, tf_t)
        self._append_or_update_fix_pt(px, py, c_flag, ox, oy, cur_th)
        new_grid = self._committed_grid.copy()
        self._paint_tail_onto(new_grid, i0)
        mask_changed = not np.array_equal(new_grid, self.grid)
        self._committed_grid = new_grid.copy()
        self.grid = new_grid
        if mask_changed:
            self.version += 1
        self._last_fix_seq = seq
        self._last_fix_idx = len(self.actual_path) - 1
        if tf_t is not None:
            self._last_fix_tf = tf_t
        self._last_stamp_pose = (px_f, py_f, cur_th) if cleaning else None

    def _prev_clean_pose(self, px_f: float, py_f: float, cur_th: float):
        if self._last_stamp_pose is not None and math.hypot(px_f - self._last_stamp_pose[0], py_f - self._last_stamp_pose[1]) <= 0.80:
            return self._last_stamp_pose
        if self.actual_path and self.actual_path[-1][2] == 1:
            p_th = float(self._path_meta[-1][3]) if self._path_meta else cur_th
            if math.hypot(px_f - self.actual_path[-1][0], py_f - self.actual_path[-1][1]) <= 0.80:
                return (self.actual_path[-1][0], self.actual_path[-1][1], p_th)
        return None

    def _append_regular_pt(self, px, py, c_flag, ox, oy, cur_th, cleaning: bool):
        if not self.actual_path:
            self.actual_path.append([px, py, c_flag])
            self._path_meta.append([ox, oy, 0.0, cur_th])
            return
        lx, ly, lc = self.actual_path[-1]
        prev_th = float(self._path_meta[-1][3]) if self._path_meta else cur_th
        step_d = math.hypot(px - lx, py - ly)
        if step_d >= 0.05 or lc != c_flag or (cleaning and abs(self._wrap_angle(cur_th - prev_th)) >= 0.25):
            self.actual_path.append([px, py, c_flag])
            self._path_meta.append([ox, oy, self._path_meta[-1][2] + step_d, cur_th])

    def _paint_regular_pose(self, px_f: float, py_f: float, cur_th: float, prev_pose):
        if prev_pose is not None:
            p_chg = self._paint_brush_segment(self.grid, prev_pose[0], prev_pose[1], prev_pose[2], px_f, py_f, cur_th)
        else:
            p_chg = self._paint_brush_at(self.grid, px_f, py_f, cur_th)
        self._last_stamp_pose = (px_f, py_f, cur_th)
        if p_chg:
            self.version += 1

    def _handle_pose_fix_seq(self, pose_fix_seq, px, py, px_f, py_f, c_flag, ox, oy, cur_th, cleaning, tf_t) -> bool:
        if pose_fix_seq is None:
            return False
        seq = int(pose_fix_seq)
        if self._last_fix_seq is None:
            self._init_first_fix(px, py, px_f, py_f, c_flag, ox, oy, cur_th, cleaning, seq, tf_t)
            return True
        if seq < self._last_fix_seq:
            # Driver restarted and reset pose_fix_seq; commit current grid and re-baseline epoch.
            self._committed_grid = self.grid.copy()
            self._last_fix_seq = seq
            self._last_fix_idx = max(0, len(self.actual_path) - 1)
            self._last_fix_tf = tf_t
            return False
        if seq > self._last_fix_seq:
            self._apply_pose_fix(seq, px, py, px_f, py_f, c_flag, ox, oy, cur_th, cleaning, tf_t)
            return True
        return False

    @staticmethod
    def _unpack_odom_tf(odom, tf_map_odom) -> tuple:
        has_odom = bool(odom and len(odom) >= 2)
        ox = float(odom[0]) if has_odom else None
        oy = float(odom[1]) if has_odom else None
        tf_t = tuple(float(v) for v in tf_map_odom[:3]) if (tf_map_odom and len(tf_map_odom) >= 3) else None
        return ox, oy, tf_t

    def record_pose(
        self, x: float, y: float, cleaning: bool, odom: list = None,
        tf_map_odom: list = None, pose_fix_seq: int = None, th: float = None,
    ):
        px_f, py_f = float(x), float(y)
        px, py, c_flag = round(px_f, 3), round(py_f, 3), (1 if cleaning else 0)
        ox, oy, tf_t = self._unpack_odom_tf(odom, tf_map_odom)
        with self.lock:
            cur_th = self._resolve_heading(px, py, th)
            if not self._handle_pose_fix_seq(pose_fix_seq, px, py, px_f, py_f, c_flag, ox, oy, cur_th, cleaning, tf_t):
                self._record_regular_pose(px, py, px_f, py_f, c_flag, ox, oy, cur_th, cleaning)

    def _record_regular_pose(self, px, py, px_f, py_f, c_flag, ox, oy, cur_th, cleaning: bool):
        prev_pose = self._prev_clean_pose(px_f, py_f, cur_th) if cleaning else None
        self._append_regular_pt(px, py, c_flag, ox, oy, cur_th, cleaning)
        if cleaning:
            self._paint_regular_pose(px_f, py_f, cur_th, prev_pose)
        else:
            self._last_stamp_pose = None

    def render_png(self) -> bytes:
        with self.lock:
            rgba = np.zeros((self.h, self.w, 4), dtype=np.uint8)
            rgba[self.grid] = [34, 197, 94, 96]
        buf = io.BytesIO()
        Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
        return buf.getvalue()

    def get_actual_path(self) -> list:
        with self.lock:
            return [[p[0], p[1], p[2]] for p in self.actual_path]

    def _tally_brush_sample(self, wx: float, wy: float) -> tuple:
        r, c = self._w2rc(wx, wy)
        if 0 <= r < self.h and 0 <= c < self.w:
            return (1, int(bool(self.grid[r, c])))
        return (0, 0)

    def _brush_swath_counts(self, bx: float, by: float, nx: float, ny: float, offsets: tuple) -> tuple:
        tot = cln = 0
        for lat in offsets:
            t_i, c_i = self._tally_brush_sample(bx + lat * nx, by + lat * ny)
            tot += t_i
            cln += c_i
        return cln, tot

    def is_brush_ahead_cleaned(
        self, x: float, y: float, th: float, lookahead_m: float = 0.55, goal_xy: tuple = None, min_ratio: float = 0.95
    ) -> bool:
        if goal_xy is not None and math.hypot(goal_xy[0] - x, goal_xy[1] - y) >= 0.20:
            th = math.atan2(goal_xy[1] - y, goal_xy[0] - x)
        ct, st = math.cos(th), math.sin(th)
        total = cleaned = 0
        with self.lock:
            for i in range(max(2, int(round(lookahead_m / 0.05))) + 1):
                lx = 0.08 + i * 0.05
                c_i, t_i = self._brush_swath_counts(x + lx * ct, y + lx * st, -st, ct, (-0.12, 0.0, 0.12))
                cleaned += c_i
                total += t_i
        return total >= 6 and (cleaned / float(total)) >= float(min_ratio)

    def _strip_all_cleaned(self, bx: float, by: float, nx: float, ny: float) -> bool:
        tot = cln = 0
        for lat in (-0.12, 0.0, 0.12):
            r, c = self._w2rc(bx + lat * nx, by + lat * ny)
            if 0 <= r < self.h and 0 <= c < self.w:
                tot += 1
                cln += int(bool(self.grid[r, c]))
        return tot >= 2 and cln == tot

    def cleaned_run_ahead_m(
        self, x: float, y: float, th: float, max_m: float = 2.2, goal_xy: tuple = None
    ) -> float:
        """Return continuous already-cleaned distance ahead along goal vector or heading."""
        if goal_xy is not None:
            dx, dy = float(goal_xy[0]) - x, float(goal_xy[1]) - y
            d_goal = math.hypot(dx, dy)
            if d_goal < 0.20:
                return 0.0
            tx, ty, limit = dx / d_goal, dy / d_goal, min(float(max_m), d_goal)
        else:
            tx, ty, limit = math.cos(th), math.sin(th), float(max_m)
        steps = int(math.floor((limit - 0.10) / 0.05)) + 1 if limit >= 0.20 else 0
        last_clean_s = 0.0
        with self.lock:
            for i in range(max(0, steps)):
                s = 0.10 + i * 0.05
                if self._strip_all_cleaned(x + s * tx, y + s * ty, -ty, tx):
                    last_clean_s = s
                else:
                    break
        return last_clean_s

    def _disk_cleaned_ratio(self, x: float, y: float, half_w: float) -> tuple:
        total = cleaned = 0
        r2_lim = half_w * half_w + 1e-6
        for ox in (-half_w, -0.5 * half_w, 0.0, 0.5 * half_w, half_w):
            for oy in (-half_w, -0.5 * half_w, 0.0, 0.5 * half_w, half_w):
                if ox * ox + oy * oy <= r2_lim:
                    r, c = self._w2rc(x + ox, y + oy)
                    if 0 <= r < self.h and 0 <= c < self.w:
                        total += 1
                        cleaned += int(bool(self.grid[r, c]))
        return cleaned, total

    def _segment_swath_ratio(self, x0: float, y0: float, dx: float, dy: float, dist: float, half_w: float) -> tuple:
        tx, ty = dx / dist, dy / dist
        steps = max(2, int(math.ceil(dist / 0.04)))
        offsets = (-half_w, -0.5 * half_w, 0.0, 0.5 * half_w, half_w)
        total = cleaned = 0
        for k in range(steps + 1):
            s = (k / float(steps)) * dist
            c_i, t_i = self._brush_swath_counts(x0 + s * tx, y0 + s * ty, -ty, tx, offsets)
            cleaned += c_i
            total += t_i
        return cleaned, total

    def is_short_segment_cleaned(
        self, x0: float, y0: float, x1: float, y1: float, half_w: float = 0.11, min_ratio: float = 0.90
    ) -> bool:
        """True if brush swath along a short segment (or endpoint disk) is already cleaned."""
        dx, dy = float(x1) - float(x0), float(y1) - float(y0)
        dist = math.hypot(dx, dy)
        with self.lock:
            if dist < 0.03:
                cleaned, total = self._disk_cleaned_ratio(float(x1), float(y1), half_w)
            else:
                cleaned, total = self._segment_swath_ratio(float(x0), float(y0), dx, dy, dist, half_w)
        return total >= 5 and (cleaned / float(total)) >= float(min_ratio)

    def is_segment_cleaned(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        dist = math.hypot(x1 - x0, y1 - y0)
        if dist < 1.60:
            return False
        tx, ty = (x1 - x0) / dist, (y1 - y0) / dist
        steps = max(3, int(round(dist / 0.05)))
        total = cleaned = 0
        with self.lock:
            for i in range(steps + 1):
                s = (i / float(steps)) * dist
                for lat in (-0.12, 0.0, 0.12):
                    r, c = self._w2rc(x0 + s * tx - lat * ty, y0 + s * ty + lat * tx)
                    if 0 <= r < self.h and 0 <= c < self.w:
                        total += 1
                        cleaned += int(bool(self.grid[r, c]))
        return total >= 12 and (cleaned / float(total)) >= 0.95

    def cleaned_area_m2(self) -> float:
        with self.lock:
            return round(int(np.count_nonzero(self.grid)) * self.res * self.res, 2)
