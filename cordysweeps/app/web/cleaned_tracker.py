# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Cleaned floor area mask tracker with pose-fix tail warping and PNG rendering."""

import io
import math
import threading

import numpy as np
from PIL import Image

from chassis_geom import brush_geometry
from web.cleaned_tracker_helpers import (
    disk_offsets_for_half_w, init_brush_offsets, paint_cell_if_new,
    pose_within_jump, regular_pt_due, seg_sample_tally, sweep_brush_cells,
    tail_step_paint, tail_warp_u, unpack_odom_xy, unpack_tf_tuple,
)


def _safe_load_kin(kin):
    if kin is not None:
        return kin
    try:
        from kinematics_calibrator import load_kinematics
        return load_kinematics()
    except Exception:
        return {}


class CleanedAreaTracker:
    """Tracks cleaned world floor cells, actual path trajectory, and brush swatch overlay."""

    def __init__(self, meta: dict, kin: dict = None):
        self.lock = threading.Lock()
        self.w, self.h, self.res = int(meta.get("width", 160)), int(meta.get("height", 160)), float(meta.get("resolution", 0.05))
        origin = meta.get("origin") or [0.0, 0.0, 0.0]
        self.ox, self.oy = float(origin[0]), float(origin[1])
        self.grid, self._committed_grid = np.zeros((self.h, self.w), dtype=bool), np.zeros((self.h, self.w), dtype=bool)
        self.version, self.actual_path, self._path_meta = 0, [], []
        self.path_rev = 0
        self._last_fix_seq, self._last_fix_idx, self._last_fix_tf, self._last_stamp_pose = None, 0, None, None
        bx, bw, bd = brush_geometry(_safe_load_kin(kin))
        self._brush_offset_x_m, self._brush_width_m = bx, bw
        lat = round(0.43 * bw, 3)
        self._swath_lat = (-lat, 0.0, lat)
        self._stamp_step, self._stamp_offsets = init_brush_offsets(self.res, bx, bw, bd)

    @staticmethod
    def _wrap_angle(a: float) -> float:
        return (a + math.pi) % (2.0 * math.pi) - math.pi

    def _w2rc(self, wx: float, wy: float) -> tuple:
        return (self.h - 1 - int(round((wy - self.oy) / self.res)), int(round((wx - self.ox) / self.res)))

    def _paint_brush_at(self, grid: np.ndarray, x: float, y: float, th: float) -> bool:
        ct, st, changed = math.cos(th), math.sin(th), False
        for lx, ly in self._stamp_offsets:
            changed = paint_cell_if_new(grid, *self._w2rc(x + lx * ct - ly * st, y + lx * st + ly * ct), self.h, self.w) or changed
        return changed

    def _paint_brush_segment(self, grid: np.ndarray, x0, y0, th0, x1, y1, th1) -> bool:
        dth = self._wrap_angle(th1 - th0)
        steps = max(1, int(math.ceil(math.hypot(x1 - x0, y1 - y0) / self._stamp_step)), int(math.ceil(abs(dth) / 0.20)))
        changed = False
        for k in range(steps + 1):
            t = k / float(steps)
            changed = self._paint_brush_at(grid, x0 + t * (x1 - x0), y0 + t * (y1 - y0), self._wrap_angle(th0 + t * dth)) or changed
        return changed

    def _meta_yaw(self, idx: int, default: float) -> float:
        return float(self._path_meta[idx][3]) if len(self._path_meta[idx]) >= 4 else default

    def _paint_tail_onto(self, grid: np.ndarray, start_idx: int) -> bool:
        changed = False
        for j in range(max(0, start_idx), len(self.actual_path)):
            changed = tail_step_paint(self, grid, j) or changed
        return changed

    def _stamp_pose_grid(self, x_f: float, y_f: float, th_f: float) -> bool:
        prev = self._last_stamp_pose
        if pose_within_jump(prev, x_f, y_f):
            return self._paint_brush_segment(self.grid, prev[0], prev[1], prev[2], x_f, y_f, th_f)
        return self._paint_brush_at(self.grid, x_f, y_f, th_f)

    def stamp_pose(self, x: float, y: float, th: float):
        x_f, y_f, th_f = float(x), float(y), float(th)
        with self.lock:
            changed = self._stamp_pose_grid(x_f, y_f, th_f)
            self._last_stamp_pose = (x_f, y_f, th_f)
            self.version += int(changed)

    def _resolve_heading(self, px: float, py: float, th) -> float:
        if th is not None:
            return self._wrap_angle(float(th))
        if self.actual_path and math.hypot(px - self.actual_path[-1][0], py - self.actual_path[-1][1]) >= 0.01:
            return math.atan2(py - self.actual_path[-1][1], px - self.actual_path[-1][0])
        return float(self._path_meta[-1][3]) if self._path_meta else 0.0

    def _seed_first_fix_pt(self, px, py, px_f, py_f, c_flag, ox, oy, cur_th, cleaning) -> None:
        self.actual_path.append([px, py, c_flag])
        self._path_meta.append([ox, oy, 0.0, cur_th])
        if cleaning:
            changed = self._paint_brush_at(self.grid, px_f, py_f, cur_th)
            self._committed_grid, self._last_stamp_pose = self.grid.copy(), (px_f, py_f, cur_th)
            self.version += int(changed)

    def _init_first_fix(self, px, py, px_f, py_f, c_flag, ox, oy, cur_th, cleaning, seq, tf_t):
        if not self.actual_path:
            self._seed_first_fix_pt(px, py, px_f, py_f, c_flag, ox, oy, cur_th, cleaning)
        self._last_fix_seq, self._last_fix_idx, self._last_fix_tf = seq, max(0, len(self.actual_path) - 1), tf_t

    def _apply_tail_warp(self, i0: int, n: int, dx: float, dy: float, dyaw: float, raw_x: float, raw_y: float):
        s0_arc = self._path_meta[i0][2]
        total_s = (self._path_meta[-1][2] - s0_arc) + math.hypot(raw_x - self.actual_path[-1][0], raw_y - self.actual_path[-1][1])
        for j in range(i0 + 1, n):
            u = tail_warp_u(self._path_meta[j][2], s0_arc, total_s, j, i0, n)
            self.actual_path[j][0], self.actual_path[j][1] = round(self.actual_path[j][0] + u * dx, 3), round(self.actual_path[j][1] + u * dy, 3)
            self._path_meta[j][3] = self._wrap_angle(self._path_meta[j][3] + u * dyaw)
        self.path_rev += 1

    def _can_warp_tail(self, ox, oy) -> bool:
        return self._last_fix_tf is not None and ox is not None and oy is not None and bool(self.actual_path)

    @staticmethod
    def _tail_warp_significant(dx: float, dy: float, dyaw: float) -> bool:
        return math.hypot(dx, dy) >= 0.004 or abs(dyaw) >= 0.01

    def _warp_path_tail(self, i0: int, px_f: float, py_f: float, ox, oy, tf_t):
        if not self._can_warp_tail(ox, oy):
            return
        tx0, ty0, tyaw0 = self._last_fix_tf
        raw_x, raw_y = tx0 + math.cos(tyaw0) * ox - math.sin(tyaw0) * oy, ty0 + math.sin(tyaw0) * ox + math.cos(tyaw0) * oy
        dx, dy = px_f - raw_x, py_f - raw_y
        dyaw = self._wrap_angle(tf_t[2] - tyaw0) if tf_t is not None else 0.0
        if len(self.actual_path) > i0 + 1 and self._tail_warp_significant(dx, dy, dyaw):
            self._apply_tail_warp(i0, len(self.actual_path), dx, dy, dyaw, raw_x, raw_y)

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
            return
        self.actual_path[-1][0], self.actual_path[-1][1] = px, py
        self._path_meta[-1][0], self._path_meta[-1][1], self._path_meta[-1][3] = ox, oy, cur_th

    def _apply_pose_fix(self, seq, px, py, px_f, py_f, c_flag, ox, oy, cur_th, cleaning, tf_t):
        i0 = min(self._last_fix_idx, len(self.actual_path) - 1) if self.actual_path else 0
        self._warp_path_tail(i0, px_f, py_f, ox, oy, tf_t)
        self._append_or_update_fix_pt(px, py, c_flag, ox, oy, cur_th)
        new_grid = self._committed_grid.copy()
        self._paint_tail_onto(new_grid, i0)
        self.version += int(not np.array_equal(new_grid, self.grid))
        self._committed_grid, self.grid = new_grid.copy(), new_grid
        self._last_fix_seq, self._last_fix_idx = seq, len(self.actual_path) - 1
        if tf_t is not None:
            self._last_fix_tf = tf_t
        self._last_stamp_pose = (px_f, py_f, cur_th) if cleaning else None

    def _last_path_clean_pose(self, px_f: float, py_f: float, cur_th: float):
        if not self.actual_path or self.actual_path[-1][2] != 1:
            return None
        p_th = float(self._path_meta[-1][3]) if self._path_meta else cur_th
        return (self.actual_path[-1][0], self.actual_path[-1][1], p_th) if pose_within_jump(self.actual_path[-1], px_f, py_f) else None

    def _prev_clean_pose(self, px_f: float, py_f: float, cur_th: float):
        if pose_within_jump(self._last_stamp_pose, px_f, py_f):
            return self._last_stamp_pose
        return self._last_path_clean_pose(px_f, py_f, cur_th)

    def _append_regular_pt(self, px, py, c_flag, ox, oy, cur_th, cleaning: bool):
        if not self.actual_path:
            self.actual_path.append([px, py, c_flag])
            self._path_meta.append([ox, oy, 0.0, cur_th])
            return
        lx, ly, lc = self.actual_path[-1]
        prev_th = float(self._path_meta[-1][3]) if self._path_meta else cur_th
        step_d = math.hypot(px - lx, py - ly)
        if regular_pt_due(step_d, lc, c_flag, cleaning, self._wrap_angle(cur_th - prev_th)):
            self.actual_path.append([px, py, c_flag])
            self._path_meta.append([ox, oy, self._path_meta[-1][2] + step_d, cur_th])

    def _paint_regular_pose(self, px_f: float, py_f: float, cur_th: float, prev_pose):
        p_chg = self._paint_brush_segment(self.grid, prev_pose[0], prev_pose[1], prev_pose[2], px_f, py_f, cur_th) if prev_pose is not None else self._paint_brush_at(self.grid, px_f, py_f, cur_th)
        self._last_stamp_pose = (px_f, py_f, cur_th)
        self.version += int(p_chg)

    def _handle_pose_fix_seq(self, pose_fix_seq, px, py, px_f, py_f, c_flag, ox, oy, cur_th, cleaning, tf_t) -> bool:
        if pose_fix_seq is None:
            return False
        seq = int(pose_fix_seq)
        if self._last_fix_seq is None:
            self._init_first_fix(px, py, px_f, py_f, c_flag, ox, oy, cur_th, cleaning, seq, tf_t)
            return True
        if seq < self._last_fix_seq:
            self._committed_grid, self._last_fix_seq, self._last_fix_idx, self._last_fix_tf = self.grid.copy(), seq, max(0, len(self.actual_path) - 1), tf_t
            return False
        if seq > self._last_fix_seq:
            self._apply_pose_fix(seq, px, py, px_f, py_f, c_flag, ox, oy, cur_th, cleaning, tf_t)
            return True
        return False

    @staticmethod
    def _unpack_odom_tf(odom, tf_map_odom) -> tuple:
        ox, oy = unpack_odom_xy(odom)
        return ox, oy, unpack_tf_tuple(tf_map_odom)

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

    def _tally_brush_pairs(self, parts: list) -> tuple:
        return sum(p[0] for p in parts), sum(p[1] for p in parts)

    def _brush_swath_counts(self, bx: float, by: float, nx: float, ny: float, offsets: tuple) -> tuple:
        parts = [seg_sample_tally(self, bx + lat * nx, by + lat * ny) for lat in offsets]
        return sum(p[1] for p in parts), sum(p[0] for p in parts)

    def _resolve_ahead_yaw(self, x: float, y: float, th: float, goal_xy) -> float:
        if goal_xy is not None and math.hypot(goal_xy[0] - x, goal_xy[1] - y) >= 0.20:
            return math.atan2(goal_xy[1] - y, goal_xy[0] - x)
        return th

    def is_brush_ahead_cleaned(self, x: float, y: float, th: float, lookahead_m: float = 0.55, goal_xy: tuple = None, min_ratio: float = 0.95) -> bool:
        eff_th = self._resolve_ahead_yaw(x, y, th, goal_xy)
        ct, st, n_steps = math.cos(eff_th), math.sin(eff_th), max(2, int(round(lookahead_m / 0.05))) + 1
        with self.lock:
            cleaned, total = self._tally_brush_pairs([self._brush_swath_counts(x + (0.08 + i * 0.05) * ct, y + (0.08 + i * 0.05) * st, -st, ct, self._swath_lat) for i in range(n_steps)])
        return total >= 6 and (cleaned / float(total)) >= float(min_ratio)

    def _strip_all_cleaned(self, bx: float, by: float, nx: float, ny: float) -> bool:
        cln, tot = self._brush_swath_counts(bx, by, nx, ny, self._swath_lat)
        return tot >= 2 and cln == tot

    def _clean_run_vec(self, x: float, y: float, th: float, max_m: float, goal_xy):
        if goal_xy is None:
            return math.cos(th), math.sin(th), float(max_m)
        dx, dy = float(goal_xy[0]) - x, float(goal_xy[1]) - y
        d_goal = math.hypot(dx, dy)
        return (None, None, 0.0) if d_goal < 0.20 else (dx / d_goal, dy / d_goal, min(float(max_m), d_goal))

    def _clean_run_step(self, x: float, y: float, tx: float, ty: float, i: int, last_clean_s: float) -> tuple:
        s = 0.10 + i * 0.05
        ok = self._strip_all_cleaned(x + s * tx, y + s * ty, -ty, tx)
        return ok, (s if ok else last_clean_s)

    def _scan_clean_run_locked(self, x: float, y: float, tx: float, ty: float, steps: int) -> float:
        last_clean_s, i, ok = 0.0, 0, True
        while ok and i < steps:
            ok, last_clean_s = self._clean_run_step(x, y, tx, ty, i, last_clean_s)
            i += 1
        return last_clean_s

    def cleaned_run_ahead_m(self, x: float, y: float, th: float, max_m: float = 2.2, goal_xy: tuple = None) -> float:
        """Return continuous already-cleaned distance ahead along goal vector or heading."""
        tx, ty, limit = self._clean_run_vec(x, y, th, max_m, goal_xy)
        if tx is None or limit < 0.20:
            return 0.0
        with self.lock:
            return self._scan_clean_run_locked(x, y, tx, ty, int(math.floor((limit - 0.10) / 0.05)) + 1)

    def _disk_cleaned_ratio(self, x: float, y: float, half_w: float) -> tuple:
        parts = [seg_sample_tally(self, x + ox, y + oy) for ox, oy in disk_offsets_for_half_w(half_w)]
        return sum(p[1] for p in parts), sum(p[0] for p in parts)

    def _segment_swath_ratio(self, x0: float, y0: float, dx: float, dy: float, dist: float, half_w: float) -> tuple:
        tx, ty, steps = dx / dist, dy / dist, max(2, int(math.ceil(dist / 0.04)))
        offsets = (-half_w, -0.5 * half_w, 0.0, 0.5 * half_w, half_w)
        return self._tally_brush_pairs([self._brush_swath_counts(x0 + (k / float(steps)) * dist * tx, y0 + (k / float(steps)) * dist * ty, -ty, tx, offsets) for k in range(steps + 1)])

    @staticmethod
    def _sweep_heading(dx: float, dy: float, dist: float, yaw) -> float:
        if dist >= 0.03:
            return math.atan2(dy, dx)
        return float(yaw) if yaw is not None else 0.0

    def brush_sweep_already_cleaned(self, x0: float, y0: float, x1: float, y1: float, yaw=None, min_ratio: float = 0.95) -> bool:
        """True if unique brush-footprint cells swept from (x0,y0) to (x1,y1) are already cleaned."""
        dx, dy = float(x1) - float(x0), float(y1) - float(y0)
        th = self._sweep_heading(dx, dy, math.hypot(dx, dy), yaw)
        with self.lock:
            cells = sweep_brush_cells(self, float(x0), float(y0), float(x1), float(y1), th)
            cleaned = sum(1 for r, c in cells if self.grid[r, c])
        return len(cells) >= 5 and (cleaned / float(len(cells))) >= float(min_ratio)

    def is_short_segment_cleaned(self, x0: float, y0: float, x1: float, y1: float, half_w: float = 0.11, min_ratio: float = 0.90) -> bool:
        """True if brush swath along a short segment (or endpoint disk) is already cleaned."""
        dx, dy = float(x1) - float(x0), float(y1) - float(y0)
        dist = math.hypot(dx, dy)
        with self.lock:
            cleaned, total = self._disk_cleaned_ratio(float(x1), float(y1), half_w) if dist < 0.03 else self._segment_swath_ratio(float(x0), float(y0), dx, dy, dist, half_w)
        return total >= 5 and (cleaned / float(total)) >= float(min_ratio)

    def is_segment_cleaned(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        dist = math.hypot(x1 - x0, y1 - y0)
        if dist < 1.60:
            return False
        tx, ty, steps = (x1 - x0) / dist, (y1 - y0) / dist, max(3, int(round(dist / 0.05)))
        with self.lock:
            cleaned, total = self._tally_brush_pairs([self._brush_swath_counts(x0 + (i / float(steps)) * dist * tx, y0 + (i / float(steps)) * dist * ty, -ty, tx, self._swath_lat) for i in range(steps + 1)])
        return total >= 12 and (cleaned / float(total)) >= 0.95

    def cleaned_area_m2(self) -> float:
        with self.lock:
            return round(int(np.count_nonzero(self.grid)) * self.res * self.res, 2)
