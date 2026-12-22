# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Autonomous frontier exploration for single-pass zero-prior-map 2 cm room discovery."""

from collections import deque
from contextlib import nullcontext
import heapq
import math
import threading
import time
from types import SimpleNamespace

import numpy as np

from grid_ops import disk_dilation


def _pool_coarse(raw_grid: np.ndarray, res: float, coarse_res: float = 0.06) -> tuple:
    h, w = raw_grid.shape
    k = max(1, int(round(float(coarse_res) / max(1e-4, float(res)))))
    hc, wc = (h + k - 1) // k, (w + k - 1) // k
    pad_h, pad_w = hc * k - h, wc * k - w
    pad = np.pad(raw_grid, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=205) if (pad_h or pad_w) else raw_grid
    blk = pad.reshape(hc, k, wc, k)
    occ_c = (blk < 100).any(axis=(1, 3))
    free_c = (blk >= 230).any(axis=(1, 3)) & (~occ_c)
    unk_c = (~occ_c) & (~free_c)
    return free_c, occ_c, unk_c, k, float(k) * float(res)


def _pool_visited_coarse(visited_mask, shape: tuple, k: int, hc: int, wc: int):
    if visited_mask is None or getattr(visited_mask, "shape", None) != shape:
        return None
    h, w = shape
    pad_h, pad_w = hc * k - h, wc * k - w
    vis = np.asarray(visited_mask, dtype=bool)
    pad = np.pad(vis, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=False) if (pad_h or pad_w) else vis
    return pad.reshape(hc, k, wc, k).any(axis=(1, 3))


def _cell_to_world(cr: int, cc: int, h: int, k: int, res: float, ox: float, oy: float) -> tuple:
    r = min(h - 1, cr * k + k // 2)
    c = cc * k + k // 2
    return float(ox) + c * float(res), float(oy) + (h - 1 - r) * float(res)


def _world_to_coarse(xy: tuple, h: int, hc: int, wc: int, k: int, res: float, ox: float, oy: float) -> tuple:
    col = int(round((float(xy[0]) - float(ox)) / float(res)))
    row = (h - 1) - int(round((float(xy[1]) - float(oy)) / float(res)))
    return min(hc - 1, max(0, row // k)), min(wc - 1, max(0, col // k))


def _step_ok(safe_c: np.ndarray, cr: int, cc: int, dr: int, dc: int) -> bool:
    hc, wc = safe_c.shape
    nr, nc = cr + dr, cc + dc
    if not (0 <= nr < hc and 0 <= nc < wc and safe_c[nr, nc]):
        return False
    return (dr == 0 or dc == 0) or bool(safe_c[cr + dr, cc] and safe_c[cr, cc + dc])


def _dijkstra_coarse(safe_c: np.ndarray, start_rc: tuple) -> np.ndarray:
    hc, wc = safe_c.shape
    sr, sc = start_rc
    rows, cols = np.where(safe_c)
    if rows.size == 0:
        return np.full((hc, wc), np.inf, dtype=np.float64)
    if not safe_c[sr, sc]:
        idx = int(np.argmin((rows - sr) ** 2 + (cols - sc) ** 2))
        sr, sc = int(rows[idx]), int(cols[idx])
    dist = np.full((hc, wc), np.inf, dtype=np.float64)
    dist[sr, sc] = 0.0
    pq = [(0.0, sr, sc)]
    nbrs = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414))
    while pq:
        d, cr, cc = heapq.heappop(pq)
        if d > dist[cr, cc] + 1e-9:
            continue
        for dr, dc, step in nbrs:
            if _step_ok(safe_c, cr, cc, dr, dc):
                nr, nc, nd = cr + dr, cc + dc, d + step
                if nd < dist[nr, nc] - 1e-9:
                    dist[nr, nc] = nd
                    heapq.heappush(pq, (nd, nr, nc))
    return dist


def _bfs_frontier_cluster(fmask: np.ndarray, vis: np.ndarray, r0: int, c0: int) -> list:
    hc, wc = fmask.shape
    q = deque([(r0, c0)])
    vis[r0, c0] = True
    pts = []
    while q:
        cr, cc = q.popleft()
        pts.append((cr, cc))
        for dr, dc in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < hc and 0 <= nc < wc and fmask[nr, nc] and not vis[nr, nc]:
                vis[nr, nc] = True
                q.append((nr, nc))
    return pts


def _cluster_frontiers(fmask: np.ndarray) -> list:
    vis = np.zeros(fmask.shape, dtype=bool)
    clusters = []
    rs, cs = np.where(fmask)
    for r0, c0 in zip(rs.tolist(), cs.tolist()):
        if not vis[r0, c0]:
            pts = _bfs_frontier_cluster(fmask, vis, r0, c0)
            if len(pts) >= 3:
                clusters.append(pts)
    return clusters


def _near_failed(gx: float, gy: float, failed_goals: list) -> bool:
    return any(math.hypot(gx - fx, gy - fy) < 0.35 for fx, fy in (failed_goals or ()))


def _score_frontier(pts: list, dist_c: np.ndarray, occ_c: np.ndarray, vis_c, h: int, k: int, res: float, c_res: float, ox: float, oy: float, failed_goals: list):
    reach = [(r, c, float(dist_c[r, c])) for r, c in pts if math.isfinite(float(dist_c[r, c]))]
    if not reach:
        return None
    mr = sum(r for r, _, _ in reach) / len(reach)
    mc = sum(c for _, c, _ in reach) / len(reach)
    gr, gc, gd = min(reach, key=lambda item: (item[0] - mr) ** 2 + (item[1] - mc) ** 2)
    gx, gy = _cell_to_world(gr, gc, h, k, res, ox, oy)
    if _near_failed(gx, gy, failed_goals):
        return None
    hc, wc = occ_c.shape
    near_wall = bool(np.any(occ_c[max(0, gr - 6) : min(hc, gr + 7), max(0, gc - 6) : min(wc, gc + 7)]))
    unvisited = vis_c is not None and not bool(any(vis_c[r, c] for r, c, _ in reach))
    dist_m = gd * c_res
    info_gain = float(len(pts)) * (1.25 if near_wall else 1.0) * (1.35 if unvisited else 1.0)
    return {"x": round(gx, 3), "y": round(gy, 3), "dist_m": round(dist_m, 3), "cells": len(pts), "score": round(info_gain / (dist_m + 0.6), 4), "near_wall": near_wall}


def detect_frontiers(
    raw_grid: np.ndarray,
    visited_mask: np.ndarray,
    res: float,
    ox: float,
    oy: float,
    robot_xy: tuple,
    robot_radius_m: float = 0.18,
    failed_goals: list = None,
) -> list:
    """Detect reachable frontier clusters on a coarse inflated grid and rank by info_gain/(dist+0.6)."""
    if raw_grid is None or raw_grid.ndim != 2 or raw_grid.size == 0:
        return []
    free_c, occ_c, unk_c, k, c_res = _pool_coarse(raw_grid, res, coarse_res=0.06)
    safe_c = free_c & (~disk_dilation(occ_c, max(1.0, (robot_radius_m + 0.04) / c_res)))
    h = raw_grid.shape[0]
    hc, wc = safe_c.shape
    vis_c = _pool_visited_coarse(visited_mask, raw_grid.shape, k, hc, wc)
    start_rc = _world_to_coarse(robot_xy, h, hc, wc, k, res, ox, oy)
    dist_c = _dijkstra_coarse(safe_c, start_rc)
    up = np.pad(unk_c, 1, mode="constant", constant_values=False)
    fmask = safe_c & (up[:-2, 1:-1] | up[2:, 1:-1] | up[1:-1, :-2] | up[1:-1, 2:])
    out = [
        cand for pts in _cluster_frontiers(fmask)
        if (cand := _score_frontier(pts, dist_c, occ_c, vis_c, h, k, res, c_res, ox, oy, failed_goals)) is not None
    ]
    out.sort(key=lambda item: item["score"], reverse=True)
    return out


def _line_clear(safe_c: np.ndarray, a: tuple, b: tuple) -> bool:
    r0, c0 = a
    r1, c1 = b
    steps = max(abs(r1 - r0), abs(c1 - c0))
    if steps == 0:
        return bool(safe_c[r0, c0])
    for i in range(steps + 1):
        t = i / float(steps)
        if not safe_c[int(round(r0 + t * (r1 - r0))), int(round(c0 + t * (c1 - c0)))]:
            return False
    return True


def _prune_path_los(safe_c: np.ndarray, path_rc: list) -> list:
    if len(path_rc) <= 2:
        return path_rc
    out = [path_rc[0]]
    idx = 0
    while idx < len(path_rc) - 1:
        nxt = len(path_rc) - 1
        while nxt > idx + 1 and not _line_clear(safe_c, path_rc[idx], path_rc[nxt]):
            nxt -= 1
        out.append(path_rc[nxt])
        idx = nxt
    return out


def _astar_coarse(safe_c: np.ndarray, start_rc: tuple, goal_rc: tuple) -> list:
    sr, sc = start_rc
    gr, gc = goal_rc
    g_score = {start_rc: 0.0}
    came = {}
    pq = [(math.hypot(gr - sr, gc - sc), 0.0, sr, sc)]
    nbrs = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414))
    while pq:
        _f, g, cr, cc = heapq.heappop(pq)
        if (cr, cc) == goal_rc:
            path = [(cr, cc)]
            while path[-1] in came:
                path.append(came[path[-1]])
            return list(reversed(path))
        if g > g_score.get((cr, cc), np.inf) + 1e-9:
            continue
        for dr, dc, step in nbrs:
            if _step_ok(safe_c, cr, cc, dr, dc):
                nr, nc, ng = cr + dr, cc + dc, g + step
                if ng < g_score.get((nr, nc), np.inf) - 1e-9:
                    g_score[(nr, nc)] = ng
                    came[(nr, nc)] = (cr, cc)
                    heapq.heappush(pq, (ng + math.hypot(gr - nr, gc - nc), ng, nr, nc))
    return []


def plan_frontier_path(
    raw_grid: np.ndarray,
    res: float,
    ox: float,
    oy: float,
    start_xy: tuple,
    goal_xy: tuple,
    robot_radius_m: float = 0.18,
) -> list:
    """Plan an obstacle-safe world waypoint list from start_xy to goal_xy on raw_grid."""
    if raw_grid is None or raw_grid.ndim != 2 or raw_grid.size == 0:
        return []
    free_c, occ_c, _unk_c, k, c_res = _pool_coarse(raw_grid, res, coarse_res=0.06)
    safe_c = free_c & (~disk_dilation(occ_c, max(1.0, (robot_radius_m + 0.04) / c_res)))
    h = raw_grid.shape[0]
    hc, wc = safe_c.shape
    rows, cols = np.where(safe_c)
    if rows.size == 0:
        return []
    sr, sc = _world_to_coarse(start_xy, h, hc, wc, k, res, ox, oy)
    gr, gc = _world_to_coarse(goal_xy, h, hc, wc, k, res, ox, oy)
    if not safe_c[sr, sc]:
        idx = int(np.argmin((rows - sr) ** 2 + (cols - sc) ** 2))
        sr, sc = int(rows[idx]), int(cols[idx])
    if not safe_c[gr, gc]:
        idx = int(np.argmin((rows - gr) ** 2 + (cols - gc) ** 2))
        gr, gc = int(rows[idx]), int(cols[idx])
    raw_path = _astar_coarse(safe_c, (sr, sc), (gr, gc))
    if not raw_path:
        return []
    pruned = _prune_path_los(safe_c, raw_path)
    return [(round(x, 3), round(y, 3)) for x, y in (_cell_to_world(r, c, h, k, res, ox, oy) for r, c in pruned)]


def _arc_min_range(ranges: list, lo_deg: int, hi_deg: int) -> float:
    if not ranges or len(ranges) < 360:
        return 0.0
    vals = [float(ranges[d % 360]) for d in range(lo_deg, hi_deg + 1) if math.isfinite(float(ranges[d % 360])) and float(ranges[d % 360]) > 0.14]
    return min(vals) if vals else 9.9


class FrontierExplorer:
    """Autonomous single-pass frontier explorer driving NeatoDriver motion primitives."""

    def __init__(self, driver, max_duration_s: float = 2400.0, min_battery_pct: float = 22.0):
        self.driver = driver
        self.max_duration_s = float(max_duration_s)
        self.min_battery_pct = float(min_battery_pct)
        self._stop_ev = threading.Event()
        self._thread = None
        self._lock = threading.Lock()
        self.state = "idle"
        self.message = "Idle"
        self.frontiers_visited = 0
        self.failed_goals = []
        self.start_pose = (0.0, 0.0, 0.0)

    def _set_status(self, state: str, msg: str):
        with self._lock:
            self.state = state
            self.message = msg

    def get_status(self) -> dict:
        with self._lock:
            return {
                "state": self.state, "message": self.message,
                "frontiers_visited": self.frontiers_visited,
                "failed_goals": len(self.failed_goals),
                "running": bool(self._thread is not None and self._thread.is_alive()),
            }

    def start(self, auto_save: bool = True, auto_calibrate: bool = False):
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            self._stop_ev.clear()
            cancel_ev = getattr(self.driver, "goal_cancel_ev", None)
            if cancel_ev is not None:
                cancel_ev.clear()
            self.failed_goals = []
            self.frontiers_visited = 0
            self.state = "starting"
            self.message = "Starting zero-prior exploration"
            self._thread = threading.Thread(target=self._run, args=(bool(auto_save), bool(auto_calibrate)), daemon=True)
            self._thread.start()
            return True

    def stop(self, timeout_s: float = 5.0):
        self._stop_ev.set()
        cancel_ev = getattr(self.driver, "goal_cancel_ev", None)
        if cancel_ev is not None:
            cancel_ev.set()
        if getattr(self.driver, "sock", None) is not None and hasattr(self.driver, "_send_line"):
            try:
                self.driver._send_line("#STOP_WHEELS")
            except Exception:
                pass
        with self._lock:
            th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=timeout_s)

    def _current_pose(self) -> tuple:
        p = getattr(self.driver, "amcl_pose", None) or [0.0, 0.0, 0.0]
        return float(p[0]), float(p[1]), float(p[2])

    def _export_grid(self):
        builder = getattr(self.driver, "_remap_2cm", None)
        if builder is not None and hasattr(builder, "export_live_grid"):
            live = builder.export_live_grid()
            if live is not None:
                return live
        exported = self.driver._extract_active_slam_raw()[0] if hasattr(self.driver, "_extract_active_slam_raw") else None
        if exported is None:
            return None
        raw, _w, _h, res, ox, oy = exported
        return raw, np.zeros_like(raw, dtype=bool), res, ox, oy

    def _safe_backoff(self):
        rear_min = _arc_min_range(getattr(self.driver, "last_ranges", []), 155, 205)
        if rear_min >= 0.24:
            self.driver.execute_move_primitive(-0.08, 0.08, stop_on_obstacle=False)

    def _drive_leg_to(self, wx: float, wy: float) -> bool:
        for _ in range(12):
            if self._stop_ev.is_set() or not getattr(self.driver, "engaged", True):
                return False
            rx, ry, _rth = self._current_pose()
            dist = math.hypot(wx - rx, wy - ry)
            if dist < 0.10:
                return True
            rot = self.driver.execute_rotate_primitive(math.atan2(wy - ry, wx - rx), wait_scan=True)
            if not (rot or {}).get("success", False):
                return False
            mv = self.driver.execute_move_primitive(min(dist, 1.0), 0.14, stop_on_obstacle=True)
            if not (mv or {}).get("success", False) or (mv or {}).get("status", "done") != "done":
                self._safe_backoff()
                return False
        return False

    def _drive_waypoints(self, wps: list) -> bool:
        return all(self._drive_leg_to(wx, wy) for wx, wy in wps)

    def _should_abort_safety(self, t0: float) -> str:
        if self._stop_ev.is_set():
            return "cancelled"
        if not getattr(self.driver, "engaged", False) or getattr(self.driver, "sock", None) is None:
            return "disconnected"
        if (time.monotonic() - t0) >= self.max_duration_s:
            return "timeout"
        if getattr(self.driver, "wheel_drops", False) or getattr(self.driver, "last_error", ""):
            return "fault"
        if getattr(self.driver, "fuel_valid", False) and float(getattr(self.driver, "fuel_pct", 100.0)) <= self.min_battery_pct:
            return "low_battery"
        return ""

    def _dock_after_return(self):
        if getattr(self.driver, "mode", "") == "mapping" and hasattr(self.driver, "_lidar_dock_servo"):
            lock = getattr(self.driver, "ctrl_lock", None) or nullcontext()
            with lock:
                self.driver.busy_maneuver = "dock_backup"
                try:
                    self.driver._lidar_dock_servo()
                finally:
                    self.driver.busy_maneuver = None
            return
        if hasattr(self.driver, "srv_dock"):
            self.driver.srv_dock(None, SimpleNamespace(success=False, message=""))

    def _can_return_drive(self, reason: str) -> bool:
        return (
            reason in ("complete", "low_battery", "timeout")
            and not self._stop_ev.is_set()
            and bool(getattr(self.driver, "engaged", False))
            and getattr(self.driver, "sock", None) is not None
            and not bool(getattr(self.driver, "wheel_drops", False))
        )

    def _return_and_save(self, auto_save: bool, reason: str):
        try:
            if self._can_return_drive(reason):
                self._set_status("returning", f"Returning to dock ({reason})")
                grid = self._export_grid()
                if grid is not None:
                    raw, _vis, res, ox, oy = grid
                    path = plan_frontier_path(raw, res, ox, oy, self._current_pose()[:2], self.start_pose[:2])
                    if path:
                        self._drive_waypoints(path)
                if self._can_return_drive(reason):
                    self._dock_after_return()
        finally:
            if auto_save and reason in ("complete", "low_battery", "timeout"):
                self._set_status("saving", "Saving auto-aligned 2 cm map")
                self.driver.save_mapping()
        self._set_status("completed" if reason == "complete" else reason, f"Exploration finished ({reason})")

    def _maybe_prepare_start(self, auto_calibrate: bool):
        if getattr(self.driver, "ext_pwr", 0) == 1 or float(getattr(self.driver, "vext_v", 0.0)) >= 10.0:
            if getattr(self.driver, "valid_rays", 0) >= 50:
                self.driver.dock_calib_ranges = list(self.driver.last_ranges)
            if hasattr(self.driver, "srv_undock"):
                res = self.driver.srv_undock(None, SimpleNamespace(success=False, message=""))
                if res is not None and not getattr(res, "success", True):
                    raise RuntimeError(getattr(res, "message", "Undock failed"))
        self.start_pose = self._current_pose()
        if auto_calibrate and not self._stop_ev.is_set():
            from driver.auto_calibrator import AutoCalibrator
            self._set_status("calibrating", "Running autonomous calibration")
            AutoCalibrator().run_sync(self.driver)

    def _explore_step(self, empty_streak: int) -> int:
        grid = self._export_grid()
        if grid is None:
            time.sleep(0.5)
            return empty_streak
        raw, vis, res, ox, oy = grid
        with self._lock:
            failed = list(self.failed_goals)
        fronts = detect_frontiers(raw, vis, res, ox, oy, self._current_pose()[:2], failed_goals=failed)
        if not fronts:
            time.sleep(1.0)
            return empty_streak + 1
        goal = fronts[0]
        path = plan_frontier_path(raw, res, ox, oy, self._current_pose()[:2], (goal["x"], goal["y"]))
        if not path or not self._drive_waypoints(path):
            with self._lock:
                self.failed_goals.append((goal["x"], goal["y"]))
            return 0
        self.frontiers_visited += 1
        if goal.get("near_wall") and hasattr(self.driver, "execute_rotate_primitive"):
            self.driver.execute_rotate_primitive(self._current_pose()[2] + math.pi * 0.5, wait_scan=True)
        return 0

    def _run(self, auto_save: bool, auto_calibrate: bool):
        t0 = time.monotonic()
        try:
            self._maybe_prepare_start(auto_calibrate)
            self._set_status("exploring", "Exploring unknown frontiers")
            empty_streak = 0
            while empty_streak < 5:
                reason = self._should_abort_safety(t0)
                if reason:
                    self._return_and_save(auto_save, reason)
                    return
                empty_streak = self._explore_step(empty_streak)
            self._return_and_save(auto_save, "complete")
        except Exception as exc:
            self._set_status("error", f"Exploration failed: {exc}")
