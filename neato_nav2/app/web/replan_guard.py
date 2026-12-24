# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Spatial and anti-loop replan guards replacing arbitrary per-phase count caps."""

import math
import os
import time


def _find_nearest(records: list, xy: tuple, radius_m: float):
    """Return the nearest record within radius_m of xy (order-independent)."""
    px, py = float(xy[0]), float(xy[1])
    best_rec = None
    best_d = float(radius_m)
    for rec in records:
        rx, ry = rec["xy"]
        d = math.hypot(px - rx, py - ry)
        if d <= best_d:
            best_d = d
            best_rec = rec
    return best_rec


def _file_sig(path: str):
    if not path:
        return None
    try:
        st = os.stat(path)
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _env_pair_sig(map_pgm: str, live_env_pgm: str) -> tuple:
    sig = (_file_sig(map_pgm), _file_sig(live_env_pgm))
    return sig, (sig[0] is not None and sig[1] is not None)


def _run_opened_check(check_fn):
    try:
        return bool(check_fn())
    except Exception:
        return None


def _sample_loop_pts(fl: list, step_m: float = 0.10) -> list:
    drives = [
        (float(w["x"]), float(w["y"]))
        for w in (fl or [])
        if w.get("action", "drive") == "drive"
    ]
    if not drives:
        return []
    pts = [drives[0]]
    eff_step = max(1e-3, float(step_m))
    for (x0, y0), (x1, y1) in zip(drives[:-1], drives[1:]):
        dist = math.hypot(x1 - x0, y1 - y0)
        steps = max(1, int(math.ceil(dist / eff_step)))
        for k in range(1, steps + 1):
            t = k / float(steps)
            pts.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    return pts


def _touch_rec(records: list, xy: tuple, cur_env: int, radius_m: float):
    env_i = int(cur_env)
    rec = _find_nearest(records, xy, radius_m)
    if rec is None:
        records.append({"xy": (float(xy[0]), float(xy[1])), "count": 1, "last_env": env_i})
        return
    rec["count"] += 1
    rec["last_env"] = max(rec["last_env"], env_i)


def _point_overlap_fraction(pts: list, done_pts: list, radius_m: float) -> float:
    if not pts or not done_pts:
        return 0.0
    r2 = float(radius_m) * float(radius_m)
    hits = 0
    for px, py in pts:
        if any((px - dx) * (px - dx) + (py - dy) * (py - dy) <= r2 for dx, dy in done_pts):
            hits += 1
    return hits / float(len(pts))


class ReplanGuard:
    """Gates live replans via isolated reactive/proactive disks and file-sig caching."""

    def __init__(
        self,
        phase: str,
        plan_env_ver: int = 0,
        local_radius_m: float = 0.25,
        max_pose_attempts: int = 3,
        max_target_attempts: int = 2,
        proactive_radius_m: float = 0.40,
        max_proactive_pose_attempts: int = 1,
        min_proactive_move_m: float = 0.50,
        min_proactive_dt_s: float = 15.0,
    ):
        self.phase = str(phase)
        self.plan_env_ver = int(plan_env_ver)
        self.local_radius_m = float(local_radius_m)
        self.max_pose_attempts = int(max_pose_attempts)
        self.max_target_attempts = int(max_target_attempts)
        self.proactive_radius_m = float(proactive_radius_m)
        self.max_proactive_pose_attempts = int(max_proactive_pose_attempts)
        self.min_proactive_move_m = float(min_proactive_move_m)
        self.min_proactive_dt_s = float(min_proactive_dt_s)
        self.replan_count = 0
        self._blocked_pose_recs = []
        self._blocked_target_recs = []
        self._proactive_pose_recs = []
        self._last_proactive_ts = None
        self._last_proactive_xy = None
        self._opened_false_sig = None
        self._done_extra_pts = []

    def has_new_env(self, cur_env: int) -> bool:
        return int(cur_env) > self.plan_env_ver

    def _proactive_debounced(self, pose_xy: tuple, now: float) -> bool:
        if self._last_proactive_xy is None or self._last_proactive_ts is None:
            return False
        moved = math.hypot(
            float(pose_xy[0]) - self._last_proactive_xy[0],
            float(pose_xy[1]) - self._last_proactive_xy[1],
        )
        return moved < self.min_proactive_move_m and (now - self._last_proactive_ts) < self.min_proactive_dt_s

    def can_replan_blocked(self, cur_env: int, pose_xy: tuple, target_xy: tuple) -> bool:
        env_i = int(cur_env)
        if env_i <= self.plan_env_ver:
            return False
        t_rec = _find_nearest(self._blocked_target_recs, target_xy, self.local_radius_m)
        if t_rec is not None and (env_i <= t_rec["last_env"] or t_rec["count"] >= self.max_target_attempts):
            return False
        p_rec = _find_nearest(self._blocked_pose_recs, pose_xy, self.local_radius_m)
        return p_rec is None or p_rec["count"] < self.max_pose_attempts

    def can_replan_proactive(self, cur_env: int, pose_xy: tuple, now: float = None) -> bool:
        env_i = int(cur_env)
        if env_i <= self.plan_env_ver:
            return False
        now_t = time.monotonic() if now is None else float(now)
        if self._proactive_debounced(pose_xy, now_t):
            return False
        p_rec = _find_nearest(self._proactive_pose_recs, pose_xy, self.proactive_radius_m)
        return p_rec is None or (env_i > p_rec["last_env"] and p_rec["count"] < self.max_proactive_pose_attempts)

    def eval_zone_opened(
        self, cur_env: int, pose_xy: tuple, map_pgm: str, live_env_pgm: str, check_fn, now: float = None
    ) -> bool:
        if not self.can_replan_proactive(cur_env, pose_xy, now=now):
            return False
        sig, has_sig = _env_pair_sig(map_pgm, live_env_pgm)
        if has_sig and sig == self._opened_false_sig:
            return False
        opened = _run_opened_check(check_fn)
        if opened is None:
            return False
        if not opened and has_sig:
            self._opened_false_sig = sig
        return opened

    def mark_opened_handled(self, map_pgm: str, live_env_pgm: str):
        """Record current map pair signature so proactive opened-floor replans don't duplicate stripes."""
        sig = (_file_sig(map_pgm), _file_sig(live_env_pgm))
        if sig[0] is not None and sig[1] is not None:
            self._opened_false_sig = sig

    def record_result(
        self, cur_env: int, pose_xy: tuple, target_xy: tuple, *, accepted: bool, blocked: bool, now: float = None, local_only: bool = False
    ):
        env_i = int(cur_env)
        now_t = time.monotonic() if now is None else float(now)
        if blocked:
            _touch_rec(self._blocked_target_recs, target_xy, env_i, self.local_radius_m)
            _touch_rec(self._blocked_pose_recs, pose_xy, env_i, self.local_radius_m)
        else:
            _touch_rec(self._proactive_pose_recs, pose_xy, env_i, self.proactive_radius_m)
            self._last_proactive_ts = now_t
            self._last_proactive_xy = (float(pose_xy[0]), float(pose_xy[1]))
        if accepted:
            if not local_only:
                self.plan_env_ver = env_i
            self.replan_count += 1
            self._opened_false_sig = None

    def filter_new_extra_loops(
        self, floops: list, overlap_radius_m: float = 0.20, overlap_thresh: float = 0.70
    ) -> list:
        """Read-only polyline overlap filter dropping empty, intra-batch duplicate, and done loops."""
        kept = []
        ref_pts = list(self._done_extra_pts)
        for fl in (floops or []):
            pts = _sample_loop_pts(fl)
            if not pts:
                continue
            if ref_pts and _point_overlap_fraction(pts, ref_pts, overlap_radius_m) >= overlap_thresh:
                continue
            kept.append(fl)
            ref_pts.extend(pts)
        return kept

    def mark_extra_loop_done(self, fl: list):
        """Record sampled drive points of a reopened extra loop after it has executed."""
        self._done_extra_pts.extend(_sample_loop_pts(fl))
