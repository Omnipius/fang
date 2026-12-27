# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Simplified Nav2 global_costmap + Navfn A* planner for virtual Slugo SITL."""

from collections import deque
import heapq
import math

import numpy as np

from .config import clamp, ensure_ros_stubs
from .world_model import WorldModel

ensure_ros_stubs()
from coverage_planner import _distance_from_obstacles  # noqa: E402

_NBRS_8 = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, 1.4142),
    (-1, 1, 1.4142),
    (1, -1, 1.4142),
    (1, 1, 1.4142),
)


class Nav2CostmapPlanner:
    """Replicates Nav2 global_costmap (inscribed 0.168, inflation 0.24, scale 10.0) + Navfn A*."""

    def __init__(self, world: WorldModel):
        self.world = world
        self.res = world.res
        self.ox = world.ox
        self.oy = world.oy
        self.h = world.h
        self.w = world.w
        self.static_obs = world.occ | world.keepout_occ
        self.dyn_obs = np.zeros_like(self.static_obs, dtype=bool)
        self._cost_cache = None

    def clear_dynamic(self, bumper_hits: list = None, confirmed: list = None):
        self.dyn_obs.fill(False)
        for mx, my in list(bumper_hits or []) + list(confirmed or []):
            self._stamp_world_pt(mx, my)
        self._cost_cache = None

    def _stamp_world_pt(self, wx: float, wy: float):
        c = int(round((wx - self.ox) / self.res))
        r = int(round((self.h - 1) - (wy - self.oy) / self.res))
        if 0 <= r < self.h and 0 <= c < self.w:
            self.dyn_obs[r, c] = True

    def _stamp_scan_rays(self, ranges: list, tx: float, ty: float, rth: float):
        for deg in range(0, 360, 2):
            r = ranges[deg]
            if 0.16 <= r <= 3.80 and math.isfinite(r):
                a = rth + math.radians(deg)
                self._stamp_world_pt(tx + r * math.cos(a), ty + r * math.sin(a))

    def update_from_scan(
        self,
        ranges: list,
        rx: float,
        ry: float,
        rth: float,
        lx_off: float,
        ly_off: float,
        bumper_pts: list = None,
    ):
        self.dyn_obs.fill(False)
        c, s = math.cos(rth), math.sin(rth)
        tx = rx + c * lx_off - s * ly_off
        ty = ry + s * lx_off + c * ly_off
        self._stamp_scan_rays(ranges, tx, ty, rth)
        for mx, my in bumper_pts or []:
            self._stamp_world_pt(mx, my)
        self._cost_cache = None

    def _get_cost_grid(self) -> np.ndarray:
        if self._cost_cache is not None:
            return self._cost_cache
        occ = self.static_obs | self.dyn_obs
        d_m = _distance_from_obstacles(occ, max_dist=8.0) * self.res
        lethal = d_m < 0.155
        cost = np.where(
            lethal,
            np.inf,
            np.where(d_m < 0.20, 1.0 + 18.0 * np.exp(-20.0 * np.maximum(0.0, d_m - 0.155)), 1.0),
        ).astype(np.float32)
        self._cost_cache = cost
        return cost

    def _in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.h and 0 <= c < self.w

    def _snap_step(self, cost: np.ndarray, nr: int, nc: int, vis: set, q: deque):
        if not self._in_bounds(nr, nc) or (nr, nc) in vis:
            return None
        if math.isfinite(cost[nr, nc]):
            return (nr, nc)
        vis.add((nr, nc))
        q.append((nr, nc))
        return None

    def _expand_snap_cell(self, cost: np.ndarray, cr: int, cc: int, vis: set, q: deque):
        for dr, dc, _ in _NBRS_8:
            found = self._snap_step(cost, cr + dr, cc + dc, vis, q)
            if found is not None:
                return found
        return None

    def _snap_free(self, cost: np.ndarray, r0: int, c0: int) -> tuple:
        if math.isfinite(cost[r0, c0]):
            return r0, c0
        vis = {(r0, c0)}
        q = deque([(r0, c0)])
        while q and len(vis) < 120:
            found = self._expand_snap_cell(cost, *q.popleft(), vis, q)
            if found is not None:
                return found
        return r0, c0

    def _pop_open(self, pq: list, closed: set):
        while pq:
            _, cur_g, cr, cc = heapq.heappop(pq)
            if (cr, cc) not in closed:
                return cur_g, cr, cc
        return None

    def _astar(self, cost: np.ndarray, start: tuple, goal: tuple) -> dict:
        sr, sc = start
        g_score, came, closed = {start: 0.0}, {}, set()
        pq = [(math.hypot(goal[0] - sr, goal[1] - sc), 0.0, sr, sc)]
        while (item := self._pop_open(pq, closed)) is not None:
            cur_g, cr, cc = item
            closed.add((cr, cc))
            if (cr, cc) == goal:
                return came
            if len(closed) > 30000:
                return None
            self._expand_neighbors(cost, (cr, cc), cur_g, goal, closed, g_score, came, pq)
        return None

    def _try_relax_neighbor(self, cost, node, nr, nc, step_d, cur_g, goal, closed, g_score, came, pq):
        if not self._in_bounds(nr, nc) or (nr, nc) in closed:
            return
        cval = float(cost[nr, nc])
        if not math.isfinite(cval):
            return
        ng = cur_g + step_d * cval
        if ng < g_score.get((nr, nc), 1e12):
            g_score[(nr, nc)] = ng
            came[(nr, nc)] = node
            heapq.heappush(pq, (ng + math.hypot(goal[0] - nr, goal[1] - nc), ng, nr, nc))

    def _expand_neighbors(self, cost, node, cur_g, goal, closed, g_score, came, pq):
        cr, cc = node
        for dr, dc, step_d in _NBRS_8:
            self._try_relax_neighbor(cost, node, cr + dr, cc + dc, step_d, cur_g, goal, closed, g_score, came, pq)

    def _smooth_pt(self, sm: list, k: int, cost: np.ndarray, inv_res: float) -> tuple:
        nx = 0.25 * sm[k - 1][0] + 0.50 * sm[k][0] + 0.25 * sm[k + 1][0]
        ny = 0.25 * sm[k - 1][1] + 0.50 * sm[k][1] + 0.25 * sm[k + 1][1]
        nc = clamp(int(round((nx - self.ox) * inv_res)), 0, self.w - 1)
        nr = clamp(int(round((self.h - 1) - (ny - self.oy) * inv_res)), 0, self.h - 1)
        return (nx, ny) if math.isfinite(cost[nr, nc]) else sm[k]

    def _smooth_pass(self, sm: list, cost: np.ndarray, inv_res: float) -> list:
        nxt = [sm[0]]
        for k in range(1, len(sm) - 1):
            nxt.append(self._smooth_pt(sm, k, cost, inv_res))
        nxt.append(sm[-1])
        return nxt

    @staticmethod
    def _downsample_pts(sm: list) -> list:
        out = [sm[0]]
        for px, py in sm[1:-1]:
            if math.hypot(px - out[-1][0], py - out[-1][1]) >= 0.085:
                out.append((px, py))
        if math.hypot(sm[-1][0] - out[-1][0], sm[-1][1] - out[-1][1]) > 0.02:
            out.append(sm[-1])
        return out

    def _smooth_and_downsample(self, raw: list, cost: np.ndarray) -> list:
        inv_res = 1.0 / self.res
        sm = list(raw)
        for _ in range(3):
            sm = self._smooth_pass(sm, cost, inv_res)
        return self._downsample_pts(sm)

    def compute_path(self, sx: float, sy: float, gx: float, gy: float) -> list:
        cost = self._get_cost_grid()
        inv_res = 1.0 / self.res
        sc = clamp(int(round((sx - self.ox) * inv_res)), 0, self.w - 1)
        sr = clamp(int(round((self.h - 1) - (sy - self.oy) * inv_res)), 0, self.h - 1)
        gc = clamp(int(round((gx - self.ox) * inv_res)), 0, self.w - 1)
        gr = clamp(int(round((self.h - 1) - (gy - self.oy) * inv_res)), 0, self.h - 1)
        sr, sc = self._snap_free(cost, sr, sc)
        gr, gc = self._snap_free(cost, gr, gc)
        if (sr, sc) == (gr, gc):
            return [(sx, sy), (gx, gy)]
        came = self._astar(cost, (sr, sc), (gr, gc))
        if came is None:
            return []
        raw = []
        cur = (gr, gc)
        while cur != (sr, sc):
            raw.append((self.ox + cur[1] * self.res, self.oy + (self.h - 1 - cur[0]) * self.res))
            cur = came[cur]
        raw.append((sx, sy))
        raw.reverse()
        raw[-1] = (gx, gy)
        return self._smooth_and_downsample(raw, cost)
