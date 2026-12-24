# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Collision-checked stripe and edge-wall rejoin polyline generator."""

import math
import time

import numpy as np


class StripeRejoinMixin:
    def _stripe_rejoin_hits(self) -> tuple:
        now = time.monotonic()
        with self._bumper_lock:
            bhits = [(mx, my) for ts, mx, my in self._bumper_hits if (now - ts) <= 180.0]
            chits = [(mx, my) for ts, mx, my in getattr(self, "_confirmed_obstacles", []) if (now - ts) <= 900.0]
        return bhits, chits

    def _hits_live_added_mask(self, row: int, col: int, h: int, w: int, res: float, live_obs_clearance_m: float) -> bool:
        if live_obs_clearance_m <= 0.0:
            return False
        added_mask = getattr(self, "_env_added_mask", None)
        if added_mask is None or added_mask.shape != (h, w) or not np.any(added_mask):
            return False
        rad = max(1, int(round(float(live_obs_clearance_m) / max(1e-6, res))))
        return self._mask_has_within_radius(added_mask, row, col, h, w, rad)

    @staticmethod
    def _rejoin_hit_blocked(wx: float, wy: float, bhits: list, chits: list, hold_offset_m: float) -> bool:
        if hold_offset_m <= 0.0 and any(math.hypot(wx - hx, wy - hy) < 0.22 for hx, hy in bhits):
            return True
        return any(math.hypot(wx - cx_o, wy - cy_o) < 0.20 for cx_o, cy_o in chits)

    def _rejoin_point_clear(self, wx: float, wy: float, smap: dict, seg_min_wall_d: float, bhits: list, chits: list, hold_offset_m: float, live_obs_clearance_m: float) -> bool:
        dmap, free, res, h, w = smap["dist_map"], smap["free"], smap["res"], smap["h"], smap["w"]
        col, row = int(round((wx - smap["ox"]) / res)), int(round((h - 1) - (wy - smap["oy"]) / res))
        if not (0 <= row < h and 0 <= col < w and free[row, col] and float(dmap[row, col]) >= seg_min_wall_d and not self._is_world_keepout(wx, wy)):
            return False
        if self._rejoin_hit_blocked(wx, wy, bhits, chits, hold_offset_m):
            return False
        return not self._hits_live_added_mask(row, col, h, w, res, live_obs_clearance_m)

    def _rejoin_segments_clear(self, cand_pts: list, ctx: dict) -> bool:
        min_wall_d = ctx["min_wall_d"]
        seg_min_wall_d = float(min_wall_d) if min_wall_d is not None else (0.135 if self.motion_profile == "edge" else 0.18)
        for (ax, ay), (bx, by) in zip(cand_pts[:-1], cand_pts[1:]):
            n = max(2, int(math.ceil(math.hypot(bx - ax, by - ay) / 0.05)))
            for k in range(1, n + 1):
                t = k / float(n)
                if not self._rejoin_point_clear(ax + t * (bx - ax), ay + t * (by - ay), ctx["smap"], seg_min_wall_d, ctx["bhits"], ctx["chits"], ctx["hold_offset_m"], ctx["live_obs_clearance_m"]):
                    return False
        return True

    def _rejoin_lookahead_m(self, hold_offset_m: float) -> float:
        return 1.5 if hold_offset_m > 0.0 else (1.40 if self.motion_profile == "edge" else 2.0)

    def _validate_and_densify_rejoin(self, cand_pts: list, ctx: dict, step_m: float = 0.15) -> list:
        if len(cand_pts) < 2 or not self._rejoin_segments_clear(cand_pts, ctx):
            return []
        dense_pts = self._densify_path(cand_pts, max_step=step_m, max_pts=90)
        if len(dense_pts) >= 3 and math.hypot(dense_pts[0][0] - ctx["rx"], dense_pts[0][1] - ctx["ry"]) < 0.08:
            dense_pts = dense_pts[1:]
        return [] if (dense_pts and self._path_blocked_by_scan(dense_pts, lookahead_m=self._rejoin_lookahead_m(ctx["hold_offset_m"]))[0]) else dense_pts

    @staticmethod
    def _filter_via_points(via_points: list, rx: float, ry: float, gx: float, gy: float, ux: float, uy: float) -> list:
        filtered, prev_s = [], 0.0
        for vp in via_points:
            try:
                vx_p, vy_p = float(vp[0]), float(vp[1])
            except Exception:
                continue
            along = (vx_p - rx) * ux + (vy_p - ry) * uy
            if along <= max(0.02, prev_s + 0.01):
                continue
            if math.hypot(vx_p - rx, vy_p - ry) < 0.035 or math.hypot(gx - vx_p, gy - vy_p) < 0.035:
                continue
            filtered.append((vx_p, vy_p))
            prev_s = along
        return filtered

    @staticmethod
    def _tangent_arc_pts(sx: float, sy: float, ux: float, uy: float, nx: float, ny: float, rejoin_s: float, re_dx: float, lat: float, n_pts: int) -> list:
        """C1 cosine-ease S-curve tangent to the wall direction at both start and rejoin endpoints."""
        s0 = rejoin_s - re_dx
        pts = []
        steps = max(2, int(n_pts))
        for k in range(1, steps + 1):
            u = k / float(steps)
            s_k = s0 + u * re_dx
            d_k = lat * 0.5 * (1.0 + math.cos(math.pi * u))
            pts.append((sx + s_k * ux + d_k * nx, sy + s_k * uy + d_k * ny))
        return pts

    @staticmethod
    def _target_hold_lat(cur_lat: float, lateral_shift_m: float) -> float:
        if lateral_shift_m > 0.0:
            return cur_lat if cur_lat >= 0.12 else min(0.12, cur_lat + float(lateral_shift_m))
        if lateral_shift_m < 0.0:
            return cur_lat if cur_lat <= -0.12 else max(-0.12, cur_lat + float(lateral_shift_m))
        return cur_lat

    def _build_hold_offset_cand(self, ctx: dict, hold_offset_m: float, lateral_shift_m: float):
        sx, sy, ux, uy = ctx["sx"], ctx["sy"], ctx["ux"], ctx["uy"]
        rx, ry, gx, gy = ctx["rx"], ctx["ry"], ctx["gx"], ctx["gy"]
        proj_s, seg_len, nx, ny = ctx["proj_s"], ctx["seg_len"], -uy, ux
        hold_s = min(seg_len - proj_s, float(hold_offset_m))
        hold_lat = self._target_hold_lat((rx - ctx["px"]) * nx + (ry - ctx["py"]) * ny, lateral_shift_m)
        hx, hy = sx + (proj_s + hold_s) * ux + hold_lat * nx, sy + (proj_s + hold_s) * uy + hold_lat * ny
        if self.motion_profile == "edge" and abs(hold_lat) >= 0.04:
            rejoin_s = proj_s + hold_s + max(0.28, min(0.55, 2.4 * abs(hold_lat)))
            if (seg_len - rejoin_s) > 0.10:
                arc = self._tangent_arc_pts(sx, sy, ux, uy, nx, ny, rejoin_s, rejoin_s - (proj_s + hold_s), hold_lat, 3)
                dense = self._validate_and_densify_rejoin([(rx, ry), (hx, hy)] + arc + [(gx, gy)], ctx, step_m=0.15)
                if dense:
                    return dense, True
        cand = [(rx, ry), (hx, hy)]
        if (seg_len - (proj_s + hold_s)) > 0.05 and math.hypot(gx - hx, gy - hy) > 0.05:
            cand.append((gx, gy))
        return cand, False

    @staticmethod
    def _smap_rc(smap: dict, wx: float, wy: float) -> tuple:
        res = smap["res"]
        return int(round((smap["h"] - 1) - (wy - smap["oy"]) / res)), int(round((wx - smap["ox"]) / res))

    @staticmethod
    def _in_bounds_free(free: np.ndarray, r: int, c: int, h: int, w: int) -> bool:
        return 0 <= r < h and 0 <= c < w and bool(free[r, c])

    @classmethod
    def _goal_wall_dist(cls, dmap, smap: dict, gx: float, gy: float, h: int, w: int) -> float:
        gr, gc = cls._smap_rc(smap, gx, gy)
        return float(dmap[gr, gc]) if (0 <= gr < h and 0 <= gc < w) else 0.18

    @classmethod
    def _edge_end_offset_pt(cls, ctx: dict, d0: float):
        if d0 < -0.05:
            return None
        smap = ctx["smap"]
        dmap, free, h, w = smap["dist_map"], smap["free"], smap["h"], smap["w"]
        end_x, end_y = ctx["gx"] + (ctx["rx"] - ctx["px"]), ctx["gy"] + (ctx["ry"] - ctx["py"])
        er, ec = cls._smap_rc(smap, end_x, end_y)
        if not cls._in_bounds_free(free, er, ec, h, w):
            return None
        g_dist = cls._goal_wall_dist(dmap, smap, ctx["gx"], ctx["gy"], h, w)
        return None if float(dmap[er, ec]) < (g_dist - 0.02) else (end_x, end_y)

    def _edge_rejoin_arc_pts(self, ctx: dict, d0: float, rem_s: float):
        if ctx["cte"] < 0.04:
            return []
        if d0 < -0.12 or (d0 >= 0.04 and rem_s < 1.10 * ctx["cte"]):
            return None
        rejoin_s = min(ctx["seg_len"], ctx["proj_s"] + max(0.24, min(0.38, 3.6 * ctx["cte"])))
        if (ctx["seg_len"] - rejoin_s) <= 0.05 and ctx["cte"] < 0.12:
            return []
        return self._tangent_arc_pts(ctx["sx"], ctx["sy"], ctx["ux"], ctx["uy"], -ctx["uy"], ctx["ux"], rejoin_s, rejoin_s - ctx["proj_s"], d0, 4)

    def _build_edge_rejoin_cand(self, ctx: dict):
        rem_s = ctx["seg_len"] - ctx["proj_s"]
        d0 = (ctx["rx"] - ctx["px"]) * (-ctx["uy"]) + (ctx["ry"] - ctx["py"]) * ctx["ux"]
        if ctx["cte"] >= 0.05 and rem_s <= 0.20:
            end_pt = self._edge_end_offset_pt(ctx, d0)
            return [(ctx["rx"], ctx["ry"]), end_pt] if end_pt is not None else []
        arc = self._edge_rejoin_arc_pts(ctx, d0, rem_s)
        return [] if arc is None else ([(ctx["rx"], ctx["ry"])] + arc + [(ctx["gx"], ctx["gy"])])

    def _rejoin_geom(self, line_start: tuple, goal_xy: tuple):
        sx, sy, gx, gy = float(line_start[0]), float(line_start[1]), float(goal_xy[0]), float(goal_xy[1])
        seg_len = math.hypot(gx - sx, gy - sy)
        if seg_len < (0.12 if self.motion_profile == "edge" else 0.22):
            return None
        ux, uy = (gx - sx) / seg_len, (gy - sy) / seg_len
        rx, ry = float(self.amcl_pose[0]), float(self.amcl_pose[1])
        proj_s = max(0.0, min(seg_len, (rx - sx) * ux + (ry - sy) * uy))
        px, py = sx + proj_s * ux, sy + proj_s * uy
        cte = math.hypot(rx - px, ry - py)
        if cte > 0.75 or (seg_len - proj_s) < (0.08 if self.motion_profile == "edge" else 0.15):
            return None
        return {"sx": sx, "sy": sy, "gx": gx, "gy": gy, "ux": ux, "uy": uy, "rx": rx, "ry": ry, "px": px, "py": py, "proj_s": proj_s, "seg_len": seg_len, "cte": cte}

    def _build_rejoin_ctx(self, line_start: tuple, goal_xy: tuple, min_wall_d, hold_offset_m: float, live_obs_clearance_m: float):
        if self.motion_profile not in ("clean", "edge") or not line_start:
            return None
        geom = self._rejoin_geom(line_start, goal_xy)
        smap = self._get_live_plan_map(self._load_static_map()) if geom is not None else None
        if smap is None:
            return None
        bhits, chits = self._stripe_rejoin_hits()
        return {"smap": smap, "bhits": bhits, "chits": chits, "min_wall_d": min_wall_d, "hold_offset_m": hold_offset_m, "live_obs_clearance_m": live_obs_clearance_m, **geom}

    def _try_via_rejoin(self, ctx: dict, via_points: list):
        vias = self._filter_via_points(via_points, ctx["rx"], ctx["ry"], ctx["gx"], ctx["gy"], ctx["ux"], ctx["uy"])
        return self._validate_and_densify_rejoin([(ctx["rx"], ctx["ry"])] + vias + [(ctx["gx"], ctx["gy"])], ctx, step_m=0.08) if vias else []

    def _build_clean_rejoin_cand(self, ctx: dict) -> list:
        rejoin_s = min(ctx["seg_len"], ctx["proj_s"] + max(0.25, min(0.45, 1.5 * ctx["cte"])))
        mid = [(ctx["sx"] + rejoin_s * ctx["ux"], ctx["sy"] + rejoin_s * ctx["uy"])] if (ctx["cte"] >= 0.04 and (ctx["seg_len"] - rejoin_s) > 0.05) else []
        return [(ctx["rx"], ctx["ry"])] + mid + [(ctx["gx"], ctx["gy"])]

    def _finalize_stripe_line(self, ctx: dict, hold_offset_m: float, lateral_shift_m: float) -> list:
        if hold_offset_m > 0.0:
            cand, already_dense = self._build_hold_offset_cand(ctx, hold_offset_m, lateral_shift_m)
            return cand if already_dense else self._validate_and_densify_rejoin(cand, ctx, step_m=0.15)
        cand = self._build_edge_rejoin_cand(ctx) if self.motion_profile == "edge" else self._build_clean_rejoin_cand(ctx)
        return self._validate_and_densify_rejoin(cand, ctx, step_m=0.15)

    def _build_stripe_line_path(
        self, line_start: tuple, goal_xy: tuple, hold_offset_m: float = 0.0, lateral_shift_m: float = 0.0,
        via_points: list = None, min_wall_d: float = None, live_obs_clearance_m: float = 0.0,
    ) -> list:
        """Build collision-checked rejoin polyline back onto intended stripe line (line_start -> goal_xy)."""
        ctx = self._build_rejoin_ctx(line_start, goal_xy, min_wall_d, hold_offset_m, live_obs_clearance_m)
        if ctx is None:
            return []
        if via_points and hold_offset_m <= 0.0 and (via_dense := self._try_via_rejoin(ctx, via_points)):
            return via_dense
        return self._finalize_stripe_line(ctx, hold_offset_m, lateral_shift_m)
