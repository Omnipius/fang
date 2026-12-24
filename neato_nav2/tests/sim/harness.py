# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""VirtualSlugoHarness orchestrator, high-level entry point, and CLI runner."""

import argparse
import json
import math
import os
import shutil
import tempfile
import time

import numpy as np

from .config import SimConfig, clamp, ensure_ros_stubs, load_yaml_meta, point_to_seg_dist
from .costmap_sim import Nav2CostmapPlanner
from .esp_sim import VirtualEspController
from .harness_follow import follow_goal
from .harness_helpers import (
    build_sim_driver,
    legacy_path_blocked,
    replan_zone_stripes,
    summarize_mission,
)
from .world_model import VirtualRobotPlant, WorldModel

ensure_ros_stubs()
from coverage_planner import _wrap_angle, plan_coverage  # noqa: E402


class VirtualSlugoHarness:
    """Executes coverage plans using real NeatoDriver localization/path/replan logic in virtual time."""

    def __init__(self, world: WorldModel, cfg: SimConfig):
        ensure_ros_stubs()
        import neato_driver  # imported lazily after stubbing ROS if needed

        self.neato_driver = neato_driver
        self.world = world
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.plant = VirtualRobotPlant(world, cfg, self.rng)
        self.esp = VirtualEspController(self.plant, cfg)
        self.planner = Nav2CostmapPlanner(world)
        self._tmp_dir = tempfile.mkdtemp(prefix="vslugo_env_")
        self.live_env_pgm = os.path.join(self._tmp_dir, "map_live_plan.pgm")
        self.drv = build_sim_driver(neato_driver, world, cfg, self._tmp_dir, self._is_keepout_pt)
        self._init_metrics()

    def _init_metrics(self):
        self.true_path = []
        self.actual_path = []
        self.samples = []
        self.collisions = []
        self.proactive_replans = []
        self.bumper_events = []
        self.loc_fixes = []
        self.pose_errors_m = []
        self._last_col_xy = None
        self._last_col_t = -99.0
        self._next_scan_t = 0.0
        self._last_bump_t = -99.0
        self._last_chamfer_t = -99.0
        self._last_proactive_t = -99.0

    def cleanup(self):
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def _is_keepout_pt(self, x: float, y: float) -> bool:
        c = int(round((x - self.world.ox) / self.world.res))
        r = int(round((self.world.h - 1) - (y - self.world.oy) / self.world.res))
        if not (0 <= r < self.world.h and 0 <= c < self.world.w):
            return True
        return bool(self.world.keepout_occ[r, c])

    def set_start_pose(self, x: float, y: float, th: float):
        self.plant.reset_pose(x, y, th)
        self.drv.odom_x = self.drv.odom_y = self.drv.odom_th = 0.0
        self.drv.tf_map_odom = [float(x), float(y), _wrap_angle(float(th))]
        self.drv.amcl_pose = [float(x), float(y), _wrap_angle(float(th))]
        self.esp.set_tf(x, y, th)
        self.true_path.append([round(x, 3), round(y, 3), 0])
        self.actual_path.append([round(x, 3), round(y, 3), 0])
        self._deliver_scan_and_localize(force=True, save_env=False)

    def _sync_driver_odom(self):
        self.drv.odom_x = self.plant.odom_x
        self.drv.odom_y = self.plant.odom_y
        self.drv.odom_th = self.plant.odom_th
        self.drv.vx = self.plant.vx
        self.drv.vth = self.plant.vth
        mx, my, mth = self.esp.est_pose()
        self.drv.amcl_pose = [mx, my, mth]

    def _apply_chamfer_fix(self, res: dict, cur_x: float, cur_y: float, cur_yaw: float, moving: bool):
        bx, by, byaw = float(res["best_x"]), float(res["best_y"]), float(res["best_yaw"])
        tier = int(res.get("tier", 1))
        if tier == 1 and moving:
            alpha = 0.85 if float(res["best_err"]) < 0.055 else 0.50
            nx = cur_x + alpha * (bx - cur_x)
            ny = cur_y + alpha * (by - cur_y)
            nyaw = _wrap_angle(cur_yaw + alpha * _wrap_angle(byaw - cur_yaw))
        else:
            nx, ny, nyaw = bx, by, byaw
        new_tyaw = _wrap_angle(nyaw - self.plant.odom_th)
        ct, st = math.cos(new_tyaw), math.sin(new_tyaw)
        new_tx = nx - (ct * self.plant.odom_x - st * self.plant.odom_y)
        new_ty = ny - (st * self.plant.odom_x + ct * self.plant.odom_y)
        self.drv.tf_map_odom = [new_tx, new_ty, new_tyaw]
        self.esp.set_tf(new_tx, new_ty, new_tyaw)
        self.drv.amcl_pose = [nx, ny, nyaw]
        if tier >= 2:
            self.drv._last_reseed_ts = self.plant.t_s
        self.loc_fixes.append({
            "t": round(self.plant.t_s, 1),
            "tier": tier,
            "dpos": res["dpos"],
            "dyaw_deg": res["dyaw_deg"],
            "err": res["best_err"],
        })

    def _maybe_save_env_from_chamfer(self, res: dict, ranges: list):
        if self.cfg.save_live_env and res.get("ok") and abs(self.plant.vth) < 0.12:
            uerr = float(res.get("best_err", 9.9) if res.get("accept") else res.get("cur_err", 9.9))
            if uerr < 0.085:
                self.drv._update_live_env_from_scan(self.world.smap, ranges, *self.drv.amcl_pose, force_save=True)

    def _run_chamfer_and_env(self, ranges: list, moving: bool, save_env: bool):
        cur_x, cur_y, cur_yaw = self.drv.amcl_pose
        allow_rec = abs(self.plant.vth) < 0.12 and (self.plant.t_s - self.drv._last_reseed_ts) >= 2.0
        res = self.neato_driver.NeatoDriver._chamfer_track_step(
            self.world.smap, ranges, cur_x, cur_y, cur_yaw,
            allow_wide=allow_rec, allow_full_yaw=allow_rec,
            laser_x=self.cfg.laser_x_offset, laser_y=self.cfg.laser_y_offset, allow_global=False,
        )
        if res.get("ok") and res.get("accept"):
            self._apply_chamfer_fix(res, cur_x, cur_y, cur_yaw, moving)
        if save_env:
            self._maybe_save_env_from_chamfer(res, ranges)

    def _deliver_scan_and_localize(self, force: bool = False, save_env: bool = True):
        moving = abs(self.plant.vx) > 0.02 or abs(self.plant.vth) > 0.02
        period = self.cfg.lidar_moving_period_s if moving else self.cfg.lidar_stationary_period_s
        if not force and self.plant.t_s < self._next_scan_t:
            return False
        self._next_scan_t = self.plant.t_s + period
        ranges, lds_ring = self.world.raycast_lidar(self.plant.true_x, self.plant.true_y, self.plant.true_th, self.rng)
        self.esp.lds_ring, self.esp.lds_ranges, self.esp.has_lds = lds_ring, ranges, True
        self.esp.lds_scan_odom_x, self.esp.lds_scan_odom_y, self.esp.lds_scan_odom_th = (
            self.plant.odom_x, self.plant.odom_y, self.plant.odom_th
        )
        self.drv.last_ranges = ranges
        self.drv._last_scan_ts = time.monotonic()
        self.drv._last_scan_seq += 1
        self._sync_driver_odom()
        if not force and (self.plant.t_s - self._last_chamfer_t) < 0.45:
            return True
        self._last_chamfer_t = self.plant.t_s
        self._run_chamfer_and_env(ranges, moving, save_env)
        bumper_pts = [(mx, my) for _, mx, my in self.drv._bumper_hits + self.drv._confirmed_obstacles]
        ax, ay, ath = self.drv.amcl_pose
        self.planner.update_from_scan(ranges, ax, ay, ath, self.cfg.laser_x_offset, self.cfg.laser_y_offset, bumper_pts)
        return True

    def _check_blocked(self, pts: list, lookahead_m: float) -> tuple:
        if self.cfg.driver_legacy_proactive:
            return legacy_path_blocked(self, pts, lookahead_m=lookahead_m)
        return self.drv._path_blocked_by_scan(pts, lookahead_m=lookahead_m)

    def _build_initial_path(self, ls_xy: tuple, goal_xy: tuple, via_points: list = None) -> list:
        if ls_xy is not None:
            self._sync_driver_odom()
            pts = (
                self.drv._build_stripe_line_path(ls_xy, goal_xy, via_points=via_points)
                if via_points
                else self.drv._build_stripe_line_path(ls_xy, goal_xy)
            )
            if self.cfg.driver_legacy_proactive and pts and legacy_path_blocked(self, pts, lookahead_m=1.65)[0]:
                pts = []
            if pts:
                return pts
        ax, ay = self.drv.amcl_pose[0], self.drv.amcl_pose[1]
        pts = self.planner.compute_path(ax, ay, goal_xy[0], goal_xy[1])
        return pts if pts else [(ax, ay), goal_xy]

    def _record_collision(self, tx: float, ty: float, tth: float, clr: float, phase: str, zid: str):
        far = self._last_col_xy is None or math.hypot(tx - self._last_col_xy[0], ty - self._last_col_xy[1]) > 0.20
        if not far and (self.plant.t_s - self._last_col_t) <= 3.0:
            return
        self.collisions.append({
            "t": round(self.plant.t_s, 1),
            "x": round(tx, 3),
            "y": round(ty, 3),
            "yaw_deg": round(math.degrees(tth), 1),
            "clearance_cm": round(clr * 100.0, 1),
            "phase": phase,
            "zone_id": zid,
        })
        self._last_col_xy = (tx, ty)
        self._last_col_t = self.plant.t_s

    def _step_and_record(self, vt: float, wt: float, phase: str, zid: str, planned_seg: tuple, active_clean: bool) -> int:
        self.esp.wall_sensor_mm = self.world.read_wall_ir(self.plant.true_x, self.plant.true_y, self.plant.true_th, self.rng)
        bmask, clr = self.plant.step_physics(vt, wt)
        if bmask in (1, 8):
            self.esp.on_bumper_mask(bmask, self.plant.t_s)
        self._sync_driver_odom()
        self._deliver_scan_and_localize(force=False, save_env=True)
        tx, ty, tth = self.plant.true_x, self.plant.true_y, self.plant.true_th
        ex, ey, _ = self.drv.amcl_pose
        self.pose_errors_m.append(math.hypot(tx - ex, ty - ey))
        dev = point_to_seg_dist(tx, ty, *planned_seg)
        self.samples.append((tx, ty, dev * 100.0, phase, zid, round(ex, 4), round(ey, 4)))
        if clr < -0.015:
            self._record_collision(tx, ty, tth, clr, phase, zid)
        flag = 1 if active_clean else 0
        if not self.true_path or math.hypot(tx - self.true_path[-1][0], ty - self.true_path[-1][1]) >= 0.05:
            self.true_path.append([round(tx, 3), round(ty, 3), flag])
        if not self.actual_path or math.hypot(ex - self.actual_path[-1][0], ey - self.actual_path[-1][1]) >= 0.05:
            self.actual_path.append([round(ex, 3), round(ey, 3), flag])
        return bmask

    def rotate_to(self, target_yaw: float, phase: str, zid: str, planned_seg: tuple, active_clean: bool = True):
        self._deliver_scan_and_localize(force=True, save_env=True)
        ty = _wrap_angle(float(target_yaw))
        self.plant.vx = 0.0
        for _ in range(160):
            err = _wrap_angle(ty - self.drv.amcl_pose[2])
            if abs(err) < 0.025:
                break
            mag = clamp(0.95 * abs(err), 0.07, 0.36)
            bmask = self._step_and_record(0.0, mag if err >= 0.0 else -mag, phase, zid, planned_seg, active_clean)
            if bmask != 0 and (self.plant.t_s - self._last_bump_t) > 1.2:
                self._last_bump_t = self.plant.t_s
                self.bumper_events.append({"t": round(self.plant.t_s, 1), "mask": bmask, "phase": phase, "zone": zid})
                self.move_linear(-0.070, 0.06, phase, zid, planned_seg, active_clean=active_clean)
        self.plant.vx = self.plant.vth = 0.0
        self._deliver_scan_and_localize(force=True, save_env=True)

    def rotate_rel(self, dyaw: float, phase: str, zid: str, planned_seg: tuple, active_clean: bool = True):
        self.rotate_to(_wrap_angle(self.drv.amcl_pose[2] + float(dyaw)), phase, zid, planned_seg, active_clean=active_clean)

    def move_linear(self, dist_m: float, speed_mps: float, phase: str, zid: str, planned_seg: tuple, stop_on_ir_falloff: bool = False, active_clean: bool = True):
        if abs(dist_m) < 0.015:
            return
        direction = 1.0 if dist_m >= 0.0 else -1.0
        target = abs(float(dist_m))
        sx, sy = self.plant.odom_x, self.plant.odom_y
        self.plant.vth = 0.0
        move_tol = 0.006 if target <= 0.15 else 0.015
        for _ in range(140):
            self.esp.wall_sensor_mm = self.world.read_wall_ir(self.plant.true_x, self.plant.true_y, self.plant.true_th, self.rng)
            if stop_on_ir_falloff and dist_m < 0.0 and self.esp.wall_sensor_mm > (self.cfg.ir_zero_mm + self.cfg.ir_max_gap_mm):
                break
            rem = target - math.hypot(self.plant.odom_x - sx, self.plant.odom_y - sy)
            if rem <= move_tol:
                break
            self._step_and_record(direction * min(float(speed_mps), max(0.030, 0.45 * rem + 0.020)), 0.0, phase, zid, planned_seg, active_clean)
        self.plant.vx = self.plant.vth = 0.0

    def follow_goal(self, goal_xy: tuple, final_yaw: float, has_yaw: bool, profile: str, phase: str, zid: str, planned_seg: tuple, line_start: tuple = None, active_clean: bool = True, via_points: list = None):
        return follow_goal(self, goal_xy, final_yaw, has_yaw, profile, phase, zid, planned_seg, line_start=line_start, active_clean=active_clean, via_points=via_points)

    def transit_to(self, goal_xy: tuple, zid: str):
        ax, ay = self.drv.amcl_pose[0], self.drv.amcl_pose[1]
        if math.hypot(goal_xy[0] - ax, goal_xy[1] - ay) < 0.08:
            return
        self.follow_goal(goal_xy, 0.0, False, "transit", "transit", zid, (ax, ay, goal_xy[0], goal_xy[1]), line_start=None, active_clean=False)

    def _run_edge_ring(self, ring: list, zid: str):
        w0 = ring[0]
        self.transit_to((float(w0["x"]), float(w0["y"])), zid)
        ei = 0
        while ei < len(ring):
            ei = self._run_edge_step(ring, ei, w0, zid)

    def _run_edge_step(self, ring: list, ei: int, w0: dict, zid: str) -> int:
        ewp = ring[ei]
        act = str(ewp.get("action") or "drive")
        ph = str(ewp.get("phase") or "edge")
        wx, wy, wyaw = float(ewp["x"]), float(ewp["y"]), float(ewp["yaw"])
        prev_wp = ring[ei - 1] if ei > 0 else w0
        seg = (float(prev_wp["x"]), float(prev_wp["y"]), wx, wy)
        if act == "rotate":
            self.rotate_to(wyaw, ph, zid, (wx, wy, wx, wy), active_clean=True)
            return ei + 1
        if act == "reverse":
            self.move_linear(-abs(float(ewp.get("dist_m", 0.10))), 0.06, ph, zid, seg, stop_on_ir_falloff=bool(ewp.get("stop_on_ir_falloff", False)), active_clean=True)
            return ei + 1
        target_idx, via_pts = self._merge_reengage_via(ring, ei, ph)
        twp = ring[target_idx]
        twx, twy, twyaw = float(twp["x"]), float(twp["y"]), float(twp["yaw"])
        line_s = self._edge_line_start(ei, prev_wp, twx, twy, twyaw)
        self.follow_goal((twx, twy), twyaw, False, "edge", str(twp.get("phase") or ph), zid, (float(prev_wp["x"]), float(prev_wp["y"]), twx, twy), line_start=line_s, active_clean=True, via_points=via_pts)
        return target_idx + 1

    @staticmethod
    def _is_wp_phase_drive(wp: dict, phase: str) -> bool:
        return wp.get("phase") == phase and wp.get("action", "drive") == "drive"

    def _merge_reengage_via(self, ring: list, ei: int, ph: str) -> tuple:
        if ph != "edge_reengage":
            return ei, None
        j = ei
        while j < len(ring) and self._is_wp_phase_drive(ring[j], "edge_reengage"):
            j += 1
        if j < len(ring) and self._is_wp_phase_drive(ring[j], "edge"):
            return j, [(float(w["x"]), float(w["y"])) for w in ring[ei:j]]
        return (j - 1, [(float(w["x"]), float(w["y"])) for w in ring[ei : j - 1]]) if (j - 1 > ei) else (ei, None)

    def _edge_line_start(self, ei: int, prev_wp: dict, twx: float, twy: float, twyaw: float):
        if ei == 0:
            return None
        if prev_wp.get("action") in ("rotate", "reverse"):
            seg_d = max(0.35, math.hypot(twx - float(prev_wp["x"]), twy - float(prev_wp["y"])))
            return (twx - seg_d * math.cos(twyaw), twy - seg_d * math.sin(twyaw))
        return (float(prev_wp["x"]), float(prev_wp["y"]))

    def _stripe_line_start(self, si: int, prev_act: str, prev_xy: tuple, wx: float, wy: float):
        return None if (si <= 1 or prev_act == "rotate" or math.hypot(wx - prev_xy[0], wy - prev_xy[1]) < 0.25) else prev_xy

    def _run_stripes(self, stripes: list, zid: str):
        if not stripes:
            return
        sw0 = stripes[0]
        self.transit_to((float(sw0["x"]), float(sw0["y"])), zid)
        prev_xy = (float(sw0["x"]), float(sw0["y"]))
        for si, sw in enumerate(stripes[1:], 1):
            if str(sw.get("action") or "drive") == "rotate":
                self.rotate_to(float(sw["yaw"]), str(sw.get("phase") or "stripe_turn"), zid, (*prev_xy, *prev_xy), active_clean=True)
                continue
            wx, wy = float(sw["x"]), float(sw["y"])
            line_s = self._stripe_line_start(si, str(stripes[si - 1].get("action") or "drive"), prev_xy, wx, wy)
            self.follow_goal((wx, wy), float(sw["yaw"]), False, "clean", "stripe", zid, (*prev_xy, wx, wy), line_start=line_s, active_clean=True)
            prev_xy = (wx, wy)

    @staticmethod
    def _zone_edge_loops(zp: dict) -> list:
        loops = [zp["edge_waypoints"]] if zp.get("edge_waypoints") else []
        return loops + [fl for fl in zp.get("furniture_edge_waypoints") or [] if fl]

    def _run_zone_plan(self, zp: dict, zones: list, meta: dict):
        zid = str(zp.get("zone_id") or "")
        for ring in self._zone_edge_loops(zp):
            self._run_edge_ring(ring, zid)
        replan_zone_stripes(self, [z for z in zones if z.get("id") == zid], meta, zp)
        self._run_stripes(zp.get("stripe_waypoints") or [], zid)

    def run_mission(self, zones: list, start_xy: tuple = (0.25, 0.0), start_yaw: float = 0.0) -> dict:
        meta = {"resolution": self.world.res, "origin": [self.world.ox, self.world.oy, 0.0]}
        initial_plan = plan_coverage(zones, meta, map_pgm=self.world.map_pgm, keepout_pgm=self.world.keepout_pgm, start_xy=start_xy)
        self.set_start_pose(start_xy[0], start_xy[1], start_yaw)
        for zp in initial_plan.get("zone_plans") or []:
            self._run_zone_plan(zp, zones, meta)
        return summarize_mission(self, initial_plan)


def simulate_virtual_mission(zones: list, map_pgm: str, meta: dict, keepout_pgm: str = "", cfg: SimConfig = None, start_xy: tuple = (0.25, 0.0), start_yaw: float = 0.0) -> dict:
    """High-level entry point: run full SITL virtual mission and clean up temp overlay files."""
    cfg = cfg or SimConfig()
    world = WorldModel(map_pgm, meta, keepout_pgm=keepout_pgm, cfg=cfg)
    harness = VirtualSlugoHarness(world, cfg)
    try:
        return harness.run_mission(zones, start_xy=start_xy, start_yaw=start_yaw)
    finally:
        harness.cleanup()


def _load_cli_zones(zones_json: str, zones_csv: str) -> list:
    with open(zones_json, "r", encoding="utf-8") as zf:
        z_raw = json.load(zf)
    all_z = z_raw if isinstance(z_raw, list) else (z_raw.get("cleaning_zones") or z_raw.get("zones") or [])
    return [next(z for z in all_z if z.get("id") == wid.strip()) for wid in zones_csv.split(",") if wid.strip()]


def main():
    ap = argparse.ArgumentParser(description="Virtual Slugo SITL Simulator")
    for flag, kw in (("--map", {"required": True}), ("--yaml", {"default": ""}), ("--keepout", {"default": ""}), ("--zones-json", {"required": True}), ("--zones", {"default": "entryway"}), ("--out", {"required": True})):
        ap.add_argument(flag, **kw)
    ap.add_argument("--fw", default="alpha91", choices=["alpha68", "alpha69", "alpha71", "alpha80", "alpha83", "alpha86", "alpha87", "alpha88", "alpha90", "alpha91"])
    for flag in ("--legacy-proactive", "--door-offset", "--tree"):
        ap.add_argument(flag, action="store_true")
    ap.add_argument("--start-x", type=float, default=0.25)
    ap.add_argument("--start-y", type=float, default=0.0)
    args = ap.parse_args()
    cfg = SimConfig(
        firmware_version=args.fw, driver_legacy_proactive=args.legacy_proactive,
        extra_rects=((0.40, -0.35, 1.18, -0.23, "entryway_front_door"),) if args.door_offset else (),
        extra_circles=((0.30, 16.50, 0.22, "christmas_tree_stand"),) if args.tree else (),
    )
    res = simulate_virtual_mission(_load_cli_zones(args.zones_json, args.zones), args.map, load_yaml_meta(args.yaml), keepout_pgm=args.keepout, cfg=cfg, start_xy=(args.start_x, args.start_y), start_yaw=0.0)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f)
    print(json.dumps(res["summary"], indent=2))
    print("proactive_replans:", res["proactive_replans"])
    print("bumper_events:", res["bumper_events"][:10])


if __name__ == "__main__":
    main()
