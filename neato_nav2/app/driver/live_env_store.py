# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Static map loading, distance transform, live plan map cache, and Nav2 map sync."""

from collections import deque
from contextlib import nullcontext
import json
import math
import os
import threading
import time

from nav2_msgs.srv import ClearEntireCostmap, LoadMap
import numpy as np
from PIL import Image

from driver.furniture_pose_fit import clear_leg_patch
from furniture_map import apply_locked_islands_to_lidar_smap, extract_furniture_islands, locked_shift_sig, mask_clearable_by_lidar_layer, reconcile_furniture_map
from grid_ops import area_cells_for_m2, cells_for_m, distance_transform_m
from map_layers import load_sensor_features

_LIDAR_LOCKS_INIT_MU = threading.Lock()


class LiveEnvStoreMixin:
    def _load_pgm_map_pair(self, yaml_p: str, pgm_p: str):
        res, ox, oy = 0.05, 0.0, 0.0
        with open(yaml_p, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("resolution:"):
                    res = float(ln.split(":", 1)[1])
                elif ln.startswith("origin:"):
                    ox, oy = (float(v) for v in json.loads(ln.split(":", 1)[1])[:2])
        with Image.open(pgm_p) as im:
            arr = np.array(im.convert("L"))
        occ = arr < 100
        return {"arr": arr, "pgm_path": pgm_p, "occ": occ, "free": arr >= 230,
                "dist_map": self._compute_dist_map(occ, res), "res": res, "ox": ox, "oy": oy, "h": arr.shape[0], "w": arr.shape[1]}

    def _get_lidar_locks_mu(self):
        mu = getattr(self, "_lidar_locks_mu", None)
        if mu is not None:
            return mu
        with _LIDAR_LOCKS_INIT_MU:
            if getattr(self, "_lidar_locks_mu", None) is None:
                self._lidar_locks_mu = threading.Lock()
            return self._lidar_locks_mu

    def _apply_lidar_locks(self, smap: dict, mtime: float):
        mu = self._get_lidar_locks_mu()
        with mu:
            locked = dict(getattr(self, "_env_locked_islands", None) or {})
            lsig = locked_shift_sig(locked)
            if not lsig:
                return smap
            ck = (mtime, smap["occ"].shape, lsig)
            cached = getattr(self, "_lidar_locked_cache", (None, None))
            if cached[0] == ck and cached[1] is not None:
                return cached[1]
            protect = getattr(self, "_env_occ_structural", None)
        out, _ = apply_locked_islands_to_lidar_smap(smap, locked, self._compute_dist_map, protect_mask=protect)
        with mu:
            if locked_shift_sig(getattr(self, "_env_locked_islands", None)) == lsig:
                self._lidar_locked_cache = (ck, out)
        return out

    @staticmethod
    def _safe_mtime(path: str) -> float:
        try:
            return os.path.getmtime(path)
        except OSError:
            return 0.0

    def _load_lidar_map(self):
        """Load pure LIDAR map layer (/data/maps/map_lidar.pgm) for AMCL/Chamfer localization."""
        yaml_p, pgm_p = "/data/maps/map_lidar.yaml", "/data/maps/map_lidar.pgm"
        if not (os.path.exists(yaml_p) and os.path.exists(pgm_p)):
            return self._load_static_map()
        mtime = self._safe_mtime(pgm_p)
        if getattr(self, "_lidar_map_cache", None) is not None and getattr(self, "_lidar_map_mtime", None) == mtime:
            return self._apply_lidar_locks(self._lidar_map_cache, mtime)
        try:
            smap = self._load_pgm_map_pair(yaml_p, pgm_p)
            smap["passthrough_features"] = [f for f in load_sensor_features(os.path.join(os.path.dirname(pgm_p), "sensor_features.json")) if f.get("kind") == "lidar_passthrough" and int(f.get("hits", 0)) >= 2]
            self._lidar_map_cache, self._lidar_map_mtime = smap, mtime
            return self._apply_lidar_locks(smap, mtime)
        except Exception as exc:
            self.get_logger().warning(f"LIDAR map load failed: {exc}")
            return self._load_static_map()

    def _load_static_map(self):
        """Lazily load and cache static house map arrays from /data/maps for planning and live_env."""
        yaml_p, pgm_p = "/data/maps/map.yaml", "/data/maps/map.pgm"
        if not (os.path.exists(yaml_p) and os.path.exists(pgm_p)):
            return self._static_map_cache
        mtime = self._safe_mtime(pgm_p)
        if self._static_map_cache is not None and getattr(self, "_static_map_mtime", None) == mtime:
            return self._static_map_cache
        try:
            self._static_map_cache, self._static_map_mtime = self._load_pgm_map_pair(yaml_p, pgm_p), mtime
            return self._static_map_cache
        except Exception as exc:
            self.get_logger().warning(f"Static map load failed: {exc}")
            return None

    @staticmethod
    def _compute_dist_map(occ: np.ndarray, res: float, d_cap: float = 1.5) -> np.ndarray:
        """Compute Euclidean distance transform (capped at d_cap m) from occupied cells."""
        return distance_transform_m(occ, res, d_cap=d_cap)

    def _env_paths(self) -> tuple:
        map_pgm = getattr(self, "map_pgm_path", None)
        base_dir = os.path.dirname(map_pgm) if map_pgm else "/data/maps"
        return (os.path.join(base_dir, "live_env_delta.npy"), os.path.join(base_dir, "map_live_plan.pgm"))

    def _env_yaml_path(self) -> str:
        _, pgm_p = self._env_paths()
        return os.path.join(os.path.dirname(pgm_p), "map_live_plan.yaml")

    @staticmethod
    def _bfs_5x5_component(mask: np.ndarray, vis: np.ndarray, r0: int, c0: int, h: int, w: int, rad: int = 2) -> list:
        comp, q = [], deque([(r0, c0)])
        vis[r0, c0] = True
        while q:
            cr, cc = q.popleft()
            comp.append((cr, cc))
            for nr in range(max(0, cr - rad), min(h, cr + rad + 1)):
                for nc in range(max(0, cc - rad), min(w, cc + rad + 1)):
                    if mask[nr, nc] and not vis[nr, nc]:
                        vis[nr, nc] = True
                        q.append((nr, nc))
        return comp

    @classmethod
    def _filter_live_added_clusters(cls, added_mask: np.ndarray, min_cells: int = 6, rad: int = 2) -> np.ndarray:
        """Drop isolated <min_cells speckles using neighborhood BFS, matching coverage_planner."""
        if added_mask is None or not np.any(added_mask):
            return added_mask if added_mask is not None else np.zeros((0, 0), dtype=bool)
        h, w = added_mask.shape
        out, vis = np.zeros((h, w), dtype=bool), np.zeros((h, w), dtype=bool)
        ay_list, ax_list = np.nonzero(added_mask)
        for r0, c0 in zip(ay_list.tolist(), ax_list.tolist()):
            if vis[r0, c0]:
                continue
            comp = cls._bfs_5x5_component(added_mask, vis, r0, c0, h, w, rad=rad)
            if len(comp) >= min_cells:
                for rr, cc in comp:
                    out[rr, cc] = True
        return out

    def _close_confirmed_mask(self, free: np.ndarray, h: int, w: int) -> np.ndarray:
        chc = getattr(self, "_env_close_hit_counts", None)
        lo = getattr(self, "_env_log_odds", None)
        if chc is None or lo is None or chc.shape != (h, w) or lo.shape != (h, w):
            return np.zeros((h, w), dtype=bool)
        return (chc >= 2) & (lo >= 1.5) & free

    def _build_live_from_mem(self, smap: dict, added_m: np.ndarray, cleared_m: np.ndarray, h: int, w: int):
        res = float(smap.get("res", 0.05))
        min_c, rad = area_cells_for_m2(0.015, res, min_cells=6), cells_for_m(0.10, res, min_cells=2)
        shifted_occ = getattr(self, "_env_shifted_occ", None)
        pinned = getattr(self, "_env_bumper_pinned", None)
        pin_m = pinned if (pinned is not None and pinned.shape == (h, w)) else np.zeros((h, w), dtype=bool)
        keep_m = pin_m | self._close_confirmed_mask(smap["free"], h, w)
        if shifted_occ is not None and shifted_occ.shape == (h, w):
            non_shifted = added_m & smap["free"] & (~shifted_occ) & (~keep_m)
            added_solid = (
                self._filter_live_added_clusters(non_shifted, min_cells=min_c, rad=rad)
                | (added_m & shifted_occ) | (added_m & (~smap["free"])) | (keep_m & smap["free"])
            )
        else:
            added_solid = self._filter_live_added_clusters(added_m & smap["free"] & (~keep_m), min_cells=min_c, rad=rad) | (added_m & (~smap["free"])) | (keep_m & smap["free"])
        if not (np.any(added_solid) or np.any(cleared_m)):
            return None
        rec_arr = getattr(self, "_env_reconciled_arr", None)
        if rec_arr is not None and rec_arr.shape == (h, w):
            arr_live = np.array(rec_arr, dtype=np.uint8, copy=True)
            arr_live[keep_m & smap["free"]] = 0
            arr_live[cleared_m & (~keep_m)] = 255
            occ_live = (arr_live < 100)
            free_live = (arr_live >= 230)
            return occ_live, free_live, arr_live
        base_arr = smap.get("arr", np.where(smap["occ"], 0, np.where(smap["free"], 254, 205)))
        arr_live = np.array(base_arr, dtype=np.uint8, copy=True)
        arr_live[added_solid] = 0
        arr_live[cleared_m & (~keep_m)] = 255
        return (smap["occ"] | added_solid) & (~(cleared_m & (~keep_m))), (smap["free"] & (~added_solid)) | (cleared_m & (~keep_m)), arr_live

    def _build_live_from_disk(self, smap: dict, pgm_p: str, h: int, w: int):
        try:
            with open(pgm_p, "rb") as lfp:
                with Image.open(lfp) as lim:
                    arr_live = np.array(lim.convert("L"))
            if arr_live.shape != (h, w):
                return None
            base_arr = smap.get("arr")
            added_raw = smap["free"] & (arr_live < 100)
            added_unk = (~smap["free"]) & (~smap["occ"]) & (arr_live < 100)
            # map_live_plan.pgm is already cluster/close-range validated upstream; preserve thin legs.
            added_solid = added_raw | added_unk
            cleared_d = ((base_arr < 230) if (base_arr is not None and base_arr.shape == (h, w)) else (~smap["free"])) & (arr_live >= 230)
            if not (np.any(added_solid) or np.any(cleared_d)):
                return None
            src_arr = base_arr if base_arr is not None else np.where(smap["occ"], 0, np.where(smap["free"], 254, 205))
            out_arr = np.array(src_arr, dtype=np.uint8, copy=True)
            out_arr[added_solid], out_arr[cleared_d] = 0, 254
            return (smap["occ"] | added_solid) & (~cleared_d), (smap["free"] & (~added_solid)) | cleared_d, out_arr
        except Exception:
            return None

    def _has_mem_env_masks(self, h: int, w: int):
        a, c = getattr(self, "_env_added_mask", None), getattr(self, "_env_cleared_mask", None)
        return (a is not None and c is not None and a.shape == (h, w) and c.shape == (h, w)), a, c

    def _live_plan_cache_hit(self, ver: int, h: int, w: int, pgm_p: str, has_mem: bool, has_disk: bool):
        key = (ver, h, w, os.path.getmtime(pgm_p) if (not has_mem and has_disk) else 0.0)
        cached = getattr(self, "_live_plan_map_cache", None)
        return key, (cached if (cached is not None and getattr(self, "_live_plan_map_ver", None) == key) else None)

    def _has_live_delta(self, has_mem: bool, added_m, cleared_m, has_disk: bool) -> bool:
        return bool(np.any(added_m) or np.any(cleared_m)) if has_mem else has_disk

    def _get_live_plan_map(self, smap: dict):
        """Return planning map dict incorporating live furniture additions & clearings."""
        if smap is None:
            return None
        h, w, (_, pgm_p) = int(smap["h"]), int(smap["w"]), self._env_paths()
        has_mem, added_m, cleared_m = self._has_mem_env_masks(h, w)
        has_disk = bool(pgm_p and os.path.exists(pgm_p))
        if not self._has_live_delta(has_mem, added_m, cleared_m, has_disk):
            return smap
        cache_key, hit = self._live_plan_cache_hit(int(getattr(self, "_live_env_version", 0)), h, w, pgm_p, has_mem, has_disk)
        if hit is not None:
            return hit
        built = self._build_live_from_mem(smap, added_m, cleared_m, h, w) if has_mem else self._build_live_from_disk(smap, pgm_p, h, w)
        if built is None:
            return smap
        res = float(smap["res"])
        live_smap = {"arr": built[2], "pgm_path": pgm_p if has_disk else smap.get("pgm_path", "/data/maps/map.pgm"), "occ": built[0], "free": built[1], "dist_map": self._compute_dist_map(built[0], res), "res": res, "ox": float(smap["ox"]), "oy": float(smap["oy"]), "h": h, "w": w}
        self._live_plan_map_cache, self._live_plan_map_ver = live_smap, cache_key
        return live_smap

    def _sync_nav2_live_map_async(self, yaml_path: str, force: bool = False):
        """Non-blocking LoadMap call on /map_server/load_map + clear global costmap."""
        cli_load = getattr(self, "cli_load_map", None)
        if cli_load is None or not yaml_path or not os.path.exists(yaml_path):
            return
        ver = int(getattr(self, "_live_env_version", 0))
        if (not force) and ver == int(getattr(self, "_nav2_live_map_ver", -1)):
            return
        if getattr(self, "_nav2_live_map_syncing", False):
            self._pending_nav2_map_sync = (yaml_path, ver)
            return
        self._nav2_live_map_syncing = True
        threading.Thread(target=self._nav2_live_map_worker, args=(cli_load, yaml_path, ver), daemon=True, name="nav2_live_map_sync").start()

    def _nav2_live_map_worker(self, cli_load, yaml_path: str, ver: int):
        cur_yaml, cur_ver = yaml_path, ver
        try:
            while cur_yaml:
                self._load_nav2_map_once(cli_load, cur_yaml, cur_ver)
                pending = getattr(self, "_pending_nav2_map_sync", None)
                self._pending_nav2_map_sync = None
                if pending and os.path.exists(pending[0]):
                    cur_yaml, cur_ver = pending
                else:
                    break
        finally:
            self._nav2_live_map_syncing = False

    def _after_nav2_map_loaded(self, yaml_path: str, ver: int):
        self._nav2_live_map_ver = ver
        cli_clr = getattr(self, "cli_clear_global", None)
        if cli_clr is not None and cli_clr.service_is_ready():
            cli_clr.call_async(ClearEntireCostmap.Request())
            if hasattr(self, "_publish_bumper_cloud") and getattr(self, "pub_bumper_cloud", None) is not None:
                self._publish_bumper_cloud()
        self.get_logger().info(f"[LIVE_ENV] Nav2 map_server synced -> {yaml_path} (v{ver})")

    def _load_nav2_map_once(self, cli_load, yaml_path: str, ver: int):
        try:
            if not cli_load.wait_for_service(timeout_sec=1.5):
                return
            req = LoadMap.Request()
            req.map_url = str(yaml_path)
            fut, ev = cli_load.call_async(req), threading.Event()
            fut.add_done_callback(lambda _: ev.set())
            if ev.wait(timeout=5.0) and fut.result() is not None and int(fut.result().result) == 0:
                self._after_nav2_map_loaded(yaml_path, ver)
        except Exception as exc:
            self.get_logger().warning(f"Nav2 live map sync failed: {exc}")

    @staticmethod
    def _dilate_8(mask: np.ndarray, steps: int = 2) -> np.ndarray:
        """8-connected binary dilation for `steps` cells."""
        out = mask.copy()
        for _ in range(steps):
            p = np.pad(out, 1, constant_values=False)
            out = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:] | out
        return out

    def _apply_reconciled_pins(self, new_added, new_cleared, pinned, free):
        if pinned is not None and pinned.shape == new_added.shape and np.any(pinned):
            new_added = new_added | (pinned & free)
            new_cleared = new_cleared & (~pinned)
            self._env_reconciled_arr[pinned & free] = 0
        close_m = self._close_confirmed_mask(free, new_added.shape[0], new_added.shape[1])
        if np.any(close_m):
            new_added = new_added | close_m
            new_cleared = new_cleared & (~close_m)
            self._env_reconciled_arr[close_m] = 0
        return new_added, new_cleared

    def _compute_live_env_masks(self, free: np.ndarray) -> tuple:
        """Compute live added/cleared masks using rigid island reconciliation when available."""
        base_smap, islands = getattr(self, "_env_base_smap", None), getattr(self, "_env_furniture_islands", None)
        pinned = getattr(self, "_env_bumper_pinned", None)
        if base_smap is not None and islands is not None:
            frc = getattr(self, "_env_free_ray_counts", None)
            open_floor_free = (frc >= 3) if (frc is not None and frc.shape == free.shape) else None
            mu = self._get_lidar_locks_mu()
            with mu:
                locked = dict(getattr(self, "_env_locked_islands", None) or {})
                cands = dict(getattr(self, "_env_lock_candidates", None) or {})
            prev_lk = set(locked)
            rec = reconcile_furniture_map(
                base_smap, islands, self._env_log_odds, self._env_structural_mask,
                getattr(self, "_env_occ_structural", None), self._env_interior_clearable,
                wall_clearable=getattr(self, "_env_wall_clearable", None),
                wall_unk=getattr(self, "_env_wall_unk", None),
                static_hit_counts=getattr(self, "_env_static_hit_counts", None),
                live_clear_unmatched=True, open_floor_free=open_floor_free,
                locked_islands=locked, lock_candidates=cands,
            )
            with mu:
                self._env_locked_islands, self._env_lock_candidates = locked, cands
            for iid in sorted(set(locked) - prev_lk):
                self.get_logger().info(f"[LIVE_ENV] Locked furniture landmark #{iid} (dr={locked[iid]['dr']}, dc={locked[iid]['dc']}, deg={locked[iid]['deg']:.1f}, shifted={locked[iid]['shifted']})")
            self._env_reconciled_arr, self._env_shifted_occ = rec["arr"], rec["shifted_occ"]
            self._env_shifted_islands, self._env_removed_islands = rec["shifted_islands"], rec["removed_islands"]
            return self._apply_reconciled_pins(rec["added_mask"], rec["cleared_mask"], pinned, free)
        new_cleared = self._env_interior_clearable & (self._env_log_odds <= -2.0)
        new_added = (~self._env_structural_mask) & free & (self._env_log_odds >= 2.2)
        return new_added, new_cleared

    @staticmethod
    def _flood_exterior_unknown(unknown: np.ndarray, border_mask: np.ndarray, h: int, w: int) -> np.ndarray:
        ext_unk = np.zeros((h, w), dtype=bool)
        sy_list, sx_list = np.nonzero(unknown & border_mask)
        if len(sy_list) == 0:
            return ext_unk
        q_ext = deque(zip(sy_list.tolist(), sx_list.tolist()))
        ext_unk[sy_list, sx_list] = True
        while q_ext:
            cr, cc = q_ext.popleft()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < h and 0 <= nc < w and unknown[nr, nc] and not ext_unk[nr, nc]:
                    ext_unk[nr, nc] = True
                    q_ext.append((nr, nc))
        return ext_unk

    @staticmethod
    def _bfs_8_component(solid_or_int: np.ndarray, near_ext: np.ndarray, vis: np.ndarray, r0: int, c0: int, h: int, w: int) -> tuple:
        comp, touches_ext, q = [], False, deque([(r0, c0)])
        vis[r0, c0] = True
        while q:
            cr, cc = q.popleft()
            comp.append((cr, cc))
            touches_ext = touches_ext or bool(near_ext[cr, cc])
            for nr in range(max(0, cr - 1), min(h, cr + 2)):
                for nc in range(max(0, cc - 1), min(w, cc + 2)):
                    if solid_or_int[nr, nc] and not vis[nr, nc]:
                        vis[nr, nc] = True
                        q.append((nr, nc))
        return comp, touches_ext

    @classmethod
    def _classify_solid_components(cls, solid_or_int: np.ndarray, occ: np.ndarray, near_ext: np.ndarray, h: int, w: int, max_struct: int = 700) -> tuple:
        occ_structural, occ_clearable, vis = np.zeros((h, w), dtype=bool), np.zeros((h, w), dtype=bool), np.zeros((h, w), dtype=bool)
        oy_list, ox_list = np.nonzero(solid_or_int)
        for r0, c0 in zip(oy_list.tolist(), ox_list.tolist()):
            if vis[r0, c0]:
                continue
            comp, touches_ext = cls._bfs_8_component(solid_or_int, near_ext, vis, r0, c0, h, w)
            is_struct = touches_ext or len(comp) > max_struct
            for cr, cc in comp:
                if is_struct and occ[cr, cc]:
                    occ_structural[cr, cc] = True
                elif not is_struct:
                    occ_clearable[cr, cc] = True
        return occ_structural, occ_clearable

    def _merge_display_clearable(self, interior_clearable: np.ndarray, free: np.ndarray, structural: np.ndarray, h: int, w: int) -> np.ndarray:
        disp_p = os.path.join(os.path.dirname(self._env_paths()[1]), "map_display.pgm")
        if not os.path.exists(disp_p):
            return interior_clearable
        try:
            with open(disp_p, "rb") as dfp:
                with Image.open(dfp) as dim:
                    darr = np.array(dim.convert("L"))
            if darr.shape == (h, w):
                return interior_clearable | (free & (darr < 50) & (~structural))
        except Exception:
            pass
        return interior_clearable

    def _seed_sensor_features(self, smap: dict, h: int, w: int, res: float):
        sf_p = os.path.join(os.path.dirname(self._env_paths()[1]), "sensor_features.json")
        # Historical sensor_features.json bumper taps are UI/IR-layer diagnostics only;
        # never seed them into live planning/Nav2 obstacles or _confirmed_obstacles.
        self._sensor_features = load_sensor_features(sf_p)
        self._session_overhang_obs = []
        self._session_ir_bias_obs = []
        self._session_passthrough_obs = []
        self._session_clean_poses = []

    def _ensure_live_env_grid(self, smap: dict) -> bool:
        """Initialize passive remapping log-odds grid separating walls from interior & wall-adjacent furniture."""
        h, w = int(smap["h"]), int(smap["w"])
        if self._env_log_odds is not None and self._env_log_odds.shape == (h, w):
            return True
        occ, free, dmap = smap.get("occ"), smap.get("free"), smap.get("dist_map")
        if occ is None or free is None or dmap is None:
            return False
        res = float(smap.get("res", 0.05))
        unknown = (~occ) & (~free)
        border_mask = np.zeros((h, w), dtype=bool)
        border_mask[0, :] = border_mask[-1, :] = border_mask[:, 0] = border_mask[:, -1] = True
        ext_unk = self._flood_exterior_unknown(unknown, border_mask, h, w)
        near_ext = self._dilate_8(ext_unk | border_mask, cells_for_m(0.15, res, min_cells=3))
        max_struct = area_cells_for_m2(1.75, res, min_cells=700)
        occ_structural, occ_clearable = self._classify_solid_components(occ | (unknown & (~ext_unk)), occ, near_ext, h, w, max_struct=max_struct)
        structural = self._dilate_8(occ_structural, cells_for_m(0.08, res, min_cells=2))
        interior_clearable = self._merge_display_clearable(occ_clearable & (~structural), free, structural, h, w)
        interior_clearable = mask_clearable_by_lidar_layer(interior_clearable, os.path.dirname(self._env_paths()[1]))
        border2 = np.zeros((h, w), dtype=bool)
        b_n = cells_for_m(0.10, res, min_cells=2)
        border2[:min(b_n, h), :] = border2[max(0, h - b_n):, :] = border2[:, :min(b_n, w)] = border2[:, max(0, w - b_n):] = True
        near_static_free = free.copy()
        for _ in range(cells_for_m(1.25, res, min_cells=25)):
            pf = np.pad(near_static_free, 1, constant_values=False)
            near_static_free = pf[:-2, 1:-1] | pf[2:, 1:-1] | pf[1:-1, :-2] | pf[1:-1, 2:] | near_static_free
        self._env_structural_mask, self._env_occ_structural, self._env_wall_unk = structural, occ_structural, unknown & (~interior_clearable)
        self._env_struct_dist_map = self._compute_dist_map(occ_structural, res) if np.any(occ_structural) else None
        self._env_wall_clearable = (occ_structural | unknown) & near_static_free & (~border2) & (~interior_clearable)
        self._env_interior_clearable, self._env_near_static_free = interior_clearable, near_static_free
        self._env_log_odds, self._env_base_smap = np.zeros((h, w), dtype=np.float32), smap
        self._env_bumper_pinned, self._env_leg_cleared_mask = np.zeros((h, w), dtype=bool), np.zeros((h, w), dtype=bool)
        self._env_static_hit_counts, self._env_close_hit_counts = np.zeros((h, w), dtype=np.int32), np.zeros((h, w), dtype=np.int32)
        self._env_free_ray_counts = np.zeros((h, w), dtype=np.uint8)
        self._seed_sensor_features(smap, h, w, res)
        self._env_furniture_islands = extract_furniture_islands(smap)
        with self._get_lidar_locks_mu():
            self._env_locked_islands, self._env_lock_candidates, self._lidar_locked_cache = {}, {}, (None, None)
        self._env_reconciled_arr, self._env_shifted_occ, self._env_shifted_islands, self._env_removed_islands = None, np.zeros((h, w), dtype=bool), [], []
        self._env_added_mask, self._env_cleared_mask = self._compute_live_env_masks(free)
        self._live_env_added_cells, self._live_env_cleared_cells = int(np.sum(self._env_added_mask)), int(np.sum(self._env_cleared_mask))
        return True

    def _finalize_ephemeral_delta_unlocked(self, smap: dict):
        self._env_dirty = True
        self._env_added_mask, self._env_cleared_mask = self._compute_live_env_masks(smap["free"])
        self._live_env_added_cells, self._live_env_cleared_cells = int(np.sum(self._env_added_mask)), int(np.sum(self._env_cleared_mask))
        self._env_last_save_ts = time.monotonic()
        if hasattr(self, "_persist_live_env_unlocked"):
            self._persist_live_env_unlocked(smap)
        self._live_env_version = int(getattr(self, "_live_env_version", 0)) + 1

    def _get_or_alloc_leg_clr(self, h: int, w: int):
        leg_clr = getattr(self, "_env_leg_cleared_mask", None)
        if leg_clr is None or leg_clr.shape != (h, w):
            leg_clr = np.zeros((h, w), dtype=bool)
            self._env_leg_cleared_mask = leg_clr
        return leg_clr

    def _sync_live_env_yaml_force(self):
        yml_p = self._env_yaml_path() if hasattr(self, "_env_yaml_path") else None
        if yml_p and os.path.exists(yml_p) and hasattr(self, "_sync_nav2_live_map_async"):
            self._sync_nav2_live_map_async(yml_p, force=True)

    def _apply_leg_pts_unlocked(self, smap: dict, lo, clear_pts: list, stamp_pts: list):
        leg_clr = self._get_or_alloc_leg_clr(int(smap["h"]), int(smap["w"]))
        for lxy in clear_pts or ():
            clear_leg_patch(lo, leg_clr, getattr(self, "_env_bumper_pinned", None), getattr(self, "_env_structural_mask", None), smap, lxy)
        if stamp_pts and hasattr(self, "_stamp_pts_unlocked"):
            self._stamp_pts_unlocked(smap, stamp_pts, 2.5, pin_bumper=True)

    def _apply_ephemeral_leg_delta(self, clear_pts: list, stamp_pts: list) -> bool:
        """Atomically clear old furniture legs and stamp new positions under a single _env_lock."""
        smap = self._load_static_map() if (clear_pts or stamp_pts) else None
        if smap is None:
            return False
        with (getattr(self, "_env_lock", None) or nullcontext()):
            if (hasattr(self, "_ensure_live_env_grid") and not self._ensure_live_env_grid(smap)) or getattr(self, "_env_log_odds", None) is None:
                return False
            self._apply_leg_pts_unlocked(smap, self._env_log_odds, clear_pts, stamp_pts)
            self._finalize_ephemeral_delta_unlocked(smap)
        self._sync_live_env_yaml_force()
        return True
