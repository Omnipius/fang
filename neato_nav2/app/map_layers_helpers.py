# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Flat, zero-nesting helpers for map_layers (CC<=5, NEST_PEN=0)."""

import json
import math
import os
import numpy as np


def coerce_dict_features(data: dict) -> list:
    feats = data.get("features") or []
    return feats if isinstance(feats, list) else []


def parse_yaml_meta_line(ln: str, state: list) -> None:
    if ln.startswith("resolution:"):
        state[0] = float(ln.split(":", 1)[1])
    elif ln.startswith("origin:"):
        orig = json.loads(ln.split(":", 1)[1])
        state[1], state[2] = float(orig[0]), float(orig[1])


def update_best_feat(best_state: list, f: dict, kind: str, x: float, y: float) -> None:
    if f.get("kind") != kind:
        return
    d = math.hypot(float(f["x"]) - x, float(f["y"]) - y)
    if d <= best_state[0]:
        best_state[0], best_state[1] = d, f


def bump_overhang_run(match: dict, seen_ids: set) -> None:
    if match["id"] not in seen_ids:
        match["runs_seen"] = int(match.get("runs_seen", 1)) + 1
        seen_ids.add(match["id"])


def merge_one_overhang(feats: list, seen_ids: set, x: float, y: float, ts: str, find_fn, next_id_fn) -> None:
    xf, yf = round(float(x), 3), round(float(y), 3)
    match = find_fn(feats, "bumper_overhang", xf, yf, 0.10)
    if match is None:
        fid = next_id_fn(feats, "ovh")
        seen_ids.add(fid)
        feats.append({"id": fid, "kind": "bumper_overhang", "x": xf, "y": yf, "radius_m": 0.045, "hits": 1, "runs_seen": 1, "clear_passes": 0, "last_seen": ts})
        return
    match["hits"], match["clear_passes"], match["last_seen"] = int(match.get("hits", 1)) + 1, 0, ts
    bump_overhang_run(match, seen_ids)


def _ir_mode(val: float) -> str:
    return "ir_closer" if val < 0.0 else "lds_closer"


def merge_one_ir_bias(feats: list, item: dict, ts: str, find_fn, next_id_fn) -> None:
    x, y, diff_mm = float(item["x"]), float(item["y"]), float(item["ir_minus_lds_mm"])
    match = find_fn(feats, "ir_bias", x, y, 0.30)
    if match is None:
        feats.append({"id": next_id_fn(feats, "ir"), "kind": "ir_bias", "x": round(x, 3), "y": round(y, 3), "yaw": round(float(item.get("yaw", 0.0)), 3), "radius_m": 0.25, "median_ir_minus_lds_mm": round(diff_mm, 1), "mode": _ir_mode(diff_mm), "samples": 1, "last_seen": ts})
        return
    n = int(match.get("samples", 1))
    med = (float(match.get("median_ir_minus_lds_mm", diff_mm)) * n + diff_mm) / float(n + 1)
    match["median_ir_minus_lds_mm"], match["mode"], match["samples"], match["last_seen"] = round(med, 1), _ir_mode(med), n + 1, ts


def merge_one_passthrough(feats: list, item: dict, ts: str, find_fn, next_id_fn) -> None:
    x, y = float(item["x"]), float(item["y"])
    match = find_fn(feats, "lidar_passthrough", x, y, 0.30)
    if match is None:
        feats.append({"id": next_id_fn(feats, "pt"), "kind": "lidar_passthrough", "x": round(x, 3), "y": round(y, 3), "yaw": round(float(item.get("yaw", 0.0)), 3), "radius_m": 0.30, "hits": 1, "last_seen": ts})
        return
    match["hits"], match["last_seen"] = int(match.get("hits", 1)) + 1, ts


def _inc_clear_drop(f: dict) -> bool:
    f["clear_passes"] = int(f.get("clear_passes", 0)) + 1
    return f["clear_passes"] >= 2


def decay_one_overhang(f: dict, clear_pts: list, touched_ids: set, kept: list, should_fn) -> int:
    if should_fn(f, clear_pts, touched_ids) and _inc_clear_drop(f):
        return 1
    kept.append(f)
    return 0


def add_pre_touched_id(out: set, feats: list, x: float, y: float, find_fn) -> None:
    m = find_fn(feats, "bumper_overhang", float(x), float(y), 0.10)
    if m is not None:
        out.add(m["id"])


def stamp_disk_coords(arr: np.ndarray, row: int, col: int, rad: int, val) -> None:
    h, w = arr.shape[:2]
    r0, r1 = max(0, row - rad), min(h, row + rad + 1)
    c0, c1 = max(0, col - rad), min(w, col + rad + 1)
    yy, xx = np.ogrid[r0 - row : r1 - row, c0 - col : c1 - col]
    arr[r0:r1, c0:c1][yy * yy + xx * xx <= rad * rad] = val


def is_valid_ir_bias(f: dict) -> bool:
    return f.get("kind") == "ir_bias" and int(f.get("samples", 0)) >= 6 and abs(float(f.get("median_ir_minus_lds_mm", 0.0))) >= 18.0


def is_valid_passthrough(f: dict) -> bool:
    return f.get("kind") == "lidar_passthrough" and int(f.get("hits", 0)) >= 2


def maybe_stamp_overhang(mask: np.ndarray, f: dict, h: int, res: float, ox: float, oy: float, min_hits: int, lidar_arr, multi_far: bool, rc_fn, ok_fn, inv_res: float) -> None:
    if f.get("kind") != "bumper_overhang":
        return
    row, col = rc_fn(f["x"], f["y"], h, res, ox, oy)
    if ok_fn(f, row, col, res, min_hits, lidar_arr, multi_far):
        stamp_disk_coords(mask, row, col, max(0, int(round(float(f.get("radius_m", 0.045)) * inv_res))), True)


def maybe_stamp_passthrough_nav(nav: np.ndarray, f: dict, h: int, res: float, ox: float, oy: float, rc_fn) -> None:
    if is_valid_passthrough(f):
        row, col = rc_fn(f["x"], f["y"], h, res, ox, oy)
        stamp_disk_coords(nav, row, col, max(1, int(round(0.05 / max(1e-4, res)))), 0)


def filter_aux_payload(aux_layers: dict, shape: tuple) -> dict:
    return {k: np.asarray(v) for k, v in (aux_layers or {}).items() if v is not None and getattr(v, "shape", None) == shape}


def remove_if_exists(p: str) -> None:
    if not p or not os.path.exists(p):
        return
    try:
        os.remove(p)
    except OSError:
        pass


def maybe_mirror_all(paths: list, maps_dir: str, mirror_fn) -> None:
    for p in paths:
        mirror_fn(p, maps_dir)


def apply_specular_ir(ir_arr: np.ndarray, specular_mask, ir_agrees: int, ir_recessed: int) -> None:
    if specular_mask is not None and specular_mask.shape == ir_arr.shape and np.any(specular_mask):
        ir_arr[specular_mask & (ir_arr == ir_agrees)] = ir_recessed


def maybe_apply_furniture_layers(raw_arr, nav_out, lid_out, ir_arr, islands, res: float, disp_out) -> None:
    if raw_arr is not None and islands:
        from map_furniture_layers import apply_furniture_sensor_layers
        apply_furniture_sensor_layers(raw_arr, nav_out, lid_out, ir_arr, islands, res, display_arr=disp_out)


def ha_aux_path_if_default(maps_dir: str) -> str:
    from web.atomic_io import same_dir
    from web.paths import active_paths, ha_floor_mirror_dir
    ha_dir = ha_floor_mirror_dir()
    if not ha_dir:
        return ""
    return os.path.join(ha_dir, "map_aux.npz") if same_dir(maps_dir, active_paths()["maps_dir"]) else ""
