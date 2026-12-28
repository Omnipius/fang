# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Atomic map, checkpoint, posegraph, dock calibration, and sensor-feature persistence helpers."""

import itertools
import json
import os
import shutil
import threading

import numpy as np

from map_layers import (
    _mirror_to_ha,
    load_sensor_features,
    merge_session_observations,
    save_sensor_features,
)


def write_map_dir(d: str, raw_img, img, disp_img, yaml_text: str):
    from web.atomic_io import atomic_write_text, rm_quiet, tmp_path_for
    os.makedirs(d, exist_ok=True)
    for name, im in (("map.raw.pgm", raw_img), ("map.pgm", img), ("map_display.pgm", disp_img)):
        p = os.path.join(d, name)
        tmp = tmp_path_for(p, ".pgm")
        try:
            im.save(tmp, format="PPM")
            os.replace(tmp, p)
        finally:
            rm_quiet(tmp)
    atomic_write_text(os.path.join(d, "map.yaml"), yaml_text)


def _remove_if_exists(path: str):
    if not os.path.exists(path):
        return
    try:
        os.remove(path)
    except OSError:
        pass


def _copy_pg_ext(src_dir: str, dst_dir: str, base_name: str, ext: str, tok: str):
    from web.atomic_io import same_dir
    if same_dir(dst_dir, src_dir):
        return
    src = os.path.join(src_dir, f"{base_name}{ext}")
    if not os.path.exists(src):
        return
    tmp = os.path.join(dst_dir, f"{base_name}{ext}.tmp.{tok}")
    try:
        os.makedirs(dst_dir, exist_ok=True)
        with open(src, "rb") as sfp, open(tmp, "wb") as dfp:
            dfp.write(sfp.read())
        os.replace(tmp, os.path.join(dst_dir, f"{base_name}{ext}"))
    except OSError as exc:
        print(f"[map_persistence] WARNING: failed to mirror {base_name}{ext}: {exc}")
    finally:
        _remove_if_exists(tmp)


def copy_posegraph_mirrors(src_dir: str, base_name: str, targets: list):
    tok = f"{os.getpid()}.{threading.get_ident()}"
    for dst_dir, ext in itertools.product(targets, (".posegraph", ".data")):
        _copy_pg_ext(src_dir, dst_dir, base_name, ext, tok)


def build_raw_map_from_msg(msg) -> tuple:
    w, h = int(msg.info.width), int(msg.info.height)
    res = round(float(msg.info.resolution), 4)
    ox, oy = round(float(msg.info.origin.position.x), 4), round(float(msg.info.origin.position.y), 4)
    raw = np.array(msg.data, dtype=np.int16).reshape((h, w))
    grid = np.full((h, w), 205, dtype=np.uint8)
    grid[raw >= 65] = 0
    grid[(raw >= 0) & (raw <= 25)] = 254
    return np.flipud(grid), w, h, res, ox, oy


def write_checkpoint_dir(d: str, raw_img, yaml_text: str):
    from web.atomic_io import atomic_write_text, rm_quiet, tmp_path_for
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "map_checkpoint.raw.pgm")
    tmp_p = tmp_path_for(p, ".pgm")
    try:
        raw_img.save(tmp_p, format="PPM")
        os.replace(tmp_p, p)
    finally:
        rm_quiet(tmp_p)
    atomic_write_text(os.path.join(d, "map_checkpoint.yaml"), yaml_text)


def remove_stale_posegraphs(targets: list):
    rels = (
        "map.posegraph",
        "map.data",
        os.path.join("checkpoint", "map_checkpoint.posegraph"),
        os.path.join("checkpoint", "map_checkpoint.data"),
    )
    for d, rel in itertools.product(targets, rels):
        _remove_if_exists(os.path.join(d, rel))


def _read_dock_json(path: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def load_dock_calibration(cal_path: str = None) -> dict:
    from web.paths import active_paths
    path = cal_path or active_paths()["dock_cal_json"]
    return _read_dock_json(path) if (path and os.path.exists(path)) else {}


def _atomic_write_json(path: str, payload: dict):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        _remove_if_exists(tmp)


def _dock_mirror_needed(cal_path: str) -> bool:
    from web.atomic_io import same_dir
    from web.paths import active_paths, ha_floor_mirror_dir, ha_mirror_root_available
    ok_root, _base = ha_mirror_root_available()
    ha_dir = ha_floor_mirror_dir()
    act_cal = active_paths()["dock_cal_json"]
    return bool(ok_root and ha_dir) and same_dir(os.path.dirname(cal_path), os.path.dirname(act_cal)) and os.path.normcase(os.path.basename(cal_path)) == os.path.normcase(os.path.basename(act_cal))


def _mirror_dock_cal_to_ha(cal_path: str):
    if not _dock_mirror_needed(cal_path):
        return
    from web.paths import ha_floor_mirror_dir
    ha_dir = ha_floor_mirror_dir()
    ha_cal = os.path.join(ha_dir, "dock_calibration.json")
    tmp_h = f"{ha_cal}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        os.makedirs(ha_dir, exist_ok=True)
        shutil.copyfile(cal_path, tmp_h)
        os.replace(tmp_h, ha_cal)
    except OSError as exc:
        print(f"[map_persistence] WARNING: failed to mirror dock_calibration.json: {exc}")
    finally:
        _remove_if_exists(tmp_h)


def _apply_dock_pose_fields(dock_cal: dict, dock_pose, staging_dist_m: float):
    import math
    dx, dy, dth = float(dock_pose[0]), float(dock_pose[1]), float(dock_pose[2])
    dock_cal["dock_pose"] = [round(dx, 4), round(dy, 4), round(dth, 4)]
    dock_cal["dock_staging_x"] = round(dx + float(staging_dist_m) * math.cos(dth), 4)
    dock_cal["dock_staging_y"] = round(dy + float(staging_dist_m) * math.sin(dth), 4)
    dock_cal["dock_staging_yaw"] = round(dth, 4)


def _copy_key_if_missing(existing: dict, dock_cal: dict, k: str):
    if k in existing and k not in dock_cal:
        dock_cal[k] = existing[k]


def _copy_existing_dock_pose(existing: dict, dock_cal: dict):
    for k in ("dock_pose", "dock_staging_x", "dock_staging_y", "dock_staging_yaw"):
        _copy_key_if_missing(existing, dock_cal, k)


def _load_or_compute_dock_cal(existing: dict, dock_calib_ranges, compute_fn, fresh_map: bool = False) -> dict:
    if dock_calib_ranges is None and existing and not fresh_map:
        return dict(existing)
    return compute_fn(dock_calib_ranges)


def _should_write_dock_cal(dock_calib_ranges, dock_pose, cal_path: str, fresh_map: bool = False) -> bool:
    return fresh_map or (dock_calib_ranges is not None) or (dock_pose is not None) or (not os.path.exists(cal_path))


def _apply_or_copy_dock_pose(dock_cal: dict, existing: dict, dock_pose, staging_dist_m: float, fresh_map: bool) -> None:
    if dock_pose is not None:
        _apply_dock_pose_fields(dock_cal, dock_pose, staging_dist_m)
    elif existing and not fresh_map:
        _copy_existing_dock_pose(existing, dock_cal)


def persist_dock_calibration(
    dock_calib_ranges, compute_fn, cal_path: str = None, dock_pose=None, staging_dist_m: float = 0.48, fresh_map: bool = False,
) -> dict:
    from web.paths import active_paths
    path = cal_path or active_paths()["dock_cal_json"]
    existing = load_dock_calibration(path)
    dock_cal = _load_or_compute_dock_cal(existing, dock_calib_ranges, compute_fn, fresh_map=fresh_map)
    _apply_or_copy_dock_pose(dock_cal, existing, dock_pose, staging_dist_m, fresh_map)
    if _should_write_dock_cal(dock_calib_ranges, dock_pose, path, fresh_map=fresh_map):
        _atomic_write_json(path, dock_cal)
        _mirror_dock_cal_to_ha(path)
    return dock_cal


def _node_session_obs(node) -> tuple:
    obs = {
        "bumper_overhang": list(getattr(node, "_session_overhang_obs", []) or []),
        "ir_bias": list(getattr(node, "_session_ir_bias_obs", []) or []),
        "lidar_passthrough": list(getattr(node, "_session_passthrough_obs", []) or []),
    }
    return obs, list(getattr(node, "_session_clean_poses", []) or [])


def _clear_session_obs(node):
    node._session_overhang_obs, node._session_ir_bias_obs = [], []
    node._session_passthrough_obs, node._session_clean_poses = [], []


def _resolve_sf_fns(load_fn, save_fn, mirror_fn) -> tuple:
    return (load_fn or load_sensor_features, save_fn or save_sensor_features, mirror_fn or _mirror_to_ha)


def persist_remap_sensor_features(node, maps_dir: str = None, load_fn=None, save_fn=None, mirror_fn=None) -> dict:
    from web.paths import active_paths
    mdir = maps_dir or active_paths()["maps_dir"]
    load_fn, save_fn, mirror_fn = _resolve_sf_fns(load_fn, save_fn, mirror_fn)
    obs, clear_pts = _node_session_obs(node)
    if not any(obs.values()) and not clear_pts:
        return {}
    sf_path = os.path.join(mdir, "sensor_features.json")
    feats, stats = merge_session_observations(load_fn(sf_path), obs, clear_pts=clear_pts)
    if not save_fn(feats, sf_path):
        return {}
    mirror_fn(sf_path, mdir)
    _clear_session_obs(node)
    return stats
