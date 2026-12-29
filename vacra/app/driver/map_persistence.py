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


def _stage_ppm_tmp(dst_path: str, im) -> str:
    from web.atomic_io import _fsync_quiet, tmp_path_for
    tmp = tmp_path_for(dst_path, ".pgm")
    with open(tmp, "wb") as fp:
        im.save(fp, format="PPM")
        _fsync_quiet(fp)
    return tmp


def _stage_yaml_tmp(dst_path: str, text: str) -> str:
    from web.atomic_io import _fsync_quiet, tmp_path_for
    tmp = tmp_path_for(dst_path)
    with open(tmp, "w", encoding="utf-8", newline="\n") as fp:
        fp.write(text)
        _fsync_quiet(fp)
    return tmp


def _rollback_companions(baks: list) -> None:
    from web.atomic_io import _restore_backup
    for dst_p, bak_p in reversed(baks):
        _restore_backup(dst_p, bak_p)


def _commit_companions_with_backup(pairs: list) -> list:
    from web.atomic_io import _backup_existing
    baks = []
    try:
        for tmp_p, dst_p in pairs:
            baks.append((dst_p, _backup_existing(dst_p)))
            os.replace(tmp_p, dst_p)
    except OSError:
        _rollback_companions(baks)
        raise
    return baks


def _cleanup_companion_backups(baks: list) -> None:
    from web.atomic_io import rm_quiet
    for _, bak_p in baks:
        rm_quiet(bak_p)


def write_map_dir(d: str, raw_img, img, disp_img, yaml_text: str):
    from web.atomic_io import rm_quiet
    os.makedirs(d, exist_ok=True)
    raw_p, disp_p = os.path.join(d, "map.raw.pgm"), os.path.join(d, "map_display.pgm")
    pgm_p, yml_p = os.path.join(d, "map.pgm"), os.path.join(d, "map.yaml")
    tmps = []
    try:
        t_raw = _stage_ppm_tmp(raw_p, raw_img); tmps.append(t_raw)
        t_disp = _stage_ppm_tmp(disp_p, disp_img); tmps.append(t_disp)
        t_pgm = _stage_ppm_tmp(pgm_p, img); tmps.append(t_pgm)
        t_yml = _stage_yaml_tmp(yml_p, yaml_text); tmps.append(t_yml)
        baks = _commit_companions_with_backup([(t_pgm, pgm_p), (t_yml, yml_p), (t_raw, raw_p), (t_disp, disp_p)])
        _cleanup_companion_backups(baks)
    finally:
        for tp in tmps:
            rm_quiet(tp)


def _remove_if_exists(path: str):
    if not os.path.exists(path):
        return
    try:
        os.remove(path)
    except OSError:
        pass


def _copy_pg_ext(src_dir: str, dst_dir: str, base_name: str, ext: str, tok: str):
    from web.atomic_io import atomic_copy_file, same_dir
    if same_dir(dst_dir, src_dir):
        return
    src = os.path.join(src_dir, f"{base_name}{ext}")
    if not os.path.exists(src):
        return
    try:
        atomic_copy_file(src, os.path.join(dst_dir, f"{base_name}{ext}"))
    except OSError as exc:
        print(f"[map_persistence] WARNING: failed to mirror {base_name}{ext}: {exc}")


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
    from web.atomic_io import atomic_write_pgm_yaml_pair
    atomic_write_pgm_yaml_pair(os.path.join(d, "map_checkpoint.raw.pgm"), raw_img, os.path.join(d, "map_checkpoint.yaml"), yaml_text)


def remove_stale_posegraphs(targets: list):
    rels = (
        "map.posegraph",
        "map.data",
        os.path.join("checkpoint", "map_checkpoint.posegraph"),
        os.path.join("checkpoint", "map_checkpoint.data"),
    )
    for d, rel in itertools.product(targets, rels):
        _remove_if_exists(os.path.join(d, rel))


def _read_dock_json_strict(path: str) -> tuple:
    if not path or not os.path.exists(path):
        return {}, False
    try:
        with open(path, "r", encoding="utf-8") as fp:
            data = json.load(fp)
    except (OSError, ValueError):
        return {}, True
    return (data, False) if isinstance(data, dict) else ({}, True)


def _read_dock_json(path: str) -> dict:
    data, _corrupt = _read_dock_json_strict(path)
    return data


def load_dock_calibration(cal_path: str = None) -> dict:
    from web.paths import active_paths
    path = cal_path or active_paths()["dock_cal_json"]
    return _read_dock_json(path) if (path and os.path.exists(path)) else {}


def _atomic_write_json(path: str, payload: dict):
    from web.atomic_io import atomic_write_text
    atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def _same_cal_file(a: str, b: str) -> bool:
    from web.atomic_io import same_dir
    return same_dir(os.path.dirname(a) or ".", os.path.dirname(b) or ".") and os.path.normcase(os.path.basename(a)) == os.path.normcase(os.path.basename(b))


def _dock_mirror_needed(cal_path: str) -> bool:
    from web.atomic_io import same_dir
    from web.paths import active_paths, ha_floor_mirror_dir, ha_mirror_root_available
    ok_root, _base = ha_mirror_root_available()
    ha_dir = ha_floor_mirror_dir()
    if not (ok_root and ha_dir) or same_dir(ha_dir, os.path.dirname(cal_path) or "."):
        return False
    return _same_cal_file(cal_path, active_paths()["dock_cal_json"])


def _mirror_dock_cal_to_ha(cal_path: str):
    if not _dock_mirror_needed(cal_path):
        return
    from web.atomic_io import atomic_copy_file
    from web.paths import ha_floor_mirror_dir
    ha_cal = os.path.join(ha_floor_mirror_dir(), "dock_calibration.json")
    try:
        atomic_copy_file(cal_path, ha_cal)
    except OSError as exc:
        print(f"[map_persistence] WARNING: failed to mirror dock_calibration.json: {exc}")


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


def _backup_corrupt_quiet(path: str) -> str:
    from robot_profiles_helpers import backup_corrupt_file
    return backup_corrupt_file(path)


def _ensure_dock_cal_writable(path: str, corrupt: bool, fresh_map: bool) -> None:
    if not corrupt or fresh_map:
        return
    bak = _backup_corrupt_quiet(path)
    detail = f" (backed up to {os.path.basename(bak)})" if bak else " (backup failed)"
    raise RuntimeError(f"dock_calibration.json is corrupt or unreadable{detail}; refusing to overwrite")


def persist_dock_calibration(
    dock_calib_ranges, compute_fn, cal_path: str = None, dock_pose=None, staging_dist_m: float = 0.48, fresh_map: bool = False,
) -> dict:
    from web.paths import active_paths
    path = cal_path or active_paths()["dock_cal_json"]
    existing, corrupt = _read_dock_json_strict(path)
    _ensure_dock_cal_writable(path, corrupt, fresh_map)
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


def _is_valid_sf_schema(raw) -> bool:
    return isinstance(raw, list) or (isinstance(raw, dict) and isinstance(raw.get("features"), list))


def _load_sf_for_merge(sf_path: str, load_fn) -> tuple:
    if load_fn is not None:
        return load_fn(sf_path), False
    if not os.path.exists(sf_path):
        return [], False
    from map_layers import _coerce_features_list
    try:
        with open(sf_path, "r", encoding="utf-8") as fp:
            raw = json.load(fp)
    except (OSError, ValueError):
        return [], True
    return (_coerce_features_list(raw), False) if _is_valid_sf_schema(raw) else ([], True)


def _load_or_warn_corrupt_sf(sf_path: str, load_fn) -> tuple:
    existing, corrupt = _load_sf_for_merge(sf_path, load_fn)
    if corrupt:
        _backup_corrupt_quiet(sf_path)
        print(f"[map_persistence] WARNING: refusing to overwrite corrupt {sf_path}")
    return existing, corrupt


def _commit_merged_sf(node, sf_path: str, mdir: str, existing: list, obs: dict, clear_pts: list, save_fn, mirror_fn) -> dict:
    feats, stats = merge_session_observations(existing, obs, clear_pts=clear_pts)
    if not save_fn(feats, sf_path):
        return {}
    mirror_fn(sf_path, mdir)
    _clear_session_obs(node)
    return stats


def persist_remap_sensor_features(node, maps_dir: str = None, load_fn=None, save_fn=None, mirror_fn=None) -> dict:
    from web.paths import active_paths
    mdir = maps_dir or active_paths()["maps_dir"]
    _, save_fn, mirror_fn = _resolve_sf_fns(load_fn, save_fn, mirror_fn)
    obs, clear_pts = _node_session_obs(node)
    if not any(obs.values()) and not clear_pts:
        return {}
    sf_path = os.path.join(mdir, "sensor_features.json")
    existing, corrupt = _load_or_warn_corrupt_sf(sf_path, load_fn)
    return {} if corrupt else _commit_merged_sf(node, sf_path, mdir, existing, obs, clear_pts, save_fn, mirror_fn)
