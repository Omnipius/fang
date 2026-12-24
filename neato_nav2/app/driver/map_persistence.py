# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Atomic map, checkpoint, posegraph, dock calibration, and sensor-feature persistence helpers."""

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
    os.makedirs(d, exist_ok=True)
    pid = os.getpid()
    for name, im in (("map.raw.pgm", raw_img), ("map.pgm", img), ("map_display.pgm", disp_img)):
        p = os.path.join(d, name)
        tmp = f"{p}.tmp.{pid}.pgm"
        im.save(tmp, format="PPM")
        os.replace(tmp, p)
    yml_p = os.path.join(d, "map.yaml")
    tmp_y = f"{yml_p}.tmp.{pid}"
    with open(tmp_y, "w", encoding="utf-8", newline="\n") as f:
        f.write(yaml_text)
    os.replace(tmp_y, yml_p)


def copy_posegraph_mirrors(src_dir: str, base_name: str, targets: list):
    tok = f"{os.getpid()}.{threading.get_ident()}"
    for d in targets:
        if d == src_dir:
            continue
        for ext in (".posegraph", ".data"):
            src = os.path.join(src_dir, f"{base_name}{ext}")
            if os.path.exists(src):
                os.makedirs(d, exist_ok=True)
                tmp = os.path.join(d, f"{base_name}{ext}.tmp.{tok}")
                with open(src, "rb") as sfp, open(tmp, "wb") as dfp:
                    dfp.write(sfp.read())
                os.replace(tmp, os.path.join(d, f"{base_name}{ext}"))


def build_raw_map_from_msg(msg) -> tuple:
    w, h = int(msg.info.width), int(msg.info.height)
    res = round(float(msg.info.resolution), 4)
    ox, oy = round(float(msg.info.origin.position.x), 3), round(float(msg.info.origin.position.y), 3)
    raw = np.array(msg.data, dtype=np.int16).reshape((h, w))
    grid = np.full((h, w), 205, dtype=np.uint8)
    grid[raw >= 65] = 0
    grid[(raw >= 0) & (raw <= 25)] = 254
    return np.flipud(grid), w, h, res, ox, oy


def write_checkpoint_dir(d: str, raw_img, yaml_text: str):
    os.makedirs(d, exist_ok=True)
    tok = f"{os.getpid()}.{threading.get_ident()}"
    p = os.path.join(d, "map_checkpoint.raw.pgm")
    tmp_p = f"{p}.tmp.{tok}.pgm"
    raw_img.save(tmp_p, format="PPM")
    os.replace(tmp_p, p)
    y = os.path.join(d, "map_checkpoint.yaml")
    tmp_y = f"{y}.tmp.{tok}"
    with open(tmp_y, "w", encoding="utf-8", newline="\n") as f:
        f.write(yaml_text)
    os.replace(tmp_y, y)


def remove_stale_posegraphs(targets: list):
    rels = (
        "map.posegraph",
        "map.data",
        os.path.join("checkpoint", "map_checkpoint.posegraph"),
        os.path.join("checkpoint", "map_checkpoint.data"),
    )
    for d in targets:
        for rel in rels:
            p = os.path.join(d, rel)
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


def load_dock_calibration(cal_path: str = "/data/dock_calibration.json") -> dict:
    if not cal_path or not os.path.exists(cal_path):
        return {}
    try:
        with open(cal_path, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _atomic_write_json(path: str, payload: dict):
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def _mirror_dock_cal_to_ha(cal_path: str):
    if os.path.abspath(cal_path) != "/data/dock_calibration.json":
        return
    if not os.path.isdir("/homeassistant/neato_nav2"):
        return
    ha_cal = "/homeassistant/neato_nav2/dock_calibration.json"
    tmp_h = f"{ha_cal}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        shutil.copyfile(cal_path, tmp_h)
        os.replace(tmp_h, ha_cal)
    except OSError as exc:
        print(f"[map_persistence] WARNING: failed to mirror dock_calibration.json: {exc}")
    finally:
        if os.path.exists(tmp_h):
            try:
                os.remove(tmp_h)
            except OSError:
                pass


def _apply_dock_pose_fields(dock_cal: dict, dock_pose, staging_dist_m: float):
    import math
    dx, dy, dth = float(dock_pose[0]), float(dock_pose[1]), float(dock_pose[2])
    dock_cal["dock_pose"] = [round(dx, 4), round(dy, 4), round(dth, 4)]
    dock_cal["dock_staging_x"] = round(dx + float(staging_dist_m) * math.cos(dth), 4)
    dock_cal["dock_staging_y"] = round(dy + float(staging_dist_m) * math.sin(dth), 4)
    dock_cal["dock_staging_yaw"] = round(dth, 4)


def _copy_existing_dock_pose(existing: dict, dock_cal: dict):
    for k in ("dock_pose", "dock_staging_x", "dock_staging_y", "dock_staging_yaw"):
        if k in existing and k not in dock_cal:
            dock_cal[k] = existing[k]


def _load_or_compute_dock_cal(existing: dict, dock_calib_ranges, compute_fn) -> dict:
    if dock_calib_ranges is None and existing:
        return dict(existing)
    return compute_fn(dock_calib_ranges)


def _should_write_dock_cal(dock_calib_ranges, dock_pose, cal_path: str) -> bool:
    return (dock_calib_ranges is not None) or (dock_pose is not None) or (not os.path.exists(cal_path))


def persist_dock_calibration(
    dock_calib_ranges, compute_fn, cal_path: str = "/data/dock_calibration.json", dock_pose=None, staging_dist_m: float = 0.48,
) -> dict:
    existing = load_dock_calibration(cal_path)
    dock_cal = _load_or_compute_dock_cal(existing, dock_calib_ranges, compute_fn)
    if dock_pose is not None:
        _apply_dock_pose_fields(dock_cal, dock_pose, staging_dist_m)
    elif existing:
        _copy_existing_dock_pose(existing, dock_cal)
    if _should_write_dock_cal(dock_calib_ranges, dock_pose, cal_path):
        _atomic_write_json(cal_path, dock_cal)
        _mirror_dock_cal_to_ha(cal_path)
    return dock_cal


def _node_session_obs(node) -> tuple:
    obs = {
        "bumper_overhang": list(getattr(node, "_session_overhang_obs", []) or []),
        "ir_bias": list(getattr(node, "_session_ir_bias_obs", []) or []),
        "lidar_passthrough": list(getattr(node, "_session_passthrough_obs", []) or []),
    }
    return obs, list(getattr(node, "_session_clean_poses", []) or [])


def persist_remap_sensor_features(node, maps_dir: str = "/data/maps", load_fn=None, save_fn=None, mirror_fn=None) -> dict:
    load_fn, save_fn, mirror_fn = load_fn or load_sensor_features, save_fn or save_sensor_features, mirror_fn or _mirror_to_ha
    obs, clear_pts = _node_session_obs(node)
    if not any(obs.values()) and not clear_pts:
        return {}
    sf_path = os.path.join(maps_dir, "sensor_features.json")
    feats, stats = merge_session_observations(load_fn(sf_path), obs, clear_pts=clear_pts)
    if not save_fn(feats, sf_path):
        return {}
    mirror_fn(sf_path, maps_dir)
    node._session_overhang_obs, node._session_ir_bias_obs = [], []
    node._session_passthrough_obs, node._session_clean_poses = [], []
    return stats
