# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Atomic map, checkpoint, posegraph, dock calibration, and sensor-feature persistence helpers."""

import json
import os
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


def persist_dock_calibration(dock_calib_ranges, compute_fn, cal_path: str = "/data/dock_calibration.json") -> dict:
    if dock_calib_ranges is None and os.path.exists(cal_path):
        try:
            with open(cal_path, "r", encoding="utf-8") as fp:
                return json.load(fp)
        except Exception:
            pass
    dock_cal = compute_fn(dock_calib_ranges)
    tmp_c = f"{cal_path}.tmp.{os.getpid()}"
    with open(tmp_c, "w", encoding="utf-8", newline="\n") as f:
        json.dump(dock_cal, f, indent=2)
        f.write("\n")
    os.replace(tmp_c, cal_path)
    return dock_cal


def persist_remap_sensor_features(node, maps_dir: str = "/data/maps", load_fn=None, save_fn=None, mirror_fn=None) -> dict:
    load_fn = load_fn or load_sensor_features
    save_fn = save_fn or save_sensor_features
    mirror_fn = mirror_fn or _mirror_to_ha
    obs = {
        "bumper_overhang": list(getattr(node, "_session_overhang_obs", []) or []),
        "ir_bias": list(getattr(node, "_session_ir_bias_obs", []) or []),
        "lidar_passthrough": list(getattr(node, "_session_passthrough_obs", []) or []),
    }
    clear_pts = list(getattr(node, "_session_clean_poses", []) or [])
    if not any(obs.values()) and not clear_pts:
        return {}
    sf_path = os.path.join(maps_dir, "sensor_features.json")
    feats, stats = merge_session_observations(load_fn(sf_path), obs, clear_pts=clear_pts)
    if save_fn(feats, sf_path):
        mirror_fn(sf_path, maps_dir)
        node._session_overhang_obs, node._session_ir_bias_obs = [], []
        node._session_passthrough_obs, node._session_clean_poses = [], []
        return stats
    return {}
