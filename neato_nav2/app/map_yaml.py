# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Full ROS map_server YAML metadata parser and occupancy threshold classifier."""

import json
import math
import os

import numpy as np

DEFAULT_MAP_META = {
    "image": "map.pgm",
    "mode": "trinary",
    "resolution": 0.05,
    "origin": [-4.0, -4.0, 0.0],
    "origin_yaw": 0.0,
    "negate": 0,
    "occupied_thresh": 0.65,
    "free_thresh": 0.196,
}


def _apply_origin_value(meta: dict, raw_val: str) -> None:
    vals = json.loads(raw_val)
    if not isinstance(vals, list) or len(vals) < 2:
        return
    ox, oy = float(vals[0]), float(vals[1])
    oyaw = float(vals[2]) if len(vals) >= 3 else 0.0
    meta["origin"] = [ox, oy, oyaw]
    meta["origin_yaw"] = oyaw


def _apply_float_field(meta: dict, key: str, raw_val: str) -> None:
    meta[key] = float(raw_val)


_LINE_HANDLERS = {
    "origin": _apply_origin_value,
    "resolution": lambda m, v: _apply_float_field(m, "resolution", v),
    "occupied_thresh": lambda m, v: _apply_float_field(m, "occupied_thresh", v),
    "free_thresh": lambda m, v: _apply_float_field(m, "free_thresh", v),
    "negate": lambda m, v: m.__setitem__("negate", 1 if int(float(v)) else 0),
    "image": lambda m, v: m.__setitem__("image", v.strip('"').strip("'")),
    "mode": lambda m, v: m.__setitem__("mode", v.strip('"').strip("'")),
}


def _apply_line(meta: dict, line: str) -> None:
    if ":" not in line or line.lstrip().startswith("#"):
        return
    key, raw_val = (p.strip() for p in line.split(":", 1))
    handler = _LINE_HANDLERS.get(key)
    if handler is not None:
        handler(meta, raw_val)


def parse_map_yaml(yaml_path: str) -> dict:
    """Parse ROS map.yaml including origin[2] yaw, negate, occupied_thresh, and free_thresh."""
    meta = dict(DEFAULT_MAP_META)
    meta["origin"] = list(DEFAULT_MAP_META["origin"])
    if not (yaml_path and os.path.isfile(yaml_path)):
        return meta
    with open(yaml_path, "r", encoding="utf-8") as fp:
        for line in fp:
            _apply_line(meta, line)
    return meta


def _is_standard_trinary(meta: dict) -> bool:
    neg = int(meta.get("negate", 0))
    occ_th = float(meta.get("occupied_thresh", 0.65))
    free_th = float(meta.get("free_thresh", 0.196))
    return neg == 0 and math.isclose(occ_th, 0.65, abs_tol=1e-3) and math.isclose(free_th, 0.196, abs_tol=1e-3)


def classify_pgm_occ_free(arr: np.ndarray, meta: dict) -> tuple:
    """Classify grayscale PGM pixels into (occ_mask, free_mask) honoring negate and thresholds."""
    if _is_standard_trinary(meta or {}):
        return (arr < 100), (arr >= 230)
    neg = int(meta.get("negate", 0))
    occ_th = float(meta.get("occupied_thresh", 0.65))
    free_th = float(meta.get("free_thresh", 0.196))
    norm = arr.astype(np.float32) / 255.0
    p_occ = norm if neg else (1.0 - norm)
    return (p_occ > occ_th), (p_occ < free_th)
