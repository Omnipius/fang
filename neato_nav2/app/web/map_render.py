# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Static multi-layer map PNG rendering helpers for Web UI routes."""

import io
import os

import numpy as np
from PIL import Image

from map_layers import (
    IR_AGREES,
    IR_CLOSER_LOW,
    IR_PASSTHROUGH_BARRIER,
    IR_RECESSED,
    MAP_IR_PGM,
    MAP_LIDAR_PGM,
    SENSOR_FEATURES_JSON,
    load_sensor_features,
)
from web.config import LIVE_ENV_PGM, MAP_DISPLAY_PGM, MAP_PGM


def _resolve_paths(paths: dict = None) -> dict:
    base = {
        "MAP_PGM": MAP_PGM, "MAP_LIDAR_PGM": MAP_LIDAR_PGM, "MAP_IR_PGM": MAP_IR_PGM,
        "MAP_DISPLAY_PGM": MAP_DISPLAY_PGM, "LIVE_ENV_PGM": LIVE_ENV_PGM,
        "SENSOR_FEATURES_JSON": SENSOR_FEATURES_JSON,
    }
    if paths:
        base.update(paths)
    return base


def _paint_feature_marker(rgb: np.ndarray, f: dict, h: int, w: int, res: float, ox: float, oy: float):
    kind = f.get("kind")
    rr = (h - 1) - int(round((float(f["y"]) - oy) / res))
    cc = int(round((float(f["x"]) - ox) / res))
    if not (0 <= rr < h and 0 <= cc < w):
        return
    if kind == "bumper_overhang" and max(int(f.get("hits", 0)), int(f.get("runs_seen", 0))) >= 2:
        rgb[max(0, rr - 1) : min(h, rr + 2), max(0, cc - 1) : min(w, cc + 2)] = (234, 88, 12)
    elif kind == "lidar_passthrough" and int(f.get("hits", 0)) >= 2:
        rgb[max(0, rr - 1) : min(h, rr + 2), max(0, cc - 1) : min(w, cc + 2)] = (20, 184, 166)
    elif kind == "ir_bias" and int(f.get("samples", 0)) >= 6 and f.get("mode") == "lds_closer":
        rgb[rr, cc] = (202, 138, 4)


def _overlay_sensor_markers(rgb: np.ndarray, meta: dict, paths: dict = None):
    p = _resolve_paths(paths)
    feats = load_sensor_features(p["SENSOR_FEATURES_JSON"])
    if not feats:
        return
    h, w = rgb.shape[:2]
    res = float(meta.get("resolution", 0.05))
    ox, oy = float((meta.get("origin") or [0.0, 0.0])[0]), float((meta.get("origin") or [0.0, 0.0])[1])
    for f in feats:
        _paint_feature_marker(rgb, f, h, w, res, ox, oy)


def _render_ir_layer_png(paths: dict = None) -> bytes:
    p = _resolve_paths(paths)
    buf = io.BytesIO()
    has_ir = os.path.exists(p["MAP_IR_PGM"])
    src = p["MAP_IR_PGM"] if has_ir else p["MAP_PGM"]
    with Image.open(src) as im:
        arr = np.array(im.convert("L"))
    rgb = np.full((*arr.shape, 3), (148, 163, 184), dtype=np.uint8)
    if has_ir:
        rgb[arr == IR_AGREES] = (219, 39, 119)
        rgb[arr == IR_PASSTHROUGH_BARRIER] = (20, 184, 166)
        rgb[arr == IR_CLOSER_LOW] = (234, 88, 12)
        rgb[arr == IR_RECESSED] = (202, 138, 4)
    else:
        rgb[arr >= 230] = (248, 250, 252)
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _pick_layer_pgm(layer: str, paths: dict = None) -> str:
    p = _resolve_paths(paths)
    if layer == "lidar" and os.path.exists(p["MAP_LIDAR_PGM"]):
        return p["MAP_LIDAR_PGM"]
    if layer == "nav":
        return p["MAP_PGM"]
    return p["MAP_DISPLAY_PGM"] if os.path.exists(p["MAP_DISPLAY_PGM"]) else p["MAP_PGM"]


def _apply_live_env_tint(rgb: np.ndarray, paths: dict = None):
    p = _resolve_paths(paths)
    if not (os.path.exists(p["LIVE_ENV_PGM"]) and os.path.exists(p["MAP_PGM"])):
        return
    try:
        with Image.open(p["MAP_PGM"]) as bim, Image.open(p["LIVE_ENV_PGM"]) as lim:
            base_arr = np.array(bim.convert("L"))
            live_arr = np.array(lim.convert("L"))
        if base_arr.shape == rgb.shape[:2] and live_arr.shape == rgb.shape[:2]:
            rgb[(base_arr >= 100) & (live_arr < 100)] = (220, 38, 38)
            rgb[(base_arr < 230) & (live_arr >= 230)] = (246, 250, 252)
    except Exception:
        pass


def _load_ir_array(shape: tuple, paths: dict = None):
    p = _resolve_paths(paths)
    if not os.path.exists(p["MAP_IR_PGM"]):
        return None
    with Image.open(p["MAP_IR_PGM"]) as iim:
        ir_arr = np.array(iim.convert("L"))
    return ir_arr if ir_arr.shape == shape else None


def _overlay_lidar_layer(rgb: np.ndarray, nav_arr: np.ndarray, paths: dict = None):
    p = _resolve_paths(paths)
    lidar_src = p["MAP_LIDAR_PGM"] if os.path.exists(p["MAP_LIDAR_PGM"]) else None
    disp_src = p["MAP_DISPLAY_PGM"] if os.path.exists(p["MAP_DISPLAY_PGM"]) else None
    nav_free = nav_arr >= 230
    lidar_occ = np.zeros(rgb.shape[:2], dtype=bool)
    if lidar_src:
        with Image.open(lidar_src) as lim:
            lidar_arr = np.array(lim.convert("L"))
        if lidar_arr.shape == rgb.shape[:2]:
            lidar_occ = lidar_arr < 100
            rgb[lidar_occ & (~nav_free)] = (29, 78, 216)
            rgb[lidar_occ & nav_free] = (14, 165, 233)
    if disp_src:
        with Image.open(disp_src) as dim:
            disp_arr = np.array(dim.convert("L"))
        if disp_arr.shape == rgb.shape[:2]:
            rgb[(disp_arr < 100) & nav_free] = (14, 165, 233)
    return lidar_occ


def _overlay_ir_agreement(rgb: np.ndarray, ir_arr, lidar_occ):
    if ir_arr is None:
        return
    agrees = ir_arr == IR_AGREES
    if lidar_occ is not None:
        rgb[agrees & lidar_occ] = (109, 40, 217)
        rgb[agrees & (~lidar_occ)] = (219, 39, 119)
    else:
        rgb[agrees] = (219, 39, 119)


def _overlay_ir_discrepancies(rgb: np.ndarray, ir_arr):
    if ir_arr is None:
        return
    rgb[ir_arr == IR_PASSTHROUGH_BARRIER] = (20, 184, 166)
    rgb[ir_arr == IR_CLOSER_LOW] = (234, 88, 12)
    rgb[ir_arr == IR_RECESSED] = (202, 138, 4)


def _render_composite_map_png(meta: dict = None, show_lidar: bool = True, show_ir: bool = True, paths: dict = None) -> bytes:
    p = _resolve_paths(paths)
    buf = io.BytesIO()
    with Image.open(p["MAP_PGM"]) as im:
        nav_arr = np.array(im.convert("L"))
    rgb = np.full((*nav_arr.shape, 3), (148, 163, 184), dtype=np.uint8)
    rgb[nav_arr >= 230] = (248, 250, 252)
    rgb[nav_arr < 100] = (71, 85, 105)
    lidar_occ = _overlay_lidar_layer(rgb, nav_arr, paths=p) if show_lidar else None
    ir_arr = _load_ir_array(rgb.shape[:2], paths=p) if show_ir else None
    if show_ir:
        _overlay_ir_agreement(rgb, ir_arr, lidar_occ)
    _apply_live_env_tint(rgb, paths=p)
    if show_ir:
        _overlay_ir_discrepancies(rgb, ir_arr)
        if meta:
            _overlay_sensor_markers(rgb, meta, paths=p)
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _render_static_map_png(
    layer: str = "composite", meta: dict = None, show_lidar: bool = True, show_ir: bool = True, paths: dict = None,
) -> bytes:
    p = _resolve_paths(paths)
    if layer == "ir":
        return _render_ir_layer_png(paths=p)
    if layer == "composite" and os.path.exists(p["MAP_PGM"]):
        return _render_composite_map_png(meta=meta, show_lidar=show_lidar, show_ir=show_ir, paths=p)
    buf = io.BytesIO()
    with Image.open(_pick_layer_pgm(layer, paths=p)) as im:
        rgb = np.array(im.convert("RGB"))
    if layer == "composite":
        _apply_live_env_tint(rgb, paths=p)
        if meta:
            _overlay_sensor_markers(rgb, meta, paths=p)
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()
