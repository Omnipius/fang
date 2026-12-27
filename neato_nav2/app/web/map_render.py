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

LAYER_KEYS = ("lidar", "legs", "live_obs", "ir_both", "ir_only", "glass", "low", "recessed")


def _set_flag_if_present(flags: dict, layer_flags: dict, k: str):
    if layer_flags.get(k) is not None:
        flags[k] = bool(layer_flags[k])


def _apply_flag_overrides(flags: dict, layer_flags: dict):
    for k in LAYER_KEYS:
        _set_flag_if_present(flags, layer_flags, k)


def _normalize_layer_flags(show_lidar: bool = True, show_ir: bool = True, layer_flags: dict = None) -> dict:
    flags = {
        "lidar": bool(show_lidar),
        "legs": bool(show_lidar),
        "live_obs": True,
        "ir_both": bool(show_ir and show_lidar),
        "ir_only": bool(show_ir),
        "glass": bool(show_ir),
        "low": bool(show_ir),
        "recessed": bool(show_ir),
    }
    if layer_flags:
        _apply_flag_overrides(flags, layer_flags)
    return flags


def _resolve_paths(paths: dict = None) -> dict:
    from web.paths import active_paths
    ap = active_paths()
    base = {
        "MAP_PGM": ap["map_pgm"], "MAP_LIDAR_PGM": ap["map_lidar_pgm"], "MAP_IR_PGM": ap["map_ir_pgm"],
        "MAP_DISPLAY_PGM": ap["map_display_pgm"], "LIVE_ENV_PGM": ap["live_env_pgm"],
        "SENSOR_FEATURES_JSON": ap["sensor_features_json"],
    }
    if paths:
        base.update(paths)
    return base


_MARKER_SPECS = {
    "bumper_overhang": lambda f, _g, lo, _r: (1, (234, 88, 12)) if (lo and max(int(f.get("hits", 0)), int(f.get("runs_seen", 0))) >= 2) else None,
    "lidar_passthrough": lambda f, g, _lo, _r: (1, (20, 184, 166)) if (g and int(f.get("hits", 0)) >= 2) else None,
    "ir_bias": lambda f, _g, _lo, r: (0, (202, 138, 4)) if (r and int(f.get("samples", 0)) >= 6 and f.get("mode") == "lds_closer") else None,
}


def _feature_marker_style(f: dict, show_glass: bool, show_low: bool, show_recessed: bool):
    fn = _MARKER_SPECS.get(f.get("kind"))
    return fn(f, show_glass, show_low, show_recessed) if fn is not None else None


def _paint_feature_marker(
    rgb: np.ndarray, f: dict, h: int, w: int, res: float, ox: float, oy: float,
    show_glass: bool = True, show_low: bool = True, show_recessed: bool = True,
):
    style = _feature_marker_style(f, show_glass, show_low, show_recessed)
    if style is None:
        return
    rad, color = style
    rr = (h - 1) - int(round((float(f["y"]) - oy) / res))
    cc = int(round((float(f["x"]) - ox) / res))
    if not (0 <= rr < h and 0 <= cc < w):
        return
    if rad <= 0:
        rgb[rr, cc] = color
    else:
        rgb[max(0, rr - rad) : min(h, rr + rad + 1), max(0, cc - rad) : min(w, cc + rad + 1)] = color


def _meta_origin_xy(meta: dict) -> tuple:
    orig = meta.get("origin") or [0.0, 0.0]
    return float(orig[0]), float(orig[1])


def _markers_visible(show_glass: bool, show_low: bool, show_recessed: bool) -> bool:
    return bool(show_glass or show_low or show_recessed)


def _overlay_sensor_markers(
    rgb: np.ndarray, meta: dict, paths: dict = None,
    show_glass: bool = True, show_low: bool = True, show_recessed: bool = True,
):
    if not _markers_visible(show_glass, show_low, show_recessed):
        return
    feats = load_sensor_features(_resolve_paths(paths)["SENSOR_FEATURES_JSON"])
    if not feats:
        return
    h, w = rgb.shape[:2]
    res = float(meta.get("resolution", 0.05))
    ox, oy = _meta_origin_xy(meta)
    for f in feats:
        _paint_feature_marker(rgb, f, h, w, res, ox, oy, show_glass, show_low, show_recessed)


def _blank_unknown_rgb(w: int = 160, h: int = 160) -> np.ndarray:
    return np.full((h, w, 3), (148, 163, 184), dtype=np.uint8)


def _blank_unknown_png(w: int = 160, h: int = 160) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(_blank_unknown_rgb(w, h), mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _render_ir_layer_png(paths: dict = None) -> bytes:
    p = _resolve_paths(paths)
    has_ir = os.path.exists(p["MAP_IR_PGM"])
    src = p["MAP_IR_PGM"] if has_ir else p["MAP_PGM"]
    if not os.path.exists(src):
        return _blank_unknown_png()
    buf = io.BytesIO()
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


def _tint_live_diff(rgb: np.ndarray, base_arr: np.ndarray, live_arr: np.ndarray):
    if base_arr.shape != rgb.shape[:2] or live_arr.shape != rgb.shape[:2]:
        return
    rgb[(base_arr >= 100) & (live_arr < 100)] = (220, 38, 38)
    rgb[((base_arr < 230) & (live_arr >= 230)) | (live_arr == 255)] = (246, 250, 252)


def _apply_live_env_tint(rgb: np.ndarray, paths: dict = None):
    p = _resolve_paths(paths)
    if not (os.path.exists(p["LIVE_ENV_PGM"]) and os.path.exists(p["MAP_PGM"])):
        return
    try:
        with Image.open(p["MAP_PGM"]) as bim, Image.open(p["LIVE_ENV_PGM"]) as lim:
            _tint_live_diff(rgb, np.array(bim.convert("L")), np.array(lim.convert("L")))
    except Exception:
        pass


def _load_ir_array(shape: tuple, paths: dict = None):
    p = _resolve_paths(paths)
    if not os.path.exists(p["MAP_IR_PGM"]):
        return None
    with Image.open(p["MAP_IR_PGM"]) as iim:
        ir_arr = np.array(iim.convert("L"))
    return ir_arr if ir_arr.shape == shape else None


def _flood_wall_step(wall_conn: np.ndarray, disp_occ: np.ndarray) -> tuple:
    pw = np.pad(wall_conn, 1, mode="constant", constant_values=False)
    nxt = disp_occ & (
        wall_conn | pw[:-2, 1:-1] | pw[2:, 1:-1] | pw[1:-1, :-2] | pw[1:-1, 2:]
    )
    return nxt, np.array_equal(nxt, wall_conn)


def _detect_leg_mask(nav_arr: np.ndarray, disp_arr: np.ndarray) -> np.ndarray:
    """Detect isolated interior furniture legs on pre-baked and rebuilt maps."""
    disp_occ = disp_arr < 100
    direct = disp_occ & (nav_arr >= 230)
    if np.any(direct):
        return direct
    unk = (nav_arr >= 100) & (nav_arr < 230)
    p = np.pad(unk, 1, mode="constant", constant_values=True)
    adj_unk8 = (
        p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:]
        | p[1:-1, :-2] | p[1:-1, 2:]
        | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:]
    )
    wall_conn, done, step = disp_occ & adj_unk8, False, 0
    while (not done) and step < 16:
        wall_conn, done = _flood_wall_step(wall_conn, disp_occ)
        step += 1
    return disp_occ & (~wall_conn)


def _load_lidar_occ(path: str, shape: tuple):
    if not os.path.exists(path):
        return None
    with Image.open(path) as lim:
        lidar_arr = np.array(lim.convert("L"))
    return (lidar_arr < 100) if lidar_arr.shape == shape else None


def _overlay_legs_from_display(rgb: np.ndarray, nav_arr: np.ndarray, disp_path: str):
    if not os.path.exists(disp_path):
        return
    with Image.open(disp_path) as dim:
        disp_arr = np.array(dim.convert("L"))
    if disp_arr.shape == rgb.shape[:2]:
        rgb[_detect_leg_mask(nav_arr, disp_arr)] = (14, 165, 233)


def _paint_lidar_occ(rgb: np.ndarray, lidar_occ, nav_free, show_lidar: bool, show_legs: bool):
    if not show_lidar or lidar_occ is None:
        return
    rgb[lidar_occ & (~nav_free)] = (29, 78, 216)
    rgb[lidar_occ & nav_free] = (14, 165, 233) if show_legs else (29, 78, 216)


def _overlay_lidar_layer(
    rgb: np.ndarray, nav_arr: np.ndarray, paths: dict = None,
    show_lidar: bool = True, show_legs: bool = True, load_lidar_occ: bool = True,
):
    p = _resolve_paths(paths)
    lidar_occ = _load_lidar_occ(p["MAP_LIDAR_PGM"], rgb.shape[:2]) if (show_lidar or load_lidar_occ) else None
    _paint_lidar_occ(rgb, lidar_occ, nav_arr >= 230, show_lidar, show_legs)
    if show_legs:
        _overlay_legs_from_display(rgb, nav_arr, p["MAP_DISPLAY_PGM"])
    return lidar_occ


def _ir_only_mask(agrees, lidar_occ, has_ref: bool):
    return agrees & (~lidar_occ) if (has_ref and lidar_occ is not None) else agrees


def _paint_ir_both(rgb: np.ndarray, agrees, lidar_occ, show_both: bool):
    if show_both and lidar_occ is not None:
        rgb[agrees & lidar_occ] = (109, 40, 217)


def _paint_ir_only(rgb: np.ndarray, agrees, lidar_occ, show_only: bool, has_ref: bool):
    if show_only:
        rgb[_ir_only_mask(agrees, lidar_occ, has_ref)] = (219, 39, 119)


def _overlay_ir_agreement(
    rgb: np.ndarray, ir_arr, lidar_occ,
    show_both: bool = True, show_only: bool = True, has_lidar_ref: bool = True,
):
    if ir_arr is None or not (show_both or show_only):
        return
    agrees = ir_arr == IR_AGREES
    _paint_ir_both(rgb, agrees, lidar_occ, show_both)
    _paint_ir_only(rgb, agrees, lidar_occ, show_only, has_lidar_ref or show_both)


def _overlay_ir_discrepancies(
    rgb: np.ndarray, ir_arr, show_glass: bool = True, show_low: bool = True, show_recessed: bool = True,
):
    if ir_arr is None:
        return
    if show_glass:
        rgb[ir_arr == IR_PASSTHROUGH_BARRIER] = (20, 184, 166)
    if show_low:
        rgb[ir_arr == IR_CLOSER_LOW] = (234, 88, 12)
    if show_recessed:
        rgb[ir_arr == IR_RECESSED] = (202, 138, 4)


def _apply_discrepancy_and_markers(rgb: np.ndarray, ir_arr, meta, paths: dict, flags: dict):
    g, lo, rc = flags["glass"], flags["low"], flags["recessed"]
    if not (g or lo or rc):
        return
    _overlay_ir_discrepancies(rgb, ir_arr, g, lo, rc)
    if meta:
        _overlay_sensor_markers(rgb, meta, paths=paths, show_glass=g, show_low=lo, show_recessed=rc)


def _render_base_nav_rgb(map_pgm: str) -> tuple:
    if not os.path.exists(map_pgm):
        return np.full((160, 160), 205, dtype=np.uint8), _blank_unknown_rgb()
    with Image.open(map_pgm) as im:
        nav_arr = np.array(im.convert("L"))
    rgb = np.full((*nav_arr.shape, 3), (148, 163, 184), dtype=np.uint8)
    rgb[nav_arr >= 230] = (248, 250, 252)
    rgb[nav_arr < 100] = (71, 85, 105)
    return nav_arr, rgb


def _apply_optional_ir(rgb: np.ndarray, ir_arr, lidar_occ, flags: dict, is_granular: bool):
    if flags["ir_both"] or flags["ir_only"]:
        _overlay_ir_agreement(rgb, ir_arr, lidar_occ, show_both=flags["ir_both"], show_only=flags["ir_only"], has_lidar_ref=(flags["lidar"] or is_granular))


def _need_ir_layer(flags: dict) -> bool:
    return any(flags[k] for k in ("ir_both", "ir_only", "glass", "low", "recessed"))


def _maybe_apply_live_env_tint(rgb: np.ndarray, flags: dict, paths: dict):
    if flags["live_obs"]:
        _apply_live_env_tint(rgb, paths=paths)


def _render_composite_map_png(
    meta: dict = None, show_lidar: bool = True, show_ir: bool = True,
    paths: dict = None, layer_flags: dict = None,
) -> bytes:
    p, is_granular = _resolve_paths(paths), (layer_flags is not None)
    flags = _normalize_layer_flags(show_lidar, show_ir, layer_flags)
    nav_arr, rgb = _render_base_nav_rgb(p["MAP_PGM"])
    need_lidar_ref = flags["lidar"] or flags["ir_both"] or (is_granular and flags["ir_only"])
    lidar_occ = _overlay_lidar_layer(rgb, nav_arr, paths=p, show_lidar=flags["lidar"], show_legs=flags["legs"], load_lidar_occ=need_lidar_ref)
    ir_arr = _load_ir_array(rgb.shape[:2], paths=p) if _need_ir_layer(flags) else None
    _apply_optional_ir(rgb, ir_arr, lidar_occ, flags, is_granular)
    _maybe_apply_live_env_tint(rgb, flags, p)
    _apply_discrepancy_and_markers(rgb, ir_arr, meta, p, flags)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _apply_fallback_composite_overlays(rgb: np.ndarray, meta, show_lidar: bool, show_ir: bool, paths: dict, layer_flags):
    flags = _normalize_layer_flags(show_lidar, show_ir, layer_flags)
    if flags["live_obs"]:
        _apply_live_env_tint(rgb, paths=paths)
    if meta:
        _overlay_sensor_markers(rgb, meta, paths=paths, show_glass=flags["glass"], show_low=flags["low"], show_recessed=flags["recessed"])


def _render_layer_fallback_png(layer: str, meta, show_lidar: bool, show_ir: bool, p: dict, layer_flags) -> bytes:
    src = _pick_layer_pgm(layer, paths=p)
    if not os.path.exists(src):
        return _blank_unknown_png()
    buf = io.BytesIO()
    with Image.open(src) as im:
        rgb = np.array(im.convert("RGB"))
    if layer == "composite":
        _apply_fallback_composite_overlays(rgb, meta, show_lidar, show_ir, p, layer_flags)
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _render_static_map_png(
    layer: str = "composite", meta: dict = None, show_lidar: bool = True, show_ir: bool = True,
    paths: dict = None, layer_flags: dict = None,
) -> bytes:
    p = _resolve_paths(paths)
    if layer == "ir":
        return _render_ir_layer_png(paths=p)
    if layer == "composite" and os.path.exists(p["MAP_PGM"]):
        return _render_composite_map_png(meta=meta, show_lidar=show_lidar, show_ir=show_ir, paths=p, layer_flags=layer_flags)
    return _render_layer_fallback_png(layer, meta, show_lidar, show_ir, p, layer_flags)
