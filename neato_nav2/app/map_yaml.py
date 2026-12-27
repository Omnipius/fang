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


def _strip_yaml_comment(raw_val: str) -> str:
    if raw_val[:1] in ('"', "'"):
        return raw_val.strip()
    return raw_val.split("#", 1)[0].strip()


def _invoke_yaml_handler(handler, meta: dict, raw_val: str) -> None:
    try:
        handler(meta, _strip_yaml_comment(raw_val))
    except (ValueError, TypeError):
        return


def _apply_line(meta: dict, line: str) -> None:
    if ":" not in line or line.lstrip().startswith("#"):
        return
    key, raw_val = (p.strip() for p in line.split(":", 1))
    handler = _LINE_HANDLERS.get(key)
    if handler is not None:
        _invoke_yaml_handler(handler, meta, raw_val)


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


def _load_gray_array(pgm_path: str):
    from PIL import Image
    with open(pgm_path, "rb") as fp, Image.open(fp) as im:
        return np.array(im.convert("L"), dtype=np.uint8)


def _interior_has_walls_or_variance(arr: np.ndarray) -> bool:
    inner = arr[1:-1, 1:-1]
    if inner.size == 0 or np.any(inner < 100):
        return True
    return bool(np.unique(inner).size > 1)


def is_placeholder_map(pgm_path: str, yaml_path: str = None) -> bool:
    """Return True when pgm_path is missing or matches the shipped blank 160x160 box."""
    if not (pgm_path and os.path.isfile(pgm_path)):
        return True
    try:
        arr = _load_gray_array(pgm_path)
    except Exception:
        return True
    if arr.shape != (160, 160):
        return False
    return not _interior_has_walls_or_variance(arr)


def _to_trinary_u8(arr: np.ndarray, meta: dict) -> np.ndarray:
    occ, free = classify_pgm_occ_free(arr, meta)
    out = np.full(arr.shape, 205, dtype=np.uint8)
    out[free] = 254
    out[occ] = 0
    return out


def _rotated_world_bounds(h: int, w: int, res: float, ox: float, oy: float, yaw: float) -> tuple:
    ct, st = math.cos(yaw), math.sin(yaw)
    corners = [(0.0, 0.0), (w * res, 0.0), (0.0, h * res), (w * res, h * res)]
    wxs = [ox + lx * ct - ly * st for lx, ly in corners]
    wys = [oy + lx * st + ly * ct for lx, ly in corners]
    return min(wxs), min(wys), max(wxs), max(wys)


def _rotate_trinary_grid(tri: np.ndarray, meta: dict) -> tuple:
    res = float(meta.get("resolution", 0.05))
    ox, oy = float(meta["origin"][0]), float(meta["origin"][1])
    yaw = float(meta.get("origin_yaw", 0.0))
    h, w = tri.shape
    min_x, min_y, max_x, max_y = _rotated_world_bounds(h, w, res, ox, oy, yaw)
    nw = max(1, int(math.ceil((max_x - min_x) / res)))
    nh = max(1, int(math.ceil((max_y - min_y) / res)))
    rr, cc = np.mgrid[0:nh, 0:nw]
    wx = min_x + cc * res
    wy = min_y + (nh - 1 - rr) * res
    ct, st = math.cos(-yaw), math.sin(-yaw)
    lx = (wx - ox) * ct - (wy - oy) * st
    ly = (wx - ox) * st + (wy - oy) * ct
    sc = np.rint(lx / res).astype(np.int32)
    sr = h - 1 - np.rint(ly / res).astype(np.int32)
    valid = (sr >= 0) & (sr < h) & (sc >= 0) & (sc < w)
    out = np.full((nh, nw), 205, dtype=np.uint8)
    out[valid] = tri[sr[valid], sc[valid]]
    return out, min_x, min_y


def _write_canonical_map(pgm_path: str, yaml_path: str, tri: np.ndarray, meta: dict, ox: float, oy: float) -> None:
    from PIL import Image
    tmp_p = f"{pgm_path}.tmp.{os.getpid()}.pgm"
    Image.fromarray(tri, mode="L").save(tmp_p, format="PPM")
    os.replace(tmp_p, pgm_path)
    img_name = os.path.basename(pgm_path)
    res = float(meta.get("resolution", 0.05))
    yaml_txt = (
        f"image: {img_name}\nmode: trinary\nresolution: {res}\n"
        f"origin: [{ox:.4f}, {oy:.4f}, 0.0]\nnegate: 0\n"
        f"occupied_thresh: 0.65\nfree_thresh: 0.196\n"
    )
    tmp_y = f"{yaml_path}.tmp.{os.getpid()}"
    with open(tmp_y, "w", encoding="utf-8", newline="\n") as fp:
        fp.write(yaml_txt)
    os.replace(tmp_y, yaml_path)


def _map_files_exist(pgm_path: str, yaml_path: str) -> bool:
    return bool(pgm_path and yaml_path and os.path.isfile(pgm_path) and os.path.isfile(yaml_path))


def _meta_needs_normalize(meta: dict) -> bool:
    return not (_is_standard_trinary(meta) and abs(float(meta.get("origin_yaw", 0.0))) <= 1e-4)


def _refresh_normalized_companions(pgm_path: str) -> None:
    d = os.path.dirname(pgm_path) or "."
    for name in ("map_display.pgm", "map_lidar.pgm", "map_lidar.yaml", "map_ir.pgm", "map_ir.yaml"):
        p = os.path.join(d, name)
        if os.path.isfile(p):
            os.remove(p)
    raw_p = os.path.join(d, "map.raw.pgm")
    if os.path.isfile(raw_p):
        import shutil
        shutil.copy2(pgm_path, raw_p)


def _replace_image_lines(lines: list, pgm_name: str) -> list:
    idx = next((i for i, ln in enumerate(lines) if ":" in ln and ln.split(":", 1)[0].strip() == "image"), -1)
    if idx >= 0:
        return [*lines[:idx], f"image: {pgm_name}", *lines[idx + 1:]]
    return [f"image: {pgm_name}", *lines]


def _write_yaml_lines(yaml_path: str, lines: list) -> None:
    tmp_y = f"{yaml_path}.tmp.{os.getpid()}"
    with open(tmp_y, "w", encoding="utf-8", newline="\n") as fp:
        fp.write("\n".join(lines) + "\n")
    os.replace(tmp_y, yaml_path)


def _sync_yaml_image_if_needed(pgm_path: str, yaml_path: str) -> bool:
    with open(yaml_path, "r", encoding="utf-8") as fp:
        lines = fp.read().splitlines()
    out = _replace_image_lines(lines, os.path.basename(pgm_path))
    if out == lines:
        return False
    _write_yaml_lines(yaml_path, out)
    return True


def normalize_ros_map(pgm_path: str, yaml_path: str) -> bool:
    """Bake non-zero origin yaw, negate, or custom thresholds into canonical trinary PGM/YAML."""
    if not _map_files_exist(pgm_path, yaml_path):
        return False
    meta = parse_map_yaml(yaml_path)
    if not _meta_needs_normalize(meta):
        return _sync_yaml_image_if_needed(pgm_path, yaml_path)
    tri = _to_trinary_u8(_load_gray_array(pgm_path), meta)
    ox, oy = float(meta["origin"][0]), float(meta["origin"][1])
    if abs(float(meta.get("origin_yaw", 0.0))) > 1e-4:
        tri, ox, oy = _rotate_trinary_grid(tri, meta)
    _write_canonical_map(pgm_path, yaml_path, tri, meta, ox, oy)
    _refresh_normalized_companions(pgm_path)
    return True
