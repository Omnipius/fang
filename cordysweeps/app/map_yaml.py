# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Full ROS map_server YAML metadata parser and occupancy threshold classifier."""

import json
import logging
import math
import os

import numpy as np

from map_yaml_helpers import (  # noqa: F401
    _directive_kind, _doc_base_indent, _doc_body_idx, _doc_is_flow_mapping,
    _doc_start_kind, _double_quote_step, _find_image_line_idx, _find_quoted_end,
    _first_doc_line_idx, _first_doc_lines, _flow_mapping_state, _format_yaml_image, _insert_image_by_doc,
    _is_image_line, _is_top_level_kv, _is_wrapped, _last_directive_idx,
    _parse_flow_mapping_items, _multiline_quote_mask, _replace_image_lines, _single_quote_step, _split_yaml_kv, _split_yaml_lines,
    _copy_raw_backup_to_mirror, _strip_flow_comments, _strip_yaml_comment, _strip_yaml_props, _unescape_double, _unquote_key, _unquote_raw, _unquote_scalar,
)

DEFAULT_MAP_META = {
    "image": "map.pgm", "mode": "trinary", "resolution": 0.05,
    "origin": [-4.0, -4.0, 0.0], "origin_yaw": 0.0,
    "negate": 0, "occupied_thresh": 0.65, "free_thresh": 0.196,
}


def _parse_float_token(tok: str) -> float:
    clean = _unquote_scalar(_strip_yaml_props(tok).strip()).strip()
    if not clean: raise ValueError("empty list item")
    return float(clean)


def _parse_float_list(inner: str) -> list:
    stripped = inner.strip()
    if not stripped: return []
    if stripped.endswith(","):
        stripped = stripped[:-1].rstrip()
        if not stripped:
            raise ValueError("empty list item")
    from map_yaml_scalars import split_flow_list_items
    return [_parse_float_token(tok) for tok in split_flow_list_items(stripped)]


def _parse_origin_nums(raw_val: str) -> list:
    s = str(raw_val).strip()
    if not (s.startswith("[") and s.endswith("]")):
        return []
    vals = _parse_float_list(s[1:-1])
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("non-finite origin")
    return vals


def _apply_origin_value(meta: dict, raw_val: str) -> None:
    vals = _parse_origin_nums(raw_val)
    if len(vals) < 2:
        return
    ox, oy = vals[0], vals[1]
    oyaw = vals[2] if len(vals) >= 3 else 0.0
    meta["origin"] = [ox, oy, oyaw]
    meta["origin_yaw"] = oyaw


def _float_in_bounds(key: str, val: float) -> bool:
    if key == "resolution": return val > 0.0
    return (0.0 <= val <= 1.0) if key in ("occupied_thresh", "free_thresh") else True


def _apply_float_field(meta: dict, key: str, raw_val: str) -> None:
    val = float(_unquote_scalar(raw_val))
    if not math.isfinite(val) or not _float_in_bounds(key, val):
        return
    meta[key] = val


def _negate_from_float(clean: str) -> int:
    fv = float(clean)
    return int(fv) if (math.isfinite(fv) and fv.is_integer() and abs(fv) <= 1.0) else -1
def _parse_negate_num(clean: str, raw_val: str) -> int:
    try: iv = int(clean, 0)
    except ValueError: iv = _negate_from_float(clean)
    if iv not in (0, 1): raise ValueError(f"Invalid negate value: {raw_val!r}")
    return iv


def _parse_negate_val(raw_val: str) -> int:
    clean = _unquote_scalar(raw_val)
    low = clean.lower()
    if low in ("true", "yes", "on", "y"):
        return 1
    if low in ("false", "no", "off", "n"):
        return 0
    return _parse_negate_num(clean, raw_val)


_LINE_HANDLERS = {
    "origin": _apply_origin_value,
    "resolution": lambda m, v: _apply_float_field(m, "resolution", v),
    "occupied_thresh": lambda m, v: _apply_float_field(m, "occupied_thresh", v),
    "free_thresh": lambda m, v: _apply_float_field(m, "free_thresh", v),
    "negate": lambda m, v: m.__setitem__("negate", _parse_negate_val(v)),
    "image": lambda m, v: m.__setitem__("image", _unquote_raw(v, strip_inner=False)),
    "mode": lambda m, v: m.__setitem__("mode", _unquote_scalar(v)),
}


def _invoke_yaml_handler(handler, meta: dict, raw_val: str) -> None:
    try:
        handler(meta, _strip_yaml_props(_strip_yaml_comment(raw_val)))
    except (ValueError, TypeError, OverflowError):
        return


def _apply_line(meta: dict, line: str, base_indent: str = "") -> None:
    if not _is_top_level_kv(line, base_indent):
        return
    kv = _split_yaml_kv(line[len(base_indent):])
    if kv is None:
        return
    handler = _LINE_HANDLERS.get(_unquote_key(_strip_yaml_props(kv[0])))
    if handler is not None:
        _invoke_yaml_handler(handler, meta, kv[1])


def _origin_seq_valid(seq) -> bool:
    return bool(seq) and len(seq) >= 2 and all(math.isfinite(v) for v in seq)


def _commit_origin_seq(meta: dict, seq) -> None:
    if not isinstance(seq, list) or not _origin_seq_valid(seq):
        return
    oyaw = seq[2] if len(seq) >= 3 else 0.0
    meta["origin"] = [seq[0], seq[1], oyaw]
    meta["origin_yaw"] = oyaw


def _parse_seq_item(stripped: str):
    try:
        return float(_unquote_scalar(_strip_yaml_props(_strip_yaml_comment(stripped[1:].strip()))))
    except (ValueError, TypeError, OverflowError):
        return None


def _is_origin_header(line: str, base_indent: str = "") -> bool:
    if not _is_top_level_kv(line, base_indent):
        return False
    kv = _split_yaml_kv(line[len(base_indent):])
    return kv is not None and _unquote_key(_strip_yaml_props(kv[0])) == "origin" and not _strip_yaml_props(_strip_yaml_comment(kv[1]))


def _origin_flow_prefix(line: str, base_indent: str = ""):
    from map_yaml_scalars import origin_flow_prefix
    return origin_flow_prefix(line, base_indent, _is_top_level_kv, _split_yaml_kv, _unquote_key, _strip_flow_comments, _strip_yaml_props)


def _is_seq_item_line(s: str) -> bool: return s.startswith("-") and (len(s) == 1 or s[1].isspace())
def _append_seq_item(seq: list, s: str):
    val = _parse_seq_item(s)
    return (seq + [val], True) if val is not None else (None, True)


def _step_origin_list(meta: dict, seq: list, s: str):
    clean = _strip_yaml_props(_strip_yaml_comment(s)).strip()
    if not clean: return seq, True
    if not seq and clean.startswith("["):
        from map_yaml_scalars import step_origin_standalone_flow
        return step_origin_standalone_flow(meta, s, _strip_flow_comments, _strip_yaml_props, _apply_origin_value)
    if _is_seq_item_line(s): return _append_seq_item(seq, s)
    _commit_origin_seq(meta, seq)
    return None, False


def _step_origin_seq(meta: dict, seq, line: str):
    if isinstance(seq, str):
        from map_yaml_scalars import step_origin_flow
        return step_origin_flow(meta, seq, line, _strip_flow_comments, _apply_origin_value, _strip_yaml_props)
    s = line.strip()
    if not s or s.startswith("#"):
        return seq, True
    return _step_origin_list(meta, seq, s)


def _validate_thresh_pair(meta: dict) -> None:
    if meta["free_thresh"] >= meta["occupied_thresh"]:
        meta["occupied_thresh"] = DEFAULT_MAP_META["occupied_thresh"]
        meta["free_thresh"] = DEFAULT_MAP_META["free_thresh"]


def _process_yaml_line(meta: dict, seq, line: str, base_indent: str = ""):
    if seq is not None:
        seq, consumed = _step_origin_seq(meta, seq, line)
        if consumed:
            return seq
    flow_pfx = _origin_flow_prefix(line, base_indent)
    if flow_pfx is not None:
        return flow_pfx
    if _is_origin_header(line, base_indent):
        return []
    _apply_line(meta, line, base_indent)
    return None


def _apply_flow_items(meta: dict, flow_items: list) -> None:
    from map_yaml_scalars import fold_flow_scalar
    for key, raw_val in flow_items:
        handler = _LINE_HANDLERS.get(_unquote_key(_strip_yaml_props(key)))
        if handler is not None:
            _invoke_yaml_handler(handler, meta, fold_flow_scalar(raw_val, _strip_yaml_props))


def _parse_doc_lines(meta: dict, doc_lines: list, base_indent: str) -> None:
    from map_yaml_scalars import fold_quoted_doc_lines
    seq = None
    for line in fold_quoted_doc_lines(doc_lines, _multiline_quote_mask(doc_lines, base_indent), base_indent, _split_yaml_kv, _find_quoted_end):
        seq = _process_yaml_line(meta, seq, line, base_indent)
    _commit_origin_seq(meta, seq)
    _validate_thresh_pair(meta)


def parse_map_yaml(yaml_path: str) -> dict:
    """Parse ROS map.yaml including origin[2] yaw, negate, occupied_thresh, and free_thresh."""
    meta = dict(DEFAULT_MAP_META)
    meta["origin"] = list(DEFAULT_MAP_META["origin"])
    if not (yaml_path and os.path.isfile(yaml_path)):
        return meta
    with open(yaml_path, "r", encoding="utf-8-sig") as fp:
        lines = _split_yaml_lines(fp.read())
    is_flow, flow_items = _flow_mapping_state(lines)
    if is_flow:
        return _finish_flow_meta(meta, flow_items, yaml_path)
    doc_lines, _body_i, _dk, base_indent = _first_doc_lines(lines)
    _parse_doc_lines(meta, doc_lines, base_indent)
    return meta


def _finish_flow_meta(meta: dict, flow_items, yaml_path: str) -> dict:
    if flow_items is None:
        logging.getLogger("map_yaml").warning("Malformed YAML flow mapping in %s", yaml_path)
        return meta
    _apply_flow_items(meta, flow_items)
    _validate_thresh_pair(meta)
    return meta


def _map_mode(meta: dict) -> str:
    return str((meta or {}).get("mode", "trinary")).strip().lower() or "trinary"


def _is_standard_trinary(meta: dict) -> bool:
    if _map_mode(meta) != "trinary":
        return False
    neg = int(meta.get("negate", 0))
    occ_th = float(meta.get("occupied_thresh", 0.65))
    free_th = float(meta.get("free_thresh", 0.196))
    return neg == 0 and math.isclose(occ_th, 0.65, abs_tol=1e-3) and math.isclose(free_th, 0.196, abs_tol=1e-3)


def _classify_non_trinary(arr: np.ndarray, meta: dict, mode: str) -> tuple:
    neg = int(meta.get("negate", 0))
    occ_th = float(meta.get("occupied_thresh", 0.65))
    free_th = float(meta.get("free_thresh", 0.196))
    if mode == "raw":
        valid = arr <= 100
        p_occ = arr.astype(np.float32) / 100.0
        return (valid & (p_occ > occ_th)), (valid & (p_occ < free_th))
    if mode == "scale":
        valid = arr != 255
        norm = arr.astype(np.float32) / 254.0
        p_occ = norm if neg else (1.0 - norm)
        return (valid & (p_occ > occ_th)), (valid & (p_occ < free_th))
    norm = arr.astype(np.float32) / 255.0
    p_occ = norm if neg else (1.0 - norm)
    return (p_occ > occ_th), (p_occ < free_th)


def classify_pgm_occ_free(arr: np.ndarray, meta: dict) -> tuple:
    """Classify grayscale PGM pixels into (occ_mask, free_mask) honoring mode, negate, and thresholds."""
    m = meta or {}
    if _is_standard_trinary(m):
        return (arr < 100), (arr >= 230)
    return _classify_non_trinary(arr, m, _map_mode(m))


def _load_gray_array(pgm_path: str):
    from PIL import Image
    with open(pgm_path, "rb") as fp, Image.open(fp) as im:
        return np.array(im.convert("L"), dtype=np.uint8)


def _interior_has_walls_or_variance(arr: np.ndarray) -> bool:
    inner = arr[2:-2, 2:-2]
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
    res = max(1e-4, float(meta.get("resolution", 0.05)))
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


def _format_canonical_yaml(img_name: str, meta: dict, ox: float, oy: float) -> str:
    res = float(meta.get("resolution", 0.05))
    return (
        f"image: {_format_yaml_image(img_name)}\nmode: {_map_mode(meta)}\nresolution: {res}\n"
        f"origin: [{ox:.4f}, {oy:.4f}, 0.0]\nnegate: {int(meta.get('negate', 0))}\n"
        f"occupied_thresh: {float(meta.get('occupied_thresh', 0.65))}\n"
        f"free_thresh: {float(meta.get('free_thresh', 0.196))}\n"
    )
def _write_canonical_yaml(yaml_path: str, img_name: str, meta: dict, ox: float, oy: float) -> None:
    from web.atomic_io import atomic_write_text
    atomic_write_text(yaml_path, _format_canonical_yaml(img_name, meta, ox, oy))
def _write_canonical_map(pgm_path: str, yaml_path: str, tri: np.ndarray, meta: dict, ox: float, oy: float) -> None:
    from PIL import Image
    from web.atomic_io import atomic_write_pgm_yaml_pair
    canon_meta = {**meta, "mode": "trinary", "negate": 0, "occupied_thresh": 0.65, "free_thresh": 0.196}
    yaml_txt = _format_canonical_yaml(os.path.basename(pgm_path), canon_meta, ox, oy)
    atomic_write_pgm_yaml_pair(pgm_path, Image.fromarray(tri, mode="L"), yaml_path, yaml_txt)


def _map_files_exist(pgm_path: str, yaml_path: str) -> bool:
    return bool(pgm_path and yaml_path and os.path.isfile(pgm_path) and os.path.isfile(yaml_path))


def _meta_needs_normalize(meta: dict) -> bool:
    return not (_is_standard_trinary(meta) and abs(float(meta.get("origin_yaw", 0.0))) <= 1e-4)


_STALE_NORM_COMPANIONS = (
    "map_display.pgm", "map_lidar.pgm", "map_lidar.yaml", "map_ir.pgm", "map_ir.yaml",
    "map_aux.npz", "map_live_plan.pgm", "map_live_plan.yaml", "live_env_delta.npy",
    "furniture_outlines.json", "map.posegraph", "map.data",
)
_STALE_MIRROR_COMPANIONS = (
    "map_display.pgm", "map_lidar.pgm", "map_lidar.yaml", "map_ir.pgm", "map_ir.yaml",
    "map_aux.npz", "furniture_outlines.json", "map.posegraph", "map.data",
)


def _remove_quiet(path: str) -> None:
    try:
        if os.path.isfile(path): os.remove(path)
    except OSError: pass
def _write_empty_outlines_local(maps_dir: str) -> None:
    from web.atomic_io import atomic_write_text
    try: atomic_write_text(os.path.join(maps_dir, "furniture_outlines.json"), "[]\n")
    except OSError: pass
def _remove_rotated_dock(d: str, rotated: bool) -> None:
    if not rotated: return
    _remove_quiet(os.path.join(d, "dock_calibration.json"))
    if os.path.basename(os.path.abspath(d)) == "maps":
        _remove_quiet(os.path.join(os.path.dirname(os.path.abspath(d)), "dock_calibration.json"))
def _refresh_normalized_companions(pgm_path: str, rotated: bool = False) -> None:
    from web.atomic_io import atomic_copy_file
    d = os.path.dirname(pgm_path) or "."
    for name in (*_STALE_NORM_COMPANIONS, *(("sensor_features.json", "last_pose.json") if rotated else ())): _remove_quiet(os.path.join(d, name))
    _remove_rotated_dock(d, rotated); _write_empty_outlines_local(d)
    raw_p = os.path.join(d, "map.raw.pgm")
    if os.path.isfile(raw_p): atomic_copy_file(pgm_path, raw_p)


def _copy_and_prune_mirror(maps_dir: str, mir: str, pgm_path: str, yaml_path: str, rotated: bool = False) -> None:
    from web.paths import write_mirror_hash
    from web.routes_map_helpers import mirror_map_pair_atomic
    if not mirror_map_pair_atomic(pgm_path, yaml_path, mir): return
    for name in (*_STALE_MIRROR_COMPANIONS, *(("sensor_features.json", "dock_calibration.json") if rotated else ())):
        _remove_quiet(os.path.join(mir, name))
    _copy_raw_backup_to_mirror(maps_dir, mir, pgm_path); write_mirror_hash(maps_dir, mir)


def _usable_mirror_dir(mir: str, maps_dir: str) -> str:
    from web.atomic_io import same_dir
    return mir if (mir and os.path.isdir(mir) and not same_dir(mir, maps_dir)) else ""
def _active_mirror_dir_for(maps_dir: str) -> str:
    from web.atomic_io import same_dir
    from web.paths import active_paths, ha_floor_mirror_dir, ha_mirror_root_available
    if not same_dir(maps_dir, active_paths()["maps_dir"]) or not ha_mirror_root_available()[0]: return ""
    return _usable_mirror_dir(ha_floor_mirror_dir(), maps_dir)


def _sync_normalized_to_mirror(pgm_path: str, yaml_path: str, rotated: bool = False) -> None:
    maps_dir = os.path.dirname(os.path.abspath(pgm_path))
    mir = _active_mirror_dir_for(maps_dir)
    if not mir:
        return
    try:
        _copy_and_prune_mirror(maps_dir, mir, pgm_path, yaml_path, rotated=rotated)
    except OSError:
        pass


def _write_yaml_lines(yaml_path: str, lines: list) -> None:
    from web.atomic_io import atomic_write_text
    atomic_write_text(yaml_path, "\n".join(lines) + "\n")


def _flow_has_exact_image(flow_items: list, img_name: str) -> bool:
    from map_yaml_scalars import fold_flow_scalar
    vals = [_unquote_raw(_strip_yaml_props(fold_flow_scalar(rv, _strip_yaml_props)), strip_inner=False) for rk, rv in flow_items if _unquote_key(_strip_yaml_props(rk)) == "image"]
    return bool(vals) and vals[-1] == img_name


def _sync_flow_yaml_image(yaml_path: str, img_name: str, flow_items, meta) -> bool:
    if flow_items is None:
        logging.getLogger("map_yaml").warning("Skipping image sync for malformed YAML flow mapping in %s", yaml_path)
        return False
    if meta is None or _flow_has_exact_image(flow_items, img_name):
        return False
    _write_canonical_yaml(yaml_path, img_name, meta, float(meta["origin"][0]), float(meta["origin"][1]))
    return True


def _sync_yaml_image_if_needed(pgm_path: str, yaml_path: str, meta: dict = None) -> bool:
    with open(yaml_path, "r", encoding="utf-8-sig") as fp:
        lines = _split_yaml_lines(fp.read())
    img_name = os.path.basename(pgm_path)
    is_flow, flow_items = _flow_mapping_state(lines)
    if is_flow:
        return _sync_flow_yaml_image(yaml_path, img_name, flow_items, meta)
    out = _replace_image_lines(lines, img_name)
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
        return _sync_yaml_image_if_needed(pgm_path, yaml_path, meta)
    tri = _to_trinary_u8(_load_gray_array(pgm_path), meta)
    ox, oy = float(meta["origin"][0]), float(meta["origin"][1])
    rotated = abs(float(meta.get("origin_yaw", 0.0))) > 1e-4
    if rotated:
        tri, ox, oy = _rotate_trinary_grid(tri, meta)
    _write_canonical_map(pgm_path, yaml_path, tri, meta, ox, oy)
    if os.path.basename(pgm_path).lower() == "map.pgm":
        _refresh_normalized_companions(pgm_path, rotated=rotated)
        _sync_normalized_to_mirror(pgm_path, yaml_path, rotated=rotated)
    return True
