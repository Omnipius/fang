# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Full ROS map_server YAML metadata parser and occupancy threshold classifier."""

import json
import math
import os
import re

import numpy as np

DEFAULT_MAP_META = {
    "image": "map.pgm", "mode": "trinary", "resolution": 0.05,
    "origin": [-4.0, -4.0, 0.0], "origin_yaw": 0.0,
    "negate": 0, "occupied_thresh": 0.65, "free_thresh": 0.196,
}


def _unescape_double(s: str) -> str: return s.replace('\\"', '"').replace("\\\\", "\\")
def _is_wrapped(s: str, q: str) -> bool: return len(s) >= 2 and s[0] == q and s[-1] == q


def _unquote_scalar(raw_val: str) -> str:
    s = str(raw_val).strip()
    if _is_wrapped(s, "'"):
        return s[1:-1].replace("''", "'").strip()
    if _is_wrapped(s, '"'):
        return _unescape_double(s[1:-1]).strip()
    return s


def _parse_float_token(tok: str) -> float:
    clean = tok.strip()
    if not clean:
        raise ValueError("empty list item")
    return float(clean)


def _parse_float_list(inner: str) -> list:
    if not inner.strip():
        return []
    return [_parse_float_token(tok) for tok in inner.split(",")]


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


def _parse_negate_val(raw_val: str) -> int:
    clean = _unquote_scalar(raw_val)
    low = clean.lower()
    if low in ("true", "yes", "on"):
        return 1
    if low in ("false", "no", "off"):
        return 0
    return 1 if int(float(clean)) else 0


_LINE_HANDLERS = {
    "origin": _apply_origin_value,
    "resolution": lambda m, v: _apply_float_field(m, "resolution", v),
    "occupied_thresh": lambda m, v: _apply_float_field(m, "occupied_thresh", v),
    "free_thresh": lambda m, v: _apply_float_field(m, "free_thresh", v),
    "negate": lambda m, v: m.__setitem__("negate", _parse_negate_val(v)),
    "image": lambda m, v: m.__setitem__("image", _unquote_scalar(v)),
    "mode": lambda m, v: m.__setitem__("mode", _unquote_scalar(v)),
}


def _single_quote_step(raw_val: str, i: int, n: int) -> tuple:
    if raw_val[i] != "'": return i + 1, False
    return (i + 2, False) if (i + 1 < n and raw_val[i + 1] == "'") else (i, True)


def _double_quote_step(raw_val: str, i: int) -> tuple:
    ch = raw_val[i]
    if ch == "\\": return i + 2, False
    return (i, True) if ch == '"' else (i + 1, False)


def _find_quoted_end(raw_val: str, q: str) -> int:
    i, n = 1, len(raw_val)
    while i < n:
        i, done = _double_quote_step(raw_val, i) if q == '"' else _single_quote_step(raw_val, i, n)
        if done:
            return i
    return -1


def _strip_yaml_comment(raw_val: str) -> str:
    if raw_val[:1] in ('"', "'"):
        end = _find_quoted_end(raw_val, raw_val[0])
        return raw_val[: end + 1] if end > 0 else raw_val.strip()
    return re.split(r"(?:^|\s)#", raw_val, maxsplit=1)[0].strip()


def _invoke_yaml_handler(handler, meta: dict, raw_val: str) -> None:
    try:
        handler(meta, _strip_yaml_comment(raw_val))
    except (ValueError, TypeError):
        return


def _is_top_level_kv(line: str) -> bool:
    return bool(line) and not line[0].isspace() and not line.startswith("#") and ":" in line
def _apply_line(meta: dict, line: str) -> None:
    if not _is_top_level_kv(line): return
    key, raw_val = (p.strip() for p in line.split(":", 1))
    handler = _LINE_HANDLERS.get(_unquote_scalar(key))
    if handler is not None: _invoke_yaml_handler(handler, meta, raw_val)


def _origin_seq_valid(seq) -> bool:
    return bool(seq) and len(seq) >= 2 and all(math.isfinite(v) for v in seq)


def _commit_origin_seq(meta: dict, seq) -> None:
    if not _origin_seq_valid(seq):
        return
    oyaw = seq[2] if len(seq) >= 3 else 0.0
    meta["origin"] = [seq[0], seq[1], oyaw]
    meta["origin_yaw"] = oyaw


def _parse_seq_item(stripped: str):
    try:
        return float(_unquote_scalar(_strip_yaml_comment(stripped[1:].strip())))
    except (ValueError, TypeError):
        return None


def _is_origin_header(line: str) -> bool:
    if not _is_top_level_kv(line): return False
    key, raw_val = (p.strip() for p in line.split(":", 1))
    return _unquote_scalar(key) == "origin" and not _strip_yaml_comment(raw_val)


def _is_seq_item_line(s: str) -> bool: return s.startswith("-") and (len(s) == 1 or s[1].isspace())
def _append_seq_item(seq: list, s: str):
    val = _parse_seq_item(s)
    return (seq + [val], True) if val is not None else (None, True)


def _step_origin_seq(meta: dict, seq: list, line: str):
    s = line.strip()
    if not s or s.startswith("#"):
        return seq, True
    if _is_seq_item_line(s):
        return _append_seq_item(seq, s)
    _commit_origin_seq(meta, seq)
    return None, False


def _validate_thresh_pair(meta: dict) -> None:
    if meta["free_thresh"] >= meta["occupied_thresh"]:
        meta["occupied_thresh"] = DEFAULT_MAP_META["occupied_thresh"]
        meta["free_thresh"] = DEFAULT_MAP_META["free_thresh"]


def _process_yaml_line(meta: dict, seq, line: str):
    if seq is not None:
        seq, consumed = _step_origin_seq(meta, seq, line)
        if consumed:
            return seq
    if _is_origin_header(line):
        return []
    _apply_line(meta, line)
    return None


def parse_map_yaml(yaml_path: str) -> dict:
    """Parse ROS map.yaml including origin[2] yaw, negate, occupied_thresh, and free_thresh."""
    meta = dict(DEFAULT_MAP_META)
    meta["origin"] = list(DEFAULT_MAP_META["origin"])
    if not (yaml_path and os.path.isfile(yaml_path)):
        return meta
    seq = None
    with open(yaml_path, "r", encoding="utf-8-sig") as fp:
        for line in fp:
            seq = _process_yaml_line(meta, seq, line)
    _commit_origin_seq(meta, seq)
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
        if os.path.isfile(path):
            os.remove(path)
    except OSError:
        pass


def _write_empty_outlines_local(maps_dir: str) -> None:
    out_p = os.path.join(maps_dir, "furniture_outlines.json")
    tmp = f"{out_p}.tmp.{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fp:
            fp.write("[]\n")
        os.replace(tmp, out_p)
    except OSError:
        _remove_quiet(tmp)


def _refresh_normalized_companions(pgm_path: str) -> None:
    d = os.path.dirname(pgm_path) or "."
    for name in _STALE_NORM_COMPANIONS:
        _remove_quiet(os.path.join(d, name))
    _write_empty_outlines_local(d)
    raw_p = os.path.join(d, "map.raw.pgm")
    if os.path.isfile(raw_p):
        import shutil
        shutil.copy2(pgm_path, raw_p)


def _copy_and_prune_mirror(maps_dir: str, mir: str, pgm_path: str, yaml_path: str) -> None:
    import shutil
    from web.paths import write_mirror_hash
    for src in (pgm_path, yaml_path):
        dst = os.path.join(mir, os.path.basename(src))
        tmp = f"{dst}.tmp.{os.getpid()}"
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    for name in _STALE_MIRROR_COMPANIONS:
        _remove_quiet(os.path.join(mir, name))
    write_mirror_hash(maps_dir, mir)


def _active_mirror_dir_for(maps_dir: str) -> str:
    from web.paths import active_paths, ha_floor_mirror_dir, ha_mirror_root_available
    if maps_dir != os.path.abspath(active_paths()["maps_dir"]) or not ha_mirror_root_available()[0]:
        return ""
    mir = ha_floor_mirror_dir()
    return mir if (mir and os.path.isdir(mir)) else ""


def _sync_normalized_to_mirror(pgm_path: str, yaml_path: str) -> None:
    maps_dir = os.path.dirname(os.path.abspath(pgm_path))
    mir = _active_mirror_dir_for(maps_dir)
    if not mir:
        return
    try:
        _copy_and_prune_mirror(maps_dir, mir, pgm_path, yaml_path)
    except OSError:
        pass


def _is_image_line(ln: str) -> bool:
    return _is_top_level_kv(ln) and _unquote_scalar(ln.split(":", 1)[0]) == "image"
def _find_image_line_idx(lines: list) -> int:
    return next((i for i, ln in enumerate(lines) if _is_image_line(ln)), -1)


def _directive_kind(ln: str) -> str:
    s = ln.strip()
    if not s or s.startswith("#"):
        return "skip"
    return "dir" if s.startswith("%") else "body"


def _last_directive_idx(lines: list) -> int:
    last = -1
    for i, ln in enumerate(lines):
        kind = _directive_kind(ln)
        if kind == "body":
            break
        if kind == "dir":
            last = i
    return last


def _first_doc_line_idx(lines: list, start_idx: int = 0) -> int:
    for i in range(start_idx, len(lines)):
        s = lines[i].strip()
        if s and not s.startswith("#"):
            return i
    return -1


def _doc_start_kind(ln: str) -> str:
    s = ln.lstrip()
    if not s.startswith("---"): return ""
    rest = s[3:].strip()
    return "bare" if (not rest or rest.startswith("#")) else "flow"
def _insert_image_by_doc(lines: list, pgm_name: str, dir_i: int) -> list:
    doc_i = _first_doc_line_idx(lines, dir_i + 1)
    dk = _doc_start_kind(lines[doc_i]) if doc_i >= 0 else ""
    if dk == "flow": return list(lines)
    if dk == "bare": return [*lines[: doc_i + 1], f"image: {pgm_name}", *lines[doc_i + 1 :]]
    return [*lines[: dir_i + 1], "---", f"image: {pgm_name}", *lines[dir_i + 1 :]] if dir_i >= 0 else [f"image: {pgm_name}", *lines]
def _replace_image_lines(lines: list, pgm_name: str) -> list:
    idx = _find_image_line_idx(lines)
    if idx >= 0: return [*lines[:idx], f"image: {pgm_name}", *lines[idx + 1:]]
    return _insert_image_by_doc(lines, pgm_name, _last_directive_idx(lines))


def _write_yaml_lines(yaml_path: str, lines: list) -> None:
    tmp_y = f"{yaml_path}.tmp.{os.getpid()}"
    with open(tmp_y, "w", encoding="utf-8", newline="\n") as fp:
        fp.write("\n".join(lines) + "\n")
    os.replace(tmp_y, yaml_path)


def _sync_yaml_image_if_needed(pgm_path: str, yaml_path: str) -> bool:
    with open(yaml_path, "r", encoding="utf-8-sig") as fp:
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
    if os.path.basename(pgm_path) == "map.pgm":
        _refresh_normalized_companions(pgm_path)
        _sync_normalized_to_mirror(pgm_path, yaml_path)
    return True
