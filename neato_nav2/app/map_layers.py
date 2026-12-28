# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Separate Navigation, LIDAR, and IR map layers backed by world-meter sensor_features.json.

Confirmed bumper_overhang features are baked directly into map.pgm during map rebuilding
and live env updates so map.pgm remains the single source of truth for coverage planning.
"""

from datetime import datetime, timezone
import json
import os
import shutil

import numpy as np
from PIL import Image

from map_clean_helpers import apply_aux_ir_grid, should_decay_overhang
from map_layers_helpers import (
    add_pre_touched_id, apply_specular_ir, coerce_dict_features, decay_one_overhang,
    filter_aux_payload, ha_aux_path_if_default, is_valid_ir_bias, is_valid_passthrough,
    maybe_apply_furniture_layers, maybe_mirror_all, maybe_stamp_overhang,
    maybe_stamp_passthrough_nav, merge_one_ir_bias, merge_one_overhang,
    merge_one_passthrough, parse_yaml_meta_line, remove_if_exists, stamp_disk_coords,
    update_best_feat,
)

MAP_LIDAR_PGM = "/data/maps/map_lidar.pgm"
MAP_LIDAR_YAML = "/data/maps/map_lidar.yaml"
MAP_IR_PGM = "/data/maps/map_ir.pgm"
MAP_IR_YAML = "/data/maps/map_ir.yaml"
SENSOR_FEATURES_JSON = "/data/maps/sensor_features.json"

IR_UNOBSERVED = 205
IR_AGREES = 254
IR_PASSTHROUGH_BARRIER = 10
IR_CLOSER_LOW = 40
IR_RECESSED = 160

HA_MIRROR_DIR = "/homeassistant/neato_nav2"


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_bytes(path: str, payload: bytes):
    from web.atomic_io import atomic_write_bytes
    atomic_write_bytes(path, payload)


def _atomic_save_pgm(path: str, arr: np.ndarray):
    from web.atomic_io import atomic_save_pgm
    atomic_save_pgm(path, arr.astype(np.uint8))


def _yaml_for(image_name: str, res: float, ox: float, oy: float) -> str:
    return (
        f"image: {image_name}\nmode: trinary\nresolution: {float(res)}\n"
        f"origin: [{float(ox):.4f}, {float(oy):.4f}, 0.0]\nnegate: 0\n"
        f"occupied_thresh: 0.65\nfree_thresh: 0.196\n"
    )


def _ensure_mirror_subdir(mirror_dir: str) -> bool:
    from web.paths import ha_mirror_root_available
    ok, _base = ha_mirror_root_available()
    if not (mirror_dir and ok):
        return False
    try:
        os.makedirs(mirror_dir, exist_ok=True)
        return True
    except OSError:
        return False


def _maybe_write_mirror_hash(maps_dir: str, mirror_dir: str, path: str, update_hash: bool) -> None:
    if update_hash and os.path.basename(path) in ("map.pgm", "map.yaml"):
        write_mirror_hash_lazy(maps_dir, mirror_dir)


def write_mirror_hash_lazy(maps_dir: str, mirror_dir: str) -> None:
    from web.paths import write_mirror_hash
    write_mirror_hash(maps_dir, mirror_dir)


def _copy_file_to_mirror(path: str, maps_dir: str, mirror_dir: str, update_hash: bool) -> None:
    from web.atomic_io import atomic_copy_file
    dst = os.path.join(mirror_dir, os.path.basename(path))
    try:
        atomic_copy_file(path, dst)
        _maybe_write_mirror_hash(maps_dir, mirror_dir, path, update_hash)
    except OSError:
        pass


def _mirror_to_ha(path: str, maps_dir: str, update_hash: bool = True):
    from web.atomic_io import same_dir
    from web.paths import active_paths, ha_floor_mirror_dir
    ap = active_paths()
    mirror_dir = ha_floor_mirror_dir()
    if same_dir(maps_dir, ap["maps_dir"]) and not same_dir(maps_dir, mirror_dir) and os.path.exists(path) and _ensure_mirror_subdir(mirror_dir):
        _copy_file_to_mirror(path, maps_dir, mirror_dir, update_hash)


def _read_yaml_meta(yaml_p: str) -> tuple:
    from map_yaml import parse_map_yaml
    if not os.path.exists(yaml_p):
        return (0.05, 0.0, 0.0)
    try:
        meta = parse_map_yaml(yaml_p)
        orig = meta.get("origin") or [0.0, 0.0]
        return (float(meta.get("resolution", 0.05)), float(orig[0]), float(orig[1]))
    except Exception:
        return (0.05, 0.0, 0.0)


def _coerce_features_list(data) -> list:
    if isinstance(data, dict):
        return coerce_dict_features(data)
    return data if isinstance(data, list) else []


def _default_sensor_features_path(path: str = None) -> str:
    if path is not None:
        return path
    from web.paths import active_paths
    return os.path.join(active_paths()["maps_dir"], "sensor_features.json")


def load_sensor_features(path: str = None) -> list:
    """Load persisted multi-sensor discrepancy features from JSON."""
    path = _default_sensor_features_path(path)
    if not path or not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as fp:
            return _coerce_features_list(json.load(fp))
    except Exception:
        return []


def save_sensor_features(features: list, path: str = None) -> bool:
    """Atomically persist multi-sensor discrepancy features and mirror to HA config when applicable."""
    path = _default_sensor_features_path(path)
    try:
        payload = json.dumps({"version": 1, "updated_at": _now_iso(), "features": list(features)}, indent=2) + "\n"
        _atomic_write_bytes(path, payload.encode("utf-8"))
        _mirror_to_ha(path, os.path.dirname(path) or ".")
        return True
    except Exception:
        return False


def _find_matching_feature(feats: list, kind: str, x: float, y: float, tol_m: float):
    best_state = [float(tol_m), None]
    for f in feats:
        update_best_feat(best_state, f, kind, x, y)
    return best_state[1]


def _next_id(feats: list, prefix: str) -> str:
    used, idx = {f.get("id") for f in feats}, 1
    while f"{prefix}_{idx}" in used:
        idx += 1
    return f"{prefix}_{idx}"


def _merge_overhangs(feats: list, pts: list, ts: str) -> int:
    seen_ids, items = set(), (pts or [])
    for x, y in items:
        merge_one_overhang(feats, seen_ids, x, y, ts, _find_matching_feature, _next_id)
    return len(items)


def _merge_ir_bias(feats: list, items: list, ts: str) -> int:
    seq = items or []
    for item in seq:
        merge_one_ir_bias(feats, item, ts, _find_matching_feature, _next_id)
    return len(seq)


def _merge_passthrough(feats: list, items: list, ts: str) -> int:
    seq = items or []
    for item in seq:
        merge_one_passthrough(feats, item, ts, _find_matching_feature, _next_id)
    return len(seq)


def _decay_cleared_overhangs(feats: list, clear_pts: list, touched_ids: set) -> tuple:
    if not clear_pts:
        return feats, 0
    kept, removed = [], 0
    for f in feats:
        removed += decay_one_overhang(f, clear_pts, touched_ids, kept, should_decay_overhang)
    return kept, removed


def _pre_touched_overhang_ids(feats: list, ovh_pts: list) -> set:
    out = set()
    for x, y in ovh_pts:
        add_pre_touched_id(out, feats, x, y, _find_matching_feature)
    return out


def _cap_features(feats: list, max_features: int) -> list:
    if len(feats) <= max_features:
        return feats
    feats.sort(key=lambda f: f.get("last_seen", ""), reverse=True)
    return feats[:max_features]


def _opt_list(val) -> list:
    return val if val else []


def merge_session_observations(existing: list, obs: dict, clear_pts: list = None, max_features: int = 200) -> tuple:
    """Merge localized session observations into persistent world-meter features and decay stale overhangs."""
    feats, ts, src = [dict(f) for f in _opt_list(existing)], _now_iso(), (obs or {})
    ovh_pts = _opt_list(src.get("bumper_overhang"))
    pre_touched = _pre_touched_overhang_ids(feats, ovh_pts)
    n_ovh = _merge_overhangs(feats, ovh_pts, ts)
    n_ir = _merge_ir_bias(feats, _opt_list(src.get("ir_bias")), ts)
    n_pt = _merge_passthrough(feats, _opt_list(src.get("lidar_passthrough")), ts)
    feats, removed = _decay_cleared_overhangs(feats, _opt_list(clear_pts), pre_touched)
    return _cap_features(feats, max_features), {"overhang_updates": n_ovh, "ir_bias_updates": n_ir, "passthrough_updates": n_pt, "removed": removed}


def _stamp_disk_val(arr: np.ndarray, row: int, col: int, rad: int, val: int):
    stamp_disk_coords(arr, row, col, rad, val)


def _stamp_disk_bool(mask: np.ndarray, row: int, col: int, rad: int):
    stamp_disk_coords(mask, row, col, rad, True)


def _world_to_rc(x: float, y: float, h: int, res: float, ox: float, oy: float) -> tuple:
    return (h - 1) - int(round((float(y) - oy) / res)), int(round((float(x) - ox) / res))


def _near_lidar_occ(lidar_arr, row: int, col: int, res: float, dist_m: float = 0.20) -> bool:
    if lidar_arr is None:
        return True
    h, w = lidar_arr.shape
    rad = max(1, int(round(dist_m / max(1e-4, float(res)))))
    patch = lidar_arr[max(0, row - rad) : min(h, row + rad + 1), max(0, col - rad) : min(w, col + rad + 1)]
    return bool(np.any(patch < 100))


def _overhang_confirmed(f: dict, row: int, col: int, res: float, min_hits: int, lidar_arr, require_multi_run_far: bool) -> bool:
    runs, hits = int(f.get("runs_seen", 0)), int(f.get("hits", 0))
    if runs >= 2:
        return True
    if not require_multi_run_far:
        return hits >= min_hits
    return hits >= max(3, min_hits) and _near_lidar_occ(lidar_arr, row, col, res, 0.20)


def rasterize_bumper_overhangs(
    features: list, h: int, w: int, res: float, ox: float, oy: float,
    min_hits: int = 2, lidar_arr: np.ndarray = None, require_multi_run_far: bool = False,
) -> np.ndarray:
    """Return boolean mask of confirmed bumper_overhang features for planning and live_env."""
    mask, inv_res = np.zeros((h, w), dtype=bool), 1.0 / max(1e-4, float(res))
    for f in features or []:
        maybe_stamp_overhang(mask, f, h, res, ox, oy, min_hits, lidar_arr, require_multi_run_far, _world_to_rc, _overhang_confirmed, inv_res)
    return mask


def _ir_bias_val(f: dict) -> int:
    return IR_CLOSER_LOW if f.get("mode") == "ir_closer" else IR_RECESSED


def _stamp_ir_feature(ir_arr: np.ndarray, f: dict, h: int, res: float, ox: float, oy: float):
    if is_valid_ir_bias(f):
        row, col = _world_to_rc(f["x"], f["y"], h, res, ox, oy)
        stamp_disk_coords(ir_arr, row, col, max(1, int(round(0.06 / max(1e-4, res)))), _ir_bias_val(f))
    elif is_valid_passthrough(f):
        row, col = _world_to_rc(f["x"], f["y"], h, res, ox, oy)
        stamp_disk_coords(ir_arr, row, col, max(1, int(round(0.08 / max(1e-4, res)))), IR_PASSTHROUGH_BARRIER)


def build_ir_layer_array(features: list, h: int, w: int, res: float, ox: float, oy: float, lidar_arr: np.ndarray = None) -> np.ndarray:
    """Build grayscale IR discrepancy layer (205=unobserved, 254=agrees, 10=glass, 40=IR closer, 160=IR recessed)."""
    ir_arr = np.full((h, w), IR_UNOBSERVED, dtype=np.uint8)
    if lidar_arr is not None and lidar_arr.shape == (h, w):
        ir_arr[lidar_arr < 100] = IR_AGREES
    for f in features or []:
        _stamp_ir_feature(ir_arr, f, h, res, ox, oy)
    return ir_arr


def apply_features_to_nav_map(lidar_arr: np.ndarray, features: list, res: float, ox: float, oy: float, require_multi_run_far: bool = False, ref_lidar: np.ndarray = None) -> np.ndarray:
    """Derive Navigation Layer (map.pgm) by layering confirmed overhangs & IR-only glass onto LIDAR layer."""
    nav = np.array(lidar_arr, dtype=np.uint8, copy=True)
    h, w = nav.shape
    lref = ref_lidar if ref_lidar is not None else lidar_arr
    nav[rasterize_bumper_overhangs(features, h, w, res, ox, oy, min_hits=2, lidar_arr=lref, require_multi_run_far=require_multi_run_far)] = 0
    for f in features or []:
        maybe_stamp_passthrough_nav(nav, f, h, res, ox, oy, _world_to_rc)
    return nav


def nearest_feature(features: list, x: float, y: float, kind: str, max_dist_m: float):
    """Return nearest feature of `kind` within `max_dist_m` meters, or None."""
    return _find_matching_feature(features or [], kind, float(x), float(y), float(max_dist_m))


def _mark_nav_lidar_discrepancies(ir_arr: np.ndarray, nav_arr: np.ndarray, lid_arr: np.ndarray, res: float):
    """Mark IR_CLOSER_LOW where nav barrier has no nearby LiDAR return (overhang/recess/bench)."""
    tol, lid_occ = max(1, int(round(0.03 / max(0.005, float(res))))), lid_arr < 100
    h, w = lid_occ.shape
    px = np.pad(lid_occ, ((0, 0), (tol, tol)), mode="constant", constant_values=False)
    row_dil = np.zeros_like(lid_occ)
    for dc in range(-tol, tol + 1):
        row_dil |= px[:, tol + dc : tol + dc + w]
    py = np.pad(row_dil, ((tol, tol), (0, 0)), mode="constant", constant_values=False)
    near_lid = np.zeros_like(lid_occ)
    for dr in range(-tol, tol + 1):
        near_lid |= py[tol + dr : tol + dr + h, :]
    ir_arr[((nav_arr < 100) & (~near_lid)) & ((ir_arr == IR_UNOBSERVED) | (ir_arr == IR_AGREES))] = IR_CLOSER_LOW


def _overlay_aux_ir_layers(ir_arr: np.ndarray, aux_layers: dict, specular_mask):
    for key, val in (("ir_closer", IR_CLOSER_LOW), ("ir_recessed", IR_RECESSED), ("ir_passthrough", IR_PASSTHROUGH_BARRIER)):
        apply_aux_ir_grid(ir_arr, (aux_layers or {}).get(key), val)
    apply_specular_ir(ir_arr, specular_mask, IR_AGREES, IR_RECESSED)


def _save_aux_layers(aux_path: str, aux_layers: dict, shape: tuple) -> bool:
    payload = filter_aux_payload(aux_layers, shape)
    if not payload:
        clear_aux_layers(os.path.dirname(aux_path))
        return False
    from web.atomic_io import _fsync_quiet, rm_quiet, tmp_path_for
    tmp = tmp_path_for(aux_path, ".npz")
    try:
        with open(tmp, "wb") as fp:
            np.savez_compressed(fp, **payload)
            _fsync_quiet(fp)
        os.replace(tmp, aux_path)
    finally:
        rm_quiet(tmp)
    return True


def _read_aux_npz(aux_path: str, shape: tuple):
    with np.load(aux_path) as data:
        return {k: np.array(data[k]) for k in data.files if data[k].shape == shape} or None


def _load_aux_layers(aux_path: str, shape: tuple):
    if not os.path.exists(aux_path):
        return None
    try:
        return _read_aux_npz(aux_path, shape)
    except Exception:
        return None


def load_aux_layers(maps_dir: str, shape: tuple):
    """Load persisted multi-sensor aux grids from map_aux.npz when matching `shape`."""
    return _load_aux_layers(os.path.join(maps_dir, "map_aux.npz"), shape)


def clear_aux_layers(maps_dir: str):
    """Remove stale map_aux.npz from maps_dir and its HA mirror if present."""
    for p in (os.path.join(maps_dir, "map_aux.npz"), ha_aux_path_if_default(maps_dir)):
        remove_if_exists(p)


def _build_nav_layer_out(bake: bool, disp_out, nav_arr, lidar_arr, feats, res, ox, oy, multi_far: bool) -> np.ndarray:
    if bake:
        return apply_features_to_nav_map(disp_out, feats, res, ox, oy, require_multi_run_far=multi_far, ref_lidar=lidar_arr)
    return np.array(nav_arr if nav_arr is not None else lidar_arr, dtype=np.uint8, copy=True)


def _safe_write_mirror_hash(maps_dir: str, ha_dir: str) -> None:
    try:
        write_mirror_hash_lazy(maps_dir, ha_dir)
    except OSError:
        pass


def _mirror_layer_pair_and_hash(maps_dir: str, ha_dir: str) -> None:
    from web.atomic_io import same_dir
    from web.routes_map_helpers import mirror_map_pair_atomic
    if same_dir(maps_dir, ha_dir) or not _ensure_mirror_subdir(ha_dir):
        return
    if mirror_map_pair_atomic(os.path.join(maps_dir, "map.pgm"), os.path.join(maps_dir, "map.yaml"), ha_dir):
        _safe_write_mirror_hash(maps_dir, ha_dir)


def _mirror_layer_extras(maps_dir: str, paths: list, aux_path: str, aux_saved: bool) -> None:
    from web.atomic_io import same_dir
    from web.paths import active_paths, ha_floor_mirror_dir
    extra = [aux_path] if aux_saved else []
    non_pair = [p for p in paths if os.path.basename(p) != "map.pgm"]
    maybe_mirror_all(non_pair + extra, maps_dir, lambda p, md: _mirror_to_ha(p, md, update_hash=False))
    if same_dir(maps_dir, active_paths()["maps_dir"]):
        _mirror_layer_pair_and_hash(maps_dir, ha_floor_mirror_dir())


def _write_and_mirror_layers(maps_dir: str, res: float, ox: float, oy: float, lid_out, ir_arr, nav_out, disp_out, aux_path: str, aux_saved: bool):
    paths = [os.path.join(maps_dir, n) for n in ("map_lidar.pgm", "map_lidar.yaml", "map_ir.pgm", "map_ir.yaml", "map.pgm", "map_display.pgm")]
    _atomic_save_pgm(paths[0], lid_out)
    _atomic_write_bytes(paths[1], _yaml_for("map_lidar.pgm", res, ox, oy).encode("utf-8"))
    _atomic_save_pgm(paths[2], ir_arr)
    _atomic_write_bytes(paths[3], _yaml_for("map_ir.pgm", res, ox, oy).encode("utf-8"))
    _atomic_save_pgm(paths[4], nav_out)
    _atomic_save_pgm(paths[5], disp_out)
    _mirror_layer_extras(maps_dir, paths, aux_path, aux_saved)


def rebuild_layers_from_clean(
    lidar_arr: np.ndarray, display_arr: np.ndarray, maps_dir: str, res: float, ox: float, oy: float,
    raw_arr: np.ndarray = None, aux_layers: dict = None, islands: list = None,
    specular_mask: np.ndarray = None, nav_arr: np.ndarray = None, bake_features_to_nav: bool = True,
) -> dict:
    """Write pure LIDAR, IR, Navigation, and display map layers from clean LIDAR reconstruction."""
    os.makedirs(maps_dir, exist_ok=True)
    aux_path, feats, (h, w) = os.path.join(maps_dir, "map_aux.npz"), load_sensor_features(os.path.join(maps_dir, "sensor_features.json")), lidar_arr.shape
    eff_aux = aux_layers if aux_layers is not None else _load_aux_layers(aux_path, (h, w))
    aux_saved = _save_aux_layers(aux_path, aux_layers, (h, w)) if aux_layers is not None else False
    lid_out, disp_out = np.array(lidar_arr, dtype=np.uint8, copy=True), np.array(display_arr, dtype=np.uint8, copy=True)
    ir_arr = build_ir_layer_array(feats, h, w, res, ox, oy, lidar_arr=lid_out)
    nav_out = _build_nav_layer_out(bake_features_to_nav, disp_out, nav_arr, lid_out, feats, res, ox, oy, (raw_arr is not None) or (eff_aux is not None))
    maybe_apply_furniture_layers(raw_arr, nav_out, lid_out, ir_arr, islands, res, disp_out)
    _overlay_aux_ir_layers(ir_arr, eff_aux, specular_mask)
    _mark_nav_lidar_discrepancies(ir_arr, nav_out, lid_out, res)
    _write_and_mirror_layers(maps_dir, res, ox, oy, lid_out, ir_arr, nav_out, disp_out, aux_path, aux_saved)
    return {"features": len(feats), "shape": [h, w], "resolution": float(res)}


def _layer_meta_matches(yml_p: str, res: float, ox: float, oy: float) -> bool:
    lres, lox, loy = _read_yaml_meta(yml_p)
    return abs(lres - res) <= 1e-4 and abs(lox - ox) <= 1e-3 and abs(loy - oy) <= 1e-3


def _pgm_shape_matches(pgm_p: str, expected_shape) -> bool:
    try:
        with Image.open(pgm_p) as im:
            return (im.height, im.width) == expected_shape
    except Exception:
        return False


def _layer_pair_matches(pgm_p: str, yml_p: str, res: float, ox: float, oy: float, expected_shape) -> bool:
    if not (os.path.exists(pgm_p) and os.path.exists(yml_p)):
        return False
    if expected_shape is None:
        return True
    return _pgm_shape_matches(pgm_p, expected_shape) and _layer_meta_matches(yml_p, res, ox, oy)


def _ensure_layer_pair(pgm_p: str, yml_p: str, img_name: str, res: float, ox: float, oy: float, arr_fn, expected_shape=None) -> bool:
    if _layer_pair_matches(pgm_p, yml_p, res, ox, oy, expected_shape):
        return False
    _atomic_save_pgm(pgm_p, arr_fn())
    _atomic_write_bytes(yml_p, _yaml_for(img_name, res, ox, oy).encode("utf-8"))
    return True


def _build_missing_ir(maps_dir: str, h: int, w: int, res: float, ox: float, oy: float, nav_arr: np.ndarray) -> np.ndarray:
    feats = load_sensor_features(os.path.join(maps_dir, "sensor_features.json"))
    return build_ir_layer_array(feats, h, w, res, ox, oy, lidar_arr=nav_arr)


def _mirror_if_changed(changed: bool, paths: list, maps_dir: str) -> None:
    if changed:
        maybe_mirror_all(paths, maps_dir, _mirror_to_ha)


def _default_maps_dir(maps_dir: str = None) -> str:
    if maps_dir:
        return maps_dir
    from web.paths import active_paths
    return active_paths()["maps_dir"]


def ensure_map_layers(maps_dir: str = None) -> dict:
    """Ensure map_lidar and map_ir layers exist and match map.pgm shape and metadata."""
    maps_dir = _default_maps_dir(maps_dir)
    nav_pgm = os.path.join(maps_dir, "map.pgm")
    if not os.path.exists(nav_pgm):
        return {"ok": False}
    res, ox, oy = _read_yaml_meta(os.path.join(maps_dir, "map.yaml"))
    with Image.open(nav_pgm) as im:
        nav_arr = np.array(im.convert("L"), dtype=np.uint8)
    h, w = nav_arr.shape
    paths = [os.path.join(maps_dir, n) for n in ("map_lidar.pgm", "map_lidar.yaml", "map_ir.pgm", "map_ir.yaml")]
    c1 = _ensure_layer_pair(paths[0], paths[1], "map_lidar.pgm", res, ox, oy, lambda: nav_arr, expected_shape=(h, w))
    c2 = _ensure_layer_pair(paths[2], paths[3], "map_ir.pgm", res, ox, oy, lambda: _build_missing_ir(maps_dir, h, w, res, ox, oy, nav_arr), expected_shape=(h, w))
    _mirror_if_changed(c1 or c2, paths, maps_dir)
    return {"ok": True, "changed": c1 or c2, "shape": [h, w], "resolution": res}
