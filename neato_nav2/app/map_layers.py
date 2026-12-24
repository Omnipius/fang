# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Separate Navigation, LIDAR, and IR map layers backed by world-meter sensor_features.json.

Confirmed bumper_overhang features are baked directly into map.pgm during map rebuilding
and live env updates so map.pgm remains the single source of truth for coverage planning.
"""

from datetime import datetime, timezone
import json
import math
import os
import shutil

import numpy as np
from PIL import Image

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
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "wb") as fp:
        fp.write(payload)
    os.replace(tmp, path)


def _atomic_save_pgm(path: str, arr: np.ndarray):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}.pgm"
    Image.fromarray(arr.astype(np.uint8), mode="L").save(tmp, format="PPM")
    os.replace(tmp, path)


def _yaml_for(image_name: str, res: float, ox: float, oy: float) -> str:
    return (
        f"image: {image_name}\nmode: trinary\nresolution: {float(res)}\n"
        f"origin: [{float(ox):.3f}, {float(oy):.3f}, 0.0]\nnegate: 0\n"
        f"occupied_thresh: 0.65\nfree_thresh: 0.196\n"
    )


def _mirror_to_ha(path: str, maps_dir: str):
    if os.path.abspath(maps_dir) == "/data/maps" and os.path.isdir(HA_MIRROR_DIR) and os.path.exists(path):
        dst = os.path.join(HA_MIRROR_DIR, os.path.basename(path))
        tmp = f"{dst}.tmp.{os.getpid()}"
        shutil.copy2(path, tmp)
        os.replace(tmp, dst)


def _read_yaml_meta(yaml_p: str) -> tuple:
    res, ox, oy = 0.05, 0.0, 0.0
    if not os.path.exists(yaml_p):
        return res, ox, oy
    with open(yaml_p, "r", encoding="utf-8") as fp:
        for ln in fp:
            if ln.startswith("resolution:"):
                res = float(ln.split(":", 1)[1])
            elif ln.startswith("origin:"):
                orig = json.loads(ln.split(":", 1)[1])
                ox, oy = float(orig[0]), float(orig[1])
    return res, ox, oy


def load_sensor_features(path: str = SENSOR_FEATURES_JSON) -> list:
    """Load persisted multi-sensor discrepancy features from JSON."""
    if not path or not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        if isinstance(data, dict):
            feats = data.get("features") or []
            return feats if isinstance(feats, list) else []
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_sensor_features(features: list, path: str = SENSOR_FEATURES_JSON) -> bool:
    """Atomically persist multi-sensor discrepancy features and mirror to HA config when applicable."""
    try:
        payload = json.dumps({"version": 1, "updated_at": _now_iso(), "features": list(features)}, indent=2) + "\n"
        _atomic_write_bytes(path, payload.encode("utf-8"))
        _mirror_to_ha(path, os.path.dirname(path))
        return True
    except Exception:
        return False


def _find_matching_feature(feats: list, kind: str, x: float, y: float, tol_m: float):
    best, best_d = None, float(tol_m)
    for f in feats:
        if f.get("kind") != kind:
            continue
        d = math.hypot(float(f["x"]) - x, float(f["y"]) - y)
        if d <= best_d:
            best, best_d = f, d
    return best


def _next_id(feats: list, prefix: str) -> str:
    used = {f.get("id") for f in feats}
    idx = 1
    while f"{prefix}_{idx}" in used:
        idx += 1
    return f"{prefix}_{idx}"


def _merge_overhangs(feats: list, pts: list, ts: str) -> int:
    seen_ids, touched = set(), 0
    for x, y in pts or []:
        xf, yf = round(float(x), 3), round(float(y), 3)
        match = _find_matching_feature(feats, "bumper_overhang", xf, yf, 0.10)
        if match is not None:
            match["hits"] = int(match.get("hits", 1)) + 1
            if match["id"] not in seen_ids:
                match["runs_seen"] = int(match.get("runs_seen", 1)) + 1
                seen_ids.add(match["id"])
            match["clear_passes"] = 0
            match["last_seen"] = ts
            touched += 1
        else:
            fid = _next_id(feats, "ovh")
            seen_ids.add(fid)
            feats.append({
                "id": fid, "kind": "bumper_overhang", "x": xf, "y": yf,
                "radius_m": 0.045, "hits": 1, "runs_seen": 1, "clear_passes": 0, "last_seen": ts,
            })
            touched += 1
    return touched


def _merge_ir_bias(feats: list, items: list, ts: str) -> int:
    touched = 0
    for item in items or []:
        x, y, diff_mm = float(item["x"]), float(item["y"]), float(item["ir_minus_lds_mm"])
        yaw = round(float(item.get("yaw", 0.0)), 3)
        match = _find_matching_feature(feats, "ir_bias", x, y, 0.30)
        if match is not None:
            n = int(match.get("samples", 1))
            med = (float(match.get("median_ir_minus_lds_mm", diff_mm)) * n + diff_mm) / float(n + 1)
            match["median_ir_minus_lds_mm"] = round(med, 1)
            match["mode"] = "ir_closer" if med < 0.0 else "lds_closer"
            match["samples"] = n + 1
            match["last_seen"] = ts
            touched += 1
        else:
            feats.append({
                "id": _next_id(feats, "ir"), "kind": "ir_bias",
                "x": round(x, 3), "y": round(y, 3), "yaw": yaw, "radius_m": 0.25,
                "median_ir_minus_lds_mm": round(diff_mm, 1),
                "mode": "ir_closer" if diff_mm < 0.0 else "lds_closer",
                "samples": 1, "last_seen": ts,
            })
            touched += 1
    return touched


def _merge_passthrough(feats: list, items: list, ts: str) -> int:
    touched = 0
    for item in items or []:
        x, y = float(item["x"]), float(item["y"])
        yaw = round(float(item.get("yaw", 0.0)), 3)
        match = _find_matching_feature(feats, "lidar_passthrough", x, y, 0.30)
        if match is not None:
            match["hits"] = int(match.get("hits", 1)) + 1
            match["last_seen"] = ts
            touched += 1
        else:
            feats.append({
                "id": _next_id(feats, "pt"), "kind": "lidar_passthrough",
                "x": round(x, 3), "y": round(y, 3), "yaw": yaw, "radius_m": 0.30,
                "hits": 1, "last_seen": ts,
            })
            touched += 1
    return touched


def _decay_cleared_overhangs(feats: list, clear_pts: list, touched_ids: set) -> tuple:
    if not clear_pts:
        return feats, 0
    kept, removed = [], 0
    for f in feats:
        if f.get("kind") != "bumper_overhang" or f.get("id") in touched_ids:
            kept.append(f)
            continue
        fx, fy = float(f["x"]), float(f["y"])
        if any(math.hypot(float(cx) - fx, float(cy) - fy) < 0.09 for cx, cy in clear_pts):
            f["clear_passes"] = int(f.get("clear_passes", 0)) + 1
            if f["clear_passes"] >= 2:
                removed += 1
                continue
        kept.append(f)
    return kept, removed


def _pre_touched_overhang_ids(feats: list, ovh_pts: list) -> set:
    out = set()
    for x, y in ovh_pts:
        m = _find_matching_feature(feats, "bumper_overhang", float(x), float(y), 0.10)
        if m is not None:
            out.add(m["id"])
    return out


def _cap_features(feats: list, max_features: int) -> list:
    if len(feats) <= max_features:
        return feats
    feats.sort(key=lambda f: f.get("last_seen", ""), reverse=True)
    return feats[:max_features]


def merge_session_observations(existing: list, obs: dict, clear_pts: list = None, max_features: int = 200) -> tuple:
    """Merge localized session observations into persistent world-meter features and decay stale overhangs."""
    feats, ts, src = [dict(f) for f in (existing or [])], _now_iso(), (obs or {})
    ovh_pts = src.get("bumper_overhang") or []
    pre_touched = _pre_touched_overhang_ids(feats, ovh_pts)
    n_ovh, n_ir, n_pt = _merge_overhangs(feats, ovh_pts, ts), _merge_ir_bias(feats, src.get("ir_bias") or [], ts), _merge_passthrough(feats, src.get("lidar_passthrough") or [], ts)
    feats, removed = _decay_cleared_overhangs(feats, clear_pts or [], pre_touched)
    return _cap_features(feats, max_features), {"overhang_updates": n_ovh, "ir_bias_updates": n_ir, "passthrough_updates": n_pt, "removed": removed}


def _stamp_disk_val(arr: np.ndarray, row: int, col: int, rad: int, val: int):
    h, w = arr.shape
    r2 = rad * rad
    for dr in range(-rad, rad + 1):
        rr = row + dr
        if 0 <= rr < h:
            for dc in range(-rad, rad + 1):
                cc = col + dc
                if dr * dr + dc * dc <= r2 and 0 <= cc < w:
                    arr[rr, cc] = val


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
    runs = int(f.get("runs_seen", 0))
    hits = int(f.get("hits", 0))
    if runs >= 2:
        return True
    if not require_multi_run_far:
        return hits >= min_hits
    return hits >= max(3, min_hits) and _near_lidar_occ(lidar_arr, row, col, res, 0.20)


def _stamp_disk_bool(mask: np.ndarray, row: int, col: int, rad: int):
    h, w, r2 = mask.shape[0], mask.shape[1], rad * rad
    for dr in range(-rad, rad + 1):
        rr = row + dr
        if 0 <= rr < h:
            for dc in range(-rad, rad + 1):
                cc = col + dc
                if dr * dr + dc * dc <= r2 and 0 <= cc < w:
                    mask[rr, cc] = True


def rasterize_bumper_overhangs(
    features: list,
    h: int,
    w: int,
    res: float,
    ox: float,
    oy: float,
    min_hits: int = 2,
    lidar_arr: np.ndarray = None,
    require_multi_run_far: bool = False,
) -> np.ndarray:
    """Return boolean mask of confirmed bumper_overhang features for planning and live_env."""
    mask, inv_res = np.zeros((h, w), dtype=bool), 1.0 / max(1e-4, float(res))
    for f in features or []:
        if f.get("kind") != "bumper_overhang":
            continue
        row, col = _world_to_rc(f["x"], f["y"], h, res, ox, oy)
        if _overhang_confirmed(f, row, col, res, min_hits, lidar_arr, require_multi_run_far):
            _stamp_disk_bool(mask, row, col, max(0, int(round(float(f.get("radius_m", 0.045)) * inv_res))))
    return mask


def _stamp_ir_feature(ir_arr: np.ndarray, f: dict, h: int, res: float, ox: float, oy: float):
    kind = f.get("kind")
    if kind == "ir_bias" and int(f.get("samples", 0)) >= 6 and abs(float(f.get("median_ir_minus_lds_mm", 0.0))) >= 18.0:
        row, col = _world_to_rc(f["x"], f["y"], h, res, ox, oy)
        _stamp_disk_val(ir_arr, row, col, max(1, int(round(0.06 / max(1e-4, res)))), IR_CLOSER_LOW if f.get("mode") == "ir_closer" else IR_RECESSED)
    elif kind == "lidar_passthrough" and int(f.get("hits", 0)) >= 2:
        row, col = _world_to_rc(f["x"], f["y"], h, res, ox, oy)
        _stamp_disk_val(ir_arr, row, col, max(1, int(round(0.08 / max(1e-4, res)))), IR_PASSTHROUGH_BARRIER)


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
    ovh = rasterize_bumper_overhangs(features, h, w, res, ox, oy, min_hits=2, lidar_arr=lref, require_multi_run_far=require_multi_run_far)
    nav[ovh] = 0
    for f in features or []:
        if f.get("kind") == "lidar_passthrough" and int(f.get("hits", 0)) >= 2:
            row, col = _world_to_rc(f["x"], f["y"], h, res, ox, oy)
            _stamp_disk_val(nav, row, col, max(1, int(round(0.05 / max(1e-4, res)))), 0)
    return nav


def nearest_feature(features: list, x: float, y: float, kind: str, max_dist_m: float):
    """Return nearest feature of `kind` within `max_dist_m` meters, or None."""
    return _find_matching_feature(features or [], kind, float(x), float(y), float(max_dist_m))


def _mark_nav_lidar_discrepancies(ir_arr: np.ndarray, nav_arr: np.ndarray, lid_arr: np.ndarray, res: float):
    """Mark IR_CLOSER_LOW where nav barrier has no nearby LiDAR return (overhang/recess/bench)."""
    tol = max(1, int(round(0.03 / max(0.005, float(res)))))
    lid_occ = lid_arr < 100
    h, w = lid_occ.shape
    px = np.pad(lid_occ, ((0, 0), (tol, tol)), mode="constant", constant_values=False)
    row_dil = np.zeros_like(lid_occ)
    for dc in range(-tol, tol + 1):
        row_dil |= px[:, tol + dc : tol + dc + w]
    py = np.pad(row_dil, ((tol, tol), (0, 0)), mode="constant", constant_values=False)
    near_lid = np.zeros_like(lid_occ)
    for dr in range(-tol, tol + 1):
        near_lid |= py[tol + dr : tol + dr + h, :]
    missing = (nav_arr < 100) & (~near_lid)
    ir_arr[missing & ((ir_arr == IR_UNOBSERVED) | (ir_arr == IR_AGREES))] = IR_CLOSER_LOW


def _overlay_aux_ir_layers(ir_arr: np.ndarray, aux_layers: dict, specular_mask):
    if aux_layers:
        for key, val in (("ir_closer", IR_CLOSER_LOW), ("ir_recessed", IR_RECESSED), ("ir_passthrough", IR_PASSTHROUGH_BARRIER)):
            grid = aux_layers.get(key)
            if grid is not None and grid.shape == ir_arr.shape:
                ir_arr[grid >= 2] = val
    if specular_mask is not None and specular_mask.shape == ir_arr.shape and np.any(specular_mask):
        mask = specular_mask & (ir_arr == IR_AGREES)
        ir_arr[mask] = IR_RECESSED


def _save_aux_layers(aux_path: str, aux_layers: dict, shape: tuple) -> bool:
    payload = {}
    for k, v in (aux_layers or {}).items():
        if v is not None and getattr(v, "shape", None) == shape:
            payload[k] = np.asarray(v)
    if not payload:
        return False
    tmp = f"{aux_path}.tmp.{os.getpid()}.npz"
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, aux_path)
    return True


def _load_aux_layers(aux_path: str, shape: tuple):
    if not os.path.exists(aux_path):
        return None
    try:
        with np.load(aux_path) as data:
            out = {k: np.array(data[k]) for k in data.files if data[k].shape == shape}
        return out or None
    except Exception:
        return None


def load_aux_layers(maps_dir: str, shape: tuple):
    """Load persisted multi-sensor aux grids from map_aux.npz when matching `shape`."""
    return _load_aux_layers(os.path.join(maps_dir, "map_aux.npz"), shape)


def clear_aux_layers(maps_dir: str):
    """Remove stale map_aux.npz from maps_dir and its HA mirror if present."""
    aux_path = os.path.join(maps_dir, "map_aux.npz")
    for p in (aux_path, os.path.join("/homeassistant/neato_nav2", "map_aux.npz") if os.path.abspath(maps_dir) == os.path.abspath("/data/maps") else ""):
        if p and os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass


def _build_nav_layer_out(bake: bool, disp_out, nav_arr, lidar_arr, feats, res, ox, oy, multi_far: bool) -> np.ndarray:
    if bake:
        return apply_features_to_nav_map(disp_out, feats, res, ox, oy, require_multi_run_far=multi_far, ref_lidar=lidar_arr)
    return np.array(nav_arr if nav_arr is not None else lidar_arr, dtype=np.uint8, copy=True)


def _write_and_mirror_layers(maps_dir: str, res: float, ox: float, oy: float, lid_out, ir_arr, nav_out, disp_out, aux_path: str, aux_saved: bool):
    paths = [os.path.join(maps_dir, n) for n in ("map_lidar.pgm", "map_lidar.yaml", "map_ir.pgm", "map_ir.yaml", "map.pgm", "map_display.pgm")]
    _atomic_save_pgm(paths[0], lid_out)
    _atomic_write_bytes(paths[1], _yaml_for("map_lidar.pgm", res, ox, oy).encode("utf-8"))
    _atomic_save_pgm(paths[2], ir_arr)
    _atomic_write_bytes(paths[3], _yaml_for("map_ir.pgm", res, ox, oy).encode("utf-8"))
    _atomic_save_pgm(paths[4], nav_out)
    _atomic_save_pgm(paths[5], disp_out)
    for p in paths + ([aux_path] if aux_saved else []):
        _mirror_to_ha(p, maps_dir)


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
    if raw_arr is not None and islands:
        from map_furniture_layers import apply_furniture_sensor_layers
        apply_furniture_sensor_layers(raw_arr, nav_out, lid_out, ir_arr, islands, res, display_arr=disp_out)
    _overlay_aux_ir_layers(ir_arr, eff_aux or {}, specular_mask)
    _mark_nav_lidar_discrepancies(ir_arr, nav_out, lid_out, res)
    _write_and_mirror_layers(maps_dir, res, ox, oy, lid_out, ir_arr, nav_out, disp_out, aux_path, aux_saved)
    return {"features": len(feats), "shape": [h, w], "resolution": float(res)}


def ensure_map_layers(maps_dir: str = "/data/maps") -> dict:
    """Ensure map_lidar and map_ir layers exist and match map.pgm shape and metadata."""
    nav_pgm = os.path.join(maps_dir, "map.pgm")
    nav_yml = os.path.join(maps_dir, "map.yaml")
    if not os.path.exists(nav_pgm):
        return {"ok": False}
    res, ox, oy = _read_yaml_meta(nav_yml)
    with Image.open(nav_pgm) as im:
        nav_arr = np.array(im.convert("L"), dtype=np.uint8)
    h, w = nav_arr.shape
    lidar_pgm, lidar_yml = os.path.join(maps_dir, "map_lidar.pgm"), os.path.join(maps_dir, "map_lidar.yaml")
    ir_pgm, ir_yml = os.path.join(maps_dir, "map_ir.pgm"), os.path.join(maps_dir, "map_ir.yaml")
    changed = False
    if not os.path.exists(lidar_pgm) or not os.path.exists(lidar_yml):
        _atomic_save_pgm(lidar_pgm, nav_arr)
        _atomic_write_bytes(lidar_yml, _yaml_for("map_lidar.pgm", res, ox, oy).encode("utf-8"))
        changed = True
    if not os.path.exists(ir_pgm) or not os.path.exists(ir_yml):
        feats = load_sensor_features(os.path.join(maps_dir, "sensor_features.json"))
        ir_arr = build_ir_layer_array(feats, h, w, res, ox, oy, lidar_arr=nav_arr)
        _atomic_save_pgm(ir_pgm, ir_arr)
        _atomic_write_bytes(ir_yml, _yaml_for("map_ir.pgm", res, ox, oy).encode("utf-8"))
        changed = True
    if changed:
        for p in (lidar_pgm, lidar_yml, ir_pgm, ir_yml):
            _mirror_to_ha(p, maps_dir)
    return {"ok": True, "changed": changed, "shape": [h, w], "resolution": res}
