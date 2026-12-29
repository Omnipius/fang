# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Map rendering, live-env reset/patch, cleaning, restore, and SLAM mapping routes."""

import io
import math
import os
import shutil
import threading

from aiohttp import web
import numpy as np
from PIL import Image

from map_cleaner import reconstruct_multilayer_maps
from map_furniture_recognition import persist_furniture_outlines
from map_layers import (
    MAP_IR_PGM, MAP_LIDAR_PGM, SENSOR_FEATURES_JSON,
    _atomic_save_pgm, _mark_nav_lidar_discrepancies, _mirror_to_ha, _overlay_aux_ir_layers,
    build_ir_layer_array, clear_aux_layers, load_aux_layers, load_sensor_features,
    rasterize_bumper_overhangs, rebuild_layers_from_clean, save_sensor_features,
)
from web.config import (
    LIVE_ENV_DELTA, LIVE_ENV_PGM, LIVE_ENV_YAML,
    MAP_DISPLAY_PGM, MAP_PGM, MAP_RAW_PGM, load_map_meta,
)
from web.mission_runner import mission_is_busy
from web.map_render import (  # noqa: F401
    _apply_live_env_tint, _load_ir_array, _overlay_ir_agreement, _overlay_ir_discrepancies,
    _overlay_lidar_layer, _overlay_sensor_markers, _paint_feature_marker, _pick_layer_pgm,
    _render_composite_map_png, _render_ir_layer_png, _render_static_map_png as _render_static_map_png_impl,
)
from web.routes_control import _json_bg, run_bg
from web.routes_map_helpers import (
    apply_patches_to_file as _apply_patches_to_file, copy_map_atomic as _copy_map_atomic,
    extract_valid_patches as _extract_valid_patches, invalid_zone_ids as _invalid_zone_ids,
    refresh_patched_map_meta as _refresh_patched_map_meta,
    parse_bool_fields as _parse_bool_fields, parse_lane_spacing_opt as _parse_lane_spacing_opt,
    parse_layer_flags as _parse_layer_flags, parse_mapping_mode as _parse_mapping_mode,
    remove_file_quiet as _remove_file_quiet,
)


def _render_static_map_png(
    layer: str = "composite", meta: dict = None, show_lidar: bool = True, show_ir: bool = True, layer_flags: dict = None,
) -> bytes:
    from web.paths import active_paths
    ap = active_paths()
    paths = {
        "MAP_PGM": ap["map_pgm"], "MAP_LIDAR_PGM": ap["map_lidar_pgm"], "MAP_IR_PGM": ap["map_ir_pgm"],
        "MAP_DISPLAY_PGM": ap["map_display_pgm"], "LIVE_ENV_PGM": ap["live_env_pgm"],
        "SENSOR_FEATURES_JSON": ap["sensor_features_json"],
    }
    return _render_static_map_png_impl(layer, meta, show_lidar, show_ir, paths=paths, layer_flags=layer_flags)


def _remove_live_env_files():
    ap = _active_map_paths()
    for p in (ap["live_env_delta"], ap["live_env_pgm"], ap["live_env_yaml"]):
        _remove_file_quiet(p)


def _with_mapping_lock(fn, *args) -> dict:
    if not _MAPPING_OP_LOCK.acquire(blocking=False):
        return {"success": False, "message": "Another mapping operation is already in progress", "_status": 409}
    try:
        return fn(*args)
    finally:
        _MAPPING_OP_LOCK.release()


def _mission_busy_err(mission):
    if mission_is_busy(mission):
        return {"success": False, "message": "Stop active cleaning mission before modifying the map", "_status": 409}
    return None


def _with_map_write_lock(mission, fn, *args) -> dict:
    if not _MAPPING_OP_LOCK.acquire(blocking=False):
        return {"success": False, "message": "Another mapping operation is already in progress", "_status": 409}
    try:
        err = _mission_busy_err(mission)
        return err if err is not None else fn(*args)
    finally:
        _MAPPING_OP_LOCK.release()


def _active_map_paths():
    from web.paths import active_paths
    return active_paths()


def _refresh_after_map_change(mgr):
    from web.routes_map_helpers import safe_recompute_rooms
    from web.routes_zones import bump_zones_version
    ap = _active_map_paths()
    mgr.meta = load_map_meta()
    safe_recompute_rooms(mgr, ap["map_pgm"])
    bump_zones_version(mgr)
    from web.routes_map_helpers import notify_mqtt_discovery
    notify_mqtt_discovery(mgr)
    if mgr.is_running() and not mgr.get_live_state(force=True)["status"].get("engaged"):
        mgr.stop_stack()


def _ensure_raw_map_src():
    ap = _active_map_paths()
    src_path = ap["map_raw_pgm"] if os.path.exists(ap["map_raw_pgm"]) else ap["map_pgm"]
    if not os.path.exists(src_path):
        return None
    if not os.path.exists(ap["map_raw_pgm"]) and os.path.exists(ap["map_pgm"]):
        _copy_map_atomic(ap["map_pgm"], ap["map_raw_pgm"])
    return src_path


def _outline_persist_dirs(maps_dir: str) -> tuple:
    from web.paths import ha_floor_mirror_dir, ha_mirror_root_available
    hd = ha_floor_mirror_dir() if ha_mirror_root_available()[0] else ""
    return (maps_dir, hd) if hd else (maps_dir,)


def _do_map_clean(mgr, mission=None) -> dict:
    return _with_map_write_lock(mission, _do_map_clean_impl, mgr)


def _do_map_clean_impl(mgr) -> dict:
    src_path = _ensure_raw_map_src()
    if src_path is None:
        return {"success": False, "message": "No map file found"}
    ap = _active_map_paths()
    res_m = float(mgr.meta.get("resolution", 0.05))
    ox, oy = float((mgr.meta.get("origin") or [0.0, 0.0])[0]), float((mgr.meta.get("origin") or [0.0, 0.0])[1])
    with Image.open(src_path) as im:
        raw_arr = np.array(im.convert("L"), dtype=np.uint8)
    maps_dir = ap["maps_dir"]
    aux = load_aux_layers(maps_dir, raw_arr.shape)
    bumper_mask = rasterize_bumper_overhangs(load_sensor_features(ap["sensor_features_json"]), raw_arr.shape[0], raw_arr.shape[1], res_m, ox, oy, min_hits=2)
    rec = reconstruct_multilayer_maps(raw_arr, resolution=res_m, aux_layers=aux, bumper_mask=bumper_mask, meta=mgr.meta)
    persist_furniture_outlines(rec.get("furniture_outlines", []), _outline_persist_dirs(maps_dir))
    layers = rebuild_layers_from_clean(rec["lidar"], rec["display"], maps_dir, res_m, ox, oy, raw_arr=raw_arr, aux_layers=aux, islands=rec["islands"], specular_mask=rec["specular_mask"], nav_arr=rec["nav"], bake_features_to_nav=False)
    _remove_live_env_files()
    _refresh_after_map_change(mgr)
    return {"success": True, **rec["stats"], "layers": layers}


_RESTORE_LAYER_FILES = ("map_lidar.pgm", "map_lidar.yaml", "map_ir.pgm", "map_ir.yaml")


def _mirror_restored_layers(maps_dir: str, hd: str, include_raw: bool = False) -> None:
    from web.routes_map_helpers import safe_mirror_restored_layers
    safe_mirror_restored_layers(maps_dir, hd, include_raw, _RESTORE_LAYER_FILES, _copy_map_atomic)


def _clear_restored_aux(maps_dir: str, hd: str) -> None:
    clear_aux_layers(maps_dir)
    for d in ((maps_dir, hd) if hd else (maps_dir,)):
        _remove_file_quiet(os.path.join(d, "furniture_outlines.json"))
    for name in _RESTORE_LAYER_FILES:
        _remove_file_quiet(os.path.join(maps_dir, name))


def _do_map_restore_raw(mgr, mission=None) -> dict:
    return _with_map_write_lock(mission, _do_map_restore_raw_impl, mgr)


def _do_map_restore_raw_impl(mgr) -> dict:
    ap = _active_map_paths()
    if not os.path.exists(ap["map_raw_pgm"]):
        return {"success": False, "message": "No raw backup map found"}
    from web.paths import ha_floor_mirror_dir
    from map_layers import ensure_map_layers
    hd = ha_floor_mirror_dir()
    _copy_map_atomic(ap["map_raw_pgm"], ap["map_pgm"])
    _copy_map_atomic(ap["map_raw_pgm"], ap["map_display_pgm"])
    _clear_restored_aux(ap["maps_dir"], hd)
    ensure_map_layers(ap["maps_dir"])
    _mirror_restored_layers(ap["maps_dir"], hd)
    _remove_live_env_files()
    _refresh_after_map_change(mgr)
    return {"success": True, "message": "Restored raw map backup"}


def _patch_targets(include_raw: bool) -> list:
    ap = _active_map_paths()
    cands = [ap["map_pgm"], ap["map_display_pgm"], ap["map_lidar_pgm"]]
    if include_raw:
        cands.append(ap["map_raw_pgm"])
    return [p for p in cands if os.path.exists(p)]


def _do_map_patch_cells(mgr, patches: list, include_raw: bool, mission=None) -> dict:
    return _with_map_write_lock(mission, _do_map_patch_cells_impl, mgr, patches, include_raw)


def _do_map_patch_cells_impl(mgr, patches: list, include_raw: bool) -> dict:
    from web.paths import ha_floor_mirror_dir
    from web.routes_map_helpers import safe_recompute_rooms
    from web.routes_zones import bump_zones_version
    ap = _active_map_paths()
    changed = {os.path.basename(p): _apply_patches_to_file(p, patches) for p in _patch_targets(include_raw)}
    _mirror_restored_layers(ap["maps_dir"], ha_floor_mirror_dir(), include_raw=include_raw)
    _remove_live_env_files()
    rooms = safe_recompute_rooms(mgr, ap["map_pgm"])
    bump_zones_version(mgr)
    _refresh_patched_map_meta(mgr, ap)
    if mgr.is_running() and not mgr.get_live_state(force=True)["status"].get("engaged"):
        mgr.stop_stack()
    return {"success": True, "patched": changed, "room_count": len(rooms)}


def _map_layers_payload(mgr) -> dict:
    ap = _active_map_paths()
    feats = load_sensor_features(ap["sensor_features_json"])
    counts = {}
    for f in feats:
        k = str(f.get("kind") or "unknown")
        counts[k] = counts.get(k, 0) + 1
    return {
        "resolution": float(mgr.meta.get("resolution", 0.05)),
        "origin": mgr.meta.get("origin"),
        "layers": {
            "nav": os.path.exists(ap["map_pgm"]),
            "lidar": os.path.exists(ap["map_lidar_pgm"]),
            "ir": os.path.exists(ap["map_ir_pgm"]),
            "display": os.path.exists(ap["map_display_pgm"]),
        },
        "feature_counts": counts,
        "features": feats,
    }


def _rebuild_ir_after_feature_delete(mgr, new_feats: list, maps_dir: str):
    ap = _active_map_paths()
    with Image.open(ap["map_lidar_pgm"]) as lim, Image.open(ap["map_pgm"]) as nim:
        lid_arr = np.array(lim.convert("L"), dtype=np.uint8)
        nav_arr = np.array(nim.convert("L"), dtype=np.uint8)
    res = float(mgr.meta.get("resolution", 0.05))
    ox, oy = float((mgr.meta.get("origin") or [0.0, 0.0])[0]), float((mgr.meta.get("origin") or [0.0, 0.0])[1])
    ir_arr = build_ir_layer_array(new_feats, lid_arr.shape[0], lid_arr.shape[1], res, ox, oy, lidar_arr=lid_arr)
    _overlay_aux_ir_layers(ir_arr, load_aux_layers(maps_dir, lid_arr.shape) or {}, None)
    _mark_nav_lidar_discrepancies(ir_arr, nav_arr, lid_arr, res)
    _atomic_save_pgm(ap["map_ir_pgm"], ir_arr)
    _mirror_to_ha(ap["map_ir_pgm"], maps_dir)


def _rebuild_ir_if_present(mgr, ap: dict, new_feats: list, maps_dir: str) -> None:
    if os.path.exists(ap["map_lidar_pgm"]) and os.path.exists(ap["map_pgm"]):
        _rebuild_ir_after_feature_delete(mgr, new_feats, maps_dir)


def _delete_sensor_feature_impl(mgr, fid: str) -> dict:
    ap = _active_map_paths()
    existing = load_sensor_features(ap["sensor_features_json"])
    new_feats = [f for f in existing if f.get("id") != fid]
    if len(new_feats) == len(existing):
        return {"success": False, "error": f"Feature '{fid}' not found", "_status": 404}
    if not save_sensor_features(new_feats, ap["sensor_features_json"]):
        return {"success": False, "error": "Failed to save sensor_features.json", "_status": 500}
    _mirror_to_ha(ap["sensor_features_json"], ap["maps_dir"])
    _rebuild_ir_if_present(mgr, ap, new_feats, ap["maps_dir"])
    return {"success": True, "remaining": len(new_feats)}


def _delete_sensor_feature_sync(mgr, fid: str, mission=None) -> dict:
    if not fid:
        return {"success": False, "error": "Feature id is required"}
    return _with_map_write_lock(mission, _delete_sensor_feature_impl, mgr, fid)


def _should_use_live_map(layer: str, stack_mode: str) -> bool:
    return layer in ("slam", "composite") and stack_mode in ("mapping", "remap")


def _render_non_slam_map(mgr, live_png, layer: str, show_lidar: bool, show_ir: bool, layer_flags):
    return live_png if live_png is not None else _render_static_map_png(layer, mgr.meta, show_lidar, show_ir, layer_flags=layer_flags)


def _slam_png_result(live_png):
    return live_png, (200 if live_png is not None else 404)


def _map_png_response_sync(mgr, layer: str, show_lidar: bool, show_ir: bool, layer_flags: dict = None):
    live_png = mgr.get_live_map_png() if _should_use_live_map(layer, mgr.stack_mode) else None
    if layer == "slam":
        return _slam_png_result(live_png)
    return _render_non_slam_map(mgr, live_png, layer, show_lidar, show_ir, layer_flags), 200


_MAPPING_OP_LOCK = threading.Lock()


def _mission_busy_label(mission) -> str:
    ms_state = (mission.get_status() or {}).get("state") or "starting"
    return "starting" if ms_state == "idle" else str(ms_state)
def _quiet_remap_body_err(mission, data: dict):
    if not isinstance(data, dict): return "Request body must be a JSON object"
    return f"Cannot start quiet remap while mission is {_mission_busy_label(mission)}" if mission_is_busy(mission) else None
def _quiet_remap_opts_res(data: dict, zone_ids, ls: float) -> tuple:
    flags, ferr = _parse_bool_fields(data, (("auto_save", True), ("skip_furniture_loops", True)))
    return (None, ferr, 400) if ferr is not None else ({"zone_ids": zone_ids, "lane_spacing_m": ls, **flags}, None, 200)
def _validate_quiet_remap_req_status(mission, data: dict) -> tuple:
    if not isinstance(data, dict): return None, "Request body must be a JSON object", 400
    if mission_is_busy(mission): return None, f"Cannot start quiet remap while mission is {_mission_busy_label(mission)}", 409
    zone_ids = data.get("zone_ids")
    if _invalid_zone_ids(zone_ids): return None, "zone_ids must be a non-empty list when provided", 400
    ls, err = _parse_lane_spacing_opt(data)
    return (None, err, 400) if err is not None else _quiet_remap_opts_res(data, zone_ids, ls)
def _validate_quiet_remap_req(mission, data: dict):
    opts, err, _code = _validate_quiet_remap_req_status(mission, data)
    return opts, err


def _launch_quiet_remap_mission(mgr, mission, opts: dict) -> dict:
    try:
        ms = mission.start(zone_ids=opts["zone_ids"], vacuum=False, brush=False, dock_after=True, lane_spacing_m=opts["lane_spacing_m"], remap_mode=True, remap_auto_save=opts["auto_save"], skip_furniture_loops=opts["skip_furniture_loops"], _lock_held=True)
    except Exception as exc:
        mgr.stop_stack()
        return {"success": False, "message": f"Quiet remap start failed: {exc}"}
    if not ms.get("success"):
        mgr.stop_stack()
        return ms
    return {**ms, "mode": "quiet_remap", "stack_mode": mgr.stack_mode}


def _dock_only_busy(mgr) -> bool:
    from web.routes_control import is_dock_job_running
    return (getattr(mgr, "docking_active", False) is True) or is_dock_job_running()
def _map_start_precheck_locked(mgr):
    from web.bridge_op_guards import calib_nav_busy_nonblocking
    from web.routes_control import _bridge_startup_busy_msg_locked
    if calib_nav_busy_nonblocking({"calibrator": getattr(mgr, "calibrator", None)}, mgr): return {"success": False, "message": "Stop hardware calibration before starting mapping", "_status": 409}
    if (b := _bridge_startup_busy_msg_locked(mgr)) is not None: return {"success": False, "message": f"{b} before starting mapping", "_status": 409}
    if getattr(mgr, "nav_state", "") == "navigating": return {"success": False, "message": "Stop active navigation before starting mapping", "_status": 409}
    return {"success": False, "message": "Stop active docking before starting mapping", "_status": 409} if _dock_only_busy(mgr) else None
def _map_start_precheck_err(mgr):
    from web.routes_control import _BRIDGE_OP_LOCK; from web.standby_helpers import _is_ros2_cmd_vel_backend
    if _is_ros2_cmd_vel_backend(): return {"success": False, "message": "Mapping is not supported on ros2_cmd_vel backend", "_status": 409}
    with _BRIDGE_OP_LOCK: return _map_start_precheck_locked(mgr)
def _start_quiet_remap_locked(mgr, mission, data: dict) -> dict:
    pre = _map_start_precheck_err(mgr)
    if pre is not None: return pre
    opts, err, err_code = _validate_quiet_remap_req_status(mission, data)
    if err is not None:
        return {"success": False, "message": err, "_status": err_code}
    rem = mgr.start_quiet_remap(timeout_s=50.0)
    return _launch_quiet_remap_mission(mgr, mission, opts) if rem.get("success") else rem


def _start_quiet_remap_sync(mgr, mission, data: dict) -> dict:
    if not _MAPPING_OP_LOCK.acquire(blocking=False):
        return {"success": False, "message": "Another mapping operation is already in progress", "_status": 409}
    try: return _start_quiet_remap_locked(mgr, mission, data)
    finally: _MAPPING_OP_LOCK.release()
def _start_standard_mapping_locked(mgr, mission, data: dict, mode: str) -> dict:
    pre = _map_start_precheck_err(mgr)
    if pre is not None: return pre
    if mission_is_busy(mission):
        return {"success": False, "message": "Stop active cleaning mission before starting mapping", "_status": 409}
    flags, ferr = _parse_bool_fields(data, (("dry_run", False), ("auto_save", True), ("auto_calibrate", False)))
    if ferr is not None:
        return {"success": False, "message": ferr, "_status": 400}
    return mgr.start_mapping(mode, flags["dry_run"], 35.0, flags["auto_save"], flags["auto_calibrate"])


def _start_mapping_mode_sync(mgr, mission, data: dict) -> dict:
    mode, err = _parse_mapping_mode(data)
    if err is not None:
        return {"success": False, "message": err, "_status": 400}
    if mode in ("quiet_remap", "auto_remap"):
        return _start_quiet_remap_sync(mgr, mission, data)
    return _with_mapping_lock(_start_standard_mapping_locked, mgr, mission, data, mode)


def _cancel_remap_mission(mission) -> bool:
    mission.cancel()
    t = getattr(mission, "thread", None)
    if t is not None and t.is_alive() is True:
        t.join(timeout=5.0)
        return t.is_alive() is not True
    return True


def _remap_thread_alive(mgr, mission) -> bool:
    if getattr(mgr, "stack_mode", "") != "remap":
        return False
    t = getattr(mission, "thread", None)
    return t is not None and t.is_alive() is True


def _try_stop_mapping_once(mgr, mission):
    if getattr(mgr, "stack_mode", "") == "remap" and not _cancel_remap_mission(mission):
        return {"success": False, "message": "Quiet remap mission is still stopping or saving; retry shortly", "_status": 409}
    with _MAPPING_OP_LOCK:
        return None if _remap_thread_alive(mgr, mission) else mgr.stop_mapping()


def _stop_mapping_sync(mgr, mission) -> dict:
    for _ in range(3):
        res = _try_stop_mapping_once(mgr, mission)
        if res is not None:
            return res
    return {"success": False, "message": "Quiet remap mission is still stopping; retry shortly", "_status": 409}


def _save_mapping_sync(mgr) -> dict:
    if not _MAPPING_OP_LOCK.acquire(blocking=False):
        return {"success": False, "message": "Another mapping operation is already in progress", "_status": 409}
    try:
        return mgr.save_mapping()
    finally:
        _MAPPING_OP_LOCK.release()


async def _handle_map_png_req(request, mgr):
    from web.routes_map_helpers import map_png_call
    raw_layer = (request.query.get("layer") or "composite").strip().lower()
    layer = raw_layer if raw_layer in ("composite", "nav", "lidar", "ir", "slam") else "composite"
    show_lidar, show_ir, layer_flags = _parse_layer_flags(request.query)
    return await map_png_call(run_bg, _map_png_response_sync, mgr, layer, show_lidar, show_ir, layer_flags)


async def _handle_explore_status_req(mgr):
    res = await run_bg(lambda: mgr.call_driver("GET", "/internal/mapping/explore_status", None, 5.0) if mgr.is_running() else {"state": "idle", "running": False})
    return web.json_response(res)


async def _handle_delete_sensor_feature_req(request, mgr, mission=None):
    from web.routes_map_helpers import map_json_call
    fid = (request.query.get("id") or "").strip()
    if not fid: return web.json_response({"success": False, "error": "Feature id is required"}, status=400)
    return await map_json_call(run_bg, _delete_sensor_feature_sync, mgr, fid, mission)


def _register_layer_routes(app, mgr, mission=None):
    app.router.add_get("/api/map.png", lambda r: _handle_map_png_req(r, mgr))
    app.router.add_get("/api/map/layers", lambda _: _json_bg(_map_layers_payload, mgr))
    app.router.add_get("/api/mapping/explore_status", lambda _: _handle_explore_status_req(mgr))
    app.router.add_delete("/api/map/sensor_features", lambda r: _handle_delete_sensor_feature_req(r, mgr, mission))


def _render_cleaned_png(mgr, mission) -> bytes:
    tr = mission.active_tracker
    if tr is not None:
        return tr.render_png()
    buf = io.BytesIO()
    Image.new("RGBA", (int(mgr.meta.get("width", 160)), int(mgr.meta.get("height", 160))), (0, 0, 0, 0)).save(buf, format="PNG")
    return buf.getvalue()


def _driver_reset_live_env_ok(mgr) -> dict | None:
    res = mgr.call_driver("POST", "/internal/live_env/reset", {}, timeout=5.0)
    return res if res.get("success") else None


def _reset_live_env_sync(mgr) -> dict:
    if mgr.is_running() and (res := _driver_reset_live_env_ok(mgr)) is not None:
        return res
    _remove_live_env_files()
    return {"success": True, "message": "Live environment overlay cleared"}


async def _handle_map_start_req(request, mgr, mission):
    from web.routes_zones import _read_json_obj_strict
    data, body_err = await _read_json_obj_strict(request)
    if body_err is not None:
        return web.json_response({"success": False, "message": body_err}, status=400)
    from web.routes_map_helpers import map_json_call
    return await map_json_call(run_bg, _start_mapping_mode_sync, mgr, mission, data)


async def _handle_map_patch_cells_req(request, mgr, mission=None):
    from web.routes_zones import _read_json_obj_strict
    data, body_err = await _read_json_obj_strict(request)
    if body_err is not None:
        return web.json_response({"error": body_err}, status=400)
    patches = _extract_valid_patches(data)
    if patches is None:
        return web.json_response({"error": "valid patches list required"}, status=400)
    flags, ferr = _parse_bool_fields(data, (("include_raw", False),))
    if ferr is not None:
        return web.json_response({"error": ferr}, status=400)
    from web.routes_map_helpers import map_json_call
    return await map_json_call(run_bg, _do_map_patch_cells, mgr, patches, flags["include_raw"], mission)


async def _handle_cleaned_req(mgr, mission):
    return web.Response(body=await run_bg(_render_cleaned_png, mgr, mission), content_type="image/png")


def register_map_routes(app, mgr, mission):
    """Register map image, live-env, cleanup, and SLAM mapping endpoints."""
    _register_layer_routes(app, mgr, mission)
    app.router.add_get("/api/cleaned.png", lambda _: _handle_cleaned_req(mgr, mission))
    app.router.add_post("/api/map/clean", lambda _: _json_bg(_do_map_clean, mgr, mission))
    app.router.add_post("/api/map/reset_live_env", lambda _: _json_bg(_reset_live_env_sync, mgr))
    app.router.add_post("/api/map/patch_cells", lambda r: _handle_map_patch_cells_req(r, mgr, mission))
    app.router.add_post("/api/map/restore_raw", lambda _: _json_bg(_do_map_restore_raw, mgr, mission))
    app.router.add_post("/api/mapping/start", lambda r: _handle_map_start_req(r, mgr, mission))
    app.router.add_post("/api/mapping/save", lambda _: _json_bg(_save_mapping_sync, mgr))
    app.router.add_post("/api/mapping/stop", lambda _: _json_bg(_stop_mapping_sync, mgr, mission))
