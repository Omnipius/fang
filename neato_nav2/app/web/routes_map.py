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
from map_layers import (
    IR_AGREES, IR_CLOSER_LOW, IR_PASSTHROUGH_BARRIER, IR_RECESSED,
    MAP_IR_PGM, MAP_LIDAR_PGM, SENSOR_FEATURES_JSON,
    clear_aux_layers, load_aux_layers, load_sensor_features,
    rebuild_layers_from_clean, save_sensor_features,
)
from web.config import (
    LIVE_ENV_DELTA, LIVE_ENV_PGM, LIVE_ENV_YAML,
    MAP_DISPLAY_PGM, MAP_PGM, MAP_RAW_PGM, load_map_meta,
)
from web.routes_control import run_bg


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


def _overlay_sensor_markers(rgb: np.ndarray, meta: dict):
    feats = load_sensor_features(SENSOR_FEATURES_JSON)
    if not feats:
        return
    h, w = rgb.shape[:2]
    res = float(meta.get("resolution", 0.05))
    ox, oy = float((meta.get("origin") or [0.0, 0.0])[0]), float((meta.get("origin") or [0.0, 0.0])[1])
    for f in feats:
        _paint_feature_marker(rgb, f, h, w, res, ox, oy)


def _render_ir_layer_png() -> bytes:
    buf = io.BytesIO()
    has_ir = os.path.exists(MAP_IR_PGM)
    src = MAP_IR_PGM if has_ir else MAP_PGM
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


def _pick_layer_pgm(layer: str) -> str:
    if layer == "lidar" and os.path.exists(MAP_LIDAR_PGM):
        return MAP_LIDAR_PGM
    if layer == "nav":
        return MAP_PGM
    return MAP_DISPLAY_PGM if os.path.exists(MAP_DISPLAY_PGM) else MAP_PGM


def _apply_live_env_tint(rgb: np.ndarray):
    if not (os.path.exists(LIVE_ENV_PGM) and os.path.exists(MAP_PGM)):
        return
    try:
        with Image.open(MAP_PGM) as bim, Image.open(LIVE_ENV_PGM) as lim:
            base_arr = np.array(bim.convert("L"))
            live_arr = np.array(lim.convert("L"))
        if base_arr.shape == rgb.shape[:2] and live_arr.shape == rgb.shape[:2]:
            rgb[(base_arr >= 100) & (live_arr < 100)] = (220, 38, 38)
            rgb[(base_arr < 230) & (live_arr >= 230)] = (246, 250, 252)
    except Exception:
        pass


def _load_ir_array(shape: tuple):
    if not os.path.exists(MAP_IR_PGM):
        return None
    with Image.open(MAP_IR_PGM) as iim:
        ir_arr = np.array(iim.convert("L"))
    return ir_arr if ir_arr.shape == shape else None


def _overlay_lidar_layer(rgb: np.ndarray, nav_arr: np.ndarray):
    lidar_src = MAP_LIDAR_PGM if os.path.exists(MAP_LIDAR_PGM) else None
    disp_src = MAP_DISPLAY_PGM if os.path.exists(MAP_DISPLAY_PGM) else None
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


def _render_composite_map_png(meta: dict = None, show_lidar: bool = True, show_ir: bool = True) -> bytes:
    buf = io.BytesIO()
    with Image.open(MAP_PGM) as im:
        nav_arr = np.array(im.convert("L"))
    rgb = np.full((*nav_arr.shape, 3), (148, 163, 184), dtype=np.uint8)
    rgb[nav_arr >= 230] = (248, 250, 252)
    rgb[nav_arr < 100] = (71, 85, 105)
    lidar_occ = _overlay_lidar_layer(rgb, nav_arr) if show_lidar else None
    ir_arr = _load_ir_array(rgb.shape[:2]) if show_ir else None
    if show_ir:
        _overlay_ir_agreement(rgb, ir_arr, lidar_occ)
    _apply_live_env_tint(rgb)
    if show_ir:
        _overlay_ir_discrepancies(rgb, ir_arr)
        if meta:
            _overlay_sensor_markers(rgb, meta)
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _render_static_map_png(layer: str = "composite", meta: dict = None, show_lidar: bool = True, show_ir: bool = True) -> bytes:
    if layer == "ir":
        return _render_ir_layer_png()
    if layer == "composite" and os.path.exists(MAP_PGM):
        return _render_composite_map_png(meta=meta, show_lidar=show_lidar, show_ir=show_ir)
    buf = io.BytesIO()
    with Image.open(_pick_layer_pgm(layer)) as im:
        rgb = np.array(im.convert("RGB"))
    if layer == "composite":
        _apply_live_env_tint(rgb)
        if meta:
            _overlay_sensor_markers(rgb, meta)
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _remove_live_env_files():
    for p in (LIVE_ENV_DELTA, LIVE_ENV_PGM, LIVE_ENV_YAML):
        try:
            if os.path.exists(p):
                os.remove(p)
        except Exception:
            pass


def _copy_map_atomic(src: str, dst: str):
    tmp = f"{dst}.tmp.{os.getpid()}.pgm"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _apply_patches_to_file(path: str, patches: list) -> str:
    with Image.open(path) as im:
        arr = np.array(im.convert("L"), dtype=np.uint8)
    h, w = arr.shape
    for p in patches:
        r0, r1 = max(0, int(p["r0"])), min(h, int(p["r1"]))
        c0, c1 = max(0, int(p["c0"])), min(w, int(p["c1"]))
        val = max(0, min(255, int(p["val"])))
        if r0 < r1 and c0 < c1:
            arr[r0:r1, c0:c1] = val
    tmp_p = f"{path}.tmp.{os.getpid()}.pgm"
    Image.fromarray(arr, mode="L").save(tmp_p, format="PPM")
    os.replace(tmp_p, path)
    return f"{w}x{h}"


def _refresh_after_map_change(mgr):
    mgr.meta = load_map_meta()
    mgr.zones_mgr.recompute_rooms(mgr.meta, MAP_PGM)
    if mgr.mqtt_bridge:
        mgr.mqtt_bridge.publish_discovery()
    if mgr.is_running() and not mgr.get_live_state(force=True)["status"].get("engaged"):
        mgr.stop_stack()


def _do_map_clean(mgr) -> dict:
    if not _MAPPING_OP_LOCK.acquire(blocking=False):
        return {"success": False, "message": "Another mapping operation is already in progress"}
    try:
        res_m = float(mgr.meta.get("resolution", 0.05))
        ox, oy = float((mgr.meta.get("origin") or [0.0, 0.0])[0]), float((mgr.meta.get("origin") or [0.0, 0.0])[1])
        src_path = MAP_RAW_PGM if os.path.exists(MAP_RAW_PGM) else MAP_PGM
        if not os.path.exists(src_path):
            return {"success": False, "message": "No map file found"}
        if not os.path.exists(MAP_RAW_PGM) and os.path.exists(MAP_PGM):
            _copy_map_atomic(MAP_PGM, MAP_RAW_PGM)
        with Image.open(src_path) as im:
            raw_arr = np.array(im.convert("L"), dtype=np.uint8)
        maps_dir = os.path.dirname(MAP_PGM)
        aux = load_aux_layers(maps_dir, raw_arr.shape)
        rec = reconstruct_multilayer_maps(raw_arr, resolution=res_m, aux_layers=aux)
        layers = rebuild_layers_from_clean(
            rec["nav"], rec["display"], maps_dir, res_m, ox, oy,
            raw_arr=raw_arr, aux_layers=aux, islands=rec["islands"], specular_mask=rec["specular_mask"],
        )
        _refresh_after_map_change(mgr)
        return {"success": True, **rec["stats"], "layers": layers}
    finally:
        _MAPPING_OP_LOCK.release()


def _do_map_restore_raw(mgr) -> dict:
    if not os.path.exists(MAP_RAW_PGM):
        return {"success": False, "message": "No raw backup map found"}
    clear_aux_layers(os.path.dirname(MAP_PGM))
    _copy_map_atomic(MAP_RAW_PGM, MAP_PGM)
    _copy_map_atomic(MAP_RAW_PGM, MAP_DISPLAY_PGM)
    _refresh_after_map_change(mgr)
    return {"success": True, "message": "Restored raw map backup"}


def _do_map_patch_cells(mgr, patches: list, include_raw: bool) -> dict:
    targets = [MAP_PGM]
    if os.path.exists(MAP_DISPLAY_PGM):
        targets.append(MAP_DISPLAY_PGM)
    if include_raw and os.path.exists(MAP_RAW_PGM):
        targets.append(MAP_RAW_PGM)
    changed = {os.path.basename(p): _apply_patches_to_file(p, patches) for p in targets if os.path.exists(p)}
    _remove_live_env_files()
    rooms = mgr.zones_mgr.recompute_rooms(mgr.meta, MAP_PGM)
    return {"success": True, "patched": changed, "room_count": len(rooms)}


def _map_layers_payload(mgr) -> dict:
    feats = load_sensor_features(SENSOR_FEATURES_JSON)
    counts = {}
    for f in feats:
        k = str(f.get("kind") or "unknown")
        counts[k] = counts.get(k, 0) + 1
    return {
        "resolution": float(mgr.meta.get("resolution", 0.05)),
        "origin": mgr.meta.get("origin"),
        "layers": {
            "nav": os.path.exists(MAP_PGM),
            "lidar": os.path.exists(MAP_LIDAR_PGM),
            "ir": os.path.exists(MAP_IR_PGM),
            "display": os.path.exists(MAP_DISPLAY_PGM),
        },
        "feature_counts": counts,
        "features": feats,
    }


def _delete_sensor_feature_sync(mgr, fid: str) -> dict:
    feats = load_sensor_features(SENSOR_FEATURES_JSON)
    new_feats = [f for f in feats if f.get("id") != fid] if fid else []
    save_sensor_features(new_feats, SENSOR_FEATURES_JSON)
    if os.path.exists(MAP_LIDAR_PGM) and os.path.exists(MAP_DISPLAY_PGM):
        with Image.open(MAP_LIDAR_PGM) as lim, Image.open(MAP_DISPLAY_PGM) as dim:
            rebuild_layers_from_clean(
                np.array(lim.convert("L"), dtype=np.uint8),
                np.array(dim.convert("L"), dtype=np.uint8),
                os.path.dirname(MAP_PGM),
                float(mgr.meta.get("resolution", 0.05)),
                float((mgr.meta.get("origin") or [0.0, 0.0])[0]),
                float((mgr.meta.get("origin") or [0.0, 0.0])[1]),
            )
    return {"success": True, "remaining": len(new_feats)}


def _map_png_response_sync(mgr, layer: str, show_lidar: bool, show_ir: bool):
    use_live = (layer == "slam" and mgr.stack_mode in ("mapping", "remap")) or (
        layer == "composite" and show_lidar and show_ir and mgr.stack_mode == "mapping"
    )
    live_png = mgr.get_live_map_png() if use_live else None
    if layer == "slam":
        return live_png, (200 if live_png is not None else 404)
    body = live_png if live_png is not None else _render_static_map_png(layer, mgr.meta, show_lidar, show_ir)
    return body, 200


_MAPPING_OP_LOCK = threading.Lock()


def _validate_quiet_remap_req(mission, data: dict):
    if not isinstance(data, dict):
        return None, "Request body must be a JSON object"
    ms_state = (mission.get_status() or {}).get("state")
    if ms_state in ("running", "recharging", "stopping"):
        return None, f"Cannot start quiet remap while mission is {ms_state}"
    zone_ids = data.get("zone_ids")
    if zone_ids is not None and (not isinstance(zone_ids, list) or len(zone_ids) == 0):
        return None, "zone_ids must be a non-empty list when provided"
    try:
        lane_spacing_m = float(data.get("lane_spacing_m", 0.50))
    except (TypeError, ValueError):
        return None, "lane_spacing_m must be a finite number"
    if not math.isfinite(lane_spacing_m) or not (0.15 <= lane_spacing_m <= 1.50):
        return None, "lane_spacing_m must be between 0.15 and 1.50"
    return {
        "zone_ids": zone_ids,
        "lane_spacing_m": lane_spacing_m,
        "auto_save": bool(data.get("auto_save", True)),
        "skip_furniture_loops": bool(data.get("skip_furniture_loops", True)),
    }, None


def _start_quiet_remap_sync(mgr, mission, data: dict) -> dict:
    if not _MAPPING_OP_LOCK.acquire(blocking=False):
        return {"success": False, "message": "Another mapping operation is already in progress"}
    try:
        opts, err = _validate_quiet_remap_req(mission, data)
        if err is not None:
            return {"success": False, "message": err}
        rem = mgr.start_quiet_remap(timeout_s=50.0)
        if not rem.get("success"):
            return rem
        try:
            ms = mission.start(
                zone_ids=opts["zone_ids"],
                vacuum=False,
                brush=False,
                dock_after=True,
                lane_spacing_m=opts["lane_spacing_m"],
                remap_mode=True,
                remap_auto_save=opts["auto_save"],
                skip_furniture_loops=opts["skip_furniture_loops"],
            )
        except Exception as exc:
            mgr.stop_stack()
            return {"success": False, "message": f"Quiet remap start failed: {exc}"}
        if not ms.get("success"):
            mgr.stop_stack()
            return ms
        return {**ms, "mode": "quiet_remap", "stack_mode": mgr.stack_mode}
    finally:
        _MAPPING_OP_LOCK.release()


def _start_mapping_mode_sync(mgr, mission, data: dict) -> dict:
    mode = str(data.get("mode", "stock_clean"))
    if mode in ("quiet_remap", "auto_remap"):
        return _start_quiet_remap_sync(mgr, mission, data)
    if not _MAPPING_OP_LOCK.acquire(blocking=False):
        return {"success": False, "message": "Another mapping operation is already in progress"}
    try:
        return mgr.start_mapping(mode, bool(data.get("dry_run", False)), 35.0, bool(data.get("auto_save", True)), bool(data.get("auto_calibrate", False)))
    finally:
        _MAPPING_OP_LOCK.release()


def _stop_mapping_sync(mgr, mission) -> dict:
    with _MAPPING_OP_LOCK:
        if mgr.stack_mode == "remap":
            mission.cancel()
            t = getattr(mission, "thread", None)
            if t is not None and t.is_alive():
                t.join(timeout=5.0)
        return mgr.stop_mapping()


def _save_mapping_sync(mgr) -> dict:
    if not _MAPPING_OP_LOCK.acquire(blocking=False):
        return {"success": False, "message": "Another mapping operation is already in progress"}
    try:
        return mgr.save_mapping()
    finally:
        _MAPPING_OP_LOCK.release()


def _register_layer_routes(app, mgr):
    async def h_map(request):
        layer = (request.query.get("layer") or "composite").strip().lower()
        layer = layer if layer in ("composite", "nav", "lidar", "ir", "slam") else "composite"
        show_lidar = (request.query.get("lidar") or "1").strip() not in ("0", "false", "no")
        show_ir = (request.query.get("ir") or "1").strip() not in ("0", "false", "no")
        body, status = await run_bg(_map_png_response_sync, mgr, layer, show_lidar, show_ir)
        if status == 404:
            return web.json_response({"error": "No live SLAM map yet"}, status=404)
        return web.Response(body=body, content_type="image/png")

    async def h_map_layers(_):
        return web.json_response(await run_bg(_map_layers_payload, mgr))

    async def h_sensor_features_del(request):
        fid = (request.query.get("id") or "").strip()
        return web.json_response(await run_bg(_delete_sensor_feature_sync, mgr, fid))

    async def h_explore_status(_):
        res = await run_bg(lambda: mgr.call_driver("GET", "/internal/mapping/explore_status", None, 5.0) if mgr.is_running() else {"state": "idle", "running": False})
        return web.json_response(res)

    app.router.add_get("/api/map.png", h_map)
    app.router.add_get("/api/map/layers", h_map_layers)
    app.router.add_get("/api/mapping/explore_status", h_explore_status)
    app.router.add_delete("/api/map/sensor_features", h_sensor_features_del)


def register_map_routes(app, mgr, mission):
    """Register map image, live-env, cleanup, and SLAM mapping endpoints."""
    _register_layer_routes(app, mgr)

    async def h_cleaned(_):
        def _render():
            tr = mission.active_tracker
            if tr is not None:
                return tr.render_png()
            buf = io.BytesIO()
            Image.new("RGBA", (int(mgr.meta.get("width", 160)), int(mgr.meta.get("height", 160))), (0, 0, 0, 0)).save(buf, format="PNG")
            return buf.getvalue()
        return web.Response(body=await run_bg(_render), content_type="image/png")

    async def h_map_start(request):
        try:
            data = await request.json()
        except Exception:
            data = {}
        if not isinstance(data, dict):
            return web.json_response({"success": False, "message": "JSON object required"}, status=400)
        return web.json_response(await run_bg(_start_mapping_mode_sync, mgr, mission, data))

    async def h_map_reset_live_env(_):
        def _do():
            if mgr.is_running():
                res = mgr.call_driver("POST", "/internal/live_env/reset", {}, timeout=5.0)
                if res.get("success"):
                    return res
            _remove_live_env_files()
            return {"success": True, "message": "Live environment overlay cleared"}
        return web.json_response(await run_bg(_do))

    async def h_map_patch_cells(request):
        try:
            data = await request.json()
        except Exception:
            data = {}
        patches = data.get("patches") or []
        if not isinstance(patches, list) or not patches:
            return web.json_response({"error": "patches list required"}, status=400)
        return web.json_response(await run_bg(_do_map_patch_cells, mgr, patches, bool(data.get("include_raw", False))))

    async def h_map_save(_):
        return web.json_response(await run_bg(_save_mapping_sync, mgr))

    async def h_map_stop(_):
        return web.json_response(await run_bg(_stop_mapping_sync, mgr, mission))

    async def h_map_clean(_):
        return web.json_response(await run_bg(_do_map_clean, mgr))

    async def h_map_restore(_):
        return web.json_response(await run_bg(_do_map_restore_raw, mgr))

    app.router.add_get("/api/cleaned.png", h_cleaned)
    app.router.add_post("/api/map/clean", h_map_clean)
    app.router.add_post("/api/map/reset_live_env", h_map_reset_live_env)
    app.router.add_post("/api/map/patch_cells", h_map_patch_cells)
    app.router.add_post("/api/map/restore_raw", h_map_restore)
    app.router.add_post("/api/mapping/start", h_map_start)
    app.router.add_post("/api/mapping/save", h_map_save)
    app.router.add_post("/api/mapping/stop", h_map_stop)
