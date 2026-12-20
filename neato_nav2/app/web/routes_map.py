# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Map rendering, live-env reset/patch, cleaning, restore, and SLAM mapping routes."""

import io
import os
import shutil

from aiohttp import web
import numpy as np
from PIL import Image

from map_cleaner import clean_map_file
from web.config import (
    LIVE_ENV_DELTA,
    LIVE_ENV_PGM,
    LIVE_ENV_YAML,
    MAP_DISPLAY_PGM,
    MAP_PGM,
    MAP_RAW_PGM,
    load_map_meta,
)
from web.routes_control import run_bg


def _render_static_map_png() -> bytes:
    buf = io.BytesIO()
    src_pgm = MAP_DISPLAY_PGM if os.path.exists(MAP_DISPLAY_PGM) else MAP_PGM
    with Image.open(src_pgm) as im:
        rgb = np.array(im.convert("RGB"))
    if os.path.exists(LIVE_ENV_PGM) and os.path.exists(MAP_PGM):
        try:
            with Image.open(MAP_PGM) as bim:
                base_arr = np.array(bim.convert("L"))
            with Image.open(LIVE_ENV_PGM) as lim:
                live_arr = np.array(lim.convert("L"))
            if base_arr.shape == rgb.shape[:2] and live_arr.shape == rgb.shape[:2]:
                rgb[(base_arr >= 100) & (live_arr < 100)] = (32, 92, 168)
                rgb[(base_arr < 230) & (live_arr >= 230)] = (246, 250, 252)
        except Exception:
            pass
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
    res = clean_map_file(MAP_PGM, MAP_RAW_PGM, resolution=float(mgr.meta.get("resolution", 0.05)), display_pgm=MAP_DISPLAY_PGM)
    if os.path.isdir("/homeassistant/neato_nav2"):
        for src, name in ((MAP_PGM, "map.pgm"), (MAP_DISPLAY_PGM, "map_display.pgm")):
            if os.path.exists(src):
                _copy_map_atomic(src, os.path.join("/homeassistant/neato_nav2", name))
    _refresh_after_map_change(mgr)
    return res


def _do_map_restore_raw(mgr) -> dict:
    if not os.path.exists(MAP_RAW_PGM):
        return {"success": False, "message": "No raw backup map found"}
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


def register_map_routes(app, mgr, mission):
    """Register map image, live-env, cleanup, and SLAM mapping endpoints."""

    async def h_cleaned(_):
        def _render():
            tr = mission.active_tracker
            if tr is not None:
                return tr.render_png()
            buf = io.BytesIO()
            Image.new("RGBA", (int(mgr.meta.get("width", 160)), int(mgr.meta.get("height", 160))), (0, 0, 0, 0)).save(buf, format="PNG")
            return buf.getvalue()
        return web.Response(body=await run_bg(_render), content_type="image/png")

    async def h_map(_):
        live_png = await run_bg(mgr.get_live_map_png)
        body = live_png if live_png is not None else await run_bg(_render_static_map_png)
        return web.Response(body=body, content_type="image/png")

    async def h_map_start(request):
        try:
            data = await request.json()
        except Exception:
            data = {}
        return web.json_response(await run_bg(mgr.start_mapping, str(data.get("mode", "stock_clean")), bool(data.get("dry_run", False)), 35.0))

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
        return web.json_response(await run_bg(mgr.save_mapping))

    async def h_map_stop(_):
        return web.json_response(await run_bg(mgr.stop_mapping))

    async def h_map_clean(_):
        return web.json_response(await run_bg(_do_map_clean, mgr))

    async def h_map_restore(_):
        return web.json_response(await run_bg(_do_map_restore_raw, mgr))

    app.router.add_get("/api/map.png", h_map)
    app.router.add_get("/api/cleaned.png", h_cleaned)
    app.router.add_post("/api/map/clean", h_map_clean)
    app.router.add_post("/api/map/reset_live_env", h_map_reset_live_env)
    app.router.add_post("/api/map/patch_cells", h_map_patch_cells)
    app.router.add_post("/api/map/restore_raw", h_map_restore)
    app.router.add_post("/api/mapping/start", h_map_start)
    app.router.add_post("/api/mapping/save", h_map_save)
    app.router.add_post("/api/mapping/stop", h_map_stop)
