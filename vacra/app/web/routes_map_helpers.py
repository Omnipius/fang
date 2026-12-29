# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Pure helper functions for map layer flags, patch validation, and atomic file ops."""

import logging
import math
import os
import re
import shutil

import numpy as np
from PIL import Image


_TRUE_FLAG_STRS = ("1", "true", "yes", "on")
_FALSE_FLAG_STRS = ("0", "false", "no", "off", "0x0")


def _parse_flag_str(raw: str, default: bool) -> bool:
    if raw in _TRUE_FLAG_STRS:
        return True
    if raw in _FALSE_FLAG_STRS:
        return False
    try:
        fv = float(raw)
    except (ValueError, OverflowError):
        return default
    return bool(fv) if math.isfinite(fv) else default


def flag_on(query, key: str, default: bool) -> bool:
    if key not in query:
        return default
    raw = str(query.get(key) or "").strip().lower()
    return default if not raw else _parse_flag_str(raw, default)


def parse_layer_flags(query) -> tuple:
    show_lidar = flag_on(query, "lidar", True)
    show_ir = flag_on(query, "ir", True)
    granular_keys = ("legs", "live_obs", "ir_both", "ir_only", "glass", "low", "recessed")
    if not any(k in query for k in granular_keys):
        return show_lidar, show_ir, None
    flags = {
        "lidar": show_lidar,
        "legs": flag_on(query, "legs", show_lidar),
        "live_obs": flag_on(query, "live_obs", True),
        "ir_both": flag_on(query, "ir_both", show_ir and show_lidar),
        "ir_only": flag_on(query, "ir_only", show_ir),
        "glass": flag_on(query, "glass", show_ir),
        "low": flag_on(query, "low", show_ir),
        "recessed": flag_on(query, "recessed", show_ir),
    }
    return show_lidar, show_ir, flags


def remove_file_quiet(p: str) -> None:
    try:
        if os.path.exists(p):
            os.remove(p)
    except Exception:
        pass


def copy_map_atomic(src: str, dst: str) -> None:
    from web.atomic_io import atomic_copy_file
    atomic_copy_file(src, dst)


def _copy_file_fsync(src: str, dst: str) -> None:
    from web.atomic_io import _fsync_quiet
    with open(src, "rb") as sfp, open(dst, "wb") as dfp:
        shutil.copyfileobj(sfp, dfp)
        _fsync_quiet(dfp)


def _stage_pair_temps(src_pgm: str, src_yaml: str, dst_pgm: str, dst_yaml: str) -> tuple:
    from web.atomic_io import tmp_path_for
    tmp_p, tmp_y = tmp_path_for(dst_pgm), tmp_path_for(dst_yaml)
    try:
        _copy_file_fsync(src_pgm, tmp_p)
        _copy_file_fsync(src_yaml, tmp_y)
        return tmp_p, tmp_y
    except OSError:
        remove_file_quiet(tmp_p)
        remove_file_quiet(tmp_y)
        raise


def _replace_pair_with_rollback(tmp_p: str, tmp_y: str, dst_pgm: str, dst_yaml: str) -> None:
    from web.atomic_io import replace_file_pair_with_rollback
    replace_file_pair_with_rollback(tmp_p, tmp_y, dst_pgm, dst_yaml)


def _same_file_path(src: str, dst: str) -> bool:
    from web.atomic_io import same_dir
    return same_dir(os.path.dirname(src) or ".", os.path.dirname(dst) or ".") and os.path.normcase(os.path.basename(src)) == os.path.normcase(os.path.basename(dst))


def _same_map_pair(src_pgm: str, src_yaml: str, dst_pgm: str, dst_yaml: str) -> bool:
    return _same_file_path(src_pgm, dst_pgm) and _same_file_path(src_yaml, dst_yaml)


def mirror_map_pair_atomic(src_pgm: str, src_yaml: str, dst_dir: str) -> bool:
    """Copy map.pgm and map.yaml into dst_dir as a staged pair with rollback on partial failure."""
    if not (os.path.isfile(src_pgm) and os.path.isfile(src_yaml)):
        return False
    dst_pgm, dst_yaml = os.path.join(dst_dir, "map.pgm"), os.path.join(dst_dir, "map.yaml")
    if _same_map_pair(src_pgm, src_yaml, dst_pgm, dst_yaml):
        return True
    tmp_p = tmp_y = ""
    try:
        tmp_p, tmp_y = _stage_pair_temps(src_pgm, src_yaml, dst_pgm, dst_yaml)
        _replace_pair_with_rollback(tmp_p, tmp_y, dst_pgm, dst_yaml)
        return True
    except OSError:
        remove_file_quiet(tmp_p)
        remove_file_quiet(tmp_y)
        return False


_INT_STR_RE = re.compile(r"^[+-]?\d+$")


def _is_finite_bounded_float(val) -> bool:
    return isinstance(val, float) and math.isfinite(val) and val.is_integer() and abs(val) < 1e18


def _is_exact_num_int(val) -> bool:
    if isinstance(val, int) and not isinstance(val, bool):
        return abs(val) < 10**18
    return _is_finite_bounded_float(val)


def is_int_like(val) -> bool:
    if _is_exact_num_int(val):
        return True
    if not isinstance(val, str):
        return False
    s = val.strip()
    return bool(_INT_STR_RE.match(s)) and len(s.lstrip("+-")) <= 18


def valid_patch_item(p) -> bool:
    return isinstance(p, dict) and all(k in p and is_int_like(p[k]) for k in ("r0", "r1", "c0", "c1", "val"))


def _to_int(val) -> int:
    return int(round(float(val))) if isinstance(val, float) else int(val.strip() if isinstance(val, str) else val)


def apply_one_patch(arr: np.ndarray, p: dict, h: int, w: int) -> None:
    r0, r1 = max(0, _to_int(p["r0"])), min(h, _to_int(p["r1"]))
    c0, c1 = max(0, _to_int(p["c0"])), min(w, _to_int(p["c1"]))
    if r0 < r1 and c0 < c1:
        arr[r0:r1, c0:c1] = max(0, min(255, _to_int(p["val"])))


def apply_patches_to_file(path: str, patches: list) -> str:
    with Image.open(path) as im:
        arr = np.array(im.convert("L"), dtype=np.uint8)
    h, w = arr.shape
    for p in patches:
        apply_one_patch(arr, p, h, w)
    from web.atomic_io import atomic_save_pgm
    atomic_save_pgm(path, arr)
    return f"{w}x{h}"


def parse_lane_spacing_opt(data: dict) -> tuple:
    raw = data.get("lane_spacing_m", 0.50)
    if isinstance(raw, bool):
        return None, "lane_spacing_m must be a finite number"
    try:
        ls = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None, "lane_spacing_m must be a finite number"
    return (ls, None) if (math.isfinite(ls) and 0.15 <= ls <= 1.50) else (None, "lane_spacing_m must be between 0.15 and 1.50")


def is_nonempty_str(z) -> bool:
    return isinstance(z, str) and bool(z.strip())


def invalid_zone_ids(zone_ids) -> bool:
    if zone_ids is None:
        return False
    return not isinstance(zone_ids, list) or not zone_ids or not all(is_nonempty_str(z) for z in zone_ids)


def ensure_mirror_target_dir(hd: str) -> bool:
    if not hd:
        return False
    if os.path.isdir(hd):
        return True
    from web.paths import ha_mirror_root_available
    if not ha_mirror_root_available()[0]:
        return False
    try:
        os.makedirs(hd, exist_ok=True)
        return True
    except OSError:
        return False


def _copy_if_file(src: str, dst: str, copy_fn) -> None:
    if os.path.isfile(src):
        copy_fn(src, dst)


def _copy_restored_companions(maps_dir: str, hd: str, include_raw: bool, layer_files: tuple, copy_fn) -> None:
    for name in restored_mirror_files(include_raw, layer_files):
        if name not in ("map.pgm", "map.yaml"):
            _copy_if_file(os.path.join(maps_dir, name), os.path.join(hd, name), copy_fn)


def _mirror_target_ready(maps_dir: str, hd: str) -> bool:
    from web.atomic_io import same_dir
    return bool(hd) and not same_dir(maps_dir, hd) and ensure_mirror_target_dir(hd)


def safe_mirror_restored_layers(maps_dir: str, hd: str, include_raw: bool, layer_files: tuple, copy_fn) -> None:
    if not _mirror_target_ready(maps_dir, hd):
        return
    import logging
    from web.paths import write_mirror_hash
    try:
        if not mirror_map_pair_atomic(os.path.join(maps_dir, "map.pgm"), os.path.join(maps_dir, "map.yaml"), hd):
            return
        _copy_restored_companions(maps_dir, hd, include_raw, layer_files, copy_fn)
        write_mirror_hash(maps_dir, hd)
    except OSError as exc:
        logging.getLogger("web.routes_map_helpers").warning("Failed to mirror restored map layers to %s: %s", hd, exc)


def restored_mirror_files(include_raw: bool, layer_files: tuple) -> tuple:
    base = ("map.pgm", "map.yaml", "map_display.pgm", *layer_files)
    return (*base, "map.raw.pgm") if include_raw else base


def notify_mqtt_discovery(mgr) -> None:
    bridge = getattr(mgr, "mqtt_bridge", None)
    if not bridge:
        return
    try:
        bridge.publish_discovery()
    except Exception as exc:
        logging.getLogger("web.routes_map_helpers").warning("MQTT discovery refresh failed: %s", exc)


def refresh_patched_map_meta(mgr, ap: dict) -> None:
    if isinstance(getattr(mgr, "meta", None), dict):
        from map_yaml import is_placeholder_map
        mpgm = ap["map_pgm"]
        myaml = ap.get("map_yaml") or os.path.join(ap.get("maps_dir") or os.path.dirname(mpgm), "map.yaml")
        mgr.meta["has_real_map"] = not is_placeholder_map(mpgm, myaml)
    notify_mqtt_discovery(mgr)


def all_patches_valid(patches) -> bool:
    return isinstance(patches, list) and bool(patches) and all(valid_patch_item(p) for p in patches)


def extract_valid_patches(data):
    if not isinstance(data, dict):
        return None
    patches = data.get("patches")
    return patches if all_patches_valid(patches) else None


_VALID_MAPPING_MODES = ("stock_clean", "frontier_explore", "manual", "quiet_remap", "auto_remap")


def _normalize_mode_str(raw) -> tuple:
    if not isinstance(raw, str):
        return None, "mode must be a string"
    mode = raw.strip().lower() or "stock_clean"
    return (mode, None) if mode in _VALID_MAPPING_MODES else (None, f"Unsupported mapping mode: {mode}")


def parse_mapping_mode(data) -> tuple:
    if not isinstance(data, dict):
        return None, "Request body must be a JSON object"
    raw = data.get("mode", "stock_clean") if "mode" in data else "stock_clean"
    return _normalize_mode_str(raw)


_TRUE_STRS = ("1", "true", "yes", "on")
_FALSE_STRS = ("0", "false", "no", "off")


def _parse_bool_num(raw) -> bool:
    try:
        fv = float(raw)
    except OverflowError as exc:
        raise ValueError("Boolean value must be finite") from exc
    if not math.isfinite(fv):
        raise ValueError("Boolean value must be finite")
    return bool(fv)


def _parse_bool_str(raw: str) -> bool:
    norm = raw.strip().lower()
    if norm in _TRUE_STRS:
        return True
    if norm in _FALSE_STRS:
        return False
    if not norm:
        raise ValueError("Invalid boolean string: ''")
    try:
        return _parse_bool_num(float(norm))
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid boolean value: {raw!r}") from exc


def _parse_nonnull_bool(raw, key: str) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        return _parse_bool_str(raw)
    if isinstance(raw, (int, float)):
        return _parse_bool_num(raw)
    raise ValueError(f"Invalid boolean value for '{key}'")


def parse_bool_opt(data: dict, key: str, default: bool) -> bool:
    raw = data.get(key, default) if isinstance(data, dict) else default
    return default if raw is None else _parse_nonnull_bool(raw, key)


def parse_bool_fields(data: dict, specs: tuple) -> tuple:
    out = {}
    try:
        for key, default in specs:
            out[key] = parse_bool_opt(data, key, default)
    except ValueError as exc:
        return None, str(exc)
    return out, None


async def read_strict_json_bool(request, key: str, default: bool) -> tuple:
    from web.routes_zones import _read_json_obj_strict
    body, err = await _read_json_obj_strict(request)
    if err is not None:
        return None, err
    try:
        return parse_bool_opt(body, key, default), None
    except ValueError as exc:
        return None, str(exc)


def _write_keepout_sync_fields(mgr, ok: bool, msg: str, local_err: bool) -> None:
    mgr.keepout_sync_ok = ok
    mgr.keepout_sync_msg = msg
    mgr._keepout_sync_local_err = local_err
    mgr._state_cache_val = None
    mgr._state_cache_ts = 0.0


def set_keepout_sync_state(mgr, ok: bool, msg: str, local_err: bool) -> None:
    """Update keepout sync flags and invalidate state cache atomically."""
    lock = getattr(mgr, "_state_lock", None)
    if lock is None:
        _write_keepout_sync_fields(mgr, ok, msg, local_err)
        return
    with lock:
        _write_keepout_sync_fields(mgr, ok, msg, local_err)


def _keepout_reload_failed(sync_res) -> bool:
    return isinstance(sync_res, dict) and sync_res.get("nav2_reload_ok") is False


def _sync_was_standby(sync_res) -> bool:
    return isinstance(sync_res, dict) and sync_res.get("standby") is True


def _nav_stack_exited(mgr) -> bool:
    fn = getattr(mgr, "is_running", None)
    return bool(callable(fn) and not fn())


def _keepout_fail_resp(msg: str) -> dict:
    return {"success": False, "keepout_sync_ok": False, "nav2_reload_ok": False, "keepout_sync_msg": msg, "message": msg}


def compile_keepout_before_launch(mgr):
    """Compile keepout mask before spawning; fail closed on corrupt zones without clearing live errors."""
    from web.paths import active_paths
    ap = active_paths()
    compiled = mgr.zones_mgr.compile_keepout_mask(mgr.meta, pgm_path=ap["keepout_pgm"], yaml_path=ap["keepout_yaml"])
    if isinstance(compiled, dict) and compiled.get("skipped_corrupt"):
        msg = "Keepout sync skipped (corrupt zones.json)"
        set_keepout_sync_state(mgr, False, msg, True)
        return _keepout_fail_resp(msg)
    return None


def _proc_running_locked(mgr) -> bool:
    proc = getattr(mgr, "proc", None)
    return proc is not None and proc.poll() is None


def _write_standby_keepout(mgr, cnt: int) -> dict:
    msg = f"Standby ({cnt} active)"
    set_keepout_sync_state(mgr, True, msg, False)
    return {"nav2_reload_ok": True, "result": 0, "enabled_keepouts": cnt, "message": msg, "standby": True}


def apply_standby_keepout_if_stopped(mgr, cnt: int):
    """Atomically confirm proc is stopped under _proc_lock before writing Standby keepout state."""
    lock = getattr(mgr, "_proc_lock", None)
    if lock is None:
        return _write_standby_keepout(mgr, cnt)
    with lock:
        return None if _proc_running_locked(mgr) else _write_standby_keepout(mgr, cnt)


def _is_expected_proc(mgr, expected_proc) -> bool:
    if expected_proc is None: return True
    plock = getattr(mgr, "_proc_lock", None)
    if plock is None: return getattr(mgr, "proc", None) is expected_proc
    with plock: return getattr(mgr, "proc", None) is expected_proc
def _stop_proc_atomic(mgr, expected_proc) -> None:
    if expected_proc is None: mgr.stop_stack(); return
    same_fn = getattr(mgr, "stop_proc_if_same", None)
    if callable(same_fn): same_fn(expected_proc)
    elif _is_expected_proc(mgr, expected_proc): mgr.stop_stack()
def _stop_if_matching_live_proc(mgr, keep_stack_on_fail: bool, expected_proc) -> None:
    if expected_proc is not None: _stop_stack_unless_kept(mgr, keep_stack_on_fail, expected_proc=expected_proc)
def _eval_standby_or_exit(mgr, stack_label: str, keep_stack_on_fail: bool, expected_proc=None) -> dict:
    if not _nav_stack_exited(mgr):
        if expected_proc is not None and not _is_expected_proc(mgr, expected_proc):
            return {"success": False, "message": f"{stack_label} was replaced before keepout mask sync"}
        msg = f"{stack_label} missed keepout mask sync"
        set_keepout_sync_state(mgr, False, msg, True)
        _stop_if_matching_live_proc(mgr, keep_stack_on_fail, expected_proc)
        return _keepout_fail_resp(msg)
    _stop_stack_unless_kept(mgr, keep_stack_on_fail, expected_proc=expected_proc)
    return {"success": False, "message": f"{stack_label} exited before keepout mask sync"}
def _stop_stack_unless_kept(mgr, keep_stack_on_fail: bool, expected_proc=None) -> None:
    if not keep_stack_on_fail:
        _stop_proc_atomic(mgr, expected_proc)
def eval_live_keepout_sync(mgr, sync_res, stack_label: str, keep_stack_on_fail: bool = False, expected_proc=None):
    """Validate that a keepout sync actually reloaded a live stack; return error dict or None."""
    if _keepout_reload_failed(sync_res):
        _stop_stack_unless_kept(mgr, keep_stack_on_fail, expected_proc=expected_proc)
        return _keepout_fail_resp(sync_res.get("message") or "Keepout mask sync failed")
    if _sync_was_standby(sync_res) or _nav_stack_exited(mgr):
        return _eval_standby_or_exit(mgr, stack_label, keep_stack_on_fail, expected_proc=expected_proc)
    return None
def finish_nav_ensure_started(mgr, keep_stack_on_fail: bool, expected_proc=None) -> dict:
    """Sync keepout mask after Nav2 wakes; fail closed when stack died or reload fails."""
    import time
    from web.nav2_manager_helpers import mark_nav_idle
    err = eval_live_keepout_sync(mgr, mgr.sync_keepout_mask(), "Nav2 stack", keep_stack_on_fail, expected_proc=expected_proc)
    if err is not None: return err
    if expected_proc is not None and not _is_expected_proc(mgr, expected_proc):
        return {"success": False, "message": "Nav2 stack was replaced during startup"}
    mark_nav_idle(mgr, time.monotonic())
    return {"success": True, "message": "Nav2 stack active"}


def safe_recompute_rooms(mgr, map_pgm: str) -> list:
    """Recompute rooms safely; skip and flag keepout status when zones.json is corrupt."""
    zm = mgr.zones_mgr
    if getattr(zm, "_corrupt_on_disk", False) is True:
        set_keepout_sync_state(mgr, False, "Keepout sync skipped (corrupt zones.json)", True)
        return []
    try:
        return zm.recompute_rooms(mgr.meta, map_pgm)
    except RuntimeError:
        set_keepout_sync_state(mgr, False, "Keepout sync skipped (corrupt zones.json)", True)
        return []


async def map_json_call(run_bg_fn, fn, *args):
    from aiohttp import web
    try:
        res = await run_bg_fn(fn, *args)
    except RuntimeError as exc:
        return web.json_response({"success": False, "error": str(exc)}, status=409)
    except OSError as exc:
        return web.json_response({"success": False, "error": str(exc)}, status=500)
    status = int(res.pop("_status", 200)) if isinstance(res, dict) else 200
    return web.json_response(res, status=status)


async def map_png_call(run_bg_fn, fn, *args):
    from aiohttp import web
    try:
        body, status = await run_bg_fn(fn, *args)
    except RuntimeError as exc:
        return web.json_response({"success": False, "error": str(exc)}, status=409)
    except OSError as exc:
        return web.json_response({"success": False, "error": str(exc)}, status=500)
    return web.json_response({"error": "No live SLAM map yet"}, status=404) if status == 404 else web.Response(body=body, content_type="image/png")
