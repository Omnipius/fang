# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Centralized data directory resolution, multi-floor layout, and idempotent legacy migration."""

from datetime import datetime, timezone
import hashlib
import json
import os
import re
import shutil
import threading

DEFAULT_FLOOR_ID = "main_floor"
_DEFAULT_FLOOR_NAME = "Main Floor"
_APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PLACEHOLDER_MAPS_DIR = "/app/maps" if os.path.isdir("/app/maps") else os.path.abspath(os.path.join(_APP_DIR, "..", "maps"))


def app_script_path(name: str) -> str:
    """Resolve ROS 2 launch script path for both Docker (/app) and standalone checkouts."""
    docker_p = os.path.join("/app", name)
    return docker_p if os.path.exists(docker_p) else os.path.join(_APP_DIR, name)


def compute_map_pair_sha256(dir_path: str) -> str:
    """Hash raw bytes of map.pgm + map.yaml identically across Python and run.sh."""
    pgm_p, yml_p = os.path.join(dir_path, "map.pgm"), os.path.join(dir_path, "map.yaml")
    if not (os.path.isfile(pgm_p) and os.path.isfile(yml_p)):
        return ""
    h = hashlib.sha256()
    for p in (pgm_p, yml_p):
        with open(p, "rb") as fp:
            h.update(fp.read())
    return h.hexdigest()


def write_mirror_hash(maps_dir: str, mirror_dir: str) -> None:
    """Record current mirror map.pgm+map.yaml hash so self-mirrors don't look external."""
    digest = compute_map_pair_sha256(mirror_dir)
    if not digest:
        return
    from web.atomic_io import atomic_write_text
    atomic_write_text(os.path.join(maps_dir, ".ha_mirror.sha256"), f"{digest}\n")


def _read_text_quiet(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8") as fp:
            return fp.read().strip()
    except OSError:
        return ""


def _copy_if_exists(src: str, dst: str) -> None:
    from web.atomic_io import atomic_copy_file
    if os.path.isfile(src):
        atomic_copy_file(src, dst)


_MIRROR_SYNC_FILES = (
    "map.pgm", "map.yaml", "map.raw.pgm", "map_display.pgm",
    "map_lidar.pgm", "map_lidar.yaml", "map_ir.pgm", "map_ir.yaml",
    "furniture_outlines.json", "sensor_features.json", "map_aux.npz",
    "map.posegraph", "map.data",
)
_MIRROR_OPTIONAL_PRUNE = (
    "map_display.pgm", "map_lidar.pgm", "map_lidar.yaml",
    "map_ir.pgm", "map_ir.yaml", "furniture_outlines.json",
    "sensor_features.json", "map_aux.npz", "map.posegraph", "map.data",
    "map_live_plan.pgm", "map_live_plan.yaml", "live_env_delta.npy",
)


def _mirror_needs_sync(maps_dir: str, mirror_dir: str) -> str:
    from web.paths_cleanup import mirror_needs_sync
    return mirror_needs_sync(maps_dir, mirror_dir, compute_map_pair_sha256, _read_text_quiet)


def _prune_stale_mirror_file(mirror_dir: str, dst_dir: str, name: str) -> None:
    dst = os.path.join(dst_dir, name)
    if not os.path.isfile(os.path.join(mirror_dir, name)) and os.path.isfile(dst): os.remove(dst)


def _sync_dock_and_raw_backup(maps_dir: str, floor_dir: str, mirror_dir: str) -> None:
    mir_raw, dst_raw = os.path.join(mirror_dir, "map.raw.pgm"), os.path.join(maps_dir, "map.raw.pgm")
    if not os.path.isfile(mir_raw): _copy_if_exists(os.path.join(maps_dir, "map.pgm"), dst_raw)
    mir_dock, dst_dock = os.path.join(mirror_dir, "dock_calibration.json"), os.path.join(floor_dir, "dock_calibration.json")
    if os.path.isfile(mir_dock): _copy_if_exists(mir_dock, dst_dock)
    elif os.path.isfile(dst_dock): os.remove(dst_dock)


def _sync_dock_if_newer(floor_dir: str, mirror_dir: str) -> None:
    mir_dock, dst_dock = os.path.join(mirror_dir, "dock_calibration.json"), os.path.join(floor_dir, "dock_calibration.json")
    if not os.path.isfile(mir_dock): return
    try:
        if not os.path.isfile(dst_dock) or os.path.getmtime(mir_dock) > os.path.getmtime(dst_dock): _copy_if_exists(mir_dock, dst_dock)
    except OSError: pass
def sync_floor_mirror_if_changed(maps_dir: str, floor_dir: str, mirror_dir: str) -> bool:
    """Sync custom map files placed in a floor's HA mirror directory when map hash changed."""
    from web.paths_cleanup import sync_mirror_files
    if not _mirror_needs_sync(maps_dir, mirror_dir):
        if mirror_dir: _sync_dock_if_newer(floor_dir, mirror_dir)
        return False
    sync_mirror_files(mirror_dir, maps_dir, _copy_if_exists)
    for name in _MIRROR_OPTIONAL_PRUNE: _prune_stale_mirror_file(mirror_dir, maps_dir, name)
    _sync_dock_and_raw_backup(maps_dir, floor_dir, mirror_dir)
    lp = os.path.join(maps_dir, "last_pose.json")
    if os.path.exists(lp): os.remove(lp)
    write_mirror_hash(maps_dir, maps_dir)
    return True


def get_data_dir() -> str:
    """Return base writable data directory (NEATO_DATA_DIR or /data)."""
    return os.environ.get("NEATO_DATA_DIR", "/data").strip() or "/data"


def _is_posix_root_on_win(base: str) -> bool:
    return os.name == "nt" and base[:1] in ("/", "\\") and not base.startswith(("//", "\\\\"))
def _mirror_parent_non_root(norm: str, parent: str) -> bool:
    drv, _ = os.path.splitdrive(norm)
    return drv.startswith("\\\\") or (not os.path.isabs(norm)) or os.path.dirname(parent) != parent


def _mirror_parent_ok(base: str) -> bool:
    if _is_posix_root_on_win(base): return False
    norm = os.path.normpath(base); parent = os.path.dirname(norm) or "."
    return os.path.isdir(parent) and _mirror_parent_non_root(norm, parent)


def _mirror_path_invalid(base: str) -> bool:
    return not base or (os.path.islink(base) and not os.path.exists(base)) or (os.path.exists(base) and not os.path.isdir(base))
def ha_mirror_root_available() -> tuple:
    raw = get_ha_mirror_dir()
    base = os.path.normpath(raw) if raw else ""
    if _mirror_path_invalid(base): return False, base
    return (True, base) if os.path.isdir(base) else (_mirror_parent_ok(base), base)


def get_ha_mirror_dir(data_dir: str = None) -> str:
    """Return optional HA config mirror directory (empty string disables mirroring)."""
    if "NEATO_HA_MIRROR_DIR" in os.environ:
        return os.environ["NEATO_HA_MIRROR_DIR"].strip()
    dd = os.path.normpath(data_dir or get_data_dir())
    return "/homeassistant/neato_nav2" if dd == os.path.normpath("/data") else ""


def ha_floor_mirror_dir(floor_id: str = None, data_dir: str = None) -> str:
    """Return floor-scoped HA mirror dir (root for main_floor, subdir for additional floors)."""
    base = get_ha_mirror_dir(data_dir)
    if not base:
        return ""
    fid = slugify_floor_id(floor_id or get_active_floor_id(data_dir), DEFAULT_FLOOR_ID)
    return base if fid == DEFAULT_FLOOR_ID else os.path.join(base, fid)


def slugify_floor_id(name: str, fallback: str = "floor") -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower()).strip("_")
    return slug or fallback


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: str, payload: dict) -> None:
    from web.atomic_io import atomic_write_text
    atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def _index_path(data_dir: str = None) -> str:
    return os.path.join(data_dir or get_data_dir(), "floors.json")


def has_floors_index(data_dir: str = None) -> bool:
    return os.path.isfile(_index_path(data_dir))


def _default_index() -> dict:
    return {
        "active_floor": DEFAULT_FLOOR_ID,
        "floors": [{"id": DEFAULT_FLOOR_ID, "name": _DEFAULT_FLOOR_NAME, "created_at": _utc_now()}],
    }


def _read_json_safe(path: str):
    try:
        with open(path, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def _floor_slug_if_valid(fl) -> str:
    fid = fl.get("id") if isinstance(fl, dict) else None
    if not isinstance(fid, str) or not fid.strip() or fid != fid.strip():
        return ""
    return slugify_floor_id(fid, "")


def _valid_floors_list(data) -> list:
    raw = data.get("floors") if isinstance(data, dict) else None
    return _dedupe_floor_entries(raw) if isinstance(raw, list) else []

def _dedupe_floor_entries(raw: list) -> list:
    seen, out = set(), []
    for fl in raw:
        slug = _floor_slug_if_valid(fl)
        if slug and slug not in seen:
            seen.add(slug)
            out.append(fl)
    return out


def _normalize_floors_index(data) -> dict:
    valid = _valid_floors_list(data)
    if not valid:
        return _default_index()
    data["floors"] = valid
    if data.get("active_floor") not in {fl["id"] for fl in valid}:
        data["active_floor"] = valid[0]["id"]
    return data


def load_floors_index(data_dir: str = None) -> dict:
    from web.paths_cleanup import require_valid_floors_index
    path = _index_path(data_dir)
    data = require_valid_floors_index(path, _read_json_safe, _valid_floors_list)
    return _normalize_floors_index(data)


def save_floors_index(index: dict, data_dir: str = None) -> dict:
    _atomic_write_json(_index_path(data_dir), index)
    return index


def get_active_floor_id(data_dir: str = None) -> str:
    idx = load_floors_index(data_dir)
    return str(idx.get("active_floor") or DEFAULT_FLOOR_ID)


def _maps_file_dict(maps_dir: str) -> dict:
    return {
        "map_pgm": os.path.join(maps_dir, "map.pgm"),
        "last_pose_json": os.path.join(maps_dir, "last_pose.json"),
        "map_raw_pgm": os.path.join(maps_dir, "map.raw.pgm"),
        "map_display_pgm": os.path.join(maps_dir, "map_display.pgm"),
        "map_lidar_pgm": os.path.join(maps_dir, "map_lidar.pgm"),
        "map_lidar_yaml": os.path.join(maps_dir, "map_lidar.yaml"),
        "map_ir_pgm": os.path.join(maps_dir, "map_ir.pgm"),
        "map_ir_yaml": os.path.join(maps_dir, "map_ir.yaml"),
        "live_env_pgm": os.path.join(maps_dir, "map_live_plan.pgm"),
        "live_env_yaml": os.path.join(maps_dir, "map_live_plan.yaml"),
        "live_env_delta": os.path.join(maps_dir, "live_env_delta.npy"),
        "map_yaml": os.path.join(maps_dir, "map.yaml"),
        "keepout_pgm": os.path.join(maps_dir, "keepout_mask.pgm"),
        "keepout_yaml": os.path.join(maps_dir, "keepout_mask.yaml"),
        "furniture_outlines_json": os.path.join(maps_dir, "furniture_outlines.json"),
        "sensor_features_json": os.path.join(maps_dir, "sensor_features.json"),
    }


def floor_paths(floor_id: str = None, data_dir: str = None) -> dict:
    """Return all filesystem paths scoped to a specific floor (or active floor)."""
    dd = data_dir or get_data_dir()
    fid = slugify_floor_id(floor_id or get_active_floor_id(dd), DEFAULT_FLOOR_ID)
    floor_dir = os.path.join(dd, "floors", fid)
    maps_dir = os.path.join(floor_dir, "maps")
    return {
        "floor_id": fid,
        "data_dir": dd,
        "floor_dir": floor_dir,
        "maps_dir": maps_dir,
        **_maps_file_dict(maps_dir),
        "zones_json": os.path.join(floor_dir, "zones.json"),
        "dock_cal_json": os.path.join(floor_dir, "dock_calibration.json"),
        "diagnostics_dir": os.path.join(dd, "diagnostics"),
        "kinematics_json": os.path.join(dd, "kinematics.json"),
        "ha_mirror_dir": get_ha_mirror_dir(dd),
    }


def legacy_paths(data_dir: str = None) -> dict:
    """Return legacy singleton paths for unmigrated setups and unit tests."""
    dd = data_dir or get_data_dir()
    maps_dir = os.path.join(dd, "maps")
    return {
        "floor_id": DEFAULT_FLOOR_ID,
        "data_dir": dd,
        "floor_dir": dd,
        "maps_dir": maps_dir,
        **_maps_file_dict(maps_dir),
        "zones_json": os.path.join(dd, "zones.json"),
        "dock_cal_json": os.path.join(dd, "dock_calibration.json"),
        "diagnostics_dir": os.path.join(dd, "diagnostics"),
        "kinematics_json": os.path.join(dd, "kinematics.json"),
        "ha_mirror_dir": get_ha_mirror_dir(dd),
    }


def active_paths(data_dir: str = None) -> dict:
    """Return active multi-floor paths when floors.json exists, else legacy singleton paths."""
    dd = data_dir or get_data_dir()
    return floor_paths(None, dd) if has_floors_index(dd) else legacy_paths(dd)


def _copy_if_missing(src: str, dst: str) -> None:
    if os.path.isfile(src) and not os.path.exists(dst):
        from web.atomic_io import atomic_copy_file
        atomic_copy_file(src, dst)


def _copy_dir_files(src_dir: str, dst_dir: str) -> None:
    if not os.path.isdir(src_dir):
        return
    os.makedirs(dst_dir, exist_ok=True)
    for name in os.listdir(src_dir):
        src = os.path.join(src_dir, name)
        _copy_if_missing(src, os.path.join(dst_dir, name))


def _seed_placeholder_if_missing(maps_dir: str) -> None:
    if os.path.isfile(os.path.join(maps_dir, "map.pgm")): return
    for fname in ("map.pgm", "map.yaml", "keepout_mask.pgm", "keepout_mask.yaml"):
        _copy_if_missing(os.path.join(_PLACEHOLDER_MAPS_DIR, fname), os.path.join(maps_dir, fname))

def _valid_floors_list_strict(data) -> list:
    from web.paths_cleanup import valid_floors_list_strict
    return valid_floors_list_strict(data, _floor_slug_if_valid)


def ensure_floors_migrated(data_dir: str = None) -> dict:
    """Idempotently migrate legacy /data/{maps,zones.json,dock_calibration.json} to main_floor."""
    dd = data_dir or get_data_dir()
    if has_floors_index(dd):
        from web.paths_cleanup import require_valid_floors_index
        require_valid_floors_index(_index_path(dd), _read_json_safe, _valid_floors_list_strict)
        idx = load_floors_index(dd)
        md = floor_paths(idx.get("active_floor"), dd)["maps_dir"]
        os.makedirs(md, exist_ok=True); _seed_placeholder_if_missing(md)
        return idx
    fp = floor_paths(DEFAULT_FLOOR_ID, dd)
    os.makedirs(fp["maps_dir"], exist_ok=True)
    _copy_dir_files(os.path.join(dd, "maps"), fp["maps_dir"]); _seed_placeholder_if_missing(fp["maps_dir"])
    _copy_if_exists(os.path.join(dd, "zones.json"), fp["zones_json"])
    _copy_if_exists(os.path.join(dd, "dock_calibration.json"), fp["dock_cal_json"])
    return save_floors_index(_default_index(), dd)


def list_floors(data_dir: str = None) -> dict:
    idx = load_floors_index(data_dir)
    return {"active_floor": idx.get("active_floor", DEFAULT_FLOOR_ID), "floors": list(idx.get("floors", []))}


def _seed_new_floor(fp: dict) -> None:
    os.makedirs(fp["maps_dir"], exist_ok=True)
    for fname in ("map.pgm", "map.yaml", "keepout_mask.pgm", "keepout_mask.yaml"):
        _copy_if_exists(os.path.join(_PLACEHOLDER_MAPS_DIR, fname), os.path.join(fp["maps_dir"], fname))
    empty_zones = {"cleaning_zones": [], "keepout_zones": [], "brush_off_zones": [], "room_dividers": [], "room_labels": []}
    _atomic_write_json(fp["zones_json"], empty_zones)
    try:
        from map_layers import ensure_map_layers
        ensure_map_layers(fp["maps_dir"])
    except Exception:
        pass


def _floor_ids_set(idx: dict) -> set:
    return {str(f.get("id")) for f in idx.get("floors", [])}


def _require_nonempty_floor_name(name) -> str:
    if not isinstance(name, str):
        raise ValueError("Floor name must be a string")
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Floor name is required")
    return clean_name


def _check_unique_floor_name(idx: dict, clean_name: str, exclude_id: str = "") -> None:
    low = clean_name.lower()
    if any(str(f.get("id")) != exclude_id and str(f.get("name") or "").strip().lower() == low for f in idx.get("floors", [])):
        raise ValueError(f"Floor name '{clean_name}' already exists")


_RESERVED_FLOOR_IDS = frozenset({"checkpoint", "maps", "floors", "diagnostics"})


def _dedupe_floor_id(fid: str, existing_ids: set) -> str:
    if fid not in existing_ids:
        return fid
    n = 2
    while f"{fid}_{n}" in existing_ids:
        n += 1
    return f"{fid}_{n}"


def _resolve_reserved_floor_id(fid: str, explicit: str) -> str:
    if fid not in _RESERVED_FLOOR_IDS:
        return fid
    if explicit:
        raise ValueError(f"Floor id '{fid}' is reserved")
    return f"{fid}_floor"


def _clean_floor_id_str(floor_id) -> str:
    if floor_id is None:
        return ""
    if not isinstance(floor_id, str):
        raise ValueError("Floor id must be a string")
    return floor_id.strip()


def _slug_set(ids) -> set:
    return {slugify_floor_id(x, "") for x in (ids or ())}


def _resolve_new_floor_id(clean_name: str, floor_id, existing_ids: set) -> str:
    explicit = _clean_floor_id_str(floor_id); fid = _resolve_reserved_floor_id(slugify_floor_id(explicit or clean_name, "floor"), explicit)
    return fid if explicit else _dedupe_floor_id(fid, _slug_set(existing_ids))
def _save_floor_or_cleanup(idx: dict, dd: str, fp: dict, existed: bool) -> None:
    try: save_floors_index(idx, dd)
    except Exception:
        if not existed: shutil.rmtree(fp["floor_dir"], ignore_errors=True)
        raise
def create_floor(name: str, floor_id: str = "", data_dir: str = None) -> dict:
    clean_name = _require_nonempty_floor_name(name); dd = data_dir or get_data_dir()
    idx = ensure_floors_migrated(dd); existing = _floor_ids_set(idx)
    fid = _resolve_new_floor_id(clean_name, floor_id, existing)
    if fid in existing or slugify_floor_id(fid, "") in _slug_set(existing): raise ValueError(f"Floor '{fid}' already exists")
    _check_unique_floor_name(idx, clean_name)
    entry = {"id": fid, "name": clean_name, "created_at": _utc_now()}
    fp = floor_paths(fid, dd); existed = os.path.isdir(fp["floor_dir"])
    _seed_new_floor(fp); idx["floors"].append(entry)
    _save_floor_or_cleanup(idx, dd, fp, existed)
    return entry


def rename_floor(floor_id: str, new_name: str, data_dir: str = None) -> dict:
    clean_name = _require_nonempty_floor_name(new_name)
    dd = data_dir or get_data_dir()
    idx = ensure_floors_migrated(dd)
    fid = str(floor_id or "").strip()
    _check_unique_floor_name(idx, clean_name, exclude_id=fid)
    for entry in idx.get("floors", []):
        if str(entry.get("id")) == fid:
            entry["name"] = clean_name
            save_floors_index(idx, dd)
            return dict(entry)
    raise KeyError(f"Floor '{fid}' not found")


def activate_floor(floor_id: str, data_dir: str = None) -> dict:
    dd = data_dir or get_data_dir()
    idx = ensure_floors_migrated(dd)
    fid = str(floor_id or "").strip()
    if fid not in _floor_ids_set(idx):
        raise KeyError(f"Unknown floor: {fid}")
    idx["active_floor"] = fid
    save_floors_index(idx, dd)
    os.makedirs(floor_paths(fid, dd)["maps_dir"], exist_ok=True)
    return {"active_floor": fid, "paths": floor_paths(fid, dd)}


def _validate_deletable_floor(idx: dict, fid: str) -> None:
    if fid not in _floor_ids_set(idx):
        raise KeyError(f"Unknown floor: {fid}")
    if len(idx.get("floors", [])) <= 1:
        raise ValueError("Cannot delete the last remaining floor")
    if idx.get("active_floor") == fid:
        raise ValueError("Cannot delete the active floor")


def _remove_floor_mirror_dir(fid: str, dd: str, remaining_ids=None) -> None:
    from web.paths_cleanup import remove_floor_mirror_dir
    remove_floor_mirror_dir(fid, dd, remaining_ids, get_ha_mirror_dir(dd), DEFAULT_FLOOR_ID, slugify_floor_id, _slug_set, floor_paths, ha_floor_mirror_dir, _MIRROR_SYNC_FILES, _MIRROR_OPTIONAL_PRUNE)


def _cleanup_deleted_floor_dirs(fid: str, dd: str, rem_ids: set) -> None:
    from web.paths_cleanup import remove_floor_dir_if_unaliased
    if slugify_floor_id(fid, "") not in _slug_set(rem_ids):
        remove_floor_dir_if_unaliased(floor_paths(fid, dd)["floor_dir"], dd, rem_ids, floor_paths)
        _remove_floor_mirror_dir(fid, dd, remaining_ids=rem_ids)


def delete_floor(floor_id: str, data_dir: str = None) -> dict:
    dd = data_dir or get_data_dir()
    idx = ensure_floors_migrated(dd)
    fid = str(floor_id or "").strip()
    _validate_deletable_floor(idx, fid)
    idx["floors"] = [f for f in idx["floors"] if f.get("id") != fid]
    save_floors_index(idx, dd)
    _cleanup_deleted_floor_dirs(fid, dd, _floor_ids_set(idx))
    from robot_profiles import clear_deleted_floor_refs
    clear_deleted_floor_refs(fid, idx["active_floor"], dd)
    return {"deleted": fid, "active_floor": idx["active_floor"]}
