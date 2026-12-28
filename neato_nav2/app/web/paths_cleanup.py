# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Omnipius
"""Directory and HA mirror cleanup helpers for floor deletion."""

import os
import shutil


def remove_dir_if_exists(path: str) -> None:
    if os.path.isdir(path):
        shutil.rmtree(path, ignore_errors=True)


def remove_file_quiet(path: str) -> None:
    try:
        if os.path.isfile(path):
            os.remove(path)
    except OSError:
        pass


def clear_default_floor_mirror(base: str, remaining_slugs: set, sync_files, opt_prune) -> None:
    for name in set(sync_files) | set(opt_prune) | {"dock_calibration.json"}:
        remove_file_quiet(os.path.join(base, name))
    if "checkpoint" not in remaining_slugs:
        remove_dir_if_exists(os.path.join(base, "checkpoint"))


def clear_default_mirror_if_dir(base: str, remaining_slugs, sync_files, opt_prune) -> None:
    if os.path.isdir(base):
        clear_default_floor_mirror(base, set(remaining_slugs or ()), sync_files, opt_prune)


def require_valid_floors_index(index_path: str, read_fn, valid_fn) -> dict:
    """Guard mutations against silently overwriting a corrupt floors.json file."""
    if not os.path.isfile(index_path):
        return None
    data = read_fn(index_path)
    if not valid_fn(data):
        raise RuntimeError("floors.json is corrupt or unreadable; refusing to overwrite")
    return data


def _clear_default_if_unaliased(base: str, dd: str, remaining_ids, slug_set_fn, floor_paths_fn, sync_files, opt_prune) -> None:
    from web.atomic_io import same_dir
    if not any(same_dir(base, floor_paths_fn(rid, dd)["maps_dir"]) for rid in remaining_ids):
        clear_default_mirror_if_dir(base, slug_set_fn(remaining_ids), sync_files, opt_prune)


def remove_floor_mirror_dir(fid: str, dd: str, remaining_ids, base: str, default_fid: str, slug_fn, slug_set_fn, floor_paths_fn, mirror_dir_fn, sync_files, opt_prune) -> None:
    from web.atomic_io import same_dir
    if not base:
        return
    if slug_fn(fid, "") == default_fid:
        _clear_default_if_unaliased(base, dd, list(remaining_ids or ()), slug_set_fn, floor_paths_fn, sync_files, opt_prune)
        return
    target = mirror_dir_fn(fid, dd)
    if same_dir(os.path.dirname(os.path.abspath(target)), base):
        remove_dir_if_exists(target)
