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
